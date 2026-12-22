# SkelaToF — edge software design (v0.1)

Depth/IR multi-person body tracking for Orbbec Femto Bolt.
Outputs tracked skeletons to a local UDP port (Unity integration comes later).

## 1. Processes

```
┌──────────────────────── SkelaToF (WinUI 3, C# .NET 8) ───────────────────────┐
│  Main window: setup, calibration, tracking, output, license, diagnostics        │
│  Debug window: 3D human models (WebView2 + three.js), depth + IR views, tracks  │
└───────┬───────────────────────────────────────────────▲─────────────────────────┘
        │ control: TCP 127.0.0.1:47800, JSON lines       │ preview: shared memory "KJT_Preview_v1"
        ▼                                                │ (depth, IR, people, matrices; seqlock)
┌──────────────────────── kjt_engine (Python, CUDA, TensorRT) ────────────────────┐
│ source (live K4A / Femto via k4a.dll, or .kjrec recording)                      │
│  → GPU remap (undistort + rotate/flip, one gather LUT) → frame model (TRT FP16, │
│    CUDA graph) → physical camera frame → floor/world transform → ID tracker     │
│  → temporal net per track (TRT FP16, batch 4) → UDP JSON → 127.0.0.1:9100       │
│ license gate: model package is AES-256-GCM encrypted; key only inside a         │
│ vendor-signed (Ed25519), machine-bound license                                   │
└─────────────────────────────────────────────────────────────────────────────────┘
```

The UI can close and reopen without stopping tracking. The engine runs as a console process for now; later it can be
wrapped as a Windows service or ported to C++.

## 2. UI structure (Windows 11 / Fluent)

- Mica backdrop, title bar merged into the window, Segoe UI Variable, Fluent icons, rounded cards.
- Light, Dark and Use-system themes, switched live and remembered.
- **Main window**: NavigationView on the left with these pages:
  | Page | Content |
  |---|---|
  | Overview | Status cards (Engine, Source, License, Output). Live numbers: FPS, latency, people. Start/Stop tracking. Open the debug viewer. |
  | Sensor | Source: live sensor or recording (pick a .kjrec). Mounting: rotate 0/90/180/270, flip horizontal, flip vertical, auto-detect from the floor. Depth range. |
  | Calibration | Wizard-style cards. 1 Floor & world (detect floor → camera height, tilt, roll). 2 World origin offset and yaw. 3 Play area (min/max distance, width). 4 Background capture. |
  | Tracking | Max people, detection threshold, temporal net on/off, ID tracker settings (re-ID memory, confirm frames, crossing distance), smoothing. |
  | Output | UDP host and port, enable, mirror output, coordinate system (Unity: metres, left-handed, Y up), packet counter, format reference. |
  | License | Status banner, Machine ID (copy), licensed-to, site, expiry, features, Import license. |
  | Diagnostics | Per-stage timings (capture, preprocess, model, tracker, temporal, output), FPS, GPU, the benchmark button, engine log. |
  | Settings (footer) | Theme, Python/engine path, start the engine with the app, About. |
- **Debug window** (separate, resizable):
  - Top command bar: recording picker, Open…, Play/Pause, Step, Speed, Loop, toggles (point cloud, raw vs temporal).
  - Left: interactive 3D scene with orbit, pan and zoom: floor grid, depth point cloud, camera frustum, human models (capsule bodies coloured per player, ID label).
  - Right: depth view and IR view with 2D skeleton overlay; track list (player, ID, state, height, confidence, uncertain flag).
  - Bottom: timeline slider, frame counter, FPS and latency.

## 3. ID tracker (no swaps at crossings)

1. Associate in **floor coordinates** (pelvis x/z on the calibrated floor), so jumping doesn't move a person in the association space.
2. **IMM filter**: two horizontal motion models, "bounce in place" (low process noise) and "moving" (high), mixed by likelihood.
3. **Body signature** for each track: running median of bone lengths and shoulder/hip width, measured only while the track is unambiguous.
4. **Two-stage Hungarian**: confident detections first, weak detections only to existing tracks. Cost = motion distance (Mahalanobis) + signature distance, with gating.
5. **Crossings**: tracks closer than 0.7 m become an *entangled group*.
   - Inside a group, signatures are frozen and the group's tracks are flagged `uncertain`.
   - When the group separates, the permutation of identities is solved from the frozen signatures and motion, with hysteresis.
   - IDs are swapped back if the evidence says so.
6. **Re-ID gallery**: lost tracks are remembered for 30 s and matched on return by signature and position plausibility. Returning people keep their ID and player slot.
7. **Lifecycle**: tentative (5 of 8 frames) → confirmed → occluded → lost (1.5 s). Stable **player slots** 1..N.
8. Planned for later: an IR appearance embedding, plus a ballistic vertical model for airtime and jump events.

## 4. Licensing

- **Vendor side** (your machine only, `vendor/kjt_license_tool.py`):
  - `init` creates an Ed25519 signing key and a 256-bit model key.
  - `pack-model` encrypts the TensorRT engines into `kjt_model.kjm` with AES-256-GCM.
  - `issue` signs a license for one machine ID. The license contains the model key, wrapped with a key derived from that machine ID.
- **Customer side** (the engine):
  1. Compute the machine ID from the Windows MachineGuid and the GPU UUID.
  2. Verify the signature using the embedded public key.
  3. Check the machine ID, expiry, and clock rollback.
  4. Unwrap the model key and decrypt the engines **in memory**. TensorRT deserialises them from memory; nothing decrypted touches disk.
- Without a valid license there is no model key, so the model can't run.
- **Limits:** Python can be patched and a determined attacker with a licensed machine can dump decrypted weights from memory. Hardening for production:
  - native C++ engine;
  - TPM-backed machine key;
  - per-customer model packages;
  - code signing;
  - an online activation step.

## 5. UDP output (v1, JSON, one datagram per frame)

```json
{"v":1,"seq":123,"t_us":4123456,"fps":30.0,"coord":"unity_lh_yup_m",
 "people":[{"id":3,"slot":1,"state":"tracked","uncertain":false,"conf":0.94,"height":1.32,
            "joints":[[x,y,z,conf], ... 30]}]}
```

Joint order: `joint_names` in `engine/skeleton.py`; the list is also sent every 30th packet as `"joint_names"`.
