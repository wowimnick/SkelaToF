> Working notes from development, kept for their detail. For an introduction, start with the [README](../README.md).

# Engineering notes (v0.1)

Multi-person depth/IR body tracking for the Orbbec Femto Bolt, with a WinUI 3 operator app. Skeletons go
out as UDP JSON. The design is in [DESIGN.md](DESIGN.md).

| Part | Path |
|---|---|
| Tracking engine (Python, CUDA, TensorRT) | `engine/` |
| Operator app (WinUI 3, .NET 8, Windows App SDK 1.8) | `app/SkelaToF/` |
| Vendor license tool: **your machine only** | `vendor/kjt_license_tool.py` |
| Recordings export, engine CLI, tracker tests | `tools/` |
| Recordings (.kjrec) | `<KJT_DATA>\kjt_recordings\` |

## Run

```powershell
cd app\SkelaToF; dotnet build -c Release -p:Platform=x64
.\bin\x64\Release\net8.0-windows10.0.19041.0\win-x64\SkelaToF.exe
```

- The app starts the engine itself (Settings → Engine location) and reconnects if the engine is restarted.
- The engine keeps running when the app is closed.
- **Debug viewer** (bottom of the left menu, or Overview → Open debug viewer) shows:
  - the 3D human models over the depth point cloud;
  - depth and IR views with 2D skeletons;
  - the tracked-player list;
  - a timeline with play/pause/step/speed/loop.

  Choose any recording from the list at the top.

Engine without the app: `python engine\kjt_engine.py`, then use `python tools\engine_cli.py status` and similar commands.

## Licensing: how to issue a license

Done once (already done on this PC): `python vendor\kjt_license_tool.py init`, then
`python vendor\kjt_license_tool.py pack-model`.
- `init` creates `vendor\keys\vendor_signing.pem` (Ed25519) and `vendor\keys\model_key.bin` (AES-256).
- `pack-model` encrypts the TensorRT engines and the model graphs (ONNX) into `engine\models\kjt_model.kjm`.
  - The engines are for this PC's GPU.
  - On any other GPU (or TensorRT version), the engine rebuilds them once from the graphs (1–3 minutes, in the background).
  - It caches them encrypted with the model key in `%LOCALAPPDATA%\KJT\models`.
  - To test that path here, set `KJT_FORCE_GPU_BUILD=1`.

For each customer PC:
1. On their PC, the License page shows the **Machine ID** (copy button), e.g. `XXXX-XXXX-XXXX-XXXX-XXXX-XXXX`. They send it to you.
2. On your PC:
   ```powershell
   python vendor\kjt_license_tool.py issue --machine XXXX-XXXX-XXXX-XXXX-XXXX-XXXX --customer "Customer name" --site "Site 1" --days 365 --max-people 6
   ```
   This writes `vendor\licenses\<customer>_<site>_<id>.kjtlic`. Other options: `--expires 2027-12-31`, `--perpetual`, `--features ...`.
3. Send them the `.kjtlic` file. They click **License → Import license…**, and tracking turns on immediately.

`python vendor\kjt_license_tool.py show <file>` prints a license and checks its signature.

**Why the model can't run without a license:**
- The shipped model is only `kjt_model.kjm`, encrypted with AES-256-GCM.
- The decryption key exists only inside a license, wrapped with a key derived from that one machine's ID (Windows MachineGuid + GPU UUID).
- The license is signed with your Ed25519 key; the engine has only the public key. So editing the expiry, the player count or the machine invalidates the signature (tested).
- A license copied to another PC can't unwrap the key.
  - The license stores only a hash of the machine ID, never the ID itself.
  - So it can't unwrap the key even with the machine check edited out of the engine (tested).
  - Licenses issued before this change, which held the ID itself, are refused. Re-issue them.
- The engine decrypts the model in memory only. The only copy it writes to disk is the per-GPU cache, which is encrypted.
- It refuses to run if the clock was set back more than a day since the last run.
- Without a license the app still opens and plays depth, but the model isn't loaded: no skeletons, no UDP.

**Limits** (the next hardening steps for production):
- Python can be patched, and anyone with a valid licensed PC can dump decrypted weights from GPU/CPU memory.
- MachineGuid can be spoofed by someone who has both a license and the original PC's machine ID.
- Deleting `%LOCALAPPDATA%\KJT\state.bin` resets the clock-rollback check.

## Beta package (`packaging/`)

`python packaging\make_package.py --setup` builds both deliverables in `build`:
- the ready-to-run folder;
- the setup exe, which comes with `.bin` parts because it is over 2 GB.

The engine runtime comes from `packaging\build_runtime.py`:
- Python plus only the packages the engine uses;
- CUDA, cuBLAS and TensorRT from the wheels;
- no cuDNN kernels and no data-centre TensorRT builders.

The NVIDIA driver (570 or newer) is the only thing not bundled. The installer checks it and links to NVIDIA.

### Updating (fast iteration)

`python packaging\make_package.py --update` builds `SkelaToF_0.1.0_Beta_Update.exe` in about 40 s.
- It is about 0.2 GB: the app and engine without the runtime.
- It installs in about 10 s.
- It runs only over an install that has the same runtime (checked by `runtime\kjt_runtime_id.txt`). Otherwise it
  refuses and asks for the full setup.

A full or update setup run over an existing install:
- stops the app and engine;
- replaces the `engine` and `sensor` folders as a whole;
- keeps `%LOCALAPPDATA%\KJT`: license, settings and the GPU model cache.

The GPU model cache is keyed by GPU and model version, so a new model is never replaced by an old cached build. Run
the update the same way the app was installed: as administrator for a for-all-users install, or without for a per-user
install.

### Testing without a sensor: simulated Femto Bolt (`tools\fake_bolt\`)

`make_fake_bolt.py --rec <recording.kjrec> --out <folder>` builds a stand-in `k4a.dll` from `fake_k4a.c`. It plays a
recording as a live sensor: 30 fps, depth + IR, calibration, and an accelerometer if the recording has a floor.

To use it:
- Put the stand-in in an install's `sensor` folder, after renaming the real `k4a.dll` to `k4a.dll.orbbec`.
- Or pass its folder to the engine's `open_live` command as `dll_dir`.

An empty file named `unplugged` next to it simulates pulling the USB cable.

### App behaviour

- Closing the window keeps tracking in the tray. Tray menu: Open, Pause tracking, Start with Windows, Quit. Quit stops
  the engine.
- Starting the app again brings the running copy to the front.
- "Start with Windows" (Settings or the tray) starts it hidden in the tray at sign-in.
- If the sensor was in use, the engine reopens it at start and waits until it is connected.
- A lost sensor is reported and reconnected automatically.
- The preview shows a LIVE / RECORDING badge taken from the frame itself.

Hardening:
- C++ engine;
- TPM-bound machine key;
- per-customer model packages;
- code signing;
- optional online activation.

**Keep `vendor\keys\` secret and backed up offline.** Losing it means re-issuing every license. A public repo or
a cloud-synced folder must never hold it.

## Recordings

`<KJT_DATA>\kjt_recordings\` holds the following.

| Set | Count | Contents |
|---|---|---|
| UNIPD-BPE | 10 | One person per recording (bend, jog, jump, squat, walk), depth only |
| HA4M | 4 | One person per recording, depth + IR |
| EgoBody | 6 | **Two real people** in the same room (5 master views + 1 second view), 600 frames at 30 fps, depth only. Azure Kinect, lens distortion kept in the header and removed by the engine. Research licence: development and testing only, do not ship. Export: `tools/export_egobody.py` |

- **EgoBody floor.** The floor in the EgoBody rooms gives no depth (it is black in the view), so the floor can't be fitted from depth. `tools/floor_from_feet.py` fitted it to where the people's feet are and stored it in each recording's header. The Calibration page shows "Floor: From recording" for these.
  - Result: camera 1.19–1.32 m high, tilted down 14–17°.
  - "Detect floor and save" correctly reports "no floor found" on these recordings.
- **Composite recordings removed.** The earlier composites (people pasted from different recordings) had a different floor per person. They and their detection caches were moved to `kjt_recordings\_composites\` (not deleted). `tools/eval_tracking.py` and `tools/track_debug.py` still point at them.
- **Automatic floor detection** only accepts a level plane (the sensor upright or upside down) that covers at least 8% of the view, so it can't pick a wall. Two newer checks stop it picking a table:
  - **Lowest level surface:** surfaces parallel to the biggest one and lower down are searched too, and the lowest with at least 2% of the points wins. HA4M camera 1 now finds the floor 1.52 m below the camera instead of the table top 0.74 m below.
  - **No ceilings (2026-12-07):** the automatic floor only accepts surfaces facing the mounting setting's up direction. Before, both mountings were tried and an "upside-down floor" could win; in a room whose floor returns no depth (dark carpet, EgoBody room 2) that was the ceiling (2 of 20 test views). Only the explicit "Detect mounting" check still tries both, and it uses the people's up direction when people have been seen, so a ceiling can't flip the mounting either.
  - **Floor from people** (automatic floors only, `geometry.PeopleFloor`, = `tools/floor_from_feet.py` online): after 90 confident detections (~1.5 s with two people; retried every 90 until it works, refitted at 300 and 600, then left alone).
    - Feet visible: RANSAC plane through the visible heel / toe joints, the lowest well-supported plane judged at the people's position (hidden feet are guessed too high), 3.5 cm below the joints. Tilt from the plane when the feet are spread out, else from the reference up: a measured level surface, else the accelerometer, else the people's body axis.
    - Feet hidden (workbench): hip minus thigh + shin + 7 cm, straight down, the higher quarter of the estimates.
    - A measured floor is kept unless the people's floor is more than 30 cm below it where they stand (a table or counter); with nothing measured, the people's floor is used.
  - **Accelerometer (live sensor only):** `LiveSource` reads the IMU and turns gravity into the depth camera frame (accelerometer-to-depth extrinsics from the calibration). With it the floor's tilt is gravity's and only its height is searched (`geometry.floor_with_gravity`). Its sign comes from the mounting setting; a reading more than 60° off it, or not ~9.8 m/s², is ignored.
  - **Results** (`training/evaluation/test_floor.py`, test recordings in `kjt_recordings\_floortest\`):
    - EgoBody held-out views (20): floor found in 20/20 (before 12/20, 2 of them ceilings), median error 0.9° / 4.9 cm vs the labelled feet; 3 views off by 12–25 cm (people seated behind a table, floor returns no depth). Full pipeline 64.2 mm (63.7 with the labelled floor, 82.2 with the old automatic floor).
    - HA4M camera 2 (only a table in view): table at 0.72 m moved to 1.50 m (IDU023) and 1.41 m (IDU035). HA4M camera 1 and UNIPD squat / jump / bend: measured floor kept, people's floor within 1 cm of it.
  - **Manual "Floor height correction (m)"** in Calibration step 1 (`calibration.floor_shift_m`; positive = the floor is lower). It applies to calibrated and automatic floors.
  - **Still open:**
    - "Detect floor and save" on a view with only a table still saves the table, because the people check applies only to automatic floors. Use the manual correction there.
    - Hidden knees behind a table are still bent forward, because the frame model reads the table's depth for knees it wrongly judges visible. That needs a training fix: occluding furniture in the simulator and a "sensor surface in front of the body = hidden" rule.

## Calibration and mounting

- **Calibration page:** a live view on top has two parts.
  - Left, the camera image with:
    - the detected floor (green);
    - the game's Right (red) and Forward (blue) arrows. When the origin is below the view, the arrows start at the first floor point straight ahead.
    - the play area (yellow; grey dashed when off);
    - skeletons.
  - Right, a top-down map with a 1 m grid, the sensor's field of view, the play area, the axes and players.

  The game origin and the play area apply live as you type.
- **Play area dragging:** drag the play area in the camera image, the top-down map, or the 3D debug viewer.
  - Inside the area moves it; an edge moves that edge; a corner moves two edges. Values snap to 5 cm.
  - There is a new "Shift sideways" setting (`play_area.center_x`), so the area no longer has to be centred on the sensor.
- **Empty-room background (Calibration step 4):** the model was trained with a second input channel, `clip(background − depth, 0, 2 m) / 2`. Until now the app always fed zeros there.
  - **Live sensor:** median of 60 frames of the empty room.
  - **Recording:** 90th percentile over 60 frames spread across the clip.
  - Saved per source in `%LOCALAPPDATA%\KJTackgrounds\`. It is marked out of date when the flips change.
  - On `egobody_..._20210907_S04_S03_01_master` (2 people, detection threshold 0.5, 600 frames), with vs without the background:

    | | Without | With |
    |---|---|---|
    | Frames with a false 3rd person (the chair) | 566 | 42 |
    | Mean confidence | 0.89 | 0.986 |
- **Infrared input (Sensor → Infrared, on by default):** the IR stream is now fed to the model as input channel 2, computed exactly as in training (`training/models/model_depth.ir_input`):
  - each frame is scaled so the median IR of pixels with depth 0.5–6 m is 190;
  - then `log1p(IR) / log1p(30000)`.

  Recordings without IR (UNIPD, EgoBody) leave the channel at zero, as for the 15% of training frames with IR blanked. On the HA4M recordings the channel median is 0.51, which equals the training target.

  Measured with the deployed TensorRT model against the Kinect SDK skeletons on the 3 held-out HA4M people, 302 frames. The SDK is a reference, not ground truth.

  | | Without IR | With IR |
  |---|---|---|
  | Median, after removing the overall offset | 108 mm | 103 mm |
  | Wrists | 57 mm | 46 mm |
  | Nose | 45 mm | 35 mm |
  | Ankles (hidden behind a table in these clips) | 139 mm | 158 mm |

  The model step time is unchanged (~7 ms).
- **Notifications** pop up at the top right of the window. Success and info close after 5 s, warnings after 9 s, errors stay until closed.
- **Debug viewer:** shows the same axes and play area in 3D.
- **Sensor page:**
  - Mounting is flip horizontally / flip vertically only. Rotation was removed.
  - "Is the sensor upside down?" sets both flips from the floor.
  - Working distance is two sliders.
- **Speed shown in the app:** "engine capacity" is how many frames per second the engine could process (1000 / mean time per frame). The input rate is capped by the sensor at 30 fps. The header and the Overview show both, so 30 fps is not mistaken for the model's limit.

## Measured performance (RTX 5060, TensorRT FP16; recordings played flat out through the whole pipeline)

| Condition | Throughput | Per frame (mean / p99) | Frame model |
|---|---|---|---|
| Engine only, 1–3 people | 110–127 fps | 7.6–8.2 ms / 8.9–10.6 ms | 5.1 ms |
| With the main window open | 96–98 fps | 9.2–9.5 ms / 14–16 ms | 5.5 ms |
| With the 3D debug viewer open (shares the GPU) | 83 fps | 11.1 ms / 14.0 ms | 7.2 ms |

The sensor runs at 30 fps (33 ms per frame), so the pipeline uses about a quarter to a third of the frame time.

## ID tracking test (composite crossings from real depth, `tools/eval_tracking.py`; composites now archived)

| Recording | People | IDs out | Result |
|---|---|---|---|
| 2 people, walker passes in front of a jumper (jumper fully hidden ~1.3 s) | 2 | 2 | no swap, no new ID (1 re-identification) |
| 3 people, two passing in front / behind | 3 | 3 | no swap, no new ID (1 swap corrected after separation) |
| 2 people, same depth | 2 | 2 | no swap (mover poorly visible in this composite) |

The first tracker version swapped the jumper and walker and fragmented the 3-person scene. The fixes:
- single-pass association with a confidence penalty;
- neutral cost for unmeasurable signatures;
- capped coasting;
- hidden-behind-someone lifetime of 5 s;
- guarded proximity re-ID.

## Not done yet / not verified
- **Live sensor**: beta testers report that the Femto Bolt works through the bundled Orbbec K4A wrapper. No measurements have been made with one yet.
- Zone polygons, IMU-based mounting detection, joint rotations, and the Unity package are not built yet.
- The ID test has not been rerun on the EgoBody recordings. One 20 s spot check of the UDP output (20210907_S04_S03 master) showed both people keeping IDs 1 and 2 throughout (597 packets each).
- **False detection.** In `egobody_..._20210907_S04_S03_01_master` the frame model also detects the empty chair in front of the camera as a third person:
  - confidence about 0.72 on average, against 0.98 for the real people;
  - the whole "body" is lower than 0.41 m.

  The trained model is unchanged; not filtered yet.
