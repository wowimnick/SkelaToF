<div align="center">

<img src="app/SkelaToF/Assets/app_logo.png" width="96" alt="SkelaToF logo">

# SkelaToF

**Real-time 3D body tracking for depth cameras. An alternative to the Azure Kinect Body Tracking SDK, built for the Orbbec Femto Bolt.**

![Platform](https://img.shields.io/badge/platform-Windows%2010%20%7C%2011-0078D4)
![Sensor](https://img.shields.io/badge/sensor-Orbbec%20Femto%20Bolt-1b64be)
![GPU](https://img.shields.io/badge/GPU-NVIDIA%20RTX%20%2F%20GTX%2016-76B900)
![TensorRT](https://img.shields.io/badge/inference-TensorRT%20FP16-76B900)
![Python](https://img.shields.io/badge/engine-Python%203.11-3776AB)
![WinUI 3](https://img.shields.io/badge/app-WinUI%203%20%7C%20.NET%208-512BD4)
![Status](https://img.shields.io/badge/status-beta-f47230)

<img src="docs/images/demo.gif" width="860" alt="Depth camera input on the left, tracked 3D body on the right, during a jump and a squat">

[Results](#-results) · [How it works](#-how-it-works) · [Setup](#-setup) · [Use the output](#-use-the-output) · [Coming from Azure Kinect](#-coming-from-azure-kinect) · [Limits](#-known-limits)

</div>

---

## ✨ What it is

SkelaToF turns the depth image of a time-of-flight camera into 3D skeletons, live, for several people at once. It uses
no colour image, so it also works in the dark.

- 🦴 **30 joints per person in 3D**, in metres, in real-world floor coordinates
- 👥 **Up to 6 people**, with IDs designed to survive people crossing or hiding each other
- ⚡ **110–127 fps** for the whole pipeline on an RTX 5060, about four times what a 30 fps sensor needs
- 🎮 **Simple output:** JSON over UDP, ready for Unity, Unreal or your own code
- 🖥️ **A full Windows app:** setup, floor calibration, play area, 3D viewer, diagnostics and tray mode
- 🧪 **Trained first on simulated depth**, then refined on real recordings

## 🏆 Results

| | SkelaToF | Azure Kinect Body Tracking SDK |
|---|---|---|
| Joint error, motion-capture reference | **45.8 mm** | 63.6 mm |
| People found in two-person scenes | **99.9%** | 85.4% |
| Left and right foot swapped (front-camera clips) | **7.8%** | 15.5% |
| Pelvis position error | 58 mm | **48 mm** |
| False people per 100 raw frames | 3.9 | **0.07** |

All results are on people never used in training, scored on every frame.

<img src="docs/images/accuracy_overview.png" width="820" alt="Joint error compared with the Azure Kinect SDK on four test sets">

<details>
<summary><b>Accuracy for each motion</b></summary>
<br>
<img src="docs/images/accuracy_motion.png" width="820" alt="Joint error for twelve motions">
</details>

<img src="docs/images/found_people.png" width="820" alt="Share of people found">

### Speed

<img src="docs/images/inference_speed.png" width="820" alt="Model latency by inference backend">

| Whole pipeline, RTX 5060 | Throughput | Time per frame (mean) |
|---|---|---|
| Engine only, 1–3 people | 110–127 fps | 7.6–8.2 ms |
| App window open | 96–98 fps | 9.2–9.5 ms |
| 3D viewer open | 83 fps | 11.1 ms |

### Stability

<img src="docs/images/jitter.png" width="820" alt="Jitter with and without the temporal network">

**False people:** in a test of 252,305 frames across 25 camera settings, the tracker output had **no false people** in
any real recording or normally mounted scene when the settings were right. The exceptions were steep mounts at
2.5–3.5 m, covered under [Known limits](#-known-limits).

<details>
<summary><b>How these numbers were measured</b></summary>

- **Motion-capture reference:** [UNIPD-BPE](https://doi.org/10.3390/data7060079), real Azure Kinect depth with an Xsens
  suit as truth. 15,131 frames of held-out subjects 1–2. Azure's skeletons were recorded live, with infrared; SkelaToF
  used depth only.
- **Two-person scenes:** EgoBody held-out people, 35,436 frames. EgoBody has no infrared, so the Azure SDK ran offline
  on synthetic IR. On UNIPD that costs it about 7 mm.
- **Joint error:** mean over 12 joints, after aligning each skeleton to the truth (rotation and position).
- **Full reports:** [accuracy](docs/reports/accuracy-results.md) · [per-joint baseline](docs/reports/accuracy-baseline.md) ·
  [inference benchmark](docs/reports/inference-benchmark.md) · [false-detection test](docs/reports/false-detection-test.md)

</details>

## 🖼️ The app

<table>
<tr>
<td width="50%"><img src="docs/images/app_overview.png" alt="Overview page"><br><sub><b>Overview:</b> live depth, speed and status</sub></td>
<td width="50%"><img src="docs/images/app_calibration.png" alt="Calibration page"><br><sub><b>Calibration:</b> automatic floor, game axes and play area</sub></td>
</tr>
<tr>
<td colspan="2"><img src="docs/images/app_viewer.png" alt="3D debug viewer"><br><sub><b>3D viewer:</b> tracked bodies, point cloud, sensor position and playback</sub></td>
</tr>
</table>

## 🧠 How it works

```mermaid
flowchart LR
    A["Femto Bolt<br/>depth + IR, 30 fps"] --> B["Undistort<br/>and flip"]
    B --> C["Frame model<br/>ViT-S, TensorRT"]
    C --> D["Floor and world<br/>coordinates"]
    D --> E["ID tracker"]
    E --> F["Temporal<br/>network"]
    F --> G["UDP JSON<br/>your app or game"]
    F --> H["Windows app<br/>3D viewer"]
```

1. **One pass for everyone.** The model sees the whole frame once, so more people add very little time.
2. **Three inputs:** depth, the difference from an empty-room capture, and infrared. The last two are optional.
3. **Measured where possible.** Visible joints combine a heatmap with the sensor's own depth. Hidden joints are predicted.
4. **IDs that hold.** The tracker works on the floor plan, remembers body proportions, and can recognise someone who
   comes back within 30 seconds.
5. **Smoothing without lag.** A small causal network reduces jitter using past frames only.

```mermaid
flowchart LR
    S["Simulated depth + IR<br/>rooms, furniture, mocap people"] --> T["Train<br/>frame model"]
    R["Real recordings<br/>UNIPD-BPE, EgoBody"] --> T
    T --> V["Score every frame<br/>on held-out people"]
    V --> X["Export<br/>ONNX → TensorRT FP16"]
```

More detail: [design](docs/design.md) · [engineering notes](docs/engineering-notes.md) · [training](training/README.md)

## 🚀 Setup

### What you need

| | |
|---|---|
| **PC** | Windows 10 (1809+) or 11, 64-bit, about 7 GB of disk space |
| **Graphics card** | NVIDIA GTX 16 series, RTX 20 series or newer, 4 GB+ |
| **Driver** | NVIDIA 570 or newer |
| **Camera** | Orbbec Femto Bolt, firmware 1.1.2 or newer (1.1.3 recommended) |

### Option A: the installer

The installer includes the engine, Python, CUDA, TensorRT and the camera library. It is about 2.9 GB, so it isn't stored
in this repository.

1. Run the setup and start **SkelaToF**.
2. Open **License**, copy the machine ID, and import the `.kjtlic` file issued for it.
3. Plug the Femto Bolt into a USB 3 port and its power supply, then press **Connect** on the **Sensor** page.
4. Mount the camera at about chest height with some floor in view. People track best between 1.5 and 4.5 m.
5. Open **Calibration** to check the floor, and set the play area if you want one.

On a graphics card from another generation than the RTX 50 series, the first start takes 1–3 minutes while the model is
built for that card.

### Option B: from source

> [!IMPORTANT]
> The trained weights are **not in this repository**. Without `engine/models/kjt_model.kjm` and a license, the app
> opens and plays depth but doesn't track anyone.

You also need Python 3.11 and the .NET 8 SDK.

```powershell
git clone <this repository>
cd SkelaToF

conda create -n skelatof python=3.11 -y
conda activate skelatof
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements-engine.txt

$env:KJT_PYTHON = (Get-Command python).Source   # the Python the app starts the engine with
cd app\SkelaToF
dotnet build -c Release -p:Platform=x64
.\bin\x64\Release\net8.0-windows10.0.19041.0\win-x64\SkelaToF.exe
```

<details>
<summary><b>Engine only, without the app</b></summary>

```powershell
python engine\kjt_engine.py          # control port 47800, skeletons on UDP 9100
python tools\engine_cli.py status
python tools\engine_cli.py udp 5     # listen for 5 seconds and summarise the packets
```
</details>

<details>
<summary><b>Pack your own model and issue licenses</b></summary>

```powershell
python vendor\kjt_license_tool.py init         # once: creates the signing and model keys in vendor\keys
python vendor\kjt_license_tool.py pack-model   # encrypts the exported engines into engine\models
python vendor\kjt_license_tool.py issue --machine XXXX-XXXX-XXXX-XXXX-XXXX-XXXX --customer "Name" --days 30
```

`init` also replaces the public key in `engine/license_pubkey.py`. Never commit `vendor/keys/`.
</details>

<details>
<summary><b>Build the installers</b></summary>

Needs [Inno Setup 6](https://jrsoftware.org/isinfo.php) and the packed model.

```powershell
python packaging\make_package.py --setup    # full installer
python packaging\make_package.py --update   # small update for an existing install
```
</details>

## 🎮 Use the output

One JSON datagram per frame goes to `127.0.0.1:9100`. You can change the address on the **Output** page.

```json
{"v": 1, "seq": 123, "t_us": 4123456, "fps": 30.0, "coord": "unity_lh_yup_m",
 "people": [{"id": 3, "slot": 1, "state": "tracked", "uncertain": false, "conf": 0.94, "height": 1.32,
             "joints": [[0.12, 1.05, 2.90, 0.98]]}]}
```

Each person has 30 joints as `[x, y, z, confidence]`, in metres, left-handed with Y up (Unity's convention).

```python
import json, socket

s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.bind(("127.0.0.1", 9100))
while True:
    for p in json.loads(s.recv(65536))["people"]:
        x, y, z, conf = p["joints"][0]          # joint 0 = nose
        print(f"person {p['id']}: nose at {x:.2f}, {y:.2f}, {z:.2f} m")
```

The joint order is in [`engine/skeleton.py`](engine/skeleton.py).

## 🔁 Coming from Azure Kinect

Microsoft has discontinued the Azure Kinect DK. The Orbbec Femto Bolt is a common replacement, with the same style of
depth sensor. SkelaToF covers the body-tracking part.

| | SkelaToF | Azure Kinect Body Tracking SDK |
|---|---|---|
| Joints per person | 30 | 32 |
| Hand joints | wrists only | hand, hand tip and thumb |
| Joint rotations | not yet | yes |
| Integration | UDP JSON, any language | C / C# library |
| Needs infrared | optional | yes |
| Operator app, floor and play-area setup | included | no |

- **Camera support:** live capture uses Orbbec's K4A wrapper, so it runs on the Femto Bolt. A live Azure Kinect DK isn't
  supported by the bundled library.
- **Not a drop-in replacement:** it doesn't implement the `k4abt` API.

## 📁 Repository layout

```text
app/          Windows operator app (WinUI 3, C#)
engine/       tracking engine: capture, model, floor, IDs, smoothing, output
training/     simulator, datasets, training, evaluation and export
tests/        robustness tests: camera settings, mounting, poses
tools/        command-line client, recording tools, simulated Femto Bolt
packaging/    installer and bundled runtime
vendor/       license issuing tool (keys are never committed)
third_party/  Orbbec K4A wrapper (MIT)
docs/         design, notes, reports and charts
```

No camera at hand? [`tools/fake_bolt`](tools/fake_bolt) builds a stand-in that plays a recording as a live Femto Bolt.

## ⚠️ Known limits

- **Raised legs** are the weakest poses. The mean error is 11–14 cm in simulation, against 5.5 cm for normal standing.
- **More than 2–3 people** hasn't been verified: the real training data has at most two people at a time.
- **Steep, high mounts** (2.5–3.5 m, looking down 30° or more) can mistake objects such as potted plants for a person.
  This happened in 4 of 12 simulated rooms.
- **An upside-down camera** needs both flips switched on. The Sensor page has a check for it.
- **Graphics cards:** measured on an RTX 5060 only.

## 📚 Credits and licences

| Used for | Source |
|---|---|
| Body model in the simulator | [SAM 3D Body](https://github.com/facebookresearch/sam-3d-body) / MHR, Meta (SAM License) |
| Real training and test data | UNIPD-BPE (CC0), HA4M (CC BY 4.0), EgoBody (research only) |
| Motion and people in the simulator | CMU MoCap, AMASS, SMPL-X, BEDLAM 2.0 (the last three non-commercial) |
| Camera library | [OrbbecSDK K4A Wrapper](https://github.com/orbbec/OrbbecSDK-K4A-Wrapper) (MIT) |

> [!WARNING]
> Some of the training data is licensed for **research and non-commercial use only**. Treat the current trained weights
> the same way.

The code has no open-source licence yet, so all rights are reserved. The demo and screenshots use UNIPD-BPE recordings.
Azure Kinect is a trademark of Microsoft and Femto Bolt a product of Orbbec. This project isn't affiliated with either.

<sub>Keywords: Azure Kinect body tracking alternative, Azure Kinect replacement, Orbbec Femto Bolt body tracking, k4abt
alternative, depth camera skeleton tracking, multi-person 3D human pose estimation, time-of-flight, markerless motion
capture, Unity body tracking, TensorRT.</sub>
