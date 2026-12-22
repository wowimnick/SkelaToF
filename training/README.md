# Training

| Folder | What it does |
|---|---|
| `sim/` | GPU simulator: random rooms, furniture and people rendered as noisy time-of-flight depth + active IR |
| `data_prep/` | Turns motion capture, body meshes and downloaded datasets into the banks the simulator and trainer read |
| `datasets/` | Loaders for real recordings (UNIPD-BPE, HA4M, EgoBody) and their label alignment |
| `models/` | The frame model, the temporal network and the left/right consistency fix |
| `train/` | Training loops and the run recipes (`finetune_real.sh`, `train_temporal.sh`) |
| `evaluation/` | Every-frame scoring, the Azure Kinect SDK comparison, simulator checks and error diagnostics |
| `export/` | ONNX and TensorRT export, latency and accuracy benchmarks |
| `viz/` | 3D viewer exports, previews and the live training dashboard |

Run everything from this folder, for example `python evaluation/check_sim.py`. `_bootstrap.py` lets any script import
the others by name.

**Not included:** datasets, checkpoints and body models. Each has its own licence, and you download it yourself.
- Set `KJT_DATA` to the folder that holds the processed datasets.
- The simulator's MHR body model comes with [SAM 3D Body](https://github.com/facebookresearch/sam-3d-body). Put its
  checkpoint at `../model.ckpt` and its assets under `../checkpoints/sam-3d-body-dinov3/`.
- SMPL-X people need the SMPL-X models, AMASS and BEDLAM 2.0 (all non-commercial).

Script headers describe their inputs. Some default checkpoint names (`_archive/...`) refer to past runs: pass your own
checkpoint instead.
