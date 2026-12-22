# Baseline to beat: EgoBody run (2026-12-07)

The model in the app now: **pose-run step 10000** (`_archive/depth_pose_step10000_final.pt`).
All numbers are on people never used in training, scored on every frame. Lower is better (mm) unless noted.
"Azure" = the Azure Kinect Body Tracking SDK skeletons recorded live on the same frames (with IR).

## 1. UNIPD, held-out subjects 1-2, all cameras (15,131 frames, Xsens suit = truth)

Each frame's skeleton is aligned to the suit (rotation + position) before measuring, as for Azure.

| | Ours | Azure |
|---|---|---|
| **All frames, 12 joints** | **46.6** | 63.6 |
| Legs (knees + ankles) | 43.9 | 60.5 |
| Facing the camera | 41.7 | 61.0 |
| Side view | 55.6 | 76.8 |
| Facing away | 47.6 | 59.7 |

Per joint:

| Joint | Ours | Azure |
|---|---|---|
| L hip | 33 | 45 |
| R hip | 34 | 45 |
| L knee | 38 | 45 |
| R knee | 39 | 45 |
| L ankle | 50 | 79 |
| R ankle | 48 | 74 |
| L shoulder | 33 | 54 |
| R shoulder | 34 | 49 |
| L elbow | 43 | 68 |
| R elbow | 49 | 69 |
| L wrist | 73 | 97 |
| R wrist | 84 | 95 |

Per motion:

| Motion | Ours | Azure |
|---|---|---|
| Bend | 43.6 | 62.9 |
| Crossed arms | 51.1 | 67.6 |
| Jog | 60.1 | 61.8 |
| Jump | 51.4 | 58.4 |
| N-pose | 28.7 | 55.0 |
| Point | 51.8 | 62.3 |
| Sit | 40.9 | 65.3 |
| Squat | 61.1 | 85.2 |
| T-pose | 36.8 | 81.7 |
| Throw | 50.7 | 58.4 |
| Walk | 48.2 | 60.6 |
| Wave | 44.4 | 56.9 |

## 2. UNIPD, held-out subjects 1-2, front camera clips (1,439 frames)

| | Ours | Azure |
|---|---|---|
| All, 12 joints | **51.2** | 67.3 |
| Legs | 53.5 | 77.4 |
| Wrong foot (share of frames, lower is better) | 10.3% | 15.5% |
| Jog | 51.2 | 62.1 |
| Jog: wrong foot | 10.6% | 3.3% |
| Walk | 45.6 | 67.7 |
| Jump | 40.0 | 61.6 |
| Squat | 66.7 | 88.6 |
| Bend | 45.9 | 58.8 |

Per joint (L/R): hips 45/44, knees 49/53, ankles 55/57, shoulders 38/39, elbows 43/43, wrists 67/82.
Azure: hips 55/53, knees 58/64, ankles 92/95, shoulders 53/48, elbows 56/54, wrists 87/91.

## 3. UNIPD, subjects 3-4 clips (1,561 frames; re-timed suit)

| | Ours | Azure |
|---|---|---|
| All, 12 joints | **35.7** | 47.2 |
| Legs | 30.7 | 39.9 |

Per joint (L/R): hips 24/22, knees 28/26, ankles 39/31, shoulders 33/27, elbows 37/42, wrists 56/64.
Azure: hips 39/40, knees 31/31, ankles 53/44, shoulders 28/36, elbows 57/61, wrists 75/72.

## 4. Arm test (subjects 1-2, all cameras, 15,131 frames)

| | Ours | Azure |
|---|---|---|
| Arm on the person in depth (share, higher is better) | **94.7%** | 91.0% |
| L elbow | 43.5 | 67.9 |
| R elbow | 49.2 | 68.8 |
| L wrist | 73.1 | 97.0 |
| R wrist | 83.7 | 95.0 |

## 5. EgoBody, held-out people S24 S25 S31 S32 S33 S34 (two people per frame, all cameras)

New test. There's no Azure SDK result here: EgoBody didn't record it.

35,436 frames, 70,837 people. The labels are EgoBody's multi-camera SMPL-X fits, moved onto our joint definition with the model's learned offsets.

| | Ours |
|---|---|
| **12 joints, each person aligned to the truth (as UNIPD)** | **84.8** |
| People found (higher is better) | 96.1% |
| False people per frame | 0.27 |
| Pelvis position error | 62 |
| All core joints, pelvis-aligned only (no rotation) | 118 |

12 joints after alignment:

| Joint | Ours |
|---|---|
| L hip | 68 |
| R hip | 65 |
| L knee | 86 |
| R knee | 80 |
| L ankle | 96 |
| R ankle | 100 |
| L shoulder | 63 |
| R shoulder | 64 |
| L elbow | 78 |
| R elbow | 80 |
| L wrist | 116 |
| R wrist | 121 |

Every joint, pelvis-aligned only. "Hidden" means the sensor can't see the joint (furniture, the other person, the person's own body):

| Joint | All | Visible | Hidden | Share hidden |
|---|---|---|---|---|
| nose | 89 | 87 | 111 | 9% |
| l_eye | 91 | 88 | 128 | 8% |
| r_eye | 90 | 88 | 120 | 8% |
| l_ear | 87 | 85 | 104 | 9% |
| r_ear | 81 | 79 | 105 | 6% |
| l_sho | 88 | 87 | 91 | 19% |
| r_sho | 89 | 88 | 95 | 22% |
| l_elb | 125 | 111 | 156 | 31% |
| r_elb | 129 | 123 | 144 | 31% |
| l_hip | 42 | 41 | 42 | 64% |
| r_hip | 42 | 43 | 41 | 62% |
| l_knee | 115 | 98 | 167 | 24% |
| r_knee | 121 | 103 | 163 | 30% |
| l_ank | 140 | 126 | 173 | 29% |
| r_ank | 143 | 130 | 197 | 20% |
| l_btoe | 176 | 167 | 189 | 40% |
| l_stoe | 166 | 160 | 179 | 32% |
| l_heel | 143 | 122 | 168 | 45% |
| r_btoe | 174 | 164 | 193 | 34% |
| r_stoe | 169 | 153 | 201 | 33% |
| r_heel | 142 | 126 | 168 | 39% |
| r_wri | 174 | 165 | 193 | 33% |
| l_wri | 165 | 161 | 174 | 32% |
| neck | 63 | 62 | 83 | 6% |
