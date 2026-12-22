# EgoBody run: results (2026-12-07)

**Best checkpoint: step 15000** → `<KJT_DATA>\egobody_run\step15000.pt` (steps 10000–14000 kept alongside).
Started from the app model (pose-run step 10000). Mix: EgoBody 45% / UNIPD 20% / simulated 35%. Stopped at 15,000 of 16,000 steps (learning rate ~1% of peak).
Baselines: `BASELINE_egobody_run.md`. All numbers are on people never trained on, every frame. Lower is better (mm) unless noted.

## EgoBody held-out people (S24 S25 S31–S34, two per frame, 35,436 frames)

| | App model | **Step 15000** | Azure SDK* |
|---|---|---|---|
| 12 joints, all people | 84.8 | **66.6** | – |
| 12 joints, on the people Azure found (85%) | – | **63.2** | 70.5 |
| People found (higher is better) | 96.1% | **99.9%** | 85.4% |
| False people per 100 frames | 27 | 3.9 | **0.07** |
| Pelvis position | 62 | 58 | **48** |
| All core joints, pelvis-aligned | 118 | **82** | – |

*Azure was run offline on the same depth frames; EgoBody has no IR, so it got IR made from depth (on UNIPD that cost Azure ~7 mm).
On the people both found, ours is more accurate for 60.5% of them. Ours on the 10,272 people Azure missed: 87 mm.

Per joint, 12 joints aligned (L/R):

| Joint | App model | Step 15000 | Azure (people it found) |
|---|---|---|---|
| Hips | 68/65 | 54/53 | **46/46** |
| Knees | 86/80 | **58/62** | 67/68 |
| Ankles | 96/100 | **71/73** | 76/79 |
| Shoulders | 63/64 | **44/44** | 52/54 |
| Elbows | 78/80 | **61/68** | 67/67 |
| Wrists | 116/121 | **103/108** | 113/109 |

## UNIPD held-out subjects (Xsens suit = truth)

| | App model | **Step 15000** | Azure (live, real IR) |
|---|---|---|---|
| Subjects 1–2, all cameras | 46.6 | **45.8** | 63.6 |
| Front-camera clips | 51.2 | **50.6** | 67.3 |
| Wrong foot, front clips | 10.3% | **7.8%** | 15.5% |
| Subjects 3–4 | 35.7 | **34.3** | 47.2 |
| Jog (all cameras) | 60.1 | 59.8 | 61.8 |

## Temporal network (unchanged, `temporal_net.pt`) on held-out UNIPD clips

| Frame model | Frame model alone | + temporal network | Jitter alone → with temporal |
|---|---|---|---|
| App model | 38 | 36 | 42.0 → 15.8 |
| Step 15000 | 37 | **35** | 39.4 → **14.9** |

Same gain with the new frame model: no temporal retraining needed.

## Notes
- Most of the EgoBody gain came in the first 2,000 steps; steps 12000–15000 differ by < 1 mm (test noise).
- Weakest points vs Azure: false people (3.9 vs 0.07 per 100 frames), pelvis position, hips.
- The PC ran out of RAM at 13:05 (training + scoring + Azure run at once); training restarted itself from step 14000, nothing lost. Step 14000's UNIPD scoring was not completed.
