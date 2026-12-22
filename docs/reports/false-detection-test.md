# False-detection test: camera settings and environments

Date: 2026-12-17. Engine: the installed beta's model (EgoBody fine-tune, step 15000), run through the engine's own
pipeline: frame model → floor → tracker → temporal net → output. Every frame of every clip was scored on the GPU.
In total: 25 settings, 1,215 runs and 252,305 frames.

**How to read the numbers.** The main measure is **false person-seconds per minute**: how long, per minute of running,
an extra person that isn't there is sent to the game.
- 0 means the game never saw a false person.
- 60 would mean one false person present the whole time.

"Raw" detections are what the frame model finds before the tracker. The tracker needs 5 frames in a row to confirm a
person, so raw flickers mostly never reach the game.

## Test material

| Environment | What it is | Frames | Seen in training? |
|---|---|---|---|
| Empty office | real Azure Kinect, desks and chairs, depth + IR | 303 | yes (used as a background) |
| Empty hall | real Azure Kinect UNIPD hall, people removed from the frames, real noise kept | 1,439 | room yes, empty no |
| 1 person, hall | real, UNIPD subjects 1–2: bend, jog, squat, walk, jump | 1,439 | no (held-out people) |
| 1 person, workshop | real HA4M, person at a workbench, depth + IR | 600 | no (held-out people) |
| 2 people, rooms | real EgoBody, 6 clips | 3,600 | yes (fine-tuning) |
| Simulated rooms | 10 furnished rooms, camera 0.9–2.6 m | 1,500 | same simulator as training |
| Simulated high mounts | 6 rooms, camera 2.5–2.8 m looking down | 900 | same simulator |
| Simulated trampoline parks | 8 parks: dark mesh beds, pads, safety nets, foam pit, no jumpers | 1,200 | same simulator |
| Height/tilt sweep | 28 simulated empty rooms: 0.5 m looking up → 3.5 m looking down 75° | 4,200 | same simulator |

## 1. With correct settings: no false people in normal setups

- **Real recordings: 0 false person-seconds everywhere.** This covers empty office, empty hall, 1 person and 2 people.
- **Simulated normal rooms, high mounts and trampoline parks: also 0.** The frame model briefly flickers on objects in
  high-mount rooms (about 2 raw detections per 100 frames) and trampoline parks (about 1 per 100). The tracker filters
  out all of them.
- **Missed people:**
  - 3–5% of frames are missed in the people clips;
  - most of these are the first frames after someone walks in (the 5-frame confirmation) and moments of heavy
    occlusion.

## 2. Mistakes that do no harm

These all gave **0 false person-seconds** in every environment, with no extra missed people:

| Mistake | Result |
|---|---|
| Horizontal flip switched on by mistake (mirror image) | fine |
| Upside-down sensor with both flips correctly on | identical to upright |
| Distance range widened to 0.3–8 m | fine |
| Detection threshold 0.25 or 0.5 instead of 0.35 | fine (raw flicker changes a little, the output doesn't) |
| Focal length off by 8% (wrong calibration) | fine |
| IR 5× darker or 5× brighter (gain / exposure) | fine |
| Passive IR mode (no illumination, only noise) | fine |
| Sensor at half the frame rate the engine expects | fine (misses rise from 3% to 5%) |
| Strong ambient light / multipath noise (10% dropouts, flying pixels) | fine |
| Camera rolled sideways 5° or 10° | fine everywhere |
| Background captured, then the camera nudged | fine |
| Background captured with people in view | fine |
| Background from a different room | 1.6 s/min in trampoline parks, 0 elsewhere |

## 3. Mistakes that cause false people

| Mistake | False person-seconds per minute | Also |
|---|---|---|
| **Sensor upside down, flips left off** | **up to 34** (2-person rooms); 17–18 in high-mount rooms and trampoline parks; 6 in normal rooms | 36–72% of real people missed |
| **Sensor mounted on its side (90°)** | 3–10 in simulated rooms | 80–98% of real people missed |
| **Camera rolled 20–30°** (crooked bracket) | 5–11 in simulated rooms; 0 in real recordings | misses unchanged |
| **Lens calibration missing** (no undistortion) | 20 in 2-person rooms | a sliver of wall at the image edge becomes a person |
| **"Use IR" switched off** | 10 in high-mount rooms; 13–56 at steep mounts; 0 in normal rooms | a thin vertical edge becomes a person |
| **Farthest distance cut to 3.5 m** | 5 in the workshop clip | a duplicate skeleton on a real person; 22% of people missed in the 2-person rooms |

Pictures are in the internal test folder (not published: some show licensed dataset recordings):
- `upside_down_not_flipped.jpg`: real people seen upside down are split into several broken skeletons.
- `sideways.jpg`: a chair seen sideways becomes a person.
- `no_lens_calibration.jpg`: the left-edge wall becomes "id 3".
- `ir_off.jpg`: a door edge becomes a person.
- `range_short_duplicate.jpg`: a second skeleton appears on the worker's arm.

**Which of these can really happen with the Femto Bolt:**
- **Upside down without flips: yes, easily.** This is the biggest real risk. The app has an "Is the sensor upside
  down?" check, but it only runs when someone presses the button. Nothing warns automatically.
- **Sideways or crooked mounting: yes.** The same check covers sideways, but also only on the button. Nothing checks roll.
- **Missing lens calibration: no for the live sensor.** The engine reads the calibration from the Bolt and refuses to
  start if it can't. It can only happen with a recording that has no calibration stored.
- **IR off, or range cut short: only if someone changes those settings.** The defaults (IR on, 0.5–6 m) are the safe
  ones.

## 4. Camera height and tilt sweep (simulated empty rooms, correct settings)

| Mount | False person-seconds per minute | Rooms with a false person |
|---|---|---|
| 0.5 m, looking up 10° | 0 | 0 of 4 |
| 0.5 m, level | 0 | 0 of 4 |
| 1.5 m, down 15° | 0 | 0 of 4 |
| 2.5 m, down 30° | 29 (one room) | 1 of 4 |
| 3.0 m, down 45° | 0 | 0 of 4 |
| 3.5 m, down 60° | 27 | 2 of 4 |
| 3.5 m, down 75° | 12 | 1 of 4 |

- **Low and normal mounts are clean.**
- **Steep high mounts are a weak spot.** 4 of the 12 rooms at 2.5–3.5 m had one false person almost all the time
  (`steep_mounts_correct_settings.jpg`):
  - three were **potted plants seen from above**, which look like a crouching person from that angle;
  - the fourth was an object cut off at the top edge of the image.
- **An empty-room background capture did not remove them.**
- **Turning IR off makes steep mounts much worse** (13–56 s/min).
- **Camera roll interacts with height.** It is harmless up to 10° everywhere, but at 20–30° normal-height rooms also
  start to show false people.

## 5. Limits of this test

- **No real Femto Bolt, no real trampoline park, no real steep mounts.** The simulated scenes come from the same
  simulator the model was trained with, so they are probably easier than real ones. The plant result is about the
  simulator's plant shapes; real plants from above weren't tested.
- **Real empty rooms are only two** (office, hall), and the office was used in training.
- **People under steep mounts couldn't be tested.** The simulator's pose library is no longer on disk, so it can only
  render empty scenes. Misses at steep mounts are unmeasured.
- **Thresholds were only checked on this data.** In a real deployment the main tuning knob for false people is the
  tracker, not the detection threshold.

## 6. Recommendations (in order of value)

1. **Automatic mounting warning from the accelerometer.** The live Bolt already reports gravity, and the engine already
   uses it for the floor. Warn when the sensor is upside down without flips, on its side, or rolled more than about
   15°. This removes the biggest real risk at almost no cost.
2. **Recommend a mount of 3 m or lower, tilted down at most about 45°, in the setup guide.** Also suggest using the
   play-area filter for steep mounts: it drops anything outside the play area (plants, edge objects).
3. **Lock or warn on "Use IR" off and a maximum distance below 5 m.** Both only hurt.
4. **Before customers, test one real steep mount** (or a real trampoline park recording) when a Bolt is available.

Test code: `tests/robustness/`:
- `fp_test.py` runs the tests;
- `fp_viz.py` makes the pictures;
- `prep_*.py` build the test scenes.

Raw results: `<KJT_TEST_OUT>\fp_test\results.jsonl`.
