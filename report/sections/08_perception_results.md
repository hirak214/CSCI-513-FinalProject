# 8.x Perception results

*Owner: Shubham Kulkarni. Every number in this subsection is filled from `results/perception/summary.json`
by `report/fill_numbers.py`; none are typed by hand.*

## 8.x.1 Detector on real SAR imagery (T-PER-2)

**Data and protocol.** HERIDAL [ref] is a public set of aerial photos, about 4000 x 3000 px each, taken
from UAVs over Croatian wilderness, with a box for every person. We split the official training photos by
*photo*, not by tile, so no tile of one photo can land in two splits:
- 10% for validation;
- 15% kept apart as the source of the people we paste into the simulator (section 4.2);
- the rest for training.

The official test split of 101 photos is untouched. It was evaluated **once**, after the model and the
confidence threshold were fixed.

**Training.** We fine-tuned YOLO11-s [ref] from COCO weights on 1024 px training tiles (20% overlap, 25%
of empty tiles kept), with full rotation and both flips, on one NVIDIA GeForce RTX 4070 Ti SUPER. Training ran in two
stages:
- **Stage 1**: 14 epochs. The optimizer chosen automatically (AdamW, learning
  rate 0.002) made validation scores swing widely, and early stopping ended the stage.
- **Stage 2**: 25 epochs from the best stage-1 checkpoint, with AdamW at
  learning rate 0.0005 on a cosine decay and mosaic augmentation switched off for the last 8 epochs.

In total this took 39 epochs and 1.1 GPU hours.
Three checkpoints were candidates: stage-1 best, stage-2 best and stage-2 last. We kept the one with the
highest AP50 on the full **validation** photos (`data/models/selected.json`).

**Inference and threshold.** Each full photo is run as 1024 px slices with 20% overlap (SAHI [ref]),
merged by NMS. The operating threshold is the one that maximises F1 on the *validation* photos, for the selected
checkpoint: 0.367 (validation F1 0.755).

**Result on the official test split** (101 photos,
337 people):

| Metric | Value | Target |
|---|---|---|
| AP50 (VOC all-point) | 0.751 | ≥ 0.50 (pass) |
| AP50 (pycocotools, cross-check) | 0.750 | |
| Precision at threshold | 0.801 | reported |
| Recall at threshold | 0.715 | reported |
| Highest recall at any threshold | 0.852 | |
| Time per 4000 x 3000 photo (GPU, median) | 0.31 s | |

Per-image visual samples, with ground truth in green and detections in red, are in
`runs/detect_eval/test/vis/`.

## 8.x.2 From real photos to simulated frames: a detection gap

The same detector finds people far less often in simulated scout frames than in real HERIDAL photos. This
is the main limit on what the swarm can find, so we measured it on **tuning** seeds before any held-out run.

**Why.** At 40 m the scout camera resolves 3.8 cm per pixel, so a person is about 40 px long. HERIDAL
photos resolve about 2.2 cm per pixel (an assumed value, see section 9), so people there are about 66 px.
The LINZ ground is 10 cm imagery, upsampled and soft, and pasted people are blurred to match it. People
in muted clothing were the ones never detected; people in bright clothing were found in most frames.

**What we tried, on tuning seeds only** (`results/perception/appearance_sweep*.json`,
`threshold_sweep_*.json`):
- **Larger inference size and a sharper composite.** Upsampling frames at inference made no difference.
  Removing the blur raised per-frame detection only slightly.
- **A 1920 x 1440 camera with the same field of view.** It raised per-frame detection, but also raised
  background false alarms on the upsampled LINZ ground: many more false tags for the same share of
  victims reached (`threshold_sweep_cam1920.json`). We kept the 1280 x 960 camera.
- **Switching off colour blending.** No gain.
- **A lower per-frame threshold on the scouts.** This mattered most. Scouts fuse several frames into one
  tag and calibrate its confidence, so their per-frame threshold need not equal the HERIDAL one.

Mission-level effect of the scout threshold on 5 small tuning
missions (victims that get at least one true tag, and false tags per mission):

| Scout threshold | Victims reaching a true tag | True tags / mission | False tags / mission |
|---|---|---|---|
| 0.1 | 0.725 | 13.0 | 197.2 |
| 0.2 | 0.675 | 10.8 | 89.6 |
| 0.367 (HERIDAL val) | 0.525 | 7.4 | 25.0 |

We set the scout threshold to **0.2**. The HERIDAL threshold
(0.367) stays the operating point we report for T-PER-2.

**What this means for the swarm.** With one look per area, the victims missing from the table's second
column never produce a detection. Re-looks by other scouts or from other directions are the only way to recover them. Victim
recall in section 8 should be read with that ceiling in mind.

## 8.x.3 Does the detector see people, or pasted objects? (shortcut test)

Pasting real people into real imagery has a known risk: the detector may learn "something was pasted
here" instead of "this is a person". We tested this on a tuning seed with three renders of the same
mission:
- **A**: bare ground;
- **B**: only pasted distractors (debris, clothing, gear);
- **C**: only pasted people.

All three use the same blending.

| Render | Objects | Detected fraction | Unmatched detections per frame |
|---|---|---|---|
| A bare | 0 | n/a | 0.174 |
| B distractors only | 198 | 0.035 | 0.174 |
| C people only | 196 | 0.245 | 0.197 |

Verdict (decided before running: pass if B < half of C): **PASS: pasted non-person objects are rarely detected**.

## 8.x.4 Geotag accuracy in simulation (T-PER-3)

**Setup.** We ran 45 missions on held-out seeds (1000, 1001, 1002, 1003, 1004) across
small, medium and large maps, with these settings:
- rendered frames and the real detector;
- people pasted from the held-out crop pool, which the detector never saw;
- the consumer GNSS and AHRS noise of section 4.1.

A tag is scored against the true victim it was built from: the majority ground-truth person under its
detections. Tags built mostly from distractors or clutter are false tags, not geotag errors. They are
counted in 8.x.5.

| Quantity (simulation) | Median | 90th percentile | n |
|---|---|---|---|
| Per-look tag error | **2.35 m** | 4.50 m | 554 |
| Single-detection error | 2.46 m | 4.57 m | 1207 |

T-PER-3 (median ≤ 3.0 m with pose noise on): **pass**.

Error is dominated by GNSS position error (2.12 m per axis), which is correlated over 60 s and so is
shared by all the frames of one look. Fusing a look's detections removes the pixel and attitude noise but
cannot remove the GNSS bias. This is why a tag is only modestly better than a single detection. Merging
tags across scouts and across looks (the coordinator's job, section 5) averages independent GNSS errors.

![Figure 8.x: geotag error](../../results/perception/geotag_error.png)

## 8.x.5 Detection and confidence inside the simulator

- **Per-frame detection** over all held-out perception runs (simulation): pooled precision
  0.038, mean per-run recall
  0.368. A person counts as found in a frame if a detection centre
  falls in their box.
- **Tag confidence (T-PER-4).** Every tag carries a confidence in [0, 1] (schema test in
  `tests/test_perception.py`; all held-out tags in range: pass).
  - The confidence comes from a logistic model on three features: mean detector score, hit ratio and
    number of hits. It is fitted on tuning runs only.
  - On 18269 held-out tags
    (406 per mission), the share that were real people is
    0.030.
  - The confidence is honest: expected calibration error 0.026.
  - It carries little information. Its Brier skill score against always guessing the base rate is
    0.008 (0 = no better, 1 = perfect). On tuning tags, no
    single feature separates real from false tags well (`fit_sensor_model`; see 8.x.2 for why).
  - **Consequence for the coordinator.** The highest confidence of any held-out tag is
    0.39, and 0
    tags reach 0.5. A coordinator that reports a victim only when one tag is more likely real than not
    (our static-sector baseline) reports nothing. Evidence has to be **combined** across tags, scouts
    and looks, for example by fusing log-odds of overlapping tags and sending confirmation looks
    (T-COORD-3), before any location is more likely a person than not.
- **Fast-mode sensor model.** For falsification, frames and the detector are replaced by a sensor model
  *measured* from the real detector on tuning runs. It records P(detect | person in view) =
  0.414, P(detect | distractor in view) =
  0.039, 0.450 clutter
  detections per frame, and the score distribution of each.
