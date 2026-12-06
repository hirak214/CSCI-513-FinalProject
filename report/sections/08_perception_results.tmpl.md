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
of empty tiles kept), with full rotation and both flips, on one {{per:training.gpu}}. Training ran in two
stages:
- **Stage 1**: {{per:training.stage1.epochs}} epochs. The optimizer chosen automatically (AdamW, learning
  rate 0.002) made validation scores swing widely, and early stopping ended the stage.
- **Stage 2**: {{per:training.stage2.epochs}} epochs from the best stage-1 checkpoint, with AdamW at
  learning rate 0.0005 on a cosine decay and mosaic augmentation switched off for the last 8 epochs.

In total this took {{per:training.total_epochs}} epochs and {{per:training.total_hours|.1f}} GPU hours.
Three checkpoints were candidates: stage-1 best, stage-2 best and stage-2 last. We kept the one with the
highest AP50 on the full **validation** photos (`data/models/selected.json`).

**Inference and threshold.** Each full photo is run as 1024 px slices with 20% overlap (SAHI [ref]),
merged by NMS. The operating threshold is the one that maximises F1 on the *validation* photos, for the selected
checkpoint: {{per:threshold.conf}} (validation F1 {{per:heridal_val.best_f1|.3f}}).

**Result on the official test split** ({{per:heridal_test.images}} photos,
{{per:heridal_test.gt_boxes}} people):

| Metric | Value | Target |
|---|---|---|
| AP50 (VOC all-point) | {{per:heridal_test.ap50_voc_allpoint|.3f}} | ≥ 0.50 ({{per:heridal_test.T_PER_2_pass}}) |
| AP50 (pycocotools, cross-check) | {{per:heridal_test.ap50_pycocotools|.3f}} | |
| Precision at threshold | {{per:heridal_test.precision_at_thr|.3f}} | reported |
| Recall at threshold | {{per:heridal_test.recall_at_thr|.3f}} | reported |
| Highest recall at any threshold | {{per:heridal_test.max_recall|.3f}} | |
| Time per 4000 x 3000 photo (GPU, median) | {{per:heridal_test.sec_per_image_median|.2f}} s | |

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

Mission-level effect of the scout threshold on {{per:threshold_sweep.summary.0.runs}} small tuning
missions (victims that get at least one true tag, and false tags per mission):

| Scout threshold | Victims reaching a true tag | True tags / mission | False tags / mission |
|---|---|---|---|
| {{per:threshold_sweep.summary.0.thr}} | {{per:threshold_sweep.summary.0.recall_ceiling|.3f}} | {{per:threshold_sweep.summary.0.true_tags_per_run|.1f}} | {{per:threshold_sweep.summary.0.false_tags_per_run|.1f}} |
| {{per:threshold_sweep.summary.1.thr}} | {{per:threshold_sweep.summary.1.recall_ceiling|.3f}} | {{per:threshold_sweep.summary.1.true_tags_per_run|.1f}} | {{per:threshold_sweep.summary.1.false_tags_per_run|.1f}} |
| {{per:threshold_sweep.summary.2.thr}} (HERIDAL val) | {{per:threshold_sweep.summary.2.recall_ceiling|.3f}} | {{per:threshold_sweep.summary.2.true_tags_per_run|.1f}} | {{per:threshold_sweep.summary.2.false_tags_per_run|.1f}} |

We set the scout threshold to **{{per:scout_threshold.conf}}**. The HERIDAL threshold
({{per:threshold.conf}}) stays the operating point we report for T-PER-2.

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
| A bare | 0 | n/a | {{per:shortcut.A_bare.unmatched_dets_per_frame|.3f}} |
| B distractors only | {{per:shortcut.B_distractors_only.object_instances}} | {{per:shortcut.B_distractors_only.per_object_detection_rate|.3f}} | {{per:shortcut.B_distractors_only.unmatched_dets_per_frame|.3f}} |
| C people only | {{per:shortcut.C_persons_only.object_instances}} | {{per:shortcut.C_persons_only.per_object_detection_rate|.3f}} | {{per:shortcut.C_persons_only.unmatched_dets_per_frame|.3f}} |

Verdict (decided before running: pass if B < half of C): **{{per:shortcut.verdict}}**.

## 8.x.4 Geotag accuracy in simulation (T-PER-3)

**Setup.** We ran {{per:sim_heldout.runs}} missions on held-out seeds ({{per:sim_heldout.seeds}}) across
small, medium and large maps, with these settings:
- rendered frames and the real detector;
- people pasted from the held-out crop pool, which the detector never saw;
- the consumer GNSS and AHRS noise of section 4.1.

A tag is scored against the true victim it was built from: the majority ground-truth person under its
detections. Tags built mostly from distractors or clutter are false tags, not geotag errors. They are
counted in 8.x.5.

| Quantity (simulation) | Median | 90th percentile | n |
|---|---|---|---|
| Per-look tag error | **{{per:sim_heldout.T_PER_3_tag_err_median|.2f}} m** | {{per:sim_heldout.tag_err_p90|.2f}} m | {{per:sim_heldout.n_victim_tags}} |
| Single-detection error | {{per:sim_heldout.det_err_median|.2f}} m | {{per:sim_heldout.det_err_p90|.2f}} m | {{per:sim_heldout.n_victim_dets}} |

T-PER-3 (median ≤ 3.0 m with pose noise on): **{{per:sim_heldout.T_PER_3_pass}}**.

Error is dominated by GNSS position error (2.12 m per axis), which is correlated over 60 s and so is
shared by all the frames of one look. Fusing a look's detections removes the pixel and attitude noise but
cannot remove the GNSS bias. This is why a tag is only modestly better than a single detection. Merging
tags across scouts and across looks (the coordinator's job, section 5) averages independent GNSS errors.

![Figure 8.x: geotag error](../../results/perception/geotag_error.png)

## 8.x.5 Detection and confidence inside the simulator

- **Per-frame detection** over all held-out perception runs (simulation): pooled precision
  {{per:sim_heldout.frame_precision_pooled|.3f}}, mean per-run recall
  {{per:sim_heldout.frame_recall_mean|.3f}}. A person counts as found in a frame if a detection centre
  falls in their box.
- **Tag confidence (T-PER-4).** Every tag carries a confidence in [0, 1] (schema test in
  `tests/test_perception.py`; all held-out tags in range: {{per:sim_heldout.calibration.conf_in_unit_interval}}).
  - The confidence comes from a logistic model on three features: mean detector score, hit ratio and
    number of hits. It is fitted on tuning runs only.
  - On {{per:sim_heldout.calibration.n_tags}} held-out tags
    ({{per:sim_heldout.calibration.tags_per_run|.0f}} per mission), the share that were real people is
    {{per:sim_heldout.calibration.real_frac|.3f}}.
  - The confidence is honest: expected calibration error {{per:sim_heldout.calibration.ece|.3f}}.
  - It carries little information. Its Brier skill score against always guessing the base rate is
    {{per:sim_heldout.calibration.brier_skill|.3f}} (0 = no better, 1 = perfect). On tuning tags, no
    single feature separates real from false tags well (`fit_sensor_model`; see 8.x.2 for why).
  - **Consequence for the coordinator.** The highest confidence of any held-out tag is
    {{per:sim_heldout.calibration.max_conf|.2f}}, and {{per:sim_heldout.calibration.n_conf_ge_half}}
    tags reach 0.5. A coordinator that reports a victim only when one tag is more likely real than not
    (our static-sector baseline) reports nothing. Evidence has to be **combined** across tags, scouts
    and looks, for example by fusing log-odds of overlapping tags and sending confirmation looks
    (T-COORD-3), before any location is more likely a person than not.
- **Fast-mode sensor model.** For falsification, frames and the detector are replaced by a sensor model
  *measured* from the real detector on tuning runs. It records P(detect | person in view) =
  {{per:sensor_model.p_det_person|.3f}}, P(detect | distractor in view) =
  {{per:sensor_model.p_det_distractor|.3f}}, {{per:sensor_model.clutter_per_frame|.3f}} clutter
  detections per frame, and the score distribution of each.
