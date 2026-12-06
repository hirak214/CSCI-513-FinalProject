# Fitted perception parameters (committed copies)

Copies of small files produced on Shubham's machine, so that teammates without `data/` get the same
behaviour. Loaders read `data/...` first and fall back to these.

| File | Produced by | Used by |
|---|---|---|
| `sensor_model.json` | `swarm.evaluation.fit_sensor_model` on tuning seeds | fast mode (`--no-frames`) |
| `calibration.json` | same | tag confidence (`swarm/perception/tagger.py`) |
| `scout_threshold.json` | `swarm.evaluation.threshold_sweep` on tuning seeds | scouts' per-frame detector threshold |
| `threshold.json` | `training/select_model.py` on HERIDAL validation | T-PER-2 operating point |
| `selected.json` | `training/select_model.py` | record of the detector checkpoint choice |

The detector weights (`data/models/heridal_y11s_t1024_best.pt`, ~19 MB) are not in git. Rendered-frame
missions need them; fast mode does not.
