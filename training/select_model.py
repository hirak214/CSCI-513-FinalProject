"""Pick the detector and its confidence threshold on HERIDAL *validation* photos only (never test).

Each candidate checkpoint is evaluated on the full validation photos with the same SAHI inference used for
the test split. The highest VOC AP50 wins; its best-F1 confidence becomes the operating threshold.

  python training/select_model.py --candidates data/models/stage1_best_e4.pt runs/detect/<s2>/weights/best.pt ...
Writes data/models/selected.json, data/models/threshold.json, and copies the winner to the default detector
path (data/models/heridal_y11s_t1024_best.pt) used by swarm.perception.detector.
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT = REPO / "data" / "models" / "heridal_y11s_t1024_best.pt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", nargs="+", required=True)
    a = ap.parse_args()
    val = REPO / "data" / "heridal_yolo" / "val"
    res = []
    for i, w in enumerate(a.candidates):
        out = REPO / "runs" / "detect_eval" / f"val_cand{i}"
        if not (out / "metrics.json").exists():
            subprocess.run([sys.executable, str(REPO / "training" / "eval_person.py"), "--weights", w,
                            "--images", str(val / "images"), "--labels", str(val / "labels"), "--out", str(out),
                            "--mode", "sahi", "--slice", "1024", "--overlap", "0.2", "--imgsz", "1024",
                            "--device", "cuda:0", "--vis", "6"], check=True, cwd=REPO)
        m = json.loads((out / "metrics.json").read_text())
        res.append(dict(weights=w, eval_dir=str(out.relative_to(REPO)), ap50=m["ap50_voc_allpoint"],
                        best_f1=m["best_f1"], best_f1_conf=m["best_f1_conf"], max_recall=m["max_recall"]))
        print(res[-1], flush=True)
    win = max(res, key=lambda r: r["ap50"])
    conf = round(win["best_f1_conf"], 3)
    shutil.copy2(REPO / win["weights"] if not Path(win["weights"]).is_absolute() else win["weights"], DEFAULT)
    shutil.copytree(REPO / win["eval_dir"], REPO / "runs" / "detect_eval" / "val", dirs_exist_ok=True)
    (REPO / "data" / "models" / "threshold.json").write_text(json.dumps(
        dict(conf=conf, source="best F1 on HERIDAL validation photos (SAHI 1024)", val_best_f1=win["best_f1"]), indent=2))
    (REPO / "data" / "models" / "selected.json").write_text(json.dumps(
        dict(rule="highest VOC AP50 on full HERIDAL validation photos", candidates=res, selected=win["weights"],
             threshold=conf), indent=2))
    print("selected", win["weights"], "threshold", conf)


if __name__ == "__main__":
    main()
