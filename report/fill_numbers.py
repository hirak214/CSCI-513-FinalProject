"""Fill report numbers from result files, so no number in the report is typed by hand (TARGETS rule 3, T-EVAL-2).

Templates are report/sections/*.tmpl.md. A placeholder is {{source:dotted.key|format}}, for example
{{per:heridal_test.ap50_voc_allpoint|.2f}} or {{sim:frames_matrix_45_runs_min|.0f}}. The output is the same
file name without ".tmpl". Missing values stay visible as [[MISSING source:key]]; --strict fails on any.

  python report/fill_numbers.py [--strict]
"""
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SOURCES = {
    "per": "results/perception/summary.json",
    "sim": "results/sim/summary.json",
}
PAT = re.compile(r"\{\{(\w+):([\w.@\-\[\]]+)(?:\|([^}]*))?\}\}")


def lookup(d, key):
    for part in key.split("."):
        if isinstance(d, list):
            d = d[int(part)]
        elif isinstance(d, dict) and part in d:
            d = d[part]
        else:
            return None
    return d


def main():
    strict = "--strict" in sys.argv
    data = {k: json.loads((REPO / v).read_text()) if (REPO / v).exists() else {} for k, v in SOURCES.items()}
    missing = []

    def sub(m):
        src, key, fmt = m.group(1), m.group(2), m.group(3)
        v = lookup(data.get(src, {}), key)
        if v is None:
            missing.append(f"{src}:{key}")
            return f"[[MISSING {src}:{key}]]"
        if isinstance(v, bool):
            return "pass" if v else "miss"
        if isinstance(v, list):
            return ", ".join(map(str, v))
        return format(v, fmt) if fmt else str(v)

    for t in sorted((REPO / "report" / "sections").glob("*.tmpl.md")):
        out = t.with_name(t.name.replace(".tmpl", ""))
        out.write_text(PAT.sub(sub, t.read_text(encoding="utf-8")), encoding="utf-8")
        print("wrote", out.relative_to(REPO))
    if missing:
        print("missing:", *sorted(set(missing)), sep="\n  ")
        if strict:
            sys.exit(1)


if __name__ == "__main__":
    main()
