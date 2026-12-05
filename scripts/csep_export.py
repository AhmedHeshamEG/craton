"""Copy the CSEP California cross-exam scores into results/csep/crossexam.json for the site.

    python scripts/csep_export.py path/to/results/crossexam/state.json

The cross-exam itself (scripts/crossexam.py on the phase/laws branch) replays the Field on the daily
forecasts CSEP archived live in California (Serafini et al. 2025, Zenodo), M3.95+, three boxes,
and scores every model per quake against our own ETAS. This keeps only what the page shows.
"""

import json
import sys
from pathlib import Path

KEEP = {
    "field_seen": "Craton (the Field)",
    "field_unseen": "Craton without California",
    "etas": "ETAS (ours)",
    "csep:ETAS-HWMd3": "ETAS-HW (Helmstetter, Werner)",
    "csep:K3Md3": "K3",
    "csep:STEP": "STEP (Gerstenberger)",
    "csep:ETAS": "ETAS (Zhuang, CSEP)",
    "csep:KJSSOneDayCalifornia": "KJSS one-day (Kagan, Jackson)",
}


def main() -> None:
    st = json.loads(Path(sys.argv[1]).read_text("utf-8"))["csep"]
    src = "scripts/crossexam.py (phase/laws), CSEP archive: Serafini et al. 2025"
    out = {"source": src, "windows": []}
    for key in ("long", "late"):
        w = st[key]
        seeds = (w.get("field_seeds") or {}).get("field_seen", 1)
        rows = [
            {
                "id": k,
                "name": n,
                "bits": round(w["models"][k]["gain_vs_ours"], 4),
                "lo": round(w["models"][k]["lo"], 4),
                "hi": round(w["models"][k]["hi"], 4),
            }
            for k, n in KEEP.items()
            if k in w["models"]
        ]
        out["windows"].append(
            {
                "key": key,
                "window": w["window"],
                "quakes": int(w["quakes"]),
                "seeds": seeds,
                "rows": rows,
            }
        )
    dst = Path(__file__).resolve().parents[1] / "results" / "csep" / "crossexam.json"
    dst.write_text(json.dumps(out, indent=1) + "\n", "utf-8")
    print(dst, [(w["key"], w["seeds"]) for w in out["windows"]])


if __name__ == "__main__":
    main()
