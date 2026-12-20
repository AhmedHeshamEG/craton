"""The numbers behind the page's explainer sections, frozen into site/explain.json.

Reads what the Field animation already exported from the trained model (CB-02, Field ``mini``,
seed 0: ETAS and the Field on six days of 2016-17, the daily totals over the 494 test days, the
Field's own attention from the Norcia square, the Amatrice square's memory counters), the coast
(Natural Earth, from the old site/3d/italy.json, kept in explain.json),
and counts the trained checkpoint's weights block by block.

    uv run python scripts/site_explain.py <animation data.json> <checkpoint model.pt>

The site's other numbers come from results/ through scripts/site.py on every push; these come
from one trained model and change only when this script is run again.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "site" / "explain.json"

#: What happened on each mapped day (INGV), shown under the maps.
DAYS = {
    "2016-08-25": "The day after Amatrice (M6.0, 24 Aug, 01:36 UTC)",
    "2016-10-27": "The day after Visso (M5.9, 26 Oct)",
    "2016-10-30": "The day of Norcia (M6.5, 06:40 UTC): the forecast was made the midnight before",
    "2016-10-31": "The day after Norcia",
    "2016-11-01": "Two days after Norcia",
    "2017-01-19": "The day after the four M5+ quakes of 18 Jan 2017 (Campotosto)",
}
#: ETAS's own numbers for CB-02, from the checkpoint's card (results/checkpoints/*/card.md).
ETAS = {
    "mu": 0.5746,
    "K": 0.4767,
    "alpha": 1.225,
    "c": 0.01796,
    "p": 1.186,
    "d": 0.5407,
    "gamma": 0.6945,
    "q": 2.035,
    "b": 1.163,
}


def r(xs, k=3):
    return [round(float(x), k) for x in xs]


def weights(model_pt: Path) -> dict:
    import torch

    m = torch.load(model_pt, map_location="cpu", weights_only=False)["members"][0]
    block = {"inp": 0, "place_proj": 0, "cells.layers.0": 0, "cells.layers.1": 0, "out": 0}
    fixed = 0
    for k, v in m.items():
        if k == "place":
            fixed = v.numel()
            continue
        for b in block:
            if k.startswith(b + "."):
                block[b] += v.numel()
    one = {k: v.numel() for k, v in m.items() if k.startswith("cells.layers.0.")}
    return {
        "blocks": block,
        "learned": sum(block.values()),
        "fixed_place": fixed,
        "layer": {
            "attention": one["cells.layers.0.self_attn.in_proj_weight"]
            + one["cells.layers.0.self_attn.in_proj_bias"]
            + one["cells.layers.0.self_attn.out_proj.weight"]
            + one["cells.layers.0.self_attn.out_proj.bias"],
            "feed_forward": sum(v for k, v in one.items() if ".linear" in k),
            "norms": sum(v for k, v in one.items() if ".norm" in k),
        },
        "n_memory": int(m["inp.0.weight"].shape[1]) - 2,
    }


def main() -> int:
    anim, model_pt = Path(sys.argv[1]), Path(sys.argv[2])
    a = json.loads(anim.read_text("utf-8"))
    old = ROOT / "site" / "3d" / "italy.json"
    coast = json.loads((old if old.exists() else OUT).read_text("utf-8"))["coast"]
    g = a["grid"]
    box = (g["lon_min"] - 1.2, g["lat_min"] - 1.0, g["lon_max"] + 1.2, g["lat_max"] + 1.0)
    rings = []
    for ring in coast:
        seg = [p for p in ring if box[0] < p[0] < box[2] and box[1] < p[1] < box[3]]
        if len(seg) > 1:
            rings.append([[round(x, 3), round(y, 3)] for x, y in seg])
    maps = {
        d: {
            "label": DAYS[d],
            "etas": m["etas"],
            "field": m["field"],
            "quakes": m["quakes"],
            "etas_total": round(m["etas_total"], 2),
            "field_total": round(m["field_total"], 2),
            "seen": m["seen"],
        }
        for d, m in a["maps"].items()
    }
    mem = a["memory"]
    out = {
        "source": "Field mini, CB-02, seed 0, 6 members (animation/tools/export.py)",
        "grid": g,
        "t0": a["window"]["t0"],
        "gain_bits_seed0": a["gain_bits_seed0"],
        "daily": {
            "etas": a["daily"]["etas"],
            "field": a["daily"]["field"],
            "seen": a["daily"]["seen"],
        },
        "maps": maps,
        "attention": {
            "day": a["focus"]["day"],
            "cell": a["focus"]["cell"],
            "layers": a["focus"]["attention"],
        },
        "memory": {
            "name": mem["name"],
            "t0": mem["t0"],
            "lifetimes_days": mem["lifetimes_days"],
            "log10": [r(row, 2) for row in mem["log10"]],
            "main_hour": mem["main_hour"],
            "main_mag": mem["main_mag"],
        },
        "density": a["density"],
        "coast": rings,
        "model": {**a["training"]["config"]["model"], **weights(model_pt)},
        "train": {
            **a["training"]["config"]["train"],
            "training_days": a["training"]["training_days"],
            "epochs": [int(m["epochs"]) for m in a["training"]["members"]],
        },
        "etas": ETAS,
    }
    OUT.write_text(json.dumps(out, separators=(",", ":")), "utf-8")
    print(
        OUT,
        round(OUT.stat().st_size / 1024),
        "KiB",
        out["model"]["learned"],
        out["model"]["blocks"],
        out["model"]["layer"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
