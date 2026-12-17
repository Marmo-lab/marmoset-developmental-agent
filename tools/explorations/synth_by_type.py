"""Detector v3 on the synthetic sets, call type by call type: how well it finds each kind of call.

Every planted call is a known answer with a known type (the donor's Turesson label), so recall and boundary accuracy
can be split by type. Precision needs care: a false alarm overlaps no call, so it has no type. What does have a type
is a detection that lands on a call; for those we ask whether it matches the call one to one (IoU >= 0.5) or is a
fragment / an over-long merge. So, per type:

* ``found``: share of calls that any detection overlaps (recall, overlap rule, ``tools/synth/score.py``);
* ``recall_iou``: share matched one to one at IoU >= 0.5 (``score.match_iou``, the DETECTOR_EVAL rule);
* ``recall_main``: IoU >= 0.5, except phee / twitter / trill count when overlapped (``score.SPLIT_OK``);
* ``precision_iou``: of the detections overlapping calls of this type, the share that are IoU matches;
* ``dets_per_found``: detections per found call (1 = whole, more = split into pieces);
* ``onset_ms`` / ``offset_ms``: median boundary error of the IoU matches;
* ``f1_iou``: from ``recall_iou`` and ``precision_iou``.

Uncertainty: 95 % intervals from a bootstrap over recordings (calls in one minute share a background).
False alarms per hour and overall precision are set-level numbers and are printed alongside.

    python tools/explorations/synth_by_type.py analysis/synth_eval/v2sweep analysis/synth_eval/v2sweep_noise \
        --out figures/synth_by_type
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.synth.score import _ov, match_iou, score_recording, split_ok  # noqa: E402

N_BOOT = 400


def per_call(set_dir: Path, name: str = "v3") -> List[Dict]:
    """One row per planted call: type, level, recording, found / IoU / main, and its detections' fate."""
    calls = defaultdict(list)
    for e in csv.DictReader(open(set_dir / "events.tsv"), delimiter="\t"):
        if e.get("kind", "call") == "call":
            calls[e["rec_id"]].append(e)
    dets = defaultdict(list)
    for f in sorted((set_dir / f"detections_{name}").glob("*.tsv")):
        for d in csv.DictReader(open(f), delimiter="\t"):
            dets[d["rec_id"]].append((float(d["start_s"]), float(d["end_s"])))
    rows = []
    for rec in csv.DictReader(open(set_dir / "recordings.tsv"), delimiter="\t"):
        cs, ds = calls[rec["rec_id"]], dets[rec["rec_id"]]
        iv = [(float(c["onset_s"]), float(c["offset_s"])) for c in cs]
        res = score_recording(ds, iv, [split_ok(c["call_type"]) for c in cs])
        matched = {i for i, _ in match_iou(ds, iv)}      # detections that are one-to-one IoU matches
        k_err = 0                                         # res's edge errors run over the matched calls, in order
        for j, c in enumerate(cs):
            on_d = [i for i, d in enumerate(ds) if _ov(d, iv[j]) > 0]
            row = {"rec_id": rec["rec_id"], "level": float(c["snr"]), "type": c["call_type"],
                   "found": res["call_hit"][j], "iou": res["call_iou"][j], "main": res["call_main"][j],
                   "n_dets": len(on_d), "n_dets_iou": sum(i in matched for i in on_d),
                   "onset_err": np.nan, "offset_err": np.nan}
            if res["call_iou"][j]:
                row["onset_err"], row["offset_err"] = res["onset_err"][k_err], res["offset_err"][k_err]
                k_err += 1
            rows.append(row)
    return rows


def summarise(rows: List[Dict], rng: np.random.Generator) -> Dict[str, Dict]:
    """Per type (and ``all``): the measures above, each recall with a bootstrap-over-recordings 95 % interval."""
    out = {}
    types = sorted({r["type"] for r in rows}) + ["all"]
    for t in types:
        rs = [r for r in rows if t == "all" or r["type"] == t]
        by_rec = defaultdict(list)
        for r in rs:
            by_rec[r["rec_id"]].append(r)
        recs = list(by_rec)

        def stats(sample: List[Dict]) -> Dict[str, float]:
            n = len(sample)
            n_d = sum(r["n_dets"] for r in sample)
            found = sum(r["found"] for r in sample)
            ri = sum(r["iou"] for r in sample) / n
            pi = sum(r["n_dets_iou"] for r in sample) / n_d if n_d else np.nan
            return {"found": found / n, "recall_iou": ri, "recall_main": sum(r["main"] for r in sample) / n,
                    "precision_iou": pi, "f1_iou": 2 * ri * pi / (ri + pi) if ri + pi else np.nan,
                    "dets_per_found": n_d / found if found else np.nan}

        s = stats(rs)
        boots = []
        for _ in range(N_BOOT):
            pick = rng.choice(len(recs), len(recs))
            boots.append(stats([r for k in pick for r in by_rec[recs[k]]]))
        for k in list(s):
            v = np.array([b[k] for b in boots], float)
            s[k + "_lo"], s[k + "_hi"] = np.nanpercentile(v, [2.5, 97.5])
        s["n"] = len(rs)
        s["onset_ms"] = 1000 * float(np.nanmedian([r["onset_err"] for r in rs])) if any(r["iou"] for r in rs) else np.nan
        s["offset_ms"] = 1000 * float(np.nanmedian([r["offset_err"] for r in rs])) if any(r["iou"] for r in rs) else np.nan
        for lv in (1.0, 1.5):
            sub = [r for r in rs if r["level"] == lv]
            s[f"found_x{lv:g}"] = sum(r["found"] for r in sub) / len(sub) if sub else np.nan
        out[t] = s
    return out


def plot(results: Dict[str, Dict[str, Dict]], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(results)
    first = results[names[0]]
    types = sorted((t for t in first if t != "all"), key=lambda t: first[t]["found"])
    measures = [("found", "found (any overlap)"), ("recall_iou", "recall, IoU ≥ 0.5"),
                ("precision_iou", "precision, IoU ≥ 0.5\n(detections on this type)")]
    colors = {names[0]: "#2a78d6", **({names[1]: "#eb6834"} if len(names) > 1 else {})}
    fig, axes = plt.subplots(1, 3, figsize=(15, 0.42 * len(types) + 1.9), sharey=True, dpi=130)
    y = np.arange(len(types))
    h = 0.36 if len(names) > 1 else 0.6
    for ax, (k, title) in zip(axes, measures):
        for n_i, name in enumerate(names):
            res = results[name]
            off = (n_i - (len(names) - 1) / 2) * h
            v = np.array([res[t][k] for t in types])
            lo = v - np.array([res[t][k + "_lo"] for t in types])
            hi = np.array([res[t][k + "_hi"] for t in types]) - v
            ax.barh(y + off, v, height=h * 0.9, color=colors[name], label=name)
            ax.errorbar(v, y + off, xerr=[lo, hi], fmt="none", ecolor="#333", lw=0.8, capsize=1.5)
            ax.axvline(res["all"][k], color=colors[name], lw=1, ls="--")
        ax.set_xlim(0, 1)
        ax.set_title(title, loc="left", fontsize=10)
        ax.grid(axis="x", color="#ddd", lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_yticks(y, [f"{t}  (n={first[t]['n']})" for t in types], fontsize=8)
    hs, ls = axes[0].get_legend_handles_labels()
    fig.legend(hs, ls, fontsize=8, loc="upper right", ncol=len(names), frameon=False)
    fig.suptitle("Detector v3 on the synthetic sets by call type (levels ×1.0–1.5 pooled; dashed = all types; "
                 "bars = 95% bootstrap over recordings)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sets", nargs="+", type=Path)
    ap.add_argument("--name", default="v3")
    ap.add_argument("--out", type=Path, required=True, help="prefix: writes OUT.tsv and OUT.png")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    results = {}
    for s in a.sets:
        label = "with colony noises" if s.name.endswith("_noise") else "night background only"
        results[label] = summarise(per_call(s, a.name), rng)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    keys = ["n", "found", "found_lo", "found_hi", "found_x1", "found_x1.5", "recall_iou", "recall_iou_lo",
            "recall_iou_hi", "recall_main", "precision_iou", "precision_iou_lo", "precision_iou_hi", "f1_iou",
            "dets_per_found", "onset_ms", "offset_ms"]
    with open(a.out.with_suffix(".tsv"), "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["set", "call_type"] + keys)
        for label, res in results.items():
            for t, s in res.items():
                w.writerow([label, t] + [round(float(s[k]), 4) if k != "n" else s[k] for k in keys])
    plot(results, a.out.with_suffix(".png"))
    print(a.out.with_suffix(".tsv"), a.out.with_suffix(".png"))


if __name__ == "__main__":
    main()
