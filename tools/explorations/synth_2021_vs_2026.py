"""Does the November 2026 background (new tonal lines and hiss above 8 kHz) cost the detector calls?

The same synthetic test as the 2021 one, on 2026 nights: production detector v3 on the same planted calls,
2021 vs 2026 night background.

Sets (production detector v3, front-end view, a call counts as found when any detection overlaps it, as in the figure
Didi saw on 2026-11-16): analysis/synth_eval/v2sweep_noise (2021 nights) and v2sweep_2026_noise (2026 nights). Both
were generated with seed 3 and the same donors, so every recording k at every ratio holds the same calls at the same
times and the same planted colony noises; only the background differs. 95% intervals: bootstrap over recordings,
paired (the same resampled k for both years), 2000 draws.

Usage: python tools/explorations/synth_2021_vs_2026.py OUT_JSON OUT_PNG
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.synth.score import score_recording  # noqa: E402

R = ROOT / "analysis" / "synth_eval"


def per_rec(name: str) -> dict:
    """{snr: {rec_id: (n_found, n_calls, n_false_alarms)}}, front-end view."""
    ev = defaultdict(list)
    for e in csv.DictReader(open(R / name / "events.tsv"), delimiter="\t"):
        ev[e["rec_id"]].append((float(e["onset_s"]), float(e["offset_s"])))
    dets = defaultdict(list)
    for p in sorted((R / name / "detections_v3").glob("*.tsv")):
        for d in csv.DictReader(open(p), delimiter="\t"):
            if d["quality"] != "short_low_conf":
                dets[d["rec_id"]].append((float(d["start_s"]), float(d["end_s"])))
    out = defaultdict(dict)
    for r in csv.DictReader(open(R / name / "recordings.tsv"), delimiter="\t"):
        s = score_recording(dets[r["rec_id"]], ev[r["rec_id"]])
        out[r["snr"]][r["rec_id"]] = (sum(s["call_hit"]), len(s["call_hit"]), sum(not h for h in s["det_hit"]))
    return out


a, b = per_rec("v2sweep_noise"), per_rec("v2sweep_2026_noise")
levels = sorted(a, key=float)
rng = np.random.default_rng(0)
rows = []
for lv in levels:
    ids = sorted(a[lv])
    assert ids == sorted(b[lv])
    A = np.array([a[lv][i] for i in ids], float)
    B = np.array([b[lv][i] for i in ids], float)
    idx = rng.integers(0, len(ids), (2000, len(ids)))
    fa_, fb_ = A[idx, 0].sum(1) / A[idx, 1].sum(1), B[idx, 0].sum(1) / B[idx, 1].sum(1)
    fa, fb = A[:, 0].sum() / A[:, 1].sum(), B[:, 0].sum() / B[:, 1].sum()
    rows.append((float(lv), fa, *np.percentile(fa_, [2.5, 97.5]), fb, *np.percentile(fb_, [2.5, 97.5]),
                 fb - fa, *np.percentile(fb_ - fa_, [2.5, 97.5]),
                 A[:, 2].sum() * 60 / len(ids), B[:, 2].sum() * 60 / len(ids), int(A[:, 1].sum())))
for r in rows:
    print(f"x{r[0]:.1f}  2021 {r[1]:.3f} [{r[2]:.3f}-{r[3]:.3f}]  2026 {r[4]:.3f} [{r[5]:.3f}-{r[6]:.3f}]  "
          f"diff {r[7]:+.3f} [{r[8]:+.3f}, {r[9]:+.3f}]  FA/h {r[10]:.1f} / {r[11]:.1f}  calls {r[12]}")

keys = ("ratio", "found_2021", "lo_2021", "hi_2021", "found_2026", "lo_2026", "hi_2026", "diff", "diff_lo", "diff_hi",
        "false_alarms_per_h_2021", "false_alarms_per_h_2026", "n_calls")
Path(sys.argv[1]).write_text(json.dumps([dict(zip(keys, map(float, r))) for r in rows], indent=1))

BLUE, ORANGE = "#2a78d6", "#eb6834"
m = np.array(rows)
fig, ax = plt.subplots(figsize=(7.5, 4.6))
for col, lo, hi, color, lab, dx in ((1, 2, 3, BLUE, "2021 night background", -0.004),
                                    (4, 5, 6, ORANGE, "November 2026 night background (with the new noise)", 0.004)):
    ax.errorbar(m[:, 0] + dx, m[:, col], yerr=[m[:, col] - m[:, lo], m[:, hi] - m[:, col]], fmt="-o", color=color,
                lw=2, ms=6, capsize=3, label=lab)
for x, y21, y26 in zip(m[:, 0], m[:, 1], m[:, 4]):
    ax.text(x, min(y21, y26) - 0.012, f"{y21:.2f} / {y26:.2f}", ha="center", va="top", fontsize=8.5, color="#444")
ax.set_xticks(m[:, 0])
ax.set_xticklabels([f"x{v:.1f}" for v in m[:, 0]])
ax.set_xlim(0.96, 1.54)
ax.set_ylim(0.75, 0.95)
ax.set_xlabel("call-to-background amplitude ratio (5-20 kHz)")
ax.set_ylabel("share of planted calls found")
ax.set_title("Detector on the same planted calls, 2021 vs 2026 background", loc="left", fontsize=11)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.grid(axis="y", color="#e5e5e5")
ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=9, loc="upper left")
fig.text(0.01, 0.01, f"300 one-minute recordings per ratio and year ({int(m[:, 12].sum()):,} calls), with colony noises.\n"
         "Identical calls, times and noises in both years; only the background differs. Labels: 2021 / 2026.\n"
         "False alarms per hour: "
         f"{m[:, 10].min():.0f}-{m[:, 10].max():.0f} (2021), {m[:, 11].min():.0f}-{m[:, 11].max():.0f} (2026). "
         "Bars: 95% intervals over recordings.", fontsize=7.5, color="#555")
fig.tight_layout(rect=(0, 0.1, 1, 1))
fig.savefig(sys.argv[2], dpi=200)
