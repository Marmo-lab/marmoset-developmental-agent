"""Figures for the December 2026 meeting with Didi: the five data figures of the meeting doc, rebuilt from the local
results so every axis carries its scale and units.

Rebuilt (all read-only inputs, nothing recomputed on audio):
1. ``sweep``: the detector on the synthetic x1.0-x1.5 sweep, with and without colony noises
   (``analysis/synth_eval/v2sweep*/bootstrap_sweep_v3.json``; 95% bootstrap intervals over recordings).
2. ``loudness``: (A) the loudness of 761 hand-labelled colony calls on the synthetic ratio scale
   (``analysis/real_snr/calls.tsv``, background-floor variant, as in docs/SYNTH_EVAL.md) and (B) the detector on the
   broad x0.7-x10 sweep (``analysis/synth_eval/v2test/scores_v3.json``, ``v2test_noise/scores_v3.json``).
   Also prints the colony-weighted recall: each labelled call scored at the sweep level nearest its own ratio.
3. ``per_date``: detected calls per daytime hour (07-18 h) for every recording date of 2021 and November 2026
   (``outputs/colony_calls_2021/calls_per_date.tsv``), with the daytime hours behind each point.
4. ``weekday``: the same rates by day of the week.
5. ``size_1kd``: our 2021 corpus against the 1kD agent paper's per-child corpora (values in ``KIDS``).
6. ``cleaning``: spectral subtraction against ridge resynthesis (9 dB / 20 ms), medians over the 550 mixtures of
   docs/PARAMETER_CHECKS.md C5/C7 (``analysis/param_checks/clean_eval_mixtures.jsonl``).

The 2021-vs-2026 background figure (``figures/synth_2021_vs_2026_background.png``) and the spectrograms are not
rebuilt here: the first already carries full axes, the second needs the audio on the cluster.

Usage: ``python tools/explorations/didi_figures_2026_12.py OUT_DIR``
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SYN = ROOT / "analysis" / "synth_eval"
BLUE, ORANGE, GREY, INK, MUTED = "#2a78d6", "#eb6834", "#9a9a9a", "#222222", "#666666"
MIN_DAY_HOURS = 3.0  # a date counts only with >= 3 daytime hours recorded (as in the earlier figures)


def style(ax: plt.Axes, grid: str = "y") -> None:
    """Recessive frame: no top/right spines, light grid behind the data."""
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid, color="#e5e5e5")
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=9, colors=INK)


def ratio_label(r: float, fmt: str = "g") -> str:
    """Tick label: amplitude ratio over its value in dB."""
    return f"×{r:{fmt}}\n{20 * np.log10(r):+.1f}"


def note(fig: plt.Figure, text: str) -> None:
    fig.text(0.01, 0.01, text, fontsize=8, color=MUTED, va="bottom")


# 1. x1.0-x1.5 sweep ---------------------------------------------------------------------------------------------
def fig_sweep(out: Path) -> None:
    b = json.load(open(SYN / "v2sweep_noise" / "bootstrap_sweep_v3.json"))
    levels = sorted(b["v2sweep_noise"], key=float)
    x = np.array([float(k) for k in levels])
    fig, ax = plt.subplots(figsize=(8, 5.2))
    series = [("v2sweep_noise", "found", ORANGE, "-", "calls found, with colony noises", True),
              ("v2sweep", "found", BLUE, "-", "calls found, without noises", True),
              ("v2sweep_noise", "main", ORANGE, "--", "found with accurate boundaries*, with noises", False)]
    for key, metric, col, ls, lab, filled in series:
        v = np.array([b[key][k][metric] for k in levels])
        ax.errorbar(x, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], color=col, ls=ls, lw=2, marker="o",
                    ms=6, mfc=col if filled else "white", capsize=3, label=lab)
        if key == "v2sweep_noise" and metric == "found":
            for xi, vi in zip(x, v[:, 0]):
                ax.text(xi + 0.012, vi - 0.012, f"{vi:.2f}", fontsize=8.5, color=INK, va="top")
    prec = [b["v2sweep_noise"][k]["precision"][0] for k in levels]
    fa = [b["v2sweep_noise"][k]["fa_per_h"] for k in levels]
    n = sum(b["v2sweep_noise"][k]["n_calls"] for k in levels)
    ax.set_xticks(x)
    ax.set_xticklabels([ratio_label(r, ".1f") for r in x])
    ax.set_xlim(0.96, 1.54)
    ax.set_ylim(0.6, 0.95)
    ax.set_xlabel("call-to-background amplitude ratio, 5-20 kHz band, and in dB (×1.0 = call as loud as the background)")
    ax.set_ylabel("share of planted calls (0-1)")
    ax.set_title(f"Detector on synthetic recordings, ×1.0-×1.5: 300 one-minute recordings per ratio, {n:,} calls",
                 loc="left", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    style(ax)
    note(fig, f"With noises: precision {min(prec):.3f}-{max(prec):.3f}, {min(fa):.1f}-{max(fa):.1f} false alarms per "
              "hour. Bars: 95% intervals over recordings.\n* Detection and call overlap by at least half their "
              "combined span; phee, twitter and trill count on any overlap\n  (the detector splits them at their "
              "inner gaps).")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(out, dpi=200)
    plt.close(fig)


# 2. colony loudness + broad sweep -------------------------------------------------------------------------------
def fig_loudness(out: Path) -> None:
    calls = pd.read_csv(ROOT / "analysis" / "real_snr" / "calls.tsv", sep="\t")
    db = calls["snr_floor_db"].dropna().to_numpy()
    sc = json.load(open(SYN / "v2test" / "scores_v3.json"))["views"]["front_end"]["by_snr"]
    sn = json.load(open(SYN / "v2test_noise" / "scores_v3.json"))["views"]["front_end"]["by_snr"]
    levels = sorted(sc, key=float)
    ldb = np.array([20 * np.log10(float(k)) for k in levels])
    found = np.array([sc[k]["recall"] for k in levels])
    main = np.array([sc[k]["recall_main"] for k in levels])
    prec = [sc[k]["precision"] for k in levels]

    # Colony-weighted score: each labelled call at the sweep level nearest its own ratio (in dB).
    near = np.abs(db[:, None] - ldb[None, :]).argmin(axis=1)
    w_found, w_main = found[near].mean(), main[near].mean()
    print(f"colony-weighted (v3, no noises, floor SNR, n={len(db)}): found {w_found:.3f}, accurate {w_main:.3f}")

    lo, hi = -8.0, 26.0
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 7.4), sharex=True, gridspec_kw={"height_ratios": [1, 1.6]})
    bins = np.arange(lo, hi + 0.01, 2.0)
    a1.hist(np.clip(db, lo + 0.01, hi - 0.01), bins=bins, color="#b5b4ae", edgecolor="white")
    a1.axvspan(0, 20 * np.log10(1.5), color=ORANGE, alpha=0.12, lw=0)
    med = np.median(db)
    below = (db < 20 * np.log10(1.5)).mean()
    a1.axvline(med, color=INK, ls=":", lw=1.2)
    a1.text(med + 0.4, a1.get_ylim()[1] * 0.80, f"median ×{10 ** (med / 20):.1f} ({med:+.1f} dB)", fontsize=9)
    a1.text(1.75, a1.get_ylim()[1] * 0.92, f"{below:.0%} of calls\nbelow ×1.5", ha="center", va="top", fontsize=9,
            color=INK)
    a1.set_ylabel("number of calls\n(per 2 dB bin)")
    a1.set_title(f"A. How loud our colony's calls are: {len(db)} hand-labelled calls, same ratio definition",
                 loc="left", fontsize=10.5)
    style(a1)

    a2.axvspan(0, 20 * np.log10(1.5), color=ORANGE, alpha=0.12, lw=0)
    a2.plot(ldb, found, color=BLUE, lw=2, marker="o", ms=7, label="calls found")
    a2.plot(ldb, main, color=BLUE, lw=2, ls="--", marker="o", ms=6, mfc="white",
            label="found with accurate boundaries*")
    a2.plot([20 * np.log10(1.5)], [sn["1.5"]["recall"]], "D", color=ORANGE, ms=8, ls="none",
            label="×1.5 with real colony noises, calls found")
    for xi, vi in zip(ldb, found):
        a2.text(xi, vi + 0.012, f"{vi:.2f}", ha="center", fontsize=8.5)
    a2.text(1.75, 0.53, "tested range\n×1.0-×1.5", ha="center", fontsize=8.5, color=INK)
    a2.set_ylim(0.5, 1.0)
    a2.set_ylabel("share of planted calls (0-1)")
    a2.set_title(f"B. Detector on synthetic recordings, 300 one-minute recordings per ratio "
                 f"(precision {min(prec):.3f}-{max(prec):.3f})", loc="left", fontsize=10.5)
    a2.legend(frameon=False, fontsize=8.5, loc="lower right")
    style(a2)
    ticks = [0.7, 1.0, 1.5, 2.0, 3.2, 10.0]
    a2.set_xticks([20 * np.log10(r) for r in ticks])
    a2.set_xticklabels([ratio_label(r) for r in ticks])
    a1.tick_params(labelbottom=True)
    a1.set_xticks(a2.get_xticks())
    a1.set_xticklabels([ratio_label(r) for r in ticks])
    a2.set_xlim(lo, hi)
    a2.set_xlabel("call-to-background amplitude ratio, 5-20 kHz band, and in dB (log scale; ×1 = as loud as the background)")
    note(fig, "A: call RMS over the background floor (median 50 ms frame power of call-free audio within 3 s), "
              "raw 4-microphone mean;\ncalls beyond the axis ends are counted in the end bins.\n"
              "* Detection and call overlap by at least half their combined span; phee, twitter and trill count on "
              "any overlap.")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out, dpi=200)
    plt.close(fig)


# 3-4. call rates per date and weekday ---------------------------------------------------------------------------
def load_rates() -> pd.DataFrame:
    """One row per (group, date): 2021, 2026 gain 100, 2026 gain 50 (its three recording runs pooled per date)."""
    d = pd.read_csv(ROOT / "outputs" / "colony_calls_2021" / "calls_per_date.tsv", sep="\t")
    d["date"] = pd.to_datetime(d["date"])
    d["grp"] = np.select([d.set == "2021", d.set == "2026_gain100", d.set.str.startswith("2026_gain50")],
                         ["2021", "g100", "g50"], "other")
    d = d[d.grp != "other"].groupby(["grp", "date"], as_index=False)[["day_hours", "day_calls"]].sum()
    d["rate"] = d.day_calls / d.day_hours.where(d.day_hours > 0)
    return d


def fig_per_date(out: Path) -> None:
    d = load_rates()
    a = d[(d.grp == "2021") & (d.day_hours >= MIN_DAY_HOURS)].sort_values("date")
    a_all = d[d.grp == "2021"].sort_values("date")
    n26 = d[(d.grp != "2021") & (d.day_hours >= MIN_DAY_HOURS)].sort_values("date")
    run = a.set_index("date").rate.rolling("7D", center=True).median()

    fig, axs = plt.subplots(2, 2, figsize=(14, 6.8), sharey="row",
                            gridspec_kw={"width_ratios": [5, 1.3], "height_ratios": [3, 1], "wspace": 0.04})
    ax, axn, hb, hn = axs[0, 0], axs[0, 1], axs[1, 0], axs[1, 1]
    ax.scatter(a.date, a.rate, s=16, color=BLUE, alpha=0.8, lw=0, label="one recording date")
    ax.plot(run.index, run.values, color=INK, lw=1.6, label="7-day running median")
    for m, g in a.groupby(a.date.dt.month):
        rate = g.rate.median()  # median date of the month, as quoted in the meeting doc
        ax.text(pd.Timestamp(2021, m, 15), 2330, f"{pd.Timestamp(2021, m, 1):%b}: {rate:,.0f}/h", ha="center",
                fontsize=8.5, color=MUTED)
    ax.set_ylim(0, 2450)
    ax.set_ylabel("detected calls per hour\n(daytime 07:00-18:00)")
    ax.set_title(f"Detected calls per daytime hour: 2021 ({len(a)} recording dates with ≥ 3 daytime hours)",
                 loc="left", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    style(ax)

    xs = np.arange(len(n26))
    for xi, (_, r) in zip(xs, n26.iterrows()):
        filled = r.grp == "g50"
        axn.scatter(xi, r.rate, s=40, color=ORANGE, facecolor=ORANGE if filled else "white", lw=1.8, zorder=3)
        axn.text(xi, r.rate + 60, f"{r.rate:,.0f}", ha="center", fontsize=8)
    axn.set_xticks(xs)
    axn.set_xlim(-0.6, len(xs) - 0.4)
    axn.set_title("November 2026", loc="left", fontsize=10.5)
    axn.scatter([], [], color=ORANGE, label="gain 50")
    axn.scatter([], [], facecolor="white", edgecolor=ORANGE, lw=1.8, label="gain 100")
    axn.legend(frameon=False, fontsize=8, loc="center left")
    style(axn)
    setup = n26.date.dt.strftime("%d.%m").tolist().index("23.11") if (n26.date == "2026-11-23").any() else None
    if setup is not None:
        axn.annotate("setup day", (setup, n26.rate.iloc[setup]), (setup + 0.3, 150), fontsize=7.5, color=MUTED,
                     arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8})

    hb.bar(a_all.date, a_all.day_hours, width=0.8, color=GREY)
    hb.set_ylabel("daytime hours\nrecorded (of 11)")
    hb.set_ylim(0, 11.5)
    hb.set_yticks([0, 3, 6, 11])
    hb.axhline(MIN_DAY_HOURS, color=MUTED, lw=0.8, ls=":")
    hb.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %Y"))
    hb.set_xlabel("recording date, 2021")
    style(hb)
    ax.set_xlim(hb.get_xlim())
    ax.tick_params(labelbottom=False)
    hn.bar(xs, n26.day_hours, color=GREY, width=0.7)
    hn.set_xticks(xs)
    hn.set_xticklabels([f"{t:%d}\n{t:%a}" for t in n26.date], fontsize=7.5)
    hn.set_xlabel("date, Nov 2026")
    hn.set_xlim(axn.get_xlim())
    style(hn)
    axn.tick_params(labelbottom=False)
    note(fig, "Same detector for every date. Dates with fewer than 3 daytime hours recorded (dotted line) are left out "
              "of the rates; monthly values are the median date.\n2026: the three gain-50 recording runs are pooled per "
              "date; 23.11 was the recorder setup day.")
    fig.subplots_adjust(left=0.08, right=0.98, top=0.93, bottom=0.17, hspace=0.12)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_weekday(out: Path) -> None:
    d = load_rates()
    d = d[d.day_hours >= MIN_DAY_HOURS].copy()
    order = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
    d["wi"] = d.date.dt.day_name().map({w: i for i, w in enumerate(order)})
    a = d[d.grp == "2021"]
    rng = np.random.default_rng(0)

    def boot(v: np.ndarray) -> tuple[float, float, float]:
        m = [rng.choice(v, len(v)).mean() for _ in range(5000)]
        return float(v.mean()), *np.percentile(m, [2.5, 97.5])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    x = np.arange(7)
    ax1.scatter(a.wi + rng.uniform(-0.18, 0.18, len(a)), a.rate, s=10, color=GREY, alpha=0.6, lw=0,
                label="single dates")
    m = np.array([boot(a[a.wi == i].rate.to_numpy()) for i in range(7)])
    ax1.errorbar(x, m[:, 0], yerr=[m[:, 0] - m[:, 1], m[:, 2] - m[:, 0]], fmt="o", color=BLUE, ms=7, capsize=4,
                 lw=1.6, label="mean, 95% interval")
    for xi, mi in zip(x, m[:, 0]):
        ax1.text(xi + 0.26, mi, f"{mi:,.0f}", va="center", fontsize=8.5, color=INK)
    ax1.set_title(f"2021: {len(a)} recording dates, May-October", loc="left", fontsize=10.5)
    ax1.set_ylim(0, 2400)

    for grp, filled, lab in (("g50", True, "gain 50 (current setting)"), ("g100", False, "gain 100")):
        g = d[d.grp == grp]
        ax2.scatter(g.wi, g.rate, s=60, color=ORANGE, facecolor=ORANGE if filled else "white", lw=1.8, zorder=3,
                    label=lab)
        for _, r in g.iterrows():
            tag = " (setup day)" if r.date == pd.Timestamp("2026-11-23") else ""
            ax2.text(r.wi + 0.13, r.rate, f"{r.date:%d.%m}{tag}", va="center", fontsize=8.5, color=INK)
    ax2.set_title("November 2026: one date per point", loc="left", fontsize=10.5)
    ax2.set_ylim(0, 1000)
    for ax in (ax1, ax2):
        ax.set_xticks(x)
        ax.set_xticklabels([w[:3] for w in order])
        ax.set_xlim(-0.5, 6.9)
        ax.axvspan(4.5, 6.9, color="#f2f2f2", zorder=0)
        ax.text(5.7, ax.get_ylim()[1] * 0.96, "Israeli weekend", ha="center", fontsize=8.5, color=MUTED)
        ax.set_xlabel("day of the week")
        ax.set_ylabel("detected calls per hour (daytime 07:00-18:00)")
        ax.legend(frameon=False, fontsize=8.5, loc="lower left")
        style(ax)
    fig.suptitle("Colony calls by day of the week (note the different y scales)", x=0.01, ha="left", fontsize=11.5)
    note(fig, "Dates with at least 3 daytime hours recorded. 2026: the gain-50 recording runs are pooled per date.")
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(out, dpi=200)
    plt.close(fig)


# 5. corpus size against 1kD -------------------------------------------------------------------------------------
# 1kD per-child values: Raviv, Hasenfratz, Hasson et al., bioRxiv 10.64898/2026.03.28.715023 v2, Fig. 1-B
# (hours with child and speech presence, millions of words, months of training). Ours: corpus v6_calls (detector v3).
KIDS = {"Topaz": (1921, 6.3, 14), "Ruby": (2858, 9.6, 20), "Pearl": (3423, 12.9, 20), "Opal": (4835, 20.4, 29),
        "Jade": (5150, 23.2, 29), "Coral": (5442, 21.3, 29), "Beryl": (6295, 22.0, 30), "Amber": (6644, 26.9, 34)}
OURS_CALL_H, OURS_CALLS_M, OURS_REC_H, OURS_DATES = 408.9, 1.854814, 2658.0, 138


def fig_size_1kd(out: Path) -> None:
    h = np.array([v[0] for v in KIDS.values()], float)
    w = np.array([v[1] for v in KIDS.values()], float)
    mo = np.array([v[2] for v in KIDS.values()], float)
    months = (np.datetime64("2021-10-12") - np.datetime64("2021-05-03")).astype(int) / 30
    rows = ["1kD: average child\n(8 children)", "1kD: smallest corpus\n(Topaz)", "Our colony, 2021\n(whole colony)"]
    vals = {"hours": [h.mean(), h.min(), OURS_CALL_H],
            "words": [w.mean(), w.min(), OURS_CALLS_M],
            "months": [mo.mean(), mo.min(), months],
            "perday": [np.mean(h / (mo * 30)), h.min() / (14 * 30), OURS_CALL_H / OURS_REC_H * 24],
            "wordsday": [np.mean(w * 1e6 / (mo * 30)), 6.3e6 / (14 * 30), OURS_CALLS_M * 1e6 / OURS_REC_H * 24]}
    panels = [("hours", "A. Vocal audio for training", "hours", "{:,.0f} h"),
              ("words", "B. Words heard (1kD) / calls detected (ours)", "millions", "{:.1f} M"),
              ("months", "C. Time span covered", "months", "{:.1f}"),
              ("perday", "D. Vocal audio per day", "hours per day", "{:.1f} h"),
              ("wordsday", "E. Words / calls per day", "words or calls per day", "{:,.0f}")]
    cols = [BLUE, "#8fb4e3", ORANGE]
    fig, axs = plt.subplots(2, 3, figsize=(15, 6.4))
    axs[1, 2].remove()  # five panels in a 2 x 3 grid
    for ax, (k, title, xlab, fmt) in zip(axs.flat, panels):
        v = vals[k]
        y = np.arange(3)[::-1]
        ax.barh(y, v, color=cols, height=0.6)
        for i, (yi, vi) in enumerate(zip(y, v)):
            lab = "  " + fmt.format(vi)
            if i == 2 and k in ("hours", "words"):
                lab += f"\n  {v[1] / v[2]:.1f}x less than Topaz,\n  {v[0] / v[2]:.1f}x less than the average"
            ax.text(vi, yi, lab, va="center", fontsize=9.5)
        ax.set_yticks(y)
        ax.set_yticklabels(rows if ax in (axs[0, 0], axs[1, 0]) else [""] * 3, fontsize=9.5)
        ax.set_xlim(0, max(v) * 1.3)
        ax.set_xlabel(xlab, fontsize=9)
        ax.set_title(title, loc="left", fontsize=10.5)
        style(ax, grid="x")
    fig.suptitle("Training data: our colony against the 1kD agent paper (Raviv, Hasson et al. 2026)", x=0.01,
                 ha="left", fontsize=11.5)
    note(fig, "1kD: per-child values from the paper's Fig. 1-B (speech hours with the child present, transcribed words, "
              "months of training). Ours: summed duration and count of detected calls in the 2021 recordings\n"
              f"({OURS_REC_H:,.0f} h recorded on {OURS_DATES} dates, May-October); D and E are per 24 h recorded.")
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(out, dpi=200)
    plt.close(fig)


# 6. cleaning benchmark by call type -----------------------------------------------------------------------------
# 550 mixtures of PARAMETER_CHECKS C5/C7 (tools/analysis/clean_eval.py): 11 types x 10 donors x 5 SNRs, a donor call in
# real 2021 daytime background; shadow filtering splits each cleaned output into the cleaned call and the leftover noise.
METHODS = (("spectral", "spectral subtraction (current)", BLUE), ("ridge_9dB_20ms", "ridge resynthesis, 9 dB", ORANGE))


RIDGE_OTHERS = {"ridge_6dB_20ms": "6 dB", "ridge_12dB_20ms": "12 dB", "ridge_9dB_10ms": "9 dB, tracks ≥ 10 ms",
                "ridge_9dB_40ms": "9 dB, tracks ≥ 40 ms"}


def fig_cleaning_overall(out: Path) -> None:
    """The two cleanings over all 550 mixtures: median call preservation against median background removed."""
    rows = [json.loads(line) for line in open(ROOT / "analysis" / "param_checks" / "clean_eval_mixtures.jsonl")]
    keys = list(rows[0]["settings"])
    d = pd.DataFrame([{"donor": r["donor_id"],
                       **{f"{m}|{k}": r["settings"][k][m] for k in keys for m in ("call_sdr", "noise_left")}}
                      for r in rows])
    rng = np.random.default_rng(0)
    donors = d.donor.unique()
    idx = {k: v.index.to_numpy() for k, v in d.groupby("donor")}
    boot_rows = [np.concatenate([idx[k] for k in rng.choice(donors, len(donors))]) for _ in range(2000)]

    def med_ci(col: str, sign: float = 1.0) -> tuple[float, float, float]:
        """Median over all mixtures; 95% interval by resampling donors (a donor's 5 mixtures move together)."""
        v = sign * d[col].to_numpy()
        boots = [np.median(v[b]) for b in boot_rows]
        return float(np.median(v)), *np.percentile(boots, [2.5, 97.5])

    fig, ax = plt.subplots(figsize=(9, 6.6))
    for k, lab in RIDGE_OTHERS.items():
        x, y = -d[f"noise_left|{k}"].median(), d[f"call_sdr|{k}"].median()
        ax.scatter(x, y, s=40, facecolor="white", edgecolor=ORANGE, lw=1.4, zorder=2)
        if k == "ridge_9dB_10ms":  # beside it the label would run into its neighbours: put it underneath
            ax.text(x, y - 0.3, f"ridges {lab}", fontsize=8.5, color=MUTED, va="top", ha="center")
        else:
            ax.text(x + 0.25, y, f"ridges {lab}", fontsize=8.5, color=MUTED, va="center")
    for k, lab, col in METHODS:
        x, xlo, xhi = med_ci(f"noise_left|{k}", -1.0)
        y, ylo, yhi = med_ci(f"call_sdr|{k}")
        ax.errorbar(x, y, xerr=[[x - xlo], [xhi - x]], yerr=[[y - ylo], [yhi - y]], fmt="o", color=col, ms=11,
                    mec="white", mew=1.5, capsize=0, lw=1.8, zorder=3)
        if k == "spectral":
            ax.text(x - 0.3, y + 0.5, lab, fontsize=10, color=INK, ha="right")
        else:
            ax.text(x - 0.3, y - 0.4, lab, fontsize=10, color=INK, ha="right", va="top")
    ax.text(0.98, 0.98, "better on both ↗", transform=ax.transAxes, ha="right", va="top", fontsize=9, color=MUTED)
    ax.set_xlim(9.5, 23.5)
    ax.set_ylim(7, 16.5)
    ax.set_xlabel("background removed under the call, dB  (higher = cleaner)")
    ax.set_ylabel("call-to-damage ratio, dB  (higher = call more intact)")
    ax.set_title("550 test mixtures of a known call in real colony background", loc="left", fontsize=10, color=MUTED)
    style(ax, grid="both")
    fig.suptitle("Cleaning detected calls: spectral subtraction vs. ridge resynthesis", x=0.01, ha="left",
                 fontsize=13)
    note(fig, "Data: 110 marmoset calls from another lab's labelled database (11 call types × 10 calls, Turesson et al. "
              "2016), each\nmixed into a stretch of real daytime background from our 2021 colony recordings, at 5 "
              "loudness levels that\nspan our colony's own calls (their 10th to 90th percentile): 550 mixtures. Because "
              "the call and the background\nare known separately, each cleaning is scored on both: how intact the call "
              "stays, and how much of the\nbackground under it is removed. Points: median over the 550 mixtures; bars: "
              "95% intervals. Hollow points:\nthe other ridge settings tried. Ridges: peaks ≥ 9 dB above the noise, kept "
              "± 2 bins; spectral: G = max(1 − 3N/P, 0.01).")
    fig.tight_layout(rect=(0, 0.17, 1, 0.97))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main(out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig_sweep(out / "2026-12-02_sweep_x1.0-x1.5.png")
    fig_loudness(out / "2026-12-02_colony_loudness_and_broad_sweep.png")
    fig_per_date(out / "2026-12-02_calls_per_date.png")
    fig_weekday(out / "2026-12-02_calls_by_weekday.png")
    fig_size_1kd(out / "2026-12-02_data_size_vs_1kd.png")
    fig_cleaning_overall(out / "2026-12-03_cleaning_overall.png")


if __name__ == "__main__":
    main(sys.argv[1])
