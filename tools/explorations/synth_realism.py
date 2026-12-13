"""Are the synthetic calls realistic? Didi's two questions (meeting, December 2026), measured.

(a) A donor call is planted with its own recording noise (Turesson et al. 2016 clips, another lab's microphone and
room). Scaled with the call, that noise is a "box" whose texture differs from our background: an artifact that could
help the detector. Measured per planted call and per band: the box's level against our background under it,
``box = gain * std(F(donor padding)) / std(F(background))``, the padding being the donor clip outside its bounds.

(b) Didi reads SNR on the waveform: how much wider the signal gets when a call is present. Our levels are set on
standard deviations too (RMS of a zero-mean signal is its std), but after a 5-20 kHz band-pass. Measured per call, on
three versions of the signal: raw (the capsule mean), the detector's 1 kHz high-pass, and our 5-20 kHz band:
``sig = std(F(call alone)) / std(F(background))`` and ``width = std(F(call + background)) / std(F(background))``.
For real hand-labelled calls the call alone is unknown, so ``width`` is measured against call-free audio within 3 s
(as ``tools/analysis/real_snr.py``) and ``sig = sqrt(width^2 - 1)``.

Steps (cluster: they read the synthetic audio, the backgrounds, the donors and the raw recordings):
    python tools/explorations/synth_realism.py synth SET BACKGROUNDS DONORS OUT [--per-level 100]
    python tools/explorations/synth_realism.py real OUT
    python tools/explorations/synth_realism.py examples SET BACKGROUNDS OUT
    python tools/explorations/synth_realism.py summary OUT        (prints medians by level and filter)
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np
import soundfile as sf
from scipy import signal

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.analysis.audio_view import wave_spec  # noqa: E402
from tools.analysis.real_snr import LABEL_SETS, read_clip, CLIP_S, GUARD_S, LOCAL_S, MIN_BG_S  # noqa: E402
from tools.synth.generate import SR, bandpass  # noqa: E402


def _sos(kind: str, f) -> np.ndarray:
    return signal.butter(5 if kind != "band" else 4, f, btype=kind if kind != "band" else "bandpass", fs=SR, output="sos")


_HP1 = _sos("highpass", 1_000)
_LOW = signal.butter(4, (1_000, 5_000), btype="bandpass", fs=SR, output="sos")
_TOP = signal.butter(4, 20_000, btype="highpass", fs=SR, output="sos")
FILTERS: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "raw": lambda x: x - np.mean(x),
    "hp1k": lambda x: signal.sosfiltfilt(_HP1, x),          # the detector's own input filter (filter_5khz.highpass)
    "b1_5k": lambda x: signal.sosfiltfilt(_LOW, x),
    "b5_20k": lambda x: bandpass(x),                         # the generator's SNR band
    "b20_24k": lambda x: signal.sosfiltfilt(_TOP, x),
}


def _std(x: np.ndarray) -> float:
    return float(np.std(x)) if len(x) else float("nan")


def _aligned_background(path: Path, start_s: float, n: int, y: np.ndarray, scale: float) -> tuple[np.ndarray, float]:
    """The exact background under a synthetic recording, and the relative residual where no call is planted.

    ``recordings.tsv`` keeps the start rounded to 1 ms (up to 24 samples off), and a background shifted by a few
    samples does not cancel: ``y - b`` would carry background as if it were call. The first ``EDGE_S`` (0.5 s) of
    every recording holds no call, so the shift that makes ``y`` and ``b`` agree there is the true start.
    Single-span excerpts only (the backgrounds are hours long, so every excerpt is one span).
    """
    k, edge = 48, int(0.5 * SR)
    s0 = int(round(start_s * SR))
    with sf.SoundFile(path) as f:
        lo = max(0, s0 - k)
        f.seek(lo)
        w = f.read(n + 2 * k, dtype="float64") * scale
    best, best_err = 0, np.inf
    for d in range(0, min(2 * k, len(w) - n) + 1):
        e = float(np.std(y[:edge] - w[d:d + edge]))
        if e < best_err:
            best, best_err = d, e
    b = w[best:best + n]
    return b, best_err / (float(np.std(y[:edge])) + 1e-30)


def synth(set_dir: Path, bg_dir: Path, donors_dir: Path, out: Path, per_level: int) -> None:
    recs = list(csv.DictReader(open(set_dir / "recordings.tsv"), delimiter="\t"))
    events = defaultdict(list)
    for e in csv.DictReader(open(set_dir / "events.tsv"), delimiter="\t"):
        events[e["rec_id"]].append(e)
    donors = {r["donor_id"]: r for r in csv.DictReader(open(donors_dir / "donors.tsv"), delimiter="\t")}
    pad_cache: Dict[str, Dict[str, float]] = {}

    def pad_std(did: str) -> Dict[str, float]:
        if did not in pad_cache:
            x, sr = sf.read(donors_dir / "audio" / f"{did}.flac", dtype="float64")
            a, b = float(donors[did]["onset_s"]), float(donors[did]["offset_s"])
            m = np.ones(len(x), bool)
            m[max(0, int((a - 0.02) * sr)):int((b + 0.02) * sr)] = False
            pad_cache[did] = {k: (_std(F(x)[m]) if m.sum() > 0.05 * sr else float("nan")) for k, F in FILTERS.items()}
        return pad_cache[did]

    by_level = defaultdict(list)
    for r in recs:
        by_level[r["snr"]].append(r)
    rows = []
    for lv, rs in sorted(by_level.items()):
        for r in rs[:per_level]:
            y, _ = sf.read(set_dir / "audio" / f"{r['rec_id']}.flac", dtype="float64")
            b, err = _aligned_background(bg_dir / "audio" / f"{r['background']}.flac",
                                         float(r["background_start_s"]), len(y), y, float(r["scale"]))
            if err > 1e-3:
                print(f"  {r['rec_id']}: background not recovered (residual {err:.4f}), skipped", flush=True)
                continue
            c = y - b
            fy, fb, fc = ({k: F(v) for k, F in FILTERS.items()} for v in (y, b, c))
            for e in events[r["rec_id"]]:
                i, j = int(round(float(e["onset_s"]) * SR)), int(round(float(e["offset_s"]) * SR))
                row = {"rec_id": r["rec_id"], "snr": lv, "call_type": e["call_type"], "donor_id": e["donor_id"],
                       "duration_s": round((j - i) / SR, 3)}
                ps = pad_std(e["donor_id"])
                for k in FILTERS:
                    sb = _std(fb[k][i:j])
                    row[f"sig_{k}"] = round(_std(fc[k][i:j]) / sb, 4)
                    row[f"width_{k}"] = round(_std(fy[k][i:j]) / sb, 4)
                    row[f"box_{k}"] = round(float(e["gain"]) * ps[k] / sb, 4)
                rows.append(row)
        print(f"level {lv}: {min(per_level, len(rs))} recordings", flush=True)
    _write(out / "synth_calls.tsv", rows)


def real(out: Path) -> None:
    rows = []
    for lf in (ROOT / p for p in LABEL_SETS):
        by_clip = defaultdict(list)
        for r in csv.DictReader(open(lf)):
            if r["label"] in ("c", "?"):
                by_clip[r["clip_id"]].append(r)
        for clip, rs in sorted(by_clip.items()):
            origin = int(np.median([int(r["abs_start_sample"]) - round(float(r["clip_start_s"]) * SR) for r in rs]))
            x, lead = read_clip(rs[0]["source_path"], origin)
            fx = {k: F(x)[lead:lead + int(CLIP_S * SR)] for k, F in FILTERS.items()}
            n = len(fx["raw"])
            spans = [(float(r["clip_start_s"]), float(r["clip_end_s"])) for r in rs]
            free = np.ones(n, bool)
            for a, b in spans:
                free[max(0, int((a - GUARD_S) * SR)):int((b + GUARD_S) * SR)] = False
            for (a, b), r in zip(spans, rs):
                i0, i1 = int(round(a * SR)), int(round(b * SR))
                near = np.zeros(n, bool)
                near[max(0, int((a - LOCAL_S) * SR)):int((b + LOCAL_S) * SR)] = True
                bg = free & near
                if bg.sum() < MIN_BG_S * SR:
                    bg = free
                row = {"set": lf.stem, "clip_id": clip, "label": r["label"], "duration_s": round(b - a, 3)}
                for k in FILTERS:
                    w = _std(fx[k][i0:i1]) / _std(fx[k][bg])
                    row[f"width_{k}"] = round(w, 4)
                    row[f"sig_{k}"] = round(float(np.sqrt(max(w * w - 1, 0.0))), 4)
                rows.append(row)
            print(f"{lf.stem} {clip}: {len(rs)} labels", flush=True)
    _write(out / "real_calls.tsv", rows)


def examples(set_dir: Path, bg_dir: Path, out: Path) -> None:
    """One synthetic minute per level, as heard (raw and high-passed), with its planted calls shaded."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    recs = list(csv.DictReader(open(set_dir / "recordings.tsv"), delimiter="\t"))
    events = defaultdict(list)
    for e in csv.DictReader(open(set_dir / "events.tsv"), delimiter="\t"):
        events[e["rec_id"]].append(e)
    out.mkdir(parents=True, exist_ok=True)
    for lv in sorted({r["snr"] for r in recs}, key=float):
        r = next(x for x in recs if x["snr"] == lv)
        y, _ = sf.read(set_dir / "audio" / f"{r['rec_id']}.flac", dtype="float64")
        spans = [(float(e["onset_s"]), float(e["offset_s"])) for e in events[r["rec_id"]]]
        fig = plt.figure(figsize=(16, 7.5), dpi=110)
        wave_spec(fig, [0.04, 0.53, 0.95, 0.42], y, SR, spans=spans, title=f"{r['rec_id']}: ratio x{lv}, raw capsule mean")
        wave_spec(fig, [0.04, 0.05, 0.95, 0.42], y, SR, spans=spans, highpass_hz=1000,
                  title="the same minute through the detector's 1 kHz high-pass")
        fig.savefig(out / f"synth_{r['rec_id']}.png")
        plt.close(fig)
        print(out / f"synth_{r['rec_id']}.png", flush=True)


def _write(path: Path, rows: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows -> {path}", flush=True)


def summary(out: Path) -> None:
    def q(v: List[float]) -> str:
        v = [x for x in v if np.isfinite(x)]
        return " / ".join(f"{np.percentile(v, p):6.3f}" for p in (10, 50, 90)) if v else "-"
    s = list(csv.DictReader(open(out / "synth_calls.tsv"), delimiter="\t"))
    print("SYNTHETIC: p10 / median / p90 per level")
    for lv in sorted({r["snr"] for r in s}, key=float):
        rs = [r for r in s if r["snr"] == lv]
        print(f" x{lv} ({len(rs)} calls)")
        for k in FILTERS:
            print(f"   {k:8s} sig {q([float(r['sig_' + k]) for r in rs])} | width {q([float(r['width_' + k]) for r in rs])}"
                  f" | box {q([float(r['box_' + k]) for r in rs])}")
    if (out / "real_calls.tsv").exists():
        rr = list(csv.DictReader(open(out / "real_calls.tsv"), delimiter="\t"))
        print(f"REAL hand-labelled calls ({len(rr)})")
        for k in FILTERS:
            print(f"   {k:8s} sig {q([float(r['sig_' + k]) for r in rr])} | width {q([float(r['width_' + k]) for r in rr])}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["synth", "real", "examples", "summary"])
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--per-level", type=int, default=100)
    a = ap.parse_args()
    if a.step == "synth":
        synth(*a.paths, per_level=a.per_level)
    elif a.step == "real":
        real(a.paths[0])
    elif a.step == "examples":
        examples(*a.paths)
    else:
        summary(a.paths[0])


if __name__ == "__main__":
    main()
