"""Are detector v3's false positives on the blind test set really false? A listening review (user, 2026-12-17).

On the blind test set (15 one-minute clips, ``data/labels/test_labels.csv``; ``docs/TEST_PROTOCOL.md``) a detection
that overlaps no ``c`` label counts against precision. Some may be calls the labelling pass missed. Each such
detection becomes one review item: the clip's audio as the detector heard it (the 4-capsule mean, the same signal
``score_testset.py`` scored), ``PAD_S`` on each side, with the detection marked and any of the user's labels in view
(``c`` and ``?``) marked too. Detections that overlap only a ``?`` label are included and keyed separately: under the
primary rule (``c`` labels) they count as false positives, under ``c+?`` they do not.

The page shows waveform over spectrogram (``call_library._review_png``) and plays the clip at normal and half speed.
No confidence is shown; it is in ``key.tsv``, which the page does not serve. Also writes ``sheet_<k>.png``: every
item as waveform over spectrogram, for viewing without the server.

Usage (cluster: reads the raw recordings):
    python tools/explorations/fp_review.py LABELS DETECTIONS_JSON OUT [--model v3]
then ``call_library.sbatch --review OUT``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.analysis.audio_view import wave_spec  # noqa: E402
from tools.analysis.real_snr import CLIP_S, SR, read_clip  # noqa: E402

PAD_S = 1.0
QUESTION = {
    "title": "גילויים של v3 על סט המבחן שלא נפלו על תיוג c: האם הם באמת שגויים?",
    "intro": ("כל כרטיס הוא גילוי של הגלאי (הפס הכחול) על סט המבחן העיוור, שלא חופף אף תיוג c שלך. "
              "סביבו שנייה מכל צד, מהממוצע של ארבע הקפסולות (מה שהגלאי שמע). הפס הטורקיז = תיוג c שלך בטווח, "
              "האפור = תיוג ?. מעל הספקטרוגרמה מוצג הגל. אין רמז לביטחון של הגלאי. "
              "השאלה: מה יש בתוך הפס הכחול?"),
    "options": [["call", "✓ קריאה שלא תויגה"], ["part", "חלק / המשך של קריאה מתויגת"],
                ["not", "✗ לא קריאה (רעש / כלוב / אחר)"], ["unsure", "? לא בטוח"]],
}


def _ov(a: Tuple[float, float], b: Tuple[float, float]) -> bool:
    return min(a[1], b[1]) - max(a[0], b[0]) > 0


def main(labels: Path, dets_json: Path, out: Path, model: str) -> None:
    by_clip: Dict[str, List[Dict]] = defaultdict(list)
    for r in csv.DictReader(open(labels)):
        by_clip[r["clip_id"]].append(r)
    det = json.loads(dets_json.read_text())
    conf = det.get("learned_conf", {}).get(model, {})
    (out / "clips").mkdir(parents=True, exist_ok=True)
    items, key, sheet = [], [], []
    for clip, ds in sorted(det[model].items()):
        labs = [(float(r["clip_start_s"]), float(r["clip_end_s"]), r["label"]) for r in by_clip.get(clip, [])]
        fps = [(k, tuple(d[:2])) for k, d in enumerate(ds) if not any(_ov(d, lb) for lb in labs if lb[2] == "c")]
        if not fps:
            continue
        rs = by_clip[clip]            # every clip with a false positive has labels (checked: the empty clips have no detections)
        origin = int(np.median([int(r["abs_start_sample"]) - round(float(r["clip_start_s"]) * SR) for r in rs]))
        x, lead = read_clip(rs[0]["source_path"], origin)
        x = x[lead:lead + int(CLIP_S * SR)]
        for k, (s, e) in fps:
            lo, hi = max(0.0, s - PAD_S), min(len(x) / SR, e + PAD_S)
            seg = x[int(lo * SR):int(hi * SR)]
            item = f"{clip}_{k:02d}"
            sf.write(out / "clips" / f"{item}.flac", (seg / max(float(np.abs(seg).max()), 1e-9) * 0.5).astype(np.float32),
                     SR, subtype="PCM_24")
            marks = [[round(s - lo, 3), round(e - lo, 3), "b", "גילוי v3"]]
            marks += [[round(max(a, lo) - lo, 3), round(min(b, hi) - lo, 3), "label" if lab == "c" else "a",
                       "תיוג c" if lab == "c" else "תיוג ?"] for a, b, lab in labs if _ov((a, b), (lo, hi))]
            on_q = any(_ov((s, e), (a, b)) for a, b, lab in labs if lab == "?")
            items.append({"item_id": item, "marks": json.dumps(marks, ensure_ascii=False)})
            c = conf.get(clip, [])
            key.append({"item_id": item, "clip_id": clip, "start_s": round(s, 3), "end_s": round(e, 3),
                        "duration_s": round(e - s, 3), "on_question_label": int(on_q),
                        "confidence": round(c[k][2], 3) if k < len(c) and len(c[k]) > 2 else ""})
            sheet.append((item, seg, lo, (s, e), [(a, b, lab) for a, b, lab in labs if _ov((a, b), (lo, hi))]))
        print(f"{clip}: {len(fps)} of {len(ds)} detections overlap no c label", flush=True)
    for name, data in (("items.tsv", items), ("key.tsv", key)):
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]), delimiter="\t")
            w.writeheader()
            w.writerows(data)
    (out / "review.json").write_text(json.dumps(QUESTION, ensure_ascii=False, indent=1))
    _sheets(sheet, out)
    print(f"{len(items)} items ({sum(k['on_question_label'] for k in key)} on a ? label) -> {out}")


def _sheets(sheet: List, out: Path, per: int = 20, cols: int = 4) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for p in range(0, len(sheet), per):
        part = sheet[p:p + per]
        rows = int(np.ceil(len(part) / cols))
        fig = plt.figure(figsize=(4.6 * cols, 3.1 * rows), dpi=100)
        for i, (item, seg, lo, (s, e), labs) in enumerate(part):
            r, c = divmod(i, cols)
            rect = [0.03 + c / cols, 1 - (r + 1) / rows + 0.035, 1 / cols - 0.045, 1 / rows - 0.075]
            ax_w, ax_s = wave_spec(fig, rect, seg, SR, t0=lo, spans=[(s, e)], title=item, nperseg=512)
            for a, b, lab in labs:
                ax_s.axvspan(a, b, ymin=0.0, ymax=0.03, color="#4fc1b8" if lab == "c" else "#b9b8b2")
        fig.savefig(out / f"sheet_{p // per + 1}.png")
        plt.close(fig)


def rescore(labels: Path, dets_json: Path, review: Path, model: str, n_boot: int = 2000) -> Dict[str, Dict]:
    """Precision by overlap before and after the user's verdicts, with the protocol's clip bootstrap (95 %).

    ``c``: the protocol's primary rule (a detection on a ``?`` label only is ignored), as scored once on 2026-11-17.
    ``c+?``: a detection on a ``?`` label counts as right. ``reviewed, c``: the primary rule, a detection judged a call
    counts as right. ``reviewed, all``: every detection judged (on ``?`` labels too); ``unsure`` counted as wrong,
    and once more as right. Recall is not corrected: only the detections were re-examined, not the misses.
    """
    by_clip: Dict[str, List[Tuple[float, float, str]]] = defaultdict(list)
    for r in csv.DictReader(open(labels)):
        by_clip[r["clip_id"]].append((float(r["clip_start_s"]), float(r["clip_end_s"]), r["label"]))
    fb: Dict[str, str] = {}
    for line in (review / "review_feedback.jsonl").read_text().splitlines():
        d = json.loads(line)
        fb[d["item_id"]] = d.get("verdict")                    # the last verdict per item wins
    counts: Dict[str, Dict[str, int]] = {}
    for clip, ds in json.loads(dets_json.read_text())[model].items():
        n: Dict[str, int] = defaultdict(int)
        for k, d in enumerate(ds):
            if any(_ov(d, lb) for lb in by_clip[clip] if lb[2] == "c"):
                n["tp"] += 1
            else:
                on_q = any(_ov(d, lb) for lb in by_clip[clip] if lb[2] == "?")
                n[("q_" if on_q else "n_") + str(fb.get(f"{clip}_{k:02d}"))] += 1
        if ds:
            counts[clip] = n

    def prec(c: Dict[str, int], mode: str) -> Tuple[int, int]:
        n_other = sum(v for k, v in c.items() if k.startswith("n_"))
        q_all = sum(v for k, v in c.items() if k.startswith("q_"))
        if mode == "c":
            return c["tp"], c["tp"] + n_other
        if mode == "c+?":
            return c["tp"] + q_all, c["tp"] + q_all + n_other
        if mode == "reviewed, c":
            return c["tp"] + c["n_call"], c["tp"] + n_other
        ok = c["tp"] + c["n_call"] + c["q_call"] + (c["n_unsure"] + c["q_unsure"] if mode.endswith("as call") else 0)
        return ok, c["tp"] + n_other + q_all

    rng = np.random.default_rng(0)
    clips = sorted(counts)
    out = {}
    for mode in ("c", "c+?", "reviewed, c", "reviewed, all", "reviewed, all, unsure as call"):
        total: Dict[str, int] = defaultdict(int)
        for c in clips:
            for k, v in counts[c].items():
                total[k] += v
        num, den = prec(total, mode)
        boots = []
        for _ in range(n_boot):
            s: Dict[str, int] = defaultdict(int)
            for c in rng.choice(clips, len(clips)):
                for k, v in counts[c].items():
                    s[k] += v
            a, b = prec(s, mode)
            boots.append(a / b)
        out[mode] = {"right": num, "counted": den, "P": round(num / den, 4),
                     "ci95": [round(float(x), 4) for x in np.percentile(boots, [2.5, 97.5])]}
        print(f"{mode:30s} {num}/{den} = {num / den:.3f}  [{out[mode]['ci95'][0]:.3f}, {out[mode]['ci95'][1]:.3f}]")
    verdicts: Dict[str, int] = defaultdict(int)
    for c in counts.values():
        for k, v in c.items():
            if k != "tp":
                verdicts[k] += v
    out["verdicts"] = dict(sorted(verdicts.items()))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("labels", type=Path)
    ap.add_argument("detections", type=Path)
    ap.add_argument("out", type=Path, help="the review folder (built, or with review_feedback.jsonl for --rescore)")
    ap.add_argument("--model", default="v3")
    ap.add_argument("--rescore", type=Path, help="write precision before / after the verdicts to this JSON")
    a = ap.parse_args()
    if a.rescore:
        res = rescore(a.labels, a.detections, a.out, a.model)
        a.rescore.write_text(json.dumps(res, indent=1))
    else:
        main(a.labels, a.detections, a.out, a.model)
