"""tools/synth/generate.py: placement, SNR, excerpts, and a small set written end to end."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import tools.synth.generate as g

SR = g.SR


def _donors(rng: np.random.Generator) -> tuple[dict, dict]:
    by_type, audio = {}, {}
    for t, (f, d) in {"phee": (7_000, 1.5), "tsik": (12_000, 0.1), "trill": (9_000, 0.3)}.items():
        for k in range(3):
            did = f"{t}_{k:03d}"
            tt = np.arange(int(d * SR)) / SR
            audio[did] = (0.2 * np.sin(2 * np.pi * f * tt) + 0.001 * rng.standard_normal(len(tt))).astype(np.float32)
            by_type.setdefault(t, []).append({"donor_id": did, "call_type": t})
    return by_type, audio


def test_place_keeps_gaps_and_edges() -> None:
    rng = np.random.default_rng(0)
    for _ in range(200):
        durs = list(rng.uniform(0.1, 4, rng.integers(1, 15)))
        on = g.place(durs, rng)
        if on is None:
            assert g.LENGTH_S - 2 * g.EDGE_S - sum(durs) - g.GAP_S * (len(durs) - 1) < 0
            continue
        assert on[0] >= g.EDGE_S - 1e-9 and on[-1] + durs[-1] <= g.LENGTH_S - g.EDGE_S + 1e-9
        assert all(on[k + 1] - (on[k] + durs[k]) >= g.GAP_S - 1e-9 for k in range(len(durs) - 1))
    assert g.place([30.0, 30.0], rng) is None


def test_every_call_meets_its_snr_and_types_are_uniform() -> None:
    rng = np.random.default_rng(1)
    donors, audio = _donors(rng)
    bg = g.ArrayBackground(0.01 * rng.standard_normal(90 * SR))
    types = Counter()
    for k in range(8):
        y, events, start = g.make_recording(f"r{k}", 1.5, donors, audio, bg, [(0, bg.frames)], rng)
        b = bg.read(start, len(y))
        assert len(y) == g.LENGTH_S * SR and 0 <= start <= bg.frames - len(y)
        b_bp, call_bp = g.bandpass(b), g.bandpass(y - b)
        for e in events:
            i, j = int(round(e.onset_s * SR)), int(round(e.offset_s * SR))
            assert abs(g.rms(call_bp[i:j]) / g.rms(b_bp[i:j]) - 1.5) < 0.02
            types[e.call_type] += 1
        assert all(b2.onset_s - a.offset_s >= g.GAP_S - 1e-3 for a, b2 in zip(events, events[1:]))
    n = sum(types.values())
    assert 8 * 21 * 0.7 < n < 8 * 21 * 1.3
    assert all(abs(c / n - 1 / 3) < 0.1 for c in types.values())


def test_short_spans_are_joined_to_a_minute() -> None:
    rng = np.random.default_rng(2)
    bg = g.ArrayBackground(np.ones(30 * SR))
    x, start = g.excerpt(bg, [(0, 12 * SR), (15 * SR, 27 * SR)], rng)
    assert len(x) == g.LENGTH_S * SR and start in (0, 15 * SR)
    assert np.allclose(x, 1.0)                    # crossfades of a constant leave it constant


def test_make_writes_audio_and_the_answer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(3)
    donors, audio = _donors(rng)
    (tmp_path / "donors" / "audio").mkdir(parents=True)
    rows = []
    for t, ds in donors.items():
        for d in ds:
            clip = np.concatenate([np.zeros(SR // 10, np.float32), audio[d["donor_id"]], np.zeros(SR // 10, np.float32)])
            sf.write(tmp_path / "donors" / "audio" / f"{d['donor_id']}.flac", clip, SR)
            rows.append({"donor_id": d["donor_id"], "call_type": t, "onset_s": 0.1, "offset_s": 0.1 + len(audio[d["donor_id"]]) / SR})
    with open(tmp_path / "donors" / "donors.tsv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    bgdir = tmp_path / "bg"
    (bgdir / "audio").mkdir(parents=True)
    sf.write(bgdir / "audio" / "n1.flac", (0.01 * rng.standard_normal(70 * SR)).astype(np.float32), SR, subtype="PCM_24")
    g.make(tmp_path / "donors", bgdir, tmp_path / "out", n=2, levels=[1.5, 1.0], seed=0)
    recs = list(csv.DictReader(open(tmp_path / "out" / "recordings.tsv"), delimiter="\t"))
    events = list(csv.DictReader(open(tmp_path / "out" / "events.tsv"), delimiter="\t"))
    assert [r["rec_id"] for r in recs] == ["snr1.5_0000", "snr1.5_0001", "snr1_0000", "snr1_0001"]
    assert sum(int(r["n_calls"]) for r in recs) == len(events)
    assert sf.info(tmp_path / "out" / "audio" / "snr1_0001.flac").duration == g.LENGTH_S


def test_extract_brings_96k_to_48k_as_the_detector_does(tmp_path: Path) -> None:
    # A 96 kHz 4-capsule night (the November 2026 format): a 3 kHz tone the detector should keep, and a 30 kHz
    # tone above the 24 kHz Nyquist limit of the 48 kHz output, which must vanish rather than alias to 18 kHz.
    sr96, dur = 96_000, 4.0
    t = np.arange(int(dur * sr96)) / sr96
    mono = 0.1 * np.sin(2 * np.pi * 3_000 * t) + 0.1 * np.sin(2 * np.pi * 30_000 * t)
    x = np.stack([mono * k for k in (0.8, 0.9, 1.1, 1.2)], axis=1).astype(np.float32)   # capsule mean = mono
    path = tmp_path / "night96.wav"
    sf.write(path, x, sr96, subtype="FLOAT")
    (tmp_path / "candidates.json").write_text(json.dumps({"candidates": [{"recording_id": "n96", "path": str(path)}]}))
    (tmp_path / "bg_feedback.jsonl").write_text(json.dumps({"recording_id": "n96", "verdict": "approve"}))
    g.extract(tmp_path)
    y, sr = sf.read(tmp_path / "audio" / "n96.flac", dtype="float32")
    assert sr == SR and len(y) == int(dur * SR)
    expected = g.resample_audio(x.mean(axis=1), sr96, SR)
    assert np.max(np.abs(y - expected)) < 1e-5                 # the detector's own resampler, up to 24-bit rounding
    spec = np.abs(np.fft.rfft(y[SR:3 * SR] * np.hanning(2 * SR)))
    f = np.fft.rfftfreq(2 * SR, 1 / SR)
    # resample_poly's default Kaiser window (beta 5) attenuates the stopband by ~55-60 dB: the 30 kHz tone leaves
    # an 18 kHz alias at about -57 dB, the same the detector's stream gets. Anything worse than -50 dB is a bug.
    assert spec[np.argmin(np.abs(f - 18_000))] < 10 ** (-50 / 20) * spec[np.argmin(np.abs(f - 3_000))]


def test_background_half_can_differ_from_the_donor_half(tmp_path: Path) -> None:
    rng = np.random.default_rng(4)
    donors, audio = _donors(rng)
    (tmp_path / "donors" / "audio").mkdir(parents=True)
    rows = []
    for t, ds in donors.items():
        for d in ds:
            sf.write(tmp_path / "donors" / "audio" / f"{d['donor_id']}.flac", audio[d["donor_id"]], SR)
            rows.append({"donor_id": d["donor_id"], "call_type": t, "onset_s": 0.0,
                         "offset_s": len(audio[d["donor_id"]]) / SR})
    with open(tmp_path / "donors" / "donors.tsv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    bgdir = tmp_path / "bg"
    (bgdir / "audio").mkdir(parents=True)
    names = [f"n{k}" for k in range(4)]
    for name in names:
        sf.write(bgdir / "audio" / f"{name}.flac", (0.01 * rng.standard_normal(62 * SR)).astype(np.float32), SR,
                 subtype="PCM_24")
    g.make(tmp_path / "donors", bgdir, tmp_path / "out", n=24, levels=[1.5], seed=0, which="test", bg_which="all")
    recs = list(csv.DictReader(open(tmp_path / "out" / "recordings.tsv"), delimiter="\t"))
    events = list(csv.DictReader(open(tmp_path / "out" / "events.tsv"), delimiter="\t"))
    assert {r["half"] for r in recs} == {"test"} and {r["background_half"] for r in recs} == {"all"}
    assert {r["background"] for r in recs} == set(names)        # every background, not just the test half
    test_donors = {d for ds in donors.values() for d in g.half([x["donor_id"] for x in ds], "test")}
    assert {e["donor_id"] for e in events} <= test_donors       # donors still from the test half only


def test_approved_reads_the_last_verdict(tmp_path: Path) -> None:
    (tmp_path / "candidates.json").write_text(json.dumps({"candidates": [{"recording_id": "a"}, {"recording_id": "b"}]}))
    (tmp_path / "bg_feedback.jsonl").write_text("\n".join(json.dumps(d) for d in (
        {"recording_id": "a", "verdict": "approve"}, {"recording_id": "b", "verdict": "approve"},
        {"recording_id": "b", "verdict": "reject"})))
    assert [c["recording_id"] for c in g.approved(tmp_path)] == ["a"]


def test_library_serves_a_set(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tools.corpus.call_library import SynthSet
    test_make_writes_audio_and_the_answer(tmp_path, monkeypatch)
    st = SynthSet(tmp_path / "out")
    assert sum(len(v) for v in st.events.values()) == sum(int(r["n_calls"]) for r in st.rows)
    x, sr = st.audio("snr1.5_0000")
    assert sr == SR and len(x) == g.LENGTH_S * SR
    with pytest.raises(KeyError):
        st.audio("../events")


def test_donors_are_raw_unless_cleaning_is_asked(tmp_path: Path) -> None:
    """Raw by default; with ``clean``, off the tone's band the donor is far quieter than the raw clip."""
    rng = np.random.default_rng(4)
    t = np.arange(SR // 2) / SR
    clip = 0.01 * rng.standard_normal(2 * SR)
    clip[SR // 2:SR] += 0.3 * np.sin(2 * np.pi * 7_000 * t)
    (tmp_path / "audio").mkdir()
    sf.write(tmp_path / "audio" / "phee_000.flac", clip.astype(np.float32), SR)
    (tmp_path / "donors.tsv").write_text("donor_id\tcall_type\tonset_s\toffset_s\nphee_000\tphee\t0.5\t1.0\n")
    _, raw_audio = g.load_donors(tmp_path)
    assert np.allclose(raw_audio["phee_000"], clip[SR // 2:SR], atol=1e-4)   # raw by default (FLAC 16-bit)
    _, audio = g.load_donors(tmp_path, clean=True)
    from scipy import signal
    hi = signal.butter(4, (14_000, 20_000), btype="bandpass", fs=SR, output="sos")
    raw, cleaned = clip[SR // 2:SR], audio["phee_000"]
    assert len(cleaned) == len(raw)
    assert 20 * np.log10(g.rms(signal.sosfiltfilt(hi, raw)) / g.rms(signal.sosfiltfilt(hi, cleaned))) > 10


def test_halves_are_disjoint_and_cover() -> None:
    items = [f"d{k:02d}" for k in range(11)]
    tr, te = g.half(items, "train"), g.half(items, "test")
    assert len(tr) == 6 and len(te) == 5 and not set(tr) & set(te) and sorted(tr + te) == items
    assert g.half(items, "train") == tr and g.half(list(reversed(items)), "train") == tr   # fixed, order-free
    assert g.half(items, "all") == items
