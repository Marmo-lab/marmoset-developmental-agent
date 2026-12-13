"""One view for every piece of audio we look at: the waveform on top, the spectrogram under it, same time axis.

Why (user, 2026-12-13, after the meeting with Didi). A spectrogram shows where the energy is in frequency; the
waveform shows how much the signal itself changes when a call is present, its "width" against the background, which
is how Didi reads SNR. Seeing both, for real and synthetic recordings alike, shows how clearly each call stands out.

``wave_spec`` draws into a rectangle of a figure (figure fractions), so callers keep their own layout and any page
that maps a click to time by the axes' horizontal fractions keeps working: both panels share the rectangle's x.

The waveform is drawn as a min/max envelope per output pixel column when the signal is long, so a whole minute (or an
hour) plots fast and still shows every peak. Say which signal it is (``wave_label``): the raw capsule mean, or the
1 kHz high-pass the detector itself applies (``highpass_hz=1000``), which removes the loud low-frequency room noise
that otherwise hides calls on the raw waveform.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np
from scipy import signal


def envelope(x: np.ndarray, n_cols: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-column (index, min, max) of ``x`` cut into ``n_cols`` equal pieces; ``x`` itself when it is shorter."""
    if len(x) <= 2 * n_cols:
        i = np.arange(len(x))
        return i, x, x
    edges = np.linspace(0, len(x), n_cols + 1).astype(int)
    lo = np.minimum.reduceat(x, edges[:-1])
    hi = np.maximum.reduceat(x, edges[:-1])
    return (edges[:-1] + edges[1:]) / 2, lo, hi


def wave_above(ax_spec, x: np.ndarray, sr: int, t0: float = 0.0, highpass_hz: Optional[float] = None,
               wave_label: Optional[str] = None, size: str = "38%", pad: float = 0.04,
               spans: Sequence[Tuple[float, float]] = (), wave_ylim: Optional[float] = None,
               label_fontsize: float = 7):
    """Put the waveform of ``x`` (mono, ``sr``, starting at ``t0`` s) above an existing spectrogram axes.

    For views that already draw their spectrogram (subplot grids, pages): the spectrogram axes gives up ``size`` of
    its height to a new waveform axes on top that shares its x axis; the horizontal extent is unchanged, so a page
    that maps a click to time by the axes' horizontal fractions keeps working. Works with ``tight_layout``. A
    title already set on the spectrogram moves to the waveform, on top. Returns the waveform axes.
    """
    from mpl_toolkits.axes_grid1 import make_axes_locatable

    x = np.asarray(x, dtype=np.float64)
    x = x - np.mean(x) if len(x) else x
    if highpass_hz and len(x) > 64:
        sos = signal.butter(5, highpass_hz / (sr / 2), btype="highpass", output="sos")
        x = signal.sosfiltfilt(sos, x)
    ax_w = make_axes_locatable(ax_spec).append_axes("top", size=size, pad=pad, sharex=ax_spec)
    fig = ax_spec.figure
    width_px = fig.get_figwidth() * fig.dpi * ax_spec.get_position().width
    i, lo, hi = envelope(x, max(100, int(width_px)))
    ax_w.fill_between(t0 + np.asarray(i) / sr, lo, hi, color="#2a3f4f", lw=0.4)
    peak = wave_ylim or (float(np.max(np.abs(x))) if len(x) else 0.0) or 1.0
    ax_w.set_ylim(-peak * 1.05, peak * 1.05)
    ax_w.axhline(0, color="#999", lw=0.4)
    ax_w.set_yticks([])
    ax_w.tick_params(labelbottom=False, bottom=False)
    for a, b in spans:
        ax_w.axvspan(a, b, color="#4fc1b8", alpha=0.18, lw=0)
    label = wave_label if wave_label is not None else (
        "waveform" + (f", high-pass {highpass_hz / 1000:g} kHz" if highpass_hz else ""))
    if label:
        ax_w.text(0.003, 0.95, label, transform=ax_w.transAxes, va="top", fontsize=label_fontsize, color="#555")
    for loc, text in (("left", ax_spec._left_title), ("center", ax_spec.title)):
        if text.get_text():
            ax_w.set_title(text.get_text(), loc=loc, fontsize=text.get_fontsize(), color=text.get_color(),
                           fontweight=text.get_fontweight())
            ax_spec.set_title("", loc=loc)
    return ax_w


def wave_spec(fig, rect: Sequence[float], x: np.ndarray, sr: int, t0: float = 0.0, fmax: float = 24_000.0,
              highpass_hz: Optional[float] = None, wave_label: Optional[str] = None, title: Optional[str] = None,
              spans: Sequence[Tuple[float, float]] = (), db_range: float = 70.0, vmax: Optional[float] = None,
              nperseg: int = 1024, wave_frac: float = 0.32, wave_ylim: Optional[float] = None):
    """Draw ``x`` (mono, ``sr``) as waveform over spectrogram in ``rect`` = [left, bottom, width, height].

    ``spans`` (seconds, on the same clock as ``t0``) are shaded on both panels, e.g. labelled or planted calls.
    ``vmax`` fixes the spectrogram's top in dB (else the clip's maximum), ``db_range`` its depth; ``wave_ylim`` fixes
    the waveform's half-height (else its own peak), so several views can share one scale. Returns (ax_wave, ax_spec).
    """
    x = np.asarray(x, dtype=np.float64)
    x = x - np.mean(x)
    if highpass_hz:
        sos = signal.butter(5, highpass_hz / (sr / 2), btype="highpass", output="sos")
        x = signal.sosfiltfilt(sos, x)
    left, bottom, width, height = rect
    gap = 0.012
    hw = height * wave_frac
    ax_w = fig.add_axes([left, bottom + height - hw, width, hw])
    ax_s = fig.add_axes([left, bottom, width, height - hw - gap], sharex=ax_w)
    t_end = t0 + len(x) / sr
    n_cols = max(200, int(fig.get_figwidth() * fig.dpi * width))
    i, lo, hi = envelope(x, n_cols)
    t = t0 + np.asarray(i) / sr
    ax_w.fill_between(t, lo, hi, color="#2a3f4f", lw=0.4, step=None)
    peak = wave_ylim or float(np.max(np.abs(x))) or 1.0
    ax_w.set_ylim(-peak * 1.05, peak * 1.05)
    ax_w.axhline(0, color="#999", lw=0.4)
    ax_w.set_yticks([])
    ax_w.tick_params(labelbottom=False, labelsize=7)
    label = wave_label or ("waveform" + (f", high-pass {highpass_hz / 1000:g} kHz" if highpass_hz else ", raw"))
    ax_w.text(0.002, 0.97, label, transform=ax_w.transAxes, va="top", fontsize=7, color="#444")
    if title:
        ax_w.set_title(title, loc="left", fontsize=9)
    f, ts, z = signal.stft(x, sr, nperseg=nperseg, noverlap=nperseg * 3 // 4, boundary=None, padded=False)
    keep = f <= fmax
    db = 20 * np.log10(np.abs(z[keep]) + 1e-12)
    top = vmax if vmax is not None else float(db.max())
    ax_s.imshow(db, origin="lower", aspect="auto", cmap="magma", vmin=top - db_range, vmax=top,
                extent=[t0 + ts[0] - nperseg / sr / 8 if len(ts) else t0, t0 + ts[-1] + nperseg / sr / 8 if len(ts) else t_end,
                        0, f[keep][-1] / 1000])
    ax_s.set_xlim(t0, t_end)
    ax_s.set_ylabel("kHz", fontsize=7)
    ax_s.tick_params(labelsize=7)
    # Marked spans: light shading on the waveform, but only a thin bar along the spectrogram's top edge, so the
    # call's own time-frequency shape is never covered.
    for a, b in spans:
        ax_w.axvspan(a, b, color="#4fc1b8", alpha=0.18, lw=0)
        ax_s.axvspan(a, b, ymin=0.975, ymax=1.0, color="#4fc1b8", alpha=0.95, lw=0)
    return ax_w, ax_s
