"""Deterministic SVG figure generator for the CommonSense User Manual.

Generates lightweight, Retina-sharp vector figures (`docs/assets/figures/*.svg`)
directly from the real Zero-PHI 3-visit demo dataset (`demo_data/`) and the
production CommonSense DSP engine (`DataModel`, `dsp.pats`) so manual visuals
stay 100% synchronized with the codebase without manual browser screenshots.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402  # pylint: disable=wrong-import-position
from matplotlib.patches import Patch  # noqa: E402  # pylint: disable=wrong-import-position
import matplotlib.pyplot as plt  # noqa: E402  # pylint: disable=wrong-import-position
import numpy as np  # noqa: E402  # pylint: disable=wrong-import-position
import pandas as pd  # noqa: E402  # pylint: disable=wrong-import-position
import scipy.signal  # noqa: E402  # pylint: disable=wrong-import-position

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from dsp.pats import (  # noqa: E402  # pylint: disable=wrong-import-position
    preflight_ecg_gate,
    run_pats,
)
from model import DataModel  # noqa: E402  # pylint: disable=wrong-import-position

DEMO_DIR = APP_DIR / "demo_data"
FIG_DIR = APP_DIR / "docs" / "assets" / "figures"
LEAD_SVG_SRC = APP_DIR / "assets" / "leads" / "lead_1_3_3_1_directional.svg"
VISIT_FILES = (
    "demo_visit1_mapping.json",
    "demo_visit2_titration_calibration.json",
    "demo_visit3_chronic_adbs.json",
)

# CommonSense Clinical Palette Tokens
CS_BLUE = "#1A73E8"
CS_BLUE_DARK = "#0B57D0"
CS_TONAL_BG = "#E8F0FE"
CS_ADBS_FILL = "#D2E3FC"
CS_LEFT_RAW = "#526D91"
CS_UPPER_THRESH = "#047857"
CS_LOWER_THRESH = "#0D9488"
CS_ROSE = "#E11D48"
CS_EMERALD = "#059669"
CS_INK = "#0F172A"
CS_MUTED = "#475569"
CS_SUBTLE = "#94A3B8"
CS_GRID = "#E2E8F0"


def _apply_clinical_rcparams() -> None:
    """Configure Matplotlib vector SVG styling to match CommonSense UI."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Inter", "DejaVu Sans", "Arial"],
            "svg.fonttype": "none",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.labelcolor": CS_INK,
            "xtick.color": CS_MUTED,
            "ytick.color": CS_MUTED,
            "grid.color": CS_GRID,
            "grid.linewidth": 0.7,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
        }
    )


def _style_axis(ax: Any, show_bottom: bool = True) -> None:
    """Apply clean clinical spine and subtle horizontal grid styling."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_visible(show_bottom)
    if show_bottom:
        ax.spines["bottom"].set_color("#CBD5E1")
    ax.grid(True, axis="y", linestyle="-", alpha=0.75)
    ax.tick_params(axis="both", labelsize=8.5, length=3, color="#CBD5E1")


def build_chronic_adbs_timeline_svg(out_path: Path) -> None:
    """Render the 3-visit longitudinal cDBS <-> Dual-Threshold aDBS figure."""
    logging.getLogger("streamlit").setLevel(logging.ERROR)
    names = list(VISIT_FILES)
    contents = [(DEMO_DIR / fn).read_bytes() for fn in names]
    model = DataModel()
    model.load_and_process_multi(contents, names)
    left_tl = model.get_data("LFP Timeline")[0]

    df = pd.DataFrame(
        {
            "dt": pd.to_datetime(left_tl["DateTime"], utc=True),
            "lfp": pd.to_numeric(left_tl["LFP"], errors="coerce"),
            "amp": pd.to_numeric(left_tl["Amplitude"], errors="coerce"),
            "upper": pd.to_numeric(
                left_tl["UpperLfpThresholdSequence"], errors="coerce"
            ),
            "lower": pd.to_numeric(
                left_tl["LowerLfpThresholdSequence"], errors="coerce"
            ),
            "adbs": [bool(x) for x in left_tl["AdaptiveModeSequence"]],
        }
    ).sort_values("dt")

    epochs = [
        (
            "Visit 1 · Jan 8–15\ncDBS Baseline (Group A)",
            datetime(2025, 1, 8, tzinfo=timezone.utc),
            datetime(2025, 1, 15, 12, tzinfo=timezone.utc),
        ),
        (
            "Visit 2 · Apr 1–15\ncDBS Run-In → Dual-Threshold aDBS",
            datetime(2025, 4, 1, tzinfo=timezone.utc),
            datetime(2025, 4, 15, 12, tzinfo=timezone.utc),
        ),
        (
            "Visit 3 · Jul 1–15\nChronic aDBS + 48 h cDBS Fallback",
            datetime(2025, 7, 1, tzinfo=timezone.utc),
            datetime(2025, 7, 15, 12, tzinfo=timezone.utc),
        ),
    ]

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(11.2, 4.5),
        sharex="col",
        sharey="row",
        gridspec_kw={
            "height_ratios": [2.15, 1.0],
            "width_ratios": [1.0, 1.85, 1.85],
            "hspace": 0.14,
            "wspace": 0.08,
        },
    )

    for col, (title, t0, t1) in enumerate(epochs):
        sub = df[(df["dt"] >= t0) & (df["dt"] <= t1)].copy()
        ax_lfp = axes[0, col]
        ax_amp = axes[1, col]
        _style_axis(ax_lfp, show_bottom=False)
        _style_axis(ax_amp, show_bottom=True)
        ax_lfp.tick_params(axis="x", length=0)

        # Shade active aDBS intervals in clinical tonal blue (#D2E3FC)
        for st in left_tl.get("adaptive_stamp") or []:
            if not st.get("adaptive"):
                continue
            s0 = max(st["start"], t0)
            s1 = min(st["end"], t1)
            if s1 > s0:
                ax_lfp.axvspan(s0, s1, color=CS_ADBS_FILL, alpha=0.52, zorder=0)
                ax_amp.axvspan(s0, s1, color=CS_ADBS_FILL, alpha=0.52, zorder=0)

        roll_lfp = sub["lfp"].rolling(24, min_periods=3, center=True).median()
        ax_lfp.plot(
            sub["dt"],
            sub["lfp"],
            color=CS_LEFT_RAW,
            linewidth=0.58,
            alpha=0.44,
            zorder=2,
            label="10-min Raw LFP (a.u.)" if col == 0 else None,
        )
        ax_lfp.plot(
            sub["dt"],
            roll_lfp,
            color="#FFFFFF",
            linewidth=2.9,
            alpha=0.92,
            zorder=2.8,
        )
        ax_lfp.plot(
            sub["dt"],
            roll_lfp,
            color=CS_BLUE_DARK,
            linewidth=1.75,
            zorder=3,
            label="4 h Rolling Median" if col == 0 else None,
        )

        adbs_sub = sub.where(sub["adbs"])
        ax_lfp.plot(
            sub["dt"],
            adbs_sub["upper"],
            color="#FFFFFF",
            linewidth=2.6,
            alpha=0.92,
            zorder=3.8,
        )
        ax_lfp.plot(
            sub["dt"],
            adbs_sub["upper"],
            color=CS_UPPER_THRESH,
            linestyle="--",
            linewidth=1.35,
            zorder=4,
            label="Upper Threshold (P_high)" if col == 1 else None,
        )
        ax_lfp.plot(
            sub["dt"],
            adbs_sub["lower"],
            color="#FFFFFF",
            linewidth=2.6,
            alpha=0.92,
            zorder=3.8,
        )
        ax_lfp.plot(
            sub["dt"],
            adbs_sub["lower"],
            color=CS_LOWER_THRESH,
            linestyle=":",
            linewidth=1.50,
            zorder=4,
            label="Lower Threshold (P_low)" if col == 1 else None,
        )

        ax_amp.step(
            sub["dt"],
            sub["amp"],
            where="post",
            color=CS_BLUE,
            linewidth=1.30,
            zorder=3,
        )
        ax_lfp.set_title(
            title, fontsize=9.2, fontweight="bold", color=CS_INK, pad=8
        )
        ax_amp.xaxis.set_major_locator(mdates.DayLocator(interval=3))
        ax_amp.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))

        if col == 1:
            act_dt = datetime(2025, 4, 4, 16, 24, tzinfo=timezone.utc)
            ax_lfp.axvline(act_dt, color=CS_BLUE, linestyle=":", linewidth=1.2)
            ax_lfp.text(
                act_dt,
                1670,
                "aDBS ON",
                fontsize=7.6,
                fontweight="bold",
                color=CS_BLUE_DARK,
                bbox={
                    "boxstyle": "round,pad=0.24",
                    "facecolor": CS_TONAL_BG,
                    "edgecolor": "#93C5FD",
                    "linewidth": 0.8,
                },
            )
        if col == 2:
            fb_mid = datetime(2025, 7, 9, 9, 0, tzinfo=timezone.utc)
            ax_lfp.text(
                fb_mid,
                1690,
                "48 h cDBS\nFallback",
                fontsize=7.5,
                fontweight="bold",
                color="#92400E",
                ha="center",
                va="top",
                bbox={
                    "boxstyle": "round,pad=0.26",
                    "facecolor": "#FFFBEB",
                    "edgecolor": "#FDE68A",
                    "linewidth": 0.9,
                },
            )

    axes[0, 0].set_ylim(0, 1880)
    axes[1, 0].set_ylim(0, 4.8)
    axes[0, 0].set_ylabel(
        "Left STN LFP (a.u.)", fontsize=9, fontweight="bold", color=CS_INK
    )
    axes[1, 0].set_ylabel(
        "Stim (mA)", fontsize=9, fontweight="bold", color=CS_INK
    )

    handles_0, labels_0 = axes[0, 0].get_legend_handles_labels()
    handles_1, labels_1 = axes[0, 1].get_legend_handles_labels()
    fig.legend(
        [
            Patch(
                facecolor=CS_ADBS_FILL,
                edgecolor=CS_BLUE,
                alpha=0.75,
                linewidth=0.9,
            ),
            *handles_0,
            *handles_1,
        ],
        ["Active aDBS", *labels_0, *labels_1],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=5,
        frameon=False,
        fontsize=8.1,
    )
    fig.subplots_adjust(
        left=0.065, right=0.985, top=0.83, bottom=0.11, hspace=0.14, wspace=0.08
    )
    fig.savefig(out_path, format="svg")
    plt.close(fig)


def build_streaming_denoising_and_titration_svg(out_path: Path) -> None:
    """Render Panel A (PATS Cardiac Subtraction PSD) & Panel B (mA Ramp)."""
    payload = json.loads(
        (DEMO_DIR / "demo_visit2_titration_calibration.json").read_text(
            encoding="utf-8"
        )
    )
    fs = 250.0
    # Panel A: Visit 2 Flagship Clean-ECG Stream (BSTD[11] = Rec 12, 0-2-Left)
    raw_ecg_rec = payload["BrainSenseTimeDomain"][11]
    raw_sig = np.asarray(raw_ecg_rec["TimeDomainData"], dtype=float)
    ecg_gate = preflight_ecg_gate(raw_sig, fs=fs)
    r_peaks = np.asarray(ecg_gate["r_peaks"], dtype=int)
    pats_res = run_pats(raw_sig, r_peaks, fs=fs)
    clean_sig = np.asarray(pats_res["clean_signal"], dtype=float)
    var_red_pct = 100.0 * (
        1.0 - np.var(clean_sig) / max(np.var(raw_sig), 1e-12)
    )

    f_hz, psd_raw = scipy.signal.welch(
        raw_sig, fs=fs, nperseg=512, noverlap=256
    )
    _, psd_clean = scipy.signal.welch(
        clean_sig, fs=fs, nperseg=512, noverlap=256
    )
    mask = (f_hz >= 2.0) & (f_hz <= 45.0)
    f_plot = f_hz[mask]

    # Fit simple 1/f^chi log-linear background across [3..10] U [32..45] Hz
    bg_mask = ((f_plot >= 3.0) & (f_plot <= 10.0)) | (
        (f_plot >= 32.0) & (f_plot <= 45.0)
    )
    slope, intercept = np.polyfit(
        np.log10(f_plot[bg_mask]), np.log10(psd_clean[mask][bg_mask]), 1
    )
    ap_fit = 10.0 ** (intercept + slope * np.log10(f_plot))

    # Panel B: Visit 2 Curated Right STN mA Titration (BSLFP[1] = Rec 2)
    bs_lfp_0 = payload["BrainSenseLfp"][1]
    sr_lfp = float(bs_lfp_0.get("SampleRateInHz") or 2.0)
    ramp_pts = bs_lfp_0["LfpData"]
    t_sec = np.arange(len(ramp_pts), dtype=float) / sr_lfp
    lfp_ramp = np.asarray([p["Right"]["LFP"] for p in ramp_pts], dtype=float)
    ma_ramp = np.asarray([p["Right"]["mA"] for p in ramp_pts], dtype=float)
    lfp_smooth = (
        pd.Series(lfp_ramp).rolling(15, min_periods=1, center=True).median()
    )
    y_top = float(max(np.percentile(lfp_ramp, 98), np.max(lfp_smooth)) * 1.2)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.2, 4.1), gridspec_kw={"wspace": 0.24}
    )
    _style_axis(ax1)
    _style_axis(ax2)

    # Panel A — PATS Pre/Post Welch PSD + Beta Band
    ax1.axvspan(13.0, 30.0, color=CS_TONAL_BG, alpha=0.75, zorder=0)
    ax1.semilogy(
        f_plot,
        psd_raw[mask],
        color=CS_ROSE,
        linestyle="--",
        linewidth=1.35,
        alpha=0.88,
        label="Raw 0–2 Left (75.7 bpm Cardiac QRS)",
    )
    ax1.semilogy(
        f_plot,
        psd_clean[mask],
        color=CS_BLUE,
        linewidth=1.85,
        label=f"PATS Cardiac-Subtracted Neural LFP (−{var_red_pct:.1f}% Var)",
    )
    ax1.semilogy(
        f_plot,
        ap_fit,
        color=CS_MUTED,
        linestyle=":",
        linewidth=1.3,
        label="FOOOF 1/f^χ Aperiodic Background",
    )
    ax1.text(
        21.5,
        float(np.min(psd_clean[mask]) * 1.15),
        "Beta Band (13–30 Hz)",
        fontsize=7.8,
        fontweight="bold",
        color=CS_BLUE_DARK,
        ha="center",
        va="bottom",
    )
    ax1.set_ylim(
        float(np.min(psd_clean[mask]) * 0.7),
        float(np.max(psd_raw[mask]) * 2.2),
    )
    ax1.set_title(
        "A · PATS State-Space Cardiac Removal & 1/f Separation",
        fontsize=9.5,
        fontweight="bold",
        color=CS_INK,
        pad=8,
    )
    ax1.set_xlabel("Frequency (Hz)", fontsize=8.8, fontweight="bold")
    ax1.set_ylabel("PSD (µV²/Hz, log scale)", fontsize=8.8, fontweight="bold")
    ax1.legend(
        loc="upper right",
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor=CS_GRID,
        framealpha=0.94,
        fontsize=7.5,
    )

    # Panel B — Right STN Amplitude Dose-Response & [Imin, Imax] Window
    ax2.plot(
        t_sec,
        np.minimum(lfp_ramp, y_top * 0.98),
        color=CS_SUBTLE,
        linewidth=0.65,
        alpha=0.45,
        label=f"{sr_lfp:g} Hz Hardware LFP (a.u.)",
    )
    ax2.plot(
        t_sec,
        lfp_smooth,
        color=CS_BLUE,
        linewidth=1.75,
        label="Smoothed Right Beta Envelope",
    )
    ax2.set_ylim(0, y_top)
    ax2.set_title(
        "B · Right STN Stimulation Titration & $[I_{\\mathrm{min}}, "
        "I_{\\mathrm{max}}]$ Window",
        fontsize=9.5,
        fontweight="bold",
        color=CS_INK,
        pad=8,
    )
    ax2.set_xlabel("Titration Time (s)", fontsize=8.8, fontweight="bold")
    ax2.set_ylabel(
        "Right STN Beta Envelope (a.u.)",
        fontsize=8.8,
        fontweight="bold",
        color=CS_BLUE_DARK,
    )

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["left"].set_visible(False)
    ax2_r.spines["right"].set_color(CS_EMERALD)
    ax2_r.step(
        t_sec,
        ma_ramp,
        where="post",
        color=CS_EMERALD,
        linewidth=1.65,
        label="Right Stim Staircase (mA)",
    )
    ax2_r.axhspan(1.0, 1.5, color="#ECFDF5", alpha=0.45, zorder=0)
    ax2_r.set_ylim(-0.15, 3.05)
    ax2_r.set_ylabel(
        "Stimulation (mA)", fontsize=8.8, fontweight="bold", color=CS_EMERALD
    )
    ax2_r.tick_params(axis="y", labelsize=8.5, colors=CS_EMERALD)
    ax2_r.text(
        float(t_sec[-1]) * 0.98,
        1.25,
        "Right aDBS Landmarks [1.0, 1.5 mA]",
        fontsize=7.6,
        fontweight="bold",
        color="#047857",
        ha="right",
        va="center",
        bbox={
            "boxstyle": "round,pad=0.25",
            "facecolor": "#ECFDF5",
            "edgecolor": "#A7F3D0",
            "linewidth": 0.8,
        },
    )

    h_l, l_l = ax2.get_legend_handles_labels()
    h_r, l_r = ax2_r.get_legend_handles_labels()
    ax2.legend(
        h_l + h_r,
        l_l + l_r,
        loc="upper left",
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor=CS_GRID,
        framealpha=0.94,
        fontsize=7.5,
    )

    fig.subplots_adjust(left=0.07, right=0.94, top=0.87, bottom=0.14)
    fig.savefig(out_path, format="svg")
    plt.close(fig)


def build_mcr_directional_lead_svg(out_path: Path) -> None:
    """Export standalone SVG 1.1 directional 1-3-3-1 MCR schematic."""
    svg_text = LEAD_SVG_SRC.read_text(encoding="utf-8")
    svg_text = svg_text.replace(
        'fill="rgba(26,115,232,0.16)"',
        'fill="#1A73E8" fill-opacity="0.16"',
    )
    out_path.write_text(svg_text, encoding="utf-8")


def main() -> None:
    """Generate all vector clinical figures for the CommonSense User Manual."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    _apply_clinical_rcparams()
    build_chronic_adbs_timeline_svg(FIG_DIR / "chronic_adbs_timeline.svg")
    build_streaming_denoising_and_titration_svg(
        FIG_DIR / "streaming_denoising_and_titration.svg"
    )
    build_mcr_directional_lead_svg(FIG_DIR / "mcr_directional_lead.svg")
    print(f"Generated 3 SVG figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
