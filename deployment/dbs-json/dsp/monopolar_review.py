"""
3D Monopolar Contact Review (MCR) Spatial Projection & Lead Localization DSP.

Implements Strelow-derived ring-level estimation, Behnke inverse-square (2025),
Strelow endpoint-weighted directional estimation (2022 / 2026 variant), Busch
frequency-ratio directional estimation (2023), strict hardware/montage
eligibility, and tie-aware method-agreement logic with zero UI dependencies.
"""

from collections.abc import Sequence
import hashlib
import math
import re
from typing import TYPE_CHECKING, Any
import warnings

import numpy as np
import pandas as pd
from scipy.ndimage import minimum_filter1d
from scipy.signal import hilbert, welch

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    from fooof import FOOOF

from core.config import (
    MCR_ALGORITHM_VERSION,
    MCR_BUSCH_CENTRAL_LEVEL_CONTACTS,
    MCR_BUSCH_DENOM_REL_TOL,
    MCR_BUSCH_REQUIRED_PAIRS,
    MCR_DIR_6SEG_CONTACTS,
    MCR_DIR_9SEG_PAIRS,
    MCR_DIR_ALL_8_CONTACTS,
    MCR_DIR_HORIZ_PAIRS,
    MCR_DIR_VERT_PAIRS,
    MCR_PROTOCOLS,
    MCR_RING_4_CONTACTS,
    MCR_RING_ADJACENT_3_PAIRS,
    MCR_RING_REQUIRED_PAIRS,
    MCR_SCHEMA_VERSION,
    MCR_TIE_REL_TOL,
    classify_oscillation_band,
    clean_enum_token,
    extract_lead_configuration_items,
    finite_float_val,
    format_dbs_target,
    resolve_canonical_mcr_method,
    resolve_lead_spec,
    safe_dict_list,
)
from dsp.primitives import SignalPrimitivesMixin


class MonopolarReviewProcessor(SignalPrimitivesMixin):
    """Clinical Monopolar Review (MCR) spatial ranking & localization mixin."""

    if TYPE_CHECKING:
        _get_cached_beta_analysis: Any
        compute_timedomain_segments_and_gaps: Any

    @staticmethod
    def _parse_bipolar_channel_contacts(ch_str: str) -> dict[str, Any]:
        """Parse a Percept channel name or pair token into metadata."""
        raw = str(ch_str or "").strip()
        if " - " in raw and re.match(
            r"^(?:Recording\s+\d+|Rec\s*#?\d+)\b", raw, flags=re.IGNORECASE
        ):
            raw = raw.split(" - ", 1)[1].strip()
        base = raw.split(" [", maxsplit=1)[0].strip()
        is_virtual = "(virtual)" in base.lower()
        clean = re.sub(r"\(virtual\)", "", base, flags=re.IGNORECASE).strip()

        u = clean.upper().replace("_", "-")
        hemi = "Left" if "LEFT" in u else "Right" if "RIGHT" in u else ""

        word_map = {
            "ZERO": "0",
            "ONE": "1",
            "TWO": "2",
            "THREE": "3",
            "FOUR": "0",
            "FIVE": "1",
            "SIX": "2",
            "SEVEN": "3",
            "EIGHT": "0",
            "NINE": "1",
            "TEN": "2",
            "ELEVEN": "3",
        }
        for w_tok, d_tok in word_map.items():
            u = re.sub(rf"(^|-){w_tok}-([ABC])(?=-|$)", rf"\g<1>{d_tok}\2", u)
            u = re.sub(rf"(^|-){w_tok}(?=-|$)", rf"\g<1>{d_tok}", u)

        core = re.sub(r"-(LEFT|RIGHT)(-RING|-SEGMENT)?$", "", u)
        core = re.sub(r"-(RING|SEGMENT)$", "", core)
        core = re.sub(r"\b([0-9]|1[0-5])-([ABC])\b", r"\1\2", core)

        if "-AND-" in core:
            parts = core.split("-AND-", 1)
        elif "AND" in core:
            parts = core.split("AND", 1)
        elif "-" in core:
            parts = core.split("-", 1)
        else:
            m_compact = re.fullmatch(
                r"(0|1[ABC]?|2[ABC]?|3|8|9[ABC]?|10[ABC]?|11)"
                r"(0|1[ABC]?|2[ABC]?|3|8|9[ABC]?|10[ABC]?|11)",
                core,
            )
            parts = (
                [m_compact.group(1), m_compact.group(2)]
                if m_compact is not None
                else [core, ""]
            )

        def _norm_contact(tok: str) -> str:
            t = re.sub(r"[^0-9A-C]", "", str(tok or "").upper())
            m = re.fullmatch(r"([0-9]+)([A-C]?)", t)
            if m is not None:
                num = int(m.group(1))
                seg = m.group(2)
                if num in (8, 9, 10, 11):
                    t = f"{num - 8}{seg}"
            return t

        c1 = _norm_contact(parts[0]) if len(parts) >= 1 else ""
        c2 = _norm_contact(parts[1]) if len(parts) >= 2 else ""

        valid_contacts = {
            "0",
            "1",
            "2",
            "3",
            "1A",
            "1B",
            "1C",
            "2A",
            "2B",
            "2C",
        }
        if c1 not in valid_contacts or c2 not in valid_contacts or c1 == c2:
            return {
                "valid": False,
                "hemisphere": hemi,
                "c1": c1,
                "c2": c2,
                "pair_code": "",
                "display_pair": base,
                "is_segment": False,
                "is_ring": False,
                "is_virtual": is_virtual,
            }

        order_map = {
            "0": 0,
            "1": 1,
            "1A": 2,
            "1B": 3,
            "1C": 4,
            "2": 5,
            "2A": 6,
            "2B": 7,
            "2C": 8,
            "3": 9,
        }
        flipped_polarity = False
        if order_map[c1] > order_map[c2]:
            c1, c2 = c2, c1
            flipped_polarity = True

        pair_code = f"{c1}{c2}"
        is_seg = len(c1) == 2 or len(c2) == 2
        return {
            "valid": True,
            "hemisphere": hemi or "Left",
            "c1": c1,
            "c2": c2,
            "pair_code": pair_code,
            "display_pair": f"{c1}–{c2}" + (" (Virt)" if is_virtual else ""),
            "is_segment": is_seg,
            "is_ring": not is_seg,
            "is_virtual": is_virtual,
            "flipped_polarity": flipped_polarity,
        }

    @staticmethod
    def _compute_lempel_ziv_complexity(
        signal_arr: np.ndarray, max_samples: int = 2500
    ) -> float:
        """
        Compute normalized binary Lempel-Ziv Complexity (LZC, Kaspar & Schuster
        1987: C(n) / (n / log2(n)))
        using median thresholding. Runs in < 1.5 ms for max_samples=2500.
        """
        arr = np.asarray(signal_arr, dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size < 32:
            return float("nan")
        if arr.size > max_samples:
            step = max(1, arr.size // max_samples)
            arr = arr[::step][:max_samples]
        n = int(arr.size)
        med = float(np.median(arr))
        s = "".join("1" if x > med else "0" for x in arr)
        # Kaspar-Schuster LZ76 dictionary count via fast substring scan
        c = 1
        k = 1
        l_idx = 1
        while True:
            sub = s[l_idx : l_idx + k]
            window = s[0 : l_idx + k - 1]
            if sub in window:
                k += 1
                if l_idx + k > n:
                    c += 1
                    break
            else:
                c += 1
                l_idx += k
                if l_idx >= n:
                    break
                k = 1
        norm = n / max(np.log2(n), 1.0)
        return float(c / norm)

    @staticmethod
    def compute_sense_pair_and_adbs_compatibility(
        contact: str,
        ranked_contacts: list = None,
        primary_scores: dict = None,
    ) -> dict:
        """
        Feature 1: Dual-Mode MCR Contact Recommendation (Open-Loop cDBS vs.
        BrainSense / aDBS).
        Maps each monopolar contact to its required symmetric flanking
        BrainSense sensing pair
        (Medtronic BrainSense Compendium p. 3 & Binder et al. 2023 p. 41):
          - Level 1 ('1', '1A', '1B', '1C') -> Symmetric Sense '0-2' (aDBS
            Compatible)
          - Level 2 ('2', '2A', '2B', '2C') -> Symmetric Sense '1-3' (aDBS
            Compatible)
          - Outer Rings ('0', '3')          -> 'None (cDBS Only)' (No symmetric
            flanking pair)
        Also computes the #1 BrainSense/aDBS-feasible interior contact and its
        score retention (%).
        """

        def _sense_for_contact(c_name: str) -> tuple:
            c_str = str(c_name or "").strip().upper()
            if c_str.startswith("1"):
                return "0-2", "Sense 0–2 (aDBS Ready)", True
            if c_str.startswith("2"):
                return "1-3", "Sense 1–3 (aDBS Ready)", True
            if c_str in ("0", "3"):
                return "None (cDBS Only)", "cDBS Only (Outer Ring)", False
            return "Unknown", "Unknown", False

        c_clean = str(contact or "").strip().upper()
        c_pair, c_disp, c_compat = _sense_for_contact(c_clean)
        r_list = [
            str(x).strip().upper()
            for x in (ranked_contacts or ([c_clean] if c_clean else []))
            if str(x).strip()
        ]
        sc_map = {
            str(k).strip().upper(): float(v)
            for k, v in (primary_scores or {}).items()
            if v is not None and math.isfinite(float(v))
        }

        if not c_clean or not r_list:
            return {
                "contact": c_clean,
                "sense_pair": c_pair,
                "sense_display": c_disp,
                "is_adbs_compatible": c_compat,
                "top1_all_contact": None,
                "top1_adbs_contact": None,
                "top2_adbs_contact": None,
                "top1_adbs_sense_pair": None,
                "top1_adbs_sense_display": None,
                "adbs_retention_pct": None,
                "is_top1_adbs_compatible": False,
                "dual_mode_summary": (
                    "No unique contact selected — inspect individual method "
                    "estimates or select a candidate contact manually."
                ),
            }

        top1_all = r_list[0]
        adbs_candidates = [c for c in r_list if _sense_for_contact(c)[2]]
        top1_adbs = adbs_candidates[0] if adbs_candidates else top1_all
        top2_adbs = adbs_candidates[1] if len(adbs_candidates) > 1 else None
        adbs_pair, adbs_disp, _ = _sense_for_contact(top1_adbs)
        is_top1_adbs_ok = _sense_for_contact(top1_all)[2]

        s_all = float(sc_map.get(top1_all, 0.0))
        s_adbs = float(sc_map.get(top1_adbs, 0.0))
        retention_pct = float(100.0 * s_adbs / s_all) if s_all > 0.0 else None
        adbs_sense_str = adbs_pair.replace("-", "–")
        if is_top1_adbs_ok:
            summary_str = (
                f"Selected contact {top1_all} supports symmetric flanking "
                f"BrainSense sensing ({adbs_sense_str})."
            )
        else:
            ret_note = (
                f" ({retention_pct:.1f}% relative score)"
                if retention_pct is not None
                else ""
            )
            summary_str = (
                f"Outer contact {top1_all} lacks a symmetric flanking sense "
                f"pair (cDBS only); nearest flanked interior contact is "
                f"{top1_adbs} ({adbs_sense_str}){ret_note}."
            )

        return {
            "contact": c_clean,
            "sense_pair": c_pair,
            "sense_display": c_disp,
            "is_adbs_compatible": c_compat,
            "top1_all_contact": top1_all,
            "top1_adbs_contact": top1_adbs,
            "top2_adbs_contact": top2_adbs,
            "top1_adbs_sense_pair": adbs_pair,
            "top1_adbs_sense_display": adbs_disp,
            "adbs_retention_pct": retention_pct,
            "is_top1_adbs_compatible": is_top1_adbs_ok,
            "dual_mode_summary": summary_str,
        }

    @staticmethod
    def compute_fractional_current_split(
        primary_scores: dict,
        z_cog_level: float,
        theta_cog_deg: float,
        dir_selectivity: float,
        contacts: list,
        top1_contact: str = "",
    ) -> dict:
        r"""Compute exploratory 5%-quantized geometric current-split heuristics.

        Decomposes the 3D biomarker Center-of-Gravity (`z_cog_level`,
        `theta_cog_deg`) on directional `1-3-3-1` leads (SenSight™ `A = 0°`,
        `B = 120°`, `C = 240°`) into exploratory `5%` geometric interpolation
        steps (CommonSense software extension; not an original Strelow 2022,
        Busch 2023, or Behnke 2025 equation, and not a validated clinical
        stimulation-current prescription):
          1. **Azimuthal 120° Tripod Law of Sines:** $w_1 = \sin(120^\circ -
             \Delta\theta)$, $w_2 = \sin(\Delta\theta)$, reverting to ring mode
             (`33%/33%/34%`) when directional selectivity $R_\theta < 0.12$.
          2. **Axial Vertical Interpolation:** Linearly splits current (`%` of
             total `mA`) across adjacent levels `floor(z_CoG)` and `ceil(z_CoG)`
             with paired symmetric BrainSense channel guidance.

        Args:
            primary_scores: Mapping of contact labels to normalized monopolar
                biomarker scores (retained for API compatibility).
            z_cog_level: Continuous axial Center-of-Gravity level (`0.0..3.0`).
            theta_cog_deg: Azimuthal Center-of-Gravity angle in degrees
                (`[0, 360)`, `A = 0°`, `B = 120°`, `C = 240°`).
            dir_selectivity: Resultant vector length $R_\theta \in [0, 1]$
                quantifying azimuthal anisotropy.
            contacts: List of available monopolar contact tokens on the lead.
            top1_contact: Top-ranked monopolar contact token (e.g. `"1B"`).

        Returns:
            Dictionary with `target_level`, `azimuthal_mode`,
            `azimuthal_split_str`, `segment_splits` (`%` per contact),
            `flanking_segments`, `delta_theta_deg`, `dir_selectivity`, and
            5%-quantized axial level split fields (`axial_split_str`).
        """
        del primary_scores
        c_set = {str(c).strip().upper() for c in (contacts or [])}
        top1_str = str(top1_contact or "").strip().upper()
        if top1_str.startswith(("1", "2")):
            target_lvl = top1_str[0]
        else:
            target_lvl = "1" if float(z_cog_level or 1.5) < 1.5 else "2"

        has_lvl_segs = all(f"{target_lvl}{s}" in c_set for s in ("A", "B", "C"))
        r_theta = (
            float(dir_selectivity or 0.0)
            if np.isfinite(dir_selectivity or 0.0)
            else 0.0
        )

        if not has_lvl_segs or not np.isfinite(theta_cog_deg):
            az_mode = "Omnidirectional Ring"
            c_lbl = top1_str or target_lvl
            az_split_str = f"100% Contact {c_lbl} (Omnidirectional Ring)"
            seg_splits = {c_lbl: 100}
            flank_pair = (c_lbl, c_lbl)
            delta_theta = 0.0
        elif r_theta < 0.12:
            az_mode = (
                "Omnidirectional Ring Equivalent (Low Selectivity R_θ < 0.12)"
            )
            az_split_str = (
                f"33% {target_lvl}A + 33% {target_lvl}B + 33% {target_lvl}C "
                f"(Ring Mode — R_θ = {r_theta:.2f})"
            )
            seg_splits = {
                f"{target_lvl}A": 33,
                f"{target_lvl}B": 33,
                f"{target_lvl}C": 34,
            }
            flank_pair = (f"{target_lvl}A", f"{target_lvl}B")
            delta_theta = 0.0
        else:
            theta_norm = float(theta_cog_deg) % 360.0
            if 0.0 <= theta_norm < 120.0:
                seg1, seg2 = f"{target_lvl}A", f"{target_lvl}B"
                delta_theta = theta_norm
            elif 120.0 <= theta_norm < 240.0:
                seg1, seg2 = f"{target_lvl}B", f"{target_lvl}C"
                delta_theta = theta_norm - 120.0
            else:
                seg1, seg2 = f"{target_lvl}C", f"{target_lvl}A"
                delta_theta = theta_norm - 240.0

            flank_pair = (seg1, seg2)
            w1 = float(np.sin(np.deg2rad(120.0 - delta_theta)))
            w2 = float(np.sin(np.deg2rad(delta_theta)))
            w_sum = w1 + w2
            p1 = (w1 / w_sum) if w_sum > 1e-9 else 1.0
            pct1_5 = int(np.clip(round(p1 * 20.0) * 5, 0, 100))
            pct2_5 = 100 - pct1_5

            if delta_theta <= 12.0 or pct1_5 >= 95:
                az_mode = "Single-Segment Dominant (Δθ ≤ 12°)"
                if pct2_5 > 0:
                    az_split_str = (
                        f"100% {seg1} (or fine-steer {pct1_5}% {seg1} + "
                        f"{pct2_5}% {seg2} at θ={theta_norm:.0f}°)"
                    )
                else:
                    az_split_str = (
                        f"100% {seg1} (θ={theta_norm:.0f}°, R_θ={r_theta:.2f})"
                    )
                seg_splits = (
                    {seg1: 100} if pct2_5 == 0 else {seg1: pct1_5, seg2: pct2_5}
                )
            elif delta_theta >= 108.0 or pct2_5 >= 95:
                az_mode = "Single-Segment Dominant (Δθ ≥ 108°)"
                if pct1_5 > 0:
                    az_split_str = (
                        f"100% {seg2} (or fine-steer {pct2_5}% {seg2} + "
                        f"{pct1_5}% {seg1} at θ={theta_norm:.0f}°)"
                    )
                else:
                    az_split_str = (
                        f"100% {seg2} (θ={theta_norm:.0f}°, R_θ={r_theta:.2f})"
                    )
                seg_splits = (
                    {seg2: 100} if pct1_5 == 0 else {seg2: pct2_5, seg1: pct1_5}
                )
            else:
                az_mode = "2-Segment Fractional Steering"
                if pct1_5 >= pct2_5:
                    az_split_str = (
                        f"{pct1_5}% {seg1} + {pct2_5}% {seg2} "
                        f"(θ={theta_norm:.0f}°, R_θ={r_theta:.2f})"
                    )
                else:
                    az_split_str = (
                        f"{pct2_5}% {seg2} + {pct1_5}% {seg1} "
                        f"(θ={theta_norm:.0f}°, R_θ={r_theta:.2f})"
                    )
                seg_splits = {seg1: pct1_5, seg2: pct2_5}

        # Axial level interpolation (quantized to 5% programmer steps)
        z_lvl = float(z_cog_level if np.isfinite(z_cog_level) else 1.5)
        lvl_low = int(np.clip(np.floor(z_lvl), 0, 2))
        lvl_high = lvl_low + 1
        delta_z = float(np.clip(z_lvl - lvl_low, 0.0, 1.0))
        pct_high_5 = int(np.clip(round(delta_z * 20.0) * 5, 0, 100))
        pct_low_5 = 100 - pct_high_5

        if lvl_low == 1 and lvl_high == 2 and 15 <= pct_low_5 <= 85:
            axial_sense_note = "Sense 0–3 if Dual-Level 1+2"
        elif pct_low_5 >= 50:
            axial_sense_note = (
                "Sense 0–2"
                if lvl_low == 1
                else ("Sense 1–3" if lvl_low == 2 else "cDBS Only at Ring 0")
            )
        else:
            axial_sense_note = (
                "Sense 0–2"
                if lvl_high == 1
                else ("Sense 1–3" if lvl_high == 2 else "cDBS Only at Ring 3")
            )

        axial_split_str = (
            f"{pct_low_5}% Level {lvl_low} + {pct_high_5}% Level {lvl_high} "
            f"({axial_sense_note})"
        )

        return {
            "target_level": target_lvl,
            "azimuthal_mode": az_mode,
            "azimuthal_split_str": az_split_str,
            "segment_splits": seg_splits,
            "flanking_segments": flank_pair,
            "delta_theta_deg": float(delta_theta),
            "dir_selectivity": r_theta,
            "axial_level_low": lvl_low,
            "axial_level_high": lvl_high,
            "axial_pct_low": pct_low_5,
            "axial_pct_high": pct_high_5,
            "axial_sense_note": axial_sense_note,
            "axial_split_str": axial_split_str,
        }

    @staticmethod
    def recommend_brainsense_foi_and_check_aliases(
        freqs,
        psd,
        peaks_list: list = None,
        nominal_stim_rate_hz: float = None,
        fs: float = 250.0,
        snr_floor_db: float = 1.2,
        freq_band: tuple[float, float] = (13.0, 30.0),
    ) -> dict:
        """Recommend a 5 Hz BrainSense FOI window and check stimulation aliases.

        Implements phenotype-aware 5 Hz frequency-of-interest (FOI) selection
        and hardware passband alias verification on 250 Hz LFP spectra:
          - For Beta target bands (`13-30` / `13-35 Hz`), applies the Medtronic
            BrainSense Compendium Dual-Beta Rule (p. 73): when both Low-Beta
            (`13-20 Hz`) and High-Beta (`20-35 Hz`) periodic peaks exceed
            `snr_floor_db` above the 1/f floor, prioritizes Low-Beta and snaps
            the 5 Hz window to the `0.98 Hz` (`250 / 256 Hz`) FFT bin grid.
          - For non-Beta target bands (e.g., Theta-Alpha `4-12 Hz` or Gamma
            `60-90 Hz`), selects the highest-SNR periodic peak in `freq_band`
            and snaps `[foi_low, foi_high]` to the `0.98 Hz` FFT bin grid.
          - Scans `60 Hz` to Nyquist for narrowband (>= 12 dB prominence)
            stimulation alias lines and flags intrusion below the `96.68 Hz`
            Percept hardware anti-aliasing passband limit.

        Args:
            freqs (Sequence[float] | np.ndarray): 1D frequency grid in Hz.
            psd (Sequence[float] | np.ndarray): 1D linear power spectral density
                array in µV²/Hz.
            peaks_list: Optional list of periodic peak dicts (`cf` in Hz, `pw`
                in `log10` or dB, `bw` in Hz) from spectral parameterization.
            nominal_stim_rate_hz: Optional programmed stimulation rate in Hz
                used to contextualize folded alias frequencies.
            fs: Time-domain sampling rate in Hz (nominally 250.0 Hz).
            snr_floor_db: Minimum periodic peak prominence in dB above the 1/f
                background required for confident FOI selection.
            freq_band: Target `(low_hz, high_hz)` search band in Hz.

        Returns:
            Dictionary containing snapped `foi_center_hz`, `foi_low_hz`, and
            `foi_high_hz` (Hz), `phenotype`, clinical `rationale`, selected
            peak SNR (dB), and stimulation alias diagnostics (`alias_detected`,
            `empirical_alias_hz`, `alias_prominence_db`,
            `alias_in_rolloff_zone`, `inferred_actual_stim_hz`).
        """
        f_arr = np.asarray(freqs if freqs is not None else [], dtype=float)
        p_arr = np.asarray(psd if psd is not None else [], dtype=float)
        bin_step = float(fs) / 256.0  # 0.9765625 Hz on Percept 256-pt FFT
        passband_limit_hz = 99.0 * bin_step  # 96.68 Hz

        try:
            target_lo = float(freq_band[0])
            target_hi = float(freq_band[1])
            if target_hi <= target_lo or target_lo < 0.5:
                target_lo, target_hi = 13.0, 30.0
        except (TypeError, ValueError, IndexError):
            target_lo, target_hi = 13.0, 30.0

        is_beta_band = bool(target_lo >= 10.0 and target_hi <= 38.0)

        cand_peaks = []
        if is_beta_band:
            # 1A. Extract Low-Beta (13-20 Hz) and High-Beta (20-35 Hz) peaks
            if isinstance(peaks_list, list) and len(peaks_list) > 0:
                for pk in peaks_list:
                    if not isinstance(pk, dict):
                        continue
                    cf = float(pk.get("cf", 0.0) or 0.0)
                    raw_pw = float(pk.get("pw", 0.0) or 0.0)
                    pw_db = raw_pw * 10.0 if raw_pw <= 5.0 else raw_pw
                    bw = float(pk.get("bw", 3.0) or 3.0)
                    if 13.0 <= cf <= 35.0:
                        cand_peaks.append({"cf": cf, "pw_db": pw_db, "bw": bw})

            if not cand_peaks and len(f_arr) >= 16 and len(f_arr) == len(p_arr):
                mask_fit = (f_arr >= 6.0) & (f_arr <= 55.0) & (p_arr > 0)
                if np.sum(mask_fit) >= 8:
                    log_f = np.log10(f_arr[mask_fit])
                    log_p = 10.0 * np.log10(np.maximum(p_arr[mask_fit], 1e-20))
                    anchor_mask = (
                        (f_arr[mask_fit] >= 6.0) & (f_arr[mask_fit] <= 11.0)
                    ) | ((f_arr[mask_fit] >= 36.0) & (f_arr[mask_fit] <= 52.0))
                    if np.sum(anchor_mask) >= 4:
                        slope, intercept = np.polyfit(
                            log_f[anchor_mask], log_p[anchor_mask], 1
                        )
                    else:
                        slope, intercept = np.polyfit(log_f, log_p, 1)
                    f_beta_mask = (
                        (f_arr >= 13.0) & (f_arr <= 35.0) & (p_arr > 0)
                    )
                    if np.any(f_beta_mask):
                        f_b = f_arr[f_beta_mask]
                        p_b_db = 10.0 * np.log10(
                            np.maximum(p_arr[f_beta_mask], 1e-20)
                        )
                        ap_b_db = intercept + slope * np.log10(f_b)
                        res_db = p_b_db - ap_b_db
                        for band_lo, band_hi in ((13.0, 20.0), (20.0, 35.0)):
                            sub_m = (f_b >= band_lo) & (f_b <= band_hi)
                            if np.any(sub_m):
                                sub_f = f_b[sub_m]
                                sub_r = res_db[sub_m]
                                idx_max = int(np.argmax(sub_r))
                                if float(sub_r[idx_max]) > 0.3:
                                    cand_peaks.append(
                                        {
                                            "cf": float(sub_f[idx_max]),
                                            "pw_db": float(sub_r[idx_max]),
                                            "bw": 4.0,
                                        }
                                    )

            low_beta_cands = [
                pk
                for pk in cand_peaks
                if 13.0 <= pk["cf"] <= 20.0 and pk["pw_db"] >= snr_floor_db
            ]
            high_beta_cands = [
                pk
                for pk in cand_peaks
                if 20.0 < pk["cf"] <= 35.0 and pk["pw_db"] >= snr_floor_db
            ]

            low_beta_best = (
                max(low_beta_cands, key=lambda x: x["pw_db"])
                if low_beta_cands
                else None
            )
            high_beta_best = (
                max(high_beta_cands, key=lambda x: x["pw_db"])
                if high_beta_cands
                else None
            )

            has_dual_beta = (low_beta_best is not None) and (
                high_beta_best is not None
            )
            if has_dual_beta:
                selected_pk = low_beta_best
                secondary_pk = high_beta_best
                phenotype = "Dual-Beta"
                rationale = (
                    "Compendium Dual-Beta Rule (p. 73): Both Low-Beta "
                    f"({low_beta_best['cf']:.1f} Hz, "
                    f"+{low_beta_best['pw_db']:.1f} dB) and High-Beta "
                    f"({high_beta_best['cf']:.1f} Hz, "
                    f"+{high_beta_best['pw_db']:.1f} dB) peaks exceed the 1/f "
                    f"floor. Prioritizing Low-Beta ({low_beta_best['cf']:.1f} "
                    "Hz) for 5 Hz BrainSense / aDBS tracking."
                )
            elif low_beta_best is not None:
                selected_pk = low_beta_best
                secondary_pk = None
                phenotype = "Low-Beta Dominant (13–20 Hz)"
                rationale = (
                    f"Dominant Low-Beta peak at {low_beta_best['cf']:.1f} Hz "
                    f"(+{low_beta_best['pw_db']:.1f} dB above 1/f) selected "
                    "for 5 Hz BrainSense / aDBS tracking."
                )
            elif high_beta_best is not None:
                selected_pk = high_beta_best
                secondary_pk = None
                phenotype = "High-Beta Dominant (20–35 Hz — No Low-Beta Peak)"
                rationale = (
                    "No Low-Beta (13–20 Hz) peak detected; dominant High-Beta "
                    f"peak at {high_beta_best['cf']:.1f} Hz "
                    f"(+{high_beta_best['pw_db']:.1f} dB above 1/f) selected "
                    "as 5 Hz BrainSense / aDBS FOI."
                )
            else:
                any_best = (
                    max(cand_peaks, key=lambda x: x["pw_db"])
                    if cand_peaks
                    else None
                )
                selected_pk = any_best
                secondary_pk = None
                phenotype = "No Prominent Beta Peak (<1.2 dB SNR)"
                rationale = (
                    "No periodic beta peak exceeded +1.2 dB above the 1/f "
                    "floor; verify ON-stimulation beta suppression before "
                    "enabling aDBS."
                )

            if selected_pk is not None:
                raw_cf = float(selected_pk["cf"])
                snapped_cf = float(round(raw_cf / bin_step) * bin_step)
                foi_low = float(max(7.81, snapped_cf - 2.5))
                foi_high = float(min(passband_limit_hz, snapped_cf + 2.5))
                foi_str = (
                    f"{snapped_cf:.2f} Hz ± 2.5 Hz "
                    f"({foi_low:.1f}–{foi_high:.1f} Hz)"
                )
                selected_pw_db = float(selected_pk["pw_db"])
            else:
                raw_cf = float("nan")
                snapped_cf = float("nan")
                foi_low = float("nan")
                foi_high = float("nan")
                foi_str = "No Prominent Beta FOI"
                selected_pw_db = 0.0
        else:
            # 1B. Non-Beta target band (e.g. Theta-Alpha 4-12 Hz, Gamma 60-90
            # Hz)
            low_beta_best = None
            high_beta_best = None
            has_dual_beta = False
            eff_hi = min(passband_limit_hz, target_hi)
            if isinstance(peaks_list, list) and len(peaks_list) > 0:
                for pk in peaks_list:
                    if not isinstance(pk, dict):
                        continue
                    cf = float(pk.get("cf", 0.0) or 0.0)
                    raw_pw = float(pk.get("pw", 0.0) or 0.0)
                    pw_db = raw_pw * 10.0 if raw_pw <= 5.0 else raw_pw
                    bw = float(pk.get("bw", 3.0) or 3.0)
                    if (target_lo - 0.5) <= cf <= (eff_hi + 0.5):
                        cand_peaks.append({"cf": cf, "pw_db": pw_db, "bw": bw})

            if not cand_peaks and len(f_arr) >= 8 and len(f_arr) == len(p_arr):
                fit_lo = max(1.0, min(2.0, 0.5 * target_lo))
                fit_hi = min(passband_limit_hz, max(55.0, eff_hi + 15.0))
                mask_fit = (f_arr >= fit_lo) & (f_arr <= fit_hi) & (p_arr > 0)
                if np.sum(mask_fit) >= 6:
                    log_f = np.log10(f_arr[mask_fit])
                    log_p = 10.0 * np.log10(np.maximum(p_arr[mask_fit], 1e-20))
                    anchor_mask = (f_arr[mask_fit] < target_lo) | (
                        f_arr[mask_fit] > eff_hi
                    )
                    if np.sum(anchor_mask) >= 4:
                        slope, intercept = np.polyfit(
                            log_f[anchor_mask], log_p[anchor_mask], 1
                        )
                    else:
                        slope, intercept = np.polyfit(log_f, log_p, 1)
                    f_band_m = (
                        (f_arr >= max(1.0, target_lo))
                        & (f_arr <= max(target_lo + 1.0, eff_hi))
                        & (p_arr > 0)
                    )
                    if np.any(f_band_m):
                        f_b = f_arr[f_band_m]
                        p_b_db = 10.0 * np.log10(
                            np.maximum(p_arr[f_band_m], 1e-20)
                        )
                        res_db = p_b_db - (intercept + slope * np.log10(f_b))
                        idx_max = int(np.argmax(res_db))
                        if float(res_db[idx_max]) > 0.3:
                            cand_peaks.append(
                                {
                                    "cf": float(f_b[idx_max]),
                                    "pw_db": float(res_db[idx_max]),
                                    "bw": 3.0,
                                }
                            )

            above_cands = sorted(
                [pk for pk in cand_peaks if pk["pw_db"] >= snr_floor_db],
                key=lambda x: x["pw_db"],
                reverse=True,
            )
            if above_cands:
                selected_pk = above_cands[0]
                secondary_pk = above_cands[1] if len(above_cands) > 1 else None
                band_lbl = classify_oscillation_band(selected_pk["cf"])
                phenotype = (
                    f"{band_lbl} Dominant ({target_lo:.0f}–{target_hi:.0f} Hz)"
                )
                rationale = (
                    f"Dominant {band_lbl} peak at {selected_pk['cf']:.1f} Hz "
                    f"(+{selected_pk['pw_db']:.1f} dB above 1/f) within "
                    f"target band ({target_lo:.1f}–{target_hi:.1f} Hz) "
                    "selected for 5 Hz BrainSense / aDBS tracking."
                )
            else:
                selected_pk = (
                    max(cand_peaks, key=lambda x: x["pw_db"])
                    if cand_peaks
                    else None
                )
                secondary_pk = None
                mid_lbl = classify_oscillation_band(
                    0.5 * (target_lo + target_hi)
                )
                phenotype = (
                    f"No Prominent {mid_lbl} Peak (<{snr_floor_db:.1f} dB SNR)"
                )
                rationale = (
                    f"No periodic peak in {target_lo:.1f}–{target_hi:.1f} Hz "
                    f"exceeded +{snr_floor_db:.1f} dB above the 1/f floor; "
                    "verify spectral SNR before enabling aDBS."
                )

            if selected_pk is not None:
                raw_cf = float(selected_pk["cf"])
                snapped_cf = float(round(raw_cf / bin_step) * bin_step)
                snapped_cf = float(
                    max(bin_step, min(passband_limit_hz, snapped_cf))
                )
                foi_low = float(max(bin_step, snapped_cf - 2.5))
                foi_high = float(min(passband_limit_hz, snapped_cf + 2.5))
                foi_str = (
                    f"{snapped_cf:.2f} Hz ± 2.5 Hz "
                    f"({foi_low:.1f}–{foi_high:.1f} Hz)"
                )
                selected_pw_db = float(selected_pk["pw_db"])
            else:
                raw_cf = float("nan")
                snapped_cf = float("nan")
                foi_low = float("nan")
                foi_high = float("nan")
                foi_str = (
                    f"No Prominent FOI ({target_lo:.0f}–{target_hi:.0f} Hz)"
                )
                selected_pw_db = 0.0

        # 2. Empirical Stimulation Fundamental Alias Detector & 96.68 Hz Check
        alias_detected = False
        empirical_alias_hz = None
        inferred_actual_stim_hz = None
        inferred_timer_ms = None
        alias_prominence_db = 0.0
        alias_in_rolloff_zone = True
        alias_note = (
            "No narrowband stimulation alias peak detected in 60–125 Hz."
        )

        if len(f_arr) >= 32 and len(f_arr) == len(p_arr):
            p_db_all = 10.0 * np.log10(np.maximum(p_arr, 1e-20))
            hi_mask = (
                (f_arr >= 60.0)
                & (f_arr <= 0.5 * fs + 0.5)
                & (p_db_all >= -25.0)
            )
            if np.any(hi_mask):
                hi_indices = np.where(hi_mask)[0]
                diffs = np.diff(f_arr)
                min_df = float(np.min(diffs)) if diffs.size > 0 else 0.0
                best_prom = 0.0
                best_idx = None
                if min_df > 0.0 and len(f_arr) > 512:
                    half_win = int(np.ceil(4.55 / min_df)) + 2
                    s0 = max(0, int(hi_indices[0]) - half_win - 2)
                    s1 = min(len(p_db_all), int(hi_indices[-1]) + half_win + 3)
                    loc_min = minimum_filter1d(
                        p_db_all[s0:s1], size=2 * half_win + 1, mode="nearest"
                    )
                    upper_prom = p_db_all[hi_indices] - loc_min[hi_indices - s0]
                    cand_mask = upper_prom >= (12.0 - 1e-12)
                    cand_indices = hi_indices[cand_mask]
                    cand_ub = upper_prom[cand_mask]
                    order = np.lexsort((cand_indices, -cand_ub))
                    for pos in order:
                        if cand_ub[pos] < best_prom - 1e-12:
                            break
                        idx = int(cand_indices[pos])
                        f_val = float(f_arr[idx])
                        p_val = float(p_db_all[idx])
                        l0 = int(
                            np.searchsorted(f_arr, f_val - 4.55, side="left")
                        )
                        r1 = int(
                            np.searchsorted(f_arr, f_val + 4.55, side="right")
                        )
                        df_sub = np.abs(f_arr[l0:r1] - f_val)
                        nb_sub = (df_sub >= 0.8) & (df_sub <= 4.5)
                        if int(np.sum(nb_sub)) >= 3:
                            bg_med = float(np.median(p_db_all[l0:r1][nb_sub]))
                            prom = p_val - bg_med
                            if prom > best_prom or (
                                prom == best_prom
                                and best_idx is not None
                                and idx < best_idx
                            ):
                                best_prom = prom
                                best_idx = idx
                else:
                    for idx in hi_indices:
                        f_val = float(f_arr[idx])
                        p_val = float(p_db_all[idx])
                        nb_mask = (np.abs(f_arr - f_val) >= 0.8) & (
                            np.abs(f_arr - f_val) <= 4.5
                        )
                        if np.sum(nb_mask) >= 3:
                            bg_med = float(np.median(p_db_all[nb_mask]))
                            prom = p_val - bg_med
                            if prom > best_prom:
                                best_prom = prom
                                best_idx = int(idx)
                if best_idx is not None and best_prom >= 12.0:
                    alias_detected = True
                    empirical_alias_hz = float(f_arr[best_idx])
                    alias_prominence_db = float(best_prom)
                    alias_in_rolloff_zone = bool(
                        empirical_alias_hz >= passband_limit_hz
                    )
                    if abs(empirical_alias_hz - 0.5 * fs) <= 0.6:
                        inferred_actual_stim_hz = 0.5 * fs
                    else:
                        inferred_actual_stim_hz = float(fs - empirical_alias_hz)
                    inferred_timer_ms = float(1000.0 / inferred_actual_stim_hz)
                    zone_lbl = (
                        f"inside >{passband_limit_hz:.2f} Hz hardware "
                        "anti-aliasing roll-off zone"
                        if alias_in_rolloff_zone
                        else (
                            f"WARNING: intrudes into <{passband_limit_hz:.2f} "
                            "Hz LFP passband"
                        )
                    )
                    nom_str = (
                        f" (Nominal Rate = {nominal_stim_rate_hz:.0f} Hz)"
                        if nominal_stim_rate_hz
                        else ""
                    )
                    alias_note = (
                        "Empirical stimulation alias at "
                        f"{empirical_alias_hz:.2f} Hz "
                        f"(+{alias_prominence_db:.1f} dB line peak{nom_str}; "
                        f"inferred actual f_stim = "
                        f"{inferred_actual_stim_hz:.2f} Hz, "
                        f"T_actual = {inferred_timer_ms:.2f} ms) — {zone_lbl}."
                    )

        return {
            "available": bool(np.isfinite(snapped_cf)),
            "phenotype": phenotype,
            "has_dual_beta": has_dual_beta,
            "target_band_hz": (float(target_lo), float(target_hi)),
            "recommended_cf_hz": raw_cf,
            "recommended_foi_hz": snapped_cf,
            "snapped_cf_hz": snapped_cf,
            "foi_low_hz": foi_low,
            "foi_high_hz": foi_high,
            "foi_band_low_hz": foi_low,
            "foi_band_high_hz": foi_high,
            "foi_display": foi_str,
            "selected_prominence_db": selected_pw_db,
            "low_beta_peak": low_beta_best,
            "high_beta_peak": high_beta_best,
            "secondary_peak": secondary_pk,
            "rationale": rationale,
            "passband_limit_hz": passband_limit_hz,
            "alias_detected": alias_detected,
            "empirical_alias_hz": empirical_alias_hz,
            "inferred_actual_stim_hz": inferred_actual_stim_hz,
            "inferred_timer_ms": inferred_timer_ms,
            "alias_prominence_db": alias_prominence_db,
            "alias_in_rolloff_zone": alias_in_rolloff_zone,
            "alias_note": alias_note,
        }

    @staticmethod
    def _extract_active_clinical_contacts(
        raw_json: dict[str, Any] | None,
        lead_model_overrides: dict[str, Any] | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Extract lead hardware provenance, polarity, and impedances."""

        def _blank_hemi() -> dict[str, Any]:
            return {
                "model": "Unresolved Lead Model",
                "lead_code": "",
                "lead_type": "unknown",
                "geometry_source": "unresolved",
                "is_directional": None,
                "d_mm": 2.0,
                "contact_length_mm": 1.5,
                "edge_spacing_mm": 0.5,
                "active_span_mm": 7.5,
                "is_wide_span_lead": False,
                "target": "",
                "diagnosis": "",
                "tip_offset": 0,
                "ins_port_label": "Port 0–3",
                "active_contacts": {},
                "anode_contacts": {},
                "case_positive": False,
                "return_str": "Not Configured",
                "circuit_summary": "",
                "group_id": "",
                "monopolar_impedance": {},
            }

        info: dict[str, dict[str, Any]] = {
            "Left": _blank_hemi(),
            "Right": _blank_hemi(),
        }

        def _apply_user_overrides() -> None:
            if not isinstance(lead_model_overrides, dict):
                return
            for h_key in ("Left", "Right"):
                ovr_raw = lead_model_overrides.get(h_key)
                if not ovr_raw:
                    continue
                ovr_spec = resolve_lead_spec(str(ovr_raw))
                if ovr_spec is not None:
                    info[h_key]["model"] = ovr_spec.mcr_label
                    info[h_key]["lead_code"] = ovr_spec.code
                    info[h_key]["lead_type"] = (
                        "directional_1_3_3_1"
                        if ovr_spec.is_directional
                        else "ring_4"
                    )
                    info[h_key]["geometry_source"] = "user_override"
                    info[h_key]["is_directional"] = ovr_spec.is_directional
                    info[h_key]["d_mm"] = ovr_spec.center_pitch_mm
                    info[h_key]["contact_length_mm"] = (
                        ovr_spec.contact_length_mm
                    )
                    info[h_key]["edge_spacing_mm"] = ovr_spec.edge_spacing_mm
                    info[h_key]["active_span_mm"] = ovr_spec.active_span_mm
                    info[h_key]["is_wide_span_lead"] = bool(
                        ovr_spec.active_span_mm >= 20.0
                    )
                    info[h_key]["short_ohm_threshold"] = int(
                        ovr_spec.short_ohm_threshold
                    )

        if not isinstance(raw_json, dict):
            _apply_user_overrides()
            return info

        pat_info = raw_json.get("PatientInformation")
        diag_clean = ""
        if isinstance(pat_info, dict):
            for stg in ("Final", "Initial"):
                p_sub = pat_info.get(stg)
                raw_d_val = (
                    p_sub.get("Diagnosis") if isinstance(p_sub, dict) else None
                )
                if isinstance(raw_d_val, str) and raw_d_val.strip():
                    diag_clean = raw_d_val.strip().rsplit(".", maxsplit=1)[-1]
                    if diag_clean:
                        break
        for h_k in ("Left", "Right"):
            info[h_k]["diagnosis"] = diag_clean

        for item in extract_lead_configuration_items(raw_json):
            hemi_u = str(item.get("Hemisphere") or "").upper()
            hemi = (
                "Left"
                if "LEFT" in hemi_u
                else "Right"
                if "RIGHT" in hemi_u
                else ""
            )
            if not hemi:
                continue
            raw_m_val = item.get("Model")
            model_raw = (
                raw_m_val.strip().rsplit(".", maxsplit=1)[-1]
                if isinstance(raw_m_val, str)
                else ""
            )
            raw_loc_val = item.get("LeadLocation")
            if not (isinstance(raw_loc_val, str) and raw_loc_val.strip()):
                raw_loc_val = item.get("Target")
            loc_raw = (
                raw_loc_val.strip().rsplit(".", maxsplit=1)[-1]
                if isinstance(raw_loc_val, str)
                else ""
            )
            if loc_raw:
                info[hemi]["target"] = (
                    format_dbs_target(loc_raw) or loc_raw.upper()
                )
            lead_spec = resolve_lead_spec(model_raw)
            if lead_spec is not None:
                info[hemi]["model"] = lead_spec.mcr_label
                info[hemi]["lead_code"] = lead_spec.code
                info[hemi]["lead_type"] = (
                    "directional_1_3_3_1"
                    if lead_spec.is_directional
                    else "ring_4"
                )
                info[hemi]["geometry_source"] = "json_metadata"
                info[hemi]["is_directional"] = lead_spec.is_directional
                info[hemi]["d_mm"] = lead_spec.center_pitch_mm
                info[hemi]["contact_length_mm"] = lead_spec.contact_length_mm
                info[hemi]["edge_spacing_mm"] = lead_spec.edge_spacing_mm
                info[hemi]["active_span_mm"] = lead_spec.active_span_mm
                info[hemi]["is_wide_span_lead"] = bool(
                    lead_spec.active_span_mm >= 20.0
                )
                info[hemi]["short_ohm_threshold"] = int(
                    lead_spec.short_ohm_threshold
                )
            else:
                info[hemi]["model"] = model_raw or "Unresolved Lead Model"
                info[hemi]["lead_code"] = ""
                info[hemi]["lead_type"] = "unknown"
                info[hemi]["geometry_source"] = "unresolved"
                info[hemi]["is_directional"] = None
            tip_raw = clean_enum_token(item.get("TipOffset"))
            port_raw = clean_enum_token(item.get("ElectrodeNumber"))
            if "EIGHT" in tip_raw or (
                ("EIGHT" in port_raw or port_raw.startswith("8"))
                and "ZERO" not in tip_raw
            ):
                info[hemi]["tip_offset"] = 8
                info[hemi]["ins_port_label"] = "Tablet Port 8–11 (TipOffset=8)"
            elif (
                "ZERO" in tip_raw
                or "ZERO" in port_raw
                or port_raw.startswith("0")
            ):
                info[hemi]["tip_offset"] = 0
                info[hemi]["ins_port_label"] = "Tablet Port 0–3 (TipOffset=0)"

        _apply_user_overrides()

        word_to_num = {
            "ZERO": 0,
            "ONE": 1,
            "TWO": 2,
            "THREE": 3,
            "FOUR": 0,
            "FIVE": 1,
            "SIX": 2,
            "SEVEN": 3,
            "EIGHT": 8,
            "NINE": 9,
            "TEN": 10,
            "ELEVEN": 11,
        }

        def _norm_elec_name(e_str: str) -> str:
            s = str(e_str or "").rsplit(".", maxsplit=1)[-1].upper().strip()
            if "CASE" in s:
                return "CASE"
            m_seg = re.search(r"([0-9]{1,2})([ABC])$", s)
            if m_seg:
                num = int(m_seg.group(1))
                if num >= 8:
                    num -= 8
                return f"{num}{m_seg.group(2)}"
            m_ring = re.search(r"([0-9]{1,2})$", s)
            if m_ring:
                num = int(m_ring.group(1))
                if num >= 8:
                    num -= 8
                return str(num)
            m_word_seg = re.match(r"^([A-Z]+)_([ABC])$", s)
            if m_word_seg and m_word_seg.group(1) in word_to_num:
                num = word_to_num[m_word_seg.group(1)]
                if num >= 8:
                    num -= 8
                return f"{num}{m_word_seg.group(2)}"
            if s in word_to_num:
                num = word_to_num[s]
                if num >= 8:
                    num -= 8
                return str(num)
            return ""

        def _parse_elec_states(es_list: Any, default_amp=None) -> tuple:
            cathodes = {}
            anodes = {}
            case_pos = False
            for es in safe_dict_list(es_list):
                st_res = str(
                    es.get("ElectrodeStateResult")
                    or es.get("ElectrodeType")
                    or ""
                )
                cname = _norm_elec_name(es.get("Electrode", ""))
                if not cname:
                    continue
                amp = es.get("ElectrodeAmplitudeInMilliAmps", default_amp)
                amp_val = finite_float_val(amp)
                if "Negative" in st_res or "Cathode" in st_res:
                    if cname != "CASE":
                        cathodes[cname] = amp_val
                elif "Positive" in st_res or "Anode" in st_res:
                    if cname == "CASE":
                        case_pos = True
                    else:
                        anodes[cname] = amp_val
            return cathodes, anodes, case_pos

        def _build_return_and_circuit(
            cathodes: dict, anodes: dict, case_pos: bool
        ) -> tuple:
            if case_pos and anodes:
                ret_s = "Case (+) + " + "·".join(a for a in anodes) + " (+)"
            elif case_pos:
                ret_s = "Case (+) Monopolar"
            elif anodes:
                ret_s = "·".join(a for a in anodes) + " (+) Bipolar"
            else:
                ret_s = "Case (+) Monopolar"
            c_keys = list(cathodes.keys())
            c_vals = [v for v in cathodes.values() if v is not None]
            if (
                set(c_keys) in ({"1A", "1B", "1C"}, {"2A", "2B", "2C"})
                and len(c_keys) == 3
            ):
                lvl_d = c_keys[0][0]
                if len(c_vals) == 3:
                    tot_ma = sum(float(v) for v in c_vals)
                    if max(c_vals) - min(c_vals) < 0.05:
                        c_part = (
                            f"Lvl {lvl_d} Ring "
                            f"({lvl_d}A·{lvl_d}B·{lvl_d}C⁻: "
                            f"{tot_ma:.1f}mA total, {c_vals[0]:.1f}mA ea)"
                        )
                    else:
                        seg_s = "·".join(
                            f"{k}({cathodes[k]:.1f})" for k in sorted(c_keys)
                        )
                        c_part = (
                            f"Lvl {lvl_d} Split "
                            f"({seg_s}⁻: {tot_ma:.1f}mA total)"
                        )
                else:
                    c_part = f"Lvl {lvl_d} Ring ({lvl_d}A·{lvl_d}B·{lvl_d}C⁻)"
            else:
                c_part = "·".join(
                    f"{k}⁻ ({v:.1f}mA)" if v is not None else f"{k}⁻"
                    for k, v in cathodes.items()
                )
            r_short = (
                "Case⁺"
                if (case_pos and not anodes)
                else ("·".join(f"{a}⁺" for a in anodes) if anodes else "Case⁺")
            )
            circ_s = f"{c_part} → {r_short}"
            return ret_s, circ_s

        # 2. Active Cathodal & Anodal Contacts (+ Case Return) from Groups
        groups_obj = raw_json.get("Groups", {})
        if isinstance(groups_obj, dict):
            for stage_key in ("Final", "Initial"):
                grp_list = groups_obj.get(stage_key) or []
                if not isinstance(grp_list, list):
                    continue
                sorted_grps = sorted(
                    [g for g in grp_list if isinstance(g, dict)],
                    key=lambda g: (
                        0
                        if (
                            g.get("ActiveGroup") is True
                            or g.get("Active") is True
                        )
                        else 1
                    ),
                )
                for g in sorted_grps:
                    gid = (
                        clean_enum_token(g.get("GroupId"))
                        .replace("_", " ")
                        .title()
                    )
                    ps = g.get("ProgramSettings") or {}
                    if not isinstance(ps, dict):
                        continue
                    # Extract from SensingChannel list
                    for sc in safe_dict_list(ps.get("SensingChannel")):
                        h_sc_u = str(sc.get("HemisphereLocation", "")).upper()
                        h_sc = (
                            "Left"
                            if "LEFT" in h_sc_u
                            else "Right"
                            if "RIGHT" in h_sc_u
                            else ""
                        )
                        if not h_sc or info[h_sc]["active_contacts"]:
                            continue
                        c_map, a_map, c_pos = _parse_elec_states(
                            sc.get("ElectrodeState") or []
                        )
                        if c_map:
                            ret_s, circ_s = _build_return_and_circuit(
                                c_map, a_map, c_pos
                            )
                            info[h_sc]["active_contacts"] = c_map
                            info[h_sc]["anode_contacts"] = a_map
                            info[h_sc]["case_positive"] = c_pos
                            info[h_sc]["return_str"] = ret_s
                            info[h_sc]["circuit_summary"] = circ_s
                            info[h_sc]["group_id"] = gid
                    # Also check LeftHemisphere / RightHemisphere Programs
                    for h_sc, h_key in (
                        ("Left", "LeftHemisphere"),
                        ("Right", "RightHemisphere"),
                    ):
                        if info[h_sc]["active_contacts"]:
                            continue
                        h_node = ps.get(h_key) or {}
                        if isinstance(h_node, dict):
                            for prog in safe_dict_list(h_node.get("Programs")):
                                prog_amp = prog.get("AmplitudeInMilliAmps")
                                c_map, a_map, c_pos = _parse_elec_states(
                                    prog.get("ElectrodeState")
                                    or prog.get("Electrodes")
                                    or [],
                                    default_amp=prog_amp,
                                )
                                if c_map:
                                    ret_s, circ_s = _build_return_and_circuit(
                                        c_map, a_map, c_pos
                                    )
                                    info[h_sc]["active_contacts"] = c_map
                                    info[h_sc]["anode_contacts"] = a_map
                                    info[h_sc]["case_positive"] = c_pos
                                    info[h_sc]["return_str"] = ret_s
                                    info[h_sc]["circuit_summary"] = circ_s
                                    info[h_sc]["group_id"] = gid
                                    break

        # 3. Extract Latest Per-Contact Monopolar Impedance (Case vs. Contact Ω)
        #    from Impedance
        imp_list = raw_json.get("Impedance")
        if isinstance(imp_list, list) and imp_list:
            for imp_entry in reversed(imp_list):
                if not isinstance(imp_entry, dict):
                    continue
                for h_item in safe_dict_list(imp_entry.get("Hemisphere")):
                    h_name_u = str(h_item.get("Hemisphere", "")).upper()
                    h_name = (
                        "Left"
                        if "LEFT" in h_name_u
                        else ("Right" if "RIGHT" in h_name_u else "")
                    )
                    if not h_name or info[h_name]["monopolar_impedance"]:
                        continue
                    sess_imp = h_item.get("SessionImpedance") or {}
                    mono_list = (
                        sess_imp.get("Monopolar")
                        if isinstance(sess_imp, dict)
                        else []
                    )
                    h_short_thr = int(
                        info[h_name].get("short_ohm_threshold") or 250
                    )
                    z_map = {}
                    for m_row in safe_dict_list(mono_list):
                        e1 = _norm_elec_name(m_row.get("Electrode1", ""))
                        e2 = _norm_elec_name(m_row.get("Electrode2", ""))
                        c_target = (
                            e2
                            if e1 == "CASE"
                            else (e1 if e2 == "CASE" else (e2 or e1))
                        )
                        if not c_target or c_target == "CASE":
                            continue
                        r_val = m_row.get("ResultValue")
                        ohm_num = finite_float_val(r_val)
                        if ohm_num is not None:
                            if ohm_num > 10000:
                                st_tag = "Open (>10kΩ)"
                                is_flag = True
                            elif ohm_num > 4000:
                                st_tag = "High (>4kΩ)"
                                is_flag = True
                            elif ohm_num < h_short_thr:
                                st_tag = f"Short (<{h_short_thr}Ω)"
                                is_flag = True
                            elif ohm_num > 2000:
                                st_tag = "Elevated"
                                is_flag = False
                            else:
                                st_tag = "Optimal"
                                is_flag = False
                            disp_z = f"{ohm_num:,.0f} Ω ({st_tag})"
                            z_map[c_target] = {
                                "ohm": ohm_num,
                                "status": st_tag,
                                "is_flagged": is_flag,
                                "display": disp_z,
                            }
                        elif r_val is not None and str(r_val).strip():
                            raw_s = str(r_val).strip()
                            is_flag = raw_s.upper() not in (
                                "OK",
                                "GOOD",
                                "NORMAL",
                            )
                            disp_s = (
                                f"{raw_s} Ω (Check Contact)"
                                if is_flag
                                else f"{raw_s} Ω"
                            )
                            z_map[c_target] = {
                                "ohm": None,
                                "status": raw_s,
                                "is_flagged": is_flag,
                                "display": disp_s,
                            }
                    if z_map:
                        info[h_name]["monopolar_impedance"] = z_map

        _apply_user_overrides()
        return info

    @staticmethod
    def _unavail_method_result(
        method_id: str,
        protocol_id: str,
        status: str,
        reason_codes: Sequence[str],
        missing_pairs: Sequence[str] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build a canonical unavailable MCR method payload with null scores."""
        dedup_reasons = list(dict.fromkeys(r for r in reason_codes if r))
        out: dict[str, Any] = {
            "method_id": method_id,
            "protocol_id": protocol_id,
            "status": status,
            "reason_codes": dedup_reasons,
            "missing_pairs": list(missing_pairs or []),
            "raw_scores": None,
            "relative_scores": None,
            "ranks": None,
            "top_contacts": [],
            "unique_top_contact": None,
            "sorted_contacts": [],
            "weights": None,
            "linear_contributions": None,
        }
        if extra:
            out.update(extra)
        return out

    @staticmethod
    def compute_tie_aware_ranking(
        raw_scores: dict[str, float] | None,
        contact_order: Sequence[str],
        rel_tol: float = MCR_TIE_REL_TOL,
    ) -> dict[str, Any]:
        """Compute scale-relative tie-aware competition ranks and display %."""
        order_list = list(contact_order)
        if not raw_scores or not order_list:
            return {
                "raw_scores": None,
                "relative_scores": None,
                "ranks": None,
                "top_contacts": [],
                "unique_top_contact": None,
                "sorted_contacts": [],
            }
        vals: dict[str, float] = {}
        for cid in order_list:
            if cid not in raw_scores:
                return {
                    "raw_scores": None,
                    "relative_scores": None,
                    "ranks": None,
                    "top_contacts": [],
                    "unique_top_contact": None,
                    "sorted_contacts": [],
                }
            fv = float(raw_scores[cid])
            if not math.isfinite(fv) or fv < 0.0:
                return {
                    "raw_scores": None,
                    "relative_scores": None,
                    "ranks": None,
                    "top_contacts": [],
                    "unique_top_contact": None,
                    "sorted_contacts": [],
                }
            vals[cid] = fv

        max_val = max(vals.values())
        if max_val <= 0.0:
            return {
                "raw_scores": None,
                "relative_scores": None,
                "ranks": None,
                "top_contacts": [],
                "unique_top_contact": None,
                "sorted_contacts": [],
            }

        tol = max(0.0, float(rel_tol)) * max_val
        idx_map = {cid: idx for idx, cid in enumerate(order_list)}
        desc_items = sorted(
            order_list, key=lambda cid: (-vals[cid], idx_map[cid])
        )
        ranks: dict[str, int] = {}
        cluster_anchor = vals[desc_items[0]]
        cur_rank = 1
        for pos, cid in enumerate(desc_items):
            if pos > 0 and (cluster_anchor - vals[cid]) > tol:
                cur_rank = pos + 1
                cluster_anchor = vals[cid]
            ranks[cid] = cur_rank

        rel_scores = {
            cid: float(100.0 * vals[cid] / max_val) for cid in order_list
        }
        sorted_contacts = sorted(
            order_list, key=lambda cid: (ranks[cid], idx_map[cid])
        )
        top_contacts = [cid for cid in order_list if ranks[cid] == 1]
        unique_top = top_contacts[0] if len(top_contacts) == 1 else None
        return {
            "raw_scores": vals,
            "relative_scores": rel_scores,
            "ranks": ranks,
            "top_contacts": top_contacts,
            "unique_top_contact": unique_top,
            "sorted_contacts": sorted_contacts,
        }

    @staticmethod
    def select_canonical_pair_acquisition(
        candidates: Sequence[dict[str, Any]],
        *,
        allow_virtual_proxies: bool = False,
    ) -> tuple[dict[str, Any] | None, bool]:
        """Select one deterministic physical acquisition."""
        had_virtual_excluded = False
        eligible: list[dict[str, Any]] = []
        for cand in candidates:
            if not isinstance(cand, dict):
                continue
            if (
                bool(cand.get("is_virtual", False))
                and not allow_virtual_proxies
            ):
                had_virtual_excluded = True
                continue
            eligible.append(cand)
        if not eligible:
            return None, had_virtual_excluded

        def _sort_key(
            item: dict[str, Any],
        ) -> tuple[int, int, float, float, str]:
            sig_ok = 1 if bool(item.get("signal_valid", True)) else 0
            sqc_ok = 1 if bool(item.get("sqc_clean", True)) else 0
            dur_s = round(float(item.get("duration_sec", 0.0) or 0.0), 6)
            dt_raw = str(item.get("dt") or item.get("pass_dt") or "").strip()
            dt_ts = -1e18
            if dt_raw:
                ts = pd.to_datetime(dt_raw, utc=True, errors="coerce")
                if not pd.isna(ts):
                    dt_ts = round(float(ts.timestamp()), 6)
            h_obj = hashlib.sha256()
            h_obj.update(dt_raw.encode("utf-8"))
            if "spectrum" in item and item["spectrum"] is not None:
                arr_b = np.asarray(item["spectrum"], dtype=np.float64)
                h_obj.update(np.ascontiguousarray(arr_b).tobytes())
            else:
                val_f = float(item.get("value", float("nan")))
                h_obj.update(f"{val_f:.16e}".encode("utf-8"))
            return (sig_ok, sqc_ok, dur_s, dt_ts, h_obj.hexdigest())

        best = max(eligible, key=_sort_key)
        return best, had_virtual_excluded

    @classmethod
    def _resolve_pure_pair_inputs(
        cls,
        pair_inputs: dict[str, Any],
        *,
        freqs_hz: Any = None,
        band_hz: tuple[float, float] | None = None,
        reduction: str = "mean",
        allow_virtual_proxies: bool = False,
        expect_spectra: bool = False,
        allow_signed_features: bool = False,
    ) -> tuple[dict[str, dict[str, Any]], bool, np.ndarray | None]:
        """Normalize arbitrary pair keys and deduplicate candidate inputs."""
        f_grid = (
            np.asarray(freqs_hz, dtype=float).ravel()
            if freqs_hz is not None
            else None
        )
        buckets: dict[str, list[dict[str, Any]]] = {}
        if not isinstance(pair_inputs, dict):
            return {}, False, f_grid

        def _coerce_one(raw_item: Any) -> dict[str, Any]:
            if isinstance(raw_item, dict):
                meta = dict(raw_item)
                raw_val: Any = meta.get(
                    "spectrum"
                    if (expect_spectra and "spectrum" in meta)
                    else ("value" if "value" in meta else "spectrum")
                )
            else:
                meta = {}
                raw_val = raw_item

            item_freqs = meta.get("freqs")
            eff_f = (
                np.asarray(item_freqs, dtype=float).ravel()
                if item_freqs is not None
                else f_grid
            )

            if expect_spectra:
                if raw_val is None or isinstance(raw_val, (int, float, bool)):
                    return {
                        **meta,
                        "spectrum": None,
                        "freqs": eff_f,
                        "signal_valid": False,
                        "missing_spectrum": True,
                    }
                arr = np.asarray(raw_val, dtype=float).ravel()
                sig_ok = bool(
                    meta.get("signal_valid", True)
                    and arr.size > 0
                    and np.all(np.isfinite(arr))
                    and (allow_signed_features or np.all(arr >= 0.0))
                )
                return {
                    **meta,
                    "spectrum": arr,
                    "freqs": eff_f,
                    "signal_valid": sig_ok,
                    "missing_spectrum": False,
                }

            if isinstance(raw_val, (np.ndarray, list, tuple)):
                arr = np.asarray(raw_val, dtype=float).ravel()
                if (
                    arr.size == 0
                    or not np.all(np.isfinite(arr))
                    or (not allow_signed_features and np.any(arr < 0.0))
                ):
                    return {
                        **meta,
                        "value": float("nan"),
                        "signal_valid": False,
                    }
                if eff_f is not None and band_hz is not None:
                    if eff_f.size != arr.size:
                        return {
                            **meta,
                            "value": float("nan"),
                            "signal_valid": False,
                        }
                    b_m = (eff_f >= float(band_hz[0])) & (
                        eff_f <= float(band_hz[1])
                    )
                    if not np.any(b_m):
                        return {
                            **meta,
                            "value": float("nan"),
                            "signal_valid": False,
                        }
                    sub = arr[b_m]
                else:
                    sub = arr
                val = (
                    float(np.median(sub))
                    if reduction == "median"
                    else float(np.mean(sub))
                )
                sig_ok = bool(
                    meta.get("signal_valid", True)
                    and math.isfinite(val)
                    and (allow_signed_features or val >= 0.0)
                )
                return {**meta, "value": val, "signal_valid": sig_ok}

            try:
                val = float(raw_val)
            except (TypeError, ValueError):
                return {**meta, "value": float("nan"), "signal_valid": False}
            sig_ok = bool(
                meta.get("signal_valid", True)
                and math.isfinite(val)
                and (allow_signed_features or val >= 0.0)
            )
            return {**meta, "value": val, "signal_valid": sig_ok}

        for raw_k, raw_v in pair_inputs.items():
            parsed = cls._parse_bipolar_channel_contacts(str(raw_k))
            if not parsed.get("valid"):
                continue
            pcode = str(parsed["pair_code"])
            items = (
                list(raw_v)
                if isinstance(raw_v, (list, tuple))
                and raw_v
                and isinstance(raw_v[0], dict)
                else [raw_v]
            )
            for it in items:
                cand = _coerce_one(it)
                cand["is_virtual"] = bool(
                    cand.get("is_virtual") or parsed.get("is_virtual")
                )
                buckets.setdefault(pcode, []).append(cand)

        resolved: dict[str, dict[str, Any]] = {}
        any_virt_excl = False
        for pcode in sorted(buckets.keys()):
            sel, v_ex = cls.select_canonical_pair_acquisition(
                buckets[pcode], allow_virtual_proxies=allow_virtual_proxies
            )
            if v_ex:
                any_virt_excl = True
            if sel is not None:
                resolved[pcode] = sel
        return resolved, any_virt_excl, f_grid

    @staticmethod
    def _resolve_pitch_and_directionality(
        lead_model_or_pitch: Any,
    ) -> tuple[float | None, bool | None]:
        """Resolve `(center_pitch_mm, is_directional)` from pitch or catalog."""
        if isinstance(lead_model_or_pitch, (int, float)) and not isinstance(
            lead_model_or_pitch, bool
        ):
            val = float(lead_model_or_pitch)
            if math.isfinite(val) and val > 0.0:
                return val, None
            return None, None
        spec = resolve_lead_spec(str(lead_model_or_pitch or ""))
        if spec is None:
            return None, None
        return float(spec.center_pitch_mm), bool(spec.is_directional)

    @classmethod
    def compute_strelow_ring_level_estimates(
        cls,
        pair_inputs: dict[str, Any],
        lead_model_or_pitch: Any,
        *,
        freqs_hz: Any = None,
        band_hz: tuple[float, float] | None = None,
        reduction: str = "mean",
        rel_tol: float = MCR_TIE_REL_TOL,
        allow_virtual_proxies: bool = False,
    ) -> dict[str, Any]:
        """Compute pure Strelow-derived ring-level endpoint estimates."""
        pid = "strelow_derived_ring_v1"
        mid = "strelow_ring"
        d_mm, _ = cls._resolve_pitch_and_directionality(lead_model_or_pitch)
        if d_mm is None:
            return cls._unavail_method_result(
                mid, pid, "unsupported_protocol", ["unresolved_lead_geometry"]
            )

        resolved, virt_excl, _ = cls._resolve_pure_pair_inputs(
            pair_inputs,
            freqs_hz=freqs_hz,
            band_hz=band_hz,
            reduction=reduction,
            allow_virtual_proxies=allow_virtual_proxies,
        )
        missing = [pk for pk in MCR_RING_REQUIRED_PAIRS if pk not in resolved]
        if missing:
            reasons = ["missing_ring_pairs"]
            if virt_excl:
                reasons.append("virtual_proxy_excluded")
            return cls._unavail_method_result(
                mid, pid, "missing_inputs", reasons, missing_pairs=missing
            )
        if any(
            not resolved[pk].get("signal_valid", True)
            for pk in MCR_RING_REQUIRED_PAIRS
        ):
            return cls._unavail_method_result(
                mid, pid, "invalid_signal", ["non_finite_or_flatline_signal"]
            )

        incident = {
            "0": (("01", 1.0 * d_mm), ("02", 2.0 * d_mm), ("03", 3.0 * d_mm)),
            "1": (("01", 1.0 * d_mm), ("12", 1.0 * d_mm), ("13", 2.0 * d_mm)),
            "2": (("02", 2.0 * d_mm), ("12", 1.0 * d_mm), ("23", 1.0 * d_mm)),
            "3": (("03", 3.0 * d_mm), ("13", 2.0 * d_mm), ("23", 1.0 * d_mm)),
        }
        weights: dict[str, dict[str, float]] = {}
        contribs: dict[str, dict[str, float]] = {}
        raw_scores: dict[str, float] = {}
        for cid in MCR_RING_4_CONTACTS:
            inv_map = {pk: 1.0 / dist for pk, dist in incident[cid]}
            den = sum(inv_map.values())
            weights[cid] = {pk: float(inv_map[pk] / den) for pk in inv_map}
            contribs[cid] = {
                pk: float(weights[cid][pk] * float(resolved[pk]["value"]))
                for pk in inv_map
            }
            raw_scores[cid] = float(sum(contribs[cid].values()))

        if max(raw_scores.values()) <= 0.0:
            return cls._unavail_method_result(
                mid, pid, "invalid_signal", ["no_usable_beta_support"]
            )
        rk = cls.compute_tie_aware_ranking(
            raw_scores, MCR_RING_4_CONTACTS, rel_tol=rel_tol
        )
        return {
            "method_id": mid,
            "protocol_id": pid,
            "status": "available",
            "reason_codes": [],
            "missing_pairs": [],
            "d_mm": d_mm,
            "weights": weights,
            "linear_contributions": contribs,
            **rk,
        }

    _MULLER_SELECTION_TREE: dict[str, dict[str, str | dict[str, str]]] = {
        "02": {
            "23": "1&2",
            "01": "0&1",
            "03": {"23": "1&2", "13": "1&2", "12": "1&2", "01": "0&1"},
            "13": {"23": "1&2", "12": "1&2", "03": "0&1", "01": "0&1"},
            "12": {"23": "1&2", "13": "1&2", "03": "0&1", "01": "0&1"},
        },
        "13": {
            "01": "1&2",
            "23": "2&3",
            "03": {"01": "1&2", "02": "1&2", "12": "1&2", "23": "2&3"},
            "02": {"01": "1&2", "12": "1&2", "03": "2&3", "23": "2&3"},
            "12": {"01": "1&2", "02": "1&2", "03": "2&3", "23": "2&3"},
        },
        "01": {
            "02": "0&1",
            "03": "0&1",
            "12": {"02": "0&1", "03": "0&1", "13": "1&2", "23": "1&2"},
            "13": {"02": "0&1", "03": "0&1", "12": "1&2", "23": "1&2"},
            "23": {"02": "0&1", "03": "0&1", "12": "1&2", "13": "1&2"},
        },
        "23": {
            "13": "2&3",
            "03": "2&3",
            "12": {"13": "2&3", "03": "2&3", "02": "1&2", "01": "1&2"},
            "02": {"13": "2&3", "03": "2&3", "12": "1&2", "01": "1&2"},
            "01": {"13": "2&3", "03": "2&3", "12": "1&2", "02": "1&2"},
        },
        "12": {
            "01": "0&1",
            "23": "2&3",
            "02": {"01": "0&1", "03": "0&1", "13": "1&2", "23": "1&2"},
            "13": {"23": "2&3", "03": "2&3", "02": "1&2", "01": "1&2"},
            "03": {"01": "0&1", "23": "2&3", "02": "1&2", "13": "1&2"},
        },
        "03": {
            "12": "1&2",
            "01": "0&1",
            "23": "2&3",
            "02": {"01": "0&1", "12": "1&2", "13": "1&2", "23": "1&2"},
            "13": {"23": "2&3", "12": "1&2", "02": "1&2", "01": "1&2"},
        },
    }

    _MULLER_ELIMINATION_TREE: dict[str, dict[str, str | dict[str, str]]] = {
        "01": {
            "23": "0&3",
            "13": {"23": "0&3", "03": "0", "12": "0", "02": "0"},
            "03": {"23": "0&3", "13": "0", "12": "0", "02": "0&1"},
            "12": {"23": "0&3", "13": "0", "03": "0&1", "02": "0&1"},
            "02": "0&1",
        },
        "02": {
            "23": "3",
            "13": {"23": "3", "03": "0", "12": "0", "01": "0"},
            "03": {"23": "0&3", "13": "0", "12": "0", "01": "0&1"},
            "12": {"23": "0&3", "13": "0", "03": "0", "01": "0&1"},
            "01": "0&1",
        },
        "12": {
            "13": "3",
            "23": {"13": "2&3", "03": "3", "02": "3", "01": "0&3"},
            "03": {"23": "3", "13": "3", "02": "0", "01": "0"},
            "01": {"23": "0&3", "13": "0", "03": "0", "02": "0&1"},
            "02": "0",
        },
        "03": {
            "13": "3",
            "23": {"13": "2&3", "12": "3", "02": "3", "01": "0&3"},
            "12": {"23": "3", "13": "3", "02": "0", "01": "0"},
            "01": {"23": "0&3", "13": "0", "12": "0", "02": "0&1"},
            "02": "0",
        },
        "13": {
            "23": "2&3",
            "03": {"23": "2&3", "12": "3", "02": "3", "01": "0&3"},
            "12": {"23": "2&3", "03": "3", "02": "3", "01": "0&3"},
            "02": {"23": "3", "03": "3", "12": "3", "01": "0"},
            "01": "0",
        },
        "23": {
            "13": "2&3",
            "03": {"13": "2&3", "12": "3", "02": "3", "01": "0&3"},
            "12": {"13": "2&3", "03": "2&3", "02": "3", "01": "0&3"},
            "02": {"13": "3", "03": "3", "12": "3", "01": "0&3"},
            "01": "0&3",
        },
    }

    @classmethod
    def extract_muller_psd_features(
        cls,
        freqs_hz: Sequence[float] | np.ndarray,
        psd_mag: Sequence[float] | np.ndarray,
    ) -> dict[str, dict[str, float]]:
        """Extract Muller et al. (2025) PSD features (`Extract_PSDFeatures.m`).

        Replicates `Extract_PSDFeatures.m` + `Matlab files - FOOOF/fooof.m`
        on Medtronic Percept `LFPMontage` spectra (`[1, 100]` Hz FOOOF fit with
        `peak_width_limits=[1, 40]`, `max_n_peaks=5`, `min_peak_height=0.0`,
        `peak_threshold=2.0`, `aperiodic_mode='fixed'`, and 1-based inclusive
        bin slices `Theta=5:9`, `Alpha=10:14`, `Beta=15:37`, `Gamma=38:72`).
        """
        f_vec = np.asarray(freqs_hz, dtype=float).ravel()
        mag_vec = np.asarray(psd_mag, dtype=float).ravel()
        fm = FOOOF(
            peak_width_limits=[1, 40],
            max_n_peaks=5,
            min_peak_height=0.0,
            peak_threshold=2.0,
            aperiodic_mode="fixed",
            verbose=False,
        )
        fm.set_check_modes(check_freqs=False)
        fm.fit(f_vec, mag_vec, [1, 100])
        ap_fit = np.asarray(fm._ap_fit, dtype=float)  # pylint: disable=protected-access
        flat_spect = np.asarray(fm.power_spectrum - ap_fit, dtype=float)
        matlab_ranges = (
            ("Theta", 4, 9),
            ("Alpha", 9, 14),
            ("Beta", 14, 37),
            ("Gamma", 37, 72),
        )
        out: dict[str, dict[str, float]] = {}
        for band_name, idx0, idx1 in matlab_ranges:
            m_seg = mag_vec[idx0:idx1]
            f_seg = flat_spect[idx0:idx1]
            out[band_name] = {
                "Max": float(np.max(m_seg)),
                "Max_flat": float(np.max(f_seg)),
                "AUC": float(np.trapezoid(m_seg, dx=1.0)),
                "AUC_flat": float(np.trapezoid(f_seg, dx=1.0)),
            }
        return out

    @classmethod
    def compute_muller_decision_tree_estimates(
        cls,
        pair_values: dict[str, float],
    ) -> dict[str, Any]:
        """Compute Muller et al. (2025) Fig. 4 Selection & Elimination Trees."""
        order_idx = {pk: idx for idx, pk in enumerate(MCR_RING_REQUIRED_PAIRS)}
        ranked_desc = sorted(
            MCR_RING_REQUIRED_PAIRS,
            key=lambda pk: (-float(pair_values.get(pk, 0.0)), order_idx[pk]),
        )
        ranked_asc = sorted(
            MCR_RING_REQUIRED_PAIRS,
            key=lambda pk: (float(pair_values.get(pk, 0.0)), order_idx[pk]),
        )

        sel_node = cls._MULLER_SELECTION_TREE[ranked_desc[0]][ranked_desc[1]]
        if isinstance(sel_node, str):
            selected_pair = sel_node
            selection_depth = 2
        else:
            selected_pair = sel_node[ranked_desc[2]]
            selection_depth = 3

        elim_node = cls._MULLER_ELIMINATION_TREE[ranked_asc[0]][ranked_asc[1]]
        if isinstance(elim_node, str):
            eliminated_pair = elim_node
            elimination_depth = 2
        else:
            eliminated_pair = elim_node[ranked_asc[2]]
            elimination_depth = 3

        selected_contacts = selected_pair.split("&")
        eliminated_contacts = eliminated_pair.split("&")
        remaining_contacts = [
            c for c in MCR_RING_4_CONTACTS if c not in eliminated_contacts
        ]
        return {
            "selected_pair": selected_pair,
            "selected_contacts": selected_contacts,
            "candidate_set": list(selected_contacts),
            "candidates_are_unordered": True,
            "selection_rank1": selected_contacts[0],
            "selection_rank2": selected_contacts[1],
            "selection_depth": selection_depth,
            "selection_path": list(ranked_desc[:selection_depth]),
            "top3_channels": list(ranked_desc[:3]),
            "eliminated_pair": eliminated_pair,
            "eliminated_contacts": eliminated_contacts,
            "elimination_depth": elimination_depth,
            "elimination_path": list(ranked_asc[:elimination_depth]),
            "bottom3_channels": list(ranked_asc[:3]),
            "remaining_contacts": remaining_contacts,
            "surviving_pair": "&".join(remaining_contacts),
            "channel_ranking_desc": ranked_desc,
        }

    @classmethod
    def compute_muller_ring_level_estimates(
        cls,
        pair_inputs: dict[str, Any],
        lead_model_or_pitch: Any = "B33005",
        *,
        freqs_hz: Any = None,
        band_hz: tuple[float, float] | None = None,
        reduction: str = "mean",
        rel_tol: float = MCR_TIE_REL_TOL,
        allow_virtual_proxies: bool = False,
        allow_signed_features: bool = False,
    ) -> dict[str, Any]:
        """Compute vectorized Muller et al. (2025) pattern-based ring estimates.

        Vectorized implementation of `Compute_PSDFeatures.m` (lines 72-142):
          1. Places the 6 ring bipolar features (`01`..`23`) into the symmetric
             4x4 matrix `Arr(x, 5-y) = Arr(y, 5-x) = feat`.
          2. Method 1 (`Arr1`, `Arr2`, `Arr3 = (Arr1 + Arr2)/2`): averages the
             3 incident bipolar channels touching each ring level `0..3`.
          3. Method 2 (`Arr4`): assigns the skip-1 surrounding bipolar channel
             (`02` for Ring 1 at `Arr4[1, 2]`; `13` for Ring 2 at `Arr4[2, 1]`).
          4. Combined pattern score (`Arr_tot = np.maximum(Arr3, Arr4)`): takes
             the elementwise maximum of Method 1 and Method 2.
        """
        pid = "muller_pattern_based_ring_v1"
        mid = "muller_ring"
        d_mm, _ = cls._resolve_pitch_and_directionality(lead_model_or_pitch)
        if d_mm is None:
            return cls._unavail_method_result(
                mid, pid, "unsupported_protocol", ["unresolved_lead_geometry"]
            )

        resolved, virt_excl, _ = cls._resolve_pure_pair_inputs(
            pair_inputs,
            freqs_hz=freqs_hz,
            band_hz=band_hz,
            reduction=reduction,
            allow_virtual_proxies=allow_virtual_proxies,
            allow_signed_features=allow_signed_features,
        )
        missing = [pk for pk in MCR_RING_REQUIRED_PAIRS if pk not in resolved]
        if missing:
            reasons = ["missing_ring_pairs"]
            if virt_excl:
                reasons.append("virtual_proxy_excluded")
            return cls._unavail_method_result(
                mid, pid, "missing_inputs", reasons, missing_pairs=missing
            )
        if any(
            not resolved[pk].get("signal_valid", True)
            for pk in MCR_RING_REQUIRED_PAIRS
        ):
            return cls._unavail_method_result(
                mid, pid, "invalid_signal", ["non_finite_or_flatline_signal"]
            )

        pair_vals = {
            pk: float(resolved[pk]["value"]) for pk in MCR_RING_REQUIRED_PAIRS
        }
        v01 = pair_vals["01"]
        v02 = pair_vals["02"]
        v03 = pair_vals["03"]
        v12 = pair_vals["12"]
        v13 = pair_vals["13"]
        v23 = pair_vals["23"]

        # Vectorized 4x4 anti-diagonal construction (Compute_PSDFeatures.m)
        arr_4x4 = np.array(
            [
                [v03, v02, v01, 0.0],
                [v13, v12, 0.0, v01],
                [v23, 0.0, v12, v02],
                [0.0, v23, v13, v03],
            ],
            dtype=float,
        )
        idx4 = np.arange(4)
        anti_idx4 = 3 - idx4
        row_means = np.sum(arr_4x4, axis=1) / 3.0
        col_means = np.sum(arr_4x4, axis=0) / 3.0
        arr1_4x4 = np.zeros((4, 4), dtype=float)
        arr2_4x4 = np.zeros((4, 4), dtype=float)
        arr1_4x4[idx4, anti_idx4] = row_means
        arr2_4x4[anti_idx4, idx4] = col_means
        arr3_4x4 = 0.5 * (arr1_4x4 + arr2_4x4)

        arr4_4x4 = np.zeros((4, 4), dtype=float)
        arr4_4x4[1, 2] = arr_4x4[0, 1]  # P_02 -> Ring 1
        arr4_4x4[2, 1] = arr_4x4[1, 0]  # P_13 -> Ring 2
        arr_tot_4x4 = np.maximum(arr3_4x4, arr4_4x4)
        arr_tot_4x4[0, 3] = arr3_4x4[0, 3]
        arr_tot_4x4[3, 0] = arr3_4x4[3, 0]

        m1_vec = arr3_4x4[idx4, anti_idx4]
        m2_vec = arr4_4x4[idx4, anti_idx4]
        tot_vec = arr_tot_4x4[idx4, anti_idx4]

        method1_scores = {str(i): float(m1_vec[i]) for i in range(4)}
        method2_scores = {str(i): float(m2_vec[i]) for i in range(4)}
        raw_scores = {str(i): float(tot_vec[i]) for i in range(4)}

        if not allow_signed_features and max(raw_scores.values()) <= 0.0:
            return cls._unavail_method_result(
                mid, pid, "invalid_signal", ["no_usable_beta_support"]
            )

        # Effective linear weights & contributions per ring contact
        incident_pairs = {
            "0": ("01", "02", "03"),
            "1": ("01", "12", "13"),
            "2": ("02", "12", "23"),
            "3": ("03", "13", "23"),
        }
        surrounding_pair_for = {"1": "02", "2": "13"}
        weights: dict[str, dict[str, float]] = {}
        contribs: dict[str, dict[str, float]] = {}
        winning_rule_by_contact: dict[str, str] = {}
        surrounding_promoted: list[str] = []

        for cid in MCR_RING_4_CONTACTS:
            sur_pk = surrounding_pair_for.get(cid)
            if sur_pk is not None and method2_scores[cid] > method1_scores[cid]:
                surrounding_promoted.append(cid)
                winning_rule_by_contact[cid] = f"method2_surrounding_{sur_pk}"
                w_c = {pk: 0.0 for pk in incident_pairs[cid]}
                w_c[sur_pk] = 1.0
            else:
                winning_rule_by_contact[cid] = "method1_incident_mean"
                w_c = {pk: 1.0 / 3.0 for pk in incident_pairs[cid]}
            weights[cid] = w_c
            contribs[cid] = {
                pk: float(w_val * pair_vals[pk]) for pk, w_val in w_c.items()
            }

        weight_matrix = [
            [float(weights[cid].get(pk, 0.0)) for pk in MCR_RING_REQUIRED_PAIRS]
            for cid in MCR_RING_4_CONTACTS
        ]
        contrib_matrix = [
            [
                float(contribs[cid].get(pk, 0.0))
                for pk in MCR_RING_REQUIRED_PAIRS
            ]
            for cid in MCR_RING_4_CONTACTS
        ]

        if min(raw_scores.values()) >= 0.0 and max(raw_scores.values()) > 0.0:
            rk = cls.compute_tie_aware_ranking(
                raw_scores, MCR_RING_4_CONTACTS, rel_tol=rel_tol
            )
        else:
            shift = abs(min(raw_scores.values())) + 1.0
            shifted = {cid: float(v + shift) for cid, v in raw_scores.items()}
            rk = cls.compute_tie_aware_ranking(
                shifted, MCR_RING_4_CONTACTS, rel_tol=rel_tol
            )
            rk["raw_scores"] = dict(raw_scores)

        decision_tree = cls.compute_muller_decision_tree_estimates(pair_vals)
        pattern_matrices = {
            "row_labels": ["0", "1", "2", "3"],
            "col_labels": ["3", "2", "1", "0"],
            "arr_4x4": arr_4x4.tolist(),
            "arr1_row_4x4": arr1_4x4.tolist(),
            "arr2_col_4x4": arr2_4x4.tolist(),
            "arr3_row_col_4x4": arr3_4x4.tolist(),
            "arr4_diag_4x4": arr4_4x4.tolist(),
            "arr_tot_4x4": arr_tot_4x4.tolist(),
            "method1_row_col_scores": method1_scores,
            "method2_surrounding_scores": method2_scores,
            "combined_scores": dict(raw_scores),
            "winning_rule_by_contact": winning_rule_by_contact,
            "surrounding_promoted_contacts": surrounding_promoted,
            "pair_values": pair_vals,
        }
        return {
            "method_id": mid,
            "protocol_id": pid,
            "status": "available",
            "reason_codes": [],
            "missing_pairs": [],
            "d_mm": d_mm,
            "weights": weights,
            "linear_contributions": contribs,
            "weight_matrix": weight_matrix,
            "contrib_matrix": contrib_matrix,
            "pattern_matrices": pattern_matrices,
            "decision_tree": decision_tree,
            **rk,
        }

    @classmethod
    def compute_behnke_directional_estimates(
        cls,
        pair_inputs: dict[str, Any],
        lead_model_or_pitch: Any,
        *,
        r_mm: float = 0.65,
        extended_8contact: bool = False,
        distance_exponent: float = 2.0,
        similarity_mode: str = "inverse_distance",
        exp_decay_rate: float = 1.0,
        freqs_hz: Any = None,
        band_hz: tuple[float, float] | None = None,
        rel_tol: float = MCR_TIE_REL_TOL,
        allow_virtual_proxies: bool = False,
    ) -> dict[str, Any]:
        """Compute pure Behnke 3D midpoint inverse-square directional scores."""
        is_custom = (similarity_mode == "exp_neg_distance") or (
            abs(float(distance_exponent) - 2.0) > 1e-9
        )
        if extended_8contact:
            mid = "behnke_8contact"
            pid = "behnke_extended_8contact_inv_sq_v1"
            contacts = MCR_DIR_ALL_8_CONTACTS
            req_pairs = MCR_DIR_9SEG_PAIRS + ("01", "12", "23")
        else:
            mid = "behnke"
            pid = (
                "behnke_custom_exponent_variant_v1"
                if is_custom
                else "behnke_directional_6seg_inv_sq_v1"
            )
            contacts = MCR_DIR_6SEG_CONTACTS
            req_pairs = MCR_DIR_9SEG_PAIRS

        d_mm, is_dir = cls._resolve_pitch_and_directionality(
            lead_model_or_pitch
        )
        if d_mm is None:
            return cls._unavail_method_result(
                mid, pid, "unsupported_protocol", ["unresolved_lead_geometry"]
            )
        if is_dir is False:
            return cls._unavail_method_result(
                mid,
                pid,
                "unsupported_protocol",
                ["behnke_ring_only_unavailable"],
            )

        resolved, virt_excl, _ = cls._resolve_pure_pair_inputs(
            pair_inputs,
            freqs_hz=freqs_hz,
            band_hz=band_hz,
            allow_virtual_proxies=allow_virtual_proxies,
        )
        missing = [pk for pk in req_pairs if pk not in resolved]
        if missing:
            reasons: list[str] = []
            if any(pk in missing for pk in MCR_DIR_9SEG_PAIRS):
                reasons.append("missing_segment_recordings")
            if any(pk in missing for pk in MCR_DIR_VERT_PAIRS):
                reasons.append("missing_vertical_pairs")
            if any(pk in missing for pk in ("01", "12", "23")):
                reasons.append("missing_ring_pairs")
            if virt_excl:
                reasons.append("virtual_proxy_excluded")
            return cls._unavail_method_result(
                mid, pid, "missing_inputs", reasons, missing_pairs=missing
            )
        if any(not resolved[pk].get("signal_valid", True) for pk in req_pairs):
            return cls._unavail_method_result(
                mid, pid, "invalid_signal", ["non_finite_or_flatline_signal"]
            )

        angles = {"A": 0.0, "B": 120.0, "C": 240.0}
        xyz: dict[str, tuple[float, float, float]] = {
            "0": (0.0, 0.0, 0.0 * d_mm),
            "1": (0.0, 0.0, 1.0 * d_mm),
            "2": (0.0, 0.0, 2.0 * d_mm),
            "3": (0.0, 0.0, 3.0 * d_mm),
        }
        for lvl_i, lvl_s in ((1, "1"), (2, "2")):
            for d_k, ang in angles.items():
                rad = math.radians(ang)
                xyz[f"{lvl_s}{d_k}"] = (
                    float(r_mm) * math.cos(rad),
                    float(r_mm) * math.sin(rad),
                    float(lvl_i) * d_mm,
                )

        pair_endpoints: dict[str, tuple[str, str]] = {
            "01": ("0", "1"),
            "12": ("1", "2"),
            "23": ("2", "3"),
            "1A1B": ("1A", "1B"),
            "1A1C": ("1A", "1C"),
            "1B1C": ("1B", "1C"),
            "2A2B": ("2A", "2B"),
            "2A2C": ("2A", "2C"),
            "2B2C": ("2B", "2C"),
            "1A2A": ("1A", "2A"),
            "1B2B": ("1B", "2B"),
            "1C2C": ("1C", "2C"),
        }
        mid_xyz: dict[str, tuple[float, float, float]] = {}
        for pk in req_pairs:
            e1, e2 = pair_endpoints[pk]
            p1, p2 = xyz[e1], xyz[e2]
            mid_xyz[pk] = (
                0.5 * (p1[0] + p2[0]),
                0.5 * (p1[1] + p2[1]),
                0.5 * (p1[2] + p2[2]),
            )

        weights: dict[str, dict[str, float]] = {}
        contribs: dict[str, dict[str, float]] = {}
        raw_scores: dict[str, float] = {}
        for cid in contacts:
            cx, cy, cz = xyz[cid]
            w_c: dict[str, float] = {}
            c_c: dict[str, float] = {}
            for pk in req_pairs:
                mx, my, mz = mid_xyz[pk]
                dist_sq = (cx - mx) ** 2 + (cy - my) ** 2 + (cz - mz) ** 2
                dist = math.sqrt(dist_sq)
                if similarity_mode == "exp_neg_distance":
                    sim = math.exp(-dist * float(exp_decay_rate))
                elif abs(float(distance_exponent) - 2.0) <= 1e-12:
                    sim = 1.0 / dist_sq
                else:
                    sim = 1.0 / (dist ** float(distance_exponent))
                w_c[pk] = float(sim)
                c_c[pk] = float(sim * float(resolved[pk]["value"]))
            weights[cid] = w_c
            contribs[cid] = c_c
            raw_scores[cid] = float(sum(c_c.values()))

        if max(raw_scores.values()) <= 0.0:
            return cls._unavail_method_result(
                mid, pid, "invalid_signal", ["no_usable_beta_support"]
            )
        rk = cls.compute_tie_aware_ranking(
            raw_scores, contacts, rel_tol=rel_tol
        )
        return {
            "method_id": mid,
            "protocol_id": pid,
            "status": "available",
            "reason_codes": [],
            "missing_pairs": [],
            "d_mm": d_mm,
            "weights": weights,
            "linear_contributions": contribs,
            **rk,
        }

    _BEHNKE_RING_ALLOWED_SPECTRAL_MODES: frozenset[str] = frozenset(
        {
            "fooof_periodic_13_30",
            "fooof_periodic_13_35",
            "raw_beta",
            "raw_lin_spec",
            "periodic_lin_spec",
            "welch_raw_psd_band_mean_uv2_hz",
            "fooof_periodic_linear_band_mean_uv2_hz",
        }
    )

    @classmethod
    def _resolve_ring_extension_geometry(
        cls, lead_model_or_pitch: Any
    ) -> tuple[float | None, str, str | None]:
        """Validate uniform 4-level axial geometry (`(d_mm, route, err)`)."""
        if isinstance(lead_model_or_pitch, (list, tuple, np.ndarray)):
            arr = np.asarray(lead_model_or_pitch, dtype=np.float64).ravel()
            if arr.size != 4 or not np.all(np.isfinite(arr)):
                return (
                    None,
                    "unresolved",
                    "nonuniform_or_invalid_lead_geometry",
                )
            diffs = np.diff(arr)
            p_val = float(diffs[0])
            if p_val <= 0.0 or not np.allclose(
                diffs, p_val, rtol=1e-9, atol=0.0
            ):
                return (
                    None,
                    "unresolved",
                    "nonuniform_or_invalid_lead_geometry",
                )
            return p_val, "numeric_pitch_fixture", None
        d_mm, is_dir = cls._resolve_pitch_and_directionality(
            lead_model_or_pitch
        )
        if d_mm is None:
            return None, "unresolved", "unresolved_lead_geometry"
        hw_route = (
            "directional_1_3_3_1_ring_mode"
            if is_dir is True
            else (
                "ring_4_hardware"
                if is_dir is False
                else "numeric_pitch_fixture"
            )
        )
        return float(d_mm), hw_route, None

    @classmethod
    def compute_behnke_derived_normalized_ring_estimates(
        cls,
        pair_inputs: dict[str, Any],
        lead_model_or_pitch: Any,
        *,
        freqs_hz: Any = None,
        band_hz: tuple[float, float] | None = None,
        feature_mode: str = "fooof_periodic_13_30",
        rel_tol: float = MCR_TIE_REL_TOL,
        allow_virtual_proxies: bool = False,
    ) -> dict[str, Any]:
        """Compute Behnke-derived normalized 3-pair ring estimates (§4.2)."""
        mid = "behnke_ring_normalized"
        pid = "commonsense_behnke_derived_ring3_normalized_v1"
        req_pairs = MCR_RING_ADJACENT_3_PAIRS

        d_mm, hw_route, geom_err = cls._resolve_ring_extension_geometry(
            lead_model_or_pitch
        )
        if d_mm is None or geom_err is not None:
            return cls._unavail_method_result(
                mid,
                pid,
                "unsupported_protocol",
                [geom_err or "unresolved_lead_geometry"],
            )

        feat_norm = str(feature_mode or "").strip().lower()
        if feat_norm not in cls._BEHNKE_RING_ALLOWED_SPECTRAL_MODES:
            return cls._unavail_method_result(
                mid,
                pid,
                "unsupported_protocol",
                ["behnke_ring_requires_linear_spectral_density"],
            )

        if allow_virtual_proxies:
            return cls._unavail_method_result(
                mid,
                pid,
                "unsupported_protocol",
                ["virtual_proxy_excluded"],
            )

        resolved_scalar, virt_excl, _ = cls._resolve_pure_pair_inputs(
            pair_inputs,
            freqs_hz=freqs_hz,
            band_hz=band_hz,
            allow_virtual_proxies=False,
            expect_spectra=False,
        )
        missing = [pk for pk in req_pairs if pk not in resolved_scalar]
        if missing:
            reasons = ["missing_adjacent_ring_pairs", "missing_ring_pairs"]
            if virt_excl:
                reasons.append("virtual_proxy_excluded")
            return cls._unavail_method_result(
                mid, pid, "missing_inputs", reasons, missing_pairs=missing
            )

        resolved_spec, _, _ = cls._resolve_pure_pair_inputs(
            pair_inputs,
            freqs_hz=freqs_hz,
            band_hz=band_hz,
            allow_virtual_proxies=False,
            expect_spectra=True,
        )
        spec_flags = [
            not bool(resolved_spec[pk].get("missing_spectrum", True))
            for pk in req_pairs
        ]
        contact_spectra: dict[str, list[float]] | None = None
        if any(spec_flags):
            if not all(spec_flags):
                return cls._unavail_method_result(
                    mid,
                    pid,
                    "invalid_signal",
                    ["inconsistent_or_missing_spectral_grid"],
                )
            sp0 = resolved_spec["01"].get("spectrum")
            f0 = resolved_spec["01"].get("freqs")
            if sp0 is None or np.asarray(sp0).size == 0:
                return cls._unavail_method_result(
                    mid,
                    pid,
                    "invalid_signal",
                    ["inconsistent_or_missing_spectral_grid"],
                )
            n0 = int(np.asarray(sp0).size)
            f0_arr = (
                np.asarray(f0, dtype=np.float64).ravel()
                if f0 is not None
                else None
            )
            if f0_arr is not None and (
                f0_arr.size != n0
                or not np.all(np.isfinite(f0_arr))
                or (
                    band_hz is not None
                    and not bool(
                        np.any(
                            (f0_arr >= float(band_hz[0]))
                            & (f0_arr <= float(band_hz[1]))
                        )
                    )
                )
            ):
                return cls._unavail_method_result(
                    mid,
                    pid,
                    "invalid_signal",
                    ["inconsistent_or_missing_spectral_grid"],
                )
            for pk in req_pairs:
                sp_k = resolved_spec[pk].get("spectrum")
                f_k = resolved_spec[pk].get("freqs")
                sp_arr = (
                    np.asarray(sp_k, dtype=np.float64).ravel()
                    if sp_k is not None
                    else np.empty(0, dtype=np.float64)
                )
                if (
                    sp_arr.size != n0
                    or not np.all(np.isfinite(sp_arr))
                    or bool(np.any(sp_arr < 0.0))
                ):
                    return cls._unavail_method_result(
                        mid,
                        pid,
                        "invalid_signal",
                        ["inconsistent_or_missing_spectral_grid"],
                    )
                if (f0_arr is None) != (f_k is None):
                    return cls._unavail_method_result(
                        mid,
                        pid,
                        "invalid_signal",
                        ["inconsistent_or_missing_spectral_grid"],
                    )
                if f0_arr is not None and f_k is not None:
                    fk_arr = np.asarray(f_k, dtype=np.float64).ravel()
                    if fk_arr.size != n0 or not np.allclose(
                        fk_arr, f0_arr, rtol=0.0, atol=1e-9
                    ):
                        return cls._unavail_method_result(
                            mid,
                            pid,
                            "invalid_signal",
                            ["inconsistent_or_missing_spectral_grid"],
                        )

        if any(
            not resolved_scalar[pk].get("signal_valid", True)
            for pk in req_pairs
        ):
            return cls._unavail_method_result(
                mid, pid, "invalid_signal", ["non_finite_or_flatline_signal"]
            )

        z_unit = {"0": 0.0, "1": 1.0, "2": 2.0, "3": 3.0}
        m_unit = {"01": 0.5, "12": 1.5, "23": 2.5}
        weights: dict[str, dict[str, float]] = {}
        contribs: dict[str, dict[str, float]] = {}
        raw_scores: dict[str, float] = {}
        for cid in MCR_RING_4_CONTACTS:
            zc_u = z_unit[cid]
            w_unnorm = {
                pk: float(1.0 / ((zc_u - m_unit[pk]) ** 2)) for pk in req_pairs
            }
            w_den = float(sum(w_unnorm.values()))
            w_norm = {pk: float(w_unnorm[pk] / w_den) for pk in req_pairs}
            c_map = {
                pk: float(w_norm[pk] * float(resolved_scalar[pk]["value"]))
                for pk in req_pairs
            }
            weights[cid] = w_norm
            contribs[cid] = c_map
            raw_scores[cid] = float(sum(c_map.values()))

        if all(spec_flags):
            f_ref = resolved_spec["01"].get("freqs")
            if f_ref is not None and band_hz is not None:
                f_arr = np.asarray(f_ref, dtype=np.float64).ravel()
                b_m = (f_arr >= float(band_hz[0])) & (
                    f_arr <= float(band_hz[1])
                )
            else:
                b_m = slice(None)
            contact_spectra = {}
            for cid in MCR_RING_4_CONTACTS:
                s_c = sum(
                    weights[cid][pk]
                    * np.asarray(
                        resolved_spec[pk]["spectrum"], dtype=np.float64
                    ).ravel()[b_m]
                    for pk in req_pairs
                )
                contact_spectra[cid] = np.asarray(
                    s_c, dtype=np.float64
                ).tolist()

        if max(raw_scores.values()) <= 0.0:
            return cls._unavail_method_result(
                mid, pid, "invalid_signal", ["no_usable_beta_support"]
            )

        rk = cls.compute_tie_aware_ranking(
            raw_scores, MCR_RING_4_CONTACTS, rel_tol=rel_tol
        )
        return {
            "method_id": mid,
            "protocol_id": pid,
            "display_name": (
                "Behnke-derived normalized ring estimate — Experimental"
            ),
            "method_family": "behnke_derived",
            "evidence_class": "experimental_extension",
            "clinical_validation": "not_established",
            "verification_state": "numerical_verified",
            "equation_variant": "inverse_square_midpoint_weighted_average",
            "hardware_route": hw_route,
            "input_pairs": list(req_pairs),
            "output_contacts": list(MCR_RING_4_CONTACTS),
            "feature_mode": feat_norm,
            "band_hz": tuple(band_hz) if band_hz is not None else None,
            "status": "available",
            "reason_codes": [],
            "missing_pairs": [],
            "d_mm": d_mm,
            "weights": weights,
            "linear_contributions": contribs,
            "contact_spectra": contact_spectra,
            **rk,
        }

    @classmethod
    def compute_behnke_adjacent_ring3_unnormalized_comparator(
        cls,
        pair_inputs: dict[str, Any],
        lead_model_or_pitch: Any,
        *,
        freqs_hz: Any = None,
        band_hz: tuple[float, float] | None = None,
        rel_tol: float = MCR_TIE_REL_TOL,
    ) -> dict[str, Any]:
        """Offline comparator for unnormalized 3-pair ring sum (§4.2)."""
        mid = "behnke_ring_unnormalized_comparator"
        pid = "commonsense_behnke_adjacent_ring3_unnormalized_comparator_v1"
        req_pairs = MCR_RING_ADJACENT_3_PAIRS
        d_mm, hw_route, geom_err = cls._resolve_ring_extension_geometry(
            lead_model_or_pitch
        )
        if d_mm is None or geom_err is not None:
            return cls._unavail_method_result(
                mid,
                pid,
                "unsupported_protocol",
                [geom_err or "unresolved_lead_geometry"],
            )
        resolved, virt_excl, _ = cls._resolve_pure_pair_inputs(
            pair_inputs,
            freqs_hz=freqs_hz,
            band_hz=band_hz,
            allow_virtual_proxies=False,
        )
        missing = [pk for pk in req_pairs if pk not in resolved]
        if missing:
            reasons = ["missing_adjacent_ring_pairs", "missing_ring_pairs"]
            if virt_excl:
                reasons.append("virtual_proxy_excluded")
            return cls._unavail_method_result(
                mid, pid, "missing_inputs", reasons, missing_pairs=missing
            )
        if any(not resolved[pk].get("signal_valid", True) for pk in req_pairs):
            return cls._unavail_method_result(
                mid, pid, "invalid_signal", ["non_finite_or_flatline_signal"]
            )
        z_mm = {
            "0": 0.0 * d_mm,
            "1": 1.0 * d_mm,
            "2": 2.0 * d_mm,
            "3": 3.0 * d_mm,
        }
        m_mm = {"01": 0.5 * d_mm, "12": 1.5 * d_mm, "23": 2.5 * d_mm}
        weights: dict[str, dict[str, float]] = {}
        contribs: dict[str, dict[str, float]] = {}
        raw_scores: dict[str, float] = {}
        for cid in MCR_RING_4_CONTACTS:
            w_c = {
                pk: float(1.0 / ((z_mm[cid] - m_mm[pk]) ** 2))
                for pk in req_pairs
            }
            c_c = {
                pk: float(w_c[pk] * float(resolved[pk]["value"]))
                for pk in req_pairs
            }
            weights[cid] = w_c
            contribs[cid] = c_c
            raw_scores[cid] = float(sum(c_c.values()))
        if max(raw_scores.values()) <= 0.0:
            return cls._unavail_method_result(
                mid, pid, "invalid_signal", ["no_usable_beta_support"]
            )
        rk = cls.compute_tie_aware_ranking(
            raw_scores, MCR_RING_4_CONTACTS, rel_tol=rel_tol
        )
        return {
            "method_id": mid,
            "protocol_id": pid,
            "status": "available",
            "reason_codes": [],
            "missing_pairs": [],
            "d_mm": d_mm,
            "hardware_route": hw_route,
            "is_offline_validation_comparator": True,
            "selectable_in_ui": False,
            "weights": weights,
            "linear_contributions": contribs,
            **rk,
        }

    @classmethod
    def compute_strelow_directional_estimates(
        cls,
        pair_inputs: dict[str, Any],
        lead_model_or_pitch: Any,
        *,
        variant: str = "endpoint_all",
        seg_d_override: float | None = None,
        r_mm: float = 0.65,
        freqs_hz: Any = None,
        band_hz: tuple[float, float] | None = None,
        rel_tol: float = MCR_TIE_REL_TOL,
        allow_virtual_proxies: bool = False,
    ) -> dict[str, Any]:
        """Compute pure Strelow directional estimates (exponent fixed to 1)."""
        mid = "strelow"
        var_key = str(variant or "endpoint_all").strip().lower()
        if var_key == "horizontal_only_2026":
            pid = "strelow_directional_horizontal_2026_v1"
            req_pairs = MCR_DIR_HORIZ_PAIRS
            default_seg_d = 1.126
        elif var_key == "endpoint_all":
            pid = "strelow_directional_endpoint_v1"
            req_pairs = MCR_DIR_9SEG_PAIRS
            default_seg_d = float(r_mm) * math.sqrt(3.0)
        else:
            return cls._unavail_method_result(
                mid,
                "strelow_directional_endpoint_v1",
                "unsupported_protocol",
                ["unsupported_strelow_variant"],
            )

        d_mm, is_dir = cls._resolve_pitch_and_directionality(
            lead_model_or_pitch
        )
        if d_mm is None:
            return cls._unavail_method_result(
                mid, pid, "unsupported_protocol", ["unresolved_lead_geometry"]
            )
        if is_dir is False:
            return cls._unavail_method_result(
                mid, pid, "not_applicable", ["ring_only_not_applicable"]
            )

        seg_d = (
            float(seg_d_override)
            if (seg_d_override is not None and float(seg_d_override) > 0.0)
            else default_seg_d
        )
        resolved, virt_excl, _ = cls._resolve_pure_pair_inputs(
            pair_inputs,
            freqs_hz=freqs_hz,
            band_hz=band_hz,
            allow_virtual_proxies=allow_virtual_proxies,
        )
        missing = [pk for pk in req_pairs if pk not in resolved]
        if missing:
            reasons = ["missing_segment_recordings"]
            if any(pk in missing for pk in MCR_DIR_VERT_PAIRS):
                reasons.append("missing_vertical_pairs")
            if virt_excl:
                reasons.append("virtual_proxy_excluded")
            return cls._unavail_method_result(
                mid, pid, "missing_inputs", reasons, missing_pairs=missing
            )
        if any(not resolved[pk].get("signal_valid", True) for pk in req_pairs):
            return cls._unavail_method_result(
                mid, pid, "invalid_signal", ["non_finite_or_flatline_signal"]
            )

        is_h26 = var_key == "horizontal_only_2026"
        incident: dict[str, tuple[tuple[str, float], ...]] = {
            "1A": (
                (("1A1B", seg_d), ("1A1C", seg_d))
                if is_h26
                else (("1A1B", seg_d), ("1A1C", seg_d), ("1A2A", d_mm))
            ),
            "1B": (
                (("1A1B", seg_d), ("1B1C", seg_d))
                if is_h26
                else (("1A1B", seg_d), ("1B1C", seg_d), ("1B2B", d_mm))
            ),
            "1C": (
                (("1A1C", seg_d), ("1B1C", seg_d))
                if is_h26
                else (("1A1C", seg_d), ("1B1C", seg_d), ("1C2C", d_mm))
            ),
            "2A": (
                (("2A2B", seg_d), ("2A2C", seg_d))
                if is_h26
                else (("2A2B", seg_d), ("2A2C", seg_d), ("1A2A", d_mm))
            ),
            "2B": (
                (("2A2B", seg_d), ("2B2C", seg_d))
                if is_h26
                else (("2A2B", seg_d), ("2B2C", seg_d), ("1B2B", d_mm))
            ),
            "2C": (
                (("2A2C", seg_d), ("2B2C", seg_d))
                if is_h26
                else (("2A2C", seg_d), ("2B2C", seg_d), ("1C2C", d_mm))
            ),
        }
        weights: dict[str, dict[str, float]] = {}
        contribs: dict[str, dict[str, float]] = {}
        raw_scores: dict[str, float] = {}
        for cid in MCR_DIR_6SEG_CONTACTS:
            inv_map = {pk: 1.0 / dist for pk, dist in incident[cid]}
            den = sum(inv_map.values())
            weights[cid] = {pk: float(inv_map[pk] / den) for pk in inv_map}
            contribs[cid] = {
                pk: float(weights[cid][pk] * float(resolved[pk]["value"]))
                for pk in inv_map
            }
            raw_scores[cid] = float(sum(contribs[cid].values()))

        if max(raw_scores.values()) <= 0.0:
            return cls._unavail_method_result(
                mid, pid, "invalid_signal", ["no_usable_beta_support"]
            )
        rk = cls.compute_tie_aware_ranking(
            raw_scores, MCR_DIR_6SEG_CONTACTS, rel_tol=rel_tol
        )
        return {
            "method_id": mid,
            "protocol_id": pid,
            "status": "available",
            "reason_codes": [],
            "missing_pairs": [],
            "d_mm": d_mm,
            "seg_d_mm": seg_d,
            "weights": weights,
            "linear_contributions": contribs,
            **rk,
        }

    @classmethod
    def compute_busch_directional_estimates(
        cls,
        pair_spectra: dict[str, Any],
        *,
        freqs_hz: Any = None,
        band_hz: tuple[float, float] = (13.0, 30.0),
        rel_tol: float = MCR_TIE_REL_TOL,
        denom_rel_tol: float = MCR_BUSCH_DENOM_REL_TOL,
        allow_virtual_proxies: bool = False,
        lead_is_directional: bool = True,
    ) -> dict[str, Any]:
        """Compute frequency-first Busch directional estimates."""
        mid = "busch"
        pid = "busch_directional_freq_ratio_v1"
        if not lead_is_directional:
            return cls._unavail_method_result(
                mid, pid, "not_applicable", ["ring_only_not_applicable"]
            )

        resolved, virt_excl, _ = cls._resolve_pure_pair_inputs(
            pair_spectra,
            freqs_hz=freqs_hz,
            band_hz=band_hz,
            allow_virtual_proxies=allow_virtual_proxies,
            expect_spectra=True,
        )
        missing = [pk for pk in MCR_BUSCH_REQUIRED_PAIRS if pk not in resolved]
        if missing:
            reasons: list[str] = []
            if any(pk in missing for pk in MCR_DIR_VERT_PAIRS):
                reasons.append("missing_segment_recordings")
                reasons.append("missing_vertical_pairs")
            if any(pk in missing for pk in ("02", "13")):
                reasons.append("missing_ring_pairs")
            if virt_excl:
                reasons.append("virtual_proxy_excluded")
            return cls._unavail_method_result(
                mid, pid, "missing_inputs", reasons, missing_pairs=missing
            )

        if any(
            bool(resolved[pk].get("missing_spectrum", False))
            for pk in MCR_BUSCH_REQUIRED_PAIRS
        ):
            return cls._unavail_method_result(
                mid,
                pid,
                "unsupported_protocol",
                ["busch_requires_spectral_density"],
            )
        if any(
            not resolved[pk].get("signal_valid", True)
            for pk in MCR_BUSCH_REQUIRED_PAIRS
        ):
            return cls._unavail_method_result(
                mid, pid, "invalid_signal", ["non_finite_or_flatline_signal"]
            )

        ref_f = resolved["02"].get("freqs")
        if ref_f is None or np.asarray(ref_f).size == 0:
            return cls._unavail_method_result(
                mid, pid, "invalid_signal", ["busch_missing_spectral_grid"]
            )
        f_arr = np.asarray(ref_f, dtype=float).ravel()
        for pk in MCR_BUSCH_REQUIRED_PAIRS:
            sp_arr = resolved[pk]["spectrum"]
            pk_f = resolved[pk].get("freqs")
            if sp_arr is None or sp_arr.size != f_arr.size:
                return cls._unavail_method_result(
                    mid, pid, "invalid_signal", ["busch_missing_spectral_grid"]
                )
            if pk_f is not None and not np.allclose(
                np.asarray(pk_f, dtype=float).ravel(),
                f_arr,
                rtol=0.0,
                atol=1e-9,
            ):
                return cls._unavail_method_result(
                    mid, pid, "invalid_signal", ["busch_missing_spectral_grid"]
                )

        b_mask = (f_arr >= float(band_hz[0])) & (f_arr <= float(band_hz[1]))
        total_bins = int(np.sum(b_mask))
        if total_bins == 0:
            return cls._unavail_method_result(
                mid, pid, "invalid_signal", ["busch_missing_spectral_grid"]
            )

        f_band = f_arr[b_mask]
        p_02 = resolved["02"]["spectrum"][b_mask]
        p_13 = resolved["13"]["spectrum"][b_mask]
        p_va = resolved["1A2A"]["spectrum"][b_mask]
        p_vb = resolved["1B2B"]["spectrum"][b_mask]
        p_vc = resolved["1C2C"]["spectrum"][b_mask]

        mean_v = (p_va + p_vb + p_vc) / 3.0
        v_max = float(np.max(mean_v))
        if v_max <= 0.0:
            cov_zero = {
                "valid_bins": 0,
                "total_bins": total_bins,
                "coverage_fraction": 0.0,
            }
            return cls._unavail_method_result(
                mid,
                pid,
                "invalid_signal",
                [
                    "no_usable_beta_support",
                    "busch_invalid_vertical_denominator_bins",
                ],
                extra={
                    "valid_bin_coverage": cov_zero,
                    "spectral_components": None,
                },
            )

        denom_floor = max(0.0, float(denom_rel_tol)) * v_max
        valid_mask = np.isfinite(mean_v) & (mean_v > denom_floor)
        valid_bins = int(np.sum(valid_mask))
        cov_meta = {
            "valid_bins": valid_bins,
            "total_bins": total_bins,
            "coverage_fraction": float(valid_bins / total_bins),
        }
        if valid_bins < total_bins:
            return cls._unavail_method_result(
                mid,
                pid,
                "invalid_signal",
                ["busch_invalid_vertical_denominator_bins"],
                extra={
                    "valid_bin_coverage": cov_meta,
                    "spectral_components": None,
                },
            )

        ratios = {
            "A": p_va / mean_v,
            "B": p_vb / mean_v,
            "C": p_vc / mean_v,
        }
        ring_by_lvl = {"1": p_02, "2": p_13}
        contact_spec: dict[str, np.ndarray] = {}
        raw_scores: dict[str, float] = {}
        for cid in MCR_DIR_6SEG_CONTACTS:
            s_f = ring_by_lvl[cid[0]] * ratios[cid[1]]
            contact_spec[cid] = s_f
            raw_scores[cid] = float(np.mean(s_f))

        if max(raw_scores.values()) <= 0.0:
            return cls._unavail_method_result(
                mid,
                pid,
                "invalid_signal",
                ["no_usable_beta_support"],
                extra={
                    "valid_bin_coverage": cov_meta,
                    "spectral_components": None,
                },
            )

        rk = cls.compute_tie_aware_ranking(
            raw_scores, MCR_DIR_6SEG_CONTACTS, rel_tol=rel_tol
        )
        return {
            "method_id": mid,
            "protocol_id": pid,
            "status": "available",
            "reason_codes": [],
            "missing_pairs": [],
            "valid_bin_coverage": cov_meta,
            "weights": None,
            "linear_contributions": None,
            "spectral_components": {
                "freqs_band_hz": f_band.tolist(),
                "ring_spectra": {
                    "02": p_02.tolist(),
                    "13": p_13.tolist(),
                },
                "vertical_mean_spectrum": mean_v.tolist(),
                "directional_ratios": {
                    k_d: v_d.tolist() for k_d, v_d in ratios.items()
                },
                "contact_spectra": {
                    cid: contact_spec[cid].tolist()
                    for cid in MCR_DIR_6SEG_CONTACTS
                },
            },
            **rk,
        }

    @classmethod
    def compute_busch_central_level_comparison(
        cls,
        pair_inputs: dict[str, Any],
        *,
        freqs_hz: Any = None,
        band_hz: tuple[float, float] = (13.0, 30.0),
        rel_tol: float = MCR_TIE_REL_TOL,
        allow_virtual_proxies: bool = False,
    ) -> dict[str, Any]:
        """Compare flanking ring spectra `02` (lvl 1) and `13` (lvl 2)."""
        mid = "busch_central_level_comparison"
        pid = "busch_central_level_bipolar_comparison_v1"
        req_pairs = ("02", "13")
        contacts = MCR_BUSCH_CENTRAL_LEVEL_CONTACTS

        resolved, virt_excl, _ = cls._resolve_pure_pair_inputs(
            pair_inputs,
            freqs_hz=freqs_hz,
            band_hz=band_hz,
            allow_virtual_proxies=allow_virtual_proxies,
        )
        missing = [pk for pk in req_pairs if pk not in resolved]
        if missing:
            reasons = ["missing_ring_pairs"]
            if virt_excl:
                reasons.append("virtual_proxy_excluded")
            return cls._unavail_method_result(
                mid, pid, "missing_inputs", reasons, missing_pairs=missing
            )
        if any(not resolved[pk].get("signal_valid", True) for pk in req_pairs):
            return cls._unavail_method_result(
                mid, pid, "invalid_signal", ["non_finite_or_flatline_signal"]
            )
        raw_scores = {
            "1": float(resolved["02"]["value"]),
            "2": float(resolved["13"]["value"]),
        }
        if max(raw_scores.values()) <= 0.0:
            return cls._unavail_method_result(
                mid, pid, "invalid_signal", ["no_usable_beta_support"]
            )
        rk = cls.compute_tie_aware_ranking(
            raw_scores, contacts, rel_tol=rel_tol
        )
        return {
            "method_id": mid,
            "protocol_id": pid,
            "display_name": "Central-level bipolar comparison (02 vs 13)",
            "output_contacts": list(contacts),
            "assignment_heuristic": (
                "02->1, 13->2 (flanking bipolar ring spectra)"
            ),
            "evidence_class": "app_adaptation",
            "clinical_validation": "not_established",
            "status": "available",
            "reason_codes": [],
            "missing_pairs": [],
            "weights": {"1": {"02": 1.0}, "2": {"13": 1.0}},
            "linear_contributions": {
                "1": {"02": raw_scores["1"]},
                "2": {"13": raw_scores["2"]},
            },
            **rk,
        }

    @classmethod
    def compute_method_agreement(
        cls,
        methods: dict[str, dict[str, Any]],
        eligible_method_ids: Sequence[str],
        contact_universe: Sequence[str],
    ) -> dict[str, Any]:
        """Compute explicit method agreement without score promotion."""
        elig_list = list(eligible_method_ids)
        c_list = list(contact_universe)
        avail_ids: list[str] = []
        excluded: dict[str, dict[str, Any]] = {}
        for mid in elig_list:
            m_obj = methods.get(mid) or {}
            if m_obj.get("status") == "available":
                avail_ids.append(mid)
            else:
                excluded[mid] = {
                    "status": str(m_obj.get("status") or "not_applicable"),
                    "reason_codes": list(m_obj.get("reason_codes") or []),
                    "missing_pairs": list(m_obj.get("missing_pairs") or []),
                }

        unique_votes: dict[str, str] = {}
        abstentions: dict[str, list[str]] = {}
        for mid in avail_ids:
            m_obj = methods[mid]
            u_top = m_obj.get("unique_top_contact")
            if isinstance(u_top, str) and u_top in c_list:
                unique_votes[mid] = u_top
            else:
                abstentions[mid] = list(m_obj.get("top_contacts") or [])

        contact_support = {
            cid: sum(1 for vc in unique_votes.values() if vc == cid)
            for cid in c_list
        }
        level_support: dict[str, int] = {}
        direction_support: dict[str, int] = {}
        for vc in unique_votes.values():
            lvl_k = vc[0]
            level_support[lvl_k] = level_support.get(lvl_k, 0) + 1
            if len(vc) == 2:
                dir_k = vc[1]
                direction_support[dir_k] = direction_support.get(dir_k, 0) + 1

        n_avail = len(avail_ids)
        n_elig = len(elig_list)
        includes_experimental = any(
            (methods.get(mid) or {}).get("evidence_class")
            == "experimental_extension"
            for mid in avail_ids
        )
        exp_sfx = " (incl. Experimental)" if includes_experimental else ""
        agreed_contact: str | None = None
        single_method_contact: str | None = None
        dissenting_votes: dict[str, str] = {}

        if n_avail == 0:
            status = "unavailable"
            label = "Estimate unavailable"
        elif n_avail == 1:
            mid0 = avail_ids[0]
            single_method_contact = unique_votes.get(mid0)
            status = (
                "single_method"
                if single_method_contact is not None
                else "single_method_tied"
            )
            label = (
                "Single-method estimate (Experimental)"
                if includes_experimental
                else "Single-method estimate"
            )
        else:
            best_c: str | None = None
            best_n = 0
            for cid in c_list:
                if contact_support[cid] > best_n:
                    best_n = contact_support[cid]
                    best_c = cid
            if best_c is not None and best_n >= 2 and (best_n * 2 > n_avail):
                agreed_contact = best_c
                dissenting_votes = {
                    mid: vc for mid, vc in unique_votes.items() if vc != best_c
                }
                if best_n == n_avail and n_avail == n_elig:
                    status = "unanimous"
                    label = f"{best_n}/{n_elig} methods agree{exp_sfx}"
                elif best_n == n_avail:
                    status = "available_unanimous"
                    label = (
                        f"{best_n}/{n_avail} available methods agree{exp_sfx}"
                    )
                else:
                    status = "majority"
                    label = f"{best_n}/{n_avail} methods agree{exp_sfx}"
            else:
                status = "no_consensus"
                label = "No contact consensus"
                dissenting_votes = dict(unique_votes)

        exploratory_aggregate: dict[str, Any] | None = None
        if n_avail >= 2:
            mean_rel = {
                cid: float(
                    np.mean(
                        [
                            float(methods[mid]["relative_scores"][cid])
                            for mid in avail_ids
                        ]
                    )
                )
                for cid in c_list
            }
            agg_rk = cls.compute_tie_aware_ranking(mean_rel, c_list)
            exploratory_aggregate = {
                "label": "Exploratory aggregate",
                "included_method_ids": list(avail_ids),
                "includes_experimental": includes_experimental,
                "mean_relative_scores": mean_rel,
                "ranks": agg_rk["ranks"],
                "top_contacts": agg_rk["top_contacts"],
                "unique_top_contact": agg_rk["unique_top_contact"],
            }

        return {
            "eligible_method_ids": elig_list,
            "available_method_ids": avail_ids,
            "includes_experimental": includes_experimental,
            "excluded_methods": excluded,
            "unique_votes": unique_votes,
            "abstentions": abstentions,
            "contact_support": contact_support,
            "level_support": level_support,
            "direction_support": direction_support,
            "dissenting_votes": dissenting_votes,
            "status": status,
            "presentation_label": label,
            "agreed_contact": agreed_contact,
            "single_method_contact": single_method_contact,
            "exploratory_aggregate": exploratory_aggregate,
        }

    @staticmethod
    def _eligible_agreement_methods_for_scope(
        eff_scope: str,
        has_segments: bool = False,
        experimental_extensions_enabled: bool = False,
    ) -> tuple[str, ...]:
        """Return mode-matched agreement method IDs registered for scope."""
        use_dir = eff_scope == "directional_6_seg" or (
            eff_scope != "ring_4" and has_segments
        )
        target_group = "directional_6_seg" if use_dir else "ring_4_comparison"
        priority_map = {
            "behnke": 0,
            "strelow": 1,
            "busch": 2,
            "strelow_ring": 3,
            "muller_ring": 4,
            "behnke_ring_normalized": 5,
        }
        seen_ids: list[str] = []
        for proto in MCR_PROTOCOLS.values():
            mid = str(proto["method_id"])
            in_std = proto.get("agreement_group") == target_group
            in_exp = (
                experimental_extensions_enabled
                and proto.get("experimental_agreement_group") == target_group
            )
            if (in_std or in_exp) and mid not in seen_ids:
                seen_ids.append(mid)
        seen_ids.sort(key=lambda m: (priority_map.get(m, 99), m))
        return tuple(seen_ids)

    @classmethod
    def prepare_monopolar_review_ranking(
        cls,
        td_plot_data: list,
        params: dict | None = None,
        raw_json: dict | None = None,
    ) -> dict[str, Any]:
        """Compute MCR v2 hardware-eligible spatial estimates and agreement."""
        p = dict(params or {})
        if not td_plot_data or not isinstance(td_plot_data, list):
            return {
                "schema_version": MCR_SCHEMA_VERSION,
                "algorithm_version": MCR_ALGORITHM_VERSION,
                "hemispheres": {},
                "params": p,
            }

        experimental_extensions_enabled = bool(
            p.get("experimental_extensions_enabled", False)
        )
        raw_ext_proto = str(
            p.get("selected_extension_protocol_id") or ""
        ).strip()
        raw_method_in = (
            p.get("method") or p.get("projection_method") or "comparison"
        )
        raw_method_norm = str(raw_method_in or "").strip().lower()
        requested_method = resolve_canonical_mcr_method(raw_method_in)
        if experimental_extensions_enabled and raw_ext_proto:
            ext_m = resolve_canonical_mcr_method(raw_ext_proto)
            if ext_m == "unknown_protocol":
                requested_method = "unknown_protocol"
            elif ext_m != "comparison":
                requested_method = ext_m
        selected_extension_protocol_id = (
            "commonsense_behnke_derived_ring3_normalized_v1"
            if requested_method == "behnke_ring_normalized"
            else raw_ext_proto
        )

        explicit_strelow_endpoint = (
            raw_method_norm == "strelow_directional_endpoint_v1"
            or "strelow_variant" in p
        )
        strelow_variant_default = (
            "horizontal_only_2026"
            if raw_method_norm == "strelow_directional_horizontal_2026_v1"
            else "endpoint_all"
        )

        extended_8contact = bool(
            p.get("extended_8contact", False)
            or requested_method == "behnke_8contact"
        )
        raw_anchor = str(p.get("ring_anchor_mode", "off") or "off").lower()
        ring_anchor_enabled = raw_anchor in (
            "auto",
            "ring_anchored",
            "on",
            "anchored",
        )
        ring_anchor_mode = "auto" if ring_anchor_enabled else "off"

        raw_feat_explicit = str(p.get("feature_mode") or "").strip().lower()
        raw_feat = (
            str(
                p.get("feature_mode")
                or p.get("norm_mode")
                or "fooof_periodic_13_30"
            )
            .strip()
            .lower()
        )
        is_unrecognized_feat = bool(
            raw_feat_explicit
            and not any(
                tok in raw_feat_explicit
                for tok in (
                    "fooof",
                    "periodic",
                    "raw",
                    "burst",
                    "complex",
                    "lzc",
                    "35",
                )
            )
        )
        if "raw" in raw_feat:
            feature_mode = "raw_beta"
            feature_definition = "welch_raw_psd_band_mean_uv2_hz"
        elif "burst" in raw_feat:
            feature_mode = "burst_long_pct"
            feature_definition = "hilbert_prolonged_burst_occupancy_pct"
        elif "complex" in raw_feat or "lzc" in raw_feat:
            feature_mode = "complexity_fallback"
            feature_definition = "exploratory_lzc_aperiodic_product"
        elif "35" in raw_feat:
            feature_mode = "fooof_periodic_13_35"
            feature_definition = "fooof_periodic_linear_band_mean_uv2_hz"
        else:
            feature_mode = "fooof_periodic_13_30"
            feature_definition = "fooof_periodic_linear_band_mean_uv2_hz"
        bn_feature_mode = (
            raw_feat_explicit if is_unrecognized_feat else feature_mode
        )

        contact_scope = str(p.get("contact_scope", "auto") or "auto").lower()
        similarity_mode = str(
            p.get("similarity_mode", "inverse_distance") or "inverse_distance"
        ).lower()

        default_band = (13.0, 35.0) if "35" in feature_mode else (13.0, 30.0)
        raw_band = p.get("freq_band")
        beta_band = default_band
        if isinstance(raw_band, (list, tuple)) and len(raw_band) == 2:
            try:
                f_lo = float(raw_band[0])
                f_hi = float(raw_band[1])
                if f_hi > f_lo >= 1.0:
                    beta_band = (f_lo, f_hi)
            except (ValueError, TypeError, OverflowError):
                beta_band = default_band

        min_peak_height = float(p.get("min_peak_height", 0.08) or 0.08)
        percentile_threshold = float(
            p.get("percentile_threshold", 75.0) or 75.0
        )
        prolonged_burst_ms = float(p.get("prolonged_burst_ms", 400.0) or 400.0)
        window_sec = float(p.get("window_sec", 4.0) or 4.0)
        step_sec = float(p.get("step_sec", 1.0) or 1.0)
        distance_exponent = float(p.get("distance_exponent", 2.0) or 2.0)
        exp_decay_rate = float(p.get("exp_decay_rate", 1.0) or 1.0)
        raw_strelow_h = p.get("strelow_horiz_mm")
        strelow_horiz_override = (
            float(raw_strelow_h) if raw_strelow_h is not None else None
        )
        strelow_variant = str(
            p.get("strelow_variant", strelow_variant_default)
            or strelow_variant_default
        ).lower()
        requested_strelow_policy = (
            strelow_variant
            if (
                explicit_strelow_endpoint
                or raw_method_norm == "strelow_directional_horizontal_2026_v1"
            )
            else "auto"
        )
        max_n_peaks = int(p.get("max_n_peaks", 3) or 3)
        aperiodic_mode = str(
            p.get("aperiodic_mode", "fixed") or "fixed"
        ).lower()
        opt_model = str(p.get("opt_model", "default") or "default").lower()
        raw_pw_limits = p.get("peak_width_limits")
        if isinstance(raw_pw_limits, (list, tuple)) and len(raw_pw_limits) == 2:
            peak_width_limits = (
                float(raw_pw_limits[0]),
                float(raw_pw_limits[1]),
            )
        else:
            peak_width_limits = (1.5, 12.0)
        excluded_pairs_raw = p.get("excluded_pairs") or []
        excluded_pairs = {
            str(x).strip().upper() for x in excluded_pairs_raw if str(x).strip()
        }

        user_fooof_hi = p.get("fooof_f_max")
        if user_fooof_hi is not None:
            fooof_hi = float(
                np.clip(
                    float(user_fooof_hi), max(35.0, beta_band[1] + 5.0), 95.0
                )
            )
        else:
            fooof_hi = max(40.0, min(95.0, beta_band[1] + 10.0))

        raw_channel_overrides = p.get("channel_overrides") or {}
        raw_lead_overrides = p.get("lead_model_overrides")
        lead_model_overrides = (
            dict(raw_lead_overrides)
            if isinstance(raw_lead_overrides, dict)
            else None
        )

        def _resolve_channel_override(
            hemi_str: str, pcode: str, disp_pair: str
        ) -> dict[str, Any] | None:
            if (
                not isinstance(raw_channel_overrides, dict)
                or not raw_channel_overrides
            ):
                return None
            for cand_k in (
                f"{hemi_str}:{pcode}",
                f"{hemi_str}:{pcode.upper()}",
                pcode,
                pcode.upper(),
                disp_pair,
            ):
                ovr = raw_channel_overrides.get(cand_k)
                if isinstance(ovr, dict) and ovr.get("enabled", True):
                    return ovr
            return None

        dp_cls = (
            globals().get("DataProcessor")
            or __import__("processor").DataProcessor
        )
        lead_meta = cls._extract_active_clinical_contacts(
            raw_json, lead_model_overrides=lead_model_overrides
        )

        def _parse_dt_sec(dt_str: str) -> float | None:
            if not dt_str:
                return None
            ts = pd.to_datetime(str(dt_str).strip(), utc=True, errors="coerce")
            if pd.isna(ts):
                return None
            return float(ts.timestamp())

        def _resolve_visit_and_stim(
            rec_d: dict[str, Any], ch_d: dict[str, Any]
        ) -> tuple[str, str]:
            sids = (
                ch_d.get("_source_session_ids")
                or rec_d.get("_source_session_ids")
                or []
            )
            sfiles = (
                ch_d.get("_source_files") or rec_d.get("_source_files") or []
            )
            if (
                isinstance(sids, (list, tuple))
                and sids
                and str(sids[0]).strip()
            ):
                visit_k = str(sids[0]).strip()
            elif (
                isinstance(sfiles, (list, tuple))
                and sfiles
                and str(sfiles[0]).strip()
            ):
                visit_k = str(sfiles[0]).strip()
            else:
                visit_k = "default_visit"

            stim_raw = (
                str(ch_d.get("StimStatus") or rec_d.get("StimStatus") or "")
                .strip()
                .upper()
            )
            amp_raw = ch_d.get(
                "TherapyAmplitude_mA", rec_d.get("TherapyAmplitude_mA")
            )
            amp_val = 0.0
            if amp_raw is not None and amp_raw != "":
                try:
                    amp_val = float(amp_raw)
                except (TypeError, ValueError):
                    amp_val = 0.0
            rec_key_u = str(rec_d.get("key", "")).upper().replace("_", "")
            pass_u = str(
                ch_d.get("Pass") or ch_d.get("SurveyPass") or ""
            ).upper()
            is_sense_montage = "SENSEMONTAGE" in pass_u
            if stim_raw == "ON" or (math.isfinite(amp_val) and amp_val > 1e-6):
                stim_k = f"ON_{round(max(0.0, amp_val), 2):.2f}mA"
            elif "CALIBRATION" in rec_key_u and (
                "SECONDPASS" in rec_key_u
                or ("SECOND_PASS" in pass_u and not is_sense_montage)
            ):
                stim_k = "CALIB_ON"
            elif "CALIBRATION" in rec_key_u and "FIRSTPASS" in rec_key_u:
                stim_k = "CALIB_OFF"
            else:
                stim_k = "OFF"
            return visit_k, stim_k

        def _unclamped_psd_on_freqs(
            sig_in: np.ndarray,
            fs_in: float,
            freqs_in: np.ndarray,
            run_bounds: list[tuple[int, int]] | None = None,
        ) -> np.ndarray:
            target_np = max(16, int(round(2.0 * fs_in)))
            if run_bounds is not None and len(run_bounds) > 1:
                nperseg_w = min(
                    max(e_i - s_i for s_i, e_i in run_bounds),
                    target_np,
                )
                noverlap_w = min(int(round(0.5 * nperseg_w)), nperseg_w - 1)
                step_w = max(1, nperseg_w - noverlap_w)
                nfft_w = max(nperseg_w, int(round(2.0 * fs_in)))
                elig_r = [
                    sig_in[s_i:e_i] - float(np.mean(sig_in[s_i:e_i]))
                    for s_i, e_i in run_bounds
                    if (e_i - s_i) >= nperseg_w
                ]
                all_w = np.concatenate(
                    [
                        np.lib.stride_tricks.sliding_window_view(
                            r_v, nperseg_w
                        )[::step_w]
                        for r_v in elig_r
                    ],
                    axis=0,
                )
                w_f, p_fr = welch(
                    all_w,
                    fs=float(fs_in),
                    window="hann",
                    nperseg=nperseg_w,
                    noverlap=0,
                    nfft=nfft_w,
                    detrend="constant",
                    scaling="density",
                    axis=-1,
                )
                n_fr = int(p_fr.shape[0])
                h_n = (n_fr - 1) // 2
                idx_b = np.arange(1, h_n + 1, dtype=np.float64)
                m_bias = 1.0 + float(
                    np.sum(1.0 / (2.0 * idx_b + 1.0) - 1.0 / (2.0 * idx_b))
                )
                w_p = np.median(p_fr, axis=0) / m_bias
            else:
                sig_w = sig_in - float(np.mean(sig_in))
                nperseg_w = min(sig_w.size, target_np)
                noverlap_w = min(int(round(0.5 * nperseg_w)), nperseg_w - 1)
                nfft_w = max(nperseg_w, int(round(2.0 * fs_in)))
                avg_w = (
                    "median" if sig_w.size >= int(1.5 * nperseg_w) else "mean"
                )
                w_f, w_p = welch(
                    sig_w,
                    fs=float(fs_in),
                    window="hann",
                    nperseg=nperseg_w,
                    noverlap=noverlap_w,
                    nfft=nfft_w,
                    scaling="density",
                    average=avg_w,
                )
            w_f_arr = np.asarray(w_f, dtype=np.float64)
            w_p_arr = np.maximum(0.0, np.asarray(w_p, dtype=np.float64))
            return np.interp(freqs_in, w_f_arr, w_p_arr)

        def _eval_win_slice(
            seg_w: np.ndarray,
            fs_w: float,
            freqs_w: np.ndarray,
            fit_ok_w: bool,
            fooof_hi_w: float,
            max_pks_w: int,
            min_pk_w: float,
            ap_mode_w: str,
            opt_mod_w: str,
            w_wall_s: float,
            w_wall_exact_s: float,
        ) -> dict[str, Any]:
            win_b_m = (freqs_w >= beta_band[0]) & (freqs_w <= beta_band[1])
            w_raw_sp = (
                _unclamped_psd_on_freqs(seg_w, fs_w, freqs_w)
                if (
                    fit_ok_w
                    and freqs_w.size > 0
                    and seg_w.size >= 64
                    and np.all(np.isfinite(seg_w))
                    and float(np.ptp(seg_w)) > 1e-12
                )
                else np.array([], dtype=np.float64)
            )
            w_raw_b = (
                float(np.mean(w_raw_sp[win_b_m]))
                if (w_raw_sp.size == freqs_w.size and np.any(win_b_m))
                else 0.0
            )
            w_sig_ok = bool(w_raw_b > 1e-15)
            w_cached = (
                cls._get_cached_beta_analysis(
                    seg_w,
                    sample_rate=fs_w,
                    f_range=(1.0, fooof_hi_w),
                    percentile_threshold=percentile_threshold,
                    min_burst_ms=100.0,
                    window_sec=window_sec,
                    step_sec=step_sec,
                    max_n_peaks=max_pks_w,
                    min_peak_height=min_pk_w,
                    peak_width_limits=peak_width_limits,
                    proximity_threshold=2.0,
                    aperiodic_mode=ap_mode_w,
                    opt_model=opt_mod_w,
                    target_band=beta_band,
                    prolonged_burst_ms=prolonged_burst_ms,
                )
                if (w_sig_ok and seg_w.size >= max(64, int(float(fs_w) * 1.5)))
                else None
            )
            w_fooof = (
                (w_cached.get("fooof_global") or {})
                if isinstance(w_cached, dict)
                else {}
            )
            w_f_arr = np.asarray(w_fooof.get("freqs", []), dtype=np.float64)
            w_ap_arr = np.asarray(
                w_fooof.get("aperiodic_curve", []), dtype=np.float64
            )
            w_pk_arr = np.asarray(
                w_fooof.get("peaks_curve", []), dtype=np.float64
            )
            w_per_sp = (10.0**w_ap_arr) * np.expm1(
                math.log(10.0) * np.maximum(0.0, w_pk_arr)
            )
            w_bm = (w_f_arr >= beta_band[0]) & (w_f_arr <= beta_band[1])
            w_per_b = float(np.mean(w_per_sp[w_bm])) if np.any(w_bm) else 0.0
            w_b_list = (
                (w_cached.get("bursts") or ())
                if isinstance(w_cached, dict)
                else ()
            )
            w_b_durs = np.asarray(
                [float(b.get("duration_ms", 0.0)) for b in w_b_list],
                dtype=np.float64,
            )
            w_long_ms = float(np.sum(w_b_durs[w_b_durs >= prolonged_burst_ms]))
            w_burst_pct = float(
                100.0 * w_long_ms / max(1.0, float(seg_w.size / fs_w) * 1000.0)
            )
            w_lzc_raw = (
                cls._compute_lempel_ziv_complexity(seg_w) if w_sig_ok else 1.0
            )
            w_exp_raw = w_fooof.get("exponent")
            return {
                "valid": w_sig_ok,
                "wall_start_s": w_wall_s,
                "wall_start_exact_s": w_wall_exact_s,
                "raw_beta": w_raw_b,
                "periodic_beta": w_per_b,
                "burst_long_pct": w_burst_pct,
                "lzc": float(w_lzc_raw),
                "aperiodic_exponent": float(w_exp_raw or 0.0),
            }

        # Collect physical and virtual candidate channels grouped by
        # (hemisphere, visit_key, stim_state) prior to permutation-invariant
        # <= 1200 s session clustering and canonical pair deduplication.
        raw_hemi_items: dict[str, list[dict[str, Any]]] = {
            "Left": [],
            "Right": [],
        }
        for rec_idx, rec in enumerate(td_plot_data):
            if not isinstance(rec, dict):
                continue
            rec_key = str(rec.get("key", ""))
            for ch_name, ch_obj in rec.items():
                if ch_name == "key" or not isinstance(ch_obj, dict):
                    continue
                seq = ch_obj.get("TimeDomainData")
                if seq is None:
                    continue
                fs = cls.safe_sample_rate_hz(
                    ch_obj.get("SampleRateInHz"), default=250.0
                )

                base_ch = str(ch_obj.get("BaseChannel") or ch_name)
                parsed = cls._parse_bipolar_channel_contacts(base_ch)
                if not parsed.get("valid"):
                    parsed = cls._parse_bipolar_channel_contacts(ch_name)
                if not parsed.get("valid"):
                    continue

                hemi = parsed["hemisphere"]
                pair_code = parsed["pair_code"]
                is_virtual = bool(
                    parsed["is_virtual"] or ch_obj.get("is_virtual", False)
                )
                disp_pair = parsed["display_pair"]
                if is_virtual and "(Virt)" not in disp_pair:
                    disp_pair = f"{disp_pair} (Virt)"
                if (
                    pair_code.upper() in excluded_pairs
                    or disp_pair.upper() in excluded_pairs
                ):
                    continue

                arr = cls.safe_float_signal_array(seq)
                concat_gaps = bool(ch_obj.get("ConcatenateGaps", False))
                origin_wall_s = (
                    0.0
                    if concat_gaps
                    else float(ch_obj.get("FirstSampleWallSec", 0.0) or 0.0)
                )
                seg_info = cls.compute_timedomain_segments_and_gaps(ch_obj)
                seg_list = seg_info["segments"]
                gap_list = seg_info["gaps"]
                obs_runs: list[tuple[int, int, float]] = (
                    [(0, int(arr.size), 0.0)]
                    if concat_gaps
                    else (
                        [
                            (
                                min(int(s_d["sample_start"]), int(arr.size)),
                                min(int(s_d["sample_end"]), int(arr.size)),
                                origin_wall_s
                                + float(s_d["wall_start_exact_s"]),
                            )
                            for s_d in seg_list
                        ]
                        if seg_list
                        else [(0, int(arr.size), origin_wall_s)]
                    )
                )
                dur_sec = float(arr.size / fs) if fs > 0.0 else 0.0
                max_seg_samples = max(
                    (s_b - s_a for s_a, s_b, _ in obs_runs), default=0
                )
                finite_all = bool(
                    arr.size >= 64
                    and max_seg_samples >= 64
                    and np.all(np.isfinite(arr))
                )
                non_flat = bool(finite_all and float(np.ptp(arr)) > 1e-15)

                ch_ovr = _resolve_channel_override(hemi, pair_code, disp_pair)
                if ch_ovr is not None:
                    ch_ap_mode = str(
                        ch_ovr.get("aperiodic_mode", aperiodic_mode)
                        or aperiodic_mode
                    ).lower()
                    ch_opt_model = str(
                        ch_ovr.get("opt_model", opt_model) or opt_model
                    ).lower()
                    ch_min_pk = float(
                        ch_ovr.get("min_peak_height", min_peak_height)
                        or min_peak_height
                    )
                    ch_max_pks = int(
                        ch_ovr.get("max_n_peaks", max_n_peaks) or max_n_peaks
                    )
                    raw_ch_fmax = ch_ovr.get("fooof_f_max")
                    ch_fooof_hi = (
                        float(
                            np.clip(
                                float(raw_ch_fmax),
                                max(35.0, beta_band[1] + 5.0),
                                95.0,
                            )
                        )
                        if raw_ch_fmax is not None
                        else fooof_hi
                    )
                    has_custom_override = True
                    ap_tag = "Knee" if ch_ap_mode == "knee" else "Fixed"
                    opt_tag = "BIC" if ch_opt_model == "bic" else "Greedy"
                    fit_config_str = (
                        f"[Custom Fit] {ap_tag} · {opt_tag} · "
                        f"h≥{ch_min_pk:.2f} · f≤{ch_fooof_hi:.0f}Hz · "
                        f"max={ch_max_pks}"
                    )
                else:
                    ch_ap_mode = aperiodic_mode
                    ch_opt_model = opt_model
                    ch_min_pk = min_peak_height
                    ch_max_pks = max_n_peaks
                    ch_fooof_hi = fooof_hi
                    has_custom_override = False
                    ap_tag = "Knee" if ch_ap_mode == "knee" else "Fixed"
                    opt_tag = "BIC" if ch_opt_model == "bic" else "Greedy"
                    fit_config_str = f"Global ({ap_tag} · {opt_tag})"

                hw_art = str(
                    ch_obj.get("HardwareArtifactStatus")
                    or ch_obj.get("SQCFlag")
                    or ""
                ).strip()
                hw_art_up = hw_art.upper()
                is_clean_sqc = (
                    (not hw_art_up)
                    or ("NOT_PRESENT" in hw_art_up)
                    or (
                        hw_art_up
                        in ("OK", "NONE", "SQC_OK", "GOOD", "FALSE", "0")
                    )
                )
                has_sqc_err = not is_clean_sqc
                has_imp_fail = (
                    ("IMPEDANCE" in hw_art_up)
                    or ("OPEN" in hw_art_up)
                    or ("SHORT" in hw_art_up)
                )

                cached: dict[str, Any] = (
                    cls._get_cached_beta_analysis(
                        arr,
                        sample_rate=fs,
                        f_range=(1.0, ch_fooof_hi),
                        percentile_threshold=percentile_threshold,
                        min_burst_ms=100.0,
                        window_sec=window_sec,
                        step_sec=step_sec,
                        max_n_peaks=ch_max_pks,
                        min_peak_height=ch_min_pk,
                        peak_width_limits=peak_width_limits,
                        proximity_threshold=2.0,
                        aperiodic_mode=ch_ap_mode,
                        opt_model=ch_opt_model,
                        target_band=beta_band,
                        prolonged_burst_ms=prolonged_burst_ms,
                        segments=None if concat_gaps else seg_list,
                        gaps=None if concat_gaps else gap_list,
                        concatenate_across_gaps=concat_gaps,
                    )
                    if non_flat
                    else {"success": False}
                )
                fit_ok = bool(
                    non_flat
                    and isinstance(cached, dict)
                    and cached.get("success")
                )
                fooof_res: dict[str, Any] = (
                    cached.get("fooof_global", {}) if fit_ok else {}
                )
                beta_peak_info: dict[str, Any] = (
                    cached.get("beta_peak", {}) if fit_ok else {}
                )

                freqs = np.asarray(fooof_res.get("freqs", []), dtype=np.float64)
                ap_log10 = np.asarray(
                    fooof_res.get("aperiodic_curve", []), dtype=np.float64
                )
                model_log10 = np.asarray(
                    fooof_res.get("modeled_log", []), dtype=np.float64
                )
                peaks_log10 = np.asarray(
                    fooof_res.get("peaks_curve", []), dtype=np.float64
                )

                # Compute unclamped Welch PSD on the exact FOOOF frequency grid
                # so positive signal scaling preserves exact PSD * k^2 without
                # hitting the 1e-12 log-fit floor or spanning packet gaps.
                unclamped_psd = (
                    _unclamped_psd_on_freqs(
                        arr,
                        fs,
                        freqs,
                        run_bounds=[(s_a, s_b) for s_a, s_b, _ in obs_runs],
                    )
                    if (non_flat and freqs.size > 0)
                    else np.array([], dtype=np.float64)
                )

                if (
                    fit_ok
                    and freqs.size > 0
                    and model_log10.size == freqs.size
                    and ap_log10.size == freqs.size
                ):
                    b_mask = (freqs >= beta_band[0]) & (freqs <= beta_band[1])
                    peaks_pos = np.maximum(
                        0.0,
                        peaks_log10
                        if peaks_log10.size == freqs.size
                        else (model_log10 - ap_log10),
                    )
                    periodic_lin_spec = (10.0**ap_log10) * np.expm1(
                        math.log(10.0) * peaks_pos
                    )
                    periodic_db_spec = 10.0 * peaks_pos
                    raw_lin_spec = unclamped_psd
                    raw_log10_spec = np.log10(np.maximum(raw_lin_spec, 1e-16))
                    fooof_periodic_beta_lin = (
                        float(np.mean(periodic_lin_spec[b_mask]))
                        if np.any(b_mask)
                        else 0.0
                    )
                    fooof_periodic_beta_db = (
                        float(np.mean(periodic_db_spec[b_mask]))
                        if np.any(b_mask)
                        else 0.0
                    )
                    raw_beta_lin = (
                        float(np.mean(raw_lin_spec[b_mask]))
                        if np.any(b_mask)
                        else 0.0
                    )
                else:
                    periodic_lin_spec = np.array([], dtype=float)
                    raw_lin_spec = np.array([], dtype=float)
                    periodic_db_spec = np.array([], dtype=float)
                    raw_log10_spec = np.array([], dtype=float)
                    fooof_periodic_beta_lin = 0.0
                    fooof_periodic_beta_db = 0.0
                    raw_beta_lin = 0.0

                is_fallback_pk = bool(beta_peak_info.get("is_fallback", True))
                raw_pw_db = beta_peak_info.get("pw_db")
                beta_pw = (
                    0.0
                    if is_fallback_pk
                    else float(0.0 if raw_pw_db is None else raw_pw_db)
                )
                raw_cf_hz = beta_peak_info.get("cf")
                beta_cf = (
                    float("nan")
                    if is_fallback_pk
                    else float(float("nan") if raw_cf_hz is None else raw_cf_hz)
                )
                ap_exp = fooof_res.get("exponent")
                ap_off = fooof_res.get("offset")
                ap_knee = fooof_res.get("knee", 0.0)
                r_sq = fooof_res.get("r2")
                mae_val = fooof_res.get("mae", 0.0)
                bic_val = fooof_res.get("bic", 0.0)
                bic_null_val = fooof_res.get("bic_null", 0.0)
                bf_val = fooof_res.get("bayes_factor", 1.0)
                fitted_peaks_list = fooof_res.get("peaks", []) or []

                bursts_list: list[dict[str, Any]] = (
                    cached.get("bursts", []) if fit_ok else []
                )
                dur_total_ms = max(1.0, dur_sec * 1000.0)
                long_burst_ms = sum(
                    dur_b
                    for b in bursts_list
                    if (
                        dur_b := float(
                            0.0
                            if (raw_dur_b := b.get("duration_ms")) is None
                            else raw_dur_b
                        )
                    )
                    >= prolonged_burst_ms
                )
                burst_long_pct = float(100.0 * long_burst_ms / dur_total_ms)
                raw_brate = cached.get("burst_rate_per_min") if fit_ok else 0.0
                burst_rate = float(0.0 if raw_brate is None else raw_brate)
                mean_burst_ms = float(
                    (cached.get("mean_duration_ms", 0.0) if fit_ok else 0.0)
                    or 0.0
                )
                lzc_val = (
                    (
                        sum(
                            cls._compute_lempel_ziv_complexity(arr[s_a:s_b])
                            * float(s_b - s_a)
                            for s_a, s_b, _ in obs_runs
                        )
                        / float(sum(s_b - s_a for s_a, s_b, _ in obs_runs))
                        if len(obs_runs) > 1
                        else cls._compute_lempel_ziv_complexity(arr)
                    )
                    if non_flat
                    else float("nan")
                )

                win_len = max(16, int(round(window_sec * fs)))
                step_len = max(1, int(round(step_sec * fs)))
                win_starts = [
                    (
                        w_s,
                        round(w_t0 + float(w_s - s_a) / fs, 3),
                        w_t0 + float(w_s - s_a) / fs,
                    )
                    for s_a, s_b, w_t0 in obs_runs
                    for w_s in range(s_a, s_b - win_len + 1, step_len)
                ]
                max_full_wins = len(win_starts)
                win_pw = np.asarray(
                    cached.get("trend_pw", []) if fit_ok else [], dtype=float
                )
                if max_full_wins < win_pw.size:
                    win_pw = win_pw[:max_full_wins]
                win_pw_clean = np.where(
                    np.isfinite(win_pw) & (win_pw > 0), win_pw, 0.0
                )
                win_records: list[dict[str, Any]] = [
                    _eval_win_slice(
                        arr[w_s : w_s + win_len],
                        fs,
                        freqs,
                        fit_ok,
                        ch_fooof_hi,
                        ch_max_pks,
                        ch_min_pk,
                        ch_ap_mode,
                        ch_opt_model,
                        w_wall,
                        w_wall_exact,
                    )
                    for w_s, w_wall, w_wall_exact in win_starts
                ]

                pass_dt = str(ch_obj.get("FirstPacketDateTime") or "").strip()
                survey_pass = str(
                    ch_obj.get("SurveyPass")
                    or ch_obj.get("Pass")
                    or rec.get("Pass")
                    or ""
                ).strip()
                visit_k, stim_k = _resolve_visit_and_stim(rec, ch_obj)

                r2_clean = (
                    float(r_sq)
                    if (r_sq is not None and np.isfinite(r_sq))
                    else 0.0
                )
                exp_clean = (
                    float(ap_exp)
                    if (ap_exp is not None and np.isfinite(ap_exp))
                    else 0.0
                )
                low_r2 = bool(fit_ok and r2_clean < 0.82)
                bad_slope = bool(
                    fit_ok and (exp_clean <= 0.08 or exp_clean > 3.8)
                )
                needs_refit = bool(
                    (not fit_ok or low_r2 or bad_slope or has_imp_fail)
                    and not has_custom_override
                )
                if not fit_ok:
                    fit_diagnosis = (
                        "[Invalid] Flatline, NaN/Inf, or <64-sample signal"
                    )
                elif has_imp_fail:
                    fit_diagnosis = (
                        f"[Alert] Hardware Impedance Failure ({hw_art}) — "
                        "Exclude Pair in Step 2"
                    )
                elif has_custom_override:
                    fit_diagnosis = f"✓ Custom Fit Applied (R²={r2_clean:.2f})"
                elif has_sqc_err:
                    fit_diagnosis = (
                        f"✓ Good Fit (R²={r2_clean:.2f}) · "
                        f"Tablet Note: {hw_art}"
                    )
                elif low_r2:
                    fit_diagnosis = (
                        f"[Review] Low Fit R² ({r2_clean:.2f} < 0.82) — "
                        "Refit in Step 1C"
                    )
                elif bad_slope:
                    fit_diagnosis = (
                        f"[Review] Unusual 1/f Slope (χ={exp_clean:.2f}) — "
                        "Check in Step 1C"
                    )
                else:
                    fit_diagnosis = f"✓ Good Fit (R²={r2_clean:.2f})"

                ch_entry: dict[str, Any] = {
                    "channel_key": ch_name,
                    "base_channel": base_ch,
                    "pair_code": pair_code,
                    "display_pair": disp_pair,
                    "c1": parsed["c1"],
                    "c2": parsed["c2"],
                    "is_segment": parsed["is_segment"],
                    "is_ring": parsed["is_ring"],
                    "is_virtual": is_virtual,
                    "signal_valid": fit_ok,
                    "sqc_clean": is_clean_sqc and not has_imp_fail,
                    "duration_sec": dur_sec,
                    "dt": pass_dt,
                    "visit_key": visit_k,
                    "stim_state": stim_k,
                    "rec_idx": rec_idx,
                    "rec_key": rec_key,
                    "flipped_polarity": parsed.get("flipped_polarity", False),
                    "fooof_periodic_beta_lin": fooof_periodic_beta_lin,
                    "fooof_periodic_beta_db": fooof_periodic_beta_db,
                    "fooof_beta_pw": (
                        float(beta_pw)
                        if (beta_pw is not None and np.isfinite(beta_pw))
                        else 0.0
                    ),
                    "fooof_beta_cf": (
                        float(beta_cf)
                        if (beta_cf is not None and np.isfinite(beta_cf))
                        else float("nan")
                    ),
                    "raw_beta_lin": raw_beta_lin,
                    "aperiodic_offset": (
                        float(ap_off)
                        if (ap_off is not None and np.isfinite(ap_off))
                        else 0.0
                    ),
                    "aperiodic_exponent": exp_clean,
                    "aperiodic_knee": (
                        float(ap_knee)
                        if (ap_knee is not None and np.isfinite(ap_knee))
                        else 0.0
                    ),
                    "r_squared": r2_clean,
                    "mae": (
                        float(mae_val)
                        if (mae_val is not None and np.isfinite(mae_val))
                        else 0.0
                    ),
                    "bic": (
                        float(bic_val)
                        if (bic_val is not None and np.isfinite(bic_val))
                        else 0.0
                    ),
                    "bic_null": (
                        float(bic_null_val)
                        if (
                            bic_null_val is not None
                            and np.isfinite(bic_null_val)
                        )
                        else 0.0
                    ),
                    "bayes_factor": (
                        float(bf_val)
                        if (bf_val is not None and np.isfinite(bf_val))
                        else 1.0
                    ),
                    "peaks_list": fitted_peaks_list,
                    "burst_long_pct": burst_long_pct,
                    "burst_rate": burst_rate,
                    "mean_burst_ms": mean_burst_ms,
                    "lzc": float(lzc_val) if np.isfinite(lzc_val) else 1.0,
                    "window_beta_pw": win_pw_clean,
                    "window_records": win_records,
                    "window_by_wall": {
                        wr["wall_start_s"]: wr for wr in win_records
                    },
                    "obs_runs": obs_runs,
                    "max_full_windows": max_full_wins,
                    "pass_dt": pass_dt,
                    "survey_pass": survey_pass,
                    "hw_artifact": hw_art,
                    "has_custom_override": has_custom_override,
                    "needs_refit": needs_refit,
                    "fit_diagnosis": fit_diagnosis,
                    "fit_config_str": fit_config_str,
                    "ch_aperiodic_mode": ch_ap_mode,
                    "ch_opt_model": ch_opt_model,
                    "ch_min_peak_height": ch_min_pk,
                    "ch_fooof_f_max": ch_fooof_hi,
                    "ch_max_n_peaks": ch_max_pks,
                    "signal": arr,
                    "periodic_lin_spec": periodic_lin_spec,
                    "raw_lin_spec": raw_lin_spec,
                    "freqs_arr": freqs,
                    "fs": fs,
                    "freqs": freqs.tolist() if freqs.size > 0 else [],
                    "periodic_db_spec": (
                        periodic_db_spec.tolist()
                        if periodic_db_spec.size > 0
                        else []
                    ),
                    "raw_log10_spec": (
                        raw_log10_spec.tolist()
                        if raw_log10_spec.size > 0
                        else []
                    ),
                    "ap_log10_spec": (
                        ap_log10.tolist() if ap_log10.size > 0 else []
                    ),
                    "modeled_log10_spec": (
                        model_log10.tolist() if model_log10.size > 0 else []
                    ),
                    "t_sec": _parse_dt_sec(pass_dt),
                }
                raw_hemi_items[hemi].append(ch_entry)

        # Partition each hemisphere into deterministic, permutation-invariant
        # sessions separated by (visit_key, stim_state) and <= 1200 s gaps,
        # deduplicating repeated/reversed acquisitions per pair via
        # select_canonical_pair_acquisition.
        hemi_sessions: dict[str, list[dict[str, Any]]] = {
            "Left": [],
            "Right": [],
        }
        for hemi_k in ("Left", "Right"):
            by_ctx: dict[tuple[str, str], list[dict[str, Any]]] = {}
            for item in raw_hemi_items[hemi_k]:
                ctx_key = (item["visit_key"], item["stim_state"])
                by_ctx.setdefault(ctx_key, []).append(item)

            for (v_key, st_key), ctx_items in sorted(by_ctx.items()):
                ordered = sorted(
                    ctx_items,
                    key=lambda x: (
                        x["t_sec"] is None,
                        float(x["t_sec"] or 0.0),
                        str(x["pair_code"]),
                        str(x["channel_key"]),
                    ),
                )
                clusters: list[list[dict[str, Any]]] = []
                for it in ordered:
                    t_v = it["t_sec"]
                    if not clusters:
                        clusters.append([it])
                        continue
                    prev_ts = [
                        c["t_sec"]
                        for c in clusters[-1]
                        if c["t_sec"] is not None
                    ]
                    if (
                        t_v is None
                        or not prev_ts
                        or (t_v - max(prev_ts)) <= 1200.0
                    ):
                        clusters[-1].append(it)
                    else:
                        clusters.append([it])

                for cl_items in clusters:
                    by_pair: dict[str, list[dict[str, Any]]] = {}
                    for it in cl_items:
                        by_pair.setdefault(it["pair_code"], []).append(it)
                    dedup_chs: dict[str, dict[str, Any]] = {}
                    virt_only_pairs: list[str] = []
                    for pcode in sorted(by_pair.keys()):
                        sel, _ = cls.select_canonical_pair_acquisition(
                            by_pair[pcode], allow_virtual_proxies=False
                        )
                        if sel is not None:
                            dedup_chs[pcode] = sel
                        else:
                            virt_sel, _ = cls.select_canonical_pair_acquisition(
                                by_pair[pcode], allow_virtual_proxies=True
                            )
                            dedup_chs[pcode] = virt_sel  # type: ignore[assignment]
                            virt_only_pairs.append(pcode)
                    dts = sorted(
                        c["pass_dt"] for c in cl_items if c.get("pass_dt")
                    )
                    hemi_sessions[hemi_k].append(
                        {
                            "session_idx": len(hemi_sessions[hemi_k]) + 1,
                            "visit_key": v_key,
                            "stim_state": st_key,
                            "first_dt": dts[0] if dts else "",
                            "channels": dedup_chs,
                            "virt_only_pairs": virt_only_pairs,
                            "n_physical": sum(
                                1
                                for v in dedup_chs.values()
                                if not v.get("is_virtual", False)
                            ),
                        }
                    )

        def _get_scalar_feature(ch_info: dict[str, Any], f_mode: str) -> float:
            if f_mode == "burst_long_pct":
                return max(0.0, float(ch_info["burst_long_pct"]))
            lzc_inv = max(0.05, 1.35 - float(ch_info["lzc"]))
            ap_pos = max(0.1, float(ch_info["aperiodic_exponent"]))
            return float(lzc_inv * ap_pos)

        def _evaluate_hemisphere_channel_map(
            hemi: str,
            ch_map: dict[str, dict[str, Any]],
            *,
            session_label: str = "",
            visit_key: str = "default_visit",
            stim_state: str = "OFF",
            scope_override: str | None = None,
            precomputed_network: dict[str, Any] | None = None,
        ) -> dict[str, Any]:
            h_meta = dict(lead_meta.get(hemi, {}))
            lead_type = str(h_meta.get("lead_type", "unknown"))
            geometry_source = str(h_meta.get("geometry_source", "unresolved"))
            lead_code = str(h_meta.get("lead_code", "") or "")
            lead_model_lbl = str(
                h_meta.get("model", "Unresolved Lead Model")
                or "Unresolved Lead Model"
            )
            d_mm = float(h_meta.get("d_mm", 2.0))
            r_mm = 0.65

            phys_map = {
                pc: v
                for pc, v in ch_map.items()
                if not v.get("is_virtual", False)
            }
            has_segments = any(v["is_segment"] for v in phys_map.values())
            has_rings = any(v["is_ring"] for v in phys_map.values())

            # Detect contradictory lead/channel metadata (e.g. 4-ring 3389
            # paired with segmented 1A-1B recordings).
            if lead_type == "ring_4" and has_segments:
                lead_type = "conflicting"
                geometry_source = "conflicting_metadata"
                lead_code = ""

            if has_rings and has_segments:
                recording_montage = "ring_and_segment"
            elif has_segments:
                recording_montage = "segment_only"
            elif has_rings:
                recording_montage = "ring_only"
            else:
                recording_montage = "virtual_or_empty"

            scope_req = (
                str(scope_override or contact_scope or "auto").strip().lower()
            )
            if lead_type == "unknown":
                eff_scope = "unresolved"
                contacts = (
                    list(MCR_DIR_6SEG_CONTACTS)
                    if has_segments
                    else list(MCR_RING_4_CONTACTS)
                )
                view_title = "Lead model required"
                view_mode_key = "lead_model_required"
            elif lead_type == "conflicting":
                eff_scope = "unresolved"
                contacts = (
                    list(MCR_DIR_6SEG_CONTACTS)
                    if has_segments
                    else list(MCR_RING_4_CONTACTS)
                )
                view_title = "Conflicting lead metadata"
                view_mode_key = "conflicting_lead_metadata"
            elif lead_type == "ring_4":
                eff_scope = "ring_4"
                contacts = list(MCR_RING_4_CONTACTS)
                view_title = "Ring-contact ranking"
                view_mode_key = "ring_contact_ranking"
            elif (
                scope_req == "rings_only"
                or not has_segments
                or (
                    (
                        requested_method in ("strelow_ring", "muller_ring")
                        or (
                            requested_method == "behnke_ring_normalized"
                            and experimental_extensions_enabled
                        )
                    )
                    and scope_req != "segments_only"
                )
            ):
                eff_scope = "ring_4"
                contacts = list(MCR_RING_4_CONTACTS)
                view_title = "Ring-mode level estimate on a directional lead"
                view_mode_key = "ring_mode_on_directional_lead"
            else:
                eff_scope = "directional_6_seg"
                contacts = list(MCR_DIR_6SEG_CONTACTS)
                view_title = "Directional contact ranking"
                view_mode_key = "directional_method_agreement"

            target_str = str(h_meta.get("target", "") or "")
            diag_str = str(h_meta.get("diagnosis", "") or "")
            tgt_up = target_str.upper()
            diag_up = diag_str.upper()
            non_pd_target = bool(
                tgt_up
                and tgt_up
                not in (
                    "STN",
                    "GPI",
                    "SUBTHALAMIC NUCLEUS",
                    "GLOBUS PALLIDUS INTERNA",
                )
            )
            non_pd_diag = bool(
                diag_up
                and "PARKINSON" not in diag_up
                and diag_up not in ("PD", "IDIOPATHICPD")
            )
            wide_lead = bool(
                lead_code == "3391" or h_meta.get("is_wide_span_lead", False)
            )
            requires_caution = bool(wide_lead or non_pd_target or non_pd_diag)
            indication_context = {
                "target": target_str or "Unspecified",
                "diagnosis": diag_str or "Unspecified",
                "lead_code": lead_code,
                "validated_reference_context": "PD_STN_GPi_beta_directional",
                "requires_indication_caution": requires_caution,
                "caution_reason_code": (
                    "wide_span_or_non_pd_indication" if requires_caution else ""
                ),
            }

            any_beta_peak = any(
                v.get("signal_valid", False)
                and (
                    v["fooof_beta_pw"] > 0.05
                    or v["fooof_periodic_beta_lin"] > 1e-9
                )
                for v in phys_map.values()
            )
            is_periodic_mode = "fooof_periodic" in feature_mode
            is_spectral_mode = feature_mode in (
                "fooof_periodic_13_30",
                "fooof_periodic_13_35",
                "raw_beta",
            )
            spec_field = (
                "periodic_lin_spec"
                if is_periodic_mode
                else ("raw_lin_spec" if feature_mode == "raw_beta" else "")
            )

            # Build pure-estimator input dict preserving virtual flags and
            # invalid-signal markers without zero imputation.
            pure_linear_in: dict[str, dict[str, Any]] = {}
            pure_spec_in: dict[str, dict[str, Any]] = {}
            for pc, ch_v in ch_map.items():
                if ch_v.get("is_virtual", False):
                    pure_linear_in[pc] = {"value": 0.0, "is_virtual": True}
                    pure_spec_in[pc] = {"value": 0.0, "is_virtual": True}
                    continue
                if not ch_v.get("signal_valid", True):
                    pure_linear_in[pc] = {
                        "value": float("nan"),
                        "is_virtual": False,
                        "signal_valid": False,
                    }
                    pure_spec_in[pc] = {
                        "spectrum": np.array([float("nan")]),
                        "freqs": np.array([20.0]),
                        "is_virtual": False,
                        "signal_valid": False,
                    }
                    continue
                if is_periodic_mode and not any_beta_peak:
                    pure_linear_in[pc] = {
                        "value": 0.0,
                        "is_virtual": False,
                        "signal_valid": True,
                    }
                    pure_spec_in[pc] = {
                        "spectrum": np.zeros_like(ch_v["freqs_arr"]),
                        "freqs": ch_v["freqs_arr"],
                        "is_virtual": False,
                        "signal_valid": True,
                    }
                elif is_spectral_mode:
                    sp_arr = ch_v[spec_field]
                    pure_linear_in[pc] = {
                        "spectrum": sp_arr,
                        "freqs": ch_v["freqs_arr"],
                        "is_virtual": False,
                        "signal_valid": True,
                    }
                    pure_spec_in[pc] = {
                        "spectrum": sp_arr,
                        "freqs": ch_v["freqs_arr"],
                        "is_virtual": False,
                        "signal_valid": True,
                    }
                else:
                    sc_val = _get_scalar_feature(ch_v, feature_mode)
                    pure_linear_in[pc] = {
                        "value": sc_val,
                        "is_virtual": False,
                        "signal_valid": math.isfinite(sc_val),
                    }
                    pure_spec_in[pc] = {
                        "value": sc_val,
                        "is_virtual": False,
                        "signal_valid": math.isfinite(sc_val),
                    }

            if lead_type in ("unknown", "conflicting"):
                g_reason = (
                    "unresolved_lead_geometry"
                    if lead_type == "unknown"
                    else "conflicting_lead_metadata"
                )
                st_pid = (
                    "strelow_directional_horizontal_2026_v1"
                    if strelow_variant == "horizontal_only_2026"
                    else "strelow_directional_endpoint_v1"
                )
                methods: dict[str, dict[str, Any]] = {
                    "strelow_ring": cls._unavail_method_result(
                        "strelow_ring",
                        "strelow_derived_ring_v1",
                        "unsupported_protocol",
                        [g_reason],
                    ),
                    "muller_ring": cls._unavail_method_result(
                        "muller_ring",
                        "muller_pattern_based_ring_v1",
                        "unsupported_protocol",
                        [g_reason],
                    ),
                    "behnke": cls._unavail_method_result(
                        "behnke",
                        "behnke_directional_6seg_inv_sq_v1",
                        "unsupported_protocol",
                        [g_reason],
                    ),
                    "strelow": cls._unavail_method_result(
                        "strelow",
                        st_pid,
                        "unsupported_protocol",
                        [g_reason],
                    ),
                    "busch": cls._unavail_method_result(
                        "busch",
                        "busch_directional_freq_ratio_v1",
                        "unsupported_protocol",
                        [g_reason],
                    ),
                    "behnke_ring_normalized": cls._unavail_method_result(
                        "behnke_ring_normalized",
                        "commonsense_behnke_derived_ring3_normalized_v1",
                        "unsupported_protocol",
                        [g_reason],
                    ),
                }
            else:
                methods = {
                    "strelow_ring": cls.compute_strelow_ring_level_estimates(
                        pure_linear_in,
                        lead_code,
                        band_hz=beta_band,
                    ),
                    "muller_ring": cls.compute_muller_ring_level_estimates(
                        pure_linear_in,
                        lead_code,
                        band_hz=beta_band,
                    ),
                    "behnke": cls.compute_behnke_directional_estimates(
                        pure_linear_in,
                        lead_code,
                        r_mm=r_mm,
                        extended_8contact=False,
                        distance_exponent=distance_exponent,
                        similarity_mode=similarity_mode,
                        exp_decay_rate=exp_decay_rate,
                        band_hz=beta_band,
                    ),
                    "strelow": cls.compute_strelow_directional_estimates(
                        pure_linear_in,
                        lead_code,
                        variant=strelow_variant,
                        seg_d_override=strelow_horiz_override,
                        r_mm=r_mm,
                        band_hz=beta_band,
                    ),
                    "busch": cls.compute_busch_directional_estimates(
                        pure_spec_in,
                        band_hz=beta_band,
                        lead_is_directional=(
                            lead_type == "directional_1_3_3_1"
                        ),
                    ),
                }
                strelow_fallback_reason = ""
                if (
                    methods["strelow"]["status"] == "missing_inputs"
                    and strelow_variant == "endpoint_all"
                    and not explicit_strelow_endpoint
                    and all(pk in pure_linear_in for pk in MCR_DIR_HORIZ_PAIRS)
                ):
                    methods["strelow"] = (
                        cls.compute_strelow_directional_estimates(
                            pure_linear_in,
                            lead_code,
                            variant="horizontal_only_2026",
                            seg_d_override=strelow_horiz_override,
                            r_mm=r_mm,
                            band_hz=beta_band,
                        )
                    )
                    strelow_fallback_reason = (
                        "missing_vertical_pairs_auto_horizontal_2026"
                    )
                methods["strelow"]["requested_strelow_policy"] = (
                    requested_strelow_policy
                )
                methods["strelow"]["effective_strelow_variant"] = (
                    "horizontal_only_2026"
                    if methods["strelow"].get("protocol_id")
                    == "strelow_directional_horizontal_2026_v1"
                    else strelow_variant
                )
                methods["strelow"]["strelow_fallback_reason"] = (
                    strelow_fallback_reason
                )
                if not experimental_extensions_enabled:
                    methods["behnke_ring_normalized"] = (
                        cls._unavail_method_result(
                            "behnke_ring_normalized",
                            "commonsense_behnke_derived_ring3_normalized_v1",
                            "disabled_extension",
                            ["experimental_extension_disabled"],
                        )
                    )
                elif scope_req == "segments_only":
                    methods["behnke_ring_normalized"] = (
                        cls._unavail_method_result(
                            "behnke_ring_normalized",
                            "commonsense_behnke_derived_ring3_normalized_v1",
                            "not_applicable",
                            ["scope_incompatible_with_ring_extension"],
                        )
                    )
                else:
                    methods["behnke_ring_normalized"] = (
                        cls.compute_behnke_derived_normalized_ring_estimates(
                            pure_linear_in,
                            lead_code,
                            band_hz=beta_band,
                            feature_mode=bn_feature_mode,
                        )
                    )
                if extended_8contact:
                    methods["behnke_8contact"] = (
                        cls.compute_behnke_directional_estimates(
                            pure_linear_in,
                            lead_code,
                            r_mm=r_mm,
                            extended_8contact=True,
                            distance_exponent=distance_exponent,
                            similarity_mode=similarity_mode,
                            exp_decay_rate=exp_decay_rate,
                            band_hz=beta_band,
                        )
                    )

            ring_method_comparison = cls.compute_method_agreement(
                methods,
                ("strelow_ring", "muller_ring"),
                MCR_RING_4_CONTACTS,
            )
            ring_agreed = ring_method_comparison.get("agreed_contact")
            if eff_scope == "directional_6_seg" and ring_agreed in ("0", "3"):
                outer_ring_check: dict[str, Any] = {
                    "triggered": True,
                    "outer_contact": str(ring_agreed),
                    "supporting_methods": list(
                        ring_method_comparison.get("available_method_ids") or []
                    ),
                }
            else:
                outer_ring_check = {
                    "triggered": False,
                    "outer_contact": None,
                    "supporting_methods": [],
                }

            # Separate exploratory ring-anchored variant (never part of
            # published method scores or agreement votes).
            anchoring_decomposition: dict[str, Any] = {"anchored": False}
            if (
                ring_anchor_enabled
                and methods["strelow_ring"]["status"] == "available"
                and methods["behnke"]["status"] == "available"
            ):
                r_sc = methods["strelow_ring"]["raw_scores"]
                b_sc = methods["behnke"]["raw_scores"]
                anc_raw: dict[str, float] = {}
                lvl_scales: dict[str, float] = {}
                for lvl_k in ("1", "2"):
                    segs_l = [f"{lvl_k}A", f"{lvl_k}B", f"{lvl_k}C"]
                    m_seg = float(np.mean([b_sc[s] for s in segs_l]))
                    r_lvl = float(r_sc[lvl_k])
                    sc_f = r_lvl / m_seg if m_seg > 1e-12 else 0.0
                    lvl_scales[lvl_k] = sc_f
                    for s in segs_l:
                        anc_raw[s] = float(sc_f * b_sc[s])
                rk_anc = cls.compute_tie_aware_ranking(
                    anc_raw, MCR_DIR_6SEG_CONTACTS
                )
                methods["ring_anchored_variant"] = {
                    "method_id": "ring_anchored_variant",
                    "protocol_id": "commonsense_ring_anchored_variant_v1",
                    "status": "available",
                    "reason_codes": [],
                    "missing_pairs": [],
                    "is_exploratory_variant": True,
                    **rk_anc,
                }
                anchoring_decomposition = {
                    "anchored": True,
                    "protocol_id": "commonsense_ring_anchored_variant_v1",
                    "ring_level_scores": r_sc,
                    "unanchored_segment_scores": b_sc,
                    "anchoring_scale_factors": lvl_scales,
                }

            ring_std_mid = (
                "muller_ring"
                if requested_method == "muller_ring"
                else "strelow_ring"
            )
            if (
                experimental_extensions_enabled
                and requested_method == "behnke_ring_normalized"
                and scope_req != "segments_only"
            ):
                requested_ring_single: str | None = "behnke_ring_normalized"
            elif requested_method == "muller_ring":
                requested_ring_single = "muller_ring"
            elif requested_method in ("strelow_ring", "strelow"):
                requested_ring_single = "strelow_ring"
            else:
                requested_ring_single = None

            elig_group = cls._eligible_agreement_methods_for_scope(
                eff_scope,
                has_segments,
                experimental_extensions_enabled=experimental_extensions_enabled,
            )
            agree_contacts: tuple[str, ...] = (
                MCR_DIR_6SEG_CONTACTS
                if (
                    eff_scope == "directional_6_seg"
                    or (eff_scope != "ring_4" and has_segments)
                )
                else MCR_RING_4_CONTACTS
            )

            agreement = cls.compute_method_agreement(
                methods, elig_group, agree_contacts
            )
            avail_ids = list(agreement["available_method_ids"])

            explicit_unavail_request = bool(
                requested_method == "unknown_protocol"
                or (
                    requested_method == "behnke_ring_normalized"
                    and (
                        not experimental_extensions_enabled
                        or scope_req == "segments_only"
                        or methods["behnke_ring_normalized"]["status"]
                        != "available"
                    )
                )
            )

            single_req_mid: str | None = (
                requested_ring_single
                if eff_scope == "ring_4"
                else (
                    requested_method
                    if (
                        eff_scope == "directional_6_seg"
                        and requested_method
                        in ("behnke", "strelow", "busch", "behnke_8contact")
                    )
                    else None
                )
            )

            # Determine active UI/inspector mode without ever defaulting to
            # "ensemble" or fabricating an unavailable method.
            if explicit_unavail_request:
                default_ui_mode = "unavailable"
                active_single_method: str | None = None
            elif eff_scope in ("directional_6_seg", "ring_4"):
                if (
                    single_req_mid is not None
                    and methods.get(single_req_mid, {}).get("status")
                    == "available"
                ):
                    default_ui_mode = single_req_mid
                    active_single_method = single_req_mid
                elif len(avail_ids) >= 2:
                    default_ui_mode = "comparison"
                    active_single_method = None
                elif len(avail_ids) == 1:
                    default_ui_mode = avail_ids[0]
                    active_single_method = avail_ids[0]
                else:
                    default_ui_mode = "unavailable"
                    active_single_method = None
            else:
                default_ui_mode = "unavailable"
                active_single_method = None

            if requested_method == "unknown_protocol":
                protocol_id = "unknown_protocol"
            elif requested_method == "behnke_ring_normalized":
                protocol_id = "commonsense_behnke_derived_ring3_normalized_v1"
            elif active_single_method is not None:
                protocol_id = str(methods[active_single_method]["protocol_id"])
            elif eff_scope == "directional_6_seg":
                protocol_id = "directional_method_comparison_v2"
            elif default_ui_mode == "comparison":
                protocol_id = "ring_method_comparison_v2"
            else:
                protocol_id = str(methods[ring_std_mid]["protocol_id"])

            # 3D contact coordinates (z_mm, xy complex, angle_deg)
            contact_coords: dict[str, tuple[float, complex, float | None]] = {
                "0": (0.0 * d_mm, 0.0 + 0.0j, None),
                "1": (1.0 * d_mm, 0.0 + 0.0j, None),
                "2": (2.0 * d_mm, 0.0 + 0.0j, None),
                "3": (3.0 * d_mm, 0.0 + 0.0j, None),
                "1A": (1.0 * d_mm, r_mm * np.exp(1j * 0.0), 0.0),
                "1B": (
                    1.0 * d_mm,
                    r_mm * np.exp(1j * 2.0 * np.pi / 3.0),
                    120.0,
                ),
                "1C": (
                    1.0 * d_mm,
                    r_mm * np.exp(1j * 4.0 * np.pi / 3.0),
                    240.0,
                ),
                "2A": (2.0 * d_mm, r_mm * np.exp(1j * 0.0), 0.0),
                "2B": (
                    2.0 * d_mm,
                    r_mm * np.exp(1j * 2.0 * np.pi / 3.0),
                    120.0,
                ),
                "2C": (
                    2.0 * d_mm,
                    r_mm * np.exp(1j * 4.0 * np.pi / 3.0),
                    240.0,
                ),
            }

            def _compute_method_cog(
                m_obj: dict[str, Any], dom_cs: Sequence[str]
            ) -> dict[str, Any]:
                if m_obj.get("status") != "available" or not m_obj.get(
                    "raw_scores"
                ):
                    return {
                        "source_method_id": m_obj.get("method_id"),
                        "top1": None,
                        "top_contacts": [],
                        "z_cog_mm": None,
                        "z_cog_level": None,
                        "theta_cog_deg": None,
                        "dir_selectivity": None,
                    }
                smap = m_obj["raw_scores"]
                tot_s = sum(max(0.0, float(smap.get(c, 0.0))) for c in dom_cs)
                z_mm = (
                    sum(
                        max(0.0, float(smap.get(c, 0.0))) * contact_coords[c][0]
                        for c in dom_cs
                    )
                    / tot_s
                )
                z_lvl = float(z_mm / d_mm) if d_mm > 0.0 else None
                seg_cs = [c for c in dom_cs if len(c) == 2]
                seg_s = sum(max(0.0, float(smap.get(c, 0.0))) for c in seg_cs)
                th_deg: float | None = None
                d_sel: float | None = None
                if seg_cs and seg_s > 0.0:
                    vec_xy = (
                        sum(
                            max(0.0, float(smap.get(c, 0.0)))
                            * np.exp(
                                1j
                                * np.deg2rad(
                                    float(
                                        0.0
                                        if (raw_ang := contact_coords[c][2])
                                        is None
                                        else raw_ang
                                    )
                                )
                            )
                            for c in seg_cs
                        )
                        / seg_s
                    )
                    d_sel = float(np.abs(vec_xy))
                    if d_sel > 1e-9:
                        theta_cog_deg = float(
                            np.rad2deg(np.angle(vec_xy)) % 360.0
                        )
                        th_deg = theta_cog_deg
                return {
                    "source_method_id": m_obj.get("method_id"),
                    "top1": m_obj.get("unique_top_contact"),
                    "top_contacts": list(m_obj.get("top_contacts", [])),
                    "z_cog_mm": float(z_mm),
                    "z_cog_level": z_lvl,
                    "theta_cog_deg": th_deg,
                    "dir_selectivity": d_sel,
                }

            cog_by_algo: dict[str, dict[str, Any]] = {
                "strelow_ring": _compute_method_cog(
                    methods["strelow_ring"], MCR_RING_4_CONTACTS
                ),
                "muller_ring": _compute_method_cog(
                    methods["muller_ring"], MCR_RING_4_CONTACTS
                ),
                "behnke_ring_normalized": _compute_method_cog(
                    methods["behnke_ring_normalized"], MCR_RING_4_CONTACTS
                ),
                "behnke": _compute_method_cog(
                    methods["behnke"], MCR_DIR_6SEG_CONTACTS
                ),
                "strelow": _compute_method_cog(
                    methods["strelow"], MCR_DIR_6SEG_CONTACTS
                ),
                "busch": _compute_method_cog(
                    methods["busch"], MCR_DIR_6SEG_CONTACTS
                ),
            }

            agreed_cid = agreement.get("agreed_contact")
            agreeing_ids = [
                m_k
                for m_k in avail_ids
                if agreed_cid is not None
                and methods[m_k].get("unique_top_contact") == agreed_cid
            ]
            cog_method_id = active_single_method or (
                agreeing_ids[0]
                if (
                    eff_scope in ("directional_6_seg", "ring_4")
                    and agreeing_ids
                    and not explicit_unavail_request
                )
                else None
            )

            if cog_method_id in cog_by_algo:
                active_cog = cog_by_algo[cog_method_id]
            else:
                active_cog = {
                    "source_method_id": None,
                    "z_cog_mm": None,
                    "z_cog_level": None,
                    "theta_cog_deg": None,
                    "dir_selectivity": None,
                }

            z_cog_mm = active_cog["z_cog_mm"]
            z_cog_level = active_cog["z_cog_level"]
            z_cog_source_method = active_cog["source_method_id"]
            theta_cog_deg = (
                active_cog["theta_cog_deg"]
                if eff_scope == "directional_6_seg"
                else None
            )
            dir_selectivity = (
                active_cog["dir_selectivity"]
                if eff_scope == "directional_6_seg"
                else None
            )

            # Temporal Rank Stability across sliding windows (nullable when
            # valid_windows < 2 or no single method is assessable).
            if explicit_unavail_request:
                stab_method: str | None = None
            else:
                stab_method = active_single_method or (
                    avail_ids[0] if len(avail_ids) == 1 else None
                )
                if (
                    stab_method is None
                    and eff_scope in ("directional_6_seg", "ring_4")
                    and cog_method_id is not None
                ):
                    stab_method = cog_method_id
                elif (
                    stab_method is None
                    and eff_scope in ("directional_6_seg", "ring_4")
                    and avail_ids
                ):
                    stab_method = avail_ids[0]

            eff_strelow_variant = (
                "horizontal_only_2026"
                if methods["strelow"].get("protocol_id")
                == "strelow_directional_horizontal_2026_v1"
                else strelow_variant
            )
            if stab_method in ("strelow_ring", "muller_ring"):
                stab_req_pairs: tuple[str, ...] = MCR_RING_REQUIRED_PAIRS
                stab_contacts: tuple[str, ...] = MCR_RING_4_CONTACTS
            elif stab_method == "behnke_ring_normalized":
                stab_req_pairs = MCR_RING_ADJACENT_3_PAIRS
                stab_contacts = MCR_RING_4_CONTACTS
            elif stab_method == "strelow" and (
                eff_strelow_variant == "horizontal_only_2026"
            ):
                stab_req_pairs = MCR_DIR_HORIZ_PAIRS
                stab_contacts = MCR_DIR_6SEG_CONTACTS
            elif stab_method in ("behnke", "strelow"):
                stab_req_pairs = MCR_DIR_9SEG_PAIRS
                stab_contacts = MCR_DIR_6SEG_CONTACTS
            elif stab_method == "busch":
                stab_req_pairs = MCR_BUSCH_REQUIRED_PAIRS
                stab_contacts = MCR_DIR_6SEG_CONTACTS
            else:
                stab_req_pairs = ()
                stab_contacts = tuple(contacts)

            aligned_stab_wins: list[dict[str, dict[str, Any]]] = []
            if (
                stab_method
                and stab_req_pairs
                and all(
                    pk in phys_map and phys_map[pk].get("signal_valid", False)
                    for pk in stab_req_pairs
                )
            ):
                pass_grps: dict[tuple[int, str, str], list[str]] = {}
                for pk in stab_req_pairs:
                    g_k = (
                        int(phys_map[pk]["rec_idx"]),
                        str(phys_map[pk]["pass_dt"]),
                        str(phys_map[pk].get("survey_pass") or ""),
                    )
                    pass_grps.setdefault(g_k, []).append(pk)
                grp_rows: dict[
                    tuple[int, str, str], list[dict[str, dict[str, Any]]]
                ] = {}
                for g_k, g_pks in pass_grps.items():
                    w_seqs = {
                        tuple(
                            round(float(wr["wall_start_exact_s"]), 9)
                            for wr in phys_map[pk]["window_records"]
                        )
                        for pk in g_pks
                    }
                    if len(w_seqs) == 1:
                        n_gw = min(
                            min(
                                len(phys_map[pk]["window_records"]),
                                int(phys_map[pk]["max_full_windows"]),
                            )
                            for pk in g_pks
                        )
                        grp_rows[g_k] = [
                            {
                                pk: phys_map[pk]["window_records"][i_w]
                                for pk in g_pks
                            }
                            for i_w in range(n_gw)
                        ]
                    else:
                        p0 = phys_map[g_pks[0]]
                        common_ivs = [
                            (
                                w_t0,
                                w_t0 + float(s_b - s_a) / float(p0["fs"]),
                            )
                            for s_a, s_b, w_t0 in p0["obs_runs"]
                        ]
                        for pk_o in g_pks[1:]:
                            po = phys_map[pk_o]
                            po_ivs = [
                                (
                                    w_t0,
                                    w_t0 + float(s_b - s_a) / float(po["fs"]),
                                )
                                for s_a, s_b, w_t0 in po["obs_runs"]
                            ]
                            common_ivs = [
                                (max(a0, b0), min(a1, b1))
                                for a0, a1 in common_ivs
                                for b0, b1 in po_ivs
                                if min(a1, b1) - max(a0, b0)
                                >= window_sec - 1e-9
                            ]
                        g_aligned: list[dict[str, dict[str, Any]]] = []
                        for iv_a, iv_b in common_ivs:
                            n_iv = 1 + int(
                                math.floor(
                                    (iv_b - iv_a - window_sec + 1e-9)
                                    / max(step_sec, 1e-6)
                                )
                            )
                            for k_iv in range(n_iv):
                                t_w_exact = iv_a + float(k_iv) * step_sec
                                t_w = round(t_w_exact, 3)
                                row_w: dict[str, dict[str, Any]] = {}
                                for pk_c in g_pks:
                                    ch_c = phys_map[pk_c]
                                    c_wr = ch_c["window_by_wall"].get(t_w)
                                    if (
                                        c_wr is not None
                                        and abs(
                                            float(c_wr["wall_start_exact_s"])
                                            - t_w_exact
                                        )
                                        <= 1e-6
                                    ):
                                        row_w[pk_c] = c_wr
                                    else:
                                        fs_c = float(ch_c["fs"])
                                        wl_c = max(
                                            16, int(round(window_sec * fs_c))
                                        )
                                        r_c = max(
                                            (
                                                (rt[1] - rt[0]) >= wl_c,
                                                min(
                                                    rt[2]
                                                    + float(rt[1] - rt[0])
                                                    / fs_c,
                                                    t_w_exact + window_sec,
                                                )
                                                - max(rt[2], t_w_exact),
                                                rt,
                                            )
                                            for rt in ch_c["obs_runs"]
                                        )[2]
                                        i0_c = max(
                                            r_c[0],
                                            min(
                                                r_c[1] - wl_c,
                                                r_c[0]
                                                + int(
                                                    round(
                                                        (t_w_exact - r_c[2])
                                                        * fs_c
                                                    )
                                                ),
                                            ),
                                        )
                                        row_w[pk_c] = _eval_win_slice(
                                            ch_c["signal"][i0_c : i0_c + wl_c],
                                            fs_c,
                                            ch_c["freqs_arr"],
                                            bool(ch_c["signal_valid"]),
                                            float(ch_c["ch_fooof_f_max"]),
                                            int(ch_c["ch_max_n_peaks"]),
                                            float(ch_c["ch_min_peak_height"]),
                                            str(ch_c["ch_aperiodic_mode"]),
                                            str(ch_c["ch_opt_model"]),
                                            t_w,
                                            t_w_exact,
                                        )
                                g_aligned.append(row_w)
                        grp_rows[g_k] = g_aligned
                min_win = min(len(rows_v) for rows_v in grp_rows.values())
                aligned_stab_wins = [
                    {
                        pk: grp_rows[g_k][w_i][pk]
                        for g_k, g_pks in pass_grps.items()
                        for pk in g_pks
                    }
                    for w_i in range(min_win)
                ]
            else:
                min_win = 0

            per_c_top1: dict[str, float] | None = None
            per_c_top2: dict[str, float] | None = None
            top1_stab_val: float | None = None
            top2_stab_val: float | None = None
            eval_wins = 0

            if stab_method in (
                "strelow_ring",
                "muller_ring",
                "behnke_ring_normalized",
                "behnke",
                "strelow",
            ) and (min_win >= 2):
                t1_cnt = {c: 0.0 for c in stab_contacts}
                t2_cnt = {c: 0.0 for c in stab_contacts}
                for w_rec_map in aligned_stab_wins:
                    w_in = {
                        pk: (
                            float(w_rec_map[pk]["raw_beta"])
                            if feature_mode == "raw_beta"
                            else (
                                float(w_rec_map[pk]["periodic_beta"])
                                if is_periodic_mode
                                else _get_scalar_feature(
                                    w_rec_map[pk],
                                    feature_mode,
                                )
                            )
                        )
                        for pk in stab_req_pairs
                    }
                    if (
                        not all(w_rec_map[pk]["valid"] for pk in stab_req_pairs)
                        or max(w_in.values()) <= 0.0
                    ):
                        continue
                    if stab_method == "strelow_ring":
                        w_res = cls.compute_strelow_ring_level_estimates(
                            w_in, lead_code
                        )
                    elif stab_method == "muller_ring":
                        w_res = cls.compute_muller_ring_level_estimates(
                            w_in, lead_code
                        )
                    elif stab_method == "behnke_ring_normalized":
                        bn_fn = (
                            cls.compute_behnke_derived_normalized_ring_estimates
                        )
                        w_res = bn_fn(
                            w_in,
                            lead_code,
                            band_hz=beta_band,
                            feature_mode=bn_feature_mode,
                        )
                    elif stab_method == "behnke":
                        w_res = cls.compute_behnke_directional_estimates(
                            w_in,
                            lead_code,
                            r_mm=r_mm,
                            distance_exponent=distance_exponent,
                            similarity_mode=similarity_mode,
                            exp_decay_rate=exp_decay_rate,
                        )
                    else:
                        w_res = cls.compute_strelow_directional_estimates(
                            w_in,
                            lead_code,
                            variant=eff_strelow_variant,
                            seg_d_override=strelow_horiz_override,
                            r_mm=r_mm,
                        )
                    eval_wins += 1
                    tops = w_res["top_contacts"]
                    share = 1.0 / max(1, len(tops))
                    for tc in tops:
                        t1_cnt[tc] += share
                    for c_k, rk_v in w_res["ranks"].items():
                        if rk_v <= 2:
                            t2_cnt[c_k] += 1.0
                if eval_wins >= 2:
                    per_c_top1 = {
                        c: float(100.0 * t1_cnt[c] / eval_wins)
                        for c in stab_contacts
                    }
                    per_c_top2 = {
                        c: float(100.0 * t2_cnt[c] / eval_wins)
                        for c in stab_contacts
                    }
                    ref_c = methods[stab_method].get("unique_top_contact")
                    top1_stab_val = (
                        per_c_top1[ref_c]
                        if ref_c in per_c_top1
                        else max(per_c_top1.values())
                    )
                    top2_stab_val = (
                        per_c_top2[ref_c]
                        if ref_c in per_c_top2
                        else max(per_c_top2.values())
                    )

            stability = {
                "metric_definition": "sliding_window_rank_consistency_pct",
                "assessable": bool(per_c_top1 is not None and eval_wins >= 2),
                "valid_windows": int(eval_wins if min_win >= 2 else min_win),
                "window_sec": float(window_sec),
                "step_sec": float(step_sec),
                "overlap_sec": float(max(0.0, window_sec - step_sec)),
                "source_method_id": (
                    stab_method if per_c_top1 is not None else None
                ),
                "top1_stability_pct": top1_stab_val,
                "top2_stability_pct": top2_stab_val,
                "per_contact_top1_pct": per_c_top1,
                "per_contact_top2_pct": per_c_top2,
            }

            # Top contact resolution: NEVER force a winner on splits or ties!
            if explicit_unavail_request:
                top1_contact = None
            elif eff_scope in ("directional_6_seg", "ring_4"):
                if active_single_method is not None:
                    top1_contact = methods[active_single_method].get(
                        "unique_top_contact"
                    )
                else:
                    top1_contact = agreement.get("agreed_contact")
            else:
                top1_contact = None

            dissent_map = agreement.get("dissenting_votes") or {}
            dissent_cands = [
                c
                for c in contacts
                if top1_contact is not None
                and c != top1_contact
                and c in dissent_map.values()
            ]
            agree_r2_sets = [
                [
                    c
                    for c in contacts
                    if (methods[m_k].get("ranks") or {}).get(c) == 2
                    and c != top1_contact
                ]
                for m_k in agreeing_ids
            ]
            r2_maj_matches = [
                (
                    c,
                    [
                        m_k
                        for m_k, s_r2 in zip(agreeing_ids, agree_r2_sets)
                        if s_r2 == [c]
                    ],
                )
                for c in contacts
            ]
            maj_r2_pairs = [
                (c, ms)
                for c, ms in r2_maj_matches
                if top1_contact is not None
                and len(ms) >= 2
                and len(ms) > len(agreeing_ids) / 2.0
            ]
            single_r2_cands = (
                [
                    c
                    for c in contacts
                    if (methods[active_single_method].get("ranks") or {}).get(c)
                    == 2
                    and c != top1_contact
                ]
                if (
                    top1_contact is not None
                    and active_single_method is not None
                )
                else []
            )
            top2_contact: str | None = (
                (single_r2_cands[0] if len(single_r2_cands) == 1 else None)
                if active_single_method is not None
                else (
                    dissent_cands[0]
                    if len(dissent_cands) == 1
                    else (
                        maj_r2_pairs[0][0] if len(maj_r2_pairs) == 1 else None
                    )
                )
            )
            top2_source: str | None = (
                None
                if top2_contact is None
                else (
                    active_single_method
                    if active_single_method is not None
                    else (
                        "dissenting_top1:"
                        + ",".join(
                            m_k
                            for m_k, c_v in dissent_map.items()
                            if c_v == top2_contact
                        )
                        if len(dissent_cands) == 1
                        else f"agreed_rank2:{','.join(maj_r2_pairs[0][1])}"
                    )
                )
            )

            # Contribution / weight matrix for linear methods; explicit Busch
            # spectral components for Busch.
            sorted_pcodes = sorted(phys_map.keys())
            if explicit_unavail_request:
                matrix_method: str | None = None
            else:
                matrix_method = active_single_method or (
                    "behnke"
                    if methods["behnke"]["status"] == "available"
                    else (
                        "strelow"
                        if methods["strelow"]["status"] == "available"
                        else (
                            "strelow_ring"
                            if methods["strelow_ring"]["status"] == "available"
                            else None
                        )
                    )
                )
            if (
                matrix_method
                in (
                    "strelow_ring",
                    "muller_ring",
                    "behnke_ring_normalized",
                    "behnke",
                    "strelow",
                )
                and methods[matrix_method]["status"] == "available"
            ):
                w_m = methods[matrix_method]["weights"] or {}
                c_m = methods[matrix_method]["linear_contributions"] or {}
                weight_matrix = [
                    [float(w_m.get(c, {}).get(pc, 0.0)) for pc in sorted_pcodes]
                    for c in contacts
                ]
                contrib_matrix = [
                    [float(c_m.get(c, {}).get(pc, 0.0)) for pc in sorted_pcodes]
                    for c in contacts
                ]
                contrib_mode = (
                    "muller_pattern_matrix"
                    if matrix_method == "muller_ring"
                    else "direct_linear_projection"
                )
            elif (
                active_single_method == "busch"
                and methods["busch"]["status"] == "available"
            ):
                weight_matrix = []
                contrib_matrix = []
                contrib_mode = "busch_spectral_product"
            else:
                weight_matrix = []
                contrib_matrix = []
                contrib_mode = "unavailable"

            # Contact summary rows (nullable scores/ranks when unavailable or
            # in multi-method comparison split)
            active_clin_map = h_meta.get("active_contacts", {})
            anode_clin_map = h_meta.get("anode_contacts", {})
            case_positive = bool(h_meta.get("case_positive", False))
            return_str_hemi = str(
                h_meta.get("return_str", "Not Configured") or "Not Configured"
            )
            circuit_summary_hemi = str(h_meta.get("circuit_summary", "") or "")
            mono_z_map = h_meta.get("monopolar_impedance", {}) or {}
            h_short_thr = int(h_meta.get("short_ohm_threshold") or 250)

            ranking_source_method = active_single_method
            ref_method_obj = (
                methods.get(ranking_source_method)
                if ranking_source_method is not None
                else None
            )
            if (
                ref_method_obj is not None
                and ref_method_obj.get("status") == "available"
            ):
                ordered_contacts = list(
                    ref_method_obj.get("sorted_contacts") or contacts
                )
            else:
                ordered_contacts = list(contacts)

            # Secondary exploratory contact descriptors (strictly separate from
            # primary method scores and agreement voting)
            sec_raw_scores: dict[str, float] = {}
            sec_fooof_scores: dict[str, float] = {}
            sec_burst: dict[str, float] = {}
            sec_lzc: dict[str, float] = {}
            sec_exp: dict[str, float] = {}
            for c_sec in contacts:
                inc_bips = [
                    b_in
                    for b_in in phys_map.values()
                    if b_in.get("signal_valid", False)
                    and c_sec in (b_in.get("c1"), b_in.get("c2"))
                ]
                if not inc_bips:
                    inc_bips = [
                        b_in
                        for b_in in phys_map.values()
                        if b_in.get("signal_valid", False)
                    ]
                if inc_bips:
                    sec_raw_scores[c_sec] = float(
                        np.mean([b_i["raw_beta_lin"] for b_i in inc_bips])
                    )
                    sec_fooof_scores[c_sec] = float(
                        np.mean(
                            [b_i["fooof_periodic_beta_lin"] for b_i in inc_bips]
                        )
                    )
                    sec_burst[c_sec] = float(
                        np.mean([b_i["burst_long_pct"] for b_i in inc_bips])
                    )
                    sec_lzc[c_sec] = float(
                        np.mean([b_i["lzc"] for b_i in inc_bips])
                    )
                    sec_exp[c_sec] = float(
                        np.mean([b_i["aperiodic_exponent"] for b_i in inc_bips])
                    )
                else:
                    sec_raw_scores[c_sec] = 0.0
                    sec_fooof_scores[c_sec] = 0.0
                    sec_burst[c_sec] = 0.0
                    sec_lzc[c_sec] = 0.0
                    sec_exp[c_sec] = 0.0
            sec_raw_rk = cls.compute_tie_aware_ranking(sec_raw_scores, contacts)
            sec_fooof_rk = cls.compute_tie_aware_ranking(
                sec_fooof_scores, contacts
            )

            contact_rows: list[dict[str, Any]] = []
            for c in ordered_contacts:
                raw_sc_c = (
                    float(ref_method_obj["raw_scores"][c])
                    if (
                        ref_method_obj
                        and ref_method_obj.get("raw_scores")
                        and c in ref_method_obj["raw_scores"]
                    )
                    else None
                )
                rel_pct_c = (
                    float(ref_method_obj["relative_scores"][c])
                    if (
                        ref_method_obj
                        and ref_method_obj.get("relative_scores")
                        and c in ref_method_obj["relative_scores"]
                    )
                    else None
                )
                rank_c = (
                    int(ref_method_obj["ranks"][c])
                    if (
                        ref_method_obj
                        and ref_method_obj.get("ranks")
                        and c in ref_method_obj["ranks"]
                    )
                    else None
                )
                if rel_pct_c is None:
                    cluster_lbl = (
                        "Agreed #1"
                        if (top1_contact is not None and c == top1_contact)
                        else (
                            (
                                "Dissenting #1"
                                if str(top2_source or "").startswith(
                                    "dissenting_top1:"
                                )
                                else "Agreed #2"
                            )
                            if (top2_contact is not None and c == top2_contact)
                            else "See Per-Method Ranks"
                        )
                    )
                elif rel_pct_c >= 70.0:
                    cluster_lbl = "Upper Band (≥70)"
                elif rel_pct_c >= 40.0:
                    cluster_lbl = "Intermediate (40–70)"
                else:
                    cluster_lbl = "Lower Band (<40)"

                is_active_clin = c in active_clin_map or (
                    len(c) == 1
                    and any(k.startswith(c) for k in active_clin_map)
                )
                is_anode_clin = c in anode_clin_map or (
                    len(c) == 1 and any(k.startswith(c) for k in anode_clin_map)
                )
                clin_amp = active_clin_map.get(c)
                ret_tag = (
                    "→ Case⁺"
                    if (case_positive and not anode_clin_map)
                    else ("→ Bipolar⁺" if anode_clin_map else "")
                )
                if is_active_clin:
                    clin_str = (
                        f"Cathode (−) · {clin_amp:.1f} mA {ret_tag}".strip()
                        if (c in active_clin_map and clin_amp is not None)
                        else f"Cathode (−) {ret_tag}".strip()
                    )
                elif is_anode_clin:
                    clin_str = "Anode (+) · Bipolar Return"
                else:
                    clin_str = "—"

                z_info = mono_z_map.get(c)
                if not z_info and len(c) == 1:
                    seg_zs = [
                        mono_z_map[f"{c}{s}"]["ohm"]
                        for s in ("A", "B", "C")
                        if f"{c}{s}" in mono_z_map
                        and mono_z_map[f"{c}{s}"].get("ohm") is not None
                    ]
                    seg_flags = [
                        bool(mono_z_map[f"{c}{s}"].get("is_flagged", False))
                        for s in ("A", "B", "C")
                        if f"{c}{s}" in mono_z_map
                    ]
                    if seg_zs:
                        avg_z = float(np.mean(seg_zs))
                        any_z_flag = (
                            any(seg_flags)
                            or avg_z > 4000
                            or avg_z < h_short_thr
                        )
                        z_tag = "Check Contact" if any_z_flag else "Optimal Avg"
                        z_info = {
                            "ohm": avg_z,
                            "status": (
                                "Check Contact (Seg Avg)"
                                if any_z_flag
                                else "Optimal (Seg Avg)"
                            ),
                            "is_flagged": any_z_flag,
                            "display": f"{avg_z:,.0f} Ω ({z_tag})",
                        }
                mono_ohm_str = (
                    z_info["display"]
                    if isinstance(z_info, dict) and z_info.get("display")
                    else "—"
                )
                z_flagged = bool(
                    isinstance(z_info, dict) and z_info.get("is_flagged", False)
                )

                t1_st_c = (
                    float(per_c_top1[c])
                    if (per_c_top1 is not None and c in per_c_top1)
                    else None
                )
                t2_st_c = (
                    float(per_c_top2[c])
                    if (per_c_top2 is not None and c in per_c_top2)
                    else None
                )
                if z_flagged:
                    rel_status = f"[Alert] Impedance: {mono_ohm_str}"
                elif t2_st_c is None:
                    rel_status = "Stability: Not assessable"
                else:
                    rel_status = f"Window stability: {t2_st_c:.0f}%"

                zc, xyc, deg_c = contact_coords[c]
                s_meta = cls.resolve_percept_compatible_sensing_pair(c)
                method_cells: dict[str, dict[str, Any]] = {}
                for mk in (
                    "strelow_ring",
                    "muller_ring",
                    "behnke_ring_normalized",
                    "behnke",
                    "strelow",
                    "busch",
                ):
                    mo = methods[mk]
                    c_lookup = (
                        c[0]
                        if (
                            mk
                            in (
                                "strelow_ring",
                                "muller_ring",
                                "behnke_ring_normalized",
                            )
                            and len(c) == 2
                        )
                        else c
                    )
                    if (
                        mo["status"] == "available"
                        and mo["ranks"]
                        and c_lookup in mo["ranks"]
                    ):
                        method_cells[mk] = {
                            "status": "available",
                            "rank": int(mo["ranks"][c_lookup]),
                            "is_tied_top": bool(
                                c_lookup in mo["top_contacts"]
                                and len(mo["top_contacts"]) > 1
                            ),
                            "is_top": bool(c_lookup in mo["top_contacts"]),
                            "raw_score": float(mo["raw_scores"][c_lookup]),
                            "relative_score": float(
                                mo["relative_scores"][c_lookup]
                            ),
                        }
                    else:
                        method_cells[mk] = {
                            "status": mo["status"],
                            "rank": None,
                            "is_tied_top": False,
                            "is_top": False,
                            "raw_score": None,
                            "relative_score": None,
                        }

                pm_spec: tuple[tuple[str, str], ...] = (
                    (
                        ("strelow_ring", "Strelow Ring"),
                        ("muller_ring", "Muller Ring"),
                    )
                    + (
                        (("behnke_ring_normalized", "Behnke Ring (Exp.)"),)
                        if experimental_extensions_enabled
                        else ()
                    )
                    if eff_scope == "ring_4"
                    else (
                        ("behnke", "Behnke"),
                        ("strelow", "Strelow"),
                        ("busch", "Busch"),
                    )
                )
                pm_parts: list[str] = []
                for mk_i, lbl_i in pm_spec:
                    mc_i = method_cells[mk_i]
                    if (
                        mc_i["status"] == "available"
                        and mc_i["rank"] is not None
                    ):
                        t_tag = " (tied)" if mc_i["is_tied_top"] else ""
                        pm_parts.append(
                            f"{lbl_i} #{mc_i['rank']}{t_tag} "
                            f"({mc_i['relative_score']:.0f})"
                        )
                    else:
                        pm_parts.append(f"{lbl_i}: Unavailable")
                pm_ranks_str = " · ".join(pm_parts)

                fooof_rel_c = (
                    float(sec_fooof_rk["relative_scores"][c])
                    if (
                        avail_ids
                        and sec_fooof_rk.get("relative_scores")
                        and c in sec_fooof_rk["relative_scores"]
                    )
                    else None
                )
                raw_rel_c = (
                    float(sec_raw_rk["relative_scores"][c])
                    if (
                        avail_ids
                        and sec_raw_rk.get("relative_scores")
                        and c in sec_raw_rk["relative_scores"]
                    )
                    else None
                )
                raw_rk_c = (
                    int(sec_raw_rk["ranks"][c])
                    if (
                        avail_ids
                        and sec_raw_rk.get("ranks")
                        and c in sec_raw_rk["ranks"]
                    )
                    else None
                )
                rk_shift_c = (
                    int(raw_rk_c - rank_c)
                    if (raw_rk_c is not None and rank_c is not None)
                    else 0
                )

                contact_rows.append(
                    {
                        "rank": rank_c,
                        "contact": c,
                        "score": raw_sc_c,
                        "raw_score": raw_sc_c,
                        "rel_pct": rel_pct_c,
                        "cluster": cluster_lbl,
                        "sense_pair": s_meta["recommended_pair"],
                        "is_adbs_compatible": s_meta["adbs_compatible"],
                        "method_cells": method_cells,
                        "per_method_ranks_str": pm_ranks_str,
                        "rank_behnke": method_cells["behnke"]["rank"],
                        "rel_pct_behnke": method_cells["behnke"][
                            "relative_score"
                        ],
                        "rank_strelow": method_cells["strelow"]["rank"],
                        "rel_pct_strelow": method_cells["strelow"][
                            "relative_score"
                        ],
                        "rank_busch": method_cells["busch"]["rank"],
                        "rel_pct_busch": method_cells["busch"][
                            "relative_score"
                        ],
                        "rank_strelow_ring": method_cells["strelow_ring"][
                            "rank"
                        ],
                        "rel_pct_strelow_ring": method_cells["strelow_ring"][
                            "relative_score"
                        ],
                        "rank_muller_ring": method_cells["muller_ring"]["rank"],
                        "rel_pct_muller_ring": method_cells["muller_ring"][
                            "relative_score"
                        ],
                        "rank_behnke_ring_normalized": method_cells[
                            "behnke_ring_normalized"
                        ]["rank"],
                        "rel_pct_behnke_ring_normalized": method_cells[
                            "behnke_ring_normalized"
                        ]["relative_score"],
                        "fooof_rel_pct": fooof_rel_c,
                        "raw_rel_pct": raw_rel_c,
                        "raw_rank": raw_rk_c,
                        "rank_shift_vs_raw": rk_shift_c,
                        "burst_long_pct": float(sec_burst.get(c, 0.0)),
                        "lzc": float(sec_lzc.get(c, 0.0)),
                        "aperiodic_exponent": float(sec_exp.get(c, 0.0)),
                        "reliability_status": rel_status,
                        "top1_stability_pct": t1_st_c,
                        "top2_stability_pct": t2_st_c,
                        "is_active_clinical": is_active_clin,
                        "is_anode_clinical": is_anode_clin,
                        "clinical_str": clin_str,
                        "return_str": return_str_hemi,
                        "monopolar_ohm_str": mono_ohm_str,
                        "z_mm": float(zc),
                        "x_mm": float(np.real(xyc)),
                        "y_mm": float(np.imag(xyc)),
                        "angle_deg": deg_c,
                    }
                )

            # Simultaneous-Pass Phase-Reversal & wPLI Network Analysis:
            # Strictly require identical (visit_key, stim_state, pass_dt,
            # survey_pass) and never pair across separate Survey passes!
            pass_groups: dict[tuple[str, str, str, str], dict[str, Any]] = {}
            for pcode, info in phys_map.items():
                if not info.get("signal_valid", False):
                    continue
                p_dt = info["pass_dt"] or f"rec_{info['rec_idx']}"
                p_id = info["survey_pass"] or "pass_default"
                g_key = (info["visit_key"], info["stim_state"], p_dt, p_id)
                pass_groups.setdefault(g_key, {})[pcode] = info

            if isinstance(precomputed_network, dict) and precomputed_network:
                phase_reversals = list(
                    precomputed_network.get("phase_reversals", [])
                )
                wpli_matrix = dict(
                    precomputed_network.get(
                        "wpli_matrix",
                        {"assessable": False, "pairs": [], "mean_wpli": None},
                    )
                )
                mean_wpli = wpli_matrix.get("mean_wpli")
                network_type = str(
                    precomputed_network.get("network_type", "Not assessable")
                )
            else:
                phase_reversals = []
                wpli_pairs: list[dict[str, Any]] = []

                def _simultaneous_analytic_pair(
                    runs_a: list[tuple[float, float, np.ndarray]],
                    runs_b: list[tuple[float, float, np.ndarray]],
                ) -> tuple[np.ndarray, np.ndarray] | None:
                    za_parts: list[np.ndarray] = []
                    zb_parts: list[np.ndarray] = []
                    for wa0, fsa, za_r in runs_a:
                        wa1 = wa0 + float(len(za_r)) / fsa
                        for wb0, fsb, zb_r in runs_b:
                            wb1 = wb0 + float(len(zb_r)) / fsb
                            ov_s = max(wa0, wb0)
                            ov_e = min(wa1, wb1)
                            fs_eff = min(fsa, fsb)
                            n_ov = int(
                                math.floor((ov_e - ov_s) * fs_eff + 1e-6)
                            )
                            if n_ov < 8:
                                continue
                            if abs(fsa - fsb) <= 1e-6:
                                ia0 = max(0, int(round((ov_s - wa0) * fsa)))
                                ib0 = max(0, int(round((ov_s - wb0) * fsb)))
                                n_seg = min(
                                    n_ov,
                                    len(za_r) - ia0,
                                    len(zb_r) - ib0,
                                )
                                za_parts.append(za_r[ia0 : ia0 + n_seg])
                                zb_parts.append(zb_r[ib0 : ib0 + n_seg])
                            else:
                                t_ov = (
                                    ov_s + np.arange(n_ov, dtype=float) / fs_eff
                                )
                                ta_r = (
                                    wa0
                                    + np.arange(len(za_r), dtype=float) / fsa
                                )
                                tb_r = (
                                    wb0
                                    + np.arange(len(zb_r), dtype=float) / fsb
                                )
                                za_parts.append(
                                    np.interp(t_ov, ta_r, np.real(za_r))
                                    + 1j * np.interp(t_ov, ta_r, np.imag(za_r))
                                )
                                zb_parts.append(
                                    np.interp(t_ov, tb_r, np.real(zb_r))
                                    + 1j * np.interp(t_ov, tb_r, np.imag(zb_r))
                                )
                    if not za_parts:
                        return None
                    return (
                        np.concatenate(za_parts),
                        np.concatenate(zb_parts),
                    )

                for g_key, grp_chs in pass_groups.items():
                    if len(grp_chs) < 2:
                        continue
                    analytic_runs_map: dict[
                        str, list[tuple[float, float, np.ndarray]]
                    ] = {}
                    for pcode, info in grp_chs.items():
                        sig = info["signal"]
                        fs_c = float(info["fs"])
                        ch_z_runs: list[tuple[float, float, np.ndarray]] = []
                        for s_a, s_b, w_t0 in info["obs_runs"]:
                            if (s_b - s_a) >= 16:
                                try:
                                    bp_seg = dp_cls.bandpass(
                                        sig[s_a:s_b],
                                        fs_c,
                                        beta_band[0],
                                        min(beta_band[1], 0.45 * fs_c),
                                        order=3,
                                    )
                                    ch_z_runs.append(
                                        (w_t0, fs_c, hilbert(bp_seg))
                                    )
                                except (ValueError, TypeError, RuntimeError):
                                    pass
                        if ch_z_runs:
                            analytic_runs_map[pcode] = ch_z_runs

                    pass_lbl = f"{g_key[2]} ({g_key[3]})"
                    for pair_a, pair_b, shared_contact in (
                        ("01", "12", "1"),
                        ("12", "23", "2"),
                    ):
                        if (
                            pair_a in analytic_runs_map
                            and pair_b in analytic_runs_map
                        ):
                            sim_ab = _simultaneous_analytic_pair(
                                analytic_runs_map[pair_a],
                                analytic_runs_map[pair_b],
                            )
                            if sim_ab is not None:
                                za, zb = sim_ab
                                xa = np.real(za)
                                xb = np.real(zb)
                                if grp_chs[pair_a].get("flipped_polarity"):
                                    xa = -xa
                                if grp_chs[pair_b].get("flipped_polarity"):
                                    xb = -xb
                                r_val = float(np.corrcoef(xa, xb)[0, 1])
                                cross = za * np.conj(zb)
                                dphi_deg = float(
                                    np.rad2deg(np.angle(np.mean(cross)))
                                )
                                is_rev = (r_val <= -0.20) or (
                                    abs(dphi_deg) >= 115.0
                                )
                                phase_reversals.append(
                                    {
                                        "pair_a": grp_chs[pair_a][
                                            "display_pair"
                                        ],
                                        "pair_b": grp_chs[pair_b][
                                            "display_pair"
                                        ],
                                        "shared_contact": shared_contact,
                                        "r": r_val,
                                        "dphi_deg": dphi_deg,
                                        "is_reversal": is_rev,
                                        "pass_dt": pass_lbl,
                                    }
                                )

                    p_codes = sorted(analytic_runs_map.keys())
                    for idx_a in range(len(p_codes)):
                        for idx_b in range(idx_a + 1, len(p_codes)):
                            pa = p_codes[idx_a]
                            pb = p_codes[idx_b]
                            sim_ab = _simultaneous_analytic_pair(
                                analytic_runs_map[pa], analytic_runs_map[pb]
                            )
                            if sim_ab is not None:
                                za, zb = sim_ab
                                im_csd = np.imag(za * np.conj(zb))
                                denom = float(np.mean(np.abs(im_csd)))
                                if denom > 1e-12:
                                    wpli_ab = float(
                                        abs(np.mean(im_csd)) / denom
                                    )
                                    wpli_pairs.append(
                                        {
                                            "pair_a": grp_chs[pa][
                                                "display_pair"
                                            ],
                                            "pair_b": grp_chs[pb][
                                                "display_pair"
                                            ],
                                            "pair_code_a": pa,
                                            "pair_code_b": pb,
                                            "wpli": wpli_ab,
                                            "pass_dt": pass_lbl,
                                        }
                                    )

                mean_wpli = (
                    float(np.mean([x["wpli"] for x in wpli_pairs]))
                    if wpli_pairs
                    else None
                )
                wpli_matrix = {
                    "assessable": bool(len(wpli_pairs) > 0),
                    "pairs": wpli_pairs,
                    "mean_wpli": mean_wpli,
                }
                if mean_wpli is None:
                    network_type = "Not assessable (separate Survey passes)"
                elif mean_wpli < 0.25:
                    network_type = "Focal intra-pass synchrony (wPLI < 0.25)"
                else:
                    network_type = (
                        "Distributed intra-pass synchrony (wPLI ≥ 0.25)"
                    )

            stripped_keys = (
                "signal",
                "periodic_lin_spec",
                "raw_lin_spec",
                "freqs_arr",
                "t_sec",
                "window_records",
            )
            clean_bipolar_list = [
                {k: v for k, v in b_item.items() if k not in stripped_keys}
                for b_item in sorted(
                    ch_map.values(),
                    key=lambda x: (
                        not x.get("is_virtual", False),
                        float(x.get("fooof_periodic_beta_lin", 0.0)),
                    ),
                    reverse=True,
                )
            ]

            # Hardware sensing-pair lookup ONLY when an explicit/agreed single
            # contact exists; never fabricate splits or sensing advice on
            # splits, ties, ring-only, or unavailable states.
            if (
                top1_contact is not None
                and active_single_method is not None
                and methods[active_single_method].get("raw_scores")
            ):
                adbs_compat = cls.compute_sense_pair_and_adbs_compatibility(
                    top1_contact,
                    methods[active_single_method]["sorted_contacts"],
                    methods[active_single_method]["raw_scores"],
                )
            elif (
                top1_contact is not None
                and eff_scope in ("directional_6_seg", "ring_4")
                and agreement.get("agreed_contact")
            ):
                ag_ref_m = agreeing_ids[0]
                adbs_compat = cls.compute_sense_pair_and_adbs_compatibility(
                    top1_contact,
                    (
                        methods[ag_ref_m]["sorted_contacts"]
                        if eff_scope == "ring_4"
                        else [top1_contact]
                    ),
                    (
                        methods[ag_ref_m]["raw_scores"]
                        if eff_scope == "ring_4"
                        else {top1_contact: 1.0}
                    ),
                )
            else:
                adbs_compat = cls.compute_sense_pair_and_adbs_compatibility(
                    "", [], {}
                )

            if (
                eff_scope == "directional_6_seg"
                and cog_method_id in ("behnke", "strelow", "busch")
                and top1_contact is not None
                and z_cog_level is not None
                and theta_cog_deg is not None
                and dir_selectivity is not None
            ):
                frac_split = cls.compute_fractional_current_split(
                    primary_scores=(methods[cog_method_id]["raw_scores"] or {}),
                    z_cog_level=z_cog_level,
                    theta_cog_deg=theta_cog_deg,
                    dir_selectivity=dir_selectivity,
                    contacts=contacts,
                    top1_contact=top1_contact,
                )
                frac_split["available"] = True
                frac_split["source_method_id"] = cog_method_id
                frac_split["is_exploratory_extension"] = True
            else:
                frac_split = {
                    "available": False,
                    "source_method_id": None,
                    "is_exploratory_extension": True,
                    "azimuthal_mode": "unavailable",
                    "azimuthal_split_str": "",
                    "axial_split_str": "",
                    "segment_splits": {},
                }

            if theta_cog_deg is not None and np.isfinite(theta_cog_deg):
                if theta_cog_deg < 60.0 or theta_cog_deg >= 300.0:
                    dir_label = "Segment A (0° Anterior)"
                elif 60.0 <= theta_cog_deg < 180.0:
                    dir_label = "Segment B (120° Posterolateral)"
                else:
                    dir_label = "Segment C (240° Posteromedial)"
                steering_rec = (
                    f"{frac_split.get('axial_split_str', '')} · "
                    f"Oriented toward {dir_label} "
                    f"(θ = {theta_cog_deg:.0f}°)"
                )
            else:
                steering_rec = frac_split.get("axial_split_str", "")

            best_bip_ch = next(
                (
                    b
                    for b in clean_bipolar_list
                    if not b.get("is_virtual", False)
                    and b.get("signal_valid", False)
                ),
                {},
            )
            best_psd = (
                (
                    10.0
                    ** np.asarray(best_bip_ch["raw_log10_spec"], dtype=float)
                ).tolist()
                if best_bip_ch.get("raw_log10_spec")
                else []
            )
            foi_rec = cls.recommend_brainsense_foi_and_check_aliases(
                freqs=best_bip_ch.get("freqs", []),
                psd=best_psd,
                peaks_list=best_bip_ch.get("peaks_list", []),
                nominal_stim_rate_hz=None,
                fs=float(best_bip_ch.get("fs", 250.0) or 250.0),
                freq_band=beta_band,
            )
            foi_rec["source_bipolar_pair"] = best_bip_ch.get(
                "display_pair", "—"
            )

            seg_d_eff = (
                float(strelow_horiz_override)
                if (
                    strelow_horiz_override is not None
                    and strelow_horiz_override > 0.0
                )
                else (
                    1.126
                    if strelow_variant == "horizontal_only_2026"
                    else float(r_mm * math.sqrt(3.0))
                )
            )
            active_span_val = float(
                h_meta.get("active_span_mm", 3.0 * d_mm + 1.5)
            )
            beta_support_status = (
                "inconclusive"
                if (is_periodic_mode and not any_beta_peak)
                else "supported"
            )

            visible_modes = [
                "comparison",
                *elig_group,
            ]

            initial_inspection_mode = (
                default_ui_mode
                if default_ui_mode in visible_modes
                else (
                    requested_method
                    if requested_method in visible_modes
                    else visible_modes[0]
                )
            )
            selected_inspection_contact = (
                top1_contact
                if top1_contact is not None
                else (
                    str(methods[active_single_method]["top_contacts"][0])
                    if (
                        active_single_method is not None
                        and methods[active_single_method].get("top_contacts")
                    )
                    else None
                )
            )
            active_proto_meta = MCR_PROTOCOLS.get(protocol_id, {})
            export_identity = {
                "method_id": active_single_method or default_ui_mode,
                "protocol_id": protocol_id,
                "protocol_version": str(
                    active_proto_meta.get("protocol_version", "1.0.0")
                ),
                "display_name": str(
                    active_proto_meta.get("display_name", protocol_id)
                ),
                "evidence_class": str(
                    active_proto_meta.get(
                        "evidence_class", "published_projection"
                    )
                ),
                "clinical_validation": str(
                    active_proto_meta.get(
                        "clinical_validation", "not_established"
                    )
                ),
                "verification_state": str(
                    active_proto_meta.get(
                        "verification_state", "numerical_verified"
                    )
                ),
                "is_experimental_extension": bool(
                    active_single_method == "behnke_ring_normalized"
                ),
                "experimental_extensions_enabled": (
                    experimental_extensions_enabled
                ),
                "selected_extension_protocol_id": (
                    selected_extension_protocol_id
                    if experimental_extensions_enabled
                    else ""
                ),
            }

            return {
                "schema_version": MCR_SCHEMA_VERSION,
                "algorithm_version": MCR_ALGORITHM_VERSION,
                "hemisphere": hemi,
                "session_label": session_label or "Session #1",
                "visit_key": visit_key,
                "stim_state": stim_state,
                "lead_type": lead_type,
                "lead_code": lead_code,
                "lead_model": lead_model_lbl,
                "geometry_source": geometry_source,
                "recording_montage": recording_montage,
                "contact_scope": eff_scope,
                "view_mode_key": view_mode_key,
                "view_title": view_title,
                "default_ui_mode": default_ui_mode,
                "active_single_method": active_single_method,
                "protocol_id": protocol_id,
                "visible_modes": visible_modes,
                "initial_inspection_mode": initial_inspection_mode,
                "selected_inspection_contact": selected_inspection_contact,
                "export_identity": export_identity,
                "experimental_extensions_enabled": (
                    experimental_extensions_enabled
                ),
                "selected_extension_protocol_id": (
                    selected_extension_protocol_id
                ),
                "feature_mode": feature_mode,
                "active_feature_mode": feature_mode,
                "feature_definition": feature_definition,
                "band_hz": beta_band,
                "freq_band": beta_band,
                "indication_context": indication_context,
                "target_nucleus": target_str or "Unspecified",
                "tip_offset": int(h_meta.get("tip_offset", 0)),
                "ins_port_label": h_meta.get("ins_port_label", "Port 0–3"),
                "d_mm": d_mm,
                "r_mm": r_mm,
                "contact_length_mm": float(
                    h_meta.get("contact_length_mm", 1.5)
                ),
                "edge_spacing_mm": float(
                    h_meta.get("edge_spacing_mm", max(0.5, d_mm - 1.5))
                ),
                "active_span_mm": active_span_val,
                "is_wide_span_lead": wide_lead,
                "has_segments": has_segments,
                "has_rings": has_rings,
                "ring_anchored": bool(anchoring_decomposition["anchored"]),
                "ring_anchor_mode": ring_anchor_mode,
                "n_bipolar_channels": len(phys_map),
                "n_passes": len(pass_groups),
                "any_beta_peak": any_beta_peak,
                "beta_support_status": beta_support_status,
                "methods": methods,
                "agreement": agreement,
                "ring_method_comparison": ring_method_comparison,
                "outer_ring_check": outer_ring_check,
                "stability": stability,
                "eligible_methods": list(agreement["eligible_method_ids"]),
                "available_methods": avail_ids,
                "method": requested_method,
                "similarity_mode": similarity_mode,
                "min_peak_height": min_peak_height,
                "aperiodic_mode": aperiodic_mode,
                "opt_model": opt_model,
                "max_n_peaks": max_n_peaks,
                "fooof_f_max": fooof_hi,
                "percentile_threshold": percentile_threshold,
                "prolonged_burst_ms": prolonged_burst_ms,
                "window_sec": window_sec,
                "step_sec": step_sec,
                "distance_exponent": distance_exponent,
                "exp_decay_rate": exp_decay_rate,
                "strelow_horiz_mm": seg_d_eff,
                "strelow_variant": strelow_variant,
                "excluded_pairs": sorted(excluded_pairs),
                "n_custom_overrides": sum(
                    1
                    for b in clean_bipolar_list
                    if b.get("has_custom_override")
                ),
                "custom_override_pairs": [
                    b["display_pair"]
                    for b in clean_bipolar_list
                    if b.get("has_custom_override")
                ],
                "top1_contact": top1_contact,
                "top2_contact": top2_contact,
                "top2_source": top2_source,
                "ranking_source_method": ranking_source_method,
                "top1_adbs_contact": adbs_compat["top1_adbs_contact"],
                "top1_adbs_sense_pair": adbs_compat["top1_adbs_sense_pair"],
                "adbs_retention_pct": adbs_compat["adbs_retention_pct"],
                "is_top1_adbs_compatible": adbs_compat[
                    "is_top1_adbs_compatible"
                ],
                "adbs_compatibility": adbs_compat,
                "fractional_split": frac_split,
                "steering_recommendation": steering_rec,
                "foi_recommendation": foi_rec,
                "cog_by_algo": cog_by_algo,
                "z_cog_mm": z_cog_mm,
                "z_cog_level": z_cog_level,
                "z_cog_source_method": z_cog_source_method,
                "theta_cog_deg": theta_cog_deg,
                "dir_selectivity": dir_selectivity,
                "contact_rows": contact_rows,
                "bipolar_channels": clean_bipolar_list,
                "weight_contacts": contacts,
                "weight_pairs": [
                    phys_map[pc]["display_pair"] for pc in sorted_pcodes
                ],
                "weight_pair_codes": sorted_pcodes,
                "weight_matrix": weight_matrix,
                "contrib_matrix": contrib_matrix,
                "contrib_mode": contrib_mode,
                "anchoring_decomposition": anchoring_decomposition,
                "phase_reversals": phase_reversals,
                "wpli_matrix": wpli_matrix,
                "mean_wpli": mean_wpli,
                "network_type": network_type,
                "active_clinical_contacts": active_clin_map,
                "anode_clinical_contacts": anode_clin_map,
                "case_positive": case_positive,
                "return_str": return_str_hemi,
                "circuit_summary": circuit_summary_hemi,
                "active_clinical_group": h_meta.get("group_id", ""),
            }

        results_by_hemi: dict[str, dict[str, Any]] = {}
        for hemi in ("Left", "Right"):
            s_list = hemi_sessions[hemi]
            if not s_list:
                continue
            # Prefer OFF-stim sessions with highest physical channel coverage,
            # breaking ties deterministically by earliest visit/timestamp.
            best_s_obj = max(
                s_list,
                key=lambda s: (
                    s["stim_state"] in ("OFF", "CALIB_OFF"),
                    int(s["n_physical"]),
                    len(s["channels"]),
                    -int(s["session_idx"]),
                ),
            )
            active_chs = best_s_obj["channels"]
            s_dt = best_s_obj.get("first_dt") or ""
            s_lbl = f"Survey ({s_dt[:19]})" if s_dt else "Active Survey"
            ev_res = _evaluate_hemisphere_channel_map(
                hemi,
                active_chs,
                session_label=s_lbl,
                visit_key=best_s_obj["visit_key"],
                stim_state=best_s_obj["stim_state"],
                scope_override=contact_scope,
            )

            base_leaf = dict(ev_res)
            both_modes_present = (
                ev_res["lead_type"] == "directional_1_3_3_1"
                and ev_res["has_rings"]
                and ev_res["has_segments"]
            )
            if both_modes_present:
                net_cache = {
                    "phase_reversals": ev_res["phase_reversals"],
                    "wpli_matrix": ev_res["wpli_matrix"],
                    "network_type": ev_res["network_type"],
                }
                view_directional = (
                    dict(base_leaf)
                    if ev_res["contact_scope"] == "directional_6_seg"
                    else _evaluate_hemisphere_channel_map(
                        hemi,
                        active_chs,
                        session_label=s_lbl,
                        visit_key=best_s_obj["visit_key"],
                        stim_state=best_s_obj["stim_state"],
                        scope_override="segments_only",
                        precomputed_network=net_cache,
                    )
                )
                view_rings = (
                    dict(base_leaf)
                    if ev_res["contact_scope"] == "ring_4"
                    else _evaluate_hemisphere_channel_map(
                        hemi,
                        active_chs,
                        session_label=s_lbl,
                        visit_key=best_s_obj["visit_key"],
                        stim_state=best_s_obj["stim_state"],
                        scope_override="rings_only",
                        precomputed_network=net_cache,
                    )
                )
                ev_res["mode_views"] = {
                    "directional": view_directional,
                    "rings": view_rings,
                }
            else:
                ev_res["mode_views"] = {}

            ev_res["sessions"] = [dict(base_leaf)]
            ev_res["n_sessions"] = len(s_list)
            results_by_hemi[hemi] = ev_res

        return {
            "schema_version": MCR_SCHEMA_VERSION,
            "algorithm_version": MCR_ALGORITHM_VERSION,
            "hemispheres": results_by_hemi,
            "params": {
                "field_name": str(p.get("field_name", "") or ""),
                "method": requested_method,
                "experimental_extensions_enabled": (
                    experimental_extensions_enabled
                ),
                "selected_extension_protocol_id": (
                    selected_extension_protocol_id
                ),
                "extended_8contact": extended_8contact,
                "ring_anchor_mode": ring_anchor_mode,
                "feature_mode": feature_mode,
                "feature_definition": feature_definition,
                "contact_scope": contact_scope,
                "similarity_mode": similarity_mode,
                "freq_band": beta_band,
                "min_peak_height": min_peak_height,
                "aperiodic_mode": aperiodic_mode,
                "opt_model": opt_model,
                "max_n_peaks": max_n_peaks,
                "fooof_f_max": fooof_hi,
                "percentile_threshold": percentile_threshold,
                "prolonged_burst_ms": prolonged_burst_ms,
                "window_sec": window_sec,
                "step_sec": step_sec,
                "distance_exponent": distance_exponent,
                "exp_decay_rate": exp_decay_rate,
                "strelow_horiz_mm": strelow_horiz_override,
                "strelow_variant": strelow_variant,
                "excluded_pairs": sorted(excluded_pairs),
                "channel_overrides": raw_channel_overrides,
                "lead_model_overrides": lead_model_overrides or {},
            },
        }

    @classmethod
    def resolve_percept_compatible_sensing_pair(
        cls,
        contact_label: str,
        flagged_contacts: dict = None,
    ) -> dict:
        """
        Resolve Medtronic Percept™ PC / RC hardware-compatible bipolar sensing
        pair(s)
        for a candidate monopolar/directional stimulation contact.

        Percept™ BrainSense / aDBS hardware rules require symmetric common-mode
        rejection
        around the active cathode:
          - Level 1 (`1`, `1A`, `1B`, `1C`) -> Symmetric flanking ring pair
            `0-2` (`ZERO_TWO`)
          - Level 2 (`2`, `2A`, `2B`, `2C`) -> Symmetric flanking ring pair
            `1-3` (`ONE_THREE`)
          - Distal tip `0` / Proximal ring `3` -> Cannot be symmetrically
            sandwiched;
            simultaneous closed-loop aDBS sensing on the stimulated level is
            hardware-blocked
            (distant passive pair `1-3` or `0-2` only, or shift cathode to level
            `1` / `2`).
        """
        raw_lbl = str(contact_label or "").strip().upper()
        flagged_map = {
            str(k).strip().upper(): int(v)
            for k, v in (flagged_contacts or {}).items()
            if v is not None
        }

        # Extract numeric ring level ('0', '1', '2', '3')
        m_lvl = re.match(r"^([0-3])([ABC])?$", raw_lbl)
        if not m_lvl:
            return {
                "contact": raw_lbl or "?",
                "level": None,
                "adbs_compatible": False,
                "recommended_pair": "N/A",
                "percept_json_code": "",
                "flanking_rings": (),
                "tablet_instruction": (
                    "Select a valid ring/segment contact "
                    "(0, 1/1a-c, 2/2a-c, 3)."
                ),
                "hardware_note": "Unrecognized contact label.",
                "impedance_warning": "",
            }

        lvl = m_lvl.group(1)
        seg = m_lvl.group(2) or ""
        disp_contact = f"{lvl}{seg.lower()}" if seg else lvl

        if lvl == "1":
            pair_lbl = "0–2"
            json_code = "ZERO_TWO"
            flanking = ("0", "2")
            adbs_ok = True
            hw_note = (
                f"Symmetric sandwich around Level 1 ({disp_contact}⁻ → Case⁺) "
                "cancels common-mode stimulation pulses for simultaneous "
                "250 Hz Streaming & Dual/Single-Threshold aDBS."
            )
            tablet_inst = (
                f"Program Stim: {disp_contact}⁻ → Case⁺  |  "
                "Configure BrainSense Pair: 0–2"
            )
        elif lvl == "2":
            pair_lbl = "1–3"
            json_code = "ONE_THREE"
            flanking = ("1", "3")
            adbs_ok = True
            hw_note = (
                f"Symmetric sandwich around Level 2 ({disp_contact}⁻ → Case⁺) "
                "cancels common-mode stimulation pulses for simultaneous "
                "250 Hz Streaming & Dual/Single-Threshold aDBS."
            )
            tablet_inst = (
                f"Program Stim: {disp_contact}⁻ → Case⁺  |  "
                "Configure BrainSense Pair: 1–3"
            )
        elif lvl == "0":
            pair_lbl = "1–3 (Asymmetric / Passive Only)"
            json_code = "ONE_THREE"
            flanking = ("1", "3")
            adbs_ok = False
            hw_note = (
                "Distal tip Contact 0 cannot be symmetrically flanked — "
                "simultaneous closed-loop BrainSense / aDBS during 0⁻ "
                "monopolar stimulation is blocked on Percept™. Consider "
                "adjacent Level 1 / 1a–c if aDBS is planned."
            )
            tablet_inst = (
                "cDBS Only on 0⁻ → Case⁺ "
                "(or shift cathode to Level 1 + Sense 0–2 for aDBS)"
            )
        else:
            pair_lbl = "0–2 (Asymmetric / Passive Only)"
            json_code = "ZERO_TWO"
            flanking = ("0", "2")
            adbs_ok = False
            hw_note = (
                "Proximal ring Contact 3 cannot be symmetrically flanked — "
                "simultaneous closed-loop BrainSense / aDBS during 3⁻ "
                "monopolar stimulation is blocked on Percept™. Consider "
                "adjacent Level 2 / 2a–c if aDBS is planned."
            )
            tablet_inst = (
                "cDBS Only on 3⁻ → Case⁺ "
                "(or shift cathode to Level 2 + Sense 1–3 for aDBS)"
            )

        imp_warnings = []
        if raw_lbl in flagged_map:
            imp_warnings.append(
                f"Stim contact {disp_contact} has abnormal impedance "
                f"({flagged_map[raw_lbl]:,} Ω)"
            )
        for fl_r in flanking:
            if fl_r in flagged_map:
                imp_warnings.append(
                    f"Flanking sense ring {fl_r} has abnormal impedance "
                    f"({flagged_map[fl_r]:,} Ω)"
                )
                adbs_ok = False

        return {
            "contact": disp_contact,
            "level": int(lvl),
            "adbs_compatible": adbs_ok,
            "recommended_pair": pair_lbl,
            "percept_json_code": json_code,
            "flanking_rings": flanking,
            "tablet_instruction": tablet_inst,
            "hardware_note": hw_note,
            "impedance_warning": " · ".join(imp_warnings),
        }

    @classmethod
    def fuse_mcr_with_therapeutic_window(
        cls,
        ranking_rows: list,
        tw_entries: list,
    ) -> list:
        """Join MCR contact rows with bedside therapeutic-window measurements.

        Preserves nullable LFP ranks/scores when MCR estimates are unavailable
        or split, and retains bedside `tw_entries` even when a tested contact
        has no numeric LFP estimate.
        """

        def _to_pos_float(val: Any) -> float | None:
            if (
                val is None
                or val == ""
                or (isinstance(val, float) and np.isnan(val))
            ):
                return None
            try:
                fv = float(val)
                return fv if np.isfinite(fv) and fv >= 0.0 else None
            except (TypeError, ValueError):
                return None

        tw_lookup: dict[str, dict[str, Any]] = {}
        tw_order: list[str] = []
        for item in tw_entries or []:
            if not isinstance(item, dict):
                continue
            c_key = str(item.get("Contact") or "").strip().upper()
            if c_key:
                if c_key not in tw_lookup:
                    tw_order.append(c_key)
                tw_lookup[c_key] = item

        seen_contacts: set[str] = set()
        combined_rows: list[dict[str, Any]] = []
        for row in ranking_rows or []:
            if not isinstance(row, dict):
                continue
            c_lbl = str(row.get("Contact") or row.get("contact") or "").strip()
            if not c_lbl:
                continue
            seen_contacts.add(c_lbl.upper())
            combined_rows.append(row)
        for c_extra in tw_order:
            if c_extra not in seen_contacts:
                combined_rows.append(
                    {"contact": c_extra, "rank": None, "rel_pct": None}
                )

        fused = []
        for row in combined_rows:
            c_lbl = str(row.get("Contact") or row.get("contact") or "").strip()
            c_up = c_lbl.upper()
            raw_sc = row.get(
                "CompositeScore",
                row.get(
                    "composite_score",
                    row.get("rel_pct", row.get("Score", row.get("score"))),
                ),
            )
            lfp_score: float | None = None
            if raw_sc is not None and raw_sc != "":
                try:
                    sc_f = float(raw_sc)
                    if np.isfinite(sc_f):
                        lfp_score = sc_f
                except (TypeError, ValueError):
                    lfp_score = None

            raw_rk = row.get("Rank", row.get("rank"))
            lfp_rank: int | None = None
            if raw_rk is not None and raw_rk != "":
                try:
                    lfp_rank = int(raw_rk)
                except (TypeError, ValueError):
                    lfp_rank = None

            tw_in = tw_lookup.get(c_up, {})
            eff_ma = _to_pos_float(
                tw_in.get("Effect_mA", tw_in.get("EffectThreshold_mA"))
            )
            se_ma = _to_pos_float(
                tw_in.get("SE_mA", tw_in.get("SideEffectThreshold_mA"))
            )
            se_type = str(tw_in.get("SE_Type") or "").strip()

            tw_ma = None
            tw_class = "Unassessed"
            clin_rec = "Pending bedside testing"
            combined_utility: float | None = lfp_score

            if (
                eff_ma is not None
                and se_ma is not None
                and (eff_ma > 0.0 or se_ma > 0.0)
            ):
                tw_ma = round(se_ma - eff_ma, 2)
                if tw_ma >= 2.0:
                    tw_class = "Wide TW (≥2.0 mA)"
                    if lfp_score is not None and lfp_rank is not None:
                        combined_utility = (
                            lfp_score * 1.15 + min(tw_ma, 4.0) * 5.0
                        )
                        clin_rec = (
                            "Wide bedside TW (≥2.0 mA) + top-tier LFP estimate"
                            if lfp_rank <= 3
                            else "Wide bedside TW (≥2.0 mA)"
                        )
                    else:
                        combined_utility = None
                        clin_rec = "Wide bedside TW (≥2.0 mA)"
                elif tw_ma >= 1.0:
                    tw_class = "Moderate TW (1.0–1.9 mA)"
                    combined_utility = (
                        lfp_score * 1.0 + tw_ma * 3.0
                        if lfp_score is not None
                        else None
                    )
                    clin_rec = (
                        "Moderate bedside TW "
                        "(monitor capsule/dysarthria margin)"
                    )
                elif tw_ma > 0.0:
                    tw_class = "Narrow TW (<1.0 mA)"
                    combined_utility = (
                        lfp_score * 0.45 if lfp_score is not None else None
                    )
                    clin_rec = "Caution: Narrow bedside TW (<1.0 mA)"
                else:
                    tw_class = "No Window (≤0 mA)"
                    combined_utility = 0.0 if lfp_score is not None else None
                    clin_rec = (
                        "Avoid: Side-effect at or below efficacy threshold"
                    )
            elif se_ma is not None and se_ma > 0.0 and eff_ma is None:
                tw_class = f"Side Effect at {se_ma:.1f} mA"
                clin_rec = "Record efficacy onset (mA) to compute TW"

            sense_compat = cls.resolve_percept_compatible_sensing_pair(c_up)
            fused.append(
                {
                    "LFP_Rank": lfp_rank,
                    "Contact": c_lbl,
                    "LFP_Score": (
                        round(lfp_score, 1) if lfp_score is not None else None
                    ),
                    "Effect_mA": eff_ma,
                    "SE_mA": se_ma,
                    "TW_mA": tw_ma,
                    "TW_Class": tw_class,
                    "SE_Type": se_type,
                    "Sense_Pair": sense_compat["recommended_pair"],
                    "aDBS_Ready": sense_compat["adbs_compatible"],
                    "Combined_Utility": (
                        round(combined_utility, 2)
                        if combined_utility is not None
                        else None
                    ),
                    "Clinical_Recommendation": clin_rec,
                }
            )
        return fused
