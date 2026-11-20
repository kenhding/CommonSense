"""

4-Tab 3D Monopolar Contact Review (MCR) Workbench & Interactive SVG/JS Lead View
Module (Layer 3 — UI).

"""

import html
import json
import re
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from core.asset_loader import (
    load_asset_text,
    load_html_fragments,
    render_html_template,
)
from core.config import (
    BEDSIDE_SIDE_EFFECT_TYPES,
    BIOMARKER_BAND_LABELS,
    MEDTRONIC_LEAD_SPECS,
    ViewMixinHost,
    resolve_biomarker_band_spec,
    resolve_canonical_mcr_method,
    resolve_lead_spec,
)
from core.i18n import localize_plotly_figure, tr_html_fragment, tr_text
from core.plot_style import OKABE_ITO_PALETTE, is_colorblind_safe_active
from core.session_store import (
    KEY_ACTIVE_DATASET_FP,
    SessionStateStore,
    normalize_dataset_fingerprint,
)
from plotly.subplots import make_subplots
from processor import DataProcessor


def _format_mcr_method_short_label(method_key: str) -> str:
    """Return localized human-readable MCR method badge label."""
    return {
        "behnke": "Behnke",
        "strelow": "Strelow",
        "busch": "Busch",
        "strelow_ring": tr_text("Strelow Ring"),
        "muller_ring": "Muller",
        "behnke_ring_normalized": tr_text("Behnke Ring (Exp.)"),
    }.get(method_key, method_key.replace("_", " ").title())


class MonopolarReviewView(ViewMixinHost):
    """4-tab 3D Monopolar Contact Review (MCR) workbench and SVG lead view."""

    _CACHED_LEAD_SVG_TEMPLATES = {}

    def display_monopolar_review_settings(self, field_name: str) -> dict:
        """

        Render the Tier 1 Top-Level Clinical Workbench Toolbar for Multi-Contact
        Monopolar Review (MCR)
        (Projection Algorithm, Target Biomarker & Scope, and Lead Geometry
        Guide), while pre-reading
        Tier 2 Step-Local Global Baseline (Step 1 FOOOF/Burst & Step 2 Spatial
        Kernel) and Tier 3
        Per-Channel FOOOF Overrides from `st.session_state` on the same
        Streamlit rerun pass.

        Published Projection Rules & Optional CommonSense Extensions:
        - Behnke Inverse-Square (`1/d²`, 2025/2026): Unnormalized 3D midpoint
          inverse-square sum across compatible bipolar pairs (default).
        - Strelow-Weighted Beta Estimate (`1/d`, 2022): Endpoint-only `1/d`
          weighted average (projection step only; not full hierarchical DETEC).
        - Busch Frequency-Ratio Projection (2023): Frequency-by-frequency
          directional share (`P_1d2d(f) / mean_q P_1q2q(f)`) multiplied by
          flanking ring spectrum (`P_02(f)` or `P_13(f)`).
        - Exploratory Equal-Weight Aggregate & Ring-Anchored
          (`RING×SEG`) Calibration: Explicit CommonSense software extensions.

        """
        tb_scope, tb_tune = st.columns([7.8, 4.2], vertical_alignment="bottom")

        ext_toggle_key = f"{field_name}_mcr_experimental_extensions"
        method_state_key = f"{field_name}_mcr_method"
        last_std_key = f"{field_name}_mcr_last_standard_method"
        ext_proto_key = f"{field_name}_mcr_extension_protocol"
        scope_pill_key = f"{field_name}_mcr_scope_pill"
        legacy_scope_key = f"{field_name}_mcr_contact_scope"
        last_method_key = f"_{field_name}_mcr_last_method_seen"
        last_scope_key = f"_{field_name}_mcr_last_scope_seen"

        seg_method_options = [
            "Multi-Method Comparison & Agreement (Default)",
            "Behnke Inverse-Square (2025)",
            "Strelow-Weighted Beta Estimate (2022)",
            "Busch Frequency-Ratio Projection (2023)",
            "Exploratory Equal-Weight Aggregate",
        ]
        ring_std_options = [
            "Multi-Method Comparison & Agreement (Default)",
            "Strelow-Derived Ring-Level Estimate (4 Rings)",
            "Muller Pattern-Based Ring Estimate (4 Rings, 2025)",
            "Exploratory Equal-Weight Aggregate",
        ]
        standard_method_options = list(
            dict.fromkeys(seg_method_options + ring_std_options)
        )
        exp_behnke_label = (
            "Behnke-derived normalized ring estimate — Experimental"
        )
        canon_state_map = {
            "behnke": "Behnke Inverse-Square (2025)",
            "strelow": "Strelow-Weighted Beta Estimate (2022)",
            "busch": "Busch Frequency-Ratio Projection (2023)",
            "strelow_ring": "Strelow-Derived Ring-Level Estimate (4 Rings)",
            "muller_ring": (
                "Muller Pattern-Based Ring Estimate (4 Rings, 2025)"
            ),
            "comparison": seg_method_options[0],
        }

        def _normalize_method_state(ext_on: bool) -> None:
            valid_m = (
                standard_method_options + [exp_behnke_label]
                if ext_on
                else list(standard_method_options)
            )
            cur_m = st.session_state.get(method_state_key)
            if cur_m is not None and cur_m not in valid_m:
                cur_c = resolve_canonical_mcr_method(cur_m)
                if cur_c == "behnke_ring_normalized":
                    saved_s = st.session_state.get(last_std_key)
                    st.session_state[method_state_key] = (
                        exp_behnke_label
                        if ext_on
                        else (
                            saved_s
                            if saved_s in standard_method_options
                            else seg_method_options[0]
                        )
                    )
                else:
                    st.session_state[method_state_key] = canon_state_map.get(
                        cur_c, seg_method_options[0]
                    )

        _normalize_method_state(bool(st.session_state.get(ext_toggle_key)))

        ring_canon_ids = (
            "strelow_ring",
            "muller_ring",
            "behnke_ring_normalized",
        )
        seg_only_canon_ids = ("behnke", "strelow", "busch", "behnke_8contact")
        norm_m = st.session_state.get(method_state_key)
        norm_c = resolve_canonical_mcr_method(norm_m) if norm_m else ""
        legacy_sc = str(st.session_state.get(legacy_scope_key, "") or "")
        prev_seen_m = st.session_state.get(last_method_key)
        scope_codes = ("scope_segments", "scope_rings")
        if "Ring Levels Only" in legacy_sc:
            target_pill = "scope_rings"
        elif norm_m is not None and (
            scope_pill_key not in st.session_state or norm_m != prev_seen_m
        ):
            if norm_c in ring_canon_ids:
                target_pill = "scope_rings"
            elif (
                norm_c not in seg_only_canon_ids
                and st.session_state.get(scope_pill_key) in scope_codes
            ):
                target_pill = str(st.session_state[scope_pill_key])
            else:
                target_pill = "scope_segments"
        elif st.session_state.get(scope_pill_key) in scope_codes:
            target_pill = str(st.session_state[scope_pill_key])
        elif st.session_state.get(last_scope_key) in scope_codes:
            target_pill = str(st.session_state[last_scope_key])
        else:
            target_pill = "scope_segments"
        st.session_state[scope_pill_key] = target_pill

        scope_label_map = {
            "scope_segments": tr_text("6 Segments (1A–2C)"),
            "scope_rings": tr_text("4 Rings (0–3)"),
        }
        with tb_scope:
            sel_scope_raw = st.segmented_control(
                ":material/layers: Contact Scope",
                options=list(scope_codes),
                format_func=scope_label_map.__getitem__,
                key=scope_pill_key,
                help=(
                    "Rank the 6 directional segments (1A–2C, compatible with "
                    "0–2 / 1–3 home sensing) or switch to 4 omnidirectional "
                    "ring levels (0–3)."
                ),
            )
        sel_scope = (
            sel_scope_raw if sel_scope_raw in scope_codes else target_pill
        )

        default_code = SessionStateStore(
            st.session_state
        ).get_default_band_code()
        default_spec = resolve_biomarker_band_spec(default_code)
        band_options = list(BIOMARKER_BAND_LABELS)
        default_band_idx = (
            band_options.index(default_spec.label)
            if default_spec.label in band_options
            else 0
        )
        preset_key = f"{field_name}_mcr_band_preset"
        custom_key = f"{field_name}_mcr_band_custom"
        freq_band_key = f"{field_name}_mcr_freq_band"
        fmax_key = f"{field_name}_mcr_fooof_fmax"

        def _sync_mcr_band_from_preset(
            p_key=preset_key,
            c_key=custom_key,
            fb_key=freq_band_key,
            fm_key=fmax_key,
        ):
            sel_sp = resolve_biomarker_band_spec(st.session_state.get(p_key))
            if sel_sp.code == "custom":
                c_v = st.session_state.get(c_key, (13.0, 30.0))
                b_pair = (
                    (float(c_v[0]), float(c_v[1]))
                    if isinstance(c_v, (tuple, list)) and len(c_v) == 2
                    else (13.0, 30.0)
                )
            else:
                b_pair = (float(sel_sp.f_low), float(sel_sp.f_high))
            st.session_state[fb_key] = b_pair
            cur_fmax = float(st.session_state.get(fm_key, 45.0) or 45.0)
            if b_pair[1] + 5.0 > cur_fmax:
                st.session_state[fm_key] = min(95, int(b_pair[1] + 5.0))

        with tb_tune:
            with self._popover_or_expander(":material/tune: Biomarker & Tune"):
                st.markdown(
                    "**:material/tune: Target Biomarker & Calibration**"
                )
                sel_band_lbl = st.selectbox(
                    "Target Frequency Band",
                    options=band_options,
                    index=default_band_idx,
                    key=preset_key,
                    on_change=_sync_mcr_band_from_preset,
                    help=(
                        "Select canonical oscillatory frequency band or "
                        "define a custom Hz range for monopolar contact "
                        "ranking."
                    ),
                )
                sel_band_spec = resolve_biomarker_band_spec(sel_band_lbl)
                if sel_band_spec.code == "custom":
                    st.slider(
                        "Custom Target Band (Hz)",
                        min_value=1.0,
                        max_value=95.0,
                        value=(13.0, 30.0),
                        step=0.5,
                        key=custom_key,
                        on_change=_sync_mcr_band_from_preset,
                        help=(
                            "Custom frequency integration bounds (Hz) for "
                            "contact ranking."
                        ),
                    )
                feat_label = st.selectbox(
                    "Primary ranking biomarker",
                    options=[
                        "FOOOF Periodic Power (1/f removed)",
                        "FOOOF Periodic Beta (13–35 Hz, Charité)",
                        "Pathological Long-Burst Occupancy",
                        "Raw Total Band Power (uncorrected)",
                        "Peak-Free Complexity Fallback (1/f Exponent + LZC)",
                    ],
                    index=0,
                    key=f"{field_name}_mcr_feature_mode",
                    help=(
                        "Separates the fitted aperiodic background from "
                        "periodic spectral components; contact geometry and "
                        "sensing differences may still affect estimates."
                    ),
                )
                anchor_label = st.selectbox(
                    "Ring-level calibration",
                    options=[
                        "Published Unanchored Projection (Default)",
                        "CommonSense Ring-Anchored Extension (RING×SEG)",
                    ],
                    index=0,
                    key=f"{field_name}_mcr_ring_anchor_mode",
                    help=(
                        "Published Behnke and Strelow equations evaluate "
                        "unanchored projections; Ring-Anchored (RING×SEG) is "
                        "an optional CommonSense calibration extension."
                    ),
                )
                experimental_extensions_enabled = bool(
                    st.toggle(
                        "Experimental method extensions",
                        key=ext_toggle_key,
                        help=(
                            "Show verified research extensions for additional "
                            "recording layouts. Results are labelled "
                            "experimental."
                        ),
                    )
                )
                _normalize_method_state(experimental_extensions_enabled)
                ring_method_options = (
                    ring_std_options + [exp_behnke_label]
                    if experimental_extensions_enabled
                    else list(ring_std_options)
                )
                method_options = (
                    ring_method_options
                    if sel_scope == "scope_rings"
                    else list(seg_method_options)
                )
                if (
                    method_state_key in st.session_state
                    and st.session_state.get(method_state_key)
                    not in method_options
                ):
                    saved_std_m = st.session_state.get(last_std_key)
                    st.session_state[method_state_key] = (
                        saved_std_m
                        if saved_std_m in method_options
                        else method_options[0]
                    )
                method_label = st.selectbox(
                    "Projection method override",
                    options=method_options,
                    index=0,
                    key=method_state_key,
                    help=(
                        "All eligible estimators run automatically and default "
                        "to consensus. Optionally pin a single estimator for "
                        "tie-breaking or sensitivity checks."
                    ),
                )
        st.session_state[last_method_key] = str(method_label)
        st.session_state[last_scope_key] = sel_scope
        if sel_scope == "scope_rings":
            if experimental_extensions_enabled:
                st.caption(
                    ":material/layers: **4-Ring Scope (`0, 1, 2, 3`):** "
                    "**Strelow Ring** (`6-Pair Endpoint 1/d`) · "
                    "**Muller** (`Pattern Matrix & Tree, 2025`) · "
                    "**Behnke Ring** (`3-Pair 1/d² — Experimental`)."
                )
            else:
                st.caption(
                    ":material/layers: **4-Ring Scope (`0, 1, 2, 3`):** "
                    "**Strelow Ring** (`6-Pair Endpoint 1/d`) · "
                    "**Muller** (`Pattern Matrix & Tree, 2025`)."
                )
        else:
            st.caption(
                ":material/tune: **6-Segment Scope (`1A–2C`, `0` & `3` Omni "
                "Rings Excluded):** **Behnke** (`3D 1/d²`) · **Strelow** "
                "(`Endpoint 1/d`) · **Busch** (`Vertical×Ring`)."
            )

        method = resolve_canonical_mcr_method(method_label)
        if (
            method == "behnke_ring_normalized"
            and experimental_extensions_enabled
        ):
            selected_extension_protocol_id = (
                "commonsense_behnke_derived_ring3_normalized_v1"
            )
            st.session_state[ext_proto_key] = selected_extension_protocol_id
        else:
            if str(method_label) in standard_method_options:
                st.session_state[last_std_key] = str(method_label)
            selected_extension_protocol_id = None
            st.session_state.pop(ext_proto_key, None)

        ring_anchor_mode = (
            "auto"
            if (
                "Ring-Anchored" in str(anchor_label)
                or str(anchor_label).strip().lower() == "auto"
            )
            else "off"
        )

        if "13–35" in str(feat_label):
            feature_mode = "fooof_periodic_13_35"
        elif "Burst" in str(feat_label):
            feature_mode = "burst_long_pct"
        elif "Raw" in str(feat_label):
            feature_mode = "raw_beta"
        elif "Fallback" in str(feat_label):
            feature_mode = "complexity_fallback"
        else:
            feature_mode = "fooof_periodic_13_30"

        if "Directional Segments Only" in legacy_sc:
            contact_scope = "segments_only"
        elif sel_scope == "scope_rings":
            contact_scope = "rings_only"
        else:
            contact_scope = "all"

        # ── Pre-read Tier 2 Step 1 & Step 2 Global Baseline from session ──
        if sel_band_spec.code == "custom":
            c_raw = st.session_state.get(custom_key, (13.0, 30.0))
            preset_band = (
                (float(c_raw[0]), float(c_raw[1]))
                if isinstance(c_raw, (list, tuple)) and len(c_raw) == 2
                else (13.0, 30.0)
            )
        elif "13–35" in str(feat_label) and sel_band_spec.code == "beta_13_30":
            preset_band = (13.0, 35.0)
        else:
            preset_band = (
                float(sel_band_spec.f_low),
                float(sel_band_spec.f_high),
            )

        raw_band = st.session_state.get(freq_band_key, preset_band)
        if isinstance(raw_band, (list, tuple)) and len(raw_band) == 2:
            freq_band = (float(raw_band[0]), float(raw_band[1]))
        else:
            freq_band = preset_band

        min_peak_height = float(
            st.session_state.get(f"{field_name}_mcr_min_pk", 0.08) or 0.08
        )
        aperiodic_mode_lbl = str(
            st.session_state.get(f"{field_name}_mcr_ap_mode", "Fixed (1/f^χ)")
        )
        opt_model_lbl = str(
            st.session_state.get(
                f"{field_name}_mcr_opt_model", "BIC Peak Model Selection"
            )
        )
        max_n_peaks = int(
            st.session_state.get(f"{field_name}_mcr_max_pks", 3) or 3
        )
        fooof_f_max = float(
            st.session_state.get(f"{field_name}_mcr_fooof_fmax", 45.0) or 45.0
        )
        percentile_threshold = float(
            st.session_state.get(f"{field_name}_mcr_burst_pct", 75.0) or 75.0
        )
        prolonged_burst_ms = float(
            st.session_state.get(f"{field_name}_mcr_burst_ms", 400.0) or 400.0
        )

        sim_label = str(
            st.session_state.get(
                f"{field_name}_mcr_similarity_mode",
                "Inverse Distance (1 / d^α)",
            )
        )
        distance_exponent = float(
            st.session_state.get(f"{field_name}_mcr_dist_exp", 2.0) or 2.0
        )
        excluded_pairs = list(
            st.session_state.get(f"{field_name}_mcr_excluded_pairs", []) or []
        )

        similarity_mode = (
            "exp_neg_distance"
            if "Exponential" in str(sim_label)
            else "inverse_distance"
        )
        aperiodic_mode = (
            "knee" if "Knee" in str(aperiodic_mode_lbl) else "fixed"
        )
        opt_model = "bic" if "BIC" in str(opt_model_lbl) else "default"

        # ── Pre-read Tier 3 Per-Channel FOOOF Overrides from st.session_state
        store_key = f"{field_name}_mcr_channel_overrides_store"
        raw_store = st.session_state.get(store_key, {})
        channel_overrides = {}
        if isinstance(raw_store, dict):
            for k_ovr, v_ovr in raw_store.items():
                if isinstance(v_ovr, dict) and v_ovr.get("enabled", True):
                    channel_overrides[str(k_ovr)] = dict(v_ovr)

        # Also check any mounted per-channel toggle keys in st.session_state
        en_prefix = f"{field_name}_mcr_ovr_en_"
        for k_st, v_st in list(st.session_state.items()):
            if isinstance(k_st, str) and k_st.startswith(en_prefix):
                suffix = k_st[len(en_prefix) :]  # "{hemi}_{pcode}"
                if "_" not in suffix:
                    continue
                hemi_part, pcode_part = suffix.split("_", 1)
                ovr_id = f"{hemi_part}:{pcode_part}"
                if bool(v_st):
                    ch_ap_lbl = st.session_state.get(
                        f"{field_name}_mcr_ovr_ap_{suffix}", aperiodic_mode_lbl
                    )
                    ch_opt_lbl = st.session_state.get(
                        f"{field_name}_mcr_ovr_opt_{suffix}", opt_model_lbl
                    )
                    ch_min_pk = float(
                        st.session_state.get(
                            f"{field_name}_mcr_ovr_minpk_{suffix}",
                            min_peak_height,
                        )
                    )
                    ch_fmax = float(
                        st.session_state.get(
                            f"{field_name}_mcr_ovr_fmax_{suffix}", fooof_f_max
                        )
                    )
                    ch_max_pks = int(
                        st.session_state.get(
                            f"{field_name}_mcr_ovr_maxpks_{suffix}", max_n_peaks
                        )
                    )
                    channel_overrides[ovr_id] = {
                        "enabled": True,
                        "hemisphere": hemi_part,
                        "pair_code": pcode_part,
                        "aperiodic_mode": "knee"
                        if "Knee" in str(ch_ap_lbl)
                        else "fixed",
                        "opt_model": "bic"
                        if "BIC" in str(ch_opt_lbl)
                        else "default",
                        "min_peak_height": ch_min_pk,
                        "fooof_f_max": ch_fmax,
                        "max_n_peaks": ch_max_pks,
                    }
                else:
                    channel_overrides.pop(ovr_id, None)

        raw_lead_ovr = st.session_state.get(
            f"{field_name}_mcr_lead_model_overrides", {}
        )
        lead_model_overrides = (
            dict(raw_lead_ovr) if isinstance(raw_lead_ovr, dict) else {}
        )
        for h_ovr in ("Left", "Right"):
            sel_ovr_k = f"{field_name}_mcr_lead_ovr_{h_ovr}"
            sel_ovr_v = st.session_state.get(sel_ovr_k)
            if sel_ovr_v and str(sel_ovr_v) != "— Select Lead Model —":
                lead_model_overrides[h_ovr] = str(sel_ovr_v)

        return {
            "field_name": field_name,
            "method": method,
            "experimental_extensions_enabled": bool(
                experimental_extensions_enabled
            ),
            "selected_extension_protocol_id": selected_extension_protocol_id,
            "ring_anchor_mode": ring_anchor_mode,
            "feature_mode": feature_mode,
            "contact_scope": contact_scope,
            "similarity_mode": similarity_mode,
            "freq_band": tuple(freq_band),
            "min_peak_height": float(min_peak_height),
            "aperiodic_mode": aperiodic_mode,
            "opt_model": opt_model,
            "max_n_peaks": int(max_n_peaks),
            "fooof_f_max": float(fooof_f_max),
            "percentile_threshold": float(percentile_threshold),
            "prolonged_burst_ms": float(prolonged_burst_ms),
            "distance_exponent": float(distance_exponent),
            "excluded_pairs": list(excluded_pairs),
            "channel_overrides": channel_overrides,
            "lead_model_overrides": lead_model_overrides,
        }

    @staticmethod
    def _format_mcr_method_reason(method_obj: dict) -> str:
        """Translate canonical MCR method reason_codes and missing_pairs."""
        if not isinstance(method_obj, dict):
            return tr_text("Estimate unavailable")
        r_codes = list(method_obj.get("reason_codes") or [])
        m_pairs = list(method_obj.get("missing_pairs") or [])
        reason_map = {
            "missing_segment_recordings": tr_text("Missing segment recordings"),
            "missing_ring_recordings": tr_text("Missing ring recordings"),
            "missing_ring_pairs": tr_text(
                "Missing required adjacent ring pairs — full 6-pair "
                "BrainSense Survey montage required for ring contact ranking"
            ),
            "missing_adjacent_ring_pairs": tr_text(
                "Required recordings unavailable"
            ),
            "behnke_ring_requires_linear_spectral_density": tr_text(
                "Behnke-derived normalized ring estimate requires linear "
                "raw or periodic spectral power (μV²/Hz)"
            ),
            "experimental_extension_disabled": tr_text(
                "Enable Experimental method extensions to evaluate this "
                "research protocol"
            ),
            "scope_incompatible_with_ring_extension": tr_text(
                "Not applicable to directional segment scope"
            ),
            "virtual_proxy_excluded": tr_text(
                "Virtual KVL ring proxies are excluded from published "
                "contact ranking"
            ),
            "missing_horizontal_segment_recordings": tr_text(
                "Missing horizontal segment recordings"
            ),
            "missing_vertical_segment_recordings": tr_text(
                "Missing vertical segment recordings"
            ),
            "missing_vertical_pairs": tr_text(
                "Missing vertical segment recordings"
            ),
            "missing_required_pairs": tr_text(
                "Missing required bipolar recordings"
            ),
            "not_applicable_ring_scope": tr_text(
                "Not applicable to ring-only contact scope"
            ),
            "ring_only_not_applicable": tr_text(
                "Not applicable to ring-only contact scope"
            ),
            "not_applicable_directional_scope": tr_text(
                "Not applicable to directional segment scope"
            ),
            "behnke_ring_only_disabled": tr_text(
                "Behnke is unavailable for ring-only recordings"
            ),
            "behnke_ring_only_unavailable": tr_text(
                "Behnke is unavailable for ring-only recordings"
            ),
            "no_beta_support": tr_text(
                "No periodic peak support in target frequency band"
            ),
            "no_usable_beta_support": tr_text(
                "No periodic peak support in target frequency band"
            ),
            "flatline_or_nan": tr_text(
                "Invalid or flatline signal in required recordings"
            ),
            "non_finite_or_flatline_signal": tr_text(
                "Invalid or flatline signal in required recordings"
            ),
            "zero_vertical_denominator": tr_text(
                "Zero or invalid vertical-segment denominator in target band"
            ),
            "busch_invalid_vertical_denominator_bins": tr_text(
                "Zero or invalid vertical-segment denominator in target band"
            ),
            "busch_requires_spectral_density": tr_text(
                "Insufficient valid frequency bins in target band"
            ),
            "busch_missing_spectral_grid": tr_text(
                "Insufficient valid frequency bins in target band"
            ),
            "insufficient_valid_bins": tr_text(
                "Insufficient valid frequency bins in target band"
            ),
            "no_frequency_bins_in_band": tr_text(
                "Insufficient valid frequency bins in target band"
            ),
            "geometry_unresolved": tr_text(
                "Lead geometry is unknown or conflicting"
            ),
            "unresolved_lead_geometry": tr_text(
                "Lead geometry is unknown or conflicting"
            ),
            "conflicting_lead_metadata": tr_text(
                "Lead geometry is unknown or conflicting"
            ),
            "invalid_geometry": tr_text(
                "Lead geometry is invalid or unsupported"
            ),
        }
        if "missing_segment_recordings" in r_codes:
            return reason_map["missing_segment_recordings"]
        labels = [
            reason_map.get(str(rc), tr_text(str(rc))) for rc in r_codes if rc
        ]
        base_lbl = (
            " · ".join(dict.fromkeys(labels))
            if labels
            else tr_text("Estimate unavailable")
        )
        if m_pairs and len(m_pairs) <= 6:
            pair_disp_map = {
                "01": "0–1",
                "12": "1–2",
                "23": "2–3",
                "02": "0–2",
                "13": "1–3",
                "03": "0–3",
                "1A1B": "1A–1B",
                "1A1C": "1A–1C",
                "1B1C": "1B–1C",
                "2A2B": "2A–2B",
                "2A2C": "2A–2C",
                "2B2C": "2B–2C",
                "1A2A": "1A–2A",
                "1B2B": "1B–2B",
                "1C2C": "1C–2C",
            }
            fmt_p = ", ".join(
                pair_disp_map.get(str(p), str(p)) for p in m_pairs
            )
            return f"{base_lbl} ({fmt_p})"
        return base_lbl

    @staticmethod
    def _on_mcr_global_widget_change(
        field_name: str, param: str, source_hemi: str
    ):
        """
        Synchronize hemisphere-scoped Step 1 / Step 2 global widget changes to
        master key before rerun.
        """
        w_key = f"{field_name}_mcr_{param}_{source_hemi}"
        if w_key in st.session_state:
            val = st.session_state[w_key]
            st.session_state[f"{field_name}_mcr_{param}"] = val
            for h_other in ("Left", "Right"):
                other_k = f"{field_name}_mcr_{param}_{h_other}"
                if other_k != w_key and other_k in st.session_state:
                    st.session_state[other_k] = val

    @staticmethod
    def _on_mcr_channel_override_change(field_name: str, hemi: str, pcode: str):
        """
        Persist per-channel Step 1C FOOOF override changes into session_state
        store before rerun.
        """
        store_key = f"{field_name}_mcr_channel_overrides_store"
        store = dict(st.session_state.get(store_key) or {})
        suffix = f"{hemi}_{pcode}"
        ovr_id = f"{hemi}:{pcode}"
        enabled = bool(
            st.session_state.get(f"{field_name}_mcr_ovr_en_{suffix}", False)
        )
        if not enabled:
            store.pop(ovr_id, None)
            st.session_state[store_key] = store
            return

        base_ap_lbl = str(
            st.session_state.get(f"{field_name}_mcr_ap_mode", "Fixed (1/f^χ)")
        )
        base_opt_lbl = str(
            st.session_state.get(
                f"{field_name}_mcr_opt_model", "BIC Peak Model Selection"
            )
        )
        base_min_pk = float(
            st.session_state.get(f"{field_name}_mcr_min_pk", 0.08) or 0.08
        )
        base_fmax = float(
            st.session_state.get(f"{field_name}_mcr_fooof_fmax", 45.0) or 45.0
        )
        base_max_pks = int(
            st.session_state.get(f"{field_name}_mcr_max_pks", 3) or 3
        )

        prev_entry = store.get(ovr_id) or {}
        ap_lbl = st.session_state.get(
            f"{field_name}_mcr_ovr_ap_{suffix}",
            "Knee (1/(k + f^χ))"
            if prev_entry.get("aperiodic_mode") == "knee"
            else base_ap_lbl,
        )
        opt_lbl = st.session_state.get(
            f"{field_name}_mcr_ovr_opt_{suffix}",
            "Standard Greedy Fit"
            if prev_entry.get("opt_model") == "default"
            else base_opt_lbl,
        )
        min_pk = float(
            st.session_state.get(
                f"{field_name}_mcr_ovr_minpk_{suffix}",
                prev_entry.get("min_peak_height", base_min_pk),
            )
        )
        fmax = float(
            st.session_state.get(
                f"{field_name}_mcr_ovr_fmax_{suffix}",
                prev_entry.get("fooof_f_max", base_fmax),
            )
        )
        max_pks = int(
            st.session_state.get(
                f"{field_name}_mcr_ovr_maxpks_{suffix}",
                prev_entry.get("max_n_peaks", base_max_pks),
            )
        )

        store[ovr_id] = {
            "enabled": True,
            "hemisphere": hemi,
            "pair_code": pcode,
            "aperiodic_mode": "knee" if "Knee" in str(ap_lbl) else "fixed",
            "opt_model": "bic" if "BIC" in str(opt_lbl) else "default",
            "min_peak_height": min_pk,
            "fooof_f_max": fmax,
            "max_n_peaks": max_pks,
        }
        st.session_state[store_key] = store

    @staticmethod
    def _reset_mcr_channel_override(field_name: str, hemi: str, pcode: str):
        """
        Reset a single bipolar channel's FOOOF override back to the Step 1
        Global Baseline.
        """
        store_key = f"{field_name}_mcr_channel_overrides_store"
        store = dict(st.session_state.get(store_key) or {})
        store.pop(f"{hemi}:{pcode}", None)
        st.session_state[store_key] = store
        suffix = f"{hemi}_{pcode}"
        st.session_state[f"{field_name}_mcr_ovr_en_{suffix}"] = False
        for k_sub in ("ap", "opt", "minpk", "fmax", "maxpks"):
            st.session_state.pop(f"{field_name}_mcr_ovr_{k_sub}_{suffix}", None)

    @staticmethod
    def _reset_all_mcr_channel_overrides(field_name: str, hemi: str):
        """
        Reset all per-channel FOOOF overrides in a hemisphere back to the Step 1
        Global Baseline.
        """
        store_key = f"{field_name}_mcr_channel_overrides_store"
        store = dict(st.session_state.get(store_key) or {})
        for k_id in list(store.keys()):
            if str(k_id).startswith(f"{hemi}:"):
                store.pop(k_id, None)
        st.session_state[store_key] = store
        for k_st in list(st.session_state.keys()):
            if isinstance(k_st, str) and k_st.startswith(
                f"{field_name}_mcr_ovr_"
            ):
                if f"_{hemi}_" in k_st:
                    if k_st.startswith(f"{field_name}_mcr_ovr_en_"):
                        st.session_state[k_st] = False
                    else:
                        st.session_state.pop(k_st, None)

    def _render_mcr_step1_global_controls(
        self, field_name: str, hemi: str, h_data: dict
    ):
        """

        Render Tier 2 Step-Local Global Baseline controls inside Step 1
        (`wk_tab2`).
        All bipolar channels inherit this baseline unless overridden in Step 1C.

        """
        f_band = h_data.get("freq_band", (13.0, 30.0))
        ap_mode_cur = h_data.get("aperiodic_mode", "fixed")
        opt_model_cur = h_data.get("opt_model", "bic")
        min_pk_cur = float(h_data.get("min_peak_height", 0.08))
        max_pks_cur = int(h_data.get("max_n_peaks", 3))
        fmax_cur = int(round(float(h_data.get("fooof_f_max", 45.0))))
        burst_pct_cur = int(
            round(float(h_data.get("percentile_threshold", 75.0)))
        )
        burst_ms_cur = int(
            round(float(h_data.get("prolonged_burst_ms", 400.0)))
        )
        n_custom = int(h_data.get("n_custom_overrides", 0))
        custom_pairs = h_data.get("custom_override_pairs", [])

        ap_lbl_cur = (
            "Knee (1/(k + f^χ))" if ap_mode_cur == "knee" else "Fixed (1/f^χ)"
        )
        opt_lbl_cur = (
            "Standard Greedy Fit"
            if opt_model_cur == "default"
            else "BIC Peak Model Selection"
        )

        # Sync hemisphere widget keys from master keys prior to instantiation
        master_defaults = {
            "freq_band": (float(f_band[0]), float(f_band[1])),
            "ap_mode": ap_lbl_cur,
            "opt_model": opt_lbl_cur,
            "min_pk": min_pk_cur,
            "max_pks": max_pks_cur,
            "fooof_fmax": fmax_cur,
            "burst_pct": burst_pct_cur,
            "burst_ms": burst_ms_cur,
        }
        for p_name, def_val in master_defaults.items():
            m_k = f"{field_name}_mcr_{p_name}"
            w_k = f"{field_name}_mcr_{p_name}_{hemi}"
            target_v = st.session_state.get(m_k, def_val)
            if (
                p_name == "opt_model"
                and target_v == "BIC Optimal (ms-specparam)"
            ):
                target_v = "BIC Peak Model Selection"
                st.session_state[m_k] = target_v
            if (
                w_k not in st.session_state
                or st.session_state.get(w_k) != target_v
            ):
                st.session_state[w_k] = target_v

        ovr_tag = (
            f" · {n_custom} Custom Channel Fit(s) Active"
            if n_custom > 0
            else " · All Channels Inherit Global Baseline"
        )
        exp_label = (
            f":material/tune: Adjust Step 1 Global Baseline Parameters — "
            f"{f_band[0]:.0f}–{f_band[1]:.0f} Hz · "
            f"{ap_lbl_cur.split(' ', maxsplit=1)[0]} 1/f · "
            f"{'Model Selection' if opt_model_cur == 'bic' else 'Greedy'} · "
            f"Upper Limit {fmax_cur} Hz{ovr_tag}"
        )
        with st.expander(exp_label, expanded=False):
            r1c1, r1c2, r1c3, r1c4 = st.columns(4)
            with r1c1:
                st.slider(
                    "Target Oscillatory Band (Hz)",
                    min_value=4.0,
                    max_value=90.0,
                    step=1.0,
                    key=f"{field_name}_mcr_freq_band_{hemi}",
                    on_change=self._on_mcr_global_widget_change,
                    args=(field_name, "freq_band", hemi),
                    help=(
                        "Global frequency integration window (e.g., 4–8 Hz "
                        "Theta, 4–12 Hz Theta–Alpha, 13–30 Hz Beta, 60–90 Hz "
                        "Gamma)."
                    ),
                )
            with r1c2:
                st.selectbox(
                    "Global 1/f Aperiodic Mode",
                    options=["Fixed (1/f^χ)", "Knee (1/(k + f^χ))"],
                    key=f"{field_name}_mcr_ap_mode_{hemi}",
                    on_change=self._on_mcr_global_widget_change,
                    args=(field_name, "ap_mode", hemi),
                    help=(
                        "Default 1/f background model for all bipolar pairs "
                        "(can be overridden per pair in Step 1C below)."
                    ),
                )
            with r1c3:
                st.selectbox(
                    "Global BIC Model Selection",
                    options=[
                        "BIC Peak Model Selection",
                        "Standard Greedy Fit",
                    ],
                    key=f"{field_name}_mcr_opt_model_{hemi}",
                    on_change=self._on_mcr_global_widget_change,
                    args=(field_name, "opt_model", hemi),
                    help=(
                        "BIC Peak Model Selection compares candidate 0..K_max "
                        "peak models via Schwarz Bayesian Information "
                        "Criterion."
                    ),
                )
            with r1c4:
                st.slider(
                    "Global Upper Fit Freq f_max (Hz)",
                    min_value=35,
                    max_value=95,
                    step=5,
                    key=f"{field_name}_mcr_fooof_fmax_{hemi}",
                    on_change=self._on_mcr_global_widget_change,
                    args=(field_name, "fooof_fmax", hemi),
                    help=(
                        "Upper frequency bound for fitting the 1/f^χ "
                        "background slope across all channels."
                    ),
                )

            r2c1, r2c2, r2c3, r2c4 = st.columns(4)
            with r2c1:
                st.number_input(
                    "Global Min Peak Height (log10)",
                    min_value=0.02,
                    max_value=0.50,
                    step=0.02,
                    key=f"{field_name}_mcr_min_pk_{hemi}",
                    on_change=self._on_mcr_global_widget_change,
                    args=(field_name, "min_pk", hemi),
                    help=(
                        "Minimum Gaussian peak height above the 1/f background "
                        "floor (log10 units)."
                    ),
                )
            with r2c2:
                st.slider(
                    "Global Max Periodic Peaks",
                    min_value=1,
                    max_value=6,
                    step=1,
                    key=f"{field_name}_mcr_max_pks_{hemi}",
                    on_change=self._on_mcr_global_widget_change,
                    args=(field_name, "max_pks", hemi),
                    help=(
                        "Maximum number of Gaussian periodic peaks fitted "
                        "above the 1/f floor."
                    ),
                )
            with r2c3:
                st.slider(
                    "Hilbert Burst Percentile",
                    min_value=50,
                    max_value=90,
                    step=5,
                    key=f"{field_name}_mcr_burst_pct_{hemi}",
                    on_change=self._on_mcr_global_widget_change,
                    args=(field_name, "burst_pct", hemi),
                )
            with r2c4:
                st.slider(
                    "Prolonged Burst Cutoff (ms)",
                    min_value=200,
                    max_value=800,
                    step=50,
                    key=f"{field_name}_mcr_burst_ms_{hemi}",
                    on_change=self._on_mcr_global_widget_change,
                    args=(field_name, "burst_ms", hemi),
                )
            if n_custom > 0:
                st.caption(
                    (
                        ":material/info: **"
                        f"{n_custom}"
                        " bipolar pair(s)** currently use a per-channel custom "
                        "FOOOF fit in Step 1C: `"
                        f"{', '.join(custom_pairs)}"
                        "`."
                    )
                )

    def _render_mcr_step2_spatial_controls(
        self, field_name: str, hemi: str, h_data: dict
    ):
        """

        Render Tier 2 Step-Local Spatial Projection controls inside Step 2
        (`wk_tab3`)
        right above the W_cb and C_cb heatmaps.

        """
        sim_mode_cur = h_data.get("similarity_mode", "inverse_distance")
        sim_lbl_cur = (
            "Exponential Decay (exp(-α·d))"
            if sim_mode_cur == "exp_neg_distance"
            else "Inverse Distance (1 / d^α)"
        )
        dist_exp_cur = float(h_data.get("distance_exponent", 2.0))
        excl_cur = list(h_data.get("excluded_pairs", []) or [])

        step2_defaults = {
            "similarity_mode": sim_lbl_cur,
            "dist_exp": dist_exp_cur,
            "excluded_pairs": excl_cur,
        }
        for p_name, def_val in step2_defaults.items():
            m_k = f"{field_name}_mcr_{p_name}"
            w_k = f"{field_name}_mcr_{p_name}_{hemi}"
            target_v = st.session_state.get(m_k, def_val)
            if (
                w_k not in st.session_state
                or st.session_state.get(w_k) != target_v
            ):
                st.session_state[w_k] = target_v

        with st.container(border=True):
            sc1, sc2, sc3 = st.columns(
                [3.2, 2.3, 4.5], vertical_alignment="center"
            )
            with sc1:
                st.selectbox(
                    "Step 2 · Euclidean Distance Weighting Kernel",
                    options=[
                        "Inverse Distance (1 / d^α)",
                        "Exponential Decay (exp(-α·d))",
                    ],
                    key=f"{field_name}_mcr_similarity_mode_{hemi}",
                    on_change=self._on_mcr_global_widget_change,
                    args=(field_name, "similarity_mode", hemi),
                    help=(
                        "Matches similarity_calculation in JKBehnke/"
                        "monopolar_directional_beta."
                    ),
                )
            with sc2:
                st.number_input(
                    "Spatial Focal Exponent (α)",
                    min_value=0.5,
                    max_value=3.0,
                    step=0.25,
                    key=f"{field_name}_mcr_dist_exp_{hemi}",
                    on_change=self._on_mcr_global_widget_change,
                    args=(field_name, "dist_exp", hemi),
                    help=(
                        "Controls Behnke Euclidean spatial decay (1/d^α; "
                        "published supplement default α = 2.0). Strelow "
                        "endpoint weighting remains fixed at 1/d."
                    ),
                )
            with sc3:
                st.multiselect(
                    "Exclude Noisy / Artifactual Bipolar Pairs from Projection",
                    options=[
                        "01",
                        "12",
                        "23",
                        "02",
                        "13",
                        "03",
                        "1A1B",
                        "1B1C",
                        "1A1C",
                        "2A2B",
                        "2B2C",
                        "2A2C",
                        "1A2A",
                        "1B2B",
                        "1C2C",
                    ],
                    key=f"{field_name}_mcr_excluded_pairs_{hemi}",
                    on_change=self._on_mcr_global_widget_change,
                    args=(field_name, "excluded_pairs", hemi),
                    help=(
                        "Remove specific bipolar recordings (e.g. "
                        "high-impedance or artifactual pairs) to immediately "
                        "recompute W_cb and the contact ranking."
                    ),
                )

    def display_archived_experimental_mcr_readonly(
        self, archived_mcr: dict, *, raw_inputs_absent: bool = False
    ) -> None:
        """Render read-only banner and provenance for archived MCR."""
        if not isinstance(archived_mcr, dict) or not archived_mcr:
            return
        if raw_inputs_absent:
            st.info(
                tr_text(
                    "Archived snapshot contains an experimental method "
                    "extension result (Clinical validation not established). "
                    "Raw time-domain inputs are absent in this snapshot; live "
                    "recomputation is unavailable."
                )
            )
        else:
            st.info(
                tr_text(
                    "Archived snapshot contains an experimental method "
                    "extension result (Clinical validation not established). "
                    "Enable Experimental method extensions to recompute live."
                )
            )
        arch_params = archived_mcr.get("params") or {}
        for hemi_name, h_val in (archived_mcr.get("hemispheres") or {}).items():
            if not isinstance(h_val, dict):
                continue
            m_id = str(
                h_val.get("active_single_method")
                or h_val.get("method")
                or arch_params.get("method")
                or "behnke_ring_normalized"
            )
            m_raw = (h_val.get("methods") or {}).get(m_id)
            m_entry = m_raw if isinstance(m_raw, dict) else {}
            protocol_id = str(
                m_entry.get("protocol_id") or h_val.get("protocol_id") or "—"
            )
            scope_id = str(
                m_entry.get("contact_scope")
                or h_val.get("contact_scope")
                or "—"
            )
            feat_id = str(
                arch_params.get("feature_mode")
                or h_val.get("feature_mode")
                or m_entry.get("feature_id")
                or "—"
            )
            raw_sc = m_entry.get("raw_scores")
            if not isinstance(raw_sc, dict):
                raw_sc = h_val.get("raw_scores") or {}
            sc_parts = [
                f"{k}={float(v):.4g}"
                for k, v in raw_sc.items()
                if isinstance(v, (int, float)) and not isinstance(v, bool)
            ]
            sc_str = ", ".join(sc_parts) if sc_parts else "—"
            hemi_lbl = (
                tr_text(f"{hemi_name} Hemisphere")
                if hemi_name in ("Left", "Right")
                else str(hemi_name)
            )
            st.caption(
                tr_text(
                    ":material/inventory_2: **Archived Experimental Result "
                    "(Read-Only · Clinical validation not established):** "
                    "**{0}** — Protocol `{1}` · Scope `{2}` · Feature `{3}` "
                    "· Scores `{4}`"
                ).format(hemi_lbl, protocol_id, scope_id, feat_id, sc_str)
            )

    def display_monopolar_review_ranking(
        self,
        mcr_data: dict,
        key_prefix: str = "mcr",
        archived_experimental_mcr: dict | None = None,
    ):
        """

        Render the Tier 1 Clinical Monopolar Review (MCR) & Spatial Lead
        Localization dashboard:
          1. Clinical Action Summary Card (Top-1 / Top-2 contacts, 3D CoG
             Current Steering,
             Sub-Window Stability %, Cross-Method Agreement, and Active Therapy
             [STIM] comparison)
          2. 4-Tab Interactive Workbench with Contextual 3-Tier Controls:
             - Tab 1: 3D Cylindrical Lead Schematic & Ranked Contacts
             - Tab 2: Step 1 Intermediate Bipolar FOOOF Periodic vs. Raw PSD,
               Step 1 Global Baseline,
                      & Step 1C Contextual Per-Channel FOOOF Override.
                      Metrics: R² (variance explained), MAE (mean absolute error
                      in log10 Bels),
                      BIC (Schwarz Bayesian Information Criterion), BF₀₁ (Bayes
                      Factor comparing null
                      1/f-only vs periodic peak model), 1/f Offset b (broadband
                      log10 power at 1 Hz),
                      and 1/f Exponent χ (aperiodic spectral decay slope, where
                      χ ≈ 1.5–2.0 reflects
                      physiological STN E/I balance).
             - Tab 3: Step 2 Spatial Projection Weight Matrix (W_cb), where Left
               heatmap shows normalized
                      geometric weights W̃_{c,b} assigning bipolar recording b
                      to physical contact c, and
                      Right heatmap shows weighted biomarker contributions
                      C_{c,b} = W̃_{c,b} * F_b whose
                      row sum yields each contact's pseudo-monopolar score.
             - Tab 4: Step 3 3D CoG Profile, Simultaneous-Pass 180°
               Phase-Reversal & wPLI Diagnostics

        """
        if archived_experimental_mcr is not None:
            self.display_archived_experimental_mcr_readonly(
                archived_experimental_mcr, raw_inputs_absent=False
            )
        if (mcr_data or {}).get("legacy_mcr_snapshot"):
            st.info(
                tr_text(
                    str(
                        (mcr_data or {}).get("legacy_mcr_message")
                        or "Legacy pre-v2 MCR payload cleared on snapshot "
                        "restore; rerun Monopolar Review to compute MCR v2 "
                        "results."
                    )
                )
            )
        if (mcr_data or {}).get(
            "archived_experimental_result"
        ) and archived_experimental_mcr is None:
            self.display_archived_experimental_mcr_readonly(
                mcr_data, raw_inputs_absent=False
            )
        hemispheres = (mcr_data or {}).get("hemispheres", {})
        if not hemispheres:
            st.info(
                (
                    ":material/info: No multi-contact bipolar LFP channels "
                    "(`0-1..2-3` or `1A-1B..2B-2C`) were found in the current "
                    "selection for Monopolar Review ranking."
                )
            )
            return

        fuse_fn = DataProcessor.fuse_mcr_with_therapeutic_window
        ovr_cb = self._on_mcr_channel_override_change
        rst_pair_cb = self._reset_mcr_channel_override
        rst_all_cb = self._reset_all_mcr_channel_overrides

        cfg_field_name = str(
            ((mcr_data or {}).get("params") or {}).get("field_name")
            or key_prefix
        )

        hemi_keys = [h for h in ("Left", "Right") if h in hemispheres]
        hemi_tabs = st.tabs(
            [
                (
                    ":material/neurology: "
                    f"{h}"
                    " Hemisphere Lead ("
                    f"{hemispheres[h]['n_bipolar_channels']}"
                    " bipolar ch · "
                    f"{hemispheres[h].get('n_passes', 1)}"
                    " pass(es))"
                )
                for h in hemi_keys
            ]
        )

        for h_tab, hemi in zip(hemi_tabs, hemi_keys):
            with h_tab:
                h_data = hemispheres[hemi]
                lead_type_h = str(h_data.get("lead_type", "")).lower()
                if lead_type_h in ("unknown", "conflicting"):
                    st.warning(
                        tr_text(
                            "Lead geometry is {0} ({1}); select the implanted "
                            "Medtronic lead model below to enable spatial "
                            "contact ranking."
                        ).format(
                            lead_type_h,
                            str(h_data.get("lead_model", "Unresolved")),
                        )
                    )
                    lead_opts = ["", "B33005", "B33015", "3389", "3387", "3391"]
                    st.selectbox(
                        tr_text("Manual Lead Model Override ({0})").format(
                            hemi
                        ),
                        options=lead_opts,
                        format_func=lambda c: (
                            tr_text("Select lead model...")
                            if not c
                            else MEDTRONIC_LEAD_SPECS[c].display_name
                        ),
                        key=f"{cfg_field_name}_mcr_lead_ovr_{hemi}",
                    )
                c_rows = h_data.get("contact_rows", [])
                if not c_rows:
                    if h_data.get("bipolar_channels"):
                        f_band_u = h_data.get("freq_band", (13.0, 30.0))
                        st.markdown(
                            "**:material/show_chart: Step 1A · Bipolar "
                            f"Periodic Spectra** (`{f_band_u[0]:.0f}–"
                            f"{f_band_u[1]:.0f} Hz` Shaded)"
                        )
                        fig_u = self._build_mcr_step1_bipolar_inspector_figure(
                            h_data
                        )
                        self._render_and_capture_plotly(
                            fig_u,
                            width="stretch",
                            key=(
                                f"{key_prefix}_step1_unresolved_"
                                f"{hemi}_{h_data.get('session_label', 's1')}"
                            ),
                        )
                    else:
                        st.warning(
                            f"No valid contact projections for {hemi} "
                            "hemisphere."
                        )
                    continue

                is_ring_lead = (
                    lead_type_h == "ring_4"
                    or str(h_data.get("contact_scope", "")) == "ring_4"
                )
                top1 = c_rows[0]
                top2 = c_rows[1] if len(c_rows) > 1 else top1
                algo_name_map = {
                    "comparison": (
                        "Ring-contact ranking"
                        if is_ring_lead
                        else "Method agreement"
                    ),
                    "ensemble": (
                        "Ring-contact ranking"
                        if is_ring_lead
                        else "Method agreement"
                    ),
                    "strelow_ring": "Strelow Ring-Level (2022)",
                    "behnke": "Behnke Inverse-Square (2025)",
                    "euclidean": "Behnke Inverse-Square (2025)",
                    "strelow_directional": "Strelow Directional (2022)",
                    "strelow": (
                        "Strelow Ring-Level (2022)"
                        if is_ring_lead
                        else "Strelow Directional (2022)"
                    ),
                    "busch": "Busch Frequency-Ratio (2023)",
                    "muller_ring": "Muller Pattern-Based Ring Estimate (2025)",
                    "behnke_ring_normalized": (
                        "Behnke-derived normalized ring estimate — Experimental"
                    ),
                }
                sel_m_raw = str(h_data.get("method", "comparison"))
                algo_disp = tr_text(
                    algo_name_map.get(
                        sel_m_raw,
                        "Ring-contact ranking"
                        if is_ring_lead
                        else "Method agreement",
                    )
                )
                f_band = h_data.get("freq_band", (13.0, 30.0))
                burst_cut_ms = float(h_data.get("prolonged_burst_ms", 400.0))
                n_custom_hemi = int(h_data.get("n_custom_overrides", 0))

                if h_data.get(
                    "beta_support_status"
                ) == "inconclusive" or h_data.get("used_fallback"):
                    st.warning(
                        (
                            ":material/info: **No canonical "
                            f"{f_band[0]:.0f}"
                            "–"
                            f"{f_band[1]:.0f}"
                            " Hz periodic peak support detected in "
                            f"{hemi}"
                            " hemisphere.** Periodic beta contact ranking is "
                            "**Inconclusive** (no automatic LZC/aperiodic "
                            "substitution was applied; inspect Step 1 spectra "
                            "or explicitly select an alternative exploratory "
                            "feature)."
                        )
                    )

                methods_map = h_data.get("methods") or {}
                agreement = h_data.get("agreement") or {}
                ag_status = str(
                    agreement.get("status") or agreement.get("state") or ""
                )
                sel_m_res = methods_map.get(sel_m_raw)
                sel_m_avail = bool(
                    sel_m_res and sel_m_res.get("status") == "available"
                )
                if (
                    sel_m_res
                    and sel_m_res.get("status", "available") != "available"
                    and not sel_m_res.get("available", False)
                ):
                    st.warning(
                        f":material/warning: **{algo_disp}:** "
                        f"{self._format_mcr_method_reason(sel_m_res)}"
                    )
                elif not sel_m_avail and ag_status in (
                    "unavailable",
                    "no_method_available",
                ):
                    prim_m = (
                        methods_map.get("strelow_ring")
                        if is_ring_lead
                        else (
                            methods_map.get("behnke")
                            or methods_map.get("strelow")
                            or {}
                        )
                    )
                    st.warning(
                        ":material/warning: "
                        f"{self._format_mcr_method_reason(prim_m or {})}"
                    )

                # ── 1. Clinical Programming Summary Card
                with st.container(border=True):
                    custom_badge = (
                        (
                            " &nbsp; :blue-badge["
                            f"{n_custom_hemi}"
                            " Custom Channel Fit]"
                        )
                        if n_custom_hemi > 0
                        else ""
                    )
                    ring_lbl_b = tr_text("Ring-contact ranking")
                    ag_lbl_b = tr_text("Method agreement")
                    exp_ring_lbl_b = tr_text("Experimental ring-level estimate")
                    exp_val_lbl_b = tr_text(
                        "Clinical validation not established"
                    )
                    is_exp_active = (
                        sel_m_raw == "behnke_ring_normalized"
                        or str(h_data.get("active_single_method") or "")
                        == "behnke_ring_normalized"
                    )
                    scope_badge = (
                        f" &nbsp; :orange-badge[{exp_ring_lbl_b} · "
                        f"{exp_val_lbl_b}]"
                        if is_exp_active
                        else (
                            f" &nbsp; :green-badge[{ring_lbl_b}]"
                            if is_ring_lead
                            else f" &nbsp; :blue-badge[{ag_lbl_b}]"
                        )
                    )
                    st.markdown(
                        (
                            "**:material/clinical_notes: Clinical Monopolar "
                            "Review Summary — "
                            f"{hemi}"
                            " "
                            f"{h_data.get('target_nucleus', 'STN')}"
                            "** &nbsp; :blue-badge["
                            f"{h_data.get('lead_model', 'SenSight B33005')}"
                            "] &nbsp; :gray-badge["
                            f"{algo_disp}"
                            " · "
                            f"{f_band[0]:.0f}"
                            "–"
                            f"{f_band[1]:.0f}"
                            " Hz · "
                            f"{h_data.get('n_bipolar_channels', 0)}"
                            " bipolar pairs across "
                            f"{h_data.get('n_passes', 1)}"
                            " pass(es)]"
                            f"{scope_badge}"
                            f"{custom_badge}"
                        )
                    )
                    elig_notes = []
                    bus_m = methods_map.get("busch") or {}
                    if (
                        not is_ring_lead
                        and bus_m
                        and bus_m.get("status", "available") != "available"
                    ):
                        elig_notes.append(
                            f"Busch: {self._format_mcr_method_reason(bus_m)}"
                        )
                    if ag_status in ("no_consensus", "split_no_consensus"):
                        u_votes = agreement.get("unique_votes") or {}
                        nom_s = ", ".join(
                            f"{_format_mcr_method_short_label(str(mk_v))}={c_v}"
                            for mk_v, c_v in u_votes.items()
                        )
                        elig_notes.append(
                            f"{tr_text('No contact consensus')} ({nom_s})"
                            if nom_s
                            else tr_text("No contact consensus")
                        )
                    if elig_notes:
                        elig_joined = " · ".join(elig_notes)
                        st.caption(
                            ":material/rule: **Montage & Method Eligibility:** "
                            f"{elig_joined}"
                        )
                    outer_chk = h_data.get("outer_ring_check") or {}
                    if str(
                        h_data.get("contact_scope") or ""
                    ) == "directional_6_seg" and bool(
                        outer_chk.get("triggered")
                    ):
                        oc_id = str(outer_chk.get("outer_contact") or "0")
                        st.markdown(
                            ":blue-badge[:material/layers: 4-Ring Check: "
                            f"Outer Ring {oc_id} ranked 1st across ring pairs "
                            "— switch Contact Scope to 4 Rings (0–3) to "
                            "inspect]"
                        )

                    resolved_top1_cid = str(h_data.get("top1_contact") or "")
                    resolved_top2_cid = str(h_data.get("top2_contact") or "")
                    top1_row = next(
                        (
                            r
                            for r in c_rows
                            if str(r.get("contact")) == resolved_top1_cid
                        ),
                        top1,
                    )
                    top2_row = next(
                        (
                            r
                            for r in c_rows
                            if str(r.get("contact")) == resolved_top2_cid
                        ),
                        top2,
                    )
                    stab_val = top1_row.get("top2_stability_pct")
                    ens_top1 = str(
                        agreement.get("agreed_contact")
                        or h_data.get("top1_contact")
                        or h_data.get("ensemble_top1")
                        or ""
                    )
                    ens_vtype = tr_text(
                        (
                            "Experimental ring-level estimate"
                            if sel_m_avail
                            else "Estimate unavailable"
                        )
                        if is_exp_active
                        else str(
                            agreement.get("presentation_label")
                            or h_data.get(
                                "ensemble_vote_type",
                                "Ring-contact ranking"
                                if is_ring_lead
                                else "Method agreement",
                            )
                        )
                    )
                    if stab_val is not None and np.isfinite(float(stab_val)):
                        stab_f = float(stab_val)
                        stab_tag = (
                            "High Stability"
                            if stab_f >= 75.0
                            else (
                                "Moderate" if stab_f >= 50.0 else "Burst-Skewed"
                            )
                        )
                        stab_disp_str = f"{stab_f:.0f}% ({stab_tag})"
                    else:
                        stab_disp_str = tr_text("Not assessable")

                    active_m_obj = (
                        methods_map.get(
                            str(h_data.get("active_single_method") or sel_m_raw)
                        )
                        or {}
                    )
                    tied_cids = (
                        list(active_m_obj.get("top_contacts") or [])
                        if len(active_m_obj.get("top_contacts") or []) > 1
                        else list(h_data.get("tied_top_contacts") or [])
                    )
                    if resolved_top1_cid:
                        top1_tier_lbl = tr_text(
                            str(top1_row.get("cluster", "Unresolved")).split(
                                " (", maxsplit=1
                            )[0]
                        )
                        top1_cid_lbl = (
                            f"Ring {resolved_top1_cid}"
                            if is_ring_lead
                            else f"Contact {resolved_top1_cid}"
                        )
                    elif tied_cids:
                        top1_tier_lbl = tr_text("Tied highest scores")
                        top1_cid_lbl = (
                            f"{tr_text('Tied highest scores')}: "
                            f"{', '.join(str(x) for x in tied_cids)}"
                        )
                    elif ag_status in ("no_consensus", "split_no_consensus"):
                        top1_tier_lbl = tr_text("No contact consensus")
                        u_votes = list(
                            (agreement.get("unique_votes") or {}).values()
                        )
                        top1_cid_lbl = (
                            f"{tr_text('No contact consensus')} "
                            f"({', '.join(str(x) for x in u_votes)})"
                            if u_votes
                            else tr_text("No contact consensus")
                        )
                    else:
                        top1_tier_lbl = tr_text("Not assessable")
                        top1_cid_lbl = tr_text("Not assessable")

                    top2_cid_lbl = (
                        (
                            f"Ring {resolved_top2_cid}"
                            if is_ring_lead
                            else f"Contact {resolved_top2_cid}"
                        )
                        if resolved_top2_cid
                        else tr_text("Not assessable")
                    )
                    top2_src = str(h_data.get("top2_source") or "")
                    dissent_m_key = (
                        top2_src.split(":", 1)[1]
                        if top2_src.startswith("dissenting_top1:")
                        else ""
                    )
                    dissent_m_lbl = _format_mcr_method_short_label(
                        dissent_m_key
                    )
                    top2_badge_lbl = (
                        f"{tr_text('Dissenting #1')} ({dissent_m_lbl})"
                        if dissent_m_key
                        else (
                            tr_text("Agreed #2")
                            if top2_src.startswith("agreed_rank2:")
                            else tr_text("Runner-Up")
                        )
                    )
                    t1_burst = float(top1_row.get("burst_long_pct") or 0.0)
                    t2_burst = float(top2_row.get("burst_long_pct") or 0.0)
                    t1_burst_sfx = (
                        f" · Burst &gt;{burst_cut_ms:.0f}ms: {t1_burst:.1f}%"
                    )
                    t2_burst_sfx = (
                        f" · Burst &gt;{burst_cut_ms:.0f}ms: {t2_burst:.1f}%"
                    )

                    def _fmt_kpi_ord(s_val: str) -> str:
                        return re.sub(
                            r"#(\d+)\b",
                            lambda m: (
                                f"{int(m.group(1))}<sup>"
                                + {1: "st", 2: "nd", 3: "rd"}.get(
                                    int(m.group(1)), "th"
                                )
                                + "</sup>"
                            ),
                            str(s_val),
                        )

                    t1_rel = top1_row.get("rel_pct")
                    t1_rel_str = (
                        f"{float(t1_rel):.1f}% Relative Beta Score"
                        f"{t1_burst_sfx}"
                        if t1_rel is not None and np.isfinite(float(t1_rel))
                        else (
                            _fmt_kpi_ord(
                                str(
                                    top1_row.get("per_method_ranks_str")
                                    or tr_text("Not assessable")
                                )
                            )
                            + t1_burst_sfx
                            if resolved_top1_cid
                            else tr_text("Not assessable")
                        )
                    )
                    t2_rel = top2_row.get("rel_pct")
                    t2_rel_str = (
                        f"{float(t2_rel):.1f}% Relative Beta Score"
                        f"{t2_burst_sfx}"
                        if (
                            resolved_top2_cid
                            and t2_rel is not None
                            and np.isfinite(float(t2_rel))
                        )
                        else (
                            _fmt_kpi_ord(
                                str(
                                    top2_row.get("per_method_ranks_str")
                                    or tr_text("Not assessable")
                                )
                            )
                            + t2_burst_sfx
                            if resolved_top2_cid
                            else tr_text("Not assessable")
                        )
                    )
                    ens_sub_lbl = (
                        f"{ens_vtype}: 1<sup>st</sup> {ens_top1}"
                        if ens_top1
                        else f"Status: {ens_vtype}"
                    )
                    kpi_t1_title = (
                        f"1<sup>st</sup> {tr_text('Candidate Contact')}"
                    )
                    kpi_t2_title = (
                        f"2<sup>nd</sup> {tr_text('Runner-Up Contact')}"
                    )
                    ui_frags = load_html_fragments(
                        "templates/ui_components.html"
                    )
                    kpi_cards_html = render_html_template(
                        ui_frags["mcr_kpi_grid"],
                        kpi_t1_title=kpi_t1_title,
                        top1_tier_lbl=top1_tier_lbl,
                        top1_cid_lbl=top1_cid_lbl,
                        t1_rel_str=t1_rel_str,
                        kpi_t2_title=kpi_t2_title,
                        top2_badge_lbl=top2_badge_lbl,
                        top2_cid_lbl=top2_cid_lbl,
                        t2_rel_str=t2_rel_str,
                        ens_vtype=ens_vtype,
                        stab_disp_str=stab_disp_str,
                        ens_sub_lbl=ens_sub_lbl,
                    )
                    st.markdown(kpi_cards_html, unsafe_allow_html=True)

                    rev_list = [
                        r
                        for r in h_data.get("phase_reversals", [])
                        if r.get("is_reversal")
                    ]
                    rev_str = (
                        " · ".join(
                            tr_text(
                                (
                                    "**180° Phase Reversal at Contact "
                                    f"{r['shared_contact']}"
                                    "** (`"
                                    f"{r['pair_a']}"
                                    "` vs `"
                                    f"{r['pair_b']}"
                                    "`, r = "
                                    f"{r['r']:.2f}"
                                    ", Δφ = "
                                    f"{r['dphi_deg']:.0f}"
                                    "°)"
                                )
                            )
                            for r in rev_list
                        )
                        if rev_list
                        else tr_text(
                            "No acute 180° ring phase reversal detected"
                        )
                    )
                    frac_sp = h_data.get("fractional_split") or {}
                    zcog_v = h_data.get("z_cog_mm")
                    zcog_src = h_data.get("z_cog_source_method")
                    zcog_disp = (
                        f"{float(zcog_v):.2f} mm"
                        + (f", source={zcog_src}" if zcog_src else "")
                        if zcog_v is not None and np.isfinite(float(zcog_v))
                        else tr_text("Not assessable")
                    )
                    wpli_v = h_data.get("mean_wpli")
                    wpli_disp = (
                        f"{float(wpli_v):.2f}"
                        if wpli_v is not None and np.isfinite(float(wpli_v))
                        else tr_text("Not assessable")
                    )
                    az_split_raw = str(
                        frac_sp.get("azimuthal_split_str") or "—"
                    )
                    az_part = (
                        ""
                        if is_ring_lead
                        else tr_text(
                            f"Azimuthal `120°` Tripod: **{az_split_raw}**"
                        )
                        + " · "
                    )
                    net_type_disp = tr_text(
                        str(h_data.get("network_type") or "Not assessable")
                    )
                    ax_sp_disp = tr_text(
                        str(
                            frac_sp.get(
                                "axial_split_str",
                                h_data.get("steering_recommendation", "—"),
                            )
                            or "—"
                        )
                    )
                    sense_compat = h_data.get("sense_compat") or (
                        DataProcessor.resolve_percept_compatible_sensing_pair(
                            resolved_top1_cid,
                            flagged_contacts=(
                                (mcr_data or {}).get("flagged_contacts_by_hemi")
                                or {}
                            ).get(hemi),
                        )
                        if resolved_top1_cid
                        else {
                            "adbs_compatible": None,
                            "tablet_instruction": tr_text(
                                "Resolve a top candidate contact or select an "
                                "individual method before assigning a sensing "
                                "pair."
                            ),
                            "impedance_warning": "",
                        }
                    )
                    adbs_info = h_data.get("adbs_compatibility") or {}
                    alt_c = str(adbs_info.get("top1_adbs_contact") or "")
                    alt_pair = str(
                        adbs_info.get("top1_adbs_sense_pair") or ""
                    ).replace("-", "–")
                    ret_pct = adbs_info.get("adbs_retention_pct")
                    ret_note_part = ""
                    if sense_compat.get("adbs_compatible") is True:
                        ok_lbl = tr_text(
                            "✓ Simultaneous BrainSense / aDBS Compatible"
                        )
                        compat_badge = f":green-badge[{ok_lbl}]"
                    elif sense_compat.get("adbs_compatible") is False:
                        asym_lbl = tr_text(
                            "Asymmetric Ring — Shift to Level 1/2 for aDBS"
                        )
                        compat_badge = f":orange-badge[{asym_lbl}]"
                        if (
                            alt_c
                            and alt_c != resolved_top1_cid
                            and ret_pct is not None
                            and np.isfinite(float(ret_pct))
                        ):
                            ret_lbl = tr_text(
                                f"Home-Monitor Alternative: Ring {alt_c} "
                                f"retains {float(ret_pct):.0f}% score "
                                f"(Sense {alt_pair})"
                            )
                            ret_note_part = f" &nbsp; :blue-badge[{ret_lbl}]"
                    else:
                        compat_badge = (
                            f":gray-badge[{tr_text('Not assessable')}]"
                        )
                    imp_warn_part = (
                        (
                            " &nbsp; :red-badge[:material/warning: "
                            f"{tr_text(str(sense_compat['impedance_warning']))}"
                            "]"
                        )
                        if sense_compat.get("impedance_warning")
                        else ""
                    )
                    tab_inst_disp = tr_text(
                        str(sense_compat.get("tablet_instruction", "—"))
                    )
                    st.caption(
                        (
                            ":material/tablet_mac: **Stimulation & "
                            "Home-Monitor Sensing:** `"
                            f"{tab_inst_disp}`"
                            " &nbsp; "
                            f"{compat_badge}"
                            f"{ret_note_part}"
                            f"{imp_warn_part}"
                        )
                    )
                    st.caption(
                        (
                            ":material/my_location: **Spatial CoG & Network:** "
                            f"{az_part}Axial Split: **{ax_sp_disp}** "
                            f"(`z_CoG = {zcog_disp}`) · {rev_str} · "
                            f"wPLI = `{wpli_disp}` ({net_type_disp})"
                        )
                    )

                # ── 2. 4-Tab Interactive Lead Map & Intermediate Pipeline
                # Workbench ────
                wk_tab1, wk_tab2, wk_tab3, wk_tab4 = st.tabs(
                    [
                        (
                            ":material/architecture: 3D Lead Schematic & "
                            "Ranking ("
                            f"{len(c_rows)}"
                            " Contacts)"
                        ),
                        (
                            ":material/equalizer: Step 1 · Bipolar Periodic "
                            "vs. Raw Power ("
                            f"{h_data['n_bipolar_channels']}"
                            " Pairs)"
                        ),
                        (
                            ":material/grid_on: Step 2 · Spatial Projection "
                            "Weight Matrix"
                        ),
                        (
                            ":material/compass_calibration: Step 3 · 3D Center "
                            "of Gravity, Phase-Reversal & Phase-Lag Index"
                        ),
                    ]
                )

                with wk_tab1:

                    def _render_lead_view_and_table(
                        v_data: dict,
                        sub_key_suffix: str,
                        hemi_name: str = hemi,
                        cut_ms: float = burst_cut_ms,
                        fallback_lead_model: str = str(
                            h_data.get("lead_model") or ""
                        ),
                    ):
                        v_rows = v_data.get("contact_rows", [])
                        lead_spec = resolve_lead_spec(
                            str(
                                v_data.get("lead_model")
                                or fallback_lead_model
                                or ""
                            )
                        )
                        span_mm = float(
                            v_data.get(
                                "active_span_mm",
                                lead_spec.active_span_mm
                                if lead_spec is not None
                                else 0.0,
                            )
                            or 0.0
                        )
                        if span_mm >= 20.0:
                            c_len = (
                                lead_spec.contact_length_mm
                                if lead_spec is not None
                                else float(v_data.get("contact_length_mm", 3.0))
                            )
                            e_sp = (
                                lead_spec.edge_spacing_mm
                                if lead_spec is not None
                                else float(v_data.get("edge_spacing_mm", 4.0))
                            )
                            c_pitch = (
                                lead_spec.center_pitch_mm
                                if lead_spec is not None
                                else float(v_data.get("d_mm", 7.0))
                            )
                            model_lbl = (
                                lead_spec.display_name
                                if lead_spec is not None
                                else str(
                                    v_data.get("lead_model", "Wide-Span Lead")
                                )
                            )
                            st.caption(
                                ":blue-badge[:material/straighten: Wide-Span "
                                f"Geometry · {model_lbl}] `{c_len:.1f} mm` "
                                f"contact length · `{e_sp:.1f} mm` edge "
                                f"spacing (`{c_pitch:.1f} mm` center-to-center "
                                f"pitch) · `{span_mm:.1f} mm` total span"
                            )
                        html_workbench = (
                            self._build_mcr_interactive_html_component(
                                v_data,
                                key_prefix=(
                                    f"{key_prefix}_{hemi_name}_{sub_key_suffix}"
                                ),
                            )
                        )
                        try:
                            st.html(
                                html_workbench, unsafe_allow_javascript=True
                            )
                        except TypeError:
                            st.markdown(html_workbench, unsafe_allow_html=True)

                        is_v_ring = (
                            str(v_data.get("contact_scope", "")) == "ring_4"
                            or str(v_data.get("lead_type", "")).lower()
                            == "ring_4"
                        )
                        v_active_m = resolve_canonical_mcr_method(
                            v_data.get("active_single_method")
                            or v_data.get("method")
                            or "comparison"
                        )
                        ring_col_map = {
                            "comparison": "Per-Method Ranks (Str · Mul)",
                            "behnke_ring_normalized": (
                                "Behnke-derived normalized ring estimate — "
                                "Experimental"
                            ),
                            "muller_ring": (
                                "Muller Pattern-Based Ring Estimate (2025)"
                            ),
                        }
                        method_col_lbl = (
                            ring_col_map.get(
                                v_active_m, "Strelow Ring Rank & Score"
                            )
                            if is_v_ring
                            else "Per-Method Ranks (Euc · Str · Bus)"
                        )

                        def _ord_v_txt(n_val: int) -> str:
                            n_i = int(n_val)
                            suf = {1: "st", 2: "nd", 3: "rd"}.get(n_i, "th")
                            return f"{n_i}{suf}"

                        def _fmt_v_ord_str(txt_val: str) -> str:
                            return re.sub(
                                r"#(\d+)\b",
                                lambda m: _ord_v_txt(int(m.group(1))),
                                str(txt_val),
                            )

                        v_top1_cid = str(v_data.get("top1_contact") or "")
                        v_top2_cid = str(v_data.get("top2_contact") or "")
                        v_top2_src = str(v_data.get("top2_source") or "")
                        v_dissent_key = (
                            v_top2_src.split(":", 1)[1]
                            if v_top2_src.startswith("dissenting_top1:")
                            else ""
                        )
                        v_dissent_lbl = _format_mcr_method_short_label(
                            v_dissent_key
                        )
                        v_dissent_hdr = _fmt_v_ord_str(tr_text("Dissenting #1"))
                        v_top2_rk_lbl = (
                            f"{v_dissent_hdr} ({v_dissent_lbl})"
                            if v_dissent_key
                            else f"2nd ({tr_text('Agreed')})"
                        )
                        df_contacts_action = pd.DataFrame(
                            [
                                {
                                    "Rank": (
                                        _ord_v_txt(int(r["rank"]))
                                        if r.get("rank") is not None
                                        else (
                                            f"1st ({tr_text('Agreed')})"
                                            if (
                                                v_top1_cid
                                                and str(r.get("contact"))
                                                == v_top1_cid
                                            )
                                            else (
                                                v_top2_rk_lbl
                                                if (
                                                    v_top2_cid
                                                    and str(r.get("contact"))
                                                    == v_top2_cid
                                                )
                                                else "—"
                                            )
                                        )
                                    ),
                                    "Contact": r["contact"],
                                    ("Beta Score & Tier"): _fmt_v_ord_str(
                                        f"{float(r['rel_pct']):.1f}% · "
                                        + tr_text(
                                            str(r.get("cluster", "—")).split(
                                                " (", maxsplit=1
                                            )[0]
                                        )
                                        if r.get("rel_pct") is not None
                                        else tr_text(
                                            str(
                                                r.get("cluster", "Unresolved")
                                            ).split(" (", maxsplit=1)[0]
                                        )
                                    ),
                                    method_col_lbl: _fmt_v_ord_str(
                                        r.get("per_method_ranks_str", "—")
                                    ),
                                    "Reliability & Fit Check": r.get(
                                        "reliability_status",
                                        "✓ Steady & Reliable",
                                    ),
                                    "Active Therapy & Return": (
                                        r["clinical_str"]
                                        if r.get("clinical_str")
                                        and r["clinical_str"] != "—"
                                        else (
                                            "Passive ("
                                            f"{r.get('return_str', 'Case +')}"
                                            ")"
                                        )
                                    ),
                                    "Impedance (Case Ω)": r.get(
                                        "monopolar_ohm_str", "—"
                                    ),
                                }
                                for r in v_rows
                            ]
                        )
                        self.display_readonly_dataframe(
                            df_contacts_action,
                            key=(
                                f"{key_prefix}"
                                "_contacts_act_"
                                f"{hemi_name}"
                                "_"
                                f"{sub_key_suffix}"
                                "_"
                                f"{v_data.get('session_label', 's1')}"
                            ),
                            column_tooltips={
                                ("Rank"): (
                                    "Monopolar contact priority ranked by the "
                                    "selected projection method (normalized "
                                    "Beta Score %). #1 is the primary "
                                    "candidate contact when resolved."
                                ),
                                "Contact": (
                                    "Physical electrode contact on this "
                                    f"{hemi_name}"
                                    " lead. In LeadConfiguration.Final, this "
                                    f"{hemi_name}"
                                    " lead is assigned to "
                                    f"""{
                                        v_data.get(
                                            "ins_port_label", "Tablet Port 0–3"
                                        )
                                    }"""
                                    "."
                                ),
                                ("Beta Score & Tier"): (
                                    "Normalized pseudo-monopolar score (100% = "
                                    "strongest contact on lead) and candidate "
                                    "tier: Primary Hotspot (>70%), Moderate "
                                    "(40–70%), or Low (<40%)."
                                ),
                                method_col_lbl: (
                                    "Published projection method rank and "
                                    "relative score (%)."
                                ),
                                ("Reliability & Fit Check"): (
                                    "Actionable clinical reliability check "
                                    "combining contact monopolar impedance (>4,"
                                    "000 Ω High/Open or <250 Ω Short), 4s "
                                    "Sliding-Window Stability, and Step 1C "
                                    "FOOOF fit quality."
                                ),
                                ("Active Therapy & Return"): (
                                    "Active stimulation cathode (Cathode − in "
                                    "mA) and electrical return path (Case + "
                                    "Monopolar vs. Bipolar Return Anode +) "
                                    "from the Percept JSON."
                                ),
                                ("Impedance (Case Ω)"): (
                                    "Physical Case-to-Contact monopolar "
                                    "impedance (Ω) from SessionImpedance.Monopo"
                                    "lar. Flags high/open impedance (>4,000 Ω) "
                                    "or short circuits (<250 Ω)."
                                ),
                            },
                            fit_columns=True,
                        )

                        def _fmt_m_col(rk_v, pct_v) -> str:
                            if rk_v is None or pct_v is None:
                                return "N/A"
                            return (
                                f"{_ord_v_txt(int(rk_v))} ({float(pct_v):.1f}%)"
                            )

                        with st.expander(
                            (
                                ":material/science: View Raw Research "
                                "Biomarker & Per-Method Metrics"
                            ),
                            expanded=False,
                        ):
                            df_contacts_raw = pd.DataFrame(
                                [
                                    {
                                        "Rank": (
                                            _ord_v_txt(int(r["rank"]))
                                            if r.get("rank") is not None
                                            else "—"
                                        ),
                                        "Contact": r["contact"],
                                        **(
                                            {
                                                "Strelow Ring # (%)": (
                                                    _fmt_m_col(
                                                        r.get(
                                                            "rank_strelow_ring"
                                                        ),
                                                        r.get(
                                                            "rel_pct_"
                                                            "strelow_ring"
                                                        ),
                                                    )
                                                ),
                                                "Muller Ring # (%)": (
                                                    _fmt_m_col(
                                                        r.get(
                                                            "rank_muller_ring"
                                                        ),
                                                        r.get(
                                                            "rel_pct_"
                                                            "muller_ring"
                                                        ),
                                                    )
                                                ),
                                                **(
                                                    {
                                                        "Behnke Ring "
                                                        "(Exp.) # (%)": (
                                                            _fmt_m_col(
                                                                r.get(
                                                                    "rank_"
                                                                    "behnke_"
                                                                    "ring_"
                                                                    "normalized"
                                                                ),
                                                                r.get(
                                                                    "rel_pct_"
                                                                    "behnke_"
                                                                    "ring_"
                                                                    "normalized"
                                                                ),
                                                            )
                                                        )
                                                    }
                                                    if v_data.get(
                                                        "experimental_"
                                                        "extensions_enabled"
                                                    )
                                                    else {}
                                                ),
                                            }
                                            if is_v_ring
                                            else {
                                                "Behnke # (%)": _fmt_m_col(
                                                    r.get(
                                                        "rank_behnke",
                                                        r.get("rank_euclidean"),
                                                    ),
                                                    r.get(
                                                        "rel_pct_behnke",
                                                        r.get(
                                                            "rel_pct_euclidean"
                                                        ),
                                                    ),
                                                ),
                                                "Strelow # (%)": _fmt_m_col(
                                                    r.get("rank_strelow"),
                                                    r.get("rel_pct_strelow"),
                                                ),
                                                "Busch # (%)": _fmt_m_col(
                                                    r.get("rank_busch"),
                                                    r.get("rel_pct_busch"),
                                                ),
                                            }
                                        ),
                                        "FOOOF Periodic (%)": (
                                            round(float(r["fooof_rel_pct"]), 1)
                                            if r.get("fooof_rel_pct")
                                            is not None
                                            else None
                                        ),
                                        "Raw Band (%)": (
                                            round(float(r["raw_rel_pct"]), 1)
                                            if r.get("raw_rel_pct") is not None
                                            else None
                                        ),
                                        "1/f Bias Shift": (
                                            "N/A"
                                            if r.get("rank_shift_vs_raw")
                                            is None
                                            else (
                                                "Raw was #"
                                                f"{r['raw_rank']}"
                                                " ("
                                                + format(
                                                    int(r["rank_shift_vs_raw"]),
                                                    "+d",
                                                )
                                                + ")"
                                                if int(r["rank_shift_vs_raw"])
                                                != 0
                                                else "No shift (0)"
                                            )
                                        ),
                                        f"Bursts >{cut_ms:.0f}ms (%)": round(
                                            float(
                                                r.get("burst_long_pct") or 0.0
                                            ),
                                            1,
                                        ),
                                        "Top-2 Window Stability (%)": (
                                            round(
                                                float(r["top2_stability_pct"]),
                                                1,
                                            )
                                            if r.get("top2_stability_pct")
                                            is not None
                                            else None
                                        ),
                                        "LZC Complexity": round(
                                            float(r.get("lzc") or 0.0), 3
                                        ),
                                        "1/f Exponent (χ)": round(
                                            float(
                                                r.get("aperiodic_exponent")
                                                or 0.0
                                            ),
                                            2,
                                        ),
                                    }
                                    for r in v_rows
                                ]
                            )
                            self.display_readonly_dataframe(
                                df_contacts_raw,
                                key=(
                                    f"{key_prefix}"
                                    "_contacts_raw_"
                                    f"{hemi_name}"
                                    "_"
                                    f"{sub_key_suffix}"
                                    "_"
                                    f"{v_data.get('session_label', 's1')}"
                                ),
                                fit_columns=False,
                            )

                        v_methods = v_data.get("methods") or {}
                        v_ag = v_data.get("agreement") or {}
                        top1_map = v_data.get("top1_by_algo", {})
                        ens_raw_t1 = (
                            v_ag.get("agreed_contact")
                            or v_data.get("top1_contact")
                            or v_data.get(
                                "ensemble_top1", top1_map.get("comparison", "")
                            )
                        )
                        ens_disp = (
                            f"#{ens_raw_t1}"
                            if ens_raw_t1
                            else tr_text("No contact consensus")
                        )
                        v_is_exp = v_active_m == "behnke_ring_normalized"
                        v_exp_ok = (
                            v_methods.get("behnke_ring_normalized") or {}
                        ).get("status") == "available"
                        ens_vtype_v = tr_text(
                            (
                                "Experimental ring-level estimate"
                                if v_exp_ok
                                else "Estimate unavailable"
                            )
                            if v_is_exp
                            else str(
                                v_ag.get("presentation_label")
                                or v_data.get(
                                    "ensemble_vote_type",
                                    "Ring-contact ranking"
                                    if is_v_ring
                                    else "Method agreement",
                                )
                            )
                        )
                        if is_v_ring:
                            sr_m = v_methods.get("strelow_ring") or {}
                            str_r_disp = (
                                sr_m.get("unique_top_contact")
                                or top1_map.get("strelow_ring")
                                or top1_map.get("strelow")
                                or "—"
                            )
                            mr_m = v_methods.get("muller_ring") or {}
                            mul_r_disp = (
                                mr_m.get("unique_top_contact")
                                or top1_map.get("muller_ring")
                                or "—"
                            )
                            if v_data.get("experimental_extensions_enabled"):
                                bn_m_v = (
                                    v_methods.get("behnke_ring_normalized")
                                    or {}
                                )
                                bn_r_disp = (
                                    bn_m_v.get("unique_top_contact")
                                    or top1_map.get("behnke_ring_normalized")
                                    or "—"
                                )
                                st.caption(
                                    ":material/fact_check: **"
                                    f"{tr_text('Method agreement')}: `"
                                    f"{ens_disp}`** ({ens_vtype_v}) "
                                    "&nbsp;|&nbsp; "
                                    f"Strelow Ring: **`{str_r_disp}`** · "
                                    f"Muller Pattern (2025): **`{mul_r_disp}`**"
                                    " · Behnke Ring (Exp.): "
                                    f"**`{bn_r_disp}`**"
                                )
                            else:
                                st.caption(
                                    ":material/fact_check: **"
                                    f"{tr_text('Method agreement')}: `"
                                    f"{ens_disp}`** ({ens_vtype_v}) "
                                    "&nbsp;|&nbsp; "
                                    f"Strelow Ring: **`{str_r_disp}`** · "
                                    f"Muller Pattern (2025): **`{mul_r_disp}`**"
                                )
                        else:
                            euc_disp = (
                                (v_methods.get("behnke") or {}).get(
                                    "unique_top_contact"
                                )
                                or top1_map.get("behnke")
                                or top1_map.get("euclidean")
                                or "—"
                            )
                            str_disp = (
                                (v_methods.get("strelow") or {}).get(
                                    "unique_top_contact"
                                )
                                or top1_map.get("strelow_directional")
                                or top1_map.get("strelow")
                                or "—"
                            )
                            bus_disp = (
                                (v_methods.get("busch") or {}).get(
                                    "unique_top_contact"
                                )
                                or top1_map.get("busch")
                                or "N/A"
                            )
                            st.caption(
                                ":material/fact_check: **"
                                f"{tr_text('Method agreement')}: `"
                                f"{ens_disp}`** ({ens_vtype_v}) &nbsp;|&nbsp; "
                                f"Behnke: **`{euc_disp}`** · "
                                f"Strelow: **`{str_disp}`** · "
                                f"Busch: **`{bus_disp}`**"
                            )

                    _render_lead_view_and_table(h_data, "single")

                    with st.expander(
                        (
                            ":material/tune: Bedside Clinical Therapeutic "
                            "Window (mA) & Side-Effect Fusion — "
                            f"{hemi}"
                            " Lead"
                        ),
                        expanded=False,
                    ):
                        st.caption(
                            (
                                "Enter bedside monopolar testing thresholds "
                                "(`Effect Onset mA` for symptom relief and "
                                "`Side-Effect Threshold mA`) to calculate the "
                                "**Therapeutic Window (`TW = SE − Effect`)**, "
                                "combine it with the LFP contact ranking, and "
                                "include it in your exported Snapshot & Report."
                            )
                        )
                        tw_store_key = f"{key_prefix}_tw_table_{hemi}"
                        tw_owner_key = f"{tw_store_key}__owner_fp"
                        curr_ds_fp = normalize_dataset_fingerprint(
                            st.session_state.get(KEY_ACTIVE_DATASET_FP)
                        )
                        saved_tw = (
                            (st.session_state.get(tw_store_key) or [])
                            if normalize_dataset_fingerprint(
                                st.session_state.get(tw_owner_key, curr_ds_fp)
                            )
                            == curr_ds_fp
                            else []
                        )
                        saved_tw_map = {
                            str(item.get("Contact") or "").strip().upper(): item
                            for item in saved_tw
                            if isinstance(item, dict)
                        }
                        init_tw_rows = []
                        for r_c in c_rows:
                            c_nm = str(r_c.get("contact", "")).strip()
                            prev_it = saved_tw_map.get(c_nm.upper(), {})
                            rk_c = r_c.get("rank")
                            rel_c = r_c.get("rel_pct")
                            init_tw_rows.append(
                                {
                                    "LFP Rank": (
                                        f"#{rk_c}" if rk_c is not None else "—"
                                    ),
                                    "Contact": c_nm,
                                    "LFP Score (%)": (
                                        round(float(rel_c), 1)
                                        if rel_c is not None
                                        else None
                                    ),
                                    "Effect_mA": prev_it.get("Effect_mA"),
                                    "SE_mA": prev_it.get("SE_mA"),
                                    "SE_Type": (
                                        "None at Max Tested mA"
                                        if str(prev_it.get("SE_Type") or "")
                                        == "None @ Max Tested mA"
                                        else str(prev_it.get("SE_Type") or "")
                                    ),
                                }
                            )
                        df_tw_init = pd.DataFrame(init_tw_rows)
                        se_type_opts = list(BEDSIDE_SIDE_EFFECT_TYPES)
                        edited_tw_df = st.data_editor(
                            df_tw_init,
                            key=f"{key_prefix}_tw_editor_{hemi}",
                            hide_index=True,
                            width="stretch",
                            disabled=["LFP Rank", "Contact", "LFP Score (%)"],
                            column_config={
                                "Effect_mA": st.column_config.NumberColumn(
                                    "Effect Onset (mA)",
                                    min_value=0.0,
                                    max_value=10.0,
                                    step=0.1,
                                    format="%.1f",
                                ),
                                "SE_mA": st.column_config.NumberColumn(
                                    "Side-Effect Thr (mA)",
                                    min_value=0.0,
                                    max_value=10.0,
                                    step=0.1,
                                    format="%.1f",
                                ),
                                "SE_Type": st.column_config.SelectboxColumn(
                                    "Limiting Side-Effect Type",
                                    options=se_type_opts,
                                ),
                            },
                        )
                        if isinstance(edited_tw_df, pd.DataFrame):
                            tw_records = edited_tw_df.to_dict(orient="records")
                            st.session_state[tw_store_key] = tw_records
                            st.session_state[tw_owner_key] = curr_ds_fp
                            any_entered = any(
                                (
                                    r_it.get("Effect_mA") is not None
                                    and not pd.isna(r_it.get("Effect_mA"))
                                )
                                or (
                                    r_it.get("SE_mA") is not None
                                    and not pd.isna(r_it.get("SE_mA"))
                                )
                                for r_it in tw_records
                            )
                            if any_entered:
                                fused_rows = fuse_fn(c_rows, tw_records)
                                st.markdown(
                                    (
                                        "**:material/fact_check: Combined LFP "
                                        "+ Clinical Therapeutic Window "
                                        "Decision Matrix**"
                                    )
                                )
                                self.display_readonly_dataframe(
                                    pd.DataFrame(fused_rows),
                                    key=f"{key_prefix}_tw_fused_grid_{hemi}",
                                    fit_columns=True,
                                )

                with wk_tab2:
                    st.caption(
                        (
                            ":material/science: **Step 1 — Bipolar Spectral "
                            "Parameterization (SpecParam / FOOOF) Feature "
                            "Extraction:** All pairs use the Global Baseline "
                            "below; toggle **Customize FOOOF fit** in **Step "
                            "1C** to refit individual flagged channels."
                        )
                    )
                    # Tier 2: Step 1 Global Baseline Parameter Expander
                    self._render_mcr_step1_global_controls(
                        cfg_field_name, hemi, h_data
                    )

                    s1_col_a, s1_col_b = st.columns(2)
                    with s1_col_a:
                        with st.container(border=True):
                            st.markdown(
                                (
                                    "**:material/show_chart: Step 1A · Bipolar "
                                    "Periodic Spectra** (`"
                                    f"{f_band[0]:.0f}"
                                    "–"
                                    f"{f_band[1]:.0f}"
                                    " Hz` Shaded)"
                                )
                            )
                            fig_s1a = (
                                self._build_mcr_step1_bipolar_inspector_figure(
                                    h_data
                                )
                            )
                            self._render_and_capture_plotly(
                                fig_s1a,
                                width="stretch",
                                key=(
                                    f"{key_prefix}"
                                    "_step1_bip_"
                                    f"{hemi}"
                                    "_"
                                    f"{h_data.get('session_label', 's1')}"
                                ),
                            )
                    with s1_col_b:
                        with st.container(border=True):
                            st.markdown(
                                (
                                    "**:material/bar_chart: Step 1B · "
                                    "Periodic vs. Raw Band Power** ($1/f$ Bias "
                                    "Audit)"
                                )
                            )
                            fig_s1b = self._build_mcr_step1b_bar_figure(h_data)
                            self._render_and_capture_plotly(
                                fig_s1b,
                                width="stretch",
                                key=(
                                    f"{key_prefix}"
                                    "_step1b_bar_"
                                    f"{hemi}"
                                    "_"
                                    f"{h_data.get('session_label', 's1')}"
                                ),
                            )

                    bip_channels = h_data.get("bipolar_channels", [])
                    if bip_channels:
                        flagged_bips = [
                            b
                            for b in bip_channels
                            if b.get("needs_refit", False)
                        ]
                        with st.container(border=True):
                            hdr_c1, hdr_c2 = st.columns(
                                [7.2, 2.8], vertical_alignment="center"
                            )
                            with hdr_c1:
                                ovr_badge_str = (
                                    (
                                        " &nbsp; :blue-badge["
                                        f"{n_custom_hemi}"
                                        " Custom Channel Fit Active]"
                                    )
                                    if n_custom_hemi > 0
                                    else (
                                        " &nbsp; :gray-badge[All Pairs Using "
                                        "Global Baseline]"
                                    )
                                )
                                fit_health_badge = (
                                    (
                                        " &nbsp; :orange-badge[:material/"
                                        "warning: "
                                        f"{len(flagged_bips)}"
                                        " Pair(s) Need Fit Review]"
                                    )
                                    if flagged_bips
                                    else (
                                        " &nbsp; :green-badge[✓ All "
                                        f"{len(bip_channels)}"
                                        " Pairs Fit Cleanly (R² ≥ 0.85)]"
                                    )
                                )
                                st.markdown(
                                    (
                                        "**:material/ssid_chart: Step 1C · "
                                        "Per-Pair $1/f^{\\chi}$ Slope, "
                                        "Gaussian Peak Fit & Per-Channel "
                                        "Override**"
                                        f"{ovr_badge_str}"
                                        f"{fit_health_badge}"
                                    )
                                )
                            with hdr_c2:
                                if n_custom_hemi > 0:
                                    st.button(
                                        (
                                            ":material/restart_alt: Reset All ("
                                            f"{n_custom_hemi}"
                                            ") to Global"
                                        ),
                                        key=(
                                            f"{cfg_field_name}"
                                            "_mcr_rst_all_"
                                            f"{hemi}"
                                        ),
                                        on_click=rst_all_cb,
                                        args=(cfg_field_name, hemi),
                                        width="stretch",
                                        help=(
                                            "Revert all per-channel custom "
                                            "FOOOF overrides in this "
                                            "hemisphere back to the Step 1 "
                                            "Global Baseline."
                                        ),
                                    )

                            if flagged_bips:
                                flagged_summary = ", ".join(
                                    (
                                        "**`"
                                        f"{b['display_pair']}"
                                        "`** ("
                                        f"{b.get('fit_diagnosis', '')}"
                                        ")"
                                    )
                                    for b in flagged_bips[:4]
                                )
                                st.caption(
                                    (
                                        ":material/warning: **Actionable Fit "
                                        "Check:** "
                                        f"{flagged_summary}"
                                        ". Select a flagged pair in the "
                                        "dropdown below and toggle **Customize "
                                        "FOOOF fit** (e.g., switch to `Knee` "
                                        "mode or adjust `f_max`) to improve "
                                        "its fit."
                                    )
                                )

                            bip_pcode_list = [
                                b["pair_code"] for b in bip_channels
                            ]
                            bip_labels_map = {
                                b["pair_code"]: (
                                    (
                                        "[Needs Fit Check] "
                                        if b.get("needs_refit")
                                        else ""
                                    )
                                    + f"{b['display_pair']}"
                                    + (
                                        " [Custom Fit]"
                                        if b.get("has_custom_override")
                                        else ""
                                    )
                                    + (
                                        " · R²="
                                        f"{b['r_squared']:.3f}"
                                        ", χ="
                                        f"{b['aperiodic_exponent']:.2f}"
                                    )
                                )
                                for b in bip_channels
                            }

                            sel_col, tog_col = st.columns(
                                [6.2, 3.8], vertical_alignment="center"
                            )
                            with sel_col:

                                def _fmt_pcode(pc, pmap=bip_labels_map):
                                    return pmap.get(pc, pc)

                                sel_pcode = st.selectbox(
                                    (
                                        "Select recorded bipolar pair to "
                                        "inspect empirical log10(PSD) vs. "
                                        "fitted 1/f^χ slope & periodic peaks"
                                    ),
                                    options=bip_pcode_list,
                                    format_func=_fmt_pcode,
                                    index=0,
                                    key=(
                                        f"{key_prefix}"
                                        "_step1_fit_sel_pcode_"
                                        f"{hemi}"
                                        "_"
                                        f"{h_data.get('session_label', 's1')}"
                                    ),
                                )
                            sel_idx = (
                                bip_pcode_list.index(sel_pcode)
                                if sel_pcode in bip_pcode_list
                                else 0
                            )
                            sel_bip = bip_channels[sel_idx]
                            pcode_cur = sel_bip["pair_code"]
                            suffix_cur = f"{hemi}_{pcode_cur}"
                            store_cur = (
                                st.session_state.get(
                                    (
                                        f"{cfg_field_name}"
                                        "_mcr_channel_overrides_store"
                                    )
                                )
                                or {}
                            ).get(f"{hemi}:{pcode_cur}", {})

                            en_k = f"{cfg_field_name}_mcr_ovr_en_{suffix_cur}"
                            if en_k not in st.session_state:
                                st.session_state[en_k] = bool(
                                    store_cur.get(
                                        "enabled",
                                        sel_bip.get(
                                            "has_custom_override", False
                                        ),
                                    )
                                )

                            with tog_col:
                                is_custom_pair = st.toggle(
                                    (
                                        "Customize FOOOF fit for "
                                        f"{sel_bip['display_pair']}"
                                        " only"
                                    ),
                                    key=en_k,
                                    on_change=ovr_cb,
                                    args=(cfg_field_name, hemi, pcode_cur),
                                    help=(
                                        "Enable a per-channel FOOOF "
                                        "override for this specific "
                                        "bipolar pair without altering the "
                                        "other recorded channels. "
                                        "Immediately updates F_b, W_cb "
                                        "contributions, and the 3D Lead "
                                        "Ranking."
                                    ),
                                )

                            if is_custom_pair:
                                ap_k = (
                                    f"{cfg_field_name}_mcr_ovr_ap_{suffix_cur}"
                                )
                                opt_k = (
                                    f"{cfg_field_name}_mcr_ovr_opt_{suffix_cur}"
                                )
                                minpk_k = (
                                    f"{cfg_field_name}"
                                    "_mcr_ovr_minpk_"
                                    f"{suffix_cur}"
                                )
                                fmax_k = (
                                    f"{cfg_field_name}"
                                    "_mcr_ovr_fmax_"
                                    f"{suffix_cur}"
                                )
                                maxpks_k = (
                                    f"{cfg_field_name}"
                                    "_mcr_ovr_maxpks_"
                                    f"{suffix_cur}"
                                )

                                def_ap_lbl = (
                                    "Knee (1/(k + f^χ))"
                                    if str(
                                        store_cur.get(
                                            "aperiodic_mode",
                                            sel_bip.get(
                                                "ch_aperiodic_mode", "fixed"
                                            ),
                                        )
                                    )
                                    == "knee"
                                    else "Fixed (1/f^χ)"
                                )
                                def_opt_lbl = (
                                    "Standard Greedy Fit"
                                    if str(
                                        store_cur.get(
                                            "opt_model",
                                            sel_bip.get("ch_opt_model", "bic"),
                                        )
                                    )
                                    == "default"
                                    else "BIC Peak Model Selection"
                                )
                                def_minpk = float(
                                    store_cur.get(
                                        "min_peak_height",
                                        sel_bip.get(
                                            "ch_min_peak_height",
                                            h_data.get("min_peak_height", 0.08),
                                        ),
                                    )
                                )
                                def_fmax = int(
                                    round(
                                        float(
                                            store_cur.get(
                                                "fooof_f_max",
                                                sel_bip.get(
                                                    "ch_fooof_f_max",
                                                    h_data.get(
                                                        "fooof_f_max", 45.0
                                                    ),
                                                ),
                                            )
                                        )
                                    )
                                )
                                def_maxpks = int(
                                    store_cur.get(
                                        "max_n_peaks",
                                        sel_bip.get(
                                            "ch_max_n_peaks",
                                            h_data.get("max_n_peaks", 3),
                                        ),
                                    )
                                )

                                if ap_k not in st.session_state:
                                    st.session_state[ap_k] = def_ap_lbl
                                if opt_k not in st.session_state:
                                    st.session_state[opt_k] = def_opt_lbl
                                elif (
                                    st.session_state.get(opt_k)
                                    == "BIC Optimal (ms-specparam)"
                                ):
                                    st.session_state[opt_k] = (
                                        "BIC Peak Model Selection"
                                    )
                                if minpk_k not in st.session_state:
                                    st.session_state[minpk_k] = def_minpk
                                if fmax_k not in st.session_state:
                                    st.session_state[fmax_k] = def_fmax
                                if maxpks_k not in st.session_state:
                                    st.session_state[maxpks_k] = def_maxpks

                                oc1, oc2, oc3, oc4, oc5, oc6 = st.columns(
                                    [2.2, 2.4, 1.6, 1.8, 1.4, 1.4],
                                    vertical_alignment="bottom",
                                )
                                with oc1:
                                    st.selectbox(
                                        f"{sel_bip['pair_code']} · 1/f Mode",
                                        options=[
                                            "Fixed (1/f^χ)",
                                            "Knee (1/(k + f^χ))",
                                        ],
                                        key=ap_k,
                                        on_change=ovr_cb,
                                        args=(cfg_field_name, hemi, pcode_cur),
                                    )
                                with oc2:
                                    st.selectbox(
                                        (
                                            f"{sel_bip['pair_code']}"
                                            " · Model Selection"
                                        ),
                                        options=[
                                            "BIC Peak Model Selection",
                                            "Standard Greedy Fit",
                                        ],
                                        key=opt_k,
                                        on_change=ovr_cb,
                                        args=(cfg_field_name, hemi, pcode_cur),
                                    )
                                with oc3:
                                    st.number_input(
                                        "Min Peak (log10)",
                                        min_value=0.02,
                                        max_value=0.50,
                                        step=0.02,
                                        key=minpk_k,
                                        on_change=ovr_cb,
                                        args=(cfg_field_name, hemi, pcode_cur),
                                    )
                                with oc4:
                                    st.slider(
                                        "Upper Fit f_max (Hz)",
                                        min_value=35,
                                        max_value=95,
                                        step=5,
                                        key=fmax_k,
                                        on_change=ovr_cb,
                                        args=(cfg_field_name, hemi, pcode_cur),
                                    )
                                with oc5:
                                    st.slider(
                                        "Max Peaks",
                                        min_value=1,
                                        max_value=6,
                                        step=1,
                                        key=maxpks_k,
                                        on_change=ovr_cb,
                                        args=(cfg_field_name, hemi, pcode_cur),
                                    )
                                with oc6:
                                    st.button(
                                        ":material/restart_alt: Reset Pair",
                                        key=(
                                            f"{cfg_field_name}"
                                            "_mcr_rst_pair_"
                                            f"{suffix_cur}"
                                        ),
                                        on_click=rst_pair_cb,
                                        args=(cfg_field_name, hemi, pcode_cur),
                                        width="stretch",
                                        help=(
                                            "Reset "
                                            f"{sel_bip['display_pair']}"
                                            " back to the Step 1 Global "
                                            "Baseline."
                                        ),
                                    )

                            st.caption(
                                (
                                    "**`"
                                    f"{sel_bip['display_pair']}"
                                    "` Fit (`"
                                    f"{sel_bip.get('fit_config_str', 'Global')}"
                                    "`):** `R² = "
                                    f"{sel_bip['r_squared']:.3f}"
                                    "` · `1/f Exponent χ = "
                                    f"{sel_bip['aperiodic_exponent']:.2f}"
                                    "` · `Offset b = "
                                    f"""{
                                        sel_bip.get(
                                            "aperiodic_offset", 0.0
                                        ):.2f}"""
                                    "` · `BF₀₁ = "
                                    f"{sel_bip.get('bayes_factor', 1.0):.2f}"
                                    "`"
                                )
                            )
                            fig_fit = self._build_mcr_step1_fooof_fit_figure(
                                sel_bip, f_band=f_band
                            )
                            self._render_and_capture_plotly(
                                fig_fit,
                                width="stretch",
                                key=(
                                    f"{key_prefix}"
                                    "_step1_fit_plot_"
                                    f"{hemi}"
                                    "_"
                                    f"{h_data.get('session_label', 's1')}"
                                    "_"
                                    f"{sel_bip['pair_code']}"
                                ),
                            )

                    df_bip_action = pd.DataFrame(
                        [
                            {
                                "Bipolar Pair": b["display_pair"],
                                "Survey Pass": b["survey_pass"]
                                or "Simultaneous",
                                "Fit Diagnosis & Action": b.get(
                                    "fit_diagnosis",
                                    f"✓ Good Fit (R²={b['r_squared']:.2f})",
                                ),
                                "FOOOF R²": round(b["r_squared"], 3),
                                "Dominant Beta Peak": (
                                    (
                                        f"{b['fooof_beta_cf']:.1f}"
                                        " Hz (+"
                                        f"{b['fooof_beta_pw']:.2f}"
                                        " dB)"
                                    )
                                    if (
                                        np.isfinite(b["fooof_beta_cf"])
                                        and b["fooof_beta_pw"] > 0
                                    )
                                    else "No Peak in Band"
                                ),
                                ("Periodic Beta Power"): (
                                    f"{b['fooof_periodic_beta_lin']:.3f}"
                                    " a.u. ("
                                    f"""{
                                        b.get(
                                            "fooof_periodic_beta_db", 0.0
                                        ):+.2f}"""
                                    " dB > 1/f)"
                                ),
                            }
                            for b in bip_channels
                        ]
                    )
                    self.display_readonly_dataframe(
                        df_bip_action,
                        key=(
                            f"{key_prefix}"
                            "_step1_bip_act_"
                            f"{hemi}"
                            "_"
                            f"{h_data.get('session_label', 's1')}"
                        ),
                        column_tooltips={
                            ("Bipolar Pair"): (
                                "Recorded differential sensing pair on this "
                                "hemisphere lead."
                            ),
                            ("Survey Pass"): (
                                "Sequential Survey pass in which this bipolar "
                                "pair was recorded (Pass 1 Rings, Pass 2 Horiz "
                                "Segments, Pass 3 Vert Segments)."
                            ),
                            ("Fit Diagnosis & Action"): (
                                "Automatic FOOOF fit quality diagnosis: flags "
                                "any pair with R² < 0.85, unusual 1/f slope χ, "
                                "or hardware SQC artifact so you can select "
                                "and refit it in Step 1C above."
                            ),
                            ("FOOOF R²"): (
                                "Variance explained (R²) of the FOOOF model "
                                "fit (≥0.85 indicates a reliable model fit)."
                            ),
                            ("Dominant Beta Peak"): (
                                "Center frequency (Hz) and peak height (dB "
                                "above 1/f^χ) of the dominant Gaussian peak "
                                "inside the target band."
                            ),
                            ("Periodic Beta Power"): (
                                "Mean oscillatory Beta power above the 1/f^χ "
                                "background inside the target band (the "
                                "feature F_b passed into Step 2)."
                            ),
                        },
                        fit_columns=True,
                    )

                    with st.expander(
                        (
                            ":material/table_view: View Raw Spectral Fit & "
                            "Burst Parameters"
                        ),
                        expanded=False,
                    ):
                        df_bip_raw = pd.DataFrame(
                            [
                                {
                                    "Bipolar Pair": b["display_pair"],
                                    "Pair Code": b["pair_code"],
                                    "Fit Config": b.get(
                                        "fit_config_str", "Global"
                                    ),
                                    "Type": "Directional Segment"
                                    if b["is_segment"]
                                    else (
                                        "Virtual Ring"
                                        if b["is_virtual"]
                                        else "Hardware Ring"
                                    ),
                                    "FOOOF Periodic Power (lin)": round(
                                        b["fooof_periodic_beta_lin"], 4
                                    ),
                                    "FOOOF Periodic (dB > 1/f)": round(
                                        b.get("fooof_periodic_beta_db", 0.0), 3
                                    ),
                                    "FOOOF Peak CF (Hz)": round(
                                        b["fooof_beta_cf"], 2
                                    )
                                    if np.isfinite(b["fooof_beta_cf"])
                                    else None,
                                    "FOOOF Peak PW (dB)": round(
                                        b["fooof_beta_pw"], 3
                                    ),
                                    "Raw Band Power (lin)": round(
                                        b["raw_beta_lin"], 4
                                    ),
                                    "1/f Offset (b)": round(
                                        b.get("aperiodic_offset", 0.0), 3
                                    ),
                                    "1/f Exponent (χ)": round(
                                        b["aperiodic_exponent"], 2
                                    ),
                                    "FOOOF R²": round(b["r_squared"], 3),
                                    "FOOOF MAE": round(b.get("mae", 0.0), 4),
                                    "FOOOF BIC": round(b.get("bic", 0.0), 1),
                                    "BF_01 (Null/Peak)": round(
                                        b.get("bayes_factor", 1.0), 2
                                    ),
                                    f"Bursts >{burst_cut_ms:.0f}ms (%)": round(
                                        b["burst_long_pct"], 1
                                    ),
                                    "Burst Rate (/min)": round(
                                        b["burst_rate"], 1
                                    ),
                                    "LZC Complexity": round(b["lzc"], 3),
                                    "Survey Pass": b["survey_pass"]
                                    or "Simultaneous",
                                    "Pass Timestamp": b["pass_dt"],
                                    "Hardware SQC": b["hw_artifact"] or "OK",
                                }
                                for b in bip_channels
                            ]
                        )
                        self.display_readonly_dataframe(
                            df_bip_raw,
                            key=(
                                f"{key_prefix}"
                                "_step1_bip_raw_"
                                f"{hemi}"
                                "_"
                                f"{h_data.get('session_label', 's1')}"
                            ),
                            fit_columns=False,
                        )

                with wk_tab3:
                    s2_view_data = h_data
                    s2_methods = h_data.get("methods") or {}
                    s2_opts = (
                        [
                            f"s2_{mk}"
                            for mk in ("behnke", "strelow", "busch")
                            if (s2_methods.get(mk) or {}).get("status")
                            == "available"
                        ]
                        if (
                            str(h_data.get("contact_scope") or "")
                            == "directional_6_seg"
                            and str(h_data.get("method") or "comparison")
                            == "comparison"
                        )
                        else []
                    )
                    if len(s2_opts) >= 2:
                        s2_lbl_map = {
                            "s2_behnke": tr_text("Behnke (3D 1/d²)"),
                            "s2_strelow": tr_text("Strelow (Endpoint 1/d)"),
                            "s2_busch": tr_text("Busch (Frequency Ratio)"),
                        }
                        s2_pill_key = f"{key_prefix}_step2_m_pill_{hemi}"
                        if st.session_state.get(s2_pill_key) not in s2_opts:
                            st.session_state[s2_pill_key] = s2_opts[0]
                        s2_raw = st.segmented_control(
                            ":material/functions: Inspect Step 2 Estimator",
                            options=s2_opts,
                            format_func=s2_lbl_map.__getitem__,
                            key=s2_pill_key,
                        )
                        s2_sel = s2_raw if s2_raw in s2_opts else s2_opts[0]
                        if s2_sel == "s2_busch":
                            s2_view_data = {
                                **h_data,
                                "method": "busch",
                                "contrib_mode": "busch_spectral_product",
                            }
                        elif s2_sel == "s2_strelow":
                            st_obj = s2_methods.get("strelow") or {}
                            w_m = st_obj.get("weights") or {}
                            c_m = st_obj.get("linear_contributions") or {}
                            w_cids = list(h_data.get("weight_contacts") or [])
                            w_pcodes = list(
                                h_data.get("weight_pair_codes") or []
                            )
                            s2_view_data = {
                                **h_data,
                                "method": "strelow",
                                "contrib_mode": "direct_linear_projection",
                                "weight_matrix": [
                                    [
                                        float(w_m.get(c, {}).get(pc, 0.0))
                                        for pc in w_pcodes
                                    ]
                                    for c in w_cids
                                ],
                                "contrib_matrix": [
                                    [
                                        float(c_m.get(c, {}).get(pc, 0.0))
                                        for pc in w_pcodes
                                    ]
                                    for c in w_cids
                                ],
                            }
                    cmode = str(
                        s2_view_data.get(
                            "contrib_mode", "direct_linear_projection"
                        )
                    )
                    if cmode in (
                        "nonlinear_busch_spectral",
                        "nonlinear_busch_attribution",
                        "busch_spectral_product",
                    ):
                        st.caption(
                            (
                                ":material/functions: **Step 2 — Busch "
                                "Frequency-Resolved Spectral Decomposition:** "
                                "Ring Reference Spectra $R_L(f)$ (`0-2`, "
                                "`1-3`), Vertical Directional Spectra "
                                "$V_d(f)$ (`1A-2A`, `1B-2B`, `1C-2C`), and "
                                "Integrated Monopolar Contact Scores $S_c = "
                                "\\sum_f R_L(f) \\cdot V_d(f) / "
                                "\\sum_m V_m(f)$ "
                                "(no linear $W_{c,b}$ matrix exists for Busch)."
                            )
                        )
                    else:
                        st.caption(
                            (
                                ":material/grid_on: **Step 2 — Spatial "
                                "Projection & Attribution Matrix:** Pure "
                                "published geometric weights $W_{c,b}$ (Left) "
                                "and contact biomarker contributions "
                                "$C_{c,b} = W_{c,b} \\cdot F_b$ whose row sums "
                                "reconstruct contact scores $S_c$ (Right)."
                            )
                        )
                    # Tier 2: Step 2 Spatial Weighting & Pair Exclusion Controls
                    self._render_mcr_step2_spatial_controls(
                        cfg_field_name, hemi, h_data
                    )
                    fig_s2 = self._build_mcr_step2_weight_matrix_figure(
                        s2_view_data
                    )
                    self._render_and_capture_plotly(
                        fig_s2,
                        width="stretch",
                        key=(
                            f"{key_prefix}"
                            "_step2_wmat_"
                            f"{hemi}"
                            "_"
                            f"{h_data.get('session_label', 's1')}"
                        ),
                    )
                    mul_method_obj = (h_data.get("methods") or {}).get(
                        "muller_ring"
                    ) or {}
                    if mul_method_obj.get("status") == "available":
                        dt_info = mul_method_obj.get("decision_tree") or {}
                        with st.expander(
                            (
                                ":material/grid_on: Muller et al. (2025) "
                                "Pattern-Based Ring-Level Intermediate "
                                "Procedure (Arr → Arr3 / Arr4 → Arr_tot & "
                                "Decision Tree)"
                            ),
                            expanded=str(h_data.get("method")) == "muller_ring",
                        ):
                            st.caption(
                                (
                                    "**Muller et al. (2025, npj Parkinson's "
                                    "Disease, Fig. 4–5):** Combines **Method 1 "
                                    "(`Arr3`)** (mean of the 3 bipolar "
                                    "channels sharing ring $r$) and **Method 2 "
                                    "(`Arr4`)** (surrounding pair `0-2` for "
                                    "Ring 1 and `1-3` for Ring 2) via "
                                    "element-wise maximum `Arr_tot = max(Arr3, "
                                    "Arr4)`, alongside the online **Selection "
                                    "Tree** (Top-3 channels) and **Elimination "
                                    "Tree** (Bottom-3 channels)."
                                )
                            )
                            fig_mul = self._build_mcr_muller_procedure_figure(
                                h_data
                            )
                            self._render_and_capture_plotly(
                                fig_mul,
                                width="stretch",
                                key=(
                                    f"{key_prefix}"
                                    "_step2_muller_"
                                    f"{hemi}"
                                    "_"
                                    f"{h_data.get('session_label', 's1')}"
                                ),
                            )
                            sel_p_str = " → ".join(
                                dt_info.get("selection_path") or []
                            )
                            elim_p_str = " → ".join(
                                dt_info.get("elimination_path") or []
                            )
                            s_pair = dt_info.get("selected_pair", "—")
                            s_cands = list(
                                dt_info.get("candidate_set")
                                or dt_info.get("selected_contacts")
                                or ()
                            )
                            s_c1 = s_cands[0] if len(s_cands) > 0 else "—"
                            s_c2 = s_cands[1] if len(s_cands) > 1 else "—"
                            e_pair = dt_info.get("eliminated_pair", "—")
                            surv_pair = dt_info.get("surviving_pair", "—")
                            st.caption(
                                ":material/account_tree: **Online Decision "
                                "Tree (Fig. 4B–C):** Selection Tree "
                                f"(`{sel_p_str}`) → Candidate Set "
                                f"**`{s_pair}`** (Unordered Candidates: "
                                f"**`Ring {s_c1}`**, **`Ring {s_c2}`**) "
                                "&nbsp;|&nbsp; "
                                f"Elimination Tree (`{elim_p_str}`) → "
                                f"Eliminate **`{e_pair}`** (Surviving Set: "
                                f"**`{surv_pair}`**)"
                            )

                with wk_tab4:
                    st.caption(
                        (
                            ":material/compass_calibration: **Intermediate "
                            "Step 3 — 3D Center of Gravity (CoG; "
                            "$z_{\\text{CoG}}, \\theta_{\\text{CoG}}$), "
                            "Simultaneous-Pass $180^\\circ$ Dipole "
                            "Phase-Reversal & Within-Pass Weighted Phase-Lag "
                            "Index (wPLI):**"
                        )
                    )
                    cg1, cg2, cg3 = st.columns(3)
                    with cg1:
                        zc_mm = h_data.get("z_cog_mm")
                        zc_lv = h_data.get("z_cog_level")
                        zc_src_m = h_data.get("z_cog_source_method")
                        st.metric(
                            "Axial Sweet-Spot (z_CoG)",
                            (
                                f"{float(zc_mm):.2f} mm"
                                if zc_mm is not None
                                and np.isfinite(float(zc_mm))
                                else tr_text("Not assessable")
                            ),
                            (
                                f"Lead Level {float(zc_lv):.2f} (d = "
                                f"{float(h_data.get('d_mm', 2.0)):.1f} mm)"
                                + (f" · {zc_src_m}" if zc_src_m else "")
                                if zc_lv is not None
                                and np.isfinite(float(zc_lv))
                                else tr_text("Not assessable")
                            ),
                        )
                    with cg2:
                        th_val = h_data.get("theta_cog_deg")
                        th_finite = th_val is not None and np.isfinite(
                            float(th_val)
                        )
                        ds_raw = h_data.get("dir_selectivity")
                        ds_str = (
                            f"Vector Selectivity: {float(ds_raw or 0.0):.2f}"
                            if ds_raw is not None
                            else tr_text("Not assessable")
                        )
                        st.metric(
                            "Directional Vector (θ_CoG)",
                            (
                                "Ring-only (Omnidirectional)"
                                if is_ring_lead
                                else (
                                    f"{float(th_val):.1f}°"
                                    if th_finite
                                    else "Omnidirectional"
                                )
                            ),
                            (
                                "Omnidirectional 4-ring geometry"
                                if is_ring_lead
                                else ds_str
                            ),
                        )
                    with cg3:
                        mw_val = h_data.get("mean_wpli")
                        st.metric(
                            "Within-Pass Beta wPLI",
                            (
                                f"{float(mw_val):.3f}"
                                if mw_val is not None
                                and np.isfinite(float(mw_val))
                                else tr_text("Not assessable")
                            ),
                            str(
                                h_data.get("network_type")
                                or tr_text("Not assessable")
                            ).split(" (", maxsplit=1)[0],
                        )

                    if h_data.get("phase_reversals"):
                        df_rev = pd.DataFrame(
                            [
                                {
                                    "Adjacent Pair A": r["pair_a"],
                                    "Adjacent Pair B": r["pair_b"],
                                    ("Shared Contact"): (
                                        f"Contact {r['shared_contact']}"
                                    ),
                                    "Zero-Lag r": round(r["r"], 3),
                                    "Phase Lag Δφ (°)": round(r["dphi_deg"], 1),
                                    ("180° Dipole Phase Reversal"): (
                                        "[REVERSAL] YES (Focal Source at "
                                        "Shared Contact)"
                                    )
                                    if r["is_reversal"]
                                    else "No (In-Phase / Passive Gradient)",
                                }
                                for r in h_data["phase_reversals"]
                            ]
                        )
                        st.markdown(
                            (
                                "**:material/bolt: Simultaneous-Pass Adjacent "
                                "Bipolar Phase-Reversal Check**"
                            )
                        )
                        self.display_readonly_dataframe(
                            df_rev,
                            key=(
                                f"{key_prefix}"
                                "_step3_rev_"
                                f"{hemi}"
                                "_"
                                f"{h_data.get('session_label', 's1')}"
                            ),
                            column_tooltips={
                                ("Adjacent Pair A"): (
                                    "First bipolar ring pair recorded "
                                    "simultaneously in Pass 1."
                                ),
                                ("Adjacent Pair B"): (
                                    "Adjacent bipolar ring pair sharing the "
                                    "middle contact in the same pass."
                                ),
                                ("Shared Contact"): (
                                    "Physical ring contact shared by Pair A "
                                    "and Pair B."
                                ),
                                ("Zero-Lag r"): (
                                    "Pearson correlation r between bandpassed "
                                    "signals (negative r <= -0.20 indicates "
                                    "polarity inversion across the shared "
                                    "contact)."
                                ),
                                ("Phase Lag Δφ (°)"): (
                                    "Mean instantaneous Hilbert phase "
                                    "difference Δφ in degrees (|Δφ| >= 115° "
                                    "indicates ~180° dipole phase reversal)."
                                ),
                                ("180° Dipole Phase Reversal"): (
                                    "Indicates whether a focal dipole source "
                                    "sits directly at the shared middle "
                                    "contact."
                                ),
                            },
                            fit_columns=True,
                        )
                    else:
                        st.info(
                            (
                                ":material/info: No simultaneous adjacent ring "
                                "pairs (`0-1` & `1-2`, or `1-2` & `2-3`) were "
                                "recorded in the same pass to evaluate "
                                "zero-lag phase reversal."
                            )
                        )

    @staticmethod
    def _build_mcr_step1_bipolar_inspector_figure(h_data: dict) -> go.Figure:
        """Build Step 1A bipolar FOOOF periodic power spectra Plotly figure.

        Renders periodic power (dB above 1/f aperiodic fit) with shaded target
        frequency band inside its own `st.container(border=True)` card per
        `docs/technical/architecture-and-ui.md` Section 5.2 so titles never
        clip and legends never collide.
        """
        bip_list = h_data.get("bipolar_channels", [])
        f_band = h_data.get("freq_band", (13.0, 30.0))

        fig = go.Figure()
        palette = OKABE_ITO_PALETTE
        dash_cycle = ("solid", "dash", "dot")
        for idx, b in enumerate(bip_list):
            freqs = b.get("freqs", [])
            per_db = b.get("periodic_db_spec", [])
            if freqs and per_db and len(freqs) == len(per_db):
                col = palette[idx % len(palette)]
                dash_s = dash_cycle[(idx // len(palette)) % len(dash_cycle)]
                trace_lbl = b["display_pair"] + (
                    " [Custom]" if b.get("has_custom_override") else ""
                )
                fig.add_trace(
                    go.Scatter(
                        x=freqs,
                        y=per_db,
                        mode="lines",
                        name=trace_lbl,
                        line=dict(
                            color=col,
                            width=2.2 if idx < 3 else 1.5,
                            dash=dash_s,
                        ),
                        hovertemplate=(
                            "<b>"
                            f"{trace_lbl}"
                            "</b><br>Freq: %{x:.1f} Hz<br>Periodic Power: "
                            "%{y:.2f} dB above 1/f<extra></extra>"
                        ),
                    )
                )

        fig.add_vrect(
            x0=float(f_band[0]),
            x1=float(f_band[1]),
            fillcolor="rgba(26, 115, 232, 0.10)",
            line=dict(color="rgba(26, 115, 232, 0.45)", width=1.2, dash="dot"),
        )

        fig.update_layout(
            xaxis=dict(title="Frequency (Hz)", title_standoff=8),
            yaxis=dict(title="Periodic Power Above 1/f (dB a.u.)"),
            height=345,
            margin=dict(l=52, r=18, t=16, b=82),
            template="plotly_white",
            hoverlabel=dict(namelength=-1),
            legend=dict(
                orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5
            ),
        )
        return fig

    @staticmethod
    def _build_mcr_step1b_bar_figure(h_data: dict) -> go.Figure:
        """

        Build Step 1B Plotly figure: Side-by-Side Normalized FOOOF Periodic
        Power vs. Raw Uncorrected
        Band Power across recorded bipolar pairs, with top-anchored
        non-overlapping legend.

        """
        bip_list = h_data.get("bipolar_channels", [])
        fig = go.Figure()

        if bip_list:
            pairs_lbl = [
                b["display_pair"]
                + (" *" if b.get("has_custom_override") else "")
                for b in bip_list
            ]
            max_per = (
                max(
                    (b["fooof_periodic_beta_lin"] for b in bip_list),
                    default=0.0,
                )
                or 1.0
            )
            max_raw = (
                max((b["raw_beta_lin"] for b in bip_list), default=0.0) or 1.0
            )
            per_norm = [
                100.0 * b["fooof_periodic_beta_lin"] / max_per for b in bip_list
            ]
            raw_norm = [100.0 * b["raw_beta_lin"] / max_raw for b in bip_list]

            fig.add_trace(
                go.Bar(
                    x=pairs_lbl,
                    y=per_norm,
                    name="FOOOF Periodic (% of Max)",
                    marker_color="#1A73E8",
                    hovertemplate=(
                        "<b>%{x}</b><br>FOOOF Periodic: %{y:.1f}%<extra></"
                        "extra>"
                    ),
                )
            )
            fig.add_trace(
                go.Bar(
                    x=pairs_lbl,
                    y=raw_norm,
                    name="Raw Uncorrected (% of Max)",
                    marker_color="rgba(148, 163, 184, 0.78)",
                    hovertemplate=(
                        "<b>%{x}</b><br>Raw Uncorrected: %{y:.1f}%<extra></"
                        "extra>"
                    ),
                )
            )

        x_axis_cfg: dict[str, Any] = dict(tickangle=-28, automargin=True)
        if bip_list:
            x_axis_cfg.update(
                tickmode="array",
                tickvals=list(pairs_lbl),
                ticktext=list(pairs_lbl),
            )
        fig.update_layout(
            barmode="group",
            xaxis=x_axis_cfg,
            yaxis=dict(title="Normalized Channel Feature (%)", range=[0, 108]),
            height=345,
            margin=dict(l=52, r=18, t=38, b=58),
            template="plotly_white",
            hoverlabel=dict(namelength=-1),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="center",
                x=0.5,
            ),
        )
        return fig

    @staticmethod
    def _build_mcr_step1_fooof_fit_figure(
        b_entry: dict, f_band: tuple = (13.0, 30.0)
    ) -> go.Figure:
        """

        Build a Streaming-style FOOOF 1/f^χ Aperiodic Slope & Full Model Fit
        inspector figure
        for a single bipolar channel in Step 1C (`wk_tab2`), rendered inside its
        own bordered
        Streamlit card (with native Markdown header above so titles never clip).

        """
        freqs = np.asarray(b_entry.get("freqs", []), dtype=float)
        raw_log10 = np.asarray(b_entry.get("raw_log10_spec", []), dtype=float)
        ap_log10 = np.asarray(b_entry.get("ap_log10_spec", []), dtype=float)
        mod_log10 = np.asarray(
            b_entry.get("modeled_log10_spec", []), dtype=float
        )

        fig = go.Figure()
        r2_v = float(b_entry.get("r_squared", 0.0))
        bic_v = float(b_entry.get("bic", 0.0))
        off_v = float(b_entry.get("aperiodic_offset", 0.0))
        exp_v = float(b_entry.get("aperiodic_exponent", 0.0))
        ap_mode_ch = str(b_entry.get("ch_aperiodic_mode", "fixed"))
        peaks = b_entry.get("peaks_list", []) or []

        if freqs.size > 0 and raw_log10.size == freqs.size:
            fig.add_trace(
                go.Scatter(
                    x=freqs,
                    y=raw_log10,
                    mode="lines",
                    name="Empirical log₁₀(PSD)",
                    line=dict(color="#334155", width=1.8),
                    hovertemplate=(
                        "Freq: %{x:.1f} Hz<br>Empirical log₁₀(PSD): "
                        "%{y:.3f}<extra></extra>"
                    ),
                )
            )
        if freqs.size > 0 and ap_log10.size == freqs.size:
            ap_name = (
                f"Fitted 1/(k+f^χ) Knee Slope (b={off_v:.2f}, χ={exp_v:.2f})"
                if ap_mode_ch == "knee"
                else f"Fitted 1/f^χ Slope (b={off_v:.2f}, χ={exp_v:.2f})"
            )
            fig.add_trace(
                go.Scatter(
                    x=freqs,
                    y=ap_log10,
                    mode="lines",
                    name=ap_name,
                    line=dict(color="#D55E00", width=2.2, dash="dash"),
                    hovertemplate=(
                        "Freq: %{x:.1f} Hz<br>Aperiodic 1/f^χ Fit: "
                        "%{y:.3f}<extra></extra>"
                    ),
                )
            )
        if freqs.size > 0 and mod_log10.size == freqs.size:
            fig.add_trace(
                go.Scatter(
                    x=freqs,
                    y=mod_log10,
                    mode="lines",
                    name=f"Full FOOOF Model (R²={r2_v:.3f}, BIC={bic_v:.1f})",
                    line=dict(color="#0072B2", width=2.5),
                    fill="tonexty" if ap_log10.size == freqs.size else None,
                    fillcolor="rgba(0, 114, 178, 0.14)",
                    hovertemplate=(
                        "Freq: %{x:.1f} Hz<br>FOOOF Model Fit: %{y:.3f}<extra>"
                        "</extra>"
                    ),
                )
            )

        for pk in peaks:
            cf = pk.get("cf")
            pw = pk.get("pw")
            bw = pk.get("bw")
            if cf is not None and np.isfinite(cf):
                fig.add_vline(
                    x=float(cf),
                    line_width=1.3,
                    line_dash="dot",
                    line_color="#009E73",
                    annotation_text=(
                        f"Peak {cf:.1f}Hz (+{pw:.2f} log₁₀, BW {bw:.1f}Hz)"
                    )
                    if (pw is not None and bw is not None)
                    else f"{cf:.1f}Hz",
                    annotation_position="top right",
                    annotation_font=dict(size=10, color="#009E73"),
                )

        fig.add_vrect(
            x0=float(f_band[0]),
            x1=float(f_band[1]),
            fillcolor="rgba(0, 158, 115, 0.08)",
            line=dict(color="rgba(0, 158, 115, 0.35)", width=1.0, dash="dot"),
        )

        fig.update_layout(
            xaxis=dict(title="Frequency (Hz)", title_standoff=8),
            yaxis=dict(title="Log₁₀ Power Spectral Density (a.u.)"),
            height=330,
            margin=dict(l=56, r=24, t=16, b=82),
            template="plotly_white",
            hoverlabel=dict(namelength=-1),
            legend=dict(
                orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5
            ),
        )
        return fig

    @staticmethod
    def _build_mcr_step2_weight_matrix_figure(h_data: dict) -> go.Figure:
        """Build Step 2 spatial projection or Busch spectral figure."""
        cmode = str(h_data.get("contrib_mode", "direct_linear_projection"))
        methods = h_data.get("methods") or {}
        bu_obj = methods.get("busch") or {}
        bu_spec = bu_obj.get("spectral_components")
        if (
            cmode in ("nonlinear_busch_spectral", "busch_spectral_product")
            or str(h_data.get("method")) == "busch"
        ) and isinstance(bu_spec, dict):
            f_band_arr = (
                bu_spec.get("freqs_band") or bu_spec.get("freqs_band_hz") or []
            )
            r_specs = bu_spec.get("ring_spectra") or {}
            v_ratios = (
                bu_spec.get("vertical_ratios")
                or bu_spec.get("directional_ratios")
                or {}
            )
            p_specs = (
                bu_spec.get("product_spectra")
                or bu_spec.get("contact_spectra")
                or {}
            )
            fig = make_subplots(
                rows=1,
                cols=3,
                column_widths=[0.32, 0.32, 0.36],
                subplot_titles=(
                    "<b>Step 2A · Ring Spectra P_02(f), P_13(f)</b>",
                    "<b>Step 2B · Vertical Directional Ratio V_d(f)</b>",
                    "<b>Step 2C · Busch Product S_{L,d}(f)</b>",
                ),
                horizontal_spacing=0.10,
            )
            palette = OKABE_ITO_PALETTE
            for idx_r, rk in enumerate(("02", "13")):
                vals_r = r_specs.get(rk) or []
                fig.add_trace(
                    go.Scatter(
                        x=f_band_arr,
                        y=vals_r,
                        mode="lines",
                        name=f"Ring {rk}",
                        line=dict(
                            color=palette[idx_r % len(palette)], width=2.2
                        ),
                    ),
                    row=1,
                    col=1,
                )
            for idx_d, dk in enumerate(("A", "B", "C")):
                vals_d = v_ratios.get(dk) or []
                fig.add_trace(
                    go.Scatter(
                        x=f_band_arr,
                        y=vals_d,
                        mode="lines",
                        name=f"Dir {dk} (1{dk}-2{dk})",
                        line=dict(
                            color=palette[(idx_d + 2) % len(palette)],
                            width=2.0,
                        ),
                    ),
                    row=1,
                    col=2,
                )
            for idx_c, ck in enumerate(("1A", "1B", "1C", "2A", "2B", "2C")):
                vals_c = p_specs.get(ck) or []
                fig.add_trace(
                    go.Scatter(
                        x=f_band_arr,
                        y=vals_c,
                        mode="lines",
                        name=f"Contact {ck}",
                        line=dict(
                            color=palette[idx_c % len(palette)],
                            width=2.0 if idx_c < 3 else 1.7,
                            dash="solid" if idx_c < 3 else "dash",
                        ),
                    ),
                    row=1,
                    col=3,
                )
            for c_i in (1, 2, 3):
                fig.update_xaxes(title_text="Frequency (Hz)", row=1, col=c_i)
            fig.update_yaxes(title_text="Ring Power", row=1, col=1)
            fig.update_yaxes(title_text="Directional Share", row=1, col=2)
            fig.update_yaxes(title_text="S_{L,d}(f)", row=1, col=3)
            fig.update_layout(
                height=380,
                margin=dict(l=56, r=28, t=58, b=62),
                template="plotly_white",
            )
            return fig

        w_contacts = h_data.get("weight_contacts", [])
        w_pairs = h_data.get("weight_pairs", [])
        w_mat = np.asarray(h_data.get("weight_matrix", []), dtype=float)
        c_mat = np.asarray(h_data.get("contrib_matrix", []), dtype=float)

        fig = make_subplots(
            rows=1,
            cols=2,
            column_widths=[0.5, 0.5],
            subplot_titles=(
                "<b>Step 2A · Effective Projection Weights W_cb</b>",
                "<b>Step 2B · Biomarker Contributions C_cb (∑_b = S_c)</b>",
            ),
            horizontal_spacing=0.16,
        )

        has_step2_grid = w_mat.size > 0 and len(w_contacts) == w_mat.shape[0]
        y_labels = [f"Contact {c}" for c in w_contacts]
        x_pairs = [str(p) for p in w_pairs]
        if has_step2_grid:
            hover_y_grid = [[lbl for _ in x_pairs] for lbl in y_labels]
            w_disp = np.round(w_mat, 4)
            fig.add_trace(
                go.Heatmap(
                    z=w_disp,
                    x=x_pairs,
                    y=y_labels,
                    customdata=hover_y_grid,
                    colorscale="Blues",
                    text=np.round(w_mat, 2),
                    texttemplate="%{text:.2f}",
                    colorbar=dict(
                        title=dict(text="W_cb", font=dict(size=9.5)),
                        x=0.425,
                        xanchor="left",
                        xpad=3,
                        thickness=10,
                        tickfont=dict(size=9.5),
                        len=0.88,
                    ),
                    hovertemplate=(
                        "<b>%{customdata} ← %{x}</b><br>Effective Weight W_cb: "
                        "%{z:.4f}<extra></extra>"
                    ),
                ),
                row=1,
                col=1,
            )
            c_disp = np.round(c_mat, 6)
            contrib_cmap = (
                "Cividis" if is_colorblind_safe_active() else "YlOrRd"
            )
            fig.add_trace(
                go.Heatmap(
                    z=c_disp,
                    x=x_pairs,
                    y=y_labels,
                    customdata=hover_y_grid,
                    colorscale=contrib_cmap,
                    text=c_mat,
                    texttemplate="%{text:.2g}",
                    colorbar=dict(
                        title=dict(text="C_cb", font=dict(size=9.5)),
                        x=1.01,
                        xanchor="left",
                        xpad=3,
                        thickness=10,
                        tickfont=dict(size=9.5),
                        len=0.88,
                    ),
                    hovertemplate=(
                        "<b>%{customdata} ← %{x}</b><br>Contribution C_cb: "
                        "%{z:.4g}<extra></extra>"
                    ),
                ),
                row=1,
                col=2,
            )

        x_tick_kw: dict[str, Any] = (
            dict(
                tickmode="array",
                tickvals=list(x_pairs),
                ticktext=list(x_pairs),
            )
            if has_step2_grid
            else {}
        )
        y_tick_kw: dict[str, Any] = (
            dict(
                tickmode="array",
                tickvals=list(y_labels),
                ticktext=list(y_labels),
            )
            if has_step2_grid
            else {}
        )
        fig.update_xaxes(
            title_text="Recorded Bipolar Pair (b)",
            tickangle=-30,
            row=1,
            col=1,
            **x_tick_kw,
        )
        fig.update_xaxes(
            title_text="Recorded Bipolar Pair (b)",
            tickangle=-30,
            row=1,
            col=2,
            **x_tick_kw,
        )
        fig.update_yaxes(autorange="reversed", row=1, col=1, **y_tick_kw)
        fig.update_yaxes(autorange="reversed", row=1, col=2, **y_tick_kw)
        fig.update_layout(
            height=380,
            margin=dict(l=64, r=64, t=58, b=62),
            template="plotly_white",
        )
        return fig

    @staticmethod
    def _normalize_muller_axis_labels(
        raw_labels: Any,
    ) -> tuple[str, str, str, str] | None:
        """Validate 4-element canonical Muller ring axis labels ('0'..'3')."""
        if not isinstance(raw_labels, (list, tuple)) or len(raw_labels) != 4:
            return None
        out: list[str] = []
        for item in raw_labels:
            if not isinstance(item, str):
                return None
            lbl = item.strip()
            if lbl not in ("0", "1", "2", "3") or lbl in out:
                return None
            out.append(lbl)
        return (out[0], out[1], out[2], out[3])

    @staticmethod
    def _build_mcr_muller_procedure_figure(h_data: dict) -> go.Figure:
        """Build 4-stage 4x4 heatmap figure for Muller et al. (2025) rings."""
        methods = h_data.get("methods") if isinstance(h_data, Mapping) else None
        mul_obj = (
            methods.get("muller_ring") if isinstance(methods, Mapping) else None
        )
        p_mats = (
            mul_obj.get("pattern_matrices")
            if isinstance(mul_obj, Mapping)
            else None
        )
        stages = (
            ("arr_4x4", "Arr", "Arr (Bipolar)", "Blues"),
            ("arr3_row_col_4x4", "Arr3", "Arr3 (Method 1)", "Teal"),
            ("arr4_diag_4x4", "Arr4", "Arr4 (Method 2)", "Purples"),
            ("arr_tot_4x4", "Arr_tot", "Arr_tot = max(Arr3, Arr4)", "YlOrRd"),
        )
        valid_mats: list[np.ndarray] = []
        row_labels: list[str] = []
        col_labels: list[str] = []
        if isinstance(p_mats, Mapping):
            row_seq = (
                ("0", "1", "2", "3")
                if "row_labels" not in p_mats
                else MonopolarReviewView._normalize_muller_axis_labels(
                    p_mats["row_labels"]
                )
            )
            col_seq = (
                ("3", "2", "1", "0")
                if "col_labels" not in p_mats
                else MonopolarReviewView._normalize_muller_axis_labels(
                    p_mats["col_labels"]
                )
            )
            if row_seq is not None and col_seq is not None:
                row_labels = [f"Ring {r}" for r in row_seq]
                col_labels = [f"Ring {c}" for c in col_seq]
                for mat_key, leg_key, _, _ in stages:
                    raw_mat = (
                        p_mats[mat_key]
                        if mat_key in p_mats
                        else p_mats.get(leg_key)
                    )
                    if isinstance(raw_mat, np.ndarray):
                        is_num_grid = raw_mat.shape == (
                            4,
                            4,
                        ) and raw_mat.dtype.kind in ("i", "u", "f")
                    else:
                        is_num_grid = (
                            isinstance(raw_mat, (list, tuple))
                            and len(raw_mat) == 4
                            and all(
                                (
                                    isinstance(r_v, np.ndarray)
                                    and r_v.shape == (4,)
                                    and r_v.dtype.kind in ("i", "u", "f")
                                )
                                or (
                                    isinstance(r_v, (list, tuple))
                                    and len(r_v) == 4
                                    and all(
                                        isinstance(
                                            c_v,
                                            (
                                                int,
                                                float,
                                                np.integer,
                                                np.floating,
                                            ),
                                        )
                                        and not isinstance(
                                            c_v, (bool, np.bool_)
                                        )
                                        for c_v in r_v
                                    )
                                )
                                for r_v in raw_mat
                            )
                        )
                    mat_np = np.full((1, 1), np.nan, dtype=float)
                    if is_num_grid:
                        try:
                            mat_np = np.asarray(raw_mat, dtype=float)
                        except OverflowError:
                            pass
                    if mat_np.shape != (4, 4) or not np.all(
                        np.isfinite(mat_np)
                    ):
                        valid_mats = []
                        break
                    valid_mats.append(mat_np)
        if len(valid_mats) != 4:
            empty_fig = go.Figure()
            empty_fig.update_layout(
                height=180,
                margin=dict(l=24, r=24, t=24, b=24),
                template="plotly_white",
                xaxis=dict(visible=False),
                yaxis=dict(visible=False),
                annotations=[
                    dict(
                        text="Muller pattern matrices unavailable",
                        x=0.5,
                        y=0.5,
                        xref="paper",
                        yref="paper",
                        showarrow=False,
                        font=dict(size=13, color="#64748B"),
                    )
                ],
            )
            return localize_plotly_figure(empty_fig)
        fig = make_subplots(
            rows=1,
            cols=4,
            column_widths=[0.25, 0.25, 0.25, 0.25],
            subplot_titles=(
                "<b>Step 2A · Bipolar Matrix Arr</b>",
                "<b>Step 2B · Method 1 Mean Arr3</b>",
                "<b>Step 2C · Method 2 Surr. Arr4</b>",
                "<b>Step 2D · Combined Arr_tot</b>",
            ),
            horizontal_spacing=0.06,
        )
        muller_hover_grid = [
            [[r_lbl, c_lbl] for c_lbl in col_labels] for r_lbl in row_labels
        ]
        for col_idx, ((_, _, title_lbl, cmap), mat_np) in enumerate(
            zip(stages, valid_mats), start=1
        ):
            fig.add_trace(
                go.Heatmap(
                    z=mat_np,
                    x=col_labels,
                    y=row_labels,
                    customdata=muller_hover_grid,
                    colorscale=cmap,
                    text=np.round(mat_np, 2),
                    texttemplate="%{text:.2f}",
                    showscale=False,
                    hovertemplate=(
                        f"<b>{title_lbl}</b><br>"
                        "%{customdata[0]} × %{customdata[1]}: "
                        "%{z:.4f}<extra></extra>"
                    ),
                ),
                row=1,
                col=col_idx,
            )
            fig.update_xaxes(
                tickangle=-25,
                tickmode="array",
                tickvals=col_labels,
                ticktext=list(col_labels),
                row=1,
                col=col_idx,
            )
            fig.update_yaxes(
                autorange="reversed",
                tickmode="array",
                tickvals=row_labels,
                ticktext=list(row_labels),
                row=1,
                col=col_idx,
            )
        fig.update_layout(
            height=330,
            margin=dict(l=48, r=24, t=54, b=48),
            template="plotly_white",
        )
        return localize_plotly_figure(fig)

    @classmethod
    def _load_lead_svg_template(cls, is_directional: bool = True) -> str:
        """Load standalone local 3D Cylindrical Lead `.svg` template."""
        fname = (
            "lead_1_3_3_1_directional.svg"
            if is_directional
            else "lead_4_ring_omni.svg"
        )
        try:
            return load_asset_text(f"leads/{fname}")
        except (OSError, KeyError, ValueError):
            return ""

    @classmethod
    def _build_mcr_interactive_html_component(
        cls,
        h_data: dict,
        key_prefix: str = "mcr",
        colorblind_safe: bool | None = None,
    ) -> str:
        """Build pure-frontend interactive HTML + SVG + CSS + JS workbench."""
        hemi = str(h_data.get("hemisphere", "Left"))
        d_mm_raw = h_data.get("d_mm")
        d_mm = float(d_mm_raw) if d_mm_raw is not None else 2.0
        lead_model = str(h_data.get("lead_model", "SenSight B33005 (1-3-3-1)"))
        lead_type = str(h_data.get("lead_type") or "")
        target_nuc = str(h_data.get("target_nucleus", "STN"))
        ins_port_lbl = str(h_data.get("ins_port_label", "Tablet Port 0–3"))
        c_rows = h_data.get("contact_rows", [])
        row_by_c = {r["contact"]: r for r in c_rows}
        contact_scope = str(h_data.get("contact_scope") or "")
        has_seg_rows = (
            contact_scope == "directional_6_seg"
            or any(len(c) == 2 for c in row_by_c)
        ) and contact_scope != "ring_4"
        dom_id = "mcr_wk_" + re.sub(
            r"[^a-zA-Z0-9_]", "_", f"{key_prefix}_{hemi}"
        )

        def _dual_lbl(c: str) -> str:
            return c

        def _hemi_lbl(c: str) -> str:
            return c

        cb_safe = (
            is_colorblind_safe_active()
            if colorblind_safe is None
            else bool(colorblind_safe)
        )

        def _contact_tonal_style(rank: int, is_act: bool) -> tuple:
            act_stroke = "#0072B2" if cb_safe else "#059669"
            if rank == 1:
                fill_hex = "#D55E00" if cb_safe else "#E11D48"
                txt_col = "#FFFFFF"
                stroke_col = "#9A3412" if cb_safe else "#881337"
                stroke_w = "2.5"
                bar_hex = "#D55E00" if cb_safe else "#E11D48"
            elif rank == 2:
                fill_hex = "#FDE68A"
                txt_col = "#713F12" if cb_safe else "#78350F"
                stroke_col = (
                    act_stroke
                    if is_act
                    else ("#CA8A04" if cb_safe else "#D97706")
                )
                stroke_w = "2.1" if is_act else "1.8"
                bar_hex = "#E69F00" if cb_safe else "#D97706"
            else:
                fill_hex = "#E2E8F0"
                txt_col = "#1E293B"
                stroke_col = act_stroke if is_act else "#64748B"
                stroke_w = "2.1" if is_act else "1.3"
                bar_hex = "#475569"
            return fill_hex, txt_col, stroke_col, stroke_w, bar_hex

        methods = h_data.get("methods") or {}
        agreement = h_data.get("agreement") or {}
        cog_all = h_data.get("cog_by_algo") or {}
        rank_map_legacy = h_data.get("rank_map_by_algo") or {}
        rel_pct_legacy = h_data.get("rel_pct_by_algo") or {}

        # Normalize methods dict if caller passed a minimal synthetic fixture
        if not methods:
            if has_seg_rows:
                synth_methods: dict[str, dict[str, Any]] = {}
                for mk_s, leg_k in (
                    ("behnke", "euclidean"),
                    ("strelow", "strelow"),
                    ("busch", "busch"),
                ):
                    rk_m = rank_map_legacy.get(leg_k) or {
                        r["contact"]: int(r.get("rank") or (idx + 1))
                        for idx, r in enumerate(c_rows)
                    }
                    pct_m = rel_pct_legacy.get(leg_k) or {
                        r["contact"]: float(r.get("rel_pct") or 0.0)
                        for r in c_rows
                    }
                    t_cids = [c for c, rk_v in rk_m.items() if rk_v == 1]
                    synth_methods[mk_s] = {
                        "method_id": mk_s,
                        "status": "available" if rk_m else "missing_inputs",
                        "reason_codes": []
                        if rk_m
                        else ["missing_required_pairs"],
                        "missing_pairs": [],
                        "raw_scores": dict(pct_m),
                        "relative_scores": dict(pct_m),
                        "ranks": dict(rk_m),
                        "top_contacts": t_cids,
                        "unique_top_contact": (
                            t_cids[0] if len(t_cids) == 1 else None
                        ),
                        "sorted_contacts": sorted(
                            rk_m.keys(), key=lambda x, rm=rk_m: rm[x]
                        ),
                    }
                methods = synth_methods
                t1_b = synth_methods["behnke"]["unique_top_contact"]
                agreement = agreement or {
                    "status": (
                        "unanimous_consensus" if t1_b else "split_no_consensus"
                    ),
                    "agreed_contact": t1_b,
                    "presentation_label": str(
                        h_data.get("ensemble_vote_type", "3/3 methods agree")
                    ),
                    "unique_votes": {
                        k: synth_methods[k]["unique_top_contact"]
                        for k in ("behnke", "strelow", "busch")
                    },
                    "per_contact_nominations": {
                        c_r["contact"]: [
                            k
                            for k in ("behnke", "strelow", "busch")
                            if c_r["contact"]
                            in synth_methods[k]["top_contacts"]
                        ]
                        for c_r in c_rows
                    },
                }
            else:
                rk_r = {
                    r["contact"]: int(r.get("rank") or (idx + 1))
                    for idx, r in enumerate(c_rows)
                    if r.get("rank") is not None
                }
                pct_r = {
                    r["contact"]: float(r.get("rel_pct") or 0.0)
                    for r in c_rows
                    if r.get("rel_pct") is not None
                }
                t_cids = [c for c, rk_v in rk_r.items() if rk_v == 1]
                ring_fb_obj = {
                    "method_id": "strelow_ring",
                    "status": "available" if rk_r else "missing_inputs",
                    "reason_codes": [] if rk_r else ["missing_ring_recordings"],
                    "missing_pairs": [],
                    "raw_scores": dict(pct_r),
                    "relative_scores": dict(pct_r),
                    "ranks": dict(rk_r),
                    "top_contacts": t_cids,
                    "unique_top_contact": (
                        t_cids[0] if len(t_cids) == 1 else None
                    ),
                    "sorted_contacts": list(rk_r.keys()),
                }
                methods = {
                    "strelow_ring": ring_fb_obj,
                    "muller_ring": {
                        **ring_fb_obj,
                        "method_id": "muller_ring",
                    },
                }

        method_short_badge = {
            "behnke": "B",
            "strelow": "S",
            "busch": "Bu",
            "strelow_ring": "S",
            "muller_ring": "M",
            "behnke_ring_normalized": "BN",
        }
        method_full_label = {
            "comparison": tr_text("Method Comparison & Agreement"),
            "behnke": tr_text("Behnke Inverse-Square (2025)"),
            "strelow": tr_text("Strelow-Derived Endpoint (2022)"),
            "busch": tr_text("Busch Vertical×Ring (2023)"),
            "strelow_ring": tr_text("Strelow-derived ring-level estimate"),
            "muller_ring": tr_text("Muller Pattern-Based Ring Estimate (2025)"),
            "behnke_ring_normalized": tr_text(
                "Behnke-derived normalized ring estimate — Experimental"
            ),
        }

        ord_sfx = {1: "st", 2: "nd", 3: "rd"}

        def _ord_txt(n: int) -> str:
            n_i = int(n)
            return f"{n_i}{ord_sfx.get(n_i, 'th')}"

        def _ord_html(n: int) -> str:
            n_i = int(n)
            return f"{n_i}<sup>{ord_sfx.get(n_i, 'th')}</sup>"

        def _fmt_ord_str(txt: str) -> str:
            return re.sub(
                r"#(\d+)\b",
                lambda m: _ord_txt(int(m.group(1))),
                str(txt),
            )

        def _fmt_ord_html_str(txt: str) -> str:
            return re.sub(
                r"\b(\d+)(st|nd|rd|th)\b",
                r"\1<sup>\2</sup>",
                html.escape(_fmt_ord_str(txt)),
            )

        def _safe_float(val, default: float = 0.0) -> float:
            if val is None or isinstance(val, bool):
                return default
            f_v = float(val)
            return f_v if np.isfinite(f_v) else default

        mode_views_map = h_data.get("mode_views") or {}

        def _resolve_algo_scope(algo_k: str) -> tuple[dict, list[dict]]:
            is_ring_ak = (
                (not has_seg_rows)
                if algo_k == "comparison"
                else algo_k
                in ("strelow_ring", "muller_ring", "behnke_ring_normalized")
            )
            if is_ring_ak == (not has_seg_rows) and c_rows:
                return h_data, list(c_rows)
            mv_key = "rings" if is_ring_ak else "directional"
            mv_obj = mode_views_map.get(mv_key)
            if isinstance(mv_obj, dict) and mv_obj.get("contact_rows"):
                return mv_obj, list(mv_obj["contact_rows"])
            target_cids = (
                ("0", "1", "2", "3")
                if is_ring_ak
                else ("1A", "1B", "1C", "2A", "2B", "2C")
            )
            synth_rows = []
            for tc_id in target_cids:
                base_r = (
                    row_by_c.get(tc_id)
                    or row_by_c.get(tc_id[:1])
                    or row_by_c.get(f"{tc_id}A")
                    or {}
                )
                synth_rows.append({**base_r, "contact": tc_id})
            return h_data, synth_rows

        ext_en_flag = bool(h_data.get("experimental_extensions_enabled"))

        def _build_algo_contacts_dict(
            algo_k: str, src_view: dict, ak_rows: list[dict]
        ) -> dict:
            out_c = {}
            is_comp = algo_k == "comparison"
            is_ring_comp = not any(len(r["contact"]) == 2 for r in ak_rows)
            comp_pool: tuple[str, ...] = (
                (
                    ("strelow_ring", "muller_ring", "behnke_ring_normalized")
                    if ext_en_flag
                    else ("strelow_ring", "muller_ring")
                )
                if is_ring_comp
                else ("behnke", "strelow", "busch")
            )
            src_ag = (src_view.get("agreement") or {}) or agreement
            m_obj = methods.get(algo_k) or {}
            m_avail = (
                bool(
                    src_ag.get("available_method_ids")
                    or not h_data.get("methods")
                )
                if is_comp
                else (m_obj.get("status") == "available")
            )
            rk_map = (m_obj.get("ranks") or {}) if not is_comp else {}
            pct_map = (
                (m_obj.get("relative_scores") or {}) if not is_comp else {}
            )
            raw_map = (m_obj.get("raw_scores") or {}) if not is_comp else {}
            top_cids = (
                set(m_obj.get("top_contacts") or ()) if not is_comp else set()
            )
            is_tied_method = len(top_cids) > 1
            agreed_cid = src_ag.get("agreed_contact")
            top2_cid_h = str(src_view.get("top2_contact") or "")
            top2_src_h = str(src_view.get("top2_source") or "")
            is_agreed_r2 = bool(
                agreed_cid
                and top2_cid_h
                and top2_src_h.startswith("agreed_rank2:")
            )
            nom_order_map: dict[str, int] = {}
            for m_idx, mk_c in enumerate(comp_pool):
                m_c_obj = methods.get(mk_c) or {}
                if m_c_obj.get("status") == "available":
                    for tc in m_c_obj.get("top_contacts") or ():
                        nom_order_map.setdefault(str(tc), m_idx)
            comp_order = sorted(
                range(len(ak_rows)),
                key=lambda i_c: (
                    0
                    if (agreed_cid and ak_rows[i_c]["contact"] == agreed_cid)
                    else (
                        1
                        if (
                            top2_cid_h and ak_rows[i_c]["contact"] == top2_cid_h
                        )
                        else (
                            2 if ak_rows[i_c]["contact"] in nom_order_map else 3
                        )
                    ),
                    nom_order_map.get(ak_rows[i_c]["contact"], 99),
                    i_c,
                ),
            )
            comp_order_map = {
                ak_rows[i_c]["contact"]: order_idx + 1
                for order_idx, i_c in enumerate(comp_order)
            }

            for idx_r, r in enumerate(ak_rows):
                cid = r["contact"]
                is_act = bool(r.get("is_active_clinical", False))
                fooof_v = _safe_float(r.get("fooof_rel_pct"), 0.0)
                raw_v = _safe_float(r.get("raw_rel_pct"), 0.0)
                raw_rk_v = (
                    int(r["raw_rank"]) if r.get("raw_rank") is not None else 0
                )
                burst_v = _safe_float(r.get("burst_long_pct"), 0.0)
                stab_raw = r.get("top2_stability_pct")
                stab_v = (
                    _safe_float(stab_raw, -1.0)
                    if stab_raw is not None
                    else -1.0
                )
                lzc_v = _safe_float(r.get("lzc"), 0.0)
                exp_v = _safe_float(r.get("aperiodic_exponent"), 0.0)

                if is_comp:
                    c_noms = [
                        mk_check
                        for mk_check in comp_pool
                        if (methods.get(mk_check) or {}).get("status")
                        == "available"
                        and cid
                        in (
                            (methods.get(mk_check) or {}).get("top_contacts")
                            or ()
                        )
                    ]
                    m_badges = [
                        method_short_badge.get(mk_n, mk_n) for mk_n in c_noms
                    ]
                    marker_str = "·".join(m_badges)
                    has_any_avail = any(
                        (methods.get(mk_i) or {}).get("status") == "available"
                        and (methods[mk_i].get("relative_scores") or {}).get(
                            cid
                        )
                        is not None
                        for mk_i in comp_pool
                    )
                    pct_v: float | None = None
                    raw_sc_v = None
                    disp_ord = comp_order_map.get(cid, idx_r + 1)
                    if agreed_cid and cid == agreed_cid:
                        rk: int | None = 1
                        tonal_rk = 1
                        badge_lbl = _hemi_lbl(cid)
                        ag_pres_lbl = _fmt_ord_str(
                            tr_text(
                                str(
                                    src_ag.get(
                                        "presentation_label", "Agreed #1"
                                    )
                                )
                            )
                        )
                        rank_badge = f"1st · {ag_pres_lbl}"
                        score_lbl = "1st"
                        pill_lbl = _hemi_lbl(cid)
                        clust_v = "Agreed #1"
                    elif is_agreed_r2 and cid == top2_cid_h:
                        rk = 2
                        tonal_rk = 2
                        badge_lbl = _hemi_lbl(cid)
                        ag_r2_lbl = _fmt_ord_str(tr_text("Agreed #2"))
                        rank_badge = f"2nd · {ag_r2_lbl}"
                        score_lbl = "2nd"
                        pill_lbl = _hemi_lbl(cid)
                        clust_v = "Agreed #2"
                    elif m_badges:
                        rk = None
                        tonal_rk = 2
                        badge_lbl = _hemi_lbl(cid)
                        nom_key = (
                            "Dissenting #1" if agreed_cid else "Nominated #1"
                        )
                        nom_lbl = _fmt_ord_str(tr_text(nom_key))
                        score_lbl = f"{marker_str}: 1st"
                        pill_lbl = _hemi_lbl(cid)
                        rank_badge = f"{nom_lbl} ({marker_str})"
                        clust_v = nom_key
                    elif has_any_avail:
                        rk = None
                        tonal_rk = 3
                        badge_lbl = _hemi_lbl(cid)
                        score_lbl = "—"
                        pill_lbl = _hemi_lbl(cid)
                        rank_badge = _fmt_ord_str(
                            tr_text(
                                "See Per-Method Ranks"
                                if agreed_cid
                                else "Not nominated #1"
                            )
                        )
                        clust_v = "See Per-Method Ranks"
                    else:
                        rk = None
                        tonal_rk = 99
                        badge_lbl = _hemi_lbl(cid)
                        score_lbl = tr_text("Unavailable")
                        pill_lbl = _hemi_lbl(cid)
                        rank_badge = tr_text("Estimate unavailable")
                        clust_v = "Estimate unavailable"
                    rk_shift = 0
                elif not m_avail or (
                    cid not in rk_map and cid[:1] not in rk_map
                ):
                    rk = 99
                    disp_ord = 99
                    pct_v = 0.0
                    raw_sc_v = None
                    tonal_rk = 99
                    badge_lbl = _hemi_lbl(cid)
                    score_lbl = "—"
                    pill_lbl = _hemi_lbl(cid)
                    rank_badge = cls._format_mcr_method_reason(m_obj)
                    clust_v = rank_badge
                    rk_shift = 0
                else:
                    lookup_cid = cid if cid in rk_map else cid[:1]
                    rk = int(rk_map[lookup_cid])
                    disp_ord = rk
                    pct_v = float(pct_map.get(lookup_cid, 0.0))
                    raw_sc_v = (
                        float(raw_map[lookup_cid])
                        if lookup_cid in raw_map
                        and raw_map[lookup_cid] is not None
                        else None
                    )
                    badge_lbl = _hemi_lbl(cid)
                    if pct_v >= 70.0:
                        clust_v = "Upper Band (≥70)"
                    elif pct_v >= 40.0:
                        clust_v = "Intermediate (40–70)"
                    else:
                        clust_v = "Lower Band (<40)"
                    rk_shift = (
                        int(raw_rk_v - rk) if (raw_rk_v > 0 and rk < 99) else 0
                    )
                    if (
                        cid in top_cids or lookup_cid in top_cids
                    ) and is_tied_method:
                        tonal_rk = 2
                        score_lbl = f"1st ({tr_text('Tied')})"
                        pill_lbl = _hemi_lbl(cid)
                        rank_badge = tr_text("Tied highest scores")
                    else:
                        tonal_rk = rk if rk in (1, 2) else 3
                        score_lbl = _ord_txt(rk)
                        pill_lbl = _hemi_lbl(cid)
                        rank_badge = _ord_txt(rk)

                fill_hex, txt_col, stroke_col, stroke_w, bar_hex = (
                    _contact_tonal_style(tonal_rk, is_act)
                )
                out_c[cid] = {
                    "id": cid,
                    "hemi_label": _hemi_lbl(cid),
                    "dual_label": _dual_lbl(cid),
                    "badge_label": badge_lbl,
                    "score_label": score_lbl,
                    "pill_label": pill_lbl,
                    "rank_badge_txt": rank_badge,
                    "rank": rk,
                    "display_order": disp_ord,
                    "raw_score": (
                        round(raw_sc_v, 6) if raw_sc_v is not None else None
                    ),
                    "rel_pct": (round(pct_v, 1) if pct_v is not None else None),
                    "cluster": _fmt_ord_str(tr_text(clust_v)),
                    "per_method_ranks_str": _fmt_ord_str(
                        str(r.get("per_method_ranks_str") or "—")
                        .replace("Unavailable", tr_text("Unavailable"))
                        .replace("(Tied", f"({tr_text('Tied')}")
                    ),
                    "fooof_rel_pct": round(fooof_v, 1),
                    "raw_rel_pct": round(raw_v, 1),
                    "raw_rank": raw_rk_v,
                    "rank_shift": rk_shift,
                    "burst_long_pct": round(burst_v, 1),
                    "stability_pct": round(stab_v, 1)
                    if stab_v >= 0.0
                    else None,
                    "lzc": round(lzc_v, 3),
                    "exponent": round(exp_v, 2),
                    "clinical_str": tr_text(str(r.get("clinical_str") or "—")),
                    "return_str": tr_text(str(r.get("return_str") or "—")),
                    "monopolar_ohm_str": tr_text(
                        str(r.get("monopolar_ohm_str") or "—")
                    ),
                    "is_active": is_act,
                    "fill_hex": bar_hex,
                    "surface_hex": fill_hex,
                    "txt_col": txt_col,
                    "stroke_col": stroke_col,
                    "stroke_w": stroke_w,
                }
            return out_c

        levels_by_kind = {
            "dir": {
                str(lvl_idx): {
                    "label": tr_text(f"Level {_hemi_lbl(str(lvl_idx))}"),
                    "mm": f"{lvl_idx * d_mm:.1f} mm",
                }
                for lvl_idx in (0, 1, 2, 3)
            },
            "ring": {
                str(lvl_idx): {
                    "label": tr_text(f"Ring {_hemi_lbl(str(lvl_idx))}"),
                    "mm": f"{lvl_idx * d_mm:.1f} mm",
                }
                for lvl_idx in (0, 1, 2, 3)
            },
        }
        levels_cfg = levels_by_kind["dir" if has_seg_rows else "ring"]

        stim_levels_cfg = {}
        for lvl_idx in (0, 1, 2, 3):
            lvl_s = str(lvl_idx)
            lvl_cids = (
                (f"{lvl_s}A", f"{lvl_s}B", f"{lvl_s}C")
                if (has_seg_rows and lvl_idx in (1, 2))
                else (lvl_s,)
            )
            act_lbls = [
                _hemi_lbl(c)
                for c in lvl_cids
                if c in row_by_c
                and row_by_c[c].get("is_active_clinical", False)
            ]
            anode_lbls = [
                _hemi_lbl(c)
                for c in lvl_cids
                if c in row_by_c and row_by_c[c].get("is_anode_clinical", False)
            ]
            if act_lbls:
                lvl_hemi = _hemi_lbl(lvl_s)
                grp_lbl = (
                    f"{lvl_hemi}A–C"
                    if len(act_lbls) == 3
                    else "·".join(act_lbls)
                )
                stim_txt = tr_text(f"{grp_lbl} · Stim −")
                box_w = round(max(76.0, len(stim_txt) * 5.8 + 10.0), 1)
                stim_levels_cfg[lvl_s] = {"text": stim_txt, "box_w": box_w}
            elif anode_lbls:
                lvl_hemi = _hemi_lbl(lvl_s)
                grp_lbl = (
                    f"{lvl_hemi}A–C"
                    if len(anode_lbls) == 3
                    else "·".join(anode_lbls)
                )
                stim_txt = tr_text(f"{grp_lbl} · Anode +")
                box_w = round(max(80.0, len(stim_txt) * 5.8 + 10.0), 1)
                stim_levels_cfg[lvl_s] = {"text": stim_txt, "box_w": box_w}
            else:
                stim_levels_cfg[lvl_s] = None

        all_tpl_cids = (
            "3",
            "2",
            "1",
            "0",
            "2B",
            "2A",
            "2C",
            "1B",
            "1A",
            "1C",
        )
        omni_tip = tr_text(
            "Omnidirectional ring — excluded from 6-segment ranking, used "
            "for 0–2 / 1–3 home sensing, or switch Contact Scope to "
            "4 Rings (0–3) to rank."
        )
        passive_labels = {
            c: {
                "hemi_label": _hemi_lbl(c),
                "sub_label": (tr_text("Omni Ring") if len(c) == 1 else ""),
                "tooltip": (omni_tip if len(c) == 1 else ""),
                "metal_grad": f"url(#{dom_id}_metalGrad)",
            }
            for c in all_tpl_cids
        }

        active_stim_ys = [
            366.0 - int(k_s) * 78.0
            for k_s, v_s in stim_levels_cfg.items()
            if v_s is not None
        ]

        def _build_algo_scene_cog(
            algo_k: str, src_view: dict, is_ring_v: bool
        ) -> tuple:
            src_cogs = src_view.get("cog_by_algo") or {}
            cg = src_cogs.get(algo_k) or cog_all.get(algo_k) or {}
            z_lvl_raw = cg.get("z_cog_level", src_view.get("z_cog_level"))
            z_mm_raw = cg.get("z_cog_mm", src_view.get("z_cog_mm"))
            if z_lvl_raw is None or z_mm_raw is None:
                return (
                    {
                        "valid": False,
                        "x": 230.0,
                        "y": 249.0,
                        "dy_box": 0.0,
                        "text": tr_text("Not assessable"),
                    },
                    {"valid": False, "deg": 0.0},
                )
            z_lvl = float(np.clip(float(z_lvl_raw), -0.2, 3.2))
            z_mm = float(z_mm_raw)
            y_c = round(366.0 - z_lvl * 78.0, 1)
            th_raw = cg.get("theta_cog_deg", src_view.get("theta_cog_deg"))
            th_c = float(th_raw) if th_raw is not None else float("nan")
            th_val = bool(np.isfinite(th_c) and not is_ring_v)
            x_c = 230.0
            dy_box = 0.0
            for y_stim in active_stim_ys:
                if abs(y_c - y_stim) < 22.0:
                    target_y = (
                        (y_stim - 23.5)
                        if (y_c <= y_stim and y_stim > 150.0)
                        else (y_stim + 23.5)
                    )
                    dy_box = round(target_y - y_c, 1)
                    break
            return (
                {
                    "valid": True,
                    "x": x_c,
                    "y": y_c,
                    "dy_box": dy_box,
                    "text": f"z_CoG {z_mm:.2f} mm",
                },
                {
                    "valid": th_val,
                    "deg": round(float(th_c), 1) if th_val else 0.0,
                },
            )

        if h_data.get("visible_modes"):
            mode_keys = tuple(h_data["visible_modes"])
        elif has_seg_rows:
            mode_keys = ("comparison", "behnke", "strelow", "busch")
        else:
            mode_keys = ("comparison", "strelow_ring", "muller_ring") + (
                ("behnke_ring_normalized",) if ext_en_flag else ()
            )

        all_algo_keys = tuple(dict.fromkeys(mode_keys))
        algo_views_dict = {}
        for ak in all_algo_keys:
            src_v_ak, ak_rows_v = _resolve_algo_scope(ak)
            cdict = _build_algo_contacts_dict(ak, src_v_ak, ak_rows_v)
            ak_is_ring = not any(len(c) == 2 for c in cdict)
            zc, th = _build_algo_scene_cog(ak, src_v_ak, ak_is_ring)
            ord_cids = sorted(
                cdict.keys(),
                key=lambda k, cd=cdict: (cd[k].get("display_order", 99), k),
            )
            m_obj_ak = methods.get(ak) or {}
            src_ag_ak = (src_v_ak.get("agreement") or {}) or agreement
            ak_fb_cid = ak_rows_v[0]["contact"]
            if ak == "comparison":
                ak_comp_pool = (
                    (
                        (
                            "strelow_ring",
                            "muller_ring",
                            "behnke_ring_normalized",
                        )
                        if ext_en_flag
                        else ("strelow_ring", "muller_ring")
                    )
                    if ak_is_ring
                    else ("behnke", "strelow", "busch")
                )
                is_av_ak = bool(
                    src_ag_ak.get("available_method_ids")
                    or [
                        m_i
                        for m_i in ak_comp_pool
                        if (methods.get(m_i) or {}).get("status") == "available"
                    ]
                )
                u_top_ak = src_ag_ak.get("agreed_contact")
                t1_ak = u_top_ak or ord_cids[0]
                reason_ak = "" if is_av_ak else tr_text("Estimate unavailable")
            else:
                is_av_ak = m_obj_ak.get("status") == "available"
                u_top_ak = m_obj_ak.get("unique_top_contact")
                t1_ak = (
                    u_top_ak
                    or (
                        (m_obj_ak.get("top_contacts") or [None])[0]
                        if is_av_ak
                        else None
                    )
                    or ord_cids[0]
                )
                reason_ak = (
                    "" if is_av_ak else cls._format_mcr_method_reason(m_obj_ak)
                )
            sel_insp_cid = t1_ak if t1_ak in cdict else ak_fb_cid
            algo_views_dict[ak] = {
                "label": method_full_label.get(ak, ak),
                "available": bool(is_av_ak),
                "is_ring_view": ak_is_ring,
                "reason": reason_ak,
                "unique_top_contact": u_top_ak,
                "selected_inspection_contact": sel_insp_cid,
                "top1": sel_insp_cid,
                "ordered_cids": ord_cids,
                "contacts": cdict,
                "zcog": zc,
                "theta": th,
            }

        raw_init = str(
            h_data.get("default_ui_mode")
            or h_data.get("initial_inspection_mode")
            or h_data.get("method")
            or "comparison"
        )
        if raw_init in ("euclidean",):
            raw_init = "behnke"
        elif raw_init in ("ensemble", "exploratory_aggregate", "unavailable"):
            raw_init = "comparison"
        init_algo = (
            raw_init
            if (
                raw_init in algo_views_dict
                and algo_views_dict[raw_init].get("available", True)
            )
            else mode_keys[0]
        )

        init_view = algo_views_dict[init_algo]
        js_contacts = init_view["contacts"]
        default_cid = init_view["selected_inspection_contact"]
        zcog_init = init_view["zcog"]
        theta_init = init_view["theta"]
        scene_cfg = {
            "colorblind_safe": cb_safe,
            "levels": levels_cfg,
            "levels_by_kind": levels_by_kind,
            "stim_levels": stim_levels_cfg,
            "passive_labels": passive_labels,
            "wheel_titles": {
                "2": tr_text(f"Level {_hemi_lbl('2')} Axial Cross-Section"),
                "1": tr_text(f"Level {_hemi_lbl('1')} Axial Cross-Section"),
            },
            "zcog": zcog_init,
            "theta": theta_init,
            "i18n": {
                "contact_prefix": f"{tr_text('Contact')} ",
                "raw_prefix": f"{tr_text('Raw')} ",
                "no_rank_shift": tr_text("No 1/f rank shift (0)"),
                "passive": tr_text("Passive"),
                "stab_abbr": tr_text("Stab"),
                "not_assessable": tr_text("Not assessable"),
                "no_consensus": tr_text("No contact consensus"),
                "see_method_ranks": tr_text("See Per-Method Ranks"),
                "rel_score_unit": tr_text(
                    "Relative score (method maximum = 100)"
                ),
            },
        }

        def _prep_svg_tpl(is_dir_tpl: bool) -> str:
            raw_tpl = cls._load_lead_svg_template(is_directional=is_dir_tpl)
            return tr_html_fragment(
                raw_tpl.replace("tpl_shaftGrad", f"{dom_id}_shaftGrad")
                .replace("tpl_metalGrad", f"{dom_id}_metalGrad")
                .replace("tpl_cylSheen", f"{dom_id}_cylSheen")
                .replace("tpl_vecArrow", f"{dom_id}_vecArrow")
            )

        svg_templates_map = {
            "ring": _prep_svg_tpl(False),
            "dir": _prep_svg_tpl(True),
        }
        svg_markup = svg_templates_map[
            "ring" if init_view["is_ring_view"] else "dir"
        ]

        svg_json_str = json.dumps(svg_markup).replace("<", "\\u003c")
        svg_templates_json_str = json.dumps(svg_templates_map).replace(
            "<", "\\u003c"
        )
        contacts_json_str = json.dumps(js_contacts).replace("<", "\\u003c")
        scene_json_str = json.dumps(scene_cfg).replace("<", "\\u003c")
        algo_views_json_str = json.dumps(algo_views_dict).replace(
            "<", "\\u003c"
        )

        d0 = js_contacts.get(
            default_cid,
            next(
                iter(js_contacts.values()),
                {
                    "hemi_label": default_cid,
                    "dual_label": default_cid,
                    "rank": 1,
                    "rel_pct": 0.0,
                    "cluster": tr_text("Estimate unavailable"),
                    "per_method_ranks_str": "—",
                    "fooof_rel_pct": 0.0,
                    "raw_rel_pct": 0.0,
                    "raw_rank": 0,
                    "rank_shift": 0,
                    "burst_long_pct": 0.0,
                    "stability_pct": None,
                    "lzc": 0.0,
                    "exponent": 0.0,
                    "clinical_str": tr_text("Passive"),
                    "return_str": "—",
                    "monopolar_ohm_str": "—",
                    "fill_hex": "#475569",
                },
            ),
        )
        d0_shift_str = (
            (
                f"{tr_text('Raw')} {_ord_txt(int(d0['raw_rank']))} ("
                f"{'+' if d0['rank_shift'] > 0 else ''}"
                f"{d0['rank_shift']}"
                ")"
            )
            if d0.get("rank_shift", 0) != 0 and d0.get("raw_rank", 0) > 0
            else tr_text("No 1/f rank shift (0)")
        )
        pill_buttons_html = "".join(
            (
                '<button type="button" class="mcr-contact-node mcr-pill'
                f"{' mcr-active' if cid == default_cid else ''}"
                '" data-contact="'
                f"{cid}"
                '">'
                f"{_fmt_ord_html_str(str(js_contacts[cid]['pill_label']))}"
                "</button>"
            )
            for cid in init_view["ordered_cids"]
        )

        # Build Method Switcher Bar (never emits data-algo="ensemble"!)
        btn_items: list[str] = []
        for ak in mode_keys:
            av_info = algo_views_dict[ak]
            is_act_btn = " mcr-algo-active" if ak == init_algo else ""
            if ak == "comparison":
                ag_lbl = tr_text(
                    str(
                        agreement.get(
                            "presentation_label", "No contact consensus"
                        )
                    )
                )
                ag_cid = agreement.get("agreed_contact")
                comp_tag_html = (
                    f"{_ord_html(1)} {html.escape(str(ag_cid))} · "
                    f"{html.escape(ag_lbl)}"
                    if ag_cid
                    else html.escape(ag_lbl)
                )
                btn_items.append(
                    '<button type="button" '
                    f'class="mcr-algo-btn{is_act_btn}" '
                    'data-algo="comparison">'
                    f"{html.escape(tr_text('Method agreement'))}: "
                    f"{comp_tag_html}"
                    "</button>"
                )
            else:
                m_o = methods.get(ak) or {}
                m_lbl = method_full_label.get(ak, ak)
                if av_info["available"]:
                    u_top = m_o.get("unique_top_contact")
                    t_list = m_o.get("top_contacts") or []
                    if u_top:
                        top_s_html = (
                            f"{_ord_html(1)}: {html.escape(str(u_top))}"
                        )
                    elif len(t_list) > 1:
                        top_s_html = html.escape(
                            f"{tr_text('Tied highest scores')}: "
                            f"{', '.join(t_list)}"
                        )
                    else:
                        top_s_html = html.escape(tr_text("Available"))
                    btn_items.append(
                        '<button type="button" '
                        f'class="mcr-algo-btn{is_act_btn}" '
                        f'data-algo="{ak}">'
                        f"{html.escape(m_lbl)} ({top_s_html})"
                        "</button>"
                    )
                else:
                    r_txt = av_info["reason"] or tr_text("Estimate unavailable")
                    btn_items.append(
                        '<button type="button" '
                        'class="mcr-algo-btn mcr-algo-disabled" '
                        f'data-algo="{ak}" aria-disabled="true" '
                        f'title="{html.escape(r_txt)}">'
                        f"{html.escape(m_lbl)} — {html.escape(r_txt)}"
                        "</button>"
                    )

        algo_switcher_html = (
            '<div class="mcr-algo-bar"><span class="mcr-algo-bar-lbl">'
            f"{html.escape(tr_text('Inspect Method:'))}</span>"
            + "".join(btn_items)
            + "</div>"
        )

        # Build Scope-Pure 1:1 Method × Contact Matrix (6-Segment or 4-Ring)
        if has_seg_rows:
            matrix_cols = [
                c for c in ("1A", "1B", "1C", "2A", "2B", "2C") if c in row_by_c
            ] or [r["contact"] for r in c_rows]
            std_matrix_methods: tuple[str, ...] = (
                "behnke",
                "strelow",
                "busch",
            )
            exp_matrix_methods: tuple[str, ...] = ()
        else:
            matrix_cols = ["0", "1", "2", "3"]
            std_matrix_methods = ("strelow_ring", "muller_ring")
            exp_matrix_methods = (
                ("behnke_ring_normalized",) if ext_en_flag else ()
            )

        th_cells = "".join(
            f'<th scope="col">{html.escape(c)}</th>' for c in matrix_cols
        )
        tr_rows: list[str] = []

        def _append_matrix_row(mk_row: str) -> None:
            m_row_obj = methods.get(mk_row) or {}
            m_row_lbl = html.escape(method_full_label.get(mk_row, mk_row))
            if m_row_obj.get("status") == "available":
                rks_r = m_row_obj.get("ranks") or {}
                rels_r = m_row_obj.get("relative_scores") or {}
                tops_r = set(m_row_obj.get("top_contacts") or ())
                tied_r = len(tops_r) > 1
                td_cells: list[str] = []
                for c_col in matrix_cols:
                    rk_c = rks_r.get(c_col)
                    rel_c = rels_r.get(c_col)
                    if rk_c is not None and rel_c is not None:
                        is_t1 = c_col in tops_r or int(rk_c) == 1
                        cls_cell = (
                            (
                                "mcr-matrix-cell mcr-matrix-cell--top1"
                                + (
                                    " mcr-matrix-cell--tied"
                                    if tied_r and is_t1
                                    else ""
                                )
                            )
                            if is_t1
                            else (
                                "mcr-matrix-cell mcr-matrix-cell--top2"
                                if int(rk_c) == 2
                                else "mcr-matrix-cell"
                            )
                        )
                        tied_esc = html.escape(tr_text("Tied"))
                        rk_html = (
                            f"{_ord_html(1)} ({tied_esc})"
                            if (tied_r and is_t1)
                            else _ord_html(int(rk_c))
                        )
                        sc_fmt = f"({float(rel_c):.0f})"
                        td_cells.append(
                            f'<td class="{cls_cell}">'
                            '<button type="button" class="mcr-matrix-btn" '
                            f'data-matrix-method="{mk_row}" '
                            f'data-matrix-contact="{c_col}">'
                            f'<span class="mcr-matrix-rk">{rk_html}</span> '
                            f'<span class="mcr-matrix-sc">{sc_fmt}</span>'
                            "</button></td>"
                        )
                    else:
                        td_cells.append('<td class="mcr-matrix-cell">—</td>')
                if tied_r:
                    stat_html = html.escape(
                        f"{tr_text('Tied highest scores')}: "
                        f"{', '.join(sorted(tops_r))}"
                    )
                elif m_row_obj.get("unique_top_contact"):
                    u_top_esc = html.escape(
                        str(m_row_obj["unique_top_contact"])
                    )
                    stat_html = f"{_ord_html(1)}: {u_top_esc}"
                else:
                    stat_html = "—"
                tr_rows.append(
                    f'<tr data-method-row="{mk_row}">'
                    '<th scope="row" class="mcr-matrix-mhdr">'
                    f"{m_row_lbl}</th>"
                    + "".join(td_cells)
                    + f'<td class="mcr-matrix-stat">{stat_html}</td>'
                    "</tr>"
                )
            else:
                unav_reason = html.escape(
                    cls._format_mcr_method_reason(m_row_obj)
                )
                unav_lbl = html.escape(tr_text("Unavailable"))
                tr_rows.append(
                    f'<tr data-method-row="{mk_row}" '
                    'class="mcr-matrix-row--unavail">'
                    '<th scope="row" class="mcr-matrix-mhdr">'
                    f"{m_row_lbl}</th>"
                    f'<td colspan="{len(matrix_cols)}" '
                    'class="mcr-matrix-unavail">'
                    f"{unav_reason}</td>"
                    f'<td class="mcr-matrix-stat">{unav_lbl}</td>'
                    "</tr>"
                )

        for mk_std in std_matrix_methods:
            _append_matrix_row(mk_std)
        if exp_matrix_methods:
            exp_div_lbl = html.escape(
                tr_text(
                    "Experimental Extension (included while Experimental "
                    "extensions are enabled)"
                )
            )
            tr_rows.append(
                '<tr class="mcr-matrix-row--exp-divider">'
                f'<td colspan="{len(matrix_cols) + 2}" '
                'class="mcr-matrix-exp-hdr">'
                f"{exp_div_lbl}</td></tr>"
            )
            for mk_exp in exp_matrix_methods:
                _append_matrix_row(mk_exp)

        ag_pres = html.escape(
            tr_text(
                str(agreement.get("presentation_label", "No contact consensus"))
            )
        )
        lvl_ag_lbl = (agreement.get("level_agreement") or {}).get("label") or ""
        dir_ag_lbl = (agreement.get("direction_agreement") or {}).get(
            "label"
        ) or ""
        sec_ag_parts = [tr_text(str(x)) for x in (lvl_ag_lbl, dir_ag_lbl) if x]
        sec_joined = html.escape(" · ".join(sec_ag_parts))
        sec_ag_html = (
            f' <span class="mcr-matrix-sub">({sec_joined})</span>'
            if sec_ag_parts
            else ""
        )
        ag_hdr_lbl = html.escape(tr_text("Method agreement"))
        rel_unit_lbl = html.escape(
            tr_text("Relative score (method maximum = 100)")
        )
        m_th_lbl = html.escape(tr_text("Method"))
        ldr_th_lbl = html.escape(tr_text("Leader / Status"))
        ui_frags = load_html_fragments("templates/ui_components.html")
        matrix_html = (
            render_html_template(
                ui_frags["mcr_method_matrix"],
                ag_hdr_lbl=ag_hdr_lbl,
                ag_pres=ag_pres,
                sec_ag_html=sec_ag_html,
                rel_unit_lbl=rel_unit_lbl,
                m_th_lbl=m_th_lbl,
                th_cells=th_cells,
                ldr_th_lbl=ldr_th_lbl,
                tr_rows_html="".join(tr_rows),
            )
            + "\n"
        )

        script_body = (
            load_asset_text("js/mcr_workbench.js")
            .strip()
            .replace("{{DOM_ID}}", dom_id)
            .replace("{{DEFAULT_ALGO}}", init_algo)
            .replace("{{DEFAULT_CID}}", default_cid)
            .replace("{{ALGO_VIEWS_JSON}}", algo_views_json_str)
            .replace("{{CONTACTS_JSON}}", contacts_json_str)
            .replace("{{SCENE_JSON}}", scene_json_str)
            .replace("{{SVG_TEMPLATES_JSON}}", svg_templates_json_str)
            .replace("{{SVG_JSON}}", svg_json_str)
        )
        assert "<" not in script_body, (
            "Script body must not contain '<' so DOMPurify SAFE_FOR_XML "
            "never strips the script element"
        )

        mcr_css = (
            load_asset_text("styles/mcr_workbench.css")
            .strip()
            .replace("{{DOM_ID}}", dom_id)
        )

        d0_hemi = d0["hemi_label"]
        d0_clust = d0["cluster"]
        d0_algo_lbl = init_view["label"]
        d0_rank_txt = d0.get("rank_badge_txt") or (
            _ord_txt(int(d0["rank"]))
            if d0.get("rank") is not None
            else tr_text("No contact consensus")
        )
        d0_m_ranks = d0.get("per_method_ranks_str", "—")
        d0_rel_raw = d0.get("rel_pct")
        d0_rel_w = (
            min(100.0, max(0.0, float(d0_rel_raw)))
            if d0_rel_raw is not None
            else 0.0
        )
        d0_rel_str = (
            f"{float(d0_rel_raw):.1f}"
            if d0_rel_raw is not None
            else html.escape(tr_text("See Per-Method Ranks"))
        )
        d0_fill = d0["fill_hex"]
        d0_fooof = float(d0.get("fooof_rel_pct") or 0.0)
        d0_fooof_w = min(100.0, max(0.0, d0_fooof))
        d0_raw = float(d0.get("raw_rel_pct") or 0.0)
        d0_raw_w = min(100.0, max(0.0, d0_raw))
        d0_clin = d0["clinical_str"] or tr_text("Passive")
        d0_ret = d0.get("return_str", "—") or "—"
        d0_imp = d0.get("monopolar_ohm_str", "—") or "—"
        d0_burst = float(d0.get("burst_long_pct") or 0.0)
        d0_stab_raw = d0.get("stability_pct")
        d0_stab_str = (
            f"{tr_text('Stab')} {float(d0_stab_raw):.0f}%"
            if d0_stab_raw is not None
            else tr_text("Not assessable")
        )
        d0_lzc = float(d0.get("lzc") or 0.0)
        d0_exp = float(d0.get("exponent") or 0.0)

        view_title_str = str(
            h_data.get("view_title")
            or (
                "Ring-mode level estimate on a directional lead"
                if (not has_seg_rows and lead_type == "directional_1_3_3_1")
                else (
                    "Ring-contact ranking"
                    if not has_seg_rows
                    else "3D Cylindrical Lead & Axial Orientation"
                )
            )
        )
        stage_title = html.escape(
            f"{tr_text(hemi)} {target_nuc} — "
            f"{tr_text(view_title_str)} · "
            f"{tr_text(lead_model)} ({tr_text(ins_port_lbl)})"
        )

        stage_hint = html.escape(
            tr_text("Hover Contact or Switch Method Above")
        )
        d0_cid_esc = (
            f"{html.escape(tr_text('Contact'))} {html.escape(str(d0_hemi))}"
        )
        d0_cl_esc = (
            f"{html.escape(str(d0_clust))} · {html.escape(str(d0_algo_lbl))}"
        )
        rel_bar_lbl = html.escape(
            tr_text("Relative score (method maximum = 100)")
        )

        wb_tpl = load_asset_text("templates/mcr_workbench.html").strip()
        html_body = tr_html_fragment(
            "\n"
            + render_html_template(
                wb_tpl,
                mcr_css=mcr_css,
                dom_id=dom_id,
                algo_switcher_html=algo_switcher_html,
                matrix_html=matrix_html,
                stage_title=stage_title,
                stage_hint=stage_hint,
                pill_buttons_html=pill_buttons_html,
                d0_cid_esc=d0_cid_esc,
                d0_cl_esc=d0_cl_esc,
                d0_rank_html=_fmt_ord_html_str(str(d0_rank_txt)),
                per_method_hdr_esc=html.escape(
                    tr_text("Per-Method Ranking Breakdown")
                ),
                d0_m_ranks_html=_fmt_ord_html_str(str(d0_m_ranks)),
                rel_bar_lbl=rel_bar_lbl,
                d0_rel_str=d0_rel_str,
                d0_rel_w=f"{d0_rel_w:.1f}",
                d0_fill=d0_fill,
                d0_fooof=f"{d0_fooof:.1f}",
                d0_fooof_w=f"{d0_fooof_w:.1f}",
                d0_raw=f"{d0_raw:.1f}",
                d0_raw_w=f"{d0_raw_w:.1f}",
                d0_shift_html=_fmt_ord_html_str(str(d0_shift_str)),
                d0_clin_esc=html.escape(str(d0_clin)),
                d0_ret_esc=html.escape(str(d0_ret)),
                d0_imp_esc=html.escape(str(d0_imp)),
                d0_burst=f"{d0_burst:.1f}",
                d0_stab_esc=html.escape(d0_stab_str),
                d0_lzc=f"{d0_lzc:.3f}",
                d0_exp=f"{d0_exp:.2f}",
            )
            + "\n\n"
        )
        script_tag = render_html_template(
            load_html_fragments("templates/ui_components.html")["script_block"],
            script_body=script_body,
        )
        return f"{html_body}{script_tag}\n"
