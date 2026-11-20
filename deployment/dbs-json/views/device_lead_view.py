"""

Clinical Patient/Device Sidebar Cards & Multi-Visit Impedance Matrix View Module
(Layer 3 — UI).

"""

import hashlib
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
    DISPLAY_TIMEZONE_CATALOG,
    DISPLAY_TIMEZONE_LABEL_MAP,
    ViewMixinHost,
    format_dbs_diagnosis,
    format_dbs_target,
    format_utc_badge,
    parse_utc_offset_minutes,
    resolve_display_timezone,
    resolve_lead_spec,
    sanitize_utc_offset_minutes,
    shift_iso_timestamp_str,
)
from core.session_store import (
    KEY_DISPLAY_TZ_LABEL,
    KEY_DISPLAY_TZ_MODE,
    KEY_DISPLAY_TZ_OFFSET_MIN,
    KEY_DISPLAY_TZ_SOURCE,
)
from core.diagnostics import FlightRecorder
from core.i18n import (
    escape_verbatim_html,
    render_ui_lang_switcher,
    tr,
    tr_html_fragment,
    tr_text,
)
from core.plot_style import (
    KEY_COLORBLIND_SAFE_TOGGLE,
    get_active_plot_style,
    is_colorblind_safe_active,
    set_colorblind_safe_mode,
)
from dsp.device_lead import DeviceLeadProcessorMixin
from plotly.subplots import make_subplots


class DeviceLeadViewMixin(ViewMixinHost):
    """Clinical patient/device sidebar cards and impedance matrix view mixin."""

    _sidebar_subnav_slots: dict | None = None

    @staticmethod
    def _collapse_all_stack_and_subpanels(
        *,
        sync_sidebar_toggle: bool = False,
        sync_workspace_toggle: bool = False,
    ) -> None:
        """Close all open modalities and collapse inner sub-panels."""
        if sync_sidebar_toggle:
            st.session_state["_sidebar_multi_stack_toggle"] = False
        st.session_state["_sidebar_multi_stack_prev"] = False
        if sync_workspace_toggle:
            st.session_state["workspace_multi_stack_mode"] = False
        st.session_state["_workspace_multi_stack_prev"] = False
        st.session_state["data_summary"] = []
        st.session_state["_canonical_stack_order"] = []
        st.session_state["_workspace_active_modality_pill"] = None
        st.session_state["_workspace_active_modality_prev"] = None
        st.session_state["_sidebar_active_modality_nav"] = None
        st.session_state["_sidebar_active_modality_prev"] = None
        st.session_state["_sidebar_stacked_modalities_nav"] = []
        st.session_state["_sidebar_stacked_modalities_prev"] = []
        st.session_state["_pending_top_pill_sync"] = (True, None)
        st.session_state["_pending_sb_pill_sync"] = (True, None)
        st.session_state.pop("_pending_top_stack_sync", None)
        st.session_state.pop("_pending_sb_stack_sync", None)
        st.session_state["LFP_additional_info"] = []
        for state_k in list(st.session_state.keys()):
            k_str = str(state_k)
            if k_str.endswith("additional_info"):
                st.session_state[state_k] = []
            elif k_str.startswith("_hide_inspector_"):
                st.session_state[state_k] = False

    @staticmethod
    def _clean_sb_str(val) -> str:
        if val is None:
            return ""
        s = str(val).strip()
        if s.lower() in ("", "unknown", "undefined", "none", "null", "n/a"):
            return ""
        return s

    @classmethod
    def _build_fallback_sidebar_summary(
        cls,
        patient_info: dict,
        dev_info: dict,
        akku_info: dict,
        lead_config_info: dict,
    ) -> dict:
        pat = patient_info if isinstance(patient_info, dict) else {}
        dev = dev_info if isinstance(dev_info, dict) else {}
        akku = akku_info if isinstance(akku_info, dict) else {}
        leads = lead_config_info if isinstance(lead_config_info, dict) else {}

        first_nm = cls._clean_sb_str(pat.get("First Name"))
        last_nm = cls._clean_sb_str(pat.get("Last Name"))
        full_name = f"{first_nm} {last_nm}".strip() or "Anonymized Patient"
        diag_str = format_dbs_diagnosis(pat.get("Diagnosis"))

        dob_raw = cls._clean_sb_str(pat.get("Birthday"))
        dob_str = (
            dob_raw.split("T", maxsplit=1)[0]
            if "T" in dob_raw
            else dob_raw[:10]
        )
        sess_raw = cls._clean_sb_str(dev.get("Device Date Time"))
        sess_str = (
            shift_iso_timestamp_str(sess_raw, offset_minutes=0)[:16]
            if (sess_raw and "T" in sess_raw)
            else (
                sess_raw.replace(".000Z", "").replace("Z", "")[:16]
                if sess_raw
                else ""
            )
        )
        imp_raw = cls._clean_sb_str(dev.get("Implant Date"))
        imp_str = (
            imp_raw.split("T", maxsplit=1)[0]
            if "T" in imp_raw
            else imp_raw[:10]
        )

        clean_leads = {}
        lead_targets = []
        lead_models = []
        for h_k, l_d in leads.items():
            if not isinstance(l_d, dict):
                continue
            m_raw = cls._clean_sb_str(l_d.get("Model"))
            lead_spec = resolve_lead_spec(m_raw) if m_raw else None
            if lead_spec is not None:
                m_s = lead_spec.display_name
                m_sp = lead_spec.spacing_badge
            else:
                m_s = (
                    m_raw.rsplit(".", maxsplit=1)[-1].replace("LEAD_", "")
                    if m_raw
                    else ""
                )
                m_sp = ""
            t_raw = cls._clean_sb_str(l_d.get("Lead Location"))
            t_s = format_dbs_target(t_raw) if t_raw else ""
            if t_s:
                lead_targets.append(t_s)
            if m_s:
                lead_models.append(m_s)
            clean_leads[h_k] = {
                "code": lead_spec.code if lead_spec is not None else "",
                "model": m_s or "—",
                "spacing": m_sp,
                "contact_length_mm": lead_spec.contact_length_mm
                if lead_spec is not None
                else None,
                "edge_spacing_mm": lead_spec.edge_spacing_mm
                if lead_spec is not None
                else None,
                "center_pitch_mm": lead_spec.center_pitch_mm
                if lead_spec is not None
                else None,
                "active_span_mm": lead_spec.active_span_mm
                if lead_spec is not None
                else None,
                "is_directional": lead_spec.is_directional
                if lead_spec is not None
                else None,
                "percept_rc_compatible": lead_spec.percept_rc_compatible
                if lead_spec is not None
                else True,
                "target": t_s or "—",
                "contacts": cls._clean_sb_str(l_d.get("Electrode Number"))
                or "—",
                "tip_offset": cls._clean_sb_str(l_d.get("Tip Offset")),
                "orientation": cls._clean_sb_str(
                    l_d.get("Orientation In Degrees")
                ),
            }
        uniq_t = list(dict.fromkeys(lead_targets))
        uniq_m = list(dict.fromkeys(lead_models))
        target_badge = (
            f"Bilateral {uniq_t[0]}"
            if (len(lead_targets) == 2 and len(uniq_t) == 1)
            else " / ".join(uniq_t)
        )
        lead_model_badge = uniq_m[0] if len(uniq_m) == 1 else " / ".join(uniq_m)

        bp_f = DeviceLeadProcessorMixin.parse_finite_ohm(
            akku.get("Battery Percentage")
        )
        batt_pct = bp_f if np.isfinite(bp_f) else None
        bm_f = DeviceLeadProcessorMixin.parse_finite_ohm(
            akku.get("Estimated Battery Life Months")
        )
        batt_months = int(bm_f) if np.isfinite(bm_f) else None

        return {
            "patient": {
                "full_name": full_name,
                "patient_id": cls._clean_sb_str(pat.get("Patient ID")),
                "gender": cls._clean_sb_str(pat.get("Gender")).capitalize(),
                "dob": dob_str,
                "age": "",
                "diagnosis": diag_str,
                "clinician_notes": cls._clean_sb_str(
                    pat.get("Clinician Notes")
                ),
                "target_badge": target_badge,
                "lead_model_badge": lead_model_badge,
                "n_visits": 1,
                "n_uploaded_files": 1,
                "n_unique_exports": 1,
                "n_unique_days": 1,
                "date_range_short": sess_str or "Single Session",
                "visit_span": sess_str or "Single Session",
                "session_date_raw": sess_raw,
                "implant_date": imp_str,
                "implant_duration": "",
            },
            "therapy": {
                "stim_status": "",
                "stim_changed": False,
                "init_stim_status": "",
                "active_group": None,
                "initial_active_group_id": None,
                "all_groups": [],
                "other_sensing_groups": [],
            },
            "hardware": {
                "ipg_name": cls._clean_sb_str(dev.get("Neurostimulator"))
                or "Percept™ IPG",
                "ipg_model": cls._clean_sb_str(
                    dev.get("Neurostimulator Model")
                ),
                "ipg_sn": cls._clean_sb_str(
                    dev.get("Neurostimulator Serial Number")
                ),
                "ipg_location": cls._clean_sb_str(
                    dev.get("Neurostimulator Location")
                ).title(),
                "overdischarge_count": 0,
                "battery_pct": batt_pct,
                "battery_months": batt_months,
                "battery_voltage": None,
                "eri_date": "",
                "battery_status": cls._clean_sb_str(akku.get("Battery Status")),
                "device_history": [],
                "current_device": None,
                "previous_devices": [],
                "impedance": {"available": False},
                "leads": clean_leads,
                "programmer_version": cls._clean_sb_str(
                    dev.get("Programmer Version")
                ),
                "programmer_tz": cls._clean_sb_str(
                    dev.get("Programmer Time Zone")
                ),
                "programmer_utc": cls._clean_sb_str(
                    dev.get("Programmer UTC Offset")
                ),
            },
        }

    def display_info_sidebar(
        self,
        patient_info: dict,
        dev_info: dict,
        akku_info: dict,
        lead_config_info: dict,
        clinical_summary: dict = None,
        available_modalities: list = None,
    ):
        """

        Render the clinical sidebar summary focused strictly on
        patient-invariant and hardware-invariant context that holds across
        single or multi-file uploads:
          - Card 1: Patient Profile, Diagnosis, Target & Uploaded Data Scope
            (Files, Unique Exports, Calendar Days, Date Span)
          - Card 2: Implant Hardware & Battery (Current IPG + Multi-IPG
            Generator Replacement History if present)
          - Card 3: Implanted Lead Geometry (Consistent 2-Line Left & Right
            Hemisphere Layout with Inter-Contact Spacing)
          - Collapsible Expander: Programmer Version & Time Zone / UTC Metadata

        """
        summary = (
            clinical_summary
            if isinstance(clinical_summary, dict) and clinical_summary
            else self._build_fallback_sidebar_summary(
                patient_info, dev_info, akku_info, lead_config_info
            )
        )
        pat_s = summary.get("patient") or {}
        hw_s = summary.get("hardware") or {}

        def _kv_html(k_lbl: str, v_str: str) -> str:
            if not v_str:
                return ""
            return (
                f"<div class='dbs-sb-kv-row'>"
                f"<span class='dbs-sb-kv-key'>{html.escape(k_lbl)}</span>"
                f"<span class='dbs-sb-kv-val'>{v_str}</span>"
                f"</div>"
            )

        with st.sidebar:
            if available_modalities:
                avail_mods = list(available_modalities)
                sb_stk_key = "_sidebar_multi_stack_toggle"
                sb_stk_prev = "_sidebar_multi_stack_prev"
                ws_stk_key = "workspace_multi_stack_mode"
                ord_key = "_canonical_stack_order"
                cur_ds = [
                    m
                    for m in (st.session_state.get("data_summary") or [])
                    if m in avail_mods
                ]

                prev_sb_stk = st.session_state.get(sb_stk_prev)
                ws_turned_off = (
                    ws_stk_key in st.session_state
                    and not bool(st.session_state.get(ws_stk_key))
                    and bool(
                        st.session_state.get(
                            "_workspace_multi_stack_prev", False
                        )
                    )
                )
                if ws_turned_off:
                    self._collapse_all_stack_and_subpanels(
                        sync_sidebar_toggle=True
                    )
                    is_stack = False
                    cur_ds = []
                elif (
                    sb_stk_key in st.session_state
                    and st.session_state.get(sb_stk_key) != prev_sb_stk
                ):
                    is_stack = bool(st.session_state.get(sb_stk_key))
                    st.session_state[ws_stk_key] = is_stack
                    if not is_stack and bool(prev_sb_stk):
                        self._collapse_all_stack_and_subpanels(
                            sync_workspace_toggle=True
                        )
                        cur_ds = []
                    elif is_stack:
                        st.session_state["data_summary"] = list(cur_ds)
                        st.session_state["_sidebar_stacked_modalities_nav"] = (
                            list(cur_ds)
                        )
                        st.session_state["_sidebar_stacked_modalities_prev"] = (
                            list(cur_ds)
                        )
                    st.session_state[ord_key] = list(cur_ds)
                else:
                    is_stack = bool(
                        st.session_state.get(ws_stk_key, False)
                    ) or (len(cur_ds) > 1)
                    if st.session_state.get(ws_stk_key) != is_stack:
                        st.session_state[ws_stk_key] = is_stack
                    if st.session_state.get(sb_stk_key) != is_stack:
                        st.session_state[sb_stk_key] = is_stack
                    if is_stack and not bool(prev_sb_stk):
                        st.session_state["data_summary"] = list(cur_ds)
                        st.session_state["_sidebar_stacked_modalities_nav"] = (
                            list(cur_ds)
                        )
                        st.session_state["_sidebar_stacked_modalities_prev"] = (
                            list(cur_ds)
                        )
                        st.session_state[ord_key] = list(cur_ds)
                st.session_state[sb_stk_prev] = is_stack

                def _on_sb_stack_toggle() -> None:
                    stk_now = bool(st.session_state.get(sb_stk_key, False))
                    st.session_state[ws_stk_key] = stk_now
                    active_l = [
                        m
                        for m in (st.session_state.get("data_summary") or [])
                        if m in avail_mods
                    ]
                    if not stk_now:
                        self._collapse_all_stack_and_subpanels(
                            sync_workspace_toggle=True
                        )
                    else:
                        st.session_state["data_summary"] = list(active_l)
                        st.session_state[ord_key] = list(active_l)
                        st.session_state["_sidebar_stacked_modalities_nav"] = (
                            list(active_l)
                        )
                        st.session_state["_sidebar_stacked_modalities_prev"] = (
                            list(active_l)
                        )
                        st.session_state["_pending_top_stack_sync"] = list(
                            active_l
                        )
                        st.session_state["_pending_sb_stack_sync"] = list(
                            active_l
                        )

                sb_title = (
                    tr(
                        "sidebar.stacked_modalities",
                        default="Stacked Modalities",
                    )
                    if is_stack
                    else tr(
                        "sidebar.active_modality", default="Active Modality"
                    )
                )
                sb_badge = (
                    tr(
                        "sidebar.stacked_badge",
                        default=f"Stacked ({len(cur_ds)})",
                        n=len(cur_ds),
                    )
                    if is_stack
                    else tr("sidebar.one_click_badge", default="1-Click Switch")
                )
                st.markdown(
                    (
                        "<div class='dbs-sb-sec-hdr'><span "
                        "class='dbs-sb-sec-title--sm'>"
                        f"{html.escape(sb_title)}</span><span "
                        "class='dbs-sb-pill dbs-sb-pill-slate' "
                        "data-dbs-stack-badge='1'>"
                        f"{html.escape(sb_badge)}"
                        "</span></div>"
                    ),
                    unsafe_allow_html=True,
                )
                st.toggle(
                    tr(
                        "sidebar.stack_toggle",
                        default=":material/view_agenda: Stack Modalities",
                    ),
                    key=sb_stk_key,
                    on_change=_on_sb_stack_toggle,
                    help=tr(
                        "sidebar.stack_help",
                        default=(
                            "Append and compare multiple modalities from the "
                            "sticky Left Sidebar. Turning Stack Modalities off "
                            "closes all open sections and collapses inner "
                            "Additional Information sub-panels."
                        ),
                    ),
                )
                sb_short_labels = {
                    "LFP Frequency Snapshot Events": "Snapshot Events",
                    "BrainSense Streaming": "BrainSense Stream",
                    "Indefinite Streaming": "Indefinite Stream",
                }
                self._sidebar_subnav_slots = {
                    "is_stack": is_stack,
                    "stack_slots": {},
                    "single_slot": None,
                    "short_labels": dict(sb_short_labels),
                }
                if is_stack:
                    sb_m_key = "_sidebar_stacked_modalities_nav"
                    sb_m_prev = "_sidebar_stacked_modalities_prev"
                    prev_sb_list = [
                        m
                        for m in (st.session_state.get(sb_m_prev) or [])
                        if m in avail_mods
                    ]
                    pending_sb_stk = st.session_state.pop(
                        "_pending_sb_stack_sync", None
                    )
                    if pending_sb_stk is not None:
                        cur_ds = [m for m in pending_sb_stk if m in avail_mods]
                        st.session_state[sb_m_key] = list(cur_ds)
                        st.session_state[sb_m_prev] = list(cur_ds)
                        st.session_state["data_summary"] = list(cur_ds)
                        st.session_state[ord_key] = list(cur_ds)
                    elif sb_m_key in st.session_state and st.session_state.get(
                        sb_m_key
                    ) != st.session_state.get(sb_m_prev):
                        raw_sel = st.session_state.get(sb_m_key) or []
                        valid_sel = [m for m in raw_sel if m in avail_mods]
                        removed_sb = [
                            m for m in prev_sb_list if m not in valid_sel
                        ]
                        kept = [m for m in cur_ds if m not in removed_sb]
                        added = [m for m in valid_sel if m not in kept]
                        cur_ds = kept + added
                        st.session_state["data_summary"] = list(cur_ds)
                        st.session_state[ord_key] = list(cur_ds)
                        st.session_state["_pending_top_stack_sync"] = list(
                            cur_ds
                        )
                    if (
                        sb_m_key not in st.session_state
                        or list(st.session_state.get(sb_m_key) or []) != cur_ds
                    ):
                        st.session_state[sb_m_key] = list(cur_ds)
                    st.session_state[ord_key] = list(cur_ds)

                    def _on_sidebar_multi_change() -> None:
                        raw_p = st.session_state.get(sb_m_key) or []
                        val_p = [m for m in raw_p if m in avail_mods]
                        prev_ds = [
                            m
                            for m in (
                                st.session_state.get(ord_key)
                                or st.session_state.get("data_summary")
                                or []
                            )
                            if m in avail_mods
                        ]
                        prev_sb_p = [
                            m
                            for m in (st.session_state.get(sb_m_prev) or [])
                            if m in avail_mods
                        ]
                        removed_p = [m for m in prev_sb_p if m not in val_p]
                        kept_p = [m for m in prev_ds if m not in removed_p]
                        added_p = [m for m in val_p if m not in kept_p]
                        merged_p = kept_p + added_p
                        if list(raw_p) != merged_p:
                            st.session_state["_pending_sb_stack_sync"] = list(
                                merged_p
                            )
                        st.session_state["data_summary"] = list(merged_p)
                        st.session_state[ord_key] = list(merged_p)
                        st.session_state[sb_m_prev] = list(merged_p)
                        st.session_state["_pending_top_stack_sync"] = list(
                            merged_p
                        )
                        first_nav = merged_p[0] if merged_p else None
                        st.session_state["_workspace_active_modality_pill"] = (
                            first_nav
                        )
                        st.session_state["_workspace_active_modality_prev"] = (
                            first_nav
                        )

                    def _remove_stacked_mod(target_mod: str) -> None:
                        next_ds = [
                            m
                            for m in (
                                st.session_state.get(ord_key)
                                or st.session_state.get("data_summary")
                                or []
                            )
                            if m in avail_mods and m != target_mod
                        ]
                        st.session_state["data_summary"] = list(next_ds)
                        st.session_state[ord_key] = list(next_ds)
                        st.session_state[sb_m_prev] = list(next_ds)
                        st.session_state["_pending_sb_stack_sync"] = list(
                            next_ds
                        )
                        st.session_state["_pending_top_stack_sync"] = list(
                            next_ds
                        )
                        first_nav = next_ds[0] if next_ds else None
                        st.session_state["_workspace_active_modality_pill"] = (
                            first_nav
                        )
                        st.session_state["_workspace_active_modality_prev"] = (
                            first_nav
                        )

                    pg_ord_lbl = html.escape(
                        tr(
                            "sidebar.page_order",
                            default="Page Order",
                        )
                    )
                    jump_hdr_lbl = html.escape(
                        tr("sidebar.jump_or_remove", default="Jump · Remove")
                    )
                    jump_btn_lbl = html.escape(
                        tr("sidebar.jump_btn", default="Jump ↵")
                    )
                    rm_mod_lbl = tr(
                        "sidebar.remove_from_stack",
                        default="Remove from stack",
                    )
                    add_ph_txt = tr(
                        "sidebar.add_to_stack_placeholder",
                        default="Add modality to stack...",
                    )
                    stk_fold_lbl = tr(
                        "sidebar.stacked_queue_expander",
                        default="**Stacked Queue & Jump Links**",
                    )
                    with st.expander(stk_fold_lbl, expanded=True):
                        if cur_ds:
                            with st.container(key="_sb_stack_rows_box"):
                                st.markdown(
                                    "<div class='dbs-stack-outline-hdr'>"
                                    f"<span>{pg_ord_lbl}</span>"
                                    f"<span>{jump_hdr_lbl}</span></div>",
                                    unsafe_allow_html=True,
                                )
                                for idx_m, mod_name in enumerate(
                                    cur_ds, start=1
                                ):
                                    short_raw = tr_text(
                                        sb_short_labels.get(
                                            mod_name, str(mod_name)
                                        )
                                    )
                                    short_nm = html.escape(short_raw)
                                    full_mod_raw = tr_text(str(mod_name))
                                    full_mod_nm = html.escape(
                                        full_mod_raw, quote=True
                                    )
                                    slug_m = re.sub(
                                        r"[^a-z0-9]+",
                                        "-",
                                        str(mod_name).strip().lower(),
                                    ).strip("-")
                                    anc_id = f"dbs-mod-{slug_m or 'section'}"
                                    with st.container(
                                        key=f"_sb_mod_grp_{slug_m or idx_m}"
                                    ):
                                        c_lnk, c_rm = st.columns(
                                            [0.85, 0.15],
                                            gap="small",
                                            vertical_alignment="center",
                                        )
                                        with c_lnk:
                                            st.markdown(
                                                "<a class="
                                                "'dbs-stack-outline-link' "
                                                f"href='#{anc_id}' "
                                                f"data-dbs-w-tip="
                                                f"'{full_mod_nm}' "
                                                f"title='{full_mod_nm}'>"
                                                "<span class="
                                                "'dbs-stack-outline-num'>"
                                                f"{idx_m}</span>"
                                                "<span class="
                                                "'dbs-stack-outline-lbl'>"
                                                f"{short_nm}</span>"
                                                "<span class="
                                                "'dbs-stack-outline-jump'>"
                                                f"{jump_btn_lbl}</span></a>",
                                                unsafe_allow_html=True,
                                            )
                                        with c_rm:
                                            st.button(
                                                "",
                                                icon=":material/close:",
                                                key=f"_sb_stack_rm_{slug_m}",
                                                help=(
                                                    f"{rm_mod_lbl}: "
                                                    f"{full_mod_raw}"
                                                ),
                                                on_click=_remove_stacked_mod,
                                                args=(mod_name,),
                                            )
                                        self._sidebar_subnav_slots[
                                            "stack_slots"
                                        ][mod_name] = st.empty()
                        else:
                            empty_lbl = html.escape(
                                tr("sidebar.empty", default="Empty")
                            )
                            sel_stk_lbl = html.escape(
                                tr(
                                    "sidebar.select_to_stack",
                                    default=(
                                        "Select modalities below to stack "
                                        "in order"
                                    ),
                                )
                            )
                            st.markdown(
                                "<div class='dbs-stack-outline'>"
                                "<div class='dbs-stack-outline-hdr'>"
                                f"<span>{pg_ord_lbl}</span>"
                                f"<span>{empty_lbl}</span></div>"
                                "<div class='dbs-stack-outline-empty'>"
                                f"{sel_stk_lbl}"
                                "</div></div>",
                                unsafe_allow_html=True,
                            )

                        is_full_flag = (
                            "1" if len(cur_ds) >= len(avail_mods) else "0"
                        )
                        ui_frags = load_html_fragments(
                            "templates/ui_components.html"
                        )
                        with st.container(key="_sb_stack_adder_partial"):
                            st.markdown(
                                render_html_template(
                                    ui_frags["sb_stack_adder_state"],
                                    is_full=is_full_flag,
                                    add_ph=html.escape(
                                        f"+ {add_ph_txt}", quote=True
                                    ),
                                ),
                                unsafe_allow_html=True,
                            )
                            st.multiselect(
                                "Ordered Canvas Stack Queue",
                                options=avail_mods,
                                key=sb_m_key,
                                placeholder=add_ph_txt,
                                format_func=lambda m_opt: tr_text(
                                    sb_short_labels.get(m_opt, str(m_opt))
                                ),
                                label_visibility="collapsed",
                                on_change=_on_sidebar_multi_change,
                            )
                    st.session_state[sb_m_prev] = list(
                        st.session_state.get(sb_m_key) or []
                    )
                else:
                    sb_key = "_sidebar_active_modality_nav"
                    sb_prev_key = "_sidebar_active_modality_prev"
                    pending_sb_pill = st.session_state.pop(
                        "_pending_sb_pill_sync", None
                    )
                    expected_sb = cur_ds[0] if cur_ds else None
                    if pending_sb_pill is not None:
                        _, p_val = pending_sb_pill
                        expected_sb = p_val if p_val in avail_mods else None
                        st.session_state[sb_key] = expected_sb
                        st.session_state[sb_prev_key] = expected_sb
                    elif sb_key in st.session_state and st.session_state.get(
                        sb_key
                    ) != st.session_state.get(sb_prev_key):
                        ext_pick = st.session_state.get(sb_key)
                        if ext_pick in avail_mods:
                            cur_ds = [ext_pick]
                            st.session_state["data_summary"] = cur_ds
                            st.session_state[ord_key] = list(cur_ds)
                            st.session_state[
                                "_workspace_active_modality_pill"
                            ] = ext_pick
                            st.session_state[
                                "_workspace_active_modality_prev"
                            ] = ext_pick
                            st.session_state["_pending_top_pill_sync"] = (
                                True,
                                ext_pick,
                            )
                            expected_sb = ext_pick
                        elif ext_pick is None:
                            cur_ds = []
                            st.session_state["data_summary"] = []
                            st.session_state[ord_key] = []
                            st.session_state[
                                "_workspace_active_modality_pill"
                            ] = None
                            st.session_state[
                                "_workspace_active_modality_prev"
                            ] = None
                            st.session_state["_pending_top_pill_sync"] = (
                                True,
                                None,
                            )
                            expected_sb = None
                    if (
                        sb_key not in st.session_state
                        or st.session_state.get(sb_key) != expected_sb
                    ):
                        st.session_state[sb_key] = expected_sb

                    def _on_sidebar_mod_change() -> None:
                        picked = st.session_state.get(sb_key)
                        if picked in avail_mods:
                            st.session_state["data_summary"] = [picked]
                            st.session_state[ord_key] = [picked]
                            st.session_state[
                                "_workspace_active_modality_pill"
                            ] = picked
                            st.session_state[
                                "_workspace_active_modality_prev"
                            ] = picked
                            st.session_state["_pending_top_pill_sync"] = (
                                True,
                                picked,
                            )
                            st.session_state[sb_prev_key] = picked
                            st.session_state[ws_stk_key] = False
                        elif picked is None:
                            st.session_state["data_summary"] = []
                            st.session_state[ord_key] = []
                            st.session_state[
                                "_workspace_active_modality_pill"
                            ] = None
                            st.session_state[
                                "_workspace_active_modality_prev"
                            ] = None
                            st.session_state["_pending_top_pill_sync"] = (
                                True,
                                None,
                            )
                            st.session_state[sb_prev_key] = None

                    if hasattr(st, "segmented_control"):
                        st.segmented_control(
                            "Active Modality Quick-Switcher",
                            options=avail_mods,
                            key=sb_key,
                            format_func=lambda m: tr_text(
                                sb_short_labels.get(m, str(m))
                            ),
                            label_visibility="collapsed",
                            on_change=_on_sidebar_mod_change,
                        )
                    else:
                        sb_opts = ["— Select Modality —"] + avail_mods
                        sb_idx = (
                            sb_opts.index(expected_sb)
                            if expected_sb in sb_opts
                            else 0
                        )
                        sb_sel = st.selectbox(
                            "Active Modality Quick-Switcher",
                            options=sb_opts,
                            index=sb_idx,
                            label_visibility="collapsed",
                        )
                        st.session_state[sb_key] = (
                            None if sb_sel == "— Select Modality —" else sb_sel
                        )
                    st.session_state[sb_prev_key] = st.session_state.get(sb_key)
                    self._sidebar_subnav_slots["single_slot"] = st.empty()
                st.markdown(
                    "<div class='dbs-sb-top-divider'></div>",
                    unsafe_allow_html=True,
                )

            pat_hw_hdr = html.escape(
                tr("sidebar.patient_hardware", default="Patient & Hardware")
            )
            st.markdown(
                (
                    "<div class='dbs-sb-sec-hdr dbs-sb-sec-hdr--lg'>"
                    "<span class='dbs-sb-sec-title--lg'>"
                    f"{pat_hw_hdr}</span><span class='dbs-sb-pill "
                    "dbs-sb-pill-blue'>Percept™ DBS</span></div>"
                ),
                unsafe_allow_html=True,
            )

            # ── CARD 1: Patient & Data Scope
            if patient_info or pat_s:
                diag_lbl = pat_s.get("diagnosis") or ""
                diag_pill_html = (
                    (
                        "<span class='dbs-sb-pill dbs-sb-pill-blue'>"
                        f"{html.escape(tr_text(diag_lbl))}"
                        "</span>"
                    )
                    if diag_lbl
                    else ""
                )
                raw_full_nm = str(pat_s.get("full_name") or "").strip()
                is_demo_placeholder = (
                    "DEMO_SUBJECT" in raw_full_nm.upper()
                    or "DEMO-STN" in str(pat_s.get("patient_id") or "").upper()
                )
                if is_demo_placeholder:
                    full_nm_html = html.escape(
                        tr_text("Anonymized Clinical Showcase")
                    )
                elif raw_full_nm and raw_full_nm.lower() not in (
                    "unknown",
                    "undefined",
                    "none",
                    "n/a",
                    "anonymized patient",
                ):
                    full_nm_html = escape_verbatim_html(raw_full_nm)
                else:
                    full_nm_html = html.escape(tr_text("Anonymized Patient"))
                demo_bits = []
                if pat_s.get("gender"):
                    demo_bits.append(html.escape(tr_text(str(pat_s["gender"]))))
                if pat_s.get("age"):
                    demo_bits.append(html.escape(tr_text(str(pat_s["age"]))))
                if pat_s.get("dob"):
                    dob_lbl = tr_text(f"DOB {pat_s['dob']}")
                    demo_bits.append(html.escape(dob_lbl))
                if pat_s.get("patient_id") and not is_demo_placeholder:
                    demo_bits.append(
                        f"ID: {escape_verbatim_html(pat_s['patient_id'])}"
                    )
                demo_line = " · ".join(demo_bits)

                badges_row = []
                if pat_s.get("target_badge"):
                    t_bdg = tr_text(str(pat_s["target_badge"]))
                    badges_row.append(
                        (
                            "<span class='dbs-sb-pill dbs-sb-pill-blue'>"
                            f"{html.escape(t_bdg)}"
                            "</span>"
                        )
                    )
                if pat_s.get("lead_model_badge"):
                    badges_row.append(
                        (
                            "<span class='dbs-sb-pill dbs-sb-pill-slate'>"
                            f"{html.escape(pat_s['lead_model_badge'])}"
                            "</span>"
                        )
                    )
                badges_html = (
                    (
                        "<div class='dbs-sb-badges-row'>"
                        f"{''.join(badges_row)}"
                        "</div>"
                    )
                    if badges_row
                    else ""
                )

                n_files = int(
                    pat_s.get("n_uploaded_files") or pat_s.get("n_visits") or 1
                )
                n_uniq_exp = int(pat_s.get("n_unique_exports") or n_files)
                dt_short = (
                    pat_s.get("date_range_short")
                    or pat_s.get("visit_span")
                    or ""
                )
                act_tz_m = sanitize_utc_offset_minutes(
                    st.session_state.get(KEY_DISPLAY_TZ_OFFSET_MIN, 0)
                )
                act_tz_b = str(
                    st.session_state.get(KEY_DISPLAY_TZ_LABEL)
                    or format_utc_badge(act_tz_m)
                )
                if n_files > 1:
                    if n_uniq_exp < n_files:
                        files_cnt_lbl = html.escape(tr_text(f"{n_files} JSONs"))
                        uniq_cnt_lbl = html.escape(
                            tr_text(f"{n_uniq_exp} unique")
                        )
                        files_val_str = (
                            f"{files_cnt_lbl} "
                            "<span class='dbs-sb-muted-paren'>("
                            f"{uniq_cnt_lbl}"
                            ")</span>"
                        )
                    else:
                        files_val_str = html.escape(
                            tr_text(f"{n_files} JSON files")
                        )
                    span_disp = dt_short
                    raw_dates = pat_s.get("session_dates_raw")
                    if act_tz_m != 0 and isinstance(raw_dates, list):
                        sh_days = sorted(
                            {
                                shift_iso_timestamp_str(
                                    str(rd), offset_minutes=act_tz_m
                                )[:10]
                                for rd in raw_dates
                                if str(rd).strip()
                            }
                        )
                        if sh_days:
                            span_core = (
                                f"{sh_days[0]} → {sh_days[-1]}"
                                if sh_days[0] != sh_days[-1]
                                else sh_days[0]
                            )
                            span_disp = f"{span_core} ({act_tz_b})"
                    scope_rows_html = _kv_html(
                        tr("sidebar.uploaded_files", default="Uploaded Files"),
                        files_val_str,
                    ) + _kv_html(
                        tr("sidebar.date_span", default="Date Span"),
                        html.escape(span_disp),
                    )
                else:
                    raw_s_dt = str(pat_s.get("session_date_raw") or "").strip()
                    if raw_s_dt and "T" in raw_s_dt:
                        dt_disp = shift_iso_timestamp_str(
                            raw_s_dt, offset_minutes=act_tz_m
                        )[:16]
                    else:
                        dt_disp = dt_short
                    dt_with_tz = (
                        f"{dt_disp} ({act_tz_b})"
                        if raw_s_dt and dt_disp and act_tz_m != 0
                        else dt_disp
                    )
                    scope_rows_html = _kv_html(
                        tr("sidebar.session_date", default="Session Date"),
                        html.escape(dt_with_tz),
                    )

                notes_val = pat_s.get("clinician_notes") or ""
                clin_note_lbl = html.escape(
                    tr("sidebar.clinician_note", default="Clinician Note:")
                )
                notes_html = (
                    (
                        "<div class='dbs-sb-clin-note'>"
                        f"<b>{clin_note_lbl}</b> "
                        f"{escape_verbatim_html(notes_val)}"
                        "</div>"
                    )
                    if notes_val
                    else ""
                )

                card1_title = html.escape(
                    tr(
                        "sidebar.card_patient_scope",
                        default="Patient & Data Scope",
                    )
                )
                card1_html = (
                    (
                        "<div class='dbs-sb-card'><div class='dbs-sb-card-hdr'>"
                        f"<span class='dbs-sb-card-title'>{card1_title}</span>"
                        f"{diag_pill_html}"
                        "</div><div class='dbs-sb-pat-name'>"
                        f"{full_nm_html}"
                        "</div>"
                    )
                    + (
                        f"<div class='dbs-sb-pat-demo'>{demo_line}</div>"
                        if demo_line
                        else ""
                    )
                    + badges_html
                    + "<div class='dbs-sb-scope-box'>"
                    + scope_rows_html
                    + "</div>"
                    + notes_html
                    + "</div>"
                )
                st.markdown(card1_html, unsafe_allow_html=True)

            # ── CARD 2: Implant Hardware, Battery & Multi-IPG History
            if dev_info or akku_info or hw_s:
                raw_cur_dev = hw_s.get("current_device")
                cur_dev: dict[str, Any] = (
                    raw_cur_dev if isinstance(raw_cur_dev, dict) else {}
                )
                raw_prev_devs = hw_s.get("previous_devices")
                prev_devs: list[dict[str, Any]] = (
                    raw_prev_devs if isinstance(raw_prev_devs, list) else []
                )
                raw_dev_hist = hw_s.get("device_history")
                dev_hist_all: list[dict[str, Any]] = (
                    raw_dev_hist if isinstance(raw_dev_hist, list) else []
                )
                has_multi_ipg = len(prev_devs) >= 1

                b_pct = (
                    cur_dev.get("battery_pct")
                    if cur_dev.get("battery_pct") is not None
                    else hw_s.get("battery_pct")
                )
                b_mos = (
                    cur_dev.get("battery_months")
                    if cur_dev.get("battery_months") is not None
                    else hw_s.get("battery_months")
                )
                b_volt = (
                    cur_dev.get("battery_voltage")
                    if cur_dev.get("battery_voltage") is not None
                    else hw_s.get("battery_voltage")
                )
                b_eri = cur_dev.get("eri_date") or hw_s.get("eri_date") or ""
                b_st = str(
                    cur_dev.get("battery_status")
                    or hw_s.get("battery_status")
                    or ""
                ).upper()
                cur_last_dt = cur_dev.get("last_date") or ""
                n_files = int(
                    pat_s.get("n_uploaded_files") or pat_s.get("n_visits") or 1
                )
                as_of_tag = (
                    f" · {tr_text(f'as of {cur_last_dt}')}"
                    if (n_files > 1 and cur_last_dt)
                    else (f" ({tr_text('Latest File')})" if n_files > 1 else "")
                )

                if isinstance(b_pct, (int, float)):
                    b_pct_int = max(0, min(100, int(round(b_pct))))
                    if b_pct_int < 15 or b_st in (
                        "ERI",
                        "EOS",
                        "LOW",
                        "REPLACE",
                    ):
                        b_pill_cls = "dbs-sb-pill-red"
                        b_bar_col = "#DC2626"
                    elif b_pct_int < 35:
                        b_pill_cls = "dbs-sb-pill-amber"
                        b_bar_col = "#D97706"
                    else:
                        b_pill_cls = "dbs-sb-pill-green"
                        b_bar_col = "#059669"
                    b_st_lbl = f" · {b_st}" if b_st else ""
                    b_pill_txt = tr_text(f"Battery {b_pct_int}%")
                    batt_pill_html = (
                        f"<span class='dbs-sb-pill {b_pill_cls}'>"
                        f"{html.escape(b_pill_txt)}"
                        f"{html.escape(b_st_lbl)}"
                        "</span>"
                    )
                    if isinstance(b_mos, int) and b_mos > 0:
                        est_lbl = html.escape(tr_text("Est. longevity:"))
                        mos_lbl = html.escape(tr_text(f"{b_mos} mos"))
                        yrs_lbl = html.escape(
                            tr_text(f"~{b_mos / 12.0:.1f} yrs")
                        )
                        longevity_str = (
                            f"{est_lbl} <b>{mos_lbl}</b> ({yrs_lbl})"
                            f"{html.escape(as_of_tag)}"
                        )
                    elif b_eri:
                        rech_lbl = html.escape(
                            tr_text("Rechargeable · ERI est.")
                        )
                        longevity_str = (
                            f"{rech_lbl} <b>{html.escape(b_eri)}</b>"
                            f"{html.escape(as_of_tag)}"
                        )
                    else:
                        chg_lbl = html.escape(tr_text("Battery charge:"))
                        longevity_str = (
                            f"{chg_lbl} <b>{b_pct_int}%</b>"
                            f"{html.escape(as_of_tag)}"
                        )
                    batt_bar_html = render_html_template(
                        load_html_fragments("templates/ui_components.html")[
                            "sb_battery_bar"
                        ],
                        b_pct_int=str(b_pct_int),
                        b_bar_col=b_bar_col,
                        longevity_str=longevity_str,
                    )
                elif isinstance(b_volt, (int, float)):
                    b_st_lbl = f" · {b_st}" if b_st else ""
                    batt_pill_html = (
                        "<span class='dbs-sb-pill dbs-sb-pill-green'>"
                        f"{b_volt:.2f}"
                        " V"
                        f"{html.escape(b_st_lbl)}"
                        "</span>"
                    )
                    bvolt_lbl = html.escape(tr_text("Battery voltage:"))
                    batt_bar_html = (
                        f"<div class='dbs-sb-batt-meta'>{bvolt_lbl} <b>"
                        f"{b_volt:.2f}"
                        " V</b>"
                        f"{html.escape(as_of_tag)}"
                        "</div>"
                    )
                else:
                    batt_pill_html = (
                        (
                            "<span class='dbs-sb-pill dbs-sb-pill-slate'>"
                            f"{html.escape(b_st)}"
                            "</span>"
                        )
                        if b_st
                        else ""
                    )
                    batt_bar_html = ""

                multi_ipg_banner_html = (
                    "<div class='dbs-sb-multi-ipg-wrap'>"
                    "<span class='dbs-sb-pill dbs-sb-pill-amber'>"
                    + html.escape(
                        tr_text(
                            f"{len(dev_hist_all)} IPGs in Upload · "
                            "Generator Replaced"
                        )
                    )
                    + "</span></div>"
                    if has_multi_ipg
                    else ""
                )

                ipg_nm = (
                    cur_dev.get("ipg_name")
                    or hw_s.get("ipg_name")
                    or "Percept™ IPG"
                )
                ipg_mod = (
                    cur_dev.get("ipg_model") or hw_s.get("ipg_model") or ""
                )
                ipg_nm_html = (
                    html.escape(tr_text(ipg_nm))
                    if ipg_nm == "Percept™ IPG"
                    else escape_verbatim_html(ipg_nm)
                )
                ipg_disp = ipg_nm_html + (
                    f" ({escape_verbatim_html(ipg_mod)})" if ipg_mod else ""
                )
                ipg_loc = tr_text(
                    str(
                        cur_dev.get("ipg_location")
                        or hw_s.get("ipg_location")
                        or ""
                    )
                )
                ipg_sn = (
                    cur_dev.get("serial_number") or hw_s.get("ipg_sn") or ""
                )

                imp_dt = (
                    cur_dev.get("implant_date")
                    or pat_s.get("implant_date")
                    or ""
                )
                imp_dur = tr_text(str(pat_s.get("implant_duration") or ""))
                imp_val_str = (
                    html.escape(imp_dt)
                    + (
                        (
                            " <span class='dbs-sb-muted-paren'>("
                            f"{html.escape(imp_dur)}"
                            ")</span>"
                        )
                        if imp_dur
                        else ""
                    )
                    if imp_dt
                    else ""
                )

                raw_od_cnt = cur_dev.get("overdischarge_count")
                od_cnt = int(
                    raw_od_cnt
                    if raw_od_cnt is not None
                    else (hw_s.get("overdischarge_count") or 0)
                )
                od_row_html = (
                    _kv_html(
                        tr("sidebar.overdischarge", default="Overdischarge"),
                        (
                            "<span class='dbs-sb-pill dbs-sb-pill-amber'>"
                            f"{html.escape(tr_text(f'{int(od_cnt)} event(s)'))}"
                            "</span>"
                        ),
                    )
                    if od_cnt > 0
                    else ""
                )

                prev_ipgs_html = ""
                if has_multi_ipg:
                    prev_boxes = []
                    for p_dev in prev_devs:
                        p_nm = p_dev.get("ipg_name") or "IPG"
                        p_mod = p_dev.get("ipg_model") or ""
                        p_title = (
                            html.escape(p_nm)
                            if p_nm == "IPG"
                            else escape_verbatim_html(p_nm)
                        ) + (
                            f" ({escape_verbatim_html(p_mod)})" if p_mod else ""
                        )
                        p_sn = p_dev.get("serial_number") or "—"
                        p_imp = p_dev.get("implant_date") or ""
                        p_f0 = p_dev.get("first_date") or ""
                        p_f1 = p_dev.get("last_date") or ""
                        p_nf = int(p_dev.get("n_files") or 0)
                        p_span = (
                            f"{p_f0} → {p_f1}"
                            if (p_f0 and p_f1 and p_f0 != p_f1)
                            else (p_f0 or p_f1)
                        )
                        p_bpct = p_dev.get("battery_pct")
                        p_bmos = p_dev.get("battery_months")
                        p_bvolt = p_dev.get("battery_voltage")
                        if isinstance(p_bpct, (int, float)):
                            p_b_str = f"{int(round(p_bpct))}%" + (
                                f" ({p_bmos} mos est.)"
                                if isinstance(p_bmos, int) and p_bmos > 0
                                else ""
                            )
                        elif isinstance(p_bvolt, (int, float)):
                            p_b_str = f"{p_bvolt:.2f} V"
                        else:
                            p_b_str = ""
                        line2_bits = []
                        if p_imp:
                            line2_bits.append(f"Implanted {html.escape(p_imp)}")
                        if p_b_str:
                            line2_bits.append(
                                f"Last Batt: <b>{html.escape(p_b_str)}</b>"
                            )
                        line3_str = (
                            f"Files: {html.escape(p_span)} ({p_nf} JSON"
                            + ("s)" if p_nf != 1 else ")")
                            if p_span
                            else f"{p_nf} JSON file(s)"
                        )
                        prev_boxes.append(
                            (
                                "<div class='dbs-sb-prev-ipg-box'><div "
                                "class='dbs-sb-prev-ipg-row'><span "
                                "class='dbs-sb-prev-ipg-title'>"
                                f"{p_title}"
                                "</span><span class='dbs-sb-prev-ipg-sn'>SN "
                                f"{escape_verbatim_html(p_sn)}"
                                "</span></div>"
                            )
                            + (
                                (
                                    "<div class='dbs-sb-prev-ipg-line2'>"
                                    f"{' · '.join(line2_bits)}"
                                    "</div>"
                                )
                                if line2_bits
                                else ""
                            )
                            + (
                                "<div class='dbs-sb-prev-ipg-line3'>"
                                f"{line3_str}"
                                "</div></div>"
                            )
                        )
                    prev_hdr_lbl = html.escape(
                        tr_text("Previous IPG in Upload")
                        if len(prev_devs) == 1
                        else tr_text(
                            f"Previous IPGs in Upload ({len(prev_devs)})"
                        )
                    )
                    prev_ipgs_html = (
                        (
                            "<div class='dbs-sb-prev-ipg-section'><div "
                            "class='dbs-sb-prev-ipg-hdr'>"
                            f"{prev_hdr_lbl}"
                            "</div>"
                        )
                        + "".join(prev_boxes)
                        + "</div>"
                    )

                ipg_row_lbl = (
                    tr("sidebar.current_ipg", default="Current IPG")
                    if has_multi_ipg
                    else tr("sidebar.ipg_hardware", default="IPG Hardware")
                )
                card2_title = html.escape(
                    tr(
                        "sidebar.card_implant_battery",
                        default="Implant & Battery",
                    )
                )
                card2_html = (
                    (
                        "<div class='dbs-sb-card'><div class='dbs-sb-card-hdr'>"
                        f"<span class='dbs-sb-card-title'>{card2_title}</span>"
                        f"{batt_pill_html}"
                        "</div>"
                    )
                    + multi_ipg_banner_html
                    + batt_bar_html
                    + _kv_html(ipg_row_lbl, ipg_disp)
                    + _kv_html(
                        tr("sidebar.serial_number", default="Serial Number"),
                        escape_verbatim_html(ipg_sn),
                    )
                    + _kv_html(
                        tr("sidebar.implanted", default="Implanted"),
                        imp_val_str,
                    )
                    + _kv_html(
                        tr("sidebar.ipg_pocket", default="IPG Pocket"),
                        html.escape(ipg_loc),
                    )
                    + od_row_html
                    + prev_ipgs_html
                    + "</div>"
                )
                st.markdown(card2_html, unsafe_allow_html=True)

            # ── CARD 3: Implanted Lead Configuration (Left & Right Hemispheres)
            clean_leads_map = hw_s.get("leads") or {}
            if clean_leads_map:
                lead_boxes_html = []
                for h_key, l_val in clean_leads_map.items():
                    if not isinstance(l_val, dict):
                        continue
                    is_left = "left" in h_key.lower()
                    h_cls = (
                        "dbs-sb-hemi-left" if is_left else "dbs-sb-hemi-right"
                    )
                    h_title_cls = (
                        "dbs-sb-hemi-title--left"
                        if is_left
                        else "dbs-sb-hemi-title--right"
                    )
                    h_short = tr_text(
                        "Left"
                        if is_left
                        else ("Right" if "right" in h_key.lower() else h_key)
                    )
                    t_str = l_val.get("target") or "—"
                    # Strip any legacy '(0.5 mm)' suffix from model so Line 1
                    # never wraps differently on Left vs Right
                    m_raw_str = l_val.get("model") or "—"
                    m_str = (
                        m_raw_str.split(" (")[0].strip()
                        if " (" in m_raw_str
                        else m_raw_str
                    )
                    sp_str = l_val.get("spacing") or ""
                    if not sp_str and "(" in m_raw_str and "mm)" in m_raw_str:
                        sp_str = (
                            m_raw_str.split("(", 1)[1].split(")")[0].strip()
                        )
                    c_str = l_val.get("contacts") or "—"
                    tip_str = l_val.get("tip_offset") or ""
                    ori_str = l_val.get("orientation") or ""

                    port_lbl = html.escape(tr_text("Port:"))
                    sub_bits = [
                        f"{port_lbl} <b class='dbs-sb-lead-b'>"
                        f"{html.escape(c_str)}</b>"
                    ]
                    if tip_str:
                        tip_lbl = html.escape(tr_text("Tip:"))
                        sub_bits.append(
                            f"{tip_lbl} <b class='dbs-sb-lead-b'>"
                            f"{html.escape(tip_str)}</b>"
                        )
                    if sp_str:
                        sp_lbl = html.escape(tr_text("Spacing:"))
                        sub_bits.append(
                            f"{sp_lbl} <b class='dbs-sb-lead-b'>"
                            f"{html.escape(sp_str)}</b>"
                        )
                    if ori_str:
                        ori_lbl = html.escape(tr_text("Orient:"))
                        sub_bits.append(
                            f"{ori_lbl} <b class='dbs-sb-lead-b'>"
                            f"{html.escape(tr_text(ori_str))}</b>"
                        )

                    lead_boxes_html.append(
                        (
                            f"<div class='dbs-sb-hemi-box {h_cls}'><div "
                            "class='dbs-sb-hemi-hdr-row'>"
                            f"<span class='dbs-sb-hemi-title {h_title_cls}'>"
                            f"{html.escape(h_short)}"
                            " · "
                            f"{html.escape(t_str)}"
                            "</span><span class='dbs-sb-hemi-model'>"
                            f"{html.escape(m_str)}"
                            "</span></div><div class='dbs-sb-hemi-sub'>"
                            f"{' · '.join(sub_bits)}"
                            "</div></div>"
                        )
                    )
                if lead_boxes_html:
                    card3_title = html.escape(
                        tr("sidebar.card_leads", default="Implanted Leads")
                    )
                    card3_html = (
                        (
                            "<div class='dbs-sb-card'><div "
                            "class='dbs-sb-card-hdr'><span "
                            f"class='dbs-sb-card-title'>{card3_title}</span></"
                            "div>"
                        )
                        + "".join(lead_boxes_html)
                        + "</div>"
                    )
                    st.markdown(card3_html, unsafe_allow_html=True)

            # ── EXPANDER: Programmer & Technical Metadata
            prog_ver = hw_s.get("programmer_version") or ""
            prog_tz = hw_s.get("programmer_tz") or ""
            prog_utc = hw_s.get("programmer_utc") or ""
            if prog_ver or prog_tz or prog_utc:
                prog_title = tr(
                    "sidebar.programmer_info",
                    default="**Programmer & Technical Info**",
                )
                with st.expander(prog_title, expanded=False):
                    tech_bits = []
                    if prog_ver:
                        tech_bits.append(
                            f"**Clinician Programmer:** `v{prog_ver}`"
                        )
                    if prog_tz or prog_utc:
                        tz_disp = (
                            f"{prog_tz} ({prog_utc})".strip()
                            if prog_utc
                            else prog_tz
                        )
                        tech_bits.append(f"**Time Zone:** `{tz_disp}`")
                    st.markdown("  \n".join(tech_bits))

            # ── QUIET FOOTER: Language Switch & Colorblind-Safe Mode ──
            active_style = get_active_plot_style()
            if KEY_COLORBLIND_SAFE_TOGGLE not in st.session_state:
                st.session_state[KEY_COLORBLIND_SAFE_TOGGLE] = bool(
                    active_style.colorblind_safe
                )

            def _on_toggle_colorblind_mode() -> None:
                set_colorblind_safe_mode(
                    bool(
                        st.session_state.get(KEY_COLORBLIND_SAFE_TOGGLE, False)
                    )
                )

            st.markdown(
                "<div class='dbs-sb-a11y-divider'></div>",
                unsafe_allow_html=True,
            )
            render_ui_lang_switcher(location="sidebar")

            raw_dev_utc = str(
                hw_s.get("programmer_utc")
                or (dev_info or {}).get("Programmer UTC Offset")
                or ""
            ).strip()
            dev_off_min = parse_utc_offset_minutes(raw_dev_utc)
            tz_opts = ["auto", *(code for code, _ in DISPLAY_TIMEZONE_CATALOG)]
            if st.session_state.get(KEY_DISPLAY_TZ_MODE) not in tz_opts:
                st.session_state[KEY_DISPLAY_TZ_MODE] = "auto"

            def _fmt_tz_opt(
                code: str, dev_min: int | None = dev_off_min
            ) -> str:
                if code == "auto":
                    if dev_min is not None:
                        return tr_text(
                            f"Auto (Device {format_utc_badge(dev_min)})"
                        )
                    return tr_text("Auto (UTC — Offset Unavailable)")
                return tr_text(DISPLAY_TIMEZONE_LABEL_MAP.get(code, code))

            sel_tz_mode = st.selectbox(
                tr(
                    "sidebar.display_tz_label",
                    default=":material/schedule: Display Time Zone",
                ),
                options=tz_opts,
                format_func=_fmt_tz_opt,
                key=KEY_DISPLAY_TZ_MODE,
                help=tr(
                    "sidebar.display_tz_help",
                    default=(
                        "Converts UTC device timestamps across Timeline, "
                        "Circadian Heatmap, Day/Night Residency, and "
                        "recording tables into local patient wall-clock time. "
                        "Raw JSON exports always remain canonical UTC."
                    ),
                ),
            )
            eff_tz_min, eff_tz_badge, eff_tz_src = resolve_display_timezone(
                sel_tz_mode, raw_dev_utc
            )
            st.session_state[KEY_DISPLAY_TZ_OFFSET_MIN] = eff_tz_min
            st.session_state[KEY_DISPLAY_TZ_LABEL] = eff_tz_badge
            st.session_state[KEY_DISPLAY_TZ_SOURCE] = eff_tz_src
            if eff_tz_src == "fallback_utc":
                st.caption(
                    tr_text(
                        ":material/info: Device UTC offset missing or "
                        "redacted — using UTC. Select patient city/offset "
                        "above if needed."
                    )
                )

            cb_enabled = st.toggle(
                tr(
                    "sidebar.colorblind_toggle",
                    default=":material/contrast: Colorblind-Safe Mode",
                ),
                key=KEY_COLORBLIND_SAFE_TOGGLE,
                on_change=_on_toggle_colorblind_mode,
                help=tr(
                    "sidebar.colorblind_help",
                    default=(
                        "Switches 2D spectral and circadian heatmaps to "
                        "Cividis and remaps red/green clinical accents to "
                        "Okabe-Ito color-vision-safe tokens (deuteranopia & "
                        "protanopia safe)."
                    ),
                ),
            )
            if bool(cb_enabled) != bool(active_style.colorblind_safe):
                set_colorblind_safe_mode(bool(cb_enabled))

            live_snap = st.session_state.get("_dbs_live_client_snapshot")
            if not isinstance(live_snap, dict):
                live_snap = FlightRecorder(
                    st.session_state
                ).build_client_live_snapshot()
            snap_attr = html.escape(
                json.dumps(live_snap, default=str), quote=True
            )
            trace_btn_lbl = html.escape(
                tr(
                    "sidebar.export_live_trace",
                    default="Export Live Activity Trace (.json)",
                )
            )
            trace_btn_tip = html.escape(
                tr(
                    "sidebar.export_live_trace_help",
                    default=(
                        "Instantly exports anonymized UI steps, active DSP "
                        "stage timings, and watchdog stack traces in the "
                        "browser — works even while Python is busy computing."
                    ),
                ),
                quote=True,
            )
            st.markdown(
                "<a href='#dbs-export-live-trace' role='button' "
                "class='dbs-live-trace-export-btn' data-dbs-export-trace='1' "
                f"title='{trace_btn_tip}'>&#8681; {trace_btn_lbl}</a>"
                "<div class='dbs-live-flight-payload' "
                f"data-dbs-flight-payload='{snap_attr}'></div>",
                unsafe_allow_html=True,
            )

    def populate_sidebar_subnav(
        self,
        selected_data: list,
        rendered_subanchors: dict[str, list[tuple]],
    ) -> None:
        """
        Populate dynamic indented sub-section jump links and per-subsection
        remove buttons under active modalities in both Single-Modality and
        Stack-Modalities sidebar modes.
        """
        slots_info = self._sidebar_subnav_slots
        if not isinstance(slots_info, dict) or not rendered_subanchors:
            return
        jump_lbl = html.escape(tr("sidebar.jump_btn", default="Jump ↵"))
        rm_sub_lbl = tr(
            "sidebar.remove_subsection",
            default="Hide or close sub-section",
        )
        short_labels = slots_info.get("short_labels") or {}

        def _remove_subpanel_item(remove_spec: tuple | None) -> None:
            if not isinstance(remove_spec, tuple) or len(remove_spec) < 3:
                return
            kind = str(remove_spec[0])
            state_key = str(remove_spec[1])
            payload = remove_spec[2]
            if kind == "multi":
                aliases = (
                    set(payload)
                    if isinstance(payload, (tuple, list, set))
                    else {str(payload)}
                )
                cur_vals = list(st.session_state.get(state_key) or [])
                st.session_state[state_key] = [
                    v for v in cur_vals if v not in aliases
                ]
            elif kind == "hide_inspector":
                st.session_state[state_key] = bool(payload)

        def _render_sublist_into_slot(
            mod_slug: str, sub_items: list[tuple]
        ) -> None:
            with st.container(key=f"_sb_sublist_box_{mod_slug}"):
                for sub_entry in sub_items:
                    i18n_key = str(sub_entry[0])
                    default_lbl = str(sub_entry[1])
                    anc_id = str(sub_entry[2])
                    remove_spec = sub_entry[3] if len(sub_entry) >= 4 else None
                    lbl_raw = tr(i18n_key, default=default_lbl)
                    lbl_txt = html.escape(lbl_raw)
                    full_sub_raw = lbl_raw
                    if isinstance(remove_spec, tuple) and len(remove_spec) >= 3:
                        rm_kind = str(remove_spec[0])
                        rm_payload = remove_spec[2]
                        if (
                            rm_kind == "multi"
                            and isinstance(rm_payload, (tuple, list))
                            and rm_payload
                        ):
                            full_sub_raw = tr_text(str(rm_payload[-1]))
                        elif rm_kind == "hide_inspector":
                            full_sub_raw = tr_text(
                                "Signal & Spectrum Inspector"
                            )
                    full_sub_esc = html.escape(full_sub_raw, quote=True)
                    anc_esc = html.escape(anc_id)
                    anc_safe = (
                        re.sub(r"[^a-zA-Z0-9_-]+", "-", anc_id).strip("-")
                        or "sub"
                    )
                    with st.container(key=f"_sb_sub_row_{anc_safe}"):
                        if remove_spec is not None:
                            sc_lnk, sc_rm = st.columns(
                                [0.85, 0.15],
                                gap="small",
                                vertical_alignment="center",
                            )
                            with sc_lnk:
                                st.markdown(
                                    "<a class='dbs-stack-sublink' "
                                    f"href='#{anc_esc}' "
                                    f"data-dbs-w-tip='{full_sub_esc}' "
                                    f"title='{full_sub_esc}'>"
                                    "<span class='dbs-stack-sublink-lbl'>"
                                    f"{lbl_txt}</span>"
                                    "<span class='dbs-stack-sublink-jump'>"
                                    f"{jump_lbl}</span></a>",
                                    unsafe_allow_html=True,
                                )
                            with sc_rm:
                                st.button(
                                    "",
                                    icon=":material/close:",
                                    key=f"_sb_sub_rm_{anc_safe}",
                                    help=f"{rm_sub_lbl}: {full_sub_raw}",
                                    on_click=_remove_subpanel_item,
                                    args=(remove_spec,),
                                )
                        else:
                            st.markdown(
                                "<a class='dbs-stack-sublink' "
                                f"href='#{anc_esc}' "
                                f"data-dbs-w-tip='{full_sub_esc}' "
                                f"title='{full_sub_esc}'>"
                                "<span class='dbs-stack-sublink-lbl'>"
                                f"{lbl_txt}</span>"
                                "<span class='dbs-stack-sublink-jump'>"
                                f"{jump_lbl}</span></a>",
                                unsafe_allow_html=True,
                            )

        if slots_info.get("is_stack"):
            stack_slots = slots_info.get("stack_slots") or {}
            for mod_name in selected_data or []:
                sub_items = rendered_subanchors.get(mod_name) or []
                slot = stack_slots.get(mod_name)
                if slot is not None and sub_items:
                    slug_m = (
                        re.sub(
                            r"[^a-z0-9]+", "-", str(mod_name).strip().lower()
                        ).strip("-")
                        or "section"
                    )
                    with slot.container():
                        _render_sublist_into_slot(slug_m, sub_items)
        else:
            single_slot = slots_info.get("single_slot")
            if single_slot is None or not selected_data:
                return
            active_mod = selected_data[0]
            sub_items = rendered_subanchors.get(active_mod) or []
            if not sub_items:
                return
            on_page_hdr = html.escape(
                tr("sidebar.on_this_page", default="On This Page")
            )
            jump_rm_hdr = html.escape(
                tr("sidebar.jump_or_remove", default="Jump · Remove")
            )
            short_raw = tr_text(short_labels.get(active_mod, str(active_mod)))
            short_nm = html.escape(short_raw)
            full_active_nm = html.escape(tr_text(str(active_mod)), quote=True)
            slug_m = (
                re.sub(
                    r"[^a-z0-9]+", "-", str(active_mod).strip().lower()
                ).strip("-")
                or "section"
            )
            mod_anc = f"dbs-mod-{slug_m}"
            with single_slot.container(key="_sb_single_page_box"):
                st.markdown(
                    "<div class='dbs-stack-outline-hdr'>"
                    f"<span>{on_page_hdr}</span>"
                    f"<span>{jump_rm_hdr}</span></div>"
                    f"<a class='dbs-stack-outline-link' href='#{mod_anc}' "
                    f"data-dbs-w-tip='{full_active_nm}' "
                    f"title='{full_active_nm}'>"
                    f"<span class='dbs-stack-outline-lbl'>{short_nm}</span>"
                    f"<span class='dbs-stack-outline-jump'>{jump_lbl}"
                    "</span></a>",
                    unsafe_allow_html=True,
                )
                _render_sublist_into_slot(slug_m, sub_items)

    @staticmethod
    def _zone_palette(
        zone: str,
        is_stim: bool = False,
        colorblind_safe: bool = False,
        short_ohm_threshold: int = 250,
    ) -> dict[str, str]:
        """Return clinical tonal color tokens for an impedance zone."""
        short_thr = int(short_ohm_threshold or 250)
        if zone == "nominal":
            if colorblind_safe:
                return {
                    "surface_hex": "#E0F2FE" if is_stim else "#E2E8F0",
                    "stroke_col": "#0072B2" if is_stim else "#64748B",
                    "stroke_w": "2.2" if is_stim else "1.4",
                    "txt_col": "#0369A1" if is_stim else "#1E293B",
                    "bar_hex": "#0072B2" if is_stim else "#56B4E9",
                    "badge_cls": "imp-badge--nominal",
                    "zone_badge": f"Nominal · {short_thr}–3kΩ",
                }
            return {
                "surface_hex": "#ECFDF5" if is_stim else "#E2E8F0",
                "stroke_col": "#059669" if is_stim else "#64748B",
                "stroke_w": "2.2" if is_stim else "1.4",
                "txt_col": "#065F46" if is_stim else "#1E293B",
                "bar_hex": "#059669" if is_stim else "#3B82F6",
                "badge_cls": "imp-badge--nominal",
                "zone_badge": f"Nominal · {short_thr}–3kΩ",
            }
        if zone == "elevated":
            return {
                "surface_hex": "#FDE68A",
                "stroke_col": "#CA8A04" if colorblind_safe else "#D97706",
                "stroke_w": "2.1",
                "txt_col": "#713F12" if colorblind_safe else "#78350F",
                "bar_hex": "#E69F00" if colorblind_safe else "#D97706",
                "badge_cls": "imp-badge--elevated",
                "zone_badge": "Elevated Watch · 3–4kΩ",
            }
        if zone in ("short", "high"):
            lbl = (
                f"Short Circuit (<{short_thr} Ω)"
                if zone == "short"
                else "High / Open (>4kΩ)"
            )
            if colorblind_safe:
                return {
                    "surface_hex": "#D55E00",
                    "stroke_col": "#9A3412",
                    "stroke_w": "2.5",
                    "txt_col": "#FFFFFF",
                    "bar_hex": "#D55E00",
                    "badge_cls": "imp-badge--critical-cvd",
                    "zone_badge": lbl,
                }
            return {
                "surface_hex": "#E11D48",
                "stroke_col": "#881337",
                "stroke_w": "2.5",
                "txt_col": "#FFFFFF",
                "bar_hex": "#E11D48",
                "badge_cls": "imp-badge--critical",
                "zone_badge": lbl,
            }
        return {
            "surface_hex": "#F1F5F9",
            "stroke_col": "#94A3B8",
            "stroke_w": "1.3",
            "txt_col": "#64748B",
            "bar_hex": "#94A3B8",
            "badge_cls": "imp-badge--missing",
            "zone_badge": "Untested",
        }

    @staticmethod
    def _fmt_ohm_compact(ohm: float | None) -> str:
        """Format impedance compactly inside canonical 3D SVG contact nodes."""
        if ohm is None or not np.isfinite(float(ohm)):
            return "—"
        val = float(ohm)
        if val >= 10000.0:
            return ">10k"
        if val >= 1000.0:
            return f"{val / 1000.0:.1f}k"
        return f"{val:.0f}Ω"

    @staticmethod
    def _canonical_contact_level_label(raw_lbl: str) -> str:
        """Map Percept port 8-11 contact labels to physical 0-3 levels."""
        cleaned = (
            # pylint: disable-next=protected-access
            DeviceLeadProcessorMixin._normalize_electrode_label(
                str(raw_lbl)
            ).strip()
        )
        m = re.match(r"^(\d+)([A-Za-z]?)$", cleaned)
        if not m:
            return cleaned
        r_idx = int(m.group(1))
        if 8 <= r_idx <= 15:
            r_idx -= 8
        return f"{r_idx}{m.group(2).upper()}"

    @classmethod
    def _build_impedance_workbench_html(
        cls,
        hemi: str,
        hemi_info: dict,
        key_prefix: str = "imp",
        colorblind_safe: bool | None = None,
    ) -> str:
        """Build canonical MCR-style 3D Lead + Axial Cross-Section Workbench."""
        cb_safe = (
            is_colorblind_safe_active()
            if colorblind_safe is None
            else bool(colorblind_safe)
        )
        contacts = hemi_info.get("contacts") or []
        slot_map = {str(c.get("slot") or "").upper(): c for c in contacts}
        is_dir = bool(hemi_info.get("is_directional")) or any(
            s in slot_map for s in ("1A", "1B", "1C", "2A", "2B", "2C")
        )
        tip_off = int(hemi_info.get("tip_offset") or 0)
        d_mm = float(hemi_info.get("d_mm") or 2.0)
        lead_model = tr_text(
            str(
                hemi_info.get("lead_model")
                or (
                    "SenSight B33005 (1-3-3-1)"
                    if is_dir
                    else "4-Ring Omnidirectional"
                )
            )
        )
        target_nuc = str(hemi_info.get("target") or "").strip()
        target_part = f" {html.escape(target_nuc)}" if target_nuc else ""
        port_lbl = tr_text(
            str(
                hemi_info.get("ins_port_label")
                or ("Port 8–11" if tip_off == 8 else "Port 0–3")
            )
        )

        digest = hashlib.sha256(
            f"{key_prefix}_{hemi}_{len(contacts)}".encode("utf-8"),
            usedforsecurity=False,
        ).hexdigest()[:10]
        dom_id = f"imp_wb_{digest}"

        def _hemi_slot_lbl(slot_s: str) -> str:
            return slot_s.strip().upper()

        all_tpl_cids = (
            ("3", "2B", "2A", "2C", "1B", "1A", "1C", "0")
            if is_dir
            else ("3", "2", "1", "0")
        )
        pill_order_cids = (
            ("0", "1A", "1B", "1C", "2A", "2B", "2C", "3")
            if is_dir
            else ("0", "1", "2", "3")
        )

        parsed_sthr = DeviceLeadProcessorMixin.parse_finite_ohm(
            hemi_info.get("short_ohm_threshold")
        )
        short_thr = (
            int(parsed_sthr)
            if np.isfinite(parsed_sthr) and int(parsed_sthr) > 0
            else 250
        )
        valid_ohms = [
            o_f
            for c in contacts
            for o_f in (
                DeviceLeadProcessorMixin.parse_finite_ohm(c.get("ohm")),
            )
            if np.isfinite(o_f)
        ]
        scale_max = max(4500.0, (max(valid_ohms) * 1.12) if valid_ohms else 0.0)
        nom_left_pct = min(95.0, max(0.0, 100.0 * float(short_thr) / scale_max))
        nom_width_pct = min(
            100.0 - nom_left_pct,
            max(0.0, 100.0 * (3000.0 - float(short_thr)) / scale_max),
        )

        js_contacts: dict[str, dict] = {}
        for cid in all_tpl_cids:
            c_obj = slot_map.get(cid)
            h_lbl = _hemi_slot_lbl(cid)
            raw_hemi = (
                str(c_obj.get("hemi_label") or "").strip() if c_obj else ""
            )
            port_tag = (
                f" ({port_lbl}: #{raw_hemi})"
                if (raw_hemi and raw_hemi != h_lbl)
                else ""
            )
            zone = str(c_obj.get("zone") or "missing") if c_obj else "missing"
            is_stim = bool(c_obj.get("is_stim_cathode")) if c_obj else False
            pal = cls._zone_palette(
                zone,
                is_stim=is_stim,
                colorblind_safe=cb_safe,
                short_ohm_threshold=short_thr,
            )
            ohm_val = c_obj.get("ohm") if c_obj else None
            ohm_f = DeviceLeadProcessorMixin.parse_finite_ohm(ohm_val)
            is_meas = bool(np.isfinite(ohm_f))
            ohm_num = ohm_f if is_meas else 0.0
            ohm_compact = cls._fmt_ohm_compact(ohm_num if is_meas else None)
            ohm_full = f"{ohm_num:,.0f} Ω" if is_meas else tr_text("Untested")
            dv1 = c_obj.get("delta_vs_v1") if c_obj else None
            dv1_f = DeviceLeadProcessorMixin.parse_finite_ohm(dv1)
            if np.isfinite(dv1_f):
                if abs(dv1_f) < 1.0:
                    delta_str = "0 Ω (Baseline / Stable)"
                else:
                    delta_str = f"{dv1_f:+,.0f} Ω vs. Visit 1"
            else:
                delta_str = "Baseline / Single Visit"

            svg_lbl = (
                f"! {h_lbl}" if zone in ("short", "high", "elevated") else h_lbl
            )
            bar_pct = (
                min(100.0, max(2.0, 100.0 * ohm_num / scale_max))
                if is_meas
                else 0.0
            )
            js_contacts[cid] = {
                "cid": cid,
                "hemi_label": h_lbl,
                "svg_label": svg_lbl,
                "is_measured": is_meas,
                "zone": zone,
                "ohm_val": ohm_num if is_meas else 0.0,
                "ohm_compact": ohm_compact,
                "ohm_full": ohm_full,
                "bar_pct": round(bar_pct, 1),
                "bar_hex": pal["bar_hex"],
                "surface_hex": pal["surface_hex"],
                "stroke_col": pal["stroke_col"],
                "stroke_w": pal["stroke_w"],
                "txt_col": pal["txt_col"],
                "badge_cls": pal["badge_cls"],
                "zone_badge": tr_text(str(pal["zone_badge"])),
                "subtitle_str": tr_text(
                    f"{hemi} Lead · Monopolar Case (+) vs. "
                    f"Contact {h_lbl} (−){port_tag}"
                ),
                "delta_str": tr_text(str(delta_str)),
                "bipolar_str": tr_text(
                    str(
                        (c_obj or {}).get("bipolar_summary")
                        or "No bipolar pairs recorded"
                    )
                ),
                "therapy_str": tr_text(
                    str((c_obj or {}).get("therapy_role") or "Passive")
                ),
                "is_stim": is_stim,
            }

        # Default focus: critical -> elevated -> active [STIM] -> max Ohm
        measured_cids = [
            c for c in pill_order_cids if js_contacts[c]["is_measured"]
        ]
        crit_cids = [
            c
            for c in measured_cids
            if js_contacts[c]["zone"] in ("short", "high")
        ]
        elev_cids = [
            c for c in measured_cids if js_contacts[c]["zone"] == "elevated"
        ]
        stim_cids = [c for c in measured_cids if js_contacts[c]["is_stim"]]
        if crit_cids:
            default_cid = crit_cids[0]
        elif elev_cids:
            default_cid = elev_cids[0]
        elif stim_cids:
            default_cid = stim_cids[0]
        elif measured_cids:
            default_cid = max(
                measured_cids, key=lambda k: js_contacts[k]["ohm_val"]
            )
        else:
            default_cid = pill_order_cids[0]

        levels_cfg = {}
        stim_levels_cfg: dict[str, dict | None] = {}
        active_cathodes = hemi_info.get("active_contacts") or {}
        anode_contacts = hemi_info.get("anode_contacts") or {}
        for lvl_i in (0, 1, 2, 3):
            lvl_s = str(lvl_i)
            lvl_h = _hemi_slot_lbl(lvl_s)
            prefix_w = "Level" if is_dir else "Ring"
            levels_cfg[lvl_s] = {
                "label": tr_text(f"{prefix_w} {lvl_h}"),
                "mm": f"{lvl_i * d_mm:.1f} mm",
            }
            lvl_slots = (
                [f"{lvl_i}A", f"{lvl_i}B", f"{lvl_i}C"]
                if (is_dir and lvl_i in (1, 2))
                else [lvl_s]
            )
            cath_hits = [
                _hemi_slot_lbl(s) for s in lvl_slots if s in active_cathodes
            ]
            anode_hits = [
                _hemi_slot_lbl(s) for s in lvl_slots if s in anode_contacts
            ]
            if cath_hits:
                grp_s = (
                    f"{lvl_h}A–C"
                    if len(cath_hits) == 3
                    else "·".join(cath_hits)
                )
                st_txt = tr_text(f"{grp_s} · Stim −")
                stim_levels_cfg[lvl_s] = {
                    "text": st_txt,
                    "box_w": round(max(78.0, len(st_txt) * 5.8 + 10.0), 1),
                }
            elif anode_hits:
                grp_s = (
                    f"{lvl_h}A–C"
                    if len(anode_hits) == 3
                    else "·".join(anode_hits)
                )
                st_txt = tr_text(f"{grp_s} · Anode +")
                stim_levels_cfg[lvl_s] = {
                    "text": st_txt,
                    "box_w": round(max(80.0, len(st_txt) * 5.8 + 10.0), 1),
                }
            else:
                stim_levels_cfg[lvl_s] = None

        passive_labels = {
            c: {
                "hemi_label": _hemi_slot_lbl(c),
                "sub_label": tr_text("Untested"),
                "metal_grad": f"url(#{dom_id}_metalGrad)",
            }
            for c in all_tpl_cids
        }
        scene_cfg = {
            "colorblind_safe": cb_safe,
            "levels": levels_cfg,
            "stim_levels": stim_levels_cfg,
            "passive_labels": passive_labels,
            "wheel_titles": {
                "2": tr_text(
                    f"Level {_hemi_slot_lbl('2')} Axial Cross-Section"
                ),
                "1": tr_text(
                    f"Level {_hemi_slot_lbl('1')} Axial Cross-Section"
                ),
            },
            "i18n": {
                "contact_prefix": f"{tr_text('Contact')} ",
                "leg_nom": tr_text(f"Nominal ({short_thr}–3kΩ)"),
                "leg_elev": tr_text("Elevated (3–4kΩ)"),
                "leg_crit": tr_text("Short / High (>4kΩ)"),
            },
        }

        svg_fname = (
            "lead_1_3_3_1_directional.svg" if is_dir else "lead_4_ring_omni.svg"
        )
        svg_tpl = load_asset_text(f"leads/{svg_fname}")
        svg_markup = tr_html_fragment(
            svg_tpl.replace("tpl_shaftGrad", f"{dom_id}_shaftGrad")
            .replace("tpl_metalGrad", f"{dom_id}_metalGrad")
            .replace("tpl_cylSheen", f"{dom_id}_cylSheen")
            .replace("tpl_vecArrow", f"{dom_id}_vecArrow")
        )

        svg_json_str = json.dumps(svg_markup).replace("<", "\\u003c")
        contacts_json_str = json.dumps(js_contacts).replace("<", "\\u003c")
        scene_json_str = json.dumps(scene_cfg).replace("<", "\\u003c")

        script_body = (
            load_asset_text("js/impedance_workbench.js")
            .strip()
            .replace("{{DOM_ID}}", dom_id)
            .replace("{{DEFAULT_CID}}", default_cid)
            .replace("{{CONTACTS_JSON}}", contacts_json_str)
            .replace("{{SCENE_JSON}}", scene_json_str)
            .replace("{{SVG_JSON}}", svg_json_str)
        )
        if "<" in script_body:
            raise ValueError(
                "Script body must not contain '<' so DOMPurify SAFE_FOR_XML "
                "never strips the script element"
            )

        mcr_css = (
            load_asset_text("styles/mcr_workbench.css")
            .strip()
            .replace("{{DOM_ID}}", dom_id)
        )

        pill_buttons_html = "".join(
            (
                '<button type="button" class="mcr-contact-node mcr-pill'
                f"{' mcr-active' if c == default_cid else ''}"
                f'" data-contact="{c}">'
                f"{html.escape(js_contacts[c]['hemi_label'])} · "
                f"{html.escape(js_contacts[c]['ohm_compact'])}</button>"
            )
            for c in pill_order_cids
        )

        ui_frags = load_html_fragments("templates/ui_components.html")
        gauge_rows_html = "".join(
            render_html_template(
                ui_frags["imp_gauge_row"],
                active_cls=" mcr-active" if c == default_cid else "",
                cid=str(c),
                hemi_lbl_esc=html.escape(js_contacts[c]["hemi_label"]),
                nom_left_pct=f"{nom_left_pct:.1f}",
                nom_width_pct=f"{nom_width_pct:.1f}",
                bar_pct=f"{js_contacts[c]['bar_pct']:.1f}",
                bar_hex=str(js_contacts[c]["bar_hex"]),
                ohm_full_esc=html.escape(js_contacts[c]["ohm_full"]),
            )
            for c in all_tpl_cids
        )

        d0 = js_contacts[default_cid]
        orient_hdr = tr_text(
            "3D Cylindrical Lead & Axial Orientation"
            if is_dir
            else "3D Cylindrical Lead & Omnidirectional Ring Field"
        )
        imp_tip_esc = html.escape(
            tr_text(
                "Monopolar impedance measured between IPG Case (+) and this "
                "physical lead contact (−). Nominal Percept operating window: "
                f"{short_thr}–3,000 Ω."
            ),
            quote=True,
        )
        dashed_band_esc = html.escape(
            tr_text(f"Dashed band: {short_thr}–3,000 Ω nominal")
        )
        imp_tpl = load_asset_text("templates/impedance_workbench.html").strip()
        return (
            "\n"
            + render_html_template(
                imp_tpl,
                mcr_css=mcr_css,
                dom_id=dom_id,
                hemi_esc=html.escape(tr_text(hemi)),
                target_part=target_part,
                orient_hdr_esc=html.escape(orient_hdr),
                lead_model_esc=html.escape(lead_model),
                port_lbl_esc=html.escape(port_lbl),
                pill_buttons_html=pill_buttons_html,
                d0_hemi_esc=html.escape(d0["hemi_label"]),
                d0_sub_esc=html.escape(d0["subtitle_str"]),
                d0_badge_cls=str(d0["badge_cls"]),
                d0_badge_esc=html.escape(d0["zone_badge"]),
                d0_ohm_esc=html.escape(d0["ohm_full"]),
                d0_delta_esc=html.escape(d0["delta_str"]),
                d0_bipolar_esc=html.escape(d0["bipolar_str"]),
                d0_therapy_esc=html.escape(d0["therapy_str"]),
                imp_tip_esc=imp_tip_esc,
                dashed_band_esc=dashed_band_esc,
                gauge_rows_html=gauge_rows_html,
                script_body=script_body,
            )
            + "\n"
        )

    @classmethod
    def _fallback_triage_from_matrices(
        cls, matrix_data: dict, raw_status: str
    ) -> dict:
        """Synthesize clinical triage when legacy matrix-only dict is passed."""
        flat = []
        for k_mat, df_mat in (matrix_data or {}).items():
            if not isinstance(df_mat, pd.DataFrame) or "_" not in str(k_mat):
                continue
            hemi, imp_t = str(k_mat).split("_", maxsplit=1)
            for row_lbl in df_mat.index:
                for col_lbl in df_mat.columns:
                    val = df_mat.loc[row_lbl, col_lbl]
                    # pylint: disable-next=protected-access
                    f_val = DeviceLeadProcessorMixin._parse_finite_ohm(val)
                    if np.isfinite(f_val):
                        flat.append(
                            {
                                "Hemisphere": hemi,
                                "Type": imp_t,
                                "Electrode1": str(col_lbl),
                                "Electrode2": str(row_lbl),
                                "ResultValue": float(f_val),
                            }
                        )
        # pylint: disable-next=protected-access
        return DeviceLeadProcessorMixin._build_visit_clinical_triage(
            flat, raw_status=raw_status
        )

    def display_impedance_matrix_heatmaps(
        self, impedance_info: dict, title="Impedance Matrix Heatmaps"
    ):
        """Render the DBS Lead Impedance Hardware Inspector."""
        if not isinstance(impedance_info, Mapping):
            st.warning("No impedance matrix data to display.")
            return
        visits = impedance_info.get("visits", [])
        longitudinal_rows = impedance_info.get("longitudinal_rows", [])

        imp_tz_m = sanitize_utc_offset_minutes(
            st.session_state.get(KEY_DISPLAY_TZ_OFFSET_MIN, 0)
        )
        selected_visit = None
        if isinstance(visits, list) and len(visits) > 1:
            visit_labels = []
            for idx, v in enumerate(visits):
                v_dt_raw = str(v.get("SessionDate") or "").strip()
                v_dt_disp = (
                    shift_iso_timestamp_str(v_dt_raw, offset_minutes=imp_tz_m)[
                        :16
                    ]
                    if (v_dt_raw and "T" in v_dt_raw)
                    else v_dt_raw
                )
                lbl = v.get("label")
                if lbl:
                    if v_dt_raw and v_dt_disp and imp_tz_m != 0:
                        utc_short = v_dt_raw.replace("T", " ").replace(
                            ".000Z", "Z"
                        )
                        lbl = (
                            str(lbl)
                            .replace(utc_short, v_dt_disp)
                            .replace(v_dt_raw, v_dt_disp)
                        )
                else:
                    v_tr = v.get("clinical_triage") or {}
                    st_lbl = v_tr.get("badge_label") or "Nominal"
                    lbl = (
                        f"Visit #{v.get('visit_idx', idx + 1)}: "
                        f"{v_dt_disp or 'Session'} — {st_lbl}"
                    )
                visit_labels.append(lbl)
            sel_lbl = st.selectbox(
                "Select Clinical Visit for Lead Impedance Inspection:",
                options=visit_labels,
                index=len(visit_labels) - 1,
                key="impedance_visit_selector",
            )
            sel_idx = (
                visit_labels.index(sel_lbl)
                if sel_lbl in visit_labels
                else (len(visit_labels) - 1)
            )
            selected_visit = visits[sel_idx]
        elif isinstance(visits, list) and len(visits) == 1:
            selected_visit = visits[0]

        if selected_visit is not None:
            matrix_data = selected_visit.get("matrix_data", {})
            imp_status = str(selected_visit.get("ImpedanceStatus", "") or "")
            test_current = selected_visit.get("TestCurrentMA", "")
            sess_dt = selected_visit.get("SessionDate") or ""
            src_f = selected_visit.get("SourceFile") or ""
            triage = selected_visit.get("clinical_triage")
        else:
            matrix_data = impedance_info.get("matrix_data", {})
            imp_status = str(impedance_info.get("ImpedanceStatus", "") or "")
            test_current = impedance_info.get("TestCurrentMA", "")
            sess_dt = ""
            src_f = ""
            triage = impedance_info.get("clinical_triage")

        has_matrix = bool(matrix_data and len(matrix_data) > 0)
        if not has_matrix and not isinstance(triage, dict):
            st.warning("No impedance matrix data to display.")
            return

        if not isinstance(triage, dict):
            triage = self._fallback_triage_from_matrices(
                matrix_data, imp_status
            )

        sev = str(triage.get("severity") or "nominal")
        tone = (
            "rose"
            if sev == "critical"
            else ("amber" if sev == "elevated" else "emerald")
        )
        badge_lbl = html.escape(
            str(triage.get("badge_label") or "All Contacts Nominal")
        )
        fw_lbl = html.escape(str(triage.get("firmware_flag") or "Nominal"))
        curr_disp = (
            f"{test_current} mA" if test_current not in (None, "") else "—"
        )
        if sess_dt:
            s_raw_imp = str(sess_dt)
            sess_short = (
                shift_iso_timestamp_str(s_raw_imp, offset_minutes=imp_tz_m)[:16]
                if "T" in s_raw_imp
                else s_raw_imp.replace(".000Z", "Z")[:16]
            )
        else:
            sess_short = "Current Session"

        def _hemi_kpi_bits(h_name: str) -> tuple[str, str, str]:
            hi = (triage.get("hemispheres") or {}).get(h_name) or {}
            mn_o, mx_o = hi.get("min_ohm"), hi.get("max_ohm")
            if mn_o is None or mx_o is None:
                return ("—", "No contacts", "slate")
            rng_s = f"{mn_o:,.0f} – {mx_o:,.0f} Ω"
            if hi.get("n_critical", 0) > 0:
                return (rng_s, f"{hi['n_critical']} Flagged", "rose")
            if hi.get("n_elevated", 0) > 0:
                return (rng_s, f"{hi['n_elevated']} Elevated", "amber")
            n_tot = int(hi.get("n_total") or 0)
            n_nom = int(hi.get("n_nominal") or 0)
            return (rng_s, f"{n_nom}/{n_tot} Nominal", "emerald")

        l_rng, l_bdg, l_tone = _hemi_kpi_bits("Left")
        r_rng, r_bdg, r_tone = _hemi_kpi_bits("Right")
        raw_lm_imp = impedance_info.get("lead_metadata")
        lm_imp_vals = (
            raw_lm_imp.values() if isinstance(raw_lm_imp, dict) else ()
        )
        short_thr_cands = [
            int(f_v)
            for v in (
                triage.get("short_ohm_threshold"),
                *(
                    h_d.get("short_ohm_threshold")
                    for h_d in (triage.get("hemispheres") or {}).values()
                    if isinstance(h_d, dict)
                ),
                *(
                    lm.get("short_ohm_threshold")
                    for lm in lm_imp_vals
                    if isinstance(lm, dict)
                ),
            )
            for f_v in (DeviceLeadProcessorMixin.parse_finite_ohm(v),)
            if np.isfinite(f_v) and int(f_v) > 0
        ]
        kpi_short_thr = max(short_thr_cands, default=250)

        kpi_html = render_html_template(
            load_html_fragments("templates/ui_components.html")["imp_kpi_grid"],
            tone=tone,
            fw_lbl=fw_lbl,
            badge_lbl=badge_lbl,
            nom_range_esc=html.escape(
                tr_text(f"Nominal range: {kpi_short_thr} – 3,000 Ω")
            ),
            curr_disp_esc=html.escape(curr_disp),
            sess_short_esc=html.escape(sess_short),
            l_tone=l_tone,
            l_bdg_esc=html.escape(l_bdg),
            l_rng_esc=html.escape(l_rng),
            r_tone=r_tone,
            r_bdg_esc=html.escape(r_bdg),
            r_rng_esc=html.escape(r_rng),
        )
        st.markdown(kpi_html, unsafe_allow_html=True)

        note_raw = str(triage.get("summary_note") or "")
        note_txt = html.escape(tr_text(note_raw)) if note_raw else ""
        if note_txt:
            triage_hdr = html.escape(tr_text("Clinical Triage Summary:"))
            src_part = (
                f" · {html.escape(tr_text('Source:'))} {html.escape(src_f)}"
                if src_f
                else ""
            )
            st.markdown(
                f"<div class='dbs-imp-banner dbs-imp-banner--{tone}'>"
                f"<strong>{triage_hdr}</strong> {note_txt}"
                f"{src_part}"
                "</div>",
                unsafe_allow_html=True,
            )

        if not has_matrix:
            st.warning("No impedance matrix data to display.")
            return

        has_longitudinal = bool(
            longitudinal_rows and isinstance(visits, list) and len(visits) > 1
        )
        tab_titles = [
            tr_text(":material/neurology: Lead Contact Inspector"),
            tr_text(":material/grid_on: Bipolar Pair Matrix"),
        ]
        if has_longitudinal:
            tab_titles.append(
                tr_text(":material/timeline: Multi-Visit Trajectory")
            )
        imp_tabs = st.tabs(tab_titles)

        # ── TAB 1: Canonical MCR-Style 3D Lead & Contact Ohm Workbench ──
        with imp_tabs[0]:
            active_hemis = [
                h
                for h in ("Left", "Right")
                if ((triage.get("hemispheres") or {}).get(h) or {}).get(
                    "contacts"
                )
            ]
            if not active_hemis:
                st.info("No monopolar lead contact readings in this session.")
            elif len(active_hemis) == 1:
                hemi = active_hemis[0]
                h_info = (triage.get("hemispheres") or {}).get(hemi) or {}
                html_wb = self._build_impedance_workbench_html(
                    hemi, h_info, key_prefix=f"imp_{sess_short}_{hemi}"
                )
                try:
                    st.html(html_wb, unsafe_allow_javascript=True)
                except TypeError:
                    st.markdown(html_wb, unsafe_allow_html=True)
            else:
                hemi_tab_labels = []
                for hemi in active_hemis:
                    hi = (triage.get("hemispheres") or {}).get(hemi) or {}
                    n_c = int(hi.get("n_critical") or 0)
                    n_e = int(hi.get("n_elevated") or 0)
                    n_t = int(hi.get("n_total") or 0)
                    n_n = int(hi.get("n_nominal") or 0)
                    if n_c > 0:
                        st_tag = f"{n_c} Flagged"
                    elif n_e > 0:
                        st_tag = f"{n_e} Elevated"
                    else:
                        st_tag = f"{n_n}/{n_t} Nominal"
                    mn_o, mx_o = hi.get("min_ohm"), hi.get("max_ohm")
                    rng_tag = (
                        f" ({mn_o:,.0f}–{mx_o:,.0f} Ω)"
                        if mn_o is not None and mx_o is not None
                        else ""
                    )
                    hemi_tab_labels.append(
                        f":material/neurology: {hemi} Hemisphere · "
                        f"{st_tag}{rng_tag}"
                    )
                hemi_subtabs = st.tabs(hemi_tab_labels)
                for h_tab, hemi in zip(hemi_subtabs, active_hemis):
                    with h_tab:
                        h_info = (triage.get("hemispheres") or {}).get(
                            hemi
                        ) or {}
                        html_wb = self._build_impedance_workbench_html(
                            hemi,
                            h_info,
                            key_prefix=f"imp_{sess_short}_{hemi}",
                        )
                        try:
                            st.html(html_wb, unsafe_allow_javascript=True)
                        except TypeError:
                            st.markdown(html_wb, unsafe_allow_html=True)

        # ── TAB 2: Compact Semantic Bipolar (or Fallback Monopolar) Matrix ──
        with imp_tabs[1]:
            has_bipolar = any(
                f"{h}_Bipolar" in matrix_data for h in ("Left", "Right")
            )
            target_type = "Bipolar" if has_bipolar else "Monopolar"
            active_panels = []
            all_vals: list[float] = []
            for hemi in ("Left", "Right"):
                k_m = f"{hemi}_{target_type}"
                if k_m not in matrix_data:
                    continue
                sub_m = (
                    matrix_data[k_m]
                    .dropna(axis=0, how="all")
                    .dropna(axis=1, how="all")
                )
                if sub_m.empty:
                    continue
                active_panels.append((hemi, sub_m))
                all_vals.extend(
                    float(v) for v in sub_m.values.flatten() if not pd.isnull(v)
                )

            cmax = max(5000.0, max(all_vals) if all_vals else 5000.0)
            p_watch = min(0.82, 3000.0 / cmax)
            p_high = min(0.94, 4000.0 / cmax)

            n_cols_hm = max(1, len(active_panels))
            fig = make_subplots(
                rows=1,
                cols=n_cols_hm,
                subplot_titles=[
                    f"<b>{h_nm} — {target_type} Pairs</b>"
                    for h_nm, _ in active_panels
                ]
                or [f"<b>{title}</b>"],
                horizontal_spacing=0.12,
            )
            for c_idx, (h_nm, sub_m) in enumerate(active_panels, start=1):
                parsed_h_sthr = DeviceLeadProcessorMixin.parse_finite_ohm(
                    ((triage.get("hemispheres") or {}).get(h_nm) or {}).get(
                        "short_ohm_threshold"
                    )
                )
                h_sthr = (
                    parsed_h_sthr
                    if np.isfinite(parsed_h_sthr) and parsed_h_sthr > 0
                    else float(kpi_short_thr)
                )
                p_short = min(0.20, p_watch, h_sthr / cmax)
                p_mid = 0.5 * (p_short + p_watch)
                semantic_scale = [
                    [0.0, "#E11D48"],
                    [p_short, "#FDA4AF"],
                    [min(p_mid, p_short + 0.002), "#F1F5F9"],
                    [p_mid, "#DBEAFE"],
                    [p_watch, "#93C5FD"],
                    [min(p_high, p_watch + 0.002), "#FDE68A"],
                    [p_high, "#F59E0B"],
                    [min(0.999, p_high + 0.002), "#FB7185"],
                    [1.0, "#BE123C"],
                ]
                txt_mat = sub_m.map(
                    lambda v: f"{v:.0f}" if not pd.isnull(v) else ""
                )
                fig.add_trace(
                    go.Heatmap(
                        z=sub_m.values,
                        x=sub_m.columns,
                        y=sub_m.index,
                        colorscale=semantic_scale,
                        zmin=0.0,
                        zmax=cmax,
                        xgap=2,
                        ygap=2,
                        text=txt_mat.values,
                        texttemplate="%{text}",
                        textfont=dict(size=9.5),
                        colorbar=dict(
                            title="Impedance (Ω)", len=0.88, thickness=14
                        )
                        if c_idx == n_cols_hm
                        else None,
                        hovertemplate=(
                            f"<b>{h_nm} {target_type}</b><br>"
                            "Anode (+): %{x}<br>Cathode (−): %{y}<br>"
                            "Impedance: %{z:,.0f} Ω<extra></extra>"
                        ),
                        showscale=(c_idx == n_cols_hm),
                    ),
                    row=1,
                    col=c_idx,
                )
                y_tick_lbls = [str(v) for v in sub_m.index]
                x_tick_lbls = [str(v) for v in sub_m.columns]
                fig.update_yaxes(
                    title_text="Cathode (−)",
                    tickmode="array",
                    tickvals=y_tick_lbls,
                    ticktext=list(y_tick_lbls),
                    row=1,
                    col=c_idx,
                )
                fig.update_xaxes(
                    title_text="Anode (+)",
                    tickangle=-35,
                    tickmode="array",
                    tickvals=x_tick_lbls,
                    ticktext=list(x_tick_lbls),
                    row=1,
                    col=c_idx,
                )

            fig.update_layout(
                title=dict(
                    text=(
                        f"<b>{target_type} Pair Impedance Matrix</b>"
                        + (f" ({sess_short})" if sess_dt else "")
                    ),
                    font=dict(size=14),
                ),
                height=470,
                autosize=True,
                margin=dict(t=64, b=58, l=68, r=48),
                template="plotly_white",
            )
            self._render_and_capture_plotly(
                fig, width="stretch", key="impedance_heatmap"
            )

        # ── TAB 3: Longitudinal Multi-Visit Trajectory & Pivot Table ──
        if has_longitudinal:
            with imp_tabs[2]:
                long_df = pd.DataFrame(longitudinal_rows)
                mono_df = (
                    long_df[long_df["Type"] == "Monopolar"].copy()
                    if "Type" in long_df.columns
                    else long_df.copy()
                )
                if not mono_df.empty:
                    contact_col = (
                        "Contact" if "Contact" in mono_df.columns else "Pair"
                    )
                    mono_df["Hemisphere Contact"] = (
                        mono_df["Hemisphere"].astype(str)
                        + " "
                        + mono_df[contact_col]
                        .astype(str)
                        .map(self._canonical_contact_level_label)
                    )
                    if imp_tz_m != 0 and "Session Date" in mono_df.columns:
                        mono_df = mono_df.copy()
                        mono_df["Session Date"] = (
                            mono_df["Session Date"]
                            .astype(str)
                            .map(
                                lambda s_dt, off_m=imp_tz_m: (
                                    shift_iso_timestamp_str(
                                        re.sub(
                                            r"^(\d{4}-\d{2}-\d{2}) (\d{2}:)",
                                            r"\1T\2",
                                            s_dt.strip(),
                                        ),
                                        offset_minutes=off_m,
                                    )
                                )
                            )
                        )
                    visit_col = (
                        "Visit" if "Visit" in mono_df.columns else "Visit #"
                    )
                    idx_cols = [
                        c
                        for c in [
                            visit_col,
                            "Session Date",
                            "Source File",
                            "Status",
                            "Test Current (mA)",
                        ]
                        if c in mono_df.columns
                    ]
                    piv = mono_df.pivot_table(
                        index=idx_cols,
                        columns="Hemisphere Contact",
                        values="Impedance (Ω)",
                        aggfunc="first",
                        sort=False,
                    ).reset_index()
                    if visit_col in piv.columns:
                        piv["_visit_num_sort"] = (
                            piv[visit_col]
                            .astype(str)
                            .map(
                                lambda v: (
                                    int(m.group(1))
                                    if (m := re.search(r"(\d+)", v))
                                    else 999999
                                )
                            )
                        )
                        piv = (
                            piv.sort_values("_visit_num_sort", kind="mergesort")
                            .drop(columns=["_visit_num_sort"])
                            .reset_index(drop=True)
                        )
                    contact_cols = sorted(
                        [c for c in piv.columns if c not in idx_cols],
                        # pylint: disable-next=protected-access
                        key=DeviceLeadProcessorMixin._electrode_sort_key,
                    )
                    piv = piv[idx_cols + contact_cols]

                    # Longitudinal contact impedance trajectory
                    active_stim_set = {
                        f"{h_nm} {slot_k.strip().upper()}"
                        for h_nm, h_d in (
                            triage.get("hemispheres") or {}
                        ).items()
                        for slot_k in (h_d.get("active_contacts") or {}).keys()
                    }
                    hemi_short_map = {
                        h_k: (
                            float(int(st_f))
                            if np.isfinite(st_f) and int(st_f) > 0
                            else float(kpi_short_thr)
                        )
                        for h_k in ("Left", "Right")
                        for st_f in (
                            DeviceLeadProcessorMixin.parse_finite_ohm(
                                (
                                    (triage.get("hemispheres") or {}).get(h_k)
                                    or {}
                                ).get("short_ohm_threshold")
                            ),
                        )
                    }
                    user_focus_cols = st.multiselect(
                        (
                            ":material/filter_center_focus: Highlight "
                            "additional contacts on trajectory"
                        ),
                        options=contact_cols,
                        default=[],
                        key="imp_traj_focus_select",
                        help=(
                            f"Out-of-range (<{kpi_short_thr} Ω or >4kΩ), "
                            "elevated (3–4kΩ), drifting (|Δ| ≥ 400 Ω), and "
                            "active Stim − contacts are highlighted "
                            "automatically. Stable nominal contacts are muted "
                            "in neutral slate for calm clinical comparison."
                        ),
                    )
                    user_focus_set = set(user_focus_cols)

                    traj_fig = go.Figure()
                    x_visits = [
                        (
                            f"{r.get(visit_col, '')} "
                            f"({str(r.get('Session Date', ''))[:10]})"
                        )
                        for _, r in piv.iterrows()
                    ]
                    context_traces: list[go.Scatter] = []
                    focus_traces: list[go.Scatter] = []
                    ctx_legend_shown = False

                    for c_col in contact_cols:
                        y_series = pd.to_numeric(
                            piv[c_col], errors="coerce"
                        ).tolist()
                        finite_vals = [
                            float(v) for v in y_series if pd.notna(v)
                        ]
                        max_v = max(finite_vals, default=1000.0)
                        min_v = min(finite_vals, default=1000.0)
                        drift_v = (
                            finite_vals[-1] - finite_vals[0]
                            if len(finite_vals) >= 2
                            else 0.0
                        )
                        is_l = c_col.lower().startswith("left ")
                        is_r = c_col.lower().startswith("right ")
                        c_short_thr = (
                            hemi_short_map["Left"]
                            if is_l
                            else (
                                hemi_short_map["Right"]
                                if is_r
                                else float(kpi_short_thr)
                            )
                        )

                        focus_col = ""
                        focus_tag = ""
                        if min_v < c_short_thr or max_v > 4000.0:
                            focus_col = "#E11D48"
                            focus_tag = "Short / High"
                        elif max_v >= 3000.0:
                            focus_col = "#D97706"
                            focus_tag = "Elevated"
                        elif abs(drift_v) >= 400.0:
                            focus_col = "#1A73E8"
                            focus_tag = f"Δ {drift_v:+.0f}Ω"
                        elif c_col in active_stim_set:
                            focus_col = "#059669"
                            focus_tag = "Stim −"
                        elif c_col in user_focus_set:
                            focus_col = "#4F46E5"
                            focus_tag = "Pinned"

                        if focus_col:
                            focus_traces.append(
                                go.Scatter(
                                    x=x_visits,
                                    y=y_series,
                                    customdata=list(x_visits),
                                    mode="lines+markers",
                                    name=f"{c_col} ({focus_tag})",
                                    line=dict(
                                        color=focus_col,
                                        width=2.6,
                                        dash="solid" if is_l else "dot",
                                    ),
                                    marker=dict(size=7.5, color=focus_col),
                                    hovertemplate=(
                                        f"<b>{c_col} · {focus_tag}</b><br>"
                                        "%{customdata}<br>"
                                        "Impedance: %{y:,.0f} Ω"
                                        "<extra></extra>"
                                    ),
                                )
                            )
                        else:
                            context_traces.append(
                                go.Scatter(
                                    x=x_visits,
                                    y=y_series,
                                    customdata=list(x_visits),
                                    mode="lines+markers",
                                    name=(
                                        "Nominal Stable Contacts "
                                        f"({kpi_short_thr}–3kΩ)"
                                    ),
                                    legendgroup="nominal_context",
                                    showlegend=not ctx_legend_shown,
                                    line=dict(
                                        color="rgba(148, 163, 184, 0.38)",
                                        width=1.3,
                                        dash="solid" if is_l else "dot",
                                    ),
                                    marker=dict(
                                        size=4.5,
                                        color="rgba(148, 163, 184, 0.55)",
                                    ),
                                    hovertemplate=(
                                        f"<b>{c_col}</b> (Nominal)<br>"
                                        "%{customdata}<br>"
                                        "Impedance: %{y:,.0f} Ω"
                                        "<extra></extra>"
                                    ),
                                )
                            )
                            ctx_legend_shown = True

                    for tr_c in context_traces + focus_traces:
                        traj_fig.add_trace(tr_c)

                    traj_fig.update_layout(
                        title=dict(
                            text=(
                                "<b>Longitudinal Monopolar Contact "
                                "Trajectory Across Visits</b>"
                            ),
                            font=dict(size=14),
                        ),
                        height=390,
                        margin=dict(t=64, b=46, l=60, r=36),
                        template="plotly_white",
                        yaxis=dict(title="Monopolar Impedance (Ω)"),
                        xaxis=dict(
                            title="Clinical Visit",
                            tickmode="array",
                            tickvals=list(x_visits),
                            ticktext=list(x_visits),
                        ),
                        legend=dict(
                            orientation="h",
                            y=1.08,
                            yanchor="bottom",
                            x=0.0,
                            xanchor="left",
                            font=dict(size=10.5, color="#334155"),
                        ),
                        shapes=[
                            dict(
                                type="line",
                                xref="paper",
                                yref="y",
                                x0=0,
                                x1=1,
                                y0=3000,
                                y1=3000,
                                line=dict(
                                    color="rgba(217,119,6,0.55)",
                                    width=1.2,
                                    dash="dot",
                                ),
                            ),
                            dict(
                                type="line",
                                xref="paper",
                                yref="y",
                                x0=0,
                                x1=1,
                                y0=4000,
                                y1=4000,
                                line=dict(
                                    color="rgba(220,38,38,0.65)",
                                    width=1.3,
                                    dash="dash",
                                ),
                            ),
                        ],
                    )
                    self._render_and_capture_plotly(
                        traj_fig,
                        width="stretch",
                        key="impedance_longitudinal_chart",
                    )
                    self.display_readonly_dataframe(
                        piv, key="impedance_longitudinal_mono"
                    )


DeviceLeadView = DeviceLeadViewMixin
