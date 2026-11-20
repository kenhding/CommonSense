"""Root MVC controller orchestrating Streamlit workflows and DSP pipelines."""

import contextlib
import copy
import hashlib
import inspect
import json
import os
import re
import sys
from typing import Any

import pandas as pd
import streamlit as st

from core.config import (
    DEFAULT_DEMO_SCOPE_LABEL,
    DEMO_DATASET_SCOPES,
    GAP_THRESHOLD_HOURS,
    infer_default_band_code,
    is_non_assignable_widget_state_key,
    resolve_biomarker_band_spec,
    resolve_canonical_mcr_method,
    resolve_display_timezone,
    sanitize_utc_offset_minutes,
)
from core.diagnostics import (
    FlightRecorder,
    build_zero_phi_crash_report,
    collect_sensitive_terms_from_model,
    has_active_streamlit_script_ctx,
    is_active_streamlit_fragment_rerun,
    is_passthrough_control_exception,
    summarize_dataset_structure,
    summarize_stage_shapes,
)
from core.i18n import tr_text
from core.plot_style import (
    KEY_COLORBLIND_SAFE_TOGGLE,
    set_colorblind_safe_mode,
)
from core.session_store import (
    KEY_BANDPASS_SETTINGS_KEY,
    KEY_CLINICIAN_NOTES,
    KEY_DEFAULT_BAND_CODE,
    KEY_DISPLAY_TZ_LABEL,
    KEY_DISPLAY_TZ_MODE,
    KEY_DISPLAY_TZ_OFFSET_MIN,
    KEY_DISPLAY_TZ_SOURCE,
    KEY_ECG_DIAGNOSTICS_LATEST,
    KEY_ECG_FULL_CACHE_KEY,
    KEY_ECG_GATE_SUMMARIES,
    KEY_ECG_SETTINGS_KEY,
    KEY_HYDRATED_SNAPSHOT_ID,
    KEY_LFP_CACHED_PLOT_DATA,
    KEY_LFP_DATA_CACHE_KEY,
    KEY_LFP_SELECTED_EVENTS,
    KEY_SNAPSHOT_AGGRID_PRESELECT,
    KEY_STIM_DIAGNOSTICS_LATEST,
    KEY_STIM_SETTINGS_KEY,
    KEY_VISIT_PRESET,
    SessionStateStore,
    clone_timedomain_records_shallow,
)
from model import DataModel
from processor import DataProcessor
from view import DataView


def _callable_accepts_kwarg(func: Any, kwarg_name: str) -> bool:
    """Return True if `func` (or its callable `side_effect`) accepts kwarg."""
    target = getattr(func, "side_effect", None)
    if not callable(target):
        target = func
    try:
        sig = inspect.signature(target)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
    return kwarg_name in sig.parameters


class DataController:
    """Coordinates dataset loading, caching, denoising, and view rendering."""

    def __init__(
        self,
        model: DataModel,
        view: DataView,
        isolate_errors: bool | None = None,
    ) -> None:
        self._model = model
        self._view = view
        self._export_context = {}
        self._clinical_triage_report = {}
        self._rendered_subanchors: dict[
            str, list[tuple[str, str, str] | tuple[str, str, str, Any]]
        ] = {}
        self._isolate_errors = isolate_errors

    def _should_isolate_errors(self) -> bool:
        """Enable UI error isolation in live Streamlit/AppTest or test mode."""
        if self._isolate_errors is not None:
            return bool(self._isolate_errors)
        return has_active_streamlit_script_ctx()

    def _can_use_panel_fragment(self) -> bool:
        """Return True when panel `@st.fragment` boundaries can run safely."""
        frag_fn = getattr(st, "fragment", None)
        if not callable(frag_fn) or getattr(
            frag_fn, "__module__", ""
        ).startswith("unittest"):
            return False
        if not has_active_streamlit_script_ctx():
            return False
        view_mod = getattr(type(self._view), "__module__", "") or ""
        if view_mod.startswith("unittest"):
            return False
        use_mock_fn = getattr(self._view, "_use_legacy_mocked_tabs", None)
        if callable(use_mock_fn) and use_mock_fn():
            return False
        return True

    def _run_panel_fragment(
        self,
        fragment_slug: str,
        panel_fn: Any,
        *,
        panel_name: str = "",
        stage_data: Any = None,
        key_suffix: str = "",
    ) -> None:
        """Execute `panel_fn` inside an error-isolated `@st.fragment`."""
        safe_slug = (
            re.sub(r"[^a-zA-Z0-9_]+", "_", str(fragment_slug)).strip("_")
            or "panel"
        )
        saved_sec = str(
            getattr(self._view, "_current_report_section", "General")
            or "General"
        )
        saved_sub = str(
            getattr(self._view, "_current_report_subsection", "") or ""
        )

        def _invoke_panel() -> None:
            if panel_name:
                with self._isolated_panel_boundary(
                    panel_name,
                    stage_data=stage_data,
                    key_suffix=key_suffix or panel_name,
                ):
                    panel_fn()
            else:
                panel_fn()

        def _guarded_body() -> None:
            scope_fn = getattr(
                self._view, "fragment_report_capture_scope", None
            )
            if callable(scope_fn):
                with scope_fn(safe_slug, saved_sec, saved_sub):
                    _invoke_panel()
            else:
                _invoke_panel()
            refresh_export_fn = getattr(
                self._view, "refresh_detached_export_packet", None
            )
            if callable(refresh_export_fn):
                refresh_export_fn(self._model, self._export_context)

        if not self._can_use_panel_fragment():
            _guarded_body()
            return
        _guarded_body.__name__ = f"_dbs_frag_{safe_slug}"
        _guarded_body.__qualname__ = _guarded_body.__name__
        st.fragment(_guarded_body)()

    @contextlib.contextmanager
    def _isolated_panel_boundary(
        self,
        panel_name: str,
        scope: str = "panel",
        stage_data: Any = None,
        key_suffix: str = "",
    ):
        """Isolate panel crashes into a calm Zero-PHI recovery card."""
        recorder = FlightRecorder(st.session_state)
        sensitive_terms = collect_sensitive_terms_from_model(self._model)
        meta = (
            summarize_stage_shapes(stage_data)
            if stage_data is not None
            else None
        )
        recorder.record(
            "panel.enter",
            panel_name,
            meta=meta,
            sensitive_terms=sensitive_terms,
        )
        fb_slot = (
            st.empty()
            if isinstance(
                st.session_state.get("_pending_bug_report_feedback"), dict
            )
            else None
        )
        try:
            yield
        except Exception as exc:  # pylint: disable=broad-exception-caught
            if (
                is_passthrough_control_exception(exc)
                or not self._should_isolate_errors()
            ):
                raise
            is_demo = bool(st.session_state.get("_use_demo_file", False))
            report = build_zero_phi_crash_report(
                exc,
                panel=panel_name,
                scope=scope,
                model=self._model,
                recorder=recorder,
                stage_data=stage_data,
                is_demo=is_demo,
            )
            self._view.display_clinical_error_boundary_card(
                report, key_suffix=key_suffix or panel_name
            )
        else:
            rem_fb = st.session_state.pop("_pending_bug_report_feedback", None)
            if fb_slot is not None and isinstance(rem_fb, dict):
                fb_msg = str(rem_fb.get("message") or "")
                if rem_fb.get("ok"):
                    fb_slot.success(f":material/check_circle: {fb_msg}")
                else:
                    fb_slot.warning(f":material/warning: {fb_msg}")

    def _resolve_active_target_band(
        self,
        display_name: str,
        store: SessionStateStore,
        active_mcr_params: dict[str, Any] | None = None,
        burst_params: dict[str, Any] | None = None,
    ) -> tuple[float, float]:
        """Resolve the active `(f_low, f_high)` target band for streaming UI."""
        if isinstance(burst_params, dict):
            tb = burst_params.get("target_band")
            if isinstance(tb, (tuple, list)) and len(tb) == 2:
                return (float(tb[0]), float(tb[1]))
        burst_keys = (
            f"{display_name}_beta_burst_0_target_band_preset",
            f"{display_name}_beta_burst_target_band_preset",
            f"{display_name}_beta_burst_0_target_band_custom",
            f"{display_name}_beta_burst_target_band_custom",
        )
        if any(k in st.session_state for k in burst_keys):
            try:
                probed = self._view.extract_single_channel_burst_params(
                    f"{display_name}_beta_burst_0",
                    fallback_prefix=f"{display_name}_beta_burst",
                )
            except (AttributeError, KeyError, TypeError, ValueError):
                probed = None
            if isinstance(probed, dict):
                tb = probed.get("target_band")
                if isinstance(tb, (tuple, list)) and len(tb) == 2:
                    return (float(tb[0]), float(tb[1]))
        if isinstance(active_mcr_params, dict):
            fb = active_mcr_params.get("freq_band")
            if isinstance(fb, (tuple, list)) and len(fb) == 2:
                return (float(fb[0]), float(fb[1]))
        spec = resolve_biomarker_band_spec(store.get_default_band_code())
        return (float(spec.f_low), float(spec.f_high))

    def _reconstruct_virtual_rings(
        self, records: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        return self._model.reconstruct_indefinite_streaming_virtual_rings(
            records
        )

    def _apply_bandpass_filter(
        self,
        records: list[dict[str, Any]],
        bandpass_filter_params: dict[str, Any],
    ) -> Any:
        return self._model.get_bandpass_filtered_timedomain_data(
            clone_timedomain_records_shallow(records),
            bandpass_filter_params,
        )

    def _compute_monopolar_review(
        self,
        records: list[dict[str, Any]],
        mcr_params: dict[str, Any],
    ) -> Any:
        return self._model.get_brainsense_monopolar_review_data(
            records, mcr_params
        )

    def _get_snapshot_archived_mcr(
        self, display_name: str
    ) -> dict[str, Any] | None:
        """Return a detached copy of an archived experimental MCR payload."""
        if not getattr(self._model, "is_snapshot_mode", False):
            return None
        snap_pre = getattr(self._model, "snapshot_precomputed", None) or {}
        if not isinstance(snap_pre, dict):
            return None
        arch_map = snap_pre.get("archived_mcr")
        if isinstance(arch_map, dict):
            cand = arch_map.get(display_name)
            if isinstance(cand, dict) and cand.get(
                "archived_experimental_result"
            ):
                return copy.deepcopy(cand)
        mod_slot = snap_pre.get(display_name)
        if isinstance(mod_slot, dict):
            cand_m = mod_slot.get("archived_mcr_data")
            if isinstance(cand_m, dict) and cand_m.get(
                "archived_experimental_result"
            ):
                return copy.deepcopy(cand_m)
        for cand_fb in (
            (snap_pre.get("mcr") or {}).get(display_name)
            if isinstance(snap_pre.get("mcr"), dict)
            else None,
            mod_slot.get("mcr_data") if isinstance(mod_slot, dict) else None,
        ):
            if isinstance(cand_fb, dict) and cand_fb.get(
                "archived_experimental_result"
            ):
                return copy.deepcopy(cand_fb)
        return None

    @staticmethod
    def _clear_mcr_experimental_session_keys() -> None:
        """Reset experimental MCR opt-in and protocol keys in session state."""
        for k_raw in list(st.session_state.keys()):
            if not isinstance(k_raw, str):
                continue
            if k_raw.endswith("_mcr_extension_protocol"):
                st.session_state.pop(k_raw, None)
            elif k_raw.endswith("_mcr_experimental_extensions"):
                st.session_state[k_raw] = False
            elif (
                k_raw.endswith("_mcr_method")
                and resolve_canonical_mcr_method(st.session_state.get(k_raw))
                == "behnke_ring_normalized"
            ):
                st.session_state.pop(k_raw, None)

    @staticmethod
    def _collect_pipeline_record_ids(
        pipeline_data: list[dict[str, Any]],
    ) -> list[str]:
        """Extract canonical raw record IDs contributing to `pipeline_data`."""
        seen: set[str] = set()
        ordered: list[str] = []
        for rec_entry in pipeline_data or []:
            if not isinstance(rec_entry, dict):
                continue
            for ch_k, ch_v in rec_entry.items():
                if ch_k == "key" or not isinstance(ch_v, dict):
                    continue
                src_ids = ch_v.get("_source_record_ids")
                if isinstance(src_ids, (list, tuple)) and src_ids:
                    for rid in src_ids:
                        rid_s = str(rid or "")
                        if rid_s and rid_s not in seen:
                            seen.add(rid_s)
                            ordered.append(rid_s)
                else:
                    rid_one = str(ch_v.get("_record_id") or "")
                    if rid_one and rid_one not in seen:
                        seen.add(rid_one)
                        ordered.append(rid_one)
        return ordered

    def _handle_streaming_data(self, display_name, get_records_func) -> None:
        store = SessionStateStore(st.session_state)
        self._view.display_header(display_name)
        self._view.display_markdown("##### Record Selection")
        all_records_df = get_records_func()
        selected_records = self._view.display_table_filter(
            all_records_df, display_name + "_record_selection"
        )
        self._export_context.setdefault("streaming", {})[display_name] = {
            "selection_state": "empty_records",
            "selection_valid": False,
            "selected_records": selected_records,
            "selected_channels": [],
        }
        self._export_context.get("precomputed_plot_data", {}).pop(
            display_name, None
        )
        archived_exp_top = self._get_snapshot_archived_mcr(display_name)
        if archived_exp_top is not None:
            self._export_context.setdefault(
                "precomputed_plot_data", {}
            ).setdefault("archived_mcr", {})[display_name] = copy.deepcopy(
                archived_exp_top
            )
        if selected_records is not None and not selected_records.empty:
            # ── Compact 4-Column Streaming Workbench Toolbar ──────────────────
            tb_col_ch, tb_col_denoise, tb_col_win, tb_col_filt = st.columns(
                [5.5, 3.1, 1.4, 1.4], vertical_alignment="bottom"
            )

            stitch_enabled = False
            virtual_ring_enabled = False
            companion_survey_enabled = (
                display_name
                in (
                    "BrainSense Survey",
                    "LFP Montage Time Domain (Brainsense Surveys)",
                )
                and len(selected_records) > 1
            )
            effective_records = selected_records
            with tb_col_filt:
                with self._view.popover_or_expander(
                    ":material/filter_alt: Data Filters"
                ):
                    brainsense_streaming_outlier_threshold = (
                        self._view.display_outlier_removal(
                            display_name, inline=True
                        )
                    )

                    params = {
                        "outlier_threshold": (
                            brainsense_streaming_outlier_threshold
                        ),
                        "selected_records": effective_records,
                        "bandpass_filter": {},
                    }
                    brainsense_timedomain_data = self._model.get_data(
                        display_name, **params
                    )

                    # Multi-Recording Session Stitching (>=2 recordings)
                    if (
                        isinstance(brainsense_timedomain_data, list)
                        and len(brainsense_timedomain_data) > 1
                    ):
                        st.divider()
                        do_stitch = self._view.display_recording_stitch_option(
                            display_name,
                            brainsense_timedomain_data,
                            inline=True,
                        )
                        if do_stitch:
                            stitch_enabled = True
                            brainsense_timedomain_data = (
                                self._model.stitch_timedomain_recordings(
                                    brainsense_timedomain_data
                                )
                            )

                    # Virtual Ring Montage Reconstruction (Indefinite Streaming)
                    if (
                        display_name == "Indefinite Streaming"
                        and isinstance(brainsense_timedomain_data, list)
                        and len(brainsense_timedomain_data) > 0
                    ):
                        st.divider()
                        do_vring = (
                            self._view.display_virtual_ring_montage_option(
                                display_name,
                                brainsense_timedomain_data,
                                inline=True,
                            )
                        )
                        if do_vring:
                            virtual_ring_enabled = True
                            brainsense_timedomain_data = (
                                self._reconstruct_virtual_rings(
                                    brainsense_timedomain_data
                                )
                            )

            # ── Channel selection ────────────────────────────────────────────
            all_channels = []
            for rec_item in brainsense_timedomain_data:
                for ch_name in rec_item:
                    if ch_name != "key" and ch_name not in all_channels:
                        all_channels.append(ch_name)

            chan_key = display_name + "_channel_selection"
            prev_all_set = st.session_state.get(chan_key + "_all_set", None)
            curr_all_set = set(all_channels)
            if prev_all_set != curr_all_set:
                added_channels = (
                    [c for c in all_channels if c not in prev_all_set]
                    if isinstance(prev_all_set, set)
                    else list(all_channels)
                )
                st.session_state[chan_key + "_all_set"] = curr_all_set
                if chan_key in st.session_state and isinstance(
                    st.session_state[chan_key], list
                ):
                    valid_ch = [
                        c
                        for c in st.session_state[chan_key]
                        if c in curr_all_set
                    ]
                    # Include channels from newly selected sessions
                    for new_c in added_channels:
                        if new_c not in valid_ch:
                            valid_ch.append(new_c)
                    st.session_state[chan_key] = (
                        valid_ch if valid_ch else list(all_channels)
                    )
                else:
                    st.session_state[chan_key] = list(all_channels)

            with tb_col_ch:
                if len(all_channels) >= 1:
                    ms_kwargs = (
                        {}
                        if chan_key in st.session_state
                        else {"default": list(all_channels)}
                    )
                    selected_channels = st.multiselect(
                        tr_text(":material/sensors: Channels to Display"),
                        options=all_channels,
                        key=chan_key,
                        help=(
                            "Check or uncheck channels you want to plot or "
                            "analyse."
                        ),
                        **ms_kwargs,
                    )
                    if not selected_channels:
                        self._export_context.setdefault("streaming", {})[
                            display_name
                        ] = {
                            "selection_state": "empty_channels",
                            "selection_valid": False,
                            "selected_records": effective_records,
                            "selected_channels": [],
                            "virtual_ring_enabled": virtual_ring_enabled,
                        }
                        st.warning(
                            tr_text("Select at least one channel to continue.")
                        )
                        if archived_exp_top is not None:
                            vw = self._view
                            vw.display_archived_experimental_mcr_readonly(
                                archived_exp_top, raw_inputs_absent=False
                            )
                        return
                else:
                    selected_channels = all_channels

            # Filter data to selected channels (zero-copy buffer sharing)
            pipeline_data = self._filter_pipeline_channels(
                clone_timedomain_records_shallow(brainsense_timedomain_data),
                selected_channels,
            )
            selected_record_ids = self._collect_pipeline_record_ids(
                pipeline_data
            )

            # ── Recording Time-Interval Selector inside Popover ──────────────
            interval_range = None
            concatenate_gaps = False
            with tb_col_win:
                with self._view.popover_or_expander(
                    ":material/schedule: Time Window"
                ):
                    res_interval = self._view.display_time_interval_selector(
                        display_name, pipeline_data, inline=True
                    )
                    if (
                        isinstance(res_interval, (tuple, list))
                        and len(res_interval) in (2, 3)
                        and isinstance(res_interval[0], (int, float))
                        and isinstance(res_interval[1], (int, float))
                    ):
                        interval_range = (
                            float(res_interval[0]),
                            float(res_interval[1]),
                        )
                        if len(res_interval) == 3:
                            concatenate_gaps = bool(res_interval[2])

            if interval_range is not None:
                cropped = self._model.crop_timedomain_interval(
                    clone_timedomain_records_shallow(pipeline_data),
                    interval_range[0],
                    interval_range[1],
                    concatenate_gaps=concatenate_gaps,
                )
                if isinstance(cropped, list):
                    pipeline_data = cropped

            denoising_pipeline = [
                "ECG Removal",
                "Stimulation Artifact Removal",
                "Bandpass Filter",
            ]
            with tb_col_denoise:
                selected_denoising_methods = self._view.display_data_selection(
                    "Select Further Denoising Pipeline",
                    denoising_pipeline,
                    display_name + "display_denoising",
                    widget_string=(
                        "Select methods sequentially to denoise data."
                    ),
                    default=["Bandpass Filter"],
                )

            # Concise 1-line active workbench summary when modifiers are active
            active_badges = []
            if companion_survey_enabled:
                active_badges.append("Survey 15-Ch Pass Grouping: `ON`")
            if interval_range is not None:
                active_badges.append(
                    f"Window: `{interval_range[0]:.1f}s – "
                    f"{interval_range[1]:.1f}s`"
                )
            if concatenate_gaps:
                active_badges.append("Gap Concatenation: `ON`")
            if stitch_enabled:
                active_badges.append("Session Stitching: `ON`")
            if virtual_ring_enabled:
                active_badges.append("Virtual Ring (0-1, 1-2, 2-3): `ON`")
            if brainsense_streaming_outlier_threshold is not None:
                active_badges.append(
                    f"Outlier z ≤ `{brainsense_streaming_outlier_threshold}`"
                )
            if active_badges:
                st.caption(" · ".join(active_badges))

            raw_baseline_data = clone_timedomain_records_shallow(pipeline_data)
            recorder = FlightRecorder(st.session_state)
            sens_terms = collect_sensitive_terms_from_model(self._model)
            recorder.record_step_data(
                f"{display_name}.raw_extract",
                pipeline_data,
                sensitive_terms=sens_terms,
            )

            rec_keys = [entry.get("key", "") for entry in pipeline_data]
            channels_key = json.dumps(sorted(selected_channels))
            rec_keys_str = json.dumps(rec_keys)
            interval_sig = (
                f"{interval_range[0]:.2f}_{interval_range[1]:.2f}"
                if interval_range
                else "full"
            )
            interval_sig += "_concat" if concatenate_gaps else ""
            active_bandpass_params = None
            active_ecg_diagnostics = None
            active_ecg_params = None
            active_stim_diagnostics = None
            active_stim_params = None

            for step_idx, method in enumerate(selected_denoising_methods):
                prior_methods = tuple(selected_denoising_methods[:step_idx])
                match method:
                    case "ECG Removal":
                        bp_prior_key = (
                            st.session_state.get(KEY_BANDPASS_SETTINGS_KEY, "")
                            if "Bandpass Filter" in prior_methods
                            else "none"
                        )
                        stim_prior_key = (
                            st.session_state.get(KEY_STIM_SETTINGS_KEY, "")
                            if "Stimulation Artifact Removal" in prior_methods
                            else "none"
                        )
                        upstream_sig = (
                            f"{display_name}_order{step_idx}_"
                            f"{'_'.join(prior_methods)}_"
                            f"{bp_prior_key}_{stim_prior_key}_"
                            f"{brainsense_streaming_outlier_threshold}_"
                            f"{channels_key}_{rec_keys_str}_{interval_sig}"
                        )
                        pre_pats_params = self._read_pats_widget_state(
                            display_name
                        )
                        pre_pats_json = json.dumps(
                            pre_pats_params, sort_keys=True
                        )
                        pre_ecg_cache_key = f"{upstream_sig}_{pre_pats_json}"

                        if (
                            store.get_ecg_cache_if_valid(
                                pre_ecg_cache_key, upstream_sig=upstream_sig
                            )
                            is None
                        ):
                            ecg_init_banner = self._view.display_loading_banner(
                                "Loading & computing ECG Removal pipeline — "
                                "please wait..."
                            )
                            try:
                                with recorder.track_stage(
                                    f"{display_name}.ecg_removal_init",
                                    meta={"n_records": len(pipeline_data)},
                                    sensitive_terms=sens_terms,
                                ):
                                    init_eval = (
                                        self._model.apply_pats_ecg_removal(
                                            clone_timedomain_records_shallow(
                                                pipeline_data
                                            ),
                                            pre_pats_params,
                                        )
                                    )
                            finally:
                                ecg_init_banner.empty()
                            store.set_ecg_cache(
                                full_cache_key=pre_ecg_cache_key,
                                upstream_sig=upstream_sig,
                                cleaned_records=init_eval["timedomain_data"],
                                diagnostics=dict(
                                    init_eval.get("diagnostics") or {}
                                ),
                                gate_summaries=copy.deepcopy(
                                    init_eval.get("gate_summaries", {})
                                ),
                                settings_key=pre_pats_json,
                            )

                        diagnostics = st.session_state.get(
                            KEY_ECG_DIAGNOSTICS_LATEST, {}
                        )
                        gate_summaries = st.session_state.get(
                            KEY_ECG_GATE_SUMMARIES, {}
                        )
                        ecg_ui_kwargs: dict[str, Any] = {
                            "diagnostics": diagnostics,
                            "gate_summaries": gate_summaries,
                            "show_diagnostic_plots": False,
                            "show_clinical_decision": False,
                        }
                        if _callable_accepts_kwarg(
                            self._view.display_ecg_removal, "left_ipg_pocket"
                        ):
                            triage_ctx = st.session_state.get(
                                "clinical_triage_report"
                            )
                            ecg_ui_kwargs["left_ipg_pocket"] = bool(
                                isinstance(triage_ctx, dict)
                                and triage_ctx.get("left_ipg_pocket")
                            )
                        pats_params = self._view.display_ecg_removal(
                            display_name, **ecg_ui_kwargs
                        )

                        ecg_param_key = json.dumps(pats_params, sort_keys=True)
                        full_ecg_cache_key = f"{upstream_sig}_{ecg_param_key}"
                        cached_ecg = store.get_ecg_cache_if_valid(
                            full_ecg_cache_key, upstream_sig=upstream_sig
                        )
                        if cached_ecg is None:
                            ecg_run_banner = self._view.display_loading_banner(
                                "Loading & computing ECG Removal pipeline — "
                                "please wait..."
                            )
                            try:
                                with recorder.track_stage(
                                    f"{display_name}.ecg_removal",
                                    meta={"n_records": len(pipeline_data)},
                                    sensitive_terms=sens_terms,
                                ):
                                    ecg_result = (
                                        self._model.apply_pats_ecg_removal(
                                            clone_timedomain_records_shallow(
                                                pipeline_data
                                            ),
                                            pats_params,
                                        )
                                    )
                            finally:
                                ecg_run_banner.empty()
                            ecg_removed = store.set_ecg_cache(
                                full_cache_key=full_ecg_cache_key,
                                upstream_sig=upstream_sig,
                                cleaned_records=ecg_result["timedomain_data"],
                                diagnostics=dict(
                                    ecg_result.get("diagnostics") or {}
                                ),
                                gate_summaries=copy.deepcopy(
                                    ecg_result.get("gate_summaries", {})
                                ),
                                settings_key=ecg_param_key,
                            )
                            active_ecg_diagnostics = dict(
                                st.session_state.get(KEY_ECG_DIAGNOSTICS_LATEST)
                                or {}
                            )
                        else:
                            ecg_removed, active_ecg_diagnostics = cached_ecg
                            st.session_state[KEY_ECG_SETTINGS_KEY] = (
                                ecg_param_key
                            )

                        active_ecg_params = copy.deepcopy(pats_params)
                        pipeline_data = clone_timedomain_records_shallow(
                            ecg_removed
                        )
                        recorder.record_step_data(
                            f"{display_name}.pats_ecg",
                            pipeline_data,
                            sensitive_terms=sens_terms,
                        )

                    case "Stimulation Artifact Removal":
                        bp_prior_key = (
                            st.session_state.get(KEY_BANDPASS_SETTINGS_KEY, "")
                            if "Bandpass Filter" in prior_methods
                            else "none"
                        )
                        ecg_prior_key = (
                            st.session_state.get(KEY_ECG_FULL_CACHE_KEY, "")
                            if "ECG Removal" in prior_methods
                            else "none"
                        )
                        stim_upstream_sig = (
                            f"{display_name}_order{step_idx}_"
                            f"{'_'.join(prior_methods)}_"
                            f"{bp_prior_key}_{ecg_prior_key}_"
                            f"{brainsense_streaming_outlier_threshold}_"
                            f"{channels_key}_{rec_keys_str}_{interval_sig}"
                        )
                        pre_stim_params = self._read_stim_artifact_widget_state(
                            display_name
                        )
                        pre_stim_json = json.dumps(
                            pre_stim_params, sort_keys=True
                        )
                        pre_stim_cache_key = (
                            f"{stim_upstream_sig}_{pre_stim_json}"
                        )

                        if (
                            store.get_stim_cache_if_valid(
                                pre_stim_cache_key,
                                upstream_sig=stim_upstream_sig,
                            )
                            is None
                        ):
                            stim_init_banner = (
                                self._view.display_loading_banner(
                                    "Loading & computing Stimulation Artifact "
                                    "Removal (PARRM) — please wait..."
                                )
                            )
                            try:
                                with recorder.track_stage(
                                    f"{display_name}.stim_parrm_init",
                                    meta={"n_records": len(pipeline_data)},
                                    sensitive_terms=sens_terms,
                                ):
                                    stim_init = (
                                        self._model.apply_stim_artifact_removal(
                                            clone_timedomain_records_shallow(
                                                pipeline_data
                                            ),
                                            pre_stim_params,
                                        )
                                    )
                            finally:
                                stim_init_banner.empty()
                            store.set_stim_cache(
                                full_cache_key=pre_stim_cache_key,
                                upstream_sig=stim_upstream_sig,
                                cleaned_records=stim_init["timedomain_data"],
                                diagnostics=dict(
                                    stim_init.get("diagnostics") or {}
                                ),
                                settings_key=pre_stim_json,
                            )

                        stim_diags = st.session_state.get(
                            KEY_STIM_DIAGNOSTICS_LATEST, {}
                        )
                        stim_params = self._view.display_stim_artifact_removal(
                            display_name,
                            diagnostics=stim_diags,
                        )
                        stim_param_key = json.dumps(stim_params, sort_keys=True)
                        st.session_state[KEY_STIM_SETTINGS_KEY] = stim_param_key
                        full_stim_cache_key = (
                            f"{stim_upstream_sig}_{stim_param_key}"
                        )

                        cached_stim = store.get_stim_cache_if_valid(
                            full_stim_cache_key,
                            upstream_sig=stim_upstream_sig,
                        )
                        if cached_stim is None:
                            stim_run_banner = self._view.display_loading_banner(
                                "Loading & computing Stimulation Artifact "
                                "Removal (PARRM) — please wait..."
                            )
                            try:
                                with recorder.track_stage(
                                    f"{display_name}.stim_parrm",
                                    meta={"n_records": len(pipeline_data)},
                                    sensitive_terms=sens_terms,
                                ):
                                    stim_res = (
                                        self._model.apply_stim_artifact_removal(
                                            clone_timedomain_records_shallow(
                                                pipeline_data
                                            ),
                                            stim_params,
                                        )
                                    )
                            finally:
                                stim_run_banner.empty()
                            stim_removed = store.set_stim_cache(
                                full_cache_key=full_stim_cache_key,
                                upstream_sig=stim_upstream_sig,
                                cleaned_records=stim_res["timedomain_data"],
                                diagnostics=dict(
                                    stim_res.get("diagnostics") or {}
                                ),
                                settings_key=stim_param_key,
                            )
                            active_stim_diagnostics = dict(
                                st.session_state.get(
                                    KEY_STIM_DIAGNOSTICS_LATEST
                                )
                                or {}
                            )
                        else:
                            stim_removed, active_stim_diagnostics = cached_stim

                        active_stim_params = copy.deepcopy(stim_params)
                        pipeline_data = clone_timedomain_records_shallow(
                            stim_removed
                        )
                        recorder.record_step_data(
                            f"{display_name}.stim_parrm",
                            pipeline_data,
                            sensitive_terms=sens_terms,
                        )

                    case "Bandpass Filter":
                        bandpass_filter_params = (
                            self._view.display_bandpass_filter(
                                display_name + "_bandpass_filter"
                            )
                        )
                        active_bandpass_params = bandpass_filter_params
                        bandpass_key = json.dumps(
                            bandpass_filter_params, sort_keys=True
                        )
                        st.session_state[KEY_BANDPASS_SETTINGS_KEY] = (
                            bandpass_key
                        )

                        bp_loading_banner = self._view.display_loading_banner(
                            "Loading & computing Bandpass Filter pipeline — "
                            "please wait..."
                        )
                        try:
                            with recorder.track_stage(
                                f"{display_name}.bandpass",
                                meta={"n_records": len(pipeline_data)},
                                sensitive_terms=sens_terms,
                            ):
                                pipeline_data = self._apply_bandpass_filter(
                                    pipeline_data,
                                    bandpass_filter_params,
                                )
                        finally:
                            bp_loading_banner.empty()
                        recorder.record_step_data(
                            f"{display_name}.bandpass",
                            pipeline_data,
                            sensitive_terms=sens_terms,
                        )

            # Unified Signal & Spectrum Inspector (+ ECG/PARRM STFT Comparison)
            active_target_band = self._resolve_active_target_band(
                display_name, store
            )
            stream_kwargs: dict[str, Any] = {}
            if _callable_accepts_kwarg(
                self._view.display_brainsense_streaming, "target_band"
            ):
                stream_kwargs["target_band"] = active_target_band
            precomp_mod: dict[str, Any] = {
                "pipeline_data": pipeline_data,
                "raw_baseline_data": raw_baseline_data,
            }
            subpanel_state: dict[str, Any] = {
                "active_mcr_params": None,
                "active_spectrogram_params": None,
                "active_scalogram_params": None,
                "active_burst_params": None,
                "active_pac2d_params": None,
                "active_cfc_params": None,
            }
            hide_insp_key = f"_hide_inspector_{display_name}"
            inspector_hidden = bool(st.session_state.get(hide_insp_key, False))
            insp_anc = (
                self._view.subpanel_anchor_id(display_name, "inspector")
                if hasattr(self._view, "subpanel_anchor_id")
                else ""
            )
            if not inspector_hidden:
                with st.container(key=f"_sub_panel_box_{insp_anc or 'insp'}"):
                    if hasattr(self._view, "display_subpanel_anchor"):
                        insp_anc = self._view.display_subpanel_anchor(
                            display_name, "inspector"
                        )

                    def _render_inspector_body() -> None:
                        insp_rec = FlightRecorder(st.session_state)
                        insp_sens = collect_sensitive_terms_from_model(
                            self._model
                        )
                        stream_loading_banner = (
                            None
                            if is_active_streamlit_fragment_rerun()
                            else self._view.display_loading_banner(
                                f"Loading & computing {display_name} signal & "
                                "spectrum inspector — please wait..."
                            )
                        )
                        try:
                            with insp_rec.track_stage(
                                f"{display_name}.signal_inspector",
                                meta={"n_records": len(pipeline_data)},
                                sensitive_terms=insp_sens,
                            ):
                                self._view.display_brainsense_streaming(
                                    pipeline_data,
                                    raw_data=raw_baseline_data,
                                    ecg_diagnostics=active_ecg_diagnostics,
                                    ecg_params=active_ecg_params,
                                    stim_diagnostics=active_stim_diagnostics,
                                    stim_params=active_stim_params,
                                    bandpass_params=active_bandpass_params,
                                    key_prefix=display_name,
                                    **stream_kwargs,
                                )
                            self._sync_streaming_fragment_export_state(
                                display_name, subpanel_state, precomp_mod
                            )
                        finally:
                            if stream_loading_banner is not None:
                                stream_loading_banner.empty()

                    self._run_panel_fragment(
                        f"{display_name}_inspector",
                        _render_inspector_body,
                    )
            else:
                st.button(
                    ":material/visibility: Restore Signal & Spectrum Inspector",
                    key=f"_restore_inspector_btn_{display_name}",
                    on_click=st.session_state.__setitem__,
                    args=(hide_insp_key, False),
                )

            # Per-channel ECG clinical decision below Signal & Spectrum
            # Inspector
            if "ECG Removal" in selected_denoising_methods:
                self._view.display_ecg_clinical_decision(
                    display_name,
                    gate_summaries=st.session_state.get(
                        KEY_ECG_GATE_SUMMARIES, {}
                    ),
                    diagnostics=active_ecg_diagnostics or {},
                )

            # Spectral panels (MCR is only for OFF-stim survey/multi-channel)
            brainsense_additional_info = []
            if display_name != "BrainSense Streaming":
                brainsense_additional_info.append(
                    "Monopolar Review (MCR) & Lead Map"
                )
            brainsense_additional_info.extend(
                [
                    "Spectrogram",
                    "Scalogram",
                    "Beta Burst & FOOOF Peak Trends",
                    "Cross-Frequency Coupling",
                ]
            )
            selected_brainsense_additional_info = (
                self._view.display_data_selection(
                    "View Additional Information",
                    brainsense_additional_info,
                    display_name + "brainsense_additional_info",
                )
            )
            if (
                not inspector_hidden
                and selected_brainsense_additional_info
                and insp_anc
            ):
                self._rendered_subanchors.setdefault(display_name, []).append(
                    (
                        "sidebar.sub_inspector",
                        "Signal & Spectrum",
                        insp_anc,
                        ("hide_inspector", hide_insp_key, True),
                    )
                )

            # Supply FOOOF CF to Spectrogram/Scalogram only when Burst/FOOOF on
            active_fooof_data = None
            burst_params_pre = None
            has_burst_panel = any(
                x in selected_brainsense_additional_info
                for x in (
                    "Beta Burst & FOOOF Peak Trends",
                    "Oscillatory Burst & FOOOF Peak Trends",
                    "Aperiodic (1/f) Peak Fit & "
                    "Oscillatory Burst Quantification",
                )
            )
            n_ch_pipe = max(
                16,
                sum(
                    len([k for k in r if k != "key"])
                    for r in (pipeline_data or [])
                    if isinstance(r, dict)
                ),
            )
            if has_burst_panel:
                try:
                    extract_all_fn = getattr(
                        self._view, "extract_all_channel_burst_params", None
                    )
                    if callable(extract_all_fn):
                        burst_params_pre = extract_all_fn(
                            f"{display_name}_beta_burst",
                            n_channels=n_ch_pipe,
                        )
                    else:
                        burst_params_pre = (
                            self._view.extract_single_channel_burst_params(
                                f"{display_name}_beta_burst_0",
                                fallback_prefix=f"{display_name}_beta_burst",
                            )
                        )
                        if isinstance(burst_params_pre, dict):
                            extract_ch_fn = (
                                self._view.extract_single_channel_burst_params
                            )
                            burst_params_pre["channel_params"] = {
                                idx: extract_ch_fn(
                                    f"{display_name}_beta_burst_{idx}",
                                    fallback_prefix=(
                                        f"{display_name}_beta_burst"
                                    ),
                                )
                                for idx in range(n_ch_pipe)
                            }
                except (AttributeError, KeyError, TypeError, ValueError):
                    burst_params_pre = None
                if (
                    "Spectrogram" in selected_brainsense_additional_info
                    or "Scalogram" in selected_brainsense_additional_info
                ):
                    with recorder.track_stage(
                        f"{display_name}.fooof_burst_pre",
                        meta={"n_records": len(pipeline_data)},
                        sensitive_terms=sens_terms,
                    ):
                        active_fooof_data = (
                            self._model.get_brainsense_beta_burst_data(
                                pipeline_data, burst_params_pre
                            )
                        )

            if archived_exp_top is not None:
                precomp_mod["archived_mcr_data"] = copy.deepcopy(
                    archived_exp_top
                )
            if not isinstance(getattr(self, "_export_context", None), dict):
                self._export_context = {}
            self._export_context.setdefault("streaming", {})[display_name] = {
                "selection_state": "valid",
                "selection_valid": True,
                "selected_records": effective_records,
                "companion_survey_enabled": companion_survey_enabled,
                "outlier_threshold": brainsense_streaming_outlier_threshold,
                "stitch_enabled": stitch_enabled,
                "virtual_ring_enabled": virtual_ring_enabled,
                "selected_channels": list(selected_channels),
                "selected_record_ids": list(selected_record_ids),
                "selected_channels_for_record_ids": list(selected_channels),
                "interval_range": interval_range,
                "concatenate_gaps": concatenate_gaps,
                "selected_denoising_methods": list(selected_denoising_methods),
                "ecg_params": active_ecg_params,
                "stim_params": active_stim_params,
                "bandpass_params": active_bandpass_params,
                "selected_additional_info": list(
                    selected_brainsense_additional_info
                ),
                "mcr_params": subpanel_state["active_mcr_params"],
                "spectrogram_params": subpanel_state[
                    "active_spectrogram_params"
                ],
                "scalogram_params": subpanel_state["active_scalogram_params"],
                "burst_params": subpanel_state["active_burst_params"],
                "pac2d_params": subpanel_state["active_pac2d_params"],
                "cfc_params": subpanel_state["active_cfc_params"],
            }
            self._export_context.setdefault("precomputed_plot_data", {})[
                display_name
            ] = precomp_mod

            has_tf_consumer = (
                "Spectrogram" in selected_brainsense_additional_info
                or "Scalogram" in selected_brainsense_additional_info
            )
            for idx_sub, info in enumerate(selected_brainsense_additional_info):
                sub_slug = self._resolve_subpanel_slug(info)
                sub_anc = (
                    self._view.subpanel_anchor_id(display_name, sub_slug)
                    if hasattr(self._view, "subpanel_anchor_id")
                    else f"sub_{idx_sub}"
                )
                with st.container(key=f"_sub_panel_box_{sub_anc}"):
                    with self._isolated_panel_boundary(
                        f"{display_name} :: {info}",
                        stage_data=pipeline_data,
                        key_suffix=f"{display_name}_{info}",
                    ):
                        self._render_streaming_subpanel(
                            info=info,
                            display_name=display_name,
                            pipeline_data=pipeline_data,
                            store=store,
                            active_fooof_data=active_fooof_data,
                            burst_params_pre=burst_params_pre,
                            active_bandpass_params=active_bandpass_params,
                            precomp_mod=precomp_mod,
                            subpanel_state=subpanel_state,
                            has_tf_consumer=has_tf_consumer,
                        )
            self._sync_streaming_fragment_export_state(
                display_name, subpanel_state, precomp_mod
            )
        elif archived_exp_top is not None:
            raw_absent = all_records_df is None or (
                isinstance(all_records_df, pd.DataFrame)
                and all_records_df.empty
            )
            self._view.display_archived_experimental_mcr_readonly(
                archived_exp_top, raw_inputs_absent=raw_absent
            )

    def _sync_streaming_fragment_export_state(
        self,
        display_name: str,
        subpanel_state: dict[str, Any],
        precomp_mod: dict[str, Any],
    ) -> None:
        """Keep `_export_context` synchronized across `@st.fragment` reruns."""
        if not isinstance(getattr(self, "_export_context", None), dict):
            self._export_context = {}
        stream_map = self._export_context.setdefault("streaming", {})
        entry = stream_map.get(display_name)
        if not isinstance(entry, dict):
            entry = {}
            stream_map[display_name] = entry
        entry["mcr_params"] = subpanel_state.get("active_mcr_params")
        entry["spectrogram_params"] = subpanel_state.get(
            "active_spectrogram_params"
        )
        entry["scalogram_params"] = subpanel_state.get(
            "active_scalogram_params"
        )
        entry["burst_params"] = subpanel_state.get("active_burst_params")
        entry["pac2d_params"] = subpanel_state.get("active_pac2d_params")
        entry["cfc_params"] = subpanel_state.get("active_cfc_params")
        precomp_all = self._export_context.setdefault(
            "precomputed_plot_data", {}
        )
        existing_precomp = precomp_all.get(display_name)
        if (
            isinstance(existing_precomp, dict)
            and existing_precomp is not precomp_mod
        ):
            existing_precomp.update(precomp_mod)
        else:
            precomp_all[display_name] = precomp_mod

    @staticmethod
    def _resolve_subpanel_slug(info: str) -> str:
        """Map an additional-info option string to its deterministic slug."""
        match info:
            case (
                "Monopolar Review & Lead Map"
                | "Monopolar Review (MCR) & Lead Map"
            ):
                return "mcr"
            case "Spectrogram":
                return "spectrogram"
            case "Scalogram":
                return "scalogram"
            case (
                "Beta Burst & FOOOF Peak Trends"
                | "Oscillatory Burst & FOOOF Peak Trends"
                | "Aperiodic (1/f) Peak Fit & Oscillatory Burst Quantification"
            ):
                return "burst-fooof"
            case "Cross-Frequency Coupling":
                return "cfc"
            case "Adaptive Stimulation Threshold Zone Residency":
                return "adbs-residency"
            case "Peri-Event LFP Response":
                return "peri-event"
            case (
                "Circadian Actigraphy Heatmap"
                | "2D Circadian Actigraphy Heatmap"
            ):
                return "circadian"
            case (
                "Patient Event Frequency Snapshot Spectrum"
                | "Patient Event Frequency Snapshot Spectrum (PSD)"
            ):
                return "event-psd"
            case _:
                raw_slug = str(info or "sub").lower()
                return re.sub(r"[^a-z0-9]+", "-", raw_slug).strip("-") or "sub"

    def _emit_subpanel_anchor(
        self,
        display_name: str,
        sub_slug: str,
        i18n_key: str,
        default_lbl: str,
        remove_spec: tuple[Any, ...] | None = None,
    ) -> None:
        """Emit a smooth-scroll sub-panel anchor and register it for sidebar."""
        if not hasattr(self._view, "display_subpanel_anchor"):
            return
        anc_id = self._view.display_subpanel_anchor(display_name, sub_slug)
        if anc_id:
            self._rendered_subanchors.setdefault(display_name, []).append(
                (i18n_key, default_lbl, anc_id, remove_spec)
            )

    @staticmethod
    def _flatten_pipeline_channels(
        pipeline_data: list[dict[str, Any]],
    ) -> list[tuple[str, str, dict[str, Any], str]]:
        """Flatten `pipeline_data` into `(key, channel, ch_dict, rec_label)`."""
        flat: list[tuple[str, str, dict[str, Any], str]] = []
        for idx, rec in enumerate(pipeline_data or []):
            if not isinstance(rec, dict):
                continue
            r_key = str(rec.get("key", f"Record-{idx}"))
            for ch_name, ch_val in rec.items():
                if ch_name == "key" or not isinstance(ch_val, dict):
                    continue
                rec_lbl = str(ch_val.get("RecLabel", "") or "")
                flat.append((r_key, str(ch_name), ch_val, rec_lbl))
        return flat

    def _resolve_active_subpanel_channel(
        self,
        pipeline_data: list[dict[str, Any]],
        panel_kpref: str,
    ) -> tuple[list[tuple[str, str, dict[str, Any], str]], int] | None:
        """Return `(flat_channels, active_idx)` when >2 channels use tabs."""
        view_cls_mod = getattr(type(self._view), "__module__", "") or ""
        if view_cls_mod.startswith("unittest"):
            return None
        use_mock_fn = getattr(self._view, "_use_legacy_mocked_tabs", None)
        if callable(use_mock_fn) and use_mock_fn():
            return None
        peek_fn = getattr(self._view, "peek_active_channel_idx", None)
        if not callable(peek_fn):
            return None
        flat = self._flatten_pipeline_channels(pipeline_data)
        if len(flat) <= 2:
            return None
        raw_idx = peek_fn(panel_kpref, len(flat))
        if not isinstance(raw_idx, int) or isinstance(raw_idx, bool):
            return None
        act_idx = min(max(0, raw_idx), len(flat) - 1)
        return flat, act_idx

    @staticmethod
    def _build_single_channel_list_result(
        flat_channels: list[tuple[str, str, dict[str, Any], str]],
        act_idx: int,
        act_items: list[dict[str, Any]] | None,
    ) -> list[dict[str, Any]]:
        """Embed active-channel result at `act_idx` with lightweight stubs."""
        out: list[dict[str, Any]] = []
        active_entry = (
            act_items[0]
            if isinstance(act_items, list)
            and act_items
            and isinstance(act_items[0], dict)
            else None
        )
        for idx, (r_key, ch_name, _, rec_lbl) in enumerate(flat_channels):
            if idx == act_idx:
                if active_entry is not None:
                    out.append(active_entry)
                else:
                    out.append(
                        {
                            "key": r_key,
                            "channel": ch_name,
                            "rec_label": rec_lbl,
                            "_empty_active": True,
                        }
                    )
            else:
                out.append(
                    {
                        "key": r_key,
                        "channel": ch_name,
                        "rec_label": rec_lbl,
                        "_lazy_stub": True,
                    }
                )
        return out

    def _render_tf_subpanel_fragment(
        self,
        *,
        is_scalogram: bool,
        display_name: str,
        pipeline_data: list[dict[str, Any]],
        store: SessionStateStore,
        active_fooof_data: Any,
        burst_params_pre: dict[str, Any] | None,
        active_bandpass_params: dict[str, Any] | None,
        precomp_mod: dict[str, Any],
        subpanel_state: dict[str, Any],
    ) -> None:
        """Render Spectrogram or Scalogram inside a per-panel fragment."""
        title_str = "Scalogram" if is_scalogram else "Spectrogram"
        slug = "scalogram" if is_scalogram else "spectrogram"
        tf_kpref = f"{display_name}_{slug}"
        state_key = f"active_{slug}_params"
        precomp_key = f"{slug}_plot_data"
        banner_msg = (
            "Loading & computing Continuous Wavelet "
            "Scalogram data — please wait..."
            if is_scalogram
            else "Loading & computing Spectrogram data — please wait..."
        )

        def _body() -> None:
            tf_rec = FlightRecorder(st.session_state)
            tf_sens = collect_sensitive_terms_from_model(self._model)
            self._view.display_markdown(f"##### {title_str}")
            tf_params = (
                self._view.display_scalogram_settings(tf_kpref)
                if is_scalogram
                else self._view.display_spectrogram_settings(tf_kpref)
            )
            subpanel_state[state_key] = tf_params
            self._sync_streaming_fragment_export_state(
                display_name, subpanel_state, precomp_mod
            )
            loading_banner = self._view.display_loading_banner(banner_msg)
            try:
                if is_scalogram:
                    self._model.update_scalogram_params(tf_params)
                    getter_fn = self._model.get_brainsense_scalogram_data
                else:
                    self._model.update_spectrogram_params(tf_params)
                    getter_fn = self._model.get_brainsense_spectrogram_data
                active_target_band = self._resolve_active_target_band(
                    display_name,
                    store,
                    active_mcr_params=subpanel_state["active_mcr_params"],
                    burst_params=subpanel_state["active_burst_params"]
                    or burst_params_pre,
                )
                model_kw: dict[str, Any] = {}
                if _callable_accepts_kwarg(getter_fn, "target_band"):
                    model_kw["target_band"] = active_target_band
                tf_slice = self._resolve_active_subpanel_channel(
                    pipeline_data, tf_kpref
                )
                with tf_rec.track_stage(
                    f"{display_name}.{slug}",
                    meta={"n_records": len(pipeline_data)},
                    sensitive_terms=tf_sens,
                ):
                    if tf_slice is not None:
                        flat_tf, act_tf_idx = tf_slice
                        tk_k, tk_ch, tk_d, _ = flat_tf[act_tf_idx]
                        act_tf_res = getter_fn(
                            [{"key": tk_k, tk_ch: tk_d}], **model_kw
                        )
                        plot_data = self._build_single_channel_list_result(
                            flat_tf, act_tf_idx, act_tf_res
                        )
                    else:
                        plot_data = getter_fn(pipeline_data, **model_kw)
                precomp_mod[precomp_key] = plot_data
                self._sync_streaming_fragment_export_state(
                    display_name, subpanel_state, precomp_mod
                )
                loading_banner.empty()
                view_kwargs: dict[str, Any] = (
                    {"fooof_data": active_fooof_data}
                    if active_fooof_data is not None
                    else {}
                )
                if _callable_accepts_kwarg(
                    self._view.display_brainsense_time_frequency_map,
                    "target_band",
                ):
                    view_kwargs["target_band"] = active_target_band
                if _callable_accepts_kwarg(
                    self._view.display_brainsense_time_frequency_map,
                    "key_prefix",
                ):
                    view_kwargs["key_prefix"] = tf_kpref
                self._view.display_brainsense_time_frequency_map(
                    plot_data,
                    title_str=title_str,
                    colorscale=tf_params.get("colorscale", "Turbo"),
                    bandpass_params=active_bandpass_params,
                    **view_kwargs,
                )
            finally:
                loading_banner.empty()

        self._run_panel_fragment(
            f"{display_name}_{slug}",
            _body,
            panel_name=f"{display_name} :: {title_str}",
            stage_data=pipeline_data,
            key_suffix=f"{display_name}_{title_str}",
        )

    def _render_fooof_burst_subpanel_fragment(
        self,
        *,
        info: str,
        display_name: str,
        pipeline_data: list[dict[str, Any]],
        active_fooof_data: Any,
        burst_params_pre: dict[str, Any] | None,
        precomp_mod: dict[str, Any],
        subpanel_state: dict[str, Any],
        has_tf_consumer: bool,
    ) -> None:
        """Render FOOOF & Burst panel inside a per-panel `@st.fragment`."""
        n_ch_sub = max(
            16,
            sum(
                len([k for k in r if k != "key"])
                for r in (pipeline_data or [])
                if isinstance(r, dict)
            ),
        )
        burst_kw = (
            {"n_channels": n_ch_sub}
            if _callable_accepts_kwarg(
                self._view.display_beta_burst_settings, "n_channels"
            )
            else {}
        )
        fooof_frag_cache: dict[str, Any] = {
            "params": copy.deepcopy(burst_params_pre),
            "data": active_fooof_data,
        }

        def _body() -> None:
            fb_rec = FlightRecorder(st.session_state)
            fb_sens = collect_sensitive_terms_from_model(self._model)
            self._view.display_markdown(
                "##### Aperiodic (1/f) Peak Fit & "
                "Oscillatory Burst Quantification"
            )
            burst_params = self._view.display_beta_burst_settings(
                display_name + "_beta_burst",
                **burst_kw,
            )
            subpanel_state["active_burst_params"] = burst_params
            self._sync_streaming_fragment_export_state(
                display_name, subpanel_state, precomp_mod
            )
            cached_data = fooof_frag_cache["data"]
            params_unchanged = (
                cached_data is not None
                and burst_params == fooof_frag_cache["params"]
            )
            if (
                not params_unchanged
                and has_tf_consumer
                and is_active_streamlit_fragment_rerun()
                and cached_data is not None
            ):
                fooof_frag_cache["params"] = copy.deepcopy(burst_params)
                st.rerun()
            burst_loading_banner = (
                None
                if params_unchanged and is_active_streamlit_fragment_rerun()
                else self._view.display_loading_banner(
                    "Loading & computing Aperiodic (1/f) Peak Fit & "
                    "Oscillatory Burst Quantification — please wait..."
                )
            )
            try:
                if params_unchanged:
                    beta_burst_data = cached_data
                else:
                    with fb_rec.track_stage(
                        f"{display_name}.fooof_burst",
                        meta={"n_records": len(pipeline_data)},
                        sensitive_terms=fb_sens,
                    ):
                        beta_burst_data = (
                            self._model.get_brainsense_beta_burst_data(
                                pipeline_data,
                                burst_params,
                            )
                        )
                    fooof_frag_cache["params"] = copy.deepcopy(burst_params)
                    fooof_frag_cache["data"] = beta_burst_data
                fb_rec.record_step_data(
                    f"{display_name}.fooof_burst",
                    beta_burst_data,
                    sensitive_terms=fb_sens,
                )
                precomp_mod["beta_burst_data"] = beta_burst_data
                self._sync_streaming_fragment_export_state(
                    display_name, subpanel_state, precomp_mod
                )
                if burst_loading_banner is not None:
                    burst_loading_banner.empty()
                self._view.display_beta_burst_and_fooof_trends(
                    beta_burst_data,
                    key_prefix=display_name + "_beta_burst",
                )
            finally:
                if burst_loading_banner is not None:
                    burst_loading_banner.empty()

        self._run_panel_fragment(
            f"{display_name}_fooof_burst",
            _body,
            panel_name=f"{display_name} :: {info}",
            stage_data=pipeline_data,
            key_suffix=f"{display_name}_{info}",
        )

    def _render_pac2d_subpanel_fragment(
        self,
        *,
        display_name: str,
        pipeline_data: list[dict[str, Any]],
        precomp_mod: dict[str, Any],
        subpanel_state: dict[str, Any],
    ) -> None:
        """Render 2D Cross-Frequency Coupling comodulogram in a fragment."""

        def _body() -> None:
            pac_rec = FlightRecorder(st.session_state)
            pac_sens = collect_sensitive_terms_from_model(self._model)
            self._view.display_markdown("##### Cross-Frequency Coupling")
            pac2d_params = self._view.display_2d_pac_settings(
                display_name + "_pac2d"
            )
            subpanel_state["active_pac2d_params"] = pac2d_params
            self._sync_streaming_fragment_export_state(
                display_name, subpanel_state, precomp_mod
            )
            pac_loading_banner = self._view.display_loading_banner(
                "Loading & computing 2D Cross-Frequency Coupling "
                "Comodulogram — please wait..."
            )
            try:
                self._model.update_pac_2d_params(pac2d_params)
                pac_slice = self._resolve_active_subpanel_channel(
                    pipeline_data, f"{display_name}_pac2d_pac2d"
                )
                with pac_rec.track_stage(
                    f"{display_name}.cfc_2d",
                    meta={"n_records": len(pipeline_data)},
                    sensitive_terms=pac_sens,
                ):
                    if pac_slice is not None:
                        flat_pac, act_pac_idx = pac_slice
                        avg_tbl = st.session_state.get(
                            f"{display_name}_pac2d_pac_avg_session_table"
                        )
                        edited_rows = (
                            avg_tbl.get("edited_rows", {})
                            if isinstance(avg_tbl, dict)
                            else {}
                        )
                        extra_pac = {
                            int(r_i)
                            for r_i, diff in (edited_rows or {}).items()
                            if isinstance(diff, dict)
                            and diff.get("Include in Average?") is True
                            and str(r_i).isdigit()
                            and 0 <= int(r_i) < len(flat_pac)
                        }
                        comp_pac: dict[int, dict[str, Any]] = {}
                        for p_idx in sorted({act_pac_idx, *extra_pac}):
                            pk_k, pk_ch, pk_d, pk_rl = flat_pac[p_idx]
                            one_pac = self._model.get_brainsense_2d_pac_data(
                                [{"key": pk_k, pk_ch: pk_d}]
                            )
                            indiv_one = (
                                one_pac.get("individual", [])
                                if isinstance(one_pac, dict)
                                else []
                            )
                            comp_pac[p_idx] = (
                                indiv_one[0]
                                if indiv_one and isinstance(indiv_one[0], dict)
                                else {
                                    "key": pk_k,
                                    "channel": pk_ch,
                                    "rec_label": pk_rl,
                                    "_empty_active": True,
                                }
                            )
                        pac2d_data = {
                            "individual": [
                                comp_pac[i]
                                if i in comp_pac
                                else {
                                    "key": fk,
                                    "channel": fch,
                                    "rec_label": frl,
                                    "_lazy_stub": True,
                                }
                                for i, (fk, fch, _, frl) in enumerate(flat_pac)
                            ]
                        }
                    else:
                        pac2d_data = self._model.get_brainsense_2d_pac_data(
                            pipeline_data
                        )
                precomp_mod["pac2d_data"] = pac2d_data
                self._sync_streaming_fragment_export_state(
                    display_name, subpanel_state, precomp_mod
                )
                pac_loading_banner.empty()
                self._view.display_2d_pac_comodulogram(
                    pac2d_data,
                    colorscale=pac2d_params.get("colorscale", "Turbo"),
                    key_prefix=display_name + "_pac2d",
                )
            finally:
                pac_loading_banner.empty()

        self._run_panel_fragment(
            f"{display_name}_pac2d",
            _body,
            panel_name=f"{display_name} :: Cross-Frequency Coupling (2D)",
            stage_data=pipeline_data,
            key_suffix=f"{display_name}_pac2d",
        )

    def _render_cfc1d_subpanel_fragment(
        self,
        *,
        display_name: str,
        pipeline_data: list[dict[str, Any]],
        precomp_mod: dict[str, Any],
        subpanel_state: dict[str, Any],
    ) -> None:
        """Render Time-Resolved Cross-Frequency Coupling inside a fragment."""

        def _body() -> None:
            cfc_rec = FlightRecorder(st.session_state)
            cfc_sens = collect_sensitive_terms_from_model(self._model)
            self._view.display_markdown(
                "###### Time-Resolved Cross-Frequency Coupling"
            )
            cfc_params = self._view.display_cfc_settings(display_name + "_cfc")
            subpanel_state["active_cfc_params"] = cfc_params
            self._sync_streaming_fragment_export_state(
                display_name, subpanel_state, precomp_mod
            )
            if cfc_params.get("valid", True):
                cfc_loading_banner = self._view.display_loading_banner(
                    "Loading & computing Time-Resolved Cross-Frequency "
                    "Coupling — please wait..."
                )
                try:
                    self._model.update_cfc_params(cfc_params)
                    cfc_slice = self._resolve_active_subpanel_channel(
                        pipeline_data, f"{display_name}_cfc_cfc1d"
                    )
                    with cfc_rec.track_stage(
                        f"{display_name}.cfc_time",
                        meta={"n_records": len(pipeline_data)},
                        sensitive_terms=cfc_sens,
                    ):
                        if cfc_slice is not None:
                            flat_cfc, act_cfc_idx = cfc_slice
                            cf_k, cf_ch, cf_d, _ = flat_cfc[act_cfc_idx]
                            act_cfc_res = self._model.get_brainsense_cfc_data(
                                [{"key": cf_k, cf_ch: cf_d}]
                            )
                            brainsense_cfc_plot_data = (
                                self._build_single_channel_list_result(
                                    flat_cfc, act_cfc_idx, act_cfc_res
                                )
                            )
                        else:
                            brainsense_cfc_plot_data = (
                                self._model.get_brainsense_cfc_data(
                                    pipeline_data
                                )
                            )
                    precomp_mod["cfc_plot_data"] = brainsense_cfc_plot_data
                    self._sync_streaming_fragment_export_state(
                        display_name, subpanel_state, precomp_mod
                    )
                    cfc_loading_banner.empty()
                    self._view.display_cfc_heatmap(
                        brainsense_cfc_plot_data,
                        key_prefix=display_name + "_cfc",
                    )
                finally:
                    cfc_loading_banner.empty()

        self._run_panel_fragment(
            f"{display_name}_cfc1d",
            _body,
            panel_name=f"{display_name} :: Time-Resolved CFC",
            stage_data=pipeline_data,
            key_suffix=f"{display_name}_cfc1d",
        )

    def _render_streaming_subpanel(
        self,
        info: str,
        display_name: str,
        pipeline_data: list[dict[str, Any]],
        store: SessionStateStore,
        active_fooof_data: Any,
        burst_params_pre: dict[str, Any] | None,
        active_bandpass_params: dict[str, Any] | None,
        precomp_mod: dict[str, Any],
        subpanel_state: dict[str, Any],
        has_tf_consumer: bool = False,
    ) -> None:
        """Render an isolated streaming/survey spectral analysis sub-panel."""
        add_info_key = display_name + "brainsense_additional_info"
        sub_rec = FlightRecorder(st.session_state)
        sub_sens = collect_sensitive_terms_from_model(self._model)
        match info:
            case (
                "Monopolar Review & Lead Map"
                | "Monopolar Review (MCR) & Lead Map"
            ):
                self._emit_subpanel_anchor(
                    display_name,
                    "mcr",
                    "sidebar.sub_mcr",
                    "Monopolar Review & Lead Map",
                    remove_spec=(
                        "multi",
                        add_info_key,
                        (
                            "Monopolar Review & Lead Map",
                            "Monopolar Review (MCR) & Lead Map",
                        ),
                    ),
                )
                self._view.display_markdown("##### Monopolar Review & Lead Map")
                mcr_params = self._view.display_monopolar_review_settings(
                    display_name + "_mcr"
                )
                subpanel_state["active_mcr_params"] = mcr_params
                self._sync_streaming_fragment_export_state(
                    display_name, subpanel_state, precomp_mod
                )
                mcr_loading_banner = self._view.display_loading_banner(
                    "Loading & computing Monopolar Review & Lead Map "
                    "— please wait..."
                )
                try:
                    with sub_rec.track_stage(
                        f"{display_name}.monopolar_review",
                        meta={"n_records": len(pipeline_data)},
                        sensitive_terms=sub_sens,
                    ):
                        mcr_data = self._compute_monopolar_review(
                            pipeline_data, mcr_params
                        )
                    if isinstance(mcr_data, dict):
                        mcr_data = dict(mcr_data)
                        triage_rep = (
                            getattr(self, "_clinical_triage_report", None) or {}
                        )
                        mcr_data["flagged_contacts_by_hemi"] = triage_rep.get(
                            "flagged_contacts_by_hemi", {}
                        )
                    archived_exp = self._get_snapshot_archived_mcr(display_name)
                    if archived_exp is not None:
                        precomp_mod["archived_mcr_data"] = copy.deepcopy(
                            archived_exp
                        )
                        self._export_context.setdefault(
                            "precomputed_plot_data", {}
                        ).setdefault("archived_mcr", {})[
                            display_name
                        ] = copy.deepcopy(archived_exp)
                    precomp_mod["mcr_data"] = mcr_data
                    precomp_mod["mcr_ranking"] = mcr_data
                    self._sync_streaming_fragment_export_state(
                        display_name, subpanel_state, precomp_mod
                    )
                    self._export_context.setdefault(
                        "precomputed_plot_data", {}
                    ).setdefault("mcr", {})[display_name] = mcr_data
                    if archived_exp is not None:
                        self._view.display_archived_experimental_mcr_readonly(
                            archived_exp, raw_inputs_absent=False
                        )
                    self._view.display_monopolar_review_ranking(
                        mcr_data,
                        key_prefix=display_name + "_mcr",
                    )
                finally:
                    mcr_loading_banner.empty()

            case "Spectrogram":
                self._emit_subpanel_anchor(
                    display_name,
                    "spectrogram",
                    "sidebar.sub_spectrogram",
                    "Spectrogram",
                    remove_spec=("multi", add_info_key, ("Spectrogram",)),
                )
                self._render_tf_subpanel_fragment(
                    is_scalogram=False,
                    display_name=display_name,
                    pipeline_data=pipeline_data,
                    store=store,
                    active_fooof_data=active_fooof_data,
                    burst_params_pre=burst_params_pre,
                    active_bandpass_params=active_bandpass_params,
                    precomp_mod=precomp_mod,
                    subpanel_state=subpanel_state,
                )

            case "Scalogram":
                self._emit_subpanel_anchor(
                    display_name,
                    "scalogram",
                    "sidebar.sub_scalogram",
                    "Scalogram",
                    remove_spec=("multi", add_info_key, ("Scalogram",)),
                )
                self._render_tf_subpanel_fragment(
                    is_scalogram=True,
                    display_name=display_name,
                    pipeline_data=pipeline_data,
                    store=store,
                    active_fooof_data=active_fooof_data,
                    burst_params_pre=burst_params_pre,
                    active_bandpass_params=active_bandpass_params,
                    precomp_mod=precomp_mod,
                    subpanel_state=subpanel_state,
                )

            case (
                "Beta Burst & FOOOF Peak Trends"
                | "Oscillatory Burst & FOOOF Peak Trends"
                | "Aperiodic (1/f) Peak Fit & Oscillatory Burst Quantification"
            ):
                self._emit_subpanel_anchor(
                    display_name,
                    "burst-fooof",
                    "sidebar.sub_burst_fooof",
                    "1/f & Burst Analysis",
                    remove_spec=(
                        "multi",
                        add_info_key,
                        (
                            "Beta Burst & FOOOF Peak Trends",
                            "Oscillatory Burst & FOOOF Peak Trends",
                            "Aperiodic (1/f) Peak Fit & "
                            "Oscillatory Burst Quantification",
                        ),
                    ),
                )
                self._render_fooof_burst_subpanel_fragment(
                    info=info,
                    display_name=display_name,
                    pipeline_data=pipeline_data,
                    active_fooof_data=active_fooof_data,
                    burst_params_pre=burst_params_pre,
                    precomp_mod=precomp_mod,
                    subpanel_state=subpanel_state,
                    has_tf_consumer=has_tf_consumer,
                )

            case "Cross-Frequency Coupling":
                self._emit_subpanel_anchor(
                    display_name,
                    "cfc",
                    "sidebar.sub_cfc",
                    "Cross-Frequency Coupling",
                    remove_spec=(
                        "multi",
                        add_info_key,
                        ("Cross-Frequency Coupling",),
                    ),
                )
                cfc_slug = re.sub(
                    r"[^a-zA-Z0-9_]+", "_", display_name.lower()
                ).strip("_")
                with st.container(key=f"_sub_panel_cfc2d_{cfc_slug}"):
                    self._render_pac2d_subpanel_fragment(
                        display_name=display_name,
                        pipeline_data=pipeline_data,
                        precomp_mod=precomp_mod,
                        subpanel_state=subpanel_state,
                    )
                st.divider()
                with st.container(key=f"_sub_panel_cfc1d_{cfc_slug}"):
                    self._render_cfc1d_subpanel_fragment(
                        display_name=display_name,
                        pipeline_data=pipeline_data,
                        precomp_mod=precomp_mod,
                        subpanel_state=subpanel_state,
                    )

    @staticmethod
    def _read_pats_widget_state(field_name: str) -> dict:
        """
        Pre-read current PATS widget state from st.session_state via typed
        SessionStateStore
        before rendering display_ecg_removal so diagnostics and downstream
        pipeline data are
        computed synchronously in a single pass without mid-pipeline st.rerun().
        """
        return (
            SessionStateStore(st.session_state)
            .read_pats_widget_config(field_name)
            .to_dict()
        )

    @staticmethod
    def _read_stim_artifact_widget_state(field_name: str) -> dict:
        """
        Pre-read current Stimulation Artifact Removal (PARRM) widget state from
        st.session_state via typed SessionStateStore before rendering
        display_stim_artifact_removal.
        """
        return (
            SessionStateStore(st.session_state)
            .read_stim_artifact_widget_config(field_name)
            .to_dict()
        )

    @staticmethod
    def _filter_pipeline_channels(data: list, selected_channels: list) -> list:
        """
        Return a copy of *data* keeping only channels listed in
        *selected_channels*.
        Records that end up with no channels are dropped.
        """
        if not selected_channels:
            return data
        result = []
        for record in data:
            filtered = {"key": record.get("key")}
            for ch in list(record.keys()):
                if ch == "key":
                    continue
                if ch in selected_channels:
                    filtered[ch] = record[ch]
            if any(k != "key" for k in filtered):
                result.append(filtered)
        return result

    @staticmethod
    def _evict_deselected_panel_caches(
        selected_data: list[str], store: SessionStateStore
    ) -> None:
        """Evict heavy RAM buffers when panels or denoising steps close."""
        sel_set = set(selected_data or [])
        timeline_mods = {
            "LFP Timeline",
            "Chronic LFP Timeline (Trend Logs)",
            "LFP Trend Logs",
        }
        if sel_set.isdisjoint(timeline_mods):
            store.clear_timeline_figure_cache()

        stream_mods = {
            "BrainSense Streaming",
            "Indefinite Streaming",
            "BrainSense Survey",
            "LFP Montage Time Domain (Brainsense Surveys)",
            "Calibration Tests",
        }
        active_streams = sel_set & stream_mods
        if not active_streams:
            store.clear_ecg_cache()
            store.clear_stim_cache()
            return

        any_ecg = False
        any_stim = False
        for smod in active_streams:
            denoise_sel = st.session_state.get(f"{smod}display_denoising") or []
            if "ECG Removal" in denoise_sel or st.session_state.get(
                f"{smod}_ecg_removal"
            ):
                any_ecg = True
            if (
                "Stimulation Artifact Removal" in denoise_sel
                or st.session_state.get(f"{smod}_stim_artifact_removal")
            ):
                any_stim = True
        if not any_ecg:
            store.clear_ecg_cache()
        if not any_stim:
            store.clear_stim_cache()

    def _handle_lfp_timeline_data(
        self,
        display_name: str,
        dataset_fingerprint: tuple[Any, ...],
        store: SessionStateStore,
    ) -> None:
        self._view.display_header(display_name)
        active_thresholds = self._model.get_lfp_threshold_in_active_group()
        has_active_thresholds = bool(active_thresholds)

        # ── Single-Row 5-Column Workbench Toolbar ──
        (
            tb_col_scope,
            tb_col_win,
            tb_col_filt,
            tb_col_events,
            tb_col_layers,
        ) = st.columns(
            [3.8, 2.2, 2.0, 2.0, 2.0],
            vertical_alignment="bottom",
        )

        with tb_col_filt:
            with self._view.popover_or_expander(
                ":material/filter_alt: Data Filters"
            ):
                selected_dates = self._view.display_date_filter(
                    self._model.get_lfp_log_dates(display_name),
                    display_name + "_date_filter",
                    inline=True,
                )
                self._model.update_selected_lfp_dates(selected_dates)
                st.markdown("---")
                lfp_trend_outlier_threshold = (
                    self._view.display_outlier_removal(
                        display_name, inline=True
                    )
                )
                st.markdown("---")
                gap_thresh = st.number_input(
                    "Session gap threshold (hours)",
                    min_value=0.25,
                    max_value=48.0,
                    value=float(
                        st.session_state.get(
                            "cfg_gap_threshold_hours",
                            GAP_THRESHOLD_HOURS,
                        )
                    ),
                    step=0.5,
                    key="cfg_gap_threshold_hours",
                    help=(
                        "Gaps longer than this will break "
                        "the LFP/Amplitude trace so "
                        "different sessions aren't "
                        "connected by a line."
                    ),
                )

        all_timeline_events = self._model.get_event_log_dates(
            snapshot_only=False,
            filter_by_selected_dates=True,
        )
        with tb_col_events:
            with self._view.popover_or_expander(
                ":material/flag: Event Markers"
            ):
                st.markdown(
                    "**:material/flag: Patient Event Marker Selection**"
                )
                selected_events = self._view.display_table_filter(
                    all_timeline_events,
                    display_name + "_event_marker_selection",
                )
        st.session_state[KEY_LFP_SELECTED_EVENTS] = selected_events
        self._export_context["lfp_selected_dates"] = (
            list(selected_dates) if selected_dates else []
        )
        self._export_context["lfp_selected_events"] = selected_events

        with tb_col_layers:
            with self._view.popover_or_expander(":material/tune: Chart Layers"):
                use_subplots = self._view.display_lfp_subplots_toggle(
                    key=display_name
                )
                if has_active_thresholds:
                    show_thresholds = self._view.display_lfp_threshold_toggle(
                        key=display_name
                    )
                    show_amp_limits = self._view.display_lfp_amp_limits_toggle(
                        key=display_name
                    )
                else:
                    show_thresholds = False
                    show_amp_limits = False
                    st.caption(
                        ":material/info: No adaptive sensing thresholds "
                        "configured for active group."
                    )
                show_rolling_trend = (
                    self._view.display_lfp_rolling_trend_toggle(
                        key=display_name
                    )
                )
                smooth_window = "24h"
                smooth_method = "median"
                if show_rolling_trend:
                    smooth_window, smooth_method = (
                        self._view.display_lfp_smoothing_controls(
                            key=display_name, inline=True
                        )
                    )
                st.markdown("---")
                collapse_gaps = st.checkbox(
                    "Collapse multi-day gaps (>48h)",
                    value=True,
                    key=display_name + "_collapse_gaps_toggle",
                    help=(
                        "Compress multi-day or multi-month recording gaps "
                        "(>48 hours) between visits so all longitudinal "
                        "episodes display compactly side-by-side."
                    ),
                )
                show_rangeslider = st.checkbox(
                    "Timeline scrubber",
                    value=True,
                    key=display_name + "_rangeslider_toggle",
                    help=(
                        "Display an interactive mini overview scrubber track "
                        "at the bottom of the chart."
                    ),
                )

        # ── Tier 1 Cache: Extracted & Filtered Plot Data ──
        tz_off_min = sanitize_utc_offset_minutes(
            st.session_state.get(KEY_DISPLAY_TZ_OFFSET_MIN, 0)
        )
        data_cache_key = (
            dataset_fingerprint,
            display_name,
            tuple(selected_dates) if selected_dates else None,
            lfp_trend_outlier_threshold,
            gap_thresh,
            tz_off_min,
        )
        snap_lfp_precomp = (
            (
                getattr(self._model, "snapshot_precomputed", {}).get(
                    display_name
                )
                or getattr(self._model, "snapshot_precomputed", {}).get(
                    "LFP Timeline"
                )
            )
            if getattr(self._model, "is_snapshot_mode", False)
            else None
        )
        current_lfp_sig = {
            "selected_dates": list(selected_dates) if selected_dates else [],
            "outlier_threshold": lfp_trend_outlier_threshold,
            "gap_threshold_hours": gap_thresh,
            "utc_offset_minutes": tz_off_min,
        }
        cached_lfp_plot = store.get_lfp_timeline_cache(data_cache_key)
        if cached_lfp_plot is not None:
            lfp_log_plot_data = cached_lfp_plot
            plot_data_to_show = lfp_log_plot_data
        elif (
            isinstance(snap_lfp_precomp, dict)
            and snap_lfp_precomp.get("param_signature") == current_lfp_sig
            and snap_lfp_precomp.get("lfp_log_plot_data") is not None
        ):
            lfp_log_plot_data = snap_lfp_precomp["lfp_log_plot_data"]
            plot_data_to_show = lfp_log_plot_data
            store.set_lfp_timeline_cache(data_cache_key, plot_data_to_show)
        else:
            params = {
                "selected_dates": selected_dates,
                "active_threshold": active_thresholds,
                "outlier_threshold": lfp_trend_outlier_threshold,
                "gap_threshold_hours": gap_thresh,
                "raw_json": self._model.json_data,
                "utc_offset_minutes": tz_off_min,
            }
            lfp_extract_banner = self._view.display_loading_banner(
                "Loading & computing LFP Timeline records — please wait..."
            )
            try:
                with FlightRecorder(st.session_state).track_stage(
                    f"{display_name}.timeline_extract",
                    sensitive_terms=collect_sensitive_terms_from_model(
                        self._model
                    ),
                ):
                    lfp_log_plot_data = self._model.get_data(
                        display_name, **params
                    )
            finally:
                lfp_extract_banner.empty()
            plot_data_to_show = lfp_log_plot_data
            store.set_lfp_timeline_cache(data_cache_key, plot_data_to_show)

        FlightRecorder(st.session_state).record_step_data(
            f"{display_name}.extract",
            plot_data_to_show,
            sensitive_terms=collect_sensitive_terms_from_model(self._model),
        )

        x_range = None
        has_timeline_pts = bool(
            plot_data_to_show
            and any(d.get("DateTime") for d in plot_data_to_show)
        )
        nav_res = None
        if not has_timeline_pts:
            st.warning(
                ":material/warning: No Timeline records available for the "
                "selected dates or filter criteria."
            )
        else:
            nav_res = self._view.display_timeline_navigation_controls(
                plot_data_to_show,
                key=display_name,
                scope_col=tb_col_scope,
                win_col=tb_col_win,
                show_rangeslider_override=show_rangeslider,
            )

        disp_all_events = DataProcessor.shift_event_logs_for_display(
            all_timeline_events, utc_offset_minutes=tz_off_min
        )
        if (
            tz_off_min != 0
            and isinstance(selected_events, pd.DataFrame)
            and not selected_events.empty
        ):
            disp_selected_events: Any = pd.DataFrame(
                DataProcessor.shift_event_logs_for_display(
                    selected_events.to_dict(orient="records"),
                    utc_offset_minutes=tz_off_min,
                )
            )
        else:
            disp_selected_events = selected_events

        is_cmp_timeline = False
        cmp_target_sess = None
        if has_timeline_pts and nav_res is not None:
            is_cmp_timeline = nav_res.get("mode") == "compare"
            cmp_target_sess = (
                nav_res.get("session_b") if is_cmp_timeline else None
            )
            if is_cmp_timeline:
                lfp_cmp_banner = self._view.display_loading_banner(
                    "Loading & rendering side-by-side episode comparison — "
                    "please wait..."
                )
                try:
                    self._view.display_side_by_side_episodes(
                        plot_data_to_show,
                        session_a=nav_res["session_a"],
                        session_b=nav_res["session_b"],
                        sync_y=nav_res.get("sync_y", True),
                        selected_events=disp_selected_events,
                        use_subplots=use_subplots,
                        show_thresholds=show_thresholds,
                        show_amp_limits=show_amp_limits,
                        show_rolling_trend=show_rolling_trend,
                        smooth_window=smooth_window,
                        smooth_method=smooth_method,
                        key=display_name + "_comp",
                    )
                finally:
                    lfp_cmp_banner.empty()
            else:
                x_range, show_rangeslider = nav_res
                lfp_plot_banner = self._view.display_loading_banner(
                    "Loading & rendering LFP Timeline plot — please wait..."
                )
                try:
                    self._view.display_lfp_trend_logs(
                        plot_data_to_show,
                        disp_selected_events,
                        use_subplots=use_subplots,
                        show_thresholds=show_thresholds,
                        show_amp_limits=show_amp_limits,
                        x_range=x_range,
                        show_rangeslider=show_rangeslider,
                        show_rolling_trend=show_rolling_trend,
                        smooth_window=smooth_window,
                        smooth_method=smooth_method,
                        collapse_gaps=collapse_gaps,
                    )
                finally:
                    lfp_plot_banner.empty()

        lfp_precomp_entry = {
            "param_signature": current_lfp_sig,
            "lfp_log_plot_data": plot_data_to_show,
            "active_thresholds": active_thresholds,
        }

        # Flush Docked Lens Bar: Residency, Peri-Event, Circadian & Event PSD
        n_tl_events = (
            len(all_timeline_events) if all_timeline_events is not None else 0
        )
        n_snap_events = 0
        lfp_additional_info = []
        if lfp_log_plot_data:
            lfp_additional_info = [
                "Adaptive Stimulation Threshold Zone Residency"
            ]
            if n_tl_events > 0:
                lfp_additional_info.append("Peri-Event LFP Response")
            lfp_additional_info.append("Circadian Actigraphy Heatmap")
            all_snap_events = self._model.get_event_log_dates(
                snapshot_only=True,
                filter_by_selected_dates=True,
            )
            n_snap_events = (
                len(all_snap_events) if all_snap_events is not None else 0
            )
            if n_snap_events > 0:
                lfp_additional_info.append(
                    "Patient Event Frequency Snapshot Spectrum (PSD)"
                )
        self._view.timeline_lens_counts = {
            "Peri-Event LFP Response": n_tl_events,
            "Patient Event Frequency Snapshot Spectrum (PSD)": n_snap_events,
            "Patient Event Frequency Snapshot Spectrum": n_snap_events,
        }

        selected_lfp_additional_info = self._view.display_data_selection(
            "View Additional Information",
            lfp_additional_info,
            "LFP_additional_info",
        )
        self._export_context["lfp_timeline"] = {
            "selected_dates": list(selected_dates) if selected_dates else [],
            "selected_events": selected_events,
            "outlier_threshold": lfp_trend_outlier_threshold,
            "gap_threshold_hours": gap_thresh,
            "use_subplots": use_subplots,
            "show_thresholds": show_thresholds,
            "show_rolling_trend": show_rolling_trend,
            "smooth_window": smooth_window,
            "smooth_method": smooth_method,
            "collapse_gaps": collapse_gaps,
            "selected_additional_info": (
                list(selected_lfp_additional_info)
                if selected_lfp_additional_info
                else []
            ),
        }
        for idx_lfp, info in enumerate(selected_lfp_additional_info):
            sub_slug_lfp = self._resolve_subpanel_slug(info)
            sub_anc_lfp = (
                self._view.subpanel_anchor_id(display_name, sub_slug_lfp)
                if hasattr(self._view, "subpanel_anchor_id")
                else f"lfp_sub_{idx_lfp}"
            )
            with st.container(key=f"_sub_panel_box_{sub_anc_lfp}"):
                with self._isolated_panel_boundary(
                    f"{display_name} :: {info}",
                    stage_data=plot_data_to_show,
                    key_suffix=f"{display_name}_{info}",
                ):
                    self._render_timeline_subpanel(
                        info=info,
                        display_name=display_name,
                        plot_data_to_show=plot_data_to_show,
                        x_range=x_range,
                        selected_events=selected_events,
                        lfp_precomp_entry=lfp_precomp_entry,
                        all_timeline_events=disp_all_events,
                        display_selected_events=disp_selected_events,
                        is_compare_mode=is_cmp_timeline,
                        compare_target_session=cmp_target_sess,
                    )

        self._export_context.setdefault("precomputed_plot_data", {})[
            display_name
        ] = lfp_precomp_entry

    def _render_timeline_subpanel(
        self,
        info: str,
        display_name: str,
        plot_data_to_show: list[dict[str, Any]] | None,
        x_range: Any,
        selected_events: Any,
        lfp_precomp_entry: dict[str, Any],
        all_timeline_events: Any = None,
        display_selected_events: Any = None,
        is_compare_mode: bool = False,
        compare_target_session: dict[str, Any] | None = None,
    ) -> None:
        """Render an isolated Chronic LFP Timeline additional sub-panel."""
        match info:
            case "Adaptive Stimulation Threshold Zone Residency":
                self._emit_subpanel_anchor(
                    display_name,
                    "adbs-residency",
                    "sidebar.sub_adbs_residency",
                    "Threshold Residency & Output",
                    remove_spec=(
                        "multi",
                        "LFP_additional_info",
                        ("Adaptive Stimulation Threshold Zone Residency",),
                    ),
                )
                self._view.display_adbs_threshold_residency_panel(
                    plot_data_to_show,
                    x_range=x_range,
                    key=display_name + "_adbs_res",
                    is_compare_mode=is_compare_mode,
                    compare_target_session=compare_target_session,
                )
            case "Peri-Event LFP Response":
                self._emit_subpanel_anchor(
                    display_name,
                    "peri-event",
                    "sidebar.sub_peri_event",
                    "Peri-Event Response",
                    remove_spec=(
                        "multi",
                        "LFP_additional_info",
                        ("Peri-Event LFP Response",),
                    ),
                )
                self._view.display_peri_event_lfp_response_panel(
                    plot_data_to_show,
                    selected_events=(
                        display_selected_events
                        if display_selected_events is not None
                        else selected_events
                    ),
                    all_events=all_timeline_events,
                    x_range=x_range,
                    key=display_name + "_adbs_res",
                    is_compare_mode=is_compare_mode,
                    compare_target_session=compare_target_session,
                    show_divider=False,
                    default_scope="all_dates",
                )
            case (
                "Circadian Actigraphy Heatmap"
                | "2D Circadian Actigraphy Heatmap"
            ):
                self._emit_subpanel_anchor(
                    display_name,
                    "circadian",
                    "sidebar.sub_circadian",
                    "Circadian Heatmap",
                    remove_spec=(
                        "multi",
                        "LFP_additional_info",
                        (
                            "Circadian Actigraphy Heatmap",
                            "2D Circadian Actigraphy Heatmap",
                        ),
                    ),
                )
                self._view.display_circadian_actigraphy_heatmap(
                    plot_data_to_show,
                    key=display_name + "_actigraphy",
                    x_range=x_range,
                )
            case (
                "Patient Event Frequency Snapshot Spectrum"
                | "Patient Event Frequency Snapshot Spectrum (PSD)"
            ):
                self._emit_subpanel_anchor(
                    display_name,
                    "event-psd",
                    "sidebar.sub_event_psd",
                    "Event Snapshot Spectrum",
                    remove_spec=(
                        "multi",
                        "LFP_additional_info",
                        (
                            "Patient Event Frequency Snapshot Spectrum",
                            "Patient Event Frequency Snapshot Spectrum (PSD)",
                        ),
                    ),
                )
                self._view.display_markdown(
                    "##### Patient Event Frequency Snapshot Spectrum"
                )
                all_snap_events_for_sel = self._model.get_event_log_dates(
                    snapshot_only=True,
                    filter_by_selected_dates=True,
                )
                snap_sel_events = self._view.display_table_filter(
                    all_snap_events_for_sel,
                    display_name + "_fft_event_selection",
                    timeline_selected_events=selected_events,
                )
                if snap_sel_events is not None and not snap_sel_events.empty:
                    psd_snap_banner = self._view.display_loading_banner(
                        "Loading & rendering Patient Event Frequency "
                        "Snapshot Spectrum — please wait..."
                    )
                    try:
                        lfp_frequency_plot_data = self._model.get_data(
                            "LFP Frequency Snapshot Events",
                            selected_events=snap_sel_events,
                        )
                        if lfp_frequency_plot_data:
                            self._view.display_lfp_frequency(
                                lfp_frequency_plot_data,
                                key_prefix=f"{display_name}_inline_snap",
                            )
                            lfp_precomp_entry["lfp_frequency_plot_data"] = (
                                lfp_frequency_plot_data
                            )
                    finally:
                        psd_snap_banner.empty()
            case "Event Frequency Snapshots (All in Date Range)":
                self._view.display_markdown(
                    "##### All Patient Event Frequency Snapshots in Date Range"
                )
                all_snap_df = pd.DataFrame(
                    self._model.get_event_log_dates(
                        snapshot_only=True,
                        filter_by_selected_dates=True,
                    )
                )
                if not all_snap_df.empty:
                    all_snap_banner = self._view.display_loading_banner(
                        "Loading & rendering Event Frequency Snapshots — "
                        "please wait..."
                    )
                    try:
                        all_snap_plot_data = self._model.get_data(
                            "LFP Frequency Snapshot Events",
                            selected_events=all_snap_df,
                        )
                        if all_snap_plot_data:
                            self._view.display_lfp_frequency(
                                all_snap_plot_data,
                                key_prefix=f"{display_name}_all_snap",
                            )
                            lfp_precomp_entry["all_snap_plot_data"] = (
                                all_snap_plot_data
                            )
                    finally:
                        all_snap_banner.empty()

    def _handle_group_history_data(self, display_name: str) -> None:
        self._view.display_header(display_name)
        self._view.display_markdown(
            "##### Therapy Group & Programming Session History"
        )
        group_history = self._model.get_group_history()
        if group_history is not None and not group_history.empty:
            selected_group_history = self._view.display_table_filter(
                group_history,
                display_name + "_group_history_selection",
            )
            self._export_context["group_history_selected_records"] = (
                selected_group_history
            )
            if (
                selected_group_history is not None
                and not selected_group_history.empty
            ):
                self._export_context["group_history"] = {
                    "selected_records": selected_group_history,
                    "selection_state": "valid",
                    "selection_valid": True,
                }
                params_lfp_frequency = {
                    "selected_records": selected_group_history,
                }
                gh_banner = self._view.display_loading_banner(
                    "Loading & rendering Group History spectra — please wait..."
                )
                try:
                    gh_freq_plot_data = self._model.get_data(
                        display_name, **params_lfp_frequency
                    )
                    if gh_freq_plot_data:
                        self._view.display_lfp_frequency(
                            gh_freq_plot_data,
                            key_prefix=f"{display_name}_gh_snap",
                        )
                finally:
                    gh_banner.empty()
                if gh_freq_plot_data:
                    self._export_context.setdefault(
                        "precomputed_plot_data", {}
                    )[display_name] = {
                        "lfp_group_history_frequency_plot_data": (
                            gh_freq_plot_data
                        )
                    }
                else:
                    st.caption(
                        ":material/info: The selected programming session(s) "
                        "do not contain a stored `SensingSetup` frequency "
                        "spectrum snapshot; active group stimulation & "
                        "Adaptive Deep Brain Stimulation (aDBS) "
                        "threshold parameters are summarized in the table "
                        "above."
                    )
            else:
                self._export_context["group_history"] = {
                    "selected_records": selected_group_history,
                    "selection_state": "empty_records",
                    "selection_valid": False,
                }
                self._export_context.get("precomputed_plot_data", {}).pop(
                    display_name, None
                )
        else:
            self._view.display_info("No group history data available.")

    def _dispatch_modality_panel(
        self,
        display_name: str,
        dataset_fingerprint: tuple[Any, ...],
        store: SessionStateStore,
    ) -> None:
        """Dispatch a single top-level clinical modality panel."""
        match display_name:
            case (
                "LFP Timeline"
                | "Chronic LFP Timeline (Trend Logs)"
                | "LFP Trend Logs"
            ):
                self._handle_lfp_timeline_data(
                    display_name, dataset_fingerprint, store
                )

            case "LFP Frequency Snapshot Events":
                self._view.display_header(display_name)
                snap_hdr_col, snap_date_col = st.columns(
                    [8.5, 3.5], vertical_alignment="bottom"
                )
                with snap_hdr_col:
                    self._view.display_markdown("##### Event Selection")
                with snap_date_col:
                    with self._view.popover_or_expander(
                        ":material/calendar_month: Filter by Date"
                    ):
                        selected_dates = self._view.display_date_filter(
                            self._model.get_lfp_log_dates(),
                            display_name + "_date_filter",
                            inline=True,
                        )
                self._model.update_selected_lfp_dates(selected_dates)
                selected_events = self._view.display_table_filter(
                    self._model.get_event_log_dates(
                        snapshot_only=True,
                        filter_by_selected_dates=bool(selected_dates),
                    ),
                    display_name + "_event_selection",
                )
                self._export_context["lfp_freq_selected_dates"] = (
                    list(selected_dates) if selected_dates else []
                )
                self._export_context["lfp_freq_selected_events"] = (
                    selected_events
                )
                if selected_events is not None and not selected_events.empty:
                    self._export_context["lfp_frequency_snapshot"] = {
                        "selected_dates": (
                            list(selected_dates) if selected_dates else []
                        ),
                        "selected_events": selected_events,
                        "selection_state": "valid",
                        "selection_valid": True,
                    }
                    params_lfp_frequency_snapshot = {
                        "selected_events": selected_events,
                    }
                    snap_ev_banner = self._view.display_loading_banner(
                        "Loading & rendering LFP Frequency "
                        "Snapshot Events — please wait..."
                    )
                    try:
                        lfp_frequency_plot_data = self._model.get_data(
                            display_name, **params_lfp_frequency_snapshot
                        )
                        self._view.display_lfp_frequency(
                            lfp_frequency_plot_data,
                            key_prefix=f"{display_name}_standalone",
                        )
                    finally:
                        snap_ev_banner.empty()
                    self._export_context.setdefault(
                        "precomputed_plot_data", {}
                    )[display_name] = {
                        "lfp_frequency_plot_data": lfp_frequency_plot_data
                    }
                else:
                    self._export_context["lfp_frequency_snapshot"] = {
                        "selected_dates": (
                            list(selected_dates) if selected_dates else []
                        ),
                        "selected_events": selected_events,
                        "selection_state": "empty_records",
                        "selection_valid": False,
                    }
                    self._export_context.get("precomputed_plot_data", {}).pop(
                        display_name, None
                    )

            case "BrainSense LFP":
                self._view.display_header(display_name)
                self._view.display_markdown("##### Record Selection")
                selected_records = self._view.display_table_filter(
                    self._model.get_brainsense_lfp_records(),
                    display_name + "_record_selection",
                )
                self._export_context["brainsense_lfp_selected_records"] = (
                    selected_records
                )
                if selected_records is not None and not selected_records.empty:
                    bs_col_filt, bs_col_layers = st.columns(
                        [4, 8], vertical_alignment="center"
                    )
                    with bs_col_filt:
                        with self._view.popover_or_expander(
                            ":material/filter_alt: Data Filters"
                        ):
                            brainsense_lfp_outlier_threshold = (
                                self._view.display_outlier_removal(
                                    display_name, inline=True
                                )
                            )
                    with bs_col_layers:
                        bs_use_subplots = (
                            self._view.display_lfp_subplots_toggle(
                                key=display_name
                            )
                        )
                    params = {
                        "selected_records": selected_records,
                        "outlier_threshold": brainsense_lfp_outlier_threshold,
                    }
                    bs_lfp_banner = self._view.display_loading_banner(
                        "Loading & rendering BrainSense LFP "
                        "records — please wait..."
                    )
                    try:
                        brainsense_lfp_plot_data = self._model.get_data(
                            display_name, **params
                        )
                        self._view.display_brainsense_lfp(
                            brainsense_lfp_plot_data,
                            use_subplots=bs_use_subplots,
                        )
                    finally:
                        bs_lfp_banner.empty()
                    self._export_context["brainsense_lfp"] = {
                        "selected_records": selected_records,
                        "selection_state": "valid",
                        "selection_valid": True,
                        "outlier_threshold": brainsense_lfp_outlier_threshold,
                        "use_subplots": bs_use_subplots,
                    }
                    self._export_context.setdefault(
                        "precomputed_plot_data", {}
                    )[display_name] = {
                        "brainsense_lfp_plot_data": brainsense_lfp_plot_data,
                        "outlier_threshold": brainsense_lfp_outlier_threshold,
                    }
                else:
                    self._export_context["brainsense_lfp"] = {
                        "selected_records": selected_records,
                        "selection_state": "empty_records",
                        "selection_valid": False,
                    }
                    self._export_context.get("precomputed_plot_data", {}).pop(
                        display_name, None
                    )

            case "BrainSense Streaming":
                self._handle_streaming_data(
                    display_name,
                    self._model.get_brainsense_timedomain_records,
                )

            case "Indefinite Streaming":
                self._handle_streaming_data(
                    display_name,
                    self._model.get_indefinite_streaming_records,
                )

            case (
                "BrainSense Survey"
                | "LFP Montage Time Domain (Brainsense Surveys)"
            ):
                self._handle_streaming_data(
                    display_name,
                    self._model.get_lfp_montage_timedomain_records,
                )

            case "Calibration Tests":
                self._handle_streaming_data(
                    display_name,
                    self._model.get_calibration_timedomain_records,
                )

            case "Group History":
                self._handle_group_history_data(display_name)
            case "Impedance":
                self._view.display_header(display_name)
                imp_banner = self._view.display_loading_banner(
                    "Loading & computing Electrode Impedance "
                    "matrix — please wait..."
                )
                try:
                    impedance_plot_data = self._model.get_data(display_name)
                    FlightRecorder(st.session_state).record_step_data(
                        "Impedance.extract",
                        impedance_plot_data,
                        sensitive_terms=collect_sensitive_terms_from_model(
                            self._model
                        ),
                    )
                    self._view.display_impedance_matrix_heatmaps(
                        impedance_plot_data
                    )
                finally:
                    imp_banner.empty()
                self._export_context.setdefault("precomputed_plot_data", {})[
                    display_name
                ] = {"impedance_plot_data": impedance_plot_data}

    def _render_dev_crash_simulator(self, recorder: FlightRecorder) -> str:
        """Render main-page fault injector when `?simulate_error=1` is set."""
        try:
            raw_qp = st.query_params.get("simulate_error", "")
            if isinstance(raw_qp, (list, tuple)):
                raw_qp = raw_qp[0] if raw_qp else ""
            sim_flag = str(raw_qp).strip().lower()
        except (AttributeError, KeyError, RuntimeError, TypeError):
            return ""
        if sim_flag not in ("1", "true", "yes"):
            return ""

        fault_key = "_commonsense_sim_fault"
        if fault_key not in st.session_state:
            st.session_state[fault_key] = "panel"

        with st.container(border=True):
            st.markdown(
                "**:material/science: Developer Crash Simulator "
                "(`?simulate_error=1`)** — Choose `Normal Mode` to click "
                "around and build user-behavior breadcrumbs, then trigger an "
                "`Isolated Panel Crash` or `Full Session Crash`:"
            )
            c_panel, c_sess, c_pause = st.columns(3)
            cur_mode = str(st.session_state.get(fault_key, "panel"))
            with c_panel:
                if st.button(
                    ":material/warning: Isolated Panel Crash",
                    key="_commonsense_sim_btn_panel",
                    type="primary" if cur_mode == "panel" else "secondary",
                    width="stretch",
                ):
                    st.session_state[fault_key] = "panel"
                    recorder.record(
                        "dev.fault_inject",
                        "Triggered isolated panel crash",
                    )
                    st.rerun()
            with c_sess:
                if st.button(
                    ":material/error: Full Session Crash",
                    key="_commonsense_sim_btn_session",
                    type="primary" if cur_mode == "session" else "secondary",
                    width="stretch",
                ):
                    st.session_state[fault_key] = "session"
                    recorder.record(
                        "dev.fault_inject",
                        "Triggered full session workspace crash",
                    )
                    st.rerun()
            with c_pause:
                if st.button(
                    ":material/play_arrow: Normal Mode (Build Trail First)",
                    key="_commonsense_sim_btn_clear",
                    type="primary" if cur_mode == "paused" else "secondary",
                    width="stretch",
                ):
                    st.session_state[fault_key] = "paused"
                    recorder.record(
                        "dev.fault_clear",
                        "Paused crash simulator to record user actions",
                    )
                    st.rerun()
        active = str(st.session_state.get(fault_key, "panel"))
        return active if active in ("panel", "session") else ""

    @staticmethod
    def _resolve_demo_files() -> tuple[list[bytes], list[str]]:
        """Load raw bytes and filenames for the active bundled demo scope."""
        base_dir = getattr(
            sys, "_MEIPASS", os.path.abspath(os.path.dirname(__file__))
        )
        candidate_dirs = [
            os.path.join(base_dir, "demo_data"),
            os.path.join(base_dir, "..", "..", "demo_data"),
            os.path.join(base_dir, "..", "demo_data"),
            os.path.join(
                os.getcwd(), "DBSapp", "Materials", "dbs-json", "demo_data"
            ),
            os.path.join(os.getcwd(), "Materials", "dbs-json", "demo_data"),
            os.path.join(os.getcwd(), "demo_data"),
        ]
        demo_dir = next((d for d in candidate_dirs if os.path.isdir(d)), None)
        scope_lbl = st.session_state.get(
            "demo_dataset_scope", DEFAULT_DEMO_SCOPE_LABEL
        )
        requested_files = DEMO_DATASET_SCOPES.get(
            scope_lbl, DEMO_DATASET_SCOPES[DEFAULT_DEMO_SCOPE_LABEL]
        )
        file_contents: list[bytes] = []
        file_names: list[str] = []
        if demo_dir is not None:
            resolved_pairs = [
                (fn, os.path.join(demo_dir, fn))
                for fn in requested_files
                if os.path.isfile(os.path.join(demo_dir, fn))
            ]
            for fn, fpath in resolved_pairs:
                with open(fpath, "rb") as demo_fp:
                    file_contents.append(demo_fp.read())
                file_names.append(fn)
        return file_contents, file_names

    def _peek_preloaded_files(self) -> tuple[list[bytes], list[str], bool]:
        """Peek active uploads or demo files prior to header UI."""
        up_gen = int(st.session_state.get("_uploader_widget_gen", 0) or 0)
        up_key = (
            "percept_json_file_uploader"
            if up_gen == 0
            else f"percept_json_file_uploader_{up_gen}"
        )
        raw_up = st.session_state.get(up_key)
        if raw_up is not None:
            norm_up = raw_up if isinstance(raw_up, list) else [raw_up]
            valid_up = [
                f for f in norm_up if callable(getattr(f, "getvalue", None))
            ]
            if len(norm_up) > 0 and len(valid_up) == 0:
                return [], [], False
            if len(valid_up) > 0:
                return (
                    [f.getvalue() for f in valid_up],
                    [f.name for f in valid_up],
                    False,
                )
        if bool(st.session_state.get("_use_demo_file", False)) or bool(
            st.session_state.get("load_demo_dataset_btn", False)
        ):
            d_contents, d_names = self._resolve_demo_files()
            if d_contents:
                return d_contents, d_names, True
        return [], [], False

    def _ingest_dataset_payload(
        self,
        file_contents: list[bytes],
        file_names: list[str],
        use_demo: bool,
        recorder: FlightRecorder,
    ) -> dict[str, Any]:
        """Ingest 1+ JSON files, hydrate snapshots, and run triage."""
        dataset_fingerprint = tuple(
            (
                name,
                len(content),
                hashlib.blake2b(content, digest_size=8).hexdigest(),
            )
            for name, content in zip(file_names, file_contents)
        )
        store = SessionStateStore(st.session_state)
        dataset_changed = store.sync_dataset_fingerprint(dataset_fingerprint)
        if dataset_changed:
            DataProcessor.clear_dsp_caches()
            self._clear_mcr_experimental_session_keys()
            st.session_state.pop("_applied_clinical_visit_preset", None)
            st.session_state.pop("_preset_expected_modalities", None)
            st.session_state.pop(KEY_VISIT_PRESET, None)
            st.session_state.pop(KEY_CLINICIAN_NOTES, None)
            st.session_state.pop("_clinician_notes_owner_id", None)
        self._export_context = {}
        self._view.reset_report_capture()
        patient_names: list[str] = []
        if len(file_contents) == 1:
            cached_single = store.get_loaded_dataset_cache(dataset_fingerprint)
            if cached_single is not None:
                self._model.restore_loaded_state(cached_single)
            else:
                self._model.load_and_process_data(
                    file_contents[0], file_name=file_names[0]
                )
                store.set_loaded_dataset_cache(
                    dataset_fingerprint,
                    self._model.export_loaded_state(),
                )
        else:
            cached_multi = store.get_multi_file_cache(dataset_fingerprint)
            if cached_multi is not None:
                patient_names = list(
                    self._model.restore_loaded_state(cached_multi) or []
                )
            else:
                patient_names = list(
                    self._model.load_and_process_multi(
                        file_contents,
                        file_names=file_names,
                        skip_conflict_check=True,
                    )
                    or []
                )
                store.set_multi_file_cache(
                    dataset_fingerprint,
                    self._model.export_loaded_state(
                        patient_names=patient_names
                    ),
                )

        self._model.dataset_fingerprint = dataset_fingerprint
        if dataset_changed or KEY_DEFAULT_BAND_CODE not in st.session_state:
            store.set_default_band_code(
                infer_default_band_code(self._model.json_data)
            )
        if dataset_changed:
            recorder.record(
                "ingest.dataset",
                "Session JSON loaded",
                summarize_dataset_structure(
                    self._model, is_demo=bool(use_demo)
                ),
                sensitive_terms=collect_sensitive_terms_from_model(self._model),
            )

        # ── Snapshot Auto-Detection & Session State Hydration ──
        if getattr(self._model, "is_snapshot_mode", False):
            if (
                st.session_state.get(KEY_HYDRATED_SNAPSHOT_ID)
                != dataset_fingerprint
            ):
                store.clear_ecg_cache()
                store.clear_stim_cache()
                st.session_state.pop(KEY_LFP_DATA_CACHE_KEY, None)
                st.session_state.pop(KEY_LFP_CACHED_PLOT_DATA, None)
                snap_ui = getattr(self._model, "snapshot_ui_state", {}) or {}
                for ui_k, ui_v in snap_ui.items():
                    try:
                        ui_ks = str(ui_k)
                        if (
                            ui_ks == "_clinician_notes_owner_id"
                            or is_non_assignable_widget_state_key(ui_ks, ui_v)
                        ):
                            continue
                        if ui_ks.endswith("_last_scope_sig"):
                            st.session_state.pop(ui_ks, None)
                            continue
                        if ui_ks.endswith("_mcr_extension_protocol"):
                            st.session_state.pop(ui_ks, None)
                            continue
                        if ui_ks.endswith("_mcr_experimental_extensions"):
                            st.session_state[ui_ks] = False
                            continue
                        if (
                            ui_ks.endswith("_mcr_method")
                            and resolve_canonical_mcr_method(ui_v)
                            == "behnke_ring_normalized"
                        ):
                            st.session_state.pop(ui_ks, None)
                            continue
                        st.session_state[ui_k] = ui_v
                        if "_tw_table_" in ui_ks:
                            st.session_state[f"{ui_k}__owner_fp"] = (
                                dataset_fingerprint
                            )
                    except (KeyError, RuntimeError, TypeError, ValueError):
                        pass
                snap_meta = getattr(self._model, "snapshot_meta", None)
                if isinstance(snap_meta, dict):
                    snap_note = str(snap_meta.get("clinician_notes") or "")
                    if snap_note and not st.session_state.get(
                        KEY_CLINICIAN_NOTES
                    ):
                        st.session_state[KEY_CLINICIAN_NOTES] = snap_note
                if KEY_COLORBLIND_SAFE_TOGGLE in snap_ui:
                    set_colorblind_safe_mode(
                        bool(snap_ui[KEY_COLORBLIND_SAFE_TOGGLE])
                    )
                st.session_state[KEY_SNAPSHOT_AGGRID_PRESELECT] = dict(
                    getattr(self._model, "snapshot_aggrid_rows", {}) or {}
                )
                st.session_state[KEY_HYDRATED_SNAPSHOT_ID] = dataset_fingerprint
        elif st.session_state.get(KEY_HYDRATED_SNAPSHOT_ID) is not None:
            st.session_state.pop(KEY_HYDRATED_SNAPSHOT_ID, None)
            st.session_state.pop(KEY_SNAPSHOT_AGGRID_PRESELECT, None)

        self._rendered_subanchors = {}
        triage_report = self._model.get_clinical_triage_alerts()
        self._clinical_triage_report = triage_report
        return {
            "store": store,
            "dataset_fingerprint": dataset_fingerprint,
            "patient_names": patient_names,
            "triage_report": triage_report,
        }

    def _render_data_source_drawer_details(
        self,
        file_names: list[str],
        ingest_ctx: dict[str, Any],
    ) -> None:
        """Render inline file summary, integrity table, and hardware notices."""
        st.divider()
        patient_names = ingest_ctx.get("patient_names") or []
        unique_names = set(n for n in patient_names if n)
        if len(unique_names) > 1:
            self._view.display_patient_mismatch_warning(patient_names)

        if getattr(self._model, "is_snapshot_mode", False):
            self._view.display_snapshot_loaded_banner(self._model.snapshot_meta)
        else:
            sorted_fnames = (
                getattr(self._model, "loaded_file_names", None) or file_names
            )
            mod_summary = getattr(self._model, "modality_file_summary", None)
            mf_kw: dict[str, Any] = {"modality_file_summary": mod_summary}
            if _callable_accepts_kwarg(
                self._view.display_multi_file_info, "inline"
            ):
                mf_kw["inline"] = True
            self._view.display_multi_file_info(sorted_fnames, **mf_kw)

        st.divider()
        triage_report = ingest_ctx.get("triage_report")
        integrity_kw: dict[str, Any] = {}
        if _callable_accepts_kwarg(
            self._view.display_session_integrity_banner, "triage_report"
        ):
            integrity_kw["triage_report"] = triage_report
        if _callable_accepts_kwarg(
            self._view.display_session_integrity_banner, "inline"
        ):
            integrity_kw["inline"] = True
        if _callable_accepts_kwarg(
            self._view.display_session_integrity_banner,
            "include_critical_triage",
        ):
            integrity_kw["include_critical_triage"] = True
        self._view.display_session_integrity_banner(
            self._model.session_integrity_report,
            **integrity_kw,
        )

    def run(self) -> None:
        """Execute one Streamlit MVC rerun cycle with error boundaries."""
        recorder = FlightRecorder(st.session_state)
        recorder.begin_rerun()
        st.session_state["_dbs_rerun_seq"] = (
            int(st.session_state.get("_dbs_rerun_seq", 0) or 0) + 1
        )

        file_contents, file_names, use_demo = self._peek_preloaded_files()
        pre_ingested = False
        pre_error: Exception | None = None
        pre_conflict: tuple[list, list] | None = None
        ingest_ctx: dict[str, Any] | None = None

        if len(file_contents) > 0:
            if len(file_contents) > 1:
                has_conflict, snap_files, raw_files = (
                    self._model.detect_multi_file_snapshot_conflict(
                        file_contents, file_names=file_names
                    )
                )
                if has_conflict:
                    pre_conflict = (snap_files, raw_files)
            if pre_conflict is None:
                try:
                    with recorder.track_stage(
                        "session.ingest",
                        meta={"n_files": len(file_contents)},
                    ):
                        ingest_ctx = self._ingest_dataset_payload(
                            file_contents, file_names, use_demo, recorder
                        )
                    pre_ingested = True
                except Exception as exc:  # pylint: disable=broad-exception-caught
                    if is_passthrough_control_exception(exc):
                        raise
                    pre_error = exc

        if _callable_accepts_kwarg(self._view.display_title, "compact"):
            self._view.display_title(compact=pre_ingested)
        else:
            self._view.display_title()
        sim_fault_mode = self._render_dev_crash_simulator(recorder)

        build_lbl_fn = getattr(
            self._view, "build_data_source_drawer_label", None
        )
        if callable(build_lbl_fn):
            if pre_ingested and ingest_ctx is not None:
                sorted_hdr_files = (
                    getattr(self._model, "loaded_file_names", None)
                    or file_names
                )
                drawer_label = build_lbl_fn(
                    file_names=sorted_hdr_files,
                    integrity_report=getattr(
                        self._model, "session_integrity_report", None
                    ),
                    triage_report=ingest_ctx["triage_report"],
                    is_snapshot_mode=bool(
                        getattr(self._model, "is_snapshot_mode", False)
                    ),
                )
            else:
                drawer_label = build_lbl_fn()
        else:
            drawer_label = ":material/upload_file: **Data Source & Integrity**"
        if not isinstance(drawer_label, str) or not drawer_label:
            drawer_label = ":material/upload_file: **Data Source & Integrity**"
        drawer_key = (
            "_ds_drawer_loaded" if pre_ingested else "_ds_drawer_landing"
        )
        exp_kw: dict[str, Any] = {"expanded": not pre_ingested}
        if _callable_accepts_kwarg(st.expander, "key"):
            exp_kw["key"] = drawer_key

        with st.expander(drawer_label, **exp_kw):
            uploaded_files = self._view.get_uploaded_file()
            if uploaded_files is None:
                uploaded_files = []
            if not isinstance(uploaded_files, list):
                uploaded_files = [uploaded_files]

            if not pre_ingested and pre_error is None and pre_conflict is None:
                file_contents = []
                file_names = []
                use_demo = bool(st.session_state.get("_use_demo_file", False))
                if use_demo and len(uploaded_files) == 0:
                    file_contents, file_names = self._resolve_demo_files()
                    if not file_contents:
                        st.error(
                            "Demo dataset files not found. Please check that "
                            "`demo_data/` exists in the repository."
                        )
                elif len(uploaded_files) > 0:
                    file_contents = [f.getvalue() for f in uploaded_files]
                    file_names = [f.name for f in uploaded_files]

                if len(file_contents) > 0:
                    if len(file_contents) > 1:
                        has_conflict, snap_files, raw_files = (
                            self._model.detect_multi_file_snapshot_conflict(
                                file_contents, file_names=file_names
                            )
                        )
                        if has_conflict:
                            pre_conflict = (snap_files, raw_files)
                    if pre_conflict is None:
                        try:
                            with recorder.track_stage(
                                "session.ingest",
                                meta={"n_files": len(file_contents)},
                            ):
                                ingest_ctx = self._ingest_dataset_payload(
                                    file_contents,
                                    file_names,
                                    use_demo,
                                    recorder,
                                )
                        except Exception as exc:  # pylint: disable=broad-exception-caught
                            if is_passthrough_control_exception(exc):
                                raise
                            pre_error = exc

            if ingest_ctx is not None:
                self._render_data_source_drawer_details(file_names, ingest_ctx)

        if pre_conflict is not None:
            self._view.display_snapshot_multi_file_conflict_error(*pre_conflict)
            return

        if pre_error is not None:
            if not self._should_isolate_errors():
                raise pre_error
            report = build_zero_phi_crash_report(
                pre_error,
                panel="Session Ingestion & Workspace",
                scope="session_load",
                model=self._model,
                recorder=recorder,
                is_demo=bool(use_demo),
            )
            self._view.display_clinical_error_boundary_card(
                report, key_suffix="session_load"
            )
        elif ingest_ctx is not None:
            store = ingest_ctx["store"]
            dataset_fingerprint = ingest_ctx["dataset_fingerprint"]
            try:
                st.session_state["_dbs_live_client_snapshot"] = (
                    recorder.build_client_live_snapshot(
                        self._model,
                        is_demo=bool(use_demo),
                        phase="sidebar_start",
                    )
                )
                tz_init_min, tz_init_lbl, tz_init_src = (
                    resolve_display_timezone(
                        mode=st.session_state.get(KEY_DISPLAY_TZ_MODE, "auto"),
                        device_raw_offset=getattr(
                            self._model, "device_utc_offset_raw", ""
                        ),
                    )
                )
                st.session_state[KEY_DISPLAY_TZ_OFFSET_MIN] = tz_init_min
                st.session_state[KEY_DISPLAY_TZ_LABEL] = tz_init_lbl
                st.session_state[KEY_DISPLAY_TZ_SOURCE] = tz_init_src
                self._view.display_info_sidebar(
                    self._model.patient_info,
                    self._model.dev_info,
                    self._model.akku_info,
                    self._model.lead_config_info,
                    clinical_summary=getattr(
                        self._model, "clinical_sidebar_summary", None
                    ),
                    available_modalities=self._model.data_summary,
                )
                self._export_context["display_tz_offset_min"] = int(
                    st.session_state.get(KEY_DISPLAY_TZ_OFFSET_MIN, 0) or 0
                )
                self._export_context["display_tz_label"] = str(
                    st.session_state.get(KEY_DISPLAY_TZ_LABEL, "UTC") or "UTC"
                )
                self._export_context["display_tz_source"] = str(
                    st.session_state.get(KEY_DISPLAY_TZ_SOURCE, "device")
                    or "device"
                )
                mod_summary = getattr(
                    self._model, "modality_file_summary", None
                )
                if not getattr(self._model, "is_snapshot_mode", False):
                    self._view.display_clinical_visit_presets(
                        self._model.data_summary
                    )
                selected_data = self._view.display_data_selection(
                    "Select Data Access",
                    self._model.data_summary,
                    "data_summary",
                    modality_file_summary=mod_summary,
                )
                self._export_context["selected_data"] = (
                    list(selected_data) if selected_data else []
                )
                self._evict_deselected_panel_caches(
                    list(selected_data) if selected_data else [], store
                )

                if sim_fault_mode == "session":
                    raise RuntimeError(
                        "Simulated Full Session Workspace Crash "
                        "(?simulate_error=1)"
                    )

                # After user selects fields, display corresponding data
                injected_panel_fault = False
                is_multi_stacked = len(selected_data) > 1
                try:
                    for idx, display_name in enumerate(selected_data):
                        st.session_state["_active_modality_stack_slot"] = (
                            idx if is_multi_stacked else 0
                        )
                        mod_slug = re.sub(
                            r"[^a-z0-9]+",
                            "_",
                            str(display_name).strip().lower(),
                        ).strip("_")
                        st.session_state["_active_modality_slug"] = mod_slug
                        with st.container(
                            key=f"_mod_panel_box_{mod_slug or idx}"
                        ):
                            with self._isolated_panel_boundary(
                                display_name, key_suffix=f"mod_{display_name}"
                            ):
                                if sim_fault_mode == "panel" and idx == 0:
                                    injected_panel_fault = True
                                    raise RuntimeError(
                                        "Simulated Panel Crash inside "
                                        f"{display_name} (?simulate_error=1)"
                                    )
                                self._dispatch_modality_panel(
                                    display_name, dataset_fingerprint, store
                                )
                finally:
                    st.session_state["_active_modality_stack_slot"] = 0
                    st.session_state["_active_modality_slug"] = ""
                    if hasattr(self._view, "populate_sidebar_subnav"):
                        self._view.populate_sidebar_subnav(
                            selected_data, self._rendered_subanchors
                        )

                if sim_fault_mode == "panel" and not injected_panel_fault:
                    with self._isolated_panel_boundary(
                        "Diagnostic Webhook Self-Test",
                        key_suffix="webhook_self_test",
                    ):
                        raise RuntimeError(
                            "Simulated Panel Crash (?simulate_error=1)"
                        )

                # ── Bottom Export Report Section (JSON Snapshot + HTML) ──
                with self._isolated_panel_boundary(
                    "Export Summary Report & Session Snapshot",
                    key_suffix="bottom_export_section",
                ):
                    self._view.display_bottom_export_report_section(
                        self._model, self._export_context
                    )

            except Exception as e:  # pylint: disable=broad-exception-caught
                if (
                    is_passthrough_control_exception(e)
                    or not self._should_isolate_errors()
                ):
                    raise
                report = build_zero_phi_crash_report(
                    e,
                    panel="Session Ingestion & Workspace",
                    scope="session_load",
                    model=self._model,
                    recorder=recorder,
                    is_demo=bool(use_demo),
                )
                self._view.display_clinical_error_boundary_card(
                    report, key_suffix="session_load"
                )
        elif sim_fault_mode == "session":
            with self._isolated_panel_boundary(
                "Session Ingestion & Workspace",
                scope="session_load",
                key_suffix="session_load_empty",
            ):
                raise RuntimeError(
                    "Simulated Full Session Workspace Crash (?simulate_error=1)"
                )
        elif sim_fault_mode == "panel":
            with self._isolated_panel_boundary(
                "Diagnostic Webhook Self-Test",
                key_suffix="webhook_self_test",
            ):
                raise RuntimeError("Simulated Panel Crash (?simulate_error=1)")

        recorder.sync_ui_snapshot()
        st.session_state["_dbs_live_client_snapshot"] = (
            recorder.build_client_live_snapshot(
                self._model if ingest_ctx is not None else None,
                is_demo=bool(use_demo),
                phase="rerun_complete",
            )
        )
        self._view.display_footer()
