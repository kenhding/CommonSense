"""Permanent contract & boundary regression suite for Fifth Closure Audit.

Covers all producer/consumer invariants, worker-thread isolation guarantees,
hover-localization round-trips, purity-gate negative controls, and 100% branch
coverage paths across:
  - F5-EXPORT-01: Render-thread detached export packet for deferred Streamlit
    worker-thread downloads (`.json` Snapshot & `.html` Clinical Report) with
    zero worker `st.session_state` reads, explicit language/TW EMR forwarding,
    `@st.fragment` refresh synchronization, and cross-dataset isolation.
  - F5-I18N-01: Display-only `customdata` hover localization on MCR Step-2
    (`W_cb`, `C_cb`) and Muller 4x4 heatmaps across `EN -> DE -> ZH -> EN`
    while keeping `trace.x`, `trace.y`, `trace.z`, and numeric `trace.text`
    invariant, paired with upgraded `_extract_fig_dict_strings` hover auditing.

All fixtures are 100% deterministic and synthetic (zero PHI).
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator, MutableMapping
from concurrent.futures import ThreadPoolExecutor
import copy
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from typing import Any
import unittest
from unittest.mock import patch
import urllib.request

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit.runtime.scriptrunner_utils.script_run_context import (
    get_script_run_ctx,
)

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from controller import DataController  # noqa: E402
from core.i18n import (  # noqa: E402
    _I18N_FIG_BASE_REGISTRY,
    KEY_UI_LANG,
    _clone_nested_seq,
    _map_nested_seq,
    clone_plotly_figure_with_i18n_base,
    localize_plotly_figure,
    restore_plotly_english_base,
    set_ui_lang,
    tr_text,
)
from core.report_exporter import ClinicalReportExporter  # noqa: E402
from core.session_store import (  # noqa: E402
    KEY_ACTIVE_DATASET_FP,
    KEY_SNAPSHOT_AGGRID_PRESELECT,
    SessionStateStore,
)
from model import DataModel  # noqa: E402
from processor import DataProcessor  # noqa: E402
from tools.audit_rendered_language_purity import (  # noqa: E402
    _extract_embedded_html_plotly_specs,
    _extract_fig_dict_strings,
    _find_de_english_leaks,
    _find_zh_english_leaks,
)
from unit_tests._cdp_test_utils import (  # noqa: E402
    _CDPClient,
    _find_chrome_binary,
    _find_free_port,
    _wait_http_ok,
    websocket_connect,
)
from unit_tests.test_mcr_method_contracts import (  # noqa: E402
    _lead_raw_json,
    _synth_bipolar_record,
)
from unit_tests.test_user_journey_pipeline import (  # noqa: E402
    _build_synthetic_directional_survey_json,
)
from view import DataView  # noqa: E402


class _ThreadScopedSessionState(MutableMapping[str, Any]):
    """Emulates Streamlit Runtime session_state thread isolation.

    On `render_tid`, reads/writes the active session dictionary. On any worker
    thread (`threading.get_ident() != render_tid`), mirrors Streamlit's live
    `asyncio_0` media worker thread (`get_script_run_ctx() is None`) where each
    `st.session_state` access sees a fresh empty transient mapping.
    """

    def __init__(self, render_tid: int) -> None:
        self._render_tid = render_tid
        self._render_data: dict[str, Any] = {}

    def _active(self) -> dict[str, Any]:
        if threading.get_ident() == self._render_tid:
            return self._render_data
        return {}

    def __getitem__(self, key: str) -> Any:
        return self._active()[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self._active()[key] = value

    def __delitem__(self, key: str) -> None:
        del self._active()[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._active())

    def __len__(self) -> int:
        return len(self._active())

    def clear(self) -> None:
        self._active().clear()


def _run_on_bare_worker_thread(fn: Any) -> Any:
    """Invoke `fn()` on a fresh OS thread with no Streamlit ScriptRunContext."""
    out: dict[str, Any] = {}

    def _target() -> None:
        try:
            out["has_ctx"] = (
                get_script_run_ctx(suppress_warning=True) is not None
            )
            out["worker_session_keys"] = list(st.session_state.keys())
            out["result"] = fn()
        except BaseException as exc:
            out["exc"] = exc

    worker = threading.Thread(target=_target, name="audit_bare_media_worker")
    worker.start()
    worker.join(timeout=30.0)
    if "exc" in out:
        raise out["exc"]
    if out.get("has_ctx"):
        raise AssertionError(
            "Worker thread unexpectedly inherited ScriptRunContext"
        )
    if out.get("worker_session_keys"):
        raise AssertionError(
            f"Worker thread unexpectedly saw st.session_state: {out['worker_session_keys']}"
        )
    return out["result"]


def _build_synthetic_patient_payload(
    *,
    patient_id: str,
    first_name: str,
    last_name: str,
    amp_scale: float = 1.0,
    shared_timestamps: bool = False,
) -> dict[str, Any]:
    """Create a deterministic synthetic directional Percept JSON payload."""
    payload = copy.deepcopy(_build_synthetic_directional_survey_json())
    payload["PatientInformation"]["Final"]["PatientId"] = patient_id
    payload["PatientInformation"]["Final"]["PatientFirstName"] = first_name
    payload["PatientInformation"]["Final"]["PatientLastName"] = last_name
    payload["PatientInformation"]["Initial"] = copy.deepcopy(
        payload["PatientInformation"]["Final"]
    )
    td_list = payload.get("LfpMontageTimeDomain") or []
    for idx, rec in enumerate(td_list):
        if shared_timestamps:
            rec["FirstPacketDateTime"] = (
                "2026-03-01T10:00:00.000Z"
                if idx < 6
                else "2026-03-01T10:05:00.000Z"
            )
        arr = rec.get("TimeDomainData")
        if isinstance(arr, list) and amp_scale != 1.0:
            rec["TimeDomainData"] = [float(v) * amp_scale for v in arr]
        elif idx == 0 and amp_scale != 1.0 and isinstance(arr, np.ndarray):
            rec["TimeDomainData"] = (arr * amp_scale).tolist()
    return payload


def _capture_download_callables(
    dv: DataView, model: DataModel, export_context: dict[str, Any]
) -> dict[str, Any]:
    """Render export section with mocked Streamlit chrome and return callbacks."""
    registered: dict[str, Any] = {}

    def _fake_download_button(*args: Any, **kwargs: Any) -> bool:
        del args
        key = str(kwargs.get("key") or "")
        registered[key] = kwargs.get("data")
        return False

    class _DummyCtx:
        def __enter__(self) -> _DummyCtx:
            return self

        def __exit__(self, *exc: Any) -> bool:
            del exc
            return False

    notes_val = str(
        st.session_state.get("export_report_clinician_notes", "") or ""
    )
    with (
        patch.object(st, "markdown"),
        patch.object(st, "caption"),
        patch.object(st, "code"),
        patch.object(st, "container", return_value=_DummyCtx()),
        patch.object(st, "expander", return_value=_DummyCtx()),
        patch.object(st, "columns", return_value=(_DummyCtx(), _DummyCtx())),
        patch.object(st, "radio", return_value="EN — English Summary"),
        patch.object(st, "text_input", return_value=notes_val),
        patch.object(st, "download_button", side_effect=_fake_download_button),
    ):
        dv.display_bottom_export_report_section(model, export_context)
    return registered


class TestF5Export01DetachedDeferredWorkerContracts(unittest.TestCase):
    """F5-EXPORT-01: Detached render-thread packet for worker downloads."""

    def setUp(self) -> None:
        self._scoped_state = _ThreadScopedSessionState(threading.get_ident())
        self._state_patcher = patch.object(
            st, "session_state", self._scoped_state
        )
        self._state_patcher.start()
        set_ui_lang("en")

    def tearDown(self) -> None:
        set_ui_lang("en")
        self._state_patcher.stop()

    def test_worker_helper_propagates_exceptions_and_enforces_isolation(
        self,
    ) -> None:
        def _boom() -> None:
            raise ValueError("synthetic_worker_error")

        with self.assertRaisesRegex(ValueError, "synthetic_worker_error"):
            _run_on_bare_worker_thread(_boom)

    def test_deferred_worker_snapshot_and_html_exports_across_en_de_zh(
        self,
    ) -> None:
        raw_payload = _build_synthetic_patient_payload(
            patient_id="SYN-A01",
            first_name=" Clara ",
            last_name=" SyntheticA ",
        )
        raw_bytes = json.dumps(raw_payload).encode("utf-8")
        fp = (("synthetic_a.json", len(raw_bytes), "fp_a"),)

        expected_html_lang_attr = {
            "en": 'lang="en"',
            "de": 'lang="de"',
            "zh": 'lang="zh"',
        }
        expected_hover_contact = {
            "en": "Contact 0",
            "de": "Kontakt 0",
            "zh": "触点 0",
        }

        for lang in ("en", "de", "zh"):
            with self.subTest(lang=lang):
                st.session_state.clear()
                store = SessionStateStore(st.session_state)
                store.sync_dataset_fingerprint(fp)
                set_ui_lang(lang)

                model = DataModel()
                model.load_and_process_data(
                    raw_bytes, file_name="synthetic_a.json"
                )
                model.dataset_fingerprint = fp
                dv = DataView()

                # Populate realistic clinical UI state, AgGrid rows, TW & notes
                st.session_state["data_summary"] = ["BrainSense Survey"]
                st.session_state[
                    "BrainSense Surveybrainsense_additional_info"
                ] = ["Monopolar Review (MCR) & Lead Map"]
                st.session_state["BrainSense Survey_mcr_foi_low"] = 14.0
                st.session_state["BrainSense Survey_mcr_foi_high"] = 28.0
                st.session_state["BrainSense Survey_spec_nperseg"] = 512
                st.session_state["colorblind_safe_palette_toggle"] = True
                st.session_state["export_report_clinician_notes"] = (
                    f"Clinical note ({lang}): beta peak at 19 Hz."
                )
                st.session_state["_tw_table_Left"] = [
                    {
                        "Contact": "1A",
                        "Effect_mA": 1.5,
                        "SE_mA": 3.8,
                        "Notes": "Rigidity resolved",
                    }
                ]
                st.session_state["_tw_table_Left__owner_fp"] = fp
                st.session_state["_active_aggrid_selections"] = {
                    "BrainSense Survey_event_selection": [
                        {
                            "Recording": 1,
                            "Date Time": "2026-03-01T10:00:00.000Z",
                            "Survey Pass": "Pass 1/3",
                        }
                    ]
                }

                # Attach a Step-2 MCR figure to live DataView to prove worker
                # export localizes & serializes without mutating live figures.
                hemi_data = {
                    "weight_contacts": [
                        "0",
                        "1A",
                        "1B",
                        "1C",
                        "2A",
                        "2B",
                        "2C",
                        "3",
                    ],
                    "weight_pairs": ["0–1", "1–2", "2–3"],
                    "weight_matrix": [[0.3, 0.3, 0.4]] * 8,
                    "contrib_matrix": [[1.0, 2.0, 3.0]] * 8,
                }
                live_fig = DataView._build_mcr_step2_weight_matrix_figure(
                    hemi_data
                )
                localize_plotly_figure(live_fig, lang=lang)
                before_live_cd = copy.deepcopy(live_fig.data[0].customdata)
                dv._captured_report_figures = [
                    {
                        "section": "BrainSense Survey",
                        "subsection": "Step 2 Weight Matrix",
                        "fig": live_fig,
                    }
                ]

                sel_df = model.get_lfp_montage_timedomain_records(
                    "BrainSense Survey"
                )
                export_ctx = {
                    "source_files": ["synthetic_a.json"],
                    "selected_data": ["BrainSense Survey"],
                    "streaming": {
                        "BrainSense Survey": {
                            "selected_records": sel_df,
                            "mcr_params": {"method": "behnke"},
                        }
                    },
                    "precomputed_plot_data": {},
                }

                cbs = _capture_download_callables(dv, model, export_ctx)
                expected_ui = dv._collect_exportable_ui_state()
                self.assertGreaterEqual(len(expected_ui), 6)
                json_cb = cbs["download_app_snapshot_json_btn"]
                html_cb = cbs["download_app_readonly_html_btn"]
                self.assertTrue(callable(json_cb))
                self.assertTrue(callable(html_cb))

                # Execute BOTH callbacks on a bare worker thread without ScriptRunContext
                snap_bytes = _run_on_bare_worker_thread(json_cb)
                html_bytes = _run_on_bare_worker_thread(html_cb)

                snap_obj = json.loads(snap_bytes.decode("utf-8"))
                expected_ui_encoded = json.loads(
                    json.dumps(DataProcessor.encode_for_snapshot(expected_ui))
                )
                self.assertEqual(snap_obj["ui_state"], expected_ui_encoded)
                self.assertEqual(
                    snap_obj["aggrid_selected_rows"],
                    {
                        "BrainSense Survey_event_selection": [
                            {
                                "Recording": 1,
                                "Date Time": "2026-03-01T10:00:00.000Z",
                                "Survey Pass": "Pass 1/3",
                            }
                        ]
                    },
                )
                self.assertEqual(
                    snap_obj["_dbs_app_snapshot_meta"]["clinician_notes"],
                    f"Clinical note ({lang}): beta peak at 19 Hz.",
                )
                self.assertEqual(
                    len(snap_obj["pruned_dataset"]["LfpMontageTimeDomain"]),
                    len(raw_payload["LfpMontageTimeDomain"]),
                )

                html_text = html_bytes.decode("utf-8")
                self.assertIn(expected_html_lang_attr[lang], html_text)
                specs = _extract_embedded_html_plotly_specs(html_text)
                self.assertEqual(len(specs), 1)
                self.assertEqual(
                    specs[0]["data"][0]["customdata"][0][0],
                    expected_hover_contact[lang],
                )
                if lang in ("de", "zh"):
                    self.assertNotIn(
                        "Contact 0",
                        str(specs[0]["data"][0]["customdata"]),
                    )
                # Bedside TW entry from ui_state must reach HTML report EMR card
                self.assertIn("1.5", html_text)
                self.assertIn("3.8", html_text)
                # Live DataView figure must remain untouched by worker export
                self.assertEqual(live_fig.data[0].customdata, before_live_cd)

    def test_subset_explicit_empty_virtual_rings_and_shared_timestamps_on_worker(
        self,
    ) -> None:
        shared_payload = _build_synthetic_patient_payload(
            patient_id="SYN-SH1",
            first_name="Shared",
            last_name="Timestamp",
            shared_timestamps=True,
        )
        raw_bytes = json.dumps(shared_payload).encode("utf-8")
        st.session_state[KEY_ACTIVE_DATASET_FP] = (
            ("shared.json", len(raw_bytes)),
        )

        model = DataModel()
        model.load_and_process_data(raw_bytes, file_name="shared.json")
        model.dataset_fingerprint = st.session_state[KEY_ACTIVE_DATASET_FP]
        dv = DataView()
        summary_df = model.get_lfp_montage_timedomain_records(
            "BrainSense Survey"
        )
        self.assertGreaterEqual(len(summary_df), 2)

        # 1. Subset selection (first row only) with shared FirstPacketDateTime
        subset_df = summary_df.iloc[:1].copy()
        st.session_state["subset_marker_setting"] = "pass_1_only"
        st.session_state["_active_aggrid_selections"] = {
            "BrainSense Survey_event_selection": subset_df.to_dict(
                orient="records"
            )
        }
        subset_ctx = {
            "source_files": ["shared.json"],
            "selected_data": ["BrainSense Survey"],
            "streaming": {
                "BrainSense Survey": {
                    "selected_records": subset_df,
                    "reconstruct_rings": True,
                }
            },
        }
        cbs_sub = _capture_download_callables(dv, model, subset_ctx)
        sub_snap = json.loads(
            _run_on_bare_worker_thread(
                cbs_sub["download_app_snapshot_json_btn"]
            ).decode("utf-8")
        )
        sub_td = sub_snap["pruned_dataset"]["LfpMontageTimeDomain"]
        self.assertGreater(len(sub_td), 0)
        self.assertLess(
            len(sub_td), len(shared_payload["LfpMontageTimeDomain"])
        )
        self.assertEqual(
            sub_snap["ui_state"].get("subset_marker_setting"), "pass_1_only"
        )
        self.assertEqual(
            len(
                sub_snap["aggrid_selected_rows"][
                    "BrainSense Survey_event_selection"
                ]
            ),
            1,
        )

        # 2. Explicit empty selection (`[]` / empty DataFrame)
        empty_df = summary_df.iloc[0:0].copy()
        st.session_state["subset_marker_setting"] = "explicit_empty"
        st.session_state["_active_aggrid_selections"] = {
            "BrainSense Survey_event_selection": []
        }
        empty_ctx = {
            "source_files": ["shared.json"],
            "selected_data": ["BrainSense Survey"],
            "streaming": {"BrainSense Survey": {"selected_records": empty_df}},
        }
        cbs_empty = _capture_download_callables(dv, model, empty_ctx)
        empty_snap = json.loads(
            _run_on_bare_worker_thread(
                cbs_empty["download_app_snapshot_json_btn"]
            ).decode("utf-8")
        )
        self.assertEqual(
            empty_snap["pruned_dataset"].get("LfpMontageTimeDomain", []), []
        )
        self.assertEqual(
            empty_snap["aggrid_selected_rows"],
            {"BrainSense Survey_event_selection": []},
        )
        self.assertEqual(
            empty_snap["ui_state"].get("subset_marker_setting"),
            "explicit_empty",
        )

    def test_parameter_edits_and_fragment_refresh_settled_before_worker_download(
        self,
    ) -> None:
        raw_payload = _build_synthetic_patient_payload(
            patient_id="SYN-FRAG",
            first_name="Frag",
            last_name="Update",
        )
        raw_bytes = json.dumps(raw_payload).encode("utf-8")
        model = DataModel()
        model.load_and_process_data(raw_bytes, file_name="frag.json")
        dv = DataView()

        # Calling refresh before display_bottom_export_report_section is a safe no-op
        dv.refresh_detached_export_packet(model, {})

        sel_df = model.get_lfp_montage_timedomain_records("BrainSense Survey")
        ctx = {
            "source_files": ["frag.json"],
            "selected_data": ["BrainSense Survey"],
            "streaming": {
                "BrainSense Survey": {
                    "selected_records": sel_df,
                    "spectrogram_params": {"nperseg": 256},
                }
            },
        }
        st.session_state["BrainSense Survey_spec_nperseg"] = 256
        cbs = _capture_download_callables(dv, model, ctx)

        # Simulate a settled @st.fragment rerun via DataController._run_panel_fragment
        ctrl = DataController(model=model, view=dv)
        ctrl._export_context = ctx

        def _panel_edit() -> None:
            st.session_state["BrainSense Survey_spec_nperseg"] = 1024
            st.session_state["export_report_clinician_notes"] = (
                "Updated in fragment"
            )
            ctrl._export_context["streaming"]["BrainSense Survey"][
                "spectrogram_params"
            ] = {"nperseg": 1024}

        with patch.object(ctrl, "_can_use_panel_fragment", return_value=False):
            ctrl._run_panel_fragment("spec_frag", _panel_edit)

        snap_after_frag = json.loads(
            _run_on_bare_worker_thread(
                cbs["download_app_snapshot_json_btn"]
            ).decode("utf-8")
        )
        self.assertEqual(
            snap_after_frag["ui_state"].get("BrainSense Survey_spec_nperseg"),
            1024,
        )
        self.assertEqual(
            snap_after_frag["_dbs_app_snapshot_meta"]["clinician_notes"],
            "Updated in fragment",
        )

    def test_multi_cycle_reload_reexport_and_experimental_archive_isolation(
        self,
    ) -> None:
        raw_payload = _build_synthetic_patient_payload(
            patient_id="SYN-CYC",
            first_name="Cycle",
            last_name="Patient",
        )
        cur_bytes = json.dumps(raw_payload).encode("utf-8")
        cur_name = "cycle_0.json"

        for cycle_idx in range(4):
            st.session_state.clear()
            fp = ((cur_name, len(cur_bytes), f"c_{cycle_idx}"),)
            store = SessionStateStore(st.session_state)
            store.sync_dataset_fingerprint(fp)

            model = DataModel()
            model.load_and_process_data(cur_bytes, file_name=cur_name)
            model.dataset_fingerprint = fp
            dv = DataView()

            if cycle_idx == 0:
                st.session_state["persistent_foi_hz"] = 21.5
                st.session_state[
                    "BrainSense Survey_mcr_experimental_extensions"
                ] = True
                st.session_state["BrainSense Survey_mcr_method"] = (
                    "behnke_ring_normalized"
                )
                st.session_state["_active_aggrid_selections"] = {
                    "BrainSense Survey_event_selection": [
                        {"Recording": 1, "Pass": "1/3"}
                    ]
                }
                archived_mcr_payload = {
                    "BrainSense Survey": {
                        "archived_experimental_result": True,
                        "extension_protocol": (
                            "commonsense_behnke_derived_ring3_normalized_v1"
                        ),
                        "method_label": "Behnke-derived normalized ring",
                    }
                }
            else:
                self.assertTrue(model.is_snapshot_mode)
                # Hydrate as DataController does on Snapshot reload
                for uk, uv in model.snapshot_ui_state.items():
                    st.session_state[uk] = uv
                DataController._clear_mcr_experimental_session_keys()
                st.session_state["_active_aggrid_selections"] = copy.deepcopy(
                    model.snapshot_aggrid_rows
                )
                self.assertEqual(
                    st.session_state.get("persistent_foi_hz"), 21.5
                )
                # Experimental opt-in must ALWAYS hydrate False on reload
                self.assertIs(
                    st.session_state.get(
                        "BrainSense Survey_mcr_experimental_extensions"
                    ),
                    False,
                )
                self.assertNotIn(
                    "BrainSense Survey_mcr_method", st.session_state
                )
                self.assertEqual(
                    model.snapshot_aggrid_rows,
                    {
                        "BrainSense Survey_event_selection": [
                            {"Recording": 1, "Pass": "1/3"}
                        ]
                    },
                )
                archived_mcr_payload = {}

            sel_df = model.get_lfp_montage_timedomain_records(
                "BrainSense Survey"
            )
            ctx: dict[str, Any] = {
                "source_files": [cur_name],
                "selected_data": ["BrainSense Survey"],
                "streaming": {
                    "BrainSense Survey": {"selected_records": sel_df}
                },
                "precomputed_plot_data": (
                    {"archived_mcr": archived_mcr_payload}
                    if archived_mcr_payload
                    else {}
                ),
            }
            cbs = _capture_download_callables(dv, model, ctx)
            cur_bytes = _run_on_bare_worker_thread(
                cbs["download_app_snapshot_json_btn"]
            )
            cur_name = f"snapshot_cycle_{cycle_idx + 1}.json"
            parsed = json.loads(cur_bytes.decode("utf-8"))
            self.assertIn(
                "BrainSense Survey",
                parsed["precomputed_plot_data"].get("archived_mcr", {}),
            )

    def test_patient_a_to_b_to_a_and_concurrent_sessions_isolation(
        self,
    ) -> None:
        bytes_a = json.dumps(
            _build_synthetic_patient_payload(
                patient_id="PAT-A",
                first_name="Anna",
                last_name="Alpha",
                amp_scale=1.0,
            )
        ).encode("utf-8")
        bytes_b = json.dumps(
            _build_synthetic_patient_payload(
                patient_id="PAT-B",
                first_name="Bruno",
                last_name="Beta",
                amp_scale=2.5,
            )
        ).encode("utf-8")

        # Shared mutable DataModel & DataView reused across Patient A -> B -> A
        shared_model = DataModel()
        shared_dv = DataView()
        store = SessionStateStore(st.session_state)

        # Step 1: Patient A in DE
        fp_a_step = (("pat_a.json", len(bytes_a)),)
        fp_b_step = (("pat_b.json", len(bytes_b)),)
        store.sync_dataset_fingerprint(fp_a_step)
        set_ui_lang("de")
        shared_model.load_and_process_data(bytes_a, file_name="pat_a.json")
        shared_model.dataset_fingerprint = fp_a_step
        st.session_state["patient_specific_knob"] = "alpha_setting"
        st.session_state["export_report_clinician_notes"] = "Note exclusively A"
        st.session_state["_active_aggrid_selections"] = {
            "LFP Timeline_only_A": [{"Event": "A_Marker"}]
        }
        st.session_state[KEY_SNAPSHOT_AGGRID_PRESELECT] = {
            "LFP Timeline_only_A": [{"Event": "A_Marker"}]
        }
        st.session_state["_aggrid_prev_slot_LFP Timeline"] = 1
        sel_a = shared_model.get_lfp_montage_timedomain_records(
            "BrainSense Survey"
        )
        ctx_a = {
            "source_files": ["pat_a.json"],
            "selected_data": ["BrainSense Survey"],
            "streaming": {"BrainSense Survey": {"selected_records": sel_a}},
        }
        cbs_a1 = _capture_download_callables(shared_dv, shared_model, ctx_a)

        # Step 2: Switch in place to Patient B in ZH (mutating shared_model & ctx_a!)
        shared_dv.reset_report_capture()
        self.assertTrue(store.sync_dataset_fingerprint(fp_b_step))
        # Verify dataset-scoped AgGrid & notes caches were evicted!
        self.assertNotIn("_active_aggrid_selections", st.session_state)
        self.assertNotIn(KEY_SNAPSHOT_AGGRID_PRESELECT, st.session_state)
        self.assertNotIn("_aggrid_prev_slot_LFP Timeline", st.session_state)
        self.assertNotIn("export_report_clinician_notes", st.session_state)

        set_ui_lang("zh")
        shared_model.load_and_process_data(bytes_b, file_name="pat_b.json")
        shared_model.dataset_fingerprint = fp_b_step
        ctx_a["source_files"].append("MUTATED_AFTER_CAPTURE.json")
        st.session_state["patient_specific_knob"] = "beta_setting"
        st.session_state["export_report_clinician_notes"] = "Note exclusively B"
        st.session_state["_active_aggrid_selections"] = {
            "BrainSense Survey_only_B": [{"Pass": "B_Pass"}]
        }
        sel_b = shared_model.get_lfp_montage_timedomain_records(
            "BrainSense Survey"
        )
        ctx_b = {
            "source_files": ["pat_b.json"],
            "selected_data": ["BrainSense Survey"],
            "streaming": {"BrainSense Survey": {"selected_records": sel_b}},
        }
        cbs_b = _capture_download_callables(shared_dv, shared_model, ctx_b)

        # Step 3: Switch back to Patient A in EN
        shared_dv.reset_report_capture()
        self.assertTrue(store.sync_dataset_fingerprint(fp_a_step))
        self.assertNotIn("_active_aggrid_selections", st.session_state)
        set_ui_lang("en")
        shared_model.load_and_process_data(bytes_a, file_name="pat_a.json")
        shared_model.dataset_fingerprint = fp_a_step
        st.session_state["patient_specific_knob"] = "alpha_reloaded"
        cbs_a2 = _capture_download_callables(
            shared_dv,
            shared_model,
            {
                "source_files": ["pat_a.json"],
                "selected_data": ["BrainSense Survey"],
                "streaming": {"BrainSense Survey": {"selected_records": sel_a}},
            },
        )

        # Execute ALL deferred callables concurrently on bare worker threads!
        with ThreadPoolExecutor(max_workers=4) as pool:
            fut_a1_json = pool.submit(cbs_a1["download_app_snapshot_json_btn"])
            fut_a1_html = pool.submit(cbs_a1["download_app_readonly_html_btn"])
            fut_b_json = pool.submit(cbs_b["download_app_snapshot_json_btn"])
            fut_b_html = pool.submit(cbs_b["download_app_readonly_html_btn"])
            fut_a2_json = pool.submit(cbs_a2["download_app_snapshot_json_btn"])

            snap_a1 = json.loads(fut_a1_json.result(timeout=30).decode("utf-8"))
            html_a1 = fut_a1_html.result(timeout=30).decode("utf-8")
            snap_b = json.loads(fut_b_json.result(timeout=30).decode("utf-8"))
            html_b = fut_b_html.result(timeout=30).decode("utf-8")
            snap_a2 = json.loads(fut_a2_json.result(timeout=30).decode("utf-8"))

        # Patient A1 packet remained 100% detached from subsequent Patient B mutation
        self.assertEqual(
            snap_a1["patient_and_device"]["patient_info"]["Patient ID"], "PAT-A"
        )
        self.assertEqual(
            snap_a1["_dbs_app_snapshot_meta"]["source_files"], ["pat_a.json"]
        )
        self.assertEqual(
            snap_a1["aggrid_selected_rows"],
            {"LFP Timeline_only_A": [{"Event": "A_Marker"}]},
        )
        self.assertIn("Note exclusively A", html_a1)
        self.assertNotIn("PAT-B", html_a1)
        self.assertNotIn("Note exclusively B", html_a1)

        # Patient B packet has zero stale LFP Timeline_only_A or PAT-A bleed
        self.assertEqual(
            snap_b["patient_and_device"]["patient_info"]["Patient ID"], "PAT-B"
        )
        self.assertEqual(
            snap_b["aggrid_selected_rows"],
            {"BrainSense Survey_only_B": [{"Pass": "B_Pass"}]},
        )
        self.assertNotIn("LFP Timeline_only_A", snap_b["aggrid_selected_rows"])
        self.assertIn('lang="zh"', html_b)
        self.assertIn("Note exclusively B", html_b)
        self.assertNotIn("PAT-A", html_b)

        # Patient A2 packet reflects clean return to PAT-A with empty AgGrid map
        self.assertEqual(
            snap_a2["patient_and_device"]["patient_info"]["Patient ID"], "PAT-A"
        )
        self.assertEqual(snap_a2["aggrid_selected_rows"], {})
        self.assertEqual(
            snap_a2["ui_state"].get("patient_specific_knob"), "alpha_reloaded"
        )

    def test_detach_export_value_and_clone_plotly_branch_saturation(
        self,
    ) -> None:
        ro_arr = np.array([1.0, 2.0], dtype=np.float64)
        ro_arr.setflags(write=False)
        rw_arr = np.array([3.0, 4.0], dtype=np.float64)
        df_orig = pd.DataFrame({"a": [1, 2]})
        composite = {
            "lst": [1, (2, 3)],
            "set_v": {"x", "y"},
            "df": df_orig,
            "ro": ro_arr,
            "rw": rw_arr,
            "prim": "immutable",
        }
        detached = ClinicalReportExporter.detach_export_value(composite)
        self.assertIs(detached["ro"], ro_arr)
        self.assertIsNot(detached["rw"], rw_arr)
        self.assertIsNot(detached["df"], df_orig)
        self.assertEqual(detached["set_v"], {"x", "y"})
        self.assertIsNot(detached["set_v"], composite["set_v"])
        self.assertEqual(detached["lst"], [1, (2, 3)])

        # Non-Plotly objects return unchanged from clone_plotly_figure_with_i18n_base
        self.assertIsNone(clone_plotly_figure_with_i18n_base(None))
        stub_obj = {"not": "a_figure"}
        self.assertIs(clone_plotly_figure_with_i18n_base(stub_obj), stub_obj)

        # EN figure (no _I18N_FIG_BASE_REGISTRY entry) & DE figure (with registry + GC)
        fig_en = go.Figure(go.Scatter(x=[1, 2], y=[3, 4], name="Contact 0"))
        localize_plotly_figure(fig_en, lang="en")
        clone_en = clone_plotly_figure_with_i18n_base(fig_en)
        self.assertIsNot(clone_en, fig_en)

        fig_de = go.Figure(
            go.Scatter(
                x=[1, 2],
                y=[3, 4],
                name="Contact 0",
                customdata=[["Contact 0", 42], ["Contact 1", 99]],
            )
        )
        localize_plotly_figure(fig_de, lang="de")
        self.assertEqual(list(fig_de.data[0].customdata[0]), ["Kontakt 0", 42])
        clone_de = clone_plotly_figure_with_i18n_base(fig_de)
        self.assertIsNot(clone_de, fig_de)
        localize_plotly_figure(clone_de, lang="en")
        self.assertEqual(clone_de.data[0].name, "Contact 0")
        self.assertEqual(fig_de.data[0].name, "Kontakt 0")
        clone_de_restored = clone_plotly_figure_with_i18n_base(fig_de)
        keep_base_ref = _I18N_FIG_BASE_REGISTRY.get(id(clone_de_restored))
        restore_plotly_english_base(clone_de_restored)
        del clone_de
        del clone_de_restored
        gc.collect()
        self.assertIsNotNone(keep_base_ref)

        # Edge inputs in capture_detached_export_packet & generate_readonly_html_report
        pkt_edge = ClinicalReportExporter.capture_detached_export_packet(
            model=object(),
            export_context=None,
            session_state_mapping={"_active_aggrid_selections": "bad"},
            clinician_notes="edge",
            captured_figures=["not_a_dict", {"section": "S", "fig": None}],
        )
        self.assertEqual(pkt_edge["aggrid_selected_rows"], {})
        self.assertEqual(pkt_edge["export_context"], {})
        self.assertEqual(len(pkt_edge["captured_figures"]), 1)

        dv = DataView()
        html_ui_lang = dv.generate_readonly_html_report(
            export_context={"selected_data": ["Impedance"]},
            ui_state={KEY_UI_LANG: "zh"},
        )
        self.assertIn("阻抗", html_ui_lang.decode("utf-8"))
        html_default_lang = dv.generate_readonly_html_report(
            export_context={"selected_data": ["Impedance"]},
            ui_state=None,
            lang=None,
        )
        self.assertIn("Impedance", html_default_lang.decode("utf-8"))


class TestF5I18n01Step2AndMullerHoverLocalizationContracts(unittest.TestCase):
    """F5-I18N-01: Localized Step-2 & Muller hovers + purity-gate enforcement."""

    def setUp(self) -> None:
        self._scoped_state = _ThreadScopedSessionState(threading.get_ident())
        self._state_patcher = patch.object(
            st, "session_state", self._scoped_state
        )
        self._state_patcher.start()
        set_ui_lang("en")

    def tearDown(self) -> None:
        set_ui_lang("en")
        self._state_patcher.stop()

    def test_step2_and_muller_hover_localization_roundtrip_and_idempotency(
        self,
    ) -> None:
        pairs = [
            "01",
            "02",
            "03",
            "12",
            "13",
            "23",
            "1A1B",
            "1A1C",
            "1B1C",
            "2A2B",
            "2A2C",
            "2B2C",
            "1A2A",
            "1B2B",
            "1C2C",
        ]
        rec_dir = _synth_bipolar_record(
            {p: {"tones": [(20.0, float(i + 2))]} for i, p in enumerate(pairs)},
            duration_sec=8.0,
        )
        rec_ring = _synth_bipolar_record(
            {
                p: {"tones": [(20.0, float(i + 2))]}
                for i, p in enumerate(pairs[:6])
            },
            duration_sec=8.0,
        )
        ring4_h = DataProcessor.prepare_monopolar_review_ranking(
            [rec_ring],
            params={"method": "muller_ring", "feature_mode": "raw_beta"},
            raw_json=_lead_raw_json(left_model="3389"),
        )["hemispheres"]["Left"]
        seg6_h = DataProcessor.prepare_monopolar_review_ranking(
            [rec_dir],
            params={"method": "behnke", "feature_mode": "raw_beta"},
            raw_json=_lead_raw_json(left_model="B33005"),
        )["hemispheres"]["Left"]
        oct8_h = {
            "weight_contacts": ["0", "1A", "1B", "1C", "2A", "2B", "2C", "3"],
            "weight_pairs": ["0–1", "1–2", "2–3"],
            "weight_matrix": [[0.3, 0.3, 0.4]] * 8,
            "contrib_matrix": [[1.0, 2.0, 3.0]] * 8,
        }

        for scope_name, hemi in (
            ("ring4", ring4_h),
            ("seg6", seg6_h),
            ("oct8", oct8_h),
        ):
            with self.subTest(scope=scope_name):
                set_ui_lang("en")
                fig = DataView._build_mcr_step2_weight_matrix_figure(hemi)
                self.assertEqual(len(fig.data), 2)
                base_snap = [
                    (
                        list(tr.x),
                        list(tr.y),
                        np.asarray(tr.z).copy(),
                        np.asarray(tr.text).copy(),
                    )
                    for tr in fig.data
                ]
                for tr in fig.data:
                    self.assertNotIn("%{y}", tr.hovertemplate)
                    self.assertIn("%{customdata}", tr.hovertemplate)

                for lang, prefix_expected in (
                    ("en", "Contact "),
                    ("de", "Kontakt "),
                    ("zh", "触点 "),
                    ("en", "Contact "),
                ):
                    set_ui_lang(lang)
                    # Call twice to prove idempotency
                    localize_plotly_figure(fig, lang=lang)
                    localize_plotly_figure(fig, lang=lang)
                    for tr, (bx, by, bz, btxt) in zip(fig.data, base_snap):
                        self.assertEqual(list(tr.x), bx)
                        self.assertEqual(list(tr.y), by)
                        np.testing.assert_array_equal(np.asarray(tr.z), bz)
                        np.testing.assert_array_equal(np.asarray(tr.text), btxt)
                        flat_cd = [
                            cell for row in tr.customdata for cell in row
                        ]
                        self.assertTrue(
                            all(
                                str(c).startswith(prefix_expected)
                                for c in flat_cd
                            ),
                            flat_cd,
                        )
                        if lang != "en":
                            self.assertFalse(
                                any("Contact " in str(c) for c in flat_cd),
                                flat_cd,
                            )

                # Standalone HTML report export in DE and ZH must also localize customdata
                first_suffix = "1A" if scope_name == "seg6" else "0"
                for rep_lang, rep_prefix in (
                    ("de", "Kontakt "),
                    ("zh", "触点 "),
                ):
                    rep_html = (
                        ClinicalReportExporter.generate_readonly_html_report(
                            export_context={
                                "selected_data": ["BrainSense Survey"]
                            },
                            captured_figures=[
                                {
                                    "section": "BrainSense Survey",
                                    "subsection": "Step 2",
                                    "fig": fig,
                                }
                            ],
                            lang=rep_lang,
                        ).decode("utf-8")
                    )
                    specs = _extract_embedded_html_plotly_specs(rep_html)
                    self.assertEqual(len(specs), 1)
                    for tr_spec in specs[0]["data"]:
                        self.assertEqual(
                            tr_spec["customdata"][0][0],
                            f"{rep_prefix}{first_suffix}",
                        )

                restore_plotly_english_base(fig)
                self.assertTrue(
                    str(fig.data[0].customdata[0][0]).startswith("Contact ")
                )

        # Also verify Muller 4x4 procedure figure customdata hover localization
        set_ui_lang("en")
        muller_fig = DataView._build_mcr_muller_procedure_figure(ring4_h)
        self.assertIsNotNone(muller_fig)
        for tr in muller_fig.data:
            self.assertNotIn("%{y}", tr.hovertemplate)
            self.assertNotIn("%{x}", tr.hovertemplate)
            self.assertIn("%{customdata[0]}", tr.hovertemplate)
        localize_plotly_figure(muller_fig, lang="zh")
        self.assertEqual(muller_fig.data[0].customdata[0][0][0], "环形触点 0")
        localize_plotly_figure(muller_fig, lang="en")
        self.assertEqual(muller_fig.data[0].customdata[0][0][0], "Ring 0")

    def test_purity_gate_catches_raw_hover_category_interpolation_even_with_ticktext(
        self,
    ) -> None:
        leaky_de = go.Figure(
            go.Heatmap(
                x=["0–1"],
                y=["Contact 0"],
                z=[[0.75]],
                hovertemplate="<b>%{y} ← %{x}</b><br>Gewicht: %{z:.4f}<extra></extra>",
            )
        )
        leaky_de.update_yaxes(
            tickmode="array", tickvals=["Contact 0"], ticktext=["Kontakt 0"]
        )
        de_items = _extract_fig_dict_strings(leaky_de.to_dict())
        de_leaks = _find_de_english_leaks(de_items, set())
        self.assertTrue(
            any("Contact 0" in v for v in de_leaks),
            f"Expected DE purity gate to catch raw %{{y}} Contact 0 leak, got: {de_leaks}",
        )

        leaky_zh = go.Figure(
            go.Heatmap(
                x=["0–1"],
                y=["Contact 0"],
                z=[[0.75]],
                hovertemplate="<b>%{y} ← %{x}</b><br>权重: %{z:.4f}<extra></extra>",
            )
        )
        leaky_zh.update_yaxes(
            tickmode="array", tickvals=["Contact 0"], ticktext=["触点 0"]
        )
        zh_items = _extract_fig_dict_strings(leaky_zh.to_dict())
        zh_leaks = _find_zh_english_leaks(zh_items)
        self.assertTrue(
            any("Contact 0" in v for v in zh_leaks),
            f"Expected ZH purity gate to catch raw %{{y}} Contact 0 leak, got: {zh_leaks}",
        )

        # Clean customdata Step-2 figure produces ZERO DE/ZH leaks
        clean_hemi = {
            "weight_contacts": ["0", "1A"],
            "weight_pairs": ["0–1"],
            "weight_matrix": [[0.6], [0.4]],
            "contrib_matrix": [[1.2], [0.8]],
        }
        fig_clean = DataView._build_mcr_step2_weight_matrix_figure(clean_hemi)
        localize_plotly_figure(fig_clean, lang="de")
        self.assertEqual(
            _find_de_english_leaks(
                _extract_fig_dict_strings(fig_clean.to_dict()), set()
            ),
            [],
        )
        localize_plotly_figure(fig_clean, lang="zh")
        self.assertEqual(
            _find_zh_english_leaks(
                _extract_fig_dict_strings(fig_clean.to_dict())
            ),
            [],
        )

    def test_real_chromium_svg_pointer_hover_step2_in_de_and_zh(self) -> None:
        chrome_bin = _find_chrome_binary()
        if not chrome_bin:
            return

        hemi = {
            "weight_contacts": ["0", "1A", "1B", "1C", "2A", "2B", "2C", "3"],
            "weight_pairs": ["0–1", "1–2", "2–3"],
            "weight_matrix": [[0.3, 0.3, 0.4]] * 8,
            "contrib_matrix": [[1.0, 2.0, 3.0]] * 8,
        }
        fig = DataView._build_mcr_step2_weight_matrix_figure(hemi)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_d:
            tmp_dir = Path(tmp_d)
            os.environ.setdefault("MPLCONFIGDIR", str(tmp_dir / "mpl"))
            html_de = tmp_dir / "step2_de.html"
            html_zh = tmp_dir / "step2_zh.html"
            rep_de = tmp_dir / "readonly_report_de.html"
            rep_zh = tmp_dir / "readonly_report_zh.html"
            localize_plotly_figure(fig, lang="de")
            fig.write_html(html_de, include_plotlyjs=True)
            localize_plotly_figure(fig, lang="zh")
            fig.write_html(html_zh, include_plotlyjs=True)
            rep_de.write_bytes(
                ClinicalReportExporter.generate_readonly_html_report(
                    export_context={"selected_data": ["BrainSense Survey"]},
                    captured_figures=[
                        {
                            "section": "BrainSense Survey",
                            "subsection": "Step 2 Weight Matrix",
                            "fig": fig,
                        }
                    ],
                    lang="de",
                )
            )
            rep_zh.write_bytes(
                ClinicalReportExporter.generate_readonly_html_report(
                    export_context={"selected_data": ["BrainSense Survey"]},
                    captured_figures=[
                        {
                            "section": "BrainSense Survey",
                            "subsection": "Step 2 Weight Matrix",
                            "fig": fig,
                        }
                    ],
                    lang="zh",
                )
            )

            port = _find_free_port()
            proc = subprocess.Popen(
                [
                    chrome_bin,
                    "--headless=new",
                    "--no-sandbox",
                    "--disable-gpu",
                    "--window-size=1500,1000",
                    f"--user-data-dir={tmp_dir / 'profile'}",
                    f"--remote-debugging-port={port}",
                    "about:blank",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            try:
                _wait_http_ok(f"http://127.0.0.1:{port}/json/version")

                async def _verify_dom_hover() -> None:
                    with urllib.request.urlopen(
                        f"http://127.0.0.1:{port}/json/list", timeout=5.0
                    ) as resp:
                        targets = json.loads(resp.read().decode("utf-8"))
                    page = next(t for t in targets if t.get("type") == "page")
                    ws = await websocket_connect(page["webSocketDebuggerUrl"])
                    c = _CDPClient(ws)
                    try:
                        await c.call("Page.enable")
                        await c.call("Runtime.enable")
                        for path_h, expected_tok in (
                            (html_de, "Kontakt 0"),
                            (html_zh, "触点 0"),
                            (rep_de, "Kontakt 0"),
                            (rep_zh, "触点 0"),
                        ):
                            await c.call(
                                "Page.navigate", {"url": path_h.as_uri()}
                            )
                            for _ in range(80):
                                ready = await c.eval_js(
                                    "Boolean(document.querySelector('.js-plotly-plot')?._fullLayout)"
                                )
                                if ready:
                                    break
                                await asyncio.sleep(0.1)
                            await c.eval_js(
                                "document.querySelector('.js-plotly-plot')?.scrollIntoView({block: 'center'})"
                            )
                            await asyncio.sleep(0.05)
                            for sub_idx in (0, 1):
                                sfx = "" if sub_idx == 0 else "2"
                                pt = await c.eval_js(
                                    "(() => {"
                                    "const g = document.querySelector('.js-plotly-plot');"
                                    f"const t = g.data[{sub_idx}];"
                                    f"const ax = g._fullLayout.xaxis{sfx};"
                                    f"const ay = g._fullLayout.yaxis{sfx};"
                                    "const r = g.getBoundingClientRect();"
                                    "return {x: r.x + ax._offset + ax.d2p(t.x[0]), y: r.y + ay._offset + ay.d2p(t.y[0])};"
                                    "})()"
                                )
                                await c.call(
                                    "Input.dispatchMouseEvent",
                                    {
                                        "type": "mouseMoved",
                                        "x": float(pt["x"]),
                                        "y": float(pt["y"]),
                                    },
                                )
                                hover_txt = ""
                                for _ in range(30):
                                    hover_txt = await c.eval_js(
                                        "Array.from(document.querySelectorAll('.hoverlayer text')).map(n => n.textContent).join(' | ')"
                                    )
                                    if hover_txt:
                                        break
                                    await asyncio.sleep(0.05)
                                self.assertIn(expected_tok, hover_txt)
                                self.assertNotIn("Contact ", hover_txt)
                    finally:
                        ws.close()

                asyncio.run(_verify_dom_hover())
            finally:
                proc.terminate()
                proc.wait(timeout=10)


def _build_f6_detached_fixture() -> tuple[
    DataModel, dict[str, Any], dict[str, Any]
]:
    model = DataModel()
    ro_wave = np.arange(20, dtype=np.float64)
    ro_wave.setflags(write=False)
    model._json_data = {
        "IndefiniteStreaming": [
            {
                "Channel": "ZERO_AND_ONE_LEFT",
                "TimeDomainData": ro_wave,
                "TherapySnapshot": {"Left": {"Amplitude": 1.0}},
            }
        ]
    }
    model._patient_info = {
        "Patient ID": "SYN-A",
        "First Name": "Synthetic",
        "Last Name": "A",
    }
    model._snapshot_precomputed = {"mcr": {"rows": [{"score": 12.5}]}}
    ui_state: dict[str, Any] = {
        KEY_UI_LANG: "de",
        "data_summary": ["Indefinite Streaming"],
        "Indefinite Streaming_spec_nperseg": 512,
        "_active_aggrid_selections": {
            "Indefinite Streaming_record_selection": [{"Recording": 1}]
        },
    }
    export_ctx: dict[str, Any] = {
        "selected_data": ["Indefinite Streaming"],
        "streaming": {
            "Indefinite Streaming": {
                "selected_channels": [],
                "spectrogram_params": {"nperseg": 512},
            }
        },
    }
    return model, ui_state, export_ctx


class TestF6Qa01DeepClosureBoundaryContracts(unittest.TestCase):
    """F6-QA-01: Deep synthetic behavioral contracts across NX001..NX012."""

    def test_capture_context_detaches_nested_values(self) -> None:
        model, ui_s, ctx = _build_f6_detached_fixture()
        pkt = ClinicalReportExporter.capture_detached_export_packet(
            model, ctx, ui_s
        )
        ctx["streaming"]["Indefinite Streaming"]["spectrogram_params"][
            "nperseg"
        ] = 4096
        ctx["streaming"]["Indefinite Streaming"]["selected_channels"].append(
            "1-2-Right"
        )
        stream_pkt = pkt["export_context"]["streaming"]["Indefinite Streaming"]
        self.assertEqual(stream_pkt["spectrogram_params"]["nperseg"], 512)
        self.assertEqual(stream_pkt["selected_channels"], [])

    def test_capture_ui_state_and_aggrid_rows_are_deep_detached(self) -> None:
        model, ui_s, ctx = _build_f6_detached_fixture()
        pkt = ClinicalReportExporter.capture_detached_export_packet(
            model, ctx, ui_s
        )
        ui_s["data_summary"].append("BrainSense Survey")
        ui_s["_active_aggrid_selections"][
            "Indefinite Streaming_record_selection"
        ][0]["Recording"] = 9
        self.assertEqual(
            pkt["ui_state"]["data_summary"], ["Indefinite Streaming"]
        )
        self.assertEqual(
            pkt["aggrid_selected_rows"][
                "Indefinite Streaming_record_selection"
            ],
            [{"Recording": 1}],
        )

    def test_model_clone_detaches_deep_patient_archive_and_snapshot(
        self,
    ) -> None:
        model, ui_s, ctx = _build_f6_detached_fixture()
        pkt = ClinicalReportExporter.capture_detached_export_packet(
            model, ctx, ui_s
        )
        model._patient_info["Patient ID"] = "SYN-B"
        model._json_data["IndefiniteStreaming"][0]["TherapySnapshot"]["Left"][
            "Amplitude"
        ] = 5.0
        model._snapshot_precomputed["mcr"]["rows"][0]["score"] = 99.0
        cloned = pkt["model"]
        self.assertEqual(cloned._patient_info["Patient ID"], "SYN-A")
        self.assertEqual(
            cloned._json_data["IndefiniteStreaming"][0]["TherapySnapshot"][
                "Left"
            ]["Amplitude"],
            1.0,
        )
        self.assertEqual(
            cloned._snapshot_precomputed["mcr"]["rows"][0]["score"], 12.5
        )

    def test_model_clone_shares_readonly_and_detaches_writable_arrays(
        self,
    ) -> None:
        model, _, _ = _build_f6_detached_fixture()
        writable = np.array([3.0, 4.0], dtype=np.float64)
        model.__dict__["_writable_probe"] = writable
        cloned = model.clone_detached_for_export()
        self.assertIs(
            cloned._json_data["IndefiniteStreaming"][0]["TimeDomainData"],
            model._json_data["IndefiniteStreaming"][0]["TimeDomainData"],
        )
        writable[0] = 99.0
        self.assertEqual(cloned.__dict__["_writable_probe"][0], 3.0)
        self.assertFalse(
            cloned._json_data["IndefiniteStreaming"][0][
                "TimeDomainData"
            ].flags.writeable
        )

    def test_detach_export_value_clones_numeric_dataframe(self) -> None:
        df = pd.DataFrame({"Recording": [1, 2]})
        out = ClinicalReportExporter.detach_export_value({"selected": df})
        df.loc[0, "Recording"] = 7
        self.assertEqual(int(out["selected"].loc[0, "Recording"]), 1)

    def test_clone_plotly_figure_preserves_source_and_english_base(
        self,
    ) -> None:
        fig = go.Figure(
            go.Heatmap(
                x=["0-1"],
                y=["1A"],
                z=[[0.25]],
                text=[[0.25]],
                customdata=[[["Contact 0", 42.0]]],
                hovertemplate="%{customdata[0]} %{customdata[1]}",
            )
        )
        localize_plotly_figure(fig, lang="de")
        before_json = copy.deepcopy(fig.to_plotly_json())
        cloned = clone_plotly_figure_with_i18n_base(fig)
        self.assertIsNot(cloned, fig)
        for lang_code in ("zh", "en", "de", "en"):
            localize_plotly_figure(cloned, lang=lang_code)
            self.assertEqual(
                cloned.data[0].customdata[0][0][0],
                tr_text("Contact 0", lang=lang_code),
            )
            self.assertEqual(cloned.data[0].customdata[0][0][1], 42.0)
            np.testing.assert_array_equal(cloned.data[0].text, [[0.25]])
        self.assertEqual(fig.to_plotly_json(), before_json)

    def test_map_nested_seq_localizes_deep_tuples_and_keeps_numeric_types(
        self,
    ) -> None:
        nested_in = _clone_nested_seq((("Contact 0", ("Contact 1A",)),))
        nested_zh = _map_nested_seq(nested_in, lambda s: tr_text(s, lang="zh"))
        self.assertEqual(nested_zh, [["触点 0", ["触点 1A"]]])
        self.assertEqual(nested_in, [["Contact 0", ["Contact 1A"]]])

        mixed_val: list[Any] = [
            "Contact 0",
            0,
            1.25,
            None,
            False,
            ["1A", "0-1"],
        ]
        mixed_de = _map_nested_seq(mixed_val, lambda s: tr_text(s, lang="de"))
        self.assertEqual(
            mixed_de, ["Kontakt 0", 0, 1.25, None, False, ["1A", "0-1"]]
        )
        self.assertIs(type(mixed_de[1]), int)
        self.assertIs(type(mixed_de[2]), float)

    def test_sync_dataset_fingerprint_evicts_on_changed_secondary_file(
        self,
    ) -> None:
        fp_a = (("same.json", 100, "a"), ("visit.json", 200, "b"))
        fp_b = (fp_a[0], ("visit.json", 200, "c"))
        raw_state: dict[str, Any] = {
            KEY_ACTIVE_DATASET_FP: fp_a,
            "_active_aggrid_selections": {"rows": [1]},
        }
        store = SessionStateStore(raw_state)
        self.assertTrue(store.sync_dataset_fingerprint(fp_b))
        self.assertEqual(raw_state[KEY_ACTIVE_DATASET_FP], fp_b)
        self.assertNotIn("_active_aggrid_selections", raw_state)

    def test_snapshot_aggrid_preselect_evicts_only_on_dataset_switch(
        self,
    ) -> None:
        fp_a = (("a", 100, "a"),)
        fp_b = (("b", 100, "b"),)
        raw_state: dict[str, Any] = {
            KEY_ACTIVE_DATASET_FP: fp_a,
            KEY_SNAPSHOT_AGGRID_PRESELECT: {"rows": [1]},
        }
        store = SessionStateStore(raw_state)
        self.assertFalse(store.sync_dataset_fingerprint(fp_a))
        self.assertIn(KEY_SNAPSHOT_AGGRID_PRESELECT, raw_state)
        self.assertTrue(store.sync_dataset_fingerprint(fp_b))
        self.assertNotIn(KEY_SNAPSHOT_AGGRID_PRESELECT, raw_state)

    def test_purity_gate_catches_raw_x_hover_and_indexed_customdata(
        self,
    ) -> None:
        fig_x = go.Figure(
            go.Scatter(x=["Contact 0"], y=[1.0], hovertemplate="%{x}")
        )
        fig_x.update_xaxes(
            tickmode="array", tickvals=["Contact 0"], ticktext=["Kontakt 0"]
        )
        self.assertTrue(
            _find_de_english_leaks(
                _extract_fig_dict_strings(fig_x.to_dict()), set()
            )
        )

        fig_cd = go.Figure(
            go.Scatter(
                x=[0.0],
                y=[1.0],
                customdata=[["Contact 1A", 7]],
                hovertemplate="%{customdata[0]}",
            )
        )
        cd_items = _extract_fig_dict_strings(fig_cd.to_dict())
        self.assertTrue(_find_de_english_leaks(cd_items, set()))
        self.assertTrue(_find_zh_english_leaks(cd_items))


class TestF6I18n01SiblingCouplingAndBuschLocalizationContracts(
    unittest.TestCase
):
    """F6-I18N-01: PAC/PPC/AAC hovers & annotations, Busch Step-2, & purity."""

    def setUp(self) -> None:
        self._scoped_state = _ThreadScopedSessionState(threading.get_ident())
        self._state_patcher = patch.object(
            st, "session_state", self._scoped_state
        )
        self._state_patcher.start()
        set_ui_lang("en")

    def tearDown(self) -> None:
        set_ui_lang("en")
        self._state_patcher.stop()

    def test_pac_ppc_aac_individual_and_averaged_hovers_and_annotations(
        self,
    ) -> None:
        dv = DataView()
        p_grid = np.array([10.0, 20.0])
        a_grid = np.array([50.0, 95.0])
        mat_val = np.array([[0.01, 0.02], [0.03, 0.05]])
        forbidden_tokens = (
            "High-Band Phase Frequency",
            "Low-Band Amplitude Frequency",
            "High-Band Amplitude Frequency",
            "Stim Rate",
            "Folded Stim Alias",
            "Coupling Strength",
            "Peak PPC",
            "Peak AAC",
            "Peak: 20°",
        )

        def _enable_all_avg(df_obj: Any, **_: Any) -> pd.DataFrame:
            out = df_obj.copy()
            if "Include in Average?" in out.columns:
                out["Include in Average?"] = True
            return out

        for method in ("pac", "ppc", "aac"):
            set_ui_lang("en")
            captured: list[tuple[str, go.Figure]] = []

            def _cap(
                fig_obj: go.Figure,
                *_: Any,
                _sink: list[tuple[str, go.Figure]] = captured,
                **kw: Any,
            ) -> None:
                _sink.append((str(kw.get("key") or len(_sink)), fig_obj))

            recs = [
                {
                    "key": f"2025-02-10|Syn{idx}",
                    "channel": ch_nm,
                    "method": method,
                    "phase_grid": p_grid,
                    "amp_grid": a_grid,
                    "pac_matrix": mat_val,
                    "max_pac_val": 2.5 if is_z else 0.05,
                    "raw_max_mi": 0.05,
                    "max_phase_freq": 20.0,
                    "max_amp_freq": 80.0,
                    "preferred_phase_deg": 20.0,
                    "peak_nm_ratio": 3,
                    "z_score_norm": is_z,
                    "stim_hz": stim_hz,
                    "stim_ma": 2.0,
                    "clean_duration_s": 12.0,
                    "n_segments_used": 2,
                    "peak_phase_dist": [0.35, 0.65],
                    "phase_centers_deg": [-90.0, 90.0],
                }
                for idx, (ch_nm, stim_hz, is_z) in enumerate(
                    (
                        ("0-2-Left", 61.0, False),
                        ("0-2-Left", 180.0, False),
                        ("1-3-Right", 61.0, True),
                        ("1-3-Right", 180.0, True),
                    )
                )
            ]
            with (
                patch.object(
                    DataView, "_render_and_capture_plotly", side_effect=_cap
                ),
                patch.object(
                    DataView, "_use_legacy_mocked_tabs", return_value=True
                ),
                patch.object(st, "data_editor", side_effect=_enable_all_avg),
            ):
                dv.display_2d_pac_comodulogram(
                    {"individual": recs}, key_prefix=f"f6_{method}"
                )

            heatmaps = [
                f for _, f in captured if f.data and f.data[0].type == "heatmap"
            ]
            self.assertGreaterEqual(len(heatmaps), 6)
            en_annots = [
                str(a.text or "")
                for _, f in captured
                for a in (f.layout.annotations or [])
            ]
            self.assertIn("Stim Rate (61 Hz)", en_annots)
            self.assertIn("Folded Stim Alias (70.0 Hz)", en_annots)

            baselines = [
                (
                    list(hm.data[0].x),
                    list(hm.data[0].y),
                    np.asarray(hm.data[0].z).copy(),
                )
                for hm in heatmaps
            ]
            for lang_code in ("de", "zh"):
                set_ui_lang(lang_code)
                for _, fig in captured:
                    localize_plotly_figure(fig, lang=lang_code)
                    localize_plotly_figure(fig, lang=lang_code)
                    items = _extract_fig_dict_strings(fig.to_dict())
                    if lang_code == "de":
                        self.assertEqual(
                            _find_de_english_leaks(items, set()), []
                        )
                    else:
                        self.assertEqual(_find_zh_english_leaks(items), [])
                    for tr in fig.data:
                        ht = str(getattr(tr, "hovertemplate", "") or "")
                        nm = str(getattr(tr, "name", "") or "")
                        for tok in forbidden_tokens:
                            self.assertNotIn(tok, ht)
                            self.assertNotIn(tok, nm)
                    for ann in fig.layout.annotations or []:
                        ann_txt = str(ann.text or "")
                        for tok in forbidden_tokens:
                            self.assertNotIn(tok, ann_txt)
                for hm, (bx, by, bz) in zip(heatmaps, baselines):
                    self.assertEqual(list(hm.data[0].x), bx)
                    self.assertEqual(list(hm.data[0].y), by)
                    np.testing.assert_array_equal(np.asarray(hm.data[0].z), bz)

                rep_html = ClinicalReportExporter.generate_readonly_html_report(
                    export_context={"selected_data": ["BrainSense Streaming"]},
                    captured_figures=[
                        {
                            "section": "BrainSense Streaming",
                            "subsection": k_nm,
                            "fig": f_obj,
                        }
                        for k_nm, f_obj in captured[:3]
                    ],
                    lang=lang_code,
                ).decode("utf-8")
                emb_specs = _extract_embedded_html_plotly_specs(rep_html)
                self.assertEqual(len(emb_specs), 3)
                for spec in emb_specs:
                    s_items = _extract_fig_dict_strings(spec)
                    if lang_code == "de":
                        self.assertEqual(
                            _find_de_english_leaks(s_items, set()), []
                        )
                    else:
                        self.assertEqual(_find_zh_english_leaks(s_items), [])

            set_ui_lang("en")
            for _, fig in captured:
                localize_plotly_figure(fig, lang="en")
            en_rt_annots = [
                str(a.text or "")
                for _, f in captured
                for a in (f.layout.annotations or [])
            ]
            self.assertIn("Stim Rate (61 Hz)", en_rt_annots)
            self.assertIn("Folded Stim Alias (70.0 Hz)", en_rt_annots)

    def test_time_resolved_cfc_and_busch_step2_localization_roundtrip(
        self,
    ) -> None:
        dv = DataView()
        ts_captured: list[go.Figure] = []
        with (
            patch.object(
                DataView,
                "_render_and_capture_plotly",
                side_effect=lambda f, *a, **kw: ts_captured.append(f),
            ),
            patch.object(
                DataView, "_use_legacy_mocked_tabs", return_value=True
            ),
        ):
            for method in ("pac", "ppc", "aac"):
                dv.display_cfc_heatmap(
                    [
                        {
                            "key": "2025-02-10|TR2D",
                            "channel": "0-2-Left",
                            "method": method,
                            "low_freq": (13, 30),
                            "high_freq": (60, 120),
                            "t": np.array([1.0, 2.0, 3.0]),
                            "cfc": np.array(
                                [[0.2, 0.3], [0.4, 0.1], [0.3, 0.2]]
                            ),
                            "coupling_trace": np.array([0.02, 0.04, 0.03]),
                            "preferred_phase_deg": np.array(
                                [-30.0, 15.0, 45.0]
                            ),
                            "phase_centers_deg": np.array([-90.0, 90.0]),
                            "stim_hz": 130.0,
                            "stim_ma": 1.8,
                            "nm_ratio": 2,
                            "smooth_str": " (Smoothed)",
                        },
                        {
                            "key": "2025-02-10|TR1D",
                            "channel": "1-3-Right",
                            "method": method,
                            "low_freq": (13, 30),
                            "high_freq": (60, 120),
                            "t": np.array([1.0, 2.0, 3.0]),
                            "cfc": np.array([0.02, 0.04, 0.03]),
                            "stim_hz": 130.0,
                            "stim_ma": 1.8,
                            "nm_ratio": 2,
                            "smooth_str": " (Smoothed)",
                        },
                    ],
                    key_prefix=f"f6_tr_{method}",
                )

        busch_fig = DataView._build_mcr_step2_weight_matrix_figure(
            {
                "method": "busch",
                "methods": {
                    "busch": {
                        "spectral_components": {
                            "freqs_band": [15.0, 20.0, 25.0],
                            "ring_spectra": {
                                "02": [1.0, 2.0, 1.5],
                                "13": [0.8, 1.6, 1.2],
                            },
                            "vertical_ratios": {
                                "A": [0.5, 0.6, 0.4],
                                "B": [0.3, 0.2, 0.4],
                                "C": [0.2, 0.2, 0.2],
                            },
                            "product_spectra": {
                                ck: [0.4, 0.8, 0.6]
                                for ck in ("1A", "1B", "1C", "2A", "2B", "2C")
                            },
                        }
                    }
                },
            }
        )
        self.assertIsNotNone(busch_fig)
        all_figs = [*ts_captured, busch_fig]

        for lang_code in ("de", "zh"):
            set_ui_lang(lang_code)
            for fig in all_figs:
                localize_plotly_figure(fig, lang=lang_code)
                items = _extract_fig_dict_strings(fig.to_dict())
                if lang_code == "de":
                    self.assertEqual(_find_de_english_leaks(items, set()), [])
                else:
                    self.assertEqual(_find_zh_english_leaks(items), [])
            for tr_fig in ts_captured:
                tr_txts = [
                    str(tr_fig.layout.title.text or ""),
                    *(str(a.text or "") for a in tr_fig.layout.annotations),
                ]
                joined_tr = " ".join(tr_txts)
                self.assertNotIn("Smoothed", joined_tr)
                self.assertIn(
                    "(Geglättet)" if lang_code == "de" else "(已平滑)",
                    joined_tr,
                )
            b_ann = [str(a.text or "") for a in busch_fig.layout.annotations]
            self.assertFalse(
                any("Vertical Directional Ratio" in t for t in b_ann)
            )
            self.assertFalse(any("Busch Product" in t for t in b_ann))
            self.assertNotEqual(
                str(busch_fig.layout.yaxis2.title.text or ""),
                "Directional Share",
            )

        set_ui_lang("en")
        for tr_fig in ts_captured:
            localize_plotly_figure(tr_fig, lang="en")
            joined_en = " ".join(
                [
                    str(tr_fig.layout.title.text or ""),
                    *(str(a.text or "") for a in tr_fig.layout.annotations),
                ]
            )
            self.assertIn("(Smoothed)", joined_en)
        localize_plotly_figure(busch_fig, lang="en")
        self.assertEqual(
            str(busch_fig.layout.yaxis2.title.text or ""), "Directional Share"
        )

    def test_purity_gate_catches_partial_german_and_chinese_segmented_hovers(
        self,
    ) -> None:
        ppc_de = (
            "Treibende Phasenfrequenz: %{x:.1f} Hz<br>"
            "High-Band Phase Frequency: %{y:.1f} Hz<br>"
            "Phasenkopplung (0–1): %{z:.3f}<extra></extra>"
        )
        ppc_zh = (
            "低频相位主导频率: %{x:.1f} Hz<br>"
            "High-Band Phase Frequency: %{y:.1f} Hz<br>"
            "相位锁定值 (0–1): %{z:.3f}<extra></extra>"
        )
        aac_de = (
            "Low-Band Amplitude Frequency: %{x:.1f} Hz<br>"
            "High-Band Amplitude Frequency: %{y:.1f} Hz<br>"
            "Hüllkurvenkorrelation: %{z:.3f}<extra></extra>"
        )
        aac_zh = (
            "Low-Band Amplitude Frequency: %{x:.1f} Hz<br>"
            "High-Band Amplitude Frequency: %{y:.1f} Hz<br>"
            "振幅包络相关系数: %{z:.3f}<extra></extra>"
        )
        smooth_leak = "130 Hz DBS / 1.8 mA (Smoothed)"
        self.assertTrue(_find_de_english_leaks([("hover", ppc_de)], set()))
        self.assertTrue(_find_de_english_leaks([("hover", aac_de)], set()))
        self.assertTrue(_find_zh_english_leaks([("hover", ppc_zh)]))
        self.assertTrue(_find_zh_english_leaks([("hover", aac_zh)]))
        self.assertTrue(_find_de_english_leaks([("title", smooth_leak)], set()))
        self.assertTrue(_find_zh_english_leaks([("title", smooth_leak)]))


if __name__ == "__main__":
    unittest.main()
