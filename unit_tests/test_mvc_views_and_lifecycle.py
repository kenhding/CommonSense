"""MVC Static Contracts & Lifecycle Coverage Suite for CommonSense.

Covers JS/CSS/asset static invariants, session-owner note isolation, fragment
export sync, AgGrid natural sort & locale persistence, and MVC lifecycle branches.
"""

from __future__ import annotations

import copy
from datetime import datetime, timedelta, timezone
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from controller import DataController
from core.diagnostics import FlightRecorder
from core.i18n import set_ui_lang
from core.report_exporter import ClinicalReportExporter
from core.session_store import SessionStateStore
import main as app_main
from model import DataModel
from processor import DataProcessor
from view import DataView
import views.streaming_view as streaming_view_mod


def _make_patient_json(
    first_name: str,
    last_name: str,
    patient_id: str,
    session_dt: str = "2025-02-10T09:00:00Z",
) -> dict:
    """Build a minimal valid Medtronic Percept JSON for a distinct patient."""
    fs = 250
    t = np.arange(500) / fs
    sig = (12.0 * np.sin(2 * np.pi * 20.0 * t)).tolist()
    return {
        "SessionDate": session_dt,
        "SessionEndDate": "2025-02-10T09:30:00Z",
        "ProgrammerTimezone": "UTC+01:00",
        "PatientInformation": {
            "Initial": {
                "PatientFirstName": first_name,
                "PatientLastName": last_name,
                "PatientId": patient_id,
                "Diagnosis": "DiagnosisDef.ParkinsonsDisease",
            },
            "Final": {
                "PatientFirstName": first_name,
                "PatientLastName": last_name,
                "PatientId": patient_id,
                "Diagnosis": "DiagnosisDef.ParkinsonsDisease",
            },
        },
        "DeviceInformation": {
            "Initial": {
                "Neurostimulator": "Percept PC",
                "NeurostimulatorModel": "B35200",
                "NeurostimulatorSerialNumber": f"SN-{patient_id}",
                "NeurostimulatorLocation": "Chest",
                "ImplantDate": "2024-05-01T00:00:00Z",
                "DeviceDateTime": session_dt,
                "OverdischargeCount": "0",
            },
            "Final": {
                "Neurostimulator": "Percept PC",
                "NeurostimulatorModel": "B35200",
                "NeurostimulatorSerialNumber": f"SN-{patient_id}",
                "NeurostimulatorLocation": "Chest",
                "ImplantDate": "2024-05-01T00:00:00Z",
                "DeviceDateTime": session_dt,
                "OverdischargeCount": "0",
            },
        },
        "BatteryInformation": {
            "BatteryPercentage": 92,
            "BatteryStatus": "OK",
            "EstimatedBatteryLifeMonths": 44,
        },
        "LeadConfiguration": {
            "Initial": [
                {
                    "Hemisphere": "HemisphereLocationDef.Left",
                    "LeadLocation": "STN",
                    "ElectrodeNumber": "0-3",
                    "Model": "LeadModelDef.LEAD_B33005",
                },
                {
                    "Hemisphere": "HemisphereLocationDef.Right",
                    "LeadLocation": "STN",
                    "ElectrodeNumber": "8-11",
                    "Model": "LeadModelDef.LEAD_B33015",
                },
            ],
            "Final": [],
        },
        "Groups": {
            "Initial": [
                {
                    "GroupId": "GroupIdDef.GROUP_A",
                    "ActiveGroup": True,
                    "ProgramSettings": {
                        "RateInHertz": 130,
                        "SensingChannel": [
                            {
                                "HemisphereLocation": (
                                    "HemisphereLocationDef.Left"
                                ),
                                "Channel": (
                                    "SensingElectrodeConfigDef."
                                    "ZERO_AND_TWO_LEFT"
                                ),
                                "AdaptiveTherapyStatus": (
                                    "AdaptiveTherapyStatusDef.ACTIVE"
                                ),
                                "UpperLfpThreshold": 1200,
                                "LowerLfpThreshold": 600,
                            },
                            {
                                "HemisphereLocation": (
                                    "HemisphereLocationDef.Right"
                                ),
                                "Channel": (
                                    "SensingElectrodeConfigDef."
                                    "ZERO_AND_TWO_RIGHT"
                                ),
                                "AdaptiveTherapyStatus": (
                                    "AdaptiveTherapyStatusDef.DISABLED"
                                ),
                                "UpperLfpThreshold": 1100,
                                "LowerLfpThreshold": 500,
                            },
                        ],
                    },
                }
            ],
            "Final": [],
        },
        "BrainSenseTimeDomain": [
            {
                "FirstPacketDateTime": "2025-02-10T09:05:00.000Z",
                "Channel": "ZERO_TWO_LEFT",
                "SampleRateInHz": fs,
                "TimeDomainData": sig,
                "TicksInMses": "0,250",
                "GlobalPacketSizes": "250,250",
                "Gain": "250",
            }
        ],
    }


class TestMvcStaticContractsAndLifecycle(unittest.TestCase):
    """Static JS/CSS/asset invariants, session-owner isolation, and fragment sync."""

    def setUp(self) -> None:
        st.session_state.clear()

    def tearDown(self) -> None:
        st.session_state.clear()

    def test_zero_literal_lt_and_structural_phi_sanitization(self) -> None:
        """overflow_tooltip_and_tabs.js has zero '<' and strips PHI."""
        js_path = os.path.join(
            _ROOT, "assets", "js", "overflow_tooltip_and_tabs.js"
        )
        with open(js_path, encoding="utf-8") as fh:
            js_src = fh.read()
        self.assertNotIn(
            "<",
            js_src,
            "Literal '<' found in overflow_tooltip_and_tabs.js!",
        )
        self.assertIn("option#", js_src)
        self.assertIn("tag#", js_src)
        self.assertIn("sanitizeTraceEventsForExport", js_src)
        self.assertIn("__dbsSanitizeTraceWidgetLabel", js_src)

        node_bin = shutil.which("node")
        if node_bin:
            harness = r"""
const fs = require('fs');
const src = fs.readFileSync(process.argv[1], 'utf8');
const start = src.indexOf('function sanitizeTraceWidgetLabel');
const end = src.indexOf('function recordClientUiEvent');
const fnCode = src.slice(start, end);
eval(fnCode);
const out1 = sanitizeTraceWidgetLabel(
  'Load Müller_Visit 2 (1).dbs_session for jane.doe@clinic.org /' + 'Users/dr/pat.json'
);
const out2 = sanitizeTraceWidgetLabel(
  'Download Session Snapshot (.json — Reloadable in App)'
);
console.log(JSON.stringify({ out1, out2 }));
"""
            proc = subprocess.run(
                [node_bin, "-e", harness, js_path],
                check=True,
                capture_output=True,
                text=True,
            )
            res = json.loads(proc.stdout.strip())
            self.assertNotIn("Müller", res["out1"])
            self.assertNotIn("jane.doe", res["out1"])
            self.assertNotIn("/" + "Users/dr", res["out1"])
            self.assertIn("[SESSION_JSON]", res["out1"])
            self.assertIn("[REDACTED_EMAIL]", res["out1"])
            self.assertIn("Reloadable in App", res["out2"])

    def test_orphaned_assets_deleted_and_active_preserved(self) -> None:
        """Orphaned assets removed, active assets & metric CSS preserved."""
        deleted_paths = [
            os.path.join(_ROOT, "assets", "ico", "site.webmanifest"),
            os.path.join(_ROOT, "assets", "ico", "favicon.ico"),
            os.path.join(_ROOT, "docs", "assets", "sidebar_logo.svg"),
        ]
        for p in deleted_paths:
            self.assertFalse(
                os.path.exists(p), f"Orphaned file still exists: {p}"
            )

        active_paths = [
            os.path.join(_ROOT, "assets", "ico", "favicon.svg"),
            os.path.join(_ROOT, "assets", "app_icon.png"),
            os.path.join(_ROOT, "assets", "sidebar_logo.png"),
            os.path.join(_ROOT, "docs", "assets", "logo.png"),
        ]
        for p in active_paths:
            self.assertTrue(os.path.exists(p), f"Active asset missing: {p}")

        css_path = os.path.join(_ROOT, "assets", "styles", "clinical_theme.css")
        with open(css_path, encoding="utf-8") as fh:
            css_src = fh.read()
        self.assertNotIn(".dbs-stack-sublist", css_src)
        self.assertIn('[class*="st-key-_sb_sublist_box_"]', css_src)
        # Responsive stMetric word-break and fluid font clamp rules
        self.assertIn(':has([data-testid="stMetric"])', css_src)
        self.assertIn("word-break: keep-all !important", css_src)
        self.assertIn("clamp(1.25rem", css_src)
        self.assertIn("clamp(0.88rem", css_src)

    def test_aggrid_natural_sort_total_preorder(self) -> None:
        """aggrid_natural_sort.js satisfies reflexivity & transitivity."""
        js_path = os.path.join(_ROOT, "assets", "js", "aggrid_natural_sort.js")
        node_bin = shutil.which("node")
        self.assertIsNotNone(node_bin, "Node.js should be available in Pixi/OS")
        script = r"""
const fs = require('fs');
const code = fs.readFileSync(process.argv[1], 'utf8');
const cmp = eval('(' + code.trim() + ')');

const c1 = cmp(2, '1,000');
const c2 = cmp('1,000', '1a');
const c3 = cmp(2, '1a');
const nanEq = cmp(NaN, NaN);
const emptyEq = cmp('—', null);

const domain = [
  -10, 0, 2, 10, '2', '10', '1,000', '+3.5',
  '0-2 Left', '0-3 Left', '1a', '10a', '2a', 'Case',
  null, undefined, '', '—', 'N/A', NaN
];
let violations = [];
for (let i = 0; i < domain.length; i++) {
  const a = domain[i];
  if (cmp(a, a) !== 0) violations.push(['refl', i]);
  for (let j = 0; j < domain.length; j++) {
    const b = domain[j];
    const ab = Math.sign(cmp(a, b));
    const ba = Math.sign(cmp(b, a));
    if (ab !== -ba) violations.push(['antisym', i, j, ab, ba]);
    for (let k = 0; k < domain.length; k++) {
      const c = domain[k];
      const bc = Math.sign(cmp(b, c));
      const ac = Math.sign(cmp(a, c));
      if (ab < 0 && bc < 0 && !(ac < 0)) {
        violations.push(['trans_<', i, j, k]);
      }
      if (ab <= 0 && bc <= 0 && !(ac <= 0)) {
        violations.push(['trans_<=', i, j, k]);
      }
    }
  }
}
console.log(JSON.stringify({ c1, c2, c3, nanEq, emptyEq, violations }));
"""
        proc = subprocess.run(
            [node_bin, "-e", script, js_path],
            check=True,
            capture_output=True,
            text=True,
        )
        out = json.loads(proc.stdout.strip())
        self.assertLess(out["c1"], 0)
        self.assertLess(out["c2"], 0)
        self.assertLess(out["c3"], 0)
        self.assertEqual(out["nanEq"], 0)
        self.assertEqual(out["emptyEq"], 0)
        self.assertEqual(out["violations"], [])

    def test_patient_switch_clears_clinician_notes_and_snapshot_keeps(
        self,
    ) -> None:
        """Switching ALPHA -> BETA clears notes; snapshot restores own."""
        alpha_raw = json.dumps(
            _make_patient_json("Alice", "Alpha", "PT-ALPHA")
        ).encode("utf-8")
        beta_raw = json.dumps(
            _make_patient_json("Bob", "Beta", "PT-BETA")
        ).encode("utf-8")

        rec = FlightRecorder(st.session_state)
        ctrl = DataController(DataModel(), DataView())
        ctrl._ingest_dataset_payload([alpha_raw], ["alpha.json"], False, rec)
        st.session_state["export_report_clinician_notes"] = (
            "ALPHA SECRET CLINICIAN NOTE"
        )
        st.session_state["_clinician_notes_owner_id"] = (
            st.session_state.get("_active_dataset_fingerprint"),
            "Alice",
            "Alpha",
            "PT-ALPHA",
        )

        # Now load Patient BETA via controller ingestion
        ctrl._ingest_dataset_payload([beta_raw], ["beta.json"], False, rec)
        self.assertNotIn("export_report_clinician_notes", st.session_state)
        self.assertNotIn("_clinician_notes_owner_id", st.session_state)

        # Also verify view-level owner-ID guard when session_state still holds
        # stale note from previous owner
        st.session_state["export_report_clinician_notes"] = "LEAKED ALPHA NOTE"
        st.session_state["_clinician_notes_owner_id"] = (
            "old_fp",
            "Alice",
            "Alpha",
            "PT-ALPHA",
        )
        captured_downloads = {}

        def _fake_download_button(label, data, **kwargs):
            captured_downloads[kwargs.get("key", label)] = (
                data() if callable(data) else data
            )

        with patch.object(
            st, "download_button", side_effect=_fake_download_button
        ):
            ctrl._view.display_bottom_export_report_section(
                model=ctrl._model,
                export_context={
                    "selected_data": ["BrainSense Streaming"],
                    "streaming": {},
                    "precomputed_plot_data": {},
                },
            )
        self.assertEqual(
            st.session_state.get("export_report_clinician_notes"), ""
        )
        dl_vals = list(captured_downloads.values())
        self.assertEqual(len(dl_vals), 2)
        snap_payload = json.loads(dl_vals[0].decode("utf-8"))
        self.assertEqual(
            snap_payload["_dbs_app_snapshot_meta"]["clinician_notes"], ""
        )
        html_str = dl_vals[1].decode("utf-8")
        self.assertNotIn("LEAKED ALPHA NOTE", html_str)

        # Verify loading a .dbs_session snapshot DOES preserve its own note
        snap_with_note = ClinicalReportExporter.build_snapshot_export_bytes(
            model=ctrl._model,
            export_context={"streaming": {}, "precomputed_plot_data": {}},
            clinician_notes="SAVED SNAPSHOT NOTE FOR BETA",
        )
        ctrl._ingest_dataset_payload(
            [snap_with_note], ["beta.dbs_session"], False, rec
        )
        self.assertEqual(
            st.session_state.get("export_report_clinician_notes"),
            "SAVED SNAPSHOT NOTE FOR BETA",
        )

    def test_fragment_rerun_updates_export_context_and_html_report(
        self,
    ) -> None:
        """Streaming fragment parameter edits sync to _export_context."""
        ctrl = DataController(DataModel(), DataView())
        raw = json.dumps(
            _make_patient_json(" Clara ", "Gamma", "PT-GAMMA")
        ).encode("utf-8")
        ctrl._ingest_dataset_payload(
            [raw], ["gamma.json"], False, FlightRecorder(st.session_state)
        )

        disp = "BrainSense Streaming"
        ctrl._export_context = {
            "streaming": {
                disp: {
                    "plot_data": [
                        {
                            "FirstPacketDateTime": "2025-02-10 09:05:00",
                            "Channel": "0-2 Left",
                            "SampleRateInHz": 250,
                        }
                    ],
                    "selected_additional_info": [
                        "Spectrogram",
                        "Scalogram",
                        "Beta Burst & FOOOF",
                        "2D PAC Comodulogram",
                        "Time-Resolved CFC",
                    ],
                    "cleaning_method": "Raw / Uncleaned",
                    "mcr_params": {"window_sec": 2.0},
                    "spectrogram_params": {
                        "nperseg": 64,
                        "noverlap": 32,
                        "window": "hann",
                        "freq_range": (1, 100),
                    },
                    "scalogram_params": {"freq_range": (4, 60), "n_freqs": 24},
                    "burst_params": {"percentile": 75},
                    "pac2d_params": {"method": "pac"},
                    "cfc_params": {"window_sec": 10.0},
                }
            },
            "precomputed_plot_data": {disp: {"spectrogram": []}},
        }

        updated_subpanel_state = {
            "active_mcr_params": {"window_sec": 4.0},
            "active_spectrogram_params": {
                "nperseg": 128,
                "noverlap": 96,
                "window": "blackmanharris",
                "colorscale": "Cividis",
                "freq_range": (2, 95),
            },
            "active_scalogram_params": {"freq_range": (6, 80), "n_freqs": 36},
            "active_burst_params": {
                "percentile": 80,
                "min_duration_ms": 120,
                "freq_band": (13, 30),
            },
            "active_pac2d_params": {
                "method": "ppc",
                "phase_range": (13, 30),
                "amp_range": (60, 120),
            },
            "active_cfc_params": {
                "method": "aac",
                "window_sec": 15.0,
                "step_sec": 2.5,
            },
        }
        updated_precomp = {
            "spectrogram": [{"Channel": "0-2 Left", "nperseg": 128}],
            "scalogram": [{"Channel": "0-2 Left", "n_freqs": 36}],
            "fooof_bursts": [{"Channel": "0-2 Left", "percentile": 80}],
            "pac_2d": [{"Channel": "0-2 Left", "method": "ppc"}],
            "cfc_1d": [{"Channel": "0-2 Left", "method": "aac"}],
        }

        ctrl._sync_streaming_fragment_export_state(
            disp, updated_subpanel_state, updated_precomp
        )

        exported_stream = ctrl._export_context["streaming"][disp]
        self.assertEqual(exported_stream["spectrogram_params"]["nperseg"], 128)
        self.assertEqual(
            exported_stream["spectrogram_params"]["window"], "blackmanharris"
        )
        self.assertEqual(exported_stream["scalogram_params"]["n_freqs"], 36)
        self.assertEqual(exported_stream["burst_params"]["percentile"], 80)
        self.assertEqual(exported_stream["pac2d_params"]["method"], "ppc")
        self.assertEqual(exported_stream["cfc_params"]["window_sec"], 15.0)
        self.assertEqual(exported_stream["mcr_params"]["window_sec"], 4.0)
        self.assertEqual(
            ctrl._export_context["precomputed_plot_data"][disp]["spectrogram"][
                0
            ]["nperseg"],
            128,
        )

        # Verify HTML report & badges render updated nperseg=128 & Cividis
        badges = ClinicalReportExporter.build_section_readonly_config_badges(
            disp, ctrl._export_context
        )
        badge_txt = " ".join(f"{k}={val}" for k, val in badges)
        self.assertIn("128", badge_txt)
        self.assertIn("Cividis", badge_txt)

        fig = go.Figure(go.Scatter(x=[0, 1], y=[1.0, 2.0], name="0-2 Left"))
        html_bytes = ClinicalReportExporter.generate_readonly_html_report(
            patient_info=ctrl._model.patient_info,
            dev_info=ctrl._model.dev_info,
            akku_info=ctrl._model.akku_info,
            lead_config_info=ctrl._model.lead_config_info,
            captured_figures=[
                {
                    "section": disp,
                    "title": "Time-Frequency Spectrogram",
                    "subsection": "",
                    "fig": fig,
                }
            ],
            export_context=ctrl._export_context,
            model=ctrl._model,
        )
        html_doc = html_bytes.decode("utf-8")
        self.assertIn("128", html_doc)
        self.assertIn("Cividis", html_doc)

    def test_aggrid_selection_persists_across_en_de_zh_en(self) -> None:
        """aggrid_selection preserves checked rows across locale switches."""
        view = DataView()
        df = pd.DataFrame(
            {
                "FirstPacketDateTime": [
                    "2025-02-10 09:05:00",
                    "2025-02-10 09:15:00",
                ],
                "Channel": ["0-2 Left", "0-2 Right"],
                "Duration": ["20s", "20s"],
            }
        )
        key = "BrainSenseTimeDomain"

        # 1. Initial EN selection: user selects row 0
        set_ui_lang("en")
        with patch("view.AgGrid") as mock_ag:
            mock_ag.return_value = {
                "selected_rows": [
                    {
                        "FirstPacketDateTime": "2025-02-10 09:05:00",
                        "Channel": "0-2 Left",
                        "Duration": "20s",
                    }
                ]
            }
            sel_en = view.aggrid_selection(df, key=key)
        self.assertEqual(sel_en["Channel"].tolist(), ["0-2 Left"])

        # 2. Switch EN -> DE: newly mounted DE grid returns empty selected_rows
        #    on initial unposted render
        set_ui_lang("de")
        with patch("view.AgGrid") as mock_ag:
            mock_ag.return_value = {"selected_rows": None}
            sel_de = view.aggrid_selection(df, key=key)
        self.assertEqual(sel_de["Channel"].tolist(), ["0-2 Left"])

        # 3. Switch DE -> ZH: even if remounted component posts empty list on
        #    first sync cycle while _aggrid_sync_just_applied_ is True, keep [0]
        set_ui_lang("zh")

        class _PostedGridResp(dict):
            grid_response = {"nodes": []}

        posted_empty = _PostedGridResp(selected_rows=[])
        with patch("view.AgGrid") as mock_ag:
            mock_ag.return_value = posted_empty
            sel_zh = view.aggrid_selection(df, key=key)
        self.assertEqual(sel_zh["Channel"].tolist(), ["0-2 Left"])

        # 4. Switch ZH -> EN: still retains [0]
        set_ui_lang("en")
        with patch("view.AgGrid") as mock_ag:
            mock_ag.return_value = {"selected_rows": []}
            sel_back_en = view.aggrid_selection(df, key=key)
        self.assertEqual(sel_back_en["Channel"].tolist(), ["0-2 Left"])

        # 5. First postback in EN consumes _aggrid_sync_just_applied_;
        #    second postback with empty selection represents manual user uncheck
        with patch("view.AgGrid") as mock_ag:
            mock_ag.return_value = posted_empty
            sel_first_post = view.aggrid_selection(df, key=key)
            sel_cleared = view.aggrid_selection(df, key=key)
        self.assertEqual(sel_first_post["Channel"].tolist(), ["0-2 Left"])
        self.assertTrue(sel_cleared.empty)


class TestMainHotReloadAndErrorBoundary(unittest.TestCase):
    """Deep coverage for main.py hot-reload and top-level error boundary."""

    def setUp(self) -> None:
        st.session_state.clear()

    def tearDown(self) -> None:
        st.session_state.clear()

    def test_is_in_memory_module_stale_all_ast_branches(self) -> None:
        """Cover missing file, missing defs/imports/assigns, version mismatch."""
        dummy_mod = types.ModuleType("dummy_test_mod")
        self.assertTrue(
            app_main._is_in_memory_module_stale(
                dummy_mod, "/nonexistent/path/mod.py"
            )
        )

        with tempfile.NamedTemporaryFile(
            "w", suffix=".py", delete=False, encoding="utf-8"
        ) as tf:
            tf.write(
                "from math import sqrt as sq\n"
                "CONST_VAL = 42\n"
                "FOOOF_ANALYZER_API_VERSION = 7\n"
                "def my_func():\n"
                "    return sq(CONST_VAL)\n"
            )
            tmp_path = tf.name

        try:
            # Missing import alias 'sq'
            m1 = types.ModuleType("m1")
            self.assertTrue(app_main._is_in_memory_module_stale(m1, tmp_path))

            # Has 'sq', missing 'CONST_VAL'
            m2 = types.ModuleType("m2")
            m2.sq = lambda x: x
            self.assertTrue(app_main._is_in_memory_module_stale(m2, tmp_path))

            # Has 'sq' & 'CONST_VAL', missing 'my_func'
            m3 = types.ModuleType("m3")
            m3.sq = lambda x: x
            m3.CONST_VAL = 42
            m3.FOOOF_ANALYZER_API_VERSION = 7
            self.assertTrue(app_main._is_in_memory_module_stale(m3, tmp_path))

            # Version mismatch on FOOOF_ANALYZER_API_VERSION
            m4 = types.ModuleType("m4")
            m4.sq = lambda x: x
            m4.CONST_VAL = 42
            m4.my_func = lambda: 1
            m4.FOOOF_ANALYZER_API_VERSION = 6
            self.assertTrue(app_main._is_in_memory_module_stale(m4, tmp_path))

            # Exact match -> not stale (False)
            m4.FOOOF_ANALYZER_API_VERSION = 7
            self.assertFalse(app_main._is_in_memory_module_stale(m4, tmp_path))
        finally:
            os.unlink(tmp_path)

    def test_sync_hot_reload_modules_and_main_error_boundary(self) -> None:
        """Cover sync_hot_reload_modules branches and main() error boundary."""
        saved_mtime_map = copy.deepcopy(
            sys.__dict__.get("_commonsense_mtime_map")
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            mod_a_path = os.path.join(tmpdir, "_test_hr_mod_a.py")
            mod_b_path = os.path.join(tmpdir, "_test_hr_mod_b.py")
            with open(mod_a_path, "w", encoding="utf-8") as fh:
                fh.write("VAL_A = 1\n")
            with open(mod_b_path, "w", encoding="utf-8") as fh:
                fh.write("VAL_B = 2\n")

            sys.path.insert(0, tmpdir)
            ghost_key = app_main._GHOST_LEGACY_MODULES[0]
            ghost = types.ModuleType(ghost_key)
            sys.modules[ghost_key] = ghost
            fake_missing = types.ModuleType("_test_hr_missing")
            fake_missing.__file__ = os.path.join(tmpdir, "does_not_exist.py")
            sys.modules["_test_hr_missing"] = fake_missing
            try:
                import importlib

                mod_a = importlib.import_module("_test_hr_mod_a")
                mod_b = types.ModuleType("_test_hr_mod_b")
                mod_b.__file__ = mod_b_path
                mod_b.__spec__ = None
                sys.modules["_test_hr_mod_b"] = mod_b

                if hasattr(sys, "_commonsense_mtime_map"):
                    delattr(sys, "_commonsense_mtime_map")

                with patch.object(
                    app_main,
                    "_HOT_RELOAD_DAG",
                    (
                        "_test_hr_unloaded",
                        "_test_hr_missing",
                        "_test_hr_mod_a",
                        "_test_hr_mod_b",
                    ),
                ):
                    app_main.sync_hot_reload_modules()
                    self.assertNotIn(ghost_key, sys.modules)
                    self.assertNotIn("_test_hr_missing", sys.modules)
                    self.assertIsNot(sys.modules["_test_hr_mod_b"], mod_b)
                    self.assertEqual(mod_a.VAL_A, 1)

                    sys._commonsense_mtime_map["_test_hr_mod_a"] = -1
                    app_main.sync_hot_reload_modules()
                    self.assertGreater(
                        sys._commonsense_mtime_map["_test_hr_mod_a"], 0
                    )
            finally:
                if tmpdir in sys.path:
                    sys.path.remove(tmpdir)
                sys.modules.pop(ghost_key, None)
                sys.modules.pop("_test_hr_missing", None)
                sys.modules.pop("_test_hr_mod_a", None)
                sys.modules.pop("_test_hr_mod_b", None)
                if saved_mtime_map is not None:
                    sys.__dict__["_commonsense_mtime_map"] = saved_mtime_map
                else:
                    sys.__dict__.pop("_commonsense_mtime_map", None)

        # Normal main() execution
        with patch.object(DataController, "run") as mock_run:
            app_main.main()
            mock_run.assert_called_once()

        # Unhandled exception with no ScriptRunContext -> re-raises
        with (
            patch.object(
                DataController, "run", side_effect=RuntimeError("boom_bare")
            ),
            patch("streamlit.runtime.scriptrunner.get_script_run_ctx") as m_ctx,
        ):
            m_ctx.return_value = None
            with self.assertRaises(RuntimeError):
                app_main.main()

        # Unhandled exception WITH active ScriptRunContext -> renders boundary
        with (
            patch.object(
                DataController, "run", side_effect=ValueError("boom_ui")
            ),
            patch("streamlit.runtime.scriptrunner.get_script_run_ctx") as m_ctx,
            patch.object(
                DataView, "display_clinical_error_boundary_card"
            ) as mock_card,
        ):
            m_ctx.return_value = object()
            app_main.main()
            mock_card.assert_called_once()


class TestTimeFrequencyAndPacCfcViewsCoverage(unittest.TestCase):
    """Deep coverage for views/time_frequency_view.py and views/pac_cfc_view.py."""

    def setUp(self) -> None:
        st.session_state.clear()
        self.view = DataView()

    def tearDown(self) -> None:
        st.session_state.clear()

    def test_time_frequency_view_all_overlays_gaps_and_helpers(self) -> None:
        """Cover band prefixes, peak tracker, FOOOF overlay, gaps, and seams."""
        v = self.view
        self.assertIn(
            "Theta", v._format_empirical_band_peak_prefix((4.0, 8.0), 6.0)[0]
        )
        self.assertIn(
            "Theta–Alpha",
            v._format_empirical_band_peak_prefix((4.0, 12.0), 8.0)[0],
        )
        self.assertIn(
            "8–35",
            v._format_empirical_band_peak_prefix((8.0, 35.0), 20.0)[0],
        )
        self.assertIn(
            "Gamma",
            v._format_empirical_band_peak_prefix((60.0, 90.0), 75.0)[0],
        )
        self.assertIn(
            "Band", v._format_empirical_band_peak_prefix((15.0, 25.0), 19.0)[0]
        )
        self.assertTrue(
            v._format_empirical_band_peak_prefix((13.0, 30.0), 16.0)[1]
        )
        self.assertTrue(
            v._format_empirical_band_peak_prefix((13.0, 30.0), 25.0)[1]
        )

        # Edge cases on _compute_tf_beta_peak_track (returns 3-tuple)
        r1 = v._compute_tf_beta_peak_track(
            np.arange(5), np.arange(5), np.ones(5)
        )
        self.assertEqual(len(r1[0]), 0)
        r2 = v._compute_tf_beta_peak_track(
            np.array([1.0, 2.0]),
            np.arange(4),
            np.ones((2, 4)),
            band=(13.0, 30.0),
        )
        self.assertEqual(len(r2[0]), 0)
        r3 = v._compute_tf_beta_peak_track(
            np.linspace(13.0, 30.0, 10),
            np.arange(5),
            np.zeros((10, 5)),
            band=(13.0, 30.0),
        )
        self.assertEqual(len(r3[0]), 0)

        # Empty & stub calls
        with patch.object(st, "info"):
            v.display_brainsense_time_frequency_map([], title_str="Spectrogram")
            v.display_brainsense_time_frequency_map(
                [{"_empty_active": True}], title_str="Wavelet Scalogram"
            )

        freqs = np.linspace(2.0, 90.0, 45)
        times = np.linspace(0.0, 20.0, 40)
        power_lin = np.ones((45, 40), dtype=float) * 0.5
        beta_idx = int(np.argmin(np.abs(freqs - 20.0)))
        power_lin[beta_idx, :] = 25.0

        rec_spec = {
            "key": "2025-02-10 09:05:00",
            "channel": "0-2 Left",
            "rec_label": "Visit 1",
            "f": freqs,
            "t": times,
            "Sxx": power_lin,
            "SampleRateInHz": 250,
            "gap_windows": [
                {
                    "wall_start_s": 4.0,
                    "wall_end_s": 6.0,
                    "missing_s": 2.0,
                    "kind": "recording_stitch",
                    "rec_label": "Rec 2",
                    "short_time": "09:10:00",
                },
                {
                    "wall_start_s": 9.0,
                    "wall_end_s": 10.5,
                    "missing_s": 1.5,
                    "kind": "stim_switch",
                },
                {
                    "wall_start_s": 14.0,
                    "wall_end_s": 15.0,
                    "missing_s": 1.0,
                    "kind": "packet_drop",
                },
            ],
            "concatenated_seams_sec": [6.0, 12.0],
            "stitched_recording_starts": [
                "09:05:00",
                "09:10:00",
                "09:15:00",
            ],
        }
        fooof_all_peaks = [
            {
                "key": "2025-02-10 09:05:00",
                "channel": "0-2 Left",
                "beta_peak": {"cf": 20.0, "subband": "Low Beta"},
                "trend_t": [2.0, 4.05, 8.0, 16.0],
                "trend_cf": [19.5, 20.0, 21.0, 20.2],
                "trend_pw": [0.8, 0.9, 1.1, 0.9],
                "trend_all_t": [2.0, 8.0, 16.0],
                "trend_all_cf": [19.5, 21.0, 20.2],
            }
        ]

        with patch.object(v, "_render_and_capture_plotly"):
            v.display_brainsense_time_frequency_map(
                [rec_spec],
                title_str="Time-Frequency Spectrogram",
                bandpass_params={"low_freq": 36.0, "high_freq": 80.0},
                fooof_data=fooof_all_peaks,
                target_band=(13.0, 30.0),
            )
            # Cover scalogram + empirical ridge + >720 block downsampling
            times_dense = np.linspace(0.0, 40.0, 800)
            power_dense = np.ones((45, 800), dtype=float) * 0.5
            power_dense[beta_idx, :] = 30.0
            rec_scalo = dict(rec_spec)
            rec_scalo["t"] = times_dense
            rec_scalo["Sxx"] = power_dense
            rec_scalo["wavelet"] = "cmor1.5-1.0"
            rec_scalo["stitched_recording_starts"] = []
            v.display_brainsense_time_frequency_map(
                [rec_scalo],
                title_str="Continuous Wavelet Scalogram",
                fooof_data=None,
                target_band=(8.0, 35.0),
            )

    def test_pac_comodulogram_aac_ppc_multi_session_and_cfc_heatmap(
        self,
    ) -> None:
        """Cover PAC/AAC/PPC comodulograms, multi-session average, 1D/2D CFC."""
        v = self.view
        for pal in ("Viridis", "Plasma", "Turbo", "YlGnBu", "Clinical"):
            st.session_state["clinical_colorblind_safe_mode"] = False
            self.assertTrue(v._resolve_cfc_sequential_cmap(pal))
            self.assertTrue(v._resolve_cfc_bar_cmap(pal))
        st.session_state["clinical_colorblind_safe_mode"] = True
        self.assertTrue(v._resolve_cfc_sequential_cmap("Turbo"))
        self.assertTrue(v._resolve_cfc_bar_cmap("Turbo"))

        with patch.object(st, "info"), patch.object(st, "warning"):
            v.display_2d_pac_comodulogram({})
            v.display_2d_pac_comodulogram(
                {"individual": [{"_lazy_stub": True}]}
            )
            v.display_cfc_heatmap([])
            v.display_cfc_heatmap([{"cfc": None}])
            v.display_cfc_heatmap([{"_empty_active": True}])

        p_freqs = np.array([8.0, 14.0, 20.0, 26.0])
        a_freqs = np.array([60.0, 90.0, 130.0, 160.0])
        mi_mat = np.array(
            [
                [0.001, 0.003, 0.002, 0.001],
                [0.002, 0.015, 0.008, 0.003],
                [0.003, 0.025, 0.012, 0.004],
                [0.001, 0.004, 0.002, 0.001],
            ]
        )
        phase_centers = np.linspace(-180.0, 180.0, 18, endpoint=False)
        amp_hist = 1.0 + 0.35 * np.cos(np.deg2rad(phase_centers))

        rec_pac_1 = {
            "key": "2025-02-10 09:05:00",
            "channel": "Session 1 - 0-2 Left",
            "rec_label": "Session 1",
            "method": "pac",
            "phase_grid": p_freqs,
            "amp_grid": a_freqs,
            "pac_matrix": mi_mat,
            "z_score_norm": True,
            "max_pac_val": 4.2,
            "raw_max_mi": 0.025,
            "max_phase_freq": 20.0,
            "max_amp_freq": 90.0,
            "preferred_phase_deg": 15.0,
            "phase_bin_centers": phase_centers,
            "mean_amp_per_bin": amp_hist,
            "clean_duration_s": 30.0,
            "n_segments_used": 2,
            "stim_hz": 130.0,
            "stim_ma": 2.4,
            "stim_alias_warnings": [
                {"label": "120 Hz harmonic alias", "freq": 120.0},
                "Subharmonic proximity",
            ],
        }
        rec_pac_2 = copy.deepcopy(rec_pac_1)
        rec_pac_2["key"] = "2025-02-10 09:25:00"
        rec_pac_2["channel"] = "Session 2 - 0-2 Left"
        rec_pac_2["pac_matrix"] = mi_mat * 1.2

        rec_single_other = copy.deepcopy(rec_pac_1)
        rec_single_other["channel"] = "Session 1 - 1-3 Right"

        def _select_all_rows(df_in, **kwargs):
            out = df_in.copy()
            out["Include in Average?"] = True
            return out

        with (
            patch.object(v, "_render_and_capture_plotly"),
            patch.object(st, "data_editor", side_effect=_select_all_rows),
        ):
            # Multi-session PAC with 2 matching contact sessions + 1 single
            v.display_2d_pac_comodulogram(
                {"individual": [rec_pac_1, rec_pac_2, rec_single_other]}
            )

            # AAC method with positive r and amp_pct_centers linear trend
            rec_aac = copy.deepcopy(rec_pac_1)
            rec_aac["method"] = "aac"
            rec_aac["z_score_norm"] = False
            rec_aac["pac_matrix"] = np.linspace(-0.2, 0.4, 16).reshape(4, 4)
            rec_aac["max_pac_val"] = 0.40
            rec_aac["amp_pct_centers"] = np.linspace(5.0, 95.0, 10)
            rec_aac["mean_amp_per_bin"] = np.linspace(0.8, 1.4, 10)
            v.display_2d_pac_comodulogram({"individual": [rec_aac]})

            # PPC method with peak_nm_ratio
            rec_ppc = copy.deepcopy(rec_pac_1)
            rec_ppc["method"] = "ppc"
            rec_ppc["z_score_norm"] = False
            rec_ppc["peak_nm_ratio"] = 4
            v.display_2d_pac_comodulogram({"individual": [rec_ppc]})

        # Cover display_cfc_heatmap for 2D (pac) AND 1D (aac) AND all-NaN
        times_cfc = np.linspace(5.0, 35.0, 15)
        cfc_2d = np.abs(np.sin(np.outer(times_cfc, np.linspace(0.2, 1.2, 18))))
        cfc_rec_2d = {
            "key": "2025-02-10 09:05:00",
            "channel": "0-2 Left",
            "method": "pac",
            "cfc": cfc_2d,
            "t": times_cfc,
            "low_freq": (13.0, 30.0),
            "high_freq": (60.0, 140.0),
            "stim_hz": 130.0,
            "stim_ma": 2.1,
            "preferred_phase_deg": np.linspace(-90.0, 90.0, 15),
            "phase_centers_deg": np.linspace(-180.0, 180.0, 18, endpoint=False),
            "gap_windows": [
                {
                    "wall_start_s": 12.0,
                    "wall_end_s": 15.0,
                    "missing_s": 3.0,
                    "kind": "stim_switch",
                },
                (20.0, 22.0),
                {"wall_start_s": 25.0, "wall_end_s": 25.0, "kind": "seam"},
            ],
            "concatenated_seams_sec": [18.0],
        }
        cfc_rec_1d_aac = {
            "key": "2025-02-10 09:15:00",
            "channel": "1-3 Right",
            "method": "aac",
            "cfc": np.linspace(-0.25, 0.35, 15),
            "t": times_cfc,
            "low_freq": (13.0, 30.0),
            "high_freq": (60.0, 140.0),
            "preferred_phase_deg": np.full(15, np.nan),
            "gap_windows": [(10.0, 12.0)],
            "concatenated_seams_sec": [22.0],
        }
        cfc_rec_nan = dict(cfc_rec_1d_aac, cfc=np.full(15, np.nan))
        with patch.object(v, "_render_and_capture_plotly"):
            v.display_cfc_heatmap([cfc_rec_2d])
            v.display_cfc_heatmap([cfc_rec_1d_aac])
            v.display_cfc_heatmap([cfc_rec_nan])


class TestDeviceLeadStreamingAndTimelineViewsCoverage(unittest.TestCase):
    """Deep coverage for device_lead_view.py, streaming_view.py, timeline_view.py."""

    def setUp(self) -> None:
        st.session_state.clear()
        self.view = DataView()

    def tearDown(self) -> None:
        st.session_state.clear()

    def test_device_lead_view_sidebar_fallback_multi_ipg_and_impedance(
        self,
    ) -> None:
        """Cover fallback sidebar summary, stack/quick-switchers, impedance."""
        v = self.view
        patient_info = {
            "First Name": "Max",
            "Last Name": "Mustermann",
            "Patient ID": "P-900",
            "Gender": "GenderDef.Male",
            "Diagnosis": "DiagnosisDef.ParkinsonsDisease",
        }
        dev_info = {
            "Neurostimulator": "Percept RC",
            "Neurostimulator Model": "B35300R",
            "Serial Number": "SN-RC-1",
            "Location": "Right Chest",
            "Implant Date": "2024-01-10T00:00:00Z",
            "Session Date": "2025-02-10T10:00:00Z",
            "Device DateTime": "2025-02-10T10:01:00Z",
            "Overdischarge Count": "0",
            "Programmer Version": "4.0.1",
            "Programmer Timezone": "Europe/Berlin",
            "Programmer UTC Offset": "+01:00",
        }
        akku_info = {
            "Battery Percentage": 88,
            "Battery Status": "OK",
            "Estimated Battery Life (months)": 120,
        }
        lead_cfg = {
            "Hemisphere": ["Left", "Right"],
            "Lead Location": ["STN", "GPi"],
            "Electrode Number": ["0-3", "8-11"],
            "Lead Model": ["LeadModelDef.LEAD_B33005", "CustomLead-XYZ"],
        }

        # 1. Fallback summary + single-modality sidebar quick-switcher
        avail = ["BrainSense Streaming", "LFP Timeline", "Electrode Impedance"]
        st.session_state["data_summary"] = ["BrainSense Streaming"]
        st.session_state["_sidebar_active_modality_nav"] = "LFP Timeline"
        st.session_state["_sidebar_active_modality_prev"] = (
            "BrainSense Streaming"
        )
        v.display_info_sidebar(
            patient_info,
            dev_info,
            akku_info,
            lead_cfg,
            clinical_summary=None,
            available_modalities=avail,
        )
        self.assertEqual(st.session_state["data_summary"], ["LFP Timeline"])

        # 2. Multi-IPG clinical summary + Stack mode + selectbox fallback
        multi_ipg_summary = v._build_fallback_sidebar_summary(
            patient_info, dev_info, akku_info, lead_cfg
        )
        multi_ipg_summary["hardware"]["has_multi_ipg"] = True
        multi_ipg_summary["hardware"]["previous_devices"] = [
            {
                "ipg_name": "Percept PC",
                "ipg_model": "B35200",
                "serial_number": "SN-OLD-1",
                "implant_date": "2020-03-01",
                "first_date": "2021-01-01",
                "last_date": "2023-12-01",
                "n_files": 3,
                "battery_pct": 12,
                "battery_months": 2,
            },
            {
                "ipg_name": "Activa PC",
                "ipg_model": "37601",
                "serial_number": "SN-OLD-0",
                "first_date": "2019-06-01",
                "last_date": "2019-06-01",
                "n_files": 1,
                "battery_voltage": 2.65,
            },
        ]
        st.session_state["workspace_multi_stack_mode"] = True
        st.session_state["data_summary"] = [
            "BrainSense Streaming",
            "LFP Timeline",
        ]
        st.session_state["_sidebar_stacked_modalities_nav"] = [
            "BrainSense Streaming",
            "Electrode Impedance",
        ]
        st.session_state["_sidebar_stacked_modalities_prev"] = [
            "BrainSense Streaming",
            "LFP Timeline",
        ]
        v.display_info_sidebar(
            patient_info,
            dev_info,
            akku_info,
            lead_cfg,
            clinical_summary=multi_ipg_summary,
            available_modalities=avail,
        )

        # 3. ws_turned_off collapse branch
        st.session_state["workspace_multi_stack_mode"] = False
        st.session_state["_workspace_multi_stack_prev"] = True
        v.display_info_sidebar(
            patient_info,
            dev_info,
            akku_info,
            lead_cfg,
            clinical_summary=multi_ipg_summary,
            available_modalities=avail,
        )
        self.assertEqual(st.session_state["data_summary"], [])

        # 4. Impedance helpers & legacy matrix-only display
        self.assertEqual(v._fmt_ohm_compact(None), "—")
        self.assertEqual(v._fmt_ohm_compact(850), "850Ω")
        self.assertEqual(v._fmt_ohm_compact(12500), ">10k")
        self.assertEqual(v._canonical_contact_level_label("8A"), "0A")
        self.assertEqual(v._canonical_contact_level_label("Case"), "Case")

        legacy_mat = pd.DataFrame(
            [[150.0], [14500.0]],
            index=["0", "1A"],
            columns=["Case"],
        )
        triage = v._fallback_triage_from_matrices(
            {"Left_Monopolar": legacy_mat}, "Abnormal"
        )
        self.assertGreaterEqual(triage["hemispheres"]["Left"]["n_critical"], 1)

        with patch.object(v, "_render_and_capture_plotly"):
            v.display_impedance_matrix_heatmaps({"Left_Monopolar": legacy_mat})
            v.display_impedance_matrix_heatmaps({})

    def test_streaming_view_brainsense_lfp_legacy_vmd_and_banners(self) -> None:
        """Cover display_brainsense_lfp (subplots True/False), VMD legacy, banners."""
        v = self.view
        fmt_vrect = streaming_view_mod._format_target_band_vrect_label
        self.assertIn("8–35", fmt_vrect((8.0, 35.0)))
        self.assertIn("4–12", fmt_vrect((4.0, 12.0)))
        self.assertIn("Theta", fmt_vrect((4.0, 8.0)))
        self.assertIn("Gamma", fmt_vrect((60.0, 90.0)))
        self.assertIn("15", fmt_vrect((15.0, 25.0)))

        # Session integrity banner with critical + warning + ecg_pocket
        v.display_session_integrity_banner({})
        v.display_session_integrity_banner(
            {
                "n_files": 2,
                "date_span": "2025-01-01 → 2025-02-01",
                "n_streaming": 4,
                "triage_report": {
                    "ecg_pocket": {
                        "location": "Left Chest",
                        "risk_level": "Elevated",
                        "clinical_note": "Check cardiac R-wave contamination.",
                    },
                    "alerts": [
                        {
                            "severity": "critical",
                            "category": "Impedance",
                            "title": "Open Circuit (>10 kΩ)",
                            "detail": "Contact 1A Left >10,000 Ω",
                        },
                        {
                            "severity": "warning",
                            "category": "Battery",
                            "title": "Low Battery Margin",
                            "detail": "18% remaining",
                        },
                    ],
                },
            },
            include_critical_triage=True,
        )

        # display_brainsense_lfp with both use_subplots=True and False + titration
        lfp_records = [
            {
                "key": "2025-02-10 09:05:00 | 0-2 Left / 0-2 Right",
                "SampleRateInHz": 2.0,
                "TicksInSec": [float(i) * 0.5 for i in range(24)],
                "Left_LFP": [900.0 - 15.0 * i for i in range(24)],
                "Right_LFP": [750.0 - 10.0 * i for i in range(24)],
                "Left_mA": [0.5 + 0.1 * i for i in range(24)],
                "Right_mA": [1.0 + 0.08 * i for i in range(24)],
            }
        ]
        with patch.object(v, "_render_and_capture_plotly"):
            fig_sub = v.display_brainsense_lfp(lfp_records, use_subplots=True)
            fig_shared = v.display_brainsense_lfp(
                lfp_records, use_subplots=False
            )
        self.assertEqual(len(fig_sub.data), 4)
        self.assertEqual(len(fig_shared.data), 4)

        # display_brainsense_streaming with legacy VMD Mode-1 keys & ECG/PARRM badges
        fs = 250
        raw_sig = np.sin(2 * np.pi * 20.0 * (np.arange(500) / fs)) * 15.0
        clean_sig = raw_sig * 0.85
        stream_rec = {
            "FirstPacketDateTime": "2025-02-10 09:05:00",
            "Channel": "0-2 Left",
            "SampleRateInHz": fs,
            "TimeDomainData": clean_sig,
            "RawTimeDomainData": raw_sig,
            "CleaningApplied": True,
            "EcgStatus": "Cleaned (R=0.82)",
            "ParrmStatus": "Cleaned (130.0 Hz)",
            "Mode-1": raw_sig * 0.2,
            "Mode-2": raw_sig * 0.5,
            "Mode-1_freq": 2.1,
            "Mode-2_freq": 20.0,
        }
        stream_rec_retained = {
            "FirstPacketDateTime": "2025-02-10 09:15:00",
            "Channel": "0-2 Right",
            "SampleRateInHz": fs,
            "TimeDomainData": raw_sig,
            "RawTimeDomainData": raw_sig,
            "CleaningApplied": False,
            "EcgStatus": "Retained (No R-wave)",
            "ParrmStatus": "Skipped (0 mA)",
        }
        with patch.object(v, "_render_and_capture_plotly"):
            v.display_brainsense_streaming([])
            v.display_brainsense_streaming([{"Channel": "0-2 Left"}])
            # Legacy VMD Mode-* nested dict structure
            v.display_brainsense_streaming(
                [
                    {
                        "key": "2025-02-10 09:05:00",
                        "0-2 Left": {
                            "SampleRateInHz": fs,
                            "Mode-1": raw_sig.tolist(),
                            "Mode-2": (raw_sig * 0.5).tolist(),
                        },
                    }
                ]
            )
            v.display_brainsense_streaming(
                [stream_rec, stream_rec_retained],
                ecg_diagnostics={"0": {"applied": True}},
                stim_diagnostics={"0": {"applied": True}},
            )

    def test_timeline_view_tz_helpers_date_filter_circadian_and_quick_zoom(
        self,
    ) -> None:
        """Cover _normalize_timeline_dt, date filter, circadian, quick zoom."""
        v = self.view
        ref_naive = datetime(2025, 2, 10, 12, 0, 0)
        ref_aware = datetime(2025, 2, 10, 12, 0, 0, tzinfo=timezone.utc)

        self.assertIsNone(v._normalize_timeline_dt(None))
        self.assertIsNone(v._normalize_timeline_dt("not-a-date"))
        dt_n = v._normalize_timeline_dt(
            "2025-02-10T10:00:00Z", ref_dt=ref_naive
        )
        self.assertIsNone(dt_n.tzinfo)
        dt_a = v._normalize_timeline_dt(
            pd.Timestamp("2025-02-10 10:00:00"), ref_dt=ref_aware
        )
        self.assertIsNotNone(dt_a.tzinfo)

        # _add_segmented_toself_band edge cases & subplot vs non-subplot
        fig = go.Figure()
        v._add_segmented_toself_band(
            fig, [ref_naive], [1.0], [2.0], fillcolor="rgba(0,0,0,0.1)"
        )
        v._add_segmented_toself_band(
            fig,
            [ref_naive, ref_naive + timedelta(minutes=10), None],
            [1.0, 1.5, np.nan],
            [2.0, 2.5, np.nan],
            fillcolor="rgba(0,0,0,0.1)",
            name="Band",
            showlegend=True,
        )
        self.assertEqual(len(fig.data), 1)

        # display_date_filter empty & non-inline expander mode
        self.assertEqual(v.display_date_filter([], key="empty_df"), [])
        sel_dates = v.display_date_filter(
            ["2025-02-01", "2025-02-02"], key="exp_df", inline=False
        )
        self.assertEqual(len(sel_dates), 2)

        # display_circadian_actigraphy_heatmap empty & valid with x_range
        self.assertIsNone(v.display_circadian_actigraphy_heatmap([]))
        self.assertIsNone(
            v.display_circadian_actigraphy_heatmap(
                [{"Hemisphere": "Left", "DateTime": [], "LFP": []}]
            )
        )
        base_dt = datetime(2025, 2, 1, 0, 0, 0)
        dts_ep1 = [base_dt + timedelta(hours=2 * i) for i in range(40)]
        dts_ep2 = [
            base_dt + timedelta(days=10) + timedelta(hours=2 * i)
            for i in range(25)
        ]
        dts = dts_ep1 + dts_ep2
        n_pts = len(dts)
        lfps = [650.0 + 120.0 * np.sin(i / 4.0) for i in range(n_pts)]
        amps = [1.8 + 0.2 * np.cos(i / 6.0) for i in range(n_pts)]
        stds = [25.0] * n_pts
        adbs_stamps = [
            {
                "adaptive": "RUNNING",
                "start": dts[2].isoformat() + "Z",
                "end": dts[6].isoformat() + "Z",
            },
            {
                "adaptive": True,
                "start": dts[6].isoformat() + "Z",
                "end": dts[6].isoformat() + "Z",
            },
        ]
        tl_data = [
            {
                "Hemisphere": "Left",
                "DateTime": dts,
                "LFP": lfps,
                "LFP_STD": stds,
                "Amplitude": amps,
                "UpperLfpThreshold": [780.0] * n_pts,
                "LowerLfpThreshold": [520.0] * n_pts,
                "UpperLfpThresholdX": [dts[0], dts[-1]],
                "UpperLfpThresholdY": [780.0, 780.0],
                "LowerLfpThresholdX": [dts[0], dts[-1]],
                "LowerLfpThresholdY": [520.0, 520.0],
                "adaptive_stamp": adbs_stamps,
            },
            {
                "Hemisphere": "Right",
                "DateTime": dts,
                "LFP": lfps,
                "LFP_STD": stds,
                "Amplitude": amps,
                "UpperLfpThreshold": [790.0] * n_pts,
                "LowerLfpThreshold": [510.0] * n_pts,
                "UpperLfpThresholdX": [dts[0], dts[-1]],
                "UpperLfpThresholdY": [790.0, 790.0],
                "LowerLfpThresholdX": [dts[0], dts[-1]],
                "LowerLfpThresholdY": [510.0, 510.0],
                "adaptive_stamp": adbs_stamps,
            },
        ]
        with patch.object(v, "_render_and_capture_plotly"):
            v.display_circadian_actigraphy_heatmap(
                tl_data,
                x_range=(dts[5], dts[45]),
            )
            # Trigger Quick Zoom ("1 Day") in display_timeline_navigation_controls
            orig_sb = st.selectbox

            def _zoom_sb(label, options, index=0, **kwargs):
                opts = list(options)
                if "1 Day" in opts:
                    return "1 Day"
                return orig_sb(label, opts, index=index, **kwargs)

            with patch.object(st, "selectbox", side_effect=_zoom_sb):
                nav_qz = v.display_timeline_navigation_controls(
                    tl_data, key="tl_qz"
                )
                self.assertEqual(nav_qz["mode"], "single")
                self.assertIsNotNone(nav_qz["x_range"])

            # Trigger Episode Comparison mode in display_timeline_navigation_controls
            def _comp_sb(label, options, index=0, **kwargs):
                opts = list(options)
                for o in opts:
                    if "Compare" in str(o):
                        return o
                return opts[min(index, len(opts) - 1)]

            with patch.object(st, "selectbox", side_effect=_comp_sb):
                nav_cmp = v.display_timeline_navigation_controls(
                    tl_data, key="tl_cmp"
                )
                self.assertEqual(nav_cmp["mode"], "compare")
                v.display_side_by_side_episodes(
                    tl_data,
                    nav_cmp["session_a"],
                    nav_cmp["session_b"],
                    sync_y=True,
                    key="tl_cmp",
                )

            # Merged (use_subplots=False) + Subplots (use_subplots=True) with thresholds/STD/aDBS
            ev_df = pd.DataFrame(
                [
                    {
                        "Date Time": "2025-02-02T08:00:00Z",
                        "Event Name": "Medication",
                        "Event ID": 1,
                        "SessionDate": "2025-02-05T10:00:00Z",
                    }
                ]
            )
            v.display_lfp_trend_logs(
                tl_data,
                events=ev_df,
                use_subplots=False,
                show_thresholds=True,
                chart_key="tl_merged",
            )
            v.display_lfp_trend_logs(
                tl_data,
                events=ev_df,
                use_subplots=True,
                show_thresholds=True,
                collapse_gaps=True,
                chart_key="tl_sub_collapse",
            )

            # Event Frequency Snapshot spectra: empty, >6 Mean±SD mode, and Individual mode
            v.display_lfp_frequency([], key_prefix="ev_empty")
            freqs = list(np.linspace(2.0, 50.0, 20))
            ev_spectra = [
                {
                    "EventName": "Dyskinesia" if k % 2 == 0 else "Freezing",
                    "EventID": k + 1,
                    "DateTime": f"2025-02-02T1{k}:00:00Z",
                    "Hemisphere": "Left" if k < 4 else "Right",
                    "Frequency": freqs,
                    "FFTBinData": [
                        float(1.5 + 0.2 * k + 0.3 * np.sin(f / 5.0))
                        for f in freqs
                    ],
                }
                for k in range(8)
            ]
            v.display_lfp_frequency(ev_spectra, key_prefix="ev_mean")
            v.display_lfp_frequency(ev_spectra[:3], key_prefix="ev_indiv")

            # Residency & Event Response in custom, all_bouts, and bout_1 modes
            v.display_adbs_threshold_residency_and_event_response([])
            for win_choice in ("custom", "all_bouts", "bout_1"):
                st.session_state["res_demo_custom_ts_idx"] = (-5, 9999)

                def _res_sb(label, options, index=0, _wc=win_choice, **kwargs):
                    opts = list(options)
                    if _wc in opts:
                        return _wc
                    return opts[min(index, len(opts) - 1)]

                with patch.object(st, "selectbox", side_effect=_res_sb):
                    v.display_adbs_threshold_residency_and_event_response(
                        tl_data,
                        selected_events=ev_df,
                        all_events=ev_df,
                        x_range=(dts[0], dts[-1]),
                        key="res_demo",
                    )


class TestViewControllerAndModelDeepBranches(unittest.TestCase):
    """Deep coverage for view.py, controller.py, and model.py."""

    def setUp(self) -> None:
        st.session_state.clear()

    def tearDown(self) -> None:
        st.session_state.clear()

    def test_view_error_boundary_channel_tabs_table_filter_and_fallbacks(
        self,
    ) -> None:
        """Cover view.py error card, webhook, popover fallback, table filter."""
        v = DataView()

        # fragment_report_capture_scope empty + splice replacement
        v._captured_report_figures = [
            {"modality": "M1", "fragment_id": "frag_a", "title": "Old"},
            {"modality": "M1", "fragment_id": "frag_b", "title": "Keep"},
        ]
        with v.fragment_report_capture_scope("", "M1"):
            pass
        with v.fragment_report_capture_scope("frag_a", "M1"):
            v._active_fragment_buffer.append(
                {"modality": "M1", "fragment_id": "frag_a", "title": "New"}
            )
        titles = [item["title"] for item in v._captured_report_figures]
        self.assertEqual(titles, ["New", "Keep"])

        # popover_or_expander TypeError -> use_container_width -> expander fallback
        with patch.object(
            st, "popover", side_effect=TypeError("old streamlit")
        ):
            ctx = v.popover_or_expander("Settings")
            self.assertIsNotNone(ctx)

        # _format_channel_tab_label & _resolve_active_channel_tab_idx radio fallback
        self.assertEqual(
            v._format_channel_tab_label("Stitched (3 runs)", "0-2 Left"),
            "Stitched (3 runs) · 0-2 Left",
        )
        self.assertEqual(v._format_channel_tab_label("", ""), "Channel")
        orig_seg = getattr(st, "segmented_control", None)
        try:
            if hasattr(st, "segmented_control"):
                delattr(st, "segmented_control")
            idx = v._resolve_active_channel_tab_idx(
                ["0-2 Left", "1-3 Right"], "test_ch_sel"
            )
            self.assertEqual(idx, 0)
        finally:
            if orig_seg is not None:
                st.segmented_control = orig_seg

        orig_status = getattr(st, "status", None)
        try:
            if hasattr(st, "status"):
                delattr(st, "status")
            with v.display_loading_banner("Loading..."):
                pass
        finally:
            if orig_status is not None:
                st.status = orig_status

        # display_clinical_error_boundary_card: non-dict, panel, session_load + webhook
        v.display_clinical_error_boundary_card(None)
        crash_rep = {
            "report_id": "INC-12345",
            "timestamp_utc": "2025-02-10T10:00:00Z",
            "panel_name": "BrainSense Streaming",
            "exception_class": "ValueError",
            "sanitized_message": "Invalid FFT window",
            "traceback_lines": ["File 'dsp/tf.py', line 10, in compute"],
        }
        ok_res = types.SimpleNamespace(ok=True, message="Delivered (HTTP 200)")
        with (
            patch("view.send_bug_report_webhook", return_value=ok_res),
            patch.object(st, "button", return_value=True),
        ):
            v.display_clinical_error_boundary_card(crash_rep, key_suffix="t1")
            # Second render hits already_sent_msg branch!
            v.display_clinical_error_boundary_card(
                dict(crash_rep, scope="session_load"), key_suffix="t1"
            )

        # Webhook failure branch
        fail_res = types.SimpleNamespace(ok=False, message="Timeout")
        with (
            patch("view.send_bug_report_webhook", return_value=fail_res),
            patch.object(st, "button", return_value=True),
        ):
            v.display_clinical_error_boundary_card(
                dict(crash_rep, report_id="INC-FAIL"),
                key_suffix="t2",
            )

        # display_outlier_removal(inline=False)
        v.display_outlier_removal("out_non_inline", inline=False)

        # display_table_filter companion survey auto-tick & banner button
        df_surv = pd.DataFrame(
            {
                "Date Time": [
                    "2025-02-10 09:00:00",
                    "2025-02-10 09:02:00",
                ],
                "Survey Pass": ["Pass 1/3", "Pass 2/3"],
                "Hemisphere": ["Left", "Left"],
                "Channel": ["0-2 Left", "1-3 Left"],
            }
        )
        with (
            patch.object(v, "aggrid_selection", return_value=df_surv.iloc[:1]),
            patch(
                "view.DataProcessor.expand_survey_companion_passes",
                return_value=df_surv,
            ),
            patch.object(st, "rerun"),
        ):
            v.display_table_filter(df_surv, "LfpMontageTimeDomain")

        # Also cover auto_companion=False + "Tick All Session Passes" button
        with (
            patch.object(st, "toggle", return_value=False),
            patch.object(st, "button", return_value=True),
            patch.object(v, "aggrid_selection", return_value=df_surv.iloc[:1]),
            patch(
                "view.DataProcessor.expand_survey_companion_passes",
                return_value=df_surv,
            ),
            patch.object(st, "rerun"),
        ):
            v.display_table_filter(df_surv, "LfpMontageTimeDomain")

    def test_controller_dispatch_panels_and_dev_simulator(self) -> None:
        """Cover controller _dispatch_modality_panel & _render_dev_crash_simulator."""
        ctrl = DataController(DataModel(), DataView(), isolate_errors=True)
        raw = json.dumps(
            _make_patient_json(" Nora ", "Delta", "PT-DELTA")
        ).encode("utf-8")
        ctrl._ingest_dataset_payload(
            [raw], ["delta.json"], False, FlightRecorder(st.session_state)
        )

        # Add BrainSenseLfp, LfpFrequencySnapshotEvents, LFPTrendLogs
        ctrl._model._json_data["BrainSenseLfp"] = [
            {
                "FirstPacketDateTime": "2025-02-10T09:05:00.000Z",
                "Channel": "ZERO_TWO_LEFT,ZERO_TWO_RIGHT",
                "SampleRateInHz": 2,
                "LfpData": [
                    {
                        "TicksInMs": 0,
                        "Left": {"LFP": 750, "mA": 1.8},
                        "Right": {"LFP": 650, "mA": 1.5},
                    },
                    {
                        "TicksInMs": 500,
                        "Left": {"LFP": 770, "mA": 1.9},
                        "Right": {"LFP": 660, "mA": 1.5},
                    },
                ],
            }
        ]
        ctrl._model._json_data["LfpFrequencySnapshotEvents"] = [
            {
                "DateTime": "2025-02-10T09:10:00Z",
                "EventID": 1,
                "EventName": "Dyskinesia",
                "Lfp": True,
                "LfpFrequencySnapshotHemisphere": {
                    "HemisphereLocationDef.Left": {
                        "SenseID": "SensingElectrodeConfigDef.ZERO_AND_TWO_LEFT",
                        "FFTBinData": [1.0, 2.5, 4.0, 2.0],
                        "Frequency": [10.0, 15.0, 20.0, 25.0],
                    }
                },
            }
        ]
        ctrl._model._json_data["DiagnosticData"] = {
            "LFPTrendLogs": {
                "HemisphereLocationDef.Left": {
                    "2025-02-10T00:00:00Z": [
                        {
                            "DateTime": "2025-02-10T08:00:00Z",
                            "LFP": 700,
                            "AmplitudeInMilliAmps": 1.8,
                        },
                        {
                            "DateTime": "2025-02-10T09:30:00Z",
                            "LFP": 740,
                            "AmplitudeInMilliAmps": 1.9,
                        },
                    ]
                }
            }
        }

        fp = st.session_state.get("_active_dataset_fingerprint", ("fp",))
        store = SessionStateStore(st.session_state)
        with (
            patch.object(ctrl._view, "_render_and_capture_plotly"),
            patch.object(
                ctrl._view,
                "aggrid_selection",
                side_effect=lambda df, **kw: df.iloc[:1],
            ),
        ):
            ctrl._dispatch_modality_panel("BrainSense LFP", fp, store)
            st.session_state["lfp_timeline_subpanels_pills"] = [
                "Event Frequency Snapshots (All in Date Range)"
            ]
            ctrl._dispatch_modality_panel("LFP Timeline", fp, store)

        # Dev crash simulator buttons (panel, session, paused)
        dev_rec = FlightRecorder(st.session_state)
        with (
            patch.object(st, "query_params", {"simulate_error": "1"}),
            patch.object(st, "button", return_value=True),
        ):
            ctrl._render_dev_crash_simulator(dev_rec)

        # Corrupt upload inside run() caught cleanly by session error boundary
        bad_upload = types.SimpleNamespace(
            name="corrupt.json", getvalue=lambda: b"{corrupt"
        )
        with (
            patch.object(st, "file_uploader", return_value=[bad_upload]),
            patch.object(
                ctrl._view, "display_clinical_error_boundary_card"
            ) as m_err,
        ):
            ctrl.run()
            m_err.assert_called_once()

    def test_model_snapshot_conflict_state_cache_and_thresholds(self) -> None:
        """Cover model.py conflict detector, export/restore cache, thresholds."""
        pj_a = _make_patient_json("Eva", "Epsilon", "PT-EPS-1")
        pj_a["GroupHistory"] = [
            {
                "SessionDate": "2025-02-10T10:00:00Z",
                "Groups": [
                    {
                        "GroupId": "GroupIdDef.GROUP_A",
                        "Active": True,
                        "ProgramSettings": {
                            "RateInHertz": 130,
                            "LeftHemisphere": {
                                "Programs": [
                                    {
                                        "AmplitudeInMilliAmps": 2.4,
                                        "PulseWidthInMicroSecond": 60,
                                        "RateInHertz": 130,
                                        "ElectrodeState": [
                                            {
                                                "Electrode": "ElectrodeDef.FourChannel_1",
                                                "ElectrodePolarity": "ElectrodePolarityDef.NEGATIVE",
                                            },
                                            {
                                                "Electrode": "ElectrodeDef.Case",
                                                "ElectrodePolarity": "ElectrodePolarityDef.POSITIVE",
                                            },
                                        ],
                                    }
                                ]
                            },
                            "SensingChannel": [
                                {
                                    "HemisphereLocation": "HemisphereLocationDef.Left",
                                    "BrainSenseLfp": {
                                        "UpperLfpThreshold": 810,
                                        "LowerLfpThreshold": 490,
                                    },
                                }
                            ],
                        },
                    }
                ],
            }
        ]
        raw_a = json.dumps(pj_a).encode("utf-8")
        raw_b = json.dumps(
            _make_patient_json(
                "Eva",
                "Epsilon",
                "PT-EPS-1",
                session_dt="2025-02-12T09:00:00Z",
            )
        ).encode("utf-8")

        m = DataModel()
        names = m.load_and_process_multi([raw_a, raw_b], ["v1.json", "v2.json"])
        self.assertEqual(len(names), 2)
        gh_df = m.get_group_history()
        self.assertGreaterEqual(len(gh_df), 1)

        # Export & O(1) restore state roundtrip
        cached = m.export_loaded_state(patient_names=names)
        m2 = DataModel()
        restored_names = m2.restore_loaded_state(cached)
        self.assertEqual(restored_names, names)

        # Threshold extraction fallback through Groups.Initial
        thresh_df = m2.get_lfp_threshold_in_active_group()
        self.assertIsNotNone(thresh_df)

        # Single-file app snapshot load via load_and_process_multi
        full_snap_bytes = ClinicalReportExporter.build_snapshot_export_bytes(
            model=m,
            export_context={"streaming": {}, "precomputed_plot_data": {}},
            clinician_notes="Snap note",
        )
        m_snap = DataModel()
        snap_names = m_snap.load_and_process_multi(
            [full_snap_bytes], ["eva.dbs_session.json"]
        )
        self.assertEqual(snap_names, ["Eva Epsilon"])
        self.assertTrue(m_snap.is_snapshot_mode)

        # Multi-file snapshot conflict detection (bytes + dict + non-dict)
        snap_dict = {
            "_dbs_app_snapshot_meta": {"format": "commonsense_app_snapshot"}
        }
        snap_bytes = json.dumps(snap_dict).encode("utf-8")
        has_conf, s_files, r_files = (
            DataModel.detect_multi_file_snapshot_conflict(
                [raw_a, snap_bytes, snap_dict, 12345],
                ["raw.json", "s1.dbs_session", "s2.dbs_session", "bad.bin"],
            )
        )
        self.assertTrue(has_conf)
        self.assertEqual(s_files, ["s1.dbs_session", "s2.dbs_session"])
        self.assertEqual(r_files, ["raw.json", "bad.bin"])

        with self.assertRaises(ValueError):
            m.load_and_process_multi(
                [raw_a, snap_bytes], ["raw.json", "s1.dbs_session"]
            )
        with self.assertRaises(ValueError):
            m.load_and_process_multi([b"not-valid-json"], ["broken.json"])


class TestOrderedDictRLockAndOffStimModalityLabels(unittest.TestCase):
    """Regression coverage for RLock LRU caches and OFF-stim modality labels."""

    def test_ordered_dict_caches_protected_by_reentrant_locks(self) -> None:
        """Stress all 3 OrderedDict registries across 8 concurrent threads."""
        import threading as _threading
        from collections import OrderedDict
        from core import i18n as i18n_mod
        from core import plot_style as plot_style_mod

        rlock_type = type(_threading.RLock())
        self.assertIsInstance(DataProcessor._CACHE_LOCK, rlock_type)
        self.assertIsInstance(
            plot_style_mod._FIG_BASE_REGISTRY_LOCK, rlock_type
        )
        self.assertIsInstance(i18n_mod._I18N_FIG_REGISTRY_LOCK, rlock_type)

        def _join_and_verify_workers(
            worker_threads: list[_threading.Thread],
            completed_counts: list[int],
            expected_steps: int,
            worker_errors: list[BaseException],
            timeout_s: float,
        ) -> None:
            for th in worker_threads:
                th.join(timeout=timeout_s)
            alive_ids = [
                idx for idx, th in enumerate(worker_threads) if th.is_alive()
            ]
            if worker_errors:
                raise AssertionError(f"Worker exceptions: {worker_errors!r}")
            if alive_ids:
                raise AssertionError(
                    f"Workers timed out and remained alive: {alive_ids}"
                )
            if completed_counts != [expected_steps] * len(worker_threads):
                raise AssertionError(
                    f"Incomplete worker iterations: {completed_counts}"
                )

        # Negative control: a stalled worker exceeding join timeout MUST fail
        # closed and still be cleanly released/joined with zero leaked threads.
        stall_release = _threading.Event()
        stall_started = _threading.Event()
        stall_done = [0]

        def _stalled_worker() -> None:
            stall_started.set()
            stall_release.wait(timeout=5.0)
            stall_done[0] = 1

        stalled_th = _threading.Thread(target=_stalled_worker)
        stalled_th.start()
        try:
            self.assertTrue(stall_started.wait(timeout=2.0))
            with self.assertRaisesRegex(AssertionError, "remained alive"):
                _join_and_verify_workers(
                    [stalled_th],
                    stall_done,
                    expected_steps=1,
                    worker_errors=[],
                    timeout_s=0.01,
                )
        finally:
            stall_release.set()
            stalled_th.join(timeout=5.0)
        self.assertFalse(stalled_th.is_alive())
        self.assertEqual(stall_done, [1])

        shared_lru: OrderedDict = OrderedDict()
        private_lrus: list[OrderedDict] = [OrderedDict() for _ in range(8)]
        completed_ops: list[int] = [0] * 8
        errors: list[BaseException] = []
        stop_evt = _threading.Event()
        style_even = plot_style_mod.PlotStyleConfig(line_width_scale=1.25)
        style_odd = plot_style_mod.PlotStyleConfig(line_width_scale=1.75)

        def _worker(tid: int) -> None:
            try:
                cfg_here = style_even if tid % 2 == 0 else style_odd
                expected_lw = 2.5 if tid % 2 == 0 else 3.5
                for step in range(80):
                    if stop_evt.is_set():
                        break
                    bucket = (tid + step) % 24
                    shared_key = f"k_{bucket}"
                    expected_shared = (
                        np.arange(16, dtype=np.float64) + float(bucket) * 100.0
                    )
                    DataProcessor._cache_put(
                        shared_lru,
                        shared_key,
                        {"arr": expected_shared.copy()},
                        max_entries=10,
                    )
                    cached_shared = DataProcessor._cache_get(
                        shared_lru, shared_key
                    )
                    if cached_shared is not None:
                        got_s = cached_shared["arr"]
                        if not np.array_equal(got_s, expected_shared):
                            raise AssertionError(
                                f"Corrupted shared cache value for {shared_key}"
                            )
                        if got_s.flags.writeable:
                            raise AssertionError("Cached array stayed writable")

                    priv_key = f"priv_{tid}_{step}"
                    expected_priv = np.full(
                        8, float(tid * 1000 + step), dtype=np.float64
                    )
                    DataProcessor._cache_put(
                        private_lrus[tid],
                        priv_key,
                        {"arr": expected_priv.copy()},
                        max_entries=80,
                    )
                    got_priv = DataProcessor._cache_get(
                        private_lrus[tid], priv_key
                    )
                    if got_priv is None or not np.array_equal(
                        got_priv["arr"], expected_priv
                    ):
                        raise AssertionError(
                            f"Private cache mismatch on {priv_key}"
                        )

                    if step % 35 == 0 and tid == 0:
                        DataProcessor.clear_dsp_caches()

                    fig = go.Figure(
                        data=[
                            go.Scatter(
                                x=[0, 1],
                                y=[1.0, 2.0],
                                name="Power",
                                line={"width": 2.0},
                            )
                        ]
                    )
                    fig.update_layout(title="Power Spectrum")
                    plot_style_mod.apply_plot_style_to_figure(fig, cfg_here)
                    lang_now = "zh" if (tid + step) % 2 == 0 else "de"
                    i18n_mod.localize_plotly_figure(fig, lang=lang_now)
                    got_lw = float(fig.data[0].line.width)
                    if not np.isclose(got_lw, expected_lw):
                        raise AssertionError(
                            f"Expected line width {expected_lw}, got {got_lw}"
                        )
                    title_txt = str(fig.layout.title.text or "")
                    exp_title = i18n_mod.tr_text("Power Spectrum", lang_now)
                    if title_txt != exp_title:
                        raise AssertionError(
                            f"Expected {exp_title!r}, got {title_txt!r}"
                        )
                    completed_ops[tid] += 1
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [
            _threading.Thread(target=_worker, args=(idx,)) for idx in range(8)
        ]
        try:
            for th in threads:
                th.start()
            _join_and_verify_workers(
                threads,
                completed_ops,
                expected_steps=80,
                worker_errors=errors,
                timeout_s=15.0,
            )
        finally:
            stop_evt.set()
            for th in threads:
                th.join(timeout=5.0)

        self.assertEqual(sum(completed_ops), 640)
        self.assertTrue(all(not th.is_alive() for th in threads))
        self.assertLessEqual(len(shared_lru), 10)

    def test_off_stim_modalities_never_inherit_root_stimulation_labels(
        self,
    ) -> None:
        """IndefiniteStreaming & BrainSense Survey stay DBS-OFF despite root ON."""
        payload = {
            "Stimulation": {
                "InitialStimStatus": "StimStatusDef.ON",
                "FinalStimStatus": "StimStatusDef.ON",
            },
            "Groups": {
                "Initial": [
                    {
                        "GroupId": "GroupIdDef.GROUP_A",
                        "ActiveGroup": True,
                        "ProgramSettings": {"RateInHertz": 130},
                    }
                ]
            },
            "BrainSenseTimeDomain": [
                {
                    "FirstPacketDateTime": "2026-03-01T10:00:00.000Z",
                    "Channel": "ZERO_TWO_LEFT",
                    "SampleRateInHz": 250,
                    "TimeDomainData": [1.0] * 250,
                }
            ],
            "BrainSenseLfp": [
                {
                    "FirstPacketDateTime": "2026-03-01T10:00:01.000Z",
                    "Channel": "ZERO_TWO_LEFT",
                    "SampleRateInHz": 2,
                    "TherapySnapshot": {
                        "Left": {
                            "RateInHertz": 130,
                            "AmplitudeInMilliAmps": 2.4,
                        }
                    },
                    "LfpData": [],
                }
            ],
            "IndefiniteStreaming": [
                {
                    "FirstPacketDateTime": "2026-03-01T10:00:01.500Z",
                    "Channel": "ZERO_THREE_LEFT",
                    "SampleRateInHz": 250,
                    "TimeDomainData": [0.5] * 250,
                },
                {
                    "FirstPacketDateTime": "2026-03-01T10:02:00.000Z",
                    "Channel": "ONE_THREE_LEFT",
                    "SampleRateInHz": 250,
                    "TherapySnapshot": {
                        "Left": {
                            "RateInHertz": 130,
                            "AmplitudeInMilliAmps": 0.0,
                        }
                    },
                    "TimeDomainData": [0.5] * 250,
                },
            ],
            "LfpMontageTimeDomain": [
                {
                    "FirstPacketDateTime": "2026-03-01T10:00:02.000Z",
                    "Channel": "ZERO_TWO_LEFT",
                    "Pass": "PassDef.FIRST_PASS",
                    "SampleRateInHz": 250,
                    "TimeDomainData": [0.2] * 250,
                }
            ],
        }
        m = DataModel()
        m.load_and_process_data(
            json.dumps(payload).encode("utf-8"), file_name="off_mod_check.json"
        )

        df_stream = m.get_brainsense_timedomain_records()
        df_indef = m.get_indefinite_streaming_records()
        df_survey = m.get_lfp_montage_timedomain_records()

        self.assertEqual(df_stream["DBS Settings"].tolist(), ["130 Hz DBS"])
        self.assertEqual(
            df_indef["DBS Settings"].tolist(),
            ["DBS-OFF / 0 mA", "DBS-OFF / 0 mA"],
        )
        self.assertEqual(df_survey["DBS Settings"].tolist(), ["DBS-OFF Survey"])

        filt_indef = DataProcessor.filter_brainsense_timedomain(
            payload["IndefiniteStreaming"],
            df_indef.iloc[[0]],
            None,
            None,
            raw_json=payload,
            modality="IndefiniteStreaming",
        )
        ch_indef = filt_indef[0]["0-3-Left"]
        self.assertIsNone(ch_indef["StimHz"])
        self.assertIsNone(ch_indef["StimMa"])

        filt_survey = DataProcessor.filter_lfp_montage_timedomain(
            payload["LfpMontageTimeDomain"],
            df_survey,
            None,
            None,
            raw_json=payload,
            modality="LfpMontageTimeDomain",
        )
        ch_survey = filt_survey[0]["0-2-Left"]
        self.assertIsNone(ch_survey["StimHz"])
        self.assertIsNone(ch_survey["StimMa"])


if __name__ == "__main__":
    unittest.main()
