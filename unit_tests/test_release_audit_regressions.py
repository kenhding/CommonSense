"""Independent System, Integration, Acceptance & Mutation Oracle Regression Suite.

Covers:
1. Stage-1 Welch spectral estimation across NaN, Inf, and explicit ``segments``
   boundaries (``concatenate_across_gaps=False`` vs ``True``, equal and unequal
   run lengths, and ``average="median"`` vs ``"mean"``).
2. Explicit empty channel or empty recording selection state in
   ``DataController._handle_streaming_data`` and ``ClinicalReportExporter.build_pruned_dataset``
   (including stacked modalities and virtual-ring reconstruction).
3. Structured tuple/list and pipe-delimited ``_clinician_notes_owner_id``
   validation across English, German, and Chinese EMR clinical notes, including
   ``0.0 mA`` effect onset and foreign-patient rejection.
4. Canonical ``KEY_ACTIVE_DATASET_FP`` ownership stamping in
   ``MonopolarReviewView`` and filtering in
   ``ClinicalReportExporter.collect_exportable_ui_state``.
5. Behavioral mutation oracles for array-valued Plotly marker scaling, warm vs
   cold burst cache parameter changes, and warm vs cold 2D PAC grid step changes.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy import signal
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "unit_tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "unit_tests"))

from core.i18n import get_ui_lang, set_ui_lang  # noqa: E402
from core.plot_style import PlotStyleConfig, apply_plot_style_to_figure  # noqa: E402
from core.report_exporter import ClinicalReportExporter  # noqa: E402
from core.session_store import (  # noqa: E402
    KEY_ACTIVE_DATASET_FP,
    is_clinician_notes_owner_matching_model,
    normalize_dataset_fingerprint,
)
from dsp import fooof_analyzer  # noqa: E402
from model import DataModel  # noqa: E402
from processor import DataProcessor  # noqa: E402
from test_mcr_method_contracts import _lead_raw_json, _synth_bipolar_record  # noqa: E402
from test_mvc_views_and_lifecycle import _make_patient_json  # noqa: E402
from test_user_journey_pipeline import UserJourneySimulator  # noqa: E402
from view import DataView  # noqa: E402

TW_KEY = "BrainSense Survey_mcr_tw_table_Left"
TW_ROWS = [
    {
        "Contact": "1",
        "Effect_mA": 1.2,
        "SE_mA": 2.8,
        "SE_Type": "Dysarthria / Speech",
    }
]


def pooled_within_run_welch(runs, fs=250.0):
    """Independent SciPy periodogram oracle; never join samples across runs."""
    periodograms = []
    for run in runs:
        freq, _, frames = signal.spectrogram(
            run - np.mean(run),
            fs=fs,
            window="hann",
            nperseg=500,
            noverlap=250,
            nfft=500,
            detrend="constant",
            scaling="density",
            mode="psd",
        )
        periodograms.append(frames)
    pool = np.concatenate(periodograms, axis=1)
    n_frames = pool.shape[1]
    i = np.arange(1, (n_frames - 1) // 2 + 1)
    bias = 1 + np.sum(1 / (2 * i + 1) - 1 / (2 * i))
    return freq, np.maximum(np.median(pool, axis=1) / bias, 1e-12), n_frames


def synthetic_runs():
    rng = np.random.default_rng(3744243)
    rng.normal(size=2500)
    t = np.arange(2500) / 250.0
    a = rng.normal(size=2500) + 2 * np.sin(2 * np.pi * 18 * t)
    b = rng.normal(size=2500) + 2 * np.sin(2 * np.pi * 23 * t + 0.8)
    return a, b


class SpectralBoundaryRegressions(unittest.TestCase):
    """Verify Stage-1 Welch never crosses NaN, Inf, or explicit segment gaps."""

    def setUp(self):
        DataProcessor.clear_dsp_caches()

    def assert_stage1_matches(self, values, runs, **kwargs):
        result = fooof_analyzer.quantify_beta_bursts_and_trends(
            values, concatenate_across_gaps=False, **kwargs
        )
        self.assertTrue(result["success"])
        fitted = result["fooof_global"]
        self.assertTrue(fitted["success"])
        freq, expected, n_frames = pooled_within_run_welch(runs)
        positions = np.searchsorted(freq, fitted["freqs"])
        np.testing.assert_array_equal(freq[positions], fitted["freqs"])
        np.testing.assert_allclose(
            fitted["psd"],
            expected[positions],
            rtol=1e-10,
            atol=1e-12,
            err_msg=(
                "FCV-DSP-01: Stage-1 PSD must pool only within-run "
                f"periodograms ({n_frames} eligible frames); no gap-spanning frame"
            ),
        )

    def test_contiguous_stage1_matches_independent_welch_control(self):
        a, b = synthetic_runs()
        joined = np.r_[a, b]
        self.assert_stage1_matches(joined, [joined])

    def test_nan_gap_stage1_preserves_run_boundaries(self):
        a, b = synthetic_runs()
        self.assert_stage1_matches(np.r_[a, np.full(5000, np.nan), b], [a, b])

    def test_inf_gap_stage1_preserves_run_boundaries(self):
        a, b = synthetic_runs()
        self.assert_stage1_matches(np.r_[a, np.full(5000, np.inf), b], [a, b])

    def test_explicit_segments_stage1_preserves_run_boundaries(self):
        a, b = synthetic_runs()
        self.assert_stage1_matches(
            np.r_[a, b],
            [a, b],
            segments=[
                {"sample_start": 0, "sample_end": 2500, "wall_start_s": 0.0},
                {
                    "sample_start": 2500,
                    "sample_end": 5000,
                    "wall_start_s": 70.0,
                },
            ],
        )

    def test_bandpass_and_observed_duration_remain_gap_safe_control(self):
        a, b = synthetic_runs()
        values = np.r_[a, np.full(5000, np.nan), b]
        actual = DataProcessor.bandpass(values, 250.0, 13, 30)
        np.testing.assert_array_equal(
            actual[:2500], DataProcessor.bandpass(a, 250.0, 13, 30)
        )
        np.testing.assert_array_equal(
            actual[7500:], DataProcessor.bandpass(b, 250.0, 13, 30)
        )
        self.assertTrue(np.all(np.isnan(actual[2500:7500])))
        result = fooof_analyzer.quantify_beta_bursts_and_trends(
            values, manual_cf=20.0, concatenate_across_gaps=False
        )
        self.assertTrue(result["success"])
        self.assertEqual(result["observed_duration_sec"], 20.0)
        self.assertEqual(result["wall_duration_sec"], 40.0)

    def test_unequal_run_lengths_and_concatenate_mode_stage1(self):
        a, b = synthetic_runs()
        short_frag = a[:200]  # 0.8 s (< 2.0 s window)
        unequal_sig = np.concatenate(
            [
                a,
                np.full(500, np.nan),
                short_frag,
                np.full(500, np.nan),
                b[:1500],
            ]
        )
        f_med, p_med = fooof_analyzer.compute_robust_welch_psd(
            unequal_sig,
            fs=250.0,
            average="median",
            concatenate_across_gaps=False,
        )
        f_mean, p_mean = fooof_analyzer.compute_robust_welch_psd(
            unequal_sig,
            fs=250.0,
            average="mean",
            concatenate_across_gaps=False,
        )
        f_concat, p_concat = fooof_analyzer.compute_robust_welch_psd(
            unequal_sig,
            fs=250.0,
            average="median",
            concatenate_across_gaps=True,
        )
        self.assertEqual(f_med.shape, f_mean.shape)
        self.assertEqual(p_med.shape, p_mean.shape)
        self.assertEqual(f_concat.shape, f_med.shape)
        self.assertFalse(np.allclose(p_med, p_concat))


class SnapshotSelectionRegressions(unittest.TestCase):
    """Verify empty channel or record selections never widen snapshot exports."""

    def setUp(self):
        DataProcessor.clear_dsp_caches()
        self.sim = UserJourneySimulator()
        self.sim.upload_files(
            [
                (
                    "synthetic.json",
                    _make_patient_json("Synthetic", "Audit", "SYNTHETIC-A"),
                )
            ]
        )
        self.sim.run_step("Load synthetic dataset")
        self.sim.set_widget(
            "_workspace_active_modality_pill", "BrainSense Streaming"
        )
        self.sim.run_step("Select streaming")
        self.channels = list(
            self.sim.session_state[
                "BrainSense Streaming_channel_selection_all_set"
            ]
        )
        self.assertTrue(
            self.channels, "Fixture must contain a real selectable channel"
        )

    def snapshot(self, step_name):
        captured = {}

        def capture(*args, **kwargs):
            if kwargs.get(
                "key"
            ) == "download_app_snapshot_json_btn" and not kwargs.get(
                "disabled", False
            ):
                data = kwargs.get("data")
                captured["snapshot"] = data() if callable(data) else data
            return False

        def render():
            with patch("streamlit.download_button", side_effect=capture):
                self.sim.controller.run()

        step = self.sim.run_step(step_name, target_callable=render)
        snapshot = (
            json.loads(captured["snapshot"])
            if captured.get("snapshot")
            else None
        )
        return snapshot, step

    def test_selected_channel_is_exported_control(self):
        snapshot, _ = self.snapshot("Selected export")
        self.assertIsNotNone(snapshot)
        self.assertEqual(
            len(snapshot["pruned_dataset"]["BrainSenseTimeDomain"]), 1
        )

    def test_empty_channel_selection_cannot_export_recording(self):
        self.sim.set_widget("BrainSense Streaming_channel_selection", [])
        snapshot, step = self.snapshot("Explicit empty selection export")
        self.assertEqual(
            self.sim.session_state["BrainSense Streaming_channel_selection"], []
        )
        self.assertTrue(
            any(
                "Select at least one channel" in str(x)
                for x in step.alerts["warning"]
            )
        )
        records = (
            (snapshot or {})
            .get("pruned_dataset", {})
            .get("BrainSenseTimeDomain", [])
        )
        self.assertEqual(
            len(records),
            0,
            "SYS-EXPORT-01: explicit channels=[] must disable export or export zero streaming recordings",
        )

    def test_restored_channel_exports_again_control(self):
        self.sim.set_widget("BrainSense Streaming_channel_selection", [])
        self.snapshot("Clear channels")
        self.sim.set_widget(
            "BrainSense Streaming_channel_selection", self.channels
        )
        snapshot, _ = self.snapshot("Restore channels")
        self.assertIsNotNone(snapshot)
        self.assertEqual(
            len(snapshot["pruned_dataset"]["BrainSenseTimeDomain"]), 1
        )

    def test_empty_record_selection_and_stacked_modalities_export(self):
        orig = {
            "BrainSenseTimeDomain": [
                {
                    "FirstPacketDateTime": "2025-01-01T10:00:00.000Z",
                    "Channel": "ZERO_TWO_LEFT",
                    "TimeDomainData": [1.0, 2.0],
                }
            ],
            "IndefiniteStreaming": [
                {
                    "FirstPacketDateTime": "2025-01-01T11:00:00.000Z",
                    "Channel": "ZERO_THREE_LEFT",
                    "TimeDomainData": [3.0, 4.0],
                }
            ],
            "BrainSenseLfp": [
                {
                    "FirstPacketDateTime": "2025-01-01T10:00:00.000Z",
                    "Channel": "ZERO_TWO_LEFT",
                }
            ],
        }
        fields = {
            "BrainSense Streaming": "BrainSenseTimeDomain",
            "Indefinite Streaming": "IndefiniteStreaming",
        }
        ctx = {
            "selected_data": ["BrainSense Streaming", "Indefinite Streaming"],
            "streaming": {
                "BrainSense Streaming": {
                    "selection_state": "empty_records",
                    "selection_valid": False,
                    "selected_records": pd.DataFrame(),
                    "selected_channels": [],
                },
                "Indefinite Streaming": {
                    "selection_state": "valid",
                    "selection_valid": True,
                    "selected_records": pd.DataFrame(
                        [{"Date Time": "2025-01-01T11:00:00.000Z"}]
                    ),
                    "selected_channels": ["0-1 Left (Virtual Ring)"],
                    "virtual_ring_enabled": True,
                },
            },
        }
        pruned = ClinicalReportExporter.build_pruned_dataset(orig, fields, ctx)
        self.assertEqual(pruned["BrainSenseTimeDomain"], [])
        self.assertNotIn("BrainSenseLfp", pruned)
        self.assertEqual(len(pruned["IndefiniteStreaming"]), 1)


def lifecycle_app(lang):
    """Real ingestion, owner creation, export view and snapshot restoration."""
    source = """
import json
import streamlit as st
from controller import DataController
from model import DataModel
from view import DataView
from core.report_exporter import ClinicalReportExporter as E
from core.diagnostics import FlightRecorder
from test_mvc_views_and_lifecycle import _make_patient_json
st.session_state['commonsense_ui_lang'] = LANG
choice = st.selectbox('Audit dataset', ['Raw A', 'Raw B', 'Snapshot A'], key='audit_dataset')
m = DataModel()
v = DataView()
c = DataController(m, v)
k = 'BrainSense Survey_mcr_tw_table_Left'
data = st.session_state['audit_snapshot'] if choice == 'Snapshot A' else json.dumps(_make_patient_json('Synthetic', choice, choice)).encode()
c._ingest_dataset_payload([data], [choice + '.json'], False, FlightRecorder(st.session_state))
if choice == 'Raw A' and not st.session_state.get('audit_seeded'):
    st.session_state[k] = TW_ROWS
    st.session_state['export_report_clinician_notes'] = 'SYNTHETIC OWN A NOTE'
    st.session_state['audit_seeded'] = True
v.display_bottom_export_report_section(m, {'selected_data': ['BrainSense Streaming']})
ui = {k:v for k,v in E.collect_exportable_ui_state(st.session_state).items() if not k.startswith('audit_')}
if choice == 'Raw A':
    st.session_state['audit_snapshot'] = m.build_snapshot_export_bytes({'selected_data':['BrainSense Streaming']}, ui_state=ui, clinician_notes=st.session_state.get('export_report_clinician_notes',''))
st.session_state['audit_result'] = {'table':st.session_state.get(k), 'note':st.session_state.get('export_report_clinician_notes'), 'owner':st.session_state.get('_clinician_notes_owner_id')}
""".replace("LANG", repr(lang)).replace("TW_ROWS", repr(TW_ROWS))
    return AppTest.from_string(source, default_timeout=90).run()


class ClinicalSummaryRegressions(unittest.TestCase):
    """Verify EN/DE/ZH EMR note parity and patient ownership enforcement."""

    def check_own_tw(self, lang):
        app = lifecycle_app(lang)
        self.assertEqual(
            [e.message for e in app.exception],
            [],
            "Fixture must render without application exceptions",
        )
        state = app.session_state["audit_result"]
        self.assertEqual(state["table"], TW_ROWS)
        self.assertTrue(
            state["owner"], "Actual export view must stamp the owner"
        )
        self.assertTrue(app.code, "The EMR text must actually be rendered")
        text = "\n".join(code.value for code in app.code).replace(",", ".")
        self.assertTrue(
            any(
                all(value in line for value in ("1.2", "2.8", "1.6", "mA"))
                for line in text.splitlines()
            ),
            f"FCV-STATE-01: {lang} EMR omits own valid TW=1.6 mA despite stored Effect=1.2 and SE=2.8",
        )

    def test_own_tw_present_in_english_control(self):
        self.check_own_tw("en")

    def test_own_tw_present_in_german(self):
        self.check_own_tw("de")

    def test_own_tw_present_in_chinese(self):
        self.check_own_tw("zh")

    def test_switch_eviction_and_own_snapshot_restoration_control(self):
        for lang in ("en", "de", "zh"):
            with self.subTest(language=lang):
                app = lifecycle_app(lang)
                self.assertFalse(app.exception)
                for choice in ("Raw B", "Snapshot A", "Snapshot A", "Raw B"):
                    app.selectbox(key="audit_dataset").select(choice).run()
                    self.assertFalse(app.exception)
                    state = app.session_state["audit_result"]
                    if choice == "Raw B":
                        self.assertIsNone(state["table"])
                        self.assertFalse(state["note"])
                    else:
                        self.assertEqual(state["table"], TW_ROWS)
                        self.assertEqual(state["note"], "SYNTHETIC OWN A NOTE")

    def test_emr_owner_matching_and_zero_effect_onset_across_languages(self):
        model_a = SimpleNamespace(
            patient_info={
                "First Name": "Synthetic",
                "Last Name": "Alpha",
                "Patient ID": "PAT-A",
            },
            get_clinical_sidebar_summary=lambda: {
                "patient": {
                    "full_name": "Synthetic Alpha",
                    "patient_id": "PAT-A",
                },
                "therapy": {},
                "hardware": {},
            },
            get_clinical_triage_alerts=lambda: {"alerts": []},
        )
        model_no_id = SimpleNamespace(
            patient_info={
                "First Name": "Synthetic",
                "Last Name": "Alpha",
                "Patient ID": "",
            },
            get_clinical_sidebar_summary=lambda: {"patient": {}},
        )
        model_anon = SimpleNamespace(
            dataset_fingerprint=("fp",),
            patient_info={},
            get_clinical_sidebar_summary=lambda: {"patient": {}},
        )
        model_anon_no_fp = SimpleNamespace(
            patient_info={},
            get_clinical_sidebar_summary=lambda: {"patient": {}},
        )
        self.assertTrue(is_clinician_notes_owner_matching_model(None, model_a))
        self.assertTrue(
            is_clinician_notes_owner_matching_model(
                (("fp",), "Synthetic", "Alpha", "PAT-A"), model_a
            )
        )
        self.assertFalse(
            is_clinician_notes_owner_matching_model(
                [["fp"], "Synthetic", "Bravo", "PAT-B"], model_a
            )
        )
        self.assertFalse(
            is_clinician_notes_owner_matching_model(
                (("fp",), "Other", "Name", "PAT-A"), model_a
            )
        )
        self.assertTrue(
            is_clinician_notes_owner_matching_model(
                (("fp",), "Synthetic", "Alpha", ""), model_no_id
            )
        )
        self.assertTrue(
            is_clinician_notes_owner_matching_model(
                (("fp",), "", "", ""), model_anon
            )
        )
        self.assertFalse(
            is_clinician_notes_owner_matching_model(
                (("fp",), "", "", ""), model_anon_no_fp
            )
        )
        self.assertFalse(
            is_clinician_notes_owner_matching_model("Legacy|PAT-A", model_anon)
        )
        self.assertTrue(
            is_clinician_notes_owner_matching_model(
                "Synthetic|Alpha|PAT-A", model_a
            )
        )
        self.assertFalse(
            is_clinician_notes_owner_matching_model(
                "Synthetic|Bravo|PAT-B", model_a
            )
        )

        ui_zero_eff = {
            "_clinician_notes_owner_id": [
                [["a.json", 10, "h"]],
                "Synthetic",
                "Alpha",
                "PAT-A",
            ],
            TW_KEY: [{"Contact": "1", "Effect_mA": 0.0, "SE_mA": 2.0}],
        }
        ui_foreign = {
            "_clinician_notes_owner_id": (
                ("b.json", 10, "h"),
                "Synthetic",
                "Bravo",
                "PAT-B",
            ),
            TW_KEY: [{"Contact": "1", "Effect_mA": 1.2, "SE_mA": 2.8}],
        }
        for lang in ("EN", "DE", "ZH"):
            own_note = ClinicalReportExporter.generate_emr_clinical_note(
                model_a, ui_state=ui_zero_eff, lang=lang
            ).replace(",", ".")
            self.assertIn("0.0", own_note)
            self.assertIn("2.0 mA", own_note)
            foreign_note = ClinicalReportExporter.generate_emr_clinical_note(
                model_a, ui_state=ui_foreign, lang=lang
            ).replace(",", ".")
            self.assertNotIn("2.8", foreign_note)


class OwnershipKeyRegressions(unittest.TestCase):
    """Verify canonical KEY_ACTIVE_DATASET_FP ownership stamping and filtering."""

    def test_matching_canonical_owner_is_exported(self):
        state = {
            KEY_ACTIVE_DATASET_FP: ("synthetic-A",),
            TW_KEY: copy.deepcopy(TW_ROWS),
            TW_KEY + "__owner_fp": ("synthetic-A",),
        }
        exported = ClinicalReportExporter.collect_exportable_ui_state(state)
        self.assertIn(
            TW_KEY,
            exported,
            "FCV-STATE-02: collector must accept a TW table owned by the canonical active dataset fingerprint",
        )
        self.assertEqual(exported[TW_KEY], TW_ROWS)

    def test_foreign_canonical_owner_is_rejected_control(self):
        state = {
            KEY_ACTIVE_DATASET_FP: ("synthetic-B",),
            TW_KEY: copy.deepcopy(TW_ROWS),
            TW_KEY + "__owner_fp": ("synthetic-A",),
        }
        exported = ClinicalReportExporter.collect_exportable_ui_state(state)
        self.assertNotIn(TW_KEY, exported)

    def test_null_owner_fp_rejected_when_active_dataset_present(self):
        state = {
            KEY_ACTIVE_DATASET_FP: ("synthetic-B",),
            TW_KEY: copy.deepcopy(TW_ROWS),
            TW_KEY + "__owner_fp": None,
        }
        exported = ClinicalReportExporter.collect_exportable_ui_state(state)
        self.assertNotIn(TW_KEY, exported)
        self.assertEqual(
            normalize_dataset_fingerprint([["a.json", 1, "x"]]),
            (("a.json", 1, "x"),),
        )

    def test_real_mcr_editor_stamps_canonical_dataset_owner(self):
        source = """
import json
import streamlit as st
from controller import DataController
from core.diagnostics import FlightRecorder
from core.session_store import KEY_ACTIVE_DATASET_FP
from model import DataModel
from view import DataView
from processor import DataProcessor
from test_mvc_views_and_lifecycle import _make_patient_json
from test_mcr_method_contracts import _synth_bipolar_record, _lead_raw_json
m = DataModel()
v = DataView()
c = DataController(m, v)
c._ingest_dataset_payload([json.dumps(_make_patient_json('Synthetic','Owner','SYNTHETIC-OWNER')).encode()], ['synthetic.json'], False, FlightRecorder(st.session_state))
record = _synth_bipolar_record({pair:{'tones':[(20.0, float(i+2))]} for i,pair in enumerate(['0-1','0-2','0-3','1-2','1-3','2-3'])})
payload = DataProcessor.prepare_monopolar_review_ranking([record], params={'feature_mode':'raw_beta','method':'strelow'}, raw_json=_lead_raw_json(left_model='3389'))
v.display_monopolar_review_ranking(payload, key_prefix='BrainSense Survey_mcr')
k = 'BrainSense Survey_mcr_tw_table_Left'
st.session_state['audit_owner_result'] = {'active':st.session_state.get(KEY_ACTIVE_DATASET_FP), 'owner':st.session_state.get(k+'__owner_fp'), 'table':st.session_state.get(k)}
"""
        app = AppTest.from_string(source, default_timeout=90).run()
        self.assertEqual([e.message for e in app.exception], [])
        state = app.session_state["audit_owner_result"]
        self.assertTrue(
            state["active"],
            "Real ingestion must establish the canonical dataset fingerprint",
        )
        self.assertTrue(
            state["table"],
            "The actual MCR editor must have emitted contact rows",
        )
        self.assertEqual(
            state["owner"],
            state["active"],
            "FCV-STATE-02: real MCR editor stamped a null/wrong owner instead of the canonical dataset fingerprint",
        )


class AuditAcceptanceOracles(unittest.TestCase):
    """Behavioral mutation oracles killing FM010, FM082, and FM083."""

    def setUp(self):
        DataProcessor.clear_dsp_caches()

    def test_burst_warm_parameter_change_matches_cold(self):
        t = np.arange(2500) / 250.0
        y = (1 + 0.5 * np.sin(2 * np.pi * 0.7 * t)) * np.sin(
            2 * np.pi * 20 * t
        ) + 0.4 * np.sin(2 * np.pi * 25 * t)
        a = DataProcessor._get_cached_beta_analysis(y, 250.0, manual_cf=20.0)
        warm = DataProcessor._get_cached_beta_analysis(y, 250.0, manual_cf=25.0)
        DataProcessor.clear_dsp_caches()
        cold = DataProcessor._get_cached_beta_analysis(y, 250.0, manual_cf=25.0)
        self.assertTrue(a["success"] and warm["success"] and cold["success"])
        np.testing.assert_array_equal(
            warm["beta_filtered"], cold["beta_filtered"]
        )
        self.assertEqual(warm["beta_peak"], cold["beta_peak"])
        self.assertNotEqual(a["beta_peak"], cold["beta_peak"])

    def test_pac_warm_grid_change_matches_cold(self):
        t = np.arange(2500) / 250.0
        y = np.sin(2 * np.pi * 10 * t) + (
            1 + 0.6 * np.sin(2 * np.pi * 10 * t)
        ) * np.sin(2 * np.pi * 80 * t)
        td = [
            {
                "key": "2025-01-01",
                "0-2-Left": {"data": y, "SampleRateInHz": 250},
            }
        ]

        def run(step):
            return DataProcessor.prepare_2d_pac_comodulogram(
                td,
                phase_range=(8, 12),
                amp_range=(70, 90),
                phase_step=step,
                amp_step=10,
                z_score_norm=False,
                smooth_sigma=0,
            )["individual"][0]

        a = run(2)
        warm = run(1)
        DataProcessor.clear_dsp_caches()
        cold = run(1)
        self.assertEqual(len(cold["phase_grid"]), 5)
        self.assertEqual(len(a["phase_grid"]), 3)
        np.testing.assert_array_equal(warm["phase_grid"], cold["phase_grid"])
        np.testing.assert_array_equal(warm["pac_matrix"], cold["pac_matrix"])

    def test_plot_marker_array_scale(self):
        fig = go.Figure(
            go.Scatter(
                x=[1, 2], y=[1, 2], mode="markers", marker={"size": [4, 6]}
            )
        )
        apply_plot_style_to_figure(fig, PlotStyleConfig(marker_scale=2.0))
        np.testing.assert_array_equal(fig.data[0].marker.size, [8, 12])


def _observe_explicit_empty_record_selections() -> list[dict]:
    """Observe explicit-empty record handling through the real MVC controller."""
    raw = _make_patient_json("Synthetic", "Closure", "SYNTHETIC-CLOSURE")
    raw["BrainSenseLfp"] = [
        {
            "FirstPacketDateTime": "2025-02-10T09:05:00.000Z",
            "Channel": "ZERO_TWO_LEFT,ZERO_TWO_RIGHT",
            "SampleRateInHz": 2,
            "LfpData": [
                {
                    "TicksInMs": i * 500,
                    "Left": {"LFP": 750 + i, "mA": 1.8},
                    "Right": {"LFP": 650 + i, "mA": 1.5},
                }
                for i in range(10)
            ],
        }
    ]
    rows: list[dict] = []
    for modality, field in (
        ("BrainSense Streaming", "BrainSenseTimeDomain"),
        ("BrainSense LFP", "BrainSenseLfp"),
    ):
        fixture = copy.deepcopy(raw)
        if modality == "BrainSense LFP":
            fixture.pop("BrainSenseTimeDomain")
        sim = UserJourneySimulator()
        sim.upload_files([("synthetic.json", fixture)])
        sim.run_step("Load")
        sim.set_widget("_workspace_active_modality_pill", modality)
        sim.run_step("Select modality")
        for indices in ([0], [], [0]):
            sim.select_aggrid_rows(modality + "_record_selection", indices)
            captured: dict = {}

            def download(*args, _cap=captured, **kwargs):
                if kwargs.get("key") == "download_app_snapshot_json_btn":
                    d = kwargs.get("data")
                    _cap["snapshot"] = json.loads(d() if callable(d) else d)
                return False

            def render(_sim=sim, _dl=download):
                with patch("streamlit.download_button", side_effect=_dl):
                    _sim.controller.run()

            step = sim.run_step(f"{modality} {indices}", target_callable=render)
            ctx = sim.controller._export_context
            selected = (
                ctx.get("brainsense_lfp_selected_records")
                if modality == "BrainSense LFP"
                else ctx.get("streaming", {})
                .get(modality, {})
                .get("selected_records")
            )
            rows.append(
                {
                    "modality": modality,
                    "requested_indices": indices,
                    "selected_records": (
                        len(selected) if selected is not None else None
                    ),
                    "exported_records": len(
                        captured.get("snapshot", {})
                        .get("pruned_dataset", {})
                        .get(field, [])
                    ),
                    "selected_data": ctx.get("selected_data"),
                    "alerts": step.alerts,
                }
            )
    return rows


class StandaloneLfpExportContract(unittest.TestCase):
    """Regression suite for CV-EXPORT-01: standalone BrainSense LFP & adjacent empty selections."""

    @classmethod
    def setUpClass(cls):
        cls.rows = _observe_explicit_empty_record_selections()

    def lfp_rows(self):
        rows = [r for r in self.rows if r["modality"] == "BrainSense LFP"]
        self.assertEqual(len(rows), 3)
        self.assertTrue(
            all(r["selected_data"] == ["BrainSense LFP"] for r in rows)
        )
        return rows

    def test_selected_lfp_record_exports_control(self):
        row = self.lfp_rows()[0]
        self.assertEqual(row["selected_records"], 1)
        self.assertEqual(row["exported_records"], 1)

    def test_empty_lfp_selection_exports_zero_records(self):
        row = self.lfp_rows()[1]
        self.assertEqual(row["selected_records"], 0)
        self.assertIn("No record selected.", row["alerts"]["warning"])
        self.assertEqual(
            row["exported_records"],
            0,
            "CV-EXPORT-01: standalone BrainSense LFP has zero selected records "
            "but the snapshot still contains the deselected recording",
        )

    def test_restored_lfp_record_exports_control(self):
        row = self.lfp_rows()[2]
        self.assertEqual(row["selected_records"], 1)
        self.assertEqual(row["exported_records"], 1)

    def test_stacked_companion_lfp_omitted_default_and_adjacent_empty_selections(
        self,
    ):
        dt_a = "2025-02-10T09:05:00.000Z"
        dt_b = "2025-02-10T10:05:00.000Z"
        raw = {
            "BrainSenseTimeDomain": [
                {
                    "FirstPacketDateTime": dt_a,
                    "Channel": "ZERO_TWO_LEFT",
                    "SampleRateInHz": 250,
                    "TimeDomainData": [1.0, 2.0],
                }
            ],
            "BrainSenseLfp": [
                {"FirstPacketDateTime": dt_a, "Channel": "ZERO_TWO_LEFT"},
                {"FirstPacketDateTime": dt_b, "Channel": "ONE_THREE_RIGHT"},
            ],
            "GroupHistory": [{"SessionDate": dt_a}, {"SessionDate": dt_b}],
        }
        fields = {
            "BrainSense Streaming": "BrainSenseTimeDomain",
            "BrainSense LFP": "BrainSenseLfp",
            "Group History": "GroupHistory",
        }
        # 1. Stacked valid Streaming + explicitly empty standalone BrainSense LFP
        # preserves only the companion LFP for the selected Streaming record (dt_a).
        pruned_stacked = ClinicalReportExporter.build_pruned_dataset(
            raw,
            fields,
            {
                "selected_data": ["BrainSense Streaming", "BrainSense LFP"],
                "streaming": {
                    "BrainSense Streaming": {
                        "selection_state": "valid",
                        "selection_valid": True,
                        "selected_records": pd.DataFrame([{"Date Time": dt_a}]),
                        "selected_channels": ["0-2 Left"],
                    }
                },
                "brainsense_lfp": {
                    "selected_records": pd.DataFrame(),
                    "selection_state": "empty_records",
                    "selection_valid": False,
                },
                "brainsense_lfp_selected_records": pd.DataFrame(),
            },
        )
        self.assertEqual(len(pruned_stacked["BrainSenseTimeDomain"]), 1)
        self.assertEqual(
            [r["FirstPacketDateTime"] for r in pruned_stacked["BrainSenseLfp"]],
            [dt_a],
        )

        # 2. Stacked valid Streaming (dt_a) + valid standalone BrainSense LFP (dt_b)
        # unions companion LFP and independently selected LFP without duplicates.
        pruned_union = ClinicalReportExporter.build_pruned_dataset(
            raw,
            fields,
            {
                "selected_data": ["BrainSense Streaming", "BrainSense LFP"],
                "streaming": {
                    "BrainSense Streaming": {
                        "selection_state": "valid",
                        "selection_valid": True,
                        "selected_records": pd.DataFrame([{"Date Time": dt_a}]),
                        "selected_channels": ["0-2 Left"],
                    }
                },
                "brainsense_lfp": {
                    "selected_records": pd.DataFrame(
                        [
                            {"Date Time": dt_a, "Channel": "0-2 Left"},
                            {"Date Time": dt_b, "Channel": "1-3 Right"},
                        ]
                    ),
                    "selection_state": "valid",
                    "selection_valid": True,
                },
            },
        )
        self.assertEqual(
            [r["FirstPacketDateTime"] for r in pruned_union["BrainSenseLfp"]],
            [dt_a, dt_b],
        )

        # 3. Omitted/default selection compatibility keeps all records.
        pruned_default = ClinicalReportExporter.build_pruned_dataset(
            raw,
            fields,
            {"selected_data": ["BrainSense LFP", "Group History"]},
        )
        self.assertEqual(len(pruned_default["BrainSenseLfp"]), 2)
        self.assertEqual(len(pruned_default["GroupHistory"]), 2)

        # 4. Explicit empty Group History exports zero records.
        pruned_empty_gh = ClinicalReportExporter.build_pruned_dataset(
            raw,
            fields,
            {
                "selected_data": ["Group History"],
                "group_history": {
                    "selected_records": pd.DataFrame(),
                    "selection_state": "empty_records",
                    "selection_valid": False,
                },
            },
        )
        self.assertEqual(pruned_empty_gh["GroupHistory"], [])


def _produce_mcr_comparison_fixture(include_ring: bool) -> dict:
    """Produce real unmocked MCR hemisphere payload with or without ring pairs."""
    base = np.asarray(
        _synth_bipolar_record({"0-1": {"tones": [(20.0, 6.0)]}})["0-1-Left"][
            "TimeDomainData"
        ],
        dtype=np.float64,
    )
    amps = {
        "0": -0.46,
        "1A": -3.97,
        "1B": -0.31,
        "1C": -9.45,
        "2A": 2.93,
        "2B": -6.22,
        "2C": 6.11,
        "3": 19.17,
    }
    pots = {k: v * base for k, v in amps.items()}
    pots["1"] = (pots["1A"] + pots["1B"] + pots["1C"]) / 3.0
    pots["2"] = (pots["2A"] + pots["2B"] + pots["2C"]) / 3.0
    pairs = [
        ("1A", "1B"),
        ("1A", "1C"),
        ("1B", "1C"),
        ("2A", "2B"),
        ("2A", "2C"),
        ("2B", "2C"),
        ("1A", "2A"),
        ("1B", "2B"),
        ("1C", "2C"),
    ]
    if include_ring:
        pairs += [("0", "1"), ("1", "2"), ("2", "3"), ("0", "2"), ("1", "3")]
    rec: dict = {"key": "2026-06-01T10:00:00Z"}
    for a, b in pairs:
        rec[f"{a}-{b}-Left"] = {
            "TimeDomainData": (pots[a] - pots[b]).tolist(),
            "SampleRateInHz": 250.0,
            "FirstPacketDateTime": rec["key"],
        }
    return DataProcessor.prepare_monopolar_review_ranking(
        [rec],
        params={"feature_mode": "raw_beta", "method": "comparison"},
        raw_json=_lead_raw_json(left_model="B33005"),
    )["hemispheres"]["Left"]


def _render_mcr_algo_views(h: dict, name: str) -> dict:
    """Render actual MCR workbench HTML and decode its algoViews JSON config."""
    body = DataView._build_mcr_interactive_html_component(h, key_prefix=name)
    match = re.search(r"const algoViews\s*=\s*", body)
    assert match, (
        "Production component must expose its generated algorithm configuration"
    )
    cfg, _ = json.JSONDecoder().raw_decode(body[match.end() :])
    return cfg


class NoFabricatedComparisonRank(unittest.TestCase):
    """Regression suite for CV-MCR-01: no fabricated global ranks on comparison splits."""

    @classmethod
    def setUpClass(cls):
        cls.split = _produce_mcr_comparison_fixture(False)
        cls.split_cfg = _render_mcr_algo_views(cls.split, "mcr_split")
        cls.majority = _produce_mcr_comparison_fixture(True)
        cls.majority_cfg = _render_mcr_algo_views(cls.majority, "mcr_majority")

    def test_no_consensus_does_not_gain_global_ordinal_labels(self):
        h = self.split
        self.assertEqual(h["agreement"]["status"], "no_consensus")
        self.assertIsNone(h["agreement"]["agreed_contact"])
        self.assertIsNone(h["top1_contact"])
        self.assertIsNone(h["top2_contact"])
        self.assertTrue(all(r["rank"] is None for r in h["contact_rows"]))
        labels = {
            c: row["score_label"]
            for c, row in self.split_cfg["comparison"]["contacts"].items()
            if re.fullmatch(r"\d+(st|nd|rd|th)", row["score_label"])
        }
        self.assertEqual(
            labels,
            {},
            "CV-MCR-01: comparison UI invents global ordinal ranks although "
            "the real DSP output has no contact consensus and null ranks",
        )
        # Also verify ranks and rel_pct are None in no_consensus comparison mode
        for c, row in self.split_cfg["comparison"]["contacts"].items():
            self.assertIsNone(row["rank"], c)
            self.assertIsNone(row["rel_pct"], c)
            self.assertIsNone(
                re.fullmatch(r"\d+(st|nd|rd|th)\s+\S+", row["pill_label"]),
                f"{c} pill_label invented global ordinal: {row['pill_label']}",
            )
        self.assertEqual(
            self.split_cfg["comparison"]["contacts"]["2B"]["score_label"],
            "B: 1st",
        )
        self.assertEqual(
            self.split_cfg["comparison"]["contacts"]["2C"]["score_label"],
            "S: 1st",
        )

    def test_individual_method_ranks_remain_real(self):
        for method in ("behnke", "strelow"):
            self.assertEqual(
                {
                    c: row["rank"]
                    for c, row in self.split_cfg[method]["contacts"].items()
                },
                self.split["methods"][method]["ranks"],
            )
        self.assertEqual(
            self.split["methods"]["behnke"]["unique_top_contact"], "2B"
        )
        self.assertEqual(
            self.split["methods"]["strelow"]["unique_top_contact"], "2C"
        )

    def test_majority_keeps_agreed_contact(self):
        self.assertEqual(self.majority["agreement"]["status"], "majority")
        self.assertEqual(self.majority["agreement"]["agreed_contact"], "2C")
        self.assertEqual(
            self.majority_cfg["comparison"]["contacts"]["2C"]["score_label"],
            "1st",
        )
        self.assertEqual(
            self.majority_cfg["comparison"]["contacts"]["2C"]["rank"], 1
        )
        # Dissenting 2B and non-agreed contacts do not receive global 2nd..6th ordinals
        self.assertIsNone(
            self.majority_cfg["comparison"]["contacts"]["2B"]["rank"]
        )
        self.assertEqual(
            self.majority_cfg["comparison"]["contacts"]["2B"]["score_label"],
            "B: 1st",
        )

    def test_trilingual_no_consensus_and_agreed_rank2_contracts(self):
        prev_lang = get_ui_lang()
        try:
            for lang in ("en", "de", "zh"):
                set_ui_lang(lang)
                cfg_lang = _render_mcr_algo_views(
                    self.split, f"mcr_split_{lang}"
                )
                global_ords = {
                    c: row["score_label"]
                    for c, row in cfg_lang["comparison"]["contacts"].items()
                    if re.fullmatch(r"\d+(st|nd|rd|th)", row["score_label"])
                }
                self.assertEqual(global_ords, {})
        finally:
            set_ui_lang(prev_lang)

        # Unanimous with agreed_rank2 assigns 1st to top1 and 2nd to agreed top2 only
        h_r2 = copy.deepcopy(self.majority)
        h_r2["agreement"]["status"] = "unanimous"
        h_r2["agreement"]["agreed_contact"] = "1A"
        h_r2["top1_contact"] = "1A"
        h_r2["top2_contact"] = "1B"
        h_r2["top2_source"] = "agreed_rank2:behnke,strelow,busch"
        cfg_r2 = _render_mcr_algo_views(h_r2, "mcr_unanim_r2")
        self.assertEqual(
            cfg_r2["comparison"]["contacts"]["1A"]["score_label"], "1st"
        )
        self.assertEqual(cfg_r2["comparison"]["contacts"]["1A"]["rank"], 1)
        self.assertEqual(
            cfg_r2["comparison"]["contacts"]["1B"]["score_label"], "2nd"
        )
        self.assertEqual(cfg_r2["comparison"]["contacts"]["1B"]["rank"], 2)
        self.assertIsNone(cfg_r2["comparison"]["contacts"]["1C"]["rank"])


def _make_lfp_conservation_fixture(
    n: int,
    dt: str = "2025-02-10T09:05:00.000Z",
    channel: str = "ZERO_TWO_LEFT,ZERO_TWO_RIGHT",
    lfp_offset: int = 0,
) -> dict:
    """Create a synthetic patient JSON with an n-packet BrainSenseLfp record."""
    raw = _make_patient_json(
        "Synthetic", "Conservation", "SYNTHETIC-CONSERVATION"
    )
    raw.pop("BrainSenseTimeDomain", None)
    raw["BrainSenseLfp"] = [
        {
            "FirstPacketDateTime": dt,
            "Channel": channel,
            "SampleRateInHz": 2,
            "LfpData": [
                {
                    "TicksInMs": i * 500,
                    "Left": {"LFP": 100 + lfp_offset + i, "mA": 0.0},
                    "Right": {"LFP": 200 + lfp_offset + i, "mA": 0.0},
                }
                for i in range(n)
            ],
        }
    ]
    return raw


def _run_lfp_conservation_journey(sizes: list[int]) -> dict:
    """Run multi-file ingestion -> selection -> snapshot/reload conservation."""
    sim = UserJourneySimulator()
    sim.upload_files(
        [
            (f"synthetic_{i}.json", _make_lfp_conservation_fixture(n))
            for i, n in enumerate(sizes)
        ]
    )
    sim.run_step("upload")
    sim.set_widget("data_summary", ["BrainSense LFP"])
    sim.set_widget("_workspace_active_modality_pill", "BrainSense LFP")
    sim.run_step("LFP")
    sim.select_aggrid_rows(
        "BrainSense LFP_record_selection",
        list(range(len(sim.model.get_brainsense_lfp_records()))),
    )
    sim.run_step("select all LFP")
    model = sim.model
    ctx = sim.controller._export_context
    payload = json.loads(model.build_snapshot_export_bytes(ctx))
    out = payload["pruned_dataset"]["BrainSenseLfp"]
    merged = model.json_data["BrainSenseLfp"]
    reloaded = DataModel()
    reloaded.load_and_process_data(
        json.dumps(payload).encode(), "conservation_snapshot.json"
    )
    return {
        "input_sizes": sizes,
        "model_sizes": [len(x["LfpData"]) for x in merged],
        "selected_records": len(ctx["brainsense_lfp_selected_records"]),
        "exported_sizes": [len(x["LfpData"]) for x in out],
        "reload_sizes": [
            len(x["LfpData"]) for x in reloaded.json_data["BrainSenseLfp"]
        ],
        "model_ticks": sorted(
            {v["TicksInMs"] for x in merged for v in x["LfpData"]}
        ),
        "exported_ticks": sorted(
            {v["TicksInMs"] for x in out for v in x["LfpData"]}
        ),
    }


class LfpPayloadConservation(unittest.TestCase):
    """Regression suite for DA-EXPORT-01: standalone BrainSense LFP payload conservation."""

    def test_selected_short_and_long_same_origin_preserve_all_ticks(self):
        row = _run_lfp_conservation_journey([4, 10])
        self.assertEqual(row["model_sizes"], [4, 10])
        self.assertEqual(row["selected_records"], 2)
        self.assertEqual(
            row["exported_ticks"],
            row["model_ticks"],
            "Snapshot silently drops selected LFP samples sharing "
            "FirstPacketDateTime + Channel; de-duplication must not discard "
            "non-identical payloads",
        )
        self.assertEqual(row["exported_sizes"], [4, 10])
        self.assertEqual(row["reload_sizes"], [4, 10])

    def test_reverse_order_has_same_complete_sample_set(self):
        row = _run_lfp_conservation_journey([10, 4])
        self.assertEqual(row["exported_ticks"], row["model_ticks"])
        self.assertEqual(row["exported_sizes"], [10, 4])
        self.assertEqual(row["reload_sizes"], [10, 4])

    def test_true_duplicate_control(self):
        row = _run_lfp_conservation_journey([10, 10])
        self.assertEqual(row["exported_ticks"], row["model_ticks"])
        self.assertEqual(len(row["exported_sizes"]), 1)

    def test_same_length_differing_payloads_and_multi_channel_and_reload_cycles(
        self,
    ):
        # Case 4: Same-length differing payloads (10 and 10 with different LFP values)
        f1 = _make_lfp_conservation_fixture(10, lfp_offset=0)
        f2 = _make_lfp_conservation_fixture(10, lfp_offset=500)
        sim = UserJourneySimulator()
        sim.upload_files([("diff_a.json", f1), ("diff_b.json", f2)])
        sim.run_step("upload diff")
        sim.set_widget("data_summary", ["BrainSense LFP"])
        sim.set_widget("_workspace_active_modality_pill", "BrainSense LFP")
        sim.run_step("LFP diff")
        sim.select_aggrid_rows("BrainSense LFP_record_selection", [0, 1])
        sim.run_step("select both diff")
        self.assertEqual(
            [len(x["LfpData"]) for x in sim.model.json_data["BrainSenseLfp"]],
            [10, 10],
        )
        snap_bytes = sim.model.build_snapshot_export_bytes(
            sim.controller._export_context
        )
        snap_obj = json.loads(snap_bytes)
        self.assertEqual(
            [
                len(x["LfpData"])
                for x in snap_obj["pruned_dataset"]["BrainSenseLfp"]
            ],
            [10, 10],
        )

        # Case 5: Same timestamp, different channels
        f_ch1 = _make_lfp_conservation_fixture(6, channel="ZERO_TWO_LEFT")
        f_ch2 = _make_lfp_conservation_fixture(8, channel="ONE_THREE_RIGHT")
        sim_ch = UserJourneySimulator()
        sim_ch.upload_files([("ch1.json", f_ch1), ("ch2.json", f_ch2)])
        sim_ch.run_step("upload ch")
        sim_ch.set_widget("data_summary", ["BrainSense LFP"])
        sim_ch.set_widget("_workspace_active_modality_pill", "BrainSense LFP")
        sim_ch.run_step("LFP ch")
        sim_ch.select_aggrid_rows("BrainSense LFP_record_selection", [0, 1])
        sim_ch.run_step("select both ch")
        snap_ch = json.loads(
            sim_ch.model.build_snapshot_export_bytes(
                sim_ch.controller._export_context
            )
        )
        self.assertEqual(
            [
                len(x["LfpData"])
                for x in snap_ch["pruned_dataset"]["BrainSenseLfp"]
            ],
            [6, 8],
        )

        # Case 9: 4 snapshot reload -> re-export cycles preserve [4, 10] without loss or inflation
        sim_cyc = UserJourneySimulator()
        sim_cyc.upload_files(
            [
                ("c4.json", _make_lfp_conservation_fixture(4)),
                ("c10.json", _make_lfp_conservation_fixture(10)),
            ]
        )
        sim_cyc.run_step("upload cyc")
        sim_cyc.set_widget("data_summary", ["BrainSense LFP"])
        sim_cyc.set_widget("_workspace_active_modality_pill", "BrainSense LFP")
        sim_cyc.run_step("LFP cyc")
        sim_cyc.select_aggrid_rows("BrainSense LFP_record_selection", [0, 1])
        sim_cyc.run_step("select cyc")
        cur_model = sim_cyc.model
        cur_ctx = sim_cyc.controller._export_context
        for cyc in range(4):
            raw_snap = cur_model.build_snapshot_export_bytes(cur_ctx)
            parsed_snap = json.loads(raw_snap)
            self.assertEqual(
                [
                    len(x["LfpData"])
                    for x in parsed_snap["pruned_dataset"]["BrainSenseLfp"]
                ],
                [4, 10],
            )
            cur_model = DataModel()
            cur_model.load_and_process_data(raw_snap, f"cycle_{cyc}.json")
            self.assertTrue(cur_model.is_snapshot_mode)


class RedundantBranch(unittest.TestCase):
    """Regression suite for DA-STATIC-01: no identical if/else layout statements."""

    def test_stage1_layout_does_not_branch_to_identical_statements(self):
        import ast

        path = ROOT / "views" / "fooof_bursts_view.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        matches = []
        for n in ast.walk(tree):
            if (
                isinstance(n, ast.If)
                and n.orelse
                and ast.dump(ast.Module(n.body, []), include_attributes=False)
                == ast.dump(ast.Module(n.orelse, []), include_attributes=False)
            ):
                matches.append(n.lineno)
        self.assertEqual(
            matches,
            [],
            f"Identical if/else layout statements in {path.name}: "
            "unnecessary conditional and obsolete cur_spec computation",
        )


class CfcStepForwarding(unittest.TestCase):
    """Regression suite for DM019: DataModel.get_brainsense_cfc_data forwards step_sec."""

    def test_half_second_step_yields_seventeen_exact_windows(self):
        t = np.arange(2500) / 250.0
        y = (
            np.sin(2.0 * np.pi * 10.0 * t)
            + (1.0 + 0.7 * np.cos(2.0 * np.pi * 10.0 * t))
            * np.sin(2.0 * np.pi * 70.0 * t)
            + 0.01 * np.cos(2.0 * np.pi * 31.0 * t)
        )
        td = [
            {
                "key": "synthetic",
                "0-2-Left": {
                    "TimeDomainData": y,
                    "SampleRateInHz": 250.0,
                    "FirstPacketDateTime": "2026-01-01T12:00:00Z",
                },
            }
        ]
        m = DataModel()
        m.update_cfc_params(
            {
                "low_freq": (8, 12),
                "high_freq": (60, 85),
                "window_sec": 2.0,
                "step_sec": 0.5,
                "n_bins": 12,
                "interval": 0,
                "method": "pac",
            }
        )
        row = m.get_brainsense_cfc_data(td)[0]
        self.assertEqual(
            len(row["t"]),
            17,
            "Ten seconds / two-second windows / 0.5-second step must yield 17 windows, not 9",
        )
        self.assertEqual(row["step_sec"], 0.5)
        np.testing.assert_allclose(np.diff(row["t"]), 0.5, rtol=0, atol=1e-12)

        # Also verify 2D PAC n_bins forwarding (kills DM020)
        kw_2d = {
            "phase_range": (8, 12),
            "amp_range": (55, 85),
            "phase_step": 2.0,
            "amp_step": 10.0,
            "n_bins": 12,
            "n_surrogates": 7,
            "z_score_norm": False,
            "smooth_sigma": 0.0,
            "method": "pac",
        }
        m.update_pac_2d_params(kw_2d)
        got_2d = m.get_brainsense_2d_pac_data(td)
        exp_2d = DataProcessor.prepare_2d_pac_comodulogram(td, **kw_2d)
        np.testing.assert_allclose(
            got_2d["individual"][0]["pac_matrix"],
            exp_2d["individual"][0]["pac_matrix"],
            rtol=0,
            atol=1e-12,
        )

    def test_group_history_empty_selection_state_export(self):
        raw = _make_patient_json("Synthetic", "Group", "SYNTHETIC-GROUP")
        raw["GroupHistory"] = [
            {
                "SessionDate": "2025-01-01T12:00:00Z",
                "Groups": [
                    {
                        "GroupId": "GroupIdDef.GROUP_A",
                        "GroupName": "A",
                        "Active": True,
                        "ProgramSettings": {"RateInHertz": 130},
                    }
                ],
            }
        ]
        s = UserJourneySimulator()
        s.upload_files([("synthetic.json", raw)])
        s.run_step("load")
        s.set_widget("data_summary", ["Group History"])
        s.set_widget("_workspace_active_modality_pill", "Group History")
        s.run_step("group")
        for indices in ([0], [], [0]):
            s.select_aggrid_rows(
                "Group History_group_history_selection", indices
            )
            s.run_step("select " + str(indices))
            ctx = s.controller._export_context
            info = ctx.get("group_history", {})
            if not indices:
                self.assertEqual(info.get("selection_valid"), False)
                self.assertEqual(info.get("selection_state"), "empty_records")
                self.assertNotIn(
                    "Group History", ctx.get("precomputed_plot_data", {})
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
