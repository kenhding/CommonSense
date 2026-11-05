"""Comprehensive multi-band generalization, cycle-normalized burst, and 100%
module coverage verification suite for CommonSense.

Covers:
  1. General-purpose neurophysiological band presets (`BIOMARKER_BAND_SPECS`,
     zero disease labels in UI strings, `classify_oscillation_band`,
     `resolve_biomarker_band_spec`, `infer_default_band_code`).
  2. Cycle-normalized vs fixed-ms oscillatory burst quantification across
     Theta–Alpha (4–12 Hz), Beta (13–30 Hz), Finely-Tuned Gamma (60–90 Hz),
     and low-frequency (<3 Hz) corridor clamping.
  3. Generalized MCR `_recommend_percept_foi` across Dual-Beta (preserving
     Medtronic Compendium Low-Beta priority), Theta–Alpha, and Gamma bands,
     plus Model 3391 wide-span (24.0 mm) geometry metadata.
  4. Circadian 24-hour Day vs. Night LFP modulation (`day_night_modulation`).
  5. `SessionStateStore` zero-copy ECG & Stimulation cache round-trips and
     dataset fingerprint eviction.
  6. `entrypoint.py`, `main.py`, `tools/build_deployment.py`,
     `tools/benchmark_ecg_mcr_ensemble.py`, and 100% repository module
     coverage + zero hardcoded personal paths audit.
"""

import ast
import importlib
import io
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

CUR_DIR = os.path.dirname(os.path.abspath(__file__))
APP_DIR = os.path.dirname(CUR_DIR)
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from core.config import (
    BIOMARKER_BAND_LABELS,
    BIOMARKER_BAND_SPECS,
    MEDTRONIC_LEAD_SPECS,
    classify_oscillation_band,
    infer_default_band_code,
    resolve_biomarker_band_spec,
    resolve_lead_spec,
)
from core.report_exporter import ClinicalReportExporter
from core.session_store import (
    PatsWidgetConfig,
    SessionStateStore,
    StimArtifactWidgetConfig,
)
from controller import DataController
from dsp import fooof_analyzer
from model import DataModel
from processor import DataProcessor
from view import DataView
from views.streaming_view import _format_target_band_vrect_label


class TestMultibandAndFullCoverage(unittest.TestCase):
    """End-to-end tests for multi-band DSP, UI presets, and module audit."""

    def test_biomarker_band_presets_have_no_disease_labels(self):
        """UI band preset labels must remain 100% general-purpose."""
        forbidden = ("ocd", "dystonia", "parkinson", "epilepsy", "tremor")
        self.assertGreaterEqual(len(BIOMARKER_BAND_LABELS), 6)
        for code, spec in BIOMARKER_BAND_SPECS.items():
            lbl_low = spec.label.lower()
            short_low = spec.short_label.lower()
            for word in forbidden:
                self.assertNotIn(
                    word,
                    lbl_low,
                    f"Preset {code} label '{spec.label}' contains '{word}'",
                )
                self.assertNotIn(
                    word,
                    short_low,
                    f"Preset {code} short_label contains '{word}'",
                )
            resolved = resolve_biomarker_band_spec(spec.label)
            self.assertEqual(resolved.code, code)

    def test_classify_oscillation_band_and_default_inference(self):
        """Verify canonical frequency band classification and JSON inference."""
        self.assertIn("Delta", classify_oscillation_band(2.5))
        self.assertIn("Theta", classify_oscillation_band(6.0))
        self.assertIn("Alpha", classify_oscillation_band(10.0))
        self.assertIn("Low-Beta", classify_oscillation_band(16.5))
        self.assertIn("High-Beta", classify_oscillation_band(26.0))
        self.assertIn("Gamma", classify_oscillation_band(72.0))

        # Standard PD / STN -> beta_13_30
        pd_json = {
            "PatientInformation": {
                "Final": {"Diagnosis": "DiagnosisDef.ParkinsonsDisease"}
            },
            "LeadConfiguration": {
                "Final": [
                    {
                        "Model": "LeadModelDef.LEAD_B33005",
                        "LeadLocation": "LeadLocationDef.STN",
                    }
                ]
            },
        }
        self.assertEqual(infer_default_band_code(pd_json), "beta_13_30")

        # Dystonia GPi -> theta_alpha_4_12
        dys_json = {
            "PatientInformation": {
                "Final": {"Diagnosis": "DiagnosisDef.Dystonia"}
            },
            "LeadConfiguration": {
                "Final": [
                    {
                        "Model": "LeadModelDef.LEAD_B33015",
                        "LeadLocation": "LeadLocationDef.GPI",
                    }
                ]
            },
        }
        self.assertEqual(infer_default_band_code(dys_json), "theta_alpha_4_12")

        # Model 3391 / ALIC -> theta_alpha_4_12 even if Diagnosis omitted
        lead_3391_json = {
            "LeadConfiguration": {
                "Final": [
                    {
                        "Model": "LeadModelDef.LEAD_3391",
                        "LeadLocation": "LeadLocationDef.AIC",
                    }
                ]
            }
        }
        self.assertEqual(
            infer_default_band_code(lead_3391_json), "theta_alpha_4_12"
        )

        # Essential Tremor / VIM -> theta_4_8
        et_json = {
            "PatientInformation": {
                "Final": {"Diagnosis": "DiagnosisDef.EssentialTremor"}
            },
            "LeadConfiguration": {
                "Final": [
                    {
                        "Model": "LeadModelDef.LEAD_3387",
                        "LeadLocation": "LeadLocationDef.VIM",
                    }
                ]
            },
        }
        self.assertEqual(infer_default_band_code(et_json), "theta_4_8")
        self.assertEqual(infer_default_band_code({}), "beta_13_30")

    def test_cycle_normalized_bursts_across_theta_beta_and_gamma(self):
        """Cycle-normalized burst scaling adapts across 7, 20, and 75 Hz."""
        fs = 250.0
        dur_s = 24.0
        t = np.arange(int(fs * dur_s)) / fs
        rng = np.random.default_rng(42)

        # 1. Theta–Alpha (7.0 Hz) modulated burst train (2 cycles = 285.7 ms)
        mod_theta = np.where((np.sin(2 * np.pi * 0.25 * t) > 0.35), 4.5, 0.4)
        sig_theta = mod_theta * np.sin(2 * np.pi * 7.0 * t) + rng.normal(
            0.0, 0.35, t.size
        )
        res_theta = fooof_analyzer.quantify_beta_bursts_and_trends(
            sig_theta,
            fs=fs,
            f_range=(1.0, 40.0),
            beta_range=(4.0, 12.0),
            burst_duration_mode="cycles",
            min_burst_cycles=2.0,
            prolonged_burst_cycles=8.0,
        )
        self.assertTrue(res_theta["success"])
        self.assertAlmostEqual(res_theta["beta_peak"]["cf"], 7.0, delta=1.0)
        self.assertIn("Theta", res_theta["beta_peak"]["subband"])
        self.assertGreater(res_theta["effective_min_burst_ms"], 220.0)
        self.assertGreater(res_theta["effective_prolonged_burst_ms"], 900.0)
        self.assertGreater(res_theta["burst_stats"]["n_bursts"], 2)

        # 2. Exact 20.0 Hz manual CF -> cycles (2/8) matches fixed 100/400 ms
        mod_beta = np.where((np.sin(2 * np.pi * 0.5 * t) > 0.3), 4.0, 0.4)
        sig_beta = mod_beta * np.sin(2 * np.pi * 20.0 * t) + rng.normal(
            0.0, 0.35, t.size
        )
        res_cyc = fooof_analyzer.quantify_beta_bursts_and_trends(
            sig_beta,
            fs=fs,
            beta_range=(13.0, 30.0),
            manual_cf=20.0,
            burst_duration_mode="cycles",
            min_burst_cycles=2.0,
            prolonged_burst_cycles=8.0,
        )
        res_ms = fooof_analyzer.quantify_beta_bursts_and_trends(
            sig_beta,
            fs=fs,
            beta_range=(13.0, 30.0),
            manual_cf=20.0,
            burst_duration_mode="ms",
            min_burst_ms=100.0,
            prolonged_burst_ms=400.0,
        )
        self.assertAlmostEqual(res_cyc["effective_min_burst_ms"], 100.0)
        self.assertAlmostEqual(res_cyc["effective_prolonged_burst_ms"], 400.0)
        self.assertEqual(
            res_cyc["burst_stats"]["n_bursts"],
            res_ms["burst_stats"]["n_bursts"],
        )

        # 3. Finely-Tuned Gamma (75.0 Hz) auto-expands f_range beyond 40 Hz
        mod_gamma = np.where((np.sin(2 * np.pi * 0.8 * t) > 0.4), 3.8, 0.3)
        sig_gamma = mod_gamma * np.sin(2 * np.pi * 75.0 * t) + rng.normal(
            0.0, 0.3, t.size
        )
        res_gamma = fooof_analyzer.quantify_beta_bursts_and_trends(
            sig_gamma,
            fs=fs,
            f_range=(1.0, 40.0),
            beta_range=(60.0, 90.0),
            burst_duration_mode="cycles",
            min_burst_cycles=2.0,
            prolonged_burst_cycles=8.0,
        )
        self.assertTrue(res_gamma["success"])
        self.assertAlmostEqual(res_gamma["beta_peak"]["cf"], 75.0, delta=1.5)
        self.assertIn("Gamma", res_gamma["beta_peak"]["subband"])
        self.assertLess(res_gamma["effective_min_burst_ms"], 40.0)

        # 4. Low-Delta manual CF (2.0 Hz) safely clamps bandpass >= 0.5 Hz
        res_low = fooof_analyzer.quantify_beta_bursts_and_trends(
            sig_theta,
            fs=fs,
            beta_range=(1.0, 4.0),
            manual_cf=2.0,
            burst_duration_mode="ms",
        )
        self.assertTrue(res_low["success"])
        self.assertGreaterEqual(res_low["beta_peak"]["percept_band"][0], 0.5)

    def test_mcr_foi_recommender_multiband_and_lead_3391_geometry(self):
        """MCR FOI recommender preserves Dual-Beta and supports Theta/Gamma."""
        freqs = np.linspace(1.0, 100.0, 200)
        psd = 1.0 / (freqs**1.5)

        # Dual-Beta: Low-Beta (16.5 Hz) prioritized over High-Beta (27 Hz)
        peaks_dual = [
            {"cf": 16.5, "pw": 0.32, "bw": 3.0},
            {"cf": 27.0, "pw": 0.55, "bw": 4.0},
        ]
        foi_beta = DataProcessor.recommend_brainsense_foi_and_check_aliases(
            freqs, psd, peaks_list=peaks_dual, freq_band=(13.0, 30.0)
        )
        self.assertTrue(foi_beta["available"])
        self.assertEqual(foi_beta["phenotype"], "Dual-Beta")
        self.assertLess(foi_beta["recommended_foi_hz"], 20.0)

        # Theta–Alpha (4–12 Hz): selects 7.8 Hz peak
        peaks_theta = [
            {"cf": 7.8, "pw": 0.45, "bw": 2.5},
            {"cf": 22.0, "pw": 0.30, "bw": 3.5},
        ]
        foi_theta = DataProcessor.recommend_brainsense_foi_and_check_aliases(
            freqs, psd, peaks_list=peaks_theta, freq_band=(4.0, 12.0)
        )
        self.assertTrue(foi_theta["available"])
        self.assertAlmostEqual(foi_theta["recommended_foi_hz"], 7.81, delta=0.6)
        self.assertGreaterEqual(foi_theta["foi_band_low_hz"], 0.98)

        # Model 3391 wide-span geometry check
        spec_3391 = resolve_lead_spec("LeadModelDef.LEAD_3391")
        self.assertIsNotNone(spec_3391)
        self.assertEqual(spec_3391.contact_length_mm, 3.0)
        self.assertEqual(spec_3391.edge_spacing_mm, 4.0)
        self.assertEqual(spec_3391.active_span_mm, 24.0)
        self.assertFalse(spec_3391.percept_rc_compatible)
        self.assertEqual(MEDTRONIC_LEAD_SPECS["3391"].center_pitch_mm, 7.0)

    def test_circadian_day_night_modulation_and_session_store_caches(self):
        """Verify circadian day/night % delta and SessionStateStore caches."""
        # Build 48 hours of synthetic 10-min LFP samples (day=100, night=50)
        ts = pd.date_range("2025-05-01 00:00:00", periods=288, freq="10min")
        vals = [100.0 if 8 <= dt.hour < 20 else 50.0 for dt in ts]
        plot_data = [
            {
                "hemisphere": "Left",
                "timestamps": list(ts),
                "lfp": vals,
                "amplitude": [2.0] * len(ts),
            }
        ]
        circ = DataProcessor.prepare_circadian_actigraphy_heatmap(plot_data)
        self.assertTrue(circ.get("available"))
        left_c = circ["hemispheres"]["Left"]
        self.assertIn("day_night_modulation", left_c)
        dn = left_c["day_night_modulation"]
        self.assertAlmostEqual(dn["day_median"], 100.0, places=1)
        self.assertAlmostEqual(dn["night_median"], 50.0, places=1)
        self.assertAlmostEqual(dn["pct_delta"], 100.0, places=1)

        # SessionStateStore ECG & Stim zero-copy cache lifecycle
        backing: dict = {}
        store = SessionStateStore(backing)
        store.sync_dataset_fingerprint(("demo.json", 123))
        store.set_default_band_code("theta_alpha_4_12")
        self.assertEqual(store.get_default_band_code(), "theta_alpha_4_12")

        td_raw = [
            {
                "key": "R1",
                "0-2-Left": {
                    "TimeDomainData": [1.0, 2.0, 3.0, 4.0],
                    "SampleRateInHz": 250.0,
                },
            }
        ]
        store.set_ecg_cache(
            full_cache_key="ecg_k1",
            upstream_sig="up_1",
            cleaned_records=td_raw,
            diagnostics={"hr_bpm": 68.0},
            gate_summaries={"0-2-Left": "Detected"},
            settings_key="s_ecg",
        )
        hit_ecg = store.get_ecg_cache_if_valid("ecg_k1", upstream_sig="up_1")
        self.assertIsNotNone(hit_ecg)
        self.assertFalse(
            hit_ecg[0][0]["0-2-Left"]["TimeDomainData"].flags.writeable
        )
        self.assertIsNone(
            store.get_ecg_cache_if_valid("ecg_k1", upstream_sig="stale")
        )

        store.set_stim_cache(
            full_cache_key="stim_k1",
            upstream_sig="up_2",
            cleaned_records=td_raw,
            diagnostics={"f_stim": 130.0},
            settings_key="s_stim",
        )
        hit_stim = store.get_stim_cache_if_valid("stim_k1", upstream_sig="up_2")
        self.assertIsNotNone(hit_stim)
        self.assertEqual(hit_stim[1]["f_stim"], 130.0)

        # Dataset switch evicts heavy caches & resets default band code
        store.sync_dataset_fingerprint(("other.json", 456))
        self.assertIsNone(store.get_ecg_cache_if_valid("ecg_k1"))
        self.assertIsNone(store.get_stim_cache_if_valid("stim_k1"))
        self.assertEqual(store.get_default_band_code(), "beta_13_30")

    def test_report_exporter_multiband_badges(self):
        """ClinicalReportExporter must serialize multi-band & cycle badges."""
        ctx = {
            "streaming": {
                "BrainSense Streaming": {
                    "selected_additional_info": [
                        "Oscillatory Burst & FOOOF Peak Trends"
                    ],
                    "burst_params": {
                        "target_band": (4.0, 12.0),
                        "burst_duration_mode": "cycles",
                        "min_burst_cycles": 2.0,
                        "prolonged_burst_cycles": 8.0,
                        "f_range": (1.0, 40.0),
                        "max_n_peaks": 3,
                        "aperiodic_mode": "fixed",
                        "percentile_threshold": 75.0,
                        "window_sec": 4.0,
                        "step_sec": 1.0,
                    },
                }
            }
        }
        badges = dict(
            ClinicalReportExporter.build_section_readonly_config_badges(
                "BrainSense Streaming", ctx
            )
        )
        self.assertIn("FOOOF & Oscillatory Burst Settings", badges)
        self.assertIn(
            "(4.0, 12.0)", badges["FOOOF & Oscillatory Burst Settings"]
        )
        self.assertIn(
            "min_cycles=2.0", badges["FOOOF & Oscillatory Burst Settings"]
        )

    def test_entrypoint_main_and_100_percent_module_import_audit(self):
        """Exercise entrypoint, main, tools, and verify 100% module coverage."""
        orig_out, orig_err = sys.stdout, sys.stderr
        try:
            ep = importlib.import_module("entrypoint")
            buf = io.StringIO()
            flt = ep.CleanOutputFilter(buf)
            flt.write("Normal clinical server line\n")
            flt.write("Enter your email: promo\n")
            flt.flush()
            self.assertIn("Normal clinical server line", buf.getvalue())
            self.assertNotIn("Enter your email", buf.getvalue())
            port = ep.find_available_port(start_port=58501, max_attempts=5)
            self.assertGreaterEqual(port, 58501)
            with patch("builtins.print") as mock_print:
                ep.print_banner(port)
                self.assertGreater(mock_print.call_count, 3)
        finally:
            sys.stdout = orig_out
            sys.stderr = orig_err

        main_mod = importlib.import_module("main")
        with patch.object(main_mod, "DataController") as mock_ctrl:
            ctrl_inst = MagicMock()
            mock_ctrl.return_value = ctrl_inst
            main_mod.main()
            ctrl_inst.run.assert_called_once()

        # Verify model -> view -> processor multi-band round-trip
        fs = 250.0
        t = np.arange(int(fs * 12.0)) / fs
        sig = 3.0 * np.sin(2 * np.pi * 8.0 * t) + 0.2 * np.cos(
            2 * np.pi * 3 * t
        )
        td = [
            {
                "key": "M1",
                "0-2-Left": {
                    "TimeDomainData": sig.tolist(),
                    "SampleRateInHz": fs,
                },
            }
        ]
        with patch(
            "streamlit.session_state",
            {"mb_0_target_band_preset": "Theta–Alpha (4–12 Hz)"},
        ):
            v_params = DataView.extract_single_channel_burst_params(
                "mb_0", fallback_prefix="mb"
            )
        self.assertEqual(v_params["target_band"], (4.0, 12.0))
        model = DataModel()
        self.assertFalse(model.is_snapshot_mode)
        self.assertEqual(model.snapshot_meta, {})
        self.assertEqual(model.snapshot_ui_state, {})
        self.assertEqual(model.snapshot_aggrid_rows, {})
        self.assertEqual(model.snapshot_precomputed, {})
        out = model.get_brainsense_beta_burst_data(
            td, {**v_params, "channel_params": {0: v_params}}
        )
        self.assertEqual(len(out), 1)
        self.assertAlmostEqual(out[0]["beta_peak"]["cf"], 8.0, delta=1.0)

        # Verify Time-Frequency STFT & CWT multi-band peak extraction & labels
        spec_out = DataProcessor.prepare_brainsense_timedomain_spectrogram(
            td, target_band=(4.0, 12.0)
        )
        self.assertEqual(len(spec_out), 1)
        self.assertAlmostEqual(
            spec_out[0]["empirical_beta_peak_hz"], 8.0, delta=1.5
        )
        self.assertEqual(spec_out[0]["target_band_hz"], (4.0, 12.0))
        scalo_out = DataProcessor.prepare_brainsense_timedomain_scalogram(
            td, target_band=(4.0, 12.0)
        )
        self.assertEqual(len(scalo_out), 1)
        self.assertAlmostEqual(
            scalo_out[0]["empirical_beta_peak_hz"], 8.0, delta=1.5
        )
        self.assertEqual(scalo_out[0]["target_band_hz"], (4.0, 12.0))
        tf_prefix, tf_sub = DataView._format_empirical_band_peak_prefix(
            (4.0, 12.0), 8.0
        )
        self.assertIn("Theta–Alpha", tf_prefix)
        self.assertEqual(tf_sub, "Alpha")
        self.assertEqual(
            _format_target_band_vrect_label((60.0, 90.0)), "Gamma (60–90 Hz)"
        )
        self.assertEqual(DataView._band_short_label((4.0, 8.0)), "Theta")

        # Verify typed widget config serialization & controller band resolver
        pats_cfg = PatsWidgetConfig(apply_subtraction=True)
        stim_cfg = StimArtifactWidgetConfig(stim_freq_hz=145.0)
        self.assertTrue(pats_cfg.to_dict()["apply_subtraction"])
        self.assertEqual(stim_cfg.to_dict()["stim_freq_hz"], 145.0)
        ctrl = DataController(model, DataView())
        store_c = SessionStateStore({})
        store_c.set_default_band_code("gamma_60_90")
        with patch("streamlit.session_state", {}):
            self.assertEqual(
                ctrl._resolve_active_target_band("Stream", store_c),
                (60.0, 90.0),
            )

        # Exercise tools/build_deployment.py and benchmark_ecg_mcr_ensemble
        bd_mod = importlib.import_module("tools.build_deployment")
        bd_args = bd_mod.parse_args(["--check", "--sync-root"])
        self.assertTrue(bd_args.check and bd_args.sync_root)
        self.assertEqual(
            bd_mod.strip_internal_imports("from model import DataModel\nx = 1"),
            "\nx = 1",
        )
        self.assertTrue(
            os.path.exists(bd_mod.build_deployment_bundle(check_only=True))
        )
        bm_mod = importlib.import_module("tools.benchmark_ecg_mcr_ensemble")
        parsed_ch = bm_mod._parse_sensing_channel_config("ZERO_TWO_LEFT")
        self.assertTrue(parsed_ch and parsed_ch[0]["hemisphere"] == "Left")

        # Verify 100% of production Python modules parse, import cleanly,
        # have zero hardcoded user home paths, and zero dead methods/functions.
        app_root = Path(APP_DIR)
        prod_py_files = [
            p
            for p in sorted(app_root.rglob("*.py"))
            if "deployment" not in p.parts
            and ".pixi" not in p.parts
            and "unit_tests" not in p.parts
        ]
        test_py_files = sorted((app_root / "unit_tests").glob("*.py"))
        self.assertGreaterEqual(len(prod_py_files), 33)
        prod_trees: dict[str, ast.AST] = {}
        used_symbols: set[str] = set()
        for py_path in prod_py_files:
            src = py_path.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(py_path))
            rel_p = py_path.relative_to(app_root)
            prod_trees[str(rel_p)] = tree
            self.assertNotIn(
                "/" + "Users/",
                src,
                f"Hardcoded local user path found in {rel_p}",
            )
            rel_mod = (
                py_path.relative_to(app_root)
                .with_suffix("")
                .as_posix()
                .replace("/", ".")
            )
            if rel_mod.endswith(".__init__"):
                rel_mod = rel_mod[: -len(".__init__")]
            orig_o, orig_e = sys.stdout, sys.stderr
            try:
                imported = importlib.import_module(rel_mod)
                self.assertIsNotNone(imported)
            finally:
                sys.stdout, sys.stderr = orig_o, orig_e

        for tp in list(prod_py_files) + test_py_files:
            t_ast = ast.parse(tp.read_text(encoding="utf-8"))
            for node in ast.walk(t_ast):
                if isinstance(node, ast.Attribute):
                    used_symbols.add(node.attr)
                elif isinstance(node, ast.Name) and isinstance(
                    node.ctx, ast.Load
                ):
                    used_symbols.add(node.id)

        for rel_name, tree in prod_trees.items():
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef):
                    for item in node.body:
                        if isinstance(
                            item, (ast.FunctionDef, ast.AsyncFunctionDef)
                        ) and not item.name.startswith("__"):
                            self.assertIn(
                                item.name,
                                used_symbols,
                                f"Unreferenced method {node.name}.{item.name} "
                                f"in {rel_name}",
                            )

    def test_extended_channel_tokens_rollover_circadian_and_toself_bands(self):
        """Verify 16-contact tokens, 2 Hz sentinel rollover, circadian scoping, and segmented bands."""
        import plotly.graph_objects as go

        # Extended 16-contact Percept token replacement (FOURTEEN != 4TEEN)
        self.assertEqual(
            DataProcessor.transform_channel("TWELVE_FOURTEEN_RIGHT"),
            "12-14-RIGHT",
        )
        self.assertEqual(
            DataProcessor.transform_channel("THIRTEEN_FIFTEEN_RIGHT"),
            "13-15-RIGHT",
        )
        self.assertEqual(
            DataProcessor.transform_channel("FOURTEEN_FIFTEEN_RIGHT"),
            "14-15-RIGHT",
        )

        # 2 Hz BrainSenseLfp 0xFFFFFFFF sentinel + 3,276,800 ms rollover
        lfp_filtered = {
            "2025-01-10T10:00:00Z": {
                "SampleRateInHz": 2.0,
                "LfpData": [
                    {
                        "TicksInMs": 3276300,
                        "Left": {"LFP": 120.0, "mA": 1.5},
                        "Right": {"LFP": 4294967295, "mA": 1.8},
                    },
                    {
                        "TicksInMs": 0,
                        "Left": {"LFP": 4294967295, "mA": 1.6},
                        "Right": {"LFP": 95.0, "mA": 1.8},
                    },
                    {
                        "TicksInMs": 1000,
                        "Left": {"LFP": 130.0, "mA": 1.7},
                        "Right": {"LFP": 105.0, "mA": 1.8},
                    },
                ],
            }
        }
        lfp_ready = DataProcessor.prepare_brainsense_lfp_plot_data(
            lfp_filtered, reset_time=True
        )
        self.assertEqual(len(lfp_ready), 1)
        self.assertEqual(lfp_ready[0]["Left_LFP"], [120.0, None, 130.0])
        self.assertEqual(lfp_ready[0]["Right_LFP"], [None, 95.0, 105.0])
        self.assertEqual(lfp_ready[0]["TicksInSec"], [0.0, 0.5, 1.5])
        self.assertNotIn("StatusBytes", lfp_ready[0])

        # Scope-filtered circadian Day/Night modulation + sentinel exclusion
        multi_visit_tl = [
            {
                "Hemisphere": "Left",
                "Channel": "0-2",
                "MonitorFrequencyHz": 18.55,
                "MonitorBandLabel": "Sense 0–2 · 18.55 Hz",
                "DateTime": [
                    "2025-01-10T02:00:00Z",
                    "2025-01-10T12:00:00Z",
                    "2025-01-10T14:00:00Z",
                    "2025-06-15T02:00:00Z",
                    "2025-06-15T12:00:00Z",
                ],
                "LFP": [100.0, 120.0, 4294967295.0, 100.0, 300.0],
                "Amplitude": [1.5, 1.5, 1.5, 2.0, 2.0],
            }
        ]
        circ_ep1 = DataProcessor.prepare_circadian_actigraphy_heatmap(
            multi_visit_tl, allowed_dates=["2025-01-10"]
        )
        circ_ep2 = DataProcessor.prepare_circadian_actigraphy_heatmap(
            multi_visit_tl, allowed_dates=["2025-06-15"]
        )
        self.assertAlmostEqual(
            circ_ep1["hemispheres"]["Left"]["day_median"], 120.0
        )
        self.assertAlmostEqual(
            circ_ep1["hemispheres"]["Left"]["pct_delta"], 20.0
        )
        self.assertAlmostEqual(
            circ_ep2["hemispheres"]["Left"]["day_median"], 300.0
        )
        self.assertAlmostEqual(
            circ_ep2["hemispheres"]["Left"]["pct_delta"], 200.0
        )

        # Segmented fill='toself' splits cleanly at None/NaN gaps
        fig_seg = go.Figure()
        DataView._add_segmented_toself_band(
            fig_seg,
            x_vals=["00:00", "01:00", "02:00", "03:00", "04:00"],
            upper_vals=[12.0, 14.0, np.nan, 18.0, 20.0],
            lower_vals=[8.0, 10.0, np.nan, 14.0, 16.0],
            fillcolor="rgba(11, 87, 208, 0.18)",
            name="Left LFP Band",
        )
        self.assertEqual(len(fig_seg.data), 2)
        for tr_item in fig_seg.data:
            self.assertEqual(len(tr_item.x), 4)
            self.assertTrue(all(np.isfinite(v) for v in tr_item.y))

    def test_cfc_all_methods_decimation_and_sidebar_remove(self):
        """Verify PAC/PPC/AAC 2D+time heatmaps, decimation, and sidebar controls."""
        rng = np.random.default_rng(7)
        fs = 250.0
        n_pts = int(20 * fs)
        t_vec = np.arange(n_pts) / fs
        sig = (
            1.6 * np.sin(2.0 * np.pi * 15.0 * t_vec)
            + (1.0 + 0.6 * np.cos(2.0 * np.pi * 15.0 * t_vec))
            * np.sin(2.0 * np.pi * 74.0 * t_vec)
            + 0.25 * rng.standard_normal(n_pts)
        )
        td_rec = [
            {
                "key": "2025-04-15 10:05:00 | Rec #1",
                "1-3-Left": {"TimeDomainData": sig, "SampleRateInHz": fs},
            }
        ]

        # 1. Both 2D Comodulogram and Phase-Time CFC work for PAC, PPC, and AAC
        dv = DataView()
        rendered_figs: list = []
        for m_code in ("pac", "ppc", "aac"):
            rendered_figs.clear()
            res_2d = DataProcessor.prepare_2d_pac_comodulogram(
                td_rec, n_surrogates=10, method=m_code
            )
            self.assertEqual(len(res_2d["individual"]), 1)
            item_2d = res_2d["individual"][0]
            self.assertEqual(item_2d["method"], m_code)
            self.assertEqual(item_2d["pac_matrix"].ndim, 2)
            self.assertEqual(len(item_2d["peak_phase_dist"]), 18)

            res_tr = DataProcessor.prepare_brainsense_timedomain_cfc(
                td_rec,
                low_freq=(13.0, 20.0),
                high_freq=(60.0, 90.0),
                method=m_code,
                window_sec=4.0,
                step_sec=1.0,
            )
            self.assertEqual(len(res_tr), 1)
            self.assertEqual(res_tr[0]["cfc"].ndim, 2)

            with patch(
                "views.pac_cfc_view.st.plotly_chart",
                side_effect=lambda fig, *a, **k: rendered_figs.append(fig),
            ):
                dv.display_2d_pac_comodulogram(res_2d, {"method": m_code})
                dv.display_cfc_heatmap(res_tr, {"method": m_code})
            self.assertGreaterEqual(len(rendered_figs), 2)
            # Phase-time figure must have >=2 traces (2D Heatmap + trajectory)
            self.assertGreaterEqual(len(rendered_figs[-1].data), 2)
            fig_json = rendered_figs[0].to_json()
            for cryptic in ("f_P*", "f_A*", "MI_z"):
                self.assertNotIn(cryptic, fig_json)
            if m_code == "aac":
                card1b_x = str(rendered_figs[1].layout.xaxis.title.text or "")
                tr_row1_y = str(rendered_figs[-1].layout.yaxis.title.text or "")
                self.assertIn("Percentile", card1b_x)
                self.assertNotIn("Phase", card1b_x)
                self.assertIn("Percentile", tr_row1_y)
                self.assertNotIn("Phase", tr_row1_y)
            elif m_code == "ppc":
                self.assertAlmostEqual(
                    float(np.sum(item_2d["peak_phase_dist"])), 1.0, places=4
                )
                self.assertIn(
                    "Δφ", str(rendered_figs[1].layout.xaxis.title.text or "")
                )
                self.assertIn(
                    "Δφ", str(rendered_figs[-1].layout.yaxis.title.text or "")
                )

        # 1b. Channel tab date tooltip registration & single-channel FOOOF tab
        short_lbl = dv._format_channel_tab_label(
            "2025-04-15T10:05:00.000Z|Rec #1",
            "1-3-Left",
            "Recording 1",
        )
        self.assertEqual(short_lbl, "Rec 1 · 1-3-Left")
        self.assertEqual(
            dv._RECENT_TAB_DATES.get(short_lbl),
            "2025-04-15 10:05:00",
        )
        with patch(
            "views.fooof_bursts_view.st.segmented_control", return_value=0
        ) as mock_seg:
            chosen = dv._resolve_fooof_active_channel_idx(
                [short_lbl], "unit_single_fooof"
            )
            self.assertEqual(chosen, 0)
            self.assertTrue(mock_seg.called)

        # 2. Peak- and NaN-gap-preserving waveform decimation
        t_long = np.arange(90_000, dtype=float) / fs
        y_long = np.sin(2.0 * np.pi * 18.0 * t_long)
        y_long[12_345] = 42.5
        y_long[54_321] = -39.25
        y_long[30_000:30_250] = np.nan
        tx_d, ty_d = DataView._decimate_waveform_minmax(
            t_long, y_long, max_points=5000
        )
        self.assertEqual(len(tx_d), 5000)
        self.assertTrue(np.any(~np.isfinite(ty_d)))
        self.assertAlmostEqual(float(np.nanmax(ty_d)), 42.5, places=2)
        self.assertAlmostEqual(float(np.nanmin(ty_d)), -39.25, places=2)

        # 3. Unified FOOOF/Burst display title in exporter
        from core.report_exporter import _BURST_INFO_LABELS

        self.assertIn(
            "Aperiodic (1/f) Peak Fit & Oscillatory Burst Quantification",
            _BURST_INFO_LABELS,
        )


if __name__ == "__main__":
    unittest.main()
