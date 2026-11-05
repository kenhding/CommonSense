import copy
import importlib.util
import json
import os
import sys
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

# Ensure import paths resolve
cur_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(cur_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from controller import DataController
from model import DataModel
from processor import DataProcessor
from view import DataView

# Dynamically import deployment/dbs-json/main.py to verify 100% deployment
# parity
main_path = os.path.join(parent_dir, "deployment", "dbs-json", "main.py")
spec = importlib.util.spec_from_file_location("deployment_main", main_path)
deployment_main = importlib.util.module_from_spec(spec)
sys.modules["deployment_main"] = deployment_main
spec.loader.exec_module(deployment_main)


class TestEcgPipelineExecution(unittest.TestCase):
    """
    Exhaustive tests for ECG removal pipeline execution, order dependencies,
    spectral verification (Welch PSD before vs after), cache invalidation,
    and strict parity between modular code and deployment/dbs-json/main.py.
    """

    def setUp(self):
        self.fs = 250.0
        n_samples = int(self.fs * 4.0)  # 4 seconds
        t = np.arange(n_samples) / self.fs

        # Synthetic LFP (20 Hz beta) + periodic cardiac spikes (1.2 Hz ~ 72 bpm)
        lfp = np.sin(2 * np.pi * 20.0 * t) + 0.2 * np.random.randn(n_samples)
        ecg_spikes = np.zeros(n_samples)
        qrs_indices = [
            int(i * self.fs * 0.8)
            for i in range(1, 5)
            if int(i * self.fs * 0.8) < n_samples
        ]
        for idx in qrs_indices:
            ecg_spikes[idx : idx + 5] = 5.0

        self.raw_signal = (lfp + ecg_spikes).tolist()
        self.td_data = [
            {
                "key": "TestRec_2026",
                "Left": {
                    "TimeDomainData": list(self.raw_signal),
                    "SampleRateInHz": self.fs,
                },
                "Right": {
                    "TimeDomainData": list(self.raw_signal),
                    "SampleRateInHz": self.fs,
                },
            }
        ]

    def test_apply_pats_ecg_removal_diagnostics_structure(self):
        """Verify that apply_pats_ecg_removal outputs all required intermediate
        fields.
        """
        res = DataProcessor.apply_pats_ecg_removal(
            self.td_data, {"fast_mode": True}
        )
        self.assertIn("timedomain_data", res)
        self.assertIn("gate_summaries", res)
        self.assertIn("diagnostics", res)

        for ch in ["Left", "Right"]:
            ch_key = f"TestRec_2026|{ch}"
            self.assertIn(ch_key, res["diagnostics"])
            diag = res["diagnostics"][ch_key]

            required_keys = [
                "raw_signal",
                "clean_signal",
                "ecg_artifact",
                "r_peaks",
                "heart_rate_bpm",
                "autocorr_max",
                "rr_cv_percent",
                "kurtosis",
                "gate_passed",
                "fs",
            ]
            for k in required_keys:
                self.assertIn(k, diag, f"Missing diagnostic key: {k}")

            self.assertEqual(len(diag["raw_signal"]), len(diag["clean_signal"]))
            self.assertEqual(
                len(diag["clean_signal"]), len(diag["ecg_artifact"])
            )

    @patch("streamlit.container")
    @patch("streamlit.plotly_chart")
    @patch("streamlit.radio", return_value="Apply PATS ECG Subtraction")
    @patch("streamlit.tabs")
    def test_display_ecg_removal_execution_no_name_error_view(
        self, mock_tabs, mock_radio, mock_chart, mock_container
    ):
        """Verify that DataView.display_ecg_removal in view.py executes without
        NameError (such as scipy or scipy.signal.welch) across all diagnostic
        tabs.
        """
        tab1_mock = MagicMock()
        tab2_mock = MagicMock()
        tab3_mock = MagicMock()
        mock_tabs.return_value = [tab1_mock, tab2_mock, tab3_mock]
        view = DataView()

        res = DataProcessor.apply_pats_ecg_removal(
            self.td_data, {"fast_mode": True}
        )
        diagnostics = res["diagnostics"]
        gate_summaries = res["gate_summaries"]

        pats_params = view.display_ecg_removal(
            "test_field", diagnostics=diagnostics, gate_summaries=gate_summaries
        )

        self.assertIsInstance(pats_params, dict)
        self.assertTrue(pats_params["apply_subtraction"])
        self.assertIn("fp1", pats_params)
        self.assertIn("fp2", pats_params)
        self.assertIn("refractory_sec", pats_params)
        self.assertGreaterEqual(mock_chart.call_count, 3)

    @patch("streamlit.container")
    @patch("streamlit.plotly_chart")
    @patch("streamlit.radio", return_value="Apply PATS ECG Subtraction")
    @patch("streamlit.tabs")
    def test_display_ecg_removal_execution_no_name_error_deployment_main(
        self, mock_tabs, mock_radio, mock_chart, mock_container
    ):
        """
        Verify that deployment/dbs-json/main.py DataView.display_ecg_removal
        executes without NameError (verifying parity with view.py).
        """
        tab1_mock = MagicMock()
        tab2_mock = MagicMock()
        tab3_mock = MagicMock()
        mock_tabs.return_value = [tab1_mock, tab2_mock, tab3_mock]
        view = deployment_main.DataView()

        res = deployment_main.DataProcessor.apply_pats_ecg_removal(
            self.td_data, {"fast_mode": True}
        )
        diagnostics = res["diagnostics"]
        gate_summaries = res["gate_summaries"]

        pats_params = view.display_ecg_removal(
            "test_field", diagnostics=diagnostics, gate_summaries=gate_summaries
        )

        self.assertIsInstance(pats_params, dict)
        self.assertTrue(pats_params["apply_subtraction"])
        self.assertGreaterEqual(mock_chart.call_count, 3)

    def test_pipeline_execution_order_consistency(self):
        """
        Verify that applying both ECG Removal and Bandpass in either sequence
        produces valid finite floating point outputs in DataModel.
        """
        model = DataModel()

        # Order 1: ECG Removal then Bandpass
        ecg_first = model.apply_pats_ecg_removal(
            self.td_data, {"apply_subtraction": True, "fast_mode": True}
        )
        bp_after = model.get_bandpass_filtered_timedomain_data(
            ecg_first["timedomain_data"],
            {"low_freq": 5.0, "high_freq": 45.0, "filter_order": 4},
        )
        data_1 = np.array(bp_after[0]["Left"]["TimeDomainData"])
        self.assertTrue(np.all(np.isfinite(data_1)))

        # Order 2: Bandpass then ECG Removal
        bp_first = model.get_bandpass_filtered_timedomain_data(
            self.td_data,
            {"low_freq": 5.0, "high_freq": 45.0, "filter_order": 4},
        )
        ecg_after = model.apply_pats_ecg_removal(
            bp_first, {"apply_subtraction": True, "fast_mode": True}
        )
        data_2 = np.array(
            ecg_after["timedomain_data"][0]["Left"]["TimeDomainData"]
        )
        self.assertTrue(np.all(np.isfinite(data_2)))

    @patch("streamlit.session_state", new_callable=dict)
    @patch("streamlit.multiselect")
    @patch("streamlit.radio", return_value="Apply PATS ECG Subtraction")
    @patch("streamlit.plotly_chart")
    @patch("streamlit.tabs")
    @patch("streamlit.container")
    def test_controller_streaming_pipeline_all_execution_orders(
        self,
        mock_container,
        mock_tabs,
        mock_chart,
        mock_radio,
        mock_multiselect,
        mock_session_state,
    ):
        """
        Verify that DataController._handle_streaming_data executes correctly
        under all possible filter execution orders and combinations:
        - ECG Removal then Bandpass Filter
        - Bandpass Filter then ECG Removal
        - ECG Removal only
        - Bandpass Filter only
        - Empty pipeline
        """
        tab1_mock = MagicMock()
        tab2_mock = MagicMock()
        mock_tabs.return_value = [tab1_mock, tab2_mock]

        model = DataModel()
        view = DataView()
        controller = DataController(model, view)

        # Mock model.get_data to return test timedomain data
        controller._model.get_data = MagicMock(
            return_value=copy.deepcopy(self.td_data)
        )
        # Mock view controls
        controller._view.display_table_filter = MagicMock(
            return_value=MagicMock(empty=False)
        )
        controller._view.display_outlier_removal = MagicMock(return_value=1.5)
        controller._view.display_bandpass_filter = MagicMock(
            return_value={
                "low_freq": 13.0,
                "high_freq": 30.0,
                "filter_order": 4,
            }
        )
        controller._view.display_brainsense_streaming = MagicMock()

        orders_to_test = [
            ["ECG Removal", "Bandpass Filter"],
            ["Bandpass Filter", "ECG Removal"],
            ["ECG Removal"],
            ["Bandpass Filter"],
            [],
        ]

        for order in orders_to_test:
            mock_session_state.clear()
            controller._view.display_data_selection = MagicMock(
                side_effect=[
                    order,  # "Select Further Denoising Pipeline"
                    [],  # "View Additional Information"
                ]
            )

            # Must run to completion without any NameError or KeyError
            controller._handle_streaming_data("TestDisplay", MagicMock())
            self.assertTrue(
                controller._view.display_brainsense_streaming.called
            )

    @patch("streamlit.session_state", new_callable=dict)
    @patch("streamlit.multiselect")
    @patch("streamlit.radio", return_value="Apply PATS ECG Subtraction")
    @patch("streamlit.plotly_chart")
    @patch("streamlit.tabs")
    @patch("streamlit.container")
    def test_controller_dynamic_order_switching_cache_invalidation(
        self,
        mock_container,
        mock_tabs,
        mock_chart,
        mock_radio,
        mock_multiselect,
        mock_session_state,
    ):
        """Verify that switching the filter order from [ECG -> Bandpass] to
        [Bandpass -> ECG] changes the upstream signature and produces distinct
        cache keys, preventing stale data reuse.
        """
        tab1_mock = MagicMock()
        tab2_mock = MagicMock()
        mock_tabs.return_value = [tab1_mock, tab2_mock]

        model = DataModel()
        view = DataView()
        controller = DataController(model, view)
        controller._model.get_data = MagicMock(
            return_value=copy.deepcopy(self.td_data)
        )
        controller._view.display_table_filter = MagicMock(
            return_value=MagicMock(empty=False)
        )
        controller._view.display_outlier_removal = MagicMock(return_value=1.5)
        controller._view.display_bandpass_filter = MagicMock(
            return_value={
                "low_freq": 13.0,
                "high_freq": 30.0,
                "filter_order": 4,
            }
        )
        controller._view.display_brainsense_streaming = MagicMock()

        # Run Order 1: ECG Removal first, then Bandpass
        controller._view.display_data_selection = MagicMock(
            side_effect=[["ECG Removal", "Bandpass Filter"], []]
        )
        controller._handle_streaming_data("TestDisplay", MagicMock())
        sig_order1 = mock_session_state.get("ecg_upstream_sig")
        cache_key_order1 = mock_session_state.get("ecg_full_cache_key")
        self.assertIsNotNone(sig_order1)
        self.assertTrue("order0" in sig_order1)

        # Run Order 2: Bandpass first, then ECG Removal
        controller._view.display_data_selection = MagicMock(
            side_effect=[["Bandpass Filter", "ECG Removal"], []]
        )
        controller._handle_streaming_data("TestDisplay", MagicMock())
        sig_order2 = mock_session_state.get("ecg_upstream_sig")
        cache_key_order2 = mock_session_state.get("ecg_full_cache_key")
        self.assertIsNotNone(sig_order2)
        self.assertTrue("order1" in sig_order2)

        # The signatures and cache keys MUST be strictly different
        self.assertNotEqual(sig_order1, sig_order2)
        self.assertNotEqual(cache_key_order1, cache_key_order2)

    @patch("streamlit.session_state", new_callable=dict)
    def test_clear_ecg_removal_cache_clears_all_diagnostic_keys(
        self, mock_session_state
    ):
        """Verify SessionStateStore.clear_ecg_cache removes all ECG keys."""
        from core.session_store import SessionStateStore

        keys_to_populate = [
            "ecg_removed_data_latest",
            "ecg_removal_settings_key",
            "ecg_full_cache_key",
            "ecg_upstream_sig",
            "ecg_diagnostics_latest",
            "ecg_gate_summaries",
        ]
        for k in keys_to_populate:
            mock_session_state[k] = "dummy_value"

        SessionStateStore(mock_session_state).clear_ecg_cache()
        for k in keys_to_populate:
            self.assertNotIn(
                k, mock_session_state, f"Key {k} should have been cleared"
            )

    def test_template_modes_and_gain_execution(self):
        """Verify that bounded, continuous, and aggressive template modes execute cleanly with template_gain."""
        from pats import run_pats

        # 1. Direct run_pats execution across all 3 modes with non-trivial
        # cardiac peaks
        sig = np.sin(np.linspace(0, 20 * np.pi, 1000))
        peaks = np.array([200, 450, 700])
        for p in peaks:
            sig[p - 5 : p + 6] += 5.0

        mode_results = {}
        for mode in ["continuous", "bounded", "aggressive"]:
            res = run_pats(
                sig, peaks, fs=250.0, template_mode=mode, template_gain=1.15
            )
            self.assertEqual(len(res["clean_signal"]), len(sig))
            self.assertEqual(len(res["ecg_estimate"]), len(sig))
            self.assertFalse(np.any(np.isnan(res["clean_signal"])))
            mode_results[mode] = res["clean_signal"]

        # Verify that all 3 modes produce distinct, specialized mathematical
        # results
        self.assertFalse(
            np.allclose(mode_results["continuous"], mode_results["bounded"])
        )
        self.assertFalse(
            np.allclose(mode_results["continuous"], mode_results["aggressive"])
        )
        self.assertFalse(
            np.allclose(mode_results["bounded"], mode_results["aggressive"])
        )

        # 2. Pipeline integration via DataProcessor.apply_pats_ecg_removal
        res_pipe = DataProcessor.apply_pats_ecg_removal(
            self.td_data,
            {
                "apply_subtraction": True,
                "fast_mode": True,
                "template_mode": "aggressive",
                "template_gain": 1.10,
            },
        )
        self.assertIn("diagnostics", res_pipe)
        self.assertIn("timedomain_data", res_pipe)

    def test_demo_json_bilateral_streaming_channels(self):
        """Verify that demo.json contains bilateral Left & Right channels in
        BrainSenseTimeDomain.
        """
        demo_path = os.path.join(
            os.path.dirname(__file__), "..", "demo_data", "demo.json"
        )
        self.assertTrue(
            os.path.exists(demo_path), f"demo.json not found at {demo_path}"
        )
        with open(demo_path, "r") as f:
            demo_json = json.load(f)

        model = DataModel()
        model._json_data = demo_json
        records_df = model.get_brainsense_timedomain_records()
        self.assertFalse(records_df.empty)
        # Verify both 0-3-LEFT and 0-3-RIGHT are present in the Channel column
        first_row_channels = records_df.iloc[0]["Channel"]
        self.assertIn("0-3-LEFT", first_row_channels)
        self.assertIn("0-3-RIGHT", first_row_channels)

        # Verify get_data extracts both Left and Right channels for the record
        sel_rec = records_df.iloc[[0]]
        td_data = model.get_data(
            "BrainSense Streaming",
            selected_records=sel_rec,
            outlier_threshold=None,
            bandpass_filter={},
        )
        self.assertEqual(len(td_data), 1)
        rec_channels = [k for k in td_data[0].keys() if k != "key"]
        self.assertIn("0-3-Left", rec_channels)
        self.assertIn("0-3-Right", rec_channels)

    def test_scalogram_frequency_coverage_and_ascending(self):
        """Verify that prepare_brainsense_timedomain_scalogram covers cardiac 1-100 Hz with high resolution (~0.5 Hz) and ascending frequencies."""
        scalogram_results = (
            DataProcessor.prepare_brainsense_timedomain_scalogram(self.td_data)
        )
        self.assertTrue(len(scalogram_results) > 0)
        for res in scalogram_results:
            freqs = res["f"]
            self.assertGreaterEqual(len(freqs), 180)
            # Must have >= 85 bins in the 1-45 Hz physiological band
            vis_bins = np.sum((freqs >= 1.0) & (freqs <= 45.0))
            self.assertGreaterEqual(int(vis_bins), 85)
            # Must cover from <= 2.0 Hz (cardiac fundamental) to >= 90.0 Hz
            self.assertLessEqual(float(np.min(freqs)), 2.0)
            self.assertGreaterEqual(float(np.max(freqs)), 90.0)
            # Must be in ascending order
            self.assertTrue(bool(np.all(np.diff(freqs) > 0)))
            # Scalogram magnitude must be non-negative
            self.assertTrue(bool(np.all(res["Sxx"] >= 0)))

    def test_spectrogram_high_temporal_resolution_and_bounds(self):
        """Verify that prepare_brainsense_timedomain_spectrogram uses zero-padded STFT (>=88 bins in 1-45 Hz), high overlap, and defensive bounds."""
        spect_res = DataProcessor.prepare_brainsense_timedomain_spectrogram(
            self.td_data, nperseg=256, noverlap=None
        )
        self.assertTrue(len(spect_res) > 0)
        for res in spect_res:
            self.assertIn("f", res)
            self.assertIn("t", res)
            self.assertIn("Sxx", res)
            self.assertGreater(len(res["t"]), 5)
            freqs = res["f"]
            vis_bins = np.sum((freqs >= 1.0) & (freqs <= 45.0))
            self.assertGreaterEqual(int(vis_bins), 88)

        import inspect

        sig_tf_view = inspect.signature(
            DataView.display_brainsense_time_frequency_map
        )
        sig_tf_dep = inspect.signature(
            deployment_main.DataView.display_brainsense_time_frequency_map
        )
        self.assertEqual(sig_tf_view.parameters["colorscale"].default, "Turbo")
        self.assertEqual(sig_tf_dep.parameters["colorscale"].default, "Turbo")

    def test_bandpass_filter_resolution_and_defaults(self):
        """Verify that display_bandpass_filter uses 0.5 Hz increments across view and deployment main."""
        import inspect

        sig_view = inspect.signature(DataView.display_bandpass_filter)
        sig_dep = inspect.signature(
            deployment_main.DataView.display_bandpass_filter
        )

        self.assertEqual(sig_view.parameters["step"].default, 0.5)
        self.assertEqual(sig_view.parameters["min_freq"].default, 0.5)
        self.assertEqual(sig_view.parameters["max_freq"].default, 124.5)

        self.assertEqual(sig_dep.parameters["step"].default, 0.5)
        self.assertEqual(sig_dep.parameters["min_freq"].default, 0.5)
        self.assertEqual(sig_dep.parameters["max_freq"].default, 124.5)

    def test_pats_mathematical_mode_hierarchy_and_zero_diastole(self):
        """Verify mathematical invariants of the 3 PATS subtraction modes on
          clinical demo data:
        1. Bounded (Conservative) mode has strictly 0.0 artifact outside [-100
          ms, +180 ms] (100% Diastole Preservation).
        2. Continuous (Balanced) and Aggressive modes reduce total signal
          variance (no 1/A(z) pole integration blow-up).
        3. Aggressive mode achieves the strongest QRS peak attenuation on
          non-stationary beats.
        """
        from pats import detect_r_peaks_pan_tompkins, run_pats

        demo_path = os.path.join(
            os.path.dirname(__file__), "..", "demo_data", "demo.json"
        )
        with open(demo_path, "r") as f:
            demo_json = json.load(f)

        rec = demo_json["BrainSenseTimeDomain"][0]
        sig = np.array(rec["TimeDomainData"], dtype=float)
        fs = float(rec["SampleRateInHz"])
        pks = detect_r_peaks_pan_tompkins(sig, fs=fs)

        q_pre = int(round(0.10 * fs))
        q_post = int(round(0.18 * fs))
        qrs_mask = np.zeros(len(sig), dtype=bool)
        for p in pks:
            qrs_mask[max(0, p - q_pre) : min(len(sig), p + q_post + 1)] = True
        dias_mask = ~qrs_mask

        res_b = run_pats(
            sig, pks, fs=fs, template_mode="bounded", fast_mode=True
        )
        res_c = run_pats(
            sig, pks, fs=fs, template_mode="continuous", fast_mode=True
        )
        res_a = run_pats(
            sig, pks, fs=fs, template_mode="aggressive", fast_mode=True
        )

        # 1. Bounded mode must have exact zero artifact during diastole
        self.assertAlmostEqual(
            float(np.max(np.abs(res_b["ecg_estimate"][dias_mask]))),
            0.0,
            places=9,
        )

        # 2. All 3 modes must strictly reduce signal standard deviation (no pole
        # drift amplification)
        raw_std = float(np.std(sig))
        self.assertLess(float(np.std(res_b["clean_signal"])), raw_std)
        self.assertLess(float(np.std(res_c["clean_signal"])), raw_std)
        self.assertLess(float(np.std(res_a["clean_signal"])), raw_std)

        # 3. Aggressive mode achieves stronger QRS suppression than Bounded
        # mode, measured on the beat-locked
        # average in the QRS core [-40, +40] ms (single-sample |clean[pk]| is
        # dominated by background LFP noise)
        core = int(round(0.04 * fs))
        pk_in = pks[(pks - core >= 0) & (pks + core < len(sig))]

        def _locked_core(s):
            return float(
                np.mean(
                    np.abs(
                        np.stack(
                            [
                                s[p - core : p + core + 1] - np.median(s)
                                for p in pk_in
                            ]
                        ).mean(0)
                    )
                )
            )

        self.assertLess(
            _locked_core(res_a["clean_signal"]),
            _locked_core(res_b["clean_signal"]),
        )
        self.assertLess(
            _locked_core(res_a["clean_signal"]), 0.5 * _locked_core(sig)
        )

    def test_bandpass_sos_stability_high_order(self):
        """
        Verify that DataProcessor.bandpass uses Second-Order Sections (SOS) and remains
        100% finite and numerically stable up to order=20 even for wide (0.5-124.5 Hz)
        and narrow (13-30 Hz) passbands at 250 Hz.
        """
        for order in [2, 4, 8, 12, 16, 20]:
            for low, high in [(0.5, 124.5), (13.0, 30.0), (60.0, 90.0)]:
                out_mod = DataProcessor.bandpass(
                    self.raw_signal, self.fs, low, high, order=order
                )
                out_dep = deployment_main.DataProcessor.bandpass(
                    self.raw_signal, self.fs, low, high, order=order
                )
                self.assertTrue(
                    np.all(np.isfinite(out_mod)),
                    f"Modular bandpass NaN/Inf at order={order}, {low}-{high} Hz",
                )
                self.assertTrue(
                    np.all(np.isfinite(out_dep)),
                    f"Deployment bandpass NaN/Inf at order={order}, {low}-{high} Hz",
                )
                self.assertTrue(np.allclose(out_mod, out_dep))
                self.assertLess(float(np.max(np.abs(out_mod))), 50.0)

    @patch("streamlit.rerun")
    @patch("streamlit.session_state", new_callable=dict)
    @patch("streamlit.multiselect")
    @patch("streamlit.radio", return_value="Apply PATS ECG Subtraction")
    @patch("streamlit.plotly_chart")
    @patch("streamlit.tabs")
    @patch("streamlit.container")
    def test_upstream_changes_propagate_to_spectrogram_and_scalogram_without_rerun(
        self,
        mock_container,
        mock_tabs,
        mock_chart,
        mock_radio,
        mock_multiselect,
        mock_session_state,
        mock_rerun,
    ):
        """Verify that changing upstream settings (Bandpass Filter, Outlier
        Removal, ECG Removal) while Spectrogram and Scalogram are open in 'View
        Additional Information' immediately updates the Spectrogram and
        Scalogram data in the same pass without calling st.rerun().
        """
        tab1_mock, tab2_mock, tab3_mock = MagicMock(), MagicMock(), MagicMock()
        mock_tabs.return_value = [tab1_mock, tab2_mock, tab3_mock]
        mock_multiselect.return_value = ["Left", "Right"]

        model = DataModel()
        view = DataView()
        controller = DataController(model, view)

        controller._model.get_data = MagicMock(
            return_value=copy.deepcopy(self.td_data)
        )
        controller._view.display_table_filter = MagicMock(
            return_value=MagicMock(empty=False)
        )
        controller._view.display_outlier_removal = MagicMock(return_value=1.5)
        controller._view.display_brainsense_streaming = MagicMock()
        controller._view.display_spectrogram_settings = MagicMock(
            return_value={
                "interval": 0,
                "nperseg": 256,
                "noverlap": 230,
                "colorscale": "Turbo",
            }
        )
        controller._view.display_scalogram_settings = MagicMock(
            return_value={
                "B": 1.0,
                "C": 6.0,
                "interval": 0,
                "colorscale": "Turbo",
            }
        )
        captured_tf = []

        def _capture_tf(
            data,
            title_str="Spectrogram",
            colorscale="Turbo",
            bandpass_params=None,
        ):
            captured_tf.append(
                (title_str, copy.deepcopy(data), copy.deepcopy(bandpass_params))
            )

        controller._view.display_brainsense_time_frequency_map = MagicMock(
            side_effect=_capture_tf
        )

        # Pass 1: Bandpass (0.5 - 124.5 Hz, Order 4) + ECG Removal, with
        # Spectrogram & Scalogram open
        controller._view.display_bandpass_filter = MagicMock(
            return_value={
                "low_freq": 0.5,
                "high_freq": 124.5,
                "filter_order": 4,
            }
        )
        controller._view.display_data_selection = MagicMock(
            side_effect=[
                ["ECG Removal", "Bandpass Filter"],
                ["Spectrogram", "Scalogram"],
            ]
        )
        controller._handle_streaming_data("BrainSense Streaming", MagicMock())
        self.assertFalse(
            mock_rerun.called, "st.rerun() must not be called mid-pipeline"
        )
        self.assertEqual(len(captured_tf), 2)
        spec_pass1 = captured_tf[0][1][0]["Sxx"]
        scal_pass1 = captured_tf[1][1][0]["Sxx"]

        # Pass 2: User changes Bandpass Filter to narrow Beta (13.0 - 30.0 Hz,
        # Order 10)
        captured_tf.clear()
        controller._view.display_bandpass_filter = MagicMock(
            return_value={
                "low_freq": 13.0,
                "high_freq": 30.0,
                "filter_order": 10,
            }
        )
        controller._view.display_data_selection = MagicMock(
            side_effect=[
                ["ECG Removal", "Bandpass Filter"],
                ["Spectrogram", "Scalogram"],
            ]
        )
        controller._handle_streaming_data("BrainSense Streaming", MagicMock())
        self.assertFalse(
            mock_rerun.called,
            "st.rerun() must not be called when upstream bandpass changes",
        )
        self.assertEqual(len(captured_tf), 2)
        spec_pass2 = captured_tf[0][1][0]["Sxx"]
        scal_pass2 = captured_tf[1][1][0]["Sxx"]

        # Both Spectrogram and Scalogram matrices must have updated and be 100%
        # finite
        self.assertTrue(np.all(np.isfinite(spec_pass2)))
        self.assertTrue(np.all(np.isfinite(scal_pass2)))
        self.assertFalse(np.allclose(spec_pass1, spec_pass2))
        self.assertFalse(np.allclose(scal_pass1, scal_pass2))
        self.assertEqual(captured_tf[0][2]["low_freq"], 13.0)
        self.assertEqual(captured_tf[0][2]["high_freq"], 30.0)

    def test_median_welch_fooof_and_canonical_beta_peak(self):
        """Verify that prepare_brainsense_beta_burst_and_trends computes
        Median-Welch PSD ('fooof_global') and accurately identifies the
        canonical Beta Peak (13-30 Hz) and the Medtronic Percept ±2.5 Hz sensing
        corridor across both modular and deployment code.
        """
        np.random.seed(42)
        fs = 250.0
        t = np.arange(int(fs * 12.0)) / fs
        # 18 Hz Low-Beta oscillation on top of pink-like background
        sig_low_beta = 2.5 * np.sin(
            2.0 * np.pi * 18.0 * t
        ) + 0.4 * np.random.randn(len(t))
        td_input = [
            {
                "key": "BetaTest_Rec",
                "Left": {
                    "TimeDomainData": sig_low_beta.tolist(),
                    "SampleRateInHz": fs,
                },
            }
        ]

        fooof_mod = DataProcessor.prepare_brainsense_beta_burst_and_trends(
            td_input
        )
        fooof_dep = deployment_main.DataProcessor.prepare_brainsense_beta_burst_and_trends(
            td_input
        )

        self.assertEqual(len(fooof_mod), 1)
        self.assertTrue(fooof_mod[0]["fooof_global"]["success"])
        self.assertIn("beta_peak", fooof_mod[0])

        bp_mod = fooof_mod[0]["beta_peak"]
        bp_dep = fooof_dep[0]["beta_peak"]
        self.assertTrue(bp_mod["detected"])
        self.assertAlmostEqual(bp_mod["cf"], 18.0, delta=1.5)
        self.assertIn("Low-Beta", bp_mod["subband"])
        self.assertAlmostEqual(
            bp_mod["percept_band"][1] - bp_mod["percept_band"][0], 5.0, places=3
        )
        self.assertAlmostEqual(bp_mod["cf"], bp_dep["cf"], places=5)

    def test_beta_burst_quantification_and_sliding_fooof_trends(self):
        """
        Verify that prepare_brainsense_beta_burst_and_trends accurately segments short (100-400 ms)
        and prolonged (>=400 ms) beta bursts using the 75th-percentile Hilbert envelope method
        (Tinkhauser et al., Brain 2017) and tracks sliding-window FOOOF peak trends CF(t).
        """
        np.random.seed(7)
        fs = 250.0
        t = np.arange(int(fs * 16.0)) / fs
        # Baseline noise + three prolonged 600 ms bursts at t=[2.0-2.6s,
        # 6.0-6.6s, 11.0-11.6s] and two short 200 ms bursts
        envelope_mod = np.full_like(t, 0.3)
        for s_t, e_t in [(2.0, 2.65), (6.0, 6.65), (11.0, 11.65)]:
            envelope_mod[(t >= s_t) & (t <= e_t)] = 4.5
        for s_t, e_t in [(4.2, 4.42), (9.0, 9.22)]:
            envelope_mod[(t >= s_t) & (t <= e_t)] = 3.5

        sig = envelope_mod * np.sin(
            2.0 * np.pi * 22.0 * t
        ) + 0.15 * np.random.randn(len(t))
        td_input = [
            {
                "key": "BurstTest_Rec",
                "Left": {"TimeDomainData": sig.tolist(), "SampleRateInHz": fs},
            }
        ]

        res_mod = DataProcessor.prepare_brainsense_beta_burst_and_trends(
            td_input, percentile_threshold=75.0
        )
        res_dep = deployment_main.DataProcessor.prepare_brainsense_beta_burst_and_trends(
            td_input, percentile_threshold=75.0
        )

        self.assertEqual(len(res_mod), 1)
        item = res_mod[0]
        self.assertTrue(item["beta_peak"]["detected"])
        self.assertAlmostEqual(item["beta_peak"]["cf"], 22.0, delta=1.5)
        self.assertIn("High-Beta", item["beta_peak"]["subband"])
        self.assertGreaterEqual(item["burst_count"], 3)
        self.assertGreater(item["prolonged_burst_pct"], 20.0)
        self.assertGreater(item["max_duration_ms"], 400.0)
        self.assertGreater(len(item["trend_t"]), 5)
        self.assertEqual(len(item["trend_t"]), len(item["trend_cf"]))
        self.assertAlmostEqual(
            item["burst_rate_per_min"],
            res_dep[0]["burst_rate_per_min"],
            places=5,
        )
        self.assertTrue(np.allclose(item["envelope"], res_dep[0]["envelope"]))

    def test_gui_view_rendering_contract_end_to_end(self):
        """
        Producer-to-View GUI Rendering Contract Test:
        Executes the REAL DataView rendering methods (unmocked) on the REAL DataProcessor outputs
        across both modular (view.py) and standalone deployment (deployment/dbs-json/main.py) codebases,
        capturing the generated Plotly figures and KPI metrics to catch any dictionary key mismatch,
        silent zero-fallback, or non-responsive top legend overlap in the GUI layer.
        """
        np.random.seed(11)
        fs = 250.0
        t = np.arange(int(fs * 12.0)) / fs
        env = np.full_like(t, 0.25)
        for s_t, e_t in [(1.5, 2.15), (5.0, 5.65), (8.5, 9.15)]:
            env[(t >= s_t) & (t <= e_t)] = 4.2
        for s_t, e_t in [(3.5, 3.72), (7.0, 7.22)]:
            env[(t >= s_t) & (t <= e_t)] = 3.2
        sig = env * np.sin(2.0 * np.pi * 20.0 * t) + 0.15 * np.random.randn(
            len(t)
        )

        td_input = [
            {
                "key": "GUIContract_Rec",
                "Left": {"TimeDomainData": sig.tolist(), "SampleRateInHz": fs},
            }
        ]

        for label, proc_cls, view_cls in [
            ("modular", DataProcessor, DataView),
            (
                "deployment",
                deployment_main.DataProcessor,
                deployment_main.DataView,
            ),
        ]:
            view_inst = view_cls()
            burst_data = proc_cls.prepare_brainsense_beta_burst_and_trends(
                td_input,
                percentile_threshold=75.0,
                opt_model="ms-specparam",
                aperiodic_mode="fixed",
                proximity_threshold=2.0,
            )
            spec_data = proc_cls.prepare_brainsense_timedomain_spectrogram(
                td_input
            )
            scal_data = proc_cls.prepare_brainsense_timedomain_scalogram(
                td_input
            )

            # Verify Brainstorm ms-specparam BIC & Bayes Factor stats exist in
            # fooof_global
            fg = burst_data[0]["fooof_global"]
            self.assertTrue(fg["success"])
            self.assertIn("bic", fg)
            self.assertIn("bayes_factor", fg)
            self.assertLess(
                fg["bayes_factor"],
                1.0,
                f"{label}: Strong 20 Hz beta peak must yield BF_01 < 1.0",
            )

            captured_figs = []
            with (
                patch(
                    "streamlit.plotly_chart",
                    side_effect=lambda fig, *a, _cap=captured_figs, **kw: (
                        _cap.append((fig, kw.get("key")))
                    ),
                ),
                patch("streamlit.checkbox", return_value=True),
            ):
                # 1. Execute real unified display_beta_burst_and_fooof_trends (5
                # responsive cards: 1A, 1B, 2A, 2B, 2C)
                view_inst.display_beta_burst_and_fooof_trends(
                    burst_data, key_prefix=f"{label}_burst"
                )
                # 2. Execute real display_brainsense_time_frequency_map WITHOUT
                # FOOOF (fooof_data=None -> empirical Beta Peak only)
                view_inst.display_brainsense_time_frequency_map(
                    spec_data,
                    "Spectrogram",
                    bandpass_params={
                        "low_freq": 13.0,
                        "high_freq": 30.0,
                        "filter_order": 4,
                    },
                )
                # 3. Execute real display_brainsense_time_frequency_map WITH
                # FOOOF (fooof_data=burst_data -> FOOOF CF only)
                view_inst.display_brainsense_time_frequency_map(
                    scal_data,
                    "Scalogram",
                    bandpass_params={
                        "low_freq": 13.0,
                        "high_freq": 30.0,
                        "filter_order": 4,
                    },
                    fooof_data=burst_data,
                )

            # Verify all 7 Plotly charts were rendered without error:
            # (5 unified FOOOF + Beta Burst responsive cards + 1 Spectrogram
            # heatmap + 1 Scalogram heatmap)
            self.assertEqual(
                len(captured_figs),
                7,
                f"{label}: Expected 7 rendered Plotly figures",
            )

            # Inspect each of the 5 unified cards (0: 1A FOOOF Fit, 1: 1B
            # Gaussian Peaks, 2: 2A Envelope, 3: 2B Histogram, 4: 2C Peak Trend)
            fit_fig, _ = captured_figs[0]
            pks_fig, _ = captured_figs[1]
            env_fig, _ = captured_figs[2]
            hist_fig, _ = captured_figs[3]
            trend_fig, _ = captured_figs[4]
            spec_fig, _ = captured_figs[5]
            scal_fig, _ = captured_figs[6]

            # Spectrogram (without FOOOF) must show ONLY empirical Beta Peak
            # (13–30 Hz) and NO interval hrect
            spec_trace_names = [str(tr.name) for tr in spec_fig.data]
            self.assertTrue(
                any("Beta Peak (13–30 Hz):" in nm for nm in spec_trace_names),
                f"{label}: Spectrogram without FOOOF must plot empirical Beta Peak",
            )
            self.assertFalse(
                any("FOOOF Central Frequency" in nm for nm in spec_trace_names),
                f"{label}: Spectrogram without FOOOF must not plot FOOOF CF",
            )
            self.assertEqual(
                [s for s in (spec_fig.layout.shapes or []) if s.type == "rect"],
                [],
                f"{label}: Spectrogram must not have interval shading",
            )

            # Scalogram (with FOOOF) must show ONLY FOOOF Central Frequency (CF)
            # and NO interval hrect
            scal_trace_names = [str(tr.name) for tr in scal_fig.data]
            self.assertTrue(
                any(
                    "FOOOF Central Frequency (CF =" in nm
                    for nm in scal_trace_names
                ),
                f"{label}: Scalogram with FOOOF must plot FOOOF Central Frequency",
            )
            self.assertFalse(
                any("Corridor" in nm for nm in scal_trace_names),
                f"{label}: Scalogram must not plot ±2.5 Hz corridor interval",
            )
            self.assertEqual(
                [s for s in (scal_fig.layout.shapes or []) if s.type == "rect"],
                [],
                f"{label}: Scalogram must not have interval shading",
            )

            self.assertGreaterEqual(
                len(fit_fig.data),
                3,
                f"{label}: 1A Overlay FOOOF fit must contain PSD, 1/f^chi, and Model traces",
            )
            self.assertGreaterEqual(
                len(pks_fig.data),
                2,
                f"{label}: 1B Gaussian peaks must contain flattened spectrum + shaded Gaussian peak",
            )
            self.assertGreater(
                float(np.sum(hist_fig.data[0].y)),
                95.0,
                f"{label}: 2B Histogram percentages must sum to ~100%",
            )
            self.assertGreaterEqual(
                len(trend_fig.data),
                1,
                f"{label}: 2C Sliding FOOOF trend must contain CF(t) trace",
            )

            # Verify Card 2A explicitly legends the yellow/amber short burst
            # shading, crimson prolonged burst shading, and threshold
            env_trace_names = [str(tr.name) for tr in env_fig.data]
            self.assertIn(
                "Short Burst (100–400 ms)",
                env_trace_names,
                f"{label}: 2A must legend yellow/amber short bursts",
            )
            self.assertIn(
                "Prolonged Burst (≥400 ms)",
                env_trace_names,
                f"{label}: 2A must legend crimson prolonged bursts",
            )
            self.assertTrue(
                any("Pct Threshold" in nm for nm in env_trace_names),
                f"{label}: 2A must legend percentile threshold",
            )

            # Verify hline threshold and compound SVG path burst shadings in 2A
            # Envelope layout.shapes
            shapes = env_fig.layout.shapes
            self.assertGreaterEqual(
                len(shapes),
                2,
                f"{label}: Expected threshold hline + compound burst path shapes in 2A layout.shapes",
            )
            hline_ys = [
                s.y0 for s in shapes if s.type == "line" and s.y0 == s.y1
            ]
            self.assertTrue(
                any(y > 0.1 for y in hline_ys),
                f"{label}: Threshold horizontal line y must be > 0.1 a.u.",
            )

            # Verify responsive layout best practice: all legends are anchored
            # BELOW the x-axis (y < 0) so they never overlap titles
            for card_fig in (fit_fig, pks_fig, env_fig, trend_fig):
                self.assertLess(
                    float(card_fig.layout.legend.y),
                    0.0,
                    f"{label}: Legend must be anchored below x-axis (y < 0)",
                )
                self.assertTrue(
                    bool(card_fig.layout.autosize),
                    f"{label}: Figure layout.autosize must be True",
                )

            # Verify all 4 Spectrum Display Modes render cleanly
            for disp_mode in [
                "Aperiodic Only (1/f^χ)",
                "Peaks Only (1/f-Flattened)",
                "Frequency-wise Error (|PSD - Model|)",
            ]:
                mode_data = copy.deepcopy(burst_data)
                mode_data[0]["display_mode"] = disp_mode
                with patch("streamlit.plotly_chart"):
                    view_inst.display_beta_burst_and_fooof_trends(
                        mode_data, key_prefix=f"{label}_{disp_mode}"
                    )

    @patch("streamlit.multiselect", return_value=["Left", "Right"])
    @patch("streamlit.tabs")
    @patch("streamlit.radio", return_value="Apply PATS ECG Subtraction")
    def test_full_unmocked_controller_to_view_gui_pipeline(
        self, mock_radio, mock_tabs, mock_multiselect
    ):
        """
        Full Controller -> Model -> Processor -> View End-to-End GUI Execution Test:
        Runs DataController._handle_streaming_data with the REAL DataView (unmocked display_* chart methods)
        and all processing/additional_info options selected ('Bandpass Filter', 'ECG Removal',
        'Spectrogram', 'Scalogram', 'Beta Burst & FOOOF Peak Trends') across both modular and deployment code.
        """
        import streamlit as st

        mock_tabs.return_value = [MagicMock(), MagicMock(), MagicMock()]

        for label, model_cls, view_cls, ctrl_cls in [
            ("modular", DataModel, DataView, DataController),
            (
                "deployment",
                deployment_main.DataModel,
                deployment_main.DataView,
                deployment_main.DataController,
            ),
        ]:
            st.session_state.clear()
            model = model_cls()
            view = view_cls()
            ctrl = ctrl_cls(model, view)
            ctrl._model.get_data = MagicMock(
                return_value=copy.deepcopy(self.td_data)
            )
            ctrl._view.display_table_filter = MagicMock(
                return_value=MagicMock(empty=False)
            )
            ctrl._view.display_brainsense_streaming = MagicMock()

            ctrl._view.display_data_selection = MagicMock(
                side_effect=[
                    ["Bandpass Filter", "ECG Removal"],
                    [
                        "Spectrogram",
                        "Scalogram",
                        "Beta Burst & FOOOF Peak Trends",
                    ],
                ]
            )

            rendered_charts = []
            with (
                patch(
                    "streamlit.plotly_chart",
                    side_effect=lambda fig, *a, _ren=rendered_charts, **kw: (
                        _ren.append((fig, kw.get("key")))
                    ),
                ),
                patch("streamlit.checkbox", return_value=True),
            ):
                ctrl._handle_streaming_data("BrainSense Streaming", MagicMock())

            # Expect charts from: Spectrogram heatmaps (Left & Right = 2) +
            # Scalogram heatmaps (Left & Right = 2) + Unified active-channel
            # Stage 1 & Stage 2 FOOOF/Burst cards (5) = 9 Plotly figures.
            self.assertGreaterEqual(
                len(rendered_charts),
                9,
                f"{label}: Full unmocked controller->view pipeline should render at least 9 Plotly figures",
            )

    def test_stage_parameter_placement_horizontal_channel_subtabs_and_no_brainstorm(
        self,
    ):
        """Verify:
        1. Readable fluid typography floors (1.25rem metric value, 0.88rem
          metric label, 0.90rem caption),
        horizontal tab-bar CSS, and hidden stMetricDelta SVG upward arrow.
        2. Brainstorm settings reference is preserved in script
          comments/docstrings (fooof_analyzer.py & view.py)
        while zero user-facing UI strings contain 'Brainstorm'.
        3. Channel selection subtabs sit ABOVE the Stage 1 and Stage 2 parameter
          controls, and per-channel
        parameter settings (channel_params) are independently applied to Left vs
          Right channels.
        4. High-pass filtered spectra with low-frequency roll-off do not produce
          phantom negative-residual secondary peaks.
        """
        import ast

        import view as mod_view
        from fooof_analyzer import fit_fooof

        for mod_name, mod_obj in [
            ("view.py", mod_view),
            ("deployment/main.py", deployment_main),
        ]:
            css = mod_obj._RESPONSIVE_TYPOGRAPHY_CSS
            self.assertIn(
                "clamp(1.25rem",
                css,
                f"{mod_name}: Metric value floor must be at least 1.25rem",
            )
            self.assertIn(
                "clamp(0.88rem",
                css,
                f"{mod_name}: Metric label floor must be at least 0.88rem",
            )
            self.assertIn(
                "overflow-x: auto !important",
                css,
                f"{mod_name}: Horizontal tab bar scrolling CSS must be present",
            )
            self.assertIn(
                '[data-testid="stMetricDelta"] svg',
                css,
                f"{mod_name}: Metric delta SVG arrow must be hidden via CSS",
            )

            view_inst = mod_obj.DataView()
            self.assertTrue(
                hasattr(view_inst, "_render_stage1_fooof_parameter_controls")
            )
            self.assertTrue(
                hasattr(view_inst, "_render_stage2_burst_parameter_controls")
            )
            self.assertTrue(hasattr(view_inst, "_open_channel_tabs"))
            self.assertEqual(
                view_inst._format_channel_tab_label(
                    "2025-06-04T11:30:26.000Z", "1_3_LEFT"
                ),
                "Rec 1 · 1 3 Left",
            )

        # Verify Brainstorm reference exists in dsp/fooof_analyzer.py
        # comments/docstrings, and never in executable UI string literals
        with open(
            os.path.join(parent_dir, "dsp", "fooof_analyzer.py"),
            "r",
            encoding="utf-8",
        ) as f:
            self.assertIn(
                "brainstorm",
                f.read().lower(),
                (
                    "dsp/fooof_analyzer.py should reference "
                    "Brainstorm settings in comments"
                ),
            )

        for path_label, fpath in [
            ("view.py", os.path.join(parent_dir, "view.py")),
            ("deployment/main.py", main_path),
        ]:
            with open(fpath, "r", encoding="utf-8") as f:
                src = f.read()
            tree = ast.parse(src)
            # Collect docstring node ids so we only inspect non-docstring
            # executable string literals
            docstring_ids = set()
            for node in ast.walk(tree):
                if (
                    isinstance(
                        node,
                        (
                            ast.Module,
                            ast.ClassDef,
                            ast.FunctionDef,
                            ast.AsyncFunctionDef,
                        ),
                    )
                    and node.body
                ):
                    first_stmt = node.body[0]
                    if isinstance(first_stmt, ast.Expr) and isinstance(
                        getattr(first_stmt, "value", None), ast.Constant
                    ):
                        docstring_ids.add(id(first_stmt.value))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Constant)
                    and isinstance(node.value, str)
                    and id(node) not in docstring_ids
                ):
                    self.assertNotIn(
                        "brainstorm",
                        node.value.lower(),
                        f"{path_label}: User-facing string literal must not mention 'brainstorm': {node.value!r}",
                    )

        # Verify per-channel independent parameters in
        # prepare_brainsense_beta_burst_and_trends
        fs = 250.0
        t = np.arange(int(fs * 12.0)) / fs
        rng = np.random.default_rng(77)
        sig_l = 5.0 * np.sin(2.0 * np.pi * 18.0 * t) + rng.normal(
            0.0, 0.8, len(t)
        )
        sig_r = 5.0 * np.sin(2.0 * np.pi * 24.0 * t) + rng.normal(
            0.0, 0.8, len(t)
        )
        td_bilateral = [
            {
                "key": "2025-06-04T11:30:26.000Z",
                "1_3_LEFT": {
                    "TimeDomainData": sig_l.tolist(),
                    "SampleRateInHz": fs,
                },
                "0_2_RIGHT": {
                    "TimeDomainData": sig_r.tolist(),
                    "SampleRateInHz": fs,
                },
            },
        ]
        res_bilateral = DataProcessor.prepare_brainsense_beta_burst_and_trends(
            td_bilateral,
            channel_params={
                0: {"percentile_threshold": 60.0, "manual_cf": 17.5},
                1: {"percentile_threshold": 85.0, "manual_cf": 25.0},
            },
        )
        self.assertEqual(len(res_bilateral), 2)
        self.assertAlmostEqual(res_bilateral[0]["percentile_threshold"], 60.0)
        self.assertAlmostEqual(res_bilateral[0]["beta_peak"]["cf"], 17.5)
        self.assertAlmostEqual(res_bilateral[1]["percentile_threshold"], 85.0)
        self.assertAlmostEqual(res_bilateral[1]["beta_peak"]["cf"], 25.0)

        # Verify high-pass roll-off spectrum (1–4.5 Hz attenuation + 24.4 Hz
        # beta peak) has no false negative-residual peak
        freqs = np.linspace(1.0, 40.0, 79)
        ap_true = 1.15 - 1.05 * np.log10(freqs)
        hp_atten = -2.2 * np.exp(-(((freqs - 1.0) / 1.8) ** 2))
        beta_bump = 0.25 * np.exp(-((freqs - 24.4) ** 2) / (2.0 * 1.1**2))
        psd = 10.0 ** (ap_true + hp_atten + beta_bump)
        fit_res = fit_fooof(
            freqs, psd, f_range=(1.0, 40.0), max_n_peaks=3, min_peak_height=0.08
        )
        self.assertTrue(fit_res["success"])
        flattened_map = dict(zip(fit_res["freqs"], fit_res["flattened"]))
        for pk in fit_res["peaks"]:
            closest_f = min(fit_res["freqs"], key=lambda x: abs(x - pk["cf"]))
            self.assertGreater(
                flattened_map[closest_f],
                0.0,
                f"Every fitted peak ({pk['cf']} Hz) must have strictly positive empirical flattened height",
            )

    @patch("streamlit.container")
    @patch("streamlit.plotly_chart")
    @patch(
        "streamlit.segmented_control",
        return_value="Full recording (All samples)",
    )
    @patch("streamlit.tabs")
    def test_unified_signal_and_spectrum_inspector_2_vs_3_tabs_and_nyquist(
        self, mock_tabs, mock_seg, mock_chart, mock_container
    ):
        """Verify that DataView.display_brainsense_streaming (Unified Signal &
          Spectrum Inspector):
        1. Opens 2 sub-tabs per channel when ECG Removal is NOT performed
          (Time-Domain + Full-Nyquist PSD).
        2. Opens 3 sub-tabs per channel when ECG Removal IS performed (adding
          Before vs. After Spectrogram Comparison).
        3. Plots the Welch PSD all the way up to the full Nyquist frequency
          (125.0 Hz for fs=250 Hz).
        4. Suppresses duplicate inline diagnostic plots in display_ecg_removal
          when show_diagnostic_plots=False.
        """
        mock_tabs.side_effect = lambda labels: [MagicMock() for _ in labels]

        for mod_name, view_cls, proc_cls in [
            ("view.py", DataView, DataProcessor),
            (
                "deployment/main.py",
                deployment_main.DataView,
                deployment_main.DataProcessor,
            ),
        ]:
            view = view_cls()

            # Case A: No ECG Removal performed -> 2 sub-tabs per channel
            mock_tabs.reset_mock()
            mock_chart.reset_mock()
            view.display_brainsense_streaming(
                self.td_data,
                raw_data=self.td_data,
                ecg_diagnostics=None,
                ecg_params=None,
                bandpass_params=None,
                key_prefix=f"no_ecg_{mod_name}",
            )
            tab_calls_no_ecg = [
                call.args[0] for call in mock_tabs.call_args_list
            ]
            # 1 outer call for 2 channels + 2 inner calls with 2 sub-tabs each
            inner_subtab_calls_no_ecg = [
                lbls
                for lbls in tab_calls_no_ecg
                if any("Nyquist" in s for s in lbls)
            ]
            self.assertEqual(
                len(inner_subtab_calls_no_ecg),
                2,
                f"{mod_name}: Expected 2 channel subtab groups",
            )
            for lbls in inner_subtab_calls_no_ecg:
                self.assertEqual(
                    len(lbls),
                    2,
                    f"{mod_name}: Without ECG Removal, expected 2 sub-tabs, got {lbls}",
                )
            # Verify PSD figure x-axis reaches full Nyquist (125.0 Hz)
            psd_figs = [
                call.args[0]
                for call in mock_chart.call_args_list
                if getattr(call.args[0].layout.yaxis, "type", None) == "log"
            ]
            self.assertGreaterEqual(len(psd_figs), 2)
            for fig_psd in psd_figs:
                self.assertEqual(list(fig_psd.layout.xaxis.range), [1.0, 125.0])
                max_x = float(np.max(fig_psd.data[0].x))
                self.assertAlmostEqual(max_x, 125.0, places=1)

            # Case B: ECG Removal performed -> 3 sub-tabs per channel (including
            # Spectrogram Comparison)
            res_ecg = proc_cls.apply_pats_ecg_removal(
                self.td_data, {"fast_mode": True}
            )
            mock_tabs.reset_mock()
            mock_chart.reset_mock()
            view.display_brainsense_streaming(
                res_ecg["timedomain_data"],
                raw_data=self.td_data,
                ecg_diagnostics=res_ecg["diagnostics"],
                ecg_params={
                    "apply_subtraction": True,
                    "template_mode": "continuous",
                    "template_gain": 1.0,
                },
                bandpass_params={
                    "low_freq": 5.0,
                    "high_freq": 95.0,
                    "filter_order": 4,
                },
                key_prefix=f"with_ecg_{mod_name}",
            )
            tab_calls_with_ecg = [
                call.args[0] for call in mock_tabs.call_args_list
            ]
            inner_subtab_calls_with_ecg = [
                lbls
                for lbls in tab_calls_with_ecg
                if any("Nyquist" in s for s in lbls)
            ]
            self.assertEqual(len(inner_subtab_calls_with_ecg), 2)
            for lbls in inner_subtab_calls_with_ecg:
                self.assertEqual(
                    len(lbls),
                    3,
                    f"{mod_name}: With ECG Removal, expected 3 sub-tabs, got {lbls}",
                )
                self.assertTrue(
                    any(
                        "Before vs. After Spectrogram Comparison" in s
                        for s in lbls
                    )
                )

            # Verify show_diagnostic_plots=False skips inline charts inside
            # display_ecg_removal
            mock_chart.reset_mock()
            with patch(
                "streamlit.radio", return_value="Apply PATS ECG Subtraction"
            ):
                view.display_ecg_removal(
                    f"field_{mod_name}",
                    diagnostics=res_ecg["diagnostics"],
                    gate_summaries=res_ecg["gate_summaries"],
                    show_diagnostic_plots=False,
                )
            self.assertEqual(
                mock_chart.call_count,
                0,
                f"{mod_name}: display_ecg_removal(show_diagnostic_plots=False) must not render duplicate inline charts",
            )

    @patch("streamlit.session_state", new_callable=dict)
    @patch("streamlit.plotly_chart")
    @patch("streamlit.tabs")
    @patch("streamlit.container")
    def test_preflight_data_integrity_and_hpf_columns(
        self, mock_container, mock_tabs, mock_chart, mock_session_state
    ):
        """
        Verify all 3 layers of the Pre-Flight Data Integrity & Packet Check and
        HPF (Hz) / Integrity AgGrid columns across both modular files and deployment/main.py:
        1. Layer 1: Session-level audit (AbnormalEnd, FullyReadForSession, ReadAllStatus,
           censored negative LFP/FFTBinData, SQC_ARTIFACT_PRESENT, packet drops, and ~6.5s stim-switch gaps)
           + negative LFP masking in prepare_lfp_plot_data.
        2. Layer 2: AgGrid record tables include 'HPF (Hz)' and 'Integrity' columns across
           BrainSense Streaming, Indefinite Streaming, LFP Montage, Calibration Tests, and BrainSense LFP.
        3. Layer 3: reconstruct_timedomain_with_gaps (NaN gap insertion, linear interpolation, raw samples)
           and inline gap markers in display_brainsense_streaming.
        """
        mock_tabs.side_effect = lambda labels: [MagicMock() for _ in labels]

        synthetic_json = {
            "AbnormalEnd": True,
            "FullyReadForSession": False,
            "ReadAllStatus": "ReadAllStatusDef.STARTED",
            "Groups": {
                "Final": [
                    {
                        "ActiveGroup": True,
                        "GroupSettings": {"HighPassFilterInHertz": 1},
                    }
                ]
            },
            "DiagnosticData": {
                "LFPTrendLogs": {
                    "HemisphereLocationDef.Left": {
                        "2026-01-01T00:00:00Z": [
                            {
                                "DateTime": "2026-01-01T00:00:00Z",
                                "LFP": -500000000,
                                "AmplitudeInMilliAmps": 1.5,
                            },
                            {
                                "DateTime": "2026-01-01T00:10:00Z",
                                "LFP": 245.0,
                                "AmplitudeInMilliAmps": 1.5,
                            },
                        ]
                    }
                },
                "LfpFrequencySnapshotEvents": [
                    {
                        "DateTime": "2026-01-01T01:00:00Z",
                        "LfpFrequencySnapshotEvents": {
                            "HemisphereLocationDef.Left": {
                                "SenseID": "SenseIdDef.ZERO_TWO_LEFT",
                                "Frequency": [1.0, 2.0, 3.0],
                                "FFTBinData": [-1, 12.5, 10.2],
                            }
                        },
                    }
                ],
            },
            "BrainSenseTimeDomain": [
                {
                    "FirstPacketDateTime": "2026-01-01T10:00:00.000Z",
                    "Channel": "ZERO_TWO_LEFT",
                    "SampleRateInHz": 250,
                    "TicksInMses": "0,250,1000,7500",
                    "GlobalPacketSizes": "62,63,62,63",
                    "GlobalSequences": "1,2,6,32",
                    "TimeDomainData": [
                        float(np.sin(i * 0.1)) for i in range(250)
                    ],
                }
            ],
            "BrainSenseLfp": [
                {
                    "FirstPacketDateTime": "2026-01-01T10:00:00.000Z",
                    "Channel": "ZERO_TWO_LEFT",
                    "SampleRateInHz": 2,
                    "TherapySnapshot": {
                        "HighPassFilterInHertz": 1,
                        "Left": {
                            "FrequencyInHertz": 130,
                            "LowerLimitInMilliAmps": 1.2,
                            "UpperLimitInMilliAmps": 2.4,
                        },
                    },
                    "LfpData": [
                        {
                            "Seq": 1,
                            "TicksInMs": 0,
                            "Left": {"LFP": 100, "mA": 1.5},
                        },
                        {
                            "Seq": 3,
                            "TicksInMs": 2000,
                            "Left": {"LFP": 110, "mA": 1.5},
                        },
                    ],
                }
            ],
            "LfpMontageTimeDomain": [
                {
                    "FirstPacketDateTime": "2026-01-01T10:05:00.000Z",
                    "Channel": "ZERO_TWO_LEFT",
                    "SampleRateInHz": 250,
                    "ArtifactStatus": "ArtifactStatusDef.SQC_ARTIFACT_PRESENT",
                    "TicksInMses": "0,250,500,750",
                    "GlobalPacketSizes": "62,63,62,63",
                    "GlobalSequences": "1,2,3,4",
                    "TimeDomainData": [0.1] * 250,
                }
            ],
        }

        for mod_name, proc_cls, model_cls, view_cls in [
            ("modular", DataProcessor, DataModel, DataView),
            (
                "deployment",
                deployment_main.DataProcessor,
                deployment_main.DataModel,
                deployment_main.DataView,
            ),
        ]:
            # 1. Layer 1 Audit Report
            report = proc_cls.audit_json_session_integrity(synthetic_json)
            self.assertFalse(
                report["is_all_clean"],
                f"{mod_name}: Expected is_all_clean=False",
            )
            self.assertTrue(report["abnormal_end"])
            self.assertFalse(report["fully_read"])
            self.assertEqual(report["read_all_status"], "STARTED")
            self.assertTrue(report["read_all_incomplete"])
            self.assertEqual(report["censored_trend_logs_count"], 1)
            self.assertEqual(report["censored_snapshot_events_count"], 1)
            self.assertEqual(report["n_sqc_artifact_recordings"], 1)
            self.assertEqual(report["n_stim_switch_recordings"], 1)
            self.assertEqual(report["n_packet_drop_recordings"], 1)

            # Verify negative LFP trend masking in prepare_lfp_plot_data
            plot_trends = proc_cls.prepare_lfp_plot_data(
                {
                    "Left": synthetic_json["DiagnosticData"]["LFPTrendLogs"][
                        "HemisphereLocationDef.Left"
                    ]
                },
                raw_json=synthetic_json,
            )
            left_entry = next(
                item for item in plot_trends if item["Hemisphere"] == "Left"
            )
            self.assertIsNone(
                left_entry["LFP"][0],
                f"{mod_name}: Negative LFP trend value must be masked to None",
            )
            self.assertEqual(left_entry["LFP"][1], 245.0)

            # 2. Layer 2 AgGrid Columns ('HPF (Hz)' and 'Integrity')
            model = model_cls()
            model.load_and_process_data(
                json.dumps(synthetic_json).encode("utf-8"),
                file_name="synthetic_integrity.json",
            )
            self.assertFalse(model.session_integrity_report["is_all_clean"])

            df_td = model.get_brainsense_timedomain_records()
            self.assertIn("HPF (Hz)", df_td.columns)
            self.assertIn("Integrity", df_td.columns)
            self.assertEqual(df_td.iloc[0]["HPF (Hz)"], "1 Hz")
            self.assertIn("Stim-Switch Gap", df_td.iloc[0]["Integrity"])
            self.assertIn("STIM-ON", df_td.iloc[0]["DBS Settings"])

            import pandas as pd

            df_lfp = pd.DataFrame(model.get_brainsense_lfp_records())
            self.assertIn("HPF (Hz)", df_lfp.columns)
            self.assertIn("Integrity", df_lfp.columns)
            self.assertIn("pkt drop", df_lfp.iloc[0]["Integrity"])

            df_montage = model.get_lfp_montage_timedomain_records()
            self.assertIn("HPF (Hz)", df_montage.columns)
            self.assertIn("Integrity", df_montage.columns)
            self.assertIn(
                "SQC Artifact Flagged", df_montage.iloc[0]["Integrity"]
            )

            # 3. Layer 3 Time-Axis Reconstruction
            filtered_td = proc_cls.filter_brainsense_timedomain(
                synthetic_json["BrainSenseTimeDomain"],
                df_td,
                None,
                None,
                raw_json=synthetic_json,
                modality="BrainSenseTimeDomain",
            )
            ch_dict = filtered_td[0]["0-2-Left"]
            t_nan, sig_nan, gaps_nan = (
                proc_cls.reconstruct_timedomain_with_gaps(
                    ch_dict, fill_mode="nan"
                )
            )
            self.assertEqual(len(gaps_nan), 2)
            self.assertTrue(
                np.isnan(sig_nan).any(),
                f"{mod_name}: Break-at-gaps mode must insert NaNs",
            )
            self.assertEqual(len(t_nan), len(sig_nan))

            _, sig_lin, gaps_lin = proc_cls.reconstruct_timedomain_with_gaps(
                ch_dict, fill_mode="linear"
            )
            self.assertEqual(len(gaps_lin), 2)
            # Linear mode interpolates the packet_drop gap (so fewer NaNs than
            # nan mode) while keeping stim_switch gap as NaN
            self.assertLess(np.isnan(sig_lin).sum(), np.isnan(sig_nan).sum())
            self.assertGreater(len(sig_lin), 250)

            # Verify View Layer 1 banner and Layer 3 Signal Inspector execute
            # cleanly
            view = view_cls()
            view.display_session_integrity_banner(
                model.session_integrity_report
            )
            view.display_brainsense_streaming(
                filtered_td,
                raw_data=filtered_td,
                key_prefix=f"integrity_{mod_name}",
            )

    def test_time_interval_cropping_per_channel_ecg_and_legend_placement(self):
        """Verify:
        1. Recording Time-Interval Cropping (`crop_timedomain_interval`) slices
          samples accurately and
        filters/shifts Integrity gap indices into the cropped window.
        2. Per-channel PATS ECG subtraction (`channel_decisions`) allows
          subtracting ECG from one channel
        (e.g., Left) while retaining the exact original raw signal on the other
          channel (e.g., Right).
        3. Legend placement in `display_brainsense_streaming` sits above the
          plot area (`y > 1.0`) so it
        never overlaps the x-axis title ('Reconstructed Hardware Time
          (seconds)') or rangeslider.
        4. Zero occurrences of 'telemetry' across processor.py, model.py,
          view.py, controller.py, and deployment/main.py.
        """
        for mod_name, proc_cls, view_cls in [
            ("modular", DataProcessor, DataView),
            (
                "deployment",
                deployment_main.DataProcessor,
                deployment_main.DataView,
            ),
        ]:
            # 1. Test crop_timedomain_interval (1.0s to 3.0s out of 4.0s at 250
            # Hz -> 500 samples)
            td_with_gap = copy.deepcopy(self.td_data)
            td_with_gap[0]["Left"]["Integrity"] = {
                "is_clean": False,
                "status_badge": "1 pkt drop (~250 ms)",
                "stim_switch_gaps": [],
                "packet_drop_gaps": [
                    {
                        "sample_idx": 500,
                        "time_s": 2.0,
                        "dt_ms": 500,
                        "missed_seq": 1,
                    }
                ],
                "total_samples": 1000,
                "fs": 250.0,
            }
            cropped = proc_cls.crop_timedomain_interval(td_with_gap, 1.0, 3.0)
            self.assertEqual(len(cropped[0]["Left"]["TimeDomainData"]), 500)
            self.assertEqual(len(cropped[0]["Right"]["TimeDomainData"]), 500)
            self.assertAlmostEqual(cropped[0]["Left"]["IntervalStartSec"], 1.0)
            self.assertAlmostEqual(cropped[0]["Left"]["IntervalEndSec"], 3.0)
            # Gap at sample 500 (t=2.0s) must shift to sample 250 (t=1.0s) in
            # the [1.0s, 3.0s] window
            shifted_gaps = cropped[0]["Left"]["Integrity"]["packet_drop_gaps"]
            self.assertEqual(len(shifted_gaps), 1)
            self.assertEqual(shifted_gaps[0]["sample_idx"], 250)
            self.assertAlmostEqual(shifted_gaps[0]["time_s"], 1.0)

            # 2. Test per-channel PATS ECG removal: subtract Left only, retain
            # Right raw
            res_per_ch = proc_cls.apply_pats_ecg_removal(
                self.td_data,
                {
                    "fast_mode": True,
                    "channel_decisions": {
                        "TestRec_2026|Left": True,
                        "TestRec_2026|Right": False,
                    },
                },
            )
            left_out = res_per_ch["timedomain_data"][0]["Left"][
                "TimeDomainData"
            ]
            right_out = res_per_ch["timedomain_data"][0]["Right"][
                "TimeDomainData"
            ]
            self.assertTrue(
                res_per_ch["diagnostics"]["TestRec_2026|Left"]["applied"]
            )
            self.assertFalse(
                res_per_ch["diagnostics"]["TestRec_2026|Right"]["applied"]
            )
            # Right channel must be 100% identical to raw_signal; Left channel
            # must have QRS spikes attenuated
            self.assertTrue(np.allclose(right_out, self.raw_signal))
            self.assertFalse(np.allclose(left_out, self.raw_signal))

            # 3. Verify legend placement in display_brainsense_streaming is
            # above plot (y >= 1.0)
            captured = []
            view = view_cls()
            with (
                patch(
                    "streamlit.plotly_chart",
                    side_effect=lambda fig, *a, _cap=captured, **kw: (
                        _cap.append(fig)
                    ),
                ),
                patch(
                    "streamlit.tabs",
                    side_effect=lambda lbls: [MagicMock() for _ in lbls],
                ),
            ):
                view.display_brainsense_streaming(
                    res_per_ch["timedomain_data"],
                    raw_data=self.td_data,
                    ecg_diagnostics=res_per_ch["diagnostics"],
                    ecg_params={
                        "apply_subtraction": True,
                        "channel_decisions": {
                            "TestRec_2026|Left": True,
                            "TestRec_2026|Right": False,
                        },
                    },
                    key_prefix=f"leg_{mod_name}",
                )
            self.assertGreaterEqual(len(captured), 2)
            for fig in captured[:2]:
                self.assertGreaterEqual(
                    float(fig.layout.legend.y),
                    1.0,
                    f"{mod_name}: Legend y must be >= 1.0 (above plot)",
                )

        # 4. Verify zero occurrences of 'telemetry' across all 5 core files
        for rel_p in [
            "processor.py",
            "model.py",
            "view.py",
            "controller.py",
            os.path.join("deployment", "dbs-json", "main.py"),
        ]:
            full_p = os.path.join(parent_dir, rel_p)
            with open(full_p, "r", encoding="utf-8") as f:
                txt = f.read()
            self.assertNotIn(
                "telemetry",
                txt.lower(),
                f"{rel_p} must not contain 'telemetry'",
            )

    def test_concatenate_gaps_multi_peak_switch_and_tf_peak_markers(self):
        """Verify:
        1. `crop_timedomain_interval(..., concatenate_gaps=True)` clears gap
          lists, records seam times,
        and DC-aligns each segment so no step discontinuity remains at the seam.
        2. Bimodal Low-Beta (16 Hz) + High-Beta (25 Hz) recordings expose both
          peaks in `all_beta_peaks`,
        and `selected_peak_idx` switches the target peak (corridor, CF) to the
          non-dominant one.
        3. Spectrogram / Scalogram overlays use time-resolved marker dots — no
          constant horizontal line shapes.
        """
        fs = 250.0
        rng = np.random.default_rng(3)
        for mod_name, proc_cls, view_cls in [
            ("modular", DataProcessor, DataView),
            (
                "deployment",
                deployment_main.DataProcessor,
                deployment_main.DataView,
            ),
        ]:
            # 1. Concatenation with a +5 a.u. DC step at a packet-drop seam
            # (sample 500)
            sig = rng.normal(0.0, 0.2, 1000)
            sig[500:] += 5.0
            td = [
                {
                    "key": "ConcatRec",
                    "Left": {
                        "TimeDomainData": sig.tolist(),
                        "SampleRateInHz": fs,
                        "Integrity": {
                            "stim_switch_gaps": [],
                            "packet_drop_gaps": [
                                {
                                    "sample_idx": 500,
                                    "time_s": 2.0,
                                    "missing_ms": 250.0,
                                    "missing_packets": 1,
                                }
                            ],
                        },
                    },
                }
            ]
            out = proc_cls.crop_timedomain_interval(
                td, 0.0, 4.0, concatenate_gaps=True
            )
            ch = out[0]["Left"]
            self.assertTrue(ch["ConcatenateGaps"])
            self.assertEqual(ch["Integrity"]["packet_drop_gaps"], [])
            self.assertEqual(
                ch["Integrity"]["status_badge"], "Concatenated (No Gaps)"
            )
            self.assertEqual(ch["ConcatenatedSeamsSec"], [2.0])
            arr = np.asarray(ch["TimeDomainData"])
            self.assertLess(
                abs(arr[:500].mean() - arr[500:].mean()),
                0.05,
                f"{mod_name}: seam DC step must be removed",
            )
            # Gap-aware (non-concatenated) path keeps the gap
            out_gap = proc_cls.crop_timedomain_interval(
                td, 0.0, 4.0, concatenate_gaps=False
            )
            self.assertEqual(
                len(out_gap[0]["Left"]["Integrity"]["packet_drop_gaps"]), 1
            )

            # 2. Bimodal beta: stronger 16 Hz + weaker 25 Hz
            t = np.arange(int(fs * 20.0)) / fs
            bimodal = (
                3.0 * np.sin(2 * np.pi * 16.0 * t)
                + 1.8 * np.sin(2 * np.pi * 25.0 * t)
                + rng.normal(0.0, 0.8, t.size)
            )
            td_bi = [
                {
                    "key": "BiRec",
                    "Left": {
                        "TimeDomainData": bimodal.tolist(),
                        "SampleRateInHz": fs,
                    },
                }
            ]
            auto = proc_cls.prepare_brainsense_beta_burst_and_trends(td_bi)[0]
            all_pks = auto["beta_peak"]["all_beta_peaks"]
            self.assertGreaterEqual(
                len(all_pks), 2, f"{mod_name}: both beta peaks must be fitted"
            )
            self.assertAlmostEqual(auto["beta_peak"]["cf"], 16.0, delta=1.5)
            hi_idx = int(
                np.argmin([abs(float(p["cf"]) - 25.0) for p in all_pks])
            )
            sel = proc_cls.prepare_brainsense_beta_burst_and_trends(
                td_bi, channel_params={0: {"selected_peak_idx": hi_idx}}
            )[0]
            self.assertAlmostEqual(sel["beta_peak"]["cf"], 25.0, delta=1.5)
            self.assertEqual(sel["beta_peak"]["selected_peak_idx"], hi_idx)
            self.assertAlmostEqual(
                sum(sel["percept_band"]) / 2.0,
                sel["beta_peak"]["cf"],
                delta=0.05,
            )
            self.assertIn("trend_all_cf", sel)
            # Labels for the switch and parsing back into an index
            opts = view_cls._build_target_peak_options(all_pks)
            self.assertEqual(opts[0], "Auto · Most Prominent")
            self.assertEqual(len(opts), len(all_pks) + 1)

            # 3. TF overlay uses marker dots, no horizontal line shapes
            spec = proc_cls.prepare_brainsense_timedomain_spectrogram(td_bi)
            captured = []
            view = view_cls()
            with patch(
                "streamlit.plotly_chart",
                side_effect=lambda fig, *a, _cap=captured, **kw: _cap.append(
                    fig
                ),
            ):
                view.display_brainsense_time_frequency_map(spec, "Spectrogram")
                view.display_brainsense_time_frequency_map(
                    spec, "Spectrogram", fooof_data=[sel]
                )
            self.assertEqual(len(captured), 2)
            for fig in captured:
                line_shapes = [
                    s for s in (fig.layout.shapes or []) if s.type == "line"
                ]
                self.assertEqual(
                    line_shapes,
                    [],
                    f"{mod_name}: no constant dashed peak line expected",
                )
                marker_traces = [
                    tr
                    for tr in fig.data
                    if getattr(tr, "mode", None) == "markers"
                ]
                self.assertGreaterEqual(
                    len(marker_traces),
                    1,
                    f"{mod_name}: time-resolved peak markers expected",
                )
                self.assertGreater(len(marker_traces[-1].x), 3)

    def test_pats_removes_full_pqrst_cycle_against_ground_truth(self):
        """
        Synthetic recording = known neural LFP + realistic P-QRS-T cardiac field (72 bpm, RR jitter, respiratory
        amplitude modulation, large T-wave at +330 ms). Continuous and Aggressive PATS must remove the P and T waves,
        not only the QRS spike (regression for the 25%-only diastolic template weight that left vertical stripes).
        """
        fs = 250.0
        rng = np.random.default_rng(1)
        N = int(60 * fs)
        t = np.arange(N) / fs
        w = np.cumsum(rng.normal(0, 1, N))
        w -= np.convolve(w, np.ones(250) / 250, "same")
        neural = (
            0.6 * w / np.std(w)
            + 0.6
            * np.sin(2 * np.pi * 20 * t)
            * (1 + np.sin(2 * np.pi * 0.3 * t))
            + 0.3 * rng.normal(0, 1, N)
        )
        tau = (np.arange(int(0.75 * fs)) - int(0.3 * fs)) / fs
        beat = (
            -0.6 * np.exp(-(((tau + 0.18) / 0.03) ** 2))
            + 12 * np.exp(-((tau / 0.012) ** 2))
            - 4 * np.exp(-(((tau - 0.03) / 0.015) ** 2))
            + 2.5 * np.exp(-(((tau - 0.33) / 0.06) ** 2))
        )
        ecg = np.zeros(N)
        tt = 0.5
        while tt < 59.5:
            ri = int(tt * fs)
            s = ri - int(0.3 * fs)
            e = min(N, s + beat.size)
            ecg[s:e] += (1 + 0.15 * np.sin(2 * np.pi * 0.25 * tt)) * beat[
                : e - s
            ]
            tt += 60 / 72 * (1 + 0.04 * rng.normal())
        x = neural + ecg

        for mod_name, pats_mod in [
            ("modular", importlib.import_module("pats")),
            ("deployment", _load_deploy_module("pats")),
        ]:
            pks = np.asarray(pats_mod.preflight_ecg_gate(x, fs=fs)["r_peaks"])
            self.assertGreaterEqual(len(pks), 68)
            pre, post = int(0.25 * fs), int(0.45 * fs)
            pk = pks[(pks - pre >= 0) & (pks + post < N)]
            t_wave = slice(pre + int(0.28 * fs), pre + int(0.40 * fs))
            for mode in ("continuous", "aggressive"):
                clean = pats_mod.run_pats(x, pks, fs=fs, template_mode=mode)[
                    "clean_signal"
                ]
                # DC (< 0.85 Hz) of the cardiac field is intentionally not
                # modelled (Percept LFP is AC-coupled)
                resid = (clean - neural) - np.mean(clean - neural)
                self.assertLess(
                    np.std(resid) / np.std(ecg),
                    0.25,
                    f"{mod_name}/{mode}: residual cardiac RMS too high",
                )
                self.assertGreater(
                    np.corrcoef(clean, neural)[0, 1],
                    0.90,
                    f"{mod_name}/{mode}: neural signal distorted",
                )
                locked = np.stack([resid[p - pre : p + post] for p in pk]).mean(
                    0
                )
                t_true = np.stack([ecg[p - pre : p + post] for p in pk]).mean(0)
                self.assertLess(
                    np.abs(locked[t_wave]).mean(),
                    0.25 * np.abs(t_true[t_wave]).mean(),
                    f"{mod_name}/{mode}: T-wave residue > 25% of true T-wave",
                )

    def test_wall_clock_time_interval_segments_and_gaps_multibout(self):
        """Verify wall-clock timeline segment & gap decomposition and interval
        cropping on a multi-bout packet-drop geometry:
        - 10,700 stored samples at 250 Hz (42.8s stored data)
        - 15-packet drop (3.00s missing) at sample_idx = 10,600 (t_raw = 42.4s)
        - True hardware wall-clock span = 45.8s:
        Seg 1 [Longest]: 0.0 – 42.4s (42.4s clean, 10,600 samples)
        Gap 1: 42.4 – 45.4s (3.0s missing, 15 packets)
        Seg 2: 45.4 – 45.8s (0.4s clean, 100 samples)
        """
        fs = 250.0
        n_samples = 10700
        sig = np.zeros(n_samples, dtype=float)
        sig[10600:] = 4.0  # DC step in trailing 0.4s segment after packet drop
        td_multibout = [
            {
                "key": "2025-06-02T09:13:41.000Z",
                "1-3-Left": {
                    "TimeDomainData": sig.tolist(),
                    "SampleRateInHz": fs,
                    "Integrity": {
                        "is_complete": False,
                        "status_badge": "15 pkt drop (3.00s)",
                        "total_samples": n_samples,
                        "missing_packets": 15,
                        "missing_duration_s": 3.0,
                        "stim_switch_gaps": [],
                        "packet_drop_gaps": [
                            {
                                "packet_idx": 211,
                                "sample_idx": 10600,
                                "time_s": 42.4,
                                "hw_time_s": 42.8,
                                "gap_ms": 3200.0,
                                "missing_ms": 3000.0,
                                "missing_packets": 15,
                            }
                        ],
                    },
                },
            }
        ]
        for mod_name, proc_cls in [
            ("modular", DataProcessor),
            ("deployment", deployment_main.DataProcessor),
        ]:
            s_info = proc_cls.compute_timedomain_segments_and_gaps(
                td_multibout[0]["1-3-Left"]
            )
            self.assertAlmostEqual(s_info["stored_dur_s"], 42.8, places=2)
            self.assertAlmostEqual(s_info["missing_dur_s"], 3.0, places=2)
            self.assertAlmostEqual(s_info["wall_dur_s"], 45.8, places=2)
            self.assertEqual(len(s_info["gaps"]), 1)
            self.assertAlmostEqual(
                s_info["gaps"][0]["wall_start_s"], 42.4, places=2
            )
            self.assertAlmostEqual(
                s_info["gaps"][0]["wall_end_s"], 45.4, places=2
            )
            self.assertEqual(len(s_info["segments"]), 2)
            self.assertAlmostEqual(
                s_info["segments"][0]["wall_start_s"], 0.0, places=2
            )
            self.assertAlmostEqual(
                s_info["segments"][0]["wall_end_s"], 42.4, places=2
            )
            self.assertAlmostEqual(
                s_info["segments"][0]["dur_s"], 42.4, places=2
            )
            self.assertAlmostEqual(
                s_info["segments"][1]["wall_start_s"], 45.4, places=2
            )
            self.assertAlmostEqual(
                s_info["segments"][1]["wall_end_s"], 45.8, places=2
            )
            self.assertAlmostEqual(
                s_info["segments"][1]["dur_s"], 0.4, places=2
            )
            self.assertEqual(s_info["longest_segment"]["seg_idx"], 1)

            # Cropping to Longest Gap-Free Segment (0.0 – 42.4s) yields 10,600
            # samples and 0 gaps
            clean_crop = proc_cls.crop_timedomain_interval(
                td_multibout, 0.0, 42.4, concatenate_gaps=False
            )
            ch_clean = clean_crop[0]["1-3-Left"]
            self.assertEqual(len(ch_clean["TimeDomainData"]), 10600)
            self.assertEqual(ch_clean["Integrity"]["packet_drop_gaps"], [])
            self.assertTrue(ch_clean["Integrity"]["is_complete"])
            self.assertEqual(
                ch_clean["Integrity"]["status_badge"], "100% Complete"
            )

            # Full Recording Span (0.0 – 45.8s) retains all 10,700 samples and
            # the 3.0s gap
            full_crop = proc_cls.crop_timedomain_interval(
                td_multibout, 0.0, 45.8, concatenate_gaps=False
            )
            ch_full = full_crop[0]["1-3-Left"]
            self.assertEqual(len(ch_full["TimeDomainData"]), 10700)
            self.assertEqual(len(ch_full["Integrity"]["packet_drop_gaps"]), 1)
            self.assertFalse(ch_full["Integrity"]["is_complete"])

            # Downstream Spectrogram & Scalogram on unconcatenated Full
            # Recording (True Hardware Timeline):
            # computed per segment with NaN blanking across [42.4s, 45.4s]
            spec_full = proc_cls.prepare_brainsense_timedomain_spectrogram(
                full_crop, interval=2
            )[0]
            self.assertEqual(len(spec_full["gap_windows"]), 1)
            self.assertAlmostEqual(
                spec_full["gap_windows"][0]["wall_start_s"], 42.4, places=2
            )
            self.assertAlmostEqual(
                spec_full["gap_windows"][0]["wall_end_s"], 45.4, places=2
            )
            gap_cols_stft = (spec_full["t"] >= 42.4) & (spec_full["t"] < 45.4)
            self.assertTrue(
                np.any(gap_cols_stft),
                f"{mod_name}: STFT must have columns spanning the 3.0s gap",
            )
            self.assertTrue(
                np.all(np.isnan(spec_full["Sxx"][:, gap_cols_stft])),
                f"{mod_name}: STFT gap columns must be NaN",
            )
            self.assertTrue(
                np.all(np.isfinite(spec_full["Sxx"][:, spec_full["t"] < 42.0])),
                f"{mod_name}: Seg 1 STFT must be finite",
            )
            self.assertTrue(
                np.all(
                    np.isfinite(spec_full["Sxx"][:, spec_full["t"] >= 45.4])
                ),
                f"{mod_name}: Seg 2 STFT must be finite",
            )
            self.assertEqual(len(spec_full["short_segments"]), 1)
            self.assertAlmostEqual(
                spec_full["short_segments"][0]["effective_df_hz"],
                2.50,
                places=2,
            )

            scal_full = proc_cls.prepare_brainsense_timedomain_scalogram(
                full_crop, wavelet="cmor1.5-1.0", interval=2
            )[0]
            self.assertEqual(len(scal_full["gap_windows"]), 1)
            self.assertAlmostEqual(
                scal_full["t"][-1], 45.8 - 1.0 / 250.0, places=2
            )
            gap_cols_cwt = (scal_full["t"] >= 42.4) & (scal_full["t"] < 45.4)
            self.assertTrue(
                np.any(gap_cols_cwt),
                f"{mod_name}: CWT must have columns spanning the 3.0s gap",
            )
            self.assertTrue(
                np.all(np.isnan(scal_full["Sxx"][:, gap_cols_cwt])),
                f"{mod_name}: CWT gap columns must be NaN",
            )
            self.assertTrue(
                np.all(np.isfinite(scal_full["Sxx"][:, scal_full["t"] < 42.0])),
                f"{mod_name}: Seg 1 CWT must be finite",
            )
            self.assertTrue(
                np.all(
                    np.isfinite(scal_full["Sxx"][:, scal_full["t"] > 45.45])
                ),
                f"{mod_name}: Seg 2 CWT must be finite",
            )

            tr_t_e, _, _ = DataView._compute_tf_beta_peak_track(
                scal_full["f"],
                scal_full["t"],
                scal_full["Sxx"],
                is_scalogram=True,
            )
            self.assertFalse(
                np.any((tr_t_e >= 42.4) & (tr_t_e <= 45.4)),
                "No Beta peak track dots inside NaN gap",
            )

            # Full Recording Span (0.0 – 45.8s) with concatenate_gaps=True
            # stitches and DC-aligns at 42.4s
            concat_crop = proc_cls.crop_timedomain_interval(
                td_multibout, 0.0, 45.8, concatenate_gaps=True
            )
            ch_concat = concat_crop[0]["1-3-Left"]
            self.assertEqual(len(ch_concat["TimeDomainData"]), 10700)
            self.assertEqual(ch_concat["Integrity"]["packet_drop_gaps"], [])
            self.assertEqual(ch_concat["ConcatenatedSeamsSec"], [42.4])
            arr_c = np.asarray(ch_concat["TimeDomainData"])
            self.assertAlmostEqual(
                float(arr_c[:10600].mean()),
                float(arr_c[10600:].mean()),
                places=5,
            )

            spec_concat = proc_cls.prepare_brainsense_timedomain_spectrogram(
                concat_crop, interval=2
            )[0]
            self.assertEqual(spec_concat["gap_windows"], [])
            self.assertEqual(spec_concat["concatenated_seams_sec"], [42.4])
            self.assertTrue(np.all(np.isfinite(spec_concat["Sxx"])))

    def test_multi_recording_session_stitching_preserves_intra_section_gaps(
        self,
    ):
        """Verify multi-recording session stitching on synthetic Percept recordings:
        1. annotate_consecutive_restart_rows annotates rapid restarts (<=60s
           pause on same channel).
        2. stitch_timedomain_recordings merges consecutive recordings of the
           same channel in chronological order while strictly preserving all
           internal packet drops inside each section AND inserting explicit
           recording_stitch_gaps + StitchedRecordingStarts markers.
        3. StitchedRecordingStarts and vertical dashed recording-start markers
           survive both Reconstructed (concatenate_gaps=False) and Concatenated
           (concatenate_gaps=True) modes.
        """
        rng = np.random.default_rng(20250602)

        def _make_bilateral_bstd_pair(
            first_dt: str,
            start_tick_ms: int,
            n_pkts: int,
            *,
            start_seq: int = 1000,
            drops: dict[int, tuple[int, int]] | None = None,
        ) -> list[dict]:
            drops = drops or {}
            ticks: list[int] = []
            seqs: list[int] = []
            psizes = [50] * n_pkts
            cur_tick = start_tick_ms
            cur_seq = start_seq
            for pkt_i in range(n_pkts):
                ticks.append(cur_tick)
                seqs.append(cur_seq)
                extra_ms, extra_seq = drops.get(pkt_i, (0, 0))
                cur_tick += 200 + extra_ms
                cur_seq += 1 + extra_seq
            n_samp = 50 * n_pkts
            t = np.arange(n_samp, dtype=float) / 250.0
            left_sig = (
                4.0 * np.sin(2.0 * np.pi * 18.0 * t)
                + rng.normal(0.0, 0.4, size=n_samp)
            ).tolist()
            right_sig = (
                3.5 * np.cos(2.0 * np.pi * 20.0 * t)
                + rng.normal(0.0, 0.4, size=n_samp)
            ).tolist()
            ticks_csv = ",".join(str(x) for x in ticks)
            seqs_csv = ",".join(str(x) for x in seqs)
            psizes_csv = ",".join(str(x) for x in psizes)
            return [
                {
                    "FirstPacketDateTime": first_dt,
                    "Channel": "ONE_THREE_LEFT",
                    "SampleRateInHz": 250.0,
                    "TicksInMses": ticks_csv,
                    "GlobalSequences": seqs_csv,
                    "GlobalPacketSizes": psizes_csv,
                    "TimeDomainData": left_sig,
                },
                {
                    "FirstPacketDateTime": first_dt,
                    "Channel": "ONE_THREE_RIGHT",
                    "SampleRateInHz": 250.0,
                    "TicksInMses": ticks_csv,
                    "GlobalSequences": seqs_csv,
                    "GlobalPacketSizes": psizes_csv,
                    "TimeDomainData": right_sig,
                },
            ]

        btd_all = (
            _make_bilateral_bstd_pair("2025-06-02T09:05:00.000Z", 100000, 10)
            + _make_bilateral_bstd_pair("2025-06-02T09:08:08.000Z", 290000, 40)
            + _make_bilateral_bstd_pair("2025-06-02T09:09:36.000Z", 305600, 20)
            + _make_bilateral_bstd_pair("2025-06-02T09:11:00.000Z", 434000, 20)
            + _make_bilateral_bstd_pair("2025-06-02T09:12:24.200Z", 550200, 141)
            + _make_bilateral_bstd_pair("2025-06-02T09:13:00.000Z", 586000, 24)
            + _make_bilateral_bstd_pair(
                "2025-06-02T09:13:40.400Z",
                626400,
                214,
                drops={207: (400, 2), 211: (3000, 15)},
            )
        )
        raw_json = {
            "SessionDate": "2025-06-02T09:30:00Z",
            "BrainSenseTimeDomain": btd_all,
        }

        for mod_name, proc_cls, model_cls in [
            ("modular", DataProcessor, DataModel),
            (
                "deployment",
                deployment_main.DataProcessor,
                deployment_main.DataModel,
            ),
        ]:
            m_inst = model_cls()
            m_inst._json_data = raw_json
            df_records = m_inst.get_brainsense_timedomain_records()
            self.assertIn("Recording", df_records.columns)
            self.assertEqual(df_records.iloc[0]["Recording"], 1)

            # Recording 3 (09:09:36) is a +7.6s restart after Rec 2
            self.assertIn(
                "Restart (+7.6s after Rec 2)",
                df_records.iloc[2]["Integrity"],
            )
            # Recording 6 (09:13:00) is a +7.6s restart after Rec 5
            self.assertIn(
                "Restart (+7.6s after Rec 5)",
                df_records.iloc[5]["Integrity"],
            )
            # Recording 7 (09:13:40.4) is a +35.6s restart after Rec 6 and
            # ALSO has 17 pkts / 3.40s internal drops
            self.assertIn(
                "17 pkt drop (3.40s)", df_records.iloc[6]["Integrity"]
            )
            self.assertIn(
                "Restart (+35.6s after Rec 6)",
                df_records.iloc[6]["Integrity"],
            )

            # Select Rec #5 (28.20s clean), Rec #6 (4.80s clean), Rec #7 (42.80s
            # stored + 3.40s internal drops)
            sel_df = df_records.iloc[4:7].copy()
            td_prepared = proc_cls.filter_brainsense_timedomain(
                btd_all, sel_df, None, {}, raw_json=raw_json
            )
            self.assertEqual(len(td_prepared), 3)

            # Stitch the 3 bilateral recordings onto a single timeline per
            # hemisphere channel
            stitched = proc_cls.stitch_timedomain_recordings(td_prepared)
            self.assertEqual(
                len(stitched),
                1,
                f"{mod_name}: 3 recordings must stitch into 1 combined record",
            )
            self.assertIn("1-3-Left", stitched[0])
            self.assertIn("1-3-Right", stitched[0])
            ch_obj = stitched[0]["1-3-Left"]
            ch_integ = ch_obj["Integrity"]

            # Stored samples: 7050 (28.2s) + 1200 (4.8s) + 10700 (42.8s) = 18950
            self.assertEqual(len(ch_obj["TimeDomainData"]), 18950)
            # Intra-section packet drops from Rec #7 MUST be preserved
            self.assertEqual(len(ch_integ["packet_drop_gaps"]), 2)
            self.assertEqual(
                ch_integ["packet_drop_gaps"][0]["sample_idx"], 18650
            )
            self.assertAlmostEqual(
                ch_integ["packet_drop_gaps"][0]["missing_ms"] / 1000.0,
                0.40,
                places=2,
            )
            self.assertEqual(
                ch_integ["packet_drop_gaps"][1]["sample_idx"], 18850
            )
            self.assertAlmostEqual(
                ch_integ["packet_drop_gaps"][1]["missing_ms"] / 1000.0,
                3.00,
                places=2,
            )

            # Inter-recording stitch gaps: 2 stitch boundaries (+7.60s at sample
            # 7050, +35.60s at sample 8250)
            self.assertEqual(len(ch_integ["recording_stitch_gaps"]), 2)
            self.assertEqual(
                ch_integ["recording_stitch_gaps"][0]["sample_idx"], 7050
            )
            self.assertAlmostEqual(
                ch_integ["recording_stitch_gaps"][0]["missing_ms"],
                0.0,
                places=2,
            )
            self.assertAlmostEqual(
                ch_integ["recording_stitch_gaps"][0]["inter_gap_s"],
                7.60,
                places=2,
            )
            self.assertEqual(
                ch_integ["recording_stitch_gaps"][1]["sample_idx"], 8250
            )
            self.assertAlmostEqual(
                ch_integ["recording_stitch_gaps"][1]["missing_ms"],
                0.0,
                places=2,
            )
            self.assertAlmostEqual(
                ch_integ["recording_stitch_gaps"][1]["inter_gap_s"],
                35.60,
                places=2,
            )

            # StitchedRecordingStarts has 2 new section starts
            starts = ch_obj["StitchedRecordingStarts"]
            self.assertEqual(len(starts), 2)
            self.assertEqual(starts[0]["rec_label"], "Rec 6")
            self.assertAlmostEqual(starts[0]["wall_t_sec"], 28.20, places=2)
            self.assertAlmostEqual(starts[0]["raw_t_sec"], 28.20, places=2)
            self.assertAlmostEqual(starts[0]["inter_gap_s"], 7.60, places=2)
            self.assertEqual(starts[1]["rec_label"], "Rec 7")
            self.assertAlmostEqual(starts[1]["wall_t_sec"], 33.00, places=2)
            self.assertAlmostEqual(starts[1]["raw_t_sec"], 33.00, places=2)
            self.assertAlmostEqual(starts[1]["inter_gap_s"], 35.60, places=2)

            # Total plotted wall duration = 75.80s stored + 3.40s intra-section
            # packet drops + 0.0s stitch stretch = 79.20s
            s_info = proc_cls.compute_timedomain_segments_and_gaps(ch_obj)
            self.assertAlmostEqual(s_info["wall_dur_s"], 79.20, places=2)
            self.assertEqual(len(s_info["gaps"]), 4)
            self.assertEqual(len(s_info["segments"]), 5)

            # Cropping with concatenate_gaps=False preserves
            # StitchedRecordingStarts & recording_stitch_gaps
            crop_wall = proc_cls.crop_timedomain_interval(
                stitched, 0.0, 79.2, concatenate_gaps=False
            )
            ch_wall = crop_wall[0]["1-3-Left"]
            self.assertEqual(len(ch_wall["StitchedRecordingStarts"]), 2)
            self.assertEqual(
                len(ch_wall["Integrity"]["recording_stitch_gaps"]), 2
            )
            self.assertEqual(len(ch_wall["Integrity"]["packet_drop_gaps"]), 2)

            spec_wall = proc_cls.prepare_brainsense_timedomain_spectrogram(
                crop_wall, interval=2
            )[0]
            self.assertEqual(len(spec_wall["gap_windows"]), 4)
            self.assertEqual(len(spec_wall["stitched_recording_starts"]), 2)

            # Cropping with concatenate_gaps=True preserves
            # StitchedRecordingStarts (at raw_t_sec = 28.20s, 33.00s)
            crop_concat = proc_cls.crop_timedomain_interval(
                stitched, 0.0, 79.2, concatenate_gaps=True
            )
            ch_concat = crop_concat[0]["1-3-Left"]
            self.assertEqual(len(ch_concat["StitchedRecordingStarts"]), 2)
            self.assertAlmostEqual(
                ch_concat["StitchedRecordingStarts"][0]["raw_t_sec"],
                28.20,
                places=2,
            )
            self.assertAlmostEqual(
                ch_concat["StitchedRecordingStarts"][1]["raw_t_sec"],
                33.00,
                places=2,
            )
            spec_concat = proc_cls.prepare_brainsense_timedomain_spectrogram(
                crop_concat, interval=2
            )[0]
            self.assertEqual(len(spec_concat["stitched_recording_starts"]), 2)

    def test_indefinite_streaming_paired_subpackets_and_virtual_rings(self):
        """Verify:
        1. Parity-aware paired sub-packet audit in IndefiniteStreaming (where
           each 250ms tick is transmitted as two sub-packets [38, 24/25] sharing
           the same TicksInMses).
        2. Virtual Adjacent Ring Montage Reconstruction (0-1, 1-2, 2-3 from 0-3,
           1-3, 0-2) and Kirchhoff loop conservation (0-1)+(1-2)+(2-3) == (0-3).
        """
        kept_packets = [
            (0, 1000, 38),
            (1, 1000, 24),
            (2, 1250, 38),
            (3, 1250, 25),
            (4, 1500, 38),
            # Drop 1: seqs 5, 6, 7 missing (odd+even+odd = 24+38+24 = 86 samples)
            (8, 2000, 38),
            (9, 2000, 24),
            (10, 2250, 38),
            (11, 2250, 25),
            # Drop 2: seqs 12, 13, 14 missing (even+odd+even = 38+24+38 = 100 samples)
            (15, 2750, 24),
            (16, 3000, 38),
            (17, 3000, 24),
            (18, 3250, 38),
            # Drop 3: seqs 19, 20 missing (odd+even = 24+38 = 62 samples)
            (21, 3500, 24),
            (22, 3750, 38),
            (23, 3750, 24),
        ]
        seqs_csv = ",".join(str(p[0]) for p in kept_packets)
        ticks_csv = ",".join(str(p[1]) for p in kept_packets)
        psizes_csv = ",".join(str(p[2]) for p in kept_packets)
        n_samp = sum(p[2] for p in kept_packets)
        t = np.arange(n_samp, dtype=float) / 250.0

        indef_all: list[dict] = []
        for hemi_idx, side in enumerate(("LEFT", "RIGHT")):
            phase = 0.35 * hemi_idx
            phi_0 = 5.0 * np.sin(2.0 * np.pi * 14.0 * t + phase)
            phi_1 = 3.2 * np.sin(2.0 * np.pi * 20.0 * t + 0.4 + phase)
            phi_2 = 2.1 * np.cos(2.0 * np.pi * 17.0 * t + 0.8 + phase)
            phi_3 = 1.4 * np.sin(2.0 * np.pi * 9.0 * t + 1.1 + phase)
            ch_signals = [
                (f"ZERO_THREE_{side}", phi_0 - phi_3),
                (f"ONE_THREE_{side}", phi_1 - phi_3),
                (f"ZERO_TWO_{side}", phi_0 - phi_2),
            ]
            for ch_name, sig in ch_signals:
                indef_all.append(
                    {
                        "FirstPacketDateTime": "2025-06-02T10:00:00.000Z",
                        "Channel": ch_name,
                        "SampleRateInHz": 250.0,
                        "GlobalSequences": seqs_csv,
                        "TicksInMses": ticks_csv,
                        "GlobalPacketSizes": psizes_csv,
                        "TimeDomainData": sig.tolist(),
                    }
                )

        raw_json = {
            "SessionDate": "2025-06-02T10:05:00Z",
            "IndefiniteStreaming": indef_all,
        }
        self.assertEqual(len(indef_all), 6)

        for mod_name, proc_cls, model_cls in [
            ("modular", DataProcessor, DataModel),
            (
                "deployment",
                deployment_main.DataProcessor,
                deployment_main.DataModel,
            ),
        ]:
            # 1. Verify paired sub-packet parity-aware missing duration
            rep = proc_cls.audit_timedomain_record_integrity(
                indef_all[0], modality="IndefiniteStreaming"
            )
            self.assertEqual(
                rep["missing_packets"],
                8,
                f"{mod_name}: expected 8 missing sub-packets",
            )
            # True missing samples: 86 + 100 + 62 = 248 samples = 0.992s
            self.assertAlmostEqual(rep["missing_duration_s"], 0.992, places=3)
            self.assertEqual(len(rep["packet_drop_gaps"]), 3)
            self.assertAlmostEqual(
                rep["packet_drop_gaps"][0]["missing_ms"], 344.0, places=2
            )
            self.assertAlmostEqual(
                rep["packet_drop_gaps"][1]["missing_ms"], 400.0, places=2
            )
            self.assertAlmostEqual(
                rep["packet_drop_gaps"][2]["missing_ms"], 248.0, places=2
            )

            # 2. Verify Virtual Ring Montage reconstruction & Kirchhoff loop
            m_inst = model_cls()
            m_inst._json_data = raw_json
            df_indef = m_inst.get_indefinite_streaming_records()
            td_indef = proc_cls.filter_brainsense_timedomain(
                indef_all, df_indef, None, {}, raw_json=raw_json
            )
            self.assertEqual(len(td_indef), 1)

            virt_records = (
                m_inst.reconstruct_indefinite_streaming_virtual_rings(td_indef)
            )
            self.assertEqual(len(virt_records), 1)
            rec0 = virt_records[0]
            for side in ("Left", "Right"):
                self.assertIn(f"0-1-{side} (Virtual)", rec0)
                self.assertIn(f"1-2-{side} (Virtual)", rec0)
                self.assertIn(f"2-3-{side} (Virtual)", rec0)

                arr_03 = np.asarray(
                    rec0[f"0-3-{side}"]["TimeDomainData"], dtype=float
                )
                arr_13 = np.asarray(
                    rec0[f"1-3-{side}"]["TimeDomainData"], dtype=float
                )
                arr_02 = np.asarray(
                    rec0[f"0-2-{side}"]["TimeDomainData"], dtype=float
                )

                arr_01_v = np.asarray(
                    rec0[f"0-1-{side} (Virtual)"]["TimeDomainData"], dtype=float
                )
                arr_12_v = np.asarray(
                    rec0[f"1-2-{side} (Virtual)"]["TimeDomainData"], dtype=float
                )
                arr_23_v = np.asarray(
                    rec0[f"2-3-{side} (Virtual)"]["TimeDomainData"], dtype=float
                )

                np.testing.assert_allclose(arr_01_v, arr_03 - arr_13, atol=1e-5)
                np.testing.assert_allclose(
                    arr_12_v, arr_02 - arr_03 + arr_13, atol=1e-5
                )
                np.testing.assert_allclose(arr_23_v, arr_03 - arr_02, atol=1e-5)
                # Kirchhoff loop sum check: (0-1) + (1-2) + (2-3) == (0-3)
                np.testing.assert_allclose(
                    arr_01_v + arr_12_v + arr_23_v, arr_03, atol=1e-5
                )


def _load_deploy_module(name):
    path = os.path.join(parent_dir, "deployment", "dbs-json", f"{name}.py")
    if not os.path.exists(path):
        path = os.path.join(
            parent_dir, "deployment", "dbs-json", "dsp", f"{name}.py"
        )
    spec_d = importlib.util.spec_from_file_location(f"_deploy_{name}", path)
    mod = importlib.util.module_from_spec(spec_d)
    spec_d.loader.exec_module(mod)
    return mod


if __name__ == "__main__":
    unittest.main()
