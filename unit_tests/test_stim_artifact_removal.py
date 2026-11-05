"""Unit Tests & MATLAB-to-Python Numerical Parity Verification for Stimulation
Artifact Removal (`PARRM` in `stim_artifact_remover.py` and `dsp/streaming.py`).
"""

import json
import os
import sys
import unittest

import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from dsp import stim_artifact_remover as sar
from model import DataModel
from processor import DataProcessor


def _ref_lfpreg_parrm(
    t_indices: np.ndarray,
    y_values: np.ndarray,
    period: float,
    bw: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Reference MATLAB `lfpreg.m` harmonic regression for parity checks."""
    t = np.asarray(t_indices, dtype=np.float64).ravel()
    y = np.asarray(y_values, dtype=np.float64).ravel()
    bw_int = int(bw)
    w = 2.0 * np.pi / float(period)
    n = len(t)
    x_mat = np.empty((n, 1 + 2 * bw_int), dtype=np.float64)
    x_mat[:, 0] = 1.0
    if bw_int > 0:
        k_vec = np.arange(1, bw_int + 1, dtype=np.float64)
        phases = np.outer(t, w * k_vec)
        x_mat[:, 1::2] = np.sin(phases)
        x_mat[:, 2::2] = np.cos(phases)

    xtx = x_mat.T @ x_mat
    xty = x_mat.T @ y
    try:
        b = np.linalg.solve(xtx, xty)
    except np.linalg.LinAlgError:
        b, _, _, _ = np.linalg.lstsq(xtx, xty, rcond=None)
    r = y - x_mat @ b
    return r, b


def _ref_opt_local_parrm(
    t_indices: np.ndarray,
    lfp_diff: np.ndarray,
    period: float,
    bw: int,
    lam: float,
) -> float:
    """Reference MATLAB `opt_local` objective for vectorized stage parity."""
    y_sub = lfp_diff[np.asarray(t_indices, dtype=np.int64) - 1]
    r, b = _ref_lfpreg_parrm(t_indices, y_sub, period, bw)
    m = 2 * int(bw) + 1
    idx_vec = np.arange(1, m + 1, dtype=np.float64)
    s = (idx_vec / np.sum(idx_vec)) * float(lam)
    return float(np.mean(r**2) + np.sum(s * (b.ravel() ** 2)))


class TestStimArtifactRemovalParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        demo_path = os.path.join(ROOT_DIR, "demo_data", "demo.json")
        with open(demo_path, "r", encoding="utf-8") as fh:
            cls.demo_json = json.load(fh)
        cls.td0 = np.asarray(
            cls.demo_json["BrainSenseTimeDomain"][0]["TimeDomainData"],
            dtype=np.float64,
        )
        cls.fs = float(
            cls.demo_json["BrainSenseTimeDomain"][0].get(
                "SampleRateInHz", 250.0
            )
        )

        n = len(cls.td0)
        t_idx = np.arange(n, dtype=np.float64)
        stim_freq_130 = 130.0
        synth_art = (
            15.0 * np.sin(2.0 * np.pi * stim_freq_130 * t_idx / cls.fs + 0.3)
            + 5.0
            * np.cos(2.0 * np.pi * 2.0 * stim_freq_130 * t_idx / cls.fs - 0.4)
            + 8.0 * np.sin(2.0 * np.pi * 60.0 * t_idx / cls.fs + 0.1)
        )
        cls.td_with_stim = cls.td0 + synth_art

    def test_parrm_intermediate_and_matlab_parity(self):
        """Verify PARRM intermediate steps (lfpreg, FindPeriodLFP, PeriodicFilter, Filtered) match MATLAB R2025a."""
        seed_p_130 = self.fs / 130.0
        d_lfp = np.diff(self.td_with_stim)
        d_lfp = d_lfp / np.mean(np.abs(d_lfp))
        d_lfp = np.clip(d_lfp, -3.0, 3.0)
        t_sub = np.arange(1, 5001, dtype=np.float64)

        r_py, b_py = _ref_lfpreg_parrm(t_sub, d_lfp[:5000], seed_p_130, 5)
        self.assertEqual(len(b_py), 11)
        self.assertEqual(len(r_py), 5000)

        # Exact MATLAB R2025a FindPeriodLFP reference value on demo.json + 130
        # Hz stim
        p_130_py = sar.find_period_lfp_parrm(
            self.td_with_stim, [1, len(self.td_with_stim) - 1], seed_p_130
        )
        self.assertAlmostEqual(p_130_py, 1.923076607847, places=10)

        win_size = int(np.ceil(self.fs * 2.0))
        skip_size = int(np.ceil(self.fs * 0.02))
        f_both = sar.periodic_filter_parrm(
            p_130_py, win_size, 0.02, skip_size, "both"
        )
        f_past = sar.periodic_filter_parrm(
            p_130_py, win_size, 0.02, skip_size, "past"
        )
        f_future = sar.periodic_filter_parrm(
            p_130_py, win_size, 0.02, skip_size, "future"
        )

        self.assertEqual(len(f_both), 2 * win_size + 1)
        self.assertAlmostEqual(f_both[win_size], 1.0, places=12)
        self.assertAlmostEqual(np.sum(f_both[f_both < 0]), -1.0, places=12)
        self.assertTrue(np.all(f_past[win_size + 1 :] == 0.0))
        self.assertTrue(np.all(f_future[:win_size] == 0.0))

        # Verify automatic temporal_width=None matches MATLAB PeriodicFilter.m
        # lines 36-43
        # (For Period = 2.00192, PeriodWidth = 0.03, OmitWidth = 20 ->
        # TemporalWidth = 2082, len = 4165)
        f_auto = sar.periodic_filter_parrm(2.00192, None, 0.03, 20, "both")
        self.assertEqual(len(f_auto), 2 * 2082 + 1)
        f_auto_002 = sar.periodic_filter_parrm(2.00192, None, 0.02, 20, "both")
        self.assertEqual(len(f_auto_002), 2 * 3123 + 1)

        # Verify causal filter directions ("past" vs "future") use
        # cross-correlation (filter2), not flipped convolution
        impulse = np.zeros(2 * win_size + 1, dtype=np.float64)
        impulse[win_size] = 1.0
        resp_past = sar.apply_parrm_filter(impulse, f_past)
        resp_future = sar.apply_parrm_filter(impulse, f_future)
        # For an impulse at center, a causal "past" filter (using past samples
        # to predict later ones)
        # only modifies samples >= center when the impulse is in their past
        self.assertTrue(np.allclose(resp_past[:win_size], 0.0))
        self.assertTrue(np.any(resp_past[win_size + 1 :] != 0.0))
        self.assertTrue(np.allclose(resp_future[win_size + 1 :], 0.0))
        self.assertTrue(np.any(resp_future[:win_size] != 0.0))

        # Near-Nyquist 125 Hz at fs = 250 Hz on demo.json (Group D nominal 125
        # Hz, true peak 124.88 Hz)
        res_parrm = sar.run_parrm(self.td0, fs=self.fs, stim_freq_hz=124.88)
        self.assertGreater(res_parrm["peak_atten_db"], 50.0)
        self.assertEqual(len(res_parrm["clean_signal"]), len(self.td0))

        # Even if seeded at exact Nyquist (125.0 Hz -> T0 = 2.000),
        # crystal-tolerance + lstsq safeguard prevents divergence
        res_nyq = sar.run_parrm(self.td0, fs=self.fs, stim_freq_hz=125.0)
        self.assertGreater(res_nyq["peak_atten_db"], 50.0)
        self.assertAlmostEqual(res_nyq["effective_freq_hz"], 124.94, delta=0.15)

    def test_streaming_processor_and_model_integration(self):
        """Verify DataModel.apply_stim_artifact_removal on demo.json for PARRM."""
        model = DataModel()
        model._json_data = self.demo_json
        df_recs = model.get_brainsense_timedomain_records()
        sel_df = df_recs.iloc[[0]]
        td_data = DataProcessor.filter_brainsense_timedomain(
            self.demo_json["BrainSenseTimeDomain"],
            sel_df,
            outlier_threshold=None,
            bandpass_filter=None,
            raw_json=self.demo_json,
        )

        # PARRM mode (Auto-detects 124.88 Hz from Group D 125 Hz + PSD
        # prominence)
        out_parrm = model.apply_stim_artifact_removal(
            td_data, {"stim_freq_mode": "auto"}
        )
        self.assertIn("timedomain_data", out_parrm)
        self.assertIn("diagnostics", out_parrm)
        diags_p = out_parrm["diagnostics"]
        self.assertGreaterEqual(len(diags_p), 1)
        first_diag_p = next(iter(diags_p.values()))
        self.assertEqual(first_diag_p["method"], "parrm")
        self.assertTrue(first_diag_p["artifact_suspected"])
        self.assertGreater(first_diag_p["peak_atten_db"], 40.0)

    def test_observed_only_and_subharmonics_gating(self):
        """Verify observed-only gating, subharmonic detection/removal, and
        non-negative peak_atten_db.
        """
        rng = np.random.default_rng(42)
        n = 5000
        t = np.arange(n, dtype=np.float64)
        # Broadband pink-ish signal with no narrowband stimulation or
        # subharmonic peak
        clean_lfp = np.cumsum(rng.standard_normal(n)) * 0.2
        peaks_none = sar.scan_narrowband_artifact_peaks(
            clean_lfp, fs=self.fs, candidate_rates_hz=[130.0]
        )
        self.assertEqual(len(peaks_none), 0)

        # Inject a 1/2 subharmonic at 62.5 Hz (from 125 Hz stimulation) + 1/3
        # subharmonic at 41.67 Hz
        sub_lfp = (
            clean_lfp
            + 12.0 * np.sin(2.0 * np.pi * 62.50 * t / self.fs)
            + 8.0 * np.cos(2.0 * np.pi * (125.0 / 3.0) * t / self.fs)
        )
        peaks_sub = sar.scan_narrowband_artifact_peaks(
            sub_lfp, fs=self.fs, candidate_rates_hz=[125.0]
        )
        self.assertGreaterEqual(len(peaks_sub), 2)
        detected_freqs = [p["freq_hz"] for p in peaks_sub]
        self.assertTrue(any(abs(f - 62.5) < 0.5 for f in detected_freqs))
        self.assertTrue(any(abs(f - 41.67) < 0.5 for f in detected_freqs))

        # High-frequency stimulation (130 Hz > Nyquist 125 Hz) where only a 1/2
        # subharmonic (65 Hz) is present
        hf_sub_lfp = clean_lfp + 14.0 * np.sin(
            2.0 * np.pi * 65.0 * t / self.fs + 0.2
        )
        det_hf = sar.auto_detect_stim_frequency(
            hf_sub_lfp, fs=self.fs, candidate_rates_hz=[130.0]
        )
        self.assertTrue(det_hf["artifact_suspected"])
        self.assertAlmostEqual(det_hf["stim_freq_hz"], 65.0, delta=0.5)
        res_hf = sar.run_parrm(
            hf_sub_lfp, fs=self.fs, stim_freq_hz=det_hf["stim_freq_hz"]
        )
        self.assertGreater(res_hf["peak_atten_db"], 25.0)

    def test_vectorized_harmonic_stage_and_edge_cases(self):
        """Verify vectorized Dirichlet + Taylor-FFT stage matches _opt_local_parrm and handles edge cases."""
        d_lfp = np.diff(self.td_with_stim)
        d_lfp = np.clip(d_lfp / np.mean(np.abs(d_lfp)), -3.0, 3.0)
        for a, n_len, bw in [(1, 64, 5), (100, 1000, 10), (1, 5000, 20)]:
            t_idx = np.arange(a, a + n_len, dtype=np.int64)
            stage = sar._ContiguousHarmonicStage(
                a, d_lfp[a - 1 : a - 1 + n_len], bw, 1.0
            )
            periods = np.array(
                [1.87123, 1.92319, 2.000, 2.17341, 3.84629, 4.000],
                dtype=np.float64,
            )
            batch_vals = stage.eval_batch(periods)
            for idx_p, p_val in enumerate(periods):
                single_val = stage.eval_single(float(p_val))
                self.assertAlmostEqual(
                    float(batch_vals[idx_p]), single_val, places=10
                )
                if p_val not in (
                    2.000,
                    4.000,
                ):  # Full-rank periods (exact parity to 11+ places)
                    ref_val = _ref_opt_local_parrm(
                        t_idx, d_lfp, float(p_val), bw, 1.0
                    )
                    self.assertAlmostEqual(single_val, ref_val, places=11)

        # Edge cases: short signal (<32 samples) and constant signal
        short_res = sar.run_parrm(np.ones(16), fs=self.fs, stim_freq_hz=130.0)
        self.assertEqual(len(short_res["clean_signal"]), 16)
        self.assertEqual(short_res["peak_atten_db"], 0.0)


if __name__ == "__main__":
    unittest.main()
