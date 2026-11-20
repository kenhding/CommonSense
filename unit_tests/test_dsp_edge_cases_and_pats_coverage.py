"""DSP Edge Cases, Numerical Invariants & Deep PATS/DSP Coverage."""

import copy
from datetime import datetime, timedelta, timezone
import os
import sys
import unittest

import numpy as np
import pandas as pd

_UNIT_DIR = os.path.dirname(os.path.abspath(__file__))
_DBS_JSON_DIR = os.path.dirname(_UNIT_DIR)
if _DBS_JSON_DIR not in sys.path:
    sys.path.insert(0, _DBS_JSON_DIR)

from dsp import fooof_analyzer, pats, stim_artifact_remover  # noqa: E402
from processor import DataProcessor  # noqa: E402


def _make_synthetic_ecg_lfp(
    n_samp: int = 2500,
    fs: float = 250.0,
    hr_bpm: float = 72.0,
    invert: bool = False,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize realistic 250 Hz LFP + periodic P-QRS-T cardiac spikes."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_samp, dtype=float) / fs
    neural = (
        6.0 * np.sin(2.0 * np.pi * 18.0 * t)
        + 2.5 * np.sin(2.0 * np.pi * 8.0 * t)
        + rng.normal(0.0, 1.5, size=n_samp)
    )
    rr_samp = int(round(fs * 60.0 / hr_bpm))
    r_peaks = np.arange(int(0.45 * fs), n_samp - int(0.45 * fs), rr_samp)
    ecg = np.zeros(n_samp, dtype=float)
    pol = -1.0 if invert else 1.0
    for idx, rp in enumerate(r_peaks):
        amp_mod = 1.0 + 0.08 * np.sin(0.7 * idx)
        k = np.arange(max(0, rp - 40), min(n_samp, rp + 75))
        dt_ms = (k - rp) * (1000.0 / fs)
        qrs = 95.0 * np.exp(-0.5 * (dt_ms / 11.0) ** 2)
        q_dip = -20.0 * np.exp(-0.5 * ((dt_ms + 18.0) / 7.0) ** 2)
        s_dip = -25.0 * np.exp(-0.5 * ((dt_ms - 20.0) / 8.0) ** 2)
        t_wav = 22.0 * np.exp(-0.5 * ((dt_ms - 140.0) / 36.0) ** 2)
        ecg[k] += pol * amp_mod * (qrs + q_dip + s_dip + t_wav)
    return neural + ecg, r_peaks


class TestDspEdgeCasesAndNumericalInvariants(unittest.TestCase):
    """Regression & numerical invariant tests for flatlines, caches, and DST."""

    def setUp(self):
        DataProcessor.clear_dsp_caches()

    def test_flatline_zero_nonzero_dc_and_clipped_rails(self):
        """Zero, nonzero DC, and clipped flatlines report 0 bursts."""
        fs = 250.0
        flat_cases = [
            ("all_zero", np.zeros(2500, dtype=np.float64)),
            ("unit_dc", np.ones(2500, dtype=np.float64)),
            ("float_residual_dc", np.full(2500, 0.3, dtype=np.float64)),
            ("clipped_rail", np.full(2500, -500.0, dtype=np.float64)),
        ]
        for label, flat_sig in flat_cases:
            with self.subTest(case=label):
                res = fooof_analyzer.quantify_beta_bursts_and_trends(
                    flat_sig, fs=fs
                )
                self.assertTrue(res["success"])
                self.assertEqual(res["bursts"], [])
                self.assertEqual(res["burst_rate_per_min"], 0.0)
                self.assertEqual(res["mean_duration_ms"], 0.0)
                self.assertEqual(res["prolonged_burst_pct"], 0.0)
                self.assertEqual(res["prolonged_time_pct"], 0.0)
                self.assertEqual(res["threshold_val"], 0.0)

                td_in = [
                    {
                        "key": f"rec_{label}",
                        "0-2-Left": {
                            "TimeDomainData": flat_sig,
                            "SampleRateInHz": fs,
                        },
                    }
                ]
                wrapped = (
                    DataProcessor.prepare_brainsense_beta_burst_and_trends(
                        td_in
                    )
                )
                self.assertEqual(len(wrapped), 1)
                self.assertEqual(wrapped[0]["bursts"], [])
                self.assertEqual(wrapped[0]["prolonged_burst_pct"], 0.0)
                self.assertEqual(wrapped[0]["prolonged_time_pct"], 0.0)

        # Mostly flatline (85% zero) + brief burst (15%): threshold_val == 0
        # must NOT classify the flatline 85% as a prolonged burst!
        mostly_flat = np.zeros(2500, dtype=np.float64)
        t_sub = np.arange(300, dtype=np.float64) / fs
        mostly_flat[1000:1300] = 25.0 * np.sin(2.0 * np.pi * 20.0 * t_sub)
        res_mf = fooof_analyzer.quantify_beta_bursts_and_trends(
            mostly_flat, fs=fs
        )
        self.assertTrue(res_mf["success"])
        total_burst_ms = sum(b["duration_ms"] for b in res_mf["bursts"])
        self.assertLess(total_burst_ms, 2500.0)

    def test_parrm_pac_and_scalogram_caches_respect_gaps_both_orders(
        self,
    ):
        """PARRM & PAC warm cache hits match cold runs in both orders."""
        fs = 250.0
        n_samp = 2000
        rng = np.random.default_rng(123)
        t = np.arange(n_samp, dtype=np.float64) / fs
        # Phase-shifted stim artifact across gap at sample 1000 + beta-gamma PAC
        phase_lo = 2.0 * np.pi * 18.0 * t
        amp_hi = (1.0 + 0.8 * np.cos(phase_lo)) * np.sin(2.0 * np.pi * 80.0 * t)
        stim_part = np.where(
            np.arange(n_samp) < 1000,
            35.0 * np.sin(2.0 * np.pi * 130.0 * t),
            35.0 * np.sin(2.0 * np.pi * 130.0 * t + 1.9),
        )
        shared_td = (
            8.0 * np.sin(phase_lo)
            + 5.0 * amp_hi
            + stim_part
            + rng.normal(0.0, 0.4, n_samp)
        )

        plain_rec = [
            {
                "key": "2025-05-01T10:00:00Z",
                "0-2-Left": {
                    "TimeDomainData": shared_td.copy(),
                    "SampleRateInHz": fs,
                    "Integrity": {
                        "packet_drop_gaps": [],
                        "stim_switch_gaps": [],
                    },
                },
            }
        ]
        gapped_rec = [
            {
                "key": "2025-05-01T10:00:00Z",
                "0-2-Left": {
                    "TimeDomainData": shared_td.copy(),
                    "SampleRateInHz": fs,
                    "Integrity": {
                        "packet_drop_gaps": [
                            {
                                "type": "packet_drop",
                                "sample_idx": 1000,
                                "missing_ms": 2500.0,
                                "missing_packets": 10,
                            }
                        ],
                        "stim_switch_gaps": [],
                    },
                },
            }
        ]
        parrm_params = {
            "stim_freq_mode": "manual",
            "stim_freq_hz": 130.0,
            "only_when_observed": False,
            "win_time_sec": 1.5,
        }

        DataProcessor.clear_dsp_caches()
        cold_parrm_plain = DataProcessor.apply_stim_artifact_removal(
            copy.deepcopy(plain_rec), parrm_params
        )["timedomain_data"][0]["0-2-Left"]["TimeDomainData"]
        DataProcessor.clear_dsp_caches()
        cold_parrm_gapped = DataProcessor.apply_stim_artifact_removal(
            copy.deepcopy(gapped_rec), parrm_params
        )["timedomain_data"][0]["0-2-Left"]["TimeDomainData"]
        self.assertFalse(np.allclose(cold_parrm_plain, cold_parrm_gapped))

        # Order 1: plain -> gapped
        DataProcessor.clear_dsp_caches()
        w1_plain = DataProcessor.apply_stim_artifact_removal(
            copy.deepcopy(plain_rec), parrm_params
        )["timedomain_data"][0]["0-2-Left"]["TimeDomainData"]
        w1_gapped = DataProcessor.apply_stim_artifact_removal(
            copy.deepcopy(gapped_rec), parrm_params
        )["timedomain_data"][0]["0-2-Left"]["TimeDomainData"]
        np.testing.assert_allclose(w1_plain, cold_parrm_plain, atol=1e-12)
        np.testing.assert_allclose(w1_gapped, cold_parrm_gapped, atol=1e-12)

        # Order 2: gapped -> plain
        DataProcessor.clear_dsp_caches()
        w2_gapped = DataProcessor.apply_stim_artifact_removal(
            copy.deepcopy(gapped_rec), parrm_params
        )["timedomain_data"][0]["0-2-Left"]["TimeDomainData"]
        w2_plain = DataProcessor.apply_stim_artifact_removal(
            copy.deepcopy(plain_rec), parrm_params
        )["timedomain_data"][0]["0-2-Left"]["TimeDomainData"]
        np.testing.assert_allclose(w2_gapped, cold_parrm_gapped, atol=1e-12)
        np.testing.assert_allclose(w2_plain, cold_parrm_plain, atol=1e-12)

        # Now verify 2D PAC comodulogram cache in both orders
        # Make gapped_pac have a drop at 625 so first segment < 3.0s while
        # second segment [625:2000] differs from plain [0:2000]
        gapped_pac_rec = copy.deepcopy(gapped_rec)
        gapped_pac_rec[0]["0-2-Left"]["Integrity"]["packet_drop_gaps"] = [
            {
                "type": "packet_drop",
                "sample_idx": 350,
                "missing_ms": 1500.0,
                "missing_packets": 6,
            }
        ]
        pac_kw = {
            "phase_range": (12.0, 24.0),
            "amp_range": (60.0, 90.0),
            "phase_step": 6.0,
            "amp_step": 15.0,
            "n_surrogates": 10,
            "z_score_norm": False,
        }
        DataProcessor.clear_dsp_caches()
        cold_pac_plain = DataProcessor.prepare_2d_pac_comodulogram(
            copy.deepcopy(plain_rec), **pac_kw
        )["individual"][0]["pac_matrix"]
        DataProcessor.clear_dsp_caches()
        cold_pac_gapped = DataProcessor.prepare_2d_pac_comodulogram(
            copy.deepcopy(gapped_pac_rec), **pac_kw
        )["individual"][0]["pac_matrix"]
        self.assertFalse(np.allclose(cold_pac_plain, cold_pac_gapped))

        DataProcessor.clear_dsp_caches()
        wp1_plain = DataProcessor.prepare_2d_pac_comodulogram(
            copy.deepcopy(plain_rec), **pac_kw
        )["individual"][0]["pac_matrix"]
        wp1_gapped = DataProcessor.prepare_2d_pac_comodulogram(
            copy.deepcopy(gapped_pac_rec), **pac_kw
        )["individual"][0]["pac_matrix"]
        np.testing.assert_allclose(wp1_plain, cold_pac_plain, atol=1e-12)
        np.testing.assert_allclose(wp1_gapped, cold_pac_gapped, atol=1e-12)

        DataProcessor.clear_dsp_caches()
        wp2_gapped = DataProcessor.prepare_2d_pac_comodulogram(
            copy.deepcopy(gapped_pac_rec), **pac_kw
        )["individual"][0]["pac_matrix"]
        wp2_plain = DataProcessor.prepare_2d_pac_comodulogram(
            copy.deepcopy(plain_rec), **pac_kw
        )["individual"][0]["pac_matrix"]
        np.testing.assert_allclose(wp2_gapped, cold_pac_gapped, atol=1e-12)
        np.testing.assert_allclose(wp2_plain, cold_pac_plain, atol=1e-12)

    def test_empty_selected_window_omits_out_of_window_hemisphere(self):
        """Out-of-window hemisphere never falls back to full timeline."""
        jan_dts = [
            datetime(2025, 1, 10, 8, 0) + timedelta(minutes=10 * i)
            for i in range(30)
        ]
        apr_dts = [
            datetime(2025, 4, 1, 9, 0) + timedelta(minutes=10 * i)
            for i in range(30)
        ]
        plotting_data = [
            {
                "Hemisphere": "Left",
                "DateTime": jan_dts,
                "LFP": [999.0 + i for i in range(30)],
                "Amplitude": [2.0] * 30,
                "UpperLfpThresholdSequence": [1100.0] * 30,
                "LowerLfpThresholdSequence": [900.0] * 30,
            },
            {
                "Hemisphere": "Right",
                "DateTime": apr_dts,
                "LFP": [120.0 + (i % 7) * 5.0 for i in range(30)],
                "Amplitude": [1.5] * 30,
                "UpperLfpThresholdSequence": [140.0] * 30,
                "LowerLfpThresholdSequence": [110.0] * 30,
            },
        ]
        x_win = ("2025-04-01T00:00:00", "2025-04-02T00:00:00")

        norm = DataProcessor._normalize_timeline_hemi_series(
            plotting_data, x_range=x_win
        )
        self.assertNotIn("Left", norm)
        self.assertIn("Right", norm)

        res = DataProcessor.compute_threshold_zone_residency(
            plotting_data, x_range=x_win
        )
        self.assertNotIn("Left", res["hemispheres"])
        self.assertIn("Right", res["hemispheres"])

        prop = DataProcessor.compute_adbs_threshold_proposal(
            plotting_data, x_range=x_win
        )
        self.assertNotIn("Left", prop["hemispheres"])
        self.assertIn("Right", prop["hemispheres"])

        circ = DataProcessor.prepare_circadian_actigraphy_heatmap(
            plotting_data, x_range=x_win
        )
        self.assertNotIn("Left", circ["hemispheres"])
        self.assertIn("Right", circ["hemispheres"])

        # Also test flat-row timeline format and event-triggered response
        flat_rows = [
            {"DateTime": dt, "Left_LFP": 888.0, "Right_LFP": np.nan}
            for dt in jan_dts
        ] + [
            {"DateTime": dt, "Left_LFP": np.nan, "Right_LFP": 125.0}
            for dt in apr_dts
        ]
        norm_flat = DataProcessor._normalize_timeline_hemi_series(
            flat_rows, x_range=x_win
        )
        self.assertNotIn("Left", norm_flat)
        self.assertIn("Right", norm_flat)

        events_df = pd.DataFrame(
            [
                {"DateTime": "2025-01-10T10:00:00Z", "EventName": "Medication"},
                {"DateTime": "2025-04-01T11:00:00Z", "EventName": "Medication"},
            ]
        )
        ev_res = DataProcessor.compute_event_triggered_lfp_response(
            plotting_data, events_df, x_range=x_win
        )
        self.assertEqual(ev_res["n_events"], 1)
        self.assertNotIn("Left", ev_res["hemispheres"])

    def test_mixed_timezone_offsets_dst_chronological_order(self):
        """All-aware mixed DST offsets (+02:00 & +01:00) never crash."""
        # Autumn DST fallback: 02:10+02:00 (00:10Z) precedes 02:10+01:00 (01:10Z)
        tz_cest = timezone(timedelta(hours=2))
        tz_cet = timezone(timedelta(hours=1))
        raw_dict = {
            "Left": {
                "2025-10-26": [
                    {
                        "DateTime": "2025-10-26T02:10:00+02:00",
                        "LFP": 100.0,
                        "AmplitudeInMilliAmps": 1.2,
                    },
                    {
                        "DateTime": "2025-10-26T02:40:00+02:00",
                        "LFP": 150.0,
                        "AmplitudeInMilliAmps": 1.4,
                    },
                    {
                        "DateTime": "2025-10-26T02:10:00+01:00",
                        "LFP": 200.0,
                        "AmplitudeInMilliAmps": 1.8,
                    },
                    {
                        "DateTime": "2025-10-26T02:40:00+01:00",
                        "LFP": 250.0,
                        "AmplitudeInMilliAmps": 2.0,
                    },
                ]
            }
        }
        plot_data = DataProcessor.prepare_lfp_plot_data(raw_dict)
        self.assertEqual(len(plot_data), 1)
        dts = plot_data[0]["DateTime"]
        self.assertTrue(
            all(getattr(dt, "tzinfo", None) == timezone.utc for dt in dts)
        )
        self.assertEqual(len(pd.DatetimeIndex(dts)), 4)
        self.assertEqual(
            [dt.strftime("%Y-%m-%d %H:%M") for dt in dts],
            [
                "2025-10-26 00:10",
                "2025-10-26 00:40",
                "2025-10-26 01:10",
                "2025-10-26 01:40",
            ],
        )
        self.assertEqual(
            list(plot_data[0]["LFP"]), [100.0, 150.0, 200.0, 250.0]
        )
        res_prepared = DataProcessor.compute_threshold_zone_residency(plot_data)
        self.assertIn("Left", res_prepared["hemispheres"])

        # Mixed aware + naive timestamps in prepare_lfp_plot_data
        mixed_aware_naive = {
            "Left": {
                "2025-10-26": [
                    {"DateTime": "2025-10-26T00:10:00+00:00", "LFP": 90.0},
                    {"DateTime": "2025-10-26T00:20:00", "LFP": 95.0},
                ]
            }
        }
        pd_an = DataProcessor.prepare_lfp_plot_data(mixed_aware_naive)
        self.assertEqual(len(pd_an[0]["DateTime"]), 2)
        self.assertEqual(len(pd.DatetimeIndex(pd_an[0]["DateTime"])), 2)

        # Direct aware datetime objects with mixed tzinfo passed to analytics
        direct_mixed = [
            {
                "Hemisphere": "Right",
                "DateTime": [
                    datetime(2025, 10, 26, 2, 10, tzinfo=tz_cest),
                    datetime(2025, 10, 26, 2, 30, tzinfo=tz_cest),
                    datetime(2025, 10, 26, 2, 10, tzinfo=tz_cet),
                    datetime(2025, 10, 26, 2, 30, tzinfo=tz_cet),
                    datetime(2025, 10, 26, 12, 0, tzinfo=tz_cet),
                ],
                "LFP": [110.0, 120.0, 180.0, 210.0, 240.0],
                "Amplitude": [1.5] * 5,
            }
        ]
        res = DataProcessor.compute_threshold_zone_residency(direct_mixed)
        self.assertIn("Right", res["hemispheres"])
        circ = DataProcessor.prepare_circadian_actigraphy_heatmap(direct_mixed)
        self.assertTrue(circ["available"])

        # Flat-row direct mixed tzinfo
        flat_mixed = [
            {
                "DateTime": datetime(2025, 10, 26, 2, 10, tzinfo=tz_cest),
                "Left_LFP": 111.0,
            },
            {
                "DateTime": datetime(2025, 10, 26, 2, 10, tzinfo=tz_cet),
                "Left_LFP": 222.0,
            },
        ]
        norm_fm = DataProcessor._normalize_timeline_hemi_series(flat_mixed)
        self.assertEqual(
            list(norm_fm["Left"]["df"]["lfp"]),
            [111.0, 222.0],
        )

    def test_nonfinite_repair_never_mutates_readonly_or_writable_buffers(
        self,
    ):
        """NaN/Inf repair works on read-only buffers & keeps caller intact."""
        fs = 250.0
        t = np.arange(1500, dtype=np.float64) / fs
        base = 12.0 * np.sin(2.0 * np.pi * 20.0 * t)
        writable_buf = base.copy()
        writable_buf[100] = np.nan
        writable_buf[500] = np.inf
        writable_buf[900] = -np.inf

        ro_buf = writable_buf.copy()
        ro_buf.setflags(write=False)

        res_ro = fooof_analyzer.quantify_beta_bursts_and_trends(ro_buf, fs=fs)
        self.assertTrue(res_ro["success"])

        res_wr = fooof_analyzer.quantify_beta_bursts_and_trends(
            writable_buf, fs=fs
        )
        self.assertTrue(res_wr["success"])
        self.assertTrue(np.isnan(writable_buf[100]))
        self.assertTrue(np.isposinf(writable_buf[500]))
        self.assertTrue(np.isneginf(writable_buf[900]))

        td_ro = [
            {
                "key": "ro_test",
                "0-2-Left": {"TimeDomainData": ro_buf, "SampleRateInHz": fs},
            }
        ]
        wrapped = DataProcessor.prepare_brainsense_beta_burst_and_trends(td_ro)
        self.assertEqual(len(wrapped), 1)

    def test_right_port_tokens_and_transform_channel_roundtrip(self):
        """All ZERO..THREE & EIGHT..ELEVEN ring/segment tokens parse."""
        pairs = [
            ("ZERO_TWO_LEFT", "Left", "0", "2"),
            ("EIGHT_TEN_RIGHT", "Right", "0", "2"),
            ("NINE_ELEVEN_RIGHT", "Right", "1", "3"),
            ("NINE_A_AND_TEN_A_RIGHT", "Right", "1A", "2A"),
            ("NINE_B_AND_NINE_C_RIGHT", "Right", "1B", "1C"),
            ("TEN_A_AND_TEN_C_RIGHT", "Right", "2A", "2C"),
            ("EIGHT_AND_ELEVEN_RIGHT", "Right", "0", "3"),
            ("ONE_A_AND_TWO_B_LEFT", "Left", "1A", "2B"),
        ]
        for raw_tok, exp_hemi, exp_c1, exp_c2 in pairs:
            p_raw = DataProcessor.parse_bipolar_channel_contacts(raw_tok)
            self.assertTrue(p_raw["valid"], msg=raw_tok)
            self.assertEqual(p_raw["hemisphere"], exp_hemi)
            self.assertEqual((p_raw["c1"], p_raw["c2"]), (exp_c1, exp_c2))

            transformed = DataProcessor.transform_channel(raw_tok)
            p_tr = DataProcessor.parse_bipolar_channel_contacts(transformed)
            self.assertTrue(
                p_tr["valid"], msg=f"{raw_tok} -> {transformed}: {p_tr}"
            )
            self.assertEqual(p_tr["hemisphere"], exp_hemi)
            self.assertEqual((p_tr["c1"], p_tr["c2"]), (exp_c1, exp_c2))

    def test_bandpass_rejects_identity_filter(self):
        """Stopband gain < 0.05 passes real bandpass & rejects identity."""
        fs = 250.0
        t = np.linspace(0, 4.0, int(4.0 * fs), endpoint=False)
        sig_10 = np.sin(2.0 * np.pi * 10.0 * t)
        sig_40 = np.sin(2.0 * np.pi * 40.0 * t)
        mixed = sig_10 + sig_40
        sl = slice(int(0.5 * fs), int(3.5 * fs))

        def _eval_gains(out_sig: np.ndarray) -> tuple[float, float]:
            n_eval = len(t[sl])
            p_gain = float(
                2.0 * np.abs(np.sum(out_sig[sl] * sig_10[sl])) / n_eval
            )
            s_gain = float(
                2.0 * np.abs(np.sum(out_sig[sl] * sig_40[sl])) / n_eval
            )
            return p_gain, s_gain

        real_p, real_s = _eval_gains(
            DataProcessor.bandpass(mixed, fs, low=5.0, high=15.0)
        )
        self.assertGreater(real_p, 0.85)
        self.assertLess(real_s, 0.05)

        id_p, id_s = _eval_gains(mixed)
        self.assertGreater(id_p, 0.85)
        self.assertGreater(
            id_s, 0.90
        )  # Identity filter fails stop_gain < 0.05!

    def test_plot_time_intervals_non_vacuous_with_demo_fixtures(self):
        """Interval tests execute bundled demo fixtures deterministically."""
        from unit_tests import test_plot_time_intervals as tpti

        suite = unittest.defaultTestLoader.loadTestsFromTestCase(
            tpti.TestPlotTimeIntervals
        )
        res = unittest.TestResult()
        suite.run(res)
        self.assertEqual(res.errors, [])
        self.assertEqual(res.failures, [])
        self.assertGreaterEqual(len(tpti.TestPlotTimeIntervals.test_files), 4)


class TestPatsComprehensiveCoverage(unittest.TestCase):
    """Deep line & branch coverage for dsp/pats.py."""

    def test_butter_filt_stabilized_and_rolling_helpers(self):
        """Test stabilized Butterworth modes, empty arrays, and detrending."""
        fs = 250.0
        empty = pats.butter_filt_stabilized(np.array([]), 1.0, fs)
        self.assertEqual(len(empty), 0)

        sig = np.sin(2.0 * np.pi * 8.0 * (np.arange(600) / fs))
        h_ff = pats.butter_filt_stabilized(
            sig, 1.0, fs, ftype="high", use_filtfilt=True
        )
        l_fw = pats.butter_filt_stabilized(
            sig, 30.0, fs, ftype="low", use_filtfilt=False
        )
        bp = pats.butter_filt_stabilized(
            sig, [4.0, 15.0], fs, ftype="pass", use_filtfilt=True
        )
        bs = pats.butter_filt_stabilized(
            sig, [48.0, 52.0], fs, ftype="stop", use_filtfilt=True
        )
        self.assertEqual(len(h_ff), 600)
        self.assertEqual(len(l_fw), 600)
        self.assertEqual(len(bp), 600)
        self.assertEqual(len(bs), 600)

        self.assertEqual(len(pats.pd_moving_max(sig, 5)), 600)
        self.assertEqual(len(pats.pd_moving_min(sig, 5)), 600)
        self.assertEqual(len(pats.pd_moving_mean(sig, 5)), 600)
        # Tiny 2-sample signal exercises _detrend_for_qrs short-array handling
        tiny_det = pats._detrend_for_qrs(np.array([1.0, 3.0]), fs, fp1=5.0)
        self.assertEqual(len(tiny_det), 2)
        self.assertTrue(np.all(np.isfinite(tiny_det)))

    def test_kf_rts_1d_and_multistate_branches(self):
        """Test kf_rts scalar fast-path and general multi-state Joseph RTS."""
        n_samp = 40
        t = np.linspace(0, 2.0, n_samp)
        y_1d = np.sin(2.0 * np.pi * t)
        y_1d_nan = y_1d.copy()
        y_1d_nan[10] = np.nan

        # 1D fast path with scalar R, B/u, Qmean, x0, compute_energy=True
        res_1d = pats.kf_rts(
            Y=y_1d_nan,
            A=np.array([[0.95]]),
            C=np.array([[1.0]]),
            Q=np.array([[0.05]]),
            R=np.array([0.1]),
            x0=np.array([0.0]),
            B=np.array([0.1]),
            u=np.ones((n_samp, 1)),
            Qmean=np.array([0.01]),
            compute_energy=True,
        )
        self.assertEqual(res_1d["X_smooth"].shape, (1, n_samp))
        self.assertTrue(np.isfinite(res_1d["energy"]))

        # Multi-state m=2, r=1 with scalar R, 1D R of len n_samp, 1D R of len r,
        # 1D R of mismatched len, and 2D R, plus NaNs, B/u, Qmean, compute_energy
        a2 = np.array([[0.95, 0.05], [0.0, 0.90]])
        c2 = np.array([[1.0, 0.5]])
        q2 = 0.02 * np.eye(2)
        for r_arg in (
            0.1,
            np.full(n_samp, 0.1),
            np.array([0.1]),
            np.array([0.1, 0.2, 0.3]),
            np.full((n_samp, 1), 0.1),
        ):
            res_m = pats.kf_rts(
                Y=y_1d_nan,
                A=a2,
                C=c2,
                Q=q2,
                R=r_arg,
                B=np.array([[0.1], [0.05]]),
                u=np.ones((n_samp, 1)),
                Qmean=np.array([0.0, 0.0]),
                compute_energy=True,
            )
            self.assertEqual(res_m["X_smooth"].shape, (2, n_samp))

        # Singular innovation S_k=0 and P_minus=0 triggers LinAlgError -> pinv
        res_sing = pats.kf_rts(
            Y=np.zeros((1, 8)),
            A=np.zeros((2, 2)),
            C=np.zeros((1, 2)),
            Q=np.zeros((2, 2)),
            R=0.0,
            P0=np.zeros((2, 2)),
            compute_energy=True,
        )
        self.assertEqual(res_sing["X_smooth"].shape, (2, 8))

    def test_fit_ar_burg_snr_measured_and_preflight_gate(self):
        """Test fit_ar_burg, snr_measured, and 3-tier preflight_ecg_gate."""
        # Short <= order and zero signal in fit_ar_burg
        a_short = pats.fit_ar_burg(np.array([1.0, 2.0, 3.0]), order=6)
        self.assertEqual(len(a_short), 7)
        a_zero = pats.fit_ar_burg(np.zeros(50), order=6)
        self.assertEqual(a_zero[0], 1.0)

        sig_ecg, r_peaks = _make_synthetic_ecg_lfp(n_samp=2500, fs=250.0)
        snr1 = pats.snr_measured(
            sig_ecg, r_peaks, fs=250.0, bl_filt_cutoff=30.0
        )
        snr2 = pats.snr_measured(
            sig_ecg, np.array([], dtype=int), fs=250.0, bl_filt_cutoff=None
        )
        self.assertGreater(snr1["SNR"], 0.0)
        self.assertGreater(snr2["SNR"], 0.0)

        # Preflight gate: short (<2s), flatline, clean oscillation, upright & inverted ECG
        g_short = pats.preflight_ecg_gate(sig_ecg[:200], fs=250.0)
        self.assertFalse(g_short["gate_passed"])

        g_flat = pats.preflight_ecg_gate(np.zeros(1000), fs=250.0)
        self.assertFalse(g_flat["gate_passed"])

        # Clean non-periodic burst (only 2 transient events in 10s -> num_peaks < 4 -> gate_passed False)
        clean_burst = np.zeros(2500, dtype=float)
        clean_burst[300:340] = 15.0 * np.sin(np.linspace(0, 4 * np.pi, 40))
        clean_burst[1900:1940] = 15.0 * np.sin(np.linspace(0, 4 * np.pi, 40))
        g_clean = pats.preflight_ecg_gate(clean_burst, fs=250.0)
        self.assertFalse(g_clean["gate_passed"])

        g_up = pats.preflight_ecg_gate(sig_ecg, fs=250.0)
        self.assertTrue(g_up["gate_passed"])
        self.assertGreaterEqual(g_up["num_peaks"], 8)

        sig_inv, _ = _make_synthetic_ecg_lfp(
            n_samp=2500, fs=250.0, invert=True, seed=11
        )
        g_inv = pats.preflight_ecg_gate(sig_inv, fs=250.0)
        self.assertTrue(g_inv["gate_passed"])

    def test_run_pats_python_and_matlab_exact_all_variants(self):
        """Test run_pats across Python modes, EM refinement, and MATLAB variants 0..5."""
        sig_short, rp_short = _make_synthetic_ecg_lfp(n_samp=2000, fs=250.0)
        sig_long, rp_long = _make_synthetic_ecg_lfp(
            n_samp=3600, fs=250.0, hr_bpm=85.0
        )

        # < 3 QRS early return
        early = pats.run_pats(sig_short, r_peaks=np.array([100, 300]), fs=250.0)
        np.testing.assert_allclose(early["clean_signal"], sig_short)

        # Python modes: continuous (with fast_mode=False EM refinement), bounded, aggressive
        for mode, fast, gain, var in (
            ("continuous", False, 1.0, 4),
            ("bounded", True, 0.85, 1),
            ("aggressive", True, 1.0, 3),
            ("continuous", True, 1.0, 0),
            ("continuous", True, 1.0, 2),
            ("continuous", True, 1.0, 5),
        ):
            out_py = pats.run_pats(
                sig_short,
                rp_short,
                fs=250.0,
                variant=var,
                fast_mode=fast,
                template_mode=mode,
                template_gain=gain,
            )
            self.assertEqual(len(out_py["clean_signal"]), len(sig_short))
            self.assertLess(np.std(out_py["clean_signal"]), np.std(sig_short))

        # MATLAB exact port: variants 0..5 + out-of-range variant=9, use_poly (1D, 2D, 3D, 4D),
        # delays=2, fast_mode=False, short & >10s signals, boundary beats near start/end
        rp_edge = np.concatenate([[8], rp_long, [len(sig_long) - 8]])
        for var, poly, dly, fast in (
            (0, False, 0, True),
            (1, True, 0, True),
            (2, False, 1, True),
            (3, True, 0, True),
            (4, True, 0, True),
            (5, True, 2, False),
            (9, False, 0, True),
        ):
            out_ml = pats.run_pats(
                sig_long,
                rp_edge,
                fs=250.0,
                variant=var,
                matlab_exact=True,
                use_poly=poly,
                delays=dly,
                fast_mode=fast,
            )
            self.assertEqual(len(out_ml["clean_signal"]), len(sig_long))


class TestDspModulesAndProcessorDeepCoverage(unittest.TestCase):
    """Deep line & branch coverage across processor.py and all dsp/*.py modules."""

    def setUp(self):
        DataProcessor.clear_dsp_caches()

    def test_processor_facade_and_primitives_codecs_and_caches(self):
        """Cover processor.py classmethods and dsp/primitives.py edge branches."""
        # Facade bipolar contact parsing & active clinical contact extraction
        p_info = DataProcessor.parse_bipolar_channel_contacts("0-and-2-Left")
        self.assertTrue(p_info["valid"])
        c_info = DataProcessor.extract_active_clinical_contacts({})
        self.assertIn("Left", c_info)

        # Cache hooks, eviction, oversized skip, non-callable hook
        DataProcessor.register_cache_clear_hook(None)
        hook_calls = []

        def _bad_hook():
            hook_calls.append(1)
            raise RuntimeError("expected hook failure")

        DataProcessor.register_cache_clear_hook(_bad_hook)
        DataProcessor.register_cache_clear_hook(_bad_hook)
        DataProcessor.clear_dsp_caches()
        self.assertGreaterEqual(len(hook_calls), 1)
        DataProcessor._EXTERNAL_CACHE_CLEAR_HOOKS.clear()

        # _estimate_payload_bytes & _cache_put eviction + oversized skip
        big_list = [{"a": (1, 2, [3, 4, {"deep": 5}])} for _ in range(20)]
        self.assertGreater(DataProcessor._estimate_payload_bytes(big_list), 64)
        self.assertEqual(DataProcessor._estimate_payload_bytes([]), 64)

        test_cache = DataProcessor._PATS_CHANNEL_CACHE
        oversized = np.zeros(500, dtype=np.float64)
        DataProcessor._cache_put(
            test_cache, "too_big", oversized, max_entries=2, max_bytes=1024
        )
        self.assertNotIn("too_big", test_cache)
        DataProcessor._cache_put(
            test_cache,
            "k1",
            np.zeros(20, dtype=np.float64),
            max_entries=2,
            max_bytes=4096,
        )
        DataProcessor._cache_put(
            test_cache,
            "k1",
            np.ones(20, dtype=np.float64),
            max_entries=2,
            max_bytes=4096,
        )
        DataProcessor._cache_put(
            test_cache,
            "k2",
            np.ones(20, dtype=np.float64),
            max_entries=2,
            max_bytes=4096,
        )
        DataProcessor._cache_put(
            test_cache,
            "k3",
            np.ones(20, dtype=np.float64),
            max_entries=2,
            max_bytes=4096,
        )
        self.assertNotIn("k1", test_cache)
        self.assertIsNotNone(DataProcessor._cache_get({"plain": 1}, "plain"))

        # bandpass & bandpass_batch_2d edge cases
        self.assertEqual(len(DataProcessor.bandpass([], 250.0, 5.0, 15.0)), 0)
        self.assertEqual(
            len(DataProcessor.bandpass([1.0, 2.0, 3.0], 250.0, 5.0, 15.0)), 3
        )
        self.assertEqual(
            DataProcessor.bandpass_batch_2d(np.ones(5), 250.0, 5.0, 15.0).ndim,
            1,
        )
        short_2d = np.array([[1.0, 2.0, 3.0], [np.nan, 1.0, 2.0]])
        out_s2d = DataProcessor.bandpass_batch_2d(short_2d, 250.0, 5.0, 15.0)
        self.assertAlmostEqual(float(np.mean(out_s2d[0])), 0.0)
        mixed_nan_2d = np.vstack(
            [
                np.sin(np.linspace(0, 10, 64)),
                np.concatenate([[np.nan], np.ones(63)]),
            ]
        )
        out_m2d = DataProcessor.bandpass_batch_2d(
            mixed_nan_2d, 250.0, 5.0, 15.0
        )
        self.assertTrue(np.all(np.isfinite(out_m2d[0])))
        self.assertTrue(np.isnan(out_m2d[1, 0]))

        # remove_outliers edge cases
        self.assertIsNone(DataProcessor.remove_outliers(None, 1.5))
        nan_nd = DataProcessor.remove_outliers(
            np.array([np.nan, np.nan]), 1.5, interpolate=True
        )
        self.assertFalse(nan_nd.flags.writeable)
        self.assertEqual(
            DataProcessor.remove_outliers(
                [np.nan, np.nan], 1.5, interpolate=False
            ),
            [None, None],
        )
        interp_list = DataProcessor.remove_outliers(
            [1.0, 2.0, 2.5, 2.2, 100.0, 2.1], 1.5, interpolate=True
        )
        self.assertIsInstance(interp_list, list)

        # encode_for_snapshot & decode_from_snapshot roundtrip
        payload = {
            "df": pd.DataFrame({"x": [1, 2], "y": [3.5, float("nan")]}),
            "empty_df": pd.DataFrame(columns=["a", "b"]),
            "series": pd.Series([10, 20]),
            "arr": np.array([1.0, 2.0, np.inf]),
            "dt": datetime(2025, 5, 1, 12, 0, tzinfo=timezone.utc),
            "nat": pd.NaT,
            "td": pd.Timedelta(seconds=45),
            "nat_td": pd.Timedelta("NaT"),
            "set_v": {"b", "a"},
            "tup": (True, np.int64(7)),
            "idx": pd.Index(["c1", "c2"]),
        }
        enc = DataProcessor.encode_for_snapshot(payload)
        dec = DataProcessor.decode_from_snapshot(enc)
        self.assertIsInstance(dec["df"], pd.DataFrame)
        self.assertEqual(dec["empty_df"].shape, (0, 2))
        self.assertEqual(dec["set_v"], {"a", "b"})
        self.assertEqual(dec["tup"], (True, 7))
        self.assertEqual(dec["td"], pd.Timedelta(seconds=45))
        # Malformed ndarray dtype & datetime fallback in decode_from_snapshot
        bad_dec = DataProcessor.decode_from_snapshot(
            {
                "a": {
                    "__dbs_type__": "ndarray",
                    "dtype": "invalid_dtype",
                    "data": [1, 2],
                },
                "d": {"__dbs_type__": "datetime", "iso": "2025/05/01 12:00:00"},
            }
        )
        self.assertEqual(len(bad_dec["a"]), 2)

    def test_fooof_analyzer_and_bursts_modes_and_edge_cases(self):
        """Cover knee/ms-specparam, line-noise masking, cycle mode, and overrides."""
        fs = 250.0
        rng = np.random.default_rng(99)
        t = np.arange(3000, dtype=np.float64) / fs
        sig = (
            12.0 * np.sin(2.0 * np.pi * 18.0 * t)
            + 7.0 * np.sin(2.0 * np.pi * 8.0 * t)
            + 5.0 * np.sin(2.0 * np.pi * 50.0 * t)
            + rng.normal(0.0, 2.0, size=len(t))
        )

        # Knee + ms-specparam + ignore_line_hz=50 + sort_peaks_by="power" + cycles mode
        res_ms = fooof_analyzer.quantify_beta_bursts_and_trends(
            sig,
            fs=fs,
            f_range=(2.0, 60.0),
            beta_range=(6.0, 12.0),
            aperiodic_mode="knee",
            opt_model="ms-specparam",
            ignore_line_hz=50.0,
            sort_peaks_by="power",
            burst_duration_mode="cycles",
            min_burst_cycles=2.5,
            prolonged_burst_cycles=7.0,
        )
        self.assertTrue(res_ms["success"])
        self.assertEqual(res_ms["burst_duration_mode"], "cycles")

        # Manual CF near low edge (<3 Hz clamping) + ms-specparam lock_to_target
        # (both when in-band peak exists and when absent -> flattened fallback)
        res_mcf = fooof_analyzer.quantify_beta_bursts_and_trends(
            sig,
            fs=fs,
            manual_cf=20.0,
            selected_peak_idx=0,
            opt_model="ms-specparam",
        )
        self.assertTrue(res_mcf["success"])

        sig_low_only = 10.0 * np.sin(2.0 * np.pi * 6.0 * t) + rng.normal(
            0.0, 0.3, size=len(t)
        )
        res_mcf_miss = fooof_analyzer.quantify_beta_bursts_and_trends(
            sig_low_only,
            fs=fs,
            manual_cf=2.0,
            beta_range=(22.0, 28.0),
            opt_model="ms-specparam",
        )
        self.assertTrue(res_mcf_miss["success"])

        # _fit_sliding_fooof_batch short-mask & multi-harmonic line-noise interpolation
        ap_s, flat_s, pk_s = fooof_analyzer._fit_sliding_fooof_batch(
            np.array([1.0, 2.0, 3.0]),
            np.ones((2, 3)),
            f_range=(1.0, 115.0),
            max_n_peaks=3,
            min_peak_height=0.08,
            peak_width_limits=(1.5, 12.0),
            proximity_threshold=2.0,
            opt_model="default",
            ignore_line_hz=None,
        )
        self.assertEqual(ap_s.shape, (2,))
        self.assertEqual(flat_s.shape, (2, 0))
        self.assertEqual(pk_s, [[], []])

        f_grid = np.linspace(1.0, 160.0, 320)
        p_grid = np.vstack([10.0 / (f_grid**1.5), 12.0 / (f_grid**1.4)])
        ap_ln, flat_ln, _ = fooof_analyzer._fit_sliding_fooof_batch(
            f_grid,
            p_grid,
            f_range=(1.0, 155.0),
            max_n_peaks=3,
            min_peak_height=0.08,
            peak_width_limits=(1.5, 12.0),
            proximity_threshold=2.0,
            opt_model="ms-specparam",
            ignore_line_hz=50.0,
        )
        self.assertEqual(ap_ln.shape[0], 2)
        self.assertEqual(flat_ln.shape[0], 2)

        self.assertFalse(
            fooof_analyzer.quantify_beta_bursts_and_trends(np.array([]), fs=fs)[
                "success"
            ]
        )
        res_short = fooof_analyzer.quantify_beta_bursts_and_trends(
            sig[:20], fs=fs
        )
        self.assertFalse(res_short["success"])
        res_all_nan = fooof_analyzer.quantify_beta_bursts_and_trends(
            np.full(600, np.nan), fs=fs
        )
        self.assertFalse(res_all_nan["success"])

        # _extract_empirical_beta_peak_hz edge cases (mismatched shape, out-of-band, all-NaN, valid)
        self.assertIsNone(
            DataProcessor._extract_empirical_beta_peak_hz(
                np.array([1.0, 2.0]), np.ones((3, 4))
            )
        )
        self.assertIsNone(
            DataProcessor._extract_empirical_beta_peak_hz(
                np.array([1.0, 5.0]), np.ones((2, 4)), target_band=(13.0, 30.0)
            )
        )
        self.assertIsNone(
            DataProcessor._extract_empirical_beta_peak_hz(
                np.array([15.0, 20.0]),
                np.full((2, 4), np.nan),
                target_band=(13.0, 30.0),
            )
        )
        pk_hz = DataProcessor._extract_empirical_beta_peak_hz(
            np.array([10.0, 18.0, 25.0]),
            np.array([[1.0, 1.0], [9.0, 9.0], [2.0, 2.0]]),
        )
        self.assertEqual(pk_hz, 18.0)
        self.assertEqual(
            DataProcessor._extract_empirical_beta_peak_hz(
                np.array([13.0, 20.0]),
                np.array([[10.0, 10.0], [2.0, 2.0]]),
                target_band=(13.0, 30.0),
            ),
            13.0,
        )
        self.assertIsNone(
            DataProcessor._get_cached_beta_analysis(
                np.zeros(200), sample_rate=250.0
            )
        )
        self.assertAlmostEqual(
            float(fooof_analyzer.gaussian(np.array([22.0]), 1.0, 20.0, 4.0)[0]),
            float(np.exp(-0.5)),
            places=12,
        )
        slope_fl, int_fl = fooof_analyzer._fast_linreg_1d(
            np.array([1.0, 2.0, 3.0]), np.array([3.0, 5.0, 7.0])
        )
        self.assertAlmostEqual(slope_fl, 2.0, places=12)
        self.assertAlmostEqual(int_fl, 1.0, places=12)

        # prepare_brainsense_beta_burst_and_trends with channel_params overrides,
        # missing/empty/short channels, and cache hit
        td_records = [
            {
                "key": "r1",
                "0-2-Left": {"TimeDomainData": sig, "SampleRateInHz": fs},
                "bad": "skip",
                "missing_td": {"SampleRateInHz": fs},
                "empty_td": {"TimeDomainData": [], "SampleRateInHz": fs},
                "short": {"TimeDomainData": sig[:20], "SampleRateInHz": fs},
            }
        ]
        ch_params = {
            0: {
                "aperiodic_mode": "fixed",
                "ignore_line_hz": 50.0,
                "sort_peaks_by": "power",
                "burst_duration_mode": "cycles",
                "target_band": (13.0, 30.0),
                "min_burst_ms": 100.0,
                "min_burst_cycles": 2.0,
                "prolonged_burst_cycles": 6.0,
            }
        }
        b1 = DataProcessor.prepare_brainsense_beta_burst_and_trends(
            td_records, channel_params=ch_params
        )
        b2 = DataProcessor.prepare_brainsense_beta_burst_and_trends(
            td_records, channel_params=ch_params
        )
        self.assertEqual(len(b1), 1)
        self.assertEqual(len(b2), 1)

    def test_time_frequency_batch_and_gapped_smoothing_caches(self):
        """Cover 2-channel CWT/STFT batching and gapped smoothed cache hits."""
        fs = 250.0
        t = np.arange(1000, dtype=np.float64) / fs
        s1 = 10.0 * np.sin(2.0 * np.pi * 20.0 * t)
        s2 = 8.0 * np.sin(2.0 * np.pi * 15.0 * t)
        batch_td = [
            {
                "key": "batch_rec",
                "0-2-Left": {"TimeDomainData": s1, "SampleRateInHz": fs},
                "1-3-Right": {"TimeDomainData": s2, "SampleRateInHz": fs},
            }
        ]
        # Unsmoothed then smoothed gap-free batch (hits Tier-1 & Tier-2 caches)
        sp0 = DataProcessor.prepare_brainsense_timedomain_spectrogram(
            batch_td, interval=0
        )
        sp1 = DataProcessor.prepare_brainsense_timedomain_spectrogram(
            batch_td, interval=15
        )
        sp2 = DataProcessor.prepare_brainsense_timedomain_spectrogram(
            batch_td, interval=15
        )
        self.assertEqual(len(sp0), 2)
        self.assertEqual(len(sp1), 2)
        self.assertEqual(len(sp2), 2)

        sc0 = DataProcessor.prepare_brainsense_timedomain_scalogram(
            batch_td, interval=0
        )
        sc1 = DataProcessor.prepare_brainsense_timedomain_scalogram(
            batch_td, interval=15
        )
        sc2 = DataProcessor.prepare_brainsense_timedomain_scalogram(
            batch_td, interval=15
        )
        self.assertEqual(len(sc0), 2)
        self.assertEqual(len(sc1), 2)
        self.assertEqual(len(sc2), 2)

        # Gapped spectrogram + scalogram with tiny initial segment (<8 samples) + valid segment
        # and malformed channel entries, run twice to hit cached_gap_sm
        gapped_td = [
            {
                "key": "gap_rec",
                "bad_ch": 123,
                "no_sr": {"TimeDomainData": [1.0, 2.0]},
                "all_zero": {
                    "TimeDomainData": [0.0, 0.0],
                    "SampleRateInHz": fs,
                },
                "0-2-Left": {
                    "TimeDomainData": s1,
                    "SampleRateInHz": fs,
                    "Integrity": {
                        "packet_drop_gaps": [
                            {
                                "type": "packet_drop",
                                "sample_idx": 4,
                                "missing_ms": 200.0,
                                "missing_packets": 1,
                            },
                            {
                                "type": "packet_drop",
                                "sample_idx": 500,
                                "missing_ms": 1000.0,
                                "missing_packets": 4,
                            },
                        ]
                    },
                },
            }
        ]
        for _ in range(2):
            g_sp = DataProcessor.prepare_brainsense_timedomain_spectrogram(
                gapped_td, interval=12
            )
            g_sc = DataProcessor.prepare_brainsense_timedomain_scalogram(
                gapped_td, interval=12
            )
            self.assertEqual(len(g_sp), 1)
            self.assertEqual(len(g_sc), 1)

    def test_pac_cfc_methods_and_comodulogram_branches(self):
        """Cover PAC/PPC/AAC sliding CFC and 2D comodulogram z-score & averaging."""
        fs = 250.0
        t = np.arange(1500, dtype=np.float64) / fs
        ph = 2.0 * np.pi * 18.0 * t
        sig = 8.0 * np.sin(ph) + 4.0 * (1.0 + 0.7 * np.cos(ph)) * np.sin(
            2.0 * np.pi * 76.0 * t
        )
        gapped_rec = [
            {
                "key": "cfc_rec",
                "0-2-Left": {
                    "TimeDomainData": sig,
                    "SampleRateInHz": fs,
                    "StimHz": 160.0,
                    "StimMa": 2.0,
                    "Integrity": {
                        "packet_drop_gaps": [
                            {
                                "type": "packet_drop",
                                "sample_idx": 750,
                                "missing_ms": 500.0,
                                "missing_packets": 2,
                            }
                        ]
                    },
                },
            }
        ]
        for meth in ("pac", "ppc", "aac"):
            out_cfc = DataProcessor.prepare_brainsense_timedomain_cfc(
                gapped_rec,
                method=meth,
                interval=5,
                window_sec=2.0,
                step_sec=0.5,
            )
            self.assertEqual(len(out_cfc), 1)
        self.assertEqual(
            DataProcessor.prepare_brainsense_timedomain_cfc(
                gapped_rec, method="unknown_method"
            ),
            [],
        )

        # Edge cases in prepare_brainsense_timedomain_cfc: alt keys ("data"/"fs"),
        # ConcatenateAcrossGaps=True, single-window segment (<window_sec), and empty/non-dict skips
        edge_cfc_rec = [
            {
                "key": "edge_cfc",
                "non_dict": 42,
                "empty_ch": {"TimeDomainData": [], "SampleRateInHz": fs},
                "alt_concat": {
                    "data": sig[:320],
                    "fs": fs,
                    "ConcatenateAcrossGaps": True,
                },
            }
        ]
        out_edge_cfc = DataProcessor.prepare_brainsense_timedomain_cfc(
            edge_cfc_rec, method="pac", interval=0, window_sec=4.0, step_sec=0.5
        )
        self.assertEqual(len(out_edge_cfc), 1)

        # Short surrogate permutation fallback (n_samp <= 200)
        perms_short = DataProcessor._build_surrogate_perm_indices(120, 4)
        self.assertEqual(len(perms_short), 4)

        # Multi-session 2D comodulogram across pac/ppc/aac/unknown + z_score_norm + stim_hz alias warning
        two_sess = [
            {
                "key": "s1",
                "bad": "skip",
                "empty": {"TimeDomainData": [], "SampleRateInHz": fs},
                "0-2-Left": {
                    "TimeDomainData": sig,
                    "SampleRateInHz": fs,
                    "StimHz": 160.0,
                    "StimMa": 1.8,
                },
            },
            {
                "key": "s2",
                "0-2-Left": {
                    "data": sig * 1.1 + 0.5,
                    "fs": fs,
                    "StimHz": 160.0,
                    "StimMa": 2.2,
                    "ConcatenateAcrossGaps": True,
                },
            },
        ]
        for meth, z_norm in (
            ("pac", True),
            ("ppc", True),
            ("aac", True),
            ("aac", False),
            ("invalid_meth", False),
        ):
            out_2d = DataProcessor.prepare_2d_pac_comodulogram(
                two_sess,
                method=meth,
                phase_range=(12.0, 24.0),
                amp_range=(65.0, 95.0),
                phase_step=6.0,
                amp_step=15.0,
                z_score_norm=z_norm,
                n_surrogates=8,
                smooth_sigma=0.8,
            )
            self.assertEqual(len(out_2d["individual"]), 2)
            self.assertEqual(len(out_2d["averaged"]), 1)

        # Sub-2s segments fallback (`if not viable:`) in prepare_2d_pac_comodulogram
        sub2s_rec = [
            {
                "key": "sub2s",
                "0-2-Left": {
                    "TimeDomainData": sig[:600],
                    "SampleRateInHz": fs,
                    "Integrity": {
                        "packet_drop_gaps": [
                            {
                                "sample_idx": 300,
                                "missing_ms": 500.0,
                                "missing_packets": 2,
                            }
                        ]
                    },
                },
            }
        ]
        out_sub2s = DataProcessor.prepare_2d_pac_comodulogram(
            sub2s_rec,
            phase_range=(12.0, 24.0),
            amp_range=(65.0, 95.0),
            phase_step=6.0,
            amp_step=15.0,
            n_surrogates=4,
            smooth_sigma=0.0,
        )
        self.assertEqual(len(out_sub2s["individual"]), 1)

    def test_stim_artifact_remover_classifications_and_parrm_directions(self):
        """Cover narrowband peak classifications, powerline aliases, and PARRM."""
        fs = 250.0
        aliases = stim_artifact_remover.compute_aliased_stim_frequencies(
            130.0, fs=fs, max_harmonic=3, include_powerline_hz=50.0
        )
        self.assertIn(50.0, aliases)
        self.assertIn(100.0, aliases)
        aliases_pw_only = (
            stim_artifact_remover.compute_aliased_stim_frequencies(
                0.0, fs=fs, include_powerline_hz=60.0
            )
        )
        self.assertIn(60.0, aliases_pw_only)
        self.assertEqual(
            stim_artifact_remover._compute_peak_attenuation_db(
                np.zeros(20), np.zeros(20), fs, [60.0]
            ),
            (0.0, 0.0),
        )
        x_opt, _ = stim_artifact_remover._matlab_fminsearch_1d(
            lambda x: (x - 0.01) ** 2, 0.0, max_fun_evals=30, max_iter=30
        )
        self.assertAlmostEqual(x_opt, 0.01, places=3)

        # Short signal fallbacks
        self.assertEqual(
            stim_artifact_remover.scan_narrowband_artifact_peaks(
                np.zeros(100), fs=fs
            ),
            [],
        )
        det_short = stim_artifact_remover.auto_detect_stim_frequency(
            np.zeros(64), fs=fs
        )
        self.assertFalse(det_short["artifact_suspected"])
        parrm_short = stim_artifact_remover.run_parrm(np.zeros(16), fs=fs)
        self.assertEqual(parrm_short["active_tap_count"], 0)

        # Synthesize narrowband lines hitting all _classify_peak branches:
        # 60 Hz (direct fundamental & alias subharmonic of 130->120 Hz),
        # 45 Hz (1/4 subharmonic of 180 Hz), 120 Hz (folded alias of 130 Hz),
        # 55 Hz (3/2 of 130 Hz = 195 -> 55 Hz fractional subharmonic),
        # plus unassociated lines at 28 Hz (<35 Hz) and 88 Hz (>=35 Hz)
        t = np.arange(4000, dtype=np.float64) / fs
        rng = np.random.default_rng(5)
        multi_line = (
            rng.normal(0.0, 0.4, size=len(t))
            + 12.0 * np.sin(2.0 * np.pi * 120.0 * t)
            + 10.0 * np.sin(2.0 * np.pi * 60.0 * t)
            + 9.0 * np.sin(2.0 * np.pi * 55.0 * t)
            + 9.0 * np.sin(2.0 * np.pi * 65.0 * t)
        )
        pks_cand = stim_artifact_remover.scan_narrowband_artifact_peaks(
            multi_line, fs=fs, candidate_rates_hz=[130.0, 65.0]
        )
        self.assertGreaterEqual(len(pks_cand), 3)

        unassoc = (
            rng.normal(0.0, 0.3, size=len(t))
            + 12.0 * np.sin(2.0 * np.pi * 28.0 * t)
            + 12.0 * np.sin(2.0 * np.pi * 88.0 * t)
        )
        pks_un = stim_artifact_remover.scan_narrowband_artifact_peaks(
            unassoc, fs=fs, candidate_rates_hz=[]
        )
        self.assertGreaterEqual(len(pks_un), 2)

        # Clean signal fallback in auto_detect_stim_frequency (8000 samples -> 4 Welch segments, low speckle)
        det_clean = stim_artifact_remover.auto_detect_stim_frequency(
            rng.normal(0.0, 1.0, size=8000), fs=fs, candidate_rates_hz=[140.0]
        )
        self.assertFalse(det_clean["artifact_suspected"])

        # run_parrm with direction="past", "future", and Nyquist 125.0 Hz safeguard
        for dir_mode, sf_hz, ref_p in (
            ("past", 130.0, False),
            ("future", 130.0, False),
            ("both", 125.0, True),
        ):
            r_p = stim_artifact_remover.run_parrm(
                multi_line[:1500],
                fs=fs,
                stim_freq_hz=sf_hz,
                win_time_sec=1.0,
                direction=dir_mode,
                refine_period=ref_p,
            )
            self.assertEqual(len(r_p["clean_signal"]), 1500)

    def test_device_lead_longitudinal_and_emr_summary(self):
        """Cover compute_longitudinal_session_delta and generate_clinical_emr_note_summary."""
        raw_json = {
            "LeadConfiguration": {
                "Final": [
                    {
                        "Hemisphere": "HemisphereLocationDef.Left",
                        "LeadLocation": "BrainLocationDef.Gpi",
                        "Model": "LeadModelDef.LEAD_3391",
                        "TipOffset": "TipOffsetDef.ZERO",
                    },
                    {
                        "Hemisphere": "HemisphereLocationDef.Right",
                        "LeadLocation": "BrainLocationDef.Stn",
                        "Model": "LeadModelDef.LEAD_B33005",
                        "TipOffset": "TipOffsetDef.EIGHT",
                    },
                ]
            },
            "Groups": {
                "Initial": [
                    {
                        "GroupId": "GroupIdDef.GROUP_A",
                        "Active": True,
                        "ProgramSettings": {
                            "RateInHertz": 130,
                            "LeftHemisphere": {
                                "Programs": [
                                    {
                                        "AmplitudeInMilliAmps": 1.5,
                                        "PulseWidthInMicroSeconds": 60,
                                        "RateInHertz": 130,
                                    }
                                ]
                            },
                            "SensingChannel": [
                                {
                                    "HemisphereLocation": "HemisphereLocationDef.Left",
                                    "SensingSetup": {"FrequencyInHertz": 17.58},
                                }
                            ],
                        },
                    }
                ],
                "Final": [
                    {
                        "GroupId": "GroupIdDef.GROUP_B",
                        "Active": True,
                        "ProgramSettings": {
                            "RateInHertz": 130,
                            "LeftHemisphere": {
                                "Programs": [
                                    {
                                        "AmplitudeInMilliAmps": 2.4,
                                        "PulseWidthInMicroSeconds": 60,
                                        "RateInHertz": 130,
                                    }
                                ]
                            },
                            "SensingChannel": [
                                {
                                    "HemisphereLocation": "HemisphereLocationDef.Left",
                                    "SensingSetup": {"FrequencyInHertz": 19.53},
                                }
                            ],
                        },
                    }
                ],
            },
        }
        imp_data = {
            "Monopolar": {
                "Left": {
                    "2025-01-01": {
                        "Monopolar 0": 1100.0,
                        "Monopolar 1A": 1200.0,
                    },
                    "2025-04-01": {
                        "Monopolar 0": 1850.0,
                        "Monopolar 1A": 4800.0,
                    },
                },
                "Right": {
                    "2025-04-01": {"Monopolar 8": 150.0},
                },
            }
        }

        class _DummyModel:
            patient_info = {
                "First Name": "Ada",
                "Last Name": "Lovelace",
                "Diagnosis": "PD",
            }
            dev_info = {
                "Session Date": "2025-04-01 10:00",
                "Neurostimulator": "Percept RC",
            }
            _akku_info = {"Battery Percentage": "92%"}
            _lead_config_info = {
                "Left": "SenSight B33015",
                "Right": "SenSight B33005",
            }
            _json_data = raw_json

            @staticmethod
            def get_data(name):
                if name == "Impedance":
                    return imp_data
                return []

        export_ctx = {
            "precomputed_plot_data": {
                "MCR": {
                    "mcr_ranking": {
                        "hemispheres": {
                            "Left": {
                                "target_nucleus": "GPi",
                                "top1_contact": "1A",
                                "top2_contact": "1B",
                                "top1_adbs_contact": "1A",
                                "top1_adbs_sense_pair": "0-2",
                                "adbs_retention_pct": 98.5,
                                "fractional_split": {
                                    "azimuthal_split_str": "70% 1A / 30% 1B",
                                    "axial_split_str": "100% Level 1",
                                },
                                "foi_recommendation": {
                                    "foi_display": "19.53 Hz ± 2.5 Hz",
                                    "phenotype": "Low-Beta Dominant",
                                },
                            }
                        }
                    }
                },
                "LFP Timeline": {
                    "lfp_log_plot_data": [
                        {
                            "Hemisphere": "Left",
                            "DateTime": [
                                datetime(2025, 4, 1, 9, 0)
                                + timedelta(minutes=10 * i)
                                for i in range(12)
                            ],
                            "LFP": [100.0 + 10.0 * i for i in range(12)],
                            "Amplitude": [2.0] * 12,
                        }
                    ]
                },
            }
        }
        ui_state = {
            "mcr_tw_table_Left": [
                {
                    "Contact": "1A",
                    "Effect_mA": 1.2,
                    "SE_mA": 3.8,
                    "SE_Type": "Capsule",
                },
                {
                    "Contact": "2A",
                    "Effect_mA": 2.0,
                    "SE_mA": 2.5,
                    "SE_Type": "",
                },
            ]
        }
        emr = DataProcessor.generate_clinical_emr_note_summary(
            model=_DummyModel(),
            export_context=export_ctx,
            clinician_notes="Titrate Group B +0.2 mA over 2 weeks.",
            ui_state=ui_state,
        )
        txt = emr["emr_plain_text"]
        self.assertIn("Ada Lovelace", txt)
        self.assertIn("wide-span lead", txt)
        self.assertIn("[ALERT] Flagged Monopolar Impedance", txt)
        self.assertIn("Longitudinal Impedance Shift", txt)
        self.assertIn("Bedside Therapeutic Window", txt)
        self.assertIn("CHRONIC LFP TIMELINE", txt)
        self.assertIn("CLINICIAN ASSESSMENT & PLAN", txt)

        delta_rep = DataProcessor.compute_longitudinal_session_delta(
            raw_json,
            {
                "Monopolar": {
                    "Left": {
                        "2025-01-01": {
                            "Monopolar 0": 1000.0,
                            "Monopolar 1": 1000.0,
                            "Monopolar 2": 1200.0,
                        },
                        "2025-04-01": {
                            "Monopolar 0": 1200.0,
                            "Monopolar 1": 1500.0,
                            "Monopolar 2": 1000.0,
                        },
                    }
                }
            },
        )
        by_contact = {
            row["contact"]: row for row in delta_rep["impedance_deltas"]
        }
        self.assertEqual(by_contact["0"]["delta_ohm"], 200.0)
        self.assertFalse(by_contact["0"]["is_significant"])
        self.assertEqual(by_contact["1"]["delta_ohm"], 500.0)
        self.assertTrue(by_contact["1"]["is_significant"])
        self.assertEqual(by_contact["2"]["delta_ohm"], -200.0)
        self.assertFalse(by_contact["2"]["is_significant"])

        shared_plot = [
            {
                "Hemisphere": "Left",
                "DateTime": [
                    f"2025-04-01T10:{10 * i:02d}:00Z" for i in range(5)
                ],
                "LFP": [100.0, 200.0, 300.0, 400.0, 500.0],
                "UpperLfpThresholdSequence": [450.0] * 5,
                "LowerLfpThresholdSequence": [250.0] * 5,
                "AdaptiveModeSequence": ["ADAPTIVE"] * 5,
            }
        ]
        DataProcessor.compute_threshold_zone_residency(shared_plot)
        shared_plot[0]["LowerLfpThresholdSequence"] = [150.0] * 5
        res_mid_lo = DataProcessor.compute_threshold_zone_residency(shared_plot)
        self.assertEqual(
            res_mid_lo["hemispheres"]["Left"]["lower_threshold"], 150.0
        )

    def test_monopolar_review_foi_aliases_clinical_contacts_and_tw_fusion(self):
        """Cover recommend_brainsense_foi_and_check_aliases, clinical contacts, and TW fusion."""
        # 1. High-res (>512 bins) PSD with Dual-Beta, High-Beta only, No-Beta,
        # empirical fallback (peaks_list=None), Non-Beta (4-12 Hz), and stim aliases
        f_hi = np.linspace(1.0, 125.0, 620)
        base_psd = 10.0 / (f_hi**1.5)
        psd_alias_inband = base_psd.copy()
        # Inject sharp +25 dB stimulation alias at 90 Hz (intrudes <96.68 Hz!)
        idx_90 = int(np.argmin(np.abs(f_hi - 90.0)))
        psd_alias_inband[idx_90] *= 500.0
        # Inject beta bumps for empirical polyfit fallback
        psd_alias_inband += 4.0 * np.exp(-0.5 * ((f_hi - 17.0) / 1.8) ** 2)
        psd_alias_inband += 3.0 * np.exp(-0.5 * ((f_hi - 26.0) / 2.2) ** 2)

        r_emp = DataProcessor.recommend_brainsense_foi_and_check_aliases(
            f_hi, psd_alias_inband, peaks_list=None, nominal_stim_rate_hz=160.0
        )
        self.assertTrue(r_emp["available"])
        self.assertEqual(r_emp["phenotype"], "Dual-Beta")
        self.assertTrue(r_emp["alias_detected"])
        self.assertFalse(r_emp["alias_in_rolloff_zone"])

        # <=512 bins branch with roll-off alias at 120 Hz + High-Beta only + No-Beta
        f_lo = np.linspace(1.0, 125.0, 250)
        psd_roll = 10.0 / (f_lo**1.5)
        psd_roll[int(np.argmin(np.abs(f_lo - 120.0)))] *= 400.0
        r_hb = DataProcessor.recommend_brainsense_foi_and_check_aliases(
            f_lo, psd_roll, peaks_list=[{"cf": 25.0, "pw": 0.4, "bw": 3.0}]
        )
        self.assertIn("High-Beta Dominant", r_hb["phenotype"])
        self.assertTrue(r_hb["alias_in_rolloff_zone"])

        r_nb = DataProcessor.recommend_brainsense_foi_and_check_aliases(
            f_lo, 10.0 / (f_lo**1.5), peaks_list=[{"cf": 18.0, "pw": 0.05}]
        )
        self.assertIn("No Prominent Beta", r_nb["phenotype"])

        # Non-Beta band (4-12 Hz): both with peaks_list and with empirical polyfit fallback
        psd_theta = 10.0 / (f_lo**1.5) + 8.0 * np.exp(
            -0.5 * ((f_lo - 7.5) / 1.2) ** 2
        )
        r_th_emp = DataProcessor.recommend_brainsense_foi_and_check_aliases(
            f_lo, psd_theta, peaks_list=None, freq_band=(4.0, 12.0)
        )
        self.assertTrue(r_th_emp["available"])
        r_th_pk = DataProcessor.recommend_brainsense_foi_and_check_aliases(
            f_lo,
            psd_theta,
            peaks_list=[
                {"cf": 7.5, "pw": 0.5, "bw": 2.0},
                {"cf": 10.0, "pw": 0.3, "bw": 2.0},
            ],
            freq_band=(4.0, 12.0),
        )
        self.assertIsNotNone(r_th_pk["secondary_peak"])
        r_th_none = DataProcessor.recommend_brainsense_foi_and_check_aliases(
            f_lo, 10.0 / (f_lo**1.5), peaks_list=[], freq_band=(60.0, 90.0)
        )
        self.assertIn("No Prominent", r_th_none["phenotype"])

        # 2. _extract_active_clinical_contacts rich electrode & impedance configurations
        rich_json = {
            "LeadConfiguration": {
                "Final": [
                    {
                        "Hemisphere": "Left",
                        "Model": "3391",
                        "LeadLocation": "VIM",
                        "TipOffset": "ZERO",
                    },
                    {
                        "Hemisphere": "Right",
                        "Model": "B33005",
                        "LeadLocation": "STN",
                        "TipOffset": "EIGHT",
                    },
                ]
            },
            "Groups": {
                "Final": [
                    {
                        "GroupId": "GROUP_A",
                        "Active": True,
                        "ProgramSettings": {
                            "LeftHemisphere": {
                                "Programs": [
                                    {
                                        "AmplitudeInMilliAmps": 3.0,
                                        "ElectrodeState": [
                                            {
                                                "Electrode": "ElectrodeDef.Case",
                                                "ElectrodeStateResult": "ElectrodeStateDef.Positive",
                                            },
                                            {
                                                "Electrode": "ElectrodeDef.One_A",
                                                "ElectrodeStateResult": "ElectrodeStateDef.Negative",
                                                "ElectrodeAmplitudeInMilliAmps": 1.0,
                                            },
                                            {
                                                "Electrode": "ElectrodeDef.One_B",
                                                "ElectrodeStateResult": "ElectrodeStateDef.Negative",
                                                "ElectrodeAmplitudeInMilliAmps": 1.0,
                                            },
                                            {
                                                "Electrode": "ElectrodeDef.One_C",
                                                "ElectrodeStateResult": "ElectrodeStateDef.Negative",
                                                "ElectrodeAmplitudeInMilliAmps": 1.0,
                                            },
                                        ],
                                    }
                                ]
                            },
                            "RightHemisphere": {
                                "Programs": [
                                    {
                                        "AmplitudeInMilliAmps": 2.5,
                                        "ElectrodeState": [
                                            {
                                                "Electrode": "ElectrodeDef.Case",
                                                "ElectrodeStateResult": "ElectrodeStateDef.Positive",
                                            },
                                            {
                                                "Electrode": "ElectrodeDef.Nine_A",
                                                "ElectrodeStateResult": "ElectrodeStateDef.Negative",
                                                "ElectrodeAmplitudeInMilliAmps": 1.5,
                                            },
                                            {
                                                "Electrode": "ElectrodeDef.Nine_B",
                                                "ElectrodeStateResult": "ElectrodeStateDef.Negative",
                                                "ElectrodeAmplitudeInMilliAmps": 0.5,
                                            },
                                            {
                                                "Electrode": "ElectrodeDef.Nine_C",
                                                "ElectrodeStateResult": "ElectrodeStateDef.Negative",
                                                "ElectrodeAmplitudeInMilliAmps": 0.5,
                                            },
                                            {
                                                "Electrode": "ElectrodeDef.Ten",
                                                "ElectrodeStateResult": "ElectrodeStateDef.Positive",
                                                "ElectrodeAmplitudeInMilliAmps": 1.0,
                                            },
                                        ],
                                    }
                                ]
                            },
                        },
                    }
                ]
            },
            "Impedance": [
                {
                    "TestCurrentMA": 0.07,
                    "Hemisphere": [
                        {
                            "Hemisphere": "HemisphereLocationDef.Left",
                            "SessionImpedance": {
                                "Monopolar": [
                                    {"Electrode2": "Zero", "ResultValue": 1200},
                                    {
                                        "Electrode2": "One_A",
                                        "ResultValue": 15000,
                                    },
                                    {
                                        "Electrode2": "One_B",
                                        "ResultValue": 4500,
                                    },
                                    {
                                        "Electrode2": "One_C",
                                        "ResultValue": 2500,
                                    },
                                    {"Electrode2": "Two_A", "ResultValue": 120},
                                ]
                            },
                        }
                    ],
                }
            ],
        }
        clin = DataProcessor.extract_active_clinical_contacts(rich_json)
        self.assertTrue(clin["Left"]["is_wide_span_lead"])
        self.assertTrue(clin["Left"]["case_positive"])
        self.assertIn("1A", clin["Right"]["active_contacts"])
        self.assertIn("2", clin["Right"]["anode_contacts"])

        # Bipolar-only & cathode-only circuit configurations (no Case+)
        bipolar_json = {
            "Groups": {
                "Final": [
                    {
                        "GroupId": "GROUP_B",
                        "Active": True,
                        "ProgramSettings": {
                            "LeftHemisphere": {
                                "Programs": [
                                    {
                                        "ElectrodeState": [
                                            {
                                                "Electrode": "ElectrodeDef.One_A",
                                                "ElectrodeStateResult": "Negative",
                                            },
                                            {
                                                "Electrode": "ElectrodeDef.One_B",
                                                "ElectrodeStateResult": "Negative",
                                            },
                                            {
                                                "Electrode": "ElectrodeDef.One_C",
                                                "ElectrodeStateResult": "Negative",
                                            },
                                        ]
                                    }
                                ]
                            },
                            "RightHemisphere": {
                                "Programs": [
                                    {
                                        "AmplitudeInMilliAmps": 1.8,
                                        "ElectrodeState": [
                                            {
                                                "Electrode": "ElectrodeDef.Eight",
                                                "ElectrodeStateResult": "Negative",
                                            },
                                            {
                                                "Electrode": "ElectrodeDef.Ten",
                                                "ElectrodeStateResult": "Positive",
                                            },
                                        ],
                                    }
                                ]
                            },
                        },
                    }
                ]
            }
        }
        clin_bp = DataProcessor.extract_active_clinical_contacts(bipolar_json)
        self.assertIn("Ring", clin_bp["Left"]["circuit_summary"])
        self.assertIn("Bipolar", clin_bp["Right"]["return_str"])

        # Fractional current split across ring, low-selectivity, single-seg, and 2-seg steering
        segs = ["0", "1A", "1B", "1C", "2A", "2B", "2C", "3"]
        for z_c, th_c, r_th, c_list, top1 in (
            (0.2, 45.0, 0.5, ["0", "1", "2", "3"], "0"),
            (1.5, 60.0, 0.05, segs, "1A"),
            (1.0, 0.0, 0.65, segs, "1A"),
            (1.0, 5.0, 0.65, segs, "1A"),
            (1.0, 85.0, 0.65, segs, "1A"),
            (1.0, 119.8, 0.65, segs, "1A"),
            (1.8, 232.0, 0.70, segs, "1B"),
            (2.4, 300.0, 0.55, segs, "2C"),
        ):
            f_sp = DataProcessor.compute_fractional_current_split(
                {}, z_c, th_c, r_th, c_list, top1_contact=top1
            )
            self.assertIn("azimuthal_mode", f_sp)
            self.assertIn("axial_split_str", f_sp)

        # 3. resolve_percept_compatible_sensing_pair & fuse_mcr_with_therapeutic_window
        for lbl in ("0", "1A", "2B", "3", "INVALID"):
            sp = DataProcessor.resolve_percept_compatible_sensing_pair(
                lbl, flagged_contacts={"0": 5500, "1A": 6000}
            )
            self.assertIn("adbs_compatible", sp)

        ranking_rows = [
            {"Rank": 1, "Contact": "1A", "CompositeScore": 92.0},
            {"Rank": 2, "Contact": "1B", "CompositeScore": 84.0},
            {"Rank": 3, "Contact": "2A", "CompositeScore": 75.0},
            {"Rank": 4, "Contact": "2B", "CompositeScore": 65.0},
            {"Rank": 5, "Contact": "0", "CompositeScore": 55.0},
            {"Rank": 6, "Contact": "3", "CompositeScore": 45.0},
        ]
        tw_entries = [
            {
                "Contact": "1A",
                "Effect_mA": 1.0,
                "SE_mA": 3.5,
                "SE_Type": "Capsule",
            },
            {
                "Contact": "1B",
                "Effect_mA": 1.5,
                "SE_mA": 2.8,
                "SE_Type": "Paresthesia",
            },
            {
                "Contact": "2A",
                "Effect_mA": 2.0,
                "SE_mA": 2.6,
                "SE_Type": "Dysarthria",
            },
            {
                "Contact": "2B",
                "Effect_mA": 2.5,
                "SE_mA": 2.2,
                "SE_Type": "Gaze",
            },
            {
                "Contact": "0",
                "Effect_mA": None,
                "SE_mA": 3.0,
                "SE_Type": "Nausea",
            },
        ]
        fused = DataProcessor.fuse_mcr_with_therapeutic_window(
            ranking_rows, tw_entries
        )
        self.assertEqual(len(fused), 6)
        classes = {r["Contact"]: r["TW_Class"] for r in fused}
        self.assertIn("Wide TW", classes["1A"])
        self.assertIn("Moderate TW", classes["1B"])
        self.assertIn("Narrow TW", classes["2A"])
        self.assertIn("No Window", classes["2B"])
        self.assertIn("Side Effect at", classes["0"])
        self.assertEqual(classes["3"], "Unassessed")

    def test_timeline_bouts_residency_events_and_proposals(self):
        """Cover adaptive bouts, residency branches, event-triggered curves, and med schedule."""
        base_dt = datetime(2025, 6, 1, 0, 0)
        dts = [base_dt + timedelta(minutes=10 * i) for i in range(180)]
        # Awake high-beta vs low-beta across hemispheres
        lfp_left = [300.0 if (8 <= dt.hour < 20) else 90.0 for dt in dts]
        lfp_right = [80.0 if (8 <= dt.hour < 20) else 220.0 for dt in dts]
        plot_data = [
            {
                "Hemisphere": "Left",
                "DateTime": dts,
                "LFP": lfp_left,
                "Amplitude": [2.0] * len(dts),
                "UpperLfpThresholdSequence": [150.0] * len(dts),
                "LowerLfpThresholdSequence": [110.0] * len(dts),
                "MonitorFrequencySequence": [17.58] * 90 + [21.48] * 90,
                "SensingChannelSequence": ["0-2"] * len(dts),
                "adaptive_stamp": [
                    {
                        "adaptive": True,
                        "start": "2025-06-01T08:00:00Z",
                        "end": "2025-06-01T14:00:00Z",
                    },
                    {
                        "adaptive": True,
                        "start": "2025-06-01T14:10:00Z",
                        "end": "2025-06-01T18:00:00Z",
                    },
                    {
                        "adaptive": True,
                        "start": "2025-06-02T01:00:00Z",
                        "end": "2025-06-02T05:00:00Z",
                    },
                ],
            },
            {
                "Hemisphere": "Right",
                "DateTime": dts,
                "LFP": lfp_right,
                "Amplitude": [1.5] * len(dts),
                "MonitorFrequencySequence": [15.63] * 90 + [19.53] * 90,
                "UpperLfpThresholdX": [dts[0], dts[-1]],
                "UpperLfpThresholdY": [210.0, 210.0],
                "LowerLfpThresholdX": [dts[0], dts[-1]],
                "LowerLfpThresholdY": [130.0, 130.0],
            },
        ]

        bouts = DataProcessor.extract_adaptive_therapy_bouts(
            plot_data, x_range=("2025-06-01T00:00:00Z", "2025-06-02T06:00:00Z")
        )
        self.assertEqual(len(bouts), 2)

        # Residency with custom_thresholds & allowed_intervals (>=2 bouts)
        res_cust = DataProcessor.compute_threshold_zone_residency(
            plot_data,
            custom_thresholds={
                "Left": {"upper": 200.0, "lower": 120.0},
                "Right": {"upper": 200.0, "lower": 150.0},
            },
            allowed_intervals=[(b["start"], b["end"]) for b in bouts],
            explicit_window=True,
        )
        self.assertIn("2 Bouts", res_cust["scope_span_label"])
        self.assertEqual(
            res_cust["hemispheres"]["Left"]["clinical_guidance"], ""
        )
        self.assertEqual(
            res_cust["hemispheres"]["Right"]["clinical_guidance"], ""
        )
        self.assertEqual(
            res_cust["hemispheres"]["Left"]["threshold_source"],
            "Custom Reference Cutoffs (Historical Count)",
        )

        # Residency default hardware & simulated multi-FOI scoping
        res_hw = DataProcessor.compute_threshold_zone_residency(plot_data)
        self.assertIn("Left", res_hw["hemispheres"])
        self.assertIn("Right", res_hw["hemispheres"])

        # Event-triggered LFP response: normal post-event drop + pre-only fallback
        events = [
            {
                "Date Time": "2025-06-01T10:00:00Z",
                "Event Name": "Medication (Levodopa)",
            },
            {
                "Date Time": "2025-06-01T15:00:00Z",
                "Event Name": "Medication (Levodopa)",
            },
            {"Date Time": "2025-06-01T19:00:00Z", "Event Name": "Dyskinesia"},
        ]
        ev_med = DataProcessor.compute_event_triggered_lfp_response(
            plot_data, events, event_filter="Levodopa"
        )
        self.assertTrue(ev_med["has_events"])

        # Event near very end of timeline has pre-window points ONLY (no post-window),
        # exercising pre-window-only fallback!
        end_ev = [
            {
                "DateTime": (dts[-1] + timedelta(minutes=2)).isoformat(),
                "EventName": "CustomCheck",
            }
        ]
        ev_end = DataProcessor.compute_event_triggered_lfp_response(
            plot_data, end_ev, event_filter="UnmatchedFilterXYZ"
        )
        self.assertTrue(ev_end["has_events"])

        # Medication schedule parser & threshold proposal
        hrs = DataProcessor.parse_medication_schedule_hours(
            "08:00, 12:30; 17:00, 21, 17h00, 99:99"
        )
        self.assertEqual(
            [h["hour_float"] for h in hrs], [8.0, 12.5, 17.0, 21.0]
        )
        prop = DataProcessor.compute_adbs_threshold_proposal(
            plot_data,
            allowed_intervals=[(b["start"], b["end"]) for b in bouts],
        )
        self.assertIn("Left", prop["hemispheres"])
        prop_24h = DataProcessor.compute_adbs_threshold_proposal(
            plot_data, waking_only=False
        )
        self.assertIn("Right", prop_24h["hemispheres"])

        # Timestamp & circadian helper edge branches
        self.assertIsNone(DataProcessor._parse_comparable_ts(pd.NaT))
        self.assertIsNotNone(
            DataProcessor._parse_comparable_ts(
                pd.Timestamp("2025-05-01T10:00:00+02:00")
            )
        )
        self.assertIsNotNone(
            DataProcessor._parse_comparable_ts(
                pd.Timestamp("2025-05-01T10:00:00")
            )
        )
        self.assertIsNone(DataProcessor._parse_comparable_ts("   "))
        self.assertIsNone(DataProcessor._parse_comparable_ts("badZstring"))
        self.assertIsNone(DataProcessor._parse_comparable_ts(12345))

        dn_empty = DataProcessor._compute_day_night_modulation(None, None)
        self.assertIsNone(dn_empty["day_median"])
        dn_mixed = DataProcessor._compute_day_night_modulation(
            [
                "2025-05-01T10:00:00Z",
                "not_a_date",
                datetime(2025, 5, 1, 2, 0, tzinfo=timezone.utc),
                datetime(2025, 5, 1, 12, 0),
            ],
            ["bad_num", 100.0, 80.0, -5.0],
        )
        self.assertEqual(dn_mixed["night_median"], 80.0)

        self.assertEqual(DataProcessor._normalize_timeline_hemi_series([]), {})
        self.assertFalse(
            DataProcessor.prepare_circadian_actigraphy_heatmap([])["available"]
        )
        circ_dates = DataProcessor.prepare_circadian_actigraphy_heatmap(
            plot_data, allowed_dates=["2025-06-01"]
        )
        self.assertTrue(circ_dates["available"])
        self.assertFalse(
            DataProcessor.compute_event_triggered_lfp_response([], None)[
                "has_events"
            ]
        )

    def test_streaming_dose_response_stitching_virtual_rings_and_cropping(self):
        """Cover compute_streaming_dose_response, stitch, virtual rings, bandpass, and crop."""
        fs_td = 250.0
        fs_lfp = 2.0
        # 6 plateaus of 12 s each (72 s total -> 144 2Hz points, 18000 250Hz samples)
        # Each 24-sample plateau uses 4 hardware 6-sample hold blocks (including post-switch transient jump)
        ma_steps = [0.0, 1.0, 2.0, 3.0, 4.0, 0.0]
        ma_vec = np.repeat(ma_steps, 24)
        lfp_blocks = [
            [242.0, 238.0, 240.0, 241.0],
            [260.0, 202.0, 198.0, 200.0],
            [180.0, 142.0, 138.0, 140.0],
            [125.0, 96.0, 94.0, 95.0],
            [105.0, 81.0, 79.0, 80.0],
            [232.0, 228.0, 230.0, 231.0],
        ]
        lfp_vec = np.concatenate(
            [np.repeat(b_row, 6) for b_row in lfp_blocks]
        ).astype(float)
        t_sec = np.arange(len(ma_vec), dtype=float) / fs_lfp
        sidx_vec = (t_sec * fs_td).astype(float)

        n_td = int(len(ma_vec) * (fs_td / fs_lfp))
        t_td = np.arange(n_td, dtype=float) / fs_td
        amp_env = np.repeat([18.0, 15.0, 10.0, 6.0, 4.5, 17.5], 24 * 125)
        td_sig = amp_env * np.sin(2.0 * np.pi * 18.0 * t_td)
        # Inject one NaN and one transient spike (>5*MAD) to exercise td_250hz cleaning
        td_sig[200] = np.nan
        td_sig[1500:1510] = 650.0

        paired_dict = {
            "sample_rate_hz": fs_lfp,
            "fft_size": 256,
            "freq_hz": 18.0,
            "rate_hz": 130.0,
            "pulse_width_us": 60,
            "points": [
                {
                    "lfp": float(lfp_vec[i]),
                    "mA": float(ma_vec[i]),
                    "t_sec": float(t_sec[i]),
                    "sample_idx": float(sidx_vec[i]),
                }
                for i in range(len(ma_vec))
            ],
        }
        dr_full = DataProcessor.compute_streaming_dose_response(
            paired_lfp=paired_dict, td_signal=td_sig, fs_td=fs_td
        )
        self.assertTrue(dr_full["has_titration"])
        self.assertEqual(dr_full["titration_direction"], "multi_pass")
        self.assertIsNotNone(dr_full["td_250hz"])
        self.assertGreaterEqual(len(dr_full["td_250hz"]["steps"]), 2)

        # Non-beta target_band + proportional td alignment (no sidx_vec, t_arr[-1]*fs > len(td)*1.05)
        dr_prop = DataProcessor.compute_streaming_dose_response(
            lfp_vec=lfp_vec,
            ma_vec=ma_vec,
            t_sec=t_sec * 2.0,
            td_signal=td_sig,
            fs_td=fs_td,
            target_band=(6.0, 10.0),
        )
        self.assertTrue(dr_prop["has_titration"])
        self.assertIsNotNone(dr_prop["td_250hz"])

        # Unrecovered washout (<0.65x baseline drops trailing 0.0 -> step_up),
        # step_down protocol, minimal suppression, & <4 pts
        ma_unrec = np.repeat([0.0, 2.0, 3.5, 0.0], 20)
        lfp_unrec = np.repeat([250.0, 150.0, 90.0, 110.0], 20)
        dr_unrec = DataProcessor.compute_streaming_dose_response(
            lfp_vec=lfp_unrec, ma_vec=ma_unrec
        )
        self.assertEqual(dr_unrec["titration_direction"], "step_up")

        dr_down = DataProcessor.compute_streaming_dose_response(
            lfp_vec=np.repeat([90.0, 130.0, 190.0, 240.0], 16),
            ma_vec=np.repeat([3.0, 2.0, 1.0, 0.0], 16),
        )
        self.assertEqual(dr_down["titration_direction"], "step_down")

        dr_flat = DataProcessor.compute_streaming_dose_response(
            lfp_vec=np.repeat([200.0, 198.0, 196.0], 16),
            ma_vec=np.repeat([0.0, 1.0, 2.0], 16),
        )
        self.assertTrue(dr_flat["has_titration"])
        self.assertFalse(
            DataProcessor.compute_streaming_dose_response(
                lfp_vec=[1.0, 2.0], ma_vec=[0.0, 1.0]
            )["has_titration"]
        )

        # Continuous slow-ramp fallback (all distinct mA values, ~3 samples per 0.05 mA bin)
        ramp_ma = np.linspace(0.0, 1.5, 90)
        ramp_lfp = 220.0 - 60.0 * ramp_ma
        dr_ramp = DataProcessor.compute_streaming_dose_response(
            lfp_vec=ramp_lfp, ma_vec=ramp_ma
        )
        self.assertTrue(dr_ramp["has_titration"])

        # stitch_timedomain_recordings with stim_switch_gaps, packet_drop_gaps, sqc_artifact, PairedLfp
        s_a = np.sin(np.linspace(0, 10, 500))
        rec_stitch = [
            {
                "key": "2025-05-01T10:00:00Z",
                "0-2-Left [Rec 1]": {
                    "TimeDomainData": s_a,
                    "SampleRateInHz": 250.0,
                    "TicksInMses": "1000,1500",
                    "GlobalSequences": "1,2",
                    "GlobalPacketSizes": "250,250",
                    "BaseChannel": "0-2-Left",
                    "Integrity": {
                        "stim_switch_gaps": [
                            {"sample_idx": 250, "missing_ms": 200.0}
                        ],
                        "packet_drop_gaps": [
                            {
                                "sample_idx": 300,
                                "missing_ms": 500.0,
                                "missing_packets": 2,
                            }
                        ],
                        "sqc_artifact": True,
                        "sqc_channels": ["0-2-Left"],
                    },
                    "PairedLfp": {
                        "has_data": True,
                        "overrange_count": 1,
                        "points": [
                            {"sample_idx": 125.0, "lfp": 150.0, "mA": 1.5}
                        ],
                    },
                },
                "1-3-Right": {
                    "TimeDomainData": s_a,
                    "SampleRateInHz": 250.0,
                    "BaseChannel": "1-3-Right",
                },
            },
            {
                "key": "2025-05-01T10:01:00Z",
                "0-2-Left [Rec 2]": {
                    "TimeDomainData": s_a,
                    "SampleRateInHz": 250.0,
                    # Ticks reset (< prev_ticks[-1]) triggers datetime fallback!
                    "TicksInMses": "200,700",
                    "GlobalSequences": "1,2",
                    "GlobalPacketSizes": "250,250",
                    "BaseChannel": "0-2-Left",
                    "PairedLfp": {
                        "has_data": True,
                        "overrange_count": 0,
                        "points": [
                            {"sample_idx": 125.0, "lfp": 120.0, "mA": 2.0}
                        ],
                    },
                },
            },
        ]
        stitched = DataProcessor.stitch_timedomain_recordings(rec_stitch)
        self.assertGreaterEqual(len(stitched), 1)
        self.assertTrue(any("0-2-Left" in k for r in stitched for k in r))

        # crop_timedomain_interval (both concatenate_gaps=False and True)
        cropped = DataProcessor.crop_timedomain_interval(
            stitched, start_s=0.5, end_s=1.5, concatenate_gaps=False
        )
        cropped_cat = DataProcessor.crop_timedomain_interval(
            stitched, start_s=0.5, end_s=1.5, concatenate_gaps=True
        )
        self.assertGreaterEqual(len(cropped), 1)
        self.assertGreaterEqual(len(cropped_cat), 1)

        # reconstruct_indefinite_streaming_virtual_rings
        indef_rec = [
            {
                "key": "indef_1",
                "0-3-Left [Rec 1]": {
                    "TimeDomainData": [10.0, 20.0, 30.0, 40.0],
                    "SampleRateInHz": 250.0,
                    "BaseChannel": "0-3-Left",
                    "Integrity": {"total_samples": 4},
                },
                "1-3-Left [Rec 1]": {
                    "TimeDomainData": [4.0, 8.0, 12.0, 16.0],
                    "SampleRateInHz": 250.0,
                    "BaseChannel": "1-3-Left",
                },
                "0-2-Left [Rec 1]": {
                    "TimeDomainData": [7.0, 14.0, 21.0, 28.0],
                    "SampleRateInHz": 250.0,
                    "BaseChannel": "0-2-Left",
                },
            }
        ]
        virt = DataProcessor.reconstruct_indefinite_streaming_virtual_rings(
            indef_rec
        )
        self.assertIn("0-1-Left (Virtual) [Rec 1]", virt[0])
        self.assertIn("1-2-Left (Virtual) [Rec 1]", virt[0])
        self.assertIn("2-3-Left (Virtual) [Rec 1]", virt[0])

        # apply_bandpass_filter: invalid filter, gapped + 2D batch + NaN 1D fallback
        self.assertEqual(
            DataProcessor.apply_bandpass_filter(indef_rec, {}), indef_rec
        )
        bp_in = [
            {
                "key": "bp1",
                "ch_gapped": {
                    "TimeDomainData": np.sin(np.linspace(0, 20, 200)),
                    "SampleRateInHz": 250.0,
                    "Integrity": {
                        "packet_drop_gaps": [
                            {"sample_idx": 2, "missing_ms": 100.0},
                            {"sample_idx": 100, "missing_ms": 200.0},
                        ]
                    },
                },
                "ch_nan": {
                    "TimeDomainData": np.array([np.nan] + [1.0] * 63),
                    "SampleRateInHz": 250.0,
                },
                "ch_b1": {
                    "TimeDomainData": np.sin(np.linspace(0, 10, 120)),
                    "SampleRateInHz": 250.0,
                },
                "ch_b2": {
                    "TimeDomainData": np.cos(np.linspace(0, 10, 120)),
                    "SampleRateInHz": 250.0,
                },
            }
        ]
        bp_out = DataProcessor.apply_bandpass_filter(
            bp_in, {"low_freq": 5.0, "high_freq": 30.0, "filter_order": 3}
        )
        self.assertEqual(len(bp_out), 1)

        # expand_survey_companion_passes
        all_df = pd.DataFrame(
            [
                {
                    "Date Time": "2025-05-01T10:00:00Z",
                    "Channel": "ZERO_THREE_LEFT,ONE_THREE_LEFT",
                },
                {
                    "Date Time": "2025-05-01T10:02:00Z",
                    "Channel": "ONE_A_AND_ONE_B_LEFT,ONE_B_AND_ONE_C_LEFT",
                },
                {
                    "Date Time": "2025-05-01T10:04:00Z",
                    "Channel": "ONE_A_AND_TWO_A_LEFT",
                },
                {
                    "Date Time": "2025-05-01T12:00:00Z",
                    "Channel": "ZERO_TWO_LEFT",
                },
            ]
        )
        expanded = DataProcessor.expand_survey_companion_passes(
            all_df.iloc[[0]], all_df
        )
        self.assertEqual(len(expanded), 3)

    def test_streaming_lfp_pairing_hpf_pats_and_parrm_wrappers(self):
        """Cover BrainSenseLfp rollover/pairing, HPF resolution, PATS wrapper, and PARRM wrapper."""
        # 1. filter_brainsense_lfp & prepare_brainsense_lfp_plot_data (15-bit rollover + censored LFP)
        self.assertEqual(
            DataProcessor.filter_brainsense_lfp([], pd.DataFrame(), None), []
        )
        lfp_records = [
            {
                "FirstPacketDateTime": "2025-05-01T10:00:00Z",
                "SampleRateInHz": 2.0,
                "Channel": "ZERO_TWO_LEFT,EIGHT_TEN_RIGHT",
                "TherapySnapshot": {
                    "HighPassFilterInHertz": 1.5,
                    "Left": {
                        "FrequencyInHertz": 19.53,
                        "UpperLfpThreshold": 220.0,
                        "LowerLfpThreshold": 120.0,
                        "RateInHertz": 130.0,
                        "PulseWidthInMicroSecond": 60,
                        "StreamingAdaptiveMode": "SINGLE_THRESHOLD",
                        "AveragingDurationInMilliSeconds": 1000,
                    },
                    "Right": {
                        "FrequencyInHertz": 21.48,
                        "StreamingAdaptiveMode": "SINGLE_THRESHOLD_INVERSE",
                    },
                },
                "LfpData": [
                    "not_a_dict",
                    {
                        "Seq": 1,
                        "TicksInMs": 3276700,
                        "Left": {"LFP": 150.0, "mA": 1.2},
                        "Right": {"LFP": -1, "mA": 1.0},
                    },
                    {
                        "Seq": 2,
                        "TicksInMs": 400,  # 15-bit hardware timer rollover!
                        "Left": {"LFP": 160.0, "mA": 1.4},
                        "Right": {"LFP": 4294967295, "mA": 1.1},
                    },
                    {
                        "Seq": 3,
                        "TicksInMs": 2900,  # >1100 ms gap_before!
                        "Left": {"LFP": 170.0, "mA": 1.6},
                        "Right": {"LFP": 140.0, "mA": 1.2},
                    },
                ],
            }
        ]
        sel_df = pd.DataFrame([{"Date Time": "2025-05-01T10:00:00Z"}])
        lfp_plot = DataProcessor.filter_brainsense_lfp(
            lfp_records, sel_df, outlier_threshold=1.5
        )
        self.assertEqual(len(lfp_plot), 1)
        self.assertEqual(len(lfp_plot[0]["TicksInSec"]), 3)
        self.assertGreater(
            lfp_plot[0]["TicksInSec"][1], lfp_plot[0]["TicksInSec"][0]
        )

        # Raw list entry & missing TicksInMs in prepare_brainsense_lfp_plot_data
        raw_lfp_plot = DataProcessor.prepare_brainsense_lfp_plot_data(
            {
                "empty": [],
                "non_dicts": ["bad"],
                "no_ticks": [
                    {"Seq": 1, "Left": {"LFP": 120.0, "mA": 1.0}},
                    {"Seq": 2, "Left": {"LFP": 130.0, "mA": 1.2}},
                ],
            },
            reset_time=False,
        )
        self.assertEqual(len(raw_lfp_plot), 1)

        # 2. _parse_csv_ints, find_paired_brainsense_lfp_record (+/-2s offset), & resolve_recording_hpf_hz
        self.assertEqual(DataProcessor._parse_csv_ints([1, "2", "bad"]), [1, 2])
        self.assertEqual(DataProcessor._parse_csv_ints("[]"), [])
        self.assertEqual(
            DataProcessor.find_paired_brainsense_lfp_record(None, []), {}
        )
        self.assertEqual(
            DataProcessor.find_paired_brainsense_lfp_record({}, lfp_records), {}
        )
        self.assertEqual(
            DataProcessor.find_paired_brainsense_lfp_record(
                {"FirstPacketDateTime": "bad_iso"},
                [{"FirstPacketDateTime": "other"}],
            ),
            {},
        )
        td_offset_rec = {
            "FirstPacketDateTime": "2025-05-01T09:59:58Z",
            "Channel": "ZERO_TWO_LEFT",
            "SampleRateInHz": 250.0,
            "TicksInMses": "3276600,3277100",
            "GlobalPacketSizes": "125,125",
            "TimeDomainData": np.zeros(250),
        }
        paired_hit = DataProcessor.find_paired_brainsense_lfp_record(
            td_offset_rec,
            ["bad_item", {"FirstPacketDateTime": ""}, lfp_records[0]],
        )
        self.assertEqual(paired_hit.get("SampleRateInHz"), 2.0)

        self.assertEqual(
            DataProcessor.resolve_recording_hpf_hz(
                td_offset_rec, lfp_records=lfp_records
            ),
            "1.5 Hz",
        )
        self.assertEqual(
            DataProcessor.resolve_recording_hpf_hz(
                {"TherapySnapshot": {"HighPassFilterInHertz": "CustomBand"}}
            ),
            "CustomBand Hz",
        )
        gh_json = {
            "GroupHistory": [
                "bad",
                {
                    "SessionDate": "2025-05-01T10:05:00Z",
                    "Groups": [
                        {
                            "ActiveGroup": True,
                            "GroupSettings": {"HighPassFilterInHertz": 1.0},
                        }
                    ],
                },
            ]
        }
        self.assertEqual(
            DataProcessor.resolve_recording_hpf_hz(
                {"FirstPacketDateTime": "2025-05-01T10:00:00Z"},
                raw_json=gh_json,
            ),
            "1 Hz",
        )
        gf_json = {
            "Groups": {
                "Final": [
                    {
                        "ActiveGroup": True,
                        "GroupSettings": {"HighPassFilterInHertz": 10.0},
                    }
                ]
            }
        }
        self.assertEqual(
            DataProcessor.resolve_recording_hpf_hz({}, raw_json=gf_json),
            "10 Hz",
        )
        self.assertEqual(
            DataProcessor.resolve_recording_hpf_hz({}, raw_json={}), "N/A"
        )

        # 3. extract_paired_brainsense_lfp_for_channel (64-pt Single Threshold, Inverse, Dual, rollover)
        p_left = DataProcessor.extract_paired_brainsense_lfp_for_channel(
            td_offset_rec, lfp_records=lfp_records, ch_key="0-2-Left"
        )
        self.assertEqual(p_left["fft_size"], 64)
        p_right = DataProcessor.extract_paired_brainsense_lfp_for_channel(
            {
                "FirstPacketDateTime": "2025-05-01T10:00:00Z",
                "Channel": "EIGHT_TEN_RIGHT",
                "SampleRateInHz": 250.0,
                "TimeDomainData": np.zeros(250),
            },
            lfp_records=lfp_records,
            ch_key="0-2-Right",
        )
        self.assertEqual(p_right["fft_size"], 256)
        self.assertEqual(p_right["overrange_count"], 2)

        # 4. sample_idx_to_plot_time, _wall_time_to_sample_idx, rec label helpers, td plot prep
        self.assertEqual(
            DataProcessor._wall_time_to_sample_idx(1.0, {"n_total": 0}), 0
        )
        g_ch = {
            "TimeDomainData": np.zeros(200),
            "SampleRateInHz": 250.0,
            "Integrity": {
                "packet_drop_gaps": [{"sample_idx": 100, "missing_ms": 1000.0}]
            },
        }
        seg_g = DataProcessor.compute_timedomain_segments_and_gaps(g_ch)
        self.assertEqual(
            DataProcessor._wall_time_to_sample_idx(0.6, seg_g), 100
        )
        self.assertGreater(
            DataProcessor.sample_idx_to_plot_time(250.0, g_ch), 1.0
        )
        self.assertEqual(
            DataProcessor.sample_idx_to_plot_time(
                125.0, g_ch, use_reconstructed_axis=False
            ),
            0.5,
        )
        self.assertEqual(DataProcessor._normalize_rec_label(2), "Rec 2")
        self.assertEqual(DataProcessor._normalize_rec_label(3.0), "Rec 3")
        self.assertEqual(DataProcessor._normalize_rec_label("3"), "Rec 3")
        self.assertEqual(
            DataProcessor._normalize_rec_label("Recording #4 (a)"), "Rec 4 (a)"
        )
        self.assertEqual(
            DataProcessor._extract_base_channel_and_rec_label(
                "Recording 2 - 0-2-Left", {}
            ),
            ("0-2-Left", "Rec 2"),
        )
        self.assertEqual(
            DataProcessor._short_utc_time("2025-06-02T09:09:36.000Z"),
            "09:09:36Z",
        )
        td_prep = DataProcessor.prepare_brainsense_timedomain_plot_data(
            {
                "2025-05-01T10:00:00Z": {
                    "Left": {
                        "TimeDomainData": np.sin(np.linspace(0, 10, 250)),
                        "SampleRateInHz": 250.0,
                        "BaseChannel": "0-2-Left",
                    }
                }
            },
            outlier_threshold=1.5,
            bandpass_filter={
                "low_freq": 5.0,
                "high_freq": 30.0,
                "filter_order": 3,
            },
        )
        self.assertEqual(len(td_prep), 1)

        # 5. apply_pats_ecg_removal (contaminated cache hit, channel_decisions, clean <3 peaks, "data" key)
        sig_ecg, _ = _make_synthetic_ecg_lfp(n_samp=1500, fs=250.0)
        pats_in = [
            {
                "key": "ecg_rec",
                "0-2-Left": {
                    "TimeDomainData": sig_ecg,
                    "data": sig_ecg,
                    "SampleRateInHz": 250.0,
                },
                "1-3-Right": {
                    "TimeDomainData": np.zeros(800),
                    "SampleRateInHz": 250.0,
                },
            },
            {"key": "flat_rec", "data": sig_ecg, "SampleRateInHz": 250.0},
        ]
        p_out1 = DataProcessor.apply_pats_ecg_removal(pats_in, params=None)
        p_out2 = DataProcessor.apply_pats_ecg_removal(
            pats_in,
            params={
                "channel_decisions": {"ecg_rec|0-2-Left": False},
                "apply_subtraction": True,
            },
        )
        self.assertEqual(len(p_out1["timedomain_data"]), 2)
        self.assertFalse(p_out2["diagnostics"]["ecg_rec|0-2-Left"]["applied"])

        # 6. apply_stim_artifact_removal (selected_peaks_by_channel harmonic dedup, channel_decisions, short seg)
        t_st = np.arange(1000, dtype=float) / 250.0
        sig_st = 20.0 * np.sin(2.0 * np.pi * 60.0 * t_st) + 15.0 * np.sin(
            2.0 * np.pi * 85.0 * t_st
        )
        stim_in = [
            "non_dict_rec",
            {
                "key": "st_rec",
                "0-2-Left": {
                    "TimeDomainData": sig_st,
                    "SampleRateInHz": 250.0,
                    "PairedLfp": {"rate_hz": 145.0},
                    "Integrity": {
                        "packet_drop_gaps": [
                            {"sample_idx": 10, "missing_ms": 200.0}
                        ]
                    },
                },
            },
        ]
        st_out = DataProcessor.apply_stim_artifact_removal(
            stim_in,
            params={
                "stim_freq_mode": "auto",
                "selected_peaks_by_channel": {
                    "st_rec|0-2-Left": [60.0, 120.0, 85.0]
                },
                "channel_decisions": {"st_rec|0-2-Left": False},
                "win_time_sec": 1.0,
            },
        )
        self.assertIn("st_rec|0-2-Left", st_out["diagnostics"])
        self.assertFalse(st_out["diagnostics"]["st_rec|0-2-Left"]["applied"])

    def test_timeline_epochs_resolvers_and_snapshots_branches(self) -> None:
        """Cover sensing epochs, group/AdbsEnable resolvers, and snapshot helpers."""
        # 1. _format_monitor_band_label & summarize_sensing_epochs
        self.assertIn(
            "±2.5 Hz",
            DataProcessor._format_monitor_band_label("0-and-2-Left", None),
        )
        self.assertEqual(DataProcessor._format_monitor_band_label("", None), "")
        self.assertIn(
            "Low-Beta",
            DataProcessor._format_monitor_band_label("0-2-Left", 16.0),
        )
        self.assertIn(
            "High-Beta",
            DataProcessor._format_monitor_band_label("0-2-Left", 25.0),
        )
        self.assertIn(
            "Configured Band",
            DataProcessor._format_monitor_band_label("", 8.0),
        )

        self.assertEqual(DataProcessor.summarize_sensing_epochs(None), [])
        self.assertEqual(
            DataProcessor.summarize_sensing_epochs({"DateTime": [], "LFP": []}),
            [],
        )
        hemi_ep = {
            "Channel": "",
            "MonitorFrequencyHz": None,
            "DateTime": [
                None,
                "not-a-timestamp",
                "2025-05-01T08:00:00Z",
                "2025-05-01T09:10:00Z",
                "2025-05-01T09:20:00Z",
                "2025-05-01T09:30:00Z",
                "2025-05-01T09:40:00Z",
                "2025-05-01T09:50:00Z",
                "2025-05-01T10:00:00Z",
                "2025-05-01T10:10:00Z",
            ],
            "LFP": [
                10.0,
                12.0,
                14.0,
                "bad-float",
                float("nan"),
                15.0,
                18.0,
                19.0,
                21.0,
                22.0,
            ],
            "SensingChannelSequence": [
                None,
                None,
                "0-2-Left",
                "0-2-Left",
                "0-2-Left",
                "",
                "0-and-2-Left",
                "0_AND_2-Left",
                "",
                "1_AND_3_Left",
            ],
            "MonitorFrequencySequence": [
                None,
                None,
                18.0,
                18.0,
                18.0,
                None,
                18.5,
                18.5,
                22.0,
                "bad-hz",
            ],
        }
        epochs = DataProcessor.summarize_sensing_epochs(
            hemi_ep,
            x_range=("2025-05-01T09:00:00Z", "2025-05-01T10:30:00Z"),
        )
        self.assertEqual(len(epochs), 3)
        self.assertEqual(epochs[0]["n_samples"], 2)
        self.assertEqual(epochs[1]["label"], "22.00 Hz")
        self.assertEqual(epochs[2]["label"], "Contacts 1–3_Left")

        # 2. _has_valid_adaptive_thresholds & get_adaptive_mode_for_hemi
        self.assertFalse(
            DataProcessor._has_valid_adaptive_thresholds(None, "Left")
        )
        self.assertEqual(
            DataProcessor.get_adaptive_mode_for_hemi(None, "Left"),
            "nonadaptive",
        )
        g_disabled = {
            "ProgramSettings": {
                "SensingChannel": {
                    "HemisphereLocation": "HemisphereLocationDef.Left",
                    "AdaptiveTherapyStatus": "AdaptiveTherapyStatusDef.DISABLED",
                }
            }
        }
        self.assertFalse(
            DataProcessor._has_valid_adaptive_thresholds(g_disabled, "Left")
        )
        g_enabled = {
            "ProgramSettings": {
                "SensingChannel": [
                    "not-a-dict",
                    {"HemisphereLocation": "Right"},
                    {
                        "HemisphereLocation": "Left",
                        "AdaptiveTherapyStatus": "AdaptiveTherapyStatusDef.ENABLED",
                        "UpperLfpThreshold": "bad",
                        "LowerLfpThreshold": 100,
                    },
                ]
            }
        }
        self.assertFalse(
            DataProcessor._has_valid_adaptive_thresholds(g_enabled, "Left")
        )
        self.assertEqual(
            DataProcessor.get_adaptive_mode_for_hemi(g_enabled, "Left"),
            "adaptive",
        )
        g_blanking_valid = {
            "ProgramSettings": {
                "SensingBlanking": {"AdaptiveStartupDelayInMs": 1000},
                "SensingChannel": {
                    "HemisphereLocation": "Left",
                    "AdaptiveTherapyStatus": "",
                    "UpperLfpThreshold": 500,
                    "LowerLfpThreshold": 200,
                },
            }
        }
        self.assertEqual(
            DataProcessor.get_adaptive_mode_for_hemi(g_blanking_valid, "Left"),
            "adaptive",
        )
        g_blanking_bad = {
            "ProgramSettings": {
                "SensingBlanking": {"AdaptiveStartupDelayInMs": 1000},
                "SensingChannel": {
                    "HemisphereLocation": "Left",
                    "AdaptiveTherapyStatus": "",
                    "UpperLfpThreshold": 210,
                    "LowerLfpThreshold": 209,
                },
            }
        }
        self.assertEqual(
            DataProcessor.get_adaptive_mode_for_hemi(g_blanking_bad, "Left"),
            "nonadaptive",
        )

        # 3. build_adbs_enable_resolver
        self.assertIsNone(
            DataProcessor.build_adbs_enable_resolver(None)(
                "2025-05-01T10:00:00Z"
            )
        )
        self.assertIsNone(
            DataProcessor.build_adbs_enable_resolver({"DiagnosticData": {}})(
                "2025-05-01T10:00:00Z"
            )
        )
        adbs_json = {
            "DiagnosticData": {
                "EventLogs": [
                    None,
                    {"ParameterTrendId": "ParameterTrendIdDef.AdbsEnable"},
                    {
                        "ParameterTrendId": "ParameterTrendIdDef.AdbsEnable",
                        "DateTime": "2025-05-01T10:00:00Z",
                        "AdbsStatus": "AdbsStatusDef.OFF",
                    },
                    {
                        "ParameterTrendId": "ParameterTrendIdDef.AdbsEnable",
                        "DateTime": "2025-05-01T11:00:00Z",
                        "AdbsStatus": "AdbsStatusDef.ON",
                    },
                    {
                        "ParameterTrendId": "ParameterTrendIdDef.AdbsEnable",
                        "DateTime": "2025-05-01T12:00:00Z",
                        "AdbsStatus": "ON",
                    },
                    {
                        "ParameterTrendId": "ParameterTrendIdDef.AdbsEnable",
                        "DateTime": "2025-05-01T12:00:00Z",
                        "AdbsStatus": "OFF",
                    },
                    {
                        "ParameterTrendId": "ParameterTrendIdDef.ActiveGroup",
                        "DateTime": "2025-05-01T13:00:00Z",
                        "NewGroupId": "GroupDef.GROUP_B",
                    },
                ]
            },
            "GroupHistory": {"SessionDate": "2025-05-01T14:00:00Z"},
        }
        res_en = DataProcessor.build_adbs_enable_resolver(adbs_json)
        self.assertIsNone(res_en(None))
        self.assertIsNone(res_en("2025-05-01T09:00:00Z"))
        self.assertFalse(res_en("2025-05-01T10:30:00Z"))
        self.assertTrue(res_en("2025-05-01T11:30:00Z"))
        self.assertIsNone(res_en("2025-05-01T12:30:00Z"))
        self.assertIsNone(res_en("2025-05-01T13:30:00Z"))

        # 4. build_active_group_resolver (session dict, EventLog OldGroupId, Groups.Final)
        ag_sess_only = DataProcessor.build_active_group_resolver(
            {
                "GroupHistory": {
                    "SessionDate": "2025-05-01T10:00:00Z",
                    "Groups": {"ActiveGroup": True, "GroupID": "G_A"},
                }
            }
        )
        self.assertEqual(ag_sess_only(None), "G_A")
        self.assertEqual(ag_sess_only("2025-05-01T09:00:00Z"), "G_A")
        self.assertEqual(ag_sess_only("2025-05-01T11:00:00Z"), "G_A")

        ag_elog_only = DataProcessor.build_active_group_resolver(
            {
                "GroupHistory": [None, {"SessionDate": ""}],
                "DiagnosticData": {
                    "EventLogs": [
                        None,
                        {
                            "ParameterTrendId": "ParameterTrendIdDef.ActiveGroup",
                            "DateTime": "2025-05-01T10:00:00Z",
                            "OldGroupId": "G_OLD",
                            "NewGroupId": "G_NEW",
                        },
                    ]
                },
            }
        )
        self.assertEqual(ag_elog_only("2025-05-01T09:00:00Z"), "G_OLD")
        self.assertEqual(ag_elog_only("2025-05-01T10:30:00Z"), "G_NEW")

        ag_final_only = DataProcessor.build_active_group_resolver(
            {"Groups": {"Final": {"ActiveGroup": True, "GroupID": "G_FIN"}}}
        )
        self.assertEqual(ag_final_only("2025-05-01T10:00:00Z"), "G_FIN")

        # 5. build_group_node_resolver (SUSPENDED promotion, non-promotion, Groups.Final fallback)
        gn_hist = {
            "GroupHistory": [
                None,
                {"SessionDate": None},
                {
                    "SessionDate": "2025-05-01T08:00:00Z",
                    "Groups": {
                        "GroupId": "G1",
                        "ProgramSettings": {
                            "SensingChannel": {
                                "HemisphereLocation": "Left",
                                "AdaptiveTherapyStatus": "RUNNING",
                            }
                        },
                    },
                },
                {
                    "SessionDate": "2025-05-01T09:00:00Z",
                    "Groups": [
                        None,
                        {
                            "GroupId": "G1",
                            "ProgramSettings": {
                                "SensingChannel": [
                                    {
                                        "HemisphereLocation": "Left",
                                        "AdaptiveTherapyStatus": "SUSPENDED",
                                    },
                                    {
                                        "HemisphereLocation": "Right",
                                        "AdaptiveTherapyStatus": "SUSPENDED",
                                    },
                                ]
                            },
                        },
                    ],
                },
                {
                    "SessionDate": "2025-05-01T10:00:00Z",
                    "Groups": {
                        "GroupId": "G1",
                        "ProgramSettings": {
                            "SensingChannel": {
                                "HemisphereLocation": "Left",
                                "AdaptiveTherapyStatus": "OFF",
                            }
                        },
                    },
                },
                {
                    "SessionDate": "2025-05-01T11:00:00Z",
                    "Groups": {
                        "GroupId": "G1",
                        "ProgramSettings": {
                            "SensingChannel": {
                                "HemisphereLocation": "Left",
                                "AdaptiveTherapyStatus": "SUSPENDED",
                            }
                        },
                    },
                },
                {
                    "SessionDate": "2025-05-01T12:00:00Z",
                    "Groups": {
                        "GroupId": "G1",
                        "ProgramSettings": {
                            "SensingChannel": {
                                "HemisphereLocation": "Left",
                                "AdaptiveTherapyStatus": "CUSTOM",
                                "UpperLfpThreshold": 600,
                                "LowerLfpThreshold": 200,
                            }
                        },
                    },
                },
            ]
        }
        gn_res = DataProcessor.build_group_node_resolver(gn_hist, "G1", "Left")
        self.assertIsNotNone(gn_res(None))
        self.assertIsNotNone(gn_res("2025-05-01T07:00:00Z"))
        promoted = gn_res("2025-05-01T09:30:00Z")
        self.assertIn(
            "RUNNING",
            promoted["ProgramSettings"]["SensingChannel"][0][
                "AdaptiveTherapyStatus"
            ],
        )
        not_promoted = gn_res("2025-05-01T11:30:00Z")
        self.assertIn(
            "SUSPENDED",
            not_promoted["ProgramSettings"]["SensingChannel"][
                "AdaptiveTherapyStatus"
            ],
        )
        gn_no_hemi = DataProcessor.build_group_node_resolver(gn_hist, "G1", "")
        self.assertIsNotNone(gn_no_hemi("2025-05-01T09:00:00Z"))

        gn_fb = DataProcessor.build_group_node_resolver(
            {"Groups": {"Final": {"GroupID": "G_FB"}}}, "G_FB", "Left"
        )
        self.assertEqual(gn_fb("2025-05-01T10:00:00Z")["GroupID"], "G_FB")
        gn_miss = DataProcessor.build_group_node_resolver(
            {"Groups": {"Final": [None]}}, "G_NONE", "Left"
        )
        self.assertIsNone(gn_miss("2025-05-01T10:00:00Z"))

        # 6. filter_frequency_snapshot & prepare_frequency_snapshot_plot_data
        self.assertEqual(
            DataProcessor.filter_frequency_snapshot([], pd.DataFrame()), []
        )
        ev_logs = [
            {
                "DateTime": "2025-05-01T10:00:00Z",
                "EventID": 7,
                "EventName": "Medication",
                "LfpFrequencySnapshotEvents": {
                    "HemisphereLocationDef.Left": {
                        "Frequency": [10.0, 20.0],
                        "FFTBinData": [-1.0, 42.5],
                    },
                    "HemisphereLocationDef.Right": {
                        "Frequency": [10.0, 20.0],
                        "FFTBinData": [15.0, 30.0],
                    },
                },
            }
        ]
        sel_df = pd.DataFrame(
            [{"Date Time": "2025-05-01T10:00:00Z", "Event ID": 7}]
        )
        snap_plots = DataProcessor.filter_frequency_snapshot(ev_logs, sel_df)
        self.assertEqual(len(snap_plots), 2)
        left_snap = [s for s in snap_plots if s["Hemisphere"] == "Left"][0]
        self.assertEqual(left_snap["FFTBinData"], [None, 42.5])

        # 7. prepare_lfp_plot_data dated_recs fallback & GroupHistory monitor lookup
        tl_logs = {
            "HemisphereLocationDef.Left": {
                "2025-05-01": [
                    {
                        "DateTime": "2025-05-01T01:00:00Z",
                        "LFP": 120.0,
                        "AmplitudeInMilliAmps": 1.2,
                    },
                    {
                        "DateTime": "2025-05-01T10:00:00Z",
                        "LFP": 140.0,
                        "AmplitudeInMilliAmps": 1.5,
                    },
                ]
            }
        }
        snap_recs = [
            {
                "HemisphereLocation": "Left",
                "SessionDate": "2025-05-01T00:00:00Z",
                "UpperLfpThreshold": 200.0,
                "LowerLfpThreshold": 100.0,
                "Channel": "0-and-2-Left",
                "FrequencyInHertz": 19.53,
                "Mode": "DUAL_THRESHOLD",
            }
        ]
        pd_recs_only = DataProcessor.prepare_lfp_plot_data(
            tl_logs,
            active_threshold=snap_recs,
            outlier_threshold=500.0,
            raw_json=None,
        )
        self.assertEqual(len(pd_recs_only), 1)
        gh_only_json = {
            "GroupHistory": [
                {
                    "SessionDate": "2025-05-01T00:00:00Z",
                    "Groups": [
                        {
                            "ActiveGroup": True,
                            "GroupId": "G1",
                            "ProgramSettings": {
                                "SensingChannel": [
                                    {
                                        "HemisphereLocation": "HemisphereLocationDef.Left",
                                        "Channel": "SensingElectrodeConfigDef.ZERO_TWO_LEFT",
                                        "SensingSetup": {
                                            "FrequencyInHertz": "bad"
                                        },
                                    },
                                    {
                                        "HemisphereLocation": "HemisphereLocationDef.Left",
                                        "Channel": "SensingElectrodeConfigDef.ZERO_TWO_LEFT",
                                        "SensingSetup": {
                                            "FrequencyInHertz": 19.53
                                        },
                                    },
                                ]
                            },
                        }
                    ],
                }
            ]
        }
        pd_out = DataProcessor.prepare_lfp_plot_data(
            tl_logs, active_threshold=snap_recs, raw_json=gh_only_json
        )
        self.assertEqual(len(pd_out), 1)
        self.assertAlmostEqual(pd_out[0]["MonitorFrequencyHz"], 19.53, places=2)

    def test_streaming_integrity_virtual_inspector_and_td_titration_branches(
        self,
    ) -> None:
        """Cover remaining streaming integrity, virtual ring, inspector, and 250Hz titration branches."""
        # 1. resolve_recording_hpf_hz GroupHistory & Groups.Final fallbacks
        hpf_gh_nodt = DataProcessor.resolve_recording_hpf_hz(
            {"FirstPacketDateTime": "not-an-iso"},
            raw_json={
                "GroupHistory": [
                    "bad-entry",
                    {
                        "Groups": [
                            {
                                "ActiveGroup": True,
                                "GroupSettings": {"HighPassFilterInHertz": 1.0},
                            }
                        ]
                    },
                ]
            },
        )
        self.assertIn("1", hpf_gh_nodt)

        hpf_final = DataProcessor.resolve_recording_hpf_hz(
            {"FirstPacketDateTime": "2025-05-01T10:00:00Z"},
            raw_json={
                "GroupHistory": [
                    {"SessionDate": "bad-iso"},
                    {"SessionDate": "2025-05-01T09:55:00Z", "Groups": []},
                ],
                "Groups": {
                    "Final": [
                        {
                            "ActiveGroup": True,
                            "GroupSettings": {"HighPassFilterInHertz": 0.5},
                        }
                    ]
                },
            },
        )
        self.assertIn("0.5", hpf_final)

        # 2. extract_paired_brainsense_lfp_for_channel edge branches
        self.assertEqual(
            DataProcessor.extract_paired_brainsense_lfp_for_channel("bad"), {}
        )
        td_rec = {
            "FirstPacketDateTime": "2025-05-01T10:00:00.000Z",
            "Channel": "UNKNOWN_CH",
            "SampleRateInHz": 0,
            "TicksInMses": "60000,60100",
            "GlobalPacketSizes": "25,25",
            "TimeDomainData": [0.1] * 50,
        }
        raw_j_lfp = {
            "BrainSenseLfp": [
                {
                    "FirstPacketDateTime": "2025-05-01T10:00:00.000Z",
                    "SampleRateInHz": 0,
                    "TherapySnapshot": {
                        "Right": {
                            "StreamingAdaptiveMode": "SINGLE_THRESHOLD_INVERSE",
                            "FrequencyInHertz": 20.0,
                            "AveragingDurationInMilliSeconds": 1500,
                        }
                    },
                    "LfpData": [
                        {"TicksInMs": 1000, "Right": {"LFP": -1, "mA": 1.2}},
                        {"TicksInMs": 1500, "Right": {"LFP": None, "mA": None}},
                        {"TicksInMs": 4500, "Right": {"LFP": 250.0, "mA": 1.5}},
                        "bad_pt",
                    ],
                }
            ]
        }
        pl_right = DataProcessor.extract_paired_brainsense_lfp_for_channel(
            td_rec, raw_json=raw_j_lfp, lfp_records=None, ch_key=""
        )
        self.assertEqual(pl_right["fft_size"], 256)
        self.assertEqual(pl_right["overrange_count"], 1)

        # Single-threshold 64-pt FFT & non-monotonic TicksInMses fallback
        td_rec_single = dict(
            td_rec, TicksInMses="500,100", Channel="ZERO_TWO_LEFT"
        )
        lfp_single = [
            {
                "FirstPacketDateTime": "2025-05-01T10:00:00.000Z",
                "SampleRateInHz": 2.0,
                "TherapySnapshot": {
                    "Left": {"StreamingAdaptiveMode": "SINGLE_THRESHOLD"}
                },
                "LfpData": [
                    {"TicksInMs": 500, "Left": {"LFP": 120.0, "mA": 1.0}}
                ],
            }
        ]
        pl_single = DataProcessor.extract_paired_brainsense_lfp_for_channel(
            td_rec_single, lfp_records=lfp_single, ch_key="0-2-Left"
        )
        self.assertEqual(pl_single["fft_size"], 64)

        # 3. audit_brainsense_lfp_record_integrity & audit_json_session_integrity
        self.assertTrue(
            DataProcessor.audit_brainsense_lfp_record_integrity("bad")[
                "is_complete"
            ]
        )
        lfp_int = DataProcessor.audit_brainsense_lfp_record_integrity(
            {
                "SampleRateInHz": 2.0,
                "LfpData": [
                    "bad",
                    {"TicksInMs": 0, "Left": {"LFP": -5}},
                    {"TicksInMs": 6500, "Left": {"LFP": 4294967295}},
                    {"TicksInMs": 10500, "Right": {"LFP": 100}},
                ],
            }
        )
        self.assertFalse(lfp_int["is_complete"])
        self.assertEqual(lfp_int["stim_switch_gaps"], 1)
        self.assertGreater(lfp_int["missing_packets"], 0)
        self.assertEqual(lfp_int["overrange_count"], 2)

        self.assertTrue(
            DataProcessor.audit_json_session_integrity({})["is_all_clean"]
        )
        aud = DataProcessor.audit_json_session_integrity(
            {
                "AbnormalEnd": True,
                "FullyReadForSession": False,
                "ReadAllStatus": "ReadAllStatusDef.PARTIAL",
                "DiagnosticData": {
                    "LFPTrendLogs": {
                        "Left": {"2025-05-01": [{"LFP": -1}, {"LFP": 50}]}
                    },
                    "LfpFrequencySnapshotEvents": [
                        {
                            "LfpFrequencySnapshotEvents": {
                                "Left": {"FFTBinData": [-2.0, 12.0]}
                            }
                        }
                    ],
                },
            }
        )
        self.assertTrue(aud["read_all_incomplete"])
        self.assertEqual(aud["censored_trend_logs_count"], 1)
        self.assertEqual(aud["censored_snapshot_events_count"], 1)

        # 4. stitch_brainsense_recordings_by_channel without ticks + intra-section gaps & PairedLfp
        st_recs = [
            {
                "key": "2025-05-01T10:00:00.000Z",
                "Rec 1 - 0-3-Left": {
                    "SampleRateInHz": 250.0,
                    "TicksInMses": "",
                    "GlobalPacketSizes": "",
                    "GlobalSequences": "",
                    "TimeDomainData": [1.0] * 100,
                    "Integrity": {
                        "stim_switch_gaps": [
                            {"sample_idx": 50, "missing_ms": 6000.0}
                        ],
                        "packet_drop_gaps": [
                            {
                                "sample_idx": 25,
                                "missing_ms": 400.0,
                                "missing_packets": 4,
                            }
                        ],
                        "sqc_artifact": True,
                        "sqc_channels": ["0-3-Left"],
                    },
                    "PairedLfp": {
                        "has_data": True,
                        "overrange_count": 1,
                        "points": [
                            "bad_pt",
                            {
                                "sample_idx": 10.0,
                                "t_sec": 0.04,
                                "lfp": 110.0,
                                "ma": 1.0,
                            },
                        ],
                    },
                },
            },
            {
                "key": "2025-05-01T10:00:00.100Z",
                "Rec 2 - 0-3-Left": {
                    "SampleRateInHz": 250.0,
                    "TicksInMses": "",
                    "GlobalPacketSizes": "",
                    "GlobalSequences": "",
                    "TimeDomainData": [2.0] * 100,
                    "Integrity": {},
                    "PairedLfp": {
                        "has_data": True,
                        "overrange_count": 0,
                        "points": [
                            {
                                "sample_idx": 5.0,
                                "t_sec": 0.02,
                                "lfp": 90.0,
                                "ma": 1.5,
                            }
                        ],
                    },
                },
            },
        ]
        stitched = DataProcessor.stitch_timedomain_recordings(st_recs)
        st_ch = stitched[0]["0-3-Left"]
        self.assertTrue(st_ch["Integrity"]["sqc_artifact"])
        self.assertEqual(len(st_ch["Integrity"]["stim_switch_gaps"]), 1)
        self.assertEqual(len(st_ch["Integrity"]["packet_drop_gaps"]), 1)
        self.assertTrue(st_ch["PairedLfp"]["points"][1]["gap_before"])

        # 5. Virtual rings & bandpass edge cases
        self.assertEqual(
            DataProcessor.reconstruct_indefinite_streaming_virtual_rings([]), []
        )
        virt_edge = (
            DataProcessor.reconstruct_indefinite_streaming_virtual_rings(
                [
                    "non_dict",
                    {
                        "key": "empty_virt",
                        "0-3-Left": {"TimeDomainData": []},
                        "1-3-Left": {"TimeDomainData": []},
                    },
                    {
                        "key": "partial_virt",
                        "0-3-Left [R1]": {"TimeDomainData": [5.0, 6.0, 7.0]},
                        "1-3-Left [R1]": {"TimeDomainData": [2.0, 2.0, 2.0]},
                    },
                ]
            )
        )
        self.assertIn("0-1-Left (Virtual) [R1]", virt_edge[2])

        self.assertEqual(
            DataProcessor.apply_bandpass_filter([], {"low_freq": 13.0}), []
        )
        bp_edge_in = [
            {
                "key": "bp_edge",
                "bad_ch": "not_a_dict",
                "nan_ch": {
                    "TimeDomainData": np.array(
                        [np.nan] + [float(np.sin(i * 0.2)) for i in range(99)]
                    ),
                    "SampleRateInHz": 250.0,
                },
                "gap_tiny": {
                    "TimeDomainData": np.ones(100),
                    "SampleRateInHz": 250.0,
                    "Integrity": {
                        "packet_drop_gaps": [
                            {"sample_idx": 2, "missing_ms": 200.0}
                        ]
                    },
                },
            }
        ]
        DataProcessor.apply_bandpass_filter(
            bp_edge_in, {"low_freq": 13.0, "high_freq": 30.0, "filter_order": 2}
        )
        # Invalid high_freq > Nyquist triggers graceful except fallback
        DataProcessor.apply_bandpass_filter(
            [
                {
                    "key": "bp_nyq",
                    "ch1": {
                        "TimeDomainData": np.ones(60),
                        "SampleRateInHz": 250.0,
                    },
                    "ch2": {
                        "TimeDomainData": np.ones(60),
                        "SampleRateInHz": 250.0,
                    },
                }
            ],
            {"low_freq": 13.0, "high_freq": 500.0, "filter_order": 2},
        )

        # 6. Inspector Welch PSD & ECG STFT pair (short, constant, decimated, warm cache)
        self.assertIsNone(
            DataProcessor.compute_inspector_welch_psd(np.ones(100), 250.0)
        )
        psd_20s = DataProcessor.compute_inspector_welch_psd(
            np.sin(np.arange(5000) * 0.1), 250.0
        )
        psd_20s_warm = DataProcessor.compute_inspector_welch_psd(
            np.sin(np.arange(5000) * 0.1), 250.0
        )
        self.assertEqual(psd_20s["win_sec"], 8.0)
        self.assertIs(psd_20s, psd_20s_warm)
        self.assertEqual(
            DataProcessor.compute_inspector_welch_psd(
                np.sin(np.arange(2500) * 0.1), 250.0
            )["win_sec"],
            4.0,
        )
        self.assertEqual(
            DataProcessor.compute_inspector_welch_psd(
                np.sin(np.arange(750) * 0.1), 250.0
            )["win_sec"],
            2.0,
        )

        self.assertIsNone(
            DataProcessor.compute_inspector_ecg_stft_pair(
                np.zeros(50), np.zeros(50), 250.0
            )
        )
        stft_flat = DataProcessor.compute_inspector_ecg_stft_pair(
            np.zeros(300), np.zeros(300), 250.0
        )
        stft_flat_warm = DataProcessor.compute_inspector_ecg_stft_pair(
            np.zeros(300), np.zeros(300), 250.0
        )
        self.assertGreater(stft_flat["vmax"], stft_flat["vmin"])
        self.assertIs(stft_flat, stft_flat_warm)
        long_sig = np.sin(np.arange(180000, dtype=np.float32) * 0.08)
        stft_decim = DataProcessor.compute_inspector_ecg_stft_pair(
            long_sig, long_sig * 0.5, 250.0
        )
        self.assertLessEqual(len(stft_decim["t_stft"]), 1000)

        # 7. compute_streaming_dose_response with 250 Hz td_signal (FOI & target_band) + slow-ramp binning
        fs_td = 250.0
        t_td = np.arange(9000, dtype=float) / fs_td  # 36 seconds
        # 3 plateaus (0..12s: 1.0 mA high beta, 12..24s: 2.0 mA slightly higher for PAVA pool, 24..36s: 3.0 mA suppressed)
        env_td = np.concatenate(
            [np.full(3000, 25.0), np.full(3000, 28.0), np.full(3000, 6.0)]
        )
        td_wave = env_td * np.sin(2.0 * np.pi * 20.0 * t_td)
        td_wave[100] = np.nan
        td_wave[3005] = 800.0  # brief step-switching capacitive spike > 5 * MAD

        n_2hz = 72
        t_2hz = np.arange(n_2hz, dtype=float) * 0.5
        sidx_2hz = np.arange(n_2hz, dtype=float) * 125.0
        ma_2hz = np.concatenate(
            [np.full(24, 1.0), np.full(24, 2.0), np.full(24, 3.0)]
        )
        lfp_2hz = np.concatenate(
            [np.full(24, 500.0), np.full(24, 380.0), np.full(24, 150.0)]
        )
        lfp_2hz[12] = 9000.0  # > 8 * median hardware switch-blanking spike
        pts_2hz = [
            {
                "sample_idx": float(sidx_2hz[i]),
                "t_sec": float(t_2hz[i]),
                "lfp": float(lfp_2hz[i]),
                "ma": float(ma_2hz[i]),
            }
            for i in range(n_2hz)
        ]
        dr_foi = DataProcessor.compute_streaming_dose_response(
            paired_lfp={
                "freq_hz": 20.0,
                "sample_rate_hz": 2.0,
                "points": pts_2hz,
            },
            td_signal=td_wave,
            fs_td=fs_td,
        )
        self.assertTrue(dr_foi["has_titration"])
        self.assertIsNotNone(dr_foi.get("td_250hz"))
        self.assertEqual(len(dr_foi["td_250hz"]["steps"]), 3)

        dr_band = DataProcessor.compute_streaming_dose_response(
            paired_lfp=None,
            lfp_vec=lfp_2hz,
            ma_vec=ma_2hz,
            t_sec=t_2hz,
            sidx_vec=sidx_2hz,
            td_signal=td_wave,
            fs_td=fs_td,
            target_band=(13.0, 30.0),
        )
        self.assertIsNotNone(dr_band.get("td_250hz"))
        self.assertIn("Beta Band", dr_band["td_250hz"]["band_label"])

        # Continuous slow-ramp fallback (mA changes every single sample)
        ma_slow = np.linspace(0.5, 2.0, 45)
        lfp_slow = np.linspace(600.0, 200.0, 45)
        dr_slow = DataProcessor.compute_streaming_dose_response(
            paired_lfp=None,
            lfp_vec=lfp_slow,
            ma_vec=ma_slow,
            t_sec=np.arange(45, dtype=float) * 0.5,
        )
        self.assertTrue(dr_slow["has_titration"])

        # Non-monotonic sub-threshold enhancement (< 0%) + supra-peak rebound
        t_nm_td = np.arange(12000, dtype=float) / fs_td  # 48 s (4 x 12 s)
        env_nm = np.concatenate(
            [
                np.full(3000, 20.0),  # 0 mA baseline
                np.full(3000, 26.0),  # 1 mA enhancement (< 0% suppression)
                np.full(3000, 12.0),  # 3 mA peak suppression (~40%)
                np.full(3000, 18.0),  # 5 mA supra-peak rebound (~10%)
            ]
        )
        td_nm = env_nm * np.sin(2.0 * np.pi * 20.0 * t_nm_td)
        ma_nm = np.repeat([0.0, 1.0, 3.0, 5.0], 24)
        lfp_nm = np.repeat([1000.0, 1320.0, 600.0, 880.0], 24)
        dr_nm = DataProcessor.compute_streaming_dose_response(
            lfp_vec=lfp_nm,
            ma_vec=ma_nm,
            t_sec=np.arange(96, dtype=float) * 0.5,
            sidx_vec=np.arange(96, dtype=float) * 125.0,
            td_signal=td_nm,
            fs_td=fs_td,
            target_band=(13.0, 30.0),
        )
        self.assertTrue(dr_nm["has_titration"])
        self.assertLess(dr_nm["steps"][1]["suppression_pct"], 0.0)
        self.assertTrue(dr_nm["has_rebound"])
        self.assertAlmostEqual(dr_nm["rebound_from_ma"], 5.0)
        self.assertAlmostEqual(dr_nm["i_max_ma"], 3.0)
        self.assertTrue(dr_nm["td_250hz"]["has_rebound"])
        self.assertLess(dr_nm["td_250hz"]["steps"][1]["suppression_pct"], 0.0)

        # Moderate peak suppression (10% < max_supp < 25%) -> i_max = peak_step
        dr_mod = DataProcessor.compute_streaming_dose_response(
            lfp_vec=np.repeat([1000.0, 820.0, 950.0], 16),
            ma_vec=np.repeat([0.0, 2.0, 4.0], 16),
            td_signal=np.concatenate(
                [
                    20.0 * np.sin(2.0 * np.pi * 20.0 * np.arange(2000) / fs_td),
                    16.4 * np.sin(2.0 * np.pi * 20.0 * np.arange(2000) / fs_td),
                    19.0 * np.sin(2.0 * np.pi * 20.0 * np.arange(2000) / fs_td),
                ]
            ),
            fs_td=fs_td,
            t_sec=np.arange(48, dtype=float) * 0.5,
            sidx_vec=np.arange(48, dtype=float) * 125.0,
        )
        self.assertAlmostEqual(dr_mod["i_max_ma"], 2.0)
        self.assertAlmostEqual(dr_mod["td_250hz"]["i_max_ma"], 2.0)


if __name__ == "__main__":
    unittest.main()
