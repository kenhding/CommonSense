"""Tests for: A. Target Beta Peak selection propagating to EVERY downstream
consumer (real DataController + Streamlit AppTest widget interaction), for both
the modular app and the standalone deployment bundle. B. Sliding-window CF(t)
staying inside the selected peak's own frequency territory. C. R-peak detection
accuracy (synthetic ground truth), exact QRS-extremum marker placement, polarity
handling, and no Quality-Gate bias from the refinement stage.
"""

import json
import os
import subprocess
import sys
import unittest

import numpy as np

CUR_DIR = os.path.dirname(os.path.abspath(__file__))
APP_DIR = os.path.dirname(CUR_DIR)
DEPLOY_DIR = os.path.join(APP_DIR, "deployment", "dbs-json")
RUNNER = os.path.join(CUR_DIR, "_apptest_target_peak_runner.py")
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from dsp import fooof_analyzer as fa
from dsp import pats

FS = 250.0


def _run_controller_apptest(app_dir, kind):
    proc = subprocess.run(
        [sys.executable, RUNNER, app_dir, kind],
        cwd=app_dir,
        capture_output=True,
        text=True,
        timeout=600,
    )
    line = [
        ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT_JSON=")
    ]
    if not line:
        raise AssertionError(
            f"runner produced no result.\nstdout:\n{proc.stdout[-3000:]}\nstderr:\n{proc.stderr[-5000:]}"
        )
    return json.loads(line[0][len("RESULT_JSON=") :])


def _synth_ecg(
    seed, polarity=-1, hr=72, qrs_amp=4.0, n_spikes=12, weak_frac=0.15, dur=60
):
    rng = np.random.default_rng(seed)
    N = int(dur * FS)
    t = np.arange(N) / FS
    w = np.cumsum(rng.normal(0, 1, N))
    w -= np.convolve(w, np.ones(250) / 250, "same")
    env = (
        np.convolve(rng.random(N) < 0.004, np.ones(int(0.35 * FS)), "same") > 0
    ).astype(float)
    neural = (
        w / np.std(w)
        + 1.5 * env * np.sin(2 * np.pi * 21 * t)
        + 0.4 * rng.normal(0, 1, N)
    )
    for s in rng.integers(0, N - 20, n_spikes):
        neural[s : s + 6] += rng.choice([-1, 1]) * qrs_amp * 0.9 * np.hanning(6)
    tau = (np.arange(int(0.6 * FS)) - int(0.25 * FS)) / FS
    beat = (
        -0.15 * np.exp(-(((tau + 0.16) / 0.03) ** 2))
        + np.exp(-((tau / 0.012) ** 2))
        - 0.35 * np.exp(-(((tau - 0.03) / 0.015) ** 2))
        + 0.25 * np.exp(-(((tau - 0.30) / 0.06) ** 2))
    )
    true, ecg, tt = [], np.zeros(N), 0.6
    while tt < dur - 0.6:
        ri = int(tt * FS)
        true.append(ri)
        a = (
            qrs_amp
            * (0.45 if rng.random() < weak_frac else 1.0)
            * (1 + 0.15 * np.sin(2 * np.pi * 0.25 * tt))
        )
        s = ri - int(0.25 * FS)
        ecg[s : s + beat.size] += polarity * a * beat
        tt += 60 / hr * (1 + 0.04 * rng.normal())
    return neural + ecg, np.array(true), neural


def _se_ppv(det, true, tol=int(0.05 * FS)):
    det = np.asarray(det)
    used, tp = set(), 0
    for r in true:
        if det.size == 0:
            break
        d = np.abs(det - r)
        j = int(np.argmin(d))
        if d[j] <= tol and j not in used:
            tp += 1
            used.add(j)
    return tp / max(1, len(true)), tp / max(1, det.size)


class TestTargetPeakPropagation(unittest.TestCase):
    """A. Real controller + real widget interaction (AppTest), modular and
    deployment bundles.
    """

    def _check(self, res, label):
        self.assertEqual(
            res["errors"], [], f"{label}: app raised: {res['errors']}"
        )
        self.assertGreaterEqual(
            res["api"], 3, f"{label}: stale fooof_analyzer API"
        )
        self.assertTrue(
            res["switch_options"],
            f"{label}: Target Beta Peak switch not rendered for channel 1",
        )
        before, after = res["before"], res["after"]
        # Before: both channels on the dominant 16 Hz peak, nothing selected
        for ch in before:
            self.assertAlmostEqual(
                ch["cf"],
                16.0,
                delta=1.5,
                msg=f"{label}: auto peak should be 16 Hz",
            )
        # After selecting the non-dominant 25 Hz peak on channel 1 ...
        ch0, ch1 = after[0], after[1]
        self.assertAlmostEqual(
            ch1["cf"], 25.0, delta=1.5, msg=f"{label}: selected CF not applied"
        )
        self.assertEqual(
            ch1["sel"], 1, f"{label}: selected index not propagated"
        )
        # ... the Percept corridor (Stage 2 burst band) is re-centred on the
        # selected peak
        self.assertAlmostEqual(sum(ch1["band"]) / 2.0, ch1["cf"], delta=0.05)
        self.assertGreater(
            ch1["band"][0],
            20.0,
            f"{label}: burst corridor still on the old peak: {ch1['band']}",
        )
        # ... CF(t) stays inside the selected peak's own territory (not the 16
        # Hz peak)
        lo, hi = ch1["target_band"]
        self.assertGreater(
            lo, 19.0, f"{label}: target band {ch1['target_band']}"
        )
        tr = np.asarray(ch1["trend_cf"])
        self.assertGreaterEqual(
            np.mean((tr >= lo) & (tr <= hi)),
            0.95,
            f"{label}: CF(t) left the target band: {tr}",
        )
        # ... the spectrogram overlay receives the selected peak
        self.assertAlmostEqual(
            res["after_tf"][1],
            ch1["cf"],
            delta=0.01,
            msg=f"{label}: spectrogram not updated",
        )
        # ... the displayed metric and corridor reflect the selection
        labels = dict(res["after_metrics"])
        self.assertIn(
            "Target Beta Peak (Selected)",
            labels,
            f"{label}: metric label not updated",
        )
        self.assertTrue(
            any(
                v.startswith(f"{ch1['band'][0]:.1f}")
                for k, v in res["after_metrics"]
                if k == "Percept Sensing Corridor"
            ),
            f"{label}: corridor metric not updated",
        )
        # Channel 0 must be untouched (per-channel independence)
        self.assertAlmostEqual(
            ch0["cf"],
            16.0,
            delta=1.5,
            msg=f"{label}: channel 0 changed unexpectedly",
        )
        # The selection survives further reruns
        self.assertAlmostEqual(
            res["after_rerun"][1]["cf"],
            ch1["cf"],
            delta=0.01,
            msg=f"{label}: selection lost on rerun",
        )
        self.assertTrue(res["after_switch_value"].startswith("Peak "))

    def test_modular_controller_target_peak_end_to_end(self):
        self._check(_run_controller_apptest(APP_DIR, "modular"), "modular")

    def test_deployment_controller_target_peak_end_to_end(self):
        res = _run_controller_apptest(DEPLOY_DIR, "deployment")
        self.assertEqual(
            os.path.dirname(res.get("fa_file", "")),
            os.path.join(DEPLOY_DIR, "dsp"),
            "deployment must use its own dsp/fooof_analyzer.py",
        )
        self._check(res, "deployment")


class TestCfTrendTargetLock(unittest.TestCase):
    """B. CF(t) must follow the selected peak even when the other peak dominates
    individual windows.
    """

    def _two_peak_signal(self, seed=3, dur=40.0):
        rng = np.random.default_rng(seed)
        t = np.arange(int(FS * dur)) / FS
        a15 = np.where(
            t < dur / 2, 3.0, 1.6
        )  # 15 Hz dominant in the first half
        a19 = np.where(
            t < dur / 2, 1.6, 3.0
        )  # 19 Hz dominant in the second half
        return (
            a15 * np.sin(2 * np.pi * 15 * t)
            + a19 * np.sin(2 * np.pi * 19 * t)
            + rng.normal(0, 0.8, t.size)
        )

    def test_trend_stays_in_selected_peak_territory(self):
        x = self._two_peak_signal()
        auto = fa.quantify_beta_bursts_and_trends(x, fs=FS, max_n_peaks=4)
        pks = auto["beta_peak"]["all_beta_peaks"]
        cfs = [p["cf"] for p in pks]
        self.assertTrue(
            any(abs(c - 15) < 1.0 for c in cfs)
            and any(abs(c - 19) < 1.0 for c in cfs),
            cfs,
        )
        for target in (15.0, 19.0):
            idx = int(np.argmin([abs(c - target) for c in cfs]))
            res = fa.quantify_beta_bursts_and_trends(
                x, fs=FS, max_n_peaks=4, selected_peak_idx=idx
            )
            lo, hi = res["target_band"]
            self.assertLess(lo, target)
            self.assertGreater(hi, target)
            self.assertLess(hi - lo, 7.01)
            tr = np.asarray(res["trend_cf"])
            frac = float(np.mean((tr >= lo) & (tr <= hi)))
            self.assertEqual(
                frac,
                1.0,
                f"target {target}: CF(t) left territory {res['target_band']}: {tr}",
            )
            self.assertLess(abs(np.median(tr) - target), 1.0)
            self.assertTrue(res["trend_locked_to_target"])
        # The two selections must give genuinely different downstream results
        r15 = fa.quantify_beta_bursts_and_trends(
            x,
            fs=FS,
            max_n_peaks=4,
            selected_peak_idx=int(np.argmin([abs(c - 15) for c in cfs])),
        )
        r19 = fa.quantify_beta_bursts_and_trends(
            x,
            fs=FS,
            max_n_peaks=4,
            selected_peak_idx=int(np.argmin([abs(c - 19) for c in cfs])),
        )
        self.assertGreater(
            abs(np.median(r19["trend_cf"]) - np.median(r15["trend_cf"])), 3.0
        )
        self.assertFalse(np.allclose(r15["envelope"], r19["envelope"]))


class TestRPeakDetection(unittest.TestCase):
    """C. Detection accuracy, marker placement, polarity, and gate neutrality."""

    def test_refined_detection_beats_stage1_on_ground_truth(self):
        se_o, ppv_o, se_n, ppv_n = [], [], [], []
        for seed in range(8):
            x, true, _ = _synth_ecg(seed, polarity=-1 if seed % 2 == 0 else 1)
            so = _se_ppv(
                pats.detect_r_peaks_pan_tompkins(x, FS, refine=False), true
            )
            sn = _se_ppv(
                pats.detect_r_peaks_pan_tompkins(x, FS, refine=True), true
            )
            se_o.append(so[0])
            ppv_o.append(so[1])
            se_n.append(sn[0])
            ppv_n.append(sn[1])
        self.assertGreaterEqual(
            np.mean(se_n), 0.92, f"sensitivity {np.mean(se_n):.3f}"
        )
        self.assertGreaterEqual(
            np.mean(ppv_n), 0.92, f"PPV {np.mean(ppv_n):.3f}"
        )
        self.assertGreater(np.mean(se_n), np.mean(se_o))
        self.assertGreaterEqual(np.mean(ppv_n), np.mean(ppv_o))

    def test_markers_sit_on_qrs_extremum_for_both_polarities(self):
        for pol in (-1, 1):
            # QRS amplitude 6 vs unit-variance background + beta bursts
            x, true, _ = _synth_ecg(
                21, polarity=pol, qrs_amp=6.0, n_spikes=0, weak_frac=0.0
            )
            pk = pats.detect_r_peaks_pan_tompkins(x, FS)
            se, ppv = _se_ppv(pk, true, tol=int(0.04 * FS))
            self.assertGreaterEqual(se, 0.95, f"polarity {pol}: Se {se:.3f}")
            self.assertGreaterEqual(ppv, 0.95, f"polarity {pol}: PPV {ppv:.3f}")
            r = int(round(0.025 * FS))
            for p in pk[(pk > r) & (pk < len(x) - r)]:
                self.assertEqual(
                    p,
                    p - r + int(np.argmax(pol * x[p - r : p + r + 1])),
                    f"polarity {pol}: marker at {p} is not the local QRS extremum",
                )

    def test_no_spurious_or_missed_beats_in_rr_series(self):
        x, true, _ = _synth_ecg(4)
        pk = pats.detect_r_peaks_pan_tompkins(x, FS)
        se, ppv = _se_ppv(pk, true, tol=int(0.06 * FS))
        self.assertGreaterEqual(se, 0.95, f"R-peak recall {se:.3f} < 0.95")
        self.assertGreaterEqual(ppv, 0.95, f"R-peak PPV {ppv:.3f} < 0.95")
        rr = np.diff(pk)
        med = np.median(rr)
        outliers = int(np.sum((rr < 0.65 * med) | (rr > 1.5 * med)))
        self.assertLessEqual(outliers, 2, f"{outliers} RR outliers")

    def test_gate_is_not_biased_by_refinement(self):
        """Regularity tier uses unrefined beats: refinement must not turn ECG-free LFP into 'ECG detected'."""
        for seed in range(10):
            _, _, neural = _synth_ecg(200 + seed, n_spikes=4)
            g = pats.preflight_ecg_gate(neural, fs=FS)
            stage1 = pats.detect_r_peaks_pan_tompkins(neural, FS, refine=False)
            self.assertTrue(
                np.array_equal(np.asarray(g["r_peaks_stage1"]), stage1)
            )

    def test_right_channel_ectopic_rr_outliers_removed(self):
        """Right-channel cardiac-contaminated recordings with sharp transients have 0 RR outliers."""
        records = [
            {
                "Channel": "ZERO_TWO_LEFT",
                "TimeDomainData": _synth_ecg(
                    87, polarity=1, qrs_amp=12.5, n_spikes=4, weak_frac=0.15
                )[0].tolist(),
            },
            {
                "Channel": "ZERO_TWO_RIGHT",
                "TimeDomainData": _synth_ecg(
                    88, polarity=-1, qrs_amp=14.0, n_spikes=6, weak_frac=0.20
                )[0].tolist(),
            },
        ]
        for rec in records:
            x = np.asarray(rec["TimeDomainData"], float)
            pk = pats.detect_r_peaks_pan_tompkins(x, FS)
            self.assertGreater(len(pk), 15, rec["Channel"])
            rr = np.diff(pk)
            med = np.median(rr)
            self.assertEqual(
                int(np.sum((rr < 0.65 * med) | (rr > 1.5 * med))),
                0,
                rec["Channel"],
            )

    def test_user_inputs_thr_refractory_and_bandpass_control_detection(self):
        """User inputs (thr, refractory_sec, fp1, fp2) must directly govern Stage 1-3 detection."""
        x, true, _ = _synth_ecg(
            11, polarity=-1, qrs_amp=4.5, n_spikes=8, weak_frac=0.35, dur=40
        )
        # 1. Threshold sensitivity: lower thr detects >= peaks than higher thr
        pk_low = pats.detect_r_peaks_pan_tompkins(
            x, FS, thr=0.10, refractory_sec=0.40, refine=True
        )
        pk_mid = pats.detect_r_peaks_pan_tompkins(
            x, FS, thr=0.22, refractory_sec=0.40, refine=True
        )
        pk_high = pats.detect_r_peaks_pan_tompkins(
            x, FS, thr=0.48, refractory_sec=0.40, refine=True
        )
        self.assertGreaterEqual(len(pk_low), len(pk_mid))
        self.assertGreaterEqual(len(pk_mid), len(pk_high))

        # 2. Refractory interval: strictly enforced across all stages
        for ref_sec in (0.30, 0.50, 0.70):
            pk_ref = pats.detect_r_peaks_pan_tompkins(
                x, FS, thr=0.15, refractory_sec=ref_sec, refine=True
            )
            if len(pk_ref) > 1:
                min_observed_sec = float(np.min(np.diff(pk_ref))) / FS
                self.assertGreaterEqual(
                    min_observed_sec,
                    ref_sec - (1.0 / FS) - 1e-6,
                    f"refractory_sec={ref_sec} violated: min RR = {min_observed_sec:.3f}s",
                )

        # 3. Bandpass cutoffs (fp1, fp2) directly affect detection passband
        pk_subbeta = pats.detect_r_peaks_pan_tompkins(
            x, FS, fp1=5.0, fp2=12.0, thr=0.20, refine=True
        )
        se_sub, ppv_sub = _se_ppv(pk_subbeta, true)
        self.assertGreaterEqual(se_sub, 0.90)
        self.assertGreaterEqual(ppv_sub, 0.90)

    def test_precursor_dip_and_diastolic_bump_do_not_misalign_peaks(self):
        """Regression test for screenshot scenario (t ~ 11.65s -> 11.87s and t ~
        12.82s -> 13.25s -> 13.95s): When sinus arrhythmia lengthens an RR
        interval (~1.08s vs 0.85s median) and a small precursor dip occurs at
        the nominal median RR (~220ms before the deep QRS trough) or a small
        bump occurs in diastole (~0.43s after a real QRS), the detector must
        lock onto the deep QRS troughs and reject the small dips.
        """
        rng = np.random.default_rng(42)
        dur = 25.0
        N = int(dur * FS)
        t = np.arange(N) / FS
        # Slow 1.2 Hz LFP baseline wave + low-amplitude background
        sig = 8.0 * np.sin(2 * np.pi * 1.2 * t) + 1.2 * rng.normal(0, 1, N)

        # Construct realistic beat train with sinus arrhythmia around t = 11.87s
        # and 13.95s
        beat_times = [
            0.85,
            1.70,
            2.55,
            3.40,
            4.25,
            5.10,
            5.95,
            6.80,
            7.65,
            8.50,
            9.35,
            10.20,
            10.80,
            11.87,  # Longer RR (1.07s); we will place a small precursor dip at 11.65s!
            12.82,  # Next beat (+0.95s); we will place a small diastolic bump at 13.25s!
            13.95,  # Longer RR (+1.13s)
            14.80,
            15.65,
            16.50,
            17.35,
            18.20,
            19.05,
            19.90,
            20.75,
            21.60,
            22.45,
            23.30,
        ]
        tau = (np.arange(int(0.5 * FS)) - int(0.20 * FS)) / FS
        qrs_shape = (
            -0.12 * np.exp(-(((tau + 0.14) / 0.025) ** 2))
            + 1.00 * np.exp(-((tau / 0.012) ** 2))
            - 0.30 * np.exp(-(((tau - 0.028) / 0.015) ** 2))
            + 0.22 * np.exp(-(((tau - 0.22) / 0.055) ** 2))
        )
        true_idx = []
        for bt in beat_times:
            ri = int(round(bt * FS))
            true_idx.append(ri)
            s = ri - int(0.20 * FS)
            sig[s : s + qrs_shape.size] -= 42.0 * qrs_shape

        # Add small precursor dip at 11.65s (amplitude ~18% of real QRS) and
        # diastolic bump at 13.25s (~20%)
        for fake_t, fake_amp in [(11.65, 7.5), (13.25, 8.0)]:
            fi = int(round(fake_t * FS))
            s = fi - int(0.20 * FS)
            sig[s : s + qrs_shape.size] -= fake_amp * qrs_shape

        det = pats.detect_r_peaks_pan_tompkins(
            sig,
            FS,
            fp1=5.0,
            fp2=12.0,
            thr=0.20,
            refractory_sec=0.40,
            refine=True,
        )
        se, ppv = _se_ppv(det, np.array(true_idx), tol=int(0.03 * FS))
        self.assertEqual(
            se, 1.0, f"Missed true QRS beats: Se={se:.3f}, det={det / FS}"
        )
        self.assertEqual(
            ppv,
            1.0,
            f"Accepted false precursor/diastolic dips: PPV={ppv:.3f}, det={det / FS}",
        )


if __name__ == "__main__":
    unittest.main()
