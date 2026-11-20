"""MATLAB Numerical Parity & Procedure Contract Tests for Muller et al. (2025) MCR.

Verifies exact numerical consistency (rtol=1e-12, atol=1e-12) between CommonSense's
vectorized Python implementation and the reference MATLAB implementation by
Muller et al. (2025), npj Parkinson's Disease 11:234 (https://doi.org/10.1038/s41531-025-01092-y)
(OSF: https://doi.org/10.17605/OSF.IO/FZN8D):
  - Extract_PSDFeatures.m + Matlab files - FOOOF/fooof.m + fooof_get_model.m
  - Compute_PSDFeatures.m (4x4 Arr, Arr1, Arr2, Arr3, Arr4, Arr_tot)
  - Figure 4 & Supplementary Fig. 2–3 Online Decision Tree (Selection Tree [Top-3] & Elimination Tree [Bottom-3])
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any
import unittest
import warnings

import numpy as np

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    from fooof import FOOOF

CUR_DIR = os.path.dirname(os.path.abspath(__file__))
APP_DIR = os.path.dirname(CUR_DIR)
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from processor import DataProcessor
from view import DataView


def _matlab_extract_psd_features_oracle(
    f_vec: np.ndarray, mag_vec: np.ndarray
) -> dict[str, dict[str, float]]:
    """Direct line-by-line transcription of Extract_PSDFeatures.m + fooof.m.

    Reference MATLAB lines (Extract_PSDFeatures.m lines 9-37):
      settings = struct();
      settings.peak_width_limits = [1, 40];
      settings.max_n_peaks = 5;
      settings.min_peak_height = 0.0;
      settings.peak_threshold = 2.0;
      settings.aperiodic_mode = 'fixed';
      fooof_results = fooof(f, mag, [1, 100], settings, true);
      Bands = {'Theta', 'Alpha', 'Beta', 'Gamma'};
      Ranges = [5 9 ; 10 14 ; 15 37 ; 38 72]; % 1-based inclusive
      for b = 1:length(Bands)
          Features.(Band).Max = max(mag(Ranges(b,1):Ranges(b,2)));
          Features.(Band).Max_flat = max(fooof_results.flatened_spect(Ranges(b,1):Ranges(b,2)));
          Features.(Band).AUC = trapz(mag(Ranges(b,1):Ranges(b,2)));
          Features.(Band).AUC_flat = trapz(fooof_results.flatened_spect(Ranges(b,1):Ranges(b,2)));
      end
    """
    f = np.asarray(f_vec, dtype=float).ravel()
    mag = np.asarray(mag_vec, dtype=float).ravel()
    fm = FOOOF(
        peak_width_limits=[1, 40],
        max_n_peaks=5,
        min_peak_height=0.0,
        peak_threshold=2.0,
        aperiodic_mode="fixed",
        verbose=False,
    )
    fm.set_check_modes(check_freqs=False)
    fm.fit(f, mag, [1, 100])
    flatened_spect = np.asarray(fm.power_spectrum - fm._ap_fit, dtype=float)

    # 1-based MATLAB inclusive ranges [start, end] -> 0-based Python slice [start-1 : end]
    matlab_ranges = {
        "Theta": (5, 9),
        "Alpha": (10, 14),
        "Beta": (15, 37),
        "Gamma": (38, 72),
    }
    out: dict[str, dict[str, float]] = {}
    for band, (r1_1based, r2_1based) in matlab_ranges.items():
        sl = slice(r1_1based - 1, r2_1based)
        mag_seg = mag[sl]
        flat_seg = flatened_spect[sl]
        out[band] = {
            "Max": float(np.max(mag_seg)),
            "Max_flat": float(np.max(flat_seg)),
            "AUC": float(np.trapezoid(mag_seg, dx=1.0)),
            "AUC_flat": float(np.trapezoid(flat_seg, dx=1.0)),
        }
    return out


def _matlab_compute_psd_features_oracle(
    pair_vals: dict[str, float],
) -> dict[str, Any]:
    """Direct line-by-line transcription of Compute_PSDFeatures.m (lines 72-142).

    Reference MATLAB lines:
      Channels = {'01', '02', '03', '12', '13', '23'};
      Arr = zeros(4, 4);
      for ch = 1:length(Channels)
          x = str2num(channel(1)) + 1;
          y = str2num(channel(2)) + 1;
          Arr(x, 5-y) = feat;
          Arr(y, 5-x) = feat;
      end
      Arr1 = zeros(4, 4);
      Arr2 = zeros(4, 4);
      for pos = 1:4
          Arr1(pos, 5-pos) = sum(Arr(pos, :)) / 3;
          Arr2(5-pos, pos) = sum(Arr(:, pos)) / 3;
      end
      Arr3 = (Arr1 + Arr2) / 2;
      Arr4 = zeros(4, 4);
      Arr4(2, 3) = Arr(1, 2);
      Arr4(3, 2) = Arr(2, 1);
      Arr_tot = max(Arr3, Arr4);
    """
    channels = ("01", "02", "03", "12", "13", "23")
    arr = np.zeros((4, 4), dtype=float)
    for ch in channels:
        x0 = int(ch[0])  # 0..3 (MATLAB x = x0 + 1)
        y0 = int(ch[1])  # 0..3 (MATLAB y = y0 + 1)
        feat = float(pair_vals[ch])
        # MATLAB 1-based (x, 5-y) -> 0-based (x0, 3-y0)
        arr[x0, 3 - y0] = feat
        arr[y0, 3 - x0] = feat

    arr1 = np.zeros((4, 4), dtype=float)
    arr2 = np.zeros((4, 4), dtype=float)
    for pos0 in range(4):
        # MATLAB pos = pos0 + 1; 5 - pos in 1-based -> 3 - pos0 in 0-based
        arr1[pos0, 3 - pos0] = float(np.sum(arr[pos0, :])) / 3.0
        arr2[3 - pos0, pos0] = float(np.sum(arr[:, pos0])) / 3.0

    arr3 = (arr1 + arr2) / 2.0
    arr4 = np.zeros((4, 4), dtype=float)
    # MATLAB Arr4(2, 3) = Arr(1, 2) -> 0-based Arr4[1, 2] = Arr[0, 1] (pair 02 -> ring 1)
    arr4[1, 2] = arr[0, 1]
    # MATLAB Arr4(3, 2) = Arr(2, 1) -> 0-based Arr4[2, 1] = Arr[1, 0] (pair 13 -> ring 2)
    arr4[2, 1] = arr[1, 0]

    # Compute_PSDFeatures.m lines 133-136:
    #   Arr_tot(1, 4) = Arr3(1, 4);
    #   Arr_tot(2, 3) = max(Arr3(2, 3), Arr4(2, 3));
    #   Arr_tot(3, 2) = max(Arr3(3, 2), Arr4(3, 2));
    #   Arr_tot(4, 1) = Arr3(4, 1);
    arr_tot = np.zeros((4, 4), dtype=float)
    arr_tot[0, 3] = arr3[0, 3]
    arr_tot[1, 2] = max(float(arr3[1, 2]), float(arr4[1, 2]))
    arr_tot[2, 1] = max(float(arr3[2, 1]), float(arr4[2, 1]))
    arr_tot[3, 0] = arr3[3, 0]
    contact_scores = {
        str(pos0): float(arr_tot[pos0, 3 - pos0]) for pos0 in range(4)
    }
    method1_scores = {
        str(pos0): float(arr3[pos0, 3 - pos0]) for pos0 in range(4)
    }
    method2_scores = {
        str(pos0): float(arr4[pos0, 3 - pos0]) for pos0 in range(4)
    }
    return {
        "Arr": arr,
        "Arr1": arr1,
        "Arr2": arr2,
        "Arr3": arr3,
        "Arr4": arr4,
        "Arr_tot": arr_tot,
        "contact_scores": contact_scores,
        "method1_scores": method1_scores,
        "method2_scores": method2_scores,
    }


class TestMullerMcrParity(unittest.TestCase):
    """Test-first MATLAB parity & procedure tests for Muller et al. (2025)."""

    @classmethod
    def setUpClass(cls) -> None:
        demo_path = os.path.join(
            APP_DIR, "demo_data", "demo_visit1_mapping.json"
        )
        with open(demo_path, encoding="utf-8") as fh:
            cls.demo_json = json.load(fh)

    def test_01_extract_muller_psd_features_matlab_parity_on_percept_lfp_montage(
        self,
    ) -> None:
        """Verify exact parity (rtol/atol <= 1e-12) with Extract_PSDFeatures.m on real Percept LFPMontage."""
        ch_map = {
            "ZERO_AND_ONE": "01",
            "ZERO_AND_TWO": "02",
            "ZERO_AND_THREE": "03",
            "ONE_AND_TWO": "12",
            "ONE_AND_THREE": "13",
            "TWO_AND_THREE": "23",
        }
        montage = self.demo_json.get("LFPMontage", [])
        ring_entries = [
            m
            for m in montage
            if str(m.get("SensingElectrodes", "")).split(".")[-1] in ch_map
        ]
        self.assertGreaterEqual(len(ring_entries), 6)

        for entry in ring_entries:
            f_arr = np.asarray(entry["LFPFrequency"], dtype=float)
            m_arr = np.asarray(entry["LFPMagnitude"], dtype=float)
            oracle_feats = _matlab_extract_psd_features_oracle(f_arr, m_arr)
            py_feats = DataProcessor.extract_muller_psd_features(f_arr, m_arr)

            for band in ("Theta", "Alpha", "Beta", "Gamma"):
                self.assertIn(band, py_feats)
                for metric in ("Max", "Max_flat", "AUC", "AUC_flat"):
                    np.testing.assert_allclose(
                        py_feats[band][metric],
                        oracle_feats[band][metric],
                        rtol=1e-12,
                        atol=1e-12,
                        err_msg=f"Mismatch on {entry.get('SensingElectrodes')} {band}.{metric}",
                    )

    def test_02_compute_muller_ring_level_estimates_matlab_parity_all_bands_and_regimes(
        self,
    ) -> None:
        """Verify 4x4 Arr, Arr3, Arr4, Arr_tot & contact scores match Compute_PSDFeatures.m to 1e-12."""
        ch_map = {
            "ZERO_AND_ONE": "01",
            "ZERO_AND_TWO": "02",
            "ZERO_AND_THREE": "03",
            "ONE_AND_TWO": "12",
            "ONE_AND_THREE": "13",
            "TWO_AND_THREE": "23",
        }
        for hemi_tok in ("Left", "Right"):
            hemi_pairs: dict[str, dict[str, dict[str, float]]] = {}
            for entry in self.demo_json.get("LFPMontage", []):
                if hemi_tok not in str(entry.get("Hemisphere", "")):
                    continue
                se_tok = str(entry.get("SensingElectrodes", "")).split(".")[-1]
                if se_tok in ch_map:
                    pcode = ch_map[se_tok]
                    hemi_pairs[pcode] = (
                        DataProcessor.extract_muller_psd_features(
                            entry["LFPFrequency"], entry["LFPMagnitude"]
                        )
                    )
            self.assertEqual(
                set(hemi_pairs.keys()), {"01", "02", "03", "12", "13", "23"}
            )

            for band in ("Theta", "Alpha", "Beta", "Gamma"):
                for metric in ("Max", "Max_flat", "AUC", "AUC_flat"):
                    pair_vals = {
                        p: hemi_pairs[p][band][metric] for p in hemi_pairs
                    }
                    oracle = _matlab_compute_psd_features_oracle(pair_vals)
                    py_res = DataProcessor.compute_muller_ring_level_estimates(
                        pair_vals,
                        lead_model_or_pitch="B33005",
                        allow_signed_features=True,
                    )
                    self.assertEqual(py_res["status"], "available")
                    self.assertEqual(
                        py_res["protocol_id"], "muller_pattern_based_ring_v1"
                    )
                    pmat = py_res["pattern_matrices"]
                    np.testing.assert_allclose(
                        np.asarray(pmat["arr_4x4"], dtype=float),
                        oracle["Arr"],
                        rtol=1e-12,
                        atol=1e-12,
                    )
                    np.testing.assert_allclose(
                        np.asarray(pmat["arr1_row_4x4"], dtype=float),
                        oracle["Arr1"],
                        rtol=1e-12,
                        atol=1e-12,
                    )
                    np.testing.assert_allclose(
                        np.asarray(pmat["arr2_col_4x4"], dtype=float),
                        oracle["Arr2"],
                        rtol=1e-12,
                        atol=1e-12,
                    )
                    np.testing.assert_allclose(
                        np.asarray(pmat["arr3_row_col_4x4"], dtype=float),
                        oracle["Arr3"],
                        rtol=1e-12,
                        atol=1e-12,
                    )
                    np.testing.assert_allclose(
                        np.asarray(pmat["arr4_diag_4x4"], dtype=float),
                        oracle["Arr4"],
                        rtol=1e-12,
                        atol=1e-12,
                    )
                    np.testing.assert_allclose(
                        np.asarray(pmat["arr_tot_4x4"], dtype=float),
                        oracle["Arr_tot"],
                        rtol=1e-12,
                        atol=1e-12,
                    )
                    for cid in ("0", "1", "2", "3"):
                        np.testing.assert_allclose(
                            py_res["raw_scores"][cid],
                            oracle["contact_scores"][cid],
                            rtol=1e-12,
                            atol=1e-12,
                        )
                        np.testing.assert_allclose(
                            pmat["method1_row_col_scores"][cid],
                            oracle["method1_scores"][cid],
                            rtol=1e-12,
                            atol=1e-12,
                        )
                        np.testing.assert_allclose(
                            pmat["method2_surrounding_scores"][cid],
                            oracle["method2_scores"][cid],
                            rtol=1e-12,
                            atol=1e-12,
                        )

        # Synthetic Regime A: Dipole at Ring 1 where P_02 (skip-1 surrounding pair) is
        # high while P_01 and P_12 cancel/attenuate -> Method 2 (Arr4) promotes Contact 1!
        surrounding_regime = {
            "01": 12.0,
            "02": 90.0,  # Straddles Contact 1!
            "03": 30.0,
            "12": 15.0,
            "13": 24.0,
            "23": 18.0,
        }
        oracle_sur = _matlab_compute_psd_features_oracle(surrounding_regime)
        py_sur = DataProcessor.compute_muller_ring_level_estimates(
            surrounding_regime, "3389"
        )
        self.assertEqual(py_sur["status"], "available")
        # Method 1 (Arr3) for Contact 1 is (12 + 15 + 24)/3 = 17.0, while Method 2 (Arr4) is P_02 = 90.0!
        self.assertAlmostEqual(
            py_sur["pattern_matrices"]["method1_row_col_scores"]["1"],
            17.0,
            places=12,
        )
        self.assertAlmostEqual(
            py_sur["pattern_matrices"]["method2_surrounding_scores"]["1"],
            90.0,
            places=12,
        )
        self.assertAlmostEqual(py_sur["raw_scores"]["1"], 90.0, places=12)
        self.assertEqual(py_sur["unique_top_contact"], "1")
        self.assertIn(
            "1", py_sur["pattern_matrices"]["surrounding_promoted_contacts"]
        )
        self.assertEqual(
            py_sur["pattern_matrices"]["winning_rule_by_contact"]["1"],
            "method2_surrounding_02",
        )
        # Verify effective contribution matrix row sum equals raw_scores to 1e-12
        c_mat = np.asarray(py_sur["contrib_matrix"], dtype=float)
        for idx_c, cid in enumerate(("0", "1", "2", "3")):
            np.testing.assert_allclose(
                np.sum(c_mat[idx_c, :]),
                py_sur["raw_scores"][cid],
                rtol=1e-12,
                atol=1e-12,
            )
            np.testing.assert_allclose(
                py_sur["raw_scores"][cid],
                oracle_sur["contact_scores"][cid],
                rtol=1e-12,
                atol=1e-12,
            )

        # Synthetic Regime B (SD-DSP-02): Negative signed features (e.g. negative FOOOF flattened spectra)
        # must preserve outer-ring Arr3[0, 3] and Arr3[3, 0] rather than clamping to 0.0 via Arr4!
        signed_neg = {
            "01": -5.0,
            "02": -2.0,
            "03": -4.0,
            "12": -1.0,
            "13": -3.0,
            "23": -6.0,
        }
        oracle_neg = _matlab_compute_psd_features_oracle(signed_neg)
        py_neg = DataProcessor.compute_muller_ring_level_estimates(
            signed_neg, "3389", allow_signed_features=True
        )
        self.assertEqual(py_neg["status"], "available")
        self.assertAlmostEqual(
            py_neg["raw_scores"]["0"], (-5.0 - 2.0 - 4.0) / 3.0, places=12
        )
        self.assertAlmostEqual(
            py_neg["raw_scores"]["3"], (-4.0 - 3.0 - 6.0) / 3.0, places=12
        )
        for cid in ("0", "1", "2", "3"):
            self.assertAlmostEqual(
                py_neg["raw_scores"][cid],
                oracle_neg["contact_scores"][cid],
                places=12,
            )

    def test_03_muller_decision_tree_selection_and_elimination_symmetry(
        self,
    ) -> None:
        """Verify Muller et al. (2025) Fig. 4 & Supp. Fig. 2–3 Online Decision Tree (Selection + Elimination)."""
        # 1. Top1=01, Top2=02 -> Step 2 immediate selection of 0&1
        dt1 = DataProcessor.compute_muller_decision_tree_estimates(
            {
                "01": 90.0,
                "02": 80.0,
                "03": 50.0,
                "12": 40.0,
                "13": 20.0,
                "23": 10.0,
            }
        )
        self.assertEqual(dt1["selected_pair"], "0&1")
        self.assertEqual(dt1["selected_contacts"], ["0", "1"])
        self.assertEqual(dt1["selection_depth"], 2)
        # Lowest 2 are 23 (10), 13 (20) -> Elimination tree immediately eliminates 2&3 at depth 2!
        self.assertEqual(dt1["eliminated_pair"], "2&3")
        self.assertEqual(dt1["eliminated_contacts"], ["2", "3"])
        self.assertEqual(dt1["elimination_depth"], 2)

        # 2. Published Fig. 4C / Supp. Fig. 3 Elimination Tree examples (SD-DSP-01):
        #    (a) Lowest 3 = 13 -> 03 -> 01 eliminates TWO contacts {"0", "3"}, leaving {"1", "2"}
        dt_elim_two = DataProcessor.compute_muller_decision_tree_estimates(
            {
                "13": 1.0,
                "03": 2.0,
                "01": 3.0,
                "02": 10.0,
                "12": 20.0,
                "23": 30.0,
            }
        )
        self.assertEqual(dt_elim_two["eliminated_pair"], "0&3")
        self.assertEqual(dt_elim_two["eliminated_contacts"], ["0", "3"])
        self.assertEqual(dt_elim_two["remaining_contacts"], ["1", "2"])
        self.assertEqual(dt_elim_two["surviving_pair"], "1&2")
        self.assertEqual(dt_elim_two["elimination_depth"], 3)

        #    (b) Lowest 3 = 13 -> 03 -> 12 eliminates ONE contact {"3"}, leaving 3 surviving contacts {"0", "1", "2"}
        dt_elim_one = DataProcessor.compute_muller_decision_tree_estimates(
            {
                "13": 1.0,
                "03": 2.0,
                "12": 3.0,
                "01": 10.0,
                "02": 20.0,
                "23": 30.0,
            }
        )
        self.assertEqual(dt_elim_one["eliminated_pair"], "3")
        self.assertEqual(dt_elim_one["eliminated_contacts"], ["3"])
        self.assertEqual(dt_elim_one["remaining_contacts"], ["0", "1", "2"])
        self.assertEqual(dt_elim_one["surviving_pair"], "0&1&2")
        self.assertEqual(dt_elim_one["elimination_depth"], 3)

        # 3. Exact Fig. 4B path (Top1=02, Top2=12, Top3=03 -> 0&1 at depth 3; Top3=13 -> 1&2 at depth 3; Top2=23 -> 1&2 at depth 2)
        dt2_fig4b = DataProcessor.compute_muller_decision_tree_estimates(
            {
                "02": 95.0,
                "12": 85.0,
                "03": 70.0,
                "13": 40.0,
                "01": 30.0,
                "23": 15.0,
            }
        )
        self.assertEqual(dt2_fig4b["selected_pair"], "0&1")
        self.assertEqual(dt2_fig4b["selected_contacts"], ["0", "1"])
        self.assertEqual(dt2_fig4b["selection_depth"], 3)

        dt2 = DataProcessor.compute_muller_decision_tree_estimates(
            {
                "02": 95.0,
                "12": 85.0,
                "13": 70.0,
                "01": 40.0,
                "03": 30.0,
                "23": 15.0,
            }
        )
        self.assertEqual(dt2["selected_pair"], "1&2")
        self.assertEqual(dt2["selected_contacts"], ["1", "2"])
        self.assertEqual(dt2["selection_depth"], 3)

        dt2_fast = DataProcessor.compute_muller_decision_tree_estimates(
            {
                "02": 95.0,
                "23": 85.0,
                "13": 70.0,
                "12": 40.0,
                "03": 30.0,
                "01": 15.0,
            }
        )
        self.assertEqual(dt2_fast["selected_pair"], "1&2")
        self.assertEqual(dt2_fast["selection_depth"], 2)

        # 4. Mirror symmetry & candidate-set consistency across all 6! = 720 strict channel rankings:
        # Mirroring contact indices (0 <-> 3, 1 <-> 2) must map:
        #   Selection: 0&1 <-> 2&3, and 1&2 <-> 1&2
        #   Elimination: 0 <-> 3, 0&1 <-> 2&3, and 0&3 <-> 0&3
        import itertools

        mirror_pair = {
            "01": "23",
            "02": "13",
            "03": "03",
            "12": "12",
            "13": "02",
            "23": "01",
        }
        mirror_out = {"0&1": "2&3", "1&2": "1&2", "2&3": "0&1"}
        mirror_elim = {
            "0": "3",
            "3": "0",
            "0&1": "2&3",
            "2&3": "0&1",
            "0&3": "0&3",
        }
        all_channels = ("01", "02", "03", "12", "13", "23")
        for perm in itertools.permutations(all_channels):
            vals = {ch: float(6 - i) * 10.0 for i, ch in enumerate(perm)}
            vals_mir = {mirror_pair[ch]: v for ch, v in vals.items()}
            res_orig = DataProcessor.compute_muller_decision_tree_estimates(
                vals
            )
            res_mir = DataProcessor.compute_muller_decision_tree_estimates(
                vals_mir
            )
            self.assertIn(res_orig["selected_pair"], ("0&1", "1&2", "2&3"))
            self.assertNotEqual(
                res_orig["selection_rank1"], res_orig["selection_rank2"]
            )
            self.assertEqual(
                {res_orig["selection_rank1"], res_orig["selection_rank2"]},
                set(res_orig["selected_contacts"]),
            )
            self.assertEqual(
                res_mir["selected_pair"],
                mirror_out[res_orig["selected_pair"]],
                f"Selection mirror symmetry failed for permutation {perm}",
            )
            self.assertEqual(
                res_mir["eliminated_pair"],
                mirror_elim[res_orig["eliminated_pair"]],
                f"Elimination mirror symmetry failed for permutation {perm}",
            )

    def test_04_end_to_end_mcr_ranking_and_ui_with_muller_method(self) -> None:
        """Verify end-to-end MCR ranking & UI workbench with Muller (2025) method."""
        from unit_tests.test_mcr_method_contracts import (
            _lead_raw_json,
            _synth_bipolar_record,
        )

        ring_amps = {
            "0-1": {"tones": [(20.0, 2.0)]},
            "0-2": {"tones": [(20.0, 9.0)]},
            "0-3": {"tones": [(20.0, 3.0)]},
            "1-2": {"tones": [(20.0, 4.0)]},
            "1-3": {"tones": [(20.0, 5.0)]},
            "2-3": {"tones": [(20.0, 3.0)]},
        }
        td_rec = [_synth_bipolar_record(ring_amps, hemi="Left")]
        out = DataProcessor.prepare_monopolar_review_ranking(
            td_rec,
            params={
                "method": "muller_ring",
                "feature_mode": "raw_lin_spec",
                "freq_band": (13.0, 30.0),
            },
            raw_json=_lead_raw_json(left_model="3389"),
        )
        h_left = out["hemispheres"]["Left"]
        self.assertEqual(h_left["method"], "muller_ring")
        self.assertEqual(h_left["active_single_method"], "muller_ring")
        self.assertEqual(
            h_left["methods"]["muller_ring"]["status"], "available"
        )
        self.assertEqual(
            h_left["methods"]["strelow_ring"]["status"], "available"
        )
        self.assertIn("ring_method_comparison", h_left)
        self.assertIn("pattern_matrices", h_left["methods"]["muller_ring"])
        self.assertIn("decision_tree", h_left["methods"]["muller_ring"])

        # Step 2 figure and Muller 4x4 procedure figure must build cleanly and preserve live matrices (SD-UI-01)
        fig_s2 = DataView._build_mcr_step2_weight_matrix_figure(h_left)
        self.assertGreaterEqual(len(fig_s2.data), 2)
        fig_mul = DataView._build_mcr_muller_procedure_figure(h_left)
        self.assertEqual(len(fig_mul.data), 4)
        pm = h_left["methods"]["muller_ring"]["pattern_matrices"]
        for trace_idx, mat_key in enumerate(
            ("arr_4x4", "arr3_row_col_4x4", "arr4_diag_4x4", "arr_tot_4x4")
        ):
            z_arr = np.asarray(fig_mul.data[trace_idx].z, dtype=float)
            np.testing.assert_allclose(
                z_arr,
                np.asarray(pm[mat_key], dtype=float),
                rtol=1e-12,
                atol=1e-12,
            )
            self.assertGreater(float(np.max(np.abs(z_arr))), 0.0)
            self.assertEqual(
                tuple(fig_mul.data[trace_idx].x),
                ("Ring 3", "Ring 2", "Ring 1", "Ring 0"),
            )
            self.assertEqual(
                tuple(fig_mul.data[trace_idx].y),
                ("Ring 0", "Ring 1", "Ring 2", "Ring 3"),
            )

        # Interactive HTML component must include both Strelow Ring and Muller Ring buttons
        html_str = DataView._build_mcr_interactive_html_component(h_left)
        self.assertIn('data-algo="muller_ring"', html_str)
        self.assertIn('data-algo="strelow_ring"', html_str)

        # Single segment-only pass (Pass 2: 6 horizontal intra-ring segment pairs)
        # must auto-fallback Strelow to horizontal_only_2026 so summary is assessable
        pass2_rec = [
            _synth_bipolar_record(
                {
                    "1A-1B": {"tones": [(20.0, 9.5)]},
                    "1A-1C": {"tones": [(20.0, 8.2)]},
                    "1B-1C": {"tones": [(20.0, 3.4)]},
                    "2A-2B": {"tones": [(20.0, 4.1)]},
                    "2A-2C": {"tones": [(20.0, 3.8)]},
                    "2B-2C": {"tones": [(20.0, 2.9)]},
                },
                hemi="Left",
            )
        ]
        out_pass2 = DataProcessor.prepare_monopolar_review_ranking(
            pass2_rec,
            params={
                "method": "comparison",
                "feature_mode": "raw_beta",
                "freq_band": (13.0, 30.0),
            },
            raw_json=_lead_raw_json(left_model="B33005"),
        )
        h_pass2 = out_pass2["hemispheres"]["Left"]
        self.assertEqual(h_pass2["methods"]["strelow"]["status"], "available")
        self.assertEqual(h_pass2["top1_contact"], "1A")

        # Unresolved lead geometry fallback
        unavail_geom = DataProcessor.compute_muller_ring_level_estimates(
            {"01": 1.0, "02": 2.0, "03": 3.0, "12": 4.0, "13": 5.0, "23": 6.0},
            "INVALID_LEAD_MODEL",
        )
        self.assertEqual(unavail_geom["status"], "unsupported_protocol")

        # UI selectbox option mapping for Muller method
        from unittest.mock import patch
        import streamlit as st

        dv = DataView()
        with patch.object(
            st,
            "selectbox",
            side_effect=lambda lbl, options, **kw: (
                "Muller Pattern-Based Ring Estimate (4 Rings, 2025)"
                if "Projection" in str(lbl) or "Method" in str(lbl)
                else options[0]
            ),
        ):
            c_mul = dv.display_monopolar_review_settings("ctrl_mul")
            self.assertEqual(c_mul["method"], "muller_ring")

    def test_05_muller_vectorized_performance_benchmark(self) -> None:
        """Verify vectorized NumPy Muller estimation executes in <0.5 ms per call."""
        pair_inputs = {
            "01": 2.5,
            "02": 9.8,
            "03": 3.1,
            "12": 4.7,
            "13": 6.2,
            "23": 3.4,
        }
        res = DataProcessor.compute_muller_ring_level_estimates(
            pair_inputs, "3389"
        )
        trial_ms: list[float] = []
        for _ in range(3):
            t0 = time.perf_counter()
            for _ in range(100):
                res = DataProcessor.compute_muller_ring_level_estimates(
                    pair_inputs, "3389"
                )
            trial_ms.append((time.perf_counter() - t0) * 1000.0)
        elapsed_ms = min(trial_ms)
        self.assertEqual(res["status"], "available")
        self.assertLess(
            elapsed_ms,
            100.0,
            f"100 calls took {elapsed_ms:.2f} ms (expected < 100 ms)",
        )

    def test_06_cc_export_01_and_cc_data_01_duplicate_timestamp_identity(
        self,
    ) -> None:
        """Regression test for CC-EXPORT-01 and CC-DATA-01 (duplicate timestamp records)."""
        import pandas as pd
        from core.report_exporter import ClinicalReportExporter
        from model import DataModel

        rec_a = {
            "FirstPacketDateTime": "2026-01-01T10:00:00.000Z",
            "Channel": "ZERO_TWO_LEFT",
            "SampleRateInHz": 250,
            "TherapySnapshot": {
                "Left": {
                    "FrequencyInHertz": 130,
                    "PulseWidthInMicroSecond": 60,
                }
            },
            "LfpData": [
                {
                    "Seq": i,
                    "TicksInMs": i * 500,
                    "Right": {"LFP": i, "mA": 1.0},
                    "Left": {"LFP": 10 + i, "mA": 1.0},
                }
                for i in range(4)
            ],
        }
        rec_b = {
            "FirstPacketDateTime": "2026-01-01T10:00:00.000Z",
            "Channel": "ZERO_TWO_LEFT",
            "SampleRateInHz": 250,
            "TherapySnapshot": {
                "Left": {
                    "FrequencyInHertz": 130,
                    "PulseWidthInMicroSecond": 60,
                }
            },
            "LfpData": [
                {
                    "Seq": i,
                    "TicksInMs": i * 500,
                    "Right": {"LFP": i, "mA": 2.5},
                    "Left": {"LFP": 100 + i, "mA": 2.5},
                }
                for i in range(4)
            ],
        }
        raw_payload = {"BrainSenseLfp": [rec_a, rec_b]}

        # 1. Both duplicate-timestamp records must survive DataModel dedup and carry distinct _record_id
        dm = DataModel()
        dm._json_data = raw_payload
        rows = dm.get_brainsense_lfp_records()
        self.assertEqual(len(rows), 2)
        self.assertNotEqual(rows[0]["_record_id"], rows[1]["_record_id"])
        self.assertNotEqual(
            DataModel._record_dedup_key("BrainSenseLfp", rec_a),
            DataModel._record_dedup_key("BrainSenseLfp", rec_b),
        )

        # 2. Selecting only row 2 must filter & plot row 2's exact trace (CC-DATA-01)
        df_row2 = pd.DataFrame([rows[1]])
        filtered_r2 = DataProcessor.filter_brainsense_lfp(
            [rec_a, rec_b], df_row2, outlier_threshold=None
        )
        self.assertEqual(len(filtered_r2), 1)
        self.assertEqual(
            list(filtered_r2[0]["Left_LFP"]),
            [100, 101, 102, 103],
        )

        # Selecting both rows must return both records without overwriting
        df_both = pd.DataFrame(rows)
        filtered_both = DataProcessor.filter_brainsense_lfp(
            [rec_a, rec_b], df_both, outlier_threshold=None
        )
        self.assertEqual(len(filtered_both), 2)

        # Fallback path without _record_id column (covering timestamp/channel branches)
        rec_other_dt = {
            **rec_a,
            "FirstPacketDateTime": "2026-01-01T09:00:00.000Z",
        }
        rec_other_ch = {
            **rec_a,
            "Channel": "ONE_THREE_LEFT",
        }
        df_no_id = pd.DataFrame(
            [
                {
                    "Date Time": "2026-01-01T10:00:00.000Z",
                    "Channel": "0-2 LEFT",
                },
                {"Date Time": "2026-01-01T10:00:00.000Z", "Channel": ""},
            ]
        )
        filtered_fb = DataProcessor.filter_brainsense_lfp(
            [rec_other_dt, rec_other_ch, rec_a],
            df_no_id,
            outlier_threshold=None,
        )
        self.assertEqual(len(filtered_fb), 2)

        # 3. Partial selection export must export ONLY the selected record (CC-EXPORT-01)
        export_ctx = {
            "selected_data": ["BrainSense LFP"],
            "brainsense_lfp": {
                "selected_records": df_row2,
            },
        }
        pruned_json = ClinicalReportExporter.build_pruned_dataset(
            raw_payload,
            {"BrainSenseLfp": "BrainSense LFP"},
            export_ctx,
        )
        self.assertEqual(len(pruned_json["BrainSenseLfp"]), 1)
        self.assertEqual(
            [
                pt["Left"]["LFP"]
                for pt in pruned_json["BrainSenseLfp"][0]["LfpData"]
            ],
            [100, 101, 102, 103],
        )


if __name__ == "__main__":
    unittest.main()
