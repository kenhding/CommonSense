"""Permanent contract & boundary regression suite for Fourth Closure Audit.

Covers every required producer/consumer invariant, boundary matrix, negative
control, multi-cycle snapshot round-trip, and branch saturation path specified
in `REMEDIATION_CONTRACTS.md` across:
  - F4-DSP-01: Physical wall-clock alignment through crop and gap processing
  - F4-EXPORT-01: Canonical recording/channel identity conservation on export
  - F4-STATE-01: Read-only archived experimental MCR provenance vs. live opt-in
  - F4-UI-01: Fail-closed Muller 4x4 axis-label metadata validation
  - F4-I18N-01: Display-only ticktext localization on Step 2 & category purity

All fixtures are 100% deterministic and synthetic (zero PHI).
"""

from __future__ import annotations

import copy
import json
import unittest
from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from controller import DataController
from core.i18n import get_ui_lang, localize_plotly_figure, set_ui_lang, tr_text
from core.report_exporter import ClinicalReportExporter
from model import DataModel
from processor import DataProcessor
from scipy.signal import welch
from tools.audit_rendered_language_purity import _extract_fig_dict_strings
from unit_tests.test_mcr_method_contracts import (
    _lead_raw_json,
    _synth_bipolar_record,
)
from unit_tests.test_user_journey_pipeline import (
    UserJourneySimulator,
    _build_synthetic_directional_survey_json,
)
from view import DataView

_BEHNKE_RING_W = np.array(
    [
        [225.0 / 259.0, 25.0 / 259.0, 9.0 / 259.0],
        [9.0 / 19.0, 9.0 / 19.0, 1.0 / 19.0],
        [1.0 / 19.0, 9.0 / 19.0, 9.0 / 19.0],
        [9.0 / 259.0, 25.0 / 259.0, 225.0 / 259.0],
    ],
    dtype=float,
)
_RING_CONTACTS = ("0", "1", "2", "3")


def _plain(val: Any) -> Any:
    """Convert nested arrays/scalars to plain JSON-comparable Python values."""
    if isinstance(val, dict):
        return {k: _plain(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_plain(v) for v in val]
    if isinstance(val, np.ndarray):
        return val.tolist()
    if isinstance(val, np.generic):
        return val.item()
    return val


def _muller_ring_hemisphere() -> dict[str, Any]:
    """Build a deterministic 6-pair ring hemisphere with Muller 2025 matrices."""
    pairs = ("01", "02", "03", "12", "13", "23")
    rec = _synth_bipolar_record(
        {p: {"tones": [(20.0, float(idx + 2))]} for idx, p in enumerate(pairs)},
        duration_sec=8.0,
    )
    out = DataProcessor.prepare_monopolar_review_ranking(
        [rec],
        params={
            "method": "muller_ring",
            "feature_mode": "raw_beta",
            "window_sec": 4.0,
            "step_sec": 1.0,
        },
        raw_json=_lead_raw_json(left_model="3389"),
    )
    return copy.deepcopy(out["hemispheres"]["Left"])


class TestF4Dsp01PhysicalTimeAlignment(unittest.TestCase):
    """F4-DSP-01: Preserve physical wall-clock time across crop and gaps."""

    def test_cropped_asymmetric_gap_oracle_occupancy_and_sample_support(
        self,
    ) -> None:
        fs = 250.0
        wall = np.arange(4000, dtype=float) / fs
        amp01 = np.where(wall < 10.0, 10.0, 1.0)
        amp23 = np.where(wall < 10.0, 1.0, 10.0)
        waves = {
            "0-1": amp01 * np.sin(2.0 * np.pi * 20.0 * wall),
            "1-2": np.sin(2.0 * np.pi * 20.0 * wall),
            "2-3": amp23 * np.sin(2.0 * np.pi * 20.0 * wall),
        }
        rec = _synth_bipolar_record(
            {k: {"signal": v} for k, v in waves.items()},
            duration_sec=16.0,
        )
        rec["0-1-Left"]["TimeDomainData"] = np.r_[
            waves["0-1"][:1000], waves["0-1"][2000:]
        ]
        rec["0-1-Left"]["Integrity"] = {
            "packet_drop_gaps": [{"sample_idx": 1000, "missing_ms": 4000}]
        }

        cropped = DataProcessor.crop_timedomain_interval(
            [rec], 6.0, 16.0, concatenate_gaps=False
        )[0]
        self.assertAlmostEqual(
            cropped["0-1-Left"]["FirstSampleWallSec"], 8.0, places=6
        )
        self.assertAlmostEqual(
            cropped["1-2-Left"]["FirstSampleWallSec"], 6.0, places=6
        )
        self.assertAlmostEqual(
            cropped["2-3-Left"]["FirstSampleWallSec"], 6.0, places=6
        )
        self.assertEqual(len(cropped["0-1-Left"]["TimeDomainData"]), 2000)
        self.assertEqual(len(cropped["1-2-Left"]["TimeDomainData"]), 2500)
        self.assertEqual(len(cropped["2-3-Left"]["TimeDomainData"]), 2500)

        params = {
            "method": "behnke_ring_normalized",
            "experimental_extensions_enabled": True,
            "feature_mode": "raw_beta",
            "window_sec": 4.0,
            "step_sec": 1.0,
        }
        actual = DataProcessor.prepare_monopolar_review_ranking(
            [cropped], params=params, raw_json=_lead_raw_json(left_model="3389")
        )["hemispheres"]["Left"]["stability"]
        control_rec = DataProcessor.crop_timedomain_interval(
            [rec], 8.0, 16.0, concatenate_gaps=False
        )[0]
        control = DataProcessor.prepare_monopolar_review_ranking(
            [control_rec],
            params=params,
            raw_json=_lead_raw_json(left_model="3389"),
        )["hemispheres"]["Left"]["stability"]

        counts = np.zeros(4, dtype=float)
        for start_s in range(8, 13):
            powers = []
            for pair in ("0-1", "1-2", "2-3"):
                seg = waves[pair][int(start_s * fs) : int((start_s + 4) * fs)]
                f_ax, psd = welch(
                    seg - seg.mean(),
                    fs=fs,
                    window="hann",
                    nperseg=500,
                    noverlap=250,
                    nfft=500,
                    scaling="density",
                    average="median",
                )
                powers.append(
                    float(np.mean(psd[(f_ax >= 13.0) & (f_ax <= 30.0)]))
                )
            scores = _BEHNKE_RING_W @ np.asarray(powers, dtype=float)
            top = np.flatnonzero(
                np.isclose(scores, scores.max(), rtol=1e-9, atol=1e-12)
            )
            counts[top] += 1.0 / len(top)
        expected_pct = (counts / 5.0 * 100.0).tolist()
        self.assertEqual(expected_pct, [10.0, 0.0, 0.0, 90.0])
        self.assertEqual(actual["valid_windows"], 5)
        np.testing.assert_allclose(
            [actual["per_contact_top1_pct"][c] for c in _RING_CONTACTS],
            expected_pct,
            atol=1e-9,
            rtol=0.0,
        )
        np.testing.assert_allclose(
            [control["per_contact_top1_pct"][c] for c in _RING_CONTACTS],
            expected_pct,
            atol=1e-9,
            rtol=0.0,
        )

    def test_crop_boundaries_repeated_crop_empty_gap_and_concat_modes(
        self,
    ) -> None:
        wall = np.arange(4000, dtype=float) / 250.0
        waves = {
            "0-1": 4.0 * np.sin(2.0 * np.pi * 20.0 * wall),
            "1-2": 6.0 * np.sin(2.0 * np.pi * 20.0 * wall),
            "2-3": 9.0 * np.sin(2.0 * np.pi * 20.0 * wall),
        }
        rec = _synth_bipolar_record(
            {k: {"signal": v} for k, v in waves.items()},
            duration_sec=16.0,
        )
        rec["0-1-Left"]["TimeDomainData"] = np.r_[
            waves["0-1"][:1000], waves["0-1"][2000:]
        ]
        rec["0-1-Left"]["Integrity"] = {
            "packet_drop_gaps": [{"sample_idx": 1000, "missing_ms": 4000}]
        }
        ring_exp_params = {
            "method": "behnke_ring_normalized",
            "experimental_extensions_enabled": True,
            "feature_mode": "raw_beta",
            "window_sec": 4.0,
            "step_sec": 1.0,
        }

        # 1. Crop 100% inside gap [5, 7) on channel 0-1 yields empty sample slice
        inside_only = DataProcessor.crop_timedomain_interval(
            [rec], 5.0, 7.0, concatenate_gaps=False
        )[0]
        self.assertEqual(len(inside_only["0-1-Left"]["TimeDomainData"]), 0)
        self.assertAlmostEqual(
            inside_only["0-1-Left"]["FirstSampleWallSec"], 5.0, places=6
        )
        unassess = DataProcessor.prepare_monopolar_review_ranking(
            [inside_only],
            params=ring_exp_params,
            raw_json=_lead_raw_json(left_model="3389"),
        )
        self.assertTrue(
            not unassess["hemispheres"]
            or unassess["hemispheres"]["Left"]["methods"][
                "behnke_ring_normalized"
            ]["status"]
            != "available"
        )

        # 2. Sub-sample positive overlap (s1 == s0 with has_seg_overlap=True)
        tiny_ov = DataProcessor.crop_timedomain_interval(
            [rec], 1.0, 1.0005, concatenate_gaps=False
        )[0]
        self.assertEqual(len(tiny_ov["0-1-Left"]["TimeDomainData"]), 1)
        self.assertAlmostEqual(
            tiny_ov["0-1-Left"]["FirstSampleWallSec"], 1.0, places=6
        )

        # 3. Degenerate t1_wall <= t0_wall returns empty 0-sample slice cleanly
        degen = DataProcessor.crop_timedomain_interval(
            [rec], 2.0, 2.0, concatenate_gaps=False
        )[0]
        self.assertEqual(len(degen["0-1-Left"]["TimeDomainData"]), 0)

        # 4. Repeated cropping [2, 16) then [4, 14) equals direct [6, 16)
        step1 = DataProcessor.crop_timedomain_interval(
            [rec], 2.0, 16.0, concatenate_gaps=False
        )
        step2 = DataProcessor.crop_timedomain_interval(
            step1, 4.0, 14.0, concatenate_gaps=False
        )[0]
        direct = DataProcessor.crop_timedomain_interval(
            [rec], 6.0, 16.0, concatenate_gaps=False
        )[0]
        self.assertAlmostEqual(
            step2["0-1-Left"]["FirstSampleWallSec"],
            direct["0-1-Left"]["FirstSampleWallSec"],
            places=6,
        )
        self.assertAlmostEqual(
            step2["1-2-Left"]["FirstSampleWallSec"],
            direct["1-2-Left"]["FirstSampleWallSec"],
            places=6,
        )
        r_rep = DataProcessor.prepare_monopolar_review_ranking(
            [step2],
            params=ring_exp_params,
            raw_json=_lead_raw_json(left_model="3389"),
        )["hemispheres"]["Left"]
        r_dir = DataProcessor.prepare_monopolar_review_ranking(
            [direct],
            params=ring_exp_params,
            raw_json=_lead_raw_json(left_model="3389"),
        )["hemispheres"]["Left"]
        self.assertEqual(
            r_rep["methods"]["behnke_ring_normalized"]["raw_scores"],
            r_dir["methods"]["behnke_ring_normalized"]["raw_scores"],
        )

        # 5. Repeated cropping AFTER an inside-gap crop ([6, 16) -> [1, 9))
        # equals direct [7, 15) despite 2.0s clipped leading gap offset
        step_in1 = DataProcessor.crop_timedomain_interval(
            [rec], 6.0, 16.0, concatenate_gaps=False
        )
        step_in2 = DataProcessor.crop_timedomain_interval(
            step_in1, 1.0, 9.0, concatenate_gaps=False
        )[0]
        direct_7_15 = DataProcessor.crop_timedomain_interval(
            [rec], 7.0, 15.0, concatenate_gaps=False
        )[0]
        self.assertAlmostEqual(
            step_in2["0-1-Left"]["FirstSampleWallSec"],
            direct_7_15["0-1-Left"]["FirstSampleWallSec"],
            places=6,
        )
        self.assertAlmostEqual(
            step_in2["1-2-Left"]["FirstSampleWallSec"],
            direct_7_15["1-2-Left"]["FirstSampleWallSec"],
            places=6,
        )
        self.assertEqual(
            len(step_in2["0-1-Left"]["TimeDomainData"]),
            len(direct_7_15["0-1-Left"]["TimeDomainData"]),
        )
        r_in2 = DataProcessor.prepare_monopolar_review_ranking(
            [step_in2],
            params=ring_exp_params,
            raw_json=_lead_raw_json(left_model="3389"),
        )["hemispheres"]["Left"]
        r_d715 = DataProcessor.prepare_monopolar_review_ranking(
            [direct_7_15],
            params=ring_exp_params,
            raw_json=_lead_raw_json(left_model="3389"),
        )["hemispheres"]["Left"]
        self.assertEqual(
            r_in2["methods"]["behnke_ring_normalized"]["raw_scores"],
            r_d715["methods"]["behnke_ring_normalized"]["raw_scores"],
        )

        # Full-span no-op slice after inside-gap crop + inside-clipped-gap empty
        noop_in = DataProcessor.crop_timedomain_interval(
            step_in1, 0.0, 10.0, concatenate_gaps=False
        )[0]
        self.assertAlmostEqual(
            noop_in["0-1-Left"]["FirstSampleWallSec"], 8.0, places=6
        )
        lead_gap_empty = DataProcessor.crop_timedomain_interval(
            step_in1, 0.5, 1.5, concatenate_gaps=False
        )[0]
        self.assertEqual(len(lead_gap_empty["0-1-Left"]["TimeDomainData"]), 0)
        self.assertAlmostEqual(
            lead_gap_empty["0-1-Left"]["FirstSampleWallSec"], 6.5, places=6
        )
        none_bounds = DataProcessor.crop_timedomain_interval(
            [rec], None, None, concatenate_gaps=False
        )[0]
        self.assertEqual(len(none_bounds["0-1-Left"]["TimeDomainData"]), 3000)

        # 6. Explicit concatenate_gaps=True resets FirstSampleWallSec to 0.0
        concat_rec = DataProcessor.crop_timedomain_interval(
            [rec], 6.0, 16.0, concatenate_gaps=True
        )[0]
        self.assertEqual(concat_rec["0-1-Left"]["FirstSampleWallSec"], 0.0)
        r_concat = DataProcessor.prepare_monopolar_review_ranking(
            [concat_rec],
            params={**ring_exp_params, "concatenate_gaps": True},
            raw_json=_lead_raw_json(left_model="3389"),
        )["hemispheres"]["Left"]
        self.assertEqual(
            r_concat["methods"]["behnke_ring_normalized"]["status"],
            "available",
        )

        # 7. Empty TimeDomainData channel skipped + 'data' ndarray sliced
        rec_with_empty = copy.deepcopy(rec)
        rec_with_empty["empty-ch"] = {"TimeDomainData": []}
        rec_with_empty["0-1-Left"]["data"] = np.ones(3000, dtype=float)
        cropped_empty = DataProcessor.crop_timedomain_interval(
            [rec_with_empty], 0.0, 4.0, concatenate_gaps=False
        )[0]
        self.assertEqual(cropped_empty["empty-ch"]["TimeDomainData"], [])
        self.assertEqual(len(cropped_empty["0-1-Left"]["data"]), 1000)

        # 8. 300 Hz unrounded t_w_exact + multi-segment obs_runs fallback
        fs300 = 300.0
        t300 = np.arange(3600, dtype=float) / fs300
        rec300 = _synth_bipolar_record(
            {
                "0-1": {"signal": 5.0 * np.sin(2.0 * np.pi * 20.0 * t300)},
                "1-2": {"signal": 3.0 * np.sin(2.0 * np.pi * 20.0 * t300)},
                "2-3": {"signal": 8.0 * np.sin(2.0 * np.pi * 20.0 * t300)},
            },
            fs=fs300,
            duration_sec=12.0,
        )
        rec300["0-1-Left"]["FirstSampleWallSec"] = 1.0 / 3.0
        rec300["1-2-Left"]["TimeDomainData"] = np.r_[
            rec300["1-2-Left"]["TimeDomainData"][:60],
            rec300["1-2-Left"]["TimeDomainData"][120:],
        ]
        rec300["1-2-Left"]["Integrity"] = {
            "packet_drop_gaps": [{"sample_idx": 60, "missing_ms": 200}]
        }
        r300 = DataProcessor.prepare_monopolar_review_ranking(
            [rec300],
            params=ring_exp_params,
            raw_json=_lead_raw_json(left_model="3389"),
        )["hemispheres"]["Left"]
        self.assertGreater(r300["stability"]["valid_windows"], 0)

        # 9. Exact float64 300 Hz equivalent-crop invariance ([2, 29/3) vs [14/3, 29/3))
        # and zero-gap fractional crop [2/3, 16/3) (no 1e-3 / 1e-6 rounding loss)
        t300_gap = np.arange(2900, dtype=float) / fs300
        rec300_eq = _synth_bipolar_record(
            {
                "0-1": {"signal": 5.0 * np.sin(2.0 * np.pi * 20.0 * t300_gap)},
                "1-2": {"signal": 3.0 * np.sin(2.0 * np.pi * 20.0 * t300_gap)},
                "2-3": {"signal": 8.0 * np.sin(2.0 * np.pi * 20.0 * t300_gap)},
            },
            fs=fs300,
            duration_sec=29.0 / 3.0,
        )
        # Channel 0-1 has a [2/3, 14/3)s gap (4000 ms missing after sample 200)
        rec300_eq["0-1-Left"]["TimeDomainData"] = np.r_[
            rec300_eq["0-1-Left"]["TimeDomainData"][:200],
            rec300_eq["0-1-Left"]["TimeDomainData"][1400:],
        ]
        rec300_eq["0-1-Left"]["Integrity"] = {
            "packet_drop_gaps": [{"sample_idx": 200, "missing_ms": 4000}]
        }
        crop_inside_300 = DataProcessor.crop_timedomain_interval(
            [rec300_eq], 2.0, 29.0 / 3.0, concatenate_gaps=False
        )[0]
        crop_exact_300 = DataProcessor.crop_timedomain_interval(
            [rec300_eq], 14.0 / 3.0, 29.0 / 3.0, concatenate_gaps=False
        )[0]
        stab_in_300 = DataProcessor.prepare_monopolar_review_ranking(
            [crop_inside_300],
            params=ring_exp_params,
            raw_json=_lead_raw_json(left_model="3389"),
        )["hemispheres"]["Left"]["stability"]
        stab_ex_300 = DataProcessor.prepare_monopolar_review_ranking(
            [crop_exact_300],
            params=ring_exp_params,
            raw_json=_lead_raw_json(left_model="3389"),
        )["hemispheres"]["Left"]["stability"]
        self.assertEqual(stab_in_300["valid_windows"], 2)
        self.assertEqual(stab_ex_300["valid_windows"], 2)
        self.assertEqual(
            stab_in_300["per_contact_top1_pct"],
            stab_ex_300["per_contact_top1_pct"],
        )

        # Zero-gap fractional 300 Hz crop [2/3, 16/3)s with 4.0s window -> 2 windows
        rec300_nogap = _synth_bipolar_record(
            {
                "0-1": {"signal": 5.0 * np.sin(2.0 * np.pi * 20.0 * t300_gap)},
                "1-2": {"signal": 3.0 * np.sin(2.0 * np.pi * 20.0 * t300_gap)},
                "2-3": {"signal": 8.0 * np.sin(2.0 * np.pi * 20.0 * t300_gap)},
            },
            fs=fs300,
            duration_sec=29.0 / 3.0,
        )
        crop_frac_300 = DataProcessor.crop_timedomain_interval(
            [rec300_nogap], 2.0 / 3.0, 14.0 / 3.0, concatenate_gaps=False
        )[0]
        stab_frac_300 = DataProcessor.prepare_monopolar_review_ranking(
            [crop_frac_300],
            params=ring_exp_params,
            raw_json=_lead_raw_json(left_model="3389"),
        )["hemispheres"]["Left"]["stability"]
        self.assertEqual(stab_frac_300["valid_windows"], 1)

        # 10. Cross-mode repeated crop: concatenate_gaps=False [6, 16) followed by
        # concatenate_gaps=True [0.5, 1.5) inside clipped leading gap -> 0 samples!
        cross_mode_empty = DataProcessor.crop_timedomain_interval(
            step_in1, 0.5, 1.5, concatenate_gaps=True
        )[0]
        self.assertEqual(len(cross_mode_empty["0-1-Left"]["TimeDomainData"]), 0)

        # 11. Separate SurveyPass (Pass_1 vs Pass_2) sharing rec_idx & pass_dt
        # must NOT cross-intersect Pass_1's [4, 8)s gap onto Pass_2!
        rec_2pass = _synth_bipolar_record(
            {
                p: {"tones": [(20.0, float(i + 3))]}
                for i, p in enumerate(
                    (
                        "1A-1B",
                        "1A-1C",
                        "1B-1C",
                        "2A-2B",
                        "2A-2C",
                        "2B-2C",
                        "1A-2A",
                        "1B-2B",
                        "1C-2C",
                    )
                )
            },
            duration_sec=12.0,
        )
        for p_seg in ("1A-1B", "1A-1C", "1B-1C", "2A-2B", "2A-2C", "2B-2C"):
            rec_2pass[f"{p_seg}-Left"]["SurveyPass"] = "Pass_1"
        for p_vrt in ("1A-2A", "1B-2B", "1C-2C"):
            rec_2pass[f"{p_vrt}-Left"]["SurveyPass"] = "Pass_2"
        rec_2pass["1A-1B-Left"]["TimeDomainData"] = np.r_[
            rec_2pass["1A-1B-Left"]["TimeDomainData"][:1000],
            rec_2pass["1A-1B-Left"]["TimeDomainData"][2000:],
        ]
        rec_2pass["1A-1B-Left"]["Integrity"] = {
            "packet_drop_gaps": [{"sample_idx": 1000, "missing_ms": 4000}]
        }
        # Pass_2 loses [0, 4)s (only [4, 12)s = 5 windows), Pass_1 has [0, 4) U [8, 12) = 2 windows;
        # if falsely intersected as simultaneous, [0, 4) n [4, 12) would drop Pass_1's first window!
        rec_2pass["1A-2A-Left"]["FirstSampleWallSec"] = 4.0
        rec_2pass["1B-2B-Left"]["FirstSampleWallSec"] = 4.0
        rec_2pass["1C-2C-Left"]["FirstSampleWallSec"] = 4.0
        for p_vrt in ("1A-2A", "1B-2B", "1C-2C"):
            rec_2pass[f"{p_vrt}-Left"]["TimeDomainData"] = rec_2pass[
                f"{p_vrt}-Left"
            ]["TimeDomainData"][:2000]
        stab_2pass = DataProcessor.prepare_monopolar_review_ranking(
            [rec_2pass],
            params={
                "method": "behnke",
                "feature_mode": "raw_beta",
                "window_sec": 4.0,
                "step_sec": 1.0,
            },
            raw_json=_lead_raw_json(left_model="B33005"),
        )["hemispheres"]["Left"]["stability"]
        self.assertEqual(stab_2pass["valid_windows"], 2)

    def test_origin_translation_invariance_and_cache_invalidation(self) -> None:
        rec = _synth_bipolar_record(
            {
                "0-1": {"tones": [(20.0, 3.0)]},
                "1-2": {"tones": [(20.0, 5.0)]},
                "2-3": {"tones": [(20.0, 8.0)]},
            },
            duration_sec=8.0,
        )
        shifted = copy.deepcopy(rec)
        for ch_k, ch_v in shifted.items():
            if ch_k != "key" and isinstance(ch_v, dict):
                ch_v["FirstSampleWallSec"] = 120.0
        params = {
            "method": "behnke_ring_normalized",
            "experimental_extensions_enabled": True,
            "feature_mode": "raw_beta",
            "window_sec": 4.0,
            "step_sec": 1.0,
        }
        dm = DataModel()
        dm._json_data = _lead_raw_json(left_model="3389")
        res_base = dm.get_brainsense_monopolar_review_data([rec], params)
        n_before = len(dm._mcr_ranking_cache)
        res_shift = dm.get_brainsense_monopolar_review_data([shifted], params)
        self.assertEqual(len(dm._mcr_ranking_cache), n_before + 1)
        np.testing.assert_allclose(
            list(
                res_base["hemispheres"]["Left"]["methods"][
                    "behnke_ring_normalized"
                ]["raw_scores"].values()
            ),
            list(
                res_shift["hemispheres"]["Left"]["methods"][
                    "behnke_ring_normalized"
                ]["raw_scores"].values()
            ),
            atol=1e-12,
        )
        res_warm = dm.get_brainsense_monopolar_review_data([shifted], params)
        self.assertEqual(len(dm._mcr_ranking_cache), n_before + 1)
        self.assertEqual(_plain(res_shift), _plain(res_warm))


class TestF4Export01IdentityConservation(unittest.TestCase):
    """F4-EXPORT-01: Preserve canonical recording/channel identities."""

    @staticmethod
    def _make_td_rec(
        dt: str,
        ch: str,
        phase_rad: float = 0.0,
        n_samples: int = 500,
    ) -> dict[str, Any]:
        t_ax = np.arange(n_samples, dtype=float) / 250.0
        sig = (5.0 * np.sin(2.0 * np.pi * 20.0 * t_ax + phase_rad)).tolist()
        return {
            "FirstPacketDateTime": dt,
            "Channel": ch,
            "SampleRateInHz": 250,
            "TicksInMses": "0,1000",
            "GlobalSequences": "1,2",
            "GlobalPacketSizes": "250,250",
            "TimeDomainData": sig,
        }

    def test_cross_product_prevention_noncontiguous_and_explicit_empty(
        self,
    ) -> None:
        t1 = "2026-01-10T10:00:00.000Z"
        t2 = "2026-01-10T10:05:00.000Z"
        t3 = "2026-01-10T10:10:00.000Z"
        r1_01 = self._make_td_rec(t1, "ZERO_ONE_LEFT", phase_rad=0.1)
        r1_12 = self._make_td_rec(t1, "ONE_TWO_LEFT", phase_rad=0.2)
        r2_01 = self._make_td_rec(t2, "ZERO_ONE_LEFT", phase_rad=0.3)
        r3_01 = self._make_td_rec(t3, "ZERO_ONE_LEFT", phase_rad=0.4)
        r3_12 = self._make_td_rec(t3, "ONE_TWO_LEFT", phase_rad=0.5)

        dm = DataModel()
        dm._json_data = {
            "LfpMontageTimeDomain": [
                r1_01,
                r1_12,
                r2_01,
                r3_01,
                r3_12,
                "not_a_dict",
            ]
        }

        sel_df = pd.DataFrame(
            [
                {"Recording": 1, "Date Time": t1},
                {"Recording": 3, "Date Time": t3},
                {"Recording": 4, "Date Time": None},
            ]
        )
        ctx_cross = {
            "selected_data": ["BrainSense Survey"],
            "streaming": {
                "BrainSense Survey": {
                    "selected_records": sel_df,
                    "selected_channels": [
                        "Rec 1 - 0-1-Left",
                        "Rec 3 - 1-2-Left",
                        "Rec 99 - 0-1-Left",
                        "",
                        "   ",
                    ],
                }
            },
        }
        pruned = dm.build_pruned_dataset(ctx_cross)["LfpMontageTimeDomain"]
        kept_ids = [
            DataProcessor.compute_timedomain_record_id(r) for r in pruned
        ]
        expected_ids = [
            DataProcessor.compute_timedomain_record_id(r1_01),
            DataProcessor.compute_timedomain_record_id(r3_12),
        ]
        self.assertEqual(kept_ids, expected_ids)

        r1_np = copy.deepcopy(r1_01)
        r1_np["TimeDomainData"] = np.asarray(r1_01["TimeDomainData"])
        dm_np = DataModel()
        dm_np._json_data = {"LfpMontageTimeDomain": [r1_np, r1_01, "bad_item"]}
        ctx_ids = {
            "selected_data": ["BrainSense Survey"],
            "streaming": {
                "BrainSense Survey": {
                    "selected_records": sel_df,
                    "selected_channels": ["Rec 1 - 0-1-Left"],
                    "selected_record_ids": [expected_ids[0], ""],
                    "selected_channels_for_record_ids": ["Rec 1 - 0-1-Left"],
                }
            },
        }
        pruned_ids = dm_np.build_pruned_dataset(ctx_ids)["LfpMontageTimeDomain"]
        self.assertEqual(len(pruned_ids), 1)
        self.assertIsInstance(pruned_ids[0]["TimeDomainData"], list)

        # Fallback path edge cases: row without Recording/Rec #, channel without
        # '-', duplicate record already in seen_kept_ids, and missing rec_df
        r_plain_ch = self._make_td_rec(t1, "SINGLETON", phase_rad=0.9)
        dm_edge = DataModel()
        dm_edge._json_data = {
            "LfpMontageTimeDomain": [r1_np, copy.deepcopy(r1_01), r_plain_ch]
        }
        pruned_edge = dm_edge.build_pruned_dataset(
            {
                "selected_data": ["BrainSense Survey"],
                "streaming": {
                    "BrainSense Survey": {
                        "selected_records": pd.DataFrame([{"Date Time": t1}]),
                        "selected_channels": ["Rec 1 - 0-1-Left", "SINGLETON"],
                    }
                },
            }
        )["LfpMontageTimeDomain"]
        self.assertEqual(len(pruned_edge), 2)
        pruned_no_recdf = dm_edge.build_pruned_dataset(
            {
                "selected_data": ["BrainSense Survey"],
                "streaming": {
                    "BrainSense Survey": {
                        "selected_channels": ["Rec 1 - 0-1-Left"],
                    }
                },
            }
        )["LfpMontageTimeDomain"]
        self.assertEqual(len(pruned_no_recdf), 1)

        ctx_empty = {
            "selected_data": ["BrainSense Survey"],
            "streaming": {
                "BrainSense Survey": {
                    "selection_state": "empty",
                    "selected_records": pd.DataFrame(),
                    "selected_channels": [],
                }
            },
        }
        self.assertEqual(
            dm.build_pruned_dataset(ctx_empty)["LfpMontageTimeDomain"], []
        )

        # Single non-1-indexed row (Recording=2 at idx_r=0) and reversed rows
        # ([Recording=2 @ t2, Recording=1 @ t1]) must NEVER alias 'REC 1' -> t2!
        pruned_only_rec2 = dm.build_pruned_dataset(
            {
                "selected_data": ["BrainSense Survey"],
                "streaming": {
                    "BrainSense Survey": {
                        "selected_records": pd.DataFrame(
                            [{"Recording": 2, "Date Time": t2}]
                        ),
                        "selected_channels": ["Rec 1 - 0-1-Left"],
                    }
                },
            }
        )["LfpMontageTimeDomain"]
        self.assertEqual(pruned_only_rec2, [])

        pruned_rev_rows = dm.build_pruned_dataset(
            {
                "selected_data": ["BrainSense Survey"],
                "streaming": {
                    "BrainSense Survey": {
                        "selected_records": pd.DataFrame(
                            [
                                {"Recording": 2, "Date Time": t2},
                                {"Recording": 1, "Date Time": t1},
                            ]
                        ),
                        "selected_channels": ["Rec 1 - 0-1-Left"],
                    }
                },
            }
        )["LfpMontageTimeDomain"]
        self.assertEqual(
            [
                DataProcessor.compute_timedomain_record_id(r)
                for r in pruned_rev_rows
            ],
            [DataProcessor.compute_timedomain_record_id(r1_01)],
        )

    def test_duplicate_timestamp_channel_distinct_payloads_and_dedup(
        self,
    ) -> None:
        dt = "2026-01-10T11:00:00.000Z"
        rec_a = self._make_td_rec(dt, "ZERO_ONE_LEFT", phase_rad=0.0)
        rec_b = self._make_td_rec(dt, "ZERO_ONE_LEFT", phase_rad=1.2)
        rec_c = self._make_td_rec(dt, "ZERO_ONE_LEFT", phase_rad=2.4)
        rec_a_dup = copy.deepcopy(rec_a)
        rec_b_dup = copy.deepcopy(rec_b)
        rec_a_pkt = copy.deepcopy(rec_a)
        rec_a_pkt["GlobalPacketSizes"] = "100,400"

        id_a = DataProcessor.compute_timedomain_record_id(rec_a)
        id_b = DataProcessor.compute_timedomain_record_id(rec_b)
        id_c = DataProcessor.compute_timedomain_record_id(rec_c)
        self.assertNotEqual(id_a, id_b)
        self.assertNotEqual(id_b, id_c)
        self.assertNotEqual(
            id_a, DataProcessor.compute_timedomain_record_id(rec_a_pkt)
        )
        self.assertEqual(
            id_a, DataProcessor.compute_timedomain_record_id(rec_a_dup)
        )
        self.assertTrue(
            DataProcessor.compute_timedomain_record_id(
                {"FirstPacketDateTime": dt, "Channel": "ZERO_ONE_LEFT"}
            )
        )

        sel_df = pd.DataFrame([{"Recording": 1, "Date Time": dt}])
        survey_out = DataProcessor.filter_lfp_montage_timedomain(
            [rec_a, rec_a_dup, rec_b, rec_b_dup, rec_c], sel_df, None, None
        )
        self.assertEqual(len(survey_out), 1)
        ch_keys = [k for k in survey_out[0] if k != "key"]
        self.assertEqual(ch_keys, ["0-1-Left", "0-1-Left #2", "0-1-Left #3"])

        stream_out = DataProcessor.filter_brainsense_timedomain(
            [rec_a, rec_a_dup, rec_b, rec_b_dup, rec_c], sel_df, None, None
        )
        st_keys = [k for k in stream_out[0] if k != "key"]
        self.assertEqual(st_keys, ["0-1-Left", "0-1-Left #2", "0-1-Left #3"])

        dm = DataModel()
        rec_b_np = copy.deepcopy(rec_b)
        rec_b_np["TimeDomainData"] = np.asarray(rec_b["TimeDomainData"])
        dm._json_data = {
            "LfpMontageTimeDomain": [rec_a, rec_a_dup, rec_b_np, rec_c]
        }
        pruned_b = dm.build_pruned_dataset(
            {
                "selected_data": ["BrainSense Survey"],
                "streaming": {
                    "BrainSense Survey": {
                        "selected_records": pd.DataFrame(
                            [{"Rec #": 1, "Date Time": dt}]
                        ),
                        "selected_channels": ["Rec 1 - 0-1-Left #2"],
                    }
                },
            }
        )["LfpMontageTimeDomain"]
        self.assertEqual(len(pruned_b), 1)
        self.assertEqual(
            DataProcessor.compute_timedomain_record_id(pruned_b[0]), id_b
        )

        base_meta = _lead_raw_json(left_model="3389")
        blob_a = json.dumps(
            {**base_meta, "LfpMontageTimeDomain": [rec_a, rec_a_dup]}
        ).encode("utf-8")
        blob_b = json.dumps(
            {**base_meta, "LfpMontageTimeDomain": [rec_b]}
        ).encode("utf-8")
        for order in ([blob_a, blob_b], [blob_b, blob_a]):
            m_merge = DataModel()
            m_merge.load_and_process_multi(order, skip_conflict_check=True)
            merged_ids = {
                DataProcessor.compute_timedomain_record_id(r)
                for r in m_merge.json_data["LfpMontageTimeDomain"]
            }
            self.assertEqual(merged_ids, {id_a, id_b})

    def test_virtual_rings_stitch_record_ids_and_streaming_lfp_companions(
        self,
    ) -> None:
        t1 = "2026-01-10T12:00:00.000Z"
        t1_plus_1s = "2026-01-10T12:00:01.000Z"
        t2 = "2026-01-10T12:05:00.000Z"
        indef_raw = [
            self._make_td_rec(t1, "ZERO_THREE_LEFT", 0.1),
            self._make_td_rec(t1, "ONE_THREE_LEFT", 0.2),
            self._make_td_rec(t1, "ZERO_TWO_LEFT", 0.3),
            self._make_td_rec(t1, "ZERO_THREE_RIGHT", 0.4),
            self._make_td_rec(t1, "ONE_THREE_RIGHT", 0.5),
            self._make_td_rec(t1, "ZERO_TWO_RIGHT", 0.6),
            self._make_td_rec(t2, "ZERO_THREE_LEFT", 0.7),
            self._make_td_rec(t2, "ONE_THREE_LEFT", 0.8),
            self._make_td_rec(t2, "ZERO_TWO_LEFT", 0.9),
        ]
        sel_both = pd.DataFrame(
            [
                {"Recording": 1, "Date Time": t1},
                {"Recording": 2, "Date Time": t2},
            ]
        )
        td_filtered = DataProcessor.filter_brainsense_timedomain(
            indef_raw, sel_both, None, None
        )
        # Order A: virtual_rings -> stitch
        virt_recs = (
            DataProcessor.reconstruct_indefinite_streaming_virtual_rings(
                td_filtered
            )
        )
        stitched = DataProcessor.stitch_timedomain_recordings(virt_recs)
        collected = DataController._collect_pipeline_record_ids(
            ["not_dict", {"key": "x", "bad": 1}, *stitched]  # type: ignore[list-item]
        )
        self.assertEqual(len(collected), 9)
        # Order B: stitch -> virtual_rings (and exact 0-1 source IDs = 4, not 6)
        stitched_first = DataProcessor.stitch_timedomain_recordings(td_filtered)
        virt_after_stitch = (
            DataProcessor.reconstruct_indefinite_streaming_virtual_rings(
                stitched_first
            )
        )
        only_01_left = DataController._collect_pipeline_record_ids(
            [
                {
                    "key": virt_after_stitch[0]["key"],
                    "0-1-Left (Virtual)": virt_after_stitch[0][
                        "0-1-Left (Virtual)"
                    ],
                }
            ]
        )
        self.assertEqual(len(only_01_left), 4)

        # Synthetic records without _record_id exercise empty src_rids/src_v_ids
        no_id_recs = [
            {
                "key": t1,
                "0-3-Left": {
                    "SampleRateInHz": 250,
                    "TimeDomainData": [1.0, 2.0],
                },
                "1-3-Left": {
                    "SampleRateInHz": 250,
                    "TimeDomainData": [0.5, 1.0],
                },
            },
            {
                "key": t2,
                "0-3-Left": {
                    "SampleRateInHz": 250,
                    "TimeDomainData": [3.0, 4.0],
                },
                "1-3-Left": {
                    "SampleRateInHz": 250,
                    "TimeDomainData": [1.5, 2.0],
                },
            },
        ]
        st_no_id = DataProcessor.stitch_timedomain_recordings(no_id_recs)
        vr_no_id = DataProcessor.reconstruct_indefinite_streaming_virtual_rings(
            st_no_id
        )
        self.assertNotIn(
            "_source_record_ids", vr_no_id[0]["0-1-Left (Virtual)"]
        )

        dm = DataModel()
        dm._json_data = {
            "IndefiniteStreaming": indef_raw,
            "BrainSenseTimeDomain": [
                self._make_td_rec(t1, "ZERO_TWO_LEFT", 0.1),
                self._make_td_rec(t2, "ZERO_TWO_LEFT", 0.2),
            ],
            "BrainSenseLfp": [
                {"FirstPacketDateTime": t1_plus_1s, "Channel": "ZERO_TWO_LEFT"},
                {"FirstPacketDateTime": t2, "Channel": "ZERO_TWO_LEFT"},
                "invalid_lfp_item",
            ],
        }
        pruned_vr = dm.build_pruned_dataset(
            {
                "selected_data": [
                    "Indefinite Streaming",
                    "BrainSense Streaming",
                ],
                "streaming": {
                    "Indefinite Streaming": {
                        "virtual_ring_enabled": True,
                        "selected_records": pd.DataFrame(
                            [{"Recording": 1, "Date Time": t1}]
                        ),
                        "selected_channels": [
                            "Rec 1 - 0-1-Left (Virtual)",
                            "0-1-Right (Virtual)",
                        ],
                    },
                    "BrainSense Streaming": {
                        "selected_records": pd.DataFrame(
                            [{"Recording": 1, "Date Time": t1}]
                        ),
                        "selected_channels": ["0-2-Left"],
                    },
                },
            }
        )
        self.assertEqual(len(pruned_vr["IndefiniteStreaming"]), 4)
        self.assertEqual(len(pruned_vr["BrainSenseTimeDomain"]), 1)
        self.assertEqual(len(pruned_vr["BrainSenseLfp"]), 1)
        self.assertEqual(
            pruned_vr["BrainSenseLfp"][0]["FirstPacketDateTime"], t1_plus_1s
        )

        # Duplicate #2 source record at t1 must NOT leak OR cross-contaminate
        # real virtual-ring Kirchhoff reconstruction when #1 Virtual is selected
        def _const_td_rec(dt_s: str, ch_s: str, val: float) -> dict[str, Any]:
            return {
                "FirstPacketDateTime": dt_s,
                "Channel": ch_s,
                "SampleRateInHz": 250,
                "TicksInMses": "0,1000",
                "GlobalSequences": "1,2",
                "GlobalPacketSizes": "2,2",
                "TimeDomainData": [val, val, val, val],
            }

        dm_vr_dup = DataModel()
        dm_vr_dup._json_data = {
            "IndefiniteStreaming": [
                _const_td_rec(t1, "ZERO_THREE_LEFT", 0.1),
                _const_td_rec(t1, "ZERO_THREE_LEFT", 0.99),  # unused #2 dup
                _const_td_rec(t1, "ONE_THREE_LEFT", 0.2),
            ]
        }
        sel_t1_df = pd.DataFrame([{"Recording": 1, "Date Time": t1}])
        vr_dup_live = (
            DataProcessor.reconstruct_indefinite_streaming_virtual_rings(
                DataProcessor.filter_brainsense_timedomain(
                    dm_vr_dup._json_data["IndefiniteStreaming"],
                    sel_t1_df,
                    outlier_threshold=None,
                    bandpass_filter={},
                )
            )
        )
        self.assertIn("0-1-Left (Virtual)", vr_dup_live[0])
        self.assertNotIn("0-1-Left (Virtual) #2", vr_dup_live[0])
        self.assertAlmostEqual(
            float(vr_dup_live[0]["0-1-Left (Virtual)"]["TimeDomainData"][0]),
            -0.1,
            places=6,
        )
        # Idempotency: calling virtual-ring reconstruction twice must not add #2
        vr_dup_idemp = (
            DataProcessor.reconstruct_indefinite_streaming_virtual_rings(
                vr_dup_live
            )
        )
        self.assertEqual(
            list(vr_dup_idemp[0].keys()), list(vr_dup_live[0].keys())
        )
        pruned_vr_dup = dm_vr_dup.build_pruned_dataset(
            {
                "selected_data": ["Indefinite Streaming"],
                "streaming": {
                    "Indefinite Streaming": {
                        "virtual_ring_enabled": True,
                        "selected_records": sel_t1_df,
                        "selected_channels": ["Rec 1 - 0-1-Left (Virtual)"],
                    }
                },
            }
        )["IndefiniteStreaming"]
        self.assertEqual(len(pruned_vr_dup), 2)
        vr_dup_reloaded = (
            DataProcessor.reconstruct_indefinite_streaming_virtual_rings(
                DataProcessor.filter_brainsense_timedomain(
                    pruned_vr_dup,
                    sel_t1_df,
                    outlier_threshold=None,
                    bandpass_filter={},
                )
            )
        )
        self.assertAlmostEqual(
            float(
                vr_dup_reloaded[0]["0-1-Left (Virtual)"]["TimeDomainData"][0]
            ),
            -0.1,
            places=6,
        )
        # Non-existent #2 virtual channel fails closed (0 records, never all)
        self.assertEqual(
            len(
                dm_vr_dup.build_pruned_dataset(
                    {
                        "selected_data": ["Indefinite Streaming"],
                        "streaming": {
                            "Indefinite Streaming": {
                                "virtual_ring_enabled": True,
                                "selected_records": sel_t1_df,
                                "selected_channels": ["0-1-Left (Virtual) #2"],
                            }
                        },
                    }
                )["IndefiniteStreaming"]
            ),
            0,
        )
        # Partial single-channel fixture with unrelated wide channel (0-2 on 0-1 request) -> 0 records
        dm_partial_miss = DataModel()
        dm_partial_miss._json_data = {
            "IndefiniteStreaming": [_const_td_rec(t1, "ZERO_TWO_LEFT", 1.0)]
        }
        self.assertEqual(
            len(
                dm_partial_miss.build_pruned_dataset(
                    {
                        "selected_data": ["Indefinite Streaming"],
                        "streaming": {
                            "Indefinite Streaming": {
                                "virtual_ring_enabled": True,
                                "selected_records": sel_t1_df,
                                "selected_channels": ["0-1-Left (Virtual)"],
                            }
                        },
                    }
                )["IndefiniteStreaming"]
            ),
            0,
        )

        # Multi-file shared-timestamp 3-channel cohorts ([fileA, fileB] vs
        # [fileB, fileA], plus 3-cohort #3 disambiguation and asymmetric upload)
        file_a_vr = {
            "IndefiniteStreaming": [
                _const_td_rec(t1, "ZERO_THREE_LEFT", 10.0),
                _const_td_rec(t1, "ONE_THREE_LEFT", 3.0),
                _const_td_rec(t1, "ZERO_TWO_LEFT", 6.0),
            ]
        }
        file_b_vr = {
            "IndefiniteStreaming": [
                _const_td_rec(t1, "ZERO_THREE_LEFT", 100.0),
                _const_td_rec(t1, "ONE_THREE_LEFT", 30.0),
                _const_td_rec(t1, "ZERO_TWO_LEFT", 60.0),
            ]
        }
        file_c_vr = {
            "IndefiniteStreaming": [
                _const_td_rec(t1, "ZERO_THREE_LEFT", 1000.0),
                _const_td_rec(t1, "ONE_THREE_LEFT", 300.0),
                _const_td_rec(t1, "ZERO_TWO_LEFT", 600.0),
            ]
        }
        dm_abc = DataModel()
        dm_abc.load_and_process_multi(
            [
                json.dumps(file_a_vr).encode("utf-8"),
                json.dumps(file_b_vr).encode("utf-8"),
                json.dumps(file_c_vr).encode("utf-8"),
            ],
            skip_conflict_check=True,
        )
        vr_abc = dm_abc.reconstruct_indefinite_streaming_virtual_rings(
            dm_abc.get_data(
                "Indefinite Streaming",
                selected_records=sel_t1_df,
                outlier_threshold=None,
                bandpass_filter={},
            )
        )
        self.assertAlmostEqual(
            float(vr_abc[0]["0-1-Left (Virtual)"]["TimeDomainData"][0]),
            7.0,
            places=6,
        )
        self.assertAlmostEqual(
            float(vr_abc[0]["0-1-Left (Virtual) #2"]["TimeDomainData"][0]),
            70.0,
            places=6,
        )
        self.assertAlmostEqual(
            float(vr_abc[0]["0-1-Left (Virtual) #3"]["TimeDomainData"][0]),
            700.0,
            places=6,
        )
        for perm_files, exp_pair in (
            ([file_a_vr, file_b_vr], (7.0, 70.0)),
            ([file_b_vr, file_a_vr], (70.0, 7.0)),
        ):
            dm_perm = DataModel()
            dm_perm.load_and_process_multi(
                [json.dumps(pf).encode("utf-8") for pf in perm_files],
                skip_conflict_check=True,
            )
            vr_perm = dm_perm.reconstruct_indefinite_streaming_virtual_rings(
                dm_perm.get_data(
                    "Indefinite Streaming",
                    selected_records=sel_t1_df,
                    outlier_threshold=None,
                    bandpass_filter={},
                )
            )
            all_vr_chs = [k for k in vr_perm[0] if k != "key"]
            self.assertEqual(len(all_vr_chs), 12)
            self.assertAlmostEqual(
                float(vr_perm[0]["0-1-Left (Virtual)"]["TimeDomainData"][0]),
                exp_pair[0],
                places=6,
            )
            self.assertAlmostEqual(
                float(vr_perm[0]["0-1-Left (Virtual) #2"]["TimeDomainData"][0]),
                exp_pair[1],
                places=6,
            )
            all_rids = DataController._collect_pipeline_record_ids(vr_perm)
            self.assertEqual(len(all_rids), 6)
            snap_perm = ClinicalReportExporter.build_snapshot_export_bytes(
                dm_perm,
                {
                    "selected_data": ["Indefinite Streaming"],
                    "streaming": {
                        "Indefinite Streaming": {
                            "virtual_ring_enabled": True,
                            "selected_records": sel_t1_df,
                            "selected_channels": all_vr_chs,
                            "selected_record_ids": all_rids,
                            "selected_channels_for_record_ids": all_vr_chs,
                        }
                    },
                },
            )
            snap_perm_obj = json.loads(snap_perm.decode("utf-8"))
            self.assertEqual(
                len(snap_perm_obj["pruned_dataset"]["IndefiniteStreaming"]), 6
            )
            dm_perm_reloaded = DataModel()
            dm_perm_reloaded.load_and_process_multi([snap_perm])
            vr_perm_reloaded = (
                dm_perm_reloaded.reconstruct_indefinite_streaming_virtual_rings(
                    dm_perm_reloaded.get_data(
                        "Indefinite Streaming",
                        selected_records=sel_t1_df,
                        outlier_threshold=None,
                        bandpass_filter={},
                    )
                )
            )
            self.assertEqual(
                len([k for k in vr_perm_reloaded[0] if k != "key"]), 12
            )
            self.assertAlmostEqual(
                float(
                    vr_perm_reloaded[0]["0-1-Left (Virtual)"]["TimeDomainData"][
                        0
                    ]
                ),
                exp_pair[0],
                places=6,
            )
            self.assertAlmostEqual(
                float(
                    vr_perm_reloaded[0]["0-1-Left (Virtual) #2"][
                        "TimeDomainData"
                    ][0]
                ),
                exp_pair[1],
                places=6,
            )
            pruned_only_dup2 = dm_perm.build_pruned_dataset(
                {
                    "selected_data": ["Indefinite Streaming"],
                    "streaming": {
                        "Indefinite Streaming": {
                            "virtual_ring_enabled": True,
                            "selected_records": sel_t1_df,
                            "selected_channels": ["0-1-Left (Virtual) #2"],
                        }
                    },
                }
            )["IndefiniteStreaming"]
            self.assertEqual(len(pruned_only_dup2), 2)

        # Asymmetric multi-file shared timestamp: fileA has lone 1-3(999.0),
        # fileB has full 3-channel set (10.0, 3.0, 6.0) -> must never pair 10-999
        dm_asym = DataModel()
        dm_asym.load_and_process_multi(
            [
                json.dumps(
                    {
                        "IndefiniteStreaming": [
                            _const_td_rec(t1, "ONE_THREE_LEFT", 999.0)
                        ]
                    }
                ).encode("utf-8"),
                json.dumps(file_a_vr).encode("utf-8"),
            ],
            skip_conflict_check=True,
        )
        vr_asym = dm_asym.reconstruct_indefinite_streaming_virtual_rings(
            dm_asym.get_data(
                "Indefinite Streaming",
                selected_records=sel_t1_df,
                outlier_threshold=None,
                bandpass_filter={},
            )
        )
        self.assertAlmostEqual(
            float(vr_asym[0]["0-1-Left (Virtual)"]["TimeDomainData"][0]),
            7.0,
            places=6,
        )
        pruned_asym = dm_asym.build_pruned_dataset(
            {
                "selected_data": ["Indefinite Streaming"],
                "streaming": {
                    "Indefinite Streaming": {
                        "virtual_ring_enabled": True,
                        "selected_records": sel_t1_df,
                        "selected_channels": ["0-1-Left (Virtual)"],
                    }
                },
            }
        )["IndefiniteStreaming"]
        self.assertEqual(len(pruned_asym), 2)
        self.assertEqual(
            sorted(float(r["TimeDomainData"][0]) for r in pruned_asym),
            [3.0, 10.0],
        )

        # Custom channel key where BaseChannel is not a substring of key (k_pos == -1)
        # plus non-wide channel ("0-1-Left") ignored cleanly by virtual-ring grouping
        vr_custom_k = (
            DataProcessor.reconstruct_indefinite_streaming_virtual_rings(
                [
                    {
                        "key": t1,
                        "CustomWide03": {
                            "BaseChannel": "0-3-Left",
                            "SampleRateInHz": 250.0,
                            "TimeDomainData": [5.0, 5.0],
                        },
                        "CustomWide13": {
                            "BaseChannel": "1-3-Left",
                            "SampleRateInHz": 250.0,
                            "TimeDomainData": [2.0, 2.0],
                        },
                        "NonWide01": {
                            "BaseChannel": "0-1-Left",
                            "SampleRateInHz": 250.0,
                            "TimeDomainData": [1.0, 1.0],
                        },
                    }
                ]
            )
        )
        self.assertAlmostEqual(
            float(vr_custom_k[0]["0-1-Left (Virtual)"]["TimeDomainData"][0]),
            3.0,
            places=6,
        )

        # Verify 2-3 (Virtual), 1-2 (Virtual), raw channel under virtual_ring_enabled,
        # and BrainSense Streaming companion LFP with empty/unfiltered contexts
        self.assertEqual(
            len(
                dm.build_pruned_dataset(
                    {
                        "selected_data": ["Indefinite Streaming"],
                        "streaming": {
                            "Indefinite Streaming": {
                                "virtual_ring_enabled": True,
                                "selected_records": pd.DataFrame(
                                    [{"Recording": 1, "Date Time": t1}]
                                ),
                                "selected_channels": ["2-3-Right (Virtual)"],
                            }
                        },
                    }
                )["IndefiniteStreaming"]
            ),
            2,
        )
        self.assertEqual(
            len(
                dm.build_pruned_dataset(
                    {
                        "selected_data": ["Indefinite Streaming"],
                        "streaming": {
                            "Indefinite Streaming": {
                                "virtual_ring_enabled": True,
                                "selected_records": pd.DataFrame(
                                    [{"Recording": 1, "Date Time": t1}]
                                ),
                                "selected_channels": ["1-2-Left (Virtual)"],
                            }
                        },
                    }
                )["IndefiniteStreaming"]
            ),
            3,
        )
        self.assertEqual(
            len(
                dm.build_pruned_dataset(
                    {
                        "selected_data": ["Indefinite Streaming"],
                        "streaming": {
                            "Indefinite Streaming": {
                                "virtual_ring_enabled": True,
                                "selected_records": pd.DataFrame(
                                    [{"Recording": 1, "Date Time": t1}]
                                ),
                                "selected_channels": ["Rec 1 - 0-3-Left"],
                            }
                        },
                    }
                )["IndefiniteStreaming"]
            ),
            1,
        )
        pruned_unfilt_bs = dm.build_pruned_dataset(
            {"selected_data": ["BrainSense Streaming"], "streaming": {}}
        )
        self.assertEqual(len(pruned_unfilt_bs["BrainSenseLfp"]), 2)
        dm_unpaired = DataModel()
        dm_unpaired._json_data = {
            "BrainSenseTimeDomain": [
                self._make_td_rec(t1, "ZERO_TWO_LEFT", 0.1)
            ],
            "BrainSenseLfp": [
                {"FirstPacketDateTime": t2, "Channel": "ONE_THREE_RIGHT"}
            ],
        }
        pruned_no_pair = dm_unpaired.build_pruned_dataset(
            {
                "selected_data": ["BrainSense Streaming"],
                "streaming": {
                    "BrainSense Streaming": {
                        "selected_channels": ["0-2-Left"],
                    }
                },
            }
        )
        self.assertNotIn("BrainSenseLfp", pruned_no_pair)


class TestF4State01ArchiveProvenanceAndOptInIsolation(unittest.TestCase):
    """F4-STATE-01: Separate read-only archived experimental MCR from live."""

    def test_four_cycle_combined_survey_and_archive_provenance_isolation(
        self,
    ) -> None:
        raw_bytes = _build_synthetic_directional_survey_json()
        mod = "BrainSense Survey"
        kp = f"{mod}_mcr_mcr_"

        sim = UserJourneySimulator()
        sim.upload_files([("patient_a.json", raw_bytes)])
        sim.set_widget("data_summary", [mod])
        sim.set_widget(
            f"{mod}brainsense_additional_info",
            ["Monopolar Review (MCR) & Lead Map"],
        )
        sim.run_step("load_initial")
        sim.set_widget(f"{kp}experimental_extensions", True)
        sim.set_widget(
            f"{kp}method",
            "Behnke-derived normalized ring estimate — Experimental",
        )
        sim.run_step("compute_initial_experimental")

        orig_mcr = copy.deepcopy(
            sim.controller._export_context["precomputed_plot_data"]["mcr"][mod]
        )
        orig_scores = dict(
            orig_mcr["hemispheres"]["Left"]["methods"][
                "behnke_ring_normalized"
            ]["raw_scores"]
        )
        n_expected_raw = len(
            sim.controller._export_context["streaming"][mod]["selected_records"]
        )
        with patch.object(st, "session_state", sim.session_state):
            ui_export = sim.view._collect_exportable_ui_state()
        self.assertFalse(ui_export.get(f"{kp}experimental_extensions", False))
        self.assertNotIn(f"{kp}method", ui_export)

        snap_bytes = sim.model.build_snapshot_export_bytes(
            sim.controller._export_context,
            ui_state=ui_export,
            aggrid_selected_rows=sim.session_state.get(
                "_active_aggrid_selections", {}
            ),
        )

        # Run 4 consecutive reload -> render -> mutate live -> re-export cycles
        cur_bytes = snap_bytes
        for cyc in range(4):
            rel = UserJourneySimulator()
            rel.upload_files([(f"cycle_{cyc}.json", cur_bytes)])
            rel.run_step(f"hydrate_{cyc}")
            rel.run_step(f"render_{cyc}")
            self.assertFalse(
                rel.session_state.get(f"{kp}experimental_extensions", False)
            )
            live_m = rel.controller._export_context["precomputed_plot_data"][
                "mcr"
            ][mod]
            arch_m = rel.controller._export_context["precomputed_plot_data"][
                "archived_mcr"
            ][mod]
            self.assertFalse(live_m.get("archived_experimental_result", False))
            self.assertNotEqual(
                live_m["hemispheres"]["Left"]["method"],
                "behnke_ring_normalized",
            )
            self.assertTrue(arch_m["archived_experimental_result"])
            self.assertEqual(
                arch_m["hemispheres"]["Left"]["methods"][
                    "behnke_ring_normalized"
                ]["raw_scores"],
                orig_scores,
            )
            live_m["hemispheres"]["Left"]["mutated_marker"] = f"cyc_{cyc}"
            detached_arch = rel.controller._get_snapshot_archived_mcr(mod)
            assert detached_arch is not None
            detached_arch["hemispheres"]["Left"]["mutated_via_getter"] = True
            self.assertNotIn(
                "mutated_marker",
                rel.model.snapshot_precomputed["archived_mcr"][mod][
                    "hemispheres"
                ]["Left"],
            )
            self.assertNotIn(
                "mutated_via_getter",
                rel.model.snapshot_precomputed["archived_mcr"][mod][
                    "hemispheres"
                ]["Left"],
            )
            with patch.object(st, "session_state", rel.session_state):
                ui_c = rel.view._collect_exportable_ui_state()
            cur_bytes = rel.model.build_snapshot_export_bytes(
                rel.controller._export_context,
                ui_state=ui_c,
                aggrid_selected_rows=rel.session_state.get(
                    "_active_aggrid_selections", {}
                ),
            )
            parsed_c = json.loads(cur_bytes)
            self.assertEqual(
                len(parsed_c["pruned_dataset"]["LfpMontageTimeDomain"]),
                n_expected_raw,
            )
            self.assertEqual(
                parsed_c["precomputed_plot_data"]["archived_mcr"][mod][
                    "hemispheres"
                ]["Left"]["methods"]["behnke_ring_normalized"]["raw_scores"],
                orig_scores,
            )

        # Standard comparison with experimental_extensions toggle ON must NEVER
        # misclassify comparison as experimental or overwrite archived_mcr!
        rel_cmp_on = UserJourneySimulator()
        rel_cmp_on.upload_files([("cmp_toggle_on.json", cur_bytes)])
        rel_cmp_on.run_step("hydrate_cmp_on")
        rel_cmp_on.set_widget(f"{kp}experimental_extensions", True)
        rel_cmp_on.run_step("render_cmp_with_toggle_on")
        with patch.object(st, "session_state", rel_cmp_on.session_state):
            ui_cmp_on = rel_cmp_on.view._collect_exportable_ui_state()
        snap_cmp_on = rel_cmp_on.model.build_snapshot_export_bytes(
            rel_cmp_on.controller._export_context,
            ui_state=ui_cmp_on,
            aggrid_selected_rows=rel_cmp_on.session_state.get(
                "_active_aggrid_selections", {}
            ),
        )
        rel_after_cmp = UserJourneySimulator()
        rel_after_cmp.upload_files([("after_cmp_on.json", snap_cmp_on)])
        rel_after_cmp.run_step("hydrate_after_cmp_on")
        rel_after_cmp.run_step("render_after_cmp_on")
        self.assertEqual(
            rel_after_cmp.controller._export_context["precomputed_plot_data"][
                "archived_mcr"
            ][mod]["hemispheres"]["Left"]["methods"]["behnke_ring_normalized"][
                "raw_scores"
            ],
            orig_scores,
        )

        # Fresh opt-in recomputes live S_2 without rewriting original archive S_1,
        # and exporting + reloading STILL preserves original read-only archive S_1
        # without stamping S_2 as archived or restoring permission!
        rel_opt = UserJourneySimulator()
        rel_opt.upload_files([("opt_in_reload.json", cur_bytes)])
        rel_opt.run_step("hydrate_opt_in")
        rel_opt.set_widget(f"{kp}experimental_extensions", True)
        rel_opt.set_widget(
            f"{kp}method",
            "Behnke-derived normalized ring estimate — Experimental",
        )
        rel_opt.set_widget(
            f"{kp}feature_mode", "Raw Total Band Power (uncorrected)"
        )
        rel_opt.run_step("recompute_live_raw_beta")
        scores_s2 = dict(
            rel_opt.controller._export_context["precomputed_plot_data"]["mcr"][
                mod
            ]["hemispheres"]["Left"]["methods"]["behnke_ring_normalized"][
                "raw_scores"
            ]
        )
        self.assertNotEqual(scores_s2, orig_scores)
        self.assertFalse(
            rel_opt.controller._export_context["precomputed_plot_data"]["mcr"][
                mod
            ].get("archived_experimental_result", False)
        )
        self.assertEqual(
            rel_opt.controller._export_context["precomputed_plot_data"][
                "archived_mcr"
            ][mod]["hemispheres"]["Left"]["methods"]["behnke_ring_normalized"][
                "raw_scores"
            ],
            orig_scores,
        )
        with patch.object(st, "session_state", rel_opt.session_state):
            ui_s2 = rel_opt.view._collect_exportable_ui_state()
        snap_s2 = rel_opt.model.build_snapshot_export_bytes(
            rel_opt.controller._export_context,
            ui_state=ui_s2,
            aggrid_selected_rows=rel_opt.session_state.get(
                "_active_aggrid_selections", {}
            ),
        )
        parsed_s2 = json.loads(snap_s2)
        self.assertEqual(
            parsed_s2["precomputed_plot_data"]["archived_mcr"][mod][
                "hemispheres"
            ]["Left"]["methods"]["behnke_ring_normalized"]["raw_scores"],
            orig_scores,
        )
        rel_s3 = UserJourneySimulator()
        rel_s3.upload_files([("preserved_a1_s2.json", snap_s2)])
        rel_s3.run_step("hydrate_s3")
        rel_s3.run_step("render_s3")
        self.assertFalse(
            rel_s3.session_state.get(f"{kp}experimental_extensions", False)
        )
        self.assertEqual(
            rel_s3.controller._export_context["precomputed_plot_data"][
                "archived_mcr"
            ][mod]["hemispheres"]["Left"]["methods"]["behnke_ring_normalized"][
                "raw_scores"
            ],
            orig_scores,
        )

        # Also test empty channel selection on reloaded archived snapshot
        rel_s3.set_widget(f"{mod}_channel_selection", [])
        step_no_ch = rel_s3.run_step("render_s3_empty_channels")
        self.assertTrue(
            any(
                "Archived Experimental Result" in str(c)
                for c in step_no_ch.captions
            )
        )

        # Patient A -> Patient B -> Patient A clears experimental permission & archive
        parsed_b = copy.deepcopy(raw_bytes)
        parsed_b.setdefault("PatientInformation", {}).setdefault("Initial", {})[
            "PatientLastName"
        ] = "SYNTH_PATIENT_B"
        patient_b = json.dumps(parsed_b).encode("utf-8")
        rel_opt.upload_files([("patient_b.json", patient_b)])
        rel_opt.run_step("switch_to_patient_b")
        self.assertFalse(
            rel_opt.session_state.get(f"{kp}experimental_extensions", False)
        )
        self.assertNotIn(f"{kp}extension_protocol", rel_opt.session_state)
        self.assertNotIn(
            "archived_mcr",
            rel_opt.controller._export_context.get("precomputed_plot_data", {}),
        )
        rel_opt.set_widget(f"{mod}_channel_selection", [])
        rel_opt.run_step("patient_b_empty_channels_no_archive")
        rel_opt.upload_files([("patient_a_return.json", raw_bytes)])
        rel_opt.run_step("return_to_patient_a")
        self.assertFalse(
            rel_opt.session_state.get(f"{kp}experimental_extensions", False)
        )
        self.assertNotIn(
            "archived_mcr",
            rel_opt.controller._export_context.get("precomputed_plot_data", {}),
        )

    def test_raw_inputs_absent_readonly_view_emr_and_snapshot_fallbacks(
        self,
    ) -> None:
        arch_payload = {
            "schema_version": "2.0",
            "params": {
                "method": "behnke_ring_normalized",
                "feature_mode": "raw_beta",
                "experimental_extensions_enabled": True,
            },
            "hemispheres": {
                "Left": {
                    "method": "behnke_ring_normalized",
                    "active_single_method": "behnke_ring_normalized",
                    "experimental_extensions_enabled": True,
                    "methods": {
                        "behnke_ring_normalized": {
                            "status": "available",
                            "protocol_id": (
                                "commonsense_behnke_derived_ring3_normalized_v1"
                            ),
                            "contact_scope": "ring_4",
                            "unique_top_contact": "2",
                            "raw_scores": {
                                "0": 0.1,
                                "1": 0.2,
                                "2": 0.5,
                                "3": 0.3,
                            },
                        }
                    },
                },
                "Right": {
                    "method": "behnke_ring_normalized",
                    "methods": {
                        "behnke_ring_normalized": {
                            "status": "unavailable",
                            "reason_codes": ["insufficient_pairs"],
                        }
                    },
                },
            },
        }
        snap_dict = {
            "_dbs_app_snapshot_meta": {
                "format": "commonsense_app_snapshot",
                "version": "1.0",
                "exported_utc": "2026-02-01T10:00:00Z",
                "selected_modalities": ["BrainSense Survey"],
            },
            "ui_state": {
                "data_summary": ["BrainSense Survey"],
                "_lfp_adbs_res_last_scope_sig": ["stale", "sig"],
                "BrainSense Survey_mcr_mcr_experimental_extensions": True,
                "BrainSense Survey_mcr_mcr_extension_protocol": (
                    "commonsense_behnke_derived_ring3_normalized_v1"
                ),
                "BrainSense Survey_mcr_mcr_method": "behnke_ring_normalized",
            },
            "aggrid_selected_rows": {},
            "precomputed_plot_data": {
                "archived_mcr": {"BadMod": "not_dict"},
                "mcr": {
                    "BadSub": "not_dict",
                    "OtherMod": {
                        "archived_experimental_result": True,
                        "hemispheres": {"BadHemi": "not_dict"},
                    },
                },
                "BrainSense Survey": {"mcr_data": copy.deepcopy(arch_payload)},
            },
            "pruned_dataset": {
                **_lead_raw_json(left_model="3389"),
                "LfpMontageTimeDomain": [],
            },
        }
        snap_raw = json.dumps(snap_dict).encode("utf-8")
        sim = UserJourneySimulator()
        sim.upload_files([("no_raw_inputs.json", snap_raw)])
        step = sim.run_step("render_without_raw_inputs")
        self.assertFalse(
            sim.session_state.get(
                "BrainSense Survey_mcr_mcr_experimental_extensions", False
            )
        )
        self.assertNotIn("BrainSense Survey_mcr_mcr_method", sim.session_state)
        self.assertNotIn("_lfp_adbs_res_last_scope_sig", sim.session_state)
        self.assertTrue(
            any(
                "Raw time-domain inputs" in str(alert_item)
                for alert_item in step.alerts.get("info", [])
            )
        )

        # Re-exporting when MCR subpanel did not run still preserves archived_mcr
        re_blob = sim.model.build_snapshot_export_bytes(
            {
                "selected_data": ["BrainSense Survey"],
                "precomputed_plot_data": {},
            },
            ui_state={},
        )
        re_parsed = json.loads(re_blob)
        self.assertIn("archived_mcr", re_parsed["precomputed_plot_data"])

        # Re-exporting when active mcr also carries the archived experimental payload
        # and re-hydrating returns a detached copy of archived_map[mod_name] (model.py:504-505)
        re_blob_with_mcr = sim.model.build_snapshot_export_bytes(
            {
                "selected_data": ["BrainSense Survey"],
                "precomputed_plot_data": {
                    "mcr": copy.deepcopy(
                        sim.model.snapshot_precomputed.get("archived_mcr", {})
                    )
                },
            },
            ui_state={},
        )
        dm_re_no_raw = DataModel()
        dm_re_no_raw.load_and_process_data(
            re_blob_with_mcr, file_name="re_no_raw_with_mcr.json"
        )
        hydrated_arch_mcr = dm_re_no_raw.snapshot_precomputed["mcr"][
            "BrainSense Survey"
        ]
        self.assertTrue(hydrated_arch_mcr.get("archived_experimental_result"))
        self.assertEqual(
            hydrated_arch_mcr["hemispheres"]["Left"]["methods"][
                "behnke_ring_normalized"
            ]["raw_scores"],
            arch_payload["hemispheres"]["Left"]["methods"][
                "behnke_ring_normalized"
            ]["raw_scores"],
        )

        # Snapshot export edge branches when snapshot_precomputed is non-dict or non-archived
        dm_snap_edge = DataModel()
        dm_snap_edge._json_data = _lead_raw_json(left_model="3389")
        dm_snap_edge._is_snapshot_mode = True
        dm_snap_edge._snapshot_precomputed = "bad"  # type: ignore[assignment]
        dm_snap_edge.build_snapshot_export_bytes(
            {"selected_data": [], "precomputed_plot_data": {}}, ui_state={}
        )
        dm_snap_edge._snapshot_precomputed = {
            "archived_mcr": {
                "Bad": "not_dict",
                "NonArch": {"archived_experimental_result": False},
            },
            "mcr": None,
        }
        dm_snap_edge.build_snapshot_export_bytes(
            {"selected_data": [], "precomputed_plot_data": {}}, ui_state={}
        )

        # Standalone HTML report + EMR note + clinical summary archived provenance
        live_std_mcr = {
            "schema_version": "2.0",
            "params": {"method": "comparison", "feature_mode": "raw_beta"},
            "hemispheres": {
                "Left": {
                    "method": "comparison",
                    "contact_scope": "ring_4",
                    "lead_model": "3389",
                    "protocol_id": "ring_survey",
                    "agreement": {
                        "presentation_label": "2/2 available methods agree"
                    },
                    "methods": {
                        "strelow_ring": {
                            "status": "available",
                            "unique_top_contact": "2",
                        }
                    },
                }
            },
        }
        arch_tie = copy.deepcopy(arch_payload)
        arch_tie["archived_experimental_result"] = True
        arch_tie["hemispheres"]["Left"]["methods"]["behnke_ring_normalized"][
            "unique_top_contact"
        ] = None
        arch_tie["hemispheres"]["Left"]["methods"]["behnke_ring_normalized"][
            "top_contacts"
        ] = ["1", "2"]
        arch_edge = {
            "archived_experimental_result": True,
            "hemispheres": {
                "Left": "not_dict",
                "Right": {"methods": {"behnke_ring_normalized": "not_dict"}},
            },
        }
        prev_lang_s = get_ui_lang()
        try:
            for lang_c in ("en", "de", "zh"):
                set_ui_lang(lang_c)
                note_tie = ClinicalReportExporter.generate_emr_clinical_note(
                    sim.model,
                    {
                        "selected_data": ["BrainSense Survey"],
                        "precomputed_plot_data": {
                            "mcr": {
                                "Bad": "not_dict",
                                "ArchInMcr": copy.deepcopy(arch_tie),
                            },
                            "BrainSense Survey": {
                                "mcr_data": copy.deepcopy(arch_tie)
                            },
                            "archived_mcr": {
                                "BrainSense Survey": arch_tie,
                                "Edge": arch_edge,
                                "BadVal": "not_dict",
                            },
                        },
                    },
                    ui_state={},
                    lang=lang_c,
                )
                self.assertIn("1, 2", note_tie)
                self.assertIn("insufficient_pairs", note_tie)

                # Fallback scan over precomp[mod]['mcr_data'] with live standard MCR
                note_live_plus_arch = (
                    ClinicalReportExporter.generate_emr_clinical_note(
                        sim.model,
                        {
                            "selected_data": ["BrainSense Survey"],
                            "precomputed_plot_data": {
                                "BadScalar": 123,
                                "BrainSense Survey": {"mcr_data": live_std_mcr},
                                "archived_mcr": {
                                    "BrainSense Survey": copy.deepcopy(
                                        arch_payload
                                    )
                                },
                            },
                        },
                        ui_state={},
                        lang=lang_c,
                    )
                )
                self.assertIn("strelow_ring: 2", note_live_plus_arch)

                html_arch = (
                    ClinicalReportExporter.generate_readonly_html_report(
                        model=sim.model,
                        export_context={
                            "selected_data": ["BrainSense Survey"],
                            "streaming": {"BrainSense Survey": {}},
                            "precomputed_plot_data": {
                                "BrainSense Survey": {"mcr_data": live_std_mcr},
                                "archived_mcr": {
                                    "BrainSense Survey": copy.deepcopy(arch_tie)
                                },
                            },
                        },
                        ui_state={},
                    ).decode("utf-8")
                )
                self.assertTrue(
                    "Archived experimental method extension" in html_arch
                    or "Archivierte experimentelle Methodenerweiterung"
                    in html_arch
                    or "归档实验性方法扩展" in html_arch
                )

            # HTML report when live MCR is active experimental (no duplicate badge)
            # and when archived_mcr is None
            set_ui_lang("en")
            html_live_exp = (
                ClinicalReportExporter.generate_readonly_html_report(
                    model=sim.model,
                    export_context={
                        "selected_data": ["BrainSense Survey"],
                        "streaming": {"BrainSense Survey": {}},
                        "precomputed_plot_data": {
                            "BrainSense Survey": {
                                "mcr_data": copy.deepcopy(arch_payload)
                            },
                            "archived_mcr": {
                                "BrainSense Survey": copy.deepcopy(arch_tie)
                            },
                        },
                    },
                    ui_state={},
                ).decode("utf-8")
            )
            self.assertIn("Experimental method extensions", html_live_exp)
            self.assertNotIn(
                "Archived experimental method extension", html_live_exp
            )
            ClinicalReportExporter.generate_readonly_html_report(
                model=sim.model,
                export_context={
                    "selected_data": ["BrainSense Survey"],
                    "streaming": {"BrainSense Survey": {}},
                    "precomputed_plot_data": {
                        "BrainSense Survey": {"mcr_data": live_std_mcr},
                        "archived_mcr": None,
                    },
                },
                ui_state={},
            )
        finally:
            set_ui_lang(prev_lang_s)

        # Direct coverage of generate_clinical_emr_note_summary archived & live paths
        arch_marked = copy.deepcopy(arch_payload)
        arch_marked["archived_experimental_result"] = True
        sum_arch_only = DataProcessor.generate_clinical_emr_note_summary(
            sim.model,
            {
                "precomputed_plot_data": {
                    "Bad": "not_dict",
                    "BrainSense Survey": {
                        "archived_mcr_data": copy.deepcopy(arch_marked),
                        "mcr_data": copy.deepcopy(arch_tie),
                    },
                    "mcr": {
                        "BadM": "not_dict",
                        "ArchM": copy.deepcopy(arch_marked),
                    },
                    "archived_mcr": {
                        "Edge": arch_edge,
                        "BadA": "not_dict",
                    },
                }
            },
            ui_state={},
        )["emr_plain_text"]
        self.assertIn(
            "Archived snapshot experimental ring-level", sum_arch_only
        )
        self.assertIn("highest estimate=2", sum_arch_only)
        self.assertIn("tied(1/2)", sum_arch_only)
        self.assertIn("unavailable(insufficient_pairs)", sum_arch_only)

        # Historical v0 protocol_id, missing protocol_id ('—'), and flat legacy
        # h_arch (raw_scores without nested methods['behnke_ring_normalized'])
        flat_v0_arch = {
            "archived_experimental_result": True,
            "hemispheres": {
                "Left": {
                    "protocol_id": "commonsense_behnke_derived_ring3_normalized_v0",
                    "unique_top_contact": "1",
                    "raw_scores": {"0": 0.1, "1": 0.9, "2": 0.4, "3": 0.2},
                },
                "Right": {
                    "raw_scores": {"0": 0.0, "1": 0.0, "2": 0.0, "3": 0.0},
                },
            },
        }
        sum_flat_v0 = DataProcessor.generate_clinical_emr_note_summary(
            DataModel(),
            {
                "precomputed_plot_data": {
                    "archived_mcr": {"BrainSense Survey": flat_v0_arch}
                }
            },
            ui_state={},
        )["emr_plain_text"]
        self.assertIn(
            "commonsense_behnke_derived_ring3_normalized_v0", sum_flat_v0
        )
        self.assertIn("highest estimate=1", sum_flat_v0)
        self.assertIn("; —;", sum_flat_v0)
        note_flat_v0 = ClinicalReportExporter.generate_emr_clinical_note(
            DataModel(),
            {
                "precomputed_plot_data": {
                    "archived_mcr": {"BrainSense Survey": flat_v0_arch}
                }
            },
            ui_state={},
            lang="en",
        )
        self.assertIn(
            "commonsense_behnke_derived_ring3_normalized_v0", note_flat_v0
        )
        self.assertIn("; —;", note_flat_v0)
        sum_live_both = DataProcessor.generate_clinical_emr_note_summary(
            DataModel(),
            {
                "precomputed_plot_data": {
                    "ModA": {"mcr_data": live_std_mcr},
                    "ModB": {"mcr_data": copy.deepcopy(live_std_mcr)},
                    "mcr": {
                        "ModA": live_std_mcr,
                        "ModB": copy.deepcopy(live_std_mcr),
                    },
                }
            },
            ui_state={},
        )["emr_plain_text"]
        self.assertIn("strelow_ring=2", sum_live_both)
        sum_mcr_slot = DataProcessor.generate_clinical_emr_note_summary(
            DataModel(),
            {"precomputed_plot_data": {"mcr": {"ModA": live_std_mcr}}},
            ui_state={},
        )["emr_plain_text"]
        self.assertIn("strelow_ring=2", sum_mcr_slot)

        dv = DataView()
        caps_legacy: list[str] = []
        with (
            patch.object(st, "session_state", {}),
            patch.object(
                st,
                "caption",
                side_effect=lambda txt, **_: caps_legacy.append(str(txt)),
            ),
        ):
            dv.display_archived_experimental_mcr_readonly({})
            dv.display_archived_experimental_mcr_readonly(
                {
                    "hemispheres": {
                        "Bad": "not_dict",
                        "CustomSide": {"raw_scores": {"flag": True, "0": 0.25}},
                    }
                },
                raw_inputs_absent=False,
            )
            dv.display_monopolar_review_ranking(
                {"hemispheres": {}},
                key_prefix="direct_arch_test",
                archived_experimental_mcr=arch_payload,
            )
            dv.display_monopolar_review_ranking(
                {"archived_experimental_result": True, "hemispheres": {}},
                key_prefix="direct_arch_self_test",
                archived_experimental_mcr=None,
            )
        self.assertTrue(
            any(
                "Protocol `—` · Scope `—` · Feature `—`" in c
                for c in caps_legacy
            )
        )
        with patch.object(
            st,
            "session_state",
            {
                123: "non_str_key",
                "x_mcr_extension_protocol": "v1",
                "x_mcr_experimental_extensions": True,
                "x_mcr_method": "behnke_ring_normalized",
                "y_mcr_method": "behnke",
            },
        ):
            DataController._clear_mcr_experimental_session_keys()
        ctrl = DataController(DataModel(), DataView())
        self.assertIsNone(ctrl._get_snapshot_archived_mcr("BrainSense Survey"))
        ctrl._model._is_snapshot_mode = True
        ctrl._model._snapshot_precomputed = "not_a_dict"  # type: ignore[assignment]
        self.assertIsNone(ctrl._get_snapshot_archived_mcr("BrainSense Survey"))
        ctrl._model._snapshot_precomputed = {
            "archived_mcr": {
                "BrainSense Survey": {
                    "archived_experimental_result": True,
                    "hemispheres": {},
                }
            }
        }
        self.assertIsNone(
            ctrl._get_snapshot_archived_mcr("LFP Montage Time Domain")
        )
        ctrl._model._snapshot_precomputed = {
            "BrainSense Survey": {
                "archived_mcr_data": {
                    "archived_experimental_result": True,
                    "hemispheres": {},
                }
            }
        }
        self.assertIsNotNone(
            ctrl._get_snapshot_archived_mcr("BrainSense Survey")
        )
        ctrl._model._snapshot_precomputed = {
            "mcr": {
                "BrainSense Survey": {
                    "archived_experimental_result": True,
                    "hemispheres": {},
                }
            }
        }
        self.assertIsNotNone(
            ctrl._get_snapshot_archived_mcr("BrainSense Survey")
        )
        ctrl._model._snapshot_precomputed = {"mcr": {}}
        self.assertIsNone(ctrl._get_snapshot_archived_mcr("BrainSense Survey"))


class TestF4Ui01MullerAxisMetadataValidation(unittest.TestCase):
    """F4-UI-01: Fail-closed Muller 4x4 axis-label metadata validation."""

    def test_row_and_col_label_matrix_missing_vs_malformed_en_de_zh(
        self,
    ) -> None:
        prev_lang = get_ui_lang()
        try:
            h_missing = _muller_ring_hemisphere()
            h_missing["methods"]["muller_ring"]["pattern_matrices"].pop(
                "row_labels", None
            )
            h_missing["methods"]["muller_ring"]["pattern_matrices"].pop(
                "col_labels", None
            )
            fig_def = DataView._build_mcr_muller_procedure_figure(h_missing)
            self.assertEqual(len(fig_def.data), 4)
            self.assertEqual(
                list(fig_def.data[0].y),
                ["Ring 0", "Ring 1", "Ring 2", "Ring 3"],
            )
            self.assertEqual(
                list(fig_def.data[0].x),
                ["Ring 3", "Ring 2", "Ring 1", "Ring 0"],
            )

            h_zero = _muller_ring_hemisphere()
            pm_zero = h_zero["methods"]["muller_ring"]["pattern_matrices"]
            pm_zero["row_labels"] = ["0", "1", "2", "3"]
            pm_zero["col_labels"] = ["3", "2", "1", "0"]
            for stg_k in (
                "arr_4x4",
                "arr3_row_col_4x4",
                "arr4_diag_4x4",
                "arr_tot_4x4",
            ):
                pm_zero[stg_k] = (
                    [[0.0] * 4 for _ in range(4)]
                    if stg_k == "arr_4x4"
                    else np.zeros((4, 4), dtype=float)
                )
            fig_zero = DataView._build_mcr_muller_procedure_figure(h_zero)
            self.assertEqual(len(fig_zero.data), 4)
            self.assertEqual(
                sum(np.asarray(t.z).size for t in fig_zero.data), 64
            )

            # Non-mapping h_data, methods, or muller_ring fail closed safely
            for non_map_h in (
                None,
                {"methods": "bad"},
                {"methods": {"muller_ring": "bad"}},
            ):
                fig_nm = DataView._build_mcr_muller_procedure_figure(
                    non_map_h  # type: ignore[arg-type]
                )
                self.assertEqual(len(fig_nm.data), 0)

            malformed_cases: list[Any] = [
                None,
                7,
                3.0,
                True,
                "0123",
                b"0123",
                {"0": 1, "1": 2, "2": 3, "3": 4},
                [0, 1, 2, 3],
                ["Ring 0", "Ring 1", "Ring 2", "Ring 3"],
                ["0", "1", "2"],
                ["0", "1", "2", "3", "4"],
                ["0", True, "2", "3"],
                [b"0", "1", "2", "3"],
                ["0", 1.5, "2", "3"],
                ["0", "   ", "2", "3"],
                ["0", "0", "2", "3"],
            ]
            for lang in ("en", "de", "zh"):
                set_ui_lang(lang)
                expected_msg = tr_text("Muller pattern matrices unavailable")
                for field_name in ("row_labels", "col_labels"):
                    for bad_val in malformed_cases:
                        h_bad = _muller_ring_hemisphere()
                        h_bad["methods"]["muller_ring"]["pattern_matrices"][
                            field_name
                        ] = copy.deepcopy(bad_val)
                        before_snap = _plain(h_bad)
                        fig_bad = DataView._build_mcr_muller_procedure_figure(
                            h_bad
                        )
                        n_cells = sum(
                            np.asarray(t.z).size
                            for t in fig_bad.data
                            if getattr(t, "type", None) == "heatmap"
                        )
                        self.assertEqual(
                            n_cells, 0, msg=f"{lang}/{field_name}/{bad_val!r}"
                        )
                        self.assertEqual(
                            fig_bad.layout.annotations[0].text, expected_msg
                        )
                        self.assertEqual(_plain(h_bad), before_snap)
                for bad_mat in (
                    None,
                    np.ones((3, 3), dtype=float),
                    np.ones((4, 4), dtype=bool),
                    [[True] * 4 for _ in range(4)],
                    [["1"] * 4 for _ in range(4)],
                    np.full((4, 4), np.nan, dtype=float),
                    np.full((4, 4), np.inf, dtype=float),
                    "not_numeric_matrix",
                ):
                    h_m = _muller_ring_hemisphere()
                    h_m["methods"]["muller_ring"]["pattern_matrices"][
                        "arr_4x4"
                    ] = bad_mat
                    fig_m = DataView._build_mcr_muller_procedure_figure(h_m)
                    self.assertEqual(
                        sum(
                            np.asarray(t.z).size
                            for t in fig_m.data
                            if getattr(t, "type", None) == "heatmap"
                        ),
                        0,
                    )
                    self.assertEqual(
                        fig_m.layout.annotations[0].text, expected_msg
                    )
        finally:
            set_ui_lang(prev_lang)


class TestF4I18n01Step2ProjectionAndCategoryPurity(unittest.TestCase):
    """F4-I18N-01: Step 2 heatmap ticktext localization & purity audit."""

    def test_step2_projection_ring_seg_oct_roundtrip_and_purity_gate(
        self,
    ) -> None:
        prev_lang = get_ui_lang()
        try:
            ring_h = _muller_ring_hemisphere()
            seg_rec = _synth_bipolar_record(
                {
                    p: {"tones": [(20.0, float(i + 2))]}
                    for i, p in enumerate(
                        (
                            "1A-1B",
                            "1A-1C",
                            "1B-1C",
                            "2A-2B",
                            "2A-2C",
                            "2B-2C",
                            "1A-2A",
                            "1B-2B",
                            "1C-2C",
                        )
                    )
                },
                duration_sec=8.0,
            )
            seg_h = DataProcessor.prepare_monopolar_review_ranking(
                [seg_rec],
                params={"method": "behnke", "feature_mode": "raw_beta"},
                raw_json=_lead_raw_json(left_model="B33005"),
            )["hemispheres"]["Left"]

            oct_h = {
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
                "weight_pairs": ["0-1A", "1A-1B", "2B-2C", "2C-3"],
                "weight_matrix": np.full((8, 4), 0.25, dtype=float).tolist(),
                "contrib_matrix": np.full((8, 4), 1.25, dtype=float).tolist(),
            }

            for scope_name, h_obj in (
                ("ring4", ring_h),
                ("seg6", seg_h),
                ("oct8", oct_h),
            ):
                set_ui_lang("en")
                fig = DataView._build_mcr_step2_weight_matrix_figure(h_obj)
                orig_y = [list(t.y) for t in fig.data]
                orig_x = [list(t.x) for t in fig.data]
                orig_z = [np.asarray(t.z).copy() for t in fig.data]
                for lang in ("en", "de", "zh", "en", "de", "en"):
                    set_ui_lang(lang)
                    localize_plotly_figure(fig)
                    for idx_t, tr_obj in enumerate(fig.data):
                        self.assertEqual(list(tr_obj.y), orig_y[idx_t])
                        self.assertEqual(list(tr_obj.x), orig_x[idx_t])
                        np.testing.assert_array_equal(
                            np.asarray(tr_obj.z), orig_z[idx_t]
                        )
                        y_ax = getattr(
                            fig.layout,
                            "yaxis" if idx_t == 0 else f"yaxis{idx_t + 1}",
                        )
                        expected_ticks = [tr_text(lbl) for lbl in orig_y[idx_t]]
                        self.assertEqual(
                            list(y_ax.ticktext or ()),
                            expected_ticks,
                            msg=f"{scope_name}/{lang}/col{idx_t + 1}",
                        )
                    if lang == "de":
                        self.assertIn(
                            "Effektives Gewicht", fig.data[0].hovertemplate
                        )
                    elif lang == "zh":
                        self.assertIn("有效权重", fig.data[0].hovertemplate)

            fig_empty = DataView._build_mcr_step2_weight_matrix_figure(
                {"weight_contacts": [], "weight_pairs": [], "weight_matrix": []}
            )
            self.assertEqual(len(fig_empty.data), 0)

            fig_bars = DataView._build_mcr_step1b_bar_figure(ring_h)
            self.assertEqual(
                list(fig_bars.layout.xaxis.ticktext),
                [b["display_pair"] for b in ring_h["bipolar_channels"]],
            )
            fig_bars_empty = DataView._build_mcr_step1b_bar_figure(
                {"bipolar_channels": []}
            )
            self.assertIsNone(fig_bars_empty.layout.xaxis.ticktext)

            # Verify Impedance pair matrix heatmap sets explicit ticktext
            imp_sim = UserJourneySimulator()
            imp_raw = _lead_raw_json(left_model="B33005", right_model="3389")
            imp_raw["Impedance"] = [
                {
                    "ImpedanceStatus": "ImpedanceStatusDef.OK",
                    "Hemisphere": [
                        {
                            "Hemisphere": "HemisphereLocationDef.Left",
                            "SessionImpedance": {
                                "Monopolar": [
                                    {
                                        "Electrode1": "Case",
                                        "Electrode2": "Sensight_0",
                                        "ResultValue": 1200,
                                    },
                                    {
                                        "Electrode1": "Case",
                                        "Electrode2": "Sensight_1A",
                                        "ResultValue": 1450,
                                    },
                                ],
                                "Bipolar": [
                                    {
                                        "Electrode1": "Sensight_0",
                                        "Electrode2": "Sensight_1A",
                                        "ResultValue": 1950,
                                    }
                                ],
                            },
                        }
                    ],
                }
            ]
            imp_sim.upload_files(
                [("imp.json", json.dumps(imp_raw).encode("utf-8"))]
            )
            imp_sim.session_state["data_summary"] = ["Impedance"]
            set_ui_lang("zh")
            imp_step = imp_sim.run_step("render_impedance_zh")
            imp_figs = [
                p["fig"]
                for p in imp_step.plotly_charts
                if p.get("key") == "impedance_heatmap"
                or "阻抗" in str(getattr(p["fig"].layout.title, "text", ""))
                or "Impedance"
                in str(getattr(p["fig"].layout.title, "text", ""))
            ]
            self.assertTrue(len(imp_figs) >= 1)
            for imp_f in imp_figs:
                self.assertIsNotNone(imp_f.layout.xaxis.ticktext)
                self.assertIsNotNone(imp_f.layout.yaxis.ticktext)
                imp_ext = _extract_fig_dict_strings(imp_f.to_dict())
                self.assertFalse(
                    any(k == "plotly.trace.y_category" for k, _ in imp_ext)
                )

            raw_unloc = go.Figure(
                data=[
                    go.Heatmap(
                        z=[[1.0]],
                        x=["2026-01-15T10:00:00Z"],
                        y=np.array(["Contact 0"], dtype=object),
                    )
                ]
            )
            extracted_unloc = _extract_fig_dict_strings(raw_unloc.to_dict())
            self.assertIn(
                ("plotly.trace.y_category", "Contact 0"), extracted_unloc
            )
            self.assertFalse(
                any("2026-01-15" in txt for _, txt in extracted_unloc)
            )
            # Empty ticktext or non-array tickmode must NOT mask raw trace.y!
            masked_empty_tt = _extract_fig_dict_strings(
                {
                    "layout": {"yaxis": {"ticktext": []}},
                    "data": [{"type": "heatmap", "y": ["Contact 0"]}],
                }
            )
            self.assertIn(
                ("plotly.trace.y_category", "Contact 0"), masked_empty_tt
            )
            masked_linear_tm = _extract_fig_dict_strings(
                {
                    "layout": {
                        "yaxis": {
                            "tickmode": "linear",
                            "ticktext": np.array(["触点 0"], dtype=object),
                        }
                    },
                    "data": [{"type": "heatmap", "y": ["Contact 0"]}],
                }
            )
            self.assertIn(
                ("plotly.trace.y_category", "Contact 0"), masked_linear_tm
            )
            # Missing tickvals or partial tickvals must NOT mask uncovered trace.y!
            missing_tv = _extract_fig_dict_strings(
                {
                    "layout": {
                        "yaxis": {
                            "tickmode": "array",
                            "ticktext": ["触点 0", "触点 1"],
                        }
                    },
                    "data": [
                        {
                            "type": "heatmap",
                            "y": ["Contact 0", "Contact 1"],
                        }
                    ],
                }
            )
            self.assertIn(("plotly.trace.y_category", "Contact 0"), missing_tv)
            partial_tv = _extract_fig_dict_strings(
                {
                    "layout": {
                        "yaxis": {
                            "tickmode": "array",
                            "tickvals": ["Contact 0"],
                            "ticktext": ["触点 0"],
                        }
                    },
                    "data": [
                        {
                            "type": "heatmap",
                            "y": ["Contact 0", "Contact 1"],
                        }
                    ],
                }
            )
            self.assertNotIn(
                ("plotly.trace.y_category", "Contact 0"), partial_tv
            )
            self.assertIn(("plotly.trace.y_category", "Contact 1"), partial_tv)
            set_ui_lang("zh")
            loc_fig = DataView._build_mcr_step2_weight_matrix_figure(ring_h)
            localize_plotly_figure(loc_fig)
            extracted_loc = _extract_fig_dict_strings(loc_fig.to_dict())
            self.assertIn(("plotly.yaxis.ticktext", "触点 0"), extracted_loc)
            self.assertNotIn(
                ("plotly.trace.y_category", "Contact 0"), extracted_loc
            )
        finally:
            set_ui_lang(prev_lang)


class TestRound4AdversarialBoundaryGuards(unittest.TestCase):
    """Round-4 cross-boundary regressions (R3-1..R3-5)."""

    def test_r3_1_three_slot_quarantine_and_unfiltered_mcr_extraction(
        self,
    ) -> None:
        raw_rec = {
            "FirstPacketDateTime": "2026-01-01T10:00:00.000Z",
            "Channel": "ZERO_ONE_LEFT",
            "SampleRateInHz": 250.0,
            "TimeDomainData": (
                3.0 * np.sin(2.0 * np.pi * 20.0 * np.arange(1000) / 250.0)
            ).tolist(),
        }
        raw_rec_12 = {
            **raw_rec,
            "Channel": "ONE_TWO_LEFT",
            "TimeDomainData": (
                6.0 * np.sin(2.0 * np.pi * 20.0 * np.arange(1000) / 250.0)
            ).tolist(),
        }
        raw_rec_23 = {
            **raw_rec,
            "Channel": "TWO_THREE_LEFT",
            "TimeDomainData": (
                9.0 * np.sin(2.0 * np.pi * 20.0 * np.arange(1000) / 250.0)
            ).tolist(),
        }
        exp_leaf = {
            "schema_version": "2.0",
            "algorithm_version": "2.0",
            "method": "behnke_ring_normalized",
            "experimental_extensions_enabled": True,
            "params": {
                "method": "behnke_ring_normalized",
                "experimental_extensions_enabled": True,
                "selected_extension_protocol_id": (
                    "commonsense_behnke_derived_ring3_normalized_v1"
                ),
            },
            "hemispheres": {
                "Left": {
                    "method": "behnke_ring_normalized",
                    "active_single_method": "behnke_ring_normalized",
                    "experimental_extensions_enabled": True,
                    "protocol_id": (
                        "commonsense_behnke_derived_ring3_normalized_v1"
                    ),
                    "methods": {
                        "behnke_ring_normalized": {
                            "status": "available",
                            "protocol_id": (
                                "commonsense_behnke_derived_ring3_normalized_v1"
                            ),
                            "unique_top_contact": "2",
                            "top_contacts": ["2"],
                            "raw_scores": {
                                "0": 1.0,
                                "1": 4.0,
                                "2": 9.0,
                                "3": 6.0,
                            },
                        }
                    },
                }
            },
        }
        for has_raw in (True, False):
            for mcr_first in (True, False):
                pre_blk: dict[str, Any] = {}
                if mcr_first:
                    pre_blk["mcr"] = {
                        "BrainSense Survey": copy.deepcopy(exp_leaf)
                    }
                pre_blk["BrainSense Survey"] = {
                    "mcr_data": copy.deepcopy(exp_leaf),
                    "mcr_ranking": copy.deepcopy(exp_leaf),
                }
                if not mcr_first:
                    pre_blk["mcr"] = {
                        "BrainSense Survey": copy.deepcopy(exp_leaf)
                    }
                snap_obj = {
                    "_dbs_app_snapshot_meta": {
                        "format": "commonsense_app_snapshot",
                        "version": "1.1",
                        "exported_modalities": ["BrainSense Survey"],
                    },
                    "ui_state": {},
                    "aggrid_selected_rows": {},
                    "precomputed_plot_data": pre_blk,
                    "pruned_dataset": {
                        **_lead_raw_json(left_model="3389"),
                        "LfpMontageTimeDomain": (
                            [raw_rec, raw_rec_12, raw_rec_23] if has_raw else []
                        ),
                    },
                }
                dm = DataModel()
                dm.load_and_process_data(
                    json.dumps(snap_obj).encode("utf-8"),
                    file_name=f"s1_{has_raw}_{mcr_first}.json",
                )
                sp = dm.snapshot_precomputed
                for slot_obj in (
                    sp["BrainSense Survey"]["mcr_data"],
                    sp["BrainSense Survey"]["mcr_ranking"],
                    sp["mcr"]["BrainSense Survey"],
                    sp["archived_mcr"]["BrainSense Survey"],
                ):
                    self.assertTrue(
                        slot_obj.get("archived_experimental_result")
                    )
                    self.assertFalse(
                        slot_obj["params"]["experimental_extensions_enabled"]
                    )
                    self.assertTrue(
                        slot_obj["params"]["archived_experimental_result"]
                    )

                ctx_direct = {
                    "selected_data": ["BrainSense Survey"],
                    "section_filter_states": {},
                    "precomputed_plot_data": copy.deepcopy(sp),
                }
                emr_sum = DataProcessor.generate_clinical_emr_note_summary(
                    model=dm, export_context=ctx_direct
                )
                self.assertNotIn(
                    "Experimental ring-level estimate [",
                    emr_sum["emr_plain_text"],
                )
                self.assertIn(
                    "Archived snapshot experimental ring-level estimate",
                    emr_sum["emr_plain_text"],
                )
                if has_raw:
                    self.assertIn(
                        "Method agreement =", emr_sum["emr_plain_text"]
                    )

                emr_note = ClinicalReportExporter.generate_emr_clinical_note(
                    dm, ctx_direct, "", lang="en"
                )
                self.assertIn("Archived snapshot", emr_note)
                self.assertNotIn(
                    "(Behnke-derived normalized ring estimate — Experimental;",
                    emr_note,
                )
                if has_raw:
                    self.assertIn("Method agreement:", emr_note)

                badges = (
                    ClinicalReportExporter.build_section_readonly_config_badges(
                        "BrainSense Survey", ctx_direct
                    )
                )
                badge_keys = [b[0] for b in badges]
                self.assertIn(
                    "Archived experimental method extension", badge_keys
                )
                self.assertNotIn("Experimental method extensions", badge_keys)

        # Real v1.0 legacy MCR upgrade via extract_unfiltered_mcr_timedomain_records
        dm_leg = DataModel()
        dm_leg._json_data = {
            **_lead_raw_json(left_model="3389"),
            "LfpMontageTimeDomain": [
                raw_rec,
                raw_rec_12,
                raw_rec_23,
            ],
        }
        dm_leg._snapshot_precomputed = {
            "mcr": {
                "BrainSense Survey": {
                    "schema_version": "1.0",
                    "hemispheres": {"Left": {}},
                }
            }
        }
        dm_leg._upgrade_or_flag_snapshot_mcr_payloads()
        self.assertEqual(
            dm_leg._snapshot_precomputed["mcr"]["BrainSense Survey"][
                "schema_version"
            ],
            "2.0",
        )

        # Edge branches in extract_unfiltered_mcr_timedomain_records & EMR fallback
        dm_edge = DataModel()
        dm_edge._json_data = {
            "LfpMontageTimeDomain": ["not_dict", {"FirstPacketDateTime": ""}],
            "IndefiniteStreaming": [raw_rec],
        }
        with unittest.mock.patch.object(
            dm_edge, "get_data", side_effect=ValueError("boom")
        ):
            self.assertEqual(
                dm_edge.extract_unfiltered_mcr_timedomain_records("UnknownMod"),
                [],
            )
        with unittest.mock.patch.object(dm_edge, "get_data", return_value=[]):
            self.assertEqual(
                dm_edge.extract_unfiltered_mcr_timedomain_records(), []
            )
        dm_leg_empty = DataModel()
        dm_leg_empty._json_data = {}
        with unittest.mock.patch.object(
            dm_leg_empty, "get_data", return_value=[raw_rec]
        ):
            self.assertEqual(
                len(dm_leg_empty.extract_unfiltered_mcr_timedomain_records()), 1
            )
        dm_leg_empty._snapshot_precomputed = {
            "mcr": {
                "BrainSense Survey": {
                    "schema_version": "1.0",
                    "hemispheres": {"Left": {}},
                }
            }
        }
        dm_leg_empty._upgrade_or_flag_snapshot_mcr_payloads()
        self.assertTrue(
            dm_leg_empty._snapshot_precomputed["mcr"]["BrainSense Survey"][
                "legacy_mcr_snapshot"
            ]
        )

        class _SimpleOneArgModel:
            _json_data = _lead_raw_json(left_model="3389")

            def get_data(self, mod_name: str) -> list[Any]:
                if mod_name == "BrainSense Survey":
                    return DataProcessor.filter_lfp_montage_timedomain(
                        [raw_rec, raw_rec_12, raw_rec_23],
                        selected_records=pd.DataFrame(
                            [
                                {
                                    "Recording": 1,
                                    "Date Time": "2026-01-01T10:00:00.000Z",
                                }
                            ]
                        ),
                        outlier_threshold=None,
                        bandpass_filter={},
                        raw_json=self._json_data,
                    )
                raise ValueError("none")

        emr_1arg = DataProcessor.generate_clinical_emr_note_summary(
            model=_SimpleOneArgModel(), export_context={}
        )
        self.assertIn("Method agreement =", emr_1arg["emr_plain_text"])

    def test_r3_2_exact_ids_allowed_dts_and_shared_rec_labels(self) -> None:
        t1 = "2026-01-01T10:00:00.000Z"
        t2 = "2026-01-01T11:00:00.000Z"
        r1 = {
            "FirstPacketDateTime": t1,
            "Channel": "ZERO_TWO_LEFT",
            "SampleRateInHz": 250.0,
            "TimeDomainData": [1.0, 2.0, 3.0, 4.0],
        }
        r1_03 = {
            **r1,
            "Channel": "ZERO_THREE_LEFT",
            "TimeDomainData": [2.0, 3.0, 4.0, 5.0],
        }
        r1_13 = {
            **r1,
            "Channel": "ONE_THREE_LEFT",
            "TimeDomainData": [1.5, 2.5, 3.5, 4.5],
        }
        r2 = {
            "FirstPacketDateTime": t2,
            "Channel": "ZERO_TWO_LEFT",
            "SampleRateInHz": 250.0,
            "TimeDomainData": [5.0, 6.0, 7.0, 8.0],
        }
        r2_03 = {**r2, "Channel": "ZERO_THREE_LEFT"}
        r2_13 = {**r2, "Channel": "ONE_THREE_LEFT"}
        dm = DataModel()
        dm._json_data = {
            "BrainSenseTimeDomain": [r1, r1_03, r1_13, r2, r2_03, r2_13]
        }

        # 1. Stale selected_record_ids must NOT bypass selected_records timestamps
        rid1 = DataProcessor.compute_timedomain_record_id(r1)
        rid2 = DataProcessor.compute_timedomain_record_id(r2)
        pruned_stale = dm.build_pruned_dataset(
            {
                "selected_data": ["BrainSense Streaming"],
                "streaming": {
                    "BrainSense Streaming": {
                        "selected_records": pd.DataFrame(
                            [{"Recording": 1, "Date Time": t1}]
                        ),
                        "selected_channels": ["0-2 Left"],
                        "selected_record_ids": [rid1, rid2],
                        "selected_channels_for_record_ids": ["0-2 Left"],
                    }
                },
            }
        )
        kept_dts = [
            x["FirstPacketDateTime"]
            for x in pruned_stale["BrainSenseTimeDomain"]
        ]
        self.assertEqual(kept_dts, [t1])

        # 2. Shared Recording label across merged files exports BOTH timestamps
        pruned_shared = dm.build_pruned_dataset(
            {
                "selected_data": ["BrainSense Streaming"],
                "streaming": {
                    "BrainSense Streaming": {
                        "selected_records": pd.DataFrame(
                            [
                                {"Recording": 1, "Date Time": t1},
                                {"Recording": 1, "Date Time": t2},
                            ]
                        ),
                        "selected_channels": [
                            "Rec 1 - 0-2 Left",
                            "Rec 1 - 1-2 Left (Virtual Ring)",
                        ],
                        "virtual_ring_enabled": True,
                    }
                },
            }
        )
        shared_dts = {
            x["FirstPacketDateTime"]
            for x in pruned_shared["BrainSenseTimeDomain"]
        }
        self.assertEqual(shared_dts, {t1, t2})
        self.assertEqual(len(pruned_shared["BrainSenseTimeDomain"]), 6)

    def test_r3_3_muller_strict_validators_mapping_and_i18n_roundtrip(
        self,
    ) -> None:
        from types import MappingProxyType

        prev_lang = get_ui_lang()
        try:
            # MappingProxyType + 1-D ndarray rows succeed
            h_proxy = _muller_ring_hemisphere()
            pm_orig = dict(
                h_proxy["methods"]["muller_ring"]["pattern_matrices"]
            )
            pm_orig["arr_4x4"] = [np.ones(4, dtype=float) for _ in range(4)]
            h_proxy["methods"]["muller_ring"]["pattern_matrices"] = (
                MappingProxyType(pm_orig)
            )
            set_ui_lang("de")
            fig_de = DataView._build_mcr_muller_procedure_figure(h_proxy)
            self.assertEqual(len(fig_de.data), 4)
            self.assertEqual(
                list(fig_de.layout.yaxis.ticktext),
                [
                    "Ringkontakt 0",
                    "Ringkontakt 1",
                    "Ringkontakt 2",
                    "Ringkontakt 3",
                ],
            )
            self.assertIn("Schritt 2A", fig_de.layout.annotations[0].text)
            self.assertIn("Methode 1", fig_de.data[1].hovertemplate)

            localize_plotly_figure(fig_de, "zh")
            self.assertEqual(
                list(fig_de.layout.yaxis.ticktext),
                ["环形触点 0", "环形触点 1", "环形触点 2", "环形触点 3"],
            )
            self.assertIn("步骤 2A", fig_de.layout.annotations[0].text)
            self.assertIn("方法 1", fig_de.data[1].hovertemplate)

            localize_plotly_figure(fig_de, "en")
            self.assertEqual(
                list(fig_de.layout.yaxis.ticktext),
                ["Ring 0", "Ring 1", "Ring 2", "Ring 3"],
            )
            self.assertIn("Step 2A", fig_de.layout.annotations[0].text)
            self.assertIn("Method 1", fig_de.data[1].hovertemplate)

            # Empty figure built in DE round-trips cleanly back to EN
            set_ui_lang("de")
            empty_de = DataView._build_mcr_muller_procedure_figure({})
            self.assertEqual(
                empty_de.layout.annotations[0].text,
                tr_text("Muller pattern matrices unavailable", "de"),
            )
            localize_plotly_figure(empty_de, "en")
            self.assertEqual(
                empty_de.layout.annotations[0].text,
                "Muller pattern matrices unavailable",
            )

            # Out-of-set ring labels & 0-D / complex / 10**400 matrices fail closed
            for bad_lbls in (
                ["4", "1", "2", "3"],
                ["1A", "1", "2", "3"],
                ["Ring0", "1", "2", "3"],
                ["Ring\t0", "1", "2", "3"],
                ["-1", "1", "2", "3"],
                ["foo", "1", "2", "3"],
            ):
                h_bl = _muller_ring_hemisphere()
                h_bl["methods"]["muller_ring"]["pattern_matrices"][
                    "row_labels"
                ] = bad_lbls
                self.assertEqual(
                    len(DataView._build_mcr_muller_procedure_figure(h_bl).data),
                    0,
                )

            for bad_mat in (
                np.array(1.0),
                [np.array(1.0)] * 4,
                [[1 + 2j] * 4 for _ in range(4)],
                [np.ones(4, dtype=np.complex128) for _ in range(4)],
                [[10**400] * 4 for _ in range(4)],
            ):
                h_bm = _muller_ring_hemisphere()
                h_bm["methods"]["muller_ring"]["pattern_matrices"][
                    "arr_4x4"
                ] = bad_mat
                self.assertEqual(
                    len(DataView._build_mcr_muller_procedure_figure(h_bm).data),
                    0,
                )
        finally:
            set_ui_lang(prev_lang)

    def test_r3_4_inverted_past_end_crops_and_leading_gap_plot_alignment(
        self,
    ) -> None:
        self.assertEqual(
            DataProcessor._channel_reconstructed_lead_offset_s(None),  # type: ignore[arg-type]
            0.0,
        )
        rec = {
            "key": "k_r34",
            "Clean": {
                "TimeDomainData": np.ones(3000, dtype=float),
                "SampleRateInHz": 250.0,
                "PairedLfp": {
                    "points": [{"sample_idx": 500, "lfp": 12.0}],
                    "has_data": True,
                },
                "Integrity": {"packet_drop_gaps": []},
            },
            "Gapped": {
                "TimeDomainData": np.ones(2250, dtype=float),
                "SampleRateInHz": 250.0,
                "Integrity": {
                    "packet_drop_gaps": [
                        {"sample_idx": 1250, "missing_ms": 3000.0},
                        {"sample_idx": 1750, "missing_ms": 500.0},
                    ]
                },
            },
        }
        # Zero-width, inverted, and past-end crops return 0 samples & valid wall bounds
        for s_arg, e_arg in (
            (5.0, 5.0),
            (6.0, 2.0),
            (50.0, None),
            (50.0, 60.0),
        ):
            c_empty = DataProcessor.crop_timedomain_interval(
                [rec], start_s=s_arg, end_s=e_arg, concatenate_gaps=False
            )[0]["Clean"]
            self.assertEqual(len(c_empty["TimeDomainData"]), 0)
            self.assertGreaterEqual(
                c_empty["WallIntervalEndSec"], c_empty["WallIntervalStartSec"]
            )
            self.assertEqual(c_empty["PairedLfp"]["points"], [])

        # Non-empty concatenate_gaps=True crop preserves PairedLfp points cleanly
        c_cat = DataProcessor.crop_timedomain_interval(
            [rec], start_s=1.0, end_s=4.0, concatenate_gaps=True
        )[0]["Clean"]
        self.assertEqual(len(c_cat["PairedLfp"]["points"]), 1)
        self.assertFalse(c_cat["PairedLfp"]["points"][0]["gap_before"])

        # In-gap crop [6.0, 12.0]: Gapped has drop [5.0, 8.0], so first sample is at 8.0s -> +2.0s offset
        cropped_pair = DataProcessor.crop_timedomain_interval(
            [rec], start_s=6.0, end_s=12.0, concatenate_gaps=False
        )[0]
        g_ch = cropped_pair["Gapped"]
        self.assertAlmostEqual(g_ch["WallIntervalStartSec"], 6.0, places=4)
        self.assertAlmostEqual(g_ch["FirstSampleWallSec"], 8.0, places=4)
        t_rec, _, gw_rec = DataProcessor.reconstruct_timedomain_with_gaps(g_ch)
        self.assertAlmostEqual(float(t_rec[0]), 2.0, places=4)
        self.assertGreater(gw_rec[0]["t_start"], 2.0)
        self.assertAlmostEqual(
            DataProcessor.sample_idx_to_plot_time(
                0, g_ch, use_reconstructed_axis=True
            ),
            2.0,
            places=4,
        )

    def test_r3_5_purity_extractor_x1_y1_alias_and_hidden_ticklabels(
        self,
    ) -> None:
        from tools.audit_rendered_language_purity import (
            _extract_fig_dict_strings,
        )

        # yaxis='y1' maps to layout['yaxis'] when visible & showticklabels!=False
        cov_y1 = _extract_fig_dict_strings(
            {
                "layout": {
                    "yaxis": {
                        "tickmode": "array",
                        "tickvals": ["Contact 0"],
                        "ticktext": ["触点 0"],
                    }
                },
                "data": [
                    {"type": "heatmap", "yaxis": "y1", "y": ["Contact 0"]}
                ],
            }
        )
        self.assertNotIn(("plotly.trace.y_category", "Contact 0"), cov_y1)

        # showticklabels=False or visible=False must NOT mask unlocalized trace.y
        # and must NOT emit hidden axis ticktext
        for hidden_kw in ({"showticklabels": False}, {"visible": False}):
            uncov = _extract_fig_dict_strings(
                {
                    "layout": {
                        "yaxis": {
                            "tickmode": "array",
                            "tickvals": ["Contact 0"],
                            "ticktext": ["触点 0"],
                            **hidden_kw,
                        }
                    },
                    "data": [
                        {"type": "heatmap", "yaxis": "y1", "y": ["Contact 0"]}
                    ],
                }
            )
            self.assertIn(("plotly.trace.y_category", "Contact 0"), uncov)
            self.assertNotIn(("plotly.yaxis.ticktext", "触点 0"), uncov)

    def test_r4_1_phase_reversals_and_wpli_physical_wall_clock_alignment(
        self,
    ) -> None:
        fs = 250.0
        dt = "2026-06-01T10:00:00.000Z"
        rng = np.random.default_rng(4242)

        # Case 1: Asymmetric leading gap after [6.0, 16.0)s crop on identical
        # zero-lag 20.25 Hz & 20.125 Hz signals (must NOT fabricate 180 deg
        # reversal or wPLI = 1.0!).
        for freq_hz in (20.25, 20.125):
            t_full = np.arange(0.0, 20.0, 1.0 / fs)
            base_sig = 8.0 * np.sin(
                2.0 * np.pi * freq_hz * t_full
            ) + rng.normal(0.0, 0.25, size=t_full.size)
            ch_drop_01 = {
                "SampleRateInHz": fs,
                "TimeDomainData": np.concatenate(
                    [base_sig[:1000], base_sig[2000:]]
                ).tolist(),
                "Integrity": {
                    "has_gaps": True,
                    "missing_packets": 16,
                    "packet_drop_gaps": [
                        {
                            "sample_idx": 1000,
                            "missing_samples": 1000,
                            "missing_ms": 4000.0,
                            "missing_s": 4.0,
                            "missing_packets": 16,
                        }
                    ],
                },
            }
            ch_clean = {
                "SampleRateInHz": fs,
                "TimeDomainData": base_sig.tolist(),
                "Integrity": {"has_gaps": False, "missing_packets": 0},
            }
            rec_crop = DataProcessor.crop_timedomain_interval(
                [
                    {
                        "key": dt,
                        "0-1-Left": dict(ch_drop_01),
                        "1-2-Left": dict(ch_clean),
                        "2-3-Left": dict(ch_clean),
                        "0-3-Left": dict(ch_clean),
                        "0-2-Left": dict(ch_clean),
                        "1-3-Left": dict(ch_clean),
                    }
                ],
                6.0,
                16.0,
                concatenate_gaps=False,
            )
            res = DataProcessor.prepare_monopolar_review_ranking(
                rec_crop,
                params={"window_sec": 4.0, "step_sec": 1.0},
                raw_json=_lead_raw_json(left_model="3389"),
            )["hemispheres"]["Left"]
            for pr in res["phase_reversals"]:
                self.assertGreater(pr["r"], 0.95)
                self.assertFalse(pr["is_reversal"])
            self.assertIsNotNone(res["wpli_matrix"]["mean_wpli"])
            self.assertLess(float(res["wpli_matrix"]["mean_wpli"]), 0.15)

        # Case 2: Short <16-sample fragment, tiny <8-sample overlap, and
        # mismatched sample rates (250 Hz vs 500 Hz) in one simultaneous pass.
        t_250 = np.arange(0.0, 12.0, 1.0 / 250.0)
        t_500 = np.arange(0.0, 12.0, 1.0 / 500.0)
        sig_250 = 6.0 * np.sin(2.0 * np.pi * 20.0 * t_250) + 0.2 * np.cos(
            2.0 * np.pi * 7.0 * t_250
        )
        sig_500 = 6.0 * np.sin(2.0 * np.pi * 20.0 * t_500) + 0.2 * np.cos(
            2.0 * np.pi * 7.0 * t_500
        )
        # 0-1-Left has: 10-sample fragment [0, 0.04)s (<16 skipped), gap to
        # 2.0s, 20-sample run [2.0, 2.08)s (5-sample overlap with [2.06, 12.0)s
        # -> n_ov < 8 skipped), gap to 4.0s, and main run [4.0, 12.0)s.
        s01_frag = np.concatenate(
            [sig_250[:10], sig_250[500:520], sig_250[1000:3000]]
        )
        ch_01_frag = {
            "SampleRateInHz": 250.0,
            "TimeDomainData": s01_frag.tolist(),
            "Integrity": {
                "has_gaps": True,
                "missing_packets": 8,
                "packet_drop_gaps": [
                    {
                        "sample_idx": 10,
                        "missing_samples": 490,
                        "missing_ms": 1960.0,
                        "missing_s": 1.96,
                        "missing_packets": 4,
                    },
                    {
                        "sample_idx": 30,
                        "missing_samples": 480,
                        "missing_ms": 1920.0,
                        "missing_s": 1.92,
                        "missing_packets": 4,
                    },
                ],
            },
        }
        ch_12_500 = {
            "SampleRateInHz": 500.0,
            "FirstSampleWallSec": 2.06,
            "TimeDomainData": sig_500[1030:].tolist(),
            "Integrity": {"has_gaps": False, "missing_packets": 0},
        }
        res_mixed_fs = DataProcessor.prepare_monopolar_review_ranking(
            [
                {
                    "key": dt,
                    "0-1-Left": ch_01_frag,
                    "1-2-Left": ch_12_500,
                    "2-3-Left": {
                        "SampleRateInHz": 250.0,
                        "TimeDomainData": sig_250.tolist(),
                    },
                    "0-3-Left": {
                        "SampleRateInHz": 250.0,
                        "TimeDomainData": sig_250.tolist(),
                    },
                    "0-2-Left": {
                        "SampleRateInHz": 250.0,
                        "TimeDomainData": sig_250.tolist(),
                    },
                    "1-3-Left": {
                        "SampleRateInHz": 250.0,
                        "TimeDomainData": sig_250.tolist(),
                    },
                }
            ],
            params={"window_sec": 4.0, "step_sec": 1.0},
            raw_json=_lead_raw_json(left_model="3389"),
        )["hemispheres"]["Left"]
        self.assertGreaterEqual(len(res_mixed_fs["phase_reversals"]), 1)

        # Case 3: Disjoint non-overlapping wall-clock channels produce 0 pairs.
        res_disjoint = DataProcessor.prepare_monopolar_review_ranking(
            [
                {
                    "key": dt,
                    "0-1-Left": {
                        "SampleRateInHz": 250.0,
                        "FirstSampleWallSec": 0.0,
                        "TimeDomainData": sig_250[:1250].tolist(),
                    },
                    "1-2-Left": {
                        "SampleRateInHz": 250.0,
                        "FirstSampleWallSec": 6.0,
                        "TimeDomainData": sig_250[1500:2750].tolist(),
                    },
                    "2-3-Left": {
                        "SampleRateInHz": 250.0,
                        "FirstSampleWallSec": 12.0,
                        "TimeDomainData": sig_250[:1250].tolist(),
                    },
                }
            ],
            params={
                "window_sec": 4.0,
                "step_sec": 1.0,
                "experimental_extensions_enabled": True,
            },
            raw_json=_lead_raw_json(left_model="3389"),
        )["hemispheres"]["Left"]
        self.assertEqual(res_disjoint["phase_reversals"], [])
        self.assertEqual(res_disjoint["wpli_matrix"]["pairs"], [])

    def test_r4_2_stability_stitch_boundary_zero_missing_and_cropped_fragment(
        self,
    ) -> None:
        fs = 250.0
        dt = "2026-06-01T11:00:00.000Z"
        rng = np.random.default_rng(7788)
        t1 = np.arange(0.0, 2.0, 1.0 / fs)  # 500 samples (< 4s window!)
        t2 = np.arange(0.0, 8.004, 1.0 / fs)  # 2001 samples (5 full 4s windows)
        # Rec 1 fragment [6, 8)s has strong 20 Hz on 0-1; Rec 2 [8, 16.004)s
        # has strong 20 Hz on 2-3 ONLY.
        s01 = np.concatenate(
            [
                25.0 * np.sin(2.0 * np.pi * 20.0 * t1)
                + rng.normal(0.0, 0.2, t1.size),
                0.3 * np.sin(2.0 * np.pi * 20.0 * t2)
                + rng.normal(0.0, 0.2, t2.size),
            ]
        )
        s12 = 1.0 * np.sin(2.0 * np.pi * 20.0 * t2) + rng.normal(
            0.0, 0.2, t2.size
        )
        s23 = 20.0 * np.sin(2.0 * np.pi * 20.0 * t2) + rng.normal(
            0.0, 0.2, t2.size
        )

        # 0-1-Left starts at 6.0004995s -> rt_0 = [6.0004995, 8.0004995)
        # (window_by_wall key 8.0) and rt_1 = [8.0004995, 16.0044995).
        # 1-2-Left & 2-3-Left start at 8.0005002s -> t_w_exact = 8.0005002
        # (t_w = 8.001, missing in 0-1-Left window_by_wall -> enters fallback!).
        # Fallback must select rt_1 (2001 >= 1000 samples, 4.0s overlap) and
        # NEVER rt_0 (500 < 1000 samples, which would slice across sample 500!).
        ch_01_stitched = {
            "SampleRateInHz": fs,
            "FirstSampleWallSec": 6.0004995,
            "WallIntervalStartSec": 6.0004995,
            "WallIntervalEndSec": 16.0044995,
            "TimeDomainData": s01.tolist(),
            "Integrity": {
                "has_gaps": True,
                "missing_packets": 0,
                "recording_stitch_gaps": [
                    {
                        "sample_idx": 500,
                        "missing_samples": 0,
                        "missing_ms": 0.0,
                        "missing_s": 0.0,
                        "inter_gap_s": 120.0,
                    }
                ],
            },
        }
        ch_12_clean = {
            "SampleRateInHz": fs,
            "FirstSampleWallSec": 8.0005002,
            "WallIntervalStartSec": 8.0005002,
            "WallIntervalEndSec": 16.0045002,
            "TimeDomainData": s12.tolist(),
            "Integrity": {"has_gaps": False, "missing_packets": 0},
        }
        ch_23_clean = {
            "SampleRateInHz": fs,
            "FirstSampleWallSec": 8.0005002,
            "WallIntervalStartSec": 8.0005002,
            "WallIntervalEndSec": 16.0045002,
            "TimeDomainData": s23.tolist(),
            "Integrity": {"has_gaps": False, "missing_packets": 0},
        }
        res_stitch = DataProcessor.prepare_monopolar_review_ranking(
            [
                {
                    "key": dt,
                    "0-1-Left": ch_01_stitched,
                    "1-2-Left": ch_12_clean,
                    "2-3-Left": ch_23_clean,
                }
            ],
            params={
                "method": "behnke_ring_normalized",
                "feature_mode": "raw_beta",
                "window_sec": 4.0,
                "step_sec": 1.0,
                "experimental_extensions_enabled": True,
            },
            raw_json=_lead_raw_json(left_model="3389"),
        )["hemispheres"]["Left"]
        stab = res_stitch["stability"]
        self.assertEqual(stab["valid_windows"], 5)
        self.assertAlmostEqual(
            float(stab["per_contact_top1_pct"]["3"]), 100.0, places=2
        )

    def test_r4_3_downstream_time_axes_and_streaming_view_lead_offset(
        self,
    ) -> None:
        fs = 250.0
        dt = "2026-06-01T12:00:00.000Z"
        t_full = np.arange(0.0, 22.0, 1.0 / fs)
        sig = (
            6.0 * np.sin(2.0 * np.pi * 20.0 * t_full)
            + 2.0
            * (1.0 + 0.7 * np.sin(2.0 * np.pi * 20.0 * t_full))
            * np.sin(2.0 * np.pi * 80.0 * t_full)
            + 0.4 * np.cos(2.0 * np.pi * 8.0 * t_full)
        )
        # Channel A: [0, 2)s clean + [2, 6)s packet drop + [6, 20)s clean.
        # Cropping [4.0, 16.0)s starts 2.0s inside the gap -> FirstSampleWallSec
        # = 6.0, WallIntervalStartSec = 4.0, lead_off = 2.0s, 0 internal gaps!
        ch_lead_only = {
            "SampleRateInHz": fs,
            "TimeDomainData": np.concatenate([sig[:500], sig[1500:]]).tolist(),
            "Integrity": {
                "has_gaps": True,
                "missing_packets": 16,
                "packet_drop_gaps": [
                    {
                        "sample_idx": 500,
                        "missing_samples": 1000,
                        "missing_ms": 4000.0,
                        "missing_s": 4.0,
                        "missing_packets": 16,
                    }
                ],
            },
        }
        # Channel B: [0, 2)s clean + [2, 6)s drop + [6.0, 6.5)s short 0.5s run
        # + [6.5, 8.0)s internal 1.5s drop + [8.0, 16.0)s 8s run.
        ch_lead_and_internal = {
            "SampleRateInHz": fs,
            "TimeDomainData": np.concatenate(
                [sig[:500], sig[1500:1625], sig[2000:4000]]
            ).tolist(),
            "Integrity": {
                "has_gaps": True,
                "missing_packets": 22,
                "packet_drop_gaps": [
                    {
                        "sample_idx": 500,
                        "missing_samples": 1000,
                        "missing_ms": 4000.0,
                        "missing_s": 4.0,
                        "missing_packets": 16,
                    },
                    {
                        "sample_idx": 625,
                        "missing_samples": 375,
                        "missing_ms": 1500.0,
                        "missing_s": 1.5,
                        "missing_packets": 6,
                    },
                ],
            },
        }
        cropped_lead = DataProcessor.crop_timedomain_interval(
            [{"key": dt, "0-1-Left": dict(ch_lead_only)}],
            4.0,
            16.0,
            concatenate_gaps=False,
        )
        cropped_gapped = DataProcessor.crop_timedomain_interval(
            [{"key": dt, "0-1-Left": dict(ch_lead_and_internal)}],
            4.0,
            16.0,
            concatenate_gaps=False,
        )
        # Prime gap-free spectrogram & scalogram caches with uncropped zero-lead
        # data having identical samples to prove cache is NOT mutated!
        zero_lead_same_samples = [
            {
                "key": dt,
                "0-1-Left": {
                    "SampleRateInHz": fs,
                    "TimeDomainData": list(
                        cropped_lead[0]["0-1-Left"]["TimeDomainData"]
                    ),
                    "Integrity": {"has_gaps": False, "missing_packets": 0},
                },
            }
        ]
        sp_zero = DataProcessor.prepare_brainsense_timedomain_spectrogram(
            zero_lead_same_samples, nperseg=256, noverlap=128
        )[0]
        sc_zero = DataProcessor.prepare_brainsense_timedomain_scalogram(
            zero_lead_same_samples
        )[0]
        sp_crop = DataProcessor.prepare_brainsense_timedomain_spectrogram(
            cropped_lead, nperseg=256, noverlap=128
        )[0]
        sc_crop = DataProcessor.prepare_brainsense_timedomain_scalogram(
            cropped_lead
        )[0]
        self.assertLess(float(sp_zero["t"][0]), 1.0)
        self.assertAlmostEqual(
            float(sp_crop["t"][0]) - float(sp_zero["t"][0]), 2.0, places=4
        )
        self.assertAlmostEqual(float(sc_zero["t"][0]), 0.0, places=5)
        self.assertAlmostEqual(float(sc_crop["t"][0]), 2.0, places=5)

        # Gapped cropped branch (including scalogram cache hit on 2nd call):
        sp_gap = DataProcessor.prepare_brainsense_timedomain_spectrogram(
            cropped_gapped, nperseg=256, noverlap=128
        )[0]
        sc_gap_1 = DataProcessor.prepare_brainsense_timedomain_scalogram(
            cropped_gapped
        )[0]
        sc_gap_2 = DataProcessor.prepare_brainsense_timedomain_scalogram(
            cropped_gapped
        )[0]
        self.assertGreaterEqual(float(sp_gap["t"][0]), 2.0 - 1e-4)
        self.assertAlmostEqual(
            float(sp_gap["short_segments"][0]["wall_start_s"]), 2.0, places=4
        )
        self.assertAlmostEqual(
            float(sp_gap["gap_windows"][0]["t_start"]), 2.5, places=4
        )
        self.assertAlmostEqual(float(sc_gap_1["t"][0]), 2.0, places=5)
        self.assertAlmostEqual(float(sc_gap_2["t"][0]), 2.0, places=5)
        self.assertAlmostEqual(
            float(sc_gap_1["gap_windows"][0]["t_start"]), 2.5, places=4
        )

        # Beta bursts & FOOOF trends + Time-Resolved CFC:
        bt_crop = DataProcessor.prepare_brainsense_beta_burst_and_trends(
            cropped_gapped, window_sec=4.0, step_sec=1.0
        )[0]
        self.assertAlmostEqual(float(bt_crop["t"][0]), 2.0, places=4)
        self.assertAlmostEqual(
            float(bt_crop["gap_windows"][0]["wall_start_s"]), 2.5, places=4
        )
        self.assertTrue(all(float(tv) >= 4.0 for tv in bt_crop["trend_t"]))

        cfc_crop = DataProcessor.prepare_brainsense_timedomain_cfc(
            cropped_gapped, window_sec=4.0, step_sec=1.0
        )[0]
        self.assertTrue(all(float(tv) >= 4.0 for tv in cfc_crop["t"]))
        self.assertAlmostEqual(
            float(cfc_crop["gap_windows"][0]["wall_start_s"]), 2.5, places=4
        )

        # ConcatenateGaps=True resets origin to 0.0s across all consumers:
        cropped_concat = DataProcessor.crop_timedomain_interval(
            [{"key": dt, "0-1-Left": dict(ch_lead_and_internal)}],
            4.0,
            16.0,
            concatenate_gaps=True,
        )
        bt_concat = DataProcessor.prepare_brainsense_beta_burst_and_trends(
            cropped_concat, window_sec=4.0, step_sec=1.0
        )[0]
        cfc_concat = DataProcessor.prepare_brainsense_timedomain_cfc(
            cropped_concat, window_sec=4.0, step_sec=1.0
        )[0]
        self.assertAlmostEqual(float(bt_concat["t"][0]), 0.0, places=5)
        self.assertLess(float(cfc_concat["t"][0]), 3.0)

    def test_r4_4_and_r4_5_single_label_purity_gate_and_impedance_locales(
        self,
    ) -> None:
        from tools.audit_rendered_language_purity import (
            _find_de_english_leaks,
            _find_zh_english_leaks,
        )

        # Single-word+index/status leaks caught in ZH & DE:
        for bad_zh in (
            "Contact 0",
            "Ring 0",
            "Visit #1 (2025-01-15)",
            "Right SenSight-3 (Elevated)",
            "50% 层级 1 + 50% 层级 2（Sense 0–3 if Dual-Level 1+2）",
        ):
            self.assertTrue(
                _find_zh_english_leaks([("plotly.trace.x_category", bad_zh)]),
                msg=f"Expected ZH leak detection on {bad_zh!r}",
            )
        for bad_de in (
            "Contact 0",
            "Visit #1 (2025-01-15)",
            "Rechts SenSight-3 (Elevated)",
            "50% Ebene 1 + 50% Ebene 2 (Sense 0–3 if Dual-Level 1+2)",
        ):
            self.assertTrue(
                _find_de_english_leaks(
                    [("plotly.trace.x_category", bad_de)], set()
                ),
                msg=f"Expected DE leak detection on {bad_de!r}",
            )

        # Allowed German 'Ring 0' and Percept hardware bipolar channel enums:
        self.assertEqual(
            _find_de_english_leaks(
                [("plotly.yaxis.ticktext", "Ring 0")], set()
            ),
            [],
        )
        self.assertEqual(
            _find_zh_english_leaks(
                [("Text.body", "0-and-1-Left-Ring · 1-A-and-1-B-Left-Segment")]
            ),
            [],
        )

        # Symmetric DE/ZH translations for impedance status & Dual-Level notes:
        self.assertEqual(
            tr_text("Right SenSight-3 (Elevated)", lang="zh"),
            "右侧 SenSight-3（偏高）",
        )
        self.assertEqual(
            tr_text("Right SenSight-3 (Elevated)", lang="de"),
            "Rechts SenSight-3 (Erhöht)",
        )
        self.assertEqual(
            tr_text("4,500 Ω (High (>4kΩ))", lang="zh"),
            "4,500 Ω（高阻 >4kΩ）",
        )
        self.assertEqual(
            tr_text("12,000 Ω (Open (>10kΩ))", lang="de"),
            "12,000 Ω (Offen (>10kΩ))",
        )
        self.assertEqual(
            tr_text("180 Ω (Short (<250Ω))", lang="zh"),
            "180 Ω（短路 <250Ω）",
        )
        self.assertNotIn(
            "Dual-Level",
            tr_text(
                "50% Level 1 + 50% Level 2 (Sense 0–3 if Dual-Level 1+2)",
                lang="zh",
            ),
        )
        self.assertNotIn(
            "Dual-Level",
            tr_text(
                "50% Level 1 + 50% Level 2 (Sense 0–3 if Dual-Level 1+2)",
                lang="de",
            ),
        )


if __name__ == "__main__":
    unittest.main()
