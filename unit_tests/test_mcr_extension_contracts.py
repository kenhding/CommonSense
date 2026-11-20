"""Mathematical, eligibility, provenance, UI, and consumer contracts for MCR method extensions."""

from __future__ import annotations

import copy
from fractions import Fraction
import json
import math
import os
import re
import sys
from typing import Any
import unittest
from unittest.mock import MagicMock, patch
import xml.etree.ElementTree as ET

import numpy as np
import plotly.graph_objects as go
import streamlit as st

CUR_DIR = os.path.dirname(os.path.abspath(__file__))
APP_DIR = os.path.dirname(CUR_DIR)
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

import core.config as app_config
from core.config import (
    MCR_BUSCH_CENTRAL_LEVEL_CONTACTS,
    MCR_CANONICAL_METHOD_LEGACY_MAP,
    MCR_PROTOCOLS,
    resolve_canonical_mcr_method,
)
from core.i18n import (
    get_ui_lang,
    localize_plotly_figure,
    set_ui_lang,
    tr_text,
)
from core.report_exporter import ClinicalReportExporter
from core.session_store import SessionStateStore
from dsp.monopolar_review import MonopolarReviewProcessor
from model import DataModel
from processor import DataProcessor
from view import DataView

_resolve_ring_extension_geometry = (
    MonopolarReviewProcessor._resolve_ring_extension_geometry
)
compute_behnke_adjacent_ring3_unnormalized_comparator = MonopolarReviewProcessor.compute_behnke_adjacent_ring3_unnormalized_comparator
compute_behnke_derived_normalized_ring_estimates = (
    MonopolarReviewProcessor.compute_behnke_derived_normalized_ring_estimates
)
compute_busch_central_level_comparison = (
    MonopolarReviewProcessor.compute_busch_central_level_comparison
)


def _synth_bipolar_record(
    pair_amps: dict[str, dict[str, Any]],
    *,
    hemi: str = "Left",
    fs: float = 250.0,
    duration_sec: float = 8.0,
    first_dt: str = "2026-05-01T10:00:00Z",
    pass_id: str = "Pass_1",
    source_file: str = "visit_a.json",
    source_sid: str = "sid_visit_a",
    stim_status: str = "OFF",
    amp_ma: float = 0.0,
    record_key: str = "Survey OFF",
) -> dict[str, Any]:
    """Construct a synthetic zero-PHI Percept time-domain record."""
    n_pts = int(round(fs * duration_sec))
    t_vec = np.arange(n_pts, dtype=float) / fs
    rec: dict[str, Any] = {"key": record_key}
    for ch_code, spec in pair_amps.items():
        ch_full = f"{ch_code}-{hemi}"
        if "signal" in spec:
            sig = np.asarray(spec["signal"], dtype=float)
        else:
            tones = spec.get("tones", [(20.0, 6.0)])
            sig = np.zeros_like(t_vec)
            for bg_f in range(2, 62, 1):
                bg_amp = float(spec.get("aperiodic_scale", 0.20)) * (
                    6.0 / float(bg_f)
                )
                sig = sig + bg_amp * np.sin(
                    2.0 * math.pi * float(bg_f) * t_vec + 0.13 * float(bg_f)
                )
            for freq_hz, amp_uv in tones:
                phase = float(spec.get("phase_rad", 0.0))
                sig = sig + float(amp_uv) * np.sin(
                    2.0 * math.pi * float(freq_hz) * t_vec + phase
                )
        ch_dict: dict[str, Any] = {
            "TimeDomainData": sig,
            "SampleRateInHz": fs,
            "FirstPacketDateTime": spec.get("dt", first_dt),
            "Pass": spec.get("pass_id", pass_id),
            "StimStatus": spec.get("stim_status", stim_status),
            "TherapyAmplitude_mA": float(spec.get("amp_ma", amp_ma)),
            "_source_files": [spec.get("source_file", source_file)],
            "_source_session_ids": [spec.get("source_sid", source_sid)],
        }
        if spec.get("is_virtual"):
            ch_dict["is_virtual"] = True
        if spec.get("sqc_flag"):
            ch_dict["SQCFlag"] = spec["sqc_flag"]
        rec[ch_full] = ch_dict
    return rec


def _lead_raw_json(
    left_model: str | None = "B33005",
    right_model: str | None = None,
    *,
    left_target: str = "STN",
    right_target: str = "STN",
    diagnosis: str = "ParkinsonDisease",
) -> dict[str, Any]:
    """Construct synthetic zero-PHI raw_json lead & indication metadata."""
    leads = []
    if left_model is not None:
        leads.append(
            {
                "Hemisphere": f"HemisphereLocationDef.{left_target}_Left",
                "Model": f"LeadModelDef.{left_model}",
                "ElectrodeNumber": "0,1,2,3",
                "Target": left_target,
            }
        )
    if right_model is not None:
        leads.append(
            {
                "Hemisphere": f"HemisphereLocationDef.{right_target}_Right",
                "Model": f"LeadModelDef.{right_model}",
                "ElectrodeNumber": "8,9,10,11",
                "Target": right_target,
            }
        )
    return {
        "PatientInformation": {
            "Final": {"Diagnosis": f"DiagnosisDef.{diagnosis}"}
        },
        "LeadConfiguration": {"Final": leads},
    }


def _independent_behnke_ring3_rational_oracle(
    p01: Fraction, p12: Fraction, p23: Fraction
) -> tuple[list[list[Fraction]], dict[str, Fraction]]:
    """Independent exact rational oracle for commonsense_behnke_derived_ring3_normalized_v1."""
    alpha = [
        [Fraction(225, 259), Fraction(25, 259), Fraction(9, 259)],
        [Fraction(9, 19), Fraction(9, 19), Fraction(1, 19)],
        [Fraction(1, 19), Fraction(9, 19), Fraction(9, 19)],
        [Fraction(9, 259), Fraction(25, 259), Fraction(225, 259)],
    ]
    vec = [p01, p12, p23]
    scores: dict[str, Fraction] = {}
    for idx, cid in enumerate(("0", "1", "2", "3")):
        scores[cid] = sum(
            (alpha[idx][j] * vec[j] for j in range(3)), Fraction(0, 1)
        )
    return alpha, scores


class TestMcrExtensionMathematicalContracts(unittest.TestCase):
    """Independent mathematical and eligibility contracts for §4–§8."""

    def test_protocol_registry_and_canonical_method_resolution(self) -> None:
        """Verify protocol registry metadata and exact canonical method resolution."""
        proto = MCR_PROTOCOLS["commonsense_behnke_derived_ring3_normalized_v1"]
        self.assertEqual(proto["method_id"], "behnke_ring_normalized")
        self.assertEqual(proto["evidence_class"], "experimental_extension")
        self.assertEqual(proto["clinical_validation"], "not_established")
        self.assertEqual(proto["implementation_state"], "implemented")
        self.assertEqual(proto["verification_state"], "numerical_verified")
        self.assertFalse(proto["selectable_in_standard_mode"])
        self.assertIsNone(proto["agreement_group"])
        self.assertEqual(proto["required_pairs"], ("01", "12", "23"))
        self.assertEqual(proto["output_contacts"], ("0", "1", "2", "3"))

        busch_central = MCR_PROTOCOLS[
            "busch_central_level_bipolar_comparison_v1"
        ]
        self.assertEqual(busch_central["output_contacts"], ("1", "2"))
        self.assertFalse(busch_central["selectable_in_standard_mode"])

        # Exact dictionary & bounded legacy map lookup
        self.assertEqual(resolve_canonical_mcr_method(None), "comparison")
        self.assertEqual(resolve_canonical_mcr_method(""), "comparison")
        self.assertEqual(
            resolve_canonical_mcr_method(
                "Behnke-derived normalized ring estimate — Experimental"
            ),
            "behnke_ring_normalized",
        )
        self.assertEqual(
            resolve_canonical_mcr_method(
                "commonsense_behnke_derived_ring3_normalized_v1"
            ),
            "behnke_ring_normalized",
        )
        self.assertEqual(
            resolve_canonical_mcr_method("behnke_ring_normalized"),
            "behnke_ring_normalized",
        )
        self.assertEqual(
            resolve_canonical_mcr_method("Behnke Inverse-Square (1/d², 2025)"),
            "behnke",
        )
        self.assertEqual(
            resolve_canonical_mcr_method(
                "Strelow-Derived Ring-Level Estimate (4 Rings)"
            ),
            "strelow_ring",
        )
        self.assertEqual(
            resolve_canonical_mcr_method(
                "Strelow-Weighted Beta Estimate (2022)"
            ),
            "strelow",
        )
        self.assertEqual(
            resolve_canonical_mcr_method(
                "Muller Pattern-Based Ring Estimate (4 Rings, 2025)"
            ),
            "muller_ring",
        )
        self.assertEqual(
            resolve_canonical_mcr_method(
                "Exploratory 3-Method Equal-Weight Aggregate"
            ),
            "comparison",
        )
        self.assertEqual(
            resolve_canonical_mcr_method("totally_unknown_custom_method"),
            "unknown_protocol",
        )
        # Ensure all legacy map entries resolve cleanly
        for k, v in MCR_CANONICAL_METHOD_LEGACY_MAP.items():
            self.assertEqual(resolve_canonical_mcr_method(k), v)

    def test_behnke_ring_normalized_exact_rational_oracle(self) -> None:
        """Verify exact rational weights, equal-input neutrality, and asymmetric oracle (§4.2)."""
        alpha_oracle, scores_equal = _independent_behnke_ring3_rational_oracle(
            Fraction(1, 1), Fraction(1, 1), Fraction(1, 1)
        )
        res_eq = compute_behnke_derived_normalized_ring_estimates(
            {"01": 1.0, "12": 1.0, "23": 1.0},
            "B33005",
            feature_mode="fooof_periodic_13_30",
        )
        self.assertEqual(res_eq["status"], "available")
        self.assertEqual(
            res_eq["protocol_id"],
            "commonsense_behnke_derived_ring3_normalized_v1",
        )
        self.assertEqual(res_eq["evidence_class"], "experimental_extension")
        self.assertEqual(res_eq["clinical_validation"], "not_established")
        self.assertIsNone(res_eq["unique_top_contact"])
        self.assertEqual(res_eq["top_contacts"], ["0", "1", "2", "3"])
        for cid in ("0", "1", "2", "3"):
            self.assertAlmostEqual(
                res_eq["raw_scores"][cid], float(scores_equal[cid]), places=12
            )
            self.assertAlmostEqual(
                res_eq["relative_scores"][cid], 100.0, places=12
            )
            self.assertEqual(res_eq["ranks"][cid], 1)

        for r_idx, cid in enumerate(("0", "1", "2", "3")):
            row_sum = sum(
                res_eq["weights"][cid][pk] for pk in ("01", "12", "23")
            )
            self.assertAlmostEqual(float(row_sum), 1.0, places=12)
            for c_idx, pk in enumerate(("01", "12", "23")):
                self.assertAlmostEqual(
                    float(res_eq["weights"][cid][pk]),
                    float(alpha_oracle[r_idx][c_idx]),
                    places=12,
                )

        # Asymmetric fixture [1, 4, 9] -> [406/259, 54/19, 118/19, 2134/259]
        _, scores_asym = _independent_behnke_ring3_rational_oracle(
            Fraction(1, 1), Fraction(4, 1), Fraction(9, 1)
        )
        res_asym = compute_behnke_derived_normalized_ring_estimates(
            {"01": 1.0, "12": 4.0, "23": 9.0},
            "3389",
            feature_mode="raw_beta",
        )
        self.assertEqual(res_asym["status"], "available")
        self.assertEqual(res_asym["unique_top_contact"], "3")
        self.assertEqual(res_asym["ranks"], {"3": 1, "2": 2, "1": 3, "0": 4})
        for cid in ("0", "1", "2", "3"):
            self.assertAlmostEqual(
                res_asym["raw_scores"][cid], float(scores_asym[cid]), places=12
            )
            self.assertAlmostEqual(
                float(sum(res_asym["linear_contributions"][cid].values())),
                res_asym["raw_scores"][cid],
                places=12,
            )

    def test_behnke_ring_normalized_invariances_and_spectral_equivalence(
        self,
    ) -> None:
        """Verify axial reversal, positive scaling, pitch invariance, extra-pair invariance, and spectral-to-scalar equivalence."""
        base_vals = {"01": 1.5, "12": 3.25, "23": 7.75}
        res_base = compute_behnke_derived_normalized_ring_estimates(
            base_vals, "3389", feature_mode="raw_beta"
        )
        # 1. Axial reversal symmetry: reversing (P_01, P_12, P_23) reverses (S_0, S_1, S_2, S_3)
        rev_vals = {"01": 7.75, "12": 3.25, "23": 1.5}
        res_rev = compute_behnke_derived_normalized_ring_estimates(
            rev_vals, "3389", feature_mode="raw_beta"
        )
        for c_fwd, c_rev in (("0", "3"), ("1", "2"), ("2", "1"), ("3", "0")):
            self.assertAlmostEqual(
                res_base["raw_scores"][c_fwd],
                res_rev["raw_scores"][c_rev],
                places=12,
            )
            self.assertAlmostEqual(
                res_base["relative_scores"][c_fwd],
                res_rev["relative_scores"][c_rev],
                places=12,
            )
            self.assertEqual(res_base["ranks"][c_fwd], res_rev["ranks"][c_rev])

        # 2. Positive scaling invariance: k * P scales raw_scores by k and preserves normalized scores & ranks
        k_scale = 4.75
        res_scaled = compute_behnke_derived_normalized_ring_estimates(
            {p: v * k_scale for p, v in base_vals.items()},
            "3389",
            feature_mode="raw_beta",
        )
        for cid in ("0", "1", "2", "3"):
            self.assertAlmostEqual(
                res_scaled["raw_scores"][cid],
                res_base["raw_scores"][cid] * k_scale,
                places=11,
            )
            self.assertAlmostEqual(
                res_scaled["relative_scores"][cid],
                res_base["relative_scores"][cid],
                places=12,
            )
            self.assertEqual(res_scaled["ranks"][cid], res_base["ranks"][cid])

        # 3. Uniform pitch invariance across 3389, 3387, 3391, B33005, B33015, and 4-element z array
        for model_id in (
            "3389",
            "3387",
            "3391",
            "B33005",
            "B33015",
            [0.0, 2.0, 4.0, 6.0],
            2.5,
        ):
            res_m = compute_behnke_derived_normalized_ring_estimates(
                base_vals, model_id, feature_mode="raw_beta"
            )
            self.assertEqual(res_m["status"], "available")
            for cid in ("0", "1", "2", "3"):
                self.assertAlmostEqual(
                    res_m["raw_scores"][cid],
                    res_base["raw_scores"][cid],
                    places=12,
                )

        # 4. Extra-pair invariance: adding 02, 03, 13, or directional segments does not alter scores
        extra_vals = dict(base_vals)
        extra_vals.update(
            {
                "02": 999.0,
                "03": 888.0,
                "13": 777.0,
                "1A1B": 555.0,
                "1A2A": 444.0,
            }
        )
        res_extra = compute_behnke_derived_normalized_ring_estimates(
            extra_vals, "B33005", feature_mode="raw_beta"
        )
        for cid in ("0", "1", "2", "3"):
            self.assertAlmostEqual(
                res_extra["raw_scores"][cid],
                res_base["raw_scores"][cid],
                places=12,
            )

        # 5. Linearity equivalence between spectral-first and scalar-band-mean reduction
        freqs = np.linspace(10.0, 35.0, 26)
        spec_01 = np.linspace(1.0, 3.0, 26)
        spec_12 = np.linspace(2.0, 6.0, 26)
        spec_23 = np.linspace(5.0, 9.0, 26)
        band = (13.0, 30.0)
        b_mask = (freqs >= band[0]) & (freqs <= band[1])
        scalar_from_spec = {
            "01": float(np.mean(spec_01[b_mask])),
            "12": float(np.mean(spec_12[b_mask])),
            "23": float(np.mean(spec_23[b_mask])),
        }
        res_spec = compute_behnke_derived_normalized_ring_estimates(
            {"01": spec_01, "12": spec_12, "23": spec_23},
            "B33005",
            freqs_hz=freqs,
            band_hz=band,
            feature_mode="fooof_periodic_linear_band_mean_uv2_hz",
        )
        res_scalar = compute_behnke_derived_normalized_ring_estimates(
            scalar_from_spec,
            "B33005",
            feature_mode="fooof_periodic_linear_band_mean_uv2_hz",
        )
        self.assertEqual(res_spec["status"], "available")
        self.assertIsNotNone(res_spec["contact_spectra"])
        for cid in ("0", "1", "2", "3"):
            self.assertAlmostEqual(
                res_spec["raw_scores"][cid],
                res_scalar["raw_scores"][cid],
                places=12,
            )
            self.assertAlmostEqual(
                float(np.mean(res_spec["contact_spectra"][cid])),
                res_scalar["raw_scores"][cid],
                places=12,
            )
        # Also test spectral without band_hz (full spectrum slice)
        res_spec_no_band = compute_behnke_derived_normalized_ring_estimates(
            {"01": spec_01, "12": spec_12, "23": spec_23},
            "B33005",
            feature_mode="raw_beta",
        )
        self.assertEqual(res_spec_no_band["status"], "available")
        self.assertIsNotNone(res_spec_no_band["contact_spectra"])

    def test_behnke_ring_normalized_rejection_gates_and_edge_cases(
        self,
    ) -> None:
        """Verify missing pairs, virtual proxies, feature gates, and geometry validation."""
        # 1. Non-linear / unsupported feature modes rejected
        for bad_feat in ("burst_long_pct", "complexity_fallback", "signed_db"):
            res_bad_feat = compute_behnke_derived_normalized_ring_estimates(
                {"01": 1.0, "12": 2.0, "23": 3.0},
                "3389",
                feature_mode=bad_feat,
            )
            self.assertEqual(res_bad_feat["status"], "unsupported_protocol")
            self.assertIn(
                "behnke_ring_requires_linear_spectral_density",
                res_bad_feat["reason_codes"],
            )

        # 2. Unverified lead geometry rejected
        res_bad_lead = compute_behnke_derived_normalized_ring_estimates(
            {"01": 1.0, "12": 2.0, "23": 3.0},
            "UNKNOWN_LEAD",
            feature_mode="raw_beta",
        )
        self.assertEqual(res_bad_lead["status"], "unsupported_protocol")
        self.assertIn(
            "unresolved_lead_geometry",
            res_bad_lead["reason_codes"],
        )

        # 3. Direct _resolve_ring_extension_geometry edge cases (non-positive pitch / non-uniform array)
        self.assertEqual(
            _resolve_ring_extension_geometry(None),
            (None, "unresolved", "unresolved_lead_geometry"),
        )
        self.assertEqual(
            _resolve_ring_extension_geometry(0.0),
            (None, "unresolved", "unresolved_lead_geometry"),
        )
        self.assertEqual(
            _resolve_ring_extension_geometry([0.0, 2.0, 4.5, 6.0]),
            (None, "unresolved", "nonuniform_or_invalid_lead_geometry"),
        )
        self.assertEqual(
            _resolve_ring_extension_geometry([0.0, 2.0, 4.0]),
            (None, "unresolved", "nonuniform_or_invalid_lead_geometry"),
        )
        self.assertEqual(
            _resolve_ring_extension_geometry([0.0, 0.0, 0.0, 0.0]),
            (None, "unresolved", "nonuniform_or_invalid_lead_geometry"),
        )

        # 4. allow_virtual_proxies=True rejected explicitly
        res_allow_virt = compute_behnke_derived_normalized_ring_estimates(
            {"01": 1.0, "12": 2.0, "23": 3.0},
            "3389",
            feature_mode="raw_beta",
            allow_virtual_proxies=True,
        )
        self.assertEqual(res_allow_virt["status"], "unsupported_protocol")
        self.assertIn("virtual_proxy_excluded", res_allow_virt["reason_codes"])

        # 5. Missing any required pair ("01", "12", "23") rejects
        for drop_p in ("01", "12", "23"):
            partial = {"01": 1.0, "12": 2.0, "23": 3.0}
            del partial[drop_p]
            res_miss = compute_behnke_derived_normalized_ring_estimates(
                partial, "3389", feature_mode="raw_beta"
            )
            self.assertEqual(res_miss["status"], "missing_inputs")
            self.assertEqual(res_miss["missing_pairs"], [drop_p])

        # 6. Virtual proxy input rejected when allow_virtual_proxies=False
        res_virt = compute_behnke_derived_normalized_ring_estimates(
            {
                "01": {"value": 1.0, "is_virtual": True},
                "12": 2.0,
                "23": 3.0,
            },
            "3389",
            feature_mode="raw_beta",
            allow_virtual_proxies=False,
        )
        self.assertEqual(res_virt["status"], "missing_inputs")
        self.assertIn("virtual_proxy_excluded", res_virt["reason_codes"])

        # 7. Negative/NaN value or negative spectrum sample rejected -> invalid_signal
        res_neg = compute_behnke_derived_normalized_ring_estimates(
            {"01": -0.1, "12": 2.0, "23": 3.0},
            "3389",
            feature_mode="raw_beta",
        )
        self.assertEqual(res_neg["status"], "invalid_signal")
        res_neg_spec = compute_behnke_derived_normalized_ring_estimates(
            {
                "01": {
                    "value": 1.0,
                    "spectrum": np.array([1.0, -0.5, 1.0]),
                    "freqs": np.array([15.0, 20.0, 25.0]),
                },
                "12": {
                    "value": 2.0,
                    "spectrum": np.ones(3),
                    "freqs": np.array([15.0, 20.0, 25.0]),
                },
                "23": {
                    "value": 3.0,
                    "spectrum": np.ones(3),
                    "freqs": np.array([15.0, 20.0, 25.0]),
                },
            },
            "3389",
            band_hz=(13.0, 30.0),
            feature_mode="raw_beta",
        )
        self.assertEqual(res_neg_spec["status"], "invalid_signal")

        # 8. All-zero positive power -> invalid_signal / no_usable_beta_support
        res_zero = compute_behnke_derived_normalized_ring_estimates(
            {"01": 0.0, "12": 0.0, "23": 0.0},
            "3389",
            feature_mode="raw_beta",
        )
        self.assertEqual(res_zero["status"], "invalid_signal")
        self.assertIn("no_usable_beta_support", res_zero["reason_codes"])

        # 9. Spectral grid validation (mixed scalar/spectrum, empty spectrum, bad f0 length, mismatched length, f0 vs fk presence mismatch, pair frequency grid mismatch)
        freqs_20 = np.linspace(10.0, 30.0, 20)
        res_mixed = compute_behnke_derived_normalized_ring_estimates(
            {
                "01": np.ones(20),
                "12": 2.0,
                "23": np.ones(20),
            },
            "3389",
            freqs_hz=freqs_20,
            band_hz=(13.0, 30.0),
            feature_mode="raw_beta",
        )
        self.assertEqual(res_mixed["status"], "invalid_signal")
        self.assertIn(
            "inconsistent_or_missing_spectral_grid", res_mixed["reason_codes"]
        )

        res_empty_sp0 = compute_behnke_derived_normalized_ring_estimates(
            {
                "01": {"value": 1.0, "spectrum": np.array([])},
                "12": {"value": 1.0, "spectrum": np.ones(5)},
                "23": {"value": 1.0, "spectrum": np.ones(5)},
            },
            "3389",
            feature_mode="raw_beta",
        )
        self.assertEqual(res_empty_sp0["status"], "invalid_signal")

        res_bad_f0 = compute_behnke_derived_normalized_ring_estimates(
            {
                "01": {
                    "value": 1.0,
                    "spectrum": np.ones(5),
                    "freqs": np.ones(4),
                },
                "12": {
                    "value": 1.0,
                    "spectrum": np.ones(5),
                    "freqs": np.ones(5),
                },
                "23": {
                    "value": 1.0,
                    "spectrum": np.ones(5),
                    "freqs": np.ones(5),
                },
            },
            "3389",
            feature_mode="raw_beta",
        )
        self.assertEqual(res_bad_f0["status"], "invalid_signal")

        res_bad_spk_len = compute_behnke_derived_normalized_ring_estimates(
            {
                "01": {"value": 1.0, "spectrum": np.ones(5)},
                "12": {"value": 1.0, "spectrum": np.ones(4)},
                "23": {"value": 1.0, "spectrum": np.ones(5)},
            },
            "3389",
            feature_mode="raw_beta",
        )
        self.assertEqual(res_bad_spk_len["status"], "invalid_signal")

        res_f_presence_mismatch = (
            compute_behnke_derived_normalized_ring_estimates(
                {
                    "01": {
                        "value": 1.0,
                        "spectrum": np.ones(5),
                        "freqs": np.linspace(1.0, 5.0, 5),
                    },
                    "12": {"value": 1.0, "spectrum": np.ones(5), "freqs": None},
                    "23": {
                        "value": 1.0,
                        "spectrum": np.ones(5),
                        "freqs": np.linspace(1.0, 5.0, 5),
                    },
                },
                "3389",
                feature_mode="raw_beta",
            )
        )
        self.assertEqual(res_f_presence_mismatch["status"], "invalid_signal")

        res_grid_mismatch = compute_behnke_derived_normalized_ring_estimates(
            {
                "01": {
                    "value": 1.0,
                    "spectrum": np.ones(20),
                    "freqs": freqs_20,
                },
                "12": {
                    "value": 1.0,
                    "spectrum": np.ones(20),
                    "freqs": freqs_20 + 0.5,
                },
                "23": {
                    "value": 1.0,
                    "spectrum": np.ones(20),
                    "freqs": freqs_20,
                },
            },
            "3389",
            feature_mode="raw_beta",
        )
        self.assertEqual(res_grid_mismatch["status"], "invalid_signal")
        self.assertIn(
            "inconsistent_or_missing_spectral_grid",
            res_grid_mismatch["reason_codes"],
        )

    def test_behnke_unnormalized_offline_comparator(self) -> None:
        """Verify offline unnormalized comparator central-ring bias oracle (475/259 ≈ 1.8339768)."""
        comp = compute_behnke_adjacent_ring3_unnormalized_comparator(
            {"01": 1.0, "12": 1.0, "23": 1.0}, 1.0
        )
        self.assertEqual(comp["status"], "available")
        self.assertFalse(comp["selectable_in_ui"])
        self.assertAlmostEqual(
            comp["raw_scores"]["0"], float(Fraction(1036, 225)), places=12
        )
        self.assertAlmostEqual(
            comp["raw_scores"]["1"], float(Fraction(76, 9)), places=12
        )
        self.assertAlmostEqual(
            comp["raw_scores"]["2"], float(Fraction(76, 9)), places=12
        )
        self.assertAlmostEqual(
            comp["raw_scores"]["3"], float(Fraction(1036, 225)), places=12
        )
        gain_ratio = comp["raw_scores"]["1"] / comp["raw_scores"]["0"]
        self.assertAlmostEqual(
            gain_ratio,
            float(Fraction(475, 259)),
            places=12,
        )

        # Edge cases for offline comparator
        comp_bad_pitch = compute_behnke_adjacent_ring3_unnormalized_comparator(
            {"01": 1.0, "12": 1.0, "23": 1.0}, 0.0
        )
        self.assertEqual(comp_bad_pitch["status"], "unsupported_protocol")
        comp_miss = compute_behnke_adjacent_ring3_unnormalized_comparator(
            {"01": 1.0, "12": 1.0}, 2.0
        )
        self.assertEqual(comp_miss["status"], "missing_inputs")
        comp_virt = compute_behnke_adjacent_ring3_unnormalized_comparator(
            {"01": {"value": 1.0, "is_virtual": True}, "12": 1.0, "23": 1.0},
            2.0,
        )
        self.assertEqual(comp_virt["status"], "missing_inputs")
        self.assertIn("virtual_proxy_excluded", comp_virt["reason_codes"])
        comp_inv = compute_behnke_adjacent_ring3_unnormalized_comparator(
            {"01": -1.0, "12": 1.0, "23": 1.0}, 2.0
        )
        self.assertEqual(comp_inv["status"], "invalid_signal")
        comp_zero = compute_behnke_adjacent_ring3_unnormalized_comparator(
            {"01": 0.0, "12": 0.0, "23": 0.0}, 2.0
        )
        self.assertEqual(comp_zero["status"], "invalid_signal")

    def test_busch_central_level_comparison_helper(self) -> None:
        """Verify optional Busch central-level helper compares only 02 vs 13 over ('1', '2') (§4.3)."""
        self.assertEqual(MCR_BUSCH_CENTRAL_LEVEL_CONTACTS, ("1", "2"))
        # Scalar comparison
        res_s = compute_busch_central_level_comparison(
            {"02": 4.0, "13": 8.0, "01": 999.0}
        )
        self.assertEqual(res_s["status"], "available")
        self.assertEqual(res_s["output_contacts"], ["1", "2"])
        self.assertEqual(set(res_s["raw_scores"].keys()), {"1", "2"})
        self.assertEqual(res_s["unique_top_contact"], "2")
        self.assertAlmostEqual(res_s["relative_scores"]["2"], 100.0, places=12)
        self.assertAlmostEqual(res_s["relative_scores"]["1"], 50.0, places=12)

        # Tied central levels
        res_tie = compute_busch_central_level_comparison({"02": 5.0, "13": 5.0})
        self.assertEqual(res_tie["status"], "available")
        self.assertIsNone(res_tie["unique_top_contact"])
        self.assertEqual(res_tie["top_contacts"], ["1", "2"])

        # Frequency-resolved comparison
        freqs = np.linspace(13.0, 30.0, 18)
        res_freq = compute_busch_central_level_comparison(
            {
                "02": np.full(18, 6.0),
                "13": np.full(18, 2.0),
            },
            freqs_hz=freqs,
            band_hz=(13.0, 30.0),
        )
        self.assertEqual(res_freq["status"], "available")
        self.assertEqual(res_freq["unique_top_contact"], "1")

        # Edge cases: missing pair, virtual pair, negative signal, zero power
        res_miss = compute_busch_central_level_comparison({"02": 4.0})
        self.assertEqual(res_miss["status"], "missing_inputs")
        self.assertEqual(res_miss["missing_pairs"], ["13"])

        res_virt = compute_busch_central_level_comparison(
            {"02": {"value": 4.0, "is_virtual": True}, "13": 8.0},
            allow_virtual_proxies=False,
        )
        self.assertEqual(res_virt["status"], "missing_inputs")
        self.assertIn("virtual_proxy_excluded", res_virt["reason_codes"])

        res_neg = compute_busch_central_level_comparison(
            {"02": -1.0, "13": 8.0}
        )
        self.assertEqual(res_neg["status"], "invalid_signal")

        res_zero = compute_busch_central_level_comparison(
            {"02": 0.0, "13": 0.0}
        )
        self.assertEqual(res_zero["status"], "invalid_signal")

    def test_strelow_explicit_vs_auto_variant_policy_provenance(self) -> None:
        """Verify Strelow explicit endpoint_v1 never silently switches to horizontal_only_2026 (§4.1)."""
        horiz_only_pairs = {
            "1A-1B": {"tones": [(20.0, 8.0)]},
            "1B-1C": {"tones": [(20.0, 4.0)]},
            "1A-1C": {"tones": [(20.0, 6.0)]},
            "2A-2B": {"tones": [(20.0, 3.0)]},
            "2B-2C": {"tones": [(20.0, 2.0)]},
            "2A-2C": {"tones": [(20.0, 2.5)]},
        }
        rec = _synth_bipolar_record(horiz_only_pairs, hemi="Left")
        raw_json = _lead_raw_json(left_model="B33005")
        proc = DataProcessor()

        # 1. Explicit endpoint_v1 request on horizontal-only pass must NOT switch to horizontal_only_2026
        out_explicit = proc.prepare_monopolar_review_ranking(
            [rec],
            params={"method": "strelow_directional_endpoint_v1"},
            raw_json=raw_json,
        )
        h_exp = out_explicit["hemispheres"]["Left"]
        str_exp = h_exp["methods"]["strelow"]
        self.assertEqual(str_exp["status"], "missing_inputs")
        self.assertEqual(str_exp["requested_strelow_policy"], "endpoint_all")
        self.assertEqual(str_exp["effective_strelow_variant"], "endpoint_all")
        self.assertEqual(str_exp["strelow_fallback_reason"], "")

        # 2. Automatic policy on horizontal-only pass falls back with explicit provenance
        out_auto = proc.prepare_monopolar_review_ranking(
            [rec],
            params={"method": "strelow"},
            raw_json=raw_json,
        )
        h_auto = out_auto["hemispheres"]["Left"]
        str_auto = h_auto["methods"]["strelow"]
        self.assertEqual(str_auto["status"], "available")
        self.assertEqual(str_auto["requested_strelow_policy"], "auto")
        self.assertEqual(
            str_auto["effective_strelow_variant"], "horizontal_only_2026"
        )
        self.assertEqual(
            str_auto["strelow_fallback_reason"],
            "missing_vertical_pairs_auto_horizontal_2026",
        )


class TestMcrExtensionPipelineAndConsumers(unittest.TestCase):
    """End-to-end pipeline, non-regression, stability, session-store, model cache, and UI/export contracts."""

    def test_standard_mode_non_regression_and_experimental_opt_in(self) -> None:
        """Verify toggle OFF vs toggle ON (without selecting research) produces identical standard scores and agreement."""
        ring_3_pairs = {
            "0-1": {"tones": [(20.0, 3.0)]},
            "1-2": {"tones": [(20.0, 6.0)]},
            "2-3": {"tones": [(20.0, 9.0)]},
        }
        rec = _synth_bipolar_record(
            ring_3_pairs, hemi="Left", duration_sec=12.0
        )
        raw_json = _lead_raw_json(left_model="B33005")
        proc = DataProcessor()

        # 1. Default toggle OFF
        res_off = proc.prepare_monopolar_review_ranking(
            [rec],
            params={
                "method": "comparison",
                "experimental_extensions_enabled": False,
            },
            raw_json=raw_json,
        )
        h_off = res_off["hemispheres"]["Left"]
        self.assertFalse(h_off["experimental_extensions_enabled"])
        self.assertEqual(
            h_off["methods"]["behnke_ring_normalized"]["status"],
            "disabled_extension",
        )
        self.assertIn(
            "experimental_extension_disabled",
            h_off["methods"]["behnke_ring_normalized"]["reason_codes"],
        )
        self.assertNotIn("behnke_ring_normalized", h_off["visible_modes"])

        # 2. Toggle ON with mode-matched 4-Ring scope: behnke_ring_normalized joins ring_4 dynamically
        res_on_std = proc.prepare_monopolar_review_ranking(
            [rec],
            params={
                "method": "comparison",
                "experimental_extensions_enabled": True,
            },
            raw_json=raw_json,
        )
        h_on_std = res_on_std["hemispheres"]["Left"]
        self.assertTrue(h_on_std["experimental_extensions_enabled"])
        self.assertEqual(
            h_on_std["methods"]["behnke_ring_normalized"]["status"],
            "available",
        )
        self.assertIn("behnke_ring_normalized", h_on_std["visible_modes"])
        self.assertEqual(
            h_off["agreement"]["eligible_method_ids"],
            ["strelow_ring", "muller_ring"],
        )
        self.assertFalse(h_off["agreement"]["includes_experimental"])
        self.assertEqual(
            h_on_std["agreement"]["eligible_method_ids"],
            ["strelow_ring", "muller_ring", "behnke_ring_normalized"],
        )
        self.assertEqual(
            h_on_std["agreement"]["available_method_ids"],
            ["behnke_ring_normalized"],
        )
        self.assertTrue(h_on_std["agreement"]["includes_experimental"])
        self.assertEqual(
            h_on_std["agreement"]["presentation_label"],
            "Single-method estimate (Experimental)",
        )
        # All 5 published methods' raw_scores must be 100% identical to toggle OFF
        for std_m in (
            "behnke",
            "strelow",
            "busch",
            "strelow_ring",
            "muller_ring",
        ):
            self.assertEqual(
                h_off["methods"][std_m]["raw_scores"],
                h_on_std["methods"][std_m]["raw_scores"],
            )

        # 3. Requesting behnke_ring_normalized while toggle is OFF does not compute it
        res_blocked = proc.prepare_monopolar_review_ranking(
            [rec],
            params={
                "method": "behnke_ring_normalized",
                "experimental_extensions_enabled": False,
            },
            raw_json=raw_json,
        )
        h_blocked = res_blocked["hemispheres"]["Left"]
        self.assertEqual(
            h_blocked["methods"]["behnke_ring_normalized"]["status"],
            "disabled_extension",
        )
        self.assertIsNone(h_blocked["top1_contact"])

        # 4. Requesting behnke_ring_normalized with toggle ON routes ranking, CoG, stability, weights, and export_identity
        res_exp = proc.prepare_monopolar_review_ranking(
            [rec],
            params={
                "method": "behnke_ring_normalized",
                "experimental_extensions_enabled": True,
            },
            raw_json=raw_json,
        )
        h_exp = res_exp["hemispheres"]["Left"]
        self.assertEqual(h_exp["method"], "behnke_ring_normalized")
        self.assertEqual(
            h_exp["active_single_method"], "behnke_ring_normalized"
        )
        self.assertEqual(h_exp["contact_scope"], "ring_4")
        # Physical lead geometry remains directional_1_3_3_1 on B33005 while contact_scope is ring_4!
        self.assertEqual(h_exp["lead_type"], "directional_1_3_3_1")
        self.assertIsNone(h_exp["theta_cog_deg"])
        self.assertIsNone(h_exp["dir_selectivity"])
        self.assertEqual(h_exp["z_cog_source_method"], "behnke_ring_normalized")
        self.assertEqual(
            h_exp["initial_inspection_mode"], "behnke_ring_normalized"
        )
        self.assertEqual(
            h_exp["export_identity"]["method_id"], "behnke_ring_normalized"
        )
        self.assertEqual(
            h_exp["export_identity"]["protocol_id"],
            "commonsense_behnke_derived_ring3_normalized_v1",
        )
        self.assertEqual(
            h_exp["export_identity"]["evidence_class"],
            "experimental_extension",
        )
        self.assertEqual(
            h_exp["export_identity"]["clinical_validation"], "not_established"
        )
        # Verify sliding-window stability was computed for behnke_ring_normalized
        self.assertGreaterEqual(h_exp["stability"]["valid_windows"], 2)
        for r_row in h_exp["contact_rows"]:
            self.assertIn(r_row["contact"], ("0", "1", "2", "3"))
            self.assertIsNotNone(r_row["rank_behnke_ring_normalized"])
            self.assertIsNotNone(r_row["top2_stability_pct"])

    def test_selected_inspection_contact_distinct_from_unique_top_contact_on_tie(
        self,
    ) -> None:
        """Verify equal 3-pair inputs yield unique_top_contact=None while selected_inspection_contact is deterministic."""
        t_vec = np.arange(2000, dtype=float) / 250.0
        sig_eq = 5.0 * np.sin(2.0 * math.pi * 20.0 * t_vec)
        rec = _synth_bipolar_record(
            {
                "0-1": {"signal": sig_eq},
                "1-2": {"signal": sig_eq},
                "2-3": {"signal": sig_eq},
            },
            hemi="Left",
        )
        proc = DataProcessor()
        res = proc.prepare_monopolar_review_ranking(
            [rec],
            params={
                "method": "behnke_ring_normalized",
                "feature_mode": "raw_beta",
                "experimental_extensions_enabled": True,
            },
            raw_json=_lead_raw_json(left_model="3389"),
        )
        h_data = res["hemispheres"]["Left"]
        bn_m = h_data["methods"]["behnke_ring_normalized"]
        self.assertEqual(bn_m["status"], "available")
        self.assertIsNone(bn_m["unique_top_contact"])
        self.assertIsNone(h_data["top1_contact"])
        self.assertEqual(len(bn_m["top_contacts"]), 4)
        self.assertEqual(h_data["selected_inspection_contact"], "0")

    def test_session_store_eviction_and_snapshot_reload_contracts(self) -> None:
        """Verify dataset change clears experimental opt-in and snapshot reload preserves archived experimental results."""
        fake_state: dict[str, Any] = {
            "Survey_mcr_experimental_extensions": True,
            "Survey_mcr_extension_protocol": "commonsense_behnke_derived_ring3_normalized_v1",
            "Survey_mcr_last_standard_method": "Multi-Method Comparison & Agreement (Default)",
            "Survey_mcr_method": "Behnke-derived normalized ring estimate — Experimental",
        }
        store = SessionStateStore(fake_state)
        store.evict_heavy_pipeline_caches()
        self.assertNotIn("Survey_mcr_experimental_extensions", fake_state)
        self.assertNotIn("Survey_mcr_extension_protocol", fake_state)
        self.assertNotIn("Survey_mcr_last_standard_method", fake_state)
        self.assertNotIn("Survey_mcr_method", fake_state)

        # Snapshot reload with archived experimental payload preserves it and marks flags
        dm = DataModel()
        dm._snapshot_precomputed = {
            "mcr": {
                "BrainSense Survey": {
                    "schema_version": app_config.MCR_SCHEMA_VERSION,
                    "algorithm_version": app_config.MCR_ALGORITHM_VERSION,
                    "method": "behnke_ring_normalized",
                    "hemispheres": {
                        "Left": {
                            "method": "behnke_ring_normalized",
                            "active_single_method": "behnke_ring_normalized",
                            "methods": {
                                "behnke_ring_normalized": {
                                    "status": "available"
                                }
                            },
                        }
                    },
                }
            }
        }
        dm._upgrade_or_flag_snapshot_mcr_payloads()
        restored = dm._snapshot_precomputed["mcr"]["BrainSense Survey"]
        self.assertTrue(restored["archived_experimental_result"])
        self.assertTrue(restored["requires_experimental_opt_in"])
        self.assertTrue(
            restored["hemispheres"]["Left"]["archived_experimental_result"]
        )
        self.assertTrue(
            restored["hemispheres"]["Left"]["requires_experimental_opt_in"]
        )

    def test_model_cache_key_differentiates_experimental_flags(self) -> None:
        """Verify DataModel.get_brainsense_monopolar_review_data differentiates experimental flags."""
        dm = DataModel()
        rec = _synth_bipolar_record(
            {
                "0-1": {"tones": [(20.0, 3.0)]},
                "1-2": {"tones": [(20.0, 6.0)]},
                "2-3": {"tones": [(20.0, 9.0)]},
            },
            hemi="Left",
        )
        dm._json_data = _lead_raw_json(left_model="3389")
        r_std = dm.get_brainsense_monopolar_review_data(
            [rec],
            {
                "method": "comparison",
                "experimental_extensions_enabled": False,
            },
        )
        r_exp = dm.get_brainsense_monopolar_review_data(
            [rec],
            {
                "method": "behnke_ring_normalized",
                "experimental_extensions_enabled": True,
                "selected_extension_protocol_id": "commonsense_behnke_derived_ring3_normalized_v1",
            },
        )
        self.assertNotEqual(
            r_std["hemispheres"]["Left"]["method"],
            r_exp["hemispheres"]["Left"]["method"],
        )
        self.assertEqual(
            r_exp["hemispheres"]["Left"]["method"],
            "behnke_ring_normalized",
        )

    def test_view_emr_and_report_exporter_experimental_provenance(self) -> None:
        """Verify UI workbench payload, EMR summary, and HTML exporter include experimental provenance."""
        rec = _synth_bipolar_record(
            {
                "0-1": {"tones": [(20.0, 3.0)]},
                "1-2": {"tones": [(20.0, 6.0)]},
                "2-3": {"tones": [(20.0, 9.0)]},
            },
            hemi="Left",
        )
        raw_json = _lead_raw_json(left_model="B33005")
        proc = DataProcessor()
        mcr_res = proc.prepare_monopolar_review_ranking(
            [rec],
            params={
                "method": "behnke_ring_normalized",
                "experimental_extensions_enabled": True,
            },
            raw_json=raw_json,
        )
        h_left = mcr_res["hemispheres"]["Left"]

        dv = DataView()
        # Verify _format_mcr_method_reason for experimental codes
        self.assertIn(
            "linear",
            dv._format_mcr_method_reason(
                {
                    "reason_codes": [
                        "behnke_ring_requires_linear_spectral_density"
                    ]
                }
            ).lower(),
        )
        self.assertIn(
            "experimental",
            dv._format_mcr_method_reason(
                {"reason_codes": ["experimental_extension_disabled"]}
            ).lower(),
        )
        self.assertIn(
            "directional",
            dv._format_mcr_method_reason(
                {"reason_codes": ["scope_incompatible_with_ring_extension"]}
            ).lower(),
        )
        self.assertIn(
            "required",
            dv._format_mcr_method_reason(
                {"reason_codes": ["missing_adjacent_ring_pairs"]}
            ).lower(),
        )

        # Build interactive HTML component & SVG for 1-3-3-1 lead under ring_4 experimental scope
        html_out = dv._build_mcr_interactive_html_component(
            h_left, key_prefix="test_exp"
        )
        self.assertIn("behnke_ring_normalized", html_out)
        self.assertIn("1A", html_out)
        self.assertIn("2C", html_out)
        h_left_no_vis = dict(h_left)
        h_left_no_vis.pop("visible_modes", None)
        h_left_no_vis["default_ui_mode"] = "euclidean"
        html_out_fallback = dv._build_mcr_interactive_html_component(
            h_left_no_vis, key_prefix="test_exp_novis"
        )
        self.assertIn("behnke_ring_normalized", html_out_fallback)

        # Verify Step 2 weight matrix figure for behnke_ring_normalized
        fig_w = dv._build_mcr_step2_weight_matrix_figure(h_left)
        self.assertIsNotNone(fig_w)

        # Verify selected_extension_protocol_id routing (unknown_protocol, comparison, and segments_only scope)
        res_unk_proto = proc.prepare_monopolar_review_ranking(
            [rec],
            params={
                "experimental_extensions_enabled": True,
                "selected_extension_protocol_id": "unknown_fake_proto",
            },
            raw_json=raw_json,
        )
        self.assertEqual(
            res_unk_proto["hemispheres"]["Left"]["export_identity"][
                "protocol_id"
            ],
            "unknown_protocol",
        )
        res_cmp_proto = proc.prepare_monopolar_review_ranking(
            [rec],
            params={
                "experimental_extensions_enabled": True,
                "selected_extension_protocol_id": (
                    "Multi-Method Comparison & Agreement (Default)"
                ),
                "contact_scope": "segments_only",
            },
            raw_json=raw_json,
        )
        self.assertEqual(
            res_cmp_proto["hemispheres"]["Left"]["methods"][
                "behnke_ring_normalized"
            ]["status"],
            "not_applicable",
        )
        self.assertIn(
            "scope_incompatible_with_ring_extension",
            res_cmp_proto["hemispheres"]["Left"]["methods"][
                "behnke_ring_normalized"
            ]["reason_codes"],
        )

        # Verify display_monopolar_review_settings toggle OFF reversion and toggle ON selection
        mock_ss: dict[str, Any] = {
            "Survey_mcr_experimental_extensions": False,
            "Survey_mcr_method": (
                "Behnke-derived normalized ring estimate — Experimental"
            ),
            "Survey_mcr_last_standard_method": "Behnke Inverse-Square (2025)",
        }
        with (
            patch.object(st, "session_state", mock_ss),
            patch.object(
                st,
                "toggle",
                side_effect=lambda *a, **k: bool(
                    mock_ss.get(k.get("key", ""), k.get("value", False))
                ),
            ),
            patch.object(
                st,
                "selectbox",
                side_effect=lambda *a, **k: mock_ss.get(
                    k.get("key", ""),
                    (k.get("options") or [""])[k.get("index", 0)],
                ),
            ),
        ):
            cfg_reverted = dv.display_monopolar_review_settings("Survey")
            self.assertFalse(cfg_reverted["experimental_extensions_enabled"])
            self.assertIsNone(cfg_reverted["selected_extension_protocol_id"])
            self.assertEqual(
                mock_ss["Survey_mcr_method"], "Behnke Inverse-Square (2025)"
            )

            mock_ss["Survey_mcr_experimental_extensions"] = True
            mock_ss["Survey_mcr_method"] = (
                "Behnke-derived normalized ring estimate — Experimental"
            )
            cfg_enabled = dv.display_monopolar_review_settings("Survey")
            self.assertTrue(cfg_enabled["experimental_extensions_enabled"])
            self.assertEqual(
                cfg_enabled["selected_extension_protocol_id"],
                "commonsense_behnke_derived_ring3_normalized_v1",
            )

        # Verify display_monopolar_review_ranking with archived_experimental_result and active experimental method
        mcr_res_archived = dict(mcr_res)
        mcr_res_archived["archived_experimental_result"] = True
        with patch.object(st, "session_state", {}):
            dv.display_monopolar_review_ranking(
                mcr_res_archived, key_prefix="test_exp_rk"
            )

        mock_model = MagicMock()
        mock_model.patient_info = {"Diagnosis": "Parkinson's Disease"}
        mock_model.dev_info = {"Neurostimulator": "Percept PC"}
        mock_model.lead_config_info = {"Left": "SenSight B33005"}
        mock_model._akku_info = {"Battery Percentage": "92%"}
        mock_model._lead_config_info = {"Left": "SenSight B33005"}
        mock_model._json_data = raw_json

        exp_ctx = {
            "selected_data": ["BrainSense Survey"],
            "streaming": {
                "BrainSense Survey": {
                    "mcr_params": {
                        "method": "behnke_ring_normalized",
                        "experimental_extensions_enabled": True,
                    }
                }
            },
            "precomputed_plot_data": {
                "BrainSense Survey": {
                    "mcr_data": mcr_res,
                    "mcr_ranking": mcr_res,
                    "active_mcr_params": {
                        "f_band": (13.0, 30.0),
                        "method": (
                            "Behnke-derived normalized ring estimate — "
                            "Experimental"
                        ),
                        "feature_mode": "fooof_periodic_13_30",
                        "experimental_extensions_enabled": True,
                    },
                }
            },
        }
        prev_lang = get_ui_lang()
        try:
            for lang_code in ("en", "de", "zh"):
                set_ui_lang(lang_code)
                note_txt = ClinicalReportExporter.generate_emr_clinical_note(
                    mock_model, exp_ctx, "", lang=lang_code
                )
                self.assertTrue(
                    "experimental" in note_txt.lower()
                    or "experimentell" in note_txt.lower()
                    or "实验性" in note_txt
                )
                emr_dict = DataProcessor.generate_clinical_emr_note_summary(
                    model=mock_model, export_context=exp_ctx
                )
                self.assertTrue(
                    "experimental" in emr_dict["emr_plain_text"].lower()
                    or "experimentell" in emr_dict["emr_plain_text"].lower()
                    or "实验性" in emr_dict["emr_plain_text"]
                )
                html_rep = ClinicalReportExporter.generate_readonly_html_report(
                    model=mock_model, export_context=exp_ctx
                )
                html_str = (
                    html_rep.decode("utf-8")
                    if isinstance(html_rep, bytes)
                    else str(html_rep)
                )
                self.assertTrue(
                    "behnke-derived normalized ring estimate"
                    in html_str.lower()
                    or "behnke-abgeleitete normierte ringschätzung"
                    in html_str.lower()
                    or "behnke 衍生归一化环路估计" in html_str
                )
                self.assertTrue(
                    "not established" in html_str.lower()
                    or "nicht belegt" in html_str.lower()
                    or "尚未建立" in html_str
                )

            # Also verify EMR note when behnke_ring_normalized is tied or unavailable
            set_ui_lang("en")
            t_vec = np.arange(2000, dtype=float) / 250.0
            sig_eq = 5.0 * np.sin(2.0 * math.pi * 20.0 * t_vec)
            rec_tie = _synth_bipolar_record(
                {
                    "0-1": {"signal": sig_eq},
                    "1-2": {"signal": sig_eq},
                    "2-3": {"signal": sig_eq},
                },
                hemi="Left",
            )
            mcr_tie = proc.prepare_monopolar_review_ranking(
                [rec_tie],
                params={
                    "method": "behnke_ring_normalized",
                    "feature_mode": "raw_beta",
                    "experimental_extensions_enabled": True,
                },
                raw_json=raw_json,
            )
            ctx_tie = {
                "selected_data": ["BrainSense Survey"],
                "precomputed_plot_data": {
                    "BrainSense Survey": {
                        "mcr_data": mcr_tie,
                        "mcr_ranking": mcr_tie,
                        "active_mcr_params": {
                            "f_band": (13.0, 30.0),
                            "method": "behnke_ring_normalized",
                            "feature_mode": "raw_beta",
                            "experimental_extensions_enabled": True,
                        },
                    }
                },
            }
            note_tie = ClinicalReportExporter.generate_emr_clinical_note(
                mock_model, ctx_tie, "", lang="en"
            )
            self.assertIn("Tied", note_tie)
            emr_tie = DataProcessor.generate_clinical_emr_note_summary(
                model=mock_model, export_context=ctx_tie
            )
            self.assertIn("tied(", emr_tie["emr_plain_text"])

            rec_miss = _synth_bipolar_record(
                {
                    "0-1": {"tones": [(20.0, 3.0)]},
                    "1-2": {"tones": [(20.0, 6.0)]},
                },
                hemi="Left",
            )
            mcr_miss = proc.prepare_monopolar_review_ranking(
                [rec_miss],
                params={
                    "method": "behnke_ring_normalized",
                    "experimental_extensions_enabled": True,
                },
                raw_json=raw_json,
            )
            ctx_miss = {
                "selected_data": ["BrainSense Survey"],
                "precomputed_plot_data": {
                    "BrainSense Survey": {
                        "mcr_data": mcr_miss,
                        "mcr_ranking": mcr_miss,
                        "active_mcr_params": {
                            "f_band": (13.0, 30.0),
                            "method": "behnke_ring_normalized",
                            "feature_mode": "fooof_periodic_13_30",
                            "experimental_extensions_enabled": True,
                        },
                    }
                },
            }
            note_miss = ClinicalReportExporter.generate_emr_clinical_note(
                mock_model, ctx_miss, "", lang="en"
            )
            self.assertIn("missing_adjacent_ring_pairs", note_miss)
            emr_miss = DataProcessor.generate_clinical_emr_note_summary(
                model=mock_model, export_context=ctx_miss
            )
            self.assertIn("unavailable(", emr_miss["emr_plain_text"])

            # Verify UI warning suppression on valid 3-pair vs warning emission on 2-pair
            warn_calls: list[str] = []
            cap_calls: list[str] = []
            md_calls: list[str] = []
            with (
                patch.object(st, "session_state", {}),
                patch.object(
                    st,
                    "warning",
                    side_effect=lambda msg, *a, **k: warn_calls.append(
                        str(msg)
                    ),
                ),
                patch.object(
                    st,
                    "caption",
                    side_effect=lambda msg, *a, **k: cap_calls.append(str(msg)),
                ),
                patch.object(
                    st,
                    "markdown",
                    side_effect=lambda msg, *a, **k: md_calls.append(str(msg)),
                ),
            ):
                dv.display_monopolar_review_ranking(
                    mcr_res, key_prefix="test_exp_3p"
                )
            self.assertEqual(warn_calls, [])
            joined_cap = "\n".join(cap_calls)
            joined_md = "\n".join(md_calls)
            self.assertIn("Clinical validation not established", joined_md)
            self.assertNotIn(
                "Inverse-square midpoint weighted average", joined_cap
            )
            self.assertIn("Behnke Ring (Exp.):", joined_cap)
            self.assertIn("Experimental ring-level estimate", joined_cap)
            self.assertNotIn("Estimate unavailable", joined_cap)
            self.assertNotIn("Estimate unavailable", joined_md)

            warn_miss: list[str] = []
            cap_miss: list[str] = []
            with (
                patch.object(st, "session_state", {}),
                patch.object(
                    st,
                    "warning",
                    side_effect=lambda msg, *a, **k: warn_miss.append(str(msg)),
                ),
                patch.object(
                    st,
                    "caption",
                    side_effect=lambda msg, *a, **k: cap_miss.append(str(msg)),
                ),
            ):
                dv.display_monopolar_review_ranking(
                    mcr_miss, key_prefix="test_exp_2p"
                )
            self.assertTrue(len(warn_miss) >= 1)
            self.assertIn("Estimate unavailable", "\n".join(cap_miss))

            # Verify archived snapshot export (experimental_extensions_enabled=False, archived_experimental_result=True)
            mcr_arch_only = {
                **mcr_res,
                "experimental_extensions_enabled": False,
                "archived_experimental_result": True,
                "hemispheres": {
                    "Left": {
                        **h_left,
                        "experimental_extensions_enabled": False,
                        "archived_experimental_result": True,
                    }
                },
            }
            ctx_arch = {
                "selected_data": ["BrainSense Survey"],
                "section_filter_states": {
                    "BrainSense Survey": {
                        "mcr_params": {
                            "method": "behnke_ring_normalized",
                            "experimental_extensions_enabled": False,
                            "archived_experimental_result": True,
                        }
                    }
                },
                "precomputed_plot_data": {
                    "BrainSense Survey": {
                        "mcr_data": mcr_arch_only,
                        "mcr_ranking": mcr_arch_only,
                    }
                },
            }
            note_arch = ClinicalReportExporter.generate_emr_clinical_note(
                mock_model, ctx_arch, "", lang="en"
            )
            self.assertIn("Experimental", note_arch)
            emr_arch = DataProcessor.generate_clinical_emr_note_summary(
                model=mock_model, export_context=ctx_arch
            )
            self.assertIn("Experimental", emr_arch["emr_plain_text"])
            html_arch = ClinicalReportExporter.generate_readonly_html_report(
                model=mock_model, export_context=ctx_arch
            )
            html_arch_s = (
                html_arch.decode("utf-8")
                if isinstance(html_arch, bytes)
                else str(html_arch)
            )
            self.assertIn(
                "Behnke-derived normalized ring estimate", html_arch_s
            )
        finally:
            set_ui_lang(prev_lang)

    def test_audit_edge_cases_port2_15ch_spectral_guards_and_svg_spacing(
        self,
    ) -> None:
        """Verify Right Port-2 parity, 15-ch mode_views, spectral validation guards, state normalization, and SVG spacing."""
        # 1. Spectral validation guards on corrupted spectrum / out-of-range band_hz / band_hz=None
        freqs = np.array([10.0, 20.0, 30.0], dtype=float)
        sp_ok = np.array([2.0, 5.0, 2.0], dtype=float)
        res_nan = compute_behnke_derived_normalized_ring_estimates(
            {
                "01": {
                    "value": 3.0,
                    "spectrum": np.array([1.0, np.nan, 1.0]),
                    "freqs": freqs,
                },
                "12": {"value": 3.0, "spectrum": sp_ok, "freqs": freqs},
                "23": {"value": 3.0, "spectrum": sp_ok, "freqs": freqs},
            },
            "B33015",
            band_hz=(13.0, 30.0),
        )
        self.assertEqual(res_nan["status"], "invalid_signal")
        self.assertIn(
            "inconsistent_or_missing_spectral_grid", res_nan["reason_codes"]
        )

        res_neg = compute_behnke_derived_normalized_ring_estimates(
            {
                "01": {"value": 3.0, "spectrum": sp_ok, "freqs": freqs},
                "12": {
                    "value": 3.0,
                    "spectrum": np.array([1.0, -0.5, 1.0]),
                    "freqs": freqs,
                },
                "23": {"value": 3.0, "spectrum": sp_ok, "freqs": freqs},
            },
            "B33015",
            band_hz=(13.0, 30.0),
        )
        self.assertEqual(res_neg["status"], "invalid_signal")

        res_oob_band = compute_behnke_derived_normalized_ring_estimates(
            {
                "01": {"value": 3.0, "spectrum": sp_ok, "freqs": freqs},
                "12": {"value": 3.0, "spectrum": sp_ok, "freqs": freqs},
                "23": {"value": 3.0, "spectrum": sp_ok, "freqs": freqs},
            },
            "B33015",
            band_hz=(80.0, 95.0),
        )
        self.assertEqual(res_oob_band["status"], "invalid_signal")

        res_noband = compute_behnke_derived_normalized_ring_estimates(
            {
                "01": {"value": 3.0, "spectrum": sp_ok, "freqs": freqs},
                "12": {"value": 6.0, "spectrum": sp_ok * 2.0, "freqs": freqs},
                "23": {"value": 9.0, "spectrum": sp_ok * 3.0, "freqs": freqs},
            },
            "B33015",
            band_hz=None,
        )
        self.assertEqual(res_noband["status"], "available")
        self.assertEqual(res_noband["unique_top_contact"], "3")

        # 2. Right Hemisphere Port-2 (8-9, 9-10, 10-11) exact parity vs Left Port-1 (0-1, 1-2, 2-3)
        rec_l = _synth_bipolar_record(
            {
                "0-1": {"tones": [(20.0, 3.0)]},
                "1-2": {"tones": [(20.0, 8.0)]},
                "2-3": {"tones": [(20.0, 4.0)]},
            },
            hemi="Left",
        )
        rec_r = _synth_bipolar_record(
            {
                "8-9": {"tones": [(20.0, 3.0)]},
                "9-10": {"tones": [(20.0, 8.0)]},
                "10-11": {"tones": [(20.0, 4.0)]},
            },
            hemi="Right",
        )
        proc = DataProcessor()
        res_lr = proc.prepare_monopolar_review_ranking(
            [rec_l, rec_r],
            params={
                "method": "behnke_ring_normalized",
                "feature_mode": "raw_beta",
                "experimental_extensions_enabled": True,
            },
            raw_json=_lead_raw_json(left_model="B33015", right_model="B33015"),
        )
        bn_l = res_lr["hemispheres"]["Left"]["methods"][
            "behnke_ring_normalized"
        ]
        bn_r = res_lr["hemispheres"]["Right"]["methods"][
            "behnke_ring_normalized"
        ]
        self.assertEqual(bn_l["status"], "available")
        self.assertEqual(bn_r["status"], "available")
        self.assertEqual(bn_l["unique_top_contact"], bn_r["unique_top_contact"])
        for cid in ("0", "1", "2", "3"):
            self.assertAlmostEqual(
                bn_l["raw_scores"][cid], bn_r["raw_scores"][cid], places=12
            )

        # 3. 15-channel Survey (directional + rings) mode_views & protocol_id alignment
        full_15_tones = {
            "0-1": {"tones": [(20.0, 4.0)]},
            "0-2": {"tones": [(20.0, 5.0)]},
            "0-3": {"tones": [(20.0, 3.0)]},
            "1-2": {"tones": [(20.0, 9.0)]},
            "1-3": {"tones": [(20.0, 6.0)]},
            "2-3": {"tones": [(20.0, 5.0)]},
            "1A-1B": {"tones": [(20.0, 7.0)]},
            "1B-1C": {"tones": [(20.0, 6.0)]},
            "1A-1C": {"tones": [(20.0, 8.0)]},
            "2A-2B": {"tones": [(20.0, 4.0)]},
            "2B-2C": {"tones": [(20.0, 3.0)]},
            "2A-2C": {"tones": [(20.0, 4.5)]},
            "1A-2A": {"tones": [(20.0, 10.0)]},
            "1B-2B": {"tones": [(20.0, 6.0)]},
            "1C-2C": {"tones": [(20.0, 5.0)]},
        }
        rec_15 = _synth_bipolar_record(full_15_tones, hemi="Left")
        res_15 = proc.prepare_monopolar_review_ranking(
            [rec_15],
            params={
                "method": "behnke_ring_normalized",
                "feature_mode": "raw_beta",
                "ring_anchor_mode": "auto",
                "experimental_extensions_enabled": True,
            },
            raw_json=_lead_raw_json(left_model="B33005"),
        )
        h_15 = res_15["hemispheres"]["Left"]
        self.assertEqual(
            h_15["methods"]["ring_anchored_variant"]["protocol_id"],
            "commonsense_ring_anchored_variant_v1",
        )
        self.assertEqual(
            h_15["anchoring_decomposition"]["protocol_id"],
            "commonsense_ring_anchored_variant_v1",
        )
        mv_15 = h_15["mode_views"]
        self.assertEqual(
            mv_15["directional"]["contact_scope"], "directional_6_seg"
        )
        self.assertEqual(mv_15["rings"]["contact_scope"], "ring_4")
        self.assertEqual(
            mv_15["rings"]["active_single_method"], "behnke_ring_normalized"
        )

        # 4. SessionStateStore alias eviction & display_monopolar_review_settings canonical normalization
        alias_state: dict[str, Any] = {
            "S_mcr_method": "Behnke-derived normalized ring estimate - Experimental",
            "Keep_mcr_method": "Behnke Inverse-Square (2025)",
        }
        SessionStateStore(alias_state).evict_heavy_pipeline_caches()
        self.assertNotIn("S_mcr_method", alias_state)
        self.assertIn("Keep_mcr_method", alias_state)

        dv = DataView()
        norm_ss: dict[str, Any] = {
            "Norm_mcr_experimental_extensions": True,
            "Norm_mcr_method": "behnke_ring_normalized",
        }
        with (
            patch.object(st, "session_state", norm_ss),
            patch.object(
                st,
                "toggle",
                side_effect=lambda *a, **k: bool(
                    norm_ss.get(k.get("key", ""), False)
                ),
            ),
            patch.object(
                st,
                "selectbox",
                side_effect=lambda *a, **k: (
                    (k.get("options") or [""])[k.get("index", 0)]
                    if k.get("key") not in norm_ss
                    else (
                        norm_ss[k["key"]]
                        if norm_ss[k["key"]] in (k.get("options") or [])
                        else (_ for _ in ()).throw(
                            AssertionError(
                                f"{norm_ss.get(k.get('key', ''))!r} not in options"
                            )
                        )
                    )
                ),
            ),
        ):
            cfg_norm = dv.display_monopolar_review_settings("Norm")
            self.assertEqual(cfg_norm["method"], "behnke_ring_normalized")
            self.assertEqual(
                norm_ss["Norm_mcr_method"],
                "Behnke-derived normalized ring estimate — Experimental",
            )
            norm_ss["Norm_mcr_experimental_extensions"] = False
            norm_ss["Norm_mcr_method"] = "Behnke Inverse-Square (1/d², 2025)"
            cfg_leg = dv.display_monopolar_review_settings("Norm")
            self.assertEqual(cfg_leg["method"], "behnke")
            self.assertEqual(
                norm_ss["Norm_mcr_method"], "Behnke Inverse-Square (2025)"
            )

        # 5. Lead SVG vertical spacing contract (>= 13.0 px baseline separation on every contact node)
        for svg_name in (
            "lead_1_3_3_1_directional.svg",
            "lead_4_ring_omni.svg",
        ):
            svg_path = os.path.join(APP_DIR, "assets", "leads", svg_name)
            root = ET.parse(svg_path).getroot()
            n_checked = 0
            for g_el in root.iter():
                if "mcr-contact-node" in (g_el.attrib.get("class") or ""):
                    lbl_y = None
                    sub_y = None
                    for child in g_el:
                        cls_c = child.attrib.get("class") or ""
                        if "mcr-contact-lbl" in cls_c:
                            lbl_y = float(child.attrib["y"])
                        elif "mcr-contact-sub" in cls_c:
                            sub_y = float(child.attrib["y"])
                    self.assertIsNotNone(lbl_y)
                    self.assertIsNotNone(sub_y)
                    assert lbl_y is not None and sub_y is not None
                    self.assertGreaterEqual(
                        sub_y - lbl_y,
                        13.0,
                        f"Overlap risk in {svg_name} contact={g_el.attrib.get('data-contact')}",
                    )
                    n_checked += 1
            self.assertGreaterEqual(n_checked, 4)

    def test_third_deep_audit_remediations_and_branch_contracts(self) -> None:
        """Verify all 7 Third Deep Audit remediations (TD-DSP-01..TD-I18N-01)."""
        if CUR_DIR not in sys.path:
            sys.path.insert(0, CUR_DIR)
        from test_user_journey_pipeline import (
            UserJourneySimulator,
            _build_synthetic_directional_survey_json,
        )

        proc = DataProcessor()

        # 1. TD-DSP-01: Packet-gap isolation, ConcatenateGaps opt-in,
        # asymmetric simultaneous pass intersection, and cache invalidation.
        t_12 = np.arange(3000, dtype=float) / 250.0
        carrier = np.sin(2.0 * math.pi * 20.0 * t_12)
        amps = {
            "0-1": np.r_[np.full(1000, 10.0), np.ones(2000)],
            "1-2": np.ones(3000),
            "2-3": np.r_[np.ones(1000), np.full(2000, 10.0)],
        }
        rec_gap = _synth_bipolar_record(
            {k: {"signal": carrier * a} for k, a in amps.items()},
            duration_sec=12.0,
        )
        for k_ch, v_ch in rec_gap.items():
            if k_ch != "key":
                v_ch["Integrity"] = {
                    "packet_drop_gaps": [
                        {"sample_idx": 1000, "missing_ms": 60000}
                    ]
                }
        rec_isolated = proc.crop_timedomain_interval(
            [rec_gap], 0.0, 72.0, concatenate_gaps=False
        )[0]
        gap_params = {
            "method": "behnke_ring_normalized",
            "experimental_extensions_enabled": True,
            "feature_mode": "raw_beta",
            "window_sec": 4.0,
            "step_sec": 1.0,
        }
        h_iso = proc.prepare_monopolar_review_ranking(
            [rec_isolated],
            params=gap_params,
            raw_json=_lead_raw_json(left_model="3389"),
        )["hemispheres"]["Left"]
        self.assertEqual(h_iso["stability"]["valid_windows"], 6)
        exp_pct = {"0": 100.0 / 6.0, "1": 0.0, "2": 0.0, "3": 500.0 / 6.0}
        for cid_k, exp_v in exp_pct.items():
            self.assertAlmostEqual(
                h_iso["stability"]["per_contact_top1_pct"][cid_k],
                exp_v,
                places=8,
            )

        rec_concat = proc.crop_timedomain_interval(
            [rec_gap], 0.0, 72.0, concatenate_gaps=True
        )[0]
        h_concat = proc.prepare_monopolar_review_ranking(
            [rec_concat],
            params=gap_params,
            raw_json=_lead_raw_json(left_model="3389"),
        )["hemispheres"]["Left"]
        self.assertEqual(h_concat["stability"]["valid_windows"], 9)

        # Asymmetric simultaneous gaps (short <2s run + half-second wall shift)
        rec_asym = _synth_bipolar_record(
            {
                "0-1": {"tones": [(20.0, 4.0)]},
                "1-2": {"tones": [(20.0, 7.0)]},
                "2-3": {"tones": [(20.0, 9.0)]},
            },
            duration_sec=18.0,
        )
        rec_asym["0-1-Left"]["Integrity"] = {
            "packet_drop_gaps": [
                {"sample_idx": 200, "missing_ms": 1700},
                {"sample_idx": 1450, "missing_ms": 2000},
            ]
        }
        h_asym = proc.prepare_monopolar_review_ranking(
            [rec_asym],
            params={
                "method": "behnke_ring_normalized",
                "experimental_extensions_enabled": True,
                "window_sec": 4.0,
                "step_sec": 1.0,
            },
            raw_json=_lead_raw_json(left_model="3389"),
        )["hemispheres"]["Left"]
        self.assertGreaterEqual(h_asym["stability"]["valid_windows"], 2)

        # DataModel cache invalidation on Integrity, StitchedRecordingStarts, Time
        dm = DataModel()
        dm._json_data = _lead_raw_json(left_model="3389")
        base_rec = _synth_bipolar_record(
            {
                "0-1": {"tones": [(20.0, 3.0)]},
                "1-2": {"tones": [(20.0, 5.0)]},
                "2-3": {"tones": [(20.0, 8.0)]},
            },
            duration_sec=12.0,
        )
        dm.get_brainsense_monopolar_review_data([base_rec], gap_params)
        c0 = len(dm._mcr_ranking_cache)
        alt_rec = copy.deepcopy(base_rec)
        for k_ch, v_ch in alt_rec.items():
            if k_ch != "key":
                v_ch["Integrity"] = {
                    "packet_drop_gaps": [
                        {"sample_idx": 1500, "missing_ms": 60000}
                    ]
                }
                v_ch["StitchedRecordingStarts"] = [0, 1500]
                v_ch["Time"] = np.arange(3000, dtype=float) / 250.0
        dm.get_brainsense_monopolar_review_data([alt_rec], gap_params)
        self.assertEqual(len(dm._mcr_ranking_cache), c0 + 1)

        # Unsupported explicit feature_mode rejected in pipeline
        for bad_feat in (
            "log_prominence",
            "signed_flattened_log",
            "garbage_mode",
        ):
            h_bad_f = proc.prepare_monopolar_review_ranking(
                [base_rec],
                params={
                    "method": "behnke_ring_normalized",
                    "experimental_extensions_enabled": True,
                    "feature_mode": bad_feat,
                },
                raw_json=_lead_raw_json(left_model="3389"),
            )["hemispheres"]["Left"]
            self.assertNotEqual(
                h_bad_f["methods"]["behnke_ring_normalized"]["status"],
                "available",
            )

        # 2. TD-EXPORT-01 & TD-STATE-01: Acyclic MCR payload + snapshot opt-in
        pairs_15 = (
            "0-1",
            "0-2",
            "0-3",
            "1-2",
            "1-3",
            "2-3",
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
        rec_15 = _synth_bipolar_record(
            {
                p: {"tones": [(20.0, float(i + 2))]}
                for i, p in enumerate(pairs_15)
            },
            duration_sec=8.0,
        )

        def _assert_acyclic(obj: Any, ancestors: set[int]) -> None:
            if isinstance(obj, dict):
                oid = id(obj)
                self.assertNotIn(oid, ancestors)
                nxt = ancestors | {oid}
                for val in obj.values():
                    _assert_acyclic(val, nxt)
            elif isinstance(obj, (list, tuple)):
                oid = id(obj)
                self.assertNotIn(oid, ancestors)
                nxt = ancestors | {oid}
                for item in obj:
                    _assert_acyclic(item, nxt)

        for m_chk, ext_chk in (
            ("comparison", False),
            ("muller_ring", False),
            ("behnke_ring_normalized", True),
        ):
            mcr_chk = proc.prepare_monopolar_review_ranking(
                [rec_15],
                params={
                    "method": m_chk,
                    "feature_mode": "raw_beta",
                    "experimental_extensions_enabled": ext_chk,
                },
                raw_json=_lead_raw_json(left_model="B33005"),
            )
            _assert_acyclic(mcr_chk, set())

        sim = UserJourneySimulator()
        sim.upload_files(
            [("synthetic.json", _build_synthetic_directional_survey_json())]
        )
        mod_s = "BrainSense Survey"
        kp_s = f"{mod_s}_mcr_mcr_"
        sim.set_widget("data_summary", [mod_s])
        sim.set_widget(
            f"{mod_s}brainsense_additional_info",
            ["Monopolar Review (MCR) & Lead Map"],
        )
        sim.run_step("load")
        sim.set_widget(f"{kp_s}experimental_extensions", True)
        sim.set_widget(
            f"{kp_s}method",
            "Behnke-derived normalized ring estimate — Experimental",
        )
        sim.run_step("enable_exp")
        sim.session_state[f"{kp_s}extension_protocol"] = (
            "commonsense_behnke_derived_ring3_normalized_v1"
        )
        with patch.object(st, "session_state", sim.session_state):
            exp_ui = sim.view._collect_exportable_ui_state()
        self.assertFalse(exp_ui.get(f"{kp_s}experimental_extensions", True))
        self.assertNotIn(f"{kp_s}extension_protocol", exp_ui)
        snap_full = sim.model.build_snapshot_export_bytes(
            sim.controller._export_context,
            ui_state=exp_ui,
            aggrid_selected_rows=sim.session_state.get(
                "_active_aggrid_selections", {}
            ),
        )
        reload_full = UserJourneySimulator()
        reload_full.upload_files([("full_exp.dbs_session", snap_full)])
        reload_full.run_step("reload_full_exp")
        self.assertFalse(
            reload_full.session_state.get(
                f"{kp_s}experimental_extensions", False
            )
        )
        self.assertTrue(
            reload_full.model.snapshot_precomputed[mod_s]["mcr_data"].get(
                "archived_experimental_result"
            )
        )

        arch_leaf = {
            "schema_version": "2.0",
            "params": {
                "experimental_extensions_enabled": True,
                "method": "behnke_ring_normalized",
            },
            "hemispheres": {
                "Left": {
                    "method": "behnke_ring_normalized",
                    "active_single_method": "behnke_ring_normalized",
                    "experimental_extensions_enabled": True,
                }
            },
        }
        for pre_layout in (
            {"mcr": {mod_s: arch_leaf}},
            {mod_s: {"mcr_data": arch_leaf}},
        ):
            snap_bytes = sim.model.build_snapshot_export_bytes(
                {
                    "selected_data": [mod_s],
                    "precomputed_plot_data": copy.deepcopy(pre_layout),
                },
                ui_state={
                    **exp_ui,
                    f"{kp_s}experimental_extensions": True,
                    f"{kp_s}extension_protocol": (
                        "commonsense_behnke_derived_ring3_normalized_v1"
                    ),
                },
            )
            reload_sim = UserJourneySimulator()
            reload_sim.upload_files([("legacy_exp.dbs_session", snap_bytes)])
            reload_sim.run_step("reload_legacy_exp")
            self.assertFalse(
                reload_sim.session_state.get(
                    f"{kp_s}experimental_extensions", False
                )
            )
            self.assertNotIn(
                f"{kp_s}extension_protocol", reload_sim.session_state
            )
            live_mcr = (
                reload_sim.controller._export_context.get(
                    "precomputed_plot_data", {}
                )
                .get("mcr", {})
                .get(mod_s, {})
            )
            arch_mcr = (
                reload_sim.controller._export_context.get(
                    "precomputed_plot_data", {}
                )
                .get("archived_mcr", {})
                .get(mod_s, {})
            )
            self.assertFalse(
                live_mcr.get("archived_experimental_result", False)
            )
            self.assertTrue(arch_mcr.get("archived_experimental_result"))

        # 3. TD-UI-01: Cross-scope algoViews contact lists & synthetic fallbacks
        dv = DataView()
        prev_lang = get_ui_lang()
        try:
            for init_m in (
                "comparison",
                "muller_ring",
                "behnke_ring_normalized",
            ):
                h_15_ui = proc.prepare_monopolar_review_ranking(
                    [rec_15],
                    params={
                        "method": init_m,
                        "feature_mode": "raw_beta",
                        "experimental_extensions_enabled": True,
                    },
                    raw_json=_lead_raw_json(left_model="B33005"),
                )["hemispheres"]["Left"]
                for lc in ("en", "de", "zh"):
                    set_ui_lang(lc)
                    html_w = dv._build_mcr_interactive_html_component(
                        h_15_ui, key_prefix=f"w_{init_m}_{lc}"
                    )
                    m_js = re.search(
                        r"const algoViews = (\{.*?\});\s*let activeAlgo",
                        html_w,
                        re.S,
                    )
                    self.assertIsNotNone(m_js)
                    assert m_js is not None
                    views_cfg = json.loads(m_js.group(1))
                    exp_comp_cids = (
                        ["1A", "1B", "1C", "2A", "2B", "2C"]
                        if h_15_ui["contact_scope"] == "directional_6_seg"
                        else ["0", "1", "2", "3"]
                    )
                    self.assertEqual(
                        sorted(views_cfg["comparison"]["contacts"].keys()),
                        exp_comp_cids,
                    )
                    for d_k in ("behnke", "strelow", "busch"):
                        if d_k in views_cfg:
                            self.assertEqual(
                                sorted(views_cfg[d_k]["contacts"].keys()),
                                ["1A", "1B", "1C", "2A", "2B", "2C"],
                            )
                    for r_k in (
                        "strelow_ring",
                        "muller_ring",
                        "behnke_ring_normalized",
                    ):
                        if r_k in views_cfg:
                            self.assertEqual(
                                sorted(views_cfg[r_k]["contacts"].keys()),
                                ["0", "1", "2", "3"],
                            )
                            self.assertFalse(views_cfg[r_k]["theta"]["valid"])

            set_ui_lang("en")
            # Exercise archived cross-scope _resolve_algo_scope (with and without mode_views)
            h_seg_arch_mv = copy.deepcopy(
                proc.prepare_monopolar_review_ranking(
                    [rec_15],
                    params={
                        "method": "comparison",
                        "feature_mode": "raw_beta",
                        "experimental_extensions_enabled": True,
                    },
                    raw_json=_lead_raw_json(left_model="B33005"),
                )["hemispheres"]["Left"]
            )
            h_seg_arch_mv["visible_modes"] = [
                "comparison",
                "behnke",
                "strelow",
                "busch",
                "behnke_ring_normalized",
            ]
            html_arch_mv_seg = dv._build_mcr_interactive_html_component(
                h_seg_arch_mv, key_prefix="arch_mv_seg"
            )
            self.assertIn("behnke_ring_normalized", html_arch_mv_seg)

            h_ring_arch_mv = copy.deepcopy(
                proc.prepare_monopolar_review_ranking(
                    [rec_15],
                    params={
                        "method": "behnke_ring_normalized",
                        "feature_mode": "raw_beta",
                        "experimental_extensions_enabled": True,
                    },
                    raw_json=_lead_raw_json(left_model="B33005"),
                )["hemispheres"]["Left"]
            )
            h_ring_arch_mv["visible_modes"] = [
                "comparison",
                "strelow_ring",
                "muller_ring",
                "behnke_ring_normalized",
                "behnke",
            ]
            html_arch_mv_ring = dv._build_mcr_interactive_html_component(
                h_ring_arch_mv, key_prefix="arch_mv_ring"
            )
            self.assertIn('data-algo="behnke"', html_arch_mv_ring)

            h_seg_nomv = copy.deepcopy(h_seg_arch_mv)
            h_seg_nomv.pop("mode_views", None)
            h_seg_nomv["agreement"] = {"available_method_ids": []}
            for d_m in ("behnke", "strelow", "busch"):
                h_seg_nomv["methods"][d_m]["status"] = "missing_inputs"
            html_nomv_seg = dv._build_mcr_interactive_html_component(
                h_seg_nomv, key_prefix="nomv_seg"
            )
            self.assertIn("behnke_ring_normalized", html_nomv_seg)

            h_ring_nomv = copy.deepcopy(
                proc.prepare_monopolar_review_ranking(
                    [base_rec],
                    params={
                        "method": "behnke_ring_normalized",
                        "feature_mode": "raw_beta",
                        "experimental_extensions_enabled": True,
                    },
                    raw_json=_lead_raw_json(left_model="B33005"),
                )["hemispheres"]["Left"]
            )
            h_ring_nomv.pop("mode_views", None)
            h_ring_nomv_fb = copy.deepcopy(h_ring_nomv)
            h_ring_nomv_fb.pop("visible_modes", None)
            html_nomv_ring_fb = dv._build_mcr_interactive_html_component(
                h_ring_nomv_fb, key_prefix="nomv_ring_fb"
            )
            self.assertIn("behnke_ring_normalized", html_nomv_ring_fb)
            h_ring_nomv["visible_modes"] = [
                "comparison",
                "strelow_ring",
                "muller_ring",
                "behnke_ring_normalized",
                "behnke",
            ]
            html_nomv_ring = dv._build_mcr_interactive_html_component(
                h_ring_nomv, key_prefix="nomv_ring"
            )
            self.assertIn('data-algo="behnke"', html_nomv_ring)

            # 4. TD-UI-02, TD-UI-03, TD-I18N-01: Muller tree, fail-closed, i18n
            rec_6r = _synth_bipolar_record(
                {
                    "0-1": {"tones": [(20.0, 2.0)]},
                    "0-2": {"tones": [(20.0, 9.0)]},
                    "0-3": {"tones": [(20.0, 3.0)]},
                    "1-2": {"tones": [(20.0, 4.0)]},
                    "1-3": {"tones": [(20.0, 5.0)]},
                    "2-3": {"tones": [(20.0, 3.0)]},
                },
                hemi="Left",
            )
            h_mul = proc.prepare_monopolar_review_ranking(
                [rec_6r],
                params={"method": "muller_ring", "feature_mode": "raw_beta"},
                raw_json=_lead_raw_json(left_model="3389"),
            )["hemispheres"]["Left"]
            tree_res = h_mul["methods"]["muller_ring"]["decision_tree"]
            self.assertTrue(tree_res["candidates_are_unordered"])
            self.assertEqual(
                tree_res["candidate_set"], tree_res["selected_contacts"]
            )
            mul_caps: list[str] = []
            with (
                patch.object(st, "session_state", {}),
                patch.object(
                    st,
                    "caption",
                    side_effect=lambda msg, *a, **k: mul_caps.append(str(msg)),
                ),
            ):
                dv.display_monopolar_review_ranking(
                    {"hemispheres": {"Left": h_mul}}, key_prefix="mul_ok"
                )
                h_mul_empty_dt = copy.deepcopy(h_mul)
                h_mul_empty_dt["methods"]["muller_ring"]["decision_tree"] = {
                    "selection_path": ["S1"],
                    "elimination_path": ["E1"],
                    "candidate_set": [],
                    "selected_contacts": [],
                }
                dv.display_monopolar_review_ranking(
                    {"hemispheres": {"Left": h_mul_empty_dt}},
                    key_prefix="mul_empty_dt",
                )
            sel_caps = [c for c in mul_caps if "Online Decision Tree" in c]
            self.assertGreaterEqual(len(sel_caps), 2)
            for c_txt in sel_caps:
                self.assertIn("Unordered Candidates", c_txt)
                self.assertNotIn("Rank #1:", c_txt)
                self.assertNotIn("Rank #2:", c_txt)

            # TD-UI-03: Fail-closed Muller procedure figure on malformed inputs
            z4 = np.zeros((4, 4), dtype=float)
            bad_pmat_cases: list[Any] = [
                None,
                {"row_labels": ["0", "1"], "col_labels": ["3", "2", "1", "0"]},
                {"arr_4x4": z4, "arr3_row_col_4x4": z4, "arr4_diag_4x4": None},
                {
                    "arr_4x4": [["bad"]],
                    "arr3_row_col_4x4": z4,
                    "arr4_diag_4x4": z4,
                    "arr_tot_4x4": z4,
                },
                {
                    "arr_4x4": np.zeros((3, 3)),
                    "arr3_row_col_4x4": z4,
                    "arr4_diag_4x4": z4,
                    "arr_tot_4x4": z4,
                },
                {
                    "arr_4x4": np.full((4, 4), np.nan),
                    "arr3_row_col_4x4": z4,
                    "arr4_diag_4x4": z4,
                    "arr_tot_4x4": z4,
                },
            ]
            for bad_pm in bad_pmat_cases:
                fig_bad = DataView._build_mcr_muller_procedure_figure(
                    {
                        "methods": {
                            "muller_ring": {
                                "status": "available",
                                "pattern_matrices": bad_pm,
                            }
                        }
                    }
                )
                self.assertEqual(len(fig_bad.data), 0)
                self.assertIn(
                    "Muller pattern matrices unavailable",
                    fig_bad.layout.annotations[0].text,
                )

            # Valid legacy keys with omitted row_labels/col_labels
            fig_leg_pm = DataView._build_mcr_muller_procedure_figure(
                {
                    "methods": {
                        "muller_ring": {
                            "status": "available",
                            "pattern_matrices": {
                                "Arr": z4,
                                "Arr3": z4 + 1.0,
                                "Arr4": z4 - 0.5,
                                "Arr_tot": z4 + 1.0,
                            },
                        }
                    }
                }
            )
            self.assertEqual(len(fig_leg_pm.data), 4)

            # TD-I18N-01: Categorical ticktext localization round-trip
            fig_mul_loc = DataView._build_mcr_muller_procedure_figure(h_mul)
            for lang_c in ("zh", "de", "en"):
                localize_plotly_figure(fig_mul_loc, lang=lang_c)
                self.assertEqual(
                    list(fig_mul_loc.layout.xaxis.ticktext),
                    [
                        tr_text(f"Ring {c}", lang=lang_c)
                        for c in ("3", "2", "1", "0")
                    ],
                )
            fig_mixed_tt = go.Figure(go.Scatter(x=[0, 1], y=[0, 1]))
            fig_mixed_tt.update_xaxes(
                tickmode="array", tickvals=[0, 1], ticktext=[1, "Ring 0"]
            )
            fig_mixed_tt.update_yaxes(
                tickmode="array", tickvals=[0, 1], ticktext=[10, 20]
            )
            localize_plotly_figure(fig_mixed_tt, lang="zh")
            self.assertEqual(
                list(fig_mixed_tt.layout.xaxis.ticktext),
                [1, tr_text("Ring 0", lang="zh")],
            )
        finally:
            set_ui_lang(prev_lang)

    def test_strelow_ring_mixed_routing_and_outer_ring_check_ux(self) -> None:
        """Verify strelow_ring switches mixed surveys to ring_4 and 4-Ring Check badge."""
        fs = 250.0
        t = np.arange(0.0, 8.0, 1.0 / fs)
        s_beta = np.sin(2.0 * np.pi * 20.0 * t)
        s_bg = 0.05 * np.sin(2.0 * np.pi * 7.0 * t)

        # Mixed 18-pair directional survey where distal Ring 0 dominates (0-1, 0-2, 0-3 high)
        rec_outer0: dict[str, Any] = {
            "0-1-Left": {
                "TimeDomainData": 8.0 * s_beta + s_bg,
                "SampleRateInHz": fs,
            },
            "0-2-Left": {
                "TimeDomainData": 7.0 * s_beta + s_bg,
                "SampleRateInHz": fs,
            },
            "0-3-Left": {
                "TimeDomainData": 6.5 * s_beta + s_bg,
                "SampleRateInHz": fs,
            },
            "1-2-Left": {
                "TimeDomainData": 2.0 * s_beta + s_bg,
                "SampleRateInHz": fs,
            },
            "1-3-Left": {
                "TimeDomainData": 1.5 * s_beta + s_bg,
                "SampleRateInHz": fs,
            },
            "2-3-Left": {
                "TimeDomainData": 1.0 * s_beta + s_bg,
                "SampleRateInHz": fs,
            },
            "1A-1B-Left": {
                "TimeDomainData": 3.2 * s_beta + s_bg,
                "SampleRateInHz": fs,
            },
            "1B-1C-Left": {
                "TimeDomainData": 2.1 * s_beta + s_bg,
                "SampleRateInHz": fs,
            },
            "1A-1C-Left": {
                "TimeDomainData": 2.6 * s_beta + s_bg,
                "SampleRateInHz": fs,
            },
            "2A-2B-Left": {
                "TimeDomainData": 1.4 * s_beta + s_bg,
                "SampleRateInHz": fs,
            },
            "2B-2C-Left": {
                "TimeDomainData": 1.2 * s_beta + s_bg,
                "SampleRateInHz": fs,
            },
            "2A-2C-Left": {
                "TimeDomainData": 1.3 * s_beta + s_bg,
                "SampleRateInHz": fs,
            },
            "1A-2A-Left": {
                "TimeDomainData": 2.8 * s_beta + s_bg,
                "SampleRateInHz": fs,
            },
            "1B-2B-Left": {
                "TimeDomainData": 1.9 * s_beta + s_bg,
                "SampleRateInHz": fs,
            },
            "1C-2C-Left": {
                "TimeDomainData": 1.6 * s_beta + s_bg,
                "SampleRateInHz": fs,
            },
        }
        # 1. Default 6-segment ranking keeps 6 segments and flags outer_ring_check on Ring 0
        res_6seg = DataProcessor.prepare_monopolar_review_ranking(
            [rec_outer0],
            params={
                "field_name": "mcr_outer0",
                "method": "comparison",
                "feature_mode": "raw_beta",
                "lead_model_overrides": {"Left": "B33005"},
            },
        )
        h_6seg = res_6seg["hemispheres"]["Left"]
        self.assertEqual(h_6seg["contact_scope"], "directional_6_seg")
        self.assertTrue(h_6seg["outer_ring_check"]["triggered"])
        self.assertEqual(h_6seg["outer_ring_check"]["outer_contact"], "0")
        self.assertEqual(
            h_6seg["outer_ring_check"]["supporting_methods"],
            ["strelow_ring", "muller_ring"],
        )

        # 2. Selecting strelow_ring on the same mixed survey switches to 4-ring scope
        res_sring = DataProcessor.prepare_monopolar_review_ranking(
            [rec_outer0],
            params={
                "field_name": "mcr_sring",
                "method": "strelow_ring",
                "feature_mode": "raw_beta",
                "lead_model_overrides": {"Left": "B33005"},
            },
        )
        h_sring = res_sring["hemispheres"]["Left"]
        self.assertEqual(h_sring["contact_scope"], "ring_4")
        self.assertEqual(h_sring["active_single_method"], "strelow_ring")
        self.assertEqual(h_sring["top1_contact"], "0")
        self.assertFalse(h_sring["outer_ring_check"]["triggered"])
        self.assertEqual(h_sring["top1_adbs_contact"], "1")
        self.assertIsNotNone(h_sring["adbs_retention_pct"])

        # 3. Render both 6-seg (with 4-Ring Check badge) and 4-ring (with Home-Monitor Alternative)
        dv = DataView()
        captured_md: list[str] = []
        captured_cap: list[str] = []
        with (
            patch.object(st, "session_state", {}),
            patch.object(
                st,
                "markdown",
                side_effect=lambda s, *a, **k: captured_md.append(str(s)),
            ),
            patch.object(
                st,
                "caption",
                side_effect=lambda s, *a, **k: captured_cap.append(str(s)),
            ),
        ):
            dv.display_monopolar_review_ranking(res_6seg, key_prefix="ux_6seg")
            dv.display_monopolar_review_ranking(
                {**res_6seg, "flagged_contacts_by_hemi": {"Left": {"0": 9500}}},
                key_prefix="ux_6seg_imp",
            )
            dv.display_monopolar_review_ranking(
                res_sring, key_prefix="ux_4ring"
            )
        self.assertTrue(
            any(
                "4-Ring Check: Outer Ring 0 ranked 1st" in m
                for m in captured_md
            )
        )
        self.assertTrue(
            any(
                "Home-Monitor Alternative: Ring 1 retains" in c
                for c in captured_cap
            )
        )

        # 4. Verify Ring-Only SVG in Ring Mode on B33005 + explicit rings_only
        # visible_modes + Step-2 local estimator switcher (s2_behnke/strelow/busch)
        res_rings_only = DataProcessor.prepare_monopolar_review_ranking(
            [rec_outer0],
            params={
                "field_name": "mcr_ronly",
                "method": "strelow_ring",
                "contact_scope": "rings_only",
                "feature_mode": "raw_beta",
                "lead_model_overrides": {"Left": "B33005"},
            },
        )
        h_ronly = res_rings_only["hemispheres"]["Left"]
        self.assertEqual(
            h_ronly["visible_modes"],
            ["comparison", "strelow_ring", "muller_ring"],
        )
        html_ring = dv._build_mcr_interactive_html_component(
            h_ronly, "svg_ring_chk"
        )
        html_dir = dv._build_mcr_interactive_html_component(
            h_6seg, "svg_dir_chk"
        )
        m_def_ring = re.search(
            r"const defaultSvgMarkup = (\".*?\");", html_ring
        )
        m_def_dir = re.search(r"const defaultSvgMarkup = (\".*?\");", html_dir)
        self.assertIsNotNone(m_def_ring)
        self.assertIsNotNone(m_def_dir)
        assert m_def_ring is not None and m_def_dir is not None
        self.assertIn(
            "Omnidirectional Ring Field", json.loads(m_def_ring.group(1))
        )
        self.assertNotIn("data-wheel-title", json.loads(m_def_ring.group(1)))
        self.assertIn("data-wheel-title", json.loads(m_def_dir.group(1)))
        m_tpls_dir = re.search(r"const svgTemplates = (\{.*?\});", html_dir)
        self.assertIsNotNone(m_tpls_dir)
        assert m_tpls_dir is not None
        tpls_parsed = json.loads(m_tpls_dir.group(1))
        self.assertIn("Omnidirectional Ring Field", tpls_parsed["ring"])
        self.assertIn("data-wheel-title", tpls_parsed["dir"])

        rec_s2_all = _synth_bipolar_record(
            {
                p: {"tones": [(20.0, 5.0)]}
                for p in (
                    "0-2",
                    "1-3",
                    "1A-1B",
                    "1B-1C",
                    "1A-1C",
                    "2A-2B",
                    "2B-2C",
                    "2A-2C",
                    "1A-2A",
                    "1B-2B",
                    "1C-2C",
                )
            },
            hemi="Left",
        )
        res_6seg_f = DataProcessor.prepare_monopolar_review_ranking(
            [rec_s2_all],
            params={
                "field_name": "mcr_outer0_f",
                "method": "comparison",
                "feature_mode": "raw_beta",
                "lead_model_overrides": {"Left": "B33005"},
            },
        )
        s2_ss: dict[str, Any] = {}
        with (
            patch.object(st, "session_state", s2_ss),
            patch.object(
                st,
                "segmented_control",
                side_effect=lambda *a, **k: s2_ss.get(k.get("key", "")),
            ),
        ):
            for s2_val in ("s2_behnke", "s2_strelow", "s2_busch"):
                s2_ss["ux_s2_step2_m_pill_Left"] = s2_val
                dv.display_monopolar_review_ranking(
                    res_6seg_f, key_prefix="ux_s2"
                )
            with patch.object(
                st, "segmented_control", side_effect=lambda *a, **k: None
            ):
                s2_ss.pop("ux_s2_step2_m_pill_Left", None)
                dv.display_monopolar_review_ranking(
                    res_6seg_f, key_prefix="ux_s2"
                )

    def test_scope_pure_matrix_and_dynamic_ring_agreement_contracts(
        self,
    ) -> None:
        """Verify 1:1 scope-pure matrices, dynamic 2/2 ring agreement, and i18n export."""
        dv = DataView()
        proc = DataProcessor()
        full_15 = _synth_bipolar_record(
            {
                "0-1": {"tones": [(20.0, 12.0)]},
                "1-2": {"tones": [(20.0, 4.0)]},
                "2-3": {"tones": [(20.0, 2.0)]},
                "0-2": {"tones": [(20.0, 7.0)]},
                "1-3": {"tones": [(20.0, 3.0)]},
                "0-3": {"tones": [(20.0, 8.0)]},
                "1A-1B": {"tones": [(20.0, 9.0)]},
                "1B-1C": {"tones": [(20.0, 3.0)]},
                "1A-1C": {"tones": [(20.0, 8.0)]},
                "2A-2B": {"tones": [(20.0, 4.0)]},
                "2B-2C": {"tones": [(20.0, 2.0)]},
                "2A-2C": {"tones": [(20.0, 3.0)]},
                "1A-2A": {"tones": [(20.0, 9.0)]},
                "1B-2B": {"tones": [(20.0, 3.0)]},
                "1C-2C": {"tones": [(20.0, 2.0)]},
            },
            hemi="Left",
        )

        # 1. 6-Segment matrix excludes ring methods even when experimental=True
        res_seg_off = proc.prepare_monopolar_review_ranking(
            [full_15],
            params={
                "method": "comparison",
                "feature_mode": "raw_beta",
                "experimental_extensions_enabled": False,
                "lead_model_overrides": {"Left": "B33005"},
            },
        )
        res_seg_on = proc.prepare_monopolar_review_ranking(
            [full_15],
            params={
                "method": "comparison",
                "feature_mode": "raw_beta",
                "experimental_extensions_enabled": True,
                "lead_model_overrides": {"Left": "B33005"},
            },
        )
        h_seg_off = res_seg_off["hemispheres"]["Left"]
        h_seg_on = res_seg_on["hemispheres"]["Left"]
        self.assertEqual(h_seg_off["agreement"], h_seg_on["agreement"])
        self.assertEqual(
            h_seg_on["visible_modes"],
            ["comparison", "behnke", "strelow", "busch"],
        )
        html_seg_on = dv._build_mcr_interactive_html_component(
            h_seg_on, "sp_seg_on"
        )
        for dm in ("behnke", "strelow", "busch"):
            self.assertIn(f'data-method-row="{dm}"', html_seg_on)
            self.assertIn(f'data-algo="{dm}"', html_seg_on)
        self.assertNotIn('data-method-row="muller_ring"', html_seg_on)
        self.assertNotIn(
            'data-method-row="behnke_ring_normalized"', html_seg_on
        )
        self.assertNotIn("mcr-matrix-row--exp-divider", html_seg_on)
        self.assertNotIn('data-algo="behnke_ring_normalized"', html_seg_on)
        self.assertNotIn('data-algo="muller_ring"', html_seg_on)
        self.assertNotIn('data-algo="strelow_ring"', html_seg_on)
        for row_s in h_seg_on["contact_rows"]:
            self.assertNotIn("Mul:", row_s["per_method_ranks_str"])
            self.assertNotIn("BehRing", row_s["per_method_ranks_str"])

        # 2. 4-Ring scope: 2/2 when OFF vs dynamic 3/3 (incl. Experimental) when ON
        res_ring_off = proc.prepare_monopolar_review_ranking(
            [full_15],
            params={
                "method": "comparison",
                "contact_scope": "rings_only",
                "feature_mode": "raw_beta",
                "experimental_extensions_enabled": False,
                "lead_model_overrides": {"Left": "B33005"},
            },
        )
        res_ring_on = proc.prepare_monopolar_review_ranking(
            [full_15],
            params={
                "method": "comparison",
                "contact_scope": "rings_only",
                "feature_mode": "raw_beta",
                "experimental_extensions_enabled": True,
                "lead_model_overrides": {"Left": "B33005"},
            },
        )
        h_ring_off = res_ring_off["hemispheres"]["Left"]
        h_ring_on = res_ring_on["hemispheres"]["Left"]
        self.assertEqual(
            h_ring_off["visible_modes"],
            ["comparison", "strelow_ring", "muller_ring"],
        )
        self.assertEqual(
            h_ring_on["visible_modes"],
            [
                "comparison",
                "strelow_ring",
                "muller_ring",
                "behnke_ring_normalized",
            ],
        )
        self.assertEqual(
            h_ring_off["agreement"]["presentation_label"], "2/2 methods agree"
        )
        self.assertFalse(h_ring_off["agreement"]["includes_experimental"])
        self.assertEqual(
            h_ring_off["agreement"]["exploratory_aggregate"][
                "included_method_ids"
            ],
            ["strelow_ring", "muller_ring"],
        )
        self.assertEqual(
            h_ring_on["agreement"]["presentation_label"],
            "3/3 methods agree (incl. Experimental)",
        )
        self.assertTrue(h_ring_on["agreement"]["includes_experimental"])
        self.assertEqual(
            h_ring_on["agreement"]["exploratory_aggregate"][
                "included_method_ids"
            ],
            ["strelow_ring", "muller_ring", "behnke_ring_normalized"],
        )
        self.assertEqual(h_ring_on["agreement"]["agreed_contact"], "0")
        self.assertEqual(h_ring_on["top1_contact"], "0")
        self.assertEqual(h_ring_on["top1_adbs_contact"], "1")
        self.assertEqual(
            h_ring_on["export_identity"]["protocol_id"],
            "ring_method_comparison_v2",
        )
        html_ring_off = dv._build_mcr_interactive_html_component(
            h_ring_off, "sp_ring_off"
        )
        html_ring_on = dv._build_mcr_interactive_html_component(
            h_ring_on, "sp_ring_on"
        )
        for c_id in ("0", "1", "2", "3"):
            self.assertIn(f'<th scope="col">{c_id}</th>', html_ring_on)
        for rm in ("strelow_ring", "muller_ring"):
            self.assertIn(f'data-method-row="{rm}"', html_ring_off)
            self.assertIn(f'data-method-row="{rm}"', html_ring_on)
        self.assertNotIn("mcr-matrix-row--exp-divider", html_ring_off)
        self.assertNotIn(
            'data-method-row="behnke_ring_normalized"', html_ring_off
        )
        self.assertNotIn('data-algo="behnke_ring_normalized"', html_ring_off)
        self.assertIn("mcr-matrix-row--exp-divider", html_ring_on)
        self.assertIn(
            "Experimental Extension (included while Experimental extensions "
            "are enabled)",
            html_ring_on,
        )
        self.assertIn('data-method-row="behnke_ring_normalized"', html_ring_on)
        self.assertIn('data-algo="behnke_ring_normalized"', html_ring_on)
        self.assertIn("3/3 methods agree (incl. Experimental)", html_ring_on)
        for row_r in h_ring_on["contact_rows"]:
            self.assertIn("Strelow Ring", row_r["per_method_ranks_str"])
            self.assertIn("Muller Ring", row_r["per_method_ranks_str"])
            self.assertIn("Behnke Ring (Exp.)", row_r["per_method_ranks_str"])

        # Verify 2/2 available methods agree (incl. Experimental) when 1 of 3 is unavailable
        ag_avail_exp = DataProcessor.compute_method_agreement(
            {
                "strelow_ring": {
                    "status": "missing_inputs",
                    "evidence_class": "published_projection",
                },
                "muller_ring": {
                    "status": "available",
                    "evidence_class": "published_projection",
                    "unique_top_contact": "0",
                    "top_contacts": ["0"],
                    "relative_scores": {
                        "0": 100.0,
                        "1": 60.0,
                        "2": 40.0,
                        "3": 20.0,
                    },
                },
                "behnke_ring_normalized": {
                    "status": "available",
                    "evidence_class": "experimental_extension",
                    "unique_top_contact": "0",
                    "top_contacts": ["0"],
                    "relative_scores": {
                        "0": 100.0,
                        "1": 70.0,
                        "2": 50.0,
                        "3": 30.0,
                    },
                },
            },
            ("strelow_ring", "muller_ring", "behnke_ring_normalized"),
            ("0", "1", "2", "3"),
        )
        self.assertEqual(ag_avail_exp["status"], "available_unanimous")
        self.assertEqual(
            ag_avail_exp["presentation_label"],
            "2/2 available methods agree (incl. Experimental)",
        )

        # 3. 4-Ring 1-vs-1 split when OFF vs 2/3 majority (incl. Experimental) when ON
        rec_split_ring = _synth_bipolar_record(
            {
                "0-1": {"tones": [(20.0, 1.0)]},
                "1-2": {"tones": [(20.0, 1.0)]},
                "2-3": {"tones": [(20.0, 6.0)]},
                "0-2": {"tones": [(20.0, 1.0)]},
                "1-3": {"tones": [(20.0, 10.0)]},
                "0-3": {"tones": [(20.0, 9.0)]},
            },
            hemi="Left",
        )
        res_ring_split_off = proc.prepare_monopolar_review_ranking(
            [rec_split_ring],
            params={
                "method": "comparison",
                "feature_mode": "raw_beta",
                "experimental_extensions_enabled": False,
                "lead_model_overrides": {"Left": "3389"},
            },
        )
        self.assertEqual(
            res_ring_split_off["hemispheres"]["Left"]["agreement"][
                "presentation_label"
            ],
            "No contact consensus",
        )
        res_ring_split = proc.prepare_monopolar_review_ranking(
            [rec_split_ring],
            params={
                "method": "comparison",
                "feature_mode": "raw_beta",
                "experimental_extensions_enabled": True,
                "lead_model_overrides": {"Left": "3389"},
            },
        )
        h_split = res_ring_split["hemispheres"]["Left"]
        self.assertEqual(
            h_split["agreement"]["presentation_label"],
            "2/3 methods agree (incl. Experimental)",
        )
        self.assertEqual(h_split["agreement"]["agreed_contact"], "3")
        self.assertEqual(
            h_split["agreement"]["dissenting_votes"], {"muller_ring": "2"}
        )
        captured_md: list[str] = []
        captured_cap: list[str] = []
        captured_exp: list[str] = []
        orig_md = st.markdown
        orig_cap = st.caption
        orig_exp = st.expander

        def _rec_md(body: Any, *a: Any, **kw: Any) -> Any:
            captured_md.append(str(body))
            return orig_md(body, *a, **kw)

        def _rec_cap(body: Any, *a: Any, **kw: Any) -> Any:
            captured_cap.append(str(body))
            return orig_cap(body, *a, **kw)

        def _rec_exp(label: Any, *a: Any, **kw: Any) -> Any:
            captured_exp.append(str(label))
            return orig_exp(label, *a, **kw)

        with (
            patch.object(st, "session_state", {}),
            patch.object(st, "markdown", side_effect=_rec_md),
            patch.object(st, "caption", side_effect=_rec_cap),
            patch.object(st, "expander", side_effect=_rec_exp),
        ):
            dv.display_monopolar_review_ranking(
                res_ring_off, key_prefix="sp_rk_off"
            )
            dv.display_monopolar_review_ranking(
                res_ring_on, key_prefix="sp_rk_on"
            )
            dv.display_monopolar_review_ranking(
                res_ring_split_off, key_prefix="sp_rk_split_off"
            )
            dv.display_monopolar_review_ranking(
                res_ring_split, key_prefix="sp_rk_split"
            )
            res_bn_dissent = copy.deepcopy(res_ring_split)
            res_bn_dissent["hemispheres"]["Left"]["top2_source"] = (
                "dissenting_top1:behnke_ring_normalized"
            )
            dv.display_monopolar_review_ranking(
                res_bn_dissent, key_prefix="sp_rk_bn_dis"
            )
            res_sr_dissent = copy.deepcopy(res_ring_split)
            res_sr_dissent["hemispheres"]["Left"]["top2_source"] = (
                "dissenting_top1:strelow_ring"
            )
            dv.display_monopolar_review_ranking(
                res_sr_dissent, key_prefix="sp_rk_sr_dis"
            )
            res_fb_dissent = copy.deepcopy(res_ring_split)
            res_fb_dissent["hemispheres"]["Left"]["top2_source"] = (
                "dissenting_top1:custom_ring"
            )
            dv.display_monopolar_review_ranking(
                res_fb_dissent, key_prefix="sp_rk_fb_dis"
            )

        self.assertFalse(
            any(
                "Behnke-derived normalized ring estimate — Experimental "
                "(Clinical validation not established)" in lbl
                for lbl in captured_exp
            )
        )
        joined_md = "\n".join(captured_md)
        joined_cap = "\n".join(captured_cap)
        self.assertIn("Dissenting #1 (Muller)", joined_md)
        self.assertIn("Dissenting #1 (Behnke Ring (Exp.))", joined_md)
        self.assertIn("Dissenting #1 (Strelow Ring)", joined_md)
        self.assertIn("Dissenting #1 (Custom Ring)", joined_md)
        self.assertNotIn("Muller_ring", joined_md)
        self.assertNotIn("Strelow_ring", joined_md)
        self.assertNotIn("Behnke_ring_normalized", joined_md)
        self.assertNotIn("strelow_ring=", joined_cap)
        self.assertNotIn("muller_ring=", joined_cap)
        self.assertIn("Strelow Ring=3, Muller=2", joined_cap)

        # 4. EN / DE / ZH report exporter & EMR note translate both 2/2 and 3/3 (incl. Experimental)
        mock_model = MagicMock()
        mock_model.patient_info = {"Diagnosis": "Parkinson's Disease"}
        mock_model.dev_info = {"Neurostimulator": "Percept PC"}
        mock_model.lead_config_info = {"Left": "Medtronic 3389"}
        mock_model._akku_info = {"Battery Percentage": "92%"}
        mock_model._lead_config_info = {"Left": "Medtronic 3389"}
        mock_model._json_data = _lead_raw_json(left_model="3389")
        exp_ctx_22 = {
            "selected_data": ["BrainSense Survey"],
            "streaming": {
                "BrainSense Survey": {
                    "mcr_params": {
                        "method": "comparison",
                        "contact_scope": "rings_only",
                    }
                }
            },
            "precomputed_plot_data": {
                "BrainSense Survey": {
                    "mcr_data": res_ring_off,
                    "mcr_ranking": res_ring_off,
                    "active_mcr_params": {
                        "f_band": (13.0, 30.0),
                        "method": (
                            "Multi-Method Comparison & Agreement (Default)"
                        ),
                        "feature_mode": "raw_beta",
                    },
                }
            },
        }
        exp_ctx_33_exp = {
            "selected_data": ["BrainSense Survey"],
            "streaming": {
                "BrainSense Survey": {
                    "mcr_params": {
                        "method": "comparison",
                        "contact_scope": "rings_only",
                        "experimental_extensions_enabled": True,
                    }
                }
            },
            "precomputed_plot_data": {
                "BrainSense Survey": {
                    "mcr_data": res_ring_on,
                    "mcr_ranking": res_ring_on,
                    "active_mcr_params": {
                        "f_band": (13.0, 30.0),
                        "method": (
                            "Multi-Method Comparison & Agreement (Default)"
                        ),
                        "feature_mode": "raw_beta",
                        "experimental_extensions_enabled": True,
                    },
                }
            },
        }
        emr_ring_on = DataProcessor.generate_clinical_emr_note_summary(
            model=mock_model, export_context=exp_ctx_33_exp
        )
        self.assertIn("behnke_ring_normalized=0", emr_ring_on["emr_plain_text"])
        prev_lang = get_ui_lang()
        try:
            for lc, exp_ag_str, exp_ag33_str in (
                (
                    "en",
                    "2/2 methods agree",
                    "3/3 methods agree (incl. Experimental)",
                ),
                (
                    "de",
                    "2/2 Methoden stimmen überein",
                    "3/3 Methoden stimmen überein (inkl. experimentell)",
                ),
                (
                    "zh",
                    "2/2 方法一致",
                    "3/3 方法一致（含实验性扩展）",
                ),
            ):
                set_ui_lang(lc)
                html_r = ClinicalReportExporter.generate_readonly_html_report(
                    model=mock_model, export_context=exp_ctx_22
                ).decode("utf-8")
                self.assertIn(exp_ag_str, html_r)
                emr_note_exp = (
                    ClinicalReportExporter.generate_emr_clinical_note(
                        mock_model, exp_ctx_33_exp, "", lang=lc
                    )
                )
                self.assertIn(exp_ag33_str, emr_note_exp)
                self.assertIn("behnke_ring_normalized: 0", emr_note_exp)
                html_r_exp = (
                    ClinicalReportExporter.generate_readonly_html_report(
                        model=mock_model, export_context=exp_ctx_33_exp
                    ).decode("utf-8")
                )
                self.assertIn(exp_ag33_str, html_r_exp)
                self.assertRegex(html_r_exp, r"behnke_ring_normalized(?:=|: )0")
        finally:
            set_ui_lang(prev_lang)


if __name__ == "__main__":
    unittest.main()
