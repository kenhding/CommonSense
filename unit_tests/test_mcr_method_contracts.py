"""Independent mathematical, eligibility, agreement, and consumer contracts for MCR."""

from __future__ import annotations

import copy
import json
import math
import os
import sys
from typing import Any
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

CUR_DIR = os.path.dirname(os.path.abspath(__file__))
APP_DIR = os.path.dirname(CUR_DIR)
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

import core.config as app_config
from core.config import (
    MEDTRONIC_LEAD_SPECS,
    resolve_lead_spec,
)
from core.i18n import get_ui_lang, set_ui_lang
from core.report_exporter import ClinicalReportExporter
from model import DataModel
from processor import DataProcessor
from view import DataView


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
        # Support explicit notation like "0-1" or "1-0" or "1A-1B"
        ch_full = f"{ch_code}-{hemi}"
        if "signal" in spec:
            sig = np.asarray(spec["signal"], dtype=float)
        else:
            # Deterministic multi-sine + smooth 1/f background so FOOOF & raw
            # Welch PSD both have clean, analytically predictable beta peaks.
            tones = spec.get("tones", [(20.0, 6.0)])
            sig = np.zeros_like(t_vec)
            # Small deterministic broadband 1/f sum across 2..61 Hz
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
    final_leads: list[dict[str, Any]] = []
    if left_model is not None:
        final_leads.append(
            {
                "Hemisphere": "HemisphereLocationDef.Left",
                "Model": left_model,
                "LeadLocation": left_target,
                "ElectrodeNumber": "0-3",
            }
        )
    if right_model is not None:
        final_leads.append(
            {
                "Hemisphere": "HemisphereLocationDef.Right",
                "Model": right_model,
                "LeadLocation": right_target,
                "ElectrodeNumber": "8-11",
            }
        )
    return {
        "PatientInformation": {
            "Initial": {
                "Diagnosis": f"DiagnosisDef.{diagnosis}" if diagnosis else "",
            },
            "Final": {
                "Diagnosis": f"DiagnosisDef.{diagnosis}" if diagnosis else "",
            },
        },
        "LeadConfiguration": {"Final": final_leads},
    }


def _expected_strelow_ring_raw(
    pair_vals: dict[str, float], d_mm: float
) -> dict[str, float]:
    """Independent closed-form Strelow-derived ring-level equation."""
    incident = {
        "0": (("01", 1.0 * d_mm), ("02", 2.0 * d_mm), ("03", 3.0 * d_mm)),
        "1": (("01", 1.0 * d_mm), ("12", 1.0 * d_mm), ("13", 2.0 * d_mm)),
        "2": (("02", 2.0 * d_mm), ("12", 1.0 * d_mm), ("23", 1.0 * d_mm)),
        "3": (("03", 3.0 * d_mm), ("13", 2.0 * d_mm), ("23", 1.0 * d_mm)),
    }
    out: dict[str, float] = {}
    for cid, pairs in incident.items():
        num = sum(pair_vals[p] / dist for p, dist in pairs)
        den = sum(1.0 / dist for _, dist in pairs)
        out[cid] = num / den
    return out


def _expected_behnke_6seg_raw(
    pair_vals: dict[str, float], d_mm: float, r_mm: float = 0.65
) -> dict[str, float]:
    """Independent closed-form Behnke 2025 supplementary inverse-square sum."""
    angles_deg = {"A": 0.0, "B": 120.0, "C": 240.0}
    contact_xyz: dict[str, tuple[float, float, float]] = {}
    for lvl_idx, lvl in enumerate(("1", "2"), start=1):
        z_mm = float(lvl_idx) * d_mm
        for d_lbl, ang in angles_deg.items():
            rad = math.radians(ang)
            contact_xyz[f"{lvl}{d_lbl}"] = (
                r_mm * math.cos(rad),
                r_mm * math.sin(rad),
                z_mm,
            )
    seg_pairs = (
        ("1A1B", "1A", "1B"),
        ("1A1C", "1A", "1C"),
        ("1B1C", "1B", "1C"),
        ("2A2B", "2A", "2B"),
        ("2A2C", "2A", "2C"),
        ("2B2C", "2B", "2C"),
        ("1A2A", "1A", "2A"),
        ("1B2B", "1B", "2B"),
        ("1C2C", "1C", "2C"),
    )
    mid_xyz: dict[str, tuple[float, float, float]] = {}
    for code, c1, c2 in seg_pairs:
        p1, p2 = contact_xyz[c1], contact_xyz[c2]
        mid_xyz[code] = (
            0.5 * (p1[0] + p2[0]),
            0.5 * (p1[1] + p2[1]),
            0.5 * (p1[2] + p2[2]),
        )
    raw: dict[str, float] = {}
    for cid, cpos in contact_xyz.items():
        total = 0.0
        for code, mpos in mid_xyz.items():
            dist_sq = (
                (cpos[0] - mpos[0]) ** 2
                + (cpos[1] - mpos[1]) ** 2
                + (cpos[2] - mpos[2]) ** 2
            )
            total += pair_vals[code] / dist_sq
        raw[cid] = total
    return raw


class TestMcrMethodContracts(unittest.TestCase):
    """Comprehensive independent contract suite for MCR v2."""

    def tearDown(self) -> None:
        set_ui_lang("en")

    # ── 1. Pure Ring-Level Estimator Contracts ───────────────────────────────
    def test_01_ring_estimator_incident_pairs_constant_and_hand_spectra(
        self,
    ) -> None:
        """Verify incident pairs, constant preservation, and unequal spectra."""
        # Constant input C = 17.5 across all 6 ring pairs must yield 17.5 on 0..3
        const_pairs = {p: 17.5 for p in ("01", "02", "03", "12", "13", "23")}
        for lead_code in ("3389", "3387", "3391"):
            res_c = DataProcessor.compute_strelow_ring_level_estimates(
                const_pairs, lead_code
            )
            self.assertEqual(res_c["status"], "available")
            self.assertEqual(res_c["protocol_id"], "strelow_derived_ring_v1")
            for cid in ("0", "1", "2", "3"):
                self.assertAlmostEqual(
                    res_c["raw_scores"][cid], 17.5, places=11
                )
                self.assertAlmostEqual(
                    res_c["relative_scores"][cid], 100.0, places=11
                )
                self.assertEqual(res_c["ranks"][cid], 1)
            self.assertEqual(res_c["top_contacts"], ["0", "1", "2", "3"])
            self.assertIsNone(res_c["unique_top_contact"])

        # Hand-calculated unequal spectra over frequency bins
        freqs = np.array([10.0, 15.0, 20.0, 25.0, 35.0], dtype=float)
        # In 13-30 Hz band (indices 1, 2, 3), mean values are 10, 20, 30, 40, 50, 60
        pair_spectra = {
            "01": np.array([99.0, 8.0, 10.0, 12.0, 99.0]),
            "02": np.array([99.0, 15.0, 20.0, 25.0, 99.0]),
            "03": np.array([99.0, 28.0, 30.0, 32.0, 99.0]),
            "12": np.array([99.0, 35.0, 40.0, 45.0, 99.0]),
            "13": np.array([99.0, 48.0, 50.0, 52.0, 99.0]),
            "23": np.array([99.0, 55.0, 60.0, 65.0, 99.0]),
        }
        band_means = {
            "01": 10.0,
            "02": 20.0,
            "03": 30.0,
            "12": 40.0,
            "13": 50.0,
            "23": 60.0,
        }
        spec_3387 = resolve_lead_spec("3387")
        assert spec_3387 is not None
        expected_raw = _expected_strelow_ring_raw(
            band_means, spec_3387.center_pitch_mm
        )
        res_u = DataProcessor.compute_strelow_ring_level_estimates(
            pair_spectra,
            "3387",
            freqs_hz=freqs,
            band_hz=(13.0, 30.0),
        )
        self.assertEqual(res_u["status"], "available")
        max_exp = max(expected_raw.values())
        for cid in ("0", "1", "2", "3"):
            self.assertAlmostEqual(
                res_u["raw_scores"][cid], expected_raw[cid], places=11
            )
            self.assertAlmostEqual(
                res_u["relative_scores"][cid],
                100.0 * expected_raw[cid] / max_exp,
                places=10,
            )
            # Verify each contact ONLY uses its 3 incident pairs
            inc_keys = set(res_u["linear_contributions"][cid].keys())
            expected_inc = {
                "0": {"01", "02", "03"},
                "1": {"01", "12", "13"},
                "2": {"02", "12", "23"},
                "3": {"03", "13", "23"},
            }[cid]
            self.assertEqual(inc_keys, expected_inc)
            self.assertAlmostEqual(
                sum(res_u["linear_contributions"][cid].values()),
                res_u["raw_scores"][cid],
                places=11,
            )
        # Contact 2 has (20/6 + 40/3 + 60/3) / (1/6 + 1/3 + 1/3) = (110/3)/(5/6)=44
        # Contact 3 has (30/9 + 50/6 + 60/3) / (1/9 + 1/6 + 1/3) = (190/6)/(11/18)=570/11=51.818...
        self.assertAlmostEqual(res_u["raw_scores"]["2"], 44.0, places=10)
        self.assertAlmostEqual(
            res_u["raw_scores"]["3"], 570.0 / 11.0, places=10
        )
        self.assertEqual(res_u["unique_top_contact"], "3")

    def test_02_ring_estimator_missing_virtual_reversed_and_duplicates(
        self,
    ) -> None:
        """Missing or virtual-only pairs fail closed; reversed & duplicates dedup."""
        # Missing 1 pair ("13") -> missing_inputs, all scores None
        incomplete = {
            "01": 10.0,
            "02": 20.0,
            "03": 30.0,
            "12": 40.0,
            "23": 50.0,
        }
        res_inc = DataProcessor.compute_strelow_ring_level_estimates(
            incomplete, "3389"
        )
        self.assertEqual(res_inc["status"], "missing_inputs")
        self.assertEqual(res_inc["missing_pairs"], ["13"])
        self.assertIsNone(res_inc["raw_scores"])
        self.assertIsNone(res_inc["relative_scores"])
        self.assertIsNone(res_inc["ranks"])
        self.assertIsNone(res_inc["unique_top_contact"])

        # Virtual proxy on 01/12/23 (e.g. IndefiniteStreaming KVL) rejected
        with_virtual = {
            "01": {"value": 10.0, "is_virtual": True},
            "02": {"value": 20.0, "is_virtual": False},
            "03": {"value": 30.0, "is_virtual": False},
            "12": {"value": 40.0, "is_virtual": True},
            "13": {"value": 50.0, "is_virtual": False},
            "23": {"value": 60.0, "is_virtual": True},
        }
        res_virt = DataProcessor.compute_strelow_ring_level_estimates(
            with_virtual, "3389"
        )
        self.assertEqual(res_virt["status"], "missing_inputs")
        self.assertEqual(res_virt["missing_pairs"], ["01", "12", "23"])
        self.assertIn("virtual_proxy_excluded", res_virt["reason_codes"])
        self.assertIsNone(res_virt["raw_scores"])

        # Reversed pair notation ("1-0", "3-2") & duplicate acquisition selection
        # Longer clean recording must win deterministically regardless of dict order
        dup_a = {
            "1-0": [
                {
                    "value": 999.0,
                    "duration_sec": 3.0,
                    "dt": "2026-05-01T10:00:00Z",
                    "sqc_clean": True,
                },
                {
                    "value": 10.0,
                    "duration_sec": 12.0,
                    "dt": "2026-05-01T10:01:00Z",
                    "sqc_clean": True,
                },
            ],
            "2-0": 20.0,
            "3-0": 30.0,
            "2-1": 40.0,
            "3-1": 50.0,
            "3-2": 60.0,
        }
        dup_b = {
            "0-1": list(reversed(dup_a["1-0"])),
            "0-2": 20.0,
            "0-3": 30.0,
            "1-2": 40.0,
            "1-3": 50.0,
            "2-3": 60.0,
        }
        res_da = DataProcessor.compute_strelow_ring_level_estimates(
            dup_a, "3389"
        )
        res_db = DataProcessor.compute_strelow_ring_level_estimates(
            dup_b, "3389"
        )
        self.assertEqual(res_da["status"], "available")
        self.assertEqual(res_da["raw_scores"], res_db["raw_scores"])
        exp_3389 = _expected_strelow_ring_raw(
            {
                "01": 10.0,
                "02": 20.0,
                "03": 30.0,
                "12": 40.0,
                "13": 50.0,
                "23": 60.0,
            },
            MEDTRONIC_LEAD_SPECS["3389"].center_pitch_mm,
        )
        for cid in ("0", "1", "2", "3"):
            self.assertAlmostEqual(
                res_da["raw_scores"][cid], exp_3389[cid], places=11
            )

    # ── 2. Hardware, Montage, Port Offset, Indication, & Compatibility ───────
    def test_03_hardware_catalog_ring_leads_and_directional_ring_mode(
        self,
    ) -> None:
        """Cover 3389/3387/3391, ALIC/OCD indication, and B33005/B33015 ring-only."""
        ring_amps = {
            "0-1": {"tones": [(20.0, 2.0)]},
            "0-2": {"tones": [(20.0, 3.0)]},
            "0-3": {"tones": [(20.0, 4.0)]},
            "1-2": {"tones": [(20.0, 8.0)]},
            "1-3": {"tones": [(20.0, 6.0)]},
            "2-3": {"tones": [(20.0, 5.0)]},
        }
        td_rec = [_synth_bipolar_record(ring_amps, hemi="Left")]

        # 3389, 3387, 3391 physical 4-ring leads
        for code, pitch in (("3389", 2.0), ("3387", 3.0), ("3391", 7.0)):
            diag = (
                "ObsessiveCompulsiveDisorder"
                if code == "3391"
                else "ParkinsonDisease"
            )
            tgt = "ALIC" if code == "3391" else "STN"
            r_json = _lead_raw_json(
                left_model=code, left_target=tgt, diagnosis=diag
            )
            out = DataProcessor.prepare_monopolar_review_ranking(
                td_rec,
                params={
                    "feature_mode": "raw_lin_spec",
                    "freq_band": (13.0, 30.0),
                },
                raw_json=r_json,
            )
            h_left = out["hemispheres"]["Left"]
            self.assertEqual(h_left["lead_type"], "ring_4")
            self.assertEqual(h_left["geometry_source"], "json_metadata")
            self.assertAlmostEqual(h_left["d_mm"], pitch)
            self.assertEqual(h_left["contact_scope"], "ring_4")
            self.assertEqual(h_left["view_title"], "Ring-contact ranking")
            self.assertEqual(
                h_left["methods"]["strelow_ring"]["status"], "available"
            )
            self.assertEqual(
                h_left["methods"]["muller_ring"]["status"], "available"
            )
            self.assertEqual(
                h_left["methods"]["busch"]["status"], "not_applicable"
            )
            self.assertIsNone(h_left["methods"]["busch"]["raw_scores"])
            self.assertNotEqual(
                h_left["methods"]["behnke"]["status"], "available"
            )
            self.assertIsNone(h_left["methods"]["behnke"]["raw_scores"])
            self.assertEqual(
                h_left["agreement"]["eligible_method_ids"],
                ["strelow_ring", "muller_ring"],
            )
            self.assertEqual(
                h_left["agreement"]["presentation_label"],
                "2/2 methods agree",
            )
            self.assertEqual(h_left["agreement"]["agreed_contact"], "2")
            self.assertIsNone(h_left.get("theta_cog_deg"))
            if code == "3391":
                ind_ctx = h_left["indication_context"]
                self.assertTrue(ind_ctx["requires_indication_caution"])
                self.assertIn("ALIC", ind_ctx["target"])

        # Directional B33005 & B33015 with ONLY ring recordings uploaded
        for dir_code in ("B33005", "B33015"):
            r_dir = _lead_raw_json(left_model=dir_code)
            out_d = DataProcessor.prepare_monopolar_review_ranking(
                td_rec,
                params={
                    "feature_mode": "raw_lin_spec",
                    "freq_band": (13.0, 30.0),
                },
                raw_json=r_dir,
            )
            hd = out_d["hemispheres"]["Left"]
            # Must preserve physical directional hardware identity!
            self.assertEqual(hd["lead_type"], "directional_1_3_3_1")
            self.assertEqual(hd["contact_scope"], "ring_4")
            self.assertEqual(
                hd["view_title"],
                "Ring-mode level estimate on a directional lead",
            )
            self.assertEqual(
                hd["methods"]["strelow_ring"]["status"], "available"
            )
            for dm in ("behnke", "strelow", "busch"):
                self.assertEqual(hd["methods"][dm]["status"], "missing_inputs")
                self.assertIn(
                    "missing_segment_recordings",
                    hd["methods"][dm]["reason_codes"],
                )
                self.assertIsNone(hd["methods"][dm]["raw_scores"])

    def test_04_unknown_conflicting_metadata_port_offsets_and_session_separation(
        self,
    ) -> None:
        """Verify unknown/conflicting lead gating, Right 8..11 offsets, and OFF/ON separation."""
        seg_amps = {
            "1A-1B": {"tones": [(20.0, 5.0)]},
            "1A-1C": {"tones": [(20.0, 4.0)]},
            "1B-1C": {"tones": [(20.0, 3.0)]},
            "2A-2B": {"tones": [(20.0, 6.0)]},
            "2A-2C": {"tones": [(20.0, 5.0)]},
            "2B-2C": {"tones": [(20.0, 4.0)]},
            "1A-2A": {"tones": [(20.0, 7.0)]},
            "1B-2B": {"tones": [(20.0, 3.0)]},
            "1C-2C": {"tones": [(20.0, 2.0)]},
        }
        td_seg = [_synth_bipolar_record(seg_amps, hemi="Left")]

        # 1) Unknown model -> unresolved geometry, measured spectra preserved, methods unavailable
        out_unk = DataProcessor.prepare_monopolar_review_ranking(
            td_seg,
            params={"feature_mode": "raw_lin_spec"},
            raw_json=_lead_raw_json(left_model="CUSTOM_UNKNOWN_LEAD_X"),
        )
        hu = out_unk["hemispheres"]["Left"]
        self.assertEqual(hu["lead_type"], "unknown")
        self.assertEqual(hu["geometry_source"], "unresolved")
        self.assertEqual(len(hu["bipolar_channels"]), 9)
        self.assertEqual(hu["agreement"]["status"], "unavailable")
        self.assertEqual(
            hu["agreement"]["presentation_label"], "Estimate unavailable"
        )
        for m_id in ("strelow_ring", "behnke", "strelow", "busch"):
            self.assertEqual(
                hu["methods"][m_id]["status"], "unsupported_protocol"
            )
            self.assertIsNone(hu["methods"][m_id]["raw_scores"])

        # User override resolves geometry and records provenance
        out_ovr = DataProcessor.prepare_monopolar_review_ranking(
            td_seg,
            params={
                "feature_mode": "raw_lin_spec",
                "lead_model_overrides": {"Left": "B33005"},
            },
            raw_json=_lead_raw_json(left_model="CUSTOM_UNKNOWN_LEAD_X"),
        )
        ho = out_ovr["hemispheres"]["Left"]
        self.assertEqual(ho["lead_type"], "directional_1_3_3_1")
        self.assertEqual(ho["geometry_source"], "user_override")
        self.assertEqual(ho["methods"]["behnke"]["status"], "available")

        # 2) Contradictory metadata: 3389 4-ring declared, segmented channels uploaded
        out_conf = DataProcessor.prepare_monopolar_review_ranking(
            td_seg,
            params={"feature_mode": "raw_lin_spec"},
            raw_json=_lead_raw_json(left_model="3389"),
        )
        hc = out_conf["hemispheres"]["Left"]
        self.assertEqual(hc["lead_type"], "conflicting")
        self.assertEqual(hc["geometry_source"], "conflicting_metadata")
        self.assertEqual(hc["agreement"]["status"], "unavailable")

        # 3) Right hemisphere port offset 8..11 + reversed notation
        right_ring = {
            "9-8": {"tones": [(20.0, 2.0)]},
            "10-8": {"tones": [(20.0, 4.0)]},
            "11-8": {"tones": [(20.0, 3.0)]},
            "9-10": {"tones": [(20.0, 7.0)]},
            "9-11": {"tones": [(20.0, 5.0)]},
            "10-11": {"tones": [(20.0, 6.0)]},
        }
        out_r = DataProcessor.prepare_monopolar_review_ranking(
            [_synth_bipolar_record(right_ring, hemi="Right")],
            params={"feature_mode": "raw_lin_spec"},
            raw_json=_lead_raw_json(left_model=None, right_model="3389"),
        )
        hr = out_r["hemispheres"]["Right"]
        self.assertEqual(hr["methods"]["strelow_ring"]["status"], "available")
        self.assertIsNotNone(
            hr["methods"]["strelow_ring"]["unique_top_contact"]
        )

        # 4) FirstPass OFF vs SecondPass ON & separate visits must NOT combine
        # Half of ring pairs in FirstPass OFF, other half in SecondPass ON -> neither has 6 pairs!
        rec_off = _synth_bipolar_record(
            {
                "0-1": {"tones": [(20.0, 4.0)]},
                "0-2": {"tones": [(20.0, 5.0)]},
                "0-3": {"tones": [(20.0, 6.0)]},
            },
            first_dt="2026-05-01T10:00:00Z",
            stim_status="OFF",
            amp_ma=0.0,
            record_key="Calibration FirstPass OFF",
        )
        rec_on = _synth_bipolar_record(
            {
                "1-2": {"tones": [(20.0, 7.0)]},
                "1-3": {"tones": [(20.0, 8.0)]},
                "2-3": {"tones": [(20.0, 9.0)]},
            },
            first_dt="2026-05-01T10:02:00Z",
            stim_status="ON",
            amp_ma=2.0,
            record_key="Calibration SecondPass ON",
        )
        out_mix = DataProcessor.prepare_monopolar_review_ranking(
            [rec_off, rec_on],
            params={"feature_mode": "raw_lin_spec"},
            raw_json=_lead_raw_json(left_model="3389"),
        )
        hm = out_mix["hemispheres"]["Left"]
        self.assertEqual(
            hm["methods"]["strelow_ring"]["status"], "missing_inputs"
        )
        self.assertIsNone(hm["methods"]["strelow_ring"]["raw_scores"])

        # Same timestamp proximity, OFF state, but two separate visit session IDs -> must NOT merge!
        rec_v1 = _synth_bipolar_record(
            {
                "0-1": {"tones": [(20.0, 4.0)]},
                "0-2": {"tones": [(20.0, 5.0)]},
                "0-3": {"tones": [(20.0, 6.0)]},
            },
            source_sid="visit_1",
            source_file="visit_1.json",
        )
        rec_v2 = _synth_bipolar_record(
            {
                "1-2": {"tones": [(20.0, 7.0)]},
                "1-3": {"tones": [(20.0, 8.0)]},
                "2-3": {"tones": [(20.0, 9.0)]},
            },
            source_sid="visit_2",
            source_file="visit_2.json",
        )
        out_vis = DataProcessor.prepare_monopolar_review_ranking(
            [rec_v1, rec_v2],
            params={"feature_mode": "raw_lin_spec"},
            raw_json=_lead_raw_json(left_model="3389"),
        )
        self.assertEqual(
            out_vis["hemispheres"]["Left"]["methods"]["strelow_ring"]["status"],
            "missing_inputs",
        )

    # ── 3. Published Directional Projection Contracts ────────────────────────
    def test_05_behnke_strelow_and_busch_frequency_first_contracts(
        self,
    ) -> None:
        """Verify Behnke 1/d^2, Strelow variants, and Busch frequency-wise rank reversal."""
        seg_vals = {
            "1A1B": 12.0,
            "1A1C": 8.0,
            "1B1C": 4.0,
            "2A2B": 30.0,
            "2A2C": 18.0,
            "2B2C": 6.0,
            "1A2A": 25.0,
            "1B2B": 9.0,
            "1C2C": 3.0,
        }
        exp_behnke = _expected_behnke_6seg_raw(seg_vals, d_mm=2.0, r_mm=0.65)
        res_b6 = DataProcessor.compute_behnke_directional_estimates(
            seg_vals, "B33005", extended_8contact=False
        )
        self.assertEqual(
            res_b6["protocol_id"], "behnke_directional_6seg_inv_sq_v1"
        )
        for cid in ("1A", "1B", "1C", "2A", "2B", "2C"):
            self.assertAlmostEqual(
                res_b6["raw_scores"][cid], exp_behnke[cid], places=10
            )
        # Extended 8-contact protocol requires 01, 12, 23 and has distinct protocol_id
        res_b8_missing = DataProcessor.compute_behnke_directional_estimates(
            seg_vals, "B33005", extended_8contact=True
        )
        self.assertEqual(res_b8_missing["status"], "missing_inputs")
        self.assertEqual(
            set(res_b8_missing["missing_pairs"]), {"01", "12", "23"}
        )
        seg_plus_rings = dict(seg_vals, **{"01": 80.0, "12": 20.0, "23": 5.0})
        res_b8 = DataProcessor.compute_behnke_directional_estimates(
            seg_plus_rings, "B33005", extended_8contact=True
        )
        self.assertEqual(
            res_b8["protocol_id"], "behnke_extended_8contact_inv_sq_v1"
        )
        self.assertEqual(res_b8["status"], "available")
        self.assertEqual(len(res_b8["raw_scores"]), 8)

        # Strelow endpoint 9-pair vs horizontal-only 2026 6-pair:
        # Both MUST preserve constant input C = 14.0 -> 14.0, and custom exponent must NOT alter Strelow!
        const_9 = {k: 14.0 for k in seg_vals}
        st_ep = DataProcessor.compute_strelow_directional_estimates(
            const_9, "B33005", variant="endpoint_all"
        )
        st_h26 = DataProcessor.compute_strelow_directional_estimates(
            {k: 14.0 for k in ("1A1B", "1A1C", "1B1C", "2A2B", "2A2C", "2B2C")},
            "B33005",
            variant="horizontal_only_2026",
        )
        self.assertEqual(
            st_ep["protocol_id"], "strelow_directional_endpoint_v1"
        )
        self.assertEqual(
            st_h26["protocol_id"], "strelow_directional_horizontal_2026_v1"
        )
        for cid in ("1A", "1B", "1C", "2A", "2B", "2C"):
            self.assertAlmostEqual(st_ep["raw_scores"][cid], 14.0, places=11)
            self.assertAlmostEqual(st_h26["raw_scores"][cid], 14.0, places=11)

        # Busch frequency-first vs broken scalar-first rank-reversal test:
        # Two beta bins f1=16 Hz, f2=24 Hz:
        # P_02 = [100, 1], P_13 = [100, 1]
        # P_1A2A = [1, 20], P_1B2B = [8, 2], P_1C2C = [3, 8]
        # Mean vertical per bin:
        #   f1: (1 + 8 + 3)/3 = 4.0
        #   f2: (20 + 2 + 8)/3 = 10.0
        # True frequency-first Busch S_1d(f) = P_02(f) * P_1d2d(f) / mean_V(f):
        #   1A: f1 -> 100 * 1 / 4 = 25.0;  f2 -> 1 * 20 / 10 = 2.0  => mean = 13.5
        #   1B: f1 -> 100 * 8 / 4 = 200.0; f2 -> 1 * 2 / 10  = 0.2  => mean = 100.1  (WINNER = 1B!)
        # Broken scalar-first (band-averaging first):
        #   mean(P_1A2A)=10.5 > mean(P_1B2B)=5.0 => scalar-first falsely ranks 1A > 1B!
        freqs = np.array([16.0, 24.0], dtype=float)
        busch_spec = {
            "02": np.array([100.0, 1.0]),
            "13": np.array([50.0, 1.0]),
            "1A2A": np.array([1.0, 20.0]),
            "1B2B": np.array([8.0, 2.0]),
            "1C2C": np.array([3.0, 8.0]),
        }
        res_bu = DataProcessor.compute_busch_directional_estimates(
            busch_spec, freqs_hz=freqs, band_hz=(13.0, 30.0)
        )
        self.assertEqual(res_bu["status"], "available")
        self.assertEqual(
            res_bu["protocol_id"], "busch_directional_freq_ratio_v1"
        )
        self.assertAlmostEqual(res_bu["raw_scores"]["1A"], 13.5, places=11)
        self.assertAlmostEqual(res_bu["raw_scores"]["1B"], 100.1, places=11)
        self.assertEqual(res_bu["unique_top_contact"], "1B")
        self.assertEqual(res_bu["valid_bin_coverage"]["coverage_fraction"], 1.0)

        # Invalid zero-vertical bin in target band must NOT be imputed or silently dropped
        bad_busch = copy.deepcopy(busch_spec)
        bad_busch["1A2A"] = np.array([1.0, 0.0])
        bad_busch["1B2B"] = np.array([8.0, 0.0])
        bad_busch["1C2C"] = np.array([3.0, 0.0])
        res_bad_bu = DataProcessor.compute_busch_directional_estimates(
            bad_busch, freqs_hz=freqs, band_hz=(13.0, 30.0)
        )
        self.assertEqual(res_bad_bu["status"], "invalid_signal")
        self.assertIn(
            "busch_invalid_vertical_denominator_bins",
            res_bad_bu["reason_codes"],
        )
        self.assertEqual(res_bad_bu["valid_bin_coverage"]["valid_bins"], 1)
        self.assertEqual(res_bad_bu["valid_bin_coverage"]["total_bins"], 2)
        self.assertIsNone(res_bad_bu["raw_scores"])

    # ── 4 & 5. Inapplicable Methods & All 8 Agreement States ─────────────────
    def test_06_all_agreement_states_abstentions_and_2a_1a_2b_split(
        self,
    ) -> None:
        """Verify all 8 agreement states, tied abstention denominator, and 2A/1A/2B."""
        contacts_6 = ("1A", "1B", "1C", "2A", "2B", "2C")

        def _mk_avail(scores: dict[str, float], pid: str) -> dict[str, Any]:
            rk = DataProcessor.compute_tie_aware_ranking(scores, contacts_6)
            return {
                "status": "available",
                "protocol_id": pid,
                "reason_codes": [],
                "missing_pairs": [],
                **rk,
            }

        def _mk_unavail(status: str, reason: str) -> dict[str, Any]:
            return {
                "status": status,
                "protocol_id": "test_p",
                "reason_codes": [reason],
                "missing_pairs": ["02"],
                "raw_scores": None,
                "relative_scores": None,
                "ranks": None,
                "top_contacts": [],
                "unique_top_contact": None,
            }

        base = {c: 10.0 for c in contacts_6}
        elig = ("behnke", "strelow", "busch")

        # 1) 3/3 unanimous
        m_3 = {
            "behnke": _mk_avail(dict(base, **{"2B": 50.0}), "p1"),
            "strelow": _mk_avail(dict(base, **{"2B": 40.0}), "p2"),
            "busch": _mk_avail(dict(base, **{"2B": 30.0}), "p3"),
        }
        ag_3 = DataProcessor.compute_method_agreement(m_3, elig, contacts_6)
        self.assertEqual(ag_3["presentation_label"], "3/3 methods agree")
        self.assertEqual(ag_3["agreed_contact"], "2B")

        # 2) 2/3 majority with dissenting vote retained
        m_23 = {
            "behnke": _mk_avail(dict(base, **{"2B": 50.0}), "p1"),
            "strelow": _mk_avail(dict(base, **{"2B": 40.0}), "p2"),
            "busch": _mk_avail(dict(base, **{"1C": 30.0}), "p3"),
        }
        ag_23 = DataProcessor.compute_method_agreement(m_23, elig, contacts_6)
        self.assertEqual(ag_23["presentation_label"], "2/3 methods agree")
        self.assertEqual(ag_23["agreed_contact"], "2B")
        self.assertEqual(ag_23["dissenting_votes"], {"busch": "1C"})

        # 3) 1/1/1 split: 2A / 1A / 2B -> Level 2 = 2/3, Dir A = 2/3, NO contact consensus!
        s_2a = dict(base, **{"2A": 50.0})
        s_1a = dict(base, **{"1A": 50.0})
        s_2b = dict(base, **{"2B": 50.0})
        m_split = {
            "behnke": _mk_avail(s_2a, "p1"),
            "strelow": _mk_avail(s_1a, "p2"),
            "busch": _mk_avail(s_2b, "p3"),
        }
        ag_sp = DataProcessor.compute_method_agreement(
            m_split, elig, contacts_6
        )
        self.assertEqual(ag_sp["presentation_label"], "No contact consensus")
        self.assertIsNone(ag_sp["agreed_contact"])
        self.assertEqual(ag_sp["level_support"]["2"], 2)
        self.assertEqual(ag_sp["direction_support"]["A"], 2)
        # Ensure zero +0.01 score promotion anywhere
        if ag_sp.get("exploratory_aggregate"):
            agg_rel = ag_sp["exploratory_aggregate"]["mean_relative_scores"]
            self.assertAlmostEqual(agg_rel["2A"], agg_rel["1A"], places=11)
            self.assertAlmostEqual(agg_rel["2A"], agg_rel["2B"], places=11)

        # 4) 2/2 available methods agree (Busch missing ring 02)
        m_22 = {
            "behnke": _mk_avail(dict(base, **{"1B": 50.0}), "p1"),
            "strelow": _mk_avail(dict(base, **{"1B": 40.0}), "p2"),
            "busch": _mk_unavail("missing_inputs", "missing_ring_pairs"),
        }
        ag_22 = DataProcessor.compute_method_agreement(m_22, elig, contacts_6)
        self.assertEqual(
            ag_22["presentation_label"], "2/2 available methods agree"
        )
        self.assertEqual(ag_22["agreed_contact"], "1B")
        self.assertIn("busch", ag_22["excluded_methods"])

        # 5) 2 available methods disagree -> No contact consensus
        m_2d = {
            "behnke": _mk_avail(dict(base, **{"1B": 50.0}), "p1"),
            "strelow": _mk_avail(dict(base, **{"2C": 40.0}), "p2"),
            "busch": _mk_unavail("missing_inputs", "missing_ring_pairs"),
        }
        ag_2d = DataProcessor.compute_method_agreement(m_2d, elig, contacts_6)
        self.assertEqual(ag_2d["presentation_label"], "No contact consensus")
        self.assertIsNone(ag_2d["agreed_contact"])

        # 6) 1 available method -> Single-method estimate (not consensus)
        m_1 = {
            "behnke": _mk_unavail("missing_inputs", "missing_vertical_pairs"),
            "strelow": _mk_avail(dict(base, **{"2A": 40.0}), "p2"),
            "busch": _mk_unavail("missing_inputs", "missing_vertical_pairs"),
        }
        ag_1 = DataProcessor.compute_method_agreement(m_1, elig, contacts_6)
        self.assertEqual(ag_1["presentation_label"], "Single-method estimate")
        self.assertIsNone(ag_1["agreed_contact"])
        self.assertEqual(ag_1["single_method_contact"], "2A")

        # 7) Tied abstention stays in available denominator!
        # 2 available methods: 1 chooses 2A, 1 ties 2A & 2B -> 1/2 is NOT > 1/2 -> No contact consensus!
        m_tie2 = {
            "behnke": _mk_avail(dict(base, **{"2A": 50.0}), "p1"),
            "strelow": _mk_avail(dict(base, **{"2A": 50.0, "2B": 50.0}), "p2"),
            "busch": _mk_unavail("missing_inputs", "missing_ring_pairs"),
        }
        ag_t2 = DataProcessor.compute_method_agreement(m_tie2, elig, contacts_6)
        self.assertEqual(len(ag_t2["available_method_ids"]), 2)
        self.assertIn("strelow", ag_t2["abstentions"])
        self.assertEqual(ag_t2["presentation_label"], "No contact consensus")
        self.assertIsNone(ag_t2["agreed_contact"])

        # 8) 0 available methods -> Estimate unavailable
        m_0 = {k: _mk_unavail("invalid_signal", "flatline") for k in elig}
        ag_0 = DataProcessor.compute_method_agreement(m_0, elig, contacts_6)
        self.assertEqual(ag_0["presentation_label"], "Estimate unavailable")
        self.assertIsNone(ag_0["agreed_contact"])

    # ── 6. Numerical Invariants (Order, Scale, Ties, NaN/Inf/Zero-Beta) ──────
    def test_07_order_scale_tie_and_invalid_signal_invariants(self) -> None:
        """Verify permutation invariance, scale invariance, ties, and invalid signals."""
        full_dir_amps = {
            "0-1": {"tones": [(20.0, 3.0)]},
            "0-2": {"tones": [(18.0, 5.0), (24.0, 2.0)]},
            "0-3": {"tones": [(20.0, 4.0)]},
            "1-2": {"tones": [(20.0, 6.0)]},
            "1-3": {"tones": [(18.0, 2.0), (24.0, 6.0)]},
            "2-3": {"tones": [(20.0, 5.0)]},
            "1A-1B": {"tones": [(20.0, 4.5)]},
            "1A-1C": {"tones": [(20.0, 3.5)]},
            "1B-1C": {"tones": [(20.0, 2.5)]},
            "2A-2B": {"tones": [(20.0, 7.5)]},
            "2A-2C": {"tones": [(20.0, 5.5)]},
            "2B-2C": {"tones": [(20.0, 3.0)]},
            "1A-2A": {"tones": [(18.0, 6.0), (24.0, 3.0)]},
            "1B-2B": {"tones": [(18.0, 2.5), (24.0, 5.0)]},
            "1C-2C": {"tones": [(18.0, 2.0), (24.0, 2.0)]},
        }
        rec_fwd = _synth_bipolar_record(full_dir_amps, hemi="Left")
        rev_items = list(reversed(list(full_dir_amps.items())))
        rec_rev = _synth_bipolar_record(dict(rev_items), hemi="Left")
        r_json = _lead_raw_json(left_model="B33005")
        p_raw = {"feature_mode": "raw_lin_spec", "freq_band": (13.0, 30.0)}

        out_fwd = DataProcessor.prepare_monopolar_review_ranking(
            [rec_fwd], params=p_raw, raw_json=r_json
        )["hemispheres"]["Left"]
        out_rev = DataProcessor.prepare_monopolar_review_ranking(
            [rec_rev], params=p_raw, raw_json=r_json
        )["hemispheres"]["Left"]

        for m_id in ("strelow_ring", "behnke", "strelow", "busch"):
            self.assertEqual(
                out_fwd["methods"][m_id]["ranks"],
                out_rev["methods"][m_id]["ranks"],
            )
            for cid, val in out_fwd["methods"][m_id]["raw_scores"].items():
                self.assertAlmostEqual(
                    val, out_rev["methods"][m_id]["raw_scores"][cid], places=11
                )
        self.assertEqual(out_fwd["agreement"], out_rev["agreement"])

        # Positive rescaling k = 1e3 on time-domain signals scales PSD by 1e6,
        # preserving relative_scores, ranks, ties, and Busch bin validity!
        rec_scaled = copy.deepcopy(rec_fwd)
        for k_ch, v_ch in rec_scaled.items():
            if k_ch != "key":
                v_ch["TimeDomainData"] = v_ch["TimeDomainData"] * 1000.0
        out_sc = DataProcessor.prepare_monopolar_review_ranking(
            [rec_scaled], params=p_raw, raw_json=r_json
        )["hemispheres"]["Left"]
        for m_id in ("strelow_ring", "behnke", "strelow", "busch"):
            self.assertEqual(
                out_fwd["methods"][m_id]["ranks"],
                out_sc["methods"][m_id]["ranks"],
            )
            for cid, r_val in out_fwd["methods"][m_id][
                "relative_scores"
            ].items():
                self.assertAlmostEqual(
                    r_val,
                    out_sc["methods"][m_id]["relative_scores"][cid],
                    places=9,
                )

        # Scale-relative tie tolerance check (1, 1, 3 competition ranking)
        tie_tol = float(getattr(app_config, "MCR_TIE_REL_TOL", 1e-9))
        self.assertTrue(hasattr(app_config, "MCR_TIE_REL_TOL"))
        tie_rk = DataProcessor.compute_tie_aware_ranking(
            {
                "0": 100.0,
                "1": 100.0 * (1.0 - 0.2 * tie_tol),
                "2": 50.0,
                "3": 10.0,
            },
            ("0", "1", "2", "3"),
        )
        self.assertEqual(tie_rk["ranks"], {"0": 1, "1": 1, "2": 3, "3": 4})
        self.assertEqual(tie_rk["top_contacts"], ["0", "1"])
        self.assertIsNone(tie_rk["unique_top_contact"])

        # Flatline & NaN signals -> invalid_signal, scores None (never 100!)
        flat_amps = {
            f"{a}-{b}": {"signal": np.zeros(2000)}
            for a, b in (
                ("0", "1"),
                ("0", "2"),
                ("0", "3"),
                ("1", "2"),
                ("1", "3"),
                ("2", "3"),
            )
        }
        out_flat = DataProcessor.prepare_monopolar_review_ranking(
            [_synth_bipolar_record(flat_amps)],
            params={"feature_mode": "raw_lin_spec"},
            raw_json=_lead_raw_json(left_model="3389"),
        )["hemispheres"]["Left"]
        self.assertEqual(
            out_flat["methods"]["strelow_ring"]["status"], "invalid_signal"
        )
        self.assertIsNone(out_flat["methods"]["strelow_ring"]["raw_scores"])
        self.assertEqual(
            out_flat["agreement"]["presentation_label"], "Estimate unavailable"
        )

        # Pure 1/f signal with ZERO periodic beta oscillation under periodic_lin_spec
        # must report no usable beta support (never silently substitute LZC/exponent or 100!)
        freqs_1f = np.fft.rfftfreq(2000, d=1.0 / 250.0)
        sig_1f = np.zeros(2000, dtype=float)
        for idx_f, f_val in enumerate(freqs_1f[1:40], start=1):
            sig_1f += (1.0 / f_val) * np.sin(
                2.0 * math.pi * f_val * (np.arange(2000) / 250.0) + 0.3 * idx_f
            )
        # Force FOOOF periodic spectrum to zero in beta to test deterministic zero-beta gate
        freqs_mock = np.linspace(1.0, 50.0, 100)
        ap_mock = -np.log10(freqs_mock)
        with patch.object(
            DataProcessor,
            "_get_cached_beta_analysis",
            return_value={
                "success": True,
                "fooof_global": {
                    "freqs": freqs_mock,
                    "psd": 10.0**ap_mock,
                    "aperiodic_curve": ap_mock,
                    "modeled_log": ap_mock,
                    "peaks_curve": np.zeros_like(freqs_mock),
                    "exponent": 1.8,
                    "offset": 0.0,
                    "r2": 0.99,
                    "peaks": [],
                },
                "beta_peak": {"is_fallback": True, "pw_db": 0.0},
                "bursts": [],
                "trend_pw": [],
            },
        ):
            zero_beta_amps = {
                p: {"signal": sig_1f.copy()}
                for p in ("0-1", "0-2", "0-3", "1-2", "1-3", "2-3")
            }
            out_zb = DataProcessor.prepare_monopolar_review_ranking(
                [_synth_bipolar_record(zero_beta_amps)],
                params={"feature_mode": "periodic_lin_spec"},
                raw_json=_lead_raw_json(left_model="3389"),
            )["hemispheres"]["Left"]
            self.assertEqual(
                out_zb["methods"]["strelow_ring"]["status"], "invalid_signal"
            )
            self.assertIn(
                "no_usable_beta_support",
                out_zb["methods"]["strelow_ring"]["reason_codes"],
            )
            self.assertIsNone(out_zb["methods"]["strelow_ring"]["raw_scores"])

    # ── 7. Temporal Stability & Spatial / Phase Synchrony Contracts ──────────
    def test_08_stability_null_when_short_and_phase_never_crosses_passes(
        self,
    ) -> None:
        """Verify <2 windows -> stability None (not 100%), and separate passes never phase-pair."""
        # 2.5 s recording with 4.0 s stability window -> <2 windows -> None!
        short_amps = {
            p: {"tones": [(20.0, 3.0 + idx)]}
            for idx, p in enumerate(("0-1", "0-2", "0-3", "1-2", "1-3", "2-3"))
        }
        out_short = DataProcessor.prepare_monopolar_review_ranking(
            [_synth_bipolar_record(short_amps, duration_sec=2.5)],
            params={"feature_mode": "raw_lin_spec", "window_sec": 4.0},
            raw_json=_lead_raw_json(left_model="3389"),
        )["hemispheres"]["Left"]
        stab = out_short["stability"]
        self.assertFalse(stab["assessable"])
        self.assertLess(stab["valid_windows"], 2)
        self.assertIsNone(stab["top1_stability_pct"])
        self.assertIsNone(stab["top2_stability_pct"])

        # Separate Survey passes (Pass_A for 0-1, Pass_B for 1-2, Pass_C for 2-3)
        # even with inverted beta waveforms must NOT infer phase reversal or wPLI!
        sep_pass_amps = {
            "0-1": {
                "tones": [(20.0, 6.0)],
                "phase_rad": 0.0,
                "pass_id": "Pass_1",
                "dt": "2026-05-01T10:00:00Z",
            },
            "1-2": {
                "tones": [(20.0, 6.0)],
                "phase_rad": math.pi,
                "pass_id": "Pass_2",
                "dt": "2026-05-01T10:00:20Z",
            },
            "2-3": {
                "tones": [(20.0, 6.0)],
                "phase_rad": 0.0,
                "pass_id": "Pass_3",
                "dt": "2026-05-01T10:00:40Z",
            },
            "0-2": {
                "tones": [(20.0, 4.0)],
                "pass_id": "Pass_4",
                "dt": "2026-05-01T10:01:00Z",
            },
            "0-3": {
                "tones": [(20.0, 3.0)],
                "pass_id": "Pass_5",
                "dt": "2026-05-01T10:01:20Z",
            },
            "1-3": {
                "tones": [(20.0, 5.0)],
                "pass_id": "Pass_6",
                "dt": "2026-05-01T10:01:40Z",
            },
        }
        out_sep = DataProcessor.prepare_monopolar_review_ranking(
            [_synth_bipolar_record(sep_pass_amps)],
            params={"feature_mode": "raw_lin_spec"},
            raw_json=_lead_raw_json(left_model="3389"),
        )["hemispheres"]["Left"]
        self.assertEqual(out_sep["phase_reversals"], [])
        self.assertEqual(out_sep["wpli_matrix"]["pairs"], [])

    # ── 8 & 9. Consumers, Exports, Snapshots, & Cache/Session Isolation ──────
    def test_09_exporter_snapshot_and_cache_contracts(self) -> None:
        """Verify split/ring/unavailable exports never fabricate winners, and cache invalidates."""
        # Create a 3-way split directional hemisphere payload (2A / 1A / 2B)
        # and verify report_exporter + generate_clinical_emr_note_summary never promote a winner
        ring_amps = {
            "0-1": {"tones": [(20.0, 2.0)]},
            "0-2": {"tones": [(20.0, 5.0)]},
            "0-3": {"tones": [(20.0, 3.0)]},
            "1-2": {"tones": [(20.0, 7.0)]},
            "1-3": {"tones": [(20.0, 6.0)]},
            "2-3": {"tones": [(20.0, 4.0)]},
        }
        td_ring = [_synth_bipolar_record(ring_amps)]
        r_3389 = _lead_raw_json(left_model="3389")
        mcr_ring = DataProcessor.prepare_monopolar_review_ranking(
            td_ring,
            params={"feature_mode": "raw_lin_spec"},
            raw_json=r_3389,
        )
        # Also test synthetic 3-way split in exporter
        mcr_split = copy.deepcopy(mcr_ring)
        contacts_6 = ("1A", "1B", "1C", "2A", "2B", "2C")
        base = {c: 10.0 for c in contacts_6}
        m_split = {
            "behnke": {
                "method_id": "behnke",
                "protocol_id": "behnke_directional_6seg_inv_sq_v1",
                "status": "available",
                "reason_codes": [],
                "missing_pairs": [],
                **DataProcessor.compute_tie_aware_ranking(
                    dict(base, **{"2A": 50.0}), contacts_6
                ),
            },
            "strelow": {
                "method_id": "strelow",
                "protocol_id": "strelow_directional_endpoint_v1",
                "status": "available",
                "reason_codes": [],
                "missing_pairs": [],
                **DataProcessor.compute_tie_aware_ranking(
                    dict(base, **{"1A": 50.0}), contacts_6
                ),
            },
            "busch": {
                "method_id": "busch",
                "protocol_id": "busch_directional_freq_ratio_v1",
                "status": "available",
                "reason_codes": [],
                "missing_pairs": [],
                **DataProcessor.compute_tie_aware_ranking(
                    dict(base, **{"2B": 50.0}), contacts_6
                ),
            },
        }
        mcr_split["hemispheres"]["Left"].update(
            {
                "lead_type": "directional_1_3_3_1",
                "lead_model": "SenSight B33005 (1-3-3-1)",
                "contact_scope": "directional_6_seg",
                "methods": m_split,
                "agreement": DataProcessor.compute_method_agreement(
                    m_split, ("behnke", "strelow", "busch"), contacts_6
                ),
                "top1_contact": None,
            }
        )

        mock_model = MagicMock()
        mock_model.patient_info = {"Diagnosis": "Parkinson's Disease"}
        mock_model.dev_info = {"Neurostimulator": "Percept PC"}
        mock_model.lead_config_info = {"Left": "SenSight B33005"}
        mock_model._akku_info = {"Battery Percentage": "92%"}
        mock_model._lead_config_info = {"Left": "SenSight B33005"}
        mock_model._json_data = r_3389

        exp_ctx = {
            "selected_data": ["BrainSense Survey"],
            "precomputed_plot_data": {
                "BrainSense Survey": {
                    "mcr_data": mcr_split,
                    "mcr_ranking": mcr_split,
                }
            },
        }
        ui_tw = {
            "BrainSense Survey_mcr_tw_table_Left": [
                {
                    "Contact": "2A",
                    "Effect_mA": 1.5,
                    "SE_mA": 3.5,
                    "SE_Type": "Capsular",
                }
            ]
        }

        for lang_code, expected_phrase in (
            ("en", "No contact consensus"),
            ("de", "Keine Übereinstimmung bei der Kontaktwahl"),
            ("zh", "触点选择无共识"),
        ):
            note_txt = ClinicalReportExporter.generate_emr_clinical_note(
                mock_model, exp_ctx, "", lang=lang_code, ui_state=ui_tw
            )
            self.assertIn(expected_phrase, note_txt)
            # Must NOT fabricate "#1 LFP 2A -> Sense" winner recommendation!
            self.assertNotIn("-> Sense", note_txt)
            self.assertNotIn("→ Sense", note_txt)
            # Must preserve bedside therapeutic window measurement!
            self.assertIn("2.0 mA", note_txt)

        emr_dict = DataProcessor.generate_clinical_emr_note_summary(
            model=mock_model, export_context=exp_ctx, ui_state=ui_tw
        )
        self.assertIn("No contact consensus", emr_dict["emr_plain_text"])
        self.assertNotIn(
            "#1 Open-Loop cDBS Contact = 2A", emr_dict["emr_plain_text"]
        )
        self.assertIn("TW 2.0 mA", emr_dict["emr_plain_text"])

        # Model cache invalidation on geometry/protocol change & language independence
        dm = DataModel()
        dm._json_data = _lead_raw_json(left_model="3389")
        with patch.object(
            DataProcessor,
            "prepare_monopolar_review_ranking",
            wraps=DataProcessor.prepare_monopolar_review_ranking,
        ) as spy_mcr:
            set_ui_lang("en")
            r1 = dm.get_brainsense_monopolar_review_data(
                td_ring, {"feature_mode": "raw_lin_spec"}
            )
            set_ui_lang("de")
            r2 = dm.get_brainsense_monopolar_review_data(
                td_ring, {"feature_mode": "raw_lin_spec"}
            )
            # Language switch must NOT trigger DSP recomputation!
            self.assertEqual(spy_mcr.call_count, 1)
            self.assertEqual(
                r1["hemispheres"]["Left"]["methods"]["strelow_ring"][
                    "raw_scores"
                ],
                r2["hemispheres"]["Left"]["methods"]["strelow_ring"][
                    "raw_scores"
                ],
            )
            # Concurrent session mappings do not bleed language or method state
            sess_a: dict[str, Any] = {"mcr_method_Left": "behnke"}
            sess_b: dict[str, Any] = {"mcr_method_Left": "busch"}
            set_ui_lang("de", state=sess_a)
            set_ui_lang("zh", state=sess_b)
            self.assertEqual(get_ui_lang(sess_a), "de")
            self.assertEqual(get_ui_lang(sess_b), "zh")
            self.assertEqual(sess_a["mcr_method_Left"], "behnke")
            self.assertEqual(sess_b["mcr_method_Left"], "busch")
            # Changing lead geometry override MUST invalidate cache and recompute!
            r3 = dm.get_brainsense_monopolar_review_data(
                td_ring,
                {
                    "feature_mode": "raw_lin_spec",
                    "lead_model_overrides": {"Left": "3391"},
                },
            )
            self.assertEqual(spy_mcr.call_count, 2)
            self.assertAlmostEqual(r3["hemispheres"]["Left"]["d_mm"], 7.0)

        # Legacy snapshot without schema_version == "2.0" and without raw Survey records
        legacy_snap = {
            "_dbs_app_snapshot_meta": {
                "format": "commonsense_app_snapshot",
                "schema_version": "1.0",
            },
            "patient_and_device": {
                "patient_info": {},
                "dev_info": {},
                "akku_info": {},
                "lead_config_info": {},
            },
            "precomputed_plot_data": {
                "BrainSense Survey": {
                    "mcr_data": {
                        "hemispheres": {
                            "Left": {"top1_contact": "2A", "contact_rows": []}
                        }
                    }
                }
            },
            "pruned_dataset": {},
        }
        dm_snap = DataModel()
        dm_snap.load_and_process_data(
            json.dumps(legacy_snap).encode("utf-8"), file_name="legacy.json"
        )
        loaded_pre = dm_snap.snapshot_precomputed["BrainSense Survey"][
            "mcr_data"
        ]
        self.assertTrue(loaded_pre.get("legacy_mcr_snapshot"))

    # ── 10. Interactive Scene Config & Source-Mutation Sensitivity ───────────
    def test_10_scene_payload_and_mutation_rejection_guards(self) -> None:
        """Verify SVG/JS scene config avoids ensemble fallback & catches bad math mutations."""
        ring_amps = {
            "0-1": {"tones": [(20.0, 2.0)]},
            "0-2": {"tones": [(20.0, 4.0)]},
            "0-3": {"tones": [(20.0, 3.0)]},
            "1-2": {"tones": [(20.0, 8.0)]},
            "1-3": {"tones": [(20.0, 6.0)]},
            "2-3": {"tones": [(20.0, 5.0)]},
        }
        out_ring = DataProcessor.prepare_monopolar_review_ranking(
            [_synth_bipolar_record(ring_amps)],
            params={"feature_mode": "raw_lin_spec"},
            raw_json=_lead_raw_json(left_model="3389"),
        )
        h_ring = out_ring["hemispheres"]["Left"]
        dv = DataView()
        html_ring = dv._build_mcr_interactive_html_component(
            h_ring, key_prefix="mcr_Left"
        )
        # Must NOT initialize activeAlgo to "ensemble" or show 3-method ensemble buttons on ring-only
        self.assertNotIn('data-algo="ensemble"', html_ring)
        self.assertIn('data-algo="strelow_ring"', html_ring)

        # Mutation sensitivity proof: verify our oracles fail if:
        # (a) ring contact 2 omits incident pair 02 (old 01/12/23 bug)
        pair_vals = {
            "01": 10.0,
            "02": 90.0,
            "03": 30.0,
            "12": 40.0,
            "13": 50.0,
            "23": 60.0,
        }
        good_r = DataProcessor.compute_strelow_ring_level_estimates(
            pair_vals, "3389"
        )["raw_scores"]["2"]
        mut_buggy_r2 = (pair_vals["12"] / 2.0 + pair_vals["23"] / 2.0) / (
            1.0 / 2.0 + 1.0 / 2.0
        )
        self.assertNotAlmostEqual(good_r, mut_buggy_r2, places=3)

        # (b) scalar-first Busch multiplication vs frequency-first Busch
        freqs = np.array([16.0, 24.0])
        bu_in = {
            "02": np.array([100.0, 1.0]),
            "13": np.array([50.0, 1.0]),
            "1A2A": np.array([1.0, 20.0]),
            "1B2B": np.array([8.0, 2.0]),
            "1C2C": np.array([3.0, 8.0]),
        }
        good_bu = DataProcessor.compute_busch_directional_estimates(
            bu_in, freqs_hz=freqs, band_hz=(13.0, 30.0)
        )
        scalar_first_1a = (
            float(np.mean(bu_in["02"]))
            * float(np.mean(bu_in["1A2A"]))
            / float(
                np.mean((bu_in["1A2A"] + bu_in["1B2B"] + bu_in["1C2C"]) / 3.0)
            )
        )
        self.assertNotAlmostEqual(
            good_bu["raw_scores"]["1A"], scalar_first_1a, places=2
        )

    def test_11_edge_branches_across_mcr_exporter_model_and_view(self) -> None:
        """Cover remaining edge branches across MCR, exporter, model, and view."""
        # 1. Exporter & DeviceLeadMixin EMR summary edge cases
        contacts_6 = ("1A", "1B", "1C", "2A", "2B", "2C")
        m_edge = {
            "behnke": {
                "method_id": "behnke",
                "protocol_id": "behnke_directional_6seg_inv_sq_v1",
                "status": "available",
                "reason_codes": [],
                "missing_pairs": [],
                "raw_scores": dict.fromkeys(contacts_6, 10.0),
                "relative_scores": dict.fromkeys(contacts_6, 100.0),
                "ranks": dict.fromkeys(contacts_6, 1),
                "top_contacts": ["1A", "1B"],
                "unique_top_contact": None,
                "sorted_contacts": list(contacts_6),
            },
            "strelow": {
                "method_id": "strelow",
                "protocol_id": "strelow_directional_endpoint_v1",
                "status": "missing_inputs",
                "reason_codes": ["missing_segment_recordings"],
                "missing_pairs": ["1A1B"],
                "raw_scores": None,
                "relative_scores": None,
                "ranks": None,
                "top_contacts": [],
                "unique_top_contact": None,
                "sorted_contacts": [],
            },
            "busch": {
                "method_id": "busch",
                "protocol_id": "busch_directional_freq_ratio_v1",
                "status": "missing_inputs",
                "reason_codes": ["missing_ring_pairs"],
                "missing_pairs": ["02"],
                "raw_scores": None,
                "relative_scores": None,
                "ranks": None,
                "top_contacts": [],
                "unique_top_contact": None,
                "sorted_contacts": [],
            },
        }
        mcr_edge = {
            "schema_version": "2.0",
            "hemispheres": {
                "Left": {
                    "lead_type": "directional_1_3_3_1",
                    "lead_model": "SenSight B33005",
                    "contact_scope": "directional_6_seg",
                    "protocol_id": "directional_method_comparison_v2",
                    "methods": {**m_edge, "extra_bad": None},
                    "agreement": DataProcessor.compute_method_agreement(
                        m_edge, ("behnke", "strelow", "busch"), contacts_6
                    ),
                    "top1_contact": None,
                },
                "Right": None,
            },
        }
        # Temporarily set m_edge["strelow"] = None and busch empty top_contacts
        mcr_non_dict_m = copy.deepcopy(mcr_edge)
        mcr_non_dict_m["hemispheres"]["Left"]["methods"]["strelow"] = None
        mcr_non_dict_m["hemispheres"]["Left"]["methods"]["busch"] = {
            "method_id": "busch",
            "status": "available",
            "unique_top_contact": None,
            "top_contacts": [],
        }
        mock_m = MagicMock()
        mock_m.patient_info = {}
        mock_m.dev_info = {}
        mock_m.lead_config_info = {}
        mock_m._akku_info = {}
        mock_m._lead_config_info = {}
        mock_m._json_data = {}
        ctx_e1 = {
            "selected_data": ["BrainSense Survey"],
            "precomputed_plot_data": {
                "non_dict": "skip",
                "mcr": {"bad_sub": "skip", "Left": mcr_edge},
            },
        }
        ctx_e2 = {
            "selected_data": ["BrainSense Survey"],
            "precomputed_plot_data": {
                "BrainSense Survey": {"mcr_data": mcr_non_dict_m},
                "mcr": {"only_bad": "skip"},
            },
        }
        note_e1 = ClinicalReportExporter.generate_emr_clinical_note(
            mock_m, ctx_e1, "", lang="en"
        )
        note_e2 = ClinicalReportExporter.generate_emr_clinical_note(
            mock_m, ctx_e2, "", lang="en"
        )
        self.assertIn("Tied highest scores", note_e1)
        self.assertIn("Missing segment recordings", note_e1)
        self.assertIn("missing_ring_pairs", note_e1)
        self.assertIn("Tied highest scores", note_e2)
        emr_e1 = DataProcessor.generate_clinical_emr_note_summary(
            model=mock_m, export_context=ctx_e1
        )
        emr_e2 = DataProcessor.generate_clinical_emr_note_summary(
            model=mock_m, export_context=ctx_e2
        )
        emr_e3 = DataProcessor.generate_clinical_emr_note_summary(
            model=None,
            export_context={"precomputed_plot_data": {"mcr": {"bad": 1}}},
        )
        self.assertIn("behnke=tied(1A/1B)", emr_e1["emr_plain_text"])
        self.assertIn("behnke=tied(1A/1B)", emr_e2["emr_plain_text"])
        self.assertIsInstance(emr_e3["emr_plain_text"], str)

        # 2. DataModel snapshot upgrade & cache eviction edge branches
        dm = DataModel()
        dm._snapshot_precomputed = None
        dm._upgrade_or_flag_snapshot_mcr_payloads()
        ring_amps = {
            f"{a}-{b}": {"tones": [(20.0, 3.0 + i)]}
            for i, (a, b) in enumerate(
                (
                    ("0", "1"),
                    ("0", "2"),
                    ("0", "3"),
                    ("1", "2"),
                    ("1", "3"),
                    ("2", "3"),
                )
            )
        }
        td_ring = [_synth_bipolar_record(ring_amps)]
        dm._json_data = _lead_raw_json(left_model="3389")
        dm._snapshot_precomputed = {
            "non_dict": 123,
            "mcr": {
                "bad_sub": 123,
                "v2_ok": {"schema_version": "2.0", "hemispheres": {}},
                "OtherMod": {"hemispheres": {"Left": {}}},
            },
        }
        with patch.object(
            dm,
            "get_data",
            side_effect=lambda m: td_ring if m == "BrainSense Survey" else [],
        ):
            dm._upgrade_or_flag_snapshot_mcr_payloads()
        self.assertEqual(
            dm._snapshot_precomputed["mcr"]["OtherMod"].get("schema_version"),
            "2.0",
        )
        # Non-list / malformed records and 32-entry cache eviction
        dm.get_brainsense_monopolar_review_data(None)
        dm.get_brainsense_monopolar_review_data(
            [
                "not_a_dict",
                {
                    "key": "k",
                    "bad_ch": 123,
                    "no_td": {"SampleRateInHz": 250.0},
                },
            ]
        )
        dm._mcr_ranking_cache = {f"k_{i}": {} for i in range(32)}
        dm.get_brainsense_monopolar_review_data(
            td_ring, {"feature_mode": "raw_lin_spec"}
        )
        self.assertLessEqual(len(dm._mcr_ranking_cache), 32)

        # 3. DataProcessor pure helpers & edge branches
        sp_low = DataProcessor.compute_fractional_current_split(
            {"0": 10.0, "1A": 80.0},
            z_cog_level=0.8,
            theta_cog_deg=10.0,
            dir_selectivity=0.6,
            contacts=("0", "1A", "1B", "1C", "2A", "2B", "2C", "3"),
            top1_contact="1A",
        )
        self.assertIn("Sense 0–2", sp_low["axial_split_str"])
        DataProcessor._extract_active_clinical_contacts(
            {"PatientInformation": {"Final": {"Diagnosis": "."}}},
            lead_model_overrides={"Left": "UNKNOWN_XYZ"},
        )
        self.assertIsNone(
            DataProcessor.compute_tie_aware_ranking({}, ("0", "1"))[
                "raw_scores"
            ]
        )
        self.assertIsNone(
            DataProcessor.compute_tie_aware_ranking({"0": 1.0}, ("0", "1"))[
                "raw_scores"
            ]
        )
        self.assertIsNone(
            DataProcessor.compute_tie_aware_ranking(
                {"0": -1.0, "1": 1.0}, ("0", "1")
            )["raw_scores"]
        )
        DataProcessor.select_canonical_pair_acquisition(
            ["not_a_dict", {"value": 1.0, "dt": "not-a-valid-date"}]
        )
        DataProcessor._resolve_pure_pair_inputs(None)
        DataProcessor._resolve_pure_pair_inputs(
            {
                "0-1": [-1.0, 2.0],
                "0-2": [1.0, 2.0],
                "1-2": "bad_float",
                "bad_ch": 1.0,
                "0-1 (Virt)": 2.0,
            },
            freqs_hz=[15.0, 20.0, 25.0],
            band_hz=(13.0, 30.0),
        )
        DataProcessor._resolve_pure_pair_inputs(
            {"0-1": [1.0, 2.0]}, freqs_hz=[5.0, 6.0], band_hz=(13.0, 30.0)
        )
        DataProcessor._resolve_pure_pair_inputs(
            {"0-1": [1.0, 2.0]}, freqs_hz=None, band_hz=None
        )
        self.assertEqual(
            DataProcessor._resolve_pitch_and_directionality(2.0), (2.0, None)
        )
        self.assertEqual(
            DataProcessor._resolve_pitch_and_directionality(-1.0), (None, None)
        )
        self.assertEqual(
            DataProcessor._resolve_pitch_and_directionality("UNKNOWN"),
            (None, None),
        )
        self.assertEqual(
            DataProcessor.compute_strelow_ring_level_estimates({}, "UNKNOWN")[
                "status"
            ],
            "unsupported_protocol",
        )
        self.assertEqual(
            DataProcessor.compute_behnke_directional_estimates({}, "UNKNOWN")[
                "status"
            ],
            "unsupported_protocol",
        )
        self.assertIn(
            "virtual_proxy_excluded",
            DataProcessor.compute_behnke_directional_estimates(
                {"1A-1B": {"value": 1.0, "is_virtual": True}}, "B33005"
            )["reason_codes"],
        )
        dir_9seg_pairs = (
            "1A1B",
            "1A1C",
            "1B1C",
            "2A2B",
            "2A2C",
            "2B2C",
            "1A2A",
            "1B2B",
            "1C2C",
        )
        busch_req_pairs = ("02", "13", "1A2A", "1B2B", "1C2C")
        self.assertEqual(
            DataProcessor.compute_behnke_directional_estimates(
                dict.fromkeys(dir_9seg_pairs, float("nan")),
                "B33005",
            )["status"],
            "invalid_signal",
        )
        self.assertEqual(
            DataProcessor.compute_strelow_directional_estimates(
                {}, "B33005", variant="bad_var"
            )["status"],
            "unsupported_protocol",
        )
        self.assertEqual(
            DataProcessor.compute_strelow_directional_estimates({}, "UNKNOWN")[
                "status"
            ],
            "unsupported_protocol",
        )
        self.assertIn(
            "virtual_proxy_excluded",
            DataProcessor.compute_strelow_directional_estimates(
                {"1A-1B": {"value": 1.0, "is_virtual": True}}, "B33005"
            )["reason_codes"],
        )
        self.assertEqual(
            DataProcessor.compute_strelow_directional_estimates(
                dict.fromkeys(dir_9seg_pairs, float("nan")),
                "B33005",
            )["status"],
            "invalid_signal",
        )
        self.assertIn(
            "virtual_proxy_excluded",
            DataProcessor.compute_busch_directional_estimates(
                {"0-2": {"spectrum": [1.0, 2.0], "is_virtual": True}},
                freqs_hz=[16.0, 24.0],
            )["reason_codes"],
        )
        self.assertEqual(
            DataProcessor.compute_busch_directional_estimates(
                dict.fromkeys(busch_req_pairs, 1.0),
                freqs_hz=[16.0, 24.0],
            )["status"],
            "unsupported_protocol",
        )
        self.assertEqual(
            DataProcessor.compute_busch_directional_estimates(
                {pk: [float("nan"), 1.0] for pk in busch_req_pairs},
                freqs_hz=[16.0, 24.0],
            )["status"],
            "invalid_signal",
        )
        self.assertEqual(
            DataProcessor.compute_busch_directional_estimates(
                {pk: [1.0, 2.0] for pk in busch_req_pairs},
                freqs_hz=[],
            )["status"],
            "invalid_signal",
        )
        self.assertEqual(
            DataProcessor.compute_busch_directional_estimates(
                {
                    pk: {
                        "spectrum": [1.0, 2.0],
                        "freqs": ([16.0, 25.0] if pk == "13" else [16.0, 24.0]),
                    }
                    for pk in busch_req_pairs
                }
            )["status"],
            "invalid_signal",
        )
        self.assertEqual(
            DataProcessor.compute_busch_directional_estimates(
                {pk: [1.0, 2.0] for pk in busch_req_pairs},
                freqs_hz=[5.0, 6.0],
                band_hz=(13.0, 30.0),
            )["status"],
            "invalid_signal",
        )
        self.assertEqual(
            DataProcessor.compute_busch_directional_estimates(
                {
                    "02": [0.0, 0.0],
                    "13": [0.0, 0.0],
                    "1A2A": [2.0, 2.0],
                    "1B2B": [2.0, 2.0],
                    "1C2C": [2.0, 2.0],
                },
                freqs_hz=[16.0, 24.0],
            )["status"],
            "invalid_signal",
        )

        # Busch-only montage (02, 13, 1A2A, 1B2B, 1C2C) + session gap >1200s + virtual-only session
        bu_only_amps = {
            "0-2": {
                "tones": [(20.0, 6.0)],
                "dt": "2026-05-01T10:00:00Z",
            },
            "1-3": {
                "tones": [(20.0, 4.0)],
                "dt": "2026-05-01T10:00:00Z",
            },
            "1A-2A": {
                "tones": [(20.0, 8.0)],
                "dt": "2026-05-01T10:00:00Z",
            },
            "1B-2B": {
                "tones": [(20.0, 3.0)],
                "dt": "2026-05-01T10:00:00Z",
            },
            "1C-2C": {
                "tones": [(20.0, 2.0)],
                "dt": "2026-05-01T10:00:00Z",
            },
        }
        rec_bu_only = _synth_bipolar_record(
            bu_only_amps, source_file="visit_file.json", source_sid=""
        )
        rec_bu_only["_source_files"] = ["visit_file.json"]
        rec_bu_only["key"] = "LfpMontageTimeDomainCalibrationSecondPass"
        ch_keys = [k for k in rec_bu_only if k not in ("key", "_source_files")]
        rec_bu_only[ch_keys[0]]["TherapyAmplitude_mA"] = "invalid_amp"
        rec_bu_only["EMPTY_CH"] = {"TimeDomainData": None}
        rec_bu_only["BAD_FS_LEFT"] = {
            "TimeDomainData": np.sin(np.linspace(0, 20, 2000)),
            "SampleRateInHz": -10.0,
        }
        # Add a second cluster >1200s later in the same (visit, stim) context
        rec_virt_late = {
            "key": "LfpMontageTimeDomainCalibrationSecondPass",
            "_source_files": ["visit_file.json"],
            "ZERO_ONE_LEFT": {
                "TimeDomainData": np.sin(np.linspace(0, 20, 2000)),
                "SampleRateInHz": 250.0,
                "FirstPacketDateTime": "2026-05-01T12:00:00Z",
                "is_virtual": True,
            },
            "ONE_TWO_LEFT": {
                "TimeDomainData": np.sin(np.linspace(0, 20, 2000)),
                "SampleRateInHz": 250.0,
                "FirstPacketDateTime": "not-a-valid-iso-date",
                "is_virtual": True,
            },
        }
        out_bu_only = DataProcessor.prepare_monopolar_review_ranking(
            [rec_bu_only, rec_virt_late],
            params={"feature_mode": "raw_lin_spec", "method": "comparison"},
            raw_json=_lead_raw_json(left_model="B33005"),
        )["hemispheres"]["Left"]
        self.assertEqual(out_bu_only["default_ui_mode"], "busch")
        self.assertEqual(out_bu_only["contrib_mode"], "busch_spectral_product")
        rj_seg_imp = _lead_raw_json(left_model="B33005")
        rj_seg_imp["Impedance"] = [
            {
                "Hemisphere": [
                    {
                        "Hemisphere": "HemisphereLocationDef.Left",
                        "SessionImpedance": {
                            "Monopolar": [
                                {
                                    "Electrode1": "Case",
                                    "Electrode2": "1A",
                                    "ResultValue": 1200.0,
                                },
                                {
                                    "Electrode1": "Case",
                                    "Electrode2": "1B",
                                    "ResultValue": 1400.0,
                                },
                                {
                                    "Electrode1": "Case",
                                    "Electrode2": "2A",
                                    "ResultValue": 5200.0,
                                },
                            ]
                        },
                    }
                ]
            }
        ]
        out_b8_ring_scope = DataProcessor.prepare_monopolar_review_ranking(
            [rec_bu_only],
            params={
                "feature_mode": "raw_lin_spec",
                "method": "behnke_8contact",
                "contact_scope": "rings_only",
            },
            raw_json=rj_seg_imp,
        )["hemispheres"]["Left"]
        self.assertIn("behnke_8contact", out_b8_ring_scope["methods"])
        # Also test virtual-only session directly
        out_virt_only = DataProcessor.prepare_monopolar_review_ranking(
            [rec_virt_late],
            params={"feature_mode": "raw_lin_spec", "method": "strelow_ring"},
            raw_json=_lead_raw_json(left_model="3389"),
        )["hemispheres"]["Left"]
        self.assertEqual(out_virt_only["recording_montage"], "virtual_or_empty")

        # Therapeutic window fusion edge branches
        fused_edge = DataProcessor.fuse_mcr_with_therapeutic_window(
            [
                {"contact": ""},
                {"contact": "1A", "score": float("nan"), "rank": "bad_rk"},
                {"contact": "1B", "score": "bad_sc", "rank": 2},
            ],
            [
                {"Contact": "1A", "Effect_mA": 1.0, "SE_mA": 3.0},
                {"Contact": "1A", "Effect_mA": 1.2, "SE_mA": 3.2},
                {"Contact": "2C", "Effect_mA": 1.5, "SE_mA": 3.5},
            ],
        )
        self.assertEqual(len(fused_edge), 3)

        # 4. View edge branches
        dv = DataView()
        self.assertEqual(
            dv._format_mcr_method_reason(None), "Estimate unavailable"
        )
        fmt_ring_miss = dv._format_mcr_method_reason(
            {
                "reason_codes": [
                    "missing_ring_pairs",
                    "virtual_proxy_excluded",
                ],
                "missing_pairs": ["01", "12", "23"],
            }
        )
        self.assertIn(
            "Missing required adjacent ring pairs",
            fmt_ring_miss,
        )
        self.assertIn(
            "Virtual KVL ring proxies are excluded",
            fmt_ring_miss,
        )
        self.assertIn("(0–1, 1–2, 2–3)", fmt_ring_miss)
        self.assertNotIn("missing_ring_pairs", fmt_ring_miss)
        dv.display_monopolar_review_ranking(
            {"legacy_mcr_snapshot": True, "hemispheres": {}}
        )
        # Unresolved lead with bipolar_channels but empty contact_rows
        h_unres = copy.deepcopy(out_bu_only)
        h_unres["lead_type"] = "unknown"
        h_unres["contact_rows"] = []
        dv.display_monopolar_review_ranking({"hemispheres": {"Left": h_unres}})
        # Busch spectral product panel render (covers wk_tab3 Busch caption & figure)
        dv.display_monopolar_review_ranking(
            {"hemispheres": {"Left": out_bu_only}}
        )
        # 4-ring lead with top1_contact="0" (adbs_compatible=False, is_v_ring=True)
        out_ring_0 = DataProcessor.prepare_monopolar_review_ranking(
            td_ring,
            params={"feature_mode": "raw_lin_spec"},
            raw_json=_lead_raw_json(left_model="3389"),
        )
        out_ring_0["hemispheres"]["Left"]["top1_contact"] = "0"
        dv.display_monopolar_review_ranking(out_ring_0)
        # Tied and split directional panel renders
        h_tied_view = copy.deepcopy(out_bu_only)
        h_tied_view["top1_contact"] = None
        h_tied_view["active_single_method"] = "behnke"
        h_tied_view["methods"]["behnke"] = copy.deepcopy(m_edge["behnke"])
        h_tied_view["methods"]["behnke"]["ranks"].pop("2C", None)
        h_tied_view["agreement"] = {
            "status": "no_consensus",
            "presentation_label": "No contact consensus",
            "agreed_contact": None,
            "unique_votes": {"behnke": "1A", "strelow": "2B"},
        }
        dv.display_monopolar_review_ranking(
            {"hemispheres": {"Left": h_tied_view}}
        )
        h_split_view = copy.deepcopy(h_tied_view)
        h_split_view["methods"]["behnke"]["top_contacts"] = ["1A"]
        dv.display_monopolar_review_ranking(
            {"hemispheres": {"Left": h_split_view}}
        )
        # _build_mcr_interactive_html_component edge branches
        h_dir_ring_scope = copy.deepcopy(out_ring_0["hemispheres"]["Left"])
        h_dir_ring_scope["lead_type"] = "directional_1_3_3_1"
        h_dir_ring_scope["contact_scope"] = "ring_4"
        h_dir_ring_scope["default_ui_mode"] = ""
        h_dir_ring_scope["method"] = "euclidean"
        h_dir_ring_scope["methods"]["behnke"] = m_edge["strelow"]
        dv._build_mcr_interactive_html_component(h_dir_ring_scope)
        h_all_unavail = copy.deepcopy(out_bu_only)
        for mk_u in ("behnke", "strelow", "busch"):
            h_all_unavail["methods"][mk_u] = {"status": "missing_inputs"}
        dv._build_mcr_interactive_html_component(h_all_unavail)
        dv._build_mcr_interactive_html_component(
            {
                "lead_type": "ring_4",
                "contact_rows": [
                    {"contact": "0", "rank": 1, "rel_pct": 100.0},
                    {"contact": "1", "rank": 2, "rel_pct": 50.0},
                ],
                "bipolar_channels": [],
            }
        )
        # Control selectboxes for Ring-Level, Behnke, and lead model override
        import streamlit as st

        st.session_state["ctrl_e_mcr_lead_ovr_Left"] = "B33005"
        with patch.object(
            st,
            "selectbox",
            side_effect=lambda lbl, options, **kw: (
                "Strelow-Derived Ring-Level Estimate (4 Rings)"
                if "Projection" in str(lbl) or "Method" in str(lbl)
                else options[0]
            ),
        ):
            c_ring = dv.display_monopolar_review_settings("ctrl_e")
            self.assertEqual(c_ring["method"], "strelow_ring")
            self.assertEqual(
                c_ring["lead_model_overrides"].get("Left"), "B33005"
            )
        with patch.object(
            st,
            "selectbox",
            side_effect=lambda lbl, options, **kw: (
                "Behnke Inverse-Square (1/d², 2025)"
                if "Projection" in str(lbl) or "Method" in str(lbl)
                else options[0]
            ),
        ):
            c_beh = dv.display_monopolar_review_settings("ctrl_b")
            self.assertEqual(c_beh["method"], "behnke")

    def test_behnke_8contact_symmetric_12pair_and_stability_contracts(
        self,
    ) -> None:
        """Verify 8-contact 12-pair Behnke symmetry, window stability, & docs."""
        vals_8c = {
            "1A1B": 12.0,
            "1A1C": 8.0,
            "1B1C": 4.0,
            "2A2B": 30.0,
            "2A2C": 18.0,
            "2B2C": 6.0,
            "1A2A": 25.0,
            "1B2B": 9.0,
            "1C2C": 3.0,
            "01": 200.0,
            "12": 20.0,
            "23": 5.0,
        }
        res_8c = DataProcessor.compute_behnke_directional_estimates(
            vals_8c, "B33005", extended_8contact=True
        )
        self.assertEqual(res_8c["status"], "available")
        for cid in ("0", "1A", "1B", "1C", "2A", "2B", "2C", "3"):
            self.assertEqual(len(res_8c["weights"][cid]), 12)
            self.assertEqual(len(res_8c["linear_contributions"][cid]), 12)
        self.assertAlmostEqual(
            res_8c["raw_scores"]["1A"], 265.1353617557, places=6
        )
        self.assertAlmostEqual(
            res_8c["raw_scores"]["0"], 215.5474977012, places=6
        )
        self.assertEqual(res_8c["unique_top_contact"], "1A")

        base_8c = _synth_bipolar_record({"0-1": {"tones": [(20.0, 6.0)]}})[
            "0-1-Left"
        ]["TimeDomainData"]
        ends_8c = {
            k: f"{k[:2]}-{k[2:]}" if len(k) == 4 else f"{k[0]}-{k[1]}"
            for k in vals_8c
        }
        amps_8c = {
            ends_8c[k]: {"signal": base_8c * math.sqrt(v)}
            for k, v in vals_8c.items()
        }
        rec_8c = _synth_bipolar_record(amps_8c)
        out_8c = DataProcessor.prepare_monopolar_review_ranking(
            [rec_8c],
            params={
                "method": "behnke_8contact",
                "extended_8contact": True,
                "feature_mode": "raw_beta",
            },
            raw_json=_lead_raw_json(left_model="B33005"),
        )["hemispheres"]["Left"]
        self.assertEqual(out_8c["top1_contact"], "1A")
        self.assertEqual(
            out_8c["methods"]["behnke_8contact"]["unique_top_contact"], "1A"
        )

        # Sliding-window temporal stability: stationary, tail-zeroed, & 1-window
        base_12s = _synth_bipolar_record(
            {"0-1": {"tones": [(20.0, 6.0)]}}, duration_sec=12.0
        )["0-1-Left"]["TimeDomainData"]
        gains_ring = {
            "0-1": 1.0,
            "0-2": 1.0,
            "0-3": 1.0,
            "1-2": 2.0,
            "1-3": 5.0,
            "2-3": 2.0,
        }
        rec_stat = _synth_bipolar_record(
            {k: {"signal": base_12s * v} for k, v in gains_ring.items()},
            duration_sec=12.0,
        )
        rj_ring = _lead_raw_json(left_model="3389")
        params_st = {
            "feature_mode": "raw_beta",
            "method": "strelow_ring",
            "window_sec": 4.0,
            "step_sec": 1.0,
        }
        st_stat = DataProcessor.prepare_monopolar_review_ranking(
            [rec_stat],
            params=params_st,
            raw_json=rj_ring,
        )["hemispheres"]["Left"]["stability"]
        self.assertTrue(st_stat["assessable"])
        self.assertEqual(st_stat["valid_windows"], 9)
        self.assertAlmostEqual(st_stat["top1_stability_pct"], 100.0, places=5)
        self.assertAlmostEqual(
            st_stat["per_contact_top1_pct"]["3"], 100.0, places=5
        )
        self.assertAlmostEqual(
            st_stat["per_contact_top1_pct"]["0"], 0.0, places=5
        )

        tail_6w = base_12s.copy()
        tail_6w[1750:] = 0.0
        rec_tail = _synth_bipolar_record(
            {k: {"signal": tail_6w * v} for k, v in gains_ring.items()},
            duration_sec=12.0,
        )
        st_tail = DataProcessor.prepare_monopolar_review_ranking(
            [rec_tail],
            params=params_st,
            raw_json=rj_ring,
        )["hemispheres"]["Left"]["stability"]
        self.assertTrue(st_tail["assessable"])
        self.assertEqual(st_tail["valid_windows"], 6)
        self.assertAlmostEqual(st_tail["top1_stability_pct"], 100.0, places=5)

        tail_1w = base_12s.copy()
        tail_1w[500:] = 0.0
        rec_one_win = _synth_bipolar_record(
            {
                k: {"signal": (tail_1w if k == "0-1" else base_12s) * v}
                for k, v in gains_ring.items()
            },
            duration_sec=12.0,
        )
        st_one = DataProcessor.prepare_monopolar_review_ranking(
            [rec_one_win],
            params=params_st,
            raw_json=rj_ring,
        )["hemispheres"]["Left"]["stability"]
        self.assertFalse(st_one["assessable"])
        self.assertEqual(st_one["valid_windows"], 1)
        self.assertIsNone(st_one["top1_stability_pct"])
        self.assertIsNone(st_one["per_contact_top1_pct"])

        # Nonstationary 3-epoch (12 s, 4 s disjoint windows) per-window oracle
        # across fooof_periodic_13_30, raw_beta, burst_long_pct, and
        # complexity_fallback.
        ep_a = np.array(
            [
                [1.18, 1.39, 2.80, 7.53],
                [2.36, 1.34, 10.67, 9.01],
                [8.46, 8.95, 10.42, 2.41],
            ]
        )
        ep_b = np.array(
            [
                [0.59, 7.50, 0.99, 1.93],
                [0.64, 0.32, 3.17, 0.34],
                [1.60, 3.29, 2.07, 3.57],
            ]
        )
        t_4s = np.arange(1000, dtype=np.float64) / 250.0
        bg_4s = sum(
            (6.0 / f_k) * np.sin(2.0 * math.pi * f_k * t_4s + 0.13 * f_k)
            for f_k in range(2, 62)
        )
        tone_4s = np.sin(2.0 * math.pi * 20.0 * t_4s)
        pot_ns = {
            i_c: np.concatenate(
                [
                    ep_a[w_i, i_c] * tone_4s + ep_b[w_i, i_c] * bg_4s
                    for w_i in range(3)
                ]
            )
            for i_c in range(4)
        }
        sigs_ns = {
            f"{i_c}-{j_c}": pot_ns[i_c] - pot_ns[j_c]
            for i_c in range(4)
            for j_c in range(i_c + 1, 4)
        }
        rec_ns = _synth_bipolar_record(
            {p_k: {"signal": s_v} for p_k, s_v in sigs_ns.items()},
            duration_sec=12.0,
        )
        for f_mode, exp_valid, exp_top, exp_stab in (
            ("fooof_periodic_13_30", 3, "3", 200.0 / 3.0),
            ("raw_beta", 3, "3", 100.0 / 3.0),
            ("burst_long_pct", 0, "2", None),
            ("complexity_fallback", 3, "1", 200.0 / 3.0),
        ):
            p_ns = {
                "feature_mode": f_mode,
                "method": "strelow_ring",
                "window_sec": 4.0,
                "step_sec": 4.0,
            }
            h_ns = DataProcessor.prepare_monopolar_review_ranking(
                [rec_ns], params=p_ns, raw_json=rj_ring
            )["hemispheres"]["Left"]
            self.assertEqual(h_ns["top1_contact"], exp_top)
            st_ns = h_ns["stability"]
            self.assertEqual(st_ns["valid_windows"], exp_valid)
            if exp_stab is None:
                self.assertFalse(st_ns["assessable"])
                self.assertIsNone(st_ns["top1_stability_pct"])
                self.assertIsNone(st_ns["per_contact_top1_pct"])
            else:
                self.assertTrue(st_ns["assessable"])
                self.assertAlmostEqual(
                    st_ns["top1_stability_pct"], exp_stab, places=5
                )

        # CSS selector & documentation status-code contract parity
        css_path = os.path.join(
            APP_DIR, "assets", "styles", "mcr_workbench.css"
        )
        view_path = os.path.join(APP_DIR, "views", "monopolar_review_view.py")
        with open(css_path, encoding="utf-8") as fh:
            css_txt = fh.read()
        with open(view_path, encoding="utf-8") as fh:
            view_txt = fh.read()
        self.assertIn(".mcr-matrix-mhdr", css_txt)
        self.assertIn(".mcr-method-matrix-hdr", css_txt)
        self.assertIn(".mcr-matrix-cell--top2", css_txt)
        self.assertNotIn(".mcr-matrix-hdr", css_txt)
        self.assertIn('class="mcr-matrix-mhdr"', view_txt)
        self.assertIn("mcr-matrix-cell--top2", view_txt)
        self.assertIsNotNone(h_ns["top2_contact"])
        self.assertIsNotNone(h_ns["contact_rows"][0]["rank"])
        self.assertIsNotNone(h_ns["contact_rows"][0]["rel_pct"])

        expected_codes = (
            "unanimous",
            "majority",
            "available_unanimous",
            "single_method",
            "single_method_tied",
            "no_consensus",
            "unavailable",
        )
        obsolete_codes = (
            "consensus_3_of_3",
            "consensus_2_of_3",
            "tied_consensus",
            "single_method_only",
        )
        for rel_doc in (
            ("docs", "technical", "methods-and-validation.md"),
            ("docs", "technical", "methods-and-validation.de.md"),
            ("docs", "technical", "methods-and-validation.zh.md"),
            ("docs", "clinical-manual", "directional-mcr-and-impedance.md"),
            ("docs", "clinical-manual", "directional-mcr-and-impedance.de.md"),
            ("docs", "clinical-manual", "directional-mcr-and-impedance.zh.md"),
        ):
            doc_p = os.path.join(APP_DIR, *rel_doc)
            with open(doc_p, encoding="utf-8") as fh:
                doc_txt = fh.read()
            for code_tok in expected_codes:
                self.assertIn(code_tok, doc_txt)
            for bad_tok in obsolete_codes:
                self.assertNotIn(bad_tok, doc_txt)

    def test_comparison_mode_dissent_and_runner_up_contracts(self) -> None:
        """Verify comparison-mode dissenting/agreed runner-up and provenance."""
        fs = 250.0
        base_wave = np.asarray(
            _synth_bipolar_record({"0-1": {"tones": [(20.0, 6.0)]}})[
                "0-1-Left"
            ]["TimeDomainData"],
            dtype=np.float64,
        )
        # Exact dissenting-Behnke potential fixture: Behnke -> 2B (#2 = 2C),
        # Strelow -> 2C (#2 = 1C), Busch -> 2C (#2 = 2A) => 2/3 majority on 2C.
        pots = {
            "0": -0.46 * base_wave,
            "1A": -3.97 * base_wave,
            "1B": -0.31 * base_wave,
            "1C": -9.45 * base_wave,
            "2A": 2.93 * base_wave,
            "2B": -6.22 * base_wave,
            "2C": 6.11 * base_wave,
            "3": 19.17 * base_wave,
        }
        pots["1"] = (pots["1A"] + pots["1B"] + pots["1C"]) / 3.0
        pots["2"] = (pots["2A"] + pots["2B"] + pots["2C"]) / 3.0
        pair_defs = (
            ("0-1", "0", "1"),
            ("1-2", "1", "2"),
            ("2-3", "2", "3"),
            ("0-2", "0", "2"),
            ("1-3", "1", "3"),
            ("1A-1B", "1A", "1B"),
            ("1A-1C", "1A", "1C"),
            ("1B-1C", "1B", "1C"),
            ("2A-2B", "2A", "2B"),
            ("2A-2C", "2A", "2C"),
            ("2B-2C", "2B", "2C"),
            ("1A-2A", "1A", "2A"),
            ("1B-2B", "1B", "2B"),
            ("1C-2C", "1C", "2C"),
        )
        rec_dissent: dict[str, Any] = {"key": "2026-06-01T10:00:00Z"}
        for disp_p, c_a, c_b in pair_defs:
            rec_dissent[f"{disp_p}-Left"] = {
                "TimeDomainData": (pots[c_a] - pots[c_b]).tolist(),
                "SampleRateInHz": fs,
                "FirstPacketDateTime": "2026-06-01T10:00:00Z",
            }
        rj_dir = _lead_raw_json(left_model="B33005")

        res_cmp = DataProcessor.prepare_monopolar_review_ranking(
            [rec_dissent],
            params={"feature_mode": "raw_beta", "method": "comparison"},
            raw_json=rj_dir,
        )
        h_cmp = res_cmp["hemispheres"]["Left"]
        self.assertEqual(h_cmp["methods"]["behnke"]["unique_top_contact"], "2B")
        self.assertEqual(
            h_cmp["methods"]["strelow"]["unique_top_contact"], "2C"
        )
        self.assertEqual(h_cmp["methods"]["busch"]["unique_top_contact"], "2C")
        self.assertEqual(h_cmp["agreement"]["status"], "majority")
        self.assertEqual(h_cmp["agreement"]["agreed_contact"], "2C")
        self.assertEqual(
            h_cmp["agreement"]["dissenting_votes"], {"behnke": "2B"}
        )
        self.assertEqual(h_cmp["top1_contact"], "2C")
        self.assertEqual(h_cmp["top2_contact"], "2B")
        self.assertNotEqual(h_cmp["top2_contact"], h_cmp["top1_contact"])
        self.assertEqual(h_cmp["top2_source"], "dissenting_top1:behnke")
        self.assertEqual(h_cmp["z_cog_source_method"], "strelow")
        self.assertEqual(h_cmp["stability"]["source_method_id"], "strelow")
        self.assertIsNone(h_cmp["ranking_source_method"])
        self.assertEqual(
            [r["contact"] for r in h_cmp["contact_rows"]],
            ["1A", "1B", "1C", "2A", "2B", "2C"],
        )
        for r_item in h_cmp["contact_rows"]:
            self.assertIsNone(r_item["rank"])
            self.assertIsNone(r_item["rel_pct"])
            if r_item["contact"] == "2C":
                self.assertEqual(r_item["cluster"], "Agreed #1")
            elif r_item["contact"] == "2B":
                self.assertEqual(r_item["cluster"], "Dissenting #1")
            else:
                self.assertEqual(r_item["cluster"], "See Per-Method Ranks")

        # Single-method controls on the same fixture must preserve method ranks
        for m_single, exp_t1, exp_t2 in (
            ("behnke", "2B", "2C"),
            ("strelow", "2C", "2B"),
            ("busch", "2C", "2A"),
        ):
            h_s = DataProcessor.prepare_monopolar_review_ranking(
                [rec_dissent],
                params={"feature_mode": "raw_beta", "method": m_single},
                raw_json=rj_dir,
            )["hemispheres"]["Left"]
            self.assertEqual(h_s["ranking_source_method"], m_single)
            self.assertEqual(h_s["top1_contact"], exp_t1)
            self.assertEqual(h_s["top2_contact"], exp_t2)
            self.assertNotEqual(h_s["top2_contact"], h_s["top1_contact"])
            self.assertEqual(h_s["top2_source"], m_single)
            self.assertEqual(h_s["contact_rows"][0]["contact"], exp_t1)
            self.assertEqual(h_s["contact_rows"][0]["rank"], 1)
            self.assertAlmostEqual(
                float(h_s["contact_rows"][0]["rel_pct"]), 100.0, places=5
            )
            self.assertEqual(h_s["contact_rows"][1]["contact"], exp_t2)
            self.assertEqual(h_s["contact_rows"][1]["rank"], 2)

        # Render comparison fixture through DataView and verify KPI cards + table
        import streamlit as st

        dv = DataView()

        def _render_and_capture(mcr_payload: dict[str, Any], k_pfx: str):
            md_list: list[str] = []
            df_map: dict[str, Any] = {}
            with (
                patch.object(
                    st,
                    "markdown",
                    side_effect=lambda body, *a, **k: md_list.append(str(body)),
                ),
                patch.object(
                    dv,
                    "display_readonly_dataframe",
                    side_effect=lambda df, *a, **k: df_map.__setitem__(
                        str(k.get("key", len(df_map))), df.copy()
                    ),
                ),
            ):
                dv.display_monopolar_review_ranking(
                    mcr_payload,
                    key_prefix=k_pfx,
                )
            kpi_md = next((m for m in md_list if "dbs-kpi-grid--mcr" in m), "")
            act_df = next(
                (
                    v
                    for k, v in df_map.items()
                    if "_contacts_act_Left" in k and len(v) == 6
                ),
                None,
            )
            return kpi_md, act_df

        kpi_b, df_b = _render_and_capture(res_cmp, "mcr_dissent_behnke")
        self.assertIn("Contact 2C", kpi_b)
        self.assertIn("Contact 2B", kpi_b)
        self.assertEqual(kpi_b.count("Contact 2C"), 1)
        self.assertIn("Dissenting #1 (Behnke)", kpi_b)
        self.assertIsNotNone(df_b)
        df_b_idx = df_b.set_index("Contact")
        self.assertEqual(str(df_b_idx.loc["2C", "Rank"]), "1st (Agreed)")
        self.assertEqual(
            str(df_b_idx.loc["2B", "Rank"]), "Dissenting 1st (Behnke)"
        )
        self.assertEqual(str(df_b_idx.loc["1A", "Rank"]), "—")

        # Cover dissenting Strelow, dissenting Busch, 3/3 agreed-#2, 3/3 split-#2,
        # 2/2 available unanimous, 3-way split, and tied leader states.
        for case_id, votes_cfg, r2_cfg, exp_t1, exp_t2, exp_src, exp_badge in (
            (
                "dissent_strelow",
                {"behnke": "1A", "strelow": "2A", "busch": "1A"},
                {"behnke": "1B", "strelow": "1A", "busch": "1C"},
                "1A",
                "2A",
                "dissenting_top1:strelow",
                "Dissenting #1 (Strelow)",
            ),
            (
                "dissent_busch",
                {"behnke": "1A", "strelow": "1A", "busch": "1B"},
                {"behnke": "1B", "strelow": "1B", "busch": "1A"},
                "1A",
                "1B",
                "dissenting_top1:busch",
                "Dissenting #1 (Busch)",
            ),
            (
                "unanimous_agreed_r2",
                {"behnke": "1A", "strelow": "1A", "busch": "1A"},
                {"behnke": "1B", "strelow": "1B", "busch": "1B"},
                "1A",
                "1B",
                "agreed_rank2:behnke,strelow,busch",
                "Agreed #2",
            ),
            (
                "unanimous_split_r2",
                {"behnke": "1A", "strelow": "1A", "busch": "1A"},
                {"behnke": "1B", "strelow": "1C", "busch": "2A"},
                "1A",
                None,
                None,
                "Runner-Up",
            ),
        ):
            p_case = copy.deepcopy(res_cmp)
            h_c = p_case["hemispheres"]["Left"]
            if "dual_views" in h_c:
                del h_c["dual_views"]
            for m_k, top_c in votes_cfg.items():
                r2_c = r2_cfg[m_k]
                others = [
                    c
                    for c in ("1A", "1B", "1C", "2A", "2B", "2C")
                    if c not in (top_c, r2_c)
                ]
                ordered_m = [top_c, r2_c, *others]
                h_c["methods"][m_k]["unique_top_contact"] = top_c
                h_c["methods"][m_k]["top_contacts"] = [top_c]
                h_c["methods"][m_k]["sorted_contacts"] = ordered_m
                h_c["methods"][m_k]["ranks"] = {
                    c: idx + 1 for idx, c in enumerate(ordered_m)
                }
            h_c["agreement"] = DataProcessor.compute_method_agreement(
                h_c["methods"],
                ("behnke", "strelow", "busch"),
                ("1A", "1B", "1C", "2A", "2B", "2C"),
            )
            h_c["top1_contact"] = exp_t1
            h_c["top2_contact"] = exp_t2
            h_c["top2_source"] = exp_src
            for r_row in h_c["contact_rows"]:
                c_k = r_row["contact"]
                r_row["rank"] = None
                r_row["rel_pct"] = None
                r_row["cluster"] = (
                    "Agreed #1"
                    if c_k == exp_t1
                    else (
                        (
                            "Dissenting #1"
                            if str(exp_src or "").startswith("dissenting_top1:")
                            else "Agreed #2"
                        )
                        if c_k == exp_t2
                        else "See Per-Method Ranks"
                    )
                )
            kpi_c, df_c = _render_and_capture(p_case, f"mcr_{case_id}")
            self.assertIn(f"Contact {exp_t1}", kpi_c)
            self.assertIn(exp_badge, kpi_c)
            df_c_idx = df_c.set_index("Contact")
            self.assertEqual(str(df_c_idx.loc[exp_t1, "Rank"]), "1st (Agreed)")
            if exp_t2 is not None:
                self.assertIn(f"Contact {exp_t2}", kpi_c)
                self.assertEqual(kpi_c.count(f"Contact {exp_t1}"), 1)
            else:
                self.assertIn("Not assessable", kpi_c)
                for c_other in ("1B", "1C", "2A", "2B", "2C"):
                    self.assertEqual(str(df_c_idx.loc[c_other, "Rank"]), "—")

        # Direct producer verification of 2/2 available split (Busch excluded)
        rec_2of2 = {
            k: v
            for k, v in rec_dissent.items()
            if not k.startswith(("0-1-", "1-2-", "2-3-", "0-2-", "1-3-"))
        }
        h_2of2 = DataProcessor.prepare_monopolar_review_ranking(
            [rec_2of2],
            params={"feature_mode": "raw_beta", "method": "comparison"},
            raw_json=rj_dir,
        )["hemispheres"]["Left"]
        self.assertEqual(h_2of2["methods"]["busch"]["status"], "missing_inputs")
        self.assertEqual(h_2of2["agreement"]["status"], "no_consensus")
        self.assertIsNone(h_2of2["top1_contact"])
        self.assertIsNone(h_2of2["top2_contact"])
        self.assertIsNone(h_2of2["top2_source"])
        self.assertIsNone(h_2of2["ranking_source_method"])

        # Direct producer verification of 3/3 unanimous with majority #2 vs shared #2 contact
        pots_u = {
            "0": -25.0 * base_wave,
            "1A": 14.0 * base_wave,
            "1B": 7.0 * base_wave,
            "1C": 0.5 * base_wave,
            "2A": 1.5 * base_wave,
            "2B": 0.8 * base_wave,
            "2C": 0.2 * base_wave,
            "3": 0.1 * base_wave,
        }
        pots_u["1"] = (pots_u["1A"] + pots_u["1B"] + pots_u["1C"]) / 3.0
        pots_u["2"] = (pots_u["2A"] + pots_u["2B"] + pots_u["2C"]) / 3.0
        rec_unanim: dict[str, Any] = {"key": "2026-06-01T10:00:00Z"}
        for disp_p, c_a, c_b in pair_defs:
            rec_unanim[f"{disp_p}-Left"] = {
                "TimeDomainData": (pots_u[c_a] - pots_u[c_b]).tolist(),
                "SampleRateInHz": fs,
                "FirstPacketDateTime": "2026-06-01T10:00:00Z",
            }
        h_unanim = DataProcessor.prepare_monopolar_review_ranking(
            [rec_unanim],
            params={"feature_mode": "raw_beta", "method": "comparison"},
            raw_json=rj_dir,
        )["hemispheres"]["Left"]
        self.assertEqual(h_unanim["agreement"]["status"], "unanimous")
        self.assertEqual(h_unanim["top1_contact"], "1A")
        self.assertEqual(h_unanim["top2_contact"], "1C")
        self.assertEqual(h_unanim["top2_source"], "agreed_rank2:behnke,strelow")
        self.assertIsNone(h_unanim["ranking_source_method"])

        pair_amps_unanim_r2 = {
            "0-2": 20.0,
            "1-3": 4.0,
            "1A-1B": 18.0,
            "1A-1C": 14.0,
            "1B-1C": 10.0,
            "1A-2A": 16.0,
            "1B-2B": 9.0,
            "1C-2C": 2.0,
            "2A-2B": 3.0,
            "2A-2C": 2.0,
            "2B-2C": 1.5,
        }
        rec_unanim_r2: dict[str, Any] = {"key": "2026-06-01T10:00:00Z"}
        for disp_p, amp in pair_amps_unanim_r2.items():
            rec_unanim_r2[f"{disp_p}-Left"] = {
                "TimeDomainData": (amp * base_wave).tolist(),
                "SampleRateInHz": fs,
                "FirstPacketDateTime": "2026-06-01T10:00:00Z",
            }
        h_unanim_r2 = DataProcessor.prepare_monopolar_review_ranking(
            [rec_unanim_r2],
            params={"feature_mode": "raw_beta", "method": "comparison"},
            raw_json=rj_dir,
        )["hemispheres"]["Left"]
        self.assertEqual(h_unanim_r2["agreement"]["status"], "unanimous")
        self.assertEqual(h_unanim_r2["top1_contact"], "1A")
        self.assertEqual(h_unanim_r2["top2_contact"], "1B")
        self.assertEqual(
            h_unanim_r2["top2_source"], "agreed_rank2:behnke,strelow,busch"
        )
        self.assertIsNone(h_unanim_r2["ranking_source_method"])

        # Verify ordinal superscripts & clean SVG contact labels in MCR component
        comp_html_dissent = dv._build_mcr_interactive_html_component(
            h_cmp, key_prefix="mcr_ord_check"
        )
        self.assertIn("1<sup>st</sup>", comp_html_dissent)
        self.assertIn("2<sup>nd</sup>", comp_html_dissent)
        self.assertIn("3<sup>rd</sup>", comp_html_dissent)
        self.assertIn("4<sup>th</sup>", comp_html_dissent)
        self.assertIn("5<sup>th</sup>", comp_html_dissent)
        self.assertIn("6<sup>th</sup>", comp_html_dissent)
        self.assertNotIn("[B·S]", comp_html_dissent)
        self.assertNotIn("[S·Bu]", comp_html_dissent)
        self.assertNotIn("[Bu]", comp_html_dissent)
        self.assertIn("1<sup>st</sup> Candidate Contact", kpi_b)
        self.assertIn("2<sup>nd</sup> Runner-Up Contact", kpi_b)


if __name__ == "__main__":
    unittest.main()
