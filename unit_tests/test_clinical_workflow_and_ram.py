"""Unit tests for Typed Session-State, Zero-Copy RAM Buffers, and Clinical Workflow Upgrades."""

from __future__ import annotations

import json
import os
import sys
import unittest

import numpy as np
import pandas as pd

_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from core.config import (
    MEDTRONIC_LEAD_SPECS,
    format_dbs_target,
    resolve_lead_spec,
)
from core.report_exporter import ClinicalReportExporter
from core.session_store import (
    KEY_ECG_REMOVED_LATEST,
    KEY_LFP_CACHED_PLOT_DATA,
    KEY_LFP_DATA_CACHE_KEY,
    KEY_MULTI_FILE_CACHE_STATE,
    KEY_STIM_REMOVED_LATEST,
    SessionStateStore,
    as_readonly_float64_array,
    clone_timedomain_records_shallow,
    compact_json_timedomain_buffers,
)
from model import DataModel
from processor import DataProcessor


class TestZeroCopyBuffersAndSessionStore(unittest.TestCase):
    """Verify zero-copy read-only np.float64 buffers and typed SessionStateStore."""

    def test_as_readonly_float64_array_zero_copy_and_immutable(self) -> None:
        raw_list = [1.25, -2.5, 3.75, 0.0, 4.125]
        arr1 = as_readonly_float64_array(raw_list)
        self.assertIsInstance(arr1, np.ndarray)
        self.assertEqual(arr1.dtype, np.float64)
        self.assertTrue(arr1.flags.c_contiguous)
        self.assertFalse(arr1.flags.writeable)

        # Calling again on an already contiguous read-only float64 array is O(1)
        # identity
        arr2 = as_readonly_float64_array(arr1)
        self.assertIs(arr1, arr2)

        with self.assertRaises(ValueError):
            arr1[0] = 99.0

    def test_clone_timedomain_records_shallow_shares_signal_memory(
        self,
    ) -> None:
        sig = as_readonly_float64_array(np.linspace(-10.0, 10.0, 1000))
        records = [
            {
                "key": "2026-03-01T10:00:00Z",
                "ZERO_TWO_LEFT": {
                    "TimeDomainData": sig,
                    "SampleRateInHz": 250.0,
                    "Integrity": {"has_gaps": False, "n_packets": 10},
                    "PairedLfp": {"points": [{"t": 0.0, "lfp": 42.0}]},
                },
            }
        ]
        cloned = clone_timedomain_records_shallow(records)
        self.assertEqual(len(cloned), 1)
        self.assertIsNot(cloned, records)
        self.assertIsNot(
            cloned[0]["ZERO_TWO_LEFT"], records[0]["ZERO_TWO_LEFT"]
        )

        # Underlying waveform memory is shared zero-copy and read-only
        cloned_sig = cloned[0]["ZERO_TWO_LEFT"]["TimeDomainData"]
        self.assertTrue(np.shares_memory(sig, cloned_sig))
        self.assertFalse(cloned_sig.flags.writeable)

        # Mutating nested metadata dicts on the clone never mutates upstream
        cloned[0]["ZERO_TWO_LEFT"]["Integrity"]["has_gaps"] = True
        cloned[0]["ZERO_TWO_LEFT"]["PairedLfp"]["points"].append(
            {"t": 0.5, "lfp": 50.0}
        )
        self.assertFalse(records[0]["ZERO_TWO_LEFT"]["Integrity"]["has_gaps"])
        self.assertEqual(
            len(records[0]["ZERO_TWO_LEFT"]["PairedLfp"]["points"]), 1
        )

    def test_compact_json_timedomain_buffers_and_pruned_export_roundtrip(
        self,
    ) -> None:
        raw_json = {
            "PatientInformation": {
                "Final": {"PatientFirstName": "Test", "PatientLastName": "User"}
            },
            "BrainSenseTimeDomain": [
                {
                    "FirstPacketDateTime": "2026-03-01T10:00:00.000Z",
                    "Channel": "ZERO_TWO_LEFT",
                    "SampleRateInHz": 250.0,
                    "TimeDomainData": [0.1, 0.2, 0.3, 0.4, 0.5],
                }
            ],
        }
        compact_json_timedomain_buffers(raw_json)
        td_buf = raw_json["BrainSenseTimeDomain"][0]["TimeDomainData"]
        self.assertIsInstance(td_buf, np.ndarray)
        self.assertFalse(td_buf.flags.writeable)

        # Snapshot pruned dataset must convert ndarray back to JSON-serializable
        # Python list
        sel_df = pd.DataFrame(
            [
                {
                    "Date Time": "2026-03-01T10:00:00.000Z",
                    "Channel": "ZERO_TWO_LEFT",
                }
            ]
        )
        pruned = ClinicalReportExporter.build_pruned_dataset(
            raw_json,
            DataModel.FIELDS_TO_CHECK,
            {
                "selected_data": ["BrainSense Streaming"],
                "streaming": {
                    "BrainSense Streaming": {"selected_records": sel_df}
                },
            },
        )
        encoded = json.dumps(pruned)
        self.assertIn("0.1", encoded)

    def test_session_state_store_eviction_and_typed_configs(self) -> None:
        backing: dict[str, object] = {
            KEY_ECG_REMOVED_LATEST: [{"big": "ecg"}],
            KEY_STIM_REMOVED_LATEST: [{"big": "stim"}],
            KEY_LFP_DATA_CACHE_KEY: ("old_fp",),
            KEY_LFP_CACHED_PLOT_DATA: [{"lfp": 1}],
            "BrainSense Streaming_template_mode_seg": "Adaptive Gain (Aggressive)",
            "BrainSense Streaming_template_gain": 1.15,
            "BrainSense Streaming_ch_decision_ZERO_TWO_LEFT": "Apply PATS ECG Subtraction",
            "BrainSense Streaming_stim_freq_mode_seg": "Manual Override (Hz)",
            "BrainSense Streaming_stim_freq_hz": 180.0,
            "BrainSense Streaming_parrm_peaks_ZERO_TWO_LEFT": [
                "125.0 Hz (+18 dB)",
                62.5,
            ],
        }
        store = SessionStateStore(backing)
        fp1 = (("visit1.json", 1024),)
        changed = store.sync_dataset_fingerprint(fp1)
        self.assertTrue(changed)
        self.assertNotIn(KEY_ECG_REMOVED_LATEST, backing)
        self.assertNotIn(KEY_STIM_REMOVED_LATEST, backing)
        self.assertNotIn(KEY_LFP_CACHED_PLOT_DATA, backing)

        # Same fingerprint does not evict newly populated cache
        store.set_multi_file_cache(fp1, {"merged": True})
        self.assertFalse(store.sync_dataset_fingerprint(fp1))
        self.assertEqual(store.get_multi_file_cache(fp1), {"merged": True})

        # Switching patient upload evicts multi-file cache too
        fp2 = (("visit2.json", 2048),)
        self.assertTrue(store.sync_dataset_fingerprint(fp2))
        self.assertNotIn(KEY_MULTI_FILE_CACHE_STATE, backing)

        pats_cfg = store.read_pats_widget_config("BrainSense Streaming")
        self.assertEqual(pats_cfg.template_mode, "aggressive")
        self.assertAlmostEqual(pats_cfg.template_gain, 1.15)
        self.assertTrue(pats_cfg.apply_subtraction)
        self.assertEqual(pats_cfg.channel_decisions, {"ZERO_TWO_LEFT": True})

        stim_cfg = store.read_stim_artifact_widget_config(
            "BrainSense Streaming"
        )
        self.assertEqual(stim_cfg.stim_freq_mode, "manual")
        self.assertAlmostEqual(stim_cfg.stim_freq_hz, 180.0)
        self.assertEqual(
            stim_cfg.selected_peaks_by_channel["ZERO_TWO_LEFT"], [125.0, 62.5]
        )

    def test_collect_exportable_ui_state_skips_heavy_caches(self) -> None:
        mock_state = {
            "_multi_file_cache_state": {"huge": [1] * 1000},
            "_active_dataset_fingerprint": (("a.json", 10),),
            "stim_removed_data_latest": [{"huge": 2}],
            "ecg_removed_data_latest": [{"huge": 3}],
            "BrainSense Streaming_fp1": 6.5,
            "clinical_visit_preset_mode": "Outpatient Follow-Up",
        }
        exported = ClinicalReportExporter.collect_exportable_ui_state(
            mock_state
        )
        self.assertNotIn("_multi_file_cache_state", exported)
        self.assertNotIn("_active_dataset_fingerprint", exported)
        self.assertNotIn("stim_removed_data_latest", exported)
        self.assertNotIn("ecg_removed_data_latest", exported)
        self.assertEqual(exported.get("BrainSense Streaming_fp1"), 6.5)
        self.assertEqual(
            exported.get("clinical_visit_preset_mode"), "Outpatient Follow-Up"
        )


class TestClinicalWorkflowUpgrades(unittest.TestCase):
    """Verify clinical routine upgrades across DSP, Model, and Exporter."""

    def test_percept_compatible_sensing_pair_and_tw_fusion(self) -> None:
        # Level 1 segment -> 0-2 symmetric sandwich (aDBS-ready)
        r_1b = DataProcessor.resolve_percept_compatible_sensing_pair("1b")
        self.assertTrue(r_1b["adbs_compatible"])
        self.assertEqual(r_1b["recommended_pair"], "0–2")
        self.assertEqual(r_1b["percept_json_code"], "ZERO_TWO")

        # Level 2 segment with flagged flanking ring 3 -> aDBS blocked with
        # impedance warning
        r_2a_warn = DataProcessor.resolve_percept_compatible_sensing_pair(
            "2a", flagged_contacts={"3": 5200}
        )
        self.assertFalse(r_2a_warn["adbs_compatible"])
        self.assertEqual(r_2a_warn["recommended_pair"], "1–3")
        self.assertIn("5,200 Ω", r_2a_warn["impedance_warning"])

        # Distal tip 0 -> asymmetric passive only
        r_0 = DataProcessor.resolve_percept_compatible_sensing_pair("0")
        self.assertFalse(r_0["adbs_compatible"])
        self.assertIn("Asymmetric", r_0["recommended_pair"])

        # Fuse LFP MCR ranking with bedside Therapeutic Window (TW = SE - EFF)
        ranking_rows = [
            {"Rank": 1, "Contact": "1b", "rel_pct": 88.5},
            {"Rank": 2, "Contact": "2a", "rel_pct": 72.0},
            {"Rank": 3, "Contact": "0", "rel_pct": 64.0},
        ]
        tw_entries = [
            {
                "Contact": "1b",
                "Effect_mA": 1.2,
                "SE_mA": 3.8,
                "SE_Type": "Capsular pull",
            },
            {
                "Contact": "2a",
                "Effect_mA": 2.0,
                "SE_mA": 2.6,
                "SE_Type": "Dysarthria",
            },
            {
                "Contact": "0",
                "Effect_mA": 2.5,
                "SE_mA": 2.2,
                "SE_Type": "Paresthesia",
            },
        ]
        fused = DataProcessor.fuse_mcr_with_therapeutic_window(
            ranking_rows, tw_entries
        )
        self.assertEqual(len(fused), 3)
        self.assertAlmostEqual(fused[0]["TW_mA"], 2.6)
        self.assertIn("Wide TW", fused[0]["TW_Class"])
        self.assertIn(
            "Wide bedside TW (≥2.0 mA) + top-tier LFP estimate",
            fused[0]["Clinical_Recommendation"],
        )
        self.assertTrue(fused[0]["aDBS_Ready"])

        self.assertAlmostEqual(fused[1]["TW_mA"], 0.6)
        self.assertIn("Narrow TW", fused[1]["TW_Class"])

        self.assertAlmostEqual(fused[2]["TW_mA"], -0.3)
        self.assertIn("Avoid", fused[2]["Clinical_Recommendation"])

    def test_medication_schedule_parser_and_adbs_percentile_calculator(
        self,
    ) -> None:
        meds = DataProcessor.parse_medication_schedule_hours(
            "07:30, 11:30; 15:45 | 20:00, invalid, 29:00, 07:30"
        )
        self.assertEqual(len(meds), 4)
        self.assertEqual(
            [m["label"] for m in meds], ["07:30", "11:30", "15:45", "20:00"]
        )
        self.assertAlmostEqual(meds[2]["hour_float"], 15.75)

        # Synthetic 24h LFP Timeline with high daytime beta (100-300 a.u.) and
        # low nocturnal sleep beta (20 a.u.)
        pts = []
        for hr in range(24):
            val = 100.0 + (hr - 8) * 15.0 if 8 <= hr < 22 else 20.0
            pts.append(
                {"DateTime": f"2026-03-10T{hr:02d}:00:00Z", "Left_LFP": val}
            )
            pts.append(
                {
                    "DateTime": f"2026-03-10T{hr:02d}:30:00Z",
                    "Left_LFP": val + 5.0,
                }
            )

        prop_waking = DataProcessor.compute_adbs_threshold_proposal(
            pts, lower_pct=25.0, upper_pct=75.0, waking_only=True
        )
        prop_all24 = DataProcessor.compute_adbs_threshold_proposal(
            pts, lower_pct=25.0, upper_pct=75.0, waking_only=False
        )
        self.assertTrue(prop_waking["has_proposals"])
        left_wake = prop_waking["hemispheres"]["Left"]
        left_all = prop_all24["hemispheres"]["Left"]
        self.assertGreater(
            left_wake["proposed_lower_au"], left_all["proposed_lower_au"]
        )
        self.assertEqual(left_wake["n_reference_samples"], 28)

    def test_clinical_triage_alerts_and_bilingual_emr_notes(self) -> None:
        synthetic_percept = {
            "SessionDate": "2026-04-15T09:30:00Z",
            "PatientInformation": {
                "Final": {
                    "PatientFirstName": "Hans",
                    "PatientLastName": "Mustermann",
                    "PatientGender": "GenderDef.MALE",
                    "Diagnosis": "DiagnosisDef.ParkinsonsDisease",
                }
            },
            "DeviceInformation": {
                "Final": {
                    "Neurostimulator": "Percept PC B35200",
                    "NeurostimulatorLocation": "ImplantLocationDef.LeftChest",
                    "ImplantDate": "2024-06-01T00:00:00Z",
                }
            },
            "BatteryInformation": {
                "BatteryPercentage": 8,
                "BatteryStatus": "BatteryStatusDef.ERI",
                "EstimatedBatteryLifeMonths": 2,
            },
            "LeadConfiguration": {
                "Final": [
                    {
                        "Hemisphere": "HemisphereLocationDef.Left",
                        "Model": "LeadModelDef.SEN_SIGHT_B33005",
                        "LeadLocation": "LeadLocationDef.STN",
                    }
                ]
            },
            "Impedance": [
                {
                    "ImpedanceDateTime": "2026-04-15T09:31:00Z",
                    "TestCurrentMA": 0.07,
                    "Hemisphere": [
                        {
                            "Hemisphere": "HemisphereLocationDef.Left",
                            "SessionImpedance": {
                                "Monopolar": [
                                    {
                                        "Electrode1": "Case",
                                        "Electrode2": "Electrode_0",
                                        "ResultValue": 1150,
                                    },
                                    {
                                        "Electrode1": "Case",
                                        "Electrode2": "Electrode_1a",
                                        "ResultValue": 5400,
                                    },
                                    {
                                        "Electrode1": "Case",
                                        "Electrode2": "Electrode_2",
                                        "ResultValue": 180,
                                    },
                                ]
                            },
                        }
                    ],
                }
            ],
            "BrainSenseTimeDomain": [
                {
                    "FirstPacketDateTime": "2026-04-15T09:32:00.000Z",
                    "Channel": "ZERO_TWO_LEFT",
                    "SampleRateInHz": 250.0,
                    "TimeDomainData": [0.5, -0.5, 0.25, -0.25] * 64,
                }
            ],
        }
        model = DataModel()
        model.load_and_process_data(
            json.dumps(synthetic_percept).encode("utf-8"),
            file_name="synthetic_percept.json",
        )
        triage = model.get_clinical_triage_alerts()
        self.assertTrue(triage["has_alerts"])
        self.assertGreaterEqual(triage["critical_count"], 2)
        self.assertTrue(triage["left_ipg_pocket"])
        self.assertIn("1A", triage["flagged_contacts_by_hemi"].get("Left", {}))
        self.assertIn("2", triage["flagged_contacts_by_hemi"].get("Left", {}))
        categories = {a["category"] for a in triage["alerts"]}
        self.assertIn("impedance", categories)
        self.assertIn("battery", categories)
        self.assertIn("ecg_pocket", categories)

        ui_state_tw = {
            "Survey_mcr_tw_table_Left": [
                {
                    "Contact": "1b",
                    "Effect_mA": 1.4,
                    "SE_mA": 3.6,
                    "SE_Type": "Dysarthria",
                },
            ]
        }
        note_en = model.generate_emr_clinical_note(
            export_context={"selected_data": ["Impedance"]},
            clinician_notes="Good right-hand bradykinesia benefit at 1.8 mA.",
            lang="EN",
            ui_state=ui_state_tw,
        )
        note_de = model.generate_emr_clinical_note(
            export_context={"selected_data": ["Impedance"]},
            clinician_notes="Gute Besserung der Rigor-Symptomatik rechts.",
            lang="DE",
            ui_state=ui_state_tw,
        )
        self.assertIn(
            "OUTPATIENT DBS PROGRAMMING & LFP BIOMARKER NOTE", note_en
        )
        self.assertIn("TW 2.2 mA", note_en)
        self.assertIn("THS-AMBULANZBEFUND", note_de)
        self.assertIn("Links Klinisches Therapiefenster", note_de)
        self.assertIn("TW 2.2 mA", note_de)
        self.assertIn("Gute Besserung der Rigor-Symptomatik rechts.", note_de)

    def test_medtronic_3391_lead_geometry_mcr_rc_warning_and_template_html_report(
        self,
    ) -> None:
        """Verify full Medtronic Model 3391 lead catalog support (4-ring
          omnidirectional,
        3.0 mm contact length, 4.0 mm edge spacing, 7.0 mm center-to-center
          pitch,
        24.0 mm active span, ALIC/AIC OCD target, Percept RC B35300
          incompatibility warning)
        plus template-driven HTML report rendering.
        """
        # 1. Verify catalog geometry for all 5 Medtronic Percept lead families
        self.assertEqual(
            set(MEDTRONIC_LEAD_SPECS.keys()),
            {"B33005", "B33015", "3389", "3387", "3391"},
        )
        for raw_token in (
            "LeadModelDef.LEAD_3391",
            "3391",
            "3391-28",
            "3391-33",
        ):
            spec_3391 = resolve_lead_spec(raw_token)
            self.assertIsNotNone(spec_3391)
            assert spec_3391 is not None
            self.assertEqual(spec_3391.code, "3391")
            self.assertEqual(spec_3391.display_name, "Lead 3391")
            self.assertAlmostEqual(spec_3391.contact_length_mm, 3.0)
            self.assertAlmostEqual(spec_3391.edge_spacing_mm, 4.0)
            self.assertAlmostEqual(spec_3391.center_pitch_mm, 7.0)
            self.assertAlmostEqual(spec_3391.active_span_mm, 24.0)
            self.assertAlmostEqual(spec_3391.diameter_mm, 1.27)
            self.assertFalse(spec_3391.is_directional)
            self.assertFalse(spec_3391.percept_rc_compatible)

        spec_b33005 = resolve_lead_spec("LeadModelDef.SEN_SIGHT_B33005")
        self.assertIsNotNone(spec_b33005)
        assert spec_b33005 is not None
        self.assertTrue(spec_b33005.is_directional)
        self.assertAlmostEqual(spec_b33005.center_pitch_mm, 2.0)
        self.assertEqual(format_dbs_target("LeadLocationDef.AIC"), "ALIC (AIC)")

        # 2. Verify DataModel sidebar summary + Percept RC (B35300)
        # incompatibility alert for Model 3391
        synthetic_3391_rc = {
            "SessionDate": "2026-04-12T09:30:00Z",
            "PatientInformation": {
                "Final": {
                    "PatientFirstName": "C.",
                    "PatientLastName": "R.",
                    "Diagnosis": "DiagnosisDef.ObsessiveCompulsiveDisorder",
                }
            },
            "DeviceInformation": {
                "Final": {
                    "Neurostimulator": "Percept RC",
                    "NeurostimulatorModel": "NeurostimulatorModelDef.B35300",
                    "DeviceLocation": "ChestRight",
                }
            },
            "BatteryInformation": {"BatteryPercentage": 92},
            "LeadConfiguration": {
                "Final": [
                    {
                        "Hemisphere": "HemisphereLocationDef.Left",
                        "Model": "LeadModelDef.LEAD_3391",
                        "LeadLocation": "LeadLocationDef.AIC",
                    },
                    {
                        "Hemisphere": "HemisphereLocationDef.Right",
                        "Model": "LeadModelDef.LEAD_3391",
                        "LeadLocation": "LeadLocationDef.AIC",
                    },
                ]
            },
        }
        model = DataModel()
        model.load_and_process_data(
            json.dumps(synthetic_3391_rc).encode("utf-8"),
            file_name="synthetic_3391_rc.json",
        )
        summary = model.get_clinical_sidebar_summary()
        self.assertEqual(summary["patient"]["lead_model_badge"], "Lead 3391")
        self.assertEqual(
            summary["patient"]["target_badge"], "Bilateral ALIC (AIC)"
        )
        self.assertEqual(
            summary["hardware"]["leads"]["Left hemisphere"]["spacing"],
            "4.0 mm (3.0 mm ring, 24.0 mm span)",
        )
        self.assertAlmostEqual(
            summary["hardware"]["leads"]["Left hemisphere"]["center_pitch_mm"],
            7.0,
        )
        self.assertAlmostEqual(
            summary["hardware"]["leads"]["Left hemisphere"]["active_span_mm"],
            24.0,
        )
        self.assertFalse(
            summary["hardware"]["leads"]["Left hemisphere"][
                "percept_rc_compatible"
            ]
        )

        triage = model.get_clinical_triage_alerts()
        compat_alerts = [
            a
            for a in triage["alerts"]
            if a["category"] == "lead_ipg_compatibility"
        ]
        self.assertEqual(len(compat_alerts), 1)
        self.assertEqual(compat_alerts[0]["severity"], "warning")
        self.assertIn("3391", compat_alerts[0]["title"])
        self.assertIn("Percept™ PC (B35200)", compat_alerts[0]["detail"])

        # 3. Verify MCR spatial ranking scales axial pitch d_mm=7.0 mm (21.0 mm
        # C0-C3 center span, 24.0 mm outer span)
        fs = 250.0
        t = np.arange(int(fs * 12.0)) / fs
        rng = np.random.default_rng(42)
        td_3391 = [
            {
                "key": "Survey_3391",
                "0-1-Left": {
                    "TimeDomainData": (
                        0.8 * np.sin(2 * np.pi * 20.0 * t)
                        + rng.normal(0.0, 0.3, t.size)
                    ).tolist(),
                    "SampleRateInHz": fs,
                },
                "1-2-Left": {
                    "TimeDomainData": (
                        4.5 * np.sin(2 * np.pi * 20.0 * t)
                        + rng.normal(0.0, 0.3, t.size)
                    ).tolist(),
                    "SampleRateInHz": fs,
                },
                "2-3-Left": {
                    "TimeDomainData": (
                        2.2 * np.sin(2 * np.pi * 20.0 * t)
                        + rng.normal(0.0, 0.3, t.size)
                    ).tolist(),
                    "SampleRateInHz": fs,
                },
                "0-2-Left": {
                    "TimeDomainData": (
                        3.1 * np.sin(2 * np.pi * 20.0 * t)
                        + rng.normal(0.0, 0.3, t.size)
                    ).tolist(),
                    "SampleRateInHz": fs,
                },
                "1-3-Left": {
                    "TimeDomainData": (
                        3.8 * np.sin(2 * np.pi * 20.0 * t)
                        + rng.normal(0.0, 0.3, t.size)
                    ).tolist(),
                    "SampleRateInHz": fs,
                },
                "0-3-Left": {
                    "TimeDomainData": (
                        1.5 * np.sin(2 * np.pi * 20.0 * t)
                        + rng.normal(0.0, 0.3, t.size)
                    ).tolist(),
                    "SampleRateInHz": fs,
                },
            }
        ]
        mcr_res = DataProcessor.prepare_monopolar_review_ranking(
            td_3391, raw_json=synthetic_3391_rc
        )
        self.assertIn("Left", mcr_res["hemispheres"])
        left_mcr = mcr_res["hemispheres"]["Left"]
        self.assertAlmostEqual(left_mcr["d_mm"], 7.0)
        self.assertAlmostEqual(left_mcr["contact_length_mm"], 3.0)
        self.assertAlmostEqual(left_mcr["edge_spacing_mm"], 4.0)
        self.assertAlmostEqual(left_mcr["active_span_mm"], 24.0)
        self.assertFalse(left_mcr["has_segments"])
        self.assertEqual(
            left_mcr["lead_model"],
            "Lead 3391 (4-Ring, 3.0mm contacts, 4.0mm spacing, 24.0mm span)",
        )
        self.assertEqual(left_mcr["target_nucleus"], "ALIC (AIC)")
        self.assertGreater(left_mcr["z_cog_mm"], 0.0)
        self.assertLessEqual(left_mcr["z_cog_mm"], 21.0)

        # 4. Verify template-driven HTML report renders cleanly with HTML
        # escaping & EMR card
        html_bytes = ClinicalReportExporter.generate_readonly_html_report(
            model=model,
            export_context={
                "selected_data": ["Impedance"],
                "source_files": ["session_3391.json"],
            },
            clinician_notes=(
                "ALIC programming note <script>alert(1)</script> verified."
            ),
        )
        html_str = html_bytes.decode("utf-8")
        self.assertIn("<!DOCTYPE html>", html_str)
        self.assertIn("LEAD_3391", html_str)
        self.assertIn("Lead Location: AIC", html_str)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", html_str)
        self.assertNotIn("<script>alert(1)</script>", html_str)
        self.assertIn(
            "Structured Hospital EMR / Clinical Progress Note", html_str
        )

    def test_circadian_daily_profile_medication_overlay_and_pixi_version_bounds(
        self,
    ) -> None:
        """Regression test for:
        1. 24-Hour Daily LFP & Stimulation Profile (`fig_diurnal`) with Daily
          Medication Schedule
        Overlay (`Rx HH:MM`) on categorical string x-axes — must not trigger
          Plotly's
        `shapeannotation._mean([str, str])` `TypeError: unsupported operand
          type(s) for +: 'int' and 'str'`.
        2. Reproducibility guard ensuring `pixi.toml` manifests never use
          wildcard `"*"` version pins.
        """
        from unittest.mock import patch

        from view import DataView

        # 1. Verify zero "*" wildcard version constraints in pixi.toml
        pixi_path = os.path.join(_ROOT_DIR, "pixi.toml")
        self.assertTrue(os.path.isfile(pixi_path))
        with open(pixi_path, "r", encoding="utf-8") as fh:
            pixi_txt = fh.read()
        self.assertNotIn(
            '= "*"',
            pixi_txt,
            f"{pixi_path} must specify explicit version bounds instead of '*'",
        )

        # 2. Render 2D Circadian Heatmap + 24-Hour Daily Profile + Medication
        # Schedule Overlay
        dts = pd.date_range(
            "2026-03-01 00:00:00", periods=288, freq="10min", tz="UTC"
        ).tolist()
        plotting_data = [
            {
                "Hemisphere": "Left",
                "DateTime": dts,
                "LFP": (
                    25.0 + 8.0 * np.sin(np.linspace(0.0, 4.0 * np.pi, len(dts)))
                ).tolist(),
                "Amplitude": [2.2] * len(dts),
            },
            {
                "Hemisphere": "Right",
                "DateTime": dts,
                "LFP": (
                    20.0 + 6.0 * np.cos(np.linspace(0.0, 4.0 * np.pi, len(dts)))
                ).tolist(),
                "Amplitude": [1.8] * len(dts),
            },
        ]
        captured_figs = []
        view = DataView()

        def _fake_checkbox(label, value=False, **kwargs):
            if "24-Hour Daily LFP & Stimulation Profile" in str(label):
                return True
            return value

        def _fake_text_input(label, value="", **kwargs):
            if "Medication Schedule" in str(label):
                return "07:00, 11:30, 15:00, 19:30"
            return value

        with (
            patch(
                "views.timeline_view.st.checkbox", side_effect=_fake_checkbox
            ),
            patch(
                "views.timeline_view.st.text_input",
                side_effect=_fake_text_input,
            ),
            patch.object(
                view,
                "_render_and_capture_plotly",
                side_effect=lambda fig, *a, **kw: captured_figs.append(fig),
            ),
        ):
            view.display_circadian_actigraphy_heatmap(
                plotting_data, key="test_circ"
            )

        self.assertEqual(
            len(captured_figs),
            3,
            (
                "Expected 2D Circadian Heatmap, 24-Hour Daily Profile, "
                "and Distribution Shifts figures"
            ),
        )
        fig_diurnal = captured_figs[1]
        self.assertEqual(
            len(fig_diurnal.layout.shapes),
            8,
            (
                "Expected 4 medication times × 2 subplots = 8 "
                "dashed vertical lines"
            ),
        )
        ann_texts = [str(a.text) for a in fig_diurnal.layout.annotations]
        for rx_lbl in ("Rx 07:00", "Rx 11:30", "Rx 15:00", "Rx 19:30"):
            self.assertIn(rx_lbl, ann_texts)
        self.assertTrue(any("24h Median LFP Trend" in t for t in ann_texts))


if __name__ == "__main__":
    unittest.main()
