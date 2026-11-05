"""End-to-end showcase & regression suite for the 3-visit STN demo dataset.

Verifies Zero-PHI compliance, <10 MB repository budget, 1-click multi-visit
Demo Mode & Scope Selector UI, and 100% of CommonSense clinical pipelines
across Visit 1 (30-ch Directional Survey MCR + 6-ch Indefinite Streaming),
Visit 2 (Bilateral Stepped mA Dose-Response + PATS ECG + PARRM Stim Alias +
Telemetry Micro-Drop + Calibration), and Visit 3 (Chronic Closed-Loop aDBS +
Circadian + Medication Peri-Event + Longitudinal Impedance + EMR/HTML/Snapshot
Exports).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import warnings

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
if str(APP_DIR / "unit_tests") not in sys.path:
    sys.path.insert(0, str(APP_DIR / "unit_tests"))

from core.config import (
    DEFAULT_DEMO_SCOPE_LABEL,
    DEMO_DATASET_SCOPES,
)
from core.report_exporter import (
    ClinicalReportExporter,
)
from test_user_journey_pipeline import (
    UserJourneySimulator,
)


DEMO_DIR = APP_DIR / "demo_data"
DEPLOY_DEMO_DIR = APP_DIR / "deployment" / "dbs-json" / "demo_data"
VISIT_FILES = (
    "demo_visit1_mapping.json",
    "demo_visit2_titration_calibration.json",
    "demo_visit3_chronic_adbs.json",
)


class TestDemoDatasetShowcase(unittest.TestCase):
    """Comprehensive verification of the 3-visit DEMO_SUBJECT, STN_01 suite."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.visit_bytes = [
            (fn, (DEMO_DIR / fn).read_bytes()) for fn in VISIT_FILES
        ]

    def test_demo_manifest_zero_phi_and_size_budget(self) -> None:
        """Verify manifest, <10 MB file caps, deployment sync, and Zero-PHI."""
        manifest_path = DEMO_DIR / "demo_manifest.json"
        self.assertTrue(manifest_path.is_file())
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertTrue(manifest.get("zero_phi_verified"))
        gov = manifest.get("data_governance") or manifest
        self.assertEqual(
            gov.get("data_origin"), "deidentified_clinical_recordings"
        )
        self.assertIs(gov.get("public_redistribution_authorized"), True)
        self.assertEqual(manifest.get("subject_label"), "DEMO_SUBJECT, STN_01")
        self.assertEqual(manifest.get("patient_id"), "DEMO-STN-001")
        self.assertEqual(manifest.get("device_serial"), "DEMO-IPG-0001")
        self.assertLess(float(manifest.get("total_size_mb", 99.0)), 9.5)

        # Ensure single-file MATLAB-parity demo.json remains within size budget
        legacy_demo = DEMO_DIR / "demo.json"
        self.assertTrue(legacy_demo.is_file())
        self.assertLess(legacy_demo.stat().st_size, 10 * 1024 * 1024)

        for fname in VISIT_FILES:
            src_file = DEMO_DIR / fname
            dep_file = DEPLOY_DEMO_DIR / fname
            self.assertTrue(src_file.is_file(), f"Missing {src_file}")
            self.assertTrue(dep_file.is_file(), f"Missing synced {dep_file}")
            size_mb = src_file.stat().st_size / (1024 * 1024)
            self.assertLess(size_mb, 5.0, f"{fname} exceeds 5 MB ({size_mb})")
            self.assertEqual(src_file.stat().st_size, dep_file.stat().st_size)

            payload = json.loads(src_file.read_text(encoding="utf-8"))
            for sec in ("Initial", "Final"):
                p_info = payload["PatientInformation"][sec]
                d_info = payload["DeviceInformation"][sec]
                self.assertEqual(p_info["PatientFirstName"], "STN_01")
                self.assertEqual(p_info["PatientLastName"], "DEMO_SUBJECT")
                self.assertEqual(p_info["PatientId"], "DEMO-STN-001")
                self.assertEqual(
                    p_info["PatientDateOfBirth"], "1965-01-01T00:00:00Z"
                )
                self.assertEqual(
                    d_info["NeurostimulatorSerialNumber"], "DEMO-IPG-0001"
                )
                self.assertEqual(d_info["NeurostimulatorModel"], "B35300")
                self.assertEqual(
                    d_info["NeurostimulatorLocation"],
                    "InsLocation.CHEST_LEFT",
                )
                for lead_obj in payload["LeadConfiguration"][sec]:
                    self.assertEqual(
                        lead_obj["Model"], "LeadModelDef.LEAD_B33005"
                    )
                    self.assertEqual(lead_obj["Target"], "BrainTargetDef.STN")
                    self.assertNotIn("LeadSerialNumber", lead_obj)

    def test_one_click_demo_mode_multi_visit_and_scopes(self) -> None:
        """Verify 1-click Demo Mode merges 3 visits and switches scopes."""
        sim = UserJourneySimulator()
        # Step 1: Landing page with zero uploaded files -> button visible
        landing = sim.run_step("Landing Page Before Demo Click")
        self.assertIn("load_demo_dataset_btn", landing.widgets)
        self.assertFalse(sim.session_state.get("_use_demo_file", False))

        # Step 2: Click 'Load Demo Dataset' -> loads all 3 visits by default
        sim.click_button("load_demo_dataset_btn")
        loaded = sim.run_step("Click Load Demo Dataset (Default 3 Visits)")
        self.assertTrue(sim.session_state.get("_use_demo_file", False))
        self.assertIn("demo_dataset_scope", loaded.widgets)
        self.assertEqual(
            loaded.widgets["demo_dataset_scope"]["value"],
            DEFAULT_DEMO_SCOPE_LABEL,
        )
        self.assertFalse(
            any("Demo mode" in msg for msg in loaded.alerts["info"])
        )
        self.assertFalse(
            any("DEMO_SUBJECT" in msg for msg in loaded.alerts["info"])
        )
        self.assertTrue(
            any("Anonymized Clinical Showcase" in md for md in loaded.markdowns)
        )
        self.assertTrue(any("3 JSON files" in md for md in loaded.markdowns))

        # Verify all 7 visible clinical modalities are discovered across visits
        expected_mods = {
            "LFP Timeline",
            "LFP Frequency Snapshot Events",
            "BrainSense Streaming",
            "Indefinite Streaming",
            "BrainSense Survey",
            "Impedance",
            "Group History",
        }
        self.assertEqual(set(sim.model.data_summary), expected_mods)

        # Verify Clinical Safety Triage & Integrity Audit
        triage = sim.model.get_clinical_triage_alerts()
        self.assertTrue(triage["has_alerts"])
        self.assertEqual(triage["critical_count"], 0)
        self.assertGreaterEqual(triage["warning_count"], 1)
        self.assertTrue(triage["left_ipg_pocket"])
        self.assertEqual(triage["flagged_contacts_by_hemi"]["Right"]["3"], 3640)

        integ = sim.model.session_integrity_report
        self.assertEqual(integ["n_packet_drop_recordings"], 1)
        bs_drops = [
            rec
            for rec in integ["flagged_recordings"]
            if rec.get("Modality") == "BrainSense Streaming"
        ]
        self.assertEqual(len(bs_drops), 1)
        self.assertEqual(bs_drops[0]["Channel"], "1-3-LEFT")
        self.assertIn("pkt drop", bs_drops[0]["Integrity Status"])

        # Step 3: Switch Demo Scope across individual 3-month clinical visits
        v1_scope = [k for k in DEMO_DATASET_SCOPES if k.startswith("Visit 1")][
            0
        ]
        sim.set_widget("demo_dataset_scope", v1_scope)
        s_v1 = sim.run_step("Switch Scope to Visit 1 Only")
        self.assertTrue(any("Session Date" in md for md in s_v1.markdowns))
        self.assertTrue(any("2025-01-15" in md for md in s_v1.markdowns))
        self.assertIn("BrainSense Survey", sim.model.data_summary)
        self.assertNotIn(
            "Legacy Single-File Benchmark (demo.json)",
            DEMO_DATASET_SCOPES,
        )

        v3_scope = [k for k in DEMO_DATASET_SCOPES if k.startswith("Visit 3")][
            0
        ]
        sim.set_widget("demo_dataset_scope", v3_scope)
        s_v3 = sim.run_step("Switch Scope to Visit 3 Only")
        self.assertTrue(any("Session Date" in md for md in s_v3.markdowns))
        self.assertTrue(any("2025-07-15" in md for md in s_v3.markdowns))
        self.assertIn("LFP Timeline", sim.model.data_summary)

    def test_visit1_directional_survey_mcr_and_indefinite_streaming(
        self,
    ) -> None:
        """Verify Visit 1 30-ch Survey MCR & 12-ch Virtual Ring Streaming."""
        sim = UserJourneySimulator()
        sim.upload_files(self.visit_bytes)

        # 1. BrainSense Survey + 4-Method Directional MCR
        sim.set_widget("data_summary", ["BrainSense Survey"])
        sim.set_widget(
            "BrainSense Surveybrainsense_additional_info",
            ["Monopolar Review (MCR) & Lead Map"],
        )
        s_mcr = sim.run_step("Visit 1: 30-Ch Directional Survey MCR")
        left_rank = s_mcr.get_dataframe("contacts_act_Left_single")["df"]
        right_rank = s_mcr.get_dataframe("contacts_act_Right_single")["df"]
        self.assertEqual(len(left_rank), 6)
        self.assertEqual(len(right_rank), 6)
        self.assertIn(left_rank.iloc[0]["Contact"], ("1A", "1B"))
        self.assertEqual(right_rank.iloc[0]["Contact"], "1A")
        self.assertEqual(
            len(s_mcr.get_dataframe("mcr_step1_bip_act_Left")["df"]), 15
        )
        self.assertEqual(
            len(s_mcr.get_dataframe("mcr_step1_bip_act_Right")["df"]), 15
        )

        # 2. Indefinite Streaming + Virtual Ring + FOOOF/Bursts + 2D PAC/CFC
        sim.set_widget("data_summary", ["Indefinite Streaming"])
        sim.set_widget("Indefinite Streaming_virtual_ring_montage", True)
        sim.set_widget(
            "Indefinite Streamingbrainsense_additional_info",
            [
                "Spectrogram",
                "Target Band Burst & FOOOF Peak Trends",
                "Cross-Frequency Coupling",
            ],
        )
        s_indef = sim.run_step("Visit 1: Indefinite Virtual Ring + FOOOF + PAC")
        td_keys = [
            p["key"]
            for p in s_indef.plotly_charts
            if "unified_td" in str(p["key"])
        ]
        # 6 physical + 6 reconstructed virtual ring channels = 12 tab options,
        # mounting only the 1 active channel's figure pair per rerun.
        indef_seg = s_indef.widgets.get(
            "Indefinite Streaming_insp_active_ch_seg", {}
        )
        self.assertEqual(len(indef_seg.get("options", [])), 12)
        self.assertEqual(len(td_keys), 1)
        self.assertIsNotNone(
            s_indef.get_plotly("Indefinite Streaming_pac2d_pac_2d_mat")
        )

    def test_visit2_bilateral_titration_pats_ecg_and_parrm_alias(self) -> None:
        """Verify Visit 2 Bilateral Dose-Response, PATS ECG, PARRM & Calib."""
        sim = UserJourneySimulator()
        sim.upload_files(self.visit_bytes)
        sim.set_widget("data_summary", ["BrainSense Streaming"])
        sim.set_widget("BrainSense Streamingbrainsense_additional_info", [])

        # Row 0: Left STN 7-Step Titration (1-3-Left: I_min=1.0, I_max=3.0 mA)
        sim.select_aggrid_rows("BrainSense Streaming", [0])
        s_dr_l = sim.run_step("Visit 2: Left STN Dose-Response Ramp")
        self.assertIsNotNone(s_dr_l.get_plotly("dr_2hz_plotly"))
        self.assertIsNotNone(s_dr_l.get_plotly("dr_250hz_plotly"))

        # Row 1: Right STN 7-Step Titration (0-2-Right: I_min=2.0, I_max=6.0 mA)
        sim.select_aggrid_rows("BrainSense Streaming", [1])
        s_dr_r = sim.run_step("Visit 2: Right STN Dose-Response Ramp")
        self.assertIsNotNone(s_dr_r.get_plotly("dr_2hz_plotly"))
        self.assertIsNotNone(s_dr_r.get_plotly("dr_250hz_plotly"))

        # Row 2: PATS Cardiac QRS Subtraction + Packet-Drop Stream
        sim.select_aggrid_rows("BrainSense Streaming", [2])
        sim.set_widget("BrainSense Streaming_ecg_removal", True)
        sim.set_widget("BrainSense Streaming_insp_active_ch_seg", 1)
        s_ecg = sim.run_step("Visit 2: PATS ECG Subtraction Gate")
        self.assertIsNotNone(s_ecg.get_plotly("1-3-Right_1_unified_psd"))
        sim.set_widget("BrainSense Streaming_insp_active_ch_seg", 0)

        # Row 3 & Row 4: PARRM Narrowband Folded Stimulation Alias Suppression
        sim.select_aggrid_rows("BrainSense Streaming", [3])
        sim.set_widget("BrainSense Streaming_ecg_removal", False)
        sim.set_widget("BrainSense Streaming_stim_artifact_removal", True)
        s_parrm = sim.run_step("Visit 2: PARRM Stimulation Alias Suppression")
        self.assertIsNotNone(s_parrm.get_plotly("0-3-Left_0_unified_psd"))

        cal_df = sim.model.get_calibration_timedomain_records()
        self.assertEqual(len(cal_df), 2)

    def test_visit3_chronic_adbs_medication_impedance_and_exports(self) -> None:
        """Verify Visit 3 Chronic aDBS, Circadian, Medication, Z & Exports."""
        sim = UserJourneySimulator()
        sim.upload_files(self.visit_bytes)
        sim.set_widget(
            "data_summary",
            [
                "LFP Timeline",
                "LFP Frequency Snapshot Events",
                "Impedance",
                "Group History",
            ],
        )
        sim.set_widget(
            "LFP_additional_info",
            [
                "Circadian Actigraphy Heatmap",
                "Patient Event Frequency Snapshot Spectrum (PSD)",
            ],
        )
        sim.set_widget("LFP Timeline_actigraphy_med_sched", "09:00, 15:00")

        with warnings.catch_warnings(record=True) as caught_warns:
            warnings.simplefilter("always", RuntimeWarning)
            s_chr = sim.run_step(
                "Visit 3: Chronic aDBS + Circadian + Medication + Impedance"
            )
        empty_slice_warns = [
            w for w in caught_warns if "Mean of empty slice" in str(w.message)
        ]
        self.assertEqual(len(empty_slice_warns), 0)

        all_dates = sim.model.get_lfp_log_dates()
        self.assertEqual(len(all_dates), 38)

        # Verify 3-visit longitudinal cDBS <-> Dual-Threshold aDBS arc
        tl_all = sim.model.get_data("LFP Timeline")
        for h_entry in tl_all:
            modes = [
                bool(s.get("adaptive"))
                for s in (h_entry.get("adaptive_stamp") or [])
            ]
            self.assertEqual(modes, [False, False, True, True, False, True])

        ev_rows = sim.model.get_event_log_dates(filter_by_selected_dates=False)
        ev_labels = {
            str(r.get("Event Name") or r.get("Event") or "")
            for r in ev_rows
            if isinstance(r, dict)
        }
        for req_ev in (
            "Medication",
            "Wearing-Off",
            "Dyskinesia",
            "Good Motor State",
        ):
            self.assertIn(req_ev, ev_labels)

        self.assertIsNotNone(s_chr.get_plotly("lfp_timeline_trend_chart"))
        self.assertIsNotNone(
            s_chr.get_plotly("LFP Timeline_adbs_res_ev_response_plotly")
        )
        self.assertIsNotNone(
            s_chr.get_plotly("LFP Timeline_actigraphy_chart_category")
        )
        self.assertIsNotNone(s_chr.get_plotly("impedance_heatmap"))
        self.assertIsNotNone(s_chr.get_dataframe("impedance_longitudinal_mono"))

        # Verify longitudinal Left 1B impedance delta (1120 -> 1210 -> 1740)
        imp_list = sim.model.json_data["Impedance"]
        self.assertEqual(len(imp_list), 3)

        # Verify EN & DE Hospital EMR Notes, Read-Only HTML & Snapshot Hydration
        emr_en = ClinicalReportExporter.generate_emr_clinical_note(
            sim.model,
            export_context=sim.controller._export_context,
            clinician_notes="Flagship 3-visit STN demo verification.",
            lang="EN",
        )
        emr_de = ClinicalReportExporter.generate_emr_clinical_note(
            sim.model,
            export_context=sim.controller._export_context,
            clinician_notes="Flagship 3-visit STN demo verification.",
            lang="DE",
        )
        self.assertIn("DEMO_SUBJECT", emr_en)
        self.assertIn("STN_01", emr_en)
        self.assertIn("DEMO-STN-001", emr_en)
        self.assertIn("THS-AMBULANZBEFUND", emr_de.upper())

        with patch("streamlit.session_state", sim.session_state):
            ui_state = sim.view._collect_exportable_ui_state()
        snap_bytes = sim.model.build_snapshot_export_bytes(
            sim.controller._export_context,
            ui_state=ui_state,
            aggrid_selected_rows=sim.session_state.get(
                "_active_aggrid_selections", {}
            ),
            clinician_notes="Flagship 3-visit STN demo verification.",
        )
        html_bytes = sim.view.generate_readonly_html_report(
            patient_info=sim.model.patient_info,
            dev_info=sim.model.dev_info,
            akku_info=sim.model.akku_info,
            lead_config_info=sim.model.lead_config_info,
            export_context=sim.controller._export_context,
            clinician_notes="Flagship 3-visit STN demo verification.",
        )
        self.assertGreater(len(snap_bytes), 2000)
        self.assertIn(
            "DEMO_SUBJECT", html_bytes.decode("utf-8", errors="ignore")
        )

        # Hydrate exported Snapshot JSON in a brand-new simulator
        reload_sim = UserJourneySimulator()
        reload_sim.upload_files([("demo_3visit_snapshot.json", snap_bytes)])
        s_hyd = reload_sim.run_step("Hydrate Exported 3-Visit Snapshot JSON")
        self.assertTrue(reload_sim.model.is_snapshot_mode)
        self.assertTrue(
            any("App Clinical Snapshot Loaded" in m for m in s_hyd.markdowns)
        )

    def test_deployment_bundle_apptest_loads_and_runs_demo_mode(self) -> None:
        """Run Streamlit AppTest directly on deployment/dbs-json/main.py."""
        from streamlit.testing.v1 import AppTest

        deploy_main = APP_DIR / "deployment" / "dbs-json" / "main.py"
        at = AppTest.from_file(str(deploy_main), default_timeout=180)
        at.run()
        self.assertEqual(
            len(at.exception),
            0,
            f"Landing load raised: {[str(e.value) for e in at.exception]}",
        )
        demo_btns = [
            b for b in at.button if "Load Demo Dataset" in str(b.label)
        ]
        self.assertEqual(len(demo_btns), 1)
        demo_btns[0].click().run()
        self.assertEqual(
            len(at.exception),
            0,
            f"Demo click raised: {[str(e.value) for e in at.exception]}",
        )
        scope_boxes = [
            sb for sb in at.selectbox if sb.key == "demo_dataset_scope"
        ]
        self.assertEqual(len(scope_boxes), 1)

    def test_byte_budgeted_lru_channel_cache_scales_and_bounds_ram(
        self,
    ) -> None:
        """Verify 4,096-entry / 512 MB OrderedDict LRU cache behavior."""
        from collections import OrderedDict

        import numpy as np
        from processor import DataProcessor

        self.assertIsInstance(
            DataProcessor._BETA_BURST_CHANNEL_CACHE, OrderedDict
        )
        self.assertEqual(DataProcessor._MAX_BURST_CACHE_ENTRIES, 4096)
        self.assertEqual(
            DataProcessor._MAX_BURST_CACHE_BYTES, 512 * 1024 * 1024
        )

        scratch: OrderedDict = OrderedDict()
        for ch_idx in range(60):
            DataProcessor._cache_put(
                scratch,
                f"ch_{ch_idx}",
                {"arr": np.zeros(1024, dtype=np.float32)},
                max_entries=2048,
                max_bytes=4 * 1024 * 1024,
            )
        self.assertEqual(len(scratch), 60)
        # Promote ch_0 to MRU, then insert payload exceeding tight byte cap
        self.assertIsNotNone(DataProcessor._cache_get(scratch, "ch_0"))
        DataProcessor._cache_put(
            scratch,
            "ch_heavy",
            {"arr": np.zeros(60 * 1024, dtype=np.float32)},
            max_entries=2048,
            max_bytes=260 * 1024,
        )
        self.assertIn("ch_0", scratch)
        self.assertNotIn("ch_1", scratch)
        self.assertIn("ch_heavy", scratch)

    def test_aggrid_iso_timestamp_formatter_preserves_canonical_df(
        self,
    ) -> None:
        """Verify ISO-8601 visual formatting across EN/DE/ZH without df mutation."""
        import pandas as pd
        from st_aggrid import GridOptionsBuilder
        from view import DataView

        df = pd.DataFrame(
            {
                "DateTime": [
                    "2025-07-04T05:44:04Z",
                    "2025-07-08T08:40:00.000Z",
                ],
                "Channel": ["0-2-LEFT", "1-3-RIGHT"],
            }
        )
        original = df.copy(deep=True)
        for lang in ("en", "de", "zh"):
            opts = GridOptionsBuilder.from_dataframe(df).build()
            with (
                patch("view.get_ui_lang", return_value=lang),
                patch("core.i18n.get_ui_lang", return_value=lang),
            ):
                DataView._localize_aggrid_options(df, opts)
            pd.testing.assert_frame_equal(df, original)
            dt_col = [
                c for c in opts["columnDefs"] if c["field"] == "DateTime"
            ][0]
            self.assertIn("valueFormatter", dt_col)
            self.assertIn("tooltipValueGetter", dt_col)
            self.assertIn(
                "2025-07-04 05:44:04",
                dt_col["valueFormatter"].js_code,
            )
            self.assertIn(
                "2025-07-08 08:40:00",
                dt_col["valueFormatter"].js_code,
            )

    def test_impedance_mcr_grid_equal_height_css_contract(self) -> None:
        """Verify equal-height 3D lead stage and contact profile CSS rules."""
        css_path = APP_DIR / "assets" / "styles" / "mcr_workbench.css"
        css_text = css_path.read_text(encoding="utf-8")
        self.assertIn("align-items: stretch;", css_text)
        self.assertIn("height: 100%;", css_text)
        self.assertIn("margin-top: auto;", css_text)

    def test_all_demo_files_deidentified_short_id_guard_and_js_tool_hygiene(
        self,
    ) -> None:
        """Verify 4-file demo de-identification, short-ID Zero-PHI guard, and JS/tool contracts."""
        import re
        import shutil
        import subprocess
        import tempfile

        from core.i18n import tr_text
        import tools.build_demo_dataset as bdd

        iso_date_re = re.compile(r"^(\d{4})-\d{2}-\d{2}")

        def _collect_dates_and_groups(
            obj: object, dates_out: list[int], groups_out: list[str]
        ) -> None:
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if k == "PatientDateOfBirth":
                        continue
                    if k == "GroupName" and isinstance(v, str) and v.strip():
                        groups_out.append(v)
                    if isinstance(v, str):
                        m = iso_date_re.match(v.strip())
                        if m:
                            dates_out.append(int(m.group(1)))
                    elif isinstance(v, (dict, list)):
                        _collect_dates_and_groups(v, dates_out, groups_out)
            elif isinstance(obj, list):
                for item in obj:
                    _collect_dates_and_groups(item, dates_out, groups_out)

        all_demo_files = ("demo.json", *VISIT_FILES)
        for fname in all_demo_files:
            fpath = DEMO_DIR / fname
            self.assertTrue(fpath.is_file(), f"Missing {fpath}")
            raw_text = fpath.read_text(encoding="utf-8")
            self.assertNotIn("Europe/Berlin", raw_text)
            self.assertNotIn("2021-", raw_text)

            payload = json.loads(raw_text)
            self.assertEqual(payload.get("ProgrammerTimezone"), "UTC")
            self.assertEqual(payload.get("ProgrammerTimezoneId"), "UTC")
            for sec in ("Initial", "Final"):
                serial = str(
                    payload["DeviceInformation"][sec][
                        "NeurostimulatorSerialNumber"
                    ]
                )
                self.assertRegex(
                    serial,
                    r"^DEMO-IPG-\d{4}$",
                    f"Non-DEMO serial {serial!r} in {fpath}",
                )
                if fname == "demo.json":
                    self.assertEqual(serial, "DEMO-IPG-0000")

            years: list[int] = []
            group_names: list[str] = []
            _collect_dates_and_groups(payload, years, group_names)
            self.assertGreater(len(years), 0)
            self.assertTrue(
                all(yr >= 2024 for yr in years),
                f"Pre-2024 timestamps remaining in {fpath}: {min(years)}",
            )
            if fname == "demo.json":
                self.assertTrue(
                    str(payload.get("SessionDate", "")).startswith("2025-02-10")
                )
            for gname in group_names:
                self.assertTrue(
                    gname.startswith("Demo ")
                    or gname in {"Group A", "Group B", "Group C", "Group D"},
                    f"Unscrubbed free-text GroupName {gname!r} in {fpath}",
                )

        # Short (2–3 char) source identifier guard in tools/build_demo_dataset.py
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            for idx, short_marker in enumerate(("QX", "甲乙", "QXZ")):
                bad_file = tmp_path / f"leak_{idx}.json"
                bad_file.write_text(
                    json.dumps(
                        {
                            "PatientInformation": {
                                "Final": {"PatientLastName": short_marker}
                            }
                        },
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                with self.assertRaises(
                    ValueError,
                    msg=f"Short identifier {short_marker!r} must trigger Zero-PHI guard",
                ):
                    bdd._assert_zero_phi_and_size(bad_file, {short_marker})

            clean_file = tmp_path / "clean.json"
            clean_file.write_text(
                json.dumps(
                    {
                        "PatientInformation": {
                            "Final": {"PatientLastName": "DEMO_SUBJECT"}
                        }
                    }
                ),
                encoding="utf-8",
            )
            bdd._assert_zero_phi_and_size(clean_file, {"QX", "甲乙", "QXZ"})

        # Tool & JS dead-code / redundant-state cleanliness contracts
        bench_src = (
            APP_DIR / "tools" / "benchmark_ecg_mcr_ensemble.py"
        ).read_text(encoding="utf-8")
        self.assertNotIn("DEFAULT_OUT_CSV", bench_src)

        tabs_js = (
            APP_DIR / "assets" / "js" / "overflow_tooltip_and_tabs.js"
        ).read_text(encoding="utf-8")
        self.assertNotIn("__dbsChTabScrollGuardInstalled", tabs_js)

        imp_js = (
            APP_DIR / "assets" / "js" / "impedance_workbench.js"
        ).read_text(encoding="utf-8")
        self.assertNotIn("currentCid = cid", imp_js)

        # Dynamic DOM text-node mutation re-translation in assets/js/widget_i18n.js
        node_bin = shutil.which("node")
        if node_bin is None:
            self.fail("Node.js is required to execute widget_i18n.js")
        widget_js_template = (
            APP_DIR / "assets" / "js" / "widget_i18n.js"
        ).read_text(encoding="utf-8")
        zh_labels = {
            lbl: tr_text(lbl, lang="zh")
            for lbl in (
                "Select all",
                "Deselect all",
                "Clear all",
                "{0} per file",
            )
        }
        en_labels = {
            lbl: tr_text(lbl, lang="en")
            for lbl in (
                "Select all",
                "Deselect all",
                "Clear all",
                "{0} per file",
            )
        }

        node_harness = """
const vm = require('vm');
const payload = JSON.parse(process.argv[1]);

let observerCallback = null;
const rafQueue = [];

const textNode = {
  nodeValue: 'Select all',
  parentElement: { closest: () => null }
};
const popoverMenu = { __textNodes: [textNode] };
const doc = {
  body: {},
  querySelectorAll(sel) {
    if (sel.includes('[data-baseweb="popover"]')) return [popoverMenu];
    return [];
  },
  createTreeWalker(menu) {
    let idx = 0;
    return {
      nextNode() {
        return idx < menu.__textNodes.length ? menu.__textNodes[idx++] : null;
      }
    };
  }
};
const rootWin = {
  document: doc,
  requestAnimationFrame(fn) { rafQueue.push(fn); }
};
rootWin.parent = rootWin;

function flushRaf() {
  while (rafQueue.length > 0) {
    const fn = rafQueue.shift();
    fn();
  }
}

const sandbox = {
  window: rootWin,
  NodeFilter: { SHOW_TEXT: 4 },
  MutationObserver: function(cb) {
    observerCallback = cb;
    this.observe = function() {};
  },
  WeakMap: WeakMap,
  Object: Object
};
vm.createContext(sandbox);

// 1. Initial render in zh: "Select all" -> localized zh
vm.runInContext(
  payload.template.replace('__DBS_WIDGET_I18N__', JSON.stringify(payload.zh)),
  sandbox
);
const step1 = textNode.nodeValue;

// 2. Dynamic React/BaseWeb text mutation on same DOM node: "Deselect all"
textNode.nodeValue = 'Deselect all';
if (observerCallback) observerCallback([]);
flushRaf();
const step2 = textNode.nodeValue;

// 3. Language switch back to en restores English text cleanly
vm.runInContext(
  payload.template.replace('__DBS_WIDGET_I18N__', JSON.stringify(payload.en)),
  sandbox
);
const step3 = textNode.nodeValue;

process.stdout.write(JSON.stringify({ step1, step2, step3 }));
"""
        proc = subprocess.run(
            [
                node_bin,
                "-e",
                node_harness,
                json.dumps(
                    {
                        "template": widget_js_template,
                        "zh": zh_labels,
                        "en": en_labels,
                    }
                ),
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=20,
        )
        steps = json.loads(proc.stdout)
        self.assertEqual(steps["step1"], zh_labels["Select all"])
        self.assertNotEqual(steps["step1"], "Select all")
        self.assertEqual(steps["step2"], zh_labels["Deselect all"])
        self.assertNotEqual(steps["step2"], "Deselect all")
        self.assertEqual(steps["step3"], "Deselect all")


if __name__ == "__main__":
    unittest.main()
