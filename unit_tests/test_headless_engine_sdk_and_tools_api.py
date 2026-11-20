"""Headless Processing SDK (`commonsense_dbs`) & Function-Calling API Contracts.

Verifies:
  1. Pure Python processing facade (`PerceptSession`) across all 10 Medtronic
     Percept JSON modalities (single/multi-visit files, bytes, and dicts) with
     100% statement and 100% branch coverage.
  2. Strict JSON-Schema tool dispatch (`list_engine_tools`, `invoke_engine_tool`,
     `to_json_safe`) across all 22 tools with `json.dumps(..., allow_nan=False)`
     round-trip proof.
  3. Subprocess zero-UI isolation (`sys.modules['streamlit'] = None`,
     `sys.modules['plotly'] = None`, `sys.modules['st_aggrid'] = None`) proving
     researchers and agents can run every processing pipeline without UI
     packages installed.
"""

from datetime import date, datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np
import pandas as pd

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import commonsense_dbs  # noqa: E402
from commonsense_dbs import (  # noqa: E402
    ENGINE_TOOL_SCHEMAS,
    DataProcessor,
    PerceptSession,
    _ensure_package_parent_on_path,
    fooof_analyzer,
    invoke_engine_tool,
    list_engine_tools,
    pats,
    stim_artifact_remover,
    to_json_safe,
)
import model as model_mod  # noqa: E402

VISIT1_PATH = APP_DIR / "demo_data" / "demo_visit1_mapping.json"
VISIT2_PATH = APP_DIR / "demo_data" / "demo_visit2_titration_calibration.json"
VISIT3_PATH = APP_DIR / "demo_data" / "demo_visit3_chronic_adbs.json"


class _CustomOpaque:
    def __str__(self) -> str:
        return "opaque_token"


class TestHeadlessEngineSdkAndToolsApi(unittest.TestCase):
    """End-to-end tests for `commonsense_dbs` and headless `model.py` caches."""

    def test_package_parent_path_bootstrap_idempotent(self) -> None:
        sample_paths: list[str] = ["/tmp/other"]
        _ensure_package_parent_on_path(sample_paths)
        self.assertEqual(sample_paths[0], str(APP_DIR))
        _ensure_package_parent_on_path(sample_paths)
        self.assertEqual(sample_paths.count(str(APP_DIR)), 1)
        self.assertIs(commonsense_dbs.DataProcessor, DataProcessor)
        self.assertTrue(hasattr(fooof_analyzer, "fit_fooof"))
        self.assertTrue(hasattr(pats, "run_pats"))
        self.assertTrue(hasattr(stim_artifact_remover, "run_parrm"))

    def test_constructors_empty_guards_and_merged_export(self) -> None:
        with self.assertRaises(ValueError):
            PerceptSession.from_files([])
        with self.assertRaises(ValueError):
            PerceptSession.from_bytes([])
        with self.assertRaises(ValueError):
            PerceptSession.from_dicts([])

        single = PerceptSession.from_files(VISIT3_PATH)
        self.assertIsNotNone(single.model)
        self.assertIsInstance(single.json_data, dict)
        self.assertIn("LFP Timeline", single.available_modalities())
        exported_bytes = single.export_merged_json(indent=2)
        self.assertIn(b"PatientInformation", exported_bytes)

        raw_bytes = VISIT3_PATH.read_bytes()
        from_b = PerceptSession.from_bytes(raw_bytes)
        self.assertEqual(
            from_b.session_summary()["loaded_files"], ["session_1.json"]
        )

        minimal_dict = {
            "AbnormalEnd": False,
            "PatientInformation": {"Final": {"PatientFirstName": "Anon"}},
            "DeviceInformation": {"Final": {"Neurostimulator": "Percept RC"}},
        }
        empty_sess = PerceptSession.from_dicts(minimal_dict)
        self.assertEqual(empty_sess.prepare_timeline(), [])
        self.assertEqual(empty_sess.analyze_impedance(), {})
        self.assertIsInstance(empty_sess.compute_longitudinal_delta(), dict)
        self.assertEqual(
            empty_sess.extract_group_history(),
            {"records": [], "spectra": []},
        )
        self.assertEqual(
            empty_sess.compute_circadian_heatmap()["sensing_epochs"], {}
        )
        self.assertEqual(
            empty_sess.extract_frequency_snapshots(),
            {"events": [], "spectra": []},
        )
        self.assertEqual(
            empty_sess.extract_streaming_timedomain("BrainSense Streaming"), []
        )
        self.assertEqual(
            empty_sess.preprocess_timedomain([]),
            {
                "timedomain_data": [],
                "ecg_cleaning": None,
                "stim_cleaning": None,
            },
        )
        self.assertEqual(
            empty_sess.extract_brainsense_lfp(),
            {"records": [], "traces": []},
        )
        self.assertEqual(empty_sess.compute_streaming_dose_response(), [])
        self.assertEqual(empty_sess.recommend_sensing_foi(), [])
        emr_empty = empty_sess.generate_emr_summary(clinician_notes="No logs")
        self.assertIn("No logs", emr_empty["emr_plain_text"])

        multi_dicts = PerceptSession.from_dicts(
            [minimal_dict, minimal_dict], file_names=["a.json", "b.json"]
        )
        self.assertEqual(len(multi_dicts.session_summary()["loaded_files"]), 2)

    def test_multi_visit_processing_pipeline_all_ten_modalities(self) -> None:
        sess = PerceptSession.from_files(
            [VISIT1_PATH, VISIT2_PATH, VISIT3_PATH]
        )
        summary = sess.session_summary()
        self.assertEqual(len(summary["loaded_files"]), 3)
        self.assertIn("triage_alerts", summary)

        # Longitudinal delta & Group History
        delta = sess.compute_longitudinal_delta()
        self.assertIsInstance(delta, dict)
        gh = sess.extract_group_history()
        self.assertTrue(len(gh["records"]) >= 1)
        self.assertTrue(len(gh["spectra"]) >= 1)

        # Chronic Timeline, Residency, Thresholds, Events, Circadian & Snapshots
        all_dates = sess.model.get_lfp_log_dates()
        tl_subset = sess.prepare_timeline(selected_dates=all_dates[-2:])
        self.assertTrue(len(tl_subset) > 0)

        res = sess.compute_timeline_residency()
        self.assertIn("hemispheres", res)
        self.assertIn("adaptive_bouts", res)
        for h_info in res["hemispheres"].values():
            self.assertIn("amp_coupling", h_info)
            self.assertIn("adbs_duty_cycle_pct", h_info)

        prop = sess.propose_adbs_thresholds(lower_pct=25.0, upper_pct=75.0)
        self.assertIn("hemispheres", prop)

        ev_resp = sess.compute_event_lfp_response()
        self.assertIsInstance(ev_resp, dict)

        circ = sess.compute_circadian_heatmap(bin_minutes=10)
        self.assertIn("heatmap", circ)
        self.assertIn("distribution_shifts", circ)
        self.assertTrue(circ["distribution_shifts"]["available"])
        self.assertTrue(len(circ["sensing_epochs"]) >= 1)

        snaps_all = sess.extract_frequency_snapshots()
        self.assertTrue(len(snaps_all["events"]) >= 1)
        self.assertTrue(len(snaps_all["spectra"]) >= 1)
        snaps_filt = sess.extract_frequency_snapshots(
            event_name_filter="Good Motor"
        )
        self.assertTrue(len(snaps_filt["events"]) >= 1)
        snaps_none = sess.extract_frequency_snapshots(
            event_name_filter="NoSuchEventTokenXYZ"
        )
        self.assertEqual(snaps_none, {"events": [], "spectra": []})

        # 250 Hz Time-Domain Modalities (including Calibration Tests) & Cleaning
        bs_rows = sess.list_streaming_recordings("BrainSense Streaming")
        indef_rows = sess.list_streaming_recordings("Indefinite Streaming")
        surv_rows = sess.list_streaming_recordings("BrainSense Survey")
        cal_rows = sess.list_streaming_recordings("Calibration Tests")
        self.assertTrue(len(bs_rows) >= 1)
        self.assertTrue(len(indef_rows) >= 1)
        self.assertTrue(len(surv_rows) >= 1)
        self.assertTrue(len(cal_rows) >= 1)

        with self.assertRaises(ValueError):
            sess.list_streaming_recordings("Invalid Modality")

        self.assertEqual(
            sess.extract_streaming_timedomain(
                "BrainSense Streaming", recording_indices=[99999]
            ),
            [],
        )
        all_td = sess.extract_streaming_timedomain("BrainSense Streaming")
        self.assertTrue(len(all_td) >= 1)

        # Stitch >= 2 survey recordings
        stitched = sess.extract_streaming_timedomain(
            "BrainSense Survey",
            recording_indices=[
                surv_rows[0]["Recording"],
                surv_rows[1]["Recording"],
            ],
            stitch=True,
        )
        self.assertTrue(len(stitched) >= 1)

        # Single-recordingstitch=True (len == 1 false branch) + preprocessing
        first_rec = [int(bs_rows[0]["Recording"])]
        preproc_td = sess.extract_streaming_timedomain(
            "BrainSense Streaming",
            recording_indices=first_rec,
            stitch=True,
            bandpass_hz=(5.0, 45.0),
            crop_sec=(0.2, 2.0),
        )
        self.assertTrue(len(preproc_td) >= 1)

        # Virtual rings + concatenate_gaps with (None, None) crop bounds
        indef_rec = [int(indef_rows[0]["Recording"])]
        cleaned_indef = sess.clean_streaming_artifacts(
            modality="Indefinite Streaming",
            recording_indices=indef_rec,
            clean_ecg=False,
            clean_stim=False,
            reconstruct_virtual_rings=True,
            crop_sec=(None, None),
            concatenate_gaps=True,
        )
        self.assertTrue(len(cleaned_indef["timedomain_data"]) >= 1)

        # PATS ECG + PARRM stim removal (auto and manual stim_freq_hz)
        cleaned_auto = sess.clean_streaming_artifacts(
            modality="BrainSense Streaming",
            recording_indices=first_rec,
            clean_ecg=True,
            clean_stim=True,
        )
        self.assertIsNotNone(cleaned_auto["ecg_cleaning"])
        self.assertIsNotNone(cleaned_auto["stim_cleaning"])

        cleaned_manual = sess.clean_streaming_artifacts(
            modality="BrainSense Streaming",
            recording_indices=first_rec,
            clean_ecg=False,
            clean_stim=True,
            stim_freq_hz=130.0,
        )
        self.assertIsNone(cleaned_manual["ecg_cleaning"])
        self.assertIsNotNone(cleaned_manual["stim_cleaning"])

        # Acute 2 Hz BrainSense LFP & Streaming Dose-Response
        lfp_all = sess.extract_brainsense_lfp()
        self.assertTrue(len(lfp_all["records"]) >= 1)
        lfp_one = sess.extract_brainsense_lfp(recording_indices=[1])
        self.assertEqual(len(lfp_one["records"]), 1)
        self.assertEqual(
            sess.extract_brainsense_lfp(recording_indices=[99999]),
            {"records": [], "traces": []},
        )
        dr_list = sess.compute_streaming_dose_response()
        self.assertTrue(len(dr_list) >= 1)
        dr_fooof = sess.compute_streaming_dose_response(
            recording_indices=[2], td_foi_mode="fooof_peak"
        )
        self.assertTrue(len(dr_fooof) >= 1)
        self.assertEqual(
            dr_fooof[0]["dose_response"]["td_250hz"]["foi_source_mode"],
            "fooof_peak",
        )
        dr_cust = sess.compute_streaming_dose_response(
            recording_indices=[2],
            td_foi_mode="custom",
            td_custom_foi_hz=23.5,
        )
        self.assertEqual(
            dr_cust[0]["dose_response"]["td_250hz"]["foi_source_mode"],
            "custom",
        )
        dr_cust_def = sess.compute_streaming_dose_response(
            recording_indices=[2], td_foi_mode="custom"
        )
        self.assertEqual(
            dr_cust_def[0]["dose_response"]["td_250hz"]["foi_source_mode"],
            "custom",
        )
        self.assertEqual(
            sess.compute_streaming_dose_response(recording_indices=[99999]), []
        )
        # Cover burst_v4 upstream FOOOF cache reuse in _resolve_upstream_fooof_peak
        rng_pk = np.random.default_rng(7)
        t_pk = np.arange(0, 12.0, 1.0 / 250.0)
        sig_pk = 8.0 * np.sin(2.0 * np.pi * 21.0 * t_pk) + rng_pk.normal(
            0.0, 0.5, len(t_pk)
        )
        DataProcessor._BETA_BURST_CHANNEL_CACHE.clear()
        DataProcessor._get_cached_beta_analysis(
            sig_pk, sample_rate=250.0, target_band=(13.0, 30.0)
        )
        pk_reused = DataProcessor._resolve_upstream_fooof_peak(
            sig_pk, 250.0, (13.0, 30.0)
        )
        self.assertAlmostEqual(float(pk_reused["cf"]), 21.0, delta=1.5)
        # Second call hits lite_key directly
        pk_lite = DataProcessor._resolve_upstream_fooof_peak(
            sig_pk, 250.0, (13.0, 30.0)
        )
        self.assertEqual(pk_lite["cf"], pk_reused["cf"])
        # Custom mode fallback when freq_hz is None
        dr_no_freq = DataProcessor.compute_streaming_dose_response(
            lfp_vec=[50.0] * 10 + [25.0] * 10,
            ma_vec=[0.0] * 10 + [2.0] * 10,
            fs_lfp=2.0,
            td_signal=sig_pk[:2500],
            fs_td=250.0,
            td_foi_mode="custom",
        )
        self.assertEqual(dr_no_freq["td_250hz"]["foi_source_mode"], "custom")

        # Unilateral BrainSenseLFP branch check (Left present, Right empty)
        unilat_sess = PerceptSession.from_dicts(
            {
                "BrainSenseLfp": [
                    {
                        "FirstPacketDateTime": "2025-04-15T10:00:00Z",
                        "Channel": "ZERO_TWO_LEFT",
                        "SampleRateInHz": 2.0,
                        "LfpData": [
                            {
                                "Seq": i,
                                "TicksInMses": i * 500,
                                "Left": {"LFP": 100 + i, "mA": 1.0 + 0.1 * i},
                            }
                            for i in range(10)
                        ],
                    }
                ]
            }
        )
        unilat_dr = unilat_sess.compute_streaming_dose_response()
        self.assertEqual(len(unilat_dr), 1)
        self.assertEqual(unilat_dr[0]["hemisphere"], "Left")

        # Unpaired BrainSenseTimeDomain stream falls back to standalone BrainSenseLfp
        unpaired_td_sess = PerceptSession.from_dicts(
            {
                "BrainSenseTimeDomain": [
                    {
                        "Pass": "FIRST",
                        "FirstPacketDateTime": "2025-04-15T09:00:00Z",
                        "Channel": "ONE_THREE_RIGHT",
                        "SampleRateInHz": 250.0,
                        "TicksInMses": "0,1000",
                        "GlobalSequences": "1,2",
                        "GlobalPacketSizes": "250,350",
                        "TimeDomainData": [0.1 * (i % 5) for i in range(600)],
                    }
                ],
                "BrainSenseLfp": [
                    {
                        "FirstPacketDateTime": "2025-04-15T10:00:00Z",
                        "Channel": "ZERO_TWO_LEFT",
                        "SampleRateInHz": 2.0,
                        "LfpData": [
                            {
                                "Seq": i,
                                "TicksInMses": i * 500,
                                "Left": {"LFP": 100 + i, "mA": 1.0 + 0.1 * i},
                            }
                            for i in range(10)
                        ],
                    }
                ],
            }
        )
        fb_dr = unpaired_td_sess.compute_streaming_dose_response()
        self.assertEqual(len(fb_dr), 1)

        # FOOOF/Bursts, Sensing FOI, Spectrogram, Scalogram, 1D & 2D CFC
        bursts = sess.analyze_streaming_fooof_bursts(
            recording_indices=first_rec
        )
        self.assertTrue(len(bursts) >= 1)

        foi = sess.recommend_sensing_foi(
            recording_indices=first_rec, nominal_stim_rate_hz=130.0
        )
        self.assertTrue(len(foi) >= 1)
        self.assertIn("recommendation", foi[0])

        spec = sess.compute_spectrogram(recording_indices=first_rec)
        self.assertTrue(len(spec) >= 1)

        scal = sess.compute_scalogram(recording_indices=first_rec)
        self.assertTrue(len(scal) >= 1)

        cfc_first = sess.compute_cfc(recording_indices=first_rec)
        cfc_cached = sess.compute_cfc(recording_indices=first_rec)
        self.assertEqual(len(cfc_first), len(cfc_cached))

        pac2d = sess.compute_pac_comodulogram(
            recording_indices=first_rec,
            phase_step=6.0,
            amp_step=20.0,
            n_surrogates=0,
        )
        self.assertIsInstance(pac2d, dict)

        # MCR v2.1 Contact Ranking (consensus, ring scope + extensions, TW)
        mcr_default = sess.rank_monopolar_contacts()
        self.assertIn("hemispheres", mcr_default)

        mcr_ext = sess.rank_monopolar_contacts(
            preferred_modality="BrainSense Survey",
            method="comparison",
            contact_scope="ring_4",
            experimental_extensions_enabled=True,
            strelow_variant="horizontal_only_2026",
            clean_stim=True,
            therapeutic_windows={
                "Left": [
                    {
                        "Contact": "1",
                        "EffectThreshold_mA": 1.5,
                        "SideEffectThreshold_mA": 4.0,
                    }
                ],
                "UnpresentHemisphere": [{"Contact": "0"}],
            },
        )
        self.assertIn(
            "therapeutic_window_fusion", mcr_ext["hemispheres"]["Left"]
        )

        imp = sess.analyze_impedance()
        self.assertIsInstance(imp, dict)

        emr = sess.generate_emr_summary(clinician_notes="Routine aDBS check")
        self.assertIn("Routine aDBS check", emr["emr_plain_text"])

    def test_to_json_safe_and_all_engine_tools_strict_json(self) -> None:
        payload = {
            "none": None,
            "bool": True,
            "np_bool": np.bool_(False),
            "int": 7,
            "np_int": np.int64(42),
            "float": 1.25,
            "nan": np.float64(np.nan),
            "inf": float("inf"),
            "arr_small": np.array([[1.0, 2.0], [3.0, np.nan]]),
            "arr_big": np.arange(10, dtype=np.float32),
            "df": pd.DataFrame([{"a": np.int32(1), "b": np.nan}]),
            "ts": pd.Timestamp("2026-03-15T10:00:00Z"),
            "dt": datetime(2026, 3, 15, 10, 0, tzinfo=timezone.utc),
            "d": date(2026, 3, 15),
            "tuple": (1, 2),
            "set": {"x"},
            "opaque": _CustomOpaque(),
        }
        safe = to_json_safe(payload, max_array_len=4)
        encoded = json.dumps(safe, allow_nan=False)
        decoded = json.loads(encoded)
        self.assertIsNone(decoded["nan"])
        self.assertIsNone(decoded["inf"])
        self.assertTrue(decoded["arr_big"]["_ndarray_truncated"])
        self.assertEqual(len(decoded["arr_big"]["preview"]), 4)
        self.assertEqual(decoded["opaque"], "opaque_token")

        schemas = list_engine_tools()
        self.assertEqual(len(schemas), len(ENGINE_TOOL_SCHEMAS))
        self.assertEqual(len(ENGINE_TOOL_SCHEMAS), 22)
        schemas[0]["name"] = "mutated_copy"
        self.assertEqual(ENGINE_TOOL_SCHEMAS[0]["name"], "inspect_session")

        with self.assertRaises(ValueError):
            invoke_engine_tool("nonexistent_tool")
        with self.assertRaises(ValueError):
            invoke_engine_tool("inspect_session", arguments={})

        # Stateless invocation via `file_paths`
        direct_resp = invoke_engine_tool(
            "inspect_session",
            arguments={"file_paths": [str(VISIT3_PATH)]},
        )
        self.assertTrue(direct_resp["ok"])
        json.dumps(direct_resp, allow_nan=False)

        # Exercise partial crop bounds in `clean_streaming_artifacts` tool
        sess = PerceptSession.from_files(
            [VISIT1_PATH, VISIT2_PATH, VISIT3_PATH]
        )
        bs_rows = sess.list_streaming_recordings("BrainSense Streaming")
        rec_idx = [int(bs_rows[0]["Recording"])]

        for extra_clean_args in (
            {
                "recording_indices": rec_idx,
                "clean_ecg": False,
                "clean_stim": False,
                "bandpass_low_hz": 8.0,
                "bandpass_high_hz": 35.0,
                "crop_start_sec": 0.2,
            },
            {
                "recording_indices": rec_idx,
                "clean_ecg": False,
                "clean_stim": False,
                "crop_end_sec": 2.0,
            },
        ):
            c_resp = invoke_engine_tool(
                "clean_streaming_artifacts",
                arguments=extra_clean_args,
                session=sess,
                max_array_len=32,
            )
            self.assertTrue(c_resp["ok"])
            json.dumps(c_resp, allow_nan=False)

        # In-memory session invocation across every registered tool
        tool_calls = [
            ("inspect_session", {}),
            ("compute_longitudinal_delta", {}),
            ("extract_group_history", {}),
            ("compute_timeline_residency", {"explicit_window": True}),
            (
                "estimate_circadian_sleep_window",
                {"min_sleep_hours": 6, "max_sleep_hours": 8},
            ),
            (
                "propose_adbs_thresholds",
                {
                    "lower_pct": 25.0,
                    "upper_pct": 75.0,
                    "awake_start_hour": 7,
                    "awake_end_hour": 23,
                },
            ),
            ("compute_event_lfp_response", {}),
            ("compute_circadian_heatmap", {"bin_minutes": 10}),
            ("extract_frequency_snapshots", {}),
            (
                "list_streaming_recordings",
                {"modality": "Calibration Tests"},
            ),
            (
                "clean_streaming_artifacts",
                {
                    "recording_indices": rec_idx,
                    "clean_ecg": False,
                    "clean_stim": True,
                },
            ),
            ("extract_brainsense_lfp", {"recording_indices": [1]}),
            ("compute_streaming_dose_response", {"recording_indices": [1]}),
            ("recommend_sensing_foi", {"recording_indices": rec_idx}),
            (
                "analyze_streaming_fooof_bursts",
                {"recording_indices": rec_idx},
            ),
            ("compute_spectrogram", {"recording_indices": rec_idx}),
            ("compute_scalogram", {"recording_indices": rec_idx}),
            ("compute_cfc", {"recording_indices": rec_idx}),
            ("compute_pac_comodulogram", {"recording_indices": rec_idx}),
            (
                "rank_monopolar_contacts",
                {
                    "contact_scope": "ring_4",
                    "experimental_extensions_enabled": True,
                },
            ),
            ("analyze_impedance", {}),
            ("generate_emr_summary", {"clinician_notes": "Tool test"}),
        ]
        executed_names = set()
        for t_name, t_args in tool_calls:
            out = invoke_engine_tool(
                t_name, arguments=t_args, session=sess, max_array_len=64
            )
            self.assertTrue(out["ok"])
            self.assertEqual(out["tool"], t_name)
            json.dumps(out, allow_nan=False)
            executed_names.add(t_name)
        self.assertEqual(
            executed_names, {item["name"] for item in ENGINE_TOOL_SCHEMAS}
        )
        # Exercise explicit utc_offset_minutes branch & TW alias compatibility
        slp_tz = invoke_engine_tool(
            "estimate_circadian_sleep_window",
            arguments={"utc_offset_minutes": 60, "min_days": 2},
            session=sess,
        )
        self.assertTrue(slp_tz["ok"])
        json.dumps(slp_tz, allow_nan=False)

        mcr_alias = sess.rank_monopolar_contacts(
            method="behnke",
            contact_scope="directional_6",
            therapeutic_windows={
                "Left": [
                    {
                        "Contact": "1A",
                        "EffectThreshold_mA": 1.2,
                        "SideEffectThreshold_mA": 4.2,
                    }
                ]
            },
        )
        tw_rows_a = mcr_alias["hemispheres"]["Left"][
            "therapeutic_window_fusion"
        ]
        row_1a = next(r for r in tw_rows_a if r["Contact"] == "1A")
        self.assertEqual(row_1a["Effect_mA"], 1.2)
        self.assertEqual(row_1a["SE_mA"], 4.2)
        self.assertEqual(row_1a["TW_mA"], 3.0)

    def test_bounded_cache_eviction_and_headless_invalid_json_branch(
        self,
    ) -> None:
        model_mod._cached_parse_json_bytes.clear()
        for idx in range(8):
            blob = json.dumps({"seq": idx}).encode("utf-8")
            parsed = model_mod._cached_parse_json_bytes(blob)
            self.assertEqual(parsed["seq"], idx)
        hit = model_mod._cached_parse_json_bytes(
            json.dumps({"seq": 7}).encode("utf-8")
        )
        self.assertEqual(hit["seq"], 7)

        saved_st = sys.modules.pop("streamlit", None)
        try:
            bad = model_mod._cached_load_and_process_data(b"{{bad_json")
            self.assertEqual(bad, {})
        finally:
            if saved_st is not None:
                sys.modules["streamlit"] = saved_st

    def test_subprocess_zero_ui_dependency_isolation(self) -> None:
        code = f"""
import json
import sys

for banned in ("streamlit", "plotly", "st_aggrid"):
    sys.modules[banned] = None

sys.path.insert(0, {str(APP_DIR)!r})
import commonsense_dbs as cs

sess = cs.PerceptSession.from_files([
    {str(VISIT1_PATH)!r},
    {str(VISIT2_PATH)!r},
    {str(VISIT3_PATH)!r},
])
res = cs.invoke_engine_tool("compute_timeline_residency", session=sess)
mcr = cs.invoke_engine_tool(
    "rank_monopolar_contacts",
    arguments={{
        "contact_scope": "ring_4",
        "experimental_extensions_enabled": True,
    }},
    session=sess,
)
dr = cs.invoke_engine_tool("compute_streaming_dose_response", session=sess)
snaps = cs.invoke_engine_tool("extract_frequency_snapshots", session=sess)
assert res["ok"] and "hemispheres" in res["result"]
assert mcr["ok"] and "hemispheres" in mcr["result"]
assert dr["ok"] and len(dr["result"]) >= 1
assert snaps["ok"] and len(snaps["result"]["spectra"]) >= 1
json.dumps({{"res": res, "mcr": mcr, "dr": dr, "snaps": snaps}}, allow_nan=False)
print("HEADLESS_ISOLATION_OK")
"""
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Headless isolation subprocess failed:\n{proc.stdout}\n{proc.stderr}",
        )
        self.assertIn("HEADLESS_ISOLATION_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
