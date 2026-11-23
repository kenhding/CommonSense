"""Edge-case, cross-modality & stress contracts for Display Time Zone,
Guarded Circadian Sleep Fit, Option-A Neutral Observations, Unified 2-Row
Day/Night Residency Cards, and Patient Clinical Context Notes.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

_APP_DIR = Path(__file__).resolve().parent.parent
if str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))

from commonsense_dbs import PerceptSession  # noqa: E402
from core.config import (  # noqa: E402
    DISPLAY_TIMEZONE_CATALOG,
    combine_clinician_and_patient_context_notes,
    format_utc_badge,
    format_utc_offset,
    parse_awake_hours_pair,
    parse_utc_offset_minutes,
    resolve_display_timezone,
    resolve_precomputed_lfp_plot_data,
    shift_datetime_obj,
    shift_iso_timestamp_str,
)
from core.diagnostics import (  # noqa: E402
    FlightRecorder,
    build_zero_phi_crash_report,
)
from core.report_exporter import ClinicalReportExporter  # noqa: E402
from core.session_store import (  # noqa: E402
    KEY_DISPLAY_TZ_LABEL,
    KEY_DISPLAY_TZ_MODE,
    KEY_DISPLAY_TZ_OFFSET_MIN,
    KEY_DISPLAY_TZ_SOURCE,
    KEY_PATIENT_CLINICAL_NOTE,
    KEY_PATIENT_CLINICAL_TAGS,
    KEY_RESIDENCY_AWAKE_HOURS,
    KEY_RESIDENCY_SLEEP_SOURCE,
    SessionStateStore,
)
from dsp.timeline import TimelineProcessor  # noqa: E402
from model import DataModel  # noqa: E402
from processor import DataProcessor  # noqa: E402

_DEMO_DIR = _APP_DIR / "demo_data"
_LOC_DIR = _APP_DIR / "assets" / "locales"


def _make_circadian_lfp_series(
    n_days: int = 5,
    sleep_start: int = 23,
    sleep_dur: int = 7,
    day_lfp: float = 900.0,
    night_lfp: float = 320.0,
    utc_offset_minutes: int = 0,
    hemi: str = "Left",
    step_minutes: int = 30,
    skip_hours: set[int] | None = None,
) -> dict:
    """Build synthetic circadian LFP records whose true trough is in local time."""
    sleep_hrs = {(sleep_start + k) % 24 for k in range(sleep_dur)}
    base_utc = datetime(2025, 6, 1, 0, 0, 0, tzinfo=timezone.utc)
    dts: list[str] = []
    lfps: list[float] = []
    amps: list[float] = []
    u_thr: list[float] = []
    l_thr: list[float] = []
    u_amp: list[float] = []
    l_amp: list[float] = []
    modes: list[str] = []
    total_steps = int(n_days * 24 * 60 // step_minutes)
    for idx in range(total_steps):
        dt_utc = base_utc + timedelta(minutes=idx * step_minutes)
        dt_loc = dt_utc + timedelta(minutes=utc_offset_minutes)
        loc_h = dt_loc.hour
        if skip_hours and loc_h in skip_hours:
            continue
        is_sleep = loc_h in sleep_hrs
        val = (
            night_lfp + 10.0 * np.sin(idx * 0.2)
            if is_sleep
            else day_lfp + 15.0 * np.cos(idx * 0.2)
        )
        dts.append(dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ"))
        lfps.append(round(float(val), 2))
        amps.append(1.4 if is_sleep else 2.6)
        u_thr.append(1050.0)
        l_thr.append(500.0)
        u_amp.append(3.0)
        l_amp.append(1.4)
        modes.append("DUAL_THRESHOLD_DIRECT")
    return {
        "Hemisphere": hemi,
        "DateTime": dts,
        "LFP": lfps,
        "Amplitude": amps,
        "UpperLfpThresholdSequence": u_thr,
        "LowerLfpThresholdSequence": l_thr,
        "UpperAmpLimitSequence": u_amp,
        "LowerAmpLimitSequence": l_amp,
        "AdaptiveModeSequence": modes,
    }


def _make_raw_trend_json(
    utc_offset_str: str,
    n_days: int = 4,
    sleep_start: int = 23,
    sleep_dur: int = 7,
    utc_offset_minutes: int = 0,
    session_date: str = "2025-06-05T10:00:00Z",
) -> dict:
    """Create minimal Percept-schema JSON with LFPTrendLogs & EventLogs."""
    rec = _make_circadian_lfp_series(
        n_days=n_days,
        sleep_start=sleep_start,
        sleep_dur=sleep_dur,
        utc_offset_minutes=utc_offset_minutes,
        step_minutes=60,
    )
    by_day: dict[str, list[dict]] = {}
    for dt_s, lv, av in zip(rec["DateTime"], rec["LFP"], rec["Amplitude"]):
        d_key = dt_s[:10]
        by_day.setdefault(d_key, []).append(
            {"DateTime": dt_s, "LFP": lv, "AmplitudeInMilliAmps": av}
        )
    return {
        "SessionDate": session_date,
        "ProgrammerUtcOffset": utc_offset_str,
        "ProgrammerTimezone": "TestZone",
        "PatientInformation": {
            "Final": {
                "PatientFirstName": "Anon",
                "PatientLastName": "Case",
                "PatientId": "TZ-001",
                "Diagnosis": "DiagnosisDef.Parkinsons",
            }
        },
        "DeviceInformation": {
            "Final": {
                "Neurostimulator": "Percept PC",
                "DeviceDateTime": session_date,
            }
        },
        "DiagnosticData": {
            "LFPTrendLogs": {"HemisphereLocationDef.Left": by_day},
            "EventLogs": [
                {
                    "DateTime": "2025-06-02T04:00:00Z",
                    "EventID": 1,
                    "EventName": "Medication",
                    "LfpFrequencySnapshotEvents": {
                        "HemisphereLocationDef.Left": {
                            "Frequency": [10.0, 20.0],
                            "FFTBinData": [100.0, 200.0],
                        }
                    },
                }
            ],
        },
    }


class TestTimezoneSleepAndClinicalContextContracts(unittest.TestCase):
    """Comprehensive edge, cross-modality, and stress verification suite."""

    def test_utc_offset_parsing_resolution_and_catalog_i18n(self):
        """Verify strict ISO parsing, safe fallback, shifting & EN/DE/ZH catalog."""
        self.assertEqual(parse_utc_offset_minutes("+00:00"), 0)
        self.assertEqual(parse_utc_offset_minutes("+02:00"), 120)
        self.assertEqual(parse_utc_offset_minutes("-05:00"), -300)
        self.assertEqual(parse_utc_offset_minutes("+05:30"), 330)
        self.assertEqual(parse_utc_offset_minutes("+05:45"), 345)
        self.assertEqual(parse_utc_offset_minutes("-12:00"), -720)
        self.assertEqual(parse_utc_offset_minutes("+14:00"), 840)

        for bad in (
            None,
            120,
            "",
            "Unknown",
            "XXProgrammerUtcOffsetXX",
            "UTC+02:00",
            "+15:00",
            "-13:00",
            "+02:60",
            "+02:99",
        ):
            self.assertIsNone(parse_utc_offset_minutes(bad), f"bad={bad!r}")

        self.assertEqual(format_utc_offset(0), "+00:00")
        self.assertEqual(format_utc_offset(-330), "-05:30")
        self.assertEqual(format_utc_badge(0), "UTC")
        self.assertEqual(format_utc_badge(480), "UTC+08:00")
        self.assertEqual(format_utc_badge(-300), "UTC-05:00")

        # Resolution priority: valid manual -> valid device -> safe fallback UTC
        self.assertEqual(
            resolve_display_timezone("auto", "+02:00"),
            (120, "UTC+02:00", "device"),
        )
        self.assertEqual(
            resolve_display_timezone("auto", "XXProgrammerUtcOffsetXX"),
            (0, "UTC", "fallback_utc"),
        )
        self.assertEqual(
            resolve_display_timezone("+08:00", "+02:00"),
            (480, "UTC+08:00", "manual"),
        )
        self.assertEqual(
            resolve_display_timezone("invalid", "+01:00"),
            (60, "UTC+01:00", "device"),
        )

        # Boundary shifts: year rollover, negative rollover, aware non-UTC, bad
        self.assertEqual(
            shift_iso_timestamp_str("2025-12-31T23:30:00Z", 120),
            "2026-01-01 01:30:00",
        )
        self.assertEqual(
            shift_iso_timestamp_str("2025-01-01T01:00:00Z", -300),
            "2024-12-31 20:00:00",
        )
        self.assertEqual(
            shift_iso_timestamp_str("2025-06-01T10:00:00+02:00", 0),
            "2025-06-01 08:00:00",
        )
        self.assertEqual(
            shift_iso_timestamp_str("2025-06-01T10:00:00Z", 0),
            "2025-06-01 10:00:00",
        )
        self.assertEqual(
            shift_iso_timestamp_str("not-a-timestamp", 120), "not-a-timestamp"
        )
        self.assertEqual(
            shift_iso_timestamp_str("2025-99-99T99:99:99Z", 120),
            "2025-99-99 99:99:99",
        )
        self.assertIsNone(shift_datetime_obj(None, 60))
        self.assertIsNone(shift_datetime_obj(True, 60))
        self.assertIsNone(shift_datetime_obj("", 60))
        self.assertIsNone(shift_datetime_obj(12345, 60))
        self.assertIsNone(shift_datetime_obj("invalid", 60))
        self.assertEqual(
            shift_datetime_obj(datetime(2025, 6, 1, 10, 0), 120),
            datetime(2025, 6, 1, 12, 0),
        )
        self.assertEqual(
            shift_datetime_obj(
                datetime(2025, 6, 1, 10, 0, tzinfo=timezone.utc), -60
            ),
            datetime(2025, 6, 1, 9, 0),
        )
        self.assertEqual(
            shift_datetime_obj("2025-06-01T10:00:00", 60),
            datetime(2025, 6, 1, 11, 0),
        )

        # Every catalog offset parses cleanly & exists across EN/DE/ZH
        loc_en = json.loads((_LOC_DIR / "en.json").read_text(encoding="utf-8"))
        loc_de = json.loads((_LOC_DIR / "de.json").read_text(encoding="utf-8"))
        loc_zh = json.loads((_LOC_DIR / "zh.json").read_text(encoding="utf-8"))
        for code, label in DISPLAY_TIMEZONE_CATALOG:
            self.assertIsNotNone(parse_utc_offset_minutes(code))
            self.assertIn(label, loc_en["phrases"])
            self.assertIn(label, loc_de["phrases"])
            self.assertIn(label, loc_zh["phrases"])

    def test_multifile_merge_tz_preservation_and_beijing_newyork_inversion_fix(
        self,
    ):
        """Verify DST/redacted merge preservation and Beijing/NY inversion fix."""
        # 1. Multi-file merge: valid +02:00 must not be clobbered by redacted XX
        dm = DataModel()
        j1 = _make_raw_trend_json(
            "+01:00",
            n_days=2,
            utc_offset_minutes=60,
            session_date="2025-01-15T10:00:00Z",
        )
        j1.pop("ProgrammerVersion", None)
        j2 = _make_raw_trend_json(
            "+02:00",
            n_days=2,
            utc_offset_minutes=120,
            session_date="2025-07-15T10:00:00Z",
        )
        j2["ProgrammerVersion"] = "4.1.0"
        j2_no_tz_name = dict(j2)
        j2_no_tz_name.pop("ProgrammerTimezone", None)
        j3_redacted = _make_raw_trend_json(
            "XXProgrammerUtcOffsetXX",
            n_days=2,
            utc_offset_minutes=120,
            session_date="2025-08-15T10:00:00Z",
        )
        merged = dm._merge_json_list(
            [j1, j2_no_tz_name, j3_redacted], ["w.json", "s.json", "r.json"]
        )
        self.assertEqual(merged["ProgrammerUtcOffset"], "+02:00")
        self.assertEqual(merged["ProgrammerVersion"], "4.1.0")

        j_empty_off = dict(j1)
        j_empty_off.pop("ProgrammerUtcOffset", None)
        merged2 = dm._merge_json_list(
            [j_empty_off, j3_redacted], ["e.json", "r.json"]
        )
        self.assertEqual(
            merged2["ProgrammerUtcOffset"], "XXProgrammerUtcOffsetXX"
        )

        # Clean date formatting with UTC offset rollover
        self.assertEqual(
            DataModel._format_clean_date(
                "2025-06-01T23:30:00Z",
                include_time=True,
                utc_offset_minutes=120,
            ),
            "2025-06-02 01:30",
        )
        self.assertEqual(
            DataModel._format_clean_date(
                "2025-06-01T23:30:00Z",
                include_time=False,
                utc_offset_minutes=120,
            ),
            "2025-06-02",
        )
        self.assertEqual(
            DataModel._format_clean_date(
                "bad-T-val", include_time=True, utc_offset_minutes=120
            ),
            "bad- -val",
        )
        self.assertEqual(
            DataModel._format_clean_date(
                "2025-02-06T12:00:00+02:00",
                include_time=True,
                utc_offset_minutes=0,
            ),
            "2025-02-06 10:00",
        )

        # 2. Beijing (+08:00) patient: raw UTC inverts Day & Night; +480 fixes!
        bj_json = _make_raw_trend_json(
            "+08:00",
            n_days=5,
            sleep_start=23,
            sleep_dur=7,
            utc_offset_minutes=480,
        )
        sess_bj = PerceptSession.from_dicts([bj_json])
        tl_utc = sess_bj.prepare_timeline(utc_offset_minutes=0)
        tl_loc = sess_bj.prepare_timeline()  # auto resolves +480 min!
        self.assertEqual(tl_loc[0]["utc_offset_minutes"], 480)
        self.assertEqual(tl_loc[0]["utc_offset_label"], "UTC+08:00")

        res_utc = TimelineProcessor.compute_threshold_zone_residency(
            tl_utc,
            custom_thresholds={"Left": {"lower": 500.0, "upper": 1050.0}},
            explicit_window=True,
        )
        res_loc = TimelineProcessor.compute_threshold_zone_residency(
            tl_loc,
            custom_thresholds={"Left": {"lower": 500.0, "upper": 1050.0}},
            explicit_window=True,
        )
        # In UTC, Beijing night (15:00-22:00 UTC) falls into Daytime!
        self.assertGreater(
            res_utc["hemispheres"]["Left"]["daytime_awake"]["pct_below"], 40.0
        )
        # In Local +08:00, Daytime has 0% below and Night has ~70%+ below!
        self.assertEqual(
            res_loc["hemispheres"]["Left"]["daytime_awake"]["pct_below"], 0.0
        )
        self.assertGreater(
            res_loc["hemispheres"]["Left"]["night_sleep"]["pct_below"], 65.0
        )

        # Event log display shifting preserves raw list immutability & bad dates
        raw_evs = [
            {"DateTime": "2025-06-02T04:00:00Z", "EventName": "Medication"},
            {"DateTime": "NOT-A-DATE", "EventName": "Invalid"},
            "non_dict_passthrough",
        ]
        sh_evs = TimelineProcessor.shift_event_logs_for_display(raw_evs, 480)
        self.assertEqual(sh_evs[0]["DateTime"], "2025-06-02T12:00:00")
        self.assertEqual(sh_evs[1]["DateTime"], "NOT-A-DATE")
        self.assertEqual(raw_evs[0]["DateTime"], "2025-06-02T04:00:00Z")
        self.assertEqual(sh_evs[2], "non_dict_passthrough")
        self.assertEqual(
            TimelineProcessor.shift_event_logs_for_display([], 480), []
        )
        self.assertEqual(
            TimelineProcessor.shift_event_logs_for_display(raw_evs, 0), raw_evs
        )

        # Gap-separated trend logs shifted by +120 min preserve None sentinels
        gap_raw = _make_raw_trend_json(
            "+02:00", n_days=1, utc_offset_minutes=120
        )
        gap_raw["Groups"] = {
            "Final": [
                {
                    "GroupId": "GroupIdDef.GROUP_A",
                    "ActiveGroup": True,
                    "ProgramSettings": {
                        "SensingChannel": [
                            {
                                "HemisphereLocation": "HemisphereLocationDef.Left",
                                "Channel": "SensingChannelDef.ZERO_TWO_LEFT",
                                "UpperLfpThreshold": 1000.0,
                                "LowerLfpThreshold": 500.0,
                                "AdaptiveTherapyStatus": (
                                    "AdaptiveTherapyStatusDef.RUNNING"
                                ),
                                "SensingSetup": {"FrequencyInHertz": 19.53},
                            }
                        ]
                    },
                }
            ]
        }
        hemi_logs = gap_raw["DiagnosticData"]["LFPTrendLogs"][
            "HemisphereLocationDef.Left"
        ]
        hemi_logs["2025-06-05"] = [
            {
                "DateTime": "2025-06-05T10:00:00Z",
                "LFP": 900.0,
                "AmplitudeInMilliAmps": 2.2,
            },
            {
                "DateTime": "2025-06-05T10:10:00Z",
                "LFP": 920.0,
                "AmplitudeInMilliAmps": 2.2,
            },
        ]
        tl_gap = PerceptSession.from_dicts([gap_raw]).prepare_timeline(
            utc_offset_minutes=120
        )
        self.assertIn(None, tl_gap[0]["UpperLfpThresholdX"])

        # Bilateral trough fit handles a second hemisphere with daytime-only bins
        day_only_right = {
            "Hemisphere": "Right",
            "DateTime": [datetime(2025, 6, 1 + d, 12, 0) for d in range(5)],
            "LFP": [1000.0] * 5,
            "Amplitude": [2.0] * 5,
        }
        est_bilat = TimelineProcessor.estimate_circadian_sleep_window(
            [tl_loc[0], day_only_right]
        )
        self.assertTrue(est_bilat["reliable"])

        # Headless SDK estimate_circadian_sleep_window recovers 23:00-06:00
        est_bj = sess_bj.estimate_circadian_sleep_window()
        self.assertTrue(est_bj["reliable"])
        self.assertEqual(est_bj["sleep_start_hour"], 23)
        self.assertEqual(est_bj["wake_hour"], 6)
        self.assertEqual(est_bj["awake_hours"], (6, 23))

        # PerceptSession peri-event aligns shifted events with shifted timeline
        pe_res = sess_bj.compute_event_lfp_response()
        self.assertIn("hemispheres", pe_res)

        # Device fallback when JSON lacks ProgrammerUtcOffset (uses dev_info)
        dm_dev = DataModel()
        dm_dev._json_data = {}
        dm_dev._dev_info = {"Programmer UTC Offset": "-05:00"}
        self.assertEqual(dm_dev.device_utc_offset_raw, "-05:00")
        self.assertEqual(
            dm_dev.resolve_display_timezone("auto"),
            (-300, "UTC-05:00", "device"),
        )

    def test_guarded_circadian_sleep_fit_edge_and_midnight_wrap_stress(self):
        """Stress-test circular 2-state trough fit, reliability guards & wrap."""
        # 1. Night-owl sleeper 02:00-09:00 -> midnight-wrapping awake (9, 2)
        owl_tl = [
            _make_circadian_lfp_series(
                n_days=5,
                sleep_start=2,
                sleep_dur=7,
                day_lfp=950.0,
                night_lfp=300.0,
            )
        ]
        est_owl = TimelineProcessor.estimate_circadian_sleep_window(owl_tl)
        self.assertTrue(est_owl["reliable"])
        self.assertEqual(est_owl["sleep_start_hour"], 2)
        self.assertEqual(est_owl["wake_hour"], 9)
        self.assertEqual(est_owl["awake_hours"], (9, 2))

        res_owl = TimelineProcessor.compute_threshold_zone_residency(
            owl_tl, awake_hours=(9, 2), explicit_window=True
        )
        lh_owl = res_owl["hemispheres"]["Left"]
        self.assertEqual(lh_owl["awake_hours"], (9, 2))
        self.assertEqual(lh_owl["daytime_awake"]["pct_below"], 0.0)
        self.assertEqual(lh_owl["night_sleep"]["pct_below"], 100.0)

        # Proposal with midnight-wrapping awake hours
        prop_owl = TimelineProcessor.compute_adbs_threshold_proposal(
            owl_tl, awake_hours=(9, 2), waking_only=True, explicit_window=True
        )
        self.assertGreater(
            prop_owl["hemispheres"]["Left"]["proposed_lower_au"], 800.0
        )

        # 2. Failure / reliability guards (must NOT return reliable=True)
        self.assertFalse(
            TimelineProcessor.estimate_circadian_sleep_window([])["reliable"]
        )
        short_tl = [_make_circadian_lfp_series(n_days=2)]
        est_short = TimelineProcessor.estimate_circadian_sleep_window(short_tl)
        self.assertFalse(est_short["reliable"])
        self.assertIn("Fewer than 3 recorded days", est_short["reason"])

        partial_tl = [
            _make_circadian_lfp_series(n_days=4, skip_hours=set(range(0, 10)))
        ]
        est_partial = TimelineProcessor.estimate_circadian_sleep_window(
            partial_tl
        )
        self.assertFalse(est_partial["reliable"])
        self.assertIn("Incomplete 24h coverage", est_partial["reason"])

        # 18/24 hours covered with a 6-hour contiguous gap -> no NaN/RuntimeWarning
        gap6_tl = [
            _make_circadian_lfp_series(
                n_days=4,
                sleep_start=12,
                sleep_dur=6,
                skip_hours={0, 1, 2, 3, 4, 5},
            )
        ]
        est_gap6 = TimelineProcessor.estimate_circadian_sleep_window(gap6_tl)
        self.assertTrue(est_gap6["reliable"])
        self.assertEqual(est_gap6["sleep_start_hour"], 12)

        # Flat 24h profile (sst == 0)
        flat_tl = [
            _make_circadian_lfp_series(n_days=4, day_lfp=500.0, night_lfp=500.0)
        ]
        flat_tl[0]["LFP"] = [500.0] * len(flat_tl[0]["DateTime"])
        est_flat = TimelineProcessor.estimate_circadian_sleep_window(flat_tl)
        self.assertFalse(est_flat["reliable"])
        self.assertIn("flat 24h profile", est_flat["reason"])

        # Weak drop (< 15%) -> fails contrast gate
        weak_tl = [
            _make_circadian_lfp_series(n_days=4, day_lfp=600.0, night_lfp=570.0)
        ]
        est_weak = TimelineProcessor.estimate_circadian_sleep_window(weak_tl)
        self.assertFalse(est_weak["reliable"])
        self.assertIn("Weak circadian LFP contrast", est_weak["reason"])

        # Constant-IQR with 1 outlier hour -> triggers np.std fallback
        iqr0_tl = [
            _make_circadian_lfp_series(
                n_days=4, day_lfp=500.0, night_lfp=500.0, step_minutes=60
            )
        ]
        iqr0_tl[0]["LFP"] = [
            200.0 if dt_s[11:13] == "03" else 500.0
            for dt_s in iqr0_tl[0]["DateTime"]
        ]
        est_iqr0 = TimelineProcessor.estimate_circadian_sleep_window(iqr0_tl)
        self.assertFalse(est_iqr0["reliable"])

        # Invalid/empty interval filter inside estimate_circadian_sleep_window
        est_iv_empty = TimelineProcessor.estimate_circadian_sleep_window(
            owl_tl,
            allowed_intervals=[
                ("2030-01-01T00:00:00Z", "2030-01-02T00:00:00Z")
            ],
        )
        self.assertFalse(est_iv_empty["reliable"])
        # Fewer than 4 valid LFP samples
        tiny_tl = [
            {
                "Hemisphere": "Left",
                "DateTime": ["2025-06-01T10:00:00Z", "2025-06-01T11:00:00Z"],
                "LFP": [500.0, 510.0],
            }
        ]
        self.assertFalse(
            TimelineProcessor.estimate_circadian_sleep_window(tiny_tl)[
                "reliable"
            ]
        )

        # 3. 30-day stress test across ALL 34 catalog offsets (exact conservation)
        stress_l = _make_circadian_lfp_series(
            n_days=30,
            sleep_start=23,
            sleep_dur=7,
            step_minutes=10,
            hemi="Left",
        )
        stress_raw = {
            "HemisphereLocationDef.Left": {
                "2025-06-01": [
                    {
                        "DateTime": dt_s,
                        "LFP": lv,
                        "AmplitudeInMilliAmps": av,
                    }
                    for dt_s, lv, av in zip(
                        stress_l["DateTime"][:288],
                        stress_l["LFP"][:288],
                        stress_l["Amplitude"][:288],
                    )
                ]
            }
        }
        for code, _ in DISPLAY_TIMEZONE_CATALOG:
            off_m = parse_utc_offset_minutes(code)
            assert off_m is not None
            prep = TimelineProcessor.prepare_lfp_plot_data(
                stress_raw, utc_offset_minutes=off_m
            )
            self.assertEqual(prep[0]["utc_offset_minutes"], off_m)
            r_off = TimelineProcessor.compute_threshold_zone_residency(
                prep, explicit_window=True
            )
            d_24 = r_off["hemispheres"]["Left"]["all_24h"]
            tot_pct = (
                d_24["pct_below"] + d_24["pct_between"] + d_24["pct_above"]
            )
            self.assertAlmostEqual(tot_pct, 100.0, delta=0.25)

    def test_option_a_zero_prescriptive_verbs_across_all_regimes(self):
        """Option A safety contract: zero directional tuning verbs anywhere."""
        banned_phrases = (
            "consider raising",
            "consider lowering",
            "consider narrowing",
            "consider a higher",
            "consider a lower",
        )
        regimes = (
            "closed_loop_adbs",
            "simulated_custom_on_adbs",
            "reprogrammed_closed_loop_adbs",
            "counterfactual_cdbs",
            "mixed_cdbs_adbs",
        )
        cases = (
            {
                "n_samples": 0,
                "pct_above": 0.0,
                "pct_below": 0.0,
                "pct_between": 0.0,
            },
            {
                "n_samples": 20,
                "pct_above": 65.0,
                "pct_below": 10.0,
                "pct_between": 25.0,
            },
            {
                "n_samples": 20,
                "pct_above": 5.0,
                "pct_below": 65.0,
                "pct_between": 30.0,
            },
            {
                "n_samples": 20,
                "pct_above": 5.0,
                "pct_below": 5.0,
                "pct_between": 90.0,
            },
            {
                "n_samples": 20,
                "pct_above": 15.0,
                "pct_below": 20.0,
                "pct_between": 65.0,
            },
        )
        amp_variants = (
            {
                "latch_state": "active_modulation",
                "awake_pct_modulating": 30.0,
                "awake_span_ma": 0.8,
            },
            {
                "latch_state": "ceiling_latch",
                "awake_pct_modulating": 5.0,
                "awake_span_ma": 0.0,
            },
        )
        for reg in regimes:
            for c_aw in cases:
                for amp_c in amp_variants:
                    txt = TimelineProcessor._build_residency_guidance(
                        reg, c_aw, amp_c, awake_hours=(7, 23)
                    )
                    low_t = txt.lower()
                    for bad in banned_phrases:
                        self.assertNotIn(
                            bad, low_t, f"Found {bad!r} in {txt!r}"
                        )

    def test_cross_modality_aggrid_snapshot_zero_phi_and_ui_controls(self):
        """Verify AgGrid cross-modality TZ formatting, Snapshot non-mutation,
        patient isolation, Zero-PHI crash exclusion, Sidebar TZ & Sleep UI."""
        import streamlit as st
        from view import DataView

        # 1. Cross-modality AgGrid display formatter shifts ISO without mutating df
        df_stream = pd.DataFrame(
            [
                {
                    "Recording": 1,
                    "Date Time": "2025-06-02T22:30:00Z",
                    "Channel": "0-2-Left",
                }
            ]
        )
        opts = {"columnDefs": [{"field": "Date Time"}, {"field": "Channel"}]}
        with patch.object(
            st,
            "session_state",
            {KEY_DISPLAY_TZ_OFFSET_MIN: 120, KEY_DISPLAY_TZ_LABEL: "UTC+02:00"},
        ):
            DataView._localize_aggrid_options(df_stream, opts)
            # Underlying canonical UTC cell MUST remain untouched!
            self.assertEqual(
                df_stream.iloc[0]["Date Time"], "2025-06-02T22:30:00Z"
            )
            # Display formatter JSON encodes shifted local time + UTC+02:00!
            fmt_js = str(opts["columnDefs"][0]["valueFormatter"].js_code)
            tip_js = str(opts["columnDefs"][0]["tooltipValueGetter"].js_code)
            self.assertIn("2025-06-03 00:30:00", fmt_js)
            self.assertIn("UTC+02:00", tip_js)

            # display_readonly_dataframe shifts ISO on display copy cleanly
            # while leaving non-ISO strings containing "T" untouched
            df_ro_mix = pd.DataFrame(
                [
                    {
                        "Recording": 1,
                        "Date Time": "2025-06-02T22:30:00Z",
                        "Channel": "Target STN",
                    }
                ]
            )
            seen_ro: list[pd.DataFrame] = []
            with patch.object(
                st,
                "dataframe",
                side_effect=lambda d, **kw: seen_ro.append(d.copy()),
            ):
                DataView.display_readonly_dataframe(df_ro_mix, key="ro_tz_test")
            self.assertEqual(
                seen_ro[0].iloc[0]["Date Time"], "2025-06-03 00:30:00"
            )
            self.assertEqual(seen_ro[0].iloc[0]["Channel"], "Target STN")
            self.assertEqual(
                df_ro_mix.iloc[0]["Date Time"], "2025-06-02T22:30:00Z"
            )

            # aggrid_selection appends _tz<offset> key suffix when tz_off_min != 0
            ag_keys_seen: list[str] = []
            with patch(
                "view.AgGrid",
                side_effect=lambda *a, **kw: (
                    ag_keys_seen.append(str(kw.get("key") or "")),
                    {"selected_rows": []},
                )[1],
            ):
                DataView().aggrid_selection(
                    df_stream, key="tz_ag_key", selection_mode="single"
                )
            self.assertTrue(
                any("_tz120" in k for k in ag_keys_seen), ag_keys_seen
            )

        # 2. Session Snapshot keeps raw JSON UTC (zero double-shift!), keeps
        #    clinician_notes pure (zero round-trip duplication!), while HTML
        #    and live EN/DE/ZH EMR notes include Display TZ, edited Sleep
        #    Schedule, Chronic LFP Residency, and Patient Context Note & Tags
        dm_snap = DataModel()
        raw_bj = _make_raw_trend_json(
            "+08:00", n_days=4, utc_offset_minutes=480
        )
        dm_snap.load_and_process_multi(
            [json.dumps(raw_bj).encode("utf-8")], ["bj_test.json"]
        )
        fake_ss = {
            KEY_DISPLAY_TZ_MODE: "+08:00",
            KEY_DISPLAY_TZ_OFFSET_MIN: 480,
            KEY_DISPLAY_TZ_LABEL: "UTC+08:00",
            KEY_DISPLAY_TZ_SOURCE: "manual",
            KEY_RESIDENCY_AWAKE_HOURS: (6, 23),
            KEY_RESIDENCY_SLEEP_SOURCE: "lfp_fit",
            KEY_PATIENT_CLINICAL_TAGS: ["Comfortable / Well-Controlled"],
            KEY_PATIENT_CLINICAL_NOTE: "Felt steady after travel to Beijing.",
            "export_report_clinician_notes": "Baseline clinic review.",
        }
        lfp_bj_pts = dm_snap.get_data("LFP Timeline", utc_offset_minutes=480)
        pkt = ClinicalReportExporter.capture_detached_export_packet(
            model=dm_snap,
            export_context={
                "selected_data": ["LFP Timeline"],
                "display_tz_label": "UTC+08:00",
                "precomputed_plot_data": {
                    "LFP Timeline": {"lfp_log_plot_data": lfp_bj_pts}
                },
            },
            session_state_mapping=fake_ss,
        )
        # Pure clinician_notes must NOT have patient context baked into it
        self.assertEqual(pkt["clinician_notes"], "Baseline clinic review.")
        self.assertNotIn("Felt steady after travel", pkt["clinician_notes"])
        badges = ClinicalReportExporter.build_section_readonly_config_badges(
            "LFP Timeline", pkt["export_context"]
        )
        self.assertIn(("Display Time Zone", "UTC+08:00"), badges)

        snap_bytes = ClinicalReportExporter.build_snapshot_export_bytes(
            model=dm_snap,
            export_context=pkt["export_context"],
            ui_state=pkt["ui_state"],
            clinician_notes=pkt["clinician_notes"],
        )
        snap_obj = json.loads(snap_bytes.decode("utf-8"))
        # Pruned dataset timestamps MUST stay canonical UTC (...Z)!
        pruned_logs = snap_obj["pruned_dataset"]["DiagnosticData"][
            "LFPTrendLogs"
        ]["HemisphereLocationDef.Left"]
        first_rec_dt = next(iter(pruned_logs.values()))[0]["DateTime"]
        self.assertTrue(first_rec_dt.endswith("Z"))
        self.assertEqual(snap_obj["ui_state"][KEY_DISPLAY_TZ_MODE], "+08:00")
        self.assertEqual(
            snap_obj["ui_state"][KEY_PATIENT_CLINICAL_NOTE],
            "Felt steady after travel to Beijing.",
        )
        self.assertEqual(
            snap_obj["_dbs_app_snapshot_meta"]["clinician_notes"],
            "Baseline clinic review.",
        )

        # HTML report + EN/DE/ZH EMR notes include Chronic LFP Residency
        # (from live "LFP Timeline" dict key), edited awake_hours (6, 23),
        # and Patient Clinical Context WITHOUT round-trip duplication!
        html_rep = ClinicalReportExporter.generate_readonly_html_report(
            model=dm_snap,
            export_context=pkt["export_context"],
            clinician_notes=pkt["clinician_notes"],
            ui_state=pkt["ui_state"],
            captured_figures=[],
        ).decode("utf-8")
        self.assertEqual(
            html_rep.count("Felt steady after travel to Beijing."),
            2,  # once in Notes banner + once in EMR card
        )
        expected_tag_by_lang = {
            "EN": "Comfortable / Well-Controlled",
            "DE": "Beschwerdefrei / Gut eingestellt",
            "ZH": "舒适 / 症状控制良好",
        }
        for emr_lang in ("EN", "DE", "ZH"):
            emr_txt = ClinicalReportExporter.generate_emr_clinical_note(
                model=dm_snap,
                export_context=pkt["export_context"],
                clinician_notes=pkt["clinician_notes"],
                ui_state=pkt["ui_state"],
                lang=emr_lang,
            )
            self.assertEqual(
                emr_txt.count("Felt steady after travel to Beijing."), 1
            )
            self.assertIn(expected_tag_by_lang[emr_lang], emr_txt)
            # Live precomp["LFP Timeline"]["lfp_log_plot_data"] MUST render!
            self.assertIn("a.u.", emr_txt)
        from processor import DataProcessor as _DP

        en_emr_bundle = _DP.generate_clinical_emr_note_summary(
            model=dm_snap,
            export_context=pkt["export_context"],
            clinician_notes=pkt["clinician_notes"],
            ui_state=pkt["ui_state"],
        )
        en_emr_txt = en_emr_bundle["emr_plain_text"]
        self.assertEqual(
            en_emr_txt.count("Felt steady after travel to Beijing."), 1
        )
        self.assertIn("4. CHRONIC LFP TIMELINE", en_emr_txt)

        # Helper branch coverage for config helpers
        self.assertEqual(parse_awake_hours_pair((10, 10)), (8, 22))
        self.assertEqual(parse_awake_hours_pair(("bad", 22)), (8, 22))
        self.assertEqual(parse_awake_hours_pair([7, 23]), (7, 23))
        self.assertIsNone(resolve_precomputed_lfp_plot_data(None))
        self.assertIsNone(
            resolve_precomputed_lfp_plot_data({"LFP Timeline": "invalid"})
        )
        self.assertIsNone(
            resolve_precomputed_lfp_plot_data(
                {"LFP Timeline": {"lfp_log_plot_data": []}}
            )
        )
        self.assertIsNotNone(
            resolve_precomputed_lfp_plot_data({"lfp_timeline": lfp_bj_pts})
        )
        self.assertEqual(combine_clinician_and_patient_context_notes(""), "")
        self.assertEqual(
            combine_clinician_and_patient_context_notes("", ["TagA"], ""),
            "Status: TagA",
        )
        self.assertEqual(
            combine_clinician_and_patient_context_notes("", [], "Only note"),
            "Only note",
        )
        already_c = combine_clinician_and_patient_context_notes(
            "Base\nStatus: TagA — Note", ["TagA"], "Note"
        )
        self.assertEqual(already_c, "Base\nStatus: TagA — Note")

        # 3. Patient switch eviction (canonical + scoped widget keys) + Zero-PHI
        rec_state = dict(fake_ss)
        rec_state["slp_test_wake_hour"] = 6
        rec_state["slp_test_bedtime_hour"] = 23
        rec_state["lfp_adbs_res_patient_ctx_note"] = "Patient A private note"
        rec_state["lfp_adbs_res_patient_ctx_tags"] = ["Tremor / OFF Symptoms"]
        rec_state["_aggrid_prev_tz_stream"] = 480
        store = SessionStateStore(rec_state)
        store.sync_dataset_fingerprint(("patient_A",))
        rec_state.update(fake_ss)
        rec_state["slp_test_wake_hour"] = 6
        rec_state["lfp_adbs_res_patient_ctx_note"] = "Patient A private note"
        rec_state["_aggrid_prev_tz_stream"] = 480
        store.sync_dataset_fingerprint(("patient_B",))
        for k_ev in (
            KEY_DISPLAY_TZ_MODE,
            KEY_DISPLAY_TZ_OFFSET_MIN,
            KEY_RESIDENCY_AWAKE_HOURS,
            KEY_PATIENT_CLINICAL_NOTE,
            KEY_PATIENT_CLINICAL_TAGS,
            "slp_test_wake_hour",
            "lfp_adbs_res_patient_ctx_note",
            "_aggrid_prev_tz_stream",
        ):
            self.assertNotIn(k_ev, rec_state)

        crash_ss = dict(fake_ss)
        recorder = FlightRecorder(crash_ss)
        live_snap = recorder.build_client_live_snapshot(dm_snap)
        self.assertNotIn("Felt steady after travel", json.dumps(live_snap))
        crash_rep = build_zero_phi_crash_report(
            RuntimeError("synthetic_test_err"),
            panel="LFP Timeline",
            scope="panel",
            model=dm_snap,
            recorder=recorder,
        )
        self.assertNotIn("Felt steady after travel", json.dumps(crash_rep))

        # 4. Sidebar Display Time Zone widget + fallback_utc + Card 1 local date
        dv = DataView()
        for dev_off_val, init_min, exp_src in (
            ("+02:00", 120, "device"),
            ("XXProgrammerUtcOffsetXX", 0, "fallback_utc"),
        ):
            sb_ss: dict = {KEY_DISPLAY_TZ_OFFSET_MIN: init_min}
            with patch.object(st, "session_state", sb_ss):
                dv.display_info_sidebar(
                    {"First Name": "Anon", "Last Name": "Case"},
                    {"Programmer UTC Offset": dev_off_val},
                    {},
                    {},
                    clinical_summary={
                        "patient": {
                            "full_name": "Anon Case",
                            "n_uploaded_files": 1,
                            "date_range_short": "2025-06-01 23:30",
                            "session_date_raw": "2025-06-01T23:30:00Z",
                        },
                        "hardware": {"programmer_utc": dev_off_val},
                    },
                )
                self.assertEqual(sb_ss[KEY_DISPLAY_TZ_SOURCE], exp_src)

        # 5. Sleep Schedule popover callbacks + degenerate awake_hours fallback
        #    + scoped Clinical Context Note sync callbacks + controller shift
        with patch.object(
            st, "session_state", {KEY_RESIDENCY_AWAKE_HOURS: (10, 10)}
        ):
            self.assertEqual(dv._resolve_active_awake_hours(), (8, 22))

        ctx_ss: dict = {}
        ctx_cbs: dict = {}

        def _cap_pills(*args, **kwargs):
            if kwargs.get("key") and kwargs.get("on_change"):
                ctx_cbs[kwargs["key"]] = kwargs["on_change"]
            return ctx_ss.get(kwargs.get("key"), [])

        def _cap_ta(*args, **kwargs):
            if kwargs.get("key") and kwargs.get("on_change"):
                ctx_cbs[kwargs["key"]] = kwargs["on_change"]
            return ctx_ss.get(kwargs.get("key"), "")

        with (
            patch.object(st, "session_state", ctx_ss),
            patch.object(st, "pills", side_effect=_cap_pills),
            patch.object(st, "text_area", side_effect=_cap_ta),
        ):
            dv._render_patient_clinical_context_note(key_prefix="ctx_a")
            dv._render_patient_clinical_context_note(key_prefix="ctx_b")
            ctx_ss["ctx_a_patient_ctx_tags"] = ["Dyskinesia Reported"]
            ctx_ss["ctx_a_patient_ctx_note"] = "Mild peak-dose dyskinesia"
            ctx_cbs["ctx_a_patient_ctx_tags"]()
            ctx_cbs["ctx_a_patient_ctx_note"]()
            self.assertEqual(
                ctx_ss[KEY_PATIENT_CLINICAL_TAGS], ["Dyskinesia Reported"]
            )
            self.assertEqual(
                ctx_ss[KEY_PATIENT_CLINICAL_NOTE], "Mild peak-dose dyskinesia"
            )

        # Controller LFP Timeline panel shifts selected_events when tz_off != 0
        from unittest.mock import MagicMock

        from controller import DataController

        ctrl_ss: dict = {KEY_DISPLAY_TZ_OFFSET_MIN: 120}
        ctrl_model = MagicMock()
        ctrl_model.json_data = {}
        ctrl_model.is_snapshot_mode = False
        ctrl_model.get_lfp_threshold_in_active_group.return_value = None
        ctrl_model.get_lfp_log_dates.return_value = []
        ctrl_model.get_data.return_value = [
            _make_circadian_lfp_series(n_days=2)
        ]
        ctrl_model.get_event_log_dates.return_value = [
            {"DateTime": "2025-06-01T10:00:00Z", "EventName": "Medication"}
        ]
        ctrl_view = MagicMock()
        ctrl_view.display_date_filter.return_value = []
        ctrl_view.display_outlier_removal.return_value = None
        ctrl_view.display_table_filter.return_value = pd.DataFrame(
            [{"DateTime": "2025-06-01T10:00:00Z", "EventName": "Medication"}]
        )
        ctrl_view.display_lfp_subplots_toggle.return_value = True
        ctrl_view.display_lfp_rolling_trend_toggle.return_value = False
        ctrl_view.display_timeline_navigation_controls.return_value = {
            "mode": "compare",
            "session_a": {"label": "Ep 1"},
            "session_b": {"label": "Ep 2"},
        }
        with (
            patch.object(st, "session_state", ctrl_ss),
            patch("controller.st.session_state", ctrl_ss),
        ):
            dc = DataController(model=ctrl_model, view=ctrl_view)
            dc._handle_lfp_timeline_data(
                "LFP Timeline", ("fp_tz",), SessionStateStore(ctrl_ss)
            )
            disp_evs_arg = (
                ctrl_view.display_side_by_side_episodes.call_args.kwargs.get(
                    "selected_events"
                )
            )
            self.assertIsInstance(disp_evs_arg, pd.DataFrame)
            self.assertEqual(
                disp_evs_arg.iloc[0]["DateTime"], "2025-06-01T12:00:00"
            )

        good_tl = [
            _make_circadian_lfp_series(n_days=5, sleep_start=23, sleep_dur=7)
        ]
        flat_tl = [_make_circadian_lfp_series(n_days=2)]
        for tl_in, exp_ok in ((good_tl, True), (flat_tl, False)):
            slp_ss: dict = {}
            cb_map: dict = {}
            orig_btn = st.button

            def _cap_btn(*args, _cb=cb_map, _orig=orig_btn, **kwargs):
                if kwargs.get("key") and kwargs.get("on_click"):
                    _cb[kwargs["key"]] = kwargs["on_click"]
                return _orig(*args, **kwargs)

            def _mock_sb(*args, _ss=slp_ss, **kwargs):
                opts_sb = list(kwargs.get("options") or [])
                k_sb = kwargs.get("key")
                val_sb = _ss.get(k_sb, opts_sb[0] if opts_sb else None)
                fmt_fn = kwargs.get("format_func")
                if callable(fmt_fn) and opts_sb:
                    _ = fmt_fn(val_sb)
                return val_sb

            with (
                patch.object(st, "session_state", slp_ss),
                patch.object(st, "button", side_effect=_cap_btn),
                patch.object(st, "selectbox", side_effect=_mock_sb),
            ):
                dv._render_sleep_schedule_popover(tl_in, key="slp_test")
                cb_map["slp_test_est_sleep_btn"]()
                self.assertEqual(slp_ss["_slp_test_sleep_fit_ok"], exp_ok)
                # Re-render with feedback message present
                dv._render_sleep_schedule_popover(tl_in, key="slp_test")
                # Reset button callback
                cb_map["slp_test_rst_sleep_btn"]()
                self.assertEqual(slp_ss[KEY_RESIDENCY_AWAKE_HOURS], (8, 22))
                # Same Wake == Bedtime guard
                slp_ss["slp_test_wake_hour"] = 10
                slp_ss["slp_test_bedtime_hour"] = 10
                eff_pair = dv._render_sleep_schedule_popover(
                    tl_in, key="slp_test"
                )
                self.assertEqual(eff_pair, (10, 0))
                # Manual distinct hour change branch
                slp_ss["slp_test_wake_hour"] = 7
                slp_ss["slp_test_bedtime_hour"] = 23
                slp_ss[KEY_RESIDENCY_SLEEP_SOURCE] = "default"
                eff_pair2 = dv._render_sleep_schedule_popover(
                    tl_in, key="slp_test"
                )
                self.assertEqual(eff_pair2, (7, 23))
                self.assertEqual(slp_ss[KEY_RESIDENCY_SLEEP_SOURCE], "manual")

        # 6. Regression suite for Santa audit findings:
        #    (a) Controller.run() manual TZ override applies BEFORE sidebar!
        ctrl_tz_ss: dict = {KEY_DISPLAY_TZ_MODE: "-05:00"}
        tz_seen_in_sb: list[tuple] = []
        m_tz = MagicMock(spec=DataModel)
        m_tz.device_utc_offset_raw = "+02:00"
        m_tz.patient_info = {}
        m_tz.dev_info = {}
        m_tz.akku_info = {}
        m_tz.lead_config_info = {}
        m_tz.loaded_file_names = ["visit.json"]
        m_tz.data_summary = []
        m_tz.is_snapshot_mode = False
        m_tz.json_data = {}
        m_tz.session_integrity_report = {}
        m_tz.get_clinical_triage_alerts.return_value = {}
        v_tz = MagicMock(spec=DataView)
        fake_f = MagicMock()
        fake_f.name = "visit.json"
        fake_f.getvalue.return_value = b"{}"
        v_tz.get_uploaded_file.return_value = [fake_f]
        v_tz.display_data_selection.return_value = []
        v_tz.display_loading_banner.return_value = MagicMock()
        v_tz.display_info_sidebar.side_effect = lambda *a, **kw: (
            tz_seen_in_sb.append(
                (
                    ctrl_tz_ss.get(KEY_DISPLAY_TZ_OFFSET_MIN),
                    ctrl_tz_ss.get(KEY_DISPLAY_TZ_LABEL),
                    ctrl_tz_ss.get(KEY_DISPLAY_TZ_SOURCE),
                )
            )
        )
        with (
            patch.object(st, "session_state", ctrl_tz_ss),
            patch("controller.st.session_state", ctrl_tz_ss),
        ):
            dc_tz = DataController(model=m_tz, view=v_tz, isolate_errors=False)
            # Run 1 (new patient): evicts stale TZ mode -> Auto (+02:00 device)
            dc_tz.run()
            # Run 2 (same patient rerun after manual override): -> -05:00 manual
            ctrl_tz_ss[KEY_DISPLAY_TZ_MODE] = "-05:00"
            dc_tz.run()
        self.assertEqual(
            tz_seen_in_sb,
            [(120, "UTC+02:00", "device"), (-300, "UTC-05:00", "manual")],
        )

        #    (b) Cross-modality TZ: tab tooltips (incl. explicit non-UTC),
        #        _format_iso_timestamp_display datetime/non-str, multi-file &
        #        empty-date single-file Card 1, Impedance pre-labeled selector &
        #        Tab 3 longitudinal trajectory shift
        self.assertEqual(
            DataView._format_iso_timestamp_display(
                datetime(2025, 6, 1, 23, 30), utc_offset_minutes=120
            ),
            "2025-06-02 01:30:00",
        )
        self.assertEqual(
            DataView._format_iso_timestamp_display(
                12345, utc_offset_minutes=120
            ),
            "12345",
        )
        with patch.object(
            st, "session_state", {KEY_DISPLAY_TZ_OFFSET_MIN: 120}
        ):
            self.assertEqual(
                DataView._extract_clean_datetime_from_key(
                    "2025-06-01T23:30:00Z|0-2-Left"
                ),
                "2025-06-02 01:30:00",
            )
            self.assertEqual(
                DataView._extract_clean_datetime_from_key(
                    "2025-05-01T23:30:00-05:00 | Left"
                ),
                "2025-05-02 06:30:00",
            )
        with patch.object(st, "session_state", {KEY_DISPLAY_TZ_OFFSET_MIN: 0}):
            self.assertEqual(
                DataView._extract_clean_datetime_from_key(
                    "2025-05-01T23:30:00-05:00 | Left"
                ),
                "2025-05-02 04:30:00",
            )
        for raw_dates_in, exp_tok in (
            (
                ["2025-06-01T23:30:00Z", "2025-06-05T23:30:00Z"],
                "2025-06-02 → 2025-06-06",
            ),
            (
                ["2025-06-01T23:30:00Z", "2025-06-01T23:45:00Z"],
                "2025-06-02 (UTC+02:00)",
            ),
            ([""], "2025-06-01"),
        ):
            mf_ss = {
                KEY_DISPLAY_TZ_OFFSET_MIN: 120,
                KEY_DISPLAY_TZ_LABEL: "UTC+02:00",
            }
            md_seen: list[str] = []
            with (
                patch.object(st, "session_state", mf_ss),
                patch.object(
                    st,
                    "markdown",
                    side_effect=lambda s, _m=md_seen, **kw: _m.append(str(s)),
                ),
            ):
                dv.display_info_sidebar(
                    {"First Name": "A", "Last Name": "B"},
                    {"Programmer UTC Offset": "+02:00"},
                    {},
                    {},
                    clinical_summary={
                        "patient": {
                            "full_name": "A B",
                            "n_uploaded_files": 2,
                            "date_range_short": "2025-06-01",
                            "session_dates_raw": raw_dates_in,
                        },
                        "hardware": {"programmer_utc": "+02:00"},
                    },
                )
            self.assertTrue(any(exp_tok in m for m in md_seen), exp_tok)

        fb_sum = DataView._build_fallback_sidebar_summary(
            {}, {"Device Date Time": "2025-06-01T12:00:00+02:00"}, {}, {}
        )
        self.assertEqual(
            fb_sum["patient"]["session_date_raw"], "2025-06-01T12:00:00+02:00"
        )
        self.assertEqual(
            fb_sum["patient"]["date_range_short"], "2025-06-01 10:00"
        )
        fb_plain = DataView._build_fallback_sidebar_summary(
            {}, {"Device Date Time": "2025-06-01"}, {}, {}
        )
        self.assertEqual(fb_plain["patient"]["date_range_short"], "2025-06-01")

        #    Single-file Card 1 with missing raw date stays "Single Session"
        sf_empty_ss = {
            KEY_DISPLAY_TZ_OFFSET_MIN: 120,
            KEY_DISPLAY_TZ_LABEL: "UTC+02:00",
        }
        sf_md: list[str] = []
        with (
            patch.object(st, "session_state", sf_empty_ss),
            patch.object(
                st,
                "markdown",
                side_effect=lambda s, **kw: sf_md.append(str(s)),
            ),
        ):
            dv.display_info_sidebar(
                {"First Name": "A", "Last Name": "B"},
                {},
                {},
                {},
                clinical_summary={
                    "patient": {
                        "full_name": "A B",
                        "n_uploaded_files": 1,
                        "date_range_short": "Single Session",
                        "session_date_raw": "",
                    },
                    "hardware": {},
                },
            )
        self.assertFalse(any("Single Session (UTC+02:00)" in m for m in sf_md))

        #    Impedance heatmap: BOTH pre-populated "label" AND fallback label +
        #    Tab 3 longitudinal_rows shift under +02:00!
        imp_ss = {KEY_DISPLAY_TZ_OFFSET_MIN: 120}
        imp_opts_seen: list[list[str]] = []
        imp_df_seen: list[pd.DataFrame] = []
        with (
            patch.object(st, "session_state", imp_ss),
            patch.object(
                st,
                "selectbox",
                side_effect=lambda *a, **kw: (
                    imp_opts_seen.append(list(kw.get("options") or [])),
                    (kw.get("options") or [""])[-1],
                )[1],
            ),
            patch.object(
                st,
                "dataframe",
                side_effect=lambda d, **kw: imp_df_seen.append(d.copy()),
            ),
        ):
            dv.display_impedance_matrix_heatmaps(
                {
                    "visits": [
                        {
                            "visit_idx": 1,
                            "label": (
                                "Visit #1: 2025-06-01 23:30:00Z (v1.json) "
                                "— Nominal"
                            ),
                            "SessionDate": "2025-06-01T23:30:00Z",
                            "TestCurrentMA": 1.0,
                            "matrix_data": {
                                "Left_Monopolar": pd.DataFrame(
                                    [[1000.0]], index=["0"], columns=["Case"]
                                )
                            },
                        },
                        {
                            "visit_idx": 2,
                            "SessionDate": "2025-06-02T23:30:00Z",
                            "TestCurrentMA": 1.0,
                            "matrix_data": {
                                "Left_Monopolar": pd.DataFrame(
                                    [[1050.0]], index=["0"], columns=["Case"]
                                )
                            },
                        },
                    ],
                    "longitudinal_rows": [
                        {
                            "Visit": "Visit #1",
                            "Session Date": "2025-06-01 23:30:00Z",
                            "Source File": "v1.json",
                            "Hemisphere": "Left",
                            "Contact": "0",
                            "Impedance (Ω)": 1000.0,
                            "Status": "Nominal",
                            "Test Current (mA)": 1.0,
                        },
                        {
                            "Visit": "Visit #2",
                            "Session Date": "2025-06-02 23:30:00Z",
                            "Source File": "v2.json",
                            "Hemisphere": "Left",
                            "Contact": "0",
                            "Impedance (Ω)": 1050.0,
                            "Status": "Nominal",
                            "Test Current (mA)": 1.0,
                        },
                    ],
                }
            )
        self.assertTrue(
            any("2025-06-02 01:30" in o for opts in imp_opts_seen for o in opts)
        )
        self.assertTrue(
            any("2025-06-03 01:30" in o for opts in imp_opts_seen for o in opts)
        )
        self.assertTrue(
            any(
                "Session Date" in d.columns
                and "2025-06-02 01:30:00" in set(d["Session Date"].astype(str))
                for d in imp_df_seen
            )
        )

        #    (c) Real Unconfigured Open-Loop cDBS card sign/denominator check:
        #        Day=1000, Night=400 MUST show "-60.0% vs. Day" (NEVER +150%!)
        res_uc_real = TimelineProcessor.compute_threshold_zone_residency(
            [
                {
                    "Hemisphere": "Left",
                    "DateTime": [datetime(2025, 6, 1, h, 0) for h in range(24)],
                    "LFP": [
                        1000.0 if 8 <= h < 22 else 400.0 for h in range(24)
                    ],
                    "Amplitude": [2.0] * 24,
                    "AdaptiveModeSequence": [False] * 24,
                }
            ],
            awake_hours=(8, 22),
            explicit_window=True,
        )
        uc_html_real = dv._build_unconfigured_cdbs_residency_html(
            res_uc_real["hemispheres"], res_uc_real["hemispheres"]
        )
        self.assertIn("-60.0% vs. Day", uc_html_real)
        self.assertNotIn("+150.0%", uc_html_real)

        #    Night-only unconfigured card (day_median=None) shows Night Median
        uc_night_only_html = dv._build_unconfigured_cdbs_residency_html(
            {
                "Left": {
                    "lower_threshold": 40.0,
                    "upper_threshold": 80.0,
                    "daytime_awake": {"n_samples": 0},
                    "all_24h": {"n_samples": 4},
                    "night_sleep": {"n_samples": 4},
                    "day_night_modulation": {
                        "day_median": None,
                        "night_median": 400.0,
                        "pct_delta": None,
                    },
                }
            },
            {},
        )
        self.assertIn("Night Median: 400.0 a.u.", uc_night_only_html)

        #    Equal-hour residency normalization keeps awake_hours consistent
        res_eq = TimelineProcessor.compute_threshold_zone_residency(
            [
                {
                    "Hemisphere": "Left",
                    "DateTime": [datetime(2025, 6, 1, h, 0) for h in range(24)],
                    "LFP": [1000.0] * 24,
                    "Amplitude": [2.0] * 24,
                }
            ],
            awake_hours=(10, 10),
        )
        self.assertEqual(res_eq["hemispheres"]["Left"]["awake_hours"], (8, 22))

        #    All _DIST_TUNING_NOTES are strictly neutral (Option A)
        for note_txt in dv._DIST_TUNING_NOTES.values():
            low_n = note_txt.lower()
            for bad_v in (
                "lower threshold",
                "verify ",
                "review ",
                "check ",
                "evaluate ",
                "consider ",
            ):
                self.assertNotIn(bad_v, low_n, note_txt)

        #    (c) Degenerate _build_awake_hour_mask(8, 8) + custom awake_hours in
        #        _compute_day_night_modulation (normal + night-shift wrap) +
        #        zero/weak drop reason without "-0.0%" + Sleep Fit TZ invalidation
        hrs_24 = np.arange(24)
        mask_deg = TimelineProcessor._build_awake_hour_mask(hrs_24, 8, 8)
        self.assertEqual(int(np.sum(mask_deg)), 14)
        dts_24 = [datetime(2025, 6, 1, h, 0) for h in range(24)]
        lfp_ns = [1000.0 if (h >= 20 or h < 10) else 400.0 for h in range(24)]
        dn_shift = TimelineProcessor._compute_day_night_modulation(
            dts_24, lfp_ns, awake_hours=(20, 10)
        )
        self.assertEqual(dn_shift["day_hours"], (20, 10))
        self.assertEqual(dn_shift["day_median"], 1000.0)
        self.assertEqual(dn_shift["night_median"], 400.0)
        self.assertEqual(dn_shift["pct_delta"], 150.0)

        #    Weak drop: slight 5% dip vs 0% dip (never "-0.0% drop")
        weak_dip = _make_circadian_lfp_series(
            n_days=4, day_lfp=1000.0, night_lfp=950.0
        )
        est_weak5 = TimelineProcessor.estimate_circadian_sleep_window(
            [weak_dip]
        )
        self.assertFalse(est_weak5["reliable"])
        self.assertIn("-5.0% drop", est_weak5["reason"])
        inv_sig = _make_circadian_lfp_series(
            n_days=4, day_lfp=999.9, night_lfp=1000.0
        )
        est_inv_z = TimelineProcessor.estimate_circadian_sleep_window([inv_sig])
        self.assertFalse(est_inv_z["reliable"])
        self.assertNotIn("-0.0% drop", est_inv_z["reason"])

        #    Sleep fit message invalidated automatically when Display TZ changes
        tz_chg_ss = {
            KEY_DISPLAY_TZ_LABEL: "UTC-05:00",
            "_tz_inv_sleep_fit_msg": "Old UTC+02:00 fit",
            "_tz_inv_sleep_fit_ok": True,
            "_tz_inv_sleep_fit_tz": "UTC+02:00",
        }
        with (
            patch.object(st, "session_state", tz_chg_ss),
            patch.object(
                st,
                "selectbox",
                side_effect=lambda *a, **kw: tz_chg_ss.get(kw.get("key"), 8),
            ),
        ):
            dv._render_sleep_schedule_popover(good_tl, key="tz_inv")
        self.assertNotIn("_tz_inv_sleep_fit_msg", tz_chg_ss)

        #    Unconfigured cDBS episode preserves custom Threshold Source when
        #    Sleep Schedule changes
        uncfg_tl = [
            {
                "Hemisphere": "Left",
                "DateTime": [
                    datetime(2025, 6, 1 + d, h, 0)
                    for d in range(2)
                    for h in range(24)
                ],
                "LFP": [
                    1000.0 if 8 <= h < 22 else 400.0
                    for _ in range(2)
                    for h in range(24)
                ],
                "Amplitude": [2.0] * 48,
                "AdaptiveModeSequence": [False] * 48,
            }
        ]
        uc_ss: dict = {
            KEY_RESIDENCY_AWAKE_HOURS: (8, 22),
            "uc_res_thr_src_mode": "Custom (a.u.)",
            "uc_res_up_Left": 888.0,
            "uc_res_lo_Left": 333.0,
        }
        with (
            patch.object(st, "session_state", uc_ss),
            patch.object(
                st,
                "segmented_control",
                side_effect=lambda *a, **kw: uc_ss.get(
                    kw.get("key"),
                    kw.get("default") or (kw.get("options") or [None])[0],
                ),
            ),
            patch.object(
                st,
                "selectbox",
                side_effect=lambda *a, **kw: uc_ss.get(kw.get("key"), 8),
            ),
        ):
            dv.display_adbs_threshold_residency_panel(uncfg_tl, key="uc_res")
            uc_ss[KEY_RESIDENCY_AWAKE_HOURS] = (6, 20)
            uc_ss["uc_res_wake_hour"] = 6
            uc_ss["uc_res_bedtime_hour"] = 20
            dv.display_adbs_threshold_residency_panel(uncfg_tl, key="uc_res")
        self.assertEqual(uc_ss["uc_res_thr_src_mode"], "Custom Reference")
        self.assertEqual(uc_ss["uc_res_up_Left"], 888.0)


class TestDataSummaryCrossModalityAndGapFixContracts(unittest.TestCase):
    """Contracts for Data Summary invariance, empty modalities, ON-state TW,
    6-8h sleep fit + L5 nadir, and per-subplot collapsed gap dashlines."""

    def test_cross_modality_invariance_and_empty_invalid_modalities(
        self,
    ) -> None:
        """Data Summary stays consistent across modality add/stack/remove and
        gracefully reports empty, missing, or invalid modalities."""
        from pathlib import Path
        from types import SimpleNamespace
        from core.config import (
            append_note_to_clinician_notes,
            compute_text_digest,
            format_streaming_summary_lines,
            normalize_bedside_tw_entries,
            resolve_summary_lfp_plot_data,
            resolve_summary_timezone_info,
            summarize_model_events_and_modalities,
        )
        from core.session_store import (
            KEY_DATA_SUMMARY_DRAFT_BASE_HASH,
            KEY_DATA_SUMMARY_DRAFT_ENABLED,
            KEY_DATA_SUMMARY_DRAFT_LANG,
            KEY_DATA_SUMMARY_DRAFT_TEXT,
            KEY_STREAMING_CLINICAL_FINDINGS,
            KEY_STREAMING_TITRATION_CACHE,
        )
        from processor import DataProcessor as _DP

        # 1. Pure helper edge cases: append_note_to_clinician_notes & digest
        self.assertEqual(append_note_to_clinician_notes("", ""), "")
        self.assertEqual(append_note_to_clinician_notes("", "Line A"), "Line A")
        self.assertEqual(append_note_to_clinician_notes("Line A", ""), "Line A")
        self.assertEqual(
            append_note_to_clinician_notes("Line A", "Line A"), "Line A"
        )
        self.assertEqual(
            append_note_to_clinician_notes("Line A", "Line B"),
            "Line A\nLine B",
        )
        self.assertEqual(len(compute_text_digest("abc")), 16)

        # 2. Deduplicating stacked OFF-state MCR _tw_table_ rows
        self.assertEqual(normalize_bedside_tw_entries(None), {})
        stacked_tw = {
            123: "non_str_key",
            "other_key": [1],
            "BrainSense Survey_mcr_tw_table_Left": [
                "not_a_dict",
                {"Contact": "1A", "Effect_mA": True, "SE_mA": 3.0},
                {
                    "Contact": "1A",
                    "Effect_mA": 1.2,
                    "SE_mA": 3.0,
                    "SE_Type": "",
                },
                {"Contact": "0", "Effect_mA": 0.0, "SE_mA": 0.0},
            ],
            "Indefinite Streaming_mcr_tw_table_Left": [
                {
                    "Contact": "1a",
                    "Effect_mA": 1.4,
                    "SE_mA": 3.4,
                    "SE_Type": "Dysarthria / Speech",
                },
            ],
            "BrainSense Survey_mcr_tw_table_Right": [
                {
                    "Contact": "2B",
                    "Effect_mA": 1.0,
                    "SE_mA": 2.8,
                    "SE_Type": "Capsular / Motor Contraction",
                },
            ],
            "custom_tw_table_Custom": [
                {"Contact": "", "Effect_mA": 1.5, "SE_mA": 3.5},
            ],
        }
        norm_tw = normalize_bedside_tw_entries(stacked_tw)
        self.assertEqual(len(norm_tw["Left"]), 1)
        self.assertAlmostEqual(norm_tw["Left"][0]["Effect_mA"], 1.4)
        self.assertEqual(norm_tw["Left"][0]["SE_Type"], "Dysarthria / Speech")
        self.assertIn("Right", norm_tw)
        self.assertIn("custom_tw_table_Custom", norm_tw)

        # 3. Streaming summary line formatting across partial/edge/DE/ZH cases
        self.assertEqual(
            format_streaming_summary_lines({}, owner_matches=False), []
        )
        stream_ui = {
            KEY_STREAMING_TITRATION_CACHE: {
                "bad": "not_a_dict",
                "missing_bounds": {"baseline_ma": None, "max_tested_ma": 3.0},
                "Left Hemisphere": {
                    "baseline_ma": 0.0,
                    "max_tested_ma": 3.5,
                    "foi_hz": 18.6,
                    "peak_supp_pct": 62.5,
                    "peak_ma": 3.0,
                    "i_min_ma": 1.5,
                    "i_max_ma": 3.0,
                },
                "Right Minimal": {
                    "baseline_ma": 0.5,
                    "max_tested_ma": 2.5,
                    "foi_hz": None,
                    "peak_supp_pct": None,
                    "i_min_ma": None,
                },
            },
            KEY_STREAMING_CLINICAL_FINDINGS: {
                "bad": "not_a_dict",
                "empty_row": {"med_state": "ON Medication"},
                "Left 0-2": {
                    "med_state": "ON Medication",
                    "effect_ma": 1.6,
                    "se_ma": 3.2,
                    "se_type": "Dysarthria / Speech",
                    "note": "Rigidity improved",
                },
                "Right EffOnly": {
                    "med_state": "",
                    "effect_ma": 1.4,
                    "se_ma": None,
                    "se_type": "",
                    "note": "",
                },
                "Right SEOnly": {
                    "med_state": "OFF Medication",
                    "effect_ma": None,
                    "se_ma": 3.6,
                    "se_type": "Paresthesia (Transient/Persistent)",
                    "note": "",
                },
            },
        }
        en_slines = format_streaming_summary_lines(
            stream_ui, owner_matches=True, lang="EN"
        )
        self.assertTrue(
            any(
                "Titration Sweep" in s and "FOI 18.6 Hz" in s for s in en_slines
            )
        )
        self.assertTrue(
            any(
                "TW 1.6 mA" in s and "Rigidity improved" in s for s in en_slines
            )
        )
        self.assertTrue(any("Eff 1.4 mA" in s for s in en_slines))
        self.assertTrue(any("SE 3.6 mA" in s for s in en_slines))
        de_slines = format_streaming_summary_lines(
            stream_ui,
            owner_matches=True,
            lang="DE",
            tr_fn=lambda s: f"DE:{s}",
        )
        self.assertTrue(any("Titrationsverlauf" in s for s in de_slines))
        self.assertTrue(any("DE:ON Medication" in s for s in de_slines))

        # 4. Timezone & lazy LFP/event/modality fallback helpers on stub/broken models
        self.assertEqual(
            resolve_summary_timezone_info(
                None,
                export_context={"display_tz_offset_min": 120},
            ),
            (120, "UTC+02:00"),
        )
        self.assertEqual(
            resolve_summary_timezone_info(
                None,
                ui_state={
                    "_dbs_display_tz_offset_min": -300,
                    "_dbs_display_tz_label": "UTC-05:00",
                },
            ),
            (-300, "UTC-05:00"),
        )
        stub_tz_model = SimpleNamespace(
            resolve_display_timezone=lambda mode="auto": (
                60,
                "UTC+01:00",
                "device",
            )
        )
        self.assertEqual(
            resolve_summary_timezone_info(stub_tz_model), (60, "UTC+01:00")
        )
        stub_bad_tz = SimpleNamespace(
            resolve_display_timezone=lambda mode="auto": "bad"
        )
        self.assertEqual(resolve_summary_timezone_info(stub_bad_tz), (0, "UTC"))

        # Lazy LFP fallback edge cases: no trends, missing callable, empty data, raising
        self.assertIsNone(
            resolve_summary_lfp_plot_data(SimpleNamespace(_json_data={}), {})
        )
        self.assertIsNone(
            resolve_summary_lfp_plot_data(
                SimpleNamespace(
                    _json_data={"DiagnosticData": {"LFPTrendLogs": {"L": []}}}
                ),
                {},
            )
        )
        self.assertIsNone(
            resolve_summary_lfp_plot_data(
                SimpleNamespace(
                    _json_data={"DiagnosticData": {"LFPTrendLogs": {"L": [1]}}},
                    get_data=lambda _m, **kw: [],
                ),
                {},
            )
        )
        self.assertIsNone(
            resolve_summary_lfp_plot_data(
                SimpleNamespace(
                    _json_data={"DiagnosticData": {"LFPTrendLogs": {"L": [1]}}},
                    get_data=lambda _m, **kw: (_ for _ in ()).throw(
                        ValueError("bad")
                    ),
                ),
                {},
            )
        )

        # Event / modality extractor edge cases (empty, raising, valid df)
        self.assertEqual(
            summarize_model_events_and_modalities(
                SimpleNamespace(
                    data_summary=["Impedance", ""],
                    get_event_log_dates=lambda **kw: (_ for _ in ()).throw(
                        ValueError("corrupt")
                    ),
                )
            ),
            (["Impedance"], []),
        )
        self.assertEqual(
            summarize_model_events_and_modalities(
                SimpleNamespace(
                    data_summary=None,
                    get_event_log_dates=lambda **kw: pd.DataFrame(
                        {"Event Name": ["Meds", "Meds", "", "Dyskinesia"]}
                    ),
                )
            ),
            ([], [("Meds", 2), ("Dyskinesia", 1)]),
        )

        # 5. Completely EMPTY-modality Percept JSON (zero modalities / zero valid data)
        empty_m = DataModel()
        empty_m.load_and_process_multi(
            [b'{"SessionDate": "2025-07-15T10:00:00Z"}'], ["empty.json"]
        )
        en_empty = _DP.generate_clinical_emr_note_summary(
            model=empty_m, export_context={}, ui_state={}
        )["emr_plain_text"]
        self.assertIn(
            "No electrode impedance measurements recorded in this session.",
            en_empty,
        )
        self.assertNotIn("normal clinical range", en_empty)
        self.assertIn("No active stimulation group change recorded", en_empty)
        self.assertIn("No multi-channel BrainSense Survey", en_empty)
        self.assertNotIn("CHRONIC LFP TIMELINE", en_empty)
        self.assertNotIn("ACUTE ON-STATE BRAINSENSE STREAMING", en_empty)
        for lang_code, imp_none_tok in (
            ("EN", "Not measured in session"),
            ("DE", "Nicht gemessen"),
            ("ZH", "本次未测阻抗"),
        ):
            loc_empty = ClinicalReportExporter.generate_emr_clinical_note(
                model=empty_m,
                export_context={},
                lang=lang_code,
                ui_state={},
            )
            self.assertIn(imp_none_tok, loc_empty)
            self.assertNotIn("ACUTE ON-STATE", loc_empty)

        # 6. Modality-invariance on real demo_visit3_chronic_adbs.json:
        #    Closing LFP Timeline / Survey still preserves identical Chronic LFP
        #    residency, Events, TZ, Sleep Schedule, Streaming TW & MCR TW!
        demo3_path = (
            Path(__file__).resolve().parent.parent
            / "demo_data"
            / "demo_visit3_chronic_adbs.json"
        )
        demo3_bytes = demo3_path.read_bytes()
        m_v3 = DataModel()
        m_v3.load_and_process_multi([demo3_bytes], ["demo_visit3.json"])
        tl_pre = m_v3.get_data("LFP Timeline", utc_offset_minutes=120)
        ui_rich = {
            KEY_RESIDENCY_AWAKE_HOURS: (7, 22),
            KEY_DISPLAY_TZ_OFFSET_MIN: 120,
            KEY_DISPLAY_TZ_LABEL: "UTC+02:00",
            KEY_PATIENT_CLINICAL_TAGS: ["Comfortable / Well-Controlled"],
            KEY_PATIENT_CLINICAL_NOTE: "Steady gait during afternoon walk.",
            **stream_ui,
            **stacked_tw,
        }
        ctx_all_open = {
            "display_tz_offset_min": 120,
            "display_tz_label": "UTC+02:00",
            "selected_data": [
                "LFP Timeline",
                "BrainSense Streaming",
                "BrainSense Survey",
            ],
            "precomputed_plot_data": {
                "LFP Timeline": {"lfp_log_plot_data": tl_pre}
            },
        }
        ctx_timeline_removed = {
            "display_tz_offset_min": 120,
            "display_tz_label": "UTC+02:00",
            "selected_data": ["Impedance"],
            "precomputed_plot_data": {},
        }
        en_open = _DP.generate_clinical_emr_note_summary(
            model=m_v3, export_context=ctx_all_open, ui_state=ui_rich
        )["emr_plain_text"]
        en_closed = _DP.generate_clinical_emr_note_summary(
            model=m_v3, export_context=ctx_timeline_removed, ui_state=ui_rich
        )["emr_plain_text"]
        self.assertEqual(en_open, en_closed)
        self.assertIn("UTC+02:00", en_closed)
        self.assertIn("Awake 07:00–22:00", en_closed)
        self.assertIn("Night Above=", en_closed)
        self.assertIn("Patient-Logged Events:", en_closed)
        self.assertIn("ACUTE ON-STATE BRAINSENSE STREAMING", en_closed)
        self.assertIn("TW 1.6 mA", en_closed)
        self.assertIn("Recorded Modalities:", en_closed)

        for lang_c in ("EN", "DE", "ZH"):
            loc_open = ClinicalReportExporter.generate_emr_clinical_note(
                model=m_v3,
                export_context=ctx_all_open,
                lang=lang_c,
                ui_state=ui_rich,
            )
            loc_closed = ClinicalReportExporter.generate_emr_clinical_note(
                model=m_v3,
                export_context=ctx_timeline_removed,
                lang=lang_c,
                ui_state=ui_rich,
            )
            self.assertEqual(loc_open, loc_closed)
            self.assertIn("UTC+02:00", loc_closed)
            self.assertIn("07:00–22:00", loc_closed)
            self.assertIn("1.6 mA", loc_closed)

        # 7. 6-8h Core Sleep Fit + L5 Nadir on demo_visit3 (no longer 10h!)
        est_v3 = TimelineProcessor.estimate_circadian_sleep_window(
            m_v3.get_data("LFP Timeline")
        )
        self.assertTrue(est_v3["reliable"])
        self.assertGreaterEqual(est_v3["sleep_duration_hours"], 6)
        self.assertLessEqual(est_v3["sleep_duration_hours"], 8)
        self.assertEqual(est_v3["sleep_start_hour"], 22)
        self.assertEqual(est_v3["wake_hour"], 6)
        self.assertIsInstance(est_v3["nadir_hour"], int)
        self.assertIn(est_v3["nadir_hour"], range(24))

        # 8. Snapshot ui_state persistence, patient-switch eviction & Zero-PHI
        ss_snap = {
            KEY_STREAMING_CLINICAL_FINDINGS: {"Left": {"effect_ma": 1.5}},
            KEY_STREAMING_TITRATION_CACHE: {"Left": {"baseline_ma": 0.0}},
            KEY_DATA_SUMMARY_DRAFT_ENABLED: True,
            KEY_DATA_SUMMARY_DRAFT_TEXT: "Custom edited clinical brief",
            KEY_DATA_SUMMARY_DRAFT_BASE_HASH: "abcd1234abcd1234",
            KEY_DATA_SUMMARY_DRAFT_LANG: "EN",
            "bs_stream_ctx_note_left": "transient widget value",
            "tl_patient_ctx_flash": "appended",
            "_clinician_notes_owner_id": ("fp", "A", "B", "P1"),
            "_sb_stack_rm_0": True,
            "mcr_tw_editor_Left": {
                "edited_rows": {},
                "added_rows": [],
                "deleted_rows": [],
            },
        }
        exp_ui = ClinicalReportExporter.collect_exportable_ui_state(ss_snap)
        self.assertIn(KEY_STREAMING_CLINICAL_FINDINGS, exp_ui)
        self.assertIn(KEY_DATA_SUMMARY_DRAFT_TEXT, exp_ui)
        self.assertIn(KEY_DATA_SUMMARY_DRAFT_LANG, exp_ui)
        self.assertNotIn("bs_stream_ctx_note_left", exp_ui)
        self.assertNotIn("tl_patient_ctx_flash", exp_ui)
        self.assertNotIn("_clinician_notes_owner_id", exp_ui)
        self.assertNotIn("_sb_stack_rm_0", exp_ui)
        self.assertNotIn("mcr_tw_editor_Left", exp_ui)

        # HTML report embeds custom manual draft when enabled & language matches
        html_bytes = ClinicalReportExporter.generate_readonly_html_report(
            patient_info={"First Name": "A", "Last Name": "B"},
            dev_info={},
            akku_info={},
            lead_config_info={},
            export_context={"selected_data": ["Impedance"]},
            model=empty_m,
            ui_state=exp_ui,
            lang="en",
        )
        self.assertIn(b"Custom edited clinical brief", html_bytes)
        # Switching HTML export language to DE bypasses EN draft & renders DE!
        html_de_bytes = ClinicalReportExporter.generate_readonly_html_report(
            patient_info={"First Name": "A", "Last Name": "B"},
            dev_info={},
            akku_info={},
            lead_config_info={},
            export_context={"selected_data": ["Impedance"]},
            model=empty_m,
            ui_state=exp_ui,
            lang="de",
        )
        self.assertNotIn(b"Custom edited clinical brief", html_de_bytes)
        self.assertIn("THS-AMBULANZBEFUND".encode("utf-8"), html_de_bytes)

        # Zero-PHI diagnostics never leak new clinical finding/draft/TW keys
        rec = FlightRecorder(ss_snap)
        diag_ui = rec._snapshot_safe_ui_controls()
        for k_leak in diag_ui:
            self.assertNotIn("streaming_clinical", k_leak)
            self.assertNotIn("streaming_titration", k_leak)
            self.assertNotIn("stream_ctx", k_leak)
            self.assertNotIn("data_summary_draft", k_leak)
            self.assertNotIn("_tw_", k_leak)

        # Patient-switch eviction purges every new dataset-scoped key
        store = SessionStateStore(ss_snap)
        store.evict_heavy_pipeline_caches()
        for k_gone in (
            KEY_STREAMING_CLINICAL_FINDINGS,
            KEY_STREAMING_TITRATION_CACHE,
            KEY_DATA_SUMMARY_DRAFT_ENABLED,
            KEY_DATA_SUMMARY_DRAFT_TEXT,
            KEY_DATA_SUMMARY_DRAFT_BASE_HASH,
            KEY_DATA_SUMMARY_DRAFT_LANG,
            "bs_stream_ctx_note_left",
            "tl_patient_ctx_flash",
        ):
            self.assertNotIn(k_gone, ss_snap)

    def test_append_buttons_editable_draft_ui_and_per_subplot_gap_shapes(
        self,
    ) -> None:
        """Verify Append-to-Summary buttons (Timeline, Streaming), wrapped
        Data Summary draft toggle/reset, and per-subplot collapsed gap lines."""
        from types import SimpleNamespace
        import streamlit as st
        from core.config import compute_text_digest
        from core.session_store import (
            KEY_CLINICIAN_NOTES,
            KEY_DATA_SUMMARY_DRAFT_BASE_HASH,
            KEY_DATA_SUMMARY_DRAFT_LANG,
            KEY_DATA_SUMMARY_DRAFT_TEXT,
            KEY_STREAMING_CLINICAL_FINDINGS,
            KEY_STREAMING_TITRATION_CACHE,
        )
        from view import DataView

        dv = DataView()

        # 1. Timeline Patient Context: Append moves note cleanly (no ghost dup)
        tl_ss: dict = {KEY_RESIDENCY_AWAKE_HOURS: (7, 22)}
        tl_cbs: list = []

        def _cap_btn(label, **kw):
            if callable(kw.get("on_click")):
                tl_cbs.append(kw["on_click"])
            return False

        with (
            patch.object(st, "session_state", tl_ss),
            patch.object(st, "pills", return_value=[]),
            patch.object(st, "text_area", return_value=""),
            patch.object(st, "button", side_effect=_cap_btn),
        ):
            dv._render_patient_clinical_context_note(key_prefix="tl_app")
            # Click append while empty -> sets "empty" flash
            tl_cbs[-1]()
            self.assertEqual(tl_ss["tl_app_patient_ctx_flash"], "empty")
            dv._render_patient_clinical_context_note(key_prefix="tl_app")
            # Now populate tags + note and append -> moves into bottom notes & clears draft
            tl_ss["tl_app_patient_ctx_tags"] = ["Dyskinesia"]
            tl_ss["tl_app_patient_ctx_note"] = "Mild afternoon dyskinesia."
            tl_cbs[-1]()
            self.assertEqual(tl_ss["tl_app_patient_ctx_flash"], "appended")
            self.assertIn(
                "[LFP Timeline · Awake 07:00–22:00] Status: Dyskinesia — Mild afternoon dyskinesia.",
                tl_ss[KEY_CLINICIAN_NOTES],
            )
            self.assertEqual(tl_ss[KEY_PATIENT_CLINICAL_TAGS], [])
            self.assertEqual(tl_ss[KEY_PATIENT_CLINICAL_NOTE], "")
            dv._render_patient_clinical_context_note(key_prefix="tl_app")

        # 2. BrainSense Streaming ON-State Therapeutic Range & Side-Effect Log
        #    Covers empty channel list, single channel, multi channel, empty
        #    save warning, full save + TW caption + rerun (no KEY_CLINICIAN_NOTES dup),
        #    stitched Left/Right slug collision prevention, NaN/out-of-range clamping,
        #    and clear resetting all 5 widget keys + rerun.
        dv._render_streaming_clinical_findings_panel([], key_prefix="bs_empty")
        left_slug = f"left_0_2_{compute_text_digest('Left 0-2')[:8]}"
        bs_ss: dict = {}
        rerun_hits: list[int] = []
        with (
            patch.object(st, "session_state", bs_ss),
            patch.object(
                st,
                "selectbox",
                side_effect=lambda lbl, options=(), index=0, **kw: options[
                    index
                ],
            ),
            patch.object(st, "number_input", return_value=None),
            patch.object(st, "text_input", return_value=""),
            patch.object(
                st,
                "button",
                side_effect=lambda lbl, **kw: "Update Data Summary" in lbl,
            ),
            patch.object(st, "rerun", side_effect=lambda: rerun_hits.append(1)),
        ):
            # Empty save sets scoped flash="empty" without rerun
            dv._render_streaming_clinical_findings_panel(
                ["Left 0-2"], key_prefix="bs_u"
            )
            self.assertEqual(
                bs_ss[f"bs_u_stream_ctx_flash_{left_slug}"], "empty"
            )
            self.assertEqual(len(rerun_hits), 0)
            # Re-render to exercise flash == "empty" caption branch
            dv._render_streaming_clinical_findings_panel(
                ["Left 0-2"], key_prefix="bs_u"
            )

        # Save real ON-state Effect + SE + SE Type + Note -> computes TW & reruns
        num_vals = iter([1.6, 3.2, 1.6, 3.2])
        with (
            patch.object(st, "session_state", bs_ss),
            patch.object(
                st,
                "selectbox",
                side_effect=lambda lbl, options=(), index=0, **kw: (
                    "Dysarthria / Speech"
                    if "Dysarthria / Speech" in options
                    else options[index]
                ),
            ),
            patch.object(
                st, "number_input", side_effect=lambda *a, **kw: next(num_vals)
            ),
            patch.object(
                st, "text_input", return_value="Rigidity improved at 1.6 mA"
            ),
            patch.object(
                st,
                "button",
                side_effect=lambda lbl, **kw: "Update Data Summary" in lbl,
            ),
            patch.object(st, "rerun", side_effect=lambda: rerun_hits.append(2)),
        ):
            dv._render_streaming_clinical_findings_panel(
                ["Left 0-2", "Right 8-10"], key_prefix="bs_u2"
            )
            self.assertEqual(
                bs_ss[KEY_STREAMING_CLINICAL_FINDINGS]["Left 0-2"]["effect_ma"],
                1.6,
            )
            self.assertEqual(
                bs_ss[KEY_STREAMING_CLINICAL_FINDINGS]["Left 0-2"]["se_ma"], 3.2
            )
            self.assertEqual(
                bs_ss[KEY_STREAMING_CLINICAL_FINDINGS]["Left 0-2"]["note"],
                "Rigidity improved at 1.6 mA",
            )
            self.assertNotIn(KEY_CLINICIAN_NOTES, bs_ss)
            self.assertEqual(len(rerun_hits), 1)
        # Seed widget keys and corrupt snapshot values (NaN / >10) then Clear
        bs_ss[f"bs_u2_stream_ctx_eff_{left_slug}"] = 1.6
        bs_ss[f"bs_u2_stream_ctx_note_{left_slug}"] = "Rigidity improved"
        bs_ss[KEY_STREAMING_CLINICAL_FINDINGS]["Left 0-2"]["effect_ma"] = float(
            "nan"
        )
        bs_ss[KEY_STREAMING_CLINICAL_FINDINGS]["Left 0-2"]["se_ma"] = 25
        seen_num_vals: list = []

        def _cap_num_in(*a, **kw):
            seen_num_vals.append(kw.get("value"))
            return 1.6

        with (
            patch.object(st, "session_state", bs_ss),
            patch.object(
                st,
                "selectbox",
                side_effect=lambda lbl, options=(), index=0, **kw: options[
                    index
                ],
            ),
            patch.object(st, "number_input", side_effect=_cap_num_in),
            patch.object(st, "text_input", return_value=""),
            patch.object(
                st,
                "button",
                side_effect=lambda lbl, **kw: "Clear" in lbl,
            ),
            patch.object(st, "rerun", side_effect=lambda: rerun_hits.append(3)),
        ):
            dv._render_streaming_clinical_findings_panel(
                ["Left 0-2"], key_prefix="bs_u2"
            )
            self.assertEqual(seen_num_vals, [None, 10.0])
            self.assertNotIn("Left 0-2", bs_ss[KEY_STREAMING_CLINICAL_FINDINGS])
            self.assertNotIn(f"bs_u2_stream_ctx_eff_{left_slug}", bs_ss)
            self.assertNotIn(f"bs_u2_stream_ctx_note_{left_slug}", bs_ss)
            self.assertEqual(len(rerun_hits), 2)

        # Verify distinct ch_slug keys for long stitched Left vs Right labels
        stitched_l = "Stitched (Rec 1+2+3+4+5) - 0-2-Left"
        stitched_r = "Stitched (Rec 1+2+3+4+5) - 0-2-Right"
        seen_btn_keys: list[str] = []
        with (
            patch.object(st, "session_state", {}),
            patch.object(
                st,
                "selectbox",
                side_effect=lambda lbl, options=(), index=0, **kw: options[
                    index
                ],
            ),
            patch.object(st, "number_input", return_value=None),
            patch.object(st, "text_input", return_value=""),
            patch.object(
                st,
                "button",
                side_effect=lambda lbl, key=None, **kw: (
                    seen_btn_keys.append(str(key)) or False
                ),
            ),
        ):
            dv._render_streaming_clinical_findings_panel(
                [stitched_l], key_prefix="bs_st"
            )
            dv._render_streaming_clinical_findings_panel(
                [stitched_r], key_prefix="bs_st"
            )
        self.assertEqual(len(set(seen_btn_keys)), 2)

        # 3. display_brainsense_lfp populates titration cache + ON-state log
        #    AND handles empty-LFP record cleanly (no findings panel)
        bs_lfp_ss: dict = {}
        lfp_recs = [
            {
                "key": "2025-07-15T10:00:00Z",
                "SampleRateInHz": 2.0,
                "Left_LFP": [400.0] * 20 + [150.0] * 20,
                "Left_mA": [0.0] * 20 + [2.5] * 20,
                "Right_LFP": [350.0] * 20 + [180.0] * 20,
                "Right_mA": [0.0] * 20 + [2.0] * 20,
            }
        ]
        with (
            patch.object(st, "session_state", bs_lfp_ss),
            patch.object(dv, "_render_and_capture_plotly", return_value=None),
            patch.object(st, "button", return_value=False),
            patch.object(
                st,
                "selectbox",
                side_effect=lambda lbl, options=(), index=0, **kw: options[
                    index
                ],
            ),
            patch.object(st, "number_input", return_value=None),
            patch.object(st, "text_input", return_value=""),
            patch.object(
                st,
                "radio",
                side_effect=lambda lbl, options=(), index=0, **kw: options[
                    index
                ],
            ),
        ):
            dv.display_brainsense_lfp(lfp_recs, use_subplots=False)
            dv.display_brainsense_lfp(
                [
                    {
                        "key": "Empty_Rec",
                        "Left_LFP": [],
                        "Right_LFP": [],
                        "Left_mA": [],
                        "Right_mA": [],
                    }
                ],
                use_subplots=False,
            )
        self.assertTrue(bs_lfp_ss.get(KEY_STREAMING_TITRATION_CACHE))

        # 4. Data Summary UI: wrap_lines=True, Edit Summary Draft, stale check,
        #    Reset to Live Sync (no stale closure), and toggle OFF cleanup
        stub_m = SimpleNamespace(
            is_snapshot_mode=False,
            patient_info={
                "First Name": "Jane",
                "Last Name": "Doe",
                "Patient ID": "P1",
            },
            dev_info={"Session Date": "2025-07-15 11:00"},
            akku_info={},
            lead_config_info={},
            _akku_info={},
            _lead_config_info={},
            _json_data={},
            generate_emr_clinical_note=lambda **kw: "DE Summary Line",
            build_snapshot_export_bytes=lambda *a, **kw: b"{}",
        )
        code_calls: list[dict] = []
        reset_cbs: list = []
        exp_ss: dict = {}

        def _cap_code(body, **kw):
            code_calls.append({"body": body, **kw})

        def _cap_reset_btn(lbl, **kw):
            if callable(kw.get("on_click")):
                reset_cbs.append(kw["on_click"])
            return False

        # (a) Default live-synced mode calls st.code(..., wrap_lines=True)
        with (
            patch.object(st, "session_state", exp_ss),
            patch.object(st, "toggle", return_value=False),
            patch.object(
                st,
                "radio",
                side_effect=lambda lbl, options=(), **kw: options[0],
            ),
            patch.object(
                st,
                "text_area",
                side_effect=lambda lbl, key=None, **kw: exp_ss.get(key, ""),
            ),
            patch.object(st, "download_button", return_value=False),
            patch.object(st, "code", side_effect=_cap_code),
        ):
            dv.display_bottom_export_report_section(
                stub_m, {"selected_data": ["Impedance"]}
            )
        self.assertTrue(code_calls)
        self.assertTrue(code_calls[-1].get("wrap_lines"))

        # (b) Draft enabled: initializes draft+lang, detects stale hash, resets cleanly,
        #     and toggling OFF clears draft keys + refreshes packet
        with (
            patch.object(st, "session_state", exp_ss),
            patch.object(st, "toggle", return_value=True),
            patch.object(
                st,
                "radio",
                side_effect=lambda lbl, options=(), **kw: options[0],
            ),
            patch.object(
                st,
                "text_area",
                side_effect=lambda lbl, key=None, **kw: exp_ss.get(key, ""),
            ),
            patch.object(st, "download_button", return_value=False),
            patch.object(st, "button", side_effect=_cap_reset_btn),
        ):
            dv.display_bottom_export_report_section(
                stub_m, {"selected_data": ["Impedance"]}
            )
            self.assertIn(KEY_DATA_SUMMARY_DRAFT_TEXT, exp_ss)
            self.assertEqual(exp_ss[KEY_DATA_SUMMARY_DRAFT_LANG], "EN")
            orig_hash = exp_ss[KEY_DATA_SUMMARY_DRAFT_BASE_HASH]
            # Simulate underlying telemetry/note change -> stale warning path
            exp_ss[KEY_DATA_SUMMARY_DRAFT_BASE_HASH] = "stale_old_digest"
            dv.display_bottom_export_report_section(
                stub_m, {"selected_data": ["Impedance"]}
            )
            # Trigger Reset to Live Sync callback -> clears draft & re-seeds on render
            reset_cbs[-1]()
            self.assertEqual(exp_ss[KEY_DATA_SUMMARY_DRAFT_TEXT], "")
            self.assertNotIn(KEY_DATA_SUMMARY_DRAFT_BASE_HASH, exp_ss)
            dv.display_bottom_export_report_section(
                stub_m, {"selected_data": ["Impedance"]}
            )
            self.assertEqual(
                exp_ss[KEY_DATA_SUMMARY_DRAFT_BASE_HASH], orig_hash
            )
        with (
            patch.object(st, "session_state", exp_ss),
            patch.object(st, "toggle", return_value=False),
            patch.object(
                st,
                "radio",
                side_effect=lambda lbl, options=(), **kw: options[0],
            ),
            patch.object(
                st,
                "text_area",
                side_effect=lambda lbl, key=None, **kw: exp_ss.get(key, ""),
            ),
            patch.object(st, "download_button", return_value=False),
            patch.object(st, "code", side_effect=_cap_code),
        ):
            dv.display_bottom_export_report_section(
                stub_m, {"selected_data": ["Impedance"]}
            )
        self.assertNotIn(KEY_DATA_SUMMARY_DRAFT_TEXT, exp_ss)
        self.assertNotIn(KEY_DATA_SUMMARY_DRAFT_BASE_HASH, exp_ss)
        self.assertNotIn(KEY_DATA_SUMMARY_DRAFT_LANG, exp_ss)

        # 6. Timeline collapsed gap dashlines strictly isolated per subplot row
        #    (ZERO yref="paper" shapes crossing subplot titles!)
        gap_tl = [
            {
                "Hemisphere": h_name,
                "DateTime": [
                    datetime(2025, 6, 1, 8, 0),
                    datetime(2025, 6, 1, 10, 0),
                    datetime(2025, 6, 5, 8, 0),
                    datetime(2025, 6, 5, 10, 0),
                ],
                "LFP": [300.0, 320.0, 290.0, 310.0],
                "Amplitude": [2.0, 2.0, 2.2, 2.2],
                "AdaptiveModeSequence": [False, False, False, False],
            }
            for h_name in ("Left", "Right")
        ]
        with patch.object(st, "session_state", {}):
            fig_sub = dv.display_lfp_trend_logs(
                gap_tl,
                use_subplots=True,
                collapse_gaps=True,
                render_chart=False,
                chart_key="gap_sub_test",
            )
            fig_merged = dv.display_lfp_trend_logs(
                gap_tl,
                use_subplots=False,
                collapse_gaps=True,
                render_chart=False,
                chart_key="gap_merged_test",
            )
        sub_shapes = list(fig_sub.layout.shapes or [])
        self.assertGreaterEqual(
            len(sub_shapes), 12
        )  # 4 rows * (1 rect + 2 lines)
        sub_yrefs = {sh.yref for sh in sub_shapes}
        self.assertEqual(
            sub_yrefs, {"y domain", "y2 domain", "y3 domain", "y4 domain"}
        )
        self.assertNotIn("paper", sub_yrefs)
        for sh in sub_shapes:
            self.assertEqual(sh.layer, "below")

        merged_shapes = list(fig_merged.layout.shapes or [])
        self.assertGreaterEqual(len(merged_shapes), 3)
        self.assertEqual({sh.yref for sh in merged_shapes}, {"y domain"})
        for sh in merged_shapes:
            self.assertEqual(sh.layer, "below")

    def test_santa_r1_security_impedance_draft_malformed_and_apptest_snapshot(
        self,
    ) -> None:
        """Exhaustively test Santa R1 clinical, security, edge, and AppTest contracts."""
        from types import SimpleNamespace
        from streamlit.testing.v1 import AppTest
        from commonsense_dbs.engine import PerceptSession
        from core.config import (
            append_note_to_clinician_notes,
            format_streaming_summary_lines,
            is_non_assignable_widget_state_key,
            parse_awake_hours_pair,
            resolve_summary_lfp_plot_data,
            resolve_summary_timezone_info,
        )
        from core.session_store import (
            KEY_DATA_SUMMARY_DRAFT_ENABLED,
            KEY_DATA_SUMMARY_DRAFT_LANG,
            KEY_DATA_SUMMARY_DRAFT_TEXT,
            KEY_PATIENT_CLINICAL_NOTE,
            KEY_PATIENT_CLINICAL_TAGS,
            KEY_RESIDENCY_AWAKE_HOURS,
            KEY_STREAMING_CLINICAL_FINDINGS,
            is_clinician_notes_owner_matching_model,
        )
        from processor import DataProcessor as _DP

        # 1. core/config.py edge branches: bool/inf/nan/negative/multi-line/inverted TW
        self.assertEqual(parse_awake_hours_pair((True, 22)), (8, 22))
        self.assertEqual(parse_awake_hours_pair((float("inf"), 22)), (8, 22))
        self.assertEqual(
            append_note_to_clinician_notes("Header", "Line 1\nLine 2"),
            "Header\nLine 1\nLine 2",
        )
        self.assertEqual(
            append_note_to_clinician_notes(
                "Header\nLine 1\nLine 2", "Line 1\nLine 2"
            ),
            "Header\nLine 1\nLine 2",
        )
        self.assertTrue(is_non_assignable_widget_state_key(123, True))  # type: ignore[arg-type]
        self.assertTrue(is_non_assignable_widget_state_key("_sb_stack_rm_0", 1))
        self.assertTrue(
            is_non_assignable_widget_state_key(
                "custom_grid",
                {"edited_rows": {}, "added_rows": [], "deleted_rows": []},
            )
        )
        self.assertFalse(is_non_assignable_widget_state_key("normal_key", 1.5))
        self.assertEqual(
            resolve_summary_timezone_info(
                None, export_context={"display_tz_offset_min": "bad_int"}
            ),
            (0, "UTC"),
        )
        # Cached precomp with mismatched utc_offset_minutes must recompute!
        recomp_calls: list[int] = []
        m_tz_recomp = SimpleNamespace(
            _json_data={"DiagnosticData": {"LFPTrendLogs": {"L": {"d": [1]}}}},
            get_data=lambda _m, utc_offset_minutes=0: (
                recomp_calls.append(utc_offset_minutes)
                or [{"utc_offset_minutes": utc_offset_minutes}]
            ),
        )
        res_pts = resolve_summary_lfp_plot_data(
            m_tz_recomp,
            {"lfp_timeline": [{"utc_offset_minutes": 0}]},
            tz_offset_minutes=120,
        )
        self.assertEqual(recomp_calls, [120])
        self.assertEqual(res_pts, [{"utc_offset_minutes": 120}])
        # Negative / NaN / inverted TW in format_streaming_summary_lines
        inv_lines = format_streaming_summary_lines(
            {
                KEY_STREAMING_CLINICAL_FINDINGS: {
                    "Left 0-2": {
                        "med_state": "ON Medication",
                        "effect_ma": 3.0,
                        "se_ma": 2.0,
                    },
                    "BadNeg": {
                        "effect_ma": -1.0,
                        "se_ma": float("nan"),
                    },
                }
            },
            owner_matches=True,
            lang="DE",
        )
        self.assertEqual(len(inv_lines), 1)
        self.assertIn("[invertiert]", inv_lines[0])

        # 2. core/session_store.py: fingerprint mismatch, named vs anon, exact pat_id
        m_fp = DataModel()
        m_fp.dataset_fingerprint = (("a.json", 10, "aaa"),)
        self.assertEqual(m_fp.dataset_fingerprint, (("a.json", 10, "aaa"),))
        self.assertFalse(
            is_clinician_notes_owner_matching_model(
                ((("b.json", 10, "bbb"),), "", "", ""), m_fp
            )
        )
        m_fp_legacy = SimpleNamespace(
            _dataset_fingerprint=(("a.json", 10, "aaa"),),
            patient_info={"Patient ID": "P100"},
        )
        self.assertTrue(
            is_clinician_notes_owner_matching_model(
                ((("a.json", 10, "aaa"),), "", "", "P100"), m_fp_legacy
            )
        )
        self.assertTrue(
            is_clinician_notes_owner_matching_model("P100", m_fp_legacy)
        )

        # 3. REAL process_impedance_data() open/short/multi-visit delta in EN EMR!
        raw_imp_visits = [
            {
                "SessionDate": "2025-01-01T10:00:00Z",
                "ImpedanceStatus": "OK",
                "Hemisphere": [
                    {
                        "Hemisphere": "HemisphereLocationDef.Left",
                        "SessionImpedance": {
                            "Monopolar": [
                                {
                                    "Electrode1": "Case",
                                    "Electrode2": "ElectrodeDef.0",
                                    "ResultValue": 1200.0,
                                },
                                {
                                    "Electrode1": "Case",
                                    "Electrode2": "ElectrodeDef.1",
                                    "ResultValue": 1000.0,
                                },
                            ]
                        },
                    }
                ],
            },
            {
                "SessionDate": "2025-06-01T10:00:00Z",
                "ImpedanceStatus": "INVESTIGATE",
                "Hemisphere": [
                    {
                        "Hemisphere": "HemisphereLocationDef.Left",
                        "SessionImpedance": {
                            "Monopolar": [
                                {
                                    "Electrode1": "Case",
                                    "Electrode2": "ElectrodeDef.0",
                                    "ResultValue": 12500.0,
                                },
                                {
                                    "Electrode1": "Case",
                                    "Electrode2": "ElectrodeDef.1",
                                    "ResultValue": 120.0,
                                },
                            ]
                        },
                    }
                ],
            },
        ]
        real_imp_out = _DP.process_impedance_data(raw_imp_visits)
        real_imp_out["visits"].append("non_dict_visit_guard")
        delta_wrapped = _DP.compute_longitudinal_session_delta(
            raw_json={
                "Groups": {
                    "Initial": [
                        {
                            "GroupId": "A",
                            "ActiveGroup": False,
                            "ProgramSettings": {},
                        }
                    ],
                    "Final": [
                        {
                            "GroupId": "A",
                            "ActiveGroup": False,
                            "ProgramSettings": {},
                        }
                    ],
                }
            },
            impedance_data={"impedance_plot_data": real_imp_out},
        )
        self.assertTrue(delta_wrapped["has_multi_visit_impedance"])
        self.assertEqual(delta_wrapped["therapy_deltas"], {})
        self.assertTrue(
            any(
                "12,500" in f
                for f in delta_wrapped["flagged_impedance_contacts"]
            )
        )
        self.assertTrue(
            any("120" in f for f in delta_wrapped["flagged_impedance_contacts"])
        )
        # Group without Active/ActiveGroup keys falls back to stage_list[0]
        delta_no_flag = _DP.compute_longitudinal_session_delta(
            raw_json={
                "Groups": {
                    "Final": [
                        {
                            "GroupId": "A",
                            "ProgramSettings": {
                                "LeftHemisphere": {
                                    "Programs": [
                                        {
                                            "AmplitudeInMilliAmps": 2.1,
                                            "PulseWidthInMicroSeconds": 60,
                                            "RateInHertz": 130,
                                        }
                                    ]
                                }
                            },
                        }
                    ]
                }
            }
        )
        self.assertIn("Left", delta_no_flag["therapy_deltas"])

        # EN EMR MUST flag real open/short impedance, shift SessionDate, emit
        # standalone events without LFPTrendLogs, and enforce owner_ok isolation!
        m_imp_ev = DataModel()
        m_imp_ev.load_and_process_multi(
            [
                json.dumps(
                    {
                        "SessionDate": "2025-06-01T23:30:00Z",
                        "ProgrammerUtcOffset": "+02:00",
                        "PatientInformation": {
                            "Final": {
                                "PatientFirstName": "Real",
                                "PatientLastName": "Patient",
                                "PatientId": "PAT-REAL",
                            }
                        },
                        "Impedance": raw_imp_visits,
                        "DiagnosticData": {
                            "LfpFrequencySnapshotEvents": [
                                {
                                    "DateTime": "2025-06-01T12:00:00Z",
                                    "EventID": 1,
                                    "EventName": "Medication",
                                }
                            ]
                        },
                    }
                ).encode("utf-8")
            ],
            ["imp_ev.json"],
        )
        foreign_ui = {
            "_clinician_notes_owner_id": (("other",), "Wrong", "Person", "P9"),
            KEY_RESIDENCY_AWAKE_HOURS: (5, 19),
            KEY_PATIENT_CLINICAL_TAGS: ["Dyskinesia"],
            KEY_PATIENT_CLINICAL_NOTE: "FOREIGN SECRET NOTE",
            KEY_DATA_SUMMARY_DRAFT_ENABLED: True,
            KEY_DATA_SUMMARY_DRAFT_TEXT: "FOREIGN SECRET DRAFT",
            KEY_DATA_SUMMARY_DRAFT_LANG: "EN",
            "BrainSense Survey_mcr_tw_table_Left": [
                {"Contact": "1A", "Effect_mA": 1.0, "SE_mA": 3.0}
            ],
        }
        en_imp_emr = _DP.generate_clinical_emr_note_summary(
            model=m_imp_ev,
            export_context={"display_tz_offset_min": 120},
            ui_state=foreign_ui,
        )["emr_plain_text"]
        self.assertIn("2025-06-02 01:30 (UTC+02:00)", en_imp_emr)
        self.assertIn("[ALERT] Flagged Monopolar Impedance", en_imp_emr)
        self.assertNotIn("normal clinical range", en_imp_emr)
        self.assertIn("PATIENT-LOGGED EVENTS:", en_imp_emr)
        self.assertIn("Medication ×1", en_imp_emr)
        self.assertNotIn("FOREIGN SECRET", en_imp_emr)
        self.assertNotIn("TW 2.0 mA", en_imp_emr)

        # Missing/Unknown dates yield N/A (never datetime.now())
        en_na_dt = _DP.generate_clinical_emr_note_summary(
            model=SimpleNamespace(
                patient_info={},
                dev_info={"Device Date Time": "Unknown"},
                _akku_info={},
                _lead_config_info={},
                _json_data={},
            )
        )
        self.assertEqual(en_na_dt["session_date"], "N/A")

        # DE/ZH EMR + HTML: shifted visit_span (multi-visit + same-day + empty),
        # standalone events without LFP, MCR exception guard & stacked dedup,
        # and foreign owner suppression on HTML notes & draft!
        html_foreign = ClinicalReportExporter.generate_readonly_html_report(
            model=m_imp_ev,
            export_context={"selected_data": ["Impedance"]},
            ui_state=foreign_ui,
            lang="en",
        ).decode("utf-8")
        self.assertNotIn("FOREIGN SECRET NOTE", html_foreign)
        self.assertNotIn("FOREIGN SECRET DRAFT", html_foreign)

        dup_mcr = {
            "hemispheres": {
                "Left": {
                    "agreement": {
                        "presentation_label": "Single-method estimate"
                    },
                    "methods": {
                        "behnke": {
                            "status": "available",
                            "unique_top_contact": "1A",
                        }
                    },
                }
            }
        }
        for s_dates, s_single in (
            (["2025-06-01T23:30:00Z", "2025-06-02T23:30:00Z"], ""),
            (["2025-06-01T08:00:00Z", "2025-06-01T10:00:00Z"], ""),
            (["", ""], ""),
            ([], ""),
            ([], "2025-06-01T23:30:00Z"),
        ):
            stub_span_m = SimpleNamespace(
                _clinical_sidebar_summary={
                    "patient": {
                        "full_name": "Span Case",
                        "patient_id": "SP1",
                        "visit_span": "fallback",
                        "session_dates_raw": s_dates,
                        "session_date_raw": s_single,
                    },
                    "therapy": {},
                    "hardware": {},
                },
                get_clinical_triage_alerts=lambda: {"alerts": []},
                data_summary=["Impedance"],
                get_event_log_dates=lambda **kw: [{"Event Name": "Medication"}],
                extract_unfiltered_mcr_timedomain_records=lambda: (
                    _ for _ in ()
                ).throw(ValueError("mcr boom")),
            )
            de_span = ClinicalReportExporter.generate_emr_clinical_note(
                model=stub_span_m,
                export_context={
                    "display_tz_offset_min": 120,
                    "precomputed_plot_data": (
                        {"mcr": {"a": dup_mcr, "b": dup_mcr}}
                        if s_single
                        else {}
                    ),
                },
                lang="DE",
                ui_state={},
            )
            self.assertIn("Patientenereignisse", de_span)
            if s_single:
                self.assertIn("2025-06-02 01:30 (UTC+02:00)", de_span)
                self.assertEqual(de_span.count("behnke: 1A"), 1)

        # 4. Malformed / explicit-null Percept JSONs + timeline missing-gap rejection
        self.assertEqual(TimelineProcessor.filter_lfp_trend_logs("bad"), [])
        self.assertEqual(
            TimelineProcessor.filter_lfp_trend_logs({"Left": "bad"}), []
        )
        bad_prep = TimelineProcessor.prepare_lfp_plot_data(
            {"Left": "bad", "Right": {"2025-01-01": "bad"}}
        )
        self.assertEqual(len(bad_prep), 1)
        self.assertEqual(bad_prep[0]["DateTime"], [])
        # Missing-data gap guard: isolated low hour h=3 surrounded by 3 missing
        # hours on each side ({0,1,2} and {4,5,6} missing; 18/24 hours present).
        # Every 6h window containing h=3 has <=3 observed hours (<4) and is
        # rejected, while every other window has mu_slp >= mu_awk -> found_valid=False!
        iso_gap_dts: list[datetime] = []
        iso_gap_lfps: list[float] = []
        obs_hours = [3] + list(range(7, 24))
        for d_i in range(4):
            for hr in obs_hours:
                iso_gap_dts.append(datetime(2025, 6, 1 + d_i, hr, 0))
                iso_gap_lfps.append(100.0 if hr == 3 else 500.0)
        est_no_valid = TimelineProcessor.estimate_circadian_sleep_window(
            [
                {
                    "Hemisphere": "Left",
                    "DateTime": iso_gap_dts,
                    "LFP": iso_gap_lfps,
                }
            ],
            min_sleep_hours=6,
            max_sleep_hours=6,
            min_days=3,
        )
        self.assertFalse(est_no_valid["reliable"])
        self.assertIn("Insufficient observed hours", est_no_valid["reason"])

        # has_mixed_timeline_regimes edge branches (3979, 3982, 3984->3983)
        self.assertFalse(
            TimelineProcessor.has_mixed_timeline_regimes(
                [
                    "non_dict",
                    {
                        "Hemisphere": "Left",
                        "DateTime": [datetime(2025, 6, 1, 8, 0)],
                        "LFP": [300.0],
                        "adaptive_stamp": [{"no_adaptive_key": True}],
                    },
                ]
            )
        )

        # Explicit JSON null fields in model.py & PerceptSession.prepare_timeline
        null_payload = json.dumps(
            {
                "PatientInformation": None,
                "DeviceInformation": None,
                "BatteryInformation": None,
                "LeadConfiguration": {"Final": ["not_a_dict"]},
                "DiagnosticData": {
                    "LFPTrendLogs": {"HemisphereLocationDef.Left": {}},
                    "LfpFrequencySnapshotEvents": [
                        "not_a_dict",
                        {
                            "DateTime": "2025-06-01T10:00:00Z",
                            "EventID": 1,
                            "EventName": "Test",
                            "LfpFrequencySnapshotEvents": {"Left": "bad"},
                        },
                    ],
                },
            }
        ).encode("utf-8")
        sess_null = PerceptSession.from_bytes(
            null_payload, file_names=["null.json"]
        )
        self.assertEqual(sess_null.prepare_timeline(), [])
        evs_null = sess_null.model.get_event_log_dates(
            filter_by_selected_dates=False
        )
        self.assertEqual(len(evs_null), 1)

        # 5. Real Streamlit AppTest Snapshot export -> reload round-trip with
        #    button & data_editor keys (zero StreamlitValueAssignmentNotAllowedError!)
        def _snapshot_widget_safety_app() -> None:
            import json as _j
            import streamlit as _st
            from controller import DataController as _DC
            from core.diagnostics import FlightRecorder as _FR
            from core.report_exporter import ClinicalReportExporter as _CRE
            from model import DataModel as _DM
            from view import DataView as _DV

            raw_b = _j.dumps(
                {
                    "SessionDate": "2025-07-15T10:00:00Z",
                    "ProgrammerUtcOffset": "+02:00",
                    "PatientInformation": {
                        "Final": {
                            "PatientFirstName": "Snap",
                            "PatientLastName": "Case",
                            "PatientId": "SN-1",
                        }
                    },
                }
            ).encode("utf-8")
            m = _DM()
            v = _DV()
            c = _DC(m, v)
            _st.button("Remove", key="_sb_stack_rm_0")
            _st.button("Save Stream", key="bs_stream_ctx_save_left")
            _st.data_editor(
                [{"Contact": "1A", "Effect_mA": 1.2}],
                key="mcr_tw_editor_Left",
            )
            if not _st.session_state.get("_snap_ready"):
                c._ingest_dataset_payload(
                    [raw_b], ["raw.json"], False, _FR(_st.session_state)
                )
                ui = _CRE.collect_exportable_ui_state(_st.session_state)
                # Also inject legacy poison keys to prove controller skips them!
                ui["_sb_stack_rm_0"] = True
                ui["bs_stream_ctx_save_left"] = True
                ui["bs_stream_ctx_clear_left"] = True
                ui["percept_json_file_uploader"] = ["stale_upload"]
                ui["mcr_tw_editor_Left"] = {
                    "edited_rows": {},
                    "added_rows": [],
                    "deleted_rows": [],
                }
                ui["_clinician_notes_owner_id"] = ("stale", "X", "Y", "Z")
                _st.session_state["_snap_bytes"] = (
                    m.build_snapshot_export_bytes(
                        {"selected_data": []},
                        ui_state=ui,
                        clinician_notes="Saved note",
                    )
                )
                _st.session_state["_snap_ready"] = True
            else:
                c._ingest_dataset_payload(
                    [_st.session_state["_snap_bytes"]],
                    ["snap.json"],
                    False,
                    _FR(_st.session_state),
                )
                _st.session_state["_reloaded_ok"] = True

        at_snap = AppTest.from_function(
            _snapshot_widget_safety_app, default_timeout=60
        ).run()
        self.assertEqual([e.message for e in at_snap.exception], [])
        at_snap.run()
        self.assertEqual([e.message for e in at_snap.exception], [])
        self.assertTrue(at_snap.session_state["_reloaded_ok"])
        # 3rd run instantiates all widgets AFTER snapshot hydration!
        at_snap.run()
        self.assertEqual([e.message for e in at_snap.exception], [])
        self.assertFalse(at_snap.session_state["_sb_stack_rm_0"])
        self.assertFalse(at_snap.session_state["bs_stream_ctx_save_left"])
        self.assertNotIn("bs_stream_ctx_clear_left", at_snap.session_state)
        self.assertNotIn("percept_json_file_uploader", at_snap.session_state)
        self.assertNotIn("_clinician_notes_owner_id", at_snap.session_state)


class TestSantaRound2AuditRemediations(unittest.TestCase):
    """Contract regressions for Santa Round-2 dual-audit findings."""

    def test_demo_en_emr_extracts_real_amplitude_and_pw(self) -> None:
        """Gamma C1: EN EMR reads SensingChannel/Programs singular PW & amp."""
        demo_path = _DEMO_DIR / "demo_visit3_chronic_adbs.json"
        raw_bytes = demo_path.read_bytes()
        m = DataModel()
        m.load_and_process_data(raw_bytes, file_name=demo_path.name)
        en_emr = DataProcessor.generate_clinical_emr_note_summary(m)[
            "emr_plain_text"
        ]
        self.assertNotIn("Amplitude OFF -> OFF", en_emr)
        self.assertIn("3.50 mA", en_emr)
        self.assertIn("2.00 mA", en_emr)
        self.assertIn("PW: 60 us", en_emr)
        self.assertIn("Rate: 165 Hz", en_emr)

        # Also verify singular PulseWidthInMicroSecond in Programs branch
        prog_json = {
            "Groups": {
                "Initial": [
                    {
                        "GroupId": "GroupIdDef.GROUP_A",
                        "ActiveGroup": True,
                        "ProgramSettings": {
                            "RateInHertz": 130,
                            "LeftHemisphere": {
                                "Programs": [
                                    {
                                        "AmplitudeInMilliAmps": 2.4,
                                        "PulseWidthInMicroSecond": 60,
                                    }
                                ]
                            },
                        },
                    }
                ],
                "Final": [
                    {
                        "GroupId": "GroupIdDef.GROUP_A",
                        "ActiveGroup": True,
                        "ProgramSettings": {
                            "RateInHertz": 130,
                            "LeftHemisphere": {
                                "Programs": [
                                    {
                                        "AmplitudeInMilliAmps": 2.8,
                                        "PulseWidthInMicroSecond": 60,
                                    }
                                ]
                            },
                        },
                    }
                ],
            }
        }
        td = DataProcessor.compute_longitudinal_session_delta(
            raw_json=prog_json
        )["therapy_deltas"]
        self.assertEqual(td["Left"]["pw_us"], 60)
        self.assertAlmostEqual(td["Left"]["delta_amp_ma"], 0.4)

    def test_cross_patient_isolation_in_export_packet_tz_and_anonymous(
        self,
    ) -> None:
        """Gamma C2, H4, M7: zero leakage across patients & anonymous models."""
        from core.session_store import (
            KEY_DATA_SUMMARY_DRAFT_ENABLED,
            KEY_DATA_SUMMARY_DRAFT_LANG,
            KEY_DATA_SUMMARY_DRAFT_TEXT,
            KEY_DISPLAY_TZ_LABEL,
            KEY_DISPLAY_TZ_OFFSET_MIN,
            KEY_PATIENT_CLINICAL_NOTE,
            KEY_PATIENT_CLINICAL_TAGS,
            KEY_STREAMING_CLINICAL_FINDINGS,
            is_clinician_notes_owner_matching_model,
        )

        # Two distinct anonymous patients (both default to Unknown/undefined)
        raw_anon_a = json.dumps(
            {
                "SessionDate": "2026-01-10T10:00:00Z",
                "ProgrammerUtcOffset": "+02:00",
                "PatientInformation": {"Final": {}},
            }
        ).encode("utf-8")
        raw_anon_b = json.dumps(
            {
                "SessionDate": "2026-02-15T10:00:00Z",
                "ProgrammerUtcOffset": "-05:00",
                "PatientInformation": {"Final": {}},
            }
        ).encode("utf-8")
        m_a = DataModel()
        m_a.load_and_process_data(raw_anon_a, file_name="anon_a.json")
        m_b = DataModel()
        m_b.load_and_process_data(raw_anon_b, file_name="anon_b.json")
        self.assertIsNotNone(m_a.dataset_fingerprint)
        self.assertNotEqual(m_a.dataset_fingerprint, m_b.dataset_fingerprint)

        # Round-trip export_loaded_state / restore_loaded_state keeps fp
        saved_state = m_a.export_loaded_state()
        m_a_restored = DataModel()
        m_a_restored.restore_loaded_state(saved_state)
        self.assertEqual(
            m_a_restored.dataset_fingerprint, m_a.dataset_fingerprint
        )

        owner_a = (
            m_a.dataset_fingerprint,
            "Unknown",
            "Unknown",
            "undefined",
        )
        self.assertTrue(is_clinician_notes_owner_matching_model(owner_a, m_a))
        self.assertFalse(is_clinician_notes_owner_matching_model(owner_a, m_b))
        self.assertFalse(
            is_clinician_notes_owner_matching_model("Legacy|Unknown", m_b)
        )
        self.assertFalse(
            is_clinician_notes_owner_matching_model("undefined", m_b)
        )

        # Foreign session_state belonging to Patient A passed to Patient B export
        foreign_ss = {
            "_clinician_notes_owner_id": owner_a,
            "colorblind_safe_palette_toggle": True,
            "export_report_clinician_notes": "SECRET_PATIENT_A_NOTE",
            KEY_PATIENT_CLINICAL_TAGS: ["Dyskinesia"],
            KEY_PATIENT_CLINICAL_NOTE: "SECRET_PATIENT_A_FEELING",
            KEY_STREAMING_CLINICAL_FINDINGS: {
                "Left 0-2": {
                    "channel": "Left 0-2",
                    "med_state": "ON-Med",
                    "effect_ma": 1.5,
                    "se_ma": 3.0,
                    "se_type": "Dysarthria",
                    "note": "SECRET_STREAM_A",
                }
            },
            KEY_DATA_SUMMARY_DRAFT_ENABLED: True,
            KEY_DATA_SUMMARY_DRAFT_TEXT: "SECRET_DRAFT_A",
            KEY_DATA_SUMMARY_DRAFT_LANG: "EN",
            KEY_DISPLAY_TZ_OFFSET_MIN: 540,
            KEY_DISPLAY_TZ_LABEL: "Tokyo (UTC+09:00)",
            "_tw_table_Left": [
                {"Contact": "1A", "Effect_mA": 1.2, "SE_mA": 2.9}
            ],
        }
        pkt_b = ClinicalReportExporter.capture_detached_export_packet(
            model=m_b,
            export_context={"selected_data": []},
            session_state_mapping=foreign_ss,
        )
        self.assertEqual(pkt_b["clinician_notes"], "")
        self.assertTrue(pkt_b["ui_state"].get("colorblind_safe_palette_toggle"))
        self.assertNotIn(KEY_PATIENT_CLINICAL_NOTE, pkt_b["ui_state"])
        self.assertNotIn(KEY_STREAMING_CLINICAL_FINDINGS, pkt_b["ui_state"])
        self.assertNotIn(KEY_DATA_SUMMARY_DRAFT_TEXT, pkt_b["ui_state"])
        self.assertNotIn(KEY_DISPLAY_TZ_OFFSET_MIN, pkt_b["ui_state"])
        self.assertNotIn("_tw_table_Left", pkt_b["ui_state"])

        html_b = ClinicalReportExporter.generate_readonly_html_report(
            None,
            None,
            None,
            None,
            pkt_b["export_context"],
            clinician_notes=pkt_b["clinician_notes"],
            model=pkt_b["model"],
            ui_state=pkt_b["ui_state"],
            lang="en",
        ).decode("utf-8")
        for secret in (
            "SECRET_PATIENT_A_NOTE",
            "SECRET_PATIENT_A_FEELING",
            "SECRET_STREAM_A",
            "SECRET_DRAFT_A",
            "Tokyo (UTC+09:00)",
        ):
            self.assertNotIn(secret, html_b)

        # Direct EMR calls with foreign ui_state also block TZ + note leakage
        en_b = DataProcessor.generate_clinical_emr_note_summary(
            m_b, ui_state=foreign_ss
        )["emr_plain_text"]
        de_b = ClinicalReportExporter.generate_emr_clinical_note(
            m_b, lang="DE", ui_state=foreign_ss
        )
        self.assertNotIn("Tokyo", en_b)
        self.assertIn("UTC-05:00", en_b)
        self.assertNotIn("Tokyo", de_b)
        self.assertIn("UTC-05:00", de_b)

    def test_impedance_triage_alerts_empty_bipolar_sensight_and_raw_list(
        self,
    ) -> None:
        """Gamma C3: no false Intact/Normal on empty, firmware, or bipolar."""
        # 1. Empty Impedance [{}] / all-None monopolar -> Not recorded
        raw_empty_imp = json.dumps(
            {
                "Impedance": [
                    {
                        "ImpedanceStatus": "ImpedanceStatusDef.OK",
                        "Hemisphere": [
                            {
                                "Hemisphere": "HemisphereLocationDef.Left",
                                "SessionImpedance": {
                                    "Monopolar": [
                                        {
                                            "Electrode1": "Case",
                                            "Electrode2": "0",
                                            "ResultValue": None,
                                        }
                                    ]
                                },
                            }
                        ],
                    }
                ]
            }
        ).encode("utf-8")
        m_emp = DataModel()
        m_emp.load_and_process_data(raw_empty_imp, file_name="imp_emp.json")
        s_emp = m_emp.get_clinical_sidebar_summary()
        self.assertFalse(s_emp["hardware"]["impedance"]["available"])
        en_emp = DataProcessor.generate_clinical_emr_note_summary(m_emp)[
            "emr_plain_text"
        ]
        de_emp = ClinicalReportExporter.generate_emr_clinical_note(
            m_emp, lang="DE"
        )
        self.assertIn("No electrode impedance measurements recorded", en_emp)
        self.assertIn("Nicht gemessen", de_emp)
        self.assertNotIn("Regelrecht", de_emp)

        # 2. Firmware INVESTIGATE with normal monopolar -> ALERT (not Intact)
        raw_fw_flag = json.dumps(
            {
                "Impedance": [
                    {
                        "ImpedanceStatus": "ImpedanceStatusDef.INVESTIGATE",
                        "Hemisphere": [
                            {
                                "Hemisphere": "HemisphereLocationDef.Left",
                                "SessionImpedance": {
                                    "Monopolar": [
                                        {
                                            "Electrode1": "Case",
                                            "Electrode2": "0",
                                            "ResultValue": 1000,
                                        }
                                    ]
                                },
                            }
                        ],
                    }
                ]
            }
        ).encode("utf-8")
        m_fw = DataModel()
        m_fw.load_and_process_data(raw_fw_flag, file_name="imp_fw.json")
        de_fw = ClinicalReportExporter.generate_emr_clinical_note(
            m_fw, lang="DE"
        )
        en_fw = DataProcessor.generate_clinical_emr_note_summary(m_fw)[
            "emr_plain_text"
        ]
        self.assertIn("AUFFÄLLIG (1,000–1,000 Ω; INVESTIGATE)", de_fw)
        self.assertNotIn("Regelrecht", de_fw)
        self.assertIn("[ALERT]", en_fw)
        self.assertNotIn("within normal clinical range", en_fw)

        # 3. Firmware INVESTIGATE with no numeric measurements -> ALERT
        raw_fw_only = json.dumps(
            {
                "Impedance": [
                    {"ImpedanceStatus": "ImpedanceStatusDef.INVESTIGATE"}
                ]
            }
        ).encode("utf-8")
        m_fwo = DataModel()
        m_fwo.load_and_process_data(raw_fw_only, file_name="imp_fwo.json")
        en_fwo = ClinicalReportExporter.generate_emr_clinical_note(
            m_fwo, lang="EN"
        )
        self.assertIn("ALERT (INVESTIGATE)", en_fwo)

        # 4. Bipolar-only open circuit + non-dict + non-numeric + empty hemi
        raw_bi_open = json.dumps(
            {
                "LeadConfiguration": {
                    "Final": [
                        {
                            "Hemisphere": "HemisphereLocationDef.Left",
                            "Model": "LeadModelDef.B33005",
                        }
                    ]
                },
                "Impedance": [
                    {
                        "ImpedanceStatus": "ImpedanceStatusDef.OK",
                        "Hemisphere": [
                            {
                                "Hemisphere": "",
                                "SessionImpedance": {
                                    "Monopolar": [
                                        {
                                            "Electrode1": "Sensight_0",
                                            "Electrode2": "Case",
                                            "ResultValue": 15000,
                                        }
                                    ],
                                    "Bipolar": [
                                        "bad_entry",
                                        {
                                            "Electrode1": "0",
                                            "Electrode2": "1",
                                            "ResultValue": None,
                                        },
                                        {
                                            "Electrode1": "0",
                                            "Electrode2": "1",
                                            "ResultValue": 15000,
                                        },
                                    ],
                                },
                            },
                            {
                                "Hemisphere": "HemisphereLocationDef.Left",
                                "SessionImpedance": {
                                    "Monopolar": [
                                        {
                                            "Electrode1": "Case",
                                            "Electrode2": "Sensight_0",
                                            "ResultValue": 300,
                                        }
                                    ],
                                    "Bipolar": [
                                        {
                                            "Electrode1": "0",
                                            "Electrode2": "1",
                                            "ResultValue": 1000,
                                        }
                                    ],
                                },
                            },
                        ],
                    }
                ],
            }
        ).encode("utf-8")
        m_bi = DataModel()
        m_bi.load_and_process_data(raw_bi_open, file_name="imp_bi.json")
        imp_bi = m_bi.get_clinical_sidebar_summary()["hardware"]["impedance"]
        self.assertEqual(imp_bi["status"], "ALERT")
        # SenSight 350 Ohm short threshold caught 300 Ohm + Case in E2 + bipolar
        self.assertTrue(
            any("?:0 (15,000 Ω)" in x for x in imp_bi["flagged_contacts"])
        )
        self.assertTrue(
            any("?:0–1 (15,000 Ω)" in x for x in imp_bi["flagged_contacts"])
        )
        self.assertTrue(
            any("L:0 (300 Ω)" in x for x in imp_bi["flagged_contacts"])
        )

        # 5. Bipolar-only normal -> Intact (no bogus "(OK)"), bipolar-only open -> ALERT
        raw_bi_ok = json.dumps(
            {
                "Impedance": [
                    {
                        "ImpedanceStatus": "ImpedanceStatusDef.OK",
                        "Hemisphere": [
                            {
                                "Hemisphere": "HemisphereLocationDef.Left",
                                "SessionImpedance": {
                                    "Bipolar": [
                                        {
                                            "Electrode1": "0",
                                            "Electrode2": "1",
                                            "ResultValue": 1000,
                                        }
                                    ]
                                },
                            }
                        ],
                    }
                ]
            }
        ).encode("utf-8")
        m_bi_ok = DataModel()
        m_bi_ok.load_and_process_data(raw_bi_ok, file_name="imp_bi_ok.json")
        emr_bi_ok = ClinicalReportExporter.generate_emr_clinical_note(
            m_bi_ok, lang="EN"
        )
        self.assertIn("Impedances: Intact", emr_bi_ok)
        self.assertNotIn("Intact (OK)", emr_bi_ok)

        # 6. Raw Impedance list directly into compute_longitudinal_session_delta
        raw_imp_list = [
            {
                "ImpedanceStatus": "ImpedanceStatusDef.OK",
                "Hemisphere": [
                    {
                        "Hemisphere": "HemisphereLocationDef.Left",
                        "SessionImpedance": {
                            "Monopolar": [
                                {
                                    "Electrode1": "Case",
                                    "Electrode2": "0",
                                    "ResultValue": 15000,
                                }
                            ]
                        },
                    }
                ],
            }
        ]
        ld_raw = DataProcessor.compute_longitudinal_session_delta(
            impedance_data=raw_imp_list
        )
        self.assertTrue(ld_raw["flagged_impedance_contacts"])
        self.assertEqual(ld_raw["tested_monopolar_contacts"], 1)

        # 7. Visit with clinical_triage=None safely skipped
        ld_none_ct = DataProcessor.compute_longitudinal_session_delta(
            impedance_data={
                "visits": [
                    {"SessionDate": "2026-01-01", "clinical_triage": None}
                ]
            }
        )
        self.assertEqual(ld_none_ct["tested_monopolar_contacts"], 0)

    def test_explicit_null_and_nondict_json_resilience(self) -> None:
        """Gamma H5: explicit JSON null and non-dict root never crash."""
        from model import _parse_json_bytes

        self.assertEqual(_parse_json_bytes(b"[1, 2, 3]"), {})
        self.assertEqual(_parse_json_bytes(b"null"), {})

        null_payload_1 = json.dumps(
            {
                "PatientInformation": None,
                "DeviceInformation": {
                    "Final": {"NeurostimulatorLocation": None}
                },
                "LeadConfiguration": {"Final": [{"Hemisphere": None}]},
                "DiagnosticData": {
                    "LFPTrendLogs": {
                        "HemisphereLocationDef.Left": {
                            "2026-01-01": None,
                            "2026-01-02": [
                                {
                                    "DateTime": "2026-01-02T08:00:00Z",
                                    "LFP": 500,
                                    "AmplitudeInMilliAmps": 2.0,
                                }
                            ],
                        }
                    }
                },
                "GroupHistory": None,
            }
        ).encode("utf-8")
        null_payload_2 = json.dumps(
            {
                "PatientInformation": {"Final": None, "Initial": None},
                "DiagnosticData": {
                    "LFPTrendLogs": {
                        "HemisphereLocationDef.Left": {
                            "2026-01-02": None,
                        }
                    }
                },
            }
        ).encode("utf-8")
        m_null = DataModel()
        m_null.load_and_process_multi(
            [null_payload_1, null_payload_2], ["n1.json", "n2.json"]
        )
        self.assertTrue(m_null.get_group_history().empty)

        # Malformed GroupHistory with None session/groups/ps/sc/fields
        m_null._json_data["GroupHistory"] = [
            None,
            {"SessionDate": "2026-01-01", "Groups": None},
            {
                "SessionDate": "2026-01-02",
                "Groups": [
                    {
                        "ActiveGroup": True,
                        "ProgramSettings": None,
                    },
                    {
                        "ActiveGroup": True,
                        "ProgramSettings": {"SensingChannel": None},
                    },
                    {
                        "ActiveGroup": True,
                        "ProgramSettings": {
                            "SensingChannel": [
                                None,
                                {
                                    "HemisphereLocation": None,
                                    "Channel": None,
                                    "UpperLfpThreshold": 200,
                                    "LowerLfpThreshold": 100,
                                },
                            ]
                        },
                    },
                ],
            },
        ]
        thrs = m_null.get_lfp_threshold_in_active_group()
        self.assertEqual(len(thrs), 1)
        gh_df = m_null.get_group_history()
        self.assertFalse(gh_df.empty)

        # Timeline null guards
        self.assertEqual(DataProcessor.prepare_lfp_plot_data(None), [])
        tl_res = DataProcessor.prepare_lfp_plot_data(
            {
                "HemisphereLocationDef.Left": {
                    "2026-01-02": [
                        {
                            "DateTime": "2026-01-02T08:00:00Z",
                            "LFP": 500,
                            "AmplitudeInMilliAmps": 2.0,
                        }
                    ]
                }
            },
            active_threshold=[None, {"HemisphereLocation": None}],
            raw_json={
                "DiagnosticData": "bad",
                "Groups": {
                    "Final": [
                        {
                            "GroupId": "A",
                            "ActiveGroup": True,
                            "ProgramSettings": {
                                "SensingChannel": None,
                                "SensingBlanking": None,
                            },
                        }
                    ]
                },
            },
        )
        self.assertEqual(len(tl_res), 1)

        # Explicit SensingBlanking=None inside get_adaptive_mode_for_hemi
        mode_none = DataProcessor.get_adaptive_mode_for_hemi(
            {
                "ProgramSettings": {
                    "SensingChannel": [
                        {
                            "HemisphereLocation": "HemisphereLocationDef.Left",
                            "AdaptiveTherapyStatus": "",
                        }
                    ],
                    "SensingBlanking": None,
                }
            },
            "Left",
        )
        self.assertEqual(mode_none, "nonadaptive")

        # export_context={"precomputed_plot_data": None}
        emr_null_pre = DataProcessor.generate_clinical_emr_note_summary(
            m_null, export_context={"precomputed_plot_data": None}
        )
        self.assertIn("SUMMARY NOTE", emr_null_pre["emr_plain_text"])

    def test_config_tz_bounds_cache_and_none_filtering(self) -> None:
        """Gamma H6, M8, L11, L12 + Delta M2."""
        from core.config import (
            combine_clinician_and_patient_context_notes,
            is_non_assignable_widget_state_key,
            resolve_summary_lfp_plot_data,
            resolve_summary_timezone_info,
            summarize_model_events_and_modalities,
        )

        # Same-source TZ offset + label, plus [-720, 840] range guard
        fake_m = SimpleNamespace(
            resolve_display_timezone=lambda _mode: (60, "UTC+01:00")
        )
        self.assertEqual(
            resolve_summary_timezone_info(
                fake_m,
                export_context={"display_tz_offset_min": 120},
                ui_state={"_dbs_display_tz_label": "Tokyo (UTC+09:00)"},
            ),
            (120, "UTC+02:00"),
        )
        # Out-of-range offset falls back cleanly to model without OverflowError
        self.assertEqual(
            resolve_summary_timezone_info(
                fake_m,
                export_context={
                    "display_tz_offset_min": 10**12,
                    "display_tz_label": "Bogus",
                },
                ui_state={"_dbs_display_tz_offset_min": -900},
            ),
            (60, "UTC+01:00"),
        )

        # resolve_summary_lfp_plot_data rejects utc_offset_minutes=None for non-0,
        # bool, and non-int values without crashing
        recomputed = [{"hemisphere": "Left", "utc_offset_minutes": 120}]
        m_tl = SimpleNamespace(
            _json_data={"DiagnosticData": {"LFPTrendLogs": {"Left": {}}}},
            get_data=lambda _mod, utc_offset_minutes=0: recomputed,
        )
        self.assertEqual(
            resolve_summary_lfp_plot_data(
                m_tl, {"lfp_timeline": [{"hemisphere": "Left"}]}, 120
            ),
            recomputed,
        )
        self.assertEqual(
            resolve_summary_lfp_plot_data(
                m_tl,
                {"lfp_timeline": [{"utc_offset_minutes": True}]},
                120,
            ),
            recomputed,
        )
        self.assertEqual(
            resolve_summary_lfp_plot_data(
                m_tl,
                {"lfp_timeline": [{"utc_offset_minutes": "bad"}]},
                120,
            ),
            recomputed,
        )

        # None filtering in tags & modalities
        self.assertEqual(
            combine_clinician_and_patient_context_notes("", [None, "Good"], ""),
            "Status: Good",
        )
        mods, _ = summarize_model_events_and_modalities(
            SimpleNamespace(data_summary=[None, "Impedance", ""])
        )
        self.assertEqual(mods, ["Impedance"])

        # Non-assignable widget keys cover streaming buttons & file uploaders
        for k_na in (
            "bs_stream_ctx_save_left",
            "bs_stream_ctx_clear_left",
            "percept_json_file_uploader",
            "file_uploader",
        ):
            self.assertTrue(is_non_assignable_widget_state_key(k_na, True))

    def test_mapping_proxy_archived_mcr_inactive_groups_and_multiline_notes(
        self,
    ) -> None:
        """Gamma M9, M10, L13: MappingProxyType, archived MCR, ActiveGroup=False."""
        from types import MappingProxyType
        from core.session_store import (
            KEY_DATA_SUMMARY_DRAFT_ENABLED,
            KEY_DATA_SUMMARY_DRAFT_LANG,
            KEY_DATA_SUMMARY_DRAFT_TEXT,
        )

        # ActiveGroup: False on all groups -> active_group is None (M10)
        raw_inact = json.dumps(
            {
                "Groups": {
                    "Final": [
                        {
                            "GroupId": "GroupIdDef.GROUP_A",
                            "ActiveGroup": False,
                            "ProgramSettings": {"RateInHertz": 130},
                        }
                    ]
                }
            }
        ).encode("utf-8")
        m_inact = DataModel()
        m_inact.load_and_process_data(raw_inact, file_name="inact.json")
        self.assertIsNone(
            m_inact.get_clinical_sidebar_summary()["therapy"]["active_group"]
        )

        # MappingProxyType ui_state + archived_mcr_data + empty hemispheres skip
        # + multiline notes indentation
        ui_proxy = MappingProxyType(
            {
                "commonsense_ui_lang": "de",
                KEY_DATA_SUMMARY_DRAFT_ENABLED: True,
                KEY_DATA_SUMMARY_DRAFT_TEXT: "CUSTOM_PROXY_DRAFT_DE",
                KEY_DATA_SUMMARY_DRAFT_LANG: "DE",
            }
        )
        html_proxy = ClinicalReportExporter.generate_readonly_html_report(
            None,
            None,
            None,
            None,
            {"selected_data": []},
            model=m_inact,
            ui_state=ui_proxy,
        ).decode("utf-8")
        self.assertIn('lang="de"', html_proxy)
        self.assertIn("CUSTOM_PROXY_DRAFT_DE", html_proxy)

        precomp_arch = {
            "mcr": {"empty_first": {"hemispheres": {}}},
            "BrainSense Survey": {
                "mcr_data": {"hemispheres": {}},
                "archived_mcr_data": {
                    "hemispheres": {
                        "Left": {
                            "protocol_id": "exp_v1",
                            "methods": {
                                "behnke_ring_normalized": {
                                    "status": "available",
                                    "unique_top_contact": "2",
                                }
                            },
                        }
                    }
                },
            },
        }
        de_arch = ClinicalReportExporter.generate_emr_clinical_note(
            m_inact,
            export_context=MappingProxyType(
                {"precomputed_plot_data": precomp_arch}
            ),
            clinician_notes="Line one\nLine two",
            lang="DE",
            ui_state=MappingProxyType({}),
        )
        self.assertIn("exp_v1", de_arch)
        self.assertIn("  Line one\n  Line two", de_arch)

        en_arch = DataProcessor.generate_clinical_emr_note_summary(
            m_inact,
            export_context={"precomputed_plot_data": precomp_arch},
            clinician_notes="Line one\nLine two",
        )["emr_plain_text"]
        self.assertIn("exp_v1", en_arch)
        self.assertIn("   Line one\n   Line two", en_arch)

    def test_streaming_empty_save_immediate_warning_and_draft_single_capture(
        self,
    ) -> None:
        """Delta M1 & M3: immediate empty-save feedback + single capture in draft."""
        from core.config import compute_text_digest
        from streamlit.testing.v1 import AppTest

        ch_slug = f"left_0_2_{compute_text_digest('Left 0-2')[:8]}"

        def _streaming_capture_app() -> None:
            import streamlit as _st
            from view import DataView as _DV

            _DV._render_streaming_clinical_findings_panel(
                ["Left 0-2"], key_prefix="t_bs"
            )
            _st.session_state["_rendered_ok"] = True

        at_s = AppTest.from_function(
            _streaming_capture_app, default_timeout=60
        ).run()
        self.assertEqual([e.message for e in at_s.exception], [])
        # Click Update Data Summary with all inputs empty -> immediate warning!
        at_s.button(key=f"t_bs_stream_ctx_save_{ch_slug}").click().run()
        self.assertEqual([e.message for e in at_s.exception], [])
        caps_1 = [c.value for c in at_s.caption]
        self.assertTrue(
            any("Enter Effect/Side-Effect mA" in c for c in caps_1),
            f"Expected immediate empty warning, got: {caps_1}",
        )
        # Edit Effect Onset -> on_change clears the empty flash immediately!
        at_s.number_input(key=f"t_bs_stream_ctx_eff_{ch_slug}").set_value(
            1.6
        ).run()
        caps_2 = [c.value for c in at_s.caption]
        self.assertFalse(
            any("Enter Effect/Side-Effect mA" in c for c in caps_2),
            f"Expected flash cleared on edit, got: {caps_2}",
        )
        # Click save -> persists & shows Saved confirmation
        at_s.button(key=f"t_bs_stream_ctx_save_{ch_slug}").click().run()
        caps_3 = [c.value for c in at_s.caption]
        self.assertTrue(any("Saved & synced" in c for c in caps_3))

        # Delta M3: steady-state rerun with Edit Summary Draft ON calls
        # capture_detached_export_packet only ONCE (not twice).
        def _draft_perf_app() -> None:
            import json as _json
            import streamlit as _st
            from core.report_exporter import ClinicalReportExporter as _CRE
            from model import DataModel as _DM
            from view import DataView as _DV

            m = _DM()
            m.load_and_process_data(
                _json.dumps({"SessionDate": "2026-01-10T10:00:00Z"}).encode(),
                file_name="perf.json",
            )
            calls = []
            orig_desc = _CRE.__dict__["capture_detached_export_packet"]
            orig_fn = orig_desc.__func__

            def _counted_cap(cls, *args, **kwargs):
                calls.append(1)
                return orig_fn(cls, *args, **kwargs)

            _CRE.capture_detached_export_packet = classmethod(_counted_cap)
            try:
                _DV().display_bottom_export_report_section(
                    m,
                    {
                        "selected_data": ["Impedance"],
                        "precomputed_plot_data": {},
                    },
                )
            finally:
                _CRE.capture_detached_export_packet = orig_desc
            _st.session_state["_cap_calls"] = len(calls)

        at_p = AppTest.from_function(_draft_perf_app, default_timeout=60).run()
        self.assertEqual([e.message for e in at_p.exception], [])
        self.assertEqual(at_p.session_state["_cap_calls"], 1)
        # First toggle ON seeds draft -> 2 calls (initial + seed refresh)
        at_p.toggle(key="_dbs_data_summary_draft_enabled").set_value(True).run()
        self.assertEqual([e.message for e in at_p.exception], [])
        self.assertEqual(at_p.session_state["_cap_calls"], 2)
        # Steady-state rerun with draft already populated -> ONLY 1 call!
        at_p.text_area(key="_dbs_data_summary_draft_text").set_value(
            "Edited clinician draft"
        ).run()
        self.assertEqual([e.message for e in at_p.exception], [])
        self.assertEqual(at_p.session_state["_cap_calls"], 1)


class TestSantaRound3AuditRemediations(unittest.TestCase):
    """Adversarial regression suite for Santa Round-3 (Epsilon + Zeta)."""

    def test_cross_patient_phi_isolation_in_view_and_packet_without_owner_id(
        self,
    ) -> None:
        """E-C1, E-C2, E-H1, E-M1, Zeta L3: airtight PHI isolation."""
        from streamlit.testing.v1 import AppTest
        from core.session_store import (
            KEY_ACTIVE_DATASET_FP,
            KEY_DATA_SUMMARY_DRAFT_ENABLED,
            KEY_DATA_SUMMARY_DRAFT_TEXT,
            KEY_DISPLAY_TZ_LABEL,
            KEY_DISPLAY_TZ_OFFSET_MIN,
            KEY_PATIENT_CLINICAL_NOTE,
            KEY_PATIENT_CLINICAL_TAGS,
            KEY_RESIDENCY_AWAKE_HOURS,
            KEY_STREAMING_CLINICAL_FINDINGS,
            KEY_STREAMING_TITRATION_CACHE,
            is_clinician_notes_owner_matching_model,
            is_patient_scoped_ui_state_key,
        )

        # Zeta L3: _uploader_widget_gen excluded from exportable UI state
        exp_clean = ClinicalReportExporter.collect_exportable_ui_state(
            {"_uploader_widget_gen": 3, "colorblind_safe_palette_toggle": True}
        )
        self.assertNotIn("_uploader_widget_gen", exp_clean)
        self.assertTrue(exp_clean["colorblind_safe_palette_toggle"])

        # is_patient_scoped_ui_state_key covers all patient-scoped patterns
        for k_yes in (
            KEY_PATIENT_CLINICAL_NOTE,
            "_tw_table_Left",
            "lfp_adbs_res_patient_ctx_note",
            "lfp_adbs_res_sleep_fit_msg",
            "lfp_adbs_res_wake_hour",
            "lfp_adbs_res_bedtime_hour",
            "_data_summary_draft_reset_btn",
        ):
            self.assertTrue(is_patient_scoped_ui_state_key(k_yes))
        self.assertFalse(
            is_patient_scoped_ui_state_key("colorblind_safe_palette_toggle")
        )

        raw_a = json.dumps(
            {
                "SessionDate": "2026-01-10T10:00:00Z",
                "PatientInformation": {
                    "Final": {
                        "PatientFirstName": "Alice",
                        "PatientLastName": "Alpha",
                        "PatientId": "PAT-A",
                    }
                },
            }
        ).encode("utf-8")
        raw_b = json.dumps(
            {
                "SessionDate": "2026-02-15T10:00:00Z",
                "PatientInformation": {
                    "Final": {
                        "PatientFirstName": "Bob",
                        "PatientLastName": "Beta",
                        "PatientId": "PAT-B",
                    }
                },
            }
        ).encode("utf-8")
        raw_anon = json.dumps(
            {
                "SessionDate": "2026-03-01T10:00:00Z",
                "PatientInformation": {"Final": {}},
            }
        ).encode("utf-8")
        m_a = DataModel()
        m_a.load_and_process_data(raw_a, file_name="pat_a.json")
        m_b = DataModel()
        m_b.load_and_process_data(raw_b, file_name="pat_b.json")
        m_anon = DataModel()
        m_anon.load_and_process_data(raw_anon, file_name="anon_b.json")

        # E-M1: anonymous owner tuple with owner_fp=None must NEVER match!
        self.assertFalse(
            is_clinician_notes_owner_matching_model(
                (None, "Unknown", "Unknown", "undefined"), m_anon
            )
        )

        # E-C2 & E-H1: capture_detached_export_packet WITHOUT _clinician_notes_owner_id
        # but WITH Patient A's KEY_ACTIVE_DATASET_FP blocks ALL Patient A PHI!
        st_a_no_owner = {
            KEY_ACTIVE_DATASET_FP: m_a.dataset_fingerprint,
            "export_report_clinician_notes": "SECRET_CLINICIAN_NOTE_A",
            KEY_PATIENT_CLINICAL_NOTE: "SECRET_PATIENT_NOTE_A",
            KEY_PATIENT_CLINICAL_TAGS: ["Dyskinesia"],
            "lfp_adbs_res_patient_ctx_note": "SECRET_WIDGET_NOTE_A",
            "lfp_adbs_res_patient_ctx_tags": ["Dyskinesia"],
            "lfp_adbs_res_wake_hour": 6,
            "lfp_adbs_res_sleep_fit_msg": "SECRET_FIT_A",
            KEY_STREAMING_CLINICAL_FINDINGS: {
                "Left 0-2": {"med_state": "ON", "note": "SECRET_STREAM_A"}
            },
            KEY_STREAMING_TITRATION_CACHE: {
                "Left 0-2": {"baseline_ma": 0.0, "max_tested_ma": 3.0}
            },
            KEY_DATA_SUMMARY_DRAFT_ENABLED: True,
            KEY_DATA_SUMMARY_DRAFT_TEXT: "SECRET_DRAFT_A",
            KEY_DISPLAY_TZ_OFFSET_MIN: 480,
            KEY_DISPLAY_TZ_LABEL: "UTC+08:00",
            KEY_RESIDENCY_AWAKE_HOURS: (6, 20),
            "_tw_table_Left": [
                {"Contact": "1A", "Effect_mA": 1.2, "SE_mA": 2.9}
            ],
            "_tw_table_Left__owner_fp": m_a.dataset_fingerprint,
            "_active_aggrid_selections": {
                "LFP": [{"Event": "SECRET_AGGRID_A"}]
            },
            "colorblind_safe_palette_toggle": True,
        }
        pkt_b = ClinicalReportExporter.capture_detached_export_packet(
            model=m_b,
            export_context={"selected_data": ["LFP Timeline"]},
            session_state_mapping=st_a_no_owner,
        )
        self.assertEqual(pkt_b["clinician_notes"], "")
        self.assertEqual(pkt_b["aggrid_selected_rows"], {})
        self.assertTrue(pkt_b["ui_state"].get("colorblind_safe_palette_toggle"))
        blob_ui = json.dumps(pkt_b["ui_state"])
        for secret in (
            "SECRET_CLINICIAN_NOTE_A",
            "SECRET_PATIENT_NOTE_A",
            "SECRET_WIDGET_NOTE_A",
            "SECRET_FIT_A",
            "SECRET_STREAM_A",
            "SECRET_DRAFT_A",
            "UTC+08:00",
            "Dyskinesia",
            "_tw_table_Left",
        ):
            self.assertNotIn(secret, blob_ui)

        # Same-patient without owner_id + _dataset_fingerprint fallback matches
        m_a_priv = SimpleNamespace(
            _dataset_fingerprint=m_a.dataset_fingerprint,
            patient_info=m_a.patient_info,
            dev_info=m_a.dev_info,
        )
        pkt_a_ok = ClinicalReportExporter.capture_detached_export_packet(
            model=m_a_priv,
            export_context={"selected_data": ["LFP Timeline"]},
            session_state_mapping=st_a_no_owner,
        )
        self.assertEqual(pkt_a_ok["clinician_notes"], "SECRET_CLINICIAN_NOTE_A")
        self.assertIn("LFP", pkt_a_ok["aggrid_selected_rows"])

        # E-C1: view.display_bottom_export_report_section switching A -> B
        # evicts ALL Patient A patient-scoped keys & aggrid before stamping B!
        def _switch_a_to_b_app() -> None:
            import json as _json
            from types import SimpleNamespace as _NS
            import streamlit as _st
            from core.session_store import (
                KEY_ACTIVE_DATASET_FP as _KFP,
                KEY_DATA_SUMMARY_DRAFT_ENABLED as _KDE,
                KEY_DATA_SUMMARY_DRAFT_TEXT as _KDT,
                KEY_DISPLAY_TZ_OFFSET_MIN as _KTZ,
                KEY_PATIENT_CLINICAL_NOTE as _KPN,
                KEY_PATIENT_CLINICAL_TAGS as _KPT,
            )
            from model import DataModel as _DM
            from view import DataView as _DV

            m_b_loc = _DM()
            m_b_loc.load_and_process_data(
                _json.dumps(
                    {
                        "SessionDate": "2026-02-15T10:00:00Z",
                        "PatientInformation": {
                            "Final": {
                                "PatientFirstName": "Bob",
                                "PatientLastName": "Beta",
                                "PatientId": "PAT-B",
                            }
                        },
                    }
                ).encode("utf-8"),
                file_name="pat_b.json",
            )
            if not _st.session_state.get("_run_step2"):
                # Pre-populate Patient A state directly (bypassing sync_dataset_fp)
                _st.session_state[_KFP] = (("pat_a.json", 10, "fp_a"),)
                _st.session_state["_clinician_notes_owner_id"] = (
                    (("pat_a.json", 10, "fp_a"),),
                    "Alice",
                    "Alpha",
                    "PAT-A",
                )
                _st.session_state["export_report_clinician_notes"] = "SECRET_A"
                _st.session_state[_KPN] = "SECRET_NOTE_A"
                _st.session_state[_KPT] = ["Dyskinesia"]
                _st.session_state["lfp_adbs_res_patient_ctx_note"] = (
                    "SECRET_W_A"
                )
                _st.session_state[_KDE] = True
                _st.session_state[_KDT] = "SECRET_DRAFT_A"
                _st.session_state[_KTZ] = 480
                _st.session_state["_active_aggrid_selections"] = {
                    "k": ["SECRET_AG"]
                }
                _st.session_state["colorblind_safe_palette_toggle"] = True
                _DV().display_bottom_export_report_section(
                    m_b_loc, {"selected_data": ["LFP Timeline"]}
                )
                _st.session_state["_run_step2"] = True
            else:
                # 2nd run: exercise model_fp=None + prev_matches_model=False
                m_no_fp = _NS(
                    patient_info={
                        "First Name": "Cara",
                        "Last Name": "Gamma",
                        "Patient ID": "PAT-C",
                    },
                    dev_info={},
                    _akku_info={},
                    _lead_config_info={},
                    _json_data={},
                )
                _DV().display_bottom_export_report_section(
                    m_no_fp, {"selected_data": ["LFP Timeline"]}
                )
                _st.session_state["_c_owner"] = _st.session_state[
                    "_clinician_notes_owner_id"
                ]

        at_sw = AppTest.from_function(
            _switch_a_to_b_app, default_timeout=60
        ).run()
        self.assertEqual([e.message for e in at_sw.exception], [])
        self.assertNotIn(KEY_PATIENT_CLINICAL_NOTE, at_sw.session_state)
        self.assertNotIn("lfp_adbs_res_patient_ctx_note", at_sw.session_state)
        self.assertNotIn("_active_aggrid_selections", at_sw.session_state)
        self.assertNotIn(KEY_DISPLAY_TZ_OFFSET_MIN, at_sw.session_state)
        self.assertEqual(
            at_sw.session_state["export_report_clinician_notes"], ""
        )
        # 2nd run: Cara (model_fp=None) does NOT inherit Patient A's KEY_ACTIVE_DATASET_FP
        at_sw.run()
        self.assertEqual([e.message for e in at_sw.exception], [])
        self.assertIsNone(at_sw.session_state["_c_owner"][0])

    def test_impedance_triage_and_device_lead_clinical_safety_contracts(
        self,
    ) -> None:
        """E-C3, E-C4, E-M2, E-L2: SenSight 350 Ohm, Case-in-E2, INVESTIGATE, bipolar."""
        # 1. SenSight B33005 300 Ohm monopolar + bipolar short + Case in E2
        #    + empty hemisphere open/short/elevated + bool/NaN/Inf ResultValue
        sensight_payload = {
            "LeadConfiguration": {
                "Final": [
                    {
                        "Hemisphere": "HemisphereLocationDef.Left",
                        "Model": "LeadModelDef.B33005",
                    }
                ]
            },
            "Impedance": [
                {
                    "ImpedanceStatus": "ImpedanceStatusDef.OK",
                    "Hemisphere": [
                        {
                            "Hemisphere": "HemisphereLocationDef.Left",
                            "SessionImpedance": {
                                "Monopolar": [
                                    {
                                        "Electrode1": "ElectrodeDef.Sensight_0",
                                        "Electrode2": "ElectrodeDef.Case",
                                        "ResultValue": 15000,
                                    },
                                    {
                                        "Electrode1": "ElectrodeDef.Case",
                                        "Electrode2": "ElectrodeDef.Sensight_1",
                                        "ResultValue": 300,
                                    },
                                    {
                                        "Electrode1": "ElectrodeDef.Case",
                                        "Electrode2": "ElectrodeDef.Sensight_2",
                                        "ResultValue": True,
                                    },
                                ],
                                "Bipolar": [
                                    {
                                        "Electrode1": "ElectrodeDef.Sensight_0",
                                        "Electrode2": "ElectrodeDef.Sensight_1",
                                        "ResultValue": 300,
                                    },
                                    {
                                        "Electrode1": "ElectrodeDef.Sensight_0",
                                        "Electrode2": "ElectrodeDef.Sensight_3",
                                        "ResultValue": 15000,
                                    },
                                    {
                                        "Electrode1": "ElectrodeDef.Sensight_1",
                                        "Electrode2": "ElectrodeDef.Sensight_2",
                                        "ResultValue": True,
                                    },
                                    {
                                        "Electrode1": "ElectrodeDef.Sensight_2",
                                        "Electrode2": "ElectrodeDef.Sensight_3",
                                        "ResultValue": "bad",
                                    },
                                ],
                            },
                        },
                        {
                            "Hemisphere": "",
                            "SessionImpedance": {
                                "Monopolar": [
                                    {
                                        "Electrode1": "Case",
                                        "Electrode2": "0",
                                        "ResultValue": 15000,
                                    },
                                    {
                                        "Electrode1": "Case",
                                        "Electrode2": "1",
                                        "ResultValue": 100,
                                    },
                                    {
                                        "Electrode1": "Case",
                                        "Electrode2": "2",
                                        "ResultValue": 3500,
                                    },
                                    {
                                        "Electrode1": "Case",
                                        "Electrode2": "3",
                                        "ResultValue": 1000,
                                    },
                                    {
                                        "Electrode1": "Case",
                                        "Electrode2": "4",
                                        "ResultValue": None,
                                    },
                                ]
                            },
                        },
                    ],
                }
            ],
        }
        m_ss = DataModel()
        m_ss.load_and_process_data(
            json.dumps(sensight_payload).encode("utf-8"), file_name="ss.json"
        )
        # Inject float('nan') and float('inf') in-memory to exercise non-finite guards
        m_ss._json_data["Impedance"][0]["Hemisphere"][0]["SessionImpedance"][
            "Monopolar"
        ].extend(
            [
                {
                    "Electrode1": "Case",
                    "Electrode2": "3",
                    "ResultValue": float("nan"),
                },
                {
                    "Electrode1": "Case",
                    "Electrode2": "3",
                    "ResultValue": float("inf"),
                },
            ]
        )
        m_ss._json_data["Impedance"][0]["Hemisphere"][0]["SessionImpedance"][
            "Bipolar"
        ].append(
            {
                "Electrode1": "0",
                "Electrode2": "3",
                "ResultValue": float("inf"),
            }
        )
        triage = m_ss.get_clinical_triage_alerts()
        imp_al = [a for a in triage["alerts"] if a["category"] == "impedance"]
        self.assertEqual(len(imp_al), 1)
        self.assertIn("L:0 (15,000 Ω)", imp_al[0]["detail"])
        self.assertNotIn("L:CASE", imp_al[0]["detail"])
        self.assertIn("Short (<350 Ω)", imp_al[0]["detail"])
        self.assertIn("L:1 (300 Ω)", imp_al[0]["detail"])
        self.assertIn("?:0 (15,000 Ω)", imp_al[0]["detail"])
        self.assertIn("0", triage["flagged_contacts_by_hemi"]["Left"])
        self.assertNotIn("CASE", triage["flagged_contacts_by_hemi"]["Left"])

        # E-L2 & E-C4: DeviceLeadProcessor triage quotes <350 Ω for SenSight
        proc_ss = DataProcessor.process_impedance_data(
            m_ss._json_data["Impedance"], raw_json=m_ss._json_data
        )
        self.assertEqual(proc_ss["clinical_triage"]["severity"], "critical")
        self.assertIn("(<350 Ω)", proc_ss["clinical_triage"]["summary_note"])

        # 2. SenSight bipolar-only 300 Ohm short caught in DeviceLeadProcessor
        bi_short_json = {
            "LeadConfiguration": sensight_payload["LeadConfiguration"],
            "Impedance": [
                {
                    "ImpedanceStatus": "ImpedanceStatusDef.OK",
                    "Hemisphere": [
                        {
                            "Hemisphere": "HemisphereLocationDef.Left",
                            "SessionImpedance": {
                                "Bipolar": [
                                    {
                                        "Electrode1": "0",
                                        "Electrode2": "1",
                                        "ResultValue": 300,
                                    }
                                ]
                            },
                        }
                    ],
                }
            ],
        }
        proc_bs = DataProcessor.process_impedance_data(
            bi_short_json["Impedance"], raw_json=bi_short_json
        )
        self.assertEqual(proc_bs["clinical_triage"]["severity"], "critical")
        self.assertIn("(<350 Ω)", proc_bs["clinical_triage"]["summary_note"])

        # 3. Firmware INVESTIGATE with empty Hemisphere: [] -> NEVER dropped!
        m_inv = DataModel()
        m_inv.load_and_process_data(
            json.dumps(
                {
                    "Impedance": [
                        {
                            "ImpedanceStatus": "ImpedanceStatusDef.INVESTIGATE",
                            "Hemisphere": [],
                        }
                    ]
                }
            ).encode("utf-8"),
            file_name="inv.json",
        )
        tr_inv = m_inv.get_clinical_triage_alerts()
        self.assertTrue(
            any(
                a["category"] == "impedance" and "INVESTIGATE" in a["detail"]
                for a in tr_inv["alerts"]
            )
        )
        en_inv = DataProcessor.generate_clinical_emr_note_summary(m_inv)[
            "emr_plain_text"
        ]
        self.assertIn("[ALERT]", en_inv)
        self.assertIn("no numeric monopolar", en_inv)

        # 4. All-None monopolar + OK -> No Measurements Recorded (not Nominal)
        proc_none = DataProcessor.process_impedance_data(
            [
                {
                    "ImpedanceStatus": "ImpedanceStatusDef.OK",
                    "Hemisphere": [
                        {
                            "Hemisphere": "HemisphereLocationDef.Left",
                            "SessionImpedance": {
                                "Monopolar": [
                                    {
                                        "Electrode1": "Case",
                                        "Electrode2": "0",
                                        "ResultValue": None,
                                    }
                                ]
                            },
                        }
                    ],
                }
            ]
        )
        self.assertEqual(
            proc_none["clinical_triage"]["badge_label"],
            "No Measurements Recorded",
        )

        # 5. Bipolar-only normal 1000 Ohm -> EN/ZH parity (E-M2)
        m_bi_ok = DataModel()
        m_bi_ok.load_and_process_data(
            json.dumps(
                {
                    "Impedance": [
                        {
                            "ImpedanceStatus": "ImpedanceStatusDef.OK",
                            "Hemisphere": [
                                {
                                    "Hemisphere": "HemisphereLocationDef.Left",
                                    "SessionImpedance": {
                                        "Bipolar": [
                                            {
                                                "Electrode1": "0",
                                                "Electrode2": "1",
                                                "ResultValue": 1000,
                                            }
                                        ]
                                    },
                                }
                            ],
                        }
                    ]
                }
            ).encode("utf-8"),
            file_name="bi_ok.json",
        )
        en_bi = DataProcessor.generate_clinical_emr_note_summary(m_bi_ok)[
            "emr_plain_text"
        ]
        zh_bi = ClinicalReportExporter.generate_emr_clinical_note(
            m_bi_ok, lang="ZH"
        )
        self.assertIn(
            "All tested bipolar pairs within normal clinical range", en_bi
        )
        self.assertIn("电极阻抗: 正常", zh_bi)
        self.assertNotIn("单极阻抗", zh_bi)

        # 6. Empty-Hemisphere 15,000 Ohm open caught in DeviceLeadProcessor
        m_unk = DataModel()
        m_unk.load_and_process_data(
            json.dumps(
                {
                    "Impedance": [
                        {
                            "ImpedanceStatus": "ImpedanceStatusDef.OK",
                            "Hemisphere": [
                                {
                                    "Hemisphere": "",
                                    "SessionImpedance": {
                                        "Monopolar": [
                                            {
                                                "Electrode1": "Case",
                                                "Electrode2": "0",
                                                "ResultValue": 15000,
                                            }
                                        ]
                                    },
                                }
                            ],
                        }
                    ]
                }
            ).encode("utf-8"),
            file_name="unk_open.json",
        )
        en_unk = DataProcessor.generate_clinical_emr_note_summary(m_unk)[
            "emr_plain_text"
        ]
        self.assertIn("[ALERT]", en_unk)
        self.assertIn("15,000", en_unk)

    def test_utc_offset_bounds_malformed_null_lists_and_export_ctx(
        self,
    ) -> None:
        """E-H2, E-H3, E-M3, E-L1: bounded offsets, null lists, export_context."""
        from core.config import (
            format_streaming_summary_lines,
            format_utc_badge,
            format_utc_offset,
            sanitize_utc_offset_minutes,
            shift_datetime_obj,
            shift_iso_timestamp_str,
        )
        from view import DataView

        # E-H2: sanitize_utc_offset_minutes & all downstream callers
        for bad_off in (
            None,
            True,
            False,
            "bad",
            float("nan"),
            float("inf"),
            10**12,
            -(10**12),
            -900,
            900,
        ):
            self.assertEqual(sanitize_utc_offset_minutes(bad_off), 0)
            self.assertEqual(format_utc_offset(bad_off), "+00:00")
            self.assertEqual(format_utc_badge(bad_off), "UTC")
            self.assertEqual(
                shift_iso_timestamp_str("2025-07-01T10:00:00Z", bad_off),
                "2025-07-01 10:00:00",
            )
            self.assertEqual(
                shift_datetime_obj("2025-07-01T10:00:00Z", bad_off),
                datetime(2025, 7, 1, 10, 0, 0),
            )
            self.assertEqual(
                DataModel._format_clean_date(
                    "2025-07-01T10:00:00Z",
                    include_time=True,
                    utc_offset_minutes=bad_off,
                ),
                "2025-07-01 10:00",
            )
            self.assertEqual(
                DataView._format_iso_timestamp_display(
                    "2025-07-01T10:00:00Z", utc_offset_minutes=bad_off
                ),
                "2025-07-01 10:00:00",
            )
        self.assertEqual(
            TimelineProcessor.shift_event_logs_for_display(
                [{"DateTime": "2025-07-01T10:00:00Z"}],
                utc_offset_minutes=10**12,
            ),
            [{"DateTime": "2025-07-01T10:00:00Z"}],
        )

        # E-H3: explicit JSON null list items & transform_channel(None)
        self.assertEqual(DataProcessor.transform_channel(None), "")
        self.assertEqual(
            DataProcessor.prepare_group_history_plot_data(
                [
                    None,
                    {"SessionDate": "2026-01-01", "Groups": None},
                    {
                        "SessionDate": "2026-01-02",
                        "Groups": [
                            None,
                            {"GroupId": None, "ProgramSettings": None},
                            {
                                "GroupId": "A",
                                "ProgramSettings": {
                                    "SensingChannel": [
                                        None,
                                        {
                                            "HemisphereLocation": None,
                                            "Channel": None,
                                            "SensingSetup": None,
                                        },
                                    ]
                                },
                            },
                        ],
                    },
                ]
            ),
            [],
        )
        m_nulls = DataModel()
        m_nulls.load_and_process_data(
            json.dumps(
                {
                    "BrainSenseLfp": [
                        None,
                        {"TherapySnapshot": None, "Channel": None},
                    ],
                    "BrainSenseTimeDomain": [
                        None,
                        {
                            "FirstPacketDateTime": "2026-01-01T00:00:00Z",
                            "Channel": None,
                            "TimeDomainData": [1.0, 2.0],
                            "SampleRateInHz": 250,
                        },
                    ],
                    "LfpMontageTimeDomain": [
                        None,
                        {"Channel": None, "FirstPacketDateTime": "2026-01-01"},
                    ],
                    "Groups": {
                        "Initial": [
                            None,
                            {"ActiveGroup": True, "ProgramSettings": None},
                        ]
                    },
                    "Stimulation": {"InitialStimStatus": "ON"},
                }
            ).encode("utf-8"),
            file_name="null_lists.json",
        )
        self.assertEqual(len(m_nulls.get_brainsense_lfp_records()), 1)
        self.assertEqual(len(m_nulls.get_brainsense_timedomain_records()), 1)
        self.assertEqual(len(m_nulls.get_lfp_montage_timedomain_records()), 1)
        self.assertEqual(
            m_nulls.format_therapy_snapshot(None),
            "STIM-ON",
        )

        # E-M3: malformed export_context values never crash badges or EMR
        bad_ctx = {
            "lfp_timeline": {
                "outlier_threshold": "bad",
                "gap_threshold_hours": None,
            },
            "precomputed_plot_data": [1, 2, 3],
        }
        badges_tl = ClinicalReportExporter.build_section_readonly_config_badges(
            "LFP Timeline", bad_ctx
        )
        self.assertIn(
            ("Outlier Removal (IQR)", "Disabled (No filter)"), badges_tl
        )
        self.assertIn(("Gap Threshold", "4.0 hours"), badges_tl)
        badges_bs = ClinicalReportExporter.build_section_readonly_config_badges(
            "BrainSense Survey", bad_ctx
        )
        self.assertIsInstance(badges_bs, list)
        emr_bad_ctx = ClinicalReportExporter.generate_emr_clinical_note(
            m_nulls, export_context=bad_ctx, lang="DE"
        )
        self.assertIn("THS-AMBULANZBEFUND", emr_bad_ctx)

        # E-L1: multiline note in KEY_STREAMING_CLINICAL_FINDINGS stays indented
        sl = format_streaming_summary_lines(
            {
                "_dbs_streaming_clinical_findings": {
                    "Left 1-3": {
                        "med_state": "ON Medication",
                        "effect_ma": 1.5,
                        "se_ma": 3.0,
                        "note": "Stream line 1\nStream line 2",
                    }
                }
            },
            owner_matches=True,
            lang="EN",
            bullet_indent="   ",
        )
        self.assertEqual(len(sl), 1)
        self.assertIn("Stream line 1\n     Stream line 2", sl[0])


class TestSantaRound4AuditRemediations(unittest.TestCase):
    """Adversarial regression suite for Santa Round-4 (Eta + Theta)."""

    def test_eta_1_2_5_view_scrub_no_owner_id_anon_and_stream_ctx_keys(
        self,
    ) -> None:
        """Eta #1, #2, #5 + Theta #3: airtight view scrubbing & owner checks."""
        from streamlit.testing.v1 import AppTest
        from core.session_store import (
            KEY_ACTIVE_DATASET_FP,
            KEY_DATA_SUMMARY_DRAFT_ENABLED,
            KEY_DATA_SUMMARY_DRAFT_TEXT,
            KEY_DISPLAY_TZ_LABEL,
            KEY_DISPLAY_TZ_OFFSET_MIN,
            KEY_PATIENT_CLINICAL_NOTE,
            KEY_PATIENT_CLINICAL_TAGS,
            KEY_STREAMING_CLINICAL_FINDINGS,
            is_clinician_notes_owner_matching_model,
            is_patient_scoped_ui_state_key,
            is_ui_state_owner_matching_model,
        )

        # Eta #5 + Theta #3: _stream_ctx_ keys are patient-scoped
        self.assertTrue(
            is_patient_scoped_ui_state_key("bs_stream_ctx_note_ch0")
        )
        self.assertTrue(
            is_patient_scoped_ui_state_key("indef_stream_ctx_eff_ch1")
        )

        raw_a = json.dumps(
            {
                "SessionDate": "2026-01-10T10:00:00Z",
                "ProgrammerUtcOffset": "+09:00",
                "PatientInformation": {
                    "Final": {
                        "PatientFirstName": "Alice",
                        "PatientLastName": "Alpha",
                        "PatientId": "PAT-A",
                    }
                },
            }
        ).encode("utf-8")
        raw_b = json.dumps(
            {
                "SessionDate": "2026-02-15T10:00:00Z",
                "ProgrammerUtcOffset": "-05:00",
                "PatientInformation": {
                    "Final": {
                        "PatientFirstName": "Bob",
                        "PatientLastName": "Beta",
                        "PatientId": "PAT-B",
                    }
                },
            }
        ).encode("utf-8")
        m_a = DataModel()
        m_a.load_and_process_data(raw_a, file_name="pat_a.json")
        m_b = DataModel()
        m_b.load_and_process_data(raw_b, file_name="pat_b.json")

        # is_ui_state_owner_matching_model edge branches
        self.assertTrue(is_ui_state_owner_matching_model(None, m_b))
        self.assertTrue(is_ui_state_owner_matching_model({}, None))
        self.assertTrue(is_ui_state_owner_matching_model({}, m_b))
        self.assertFalse(
            is_ui_state_owner_matching_model(
                {KEY_ACTIVE_DATASET_FP: m_a.dataset_fingerprint}, m_b
            )
        )
        self.assertTrue(
            is_ui_state_owner_matching_model(
                {KEY_ACTIVE_DATASET_FP: m_a.dataset_fingerprint},
                SimpleNamespace(_dataset_fingerprint=m_a.dataset_fingerprint),
            )
        )

        # Eta #2: fingerprinted anonymous Patient A vs un-fingerprinted anon B
        m_anon_no_fp = SimpleNamespace(
            patient_info={
                "First Name": "Unknown",
                "Last Name": "Unknown",
                "Patient ID": "undefined",
            },
            dev_info={},
            _akku_info={},
            _lead_config_info={},
            _json_data={},
        )
        self.assertFalse(
            is_clinician_notes_owner_matching_model(
                (m_a.dataset_fingerprint, "Unknown", "Unknown", "undefined"),
                m_anon_no_fp,
            )
        )

        # Direct EMR & HTML calls with Patient A KEY_ACTIVE_DATASET_FP and NO
        # _clinician_notes_owner_id must block all Patient A PHI on Patient B!
        st_a_no_owner = {
            KEY_ACTIVE_DATASET_FP: m_a.dataset_fingerprint,
            "export_report_clinician_notes": "SECRET_A_CLIN_NOTE",
            KEY_PATIENT_CLINICAL_NOTE: "SECRET_A_PAT_NOTE",
            KEY_PATIENT_CLINICAL_TAGS: ["Dyskinesia"],
            KEY_STREAMING_CLINICAL_FINDINGS: {
                "Left 0-2": {"med_state": "ON", "note": "SECRET_A_STREAM"}
            },
            KEY_DATA_SUMMARY_DRAFT_ENABLED: True,
            KEY_DATA_SUMMARY_DRAFT_TEXT: "SECRET_A_DRAFT",
            KEY_DISPLAY_TZ_OFFSET_MIN: 540,
            KEY_DISPLAY_TZ_LABEL: "Tokyo (UTC+09:00)",
        }
        en_b = DataProcessor.generate_clinical_emr_note_summary(
            m_b, ui_state=st_a_no_owner
        )["emr_plain_text"]
        de_b = ClinicalReportExporter.generate_emr_clinical_note(
            m_b, lang="DE", ui_state=st_a_no_owner
        )
        html_b = ClinicalReportExporter.generate_readonly_html_report(
            None,
            None,
            None,
            None,
            {"selected_data": []},
            model=m_b,
            ui_state=st_a_no_owner,
            lang="en",
        ).decode("utf-8")
        for out_txt in (en_b, de_b, html_b):
            for secret in (
                "SECRET_A_CLIN_NOTE",
                "SECRET_A_PAT_NOTE",
                "SECRET_A_STREAM",
                "SECRET_A_DRAFT",
                "Tokyo",
            ):
                self.assertNotIn(secret, out_txt)

        # Eta #1 + #2 + #5 live AppTest: display_bottom_export_report_section
        # scrubs ALL Patient A state when prev_owner_id is ABSENT (only
        # KEY_ACTIVE_DATASET_FP present) AND when switching to anon no-fp!
        def _eta1_no_owner_scrub_app() -> None:
            import json as _json
            from types import SimpleNamespace as _NS
            import streamlit as _st
            from core.session_store import (
                KEY_ACTIVE_DATASET_FP as _KFP,
                KEY_DATA_SUMMARY_DRAFT_ENABLED as _KDE,
                KEY_DATA_SUMMARY_DRAFT_TEXT as _KDT,
                KEY_DISPLAY_TZ_LABEL as _KTL,
                KEY_DISPLAY_TZ_OFFSET_MIN as _KTZ,
                KEY_PATIENT_CLINICAL_NOTE as _KPN,
                KEY_PATIENT_CLINICAL_TAGS as _KPT,
                KEY_STREAMING_CLINICAL_FINDINGS as _KSF,
            )
            from model import DataModel as _DM
            from view import DataView as _DV

            m_b_loc = _DM()
            m_b_loc.load_and_process_data(
                _json.dumps(
                    {
                        "SessionDate": "2026-02-15T10:00:00Z",
                        "ProgrammerUtcOffset": "-05:00",
                        "PatientInformation": {
                            "Final": {
                                "PatientFirstName": "Bob",
                                "PatientLastName": "Beta",
                                "PatientId": "PAT-B",
                            }
                        },
                    }
                ).encode("utf-8"),
                file_name="pat_b.json",
            )
            if not _st.session_state.get("_step2"):
                # Populate Patient A state WITHOUT _clinician_notes_owner_id
                _st.session_state[_KFP] = (("pat_a.json", 12, "fp_a_tag"),)
                _st.session_state["export_report_clinician_notes"] = "SECRET_A"
                _st.session_state[_KPN] = "SECRET_PAT_A"
                _st.session_state[_KPT] = ["Dyskinesia"]
                _st.session_state[_KSF] = {
                    "Left 0-2": {"med_state": "ON", "note": "SECRET_STR_A"}
                }
                _st.session_state["bs_stream_ctx_note_ch0"] = "SECRET_SCTX_A"
                _st.session_state[_KDE] = True
                _st.session_state[_KDT] = "SECRET_DRF_A"
                _st.session_state[_KTZ] = 540
                _st.session_state[_KTL] = "Tokyo (UTC+09:00)"
                _st.session_state["_active_aggrid_selections"] = {
                    "k": ["SECRET_AG_A"]
                }
                _st.session_state["colorblind_safe_palette_toggle"] = True
                _DV().display_bottom_export_report_section(
                    m_b_loc, {"selected_data": ["LFP Timeline"]}
                )
                _st.session_state["_step2"] = True
            else:
                # Step 2 (Eta #2): switch from fingerprinted anon A to
                # un-fingerprinted anon B -> must scrub Patient A PHI!
                _st.session_state["_clinician_notes_owner_id"] = (
                    (("anon_a.json", 50, "0123456789abcdef"),),
                    "Unknown",
                    "Unknown",
                    "undefined",
                )
                _st.session_state["export_report_clinician_notes"] = "ANON_A"
                _st.session_state[_KPN] = "ANON_A_NOTE"
                m_anon_b = _NS(
                    patient_info={
                        "First Name": "Unknown",
                        "Last Name": "Unknown",
                        "Patient ID": "undefined",
                    },
                    dev_info={},
                    _akku_info={},
                    _lead_config_info={},
                    _json_data={},
                )
                _DV().display_bottom_export_report_section(
                    m_anon_b, {"selected_data": ["Impedance"]}
                )

        at_e1 = AppTest.from_function(
            _eta1_no_owner_scrub_app, default_timeout=60
        ).run()
        self.assertEqual([e.message for e in at_e1.exception], [])
        self.assertEqual(
            at_e1.session_state["export_report_clinician_notes"], ""
        )
        for purged_k in (
            KEY_PATIENT_CLINICAL_NOTE,
            KEY_PATIENT_CLINICAL_TAGS,
            KEY_STREAMING_CLINICAL_FINDINGS,
            "bs_stream_ctx_note_ch0",
            KEY_DATA_SUMMARY_DRAFT_TEXT,
            KEY_DISPLAY_TZ_OFFSET_MIN,
            KEY_DISPLAY_TZ_LABEL,
            "_active_aggrid_selections",
        ):
            self.assertNotIn(purged_k, at_e1.session_state)
        self.assertFalse(at_e1.session_state[KEY_DATA_SUMMARY_DRAFT_ENABLED])
        self.assertTrue(at_e1.session_state["colorblind_safe_palette_toggle"])
        # Verify rendered Data Summary code block contains ZERO Patient A PHI
        code_txt = "\n".join(c.value for c in at_e1.code)
        for secret in (
            "SECRET_A",
            "SECRET_PAT_A",
            "SECRET_STR_A",
            "SECRET_DRF_A",
            "Tokyo",
        ):
            self.assertNotIn(secret, code_txt)

        # Step 2: fingerprinted anon A -> un-fingerprinted anon B
        at_e1.run()
        self.assertEqual([e.message for e in at_e1.exception], [])
        self.assertEqual(
            at_e1.session_state["export_report_clinician_notes"], ""
        )
        self.assertNotIn(KEY_PATIENT_CLINICAL_NOTE, at_e1.session_state)

    def test_eta_3_6_7_9_impedance_nonfinite_sensight_open_and_empty_matrix_view(
        self,
    ) -> None:
        """Eta #3, #6, #7, #9: _parse_finite_ohm, SenSight <350 Ω, view triage."""
        from streamlit.testing.v1 import AppTest
        from core.config import sanitize_utc_offset_minutes

        # Eta #9: np.bool_ rejected cleanly
        self.assertEqual(sanitize_utc_offset_minutes(np.bool_(True)), 0)
        self.assertEqual(sanitize_utc_offset_minutes(np.bool_(False)), 0)
        self.assertEqual(sanitize_utc_offset_minutes(np.int64(120)), 120)

        # Eta #3 + #7: SenSight B33005 open-only (15,000 Ohm) + bool/inf/nan/bad
        ss_open_json = {
            "LeadConfiguration": {
                "Final": [
                    {
                        "Hemisphere": "HemisphereLocationDef.Left",
                        "Model": "LeadModelDef.B33005",
                    }
                ]
            },
            "Impedance": [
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
                                        "ResultValue": 15000,
                                    },
                                    {
                                        "Electrode1": "Case",
                                        "Electrode2": "Sensight_1",
                                        "ResultValue": True,
                                    },
                                    {
                                        "Electrode1": "Case",
                                        "Electrode2": "Sensight_2",
                                        "ResultValue": np.bool_(True),
                                    },
                                    {
                                        "Electrode1": "Case",
                                        "Electrode2": "Sensight_3",
                                        "ResultValue": float("inf"),
                                    },
                                    {
                                        "Electrode1": "Case",
                                        "Electrode2": "Sensight_1a",
                                        "ResultValue": float("nan"),
                                    },
                                    {
                                        "Electrode1": "Case",
                                        "Electrode2": "Sensight_1b",
                                        "ResultValue": "bad_str",
                                    },
                                ],
                                "Bipolar": [
                                    {
                                        "Electrode1": "Sensight_0",
                                        "Electrode2": "Sensight_1",
                                        "ResultValue": True,
                                    },
                                    {
                                        "Electrode1": "Sensight_0",
                                        "Electrode2": "Sensight_2",
                                        "ResultValue": float("inf"),
                                    },
                                    {
                                        "Electrode1": "Sensight_1",
                                        "Electrode2": "Sensight_2",
                                        "ResultValue": float("nan"),
                                    },
                                    {
                                        "Electrode1": "Sensight_2",
                                        "Electrode2": "Sensight_3",
                                        "ResultValue": "bad_str",
                                    },
                                ],
                            },
                        }
                    ],
                }
            ],
        }
        proc = DataProcessor.process_impedance_data(
            ss_open_json["Impedance"], raw_json=ss_open_json
        )
        # Eta #7: SenSight open-only still quotes (<350 Ω)
        self.assertEqual(proc["clinical_triage"]["severity"], "critical")
        self.assertIn("(<350 Ω)", proc["clinical_triage"]["summary_note"])
        # Eta #3: bool/inf/nan/bad bipolar ignored in bi_by_slot & matrix_data
        l_contacts = proc["clinical_triage"]["hemispheres"]["Left"]["contacts"]
        for c_row in l_contacts:
            self.assertEqual(c_row["bipolar_count"], 0)
            if c_row["slot"] != "0":
                self.assertIsNone(c_row["ohm"])
        mat_bi = proc["matrix_data"]["Left_Bipolar"]
        self.assertTrue(np.all(np.isnan(mat_bi.to_numpy())))
        long_ohms = [r["Impedance (Ω)"] for r in proc["longitudinal_rows"]]
        self.assertEqual(long_ohms, [15000.0, None, None, None, None, None])

        # Eta #6 + #9: display_impedance_matrix_heatmaps renders KPI + banner
        # on empty matrix_data when clinical_triage is present, and safely
        # sanitizes invalid KEY_DISPLAY_TZ_OFFSET_MIN!
        def _imp_empty_matrix_app() -> None:
            import streamlit as _st
            from core.session_store import KEY_DISPLAY_TZ_OFFSET_MIN as _KTZ
            from processor import DataProcessor as _DP
            from view import DataView as _DV

            _st.session_state[_KTZ] = "bad_tz_val"
            imp_inv = _DP.process_impedance_data(
                [
                    {
                        "SessionDate": "2026-01-01T10:00:00Z",
                        "ImpedanceStatus": "ImpedanceStatusDef.INVESTIGATE",
                        "Hemisphere": [],
                    },
                    {
                        "SessionDate": "2026-02-01T10:00:00Z",
                        "ImpedanceStatus": "ImpedanceStatusDef.INVESTIGATE",
                        "Hemisphere": [],
                    },
                ]
            )
            _DV().display_impedance_matrix_heatmaps(imp_inv)
            # Also exercise empty matrix_data + triage=None early warning
            _DV().display_impedance_matrix_heatmaps({"matrix_data": {}})

        at_imp = AppTest.from_function(
            _imp_empty_matrix_app, default_timeout=60
        ).run()
        self.assertEqual([e.message for e in at_imp.exception], [])
        md_all = "\n".join(m.value for m in at_imp.markdown)
        self.assertIn("Clinical Triage Summary:", md_all)
        self.assertIn("Check Contacts · Firmware Flag", md_all)
        self.assertIn("contact review flag", md_all)
        self.assertEqual(len(at_imp.warning), 2)
        self.assertTrue(
            all("No impedance matrix data" in w.value for w in at_imp.warning)
        )

    def test_eta_4_8_malformed_badges_and_compound_i18n_clauses(self) -> None:
        """Eta #4 & #8 + Theta #1: malformed badges + DE/ZH compound clauses."""
        from core.i18n import tr_text

        # Eta #4: non-dict export_context & malformed sub-contexts / numbers
        self.assertEqual(
            ClinicalReportExporter.build_section_readonly_config_badges(
                "LFP Timeline",
                "not_a_dict",  # type: ignore[arg-type]
            ),
            [],
        )
        bad_sub_ctx = {
            "lfp_timeline": [1, 2],
            "streaming": "not_a_dict",
            "brainsense_lfp": 42,
            "group_history": ["bad"],
            "lfp_frequency_snapshot": None,
        }
        for sec in (
            "LFP Timeline",
            "BrainSense Streaming",
            "BrainSense LFP",
            "Group History",
            "LFP Frequency Snapshot Events",
        ):
            res_b = ClinicalReportExporter.build_section_readonly_config_badges(
                sec, bad_sub_ctx
            )
            self.assertIsInstance(res_b, list)

        bad_num_ctx = {
            "selected_data": ["BrainSense Streaming", "BrainSense LFP"],
            "streaming": {
                "BrainSense Streaming": {
                    "outlier_threshold": True,
                    "interval_range": ("bad", 10.0),
                    "selected_denoising_methods": [
                        "ECG Removal",
                        "Bandpass Filter",
                    ],
                    "ecg_params": {
                        "template_gain": "bad",
                        "fp1": True,
                        "fp2": float("nan"),
                        "thr": None,
                        "refractory_sec": float("inf"),
                    },
                    "bandpass_params": {
                        "low_freq": "bad",
                        "high_freq": False,
                        "filter_order": float("nan"),
                    },
                }
            },
            "brainsense_lfp": {"outlier_threshold": float("nan")},
        }
        b_str = ClinicalReportExporter.build_section_readonly_config_badges(
            "BrainSense Streaming", bad_num_ctx
        )
        self.assertIn(("Outlier Removal (IQR)", "Disabled (No filter)"), b_str)
        self.assertFalse(any(lbl == "Time-Interval Window" for lbl, _ in b_str))
        self.assertTrue(
            any(
                lbl == "PATS ECG Parameters" and "gain=1.00" in v
                for lbl, v in b_str
            )
        )
        self.assertTrue(
            any(
                lbl == "Bandpass Filter" and "1.0–100.0 Hz (Order 4)" in v
                for lbl, v in b_str
            )
        )
        b_lfp = ClinicalReportExporter.build_section_readonly_config_badges(
            "BrainSense LFP", bad_num_ctx
        )
        self.assertIn(("Outlier Removal (IQR)", "Disabled (No filter)"), b_lfp)

        html_bad = ClinicalReportExporter.generate_readonly_html_report(
            None,
            None,
            None,
            None,
            bad_num_ctx,
            lang="en",
        ).decode("utf-8")
        self.assertIn("BrainSense Streaming", html_bad)

        # Eta #8 + Theta #1: compound " — " strings translate 100% in DE & ZH
        imp_comp = (
            "Short (<350 Ω): L:0 (300 Ω) — "
            "avoid flagged contacts for stimulation or bipolar sensing."
        )
        bat_comp = (
            "Battery at ERI (15%) — "
            "schedule recharge counseling or generator replacement."
        )
        for lang_c in ("de", "zh"):
            t_imp = tr_text(imp_comp, lang=lang_c)
            t_bat = tr_text(bat_comp, lang=lang_c)
            self.assertNotIn("avoid flagged contacts", t_imp)
            self.assertNotIn("schedule recharge counseling", t_bat)


class TestSantaRound5AuditRemediations(unittest.TestCase):
    """Adversarial regression suite for Santa Round-5 (Iota + Kappa)."""

    def test_iota_c1_c2_h1_m1_m2_strict_phi_isolation_and_np_bool_guards(
        self,
    ) -> None:
        """Iota C1, C2, H1, M1, M2, L1: strict fp match, visit scrub, np.bool_."""
        from streamlit.testing.v1 import AppTest
        from core.config import (
            parse_awake_hours_pair,
            resolve_summary_lfp_plot_data,
            resolve_summary_timezone_info,
        )
        from core.session_store import (
            KEY_ACTIVE_DATASET_FP,
            KEY_DATA_SUMMARY_DRAFT_ENABLED,
            KEY_DATA_SUMMARY_DRAFT_TEXT,
            KEY_DISPLAY_TZ_LABEL,
            KEY_DISPLAY_TZ_OFFSET_MIN,
            KEY_PATIENT_CLINICAL_NOTE,
            SessionStateStore,
            is_clinician_notes_owner_matching_model,
            is_patient_scoped_ui_state_key,
            is_ui_state_owner_matching_model,
        )

        # Iota H1: strict fingerprint equality blocks equal-(name, len) collision
        raw_p1 = json.dumps(
            {
                "PatientInformation": {
                    "Final": {
                        "PatientFirstName": "Alice",
                        "PatientLastName": "Smith",
                        "PatientId": "PAT-A",
                    }
                }
            }
        ).encode("utf-8")
        raw_p2 = json.dumps(
            {
                "PatientInformation": {
                    "Final": {
                        "PatientFirstName": "Bobbi",
                        "PatientLastName": "Jones",
                        "PatientId": "PAT-B",
                    }
                }
            }
        ).encode("utf-8")
        self.assertEqual(len(raw_p1), len(raw_p2))
        m_p1 = DataModel()
        m_p1.load_and_process_data(raw_p1, file_name="session.json")
        m_p2 = DataModel()
        m_p2.load_and_process_data(raw_p2, file_name="session.json")
        for spoof_fp in (
            (("session.json", len(raw_p1)),),
            (("session.json", len(raw_p1), "fp_patient_a"),),
            (("session.json", len(raw_p1), "a" * 64),),
            (("session.json", len(raw_p1), "0123456789ABCDEF"),),
            m_p1.dataset_fingerprint,
        ):
            self.assertFalse(
                is_ui_state_owner_matching_model(
                    {KEY_ACTIVE_DATASET_FP: spoof_fp}, m_p2
                )
            )

        # Iota C1: ss_fp present + model_fp=None -> MUST fail closed (False)
        m_b_nofp = SimpleNamespace(
            patient_info={
                "First Name": "Unknown",
                "Last Name": "Unknown",
                "Patient ID": "undefined",
            },
            dev_info={},
            _akku_info={},
            _lead_config_info={},
            _json_data={},
            _clinical_sidebar_summary={"patient": None},
        )
        ss_a_only_fp = {
            KEY_ACTIVE_DATASET_FP: m_p1.dataset_fingerprint,
            "export_report_clinician_notes": "SECRET_A_CLIN",
            KEY_PATIENT_CLINICAL_NOTE: "SECRET_A_PAT_NOTE",
            KEY_DATA_SUMMARY_DRAFT_ENABLED: True,
            KEY_DATA_SUMMARY_DRAFT_TEXT: "SECRET_A_DRAFT",
            KEY_DISPLAY_TZ_OFFSET_MIN: 540,
            KEY_DISPLAY_TZ_LABEL: "Tokyo (UTC+09:00)",
        }
        self.assertFalse(
            is_ui_state_owner_matching_model(ss_a_only_fp, m_b_nofp)
        )
        # Iota L1: summary={"patient": None} never crashes owner check
        self.assertFalse(
            is_clinician_notes_owner_matching_model(
                (m_p1.dataset_fingerprint, "Unknown", "Unknown", "undefined"),
                m_b_nofp,
            )
        )
        pkt_nofp = ClinicalReportExporter.capture_detached_export_packet(
            model=m_b_nofp,
            export_context={"selected_data": []},
            session_state_mapping=ss_a_only_fp,
        )
        self.assertEqual(pkt_nofp["clinician_notes"], "")
        self.assertNotIn(KEY_PATIENT_CLINICAL_NOTE, pkt_nofp["ui_state"])

        # Iota C2 + M1: impedance_visit_selector, imp_traj_focus_select,
        # _tw_editor_*, _tw_fused_grid_* are patient-scoped & evicted on switch
        for k_ps in (
            "impedance_visit_selector",
            "imp_traj_focus_select",
            "BrainSense Survey_tw_editor_Left",
            "BrainSense Survey_tw_fused_grid_Left",
        ):
            self.assertTrue(is_patient_scoped_ui_state_key(k_ps))
        ss_imp = {
            KEY_ACTIVE_DATASET_FP: m_p1.dataset_fingerprint,
            "impedance_visit_selector": (
                "Visit #2: 2025-06-02 (Alice_Alpha_v2.json) — Attention Needed"
            ),
            "imp_traj_focus_select": ["Left 1A"],
        }
        SessionStateStore(ss_imp).sync_dataset_fingerprint(
            m_p2.dataset_fingerprint
        )
        exp_ui = ClinicalReportExporter.collect_exportable_ui_state(ss_imp)
        self.assertNotIn("impedance_visit_selector", exp_ui)
        self.assertNotIn("imp_traj_focus_select", exp_ui)

        # Iota C1 + M1 live AppTest: view.display_bottom_export_report_section
        # scrubs Patient A on un-fingerprinted model AND refreshes active fp
        # when switching to Patient B so Bob's own TW table is preserved!
        def _iota_c1_m1_app() -> None:
            import json as _json
            from types import SimpleNamespace as _NS
            import streamlit as _st
            from core.report_exporter import ClinicalReportExporter as _CRE
            from core.session_store import (
                KEY_ACTIVE_DATASET_FP as _KFP,
                KEY_DATA_SUMMARY_DRAFT_ENABLED as _KDE,
                KEY_DATA_SUMMARY_DRAFT_TEXT as _KDT,
                KEY_PATIENT_CLINICAL_NOTE as _KPN,
            )
            from model import DataModel as _DM
            from view import DataView as _DV

            m_bob = _DM()
            m_bob.load_and_process_data(
                _json.dumps(
                    {
                        "PatientInformation": {
                            "Final": {
                                "PatientFirstName": "Bob",
                                "PatientLastName": "Beta",
                                "PatientId": "PAT-B",
                            }
                        }
                    }
                ).encode("utf-8"),
                file_name="pat_b.json",
            )
            if not _st.session_state.get("_step2"):
                # Step 1 (Iota C1): Patient A active_fp -> un-fingerprinted B
                _st.session_state[_KFP] = (
                    ("pat_a.json", 12, "0123456789abcdef"),
                )
                _st.session_state["export_report_clinician_notes"] = "SECRET_A"
                _st.session_state[_KPN] = "SECRET_PAT_A"
                _st.session_state[_KDE] = True
                _st.session_state[_KDT] = "SECRET_DRF_A"
                _st.session_state["impedance_visit_selector"] = (
                    "Visit #1 (Alice.json)"
                )
                m_nofp = _NS(
                    patient_info={
                        "First Name": "Unknown",
                        "Last Name": "Unknown",
                        "Patient ID": "undefined",
                    },
                    dev_info={},
                    _akku_info={},
                    _lead_config_info={},
                    _json_data={},
                )
                _DV().display_bottom_export_report_section(
                    m_nofp, {"selected_data": ["LFP Timeline"]}
                )
                _st.session_state["_step2"] = True
            else:
                # Step 2 (Iota M1): Patient A active_fp -> fingerprinted Bob
                _st.session_state[_KFP] = (
                    ("pat_a.json", 12, "0123456789abcdef"),
                )
                _st.session_state.pop("_clinician_notes_owner_id", None)
                m_bob_priv = _NS(
                    _dataset_fingerprint=m_bob.dataset_fingerprint,
                    patient_info=m_bob.patient_info,
                    dev_info=m_bob.dev_info,
                    _akku_info={},
                    _lead_config_info={},
                    _json_data=m_bob._json_data,
                )
                _DV().display_bottom_export_report_section(
                    m_bob_priv, {"selected_data": ["LFP Timeline"]}
                )
                # Now Bob saves his own Bedside TW table and exports
                _st.session_state["BrainSense Survey_tw_table_Left"] = [
                    {"Contact": "1A", "Effect_mA": 1.2, "SE_mA": 3.0}
                ]
                _st.session_state[
                    "BrainSense Survey_tw_table_Left__owner_fp"
                ] = m_bob.dataset_fingerprint
                exp_bob = _CRE.collect_exportable_ui_state(_st.session_state)
                _st.session_state["_bob_tw_ok"] = (
                    "BrainSense Survey_tw_table_Left" in exp_bob
                )

        at_c1 = AppTest.from_function(_iota_c1_m1_app, default_timeout=60).run()
        self.assertEqual([e.message for e in at_c1.exception], [])
        self.assertEqual(
            at_c1.session_state["export_report_clinician_notes"], ""
        )
        self.assertNotIn(KEY_PATIENT_CLINICAL_NOTE, at_c1.session_state)
        self.assertNotIn("impedance_visit_selector", at_c1.session_state)
        self.assertNotIn(KEY_ACTIVE_DATASET_FP, at_c1.session_state)
        self.assertIsNone(at_c1.session_state["_clinician_notes_owner_id"][0])
        # Step 2: active fp refreshed to Bob -> Bob's TW preserved!
        at_c1.run()
        self.assertEqual([e.message for e in at_c1.exception], [])
        self.assertTrue(at_c1.session_state["_bob_tw_ok"])

        # Iota M2: np.bool_ traps in config helpers
        fake_m = SimpleNamespace(
            resolve_display_timezone=lambda _mode: (120, "UTC+02:00")
        )
        self.assertEqual(
            resolve_summary_timezone_info(
                fake_m, export_context={"display_tz_offset_min": np.bool_(True)}
            ),
            (120, "UTC+02:00"),
        )
        self.assertEqual(
            resolve_summary_timezone_info(
                fake_m, ui_state={"_dbs_display_tz_offset_min": np.bool_(False)}
            ),
            (120, "UTC+02:00"),
        )
        self.assertEqual(
            parse_awake_hours_pair((np.bool_(False), np.bool_(True))),
            (8, 22),
        )
        recomp_lfp = [{"hemisphere": "Left", "utc_offset_minutes": 0}]
        m_tl_np = SimpleNamespace(
            _json_data={"DiagnosticData": {"LFPTrendLogs": {"Left": {}}}},
            get_data=lambda _m, utc_offset_minutes=0: recomp_lfp,
        )
        self.assertEqual(
            resolve_summary_lfp_plot_data(
                m_tl_np,
                {"lfp_timeline": [{"utc_offset_minutes": np.bool_(False)}]},
                0,
            ),
            recomp_lfp,
        )

    def test_iota_h2_h3_m3_m4_impedance_sensight_multivisit_and_view_parity(
        self,
    ) -> None:
        """Iota H2, H3, M3, M4, L1: SenSight 350 Ω, non-std hemi, multi-visit."""
        from streamlit.testing.v1 import AppTest
        from core.i18n import tr_text
        from view import DataView

        # Iota H2: string/np.int64 open, elevated 3500, and SenSight 300 short
        # on empty / lowercase hemispheres
        ss_lead_cfg = {
            "Final": [
                {
                    "Hemisphere": "HemisphereLocationDef.Left",
                    "Model": "LeadModelDef.B33005",
                }
            ]
        }
        # 1. String & np.int64 open circuit on empty hemi
        proc_str_open = DataProcessor.process_impedance_data(
            [
                {
                    "ImpedanceStatus": "ImpedanceStatusDef.OK",
                    "Hemisphere": [
                        {
                            "Hemisphere": "",
                            "SessionImpedance": {
                                "Monopolar": [
                                    {
                                        "Electrode1": "Case",
                                        "Electrode2": "0",
                                        "ResultValue": "15000",
                                    },
                                    {
                                        "Electrode1": "Case",
                                        "Electrode2": "1",
                                        "ResultValue": np.int64(16000),
                                    },
                                    {
                                        "Electrode1": "Case",
                                        "Electrode2": "2",
                                        "ResultValue": "bad",
                                    },
                                ]
                            },
                        }
                    ],
                }
            ]
        )
        self.assertEqual(
            proc_str_open["clinical_triage"]["severity"], "critical"
        )
        # 2. Elevated 3500 on empty hemi -> elevated (NOT nominal!)
        proc_unk_elev = DataProcessor.process_impedance_data(
            [
                {
                    "ImpedanceStatus": "ImpedanceStatusDef.OK",
                    "Hemisphere": [
                        {
                            "Hemisphere": "",
                            "SessionImpedance": {
                                "Monopolar": [
                                    {
                                        "Electrode1": "Case",
                                        "Electrode2": "0",
                                        "ResultValue": 3500,
                                    }
                                ]
                            },
                        }
                    ],
                }
            ]
        )
        self.assertEqual(
            proc_unk_elev["clinical_triage"]["severity"], "elevated"
        )
        # 3. SenSight 300 Ohm short on empty hemi AND lowercase "left"
        for h_val in ("", "left", "RightHemisphere"):
            raw_ss300 = {
                "LeadConfiguration": ss_lead_cfg,
                "Impedance": [
                    {
                        "ImpedanceStatus": "ImpedanceStatusDef.OK",
                        "Hemisphere": [
                            {
                                "Hemisphere": h_val,
                                "SessionImpedance": {
                                    "Monopolar": [
                                        {
                                            "Electrode1": "Case",
                                            "Electrode2": "Sensight_0",
                                            "ResultValue": 300,
                                        }
                                    ]
                                },
                            }
                        ],
                    }
                ],
            }
            p300 = DataProcessor.process_impedance_data(
                raw_ss300["Impedance"], raw_json=raw_ss300
            )
            if h_val != "RightHemisphere":
                self.assertEqual(
                    p300["clinical_triage"]["severity"], "critical"
                )
                self.assertIn(
                    "(<350 Ω)", p300["clinical_triage"]["summary_note"]
                )

        # Iota H4 part 4: BOTH monopolar alert AND bipolar short emitted in EN EMR
        raw_both = {
            "Impedance": [
                {
                    "ImpedanceStatus": "ImpedanceStatusDef.OK",
                    "Hemisphere": [
                        {
                            "Hemisphere": "HemisphereLocationDef.Left",
                            "SessionImpedance": {
                                "Monopolar": [
                                    {
                                        "Electrode1": "Case",
                                        "Electrode2": "0",
                                        "ResultValue": 15000,
                                    }
                                ]
                            },
                        },
                        {
                            "Hemisphere": "HemisphereLocationDef.Right",
                            "SessionImpedance": {
                                "Bipolar": [
                                    {
                                        "Electrode1": "8",
                                        "Electrode2": "9",
                                        "ResultValue": 100,
                                    }
                                ]
                            },
                        },
                    ],
                }
            ]
        }
        m_both = DataModel()
        m_both.load_and_process_data(
            json.dumps(raw_both).encode("utf-8"), file_name="both.json"
        )
        emr_both = DataProcessor.generate_clinical_emr_note_summary(m_both)[
            "emr_plain_text"
        ]
        self.assertIn("Flagged Monopolar Impedance", emr_both)
        self.assertIn("15,000", emr_both)
        self.assertIn("Flagged Bipolar Impedance", emr_both)
        self.assertIn("Right 8–9 (100 Ω)", emr_both)

        # Iota M4: multi-visit with trailing empty OK visit does NOT hide Visit 1 alert
        raw_mv_trailing = {
            "Impedance": [
                {
                    "SessionDate": "2026-01-01T10:00:00Z",
                    "ImpedanceStatus": "ImpedanceStatusDef.OK",
                    "Hemisphere": [
                        "bad_hemi",
                        {
                            "Hemisphere": "HemisphereLocationDef.Left",
                            "SessionImpedance": {
                                "Monopolar": [
                                    {
                                        "Electrode1": "Case",
                                        "Electrode2": "0",
                                        "ResultValue": 15000,
                                    }
                                ]
                            },
                        },
                    ],
                },
                "bad_visit",
                {
                    "SessionDate": "2026-02-01T10:00:00Z",
                    "ImpedanceStatus": "ImpedanceStatusDef.OK",
                    "Hemisphere": [],
                },
            ]
        }
        m_mvt = DataModel()
        m_mvt.load_and_process_data(
            json.dumps(raw_mv_trailing).encode("utf-8"), file_name="mvt.json"
        )
        self.assertTrue(
            m_mvt.get_clinical_sidebar_summary()["hardware"]["impedance"][
                "available"
            ]
        )
        self.assertTrue(
            any(
                a["category"] == "impedance"
                for a in m_mvt.get_clinical_triage_alerts()["alerts"]
            )
        )
        # All-non-dict impedance list safely returns fallback {}
        self.assertEqual(DataModel._select_latest_impedance_visit(["bad"]), {})

        # Iota M3: _fallback_triage_from_matrices rejects bool & "bad" strings
        df_mix = pd.DataFrame(
            [[True, "bad"], [1000.0, np.nan]],
            index=["0", "1"],
            columns=["Case", "2"],
        )
        fb_tr = DataView._fallback_triage_from_matrices(
            {"Left_Monopolar": df_mix}, "OK"
        )
        self.assertEqual(fb_tr["severity"], "nominal")
        self.assertEqual(fb_tr["n_valid_monopolar"], 1)

        # Iota H3 + M3 + L1: live AppTest for SenSight 2-visit 300 Ohm short +
        # untested contacts (1/4 Nominal, NOT 4/4 Nominal) + non-dict guard
        def _sensight_view_app() -> None:
            import streamlit as _st
            from processor import DataProcessor as _DP
            from view import DataView as _DV

            dv = _DV()
            if not _st.session_state.get("_ss_step2"):
                # L1: non-dict guard
                dv.display_impedance_matrix_heatmaps(None)  # type: ignore[arg-type]

                # H3: 2-visit SenSight B33005 with 300 -> 310 Ohm short + 1000 Ohm nominal
                raw_mv_ss = {
                    "LeadConfiguration": {
                        "Final": [
                            {
                                "Hemisphere": "HemisphereLocationDef.Left",
                                "Model": "LeadModelDef.B33005",
                            }
                        ]
                    },
                    "Impedance": [
                        {
                            "SessionDate": "2026-01-01T10:00:00Z",
                            "ImpedanceStatus": "ImpedanceStatusDef.OK",
                            "Hemisphere": [
                                {
                                    "Hemisphere": "HemisphereLocationDef.Left",
                                    "SessionImpedance": {
                                        "Monopolar": [
                                            {
                                                "Electrode1": "Case",
                                                "Electrode2": "Sensight_0",
                                                "ResultValue": 300,
                                            },
                                            {
                                                "Electrode1": "Case",
                                                "Electrode2": "Sensight_3",
                                                "ResultValue": 1000,
                                            },
                                        ],
                                        "Bipolar": [
                                            {
                                                "Electrode1": "Sensight_0",
                                                "Electrode2": "Sensight_3",
                                                "ResultValue": 300,
                                            }
                                        ],
                                    },
                                }
                            ],
                        },
                        {
                            "SessionDate": "2026-02-01T10:00:00Z",
                            "ImpedanceStatus": "ImpedanceStatusDef.OK",
                            "Hemisphere": [
                                {
                                    "Hemisphere": "HemisphereLocationDef.Left",
                                    "SessionImpedance": {
                                        "Monopolar": [
                                            {
                                                "Electrode1": "Case",
                                                "Electrode2": "Sensight_0",
                                                "ResultValue": 310,
                                            },
                                            {
                                                "Electrode1": "Case",
                                                "Electrode2": "Sensight_3",
                                                "ResultValue": 1000,
                                            },
                                        ],
                                        "Bipolar": [
                                            {
                                                "Electrode1": "Sensight_0",
                                                "Electrode2": "Sensight_3",
                                                "ResultValue": 310,
                                            }
                                        ],
                                    },
                                }
                            ],
                        },
                    ],
                }
                proc_mv_ss = _DP.process_impedance_data(
                    raw_mv_ss["Impedance"], raw_json=raw_mv_ss
                )
                dv.display_impedance_matrix_heatmaps(proc_mv_ss)
                _st.session_state["_figs_n"] = len(dv._captured_report_figures)
                _st.session_state["_traj_names"] = [
                    tr.name
                    for item in dv._captured_report_figures
                    for tr in item["fig"].data
                    if getattr(tr, "name", None)
                ]
                _st.session_state["_ss_step2"] = True
            else:
                # M3: 1 nominal + 2 untested -> "1/3 Nominal" (NOT "3/3 Nominal")
                proc_part = _DP.process_impedance_data(
                    [
                        {
                            "ImpedanceStatus": "ImpedanceStatusDef.OK",
                            "Hemisphere": [
                                {
                                    "Hemisphere": "HemisphereLocationDef.Left",
                                    "SessionImpedance": {
                                        "Monopolar": [
                                            {
                                                "Electrode1": "Case",
                                                "Electrode2": "0",
                                                "ResultValue": 1000,
                                            },
                                            {
                                                "Electrode1": "Case",
                                                "Electrode2": "1",
                                                "ResultValue": None,
                                            },
                                            {
                                                "Electrode1": "Case",
                                                "Electrode2": "2",
                                                "ResultValue": True,
                                            },
                                        ]
                                    },
                                }
                            ],
                        }
                    ]
                )
                dv.display_impedance_matrix_heatmaps(proc_part)

        at_ss = AppTest.from_function(
            _sensight_view_app, default_timeout=60
        ).run()
        self.assertEqual([e.message for e in at_ss.exception], [])
        traj_names = at_ss.session_state["_traj_names"]
        self.assertTrue(
            any("Short / High" in nm for nm in traj_names),
            f"Expected SenSight 300/310 Ohm highlighted as Short/High: {traj_names}",
        )
        self.assertTrue(
            any("350–3kΩ" in nm for nm in traj_names),
            f"Expected 350–3kΩ nominal legend on SenSight: {traj_names}",
        )
        md_joined_1 = "\n".join(m.value for m in at_ss.markdown)
        self.assertIn("Nominal range: 350 – 3,000 Ω", md_joined_1)
        # Step 2: 1/3 Nominal (NOT 3/3 Nominal)
        at_ss.run()
        self.assertEqual([e.message for e in at_ss.exception], [])
        md_joined_2 = "\n".join(m.value for m in at_ss.markdown)
        self.assertIn("1/3 Nominal", md_joined_2)
        self.assertNotIn("3/3 Nominal", md_joined_2)
        # Verify DE/ZH localization of new 350 Ohm patterns
        for lang_c in ("de", "zh"):
            self.assertNotIn(
                "Short Circuit", tr_text("Short Circuit (<350 Ω)", lang_c)
            )
            self.assertNotIn(
                "Nominal Stable",
                tr_text("Nominal Stable Contacts (350–3kΩ)", lang_c),
            )

    def test_iota_h4_and_kappa_k1_k2_k3_k4_resilience_and_i18n_purity(
        self,
    ) -> None:
        """Iota H4 + Kappa K1–K4: malformed inputs & DE/ZH purity."""
        import glob
        from types import MappingProxyType
        from core.i18n import get_ui_lang, set_ui_lang, tr_text

        # Kappa K1: non-dict DeviceInformation / PatientInformation / .Final
        self.assertEqual(
            DataModel._extract_effective_session_dt(
                {"DeviceInformation": {"Final": {}}}
            ),
            "",
        )
        for bad_payload in (
            {"DeviceInformation": [1, 2]},
            {"DeviceInformation": {"Final": "bad"}},
            {"PatientInformation": {"Final": [1]}},
            {"PatientInformation": "bad"},
        ):
            m_k1 = DataModel()
            m_k1.load_and_process_data(
                json.dumps(bad_payload).encode("utf-8"), file_name="k1.json"
            )
            self.assertIsInstance(m_k1.get_clinical_sidebar_summary(), dict)

        # Kappa K3: non-list / malformed BrainSense/Survey/Indefinite modalities
        for mod_k, fn_nm in (
            ("BrainSenseLfp", "get_brainsense_lfp_records"),
            ("BrainSenseTimeDomain", "get_brainsense_timedomain_records"),
            ("IndefiniteStreaming", "get_indefinite_streaming_records"),
            ("LfpMontageTimeDomain", "get_lfp_montage_timedomain_records"),
        ):
            m_k3 = DataModel()
            m_k3.load_and_process_data(
                json.dumps({mod_k: 123}).encode("utf-8"), file_name="k3.json"
            )
            self.assertEqual(m_k3.data_summary, [])
            res_k3 = getattr(m_k3, fn_nm)()
            self.assertEqual(len(res_k3), 0)

        m_k3_bad_rec = DataModel()
        m_k3_bad_rec.load_and_process_data(
            json.dumps(
                {
                    "BrainSenseLfp": [
                        {"SampleRateInHz": "2", "LfpData": 42},
                        {"SampleRateInHz": True, "LfpData": [1, 2]},
                    ],
                    "IndefiniteStreaming": [
                        {
                            "FirstPacketDateTime": "2026-01-01T00:00:00Z",
                            "SampleRateInHz": "250",
                            "TimeDomainData": 42,
                        },
                        {
                            "FirstPacketDateTime": "2026-01-02T00:00:00Z",
                            "SampleRateInHz": "bad_fs",
                            "TimeDomainData": [1.0],
                        },
                    ],
                }
            ).encode("utf-8"),
            file_name="k3b.json",
        )
        self.assertEqual(len(m_k3_bad_rec.get_brainsense_lfp_records()), 2)
        self.assertEqual(
            len(m_k3_bad_rec.get_indefinite_streaming_records()), 2
        )

        # Kappa K2: real Battery/ERI triage alert translates 100% in DE & ZH
        m_eri = DataModel()
        m_eri.load_and_process_data(
            json.dumps(
                {
                    "BatteryInformation": {
                        "BatteryStatus": "BatteryStatusDef.ERI",
                        "BatteryPercentage": 10,
                        "EstimatedBatteryLifeMonths": 2,
                        "ERIDate": "2026-06-01",
                    }
                }
            ).encode("utf-8"),
            file_name="eri.json",
        )
        eri_detail = m_eri.get_clinical_triage_alerts()["alerts"][0]["detail"]
        for lang_c in ("de", "zh"):
            loc_eri = tr_text(eri_detail, lang=lang_c)
            self.assertNotIn("Est. Life", loc_eri)
            self.assertNotIn("schedule recharge counseling", loc_eri)

        # Kappa K4: DE/ZH Data Summary localizes "60 yrs" & "3 Files · 3 Days"
        demo_dir = Path(__file__).resolve().parent.parent / "demo_data"
        demo_files = sorted(glob.glob(str(demo_dir / "demo_visit*.json")))
        m_mv = DataModel()
        m_mv.load_and_process_multi(
            [Path(p).read_bytes() for p in demo_files],
            file_names=[Path(p).name for p in demo_files],
        )
        for lang_c in ("DE", "ZH"):
            emr_loc = ClinicalReportExporter.generate_emr_clinical_note(
                model=m_mv,
                export_context={
                    "display_tz_offset_min": 120,
                    "display_tz_label": "UTC+02:00",
                },
                lang=lang_c,
            )
            self.assertNotIn(" yrs", emr_loc)
            self.assertNotIn(" Files · ", emr_loc)
            self.assertNotIn(" Days (", emr_loc)

        # Kappa K4: timeline _append_ctx_to_summary localizes Awake/Timeline in DE/ZH
        prev_lang = get_ui_lang()
        try:
            set_ui_lang("de")
            self.assertIn("Wachphase", tr_text("Awake"))
            set_ui_lang("zh")
            self.assertIn("日间清醒", tr_text("Awake"))
        finally:
            set_ui_lang(prev_lang)

        # Iota H4: malformed export_context, ui_state, captured_figures,
        # build_pruned_dataset, badges, and generate_emr_clinical_note
        pruned_bad = ClinicalReportExporter.build_pruned_dataset(
            {
                "DiagnosticData": {},
                "BrainSenseTimeDomain": [],
                "BrainSenseLfp": [],
                "GroupHistory": [],
            },
            DataModel.FIELDS_TO_CHECK,
            {
                "selected_data": [
                    "LFP Timeline",
                    "LFP Frequency Snapshot Events",
                    "BrainSense Streaming",
                    "BrainSense LFP",
                    "Group History",
                ],
                "lfp_timeline": [1, 2],
                "lfp_frequency_snapshot": "bad",
                "streaming": "bad",
                "brainsense_lfp": 42,
                "group_history": ["bad"],
            },
        )
        self.assertIsInstance(pruned_bad, dict)

        html_bad_types = ClinicalReportExporter.generate_readonly_html_report(
            None,
            None,
            None,
            None,
            export_context="not_a_dict",  # type: ignore[arg-type]
            captured_figures=[None, "bad"],  # type: ignore[list-item]
            ui_state="not_a_dict",  # type: ignore[arg-type]
            lang="en",
        ).decode("utf-8")
        self.assertIn("<!DOCTYPE html>", html_bad_types)

        html_scalar_fields = (
            ClinicalReportExporter.generate_readonly_html_report(
                None,
                None,
                None,
                None,
                export_context={
                    "source_files": "single_session.json",
                    "selected_data": 42,
                },
                lang="en",
            ).decode("utf-8")
        )
        self.assertIn("single_session.json", html_scalar_fields)
        self.assertNotIn("s, i, n, g, l, e", html_scalar_fields)

        # Badges with Series, scalar, [None], np.int64, MappingProxyType
        b_tl = ClinicalReportExporter.build_section_readonly_config_badges(
            "LFP Timeline",
            {
                "lfp_timeline": MappingProxyType(
                    {
                        "selected_dates": pd.Series(["2025-06-01"]),
                        "outlier_threshold": np.int64(3),
                        "selected_additional_info": 123,
                    }
                )
            },
        )
        self.assertIn(("Selected Dates", "1 date(s) (2025-06-01)"), b_tl)
        self.assertIn(("Outlier Removal (IQR)", "3.0× IQR"), b_tl)
        b_st = ClinicalReportExporter.build_section_readonly_config_badges(
            "BrainSense Streaming",
            {
                "streaming": MappingProxyType(
                    {
                        "BrainSense Streaming": MappingProxyType(
                            {
                                "selected_channels": 123,
                                "selected_denoising_methods": [
                                    None,
                                    "ECG Removal",
                                    "Bandpass Filter",
                                ],
                                "ecg_params": MappingProxyType(
                                    {"channel_decisions": ["bad"]}
                                ),
                                "bandpass_params": MappingProxyType(
                                    {"low_freq": 5.0, "high_freq": 40.0}
                                ),
                            }
                        )
                    }
                )
            },
        )
        self.assertTrue(any(lbl == "PATS ECG Parameters" for lbl, _ in b_st))
        self.assertTrue(any(lbl == "Bandpass Filter" for lbl, _ in b_st))

        # generate_emr_clinical_note with bool/NaN/Inf/str numeric summary fields
        m_weird_sum = SimpleNamespace(
            _clinical_sidebar_summary={
                "patient": {"full_name": "Test Pat"},
                "hardware": {
                    "battery_status": "OK",
                    "battery_pct": True,
                    "battery_months": float("inf"),
                    "impedance": {
                        "available": True,
                        "status": "OK",
                        "min_mono_ohm": "bad",
                        "max_mono_ohm": float("nan"),
                    },
                },
                "therapy": {
                    "stim_status": "ON",
                    "active_group": {
                        "group_id": "A",
                        "hemispheres": {
                            "Left": {
                                "amp_ma": True,
                                "delta_amp_ma": True,
                                "sensing": {
                                    "channel": "0-2",
                                    "foi_hz": "bad",
                                },
                            }
                        },
                    },
                },
            },
            get_clinical_triage_alerts=lambda: {"alerts": []},
            data_summary=[],
        )
        emr_w = ClinicalReportExporter.generate_emr_clinical_note(
            model=m_weird_sum, lang="EN"
        )
        self.assertNotIn("1%", emr_w)
        self.assertNotIn("1.00 mA", emr_w)
        # dsp/device_lead.py AmplitudeInMilliAmps=True not formatted as 1.00 mA
        ld_bool_amp = DataProcessor.compute_longitudinal_session_delta(
            raw_json={
                "Groups": {
                    "Final": [
                        {
                            "GroupId": "A",
                            "ActiveGroup": True,
                            "ProgramSettings": {
                                "LeftHemisphere": {
                                    "Programs": [{"AmplitudeInMilliAmps": True}]
                                }
                            },
                        }
                    ]
                }
            }
        )
        if "Left" in ld_bool_amp["therapy_deltas"]:
            self.assertIsNone(
                ld_bool_amp["therapy_deltas"]["Left"]["final_amp_ma"]
            )


class TestSantaRound6AuditRemediations(unittest.TestCase):
    """Adversarial regression suite for Santa Round-6 (Lambda + Mu)."""

    def test_lambda_m3_l2_h4_m1_l1_owner_fp_emr_and_pruning_hardening(
        self,
    ) -> None:
        """Lambda M3, L2, H4, M1, L1: strict fp check, DE/ZH EMR, pruning."""
        from types import MappingProxyType
        from streamlit.testing.v1 import AppTest
        from core.config import _finite_float_val
        from core.session_store import (
            KEY_ACTIVE_DATASET_FP,
            is_ui_state_owner_matching_model,
        )

        # Lambda M3: conflicting KEY_ACTIVE_DATASET_FP blocks even with legacy
        # string or owner_fp=None tuple _clinician_notes_owner_id!
        fp_a = (("same.json", 500, "aaaa1111"),)
        fp_b = (("same.json", 500, "bbbb2222"),)
        m_b = SimpleNamespace(
            dataset_fingerprint=fp_b,
            patient_info={
                "First Name": "Alice",
                "Last Name": "Doe",
                "Patient ID": "P1",
            },
        )
        self.assertFalse(
            is_ui_state_owner_matching_model(
                {
                    "_clinician_notes_owner_id": "P1",
                    KEY_ACTIVE_DATASET_FP: fp_a,
                },
                m_b,
            )
        )
        self.assertFalse(
            is_ui_state_owner_matching_model(
                {
                    "_clinician_notes_owner_id": (None, "Alice", "Doe", "P1"),
                    KEY_ACTIVE_DATASET_FP: fp_a,
                },
                m_b,
            )
        )
        self.assertTrue(
            is_ui_state_owner_matching_model(
                {
                    "_clinician_notes_owner_id": "P1",
                    KEY_ACTIVE_DATASET_FP: fp_b,
                },
                m_b,
            )
        )

        # Lambda L2: _finite_float_val accepts np.int64 and np.float32
        self.assertEqual(_finite_float_val(np.int64(2)), 2.0)
        self.assertEqual(_finite_float_val(np.float32(2.5)), 2.5)

        # Lambda H4: DE/ZH live AppTest with summary={"patient": None} never crashes
        def _de_null_patient_app() -> None:
            import streamlit as _st
            from model import DataModel as _DM
            from view import DataView as _DV

            m = _DM()
            m._patient_info = {
                "First Name": "Bob",
                "Last Name": "Jones",
                "Patient ID": "P2",
            }
            m._dev_info = {}
            m._akku_info = {}
            m._lead_config_info = {}
            m._json_data = {}
            m._clinical_sidebar_summary = {"patient": None}
            _st.session_state["commonsense_ui_lang"] = "de"
            _DV().display_bottom_export_report_section(
                m, {"selected_data": ["Impedance"]}
            )

        at_de = AppTest.from_function(
            _de_null_patient_app, default_timeout=60
        ).run()
        self.assertEqual([e.message for e in at_de.exception], [])

        # Lambda H4: MappingProxyType summary + triage=None / alerts=[None] + flagged=[None]
        m_proxy = SimpleNamespace(
            _clinical_sidebar_summary=MappingProxyType(
                {
                    "patient": MappingProxyType({"full_name": "Proxy Pat"}),
                    "hardware": MappingProxyType(
                        {
                            "impedance": MappingProxyType(
                                {
                                    "available": True,
                                    "status": "ALERT",
                                    "flagged_contacts": [None, "L:0 (15k)"],
                                }
                            )
                        }
                    ),
                    "therapy": MappingProxyType(
                        {
                            "stim_status": "ON",
                            "active_group": MappingProxyType(
                                {
                                    "group_id": "A",
                                    "hemispheres": MappingProxyType(
                                        {"Left": "bad_hemi"}
                                    ),
                                }
                            ),
                        }
                    ),
                }
            ),
            get_clinical_triage_alerts=lambda: {
                "alerts": [
                    None,
                    {"severity": "critical", "title": "T", "detail": "D"},
                ]
            },
            data_summary=[],
        )
        emr_p = ClinicalReportExporter.generate_emr_clinical_note(
            model=m_proxy, lang="DE"
        )
        self.assertIn("Proxy Pat", emr_p)
        self.assertIn("L:0 (15k)", emr_p)

        # Lambda M1 + L1: build_pruned_dataset with Series (incl. NaN),
        # unhashable selected_data item, and scalar selected_channels_for_record_ids
        orig_td = {
            "BrainSenseTimeDomain": [
                {
                    "Channel": "ZERO_TWO_LEFT",
                    "FirstPacketDateTime": "2026-01-01T00:00:00Z",
                    "TimeDomainData": [1.0, 2.0],
                    "SampleRateInHz": 250,
                }
            ]
        }
        pruned_s = ClinicalReportExporter.build_pruned_dataset(
            orig_td,
            {"BrainSense Streaming": "BrainSenseTimeDomain"},
            {
                "selected_data": [{}, "BrainSense Streaming"],
                "streaming": {
                    "BrainSense Streaming": {
                        "selected_channels": pd.Series(
                            ["0-2 Left", float("nan")]
                        ),
                        "selected_record_ids": ["r1"],
                        "selected_channels_for_record_ids": 42,
                    }
                },
            },
        )
        self.assertIsInstance(pruned_s, dict)

        # Lambda L1: MappingProxyType metadata renders cleanly in HTML report
        html_mp = ClinicalReportExporter.generate_readonly_html_report(
            patient_info=MappingProxyType(
                {
                    "First Name": "Alice",
                    "Extra": MappingProxyType({"Sub": "Val"}),
                }
            ),
            dev_info=MappingProxyType({"Device": "Percept PC"}),
            akku_info=None,
            lead_config_info=None,
            export_context={"selected_data": []},
            lang="en",
        ).decode("utf-8")
        self.assertIn("Alice", html_mp)
        self.assertIn("Val", html_mp)

    def test_lambda_h1_h2_h3_m2_mu_m3_impedance_and_workbench_i18n(
        self,
    ) -> None:
        """Lambda H1, H2, H3, M2 + Mu M3: null status, lowercase leads, Untested."""
        from streamlit.testing.v1 import AppTest
        from core.i18n import get_ui_lang, set_ui_lang
        from view import DataView

        # Lambda H1: trailing ImpedanceStatus=None and Monopolar=[None] skipped!
        imp_trail_null = [
            {
                "ImpedanceStatus": "ImpedanceStatusDef.Investigate",
                "Hemisphere": [
                    {
                        "Hemisphere": "Left",
                        "SessionImpedance": {
                            "Monopolar": [
                                {
                                    "Electrode1": "Case",
                                    "Electrode2": "Zero",
                                    "ResultValue": 5500,
                                }
                            ]
                        },
                    }
                ],
            },
            {"ImpedanceStatus": None, "Hemisphere": []},
            {
                "ImpedanceStatus": "OK",
                "Hemisphere": [
                    {
                        "Hemisphere": "Left",
                        "SessionImpedance": {"Monopolar": [None]},
                    }
                ],
            },
        ]
        m_tn = DataModel()
        m_tn.load_and_process_data(
            json.dumps({"Impedance": imp_trail_null}).encode("utf-8"),
            file_name="tn.json",
        )
        al_tn = m_tn.get_clinical_triage_alerts()["alerts"]
        self.assertEqual(len(al_tn), 1)
        self.assertEqual(al_tn[0]["severity"], "critical")
        self.assertNotIn("NONE", al_tn[0]["detail"])

        # Lambda H2: lowercase/UPPERCASE LeadConfiguration preserves SenSight 350 Ohm
        raw_lc = {
            "LeadConfiguration": {
                "Final": [
                    {
                        "Hemisphere": "HemisphereLocationDef.left",
                        "Model": "LeadModelDef.LEAD_B33005",
                    }
                ]
            },
            "Impedance": [
                {
                    "ImpedanceStatus": "OK",
                    "Hemisphere": [
                        {
                            "Hemisphere": "HemisphereLocationDef.left",
                            "SessionImpedance": {
                                "Monopolar": [
                                    {
                                        "Electrode1": "Case",
                                        "Electrode2": "Zero",
                                        "ResultValue": 300,
                                    }
                                ]
                            },
                        }
                    ],
                }
            ],
        }
        res_lc = DataProcessor.process_impedance_data(
            raw_lc["Impedance"], raw_json=raw_lc
        )
        self.assertEqual(res_lc["clinical_triage"]["severity"], "critical")
        self.assertEqual(res_lc["clinical_triage"]["short_ohm_threshold"], 350)
        # Lambda M2: raw_json=None still recovers lead_metadata from processed dict
        ld_no_raw = DataProcessor.compute_longitudinal_session_delta(
            raw_json=None, impedance_data=res_lc
        )
        self.assertIn("Left", ld_no_raw["lead_metadata"])

        # Lambda H3 + M2: bilateral SenSight + empty-hemi 300 Ohm short caught
        # in model.py sidebar/triage AND emitted alongside bipolar alert in EN EMR!
        raw_ss_empty = {
            "LeadConfiguration": {
                "Final": [
                    {
                        "Hemisphere": "HemisphereLocationDef.Left",
                        "Model": "LeadModelDef.LEAD_B33005",
                    },
                    {
                        "Hemisphere": "HemisphereLocationDef.Right",
                        "Model": "LeadModelDef.LEAD_B33005",
                    },
                ]
            },
            "Impedance": [
                {
                    "ImpedanceStatus": "OK",
                    "Hemisphere": [
                        {
                            "Hemisphere": "",
                            "SessionImpedance": {
                                "Monopolar": [
                                    {
                                        "Electrode1": "Case",
                                        "Electrode2": "Zero",
                                        "ResultValue": 300,
                                    }
                                ]
                            },
                        },
                        {
                            "Hemisphere": "HemisphereLocationDef.Left",
                            "SessionImpedance": {
                                "Bipolar": [
                                    {
                                        "Electrode1": "Zero",
                                        "Electrode2": "OneA",
                                        "ResultValue": 5500,
                                    }
                                ]
                            },
                        },
                    ],
                }
            ],
        }
        m_sse = DataModel()
        m_sse.load_and_process_data(
            json.dumps(raw_ss_empty).encode("utf-8"), file_name="sse.json"
        )
        sb_sse = m_sse.get_clinical_sidebar_summary()["hardware"]["impedance"]
        self.assertEqual(sb_sse["status"], "ALERT")
        self.assertTrue(any("300" in x for x in sb_sse["flagged_contacts"]))
        tr_sse = m_sse.get_clinical_triage_alerts()["alerts"]
        self.assertTrue(any("Short (<350 Ω)" in a["detail"] for a in tr_sse))
        emr_sse = DataProcessor.generate_clinical_emr_note_summary(m_sse)[
            "emr_plain_text"
        ]
        self.assertIn("Flagged Monopolar Impedance", emr_sse)
        self.assertIn("300 Ω short", emr_sse)
        self.assertIn("Flagged Bipolar Impedance", emr_sse)
        self.assertIn("5,500 Ω", emr_sse)

        # Lambda H3 Tab 3: unilateral Left SenSight + unknown-hemi 300 Ohm contact
        # highlighted as Short / High (NOT muted Nominal)
        def _tab3_unknown_hemi_app() -> None:
            import streamlit as _st
            from processor import DataProcessor as _DP
            from view import DataView as _DV

            raw_mv = {
                "LeadConfiguration": {
                    "Final": [
                        {
                            "Hemisphere": "HemisphereLocationDef.Left",
                            "Model": "LeadModelDef.B33005",
                        }
                    ]
                },
                "Impedance": [
                    {
                        "SessionDate": "2026-01-01T10:00:00Z",
                        "ImpedanceStatus": "OK",
                        "Hemisphere": [
                            {
                                "Hemisphere": "HemisphereLocationDef.Left",
                                "SessionImpedance": {
                                    "Monopolar": [
                                        {
                                            "Electrode1": "Case",
                                            "Electrode2": "0",
                                            "ResultValue": 1000,
                                        }
                                    ]
                                },
                            },
                            {
                                "Hemisphere": "Unknown",
                                "SessionImpedance": {
                                    "Monopolar": [
                                        {
                                            "Electrode1": "Case",
                                            "Electrode2": "1",
                                            "ResultValue": 300,
                                        }
                                    ]
                                },
                            },
                        ],
                    },
                    {
                        "SessionDate": "2026-02-01T10:00:00Z",
                        "ImpedanceStatus": "OK",
                        "Hemisphere": [
                            {
                                "Hemisphere": "HemisphereLocationDef.Left",
                                "SessionImpedance": {
                                    "Monopolar": [
                                        {
                                            "Electrode1": "Case",
                                            "Electrode2": "0",
                                            "ResultValue": 1000,
                                        }
                                    ]
                                },
                            },
                            {
                                "Hemisphere": "Unknown",
                                "SessionImpedance": {
                                    "Monopolar": [
                                        {
                                            "Electrode1": "Case",
                                            "Electrode2": "1",
                                            "ResultValue": 310,
                                        }
                                    ]
                                },
                            },
                        ],
                    },
                ],
            }
            dv = _DV()
            dv.display_impedance_matrix_heatmaps(
                _DP.process_impedance_data(raw_mv["Impedance"], raw_json=raw_mv)
            )
            _st.session_state["_t3_names"] = [
                tr.name
                for item in dv._captured_report_figures
                for tr in item["fig"].data
                if getattr(tr, "name", None)
            ]

        at_t3 = AppTest.from_function(
            _tab3_unknown_hemi_app, default_timeout=60
        ).run()
        self.assertEqual([e.message for e in at_t3.exception], [])
        self.assertTrue(
            any(
                "Unknown" in nm and "Short / High" in nm
                for nm in at_t3.session_state["_t3_names"]
            )
        )

        # Mu M3: 3D Workbench JS payload localizes "Untested" in DE & ZH
        h_info_untested = {
            "contacts": [
                {
                    "slot": "0",
                    "hemi_label": "0",
                    "ohm": 1000.0,
                    "zone": "nominal",
                    "is_stim_cathode": False,
                }
            ],
            "is_directional": True,
            "short_ohm_threshold": 350,
        }
        prev_lang = get_ui_lang()
        try:
            for lang_c, exp_lbl in (("de", "Ungetestet"), ("zh", "未测试")):
                set_ui_lang(lang_c)
                wb_html = DataView._build_impedance_workbench_html(
                    "Left", h_info_untested
                )
                self.assertIn(f'"ohm_full": {json.dumps(exp_lbl)}', wb_html)
                self.assertNotIn('"ohm_full": "Untested"', wb_html)
        finally:
            set_ui_lang(prev_lang)

    def test_mu_h1_h2_m1_m2_survey_battery_streaming_and_merge_resilience(
        self,
    ) -> None:
        """Mu H1, H2, M1, M2: survey _safe_duration_sec, Est. Life, streaming, merge."""
        from core.i18n import tr_text

        # Mu H1: get_lfp_montage_timedomain_records with malformed fs / TimeDomainData
        m_sv = DataModel()
        m_sv.load_and_process_data(
            json.dumps(
                {
                    "LfpMontageTimeDomain": [
                        {
                            "FirstPacketDateTime": "2026-01-01T00:00:00Z",
                            "Channel": "ZERO_THREE_LEFT",
                            "SampleRateInHz": "250",
                            "TimeDomainData": [1.0, 2.0, 3.0],
                        },
                        {
                            "FirstPacketDateTime": "2026-01-02T00:00:00Z",
                            "Channel": "ZERO_THREE_LEFT",
                            "SampleRateInHz": True,
                            "TimeDomainData": 42,
                        },
                    ]
                }
            ).encode("utf-8"),
            file_name="sv_bad.json",
        )
        sv_df = m_sv.get_lfp_montage_timedomain_records()
        self.assertEqual(len(sv_df), 2)

        # Mu H2: Battery/ERI triage alerts WITHOUT ERIDate translate cleanly in DE & ZH
        for payload in (
            {
                "BatteryInformation": {
                    "BatteryPercentage": 12,
                    "EstimatedBatteryLifeMonths": 4,
                }
            },
            {
                "BatteryInformation": {
                    "BatteryStatus": "BatteryStatusDef.ERI",
                    "BatteryPercentage": 10,
                    "EstimatedBatteryLifeMonths": 2,
                }
            },
            {
                "BatteryInformation": {
                    "BatteryStatus": "BatteryStatusDef.EOS",
                    "EstimatedBatteryLifeMonths": 1,
                }
            },
        ):
            m_b = DataModel()
            m_b.load_and_process_data(
                json.dumps(payload).encode("utf-8"), file_name="bat.json"
            )
            detail = m_b.get_clinical_triage_alerts()["alerts"][0]["detail"]
            for lang_c in ("de", "zh"):
                loc_d = tr_text(detail, lang=lang_c)
                self.assertNotIn("Est. Life", loc_d)
                self.assertNotIn("schedule recharge counseling", loc_d)

        # Mu M1: malformed streaming/LFP payloads never crash
        rid_bad = DataProcessor.compute_timedomain_record_id(
            {
                "FirstPacketDateTime": "2026-01-01T00:00:00Z",
                "Channel": "ZERO_TWO_LEFT",
                "TimeDomainData": ["bad", "str"],
            }
        )
        self.assertIsInstance(rid_bad, str)
        self.assertEqual(len(rid_bad), 64)

        lfp_pd = DataProcessor.prepare_brainsense_lfp_plot_data(
            {
                "bad_int": {"LfpData": 123, "SampleRateInHz": "bad"},
                "bad_sides": {
                    "LfpData": [
                        {"TicksInMs": 100, "Left": "bad_s", "Right": "bad_s"}
                    ],
                    "SampleRateInHz": 2,
                },
            }
        )
        self.assertEqual(len(lfp_pd), 1)

        integ_bad = DataProcessor.audit_brainsense_lfp_record_integrity(
            {
                "SampleRateInHz": "bad",
                "LfpData": [
                    "not_dict",
                    {"TicksInMs": None},
                    {"TicksInMs": True},
                    {"TicksInMs": "bad"},
                    {"TicksInMs": float("nan")},
                    {"TicksInMs": 500},
                ],
            }
        )
        self.assertIsInstance(integ_bad, dict)

        paired_bad = DataProcessor.extract_paired_brainsense_lfp_for_channel(
            {
                "FirstPacketDateTime": "2026-01-01T00:00:00Z",
                "Channel": "ZERO_TWO_LEFT",
                "TimeDomainData": 42,
                "SampleRateInHz": "bad",
            },
            lfp_records=[
                {
                    "FirstPacketDateTime": "2026-01-01T00:00:00Z",
                    "Channel": "ZERO_TWO_LEFT",
                    "SampleRateInHz": "bad",
                    "LfpData": [
                        {
                            "TicksInMs": 500,
                            "Left": {"LFP": 50, "mA": 1.0},
                        }
                    ],
                }
            ],
        )
        self.assertIsInstance(paired_bad, dict)
        self.assertEqual(len(paired_bad.get("points", [])), 1)

        # Mu M2: _tag_json_source_file with non-dict DeviceInformation still tags
        # AND _merge_json_list handles non-dict base_dev & non-dict BatteryInformation
        d_tag = {
            "DeviceInformation": [1, 2],
            "Groups": [1, 2],
            "BrainSenseTimeDomain": [
                {
                    "FirstPacketDateTime": "2026-01-01T00:00:00Z",
                    "Channel": "ZERO_TWO_LEFT",
                    "TimeDomainData": [1.0],
                }
            ],
        }
        DataModel._tag_json_source_file(d_tag, "src_tag.json")
        self.assertEqual(
            d_tag["BrainSenseTimeDomain"][0].get("_source_files"),
            ["src_tag.json"],
        )

        m_mg = DataModel()
        merged_1 = m_mg._merge_json_list(
            [
                {"DeviceInformation": {"Final": "bad"}},
                {
                    "DeviceInformation": {
                        "Final": {"Neurostimulator": "Percept"}
                    }
                },
            ],
            ["f0.json", "f1.json"],
        )
        self.assertEqual(
            merged_1["DeviceInformation"]["Final"]["Neurostimulator"], "Percept"
        )
        merged_2 = m_mg._merge_json_list(
            [
                {
                    "DeviceInformation": {
                        "Final": {"NeurostimulatorSerialNumber": "SN-1"}
                    }
                },
                {
                    "DeviceInformation": {
                        "Final": {"NeurostimulatorSerialNumber": "SN-2"}
                    },
                    "BatteryInformation": "bad",
                },
            ],
            ["f0.json", "f1.json"],
        )
        self.assertEqual(merged_2["BatteryInformation"], {})


class TestSantaRound7AuditRemediations(unittest.TestCase):
    """Adversarial regression suite for Santa Round-7 (Nu + Xi)."""

    def test_nu_h1_h2_m1_m2_m3_l1_impedance_and_export_hardening(self) -> None:
        """Nu H1, H2, M1, M2, M3, L1: wrapped lead_metadata, mixed leads, NA."""
        from streamlit.testing.v1 import AppTest
        from core.config import _finite_float_val
        from core.report_exporter import _as_seq

        # Nu L1: OverflowError on huge Python int
        self.assertIsNone(_finite_float_val(10**400))

        # Nu M3: _as_seq handles 0-d ndarray, pd.NA string Series, float32 nan
        self.assertEqual(_as_seq(np.array(42)), [])
        self.assertEqual(_as_seq(np.array("LFP Timeline")), ["LFP Timeline"])
        self.assertEqual(
            _as_seq(pd.Series(["0-2 Left", pd.NA], dtype="string")),
            ["0-2 Left"],
        )
        self.assertEqual(
            _as_seq(np.array([np.float32("nan"), "a"], dtype=object)),
            ["a"],
        )
        orig_td = {
            "BrainSenseTimeDomain": [
                {
                    "Channel": "ZERO_TWO_LEFT",
                    "FirstPacketDateTime": "2026-01-01T00:00:00Z",
                    "TimeDomainData": [1.0, 2.0],
                    "SampleRateInHz": 250,
                }
            ]
        }
        pruned_na = ClinicalReportExporter.build_pruned_dataset(
            orig_td,
            {"BrainSense Streaming": "BrainSenseTimeDomain"},
            {
                "selected_data": ["BrainSense Streaming"],
                "streaming": {
                    "BrainSense Streaming": {
                        "selected_channels": pd.Series(
                            ["0-2 Left", pd.NA], dtype="string"
                        )
                    }
                },
            },
        )
        self.assertIsInstance(pruned_na, dict)

        # Nu M2: generate_readonly_html_report skips non-string selected_data & section
        html_ns = ClinicalReportExporter.generate_readonly_html_report(
            patient_info={"First Name": "A"},
            export_context={"selected_data": [{}, "Impedance"]},
            captured_figures=[{"section": {}, "fig": None}],
            lang="en",
        ).decode("utf-8")
        self.assertIn("Impedance", html_ns)

        # Nu H1: wrapped {"impedance_plot_data": proc_ss} recovers lead_metadata
        # and keeps SenSight 300 Ohm monopolar short alongside 5,500 Ohm bipolar!
        raw_ss = {
            "LeadConfiguration": {
                "Final": [
                    {
                        "Hemisphere": "HemisphereLocationDef.left",
                        "Model": "LeadModelDef.LEAD_B33005",
                    }
                ]
            },
            "Impedance": [
                {
                    "ImpedanceStatus": "OK",
                    "Hemisphere": [
                        {
                            "Hemisphere": "HemisphereLocationDef.left",
                            "SessionImpedance": {
                                "Monopolar": [
                                    {
                                        "Electrode1": "Case",
                                        "Electrode2": "Zero",
                                        "ResultValue": 300,
                                    }
                                ],
                                "Bipolar": [
                                    {
                                        "Electrode1": "Zero",
                                        "Electrode2": "OneA",
                                        "ResultValue": 5500,
                                    }
                                ],
                            },
                        }
                    ],
                }
            ],
        }
        proc_ss = DataProcessor.process_impedance_data(
            raw_ss["Impedance"], raw_json=raw_ss
        )
        ld_wrapped = DataProcessor.compute_longitudinal_session_delta(
            raw_json=None, impedance_data={"impedance_plot_data": proc_ss}
        )
        self.assertIn("Left", ld_wrapped["lead_metadata"])
        self.assertTrue(
            any("300" in x for x in ld_wrapped["flagged_impedance_contacts"])
        )
        m_empty_raw = SimpleNamespace(
            patient_info={},
            dev_info={},
            _akku_info={},
            _lead_config_info={},
            _json_data={},
        )
        emr_w = DataProcessor.generate_clinical_emr_note_summary(
            model=m_empty_raw,
            export_context={
                "precomputed_plot_data": {
                    "Impedance": {"impedance_plot_data": proc_ss}
                }
            },
        )["emr_plain_text"]
        self.assertIn("Flagged Monopolar Impedance", emr_w)
        self.assertIn("300", emr_w)
        self.assertIn("Flagged Bipolar Impedance", emr_w)

        # Nu H2 + M1: live AppTest for mixed Left B33005 / Right 3389 Visit 2
        # Right 200 Ohm short + Unknown 1 300 Ohm short on Visit 1 (MUST stay
        # Short / High, NOT muted Nominal) AND DE/ZH null hardware summary!
        def _nu_h2_m1_app() -> None:
            import streamlit as _st
            from model import DataModel as _DM
            from processor import DataProcessor as _DP
            from view import DataView as _DV

            # M1: summary={"patient": None, "hardware": None, "therapy": None}
            m_nh = _DM()
            m_nh._patient_info = {"First Name": "Bob", "Last Name": "J"}
            m_nh._dev_info = {}
            m_nh._akku_info = {}
            m_nh._lead_config_info = {}
            m_nh._json_data = {}
            m_nh._clinical_sidebar_summary = {
                "patient": None,
                "hardware": None,
                "therapy": None,
            }
            _st.session_state["commonsense_ui_lang"] = "de"
            _DV().display_bottom_export_report_section(
                m_nh, {"selected_data": ["Impedance"]}
            )

            # H2: mixed Left B33005 (350) + Right 3389 (250)
            raw_mix = {
                "LeadConfiguration": {
                    "Final": [
                        {
                            "Hemisphere": "HemisphereLocationDef.Left",
                            "Model": "LeadModelDef.B33005",
                        },
                        {
                            "Hemisphere": "HemisphereLocationDef.Right",
                            "Model": "LeadModelDef.3389",
                        },
                    ]
                },
                "Impedance": [
                    {
                        "SessionDate": "2026-01-01T10:00:00Z",
                        "ImpedanceStatus": "OK",
                        "Hemisphere": [
                            {
                                "Hemisphere": "HemisphereLocationDef.Left",
                                "SessionImpedance": {
                                    "Monopolar": [
                                        {
                                            "Electrode1": "Case",
                                            "Electrode2": "0",
                                            "ResultValue": 1000,
                                        }
                                    ]
                                },
                            },
                            {
                                "Hemisphere": "HemisphereLocationDef.Right",
                                "SessionImpedance": {
                                    "Monopolar": [
                                        {
                                            "Electrode1": "Case",
                                            "Electrode2": "0",
                                            "ResultValue": 1000,
                                        }
                                    ]
                                },
                            },
                            {
                                "Hemisphere": "Unknown",
                                "SessionImpedance": {
                                    "Monopolar": [
                                        {
                                            "Electrode1": "Case",
                                            "Electrode2": "1",
                                            "ResultValue": 300,
                                        }
                                    ]
                                },
                            },
                        ],
                    },
                    {
                        "SessionDate": "2026-02-01T10:00:00Z",
                        "ImpedanceStatus": "OK",
                        "Hemisphere": [
                            {
                                "Hemisphere": "HemisphereLocationDef.Left",
                                "SessionImpedance": {
                                    "Monopolar": [
                                        {
                                            "Electrode1": "Case",
                                            "Electrode2": "0",
                                            "ResultValue": 1000,
                                        }
                                    ]
                                },
                            },
                            {
                                "Hemisphere": "HemisphereLocationDef.Right",
                                "SessionImpedance": {
                                    "Monopolar": [
                                        {
                                            "Electrode1": "Case",
                                            "Electrode2": "0",
                                            "ResultValue": 200,
                                        }
                                    ]
                                },
                            },
                            {
                                "Hemisphere": "Unknown",
                                "SessionImpedance": {
                                    "Monopolar": [
                                        {
                                            "Electrode1": "Case",
                                            "Electrode2": "1",
                                            "ResultValue": 360,
                                        }
                                    ]
                                },
                            },
                        ],
                    },
                ],
            }
            dv = _DV()
            dv.display_impedance_matrix_heatmaps(
                _DP.process_impedance_data(
                    raw_mix["Impedance"], raw_json=raw_mix
                )
            )
            _st.session_state["_mix_names"] = [
                tr.name
                for item in dv._captured_report_figures
                for tr in item["fig"].data
                if getattr(tr, "name", None)
            ]

        at_nu = AppTest.from_function(_nu_h2_m1_app, default_timeout=60).run()
        self.assertEqual([e.message for e in at_nu.exception], [])
        self.assertTrue(
            any(
                "Unknown" in nm
                and ("Short / High" in nm or "Kurzschluss/hochohmig" in nm)
                for nm in at_nu.session_state["_mix_names"]
            ),
            f"Expected Unknown 1 flagged Short/High: {at_nu.session_state['_mix_names']}",
        )
        self.assertTrue(
            any("350–3kΩ" in nm for nm in at_nu.session_state["_mix_names"]),
            f"Expected 350 Ω nominal trace label: {at_nu.session_state['_mix_names']}",
        )

    def test_xi_m1_m2_l1_l2_nonfinite_streaming_and_merge_battery_guards(
        self,
    ) -> None:
        """Xi M1, M2, L1, L2: NaN/Inf/bool TicksInMs & BatteryInformation."""
        # Xi M1 + L1: NaN/Inf/bool TicksInMs & LFP never crash paired extraction
        paired_nan = DataProcessor.extract_paired_brainsense_lfp_for_channel(
            {
                "FirstPacketDateTime": "2026-01-01T00:00:00Z",
                "Channel": "ZERO_TWO_LEFT",
                "TimeDomainData": [1.0, 2.0, 3.0, 4.0],
                "SampleRateInHz": 250,
                "TicksInMses": "1000,2000",
                "GlobalPacketSizes": "2,2",
            },
            lfp_records=[
                {
                    "FirstPacketDateTime": "2026-01-01T00:00:00Z",
                    "Channel": "ZERO_TWO_LEFT",
                    "SampleRateInHz": 2,
                    "LfpData": [
                        {
                            "TicksInMs": float("nan"),
                            "Left": {"LFP": float("nan"), "mA": True},
                        },
                        {
                            "TicksInMs": float("inf"),
                            "Left": {"LFP": True, "mA": float("inf")},
                        },
                        {
                            "TicksInMs": 1000,
                            "Left": {"LFP": 50, "mA": 1.5},
                        },
                    ],
                }
            ],
        )
        self.assertEqual(len(paired_nan["points"]), 3)
        self.assertIsNone(paired_nan["points"][0]["tick_ms"])
        self.assertIsNone(paired_nan["points"][0]["lfp"])
        self.assertIsNone(paired_nan["points"][0]["ma"])
        self.assertIsNone(paired_nan["points"][1]["tick_ms"])
        self.assertIsNone(paired_nan["points"][1]["lfp"])
        self.assertEqual(paired_nan["points"][2]["tick_ms"], 1000)

        # Xi L1: _sanitize_lfp_scalar rejects bool
        self.assertIsNone(DataProcessor._sanitize_lfp_scalar(True))
        self.assertIsNone(DataProcessor._sanitize_lfp_scalar(np.bool_(True)))

        # Xi M2 + L2: non-finite & bool BatteryInformation / OverdischargeCount
        # in both multi-file merge and single-file sidebar summary
        b1 = (
            b'{"DeviceInformation": {"Final": {"NeurostimulatorSerialNumber": '
            b'"SN1", "OverdischargeCount": Infinity}}, '
            b'"BatteryInformation": {"EstimatedBatteryLifeMonths": NaN, '
            b'"BatteryPercentage": true, "BatteryVoltage": Infinity}}'
        )
        b2 = (
            b'{"DeviceInformation": {"Final": {"NeurostimulatorSerialNumber": '
            b'"SN1"}}}'
        )
        m_multi = DataModel()
        m_multi.load_and_process_multi([b1, b2], ["a.json", "b.json"])
        sb_m = m_multi.get_clinical_sidebar_summary()
        self.assertIsNone(sb_m["hardware"]["battery_pct"])
        self.assertIsNone(sb_m["hardware"]["battery_months"])
        self.assertIsNone(sb_m["hardware"]["battery_voltage"])
        self.assertIsNone(DataModel._finite_float("not_a_num"))


class TestSantaRound8AuditRemediations(unittest.TestCase):
    """Regression contracts for Santa Round-8 (Omicron & Pi) findings."""

    def test_omicron_h1_lead_configuration_initial_list_and_en_de_zh_parity(
        self,
    ) -> None:
        """Omicron H1: LeadConfiguration.Initial/list & EN/DE/ZH 350 Ω parity."""
        for lead_cfg in (
            {
                "Initial": [
                    {
                        "Hemisphere": "HemisphereLocationDef.LeftHemisphere",
                        "Model": "LeadModelDef.B33005",
                        "LeadLocation": "LeadLocationDef.STN",
                    }
                ]
            },
            {
                "Final": 123,
                "Initial": {
                    "Hemisphere": "HemisphereLocationDef.Left",
                    "Model": "LeadModelDef.B33005",
                    "LeadLocation": "LeadLocationDef.STN",
                },
            },
            [
                {
                    "Hemisphere": "HemisphereLocationDef.Left",
                    "Model": "LeadModelDef.B33005",
                    "LeadLocation": "LeadLocationDef.STN",
                },
                {
                    "Hemisphere": "HemisphereLocationDef.RightHemisphere",
                    "Model": "LeadModelDef.3389",
                    "LeadLocation": "LeadLocationDef.STN",
                },
            ],
        ):
            raw = {
                "LeadConfiguration": lead_cfg,
                "Impedance": [
                    {
                        "SessionDate": "2026-01-01T10:00:00Z",
                        "ImpedanceStatus": "OK",
                        "Hemisphere": [
                            {
                                "Hemisphere": "HemisphereLocationDef.Left",
                                "SessionImpedance": {
                                    "Monopolar": [
                                        {
                                            "Electrode1": "Case",
                                            "Electrode2": "0",
                                            "ResultValue": 300,
                                        }
                                    ]
                                },
                            }
                        ],
                    }
                ],
            }
            m = DataModel()
            m.load_and_process_data(
                json.dumps(raw).encode("utf-8"), file_name="initial_lead.json"
            )
            self.assertIn("Left hemisphere", m.lead_config_info)
            sb = m.get_clinical_sidebar_summary()
            self.assertEqual(sb["hardware"]["impedance"]["status"], "ALERT")
            self.assertTrue(sb["hardware"]["impedance"]["flagged_contacts"])
            tr = m.get_clinical_triage_alerts()
            self.assertTrue(tr["has_alerts"])
            self.assertTrue(
                any(a["category"] == "impedance" for a in tr["alerts"])
            )
            en_note = DataProcessor.generate_clinical_emr_note_summary(model=m)[
                "emr_plain_text"
            ]
            de_note = m.generate_emr_clinical_note(lang="DE")
            zh_note = m.generate_emr_clinical_note(lang="ZH")
            self.assertIn("[ALERT]", en_note)
            self.assertIn("300 Ω", en_note)
            self.assertIn("300 Ω", de_note)
            self.assertIn("300 Ω", zh_note)
            self.assertNotIn("Regelrecht", de_note)
            imp_out = m.get_data("Impedance")
            self.assertEqual(
                imp_out["clinical_triage"]["hemispheres"]["Left"]["target"],
                "STN",
            )

        # Malformed LeadConfiguration=123 never crashes either parser
        self.assertEqual(
            DataProcessor._extract_lead_metadata_from_json(
                {"LeadConfiguration": 123}
            ),
            {},
        )

    def test_pi_h1_h2_m1_and_omicron_m2_m4_streaming_rollover_and_sanitization(
        self,
    ) -> None:
        """Pi H1/H2/M1 & Omicron M2/M4: streaming rollover, ticks, mA, fs, 10**400."""
        from streamlit.testing.v1 import AppTest

        # Pi H1 + Omicron M2: bad SampleRateInHz & bad/bool mA in prepare + live view
        pd_bad = DataProcessor.prepare_brainsense_lfp_plot_data(
            {
                "rec_bad": {
                    "SampleRateInHz": "bad",
                    "LfpData": [
                        {
                            "TicksInMs": 1000000,
                            "Left": {"LFP": 100.0, "mA": True},
                            "Right": {"LFP": 90.0, "mA": "bad"},
                        },
                        {
                            "TicksInMs": float("nan"),
                            "Left": {"LFP": 110.0, "mA": 1.0},
                            "Right": {"LFP": 95.0, "mA": 1.2},
                        },
                        {
                            "TicksInMs": 1001000,
                            "Left": {"LFP": 120.0, "mA": 1.5},
                            "Right": {"LFP": 100.0, "mA": 1.5},
                        },
                    ],
                },
                "rec_lead_nan": {
                    "SampleRateInHz": 2.0,
                    "LfpData": [
                        {
                            "TicksInMs": float("nan"),
                            "Left": {"LFP": 50.0, "mA": 0.5},
                        },
                        {
                            "TicksInMs": 1000500,
                            "Left": {"LFP": 60.0, "mA": 1.0},
                        },
                        {
                            "TicksInMs": 1001000,
                            "Left": {"LFP": 70.0, "mA": 1.5},
                        },
                    ],
                },
            }
        )
        self.assertEqual(pd_bad[0]["SampleRateInHz"], 2.0)
        self.assertIsNone(pd_bad[0]["Left_mA"][0])
        self.assertIsNone(pd_bad[0]["Right_mA"][0])
        # Pi M1: mixed valid + NaN ticks preserve order without 999.5s phantom gap
        self.assertEqual(pd_bad[0]["TicksInSec"], [0.0, 0.5, 1.0])
        self.assertEqual(pd_bad[0]["Left_LFP"], [100.0, 110.0, 120.0])
        self.assertEqual(pd_bad[1]["TicksInSec"], [0.0, 0.5, 1.0])

        def _stream_app() -> None:
            from view import DataView as _DV

            _DV().display_brainsense_lfp(
                [
                    {
                        "key": "rec_bad",
                        "SampleRateInHz": "Unknown",
                        "Seq": [1, 2, 3],
                        "TicksInSec": [0.0, 0.5, 1.0],
                        "Left_LFP": [100.0, 110.0, 120.0],
                        "Left_mA": [None, 1.0, 1.5],
                        "Right_LFP": [90.0, 95.0, 100.0],
                        "Right_mA": [None, 1.2, 1.5],
                    }
                ]
            )

        at_s = AppTest.from_function(_stream_app, default_timeout=60).run()
        self.assertEqual([e.message for e in at_s.exception], [])

        # Pi H2: mid-recording 15-bit rollover keeps post-rollover t_sec aligned
        paired_roll = DataProcessor.extract_paired_brainsense_lfp_for_channel(
            {
                "FirstPacketDateTime": "2026-01-01T00:00:00Z",
                "Channel": "ZERO_TWO_LEFT",
                "TimeDomainData": [0.1] * 500,
                "SampleRateInHz": 250,
                "TicksInMses": "3276300,3277300",
                "GlobalPacketSizes": "250,250",
            },
            lfp_records=[
                {
                    "FirstPacketDateTime": "2026-01-01T00:00:00Z",
                    "Channel": "ZERO_TWO_LEFT",
                    "SampleRateInHz": 2,
                    "LfpData": [
                        {"TicksInMs": 3276300, "Left": {"LFP": 100, "mA": 1.0}},
                        {"TicksInMs": 3276700, "Left": {"LFP": 110, "mA": 1.2}},
                        {"TicksInMs": 400, "Left": {"LFP": 120, "mA": 1.4}},
                        {"TicksInMs": 900, "Left": {"LFP": 130, "mA": 1.6}},
                    ],
                }
            ],
        )
        t_secs = [p["t_sec"] for p in paired_roll["points"]]
        self.assertEqual(t_secs, [0.0, 0.4, 0.9, 1.4])
        self.assertFalse(any(p["gap_before"] for p in paired_roll["points"]))

        # Omicron M4 + Pi L1: 10**400, extreme tick diff, bool TherapySnapshot
        big = 10**400
        self.assertIsNone(DataProcessor._finite_scalar(big))
        self.assertEqual(
            DataProcessor._safe_sample_rate_hz(big, default=2.0), 2.0
        )
        paired_big = DataProcessor.extract_paired_brainsense_lfp_for_channel(
            {
                "FirstPacketDateTime": "2026-01-01T00:00:00Z",
                "Channel": "ZERO_TWO_LEFT",
                "TimeDomainData": [0.1, 0.2, 0.3, 0.4],
                "SampleRateInHz": 250,
                "TicksInMses": f"{big},{big + 100}",
                "GlobalPacketSizes": "2,2",
            },
            lfp_records=[
                {
                    "FirstPacketDateTime": "2026-01-01T00:00:00Z",
                    "Channel": "ZERO_TWO_LEFT",
                    "SampleRateInHz": 2,
                    "TherapySnapshot": {
                        "Left": {
                            "FrequencyInHertz": True,
                            "UpperLfpThreshold": big,
                            "LowerLfpThreshold": True,
                            "RateInHertz": big,
                            "PulseWidthInMicroSecond": True,
                            "AveragingDurationInMilliSeconds": big,
                        }
                    },
                    "LfpData": [
                        {"TicksInMs": big, "Left": {"LFP": big, "mA": big}},
                        {"TicksInMs": 1000, "Left": {"LFP": 50, "mA": 1.0}},
                    ],
                }
            ],
        )
        self.assertIsNone(paired_big["freq_hz"])
        self.assertIsNone(paired_big["upper_thresh"])
        self.assertIsNone(paired_big["lower_thresh"])
        self.assertIsNone(paired_big["rate_hz"])
        self.assertIsNone(paired_big["pulse_us"])
        self.assertIsNone(paired_big["avg_duration_ms"])

        # Extreme finite tick diff (-1e308 vs 1e308 -> inf diff) handled safely
        paired_ext = DataProcessor.extract_paired_brainsense_lfp_for_channel(
            {
                "FirstPacketDateTime": "2026-01-01T00:00:00Z",
                "Channel": "ZERO_TWO_LEFT",
                "TimeDomainData": [0.1, 0.2, 0.3, 0.4],
                "SampleRateInHz": 250,
                "TicksInMses": f"{-int(1e308)},{-int(1e308) + 100}",
                "GlobalPacketSizes": "2,2",
            },
            lfp_records=[
                {
                    "FirstPacketDateTime": "2026-01-01T00:00:00Z",
                    "Channel": "ZERO_TWO_LEFT",
                    "SampleRateInHz": 2,
                    "LfpData": [
                        {"TicksInMs": 1e308, "Left": {"LFP": 50, "mA": 1.0}}
                    ],
                }
            ],
        )
        self.assertEqual(len(paired_ext["points"]), 1)

        # All-missing LfpData TicksInMs with valid TD ticks (first_lfp_tick is None)
        paired_no_lfp_tk = (
            DataProcessor.extract_paired_brainsense_lfp_for_channel(
                {
                    "FirstPacketDateTime": "2026-01-01T00:00:00Z",
                    "Channel": "ZERO_TWO_LEFT",
                    "TimeDomainData": [0.1, 0.2, 0.3, 0.4],
                    "SampleRateInHz": 250,
                    "TicksInMses": "1000,2000",
                    "GlobalPacketSizes": "2,2",
                },
                lfp_records=[
                    {
                        "FirstPacketDateTime": "2026-01-01T00:00:00Z",
                        "Channel": "ZERO_TWO_LEFT",
                        "SampleRateInHz": 2,
                        "LfpData": [
                            {"TicksInMs": None, "Left": {"LFP": 50, "mA": 1.0}}
                        ],
                    }
                ],
            )
        )
        self.assertEqual(len(paired_no_lfp_tk["points"]), 1)
        self.assertIsNone(paired_no_lfp_tk["points"][0]["tick_ms"])

    def test_omicron_m1_m3_m4_m5_l1_l2_and_pi_m2_exporter_model_and_device_lead(
        self,
    ) -> None:
        """Omicron M1/M3/M4/M5/L1/L2 & Pi M2: exporter, triage, 10**400, colorscale."""
        from types import MappingProxyType
        from unittest.mock import patch

        import plotly.graph_objects as go
        from streamlit.testing.v1 import AppTest

        from core.report_exporter import (
            ClinicalReportExporter,
            _as_seq,
            _finite_num,
            _is_scalar_na,
        )

        big = 10**400

        # Pi M2: non-finite/bool BatteryInformation sanitized in _akku_info, EMR, Snapshot
        m_batt = DataModel()
        m_batt.load_and_process_data(
            (
                b'{"DeviceInformation": {"Final": {"NeurostimulatorSerialNumber": '
                b'"SN1", "OverdischargeCount": Infinity}}, '
                b'"BatteryInformation": {"EstimatedBatteryLifeMonths": NaN, '
                b'"BatteryPercentage": true, "BatteryVoltage": Infinity}}'
            ),
            file_name="bad_batt.json",
        )
        self.assertEqual(m_batt.akku_info["Battery Percentage"], "Unknown")
        self.assertEqual(
            m_batt.akku_info["Estimated Battery Life Months"], "Unknown"
        )
        self.assertEqual(m_batt.akku_info["Battery Voltage"], "Unknown")
        self.assertEqual(m_batt.dev_info["Overdischarge Count"], "Unknown")
        en_emr = DataProcessor.generate_clinical_emr_note_summary(model=m_batt)[
            "emr_plain_text"
        ]
        self.assertNotIn("Battery Status: True", en_emr)
        # Direct mutated bool/NaN/valid numeric in _akku_info
        m_batt._akku_info["Battery Percentage"] = True
        self.assertIn(
            "Battery Status: N/A",
            DataProcessor.generate_clinical_emr_note_summary(model=m_batt)[
                "emr_plain_text"
            ],
        )
        m_batt._akku_info["Battery Percentage"] = float("nan")
        self.assertIn(
            "Battery Status: N/A",
            DataProcessor.generate_clinical_emr_note_summary(model=m_batt)[
                "emr_plain_text"
            ],
        )
        m_batt._akku_info["Battery Percentage"] = 85
        self.assertIn(
            "Battery Status: 85",
            DataProcessor.generate_clinical_emr_note_summary(model=m_batt)[
                "emr_plain_text"
            ],
        )

        # Strict RFC-8259 Snapshot JSON with NaN in _akku_info + Series/0-d selected_data
        m_batt._akku_info["Battery Percentage"] = float("nan")
        m_batt._akku_info["Battery Voltage"] = float("inf")
        for sel_val in (
            pd.Series(["Impedance"]),
            np.array("Impedance"),
        ):
            snap_bytes = ClinicalReportExporter.build_snapshot_export_bytes(
                m_batt, {"selected_data": sel_val}
            )
            parsed = json.loads(
                snap_bytes.decode("utf-8"),
                parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)),
            )
            self.assertEqual(
                parsed["_dbs_app_snapshot_meta"]["selected_modalities"],
                ["Impedance"],
            )
            self.assertIsNone(
                parsed["patient_and_device"]["akku_info"]["Battery Percentage"]
            )

        # Omicron M1: non-string subsection & plotlyjs_included after append
        fig1 = go.Figure(go.Scatter(x=[1, 2], y=[1, 2]))
        fig2 = go.Figure(go.Scatter(x=[1, 2], y=[2, 3]))
        html_sub = ClinicalReportExporter.generate_readonly_html_report(
            m_batt,
            export_context={
                "selected_data": [pd.DataFrame({"a": [1]}), "Impedance"]
            },
            captured_figures=[
                {"section": "Impedance", "subsection": 456, "fig": fig1},
                {
                    "section": "Impedance",
                    "subsection": "Valid Chart 2",
                    "fig": fig2,
                },
            ],
        ).decode("utf-8")
        self.assertIn("456", html_sub)
        self.assertIn("Valid Chart 2", html_sub)
        self.assertNotIn("Unable to serialize figure", html_sub)

        # Verify failed first chart does NOT consume plotlyjs_included
        import plotly.io as _pio

        orig_to_html = _pio.to_html
        calls: list[bool | str] = []

        def _flaky_to_html(fig_arg, *args, **kwargs):
            calls.append(kwargs.get("include_plotlyjs"))
            if len(calls) == 1:
                raise RuntimeError("boom_first")
            return orig_to_html(fig_arg, *args, **kwargs)

        with patch.object(_pio, "to_html", side_effect=_flaky_to_html):
            html_flaky = ClinicalReportExporter.generate_readonly_html_report(
                m_batt,
                export_context={"selected_data": ["Impedance"]},
                captured_figures=[
                    {"section": "Impedance", "subsection": "F1", "fig": fig1},
                    {"section": "Impedance", "subsection": "F2", "fig": fig2},
                ],
            ).decode("utf-8")
        self.assertEqual(calls, [True, True])
        self.assertIn("boom_first", html_flaky)
        self.assertIn("F2", html_flaky)

        # Omicron M5 + Pi L1: _is_scalar_na / _finite_num on DataFrame/Index/10**400
        self.assertFalse(_is_scalar_na(pd.DataFrame({"a": [1]})))
        self.assertFalse(_is_scalar_na(pd.Index([1, 2])))
        seq_idx = _as_seq([pd.Index([1, 2]), pd.NA])
        self.assertEqual(len(seq_idx), 1)
        self.assertEqual(list(seq_idx[0]), [1, 2])
        self.assertIsNone(_finite_num(big))
        self.assertIsNone(_finite_num(True))
        self.assertEqual(_finite_num(3.5), 3.5)

        # Omicron M3 + M4 + M5: MappingProxyType, bool thresholds/battery, 10**400, non-list JSON
        m_mal = DataModel()
        m_mal.load_and_process_data(
            json.dumps(
                {
                    "Groups": {
                        "Final": [
                            {
                                "GroupId": "GroupIdDef.GROUP_A",
                                "ActiveGroup": True,
                                "ProgramSettings": {
                                    "LeftHemisphere": {
                                        "Programs": [
                                            {
                                                "AmplitudeInMilliAmps": big,
                                            }
                                        ]
                                    },
                                    "RightHemisphere": {
                                        "Programs": [
                                            {
                                                "AmplitudeInMilliAmps": True,
                                            }
                                        ]
                                    },
                                    "SensingChannel": 123,
                                },
                            }
                        ]
                    },
                    "Impedance": [
                        {
                            "SessionDate": "2026-01-01T10:00:00Z",
                            "ImpedanceStatus": "OK",
                            "Hemisphere": 123,
                        },
                        {
                            "SessionDate": "2026-02-01T10:00:00Z",
                            "ImpedanceStatus": "OK",
                            "Hemisphere": [
                                {
                                    "Hemisphere": "HemisphereLocationDef.Left",
                                    "SessionImpedance": {
                                        "Monopolar": 123,
                                        "Bipolar": 123,
                                    },
                                },
                                {
                                    "Hemisphere": "HemisphereLocationDef.Right",
                                    "SessionImpedance": {
                                        "Monopolar": [
                                            {
                                                "Electrode1": "Case",
                                                "Electrode2": "0",
                                                "ResultValue": big,
                                            },
                                            {
                                                "Electrode1": "Case",
                                                "Electrode2": "1",
                                                "ResultValue": 100,
                                            },
                                        ],
                                        "Bipolar": [
                                            {
                                                "Electrode1": "0",
                                                "Electrode2": "1",
                                                "ResultValue": big,
                                            }
                                        ],
                                    },
                                },
                            ],
                        },
                    ],
                }
            ).encode("utf-8"),
            file_name="malformed_big.json",
        )
        sb_mal = m_mal.get_clinical_sidebar_summary()
        self.assertIsNone(
            sb_mal["therapy"]["active_group"]["hemispheres"]["Left"]["amp_ma"]
        )
        self.assertIsNone(
            sb_mal["therapy"]["active_group"]["hemispheres"]["Right"]["amp_ma"]
        )
        self.assertIsNone(DataModel._safe_duration_sec([1, 2], big))
        self.assertIsNone(DataModel._positive_short_thr(0))
        self.assertIsNone(DataModel._positive_short_thr(False))

        # MappingProxyType + 3391/RC compatibility + non-mapping lead + bool/non-finite battery
        m_mal._clinical_sidebar_summary = MappingProxyType(
            {
                "hardware": MappingProxyType(
                    {
                        "ipg_name": "Percept RC",
                        "ipg_model": "B35300",
                        "battery_pct": False,
                        "battery_months": float("-inf"),
                        "battery_status": "OK",
                        "leads": MappingProxyType(
                            {
                                "Left hemisphere": "bad_str",
                                "Right hemisphere": MappingProxyType(
                                    {
                                        "code": "3391",
                                        "short_ohm_threshold": False,
                                    }
                                ),
                            }
                        ),
                    }
                ),
                "therapy": MappingProxyType(
                    {
                        "active_group": MappingProxyType(
                            {
                                "group_id": "A",
                                "hemispheres": MappingProxyType(
                                    {
                                        "Left": MappingProxyType(
                                            {
                                                "amp_ma": 2.0,
                                                "pw_us": 60,
                                                "rate_hz": 130,
                                                "circuit": "1-",
                                            }
                                        ),
                                        "Right": "bad_hd",
                                    }
                                ),
                            }
                        )
                    }
                ),
            }
        )
        tr_mp = m_mal.get_clinical_triage_alerts()
        cats = {a["category"] for a in tr_mp["alerts"]}
        self.assertIn("lead_ipg_compatibility", cats)
        self.assertIn(
            "impedance", cats
        )  # 100 < 250 default (not suppressed by False)
        self.assertNotIn(
            "battery", cats
        )  # False pct / -inf mos not false critical
        self.assertIn("Group A", tr_mp["active_group_summary"])

        # ERI with NaN battery_months never crashes int(batt_mos)
        m_mal._clinical_sidebar_summary = {
            "hardware": {
                "battery_status": "ERI",
                "battery_months": float("nan"),
                "battery_pct": None,
            },
            "therapy": {"active_group": {"hemispheres": 123}},
        }
        tr_eri = m_mal.get_clinical_triage_alerts()
        self.assertTrue(
            any(a["category"] == "battery" for a in tr_eri["alerts"])
        )

        # Omicron M4 + L1 in dsp/device_lead.py
        self.assertTrue(np.isnan(DataProcessor._parse_finite_ohm(big)))
        self.assertEqual(DataProcessor._classify_ohm_zone(big), "missing")
        ld_bad = DataProcessor.compute_longitudinal_session_delta(
            impedance_data={
                "lead_metadata": {
                    "Left": "bad",
                    "Right": {"short_ohm_threshold": None},
                },
                "impedance_plot_data": {
                    "clinical_triage": {
                        "hemispheres": {"Left": {"short_ohm_threshold": 350}}
                    },
                    "Monopolar": {
                        "Left": {
                            "2026-01-01": {
                                "Monopolar_0": 300,
                                "Monopolar_1": big,
                            }
                        },
                        "Right": {"2026-01-01": {"Monopolar_0": 500}},
                    },
                },
            },
            raw_json={
                "Groups": {
                    "Initial": [
                        {
                            "GroupId": "A",
                            "ActiveGroup": True,
                            "ProgramSettings": {"SensingChannel": 123},
                        }
                    ],
                    "Final": [
                        {
                            "GroupId": "A",
                            "ActiveGroup": True,
                            "ProgramSettings": {"SensingChannel": 123},
                        }
                    ],
                }
            },
        )
        self.assertTrue(
            any(
                "Left 0 (300" in x for x in ld_bad["flagged_impedance_contacts"]
            )
        )

        # Omicron M4 + L2 in views/device_lead_view.py (10**400 threshold & monotonic colorscale at 1M Ohm)
        def _dlv_app() -> None:
            import streamlit as _st

            from processor import DataProcessor as _DP
            from view import DataView as _DV

            raw_hi = {
                "LeadConfiguration": {
                    "Final": [
                        {
                            "Hemisphere": "HemisphereLocationDef.Left",
                            "Model": "LeadModelDef.B33005",
                        }
                    ]
                },
                "Impedance": [
                    {
                        "SessionDate": "2026-01-01T10:00:00Z",
                        "ImpedanceStatus": "OK",
                        "Hemisphere": [
                            {
                                "Hemisphere": "HemisphereLocationDef.Left",
                                "SessionImpedance": {
                                    "Monopolar": [
                                        {
                                            "Electrode1": "Case",
                                            "Electrode2": "0",
                                            "ResultValue": 1000000,
                                        }
                                    ],
                                    "Bipolar": [
                                        {
                                            "Electrode1": "0",
                                            "Electrode2": "1",
                                            "ResultValue": 1000000,
                                        }
                                    ],
                                },
                            }
                        ],
                    }
                ],
            }
            imp_info = _DP.process_impedance_data(
                raw_hi["Impedance"], raw_json=raw_hi
            )
            imp_info["clinical_triage"]["short_ohm_threshold"] = 10**400
            dv = _DV()
            dv.display_impedance_matrix_heatmaps(imp_info)
            scales = []
            for cap in dv._captured_report_figures:
                for tr in cap["fig"].data:
                    if getattr(tr, "type", "") == "heatmap":
                        scales.append([pt[0] for pt in tr.colorscale])
            _st.session_state["_hm_scales"] = scales

        at_hm = AppTest.from_function(_dlv_app, default_timeout=60).run()
        self.assertEqual([e.message for e in at_hm.exception], [])
        self.assertTrue(at_hm.session_state["_hm_scales"])
        for stops in at_hm.session_state["_hm_scales"]:
            self.assertEqual(stops, sorted(stops))


class TestSantaRound9AuditRemediations(unittest.TestCase):
    """Regression contracts for Santa Round-9 (Rho & Sigma) findings."""

    def test_canonical_lead_config_and_malformed_containers_across_pipelines(
        self,
    ) -> None:
        """Sigma H1 + Rho H1/H2/L2: LeadConfiguration & non-list JSON guards."""
        from core.config import (
            extract_lead_configuration_items,
            infer_default_band_code,
            safe_dict_list,
        )
        from core.diagnostics import (
            build_zero_phi_repro_skeleton,
            summarize_dataset_structure,
        )

        # Canonical helper contract
        self.assertEqual(extract_lead_configuration_items(None), [])
        self.assertEqual(
            extract_lead_configuration_items({"LeadConfiguration": 123}), []
        )
        self.assertEqual(safe_dict_list(123), [])
        self.assertEqual(safe_dict_list({"a": 1}), [{"a": 1}])

        raw_bad_lead = {
            "LeadConfiguration": {
                "Final": 123,
                "Initial": {
                    "Hemisphere": "HemisphereLocationDef.Left",
                    "Model": "LeadModelDef.B33005",
                    "LeadLocation": "LeadLocationDef.STN",
                },
            },
            "Groups": {
                "Final": [
                    {
                        "GroupId": "GroupIdDef.GROUP_A",
                        "ActiveGroup": True,
                        "ProgramSettings": {
                            "SensingChannel": 123,
                            "LeftHemisphere": {"Programs": 123},
                        },
                    },
                    {
                        "GroupId": "GroupIdDef.GROUP_B",
                        "ActiveGroup": False,
                        "ProgramSettings": 123,
                    },
                ]
            },
            "GroupHistory": [
                {
                    "SessionDate": "2026-01-01T10:00:00Z",
                    "Groups": [
                        {
                            "GroupId": "GroupIdDef.GROUP_A",
                            "ActiveGroup": True,
                            "ProgramSettings": {
                                "LeftHemisphere": 123,
                                "RightHemisphere": {"Programs": 123},
                            },
                        }
                    ],
                }
            ],
            "Impedance": [
                {
                    "SessionDate": "2026-01-01T10:00:00Z",
                    "ImpedanceStatus": "OK",
                    "Hemisphere": 123,
                },
                {
                    "SessionDate": "2026-01-02T10:00:00Z",
                    "ImpedanceStatus": "OK",
                    "Hemisphere": [
                        {
                            "Hemisphere": "HemisphereLocationDef.Left",
                            "SessionImpedance": {"Monopolar": 123},
                        },
                        {
                            "Hemisphere": "HemisphereLocationDef.Right",
                            "SessionImpedance": {
                                "Monopolar": [
                                    {
                                        "Electrode1": "Case",
                                        "Electrode2": "0",
                                        "ResultValue": 10**400,
                                    },
                                    {
                                        "Electrode1": "Case",
                                        "Electrode2": "1",
                                        "ResultValue": True,
                                    },
                                ]
                            },
                        },
                    ],
                },
            ],
            "DiagnosticData": {
                "LFPTrendLogs": {
                    "HemisphereLocationDef.Left": {
                        "2026-01-01": [
                            {
                                "DateTime": "2026-01-01T10:00:00Z",
                                "LFP": 100.0,
                                "AmplitudeInMilliAmps": 2.0,
                            }
                        ]
                    }
                }
            },
        }
        self.assertEqual(infer_default_band_code(raw_bad_lead), "beta_13_30")
        m_bad = DataModel()
        m_bad.load_and_process_data(
            json.dumps(raw_bad_lead).encode("utf-8"), file_name="bad_lead.json"
        )
        struct_s = summarize_dataset_structure(m_bad)
        self.assertIn("B33005", struct_s["lead_models"])
        skel = build_zero_phi_repro_skeleton(m_bad)
        self.assertEqual(skel["leads"][0]["model"], "LEAD_B33005")
        self.assertIsNotNone(m_bad.get_data("Impedance"))
        self.assertIsNotNone(
            m_bad.get_data("LFP Timeline", selected_dates=["2026-01-01"])
        )
        self.assertIsNotNone(m_bad.get_group_history())
        # Timeline helpers with ProgramSettings: 123 and empty/non-dict ch
        self.assertFalse(DataProcessor._hemi_matches(None, "Left"))
        self.assertFalse(DataProcessor._hemi_matches({}, "Left"))
        self.assertFalse(
            DataProcessor._has_valid_adaptive_thresholds(
                {"ProgramSettings": 123}, "Left"
            )
        )
        self.assertEqual(
            DataProcessor.get_adaptive_mode_for_hemi(
                {"ProgramSettings": 123}, "Left"
            ),
            "nonadaptive",
        )

        # Multi-file merge preserves newer visit's Initial-only / list LeadConfiguration
        v1 = json.dumps(
            {
                "SessionDate": "2026-01-01T10:00:00Z",
                "DeviceInformation": {
                    "Final": {"NeurostimulatorSerialNumber": "SN9"}
                },
                "LeadConfiguration": {
                    "Final": [
                        {
                            "Hemisphere": "HemisphereLocationDef.Left",
                            "Model": "LeadModelDef.3389",
                        }
                    ]
                },
            }
        ).encode("utf-8")
        v2 = json.dumps(
            {
                "SessionDate": "2026-02-01T10:00:00Z",
                "DeviceInformation": {
                    "Final": {"NeurostimulatorSerialNumber": "SN9"}
                },
                "LeadConfiguration": {
                    "Initial": [
                        {
                            "Hemisphere": "HemisphereLocationDef.Left",
                            "Model": "LeadModelDef.B33005",
                        }
                    ]
                },
            }
        ).encode("utf-8")
        m_mg = DataModel()
        m_mg.load_and_process_multi([v1, v2], ["v1.json", "v2.json"])
        self.assertEqual(
            m_mg.lead_config_info["Left hemisphere"]["Model"], "B33005"
        )

    def test_streaming_bool_stim_on_asymmetric_rollover_and_view_fallback(
        self,
    ) -> None:
        """Sigma H2/M4/L8 + Rho M3/M4: bool mA, 10**400, asymmetric rollover, view."""
        from streamlit.testing.v1 import AppTest

        big = 10**400
        # Sigma H2: bool mA NEVER classifies as STIM-ON; 10**400 never crashes load
        m_st = DataModel()
        m_st.load_and_process_data(
            json.dumps(
                {
                    "BrainSenseTimeDomain": [
                        {
                            "FirstPacketDateTime": "2026-01-01T00:00:00Z",
                            "Channel": "ZERO_TWO_LEFT",
                            "SampleRateInHz": 250,
                            "TimeDomainData": [0.1] * 100,
                        }
                    ],
                    "BrainSenseLfp": [
                        {
                            "FirstPacketDateTime": "2026-01-01T00:00:00Z",
                            "Channel": "ZERO_TWO_LEFT",
                            "SampleRateInHz": 2,
                            "LfpData": [
                                {
                                    "TicksInMs": big,
                                    "Left": {"LFP": 50, "mA": True},
                                },
                                {
                                    "TicksInMs": -1e308,
                                    "Left": {"LFP": 55, "mA": big},
                                },
                                {
                                    "TicksInMs": 1e308,
                                    "Left": {"LFP": 60, "mA": None},
                                },
                            ],
                        }
                    ],
                }
            ).encode("utf-8"),
            file_name="bool_ma.json",
        )
        td_df = m_st.get_brainsense_timedomain_records()
        self.assertEqual(len(td_df), 1)
        self.assertNotIn("STIM-ON", str(td_df.iloc[0]["DBS Settings"]))
        lfp_df = m_st.get_brainsense_lfp_records()
        self.assertEqual(len(lfp_df), 1)

        # Rho M4 + Sigma L8: asymmetric pre-rollover Right-only -> Left post-rollover
        paired_asym = DataProcessor.extract_paired_brainsense_lfp_for_channel(
            {
                "FirstPacketDateTime": "2026-01-01T00:00:00Z",
                "Channel": "ZERO_TWO_LEFT",
                "TimeDomainData": [0.1] * 750,
                "SampleRateInHz": 250,
                "TicksInMses": "3275300,3276300,3277300",
                "GlobalPacketSizes": "250,250,250",
            },
            lfp_records=[
                {
                    "FirstPacketDateTime": "2026-01-01T00:00:00Z",
                    "Channel": "ZERO_TWO_LEFT",
                    "SampleRateInHz": 2,
                    "LfpData": [
                        {"TicksInMs": 3275300, "Right": {"LFP": 80, "mA": 1.0}},
                        {"TicksInMs": 3275800, "Right": {"LFP": 82, "mA": 1.0}},
                        {"TicksInMs": 3276300, "Right": {"LFP": 84, "mA": 1.0}},
                        {"TicksInMs": 0, "Left": {"LFP": 100, "mA": 1.5}},
                        {"TicksInMs": 500, "Left": {"LFP": 110, "mA": 1.5}},
                        {"TicksInMs": 1000, "Left": {"LFP": 120, "mA": 1.5}},
                    ],
                }
            ],
        )
        self.assertEqual(
            [p["t_sec"] for p in paired_asym["points"]], [1.5, 2.0, 2.5]
        )
        self.assertFalse(any(p["gap_before"] for p in paired_asym["points"]))

        # Sigma M4 + Rho M3: display_brainsense_lfp without TicksInSec + bad SampleRateInHz
        def _lfp_no_ticks_app() -> None:
            from view import DataView as _DV

            _DV().display_brainsense_lfp(
                [
                    {
                        "key": "no_ticks_bad_fs",
                        "SampleRateInHz": "bad",
                        "Left_LFP": [100.0, 110.0, 120.0],
                        "Left_mA": [1.0, 1.5, 2.0],
                        "Right_LFP": [],
                        "Right_mA": [],
                    },
                    {
                        "key": "no_ticks_big_fs",
                        "SampleRateInHz": 10**400,
                        "Left_LFP": [],
                        "Left_mA": [],
                        "Right_LFP": [80.0, 85.0],
                        "Right_mA": [1.0, 1.2],
                    },
                ]
            )

        at_nt = AppTest.from_function(
            _lfp_no_ticks_app, default_timeout=60
        ).run()
        self.assertEqual([e.message for e in at_nt.exception], [])

    def test_emr_battery_unknown_lead_meta_workbench_and_snapshot_mapping(
        self,
    ) -> None:
        """Sigma M3/M5/L6/L7 + Rho M1/M2/L1: battery, EMR, workbench, Mapping."""
        from types import MappingProxyType

        from streamlit.testing.v1 import AppTest

        from core.report_exporter import ClinicalReportExporter, _is_scalar_na

        big = 10**400

        # Rho L1: _positive_short_thr rejects 0 < x < 1
        self.assertIsNone(DataModel._positive_short_thr(0.5))

        # Sigma L6 + L7: pd.Categorical NA check & MappingProxyType snapshot encode
        self.assertFalse(_is_scalar_na(pd.Categorical(["a", "b"])))
        self.assertEqual(
            DataProcessor.encode_for_snapshot(MappingProxyType({"k": 1})),
            {"k": 1},
        )

        # Rho M1: non-finite/bool battery emits Unknown (never OK); voltage-only emits V
        m_unk = DataModel()
        m_unk.load_and_process_data(
            (
                b'{"BatteryInformation": {"BatteryPercentage": true, '
                b'"EstimatedBatteryLifeMonths": NaN, "BatteryVoltage": Infinity}}'
            ),
            file_name="unk_batt.json",
        )
        self.assertIn(
            "Battery: UNKNOWN", m_unk.generate_emr_clinical_note(lang="EN")
        )
        self.assertNotIn(
            "Battery: OK", m_unk.generate_emr_clinical_note(lang="EN")
        )
        self.assertIn("Unbekannt", m_unk.generate_emr_clinical_note(lang="DE"))
        self.assertNotIn(
            "Batterie: OK", m_unk.generate_emr_clinical_note(lang="DE")
        )
        self.assertIn("未知", m_unk.generate_emr_clinical_note(lang="ZH"))
        self.assertNotIn(
            "电池状态: OK", m_unk.generate_emr_clinical_note(lang="ZH")
        )

        m_v = DataModel()
        m_v.load_and_process_data(
            json.dumps({"BatteryInformation": {"BatteryVoltage": 2.5}}).encode(
                "utf-8"
            ),
            file_name="v_only.json",
        )
        en_v = m_v.generate_emr_clinical_note(lang="EN")
        self.assertIn("2.50 V", en_v)
        self.assertNotIn("Battery: OK", en_v)

        # Sigma M3 + Rho M2: malformed lead_metadata in generate_clinical_emr_note_summary & HTML
        html_emr = ClinicalReportExporter.generate_readonly_html_report(
            model=m_unk,
            export_context={
                "selected_data": ["Impedance"],
                "precomputed_plot_data": {
                    "Impedance": {
                        "lead_metadata": {
                            "Left": "bad",
                            "Right": {"short_ohm_threshold": None},
                        },
                        "Monopolar": {
                            "Right": {"2026-01-01": {"Monopolar_0": 1000}}
                        },
                    }
                },
            },
            lang="EN",
        ).decode("utf-8")
        self.assertIn("ELECTRODE IMPEDANCE", html_emr)

        # Sigma M5 + Rho M1/M2: _build_fallback_sidebar_summary & per-hemi 10**400/NaN/bool
        from view import DataView

        m_fb = DataModel()
        m_fb._akku_info = {
            "Battery Percentage": big,
            "Estimated Battery Life Months": float("inf"),
        }
        fb_sb = DataView._build_fallback_sidebar_summary(
            {}, {}, m_fb._akku_info, {}
        )
        self.assertIsNone(fb_sb["hardware"]["battery_pct"])
        self.assertIsNone(fb_sb["hardware"]["battery_months"])

        def _hemi_bad_thr_app() -> None:
            from processor import DataProcessor as _DP
            from view import DataView as _DV

            raw_z = {
                "Impedance": [
                    {
                        "SessionDate": "2026-01-01T10:00:00Z",
                        "ImpedanceStatus": "OK",
                        "Hemisphere": [
                            {
                                "Hemisphere": "HemisphereLocationDef.Left",
                                "SessionImpedance": {
                                    "Monopolar": [
                                        {
                                            "Electrode1": "Case",
                                            "Electrode2": "0",
                                            "ResultValue": 1000,
                                        }
                                    ]
                                },
                            }
                        ],
                    },
                    {
                        "SessionDate": "2026-02-01T10:00:00Z",
                        "ImpedanceStatus": "OK",
                        "Hemisphere": [
                            {
                                "Hemisphere": "HemisphereLocationDef.Left",
                                "SessionImpedance": {
                                    "Monopolar": [
                                        {
                                            "Electrode1": "Case",
                                            "Electrode2": "0",
                                            "ResultValue": 1200,
                                        }
                                    ]
                                },
                            }
                        ],
                    },
                ]
            }
            imp_d = _DP.process_impedance_data(
                raw_z["Impedance"], raw_json=raw_z
            )
            h_l = imp_d["clinical_triage"]["hemispheres"]["Left"]
            h_l["short_ohm_threshold"] = 10**400
            h_l["contacts"][0]["ohm"] = True
            h_l["contacts"][0]["delta_vs_v1"] = 10**400
            _DV().display_impedance_matrix_heatmaps(imp_d)

        at_wb = AppTest.from_function(
            _hemi_bad_thr_app, default_timeout=60
        ).run()
        self.assertEqual([e.message for e in at_wb.exception], [])


class TestSantaRound10AuditRemediations(unittest.TestCase):
    """Regression contracts for Santa Round-10 (Tau & Upsilon) findings."""

    def test_tau_upsilon_h1_m1_timeline_malformed_groups_and_hemi_match(
        self,
    ) -> None:
        """Tau/Upsilon H1 & Upsilon M1: timeline ProgramSettings/Groups & _hemi_matches."""
        # Upsilon M1: empty or missing HemisphereLocation must NEVER match Left/Right
        self.assertFalse(
            DataProcessor._hemi_matches({"Channel": "ZERO_TWO"}, "Left")
        )
        self.assertFalse(
            DataProcessor._hemi_matches({"Channel": "ZERO_TWO"}, "Right")
        )
        self.assertFalse(
            DataProcessor._hemi_matches({"HemisphereLocation": ""}, "Left")
        )
        self.assertEqual(
            DataProcessor._extract_hemi_amp_limits_from_ps(123, "Left"),  # type: ignore[arg-type]
            (None, None),
        )

        base_trend = {
            "DiagnosticData": {
                "LFPTrendLogs": {
                    "HemisphereLocationDef.Left": {
                        "2026-01-01": [
                            {
                                "DateTime": "2026-01-01T10:00:00Z",
                                "LFP": 100.0,
                                "AmplitudeInMilliAmps": 2.0,
                            }
                        ]
                    }
                }
            }
        }
        malformed_variants = [
            {
                **base_trend,
                "Groups": {
                    "Final": [
                        {
                            "GroupId": "GroupIdDef.GROUP_A",
                            "ActiveGroup": True,
                            "ProgramSettings": 123,
                        }
                    ]
                },
            },
            {
                **base_trend,
                "Groups": {
                    "Final": [
                        {
                            "GroupId": "GroupIdDef.GROUP_A",
                            "ActiveGroup": True,
                            "ProgramSettings": {
                                "SensingChannel": [
                                    {
                                        "HemisphereLocation": "HemisphereLocationDef.Left",
                                        "SensingSetup": 123,
                                    }
                                ]
                            },
                        }
                    ]
                },
            },
            {
                **base_trend,
                "Groups": {
                    "Final": [
                        {
                            "GroupId": "GroupIdDef.GROUP_A",
                            "ActiveGroup": True,
                            "ProgramSettings": {
                                "SensingChannel": [
                                    {
                                        "HemisphereLocation": "HemisphereLocationDef.Left",
                                        "SensingSetup": {
                                            "AveragingDurationInMilliSeconds": "bad"
                                        },
                                    }
                                ]
                            },
                        }
                    ]
                },
            },
            {**base_trend, "GroupHistory": 123, "Groups": 123},
            {
                **base_trend,
                "GroupHistory": [
                    {"SessionDate": "2026-01-01T08:00:00Z", "Groups": 123}
                ],
                "Groups": {"Final": 123, "Initial": 123},
            },
            {
                **base_trend,
                "GroupHistory": [
                    {
                        "SessionDate": "2026-01-01T08:00:00Z",
                        "Groups": [
                            {
                                "GroupId": "GroupIdDef.GROUP_A",
                                "ActiveGroup": True,
                                "ProgramSettings": {
                                    "SensingChannel": [
                                        {
                                            "HemisphereLocation": "HemisphereLocationDef.Left",
                                            "SensingSetup": 123,
                                        }
                                    ]
                                },
                            }
                        ],
                    }
                ],
            },
        ]
        for idx, payload in enumerate(malformed_variants):
            m = DataModel()
            m.load_and_process_data(
                json.dumps(payload).encode("utf-8"),
                file_name=f"tl_bad_{idx}.json",
            )
            self.assertIsNotNone(
                m.get_data("LFP Timeline", selected_dates=["2026-01-01"])
            )
            self.assertIsNotNone(m.get_group_history())

    def test_tau_upsilon_h2_l1_therapy_snapshot_status_and_bool_battery_status(
        self,
    ) -> None:
        """Tau/Upsilon H2 & Tau L1: NONE/STIMULATION_OFF, bool/10**400 snapshot, bool BatteryStatus."""
        big = 10**400
        for stim_val in ("StimStatusDef.NONE", "StimulationStatusDef.OFF"):
            m = DataModel()
            m.load_and_process_data(
                json.dumps(
                    {
                        "Stimulation": {
                            "InitialStimStatus": stim_val,
                            "FinalStimStatus": stim_val,
                        },
                        "BrainSenseTimeDomain": [
                            {
                                "FirstPacketDateTime": "2026-01-01T00:00:00Z",
                                "Channel": "ZERO_TWO_LEFT",
                                "SampleRateInHz": 250,
                                "TimeDomainData": [0.1] * 25,
                            }
                        ],
                    }
                ).encode("utf-8"),
                file_name="stim_off.json",
            )
            td = m.get_brainsense_timedomain_records()
            self.assertNotIn("STIM-ON", str(td.iloc[0]["DBS Settings"]))

        # Bool / 10**400 TherapySnapshot never misclassifies or raises OverflowError
        for snap_in in (
            {"Left": {"AmplitudeInMilliAmps": True, "RateInHz": True}},
            {"Left": {"AmplitudeInMilliAmps": big, "RateInHz": big}},
        ):
            m_b = DataModel()
            m_b.load_and_process_data(
                json.dumps(
                    {
                        "BrainSenseTimeDomain": [
                            {
                                "FirstPacketDateTime": "2026-01-01T00:00:00Z",
                                "Channel": "ZERO_TWO_LEFT",
                                "SampleRateInHz": 250,
                                "TimeDomainData": [0.1] * 25,
                                "TherapySnapshot": snap_in,
                            }
                        ]
                    }
                ).encode("utf-8"),
                file_name="snap_bad.json",
            )
            td_b = m_b.get_brainsense_timedomain_records()
            self.assertEqual(
                str(td_b.iloc[0]["DBS Settings"]), "DBS-OFF / 0 mA"
            )

        # String / 10**400 / True RateInHertz in Groups when Stim is ON
        for bad_rate in ("bad", big, True):
            m_r = DataModel()
            m_r.load_and_process_data(
                json.dumps(
                    {
                        "Stimulation": {
                            "InitialStimStatus": "StimStatusDef.ON"
                        },
                        "Groups": {
                            "Final": [
                                {
                                    "ActiveGroup": True,
                                    "ProgramSettings": {
                                        "RateInHertz": bad_rate
                                    },
                                }
                            ]
                        },
                        "BrainSenseTimeDomain": [
                            {
                                "FirstPacketDateTime": "2026-01-01T00:00:00Z",
                                "Channel": "ZERO_TWO_LEFT",
                                "SampleRateInHz": 250,
                                "TimeDomainData": [0.1] * 25,
                            }
                        ],
                    }
                ).encode("utf-8"),
                file_name="bad_rate.json",
            )
            td_r = m_r.get_brainsense_timedomain_records()
            self.assertEqual(str(td_r.iloc[0]["DBS Settings"]), "STIM-ON")

        # Tau L1: bool BatteryStatus never renders as "Battery: True"
        m_bs = DataModel()
        m_bs.load_and_process_data(
            json.dumps({"BatteryInformation": {"BatteryStatus": True}}).encode(
                "utf-8"
            ),
            file_name="bool_bst.json",
        )
        self.assertEqual(m_bs.akku_info["Battery Status"], "Unknown")
        self.assertNotIn("True", m_bs.generate_emr_clinical_note(lang="EN"))

    def test_tau_m1_m2_m3_upsilon_m2_m3_l1_l2_sensight_mcr_ticks_and_triage(
        self,
    ) -> None:
        """Tau M1-M3/L2-L3 & Upsilon M2-M3/L1: SenSight 350Ω MCR/diag, ticks, voltage."""
        from core.diagnostics import build_zero_phi_repro_skeleton

        big = 10**400
        # Tau M1 + Upsilon M2: SenSight B33005 300 Ohm flagged in MCR & diagnostics;
        # malformed ElectrodeState=123 & amp=10**400/True survive cleanly
        raw_ss = {
            "LeadConfiguration": {
                "Final": [
                    {
                        "Hemisphere": "HemisphereLocationDef.Left",
                        "Model": "LeadModelDef.B33005",
                        "LeadLocation": "LeadLocationDef.STN",
                    }
                ]
            },
            "Groups": {
                "Final": [
                    {
                        "GroupId": "GroupIdDef.GROUP_A",
                        "ActiveGroup": True,
                        "ProgramSettings": {
                            "SensingChannel": [
                                {
                                    "HemisphereLocation": "HemisphereLocationDef.Left",
                                    "ElectrodeState": 123,
                                }
                            ],
                            "LeftHemisphere": {
                                "Programs": [
                                    {
                                        "AmplitudeInMilliAmps": big,
                                        "ElectrodeState": [
                                            {
                                                "Electrode": "ElectrodeDef.SenSight_1a",
                                                "ElectrodeStateResult": "Negative",
                                                "ElectrodeAmplitudeInMilliAmps": True,
                                            }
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
                    "SessionDate": "2026-01-01T10:00:00Z",
                    "ImpedanceStatus": "OK",
                    "Hemisphere": [
                        {
                            "Hemisphere": "HemisphereLocationDef.Left",
                            "SessionImpedance": {
                                "Monopolar": [
                                    {
                                        "Electrode1": "Case",
                                        "Electrode2": "ElectrodeDef.SenSight_1a",
                                        "ResultValue": 300,
                                    }
                                ]
                            },
                        }
                    ],
                }
            ],
            "BrainSenseTimeDomain": [
                {
                    "FirstPacketDateTime": "2026-01-01T10:00:00Z",
                    "Channel": "ZERO_THREE_LEFT",
                    "SampleRateInHz": big,
                    "TicksInMses": f"1000,{big}",
                    "GlobalPacketSizes": f"62,{big}",
                    "GlobalSequences": "0,1",
                    "TimeDomainData": [0.0] * 125,
                },
                {
                    "FirstPacketDateTime": "2026-01-01T10:05:00Z",
                    "Channel": "ZERO_THREE_LEFT",
                    "SampleRateInHz": 250.0,
                    "GlobalPacketSizes": [62, float("inf"), float("nan")],
                    "TimeDomainData": [0.0] * 62,
                },
            ],
            "BatteryInformation": {"BatteryVoltage": 2.5},
        }
        m_ss = DataModel()
        m_ss.load_and_process_data(
            json.dumps(raw_ss).encode("utf-8"), file_name="ss_r10.json"
        )
        clin = DataProcessor._extract_active_clinical_contacts(raw_ss)
        self.assertEqual(clin["Left"]["short_ohm_threshold"], 350)
        self.assertTrue(clin["Left"]["monopolar_impedance"]["1A"]["is_flagged"])
        self.assertIn(
            "Short (<350Ω)",
            clin["Left"]["monopolar_impedance"]["1A"]["display"],
        )
        self.assertIsNone(clin["Left"]["active_contacts"]["1A"])

        # Tau M1 + M3: diagnostics skeleton counts 300 Ohm on B33005 as n_short == 1
        # and survives 10**400 / inf / nan in GlobalPacketSizes & SampleRateInHz
        skel = build_zero_phi_repro_skeleton(m_ss)
        self.assertEqual(skel["impedance_visits"][0]["n_short"], 1)

        # Upsilon M3 + Tau L3: extreme finite ticks [-1e308, 1e308] never emit inf
        pd_ext = DataProcessor.prepare_brainsense_lfp_plot_data(
            {
                "ext": {
                    "SampleRateInHz": 2.0,
                    "LfpData": [
                        {"TicksInMs": big, "Left": {"LFP": 50.0, "mA": 1.0}},
                        {"TicksInMs": -1e308, "Left": {"LFP": 55.0, "mA": 1.0}},
                        {"TicksInMs": 1e308, "Left": {"LFP": 60.0, "mA": 1.0}},
                    ],
                }
            }
        )
        self.assertEqual(pd_ext[0]["TicksInSec"], [0.0, 0.5, 1.0])
        self.assertTrue(all(np.isfinite(t) for t in pd_ext[0]["TicksInSec"]))

        # Upsilon L1: EN Data Summary shows 2.50 V on voltage-only BatteryInformation
        en_v = DataProcessor.generate_clinical_emr_note_summary(model=m_ss)[
            "emr_plain_text"
        ]
        self.assertIn("Battery Status: 2.50 V", en_v)

        # Tau L2: direct _build_visit_clinical_triage with malformed lead_meta
        tr_bad = DataProcessor._build_visit_clinical_triage(
            flat_items=[
                {
                    "Hemisphere": "Left",
                    "Type": "Monopolar",
                    "Electrode1": "Case",
                    "Electrode2": "0",
                    "ResultValue": 1000,
                },
                {
                    "Hemisphere": "Right",
                    "Type": "Bipolar",
                    "Electrode1": "0",
                    "Electrode2": "1",
                    "ResultValue": 1000,
                },
            ],
            raw_status="OK",
            lead_meta={
                "Left": "bad",
                "Right": {"short_ohm_threshold": big},
            },
        )
        self.assertEqual(
            tr_bad["hemispheres"]["Left"]["short_ohm_threshold"], 250.0
        )
        self.assertEqual(
            tr_bad["hemispheres"]["Right"]["short_ohm_threshold"], 250.0
        )


class TestSantaRound11AuditRemediations(unittest.TestCase):
    """Contracts for Santa Round-11 Chi & Phi audit remediations."""

    def test_sample_rate_and_overflow_sanitization_across_model_and_dsp(
        self,
    ) -> None:
        """Chi H1 + Phi H1 + Chi M1 + Chi M3 + Phi L4: giant/bool fs & TD."""
        from core.diagnostics import (
            build_zero_phi_repro_skeleton,
            summarize_stage_shapes,
        )
        from core.session_store import as_readonly_float64_array

        big = 10**400
        raw_bad = {
            "SessionDate": "2026-06-01T10:00:00Z",
            "DeviceInformation": {
                "Final": {"NeurostimulatorModel": "Percept PC"}
            },
            "Groups": {
                "Final": [
                    {
                        "GroupId": "GroupIdDef.GROUP_A",
                        "ActiveGroup": True,
                        "ProgramSettings": {
                            "RateInHertz": big,
                            "RateInHz": 130.0,
                        },
                    },
                    {
                        "GroupId": "GroupIdDef.GROUP_B",
                        "ActiveGroup": False,
                        "ProgramSettings": {
                            "RateInHertz": True,
                            "RateInHz": float("inf"),
                        },
                    },
                ]
            },
            "BrainSenseLfp": [
                {
                    "FirstPacketDateTime": "2026-06-01T10:00:00Z",
                    "Channel": "ZERO_TWO_LEFT",
                    "SampleRateInHz": big,
                    "LfpData": [
                        {
                            "Seq": 1,
                            "TicksInMs": 1000,
                            "Left": {"LFP": 100.0, "mA": 2.0},
                        }
                    ],
                },
                {
                    "FirstPacketDateTime": "2026-06-01T10:01:00Z",
                    "Channel": "ZERO_TWO_RIGHT",
                    "SampleRateInHz": True,
                    "LfpData": [
                        {
                            "Seq": 1,
                            "TicksInMs": 1000,
                            "Right": {"LFP": 90.0, "mA": 1.5},
                        }
                    ],
                },
            ],
            "BrainSenseTimeDomain": [
                {
                    "FirstPacketDateTime": "2026-06-01T10:00:00Z",
                    "Channel": "ZERO_TWO_LEFT",
                    "SampleRateInHz": big,
                    "TimeDomainData": [big, "bad", 1.0, 2.0],
                },
                {
                    "FirstPacketDateTime": "2026-06-01T10:00:00Z",
                    "Channel": "ZERO_TWO_RIGHT",
                    "SampleRateInHz": True,
                    "TimeDomainData": [1.0, 2.0, 3.0, 4.0],
                },
            ],
            "LfpMontageTimeDomain": [
                {
                    "FirstPacketDateTime": "2026-06-01T10:05:00Z",
                    "Channel": "ZERO_TWO_LEFT",
                    "SampleRateInHz": big,
                    "TimeDomainData": [1.0, 2.0, 3.0, 4.0],
                }
            ],
            "GroupHistory": [
                {
                    "SessionDate": "2026-06-01T09:00:00Z",
                    "Groups": [
                        {
                            "GroupId": "GroupIdDef.GROUP_A",
                            "ActiveGroup": True,
                            "ProgramSettings": {
                                "SensingChannel": [
                                    {
                                        "HemisphereLocation": "Left",
                                        "Channel": 123,
                                        "AdaptiveTherapyStatus": 123,
                                    }
                                ]
                            },
                        }
                    ],
                }
            ],
        }
        m = DataModel()
        m.load_and_process_data(json.dumps(raw_bad).encode("utf-8"))

        lfp_rows = m.get_brainsense_lfp_records("BrainSense LFP")
        self.assertEqual(len(lfp_rows), 2)
        self.assertIsNone(lfp_rows[0]["Sample Rate (Hz)"])
        self.assertIsNone(lfp_rows[1]["Sample Rate (Hz)"])

        td_df = m._build_timedomain_records_df(raw_bad["BrainSenseTimeDomain"])
        self.assertEqual(len(td_df), 1)
        self.assertEqual(td_df.iloc[0]["Sample Rate (Hz)"], "")

        lm_df = m.get_lfp_montage_timedomain_records()
        self.assertEqual(len(lm_df), 1)
        self.assertEqual(lm_df.iloc[0]["Sample Rate (Hz)"], "")

        # Chi M1: apply_stim_artifact_removal skips big/True/inf, keeps 130.0
        with patch.object(
            DataProcessor,
            "apply_stim_artifact_removal",
            side_effect=lambda data, params: params,
        ) as mock_sar:
            sar_params = m.apply_stim_artifact_removal([], {})
            mock_sar.assert_called_once()
        self.assertEqual(sar_params.get("candidate_rates_hz"), [130.0])

        # Phi L4: malformed left RateInHz=True does not block valid right 130.0
        snap_str = m.format_therapy_snapshot(
            {
                "Left": {"RateInHz": True, "AmplitudeInMilliAmps": 2.0},
                "Right": {"RateInHz": 130.0, "AmplitudeInMilliAmps": 2.0},
            }
        )
        self.assertEqual(snap_str, "130 Hz DBS")

        # Chi M2 / Phi L1: GroupHistory with numeric AdaptiveTherapyStatus=123
        gh_df = m.get_group_history()
        self.assertFalse(gh_df.empty)

        # Chi M3: session_store & diagnostics & compute_timedomain_record_id
        ro_out = as_readonly_float64_array([big, 1.0])
        self.assertEqual(ro_out, [big, 1.0])
        rec_id = DataProcessor.compute_timedomain_record_id(
            raw_bad["BrainSenseTimeDomain"][0]
        )
        self.assertEqual(len(rec_id), 64)
        skel = build_zero_phi_repro_skeleton(m)
        td_sk = [
            e for e in skel["streams"] if e["section"] == "BrainSenseTimeDomain"
        ]
        self.assertEqual(td_sk[0]["n_nans"], 2)
        shape_sum = summarize_stage_shapes(
            [
                {
                    "key": "k1",
                    "ch_bad": {
                        "SampleRateInHz": big,
                        "TimeDomainData": [1.0, 2.0],
                    },
                    "ch_bool": {
                        "SampleRateInHz": True,
                        "TimeDomainData": [1.0, 2.0],
                    },
                    "ch_ok": {
                        "SampleRateInHz": 250.0,
                        "TimeDomainData": [1.0, 2.0],
                    },
                }
            ]
        )
        self.assertEqual(shape_sum["fs_hz"], [250.0])

        # Streaming & spectral DSP callers reject/fallback invalid fs cleanly
        self.assertEqual(DataProcessor.safe_float_signal_array(None).size, 0)
        t_r, s_r, _ = DataProcessor.reconstruct_timedomain_with_gaps(
            {"TimeDomainData": [1.0, 2.0, 3.0], "SampleRateInHz": big}
        )
        self.assertEqual(len(t_r), 3)
        self.assertEqual(len(s_r), 3)

        td_bad_list = [
            {
                "key": "rec1",
                "ch_big": {
                    "SampleRateInHz": big,
                    "TimeDomainData": [0.1, 0.2, 0.3, 0.4] * 100,
                },
                "ch_bool": {
                    "SampleRateInHz": True,
                    "TimeDomainData": [0.1, 0.2, 0.3, 0.4] * 100,
                },
                "ch_ovf_sig": {
                    "SampleRateInHz": 250.0,
                    "TimeDomainData": [big, 1.0, 2.0, 3.0],
                },
            }
        ]
        pd_bp = DataProcessor.prepare_brainsense_timedomain_plot_data(
            {"rec1": {k: v for k, v in td_bad_list[0].items() if k != "key"}},
            bandpass_filter={
                "low_freq": 5.0,
                "high_freq": 40.0,
                "filter_order": 2,
            },
        )
        self.assertIsNone(pd_bp[0]["ch_big"]["SampleRateInHz"])
        self.assertIsNone(pd_bp[0]["ch_bool"]["SampleRateInHz"])

        bp_out = DataProcessor.apply_bandpass_filter(
            td_bad_list,
            {"low_freq": 5.0, "high_freq": 40.0, "filter_order": 2},
        )
        self.assertEqual(len(bp_out), 1)
        pats_out = DataProcessor.apply_pats_ecg_removal(
            [
                {
                    "key": "rec_p",
                    "ch_big": {
                        "SampleRateInHz": big,
                        "TimeDomainData": [0.1] * 10,
                    },
                    "SampleRateInHz": True,
                    "TimeDomainData": [0.1] * 10,
                }
            ],
            {},
        )
        self.assertIsInstance(pats_out, dict)
        self.assertEqual(len(pats_out.get("timedomain_data", [])), 1)

        dr_out = DataProcessor.compute_streaming_dose_response(
            paired_lfp={
                "sample_rate_hz": True,
                "SampleRateInHz": big,
                "LfpData": [],
            }
        )
        self.assertFalse(dr_out.get("available"))
        dr_fb = DataProcessor.compute_streaming_dose_response(
            paired_lfp={
                "sample_rate_hz": True,
                "SampleRateInHz": 2.0,
                "LfpData": [],
            }
        )
        self.assertFalse(dr_fb.get("available"))

        self.assertEqual(
            DataProcessor.prepare_brainsense_timedomain_spectrogram(
                td_bad_list
            ),
            [],
        )
        self.assertEqual(
            DataProcessor.prepare_brainsense_timedomain_scalogram(td_bad_list),
            [],
        )
        self.assertEqual(
            DataProcessor.prepare_brainsense_timedomain_cfc(td_bad_list),
            [],
        )
        self.assertEqual(
            DataProcessor.prepare_2d_pac_comodulogram(td_bad_list),
            {"individual": [], "averaged": []},
        )
        self.assertEqual(
            DataProcessor.prepare_brainsense_beta_burst_and_trends(td_bad_list),
            [],
        )

    def test_timeline_lfp_overflow_and_channel_and_amp_limits(self) -> None:
        """Chi M2 + Phi L1: timeline LFP/amp/Channel/FrequencyInHertz safety."""
        big = 10**400
        raw_tl = {
            "SessionDate": "2026-06-02T10:00:00Z",
            "DeviceInformation": {
                "Final": {"NeurostimulatorModel": "Percept PC"}
            },
            "Groups": {
                "Final": [
                    {
                        "GroupId": "GroupIdDef.GROUP_A",
                        "ActiveGroup": True,
                        "ProgramSettings": {
                            "SensingChannel": [
                                {
                                    "HemisphereLocation": "Left",
                                    "Channel": 123,
                                    "SensingSetup": {"FrequencyInHertz": True},
                                }
                            ],
                            "LeftHemisphere": {
                                "Programs": [
                                    {
                                        "UpperLimitInMilliAmps": True,
                                        "LowerLimitInMilliAmps": False,
                                    }
                                ]
                            },
                        },
                    }
                ]
            },
            "DiagnosticData": {
                "LFPTrendLogs": {
                    "HemisphereLocationDef.Left": {
                        "2026-06-02": [
                            {
                                "DateTime": "2026-06-02T08:00:00Z",
                                "LFP": big,
                                "AmplitudeInMilliAmps": big,
                            },
                            {
                                "DateTime": "2026-06-02T08:10:00Z",
                                "LFP": True,
                                "AmplitudeInMilliAmps": True,
                            },
                            {
                                "DateTime": "2026-06-02T08:20:00Z",
                                "LFP": 250.0,
                                "AmplitudeInMilliAmps": 2.0,
                            },
                        ]
                    }
                },
                "LfpFrequencySnapshotEvents": [],
            },
            "GroupHistory": [
                {
                    "SessionDate": "2026-06-01T10:00:00Z",
                    "Groups": [
                        {
                            "GroupId": "GroupIdDef.GROUP_A",
                            "ActiveGroup": True,
                            "ProgramSettings": {
                                "SensingChannel": [
                                    {
                                        "HemisphereLocation": "Left",
                                        "Channel": 456,
                                        "SensingSetup": {
                                            "FrequencyInHertz": big
                                        },
                                    }
                                ]
                            },
                        }
                    ],
                }
            ],
        }
        m = DataModel()
        m.load_and_process_data(json.dumps(raw_tl).encode("utf-8"))
        tl_rows = DataProcessor.filter_lfp_trend_logs(
            raw_tl["DiagnosticData"]["LFPTrendLogs"],
            ["2026-06-02"],
            raw_json=raw_tl,
        )
        self.assertEqual(len(tl_rows), 1)
        self.assertEqual(tl_rows[0]["LFP"], [None, None, 250.0])
        self.assertEqual(tl_rows[0]["Amplitude"], [None, None, 2.0])

        emr_tl = DataProcessor.generate_clinical_emr_note_summary(model=m)
        self.assertTrue(emr_tl["emr_plain_text"].strip())
        for lang_k in ("en", "de", "zh"):
            summ = ClinicalReportExporter.generate_emr_clinical_note(
                model=m, lang=lang_k
            )
            self.assertTrue(summ.strip())

        self.assertEqual(
            TimelineProcessor._extract_hemi_amp_limits_from_ps(
                {
                    "LeftHemisphere": {
                        "Programs": [
                            {
                                "UpperLimitInMilliAmps": True,
                                "LowerLimitInMilliAmps": False,
                            }
                        ]
                    }
                },
                "Left",
            ),
            (None, None),
        )

    def test_multi_load_battery_bool_triage_lead_meta_lfp_order_and_mcr(
        self,
    ) -> None:
        """Phi M1/M2/L2/L3 + Chi L1/L2/L3."""
        big = 10**400

        # Phi M2: multi-file load ignores bool BatteryStatus=True
        j1 = {
            "SessionDate": "2026-06-01T10:00:00Z",
            "DeviceInformation": {
                "Final": {
                    "NeurostimulatorModel": "Percept PC",
                    "NeurostimulatorSerialNumber": "SN-BOOL-1",
                }
            },
            "BatteryInformation": {
                "BatteryStatus": True,
                "BatteryVoltage": 2.9,
            },
        }
        j2 = {
            "SessionDate": "2026-06-02T10:00:00Z",
            "DeviceInformation": {
                "Final": {
                    "NeurostimulatorModel": "Percept PC",
                    "NeurostimulatorSerialNumber": "SN-BOOL-2",
                }
            },
            "BatteryInformation": {"BatteryStatus": "BatteryStatusDef.OK"},
        }
        m_multi = DataModel()
        m_multi.load_and_process_multi(
            [
                json.dumps(j1).encode("utf-8"),
                json.dumps(j2).encode("utf-8"),
            ],
            ["v1.json", "v2.json"],
        )
        dev_hist = {
            e["serial_number"]: e
            for e in m_multi._json_data.get("_device_history", [])
        }
        self.assertEqual(dev_hist["SN-BOOL-1"].get("battery_status"), "")
        self.assertEqual(dev_hist["SN-BOOL-2"].get("battery_status"), "OK")

        # Phi M1 + Chi L1: top-level non-dict lead_meta/clin_ctx & bad d_mm
        tr_top = DataProcessor._build_visit_clinical_triage(
            flat_items=[
                {
                    "Hemisphere": "Left",
                    "Type": "Monopolar",
                    "Electrode1": "Case",
                    "Electrode2": "0",
                    "ResultValue": 1000,
                },
                {
                    "Hemisphere": "Right",
                    "Type": "Bipolar",
                    "Electrode1": "0",
                    "Electrode2": "1",
                    "ResultValue": 1000,
                },
            ],
            raw_status="OK",
            lead_meta=123,  # type: ignore[arg-type]
            clin_ctx="bad",  # type: ignore[arg-type]
        )
        self.assertEqual(tr_top["hemispheres"]["Left"]["d_mm"], 2.0)

        tr_dmm = DataProcessor._build_visit_clinical_triage(
            flat_items=[],
            raw_status="OK",
            lead_meta={
                "Left": {"center_pitch_mm": "bad"},
                "Right": {"center_pitch_mm": True},
            },
            clin_ctx={"Left": {"d_mm": 1.5}, "Right": {"d_mm": big}},
        )
        self.assertEqual(tr_dmm["hemispheres"]["Left"]["d_mm"], 1.5)
        self.assertEqual(tr_dmm["hemispheres"]["Right"]["d_mm"], 2.0)

        # Phi L2: reversed overflow ticks preserve original valid_rows order
        pd_rev = DataProcessor.prepare_brainsense_lfp_plot_data(
            {
                "rev": {
                    "SampleRateInHz": 2.0,
                    "LfpData": [
                        {
                            "Seq": 10,
                            "TicksInMs": 1e308,
                            "Left": {"LFP": 100.0, "mA": 1.0},
                        },
                        {
                            "Seq": 20,
                            "TicksInMs": -1e308,
                            "Left": {"LFP": 200.0, "mA": 2.0},
                        },
                    ],
                }
            }
        )
        self.assertEqual(pd_rev[0]["TicksInSec"], [0.0, 0.5])
        self.assertEqual(pd_rev[0]["Seq"], [10, 20])
        self.assertEqual(pd_rev[0]["Left_LFP"], [100.0, 200.0])

        # Chi L2: non-dict/list precomp['Impedance'] falls back to model.get_data
        m_imp = DataModel()
        m_imp.load_and_process_data(
            json.dumps(
                {
                    "SessionDate": "2026-06-03T10:00:00Z",
                    "DeviceInformation": {
                        "Final": {"NeurostimulatorModel": "Percept PC"}
                    },
                    "Impedance": [
                        {
                            "ImpedanceStatus": "ImpedanceStatusDef.OK",
                            "Hemisphere": [
                                {
                                    "Hemisphere": "HemisphereLocationDef.LEFT",
                                    "SessionImpedance": {
                                        "Monopolar": [
                                            {
                                                "Electrode1": "Case",
                                                "Electrode2": "0",
                                                "ResultValue": 1200,
                                            }
                                        ]
                                    },
                                }
                            ],
                        }
                    ],
                    "Groups": {
                        "Final": [
                            {
                                "GroupId": "GroupIdDef.GROUP_A",
                                "ActiveGroup": True,
                                "ProgramSettings": {
                                    "SensingChannel": [
                                        {
                                            "HemisphereLocation": (
                                                "HemisphereLocationDef.LEFT"
                                            ),
                                            "ElectrodeState": [
                                                {
                                                    "Electrode": "ElectrodeDef.E1",
                                                    "ElectrodeStateResult": (
                                                        "ElectrodeStateResultDef.Negative"
                                                    ),
                                                    "AmplitudeInMilliAmps": 2.0,
                                                }
                                            ],
                                        }
                                    ]
                                },
                            }
                        ]
                    },
                }
            ).encode("utf-8")
        )
        snap_imp = DataProcessor.generate_clinical_emr_note_summary(
            model=m_imp,
            export_context={"precomputed_plot_data": {"Impedance": 123}},
        )
        self.assertTrue(snap_imp["emr_plain_text"])
        self.assertIn("normal clinical range", snap_imp["emr_plain_text"])

        # Chi L3: case-insensitive LEFT/RIGHT in MCR contact context
        mcr_ctx = DataProcessor._extract_active_clinical_contacts(
            m_imp._json_data
        )
        self.assertEqual(
            mcr_ctx["Left"]["monopolar_impedance"]["0"]["ohm"], 1200.0
        )

        # Chi H1 / Phi L3: VMD plot with invalid fs
        from views.streaming_view import StreamingViewMixin

        captured_figs: list = []

        class _VmdHarness(StreamingViewMixin):
            def _render_and_capture_plotly(self, fig, **_kw):
                captured_figs.append(fig)

        _VmdHarness().display_brainsense_streaming(
            [
                {
                    "key": "vmd_k",
                    "ch_bad_fs": {
                        "SampleRateInHz": big,
                        "Mode-1": [1.0, 2.0, 3.0],
                    },
                }
            ]
        )
        self.assertEqual(len(captured_figs), 1)
        self.assertEqual(list(captured_figs[0].data[0].x), [0, 1, 2])


class TestSantaRound12AuditRemediations(unittest.TestCase):
    """Contracts for Santa Round-12 Psi & Omega adversarial remediations."""

    def test_overflow_timedomain_ticks_and_inspector_dsp_hardening(
        self,
    ) -> None:
        """Psi M1/M2/L1/L2/L3 + Omega H1/M2: 10**400 TD, ticks, inspector."""
        from core.config import clean_enum_token
        from core.session_store import as_readonly_float64_array
        from views.streaming_view import StreamingViewMixin

        big = 10**400

        # clean_enum_token edge cases
        self.assertEqual(clean_enum_token("ImpedanceStatusDef.OK", "OK"), "OK")
        self.assertEqual(clean_enum_token("Enum.", "OK"), "OK")
        self.assertEqual(clean_enum_token(True, "OK"), "OK")
        self.assertEqual(clean_enum_token(123, ""), "")

        # Psi L1 + L2 + L3: 0-D / 2-D signals, extreme fs, object ndarray
        self.assertEqual(DataProcessor.safe_float_signal_array(123).size, 0)
        self.assertEqual(
            DataProcessor.safe_float_signal_array([[1.0, 2.0]]).size, 0
        )
        self.assertEqual(
            DataProcessor.safe_sample_rate_hz(1e308, default=250.0), 250.0
        )
        self.assertEqual(
            DataProcessor.safe_sample_rate_hz(1e-300, default=250.0), 250.0
        )
        obj_arr = np.array([big, "bad"], dtype=object)
        self.assertIs(as_readonly_float64_array(obj_arr), obj_arr)

        # Psi M1: remove_outliers & prepare_brainsense_timedomain_plot_data
        bad_sig = [big, "bad", 1.0, 2.0] * 160  # > 500 samples (> 2s @ 250Hz)
        self.assertEqual(DataProcessor.remove_outliers(bad_sig, 3.0), bad_sig)
        pd_out = DataProcessor.prepare_brainsense_timedomain_plot_data(
            {
                "r1": {
                    "0-3-Left": {
                        "SampleRateInHz": 250.0,
                        "TimeDomainData": bad_sig,
                    }
                }
            },
            outlier_threshold=3.0,
        )
        self.assertEqual(len(pd_out), 1)

        # Psi M1: PATS ECG (>2s), PARRM (>=1s), virtual rings, MCR ranking
        long_bad_recs = [
            {
                "key": "r_long",
                "0-3-Left": {
                    "SampleRateInHz": 250.0,
                    "TimeDomainData": bad_sig,
                    "PairedLfp": {"rate_hz": big},
                },
                "1-3-Left": {
                    "SampleRateInHz": 250.0,
                    "TimeDomainData": bad_sig,
                },
                "0-2-Left": {
                    "SampleRateInHz": 250.0,
                    "TimeDomainData": bad_sig,
                },
            }
        ]
        pats_res = DataProcessor.apply_pats_ecg_removal(long_bad_recs, {})
        self.assertEqual(len(pats_res["timedomain_data"]), 1)
        sar_res = DataProcessor.apply_stim_artifact_removal(long_bad_recs, {})
        self.assertEqual(len(sar_res["timedomain_data"]), 1)
        vr_res = DataProcessor.reconstruct_indefinite_streaming_virtual_rings(
            long_bad_recs
        )
        self.assertEqual(len(vr_res), 1)

        # Omega H1: 10**400 in LfpMontageTimeDomain never crashes MCR / EMR / HTML
        m_mcr = DataModel()
        m_mcr.load_and_process_data(
            json.dumps(
                {
                    "SessionDate": "2026-06-10T10:00:00Z",
                    "DeviceInformation": {
                        "Final": {"NeurostimulatorModel": "Percept PC"}
                    },
                    "LfpMontageTimeDomain": [
                        {
                            "FirstPacketDateTime": "2026-06-10T10:00:00Z",
                            "Channel": "ZERO_THREE_LEFT",
                            "SampleRateInHz": 250.0,
                            "TimeDomainData": [1.0, big, 2.0, 3.0],
                            "TicksInMses": f"{big},{big}",
                            "GlobalPacketSizes": f"{big}",
                        },
                        {
                            "FirstPacketDateTime": "2026-06-10T10:01:00Z",
                            "Channel": "ZERO_THREE_LEFT",
                            "SampleRateInHz": 250.0,
                            "TimeDomainData": [1.0, 2.0, 3.0, 4.0],
                            "TicksInMses": f"{big},{big}",
                            "GlobalPacketSizes": f"{big}",
                        },
                    ],
                }
            ).encode("utf-8")
        )
        # Psi M2: annotate_consecutive_restart_rows & stitch_timedomain_recordings
        lm_df = m_mcr.get_lfp_montage_timedomain_records()
        self.assertEqual(len(lm_df), 2)
        stitched = DataProcessor.stitch_timedomain_recordings(
            [
                {
                    "key": "2026-06-10T10:00:00Z",
                    "0-3-Left": {
                        "BaseChannel": "0-3-Left",
                        "SampleRateInHz": 250.0,
                        "FirstPacketDateTime": "2026-06-10T10:00:00Z",
                        "TicksInMses": f"{big},{big}",
                        "GlobalPacketSizes": f"{big}",
                        "TimeDomainData": [1.0, 2.0, 3.0, 4.0],
                    },
                },
                {
                    "key": "2026-06-10T10:01:00Z",
                    "0-3-Left": {
                        "BaseChannel": "0-3-Left",
                        "SampleRateInHz": 250.0,
                        "FirstPacketDateTime": "2026-06-10T10:01:00Z",
                        "TicksInMses": f"{big},{big}",
                        "GlobalPacketSizes": f"{big}",
                        "TimeDomainData": [1.0, 2.0, 3.0, 4.0],
                    },
                },
            ]
        )
        self.assertTrue(stitched)

        mcr_out = m_mcr.get_brainsense_monopolar_review_data(
            [
                {
                    "key": "k_mcr",
                    "0-3-Left": {
                        "SampleRateInHz": 250.0,
                        "Time": [big, 1.0],
                        "TimeDomainData": [1.0, big, 2.0, 3.0],
                    },
                }
            ]
        )
        self.assertIsInstance(mcr_out, dict)
        for lang_k in ("EN", "DE", "ZH"):
            emr_txt = ClinicalReportExporter.generate_emr_clinical_note(
                model=m_mcr, lang=lang_k
            )
            self.assertTrue(emr_txt.strip())
        emr_sum = DataProcessor.generate_clinical_emr_note_summary(model=m_mcr)
        self.assertTrue(emr_sum["emr_plain_text"].strip())

        # Omega M2: inspector Welch PSD & ECG STFT reject bool/NaN/Inf/10**400
        sig_600 = list(np.sin(np.linspace(0, 20, 600)))
        psd_bool = DataProcessor.compute_inspector_welch_psd(sig_600, True)
        self.assertIsNotNone(psd_bool)
        self.assertEqual(psd_bool["f_nyq"], 125.0)
        self.assertIsNone(
            DataProcessor.compute_inspector_welch_psd([big, 1.0] * 300, 250.0)
        )
        psd_nan = DataProcessor.compute_inspector_welch_psd(
            sig_600, float("nan")
        )
        self.assertIsNotNone(psd_nan)
        self.assertEqual(psd_nan["f_nyq"], 125.0)
        stft_bool = DataProcessor.compute_inspector_ecg_stft_pair(
            sig_600, sig_600, True
        )
        self.assertIsNotNone(stft_bool)
        self.assertIsNone(
            DataProcessor.compute_inspector_ecg_stft_pair(
                [big] * 200, sig_600, 250.0
            )
        )

        # Psi M2 + Aleph M2: display_recording_stitch_option handles inf/nan/big
        class _StitchHarness(StreamingViewMixin):
            pass

        cap_texts: list[str] = []
        tog_labels: list[str] = []
        with (
            patch(
                "views.streaming_view.st.caption",
                side_effect=lambda msg, **_kw: cap_texts.append(str(msg)),
            ),
            patch(
                "views.streaming_view.st.markdown",
                side_effect=lambda msg, **_kw: cap_texts.append(str(msg)),
            ),
            patch(
                "views.streaming_view.st.toggle",
                side_effect=lambda lbl, **_kw: (
                    tog_labels.append(str(lbl)) or False
                ),
            ),
        ):
            res_st = _StitchHarness().display_recording_stitch_option(
                "BrainSense Streaming",
                [
                    {
                        "key": "r1",
                        "0-3-Left": {
                            "BaseChannel": "0-3-Left",
                            "RecLabel": "Rec 1",
                            "FirstPacketDateTime": "2026-06-10T10:00:00Z",
                            "TicksInMses": [1000],
                            "GlobalPacketSizes": [250],
                            "SampleRateInHz": 250.0,
                        },
                    },
                    {
                        "key": "r2",
                        "0-3-Left": {
                            "BaseChannel": "0-3-Left",
                            "RecLabel": "Rec 2",
                            "FirstPacketDateTime": "2026-06-10T10:01:00Z",
                            "TicksInMses": [float("inf")],
                            "GlobalPacketSizes": [250],
                            "SampleRateInHz": 250.0,
                        },
                    },
                    {
                        "key": "r3",
                        "0-3-Left": {
                            "BaseChannel": "0-3-Left",
                            "RecLabel": "Rec 3",
                            "FirstPacketDateTime": "2026-06-10T10:02:00Z",
                            "TicksInMses": [float("nan")],
                            "GlobalPacketSizes": [250],
                            "SampleRateInHz": 250.0,
                        },
                    },
                    {
                        "key": "r4",
                        "0-3-Left": {
                            "BaseChannel": "0-3-Left",
                            "RecLabel": "Rec 4",
                            "FirstPacketDateTime": "2026-06-10T10:03:00Z",
                            "TicksInMses": [big],
                            "GlobalPacketSizes": [big],
                            "SampleRateInHz": 250.0,
                        },
                    },
                ],
            )
            self.assertFalse(res_st)
        joined_st = "\n".join(cap_texts + tog_labels)
        self.assertNotIn("+infs", joined_st)
        self.assertNotIn("+0.0s", joined_st)
        self.assertNotIn("Rapid Restart", joined_st)

    def test_impedance_status_bool_and_metadata_bool_nan_overflow_sanitization(
        self,
    ) -> None:
        """Omega H2 + Omega M1: no crash or bogus TRUE/nan/inf/10**400 leaks."""
        big = 10**400
        raw_adv = {
            "SessionDate": "2026-06-12T10:00:00Z",
            "PatientInformation": {
                "Final": {
                    "PatientFirstName": True,
                    "PatientLastName": False,
                    "Diagnosis": True,
                }
            },
            "DeviceInformation": {
                "Final": {
                    "Neurostimulator": True,
                    "NeurostimulatorModel": False,
                    "NeurostimulatorSerialNumber": big,
                    "OverdischargeCount": 0,
                }
            },
            "Stimulation": {
                "InitialStimStatus": True,
                "FinalStimStatus": True,
            },
            "Impedance": [
                {
                    "ImpedanceStatus": True,
                    "Hemisphere": [
                        {
                            "Hemisphere": "HemisphereLocationDef.Left",
                            "SessionImpedance": {
                                "Monopolar": [
                                    {
                                        "Electrode1": "Case",
                                        "Electrode2": "0",
                                        "ResultValue": 1100,
                                    }
                                ]
                            },
                        }
                    ],
                }
            ],
            "Groups": {
                "Initial": [
                    {
                        "GroupId": "GroupIdDef.GROUP_A",
                        "ActiveGroup": True,
                        "ProgramSettings": {
                            "RateInHertz": 125.5,
                            "LeftHemisphere": {
                                "Programs": [
                                    {
                                        "AmplitudeInMilliAmps": 1.5,
                                        "PulseWidthInMicroSecond": 60,
                                        "RateInHertz": 125.5,
                                    }
                                ]
                            },
                        },
                    }
                ],
                "Final": [
                    {
                        "GroupId": "GroupIdDef.GROUP_A",
                        "ActiveGroup": True,
                        "ProgramSettings": {
                            "RateInHertz": True,
                            "LeftHemisphere": {
                                "Programs": [
                                    {
                                        "AmplitudeInMilliAmps": 2.0,
                                        "PulseWidthInMicroSecond": True,
                                        "RateInHertz": float("inf"),
                                        "LowerLimitInMilliAmps": True,
                                        "UpperLimitInMilliAmps": big,
                                    }
                                ]
                            },
                            "RightHemisphere": {
                                "Programs": [
                                    {
                                        "AmplitudeInMilliAmps": 2.5,
                                        "PulseWidthInMicroSecond": 60.5,
                                        "RateInHertz": 130,
                                    }
                                ]
                            },
                            "SensingChannel": [
                                {
                                    "HemisphereLocation": "Left",
                                    "Channel": "ZERO_TWO_LEFT",
                                    "LowerLfpThreshold": True,
                                    "UpperLfpThreshold": big,
                                    "SensingSetup": {"FrequencyInHertz": 19.53},
                                }
                            ],
                        },
                    }
                ],
            },
            "GroupHistory": [
                {
                    "SessionDate": "2026-06-11T10:00:00Z",
                    "Groups": [
                        {
                            "GroupId": "GroupIdDef.GROUP_A",
                            "ActiveGroup": True,
                            "ProgramSettings": {
                                "RateInHertz": True,
                                "LeftHemisphere": {
                                    "Programs": [
                                        {
                                            "AmplitudeInMilliAmps": True,
                                            "PulseWidthInMicroSecond": big,
                                            "RateInHertz": float("nan"),
                                        }
                                    ]
                                },
                                "SensingChannel": [
                                    {
                                        "HemisphereLocation": "Left",
                                        "Channel": "ZERO_TWO_LEFT",
                                        "LowerLfpThreshold": True,
                                        "UpperLfpThreshold": big,
                                        "SensingSetup": {
                                            "FrequencyInHertz": float("inf")
                                        },
                                    }
                                ],
                            },
                        }
                    ],
                }
            ],
        }
        m = DataModel()
        m.load_and_process_data(json.dumps(raw_adv).encode("utf-8"))

        # Omega H2: process_impedance_data succeeds on bool ImpedanceStatus
        imp_res = m.get_data("Impedance")
        self.assertIsInstance(imp_res, dict)
        self.assertIn("clinical_triage", imp_res)
        self.assertNotIn("TRUE", imp_res["clinical_triage"]["summary_note"])

        # Omega M1: _clean_clinical_value rejects bool/10**400, keeps finite int
        self.assertEqual(DataModel._clean_clinical_value(True), "")
        self.assertEqual(DataModel._clean_clinical_value(big), "")
        self.assertEqual(DataModel._clean_clinical_value(90), "90")

        # Omega M1: GroupHistory never emits True/nan/inf/10**400
        gh_df = m.get_group_history()
        self.assertFalse(gh_df.empty)
        gh_txt = gh_df.to_string()
        for bad_tok in ("True mA", "nan Hz", "inf Hz", "1000000000000"):
            self.assertNotIn(bad_tok, gh_txt)

        # Omega M1: EN/DE/ZH Data Summary & EMR note emit zero bogus tokens
        emr_sum = DataProcessor.generate_clinical_emr_note_summary(model=m)[
            "emr_plain_text"
        ]
        self.assertIn("normal clinical range", emr_sum)
        for bad_tok in (
            "True False",
            "True us",
            "True Hz",
            "inf Hz",
            "nan",
            "TRUE",
            "1000000000000",
        ):
            self.assertNotIn(bad_tok, emr_sum)

        for lang_k in ("EN", "DE", "ZH"):
            note = ClinicalReportExporter.generate_emr_clinical_note(
                model=m, lang=lang_k
            )
            self.assertIn("60.5 µs", note)
            self.assertIn("130 Hz", note)
            for bad_tok in (
                "True False",
                "True µs",
                "True Hz",
                "inf Hz",
                "nan",
                "Status: TRUE",
                "ALERT (TRUE)",
                "1000000000000",
            ):
                self.assertNotIn(bad_tok, note)


class TestSantaRound13AuditRemediations(unittest.TestCase):
    """Contracts for Santa Round-13 Aleph & Bet adversarial remediations."""

    def test_mcr_large_bad_td_stitch_overflow_low_fs_inspector_and_scalars(
        self,
    ) -> None:
        """Aleph H1/H2/M1/M3/M4/L1 + Bet H1."""
        big = 10**400
        t_axis = np.arange(750, dtype=float) / 250.0
        sig_clean = (
            15.0 * np.sin(2.0 * np.pi * 20.0 * t_axis)
            + 2.0 * np.cos(2.0 * np.pi * 7.0 * t_axis)
        ).tolist()

        # Aleph H1 + Bet H1: >=64-sample bad TD channel + valid Right channels
        # + 1e308 fs must not crash MCR or drop valid Right MCR from EMR/Data Summary
        m_mix = DataModel()
        m_mix.load_and_process_data(
            json.dumps(
                {
                    "SessionDate": "2026-06-15T10:00:00Z",
                    "DeviceInformation": {
                        "Final": {"NeurostimulatorModel": "Percept PC"}
                    },
                    "LeadConfiguration": {
                        "Final": [
                            {
                                "Hemisphere": "HemisphereLocationDef.Left",
                                "Model": "LeadModelDef.3389",
                            },
                            {
                                "Hemisphere": "HemisphereLocationDef.Right",
                                "Model": "LeadModelDef.3389",
                            },
                        ]
                    },
                    "LfpMontageTimeDomain": [
                        {
                            "FirstPacketDateTime": "2026-06-15T10:00:00Z",
                            "Channel": "ZERO_THREE_LEFT",
                            "SampleRateInHz": 1e308,
                            "TimeDomainData": [1.0, big, 2.0, 3.0] * 25,
                        },
                        {
                            "FirstPacketDateTime": "2026-06-15T10:00:00Z",
                            "Channel": "ZERO_TWO_RIGHT",
                            "SampleRateInHz": 250.0,
                            "TimeDomainData": sig_clean,
                        },
                        {
                            "FirstPacketDateTime": "2026-06-15T10:00:00Z",
                            "Channel": "ONE_THREE_RIGHT",
                            "SampleRateInHz": 250.0,
                            "TimeDomainData": sig_clean,
                        },
                        {
                            "FirstPacketDateTime": "2026-06-15T10:00:00Z",
                            "Channel": "ZERO_THREE_RIGHT",
                            "SampleRateInHz": 250.0,
                            "TimeDomainData": sig_clean,
                        },
                    ],
                }
            ).encode("utf-8")
        )
        mcr_mix = m_mix.get_brainsense_monopolar_review_data(
            m_mix.extract_unfiltered_mcr_timedomain_records()
        )
        self.assertIn("Right", mcr_mix.get("hemispheres", {}))
        emr_mix = DataProcessor.generate_clinical_emr_note_summary(model=m_mix)[
            "emr_plain_text"
        ]
        self.assertIn("Right Unspecified", emr_mix)
        self.assertIn("19.53 Hz", emr_mix)
        note_en = ClinicalReportExporter.generate_emr_clinical_note(
            model=m_mix, lang="EN"
        )
        self.assertIn("Right", note_en)

        # Aleph H2: stitch_timedomain_recordings with bad TD & -1e308->1e308 ticks
        st_bad = DataProcessor.stitch_timedomain_recordings(
            [
                {
                    "key": "2026-06-15T10:00:00Z",
                    "0-3-Left": {
                        "BaseChannel": "0-3-Left",
                        "SampleRateInHz": 250.0,
                        "FirstPacketDateTime": "2026-06-15T10:00:00Z",
                        "TicksInMses": f"{-(10**308)}",
                        "GlobalPacketSizes": "250",
                        "TimeDomainData": [1.0, big, 2.0, 3.0],
                    },
                },
                {
                    "key": "2026-06-15T10:01:00Z",
                    "0-3-Left": {
                        "BaseChannel": "0-3-Left",
                        "SampleRateInHz": 250.0,
                        "FirstPacketDateTime": "2026-06-15T10:01:00Z",
                        "TicksInMses": f"{10**308}",
                        "GlobalPacketSizes": "250",
                        "TimeDomainData": [1.0, 2.0, 3.0, 4.0],
                    },
                },
                {
                    "key": "2026-06-15T10:02:00Z",
                    "0-3-Left": {
                        "BaseChannel": "0-3-Left",
                        "SampleRateInHz": 250.0,
                        "FirstPacketDateTime": "2026-06-15T10:02:00Z",
                        "TicksInMses": f"{10**308}",
                        "GlobalPacketSizes": "250",
                        "TimeDomainData": [5.0, 6.0, 7.0, 8.0],
                    },
                },
            ]
        )
        self.assertEqual(len(st_bad), 1)
        self.assertEqual(len(st_bad[0]["0-3-Left"]["TimeDomainData"]), 8)

        # Aleph M1: low-fs Welch PSD & empty/mismatched/extreme-amp ECG STFT
        psd_lo = DataProcessor.compute_inspector_welch_psd([1.0] * 100, 0.05)
        self.assertIsNotNone(psd_lo)
        self.assertGreaterEqual(psd_lo["nperseg"], 2)
        self.assertIsNone(DataProcessor.compute_inspector_welch_psd([], 0.01))

        s200 = list(np.sin(np.linspace(0, 10, 200)))
        s128 = list(np.sin(np.linspace(0, 10, 128)))
        self.assertIsNone(
            DataProcessor.compute_inspector_ecg_stft_pair(s200, s200, 1.0)
        )
        self.assertIsNone(
            DataProcessor.compute_inspector_ecg_stft_pair(s200, s200, 100_000.0)
        )
        self.assertIsNone(
            DataProcessor.compute_inspector_ecg_stft_pair(
                [float("nan")] * 200, s200, 250.0
            )
        )
        stft_mis = DataProcessor.compute_inspector_ecg_stft_pair(
            s200, s128, 250.0
        )
        self.assertIsNotNone(stft_mis)
        stft_big = DataProcessor.compute_inspector_ecg_stft_pair(
            [1e200] * 200, [1e200] * 200, 250.0
        )
        self.assertIsNotNone(stft_big)
        self.assertTrue(np.isfinite(stft_big["vmax"]))
        self.assertTrue(np.isfinite(stft_big["vmin"]))

        # Aleph M3: low-fs PATS & PARRM guard
        low_fs_recs = [
            {
                "key": "low_fs",
                "0-3-Left": {
                    "SampleRateInHz": 5.0,
                    "TimeDomainData": [1.0, -1.0] * 30,
                },
                "1-3-Left": {
                    "SampleRateInHz": 0.01,
                    "TimeDomainData": [big, "bad"],
                },
            }
        ]
        self.assertEqual(
            len(
                DataProcessor.apply_pats_ecg_removal(low_fs_recs, {})[
                    "timedomain_data"
                ]
            ),
            1,
        )
        sar_lo = DataProcessor.apply_stim_artifact_removal(low_fs_recs, {})
        self.assertNotIn("low_fs|1-3-Left", sar_lo["diagnostics"])

        # Aleph L1: scalar / 0-D / 2-D TimeDomainData in remove_outliers & plot
        self.assertEqual(DataProcessor.remove_outliers(123, 3.0), 123)
        arr_0d = np.array(5.0)
        self.assertIs(DataProcessor.remove_outliers(arr_0d, 3.0), arr_0d)
        arr_2d = np.array([[1.0, 2.0], [3.0, 4.0]])
        self.assertIs(
            DataProcessor.remove_outliers(arr_2d, 3.0, interpolate=False),
            arr_2d,
        )
        pd_sc = DataProcessor.prepare_brainsense_timedomain_plot_data(
            {
                "r_sc": {
                    "0-3-Left": {"SampleRateInHz": 250.0, "TimeDomainData": 123}
                }
            },
            outlier_threshold=3.0,
            bandpass_filter={
                "low_freq": 5.0,
                "high_freq": 40.0,
                "filter_order": 2,
            },
        )
        self.assertEqual(pd_sc[0]["0-3-Left"]["TimeDomainData"], 123)

        # Aleph M4: display_brainsense_streaming with bad raw/clean/artifact diag
        from view import DataView

        class _InspHarness(DataView):
            def _render_and_capture_plotly(self, *_a, **_kw):
                pass

            def _render_channel_subtabs(self, labels, entries, **_kw):
                class _Ctx:
                    def __enter__(self_c):
                        return None

                    def __exit__(self_c, *_e):
                        return False

                return [(_Ctx(), lbl, ent) for lbl, ent in zip(labels, entries)]

        with (
            patch("views.streaming_view.st.tabs") as mock_tabs,
            patch("views.streaming_view.st.markdown"),
            patch("views.streaming_view.st.caption"),
            patch("views.streaming_view.st.info"),
            patch("views.streaming_view.st.warning"),
            patch(
                "views.streaming_view.st.radio", return_value="Full Recording"
            ),
            patch("views.streaming_view.st.columns") as mock_cols,
        ):

            class _NoopCtx:
                def __enter__(self):
                    return self

                def __exit__(self, *_e):
                    return False

                def metric(self, *_a, **_kw):
                    pass

            mock_tabs.side_effect = lambda lbls: [_NoopCtx() for _ in lbls]
            mock_cols.side_effect = lambda spec, **_kw: [
                _NoopCtx()
                for _ in range(spec if isinstance(spec, int) else len(spec))
            ]
            _InspHarness().display_brainsense_streaming(
                [
                    {
                        "key": "r1",
                        "0-3-Left": {
                            "SampleRateInHz": 250.0,
                            "TimeDomainData": [1.0, 2.0, 3.0, 4.0],
                        },
                    }
                ],
                ecg_diagnostics={
                    "r1|0-3-Left": {
                        "raw_signal": [big, "bad"],
                        "clean_signal": [big, "bad"],
                        "ecg_artifact": [big, "bad"],
                        "r_peaks": [],
                    }
                },
                stim_diagnostics={
                    "r1|0-3-Left": {
                        "applied": True,
                        "raw_signal": [big, "bad"],
                        "clean_signal": [big, "bad"],
                        "artifact_signal": [big, "bad"],
                    }
                },
            )

    def test_multi_visit_impedance_bool_leadlocation_and_residual_metadata(
        self,
    ) -> None:
        """Bet H2 + Bet H3 + Bet M1."""
        big = 10**400
        raw_bet = {
            "SessionDate": "2026-06-16T10:00:00Z",
            "ProgrammerTimezone": True,
            "ProgrammerUtcOffset": False,
            "ProgrammerLocale": True,
            "ProgrammerVersion": float("nan"),
            "PatientInformation": {
                "Final": {
                    "PatientFirstName": "Jane",
                    "PatientLastName": "Doe",
                    "PatientId": True,
                    "ClinicianNotes": big,
                }
            },
            "DeviceInformation": {
                "Final": {
                    "Neurostimulator": "Percept PC",
                    "NeurostimulatorModel": "B35200",
                    "NeurostimulatorLocation": True,
                    "ImplantDate": True,
                    "DeviceDateTime": big,
                    "DeviceName": True,
                }
            },
            "BatteryInformation": {
                "BatteryStatus": "BatteryStatusDef.OK",
                "ERIDate": True,
            },
            "LeadConfiguration": {
                "Final": [
                    {
                        "Hemisphere": "HemisphereLocationDef.Left",
                        "Model": 123,
                        "LeadLocation": True,
                        "ElectrodeNumber": big,
                        "TipOffset": False,
                        "OrientationInDegrees": True,
                    }
                ]
            },
            "Impedance": [
                {
                    "ImpedanceStatus": "ImpedanceStatusDef.OK",
                    "TestCurrentMA": True,
                    "Hemisphere": [
                        {
                            "Hemisphere": "HemisphereLocationDef.Left",
                            "SessionImpedance": {
                                "Monopolar": [
                                    {
                                        "Electrode1": "Case",
                                        "Electrode2": "0",
                                        "ResultValue": 1100,
                                    },
                                    {
                                        "Electrode1": "Case",
                                        "Electrode2": "1",
                                        "ResultValue": 5500,
                                    },
                                ]
                            },
                        }
                    ],
                },
                {
                    "ImpedanceStatus": True,
                    "Hemisphere": [],
                },
            ],
            "Groups": {
                "Final": [
                    {
                        "GroupId": True,
                        "GroupName": True,
                        "ActiveGroup": True,
                        "ProgramSettings": {
                            "LeftHemisphere": {
                                "Programs": [
                                    {
                                        "AmplitudeInMilliAmps": 2.0,
                                        "PulseWidthInMicroSecond": 60,
                                        "RateInHertz": 130,
                                    }
                                ]
                            },
                            "SensingChannel": [
                                {
                                    "HemisphereLocation": "Left",
                                    "Channel": "ZERO_TWO_LEFT",
                                    "BrainSensingStatus": True,
                                    "AdaptiveTherapyStatus": True,
                                    "SensingSetup": {"FrequencyInHertz": 19.53},
                                }
                            ],
                        },
                    }
                ]
            },
            "GroupHistory": [
                {
                    "SessionDate": "2026-06-15T10:00:00Z",
                    "Groups": [
                        {
                            "GroupId": True,
                            "GroupName": True,
                            "ActiveGroup": True,
                            "ProgramSettings": {
                                "SensingChannel": [
                                    {
                                        "HemisphereLocation": "Left",
                                        "Channel": "ZERO_TWO_LEFT",
                                    }
                                ]
                            },
                        }
                    ],
                }
            ],
        }
        m = DataModel()
        m.load_and_process_data(json.dumps(raw_bet).encode("utf-8"))

        # Bet H2: trailing empty bool ImpedanceStatus visit does NOT suppress Visit 1 5500 Ω alert
        sb = m.get_clinical_sidebar_summary()
        self.assertTrue(sb["hardware"]["impedance"]["available"])
        self.assertEqual(sb["hardware"]["impedance"]["max_mono_ohm"], 5500.0)
        self.assertTrue(m.get_clinical_triage_alerts())

        # Bet H3: LeadConfiguration non-string fields did not crash & sanitized cleanly
        l_cfg = m.lead_config_info["Left hemisphere"]
        self.assertEqual(l_cfg["Lead Location"], "UNKNOWN")
        self.assertEqual(l_cfg["Orientation In Degrees"], "Unknown")
        self.assertEqual(m.patient_info["Patient ID"], "Unknown")
        self.assertEqual(m.patient_info["Clinician Notes"], "Unknown")
        self.assertEqual(m.dev_info["Programmer Version"], "Unknown")
        self.assertEqual(m.dev_info["Neurostimulator Location"], "Unknown")

        # Bet M1: Data Summary (EN/DE/ZH), EMR note, HTML report, Group History leak 0 bogus tokens
        emr_sum = DataProcessor.generate_clinical_emr_note_summary(model=m)[
            "emr_plain_text"
        ]
        self.assertIn("5,500", emr_sum)
        for bad_tok in ("Group True", "True", "TRUE", "1000000000000"):
            self.assertNotIn(bad_tok, emr_sum)

        for lang_k in ("EN", "DE", "ZH"):
            note = ClinicalReportExporter.generate_emr_clinical_note(
                model=m, lang=lang_k
            )
            self.assertIn("5,500", note)
            for bad_tok in (
                "[True]",
                "Group True",
                "Gruppe True",
                "(TRUE)",
                "nan",
                "1000000000000",
            ):
                self.assertNotIn(bad_tok, note)

        gh_txt = m.get_group_history().to_string()
        self.assertNotIn("True", gh_txt)


class TestSantaRound14AuditRemediations(unittest.TestCase):
    """Contracts for Santa Round-14 Gimel & Dalet adversarial remediations."""

    def test_low_fs_stim_artifact_nested_2d_stft_overflow_and_bool_ticks(
        self,
    ) -> None:
        """Gimel M1 + Gimel L1/L4/L5."""
        from views.streaming_view import StreamingViewMixin

        # Gimel M1: low-fs (0.05 Hz) >= 128 finite samples never crashes Welch
        m_lo = DataModel()
        m_lo.load_and_process_data(
            json.dumps(
                {
                    "SessionDate": "2026-06-18T10:00:00Z",
                    "DeviceInformation": {
                        "Final": {"NeurostimulatorModel": "Percept PC"}
                    },
                    "BrainSenseTimeDomain": [
                        {
                            "FirstPacketDateTime": "2026-06-18T10:00:00Z",
                            "Channel": "ZERO_THREE_LEFT",
                            "SampleRateInHz": 0.05,
                            "TimeDomainData": [
                                float(np.sin(i * 0.1)) for i in range(200)
                            ],
                        }
                    ],
                }
            ).encode("utf-8")
        )
        td_lo = m_lo.get_data(
            "BrainSense Streaming",
            selected_records=m_lo.get_brainsense_timedomain_records(),
            outlier_threshold=None,
            bandpass_filter=None,
        )
        sar_lo = m_lo.apply_stim_artifact_removal(td_lo, {})
        self.assertIsInstance(sar_lo, dict)
        self.assertIn("timedomain_data", sar_lo)
        # He L1: direct low-fs helper coverage for scan_narrowband_artifact_peaks
        # and _compute_peak_attenuation_db
        from dsp.stim_artifact_remover import (
            _compute_peak_attenuation_db,
            scan_narrowband_artifact_peaks,
        )

        sig_lo = np.sin(np.arange(200, dtype=float) * 0.1)
        self.assertIsInstance(
            scan_narrowband_artifact_peaks(sig_lo, fs=0.05), list
        )
        self.assertIsInstance(
            _compute_peak_attenuation_db(sig_lo, sig_lo, 0.05, [0.01]), tuple
        )

        # Gimel L1: nested 2-D JSON list safely handled by remove_outliers & plot
        nested_2d = [
            [float(np.sin(i * 0.1)) for i in range(30)] for _ in range(2)
        ]
        self.assertEqual(
            DataProcessor.remove_outliers(nested_2d, 3.0, interpolate=False),
            nested_2d,
        )
        pd_2d = DataProcessor.prepare_brainsense_timedomain_plot_data(
            {
                "r2d": {
                    "0-3-Left": {
                        "SampleRateInHz": 250.0,
                        "TimeDomainData": nested_2d,
                    }
                }
            },
            outlier_threshold=3.0,
            bandpass_filter={
                "low_freq": 5.0,
                "high_freq": 40.0,
                "filter_order": 2,
            },
        )
        self.assertEqual(pd_2d[0]["0-3-Left"]["TimeDomainData"], nested_2d)

        # Gimel L4: 1e308 FFT overflow returns None cleanly (zero NaN vmin/vmax)
        self.assertIsNone(
            DataProcessor.compute_inspector_ecg_stft_pair(
                [1e308] * 200, [1e308] * 200, 250.0
            )
        )

        # Gimel L5: boolean TicksInMses / GlobalPacketSizes never trigger Rapid Restart
        cap_b: list[str] = []

        class _BoolTickHarness(StreamingViewMixin):
            pass

        with (
            patch(
                "views.streaming_view.st.caption",
                side_effect=lambda msg, **_kw: cap_b.append(str(msg)),
            ),
            patch(
                "views.streaming_view.st.markdown",
                side_effect=lambda msg, **_kw: cap_b.append(str(msg)),
            ),
            patch(
                "views.streaming_view.st.toggle",
                side_effect=lambda lbl, **_kw: cap_b.append(str(lbl)) or False,
            ),
        ):
            _BoolTickHarness().display_recording_stitch_option(
                "BrainSense Streaming",
                [
                    {
                        "key": "rb1",
                        "0-3-Left": {
                            "BaseChannel": "0-3-Left",
                            "RecLabel": "Rec 1",
                            "FirstPacketDateTime": "2026-06-18T10:00:00Z",
                            "TicksInMses": [True],
                            "GlobalPacketSizes": [True],
                            "SampleRateInHz": 250.0,
                        },
                    },
                    {
                        "key": "rb2",
                        "0-3-Left": {
                            "BaseChannel": "0-3-Left",
                            "RecLabel": "Rec 2",
                            "FirstPacketDateTime": "2026-06-18T10:01:00Z",
                            "TicksInMses": [False],
                            "GlobalPacketSizes": [True],
                            "SampleRateInHz": 250.0,
                        },
                    },
                ],
            )
        joined_b = "\n".join(cap_b)
        self.assertNotIn("Rapid Restart", joined_b)
        self.assertNotIn("inter-recording pauses", joined_b)
        self.assertIn("Rec 1 → Rec 2", joined_b)

    def test_dalet_residual_lead_sessiondt_grouphist_multi_and_lfp_sanitization(
        self,
    ) -> None:
        """Dalet M1 + M2 + M3 + M4 + L1."""
        big = 10**400
        t_ax = np.arange(750, dtype=float) / 250.0
        sig_ok = (15.0 * np.sin(2.0 * np.pi * 20.0 * t_ax)).tolist()

        # Dalet M1 + M2 + M3 + L1: single-file without SessionDate + bad DeviceDateTime
        # + bad LeadConfiguration + MCR + GroupHistory spectrum + BrainSenseLfp bools
        raw_d = {
            "DeviceInformation": {
                "Final": {
                    "Neurostimulator": "Percept PC",
                    "NeurostimulatorModel": "B35200",
                    "NeurostimulatorSerialNumber": "SN-DALET-1",
                    "NeurostimulatorLocation": True,
                    "DeviceDateTime": True,
                }
            },
            "LeadConfiguration": {
                "Final": [
                    {
                        "Hemisphere": "HemisphereLocationDef.Left",
                        "Model": 123,
                        "LeadLocation": True,
                        "Target": "STN",
                    },
                    {
                        "Hemisphere": "HemisphereLocationDef.Right",
                        "Model": True,
                        "LeadLocation": big,
                    },
                ]
            },
            "Groups": {
                "Final": [
                    {
                        "GroupId": True,
                        "ActiveGroup": True,
                        "ProgramSettings": {
                            "RightHemisphere": {
                                "Programs": [
                                    {
                                        "AmplitudeInMilliAmps": 2.0,
                                        "ElectrodeState": [
                                            {
                                                "Electrode": "ElectrodeDef.E1",
                                                "ElectrodeStateResult": (
                                                    "ElectrodeStateResultDef.Negative"
                                                ),
                                                "AmplitudeInMilliAmps": 2.0,
                                            }
                                        ],
                                    }
                                ]
                            }
                        },
                    }
                ]
            },
            "LfpMontageTimeDomain": [
                {
                    "FirstPacketDateTime": "2026-06-19T10:00:00Z",
                    "Channel": "ZERO_TWO_RIGHT",
                    "SampleRateInHz": 250.0,
                    "TimeDomainData": sig_ok,
                },
                {
                    "FirstPacketDateTime": "2026-06-19T10:00:00Z",
                    "Channel": "ONE_THREE_RIGHT",
                    "SampleRateInHz": 250.0,
                    "TimeDomainData": sig_ok,
                },
                {
                    "FirstPacketDateTime": "2026-06-19T10:00:00Z",
                    "Channel": "ZERO_THREE_RIGHT",
                    "SampleRateInHz": 250.0,
                    "TimeDomainData": sig_ok,
                },
            ],
            "GroupHistory": [
                {
                    "SessionDate": "2026-06-19T09:00:00Z",
                    "Groups": [
                        {
                            "GroupId": True,
                            "ActiveGroup": True,
                            "ProgramSettings": {
                                "SensingChannel": [
                                    {
                                        "HemisphereLocation": True,
                                        "Channel": big,
                                        "SensingSetup": {
                                            "ChannelSignalResult": {
                                                "SignalFrequencies": [
                                                    10.0,
                                                    20.0,
                                                ],
                                                "SignalPsdValues": [1.0, 5.0],
                                            }
                                        },
                                    }
                                ]
                            },
                        }
                    ],
                }
            ],
            "BrainSenseLfp": [
                {
                    "FirstPacketDateTime": "2026-06-19T10:05:00Z",
                    "Channel": "ZERO_TWO_LEFT",
                    "SampleRateInHz": 2.0,
                    "TherapySnapshot": {
                        "Left": {
                            "StreamingAdaptiveMode": True,
                            "AdaptiveTherapyStatus": big,
                        },
                        "Right": {
                            "StreamingAdaptiveMode": big,
                            "AdaptiveTherapyStatus": True,
                        },
                    },
                    "LfpData": [
                        {
                            "Seq": 1,
                            "TicksInMs": 1000,
                            "Left": {"LFP": 50.0, "mA": 1.0},
                        }
                    ],
                }
            ],
        }
        m_d = DataModel()
        m_d.load_and_process_data(json.dumps(raw_d).encode("utf-8"))

        # Dalet M1: _extract_active_clinical_contacts sanitizes LeadConfiguration & GroupId
        clin_c = DataProcessor._extract_active_clinical_contacts(m_d._json_data)
        self.assertEqual(clin_c["Left"]["target"], "STN")
        self.assertEqual(clin_c["Left"]["model"], "Unresolved Lead Model")
        self.assertEqual(clin_c["Right"]["target"], "")
        self.assertEqual(clin_c["Right"]["group_id"], "")

        # Dalet M2: bad DeviceDateTime / SessionDate never leaks " rue" / "True" / 401-digit
        emr_d = DataProcessor.generate_clinical_emr_note_summary(model=m_d)[
            "emr_plain_text"
        ]
        for bad_tok in (" rue", "Right True", "1000000000000", "True [True"):
            self.assertNotIn(bad_tok, emr_d)
        for lang_k in ("EN", "DE", "ZH"):
            note_d = ClinicalReportExporter.generate_emr_clinical_note(
                model=m_d, lang=lang_k
            )
            for bad_tok in (" rue", "True", "1000000000000"):
                self.assertNotIn(bad_tok, note_d)

        # Dalet M3: Group History spectrum plot data sanitizes GroupId/Hemi/Channel
        gh_plot = DataProcessor.prepare_group_history_plot_data(
            raw_d["GroupHistory"]
        )
        self.assertEqual(len(gh_plot), 1)
        self.assertEqual(gh_plot[0]["GroupId"], "")
        self.assertEqual(gh_plot[0]["EventID"], "")
        self.assertEqual(gh_plot[0]["Channel"], "")

        # Dalet L1: BrainSenseLfp table sanitizes Adaptive Mode / Therapy
        lfp_r = m_d.get_brainsense_lfp_records("BrainSense LFP")
        self.assertEqual(lfp_r[0]["Left Adaptive Mode"], "")
        self.assertEqual(lfp_r[0]["Left Adaptive Therapy"], "")
        self.assertEqual(lfp_r[0]["Right Adaptive Mode"], "")
        self.assertEqual(lfp_r[0]["Right Adaptive Therapy"], "")

        # Dalet M4: multi-file _device_history sanitizes NeurostimulatorLocation & DeviceDateTime
        j_m1 = {
            "DeviceInformation": {
                "Final": {
                    "Neurostimulator": "Percept PC",
                    "NeurostimulatorModel": "B35200",
                    "NeurostimulatorSerialNumber": "SN-M4",
                    "NeurostimulatorLocation": True,
                    "DeviceDateTime": float("nan"),
                }
            }
        }
        j_m2 = {
            "SessionDate": "2026-06-20T10:00:00Z",
            "DeviceInformation": {
                "Final": {
                    "Neurostimulator": "Percept PC",
                    "NeurostimulatorModel": "B35200",
                    "NeurostimulatorSerialNumber": "SN-M4",
                    "NeurostimulatorLocation": big,
                }
            },
        }
        m_m4 = DataModel()
        m_m4.load_and_process_multi(
            [
                json.dumps(j_m1).encode("utf-8"),
                json.dumps(j_m2).encode("utf-8"),
            ],
            ["m1.json", "m2.json"],
        )
        sb_m4 = m_m4.get_clinical_sidebar_summary()
        cur_dev = sb_m4["hardware"].get("current_device") or {}
        self.assertEqual(cur_dev.get("ipg_location", ""), "")

        # Vav HIGH-1: display_lfp_frequency on sanitized GroupHistory output (empty Hemisphere)
        from view import DataView

        class _FreqHarness(DataView):
            def _render_and_capture_plotly(self, *_a, **_kw):
                pass

        class _ColNoop:
            def __enter__(self):
                return self

            def __exit__(self, *_e):
                return False

        with (
            patch(
                "views.timeline_view.st.columns",
                side_effect=lambda spec, **_kw: [
                    _ColNoop()
                    for _ in range(spec if isinstance(spec, int) else len(spec))
                ],
            ),
            patch(
                "views.timeline_view.st.multiselect",
                side_effect=lambda *_a, **kw: list(kw.get("options", [])),
            ),
            patch(
                "views.timeline_view.st.radio",
                return_value="Individual Event Spectra",
            ),
            patch("views.timeline_view.st.markdown"),
            patch("views.timeline_view.st.caption"),
            patch("views.timeline_view.st.info"),
        ):
            _FreqHarness().display_lfp_frequency(gh_plot)

        # Vav MEDIUM-1: finite-int SessionDate & multi-file SessionDate merge protection
        m_int_sd = DataModel()
        m_int_sd.load_and_process_data(
            json.dumps(
                {
                    "SessionDate": 1234567890123456,
                    "PatientInformation": {"Final": {"Diagnosis": True}},
                    "DeviceInformation": {
                        "Final": {"NeurostimulatorModel": "Percept PC"}
                    },
                }
            ).encode("utf-8")
        )
        sb_int = m_int_sd.get_clinical_sidebar_summary()
        self.assertNotIn("1234567890123456", str(sb_int))
        for lang_k in ("EN", "DE", "ZH"):
            self.assertNotIn(
                "1234567890123456",
                ClinicalReportExporter.generate_emr_clinical_note(
                    model=m_int_sd, lang=lang_k
                ),
            )
        # Vav LOW-1: non-string Diagnosis in _extract_active_clinical_contacts
        clin_diag = DataProcessor._extract_active_clinical_contacts(
            m_int_sd._json_data
        )
        self.assertEqual(clin_diag["Left"]["diagnosis"], "")

        # Vav MEDIUM-1 (multi-file merge) & Vav MEDIUM-2 (per-entry Impedance SessionDate)
        j_sd1 = {
            "SessionDate": "2026-06-18T10:00:00Z",
            "Impedance": [
                {
                    "ImpedanceStatus": "ImpedanceStatusDef.OK",
                    "Hemisphere": [
                        {
                            "Hemisphere": "HemisphereLocationDef.Left",
                            "SessionImpedance": {
                                "Monopolar": [
                                    {
                                        "Electrode1": "Case",
                                        "Electrode2": "0",
                                        "ResultValue": 1000,
                                    }
                                ]
                            },
                        }
                    ],
                }
            ],
        }
        j_sd2 = {
            "SessionDate": True,
            "Impedance": [
                {
                    "SessionDate": True,
                    "ImpedanceStatus": "ImpedanceStatusDef.OK",
                    "Hemisphere": [
                        {
                            "Hemisphere": "HemisphereLocationDef.Left",
                            "SessionImpedance": {
                                "Monopolar": [
                                    {
                                        "Electrode1": "Case",
                                        "Electrode2": "0",
                                        "ResultValue": 1050,
                                    }
                                ]
                            },
                        }
                    ],
                }
            ],
        }
        j_sd3 = {
            "SessionDate": 1234567890123456,
            "Impedance": [
                {
                    "SessionDate": big,
                    "ImpedanceStatus": "ImpedanceStatusDef.OK",
                    "Hemisphere": [
                        {
                            "Hemisphere": "HemisphereLocationDef.Left",
                            "SessionImpedance": {
                                "Monopolar": [
                                    {
                                        "Electrode1": "Case",
                                        "Electrode2": "0",
                                        "ResultValue": 1100,
                                    }
                                ]
                            },
                        }
                    ],
                }
            ],
        }
        m_sd_multi = DataModel()
        m_sd_multi.load_and_process_multi(
            [
                json.dumps(j_sd1).encode("utf-8"),
                json.dumps(j_sd2).encode("utf-8"),
                json.dumps(j_sd3).encode("utf-8"),
            ],
            ["sd1.json", "sd2.json", "sd3.json"],
        )
        self.assertEqual(
            m_sd_multi._json_data.get("SessionDate"), "2026-06-18T10:00:00Z"
        )
        imp_multi = m_sd_multi.get_data("Impedance")
        for v_item in imp_multi.get("visits", []):
            self.assertNotIn(" rue", str(v_item.get("label", "")))
            self.assertNotIn("1000000000000", str(v_item.get("label", "")))
            self.assertNotIn("True", str(v_item.get("SessionDate", "")))


class TestExceptionOnlySignalPatternAndReferenceOverlayContracts(
    unittest.TestCase
):
    """Contracts for exception-only Signal Pattern and non-tautological
    Awake Quantiles / Static Reference Overlay UX."""

    def test_signal_pattern_exception_only_and_low_sample_formatting(
        self,
    ) -> None:
        """Signal Pattern hides ordinary/dominant/overlay text and fires only
        for non-obvious exceptions (no awake bins, Hold >=85% mA disambiguation,
        or <40 min low-sample caution)."""
        amp_active = {
            "latch_state": "active_modulation",
            "awake_pct_modulating": 30.0,
            "awake_span_ma": 0.6,
        }
        amp_flat = {
            "latch_state": "active_modulation",
            "awake_pct_modulating": 0.0,
            "awake_span_ma": 0.0,
        }
        # Ordinary, upper-dominant, lower-dominant -> empty across ALL regimes
        for reg in (
            "closed_loop_adbs",
            "simulated_custom_on_adbs",
            "reprogrammed_closed_loop_adbs",
            "mixed_cdbs_adbs",
            "counterfactual_cdbs",
        ):
            for aw in (
                {
                    "n_samples": 20,
                    "pct_below": 15.0,
                    "pct_between": 70.0,
                    "pct_above": 15.0,
                },
                {
                    "n_samples": 20,
                    "pct_below": 5.0,
                    "pct_between": 30.0,
                    "pct_above": 65.0,
                },
                {
                    "n_samples": 20,
                    "pct_below": 65.0,
                    "pct_between": 30.0,
                    "pct_above": 5.0,
                },
            ):
                self.assertEqual(
                    TimelineProcessor._build_residency_guidance(
                        reg, aw, amp_active
                    ),
                    "",
                )
            # Non-closed-loop Hold >= 85% -> empty (no redundant Wide span note)
            if reg != "closed_loop_adbs":
                self.assertEqual(
                    TimelineProcessor._build_residency_guidance(
                        reg,
                        {
                            "n_samples": 20,
                            "pct_below": 2.0,
                            "pct_between": 95.0,
                            "pct_above": 3.0,
                        },
                        amp_flat,
                    ),
                    "",
                )
            # Nocturnal-only (n_samples == 0) -> always shown
            g_no_aw = TimelineProcessor._build_residency_guidance(
                reg,
                {
                    "n_samples": 0,
                    "pct_below": 0.0,
                    "pct_between": 0.0,
                    "pct_above": 0.0,
                },
                amp_flat,
                awake_hours=(7, 23),
            )
            self.assertIn("No daytime awake samples (07:00–23:00)", g_no_aw)

        # Observed closed-loop aDBS with Hold >= 85%: active sub-minute vs flat
        # vs missing mA telemetry vs limits_source=="none" (no 0.0% modulating)
        amp_active = {
            "available": True,
            "n_amp_awake": 20,
            "latch_state": "active_modulation",
            "awake_pct_modulating": 30.0,
            "awake_span_ma": 0.6,
        }
        amp_flat = {
            "available": True,
            "n_amp_awake": 20,
            "latch_state": "active_modulation",
            "awake_pct_modulating": 0.0,
            "awake_span_ma": 0.0,
        }
        amp_no_ma = {
            "available": False,
            "n_amp_awake": 0,
            "latch_state": "open_or_projected",
            "awake_pct_modulating": None,
            "awake_span_ma": None,
        }
        amp_no_limits = {
            "available": True,
            "n_amp_awake": 20,
            "latch_state": "open_or_projected",
            "awake_pct_modulating": None,
            "awake_span_ma": 0.80,
        }
        hold_90 = {
            "n_samples": 20,
            "pct_below": 5.0,
            "pct_between": 90.0,
            "pct_above": 5.0,
        }
        self.assertIn(
            "active sub-minute mA modulation",
            TimelineProcessor._build_residency_guidance(
                "closed_loop_adbs", hold_90, amp_active
            ),
        )
        self.assertIn(
            "Minimal mA modulation observed",
            TimelineProcessor._build_residency_guidance(
                "closed_loop_adbs", hold_90, amp_flat
            ),
        )
        # Constant mid-band mA (100% between Imin/Imax but 0.00 mA span) must
        # NOT falsely claim active modulation!
        amp_flat_midband = {
            "available": True,
            "n_amp_awake": 20,
            "latch_state": "active_modulation",
            "awake_pct_modulating": 100.0,
            "awake_span_ma": 0.0,
        }
        self.assertIn(
            "Minimal mA modulation observed",
            TimelineProcessor._build_residency_guidance(
                "closed_loop_adbs", hold_90, amp_flat_midband
            ),
        )
        # Single awake mA bin (n_amp_awake == 1) suppresses Hold >= 85% note
        amp_one_bin = {
            "available": True,
            "n_amp_awake": 1,
            "latch_state": "active_modulation",
            "awake_pct_modulating": 100.0,
            "awake_span_ma": 0.0,
        }
        self.assertEqual(
            TimelineProcessor._build_residency_guidance(
                "closed_loop_adbs", hold_90, amp_one_bin
            ),
            "",
        )
        # Latched (ceiling_latch / floor_latch) suppresses Signal Pattern
        # (Output Coupling Pattern already explains hysteresis retention and
        # avoids contradicting 20% modulating / 0.80 mA span)
        for latch_st in ("ceiling_latch", "floor_latch"):
            amp_latched = {
                "available": True,
                "n_amp_awake": 20,
                "latch_state": latch_st,
                "awake_pct_modulating": 20.0,
                "awake_span_ma": 0.80,
            }
            self.assertEqual(
                TimelineProcessor._build_residency_guidance(
                    "closed_loop_adbs", hold_90, amp_latched
                ),
                "",
            )
        self.assertEqual(
            TimelineProcessor._build_residency_guidance(
                "closed_loop_adbs", hold_90, amp_no_ma
            ),
            "",
        )
        g_no_lim = TimelineProcessor._build_residency_guidance(
            "closed_loop_adbs", hold_90, amp_no_limits
        )
        self.assertIn("awake span 0.80 mA", g_no_lim)
        self.assertNotIn("0.0% modulating", g_no_lim)

        # Inverted hardware thresholds (Lower > Upper) never yield negative Hold
        # AND stay classified as closed_loop_adbs (not multi-epoch reprogrammed)
        tl_inv_hw = [
            {
                "Hemisphere": "Left",
                "DateTime": [
                    f"2025-06-01T{h:02d}:00:00Z" for h in range(9, 14)
                ],
                "LFP": [600.0] * 5,
                "Amplitude": [2.0] * 5,
                "UpperLfpThresholdSequence": [400.0] * 5,
                "LowerLfpThresholdSequence": [900.0] * 5,
                "AdaptiveModeSequence": ["DUAL_THRESHOLD_DIRECT"] * 5,
            }
        ]
        res_inv = TimelineProcessor.compute_threshold_zone_residency(
            tl_inv_hw, explicit_window=True
        )["hemispheres"]["Left"]
        self.assertGreaterEqual(res_inv["daytime_awake"]["pct_between"], 0.0)
        self.assertGreaterEqual(
            res_inv["contemporaneous_awake"]["pct_between"], 0.0
        )
        self.assertLessEqual(
            res_inv["lower_threshold"], res_inv["upper_threshold"]
        )
        self.assertEqual(res_inv["operating_regime"], "closed_loop_adbs")
        self.assertFalse(res_inv["is_simulated"])

        # np.bool_ custom thresholds are rejected & negative lower clamped >= 0
        res_npbool = TimelineProcessor.compute_threshold_zone_residency(
            tl_inv_hw[:0]
            + [
                {
                    "Hemisphere": "Left",
                    "DateTime": [
                        f"2025-06-01T{h:02d}:00:00Z" for h in range(9, 14)
                    ],
                    "LFP": [400.0, 500.0, 600.0, 700.0, 800.0],
                    "Amplitude": [2.0] * 5,
                    "AdaptiveModeSequence": [False] * 5,
                }
            ],
            custom_thresholds={
                "Left": {"upper": np.bool_(True), "lower": np.bool_(False)}
            },
            explicit_window=True,
        )["hemispheres"]["Left"]
        self.assertTrue(res_npbool["is_unconfigured_baseline"])

        res_neglo = TimelineProcessor.compute_threshold_zone_residency(
            [
                {
                    "Hemisphere": "Left",
                    "DateTime": [
                        f"2025-06-01T{h:02d}:00:00Z" for h in range(9, 14)
                    ],
                    "LFP": [400.0, 500.0, 600.0, 700.0, 800.0],
                    "Amplitude": [2.0] * 5,
                    "AdaptiveModeSequence": [False] * 5,
                }
            ],
            custom_thresholds={"Left": {"upper": 800.0, "lower": -100.0}},
            explicit_window=True,
        )["hemispheres"]["Left"]
        self.assertEqual(res_neglo["lower_threshold"], 0.0)
        self.assertEqual(res_neglo["upper_threshold"], 800.0)

        # Negative hardware lower threshold & uint32_max (4294967295) sentinels
        # never drop hemispheres, collapse Hold, or misclassify regime
        dts_4h = [f"2025-06-01T{h:02d}:00:00Z" for h in range(10, 14)]
        tl_neg_hw = [
            {
                "Hemisphere": "Left",
                "DateTime": dts_4h,
                "LFP": [150.0, 160.0, 170.0, 180.0],
                "Amplitude": [2.0] * 4,
                "UpperLfpThresholdSequence": [200.0] * 4,
                "LowerLfpThresholdSequence": [-10.0] * 4,
                "AdaptiveModeSequence": ["DUAL_THRESHOLD_DIRECT"] * 4,
            }
        ]
        for exp_flag in (False, True):
            res_nhw = TimelineProcessor.compute_threshold_zone_residency(
                tl_neg_hw, explicit_window=exp_flag
            )["hemispheres"]
            self.assertIn("Left", res_nhw)
            self.assertEqual(
                res_nhw["Left"]["operating_regime"], "closed_loop_adbs"
            )
            self.assertAlmostEqual(
                res_nhw["Left"]["lower_threshold"], 130.0, places=2
            )
            self.assertAlmostEqual(
                res_nhw["Left"]["contemporaneous_24h"]["pct_between"],
                100.0,
                places=1,
            )

        # Flat-row format with sentinel 4294967295 & negative lower
        flat_sent = [
            {
                "DateTime": dts_4h[i],
                "Left_LFP": 150.0 + 10.0 * i,
                "Left_Amplitude": 2.0,
                "Left_Upper_Threshold": 4294967295.0,
                "Left_Lower_Threshold": 4294967295.0,
            }
            for i in range(4)
        ]
        res_fsent = TimelineProcessor.compute_threshold_zone_residency(
            flat_sent, explicit_window=True
        )["hemispheres"]["Left"]
        self.assertTrue(res_fsent["is_unconfigured_baseline"])

        tl_lo_sent = [
            {
                **tl_neg_hw[0],
                "LowerLfpThresholdSequence": [4294967295.0] * 4,
            }
        ]
        res_lsent = TimelineProcessor.compute_threshold_zone_residency(
            tl_lo_sent, explicit_window=True
        )["hemispheres"]["Left"]
        self.assertEqual(res_lsent["operating_regime"], "closed_loop_adbs")
        self.assertAlmostEqual(res_lsent["lower_threshold"], 130.0, places=2)

        # AdaptiveModeSequence handles np.bool_(False), 0, 0.0, None properly
        tl_mixed_modes = [
            {
                "Hemisphere": "Left",
                "DateTime": [
                    f"2025-06-01T{h:02d}:00:00Z" for h in range(10, 15)
                ],
                "LFP": [500.0] * 5,
                "Amplitude": [2.0] * 5,
                "UpperLfpThresholdSequence": [900.0] * 5,
                "LowerLfpThresholdSequence": [400.0] * 5,
                "AdaptiveModeSequence": [
                    np.bool_(False),
                    "RUNNING",
                    0,
                    0.0,
                    None,
                ],
            }
        ]
        res_mm = TimelineProcessor.compute_threshold_zone_residency(
            tl_mixed_modes, explicit_window=True
        )["hemispheres"]["Left"]
        self.assertEqual(res_mm["operating_regime"], "mixed_cdbs_adbs")
        self.assertEqual(res_mm["n_closed_loop_bins"], 2)
        self.assertEqual(res_mm["n_open_loop_bins"], 3)

        # Flat mid-band mA card MUST NOT say 'actively modulating' above
        # 'Minimal mA modulation observed'
        from view import DataView as _DV

        tl_flat_card = [
            {
                "Hemisphere": "Left",
                "DateTime": [
                    f"2025-06-01T{h:02d}:00:00Z" for h in range(10, 16)
                ],
                "LFP": [600.0] * 6,
                "Amplitude": [2.0] * 6,
                "UpperLfpThresholdSequence": [900.0] * 6,
                "LowerLfpThresholdSequence": [400.0] * 6,
                "UpperAmpLimitSequence": [3.0] * 6,
                "LowerAmpLimitSequence": [1.0] * 6,
                "AdaptiveModeSequence": ["DUAL_THRESHOLD_DIRECT"] * 6,
            }
        ]
        res_fc = TimelineProcessor.compute_threshold_zone_residency(
            tl_flat_card, explicit_window=True
        )["hemispheres"]
        html_fc = _DV._build_bilateral_residency_html(
            res_fc, colorblind_safe=False
        )
        self.assertIn("Minimal mA modulation observed", html_fc)
        self.assertIn("Flat / minimal variation (Δ 0.00 mA)", html_fc)
        self.assertIn("Mid <b>100.0%</b>", html_fc)
        self.assertNotIn("actively modulating", html_fc)

        # Dual->Single threshold reprogramming & open-loop Lower=0.0 never drop
        # hemisphere or fabricate hybrid cross-epoch pairs
        dts_ep = [f"2026-01-01T{10 + i:02d}:00:00Z" for i in range(4)] + [
            f"2026-01-10T{10 + i:02d}:00:00Z" for i in range(4)
        ]
        tl_dual_to_single = [
            {
                "Hemisphere": "Left",
                "DateTime": dts_ep,
                "LFP": [600.0] * 4 + [700.0] * 4,
                "Amplitude": [2.0] * 8,
                "UpperLfpThresholdSequence": [800.0] * 4 + [1000.0] * 4,
                "LowerLfpThresholdSequence": [500.0] * 4 + [None] * 4,
                "AdaptiveModeSequence": ["DUAL_THRESHOLD_DIRECT"] * 8,
            }
        ]
        res_dts_def = TimelineProcessor.compute_threshold_zone_residency(
            tl_dual_to_single, explicit_window=False
        )["hemispheres"]
        self.assertIn("Left", res_dts_def)
        self.assertEqual(res_dts_def["Left"]["upper_threshold"], 1000.0)
        self.assertEqual(res_dts_def["Left"]["lower_threshold"], 650.0)
        self.assertEqual(res_dts_def["Left"]["all_24h"]["n_samples"], 4)
        res_dts_exp = TimelineProcessor.compute_threshold_zone_residency(
            tl_dual_to_single, explicit_window=True
        )["hemispheres"]["Left"]
        self.assertEqual(res_dts_exp["upper_threshold"], 1000.0)
        self.assertEqual(res_dts_exp["lower_threshold"], 650.0)
        self.assertEqual(
            res_dts_exp["operating_regime"], "reprogrammed_closed_loop_adbs"
        )

        tl_adbs_then_cdbs0 = [
            {
                "Hemisphere": "Left",
                "DateTime": dts_ep,
                "LFP": [700.0] * 8,
                "Amplitude": [2.0] * 8,
                "UpperLfpThresholdSequence": [1000.0] * 4 + [None] * 4,
                "LowerLfpThresholdSequence": [600.0] * 4 + [0.0] * 4,
                "AdaptiveModeSequence": ["DUAL_THRESHOLD_DIRECT"] * 4
                + [False] * 4,
            }
        ]
        res_ac0 = TimelineProcessor.compute_threshold_zone_residency(
            tl_adbs_then_cdbs0, explicit_window=False
        )["hemispheres"]
        self.assertIn("Left", res_ac0)
        self.assertEqual(res_ac0["Left"]["lower_threshold"], 600.0)
        res_ac0_exp = TimelineProcessor.compute_threshold_zone_residency(
            tl_adbs_then_cdbs0, explicit_window=True
        )["hemispheres"]["Left"]
        self.assertEqual(res_ac0_exp["lower_threshold"], 600.0)

        # AdaptiveModeSequence parity across all 4 TimelineProcessor methods
        tl_mode_parity = [
            {
                "Hemisphere": "Left",
                "DateTime": [f"2026-01-01T{h:02d}:00:00Z" for h in range(8, 12)]
                + [f"2026-01-10T{h:02d}:00:00Z" for h in range(8, 12)],
                "LFP": [500.0] * 8,
                "Amplitude": [2.0] * 8,
                "UpperLfpThresholdSequence": [900.0] * 8,
                "LowerLfpThresholdSequence": [400.0] * 8,
                "AdaptiveModeSequence": [np.bool_(False), 0, 0.0, False]
                + ["RUNNING"] * 4,
            }
        ]
        self.assertTrue(
            TimelineProcessor.has_mixed_timeline_regimes(tl_mode_parity)
        )
        ev_df_p = pd.DataFrame(
            [
                {"DateTime": "2026-01-01T09:00:00Z", "EventName": "Medication"},
                {"DateTime": "2026-01-10T09:00:00Z", "EventName": "Medication"},
            ]
        )
        ev_p = TimelineProcessor.compute_event_triggered_lfp_response(
            tl_mode_parity, ev_df_p, regime_filter="all"
        )
        self.assertEqual(ev_p["regime_counts"]["cdbs"], 1)
        self.assertEqual(ev_p["regime_counts"]["adbs"], 1)
        circ_p = TimelineProcessor.compute_circadian_distribution_shifts(
            tl_mode_parity
        )
        ep_modes_p = [
            ep["regime"] for ep in circ_p["hemispheres"]["Left"]["episodes"]
        ]
        self.assertEqual(ep_modes_p, ["cDBS", "aDBS"])

        # Float / numeric-string AdaptiveMode values (1.0, 2.0, "1.0", "0.00")
        for m_true in (1.0, 2.0, np.float64(1.0), "1.0", float("nan")):
            self.assertTrue(
                TimelineProcessor._adaptive_mode_allows_adbs(m_true)
            )
        for m_false in (0.0, np.float64(0.0), "0.00", "0"):
            self.assertFalse(
                TimelineProcessor._adaptive_mode_allows_adbs(m_false)
            )
        tl_float_modes = [
            {
                **tl_mode_parity[0],
                "AdaptiveModeSequence": [0.0] * 4 + [1.0] * 4,
            }
        ]
        res_fm = TimelineProcessor.compute_threshold_zone_residency(
            tl_float_modes, explicit_window=True
        )["hemispheres"]["Left"]
        self.assertEqual(res_fm["operating_regime"], "mixed_cdbs_adbs")
        self.assertEqual(res_fm["n_closed_loop_bins"], 4)
        self.assertTrue(
            TimelineProcessor.has_mixed_timeline_regimes(tl_float_modes)
        )

        # Active-mode gating: stale OPEN_LOOP thresholds never erase active
        # aDBS or slice unconfigured OPEN_LOOP bins under explicit_window=False
        tl_trailing_ol = [
            {
                "Hemisphere": "Left",
                "DateTime": dts_ep,
                "LFP": [600.0] * 4 + [700.0] * 4,
                "Amplitude": [2.0] * 8,
                "UpperLfpThresholdSequence": [1000.0] * 4 + [1200.0] * 4,
                "LowerLfpThresholdSequence": [400.0] * 4 + [500.0] * 4,
                "AdaptiveModeSequence": ["DUAL_THRESHOLD"] * 4
                + ["OPEN_LOOP"] * 4,
            }
        ]
        res_tol = TimelineProcessor.compute_threshold_zone_residency(
            tl_trailing_ol, explicit_window=False
        )["hemispheres"]["Left"]
        self.assertEqual(res_tol["operating_regime"], "closed_loop_adbs")
        self.assertEqual(res_tol["upper_threshold"], 1000.0)
        self.assertEqual(res_tol["n_closed_loop_bins"], 4)
        self.assertEqual(res_tol["n_open_loop_bins"], 0)

        tl_all_ol_cached = [
            {
                "Hemisphere": "Left",
                "DateTime": dts_ep,
                "LFP": [200.0, 210.0, 220.0, 230.0, 800.0, 810.0, 820.0, 830.0],
                "Amplitude": [2.0] * 8,
                "UpperLfpThresholdSequence": [None] * 4 + [1000.0] * 4,
                "LowerLfpThresholdSequence": [None] * 4 + [500.0] * 4,
                "AdaptiveModeSequence": ["OPEN_LOOP"] * 8,
            }
        ]
        res_aol = TimelineProcessor.compute_threshold_zone_residency(
            tl_all_ol_cached, explicit_window=False
        )["hemispheres"]["Left"]
        self.assertTrue(res_aol["is_unconfigured_baseline"])
        self.assertEqual(res_aol["all_24h"]["n_samples"], 8)

        # np.ndarray inputs, non-numeric legacy Y strings, & paired legacy X/Y
        tl_ndarray = [
            {
                "Hemisphere": "Left",
                "DateTime": np.array(dts_4h, dtype=object),
                "LFP": np.array([500.0, 550.0, 600.0, 650.0]),
                "Amplitude": np.array([2.0, 2.0, 2.0, 2.0]),
                "UpperLfpThresholdSequence": np.array([900.0] * 4),
                "LowerLfpThresholdSequence": np.array([400.0] * 4),
            }
        ]
        res_nd = TimelineProcessor.compute_threshold_zone_residency(
            tl_ndarray, explicit_window=True
        )["hemispheres"]["Left"]
        self.assertEqual(res_nd["upper_threshold"], 900.0)
        self.assertEqual(
            _DV._extract_patient_hardware_thresholds(tl_ndarray)["Left"],
            {"upper": 900.0, "lower": 400.0},
        )
        # Empty LowerLfpThresholdSequence MUST NOT fall back to stale LowerY
        refs_empty_lo = _DV._extract_patient_hardware_thresholds(
            [
                {
                    "Hemisphere": "Left",
                    "UpperLfpThresholdSequence": [2000.0, 2500.0],
                    "LowerLfpThresholdSequence": [],
                    "LowerLfpThresholdY": [1000.0],
                }
            ]
        )
        self.assertEqual(
            refs_empty_lo["Left"], {"upper": 2500.0, "lower": 1625.0}
        )
        # Legacy X/Y pairing (Dual->Single, Dual->Dual, bad strings, no LowerX)
        xy_d2s = TimelineProcessor.extract_legacy_xy_hw_thresholds(
            {
                "UpperLfpThresholdX": [dts_4h[0], dts_4h[1]],
                "UpperLfpThresholdY": [2000.0, 2500.0],
                "LowerLfpThresholdX": [dts_4h[0]],
                "LowerLfpThresholdY": [1000.0],
            }
        )
        self.assertEqual(xy_d2s, ([2000.0, 2500.0], []))
        xy_d2d = TimelineProcessor.extract_legacy_xy_hw_thresholds(
            {
                "UpperLfpThresholdX": [dts_4h[0], dts_4h[1]],
                "UpperLfpThresholdY": [2000.0, 2500.0],
                "LowerLfpThresholdX": [dts_4h[0], dts_4h[1], dts_4h[2]],
                "LowerLfpThresholdY": [1000.0, 1200.0, 4294967295],
            },
            t0=pd.to_datetime(dts_4h[0], utc=True).tz_localize(None),
            t1=pd.to_datetime(dts_4h[1], utc=True).tz_localize(None),
        )
        self.assertEqual(xy_d2d, ([2000.0, 2500.0], [1200.0]))
        xy_bad = TimelineProcessor.extract_legacy_xy_hw_thresholds(
            {
                "UpperLfpThresholdX": [dts_4h[0]],
                "UpperLfpThresholdY": ["bad_str"],
            }
        )
        self.assertEqual(xy_bad, ([], []))
        xy_no_lx = TimelineProcessor.extract_legacy_xy_hw_thresholds(
            {
                "UpperLfpThresholdX": [dts_4h[0]],
                "UpperLfpThresholdY": [2000.0],
                "LowerLfpThresholdY": [1100.0],
            }
        )
        self.assertEqual(xy_no_lx, ([2000.0], [1100.0]))
        # Tz-aware t0/t1, unsorted UpperX, orphan LowerY when UpperY invalid,
        # and 0-d np.ndarray guard
        xy_tz_unsorted = TimelineProcessor.extract_legacy_xy_hw_thresholds(
            {
                "UpperLfpThresholdX": [dts_4h[1], dts_4h[0]],
                "UpperLfpThresholdY": [2500.0, 2000.0],
                "LowerLfpThresholdX": [dts_4h[0]],
                "LowerLfpThresholdY": [1000.0],
            },
            t0=pd.Timestamp(dts_4h[0]),
            t1=pd.Timestamp(dts_4h[1]),
        )
        self.assertEqual(xy_tz_unsorted, ([2000.0, 2500.0], []))
        xy_orphan = TimelineProcessor.extract_legacy_xy_hw_thresholds(
            {
                "UpperLfpThresholdY": [0.0, -5.0, 4294967295.0, float("nan")],
                "LowerLfpThresholdY": [500.0],
            }
        )
        self.assertEqual(xy_orphan, ([], []))
        self.assertEqual(
            TimelineProcessor._coerce_seq_list(np.array(123.0)), []
        )
        self.assertEqual(
            _DV._extract_patient_hardware_thresholds(
                [
                    {
                        "Hemisphere": "Left",
                        "UpperLfpThresholdSequence": np.array(1000.0),
                    }
                ]
            ),
            {},
        )
        # Pure OPEN_LOOP stale cached thresholds (seq & legacy Y) emit NO
        # phantom Patient aDBS Group; active Ep1 + trailing OPEN_LOOP Ep2
        # returns Ep1's actual active thresholds
        self.assertEqual(
            _DV._extract_patient_hardware_thresholds(
                [
                    {
                        "Hemisphere": "Left",
                        "UpperLfpThresholdSequence": [1500.0] * 4,
                        "LowerLfpThresholdSequence": [800.0] * 4,
                        "AdaptiveModeSequence": ["AdaptiveMode.OPEN_LOOP"] * 4,
                    },
                    {
                        "Hemisphere": "Right",
                        "UpperLfpThresholdY": [1500.0],
                        "LowerLfpThresholdY": [800.0],
                        "AdaptiveModeSequence": ["AdaptiveMode.OPEN_LOOP"] * 4,
                    },
                ]
            ),
            {},
        )
        refs_ep1_ol = _DV._extract_patient_hardware_thresholds(
            [
                {
                    "Hemisphere": "Left",
                    "UpperLfpThresholdSequence": [
                        1000.0,
                        1000.0,
                        2000.0,
                        2000.0,
                    ],
                    "LowerLfpThresholdSequence": [500.0, 500.0, 1200.0, 1200.0],
                    "AdaptiveModeSequence": [
                        "DUAL_THRESHOLD_DIRECT",
                        "DUAL_THRESHOLD_DIRECT",
                        "OPEN_LOOP",
                        "OPEN_LOOP",
                    ],
                }
            ]
        )
        self.assertEqual(refs_ep1_ol["Left"], {"upper": 1000.0, "lower": 500.0})
        # _normalize_timeline_hemi_series masks legacy UpperY when all OPEN_LOOP
        tl_leg_ol = [
            {
                "Hemisphere": "Left",
                "DateTime": dts_4h,
                "LFP": [500.0, 600.0, 700.0, 800.0],
                "Amplitude": [2.0] * 4,
                "UpperLfpThresholdY": [1500.0],
                "LowerLfpThresholdY": [800.0],
                "AdaptiveModeSequence": ["OPEN_LOOP"] * 4,
            }
        ]
        norm_leg_ol = TimelineProcessor._normalize_timeline_hemi_series(
            tl_leg_ol
        )
        self.assertEqual(norm_leg_ol["Left"]["hw_up"], [])
        self.assertEqual(norm_leg_ol["Left"]["hw_lo"], [])
        # compute_circadian_distribution_shifts: active-mode masking across
        # episodes & hemisphere latest_upper/lower_threshold
        dts_2ep = [f"2025-06-01T{h:02d}:00:00Z" for h in range(8, 14)] + [
            f"2025-06-05T{h:02d}:00:00Z" for h in range(8, 14)
        ]
        sh_ep1_ol = TimelineProcessor.compute_circadian_distribution_shifts(
            [
                {
                    "Hemisphere": "Left",
                    "DateTime": dts_2ep,
                    "LFP": [700.0] * 12,
                    "Amplitude": [2.0] * 12,
                    "UpperLfpThresholdSequence": [1000.0] * 6 + [2000.0] * 6,
                    "LowerLfpThresholdSequence": [500.0] * 6 + [1200.0] * 6,
                    "AdaptiveModeSequence": ["DUAL_THRESHOLD_DIRECT"] * 6
                    + ["OPEN_LOOP"] * 6,
                }
            ]
        )["hemispheres"]["Left"]
        self.assertEqual(sh_ep1_ol["latest_upper_threshold"], 1000.0)
        self.assertEqual(sh_ep1_ol["latest_lower_threshold"], 500.0)
        self.assertEqual(sh_ep1_ol["episodes"][0]["regime"], "aDBS")
        self.assertEqual(sh_ep1_ol["episodes"][1]["regime"], "cDBS")
        self.assertIsNone(sh_ep1_ol["episodes"][1]["upper_threshold"])
        # Pure OPEN_LOOP stale cache -> latest_upper/lower must be None
        sh_pure_ol = TimelineProcessor.compute_circadian_distribution_shifts(
            [
                {
                    "Hemisphere": "Left",
                    "DateTime": dts_2ep[:6],
                    "LFP": [700.0] * 6,
                    "Amplitude": [2.0] * 6,
                    "UpperLfpThresholdSequence": [1500.0] * 6,
                    "LowerLfpThresholdSequence": [800.0] * 6,
                    "AdaptiveModeSequence": ["OPEN_LOOP"] * 6,
                }
            ]
        )["hemispheres"]["Left"]
        self.assertEqual(sh_pure_ol["episodes"][0]["regime"], "cDBS")
        self.assertIsNone(sh_pure_ol["latest_upper_threshold"])
        self.assertIsNone(sh_pure_ol["latest_lower_threshold"])
        # Single episode mixing 6 active aDBS + 6 trailing OPEN_LOOP stale ->
        # episode median must stay 1000/500 (never polluted 1500/850 midpoint)
        dts_12h = [f"2025-06-01T{h:02d}:00:00Z" for h in range(8, 20)]
        sh_mix1 = TimelineProcessor.compute_circadian_distribution_shifts(
            [
                {
                    "Hemisphere": "Left",
                    "DateTime": dts_12h,
                    "LFP": [700.0] * 12,
                    "Amplitude": [2.0] * 12,
                    "UpperLfpThresholdSequence": [1000.0] * 6 + [2000.0] * 6,
                    "LowerLfpThresholdSequence": [500.0] * 6 + [1200.0] * 6,
                    "AdaptiveModeSequence": ["DUAL_THRESHOLD_DIRECT"] * 6
                    + ["OPEN_LOOP"] * 6,
                }
            ]
        )["hemispheres"]["Left"]
        self.assertEqual(sh_mix1["episodes"][0]["upper_threshold"], 1000.0)
        self.assertEqual(sh_mix1["episodes"][0]["lower_threshold"], 500.0)
        # Single episode with 6 active aDBS (u=None) + 6 OPEN_LOOP stale -> cDBS
        sh_mix_nan = TimelineProcessor.compute_circadian_distribution_shifts(
            [
                {
                    "Hemisphere": "Left",
                    "DateTime": dts_12h,
                    "LFP": [700.0] * 12,
                    "Amplitude": [2.0] * 12,
                    "UpperLfpThresholdSequence": [None] * 6 + [2000.0] * 6,
                    "LowerLfpThresholdSequence": [None] * 6 + [1200.0] * 6,
                    "AdaptiveModeSequence": ["DUAL_THRESHOLD_DIRECT"] * 6
                    + ["OPEN_LOOP"] * 6,
                }
            ]
        )["hemispheres"]["Left"]
        self.assertEqual(sh_mix_nan["episodes"][0]["regime"], "cDBS")
        self.assertIsNone(sh_mix_nan["episodes"][0]["upper_threshold"])
        # compute_adbs_threshold_proposal respects allowed_intervals when
        # reporting hardware_upper_au / hardware_lower_au (matching residency!)
        tl_2b = [
            {
                "Hemisphere": "Left",
                "DateTime": dts_2ep,
                "LFP": [600.0 + 20.0 * k for k in range(12)],
                "Amplitude": [2.0] * 12,
                "UpperLfpThresholdSequence": [1000.0] * 6 + [1500.0] * 6,
                "LowerLfpThresholdSequence": [500.0] * 6 + [800.0] * 6,
                "AdaptiveModeSequence": ["DUAL_THRESHOLD_DIRECT"] * 12,
            }
        ]
        prop_b1 = TimelineProcessor.compute_adbs_threshold_proposal(
            tl_2b, allowed_intervals=[(dts_2ep[0], dts_2ep[5])]
        )["hemispheres"]["Left"]
        self.assertEqual(prop_b1["hardware_upper_au"], 1000.0)
        self.assertEqual(prop_b1["hardware_lower_au"], 500.0)
        # Row-oriented timeline with allowed_intervals also works cleanly
        prop_row_iv = TimelineProcessor.compute_adbs_threshold_proposal(
            [
                {
                    "DateTime": dts_2ep[k],
                    "Left_LFP": 600.0 + 20.0 * k,
                    "Left_Upper_Threshold": 1000.0 if k < 6 else 1500.0,
                    "Left_Lower_Threshold": 500.0 if k < 6 else 800.0,
                }
                for k in range(12)
            ],
            allowed_intervals=[(dts_2ep[0], dts_2ep[5])],
        )["hemispheres"]["Left"]
        self.assertEqual(prop_row_iv["hardware_upper_au"], 1000.0)
        self.assertEqual(prop_row_iv["hardware_lower_au"], 500.0)

        # Standalone low-sample caution (< 4 bins) has NO stray leading middot!
        tl_low_ordinary = [
            {
                "Hemisphere": "Left",
                "DateTime": [
                    "2025-06-01T10:00:00Z",
                    "2025-06-01T10:10:00Z",
                    "2025-06-01T10:20:00Z",
                ],
                "LFP": [100.0, 500.0, 1200.0],
                "Amplitude": [1.5, 2.0, 2.5],
                "UpperLfpThresholdSequence": [1000.0] * 3,
                "LowerLfpThresholdSequence": [400.0] * 3,
                "AdaptiveModeSequence": ["DUAL_THRESHOLD_DIRECT"] * 3,
            }
        ]
        res_low = TimelineProcessor.compute_threshold_zone_residency(
            tl_low_ordinary, explicit_window=True
        )["hemispheres"]["Left"]
        self.assertTrue(res_low["low_sample_caution"])
        self.assertTrue(
            res_low["clinical_guidance"].startswith("Low sample (n = 3 bins;")
        )
        self.assertFalse(res_low["clinical_guidance"].startswith(" · "))

        # Combined exception (no awake bins + < 4 bins) joins with ' · '
        tl_low_night = [
            {
                "Hemisphere": "Left",
                "DateTime": [
                    "2025-06-01T01:00:00Z",
                    "2025-06-01T01:10:00Z",
                    "2025-06-01T01:20:00Z",
                ],
                "LFP": [200.0, 220.0, 240.0],
                "Amplitude": [1.5, 1.5, 1.5],
                "UpperLfpThresholdSequence": [1000.0] * 3,
                "LowerLfpThresholdSequence": [400.0] * 3,
                "AdaptiveModeSequence": ["DUAL_THRESHOLD_DIRECT"] * 3,
            }
        ]
        res_low_nt = TimelineProcessor.compute_threshold_zone_residency(
            tl_low_night, explicit_window=True
        )["hemispheres"]["Left"]
        self.assertIn(
            "No daytime awake samples", res_low_nt["clinical_guidance"]
        )
        self.assertIn(
            " · Low sample (n = 3 bins;", res_low_nt["clinical_guidance"]
        )

    def test_reference_overlay_ui_i18n_and_emr_unconfigured_baseline(
        self,
    ) -> None:
        """Verify Awake Percentiles removal, Reference Overlay labels, EN/DE/ZH
        parity, and non-tautological unconfigured cDBS EMR / Data Summary."""
        from types import SimpleNamespace
        from core.i18n import tr_text
        from core.report_exporter import ClinicalReportExporter
        from processor import DataProcessor
        from view import DataView

        # 1. Bilateral HTML omits Signal Pattern when guidance is empty and
        #    uses honest 'Between Bounds' + 'Static Reference Overlay'
        tl_ref = [
            {
                "Hemisphere": "Left",
                "DateTime": [
                    f"2025-06-01T{h:02d}:00:00Z" for h in range(8, 20)
                ],
                "LFP": [400.0 + 50.0 * k for k in range(12)],
                "Amplitude": [2.0] * 12,
                "AdaptiveModeSequence": [False] * 12,
            }
        ]
        res_custom = TimelineProcessor.compute_threshold_zone_residency(
            tl_ref,
            custom_thresholds={"Left": {"lower": 500.0, "upper": 800.0}},
            explicit_window=True,
        )
        h_left = res_custom["hemispheres"]["Left"]
        self.assertEqual(h_left["clinical_guidance"], "")
        self.assertEqual(
            h_left["threshold_source"],
            "Custom Reference Cutoffs (Historical Count)",
        )
        self.assertFalse(h_left["is_unconfigured_baseline"])
        html_ref = DataView._build_bilateral_residency_html(
            res_custom["hemispheres"], colorblind_safe=False
        )
        self.assertNotIn("dbs-residency-guidance", html_ref)
        self.assertNotIn("Signal Pattern:", html_ref)
        self.assertIn("Open-Loop Reference Overlay", html_ref)
        self.assertIn("Between Bounds", html_ref)
        self.assertNotIn("Hold Band", html_ref)

        # 2. Unconfigured cDBS card uses pure descriptive Awake P25 / P50 / P75
        res_uncfg = TimelineProcessor.compute_threshold_zone_residency(
            tl_ref, explicit_window=True
        )
        self.assertTrue(
            res_uncfg["hemispheres"]["Left"]["is_unconfigured_baseline"]
        )
        prop_u = TimelineProcessor.compute_adbs_threshold_proposal(
            tl_ref, explicit_window=True
        )["hemispheres"]
        html_uncfg = DataView._build_unconfigured_cdbs_residency_html(
            res_uncfg["hemispheres"], prop_u, colorblind_safe=False
        )
        self.assertIn("Awake P25", html_uncfg)
        self.assertIn("Awake P75", html_uncfg)
        self.assertNotIn("Lower Ref", html_uncfg)
        self.assertNotIn("Upper Ref", html_uncfg)
        self.assertIn("descriptive baseline LFP quantiles only", html_uncfg)

        # 3. EMR plain-text clinical note & Data Summary EN/DE/ZH never emit
        #    tautological 25%/50%/25% on unconfigured open-loop cDBS
        stub_model = SimpleNamespace(
            _json_data={
                "SessionDate": "2025-06-01T10:00:00Z",
                "PatientInformation": {"Final": {}},
                "DeviceInformation": {"Final": {"Neurostimulator": "Percept"}},
            },
            get_data=lambda k: None,
            get_event_log_dates=lambda **kw: [],
            get_clinical_summary_data=lambda: {
                "patient": {
                    "name": "Anon",
                    "dob": "",
                    "age": "",
                    "diagnosis": "",
                },
                "session": {"date": "2025-06-01", "file_count": 1},
                "hardware": {"ipg_model": "Percept"},
                "impedance": {"available": False},
                "therapy": {"stim_status": "ON", "active_group": None},
            },
            get_clinical_triage_alerts=lambda: {"alerts": []},
        )
        tl_day_night = [
            {
                "Hemisphere": "Left",
                "DateTime": [
                    f"2025-06-01T{h:02d}:00:00Z" for h in range(0, 24)
                ],
                "LFP": [
                    400.0 + 100.0 * (h - 8) if 8 <= h < 22 else 200.0 + 10.0 * h
                    for h in range(0, 24)
                ],
                "Amplitude": [2.0] * 24,
                "AdaptiveModeSequence": [False] * 24,
            }
        ]
        tl_few_awake = [
            {
                "Hemisphere": "Left",
                "DateTime": [
                    "2025-06-01T01:00:00Z",
                    "2025-06-01T02:00:00Z",
                    "2025-06-01T03:00:00Z",
                    "2025-06-01T10:00:00Z",
                    "2025-06-01T11:00:00Z",
                ],
                "LFP": [200.0, 210.0, 220.0, 900.0, 1000.0],
                "Amplitude": [2.0] * 5,
                "AdaptiveModeSequence": [False] * 5,
            }
        ]
        tl_night_only_3 = [
            {
                "Hemisphere": "Left",
                "DateTime": [f"2025-06-01T0{h}:00:00Z" for h in range(1, 4)],
                "LFP": [200.0, 210.0, 220.0],
                "Amplitude": [2.0] * 3,
                "AdaptiveModeSequence": [False] * 3,
            }
        ]
        # Verify honest scope labels (Awake / 24h / Nocturnal) across EMR,
        # Data Summary EN/DE/ZH, and UI unconfigured card (plus Signal Pattern!)
        for tl_case, exp_lbl, expect_day_med, expect_night_med in (
            (tl_day_night, "Awake LFP P25–P75=", True, True),
            (tl_ref, "Awake LFP P25–P75=", True, False),
            (tl_few_awake, "24h LFP P25–P75=", True, True),
            (tl_night_only_3, "Nocturnal LFP P25–P75=", False, True),
        ):
            note_dev = DataProcessor.generate_clinical_emr_note_summary(
                stub_model,
                export_context={
                    "precomputed_plot_data": {"lfp_timeline": tl_case}
                },
            )["emr_plain_text"]
            self.assertIn("[Open-Loop cDBS — Unconfigured]", note_dev)
            self.assertIn(exp_lbl, note_dev)
            self.assertNotIn("Daytime Awake Above=", note_dev)
            self.assertEqual("(Median=" in note_dev, expect_day_med)
            self.assertEqual("Night Median=" in note_dev, expect_night_med)

        # Exact numeric invariant on tl_few_awake (24h P25=210, P50=220, P75=900;
        # awake-only median 950 MUST NOT be printed inside 24h P25-P75!)
        note_24h_dev = DataProcessor.generate_clinical_emr_note_summary(
            stub_model,
            export_context={
                "precomputed_plot_data": {"lfp_timeline": tl_few_awake}
            },
        )["emr_plain_text"]
        self.assertIn(
            "24h LFP P25–P75=210.0–900.0 a.u. (Median=220.0 a.u.)", note_24h_dev
        )
        self.assertNotIn("950.0", note_24h_dev)
        for lg_c, exp_24h in (
            ("EN", "24h LFP P25–P75 210.0–900.0 a.u. (Median 220.0 a.u.)"),
            ("DE", "24h-LFP P25–P75 210.0–900.0 a.u. (Median 220.0 a.u.)"),
            ("ZH", "全天 24h LFP P25–P75 210.0–900.0 a.u. (中位数 220.0 a.u.)"),
        ):
            emr_24h = ClinicalReportExporter.generate_emr_clinical_note(
                stub_model,
                export_context={
                    "precomputed_plot_data": {"lfp_timeline": tl_few_awake}
                },
                lang=lg_c,
            )
            self.assertIn(exp_24h, emr_24h)
            self.assertNotIn("950.0", emr_24h)

        # Nocturnal-only configured aDBS MUST NOT emit Daytime 0.0%/0.0%/0.0%
        tl_adbs_night = [
            {
                "Hemisphere": "Left",
                "DateTime": [f"2025-06-01T0{h}:00:00Z" for h in range(1, 5)],
                "LFP": [300.0, 500.0, 600.0, 1000.0],
                "Amplitude": [1.5, 1.8, 2.0, 2.2],
                "UpperLfpThresholdSequence": [900.0] * 4,
                "LowerLfpThresholdSequence": [400.0] * 4,
                "AdaptiveModeSequence": ["DUAL_THRESHOLD_DIRECT"] * 4,
            }
        ]
        dev_adbs_nt = DataProcessor.generate_clinical_emr_note_summary(
            stub_model,
            export_context={
                "precomputed_plot_data": {"lfp_timeline": tl_adbs_night}
            },
        )["emr_plain_text"]
        self.assertIn(
            "Daytime Awake=Unavailable (nocturnal bins only)", dev_adbs_nt
        )
        self.assertNotIn("Daytime Awake Above=0.0%", dev_adbs_nt)
        self.assertIn("Night Above=25.0%, Hold=50.0%, Below=25.0%", dev_adbs_nt)
        for lg_c, exp_unavail in (
            ("EN", "Daytime unavailable (nocturnal bins only)"),
            ("DE", "Wachphase nicht verfügbar (nur Nacht-Bins)"),
            ("ZH", "日间数据不可用（仅夜间时段）"),
        ):
            emr_adbs_nt = ClinicalReportExporter.generate_emr_clinical_note(
                stub_model,
                export_context={
                    "precomputed_plot_data": {"lfp_timeline": tl_adbs_night}
                },
                lang=lg_c,
            )
            self.assertIn(exp_unavail, emr_adbs_nt)
            self.assertNotIn("0.0% |", emr_adbs_nt)

        # Unconfigured card renders Nocturnal / 24h labels AND Signal Pattern
        # caveats (nocturnal-only + low-sample < 40 min)
        res_nt3 = TimelineProcessor.compute_threshold_zone_residency(
            tl_night_only_3, explicit_window=True
        )
        html_nt3 = DataView._build_unconfigured_cdbs_residency_html(
            res_nt3["hemispheres"], {}, colorblind_safe=False
        )
        self.assertIn("Nocturnal P25", html_nt3)
        self.assertIn("Nocturnal Median (P50)", html_nt3)
        self.assertIn("Nocturnal P75", html_nt3)
        self.assertIn("Nocturnal IQR:", html_nt3)
        self.assertIn("Signal Pattern:", html_nt3)
        self.assertIn("No daytime awake samples", html_nt3)
        self.assertIn("Low sample (n = 3 bins; &lt;40 min)", html_nt3)

        res_24h = TimelineProcessor.compute_threshold_zone_residency(
            tl_few_awake, explicit_window=True
        )
        html_24h = DataView._build_unconfigured_cdbs_residency_html(
            res_24h["hemispheres"], {}, colorblind_safe=False
        )
        self.assertIn("24h P25", html_24h)
        self.assertIn("24h Median (P50)", html_24h)
        self.assertIn("24h P75", html_24h)
        self.assertIn("24h IQR:", html_24h)

        # Verify harmonized >= 4 awake-bin cutoff between residency & proposal
        tl_4_awake = [
            {
                "Hemisphere": "Left",
                "DateTime": [f"2025-06-01T0{h}:00:00Z" for h in range(1, 7)]
                + [f"2025-06-01T{h:02d}:00:00Z" for h in range(10, 14)],
                "LFP": [100.0, 110.0, 120.0, 130.0, 140.0, 150.0]
                + [900.0, 1000.0, 1100.0, 1200.0],
                "Amplitude": [2.0] * 10,
                "AdaptiveModeSequence": [False] * 10,
            }
        ]
        r4 = TimelineProcessor.compute_threshold_zone_residency(
            tl_4_awake, explicit_window=True
        )["hemispheres"]["Left"]
        p4 = TimelineProcessor.compute_adbs_threshold_proposal(
            tl_4_awake, explicit_window=True
        )["hemispheres"]["Left"]
        self.assertEqual(r4["baseline_scope"], "awake")
        self.assertAlmostEqual(
            r4["lower_threshold"], p4["proposed_lower_au"], places=1
        )
        self.assertAlmostEqual(
            r4["upper_threshold"], p4["proposed_upper_au"], places=1
        )

        # Also verify non-unconfigured overlay tags in generate_clinical_emr_note_summary
        for reg_name, exp_tag in (
            ("counterfactual_cdbs", "[Open-Loop Reference Overlay]"),
            ("mixed_cdbs_adbs", "[Mixed cDBS / aDBS Overlay]"),
            ("simulated_custom_on_adbs", "[Static Reference Overlay]"),
        ):
            with patch.object(
                DataProcessor,
                "compute_threshold_zone_residency",
                return_value={
                    "hemispheres": {
                        "Left": {
                            "operating_regime": reg_name,
                            "is_simulated": True,
                            "is_unconfigured_baseline": False,
                            "lower_threshold": 400.0,
                            "upper_threshold": 900.0,
                            "threshold_source": (
                                "Custom Reference Cutoffs (Historical Count)"
                            ),
                            "daytime_awake": {
                                "pct_above": 20.0,
                                "pct_between": 60.0,
                                "pct_below": 20.0,
                            },
                            "night_sleep": {"n_samples": 0},
                        }
                    }
                },
            ):
                note_ov = DataProcessor.generate_clinical_emr_note_summary(
                    stub_model,
                    export_context={
                        "precomputed_plot_data": {"lfp_timeline": tl_ref}
                    },
                )["emr_plain_text"]
            self.assertIn(exp_tag, note_ov)

        # Verify Data Summary across EN/DE/ZH for unconfigured cDBS (varying LFP)
        for lang_code, expect_hdr, expect_lbl in (
            ("EN", "[Open-Loop cDBS — Unconfigured]", "Awake LFP P25–P75"),
            ("DE", "[Open-Loop-cDBS — Nicht konfiguriert]", "Wach-LFP P25–P75"),
            ("ZH", "[开环 cDBS — 未配置阈值]", "清醒期 LFP P25–P75"),
        ):
            emr_txt = ClinicalReportExporter.generate_emr_clinical_note(
                stub_model,
                export_context={
                    "precomputed_plot_data": {"lfp_timeline": tl_day_night}
                },
                lang=lang_code,
            )
            self.assertIn(expect_hdr, emr_txt)
            self.assertIn(expect_lbl, emr_txt)
            self.assertNotIn("25.0%", emr_txt)
            self.assertNotIn("Above ", emr_txt)
            emr_nt = ClinicalReportExporter.generate_emr_clinical_note(
                stub_model,
                export_context={
                    "precomputed_plot_data": {"lfp_timeline": tl_night_only_3}
                },
                lang=lang_code,
            )
            self.assertNotIn(expect_lbl, emr_nt)

        # 4. Malformed / None / bool / NaN / Inf / non-mapping hardening across
        #    EMR, Data Summary, and _build_unconfigured_cdbs_residency_html
        malformed_res = {
            "hemispheres": {
                "Left": {
                    "is_unconfigured_baseline": True,
                    "lower_threshold": True,
                    "upper_threshold": float("inf"),
                    "day_night_modulation": ["corrupt"],
                    "daytime_awake": None,
                },
                "Right": {
                    "is_unconfigured_baseline": True,
                    "baseline_scope": "awake",
                    "lower_threshold": 300.0,
                    "upper_threshold": 700.0,
                    "day_night_modulation": {
                        "day_median": float("nan"),
                        "night_median": False,
                    },
                    "daytime_awake": {"n_samples": 8},
                    "all_24h": {"n_samples": 12},
                    "night_sleep": {"n_samples": 4},
                },
            }
        }
        with patch.object(
            DataProcessor,
            "compute_threshold_zone_residency",
            return_value=malformed_res,
        ):
            emr_mal = ClinicalReportExporter.generate_emr_clinical_note(
                stub_model,
                export_context={
                    "precomputed_plot_data": {"lfp_timeline": tl_ref}
                },
            )
            dev_mal = DataProcessor.generate_clinical_emr_note_summary(
                stub_model,
                export_context={
                    "precomputed_plot_data": {"lfp_timeline": tl_ref}
                },
            )["emr_plain_text"]
        for out_txt in (emr_mal, dev_mal):
            self.assertIn("300.0–700.0 a.u.", out_txt)
            self.assertNotIn("nan", out_txt.lower())
            self.assertNotIn("inf", out_txt.lower())
            self.assertNotIn("1.0–", out_txt)
        all_bad_res = {
            "hemispheres": {
                "Left": "not_a_dict",
                "Right": {
                    "is_unconfigured_baseline": True,
                    "lower_threshold": None,
                    "upper_threshold": "bad",
                },
            }
        }
        with patch.object(
            DataProcessor,
            "compute_threshold_zone_residency",
            return_value=all_bad_res,
        ):
            emr_all_bad = ClinicalReportExporter.generate_emr_clinical_note(
                stub_model,
                export_context={
                    "precomputed_plot_data": {"lfp_timeline": tl_ref}
                },
            )
            dev_all_bad = DataProcessor.generate_clinical_emr_note_summary(
                stub_model,
                export_context={
                    "precomputed_plot_data": {"lfp_timeline": tl_ref}
                },
            )["emr_plain_text"]
        self.assertNotIn("CHRONIC LFP", emr_all_bad)
        self.assertNotIn("CHRONIC LFP", dev_all_bad)
        html_mal = DataView._build_unconfigured_cdbs_residency_html(
            {
                "Left": {
                    "lower_threshold": True,
                    "upper_threshold": float("nan"),
                    "baseline_p50": "bad",
                    "baseline_iqr": float("inf"),
                    "day_night_modulation": ["bad"],
                    "daytime_awake": {"n_samples": "bad"},
                    "all_24h": None,
                    "night_sleep": None,
                    "awake_hours": ("bad", None),
                    "amp_coupling": ["bad"],
                },
                "Right": {
                    "is_unconfigured_baseline": False,
                    "lower_threshold": 450.0,
                    "upper_threshold": 850.0,
                    "day_night_modulation": {"day_median": 300.0},
                    "daytime_awake": {"n_samples": 2},
                    "all_24h": {"n_samples": 6},
                    "night_sleep": {"n_samples": 4},
                },
                "BadHemi": "not_a_dict",
            },
            prop_hemis=None,
            colorblind_safe=False,
        )
        self.assertNotIn("nan", html_mal.lower())
        self.assertNotIn("inf", html_mal.lower())
        self.assertIn("24h P25", html_mal)
        # Right with is_unconfigured_baseline=False and no baseline_p25/p75
        # MUST NOT leak inherited hardware 450.0 / 850.0 as P25 / P75!
        self.assertNotIn("450.0 a.u.", html_mal)
        self.assertNotIn("850.0 a.u.", html_mal)
        # _build_bilateral_residency_html skips non-dict hemisphere entries
        html_bilat_mal = DataView._build_bilateral_residency_html(
            {"Left": "not_a_dict"}, colorblind_safe=False
        )
        self.assertIn("dbs-residency-bento", html_bilat_mal)

        # 5. Unilateral Left aDBS + Right unconfigured cDBS, unilateral
        #    Patient aDBS Group, Custom Reference Up=0.0, and legacy
        #    _last_scope_sig exclusion + snapshot reload
        from streamlit.testing.v1 import AppTest

        unilat_tl = [
            {
                "Hemisphere": "Left",
                "DateTime": [
                    f"2025-06-01T{h:02d}:00:00Z" for h in range(0, 24)
                ],
                "LFP": [
                    600.0 + 30.0 * (h - 8) if 8 <= h < 22 else 250.0
                    for h in range(0, 24)
                ],
                "Amplitude": [2.2] * 24,
                "UpperLfpThresholdSequence": [850.0] * 24,
                "LowerLfpThresholdSequence": [450.0] * 24,
                "AdaptiveModeSequence": ["DUAL_THRESHOLD_DIRECT"] * 24,
            },
            {
                "Hemisphere": "Right",
                "DateTime": [
                    f"2025-06-01T{h:02d}:00:00Z" for h in range(0, 24)
                ],
                "LFP": [
                    300.0 + 25.0 * (h - 8) if 8 <= h < 22 else 120.0
                    for h in range(0, 24)
                ],
                "Amplitude": [1.8] * 24,
                "AdaptiveModeSequence": [False] * 24,
            },
        ]

        def _unilat_app(tl_in):
            from view import DataView as DV

            DV().display_adbs_threshold_residency_panel(tl_in, key="uni_r")

        at_uni = AppTest.from_function(_unilat_app, args=(unilat_tl,)).run(
            timeout=30
        )
        self.assertEqual(len(at_uni.exception), 0)
        md_uni = "\n".join(m.value for m in at_uni.markdown)
        self.assertIn(
            "Dual-Threshold Adaptive Stimulation Zone Residency", md_uni
        )
        self.assertIn("Observed Closed-Loop aDBS", md_uni)
        self.assertIn("Thresholds Not Configured", md_uni)
        self.assertNotIn("Baseline Awake Quartiles", md_uni)

        # Switch to Custom Reference, edit Left Upper=999, then change Sleep
        # Schedule: Custom Reference & 999.0 MUST NOT be wiped!
        at_uni.button_group(key="uni_r_thr_src_mode").select(
            "Custom Reference"
        ).run(timeout=30)
        at_uni.number_input(key="uni_r_up_Left").set_value(999.0).run(
            timeout=30
        )
        at_uni.selectbox(key="uni_r_wake_hour").set_value(6).run(timeout=30)
        self.assertEqual(
            at_uni.session_state["uni_r_thr_src_mode"], "Custom Reference"
        )
        self.assertEqual(float(at_uni.session_state["uni_r_up_Left"]), 999.0)
        at_uni.number_input(key="uni_r_up_Left").set_value(200.0).run(
            timeout=30
        )
        self.assertEqual(len(at_uni.exception), 0)
        self.assertLessEqual(
            float(at_uni.session_state["uni_r_lo_Left"]), 200.0
        )

        # Unilateral Patient aDBS Group (only Left had prior hardware aDBS)
        unilat_pat_tl = [
            {
                "Hemisphere": "Left",
                "DateTime": [f"2025-05-01T{h:02d}:00:00Z" for h in range(8, 20)]
                + [f"2025-06-01T{h:02d}:00:00Z" for h in range(8, 20)],
                "LFP": [400.0 + 30.0 * k for k in range(12)]
                + [500.0 + 25.0 * k for k in range(12)],
                "Amplitude": [2.0] * 24,
                "UpperLfpThresholdSequence": [None] * 12 + [900.0] * 12,
                "LowerLfpThresholdSequence": [None] * 12 + [450.0] * 12,
                "AdaptiveModeSequence": [False] * 12
                + ["DUAL_THRESHOLD_DIRECT"] * 12,
            },
            {
                "Hemisphere": "Right",
                "DateTime": [f"2025-05-01T{h:02d}:00:00Z" for h in range(8, 20)]
                + [f"2025-06-01T{h:02d}:00:00Z" for h in range(8, 20)],
                "LFP": [300.0 + 20.0 * k for k in range(24)],
                "Amplitude": [1.8] * 24,
                "AdaptiveModeSequence": [False] * 24,
            },
        ]

        def _pat_ref_app(tl_in):
            from view import DataView as DV

            DV().display_adbs_threshold_residency_panel(
                tl_in,
                x_range=("2025-05-01T00:00:00Z", "2025-05-02T00:00:00Z"),
                key="pat_u",
            )

        at_pr = AppTest.from_function(_pat_ref_app, args=(unilat_pat_tl,)).run(
            timeout=30
        )
        at_pr.button_group(key="pat_u_thr_src_mode").select(
            "Patient aDBS Group"
        ).run(timeout=30)
        self.assertEqual(len(at_pr.exception), 0)
        md_pr = "\n".join(m.value for m in at_pr.markdown)
        self.assertEqual(
            md_pr.count("Patient Hardware Reference (Other Episode)"), 1
        )
        self.assertIn("Thresholds Not Configured", md_pr)
        self.assertNotIn("Baseline Awake Quartiles", md_pr)

        # Custom Reference with Upper=0.0 on unconfigured cDBS never renders
        # tautological 25%/50%/25% bar
        def _zero_ref_app(tl_in):
            from view import DataView as DV

            DV().display_adbs_threshold_residency_panel(tl_in, key="zr_u")

        at_zr = AppTest.from_function(_zero_ref_app, args=(tl_day_night,)).run(
            timeout=30
        )
        at_zr.button_group(key="zr_u_thr_src_mode").select(
            "Custom Reference"
        ).run(timeout=30)
        at_zr.number_input(key="zr_u_up_Left").set_value(0.0).run(timeout=30)
        self.assertEqual(len(at_zr.exception), 0)
        md_zr = "\n".join(m.value for m in at_zr.markdown)
        self.assertIn("Thresholds Not Configured", md_zr)
        self.assertNotIn("Baseline Awake Quartiles", md_zr)

        # Legacy snapshot reload: _last_scope_sig excluded from export & stale
        # _last_scope_sig + "Custom (a.u.)" preserves saved thresholds
        exported_ui = ClinicalReportExporter.collect_exportable_ui_state(
            {
                "_zr_u_last_scope_sig": ("synced", "full", (("Left", False),)),
                "zr_u_thr_src_mode": "Custom Reference",
                "zr_u_up_Left": 777.0,
            }
        )
        self.assertNotIn("_zr_u_last_scope_sig", exported_ui)
        self.assertIn("zr_u_thr_src_mode", exported_ui)

        def _legacy_snap_app(tl_in):
            import streamlit as _st
            from view import DataView as DV

            if "_seeded" not in _st.session_state:
                _st.session_state["_seeded"] = True
                _st.session_state["_leg_last_scope_sig"] = ("old_shape", 123)
                _st.session_state["leg_thr_src_mode"] = "Custom (a.u.)"
                _st.session_state["leg_up_Left"] = 777.0
                _st.session_state["leg_lo_Left"] = 333.0
            DV().display_adbs_threshold_residency_panel(tl_in, key="leg")

        at_leg = AppTest.from_function(
            _legacy_snap_app, args=(tl_day_night,)
        ).run(timeout=30)
        self.assertEqual(len(at_leg.exception), 0)
        self.assertEqual(
            at_leg.session_state["leg_thr_src_mode"], "Custom Reference"
        )
        self.assertEqual(float(at_leg.session_state["leg_up_Left"]), 777.0)

        # 5b. Multi-visit isolated <4-bin open-loop cDBS episode (Episode 1
        #     LFP=[100,110,120], Episode 2 hardware=[450,850]):
        #     - Default "Not Configured" shows Episode 1's true 24h quartiles
        #       (105/110/115, IQR 10.0), NEVER Episode 2's 450/850!
        #     - Switching to Custom Reference seeds from Episode 1's P25/P75
        #       and setting Upper=0.0 shows "Thresholds Not Configured" (NEVER
        #       leaking Episode 2's hardware thresholds!)
        mv_short_tl = [
            {
                "Hemisphere": "Left",
                "DateTime": [
                    "2025-05-01T10:00:00Z",
                    "2025-05-01T10:10:00Z",
                    "2025-05-01T10:20:00Z",
                    "2025-06-01T10:00:00Z",
                    "2025-06-01T10:10:00Z",
                    "2025-06-01T10:20:00Z",
                    "2025-06-01T10:30:00Z",
                ],
                "LFP": [100.0, 110.0, 120.0, 500.0, 600.0, 700.0, 800.0],
                "Amplitude": [1.5] * 3 + [2.2] * 4,
                "UpperLfpThresholdSequence": [None] * 3 + [850.0] * 4,
                "LowerLfpThresholdSequence": [None] * 3 + [450.0] * 4,
                "AdaptiveModeSequence": [False] * 3
                + ["DUAL_THRESHOLD_DIRECT"] * 4,
            }
        ]

        def _mv_ep1_app(tl_in):
            from view import DataView as DV

            DV().display_adbs_threshold_residency_panel(
                tl_in,
                x_range=("2025-05-01T00:00:00Z", "2025-05-02T00:00:00Z"),
                key="mv1",
            )

        at_mv1 = AppTest.from_function(_mv_ep1_app, args=(mv_short_tl,)).run(
            timeout=30
        )
        self.assertEqual(len(at_mv1.exception), 0)
        md_mv1 = "\n".join(m.value for m in at_mv1.markdown)
        self.assertIn("105.0 a.u.", md_mv1)
        self.assertIn("110.0 a.u.", md_mv1)
        self.assertIn("115.0 a.u.", md_mv1)
        self.assertIn("24h IQR: 10.0 a.u.", md_mv1)
        self.assertNotIn("450.0 a.u.", md_mv1)
        self.assertNotIn("850.0 a.u.", md_mv1)

        at_mv1.button_group(key="mv1_thr_src_mode").select(
            "Custom Reference"
        ).run(timeout=30)
        self.assertEqual(float(at_mv1.session_state["mv1_up_Left"]), 115.0)
        self.assertEqual(float(at_mv1.session_state["mv1_lo_Left"]), 105.0)
        at_mv1.number_input(key="mv1_up_Left").set_value(0.0).run(timeout=30)
        self.assertEqual(len(at_mv1.exception), 0)
        md_mv1_z = "\n".join(m.value for m in at_mv1.markdown)
        self.assertIn("Thresholds Not Configured", md_mv1_z)
        self.assertNotIn("450.0", md_mv1_z)
        self.assertNotIn("850.0", md_mv1_z)

        # 5c. Active Hardware IPG with Custom Reference Upper=0.0 shows explicit
        #     fallback notice; malformed None/str/negative up_k/lo_k never crash
        def _hw_zero_and_malformed_app(tl_in):
            import streamlit as _st
            from view import DataView as DV

            if "_seeded_bad" not in _st.session_state:
                _st.session_state["_seeded_bad"] = True
                _st.session_state["hwm_thr_src_mode"] = "Custom Reference"
                _st.session_state["hwm_up_Left"] = None
                _st.session_state["hwm_lo_Left"] = -15.0
                _st.session_state["hwm_up_Right"] = "bad"
                _st.session_state["hwm_lo_Right"] = -5.0
            DV().display_adbs_threshold_residency_panel(tl_in, key="hwm")

        at_hwm = AppTest.from_function(
            _hw_zero_and_malformed_app, args=(unilat_tl,)
        ).run(timeout=30)
        self.assertEqual(len(at_hwm.exception), 0)
        at_hwm.number_input(key="hwm_up_Left").set_value(0.0).run(timeout=30)
        self.assertEqual(len(at_hwm.exception), 0)
        caps_hwm = "\n".join(c.value for c in at_hwm.caption)
        self.assertIn("Upper Reference is 0.0 a.u.", caps_hwm)

        # 5c-bis. Staged unilateral-to-bilateral aDBS: isolating Episode 1
        # (Left=aDBS 1000/600, Right=Open-Loop cDBS; Ep2 adds Right aDBS
        # 1200/700) under "Hardware IPG" MUST render Right as "Thresholds Not
        # Configured" (NEVER projecting future Ep2 1200/700 onto Right!)
        staged_u2b_tl = [
            {
                "Hemisphere": "Left",
                "DateTime": [f"2025-05-01T{h:02d}:00:00Z" for h in range(8, 16)]
                + [f"2025-06-01T{h:02d}:00:00Z" for h in range(8, 16)],
                "LFP": [700.0 + 20.0 * k for k in range(16)],
                "Amplitude": [2.2] * 16,
                "UpperLfpThresholdSequence": [1000.0] * 8 + [1100.0] * 8,
                "LowerLfpThresholdSequence": [600.0] * 8 + [650.0] * 8,
                "AdaptiveModeSequence": ["DUAL_THRESHOLD_DIRECT"] * 16,
            },
            {
                "Hemisphere": "Right",
                "DateTime": [f"2025-05-01T{h:02d}:00:00Z" for h in range(8, 16)]
                + [f"2025-06-01T{h:02d}:00:00Z" for h in range(8, 16)],
                "LFP": [200.0 + 15.0 * k for k in range(8)]
                + [800.0 + 20.0 * k for k in range(8)],
                "Amplitude": [1.8] * 8 + [2.4] * 8,
                "UpperLfpThresholdSequence": [None] * 8 + [1200.0] * 8,
                "LowerLfpThresholdSequence": [None] * 8 + [700.0] * 8,
                "AdaptiveModeSequence": [False] * 8
                + ["DUAL_THRESHOLD_DIRECT"] * 8,
            },
        ]

        def _staged_u2b_app(tl_in):
            from view import DataView as DV

            DV().display_adbs_threshold_residency_panel(
                tl_in,
                x_range=("2025-05-01T00:00:00Z", "2025-05-02T00:00:00Z"),
                key="u2b",
            )

        at_u2b = AppTest.from_function(
            _staged_u2b_app, args=(staged_u2b_tl,)
        ).run(timeout=30)
        self.assertEqual(len(at_u2b.exception), 0)
        md_u2b = "\n".join(m.value for m in at_u2b.markdown)
        self.assertIn("Observed Closed-Loop aDBS", md_u2b)
        self.assertIn("Thresholds Not Configured", md_u2b)
        self.assertNotIn("1200.0", md_u2b)
        self.assertNotIn("Open-Loop Reference Overlay", md_u2b)
        # Legacy mismatched-length UpperLfpThresholdY/LowerLfpThresholdY fallback
        legacy_refs = DataView._extract_patient_hardware_thresholds(
            [
                {
                    "Hemisphere": "Left",
                    "UpperLfpThresholdY": [900.0, 1000.0],
                    "LowerLfpThresholdY": [550.0],
                }
            ]
        )
        self.assertEqual(legacy_refs["Left"], {"upper": 1000.0, "lower": 550.0})

        # Malformed window-selector session_state (unhashable list & corrupt
        # custom_ts_idx) never crash the residency panel
        def _mal_win_state_app(tl_in):
            import streamlit as _st
            from view import DataView as DV

            if "_seeded_mw" not in _st.session_state:
                _st.session_state["_seeded_mw"] = True
                _st.session_state["mw_analysis_win_mode"] = ["custom"]
                _st.session_state["mw_win_scope_cat"] = "custom"
                _st.session_state["mw_custom_ts_idx"] = ("bad", "data")
            DV().display_adbs_threshold_residency_panel(tl_in, key="mw")

        at_mw = AppTest.from_function(
            _mal_win_state_app, args=(staged_u2b_tl,)
        ).run(timeout=30)
        self.assertEqual(len(at_mw.exception), 0)
        at_mw.button_group(key="mw_win_scope_cat").select("custom").run(
            timeout=30
        )
        self.assertEqual(len(at_mw.exception), 0)

        # JSON-snapshot list-typed valid bounds [1, 5] and explicit None under
        # _custom_ts_idx / _wake_hour / _bedtime_hour never crash widgets
        for seed_idx in ([1, 5], None):

            def _json_list_none_app(tl_in, idx_val):
                import streamlit as _st
                from view import DataView as DV

                if "_seeded_jl" not in _st.session_state:
                    _st.session_state["_seeded_jl"] = True
                    _st.session_state["jl_win_scope_cat"] = "custom"
                    _st.session_state["jl_analysis_win_mode"] = "custom"
                    _st.session_state["jl_custom_ts_idx"] = idx_val
                    _st.session_state["jl_wake_hour"] = None
                    _st.session_state["jl_bedtime_hour"] = None
                DV().display_adbs_threshold_residency_panel(tl_in, key="jl")

            at_jl = AppTest.from_function(
                _json_list_none_app, args=(staged_u2b_tl, seed_idx)
            ).run(timeout=30)
            self.assertEqual(len(at_jl.exception), 0)
            self.assertIsInstance(
                at_jl.session_state["jl_custom_ts_idx"], tuple
            )
            if seed_idx == [1, 5]:
                self.assertEqual(
                    at_jl.session_state["jl_custom_ts_idx"], (1, 5)
                )

        # 5d. Cross-patient eviction & snapshot hydration safety for residency
        #     keys (_last_scope_sig, _thr_src_mode, _up_*, _lo_*)
        from core.session_store import (
            SessionStateStore,
            is_patient_scoped_ui_state_key,
        )

        res_keys = (
            "_lfp_adbs_res_last_scope_sig",
            "lfp_adbs_res_thr_src_mode",
            "lfp_adbs_res_up_Left",
            "lfp_adbs_res_up_Right",
            "lfp_adbs_res_lo_Left",
            "lfp_adbs_res_lo_Right",
            "lfp_adbs_res_analysis_win_mode",
            "lfp_adbs_res_win_scope_cat",
            "lfp_adbs_res_win_episode_sel",
            "lfp_adbs_res_win_bout_sel",
            "lfp_adbs_res_custom_ts_idx",
            "_lfp_adbs_res_last_win_mode",
            "_lfp_adbs_res_was_cmp",
            "_lfp_adbs_res_last_cmp_target",
        )
        fake_state: dict = {k: "val" for k in res_keys}
        fake_state["colorblind_safe_palette_toggle"] = True
        for rk in res_keys:
            self.assertTrue(is_patient_scoped_ui_state_key(rk))
        SessionStateStore(fake_state).evict_heavy_pipeline_caches()
        for rk in res_keys:
            self.assertNotIn(rk, fake_state)
        self.assertTrue(fake_state["colorblind_safe_palette_toggle"])

        # 6. Verify DE & ZH translations exist for all new Reference Overlay labels
        for key_str in (
            "Custom Reference",
            "Custom Reference Cutoffs (Historical Count)",
            "Baseline Awake Quartiles (P25 / P75 — Unconfigured cDBS)",
            "Static Reference Overlay",
            "Multi-Epoch Reference Overlay",
            "Mixed cDBS + aDBS Overlay",
            "Open-Loop Reference Overlay",
            "Between Bounds",
            "Awake P25",
            "Awake P75",
            "Nocturnal P25",
            "Nocturnal Median (P50)",
            "Nocturnal P75",
            "24h P25",
            "24h Median (P50)",
            "24h P75",
            "Nocturnal IQR: 50.0 a.u.",
            "24h IQR: 50.0 a.u.",
            "Left Upper Reference (a.u.)",
            "Left Lower Reference (a.u.)",
            (
                "Upper Reference is 0.0 a.u. — displaying active IPG "
                "hardware thresholds for that hemisphere (enter > 0 a.u. "
                "for a custom reference cutoff)."
            ),
            "Flat / minimal variation (Δ 0.00 mA)",
            "Awake mA Distribution",
            "Mid",
            "24h: Imin 10.0% · Mid 20.0% · Imax 70.0%",
            (
                "Summarizes delivered stimulation current (mA) across "
                "10-minute timeline bins against the programmed "
                "Imin–Imax window when configured."
            ),
            (
                "Average daytime stimulation current across awake bins. "
                "Awake range 2.50–4.00 mA (P25 3.10 · Med 3.80 · P75 4.00 mA)."
            ),
            (
                "Average daytime stimulation current across 10-minute "
                "awake bins (with 24h reference below)."
            ),
            (
                "Density of daytime 10-min mean mA from Imin (left) to "
                "Imax (right); dashed vertical line marks median. Imin / "
                "Imax count bins within tolerance τ = max(0.05 mA, 5% of "
                "span) of either rail; Mid is the remaining interior "
                "share between rails (10-min averages may include rapid "
                "transient swings)."
            ),
            (
                "Observed min–max daytime stimulation current across "
                "10-minute awake bins (no hardware Imin / Imax bounds "
                "configured)."
            ),
            (
                "Percent change in mean stimulation current from awake to "
                "sleep window: 100 × (Night − Awake) / Awake. Negative values "
                "indicate lower nocturnal output."
            ),
            (
                "No daytime awake samples (08:00–22:00) in selected window "
                "— daytime summary is unavailable (nocturnal bins only)."
            ),
            (
                "High 10-min hold-zone occupancy (90.0%) with active "
                "sub-minute mA modulation (awake span 0.80 mA)."
            ),
        ):
            for lg in ("de", "zh"):
                self.assertNotEqual(
                    tr_text(key_str, lang=lg),
                    key_str,
                    f"Untranslated {lg}: {key_str}",
                )
        # ZH Stimulation Output Coupling must be regime-neutral (never hardcode
        # '闭环' / Closed-Loop inside Open-Loop cDBS cards!)
        self.assertNotIn(
            "闭环", tr_text("Stimulation Output Coupling (mA)", lang="zh")
        )

    def test_d348_shape_legendgroup_and_residency_micro_kde_qhelp_contracts(
        self,
    ) -> None:
        """Verify Plotly shape legendgroups, O(N) micro-KDE, and ? tooltips."""
        import math
        from view import DataView as _DV

        # 1. Timeline Plotly native layout.Shape legendgroup binding:
        #    both subplot & single-hemisphere modes + collapsed gaps.
        dts = [f"2026-02-01T{h:02d}:00:00Z" for h in range(8, 14)] + [
            f"2026-02-05T{h:02d}:00:00Z" for h in range(8, 14)
        ]
        n = len(dts)
        tl_adbs_gap = [
            {
                "Hemisphere": "Left",
                "DateTime": dts,
                "LFP": [600.0 + 30.0 * i for i in range(n)],
                "Amplitude": [2.5, 2.7, 3.2, 3.8, 4.0, 4.0] * 2,
                "UpperLfpThresholdSequence": [800.0] * n,
                "LowerLfpThresholdSequence": [400.0] * n,
                "UpperAmpLimitSequence": [4.0] * n,
                "LowerAmpLimitSequence": [2.5] * n,
                "AdaptiveModeSequence": ["DUAL_THRESHOLD_DIRECT"] * n,
                "adaptive_stamp": [
                    {"adaptive": True, "start": dts[0], "end": dts[5]},
                    {"adaptive": True, "start": dts[6], "end": dts[-1]},
                ],
                "MonitorFrequencySequence": [16.6] * 6 + [18.5] * 6,
            }
        ]
        dv = _DV()
        for use_sp in (True, False):
            fig = dv.display_lfp_trend_logs(
                tl_adbs_gap,
                use_subplots=use_sp,
                collapse_gaps=True,
                show_legend=True,
                chart_key=f"test_d348_shape_lg_{use_sp}",
                render_chart=False,
            )
            self.assertIsNotNone(fig)
            adbs_traces = [tr for tr in fig.data if tr.name == "Adaptive DBS"]
            self.assertEqual(len(adbs_traces), 1)
            self.assertEqual(adbs_traces[0].legendgroup, "adbs_bg")
            self.assertTrue(adbs_traces[0].showlegend)

            adbs_shapes = [
                sh
                for sh in (fig.layout.shapes or [])
                if sh.legendgroup == "adbs_bg"
            ]
            self.assertGreaterEqual(len(adbs_shapes), 2 if use_sp else 1)
            for sh in adbs_shapes:
                self.assertEqual(sh.type, "rect")
                self.assertFalse(sh.showlegend)

            gap_traces = [
                tr for tr in fig.data if tr.name == "Unrecorded Interval"
            ]
            self.assertEqual(len(gap_traces), 1)
            self.assertEqual(gap_traces[0].legendgroup, "unrecorded_gap")
            gap_shapes = [
                sh
                for sh in (fig.layout.shapes or [])
                if sh.legendgroup == "unrecorded_gap"
            ]
            self.assertGreaterEqual(len(gap_shapes), 3)
            for sh in gap_shapes:
                self.assertFalse(sh.showlegend)

            # Sensing-frequency change divider lines remain ungrouped
            if use_sp:
                ungrp_lines = [
                    sh
                    for sh in (fig.layout.shapes or [])
                    if sh.type == "line" and not sh.legendgroup
                ]
                self.assertGreaterEqual(len(ungrp_lines), 1)

        # 2. DSP micro-KDE & quartile metrics on normal, reprogrammed,
        #    nocturnal-only, and open-loop datasets.
        res_ok = TimelineProcessor.compute_threshold_zone_residency(
            tl_adbs_gap, explicit_window=True
        )["hemispheres"]["Left"]
        ac_ok = res_ok["amp_coupling"]
        self.assertEqual(len(ac_ok["awake_kde_density"]), 25)
        self.assertTrue(
            all(
                math.isfinite(v) and 0.0 <= v <= 1.0
                for v in ac_ok["awake_kde_density"]
            )
        )
        self.assertAlmostEqual(max(ac_ok["awake_kde_density"]), 1.0, places=3)
        self.assertIsNotNone(ac_ok["awake_p25_ma"])
        self.assertIsNotNone(ac_ok["awake_p75_ma"])
        self.assertIsNotNone(ac_ok["kde_rail_frac"])
        self.assertIsNotNone(ac_ok["awake_norm_median"])
        self.assertIsNotNone(ac_ok["all_24h_pct_modulating"])

        # Reprogrammed limits normalize each sample to contemporaneous limits
        tl_reprog = [
            {
                "Hemisphere": "Left",
                "DateTime": dts,
                "LFP": [650.0] * n,
                "Amplitude": [3.5] * 6 + [4.0] * 6,
                "UpperLfpThresholdSequence": [800.0] * n,
                "LowerLfpThresholdSequence": [400.0] * n,
                "UpperAmpLimitSequence": [3.5] * 6 + [4.0] * 6,
                "LowerAmpLimitSequence": [2.0] * 6 + [2.5] * 6,
                "AdaptiveModeSequence": ["DUAL_THRESHOLD_DIRECT"] * n,
            }
        ]
        res_rep = TimelineProcessor.compute_threshold_zone_residency(
            tl_reprog, explicit_window=True
        )["hemispheres"]
        ac_rep = res_rep["Left"]["amp_coupling"]
        self.assertTrue(ac_rep["limits_reprogrammed"])
        self.assertEqual(ac_rep["awake_pct_at_imax"], 100.0)
        self.assertAlmostEqual(ac_rep["awake_norm_median"], 1.0, places=3)
        self.assertEqual(ac_rep["awake_kde_density"][-1], 1.0)
        html_rep = _DV._build_bilateral_residency_html(
            res_rep, colorblind_safe=False
        )
        self.assertIn("I<sub>min</sub>(t)", html_rep)
        self.assertIn("I<sub>max</sub>(t)", html_rep)
        self.assertIn("dbs-amp-kde-svg", html_rep)

        # 3. Direct unit checks for _build_amp_micro_kde_svg & _build_qhelp_badge
        self.assertEqual(_DV._build_amp_micro_kde_svg(None, 0.05, 0.5), "")
        self.assertEqual(_DV._build_amp_micro_kde_svg([0.5], 0.05, 0.5), "")
        self.assertEqual(
            _DV._build_amp_micro_kde_svg([float("nan"), 0.5], 0.05, 0.5), ""
        )
        svg_no_med = _DV._build_amp_micro_kde_svg(
            [0.2, 0.8, 1.0, 0.4], None, None, colorblind_safe=False
        )
        self.assertIn('class="dbs-amp-kde-svg"', svg_no_med)
        self.assertIn("#0F766E", svg_no_med)
        self.assertNotIn('stroke="#0F172A"', svg_no_med)
        svg_cvd = _DV._build_amp_micro_kde_svg(
            [0.1, 0.9, 1.0, 0.3], 0.1, 0.6, colorblind_safe=True
        )
        self.assertIn("#0072B2", svg_cvd)
        self.assertIn('stroke="#0F172A"', svg_cvd)
        self.assertIn('vector-effect="non-scaling-stroke"', svg_cvd)

        q_badge = _DV._build_qhelp_badge('Test "quote" <tag>', align="center")
        self.assertIn("dbs-qhelp--center", q_badge)
        self.assertIn('tabindex="0"', q_badge)
        self.assertIn("&quot;quote&quot;", q_badge)
        self.assertIn("&lt;tag&gt;", q_badge)
        q_bad_align = _DV._build_qhelp_badge("Fallback", align="injected")
        self.assertIn("dbs-qhelp--left", q_bad_align)
        self.assertNotIn("injected", q_bad_align)

        # 4. Option A Residency HTML: left-to-right Imin · Mid · Imax,
        #    ? hover badges, and no-awake 24h fallback.
        html_ok = _DV._build_bilateral_residency_html(
            {"Left": res_ok}, colorblind_safe=False
        )
        self.assertIn("Awake mA Distribution", html_ok)
        self.assertIn("dbs-amp-kde-svg", html_ok)
        self.assertIn("dbs-qhelp--hdr", html_ok)
        self.assertIn("dbs-qhelp--left", html_ok)
        self.assertIn("dbs-qhelp--center", html_ok)
        self.assertIn("dbs-qhelp--right", html_ok)
        self.assertLess(
            html_ok.index("dbs-amp-rail-dot--imin"),
            html_ok.index("dbs-amp-rail-dot--mid"),
        )
        self.assertLess(
            html_ok.index("dbs-amp-rail-dot--mid"),
            html_ok.index("dbs-amp-rail-dot--imax"),
        )
        self.assertNotIn("Imax / Imin Pinning", html_ok)

        # Nocturnal-only hardware-limits fallback shows 24h Imin · Mid · Imax
        tl_night_only = [
            {
                "Hemisphere": "Left",
                "DateTime": [f"2026-02-01T{h:02d}:00:00Z" for h in range(1, 6)],
                "LFP": [300.0] * 5,
                "Amplitude": [2.5, 2.5, 3.2, 4.0, 4.0],
                "UpperLfpThresholdSequence": [800.0] * 5,
                "LowerLfpThresholdSequence": [400.0] * 5,
                "UpperAmpLimitSequence": [4.0] * 5,
                "LowerAmpLimitSequence": [2.5] * 5,
                "AdaptiveModeSequence": ["DUAL_THRESHOLD_DIRECT"] * 5,
            }
        ]
        res_no = TimelineProcessor.compute_threshold_zone_residency(
            tl_night_only, explicit_window=True
        )["hemispheres"]
        self.assertEqual(
            res_no["Left"]["amp_coupling"]["awake_kde_density"], []
        )
        html_no = _DV._build_bilateral_residency_html(
            res_no, colorblind_safe=False
        )
        self.assertIn("24h: I<sub>min</sub>", html_no)
        self.assertIn("Mid", html_no)
        self.assertIn("I<sub>max</sub>", html_no)
        res_no_legacy = {
            "Left": {
                **res_no["Left"],
                "amp_coupling": {
                    k: v
                    for k, v in res_no["Left"]["amp_coupling"].items()
                    if k != "all_24h_pct_modulating"
                },
            }
        }
        html_no_leg = _DV._build_bilateral_residency_html(
            res_no_legacy, colorblind_safe=False
        )
        self.assertIn("24h: I<sub>min</sub>", html_no_leg)


if __name__ == "__main__":
    unittest.main()
