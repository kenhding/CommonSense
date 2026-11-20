"""Branch-saturation tests for clinical DSP timeline, monopolar, streaming."""

# pylint: disable=protected-access,too-many-lines,too-many-public-methods

import copy
from datetime import datetime, timezone
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from processor import DataProcessor as DBSDataProcessor


class TestTimelineBranchSaturation(unittest.TestCase):
    """Exhaustive branch saturation for TimelineProcessor clinical helpers."""

    def test_day_night_modulation_unhashable_timestamp_fallback(self):
        """Verify non-scalar timestamp items trigger safe NaT exception path."""
        res = DBSDataProcessor._compute_day_night_modulation(
            [["2025-01-01", "2025-01-02"], "2025-01-01T12:00:00Z"],
            [100.0, 120.0],
        )
        self.assertIsInstance(res, dict)
        self.assertEqual(res["day_n"], 1)
        self.assertEqual(res["night_n"], 0)

    def test_prepare_lfp_plot_data_edge_modes_and_group_history(self):
        """Cover SensingSetup modes, undated records, chunks, and history."""
        filtered = {
            "Left": {
                "2025-06-01": [
                    "not_a_dict",
                    {"DateTime": 12345, "LFP": 50.0},
                    {"DateTime": "", "LFP": 50.0},
                    {"DateTime": "bad_iso_str", "LFP": 50.0},
                    {"DateTime": "2025-06-01T10:00:00Z", "LFP": 100.0},
                    {"DateTime": "2025-06-01T10:10:00", "LFP": 110.0},
                    {"DateTime": "2025-06-01T12:00:00Z", "LFP": 120.0},
                ]
            },
            "Right": {
                "2025-06-01": [
                    {"DateTime": "", "LFP": 90.0},
                ]
            },
        }
        raw_json_modes = {
            "Groups": {
                "Initial": [
                    {
                        "GroupId": "GroupIdDef.GROUP_A",
                        "ActiveGroup": True,
                        "ProgramSettings": {
                            "SensingChannel": [
                                {
                                    "HemisphereLocation": (
                                        "HemisphereLocationDef.Left"
                                    ),
                                    "Channel": (
                                        "SensingElectrodeConfigDef."
                                        "ZERO_TWO_LEFT"
                                    ),
                                    "SensingSetup": {
                                        "FrequencyInHertz": 0,
                                        "AveragingDurationInMilliSeconds": 250,
                                    },
                                    "Mode": "",
                                    "AdaptiveTherapy": (
                                        "AdaptiveTherapyDef.ADAPTIVE"
                                    ),
                                    "AdaptiveTherapyStatus": "ENABLED",
                                    "UpperLfpThreshold": 150.0,
                                    "LowerLfpThreshold": None,
                                }
                            ]
                        },
                    },
                    {
                        "GroupId": "GroupIdDef.GROUP_B",
                        "ActiveGroup": False,
                        "ProgramSettings": {
                            "SensingChannel": [
                                {
                                    "HemisphereLocation": (
                                        "HemisphereLocationDef.Left"
                                    ),
                                    "Channel": "",
                                    "SensingSetup": {
                                        "FrequencyInHertz": "bad_float",
                                    },
                                    "Mode": "SINGLE_THRESHOLD_INVERSE",
                                    "AdaptiveTherapy": (
                                        "AdaptiveTherapyDef.ADAPTIVE"
                                    ),
                                    "AdaptiveTherapyStatus": "ENABLED",
                                    "UpperLfpThreshold": None,
                                    "LowerLfpThreshold": 60.0,
                                }
                            ]
                        },
                    },
                    {
                        "GroupId": "GroupIdDef.GROUP_C",
                        "ActiveGroup": False,
                        "ProgramSettings": {
                            "SensingChannel": [
                                {
                                    "HemisphereLocation": (
                                        "HemisphereLocationDef.Left"
                                    ),
                                    "Channel": "ZERO_TWO_LEFT",
                                    "SensingSetup": {"FrequencyInHertz": 18.55},
                                    "Mode": "SINGLE_THRESHOLD",
                                    "AdaptiveTherapy": (
                                        "AdaptiveTherapyDef.ADAPTIVE"
                                    ),
                                    "AdaptiveTherapyStatus": "ENABLED",
                                    "UpperLfpThreshold": 180.0,
                                    "LowerLfpThreshold": 80.0,
                                }
                            ]
                        },
                    },
                ],
                "Final": [],
            },
            "DiagnosticData": {
                "EventLogs": [
                    {
                        "ParameterTrendId": "ParameterTrendIdDef.ActiveGroup",
                        "DateTime": "2025-06-01T10:05:00Z",
                        "OldGroupId": "GroupIdDef.GROUP_A",
                        "NewGroupId": "GroupIdDef.GROUP_B",
                    },
                    {
                        "ParameterTrendId": "ParameterTrendIdDef.ActiveGroup",
                        "DateTime": "2025-06-01T11:00:00Z",
                        "NewGroupId": "GroupIdDef.GROUP_C",
                    },
                ]
            },
            "GroupHistory": [
                "bad_hist_entry",
                {"SessionDate": "2025-06-01T09:00:00Z", "Groups": "not_a_list"},
                {
                    "SessionDate": "2025-06-01T09:30:00Z",
                    "Groups": [
                        "not_a_dict",
                        {
                            "ActiveGroup": True,
                            "ProgramSettings": {
                                "SensingChannel": [
                                    "not_a_dict_sc",
                                    {
                                        "HemisphereLocation": (
                                            "HemisphereLocationDef.Right"
                                        ),
                                        "Channel": "",
                                        "SensingSetup": {
                                            "FrequencyInHertz": 21.48
                                        },
                                    },
                                ]
                            },
                        },
                    ],
                },
            ],
        }
        out = DBSDataProcessor.prepare_lfp_plot_data(
            filtered, raw_json=raw_json_modes
        )
        by_hemi = {d["Hemisphere"]: d for d in out}
        self.assertIn("Left", by_hemi)

        # GroupHistory fallback when Groups.Initial and Groups.Final are empty
        out_hist = DBSDataProcessor.prepare_lfp_plot_data(
            {"Right": {"2025-06-01": [{"DateTime": "", "LFP": 90.0}]}},
            raw_json={
                "Groups": {"Initial": [], "Final": []},
                "GroupHistory": raw_json_modes["GroupHistory"],
            },
        )
        by_hemi_hist = {d["Hemisphere"]: d for d in out_hist}
        self.assertEqual(by_hemi_hist["Right"]["MonitorFrequencyHz"], 21.48)

        # Fallback elif recs without raw_json: undated active_threshold + chunks
        undated_filtered = {
            "Left": {
                "2025-06-01": [
                    {"DateTime": "2025-06-01T10:00:00Z", "LFP": 95.0},
                    {"DateTime": "2025-06-01T10:10:00Z", "LFP": 98.0},
                ]
            },
            "Right": {
                "2025-06-01": [
                    {"DateTime": "2025-06-01T10:00:00Z", "LFP": 85.0},
                    {"DateTime": "2025-06-01T10:10:00Z", "LFP": 88.0},
                ]
            },
        }
        active_thr = [
            {
                "HemisphereLocation": "Left",
                "UpperLfpThreshold": None,
                "LowerLfpThreshold": 55.0,
            },
            {
                "HemisphereLocation": "Right",
                "UpperLfpThreshold": 125.0,
                "LowerLfpThreshold": None,
            },
        ]
        out_undated = DBSDataProcessor.prepare_lfp_plot_data(
            undated_filtered,
            active_threshold=active_thr,
            raw_json=None,
        )
        by_hemi_u = {d["Hemisphere"]: d for d in out_undated}
        self.assertTrue(len(by_hemi_u["Left"]["LowerLfpThresholdX"]) > 0)
        self.assertTrue(len(by_hemi_u["Right"]["UpperLfpThresholdX"]) > 0)

    def test_resolvers_epochs_and_snapshot_edge_branches(self):
        """Cover sensing epochs, adbs/group resolvers, and snapshot helpers."""
        hemi_data = {
            "Hemisphere": "Left",
            "DateTime": [
                datetime(2025, 6, 1, 10, 0),
                datetime(2025, 6, 1, 10, 10),
            ],
            "LFP": [100.0, 110.0],
            "SensingChannelSequence": ["0–2 Left", "0–2 Left"],
            "MonitorFrequencySequence": [-5.0, 0.0],
            "AdaptiveModeSequence": ["Dual", "Dual"],
            "UpperLfpThresholdSequence": [150.0, 150.0],
            "LowerLfpThresholdSequence": [70.0, 70.0],
        }
        ep = DBSDataProcessor.summarize_sensing_epochs(
            hemi_data, x_range=("not_a_date", "still_not_a_date")
        )
        self.assertEqual(len(ep), 1)

        # build_adbs_enable_resolver: unknown AdbsStatus + non-dict GroupHistory
        adbs_res = DBSDataProcessor.build_adbs_enable_resolver(
            {
                "EventLogs": [
                    {
                        "DateTime": "2025-06-01T10:00:00Z",
                        "AdbsEnable": {"AdbsStatus": "UNKNOWN_STATE"},
                    }
                ],
                "GroupHistory": [
                    None,
                    {"SessionDate": "2025-06-01T09:00:00Z", "Groups": []},
                ],
            }
        )
        self.assertIsNone(adbs_res(datetime(2025, 6, 1, 12, 0)))

        # build_active_group_resolver: ActiveGroup with empty GroupId + bad dt
        act_res = DBSDataProcessor.build_active_group_resolver(
            {
                "Groups": {
                    "Final": [{"ActiveGroup": True, "GroupId": ""}],
                    "Initial": [{"ActiveGroup": True, "GroupId": "GROUP_A"}],
                },
                "EventLogs": [
                    {"DateTime": "bad_dt", "ActiveGroup": "GROUP_B"},
                ],
            }
        )
        self.assertEqual(act_res(datetime(2025, 6, 1, 12, 0)), "GROUP_A")

        # build_group_node_resolver: u_thr <= l_thr, dict SensingChannel,
        # dict GroupHistory, and q_val == 2 preceded only by q_val == 2
        g_susp_bad_thr = {
            "GroupId": "GROUP_A",
            "ProgramSettings": {
                "SensingChannel": [
                    {
                        "HemisphereLocation": "Left",
                        "AdaptiveTherapy": "ADAPTIVE",
                        "AdaptiveTherapyStatus": "SUSPENDED",
                        "UpperLfpThreshold": 50.0,
                        "LowerLfpThreshold": 100.0,
                    }
                ]
            },
        }
        g_dict_sc = {
            "GroupId": "GROUP_A",
            "ProgramSettings": {
                "SensingChannel": {
                    "HemisphereLocation": "Left",
                    "AdaptiveTherapy": "ADAPTIVE",
                    "AdaptiveTherapyStatus": "ENABLED",
                    "UpperLfpThreshold": 150.0,
                    "LowerLfpThreshold": 80.0,
                }
            },
        }
        raw_gn = {
            "GroupHistory": {"bad": "not_a_list"},
            "Groups": {
                "Initial": [g_susp_bad_thr],
                "Final": [g_dict_sc],
            },
        }
        gn_res = DBSDataProcessor.build_group_node_resolver(
            raw_gn, "GROUP_A", "Left"
        )
        self.assertIsNotNone(gn_res(datetime(2025, 6, 1, 12, 0)))

        raw_gn_hist = {
            "GroupHistory": [
                {
                    "SessionDate": "2025-06-01T08:00:00Z",
                    "Groups": [g_susp_bad_thr],
                },
                {
                    "SessionDate": "2025-06-01T09:00:00Z",
                    "Groups": [g_susp_bad_thr],
                },
                {
                    "SessionDate": "2025-06-01T10:00:00Z",
                    "Groups": [
                        {
                            "GroupId": "GROUP_A",
                            "ProgramSettings": {
                                "SensingChannel": {
                                    "HemisphereLocation": "Left",
                                    "AdaptiveTherapy": "ADAPTIVE",
                                    "AdaptiveTherapyStatus": "DISABLED",
                                }
                            },
                        }
                    ],
                },
            ]
        }
        gn_res2 = DBSDataProcessor.build_group_node_resolver(
            raw_gn_hist, "GROUP_A", "Left"
        )
        self.assertIsNotNone(gn_res2(datetime(2025, 6, 1, 9, 30)))

        # get_adaptive_mode_for_hemi: SUSPENDED status
        mode_susp = DBSDataProcessor.get_adaptive_mode_for_hemi(
            g_susp_bad_thr, "Left"
        )
        self.assertEqual(mode_susp, "adaptive_suspended")

        # filter_frequency_snapshot & prepare_frequency_snapshot_plot_data
        snap_events = [
            {
                "DateTime": "2025-06-01T10:00:00Z",
                "EventID": 1,
                "EventName": "Check",
                "LfpFrequencySnapshotEvents": {
                    "HemisphereLocationDef.UnknownCenter": {
                        "FFTBinData": [1.0, 2.0],
                        "Frequency": [10.0, 20.0],
                    },
                    "HemisphereLocationDef.Left": {
                        "FFTBinData": [1.0, 2.0],
                        "Frequency": [10.0, 20.0],
                    },
                },
            }
        ]
        sel_df = pd.DataFrame(
            [{"Date Time": "2025-06-01T10:00:00Z", "Event ID": 1}]
        )
        f_snaps = DBSDataProcessor.filter_frequency_snapshot(
            snap_events, sel_df
        )
        self.assertEqual(len(f_snaps), 1)
        p_snaps_missing_fft = (
            DBSDataProcessor.prepare_frequency_snapshot_plot_data(
                {
                    "2025-06-01T10:00:00Z|1|Check": {
                        "Left": {"Frequency": [10.0, 20.0]},
                        "Right": {},
                    }
                }
            )
        )
        self.assertEqual(len(p_snaps_missing_fft), 0)

    def test_timeline_normalization_intervals_and_bouts_edges(self):
        """Cover _normalize_timeline_hemi_series, interval bounds, and bouts."""
        # Series-list input with non-dict h_dict, invalid hemi, and empty
        # DateTime
        norm_d = DBSDataProcessor._normalize_timeline_hemi_series(
            [
                {
                    "Hemisphere": "Center",
                    "DateTime": [datetime(2025, 6, 1)],
                    "LFP": [1.0],
                },
                "not_a_dict",
                {"Hemisphere": "Right", "DateTime": [], "LFP": []},
            ],
            x_range=("bad_start", "bad_end"),
        )
        self.assertEqual(norm_d, {})

        # Flat list input with non-dict row, missing DateTime, and unknown
        # Hemisphere
        norm_list_empty = DBSDataProcessor._normalize_timeline_hemi_series(
            ["not_a_dict"]
        )
        self.assertEqual(norm_list_empty, {})

        norm_list_no_dt = DBSDataProcessor._normalize_timeline_hemi_series(
            [{"Hemisphere": "Left", "LFP": 10.0}]
        )
        self.assertEqual(norm_list_no_dt, {})

        norm_list_unknown_hemi = (
            DBSDataProcessor._normalize_timeline_hemi_series(
                [
                    {
                        "DateTime": "2025-06-01T10:00:00Z",
                        "Hemisphere": "Center",
                        "LFP": 10.0,
                    }
                ]
            )
        )
        self.assertEqual(norm_list_unknown_hemi, {})

        # _parse_naive_utc_bounds & _filter_df_by_intervals
        bounds = DBSDataProcessor._parse_naive_utc_bounds(
            [
                "short",
                ("bad_dt", "2025-06-01T10:00:00Z"),
                ("2025-06-01T12:00:00Z", "2025-06-01T10:00:00Z"),
            ]
        )
        self.assertEqual(bounds, [])
        df_dummy = pd.DataFrame(
            {"_dt": pd.to_datetime(["2025-06-01T11:00:00"])}
        )
        unchanged = DBSDataProcessor._filter_df_by_intervals(df_dummy, [])
        self.assertEqual(len(unchanged), 1)

        # extract_adaptive_therapy_bouts edges
        self.assertEqual(
            DBSDataProcessor.extract_adaptive_therapy_bouts([]), []
        )
        bouts = DBSDataProcessor.extract_adaptive_therapy_bouts(
            [
                "not_a_dict",
                {
                    "Hemisphere": "Right",
                    "adaptive_stamp": [
                        {
                            "start": "bad_start",
                            "end": "2025-06-01T10:00:00Z",
                            "adaptive": True,
                        },
                        {
                            "start": "2025-06-01T10:00:00Z",
                            "end": "2025-06-01T11:00:00Z",
                            "adaptive": True,
                        },
                    ],
                },
            ],
            x_range=("bad_x0", "bad_x1"),
        )
        self.assertEqual(len(bouts), 1)

    def test_residency_actigraphy_event_response_and_proposal_edges(self):
        """Cover residency regimes, actigraphy, peri-event LFP, and proposal."""
        r_empty = DBSDataProcessor.compute_threshold_zone_residency([])
        self.assertEqual(r_empty["hemispheres"], {})

        base_dts = [
            datetime(2025, 6, 1, 10, 0),
            datetime(2025, 6, 1, 10, 10),
            datetime(2025, 6, 1, 10, 20),
            datetime(2025, 6, 1, 10, 30),
        ]
        r_skipped = DBSDataProcessor.compute_threshold_zone_residency(
            [
                {
                    "Hemisphere": "Left",
                    "DateTime": base_dts,
                    "LFP": [np.nan, np.nan, np.nan, np.nan],
                },
                {
                    "Hemisphere": "Right",
                    "DateTime": [datetime(2025, 6, 1, 10, 0)],
                    "LFP": [100.0],
                },
            ]
        )
        self.assertEqual(r_skipped["hemispheres"], {})

        r_excl = DBSDataProcessor.compute_threshold_zone_residency(
            [
                {
                    "Hemisphere": "Left",
                    "DateTime": base_dts,
                    "LFP": [100.0, 110.0, 120.0, 130.0],
                }
            ],
            allowed_intervals=[
                ("2025-07-01T00:00:00Z", "2025-07-02T00:00:00Z")
            ],
        )
        self.assertEqual(r_excl["hemispheres"], {})

        # Explicit zoom window inheriting hardware thresholds from full history
        full_dts = [
            datetime(2025, 6, 1, 8, 0),
            datetime(2025, 6, 1, 10, 0),
            datetime(2025, 6, 1, 10, 10),
            datetime(2025, 6, 1, 10, 20),
            datetime(2025, 6, 1, 10, 30),
        ]
        zoom_plot = [
            {
                "Hemisphere": "Left",
                "DateTime": full_dts,
                "LFP": [100.0, 20.0, 25.0, 22.0, 24.0],
                "UpperLfpThresholdSequence": [120.0, None, None, None, None],
                "LowerLfpThresholdSequence": [80.0, None, None, None, None],
            },
            {
                "Hemisphere": "Right",
                "DateTime": full_dts,
                "LFP": [100.0, 20.0, 25.0, 22.0, 24.0],
                "UpperLfpThresholdSequence": [None, None, None, None, None],
                "LowerLfpThresholdSequence": [None, None, None, None, None],
                "MonitorFrequencySequence": [15.0, 15.0, 15.0, 15.0, 22.0],
            },
        ]
        r_zoom = DBSDataProcessor.compute_threshold_zone_residency(
            zoom_plot,
            x_range=("2025-06-01T09:30:00Z", "2025-06-01T11:00:00Z"),
            explicit_window=True,
            custom_thresholds={
                "Left": {"upper": "not_a_float", "lower": 75.0},
            },
        )
        self.assertIn("Left", r_zoom["hemispheres"])

        # Simulated mon_hz_seq change with <4 samples at latest Hz
        r_mon_few = DBSDataProcessor.compute_threshold_zone_residency(
            [
                {
                    "Hemisphere": "Right",
                    "DateTime": full_dts,
                    "LFP": [100.0, 20.0, 25.0, 22.0, 24.0],
                    "MonitorFrequencySequence": [15.0, 15.0, 15.0, 15.0, 22.0],
                }
            ]
        )
        self.assertIn("Right", r_mon_few["hemispheres"])

        # Paired u_col / l_col preservation (unpaired lower at u=None ignored)
        # + non-finite l_col + >50% below across closed_loop_adbs
        r_regimes = DBSDataProcessor.compute_threshold_zone_residency(
            [
                {
                    "Hemisphere": "Left",
                    "DateTime": base_dts,
                    "LFP": [10.0, 12.0, 15.0, 14.0],
                    "UpperLfpThresholdSequence": [100.0, None, 100.0, None],
                    "LowerLfpThresholdSequence": [None, 60.0, None, 60.0],
                    "adaptive_stamp": [
                        {
                            "start": base_dts[0],
                            "end": base_dts[-1],
                            "adaptive": True,
                        }
                    ],
                },
                {
                    "Hemisphere": "Right",
                    "DateTime": base_dts,
                    "LFP": [10.0, 12.0, 15.0, 14.0],
                    "UpperLfpThresholdSequence": [100.0, 100.0, 150.0, 150.0],
                    "LowerLfpThresholdSequence": [None, None, None, None],
                    "adaptive_stamp": [
                        {
                            "start": base_dts[0],
                            "end": base_dts[-1],
                            "adaptive": True,
                        }
                    ],
                },
            ]
        )
        self.assertIn("Left", r_regimes["hemispheres"])
        self.assertAlmostEqual(
            r_regimes["hemispheres"]["Left"]["lower_threshold"], 65.0, places=2
        )
        self.assertIn("Right", r_regimes["hemispheres"])

        # closed_loop_adbs (>50% below) + simulated_custom_on_adbs (>50% below)
        # + mixed_cdbs_adbs with custom thresholds
        r_closed_low = DBSDataProcessor.compute_threshold_zone_residency(
            [
                {
                    "Hemisphere": "Left",
                    "DateTime": base_dts,
                    "LFP": [10.0, 12.0, 15.0, 14.0],
                    "UpperLfpThresholdSequence": [100.0, 100.0, 100.0, 100.0],
                    "LowerLfpThresholdSequence": [60.0, 60.0, 60.0, 60.0],
                    "adaptive_stamp": [
                        {
                            "start": base_dts[0],
                            "end": base_dts[-1],
                            "adaptive": True,
                        }
                    ],
                }
            ]
        )
        self.assertIn("Left", r_closed_low["hemispheres"])

        r_custom_adbs = DBSDataProcessor.compute_threshold_zone_residency(
            [
                {
                    "Hemisphere": "Left",
                    "DateTime": base_dts,
                    "LFP": [10.0, 12.0, 15.0, 14.0],
                    "UpperLfpThresholdSequence": [100.0, 100.0, 100.0, 100.0],
                    "LowerLfpThresholdSequence": [60.0, 60.0, 60.0, 60.0],
                    "adaptive_stamp": [
                        {
                            "start": base_dts[0],
                            "end": base_dts[-1],
                            "adaptive": True,
                        }
                    ],
                },
                {
                    "Hemisphere": "Right",
                    "DateTime": base_dts,
                    "LFP": [10.0, 12.0, 15.0, 14.0],
                    "UpperLfpThresholdSequence": [100.0, 100.0, None, None],
                    "LowerLfpThresholdSequence": [60.0, 60.0, None, None],
                    "adaptive_stamp": [
                        {
                            "start": base_dts[0],
                            "end": base_dts[1],
                            "adaptive": True,
                        },
                        {
                            "start": base_dts[2],
                            "end": base_dts[3],
                            "adaptive": False,
                        },
                    ],
                },
            ],
            custom_thresholds={
                "Left": {"upper": 120.0, "lower": 80.0},
                "Right": {"upper": 120.0, "lower": 80.0},
            },
        )
        self.assertIn("Right", r_custom_adbs["hemispheres"])

        # prepare_circadian_actigraphy_heatmap: allowed_dates excluding all data
        hm = DBSDataProcessor.prepare_circadian_actigraphy_heatmap(
            [
                {
                    "Hemisphere": "Left",
                    "DateTime": base_dts,
                    "LFP": [100.0, 110.0, 120.0, 130.0],
                }
            ],
            allowed_dates={"2099-01-01"},
        )
        self.assertFalse(hm.get("has_data", False))

        # compute_event_triggered_lfp_response edges
        ev_valid = pd.DataFrame(
            [{"DateTime": "2025-06-01T10:15:00Z", "EventName": "Symptom Check"}]
        )
        self.assertFalse(
            DBSDataProcessor.compute_event_triggered_lfp_response(
                ["not_a_dict"], ev_valid
            )["has_events"]
        )
        self.assertFalse(
            DBSDataProcessor.compute_event_triggered_lfp_response(
                [
                    {
                        "Hemisphere": "Left",
                        "DateTime": base_dts,
                        "LFP": [1.0, 2.0, 3.0, 4.0],
                    }
                ],
                pd.DataFrame([{"WrongCol": 1}]),
            )["has_events"]
        )
        self.assertFalse(
            DBSDataProcessor.compute_event_triggered_lfp_response(
                [
                    {
                        "Hemisphere": "Left",
                        "DateTime": base_dts,
                        "LFP": [1.0, 2.0, 3.0, 4.0],
                    }
                ],
                ev_valid,
                x_range=("2025-07-01T00:00:00Z", "2025-07-02T00:00:00Z"),
            )["has_events"]
        )
        # x_range raising ValueError/TypeError, no EventName col, <3 finite LFP,
        # very small baseline LFP (1e-13 > 0), and sample outside window bins
        ev_no_name = pd.DataFrame([{"DateTime": "2025-06-01T10:15:00Z"}])
        ev_resp_no_name = DBSDataProcessor.compute_event_triggered_lfp_response(
            [
                {
                    "Hemisphere": "Left",
                    "DateTime": [
                        datetime(2025, 6, 1, 10, 0),
                        datetime(2025, 6, 1, 10, 10),
                        datetime(2025, 6, 1, 10, 20),
                        datetime(2025, 6, 1, 10, 44, 59),
                    ],
                    "LFP": [1e-13, 1e-13, 1e-13, 1e-13],
                },
                {
                    "Hemisphere": "Right",
                    "DateTime": [
                        datetime(2025, 6, 1, 10, 0),
                        datetime(2025, 6, 1, 10, 10),
                    ],
                    "LFP": [10.0, 12.0],
                },
            ],
            ev_no_name,
            window_min=(-30.0, 30.0),
            bin_min=15.0,
            x_range=("not_a_date", "still_not_a_date"),
        )
        self.assertFalse(ev_resp_no_name["has_events"])

        # Non-medication EventName fallback when event_filter=None
        # + sample in pre_window_min outside narrow window_min (b_near not in
        # bin_raw)
        ev_resp_non_med = DBSDataProcessor.compute_event_triggered_lfp_response(
            [
                {
                    "Hemisphere": "Left",
                    "DateTime": [
                        datetime(2025, 6, 1, 9, 50),
                        datetime(2025, 6, 1, 10, 10),
                        datetime(2025, 6, 1, 10, 20),
                        datetime(2025, 6, 1, 10, 40),
                    ],
                    "LFP": [100.0, 105.0, 95.0, 90.0],
                }
            ],
            ev_valid,
            window_min=(-10.0, 10.0),
            bin_min=10.0,
            pre_window_min=(-30.0, -20.0),
            post_window_min=(20.0, 30.0),
            event_filter=None,
        )
        self.assertTrue(ev_resp_non_med["has_events"])

        # parse_medication_schedule_hours with leading/trailing comma delimiter
        hrs = DBSDataProcessor.parse_medication_schedule_hours(",07:30, 12:00,")
        self.assertEqual([h["hour_float"] for h in hrs], [7.5, 12.0])

        # compute_adbs_threshold_proposal edges
        prop_excl = DBSDataProcessor.compute_adbs_threshold_proposal(
            [
                {
                    "Hemisphere": "Left",
                    "DateTime": base_dts,
                    "LFP": [100.0, 110.0, 120.0, 130.0],
                }
            ],
            allowed_intervals=[
                ("2025-07-01T00:00:00Z", "2025-07-02T00:00:00Z")
            ],
        )
        self.assertFalse(prop_excl["has_proposals"])

        prop_mon = DBSDataProcessor.compute_adbs_threshold_proposal(
            [
                {
                    "Hemisphere": "Left",
                    "DateTime": base_dts,
                    "LFP": [100.0, 110.0, 120.0, 130.0],
                    "MonitorFrequencySequence": [16.0, 16.0, 16.0, 22.0],
                }
            ]
        )
        self.assertTrue(prop_mon["has_proposals"])

    def test_timeline_remaining_saturation_edges(self):
        """Cover remaining edge branches across TimelineProcessor."""
        # 1. _parse_comparable_ts: pd.Timestamp (tz-aware & naive), blank str,
        # mid-string 'Z', unparseable str, and non-str/non-dt int
        ts_aware = pd.Timestamp("2025-06-01T10:00:00Z")
        ts_naive = pd.Timestamp("2025-06-01T10:00:00")
        self.assertIsNotNone(DBSDataProcessor._parse_comparable_ts(ts_aware))
        self.assertIsNotNone(DBSDataProcessor._parse_comparable_ts(ts_naive))
        self.assertIsNone(DBSDataProcessor._parse_comparable_ts("   "))
        self.assertIsNone(
            DBSDataProcessor._parse_comparable_ts("2025-06-01T10:00:00Zbad")
        )
        self.assertIsNotNone(
            DBSDataProcessor._parse_comparable_ts("2025-06-01T10:00:00+00:00")
        )
        self.assertIsNone(DBSDataProcessor._parse_comparable_ts(12345))

        # 2. _compute_day_night_modulation: None dts_seq, bad float, <=0, bad_ts
        dn_none = DBSDataProcessor._compute_day_night_modulation(None, [1.0])
        self.assertEqual(dn_none["day_n"], 0)
        dn_edge = DBSDataProcessor._compute_day_night_modulation(
            [
                "2025-06-01T12:00:00Z",
                "2025-06-01T12:10:00Z",
                "bad_ts",
                "2025-06-01T12:20:00Z",
            ],
            ["bad_val", -5.0, 100.0, 120.0],
        )
        self.assertEqual(dn_edge["day_n"], 1)

        # 3. prepare_lfp_plot_data:
        # - mixed tz-aware/tz-naive including non-tuple row check & naive dt
        # - dated active_threshold without raw_json + single-point chunk
        # (len==1)
        # - GroupHistory bad FrequencyInHertz + empty GroupHistory list
        out_dated_thr = DBSDataProcessor.prepare_lfp_plot_data(
            {
                "Left": {
                    "2025-06-01": [
                        {"DateTime": "2025-06-01T10:00:00Z", "LFP": 95.0}
                    ]
                },
                "Right": {
                    "2025-06-01": [
                        {"DateTime": "2025-06-01T08:00:00Z", "LFP": 85.0}
                    ]
                },
            },
            active_threshold=[
                {
                    "HemisphereLocation": "Left",
                    "SessionDate": "2025-06-01T09:00:00Z",
                    "UpperLfpThreshold": 150.0,
                    "LowerLfpThreshold": None,
                },
                {
                    "HemisphereLocation": "Left",
                    "SessionDate": "2025-06-01T09:30:00Z",
                    "UpperLfpThreshold": 160.0,
                    "LowerLfpThreshold": None,
                },
                {
                    "HemisphereLocation": "Right",
                    "SessionDate": "2025-06-01T07:00:00Z",
                    "UpperLfpThreshold": None,
                    "LowerLfpThreshold": 70.0,
                },
            ],
            raw_json=None,
        )
        self.assertEqual(len(out_dated_thr), 2)

        out_dated_none = DBSDataProcessor.prepare_lfp_plot_data(
            {
                "Right": {
                    "2025-06-01": [
                        {"DateTime": "2025-06-01T08:00:00Z", "LFP": 85.0}
                    ]
                }
            },
            active_threshold=[
                {
                    "HemisphereLocation": "Right",
                    "SessionDate": "2025-06-01T09:00:00Z",
                    "UpperLfpThreshold": None,
                    "LowerLfpThreshold": None,
                }
            ],
            raw_json=None,
        )
        self.assertEqual(len(out_dated_none), 1)

        out_gh_bad_hz = DBSDataProcessor.prepare_lfp_plot_data(
            {"Left": {"2025-06-01": [{"DateTime": "", "LFP": 90.0}]}},
            raw_json={
                "Groups": {"Initial": [], "Final": []},
                "GroupHistory": [
                    {
                        "SessionDate": "2025-06-01T09:00:00Z",
                        "Groups": [
                            {
                                "ActiveGroup": False,
                                "ProgramSettings": {},
                            },
                            {
                                "ActiveGroup": True,
                                "ProgramSettings": {
                                    "SensingChannel": [
                                        {
                                            "HemisphereLocation": "Left",
                                            "Channel": "ZERO_TWO_LEFT",
                                            "SensingSetup": {
                                                "FrequencyInHertz": "bad_hz"
                                            },
                                        }
                                    ]
                                },
                            },
                        ],
                    }
                ],
            },
        )
        self.assertEqual(len(out_gh_bad_hz), 1)

        out_gh_empty = DBSDataProcessor.prepare_lfp_plot_data(
            {"Left": {"2025-06-01": [{"DateTime": "", "LFP": 90.0}]}},
            raw_json={
                "Groups": {"Initial": [], "Final": []},
                "GroupHistory": ["not_a_dict"],
            },
        )
        self.assertEqual(len(out_gh_empty), 1)

        # 4. summarize_sensing_epochs: non-dict, empty DateTime, bad LFP/NaN/dt,
        # bad MonitorFrequencySequence, and empty Channel with valid MonitorFreq
        self.assertEqual(DBSDataProcessor.summarize_sensing_epochs(None), [])
        self.assertEqual(
            DBSDataProcessor.summarize_sensing_epochs(
                {"Hemisphere": "Left", "DateTime": [], "LFP": []}
            ),
            [],
        )
        ep_edges = DBSDataProcessor.summarize_sensing_epochs(
            {
                "Hemisphere": "Left",
                "Channel": "",
                "MonitorFrequencyHz": 20.0,
                "DateTime": [
                    "bad_dt",
                    "2025-06-01T10:00:00Z",
                    "2025-06-01T10:10:00Z",
                    "2025-06-01T10:20:00Z",
                ],
                "LFP": [100.0, "bad_lfp", float("nan"), 110.0],
                "SensingChannelSequence": ["", "", "", ""],
                "MonitorFrequencySequence": [
                    "bad_hz",
                    "bad_hz",
                    "bad_hz",
                    "bad_hz",
                ],
            }
        )
        self.assertEqual(len(ep_edges), 1)

        # 5. _has_valid_adaptive_thresholds
        self.assertFalse(
            DBSDataProcessor._has_valid_adaptive_thresholds(None, "Left")
        )
        self.assertFalse(
            DBSDataProcessor._has_valid_adaptive_thresholds(
                {
                    "ProgramSettings": {
                        "SensingChannel": {
                            "HemisphereLocation": "Right",
                            "AdaptiveTherapyStatus": "ENABLED",
                        }
                    }
                },
                "Left",
            )
        )
        self.assertFalse(
            DBSDataProcessor._has_valid_adaptive_thresholds(
                {
                    "ProgramSettings": {
                        "SensingChannel": [
                            {
                                "HemisphereLocation": "Left",
                                "AdaptiveTherapyStatus": "DISABLED",
                            }
                        ]
                    }
                },
                "Left",
            )
        )
        self.assertFalse(
            DBSDataProcessor._has_valid_adaptive_thresholds(
                {
                    "ProgramSettings": {
                        "SensingChannel": [
                            {
                                "HemisphereLocation": "Left",
                                "AdaptiveTherapyStatus": "ENABLED",
                                "UpperLfpThreshold": "bad",
                                "LowerLfpThreshold": 50.0,
                            },
                            {
                                "HemisphereLocation": "Left",
                                "AdaptiveTherapyStatus": "ENABLED",
                                "UpperLfpThreshold": 53.0,
                                "LowerLfpThreshold": 50.0,
                            },
                        ]
                    }
                },
                "Left",
            )
        )

        # 6. build_adbs_enable_resolver, build_active_group_resolver,
        # build_group_node_resolver, get_adaptive_mode_for_hemi, snapshot
        r_adbs_none = DBSDataProcessor.build_adbs_enable_resolver(None)
        self.assertIsNone(r_adbs_none("2025-06-01T10:00:00Z"))
        adbs_tid = "ParameterTrendIdDef.AdbsEnable"
        act_tid = "ParameterTrendIdDef.ActiveGroup"
        r_adbs_full = DBSDataProcessor.build_adbs_enable_resolver(
            {
                "DiagnosticData": {
                    "EventLogs": [
                        None,
                        {
                            "DateTime": "",
                            "ParameterTrendId": adbs_tid,
                        },
                        {
                            "DateTime": "2025-06-01T10:00:00Z",
                            "ParameterTrendId": adbs_tid,
                            "AdbsStatus": "UNKNOWN",
                        },
                        {
                            "DateTime": "2025-06-01T10:10:00Z",
                            "ParameterTrendId": adbs_tid,
                            "AdbsStatus": "ON",
                        },
                        {
                            "DateTime": "2025-06-01T10:10:00Z",
                            "ParameterTrendId": adbs_tid,
                            "AdbsStatus": "OFF",
                        },
                    ]
                },
                "GroupHistory": {"SessionDate": ""},
            }
        )
        self.assertIsNone(r_adbs_full(None))
        self.assertIsNone(r_adbs_full("2025-06-01T09:00:00Z"))
        self.assertIsNone(r_adbs_full("2025-06-01T10:15:00Z"))

        r_act_dict = DBSDataProcessor.build_active_group_resolver(
            {
                "GroupHistory": {
                    "SessionDate": "2025-06-01T09:00:00Z",
                    "Groups": {"ActiveGroup": True, "GroupId": "GROUP_A"},
                },
                "DiagnosticData": {
                    "EventLogs": [
                        {
                            "ParameterTrendId": act_tid,
                            "DateTime": "",
                            "NewGroupId": "GROUP_B",
                        }
                    ]
                },
            }
        )
        self.assertEqual(r_act_dict("2025-06-01T10:00:00Z"), "GROUP_A")

        r_act_gdict = DBSDataProcessor.build_active_group_resolver(
            {"Groups": {"Final": {"ActiveGroup": True, "GroupId": "GROUP_D"}}}
        )
        self.assertEqual(r_act_gdict("2025-06-01T10:00:00Z"), "GROUP_D")

        # build_group_node_resolver: empty hemi, dict Groups, non-matching gid,
        # promote suspended (dict & list SensingChannel), prev_q <= 1,
        # None/early ts
        gn_empty_hemi = DBSDataProcessor.build_group_node_resolver(
            {
                "GroupHistory": [
                    {
                        "SessionDate": "2025-06-01T09:00:00Z",
                        "Groups": {"GroupId": "GROUP_A"},
                    }
                ]
            },
            "GROUP_A",
            "",
        )
        self.assertIsNotNone(gn_empty_hemi(None))
        self.assertIsNotNone(gn_empty_hemi("2025-06-01T08:00:00Z"))

        gn_fallback_dict = DBSDataProcessor.build_group_node_resolver(
            {
                "Groups": {
                    "Final": [None, {"GroupId": "OTHER_GRP"}],
                    "Initial": {"GroupId": "GROUP_A"},
                }
            },
            "GROUP_A",
            "Left",
        )
        self.assertIsNotNone(gn_fallback_dict("2025-06-01T10:00:00Z"))

        sc_mixed = [
            {
                "HemisphereLocation": "Left",
                "AdaptiveTherapyStatus": "SUSPENDED",
            },
            {"HemisphereLocation": "Left", "AdaptiveTherapyStatus": "RUNNING"},
            {
                "HemisphereLocation": "Right",
                "AdaptiveTherapyStatus": "SUSPENDED",
            },
        ]
        gn_promote = DBSDataProcessor.build_group_node_resolver(
            {
                "GroupHistory": [
                    {
                        "SessionDate": "2025-06-01T08:00:00Z",
                        "Groups": [
                            {
                                "GroupId": "GROUP_A",
                                "ProgramSettings": {
                                    "SensingChannel": [
                                        {
                                            "HemisphereLocation": "Left",
                                            "AdaptiveTherapyStatus": "",
                                            "UpperLfpThreshold": 53.0,
                                            "LowerLfpThreshold": 50.0,
                                        }
                                    ]
                                },
                            }
                        ],
                    },
                    {
                        "SessionDate": "2025-06-01T08:30:00Z",
                        "Groups": [
                            {
                                "GroupId": "GROUP_A",
                                "ProgramSettings": {
                                    "SensingChannel": {
                                        "HemisphereLocation": "Left",
                                        "AdaptiveTherapyStatus": "SUSPENDED",
                                    }
                                },
                            }
                        ],
                    },
                    {
                        "SessionDate": "2025-06-01T09:00:00Z",
                        "Groups": [
                            {
                                "GroupId": "GROUP_A",
                                "ProgramSettings": {
                                    "SensingChannel": {
                                        "HemisphereLocation": "Left",
                                        "AdaptiveTherapyStatus": "RUNNING",
                                    }
                                },
                            }
                        ],
                    },
                    {
                        "SessionDate": "2025-06-01T09:30:00Z",
                        "Groups": [
                            {
                                "GroupId": "GROUP_A",
                                "ProgramSettings": {
                                    "SensingChannel": {
                                        "HemisphereLocation": "Left",
                                        "AdaptiveTherapyStatus": "SUSPENDED",
                                    }
                                },
                            }
                        ],
                    },
                    {
                        "SessionDate": "2025-06-01T10:00:00Z",
                        "Groups": [
                            {
                                "GroupId": "GROUP_A",
                                "ProgramSettings": {"SensingChannel": sc_mixed},
                            }
                        ],
                    },
                ]
            },
            "GROUP_A",
            "Left",
        )
        self.assertIsNotNone(gn_promote("2025-06-01T10:15:00Z"))

        mode_blanking_invalid = DBSDataProcessor.get_adaptive_mode_for_hemi(
            {
                "ProgramSettings": {
                    "SensingBlanking": {"AdaptiveStartupDelayInMs": 100},
                    "SensingChannel": {
                        "HemisphereLocation": "Left",
                        "AdaptiveTherapyStatus": "",
                        "UpperLfpThreshold": 52.0,
                        "LowerLfpThreshold": 50.0,
                    },
                }
            },
            "Left",
        )
        self.assertEqual(mode_blanking_invalid, "nonadaptive")
        self.assertEqual(
            DBSDataProcessor.filter_frequency_snapshot(
                [], pd.DataFrame([{"Date Time": "2025-06-01", "Event ID": 1}])
            ),
            [],
        )

        # 7. _normalize_timeline_hemi_series:
        # - UpperLfpThresholdX/Y with valid x_range + empty ch/hz sequences
        # - Flat row-list with tz-aware datetime, valid x_range, Left valid &
        # Right NaN
        norm_xy = DBSDataProcessor._normalize_timeline_hemi_series(
            [
                {
                    "Hemisphere": "Left",
                    "DateTime": [
                        datetime(2025, 6, 1, 10, 0),
                        datetime(2025, 6, 1, 10, 10),
                    ],
                    "LFP": [100.0, 110.0],
                    "UpperLfpThresholdX": ["2025-06-01T10:00:00Z"],
                    "UpperLfpThresholdY": [150.0],
                    "LowerLfpThresholdX": ["2025-06-01T10:00:00Z"],
                    "LowerLfpThresholdY": [75.0],
                    "SensingChannelSequence": ["", "   "],
                    "MonitorFrequencySequence": [0.0, -1.0],
                }
            ],
            x_range=("2025-06-01T09:30:00Z", "2025-06-01T10:30:00Z"),
        )
        self.assertIn("Left", norm_xy)

        flat_rows = [
            {
                "DateTime": datetime(2025, 6, 1, 10, 0, tzinfo=timezone.utc),
                "Left_LFP": 100.0,
                "Left_Upper_Threshold": 140.0,
                "Left_Lower_Threshold": 80.0,
                "Right_LFP": float("nan"),
            },
            {
                "DateTime": datetime(2025, 6, 1, 10, 10, tzinfo=timezone.utc),
                "Left_LFP": 110.0,
                "Left_Upper_Threshold": 140.0,
                "Left_Lower_Threshold": 80.0,
                "Right_LFP": float("nan"),
            },
            {
                "DateTime": datetime(2025, 6, 1, 10, 20, tzinfo=timezone.utc),
                "Left_LFP": 115.0,
                "Left_Upper_Threshold": 140.0,
                "Left_Lower_Threshold": 80.0,
                "Right_LFP": float("nan"),
            },
            {
                "DateTime": datetime(2025, 6, 1, 10, 30, tzinfo=timezone.utc),
                "Left_LFP": 120.0,
                "Left_Upper_Threshold": 140.0,
                "Left_Lower_Threshold": 80.0,
                "Right_LFP": float("nan"),
            },
        ]
        norm_flat = DBSDataProcessor._normalize_timeline_hemi_series(
            flat_rows,
            x_range=("2025-06-01T09:50:00Z", "2025-06-01T10:40:00Z"),
        )
        self.assertIn("Left", norm_flat)
        self.assertNotIn("Right", norm_flat)
        norm_flat_only_left = DBSDataProcessor._normalize_timeline_hemi_series(
            [{"DateTime": "2025-06-01T10:00:00Z", "Left_LFP": 100.0}]
        )
        self.assertIn("Left", norm_flat_only_left)

        # 8. extract_adaptive_therapy_bouts: valid x_range clipping, e_nv <=
        # s_nv,
        # and bout merging when e_nv > merged[-1][1]
        bouts_clip = DBSDataProcessor.extract_adaptive_therapy_bouts(
            [
                {
                    "Hemisphere": "Left",
                    "adaptive_stamp": [
                        {
                            "start": "2025-06-01T08:00:00Z",
                            "end": "2025-06-01T08:30:00Z",
                            "adaptive": True,
                        },
                        {
                            "start": "2025-06-01T09:50:00Z",
                            "end": "2025-06-01T10:30:00Z",
                            "adaptive": True,
                        },
                        {
                            "start": "2025-06-01T10:15:00Z",
                            "end": "2025-06-01T10:25:00Z",
                            "adaptive": True,
                        },
                        {
                            "start": "2025-06-01T10:35:00Z",
                            "end": "2025-06-01T11:10:00Z",
                            "adaptive": True,
                        },
                    ],
                }
            ],
            x_range=("2025-06-01T10:00:00Z", "2025-06-01T11:00:00Z"),
        )
        self.assertEqual(len(bouts_clip), 1)

        # 9. compute_threshold_zone_residency:
        # - flat_rows (no mon_hz_seq col with hw_up_vals)
        # - all LFP <= 0
        # - simulated mon_hz_seq change with >=4 bins at latest Hz
        # - mixed_cdbs_adbs with custom_thresholds + explicit_window
        # - simulated_custom_on_adbs with >40% above
        # - reprogrammed_closed_loop_adbs (>50% below AND balanced)
        # - >=2 disjoint allowed_intervals
        res_flat = DBSDataProcessor.compute_threshold_zone_residency(flat_rows)
        self.assertIn("Left", res_flat["hemispheres"])

        base_dts4 = [
            datetime(2025, 6, 1, 10, 0),
            datetime(2025, 6, 1, 10, 10),
            datetime(2025, 6, 1, 10, 20),
            datetime(2025, 6, 1, 10, 30),
        ]
        res_neg = DBSDataProcessor.compute_threshold_zone_residency(
            [
                {
                    "Hemisphere": "Left",
                    "DateTime": base_dts4,
                    "LFP": [-1.0, 0.0, -2.0, 0.0],
                }
            ]
        )
        self.assertEqual(res_neg["hemispheres"], {})

        dts5 = base_dts4 + [datetime(2025, 6, 1, 10, 40)]
        res_hz4 = DBSDataProcessor.compute_threshold_zone_residency(
            [
                {
                    "Hemisphere": "Left",
                    "DateTime": dts5,
                    "LFP": [100.0, 110.0, 120.0, 130.0, 140.0],
                    "MonitorFrequencySequence": [15.0, 22.0, 22.0, 22.0, 22.0],
                }
            ]
        )
        self.assertIn("Left", res_hz4["hemispheres"])

        res_custom_hi_and_mixed = (
            DBSDataProcessor.compute_threshold_zone_residency(
                [
                    {
                        "Hemisphere": "Left",
                        "DateTime": base_dts4,
                        "LFP": [200.0, 210.0, 220.0, 230.0],
                        "UpperLfpThresholdSequence": [
                            100.0,
                            100.0,
                            100.0,
                            100.0,
                        ],
                        "LowerLfpThresholdSequence": [60.0, 60.0, 60.0, 60.0],
                        "AdaptiveModeSequence": ["ADAPTIVE"] * 4,
                    },
                    {
                        "Hemisphere": "Right",
                        "DateTime": base_dts4,
                        "LFP": [100.0, 100.0, 100.0, 100.0],
                        "UpperLfpThresholdSequence": [100.0, 100.0, None, None],
                        "LowerLfpThresholdSequence": [60.0, 60.0, None, None],
                        "AdaptiveModeSequence": [
                            "ADAPTIVE",
                            "ADAPTIVE",
                            "OPEN_LOOP",
                            "OPEN_LOOP",
                        ],
                    },
                ],
                explicit_window=True,
                custom_thresholds={
                    "Left": {"upper": 120.0, "lower": 80.0},
                    "Right": {"upper": 120.0, "lower": 80.0},
                },
                allowed_intervals=[
                    ("2025-06-01T09:55:00Z", "2025-06-01T10:15:00Z"),
                    ("2025-06-01T10:18:00Z", "2025-06-01T10:35:00Z"),
                ],
            )
        )
        self.assertIn("Left", res_custom_hi_and_mixed["hemispheres"])
        self.assertIn("Right", res_custom_hi_and_mixed["hemispheres"])

        res_reprog = DBSDataProcessor.compute_threshold_zone_residency(
            [
                {
                    "Hemisphere": "Left",
                    "DateTime": base_dts4,
                    "LFP": [10.0, 12.0, 15.0, 14.0],
                    "UpperLfpThresholdSequence": [100.0, 100.0, 150.0, 150.0],
                    "LowerLfpThresholdSequence": [60.0, 60.0, 90.0, 90.0],
                    "AdaptiveModeSequence": ["ADAPTIVE"] * 4,
                },
                {
                    "Hemisphere": "Right",
                    "DateTime": base_dts4,
                    "LFP": [120.0, 120.0, 120.0, 120.0],
                    "UpperLfpThresholdSequence": [100.0, 100.0, 150.0, 150.0],
                    "LowerLfpThresholdSequence": [60.0, 60.0, 90.0, 90.0],
                    "AdaptiveModeSequence": ["ADAPTIVE"] * 4,
                },
            ],
            explicit_window=True,
        )
        self.assertIn("Left", res_reprog["hemispheres"])
        self.assertIn("Right", res_reprog["hemispheres"])

        res_reprog_hi = DBSDataProcessor.compute_threshold_zone_residency(
            [
                {
                    "Hemisphere": "Left",
                    "DateTime": base_dts4,
                    "LFP": [200.0, 210.0, 220.0, 230.0],
                    "UpperLfpThresholdSequence": [100.0, 100.0, 150.0, 150.0],
                    "LowerLfpThresholdSequence": [60.0, 60.0, 90.0, 90.0],
                    "AdaptiveModeSequence": ["ADAPTIVE"] * 4,
                }
            ],
            explicit_window=True,
        )
        self.assertIn("Left", res_reprog_hi["hemispheres"])

        # 10. prepare_circadian_actigraphy_heatmap([])
        self.assertFalse(
            DBSDataProcessor.prepare_circadian_actigraphy_heatmap([]).get(
                "has_data", False
            )
        )

        # 11. compute_event_triggered_lfp_response:
        # - events_df=None & events_df as list
        # - valid x_range keeping events
        # - event_filter matching and filtering out empty
        # - <2 samples in win_m
        # - no samples in post_m (empty ev_win_pct_changes -> else block
        # 2752-2808)
        # - samples only in pre_window_min outside window_min (not curve_rows ->
        # 2694)
        lfp_ev_plot = [
            {
                "Hemisphere": "Left",
                "DateTime": [
                    datetime(2025, 6, 1, 9, 35),
                    datetime(2025, 6, 1, 9, 40),
                    datetime(2025, 6, 1, 9, 45),
                ],
                "LFP": [100.0, 110.0, 120.0],
            },
            {
                "Hemisphere": "Right",
                "DateTime": [
                    datetime(2025, 6, 1, 8, 0),
                    datetime(2025, 6, 1, 8, 10),
                    datetime(2025, 6, 1, 9, 55),
                ],
                "LFP": [100.0, 110.0, 120.0],
            },
        ]
        self.assertFalse(
            DBSDataProcessor.compute_event_triggered_lfp_response(
                lfp_ev_plot, None
            )["has_events"]
        )
        # Non-matching event_filter falls back to All Logged Events
        ev_fallback_all = DBSDataProcessor.compute_event_triggered_lfp_response(
            lfp_ev_plot,
            [{"DateTime": "2025-06-01T10:00:00Z", "EventName": "Dys"}],
            window_min=(-30.0, 30.0),
            bin_min=10.0,
            pre_window_min=(-30.0, 0.0),
            post_window_min=(10.0, 30.0),
            event_filter="Medication",
        )
        self.assertTrue(ev_fallback_all["has_events"])
        # Valid x_range keeping LFP but filtering out all events -> line 2520
        self.assertFalse(
            DBSDataProcessor.compute_event_triggered_lfp_response(
                [
                    {
                        "Hemisphere": "Left",
                        "DateTime": [datetime(2025, 6, 1, 11, 30)],
                        "LFP": [100.0],
                    }
                ],
                [
                    {
                        "DateTime": "2025-06-01T10:00:00Z",
                        "EventName": "Medication",
                    }
                ],
                x_range=("2025-06-01T11:00:00Z", "2025-06-01T12:00:00Z"),
            )["has_events"]
        )
        # pre_window_min=(-30,-10), window_min=(-5,5), post_window_min=(20,30)
        # Left has 3 samples at -25,-20,-15 min -> pre_m valid, curve_rows
        # empty!
        ev_no_curve = DBSDataProcessor.compute_event_triggered_lfp_response(
            lfp_ev_plot,
            [{"DateTime": "2025-06-01T10:00:00Z", "EventName": "Medication"}],
            window_min=(-5.0, 5.0),
            bin_min=5.0,
            pre_window_min=(-30.0, -10.0),
            post_window_min=(20.0, 30.0),
            event_filter="Medication",
            x_range=("2025-06-01T09:00:00Z", "2025-06-01T11:00:00Z"),
        )
        self.assertFalse(ev_no_curve["has_events"])

        # Same Left samples at -25,-20,-15 min with window_min=(-30,30):
        # curve_rows non-empty, post_m empty -> hits lines 2752-2808!
        ev_no_post = DBSDataProcessor.compute_event_triggered_lfp_response(
            lfp_ev_plot,
            [{"DateTime": "2025-06-01T10:00:00Z", "EventName": "Medication"}],
            window_min=(-30.0, 30.0),
            bin_min=10.0,
            pre_window_min=(-30.0, 0.0),
            post_window_min=(10.0, 30.0),
            event_filter="Medication",
        )
        self.assertTrue(ev_no_post["has_events"])

        # 12. parse_medication_schedule_hours: bad token, out-of-range,
        # duplicate
        hrs_edge = DBSDataProcessor.parse_medication_schedule_hours(
            "bad_tok, 25:00, 08:00, 8:00"
        )
        self.assertEqual(len(hrs_edge), 1)

        # 13. compute_adbs_threshold_proposal: <4 valid LFP,
        # explicit_window=True,
        # and >=4 samples at latest MonitorFrequencySequence
        prop_few = DBSDataProcessor.compute_adbs_threshold_proposal(
            [
                {
                    "Hemisphere": "Left",
                    "DateTime": base_dts4[:3],
                    "LFP": [100.0, 110.0, 120.0],
                }
            ]
        )
        self.assertFalse(prop_few["has_proposals"])

        prop_expl = DBSDataProcessor.compute_adbs_threshold_proposal(
            [
                {
                    "Hemisphere": "Left",
                    "DateTime": dts5,
                    "LFP": [100.0, 110.0, 120.0, 130.0, 140.0],
                    "MonitorFrequencySequence": [16.0, 22.0, 22.0, 22.0, 22.0],
                }
            ],
            explicit_window=True,
        )
        self.assertTrue(prop_expl["has_proposals"])

        prop_mon4 = DBSDataProcessor.compute_adbs_threshold_proposal(
            [
                {
                    "Hemisphere": "Left",
                    "DateTime": dts5,
                    "LFP": [100.0, 110.0, 120.0, 130.0, 140.0],
                    "MonitorFrequencySequence": [16.0, 22.0, 22.0, 22.0, 22.0],
                }
            ],
            explicit_window=False,
        )
        self.assertTrue(prop_mon4["has_proposals"])


class TestMonopolarBranchSaturation(unittest.TestCase):
    """Exhaustive branch saturation for MonopolarReviewProcessor."""

    def test_contact_parsing_compatibility_and_foi_alias_edges(self):
        """Cover contact parsing, sense compatibility, and FOI/alias paths."""
        # _parse_bipolar_channel_contacts: num not in (8..11) & non-matching
        # token
        p_hi = DBSDataProcessor._parse_bipolar_channel_contacts("16A-16B-Left")
        self.assertFalse(p_hi["valid"])
        p_bad = DBSDataProcessor._parse_bipolar_channel_contacts("A-B-Left")
        self.assertFalse(p_bad["valid"])

        # compute_sense_pair_and_adbs_compatibility: unknown contact
        compat = DBSDataProcessor.compute_sense_pair_and_adbs_compatibility(
            "9Z"
        )
        self.assertFalse(compat["is_adbs_compatible"])
        self.assertEqual(compat["sense_pair"], "Unknown")

        # recommend_brainsense_foi_and_check_aliases:
        # 1. Reversed freq_band (30, 10) + non-dict peak + short mask_fit (<8)
        r1 = DBSDataProcessor.recommend_brainsense_foi_and_check_aliases(
            [10.0, 20.0, 30.0],
            [1.0, 2.0, 1.0],
            peaks_list=["not_a_dict"],
            fs=250.0,
            nominal_stim_rate_hz=None,
            freq_band=(30.0, 10.0),
        )
        self.assertIsInstance(r1["available"], bool)

        # 2. Invalid non-numeric freq_band + <4 anchor points in beta fallback
        f_no_anch = np.linspace(14.0, 34.0, 20)
        p_no_anch = np.ones_like(f_no_anch)
        r2 = DBSDataProcessor.recommend_brainsense_foi_and_check_aliases(
            f_no_anch,
            p_no_anch,
            peaks_list=[],
            fs=100.0,
            nominal_stim_rate_hz=130.0,
            freq_band=("bad", "band"),
        )
        self.assertIsInstance(r2["available"], bool)

        # 3. Anchor points >=4 and len>=16 but zero points inside [13, 35] Hz
        f_anch_only = np.concatenate(
            [np.linspace(6.0, 10.5, 8), np.linspace(38.0, 50.0, 10)]
        )
        r3 = DBSDataProcessor.recommend_brainsense_foi_and_check_aliases(
            f_anch_only,
            np.ones_like(f_anch_only),
            peaks_list=[],
            fs=250.0,
        )
        self.assertIsInstance(r3["available"], bool)

        # 4. Coarse grid (len>=16) with empty sub_m in (20,35) & flat residual
        # <=0.3
        f_flat = np.concatenate(
            [
                np.linspace(6.0, 11.0, 6),
                np.linspace(14.0, 18.0, 5),
                np.linspace(38.0, 48.0, 6),
            ]
        )
        p_flat = f_flat ** (-1.5)
        r4 = DBSDataProcessor.recommend_brainsense_foi_and_check_aliases(
            f_flat,
            p_flat,
            peaks_list=[],
            fs=250.0,
        )
        self.assertIsInstance(r4["available"], bool)

        # 5. Non-beta target band (4, 10): non-dict peak, <6 fit pts, <4
        # anchors,
        # no band pts, and Nyquist alias peak at 125 Hz (fs=250) + low fs=110
        r5a = DBSDataProcessor.recommend_brainsense_foi_and_check_aliases(
            [4.0, 6.0, 8.0],
            [1.0, 1.0, 1.0],
            peaks_list=["not_a_dict"],
            fs=110.0,
            nominal_stim_rate_hz=125.0,
            freq_band=(4.0, 10.0),
        )
        self.assertIsInstance(r5a["available"], bool)

        f_nb_no_anch = np.linspace(4.5, 9.5, 16)
        r5b = DBSDataProcessor.recommend_brainsense_foi_and_check_aliases(
            f_nb_no_anch,
            np.ones_like(f_nb_no_anch),
            peaks_list=[],
            fs=250.0,
            freq_band=(4.0, 10.0),
        )
        self.assertIsInstance(r5b["available"], bool)

        f_nb_no_band = np.concatenate(
            [np.linspace(2.0, 3.5, 6), np.linspace(15.0, 45.0, 12)]
        )
        r5c = DBSDataProcessor.recommend_brainsense_foi_and_check_aliases(
            f_nb_no_band,
            np.ones_like(f_nb_no_band),
            peaks_list=[],
            fs=250.0,
            freq_band=(4.0, 10.0),
        )
        self.assertIsInstance(r5c["available"], bool)

        f_nyq = np.linspace(1.0, 125.0, 249)
        p_nyq = np.ones_like(f_nyq)
        p_nyq[-1] = 1e4
        r_nyq = DBSDataProcessor.recommend_brainsense_foi_and_check_aliases(
            f_nyq,
            p_nyq,
            peaks_list=[{"cf": 20.0, "pw": 1.2, "bw": 3.0}],
            fs=250.0,
            nominal_stim_rate_hz=None,
        )
        self.assertTrue(r_nyq["alias_detected"])
        self.assertEqual(r_nyq["inferred_actual_stim_hz"], 125.0)

    def test_extract_active_clinical_contacts_malformed_schemas(self):
        """Cover defensive schema paths in _extract_active_clinical_contacts."""
        res0 = DBSDataProcessor._extract_active_clinical_contacts("not_a_dict")
        self.assertEqual(res0["Left"]["monopolar_impedance"], {})

        res1 = DBSDataProcessor._extract_active_clinical_contacts(
            {
                "LeadConfiguration": [
                    "not_a_dict",
                    {"Hemisphere": "Center", "Model": "SENSIIGHT_B33005"},
                    {"Hemisphere": "Left", "Model": "CUSTOM_UNKNOWN_MODEL"},
                ],
                "Groups": "not_a_dict",
                "Impedance": [
                    "not_a_dict_imp",
                    {
                        "Hemisphere": [
                            "not_a_dict_hemi",
                            {"Hemisphere": "Center"},
                            {
                                "Hemisphere": "HemisphereLocationDef.Left",
                                "SessionImpedance": {
                                    "Monopolar": [
                                        "not_a_dict_row",
                                        {
                                            "Electrode2": "ElectrodeDef.Case",
                                            "Electrode1": "ElectrodeDef.Case",
                                            "ResultValue": "OK",
                                        },
                                        {
                                            "Electrode2": "ElectrodeDef.Case",
                                            "Electrode1": "16A",
                                            "ResultValue": "OK",
                                        },
                                        {
                                            "Electrode2": "ElectrodeDef.Case",
                                            "Electrode1": "16",
                                            "ResultValue": "OK",
                                        },
                                    ],
                                    "Bipolar": [],
                                },
                            },
                            {
                                "Hemisphere": "HemisphereLocationDef.Right",
                                "SessionImpedance": {
                                    "Monopolar": [
                                        {
                                            "Electrode1": "ElectrodeDef.Case",
                                            "Electrode2": "ElectrodeDef.Zero",
                                            "ResultValue": "OK",
                                        },
                                        {
                                            "Electrode2": "ElectrodeDef.Case",
                                            "Electrode1": "ElectrodeDef.One",
                                            "ResultValue": "OPEN_CIRCUIT_HIGH",
                                        },
                                    ],
                                    "Bipolar": [],
                                },
                            },
                        ]
                    },
                ],
            }
        )
        self.assertEqual(
            res1["Right"]["monopolar_impedance"]["0"]["status"], "OK"
        )
        self.assertTrue(res1["Right"]["monopolar_impedance"]["1"]["is_flagged"])

        es_ring = [
            "not_a_dict_es",
            {"Electrode": "UNKNOWN_TOKEN", "ElectrodeStateResult": "Negative"},
            {"Electrode": "CASE", "ElectrodeStateResult": "Negative"},
            {
                "Electrode": "ONE_A",
                "ElectrodeStateResult": "Negative",
                "ElectrodeAmplitudeInMilliAmps": None,
            },
            {
                "Electrode": "ONE_B",
                "ElectrodeStateResult": "Negative",
                "ElectrodeAmplitudeInMilliAmps": 1.0,
            },
            {
                "Electrode": "ONE_C",
                "ElectrodeStateResult": "Negative",
                "ElectrodeAmplitudeInMilliAmps": 1.0,
            },
            {
                "Electrode": "ZERO",
                "ElectrodeStateResult": "Positive",
                "ElectrodeAmplitudeInMilliAmps": 1.0,
            },
        ]
        res2 = DBSDataProcessor._extract_active_clinical_contacts(
            {
                "LeadConfiguration": 42,
                "Groups": {
                    "Final": "not_a_list",
                    "Initial": [
                        {"ActiveGroup": True, "ProgramSettings": "not_a_dict"},
                        {
                            "ActiveGroup": True,
                            "ProgramSettings": {
                                "SensingChannel": [
                                    "not_a_dict_sc",
                                    {
                                        "HemisphereLocation": "Left",
                                        "ElectrodeState": es_ring,
                                    },
                                ],
                                "LeftHemisphere": "not_a_dict_hemi",
                                "RightHemisphere": {"Programs": "not_a_list"},
                            },
                        },
                    ],
                },
            }
        )
        self.assertIn("0", res2["Left"]["anode_contacts"])
        self.assertIn("Lvl 1 Ring", res2["Left"]["circuit_summary"])

    def test_monopolar_ranking_projection_wpli_and_tw_fusion_edges(self):
        """Cover ranking modes, 3-way split consensus, wPLI, and TW fusion."""
        self.assertEqual(
            DBSDataProcessor.prepare_monopolar_review_ranking([]),
            {
                "schema_version": "2.0",
                "algorithm_version": "mcr_2026_11_v2",
                "hemispheres": {},
                "params": {},
            },
        )

        rng = np.random.default_rng(12345)
        fs = 250.0
        t = np.arange(1000, dtype=float) / fs
        beta_wave = 12.0 * np.sin(2.0 * np.pi * 20.0 * t)
        noise = rng.normal(0.0, 1.5, size=t.size)

        enriched_td = [
            "not_a_dict_rec",
            {
                "key": "",
                "Short-0-1-Left": {
                    "TimeDomainData": [1.0, 2.0, 3.0],
                    "SampleRateInHz": 250.0,
                },
                "Invalid-X-Y-Left": {
                    "BaseChannel": "BadBase",
                    "TimeDomainData": (beta_wave + noise).tolist(),
                    "SampleRateInHz": 250.0,
                },
                "0-1-Left": {
                    "BaseChannel": "UnparseableBase",
                    "FirstPacketDateTime": "",
                    "TimeDomainData": (0.8 * beta_wave + noise).tolist(),
                    "SampleRateInHz": 250.0,
                    "HardwareArtifactStatus": "IMPEDANCE_OPEN",
                },
                "1-2-Left": {
                    "FirstPacketDateTime": "2025-06-01T10:00:00Z",
                    "TimeDomainData": (1.5 * beta_wave + noise).tolist(),
                    "SampleRateInHz": 250.0,
                },
                "2-3-Left": {
                    "FirstPacketDateTime": "2025-06-01T10:01:00Z",
                    "TimeDomainData": (-1.2 * beta_wave + noise).tolist(),
                    "SampleRateInHz": 250.0,
                },
                "1A-1B-Left": {
                    "FirstPacketDateTime": "2025-06-01T10:02:00Z",
                    "TimeDomainData": (1.8 * beta_wave + noise).tolist(),
                    "SampleRateInHz": 250.0,
                },
                "1B-2B-Left": {
                    "FirstPacketDateTime": "2025-06-01T10:03:00Z",
                    "TimeDomainData": (
                        1.4 * np.sin(2.0 * np.pi * 20.0 * t + 0.6) + noise
                    ).tolist(),
                    "SampleRateInHz": 250.0,
                },
                "2A-2C-Left": {
                    "FirstPacketDateTime": "2025-06-01T10:04:00Z",
                    "TimeDomainData": (0.9 * beta_wave + noise).tolist(),
                    "SampleRateInHz": 250.0,
                },
            },
        ]
        es_clin = [
            {
                "Electrode": "ONE_A",
                "ElectrodeStateResult": "Negative",
                "ElectrodeAmplitudeInMilliAmps": 1.5,
            },
            {
                "Electrode": "TWO",
                "ElectrodeStateResult": "Positive",
                "ElectrodeAmplitudeInMilliAmps": 1.5,
            },
        ]
        raw_json_clin = {
            "LeadConfiguration": {
                "Final": [
                    {
                        "Hemisphere": "HemisphereLocationDef.Left",
                        "Model": "LeadModelDef.SENSIIGHT_B33005",
                    }
                ]
            },
            "Groups": {
                "Final": [
                    {
                        "ActiveGroup": True,
                        "ProgramSettings": {
                            "SensingChannel": [
                                {
                                    "HemisphereLocation": "Left",
                                    "Channel": "ZERO_TWO_LEFT",
                                    "ElectrodeState": es_clin,
                                }
                            ]
                        },
                    }
                ]
            },
            "Impedance": [
                {
                    "Hemisphere": [
                        {
                            "Hemisphere": "Left",
                            "SessionImpedance": {
                                "Monopolar": [
                                    {
                                        "Electrode2": "Case",
                                        "Electrode1": "Zero",
                                        "ResultValue": 9000,
                                    }
                                ],
                                "Bipolar": [],
                            },
                        }
                    ]
                }
            ],
        }
        res_rank = DBSDataProcessor.prepare_monopolar_review_ranking(
            enriched_td,
            params={
                "method": "ensemble",
                "similarity_mode": "exp_neg_distance",
                "feature_mode": "fooof_periodic_13_35",
                "freq_band": (30.0, 13.0),
                "contact_scope": "all",
                "peak_width_limits": (2.0, 8.0),
            },
            raw_json=raw_json_clin,
        )
        self.assertIn("Left", res_rank["hemispheres"])

        res_seg_only = DBSDataProcessor.prepare_monopolar_review_ranking(
            enriched_td,
            params={
                "method": "strelow",
                "contact_scope": "segments_only",
                "freq_band": ("invalid_lo", "invalid_hi"),
            },
            raw_json=raw_json_clin,
        )
        self.assertIn("Left", res_seg_only["hemispheres"])

        gamma_only_sig = (5.0 * np.sin(2.0 * np.pi * 70.0 * t) + noise).tolist()
        short_zero_td = [
            {
                "key": "2025-06-01T11:00:00Z",
                "1A-1B-Left": {
                    "TimeDomainData": gamma_only_sig,
                    "SampleRateInHz": 250.0,
                },
                "2A-2B-Left": {
                    "TimeDomainData": gamma_only_sig,
                    "SampleRateInHz": 250.0,
                },
            }
        ]
        res_zero = DBSDataProcessor.prepare_monopolar_review_ranking(
            short_zero_td,
            params={
                "method": "ensemble",
                "contact_scope": "all",
                "feature_mode": "burst_long_pct",
                "prolonged_burst_ms": 99999.0,
            },
        )
        self.assertIn("Left", res_zero["hemispheres"])

        td_split = [
            {
                "key": "2025-06-01T12:00:00Z",
                "0-3-Left": {
                    "TimeDomainData": (beta_wave + noise).tolist(),
                    "SampleRateInHz": 250.0,
                },
                "1A-1B-Left": {
                    "TimeDomainData": (beta_wave + noise).tolist(),
                    "SampleRateInHz": 250.0,
                },
                "1A-1C-Left": {
                    "TimeDomainData": (beta_wave + noise).tolist(),
                    "SampleRateInHz": 250.0,
                },
                "1B-2B-Left": {
                    "TimeDomainData": (beta_wave + noise).tolist(),
                    "SampleRateInHz": 250.0,
                },
                "2B-2C-Left": {
                    "TimeDomainData": (beta_wave + noise).tolist(),
                    "SampleRateInHz": 250.0,
                },
            }
        ]
        pair_powers = [1.0, 10.0, 10.0, 16.0, 13.0]
        call_counter = {"n": 0}

        def _fake_cached_beta(sig, **kwargs):
            del sig, kwargs
            call_counter["n"] += 1
            idx = call_counter["n"]
            if idx == 1:
                return {"success": False}
            p_val = pair_powers[min(idx - 1, len(pair_powers) - 1)]
            return {
                "success": True,
                "fooof_global": {
                    "freqs": [],
                    "psd": [],
                    "aperiodic_curve": [],
                    "modeled_log": [],
                    "peaks_curve": [],
                    "exponent": 1.2,
                    "offset": 0.5,
                    "r2": 0.90,
                    "peaks": [],
                },
                "beta_peak": {
                    "is_fallback": False,
                    "pw_db": float(10.0 * np.log10(p_val + 1.0)),
                    "cf": 20.0,
                },
                "bursts": [],
            }

        with patch.object(
            DBSDataProcessor,
            "_get_cached_beta_analysis",
            side_effect=_fake_cached_beta,
        ):
            res_patched = DBSDataProcessor.prepare_monopolar_review_ranking(
                td_split,
                params={
                    "method": "ensemble",
                    "feature_mode": "fooof_periodic_13_30",
                },
                raw_json={
                    "Impedance": [
                        {
                            "Hemisphere": [
                                {
                                    "Hemisphere": "Left",
                                    "SessionImpedance": {
                                        "Monopolar": [
                                            {
                                                "Electrode2": "Case",
                                                "Electrode1": "Two",
                                                "ResultValue": 9500,
                                            }
                                        ],
                                        "Bipolar": [],
                                    },
                                }
                            ]
                        }
                    ]
                },
            )
            self.assertIn("Left", res_patched["hemispheres"])

        td_consensus = [
            {
                "key": "2025-06-01T12:30:00Z",
                "1A-1B-Left": {
                    "TimeDomainData": (
                        5.2 * np.sin(2.0 * np.pi * 20.0 * t)
                    ).tolist(),
                    "SampleRateInHz": 250.0,
                },
                "1A-1C-Left": {
                    "TimeDomainData": (
                        5.4 * np.sin(2.0 * np.pi * 20.0 * t)
                    ).tolist(),
                    "SampleRateInHz": 250.0,
                },
                "1B-1C-Left": {
                    "TimeDomainData": (
                        1.0 * np.sin(2.0 * np.pi * 20.0 * t)
                    ).tolist(),
                    "SampleRateInHz": 250.0,
                },
                "2A-2B-Left": {
                    "TimeDomainData": (
                        4.2 * np.sin(2.0 * np.pi * 20.0 * t)
                    ).tolist(),
                    "SampleRateInHz": 250.0,
                },
                "2A-2C-Left": {
                    "TimeDomainData": (
                        1.0 * np.sin(2.0 * np.pi * 20.0 * t)
                    ).tolist(),
                    "SampleRateInHz": 250.0,
                },
                "2B-2C-Left": {
                    "TimeDomainData": (
                        4.5 * np.sin(2.0 * np.pi * 20.0 * t)
                    ).tolist(),
                    "SampleRateInHz": 250.0,
                },
                "1A-2A-Left": {
                    "TimeDomainData": (
                        1.0 * np.sin(2.0 * np.pi * 20.0 * t)
                    ).tolist(),
                    "SampleRateInHz": 250.0,
                },
                "1B-2B-Left": {
                    "TimeDomainData": (
                        6.8 * np.sin(2.0 * np.pi * 20.0 * t)
                    ).tolist(),
                    "SampleRateInHz": 250.0,
                },
                "1C-2C-Left": {
                    "TimeDomainData": (
                        0.5 * np.sin(2.0 * np.pi * 20.0 * t)
                    ).tolist(),
                    "SampleRateInHz": 250.0,
                },
            }
        ]
        res_cons = DBSDataProcessor.prepare_monopolar_review_ranking(
            td_consensus,
            params={
                "method": "ensemble",
                "feature_mode": "raw_beta",
                "lead_model_overrides": {"Left": "B33005"},
            },
        )
        hemi_cons = res_cons["hemispheres"]["Left"]
        self.assertIsNone(hemi_cons["top1_contact"])
        self.assertEqual(
            hemi_cons["agreement"]["presentation_label"],
            "No contact consensus",
        )
        self.assertIsNotNone(hemi_cons["agreement"]["exploratory_aggregate"])
        td_consensus_agreed = copy.deepcopy(td_consensus)
        td_consensus_agreed[0]["2A-2B-Left"] = {
            "TimeDomainData": (6.2 * np.sin(2.0 * np.pi * 20.0 * t)).tolist(),
            "SampleRateInHz": 250.0,
        }
        td_consensus_agreed[0]["2B-2C-Left"] = {
            "TimeDomainData": (6.4 * np.sin(2.0 * np.pi * 20.0 * t)).tolist(),
            "SampleRateInHz": 250.0,
        }
        res_agreed = DBSDataProcessor.prepare_monopolar_review_ranking(
            td_consensus_agreed,
            params={
                "method": "ensemble",
                "feature_mode": "raw_beta",
                "lead_model_overrides": {"Left": "B33005"},
            },
        )
        hemi_agreed = res_agreed["hemispheres"]["Left"]
        self.assertEqual(hemi_agreed["top1_contact"], "2B")
        self.assertEqual(
            hemi_agreed["agreement"]["presentation_label"],
            "2/2 available methods agree",
        )
        # Independent circular vector centroid & axial CoG oracle on 1-3-3-1
        scores_ens = hemi_agreed["methods"]["behnke"]["raw_scores"]
        seg_angles = {
            "1A": 0.0,
            "1B": 120.0,
            "1C": 240.0,
            "2A": 0.0,
            "2B": 120.0,
            "2C": 240.0,
        }
        seg_w_oracle = sum(max(0.0, float(scores_ens[c])) for c in seg_angles)
        vec_oracle = (
            sum(
                max(0.0, float(scores_ens[c]))
                * np.exp(1j * np.deg2rad(deg_val))
                for c, deg_val in seg_angles.items()
            )
            / seg_w_oracle
        )
        expected_theta = float(np.rad2deg(np.angle(vec_oracle)) % 360.0)
        self.assertAlmostEqual(
            hemi_agreed["theta_cog_deg"], expected_theta, places=5
        )
        self.assertGreater(hemi_agreed["theta_cog_deg"], 60.0)
        self.assertLess(hemi_agreed["theta_cog_deg"], 180.0)
        self.assertEqual(hemi_cons["steering_recommendation"], "")
        self.assertIn(
            "Segment B (120° Posterolateral)",
            hemi_agreed["steering_recommendation"],
        )
        z_map = {
            c_row["contact"]: float(c_row["z_mm"])
            for c_row in hemi_agreed["contact_rows"]
        }
        tot_w_oracle = sum(max(0.0, float(scores_ens[c])) for c in z_map)
        expected_z_mm = (
            sum(max(0.0, float(scores_ens[c])) * z_map[c] for c in z_map)
            / tot_w_oracle
        )
        self.assertAlmostEqual(hemi_agreed["z_cog_mm"], expected_z_mm, places=5)
        frac_split = hemi_agreed["fractional_split"]
        self.assertEqual(
            sum(int(pct) for pct in frac_split["segment_splits"].values()), 100
        )
        self.assertEqual(
            int(frac_split["axial_pct_low"])
            + int(frac_split["axial_pct_high"]),
            100,
        )
        self.assertIn("Left", res_cons["hemispheres"])

        td_ring_only_power = [
            {
                "key": "2025-06-01T12:45:00Z",
                "0-1-Left": {
                    "TimeDomainData": (
                        5.0 * np.sin(2.0 * np.pi * 20.0 * t)
                    ).tolist(),
                    "SampleRateInHz": 250.0,
                },
                "1A-1B-Left": {
                    "TimeDomainData": [0.0] * len(t),
                    "SampleRateInHz": 250.0,
                },
            }
        ]
        res_ring_zero_seg = DBSDataProcessor.prepare_monopolar_review_ranking(
            td_ring_only_power,
            params={"method": "strelow", "feature_mode": "raw_beta"},
        )
        self.assertIn("Left", res_ring_zero_seg["hemispheres"])

        t_low = np.arange(200, dtype=float) / 40.0
        td_low_fs = [
            {
                "key": "2025-06-01T13:00:00Z",
                "0-1-Left": {
                    "TimeDomainData": np.sin(
                        2.0 * np.pi * 15.0 * t_low
                    ).tolist(),
                    "SampleRateInHz": 40.0,
                },
                "1-2-Left": {
                    "TimeDomainData": np.cos(
                        2.0 * np.pi * 15.0 * t_low
                    ).tolist(),
                    "SampleRateInHz": 40.0,
                },
            }
        ]
        res_low_fs = DBSDataProcessor.prepare_monopolar_review_ranking(
            td_low_fs,
            params={
                "method": "euclidean",
                "feature_mode": "raw_beta",
                "freq_band": (13.0, 30.0),
            },
        )
        self.assertIn("Left", res_low_fs["hemispheres"])

        fused = DBSDataProcessor.fuse_mcr_with_therapeutic_window(
            ranking_rows=[
                "not_a_dict_row",
                {
                    "Contact": "1A",
                    "NormalizedScore": 100.0,
                    "Rank": 1,
                },
            ],
            tw_entries=[
                "not_a_dict_tw",
                {"Contact": "", "Effect_mA": 1.0, "SideEffect_mA": 3.0},
                {"Contact": "1A", "Effect_mA": "bad_num", "SideEffect_mA": 3.5},
            ],
        )
        self.assertEqual(len(fused), 1)

    def test_monopolar_remaining_saturation_edges(self):
        """Saturate all remaining branches in MonopolarReviewProcessor."""
        # 1. compute_fractional_current_split: pct2_5 == 0 (theta=0) & pct1_5 ==
        # 0 (theta=119.8)
        sp_zero2 = DBSDataProcessor.compute_fractional_current_split(
            {"1A": 1.0, "1B": 0.0, "1C": 0.0},
            z_cog_level=1.0,
            theta_cog_deg=0.0,
            dir_selectivity=0.9,
            contacts=["0", "1A", "1B", "1C", "2A", "2B", "2C", "3"],
            top1_contact="1A",
        )
        self.assertEqual(sp_zero2["segment_splits"], {"1A": 100})

        sp_zero1 = DBSDataProcessor.compute_fractional_current_split(
            {"1A": 0.0, "1B": 1.0, "1C": 0.0},
            z_cog_level=1.0,
            theta_cog_deg=119.8,
            dir_selectivity=0.9,
            contacts=["0", "1A", "1B", "1C", "2A", "2B", "2C", "3"],
            top1_contact="1B",
        )
        self.assertEqual(sp_zero1["segment_splits"], {"1B": 100})

        # 2. recommend_brainsense_foi_and_check_aliases remaining branches:
        # [548, 585]: len(f_arr)>=16, beta band, but sum(mask_fit)<8
        f_hi_only = np.linspace(60.0, 95.0, 20)
        DBSDataProcessor.recommend_brainsense_foi_and_check_aliases(
            f_hi_only,
            np.ones_like(f_hi_only),
            peaks_list=[],
            fs=250.0,
        )
        # [696, 729]: non-beta band, len(f_arr)>=8, but sum(mask_fit)<6
        f_nb_hi = np.linspace(75.0, 95.0, 10)
        DBSDataProcessor.recommend_brainsense_foi_and_check_aliases(
            f_nb_hi,
            np.ones_like(f_nb_hi),
            peaks_list=[],
            fs=250.0,
            freq_band=(4.0, 10.0),
        )
        # [720, 721] + L721: non-beta band fallback peak residual > 0.3 dB
        f_nb_pk = np.linspace(2.0, 40.0, 40)
        p_nb_pk = f_nb_pk ** (-1.5)
        p_nb_pk[(f_nb_pk >= 6.5) & (f_nb_pk <= 8.0)] *= 10.0
        r_nb_pk = DBSDataProcessor.recommend_brainsense_foi_and_check_aliases(
            f_nb_pk,
            p_nb_pk,
            peaks_list=[],
            fs=250.0,
            freq_band=(4.0, 10.0),
        )
        self.assertTrue(r_nb_pk["available"])
        # [839, 825]: len(f_arr) > 512 with isolated high-freq point (<3
        # neighbors)
        f_dense_gap = np.concatenate(
            [np.linspace(1.0, 50.0, 520), [70.0, 80.0]]
        )
        p_dense_gap = np.ones_like(f_dense_gap)
        p_dense_gap[-1] = 1e4
        DBSDataProcessor.recommend_brainsense_foi_and_check_aliases(
            f_dense_gap,
            p_dense_gap,
            peaks_list=[{"cf": 20.0, "pw": 2.0, "bw": 3.0}],
            fs=250.0,
        )
        # [856, 850]: 32 <= len(f_arr) <= 512 with isolated high-freq point (<3
        # nb)
        f_med_gap = np.concatenate([np.linspace(1.0, 50.0, 35), [80.0]])
        p_med_gap = np.ones_like(f_med_gap)
        p_med_gap[-1] = 1e4
        DBSDataProcessor.recommend_brainsense_foi_and_check_aliases(
            f_med_gap,
            p_med_gap,
            peaks_list=[{"cf": 20.0, "pw": 2.0, "bw": 3.0}],
            fs=250.0,
        )

        # 3. _extract_active_clinical_contacts remaining branches:
        # empty Model, NINE_A/TEN (>=8 word), neutral ElectrodeStateResult,
        # Case+Anode return (1113), no return (1119), equal 3-seg ring (1130),
        # unequal 3-seg split (1136-1139), empty c_map in SensingChannel &
        # Programs,
        # non-dict RightHemisphere, impedance >10000, <250, blank ResultValue,
        # empty z_map
        es_left_eq = [
            {
                "Electrode": "NINE_A",
                "ElectrodeStateResult": "Negative",
                "ElectrodeAmplitudeInMilliAmps": 1.0,
            },
            {
                "Electrode": "ONE_B",
                "ElectrodeStateResult": "Negative",
                "ElectrodeAmplitudeInMilliAmps": 1.0,
            },
            {
                "Electrode": "ONE_C",
                "ElectrodeStateResult": "Negative",
                "ElectrodeAmplitudeInMilliAmps": 1.0,
            },
            {"Electrode": "CASE", "ElectrodeStateResult": "Positive"},
            {"Electrode": "TEN", "ElectrodeStateResult": "Positive"},
        ]
        es_right_uneq = [
            {
                "Electrode": "TWO_A",
                "ElectrodeStateResult": "Negative",
                "ElectrodeAmplitudeInMilliAmps": 0.5,
            },
            {
                "Electrode": "TWO_B",
                "ElectrodeStateResult": "Negative",
                "ElectrodeAmplitudeInMilliAmps": 1.0,
            },
            {
                "Electrode": "TWO_C",
                "ElectrodeStateResult": "Negative",
                "ElectrodeAmplitudeInMilliAmps": 1.5,
            },
        ]
        clin_a = DBSDataProcessor._extract_active_clinical_contacts(
            {
                "LeadConfiguration": [{"Hemisphere": "Left", "Model": ""}],
                "Groups": {
                    "Final": [
                        {
                            "ActiveGroup": True,
                            "GroupId": "GROUP_A",
                            "ProgramSettings": {
                                "SensingChannel": [
                                    {
                                        "HemisphereLocation": "Left",
                                        "ElectrodeState": [
                                            {
                                                "Electrode": "ZERO",
                                                "ElectrodeStateResult": "Off",
                                            }
                                        ],
                                    },
                                    {
                                        "HemisphereLocation": "Left",
                                        "ElectrodeState": es_left_eq,
                                    },
                                ],
                                "RightHemisphere": "not_a_dict_node",
                            },
                        },
                        {
                            "ActiveGroup": False,
                            "GroupId": "GROUP_B",
                            "ProgramSettings": {
                                "RightHemisphere": {
                                    "Programs": [
                                        "not_a_dict_prog",
                                        {"ElectrodeState": []},
                                        {"ElectrodeState": es_right_uneq},
                                    ]
                                }
                            },
                        },
                    ]
                },
                "Impedance": [
                    {
                        "Hemisphere": [
                            {
                                "Hemisphere": "Right",
                                "SessionImpedance": {"Monopolar": []},
                            },
                            {
                                "Hemisphere": "Left",
                                "SessionImpedance": {
                                    "Monopolar": [
                                        {
                                            "Electrode2": "Case",
                                            "Electrode1": "Zero",
                                            "ResultValue": 15000,
                                        },
                                        {
                                            "Electrode2": "Case",
                                            "Electrode1": "One",
                                            "ResultValue": 120,
                                        },
                                        {
                                            "Electrode2": "Case",
                                            "Electrode1": "Two",
                                            "ResultValue": "   ",
                                        },
                                    ]
                                },
                            },
                        ]
                    }
                ],
            }
        )
        self.assertIn("Lvl 1 Ring", clin_a["Left"]["circuit_summary"])
        self.assertIn("Lvl 2 Split", clin_a["Right"]["circuit_summary"])
        self.assertTrue(
            clin_a["Left"]["monopolar_impedance"]["0"]["is_flagged"]
        )
        self.assertTrue(
            clin_a["Left"]["monopolar_impedance"]["1"]["is_flagged"]
        )

        # 4. prepare_monopolar_review_ranking remaining branches:
        # - excluded_pairs (1542)
        # - bad_slope (1773)
        # - duplicate pair_code starting 2nd session bucket ([1874, 1866])
        # - complexity_fallback when no beta peak & fooof_periodic (1962-1963)
        # - row_normalize=False (2169)
        # - both 3-way split consensus branches (2392-2401, 2985)
        # - zero window_beta_pw window ([2552, 2554], [2555, 2554])
        # - z_flagged without needs_refit (2707)
        # - bandpass exception in wPLI (2875-2876)
        # - flipped_polarity on 01 & 12 (>64 samples) + <=64 samples ([2886,
        # 2878], 2890, 2892, [2923, 2919])
        sig64 = [1.0] * 64
        sig100 = np.sin(2.0 * np.pi * 20.0 * np.arange(100) / 250.0).tolist()
        td_misc = [
            {
                "key": "2025-06-01T10:00:00Z",
                "Excluded-0-3-Left": {
                    "BaseChannel": "0-3-Left",
                    "TimeDomainData": sig100,
                    "SampleRateInHz": 250.0,
                },
                "Rec 1 - 1-0-Left": {
                    "BaseChannel": "1-0-Left",
                    "FirstPacketDateTime": "2025-06-01T10:00:00Z",
                    "TimeDomainData": sig100,
                    "SampleRateInHz": 250.0,
                },
                "Rec 2 - 1-0-Left": {
                    "BaseChannel": "1-0-Left",
                    "FirstPacketDateTime": "2025-06-01T10:01:00Z",
                    "TimeDomainData": sig64,
                    "SampleRateInHz": 250.0,
                },
                "Rec 1 - 2-1-Left": {
                    "BaseChannel": "2-1-Left",
                    "FirstPacketDateTime": "2025-06-01T10:00:00Z",
                    "TimeDomainData": sig100,
                    "SampleRateInHz": 250.0,
                },
                "Rec 2 - 2-1-Left": {
                    "BaseChannel": "2-1-Left",
                    "FirstPacketDateTime": "2025-06-01T10:01:00Z",
                    "TimeDomainData": sig64,
                    "SampleRateInHz": 250.0,
                },
                "1A-1B-Left": {
                    "FirstPacketDateTime": "2025-06-01T10:00:00Z",
                    "TimeDomainData": sig100,
                    "SampleRateInHz": 250.0,
                },
                "0-1-Right": {
                    "FirstPacketDateTime": "2025-06-01T10:00:00Z",
                    "TimeDomainData": sig64,
                    "SampleRateInHz": 250.0,
                },
                "1-2-Right": {
                    "FirstPacketDateTime": "2025-06-01T10:00:00Z",
                    "TimeDomainData": sig64,
                    "SampleRateInHz": 250.0,
                },
            }
        ]
        misc_counter = {"n": 0}

        def _fake_misc(sig, **kwargs):
            del sig, kwargs
            misc_counter["n"] += 1
            is_first = misc_counter["n"] == 1
            return {
                "success": True,
                "fooof_global": {
                    "freqs": [20.0],
                    "psd": [1.0],
                    "aperiodic_curve": [0.0],
                    "modeled_log": [0.0],
                    "peaks_curve": [0.0],
                    "exponent": 4.2 if is_first else 1.2,
                    "offset": 0.0,
                    "r2": 0.95,
                    "peaks": [],
                },
                "beta_peak": {"is_fallback": True, "pw_db": 0.0},
                "bursts": [],
                "trend_pw": [0.0, 0.0, 1.5],
            }

        with patch.object(
            DBSDataProcessor,
            "_get_cached_beta_analysis",
            side_effect=_fake_misc,
        ):
            res_misc = DBSDataProcessor.prepare_monopolar_review_ranking(
                td_misc,
                params={
                    "method": "euclidean",
                    "feature_mode": "fooof_periodic_13_30",
                    "excluded_pairs": ["03"],
                    "row_normalize": False,
                    "ring_anchor_mode": "segments_only",
                },
                raw_json={
                    "Impedance": [
                        {
                            "Hemisphere": [
                                {
                                    "Hemisphere": "Left",
                                    "SessionImpedance": {
                                        "Monopolar": [
                                            {
                                                "Electrode2": "Case",
                                                "Electrode1": "Three",
                                                "ResultValue": 9500,
                                            }
                                        ]
                                    },
                                }
                            ]
                        }
                    ]
                },
            )
            self.assertIn("Left", res_misc["hemispheres"])

            with patch.object(
                DBSDataProcessor,
                "bandpass",
                side_effect=ValueError("Synthetic bandpass error"),
            ):
                DBSDataProcessor.prepare_monopolar_review_ranking(
                    td_misc,
                    params={"method": "strelow"},
                )

        # Both 3-way split consensus cases (boosted <= other_max and natural >
        # other_max)
        for vec_map in (
            {
                "0-1-Left": 2.4798,
                "1-2-Left": 9.1311,
                "2-3-Left": 9.2426,
                "1A-1B-Left": 8.4411,
                "1B-1C-Left": 9.7831,
                "2B-2C-Left": 7.6378,
                "2A-2C-Left": 4.832,
                "1A-2A-Left": 4.5917,
            },
            {
                "1-2-Left": 1.4405,
                "2-3-Left": 2.0391,
                "1A-1C-Left": 6.6653,
                "2A-2B-Left": 7.0664,
                "2B-2C-Left": 7.8183,
                "2A-2C-Left": 4.6162,
                "1A-2A-Left": 5.709,
                "1B-2B-Left": 1.441,
                "1C-2C-Left": 1.1896,
            },
        ):
            vals_iter = iter(vec_map.values())

            def _fake_vec(sig, val_it=vals_iter, **kwargs):
                del sig, kwargs
                v = float(next(val_it))
                return {
                    "success": True,
                    "fooof_global": {
                        "freqs": [20.0],
                        "psd": [v],
                        "aperiodic_curve": [0.0],
                        "modeled_log": [np.log10(v)],
                        "peaks_curve": [np.log10(v)],
                        "exponent": 1.0,
                        "offset": 0.0,
                        "r2": 0.95,
                        "peaks": [],
                    },
                    "beta_peak": {
                        "is_fallback": False,
                        "pw_db": 5.0,
                        "cf": 20.0,
                    },
                    "bursts": [],
                }

            td_v = [
                {
                    "key": "2025-06-01T14:00:00Z",
                    **{
                        k: {"TimeDomainData": sig100, "SampleRateInHz": 250.0}
                        for k in vec_map
                    },
                }
            ]
            with patch.object(
                DBSDataProcessor,
                "_get_cached_beta_analysis",
                side_effect=_fake_vec,
            ):
                out_v = DBSDataProcessor.prepare_monopolar_review_ranking(
                    td_v,
                    params={
                        "method": "ensemble",
                        "ring_anchor_mode": "segments_only",
                        "contact_scope": "segments_only",
                        "lead_model_overrides": {"Left": "B33005"},
                    },
                )
                self.assertIsNone(out_v["hemispheres"]["Left"]["top1_contact"])
                self.assertIn(
                    "status",
                    out_v["hemispheres"]["Left"]["agreement"],
                )

            # Bilateral wrap-around (0° + 240° -> ~300°, vs naive linear 120°)
            # and Right port-2 numbering (8..11 / 9A..10C -> 0..3 / 1A..2C)
            t_wrap = np.arange(0.0, 5.0, 1.0 / 250.0)
            rng_wrap = np.random.default_rng(79)
            sin20_w = np.sin(2.0 * np.pi * 20.0 * t_wrap)
            all_wrap_amps = {
                "1A-2A-Left": 4.4,
                "1C-2C-Left": 4.0,
                "1A-1C-Left": 4.2,
                "2A-2C-Left": 4.9,
                "1A-1B-Left": 1.0,
                "1B-1C-Left": 1.0,
                "2A-2B-Left": 1.1,
                "2B-2C-Left": 1.0,
                "1B-2B-Left": 0.3,
                "0-1-Left": 1.2,
                "1-2-Left": 2.5,
                "2-3-Left": 3.4,
                "9A-10A-Right": 4.5,
                "9C-10C-Right": 4.2,
                "9A-9C-Right": 4.3,
                "10A-10C-Right": 3.1,
                "9A-9B-Right": 0.9,
                "9B-9C-Right": 0.9,
                "10A-10B-Right": 0.8,
                "10B-10C-Right": 0.8,
                "9B-10B-Right": 0.3,
                "8-9-Right": 3.1,
                "9-10-Right": 2.4,
                "10-11-Right": 1.0,
            }
            td_wrap = [
                {
                    "key": "2025-07-10T10:00:00Z",
                    **{
                        ch_k: {
                            "TimeDomainData": amp_w * sin20_w
                            + 0.1 * rng_wrap.standard_normal(t_wrap.size),
                            "SampleRateInHz": 250.0,
                        }
                        for ch_k, amp_w in all_wrap_amps.items()
                    },
                }
            ]
            out_wrap = DBSDataProcessor.prepare_monopolar_review_ranking(
                td_wrap,
                params={
                    "method": "strelow",
                    "feature_mode": "raw_beta",
                    "contact_scope": "all",
                    "lead_model_overrides": {
                        "Left": "B33005",
                        "Right": "B33005",
                    },
                },
            )
            for h_name, exp_lvl in (("Left", "2"), ("Right", "1")):
                self.assertIn(h_name, out_wrap["hemispheres"])
                h_w = out_wrap["hemispheres"][h_name]
                # Circular resultant between A (0°) and C (240°) MUST lie in
                # the [270°, 345°] wrap sector (naive linear mean = 120° fails!)
                self.assertGreaterEqual(h_w["theta_cog_deg"], 270.0)
                self.assertLessEqual(h_w["theta_cog_deg"], 345.0)
                self.assertGreater(h_w["z_cog_mm"], 0.5)
                self.assertLess(h_w["z_cog_mm"], 5.5)
                seg_sp = h_w["fractional_split"]["segment_splits"]
                self.assertEqual(sum(seg_sp.values()), 100)
                # Flanking segments MUST be A and C (zero B contribution)
                self.assertEqual(
                    set(seg_sp.keys()),
                    {f"{exp_lvl}A", f"{exp_lvl}C"},
                )
                self.assertGreater(seg_sp[f"{exp_lvl}A"], 0)
                self.assertGreater(seg_sp[f"{exp_lvl}C"], 0)

        # 5. resolve_percept_compatible_sensing_pair &
        # fuse_mcr_with_therapeutic_window
        self.assertFalse(
            DBSDataProcessor.resolve_percept_compatible_sensing_pair("BAD")[
                "adbs_compatible"
            ]
        )
        self.assertFalse(
            DBSDataProcessor.resolve_percept_compatible_sensing_pair("0")[
                "adbs_compatible"
            ]
        )
        self.assertFalse(
            DBSDataProcessor.resolve_percept_compatible_sensing_pair("3")[
                "adbs_compatible"
            ]
        )
        res_imp_warn = DBSDataProcessor.resolve_percept_compatible_sensing_pair(
            "1A", flagged_contacts={"1A": 12000, "0": 15000}
        )
        self.assertFalse(res_imp_warn["adbs_compatible"])
        self.assertIn("Stim contact", res_imp_warn["impedance_warning"])
        self.assertIn("Flanking sense ring", res_imp_warn["impedance_warning"])

        fused_all = DBSDataProcessor.fuse_mcr_with_therapeutic_window(
            ranking_rows=[
                {"Contact": "1A", "Score": 95.0, "Rank": 1},
                {"Contact": "1B", "Score": 80.0, "Rank": 4},
                {"Contact": "1C", "Score": 70.0, "Rank": 3},
                {"Contact": "2A", "Score": 60.0, "Rank": 5},
                {"Contact": "2B", "Score": 50.0, "Rank": 6},
                {"Contact": "2C", "Score": 40.0, "Rank": 7},
            ],
            tw_entries=[
                {"Contact": "1A", "Effect_mA": 1.0, "SE_mA": 3.5},
                {"Contact": "1B", "Effect_mA": 1.0, "SE_mA": 3.2},
                {"Contact": "1C", "Effect_mA": 1.5, "SE_mA": 3.0},
                {"Contact": "2A", "Effect_mA": 2.0, "SE_mA": 2.5},
                {"Contact": "2B", "Effect_mA": 2.5, "SE_mA": 2.0},
                {"Contact": "2C", "Effect_mA": -1.0, "SE_mA": 2.5},
            ],
        )
        self.assertEqual(len(fused_all), 6)


class TestStreamingBranchSaturation(unittest.TestCase):
    """Exhaustive branch saturation for StreamingProcessor."""

    def test_pairing_therapy_hpf_and_paired_lfp_extraction_edges(self):
        """Cover LFP pairing, snapshot mA annotation, HPF, and paired LFP."""
        sel_df = pd.DataFrame([{"Date Time": "2025-06-01T10:00:00Z"}])
        res_lfp = DBSDataProcessor.filter_brainsense_lfp(
            [{"FirstPacketDateTime": "2025-06-01T11:00:00Z", "LfpData": []}],
            sel_df,
            None,
        )
        self.assertEqual(res_lfp, [])

        paired = DBSDataProcessor.find_paired_brainsense_lfp_record(
            {"FirstPacketDateTime": "2025-06-01T10:00:00Z"},
            [
                {"FirstPacketDateTime": "not_an_iso_date"},
                {"FirstPacketDateTime": "2025-06-01T10:00:01Z", "LfpData": []},
            ],
        )
        self.assertIsNotNone(paired)

        self.assertEqual(
            DBSDataProcessor._annotate_snapshot_with_lfp_ma({"A": 1}, None),
            {"A": 1},
        )
        ann = DBSDataProcessor._annotate_snapshot_with_lfp_ma(
            {},
            {
                "LfpData": [
                    "not_a_dict",
                    {
                        "Left": {"mA": None},
                        "Right": {"MilliAmps": "bad_float"},
                    },
                    {
                        "Left": {"AmplitudeInMilliAmps": float("nan")},
                    },
                ]
            },
        )
        self.assertNotIn("_has_lfp_ma_samples", ann)

        self.assertEqual(
            DBSDataProcessor.resolve_recording_therapy_snapshot("not_a_dict"),
            {},
        )

        hpf_sg = DBSDataProcessor.resolve_recording_hpf_hz(
            {
                "FirstPacketDateTime": "2025-06-01T10:00:00",
                "_source_session_ids": ["", "S_MISS", "S_SG"],
                "TherapySnapshot": {"HighPassFilterInHertz": float("inf")},
            },
            raw_json={
                "_session_groups_by_id": {
                    "S_SG": {
                        "GroupHistory": [
                            {
                                "SessionDate": "2025-06-01T10:00:00",
                                "Groups": [
                                    "not_a_dict",
                                    {"GroupSettings": "not_a_dict"},
                                    {
                                        "GroupSettings": {
                                            "HighPassFilterInHertz": "   "
                                        }
                                    },
                                ],
                            }
                        ],
                        "Groups": {
                            "Final": [
                                {
                                    "GroupSettings": {
                                        "HighPassFilterInHertz": 1.0
                                    }
                                }
                            ]
                        },
                    }
                },
                "_session_therapy_by_id": {
                    "S_MISS": {"Groups": "not_a_dict"},
                },
            },
        )
        self.assertEqual(hpf_sg, "1 Hz")

        hpf_st = DBSDataProcessor.resolve_recording_hpf_hz(
            {
                "FirstPacketDateTime": "2025-06-01T10:00:00Z",
                "_source_session_ids": ["S_ST"],
            },
            raw_json={
                "_session_therapy_by_id": {
                    "S_ST": {
                        "Groups": {
                            "Final": [
                                {
                                    "GroupSettings": {
                                        "HighPassFilterInHertz": "10Hz"
                                    }
                                }
                            ]
                        }
                    }
                }
            },
        )
        self.assertEqual(hpf_st, "10Hz")

        hpf_nondict = DBSDataProcessor.resolve_recording_hpf_hz(
            None,
            raw_json={
                "GroupHistory": [
                    {
                        "Groups": [
                            {"GroupSettings": {"HighPassFilterInHertz": 2.5}}
                        ]
                    }
                ]
            },
        )
        self.assertEqual(hpf_nondict, "2.5 Hz")

        self.assertEqual(
            DBSDataProcessor.extract_paired_brainsense_lfp_for_channel(
                {"FirstPacketDateTime": "2025-06-01T10:00:00Z"},
                lfp_records=[{"FirstPacketDateTime": "2025-06-01T12:00:00Z"}],
            ),
            {},
        )
        self.assertEqual(
            DBSDataProcessor.extract_paired_brainsense_lfp_for_channel(
                {"FirstPacketDateTime": "2025-06-01T10:00:00Z"},
                lfp_records=[
                    {
                        "FirstPacketDateTime": "2025-06-01T10:00:00Z",
                        "LfpData": [],
                    }
                ],
            ),
            {},
        )
        self.assertEqual(
            DBSDataProcessor.extract_paired_brainsense_lfp_for_channel(
                {
                    "FirstPacketDateTime": "2025-06-01T10:00:00Z",
                    "Channel": "ZERO_TWO",
                },
                lfp_records=[
                    {
                        "FirstPacketDateTime": "2025-06-01T10:00:00Z",
                        "LfpData": [{"OtherKey": 1}],
                    }
                ],
                ch_key="0-2",
            ),
            {},
        )
        self.assertEqual(
            DBSDataProcessor.extract_paired_brainsense_lfp_for_channel(
                {
                    "FirstPacketDateTime": "2025-06-01T10:00:00Z",
                    "Channel": "ZERO_TWO_LEFT",
                    "SampleRateInHz": -10.0,
                },
                lfp_records=[
                    {
                        "FirstPacketDateTime": "2025-06-01T10:00:00Z",
                        "SampleRateInHz": -2.0,
                        "LfpData": [
                            {"Left": "not_a_dict"},
                            {"Left": {"LFP": None, "mA": None}},
                        ],
                    }
                ],
            ),
            {},
        )
        plfp_str = DBSDataProcessor.extract_paired_brainsense_lfp_for_channel(
            {
                "FirstPacketDateTime": "2025-06-01T10:00:00Z",
                "Channel": "ZERO_TWO_LEFT",
                "SampleRateInHz": -10.0,
                "TimeDomainData": [1.0, 2.0, 3.0, 4.0],
            },
            lfp_records=[
                {
                    "FirstPacketDateTime": "2025-06-01T10:00:00Z",
                    "SampleRateInHz": -2.0,
                    "TherapySnapshot": {
                        "Left": {
                            "StreamingAdaptiveMode": "SINGLE_THRESHOLD_INVERSE"
                        }
                    },
                    "LfpData": [
                        {"Left": {"LFP": "bad_lfp", "mA": 1.5}},
                    ],
                }
            ],
        )
        self.assertTrue(plfp_str["has_data"])

    def test_integrity_audits_reconstruction_and_cropping_edges(self):
        """Cover TD/LFP/session audits, gap reconstruct, and interval crop."""
        self.assertTrue(
            DBSDataProcessor.audit_timedomain_record_integrity(None)[
                "is_complete"
            ]
        )
        rep_zero_ps = DBSDataProcessor.audit_timedomain_record_integrity(
            {
                "TimeDomainData": [0.0] * 10,
                "SampleRateInHz": 250.0,
                "TicksInMses": "1000,1250",
                "GlobalPacketSizes": "5,0",
                "GlobalSequences": "1,2",
            },
            modality="BrainSenseTimeDomain",
        )
        self.assertIsInstance(rep_zero_ps, dict)

        rep_dt_only = DBSDataProcessor.audit_timedomain_record_integrity(
            {
                "TimeDomainData": [0.0] * 125,
                "SampleRateInHz": 250.0,
                "TicksInMses": "1000,2000",
                "GlobalPacketSizes": "62,63",
                "GlobalSequences": "10,11",
            },
            modality="IndefiniteStreaming",
        )
        self.assertEqual(rep_dt_only["missing_packets"], 6)
        self.assertAlmostEqual(rep_dt_only["missing_duration_s"], 1.5, places=6)

        cache_mut_data = [
            {
                "Hemisphere": "Left",
                "DateTime": [
                    f"2025-01-01T10:{i * 10:02d}:00Z" for i in range(6)
                ],
                "LFP": [100.0] * 6,
                "UpperLfpThresholdSequence": [200.0] * 6,
                "LowerLfpThresholdSequence": [50.0] * 6,
                "AdaptiveModeSequence": ["DualThreshold"] * 6,
            }
        ]
        res_before_mut = DBSDataProcessor.compute_threshold_zone_residency(
            cache_mut_data
        )["hemispheres"]["Left"]
        self.assertEqual(res_before_mut["lower_threshold"], 50.0)
        cache_mut_data[0]["LowerLfpThresholdSequence"] = [150.0] * 6
        res_after_mut = DBSDataProcessor.compute_threshold_zone_residency(
            cache_mut_data
        )["hemispheres"]["Left"]
        self.assertEqual(res_after_mut["lower_threshold"], 150.0)
        self.assertEqual(res_after_mut["all_24h"]["pct_below"], 100.0)

        rep_lfp = DBSDataProcessor.audit_brainsense_lfp_record_integrity(
            {
                "LfpData": [
                    {"TicksInMs": 1000, "Left": "not_a_dict", "Right": {}}
                ]
            }
        )
        self.assertTrue(rep_lfp["is_complete"])

        rep_sess = DBSDataProcessor.audit_json_session_integrity(
            {
                "DiagnosticData": "not_a_dict",
                "BrainSenseTimeDomain": [
                    "not_a_dict_rec",
                    {
                        "_source_files": ["", "visit1.json"],
                        "FirstPacketDateTime": "",
                        "TimeDomainData": [1.0] * 10,
                    },
                ],
            }
        )
        self.assertEqual(rep_sess["total_td_recordings"], 1)

        rep_sess2 = DBSDataProcessor.audit_json_session_integrity(
            {
                "DiagnosticData": {
                    "LFPTrendLogs": "not_a_dict",
                    "LfpFrequencySnapshotEvents": "not_a_list",
                }
            }
        )
        self.assertTrue(rep_sess2["is_all_clean"])

        rep_sess3 = DBSDataProcessor.audit_json_session_integrity(
            {
                "DiagnosticData": {
                    "LFPTrendLogs": {
                        "Left": "not_a_dict",
                        "Right": {"d1": "not_a_list", "d2": ["not_a_dict"]},
                    },
                    "LfpFrequencySnapshotEvents": [
                        "not_a_dict",
                        {"LfpFrequencySnapshotEvents": "not_a_dict"},
                        {"LfpFrequencySnapshotEvents": {"Left": "not_a_dict"}},
                    ],
                }
            }
        )
        self.assertTrue(rep_sess3["is_all_clean"])

        t0, s0, g0 = DBSDataProcessor.reconstruct_timedomain_with_gaps(
            {"TimeDomainData": [], "SampleRateInHz": 250.0}
        )
        self.assertEqual(len(t0), 0)
        self.assertEqual(len(s0), 0)
        self.assertEqual(g0, [])

        t_ng, s_ng, g_ng = DBSDataProcessor.reconstruct_timedomain_with_gaps(
            {"TimeDomainData": [1.0, 2.0, 3.0], "SampleRateInHz": 250.0}
        )
        self.assertEqual(len(t_ng), 3)
        self.assertEqual(len(s_ng), 3)
        self.assertEqual(g_ng, [])

        t_edge, _, g_edge = DBSDataProcessor.reconstruct_timedomain_with_gaps(
            {
                "TimeDomainData": [1.0, 2.0, 3.0, 4.0],
                "SampleRateInHz": 250.0,
                "Integrity": {
                    "packet_drop_gaps": [
                        {"sample_idx": 0, "missing_ms": 20.0},
                        {"sample_idx": 4, "missing_ms": 20.0},
                    ]
                },
            }
        )
        self.assertEqual(len(g_edge), 2)
        self.assertGreater(len(t_edge), 4)

        self.assertEqual(
            DBSDataProcessor.compute_timedomain_segments_and_gaps(None)[
                "n_total"
            ],
            0,
        )
        seg_res = DBSDataProcessor.compute_timedomain_segments_and_gaps(
            {
                "TimeDomainData": [1.0] * 20,
                "SampleRateInHz": -250.0,
                "Integrity": {
                    "recording_stitch_gaps": ["bad", {"sample_idx": 0}],
                    "stim_switch_gaps": [
                        "bad",
                        {"sample_idx": 10, "missing_ms": 100},
                    ],
                    "packet_drop_gaps": [
                        "bad",
                        {"sample_idx": 10, "missing_ms": 50},
                    ],
                },
            }
        )
        self.assertEqual(len(seg_res["gaps"]), 1)

        idx_fb = DBSDataProcessor._wall_time_to_sample_idx(
            0.5,
            {"n_total": 500, "fs": 250.0, "wall_dur_s": 2.0, "segments": []},
        )
        self.assertEqual(idx_fb, 125)

        self.assertEqual(
            DBSDataProcessor.sample_idx_to_plot_time(
                250.0,
                {"SampleRateInHz": -10.0},
                use_reconstructed_axis=True,
                seg_info={"segments": []},
            ),
            1.0,
        )
        self.assertGreater(
            DBSDataProcessor.sample_idx_to_plot_time(
                300.0,
                {"SampleRateInHz": 250.0},
                use_reconstructed_axis=True,
                seg_info={
                    "segments": [
                        {
                            "sample_start": 0,
                            "sample_end": 250,
                            "wall_start_s": 0.0,
                            "wall_end_s": 1.0,
                        }
                    ]
                },
            ),
            1.0,
        )

        raw_td = [{"key": "k1"}]
        self.assertIs(DBSDataProcessor.crop_timedomain_interval(raw_td), raw_td)
        cropped = DBSDataProcessor.crop_timedomain_interval(
            [
                "not_a_dict_record",
                {
                    "key": "k1",
                    "EmptyCh": {"TimeDomainData": []},
                    "Ch1": {
                        "TimeDomainData": list(range(100)),
                        "data": list(range(100)),
                        "SampleRateInHz": 100.0,
                        "PairedLfp": {
                            "points": [
                                "not_a_dict",
                                {"sample_idx": 50, "lfp": 10.0},
                            ]
                        },
                        "Integrity": {
                            "recording_stitch_gaps": [{"sample_idx": 5}],
                            "stim_switch_gaps": [{"sample_idx": 5}],
                            "packet_drop_gaps": [{"sample_idx": 95}],
                        },
                    },
                },
            ],
            start_s=0.5,
            end_s=0.2,
            concatenate_gaps=True,
        )
        self.assertEqual(len(cropped), 2)

        cropped_seams = DBSDataProcessor.crop_timedomain_interval(
            [
                {
                    "key": "k2",
                    "Ch1": {
                        "TimeDomainData": list(range(100)),
                        "SampleRateInHz": 100.0,
                        "Integrity": {
                            "packet_drop_gaps": [
                                {"sample_idx": 40, "missing_ms": 100}
                            ],
                        },
                    },
                }
            ],
            start_s=0.1,
            end_s=0.9,
            concatenate_gaps=True,
        )
        self.assertEqual(len(cropped_seams), 1)

    def test_filtering_survey_expansion_restart_and_stitching_edges(self):
        """Cover TD filtering, survey companion passes, and stitching."""
        empty_df = pd.DataFrame()
        self.assertEqual(
            DBSDataProcessor.filter_brainsense_timedomain(
                [], empty_df, None, {}
            ),
            [],
        )
        self.assertEqual(
            DBSDataProcessor.filter_lfp_montage_timedomain(
                [], empty_df, None, {}
            ),
            [],
        )

        sel_one = pd.DataFrame([{"Date Time": "2025-06-01T10:00:00Z"}])
        with patch.object(
            DBSDataProcessor, "transform_channel", return_value="SingleToken"
        ):
            out_bstd = DBSDataProcessor.filter_brainsense_timedomain(
                [
                    {
                        "FirstPacketDateTime": "2025-06-01T10:00:00Z",
                        "Channel": "CUSTOM",
                        "SampleRateInHz": 250.0,
                        "TimeDomainData": [1.0, 2.0, 3.0, 4.0],
                        "TherapySnapshot": {
                            "Left": {
                                "RateInHz": 130.0,
                                "AmplitudeInMilliAmps": 2.0,
                            }
                        },
                    }
                ],
                sel_one,
                outlier_threshold=None,
                bandpass_filter={
                    "low_freq": 200.0,
                    "high_freq": 210.0,
                    "filter_order": 4,
                },
                raw_json={},
            )
            self.assertEqual(len(out_bstd), 1)

            out_mont = DBSDataProcessor.filter_lfp_montage_timedomain(
                [
                    {
                        "FirstPacketDateTime": "2025-06-01T10:00:00Z",
                        "Channel": "CUSTOM",
                        "SampleRateInHz": 250.0,
                        "TimeDomainData": [1.0, 2.0, 3.0, 4.0],
                        "TherapySnapshot": {
                            "Left": {
                                "RateInHz": 130.0,
                                "AmplitudeInMilliAmps": 2.0,
                            }
                        },
                    }
                ],
                sel_one,
                outlier_threshold=None,
                bandpass_filter={},
                raw_json={
                    "LFPMontage": [
                        "not_a_dict",
                        {"Hemisphere": "Unknown", "SensingElectrodes": ""},
                    ]
                },
            )
            self.assertEqual(len(out_mont), 1)

        self.assertTrue(
            DBSDataProcessor.expand_survey_companion_passes(
                empty_df, empty_df
            ).empty
        )
        all_survey = pd.DataFrame(
            [
                {
                    "Date Time": "2025-06-01T10:00:00Z",
                    "Channel": "0-1-Left",
                },
                {
                    "Date Time": "2025-06-01T10:01:00Z",
                    "Channel": "0-1-Left",
                },
                {
                    "Date Time": "not_a_valid_timestamp",
                    "Channel": "1-2-Left",
                },
                {
                    "Date Time": "2025-06-01T10:02:00Z",
                    "Channel": "0-1-Right",
                },
                {
                    "Date Time": "2025-06-01T10:03:00Z",
                    "Channel": "0-1-Left, 1-2-Left",
                },
            ]
        )
        sel_survey = all_survey.iloc[[0, 1]].copy()
        exp_df = DBSDataProcessor.expand_survey_companion_passes(
            sel_survey, all_survey
        )
        self.assertEqual(len(exp_df), 1)

        self.assertEqual(
            DBSDataProcessor._normalize_rec_label("CustomSession"),
            "CustomSession",
        )
        self.assertEqual(
            DBSDataProcessor._extract_base_channel_and_rec_label(
                "Rec 2 - 0-2-Left", None
            ),
            ("0-2-Left", "Rec 2"),
        )
        self.assertEqual(
            DBSDataProcessor._short_utc_time("no_iso_separator"),
            "no_iso_separator",
        )
        self.assertEqual(
            DBSDataProcessor._short_utc_time("2025-06-01T09:10:11Z"),
            "09:10:11Z",
        )

        df_restarts = pd.DataFrame(
            [
                {
                    "Date Time": "2025-06-01T10:00:00Z",
                    "Channel": "0-2-Left",
                    "Sample Rate (Hz)": 250,
                    "Duration (s)": 10.0,
                    "Recording": "Rec 1",
                    "Integrity": "100% Complete",
                },
                {
                    "Date Time": "2025-06-01T10:00:15Z",
                    "Channel": "0-2-Left",
                    "Sample Rate (Hz)": 500,
                    "Duration (s)": 10.0,
                    "Recording": "Rec 2",
                    "Integrity": "100% Complete",
                },
                {
                    "Date Time": "bad_datetime",
                    "Channel": "0-2-Left",
                    "Sample Rate (Hz)": 500,
                    "Duration (s)": 10.0,
                    "Recording": "Rec 3",
                    "Integrity": "100% Complete",
                },
                {
                    "Date Time": "2025-06-01T10:05:00Z",
                    "Channel": "1-3-Left",
                    "Sample Rate (Hz)": 250,
                    "Duration (s)": 10.0,
                    "Recording": "Rec 4",
                    "Integrity": "100% Complete",
                },
                {
                    "Date Time": "2025-06-01T10:05:15Z",
                    "Channel": "1-3-Left",
                    "Sample Rate (Hz)": 250,
                    "Duration (s)": 10.0,
                    "Recording": "Rec 5",
                    "Integrity": "100% Complete | Restart (+5.0s after Rec 4)",
                },
            ]
        )
        ann_df = DBSDataProcessor.annotate_consecutive_restart_rows(
            df_restarts,
            [
                "not_a_dict",
                {"FirstPacketDateTime": ""},
            ],
        )
        self.assertEqual(len(ann_df), 5)

        self.assertEqual(
            DBSDataProcessor.stitch_timedomain_recordings([{"key": "only1"}]),
            [{"key": "only1"}],
        )
        stitched = DBSDataProcessor.stitch_timedomain_recordings(
            [
                "not_a_dict",
                {
                    "key": "bad_dt_1",
                    "0-2-Left": {
                        "SampleRateInHz": -250.0,
                        "TimeDomainData": [1.0, 2.0, 3.0, 4.0],
                        "Integrity": {
                            "stim_switch_gaps": [
                                "not_a_dict",
                                {"sample_idx": 0},
                            ],
                            "packet_drop_gaps": [
                                "not_a_dict",
                                {"sample_idx": 99},
                            ],
                            "sqc_artifact": True,
                            "sqc_channels": ["0-2-Left", "0-2-Left"],
                        },
                    },
                    "1-3-Right": {
                        "SampleRateInHz": 250.0,
                        "TimeDomainData": [5.0, 6.0],
                    },
                },
                {
                    "key": "bad_dt_1",
                    "0-2-Left": {
                        "SampleRateInHz": -250.0,
                        "TimeDomainData": [],
                    },
                },
                {
                    "key": "bad_dt_2",
                    "0-2-Left": {
                        "SampleRateInHz": -250.0,
                        "TimeDomainData": [3.0, 4.0, 5.0, 6.0],
                        "Integrity": {
                            "sqc_artifact": True,
                            "sqc_channels": ["0-2-Left"],
                        },
                    },
                },
            ]
        )
        self.assertEqual(len(stitched), 1)
        self.assertIn("1-3-Right", stitched[0])

    def test_virtual_rings_bandpass_pats_parrm_and_dose_response_edges(self):
        """Cover virtual rings, bandpass, PATS, PARRM, and dose-response."""
        v_rings = (
            DBSDataProcessor.reconstruct_indefinite_streaming_virtual_rings(
                [
                    {
                        "key": "k1",
                        "0-3-Left": {
                            "TimeDomainData": [10.0, 12.0, 14.0],
                            "SampleRateInHz": 250.0,
                        },
                        "0-2-Left": {
                            "TimeDomainData": [4.0, 5.0, 6.0],
                            "SampleRateInHz": 250.0,
                        },
                    }
                ]
            )
        )
        self.assertIn("2-3-Left (Virtual)", v_rings[0])
        self.assertNotIn("0-1-Left (Virtual)", v_rings[0])

        bp_gapped = [
            {
                "key": "k_bp",
                "BadFs": {"TimeDomainData": [1.0, 2.0], "SampleRateInHz": None},
                "GappedHighCut": {
                    "TimeDomainData": [1.0] * 10,
                    "SampleRateInHz": 100.0,
                    "Integrity": {
                        "packet_drop_gaps": [
                            {"sample_idx": 1, "missing_ms": 20.0},
                            {"sample_idx": 6, "missing_ms": 20.0},
                        ]
                    },
                },
                "BrokenGap": {
                    "TimeDomainData": [1.0] * 10,
                    "SampleRateInHz": 250.0,
                    "Integrity": {
                        "packet_drop_gaps": [{"sample_idx": "not_an_int"}]
                    },
                },
            }
        ]
        DBSDataProcessor.apply_bandpass_filter(
            bp_gapped, {"low_freq": 60.0, "high_freq": 80.0, "filter_order": 4}
        )

        bp_batch_fail = [
            {
                "key": "k_b2",
                "ChA": {"TimeDomainData": [1.0] * 64, "SampleRateInHz": 100.0},
                "ChB": {"TimeDomainData": [2.0] * 64, "SampleRateInHz": 100.0},
            }
        ]
        DBSDataProcessor.apply_bandpass_filter(
            bp_batch_fail,
            {"low_freq": 60.0, "high_freq": 80.0, "filter_order": 4},
        )
        with patch.object(
            DBSDataProcessor,
            "bandpass_batch_2d",
            side_effect=RuntimeError("SIMD batch failure"),
        ):
            DBSDataProcessor.apply_bandpass_filter(
                [
                    {
                        "key": "k_b3",
                        "ChA": {
                            "TimeDomainData": list(
                                np.sin(np.linspace(0, 6, 128))
                            ),
                            "SampleRateInHz": 250.0,
                        },
                        "ChB": {
                            "TimeDomainData": list(
                                np.cos(np.linspace(0, 6, 128))
                            ),
                            "SampleRateInHz": 250.0,
                        },
                    }
                ],
                {"low_freq": 13.0, "high_freq": 30.0, "filter_order": 2},
            )

        sig_3s = np.sin(2.0 * np.pi * 10.0 * np.arange(750) / 250.0).tolist()
        pats_out = DBSDataProcessor.apply_pats_ecg_removal(
            [
                {
                    "key": "k_pats",
                    "ChDataOnly": {"data": sig_3s, "SampleRateInHz": 250.0},
                    "UnrecognizedScalar": 123,
                }
            ]
        )
        self.assertIn("data", pats_out["timedomain_data"][0]["ChDataOnly"])

        t_stim = np.arange(500, dtype=float) / 250.0
        clean_sine = np.sin(2.0 * np.pi * 20.0 * t_stim)
        stim_out1 = DBSDataProcessor.apply_stim_artifact_removal(
            [
                {
                    "key": "k_stim1",
                    "TimeDomainData": clean_sine.tolist(),
                    "SampleRateInHz": 250.0,
                    "ShortCh": {
                        "TimeDomainData": [1.0] * 50,
                        "SampleRateInHz": 250.0,
                    },
                    "OtherScalar": "skip_me",
                }
            ],
            params=None,
        )
        self.assertIn("StimArtifact", stim_out1["timedomain_data"][0])

        stim_out2 = DBSDataProcessor.apply_stim_artifact_removal(
            [
                {
                    "key": "k_stim2",
                    "DataCh": {
                        "data": clean_sine.tolist(),
                        "SampleRateInHz": 250.0,
                        "PairedLfp": {"rate_hz": "bad_rate"},
                        "Integrity": {
                            "packet_drop_gaps": [
                                {"sample_idx": 20, "missing_ms": 50.0}
                            ]
                        },
                    },
                    "TinySegs": {
                        "TimeDomainData": [1.0] * 260,
                        "SampleRateInHz": 250.0,
                        "Integrity": {
                            "packet_drop_gaps": [
                                {"sample_idx": k, "missing_ms": 20.0}
                                for k in range(20, 260, 20)
                            ]
                        },
                    },
                    "BadGapCh": {
                        "TimeDomainData": clean_sine.tolist(),
                        "SampleRateInHz": 250.0,
                        "Integrity": {
                            "packet_drop_gaps": [{"sample_idx": "bad_idx"}]
                        },
                    },
                }
            ],
            params={"only_when_observed": False, "refine_period": False},
        )
        self.assertIn("DataCh", stim_out2["timedomain_data"][0])

        with patch.object(
            DBSDataProcessor,
            "compute_timedomain_segments_and_gaps",
            return_value={
                "gaps": [{"sample_idx": 10, "missing_ms": 20.0}],
                "segments": [{"sample_start": 10, "sample_end": 10}],
            },
        ):
            DBSDataProcessor.apply_stim_artifact_removal(
                [
                    {
                        "key": "k_stim3",
                        "ChZ": {
                            "TimeDomainData": clean_sine.tolist(),
                            "SampleRateInHz": 250.0,
                        },
                    }
                ],
                params={"stim_freq_mode": "manual", "stim_freq_hz": 130.0},
            )

        pts_list = [
            {"sample_idx": i * 125, "lfp": 0.0, "ma": 0.0 if i < 6 else 1.0}
            for i in range(12)
        ]
        dr_zero_base = DBSDataProcessor.compute_streaming_dose_response(
            paired_lfp={"points": pts_list},
            lfp_vec=[0.0] * 12,
            ma_vec=[0.0] * 6 + [1.0] * 6,
            t_sec=[5.0] * 12,
            td_signal=np.zeros(1500, dtype=float),
            fs_td=250.0,
        )
        self.assertTrue(dr_zero_base["has_titration"])

        dr_few_valid = DBSDataProcessor.compute_streaming_dose_response(
            paired_lfp={
                "lfp": [100.0, np.nan, np.nan, 90.0],
                "mA": [0.0, 0.0, 1.0, 1.0],
                "t_sec": [0.0, 0.5, 1.0, 1.5],
            }
        )
        self.assertFalse(dr_few_valid["has_titration"])

        # Glitch run filtered out (< glitch_dwell_cut) leaving 1 level ->
        # fallback
        # AND close levels merging into 1 cluster -> 4594, 4804
        ma_glitch = [1.00] * 12 + [1.25] * 2 + [1.00] * 12
        dr_glitch = DBSDataProcessor.compute_streaming_dose_response(
            paired_lfp={"avg_duration_ms": 3000.0},
            lfp_vec=[100.0] * 26,
            ma_vec=ma_glitch,
        )
        self.assertIsInstance(dr_glitch, dict)

        # Merge two close levels within merge_tol into 1 cluster -> 4594, 4804
        ma_close = [1.00] * 8 + [1.006] * 8
        dr_close = DBSDataProcessor.compute_streaming_dose_response(
            lfp_vec=[100.0] * 16,
            ma_vec=ma_close,
        )
        self.assertFalse(dr_close["has_titration"])

        lfp_synth = [
            100.0,
            101.0,
            102.0,
            103.0,
            104.0,
            105.0,
            np.nan,
            80.0,
            60.0,
            61.0,
            62.0,
            63.0,
            10.0,
            10.0,
            10.0,
            10.0,
            10.0,
            10.0,
        ]
        ma_synth = [0.0] * 6 + [0.5] * 2 + [1.0] * 4 + [0.0] * 6
        t_short = [i * 0.25 for i in range(len(lfp_synth))]
        td_short = np.sin(2.0 * np.pi * 20.0 * np.arange(1200) / 250.0)
        dr_synth = DBSDataProcessor.compute_streaming_dose_response(
            lfp_vec=lfp_synth,
            ma_vec=ma_synth,
            t_sec=t_short,
            sidx_vec=[np.nan] * len(lfp_synth),
            td_signal=td_short,
            fs_td=250.0,
        )
        self.assertTrue(dr_synth["has_titration"])

        lfp_basic = [100.0] * 8 + [50.0] * 8
        ma_basic = [0.0] * 8 + [2.0] * 8
        DBSDataProcessor.compute_streaming_dose_response(
            lfp_vec=lfp_basic,
            ma_vec=ma_basic,
            td_signal=[1.0, 2.0, 3.0],
            fs_td=250.0,
        )
        DBSDataProcessor.compute_streaming_dose_response(
            lfp_vec=lfp_basic,
            ma_vec=ma_basic,
            td_signal=[np.nan] * 600,
            fs_td=250.0,
        )
        DBSDataProcessor.compute_streaming_dose_response(
            lfp_vec=lfp_basic,
            ma_vec=ma_basic,
            td_signal=np.ones(2000),
            fs_td=250.0,
            target_band=(119.8, 120.0),
            beta_band=(119.8, 120.0),
        )
        DBSDataProcessor.compute_streaming_dose_response(
            lfp_vec=lfp_basic,
            ma_vec=ma_basic,
            t_sec=[i * 0.5 for i in range(16)],
            sidx_vec=[i * 125.0 for i in range(16)],
            td_signal=np.sin(np.linspace(0, 20, 800)),
            fs_td=250.0,
        )
        DBSDataProcessor.compute_streaming_dose_response(
            lfp_vec=lfp_basic,
            ma_vec=ma_basic,
            t_sec=[i * 0.5 for i in range(16)],
            sidx_vec=[i * 125.0 for i in range(8)]
            + [1000.0 + i * 5.0 for i in range(8)],
            td_signal=np.sin(np.linspace(0, 20, 1050)),
            fs_td=250.0,
        )
        with np.errstate(all="ignore"):
            DBSDataProcessor.compute_streaming_dose_response(
                lfp_vec=lfp_basic,
                ma_vec=ma_basic,
                td_signal=np.full(2500, 1e200, dtype=float),
                fs_td=250.0,
            )
        dr_bad_td = DBSDataProcessor.compute_streaming_dose_response(
            lfp_vec=lfp_basic,
            ma_vec=ma_basic,
            td_signal="not_numeric_signal",
        )
        self.assertIsNone(dr_bad_td["td_250hz"])

    def test_streaming_remaining_saturation_edges(self):
        """Cover remaining edge branches across StreamingProcessor."""
        # 1. filter_brainsense_lfp, _sanitize_lfp_scalar,
        # prepare_brainsense_lfp_plot_data
        self.assertEqual(
            DBSDataProcessor.filter_brainsense_lfp([], None, None), []
        )
        self.assertIsNone(DBSDataProcessor._sanitize_lfp_scalar("not_a_num"))
        lfp_plot = DBSDataProcessor.prepare_brainsense_lfp_plot_data(
            {
                "empty_list": [],
                "only_non_dict": ["not_a_dict"],
                "valid_no_ticks": [
                    "not_a_dict",
                    {
                        "Left": {"LFP": 100.0, "mA": 1.0},
                        "Right": {"LFP": 90.0, "mA": 1.0},
                    },
                    {
                        "Left": {"LFP": 105.0, "mA": 1.0},
                        "Right": {"LFP": 95.0, "mA": 1.0},
                    },
                ],
            },
            outlier_threshold=2.5,
        )
        self.assertEqual(len(lfp_plot), 1)

        # 2. _parse_csv_ints & find_paired_brainsense_lfp_record
        self.assertEqual(
            DBSDataProcessor._parse_csv_ints(["10", "bad", 20]), [10, 20]
        )
        self.assertEqual(DBSDataProcessor._parse_csv_ints("[]"), [])

        self.assertEqual(
            DBSDataProcessor.find_paired_brainsense_lfp_record(None, []), {}
        )
        self.assertEqual(
            DBSDataProcessor.find_paired_brainsense_lfp_record(
                {"FirstPacketDateTime": ""}, [{"FirstPacketDateTime": "x"}]
            ),
            {},
        )
        self.assertEqual(
            DBSDataProcessor.find_paired_brainsense_lfp_record(
                {"FirstPacketDateTime": "bad_iso", "Channel": "0_2_LEFT"},
                [
                    "not_a_dict",
                    {
                        "FirstPacketDateTime": "bad_iso",
                        "Channel": "1_3_RIGHT",
                    },
                ],
            ),
            {},
        )
        paired_near = DBSDataProcessor.find_paired_brainsense_lfp_record(
            {
                "FirstPacketDateTime": "2025-06-01T10:00:00Z",
                "Channel": "0_2_LEFT",
            },
            [
                "not_a_dict",
                {"FirstPacketDateTime": ""},
                {
                    "FirstPacketDateTime": "2025-06-01T10:00:01Z",
                    "Channel": "0_2_LEFT",
                },
            ],
        )
        self.assertEqual(
            paired_near.get("FirstPacketDateTime"), "2025-06-01T10:00:01Z"
        )

        # 3. resolve_recording_hpf_hz: bad ISO in GroupHistory, non-dict sess,
        # and _source_session_ids missing from sg_by_id/st_by_id
        hpf_val = DBSDataProcessor.resolve_recording_hpf_hz(
            {
                "FirstPacketDateTime": "2025-06-01T10:00:00Z",
                "_source_session_ids": ["sess_missing"],
            },
            raw_json={
                "GroupHistory": [
                    "not_a_dict",
                    {"SessionDate": "bad_iso_date", "Groups": []},
                ],
                "Groups": {
                    "Final": [
                        {
                            "ActiveGroup": True,
                            "GroupSettings": {"HighPassFilterInHertz": 1},
                        }
                    ]
                },
            },
            lfp_records=[],
        )
        self.assertEqual(hpf_val, "1 Hz")

        # 4. extract_paired_brainsense_lfp_for_channel
        self.assertEqual(
            DBSDataProcessor.extract_paired_brainsense_lfp_for_channel(
                "not_a_dict"
            ),
            {},
        )
        paired_ext = DBSDataProcessor.extract_paired_brainsense_lfp_for_channel(
            {
                "FirstPacketDateTime": "2025-06-01T10:00:00Z",
                "Channel": "ZERO_TWO_LEFT",
                "SampleRateInHz": 250.0,
                "TimeDomainData": [1.0] * 124,
                "TicksInMses": "50000, 49000",
                "GlobalPacketSizes": "62, 62",
            },
            raw_json={
                "Groups": {
                    "Initial": [
                        {
                            "ActiveGroup": True,
                            "ProgramSettings": {
                                "SensingChannel": [
                                    {
                                        "HemisphereLocation": "Left",
                                        "Mode": "SINGLE_THRESHOLD",
                                        "UpperLfpThreshold": 120.0,
                                        "LowerLfpThreshold": 80.0,
                                    }
                                ]
                            },
                        }
                    ]
                },
                "BrainSenseLfp": [
                    {
                        "FirstPacketDateTime": "2025-06-01T10:00:00Z",
                        "Channel": "ZERO_TWO_LEFT",
                        "SampleRateInHz": 2.0,
                        "TherapySnapshot": {
                            "Left": {
                                "StreamingAdaptiveMode": "SINGLE_THRESHOLD"
                            }
                        },
                        "LfpData": [
                            "not_a_dict",
                            {
                                "TicksInMs": 10000,
                                "Left": {"LFP": -1, "mA": 1.0},
                            },
                            {
                                "TicksInMs": 3276700,
                                "Left": {"LFP": 100.0, "mA": 1.0},
                            },
                            {
                                "TicksInMs": 100,
                                "Left": {"LFP": 110.0, "mA": 1.0},
                            },
                            {
                                "TicksInMs": 5000,
                                "Left": {"LFP": 120.0, "mA": 1.0},
                            },
                        ],
                    }
                ],
            },
            lfp_records=None,
        )
        self.assertTrue(paired_ext.get("has_data"))
        # Second call with monotonic TicksInMses to exercise line 736
        # (use_tick_interp=True)
        paired_ext2 = (
            DBSDataProcessor.extract_paired_brainsense_lfp_for_channel(
                {
                    "FirstPacketDateTime": "2025-06-01T10:00:00Z",
                    "Channel": "ZERO_TWO_LEFT",
                    "SampleRateInHz": 250.0,
                    "TimeDomainData": [1.0] * 124,
                    "TicksInMses": "50000, 50250",
                    "GlobalPacketSizes": "62, 62",
                },
                lfp_records=[
                    {
                        "FirstPacketDateTime": "2025-06-01T10:00:00Z",
                        "Channel": "ZERO_TWO_LEFT",
                        "SampleRateInHz": 2.0,
                        "LfpData": [
                            {
                                "TicksInMs": 10000,
                                "Left": {"LFP": 95.0, "mA": 1.0},
                            }
                        ],
                    }
                ],
            )
        )
        self.assertTrue(paired_ext2.get("has_data"))

        # 5. audit_timedomain_record_integrity,
        # audit_brainsense_lfp_record_integrity,
        # and audit_json_session_integrity
        td_integ_bstd = DBSDataProcessor.audit_timedomain_record_integrity(
            {
                "SampleRateInHz": 250.0,
                "TimeDomainData": [0.0] * 124,
                "TicksInMses": "0, 6000",
                "GlobalPacketSizes": "62, 62",
                "GlobalSequences": "1, 2",
                "ArtifactStatus": "ArtifactStatusDef.SQC_ARTIFACT_PRESENT",
            },
            modality="BrainSenseTimeDomain",
        )
        self.assertFalse(td_integ_bstd["is_complete"])
        td_integ_is = DBSDataProcessor.audit_timedomain_record_integrity(
            {
                "SampleRateInHz": 250.0,
                "TimeDomainData": [0.0] * 124,
                "TicksInMses": "0, 250",
                "GlobalPacketSizes": "62, 62",
                "GlobalSequences": "1, 4",
            },
            modality="IndefiniteStreaming",
        )
        self.assertEqual(td_integ_is["missing_packets"], 2)

        self.assertTrue(
            DBSDataProcessor.audit_brainsense_lfp_record_integrity(None)[
                "is_complete"
            ]
        )
        lfp_integ_clean = (
            DBSDataProcessor.audit_brainsense_lfp_record_integrity(
                {
                    "SampleRateInHz": 2.0,
                    "LfpData": [
                        {"TicksInMs": 0, "Left": {"LFP": 100.0}},
                        {"TicksInMs": 500, "Left": {"LFP": 105.0}},
                    ],
                }
            )
        )
        self.assertTrue(lfp_integ_clean["is_complete"])
        lfp_integ_bad = DBSDataProcessor.audit_brainsense_lfp_record_integrity(
            {
                "SampleRateInHz": 2.0,
                "LfpData": [
                    "not_a_dict",
                    {"TicksInMs": 0, "Left": {"LFP": -5}},
                    {"TicksInMs": 500, "Left": {"LFP": 100.0}},
                    {"TicksInMs": 6500, "Left": {"LFP": 105.0}},
                    {"TicksInMs": 9500, "Left": {"LFP": 110.0}},
                ],
            }
        )
        self.assertFalse(lfp_integ_bad["is_complete"])

        self.assertTrue(
            DBSDataProcessor.audit_json_session_integrity({})["is_all_clean"]
        )
        sess_integ = DBSDataProcessor.audit_json_session_integrity(
            {
                "DiagnosticData": {
                    "LFPTrendLogs": {
                        "HemisphereLocationDef.Left": {
                            "2025-06-01": [{"LFP": -1}]
                        }
                    }
                },
                "BrainSenseTimeDomain": [
                    {
                        "FirstPacketDateTime": "2025-06-01T10:00:00Z",
                        "Channel": "ZERO_TWO_LEFT",
                        "SampleRateInHz": 250.0,
                        "TimeDomainData": [0.0] * 124,
                        "TicksInMses": "0, 6000",
                        "GlobalPacketSizes": "62, 62",
                        "GlobalSequences": "1, 2",
                        "ArtifactStatus": "SQC_ARTIFACT_PRESENT",
                    }
                ],
            }
        )
        self.assertFalse(sess_integ["is_all_clean"])

        # 6. reconstruct_timedomain_with_gaps, _wall_time_to_sample_idx,
        # sample_idx_to_plot_time, and crop_timedomain_interval
        recon = DBSDataProcessor.reconstruct_timedomain_with_gaps(
            {
                "SampleRateInHz": 250.0,
                "TimeDomainData": list(np.linspace(0.0, 10.0, 250)),
                "Integrity": {
                    "recording_stitch_gaps": [
                        {
                            "sample_idx": 50,
                            "short_time": "10:00:00Z",
                            "inter_gap_ms": 2000.0,
                        }
                    ],
                    "stim_switch_gaps": [
                        {"sample_idx": 100, "missing_ms": 1000.0}
                    ],
                    "packet_drop_gaps": [
                        {
                            "sample_idx": 150,
                            "missing_ms": 200.0,
                            "missing_packets": 1,
                        }
                    ],
                },
            },
            fill_mode="linear",
        )
        self.assertEqual(len(recon[2]), 3)

        self.assertEqual(
            DBSDataProcessor._wall_time_to_sample_idx(1.0, {"n_total": 0}), 0
        )
        self.assertEqual(
            DBSDataProcessor._wall_time_to_sample_idx(
                2.0,
                {
                    "n_total": 250,
                    "fs": 250.0,
                    "wall_dur_s": 5.0,
                    "gaps": [
                        {
                            "wall_start_s": 1.0,
                            "wall_end_s": 3.0,
                            "sample_idx": 125,
                        }
                    ],
                    "segments": [],
                },
            ),
            125,
        )
        t_plot = DBSDataProcessor.sample_idx_to_plot_time(
            25,
            {"SampleRateInHz": 250.0, "TimeDomainData": [1.0] * 100},
            seg_info=None,
            use_reconstructed_axis=True,
        )
        self.assertAlmostEqual(t_plot, 0.1, places=3)

        crop_rec = [
            {
                "key": "k_crop",
                "NoIntegCh": {
                    "SampleRateInHz": 250.0,
                    "TimeDomainData": [1.0] * 500,
                    "PairedLfp": {
                        "has_data": True,
                        "points": [
                            {"sample_idx": 10.0, "lfp": 90.0},
                            {"sample_idx": 200.0, "lfp": 100.0},
                        ],
                    },
                },
                "FullIntegCh": {
                    "SampleRateInHz": 250.0,
                    "TimeDomainData": [1.0] * 500,
                    "Integrity": {
                        "recording_stitch_gaps": [
                            {"sample_idx": 200, "missing_ms": 1000.0}
                        ],
                        "stim_switch_gaps": [
                            {"sample_idx": 250, "missing_ms": 1000.0}
                        ],
                        "packet_drop_gaps": [
                            {"sample_idx": 10, "missing_ms": 200.0}
                        ],
                        "sqc_artifact": True,
                    },
                },
            }
        ]
        cropped_no_concat = DBSDataProcessor.crop_timedomain_interval(
            crop_rec, 0.5, 2.8, concatenate_gaps=False
        )
        self.assertEqual(len(cropped_no_concat), 1)
        cropped_concat_no_seams = DBSDataProcessor.crop_timedomain_interval(
            crop_rec, 0.1, 0.4, concatenate_gaps=True
        )
        self.assertEqual(len(cropped_concat_no_seams), 1)

        # 7. expand_survey_companion_passes (> max_gap_minutes),
        # prepare_brainsense_timedomain_plot_data bad bandpass,
        # _normalize_rec_label, _short_utc_time
        df_gap_survey = pd.DataFrame(
            [
                {"Date Time": "2025-06-01T10:00:00Z", "Channel": "0-1-Left"},
                {"Date Time": "2025-06-01T15:00:00Z", "Channel": "1-2-Left"},
            ]
        )
        exp_gap = DBSDataProcessor.expand_survey_companion_passes(
            df_gap_survey.iloc[[0]].copy(), df_gap_survey, max_gap_minutes=30.0
        )
        self.assertEqual(len(exp_gap), 1)

        with patch.object(
            DBSDataProcessor,
            "bandpass",
            side_effect=ValueError("synthetic bandpass error"),
        ):
            td_bad_bp = (
                DBSDataProcessor.prepare_brainsense_timedomain_plot_data(
                    {
                        "k1": {
                            "0-2-Left": {
                                "SampleRateInHz": 250.0,
                                "TimeDomainData": [1.0] * 64,
                            }
                        }
                    },
                    bandpass_filter={
                        "low_freq": 13.0,
                        "high_freq": 30.0,
                        "filter_order": 4,
                    },
                )
            )
            self.assertEqual(len(td_bad_bp), 1)
        self.assertEqual(DBSDataProcessor._normalize_rec_label(2.0), "Rec 2")
        self.assertEqual(DBSDataProcessor._normalize_rec_label("3.0"), "Rec 3")
        self.assertEqual(
            DBSDataProcessor._short_utc_time("2025-06-02T09:09:36.123Z"),
            "09:09:36Z",
        )

        # 8. stitch_timedomain_recordings: disjoint channels, monotonic ticks +
        # internal stim/pkt gaps + PairedLfp, and ISO timestamp fallback
        disjoint = [
            {"key": "k1", "0-2-Left": {"TimeDomainData": [1.0, 2.0]}},
            {"key": "k2", "1-3-Right": {"TimeDomainData": [3.0, 4.0]}},
        ]
        self.assertEqual(
            len(DBSDataProcessor.stitch_timedomain_recordings(disjoint)), 2
        )

        stitch_ticks = DBSDataProcessor.stitch_timedomain_recordings(
            [
                {
                    "key": "2025-06-01T10:00:00Z",
                    "0-2-Left": {
                        "BaseChannel": "0-2-Left",
                        "RecLabel": "Rec 1",
                        "SampleRateInHz": 250.0,
                        "TimeDomainData": [1.0] * 124,
                        "TicksInMses": "1000, 1250",
                        "GlobalSequences": "1, 2",
                        "GlobalPacketSizes": "62, 62",
                        "Integrity": {
                            "stim_switch_gaps": [
                                {"sample_idx": 50, "missing_ms": 5000.0}
                            ],
                            "packet_drop_gaps": [
                                {
                                    "sample_idx": 80,
                                    "missing_packets": 1,
                                    "missing_ms": 250.0,
                                }
                            ],
                        },
                        "PairedLfp": {
                            "has_data": True,
                            "overrange_count": 1,
                            "points": [
                                "not_a_dict",
                                {"sample_idx": 10.0, "lfp": 100.0, "ma": 1.0},
                            ],
                        },
                    },
                },
                {
                    "key": "2025-06-01T10:00:10Z",
                    "0-2-Left": {
                        "BaseChannel": "0-2-Left",
                        "RecLabel": "Rec 2",
                        "SampleRateInHz": 250.0,
                        "TimeDomainData": [2.0] * 124,
                        "TicksInMses": "5000, 5250",
                        "GlobalSequences": "3, 4",
                        "GlobalPacketSizes": "62, 62",
                        "PairedLfp": {
                            "has_data": True,
                            "points": [
                                {"sample_idx": 10.0, "lfp": 105.0, "ma": 1.0}
                            ],
                        },
                    },
                },
            ]
        )
        self.assertEqual(len(stitch_ticks), 1)

        stitch_iso = DBSDataProcessor.stitch_timedomain_recordings(
            [
                {
                    "key": "2025-06-01T10:00:00Z",
                    "0-2-Left": {
                        "SampleRateInHz": 250.0,
                        "TimeDomainData": [1.0] * 100,
                        "PairedLfp": {"has_data": True, "points": ["bad"]},
                    },
                },
                {
                    "key": "2025-06-01T10:00:20Z",
                    "0-2-Left": {
                        "SampleRateInHz": 250.0,
                        "TimeDomainData": [2.0] * 100,
                    },
                },
            ]
        )
        self.assertEqual(len(stitch_iso), 1)

        # 9. reconstruct_indefinite_streaming_virtual_rings &
        # apply_bandpass_filter
        self.assertEqual(
            DBSDataProcessor.reconstruct_indefinite_streaming_virtual_rings([]),
            [],
        )
        vr_13_only = (
            DBSDataProcessor.reconstruct_indefinite_streaming_virtual_rings(
                [
                    {
                        "key": "k_vr",
                        "0-3-Left": {
                            "TimeDomainData": [10.0, 12.0],
                            "SampleRateInHz": 250.0,
                        },
                        "1-3-Left": {
                            "TimeDomainData": [4.0, 5.0],
                            "SampleRateInHz": 250.0,
                        },
                        "0-3-Right": {
                            "TimeDomainData": [],
                            "SampleRateInHz": 250.0,
                        },
                        "1-3-Right": {
                            "TimeDomainData": [1.0, 2.0],
                            "SampleRateInHz": 250.0,
                        },
                    }
                ]
            )
        )
        self.assertIn("0-1-Left (Virtual)", vr_13_only[0])

        self.assertEqual(DBSDataProcessor.apply_bandpass_filter([], None), [])
        self.assertEqual(
            DBSDataProcessor.apply_bandpass_filter([], {"low_freq": 10}), []
        )
        with patch.object(
            DBSDataProcessor,
            "bandpass",
            side_effect=ValueError("segment bp fail"),
        ):
            DBSDataProcessor.apply_bandpass_filter(
                [
                    {
                        "key": "k_bp_edges",
                        "NonDict": 123,
                        "GappedSegFailAndShort": {
                            "SampleRateInHz": 250.0,
                            "TimeDomainData": [1.0] * 80,
                            "Integrity": {
                                "packet_drop_gaps": [
                                    {"sample_idx": 3, "missing_ms": 20.0},
                                    {"sample_idx": 50, "missing_ms": 20.0},
                                ]
                            },
                        },
                    }
                ],
                {"low_freq": 13.0, "high_freq": 30.0, "filter_order": 4},
            )
        DBSDataProcessor.apply_bandpass_filter(
            [
                {
                    "key": "k_bp_nan",
                    "NanCh": {
                        "SampleRateInHz": 250.0,
                        "TimeDomainData": [1.0, float("nan")] + [1.0] * 62,
                    },
                }
            ],
            {"low_freq": 13.0, "high_freq": 30.0, "filter_order": 2},
        )
        with (
            patch.object(
                DBSDataProcessor,
                "bandpass_batch_2d",
                side_effect=RuntimeError("batch fail"),
            ),
            patch.object(
                DBSDataProcessor,
                "bandpass",
                side_effect=RuntimeError("1d fail"),
            ),
        ):
            DBSDataProcessor.apply_bandpass_filter(
                [
                    {
                        "key": "k_bp_both_fail",
                        "Ch1": {
                            "SampleRateInHz": 250.0,
                            "TimeDomainData": [1.0] * 64,
                        },
                    }
                ],
                {"low_freq": 13.0, "high_freq": 30.0, "filter_order": 2},
            )

        # 10. apply_pats_ecg_removal & apply_stim_artifact_removal
        flat_rec = [
            {
                "key": "k_pats_flat",
                "TimeDomainData": [0.0] * 750,
                "SampleRateInHz": 250.0,
            }
        ]
        DBSDataProcessor.apply_pats_ecg_removal(
            flat_rec,
            params={"channel_decisions": {"k_pats_flat|TimeDomainData": True}},
        )
        # Second call hits _PATS_CHANNEL_CACHE + apply_subtraction branch
        DBSDataProcessor.apply_pats_ecg_removal(
            flat_rec, params={"apply_subtraction": False}
        )

        sig_250 = np.sin(2.0 * np.pi * 20.0 * np.arange(250) / 250.0).tolist()
        DBSDataProcessor.apply_stim_artifact_removal(
            [
                "not_a_dict",
                {
                    "key": "k_parrm_edges",
                    "ChHarm": {
                        "SampleRateInHz": 250.0,
                        "TimeDomainData": sig_250,
                        "PairedLfp": {"rate_hz": 145.0},
                        "Integrity": {
                            "packet_drop_gaps": [
                                {"sample_idx": 150, "missing_ms": 40.0}
                            ]
                        },
                    },
                    "ChDec": {
                        "SampleRateInHz": 250.0,
                        "TimeDomainData": sig_250,
                    },
                },
            ],
            params={
                "selected_peaks_by_channel": {"ChHarm": [40.0, 80.0]},
                "channel_decisions": {"ChDec": False},
            },
        )

        # 11. compute_inspector_welch_psd & compute_inspector_ecg_stft_pair
        self.assertIsNone(
            DBSDataProcessor.compute_inspector_welch_psd([1.0] * 10, fs=250.0)
        )
        sig_10s = np.sin(2.0 * np.pi * 20.0 * np.arange(2500) / 250.0)
        psd_10s = DBSDataProcessor.compute_inspector_welch_psd(
            sig_10s, fs=250.0
        )
        self.assertIsNotNone(psd_10s)
        # Repeat call hits _INSPECTOR_PSD_CACHE
        self.assertIsNotNone(
            DBSDataProcessor.compute_inspector_welch_psd(sig_10s, fs=250.0)
        )
        sig_4s = np.sin(2.0 * np.pi * 20.0 * np.arange(1000) / 250.0)
        self.assertIsNotNone(
            DBSDataProcessor.compute_inspector_welch_psd(sig_4s, fs=250.0)
        )

        self.assertIsNone(
            DBSDataProcessor.compute_inspector_ecg_stft_pair(
                [1.0] * 50, [1.0] * 50, fs=250.0
            )
        )
        flat_500 = np.zeros(500, dtype=float)
        stft_flat = DBSDataProcessor.compute_inspector_ecg_stft_pair(
            flat_500, flat_500, fs=250.0
        )
        self.assertIsNotNone(stft_flat)
        # Repeat call hits _INSPECTOR_STFT_CACHE
        self.assertIsNotNone(
            DBSDataProcessor.compute_inspector_ecg_stft_pair(
                flat_500, flat_500, fs=250.0
            )
        )
        dyn_raw = np.sin(2.0 * np.pi * 15.0 * np.arange(500) / 250.0) * 10.0
        dyn_clean = dyn_raw * 0.1
        self.assertIsNotNone(
            DBSDataProcessor.compute_inspector_ecg_stft_pair(
                dyn_raw, dyn_clean, fs=250.0
            )
        )
        long_arr = np.zeros(350000, dtype=float)
        self.assertIsNotNone(
            DBSDataProcessor.compute_inspector_ecg_stft_pair(
                long_arr, long_arr, fs=250.0
            )
        )

        # 12. compute_streaming_dose_response remaining branches
        # - paired_lfp['points'] list without lfp_vec/ma_vec + constant t_sec
        # (4301-4385)
        pts_only = [
            {
                "lfp": 100.0 if i < 6 else 60.0,
                "ma": 0.0 if i < 6 else 1.0,
                "t_sec": 5.0,
                "sample_idx": i * 125,
            }
            for i in range(12)
        ]
        dr_pts = DBSDataProcessor.compute_streaming_dose_response(
            paired_lfp={"points": pts_only},
            fs_lfp=float("inf"),
        )
        self.assertTrue(dr_pts["has_titration"])

        # - merge close levels within merge_tol (4589) + post-ramp washout
        # rejection (4650->4640)
        DBSDataProcessor.compute_streaming_dose_response(
            lfp_vec=[100.0] * 8 + [80.0] * 8 + [79.0] * 8 + [50.0] * 8,
            ma_vec=[0.0] * 8 + [1.0] * 8 + [1.02] * 8 + [2.0] * 8,
            t_sec=[i * 0.5 for i in range(32)],
        )
        DBSDataProcessor.compute_streaming_dose_response(
            lfp_vec=[100.0] * 8 + [60.0] * 8 + [10.0] * 8,
            ma_vec=[0.0] * 8 + [1.5] * 8 + [0.0] * 8,
            t_sec=[i * 0.5 for i in range(24)],
        )

        # - initial NaN mA, extreme blanking transient (>8x med_global) wiping
        # out
        #   first plateau (4408, 4451->4460, 4611, 4637->4632), and post-ramp
        # washout
        #   rejection with dt_med=0.5s (4655->4645)
        lfp_blank_and_washout = (
            [100.0] + [50000.0] * 6 + [100.0] * 8 + [60.0] * 8 + [10.0] * 8
        )
        ma_blank_and_washout = (
            [float("nan")] + [0.0] * 6 + [0.1] * 8 + [1.5] * 8 + [0.1] * 8
        )
        DBSDataProcessor.compute_streaming_dose_response(
            lfp_vec=lfp_blank_and_washout,
            ma_vec=ma_blank_and_washout,
            t_sec=[i * 0.5 for i in range(len(lfp_blank_and_washout))],
        )

        # - glitch run (< glitch_dwell_cut) + fallback to raw_runs (4507, 4510)
        DBSDataProcessor.compute_streaming_dose_response(
            lfp_vec=[100.0] * 42,
            ma_vec=[1.0] * 20 + [1.25] * 2 + [1.0] * 20,
        )

        # - <2 multi-dwell runs + continuous slow-ramp binning (4516, 4532-4558)
        DBSDataProcessor.compute_streaming_dose_response(
            lfp_vec=[100.0] * 12,
            ma_vec=[
                0.0,
                0.0,
                0.05,
                0.06,
                0.15,
                0.16,
                0.25,
                0.35,
                0.45,
                0.55,
                0.65,
                0.75,
            ],
        )

        # - alternating 1-sample mA -> empty stationary_runs (4561)
        self.assertFalse(
            DBSDataProcessor.compute_streaming_dose_response(
                lfp_vec=[100.0] * 8,
                ma_vec=[0.0, 1.0] * 4,
            )["has_titration"]
        )

        # - 1 distinct stationary level after 1-sample step ->
        # med_step_delta=0.10 & <2 steps (4584, 4799)
        self.assertFalse(
            DBSDataProcessor.compute_streaming_dose_response(
                lfp_vec=[100.0] * 8,
                ma_vec=[0.0] + [1.0] * 7,
            )["has_titration"]
        )

        # - step_down titration + 3-sample plateau with mean_block_len < 1.8
        # (4675, 4716)
        dr_down = DBSDataProcessor.compute_streaming_dose_response(
            lfp_vec=[50.0, 51.0, 52.0] + [80.0 + i for i in range(8)],
            ma_vec=[2.0] * 3 + [0.0] * 8,
        )
        self.assertTrue(dr_down["has_titration"])

        # - td_signal with NaN (4968-4969), isolated spike (4984-4989),
        #   use_prop_map=True (5039-5043), and short plateau slice 0.4s..1.0s
        # (5096-5102)
        td_spk = np.sin(2.0 * np.pi * 20.0 * np.arange(1600) / 250.0)
        td_spk[10] = np.nan
        td_spk[500] = 500.0
        DBSDataProcessor.compute_streaming_dose_response(
            lfp_vec=[100.0] * 8 + [60.0] * 8,
            ma_vec=[0.0] * 8 + [1.5] * 8,
            t_sec=[i * 2.0 for i in range(16)],
            td_signal=td_spk,
            fs_td=250.0,
        )
        # Dense spikes dilating to 100% of td_clean + short plateau slice
        td_dense_spk = np.zeros(1600, dtype=float)
        td_dense_spk[::30] = 1000.0
        DBSDataProcessor.compute_streaming_dose_response(
            lfp_vec=[100.0] * 8 + [60.0] * 8,
            ma_vec=[0.0] * 8 + [1.5] * 8,
            t_sec=[i * 0.5 for i in range(16)],
            td_signal=td_dense_spk,
            fs_td=250.0,
        )
        # Short 0.6s plateau slice (150 samples: 100 <= len < 250)
        DBSDataProcessor.compute_streaming_dose_response(
            lfp_vec=[100.0, 102.0, 60.0, 58.0],
            ma_vec=[0.0, 0.0, 1.5, 1.5],
            t_sec=[0.0, 0.3, 0.6, 0.9],
            td_signal=np.sin(2.0 * np.pi * 20.0 * np.arange(600) / 250.0),
            fs_td=250.0,
        )

        # Causal AveragingDuration bucket attribution:
        # (a) NaN block + partial 0 < sb0 < hw_block + censored block +
        #     brief transient dip fallback in _pick_sustained_ed20
        lfp_causal = (
            [float("nan")]
            + [205.0] * 5
            + [200.0] * 6
            + [4294967295.0] * 6
            + [140.0] * 6
            + [190.0] * 6
        )
        ma_causal = [0.0] * 6 + [0.5] * 6 + [0.5] * 6 + [1.0] * 6 + [1.5] * 6
        dr_causal_fb = DBSDataProcessor.compute_streaming_dose_response(
            paired_lfp={"avg_duration_ms": 3000.0, "sample_rate_hz": 2.0},
            lfp_vec=lfp_causal,
            ma_vec=ma_causal,
            t_sec=[i * 0.5 for i in range(len(lfp_causal))],
        )
        self.assertTrue(dr_causal_fb["has_titration"])
        self.assertAlmostEqual(dr_causal_fb["min_guaranteed_hold_sec"], 6.0)
        self.assertAlmostEqual(dr_causal_fb["avg_block_sec"], 3.0)
        self.assertAlmostEqual(dr_causal_fb["i_min_ma"], 0.5)

        # (b) Ultra-short stream with avg_duration_ms=3000 (< 2 causal levels ->
        #     clear & stateless fallback)
        dr_short_causal = DBSDataProcessor.compute_streaming_dose_response(
            paired_lfp={"avg_duration_ms": 3000.0, "sample_rate_hz": 2.0},
            lfp_vec=[100.0, 100.0, 60.0, 60.0],
            ma_vec=[0.0, 0.0, 1.5, 1.5],
            t_sec=[0.0, 0.5, 1.0, 1.5],
        )
        self.assertTrue(dr_short_causal["has_titration"])

        # (c) Sustained ED20 skips 1-step brief lull and locks onto >=6-block
        #     sustained suppression
        lfp_sust = (
            [1000.0] * 30
            + [1000.0] * 6
            + [500.0] * 6
            + [1100.0] * 6
            + [600.0] * 12
            + [450.0] * 12
            + [400.0] * 12
        )
        ma_sust = (
            [0.0] * 30
            + [0.2] * 6
            + [0.4] * 6
            + [0.6] * 6
            + [1.0] * 12
            + [1.5] * 12
            + [2.0] * 12
        )
        dr_sust = DBSDataProcessor.compute_streaming_dose_response(
            paired_lfp={"avg_duration_ms": 3000.0, "sample_rate_hz": 2.0},
            lfp_vec=lfp_sust,
            ma_vec=ma_sust,
            t_sec=[i * 0.5 for i in range(len(lfp_sust))],
        )
        self.assertAlmostEqual(dr_sust["i_min_ma"], 0.6)
        self.assertFalse(dr_sust["steps"][0]["is_brief_hold"])
        self.assertTrue(dr_sust["steps"][1]["is_brief_hold"])

        # (d) Parametric non-plateau rapid incremental ramps (2.0s, 1.0s, 0.5s
        #     per +0.1 mA step up to 4.0 mA) with 3.0s causal lag + 250 Hz TD
        for pkts_per_step in (4, 2, 1):
            ma_grid = [
                round(0.1 * k, 2)
                for k in range(41)
                for _ in range(pkts_per_step)
            ]
            n_r = len(ma_grid)
            true_inst = [
                200.0 + 1800.0 / (1.0 + (m / 1.4) ** 3) for m in ma_grid
            ]
            # Simulate Percept 3.0 s (6-packet) delayed block emission
            lfp_hw = []
            for idx_p in range(n_r):
                b_idx = (idx_p // 6) * 6
                if b_idx == 0:
                    val_hw = float(np.mean(true_inst[: min(n_r, 6)]))
                else:
                    val_hw = float(np.mean(true_inst[b_idx - 6 : b_idx]))
                lfp_hw.append(val_hw)
            t_td = np.arange(n_r * 125, dtype=float) / 250.0
            ma_td = np.repeat(ma_grid, 125)
            env_td = 1.0 + 4.0 / (1.0 + (ma_td / 1.4) ** 3)
            td_ramp = env_td * np.sin(2.0 * np.pi * 20.0 * t_td)
            dr_ramp = DBSDataProcessor.compute_streaming_dose_response(
                paired_lfp={"avg_duration_ms": 3000.0, "sample_rate_hz": 2.0},
                lfp_vec=lfp_hw,
                ma_vec=ma_grid,
                t_sec=[i * 0.5 for i in range(n_r)],
                td_signal=td_ramp,
                fs_td=250.0,
                target_band=(13.0, 30.0),
            )
            self.assertTrue(dr_ramp["has_titration"])
            self.assertGreaterEqual(len(dr_ramp["steps"]), 5)
            self.assertLess(dr_ramp["i_min_ma"], dr_ramp["i_max_ma"])
            self.assertGreater(
                dr_ramp["suggested_upper_lfp"], dr_ramp["suggested_lower_lfp"]
            )
            self.assertIsNotNone(dr_ramp["td_250hz"])
            self.assertGreater(
                dr_ramp["td_250hz"]["suggested_upper_uv"],
                dr_ramp["td_250hz"]["suggested_lower_uv"],
            )

        # Stateless 1-sample-per-0.1mA step_down + NaN + 1-sample tail bin
        ma_down_1s = [round(4.0 - 0.1 * k, 2) for k in range(41)]
        lfp_down_1s = [
            float("nan")
            if k == 3
            else (200.0 + 1800.0 / (1.0 + (ma_down_1s[k] / 1.4) ** 3))
            for k in range(41)
        ]
        # Append isolated 1-sample jump to 4.25 then 4.50? Keep smooth 4.0->0.0
        dr_stateless_ramp = DBSDataProcessor.compute_streaming_dose_response(
            lfp_vec=lfp_down_1s,
            ma_vec=ma_down_1s,
            fs_lfp=2.0,
        )
        self.assertTrue(dr_stateless_ramp["has_titration"])
        self.assertEqual(dr_stateless_ramp["titration_direction"], "step_down")
        self.assertLess(
            dr_stateless_ramp["i_min_ma"], dr_stateless_ramp["i_max_ma"]
        )
        self.assertGreater(
            dr_stateless_ramp["suggested_upper_lfp"],
            dr_stateless_ramp["suggested_lower_lfp"],
        )
        # Stateless ramp with 1-sample isolated bin (raw_cnt_r < 2 skipped)
        dr_tail_bin = DBSDataProcessor.compute_streaming_dose_response(
            lfp_vec=[float(1000 - 20 * k) for k in range(21)],
            ma_vec=[round(0.1 * k, 2) for k in range(20)] + [2.15],
            fs_lfp=2.0,
        )
        self.assertTrue(dr_tail_bin["has_titration"])

        # >=3 plateaus + unified >=6s (2-block) quarter-mA ramp recovery &
        # Focus+Context block classification (included vs excluded transition)
        ma_wide_gap = (
            [0.0] * 18
            + [round(0.1 * k, 2) for k in range(1, 10) for _ in range(4)]
            + [1.0] * 18
            + [float("nan")] * 2
            + [2.0] * 18
            + [3.0] * 18
        )
        lfp_wide_gap = [
            1000.0 if not np.isfinite(m) else (200.0 + 1800.0 / (1.0 + m**2))
            for m in ma_wide_gap
        ]
        dr_wide_gap = DBSDataProcessor.compute_streaming_dose_response(
            paired_lfp={"avg_duration_ms": 3000.0, "sample_rate_hz": 2.0},
            lfp_vec=lfp_wide_gap,
            ma_vec=ma_wide_gap,
        )
        ramp_steps_wg = [s for s in dr_wide_gap["steps"] if s["is_ramp_bin"]]
        self.assertEqual(
            [s["ma_level"] for s in ramp_steps_wg], [0.25, 0.5, 0.75]
        )
        self.assertTrue(
            all(
                s["ramp_ma_min"] <= s["ramp_ma_max"] and s["n_blocks"] >= 2
                for s in ramp_steps_wg
            )
        )
        ctx_wg = dr_wide_gap["context_blocks"]
        self.assertTrue(any(b["included"] for b in ctx_wg))
        self.assertTrue(any(not b["included"] for b in ctx_wg))

        # (e) Hybrid held endpoints (0.0 mA & 4.0 mA) + rapid 1.5s/step middle
        ma_hyb = (
            [0.0] * 24
            + [round(0.1 * k, 2) for k in range(1, 40) for _ in range(3)]
            + [4.0] * 24
        )
        inst_hyb = [200.0 + 1800.0 / (1.0 + (m / 1.5) ** 3) for m in ma_hyb]
        lfp_hyb = [
            float(
                np.mean(
                    inst_hyb[max(0, ((i // 6) * 6) - 6) : max(6, (i // 6) * 6)]
                )
            )
            for i in range(len(ma_hyb))
        ]
        dr_hyb = DBSDataProcessor.compute_streaming_dose_response(
            paired_lfp={"avg_duration_ms": 3000.0, "sample_rate_hz": 2.0},
            lfp_vec=lfp_hyb,
            ma_vec=ma_hyb,
        )
        self.assertGreaterEqual(len(dr_hyb["steps"]), 7)
        self.assertTrue(any(s["is_ramp_bin"] for s in dr_hyb["steps"]))
        self.assertTrue(any(not s["is_ramp_bin"] for s in dr_hyb["steps"]))
        self.assertLess(dr_hyb["i_min_ma"], dr_hyb["i_max_ma"])

        # (f) Steep cliffs: post_onset_knee (Case A) & terminal_cliff_bracket
        #     (Case B)
        dr_case_a = DBSDataProcessor.compute_streaming_dose_response(
            paired_lfp={"avg_duration_ms": 3000.0, "sample_rate_hz": 2.0},
            lfp_vec=[5000.0] * 24 + [1000.0] * 24 + [600.0] * 24 + [300.0] * 24,
            ma_vec=[0.0] * 24 + [1.0] * 24 + [1.5] * 24 + [2.0] * 24,
        )
        self.assertEqual(dr_case_a["cliff_mode"], "post_onset_knee")
        self.assertAlmostEqual(dr_case_a["i_min_ma"], 1.0)
        self.assertAlmostEqual(dr_case_a["i_max_ma"], 1.5)
        self.assertGreater(
            dr_case_a["suggested_upper_lfp"], dr_case_a["suggested_lower_lfp"]
        )

        dr_case_b = DBSDataProcessor.compute_streaming_dose_response(
            paired_lfp={"avg_duration_ms": 3000.0, "sample_rate_hz": 2.0},
            lfp_vec=[1300.0] * 24
            + [1600.0] * 24
            + [1380.0] * 24
            + [350.0] * 30,
            ma_vec=[0.0] * 24 + [0.5] * 24 + [1.0] * 24 + [1.5] * 30,
        )
        self.assertEqual(dr_case_b["cliff_mode"], "terminal_cliff_bracket")
        self.assertAlmostEqual(dr_case_b["i_min_ma"], 1.0)
        self.assertAlmostEqual(dr_case_b["i_max_ma"], 1.5)
        self.assertGreater(
            dr_case_b["suggested_upper_lfp"], dr_case_b["suggested_lower_lfp"]
        )

        # (g) Unconfigured TherapySnapshot thresholds suppressed vs configured
        base_rec = {
            "FirstPacketDateTime": "2025-06-01T10:00:00Z",
            "Channel": "ZERO_THREE_RIGHT",
            "SampleRateInHz": 250.0,
            "TimeDomainData": [1.0] * 250,
        }
        for snap_r in (
            {"UpperLfpThreshold": 30.0, "LowerLfpThreshold": 20.0},
            {
                "LowerLimitInMilliAmps": 0.0,
                "UpperLimitInMilliAmps": 0.0,
                "UpperLfpThreshold": 500.0,
                "LowerLfpThreshold": 250.0,
            },
            {
                "AdaptiveTherapyStatus": "ADBSStatusDef.NOT_CONFIGURED",
                "UpperLfpThreshold": 500.0,
                "LowerLfpThreshold": 250.0,
            },
        ):
            pl_un = DBSDataProcessor.extract_paired_brainsense_lfp_for_channel(
                base_rec,
                lfp_records=[
                    {
                        "FirstPacketDateTime": "2025-06-01T10:00:00Z",
                        "Channel": "ZERO_THREE_RIGHT",
                        "SampleRateInHz": 2.0,
                        "TherapySnapshot": {"Right": snap_r},
                        "LfpData": [{"Right": {"LFP": 900.0, "mA": 1.0}}],
                    }
                ],
            )
            self.assertIsNone(pl_un["upper_thresh"])
            self.assertIsNone(pl_un["lower_thresh"])

    def test_mcr_published_reference_equations_and_branch_saturation(self):
        """Verify Behnke, Strelow, and Busch equations plus MCR branches."""
        fs = 250.0
        t_arr = np.arange(0.0, 4.0, 1.0 / fs)
        bg_b = sum(
            0.05 * np.sin(2.0 * np.pi * float(f_bg) * t_arr)
            for f_bg in range(13, 31)
        )
        s16 = np.sin(2.0 * np.pi * 16.0 * t_arr) + bg_b
        s20 = np.sin(2.0 * np.pi * 20.0 * t_arr) + bg_b
        s24 = np.sin(2.0 * np.pi * 24.0 * t_arr) + bg_b

        # 1. Strelow 2022 ring-only endpoint weights + constant-signal tie
        ring_amps = {
            "0-1-Left": 1.0,
            "1-2-Left": 2.0,
            "2-3-Left": 4.0,
            "0-2-Left": 8.0,
            "1-3-Left": 16.0,
            "0-3-Left": 32.0,
        }
        td_rings = [
            {
                "key": "2025-07-01T10:00:00Z",
                **{
                    ch_k: {
                        "TimeDomainData": (np.sqrt(amp_v) * s20).tolist(),
                        "SampleRateInHz": fs,
                    }
                    for ch_k, amp_v in ring_amps.items()
                },
            }
        ]
        res_st_ring = DBSDataProcessor.prepare_monopolar_review_ranking(
            td_rings,
            params={
                "method": "strelow",
                "feature_mode": "raw_beta",
                "lead_model_overrides": {"Left": "3389"},
            },
        )
        h_st_ring = res_st_ring["hemispheres"]["Left"]
        w_mat_st = h_st_ring["weight_matrix"]
        pairs_st = h_st_ring["weight_pair_codes"]
        c_idx = {c: i for i, c in enumerate(h_st_ring["weight_contacts"])}
        p_idx = {p: j for j, p in enumerate(pairs_st)}
        self.assertAlmostEqual(
            w_mat_st[c_idx["0"]][p_idx["01"]], 6.0 / 11.0, places=6
        )
        self.assertAlmostEqual(
            w_mat_st[c_idx["0"]][p_idx["02"]], 3.0 / 11.0, places=6
        )
        self.assertAlmostEqual(
            w_mat_st[c_idx["0"]][p_idx["03"]], 2.0 / 11.0, places=6
        )
        self.assertAlmostEqual(w_mat_st[c_idx["1"]][p_idx["02"]], 0.0, places=9)
        self.assertAlmostEqual(w_mat_st[c_idx["2"]][p_idx["13"]], 0.0, places=9)

        # Constant 7.0 across all 6 ring pairs -> exact 7.0 on all 4 rings (tie)
        td_const_ring = [
            {
                "key": "2025-07-01T10:05:00Z",
                **{
                    ch_k: {
                        "TimeDomainData": (np.sqrt(14.0) * s20).tolist(),
                        "SampleRateInHz": fs,
                    }
                    for ch_k in ring_amps
                },
            }
        ]
        res_const = DBSDataProcessor.prepare_monopolar_review_ranking(
            td_const_ring,
            params={
                "method": "strelow",
                "feature_mode": "raw_beta",
                "lead_model_overrides": {"Left": "3389"},
            },
        )
        h_const = res_const["hemispheres"]["Left"]
        self.assertIsNone(h_const["top1_contact"])
        self.assertEqual(h_const["agreement"]["status"], "no_consensus")
        self.assertIsNone(
            h_const["methods"]["strelow_ring"]["unique_top_contact"]
        )
        sc_const = list(
            h_const["methods"]["strelow_ring"]["raw_scores"].values()
        )
        for v_c in sc_const:
            self.assertAlmostEqual(v_c, sc_const[0], places=9)

        # Horizontal-only 6-segment recording on B33005: Behnke & Busch missing
        # inputs, leaving Strelow (horizontal_only_2026) as sole available
        # estimator (single_method_tied when equal, single_method when asymmetric).
        horiz_pairs = (
            "1A-1B-Left",
            "1A-1C-Left",
            "1B-1C-Left",
            "2A-2B-Left",
            "2A-2C-Left",
            "2B-2C-Left",
        )
        td_horiz_const = [
            {
                "key": "2025-07-01T10:06:00Z",
                **{
                    ch_k: {
                        "TimeDomainData": (np.sqrt(14.0) * s20).tolist(),
                        "SampleRateInHz": fs,
                    }
                    for ch_k in horiz_pairs
                },
            }
        ]
        h_horiz_const = DBSDataProcessor.prepare_monopolar_review_ranking(
            td_horiz_const,
            params={
                "method": "comparison",
                "feature_mode": "raw_beta",
                "lead_model_overrides": {"Left": "B33005"},
            },
        )["hemispheres"]["Left"]
        self.assertEqual(
            h_horiz_const["agreement"]["status"], "single_method_tied"
        )
        self.assertEqual(
            h_horiz_const["agreement"]["presentation_label"],
            "Single-method estimate",
        )
        td_horiz_asym = [
            {
                "key": "2025-07-01T10:07:00Z",
                **{
                    ch_k: {
                        "TimeDomainData": (
                            (4.0 if "1A" in ch_k else 1.0) * s20
                        ).tolist(),
                        "SampleRateInHz": fs,
                    }
                    for ch_k in horiz_pairs
                },
            }
        ]
        h_horiz_asym = DBSDataProcessor.prepare_monopolar_review_ranking(
            td_horiz_asym,
            params={
                "method": "comparison",
                "feature_mode": "raw_beta",
                "lead_model_overrides": {"Left": "B33005"},
            },
        )["hemispheres"]["Left"]
        self.assertEqual(h_horiz_asym["agreement"]["status"], "single_method")
        self.assertEqual(
            h_horiz_asym["agreement"]["presentation_label"],
            "Single-method estimate",
        )

        # 2. Behnke 1/d^2 vs 1/d + Strelow exponent decoupling + overrides
        td_15 = [
            {
                "key": "2025-07-01T10:10:00Z",
                "0-1-Left": {
                    "TimeDomainData": (1.2 * s20).tolist(),
                    "SampleRateInHz": fs,
                },
                "1-2-Left": {
                    "TimeDomainData": (2.5 * s20).tolist(),
                    "SampleRateInHz": fs,
                },
                "2-3-Left": {
                    "TimeDomainData": (1.8 * s20).tolist(),
                    "SampleRateInHz": fs,
                },
                "0-2-Left": {
                    "TimeDomainData": (3.4 * s16).tolist(),
                    "SampleRateInHz": fs,
                },
                "1-3-Left": {
                    "TimeDomainData": (2.2 * s24).tolist(),
                    "SampleRateInHz": fs,
                },
                "0-3-Left": {
                    "TimeDomainData": (1.4 * s20).tolist(),
                    "SampleRateInHz": fs,
                },
                "1A-1B-Left": {
                    "TimeDomainData": (3.1 * s16).tolist(),
                    "SampleRateInHz": fs,
                },
                "1A-1C-Left": {
                    "TimeDomainData": (1.5 * s20).tolist(),
                    "SampleRateInHz": fs,
                },
                "1B-1C-Left": {
                    "TimeDomainData": (3.2 * s16).tolist(),
                    "SampleRateInHz": fs,
                },
                "2A-2B-Left": {
                    "TimeDomainData": (1.8 * s24).tolist(),
                    "SampleRateInHz": fs,
                },
                "2A-2C-Left": {
                    "TimeDomainData": (1.9 * s24).tolist(),
                    "SampleRateInHz": fs,
                },
                "2B-2C-Left": {
                    "TimeDomainData": (1.4 * s20).tolist(),
                    "SampleRateInHz": fs,
                },
                "1A-2A-Left": {
                    "TimeDomainData": (2.9 * s24).tolist(),
                    "SampleRateInHz": fs,
                },
                "1B-2B-Left": {
                    "TimeDomainData": (2.6 * s16).tolist(),
                    "SampleRateInHz": fs,
                },
                "1C-2C-Left": {
                    "TimeDomainData": (0.8 * s20).tolist(),
                    "SampleRateInHz": fs,
                },
            }
        ]
        r_d2 = DBSDataProcessor.prepare_monopolar_review_ranking(
            td_15,
            params={
                "method": "behnke",
                "feature_mode": "raw_beta",
                "distance_exponent": 2.0,
                "lead_model_overrides": {"Left": "B33005"},
            },
        )["hemispheres"]["Left"]
        r_d1 = DBSDataProcessor.prepare_monopolar_review_ranking(
            td_15,
            params={
                "method": "behnke",
                "feature_mode": "raw_beta",
                "distance_exponent": 1.0,
                "lead_model_overrides": {"Left": "B33005"},
            },
        )["hemispheres"]["Left"]
        self.assertEqual(
            r_d2["methods"]["strelow"]["raw_scores"],
            r_d1["methods"]["strelow"]["raw_scores"],
        )
        self.assertNotEqual(
            r_d2["methods"]["behnke"]["raw_scores"],
            r_d1["methods"]["behnke"]["raw_scores"],
        )
        # Outer rings 0 and 3 unscored in Busch
        self.assertNotIn("0", r_d2["methods"]["busch"]["ranks"])
        self.assertNotIn("3", r_d2["methods"]["busch"]["ranks"])

        # Frequency-first Busch: co-peaking 0-2 & 1B-2B at 16 Hz beats 1A-2A at 24 Hz
        self.assertEqual(r_d2["methods"]["busch"]["unique_top_contact"], "1B")

        # Exact C_cb row-sum == S_c identity across linear methods
        for anchor_m in ("off", "auto"):
            for sim_m in ("inverse_distance", "exp_neg_distance"):
                for m_name in ("behnke", "strelow"):
                    h_chk = DBSDataProcessor.prepare_monopolar_review_ranking(
                        td_15,
                        params={
                            "method": m_name,
                            "feature_mode": "raw_beta",
                            "ring_anchor_mode": anchor_m,
                            "similarity_mode": sim_m,
                            "lead_model_overrides": {"Left": "B33005"},
                        },
                    )["hemispheres"]["Left"]
                    sc_map = h_chk["methods"][m_name]["raw_scores"]
                    c_mat = np.asarray(h_chk["contrib_matrix"], dtype=float)
                    for idx_c, c_id in enumerate(h_chk["weight_contacts"]):
                        self.assertAlmostEqual(
                            float(np.sum(c_mat[idx_c])),
                            float(sc_map[c_id]),
                            places=9,
                        )

        # Strelow strelow_horiz_mm override + horizontal_only_2026
        h_ovr = DBSDataProcessor.prepare_monopolar_review_ranking(
            td_15,
            params={
                "method": "strelow",
                "feature_mode": "raw_beta",
                "strelow_horiz_mm": 1.33,
                "lead_model_overrides": {"Left": "B33005"},
            },
        )["hemispheres"]["Left"]
        self.assertEqual(h_ovr["methods"]["strelow"]["status"], "available")
        for anc_h26 in ("off", "auto"):
            h_h26 = DBSDataProcessor.prepare_monopolar_review_ranking(
                td_15,
                params={
                    "method": "strelow",
                    "feature_mode": "raw_beta",
                    "strelow_variant": "horizontal_only_2026",
                    "ring_anchor_mode": anc_h26,
                    "lead_model_overrides": {"Left": "B33005"},
                },
            )["hemispheres"]["Left"]
            self.assertEqual(h_h26["methods"]["strelow"]["status"], "available")

        # Vertical-only segments under horizontal_only_2026 -> missing_inputs
        td_vert_only = [
            {
                "key": "2025-07-01T10:15:00Z",
                "1A-2A-Left": {
                    "TimeDomainData": (2.0 * s20).tolist(),
                    "SampleRateInHz": fs,
                },
            }
        ]
        h_v26 = DBSDataProcessor.prepare_monopolar_review_ranking(
            td_vert_only,
            params={
                "method": "strelow",
                "feature_mode": "raw_beta",
                "strelow_variant": "horizontal_only_2026",
                "lead_model_overrides": {"Left": "B33005"},
            },
        )["hemispheres"]["Left"]
        self.assertEqual(
            h_v26["methods"]["strelow"]["status"], "missing_inputs"
        )
        self.assertIsNone(h_v26["methods"]["strelow"]["raw_scores"])

        # 3. Mismatched Welch bin grid across Busch pairs -> invalid_signal
        def _fake_mismatch_grid(sig, **kwargs):
            del kwargs
            is_alt = int(round(sig[0])) == 4
            f_grid = [17.0, 20.0, 23.0] if is_alt else [18.0, 22.0]
            p_grid = [2.5] * len(f_grid)
            return {
                "success": True,
                "fooof_global": {
                    "freqs": f_grid,
                    "psd": p_grid,
                    "aperiodic_curve": [0.0] * len(f_grid),
                    "modeled_log": [0.4] * len(f_grid),
                    "peaks_curve": [0.4] * len(f_grid),
                    "exponent": 1.0,
                    "offset": 0.0,
                    "r2": 0.96,
                    "peaks": [{"cf": 20.0, "pw": 0.4, "bw": 2.0}],
                },
                "beta_peak": {"is_fallback": False, "pw_db": 4.0, "cf": 20.0},
                "bursts": [],
            }

        td_mismatch_fs = [
            {
                "key": "2025-07-01T10:28:00Z",
                **{
                    k: {
                        "TimeDomainData": (
                            float(idx_m)
                            + 0.1 * np.sin(np.arange(100, dtype=float))
                        ).tolist(),
                        "SampleRateInHz": fs,
                    }
                    for idx_m, k in enumerate(td_15[0])
                    if k != "key"
                },
            }
        ]
        with patch.object(
            DBSDataProcessor,
            "_get_cached_beta_analysis",
            side_effect=_fake_mismatch_grid,
        ):
            h_mm = DBSDataProcessor.prepare_monopolar_review_ranking(
                td_mismatch_fs,
                params={
                    "method": "busch",
                    "feature_mode": "fooof_periodic_13_30",
                    "lead_model_overrides": {"Left": "B33005"},
                },
            )["hemispheres"]["Left"]
        self.assertEqual(h_mm["methods"]["busch"]["status"], "invalid_signal")
        self.assertIn(
            "busch_missing_spectral_grid",
            h_mm["methods"]["busch"]["reason_codes"],
        )

        # 4. Dynamic 2-method ring agreement on 3389 -> 2/2 methods agree
        self.assertEqual(
            h_st_ring["agreement"]["presentation_label"],
            "2/2 methods agree",
        )
        self.assertEqual(h_st_ring["agreement"]["agreed_contact"], "3")
        self.assertEqual(h_st_ring["top1_contact"], "3")
        with patch.object(
            DBSDataProcessor,
            "compute_muller_ring_level_estimates",
            return_value=DBSDataProcessor._unavail_method_result(
                "muller_ring",
                "muller_pattern_based_ring_v1",
                "missing_inputs",
                ["missing_ring_pairs"],
            ),
        ):
            h_ring_single = DBSDataProcessor.prepare_monopolar_review_ranking(
                td_rings,
                params={
                    "method": "comparison",
                    "feature_mode": "raw_beta",
                    "lead_model_overrides": {"Left": "3389"},
                },
            )["hemispheres"]["Left"]
        self.assertEqual(
            h_ring_single["agreement"]["presentation_label"],
            "Single-method estimate",
        )
        self.assertEqual(h_ring_single["default_ui_mode"], "strelow_ring")
        self.assertEqual(h_ring_single["top1_contact"], "3")

        # 5. Full 15-pair 1/1/1 split (Behnke=2B, Strelow=2A, Busch=1C)
        split_15_spec = {
            "0-1-Left": [0.2, 0.2],
            "1-2-Left": [0.2, 0.2],
            "2-3-Left": [0.2, 0.2],
            "0-2-Left": [20.0, 0.0],
            "1-3-Left": [0.0, 1.0],
            "0-3-Left": [0.2, 0.2],
            "1A-1B-Left": [0.2, 0.2],
            "1A-1C-Left": [0.2, 0.2],
            "1B-1C-Left": [0.2, 0.2],
            "2A-2B-Left": [5.0, 5.0],
            "2A-2C-Left": [1.0, 1.0],
            "2B-2C-Left": [5.0, 5.0],
            "1A-2A-Left": [0.0, 21.0],
            "1B-2B-Left": [0.0, 0.0],
            "1C-2C-Left": [4.0, 0.0],
        }
        split_15_items = list(split_15_spec.items())

        def _fake_split(sig, **kwargs):
            del kwargs
            p_bins = [float(x) for x in split_15_items[int(round(sig[0]))][1]]
            return {
                "success": True,
                "fooof_global": {
                    "freqs": [18.0, 22.0],
                    "psd": p_bins,
                    "aperiodic_curve": [0.0, 0.0],
                    "modeled_log": [
                        np.log10(max(p_bins[0], 1e-6)),
                        np.log10(max(p_bins[1], 1e-6)),
                    ],
                    "peaks_curve": [
                        np.log10(max(p_bins[0] + 1.0, 1.0)),
                        np.log10(max(p_bins[1] + 1.0, 1.0)),
                    ],
                    "exponent": 1.0,
                    "offset": 0.0,
                    "r2": 0.96,
                    "peaks": [{"cf": 18.0, "pw": 0.4, "bw": 2.0}],
                },
                "beta_peak": {"is_fallback": False, "pw_db": 4.0, "cf": 18.0},
                "bursts": [],
            }

        td_split15 = [
            {
                "key": "2025-07-01T10:35:00Z",
                **{
                    k: {
                        "TimeDomainData": (
                            float(i_k)
                            + 0.1 * np.sin(np.arange(100, dtype=float))
                        ).tolist(),
                        "SampleRateInHz": fs,
                    }
                    for i_k, (k, _) in enumerate(split_15_items)
                },
            }
        ]
        with patch.object(
            DBSDataProcessor,
            "_get_cached_beta_analysis",
            side_effect=_fake_split,
        ):
            h_sp15 = DBSDataProcessor.prepare_monopolar_review_ranking(
                td_split15,
                params={
                    "method": "ensemble",
                    "contact_scope": "segments_only",
                    "lead_model_overrides": {"Left": "B33005"},
                },
            )["hemispheres"]["Left"]
        self.assertEqual(
            h_sp15["methods"]["behnke"]["unique_top_contact"], "2B"
        )
        self.assertEqual(
            h_sp15["methods"]["strelow"]["unique_top_contact"], "2A"
        )
        self.assertEqual(h_sp15["methods"]["busch"]["unique_top_contact"], "1C")
        self.assertEqual(
            h_sp15["agreement"]["presentation_label"], "No contact consensus"
        )
        self.assertIsNone(h_sp15["top1_contact"])
        # Verify exploratory aggregate is exact uninflated 3-method mean
        e_sc = h_sp15["methods"]["behnke"]["relative_scores"]
        s_sc = h_sp15["methods"]["strelow"]["relative_scores"]
        b_sc = h_sp15["methods"]["busch"]["relative_scores"]
        for cid_k, ens_val in h_sp15["agreement"]["exploratory_aggregate"][
            "mean_relative_scores"
        ].items():
            exp_ens = (e_sc[cid_k] + s_sc[cid_k] + b_sc[cid_k]) / 3.0
            self.assertAlmostEqual(ens_val, exp_ens, places=9)

        # 6. Zero-beta 15-pair montage -> inconclusive (no silent LZC fallback)
        def _fake_zero_beta(sig, **kwargs):
            del sig, kwargs
            return {
                "success": True,
                "fooof_global": {
                    "freqs": [16.0, 20.0, 24.0],
                    "psd": [1.0, 0.8, 0.6],
                    "aperiodic_curve": [0.0, -0.1, -0.22],
                    "modeled_log": [0.0, -0.1, -0.22],
                    "peaks_curve": [0.0, 0.0, 0.0],
                    "exponent": 1.4,
                    "offset": 0.2,
                    "r2": 0.98,
                    "peaks": [],
                },
                "beta_peak": {"is_fallback": True, "pw_db": 0.0, "cf": 0.0},
                "bursts": [],
            }

        with patch.object(
            DBSDataProcessor,
            "_get_cached_beta_analysis",
            side_effect=_fake_zero_beta,
        ):
            mcr_zb = DBSDataProcessor.prepare_monopolar_review_ranking(
                td_split15,
                params={
                    "method": "ensemble",
                    "feature_mode": "fooof_periodic_13_30",
                    "lead_model_overrides": {"Left": "B33005"},
                },
            )
        h_zb = mcr_zb["hemispheres"]["Left"]
        self.assertEqual(h_zb["methods"]["behnke"]["status"], "invalid_signal")
        self.assertIn(
            "no_usable_beta_support",
            h_zb["methods"]["behnke"]["reason_codes"],
        )
        self.assertIsNone(h_zb["top1_contact"])
        self.assertIsNone(h_zb["top1_adbs_contact"])
        self.assertEqual(
            h_zb["agreement"]["presentation_label"], "Estimate unavailable"
        )

        # 7. fuse_mcr_with_therapeutic_window malformed/non-dict/invalid-float rows
        fused_edge = DBSDataProcessor.fuse_mcr_with_therapeutic_window(
            [
                "not_a_dict",
                {"Contact": "1A", "CompositeScore": 85.0, "Rank": 1},
            ],
            [
                "not_a_dict",
                {"Contact": "   "},
                {"Contact": "1A", "Effect_mA": "invalid", "SE_mA": -0.5},
            ],
        )
        self.assertEqual(len(fused_edge), 1)
        self.assertEqual(fused_edge[0]["TW_Class"], "Unassessed")

    def test_peri_event_full_buffer_lookaround_regime_and_band_branches(self):
        """Verify full-buffer peri-event lookaround, cDBS/aDBS regime filters,
        paired Stim delta, and mixed sensing-band warnings.
        """
        t0 = pd.Timestamp("2025-08-01T08:00:00Z")
        ep1_dts = [
            (t0 + pd.Timedelta(minutes=10 * k)).isoformat() for k in range(16)
        ]
        ep2_dts = [
            (t0 + pd.Timedelta(hours=6, minutes=10 * k)).isoformat()
            for k in range(19)
        ]
        ep1_lfp = [120.0, 122.0, 118.0, 121.0, 120.0, 119.0, 121.0, 120.0] + [
            85.0,
            80.0,
            78.0,
            82.0,
            84.0,
            90.0,
            95.0,
            100.0,
        ]
        ep2_lfp = [140.0, 142.0] + [
            100.0,
            92.0,
            88.0,
            90.0,
            94.0,
            96.0,
            98.0,
            102.0,
            105.0,
            108.0,
            110.0,
            112.0,
            115.0,
            118.0,
            120.0,
            122.0,
            125.0,
        ]
        mixed_plot_data = [
            {
                "Hemisphere": "Left",
                "DateTime": ep1_dts + ep2_dts,
                "LFP": ep1_lfp + ep2_lfp,
                "Amplitude": ([1.5] * 16) + ([2.4] * 3 + [1.7] * 16),
                "UpperLfpThresholdSequence": ([float("nan")] * 16)
                + ([160.0] * 19),
                "LowerLfpThresholdSequence": ([float("nan")] * 16)
                + ([90.0] * 19),
                "AdaptiveModeSequence": ([False] + ["DISABLED"] * 15)
                + (["DUAL_THRESHOLD"] * 19),
                "MonitorFrequencySequence": ([16.6] * 16) + ([21.5] * 19),
            }
        ]
        ev_df = pd.DataFrame(
            [
                {"DateTime": ep1_dts[7], "EventName": "Medication"},
                {"DateTime": ep2_dts[1], "EventName": "Medication"},
            ]
        )

        # 1. Full-buffer lookaround across x_range start boundary (ep2_dts[1]
        # retains pre-event baseline bin ep2_dts[0] outside x_range)
        res_zoom = DBSDataProcessor.compute_event_triggered_lfp_response(
            mixed_plot_data,
            ev_df,
            x_range=(ep2_dts[1], ep2_dts[-1]),
            regime_filter="all",
        )
        self.assertTrue(res_zoom["has_events"])
        self.assertEqual(res_zoom["hemispheres"]["Left"]["n_events"], 1)
        self.assertAlmostEqual(
            res_zoom["hemispheres"]["Left"]["paired_median_amp_delta_ma"],
            -0.7,
            places=2,
        )

        # 2. All regimes (plus invalid regime fallback -> 'all') pools cDBS + aDBS
        res_all = DBSDataProcessor.compute_event_triggered_lfp_response(
            mixed_plot_data, ev_df, regime_filter="bogus_mode"
        )
        self.assertEqual(res_all["active_regime_filter"], "all")
        self.assertEqual(res_all["regime_counts"], {"cdbs": 1, "adbs": 1})
        self.assertTrue(res_all["hemispheres"]["Left"]["mixed_sensing_bands"])
        self.assertEqual(
            res_all["hemispheres"]["Left"]["sensing_band_hz_values"],
            [16.6, 21.5],
        )

        # 3. Closed-Loop aDBS filter skips cDBS events (line 3043)
        res_adbs = DBSDataProcessor.compute_event_triggered_lfp_response(
            mixed_plot_data, ev_df, regime_filter="adbs"
        )
        self.assertTrue(res_adbs["has_events"])
        self.assertEqual(res_adbs["hemispheres"]["Left"]["n_events"], 1)
        self.assertEqual(res_adbs["regime_counts"], {"cdbs": 1, "adbs": 1})

        # 4. Open-Loop cDBS filter skips aDBS events
        res_cdbs = DBSDataProcessor.compute_event_triggered_lfp_response(
            mixed_plot_data, ev_df, regime_filter="cdbs"
        )
        self.assertTrue(res_cdbs["has_events"])
        self.assertEqual(res_cdbs["hemispheres"]["Left"]["n_events"], 1)

        # 5. Pure cDBS cohort filtered by 'adbs' -> n_valid_events == 0
        pure_cdbs_ev = pd.DataFrame(
            [{"DateTime": ep1_dts[7], "EventName": "Medication"}]
        )
        res_none = DBSDataProcessor.compute_event_triggered_lfp_response(
            mixed_plot_data, pure_cdbs_ev, regime_filter="adbs"
        )
        self.assertFalse(res_none["has_events"])
        self.assertEqual(res_none["regime_counts"], {"cdbs": 1, "adbs": 0})

    def test_circadian_distribution_shifts_all_regimes_and_tuning_codes(self):
        """Saturate all branches of compute_circadian_distribution_shifts."""
        # 1. Empty input -> available=False
        self.assertEqual(
            DBSDataProcessor.compute_circadian_distribution_shifts([]),
            {
                "available": False,
                "hemispheres": {},
                "window_hours": (
                    DBSDataProcessor.DEFAULT_CIRCADIAN_WINDOW_HOURS
                ),
            },
        )

        # 2. < 2 valid samples after filtering -> available=False
        too_short = [
            {
                "Hemisphere": "Left",
                "DateTime": ["2025-06-01T10:00:00Z"],
                "LFP": [120.0],
                "Amplitude": [2.0],
            }
        ]
        self.assertFalse(
            DBSDataProcessor.compute_circadian_distribution_shifts(
                too_short, allowed_dates=["2025-06-01"]
            )["available"]
        )

        # 3. Scale reprogrammed (64-pt SINGLE_THRESHOLD -> 256-pt DUAL + Hz
        # change), stray 1-sample sub-episode skipped, night-only episode
        # (use_aw=False -> scope_used='all_hours'), empty channel/Hz fallback
        reprog_data = [
            {
                "Hemisphere": "Left",
                "Channel": "0–2",
                "MonitorFrequencyHz": 17.5,
                "DateTime": [
                    "2025-06-01T02:00:00Z",
                    "2025-06-01T02:10:00Z",
                    "2025-06-03T10:00:00Z",
                    "2025-06-06T09:00:00Z",
                    "2025-06-06T14:00:00Z",
                ],
                "LFP": [100.0, 110.0, 150.0, 200.0, 220.0],
                "Amplitude": [float("nan")] * 5,
                "UpperLfpThresholdSequence": [
                    180.0,
                    180.0,
                    180.0,
                    260.0,
                    260.0,
                ],
                "LowerLfpThresholdSequence": [80.0, 80.0, 80.0, 120.0, 120.0],
                "AdaptiveModeSequence": [
                    "SINGLE_THRESHOLD",
                    "SINGLE_THRESHOLD",
                    "DUAL_THRESHOLD",
                    "DUAL_THRESHOLD",
                    "DUAL_THRESHOLD",
                ],
                "SensingChannelSequence": ["", "", "", "1–3", "1–3"],
                "MonitorFrequencySequence": [
                    float("nan"),
                    float("nan"),
                    17.5,
                    21.5,
                    21.5,
                ],
            }
        ]
        res_rep = DBSDataProcessor.compute_circadian_distribution_shifts(
            reprog_data
        )
        self.assertTrue(res_rep["available"])
        lh_rep = res_rep["hemispheres"]["Left"]
        self.assertFalse(lh_rep["scale_compatible"])
        self.assertEqual(len(lh_rep["episodes"]), 2)
        self.assertEqual(lh_rep["episodes"][0]["scope_used"], "all_hours")
        self.assertEqual(lh_rep["episodes"][0]["fft_pts"], 64)
        self.assertEqual(lh_rep["episodes"][1]["fft_pts"], 256)
        self.assertIsNone(lh_rep["episodes"][0]["awake"]["amp_p50"])
        self.assertEqual(
            lh_rep["tuning_summary"]["tuning_code"], "scale_reprogrammed"
        )

        # 4. Closed-loop suppression (Left: LFP -30%, mA +0.5) &
        # Downward baseline drift without mA increase (Right: LFP -35%, mA 0.0,
        # cDBS with no thresholds)
        bilat_supp = [
            {
                "Hemisphere": "Left",
                "Channel": "1–3",
                "MonitorFrequencyHz": 19.5,
                "DateTime": [
                    "2025-06-01T09:00:00Z",
                    "2025-06-01T15:00:00Z",
                    "2025-06-05T02:00:00Z",
                    "2025-06-05T09:00:00Z",
                    "2025-06-05T15:00:00Z",
                ],
                "LFP": [300.0, 320.0, 120.0, 200.0, 210.0],
                "Amplitude": [1.5, 1.5, 1.2, 2.1, 2.2],
                "UpperLfpThresholdSequence": [350.0] * 5,
                "LowerLfpThresholdSequence": [150.0] * 5,
                "AdaptiveModeSequence": ["DUAL_THRESHOLD"] * 5,
            },
            {
                "Hemisphere": "Right",
                "Channel": "9–11",
                "MonitorFrequencyHz": 19.5,
                "DateTime": [
                    "2025-06-01T09:00:00Z",
                    "2025-06-01T15:00:00Z",
                    "2025-06-05T09:00:00Z",
                    "2025-06-05T15:00:00Z",
                ],
                "LFP": [300.0, 320.0, 180.0, 190.0],
                "Amplitude": [float("nan")] * 4,
                "UpperLfpThresholdSequence": [float("nan")] * 4,
                "LowerLfpThresholdSequence": [float("nan")] * 4,
                "AdaptiveModeSequence": ["OFF"] * 4,
            },
        ]
        res_supp = DBSDataProcessor.compute_circadian_distribution_shifts(
            bilat_supp
        )
        self.assertEqual(
            res_supp["hemispheres"]["Left"]["tuning_summary"]["tuning_code"],
            "closed_loop_suppression",
        )
        self.assertEqual(
            res_supp["hemispheres"]["Right"]["tuning_summary"]["tuning_code"],
            "downward_baseline_drift",
        )
        self.assertEqual(
            res_supp["hemispheres"]["Right"]["episodes"][0]["regime"], "cDBS"
        )
        self.assertIsNone(
            res_supp["hemispheres"]["Right"]["latest_upper_threshold"]
        )

        # 5. Upward baseline drift (Left: +50%) & Compressed sleep-wake range
        # (Right: 1 episode, sleep drop -2%)
        drift_and_comp = [
            {
                "Hemisphere": "Left",
                "Channel": "1–3",
                "MonitorFrequencyHz": 19.5,
                "DateTime": [
                    "2025-06-01T09:00:00Z",
                    "2025-06-01T15:00:00Z",
                    "2025-06-05T09:00:00Z",
                    "2025-06-05T15:00:00Z",
                ],
                "LFP": [200.0, 220.0, 310.0, 340.0],
                "Amplitude": [2.0, 2.0, 2.1, 2.1],
            },
            {
                "Hemisphere": "Right",
                "Channel": "9–11",
                "MonitorFrequencyHz": 19.5,
                "DateTime": [
                    "2025-06-01T02:00:00Z",
                    "2025-06-01T09:00:00Z",
                    "2025-06-01T15:00:00Z",
                ],
                "LFP": [198.0, 200.0, 202.0],
                "Amplitude": [2.0, 2.0, 2.0],
            },
        ]
        res_dc = DBSDataProcessor.compute_circadian_distribution_shifts(
            drift_and_comp
        )
        self.assertEqual(
            res_dc["hemispheres"]["Left"]["tuning_summary"]["tuning_code"],
            "upward_baseline_drift",
        )
        self.assertEqual(
            res_dc["hemispheres"]["Right"]["tuning_summary"]["tuning_code"],
            "compressed_sleep_wake_range",
        )

        # 6. Afternoon wearing-off tail (Left: sleep -40%, aft/mor P90 >= 1.25)
        # & Stable circadian separation (Right: sleep -40%, aft/mor ~1.0)
        wear_and_stable = [
            {
                "Hemisphere": "Left",
                "Channel": "1–3",
                "MonitorFrequencyHz": 19.5,
                "DateTime": [
                    "2025-06-01T02:00:00Z",
                    "2025-06-01T09:00:00Z",
                    "2025-06-01T16:00:00Z",
                ],
                "LFP": [100.0, 180.0, 260.0],
                "Amplitude": [1.5, 2.0, 2.2],
            },
            {
                "Hemisphere": "Right",
                "Channel": "9–11",
                "MonitorFrequencyHz": 19.5,
                "DateTime": [
                    "2025-06-01T02:00:00Z",
                    "2025-06-01T09:00:00Z",
                    "2025-06-01T16:00:00Z",
                ],
                "LFP": [100.0, 200.0, 205.0],
                "Amplitude": [1.5, 2.0, 2.0],
            },
        ]
        res_ws = DBSDataProcessor.compute_circadian_distribution_shifts(
            wear_and_stable
        )
        self.assertEqual(
            res_ws["hemispheres"]["Left"]["tuning_summary"]["tuning_code"],
            "afternoon_wearing_off_tail",
        )
        self.assertEqual(
            res_ws["hemispheres"]["Right"]["tuning_summary"]["tuning_code"],
            "stable_circadian_separation",
        )

        # 7. Custom window_hours override, >42 raindrop subsampling, & mixed
        # cross-episode aDBS thresholds (suppressing circadian threshold lines)
        dense_dts = [f"2025-06-01T19:{m:02d}:00Z" for m in range(50)] + [
            "2025-06-05T19:00:00Z",
            "2025-06-05T19:10:00Z",
        ]
        dense_lfps = [150.0 + float(i % 17) * 5.0 for i in range(50)] + [
            220.0,
            240.0,
        ]
        dense_amps = [1.5 + float(i % 5) * 0.3 for i in range(50)] + [
            2.1,
            2.4,
        ]
        dense_u = [260.0] * 50 + [340.0, 340.0]
        dense_l = [120.0] * 50 + [180.0, 180.0]
        res_cust = DBSDataProcessor.compute_circadian_distribution_shifts(
            [
                {
                    "Hemisphere": "Left",
                    "Channel": "1–3",
                    "MonitorFrequencyHz": 19.5,
                    "DateTime": dense_dts,
                    "LFP": dense_lfps,
                    "Amplitude": dense_amps,
                    "UpperLfpThresholdSequence": dense_u,
                    "LowerLfpThresholdSequence": dense_l,
                    "AdaptiveModeSequence": ["DUAL_THRESHOLD"] * 52,
                }
            ],
            window_hours={
                "morning": (7, 12),
                "evening": [18, 21],
                "night": (21, 7),
                "awake": "invalid",  # type: ignore[dict-item]
            },
        )
        self.assertEqual(res_cust["window_hours"]["morning"], (7, 12))
        self.assertEqual(res_cust["window_hours"]["evening"], (18, 21))
        self.assertEqual(res_cust["window_hours"]["awake"], (6, 22))
        ev_stats = res_cust["hemispheres"]["Left"]["circadian_windows"][
            "evening"
        ]
        self.assertIsNotNone(ev_stats)
        self.assertEqual(len(ev_stats["rain_y"]), 28)
        self.assertIsNone(
            res_cust["hemispheres"]["Left"]["circadian_upper_threshold"]
        )
        self.assertIsNone(
            res_cust["hemispheres"]["Left"]["circadian_lower_threshold"]
        )

        # 8. Hardware 3,276,800 ms (16-bit * 50 ms) tick-wrap alignment in
        # extract_paired_brainsense_lfp_for_channel (dsp/streaming.py:832)
        wrap_td = {
            "Channel": "ZERO_TWO_LEFT",
            "SampleRateInHz": 250.0,
            "FirstPacketDateTime": "2025-04-15T10:00:00.000Z",
            "TicksInMses": "3277800,3278000",
            "GlobalPacketSizes": "50,50",
            "GlobalSequences": "1,2",
            "TimeDomainData": [1.0] * 100,
        }
        wrap_lfp = {
            "Channel": "ZERO_TWO_LEFT",
            "SampleRateInHz": 2.0,
            "FirstPacketDateTime": "2025-04-15T10:00:00.000Z",
            "LfpData": [
                {"TicksInMs": 1000, "Seq": 1, "Left": {"LFP": 120, "mA": 1.5}},
                {"TicksInMs": 1500, "Seq": 2, "Left": {"LFP": 115, "mA": 1.5}},
            ],
        }
        paired_wrap = (
            DBSDataProcessor.extract_paired_brainsense_lfp_for_channel(
                wrap_td, lfp_records=[wrap_lfp], ch_key="ZERO_TWO_LEFT"
            )
        )
        self.assertIsInstance(paired_wrap, dict)
        self.assertGreater(len(paired_wrap), 0)


if __name__ == "__main__":
    unittest.main()
