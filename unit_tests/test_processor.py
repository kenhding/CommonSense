import os
import sys

sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
)

import unittest

import numpy as np
import pandas as pd
from processor import DataProcessor


class TestDataProcessor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Create a self-contained mock dataset for reliable, portable testing
        cls.anon_data = {
            "DiagnosticData": {
                "LFPTrendLogs": {
                    "HemisphereLocationDef.Left": {},
                    "HemisphereLocationDef.Right": {},
                },
                "EventLogs": [
                    {
                        "DateTime": "2025-04-22T16:15:20Z",
                        "ParameterTrendId": "ParameterTrendIdDef.ActiveGroup",
                        "NewGroupId": "GroupIdDef.GROUP_C",
                        "OldGroupId": "GroupIdDef.GROUP_A",
                    },
                    {
                        "DateTime": "2025-04-22T16:44:38Z",
                        "ParameterTrendId": "ParameterTrendIdDef.ActiveGroup",
                        "NewGroupId": "GroupIdDef.GROUP_A",
                        "OldGroupId": "GroupIdDef.GROUP_C",
                    },
                ],
            },
            "GroupHistory": [
                {
                    "SessionDate": "2025-04-01T10:00:00Z",
                    "Groups": [
                        {
                            "GroupId": "GroupIdDef.GROUP_A",
                            "ActiveGroup": True,
                            "ProgramSettings": {
                                "SensingChannel": [
                                    {
                                        "HemisphereLocation": "HemisphereLocationDef.Left",
                                        "AdaptiveTherapyStatus": "AdaptiveTherapyStatusDef.NOT_CONFIGURED",
                                        "UpperLfpThreshold": 30.0,
                                        "LowerLfpThreshold": 20.0,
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
                                        "HemisphereLocation": "HemisphereLocationDef.Left",
                                        "AdaptiveTherapyStatus": "AdaptiveTherapyStatusDef.RUNNING",
                                        "UpperLfpThreshold": 512.0,
                                        "LowerLfpThreshold": 53.0,
                                    }
                                ]
                            },
                        },
                    ],
                },
                {
                    "SessionDate": "2025-05-07T10:00:00Z",
                    "Groups": [
                        {
                            "GroupId": "GroupIdDef.GROUP_C",
                            "ActiveGroup": False,
                            "ProgramSettings": {
                                "SensingChannel": [
                                    {
                                        "HemisphereLocation": "HemisphereLocationDef.Left",
                                        "AdaptiveTherapyStatus": "AdaptiveTherapyStatusDef.SUSPENDED",
                                        "UpperLfpThreshold": 512.0,
                                        "LowerLfpThreshold": 53.0,
                                    }
                                ]
                            },
                        }
                    ],
                },
            ],
        }

    def test_transform_channel(self):
        self.assertEqual(
            DataProcessor.transform_channel("ZERO_ONE_LEFT"), "0-1-LEFT"
        )

    def test_filter_lfp_trend_logs_empty(self):
        # Should return empty plot data for empty input
        result = DataProcessor.filter_lfp_trend_logs({}, selected_dates=None)
        self.assertIsInstance(result, list)
        self.assertEqual(result, [])

    def test_filter_lfp_trend_logs_real(self):
        # Should handle real LFPTrendLogs (all empty lists in this file)
        lfp_logs = self.anon_data["DiagnosticData"]["LFPTrendLogs"]
        result = DataProcessor.filter_lfp_trend_logs(
            lfp_logs, selected_dates=None
        )
        self.assertIsInstance(result, list)
        # Should have two hemispheres (Left, Right)
        self.assertEqual(len(result), 2)
        for hemi in result:
            self.assertIn("Hemisphere", hemi)
            self.assertIn(hemi["Hemisphere"], ["Left", "Right"])

    def test_remove_outliers(self):
        data = [2, 2, 2, 2, 1000]
        filtered = DataProcessor.remove_outliers(data, threshold=1.5)
        self.assertEqual(filtered.count(None), 1)
        self.assertIn(1000, data)
        self.assertNotIn(1000, filtered)

    def test_bandpass(self):
        # Verify both 10 Hz passband retention and 40 Hz stopband attenuation
        fs = 200
        t = np.linspace(0, 4.0, 4 * fs, endpoint=False)
        sig_pass = np.sin(2 * np.pi * 10 * t)
        sig_stop = 0.5 * np.sin(2 * np.pi * 40 * t)
        data = sig_pass + sig_stop
        filtered = DataProcessor.bandpass(data, fs, 8, 12, order=3)
        self.assertEqual(len(filtered), len(data))

        # Evaluate steady-state interior (excluding edge filter transients)
        sl = slice(fs, -fs)
        f_sub = np.asarray(filtered[sl], dtype=float)
        p_sub = sig_pass[sl]
        s_sub = sig_stop[sl]

        # Projection onto 10 Hz passband carrier (>85% amplitude retained)
        pass_gain = float(np.dot(f_sub, p_sub) / np.dot(p_sub, p_sub))
        # Projection onto 40 Hz stopband carrier (<5% amplitude retained)
        stop_gain = float(abs(np.dot(f_sub, s_sub)) / np.dot(s_sub, s_sub))
        pass_corr = float(np.corrcoef(f_sub, p_sub)[0, 1])

        self.assertGreater(pass_gain, 0.85)
        self.assertGreater(pass_corr, 0.95)
        self.assertLess(stop_gain, 0.05)

    def test_filter_frequency_snapshot(self):
        event_logs = [
            {
                "DateTime": "2023-01-01T12:00:00Z",
                "EventID": "1",
                "EventName": "Test",
                "LfpFrequencySnapshotEvents": {
                    "Left": {
                        "FFTBinData": [1, 2, -1],
                        "Frequency": [10, 20, 30],
                    },
                    "Right": {
                        "FFTBinData": [3, 4, 5],
                        "Frequency": [10, 20, 30],
                    },
                },
            }
        ]
        selected_events = pd.DataFrame(
            [{"Date Time": "2023-01-01T12:00:00Z", "Event ID": "1"}]
        )
        result = DataProcessor.filter_frequency_snapshot(
            event_logs, selected_events
        )
        self.assertIsInstance(result, list)
        self.assertTrue(any("FFTBinData" in r for r in result))

    def test_prepare_frequency_snapshot_plot_data(self):
        filtered = {
            "2023-01-01T12:00:00Z|1|Test": {
                "Left": {"FFTBinData": [1, -2, 3], "Frequency": [10, 20, 30]},
                "Right": {"FFTBinData": [4, 5, 6], "Frequency": [10, 20, 30]},
            }
        }
        result = DataProcessor.prepare_frequency_snapshot_plot_data(filtered)
        self.assertIsInstance(result, list)
        self.assertEqual(result[0]["FFTBinData"][1], None)

    def test_filter_brainsense_lfp(self):
        lfp_records = [
            {
                "FirstPacketDateTime": "2023-01-01T12:00:00Z",
                "LfpData": [
                    {"TicksInMs": 0, "Right": {"LFP": 1}, "Left": {"LFP": 2}}
                ],
                "SampleRateInHz": 250,
            }
        ]
        selected_records = pd.DataFrame([{"Date Time": "2023-01-01T12:00:00Z"}])
        result = DataProcessor.filter_brainsense_lfp(
            lfp_records, selected_records, outlier_threshold=None
        )
        self.assertIsInstance(result, list)
        self.assertTrue(any("Right_LFP" in r for r in result))

    def test_prepare_brainsense_lfp_plot_data(self):
        filtered = {
            "2023-01-01T12:00:00Z": {
                "LfpData": [
                    {"TicksInMs": 0, "Right": {"LFP": 1}, "Left": {"LFP": 2}}
                ],
                "SampleRateInHz": 250,
            }
        }
        result = DataProcessor.prepare_brainsense_lfp_plot_data(filtered)
        self.assertIsInstance(result, list)
        self.assertTrue(any("Right_LFP" in r for r in result))

    def test_filter_brainsense_timedomain(self):
        td_records = [
            {
                "FirstPacketDateTime": "2023-01-01T12:00:00Z",
                "Channel": "ZERO_THREE_LEFT",
                "TicksInMses": "952850,953100,953350",
                "SampleRateInHz": 250,
                "TimeDomainData": [1, 2, 3],
            }
        ]
        selected_records = pd.DataFrame([{"Date Time": "2023-01-01T12:00:00Z"}])

        # Test with no outlier threshold and empty bandpass filter
        result = DataProcessor.filter_brainsense_timedomain(
            td_records,
            selected_records,
            outlier_threshold=None,
            bandpass_filter={},
        )
        self.assertIsInstance(result, list)
        self.assertTrue(len(result) > 0)

    def test_prepare_brainsense_timedomain_plot_data(self):
        filtered = {
            "2023-01-01T12:00:00Z": {
                "left": {
                    "TicksInMses": "0,1,2",
                    "SampleRateInHz": 250,
                    "TimeDomainData": [1, 2, 3],
                }
            }
        }
        result = DataProcessor.prepare_brainsense_timedomain_plot_data(filtered)
        self.assertIsInstance(result, list)
        self.assertTrue(any("left" in r for r in result))

    def test_apply_bandpass_filter(self):
        brainsense_td_data = [
            {"Left": {"TimeDomainData": [1, 2, 3, 4], "SampleRateInHz": 250}}
        ]
        bandpass_filter = {"low_freq": 1, "high_freq": 100, "filter_order": 2}
        result = DataProcessor.apply_bandpass_filter(
            brainsense_td_data, bandpass_filter
        )
        self.assertIsInstance(result, list)
        self.assertTrue("Left" in result[0])

    def test_prepare_brainsense_timedomain_spectrogram(self):
        td_plot_data = [
            {
                "key": "k",
                "left": {"TimeDomainData": [1, 2, 3, 4], "SampleRateInHz": 250},
            }
        ]
        result = DataProcessor.prepare_brainsense_timedomain_spectrogram(
            td_plot_data
        )
        self.assertIsInstance(result, list)
        self.assertTrue(any("Sxx" in r for r in result))

    def test_apply_pats_ecg_removal(self):
        # 3 seconds of 250 Hz data
        t = np.linspace(0, 3.0, 750)
        signal = np.sin(2 * np.pi * 15 * t) + 0.1 * np.random.randn(750)
        td_data = [
            {
                "key": "k",
                "Left": {
                    "TimeDomainData": signal.tolist(),
                    "SampleRateInHz": 250,
                },
            }
        ]
        result = DataProcessor.apply_pats_ecg_removal(
            td_data, {"fast_mode": True}
        )
        self.assertIn("timedomain_data", result)
        self.assertIn("gate_summaries", result)
        self.assertIn("diagnostics", result)
        self.assertIn("k|Left", result["gate_summaries"])
        self.assertIn("k|Left", result["diagnostics"])

    def test_prepare_brainsense_timedomain_scalogram(self):
        td_plot_data = [
            {
                "key": "k",
                "left": {
                    "TimeDomainData": np.random.randn(32).tolist(),
                    "SampleRateInHz": 32,
                },
            }
        ]
        result = DataProcessor.prepare_brainsense_timedomain_scalogram(
            td_plot_data
        )
        self.assertIsInstance(result, list)
        self.assertTrue(any("Sxx" in r for r in result))

    def test_prepare_brainsense_timedomain_cfc(self):
        td_plot_data = [
            {
                "key": "k",
                "left": {
                    "TimeDomainData": np.random.randn(128).tolist(),
                    "SampleRateInHz": 128,
                },
            }
        ]
        result = DataProcessor.prepare_brainsense_timedomain_cfc(td_plot_data)
        self.assertIsInstance(result, list)
        self.assertTrue(any("cfc" in r for r in result))

    def test_process_impedance_data(self):
        raw_data = [
            {
                "ImpedanceStatus": "OK",
                "TestCurrentMA": 1.5,
                "Hemisphere": [
                    {
                        "Hemisphere": "HemisphereLocationDef.Left",
                        "SessionImpedance": {
                            "Monopolar": [
                                {
                                    "Electrode1": "E1",
                                    "Electrode2": "E2",
                                    "ResultValue": 100,
                                }
                            ],
                            "Bipolar": [],
                        },
                    },
                    {
                        "Hemisphere": "HemisphereLocationDef.Right",
                        "SessionImpedance": {"Monopolar": [], "Bipolar": []},
                    },
                ],
            }
        ]
        result = DataProcessor.process_impedance_data(raw_data)
        self.assertIsInstance(result, dict)
        self.assertIn("matrix_data", result)

    def test_filter_group_history(self):
        raw_data = [
            {
                "SessionDate": "2023-01-01T12:00:00Z",
                "Groups": [
                    {
                        "GroupId": "GroupIdDef.GROUP_A",
                        "ProgramSettings": {
                            "SensingChannel": [
                                {
                                    "HemisphereLocation": "HemisphereLocationDef.Left",
                                    "Channel": "ChannelDef.E0_E1",
                                    "SensingSetup": {
                                        "ChannelSignalResult": {
                                            "SignalFrequencies": [1, 2, 3],
                                            "SignalPsdValues": [0.1, 0.2, 0.3],
                                        }
                                    },
                                }
                            ]
                        },
                    }
                ],
            },
            {"SessionDate": "2023-02-01T12:00:00Z", "Groups": []},
        ]
        selected_records = pd.DataFrame([{"Date Time": "2023-01-01T12:00:00Z"}])
        result = DataProcessor.filter_group_history(raw_data, selected_records)
        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["DateTime"], "2023-01-01T12:00:00Z")

    def test_prepare_group_history_plot_data(self):
        filtered_data = [
            {
                "SessionDate": "2023-01-01T12:00:00Z",
                "Groups": [
                    {
                        "GroupId": "GroupIdDef.GROUP_A",
                        "ProgramSettings": {
                            "SensingChannel": [
                                {
                                    "HemisphereLocation": "HemisphereLocationDef.Left",
                                    "Channel": "ChannelDef.E0_E1",
                                    "SensingSetup": {
                                        "ChannelSignalResult": {
                                            "SignalFrequencies": [1, 2, 3],
                                            "SignalPsdValues": [0.1, 0.2, 0.3],
                                        }
                                    },
                                }
                            ]
                        },
                    }
                ],
            }
        ]
        result = DataProcessor.prepare_group_history_plot_data(filtered_data)
        self.assertIsInstance(result, list)
        self.assertTrue(any("FFTBinData" in r for r in result))

    def test_build_active_group_resolver_eventlogs(self):
        """Test build_active_group_resolver tracks moment-by-moment EventLog group switches."""
        resolver = DataProcessor.build_active_group_resolver(self.anon_data)
        # Pre-event (before 2025-04-22T16:15:20Z) -> baseline (GROUP_A)
        self.assertEqual(resolver("2025-04-01T12:00:00Z"), "GroupIdDef.GROUP_A")
        # During GROUP_C switch (between 16:15:20 and 16:44:38) -> GROUP_C
        self.assertEqual(resolver("2025-04-22T16:20:00Z"), "GroupIdDef.GROUP_C")
        # After switch back to GROUP_A -> GROUP_A
        self.assertEqual(resolver("2025-04-22T17:00:00Z"), "GroupIdDef.GROUP_A")

    def test_build_group_node_resolver_quality_ranking(self):
        """Test build_group_node_resolver quality-ranks past session nodes (RUNNING over SUSPENDED)."""
        node_resolver = DataProcessor.build_group_node_resolver(
            self.anon_data, "GroupIdDef.GROUP_C", "Left"
        )
        # At 2025-06-01: candidate 2025-04-01 is RUNNING (quality=3), candidate
        # 2025-05-07 is SUSPENDED (quality=2)
        # Must pick quality=3 RUNNING node from 2025-04-01
        gnode = node_resolver("2025-06-01T12:00:00Z")
        self.assertIsNotNone(gnode)
        status = gnode["ProgramSettings"]["SensingChannel"][0][
            "AdaptiveTherapyStatus"
        ]
        self.assertIn("RUNNING", status)

    def test_get_adaptive_mode_for_hemi(self):
        """Test get_adaptive_mode_for_hemi categorizes RUNNING as adaptive and
        NOT_CONFIGURED as nonadaptive.
        """
        gnode_running = {
            "ProgramSettings": {
                "SensingChannel": [
                    {
                        "HemisphereLocation": "HemisphereLocationDef.Left",
                        "AdaptiveTherapyStatus": "AdaptiveTherapyStatusDef.RUNNING",
                    }
                ]
            }
        }
        gnode_nonadap = {
            "ProgramSettings": {
                "SensingChannel": [
                    {
                        "HemisphereLocation": "HemisphereLocationDef.Left",
                        "AdaptiveTherapyStatus": "AdaptiveTherapyStatusDef.NOT_CONFIGURED",
                    }
                ]
            }
        }
        self.assertEqual(
            DataProcessor.get_adaptive_mode_for_hemi(gnode_running, "Left"),
            "adaptive",
        )
        self.assertEqual(
            DataProcessor.get_adaptive_mode_for_hemi(gnode_nonadap, "Left"),
            "nonadaptive",
        )

    def test_prepare_lfp_plot_data_threshold_suppression(self):
        """Test prepare_lfp_plot_data suppresses threshold lines during
        cDBS/non-adaptive periods.
        """
        data_dict = {
            "HemisphereLocationDef.Left": {
                "2025-04-22": [
                    {
                        "DateTime": "2025-04-22T16:20:00Z",
                        "LFP": 10.0,
                        "AmplitudeInMilliAmps": 2.0,
                    },  # aDBS (GROUP_C)
                    {
                        "DateTime": "2025-04-22T17:00:00Z",
                        "LFP": 12.0,
                        "AmplitudeInMilliAmps": 2.0,
                    },  # cDBS (GROUP_A)
                ]
            }
        }
        result = DataProcessor.prepare_lfp_plot_data(
            data_dict, raw_json=self.anon_data
        )
        self.assertEqual(len(result), 1)
        up_seq = result[0]["UpperLfpThresholdSequence"]
        # Index 0 (aDBS at 16:20:00) -> threshold present (512.0)
        self.assertEqual(up_seq[0], 512.0)
        # Index 1 (cDBS at 17:00:00) -> threshold suppressed (None)
        self.assertIsNone(up_seq[1])

    def test_edge_unsorted_event_logs(self):
        """Stress Test: Out-of-order EventLogs in JSON array."""
        data = {
            "DiagnosticData": {
                "EventLogs": [
                    {
                        "DateTime": "2025-04-22T17:00:00Z",
                        "ParameterTrendId": "ParameterTrendIdDef.ActiveGroup",
                        "NewGroupId": "GroupIdDef.GROUP_A",
                    },
                    {
                        "DateTime": "2025-04-22T16:15:20Z",
                        "ParameterTrendId": "ParameterTrendIdDef.ActiveGroup",
                        "NewGroupId": "GroupIdDef.GROUP_C",
                        "OldGroupId": "GroupIdDef.GROUP_A",
                    },
                ]
            },
            "GroupHistory": [
                {
                    "SessionDate": "2025-04-01T10:00:00Z",
                    "Groups": [
                        {"GroupId": "GroupIdDef.GROUP_A", "ActiveGroup": True}
                    ],
                }
            ],
        }
        resolver = DataProcessor.build_active_group_resolver(data)
        self.assertEqual(resolver("2025-04-22T16:30:00Z"), "GroupIdDef.GROUP_C")
        self.assertEqual(resolver("2025-04-22T17:30:00Z"), "GroupIdDef.GROUP_A")

    def test_edge_unilateral_adaptive_dbs(self):
        """Stress Test: Left side is RUNNING (aDBS), Right side is NOT_CONFIGURED (cDBS)."""
        gnode = {
            "ProgramSettings": {
                "SensingChannel": [
                    {
                        "HemisphereLocation": "HemisphereLocationDef.Left",
                        "AdaptiveTherapyStatus": "AdaptiveTherapyStatusDef.RUNNING",
                    },
                    {
                        "HemisphereLocation": "HemisphereLocationDef.Right",
                        "AdaptiveTherapyStatus": "AdaptiveTherapyStatusDef.NOT_CONFIGURED",
                    },
                ]
            }
        }
        self.assertEqual(
            DataProcessor.get_adaptive_mode_for_hemi(gnode, "Left"), "adaptive"
        )
        self.assertEqual(
            DataProcessor.get_adaptive_mode_for_hemi(gnode, "Right"),
            "nonadaptive",
        )

    def test_edge_corrupt_null_records_graceful_recovery(self):
        """Stress Test: Missing or None fields inside EventLogs, GroupHistory, or ProgramSettings."""
        corrupt_data = {
            "DiagnosticData": {
                "EventLogs": [
                    None,
                    {},
                    {"ParameterTrendId": "ParameterTrendIdDef.ActiveGroup"},
                    {
                        "DateTime": "2025-04-22T16:15:20Z",
                        "ParameterTrendId": "ParameterTrendIdDef.ActiveGroup",
                        "NewGroupId": "GroupIdDef.GROUP_C",
                    },
                ]
            },
            "GroupHistory": [
                None,
                {},
                {"SessionDate": None},
                {
                    "SessionDate": "2025-04-01T10:00:00Z",
                    "Groups": [
                        None,
                        {},
                        {
                            "GroupId": "GroupIdDef.GROUP_C",
                            "ActiveGroup": True,
                            "ProgramSettings": {
                                "SensingChannel": [
                                    None,
                                    {
                                        "HemisphereLocation": "HemisphereLocationDef.Left",
                                        "AdaptiveTherapyStatus": None,
                                    },
                                ]
                            },
                        },
                    ],
                },
            ],
        }
        resolver = DataProcessor.build_active_group_resolver(corrupt_data)
        self.assertEqual(resolver("2025-04-22T17:00:00Z"), "GroupIdDef.GROUP_C")
        node_resolver = DataProcessor.build_group_node_resolver(
            corrupt_data, "GroupIdDef.GROUP_C", "Left"
        )
        gnode = node_resolver("2025-04-22T17:00:00Z")
        mode = DataProcessor.get_adaptive_mode_for_hemi(gnode, "Left")
        self.assertEqual(mode, "nonadaptive")

    def test_edge_case1_reconfig_and_suspended_threshold_update(self):
        """Edge Case 1: Reconfiguration from RUNNING -> NOT_CONFIGURED and
        threshold update in SUSPENDED session.
        """
        data = {
            "GroupHistory": [
                {
                    "SessionDate": "2025-03-11T10:00:00Z",
                    "Groups": [
                        {
                            "GroupId": "GroupIdDef.GROUP_A",
                            "ActiveGroup": True,
                            "ProgramSettings": {
                                "SensingChannel": [
                                    {
                                        "HemisphereLocation": "HemisphereLocationDef.Left",
                                        "AdaptiveTherapyStatus": "AdaptiveTherapyStatusDef.RUNNING",
                                        "LowerLfpThreshold": 179.0,
                                        "UpperLfpThreshold": 1133.0,
                                    }
                                ]
                            },
                        }
                    ],
                },
                {
                    "SessionDate": "2025-06-24T10:00:00Z",
                    "Groups": [
                        {
                            "GroupId": "GroupIdDef.GROUP_A",
                            "ActiveGroup": False,
                            "ProgramSettings": {
                                "SensingChannel": [
                                    {
                                        "HemisphereLocation": "HemisphereLocationDef.Left",
                                        "AdaptiveTherapyStatus": "AdaptiveTherapyStatusDef.SUSPENDED",
                                        "LowerLfpThreshold": 295.0,
                                        "UpperLfpThreshold": 1133.0,
                                    }
                                ]
                            },
                        }
                    ],
                },
                {
                    "SessionDate": "2025-07-10T10:00:00Z",
                    "Groups": [
                        {
                            "GroupId": "GroupIdDef.GROUP_A",
                            "ActiveGroup": True,
                            "ProgramSettings": {
                                "SensingChannel": [
                                    {
                                        "HemisphereLocation": "HemisphereLocationDef.Left",
                                        "AdaptiveTherapyStatus": "AdaptiveTherapyStatusDef.NOT_CONFIGURED",
                                        "LowerLfpThreshold": 20.0,
                                        "UpperLfpThreshold": 30.0,
                                    }
                                ]
                            },
                        }
                    ],
                },
            ]
        }
        node_resolver = DataProcessor.build_group_node_resolver(
            data, "GroupIdDef.GROUP_A", "Left"
        )
        # Between 03-11 and 06-24 -> RUNNING with 179.0
        g1 = node_resolver("2025-04-01T12:00:00Z")
        self.assertEqual(
            DataProcessor.get_adaptive_mode_for_hemi(g1, "Left"), "adaptive"
        )
        self.assertEqual(
            g1["ProgramSettings"]["SensingChannel"][0]["LowerLfpThreshold"],
            179.0,
        )
        # After 06-24 SUSPENDED threshold update -> promoted to RUNNING with
        # updated 295.0
        g2 = node_resolver("2025-06-25T12:00:00Z")
        self.assertEqual(
            DataProcessor.get_adaptive_mode_for_hemi(g2, "Left"), "adaptive"
        )
        self.assertEqual(
            g2["ProgramSettings"]["SensingChannel"][0]["LowerLfpThreshold"],
            295.0,
        )
        # After 07-10 reconfiguration to NOT_CONFIGURED -> nonadaptive (not
        # overridden by 03-11 RUNNING)
        g3 = node_resolver("2025-07-15T12:00:00Z")
        self.assertEqual(
            DataProcessor.get_adaptive_mode_for_hemi(g3, "Left"), "nonadaptive"
        )

    def test_edge_case2_adbs_enable_eventlog_override(self):
        """Edge Case 2: ParameterTrendIdDef.AdbsEnable mid-group OFF/ON
        transitions.
        """
        data = {
            "DiagnosticData": {
                "EventLogs": [
                    {
                        "DateTime": "2025-05-01T10:00:00Z",
                        "ParameterTrendId": "ParameterTrendIdDef.ActiveGroup",
                        "NewGroupId": "GroupIdDef.GROUP_C",
                        "OldGroupId": "GroupIdDef.GROUP_A",
                    },
                    {
                        "DateTime": "2025-05-01T12:00:00Z",
                        "ParameterTrendId": "ParameterTrendIdDef.AdbsEnable",
                        "AdbsStatus": "TherapyChangeStatusDef.OFF",
                    },
                    {
                        "DateTime": "2025-05-01T14:00:00Z",
                        "ParameterTrendId": "ParameterTrendIdDef.AdbsEnable",
                        "AdbsStatus": "TherapyChangeStatusDef.ON",
                    },
                ]
            },
            "GroupHistory": [
                {
                    "SessionDate": "2025-05-01T08:00:00Z",
                    "Groups": [
                        {
                            "GroupId": "GroupIdDef.GROUP_C",
                            "ActiveGroup": True,
                            "ProgramSettings": {
                                "SensingChannel": [
                                    {
                                        "HemisphereLocation": "HemisphereLocationDef.Left",
                                        "AdaptiveTherapyStatus": "AdaptiveTherapyStatusDef.RUNNING",
                                        "LowerLfpThreshold": 100.0,
                                        "UpperLfpThreshold": 500.0,
                                    }
                                ]
                            },
                        }
                    ],
                }
            ],
        }
        data_dict = {
            "HemisphereLocationDef.Left": {
                "2025-05-01": [
                    {
                        "DateTime": "2025-05-01T11:00:00Z",
                        "LFP": 200.0,
                        "AmplitudeInMilliAmps": 2.0,
                    },
                    {
                        "DateTime": "2025-05-01T13:00:00Z",
                        "LFP": 210.0,
                        "AmplitudeInMilliAmps": 2.0,
                    },
                    {
                        "DateTime": "2025-05-01T15:00:00Z",
                        "LFP": 220.0,
                        "AmplitudeInMilliAmps": 2.0,
                    },
                ]
            }
        }
        res = DataProcessor.prepare_lfp_plot_data(data_dict, raw_json=data)
        self.assertEqual(
            res[0]["UpperLfpThresholdSequence"], [500.0, None, 500.0]
        )

    def test_edge_case3_sensing_blanking_fallback(self):
        """Edge Case 3: Fallback to SensingBlanking.AdaptiveStartupDelayInMs +
        valid thresholds when AdaptiveTherapyStatus is omitted.
        """
        gnode = {
            "ProgramSettings": {
                "SensingBlanking": {"AdaptiveStartupDelayInMs": 60000},
                "SensingChannel": [
                    {
                        "HemisphereLocation": "HemisphereLocationDef.Left",
                        "LowerLfpThreshold": 120.0,
                        "UpperLfpThreshold": 450.0,
                    }
                ],
            }
        }
        self.assertEqual(
            DataProcessor.get_adaptive_mode_for_hemi(gnode, "Left"), "adaptive"
        )


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestDataProcessor)
    result = runner.run(suite)
    print(f"\nTotal tests run: {result.testsRun}")
    print(
        f"Total tests passed: {len(result.successes) if hasattr(result, 'successes') else result.testsRun - len(result.failures) - len(result.errors)}"
    )
