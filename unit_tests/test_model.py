import os
import sys

sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
)

import json
import unittest

import pandas as pd
from model import DataModel


class TestDataModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Create self-contained mock JSON payload
        mock_payload = {
            "PatientInformation": {
                "Final": {
                    "PatientFirstName": "John",
                    "PatientLastName": "Doe",
                    "PatientGender": "GenderDef.Male",
                    "PatientDateOfBirth": "1970-01-01",
                    "Diagnosis": "DiagnosisDef.Parkinsons",
                    "PatientId": "P123",
                }
            },
            "DeviceInformation": {
                "Final": {
                    "Neurostimulator": "Percept PC",
                    "NeurostimulatorModel": "B35200",
                    "NeurostimulatorSerialNumber": "SN12345",
                }
            },
            "DiagnosticData": {
                "LFPTrendLogs": {
                    "HemisphereLocationDef.Left": {
                        "2025-01-01": [
                            {
                                "DateTime": "2025-01-01T12:00:00Z",
                                "LFP": 1.5,
                                "AmplitudeInMilliAmps": 2.0,
                            }
                        ]
                    }
                },
                "EventLogs": [
                    {
                        "DateTime": "2025-01-01T10:00:00Z",
                        "ParameterTrendId": "ParameterTrendIdDef.ActiveGroup",
                        "NewGroupId": "GroupIdDef.GROUP_A",
                    }
                ],
            },
            "GroupHistory": [
                {
                    "SessionDate": "2025-01-01T10:00:00Z",
                    "Groups": [
                        {"GroupId": "GroupIdDef.GROUP_A", "ActiveGroup": True}
                    ],
                }
            ],
        }
        cls.json_bytes = json.dumps(mock_payload).encode("utf-8")
        cls.model = DataModel()
        cls.model.load_and_process_data(cls.json_bytes)

    def test_patient_info(self):
        info = self.model.patient_info
        self.assertIn("First Name", info)
        self.assertIn("Last Name", info)

    def test_dev_info(self):
        info = self.model.dev_info
        self.assertIn("Neurostimulator", info)

    def test_data_summary(self):
        summary = self.model.data_summary
        self.assertIsInstance(summary, list)
        self.assertIn("LFP Timeline", summary)
        self.assertIn("Group History", summary)

    def test_get_lfp_log_dates(self):
        dates = self.model.get_lfp_log_dates()
        self.assertIsInstance(dates, list)
        self.assertTrue(all(isinstance(d, str) for d in dates))

    def test_update_selected_lfp_dates(self):
        dates = ["2023-02-15T12:20:05Z", "2023-02-16T12:20:05Z"]
        self.model.update_selected_lfp_dates(dates)
        self.assertEqual(
            self.model._selected_lfp_log_dates, ["2023-02-15", "2023-02-16"]
        )

    def test_update_spectrogram_params(self):
        params = {"interval": 2, "nperseg": 128, "noverlap": 4}
        self.model.update_spectrogram_params(params)
        self.assertEqual(self.model._spectrogram_nperseg, 128)
        self.assertEqual(self.model._spectrogram_noverlap, 4)
        self.assertEqual(self.model._spectrogram_interval, 2)

    def test_get_event_log_dates(self):
        events = self.model.get_event_log_dates()
        self.assertIsInstance(events, list)
        if events:
            self.assertIn("Date Time", events[0])

    def test_get_lfp_threshold_in_active_group(self):
        result = self.model.get_lfp_threshold_in_active_group()
        self.assertIsInstance(result, list)
        self.assertEqual(result, [])

    def test_merge_active_groups(self):
        self.assertEqual(self.model.merge_active_groups(["A", "B", "A"]), "A,B")

    def test_merge_or_single(self):
        self.assertEqual(self.model.merge_or_single(["A", "A"]), "A")
        self.assertEqual(self.model.merge_or_single(["A", "B"]), "A,B")

    def test_get_group_history(self):
        df = self.model.get_group_history()
        self.assertIsInstance(df, pd.DataFrame)
        self.assertIn("Date Time", df.columns)
        self.assertEqual(len(df), 1)

    def test_get_brainsense_lfp_records(self):
        records = self.model.get_brainsense_lfp_records()
        self.assertIsInstance(records, list)
        self.assertEqual(records, [])

    def test_get_brainsense_timedomain_records(self):
        df = self.model.get_brainsense_timedomain_records()
        self.assertIsInstance(df, pd.DataFrame)
        self.assertTrue(df.empty)

    def test_get_brainsense_spectrogram_data(self):
        import numpy as np

        sig = np.sin(2.0 * np.pi * 18.0 * np.arange(1000) / 250.0).tolist()
        brainsense_td_data = [
            {"Left": {"TimeDomainData": sig, "SampleRateInHz": 250}}
        ]
        result = self.model.get_brainsense_spectrogram_data(brainsense_td_data)
        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 1)
        self.assertIn("Sxx", result[0])

    def test_get_bandpass_filtered_timedomain_data(self):
        import numpy as np

        sig = np.sin(2.0 * np.pi * 18.0 * np.arange(500) / 250.0).tolist()
        brainsense_td_data = [
            {"Left": {"TimeDomainData": sig, "SampleRateInHz": 250}}
        ]
        params = {"low_freq": 8, "high_freq": 35, "filter_order": 2}
        result = self.model.get_bandpass_filtered_timedomain_data(
            brainsense_td_data, params
        )
        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 1)
        self.assertEqual(len(result[0]["Left"]["TimeDomainData"]), 500)

    def test_update_scalogram_params(self):
        params = {"B": 2, "C": 7, "interval": 2}
        self.model.update_scalogram_params(params)
        self.assertEqual(self.model._scalogram_B, 2)
        self.assertEqual(self.model._scalogram_C, 7)
        self.assertEqual(self.model._scalogram_interval, 2)

    def test_get_brainsense_scalogram_data(self):
        import numpy as np

        sig = np.sin(2.0 * np.pi * 18.0 * np.arange(500) / 250.0).tolist()
        brainsense_td_data = [
            {"Left": {"TimeDomainData": sig, "SampleRateInHz": 250}}
        ]
        result = self.model.get_brainsense_scalogram_data(brainsense_td_data)
        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 1)
        self.assertIn("Sxx", result[0])

    def test_update_cfc_params(self):
        params = {
            "low_freq": (6, 8),
            "high_freq": (90, 110),
            "n_bins": 10,
            "method": "test",
            "interval": 1,
            "window_sec": 1,
            "step_sec": 0.2,
        }
        self.model.update_cfc_params(params)
        self.assertEqual(self.model._cfc_low_freq, (6, 8))
        self.assertEqual(self.model._cfc_high_freq, (90, 110))
        self.assertEqual(self.model._cfc_n_bins, 10)
        self.assertEqual(self.model._cfc_method, "test")
        self.assertEqual(self.model._cfc_interval, 1)
        self.assertEqual(self.model._cfc_window_sec, 1)
        self.assertEqual(self.model._cfc_step_sec, 0.2)

    def test_get_brainsense_cfc_data(self):
        import numpy as np

        t = np.arange(1000) / 250.0
        sig = (
            np.sin(2.0 * np.pi * 7.0 * t) + 0.5 * np.sin(2.0 * np.pi * 95.0 * t)
        ).tolist()
        brainsense_td_data = [
            {"Left": {"TimeDomainData": sig, "SampleRateInHz": 250}}
        ]
        self.model.update_cfc_params(
            {
                "low_freq": (5, 10),
                "high_freq": (80, 110),
                "n_bins": 10,
                "method": "pac",
                "interval": 1,
                "window_sec": 2,
                "step_sec": 0.5,
            }
        )
        result = self.model.get_brainsense_cfc_data(brainsense_td_data)
        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["step_sec"], 0.5)
        self.assertEqual(len(result[0]["t"]), 5)
        np.testing.assert_allclose(
            np.diff(result[0]["t"]), 0.5, rtol=0, atol=1e-12
        )

    def test_get_indefinite_streaming_records(self):
        df = self.model.get_indefinite_streaming_records()
        self.assertIsInstance(df, pd.DataFrame)
        self.assertTrue(df.empty)

    def test_get_lfp_montage_timedomain_records(self):
        df = self.model.get_lfp_montage_timedomain_records()
        self.assertIsInstance(df, pd.DataFrame)
        self.assertTrue(df.empty)

    def test_get_calibration_timedomain_records(self):
        df = self.model.get_calibration_timedomain_records()
        self.assertIsInstance(df, pd.DataFrame)
        self.assertTrue(df.empty)

    def test_safe_split(self):
        model = self.model
        # Normal split, valid index
        self.assertEqual(model.safe_split("A.B.C", ".", 1), "B")
        # Normal split, index out of range
        self.assertEqual(model.safe_split("A.B.C", ".", 5), "A.B.C")
        # No separator present
        self.assertEqual(model.safe_split("ABC", ".", 0), "ABC")
        # Empty string
        self.assertEqual(model.safe_split("", ".", 0), "")
        # Negative index
        self.assertEqual(model.safe_split("A.B.C", ".", -1), "C")
        # Separator at start/end
        self.assertEqual(model.safe_split(".A.B.", ".", 0), "")
        self.assertEqual(model.safe_split(".A.B.", ".", 2), "B")
        # Non-string input (should handle exception and return input)
        self.assertEqual(model.safe_split(None, ".", 0), None)
        self.assertEqual(model.safe_split(123, ".", 0), 123)

    def test_get_nested_field(self):
        model = self.model
        d = {"a": {"b": {"c": 42}}}
        # Normal case
        self.assertEqual(model.get_nested_field(d, "a.b.c"), 42)
        # Missing key
        self.assertEqual(model.get_nested_field(d, "a.x.c"), {})
        # Empty path returns the whole dict
        self.assertEqual(model.get_nested_field(d, ""), d)
        # Non-dict input
        self.assertEqual(model.get_nested_field(123, "a.b"), {})

    def test_merge_json_list_group_history_deduplication(self):
        """Test _merge_json_list deduplicates GroupHistory entries by SessionDate."""
        file1 = {
            "GroupHistory": [
                {
                    "SessionDate": "2025-05-07T10:00:00Z",
                    "Groups": [{"GroupId": "G1"}],
                }
            ]
        }
        file2 = {
            "GroupHistory": [
                {
                    "SessionDate": "2025-05-07T10:00:00Z",
                    "Groups": [{"GroupId": "G1"}],
                },
                {
                    "SessionDate": "2025-06-30T10:00:00Z",
                    "Groups": [{"GroupId": "G2"}],
                },
            ]
        }
        merged = self.model._merge_json_list([file1, file2])
        gh = merged.get("GroupHistory", [])
        self.assertEqual(len(gh), 2)
        dates = [g["SessionDate"] for g in gh]
        self.assertEqual(
            dates, ["2025-05-07T10:00:00Z", "2025-06-30T10:00:00Z"]
        )

    def test_merge_json_list_eventlogs(self):
        """Test _merge_json_list merges and deduplicates DiagnosticData.EventLogs by DateTime."""
        file1 = {
            "DiagnosticData": {
                "EventLogs": [
                    {
                        "DateTime": "2025-04-22T16:15:20Z",
                        "NewGroupId": "GroupIdDef.GROUP_C",
                    }
                ]
            }
        }
        file2 = {
            "DiagnosticData": {
                "EventLogs": [
                    {
                        "DateTime": "2025-04-22T16:15:20Z",
                        "NewGroupId": "GroupIdDef.GROUP_C",
                    },
                    {
                        "DateTime": "2025-04-22T16:44:38Z",
                        "NewGroupId": "GroupIdDef.GROUP_A",
                    },
                ]
            }
        }
        merged = self.model._merge_json_list([file1, file2])
        elog = merged.get("DiagnosticData", {}).get("EventLogs", [])
        self.assertEqual(len(elog), 2)
        dts = [e["DateTime"] for e in elog]
        self.assertEqual(dts, ["2025-04-22T16:15:20Z", "2025-04-22T16:44:38Z"])
        self.assertEqual(
            list(merged.get("_session_therapy_by_file", {}).keys()),
            ["file_1", "file_2"],
        )
        merged_short_fn = self.model._merge_json_list(
            [file1, file2], file_names=["only_first.json"]
        )
        self.assertEqual(
            list(merged_short_fn.get("_session_therapy_by_file", {}).keys()),
            ["only_first.json", "file_2"],
        )

    def test_four_pillar_streamlining_and_multi_json_integration(self):
        """Test 4-Pillar data_summary streamlining, PairedLfp alignment,
        multi-visit Impedance, and GroupHistory synthesis.
        """
        visit1 = {
            "SessionDate": "2025-05-01T10:00:00Z",
            "PatientInformation": {
                "Final": {
                    "PatientFirstName": "Jane",
                    "PatientLastName": "Smith",
                }
            },
            "DiagnosticData": {
                "LFPTrendLogs": {
                    "HemisphereLocationDef.Left": {
                        "2025-05-01": [
                            {
                                "DateTime": "2025-05-01T08:00:00Z",
                                "LFP": 100.0,
                                "AmplitudeInMilliAmps": 1.5,
                            }
                        ]
                    }
                },
                "LfpFrequencySnapshotEvents": [
                    {
                        "DateTime": "2025-05-01T09:00:00Z",
                        "EventID": 1,
                        "EventName": "Medication",
                        "LfpFrequencySnapshotEvents": {
                            "HemisphereLocationDef.Left": {
                                "SenseID": "SenseIDDef.ZERO_TWO",
                                "Frequency": [10.0, 20.0],
                                "FFTBinData": [1.2, 3.4],
                            }
                        },
                    }
                ],
            },
            "BrainSenseTimeDomain": [
                {
                    "FirstPacketDateTime": "2025-05-01T10:01:00.000Z",
                    "Channel": "ZERO_TWO_LEFT",
                    "SampleRateInHz": 250,
                    "TicksInMses": "0,250,500,750,1000",
                    "GlobalPacketSizes": "62,62,63,62,63",
                    "TimeDomainData": [float(i % 10) for i in range(312)],
                }
            ],
            "BrainSenseLfp": [
                {
                    "FirstPacketDateTime": "2025-05-01T10:01:00.000Z",
                    "Channel": "ZERO_TWO_LEFT",
                    "SampleRateInHz": 2,
                    "TherapySnapshot": {
                        "Left": {
                            "FrequencyInHertz": 19.53,
                            "UpperLfpThreshold": 1200,
                            "LowerLfpThreshold": 600,
                        }
                    },
                    "LfpData": [
                        {"TicksInMs": 0, "Left": {"LFP": 800, "mA": 1.5}},
                        {"TicksInMs": 500, "Left": {"LFP": 950, "mA": 2.0}},
                        {"TicksInMs": 1000, "Left": {"LFP": 1100, "mA": 2.5}},
                    ],
                }
            ],
            "CalibrationTests": [
                {
                    "FirstPacketDateTime": "2025-05-01T10:00:10.000Z",
                    "Channel": "ZERO_TWO_LEFT",
                    "SampleRateInHz": 250,
                    "TimeDomainData": [1.0, 2.0, 3.0, 4.0],
                }
            ],
            "Impedance": [
                {
                    "ImpedanceStatus": "ImpedanceStateDef.OK",
                    "TestCurrentMA": 0.025,
                    "Hemisphere": [
                        {
                            "Hemisphere": "HemisphereLocationDef.Left",
                            "SessionImpedance": {
                                "Monopolar": [
                                    {
                                        "Electrode1": "ImpedanceDesignatorDef.CASE",
                                        "Electrode2": "ElectrodeDef.Lead1_0",
                                        "ResultValue": 1100,
                                    }
                                ],
                                "Bipolar": [],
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
                            "RateInHertz": 130,
                            "LeftHemisphere": {
                                "Programs": [
                                    {
                                        "AmplitudeInMilliAmps": 2.0,
                                        "PulseWidthInMicroSecond": 60,
                                    }
                                ]
                            },
                            "SensingChannel": [
                                {
                                    "HemisphereLocation": "HemisphereLocationDef.Left",
                                    "Channel": "SensingElectrodeConfigDef.ZERO_AND_TWO",
                                    "AdaptiveTherapyStatus": "AdaptiveTherapyStatusDef.RUNNING",
                                    "UpperLfpThreshold": 1200,
                                    "LowerLfpThreshold": 600,
                                    "SensingSetup": {"FrequencyInHertz": 19.53},
                                }
                            ],
                        },
                    }
                ]
            },
        }
        visit2 = {
            "SessionDate": "2025-06-01T11:00:00Z",
            "PatientInformation": {
                "Final": {
                    "PatientFirstName": "Jane",
                    "PatientLastName": "Smith",
                }
            },
            "Impedance": [
                {
                    "ImpedanceStatus": "ImpedanceStateDef.OK",
                    "TestCurrentMA": 0.025,
                    "Hemisphere": [
                        {
                            "Hemisphere": "HemisphereLocationDef.Left",
                            "SessionImpedance": {
                                "Monopolar": [
                                    {
                                        "Electrode1": "ImpedanceDesignatorDef.CASE",
                                        "Electrode2": "ElectrodeDef.Lead1_0",
                                        "ResultValue": 1350,
                                    }
                                ],
                                "Bipolar": [],
                            },
                        }
                    ],
                }
            ],
            "Groups": {
                "Final": [
                    {
                        "GroupId": "GroupIdDef.GROUP_B",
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
                            "SensingChannel": [
                                {
                                    "HemisphereLocation": "HemisphereLocationDef.Left",
                                    "Channel": "SensingElectrodeConfigDef.ZERO_AND_TWO",
                                    "AdaptiveTherapyStatus": "AdaptiveTherapyStatusDef.RUNNING",
                                    "UpperLfpThreshold": 1400,
                                    "LowerLfpThreshold": 700,
                                    "SensingSetup": {"FrequencyInHertz": 19.53},
                                }
                            ],
                        },
                    }
                ]
            },
        }
        m = DataModel()
        m.load_and_process_multi(
            [
                json.dumps(visit1).encode("utf-8"),
                json.dumps(visit2).encode("utf-8"),
            ],
            ["visit1.json", "visit2.json"],
        )
        # 1. Check 4-Pillar data_summary streamlining (standalone Event FFT
        # access preserved)
        summary = m.data_summary
        self.assertNotIn("Calibration Tests", summary)
        self.assertIn("LFP Frequency Snapshot Events", summary)
        self.assertNotIn("BrainSense LFP", summary)
        self.assertIn("LFP Timeline", summary)
        self.assertIn("BrainSense Streaming", summary)
        self.assertIn("Impedance", summary)
        self.assertIn("Group History", summary)

        # 2. Check PairedLfp attached inside BrainSense Streaming
        rec_df = m.get_brainsense_timedomain_records()
        td_out = m.get_data(
            "BrainSense Streaming",
            selected_records=rec_df,
            outlier_threshold=None,
            bandpass_filter=False,
        )
        self.assertEqual(len(td_out), 1)
        ch_dict = [v for v in td_out[0].values() if isinstance(v, dict)][0]
        self.assertIn("PairedLfp", ch_dict)
        self.assertEqual(len(ch_dict["PairedLfp"]["points"]), 3)
        self.assertAlmostEqual(ch_dict["PairedLfp"]["freq_hz"], 19.53, places=2)

        # 3. Check Multi-Visit Impedance preservation
        imp_out = m.get_data("Impedance")
        self.assertEqual(len(imp_out.get("visits", [])), 2)
        self.assertEqual(len(imp_out.get("longitudinal_rows", [])), 2)

        # 4. Check Multi-Visit GroupHistory synthesis & parameter columns
        gh_df = m.get_group_history()
        self.assertEqual(len(gh_df), 2)
        self.assertIn("Stim Parameters", gh_df.columns)
        self.assertIn("aDBS Thresholds", gh_df.columns)
        self.assertIn("Source File", gh_df.columns)

        # 5. Check Clinical Sidebar Summary synthesis across uploaded files
        sb = m.clinical_sidebar_summary
        self.assertIsInstance(sb, dict)
        self.assertEqual(sb["patient"]["full_name"], "Jane Smith")
        self.assertEqual(sb["patient"]["n_uploaded_files"], 2)
        self.assertEqual(sb["patient"]["n_unique_days"], 2)
        self.assertIn("2 Files", sb["patient"]["visit_span"])
        self.assertEqual(sb["therapy"]["active_group"]["group_id"], "B")
        self.assertAlmostEqual(
            sb["therapy"]["active_group"]["hemispheres"]["Left"]["amp_ma"],
            2.8,
            places=2,
        )
        self.assertEqual(sb["hardware"]["impedance"]["status"], "OK")
        self.assertEqual(sb["hardware"]["impedance"]["min_mono_ohm"], 1350)


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestDataModel)
    result = runner.run(suite)
    print(f"\nTotal tests run: {result.testsRun}")
    print(
        f"Total tests passed: {len(result.successes) if hasattr(result, 'successes') else result.testsRun - len(result.failures) - len(result.errors)}"
    )
