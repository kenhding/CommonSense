"""Integration tests for active group resolution, threshold suppression, and multi-file merge."""

from __future__ import annotations

import json
import os
import sys
import unittest

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from model import DataModel  # noqa: E402
from processor import DataProcessor  # noqa: E402


def _make_mixed_cdbs_adbs_session() -> dict:
    """Build a deterministic Percept JSON session spanning cDBS and aDBS epochs."""
    return {
        "SessionDate": "2025-05-27T12:00:00Z",
        "PatientInformation": {
            "Final": {
                "PatientFirstName": "Synthetic",
                "PatientLastName": "CohortOne",
                "PatientGender": "GenderDef.Female",
                "PatientDateOfBirth": "1968-04-01",
                "Diagnosis": "DiagnosisDef.Parkinsons",
                "PatientId": "SYNTH-001",
            }
        },
        "DeviceInformation": {
            "Final": {
                "Neurostimulator": "Percept PC",
                "NeurostimulatorModel": "B35200",
                "NeurostimulatorSerialNumber": "SN-SYNTH-001",
            }
        },
        "GroupHistory": [
            {
                "SessionDate": "2025-05-25T08:00:00Z",
                "Groups": [
                    {
                        "GroupId": "GroupIdDef.GROUP_A",
                        "Active": False,
                        "ProgramSettings": {
                            "SensingChannel": [
                                {
                                    "HemisphereLocation": "HemisphereLocationDef.Left",
                                    "Channel": "SensingElectrodeConfigDef.ZERO_TWO_LEFT",
                                    "LowerLfpThreshold": 6.0,
                                    "UpperLfpThreshold": 18.0,
                                }
                            ],
                            "LeftHemisphere": {
                                "Programs": [
                                    {
                                        "AmplitudeInMilliAmps": 1.8,
                                        "RateInHertz": 130,
                                        "PulseWidthInMicroSecond": 60,
                                    }
                                ]
                            },
                        },
                    },
                    {
                        "GroupId": "GroupIdDef.GROUP_B",
                        "Active": True,
                        "Mode": "GroupModeDef.ADAPTIVE",
                        "ProgramSettings": {
                            "AdaptiveTherapyStatus": "AdaptiveTherapyStatusDef.RUNNING",
                            "SensingChannel": [
                                {
                                    "HemisphereLocation": "HemisphereLocationDef.Left",
                                    "Channel": "SensingElectrodeConfigDef.ZERO_TWO_LEFT",
                                    "AdaptiveTherapyStatus": "AdaptiveTherapyStatusDef.RUNNING",
                                    "LowerLfpThreshold": 6.0,
                                    "UpperLfpThreshold": 18.0,
                                }
                            ],
                            "LeftHemisphere": {
                                "Programs": [
                                    {
                                        "AmplitudeInMilliAmps": 2.2,
                                        "RateInHertz": 130,
                                        "PulseWidthInMicroSecond": 60,
                                    }
                                ]
                            },
                        },
                    },
                ],
            }
        ],
        "DiagnosticData": {
            "EventLogs": [
                {
                    "DateTime": "2025-05-25T09:00:00Z",
                    "ParameterTrendId": "ParameterTrendIdDef.ActiveGroup",
                    "NewGroupId": "GroupIdDef.GROUP_A",
                },
                {
                    "DateTime": "2025-05-26T06:00:00Z",
                    "ParameterTrendId": "ParameterTrendIdDef.ActiveGroup",
                    "NewGroupId": "GroupIdDef.GROUP_B",
                },
            ],
            "LFPTrendLogs": {
                "HemisphereLocationDef.Left": {
                    "2025-05-25T00:00:00Z": [
                        {
                            "DateTime": "2025-05-25T12:00:00Z",
                            "LFP": 11.5,
                            "AmplitudeInMilliAmps": 1.8,
                        },
                        {
                            "DateTime": "2025-05-25T12:10:00Z",
                            "LFP": 12.2,
                            "AmplitudeInMilliAmps": 1.8,
                        },
                    ],
                    "2025-05-26T00:00:00Z": [
                        {
                            "DateTime": "2025-05-26T08:00:00Z",
                            "LFP": 14.0,
                            "AmplitudeInMilliAmps": 2.0,
                        },
                        {
                            "DateTime": "2025-05-26T08:10:00Z",
                            "LFP": 19.5,
                            "AmplitudeInMilliAmps": 2.2,
                        },
                    ],
                }
            },
        },
    }


class TestRealJsonPipeline(unittest.TestCase):
    """End-to-end tests across bundled demo JSON exports and multi-epoch sessions."""

    @classmethod
    def setUpClass(cls) -> None:
        demo_dir = os.path.join(APP_DIR, "demo_data")
        cls.file1_path = os.path.join(demo_dir, "demo_visit1_mapping.json")
        cls.file2_path = os.path.join(demo_dir, "demo_visit3_chronic_adbs.json")
        cls.mixed_session = _make_mixed_cdbs_adbs_session()
        with open(cls.file2_path, "r", encoding="utf-8") as fh:
            cls.demo_visit3 = json.load(fh)

    def test_active_group_resolver(self) -> None:
        """Verify build_active_group_resolver resolves group transitions chronologically."""
        resolver = DataProcessor.build_active_group_resolver(self.mixed_session)
        self.assertIsNotNone(resolver)

        gid_cdbs = resolver("2025-05-25T12:00:00Z")
        gid_adbs = resolver("2025-05-26T08:00:00Z")
        self.assertEqual(gid_cdbs, "GroupIdDef.GROUP_A")
        self.assertEqual(gid_adbs, "GroupIdDef.GROUP_B")

    def test_group_node_resolver_and_mode(self) -> None:
        """Verify build_group_node_resolver and get_adaptive_mode_for_hemi."""
        gid_resolver = DataProcessor.build_active_group_resolver(
            self.mixed_session
        )
        dt_str = "2025-05-26T08:00:00Z"
        gid = gid_resolver(dt_str)

        node_resolver = DataProcessor.build_group_node_resolver(
            self.mixed_session, gid, "Left"
        )
        gnode = node_resolver(dt_str)
        self.assertIsNotNone(gnode)

        mode = DataProcessor.get_adaptive_mode_for_hemi(gnode, "Left")
        self.assertEqual(mode, "adaptive")

        gnode_cdbs = DataProcessor.build_group_node_resolver(
            self.mixed_session, "GroupIdDef.GROUP_A", "Left"
        )("2025-05-25T12:00:00Z")
        self.assertEqual(
            DataProcessor.get_adaptive_mode_for_hemi(gnode_cdbs, "Left"),
            "nonadaptive",
        )

    def test_lfp_plot_data_threshold_suppression(self) -> None:
        """Verify prepare_lfp_plot_data suppresses thresholds during cDBS periods."""
        import copy

        session_copy = copy.deepcopy(self.mixed_session)
        logs = session_copy["DiagnosticData"]["LFPTrendLogs"]
        DataProcessor.filter_lfp_trend_logs(logs, selected_dates=None)

        plot_data = DataProcessor.prepare_lfp_plot_data(
            logs, raw_json=session_copy
        )
        self.assertIsInstance(plot_data, list)
        self.assertGreater(len(plot_data), 0)

        for hemi_item in plot_data:
            self.assertIn("UpperLfpThresholdSequence", hemi_item)
            up_seq = hemi_item["UpperLfpThresholdSequence"]
            self.assertIsInstance(up_seq, list)
            self.assertTrue(any(val is None for val in up_seq))
            self.assertTrue(any(val is not None for val in up_seq))

    def test_bundled_visit_pipeline(self) -> None:
        """Verify DataModel ingestion on bundled chronic aDBS visit JSON."""
        model = DataModel()
        with open(self.file2_path, "rb") as fh:
            model.load_and_process_data(
                fh.read(), file_name=os.path.basename(self.file2_path)
            )

        pat_info = model.patient_info
        self.assertIsInstance(pat_info, dict)
        self.assertIn("First Name", pat_info)

        lfp_dates = model.get_lfp_log_dates()
        self.assertIsInstance(lfp_dates, list)
        self.assertGreater(len(lfp_dates), 0)

    def test_multi_file_merge(self) -> None:
        """Verify DataModel multi-file merging across longitudinal demo visits."""
        with (
            open(self.file1_path, "rb") as f1,
            open(self.file2_path, "rb") as f2,
        ):
            contents = [f1.read(), f2.read()]
        filenames = [
            os.path.basename(self.file1_path),
            os.path.basename(self.file2_path),
        ]
        model = DataModel()
        model.load_and_process_multi(contents, file_names=filenames)

        merged_json = model._json_data
        self.assertIsInstance(merged_json, dict)

        gh = merged_json.get("GroupHistory", [])
        self.assertIsInstance(gh, list)
        self.assertGreater(len(gh), 0)

        elog = merged_json.get("DiagnosticData", {}).get("EventLogs", [])
        self.assertIsInstance(elog, list)
        self.assertGreater(len(elog), 0)


if __name__ == "__main__":
    unittest.main()
