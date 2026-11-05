import json
import os
import sys
import unittest
from datetime import datetime
from unittest.mock import patch

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import importlib.util

from controller import DataController
from model import DataModel
from processor import DataProcessor
from view import DataView

_DEPLOY_PATH = os.path.join(_ROOT, "deployment", "dbs-json", "main.py")
_spec = importlib.util.spec_from_file_location(
    "deployment_main_snap", _DEPLOY_PATH
)
deployment_main = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(deployment_main)


def _build_synthetic_medtronic_json() -> dict:
    """Build a synthetic Medtronic Percept JSON with multiple dates, sessions,
    channels, and modalities.
    """
    fs = 250
    n_samples = 500  # 2 seconds
    t = np.arange(n_samples) / fs
    sig_beta = (15.0 * np.sin(2 * np.pi * 20.0 * t)).tolist()
    sig_alpha = (10.0 * np.sin(2 * np.pi * 10.0 * t)).tolist()

    return {
        "SessionDate": "2025-01-15T10:00:00Z",
        "SessionEndDate": "2025-01-15T10:30:00Z",
        "ProgrammerTimezone": "UTC+01:00",
        "PatientInformation": {
            "Initial": {
                "PatientFirstName": "Test",
                "PatientLastName": "Patient",
                "PatientId": "PT-001",
                "Diagnosis": "Other",
            },
            "Final": {
                "PatientFirstName": "Test",
                "PatientLastName": "Patient",
                "PatientId": "PT-001",
                "Diagnosis": "Other",
            },
        },
        "DeviceInformation": {
            "Initial": {
                "Neurostimulator": "Percept PC",
                " NeurostimulatorModel": "B35200",
                "NeurostimulatorSerialNumber": "SN12345",
                "NeurostimulatorLocation": "Chest",
                "ImplantDate": "2024-06-01T00:00:00Z",
                "DeviceDateTime": "2025-01-15T10:00:00Z",
                "OverdischargeCount": "0",
            },
            "Final": {
                "Neurostimulator": "Percept PC",
                "NeurostimulatorModel": "B35200",
                "NeurostimulatorSerialNumber": "SN12345",
                "NeurostimulatorLocation": "Chest",
                "ImplantDate": "2024-06-01T00:00:00Z",
                "DeviceDateTime": "2025-01-15T10:30:00Z",
                "OverdischargeCount": "0",
            },
        },
        "BatteryInformation": {
            "BatteryPercentage": 95,
            "BatteryStatus": "OK",
            "EstimatedBatteryLifeMonths": 48,
            "therapy": "Standard",
        },
        "LeadConfiguration": {
            "Initial": [
                {
                    "Hemisphere": "HemisphereLocationDef.Left",
                    "LeadLocation": "STN",
                    "ElectrodeNumber": "0-3",
                    "Model": "SenSight",
                },
                {
                    "Hemisphere": "HemisphereLocationDef.Right",
                    "LeadLocation": "STN",
                    "ElectrodeNumber": "8-11",
                    "Model": "SenSight",
                },
            ],
            "Final": [],
        },
        "Groups": {
            "Initial": [
                {
                    "GroupId": "GroupIdDef.GROUP_A",
                    "Active": True,
                    "Mode": "ProgramMode.Continuous",
                    "ProgramSettings": {
                        "RateInHertz": 130,
                        "SensingChannel": [
                            {
                                "HemisphereLocation": "HemisphereLocationDef.Left",
                                "Channel": "SensingElectrodeConfigDef.ZERO_AND_TWO_LEFT",
                                "UpperLfpThreshold": 1200,
                                "LowerLfpThreshold": 600,
                                "UpperCaptureAmplitudesInMilliAmps": 2.5,
                                "LowerCaptureAmplitudesInMilliAmps": 1.2,
                                "MeasuredUpperLfp": 1100,
                                "MeasuredLowerLfp": 550,
                                "SuspendAmplitudeInMilliAmps": 1.5,
                                "ElectrodeState": [
                                    {
                                        "Electrode": "ElectrodeDef.Case",
                                        "ElectrodeSign": "ElectrodeRowType.Anode",
                                    },
                                    {
                                        "Electrode": "ElectrodeDef.Cylindrical_1L",
                                        "ElectrodeSign": "ElectrodeRowType.Cathode",
                                    },
                                ],
                                "PulseWidthInMicroSecond": 60,
                                "RateInHertz": 130,
                                "SensingSetup": {
                                    "FrequencyInHertz": 20.5,
                                    "AveragedLfp": 800,
                                    "ChannelSignalResult": {
                                        "FFTBinData": [1.0, 2.0, 3.0, 4.0],
                                        "Hertz": [10.0, 15.0, 20.0, 25.0],
                                    },
                                },
                            }
                        ],
                    },
                }
            ],
            "Final": [],
        },
        "DiagnosticData": {
            "LFPTrendLogs": {
                "HemisphereLocationDef.Left": {
                    "2025-01-10T00:00:00Z": [
                        {
                            "DateTime": "2025-01-10T08:00:00Z",
                            "LFP": 750.0,
                            "AmplitudeInMilliAmps": 1.8,
                        },
                        {
                            "DateTime": "2025-01-10T08:10:00Z",
                            "LFP": 780.0,
                            "AmplitudeInMilliAmps": 1.9,
                        },
                    ],
                    "2025-01-11T00:00:00Z": [
                        {
                            "DateTime": "2025-01-11T09:00:00Z",
                            "LFP": 920.0,
                            "AmplitudeInMilliAmps": 2.1,
                        },
                    ],
                    "2025-01-12T00:00:00Z": [
                        {
                            "DateTime": "2025-01-12T10:00:00Z",
                            "LFP": 680.0,
                            "AmplitudeInMilliAmps": 1.6,
                        },
                    ],
                },
                "HemisphereLocationDef.Right": {
                    "2025-01-10T00:00:00Z": [
                        {
                            "DateTime": "2025-01-10T08:00:00Z",
                            "LFP": 640.0,
                            "AmplitudeInMilliAmps": 1.5,
                        },
                        {
                            "DateTime": "2025-01-10T08:10:00Z",
                            "LFP": 660.0,
                            "AmplitudeInMilliAmps": 1.5,
                        },
                    ],
                    "2025-01-11T00:00:00Z": [
                        {
                            "DateTime": "2025-01-11T09:00:00Z",
                            "LFP": 810.0,
                            "AmplitudeInMilliAmps": 1.7,
                        },
                    ],
                    "2025-01-12T00:00:00Z": [
                        {
                            "DateTime": "2025-01-12T10:00:00Z",
                            "LFP": 590.0,
                            "AmplitudeInMilliAmps": 1.4,
                        },
                    ],
                },
            },
            "LfpFrequencySnapshotEvents": [
                {
                    "DateTime": "2025-01-10T08:05:00Z",
                    "EventID": 1,
                    "EventName": "Medication",
                    "LFP": True,
                    "Cycling": False,
                    "LfpFrequencySnapshotHemisphere": {
                        "HemisphereLocationDef.Left": {
                            "SenseID": "SensingElectrodeConfigDef.ZERO_AND_TWO_LEFT",
                            "FFTBinData": [1.2, 2.5, 4.1, 1.8],
                            "Frequency": [8.0, 16.0, 20.0, 30.0],
                        },
                        "HemisphereLocationDef.Right": {
                            "SenseID": "SensingElectrodeConfigDef.ZERO_AND_TWO_RIGHT",
                            "FFTBinData": [1.0, 2.1, 3.5, 1.4],
                            "Frequency": [8.0, 16.0, 20.0, 30.0],
                        },
                    },
                },
                {
                    "DateTime": "2025-01-11T09:05:00Z",
                    "EventID": 2,
                    "EventName": "Dyskinesia",
                    "LFP": True,
                    "Cycling": False,
                    "LfpFrequencySnapshotHemisphere": {
                        "HemisphereLocationDef.Left": {
                            "SenseID": "SensingElectrodeConfigDef.ZERO_AND_TWO_LEFT",
                            "FFTBinData": [0.9, 1.5, 2.1, 1.1],
                            "Frequency": [8.0, 16.0, 20.0, 30.0],
                        },
                    },
                },
            ],
        },
        "BrainSenseTimeDomain": [
            {
                "FirstPacketDateTime": "2025-01-15T10:05:00.000Z",
                "Channel": "ZERO_TWO_LEFT",
                "SampleRateInHz": fs,
                "TimeDomainData": sig_beta,
                "TicksInMses": "0,250",
                "GlobalPacketSizes": "250,250",
                "Gain": "250",
            },
            {
                "FirstPacketDateTime": "2025-01-15T10:05:00.000Z",
                "Channel": "ZERO_TWO_RIGHT",
                "SampleRateInHz": fs,
                "TimeDomainData": sig_alpha,
                "TicksInMses": "0,250",
                "GlobalPacketSizes": "250,250",
                "Gain": "250",
            },
            {
                "FirstPacketDateTime": "2025-01-15T10:20:00.000Z",
                "Channel": "ZERO_TWO_LEFT",
                "SampleRateInHz": fs,
                "TimeDomainData": sig_alpha,
                "TicksInMses": "0,250",
                "GlobalPacketSizes": "250,250",
                "Gain": "250",
            },
        ],
        "BrainSenseLfp": [
            {
                "FirstPacketDateTime": "2025-01-15T10:05:00.000Z",
                "Channel": "ZERO_TWO_LEFT,ZERO_TWO_RIGHT",
                "SampleRateInHz": 2,
                "TherapySnapshot": {
                    "Left": {
                        "FrequencyInHertz": 20.0,
                        "PulseRateInHertz": 130,
                        "PulseWidthInMicroSecond": 60,
                        "UpperLfpThreshold": 1200,
                        "LowerLfpThreshold": 600,
                    },
                    "Right": {
                        "FrequencyInHertz": 20.0,
                        "PulseRateInHertz": 130,
                        "PulseWidthInMicroSecond": 60,
                        "UpperLfpThreshold": 1100,
                        "LowerLfpThreshold": 500,
                    },
                },
                "LfpData": [
                    {
                        "TicksInMs": 0,
                        "Left": {"LFP": 750, "mA": 1.8},
                        "Right": {"LFP": 650, "mA": 1.5},
                    },
                    {
                        "TicksInMs": 500,
                        "Left": {"LFP": 780, "mA": 1.9},
                        "Right": {"LFP": 670, "mA": 1.5},
                    },
                ],
            },
            {
                "FirstPacketDateTime": "2025-01-15T10:20:00.000Z",
                "Channel": "ZERO_TWO_LEFT",
                "SampleRateInHz": 2,
                "TherapySnapshot": {
                    "Left": {
                        "FrequencyInHertz": 20.0,
                        "PulseRateInHertz": 130,
                        "PulseWidthInMicroSecond": 60,
                        "UpperLfpThreshold": 1200,
                        "LowerLfpThreshold": 600,
                    }
                },
                "LfpData": [
                    {
                        "TicksInMs": 0,
                        "Left": {"LFP": 710, "mA": 1.7},
                        "Right": {"LFP": 0, "mA": 0},
                    }
                ],
            },
        ],
        "Impedance": [
            {
                "Hemisphere": "HemisphereLocationDef.Left",
                "Impedance": [
                    {
                        "ResultValue": 1250,
                        "Cathode": "ElectrodeDef.Cylindrical_0",
                        "Anode": ["ElectrodeDef.Case"],
                    }
                ],
            }
        ],
    }


class TestSnapshotAndHtmlExport(unittest.TestCase):
    def setUp(self):
        st.session_state.clear()

    def test_encode_decode_roundtrip(self):
        """Verify lossless typed JSON serialization/deserialization for complex
        plot data.
        """
        df = pd.DataFrame(
            {
                "FirstPacketDateTime": ["2025-01-15 10:05:00"],
                "Channel": ["0-2 Left"],
                "Value": [1.23],
            }
        )
        original = {
            "df": df,
            "arr": np.array([[1.0, 2.5], [3.5, 4.0]]),
            "dt": datetime(2025, 1, 15, 10, 5, 0),
            "ts": pd.Timestamp("2025-01-15 10:05:00"),
            "tuple_val": (13.0, 30.0),
            "set_val": {"0-2 Left", "0-2 Right"},
            "nan_val": float("nan"),
        }
        encoded = DataProcessor.encode_for_snapshot(original)
        json_str = json.dumps(encoded)
        decoded = DataProcessor.decode_from_snapshot(json.loads(json_str))

        self.assertIsInstance(decoded["df"], pd.DataFrame)
        self.assertEqual(list(decoded["df"]["Channel"]), ["0-2 Left"])
        self.assertIsInstance(decoded["arr"], np.ndarray)
        np.testing.assert_allclose(decoded["arr"], original["arr"])
        self.assertIsInstance(decoded["dt"], datetime)
        self.assertEqual(decoded["dt"], original["dt"])
        self.assertEqual(decoded["tuple_val"], (13.0, 30.0))
        self.assertEqual(decoded["set_val"], {"0-2 Left", "0-2 Right"})
        self.assertIsNone(decoded["nan_val"])

    def test_snapshot_strict_stripping_and_irrecoverability(self):
        """Verify the core user requirement:
        - Dropped dates, dropped streaming sessions, dropped channels, and
          unselected modalities
        are permanently stripped from the exported JSON snapshot.
        - Reloading the snapshot JSON cannot recover dropped
          dates/sessions/channels/modalities,
        while still allowing further dropping or DSP parameter changes on the
          kept subset.
        """
        raw_medtronic = _build_synthetic_medtronic_json()
        raw_bytes = json.dumps(raw_medtronic).encode("utf-8")

        model = DataModel()
        model.load_and_process_data(raw_bytes, file_name="raw_percept.json")
        self.assertFalse(model.is_snapshot_mode)

        # Raw file has 3 dates: 2025-01-10, 2025-01-11, 2025-01-12
        all_dates = [d[:10] for d in model.get_lfp_log_dates("LFP Timeline")]
        self.assertEqual(
            sorted(all_dates), ["2025-01-10", "2025-01-11", "2025-01-12"]
        )

        # Raw file has 2 streaming records (10:05:00 with Left+Right, 10:20:00
        # with Left)
        all_td_records = model.get_brainsense_timedomain_records()
        self.assertEqual(len(all_td_records), 2)

        # Simulate clinician:
        # 1. Selecting ONLY ["LFP Timeline", "BrainSense Streaming"] (dropping
        # Impedance, Group History, etc.)
        # 2. Dropping date "2025-01-11" (keeping only ["2025-01-10",
        # "2025-01-12"])
        # 3. Selecting only EventID=1 on 2025-01-10
        # 4. Selecting only the first streaming session (10:05:00) and ONLY
        # channel "0-2 Left" (dropping "0-2 Right" and 10:20:00)
        kept_dates = ["2025-01-10", "2025-01-12"]
        model.update_selected_lfp_dates(kept_dates)
        events_in_range = pd.DataFrame(
            model.get_event_log_dates(
                snapshot_only=False, filter_by_selected_dates=True
            )
        )
        selected_td_df = all_td_records.iloc[
            [0]
        ].copy()  # Only 2025-01-15 10:05:00

        export_context = {
            "selected_data": ["LFP Timeline", "BrainSense Streaming"],
            "lfp_selected_dates": kept_dates,
            "lfp_selected_events": events_in_range,
            "streaming": {
                "BrainSense Streaming": {
                    "selected_records": selected_td_df,
                    "selected_channels": ["0-2-LEFT"],
                    "outlier_threshold": 1.5,
                    "interval_range": (0.0, 2.0),
                    "concatenate_gaps": False,
                    "selected_denoising_methods": ["Bandpass Filter"],
                    "ecg_params": {},
                    "bandpass_params": {
                        "low_freq": 13.0,
                        "high_freq": 30.0,
                        "filter_order": 4,
                    },
                    "selected_additional_info": [
                        "Power Spectral Density (PSD)"
                    ],
                    "spectrogram_params": None,
                    "scalogram_params": None,
                    "burst_params": None,
                    "pac2d_params": None,
                    "cfc_params": None,
                }
            },
            "precomputed_plot_data": {
                "BrainSense Streaming": {
                    "param_signature": {"selected_channels": ["0-2-LEFT"]},
                }
            },
        }
        ui_state = {
            "data_summary": ["LFP Timeline", "BrainSense Streaming"],
            "LFP Timeline_date_filter": kept_dates,
            "BrainSense Streaming_ch_sel": ["0-2-LEFT"],
            "BrainSense Streaming_denoising": ["Bandpass Filter"],
            "BrainSense Streaming_bandpass_low": 13.0,
            "BrainSense Streaming_bandpass_high": 30.0,
            "BrainSense Streaming_additional_info": [
                "Power Spectral Density (PSD)"
            ],
        }
        aggrid_rows = {
            "BrainSense Streaming_record_selection": selected_td_df.to_dict(
                orient="records"
            ),
        }

        snapshot_bytes = model.build_snapshot_export_bytes(
            export_context=export_context,
            ui_state=ui_state,
            aggrid_selected_rows=aggrid_rows,
            clinician_notes="Kept Jan 10 & Jan 12 only; 0-2-LEFT beta band.",
        )

        # Verify the exported JSON is recognized as an App Snapshot
        snapshot_dict = json.loads(snapshot_bytes.decode("utf-8"))
        self.assertTrue(DataModel.is_app_snapshot(snapshot_dict))
        self.assertFalse(DataModel.is_app_snapshot(raw_medtronic))

        # Reload the snapshot into a fresh DataModel
        reloaded_model = DataModel()
        reloaded_model.load_and_process_data(
            snapshot_bytes, file_name="exported_snapshot.json"
        )

        self.assertTrue(reloaded_model.is_snapshot_mode)
        self.assertEqual(
            reloaded_model.snapshot_meta["clinician_notes"],
            "Kept Jan 10 & Jan 12 only; 0-2-LEFT beta band.",
        )

        # 1. Unselected modalities (Impedance, Group History) are stripped from
        # data_summary
        self.assertEqual(
            reloaded_model.data_summary,
            ["LFP Timeline", "BrainSense Streaming"],
        )

        # 2. Dropped date "2025-01-11" is permanently stripped and CANNOT be
        # recovered!
        reloaded_dates = [
            d[:10] for d in reloaded_model.get_lfp_log_dates("LFP Timeline")
        ]
        self.assertEqual(sorted(reloaded_dates), ["2025-01-10", "2025-01-12"])
        self.assertNotIn("2025-01-11", reloaded_dates)

        # 3. Dropped event on 2025-01-11 (Dyskinesia) is permanently stripped
        reloaded_events = reloaded_model.get_event_log_dates(
            snapshot_only=False, filter_by_selected_dates=False
        )
        event_names = [e["Event Name"] for e in reloaded_events]
        self.assertEqual(event_names, ["Medication"])
        self.assertNotIn("Dyskinesia", event_names)

        # 4. Dropped streaming session (10:20:00) and dropped channel
        # ("0-2-RIGHT") are permanently stripped
        reloaded_td_records = reloaded_model.get_brainsense_timedomain_records()
        self.assertEqual(len(reloaded_td_records), 1)
        self.assertEqual(reloaded_td_records.iloc[0]["Channel"], "0-2-LEFT")
        self.assertNotIn("RIGHT", reloaded_td_records.iloc[0]["Channel"])

        # 5. Verify user CAN further drop a date ("2025-01-12") or modify DSP
        # parameters on the reloaded snapshot
        further_subset_plot = reloaded_model.get_data(
            "LFP Timeline",
            selected_dates=["2025-01-10"],
            active_threshold=reloaded_model.get_lfp_threshold_in_active_group(),
            outlier_threshold=1.5,
            gap_threshold_hours=4.0,
            raw_json=reloaded_model._json_data,
        )
        self.assertTrue(len(further_subset_plot) > 0)
        for entry in further_subset_plot:
            for dt_val in entry.get("DateTime", []):
                if dt_val is not None:
                    self.assertEqual(str(dt_val)[:10], "2025-01-10")

        # Verify user can re-extract streaming data and run new bandpass
        # settings on the kept channel
        td_data = reloaded_model.get_data(
            "BrainSense Streaming",
            selected_records=reloaded_td_records,
            outlier_threshold=1.5,
            bandpass_filter=False,
        )
        self.assertEqual(len(td_data), 1)
        self.assertIn("0-2-Left", td_data[0])
        self.assertNotIn("0-2-Right", td_data[0])
        filtered_td = reloaded_model.get_bandpass_filtered_timedomain_data(
            td_data, {"low_freq": 8.0, "high_freq": 12.0, "filter_order": 4}
        )
        self.assertIn("0-2-Left", filtered_td[0])

    def test_html_report_generation_contains_readonly_config_and_plots(self):
        """Verify that generate_readonly_html_report produces a self-contained HTML report with locked config cards and Plotly figures."""
        raw_medtronic = _build_synthetic_medtronic_json()
        raw_bytes = json.dumps(raw_medtronic).encode("utf-8")

        model = DataModel()
        model.load_and_process_data(raw_bytes, file_name="raw_percept.json")
        view = DataView()
        view.reset_report_capture()

        # Simulate rendering a Plotly chart through
        # view._render_and_capture_plotly
        fig = go.Figure(
            data=[go.Scatter(x=[0, 1, 2], y=[10, 20, 15], name="0-2 Left")]
        )
        fig.update_layout(title="LFP Timeline Test Figure")
        with patch("streamlit.plotly_chart"):
            view._render_and_capture_plotly(
                fig, section="LFP Timeline", title="LFP Timeline Test Figure"
            )

        self.assertEqual(len(view._captured_report_figures), 1)

        export_context = {
            "selected_data": ["LFP Timeline", "BrainSense Streaming"],
            "lfp_selected_dates": ["2025-01-10", "2025-01-12"],
            "streaming": {
                "BrainSense Streaming": {
                    "selected_channels": ["0-2 Left"],
                    "outlier_threshold": 1.5,
                    "interval_range": (0.0, 2.0),
                    "concatenate_gaps": False,
                    "selected_denoising_methods": ["Band-pass Filter"],
                    "bandpass_params": {
                        "lowcut": 13.0,
                        "highcut": 30.0,
                        "order": 4,
                    },
                    "selected_additional_info": [
                        "Power Spectral Density (PSD)"
                    ],
                }
            },
        }
        ui_state = {
            "LFP Timeline_outlier_checkbox": True,
            "LFP Timeline_outlier_slider": 1.5,
            "LFP Timeline_subplots_toggle": True,
            "LFP Timeline_thresh_toggle": True,
        }

        html_bytes = view.generate_readonly_html_report(
            model=model,
            export_context=export_context,
            ui_state=ui_state,
            clinician_notes="Clinical review verified beta peak at 20 Hz.",
        )
        html_str = html_bytes.decode("utf-8")

        self.assertIn("<!DOCTYPE html>", html_str)
        self.assertIn("Read-Only Interactive Report", html_str)
        self.assertIn("Read-Only Snapshot Configuration", html_str)
        self.assertIn("Clinical review verified beta peak at 20 Hz.", html_str)
        self.assertIn("2025-01-10", html_str)
        self.assertIn("13.0–30.0 Hz (Order 4)", html_str)
        self.assertIn("plotly-graph-div", html_str)
        self.assertIn("Hao.ding@acm.org", html_str)
        self.assertIn("Josef-Schneider-Str. 11", html_str)
        self.assertIn("report-footer-logo", html_str)

    def test_multi_file_upload_with_snapshot_is_blocked(self):
        """Verify that uploading an App Snapshot JSON alongside other files is
        detected and blocked.
        """
        raw_medtronic = _build_synthetic_medtronic_json()
        raw_bytes = json.dumps(raw_medtronic).encode("utf-8")

        model = DataModel()
        model.load_and_process_data(raw_bytes, file_name="raw_percept.json")
        snapshot_bytes = model.build_snapshot_export_bytes(
            export_context={
                "selected_data": ["LFP Timeline"],
                "lfp_selected_dates": ["2025-01-10"],
            },
            ui_state={"data_summary": ["LFP Timeline"]},
            aggrid_selected_rows={},
            clinician_notes="",
        )

        has_conflict, snap_files, raw_files = (
            DataModel.detect_multi_file_snapshot_conflict(
                [raw_bytes, snapshot_bytes],
                ["visit1.json", "exported_snapshot.json"],
            )
        )
        self.assertTrue(has_conflict)
        self.assertEqual(snap_files, ["exported_snapshot.json"])
        self.assertEqual(raw_files, ["visit1.json"])

        with self.assertRaises(ValueError):
            model.load_and_process_multi(
                [raw_bytes, snapshot_bytes],
                ["visit1.json", "exported_snapshot.json"],
            )

    def test_deployment_parity_for_snapshot_and_export_methods(self):
        """Verify that deployment/dbs-json/main.py has all snapshot and export
        methods in parity with modular files.
        """
        for cls_name, mod_cls, dep_cls in [
            ("DataProcessor", DataProcessor, deployment_main.DataProcessor),
            ("DataModel", DataModel, deployment_main.DataModel),
            ("DataView", DataView, deployment_main.DataView),
            ("DataController", DataController, deployment_main.DataController),
        ]:
            for method_name in [
                m for m in dir(mod_cls) if not m.startswith("__")
            ]:
                self.assertTrue(
                    hasattr(dep_cls, method_name),
                    f"{cls_name}.{method_name} missing from deployment/dbs-json/main.py",
                )


if __name__ == "__main__":
    unittest.main()
