"""Branch & Statement Saturation Suite for CommonSense MVC Spine.

Targets 100.00% statement and branch coverage across `model.py` and
`controller.py` using deterministic synthetic Percept JSON structures,
multi-visit provenance collisions, and lightweight Streamlit MVC stubs.
"""

# pylint: disable=protected-access,wrong-import-position

from __future__ import annotations

from collections import UserDict
import contextlib
import os
import sys
from typing import Any
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import streamlit as st

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import controller as controller_mod
from controller import DataController, _callable_accepts_kwarg
from core.diagnostics import FlightRecorder
from core.session_store import (
    KEY_HYDRATED_SNAPSHOT_ID,
    KEY_SNAPSHOT_AGGRID_PRESELECT,
    SessionStateStore,
)
from model import DataModel


class _BannerStub:
    """Lightweight placeholder stub exposing `.empty()`."""

    def empty(self) -> None:
        """Clear loading banner placeholder."""


class _UploadFileStub:
    """Lightweight uploaded file stub with `.getvalue()` and `.name`."""

    def __init__(self, payload: bytes, name: str) -> None:
        self._payload = payload
        self.name = name

    def getvalue(self) -> bytes:
        """Return raw uploaded bytes."""
        return self._payload


class _NonUnittestViewStub:
    """Custom view stub whose `__module__` does not start with `unittest`."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self._current_report_section = "General"
        self._current_report_subsection = ""

    def __setattr__(self, name: str, value: Any) -> None:
        super().__setattr__(name, value)

    def __delattr__(self, name: str) -> None:
        super().__delattr__(name)

    def display_header(self, title: str) -> None:
        """Record header call."""
        self.calls.append(f"header:{title}")

    def display_markdown(self, text: str) -> None:
        """Record markdown call."""
        self.calls.append(f"md:{text}")

    def display_loading_banner(self, msg: str) -> _BannerStub:
        """Return a clearable loading banner stub."""
        self.calls.append(f"banner:{msg}")
        return _BannerStub()

    @contextlib.contextmanager
    def popover_or_expander(self, label: str):
        """Yield inline container context."""
        self.calls.append(f"pop:{label}")
        yield

    def display_outlier_removal(
        self, field_name: str, inline: bool = False
    ) -> float | None:
        """Return None outlier threshold by default."""
        _ = (field_name, inline)
        return None

    def display_time_interval_selector(
        self, field_name: str, data: list, inline: bool = False
    ):
        """Return None interval by default."""
        _ = (field_name, data, inline)
        return None

    def display_data_selection(
        self,
        title: str,
        options: list,
        key: str,
        widget_string: str = "",
        default: list | None = None,
        modality_file_summary: dict | None = None,
    ) -> list:
        """Return default or empty selection."""
        _ = (title, options, key, widget_string, default, modality_file_summary)
        return []

    def display_table_filter(
        self,
        records,
        key: str,
        timeline_selected_events=None,
    ) -> pd.DataFrame:
        """Return DataFrame of records."""
        _ = (key, timeline_selected_events)
        return (
            records
            if isinstance(records, pd.DataFrame)
            else pd.DataFrame(records or [])
        )

    def display_clinical_error_boundary_card(
        self, report: dict, key_suffix: str = ""
    ) -> None:
        """Record error boundary card invocation."""
        self.calls.append(f"err_card:{key_suffix}:{report.get('panel', '')}")

    def reset_report_capture(self) -> None:
        """No-op report capture reset."""
        self.calls.append("reset_capture")

    def display_footer(self) -> None:
        """Record footer render."""
        self.calls.append("footer")

    def display_info_sidebar(
        self,
        pat_info,
        dev_info,
        akku_info,
        lead_info,
        clinical_summary=None,
        available_modalities=None,
    ) -> None:
        """Record sidebar render."""
        _ = (
            pat_info,
            dev_info,
            akku_info,
            lead_info,
            clinical_summary,
            available_modalities,
        )
        self.calls.append("sidebar")

    def display_clinical_visit_presets(self, available_modalities) -> None:
        """Record presets render."""
        _ = available_modalities
        self.calls.append("presets")

    def display_bottom_export_report_section(self, model, export_ctx) -> None:
        """Record bottom export section render."""
        _ = (model, export_ctx)
        self.calls.append("bottom_export")


class TestModelBranchSaturation(unittest.TestCase):
    """Exhaustive branch saturation tests for `DataModel` in `model.py`."""

    def test_tag_json_source_file_edge_shapes_and_exception(self) -> None:
        """Cover early exits, malformed nested shapes, and exception guard."""
        DataModel._tag_json_source_file(None, "visit.json")
        empty_obj: dict = {}
        DataModel._tag_json_source_file(empty_obj, "")
        self.assertEqual(empty_obj, {})

        # Non-dict DiagnosticData skips LFP/EventLogs loop
        d_nondict_diag = {"DiagnosticData": "invalid"}
        DataModel._tag_json_source_file(d_nondict_diag, "f1.json")
        self.assertEqual(d_nondict_diag, {"DiagnosticData": "invalid"})

        # Malformed LFPTrendLogs, EventLogs, and Impedance elements
        d_nested_bad = {
            "DiagnosticData": {
                "LFPTrendLogs": "not_a_dict",
                "EventLogs": "not_a_list",
            },
            "Impedance": "not_a_list",
        }
        DataModel._tag_json_source_file(d_nested_bad, "f2.json")

        d_nested_items = {
            "DiagnosticData": {
                "LFPTrendLogs": {
                    "Left": "not_a_dict",
                    "Right": {
                        "2025-01-01": "not_a_list",
                        "2025-01-02": [
                            "not_a_dict",
                            {"DateTime": "2025-01-02"},
                        ],
                    },
                },
                "EventLogs": ["not_a_dict", {"DateTime": "2025-01-02"}],
            },
            "Impedance": ["not_a_dict", {"ImpedanceStatus": "OK"}],
        }
        DataModel._tag_json_source_file(d_nested_items, "f3.json")
        self.assertEqual(
            d_nested_items["Impedance"][1]["_source_files"], ["f3.json"]
        )

        # Trigger AttributeError inside DeviceInformation.get("Final")
        d_bad_dev = {"DeviceInformation": "corrupt_string"}
        DataModel._tag_json_source_file(d_bad_dev, "f4.json")
        self.assertEqual(d_bad_dev["DeviceInformation"], "corrupt_string")

    def test_snapshot_dict_and_effective_session_dt_and_dedup_keys(
        self,
    ) -> None:
        """Cover snapshot fallbacks, epoch session dt, and dedup keys."""
        model = DataModel()
        model._load_from_snapshot_dict(
            {
                "pruned_dataset": "not_a_dict",
                "snapshot_meta": {"version": "1.0"},
            },
            file_name="snap.json",
        )
        self.assertTrue(model.is_snapshot_mode)
        self.assertEqual(model.json_data["_loaded_file_names"], ["snap.json"])
        self.assertIsInstance(model.session_integrity_report, dict)

        # _extract_effective_session_dt
        self.assertEqual(DataModel._extract_effective_session_dt(None), "")
        self.assertEqual(
            DataModel._extract_effective_session_dt(
                {
                    "SessionDate": "1970-01-01T00:00:00Z",
                    "DeviceInformation": {
                        "Final": {"DeviceDateTime": "2025-03-10T10:00:00Z"}
                    },
                }
            ),
            "2025-03-10T10:00:00Z",
        )
        self.assertEqual(
            DataModel._extract_effective_session_dt(
                {
                    "SessionDate": "1970-01-01T00:00:00Z",
                    "DeviceInformation": {"Final": {"DeviceDateTime": "1970"}},
                }
            ),
            "1970-01-01T00:00:00Z",
        )

        # _record_dedup_key across all modality branches
        self.assertIsNone(
            DataModel._record_dedup_key("BrainSenseTimeDomain", "bad")
        )
        self.assertIsNone(
            DataModel._record_dedup_key(
                "BrainSenseTimeDomain", {"Channel": "0"}
            )
        )
        self.assertIsNone(
            DataModel._record_dedup_key("BrainSenseLfp", {"Channel": "0"})
        )
        self.assertIsNone(
            DataModel._record_dedup_key("GroupHistory", {"Groups": []})
        )
        self.assertIsNone(
            DataModel._record_dedup_key("Impedance", {"Hemisphere": []})
        )
        self.assertEqual(
            DataModel._record_dedup_key(
                "LFPMontage",
                {"DateTime": "2025-01-01T00:00:00Z", "Hemisphere": "Left"},
            )[0],
            "dt",
        )
        self.assertIsNone(
            DataModel._record_dedup_key("LFPMontage", {"Hemisphere": "Left"})
        )

    def test_merge_json_list_single_and_collision_and_device_history(
        self,
    ) -> None:
        """Cover single-item merge, sid collision loop, and IPG chronology."""
        model = DataModel()
        # Single-item with file_names=None and with untagged Impedance dict
        single_no_fn = model._merge_json_list(
            [{"SessionDate": "2025-03-01T10:00:00Z"}], file_names=None
        )
        self.assertEqual(single_no_fn["SessionDate"], "2025-03-01T10:00:00Z")

        single_with_fn = model._merge_json_list(
            [
                {
                    "SessionDate": "2025-03-01T10:00:00Z",
                    "Impedance": [{"ImpedanceStatus": "OK"}],
                }
            ],
            file_names=["only.json"],
        )
        self.assertEqual(
            single_with_fn["Impedance"][0]["_source_files"], ["only.json"]
        )

        # Multi-item merge with:
        # - non-dict item in json_list ("not_a_dict")
        # - pre-existing _session_therapy_by_id colliding with raw_0:f0.json
        # - non-dict values in _session_therapy_by_id & _session_groups_by_id
        # - _source_session_ids=[""] triggering empty valid_cur branch
        # - malformed nested LFPTrendLogs / EventLogs / BrainSenseLfp items
        # - 3 visits on SN-100 (late, early, and empty SessionDate) + 1 visit
        #   with empty dev_key ("||") + 1 visit on SN-200
        d0 = {
            "SessionDate": "2025-03-10T10:00:00Z",
            "_session_therapy_by_id": {
                "raw_0:f0.json": {"Stimulation": {}, "Groups": {}},
                "bad_th": "invalid",
            },
            "_session_groups_by_id": {
                "raw_0:f0.json": {"SessionDate": "2025-03-10", "Groups": []},
                "bad_gr": "invalid",
            },
            "PatientInformation": {
                "Initial": {"PatientFirstName": "Unknown"},
                "Final": {"PatientFirstName": "Unknown"},
            },
            "DeviceInformation": {
                "Final": {
                    "Neurostimulator": "Percept PC",
                    "NeurostimulatorModel": "B35200",
                    "NeurostimulatorSerialNumber": "SN-100",
                    "OverdischargeCount": "not_a_float",
                }
            },
            "BatteryInformation": {
                "BatteryPercentage": "Unknown",
                "EstimatedBatteryLifeMonths": "Unknown",
                "BatteryVoltage": "bad_volt",
                "ERIDate": "2029-01-01",
                "BatteryStatus": "Unknown",
            },
            "DiagnosticData": {
                "LFPTrendLogs": {
                    "Left": "bad_hemi",
                    "Right": {
                        "2025-03-10": [
                            "bad_entry",
                            {
                                "DateTime": "2025-03-10T10:00:00Z",
                                "LFP": 10.0,
                                "_source_session_ids": [""],
                            },
                            {"DateTime": "", "LFP": 11.0},
                        ],
                        "2025-03-11": "not_a_list",
                    },
                },
                "LfpFrequencySnapshotEvents": [
                    "bad_snap",
                    {"DateTime": "2025-03-10T10:05:00Z"},
                ],
                "EventLogs": [
                    "bad_ev",
                    {"DateTime": "2025-03-10T10:05:00Z"},
                ],
            },
            "BrainSenseLfp": [
                "bad_rec",
                {"Channel": "ZERO_TWO_LEFT"},
                {
                    "FirstPacketDateTime": "2025-03-10T10:00:00Z",
                    "Channel": "ZERO_TWO_LEFT",
                },
            ],
        }
        # d1: earlier date on SAME serial SN-100 + whitespace SessionDate test
        d1 = {
            "SessionDate": "2025-03-01T08:00:00Z",
            "AbnormalEnd": True,
            "FullyReadForSession": False,
            "ReadAllStatus": "PARTIAL",
            "ProgrammerTimezone": "UTC+01:00",
            "PatientInformation": {
                "Initial": {"PatientFirstName": "Jane"},
                "Final": {"PatientFirstName": "Jane"},
            },
            "DeviceInformation": {
                "Final": {
                    "Neurostimulator": "Percept PC",
                    "NeurostimulatorModel": "B35200",
                    "NeurostimulatorSerialNumber": "SN-100",
                    "NeurostimulatorLocation": "Unknown",
                }
            },
            "BatteryInformation": {
                "BatteryPercentage": 85,
                "EstimatedBatteryLifeMonths": 36,
                "BatteryVoltage": 3.0,
                "BatteryStatus": "OK",
            },
            "DiagnosticData": {
                "LFPTrendLogs": {
                    "BadHemi": "not_a_dict",
                    "NewHemi": {
                        "2025-03-01": [{"DateTime": "2025-03-01T08:00"}]
                    },
                    "Right": {
                        "2025-03-10": [
                            "bad_cand",
                            # Offset-naive & invalid DateTimes + duplicate dt
                            {"DateTime": "2025-03-10T10:00:00Z", "LFP": 10.0},
                            {"DateTime": "2025-03-10T10:00:00Z", "LFP": 10.0},
                            {"DateTime": "2025-03-10T11:00:00", "LFP": 12.0},
                            {"DateTime": "invalid-dt", "LFP": 13.0},
                            {"DateTime": "", "LFP": 14.0},
                        ],
                        "2025-03-11": "bad_entries_list",
                    },
                },
                "LfpFrequencySnapshotEvents": [
                    "bad_snap",
                    {"DateTime": None},
                    {"DateTime": "2025-03-10T10:05:00Z"},
                    {"DateTime": "2025-03-10T10:06:00Z"},
                ],
                "EventLogs": [
                    "bad_ev",
                    {"DateTime": None},
                    {"DateTime": "2025-03-10T10:05:00Z"},
                    {"DateTime": "2025-03-10T10:07:00Z"},
                ],
            },
            "BrainSenseLfp": [
                "bad_other_rec",
                {"Channel": "NO_DT"},
                {
                    "FirstPacketDateTime": "2025-03-10T10:00:00Z",
                    "Channel": "ZERO_TWO_LEFT",
                },
                {
                    "FirstPacketDateTime": "2025-03-10T12:00:00Z",
                    "Channel": "ZERO_TWO_LEFT",
                },
                {
                    "FirstPacketDateTime": "2025-03-10T12:00:00Z",
                    "Channel": "ZERO_TWO_LEFT",
                },
            ],
        }
        # d2: whitespace SessionDate, empty dev_key ("||"), non-dict/non-list
        # DiagnosticData fields, and empty base PatientInformation merge check
        d2 = {
            "SessionDate": "   ",
            "DeviceInformation": {"Final": {"CustomNote": "none"}},
            "DiagnosticData": {
                "LFPTrendLogs": "not_a_dict",
                "LfpFrequencySnapshotEvents": "not_a_list",
                "EventLogs": "not_a_list",
            },
        }
        # d3: same SN-100 with NO SessionDate, plus d4 with SN-200
        d3 = {
            "DeviceInformation": {
                "Final": {
                    "Neurostimulator": "Percept PC",
                    "NeurostimulatorModel": "B35200",
                    "NeurostimulatorSerialNumber": "SN-100",
                }
            },
        }
        d4 = {
            "SessionDate": "2025-04-01T09:00:00Z",
            "DeviceInformation": {
                "Final": {
                    "Neurostimulator": "Percept RC",
                    "NeurostimulatorModel": "B35300R",
                    "NeurostimulatorSerialNumber": "SN-200",
                }
            },
            "BatteryInformation": {"BatteryPercentage": 98},
        }

        merged = model._merge_json_list(
            [d0, "not_a_dict", d1, d2, d3, d4],
            file_names=[
                "f0.json",
                "bad.json",
                "f1.json",
                "f2.json",
                "f3.json",
                "f4.json",
            ],
        )
        self.assertTrue(merged["AbnormalEnd"])
        self.assertFalse(merged["FullyReadForSession"])
        self.assertEqual(merged["ReadAllStatus"], "PARTIAL")
        self.assertEqual(len(merged["_device_history"]), 2)
        self.assertEqual(
            merged["DeviceInformation"]["Final"]["NeurostimulatorSerialNumber"],
            "SN-200",
        )

        # Also test PatientInformation copy when base has no PatientInformation
        merged_pat = model._merge_json_list(
            [
                {"SessionDate": "2025-01-01T00:00:00Z"},
                {
                    "SessionDate": "2025-01-02T00:00:00Z",
                    "PatientInformation": {
                        "Final": {"PatientFirstName": "Alex"}
                    },
                },
            ],
            file_names=["p0.json", "p1.json"],
        )
        self.assertEqual(
            merged_pat["PatientInformation"]["Final"]["PatientFirstName"],
            "Alex",
        )

        # Also test duplicate BrainSenseLfp record where other already carries
        # identical _source_files and _source_session_ids
        dup_rec = {
            "FirstPacketDateTime": "2025-05-01T00:00:00Z",
            "Channel": "ZERO_TWO_LEFT",
        }
        merged_dup = model._merge_json_list(
            [
                {"BrainSenseLfp": [dict(dup_rec)]},
                {"BrainSenseLfp": [dict(dup_rec), dict(dup_rec)]},
            ],
            file_names=["dup.json", "dup.json"],
        )
        self.assertEqual(len(merged_dup["BrainSenseLfp"]), 1)

    def test_modality_file_summary_and_clinical_sidebar_summary_edges(
        self,
    ) -> None:
        """Cover modality summary fallbacks and clinical sidebar edges."""
        model = DataModel()
        # 4 files with non-(list,dict) Impedance, malformed LFPTrendLogs, and
        # merged_val list fallback
        raw_docs = [
            {
                "Impedance": 123,
                "DiagnosticData": {
                    "LFPTrendLogs": {
                        "Left": "bad_hemi",
                        "Right": {"2025-01-01": []},
                    }
                },
                "BrainSenseLfp": [{"FirstPacketDateTime": "2025-01-01"}],
            }
            for _ in range(4)
        ]
        fnames = ["v1.json", "v2.json", "v3.json", "v4.json"]

        # Case 1: merged LFPTrendLogs is a non-empty list
        model._json_data = {
            "DiagnosticData": {"LFPTrendLogs": [{"DateTime": "2025-01-01"}]},
            "BrainSenseLfp": [{"FirstPacketDateTime": "2025-01-01"}],
        }
        summary_a = {
            r["Modality"]: r
            for r in model._compute_modality_file_summary(raw_docs, fnames)
        }
        self.assertIn("+1 more", summary_a["BrainSense LFP"]["Source Files"])
        self.assertEqual(
            summary_a["LFP Timeline"]["Merged Records"], "1 item(s)"
        )

        # Case 2: merged LFPTrendLogs is an empty list (False branch of 1591)
        model._json_data = {"DiagnosticData": {"LFPTrendLogs": []}}
        summary_b = {
            r["Modality"]: r
            for r in model._compute_modality_file_summary(
                raw_docs[:2], fnames[:2]
            )
        }
        self.assertEqual(summary_b["LFP Timeline"]["Status"], "Missing")

        # Case 3: merged LFPTrendLogs is a dict with non-dict hemi & empty date
        model._json_data = {
            "DiagnosticData": {
                "LFPTrendLogs": {
                    "Left": "bad_hemi",
                    "Right": {"2025-01-01": []},
                }
            }
        }
        summary_c = {
            r["Modality"]: r
            for r in model._compute_modality_file_summary(
                raw_docs[:2], fnames[:2]
            )
        }
        self.assertEqual(summary_c["LFP Timeline"]["Merged Records"], "0")
        summary_empty = model._compute_modality_file_summary([], [])
        self.assertEqual(summary_empty[0]["total_files"], 1)
        self.assertEqual(summary_empty[0]["Files"], "0 / 1")

        # get_device_info with LeadConfiguration.Final as a single dict
        # and custom non-Left/Right hemisphere
        model._json_data = {
            "DeviceInformation": {"Final": {"Neurostimulator": "Percept PC"}},
            "BatteryInformation": {"BatteryPercentage": 90},
            "LeadConfiguration": {
                "Final": {
                    "Hemisphere": "HemisphereLocationDef.Center",
                    "Model": "LeadModelDef.LEAD_B33005",
                    "LeadLocation": "STN",
                    "ElectrodeNumber": "0-3",
                }
            },
        }
        model.get_device_info()
        self.assertIn("Center", model.lead_config_info)

        # _format_diagnosis_label & _format_electrode_circuit_clean
        self.assertEqual(
            DataModel._format_diagnosis_label(
                "DbsDiagnosisDef.EssentialTremor"
            ),
            "Essential Tremor",
        )
        self.assertEqual(
            DataModel._format_electrode_circuit_clean(
                [
                    "not_a_dict",
                    {
                        "Electrode": "ElectrodeDef.Sensight_1",
                        "ElectrodeStateResult": "NEGATIVE",
                    },
                    {
                        "Electrode": "ElectrodeDef.Sensight_2A",
                        "ElectrodeStateResult": "POSITIVE",
                    },
                    {
                        "Electrode": "",
                        "ElectrodeStateResult": "POSITIVE",
                    },
                ]
            ),
            "1⁻ → 2a⁺",
        )

        # get_clinical_sidebar_summary:
        # 1) Invalid date strings ("abcd-ef-gh") triggering ValueError excepts
        model._json_data = {
            "SessionDate": "2025-06-01T10:00:00Z",
            "Groups": {
                "Initial": "not_a_list",
                "Final": [
                    "not_a_dict",
                    {
                        "GroupId": "GroupIdDef.GROUP_A",
                        "ActiveGroup": True,
                        "ProgramSettings": {
                            "SensingChannel": [
                                "not_a_dict",
                                {"HemisphereLocation": "UNKNOWN_HEMI"},
                            ]
                        },
                    },
                ],
            },
            "Impedance": [
                {
                    "ImpedanceStatus": "OK",
                    "Hemisphere": [
                        "not_a_dict",
                        {
                            "Hemisphere": "HemisphereLocationDef.Left",
                            "SessionImpedance": {
                                "Monopolar": [
                                    "not_a_dict",
                                    {"ResultValue": "not_numeric"},
                                ]
                            },
                        },
                    ],
                }
            ],
        }
        model._patient_info = {"Birthday": "abcd-ef-gh"}
        model._dev_info = {
            "Implant Date": "abcd-ef-gh",
            "Overdischarge Count": "bad_int",
        }
        model._akku_info = {
            "Battery Percentage": "bad_pct",
            "Estimated Battery Life Months": "bad_mos",
            "Battery Voltage": "bad_volt",
        }
        model._lead_config_info = {
            "BadLead": "not_a_dict",
            "Left": {
                "Model": "LeadModelDef.LEAD_CUSTOM999",
                "Lead Location": "STN",
            },
            "Right": {
                "Model": "Unknown",
                "Lead Location": "GPi",
            },
        }
        clin_1 = model.get_clinical_sidebar_summary()
        self.assertEqual(clin_1["patient"]["age"], "")
        self.assertIsNone(clin_1["hardware"]["impedance"]["min_mono_ohm"])

        # 2) Valid young age (<1 yr -> skipped) & future implant date (diff < 0)
        #    and >=2 loaded files with empty session dates (`1940-1944`)
        model._json_data = {}
        model._loaded_file_names = ["a.json", "b.json"]
        model._patient_info = {"Birthday": "2099-01-01"}
        model._dev_info = {"Implant Date": "2099-01-01"}
        clin_2 = model.get_clinical_sidebar_summary()
        self.assertEqual(clin_2["patient"]["age"], "")
        self.assertEqual(clin_2["patient"]["implant_duration"], "")
        self.assertEqual(clin_2["patient"]["visit_span"], "2 Files")

    def test_dates_thresholds_group_history_and_badges(self) -> None:
        """Cover LFP dates, event logs, thresholds, group history, & badges."""
        model = DataModel()
        model._json_data = {}
        with self.assertRaises(ValueError):
            model.get_lfp_log_dates()

        model._json_data = {"DiagnosticData": {"LFPTrendLogs": ["bad_list"]}}
        with self.assertRaises(ValueError):
            model.get_lfp_log_dates()

        model._json_data = {
            "DiagnosticData": {
                "LFPTrendLogs": {
                    "Left": "not_a_dict",
                    "Right": {
                        "2025-02-01": [{"DateTime": "2025-02-01T00:00:00Z"}]
                    },
                }
            }
        }
        self.assertEqual(model.get_lfp_log_dates(), ["2025-02-01"])
        model.update_selected_lfp_dates([])
        self.assertEqual(model._selected_lfp_log_dates, [])

        # get_event_log_dates: non-dict snapshot events & empty _source_files
        model._json_data = {
            "DiagnosticData": {
                "LfpFrequencySnapshotEvents": [
                    {
                        "DateTime": "2025-02-01T01:00:00Z",
                        "EventID": 1,
                        "EventName": "Medication",
                        "LfpFrequencySnapshotEvents": ["not_a_dict"],
                        "_source_files": ["visit1.json"],
                    },
                    {
                        "DateTime": "2025-02-01T02:00:00Z",
                        "EventID": 2,
                        "EventName": "Symptom",
                        "LfpFrequencySnapshotEvents": {},
                        "_source_files": [],
                    },
                ]
            }
        }
        evs = model.get_event_log_dates(
            snapshot_only=False, filter_by_selected_dates=False
        )
        self.assertEqual(len(evs), 2)
        self.assertIsNone(evs[1]["Source File"])

        # Also exercise list where NO item has _source_files
        model._json_data = {
            "DiagnosticData": {
                "LfpFrequencySnapshotEvents": [
                    {
                        "DateTime": "2025-02-01T03:00:00Z",
                        "EventID": 3,
                        "EventName": "Mark",
                    }
                ]
            }
        }
        evs_no_src = model.get_event_log_dates(
            snapshot_only=False, filter_by_selected_dates=False
        )
        self.assertNotIn("Source File", evs_no_src[0])

        # get_lfp_threshold_in_active_group with None thresholds
        model._json_data = {
            "GroupHistory": [
                {
                    "SessionDate": "2025-02-01T00:00:00Z",
                    "Groups": [
                        {
                            "ActiveGroup": True,
                            "ProgramSettings": {
                                "SensingChannel": [
                                    {
                                        "AdaptiveTherapyStatus": "ENABLED",
                                        "UpperLfpThreshold": None,
                                        "LowerLfpThreshold": None,
                                    }
                                ]
                            },
                        }
                    ],
                }
            ],
            "Groups": {
                "Final": [
                    {"ActiveGroup": False},
                    {
                        "ActiveGroup": True,
                        "ProgramSettings": {
                            "SensingChannel": [
                                {
                                    "AdaptiveTherapyStatus": "ENABLED",
                                    "UpperLfpThreshold": None,
                                    "LowerLfpThreshold": None,
                                }
                            ]
                        },
                    },
                ]
            },
        }
        self.assertEqual(model.get_lfp_threshold_in_active_group(), [])

        # get_group_history: empty, non-dict session/group, UserDict, empty p0
        model._json_data = {"GroupHistory": []}
        self.assertTrue(model.get_group_history().empty)

        user_sc = UserDict({"AdaptiveTherapyStatus": "DISABLED"})
        model._json_data = {
            "GroupHistory": [
                "not_a_dict",
                {
                    "SessionDate": "2025-02-01T10:00:00Z",
                    "Groups": [
                        "not_a_dict",
                        {
                            "GroupId": "GroupIdDef.GROUP_A",
                            "ActiveGroup": False,
                            "ProgramSettings": {
                                "SensingChannel": [
                                    {
                                        "SensingSetup": {
                                            "ChannelSignalResult": {
                                                "SignalFrequencies": [
                                                    10.0,
                                                    20.0,
                                                ]
                                            }
                                        }
                                    }
                                ]
                            },
                        },
                        {
                            "GroupId": "GroupIdDef.GROUP_B",
                            "ActiveGroup": True,
                            "ProgramSettings": {
                                "LeftHemisphere": {"Programs": [{}]},
                                "SensingChannel": [
                                    user_sc,
                                    {
                                        "HemisphereLocation": (
                                            "HemisphereLocationDef.Left"
                                        ),
                                        "Channel": (
                                            "SensingElectrodeConfigDef."
                                            "ZERO_TWO_LEFT"
                                        ),
                                        "SuspendAmplitudeInMilliAmps": 1.8,
                                        "UpperLfpThreshold": None,
                                        "LowerLfpThreshold": None,
                                    },
                                ],
                            },
                        },
                    ],
                },
            ]
        }
        gh_df = model.get_group_history()
        self.assertEqual(len(gh_df), 1)
        self.assertIn("1.8 mA", gh_df.iloc[0]["Stim Parameters"])

        # merge_integrity_badges with all blank/null entries
        self.assertEqual(
            model.merge_integrity_badges([None, float("nan"), "   "]),
            "100% Complete",
        )

    def test_dsp_wrappers_therapy_snapshot_survey_and_triage(self) -> None:
        """Cover stim removal, burst wrapper, therapy formatting, and triage."""
        model = DataModel()
        fs = 250
        sig = (5.0 * np.sin(2 * np.pi * 20.0 * (np.arange(500) / fs))).tolist()
        td_raw = [
            {
                "FirstPacketDateTime": "2025-02-01T10:00:00Z",
                "Channel": "ZERO_TWO_LEFT",
                "SampleRateInHz": fs,
                "TimeDomainData": sig,
            }
        ]
        df_no_dbs = model._build_timedomain_records_df(
            td_raw, include_dbs_settings=False
        )
        self.assertNotIn("DBS Settings", df_no_dbs.columns)

        # apply_stim_artifact_removal branches
        td_pipe = [
            {
                "key": "rec0",
                "ZERO_TWO_LEFT": {
                    "TimeDomainData": np.array(sig, dtype=float),
                    "SampleRateInHz": fs,
                    "Time": np.arange(500) / fs,
                },
            }
        ]
        with patch(
            "model.DataProcessor.apply_stim_artifact_removal",
            side_effect=lambda data, params: {
                "timedomain_data": data,
                "params": params,
            },
        ):
            # 1) Explicit candidate_rates_hz skips Groups lookup
            r1 = model.apply_stim_artifact_removal(
                td_pipe, {"candidate_rates_hz": [130.0]}
            )
            self.assertEqual(r1["params"]["candidate_rates_hz"], [130.0])

            # 2) Groups is not a dict
            model._json_data = {"Groups": "not_a_dict"}
            r2 = model.apply_stim_artifact_removal(td_pipe, {})
            self.assertNotIn("candidate_rates_hz", r2["params"])

            # 3) Groups: non-list phase, non-dict settings, bad RateInHertz
            model._json_data = {
                "Groups": {
                    "Initial": "not_a_list",
                    "Final": [
                        {
                            "ActiveGroup": True,
                            "ProgramSettings": "not_a_dict",
                        },
                        {
                            "ActiveGroup": True,
                            "ProgramSettings": {"RateInHertz": None},
                        },
                        {
                            "ActiveGroup": True,
                            "ProgramSettings": {"RateInHertz": "not_a_float"},
                        },
                    ],
                }
            }
            r3 = model.apply_stim_artifact_removal(td_pipe, {})
            self.assertNotIn("candidate_rates_hz", r3["params"])

        # get_brainsense_beta_burst_data with params=None
        with patch(
            "model.DataProcessor.prepare_brainsense_beta_burst_and_trends",
            return_value=[{"ok": True}],
        ):
            burst_res = model.get_brainsense_beta_burst_data(
                td_pipe, params=None
            )
            self.assertEqual(burst_res, [{"ok": True}])

        # format_therapy_snapshot NaN/Inf, session maps, non-dict Groups, and
        # empty json_data with snapshot_confirmed_on=True
        model._json_data = {}
        self.assertEqual(
            model.format_therapy_snapshot(
                {
                    "Left": {
                        "RateInHz": "nan",
                        "AmplitudeInMilliAmps": 2.0,
                    },
                    "Right": {"AmplitudeInMilliAmps": "nan"},
                    "_observed_max_ma": "nan",
                },
                modality="BrainSenseTimeDomain",
            ),
            "STIM-ON",
        )

        model._json_data = {
            "Stimulation": {"InitialStimStatus": "ON"},
            "Groups": "not_a_dict",
            "_session_therapy_by_id": {"sid_bad": "not_a_dict"},
            "_session_therapy_by_file": {"file_bad.json": "not_a_dict"},
        }
        # Natural loop completion without break (`3647->3656`, `3662->3671`)
        self.assertEqual(
            model.format_therapy_snapshot(
                None,
                modality="BrainSenseTimeDomain",
                source_session_ids=["", "missing_sid"],
                source_files=["", "missing.json"],
            ),
            "STIM-ON",
        )
        # Matching non-dict entries hitting break
        self.assertEqual(
            model.format_therapy_snapshot(
                None,
                modality="BrainSenseTimeDomain",
                source_session_ids=["sid_bad"],
                source_files=["file_bad.json"],
            ),
            "STIM-ON",
        )

        model._json_data = {
            "Stimulation": {"InitialStimStatus": "ON"},
            "Groups": {"Initial": "not_a_list"},
        }
        self.assertEqual(
            model.format_therapy_snapshot(
                None, modality="BrainSenseTimeDomain"
            ),
            "STIM-ON",
        )

        # get_lfp_montage_timedomain_records with single-token channel (no "-")
        model._json_data = {
            "LfpMontageTimeDomain": [
                {
                    "FirstPacketDateTime": "2025-02-01T10:00:00Z",
                    "Channel": "CUSTOM",
                    "SampleRateInHz": 250,
                    "TimeDomainData": [1.0, 2.0, 3.0, 4.0],
                }
            ]
        }
        survey_df = model.get_lfp_montage_timedomain_records()
        self.assertEqual(survey_df.iloc[0]["Channel"], "CUSTOM")

        # get_clinical_triage_alerts edge branches:
        # Bipolar short/open, non-dict hemisphere/item, non-numeric ResultValue,
        # short-only vs open-only, battery warning vs ERI date
        model._clinical_sidebar_summary = {
            "hardware": {
                "battery_pct": 12.0,
                "battery_months": None,
                "battery_status": "OK",
                "eri_date": "",
                "ipg_location": "Right Chest",
            },
            "therapy": {},
        }
        model._json_data = {
            "Impedance": [
                {
                    "Hemisphere": [
                        "not_a_dict",
                        {"Hemisphere": "Center"},
                        {
                            "Hemisphere": "HemisphereLocationDef.Left",
                            "SessionImpedance": {
                                "Monopolar": [
                                    "not_a_dict",
                                    {"ResultValue": None},
                                ],
                                "Bipolar": [
                                    {
                                        "Electrode1": "Sensight_0",
                                        "Electrode2": "Sensight_1",
                                        "ResultValue": 120,
                                    }
                                ],
                            },
                        },
                    ]
                }
            ]
        }
        triage_short = model.get_clinical_triage_alerts()
        self.assertTrue(
            any(a["severity"] == "warning" for a in triage_short["alerts"])
        )

        # Open-only Bipolar (>4000) + ERI battery with eri_date & no pct/months
        model._clinical_sidebar_summary = {
            "hardware": {
                "battery_pct": None,
                "battery_months": None,
                "battery_status": "ERI",
                "eri_date": "2026-01-15",
                "ipg_location": "Right Chest",
            },
            "therapy": {},
        }
        model._json_data = {
            "Impedance": [
                {
                    "Hemisphere": [
                        {
                            "Hemisphere": "HemisphereLocationDef.Right",
                            "SessionImpedance": {
                                "Bipolar": [
                                    {
                                        "Electrode1": "Sensight_8",
                                        "Electrode2": "Sensight_9",
                                        "ResultValue": 5200,
                                    }
                                ]
                            },
                        }
                    ]
                }
            ]
        }
        triage_open = model.get_clinical_triage_alerts()
        batt_alerts = [
            a for a in triage_open["alerts"] if a["category"] == "battery"
        ]
        self.assertEqual(len(batt_alerts), 1)
        self.assertIn("ERI: 2026-01-15", batt_alerts[0]["detail"])


class TestControllerBranchSaturation(unittest.TestCase):
    """Branch saturation tests for `DataController` in `controller.py`."""

    def setUp(self) -> None:
        st.session_state.clear()

    def tearDown(self) -> None:
        st.session_state.clear()

    def test_helpers_fragments_boundaries_and_target_band(self) -> None:
        """Cover kwarg introspection, fragment guards, boundary, and band."""
        self.assertFalse(_callable_accepts_kwarg(42, "any_kw"))

        model = DataModel()
        view_stub = _NonUnittestViewStub()
        ctrl = DataController(model, view_stub, isolate_errors=None)
        self.assertIsInstance(ctrl._should_isolate_errors(), bool)

        # _can_use_panel_fragment branches
        with patch.object(st, "fragment", None):
            self.assertFalse(ctrl._can_use_panel_fragment())

        with patch.object(
            controller_mod,
            "has_active_streamlit_script_ctx",
            return_value=True,
        ):
            ctrl_mock_view = DataController(model, MagicMock())
            self.assertFalse(ctrl_mock_view._can_use_panel_fragment())

            stub = view_stub
            stub._use_legacy_mocked_tabs = lambda: True
            self.assertFalse(ctrl._can_use_panel_fragment())
            del stub._use_legacy_mocked_tabs  # type: ignore[attr-defined]
            self.assertTrue(ctrl._can_use_panel_fragment())

        # _run_panel_fragment without fragment_report_capture_scope
        invoked: list[bool] = []
        ctrl._run_panel_fragment("custom_slug", lambda: invoked.append(True))
        self.assertEqual(invoked, [True])

        # _isolated_panel_boundary re-raising when isolate_errors=False
        ctrl_strict = DataController(model, view_stub, isolate_errors=False)
        with self.assertRaises(ValueError):
            with ctrl_strict._isolated_panel_boundary("TestPanel"):
                raise ValueError("strict failure")

        # _resolve_active_target_band branches
        store = SessionStateStore(st.session_state)
        st.session_state["Stream_beta_burst_target_band_preset"] = "Beta"

        # 1) burst_params with len != 2 + view raises ValueError + mcr tuple
        view_stub.extract_single_channel_burst_params = MagicMock(
            side_effect=ValueError("bad preset")
        )
        band_mcr = ctrl._resolve_active_target_band(
            "Stream",
            store,
            active_mcr_params={"freq_band": (14.0, 26.0)},
            burst_params={"target_band": [13.0]},
        )
        self.assertEqual(band_mcr, (14.0, 26.0))

        # 2) invalid target_band + invalid mcr freq_band -> default spec
        view_stub.extract_single_channel_burst_params = MagicMock(
            return_value={"target_band": "invalid"}
        )
        band_default = ctrl._resolve_active_target_band(
            "Stream",
            store,
            active_mcr_params={"freq_band": "invalid"},
        )
        self.assertEqual(len(band_default), 2)

    def test_subpanel_slug_anchor_channel_resolution_and_builders(self) -> None:
        """Cover static slug/channel helpers and active channel slicing."""
        self.assertEqual(
            DataController._resolve_subpanel_slug(
                "Patient Event Frequency Snapshot Spectrum"
            ),
            "event-psd",
        )
        self.assertEqual(
            DataController._resolve_subpanel_slug("Custom Beta Panel!"),
            "custom-beta-panel",
        )
        self.assertEqual(DataController._resolve_subpanel_slug("!!!"), "sub")

        model = DataModel()
        view_no_anc = _NonUnittestViewStub()
        ctrl = DataController(model, view_no_anc, isolate_errors=False)
        ctrl._emit_subpanel_anchor("Stream", "spec", "k", "Lbl")
        self.assertEqual(ctrl._rendered_subanchors, {})

        view_no_anc.display_subpanel_anchor = lambda d, s: ""
        ctrl._emit_subpanel_anchor("Stream", "spec", "k", "Lbl")
        self.assertEqual(ctrl._rendered_subanchors, {})

        # _flatten_pipeline_channels with non-dict entry
        flat = DataController._flatten_pipeline_channels(
            [
                "not_a_dict",  # type: ignore[list-item]
                {
                    "key": "r0",
                    "CH0": {"RecLabel": "R0"},
                    "CH1": {"RecLabel": "R1"},
                    "CH2": {"RecLabel": "R2"},
                },
            ]
        )
        self.assertEqual(len(flat), 3)

        # _resolve_active_subpanel_channel branches
        ctrl_mock = DataController(model, MagicMock())
        self.assertIsNone(
            ctrl_mock._resolve_active_subpanel_channel(
                [{"key": "r0", "CH0": {}, "CH1": {}, "CH2": {}}], "kpref"
            )
        )
        # Missing peek_active_channel_idx
        self.assertIsNone(
            ctrl._resolve_active_subpanel_channel(
                [{"key": "r0", "CH0": {}, "CH1": {}, "CH2": {}}], "kpref"
            )
        )
        # peek_active_channel_idx returning bool (rejected as non-index)
        view_no_anc.peek_active_channel_idx = lambda p, n: True
        self.assertIsNone(
            ctrl._resolve_active_subpanel_channel(
                [{"key": "r0", "CH0": {}, "CH1": {}, "CH2": {}}], "kpref"
            )
        )

        # _build_single_channel_list_result with empty act_items
        built = DataController._build_single_channel_list_result(flat, 0, [])
        self.assertTrue(built[0]["_empty_active"])
        self.assertTrue(built[1]["_lazy_stub"])

        # _filter_pipeline_channels with empty selected_channels
        raw_pipe = [{"key": "r0", "CH0": {"x": 1}}]
        self.assertIs(
            DataController._filter_pipeline_channels(raw_pipe, []), raw_pipe
        )

        # _sync_streaming_fragment_export_state when _export_context is None
        ctrl._export_context = None  # type: ignore[assignment]
        ctrl._sync_streaming_fragment_export_state("Stream", {}, {})
        self.assertIn("streaming", ctrl._export_context)

    def test_streaming_subpanels_tf_fooof_cfc_and_mcr(self) -> None:
        """Cover TF, FOOOF/Burst fragment cache/rerun, CFC invalid, and MCR."""
        model = MagicMock()
        view = _NonUnittestViewStub()
        ctrl = DataController(model, view, isolate_errors=False)
        store = SessionStateStore(st.session_state)
        pipe = [
            {
                "key": "r0",
                "CH0": {
                    "TimeDomainData": np.ones(64),
                    "SampleRateInHz": 250,
                },
            }
        ]
        precomp: dict = {}
        sub_state: dict = {
            "active_mcr_params": None,
            "active_spectrogram_params": None,
            "active_scalogram_params": None,
            "active_burst_params": None,
            "active_pac2d_params": None,
            "active_cfc_params": None,
        }

        # 1) _render_tf_subpanel_fragment where getter lacks target_band
        model.get_brainsense_spectrogram_data = lambda data: [
            {"spec": len(data)}
        ]
        view.display_spectrogram_settings = lambda k: {"colorscale": "Viridis"}
        view.display_brainsense_time_frequency_map = lambda *a, **kw: None
        ctrl._render_tf_subpanel_fragment(
            is_scalogram=False,
            display_name="Stream",
            pipeline_data=pipe,
            store=store,
            active_fooof_data=None,
            burst_params_pre=None,
            active_bandpass_params=None,
            precomp_mod=precomp,
            subpanel_state=sub_state,
        )
        self.assertEqual(precomp["spectrogram_plot_data"], [{"spec": 1}])

        # 2) _render_fooof_burst_subpanel_fragment:
        #    (a) cold compute (params_unchanged=False)
        view.display_beta_burst_settings = lambda k, **kw: {"p": 1}
        view.display_beta_burst_and_fooof_trends = lambda d, key_prefix="": None
        model.get_brainsense_beta_burst_data.return_value = [{"burst": 1}]
        ctrl._render_fooof_burst_subpanel_fragment(
            info="Beta Burst & FOOOF Peak Trends",
            display_name="Stream",
            pipeline_data=pipe,
            active_fooof_data=None,
            burst_params_pre=None,
            precomp_mod=precomp,
            subpanel_state=sub_state,
            has_tf_consumer=False,
        )
        self.assertEqual(precomp["beta_burst_data"], [{"burst": 1}])

        #    (b) warm fragment rerun with unchanged params (banner is None!)
        with patch.object(
            controller_mod,
            "is_active_streamlit_fragment_rerun",
            return_value=True,
        ):
            ctrl._render_fooof_burst_subpanel_fragment(
                info="Beta Burst & FOOOF Peak Trends",
                display_name="Stream",
                pipeline_data=pipe,
                active_fooof_data=[{"burst": 1}],
                burst_params_pre={"p": 1},
                precomp_mod=precomp,
                subpanel_state=sub_state,
                has_tf_consumer=True,
            )

            #    (c) warm fragment rerun with CHANGED params -> st.rerun()
            view.display_beta_burst_settings = lambda k, **kw: {"p": 2}
            with patch.object(st, "rerun") as mock_rerun:
                ctrl._render_fooof_burst_subpanel_fragment(
                    info="Beta Burst & FOOOF Peak Trends",
                    display_name="Stream",
                    pipeline_data=pipe,
                    active_fooof_data=[{"burst": 1}],
                    burst_params_pre={"p": 1},
                    precomp_mod=precomp,
                    subpanel_state=sub_state,
                    has_tf_consumer=True,
                )
                mock_rerun.assert_called_once()

        # 3) _render_cfc1d_subpanel_fragment with valid=False
        view.display_cfc_settings = lambda k: {"valid": False}
        ctrl._render_cfc1d_subpanel_fragment(
            display_name="Stream",
            pipeline_data=pipe,
            precomp_mod=precomp,
            subpanel_state=sub_state,
        )
        self.assertEqual(sub_state["active_cfc_params"], {"valid": False})

        # 4) _render_streaming_subpanel: non-dict MCR return & unknown info
        view.display_monopolar_review_settings = lambda k: {}
        view.display_monopolar_review_ranking = lambda d, key_prefix="": None
        model.get_brainsense_monopolar_review_data.return_value = []
        ctrl._render_streaming_subpanel(
            info="Monopolar Review & Lead Map",
            display_name="Stream",
            pipeline_data=pipe,
            store=store,
            active_fooof_data=None,
            burst_params_pre=None,
            active_bandpass_params=None,
            precomp_mod=precomp,
            subpanel_state=sub_state,
        )
        self.assertEqual(precomp["mcr_data"], [])

        ctrl._render_streaming_subpanel(
            info="Unrecognized Subpanel",
            display_name="Stream",
            pipeline_data=pipe,
            store=store,
            active_fooof_data=None,
            burst_params_pre=None,
            active_bandpass_params=None,
            precomp_mod=precomp,
            subpanel_state=sub_state,
        )

    def test_handle_streaming_data_all_remaining_branches(self) -> None:
        """Cover channel selection, interval crop, warm PARRM, and burst."""
        model = MagicMock()
        view = _NonUnittestViewStub()
        ctrl = DataController(model, view, isolate_errors=False)

        rec_df = pd.DataFrame([{"Date Time": "2025-01-01T10:00:00Z"}])
        td_sample = [
            {
                "key": "r0",
                "CH_A": {
                    "TimeDomainData": np.ones(64),
                    "SampleRateInHz": 250,
                },
                "CH_B": {
                    "TimeDomainData": np.ones(64),
                    "SampleRateInHz": 250,
                },
            }
        ]

        # Run 1: multiselect returns [] -> warning + early return
        # Also exercises prev_all_set={"CH_A"} and valid_ch=["CH_A", "CH_B"]
        # so added_channels=["CH_B"] is already in valid_ch!
        chan_key = "BrainSense Streaming_channel_selection"
        st.session_state[chan_key + "_all_set"] = {"CH_A"}
        st.session_state[chan_key] = ["CH_A", "CH_B"]
        model.get_data.return_value = td_sample
        with (
            patch.object(
                st,
                "columns",
                side_effect=lambda spec, **kw: [
                    contextlib.nullcontext()
                    for _ in range(spec if isinstance(spec, int) else len(spec))
                ],
            ),
            patch.object(st, "multiselect", return_value=[]),
            patch.object(st, "warning") as mock_warn,
        ):
            ctrl._handle_streaming_data("BrainSense Streaming", lambda: rec_df)
            mock_warn.assert_called_once()

        # Run 2: zero channels, 2-tuple interval (1.0, 5.0), crop -> None,
        # unknown denoising method, fixed-sig display_brainsense_streaming,
        # fragment rerun True, burst_params_pre dict fallback, no TF consumer,
        # and ctrl._export_context = None.
        model.get_data.return_value = [{"key": "r0"}]
        model.crop_timedomain_interval.return_value = None
        view.display_time_interval_selector = lambda name, data, inline=False: (
            1.0,
            5.0,
        )

        def _select_for_run2(title, opts, key, **kw):
            _ = (opts, key, kw)
            if "Denoising" in title:
                return ["UnknownDenoise"]
            # Clear _export_context after inspector run so line 1040 executes
            ctrl._export_context = None  # type: ignore[assignment]
            return ["Beta Burst & FOOOF Peak Trends"]

        def _fixed_streaming(
            data,
            raw_data=None,
            ecg_diagnostics=None,
            ecg_params=None,
            stim_diagnostics=None,
            stim_params=None,
            bandpass_params=None,
            key_prefix="",
        ):
            _ = (
                data,
                raw_data,
                ecg_diagnostics,
                ecg_params,
                stim_diagnostics,
                stim_params,
                bandpass_params,
                key_prefix,
            )

        view.display_data_selection = _select_for_run2
        view.display_brainsense_streaming = _fixed_streaming
        view.extract_single_channel_burst_params = (
            lambda pref, fallback_prefix="": {"target_band": (13.0, 30.0)}
        )
        view.display_beta_burst_settings = lambda k, **kw: {"p": 1}
        view.display_beta_burst_and_fooof_trends = lambda d, key_prefix="": None
        model.get_brainsense_beta_burst_data.return_value = [{"b": 1}]

        def _null_container(*args, **kwargs):
            _ = (args, kwargs)
            return contextlib.nullcontext()

        with (
            patch.object(
                st,
                "columns",
                side_effect=lambda spec, **kw: [
                    contextlib.nullcontext()
                    for _ in range(spec if isinstance(spec, int) else len(spec))
                ],
            ),
            patch.object(st, "container", side_effect=_null_container),
            patch.object(st, "caption"),
            patch.object(
                controller_mod,
                "is_active_streamlit_fragment_rerun",
                return_value=True,
            ),
        ):
            ctrl._handle_streaming_data("BrainSense Streaming", lambda: rec_df)
            self.assertIsInstance(ctrl._export_context, dict)

            # Run 3: 3-tuple interval with concatenate_gaps=True, fixed-sig
            # display_ecg_removal without left_ipg_pocket, warm stim cache,
            # and extract_single_channel_burst_params returning None then
            # raising ValueError.
            model.get_data.return_value = td_sample
            model.crop_timedomain_interval.return_value = td_sample
            model.apply_pats_ecg_removal.return_value = {
                "timedomain_data": td_sample,
                "diagnostics": {},
                "gate_summaries": {},
            }
            model.apply_stim_artifact_removal.return_value = {
                "timedomain_data": td_sample,
                "diagnostics": {"ok": True},
            }
            pre_pats = ctrl._read_pats_widget_state("BrainSense Streaming")
            pre_stim = ctrl._read_stim_artifact_widget_state(
                "BrainSense Streaming"
            )

            def _fixed_ecg_removal(
                name,
                diagnostics=None,
                gate_summaries=None,
                show_diagnostic_plots=False,
                show_clinical_decision=False,
            ):
                _ = (
                    name,
                    diagnostics,
                    gate_summaries,
                    show_diagnostic_plots,
                    show_clinical_decision,
                )
                return pre_pats

            view.display_ecg_removal = _fixed_ecg_removal
            view.display_ecg_clinical_decision = (
                lambda name, gate_summaries=None, diagnostics=None: None
            )

            def _fixed_stim_removal(name, diagnostics=None):
                _ = (name, diagnostics)
                return pre_stim

            view.display_stim_artifact_removal = _fixed_stim_removal
            view.display_time_interval_selector = (
                lambda name, data, inline=False: (0.0, 2.0, True)
            )
            view.display_data_selection = lambda title, opts, key, **kw: (
                [
                    "ECG Removal",
                    "Stimulation Artifact Removal",
                ]
                if "Denoising" in title
                else ["Beta Burst & FOOOF Peak Trends"]
            )
            view.extract_single_channel_burst_params = (
                lambda pref, fallback_prefix="": None
            )

            with patch.object(st, "multiselect", return_value=["CH_A", "CH_B"]):
                # First pass populates stim cache (`pre_stim == stim_params`)
                ctrl._handle_streaming_data(
                    "BrainSense Streaming", lambda: rec_df
                )
                # Second pass hits warm pre_stim_cache_key AND raises ValueError
                # in extract_single_channel_burst_params
                view.extract_single_channel_burst_params = MagicMock(
                    side_effect=ValueError("burst probe error")
                )
                view.display_time_interval_selector = (
                    lambda name, data, inline=False: None
                )
                # Re-seed warm stim cache for full interval signature
                ctrl._handle_streaming_data(
                    "BrainSense Streaming", lambda: rec_df
                )
                ctrl._handle_streaming_data(
                    "BrainSense Streaming", lambda: rec_df
                )

    def test_timeline_and_modality_dispatch_branches(self) -> None:
        """Cover empty LFP timeline, subpanels, and modality dispatch."""
        model = MagicMock()
        view = _NonUnittestViewStub()
        ctrl = DataController(model, view, isolate_errors=False)
        store = SessionStateStore(st.session_state)

        # 1) _handle_lfp_timeline_data: no thresholds, no rolling trend,
        # and empty timeline records
        model.get_lfp_threshold_in_active_group.return_value = []
        model.get_lfp_log_dates.return_value = ["2025-01-01"]
        model.get_event_log_dates.return_value = []
        model.is_snapshot_mode = False
        model.get_data.return_value = []
        view.display_date_filter = lambda dates, key, inline=False: dates
        view.display_lfp_subplots_toggle = lambda key="": False
        view.display_lfp_rolling_trend_toggle = lambda key="": False

        with (
            patch.object(
                st,
                "columns",
                side_effect=lambda spec, **kw: [
                    contextlib.nullcontext()
                    for _ in range(spec if isinstance(spec, int) else len(spec))
                ],
            ),
            patch.object(st, "markdown"),
            patch.object(st, "caption"),
            patch.object(st, "number_input", return_value=6.0),
            patch.object(st, "checkbox", return_value=True),
            patch.object(st, "warning") as mock_warn,
        ):
            ctrl._handle_lfp_timeline_data("LFP Timeline", ("fp",), store)
            mock_warn.assert_called_once()

        # 2) _render_timeline_subpanel branches
        lfp_precomp: dict = {}
        view.display_lfp_frequency = lambda data, key_prefix="": None

        # (a) Event Snapshot Spectrum where get_data returns []
        model.get_event_log_dates.return_value = [
            {"Date Time": "2025-01-01T00:00:00Z"}
        ]
        model.get_data.return_value = []
        ctrl._render_timeline_subpanel(
            info="Patient Event Frequency Snapshot Spectrum",
            display_name="LFP Timeline",
            plot_data_to_show=[],
            x_range=None,
            selected_events=None,
            lfp_precomp_entry=lfp_precomp,
        )
        self.assertNotIn("lfp_frequency_plot_data", lfp_precomp)

        # (b) Event Frequency Snapshots: empty df, non-empty plot, empty plot
        model.get_event_log_dates.return_value = []
        ctrl._render_timeline_subpanel(
            info="Event Frequency Snapshots (All in Date Range)",
            display_name="LFP Timeline",
            plot_data_to_show=[],
            x_range=None,
            selected_events=None,
            lfp_precomp_entry=lfp_precomp,
        )

        model.get_event_log_dates.return_value = [
            {"Date Time": "2025-01-01T00:00:00Z"}
        ]
        model.get_data.return_value = [{"snap": 1}]
        ctrl._render_timeline_subpanel(
            info="Event Frequency Snapshots (All in Date Range)",
            display_name="LFP Timeline",
            plot_data_to_show=[],
            x_range=None,
            selected_events=None,
            lfp_precomp_entry=lfp_precomp,
        )
        self.assertEqual(lfp_precomp["all_snap_plot_data"], [{"snap": 1}])

        model.get_data.return_value = []
        ctrl._render_timeline_subpanel(
            info="Event Frequency Snapshots (All in Date Range)",
            display_name="LFP Timeline",
            plot_data_to_show=[],
            x_range=None,
            selected_events=None,
            lfp_precomp_entry=lfp_precomp,
        )

        # (c) Unknown timeline subpanel
        ctrl._render_timeline_subpanel(
            info="Unknown Timeline Option",
            display_name="LFP Timeline",
            plot_data_to_show=[],
            x_range=None,
            selected_events=None,
            lfp_precomp_entry=lfp_precomp,
        )

        # 3) _dispatch_modality_panel: BrainSense LFP empty selection,
        # Calibration Tests, and Unknown Modality
        model.get_brainsense_lfp_records.return_value = []
        ctrl._dispatch_modality_panel("BrainSense LFP", ("fp",), store)

        model.get_calibration_timedomain_records.return_value = pd.DataFrame()
        ctrl._dispatch_modality_panel("Calibration Tests", ("fp",), store)

        # Group History with empty DataFrame (`2466`)
        info_msgs: list[str] = []
        view.display_info = info_msgs.append
        model.get_group_history.return_value = pd.DataFrame()
        ctrl._dispatch_modality_panel("Group History", ("fp",), store)
        self.assertEqual(info_msgs, ["No group history data available."])

        ctrl._dispatch_modality_panel("Unknown Modality", ("fp",), store)

    def test_crash_sim_demo_peek_ingest_drawer_and_run_lifecycle(self) -> None:
        """Cover crash simulator, file peek, hydration, drawer, and run."""
        model = MagicMock()
        view = _NonUnittestViewStub()
        ctrl = DataController(model, view, isolate_errors=True)
        rec = FlightRecorder(st.session_state)

        # 1) _render_dev_crash_simulator: list query param + paused + no click
        st.session_state["_commonsense_sim_fault"] = "paused"
        with (
            patch.object(st, "query_params", {"simulate_error": ["1"]}),
            patch.object(
                st,
                "container",
                side_effect=lambda **kw: contextlib.nullcontext(),
            ),
            patch.object(
                st,
                "columns",
                side_effect=lambda n, **kw: [
                    contextlib.nullcontext() for _ in range(n)
                ],
            ),
            patch.object(st, "markdown"),
            patch.object(st, "button", return_value=False),
        ):
            self.assertEqual(ctrl._render_dev_crash_simulator(rec), "")

        # Query params raising RuntimeError -> returns ""
        bad_qp = MagicMock()
        bad_qp.get.side_effect = RuntimeError("no runtime")
        with patch.object(st, "query_params", bad_qp):
            self.assertEqual(ctrl._render_dev_crash_simulator(rec), "")

        # 2) _resolve_demo_files when no demo_dir exists
        with patch("controller.os.path.isdir", return_value=False):
            self.assertEqual(DataController._resolve_demo_files(), ([], []))

        # 3) _peek_preloaded_files: invalid upload object, valid upload object,
        # and empty demo fallback
        st.session_state["percept_json_file_uploader"] = ["not_a_file_obj"]
        self.assertEqual(ctrl._peek_preloaded_files(), ([], [], False))

        st.session_state["percept_json_file_uploader"] = [
            _UploadFileStub(b"{}", "up.json")
        ]
        self.assertEqual(
            ctrl._peek_preloaded_files(), ([b"{}"], ["up.json"], False)
        )

        st.session_state["percept_json_file_uploader"] = []
        st.session_state["_use_demo_file"] = True
        with patch.object(ctrl, "_resolve_demo_files", return_value=([], [])):
            self.assertEqual(ctrl._peek_preloaded_files(), ([], [], False))
        st.session_state.clear()

        # 4) _ingest_dataset_payload snapshot hydration edge branches
        model.json_data = {}
        model.export_loaded_state.return_value = {}
        model.get_clinical_triage_alerts.return_value = {"alerts": []}

        # (a) Snapshot mode with snapshot_meta=None & bad readonly key
        class _GuardedSessionDict(dict):
            """Session state dict that rejects `_readonly_widget` assignment."""

            def __setitem__(self, k, v):
                if k == "_readonly_widget":
                    raise ValueError("cannot assign widget key")
                super().__setitem__(k, v)

        guarded_ss = _GuardedSessionDict()
        model.is_snapshot_mode = True
        model.snapshot_ui_state = {"_readonly_widget": 1, "ok_key": "yes"}
        model.snapshot_meta = None
        model.snapshot_aggrid_rows = {}
        with patch.object(controller_mod, "st") as mock_st_ing:
            mock_st_ing.session_state = guarded_ss
            ing_res_1 = ctrl._ingest_dataset_payload(
                [b'{"a":1}'], ["s1.json"], False, FlightRecorder(guarded_ss)
            )
            self.assertEqual(guarded_ss["ok_key"], "yes")
            # Second call with identical fingerprint skips re-hydration
            ctrl._ingest_dataset_payload(
                [b'{"a":1}'], ["s1.json"], False, FlightRecorder(guarded_ss)
            )
            self.assertIn(KEY_HYDRATED_SNAPSHOT_ID, guarded_ss)

            # Snapshot mode with empty clinician_notes dict (`2886->2890`)
            model.snapshot_meta = {"clinician_notes": ""}
            ctrl._ingest_dataset_payload(
                [b'{"a":2}'], ["s2.json"], False, FlightRecorder(guarded_ss)
            )

            # Non-snapshot mode clears KEY_HYDRATED_SNAPSHOT_ID (`2898->2899`)
            model.is_snapshot_mode = False
            guarded_ss[KEY_SNAPSHOT_AGGRID_PRESELECT] = {"k": []}
            ctrl._ingest_dataset_payload(
                [b'{"a":3}'], ["raw.json"], False, FlightRecorder(guarded_ss)
            )
            self.assertNotIn(KEY_HYDRATED_SNAPSHOT_ID, guarded_ss)
            self.assertNotIn(KEY_SNAPSHOT_AGGRID_PRESELECT, guarded_ss)
            _ = ing_res_1

        # 5) _render_data_source_drawer_details: >1 patient names & fixed sigs
        mismatch_called: list[list[str]] = []
        view.display_patient_mismatch_warning = mismatch_called.append
        view.display_multi_file_info = (
            lambda fnames, modality_file_summary=None: None
        )
        view.display_session_integrity_banner = lambda rep: None
        model.is_snapshot_mode = False
        model.loaded_file_names = ["a.json", "b.json"]
        model.modality_file_summary = {}
        model.session_integrity_report = {}
        with patch.object(st, "divider"):
            ctrl._render_data_source_drawer_details(
                ["a.json", "b.json"],
                {"patient_names": ["Alice", "Bob"], "triage_report": {}},
            )
        self.assertEqual(mismatch_called, [["Alice", "Bob"]])

        # 6) DataController.run() comprehensive lifecycle branches
        view.display_title = lambda: view.calls.append("title_no_kw")
        view.display_snapshot_multi_file_conflict_error = lambda s, r: (
            view.calls.append(f"conflict:{len(s)}:{len(r)}")
        )

        def _fixed_expander(label, expanded=False):
            _ = (label, expanded)
            return contextlib.nullcontext()

        with (
            patch.object(st, "expander", _fixed_expander),
            patch.object(
                st,
                "container",
                side_effect=lambda **kw: contextlib.nullcontext(),
            ),
            patch.object(st, "divider"),
            patch.object(st, "error") as mock_st_err,
        ):
            # (A) Pre-ingest multi-file snapshot conflict (`2981`, `2982->2997`)
            view.get_uploaded_file = lambda: None
            model.detect_multi_file_snapshot_conflict.return_value = (
                True,
                ["snap.json"],
                ["raw.json"],
            )
            with patch.object(
                ctrl,
                "_peek_preloaded_files",
                return_value=([b"1", b"2"], ["snap.json", "raw.json"], False),
            ):
                ctrl.run()
            self.assertIn("conflict:1:1", view.calls)

            # (B) Pre-ingest passthrough control exception (`2993->2994`)
            class _CtrlStopExc(Exception):
                """Synthetic control exception."""

            with (
                patch.object(
                    ctrl,
                    "_peek_preloaded_files",
                    return_value=([b"1"], ["raw.json"], False),
                ),
                patch.object(
                    ctrl,
                    "_ingest_dataset_payload",
                    side_effect=_CtrlStopExc("stop"),
                ),
                patch.object(
                    controller_mod,
                    "is_passthrough_control_exception",
                    side_effect=lambda e: isinstance(e, _CtrlStopExc),
                ),
            ):
                with self.assertRaises(_CtrlStopExc):
                    ctrl.run()

            # (C) Pre-ingest standard exception with isolate_errors=False
            ctrl_no_iso = DataController(model, view, isolate_errors=False)
            with (
                patch.object(
                    ctrl_no_iso,
                    "_peek_preloaded_files",
                    return_value=([b"1"], ["raw.json"], False),
                ),
                patch.object(
                    ctrl_no_iso,
                    "_ingest_dataset_payload",
                    side_effect=ValueError("bad json"),
                ),
            ):
                with self.assertRaises(ValueError):
                    ctrl_no_iso.run()

            # (D) Fallback expander: single upload + passthrough exception
            view.get_uploaded_file = lambda: _UploadFileStub(
                b"{}", "single.json"
            )
            with (
                patch.object(
                    ctrl,
                    "_peek_preloaded_files",
                    return_value=([], [], False),
                ),
                patch.object(
                    ctrl,
                    "_ingest_dataset_payload",
                    side_effect=_CtrlStopExc("stop_exp"),
                ),
                patch.object(
                    controller_mod,
                    "is_passthrough_control_exception",
                    side_effect=lambda e: isinstance(e, _CtrlStopExc),
                ),
            ):
                with self.assertRaises(_CtrlStopExc):
                    ctrl.run()

            # (E) Fallback expander: missing demo files + empty sim_fault_mode
            view.get_uploaded_file = lambda: None
            st.session_state["_use_demo_file"] = True
            with (
                patch.object(
                    ctrl, "_peek_preloaded_files", return_value=([], [], False)
                ),
                patch.object(
                    ctrl, "_resolve_demo_files", return_value=([], [])
                ),
                patch.object(
                    ctrl, "_render_dev_crash_simulator", return_value="session"
                ),
            ):
                ctrl.run()
            mock_st_err.assert_called_once()

            with (
                patch.object(
                    ctrl, "_peek_preloaded_files", return_value=([], [], False)
                ),
                patch.object(
                    ctrl, "_resolve_demo_files", return_value=([], [])
                ),
                patch.object(
                    ctrl, "_render_dev_crash_simulator", return_value="panel"
                ),
            ):
                ctrl.run()

            # (F) Fallback expander: found demo files, session/panel fault
            # modes, and missing populate_sidebar_subnav
            fake_ing_ctx = {
                "store": SessionStateStore(st.session_state),
                "dataset_fingerprint": (("demo.json", 2, "abc"),),
                "patient_names": [],
                "triage_report": {"alerts": []},
            }
            model.data_summary = ["Impedance"]
            model.patient_info = {}
            model.dev_info = {}
            model.akku_info = {}
            model.lead_config_info = {}
            model.clinical_sidebar_summary = {}

            with (
                patch.object(
                    ctrl, "_peek_preloaded_files", return_value=([], [], False)
                ),
                patch.object(
                    ctrl,
                    "_resolve_demo_files",
                    return_value=([b"{}"], ["demo.json"]),
                ),
                patch.object(
                    ctrl, "_ingest_dataset_payload", return_value=fake_ing_ctx
                ),
                patch.object(
                    ctrl, "_render_dev_crash_simulator", return_value="session"
                ),
            ):
                ctrl.run()

            # Unisolated session fault (`3207->3211`)
            with (
                patch.object(
                    ctrl_no_iso,
                    "_peek_preloaded_files",
                    return_value=([b"{}"], ["demo.json"], True),
                ),
                patch.object(
                    ctrl_no_iso,
                    "_ingest_dataset_payload",
                    return_value=fake_ing_ctx,
                ),
                patch.object(
                    ctrl_no_iso,
                    "_render_dev_crash_simulator",
                    return_value="session",
                ),
            ):
                with self.assertRaises(RuntimeError):
                    ctrl_no_iso.run()

            # Panel fault with non-empty selected_data (`3172-3173`)
            view.display_data_selection = lambda title, opts, key, **kw: [
                "Impedance"
            ]
            with (
                patch.object(
                    ctrl,
                    "_peek_preloaded_files",
                    return_value=([b"{}"], ["demo.json"], True),
                ),
                patch.object(
                    ctrl, "_ingest_dataset_payload", return_value=fake_ing_ctx
                ),
                patch.object(
                    ctrl, "_render_dev_crash_simulator", return_value="panel"
                ),
            ):
                ctrl.run()

            # Empty drawer label fallback + panel fault with empty selection
            view.build_data_source_drawer_label = lambda **kw: ""
            view.display_data_selection = lambda title, opts, key, **kw: []
            with (
                patch.object(
                    ctrl,
                    "_peek_preloaded_files",
                    return_value=([b"{}"], ["demo.json"], True),
                ),
                patch.object(
                    ctrl, "_ingest_dataset_payload", return_value=fake_ing_ctx
                ),
                patch.object(
                    ctrl, "_render_dev_crash_simulator", return_value="panel"
                ),
            ):
                ctrl.run()

    def test_transient_bug_report_recovery_banner_branches(self) -> None:
        """Cover transient recovery feedback banner in panel boundary."""
        model = DataModel()
        view = MagicMock()
        ctrl = DataController(model, view, isolate_errors=True)
        slot_stub = MagicMock()
        for ok_flag in (True, False):
            state_rec: dict[str, Any] = {
                "_pending_bug_report_feedback": {
                    "report_id": "ERR-112233",
                    "ok": ok_flag,
                    "message": "Delivered status",
                }
            }
            with (
                patch.object(st, "session_state", state_rec),
                patch.object(st, "empty", return_value=slot_stub),
            ):
                with ctrl._isolated_panel_boundary("BrainSense Streaming"):
                    pass
            self.assertNotIn("_pending_bug_report_feedback", state_rec)
        slot_stub.success.assert_called_once()
        slot_stub.warning.assert_called_once()


if __name__ == "__main__":
    unittest.main()
