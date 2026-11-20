"""Zero-PHI redaction, offline HTML export, i18n, and core runtime tests.

Covers Zero-PHI token/path scrubbing, strict Medtronic reproducer allowlists,
webhook Markdown sanitization, self-contained offline HTML reports, loopback
binding, weakref figure registries, and `core/*.py` / `entrypoint.py` branches.
"""

from __future__ import annotations

import gc
import inspect
import io
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch
import weakref

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from core import asset_loader  # noqa: E402
from core import config  # noqa: E402
from core import diagnostics  # noqa: E402
from core import i18n  # noqa: E402
from core import plot_style  # noqa: E402
from core import report_exporter  # noqa: E402
from core import session_store  # noqa: E402
from model import DataModel  # noqa: E402
from tools import audit_localization  # noqa: E402
from tools.reproduce_from_issue import (  # noqa: E402
    synthesize_percept_json_from_skeleton,
)


def _find_node_binary() -> str | None:
    """Locate Node.js binary on PATH or standard nvm install paths."""
    found = shutil.which("node")
    if found:
        return found
    nvm_root = Path.home() / ".nvm" / "versions" / "node"
    if nvm_root.is_dir():
        candidates = sorted(nvm_root.glob("*/bin/node"), reverse=True)
        for cand in candidates:
            if cand.is_file() and os.access(cand, os.X_OK):
                return str(cand)
    return None


class TestZeroPhiShortTokensAndSpacedPaths(unittest.TestCase):
    """Verify short PHI redaction, spaced paths, and diagnostics."""

    def test_short_cjk_and_ascii_phi_redaction_and_word_boundaries(
        self,
    ) -> None:
        """Verify 1-2 char CJK/ASCII PHI tokens scrub cleanly without damage."""
        fake_model = SimpleNamespace(
            patient_info={"FirstName": "李明", "LastName": "吴", "ID": "A1"},
            loaded_file_names=["吴_2025-04-01.json", "A1_visit.json"],
            dev_info={
                "NeurostimulatorSerialNumber": "Z9",
                "Model": "B35300",
                "UnrelatedField": "KeepOut",
            },
            json_data={
                "PatientInformation": {
                    "Final": {
                        "PatientFirstName": "李明",
                        "PatientLastName": "吴",
                        "PatientId": "A1",
                        "Diagnosis": "DiagnosisDef.ParkinsonsDisease",
                    }
                },
                "_loaded_file_names": ["李明_session.json"],
                "DeviceInformation": {
                    "Final": {
                        "NeurostimulatorSerialNumber": "Z9",
                        "DeviceName": "Élodie",
                        "ClinicianNotes": "Follow up 李明 and 吴",
                    }
                },
            },
        )
        terms = diagnostics.collect_sensitive_terms_from_model(fake_model)
        self.assertIn("李明", terms)
        self.assertIn("吴", terms)
        self.assertIn("A1", terms)
        self.assertIn("Z9", terms)
        self.assertIn("Élodie", terms)
        self.assertNotIn("2025", terms)
        self.assertNotIn("04", terms)

        u_pfx = "/" + "Users/"
        msg = (
            "Patient 李明 (surname 吴, ID A1, SN Z9) SHA1 STAGE1 LFP_A10 "
            f"at {u_pfx}Dr Jane Doe/Clinic/test.py and "
            "C:\\Users\\Dr Jane Doe\\Clinic\\test.py"
        )
        scrubbed = diagnostics.scrub_zero_phi_text(
            msg, sensitive_terms=terms, max_len=400
        )
        self.assertNotIn("李明", scrubbed)
        self.assertNotIn("吴", scrubbed)
        self.assertNotIn("ID A1", scrubbed)
        self.assertNotIn("SN Z9", scrubbed)
        self.assertNotIn("Jane Doe", scrubbed)
        self.assertIn("SHA1", scrubbed)
        self.assertIn("STAGE1", scrubbed)
        self.assertIn("LFP_A10", scrubbed)

    def test_spaced_paths_and_short_phi_across_crash_markdown_and_mailto(
        self,
    ) -> None:
        """Verify crash JSON, GitHub markdown, and mailto leak zero PHI."""
        fake_model = SimpleNamespace(
            patient_info={"FirstName": "李明", "LastName": "吴", "ID": "A1"},
            loaded_file_names=["吴_A1.json"],
            dev_info={"DeviceSerialNumber": "Z9", "Model": "Percept RC"},
            data_summary=["BrainSense Streaming"],
            is_snapshot_mode=False,
            json_data={
                "PatientInformation": {
                    "Final": {
                        "PatientFirstName": "李明",
                        "PatientLastName": "吴",
                        "PatientId": "A1",
                    }
                }
            },
        )
        state: dict = {}
        recorder = diagnostics.FlightRecorder(state)
        u_pfx = "/" + "Users/"
        recorder.record(
            "ui.note",
            f"Loaded record for 李明 (吴, ID A1) from {u_pfx}Dr Jane Doe/a.py",
            {"note": "Check C:\\Users\\Dr Jane Doe\\Clinic\\吴.py"},
        )
        recorder.record_step_data(
            "step for 李明",
            np.array([1.0, np.nan, np.inf]),
            extra_meta={"tag": "ID A1"},
        )

        spaced_unix = f"{u_pfx}Dr Jane Doe/Clinic Room 2/吴_script.py"
        code_obj = compile(
            "def run_visit():\n"
            "    raise ValueError("
            "'Crash for 李明 吴 ID A1 in \"C:\\\\Users\\\\Dr Jane Doe\\\\x.py\"'"
            ")\n"
            "run_visit()\n",
            spaced_unix,
            "exec",
        )
        inner_msg = f"inner 吴 A1 at '{u_pfx}Dr Jane Doe/inner.py'"
        caught: Exception | None = None
        try:
            try:
                raise KeyError(inner_msg)
            except KeyError as inner_exc:
                ns: dict = {}
                try:
                    exec(code_obj, ns)  # noqa: S102
                except ValueError as outer_exc:
                    raise outer_exc from inner_exc
        except ValueError as exc:
            caught = exc

        self.assertIsNotNone(caught)
        assert caught is not None
        report = diagnostics.build_zero_phi_crash_report(
            caught,
            panel="BrainSense Streaming (李明)",
            scope="panel",
            model=fake_model,
            recorder=recorder,
            stage_data=[1, 2, 3],
            is_demo=False,
        )
        self.assertTrue(report["zero_phi_attestation"])
        raw_report_str = json.dumps(report, ensure_ascii=False)
        md = diagnostics.format_github_issue_markdown(
            report,
            user_note=(
                f"For 李明 / 吴 / ID A1 in {u_pfx}Dr Jane Doe/Clinic/test.py "
                "with SHA1 check"
            ),
        )
        mailto = diagnostics.build_mailto_fallback_url(
            report, user_note="For 李明 (吴) ID A1"
        )
        for artifact in (raw_report_str, md, mailto):
            self.assertNotIn("李明", artifact)
            self.assertNotIn("吴", artifact)
            self.assertNotIn("Jane Doe", artifact)
            self.assertNotIn("ID A1", artifact)
            self.assertNotIn("ID%20A1", artifact)
        self.assertIn("SHA1", md)
        self.assertIn("chained_cause", report["exception"])

    def test_diagnostics_helpers_flight_recorder_watchdog_and_webhook(
        self,
    ) -> None:
        """Exercise remaining branches in diagnostics.py for >=95% coverage."""
        self.assertEqual(diagnostics.get_report_sensitive_terms(""), ())
        self.assertEqual(
            diagnostics.normalize_code_path(None), "<UNKNOWN_FILE>"
        )
        self.assertEqual(
            diagnostics.normalize_code_path("   "), "<UNKNOWN_FILE>"
        )
        self.assertEqual(diagnostics.normalize_code_path("<STDIN>"), "<STDIN>")
        self.assertEqual(
            diagnostics.normalize_code_path(
                "/opt/app/deployment/dbs-json/core/i18n.py"
            ),
            "<DEPLOY_ROOT>/core/i18n.py",
        )
        self.assertEqual(
            diagnostics.normalize_code_path(
                "/env/lib/python3.11/site-packages/pkg/mod.py"
            ),
            "<SITE_PACKAGES>/pkg/mod.py",
        )
        self.assertEqual(
            diagnostics.normalize_code_path("/usr/lib/python3.11/json/tool.py"),
            "<STDLIB>/json/tool.py",
        )
        self.assertEqual(
            diagnostics.normalize_code_path("/opt/custom_plugin/helper.py"),
            "<EXTERNAL>/helper.py",
        )
        self.assertEqual(
            diagnostics.normalize_code_path("/" + "Users/Alice Smith/data.bin"),
            "<REDACTED_PATH>",
        )
        self.assertEqual(diagnostics.scrub_zero_phi_text(None), "")
        self.assertEqual(diagnostics.scrub_zero_phi_text("   "), "")
        long_txt = "word " * 100
        self.assertTrue(
            diagnostics.scrub_zero_phi_text(long_txt, max_len=40).endswith(
                "..."
            )
        )

        # Control exceptions & Streamlit ctx helpers
        self.assertTrue(
            diagnostics.is_passthrough_control_exception(KeyboardInterrupt())
        )
        RerunCls = type("RerunException", (Exception,), {})
        self.assertTrue(
            diagnostics.is_passthrough_control_exception(RerunCls())
        )
        SrCls = type(
            "CustomRunnerExc",
            (Exception,),
            {"__module__": "streamlit.runtime.scriptrunner. magic"},
        )
        self.assertTrue(diagnostics.is_passthrough_control_exception(SrCls()))
        self.assertFalse(
            diagnostics.is_passthrough_control_exception(ValueError("boom"))
        )
        with patch(
            "core.diagnostics.importlib.import_module",
            side_effect=ImportError("no st"),
        ):
            self.assertFalse(diagnostics.has_active_streamlit_script_ctx())
            self.assertFalse(diagnostics.is_active_streamlit_fragment_rerun())

        # Meta value sanitization
        meta_out = diagnostics._sanitize_meta_value(
            {
                "nan_v": float("nan"),
                "pos_inf": float("inf"),
                "neg_inf": float("-inf"),
                "flt": 1.23456,
                "seq": (1, "test@example.com"),
                "kind": "ok",
                "obj": object(),
            }
        )
        self.assertEqual(meta_out["nan_v"], "NaN")
        self.assertEqual(meta_out["pos_inf"], "Inf")
        self.assertEqual(meta_out["neg_inf"], "-Inf")
        self.assertEqual(meta_out["flt"], 1.2346)
        self.assertEqual(meta_out["seq"][1], "<REDACTED_EMAIL>")

        # FlightRecorder UI diff, ring-buffer cap, live trace & HangWatchdog
        with tempfile.TemporaryDirectory() as tmp_dir:
            with patch.dict(
                os.environ, {"COMMONSENSE_TRACE_DIR": tmp_dir}, clear=False
            ):
                st_map: dict = {
                    "_private": 1,
                    "clinician_notes_x": "secret",
                    "untracked_key": "abc",
                    "demo_band": "beta",
                    "demo_f_low": 13.0,
                    "demo_f_high": float("nan"),
                    "demo_fast": True,
                    "demo_thresholds": ["a", 2],
                }
                frec = diagnostics.FlightRecorder(st_map)
                frec.begin_rerun()
                st_map["demo_band"] = "gamma"
                frec.sync_ui_snapshot()
                del st_map["demo_fast"]
                st_map["demo_f_low"] = 20.0
                frec.begin_rerun()
                for idx in range(diagnostics.BUG_REPORT_MAX_BREADCRUMBS + 6):
                    frec.record("loop", f"step {idx}")
                with frec.track_stage(
                    "slow_dsp_stage",
                    meta={"n_rows": 4},
                    hang_threshold_sec=0.01,
                    force_persist=True,
                ):
                    time.sleep(0.04)
                hang = diagnostics.load_recent_hang_trace(max_age_sec=60.0)
                self.assertIsInstance(hang, dict)
                self.assertIsNone(
                    diagnostics.load_recent_hang_trace(max_age_sec=-1.0)
                )
                snap = frec.build_client_live_snapshot(model=None, is_demo=True)
                self.assertIn("recent_hang_watchdog", snap)

        self.assertEqual(diagnostics.extract_scrubbed_thread_stack(None), [])

        # Stage shape summaries across all branches
        self.assertEqual(
            diagnostics.summarize_stage_shapes(None), {"kind": "none"}
        )
        self.assertEqual(
            diagnostics.summarize_stage_shapes([])["kind"], "empty_list"
        )
        td_summary = diagnostics.summarize_stage_shapes(
            [
                {
                    "key": "rec0",
                    "CH0": {
                        "data": np.array([1.0, np.nan, np.inf]),
                        "SampleRateInHz": 250.0,
                        "Integrity": {"has_gaps": True},
                    },
                    "CH1": {"TimeDomainData": None},
                    "CH2": {"TimeDomainData": np.array([], dtype=float)},
                },
                "not_a_dict",
            ]
        )
        self.assertEqual(td_summary["kind"], "timedomain_records")
        self.assertEqual(td_summary["empty_channels"], 2)
        self.assertEqual(td_summary["packet_gap_channels"], 1)

        tl_summary = diagnostics.summarize_stage_shapes(
            [
                {"DateTime": "t0", "LFP": None},
                {"DateTime": "t1", "LFP": [1.0, float("nan")]},
                "skip",
            ]
        )
        self.assertEqual(tl_summary["kind"], "timeline_series")
        self.assertEqual(tl_summary["nan_count"], 1)

        df_summary = diagnostics.summarize_stage_shapes(
            pd.DataFrame({"a": [1.0, np.nan], "b": ["x", "y"]})
        )
        self.assertEqual(df_summary["kind"], "DataFrame")
        self.assertEqual(df_summary["nan_count"], 1)

        imp_sum = diagnostics.summarize_stage_shapes(
            {"visits": [1, 2], "longitudinal_rows": [1], "electrodes": ["E0"]}
        )
        self.assertEqual(imp_sum["kind"], "impedance_summary")

        burst_sum = diagnostics.summarize_stage_shapes(
            {
                "L0": {
                    "envelope": np.array([1.0, np.nan]),
                    "bursts": [{"dur": 0.2}],
                }
            }
        )
        self.assertEqual(burst_sum["kind"], "fooof_burst_map")
        self.assertEqual(
            diagnostics.summarize_stage_shapes({"a": 1})["kind"], "dict"
        )
        self.assertEqual(diagnostics.summarize_stage_shapes(42)["kind"], "int")

        # Dataset structure PC vs RC + list LeadConfiguration
        pc_model = SimpleNamespace(
            loaded_file_names=["a.json"],
            data_summary=[],
            dev_info={"Model": "Percept PC B35200"},
            json_data={"LeadConfiguration": [{"Model": "LeadModelDef.3389"}]},
        )
        ds_pc = diagnostics.summarize_dataset_structure(pc_model)
        self.assertEqual(ds_pc["device_family"], "Percept PC (B35200)")
        self.assertEqual(ds_pc["lead_models"], ["3389"])

        # Webhook client: empty URL, http rejection, >32KB trim, 302->200,
        # ok:false, http downgrade block, 500 error, redirect limit, OSError
        base_rep = {
            "report_id": "ERR-ABCDEF",
            "schema": diagnostics.DIAGNOSTIC_SCHEMA_VERSION,
            "panel": "Test",
            "exception": {"type": "ValueError", "scrubbed_message": "err"},
            "flight_recorder": {
                "total_reruns": 1,
                "breadcrumbs": [
                    {"seq": i, "category": "c", "action": "x" * 900}
                    for i in range(45)
                ],
            },
        }
        with patch(
            "core.diagnostics.resolve_bug_report_webhook_url", return_value=""
        ):
            r_empty = diagnostics.send_bug_report_webhook(
                base_rep, webhook_url=""
            )
            self.assertFalse(r_empty.ok)
        r_http = diagnostics.send_bug_report_webhook(
            base_rep, webhook_url="http://insecure.example/hook"
        )
        self.assertFalse(r_http.ok)

        def _make_conn_seq(responses: list[tuple[int, str | None, bytes]]):
            idx_box = [0]

            class _FakeResp:
                def __init__(self, status: int, loc: str | None, body: bytes):
                    self.status = status
                    self._loc = loc
                    self._body = body

                def getheader(self, name: str):
                    return self._loc if name == "Location" else None

                def read(self, _amt: int = 65536) -> bytes:
                    return self._body

            class _FakeConn:
                def __init__(self, *_a, **_kw):
                    pass

                def request(self, *_a, **_kw) -> None:
                    pass

                def getresponse(self) -> _FakeResp:
                    st_c, loc, b_data = responses[
                        min(idx_box[0], len(responses) - 1)
                    ]
                    idx_box[0] += 1
                    return _FakeResp(st_c, loc, b_data)

                def close(self) -> None:
                    pass

            return _FakeConn

        with patch(
            "core.diagnostics.http.client.HTTPSConnection",
            _make_conn_seq(
                [
                    (
                        302,
                        "https://script.googleusercontent.com/macros/echo?k=1",
                        b"",
                    ),
                    (
                        200,
                        None,
                        json.dumps(
                            {
                                "ok": True,
                                "issue_number": 88,
                                "deduplicated": True,
                            }
                        ).encode("utf-8"),
                    ),
                ]
            ),
        ):
            r_ok = diagnostics.send_bug_report_webhook(
                base_rep,
                webhook_url="https://script.google.com/macros/s/abc/exec",
                user_note="hello",
            )
            self.assertTrue(r_ok.ok)
            self.assertEqual(r_ok.issue_reference, "#88")
            self.assertTrue(r_ok.deduplicated)

        with patch(
            "core.diagnostics.http.client.HTTPSConnection",
            _make_conn_seq(
                [
                    (
                        200,
                        None,
                        json.dumps({"ok": False, "error": "bad"}).encode(),
                    )
                ]
            ),
        ):
            r_rel_err = diagnostics.send_bug_report_webhook(
                base_rep, webhook_url="https://example.com/hook"
            )
            self.assertFalse(r_rel_err.ok)

        with patch(
            "core.diagnostics.http.client.HTTPSConnection",
            _make_conn_seq([(302, "http://downgrade.example/x", b"")]),
        ):
            r_down = diagnostics.send_bug_report_webhook(
                base_rep, webhook_url="https://example.com/hook"
            )
            self.assertFalse(r_down.ok)
            self.assertIn("non-HTTPS", r_down.message)

        with patch(
            "core.diagnostics.http.client.HTTPSConnection",
            _make_conn_seq([(503, None, b"unavailable")]),
        ):
            r_503 = diagnostics.send_bug_report_webhook(
                base_rep, webhook_url="https://example.com/hook"
            )
            self.assertFalse(r_503.ok)
            self.assertEqual(r_503.status_code, 503)

        with patch(
            "core.diagnostics.http.client.HTTPSConnection",
            _make_conn_seq([(307, "https://example.com/loop", b"")] * 6),
        ):
            r_loop = diagnostics.send_bug_report_webhook(
                base_rep, webhook_url="https://example.com/hook"
            )
            self.assertFalse(r_loop.ok)
            self.assertEqual(r_loop.status_code, 302)

        with patch(
            "core.diagnostics.http.client.HTTPSConnection",
            side_effect=OSError("TLS handshake failed"),
        ):
            r_os = diagnostics.send_bug_report_webhook(
                base_rep, webhook_url="https://example.com/hook"
            )
            self.assertFalse(r_os.ok)


class TestReproSkeletonAllowlistsAndMontage(unittest.TestCase):
    """Verify strict Medtronic enum allowlists and Survey montage key."""

    def test_rejects_arbitrary_identifiers_in_repro_skeleton(
        self,
    ) -> None:
        """Ensure synthetic MRN/patient tokens never pass into repro_skeleton."""
        adversarial_json = {
            "DeviceInformation": {
                "Final": {"NeurostimulatorModel": "SERIAL_SYNTHETIC_888999"}
            },
            "LeadConfiguration": {
                "Final": [
                    {
                        "Hemisphere": "HemisphereLocationDef.SSN_999887777",
                        "Model": "CUSTOM_PHI_MODEL_6655",
                        "Target": "LeadLocationDef.PATIENT_SYNTHETIC_774411",
                    }
                ]
            },
            "BrainSenseTimeDomain": [
                {
                    "Channel": "MRN_SYNTHETIC_774411",
                    "SampleRateInHz": 250.0,
                    "TimeDomainData": [1.0, 2.0, float("nan"), 4.0],
                    "GlobalPacketSizes": "2, 2",
                }
            ],
            "DiagnosticData": {
                "LFPTrendLogs": {
                    "PATIENT_HEMI_112233": {
                        "2025-01-01": [{"LFP": 10.0}],
                    }
                }
            },
            "Impedance": [
                {
                    "ImpedanceStatus": "NOTE_PHI_445566",
                    "Hemisphere": [
                        {
                            "SessionImpedance": {
                                "Monopolar": [
                                    {"ResultValue": 120},
                                    {"ResultValue": 5200},
                                    {"ResultValue": ">10000"},
                                ],
                                "Bipolar": [{"ResultValue": 1200}],
                            }
                        }
                    ],
                }
            ],
        }
        skel = diagnostics.build_zero_phi_repro_skeleton(
            SimpleNamespace(json_data=adversarial_json)
        )
        dumped = json.dumps(skel)
        for forbidden in (
            "774411",
            "888999",
            "999887777",
            "6655",
            "112233",
            "445566",
            "MRN_SYNTHETIC",
            "PATIENT_SYNTHETIC",
        ):
            self.assertNotIn(forbidden, dumped)

        self.assertEqual(skel["device_model"], "UNKNOWN")
        self.assertEqual(skel["leads"][0]["hemisphere"], "UNKNOWN")
        self.assertEqual(skel["leads"][0]["model"], "UNKNOWN")
        self.assertEqual(skel["leads"][0]["target"], "UNKNOWN")
        self.assertEqual(skel["streams"][0]["channel"], "UNKNOWN")
        self.assertEqual(skel["trend_logs"]["hemispheres"], ["UNKNOWN"])
        self.assertEqual(skel["impedance_visits"][0]["status_enum"], "UNKNOWN")
        self.assertEqual(skel["impedance_visits"][0]["n_short"], 1)
        self.assertEqual(skel["impedance_visits"][0]["n_high"], 2)

        # Verify valid Medtronic grammar & enum helpers pass cleanly
        self.assertEqual(
            diagnostics._clean_percept_channel_enum(
                "SenseChannelTests.ZERO_AND_THREE_LEFT,ONE_A_AND_TWO_B_RIGHT"
            ),
            "ZERO_AND_THREE_LEFT,ONE_A_AND_TWO_B_RIGHT",
        )
        for bad_ch in (
            "",
            "A,B,C,D,E,F,G,H,I",
            "ZERO_TWO_LEFT,",
            "BadPrefix.ZERO_TWO_LEFT",
            "ZERO$TWO_LEFT",
            "ZERO",
            "LEFT_AND_RIGHT",
        ):
            self.assertEqual(
                diagnostics._clean_percept_channel_enum(bad_ch),
                "UNKNOWN",
            )
        self.assertEqual(
            diagnostics._clean_target_enum(
                "LeadLocationDef.GPI",
                default="STN",
            ),
            "GPI",
        )
        self.assertEqual(
            diagnostics._clean_hemisphere_enum(
                None,
                default="LEFT",
            ),
            "LEFT",
        )
        self.assertEqual(
            diagnostics._clean_status_enum(
                "ARBITRARY_TOKEN_123",
                default="OK",
            ),
            "UNKNOWN",
        )
        self.assertEqual(
            diagnostics._rle_packet_sizes("62, bad, 62, 63"),
            ([[62, 2], [63, 1]], 187),
        )
        self.assertEqual(
            diagnostics._rle_packet_sizes([62, 62, 63]),
            ([[62, 2], [63, 1]], 187),
        )
        self.assertEqual(
            diagnostics._rle_packet_sizes(12345),
            ([], 0),
        )

    def test_lfp_montage_timedomain_roundtrip_into_datamodel(
        self,
    ) -> None:
        """Verify LfpMontageTimeDomain populates streams and synthesizes Survey."""
        for key_spelling in ("LfpMontageTimeDomain", "LFPMontageTimeDomain"):
            survey_json = {
                "DeviceInformation": {
                    "Final": {"NeurostimulatorModel": "PerceptRC"}
                },
                "LeadConfiguration": {
                    "Final": [
                        {
                            "Hemisphere": "HemisphereLocationDef.Left",
                            "Model": "LeadModelDef.B33005",
                            "LeadLocation": "LeadLocationDef.STN",
                        }
                    ]
                },
                key_spelling: [
                    {
                        "Channel": "ZERO_AND_TWO_LEFT",
                        "SampleRateInHz": 250.0,
                        "TimeDomainData": np.zeros(500, dtype=np.float64),
                    },
                    {
                        "Channel": "ONE_A_AND_ONE_B_LEFT",
                        "SampleRateInHz": 250.0,
                        "TimeDomainData": [0.1] * 500,
                    },
                ],
                "BrainSenseSurvey": [{"Hemisphere": "Left"}],
            }
            skel = diagnostics.build_zero_phi_repro_skeleton(
                SimpleNamespace(json_data=survey_json)
            )
            self.assertIn("LfpMontageTimeDomain", skel["top_level_keys"])
            self.assertNotIn("LFPMontageTimeDomain", skel["top_level_keys"])
            self.assertEqual(len(skel["streams"]), 2)
            self.assertEqual(
                skel["streams"][0]["section"], "LfpMontageTimeDomain"
            )
            self.assertEqual(skel["streams"][0]["channel"], "ZERO_AND_TWO_LEFT")

            synth_json = synthesize_percept_json_from_skeleton(skel)
            self.assertIn("LfpMontageTimeDomain", synth_json)
            self.assertEqual(len(synth_json["LfpMontageTimeDomain"]), 2)
            dm = DataModel()
            dm.load_and_process_data(
                json.dumps(synth_json).encode("utf-8"),
                file_name="repro.json",
            )
            self.assertIn("BrainSense Survey", dm.data_summary)


class TestWebhookGasMarkdownSanitization(unittest.TestCase):
    """Verify Google Apps Script webhook sanitization in Node VM."""

    def test_deduplicated_and_new_issue_markdown_injection_blocked(
        self,
    ) -> None:
        """Execute unchanged google_apps_script_bug_webhook.gs in Node VM."""
        node_bin = _find_node_binary()
        self.assertIsNotNone(
            node_bin, "Node.js binary is required for webhook test"
        )
        assert node_bin is not None
        gs_path = APP_DIR / "tools" / "google_apps_script_bug_webhook.gs"
        self.assertTrue(gs_path.is_file())

        harness_js = r"""
const fs = require("fs");
const vm = require("vm");
const gsCode = fs.readFileSync(process.argv[1], "utf8");
const mode = process.argv[2];

const calls = [];
const emails = [];
const sandbox = {
  console,
  Date,
  Math,
  JSON,
  String,
  RegExp,
  parseInt,
  Boolean,
  LockService: {
    getScriptLock: () => ({
      tryLock: () => true,
      releaseLock: () => {},
    }),
  },
  CacheService: {
    getScriptCache: () => ({
      get: () => "0",
      put: () => {},
    }),
  },
  PropertiesService: {
    getScriptProperties: () => ({
      getProperty: (k) => {
        if (k === "GITHUB_TOKEN") return mode === "email" ? "" : "ghs_dummy";
        if (k === "GITHUB_REPO") return "kenhding/CommonSense";
        if (k === "FALLBACK_EMAIL") return "sec@example.org";
        return "";
      },
    }),
  },
  ContentService: {
    MimeType: { JSON: "application/json" },
    createTextOutput: (txt) => ({
      _txt: txt,
      setMimeType: function () { return this; },
      getText: function () { return this._txt; },
    }),
  },
  MailApp: {
    sendEmail: (obj) => { emails.push(obj); },
    getRemainingDailyQuota: () => 99,
  },
  Logger: { log: () => {} },
  UrlFetchApp: {
    fetch: (url, options) => {
      calls.push({
        url,
        method: options.method,
        body: options.payload ? JSON.parse(options.payload) : null,
      });
      if (options.method === "get") {
        const items = mode === "dedup"
          ? [{ number: 42, title: "[ERR-A1B2C3] Crash" }]
          : [];
        return {
          getResponseCode: () => 200,
          getContentText: () => JSON.stringify(items),
        };
      }
      return {
        getResponseCode: () => 201,
        getContentText: () => JSON.stringify({ number: 99 }),
      };
    },
  },
};

vm.createContext(sandbox);
vm.runInContext(gsCode, sandbox);

const maliciousPayload = {
  schema: "commonsense_bug_report_v1",
  report_id: "ERR-A1B2C3",
  panel: "Streaming`\n@team ![](https://evil.example/p.png) <script>x()</script>",
  app_version: "0.2.0`\n@security ![](https://evil.example/v.png)\n`",
  execution_mode: "desktop`\n@admin <img src=https://evil.example/i.png>\n`",
  environment: {
    os: "Darwin`\n@ops ![](https://evil.example/os.png)",
    arch: "arm64`\n<iframe src=https://evil.example/f></iframe>",
    python: "3.11`\n@owners ![](https://evil.example/py.png)",
  },
  exception: {
    type: "ValueError`\n@devs <svg onload=alert(1)>",
  },
  reporter_note: "Ping @clinical-team ![](https://evil.example/n.png) <img src=x>",
  markdown_body: "Hello @root ![](https://evil.example/m.png) <script>1</script>",
};

const resp = sandbox.doPost({
  postData: { contents: JSON.stringify(maliciousPayload) },
});
process.stdout.write(JSON.stringify({
  resp: JSON.parse(resp.getText()),
  calls,
  emails,
}));
"""
        for mode in ("dedup", "new", "email"):
            proc = subprocess.run(
                [node_bin, "-e", harness_js, str(gs_path), mode],
                capture_output=True,
                text=True,
                check=True,
                timeout=15,
            )
            out = json.loads(proc.stdout)
            self.assertTrue(out["resp"]["ok"])
            if mode == "dedup":
                self.assertTrue(out["resp"]["deduplicated"])
                post_calls = [c for c in out["calls"] if c["method"] == "post"]
                self.assertEqual(len(post_calls), 1)
                comment_body = post_calls[0]["body"]["body"]
                self.assertNotIn("https://evil.example", comment_body)
                self.assertNotIn("![", comment_body)
                self.assertNotIn("<script", comment_body.lower())
                self.assertNotIn("<img", comment_body.lower())
                self.assertNotIn("<iframe", comment_body.lower())
                self.assertNotIn("@security", comment_body)
                self.assertNotIn("@admin", comment_body)
                self.assertNotIn("@ops", comment_body)
                self.assertNotIn("@owners", comment_body)
                self.assertIn("`@clinical-team`", comment_body)
                for line in comment_body.splitlines():
                    if line.startswith("- **Version / Mode:**") or (
                        line.startswith("- **OS / Python:**")
                    ):
                        self.assertEqual(line.count("`") % 2, 0)
            elif mode == "new":
                post_calls = [c for c in out["calls"] if c["method"] == "post"]
                issue_payload = post_calls[0]["body"]
                for field in (issue_payload["title"], issue_payload["body"]):
                    self.assertNotIn("https://evil.example", field)
                    self.assertNotIn("![", field)
                    self.assertNotIn("<script", field.lower())
                    self.assertNotIn("<svg", field.lower())
                self.assertIn("`@root`", issue_payload["body"])
            else:
                self.assertEqual(len(out["emails"]), 1)
                mail_obj = out["emails"][0]
                self.assertNotIn("https://evil.example", mail_obj["subject"])
                self.assertNotIn("<script", mail_obj["body"].lower())


class TestReportExporterOfflineAndFullCoverage(unittest.TestCase):
    """Verify offline HTML export and full report_exporter coverage."""

    def setUp(self) -> None:
        i18n.set_ui_lang("en", {})
        st.session_state[i18n.KEY_UI_LANG] = "en"

    def tearDown(self) -> None:
        st.session_state[i18n.KEY_UI_LANG] = "en"

    def test_offline_html_embeds_plotlyjs_once_and_inline_logo(
        self,
    ) -> None:
        """Ensure exported HTML has zero external CDN/logo HTTP(S) URLs."""
        fig1 = go.Figure(data=[go.Scatter(x=[0, 1], y=[2, 3], name="Ch 0-1")])
        fig2 = go.Figure(data=[go.Scatter(x=[0, 1], y=[4, 5], name="Ch 1-2")])

        class _BrokenFig:
            def to_plotly_json(self):
                return {}

        broken_fig = _BrokenFig()
        html_bytes = report_exporter.ClinicalReportExporter.generate_readonly_html_report(
            patient_info={
                "Name": "Patient X",
                "Details": {"Side": ["Left", "Right"], "Target": "STN"},
            },
            dev_info=None,
            akku_info=None,
            lead_config_info=None,
            export_context={
                "source_files": ["visit1.json"],
                "selected_data": [
                    "BrainSense Streaming",
                    "Impedance",
                    "EmptyUnselectedSection",
                ],
                "streaming": {
                    "BrainSense Streaming": {
                        "selected_records": pd.DataFrame(
                            {"Date Time": [f"t{i}" for i in range(6)]}
                        ),
                        "outlier_threshold": 3.0,
                        "stitch_enabled": True,
                        "virtual_ring_enabled": True,
                        "selected_channels": ["0-2 LEFT"],
                        "interval_range": (1.0, 15.0),
                        "concatenate_gaps": True,
                        "selected_denoising_methods": [
                            "ECG Removal",
                            "Bandpass Filter",
                        ],
                        "ecg_params": {
                            "template_mode": "windowed",
                            "template_gain": 1.0,
                            "fp1": 5.0,
                            "fp2": 12.0,
                            "thr": 0.2,
                            "refractory_sec": 0.4,
                            "channel_decisions": {
                                "0-2 LEFT": True,
                                "1-3 RIGHT": False,
                            },
                        },
                        "bandpass_params": {
                            "low_freq": 2.0,
                            "high_freq": 90.0,
                            "filter_order": 4,
                        },
                        "selected_additional_info": [
                            "Spectrogram",
                            "Scalogram",
                            "Oscillatory Burst & FOOOF Peak Trends",
                            "Cross-Frequency Coupling",
                        ],
                        "spectrogram_params": {
                            "nperseg": 256,
                            "noverlap": 128,
                        },
                        "scalogram_params": {"B": 1.5, "C": 1.0},
                        "burst_params": {
                            "burst_duration_mode": "cycles",
                            "min_burst_cycles": 2.0,
                            "prolonged_burst_cycles": 8.0,
                        },
                        "pac2d_params": {
                            "phase_range": (4, 8),
                            "amp_range": (60, 90),
                            "n_bins": 18,
                            "n_surrogates": 50,
                        },
                        "cfc_params": {
                            "method": "pac",
                            "low_freq": 6.0,
                            "high_freq": 75.0,
                            "window_sec": 4.0,
                        },
                    }
                },
            },
            clinician_notes="Maintain Left 1-3 sensing.",
            captured_figures=[
                {
                    "section": "BrainSense Streaming",
                    "subsection": "First Chart",
                    "fig": fig1,
                },
                {
                    "section": "BrainSense Streaming",
                    "subsection": "Second Chart",
                    "fig": fig2,
                },
                {
                    "section": "BrainSense Streaming",
                    "subsection": "Skipped None",
                    "fig": None,
                },
                {
                    "section": "Extra Section",
                    "subsection": "Broken Chart",
                    "fig": broken_fig,
                },
            ],
            logo_file="https://evil.example/remote_logo.png",
            model=SimpleNamespace(
                patient_info={"ID": "001"},
                dev_info={"IPG": "Percept RC"},
                _akku_info={"Battery": "95%"},
                _lead_config_info={"Left": "B33005"},
                get_clinical_sidebar_summary=lambda: {},
                get_clinical_triage_alerts=lambda: {},
            ),
        )
        html_str = html_bytes.decode("utf-8")
        self.assertIn("window.PlotlyConfig", html_str)
        self.assertNotIn("https://evil.example", html_str)
        self.assertNotRegex(
            html_str,
            r'(?i)<(?:script|img|link)\b[^>]+(?:src|href)\s*=\s*["\']https?://',
        )
        self.assertIn("data:image/", html_str)
        # Plotly.js library banner is embedded inline exactly once!
        self.assertEqual(html_str.count("plotly.js v"), 1)

        # Also verify localized German HTML report & custom data URI / SVG logo
        st.session_state[i18n.KEY_UI_LANG] = "de"
        custom_uri = "data:image/png;base64,iVBORw0KGgo="
        self.assertEqual(
            report_exporter._resolve_offline_logo_data_uri(custom_uri),
            custom_uri,
        )
        with tempfile.NamedTemporaryFile(suffix=".svg", delete=False) as svg_f:
            svg_f.write(b"<svg xmlns='http://www.w3.org/2000/svg'></svg>")
            svg_path = svg_f.name
        try:
            svg_uri = report_exporter._resolve_offline_logo_data_uri(svg_path)
            self.assertTrue(svg_uri.startswith("data:image/svg+xml;base64,"))
            # Second call hits _LOGO_DATA_URI_CACHE
            self.assertEqual(
                report_exporter._resolve_offline_logo_data_uri(svg_path),
                svg_uri,
            )
            de_html = report_exporter.ClinicalReportExporter.generate_readonly_html_report(
                export_context={"selected_data": ["Impedance"]},
                logo_file=svg_path,
                model=SimpleNamespace(
                    get_clinical_sidebar_summary=lambda: {},
                    get_clinical_triage_alerts=lambda: {},
                ),
            ).decode("utf-8")
            self.assertIn('lang="de"', de_html)
        finally:
            Path(svg_path).unlink(missing_ok=True)

        with patch("core.report_exporter.os.path.isfile", return_value=False):
            self.assertEqual(
                report_exporter._resolve_offline_logo_data_uri("missing.png"),
                report_exporter._TRANSPARENT_1X1_GIF_URI,
            )

    def test_pruned_dataset_badges_ui_state_and_emr_notes_all_branches(
        self,
    ) -> None:
        """Exercise build_pruned_dataset, badges, ui_state, and EMR note."""
        orig_json = {
            "PatientInformation": {"Final": {"Diagnosis": "PD"}},
            "DeviceInformation": {"Final": {"NeurostimulatorModel": "B35300"}},
            "GroupHistory": [
                {"SessionDate": "2025-01-01T10:00:00Z"},
                {"SessionDate": "2025-02-01T10:00:00Z"},
            ],
            "Impedance": [{"ImpedanceStatus": "OK"}],
            "DiagnosticData": {
                "LFPTrendLogs": {
                    "HemisphereLocationDef.Left": {
                        "2025-01-01T00:00:00Z": [{"LFP": 12.0}],
                        "2025-02-01T00:00:00Z": [{"LFP": 14.0}],
                    }
                },
                "LfpFrequencySnapshotEvents": [
                    {
                        "DateTime": "2025-01-01T12:00:00Z",
                        "EventID": "1",
                        "EventName": "Medication",
                        "LfpFrequencySnapshotEvents": {"Left": [1, 2]},
                    },
                    {
                        "DateTime": "2025-01-01T14:00:00Z",
                        "EventID": "2",
                        "EventName": "Dys",
                        "LfpFrequencySnapshotEvents": {"Left": [3, 4]},
                    },
                ],
                "EventLogs": [{"Type": "Info"}],
            },
            "BrainSenseTimeDomain": [
                {
                    "FirstPacketDateTime": "2025-01-01T10:00:00Z",
                    "Channel": "ZERO_TWO_LEFT",
                    "TimeDomainData": np.array([1.0, 2.0]),
                },
                {
                    "FirstPacketDateTime": "2025-01-02T10:00:00Z",
                    "Channel": "ZERO_TWO_RIGHT",
                    "TimeDomainData": [3.0, 4.0],
                },
            ],
            "LfpMontageTimeDomain": [
                {
                    "FirstPacketDateTime": "2025-01-01T11:00:00Z",
                    "Channel": "ZERO_ONE_LEFT",
                    "TimeDomainData": [5.0, 6.0],
                }
            ],
            "BrainSenseLfp": [
                {
                    "FirstPacketDateTime": "2025-01-01T10:00:00Z",
                    "Channel": "ZERO_TWO_LEFT",
                    "LfpData": [{"TicksInMs": 0}],
                }
            ],
        }
        ev_df = pd.DataFrame(
            [
                {
                    "Date Time": "2025-01-01T12:00:00Z",
                    "Event ID": "1",
                    "Event Name": "Medication",
                }
            ]
        )
        export_ctx = {
            "selected_data": [
                "Chronic LFP Timeline (Trend Logs)",
                "LFP Frequency Snapshot Events",
                "BrainSense Streaming",
                "BrainSense Survey",
                "BrainSense LFP",
                "Impedance",
            ],
            "lfp_timeline": {
                "selected_dates": ["2025-01-01"],
                "selected_events": ev_df,
                "selected_additional_info": [
                    "Event Frequency Snapshots (All in Date Range)"
                ],
                "outlier_threshold": 2.5,
                "use_subplots": False,
                "show_thresholds": False,
                "show_rolling_trend": False,
            },
            "lfp_frequency_snapshot": {"selected_events": ev_df},
            "streaming": {
                "BrainSense Streaming": {
                    "selected_records": pd.DataFrame(
                        {"Date Time": ["2025-01-01T10:00:00Z"]}
                    ),
                    "selected_channels": ["0-2 LEFT"],
                    "virtual_ring_enabled": True,
                    "selected_additional_info": [
                        "Beta Burst & FOOOF Peak Trends"
                    ],
                    "burst_params": {"burst_duration_mode": "ms"},
                },
                "BrainSense Survey": {"selected_channels": ["0-1 Left"]},
            },
            "brainsense_lfp": {
                "selected_records": pd.DataFrame(
                    [
                        {
                            "Date Time": "2025-01-01T10:00:00Z",
                            "Channel": "0-2 LEFT",
                        }
                    ]
                ),
                "outlier_threshold": 3.0,
                "use_subplots": False,
            },
        }
        pruned = report_exporter.ClinicalReportExporter.build_pruned_dataset(
            orig_json,
            {"BrainSense Streaming": "BrainSenseTimeDomain"},
            export_ctx,
        )
        self.assertIn("DiagnosticData", pruned)
        self.assertEqual(len(pruned["BrainSenseTimeDomain"]), 1)
        self.assertIsInstance(
            pruned["BrainSenseTimeDomain"][0]["TimeDomainData"], list
        )
        self.assertEqual(len(pruned["LfpMontageTimeDomain"]), 1)
        self.assertIn("GroupHistory", pruned)
        self.assertIn("Impedance", pruned)

        # Standalone Group History pruning
        pruned_gh = report_exporter.ClinicalReportExporter.build_pruned_dataset(
            orig_json,
            {},
            {
                "selected_data": ["Group History"],
                "group_history": {
                    "selected_records": pd.DataFrame(
                        {"Date Time": ["2025-01-01T10:00:00Z"]}
                    )
                },
            },
        )
        self.assertEqual(len(pruned_gh["GroupHistory"]), 1)

        # Badges across remaining modalities & >4 dates
        exp_cls = report_exporter.ClinicalReportExporter
        self.assertEqual(
            exp_cls.build_section_readonly_config_badges("Impedance", None), []
        )
        tl_badges = exp_cls.build_section_readonly_config_badges(
            "Chronic LFP Timeline (Trend Logs)",
            {
                "lfp_timeline": {
                    "selected_dates": [f"2025-01-0{i}" for i in range(1, 7)],
                    "outlier_threshold": 3.0,
                    "use_subplots": False,
                    "show_thresholds": False,
                    "show_rolling_trend": False,
                    "selected_additional_info": ["Circadian"],
                }
            },
        )
        self.assertTrue(any("→" in v for _, v in tl_badges))
        for sec_nm in (
            "BrainSense Streaming",
            "LFP Frequency Snapshot Events",
            "BrainSense LFP",
            "Group History",
            "Impedance",
        ):
            b_list = exp_cls.build_section_readonly_config_badges(
                sec_nm,
                {
                    **export_ctx,
                    "group_history": {
                        "selected_records": pd.DataFrame({"Date Time": ["t0"]})
                    },
                },
            )
            self.assertTrue(len(b_list) >= 1)

        # collect_exportable_ui_state
        ui_clean = exp_cls.collect_exportable_ui_state(
            {
                123: "non_str",
                "file_uploader": "skip",
                "_lfp_cached_x": "skip",
                "foo_btn": True,
                "fig_obj": go.Figure(),
                "keep_slider": 42,
            }
        )
        self.assertEqual(ui_clean, {"keep_slider": 42})

        # EMR note across EN, DE, ZH with full hardware/triage/stim/MCR/TW
        full_model = SimpleNamespace(
            get_clinical_sidebar_summary=lambda: {
                "patient": {
                    "full_name": "Demo Pat",
                    "patient_id": "P-1",
                    "dob": "1960",
                    "age": "65y",
                    "diagnosis": "Parkinson's Disease",
                    "target_badge": "STN",
                    "lead_model_badge": "B33005",
                    "visit_span": "3 visits",
                },
                "hardware": {
                    "ipg_name": "Percept",
                    "ipg_model": "B35300",
                    "ipg_sn": "SN1",
                    "ipg_location": "Left Chest",
                    "battery_status": "OK",
                    "battery_pct": 92,
                    "battery_months": 48,
                    "impedance": {
                        "available": True,
                        "min_mono_ohm": 800,
                        "max_mono_ohm": 4500,
                        "flagged_contacts": ["L-Zero (High)"],
                    },
                },
                "therapy": {
                    "stim_status": "ON",
                    "active_group": {
                        "group_id": "A",
                        "group_name": "Chronic",
                        "hemispheres": {
                            "Left": {
                                "amp_ma": 2.4,
                                "delta_amp_ma": 0.3,
                                "pw_us": 60,
                                "rate_hz": 130,
                                "circuit": "1- C+",
                                "limits": "1.5-3.0 mA",
                                "sensing": {
                                    "channel": "0-2 LEFT",
                                    "foi_hz": 18.55,
                                    "lower_thr": 80,
                                    "upper_thr": 180,
                                    "adaptive_status": "Active",
                                },
                            }
                        },
                    },
                },
            },
            get_clinical_triage_alerts=lambda: {
                "alerts": [
                    {
                        "severity": "warning",
                        "title": "High Impedance",
                        "detail": "Contact 0 > 4000 Ohm",
                    }
                ],
                "flagged_contacts_by_hemi": {"Left": {"0": 4500}},
            },
        )
        emr_ctx = {
            "precomputed_plot_data": {
                "mcr": {
                    "Survey": {
                        "hemispheres": {
                            "Left": {
                                "ranking": [
                                    {"Contact": "1A", "CompositeScore": 91.2}
                                ]
                            }
                        }
                    }
                }
            }
        }
        tw_ui = {
            "mcr_tw_table_Left": [
                {
                    "Contact": "1A",
                    "Effect_mA": 1.2,
                    "SE_mA": 3.8,
                    "SE_Type": "Dysarthria",
                }
            ],
            "mcr_tw_table_Right": [
                {"Contact": "9", "Effect_mA": 1.5, "SE_mA": 4.0}
            ],
        }
        for lang_code in ("EN", "DE", "ZH"):
            note_txt = exp_cls.generate_emr_clinical_note(
                model=full_model,
                export_context=emr_ctx,
                ui_state=tw_ui,
                clinician_notes="",
                lang=lang_code,
            )
            self.assertIn("SN1", note_txt)
            self.assertIn("1A", note_txt)


class TestEntrypointLoopbackAndLauncherCoverage(unittest.TestCase):
    """Verify loopback binding (`127.0.0.1`) and entrypoint helpers."""

    def test_entrypoint_binds_127_0_0_1_and_covers_helpers(self) -> None:
        """Verify launch_app binds 127.0.0.1 and cover all entrypoint paths."""
        orig_out, orig_err = sys.stdout, sys.stderr
        try:
            import entrypoint
        finally:
            sys.stdout, sys.stderr = orig_out, orig_err

        buf = io.StringIO()
        flt = entrypoint.CleanOutputFilter(buf)
        flt.write("Please Enter your email to continue\n")
        flt.write("Normal clinical log line\n")
        flt.flush()
        self.assertEqual(buf.getvalue(), "Normal clinical log line\n")

        banner_buf = io.StringIO()
        with patch("sys.stdout", banner_buf):
            entrypoint.print_banner(8509)
        self.assertIn("http://localhost:8509", banner_buf.getvalue())

        # Port finder: occupied first port -> picks next free port; exhausted
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
            srv.bind(("127.0.0.1", 0))
            srv.listen(1)
            busy_port = srv.getsockname()[1]
            chosen = entrypoint.find_available_port(
                start_port=busy_port, max_attempts=15
            )
            self.assertNotEqual(chosen, busy_port)
            exhausted = entrypoint.find_available_port(
                start_port=busy_port, max_attempts=1
            )
            self.assertEqual(exhausted, busy_port)

        with (
            patch("entrypoint.time.sleep") as m_sleep,
            patch("entrypoint.webbrowser.open") as m_open,
        ):
            entrypoint.open_browser(8512)
            m_sleep.assert_called_once()
            m_open.assert_called_once_with("http://localhost:8512")

        # Test launch_app both with existing main.py and fallback path
        saved_argv = list(sys.argv)
        try:
            for exists_flag in (True, False):
                with (
                    patch(
                        "entrypoint.os.path.exists", return_value=exists_flag
                    ),
                    patch("entrypoint.find_available_port", return_value=8522),
                    patch("entrypoint.print_banner"),
                    patch("entrypoint.threading.Thread") as m_thread,
                    patch("entrypoint.stcli.main", return_value=0),
                ):
                    m_thread.return_value = MagicMock()
                    with self.assertRaises(SystemExit) as ctx:
                        entrypoint.launch_app()
                    self.assertEqual(ctx.exception.code, 0)
                    self.assertIn("--server.address=127.0.0.1", sys.argv)
                    self.assertIn("--server.port=8522", sys.argv)
                    self.assertFalse(any("0.0.0.0" in arg for arg in sys.argv))
                    if not exists_flag:
                        self.assertIn(
                            os.path.join("deployment", "dbs-json", "main.py"),
                            sys.argv[2],
                        )
        finally:
            sys.argv = saved_argv


class TestI18nWeakrefAndLocaleCatalog(unittest.TestCase):
    """Verify weakref figure registry and locale catalog & audit rules."""

    def tearDown(self) -> None:
        st.session_state[i18n.KEY_UI_LANG] = "en"

    def test_recycled_figure_id_never_reuses_deleted_captions(
        self,
    ) -> None:
        """Verify GC + recycled id(fig) never overwrites a new figure."""
        i18n._I18N_FIG_BASE_REGISTRY.clear()
        old_fig = go.Figure(
            data=[
                go.Scatter(
                    x=[1, 2],
                    y=[3, 4],
                    name="Raw Signal",
                    hovertemplate=["Time: %{x}", "Time: %{x}"],
                    marker={
                        "color": [1, 2],
                        "colorbar": {"title": {"text": "Power"}},
                    },
                )
            ]
        )
        old_fig.update_layout(
            title="Power Spectral Density",
            legend_title_text="Channels",
            xaxis_title="Frequency (Hz)",
            annotations=[{"text": "Raw Signal", "x": 1, "y": 3}],
        )
        old_id = id(old_fig)
        i18n.localize_plotly_figure(old_fig, "zh")
        self.assertIn(old_id, i18n._I18N_FIG_BASE_REGISTRY)
        # Repeat same language -> fast return; switch back to EN -> restores
        i18n.localize_plotly_figure(old_fig, "zh")
        i18n.localize_plotly_figure(old_fig, "en")
        self.assertEqual(old_fig.layout.title.text, "Power Spectral Density")

        # Delete old_fig and force GC
        del old_fig
        gc.collect()

        # Allocate fresh figures to trigger natural CPython address reuse if any
        fresh_pool: list[go.Figure] = []
        for idx in range(40):
            cand = go.Figure(
                data=[go.Scatter(x=[0], y=[idx], name=f"UniqueTrace_{idx}")]
            )
            cand.update_layout(
                title=f"BrandNewUniqueTitle_{idx}",
                xaxis_title=f"UniqueAxis_{idx}",
            )
            fresh_pool.append(cand)
            if id(cand) == old_id:
                break

        target_fig = fresh_pool[-1]
        # Also deterministically simulate a stale/dead weakref collision at
        # id(target_fig) in case allocator chose another slab address:
        ephemeral = go.Figure()
        dead_ref = weakref.ref(ephemeral)
        del ephemeral
        gc.collect()
        i18n._I18N_FIG_BASE_REGISTRY[id(target_fig)] = {
            "_fig_ref": dead_ref,
            "title": "Power Spectral Density",
            "legend_title": "Channels",
            "axes": {"xaxis": "Frequency (Hz)"},
            "annotations": [],
            "traces": [{"idx": 0, "name": "Raw Signal"}],
        }

        expected_title = target_fig.layout.title.text
        expected_trace = target_fig.data[0].name
        i18n.localize_plotly_figure(target_fig, "zh")
        self.assertEqual(target_fig.layout.title.text, expected_title)
        self.assertEqual(target_fig.data[0].name, expected_trace)
        self.assertIs(
            i18n._I18N_FIG_BASE_REGISTRY[id(target_fig)]["_fig_ref"](),
            target_fig,
        )
        del target_fig, cand
        fresh_pool.clear()
        gc.collect()
        i18n._prune_dead_i18n_fig_entries()
        self.assertEqual(len(i18n._I18N_FIG_BASE_REGISTRY), 0)

    def test_migrated_phrases_schema_validation_and_audit_cli(
        self,
    ) -> None:
        """Verify all 21 literal_exact phrases work and audit catches errors."""
        locales_dir = APP_DIR / "assets" / "locales"
        for code in ("en", "de", "zh"):
            raw = (locales_dir / f"{code}.json").read_text(encoding="utf-8")
            parsed = i18n.validate_locale_catalog_schema(raw, f"{code}.json")
            self.assertNotIn("literal_exact", parsed)

        self.assertEqual(
            i18n.tr_text("Co-Modulation Polarity", "zh"), "包络协同极性"
        )
        migrated_phrases = (
            "Clinical",
            "Co-Modulation Polarity",
            "Positive",
            "Inverse",
            "Neutral",
            "Co-fluctuating envelopes",
            "Reciprocal envelope shift",
            "Weak envelope covariance",
            "Preferred Phase Lag Δφ",
            "Low-Band Amplitude Frequency (Hz)",
            "High-Band Amplitude Frequency (Hz)",
            "Low-Band Phase Frequency (Hz)",
            "High-Band Phase Frequency (Hz)",
            "Low-Band Amplitude Percentile (%)",
            "High-Band Amplitude (Z-Score)",
            "Phase-Locking Share",
            "Cross-Frequency Phase Lag Δφ (°) [2 Cycles Shown]",
            "Locking Share",
            "High-Band Amp (Z)",
            "Linear Co-Modulation Trend",
            "(Switch or set custom Hz in Adjust Stage 1 Parameters above).",
        )
        self.assertEqual(len(migrated_phrases), 21)
        en_phrases = i18n.load_locale_catalog("en")["phrases"]
        de_phrases = i18n.load_locale_catalog("de")["phrases"]
        zh_phrases = i18n.load_locale_catalog("zh")["phrases"]
        for phrase in migrated_phrases:
            self.assertIn(phrase, en_phrases)
            self.assertIn(phrase, de_phrases)
            self.assertIn(phrase, zh_phrases)
            self.assertNotEqual(i18n.tr_text(phrase, "zh"), phrase)
            if phrase not in ("Clinical", "Neutral"):
                self.assertNotEqual(i18n.tr_text(phrase, "de"), phrase)

        for bad_json in (
            "[]",
            json.dumps({"literal_exact": {"A": "B"}}),
            json.dumps({"phrases": ["not_a_dict"]}),
        ):
            with self.assertRaises(ValueError):
                i18n.validate_locale_catalog_schema(bad_json)
        with self.assertRaises(ValueError):
            i18n._parse_locale_json(json.dumps({"unknown_section": {}}))

        # Verify audit_localization catches unknown catalog sections & st.metric
        with tempfile.TemporaryDirectory() as tmp_d:
            bad_loc = Path(tmp_d)
            for lc in ("en", "de", "zh"):
                (bad_loc / f"{lc}.json").write_text(
                    json.dumps({"strings": {}, "literal_exact": {"X": "Y"}}),
                    encoding="utf-8",
                )
            errs = audit_localization.validate_locale_catalogs(bad_loc)
            self.assertEqual(len(errs), 3)
            self.assertEqual(
                audit_localization.main(["--locales-dir", str(bad_loc)]), 1
            )

            view_file = Path(tmp_d) / "sample_view.py"
            view_file.write_text(
                "import streamlit as st\n"
                'st.metric("Untranslated Custom Metric XYZ", "12.3 ms", '
                'help="Untranslated Metric Tooltip XYZ")\n',
                encoding="utf-8",
            )
            with (
                patch.object(
                    audit_localization, "source_files", return_value=[view_file]
                ),
                patch.object(audit_localization, "ROOT", Path(tmp_d)),
            ):
                recs = audit_localization.inventory()
            extracted = {r["text"] for r in recs if r["direct_ui"]}
            self.assertIn("Untranslated Custom Metric XYZ", extracted)
            self.assertIn("Untranslated Metric Tooltip XYZ", extracted)

        # Real workspace localization audit must exit 0
        self.assertEqual(audit_localization.main([]), 0)

    def test_i18n_remaining_wrappers_html_dates_and_switcher(self) -> None:
        """Cover remaining branches in core/i18n.py for >=94% coverage."""
        self.assertEqual(i18n.format_ui_lang_pill("zh"), "中文")
        self.assertEqual(i18n.format_ui_lang_pill("xx"), "XX")

        class _BrokenMap(dict):
            def get(self, *_a, **_kw):
                raise RuntimeError("broken")

            def __setitem__(self, *_a):
                raise RuntimeError("readonly")

        self.assertEqual(i18n.get_ui_lang(_BrokenMap()), "en")
        self.assertEqual(i18n.set_ui_lang("de", _BrokenMap()), "de")

        self.assertEqual(
            i18n._parse_locale_json("{not valid json"),
            {"strings": {}, "phrases": {}, "patterns": {}},
        )
        self.assertEqual(
            i18n._parse_locale_json("[1, 2, 3]"),
            {"strings": {}, "phrases": {}, "patterns": {}},
        )
        pats = i18n._compile_patterns_for_json(
            json.dumps(
                {
                    "patterns": {
                        "NoPlaceholder": "Kein",
                        "{0}": "NurPlatzhalter",
                        "Compare {0} vs {0}": "Vergleiche {0} mit {0}",
                    }
                }
            )
        )
        self.assertEqual(len(pats), 1)

        self.assertEqual(
            i18n.tr("missing.test.key", default="Hello {name}", name="DBS"),
            "Hello DBS",
        )
        self.assertEqual(
            i18n.tr("missing.test.key", default="Hello {missing}", other=1),
            "Hello {missing}",
        )

        # Colon suffixes, badges, multiline, calendar dates, HTML entities
        self.assertIn(
            "：",
            i18n._format_colon_suffix("功率", ":", "**", "", "zh"),
        )
        self.assertTrue(
            i18n._format_colon_suffix("Leistung", "", "**", ":", "de").endswith(
                ":"
            )
        )
        self.assertNotEqual(
            i18n.tr_text(":blue-badge[Co-Modulation Polarity] — Active", "zh"),
            ":blue-badge[Co-Modulation Polarity] — Active",
        )
        ml_txt = "Co-Modulation Polarity  \nMulti-Band Comparison"
        self.assertIn("包络协同极性  \n", i18n.tr_text(ml_txt, "zh"))
        self.assertNotEqual(
            i18n._localize_calendar_dates("Apr 15, 2025", "de"),
            "Apr 15, 2025",
        )
        self.assertEqual(
            i18n._localize_calendar_dates("Feb 30, 2025", "de"),
            "Feb 30, 2025",
        )

        html_in = (
            '<div title="Co-Modulation Polarity">'
            "Co-Modulation Polarity&nbsp;100%</div>"
            "<script>var x = 'Co-Modulation Polarity';</script>"
        )
        html_zh = i18n.tr_html_fragment(html_in, "zh")
        self.assertIn("包络协同极性&nbsp;100%", html_zh)
        self.assertIn("var x = 'Co-Modulation Polarity';", html_zh)

        # Column config & DeltaGenerator wrappers
        df_cols = pd.DataFrame({"Co-Modulation Polarity": [1], "RawCol": [2]})
        col_cfg = i18n._localize_column_config(
            df_cols,
            {
                "c1": "Multi-Band Comparison",
                "c2": {
                    "label": "Secondary Band",
                    "help": "Prolonged Bursts",
                    "type_config": {
                        "type": "selectbox",
                        "options": [
                            "Secondary Band",
                            {"value": "v", "label": "Prolonged Bursts"},
                        ],
                    },
                },
            },
            "zh",
        )
        self.assertIsNotNone(col_cfg)

        calls: list[tuple] = []

        def _rec_fn(_self, *a, **kw):
            calls.append((a, kw))
            return kw.get("key", "ok")

        st.session_state[i18n.KEY_UI_LANG] = "zh"
        for m_nm, m_args, m_kw in (
            ("html", ("<div>Co-Modulation Polarity</div>",), {}),
            ("info", ("Co-Modulation Polarity",), {"title": "Secondary Band"}),
            ("header", (), {"body": "Co-Modulation Polarity", "help": "x"}),
            ("spinner", ("Co-Modulation Polarity",), {}),
            ("tabs", (["Co-Modulation Polarity"],), {}),
            ("tabs", (), {"tabs": ["Co-Modulation Polarity"]}),
            ("metric", ("Co-Modulation Polarity", "Secondary Band", "+1"), {}),
            (
                "metric",
                (),
                {
                    "label": "Co-Modulation Polarity",
                    "value": "Secondary Band",
                    "delta": "Prolonged Bursts",
                },
            ),
            (
                "radio",
                ("Co-Modulation Polarity", ["A", "B"]),
                {
                    "captions": ["Secondary Band", "Prolonged Bursts"],
                    "key": "r1",
                },
            ),
            (
                "selectbox",
                ("Co-Modulation Polarity", ["A"], 0, str, "sb_pos_k"),
                {},
            ),
            (
                "multiselect",
                ("Co-Modulation Polarity", ["A"]),
                {"key": "ms_k"},
            ),
            (
                "segmented_control",
                ("Co-Modulation Polarity", ["A"]),
                {"key": "sc_k"},
            ),
            ("dataframe", (df_cols,), {}),
            ("text_input", ("Co-Modulation Polarity",), {"placeholder": "x"}),
        ):
            wrapped = i18n._make_dg_wrapper(m_nm, _rec_fn)
            wrapped(object(), *m_args, **m_kw)
        self.assertEqual(len(calls), 14)

        # Switcher rendering (segmented_control + radio fallback)
        with patch.object(st, "segmented_control", return_value="de") as m_seg:
            chosen = i18n.render_ui_lang_switcher(location="sidebar")
            self.assertEqual(chosen, "de")
            cb = m_seg.call_args.kwargs["on_change"]
            st.session_state[i18n.KEY_SB_UI_LANG_WIDGET] = "zh"
            cb()
            self.assertEqual(st.session_state[i18n.KEY_UI_LANG], "zh")


class TestSessionStorePlotStyleConfigAndAssetLoader(unittest.TestCase):
    """Verify session_store, dataset fingerprint sync, plot_style, config, assets."""

    def test_dead_ecg_artifacts_removed_and_session_store_branches(
        self,
    ) -> None:
        """Verify dataset-switch note purge, dead ECG cache key removal, and session_store."""
        from controller import DataController

        self.assertNotIn("ecg_artifacts=", inspect.getsource(DataController))
        fp_state: dict = {
            session_store.KEY_CLINICIAN_NOTES: "Patient A private note",
            session_store.KEY_LFP_CACHED_PLOT_DATA: [{"x": 1}],
            session_store.KEY_MULTI_FILE_CACHE_FP: ("old.json",),
            session_store.KEY_MULTI_FILE_CACHE_STATE: {"old": True},
        }
        fp_store = session_store.SessionStateStore(fp_state)
        self.assertIn(
            session_store.KEY_CLINICIAN_NOTES,
            session_store.DATASET_SCOPED_HEAVY_KEYS,
        )
        self.assertTrue(
            fp_store.sync_dataset_fingerprint(("patient_b.json", 2048))
        )
        self.assertNotIn(session_store.KEY_CLINICIAN_NOTES, fp_state)
        self.assertNotIn(session_store.KEY_MULTI_FILE_CACHE_STATE, fp_state)
        fp_state[session_store.KEY_CLINICIAN_NOTES] = "Patient B note"
        self.assertFalse(
            fp_store.sync_dataset_fingerprint(("patient_b.json", 2048))
        )
        self.assertEqual(
            fp_state[session_store.KEY_CLINICIAN_NOTES], "Patient B note"
        )

        self.assertFalse(hasattr(session_store, "KEY_ECG_ARTIFACTS_LATEST"))
        self.assertNotIn(
            "ecg_artifacts_latest", session_store.ALL_ECG_CACHE_KEYS
        )
        state: dict = {}
        store = session_store.SessionStateStore(state)
        with self.assertRaises(TypeError):
            store.set_ecg_cache(  # type: ignore[call-arg]
                full_cache_key="k1",
                upstream_sig="s1",
                cleaned_records=[],
                diagnostics={},
                ecg_artifacts={},
            )

        # Array & shallow-clone helpers
        self.assertIsNone(session_store.as_readonly_float64_array(None))
        rw_arr = np.array([1.0, 2.0], dtype=np.float64)
        ro_view = session_store.as_readonly_float64_array(rw_arr)
        self.assertFalse(ro_view.flags.writeable)
        self.assertIs(session_store.as_readonly_float64_array(ro_view), ro_view)
        f_arr = np.asfortranarray(np.array([[1, 2], [3, 4]], dtype=np.int32))
        self.assertFalse(
            session_store.as_readonly_float64_array(f_arr).flags.writeable
        )
        self.assertEqual(session_store.as_readonly_float64_array([]).size, 0)
        self.assertEqual(
            session_store.as_readonly_float64_array(["not_num"]), ["not_num"]
        )
        self.assertEqual(session_store.as_readonly_float64_array("raw"), "raw")

        self.assertEqual(session_store.clone_timedomain_records_shallow([]), [])
        cloned_rw = session_store.clone_timedomain_records_shallow(
            [
                "non_dict",  # type: ignore[list-item]
                {
                    "key": "k0",
                    "TimeDomainData": [1.0, 2.0],
                    "extra": 5,
                    "CH0": {
                        "TimeDomainData": np.array([1.0, 2.0]),
                        "Integrity": {"ok": True},
                        "PairedLfp": {"points": [1, 2]},
                        "Meta": {"a": 1},
                        "Scalar": 9,
                    },
                },
            ],
            compact_readonly=False,
        )
        self.assertEqual(cloned_rw[0], "non_dict")
        self.assertEqual(
            session_store.compact_json_timedomain_buffers("bad"),  # type: ignore[arg-type]
            "bad",
        )
        compacted = session_store.compact_json_timedomain_buffers(
            {
                "BrainSenseTimeDomain": [{"TimeDomainData": [1.0, 2.0]}],
                "IndefiniteStreaming": "not_list",
            }
        )
        self.assertFalse(
            compacted["BrainSenseTimeDomain"][0][
                "TimeDomainData"
            ].flags.writeable
        )

        # Widget configs & caches
        state.update(
            {
                "bs_template_mode_seg": "Windowed",
                "bs_ch_decision_0-2": "Apply PATS",
                "bs_stim_method_seg": "Notch Filter",
                "bs_stim_freq_mode_seg": "Manual",
                "bs_parrm_dir": "Past Only",
                "bs_stim_ch_dec_0-2": "Apply",
                "bs_parrm_peaks_0-2": ["130.0 Hz (Peak)", "invalid Hz"],
            }
        )
        pats_cfg = store.read_pats_widget_config("bs")
        self.assertEqual(pats_cfg.template_mode, "windowed")
        self.assertIn("apply_subtraction", pats_cfg.to_dict())
        stim_cfg = store.read_stim_artifact_widget_config("bs")
        self.assertEqual(stim_cfg.direction, "past")
        self.assertEqual(stim_cfg.selected_peaks_by_channel["0-2"], [130.0])
        self.assertIn("selected_peaks_by_channel", stim_cfg.to_dict())
        state["bs_parrm_dir"] = "Future Only"
        self.assertEqual(
            store.read_stim_artifact_widget_config("bs").direction, "future"
        )
        # Cover st.data_editor checkbox overlay branches on SessionStateStore
        state["bs_ecg_table_active_key"] = "bs_ecg_tbl_v0"
        state["bs_ecg_table_row_keys"] = ["0-2", "1-3"]
        state["bs_ecg_tbl_v0"] = "not_a_dict"
        self.assertIsNotNone(store.read_pats_widget_config("bs"))
        state["bs_ecg_tbl_v0"] = {
            "edited_rows": {
                "0": {"Apply PATS": False},
                "1": {"Apply PATS": True},
                "2": {"Apply PATS": True},
                "3": "bad_patch",
                "4": {"OtherCol": 1},
            }
        }
        pats_ov = store.read_pats_widget_config("bs")
        self.assertFalse(pats_ov.channel_decisions["0-2"])
        self.assertTrue(pats_ov.channel_decisions["1-3"])
        state["bs_parrm_table_active_key"] = "bs_parrm_tbl_v0"
        state["bs_parrm_table_row_keys"] = ["0-2"]
        state["bs_parrm_tbl_v0"] = {
            "edited_rows": {"0": {"Apply PARRM": False}}
        }
        stim_ov = store.read_stim_artifact_widget_config("bs")
        self.assertFalse(stim_ov.channel_decisions["0-2"])

        store.set_default_band_code("theta_4_8")
        self.assertEqual(store.get_default_band_code(), "theta_4_8")
        store.set_multi_file_cache(("fp1",), {"ok": 1})
        self.assertEqual(store.get_multi_file_cache(("fp1",)), {"ok": 1})
        self.assertIsNone(store.get_multi_file_cache(("fp2",)))
        store.set_lfp_timeline_cache(("tl1",), [{"a": 1}])
        self.assertEqual(store.get_lfp_timeline_cache(("tl1",)), [{"a": 1}])
        self.assertIsNone(store.get_lfp_timeline_cache(("tl2",)))
        store.clear_timeline_figure_cache()

        store.set_ecg_cache(
            full_cache_key="ek",
            upstream_sig="us1",
            cleaned_records=[{"key": "r0"}],
            diagnostics={"hr": 72},
            gate_summaries={"g": 1},
            settings_key="sk",
        )
        self.assertIsNotNone(store.get_ecg_cache_if_valid("ek", "us1"))
        self.assertIsNone(store.get_ecg_cache_if_valid("ek", "wrong_sig"))
        store.clear_ecg_cache()

        store.set_stim_cache(
            full_cache_key="stk",
            upstream_sig="sus1",
            cleaned_records=[{"key": "r0"}],
            diagnostics={"f0": 130.0},
            settings_key="ssk",
        )
        self.assertIsNotNone(store.get_stim_cache_if_valid("stk", "sus1"))
        self.assertIsNone(store.get_stim_cache_if_valid("stk", "wrong"))
        store.clear_stim_cache()

    def test_plot_style_config_config_py_and_asset_loader_full_coverage(
        self,
    ) -> None:
        """Exercise plot_style.py, config.py, and asset_loader.py >=95%."""
        # 1. core/plot_style.py
        self.assertEqual(plot_style._clamp_float("bad", 1.5, (0.5, 3.0)), 1.5)
        self.assertEqual(
            plot_style._clamp_float(float("inf"), 1.5, (0.5, 3.0)),
            1.5,
        )
        base_ps = plot_style.PlotStyleConfig.from_mapping(None)
        custom_ps = plot_style.PlotStyleConfig.from_mapping(
            {
                "default_colorscale": "Viridis",
                "colorblind_safe": "true",
                "marker_scale": 1.42,
                "fooof_cf_marker_min_px": 9.0,
                "fooof_cf_marker_max_px": 5.0,
            },
            base=base_ps,
        )
        self.assertTrue(custom_ps.colorblind_safe)
        self.assertEqual(custom_ps.effective_colorscale, "Cividis")
        self.assertEqual(custom_ps.preset, "Custom")
        self.assertEqual(custom_ps.fooof_cf_marker_max_px, 9.0)
        self.assertIsInstance(custom_ps.cache_token(), tuple)
        pres_ps = plot_style.PlotStyleConfig.from_mapping(
            {
                "preset": "Presentation",
                **plot_style.PLOT_STYLE_PRESET_SCALES["Presentation"],
            },
            base=custom_ps,
        )
        self.assertEqual(pres_ps.preset, "Presentation")
        for nw in (20, 80, 300):
            b_tup = pres_ps.compute_fooof_cf_marker_bounds(
                nw, include_global_scale=(nw != 80)
            )
            self.assertEqual(len(b_tup), 3)

        with tempfile.TemporaryDirectory() as tmp_d:
            cfg_file = Path(tmp_d) / "plot_settings.json"
            cfg_file.write_text(
                json.dumps(pres_ps.to_dict(), indent=2), encoding="utf-8"
            )
            with patch.dict(
                os.environ,
                {"COMMONSENSE_PLOT_SETTINGS_PATH": str(cfg_file)},
                clear=False,
            ):
                plot_style.load_bundled_plot_style_defaults.cache_clear()
                plot_style.load_startup_plot_style_config.cache_clear()
                loaded_ps = plot_style.load_startup_plot_style_config()
                self.assertEqual(loaded_ps.preset, "Presentation")
        plot_style.load_bundled_plot_style_defaults.cache_clear()
        plot_style.load_startup_plot_style_config.cache_clear()

        with (
            patch.dict(
                os.environ,
                {"COMMONSENSE_PLOT_SETTINGS_PATH": "", "APPDATA": "/tmp/app"},
                clear=False,
            ),
            patch.object(sys, "frozen", True, create=True),
            patch("core.plot_style.Path", type(Path("."))),
            patch("core.plot_style.os.name", "nt"),
        ):
            win_paths = plot_style.resolve_user_plot_settings_paths()
            self.assertEqual(len(win_paths), 2)

        ps_state: dict = {
            plot_style.KEY_PLOT_STYLE_STATE: {"marker_scale": 1.3}
        }
        hydrated = plot_style.get_active_plot_style(ps_state)
        self.assertAlmostEqual(hydrated.marker_scale, 1.3)
        plot_style.set_colorblind_safe_mode(True, state=ps_state)
        self.assertTrue(plot_style.is_colorblind_safe_active(ps_state))
        plot_style.set_colorblind_safe_mode(True, state=ps_state)

        self.assertEqual(
            plot_style.resolve_seeded_colorscale_index(
                "w0", [], state=ps_state
            ),
            0,
        )
        opts = ["Turbo", "Viridis", "Cividis"]
        ps_seed: dict = {}
        idx0 = plot_style.resolve_seeded_colorscale_index(
            "cmap_w", opts, fallback_palette="Viridis", state=ps_seed
        )
        self.assertEqual(opts[idx0], "Viridis")
        ps_seed["cmap_w"] = "Viridis"
        plot_style.set_colorblind_safe_mode(True, state=ps_seed)
        idx1 = plot_style.resolve_seeded_colorscale_index(
            "cmap_w", opts, fallback_palette="Viridis", state=ps_seed
        )
        self.assertEqual(opts[idx1], "Cividis")

        # apply_plot_style_to_figure across array/tuple marker sizes & opacities
        plot_style.apply_plot_style_to_figure(None, pres_ps)
        fig_ps = go.Figure(
            data=[
                go.Scatter(
                    x=[1, 2, 3],
                    y=[4, 5, 6],
                    mode="lines+markers",
                    line={"width": 2.0},
                    marker={
                        "size": np.array([5.0, 7.0, 9.0]),
                        "opacity": 1.0,
                    },
                ),
                go.Scatter(
                    x=[1, 2],
                    y=[2, 3],
                    mode="markers",
                    marker={"size": (4.0, 6.0), "opacity": 0.6},
                ),
                go.Scatter(
                    x=[1],
                    y=[1],
                    mode="markers",
                    marker={"size": 6.0, "opacity": None},
                ),
            ]
        )
        fig_ps.update_layout(font={"size": 13})
        # Default global scales on uncached figure -> fast return
        plot_style.apply_plot_style_to_figure(
            fig_ps, plot_style.PlotStyleConfig()
        )
        # Non-default scales -> snapshots & scales all traces
        plot_style.apply_plot_style_to_figure(fig_ps, pres_ps)
        # Add trace -> triggers trace-count mismatch re-snapshot
        fig_ps.add_trace(go.Scatter(x=[0], y=[0], mode="lines"))
        plot_style.apply_plot_style_to_figure(
            fig_ps, plot_style.PlotStyleConfig()
        )

        # 2. core/config.py
        self.assertIsNone(config.resolve_lead_spec(None))
        self.assertIsNone(config.resolve_lead_spec("LeadModelDef.UNKNOWN"))
        self.assertIsNone(config.resolve_lead_spec("UNLISTED_LEAD"))
        self.assertEqual(config.resolve_lead_spec("3391").code, "3391")  # type: ignore[union-attr]

        self.assertEqual(config.format_dbs_target(None), "")
        self.assertEqual(
            config.format_dbs_target("LeadLocationDef.UNKNOWN"), ""
        )
        self.assertEqual(config.format_dbs_target("LeadLocationDef.STN"), "STN")
        self.assertEqual(config.format_dbs_diagnosis(None), "")
        self.assertEqual(config.format_dbs_diagnosis("DiagnosisDef.NONE"), "")
        self.assertEqual(
            config.format_dbs_diagnosis("DiagnosisDef.ParkinsonsDisease"),
            "Parkinson's Disease",
        )
        self.assertEqual(
            config.format_dbs_diagnosis("DiagnosisDef.TouretteSyndrome"),
            "Tourette Syndrome",
        )

        for hz_val in (2.0, 6.0, 10.0, 16.0, 26.0, 70.0):
            self.assertTrue(
                config.classify_oscillation_band(hz_val, short=True)
            )
            self.assertTrue(
                config.classify_oscillation_band(hz_val, short=False)
            )

        for tok in (
            None,
            "beta_13_30",
            "Low-Beta (13–20 Hz)",
            "13-35 Hz",
            "4-12 Hz",
            "4-8 Hz",
            "60-90 Hz",
            "Custom Band",
            "unrecognized",
        ):
            self.assertIsInstance(
                config.resolve_biomarker_band_spec(tok),
                config.BiomarkerBandSpec,
            )

        self.assertEqual(config.infer_default_band_code(None), "beta_13_30")
        self.assertEqual(
            config.infer_default_band_code(
                {"LeadConfiguration": ["bad", {"LeadLocation": "ALIC"}]}
            ),
            "theta_alpha_4_12",
        )
        self.assertEqual(
            config.infer_default_band_code(
                {"LeadConfiguration": [{"Model": "3391"}]}
            ),
            "theta_alpha_4_12",
        )
        self.assertEqual(
            config.infer_default_band_code(
                {"LeadConfiguration": [{"LeadLocation": "VIM"}]}
            ),
            "theta_4_8",
        )
        with patch.dict(
            os.environ,
            {"COMMONSENSE_BUG_WEBHOOK_URL": "http://not-https.example"},
            clear=False,
        ):
            with patch.object(config, "BUG_REPORT_WEBHOOK_URL", ""):
                self.assertEqual(config.resolve_bug_report_webhook_url(), "")

        # 3. core/asset_loader.py
        with patch.object(sys, "_MEIPASS", "/tmp/fake_meipass", create=True):
            miss_p = asset_loader.resolve_asset_path("nonexistent_xyz.txt")
            self.assertIn("fake_meipass", miss_p)
        with self.assertRaises(FileNotFoundError):
            asset_loader.load_asset_text("nonexistent_xyz.txt")
        with self.assertRaises(FileNotFoundError):
            asset_loader.load_html_fragments("nonexistent_xyz.html")

        with patch(
            "core.asset_loader.load_asset_text", return_value="if (a < b) {}"
        ):
            with self.assertRaises(ValueError):
                asset_loader.load_js_script_block(
                    "bad.js", verify_dompurify_safe=True
                )
            ok_js = asset_loader.load_js_script_block(
                "ok.js", verify_dompurify_safe=False
            )
            self.assertIn("<script>", ok_js)

        self.assertIn(
            "<style>",
            asset_loader.load_css_style_block("styles/clinical_theme.css"),
        )
        banner_h = asset_loader.render_loading_banner_html("<script>x</script>")
        self.assertIn("&lt;script&gt;", banner_h)
        err_card = asset_loader.render_error_boundary_card_html(
            title="<b>Err</b>",
            body_message="Body",
            report_id="ERR-000001",
        )
        self.assertIn("ERR-000001", err_card)

    def test_remaining_branches_for_95_percent_core_and_entrypoint_targets(
        self,
    ) -> None:
        """Push entrypoint, plot_style, diagnostics, i18n, exporter >=95%."""
        from importlib import metadata as importlib_metadata

        orig_out, orig_err = sys.stdout, sys.stderr
        try:
            import entrypoint
        finally:
            sys.stdout, sys.stderr = orig_out, orig_err

        # A. entrypoint.py exhausted port search fallback
        busy_sock = MagicMock()
        busy_sock.__enter__.return_value.connect_ex.return_value = 0
        with patch("entrypoint.socket.socket", return_value=busy_sock):
            self.assertEqual(entrypoint.find_available_port(8501, 2), 8501)

        # B. core/config.py & core/session_store.py remaining branches
        self.assertEqual(
            config.resolve_biomarker_band_spec("Beta (13–30 Hz)").code,
            "beta_13_30",
        )
        self.assertEqual(
            config.infer_default_band_code(
                {
                    "PatientInformation": {"Final": {"Diagnosis": "Epilepsy"}},
                    "LeadConfiguration": {
                        "Final": [{"Model": "B33005", "LeadLocation": "ANT"}]
                    },
                }
            ),
            "theta_4_8",
        )
        self.assertEqual(
            config.infer_default_band_code(
                {
                    "PatientInformation": {"Final": {"Diagnosis": "Parkinson"}},
                    "LeadConfiguration": {"Final": [{"LeadLocation": "STN"}]},
                }
            ),
            "beta_13_30",
        )
        with patch.dict(
            os.environ,
            {"COMMONSENSE_BUG_WEBHOOK_URL": "https://example.org/hook"},
            clear=False,
        ):
            self.assertEqual(
                config.resolve_bug_report_webhook_url(),
                "https://example.org/hook",
            )

        ss_extra: dict = {
            "f1_template_mode_seg": "Aggressive",
            "f2_template_mode_seg": "Continuous (Default)",
            "f1_parrm_dir": "both",
        }
        store_ex = session_store.SessionStateStore(ss_extra)
        self.assertEqual(
            store_ex.read_pats_widget_config("f1").template_mode, "aggressive"
        )
        self.assertEqual(
            store_ex.read_pats_widget_config("f2").template_mode, "continuous"
        )
        self.assertEqual(
            store_ex.read_stim_artifact_widget_config("f1").direction, "both"
        )
        self.assertIsNone(store_ex.get_ecg_cache_if_valid("missing"))
        self.assertIsNone(store_ex.get_stim_cache_if_valid("missing"))

        # C. core/plot_style.py remaining branches
        with tempfile.TemporaryDirectory() as tmp_ps:
            cwd_cfg = Path(tmp_ps) / "plot_settings.json"
            cwd_cfg.write_text("{bad json", encoding="utf-8")
            with (
                patch.dict(
                    os.environ,
                    {"COMMONSENSE_PLOT_SETTINGS_PATH": ""},
                    clear=False,
                ),
                patch("core.plot_style.Path.cwd", return_value=Path(tmp_ps)),
            ):
                self.assertIn(
                    cwd_cfg, plot_style.resolve_user_plot_settings_paths()
                )
                plot_style.load_bundled_plot_style_defaults.cache_clear()
                plot_style.load_startup_plot_style_config.cache_clear()
                self.assertEqual(
                    plot_style.load_startup_plot_style_config().preset,
                    "Clinical",
                )
        with patch("builtins.open", side_effect=OSError("missing")):
            plot_style.load_bundled_plot_style_defaults.cache_clear()
            plot_style.load_startup_plot_style_config.cache_clear()
            self.assertEqual(
                plot_style.load_bundled_plot_style_defaults().preset, "Clinical"
            )
        plot_style.load_bundled_plot_style_defaults.cache_clear()
        plot_style.load_startup_plot_style_config.cache_clear()

        st.session_state.pop(plot_style.KEY_PLOT_STYLE_STATE, None)
        self.assertIsInstance(
            plot_style.get_active_plot_style(None), plot_style.PlotStyleConfig
        )
        plot_style.set_active_plot_style(plot_style.PlotStyleConfig(), None)
        self.assertEqual(
            plot_style.resolve_seeded_colorscale_index(
                "w_none", ["Cividis"], state=None
            ),
            0,
        )

        class _BrokenMapping:
            def get(self, _k):
                raise RuntimeError("broken")

            def __contains__(self, _k):
                raise RuntimeError("broken")

            def __setitem__(self, _k, _v):
                raise TypeError("readonly")

        bm = _BrokenMapping()
        self.assertIsInstance(
            plot_style.get_active_plot_style(bm),  # type: ignore[arg-type]
            plot_style.PlotStyleConfig,
        )
        plot_style._safe_set_state(bm, "k", 1)  # type: ignore[arg-type]
        self.assertEqual(
            plot_style.resolve_seeded_colorscale_index(
                "w_bm",
                ["Turbo"],
                fallback_palette="NotInOpts",
                state=bm,  # type: ignore[arg-type]
            ),
            0,
        )

        class _SlotFig:
            __slots__ = ("data", "layout")

            def __init__(self):
                self.data = [
                    SimpleNamespace(
                        mode="markers",
                        line=SimpleNamespace(width=1.5),
                        marker=SimpleNamespace(size=6.0, opacity=None),
                    ),
                    SimpleNamespace(
                        mode="markers",
                        line=None,
                        marker=SimpleNamespace(size=5.0, opacity=0.5),
                    ),
                ]
                self.layout = SimpleNamespace(font=SimpleNamespace(size=12))

            def update_layout(self, **_kwargs):
                return None

        slot_fig = _SlotFig()
        scaled_cfg = plot_style.PlotStyleConfig(
            marker_scale=1.25,
            marker_opacity=0.70,
            line_width_scale=1.2,
            font_scale=1.15,
        )
        plot_style.apply_plot_style_to_figure(slot_fig, scaled_cfg)
        plot_style.apply_plot_style_to_figure(
            slot_fig, plot_style.PlotStyleConfig()
        )

        # Eviction, stale weakref, trace count change, and raising update_layout
        real_f = go.Figure(
            data=[
                go.Scatter(
                    x=[1],
                    y=[2],
                    mode="markers",
                    marker={"size": 6, "opacity": None},
                )
            ]
        )
        dead_tmp = go.Figure()
        dead_w = weakref.ref(dead_tmp)
        del dead_tmp
        gc.collect()
        plot_style._FIG_BASE_REGISTRY[id(real_f)] = {"weak_ref": dead_w}
        plot_style.apply_plot_style_to_figure(
            real_f, scaled_cfg, skip_marker_scale=True
        )
        f_second = go.Figure(data=[go.Scatter(x=[0], y=[1])])
        plot_style.apply_plot_style_to_figure(f_second, scaled_cfg)
        del f_second
        gc.collect()
        real_f.add_trace(go.Scatter(x=[2], y=[3]))
        plot_style.apply_plot_style_to_figure(real_f, scaled_cfg)
        plot_style.apply_plot_style_to_figure(
            real_f, plot_style.PlotStyleConfig()
        )

        class _ErrFig:
            data = ()
            layout = SimpleNamespace(font=SimpleNamespace(size=12))

            def update_layout(self, **_kw):
                raise ValueError("bad layout")

        plot_style.apply_plot_style_to_figure(_ErrFig(), scaled_cfg)

        # D. core/diagnostics.py remaining branches
        with patch("core.diagnostics.Path.mkdir", side_effect=OSError("ro")):
            self.assertIsNone(diagnostics.resolve_live_trace_dir())
            self.assertIsNone(
                diagnostics._atomic_write_trace_json("x.json", {"a": 1})
            )
            self.assertIsNone(
                diagnostics.load_recent_hang_trace(
                    session_trace_id="abcd1234ef56"
                )
            )
        with tempfile.TemporaryDirectory() as tmp_tr:
            with patch.dict(
                os.environ, {"COMMONSENSE_TRACE_DIR": tmp_tr}, clear=False
            ):
                sid = "abcd1234ef56"
                self.assertIsNone(
                    diagnostics.load_recent_hang_trace(session_trace_id=sid)
                )
                hang_p = Path(tmp_tr) / f"last_hang_trace_{sid}.json"
                hang_p.write_text("{invalid", encoding="utf-8")
                self.assertIsNone(
                    diagnostics.load_recent_hang_trace(session_trace_id=sid)
                )
                hang_p.write_text(
                    json.dumps({"ok": 1, "session_trace_id": sid}),
                    encoding="utf-8",
                )
                os.utime(hang_p, (time.time() - 9999, time.time() - 9999))
                self.assertIsNone(
                    diagnostics.load_recent_hang_trace(
                        max_age_sec=10.0, session_trace_id=sid
                    )
                )
                with patch(
                    "core.diagnostics.Path.write_text",
                    side_effect=OSError("disk full"),
                ):
                    self.assertIsNone(
                        diagnostics._atomic_write_trace_json("f.json", {"a": 1})
                    )

        with patch.object(sys, "_current_frames", None):
            self.assertEqual(diagnostics.extract_scrubbed_thread_stack(1), [])
        with patch.object(
            sys, "_current_frames", side_effect=RuntimeError("err")
        ):
            self.assertEqual(diagnostics.extract_scrubbed_thread_stack(1), [])

        self.assertEqual(diagnostics._rle_packet_sizes(None), ([], 0))
        self.assertEqual(diagnostics._rle_packet_sizes("bad,nan_s"), ([], 0))
        self.assertFalse(
            diagnostics.build_zero_phi_repro_skeleton(None)["available"]
        )

        rich_skel_model = SimpleNamespace(
            json_data={
                "LeadConfiguration": [
                    "skip",
                    {"Hemisphere": "Left", "Model": "", "Target": "STN"},
                ],
                "BrainSenseLfp": [{"LfpData": [1, 2, 3]}],
                "BrainSenseTimeDomain": [
                    "skip",
                    *[
                        {
                            "Channel": "ZERO_TWO_LEFT",
                            "TimeDomainData": None if i == 0 else [1.0, 2.0],
                        }
                        for i in range(11)
                    ],
                ],
                "IndefiniteStreaming": [
                    {"Channel": "ONE_THREE_LEFT", "TimeDomainData": [1.0, 2.0]}
                    for _ in range(12)
                ],
                "DiagnosticData": {
                    "LFPTrendLogs": {"bad": "skip", "Left": {"d1": [1, 2]}}
                },
                "Impedance": [
                    "skip",
                    {
                        "ImpedanceStatus": "OK",
                        "Hemisphere": [
                            "skip",
                            {"SessionImpedance": "skip"},
                            {
                                "SessionImpedance": {
                                    "Monopolar": [
                                        "skip",
                                        {"ResultValue": 120},
                                        {"ResultValue": 5500},
                                        {"ResultValue": ">10000"},
                                    ],
                                    "Bipolar": [],
                                }
                            },
                        ],
                    },
                ],
            }
        )
        r_skel = diagnostics.build_zero_phi_repro_skeleton(rich_skel_model)
        self.assertEqual(len(r_skel["streams"]), 20)
        self.assertEqual(r_skel["impedance_visits"][0]["n_short"], 1)
        self.assertEqual(r_skel["impedance_visits"][0]["n_high"], 2)

        with patch.object(
            importlib_metadata,
            "version",
            side_effect=importlib_metadata.PackageNotFoundError("fooof"),
        ):
            env_info = diagnostics._collect_runtime_environment()
            self.assertEqual(env_info["packages"]["numpy"], "not-installed")

        self.assertEqual(
            diagnostics._extract_sanitized_frames(ValueError("no tb")),
            [],
        )
        with patch.dict(
            sys.modules,
            {
                "__main__": SimpleNamespace(
                    __file__="/x/deployment/dbs-json/m.py"
                )
            },
        ):
            self.assertEqual(
                diagnostics._detect_execution_mode(),
                "deployment_bundle",
            )

        # E. core/i18n.py remaining branches
        i18n.load_locale_catalog("unsupported_xx")
        with patch(
            "core.i18n.load_asset_text", side_effect=FileNotFoundError("no")
        ):
            self.assertEqual(i18n.load_locale_catalog("de")["strings"], {})
            self.assertEqual(i18n.load_locale_catalog("en")["strings"], {})
            self.assertEqual(i18n._get_compiled_patterns("de"), ())
        self.assertEqual(i18n._get_compiled_patterns("en"), ())
        self.assertEqual(
            i18n._compile_patterns_for_json(json.dumps({"patterns": {}})),
            (),
        )
        pats_edge = i18n._compile_patterns_for_json(
            json.dumps(
                {
                    "patterns": {
                        "NoPlaceholder": "Kein",
                        "{0}": "{0}",
                        "Echo {0} and {0}": "Echo {0} und {0}",
                    }
                }
            )
        )
        self.assertEqual(len(pats_edge), 1)

        self.assertIsNone(i18n.localize_plotly_figure(None, "zh"))
        hm_fig = go.Figure(
            data=[
                go.Heatmap(
                    z=[[1, 2], [3, 4]],
                    hovertemplate="Raw Signal",
                    colorbar={"title": {"text": "Power"}},
                )
            ]
        )
        i18n.localize_plotly_figure(hm_fig, "zh")
        other_hm = go.Figure(
            data=[go.Scatter(x=[0], y=[1], name="Raw", hovertext="Raw Signal")]
        )
        i18n.localize_plotly_figure(other_hm, "zh")
        del other_hm
        i18n._prune_dead_i18n_fig_entries()
        hm_fig.data = ()
        i18n.localize_plotly_figure(hm_fig, "de")

        class _NoWeakLayoutFig:
            __slots__ = ("data", "layout")

            def __init__(self):
                self.layout = SimpleNamespace(
                    title=SimpleNamespace(text="Raw Signal"),
                    legend=None,
                    annotations=(),
                    to_plotly_json=lambda: {"xaxis": {"title": "Time (s)"}},
                    xaxis=SimpleNamespace(
                        title=SimpleNamespace(text="Time (s)")
                    ),
                )
                self.data = ()

        i18n.localize_plotly_figure(_NoWeakLayoutFig(), "zh")

        class _BadColsDf:
            columns = 123  # non-iterable triggers TypeError in _localize_column_config

        i18n._localize_column_config(_BadColsDf(), {"c": "Clinical"}, "zh")
        st.session_state["opt_k"] = "A"
        st.session_state["_i18n_option_languages"] = {"opt_k": "zh"}
        i18n._refresh_option_widget_language((), {"key": None}, "de")
        i18n._refresh_option_widget_language((), {"key": "opt_k"}, "de")

        st.session_state[i18n.KEY_UI_LANG] = "en"
        en_wrap = i18n._make_dg_wrapper("markdown", lambda _s, *a, **k: (a, k))
        en_wrap(object(), "Clinical")
        st.session_state[i18n.KEY_UI_LANG] = "zh"
        for m_name, kw_in in (
            (
                "markdown",
                {
                    "body": "<div>Clinical</div>",
                    "unsafe_allow_html": True,
                    "help": "Positive",
                },
            ),
            ("expander", {"label": "Clinical", "help": "Positive"}),
            ("tabs", {"tabs": ["Clinical", "Positive"], "default": "Clinical"}),
        ):
            i18n._make_dg_wrapper(m_name, lambda _s, *a, **k: None)(
                object(), **kw_in
            )
        st.session_state[i18n.KEY_UI_LANG] = "en"

        # F. core/report_exporter.py remaining branches (snapshot bytes, LFP/GH, EMR)
        exp_cls = report_exporter.ClinicalReportExporter
        raw_p = {
            "BrainSenseLfp": [
                "skip",
                {
                    "FirstPacketDateTime": "2025-01-01T10:00:00Z",
                    "Channel": "ZERO_ONE_LEFT",
                    "LfpData": [{"TicksInMs": 0}],
                },
            ],
            "GroupHistory": [
                {"SessionDate": "2025-01-01T10:00:00Z"},
                {"SessionDate": "2025-02-01T10:00:00Z"},
            ],
            "Impedance": [{"ImpedanceStatus": "OK"}],
        }
        pr_ctx = {
            "selected_data": ["BrainSense LFP", "Group History", "Impedance"],
            "brainsense_lfp_selected_records": pd.DataFrame(
                [
                    {
                        "Date Time": "2025-01-01T10:00:00Z",
                        "Channel": report_exporter.DataProcessor.transform_channel(
                            "ZERO_ONE_LEFT"
                        ),
                    }
                ]
            ),
            "group_history_selected_records": pd.DataFrame(
                [{"Date Time": "2025-01-01T10:00:00Z"}]
            ),
        }
        pr_out = exp_cls.build_pruned_dataset(raw_p, pd.DataFrame(), pr_ctx)
        self.assertEqual(len(pr_out["BrainSenseLfp"]), 1)
        self.assertEqual(len(pr_out["GroupHistory"]), 1)

        snap_model = SimpleNamespace(
            build_pruned_dataset=lambda ctx: exp_cls.build_pruned_dataset(
                raw_p, pd.DataFrame(), ctx
            ),
            loaded_file_names=["visit1.json"],
            patient_info={"Diagnosis": "PD"},
            dev_info={"IPG": "Percept"},
            akku_info={"Battery": "98%"},
            lead_config_info={"Left": "B33005"},
            session_integrity_report={"complete": True},
        )
        snap_bytes = exp_cls.build_snapshot_export_bytes(
            model=snap_model,
            export_context=pr_ctx,
            ui_state={"band": "beta"},
            aggrid_selected_rows={"tbl": [{"id": 1}]},
            clinician_notes="Snapshot note",
        )
        snap_json = json.loads(snap_bytes.decode("utf-8"))
        self.assertEqual(
            snap_json["_dbs_app_snapshot_meta"]["clinician_notes"],
            "Snapshot note",
        )

        # EMR note with empty therapy group + lfp_timeline zone residency
        emr_empty_model = SimpleNamespace(
            get_clinical_sidebar_summary=lambda: {
                "patient": {"clinician_notes": "Fallback pat note"},
                "therapy": {"stim_status": "OFF", "active_group": None},
            },
            get_clinical_triage_alerts=lambda: {"alerts": []},
        )
        fake_zones = {
            "hemispheres": {
                "Left": {
                    "lower_threshold": 80.0,
                    "upper_threshold": 180.0,
                    "threshold_source": "Clinical",
                    "daytime_awake": {
                        "pct_above": 15.0,
                        "pct_between": 70.0,
                        "pct_below": 15.0,
                    },
                }
            }
        }
        with patch.object(
            report_exporter.DataProcessor,
            "compute_threshold_zone_residency",
            return_value=fake_zones,
        ):
            emr_note2 = exp_cls.generate_emr_clinical_note(
                model=emr_empty_model,
                export_context={
                    "precomputed_plot_data": {
                        "lfp_timeline": [{"hemi": "Left"}],
                        "mcr": {"bad": "not_a_dict"},
                    }
                },
                ui_state={
                    "mcr_tw_table_Center": [
                        "bad_row",
                        {"Contact": "0", "Effect_mA": 1.0, "SE_mA": 3.5},
                    ]
                },
                clinician_notes="",
                lang="EN",
            )
        self.assertIn("Fallback pat note", emr_note2)
        self.assertIn("70.0%", emr_note2)

        # G. Deep branch coverage for report_exporter, i18n, and diagnostics
        ev_df = pd.DataFrame(
            [
                {
                    "Date Time": "2025-01-01T10:00:00Z",
                    "Event ID": "1",
                    "Event Name": "Medication",
                }
            ]
        )
        raw_p2 = {
            "DiagnosticData": {
                "LFPTrendLogs": {
                    "HemisphereLocationDef.Left": {
                        "2025-01-01T00:00:00Z": [
                            {"DateTime": "2025-01-01T00:00:00Z"}
                        ]
                    }
                },
                "LfpFrequencySnapshotEvents": [
                    "skip",
                    {
                        "DateTime": "2025-01-01T10:00:00Z",
                        "EventID": "1",
                        "EventName": "Medication",
                    },
                    {
                        "DateTime": "2025-01-01T11:00:00Z",
                        "EventID": "2",
                        "EventName": "Dys",
                        "LfpFrequencySnapshotEvents": [{"f": 20}],
                    },
                ],
                "EventLogs": [{"Type": "Log"}],
            },
            "GroupHistory": [{"SessionDate": "2025-01-01T10:00:00Z"}],
            "LfpMontageTimeDomain": [
                "skip",
                {
                    "FirstPacketDateTime": "2025-01-01T10:00:00Z",
                    "Channel": "ZERO_ONE_LEFT",
                    "TimeDomainData": np.array([1.0, 2.0]),
                },
                {
                    "FirstPacketDateTime": "2025-02-01T10:00:00Z",
                    "Channel": "ZERO_ONE_RIGHT",
                    "TimeDomainData": [1.0],
                },
            ],
        }
        pr_ctx2 = {
            "selected_data": [
                "LFP Timeline",
                "LFP Frequency Snapshot Events",
                "BrainSense Survey",
            ],
            "lfp_timeline": {
                "selected_dates": ["2025-01-01"],
                "selected_additional_info": [
                    "Event Frequency Snapshots (All in Date Range)"
                ],
            },
            "lfp_selected_events": ev_df,
            "lfp_freq_selected_events": ev_df,
            "streaming": {
                "BrainSense Survey": {
                    "selected_records": pd.DataFrame(
                        [{"Date Time": "2025-01-01T10:00:00Z"}]
                    ),
                    "selected_channels": ["0-1-Left"],
                    "virtual_ring_enabled": True,
                }
            },
        }
        pr_out2 = exp_cls.build_pruned_dataset(raw_p2, {}, pr_ctx2)
        self.assertIn("DiagnosticData", pr_out2)
        self.assertEqual(len(pr_out2["LfpMontageTimeDomain"]), 1)

        # build_section_readonly_config_badges exhaustive modality branches
        b_tl1 = exp_cls.build_section_readonly_config_badges(
            "Chronic LFP Timeline (Trend Logs)",
            {
                "lfp_timeline": {
                    "selected_dates": [f"2025-01-0{i}" for i in range(1, 7)],
                    "show_rolling_trend": False,
                    "show_thresholds": False,
                    "use_subplots": False,
                    "outlier_threshold": 2.5,
                    "selected_additional_info": ["Circadian"],
                },
                "lfp_selected_events": ev_df,
            },
        )
        b_tl2 = exp_cls.build_section_readonly_config_badges(
            "LFP Timeline",
            {
                "lfp_timeline": {
                    "selected_dates": ["2025-01-01"],
                    "show_rolling_trend": True,
                }
            },
        )
        self.assertTrue(len(b_tl1) > 0 and len(b_tl2) > 0)

        b_st1 = exp_cls.build_section_readonly_config_badges(
            "BrainSense Streaming",
            {
                "streaming": {
                    "BrainSense Streaming": {
                        "selected_records": pd.DataFrame(
                            [
                                {"Date Time": f"2025-01-0{i}"}
                                for i in range(1, 6)
                            ]
                        ),
                        "outlier_threshold": None,
                        "stitch_enabled": True,
                        "virtual_ring_enabled": True,
                        "selected_channels": ["0-1-Left"],
                        "interval_range": (0.0, 5.0),
                        "concatenate_gaps": True,
                        "selected_denoising_methods": [],
                        "selected_additional_info": [
                            "Beta Burst & FOOOF Peak Trends"
                        ],
                        "burst_params": {"burst_duration_mode": "ms"},
                    }
                }
            },
        )
        b_st2 = exp_cls.build_section_readonly_config_badges(
            "BrainSense Streaming",
            {
                "streaming": {
                    "BrainSense Streaming": {
                        "outlier_threshold": 2.5,
                        "selected_denoising_methods": [
                            "ECG Removal",
                            "Bandpass Filter",
                        ],
                        "ecg_params": {
                            "channel_decisions": {"0-1": True, "1-2": False}
                        },
                        "bandpass_params": {
                            "low_freq": 1.0,
                            "high_freq": 90.0,
                            "filter_order": 4,
                        },
                        "selected_additional_info": [
                            "Spectrogram",
                            "Scalogram",
                            "Beta Burst & FOOOF Peak Trends",
                            "Cross-Frequency Coupling",
                        ],
                        "spectrogram_params": {
                            "nperseg": 256,
                            "noverlap": 128,
                        },
                        "scalogram_params": {"B": 1.5, "C": 1.0},
                        "burst_params": {"burst_duration_mode": "cycles"},
                        "pac2d_params": {
                            "phase_range": (4, 8),
                            "amp_range": (60, 90),
                            "n_bins": 18,
                            "n_surrogates": 50,
                        },
                        "cfc_params": {
                            "low_freq": 6,
                            "high_freq": 75,
                            "window_sec": 4.0,
                        },
                    }
                }
            },
        )
        self.assertTrue(len(b_st1) > 3 and len(b_st2) > 5)
        self.assertTrue(
            len(
                exp_cls.build_section_readonly_config_badges(
                    "LFP Frequency Snapshot Events",
                    {"lfp_freq_selected_events": ev_df},
                )
            )
            >= 1
        )
        self.assertTrue(
            len(
                exp_cls.build_section_readonly_config_badges(
                    "BrainSense LFP",
                    {
                        "brainsense_lfp_selected_records": ev_df,
                        "brainsense_lfp": {
                            "outlier_threshold": 2.5,
                            "use_subplots": False,
                        },
                    },
                )
            )
            >= 2
        )
        self.assertTrue(
            len(
                exp_cls.build_section_readonly_config_badges(
                    "Group History",
                    {"group_history_selected_records": ev_df},
                )
            )
            >= 1
        )
        self.assertTrue(
            len(exp_cls.build_section_readonly_config_badges("Impedance", {}))
            >= 1
        )

        # English HTML report EMR block + favicon fallback branch
        st.session_state[i18n.KEY_UI_LANG] = "en"
        fig_en = go.Figure(data=[go.Scatter(x=[0, 1], y=[1, 2])])
        with patch.object(
            report_exporter.DataProcessor,
            "generate_clinical_emr_note_summary",
            return_value={"emr_plain_text": "EN EMR Summary Text"},
        ):
            en_bytes1 = exp_cls.generate_readonly_html_report(
                patient_info={"Diagnosis": "PD"},
                dev_info={},
                akku_info={},
                lead_config_info={},
                export_context={"source_files": ["v1.json"]},
                captured_figures=[
                    {
                        "section": "Impedance",
                        "subsection": "Main",
                        "fig": fig_en,
                    }
                ],
                clinician_notes="Clin note EN",
                model=emr_empty_model,
            )
        self.assertIn("EN EMR Summary Text", en_bytes1.decode("utf-8"))

        orig_lat = report_exporter.load_asset_text

        def _lat_no_svg(rel_path: str) -> str:
            if rel_path == "ico/favicon.svg":
                raise FileNotFoundError("no svg")
            return orig_lat(rel_path)

        with (
            patch.object(
                report_exporter.DataProcessor,
                "generate_clinical_emr_note_summary",
                side_effect=RuntimeError("emr err"),
            ),
            patch.object(
                report_exporter, "load_asset_text", side_effect=_lat_no_svg
            ),
        ):
            en_bytes2 = exp_cls.generate_readonly_html_report(
                patient_info={},
                dev_info={},
                akku_info={},
                lead_config_info={},
                export_context={},
                captured_figures=[],
                clinician_notes="",
                model=emr_empty_model,
            )
        self.assertIn("<html", en_bytes2.decode("utf-8"))

        # i18n remaining helper branches
        self.assertEqual(i18n.normalize_ui_lang(None), "en")
        self.assertEqual(i18n.normalize_ui_lang("fr-FR"), "en")
        self.assertEqual(i18n.format_ui_lang_pill("xx"), "XX")
        self.assertEqual(i18n.tr_html_fragment("", "zh"), "")
        self.assertIs(i18n.localize_plotly_figure(fig_en, "en"), fig_en)
        fmt_fn = i18n._compose_format_func(str, "zh")
        self.assertEqual(fmt_fn("Co-Modulation Polarity"), "包络协同极性")
        self.assertIn(
            "包络协同极性", i18n.tr_text("  Co-Modulation Polarity  ", "zh")
        )

        class _ErrState(dict):
            def get(self, *_a: object, **_k: object) -> object:
                raise RuntimeError("bad get")

            def __setitem__(self, _k: object, _v: object) -> None:
                raise RuntimeError("bad set")

        self.assertEqual(i18n.get_ui_lang(_ErrState()), "en")
        self.assertEqual(i18n.set_ui_lang("de", _ErrState()), "de")
        self.assertIn(
            "包络协同极性",
            i18n.tr_text("\n  Co-Modulation Polarity  \n", "zh"),
        )
        self.assertIn(
            "包络协同极性",
            i18n.tr_text("Co-Modulation Polarity  \nRaw Signal", "zh"),
        )
        cal_str = i18n._localize_calendar_dates(
            "February 30, 2025 and March 15, 2025", "de"
        )
        self.assertIn("February 30, 2025", cal_str)
        frag_zh = i18n.tr_html_fragment(
            '<div title="123" aria-label="UnchangedToken999">123</div>'
            "<div>Co-Modulation Polarity&nbsp;123</div>"
            "<div>123&nbsp;456</div>",
            "zh",
        )
        self.assertIn("包络协同极性", frag_zh)
        fake_st_radio = SimpleNamespace(
            session_state={i18n.KEY_UI_LANG: "en"},
            radio=lambda *_a, **_k: "de",
        )
        with patch.object(i18n, "st", fake_st_radio):
            self.assertEqual(i18n.render_ui_lang_switcher("top"), "de")
        st.session_state[i18n.KEY_UI_LANG] = "en"

        # diagnostics remaining branches
        self.assertEqual(
            diagnostics.collect_sensitive_terms_from_model(None), ()
        )
        self.assertFalse(diagnostics._is_collectible_phi_token("a"))
        self.assertFalse(diagnostics._is_collectible_phi_token("--"))
        self.assertFalse(
            diagnostics._is_collectible_phi_token("12", is_subpart=True)
        )
        self.assertNotIn(
            "abc",
            diagnostics.scrub_zero_phi_text(
                "val abc end", sensitive_terms=("", "abc")
            ),
        )
        self.assertFalse(diagnostics.has_active_streamlit_script_ctx())
        self.assertFalse(diagnostics.is_active_streamlit_fragment_rerun())
        fake_sr = SimpleNamespace(
            get_script_run_ctx=lambda **_k: SimpleNamespace(
                fragment_ids_this_run=["frag1"]
            )
        )
        with patch("importlib.import_module", return_value=fake_sr):
            self.assertTrue(diagnostics.has_active_streamlit_script_ctx())
            self.assertTrue(diagnostics.is_active_streamlit_fragment_rerun())
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("COMMONSENSE_TRACE_DIR", None)
            self.assertIsNone(
                diagnostics.FlightRecorder({}).persist_live_trace(force=False)
            )
        with patch("importlib.import_module", side_effect=ImportError("no st")):
            self.assertFalse(diagnostics.has_active_streamlit_script_ctx())
            self.assertFalse(diagnostics.is_active_streamlit_fragment_rerun())
        self.assertEqual(
            diagnostics.summarize_stage_shapes([1, "a"])["kind"], "list"
        )
        self.assertIn(
            "nan_count",
            diagnostics.summarize_stage_shapes(np.array([1.0, np.nan, np.inf])),
        )
        self.assertEqual(
            diagnostics.summarize_stage_shapes(
                {"visits": [1], "longitudinal_rows": [1, 2]}
            )["kind"],
            "impedance_summary",
        )
        self.assertEqual(
            diagnostics.summarize_stage_shapes(
                {"CH0": {"envelope": np.array([1.0, np.nan]), "bursts": [1]}}
            )["kind"],
            "fooof_burst_map",
        )
        self.assertEqual(diagnostics._clean_hemisphere_enum("", "LEFT"), "LEFT")
        self.assertEqual(diagnostics._clean_target_enum("", "STN"), "STN")
        self.assertEqual(diagnostics._clean_status_enum("", "OK"), "OK")
        self.assertEqual(
            diagnostics._clean_device_model_enum("PERCEPTRC"), "B35300"
        )
        self.assertEqual(
            diagnostics._clean_device_model_enum("PERCEPTPC"), "B35200"
        )
        with patch.object(diagnostics, "_MAX_EPHEMERAL_REPORTS", 1):
            try:
                try:
                    raise KeyError("SecretToken99")
                except KeyError as inner_e:
                    raise RuntimeError("Outer SecretToken99") from inner_e
            except RuntimeError as chained_e:
                rep_ch = diagnostics.build_zero_phi_crash_report(
                    chained_e,
                    panel="Crash Panel",
                    model=SimpleNamespace(
                        patient_info={"Name": "SecretToken99"}
                    ),
                    recorder=None,
                )
        self.assertIn("chained_cause", rep_ch["exception"])
        self.assertNotIn("SecretToken99", json.dumps(rep_ch))

    def test_deployment_manifest_parity_rejects_missing_drifted_extra(
        self,
    ) -> None:
        """--check enforces full companion manifest parity."""
        from tools import build_deployment

        with tempfile.TemporaryDirectory() as tmp_dir:
            with patch.object(build_deployment, "DEPLOY_DIR", tmp_dir):
                out_main = build_deployment.build_deployment_bundle(
                    check_only=False
                )
                self.assertTrue(os.path.isfile(out_main))
                self.assertEqual(
                    build_deployment.build_deployment_bundle(check_only=True),
                    out_main,
                )

                # 1. Drifted companion file -> raises RuntimeError
                cfg_copy = Path(tmp_dir) / "core" / "config.py"
                orig_cfg = cfg_copy.read_bytes()
                cfg_copy.write_bytes(orig_cfg + b"\n# drifted\n")
                with self.assertRaisesRegex(RuntimeError, "drifted"):
                    build_deployment.build_deployment_bundle(check_only=True)
                cfg_copy.write_bytes(orig_cfg)

                # 2. Missing companion file -> raises RuntimeError
                cfg_copy.unlink()
                with self.assertRaisesRegex(RuntimeError, "missing"):
                    build_deployment.build_deployment_bundle(check_only=True)
                cfg_copy.write_bytes(orig_cfg)

                # 3. Extra stale file -> raises RuntimeError
                extra_f = Path(tmp_dir) / "stale_orphan.txt"
                extra_f.write_text("orphan", encoding="utf-8")
                with self.assertRaisesRegex(RuntimeError, "extra"):
                    build_deployment.build_deployment_bundle(check_only=True)
                extra_f.unlink()
                self.assertEqual(
                    build_deployment.build_deployment_bundle(check_only=True),
                    out_main,
                )

                # 4. Regression for ERR-D16EB1: bundled _get_report_exporter(),
                # standalone companion root modules (`processor.py`/`model.py`),
                # and collect_exportable_ui_state non-deepcopyable safety.
                import model as model_mod
                from core.report_exporter import ClinicalReportExporter

                sentinel_cls = object()
                with patch.dict(
                    model_mod.__dict__, {"ClinicalReportExporter": sentinel_cls}
                ):
                    self.assertIs(
                        model_mod._get_report_exporter(), sentinel_cls
                    )
                self.assertIs(
                    model_mod._get_report_exporter(), ClinicalReportExporter
                )

                class _UnDeepcopyable:
                    def __deepcopy__(self, memo):
                        raise TypeError("cannot deepcopy runtime handle")

                safe_ui = ClinicalReportExporter.collect_exportable_ui_state(
                    {
                        "percept_json_file_uploader_2": b"raw_bytes",
                        "bad_runtime_obj": _UnDeepcopyable(),
                        "data_summary": ["LFP Timeline"],
                    }
                )
                self.assertEqual(safe_ui, {"data_summary": ["LFP Timeline"]})

                # Subprocess check in isolated tmp_dir (no parent APP_DIR on
                # sys.path) verifying zero `No module named 'processor'` error!
                app_dir_abs = os.path.abspath(str(APP_DIR))
                probe_code = (
                    "import os, sys; "
                    f"sys.path[:] = [{tmp_dir!r}] + [p for p in sys.path if os.path.abspath(p or '.') != {app_dir_abs!r}]; "
                    "from core.report_exporter import ClinicalReportExporter; "
                    "from model import DataModel; "
                    "dm = DataModel(); "
                    "pkt = ClinicalReportExporter.capture_detached_export_packet(dm, {}, {}); "
                    "assert 'model' in pkt"
                )
                proc_chk = subprocess.run(
                    [sys.executable, "-c", probe_code],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(proc_chk.returncode, 0)


if __name__ == "__main__":
    unittest.main()
