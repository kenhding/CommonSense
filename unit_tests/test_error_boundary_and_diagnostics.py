"""Unit & AppTest integration tests for Zero-PHI Error Boundary & Diagnostics."""

import io
import json
import os
import sys
import tomllib
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEPLOY_DIR = os.path.join(APP_DIR, "deployment", "dbs-json")
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from controller import DataController
from core.diagnostics import (
    DIAGNOSTIC_SCHEMA_VERSION,
    FlightRecorder,
    build_mailto_fallback_url,
    build_zero_phi_crash_report,
    format_github_issue_markdown,
    is_passthrough_control_exception,
    normalize_code_path,
    send_bug_report_webhook,
    summarize_stage_shapes,
)
from model import DataModel
from view import DataView


class _FakeHTTPResponse:
    """Minimal `http.client.HTTPResponse` double for HTTPSConnection tests."""

    def __init__(
        self,
        status: int,
        body: bytes = b"{}",
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status = status
        self._buf = io.BytesIO(body)
        self._headers = {k.lower(): v for k, v in (headers or {}).items()}

    def getheader(self, name: str, default: str | None = None) -> str | None:
        return self._headers.get(name.lower(), default)

    def read(self, amt: int | None = None) -> bytes:
        return self._buf.read(amt)


class TestErrorBoundaryAndDiagnostics(unittest.TestCase):
    """Verify Zero-PHI scrubbing, FlightRecorder, isolation, and webhook."""

    def test_zero_phi_scrubber_and_no_local_variable_leak(self) -> None:
        """Ensure patient names, IDs, dates, paths, and arrays never leak."""
        model = DataModel()
        model.load_and_process_data(
            json.dumps(
                {
                    "PatientInformation": {
                        "Final": {
                            "PatientFirstName": "Maximilian",
                            "PatientLastName": "Mustermann",
                            "PatientId": "UKW-994821",
                            "PatientDateOfBirth": "1958-11-23",
                            "Diagnosis": "DiagnosisDef.ParkinsonsDisease",
                        }
                    },
                    "DeviceInformation": {
                        "Final": {
                            "Neurostimulator": "Percept RC",
                            "NeurostimulatorModel": "DeviceModelDef.B35300",
                            "NeurostimulatorSerialNumber": "NPA778899H",
                        }
                    },
                    "LeadConfiguration": {
                        "Final": [{"Model": "LeadModelDef.B33005"}]
                    },
                }
            ).encode("utf-8"),
            file_name="Mustermann_Maximilian_2024-06-15_Session.json",
        )

        state: dict = {}
        recorder = FlightRecorder(state)
        recorder.begin_rerun()

        td_stage = [
            {
                "key": "rec_0",
                "0-2 Left": {
                    "TimeDomainData": np.array(
                        [42.12345, -18.98765, np.nan, 7.55555],
                        dtype=np.float64,
                    ),
                    "SampleRateInHz": 250.0,
                    "Integrity": {"has_gaps": True},
                },
            }
        ]

        def _crashing_dsp_stage() -> None:
            patient_local_phi = "Maximilian Mustermann UKW-994821"
            raw_waveform_vals = [42.12345, -18.98765]
            _ = (patient_local_phi, raw_waveform_vals)
            u_pfx = "/" + "Users/"
            raise ValueError(
                f"Corrupt record in {u_pfx}dr_schmidt/Clinic/"
                "Mustermann_Maximilian_2024-06-15_Session.json at "
                "2024-06-15T14:32:10Z for Maximilian (NPA778899H, "
                "contact dr_schmidt@ukw.de)"
            )

        caught_exc: Exception | None = None
        try:
            _crashing_dsp_stage()
        except ValueError as exc:
            caught_exc = exc

        self.assertIsNotNone(caught_exc)
        assert caught_exc is not None
        report = build_zero_phi_crash_report(
            caught_exc,
            panel="BrainSense Streaming :: Dose-Response",
            scope="panel",
            model=model,
            recorder=recorder,
            stage_data=td_stage,
            is_demo=False,
        )

        self.assertEqual(report["schema"], DIAGNOSTIC_SCHEMA_VERSION)
        self.assertRegex(report["report_id"], r"^ERR-[0-9A-F]{6}$")
        self.assertTrue(report["zero_phi_attestation"])

        serialized = json.dumps(report)
        md_body = format_github_issue_markdown(
            report,
            user_note="Patient Maximilian file C:\\Users\\dr_schmidt\\a.json",
        )
        mailto_url = build_mailto_fallback_url(
            report, user_note="Occurred on 2024-06-15"
        )

        for blob in (serialized, md_body, mailto_url):
            for forbidden in (
                "Maximilian",
                "Mustermann",
                "UKW-994821",
                "NPA778899H",
                "1958-11-23",
                "2024-06-15",
                "dr_schmidt",
                "ukw.de",
                "42.12345",
                "-18.98765",
            ):
                self.assertNotIn(forbidden, blob)

        # Structural shape telemetry is preserved accurately without values.
        shapes = report["stage_shapes"]
        self.assertEqual(shapes["kind"], "timedomain_records")
        self.assertEqual(shapes["n_channels"], 1)
        self.assertEqual(shapes["samples_min"], 4)
        self.assertEqual(shapes["nan_count"], 1)
        self.assertEqual(shapes["packet_gap_channels"], 1)
        self.assertEqual(report["dataset_structure"]["lead_models"], ["B33005"])

        # Path normalization strips OS usernames.
        norm_cs = normalize_code_path(
            "/" + "Users/alice/work/CommonSense/dsp/streaming.py"
        )
        self.assertNotIn("alice", norm_cs)
        self.assertIn(
            norm_cs,
            ("<APP_ROOT>/dsp/streaming.py", "<EXTERNAL>/streaming.py"),
        )
        self.assertEqual(
            normalize_code_path(os.path.join(APP_DIR, "dsp", "streaming.py")),
            "<APP_ROOT>/dsp/streaming.py",
        )
        self.assertEqual(
            normalize_code_path(
                "C:\\Users\\alice\\dbs-json\\deployment\\dbs-json\\main.py"
            ),
            "<DEPLOY_ROOT>/main.py",
        )

    def test_flight_recorder_multi_rerun_ui_diff_and_ring_buffer_cap(
        self,
    ) -> None:
        """Verify multi-rerun UI state diffing and 40-item ring buffer cap."""
        state: dict = {
            "data_summary": ["BrainSense Streaming"],
            "BrainSense Streaming_target_band_preset": "Beta (13–30 Hz)",
            "export_report_clinician_notes": "Private note with patient name",
        }
        rec = FlightRecorder(state)
        r1 = rec.begin_rerun()
        rec.sync_ui_snapshot()
        self.assertEqual(r1, 1)

        # Rerun 2: user changes preset to Extended Beta and enables PATS ECG.
        state["BrainSense Streaming_target_band_preset"] = (
            "Extended Beta (13–35 Hz)"
        )
        state["BrainSense Streaming_denoise_methods"] = ["ECG Removal"]
        r2 = rec.begin_rerun()
        self.assertEqual(r2, 2)

        exported = rec.export_state()
        diff_crumbs = [
            c for c in exported["breadcrumbs"] if c["category"] == "ui.diff"
        ]
        self.assertEqual(len(diff_crumbs), 1)
        changed = diff_crumbs[0]["meta"]["changed"]
        self.assertEqual(
            changed["BrainSense Streaming_target_band_preset"],
            "Extended Beta (13–35 Hz)",
        )
        # Clinician free-text notes are strictly excluded from UI snapshots.
        self.assertNotIn("Private note", json.dumps(exported))

        # Push 55 breadcrumbs and verify ring buffer caps at 40.
        for idx in range(55):
            rec.record("dsp.stage", f"Step {idx}")
        capped = rec.export_state()["breadcrumbs"]
        self.assertEqual(len(capped), 40)
        self.assertEqual(capped[-1]["action"], "Step 54")

        # Verify stage shape helper on timeline series & numpy arrays.
        tl_shapes = summarize_stage_shapes(
            [{"Hemisphere": "Left", "LFP": [1.0, 2.0, 3.0]}]
        )
        self.assertEqual(tl_shapes["kind"], "timeline_series")
        self.assertEqual(tl_shapes["points_per_series"], [3])
        arr_shapes = summarize_stage_shapes(np.zeros((16, 128)))
        self.assertEqual(arr_shapes["shape"], [16, 128])

    def test_webhook_https_post_google_apps_script_302_and_security(
        self,
    ) -> None:
        """Verify Google Apps Script 302 redirect, HTTPS guard, and offline."""
        sample_report = {
            "report_id": "ERR-A1B2C3",
            "schema": DIAGNOSTIC_SCHEMA_VERSION,
            "app_version": "0.2.0",
            "panel": "Spectrogram",
            "scope": "panel",
            "exception": {
                "type": "RuntimeError",
                "scrubbed_message": "FFT window length mismatch",
                "origin": "<APP_ROOT>/dsp/time_frequency.py:compute:88",
                "frames": [],
            },
            "environment": {"os": "Darwin", "python": "3.11.9"},
            "flight_recorder": {"total_reruns": 2, "breadcrumbs": []},
            "zero_phi_attestation": True,
        }

        # 1. Reject plain http:// URLs immediately.
        insecure_res = send_bug_report_webhook(
            sample_report, webhook_url="http://example.com/webhook"
        )
        self.assertFalse(insecure_res.ok)

        # 2. Simulate Google Apps Script POST -> 302 Found -> GET 200 JSON.
        calls: list[tuple[str, str, str]] = []
        responses = [
            _FakeHTTPResponse(
                302,
                b"",
                headers={
                    "Location": (
                        "https://script.googleusercontent.com/macros/echo"
                        "?user_content_key=abc123"
                    )
                },
            ),
            _FakeHTTPResponse(
                200,
                json.dumps(
                    {"ok": True, "issue_number": 42, "deduplicated": False}
                ).encode("utf-8"),
            ),
        ]

        def _fake_conn_factory(host: str, **kwargs):
            conn = MagicMock()
            step_idx = len(calls)

            def _req(method: str, path: str, body=None, headers=None) -> None:
                _ = (body, headers, kwargs)
                calls.append((host, method, path))

            conn.request.side_effect = _req
            conn.getresponse.return_value = responses[step_idx]
            return conn

        with patch(
            "core.diagnostics.http.client.HTTPSConnection",
            side_effect=_fake_conn_factory,
        ):
            ok_res = send_bug_report_webhook(
                sample_report,
                webhook_url="https://script.google.com/macros/s/DEP_ID/exec",
                user_note="Clicked Spectrogram tab",
            )

        self.assertTrue(ok_res.ok)
        self.assertEqual(ok_res.issue_reference, "#42")
        self.assertIn("#42", ok_res.message)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][0], "script.google.com")
        self.assertEqual(calls[0][1], "POST")
        self.assertEqual(calls[1][0], "script.googleusercontent.com")
        self.assertEqual(calls[1][1], "GET")

        # 3. Block malicious 302 downgrade redirect to http://.
        with patch(
            "core.diagnostics.http.client.HTTPSConnection"
        ) as mock_https:
            bad_conn = MagicMock()
            bad_conn.getresponse.return_value = _FakeHTTPResponse(
                302, b"", headers={"Location": "http://insecure.example.com/x"}
            )
            mock_https.return_value = bad_conn
            downgrade_res = send_bug_report_webhook(
                sample_report,
                webhook_url="https://script.google.com/macros/s/DEP_ID/exec",
            )
        self.assertFalse(downgrade_res.ok)

        # 4. Graceful offline handling when hospital PC has no internet.
        with patch(
            "core.diagnostics.http.client.HTTPSConnection",
            side_effect=OSError("Network is unreachable"),
        ):
            offline_res = send_bug_report_webhook(
                sample_report,
                webhook_url="https://script.google.com/macros/s/DEP_ID/exec",
            )
        self.assertFalse(offline_res.ok)
        self.assertIn("offline", offline_res.message.lower())

    def test_per_panel_isolation_and_passthrough_exceptions(self) -> None:
        """Crashing one panel isolates it while sibling panels still render."""
        model = MagicMock(spec=DataModel)
        model.patient_info = {"First Name": "Demo", "Last Name": "Subject"}
        model.dev_info = {"Device": "Percept RC"}
        model.akku_info = {}
        model.lead_config_info = {}
        model.loaded_file_names = ["demo_visit2.json"]
        model.data_summary = ["Impedance", "Group History"]
        model.is_snapshot_mode = False
        model.json_data = {}
        model.session_integrity_report = {}
        model.get_clinical_triage_alerts.return_value = {}
        model.get_data.side_effect = RuntimeError(
            "Simulated impedance matrix divide-by-zero"
        )
        model.get_group_history.return_value = None

        view = MagicMock(spec=DataView)
        fake_file = MagicMock()
        fake_file.name = "demo_visit2.json"
        fake_file.getvalue.return_value = b'{"SessionDate":"2025-01-01"}'
        view.get_uploaded_file.return_value = [fake_file]
        view.display_data_selection.return_value = [
            "Impedance",
            "Group History",
        ]
        view.display_loading_banner.return_value = MagicMock()

        with patch("controller.st.session_state", {}):
            ctrl = DataController(model=model, view=view, isolate_errors=True)
            ctrl.run()

        # Impedance crashed -> isolated recovery card rendered!
        view.display_clinical_error_boundary_card.assert_called_once()
        reported_payload = view.display_clinical_error_boundary_card.call_args[
            0
        ][0]
        self.assertEqual(reported_payload["panel"], "Impedance")
        self.assertEqual(reported_payload["exception"]["type"], "RuntimeError")
        # Sibling panel ("Group History") and footer STILL executed!
        model.get_group_history.assert_called_once()
        view.display_footer.assert_called_once()

        # Streamlit RerunException passthrough check.
        class RerunException(Exception):
            pass

        self.assertTrue(is_passthrough_control_exception(RerunException()))

    def test_apptest_live_error_card_and_deployment_config_parity(
        self,
    ) -> None:
        """Verify live Streamlit AppTest recovery card & config.toml parity."""
        for cfg_path in (
            os.path.join(APP_DIR, ".streamlit", "config.toml"),
            os.path.join(DEPLOY_DIR, ".streamlit", "config.toml"),
        ):
            with open(cfg_path, "rb") as fh:
                parsed_toml = tomllib.load(fh)
            self.assertEqual(
                parsed_toml.get("client", {}).get("showErrorDetails"),
                "none",
                f"{cfg_path} must hide raw Streamlit tracebacks",
            )

        from streamlit.testing.v1 import AppTest

        def _error_card_app() -> None:
            import streamlit as st
            from core.diagnostics import (
                FlightRecorder,
                build_zero_phi_crash_report,
            )
            from view import DataView

            rec = FlightRecorder(st.session_state)
            rec.begin_rerun()
            try:
                raise ValueError("Synthetic spectral bin mismatch")
            except ValueError as exc:
                rep = build_zero_phi_crash_report(
                    exc,
                    panel="Spectrogram",
                    scope="panel",
                    recorder=rec,
                )
                DataView().display_clinical_error_boundary_card(
                    rep, key_suffix="spec_test"
                )

        at = AppTest.from_function(_error_card_app, default_timeout=20)
        at.run()
        self.assertEqual(len(at.exception), 0)

        with patch(
            "core.diagnostics.http.client.HTTPSConnection"
        ) as mock_https:
            conn = MagicMock()
            conn.getresponse.return_value = _FakeHTTPResponse(
                200,
                json.dumps({"ok": True, "issue_number": 88}).encode("utf-8"),
            )
            mock_https.return_value = conn
            with patch.dict(
                os.environ,
                {
                    "COMMONSENSE_BUG_WEBHOOK_URL": (
                        "https://script.google.com/macros/s/TEST/exec"
                    )
                },
            ):
                send_btns = [
                    b for b in at.button if "Send Bug Report" in str(b.label)
                ]
                self.assertEqual(len(send_btns), 1)
                send_btns[0].click().run()

        self.assertEqual(len(at.exception), 0)
        success_texts = [str(s.value) for s in at.success]
        self.assertTrue(
            any("#88" in txt for txt in success_texts),
            f"Expected Issue #88 confirmation in {success_texts}",
        )

    def test_transient_button_crash_sends_bug_report_and_scope_toggle_clean(
        self,
    ) -> None:
        """Verify 1-click bug report fires on transient button errors & scope."""
        from pathlib import Path

        from streamlit.testing.v1 import AppTest

        def _transient_panel_app() -> None:
            import streamlit as st
            from controller import DataController
            from model import DataModel
            from view import DataView

            ctrl = DataController(DataModel(), DataView(), isolate_errors=True)
            with ctrl._isolated_panel_boundary("BrainSense Streaming"):
                if st.button("Trigger Transient Error", key="trig_btn"):
                    raise RuntimeError("Transient button failure")
                st.markdown("Panel Healthy")

        at_t = AppTest.from_function(_transient_panel_app, default_timeout=20)
        at_t.run()
        self.assertEqual(len(at_t.exception), 0)
        at_t.button(key="trig_btn").click().run()
        self.assertEqual(len(at_t.exception), 0)

        with patch(
            "core.diagnostics.http.client.HTTPSConnection"
        ) as mock_https:
            conn = MagicMock()
            conn.getresponse.return_value = _FakeHTTPResponse(
                200,
                json.dumps({"ok": True, "issue_number": 99}).encode("utf-8"),
            )
            mock_https.return_value = conn
            with patch.dict(
                os.environ,
                {
                    "COMMONSENSE_BUG_WEBHOOK_URL": (
                        "https://script.google.com/macros/s/TEST/exec"
                    )
                },
            ):
                send_btns = [
                    b for b in at_t.button if "Send Bug Report" in str(b.label)
                ]
                self.assertEqual(len(send_btns), 1)
                send_btns[0].click().run()
            self.assertEqual(mock_https.call_count, 1)

        self.assertEqual(len(at_t.exception), 0)
        self.assertTrue(
            any("Panel Healthy" in str(m.value) for m in at_t.markdown)
        )
        self.assertTrue(
            any("#99" in str(s.value) for s in at_t.success),
            f"Expected #99 on recovered panel: {[s.value for s in at_t.success]}",
        )

        # Also verify persistent webhook failure (ok=False) does not double-send
        def _persistent_fail_app() -> None:
            import streamlit as st
            from core.diagnostics import (
                FlightRecorder,
                build_zero_phi_crash_report,
            )
            from view import DataView

            rec = FlightRecorder(st.session_state)
            rec.begin_rerun()
            try:
                raise ValueError("Persistent error")
            except ValueError as exc:
                rep = build_zero_phi_crash_report(
                    exc, panel="Spectrogram", scope="panel", recorder=rec
                )
                DataView().display_clinical_error_boundary_card(
                    rep, key_suffix="pers_fail"
                )

        at_f = AppTest.from_function(_persistent_fail_app, default_timeout=20)
        at_f.run()
        with patch(
            "core.diagnostics.http.client.HTTPSConnection"
        ) as mock_https_f:
            conn_f = MagicMock()
            conn_f.getresponse.return_value = _FakeHTTPResponse(503, b"down")
            mock_https_f.return_value = conn_f
            with patch.dict(
                os.environ,
                {
                    "COMMONSENSE_BUG_WEBHOOK_URL": (
                        "https://script.google.com/macros/s/TEST/exec"
                    )
                },
            ):
                at_f.button[0].click().run()
            self.assertEqual(mock_https_f.call_count, 1)
        self.assertTrue(any("503" in str(w.value) for w in at_f.warning))

        # Verify stale/invalid demo_dataset_scope resets cleanly on mount
        from core.config import (
            DEFAULT_DEMO_SCOPE_LABEL,
            DEMO_DATASET_SCOPES,
        )

        v1_scope = [k for k in DEMO_DATASET_SCOPES if k.startswith("Visit 1")][
            0
        ]
        at_m = AppTest.from_file(
            str(Path(__file__).resolve().parent.parent / "main.py"),
            default_timeout=180,
        )
        at_m.run()
        at_m.session_state["demo_dataset_scope"] = "Invalid Stale Scope"
        at_m.button(key="load_demo_dataset_btn").click().run()
        self.assertEqual(len(at_m.exception), 0)
        self.assertEqual(
            at_m.session_state["demo_dataset_scope"],
            DEFAULT_DEMO_SCOPE_LABEL,
        )
        at_m.selectbox(key="demo_dataset_scope").set_value(v1_scope).run()
        self.assertEqual(len(at_m.exception), 0)
        self.assertEqual(at_m.session_state["demo_dataset_scope"], v1_scope)


if __name__ == "__main__":
    unittest.main()
