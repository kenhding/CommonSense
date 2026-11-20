"""Zero-PHI Privacy, Multi-Visit Therapy Provenance & Zone Residency Contracts.

Verifies zero-PHI redaction boundaries, cross-session crash-report & watchdog
isolation, verbatim patient/device identity protection in localized views and
HTML exports, Google Apps Script reference-image sanitization, therapy snapshot
zero-amplitude vs stepped ramp disambiguation, multi-visit per-session therapy
resolution, 1-3 bin active aDBS residency & counterfactual cDBS classification,
locale-isolated upload error replay, and weakref-retained figure registries.
"""

from __future__ import annotations

import concurrent.futures
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
import unittest
from unittest.mock import patch
import urllib.parse

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from streamlit.testing.v1 import AppTest

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from core import diagnostics as diag  # noqa: E402
from core import i18n, plot_style  # noqa: E402
from core.report_exporter import ClinicalReportExporter  # noqa: E402
from model import DataModel, _cached_load_and_process_data  # noqa: E402
from processor import DataProcessor  # noqa: E402


class _KvSpanParser(HTMLParser):
    """Extract `<span class="kv-val">...</span>` text from exported HTML."""

    def __init__(self) -> None:
        super().__init__()
        self._buf: str | None = None
        self.values: list[str] = []

    def handle_starttag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        attr_map = dict(attrs)
        if tag == "span" and attr_map.get("class") == "kv-val":
            self._buf = ""

    def handle_data(self, data: str) -> None:
        if self._buf is not None:
            self._buf += data

    def handle_endtag(self, tag: str) -> None:
        if tag == "span" and self._buf is not None:
            self.values.append(self._buf)
            self._buf = None


def _build_patient_model(
    first_name: str,
    last_name: str = "Synthetic",
    patient_id: str = "SYNTH0001",
) -> DataModel:
    m = DataModel()
    payload = {
        "PatientInformation": {
            "Final": {
                "PatientFirstName": first_name,
                "PatientLastName": last_name,
                "PatientId": patient_id,
            }
        }
    }
    m.load_and_process_data(
        json.dumps(payload).encode("utf-8"), file_name="synthetic.json"
    )
    return m


def _trigger_same_site_report(
    model: DataModel, panel: str = "BrainSense Streaming"
) -> dict:
    try:
        raise ValueError("Synthetic repeatable pipeline failure")
    except ValueError as exc:
        return diag.build_zero_phi_crash_report(
            exc,
            panel=panel,
            model=model,
            recorder=diag.FlightRecorder({}),
        )


class TestZeroPhiRedactionAndIdentityProtection(unittest.TestCase):
    """Zero-PHI redaction, session isolation, verbatim identity, and GAS webhook."""

    def test_boundary_safe_words_unicode_and_paths(self) -> None:
        # 1. Explicit identity fields matching clinical safe-words or 1-5 char tokens
        for first, last in [
            ("An", "Parkinson"),
            ("So", "On"),
            ("Q", "Ring"),
            ("Left", "Synthetic"),
            ("Élodie", "Synthetic"),
            ("李明", "吴"),
        ]:
            m = _build_patient_model(first, last)
            rep = _trigger_same_site_report(m, panel="tokencheck")
            terms = diag.collect_sensitive_terms_from_model(m)
            note_in = f"Follow-up patient {first}; surname {last}"
            scrubbed = diag.scrub_zero_phi_text(note_in, terms, max_len=500)
            self.assertNotIn(f"patient {first};", scrubbed)
            self.assertNotIn(f"surname {last}", scrubbed)
            md = diag.format_github_issue_markdown(rep, user_note=note_in)
            note_sec = md.split("### Reporter Context Note (Scrubbed)")[
                1
            ].split("### Sanitized Exception")[0]
            self.assertNotIn(f"patient {first};", note_sec)
            self.assertNotIn(f"surname {last}", note_sec)

        # 2. NFC vs NFD decomposed Unicode forms
        m_u = _build_patient_model(unicodedata.normalize("NFC", "Élodie"))
        rep_u = _trigger_same_site_report(m_u, panel="unicode")
        nfd_name = unicodedata.normalize("NFD", "Élodie")
        md_u = diag.format_github_issue_markdown(
            rep_u, user_note=f"For {nfd_name}"
        )
        self.assertNotIn(nfd_name, md_u)
        self.assertNotIn(unicodedata.normalize("NFC", "Élodie"), md_u)

        # 3. UNC network paths and multi-space home directory paths
        u_pfx = "/" + "Users/"
        path_cases = [
            r"\\hospital-server\patient_SYNTH_JANE\export.json",
            u_pfx
            + "SYNTH_Name_With_7 Spaces In Long Composite User Name/Clinic/test.py",
            r"C:\Users\SYNTH_JANE\file.py",
            u_pfx + "SYNTH JANE/Clinic/test.py",
        ]
        for raw_path in path_cases:
            out = diag.scrub_zero_phi_text(raw_path, max_len=500)
            self.assertNotIn("SYNTH_JANE", out)
            self.assertNotIn("Composite User Name", out)
            self.assertNotIn("hospital-server", out)

    def test_collision_eviction_fail_closed_and_watchdog(
        self,
    ) -> None:
        m_alice = _build_patient_model("SYNTH_ALICE_PATIENT")
        m_bob = _build_patient_model("SYNTH_BOB_PATIENT")

        rep_a = _trigger_same_site_report(m_alice)
        rep_b = _trigger_same_site_report(m_bob)
        self.assertEqual(rep_a["report_id"], rep_b["report_id"])

        after_md = diag.format_github_issue_markdown(
            rep_a, user_note="Follow up SYNTH_ALICE_PATIENT"
        )
        self.assertNotIn("SYNTH_ALICE_PATIENT", after_md)

        mailto = urllib.parse.unquote(
            diag.build_mailto_fallback_url(
                rep_a, user_note="Follow up SYNTH_ALICE_PATIENT"
            )
        )
        self.assertNotIn("SYNTH_ALICE_PATIENT", mailto)

        captured_reqs: list[dict] = []

        class _StubHTTPSConn:
            def __init__(self, *_a: object, **_kw: object) -> None:
                self.status = 200

            def request(
                self,
                method: str,
                path: str,
                body: bytes | str | None = None,
                headers: dict | None = None,
            ) -> None:
                captured_reqs.append(
                    {
                        "method": method,
                        "path": path,
                        "body": json.loads(body) if body else None,
                    }
                )

            def getresponse(self) -> "_StubHTTPSConn":
                return self

            def read(self, *_a: object) -> bytes:
                return b'{"ok":true}'

            def getheader(self, *_a: object) -> None:
                return None

            def close(self) -> None:
                pass

        with patch.object(diag.http.client, "HTTPSConnection", _StubHTTPSConn):
            res = diag.send_bug_report_webhook(
                rep_a,
                "https://example.invalid/synthetic",
                user_note="Follow up SYNTH_ALICE_PATIENT",
            )
        self.assertTrue(res.ok)
        self.assertNotIn(
            "SYNTH_ALICE_PATIENT",
            captured_reqs[0]["body"]["reporter_note"],
        )
        self.assertNotIn(
            "SYNTH_ALICE_PATIENT",
            captured_reqs[0]["body"]["markdown_body"],
        )

        # Threaded collision ordering
        ev_a = threading.Event()
        ev_b = threading.Event()

        def _worker_a() -> bool:
            r = _trigger_same_site_report(m_alice)
            ev_a.set()
            ev_b.wait(10)
            return "SYNTH_ALICE_PATIENT" in diag.format_github_issue_markdown(
                r, user_note="For SYNTH_ALICE_PATIENT"
            )

        def _worker_b() -> str:
            ev_a.wait(10)
            r = _trigger_same_site_report(m_bob)
            ev_b.set()
            return str(r["report_id"])

        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            fa = pool.submit(_worker_a)
            fb = pool.submit(_worker_b)
            self.assertFalse(fa.result())
            self.assertTrue(bool(fb.result()))

        # Retained live report survives >300 subsequent reports without losing terms
        retained = _trigger_same_site_report(m_alice, panel="retained-panel")
        for idx in range(300):
            _trigger_same_site_report(m_bob, panel=f"other-panel-{idx}")
        self.assertTrue(
            bool(diag.get_report_sensitive_terms(retained["report_id"]))
        )
        self.assertNotIn(
            "SYNTH_ALICE_PATIENT",
            diag.format_github_issue_markdown(
                retained, user_note="For SYNTH_ALICE_PATIENT"
            ),
        )

        # Fail-closed when redaction context has explicitly expired
        expired_rep = _trigger_same_site_report(m_alice, panel="expiring-panel")
        ctx_id = getattr(expired_rep, "_redaction_ctx_id", "")
        with diag._DIAG_REDACTION_LOCK:
            diag._LIVE_REPORT_CTX.pop(ctx_id, None)
            diag._EPHEMERAL_CTX_TERMS.pop(ctx_id, None)
        omitted_md = diag.format_github_issue_markdown(
            expired_rep, user_note="Unredacted SYNTH_ALICE_PATIENT secret"
        )
        self.assertNotIn("SYNTH_ALICE_PATIENT", omitted_md)
        self.assertIn("redaction context expired", omitted_md)

        # Session-isolated hang watchdog trace files
        with tempfile.TemporaryDirectory() as tmp_dir:
            with patch.dict(os.environ, {"COMMONSENSE_TRACE_DIR": tmp_dir}):
                rec_a = diag.FlightRecorder({})
                rec_b = diag.FlightRecorder({})
                with rec_a.track_stage(
                    "SYNTH_SESSION_A_SPECTROGRAM",
                    {"n_channels": 17},
                    hang_threshold_sec=0.01,
                    force_persist=True,
                ):
                    time.sleep(0.06)
                snap_a = rec_a.build_client_live_snapshot()
                snap_b = rec_b.build_client_live_snapshot()
                self.assertEqual(
                    snap_a.get("recent_hang_watchdog", {}).get("stalled_stage"),
                    "SYNTH_SESSION_A_SPECTROGRAM",
                )
                self.assertIsNone(snap_b.get("recent_hang_watchdog"))

    def test_verbatim_patient_and_device_identity(self) -> None:
        m = _build_patient_model(
            first_name="SYNTH_CLARA", last_name="Ring", patient_id="Left"
        )
        for lang in ("en", "de", "zh"):
            html_text = ClinicalReportExporter.generate_readonly_html_report(
                model=m, ui_state={i18n.KEY_UI_LANG: lang}
            ).decode("utf-8")
            parser = _KvSpanParser()
            parser.feed(html_text)
            self.assertIn("Ring", parser.values)
            self.assertIn("Left", parser.values)

        # Sidebar AppTest check across EN/DE/ZH
        script = f"""
import sys
sys.path.insert(0, {str(APP_DIR)!r})
from core.i18n import install_streamlit_i18n_adapter
from view import DataView
install_streamlit_i18n_adapter()
v = DataView()
v.display_info_sidebar(
    {{'First Name': '', 'Last Name': 'Ring', 'Patient ID': 'Left'}},
    {{'Serial Number': 'Left'}},
    {{}},
    {{}},
    clinical_summary={{
        'patient': {{'full_name': 'Ring', 'patient_id': 'Left', 'clinician_notes': 'Ring'}},
        'hardware': {{'ipg_sn': 'Left'}},
    }},
)
"""
        for lang in ("en", "de", "zh"):
            at = AppTest.from_string(script, default_timeout=20)
            at.session_state[i18n.KEY_UI_LANG] = lang
            at.run()
            self.assertEqual(len(at.exception), 0)
            cards = "\n".join(
                x.value for x in at.sidebar.markdown if "dbs-sb-card" in x.value
            )
            self.assertIn(">Ring<", cards)
            self.assertIn(">Left<", cards)

    def test_webhook_reference_markdown_image_sanitization(
        self,
    ) -> None:
        gs_path = APP_DIR / "tools" / "google_apps_script_bug_webhook.gs"
        gs_src = gs_path.read_text(encoding="utf-8")
        self.assertIn("[image-removed]", gs_src)

        node_bin = shutil.which("node")
        if node_bin:
            probe_js = (
                "const fs=require('node:fs'),vm=require('node:vm');"
                f"const src=fs.readFileSync({str(gs_path)!r},'utf8');"
                "const sb={Date,JSON,String,Math,parseInt};"
                "vm.createContext(sb);vm.runInContext(src,sb);"
                "const cases=["
                "'![](https://example.invalid/p.png)',"
                "'![synthetic][pixel]\\n\\n[pixel]: https://example.invalid/p.png',"
                "'![pixel][]\\n\\n[pixel]: https://example.invalid/p.png',"
                "'![pixel]\\n\\n[pixel]: https://example.invalid/p.png',"
                "'<img src=https://example.invalid/p.png>',"
                "'[Click](javascript:alert(1))'"
                "];"
                "console.log(JSON.stringify(cases.map(c=>sb._sanitizeUntrustedMarkdown(c))));"
            )
            proc = subprocess.run(
                [node_bin, "-e", probe_js],
                check=True,
                capture_output=True,
                text=True,
            )
            sanitized_list = json.loads(proc.stdout)
            import markdown

            for item in sanitized_list:
                rendered = markdown.markdown(item)
                self.assertNotIn("<img", rendered.lower())
                self.assertNotIn("javascript:", rendered.lower())


class TestTherapyProvenanceAndResidencyContracts(unittest.TestCase):
    """Therapy snapshot disambiguation, multi-visit provenance, and zone residency."""

    def test_explicit_zero_vs_stepped_ramp_and_modalities(
        self,
    ) -> None:
        def _mk_rec(amp: float = 0.0, hz: float = 130.0) -> dict:
            return {
                "Channel": "ZERO_AND_TWO_LEFT",
                "FirstPacketDateTime": "2025-01-01T10:00:00Z",
                "SampleRateInHz": 250.0,
                "TimeDomainData": [0.1] * 250,
                "TherapySnapshot": {
                    "Left": {"AmplitudeInMilliAmps": amp, "RateInHz": hz}
                },
            }

        m = DataModel()
        m._json_data = {
            "Stimulation": {
                "InitialStimStatus": "StimOn",
                "FinalStimStatus": "StimOn",
            },
            "Groups": {
                "Initial": [
                    {
                        "ActiveGroup": True,
                        "ProgramSettings": {"RateInHertz": 165},
                    }
                ]
            },
        }
        for mod in (
            "BrainSenseTimeDomain",
            "CalibrationTests",
            "IndefiniteStreaming",
            "LfpMontageTimeDomain",
        ):
            df_zero = m._build_timedomain_records_df(
                [_mk_rec(0.0)], modality=mod
            )
            self.assertNotIn("Hz DBS", df_zero["DBS Settings"].iloc[0])
            self.assertIn("OFF", df_zero["DBS Settings"].iloc[0])

            df_pos = m._build_timedomain_records_df(
                [_mk_rec(2.0)], modality=mod
            )
            self.assertEqual(df_pos["DBS Settings"].iloc[0], "130 Hz DBS")

        # Paired BrainSenseLfp: all-zero baseline -> OFF, stepped ramp [0,0,1,2] -> 130 Hz DBS
        for amps, expected in (
            ([0.0, 0.0, 0.0, 0.0], "DBS-OFF / 0 mA"),
            ([0.0, 0.0, 1.0, 2.0], "130 Hz DBS"),
        ):
            td = {
                "Channel": "ZERO_AND_TWO_LEFT",
                "FirstPacketDateTime": "2025-01-01T10:00:00Z",
                "SampleRateInHz": 250.0,
                "TimeDomainData": [0.1] * 500,
            }
            lfp = {
                **td,
                "SampleRateInHz": 2.0,
                "TherapySnapshot": {
                    "Left": {"RateInHertz": 130.0, "AmplitudeInMilliAmps": 0.0}
                },
                "LfpData": [
                    {
                        "Seq": i,
                        "TicksInMs": i * 500,
                        "Left": {"LFP": 100.0, "mA": a},
                    }
                    for i, a in enumerate(amps)
                ],
            }
            dm = DataModel()
            dm._json_data = {
                "BrainSenseTimeDomain": [td],
                "BrainSenseLfp": [lfp],
            }
            lbl = dm.get_brainsense_timedomain_records()["DBS Settings"].iloc[0]
            self.assertEqual(lbl, expected)

    def test_multivisit_per_session_therapy_isolation(self) -> None:
        blobs: list[bytes] = []
        for date_s, state, rate in (
            ("2025-01-01T10:00:00Z", "StimOff", 130),
            ("2025-04-01T10:00:00Z", "StimOn", 165),
        ):
            rec = {
                "Channel": "ZERO_AND_TWO_LEFT",
                "FirstPacketDateTime": date_s,
                "SampleRateInHz": 250.0,
                "TimeDomainData": [0.1] * 250,
            }
            grp = {
                "ActiveGroup": True,
                "GroupId": "GroupIdDef.GROUP_A",
                "ProgramSettings": {"RateInHertz": rate},
            }
            doc = {
                "PatientInformation": {
                    "Final": {
                        "PatientFirstName": "Synthetic",
                        "PatientLastName": "Patient",
                    }
                },
                "SessionDate": date_s,
                "Stimulation": {
                    "InitialStimStatus": state,
                    "FinalStimStatus": state,
                },
                "Groups": {"Initial": [grp], "Final": [grp]},
                "BrainSenseTimeDomain": [rec],
            }
            blobs.append(json.dumps(doc).encode("utf-8"))

        for order, names in (
            (blobs, ["visit_a.json", "visit_b.json"]),
            (list(reversed(blobs)), ["visit_b.json", "visit_a.json"]),
        ):
            m = DataModel()
            m.load_and_process_multi(order, file_names=names)
            df = m.get_brainsense_timedomain_records()
            by_dt = dict(zip(df["Date Time"], df["DBS Settings"]))
            self.assertEqual(by_dt["2025-01-01T10:00:00Z"], "DBS-OFF / 0 mA")
            self.assertEqual(by_dt["2025-04-01T10:00:00Z"], "165 Hz DBS")

    def test_residency_short_epochs_and_counterfactual_cdbs(
        self,
    ) -> None:
        def _mk_tl(n_hw: int) -> list[dict]:
            dates = list(
                pd.date_range("2025-01-01 10:00", periods=10, freq="10min")
            ) + list(
                pd.date_range("2025-04-01 10:00", periods=n_hw, freq="10min")
            )
            return [
                {
                    "Hemisphere": "Left",
                    "DateTime": dates,
                    "LFP": [100.0] * 10 + [10.0] * n_hw,
                    "UpperLfpThresholdSequence": [None] * 10 + [20.0] * n_hw,
                    "LowerLfpThresholdSequence": [None] * 10 + [5.0] * n_hw,
                    "MonitorFrequencySequence": [20.0] * (10 + n_hw),
                }
            ]

        # 3-bin active hardware epoch never mixes the 10 cDBS bins (LFP=100)
        res_3 = DataProcessor.compute_threshold_zone_residency(_mk_tl(3))
        left_3 = res_3["hemispheres"]["Left"]
        self.assertFalse(left_3["is_simulated"])
        self.assertEqual(left_3["operating_regime"], "closed_loop_adbs")
        self.assertEqual(left_3["all_24h"]["n_samples"], 3)
        self.assertEqual(left_3["all_24h"]["pct_above"], 0.0)
        self.assertEqual(left_3["all_24h"]["pct_between"], 100.0)
        self.assertIn("40 min", left_3["clinical_guidance"])

        # Explicit cDBS window & allowed_intervals must be marked simulated/counterfactual
        res_cdbs_win = DataProcessor.compute_threshold_zone_residency(
            _mk_tl(4),
            x_range=("2025-01-01", "2025-01-02"),
            explicit_window=True,
        )["hemispheres"]["Left"]
        self.assertTrue(res_cdbs_win["is_simulated"])
        self.assertEqual(
            res_cdbs_win["operating_regime"], "counterfactual_cdbs"
        )
        self.assertNotIn(
            "aDBS stays near Imax", res_cdbs_win["clinical_guidance"]
        )

        res_iv = DataProcessor.compute_threshold_zone_residency(
            _mk_tl(4),
            allowed_intervals=[("2025-01-01", "2025-01-02")],
        )["hemispheres"]["Left"]
        self.assertTrue(res_iv["is_simulated"])
        self.assertEqual(res_iv["operating_regime"], "counterfactual_cdbs")
        self.assertNotIn("Hardware Configured", res_iv["threshold_source"])

    def test_comprehensive_pipeline_suite_contract(self) -> None:
        from unit_tests import test_dbs_pipeline_all_json as suite_mod

        count = unittest.defaultTestLoader.loadTestsFromModule(
            suite_mod
        ).countTestCases()
        self.assertGreaterEqual(count, 1)
        summary = suite_mod.run_comprehensive_tests(
            explicit_dir=str(APP_DIR / "demo_data"),
            verbose=False,
            exit_on_finish=False,
        )
        self.assertEqual(summary["failed_files"], 0)
        self.assertGreater(summary["total_pac_matrices"], 0)

    def test_partial_missing_runs_and_json_null_cfc_invariants(self) -> None:
        from model import _parse_json_bytes

        t = np.arange(2500) / 250.0
        x = np.sin(2.0 * np.pi * 10.0 * t) + 0.5 * np.sin(
            2.0 * np.pi * 70.0 * t
        )
        params = {
            "method": "ppc",
            "low_freq": (8, 12),
            "high_freq": (68, 72),
            "window_sec": 2,
            "step_sec": 1,
            "interval": 0,
        }
        rec_ctrl = [
            {
                "key": "synthetic",
                "0-1-Left": {"TimeDomainData": x, "SampleRateInHz": 250},
            }
        ]
        control = DataProcessor.prepare_brainsense_timedomain_cfc(
            rec_ctrl, **params
        )[0]
        self.assertEqual(len(control["t"]), 9)
        self.assertTrue(bool(np.isfinite(control["coupling_trace"]).all()))

        for bad in (np.nan, np.inf):
            arr = np.r_[x, np.full(5000, bad)]
            rec_arr = [
                {
                    "key": "synthetic",
                    "0-1-Left": {"TimeDomainData": arr, "SampleRateInHz": 250},
                }
            ]
            r = DataProcessor.prepare_brainsense_timedomain_cfc(
                rec_arr, **params
            )[0]
            self.assertEqual([float(v) for v in r["t"] if v - 1 >= 10], [])
            np.testing.assert_array_equal(r["t"], control["t"])
            np.testing.assert_allclose(
                r["coupling_trace"],
                control["coupling_trace"],
                rtol=0.0,
                atol=0.0,
            )
            self.assertEqual(len(r["gap_windows"]), 1)
            m = DataModel()
            m.update_cfc_params(params)
            via_model = m.get_brainsense_cfc_data(rec_arr)[0]
            np.testing.assert_allclose(
                via_model["coupling_trace"],
                control["coupling_trace"],
                rtol=0.0,
                atol=0.0,
            )

        raw = {
            "BrainSenseTimeDomain": [
                {
                    "Channel": "ZERO_AND_ONE_LEFT",
                    "SampleRateInHz": 250,
                    "FirstPacketDateTime": "2025-01-01T00:00:00Z",
                    "TimeDomainData": x.tolist() + [None] * 5000,
                }
            ]
        }
        parsed = _parse_json_bytes(json.dumps(raw).encode("utf-8"))
        a = np.asarray(
            parsed["BrainSenseTimeDomain"][0]["TimeDomainData"], dtype=float
        )
        self.assertEqual(int(np.isfinite(a).sum()), 2500)
        self.assertEqual(int(np.isnan(a).sum()), 5000)

        t2 = np.arange(7500) / 250.0
        y = np.sin(2.0 * np.pi * 10.0 * t2) + 0.5 * np.sin(
            2.0 * np.pi * 70.0 * t2
        )
        y[1::2] = np.nan
        gapped = DataProcessor.prepare_2d_pac_comodulogram(
            [
                {
                    "key": "synthetic",
                    "0-1-Left": {"TimeDomainData": y, "SampleRateInHz": 250},
                }
            ],
            method="ppc",
            phase_range=(10, 20),
            phase_step=10,
            amp_range=(70, 110),
            amp_step=40,
            z_score_norm=False,
            smooth_sigma=0,
        )
        self.assertEqual(gapped["individual"], [])

    def test_cfc_gap_and_segment_zero_none_absent_and_flatline_contracts(
        self,
    ) -> None:
        """Verify `_extract_valid_contiguous_runs` and `prepare_brainsense_timedomain_cfc`
        preserve explicit zero values (`missing_packets=0`, `sample_idx=0`,
        `wall_start_s=0.0`, `missing_ms=0.0`, `inter_gap_s=0.0`, `sample_start=0`,
        `sample_end=0`) while defaulting `None`/absent keys and isolating valid
        segments beside missing (`NaN`) and flatline (`0.0`) runs.
        """
        from dsp.pac_cfc import PacCfcProcessor

        t = np.arange(5000) / 250.0
        sig = np.sin(2.0 * np.pi * 10.0 * t) + 0.5 * np.sin(
            2.0 * np.pi * 70.0 * t
        )
        record = [
            {
                "key": "synthetic",
                "0-1-Left": {
                    "TimeDomainData": sig,
                    "SampleRateInHz": 250,
                    "Integrity": {
                        "recording_stitch_gaps": [
                            {
                                "sample_idx": 2500,
                                "missing_ms": 0.0,
                                "missing_packets": 0,
                                "inter_gap_s": 60.0,
                            }
                        ]
                    },
                },
            }
        ]
        cfc = DataProcessor.prepare_brainsense_timedomain_cfc(
            record,
            method="ppc",
            low_freq=(8, 12),
            high_freq=(68, 72),
            window_sec=2,
            step_sec=1,
            interval=0,
        )
        self.assertEqual(len(cfc), 1)
        self.assertEqual(cfc[0]["gap_windows"][0]["missing_packets"], 0)
        self.assertEqual(cfc[0]["gap_windows"][0]["missing_ms"], 0.0)
        self.assertEqual(cfc[0]["gap_windows"][0]["inter_gap_s"], 60.0)

        # Direct test of _extract_valid_contiguous_runs with 0, None, absent,
        # positive values, and valid/flatline/missing segments
        comp_sig = np.r_[
            sig[:1000], np.zeros(500), sig[1500:2500], np.full(250, np.nan)
        ]
        runs, gaps = PacCfcProcessor._extract_valid_contiguous_runs(
            comp_sig,
            250.0,
            base_segments=[
                {"sample_start": 0, "sample_end": 0, "wall_start_s": 0.0},
                {
                    "sample_start": None,
                    "s0": 0,
                    "sample_end": None,
                    "s1": len(comp_sig),
                    "wall_start_s": 0.0,
                },
                {"s0": 0, "s1": 1000},
            ],
            base_gaps=[
                {
                    "sample_idx": 0,
                    "wall_start_s": 0.0,
                    "wall_end_s": 0.0,
                    "missing_s": 2.0,
                    "missing_ms": 0.0,
                    "missing_packets": 0,
                    "inter_gap_s": 0.0,
                    "type": "recording_stitch",
                },
                {
                    "sample_idx": None,
                    "wall_start_s": None,
                    "wall_end_s": None,
                    "missing_s": None,
                    "missing_ms": None,
                    "missing_packets": None,
                    "inter_gap_s": None,
                    "type": None,
                },
                {},
            ],
        )
        # Explicit zeros preserved in first gap entry
        g_zero = next(g for g in gaps if g["kind"] == "recording_stitch")
        self.assertEqual(g_zero["sample_idx"], 0)
        self.assertEqual(g_zero["missing_packets"], 0)
        self.assertEqual(g_zero["missing_ms"], 0.0)
        self.assertEqual(g_zero["inter_gap_s"], 0.0)
        # None and absent entries defaulted to -1 / 1 / 0.0
        g_defaults = [g for g in gaps if g["sample_idx"] == -1]
        self.assertEqual(len(g_defaults), 2)
        for gd in g_defaults:
            self.assertEqual(gd["missing_packets"], 1)
            self.assertEqual(gd["missing_ms"], 0.0)
            self.assertEqual(gd["kind"], "packet_drop")
        # Valid runs exclude the 500-sample flatline and 250-sample NaN tail
        self.assertTrue(
            any(
                r["sample_start"] == 0 and r["sample_end"] == 1000 for r in runs
            )
        )
        self.assertTrue(
            any(
                r["sample_start"] == 1500 and r["sample_end"] == 2500
                for r in runs
            )
        )


class TestLocalizedErrorsAndWeakrefRegistries(unittest.TestCase):
    """Locale-isolated error replay, weakref figure registries, and API hygiene."""

    def test_uncached_localized_error_replay(self) -> None:
        _cached_load_and_process_data.clear()
        script = f"""
import sys
sys.path.insert(0, {str(APP_DIR)!r})
from core.i18n import install_streamlit_i18n_adapter
from model import _cached_load_and_process_data
install_streamlit_i18n_adapter()
_cached_load_and_process_data(b'{{')
"""
        seen_errors: dict[str, str] = {}
        for lang in ("de", "zh", "en"):
            at = AppTest.from_string(script, default_timeout=15)
            at.session_state[i18n.KEY_UI_LANG] = lang
            at.run()
            self.assertEqual(len(at.error), 1)
            seen_errors[lang] = at.error[0].value

        self.assertNotEqual(seen_errors["de"], seen_errors["zh"])
        self.assertNotEqual(seen_errors["zh"], seen_errors["en"])
        self.assertNotEqual(seen_errors["de"], seen_errors["en"])
        self.assertIn("Invalid JSON file", seen_errors["en"])

    def test_weakref_figure_registries_never_evict_live_figures(
        self,
    ) -> None:
        fig = go.Figure(go.Scatter(y=[1.0, 2.0]))
        fig.update_layout(title="Left Hemisphere")
        i18n.localize_plotly_figure(fig, "de")
        plot_style.apply_plot_style_to_figure(
            fig, plot_style.PlotStyleConfig(font_scale=1.15)
        )

        # Allocate 320 additional live figures to exceed the old 256 cap
        live_others = [go.Figure(go.Scatter(y=[0.0, 1.0])) for _ in range(320)]
        for other in live_others:
            other.update_layout(title="Right Hemisphere")
            i18n.localize_plotly_figure(other, "zh")
            plot_style.apply_plot_style_to_figure(
                other, plot_style.PlotStyleConfig(font_scale=1.05)
            )

        self.assertIn(id(fig), i18n._I18N_FIG_BASE_REGISTRY)
        html_bytes = ClinicalReportExporter.generate_readonly_html_report(
            captured_figures=[{"section": "BrainSense Streaming", "fig": fig}],
            ui_state={i18n.KEY_UI_LANG: "en"},
        )
        self.assertEqual(fig.layout.title.text, "Linke Hemisphäre")
        html_text = html_bytes.decode("utf-8")
        self.assertNotIn(json.dumps("Linke Hemisphäre")[1:-1], html_text)
        self.assertIn("Left Hemisphere", html_text)
        i18n.localize_plotly_figure(fig, "en")
        self.assertEqual(fig.layout.title.text, "Left Hemisphere")
        self.assertEqual(len(live_others), 320)

    def test_unused_helpers_removed(self) -> None:
        self.assertFalse(hasattr(diag, "_clean_enum_suffix"))
        self.assertFalse(hasattr(plot_style.PlotStyleConfig, "with_preset"))
        self.assertFalse(
            hasattr(plot_style, "resolve_writable_user_plot_settings_path")
        )
        self.assertFalse(hasattr(plot_style, "save_user_plot_style_override"))


if __name__ == "__main__":
    unittest.main()
