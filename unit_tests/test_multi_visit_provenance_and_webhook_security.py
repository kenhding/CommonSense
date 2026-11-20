"""Multi-Visit Therapy Provenance, Zero-PHI Notes & Webhook Sanitization Tests.

Covers:
- Long `ClinicianNotes` (>128 chars and >600 words) component-token Zero-PHI
  redaction and Windows extended-length (`\\\\?\\`) path scrubbing
- Instance-isolated `scrub_report_user_note` fail-closed behavior on round-tripped
  or evicted crash reports and concurrent same-site `ERR-XXXXXX` isolation
- Webhook Markdown sanitizer protection against reference-image beacons, backtick
  alt-text/URL escapes, nested HTML `<img`/`<picture><source srcset>`, `javascript:`
  autolinks/multiline references, while preserving ```` ``` ```` and `~~~` fences
- Multi-visit duplicate-filename (`Report.json` x2) therapy provenance, same-day
  clinic interrogation `LFPTrendLogs` afternoon epoch preservation, and `src{i}:`
  session-ID namespacing across merged pruned datasets
- Reprogrammed hardware aDBS epoch residency, `Synced` custom-threshold epoch
  scoping (`simulated_custom_on_adbs`), `AdaptiveModeSequence=[False]` open-loop
  classification, and `NaN`/`Inf` custom threshold rejection
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import unittest
from unittest.mock import patch
import urllib.parse

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
if str(APP_DIR / "unit_tests") not in sys.path:
    sys.path.insert(0, str(APP_DIR / "unit_tests"))

from core import diagnostics as diag  # noqa: E402
from core import plot_style  # noqa: E402
from core.i18n import tr_text  # noqa: E402
from core.report_exporter import ClinicalReportExporter  # noqa: E402
from dsp.fooof_analyzer import quantify_beta_bursts_and_trends  # noqa: E402
from model import (  # noqa: E402
    DataModel,
    _cached_load_and_process_data,
)
from processor import DataProcessor  # noqa: E402
from view import DataView  # noqa: E402


def _make_visit_session(
    *,
    session_date: str,
    rec_dt: str,
    stim_status: str,
    rate_hz: int,
    lfp_amp_ma: float | None = None,
) -> dict:
    doc: dict = {
        "SessionDate": session_date,
        "PatientInformation": {
            "Final": {
                "PatientFirstName": "Alex",
                "PatientLastName": "Mustermann",
            }
        },
        "DeviceInformation": {
            "Final": {"NeurostimulatorSerialNumber": "NPC7001"}
        },
        "Stimulation": {
            "InitialStimStatus": stim_status,
            "FinalStimStatus": stim_status,
        },
        "Groups": {
            "Initial": [
                {
                    "GroupId": "GroupIdDef.GROUP_A",
                    "ActiveGroup": True,
                    "ProgramSettings": {"RateInHertz": rate_hz},
                }
            ],
            "Final": [
                {
                    "GroupId": "GroupIdDef.GROUP_A",
                    "ActiveGroup": True,
                    "ProgramSettings": {"RateInHertz": rate_hz},
                }
            ],
        },
        "BrainSenseTimeDomain": [
            {
                "FirstPacketDateTime": rec_dt,
                "Channel": "ZERO_TWO_LEFT",
                "SampleRateInHz": 250,
                "TimeDomainData": [float((i % 7) - 3) for i in range(250)],
            }
        ],
    }
    if lfp_amp_ma is not None:
        doc["BrainSenseLfp"] = [
            {
                "FirstPacketDateTime": rec_dt,
                "Channel": "ZERO_TWO_LEFT",
                "TherapySnapshot": {
                    "Left": {"FrequencyInHertz": 20.0},
                    "Right": {"FrequencyInHertz": 20.0},
                },
                "LfpData": [
                    {
                        "TicksInMs": 0,
                        "Left": {"LFP": 50.0, "mA": lfp_amp_ma},
                        "Right": {"LFP": 45.0, "mA": lfp_amp_ma},
                    }
                ],
            }
        ]
    return doc


class TestZeroPhiNotesAndWebhookSanitization(unittest.TestCase):
    """Zero-PHI clinician note scrubbing, fail-closed context, and GAS webhook."""

    def setUp(self) -> None:
        _cached_load_and_process_data.clear()

    def test_long_clinician_notes_and_identity_redaction(
        self,
    ) -> None:
        marker = "SYNTHCLINICIANUNIQUE"
        umlaut_marker = "SörensenUniqueMarker"
        for target_len in (120, 128, 129, 260, 1200):
            prefix = (
                "Follow-up note: Parkinson patient clinically stable under "
                "bilateral STN schedule; identifier "
                f"{marker} and consultant ({umlaut_marker}): "
            )
            pad_len = max(0, target_len - len(prefix))
            note_val = prefix + ("x" * pad_len)
            doc = {
                "SessionDate": "2025-05-01T09:00:00Z",
                "PatientInformation": {
                    "Final": {
                        "PatientFirstName": "Elena",
                        "PatientLastName": "Testperson",
                        "ClinicianNotes": note_val,
                    }
                },
            }
            model = DataModel()
            model.load_and_process_data(
                json.dumps(doc).encode("utf-8"), file_name="session.json"
            )
            terms = diag.collect_sensitive_terms_from_model(model)
            self.assertIn(marker, terms)
            self.assertIn(umlaut_marker, terms)

            user_note = (
                f"Crash while reviewing Parkinson STN trace for {marker} "
                f"with {umlaut_marker}."
            )
            scrubbed_text = diag.scrub_zero_phi_text(
                user_note, sensitive_terms=terms, max_len=500
            )
            self.assertNotIn(marker, scrubbed_text)
            self.assertNotIn(umlaut_marker, scrubbed_text)
            self.assertIn("Parkinson", scrubbed_text)
            self.assertIn("STN", scrubbed_text)

            try:
                raise RuntimeError(
                    f"Parser failed on note token {marker} / {umlaut_marker}"
                )
            except RuntimeError as exc:
                rep = diag.build_zero_phi_crash_report(
                    exc,
                    panel="LFP Timeline",
                    model=model,
                    recorder=diag.FlightRecorder({}),
                )

            self.assertTrue(rep.get("zero_phi_attestation"))
            scrubbed_note = diag.scrub_report_user_note(rep, user_note)
            self.assertNotIn(marker, scrubbed_note)
            self.assertNotIn(umlaut_marker, scrubbed_note)
            surfaces = [
                json.dumps(rep),
                diag.format_github_issue_markdown(rep, user_note=user_note),
                diag.build_mailto_fallback_url(rep, user_note=user_note),
            ]
            for surf in surfaces:
                self.assertNotIn(marker, surf)
                self.assertNotIn(umlaut_marker, surf)

        # Live Streamlit AppTest error-card download payload check (>200-char ClinicianNotes)
        app_code = f"""
import json, sys
from unittest.mock import patch
sys.path.insert(0, {json.dumps(str(APP_DIR))})
import streamlit as st
from core import diagnostics as d
from model import DataModel
from view import DataView
marker = 'SYNTHCLINICIANUNIQUE'
note = marker + ' reviewed the recording. ' + ('x' * 200)
m = DataModel()
m.load_and_process_data(
    json.dumps({{'PatientInformation': {{'Final': {{'PatientFirstName': 'Unknown', 'PatientLastName': 'Unknown', 'ClinicianNotes': note}}}}}}).encode(),
    file_name='synthetic.json',
)
try:
    raise ValueError('Synthetic safe error')
except ValueError as e:
    report = d.build_zero_phi_crash_report(e, model=m, panel='Long clinician note')
captured = []
def _capture_dl(*args, **kw):
    captured.append(json.loads(kw.get('data') or args[1]))
    return False
with patch.object(st, 'download_button', side_effect=_capture_dl):
    DataView().display_clinical_error_boundary_card(report, key_suffix='synth')
st.json({{'downloads': captured}})
"""
        at = AppTest.from_string(app_code, default_timeout=30).run()
        at.text_input[0].set_value(
            "Review requested by SYNTHCLINICIANUNIQUE"
        ).run()
        self.assertEqual(len(at.exception), 0)
        dl_payload = json.loads(at.json[-1].value)["downloads"][0]
        self.assertTrue(dl_payload["zero_phi_attestation"])
        self.assertNotIn(
            "SYNTHCLINICIANUNIQUE", dl_payload.get("reporter_note", "")
        )
        self.assertIn("<REDACTED_PHI>", dl_payload.get("reporter_note", ""))

    def test_webhook_markdown_sanitizer_adversarial_matrix(
        self,
    ) -> None:
        node_bin = shutil.which("node")
        self.assertIsNotNone(node_bin, "Node.js is required to test webhook.gs")
        gs_path = APP_DIR / "tools" / "google_apps_script_bug_webhook.gs"
        probe_js = f"""
const fs = require('fs');
const vm = require('vm');
const code = fs.readFileSync({json.dumps(str(gs_path))}, 'utf8');
const ctx = {{ console, Date, Math, JSON, String, RegExp, parseInt, isNaN }};
vm.createContext(ctx);
vm.runInContext(code, ctx);
const cases = {{
  inline: '![probe](https://example.invalid/x.png)',
  full: '![probe][x]\\n\\n[x]: https://example.invalid/x.png',
  collapsed: '![x][]\\n\\n[x]: https://example.invalid/x.png',
  shortcut: '![x]\\n\\n[x]: https://example.invalid/x.png',
  backtick_alt: '![probe `label`](https://example.invalid/x.png)',
  backtick_url: '![probe](https://example.invalid/`x`.png)',
  multiline_alt: '![probe\\n`label`](https://example.invalid/x.png)',
  legit_code: '`![probe](https://example.invalid/x.png)`',
  nested_code: '`` ` ![probe](https://example.invalid/x.png) ` ``',
  fenced_code: '```md\\n![probe](https://example.invalid/x.png)\\n```',
  entity_scheme: '[probe](java&#115;cript:alert(1))',
  tab_scheme: '[probe](java\\tscript:alert(1))',
  reference_inside_quote: '> ![probe][x]\\n>\\n> [x]: https://example.invalid/x.png',
  mention_outside: 'cc @octocat and `@kept`',
}};
const out = {{}};
for (const [k, v] of Object.entries(cases)) {{
  out[k] = ctx._sanitizeUntrustedMarkdown(v);
}}
process.stdout.write(JSON.stringify(out));
"""
        proc = subprocess.run(
            [str(node_bin), "-e", probe_js],
            check=True,
            capture_output=True,
            text=True,
        )
        sanitized = json.loads(proc.stdout)
        for img_key in (
            "inline",
            "full",
            "collapsed",
            "shortcut",
            "backtick_alt",
            "backtick_url",
            "multiline_alt",
            "reference_inside_quote",
        ):
            val = sanitized[img_key]
            self.assertNotIn(
                "![", val, f"Image syntax survived in {img_key}: {val}"
            )
            self.assertNotIn(
                "https://example.invalid/x.png",
                val,
                f"Beacon URL survived in {img_key}: {val}",
            )
            self.assertIn("[image-removed]", val)

        self.assertEqual(
            sanitized["legit_code"], "`![probe](https://example.invalid/x.png)`"
        )
        self.assertEqual(
            sanitized["nested_code"],
            "`` ` ![probe](https://example.invalid/x.png) ` ``",
        )
        self.assertIn("![probe]", sanitized["fenced_code"])
        self.assertEqual(sanitized["entity_scheme"], "probe")
        self.assertEqual(sanitized["tab_scheme"], "probe")
        self.assertEqual(
            sanitized["mention_outside"], "cc `@octocat` and `@kept`"
        )

    def test_scrub_report_user_note_fails_closed_and_avoids_id_collision(
        self,
    ) -> None:
        """scrub_report_user_note fails closed on evicted JSON copies & avoids ERR collisions."""

        def _make_model(first_name: str) -> DataModel:
            dm = DataModel()
            dm.load_and_process_data(
                json.dumps(
                    {
                        "PatientInformation": {
                            "Final": {
                                "PatientFirstName": first_name,
                                "PatientLastName": "Synthetic",
                            }
                        }
                    }
                ).encode("utf-8"),
                file_name="synthetic.json",
            )
            return dm

        def _same_site_crash(dm: DataModel) -> dict:
            try:
                raise RuntimeError("Identical callsite crash")
            except RuntimeError as exc:
                return diag.build_zero_phi_crash_report(
                    exc,
                    panel="BrainSense Streaming",
                    model=dm,
                    recorder=diag.FlightRecorder({}),
                )

        m_a = _make_model("SYNTH_ALICE_COLLISION")
        m_b = _make_model("SYNTH_BOB_COLLISION")
        rep_a = _same_site_crash(m_a)
        rep_b = _same_site_crash(m_b)
        self.assertEqual(rep_a["report_id"], rep_b["report_id"])

        # Plain dict(rep_a) still resolves merged live/ephemeral terms without leaking rep_a PHI
        note_a = diag.scrub_report_user_note(
            dict(rep_a), "Note about SYNTH_ALICE_COLLISION"
        )
        self.assertNotIn("SYNTH_ALICE_COLLISION", note_a)

        # JSON-rehydrated dict fails CLOSED once redaction context is evicted/expired
        rehydrated_a = json.loads(json.dumps(rep_a))
        with diag._DIAG_REDACTION_LOCK:
            saved_live = dict(diag._LIVE_REPORT_CTX)
            saved_ctx = diag._EPHEMERAL_CTX_TERMS.copy()
            saved_rep = diag._EPHEMERAL_REPORT_TERMS.copy()
            try:
                diag._LIVE_REPORT_CTX.clear()
                diag._EPHEMERAL_CTX_TERMS.clear()
                diag._EPHEMERAL_REPORT_TERMS.clear()
                closed_note = diag.scrub_report_user_note(
                    rehydrated_a,
                    "Plaintext leak check SYNTH_ALICE_COLLISION",
                )
            finally:
                diag._LIVE_REPORT_CTX.clear()
                diag._LIVE_REPORT_CTX.update(saved_live)
                diag._EPHEMERAL_CTX_TERMS.clear()
                diag._EPHEMERAL_CTX_TERMS.update(saved_ctx)
                diag._EPHEMERAL_REPORT_TERMS.clear()
                diag._EPHEMERAL_REPORT_TERMS.update(saved_rep)

        self.assertEqual(closed_note, diag._EXPIRED_NOTE_PLACEHOLDER)
        self.assertNotIn("SYNTH_ALICE_COLLISION", closed_note)

    def test_scrub_zero_phi_windows_extended_path_and_650_word_clinician_notes(
        self,
    ) -> None:
        """scrub_zero_phi_text redacts \\\\?\\ Windows paths & >600-word ClinicianNotes."""
        win_ext_paths = [
            r"\\?\C:\Users\Maria Weber\visit.json",
            r"\\.\D:\Clinic Share\Maria Weber\session_export.json",
        ]
        for raw_p in win_ext_paths:
            scrubbed_p = diag.scrub_zero_phi_text(raw_p, max_len=500)
            self.assertNotIn("Maria", scrubbed_p)
            self.assertNotIn("Weber", scrubbed_p)
            self.assertNotIn("visit.json", scrubbed_p)
            self.assertNotIn("session_export.json", scrubbed_p)

        long_650_note = (
            " ".join(["Parkinson"] * 650)
            + " consultant DR_KLEIN_TAIL_MARKER end."
        )
        dm = DataModel()
        dm.load_and_process_data(
            json.dumps(
                {
                    "PatientInformation": {
                        "Final": {
                            "PatientFirstName": "Synthetic",
                            "PatientLastName": "Patient",
                            "ClinicianNotes": long_650_note,
                        }
                    }
                }
            ).encode("utf-8"),
            file_name="long_words.json",
        )
        terms = diag.collect_sensitive_terms_from_model(dm)
        self.assertIn("DR_KLEIN_TAIL_MARKER", terms)
        scrubbed_tail = diag.scrub_zero_phi_text(
            "Escalated to DR_KLEIN_TAIL_MARKER during STN review.",
            sensitive_terms=terms,
            max_len=500,
        )
        self.assertNotIn("DR_KLEIN_TAIL_MARKER", scrubbed_tail)
        self.assertIn("STN", scrubbed_tail)

    def test_webhook_sanitizer_blocks_nested_html_picture_autolink_ref_and_preserves_fences(
        self,
    ) -> None:
        """Webhook sanitizer blocks nested HTML/srcset/autolinks & keeps fenced code."""
        node_bin = shutil.which("node")
        self.assertIsNotNone(node_bin, "Node.js is required to test webhook.gs")
        gs_path = APP_DIR / "tools" / "google_apps_script_bug_webhook.gs"
        probe_js = f"""
const fs = require('fs');
const vm = require('vm');
const code = fs.readFileSync({json.dumps(str(gs_path))}, 'utf8');
const ctx = {{ console, Date, Math, JSON, String, RegExp, parseInt, isNaN }};
vm.createContext(ctx);
vm.runInContext(code, ctx);
const cases = {{
  nested_img: '<<img >img src="https://attacker.tld/x.png">',
  picture_srcset: '<picture><source srcset="https://attacker.tld/x.png"></picture>',
  anchor_js: '<a href="javascript:alert(1)">click</a>',
  autolink_js: '<javascript:alert(1)>',
  multiline_ref_js: '[click][x]\\n\\n[x]:\\n javascript:alert(1)',
  backtick_fence: '```text\\n<iframe_bridge>\\n@decorator\\n```',
  tilde_fence: '~~~\\n<iframe_bridge>\\n@decorator\\n~~~',
}};
const out = {{}};
for (const [k, v] of Object.entries(cases)) {{
  out[k] = ctx._sanitizeUntrustedMarkdown(v);
}}
process.stdout.write(JSON.stringify(out));
"""
        proc = subprocess.run(
            [str(node_bin), "-e", probe_js],
            check=True,
            capture_output=True,
            text=True,
        )
        sanitized = json.loads(proc.stdout)
        import markdown

        for atk_key in (
            "nested_img",
            "picture_srcset",
            "anchor_js",
            "autolink_js",
            "multiline_ref_js",
        ):
            raw_val = sanitized[atk_key]
            rendered = markdown.markdown(raw_val).lower()
            for forbidden in (
                "<img",
                "<picture",
                "<source",
                "srcset",
                "attacker.tld",
                "javascript:",
            ):
                self.assertNotIn(
                    forbidden,
                    raw_val.lower(),
                    f"{forbidden!r} survived raw sanitization in {atk_key}: {raw_val}",
                )
                self.assertNotIn(
                    forbidden,
                    rendered,
                    f"{forbidden!r} survived Markdown render in {atk_key}: {rendered}",
                )

        for fence_key in ("backtick_fence", "tilde_fence"):
            fenced = sanitized[fence_key]
            self.assertIn("<iframe_bridge>", fenced)
            self.assertIn("@decorator", fenced)
            self.assertNotIn("`@decorator`", fenced)

    def test_dead_plot_style_helper_removed(self) -> None:
        self.assertFalse(hasattr(plot_style, "clear_plot_style_disk_cache"))

    def test_unicode_cjk_emdash_and_script_boundary_clinician_notes(
        self,
    ) -> None:
        """Verify >400-char CJK punctuation, em-dash, and script-boundary notes redact cleanly."""
        cjk_marker = "测试医生甲"
        tail_cjk_marker = "合成标记乙"
        emdash_marker = "SYNTHCLINICIANMARKER"
        tail_ascii_marker = "SYNTHTAILMARKER"
        script_ascii_marker = "SYNTHSCRIPTDOCTOR"

        note_cases = [
            (
                "chinese_punct_long",
                (
                    f"{cjk_marker}，记录良好，建议复诊；本次记录使用脑深部电刺激"
                    "（Parkinson双侧STN），随访情况稳定。"
                    + ("本次记录使用脑深部电刺激，随访情况稳定。" * 22)
                    + f"复诊顾问：{tail_cjk_marker}（{tail_ascii_marker}）。"
                ),
                (cjk_marker, tail_cjk_marker, tail_ascii_marker),
                400,
            ),
            (
                "emdash_long",
                (
                    f"{emdash_marker}—Parkinson—STN—"
                    + ("clinical—recording–review—" * 22)
                    + f"consultant—{tail_ascii_marker}"
                ),
                (emdash_marker, tail_ascii_marker),
                500,
            ),
            (
                "cjk_latin_script_boundary",
                (
                    f"{cjk_marker}{script_ascii_marker}"
                    + ("随访记录稳定STN双侧刺激" * 32)
                ),
                (cjk_marker, script_ascii_marker),
                400,
            ),
        ]

        for case_name, note_text, markers, min_chars in note_cases:
            self.assertGreater(
                len(note_text),
                min_chars,
                f"{case_name} note length {len(note_text)} <= {min_chars}",
            )
            dm = DataModel()
            dm.load_and_process_data(
                json.dumps(
                    {
                        "PatientInformation": {
                            "Final": {
                                "PatientFirstName": "Unknown",
                                "PatientLastName": "Unknown",
                                "ClinicianNotes": note_text,
                            }
                        }
                    },
                    ensure_ascii=False,
                ).encode("utf-8"),
                file_name="synthetic.json",
            )
            try:
                raise ValueError(
                    f"Synthetic pipeline failure with {' / '.join(markers)}"
                )
            except ValueError as exc:
                rep = diag.build_zero_phi_crash_report(
                    exc,
                    panel="Unicode clinician note",
                    model=dm,
                    recorder=diag.FlightRecorder({}),
                )

            self.assertTrue(rep.get("zero_phi_attestation"))
            rep_copy = rep.copy()
            self.assertEqual(rep_copy.redaction_ctx_id, rep.redaction_ctx_id)

            user_note = (
                "Crash while reviewing Parkinson STN recording for "
                + " and ".join(markers)
            )
            scrubbed_note = diag.scrub_report_user_note(rep_copy, user_note)
            md_body = diag.format_github_issue_markdown(
                rep, user_note=user_note
            )
            mailto_decoded = urllib.parse.unquote(
                diag.build_mailto_fallback_url(rep, user_note=user_note)
            )

            for marker in markers:
                self.assertNotIn(
                    marker,
                    scrubbed_note,
                    f"{marker!r} leaked in scrub_report_user_note ({case_name})",
                )
                self.assertNotIn(
                    marker,
                    json.dumps(rep, ensure_ascii=False),
                    f"{marker!r} leaked in crash JSON ({case_name})",
                )
                self.assertNotIn(
                    marker,
                    md_body,
                    f"{marker!r} leaked in GitHub Markdown ({case_name})",
                )
                self.assertNotIn(
                    marker,
                    mailto_decoded,
                    f"{marker!r} leaked in mailto URL ({case_name})",
                )

            for preserved in ("Parkinson", "STN"):
                self.assertIn(preserved, scrubbed_note)
                self.assertIn(preserved, md_body)
                self.assertIn(preserved, mailto_decoded)

        # Live Streamlit AppTest error-card JSON download verification
        app_code = f"""
import json, sys
from unittest.mock import patch
sys.path.insert(0, {json.dumps(str(APP_DIR))})
import streamlit as st
from core import diagnostics as d
from model import DataModel
from view import DataView

case = st.selectbox('Synthetic note case', ['Chinese', 'Em dash', 'Script'])
if case == 'Chinese':
    marker = {cjk_marker!r}
    note = marker + '，记录良好，建议复诊。' + ('本次记录使用脑深部电刺激，随访情况稳定。' * 22)
elif case == 'Em dash':
    marker = {emdash_marker!r}
    note = marker + '—' + ('clinical—recording—review—' * 22)
else:
    marker = {script_ascii_marker!r}
    note = {cjk_marker!r} + marker + ('随访记录稳定STN双侧刺激' * 32)

m = DataModel()
m.load_and_process_data(
    json.dumps(
        {{'PatientInformation': {{'Final': {{'PatientFirstName': 'Unknown', 'PatientLastName': 'Unknown', 'ClinicianNotes': note}}}}}},
        ensure_ascii=False,
    ).encode('utf-8'),
    file_name='synthetic.json',
)
try:
    raise ValueError('Synthetic safe error')
except ValueError as e:
    report = d.build_zero_phi_crash_report(e, model=m, panel='Unicode clinician note')

captured = []
def _capture_dl(*args, **kw):
    captured.append(json.loads(kw.get('data') or args[1]))
    return False

with patch.object(st, 'download_button', side_effect=_capture_dl):
    DataView().display_clinical_error_boundary_card(report, key_suffix='unicode_card')
st.json({{'downloads': captured, 'note_chars': len(note), 'marker': marker}})
"""
        for case_label, expected_marker, min_len in (
            ("Chinese", cjk_marker, 400),
            ("Em dash", emdash_marker, 500),
            ("Script", script_ascii_marker, 400),
        ):
            at = AppTest.from_string(app_code, default_timeout=30).run()
            at.selectbox[0].set_value(case_label).run()
            at.text_input[0].set_value(
                f"Parkinson STN review requested by {expected_marker}"
            ).run()
            self.assertEqual(
                len(at.exception),
                0,
                f"AppTest raised in {case_label}: {[str(e.value) for e in at.exception]}",
            )
            res_data = json.loads(at.json[-1].value)
            self.assertGreater(res_data["note_chars"], min_len)
            dl_payload = res_data["downloads"][0]
            self.assertTrue(dl_payload["zero_phi_attestation"])
            rep_note = dl_payload.get("reporter_note", "")
            self.assertNotIn(expected_marker, rep_note)
            self.assertNotIn(
                expected_marker, json.dumps(dl_payload, ensure_ascii=False)
            )
            self.assertIn("Parkinson", rep_note)
            self.assertIn("STN", rep_note)

    def test_webhook_escaped_backtick_and_invalid_fence_do_post_sanitization(
        self,
    ) -> None:
        """Verify escaped backticks & invalid backtick fence info strings disarm via doPost."""
        node_bin = shutil.which("node")
        self.assertIsNotNone(node_bin, "Node.js is required to test webhook.gs")
        gs_path = APP_DIR / "tools" / "google_apps_script_bug_webhook.gs"
        probe_js = f"""
const fs = require('node:fs');
const vm = require('node:vm');
const source = fs.readFileSync({json.dumps(str(gs_path))}, 'utf8');
const posts = [];
const sandbox = {{
  Date, JSON, String, Math, RegExp, parseInt, isNaN,
  ContentService: {{
    MimeType: {{ JSON: 'json' }},
    createTextOutput: x => ({{ value: x, setMimeType() {{ return this; }} }}),
  }},
  LockService: {{
    getScriptLock: () => ({{ tryLock: () => true, releaseLock() {{}} }}),
  }},
  CacheService: {{
    getScriptCache: () => ({{ get: () => 0, put() {{}} }}),
  }},
  PropertiesService: {{
    getScriptProperties: () => ({{
      getProperty: k => ({{
        GITHUB_TOKEN: 'TEST_DUMMY_TOKEN',
        GITHUB_REPO: 'example/synthetic',
        FALLBACK_EMAIL: '',
      }}[k]),
    }}),
  }},
  UrlFetchApp: {{
    fetch: (url, options) => {{
      if (options.method === 'post') {{
        posts.push(JSON.parse(options.payload));
      }}
      return {{
        getResponseCode: () => (options.method === 'get' ? 200 : 201),
        getContentText: () => (options.method === 'get' ? '[]' : '{{"number":1}}'),
      }};
    }},
  }},
  MailApp: {{
    sendEmail: () => {{ throw new Error('outbound mail disabled'); }},
  }},
}};
vm.createContext(sandbox);
vm.runInContext(source, sandbox);

const inputs = {{
  escaped_code_start: '\\\\`![probe](https://example.invalid/x.png)`',
  escaped_code_both: '\\\\`![probe](https://example.invalid/x.png)\\\\`',
  escaped_code_html: '\\\\`<img src="https://example.invalid/x.png">`',
  escaped_mention: '\\\\`@externalreviewer`',
  invalid_fence_compact: '```info`bad\\n![probe](https://example.invalid/x.png)\\n```',
  invalid_fence_spaced: '``` foo `bar`\\n![probe](https://example.invalid/x.png)\\n```',
  legitimate_inline: '`<iframe_bridge> <object at 0x123> @decorator`',
  legitimate_fenced: '```python\\n<iframe_bridge>\\n<object at 0x123>\\n@decorator\\n```',
  legitimate_tilde: '~~~python\\n<iframe_bridge>\\n<object at 0x123>\\n@decorator\\n~~~',
}};

const out = {{}};
for (const [name, input] of Object.entries(inputs)) {{
  const before = posts.length;
  const sanitized = sandbox._sanitizeUntrustedMarkdown(input);
  const res = sandbox.doPost({{
    postData: {{
      contents: JSON.stringify({{
        schema: 'commonsense_bug_report_v1',
        report_id: 'ERR-ABCDEF',
        markdown_body: input,
      }}),
    }},
  }});
  out[name] = {{
    sanitized,
    response: JSON.parse(res.value),
    posted_body: posts.length > before ? posts[posts.length - 1].body : null,
  }};
}}
process.stdout.write(JSON.stringify(out));
"""
        proc = subprocess.run(
            [str(node_bin), "-e", probe_js],
            check=True,
            capture_output=True,
            text=True,
        )
        results = json.loads(proc.stdout)
        import markdown

        for atk_key in (
            "escaped_code_start",
            "escaped_code_both",
            "escaped_code_html",
            "invalid_fence_compact",
            "invalid_fence_spaced",
        ):
            entry = results[atk_key]
            self.assertTrue(entry["response"]["ok"])
            for surface_label, surface_val in (
                ("sanitized", entry["sanitized"]),
                ("posted_body", entry["posted_body"] or ""),
            ):
                self.assertNotIn(
                    "![",
                    surface_val,
                    f"Image syntax survived in {atk_key}/{surface_label}: {surface_val}",
                )
                self.assertNotIn(
                    "<img",
                    surface_val.lower(),
                    f"<img survived in {atk_key}/{surface_label}: {surface_val}",
                )
                self.assertNotIn(
                    "https://example.invalid/x.png",
                    surface_val,
                    f"Beacon URL survived in {atk_key}/{surface_label}: {surface_val}",
                )
                rendered_html = markdown.markdown(surface_val).lower()
                self.assertNotIn(
                    "<img",
                    rendered_html,
                    f"Rendered <img> in {atk_key}/{surface_label}: {rendered_html}",
                )

        mention_entry = results["escaped_mention"]
        self.assertIn("`@externalreviewer`", mention_entry["sanitized"])
        self.assertIn("`@externalreviewer`", mention_entry["posted_body"] or "")

        for safe_key in (
            "legitimate_inline",
            "legitimate_fenced",
            "legitimate_tilde",
        ):
            safe_entry = results[safe_key]
            self.assertIn("<iframe_bridge>", safe_entry["sanitized"])
            self.assertIn("<object at 0x123>", safe_entry["sanitized"])
            self.assertIn("@decorator", safe_entry["sanitized"])
            self.assertNotIn("`@decorator`", safe_entry["sanitized"])
            self.assertIn("<iframe_bridge>", safe_entry["posted_body"] or "")


class TestMultiVisitProvenanceAndAdaptiveResidency(unittest.TestCase):
    """Multi-visit duplicate-filename provenance, snapshot reload, and aDBS residency."""

    def setUp(self) -> None:
        _cached_load_and_process_data.clear()

    def test_duplicate_filename_therapy_provenance_both_orders(
        self,
    ) -> None:
        jan_off = _make_visit_session(
            session_date="2025-01-10T09:00:00Z",
            rec_dt="2025-01-10T09:05:00Z",
            stim_status="StimStatusDef.OFF",
            rate_hz=130,
        )
        apr_on = _make_visit_session(
            session_date="2025-04-10T09:00:00Z",
            rec_dt="2025-04-10T09:05:00Z",
            stim_status="StimStatusDef.ON",
            rate_hz=165,
            lfp_amp_ma=2.4,
        )
        b_jan = json.dumps(jan_off).encode("utf-8")
        b_apr = json.dumps(apr_on).encode("utf-8")

        for blobs in ([b_jan, b_apr], [b_apr, b_jan]):
            m = DataModel()
            m.load_and_process_multi(
                blobs, file_names=["Report.json", "Report.json"]
            )
            df = m.get_brainsense_timedomain_records().sort_values("Date Time")
            by_dt = dict(zip(df["Date Time"], df["DBS Settings"]))
            self.assertEqual(by_dt["2025-01-10T09:05:00Z"], "DBS-OFF / 0 mA")
            self.assertEqual(by_dt["2025-04-10T09:05:00Z"], "165 Hz DBS")

        # Also test direct _merge_json_list with two distinct active rates (130 Hz vs 165 Hz)
        jan_130 = _make_visit_session(
            session_date="2025-01-10T09:00:00Z",
            rec_dt="2025-01-10T09:05:00Z",
            stim_status="StimStatusDef.ON",
            rate_hz=130,
        )
        m_direct = DataModel()
        m_direct._json_data = m_direct._merge_json_list(
            [copy.deepcopy(jan_130), copy.deepcopy(apr_on)],
            file_names=["Report.json", "Report.json"],
        )
        df_dir = m_direct.get_brainsense_timedomain_records()
        by_dt_dir = dict(zip(df_dir["Date Time"], df_dir["DBS Settings"]))
        self.assertEqual(by_dt_dir["2025-01-10T09:05:00Z"], "130 Hz DBS")
        self.assertEqual(by_dt_dir["2025-04-10T09:05:00Z"], "165 Hz DBS")

    def test_snapshot_and_pruned_dataset_therapy_roundtrip(
        self,
    ) -> None:
        jan_off = _make_visit_session(
            session_date="2025-01-10T09:00:00Z",
            rec_dt="2025-01-10T09:05:00Z",
            stim_status="StimStatusDef.OFF",
            rate_hz=130,
        )
        apr_on = _make_visit_session(
            session_date="2025-04-10T09:00:00Z",
            rec_dt="2025-04-10T09:05:00Z",
            stim_status="StimStatusDef.ON",
            rate_hz=165,
        )
        m = DataModel()
        m.load_and_process_multi(
            [
                json.dumps(jan_off).encode("utf-8"),
                json.dumps(apr_on).encode("utf-8"),
            ],
            file_names=["Report.json", "Report.json"],
        )
        full_df = m.get_brainsense_timedomain_records().sort_values("Date Time")
        jan_df = full_df[
            full_df["Date Time"] == "2025-01-10T09:05:00Z"
        ].reset_index(drop=True)
        apr_df = full_df[
            full_df["Date Time"] == "2025-04-10T09:05:00Z"
        ].reset_index(drop=True)

        cases = [
            ("jan_only", jan_df, {"2025-01-10T09:05:00Z": "DBS-OFF / 0 mA"}, 1),
            ("apr_only", apr_df, {"2025-04-10T09:05:00Z": "165 Hz DBS"}, 1),
            (
                "both_visits",
                full_df,
                {
                    "2025-01-10T09:05:00Z": "DBS-OFF / 0 mA",
                    "2025-04-10T09:05:00Z": "165 Hz DBS",
                },
                2,
            ),
        ]
        for label, sel_df, expected_map, expected_sid_count in cases:
            export_ctx = {
                "selected_data": ["BrainSense Streaming"],
                "streaming": {
                    "BrainSense Streaming": {
                        "selected_records": sel_df,
                        "selected_channels": ["0-2 Left"],
                    }
                },
            }
            # 1. Reload full App Snapshot (.json and .dbs_session)
            snap_bytes = ClinicalReportExporter.build_snapshot_export_bytes(
                model=m, export_context=export_ctx
            )
            for ext in (".json", ".dbs_session"):
                m_rel = DataModel()
                m_rel.load_and_process_data(
                    snap_bytes, file_name=f"{label}{ext}"
                )
                rel_df = m_rel.get_brainsense_timedomain_records()
                self.assertEqual(
                    dict(zip(rel_df["Date Time"], rel_df["DBS Settings"])),
                    expected_map,
                )
                self.assertEqual(
                    len(m_rel.json_data.get("_session_therapy_by_id", {})),
                    expected_sid_count,
                )

            # 2. Reload standalone pruned dataset JSON directly
            pruned_dict = m.build_pruned_dataset(export_ctx)
            self.assertEqual(
                len(pruned_dict.get("_session_therapy_by_id", {})),
                expected_sid_count,
            )
            pruned_bytes = json.dumps(pruned_dict).encode("utf-8")
            m_pruned = DataModel()
            m_pruned.load_and_process_data(
                pruned_bytes, file_name=f"{label}_pruned.json"
            )
            pruned_df = m_pruned.get_brainsense_timedomain_records()
            self.assertEqual(
                dict(zip(pruned_df["Date Time"], pruned_df["DBS Settings"])),
                expected_map,
            )

    def test_reprogrammed_hardware_adbs_epochs_residency(
        self,
    ) -> None:
        raw_reprogrammed = {
            "SessionDate": "2025-04-01T12:00:00Z",
            "GroupHistory": [
                {
                    "SessionDate": "2025-01-01T00:00:00Z",
                    "Groups": [
                        {
                            "GroupId": "GroupIdDef.GROUP_A",
                            "ActiveGroup": True,
                            "ProgramSettings": {
                                "SensingChannel": [
                                    {
                                        "HemisphereLocation": "HemisphereLocationDef.Left",
                                        "Channel": "SensingElectrodeConfigDef.ZERO_TWO_LEFT",
                                        "FrequencyInHertz": 20,
                                        "UpperLfpThreshold": 200.0,
                                        "LowerLfpThreshold": 50.0,
                                        "AdaptiveTherapyStatus": "AdaptiveTherapyStatusDef.RUNNING",
                                    }
                                ]
                            },
                        }
                    ],
                },
                {
                    "SessionDate": "2025-04-01T00:00:00Z",
                    "Groups": [
                        {
                            "GroupId": "GroupIdDef.GROUP_A",
                            "ActiveGroup": True,
                            "ProgramSettings": {
                                "SensingChannel": [
                                    {
                                        "HemisphereLocation": "HemisphereLocationDef.Left",
                                        "Channel": "SensingElectrodeConfigDef.ZERO_TWO_LEFT",
                                        "FrequencyInHertz": 20,
                                        "UpperLfpThreshold": 20.0,
                                        "LowerLfpThreshold": 5.0,
                                        "AdaptiveTherapyStatus": "AdaptiveTherapyStatusDef.RUNNING",
                                    }
                                ]
                            },
                        }
                    ],
                },
            ],
            "DiagnosticData": {
                "LFPTrendLogs": {
                    "HemisphereLocationDef.Left": {
                        "2025-01-01T00:00:00Z": [
                            {
                                "DateTime": f"2025-01-01T10:{10 * i:02d}:00Z",
                                "LFP": 100.0,
                                "AmplitudeInMilliAmps": 2.0,
                            }
                            for i in range(6)
                        ]
                        + [
                            {
                                "DateTime": f"2025-01-01T11:{10 * i:02d}:00Z",
                                "LFP": 100.0,
                                "AmplitudeInMilliAmps": 2.0,
                            }
                            for i in range(4)
                        ],
                        "2025-04-01T00:00:00Z": [
                            {
                                "DateTime": f"2025-04-01T10:{10 * i:02d}:00Z",
                                "LFP": 10.0,
                                "AmplitudeInMilliAmps": 1.8,
                            }
                            for i in range(4)
                        ],
                    }
                }
            },
        }
        m = DataModel()
        m.load_and_process_data(
            json.dumps(raw_reprogrammed).encode("utf-8"),
            file_name="reprogrammed_adbs.json",
        )
        tl = m.get_data("LFP Timeline")

        # Default (unscoped) view isolates the latest active epoch (4 bins at 5/20)
        res_default = DataProcessor.compute_threshold_zone_residency(tl)[
            "hemispheres"
        ]["Left"]
        self.assertEqual(res_default["operating_regime"], "closed_loop_adbs")
        self.assertFalse(res_default["is_simulated"])
        self.assertEqual(res_default["n_closed_loop_bins"], 4)
        self.assertEqual(res_default["n_open_loop_bins"], 0)

        # Explicit multi-epoch window recognizes ALL 14 bins as closed-loop aDBS (0 open-loop cDBS!)
        res_explicit = DataProcessor.compute_threshold_zone_residency(
            tl, explicit_window=True
        )["hemispheres"]["Left"]
        self.assertEqual(
            res_explicit["operating_regime"], "reprogrammed_closed_loop_adbs"
        )
        self.assertTrue(res_explicit["is_simulated"])
        self.assertEqual(res_explicit["n_closed_loop_bins"], 14)
        self.assertEqual(res_explicit["n_open_loop_bins"], 0)
        self.assertEqual(
            res_explicit["contemporaneous_24h"]["pct_between"], 100.0
        )
        self.assertEqual(res_explicit["clinical_guidance"], "")

        # Verify DE & ZH translations exist for threshold source string
        for lang in ("de", "zh"):
            self.assertNotEqual(
                tr_text(res_explicit["threshold_source"], lang=lang),
                res_explicit["threshold_source"],
            )

    def test_same_date_key_afternoon_epochs_preserved_and_pruned_session_ids_namespaced(
        self,
    ) -> None:
        """Shared clinic-day LFPTrendLogs keep afternoon bins & pruned IDs namespace cleanly."""
        # 1. Two interrogations on the same day sharing date_key '2025-05-10T00:00:00Z'
        morning_export = {
            "SessionDate": "2025-05-10T11:00:00Z",
            "PatientInformation": {
                "Final": {
                    "PatientFirstName": "Synthetic",
                    "PatientLastName": "Patient",
                }
            },
            "DiagnosticData": {
                "LFPTrendLogs": {
                    "HemisphereLocationDef.Left": {
                        "2025-05-10T00:00:00Z": [
                            {
                                "DateTime": "2025-05-10T08:00:00Z",
                                "LFP": 410.0,
                                "AmplitudeInMilliAmps": 1.6,
                            },
                            {
                                "DateTime": "2025-05-10T09:00:00Z",
                                "LFP": 430.0,
                                "AmplitudeInMilliAmps": 1.6,
                            },
                        ]
                    }
                }
            },
        }
        evening_export = {
            "SessionDate": "2025-05-10T18:00:00Z",
            "PatientInformation": {
                "Final": {
                    "PatientFirstName": "Synthetic",
                    "PatientLastName": "Patient",
                }
            },
            "DiagnosticData": {
                "LFPTrendLogs": {
                    "HemisphereLocationDef.Left": {
                        "2025-05-10T00:00:00Z": [
                            {
                                "DateTime": "2025-05-10T09:00:00Z",
                                "LFP": 430.0,
                                "AmplitudeInMilliAmps": 1.6,
                            },
                            {
                                "DateTime": "2025-05-10T15:00:00Z",
                                "LFP": 510.0,
                                "AmplitudeInMilliAmps": 2.0,
                            },
                            {
                                "DateTime": "2025-05-10T17:00:00Z",
                                "LFP": 480.0,
                                "AmplitudeInMilliAmps": 2.0,
                            },
                        ]
                    }
                }
            },
        }
        b_morn = json.dumps(morning_export).encode("utf-8")
        b_even = json.dumps(evening_export).encode("utf-8")
        for blobs, fnames in (
            ([b_morn, b_even], ["morning.json", "evening.json"]),
            ([b_even, b_morn], ["evening.json", "morning.json"]),
        ):
            m_same_day = DataModel()
            m_same_day.load_and_process_multi(blobs, file_names=fnames)
            tl_same_day = m_same_day.get_data("LFP Timeline")
            self.assertEqual(len(tl_same_day), 1)
            iso_hours = [
                pd.Timestamp(dt).strftime("%Y-%m-%dT%H:%M")
                for dt, lfp in zip(
                    tl_same_day[0]["DateTime"], tl_same_day[0]["LFP"]
                )
                if lfp is not None
            ]
            self.assertEqual(
                iso_hours,
                [
                    "2025-05-10T08:00",
                    "2025-05-10T09:00",
                    "2025-05-10T15:00",
                    "2025-05-10T17:00",
                ],
            )

        # 2. Merging two standalone pruned exports with colliding 'sess_0:Report.json'
        sess_off = _make_visit_session(
            session_date="2025-01-10T09:00:00Z",
            rec_dt="2025-01-10T09:05:00Z",
            stim_status="StimStatusDef.OFF",
            rate_hz=130,
        )
        sess_180 = _make_visit_session(
            session_date="2025-06-10T09:00:00Z",
            rec_dt="2025-06-10T09:05:00Z",
            stim_status="StimStatusDef.ON",
            rate_hz=180,
            lfp_amp_ma=2.2,
        )
        pruned_list: list[bytes] = []
        for raw_doc in (sess_off, sess_180):
            dm_single = DataModel()
            dm_single.load_and_process_multi(
                [json.dumps(raw_doc).encode("utf-8")],
                file_names=["Report.json"],
            )
            sel_df = dm_single.get_brainsense_timedomain_records()
            pruned_doc = dm_single.build_pruned_dataset(
                {
                    "selected_data": ["BrainSense Streaming"],
                    "streaming": {
                        "BrainSense Streaming": {
                            "selected_records": sel_df,
                            "selected_channels": ["0-2 Left"],
                        }
                    },
                }
            )
            pruned_list.append(json.dumps(pruned_doc).encode("utf-8"))

        dm_merged_pruned = DataModel()
        dm_merged_pruned.load_and_process_multi(
            pruned_list, file_names=["pruned_a.json", "pruned_b.json"]
        )
        sid_keys = set(
            dm_merged_pruned.json_data.get("_session_therapy_by_id", {}).keys()
        )
        self.assertTrue(any(k.startswith("src0:") for k in sid_keys))
        self.assertTrue(any(k.startswith("src1:") for k in sid_keys))
        td_sids = [
            rec.get("_source_session_ids", [])
            for rec in dm_merged_pruned.json_data.get(
                "BrainSenseTimeDomain", []
            )
        ]
        self.assertTrue(
            any(s.startswith("src0:") for sids in td_sids for s in sids)
        )
        self.assertTrue(
            any(s.startswith("src1:") for sids in td_sids for s in sids)
        )
        merged_df = dm_merged_pruned.get_brainsense_timedomain_records()
        by_dt = dict(zip(merged_df["Date Time"], merged_df["DBS Settings"]))
        self.assertEqual(by_dt["2025-01-10T09:05:00Z"], "DBS-OFF / 0 mA")
        self.assertEqual(by_dt["2025-06-10T09:05:00Z"], "180 Hz DBS")

    def test_residency_synced_custom_thresholds_scoping_regime_false_adaptive_and_nan_inf(
        self,
    ) -> None:
        """Synced custom bounds scope to latest aDBS epoch; False mode & NaN/Inf handled."""
        dates_early = list(
            pd.date_range("2025-01-01 10:00", periods=10, freq="10min")
        )
        dates_latest = list(
            pd.date_range("2025-04-01 10:00", periods=4, freq="10min")
        )
        tl_reprog = [
            {
                "Hemisphere": "Left",
                "DateTime": dates_early + dates_latest,
                "LFP": [100.0] * 10 + [10.0] * 4,
                "UpperLfpThresholdSequence": [200.0] * 10 + [20.0] * 4,
                "LowerLfpThresholdSequence": [50.0] * 10 + [5.0] * 4,
                "AdaptiveModeSequence": [True] * 14,
                "MonitorFrequencySequence": [20.0] * 14,
            }
        ]

        # 1. Synced mode (explicit_window=False) with custom_thresholds stays scoped to latest 4 bins
        res_synced_custom = DataProcessor.compute_threshold_zone_residency(
            tl_reprog,
            custom_thresholds={"Left": {"upper": 15.0, "lower": 6.0}},
            explicit_window=False,
        )["hemispheres"]["Left"]
        self.assertEqual(res_synced_custom["all_24h"]["n_samples"], 4)
        self.assertEqual(
            res_synced_custom["operating_regime"], "simulated_custom_on_adbs"
        )
        self.assertTrue(res_synced_custom["is_simulated"])
        self.assertEqual(res_synced_custom["upper_threshold"], 15.0)
        self.assertEqual(res_synced_custom["lower_threshold"], 6.0)

        # 2. AdaptiveModeSequence=[False] treats numeric threshold sequences as open-loop cDBS
        tl_disabled = [
            {
                "Hemisphere": "Left",
                "DateTime": list(
                    pd.date_range("2025-04-01 10:00", periods=6, freq="10min")
                ),
                "LFP": [12.0, 14.0, 9.0, 18.0, 11.0, 15.0],
                "UpperLfpThresholdSequence": [20.0] * 6,
                "LowerLfpThresholdSequence": [5.0] * 6,
                "AdaptiveModeSequence": [False] * 6,
                "MonitorFrequencySequence": [20.0] * 6,
            }
        ]
        res_disabled = DataProcessor.compute_threshold_zone_residency(
            tl_disabled
        )["hemispheres"]["Left"]
        self.assertEqual(res_disabled["n_closed_loop_bins"], 0)
        self.assertEqual(res_disabled["n_open_loop_bins"], 6)
        self.assertEqual(
            res_disabled["operating_regime"], "counterfactual_cdbs"
        )
        self.assertTrue(res_disabled["is_simulated"])

        # 3. Non-finite NaN / Inf custom bounds are ignored cleanly
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            res_bad = DataProcessor.compute_threshold_zone_residency(
                tl_reprog,
                custom_thresholds={"Left": {"upper": bad_val, "lower": 5.0}},
                explicit_window=False,
            )["hemispheres"]["Left"]
            self.assertTrue(math.isfinite(res_bad["upper_threshold"]))
            self.assertTrue(math.isfinite(res_bad["lower_threshold"]))
            self.assertEqual(res_bad["operating_regime"], "closed_loop_adbs")

    def test_four_visit_repeated_pruned_remerge_and_therapy_snapshot_branches(
        self,
    ) -> None:
        """Repeated 4-visit raw + pruned merges preserve rates, groups, and snapshot formatting."""

        def _make_visit_with_groups(
            session_date: str, rate_hz: int, group_label: str
        ) -> bytes:
            payload = _make_visit_session(
                session_date=session_date,
                rec_dt=session_date,
                stim_status="StimStatusDef.ON",
                rate_hz=rate_hz,
            )
            grp_entry = {
                "GroupId": "GroupIdDef.GROUP_A",
                "GroupName": group_label,
                "ActiveGroup": True,
                "ProgramSettings": {
                    "RateInHertz": rate_hz,
                    "SensingChannel": [
                        {
                            "Channel": "SensingChannelDef.ZERO_TWO_LEFT",
                            "RateInHertz": rate_hz,
                            "SuspendStimulation": False,
                        }
                    ],
                },
            }
            payload["Groups"] = {
                "Initial": [copy.deepcopy(grp_entry)],
                "Final": [copy.deepcopy(grp_entry)],
            }
            payload["GroupHistory"] = [
                {
                    "SessionDate": session_date,
                    "Groups": [copy.deepcopy(grp_entry)],
                }
            ]
            return json.dumps(payload).encode("utf-8")

        v1 = _make_visit_with_groups(
            "2025-01-01T10:00:00Z", 110, "Demo Jan Program"
        )
        v2 = _make_visit_with_groups(
            "2025-02-01T10:00:00Z", 120, "Demo Feb Program"
        )
        v3 = _make_visit_with_groups(
            "2025-03-01T10:00:00Z", 130, "Demo Mar Program"
        )
        v4 = _make_visit_with_groups(
            "2025-04-01T10:00:00Z", 140, "Demo Apr Program"
        )

        def _merge_two(
            b_left: bytes, b_right: bytes, reverse: bool
        ) -> DataModel:
            inputs = [b_right, b_left] if reverse else [b_left, b_right]
            m = DataModel()
            m.load_and_process_multi(inputs, ["Report.json", "Report.json"])
            return m

        export_ctx = {"selected_data": ["BrainSense Streaming"]}
        for reverse in (False, True):
            m12 = _merge_two(v1, v2, reverse=reverse)
            p12 = json.dumps(m12.build_pruned_dataset(export_ctx)).encode(
                "utf-8"
            )

            m123 = _merge_two(p12, v3, reverse=reverse)
            p123 = json.dumps(m123.build_pruned_dataset(export_ctx)).encode(
                "utf-8"
            )

            m1234 = _merge_two(p123, v4, reverse=reverse)
            df = m1234.get_brainsense_timedomain_records().sort_values(
                "Date Time"
            )
            self.assertEqual(
                list(df["DBS Settings"]),
                ["110 Hz DBS", "120 Hz DBS", "130 Hz DBS", "140 Hz DBS"],
                f"Unexpected DBS Settings for reverse={reverse}",
            )
            th_by_id = m1234.json_data.get("_session_therapy_by_id", {})
            grp_by_id = m1234.json_data.get("_session_groups_by_id", {})
            self.assertGreaterEqual(len(th_by_id), 4)
            self.assertGreaterEqual(len(grp_by_id), 4)
            seen_sids: set[str] = set()
            seen_rates: set[float] = set()
            seen_group_names: set[str] = set()
            for td_item in m1234.json_data["BrainSenseTimeDomain"]:
                sids = td_item.get("_source_session_ids") or []
                self.assertGreaterEqual(len(sids), 1)
                sid = sids[0]
                seen_sids.add(sid)
                self.assertIn(sid, th_by_id)
                self.assertIn(sid, grp_by_id)
                grp_bundle = grp_by_id[sid]
                grp_init = grp_bundle["Groups"]["Initial"][0]
                rate_val = float(
                    th_by_id[sid]["Groups"]["Initial"][0]["ProgramSettings"][
                        "RateInHertz"
                    ]
                )
                seen_rates.add(rate_val)
                seen_group_names.add(str(grp_init["GroupName"]))
                self.assertEqual(
                    float(grp_init["ProgramSettings"]["RateInHertz"]),
                    rate_val,
                )
            self.assertEqual(len(seen_sids), 4)
            self.assertEqual(seen_rates, {110.0, 120.0, 130.0, 140.0})
            self.assertEqual(
                seen_group_names,
                {
                    "Demo Jan Program",
                    "Demo Feb Program",
                    "Demo Mar Program",
                    "Demo Apr Program",
                },
            )

        # Exercise DataModel.format_therapy_snapshot edge branches directly
        snap_model = DataModel()
        snap_model._json_data = {
            "SessionDate": "2025-05-01T10:00:00Z",
            "_session_therapy_by_id": {
                "src0:2025-05-01T10:00:00Z": {
                    "Stimulation": {"InitialStimStatus": "StimStatusDef.ON"},
                    "Groups": {
                        "Initial": [
                            {
                                "GroupId": "GroupIdDef.GROUP_A",
                                "ActiveGroup": True,
                                "ProgramSettings": {"RateInHertz": 145.0},
                            }
                        ]
                    },
                }
            },
            "_session_therapy_by_file": {
                "visit_may.json": {
                    "Stimulation": {"InitialStimStatus": "StimStatusDef.ON"},
                    "Groups": {
                        "Initial": [
                            {
                                "GroupId": "GroupIdDef.GROUP_A",
                                "ActiveGroup": True,
                                "ProgramSettings": {"RateInHertz": 155.0},
                            }
                        ]
                    },
                }
            },
        }
        self.assertEqual(
            snap_model.format_therapy_snapshot(
                {"Left": {"AmplitudeInMilliAmps": 0.0}}
            ),
            "DBS-OFF / 0 mA",
        )
        self.assertEqual(
            snap_model.format_therapy_snapshot(
                {"Left": {"AmplitudeInMilliAmps": 0.0}},
                modality="BrainSense Survey",
            ),
            "DBS-OFF Survey",
        )
        self.assertEqual(
            snap_model.format_therapy_snapshot(
                {
                    "Left": {"RateInHertz": 130},
                    "_has_lfp_ma_samples": True,
                    "_observed_max_ma": 2.5,
                }
            ),
            "130 Hz DBS",
        )
        self.assertEqual(
            snap_model.format_therapy_snapshot(
                {"Left": {"AmplitudeInMilliAmps": 2.2}},
                source_session_ids=["src0:2025-05-01T10:00:00Z"],
            ),
            "145 Hz DBS",
        )
        self.assertEqual(
            snap_model.format_therapy_snapshot(
                {"Left": {"AmplitudeInMilliAmps": 2.2}},
                source_files=["visit_may.json"],
            ),
            "155 Hz DBS",
        )
        self.assertEqual(
            snap_model.format_therapy_snapshot({"StimStatus": "OFF"}),
            "DBS-OFF / 0 mA",
        )
        self.assertEqual(
            snap_model.format_therapy_snapshot({"Left": {"RateInHertz": 185}}),
            "185 Hz DBS",
        )
        self.assertEqual(
            snap_model.format_therapy_snapshot(
                {"Left": {"RateInHertz": 130}}, modality="IndefiniteStreaming"
            ),
            "DBS-OFF / 0 mA",
        )
        self.assertEqual(
            snap_model.format_therapy_snapshot(
                {"Left": {"RateInHertz": 130}, "_observed_max_ma": 1.6},
                modality="IndefiniteStreaming",
            ),
            "130 Hz DBS",
        )

        empty_model = DataModel()
        self.assertEqual(
            empty_model.format_therapy_snapshot(
                {"Left": {"AmplitudeInMilliAmps": 1.8}}
            ),
            "STIM-ON",
        )
        self.assertEqual(
            empty_model.format_therapy_snapshot(
                {"_observed_max_ma": 1.6}, modality="IndefiniteStreaming"
            ),
            "STIM-ON",
        )
        self.assertEqual(
            empty_model.format_therapy_snapshot(
                {
                    "Left": {
                        "RateInHz": "non_numeric",
                        "AmplitudeInMilliAmps": "non_numeric",
                    },
                    "_observed_max_ma": "non_numeric",
                }
            ),
            "DBS-OFF / 0 mA",
        )

    def test_january_selected_snapshot_prunes_excluded_event_logs_on_reload(
        self,
    ) -> None:
        """Selected January timeline snapshot strips April and July EventLogs on export and reload."""
        from test_user_journey_pipeline import UserJourneySimulator

        sim = UserJourneySimulator()
        sim.run_step("Landing")
        sim.click_button("load_demo_dataset_btn")
        sim.run_step("Load 3-Visit Demo")

        raw_events = sim.model.json_data["DiagnosticData"]["EventLogs"]
        self.assertEqual(len(raw_events), 58)
        self.assertEqual(
            sum(
                1
                for ev in raw_events
                if str(ev.get("DateTime", "")).startswith("2025-01-")
            ),
            12,
        )
        self.assertEqual(
            sum(
                1
                for ev in raw_events
                if str(ev.get("DateTime", "")).startswith("2025-04-")
            ),
            39,
        )
        self.assertEqual(
            sum(
                1
                for ev in raw_events
                if str(ev.get("DateTime", "")).startswith("2025-07-")
            ),
            7,
        )

        jan_dates = [
            d
            for d in sim.model.get_lfp_log_dates()
            if str(d).startswith("2025-01")
        ]
        self.assertGreater(len(jan_dates), 0)
        sim.set_widget("_workspace_active_modality_pill", "LFP Timeline")
        sim.run_step("Display LFP Timeline")
        sim.set_widget("LFP Timeline_date_filter_multiselect", jan_dates)

        captured_downloads: dict[str, bytes] = {}

        def _capture_dl(*args, **kwargs):
            key = kwargs.get("key")
            data = kwargs.get("data")
            if key == "download_app_snapshot_json_btn" and callable(data):
                val = data()
                captured_downloads[key] = (
                    val.encode("utf-8") if isinstance(val, str) else bytes(val)
                )
            return False

        def _render_with_download_probe() -> None:
            with patch("streamlit.download_button", side_effect=_capture_dl):
                sim.controller.run()

        sim.run_step(
            "Filter January Dates and Invoke Deferred Snapshot",
            target_callable=_render_with_download_probe,
        )

        self.assertIn("download_app_snapshot_json_btn", captured_downloads)
        snap_bytes = captured_downloads["download_app_snapshot_json_btn"]
        exported = json.loads(snap_bytes.decode("utf-8"))
        pruned_events = exported["pruned_dataset"]["DiagnosticData"][
            "EventLogs"
        ]
        self.assertEqual(len(pruned_events), 12)
        for ev in pruned_events:
            dt_str = str(ev.get("DateTime", ""))
            self.assertTrue(
                dt_str.startswith("2025-01-"),
                f"Excluded non-January EventLog leaked into snapshot: {dt_str}",
            )

        restored = DataModel()
        restored.load_and_process_data(
            snap_bytes, file_name="January_selection.json"
        )
        reloaded_events = restored.json_data["DiagnosticData"]["EventLogs"]
        self.assertEqual(len(reloaded_events), 12)
        self.assertTrue(
            all(
                str(ev.get("DateTime", "")).startswith("2025-01-")
                for ev in reloaded_events
            )
        )
        reloaded_ui_events = restored.get_event_log_dates(
            filter_by_selected_dates=False
        )
        self.assertGreater(len(reloaded_ui_events), 0)
        self.assertLessEqual(len(reloaded_ui_events), 12)
        for row in reloaded_ui_events:
            dt_val = str(
                row.get("DateTime") or row.get("Date Time") or row.get("Date")
            )
            self.assertTrue(dt_val.startswith("2025-01-"))

    def test_daytime_and_nocturnal_residency_captions_consistent_across_en_de_zh(
        self,
    ) -> None:
        """Daytime (08:00–22:00) and nocturnal (22:00–08:00) residency captions match across EN, DE, and ZH."""
        locales_dir = APP_DIR / "assets" / "locales"
        locales = {
            lang: json.loads(
                (locales_dir / f"{lang}.json").read_text(encoding="utf-8")
            )["phrases"]
            for lang in ("en", "de", "zh")
        }
        residency_keys = [
            k
            for k, v in locales["en"].items()
            if "08:00–22:00" in v and "22:00–08:00" in v
        ]
        self.assertGreaterEqual(len(residency_keys), 2)
        for key in residency_keys:
            for lang in ("en", "de", "zh"):
                translated = locales[lang][key]
                self.assertIn(
                    "08:00–22:00",
                    translated,
                    f"Missing daytime window in {lang}.json for {key!r}",
                )
                self.assertIn(
                    "22:00–08:00",
                    translated,
                    f"Missing nocturnal window in {lang}.json for {key!r}",
                )
            self.assertNotIn("夜间睡眠（`08:00–22:00`）", locales["zh"][key])

        def _render_residency_for_lang_and_mode() -> None:
            import pandas as pd
            import streamlit as st
            from core.i18n import KEY_UI_LANG
            from view import DataView

            dts = list(pd.date_range("2025-01-08 00:00", periods=48, freq="1h"))
            for idx, (lang, statuses, win_mode) in enumerate(
                [
                    ("en", ("OFF", "RUNNING"), "custom"),
                    ("de", ("OFF", "RUNNING"), "custom"),
                    ("zh", ("OFF", "RUNNING"), "custom"),
                    ("zh", ("RUNNING", "RUNNING"), "synced"),
                ]
            ):
                st.session_state[KEY_UI_LANG] = lang
                key_prefix = f"res_lang_{idx}"
                st.session_state[f"{key_prefix}_adbs_res_win_mode"] = win_mode
                if win_mode == "custom":
                    st.session_state[
                        f"{key_prefix}_adbs_res_custom_Left_up"
                    ] = 300.0
                    st.session_state[
                        f"{key_prefix}_adbs_res_custom_Left_lo"
                    ] = 100.0
                data = [
                    {
                        "Hemisphere": "Left",
                        "DateTime": dts,
                        "LFP": [
                            80.0
                            if i % 3 == 0
                            else (200.0 if i % 3 == 1 else 360.0)
                            for i in range(48)
                        ],
                        "Amplitude": [1.5 + 0.1 * (i % 3) for i in range(48)],
                        "UpperLfpThresholdSequence": [300.0] * 48,
                        "LowerLfpThresholdSequence": [100.0] * 48,
                        "AdaptiveStatusSequence": [statuses[0]] * 24
                        + [statuses[1]] * 24,
                        "AdaptiveModeSequence": [
                            s == "RUNNING" for s in statuses[:1]
                        ]
                        * 24
                        + [s == "RUNNING" for s in statuses[1:]] * 24,
                        "MonitorFrequencySequence": [19.53] * 48,
                    }
                ]
                DataView().display_adbs_threshold_residency_and_event_response(
                    data, selected_events=None, key=key_prefix
                )

        at = AppTest.from_function(
            _render_residency_for_lang_and_mode, default_timeout=90
        )
        at.run()
        self.assertEqual(
            len(at.exception),
            0,
            f"Residency render raised: {[str(e.value) for e in at.exception]}",
        )
        rendered_texts = [str(c.value) for c in at.caption] + [
            str(m.value) for m in at.markdown
        ]
        matching_captions = [
            txt
            for txt in rendered_texts
            if "08:00–22:00" in txt and "22:00–08:00" in txt
        ]
        self.assertGreaterEqual(len(matching_captions), 4)
        for txt in rendered_texts:
            self.assertNotIn("夜间睡眠（`08:00–22:00`）", txt)

    def test_low_amplitude_stage2_burst_envelope_preserves_precision(
        self,
    ) -> None:
        """Low-amplitude (~1e-4 uVp) 20 Hz burst envelopes render non-zero curves in Stage 2."""
        fs = 250.0
        t = np.arange(0.0, 20.0, 1.0 / fs)
        y = (
            0.0001
            * (1.0 + 0.7 * np.sin(2.0 * np.pi * 0.8 * t))
            * np.sin(2.0 * np.pi * 20.0 * t)
        )
        analysis = quantify_beta_bursts_and_trends(
            y, fs=fs, manual_cf=20.0, window_sec=4.0, step_sec=4.0
        )
        self.assertGreater(int(analysis["burst_count"]), 0)
        src_env = np.asarray(analysis["envelope"], dtype=np.float64)
        src_max = float(np.max(src_env))
        self.assertGreater(src_max, 1e-5)
        self.assertLess(src_max, 5e-4)

        t_dec, env_dec = DataView._decimate_envelope_minmax(
            t, src_env, max_points=3600
        )
        self.assertEqual(len(t_dec), len(env_dec))
        self.assertLessEqual(len(env_dec), 3600)
        self.assertGreater(int(np.count_nonzero(env_dec)), 0)
        self.assertTrue(
            math.isclose(float(np.max(env_dec)), src_max, rel_tol=1e-9)
        )

        # Default waveform decimation keeps 3-decimal rounding for standard uV signals
        _, wave_rounded = DataView._decimate_waveform_minmax(
            t, src_env, max_points=3600
        )
        self.assertEqual(int(np.count_nonzero(wave_rounded)), 0)

        def _render_low_amp_stage2() -> None:
            import json
            import numpy as np
            import streamlit as st
            from dsp.fooof_analyzer import quantify_beta_bursts_and_trends
            from view import DataView

            fs_loc = 250.0
            t_loc = np.arange(0.0, 20.0, 1.0 / fs_loc)
            y_loc = (
                0.0001
                * (1.0 + 0.7 * np.sin(2.0 * np.pi * 0.8 * t_loc))
                * np.sin(2.0 * np.pi * 20.0 * t_loc)
            )
            res_loc = quantify_beta_bursts_and_trends(
                y_loc,
                fs=fs_loc,
                manual_cf=20.0,
                window_sec=4.0,
                step_sec=4.0,
            )
            vw = DataView()
            vw._render_stage2_burst_card(
                analysis=res_loc,
                key="Indefinite Streaming_0",
                channel="0-2 Left",
                key_prefix="burst_card",
            )
            fig = vw._captured_report_figures[0]["fig"]
            env_vals = [float(v) for v in fig.data[0].y if v is not None]
            st.session_state["low_amp_stage2_probe"] = json.dumps(
                {
                    "nonzero_count": sum(1 for v in env_vals if abs(v) > 0.0),
                    "plotted_max": max(env_vals),
                    "source_max": float(np.max(res_loc["envelope"])),
                }
            )

        at = AppTest.from_function(_render_low_amp_stage2, default_timeout=90)
        at.run()
        self.assertEqual(
            len(at.exception),
            0,
            f"Stage 2 burst card raised: {[str(e.value) for e in at.exception]}",
        )
        probe = json.loads(at.session_state["low_amp_stage2_probe"])
        self.assertGreater(probe["nonzero_count"], 0)
        self.assertTrue(
            math.isclose(
                probe["plotted_max"], probe["source_max"], rel_tol=1e-6
            )
        )

    def test_unpunctuated_chinese_notes_and_structured_context_allowlist(
        self,
    ) -> None:
        """Verify two-stage Zero-PHI allowlist & structured context tags."""
        short_cjk_note = "患者王小明接受脑深部电刺激治疗"
        long_cjk_note = ("复诊记录显示" * 60) + "患者王小明症状改善"
        punct_cjk_note = "门诊病历：患者王小明，术后脑深部电刺激参数稳定；医师Mu\u0308ller复核。"
        self.assertGreater(len(long_cjk_note), 350)

        for case_label, raw_clin_note in (
            ("short_unpunctuated_cjk", short_cjk_note),
            ("long_unpunctuated_cjk", long_cjk_note),
            ("punctuated_and_nfd_unicode", punct_cjk_note),
        ):
            dm = DataModel()
            dm.load_and_process_data(
                json.dumps(
                    {
                        "PatientInformation": {
                            "Final": {
                                "PatientFirstName": "",
                                "PatientLastName": "",
                                "ClinicianNotes": raw_clin_note,
                            }
                        }
                    }
                ).encode("utf-8"),
                file_name=f"{case_label}.json",
            )
            rep = diag.build_zero_phi_crash_report(
                RuntimeError("Boom in spectrogram panel"),
                panel="BrainSense Spectrogram",
                model=dm,
            )
            # Repeat ONLY the isolated synthetic name ("王小明") AND NFC/NFD
            # variants when absent from PatientFirstName/PatientLastName
            for isolated_note in ("王小明", "Müller", "Mu\u0308ller"):
                iso_scrub = diag.scrub_report_user_note(rep, isolated_note)
                self.assertNotIn("王小明", iso_scrub, msg=case_label)
                self.assertNotIn("Müller", iso_scrub, msg=case_label)
                self.assertNotIn("Mu\u0308ller", iso_scrub, msg=case_label)
                iso_md = diag.format_github_issue_markdown(
                    rep, user_note=isolated_note
                )
                iso_mailto = urllib.parse.unquote(
                    diag.build_mailto_fallback_url(rep, user_note=isolated_note)
                )
                self.assertNotIn("王小明", iso_md, msg=case_label)
                self.assertNotIn("王小明", iso_mailto, msg=case_label)
                self.assertNotIn("Müller", iso_md, msg=case_label)

            reporter_input = (
                "Clicked Spectrogram tab for 患者王小明 and Dr. John Smith "
                "(MRN 8849201) ERR-A1B2C3 at 22.46 Hz"
            )
            tags_in = [
                diag.SAFE_ERROR_CONTEXT_TAGS[0],
                diag.SAFE_ERROR_CONTEXT_TAGS[3],
                "Unverified Free-Text Tag 王小明",
            ]
            clean_note = diag.scrub_report_user_note(rep, reporter_input)
            for forbidden in ("王小明", "患者", "Smith", "John", "8849201"):
                self.assertNotIn(forbidden, clean_note, msg=case_label)
            for preserved in ("Clicked", "Spectrogram", "ERR-A1B2C3", "22.46"):
                self.assertIn(preserved, clean_note, msg=case_label)

            md_body = diag.format_github_issue_markdown(
                rep, user_note=reporter_input, structured_context=tags_in
            )
            mailto_url = diag.build_mailto_fallback_url(
                rep, user_note=reporter_input, structured_context=tags_in
            )
            for out_txt in (md_body, mailto_url):
                self.assertNotIn("王小明", out_txt)
                self.assertNotIn("Smith", out_txt)
                self.assertNotIn("8849201", out_txt)
            self.assertIn(diag.SAFE_ERROR_CONTEXT_TAGS[0], md_body)
            self.assertIn("Context:", urllib.parse.unquote(mailto_url))

        # Expired-context fail-closed control: clearing/expiring the redaction
        # context registry MUST return the expired-context placeholder and drop
        # isolated "王小明" across note, Markdown, mailto, and webhook.
        exp_rep = dict(rep)
        exp_rep["redaction_context_id"] = "expired-nonexistent-ctx-id"
        self.assertEqual(
            diag.scrub_report_user_note(exp_rep, "王小明"),
            diag._EXPIRED_NOTE_PLACEHOLDER,
        )
        self.assertNotIn(
            "王小明",
            diag.format_github_issue_markdown(exp_rep, user_note="王小明"),
        )

        # Direct branch coverage for normalize_structured_error_tags &
        # _constrain_reporter_note_vocabulary truncation boundaries
        self.assertEqual(diag.normalize_structured_error_tags(None), [])
        self.assertEqual(diag.normalize_structured_error_tags(42), [])
        t0, t1 = (
            diag.SAFE_ERROR_CONTEXT_TAGS[0],
            diag.SAFE_ERROR_CONTEXT_TAGS[1],
        )
        self.assertEqual(
            diag.normalize_structured_error_tags([123, t0, t0, "bad", t1]),
            [t0, t1],
        )
        self.assertEqual(
            diag.scrub_report_user_note(rep, diag._EXPIRED_NOTE_PLACEHOLDER),
            diag._EXPIRED_NOTE_PLACEHOLDER,
        )
        cut_mid_tag = diag._constrain_reporter_note_vocabulary(
            "Clicked tab for UnseenName <SESSION_FILE>", max_len=26
        )
        self.assertFalse(cut_mid_tag.endswith("<REDACTED"))
        self.assertNotIn("UnseenName", cut_mid_tag)
        cut_plain = diag._constrain_reporter_note_vocabulary(
            "Clicked Spectrogram tab and toggled Beta band filter in panel",
            max_len=28,
        )
        self.assertTrue(cut_plain.endswith("..."))

        # Webhook >32 KB breadcrumb trim path with structured_context + note
        big_rep = rep.copy()
        big_rep["flight_recorder"] = {
            "total_reruns": 40,
            "breadcrumbs": [
                {
                    "seq": idx,
                    "rerun": 1,
                    "t_rel_s": 0.1,
                    "category": "ui",
                    "action": "toggle_spectrogram_" + ("x" * 900),
                }
                for idx in range(45)
            ],
            "step_data_trail": [],
        }
        posted_bodies: list[bytes] = []

        class _FakeResp:
            status = 200

            @staticmethod
            def getheader(_name: str):
                return None

            @staticmethod
            def read(_n: int = -1) -> bytes:
                return b'{"ok": true, "issue_number": 99}'

        class _FakeConn:
            def __init__(self, *_a, **_kw) -> None:
                pass

            @staticmethod
            def request(_m: str, _p: str, body: bytes = b"", headers=None):
                del headers
                posted_bodies.append(bytes(body or b""))

            @staticmethod
            def getresponse() -> _FakeResp:
                return _FakeResp()

            @staticmethod
            def close() -> None:
                pass

        with patch("http.client.HTTPSConnection", _FakeConn):
            wh_res = diag.send_bug_report_webhook(
                big_rep,
                webhook_url="https://script.google.com/macros/s/demo/exec",
                user_note="患者王小明 clicked Spectrogram tab",
                structured_context=[t0],
            )
            wh_iso = diag.send_bug_report_webhook(
                big_rep,
                webhook_url="https://script.google.com/macros/s/demo/exec",
                user_note="王小明",
                structured_context=[t0],
            )
        self.assertTrue(wh_res.ok)
        self.assertTrue(wh_iso.ok)
        self.assertEqual(len(posted_bodies), 2)
        for pb in posted_bodies:
            self.assertLessEqual(len(pb), 28672)
            sent_json = json.loads(pb.decode("utf-8"))
            self.assertEqual(sent_json["structured_context"], [t0])
            self.assertNotIn("repro_skeleton", sent_json)
            self.assertNotIn("flight_recorder", sent_json)
            self.assertNotIn(
                "王小明", json.dumps(sent_json, ensure_ascii=False)
            )

        # Also verify Pass-1 compact_json=True (20-stream multi-visit report
        # >28 KB pretty-printed, <28 KB after zero-loss compact JSON) AND
        # Pass-2 stream/packet_rle trimming on 25-stream report.
        streams_20_rep = dict(big_rep)
        streams_20_rep["flight_recorder"] = {
            "total_reruns": 4,
            "breadcrumbs": [
                {
                    "seq": idx,
                    "rerun": 2,
                    "t_rel_s": 1.0,
                    "category": "pipeline.step",
                    "action": "LFP Timeline.extract",
                }
                for idx in range(19)
            ],
            "step_data_trail": [],
        }
        streams_20_rep["repro_skeleton"] = {
            "schema_version": 1,
            "available": True,
            "streams": [
                {
                    "section": "IndefiniteStreaming",
                    "idx": s_idx,
                    "channel": "ZERO_THREE_LEFT",
                    "fs_hz": 250.0,
                    "n_samples": 15000,
                    "n_nans": 0,
                    "packet_rle": [[38, 1], [25, 1]] * 100,
                    "packet_diff": 0,
                }
                for s_idx in range(22)
            ],
        }
        posted_bodies.clear()
        with patch("http.client.HTTPSConnection", _FakeConn):
            r_pass1 = diag.send_bug_report_webhook(
                streams_20_rep,
                webhook_url="https://script.google.com/macros/s/demo/exec",
            )
            huge_skel_rep = dict(streams_20_rep)
            huge_skel_rep["flight_recorder"] = {
                "total_reruns": 9,
                "breadcrumbs": [
                    (
                        {
                            "seq": idx,
                            "rerun": 3,
                            "t_rel_s": 2.0,
                            "category": "ui",
                            "action": "A" * 200,
                        }
                        if idx % 2 == 0
                        else {
                            "seq": idx,
                            "rerun": 3,
                            "t_rel_s": 2.0,
                            "category": "ui",
                        }
                    )
                    for idx in range(20)
                ]
                + ["non_mapping_crumb"],
                "step_data_trail": [{"seq": i} for i in range(12)],
            }
            huge_skel_rep["repro_skeleton"] = {
                "schema_version": 1,
                "available": True,
                "streams": ["non_mapping_stream"]
                + [
                    {
                        "section": "BrainSenseTimeDomain",
                        "idx": s_idx,
                        "channel": "ONE_THREE_LEFT_" + ("X" * 80),
                        "fs_hz": 250.0,
                        "n_samples": 62750,
                        "packet_rle": (
                            [[63, 1], [62, 1]] * 400
                            if s_idx % 2 == 0
                            else "not_a_list"
                        ),
                    }
                    for s_idx in range(25)
                ],
            }
            r_pass2 = diag.send_bug_report_webhook(
                huge_skel_rep,
                webhook_url="https://script.google.com/macros/s/demo/exec",
            )
            non_map_skel_rep = dict(big_rep)
            non_map_skel_rep["repro_skeleton"] = "none"
            r_non_map = diag.send_bug_report_webhook(
                non_map_skel_rep,
                webhook_url="https://script.google.com/macros/s/demo/exec",
            )
        self.assertTrue(r_pass1.ok)
        self.assertTrue(r_pass2.ok)
        self.assertTrue(r_non_map.ok)
        for pb in posted_bodies:
            self.assertLessEqual(len(pb), 28672)

        # Over-limit (> 256 KB client cap, relay JSON size error, and HTTP 413)
        # must prompt the user that 1-Click failed due to content size and
        # suggest Email App / Download Diagnostic (.json).
        with patch.object(diag, "_DIAG_MAX_PAYLOAD_BYTES", 512):
            r_over_client = diag.send_bug_report_webhook(
                big_rep,
                webhook_url="https://script.google.com/macros/s/demo/exec",
            )
        self.assertFalse(r_over_client.ok)
        self.assertEqual(r_over_client.status_code, 413)
        self.assertIn("exceeds the 256 KB limit", r_over_client.message)
        self.assertIn("Report via Email App", r_over_client.message)

        class _FakeOverLimitResp:
            def __init__(self, status: int, body: bytes) -> None:
                self.status = status
                self._body = body

            def getheader(self, _h: str) -> None:
                return None

            def read(self, _n: int = 0) -> bytes:
                return self._body

        class _FakeOverLimitConn:
            mode = "json_legacy"

            def __init__(self, *_a, **_kw) -> None:
                pass

            def request(
                self,
                _m: str,
                _p: str,
                body: bytes | None = None,
                headers: dict[str, str] | None = None,
            ) -> None:
                del body, headers

            def getresponse(self) -> _FakeOverLimitResp:
                if self.mode == "http_413":
                    return _FakeOverLimitResp(413, b"Payload Too Large")
                err_txt = (
                    "Diagnostic payload exceeds 32 KB limit."
                    if self.mode == "json_legacy"
                    else (
                        "1-Click bug report was not sent because payload "
                        "exceeds limit. Please use 'Report via Email App'."
                    )
                )
                return _FakeOverLimitResp(
                    200,
                    json.dumps({"ok": False, "error": err_txt}).encode("utf-8"),
                )

            def close(self) -> None:
                pass

        with patch("http.client.HTTPSConnection", _FakeOverLimitConn):
            _FakeOverLimitConn.mode = "json_legacy"
            r_rel_legacy = diag.send_bug_report_webhook(
                big_rep,
                webhook_url="https://script.google.com/macros/s/demo/exec",
            )
            _FakeOverLimitConn.mode = "json_already_guided"
            r_rel_guided = diag.send_bug_report_webhook(
                big_rep,
                webhook_url="https://script.google.com/macros/s/demo/exec",
            )
            _FakeOverLimitConn.mode = "http_413"
            r_http_413 = diag.send_bug_report_webhook(
                big_rep,
                webhook_url="https://script.google.com/macros/s/demo/exec",
            )
        self.assertFalse(r_rel_legacy.ok)
        self.assertIn("Report via Email App", r_rel_legacy.message)
        self.assertFalse(r_rel_guided.ok)
        self.assertIn("Report via Email App", r_rel_guided.message)
        self.assertFalse(r_http_413.ok)
        self.assertEqual(r_http_413.status_code, 413)
        self.assertIn("Report via Email App", r_http_413.message)

        # Live AppTest simplified error card (zero upfront multiselect,
        # optional note tucked inside expander, structured_context preserved)
        def _err_card_app() -> None:
            import json as _json
            import streamlit as _st
            from core import diagnostics as _diag
            from model import DataModel as _DM
            from view import DataView as _DV

            if "card_rep" not in _st.session_state:
                m_loc = _DM()
                m_loc.load_and_process_data(
                    _json.dumps(
                        {
                            "PatientInformation": {
                                "Final": {
                                    "ClinicianNotes": "患者王小明接受脑深部电刺激治疗"
                                }
                            }
                        }
                    ).encode("utf-8"),
                    file_name="visit.json",
                )
                rep_built = _diag.build_zero_phi_crash_report(
                    ValueError("Spectrogram failure"),
                    panel="Spectrogram",
                    model=m_loc,
                )
                rep_built["structured_context"] = [
                    _diag.SAFE_ERROR_CONTEXT_TAGS[0]
                ]
                _st.session_state["card_rep"] = rep_built
            _DV().display_clinical_error_boundary_card(
                _st.session_state["card_rep"], key_suffix="ctx_check"
            )

        at_card = AppTest.from_function(_err_card_app, default_timeout=60)
        at_card.run()
        self.assertEqual(len(at_card.exception), 0)
        self.assertEqual(len(at_card.multiselect), 0)
        for note_case in ("王小明", "患者王小明 clicked Spectrogram tab"):
            at_card.text_input[0].set_value(note_case).run()
            self.assertEqual(len(at_card.exception), 0)
            code_blocks = [c.value for c in at_card.code]
            self.assertEqual(len(code_blocks), 1)
            preview_obj = json.loads(code_blocks[0])
            self.assertTrue(preview_obj["zero_phi_attestation"])
            self.assertEqual(preview_obj["structured_context"], [t0])
            self.assertNotIn("王小明", code_blocks[0])


if __name__ == "__main__":
    unittest.main()
