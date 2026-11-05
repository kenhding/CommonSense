"""Automated rendered language-purity regression suite (`EN` / `DE` / `ZH`).

Covers three complementary layers:
1. `TestRenderedLanguagePurityDetectors`: Fast negative-control and direct
   translation assertions for dynamic badges, compound packet-loss strings,
   balanced-parenthesis templates, multi-line programmer headers, EMR notes,
   and standalone HTML reports.
2. `TestFullAppRenderedLanguagePurity`: Headless `AppTest` sweep across all 3
   longitudinal visits, all stacked Percept modalities, all AgGrid-gated DSP
   sub-panels, and all Dual-Threshold `Analysis Time Window` modes (~2,435
   rendered UI nodes per language).
3. `TestLiveBrowserLanguagePurityE2E`: Real Headless Chrome CDP DOM `TreeWalker`
   round-trip (`EN -> ZH -> DE -> EN`) verifying client-side `widget_i18n.js`
   file-uploader chrome localization and live rendered DOM language purity.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import urllib.request

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from unit_tests._cdp_test_utils import (  # noqa: E402
    _CDPClient,
    _find_chrome_binary,
    _find_free_port,
    _wait_http_ok,
    websocket_connect,
)

from core.i18n import (  # noqa: E402
    KEY_UI_LANG,
    tr_text,
)
from core.report_exporter import (  # noqa: E402
    ClinicalReportExporter,
)
from tools.audit_rendered_language_purity import (  # noqa: E402
    _build_report_figures_from_specs,
    _extract_plotly_strings,
    _find_de_english_leaks,
    _find_en_reverse_leaks,
    _find_zh_english_leaks,
    audit_all_rendered_languages,
)

_MinimalCDP = _CDPClient


class TestRenderedLanguagePurityDetectors(unittest.TestCase):
    """Negative-control and direct translation regression checks."""

    def test_negative_controls_catch_injected_leaks(self) -> None:
        """Verify ZH, DE, and EN detectors flag synthetic language leaks."""
        zh_bad = _find_zh_english_leaks(
            [
                ("Markdown.body", "Adaptive ON Bouts: 3 Bouts"),
                ("Caption.body", "Time Zone: Europe/Berlin"),
                ("DataFrame[Status]", "3 pkt drop (0.60s)"),
                ("Multiselect.option", "Left SenSight-1a"),
                ("FileUploader", "200MB per file"),
                ("Markdown.body", "Unlocalized Custom Section Header"),
            ]
        )
        self.assertEqual(len(zh_bad), 6)

        en_base = {"Unlocalized Custom Section Header"}
        de_bad = _find_de_english_leaks(
            [
                ("Markdown.body", "Adaptive ON Bouts: 3 Bouts"),
                ("Caption.body", "Custom Window: 2025-04-01"),
                ("Markdown.body", "Unlocalized Custom Section Header"),
            ],
            en_base,
        )
        self.assertEqual(len(de_bad), 3)

        en_rev = _find_en_reverse_leaks(
            [
                ("Markdown.body", "双阈值自适应刺激区间驻留分析"),
                ("Caption.body", "Zeitzone: Europe/Berlin"),
                ("Radio.option", "简体中文"),
                ("Radio.option", "ZH — 中文病历参数摘要"),
            ]
        )
        self.assertEqual(len(en_rev), 2)

    def test_dynamic_patterns_and_exporters_localize_cleanly(self) -> None:
        """Verify all previously leaking dynamic strings translate cleanly."""
        cases = [
            (
                "**:material/tune: Dual-Threshold Adaptive Stimulation Zone "
                "Residency** &nbsp; :green-badge[Adaptive ON Bouts: 3 Bouts · "
                "2025-04-01 → 2025-04-14 (312.0h)]"
            ),
            "Adaptive ON Bout 1: 2025-04-01 → 2025-04-05 (96.0h)",
            "Custom Window: 2025-04-01 00:00 → 2025-04-10 12:00 (228.0h)",
            (
                "**Clinician Programmer:** `v3.1.0 (CommonSense Demo)`  \n"
                "**Time Zone:** `Europe/Berlin`"
            ),
            (
                "3 pkt drop (0.60s) | Packet Header Truncation "
                "(-450 samples · 1.80s)"
            ),
            "38 date block(s) (9,995 pts)",
            "36 event(s) (18 with FFT)",
            (
                ":green-badge[:material/sync_alt: PATS Continuous Full-Cycle "
                "(1.2×RR + PCA)] &nbsp; :green-badge[:material/check_circle: "
                "ECG Subtracted (Rec 1 · 1-3-Left) · Raw Retained "
                "(Rec 1 · 1-3-Right)] &nbsp; "
                ":blue-badge[:material/tune: Bandpass Filter: 1.0–100.0 Hz "
                "(Order 4)]"
            ),
            (
                ":blue-badge[:material/electric_bolt: PARRM Stim/"
                "Subharmonic Removed (Rec 1 · 1-3-Left)]"
            ),
            (
                ":blue-badge[:material/tune: Bandpass Filter: 1.0–100.0 Hz "
                "(Order 4)]"
            ),
            (
                "**1A. Median-Welch PSD & Spectral Fit "
                "(Overlay (Spectrum + Model + 1/f))**"
            ),
            "Left SenSight-1a (Short / High)",
            "200MB per file",
        ]
        for lang in ("zh", "de"):
            translated = [("unit", tr_text(s, lang)) for s in cases]
            if lang == "zh":
                self.assertEqual(_find_zh_english_leaks(translated), [])
            else:
                self.assertEqual(
                    _find_de_english_leaks(translated, set(cases)), []
                )

        class _StubEmrModel:
            _clinical_sidebar_summary = {
                "patient": {
                    "diagnosis": "Parkinson's Disease",
                    "target_badge": "Bilateral STN",
                    "lead_model_badge": (
                        "SenSight B33005 (1-3-3-1, 0.5mm spacing)"
                    ),
                },
                "hardware": {
                    "ipg_name": "Percept™ RC",
                    "ipg_location": "Chest Left",
                    "battery_status": "OK",
                },
                "therapy": {"stim_status": "ON"},
            }

        stub_model = _StubEmrModel()
        for lang in ("zh", "de"):
            emr = ClinicalReportExporter.generate_emr_clinical_note(
                model=stub_model,
                lang=lang.upper(),
            )
            html_doc = ClinicalReportExporter.generate_readonly_html_report(
                patient_info={"First Name": "Anonymized"},
                dev_info={
                    "Device Name": "Percept RC",
                    "Programmer Time Zone": "Europe/Berlin",
                },
                captured_figures=[],
                ui_state={KEY_UI_LANG: lang},
            ).decode("utf-8")
            self.assertNotIn("Bilateral STN", emr)
            self.assertNotIn("Chest Left", emr)
            self.assertNotIn("0.5mm spacing", emr)
            if lang == "zh":
                self.assertEqual(
                    _find_zh_english_leaks([("HTMLReport[zh]", html_doc)]), []
                )
            else:
                self.assertEqual(
                    _find_de_english_leaks(
                        [("HTMLReport[de]", html_doc)],
                        {"For clinical research & decision-support review"},
                    ),
                    [],
                )

        def _mini_chart_app() -> None:
            import plotly.graph_objects as _go
            import streamlit as _st

            fig = _go.Figure(
                data=[_go.Scatter(x=[1, 2], y=[3, 4], name="Left LFP")],
                layout=_go.Layout(title="Event FFT Spectra"),
            )
            _st.plotly_chart(fig, key="mini_purity_chart")

        from streamlit.testing.v1 import AppTest as _AppTest

        at_mini = _AppTest.from_function(_mini_chart_app).run(timeout=30)
        chart_pairs = _extract_plotly_strings(at_mini)
        self.assertTrue(
            any("Event FFT Spectra" in txt for _, txt in chart_pairs)
        )
        rep_figs = _build_report_figures_from_specs(
            [{"data": [{"type": "scatter", "x": [1], "y": [2]}], "layout": {}}]
        )
        html_with_fig = ClinicalReportExporter.generate_readonly_html_report(
            patient_info={"First Name": "Anonymized"},
            captured_figures=rep_figs,
            ui_state={KEY_UI_LANG: "zh"},
        ).decode("utf-8")
        self.assertIn("Plotly.newPlot(", html_with_fig)

    def test_poisoned_plotly_chart_and_empty_capture_fail_closed(self) -> None:
        """Fail closed when chart labels leak English or chart capture drops."""
        from streamlit.testing.v1 import AppTest as _AppTest
        from unittest.mock import patch
        import tools.audit_rendered_language_purity as purity_mod

        def _poisoned_chart_app() -> None:
            import plotly.graph_objects as _go
            import streamlit as _st

            fig = _go.Figure(
                data=[
                    _go.Scatter(
                        x=[1, 2],
                        y=[3, 4],
                        name="Unlocalized Custom Trace Label",
                    )
                ],
                layout=_go.Layout(
                    title="Unlocalized Custom Chart Title",
                    xaxis={"title": "Unlocalized Custom Horizontal Axis"},
                    annotations=[
                        {
                            "text": "Unlocalized Custom Annotation Banner",
                            "showarrow": False,
                        }
                    ],
                ),
            )
            _st.plotly_chart(fig, key="poisoned_purity_chart")

        at_poison = _AppTest.from_function(_poisoned_chart_app).run(timeout=30)
        poison_specs = purity_mod._extract_apptest_plotly_specs(at_poison)
        self.assertEqual(len(poison_specs), 1)
        poison_items = purity_mod.extract_rendered_strings(at_poison)
        en_baseline = {
            "Unlocalized Custom Trace Label",
            "Unlocalized Custom Chart Title",
            "Unlocalized Custom Horizontal Axis",
            "Unlocalized Custom Annotation Banner",
        }
        zh_chart_leaks = _find_zh_english_leaks(poison_items)
        de_chart_leaks = _find_de_english_leaks(poison_items, en_baseline)
        self.assertGreaterEqual(len(zh_chart_leaks), 3)
        self.assertGreaterEqual(len(de_chart_leaks), 3)

        # Also prove poisoned standalone HTML figure export fails both ZH & DE
        for lang in ("zh", "de"):
            rep_poison = _build_report_figures_from_specs(poison_specs)
            html_poison = ClinicalReportExporter.generate_readonly_html_report(
                patient_info={"First Name": "Anonymized"},
                captured_figures=rep_poison,
                ui_state={KEY_UI_LANG: lang},
            ).decode("utf-8")
            html_items: list[tuple[str, str]] = [
                (f"HTMLReport[{lang}]", html_poison)
            ]
            for rf in rep_poison:
                html_items.extend(
                    purity_mod._extract_fig_dict_strings(
                        rf["fig"].to_dict(), prefix=f"HTMLReportPlot[{lang}]"
                    )
                )
            if lang == "zh":
                self.assertGreater(len(_find_zh_english_leaks(html_items)), 0)
            else:
                self.assertGreater(
                    len(_find_de_english_leaks(html_items, en_baseline)), 0
                )

        # Negative control: if Plotly/HTML figure capture is removed (`[]`),
        # `audit_all_rendered_languages()` MUST fail closed (non-zero violations)
        class _FakeAt:
            multiselect = []
            selectbox = []
            radio = []

            def __init__(self) -> None:
                self.session_state: dict[str, object] = {}

            def run(self, timeout: int = 30) -> "_FakeAt":
                del timeout
                return self

        with (
            patch.object(
                purity_mod, "_boot_full_3_visit_apptest", return_value=_FakeAt()
            ),
            patch.object(
                purity_mod, "_extract_apptest_plotly_specs", return_value=[]
            ),
            patch.object(
                purity_mod, "extract_rendered_strings", return_value=[]
            ),
        ):
            zero_stats, zero_violations = audit_all_rendered_languages()
        self.assertEqual(zero_stats["plotly_charts_checked"], 0)
        self.assertEqual(zero_stats["html_figures_exported"], 0)
        self.assertGreaterEqual(len(zero_violations), 5)
        self.assertTrue(
            all("[Audit coverage failure]" in v for v in zero_violations),
            msg=f"Unexpected violations: {zero_violations!r}",
        )


class TestFullAppRenderedLanguagePurity(unittest.TestCase):
    """Full 3-visit, 7-modality AppTest language-purity gate."""

    def test_zero_rendered_language_leaks_across_all_modalities(self) -> None:
        """Verify EN, ZH, DE, and EN round-trip have zero language leaks."""
        stats, violations = audit_all_rendered_languages()
        self.assertGreaterEqual(stats["en_nodes"], 2000)
        self.assertGreaterEqual(stats["zh_nodes"], 2000)
        self.assertGreaterEqual(stats["de_nodes"], 2000)
        self.assertGreaterEqual(stats["plotly_charts_checked"], 100)
        self.assertGreaterEqual(stats["html_figures_exported"], 50)
        self.assertGreaterEqual(stats["win_modes_checked"], 8)
        self.assertEqual(
            violations,
            [],
            msg="Rendered language-purity violations:\n"
            + "\n".join(violations),
        )


class TestLiveBrowserLanguagePurityE2E(unittest.TestCase):
    """Headless Chrome CDP DOM TreeWalker verification of live switching."""

    def test_live_chrome_dom_language_purity_roundtrip(self) -> None:
        """Verify live browser DOM across EN -> ZH -> DE -> EN switching."""
        if websocket_connect is None:
            self.skipTest("tornado websocket client not installed")
        chrome_bin = _find_chrome_binary()
        if not chrome_bin:
            self.skipTest("Chrome/Chromium binary not available")

        app_port = _find_free_port()
        cdp_port = _find_free_port()

        with tempfile.TemporaryDirectory() as tmp_dir:
            profile_dir = Path(tmp_dir) / "chrome_i18n_profile"
            profile_dir.mkdir(parents=True, exist_ok=True)
            st_proc = subprocess.Popen(  # nosec B603
                [
                    sys.executable,
                    "-m",
                    "streamlit",
                    "run",
                    str(APP_DIR / "main.py"),
                    "--server.port",
                    str(app_port),
                    "--server.address",
                    "127.0.0.1",
                    "--server.headless",
                    "true",
                    "--browser.gatherUsageStats",
                    "false",
                ],
                cwd=str(APP_DIR),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            chrome_proc = None
            try:
                _wait_http_ok(f"http://127.0.0.1:{app_port}/_stcore/health")
                chrome_proc = subprocess.Popen(  # nosec B603
                    [
                        chrome_bin,
                        "--headless=new",
                        "--no-sandbox",
                        "--disable-dev-shm-usage",
                        "--disable-gpu",
                        "--no-first-run",
                        "--no-default-browser-check",
                        f"--user-data-dir={profile_dir}",
                        f"--remote-debugging-port={cdp_port}",
                        "about:blank",
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                _wait_http_ok(f"http://127.0.0.1:{cdp_port}/json/version")
                asyncio.run(
                    self._run_browser_roundtrip(
                        cdp_port=cdp_port,
                        app_url=f"http://127.0.0.1:{app_port}",
                    )
                )
            finally:
                if chrome_proc is not None:
                    chrome_proc.terminate()
                    try:
                        chrome_proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        chrome_proc.kill()
                st_proc.terminate()
                try:
                    st_proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    st_proc.kill()

    async def _wait_streamlit_idle(self, cdp: _MinimalCDP) -> None:
        await asyncio.sleep(0.6)
        for _ in range(80):
            busy = await cdp.eval_js(
                """Boolean(
                    document.querySelector('[data-testid="stStatusWidget"]')
                )"""
            )
            if not busy:
                await asyncio.sleep(0.35)
                return
            await asyncio.sleep(0.3)

    async def _click_lang_pill(self, cdp: _MinimalCDP, pill_text: str) -> None:
        clicked = await cdp.eval_js(
            f"""(() => {{
                const target = {json.dumps(pill_text)};
                const candidates = Array.from(
                    document.querySelectorAll('button, [role="radio"], p, span')
                ).filter(el => (el.innerText || '').trim() === target);
                if (!candidates.length) return false;
                candidates[0].click();
                return true;
            }})()"""
        )
        self.assertTrue(clicked, f"Could not find language pill {pill_text!r}")
        await self._wait_streamlit_idle(cdp)

    async def _collect_dom_snapshot(self, cdp: _MinimalCDP) -> dict:
        return await cdp.eval_js(
            """(() => {
                document.querySelectorAll('details:not([open])').forEach(
                    d => { d.open = true; }
                );
                const dropzone = document.querySelector(
                    '[data-testid="stFileUploaderDropzone"]'
                );
                const dropText = dropzone ? (dropzone.innerText || '') : '';
                const walker = document.createTreeWalker(
                    document.body, NodeFilter.SHOW_TEXT
                );
                const texts = [];
                let n;
                while ((n = walker.nextNode())) {
                    const p = n.parentElement;
                    if (!p) continue;
                    const tag = p.tagName;
                    if (tag === 'SCRIPT' || tag === 'STYLE') continue;
                    const s = (n.nodeValue || '').trim();
                    if (s) texts.push(s);
                }
                return { dropText, fullText: texts.join(' \\n ') };
            })()"""
        )

    async def _run_browser_roundtrip(self, cdp_port: int, app_url: str) -> None:
        with urllib.request.urlopen(  # nosec B310
            f"http://127.0.0.1:{cdp_port}/json/list", timeout=5.0
        ) as resp:
            targets = json.loads(resp.read().decode("utf-8"))
        page_target = next(t for t in targets if t.get("type") == "page")
        ws = await websocket_connect(page_target["webSocketDebuggerUrl"])
        cdp = _MinimalCDP(ws)
        try:
            await cdp.call("Page.enable")
            await cdp.call("Runtime.enable")
            await cdp.call(
                "Emulation.setDeviceMetricsOverride",
                {
                    "width": 1366,
                    "height": 900,
                    "deviceScaleFactor": 1,
                    "mobile": False,
                },
            )
            await cdp.call("Page.navigate", {"url": app_url})
            for _ in range(60):
                ready = await cdp.eval_js(
                    """Boolean(Array.from(document.querySelectorAll('button'))
                    .find(b => b.innerText.includes('Load Demo Dataset')))"""
                )
                if ready:
                    break
                await asyncio.sleep(0.35)
            await self._wait_streamlit_idle(cdp)

            # Click Load Demo Dataset (loads all 3 longitudinal visits)
            await cdp.eval_js(
                """(() => {
                    const btn = Array.from(document.querySelectorAll('button'))
                        .find(b => b.innerText.includes('Load Demo Dataset'));
                    if (btn) btn.click();
                })()"""
            )
            await self._wait_streamlit_idle(cdp)

            # 1. Switch to Chinese (`中文`) and inspect live DOM + dropzone
            await self._click_lang_pill(cdp, "中文")
            await asyncio.sleep(0.4)
            zh_dom = await self._collect_dom_snapshot(cdp)
            self.assertNotIn("200MB per file", zh_dom["dropText"])
            self.assertNotIn("Drag and drop", zh_dom["dropText"])
            for leak in (
                "Adaptive ON Bouts:",
                "Time Zone:",
                "Clinician Programmer:",
                "date block(s)",
            ):
                self.assertNotIn(leak, zh_dom["fullText"])

            # 2. Switch to German (`DE`) and inspect live DOM + dropzone
            await self._click_lang_pill(cdp, "DE")
            await asyncio.sleep(0.4)
            de_dom = await self._collect_dom_snapshot(cdp)
            self.assertNotIn("200MB per file", de_dom["dropText"])
            self.assertNotIn("Drag and drop", de_dom["dropText"])
            for leak in (
                "Adaptive ON Bouts:",
                "Time Zone:",
                "Clinician Programmer:",
                "date block(s)",
            ):
                self.assertNotIn(leak, de_dom["fullText"])

            # 3. Switch back to English (`EN`) and verify clean restoration
            await self._click_lang_pill(cdp, "EN")
            await asyncio.sleep(0.4)
            en_dom = await self._collect_dom_snapshot(cdp)
            self.assertIn("per file", en_dom["dropText"])
            self.assertNotIn("Zeitzone", en_dom["fullText"])
            self.assertNotIn("双阈值", en_dom["fullText"])
        finally:
            ws.close()


if __name__ == "__main__":
    unittest.main()
