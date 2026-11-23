"""Two-layer frontend mount anti-freeze & live-trace regression suite.

Layer 1 (`TestFrontendMountStaticInvariants`):
  Fast (<1 s) AST & source-level invariants verifying that:
  - Zero `AgGrid` custom-component `<iframe>` calls occur directly or
    transitively inside any `st.expander` or `_popover_or_expander` block.
  - Zero `st.expander` blocks are nested inside another `st.expander`.
  - Every `display_loading_banner(...)` handle in `controller.py` and `views/`
    is deterministically cleared via `.empty()`.
  - `overflow_tooltip_and_tabs.js` maintains zero `<` characters and exports
    full DOM/iframe stall & phase diagnostics.

Layer 2 (`TestHeadlessBrowserMountAndLiveTraceE2E`):
  Real Headless Chrome / Chromium DevTools Protocol (CDP) E2E test verifying:
  - Hero badges render above the subtitle on landing and remain visible after
    loading the Demo Dataset.
  - Selecting all 5 recordings (8 channels) in `BrainSense Streaming` with
    `Spectrogram`, `Scalogram`, and `Aperiodic (1/f) Peak Fit & Oscillatory
    Burst Quantification` completes cleanly in a real browser with zero stuck
    loading banners, zero exceptions, and zero hidden-expander iframes.
  - `window.__dbsBuildLiveTracePayload()` (used by the sidebar Export Live
    Activity Trace button) accurately classifies both healthy `idle` DOM state
    and a synthetically injected `0x0` `st_aggrid.agGrid` iframe inside a
    closed `<details>` expander (`frontend_hidden_iframe_mount_hazard`).
"""

from __future__ import annotations

import ast
import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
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


class TestFrontendMountStaticInvariants(unittest.TestCase):
    """Fast static AST & JS invariants preventing iframe/expander deadlocks."""

    def _iter_source_trees(self) -> list[tuple[Path, ast.AST]]:
        trees: list[tuple[Path, ast.AST]] = []
        for py_path in sorted(APP_DIR.rglob("*.py")):
            if any(
                part in py_path.parts
                for part in (".pixi", "deployment", "unit_tests", "__pycache__")
            ):
                continue
            src = py_path.read_text(encoding="utf-8")
            trees.append((py_path, ast.parse(src, filename=str(py_path))))
        return trees

    def test_zero_aggrid_iframes_inside_any_expander(self) -> None:
        """Forbid direct or transitive AgGrid iframes inside expanders/tabs."""
        ag_roots = {
            "AgGrid",
            "display_readonly_aggrid",
            "display_interactive_grid",
            "aggrid_selection",
        }
        fn_calling_ag = set(ag_roots)
        trees = self._iter_source_trees()

        for _ in range(3):
            for _path, tree in trees:
                for node in ast.walk(tree):
                    if not isinstance(node, ast.FunctionDef):
                        continue
                    for sub in ast.walk(node):
                        if not isinstance(sub, ast.Call):
                            continue
                        fn_nm = (
                            sub.func.attr
                            if isinstance(sub.func, ast.Attribute)
                            else (
                                sub.func.id
                                if isinstance(sub.func, ast.Name)
                                else ""
                            )
                        )
                        if fn_nm in fn_calling_ag:
                            fn_calling_ag.add(node.name)

        violations: list[str] = []
        for py_path, tree in trees:
            tab_vars: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Assign) and isinstance(
                    node.value, ast.Call
                ):
                    v_nm = (
                        node.value.func.attr
                        if isinstance(node.value.func, ast.Attribute)
                        else (
                            node.value.func.id
                            if isinstance(node.value.func, ast.Name)
                            else ""
                        )
                    )
                    if v_nm in ("tabs", "_open_channel_tabs"):
                        for tgt in node.targets:
                            if isinstance(tgt, ast.Name):
                                tab_vars.add(tgt.id)
                            elif isinstance(tgt, (ast.Tuple, ast.List)):
                                for elt in tgt.elts:
                                    if isinstance(elt, ast.Name):
                                        tab_vars.add(elt.id)
            for node in ast.walk(tree):
                if isinstance(node, ast.For):
                    it = node.iter
                    iter_is_tab = (
                        isinstance(it, ast.Name) and it.id in tab_vars
                    ) or (
                        isinstance(it, ast.Call)
                        and any(
                            isinstance(a, ast.Name) and a.id in tab_vars
                            for a in it.args
                        )
                    )
                    if iter_is_tab:
                        if isinstance(node.target, ast.Name):
                            tab_vars.add(node.target.id)
                        elif isinstance(node.target, (ast.Tuple, ast.List)):
                            for elt in node.target.elts:
                                if isinstance(elt, ast.Name):
                                    tab_vars.add(elt.id)

            def _walk(
                node: ast.AST,
                in_hidden: str = "",
                hid_lineno: int = 0,
                path_ref: Path = py_path,
                tabs_ref: set[str] = tab_vars,
            ) -> None:
                if isinstance(node, ast.With):
                    for item in node.items:
                        ctx = item.context_expr
                        if isinstance(ctx, ast.Call):
                            ctx_nm = (
                                ctx.func.attr
                                if isinstance(ctx.func, ast.Attribute)
                                else (
                                    ctx.func.id
                                    if isinstance(ctx.func, ast.Name)
                                    else ""
                                )
                            )
                            if ctx_nm in ("expander", "_popover_or_expander"):
                                in_hidden = "expander"
                                hid_lineno = node.lineno
                            elif ctx_nm in (
                                "tabs",
                                "_open_channel_tabs",
                                "_iter_channel_containers",
                            ):
                                in_hidden = "st.tabs"
                                hid_lineno = node.lineno
                        elif (
                            isinstance(ctx, ast.Name) and ctx.id in tabs_ref
                        ) or (
                            isinstance(ctx, ast.Subscript)
                            and isinstance(ctx.value, ast.Name)
                            and ctx.value.id in tabs_ref
                        ):
                            in_hidden = "st.tabs"
                            hid_lineno = node.lineno
                if in_hidden and isinstance(node, ast.Call):
                    call_nm = (
                        node.func.attr
                        if isinstance(node.func, ast.Attribute)
                        else (
                            node.func.id
                            if isinstance(node.func, ast.Name)
                            else ""
                        )
                    )
                    if call_nm in fn_calling_ag:
                        rel = path_ref.relative_to(APP_DIR)
                        violations.append(
                            f"{rel}:{node.lineno} calls {call_nm}() inside {in_hidden}@{hid_lineno}"
                        )
                for child in ast.iter_child_nodes(node):
                    _walk(child, in_hidden, hid_lineno, path_ref, tabs_ref)

            _walk(tree)

        self.assertEqual(
            violations,
            [],
            "Custom AgGrid iframes inside st.expander or st.tabs risk 0x0 "
            f"unmounted component freezes: {violations}",
        )

    def test_zero_nested_expanders_and_balanced_loading_banners(self) -> None:
        """Ensure zero nested st.expander blocks and cleared loading banners."""
        nested_expanders: list[str] = []
        unbalanced_banners: list[str] = []

        for py_path, tree in self._iter_source_trees():
            rel = py_path.relative_to(APP_DIR)

            def _check_nested(
                node: ast.AST,
                exp_depth: int = 0,
                rel_ref: Path = rel,
            ) -> None:
                next_depth = exp_depth
                if isinstance(node, ast.With):
                    for item in node.items:
                        ctx = item.context_expr
                        if (
                            isinstance(ctx, ast.Call)
                            and isinstance(ctx.func, ast.Attribute)
                            and ctx.func.attr == "expander"
                        ):
                            if exp_depth >= 1:
                                nested_expanders.append(
                                    f"{rel_ref}:{node.lineno}"
                                )
                            next_depth = exp_depth + 1
                for child in ast.iter_child_nodes(node):
                    if isinstance(child, ast.FunctionDef) and exp_depth == 0:
                        _check_nested(child, 0, rel_ref)
                    elif not isinstance(child, ast.FunctionDef):
                        _check_nested(child, next_depth, rel_ref)

            _check_nested(tree)

            for fn_node in ast.walk(tree):
                if not isinstance(fn_node, ast.FunctionDef):
                    continue
                assigned_banners: set[str] = set()
                cleared_banners: set[str] = set()
                for sub in ast.walk(fn_node):
                    if (
                        isinstance(sub, ast.Assign)
                        and isinstance(sub.value, ast.Call)
                        and isinstance(sub.value.func, ast.Attribute)
                        and sub.value.func.attr == "display_loading_banner"
                    ):
                        for tgt in sub.targets:
                            if isinstance(tgt, ast.Name):
                                assigned_banners.add(tgt.id)
                    if (
                        isinstance(sub, ast.Call)
                        and isinstance(sub.func, ast.Attribute)
                        and sub.func.attr == "empty"
                        and isinstance(sub.func.value, ast.Name)
                    ):
                        cleared_banners.add(sub.func.value.id)
                missing = assigned_banners - cleared_banners
                if missing:
                    unbalanced_banners.append(
                        f"{rel}:{fn_node.lineno} ({fn_node.name}: {missing})"
                    )

        self.assertEqual(nested_expanders, [])
        self.assertEqual(unbalanced_banners, [])

    def test_live_trace_js_invariants(self) -> None:
        """Verify live trace JS maintains zero '<' and full stall schema."""
        js_src = (
            APP_DIR / "assets" / "js" / "overflow_tooltip_and_tabs.js"
        ).read_text(encoding="utf-8")
        self.assertNotIn("<", js_src)
        for token in (
            "__dbsOverflowTooltipInstalled",
            "__dbsBuildLiveTracePayload",
            "collectDomAndIframeDiagnostics",
            "isInsideHiddenTabPanel",
            ".dbs-clinical-loading-card",
            "frontend_hidden_iframe_mount_hazard",
            "frontend_render_or_component_stall",
            "backend_python_computing",
            "hidden_expander_iframes_count",
            "hidden_tab_iframes_count",
            "a.dbs-stack-outline-link",
            "a.dbs-stack-sublink",
            "main_thread_longtasks",
        ):
            self.assertIn(token, js_src)

        mcr_js_src = (APP_DIR / "assets" / "js" / "mcr_workbench.js").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("<", mcr_js_src)
        self.assertNotIn('"ensemble"', mcr_js_src)
        for mcr_tok in (
            ".mcr-algo-btn",
            ".mcr-matrix-btn",
            ".mcr-contact-node",
            "ArrowRight",
            "ArrowLeft",
            "mcr-algo-active",
            "mcr-active",
            "aria-pressed",
        ):
            self.assertIn(mcr_tok, mcr_js_src)

    def test_no_12_channel_cap_in_fooof_or_channel_tabs(self) -> None:
        """Verify >12 channels remain horizontal tabs with zero dropdown cap."""
        view_src = (APP_DIR / "view.py").read_text(encoding="utf-8")
        fooof_src = (APP_DIR / "views" / "fooof_bursts_view.py").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("LARGE_CHANNEL_TAB_THRESHOLD", view_src)
        self.assertNotIn("LARGE_CHANNEL_TAB_THRESHOLD", fooof_src)
        self.assertNotIn("_resolve_large_channel_view_mode", view_src)
        self.assertNotIn("_resolve_large_channel_view_mode", fooof_src)


class TestHeadlessBrowserMountAndLiveTraceE2E(unittest.TestCase):
    """Real Headless Chrome CDP E2E test for multi-recording mount & trace."""

    def setUp(self) -> None:
        if websocket_connect is None:
            self.skipTest(
                "tornado is not installed (install dev extras for CDP E2E)"
            )

    def test_real_browser_5rec_8ch_fooof_mount_and_live_trace(self) -> None:
        chrome_bin = _find_chrome_binary()
        if not chrome_bin:
            self.skipTest("Chrome/Chromium binary not installed on this host")

        app_port = _find_free_port()
        cdp_port = _find_free_port()
        shot_env = os.environ.get("DBS_E2E_SCREENSHOT_DIR", "").strip()

        with tempfile.TemporaryDirectory() as tmp_dir:
            shot_dir = Path(shot_env) if shot_env else Path(tmp_dir)
            shot_dir.mkdir(parents=True, exist_ok=True)
            profile_dir = Path(tmp_dir) / "chrome_profile"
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
                    self._exercise_browser(
                        cdp_port=cdp_port,
                        app_url=f"http://127.0.0.1:{app_port}",
                        shot_dir=shot_dir,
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

    async def _wait_idle(
        self,
        cdp: _CDPClient,
        step: str,
        max_sec: float = 35.0,
        pointer_trace: dict | None = None,
    ) -> float:
        t0 = time.monotonic()
        await asyncio.sleep(0.95)
        idle_streak = 0
        last_state = None
        while (time.monotonic() - t0) < max_sec:
            state = await cdp.eval_js(
                """(() => {
                    const stopBtn = Array.from(
                        document.querySelectorAll('header button')
                    ).some(b => (b.innerText || '').trim() === 'Stop');
                    const traceBusy = Boolean(
                        window.__dbsBuildLiveTracePayload
                        && window.__dbsBuildLiveTracePayload()
                            .client_runtime.is_computing_now
                    );
                    const running = Boolean(
                        stopBtn
                        || traceBusy
                        || document.querySelector(
                            '[data-testid="stStatusWidget"]'
                        )
                    );
                    const cards = Array.from(
                        document.querySelectorAll('.dbs-clinical-loading-card')
                    ).map(el => el.innerText.trim());
                    const errs = Array.from(
                        document.querySelectorAll('[data-testid="stException"]')
                    ).map(el => el.innerText.slice(0, 350));
                    return {running, stopBtn, traceBusy, cards, errs};
                })()"""
            )
            last_state = state
            if state["errs"]:
                self.fail(f"Streamlit exception in {step}: {state['errs']}")
            if not state["running"] and not state["cards"]:
                idle_streak += 1
                if idle_streak >= 2:
                    return time.monotonic() - t0
                await asyncio.sleep(0.55)
                continue
            idle_streak = 0
            await asyncio.sleep(0.30)
        timeout_diag = await cdp.eval_js(
            """(() => {
                const agIfs = Array.from(document.querySelectorAll('iframe')).filter(
                    f => (f.title || '').includes('agGrid') || (f.src || '').includes('st_aggrid')
                );
                return {
                    statusWidget: Boolean(document.querySelector('[data-testid="stStatusWidget"]')),
                    iframes: agIfs.map(f => {
                        try {
                            const doc = f.contentDocument;
                            return {
                                ready: doc ? doc.readyState : null,
                                root: Boolean(doc && doc.querySelector('.ag-root-wrapper')),
                                selectedRows: doc ? doc.querySelectorAll('.ag-row-selected').length : 0
                            };
                        } catch (_) {
                            return {ready: 'cross_origin', root: null, selectedRows: null};
                        }
                    }),
                    exceptions: Array.from(document.querySelectorAll('[data-testid="stException"]')).map(
                        e => (e.innerText || '').slice(0, 250)
                    )
                };
            })()"""
        )
        self.fail(
            f"[{step}] froze / exceeded {max_sec}s in real browser | "
            f"last_state={json.dumps(last_state)} "
            f"diag={json.dumps(timeout_diag)} "
            f"pointer={json.dumps(pointer_trace)}"
        )
        return max_sec

    async def _exercise_browser(
        self, cdp_port: int, app_url: str, shot_dir: Path
    ) -> None:
        with urllib.request.urlopen(  # nosec B310
            f"http://127.0.0.1:{cdp_port}/json/list", timeout=5.0
        ) as resp:
            targets = json.loads(resp.read().decode("utf-8"))
        page_target = next(t for t in targets if t.get("type") == "page")
        ws = await websocket_connect(page_target["webSocketDebuggerUrl"])
        cdp = _CDPClient(ws)
        try:
            await cdp.call("Page.enable")
            await cdp.call("Runtime.enable")
            await cdp.call(
                "Emulation.setDeviceMetricsOverride",
                {
                    "width": 1280,
                    "height": 880,
                    "deviceScaleFactor": 2,
                    "mobile": False,
                },
            )
            await cdp.call("Page.navigate", {"url": app_url})

            for _ in range(50):
                ready = await cdp.eval_js(
                    """Boolean(Array.from(document.querySelectorAll('button'))
                    .find(b => b.innerText.includes('Load Demo Dataset')))"""
                )
                if ready:
                    break
                await asyncio.sleep(0.35)

            await self._wait_idle(cdp, "landing")
            await cdp.save_png(shot_dir / "header_landing.png")

            # Verify hero badges sit vertically ABOVE the subtitle on landing
            hdr_landing = await cdp.eval_js(
                """(() => {
                    const sub = document.querySelector('.dbs-hero-subtitle');
                    const bdg = Array.from(document.querySelectorAll('span'))
                        .find(s => s.textContent.includes('Local Deployment'));
                    if (!sub || !bdg) return null;
                    return {
                        badgeTop: bdg.getBoundingClientRect().top,
                        subTop: sub.getBoundingClientRect().top
                    };
                })()"""
            )
            self.assertIsNotNone(hdr_landing)
            self.assertLess(hdr_landing["badgeTop"], hdr_landing["subTop"])

            # Click Load Demo Dataset
            await cdp.eval_js(
                """(() => {
                    const btn = Array.from(document.querySelectorAll('button'))
                        .find(b => b.innerText.includes('Load Demo Dataset'));
                    if (btn) btn.click();
                })()"""
            )
            await self._wait_idle(cdp, "load_demo")
            await cdp.save_png(shot_dir / "header_loaded.png")

            # Verify badges STILL persist above subtitle after loading data
            hdr_loaded = await cdp.eval_js(
                """(() => {
                    const sub = document.querySelector('.dbs-hero-subtitle');
                    const bdg = Array.from(document.querySelectorAll('span'))
                        .find(s => s.textContent.includes('Local Deployment'));
                    if (!sub || !bdg) return null;
                    return {
                        badgeTop: bdg.getBoundingClientRect().top,
                        subTop: sub.getBoundingClientRect().top,
                        badgeWidth: bdg.getBoundingClientRect().width
                    };
                })()"""
            )
            self.assertIsNotNone(hdr_loaded)
            self.assertGreater(hdr_loaded["badgeWidth"], 20)
            self.assertLess(hdr_loaded["badgeTop"], hdr_loaded["subTop"])

            # Switch to LFP Timeline and verify Plotly native layout.Shape
            # legend toggle ("Adaptive DBS" hides & restores adbs_bg rects)
            await cdp.eval_js(
                """(() => {
                    const btn = Array.from(document.querySelectorAll('button'))
                        .find(b => (b.innerText || '').includes('LFP Timeline'));
                    if (btn) btn.click();
                })()"""
            )
            await self._wait_idle(cdp, "switch_lfp_timeline")

            adbs_before = None
            for _ in range(30):
                adbs_before = await cdp.eval_js(
                    """(() => {
                        const gds = Array.from(
                            document.querySelectorAll('.js-plotly-plot')
                        );
                        const gd = gds.find(
                            el => el && el.layout
                                && Array.isArray(el.layout.shapes)
                                && el.layout.shapes.some(
                                    s => s.legendgroup === 'adbs_bg'
                                )
                        );
                        if (!gd) return null;
                        const items = Array.from(
                            gd.querySelectorAll('.legend .traces')
                        );
                        const adbsItem = items.find(
                            t => (t.querySelector('.legendtext')?.textContent
                                || '').trim() === 'Adaptive DBS'
                        );
                        if (!adbsItem) return null;
                        adbsItem.scrollIntoView({
                            behavior: 'instant', block: 'center'
                        });
                        const tg = adbsItem.querySelector('.legendtoggle')
                            || adbsItem;
                        const r = tg.getBoundingClientRect();
                        if (r.width <= 0 || r.height <= 0) return null;
                        const adbsShapes = gd.layout.shapes.filter(
                            s => s.legendgroup === 'adbs_bg'
                        );
                        return {
                            x: r.left + r.width / 2,
                            y: r.top + r.height / 2,
                            adbsCount: adbsShapes.length,
                            allVisible: adbsShapes.every(
                                s => s.visible !== 'legendonly'
                            ),
                            shapePaths: gd.querySelectorAll(
                                '.shapelayer path'
                            ).length,
                        };
                    })()"""
                )
                if adbs_before:
                    break
                await asyncio.sleep(0.25)
            self.assertIsNotNone(adbs_before)
            self.assertGreaterEqual(adbs_before["adbsCount"], 2, adbs_before)
            self.assertTrue(adbs_before["allVisible"], adbs_before)
            self.assertGreaterEqual(
                adbs_before["shapePaths"],
                adbs_before["adbsCount"],
                adbs_before,
            )

            async def _read_adbs_shape_state() -> dict:
                return await cdp.eval_js(
                    """(() => {
                        const gd = Array.from(
                            document.querySelectorAll('.js-plotly-plot')
                        ).find(
                            el => el && el.layout
                                && Array.isArray(el.layout.shapes)
                                && el.layout.shapes.some(
                                    s => s.legendgroup === 'adbs_bg'
                                )
                        );
                        if (!gd) return {found: false};
                        const adbsShapes = gd.layout.shapes.filter(
                            s => s.legendgroup === 'adbs_bg'
                        );
                        return {
                            found: true,
                            allLegendOnly: adbsShapes.every(
                                s => s.visible === 'legendonly'
                            ),
                            allVisible: adbsShapes.every(
                                s => s.visible !== 'legendonly'
                            ),
                            shapePaths: gd.querySelectorAll(
                                '.shapelayer path'
                            ).length,
                        };
                    })()"""
                )

            await cdp.mouse_click(adbs_before["x"], adbs_before["y"])
            await asyncio.sleep(0.35)
            adbs_hidden = await _read_adbs_shape_state()
            self.assertTrue(adbs_hidden["found"], adbs_hidden)
            self.assertTrue(adbs_hidden["allLegendOnly"], adbs_hidden)
            self.assertEqual(
                adbs_hidden["shapePaths"],
                adbs_before["shapePaths"] - adbs_before["adbsCount"],
                (adbs_before, adbs_hidden),
            )

            await cdp.mouse_click(adbs_before["x"], adbs_before["y"])
            await asyncio.sleep(0.35)
            adbs_restored = await _read_adbs_shape_state()
            self.assertTrue(adbs_restored["found"], adbs_restored)
            self.assertTrue(adbs_restored["allVisible"], adbs_restored)
            self.assertEqual(
                adbs_restored["shapePaths"],
                adbs_before["shapePaths"],
                (adbs_before, adbs_restored),
            )

            # Open Threshold Residency & Output docked lens and verify Option A
            # inline micro-KDE SVG, ordered Imin/Mid/Imax split, and ? tooltips
            res_pill_pt = None
            for _ in range(30):
                res_pill_pt = await cdp.eval_js(
                    """(() => {
                        const groups = Array.from(
                            document.querySelectorAll(
                                '[class*="LFP_additional_info"], [data-testid="stButtonGroup"]'
                            )
                        );
                        for (const grp of groups) {
                            const btn = Array.from(
                                grp.querySelectorAll('button')
                            ).find(
                                b => (b.textContent || '').includes(
                                    'Threshold Residency'
                                ) || (b.textContent || '').includes(
                                    'Threshold Zone Residency'
                                )
                            );
                            if (!btn) continue;
                            btn.scrollIntoView({
                                behavior: 'instant', block: 'center'
                            });
                            const r = btn.getBoundingClientRect();
                            if (r.width > 0 && r.height > 0) {
                                return {
                                    x: r.left + r.width / 2,
                                    y: r.top + r.height / 2,
                                };
                            }
                        }
                        return null;
                    })()"""
                )
                if res_pill_pt:
                    break
                await asyncio.sleep(0.15)
            self.assertIsNotNone(res_pill_pt)
            await cdp.mouse_click(res_pill_pt["x"], res_pill_pt["y"])
            await self._wait_idle(cdp, "open_residency_lens")
            res_dom = None
            for _ in range(25):
                res_dom = await cdp.eval_js(
                    """(() => {
                        const bento = document.querySelector(
                            '.dbs-residency-bento'
                        );
                        if (!bento) return null;
                        bento.scrollIntoView({
                            behavior: 'instant', block: 'center'
                        });
                        const svgs = Array.from(
                            bento.querySelectorAll('svg.dbs-amp-kde-svg')
                        );
                        const qhelps = Array.from(
                            bento.querySelectorAll('.dbs-qhelp')
                        );
                        const splits = Array.from(
                            bento.querySelectorAll('.dbs-amp-rail-split')
                        );
                        return {
                            svgCount: svgs.length,
                            svgChildrenOk: svgs.every(
                                s => {
                                    const r = s.getBoundingClientRect();
                                    const pl = s.querySelector('polyline');
                                    return r.width > 40
                                        && r.height >= 20
                                        && Boolean(s.querySelector('rect'))
                                        && Boolean(s.querySelector('path'))
                                        && Boolean(pl)
                                        && pl.getAttribute('vector-effect')
                                            === 'non-scaling-stroke'
                                        && Boolean(s.querySelector('line'));
                                }
                            ),
                            splitCount: splits.length,
                            qhelpCount: qhelps.length,
                            qhelpTipsOk: qhelps.every(
                                q => (q.getAttribute('data-tip') || '').length
                                    > 20
                                    && q.getAttribute('tabindex') === '0'
                            ),
                            hasOldPinning: bento.innerText.includes(
                                'Imax / Imin Pinning'
                            ),
                        };
                    })()"""
                )
                if res_dom and res_dom["svgCount"] >= 2:
                    break
                await asyncio.sleep(0.2)
            self.assertIsNotNone(res_dom)
            self.assertGreaterEqual(res_dom["svgCount"], 2, res_dom)
            self.assertTrue(res_dom["svgChildrenOk"], res_dom)
            self.assertGreaterEqual(res_dom["splitCount"], 2, res_dom)
            self.assertGreaterEqual(res_dom["qhelpCount"], 8, res_dom)
            self.assertTrue(res_dom["qhelpTipsOk"], res_dom)
            self.assertFalse(res_dom["hasOldPinning"], res_dom)

            # Verify live hover visibility AND strictly in-bounds tooltip
            # geometry against both viewport and [data-testid="stMain"] across
            # desktop (1280px, 1440px), narrow desktop (864px), and mobile (480px)
            hover_pt = await cdp.eval_js(
                """(() => {
                    const q = document.querySelector(
                        '.dbs-residency-bento .dbs-qhelp--center'
                    );
                    if (!q) return null;
                    q.scrollIntoView({behavior: 'instant', block: 'center'});
                    const r = q.getBoundingClientRect();
                    return {x: r.left + r.width / 2, y: r.top + r.height / 2};
                })()"""
            )
            self.assertIsNotNone(hover_pt)
            await cdp.call(
                "Input.dispatchMouseEvent",
                {
                    "type": "mouseMoved",
                    "x": hover_pt["x"],
                    "y": hover_pt["y"],
                },
            )
            await asyncio.sleep(0.25)
            hover_vis = await cdp.eval_js(
                """(() => {
                    const q = document.querySelector(
                        '.dbs-residency-bento .dbs-qhelp--center'
                    );
                    if (!q) return null;
                    const cs = window.getComputedStyle(q, '::after');
                    return {
                        opacity: cs.opacity,
                        visibility: cs.visibility,
                    };
                })()"""
            )
            self.assertEqual(hover_vis["opacity"], "1", hover_vis)
            self.assertEqual(hover_vis["visibility"], "visible", hover_vis)

            async def _check_qhelp_bounds(vw_label: str) -> None:
                bounds_res = await cdp.eval_js(
                    """(() => {
                        const vw = window.innerWidth;
                        const mainEl = document.querySelector(
                            '[data-testid="stMain"]'
                        );
                        const mr = mainEl
                            ? mainEl.getBoundingClientRect()
                            : {left: 0, right: vw};
                        const minBound = Math.max(0, mr.left);
                        const maxBound = Math.min(vw, mr.right);
                        const qhelps = Array.from(
                            document.querySelectorAll(
                                '.dbs-residency-bento .dbs-qhelp'
                            )
                        );
                        const failures = [];
                        for (const q of qhelps) {
                            const anc = q.closest(
                                '.dbs-residency-amp-hdr, .dbs-residency-amp-cell'
                            );
                            if (!anc) {
                                failures.push({cls: q.className, err: 'no_anc'});
                                continue;
                            }
                            const ar = anc.getBoundingClientRect();
                            const cs = window.getComputedStyle(q, '::after');
                            const w = parseFloat(cs.width) || 0;
                            const lRaw = cs.left;
                            const rRaw = cs.right;
                            const tf = cs.transform || '';
                            let leftPx;
                            let rightPx;
                            if (tf && tf !== 'none' && lRaw !== 'auto') {
                                leftPx = ar.left + parseFloat(lRaw) - w / 2;
                                rightPx = leftPx + w;
                            } else if (lRaw !== 'auto' && rRaw !== 'auto') {
                                leftPx = ar.left + parseFloat(lRaw);
                                rightPx = ar.right - parseFloat(rRaw);
                            } else if (rRaw !== 'auto' && lRaw === 'auto') {
                                rightPx = ar.right - parseFloat(rRaw);
                                leftPx = rightPx - w;
                            } else {
                                leftPx = ar.left + (parseFloat(lRaw) || 0);
                                rightPx = leftPx + w;
                            }
                            if (
                                w < 80
                                || leftPx < minBound - 1
                                || rightPx > maxBound + 1
                            ) {
                                failures.push({
                                    cls: q.className,
                                    vw, minBound, maxBound,
                                    w, leftPx, rightPx,
                                    ancLeft: ar.left, ancRight: ar.right,
                                });
                            }
                        }
                        return {
                            count: qhelps.length,
                            vw,
                            minBound,
                            maxBound,
                            failures,
                        };
                    })()"""
                )
                self.assertGreaterEqual(bounds_res["count"], 8, bounds_res)
                self.assertEqual(
                    bounds_res["failures"],
                    [],
                    f"Tooltip clipping at {vw_label}: {bounds_res}",
                )

            await _check_qhelp_bounds("desktop_1280px")
            await cdp.call(
                "Emulation.setDeviceMetricsOverride",
                {
                    "width": 864,
                    "height": 960,
                    "deviceScaleFactor": 1,
                    "mobile": False,
                },
            )
            await asyncio.sleep(0.25)
            await _check_qhelp_bounds("desktop_narrow_864px")
            await cdp.call(
                "Emulation.setDeviceMetricsOverride",
                {
                    "width": 480,
                    "height": 960,
                    "deviceScaleFactor": 1,
                    "mobile": True,
                },
            )
            await asyncio.sleep(0.25)
            await _check_qhelp_bounds("mobile_480px")
            await cdp.call(
                "Emulation.setDeviceMetricsOverride",
                {
                    "width": 1440,
                    "height": 960,
                    "deviceScaleFactor": 1,
                    "mobile": False,
                },
            )
            await asyncio.sleep(0.25)
            await _check_qhelp_bounds("desktop_1440px")
            await cdp.call(
                "Emulation.setDeviceMetricsOverride",
                {
                    "width": 1280,
                    "height": 880,
                    "deviceScaleFactor": 2,
                    "mobile": False,
                },
            )
            await asyncio.sleep(0.2)
            await cdp.save_png(shot_dir / "residency_micro_kde.png")

            # Switch to BrainSense Streaming & select first 2 recordings
            await cdp.eval_js(
                """(() => {
                    const btn = Array.from(document.querySelectorAll('button'))
                        .find(b => b.innerText.includes('BrainSense Stream'));
                    if (btn) btn.click();
                })()"""
            )
            await self._wait_idle(cdp, "switch_brainsense_streaming")

            for _ in range(30):
                checked_rows = await cdp.eval_js(
                    """(() => {
                        for (const f of document.querySelectorAll('iframe')) {
                            try {
                                const doc = f.contentDocument;
                                if (!doc) continue;
                                const rows = doc.querySelectorAll(
                                    '.ag-center-cols-container .ag-row'
                                );
                                if (rows.length >= 2) {
                                    for (let i = 0; i < 2; i++) {
                                        const chk = rows[i].querySelector(
                                            'input[type="checkbox"]'
                                        );
                                        if (chk && !chk.checked) chk.click();
                                    }
                                    return true;
                                }
                            } catch (e) {}
                        }
                        return false;
                    })()"""
                )
                if checked_rows:
                    break
                await asyncio.sleep(0.35)
            await asyncio.sleep(1.2)
            await self._wait_idle(cdp, "select_2_streaming_recordings")

            async def _collect_dropdown_diag(
                stage: str, pointer_trace: dict | None = None
            ) -> str:
                diag = await cdp.eval_js(
                    """(() => {
                        const agIfs = Array.from(document.querySelectorAll('iframe')).filter(
                            f => (f.title || '').includes('agGrid') || (f.src || '').includes('st_aggrid')
                        );
                        return {
                            status: Boolean(document.querySelector('[data-testid="stStatusWidget"]')),
                            topTags: Array.from(document.querySelectorAll('.st-key-data_summary [data-tag], .st-key-data_summary span[data-baseweb="tag"]')).map(t => (t.innerText || '').trim()),
                            iframes: agIfs.map(f => {
                                try {
                                    return {
                                        ready: f.contentDocument ? f.contentDocument.readyState : null,
                                        root: Boolean(f.contentDocument && f.contentDocument.querySelector('.ag-root-wrapper')),
                                        selectedRows: f.contentDocument ? f.contentDocument.querySelectorAll('.ag-row-selected').length : 0
                                    };
                                } catch (_) {
                                    return {ready: 'cross_origin', root: null, selectedRows: null};
                                }
                            }),
                            popovers: document.querySelectorAll('[data-baseweb="popover"], [data-testid="stMultiSelectDropdown"]').length,
                            options: Array.from(document.querySelectorAll('[role="option"]')).map(o => ({
                                text: (o.textContent || '').trim(),
                                h: o.getBoundingClientRect().height
                            })),
                            exceptions: Array.from(document.querySelectorAll('[data-testid="stException"]')).map(e => (e.innerText || '').slice(0, 200))
                        };
                    })()"""
                )
                return f"[{stage}] pointer={json.dumps(pointer_trace)} state={json.dumps(diag)}"

            async def _pick_additional(label_substr: str) -> None:
                await self._wait_idle(cdp, f"before_pick_{label_substr}")
                pill_pt = None
                for _ in range(45):
                    pill_pt = await cdp.eval_js(
                        f"""(() => {{
                            if (document.querySelector('[data-testid="stStatusWidget"]')) return null;
                            const groups = Array.from(
                                document.querySelectorAll(
                                    '[class*="brainsense_additional_info"], [data-testid="stButtonGroup"]'
                                )
                            );
                            for (const grp of groups) {{
                                const btn = Array.from(grp.querySelectorAll('button')).find(
                                    b => (b.textContent || '').includes({json.dumps(label_substr)})
                                );
                                if (!btn) continue;
                                btn.scrollIntoView({{behavior: 'instant', block: 'center'}});
                                const r = btn.getBoundingClientRect();
                                if (r.width > 0 && r.height > 0) {{
                                    return {{x: r.left + r.width / 2, y: r.top + r.height / 2}};
                                }}
                            }}
                            return null;
                        }})()"""
                    )
                    if pill_pt:
                        break
                    await asyncio.sleep(0.1)
                if pill_pt is None:
                    self.fail(
                        await _collect_dropdown_diag(
                            f"find_pill:{label_substr}",
                            {"action": "locate_additional_info_pill"},
                        )
                    )
                await cdp.mouse_click(pill_pt["x"], pill_pt["y"])

            # Enable Spectrogram + Scalogram + FOOOF simultaneously on all 8 ch
            await _pick_additional("Spectrogram")
            await self._wait_idle(cdp, "enable_spectrogram_8ch")
            await _pick_additional("Scalogram")
            await self._wait_idle(cdp, "enable_scalogram_8ch")
            t_fooof = await self._enable_and_time(
                cdp, _pick_additional, "Aperiodic"
            )
            self.assertLess(t_fooof, 25.0)
            await cdp.mouse_click(10, 10)
            await asyncio.sleep(0.3)

            # Verify unified horizontal underline tab style across st.tabs and
            # FOOOF _ch_tabstrip
            tab_style_chk = await cdp.eval_js(
                """(() => {
                    const stTab = document.querySelector(
                        '[data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"],'
                        + ' [data-testid="stTabs"] [role="tab"][aria-selected="true"],'
                        + ' [data-testid="stTabs"] [data-baseweb="tab"][aria-selected="true"]'
                    );
                    const stHi = document.querySelector(
                        '[data-testid="stTabs"] .react-aria-SelectionIndicator,'
                        + ' [data-testid="stTabs"] [data-baseweb="tab-highlight"]'
                    );
                    const strip = document.querySelector(
                        '[class*="st-key-"][class*="_ch_tabstrip"]'
                    );
                    const chBtn = strip ? strip.querySelector(
                        'button[data-variant="segmented_control"][data-selected],'
                        + ' button[data-variant="segmented_control"][aria-checked="true"],'
                        + ' button[kind*="Active"],'
                        + ' button[data-testid*="Active"]'
                    ) : null;
                    if (!stTab || !chBtn) {
                        return {
                            ok: false,
                            hasStTab: Boolean(stTab),
                            hasStrip: Boolean(strip),
                            btns: strip ? Array.from(strip.querySelectorAll('button')).slice(0, 2).map(b => b.outerHTML.slice(0, 220)) : []
                        };
                    }
                    stTab.scrollIntoView({block: 'center'});
                    const s1 = window.getComputedStyle(stTab);
                    const s2 = window.getComputedStyle(chBtn);
                    const hiDisp = stHi ? window.getComputedStyle(stHi).display : 'none';
                    return {
                        ok: true,
                        btnHtml: chBtn.outerHTML.slice(0, 220),
                        stBg: s1.backgroundColor,
                        chBg: s2.backgroundColor,
                        stBorderBottom: s1.borderBottomWidth + ' ' + s1.borderBottomColor,
                        chBorderBottom: s2.borderBottomWidth + ' ' + s2.borderBottomColor,
                        hiDisp
                    };
                })()"""
            )
            self.assertTrue(
                tab_style_chk["ok"], f"Tab DOM debug: {tab_style_chk}"
            )
            self.assertEqual(
                tab_style_chk["stBg"],
                tab_style_chk["chBg"],
                f"Active bg mismatch: {tab_style_chk}",
            )
            self.assertEqual(
                tab_style_chk["stBorderBottom"],
                tab_style_chk["chBorderBottom"],
                f"Active border mismatch: {tab_style_chk}",
            )
            self.assertEqual(tab_style_chk["hiDisp"], "none")
            await cdp.save_png(shot_dir / "unified_tabs.png")

            # Verify switching channel tabs in BrainSense Streaming keeps the
            # clicked tab strip pinned in the viewport (never jumping to bottom)
            ch_pin_prep = await cdp.eval_js(
                """(() => {
                    const ms = document.querySelector('[data-testid="stMain"]');
                    const strip = document.querySelector('[class*="_ch_tabstrip"]');
                    if (!ms || !strip) return null;
                    const bottomBtns = Array.from(
                        ms.querySelectorAll('button[data-variant="pills"]')
                    );
                    if (bottomBtns.length) {
                        bottomBtns[bottomBtns.length - 1].focus({
                            preventScroll: true
                        });
                    }
                    ms.scrollTop += strip.getBoundingClientRect().top - 180;
                    const btns = Array.from(
                        strip.querySelectorAll(
                            'button[data-variant="segmented_control"]'
                        )
                    ).filter(b => (b.innerText || '').trim().length > 0);
                    const target = btns.find(b => b.innerText.includes('Rec 2'))
                        || btns[1];
                    if (!target) return null;
                    const r = target.getBoundingClientRect();
                    return {
                        x: r.left + r.width / 2,
                        y: r.top + r.height / 2,
                        beforeStripTop: Math.round(
                            strip.getBoundingClientRect().top
                        )
                    };
                })()"""
            )
            self.assertIsNotNone(ch_pin_prep)
            await cdp.mouse_click(ch_pin_prep["x"], ch_pin_prep["y"])
            await self._wait_idle(cdp, "switch_rec2_scroll_pin")
            after_strip_top = await cdp.eval_js(
                """Math.round(
                    document.querySelector('[class*="_ch_tabstrip"]')
                        .getBoundingClientRect().top
                )"""
            )
            self.assertLessEqual(
                abs(after_strip_top - ch_pin_prep["beforeStripTop"]),
                8,
                f"Channel strip jumped from {ch_pin_prep['beforeStripTop']} "
                f"to {after_strip_top}",
            )
            await cdp.eval_js(
                "window.__dbsViewportScrollPin = null;"
                "if (window.__dbsViewportScrollPinTimer) {"
                "  clearInterval(window.__dbsViewportScrollPinTimer);"
                "  window.__dbsViewportScrollPinTimer = null;"
                "}"
            )

            # Inspect live trace payload in healthy 2-rec / 2-ch state
            trace_ok = await cdp.eval_js("window.__dbsBuildLiveTracePayload()")
            self.assertEqual(trace_ok["schema"], "commonsense_live_trace_v1")
            self.assertTrue(trace_ok["zero_phi_attestation"])
            self.assertFalse(trace_ok["client_runtime"]["is_computing_now"])
            dom_ok = trace_ok["client_runtime"]["dom_and_iframe_diagnostics"]
            self.assertEqual(dom_ok["stall_classification"], "idle")
            self.assertFalse(dom_ok["mount_hazard_detected"])
            self.assertFalse(dom_ok["python_rerun_in_flight"])
            self.assertEqual(dom_ok["hidden_expander_iframes_count"], 0)
            self.assertEqual(dom_ok["hidden_tab_iframes_count"], 0)
            self.assertEqual(dom_ok["zero_size_custom_iframes_count"], 0)
            self.assertGreaterEqual(dom_ok["plotly_charts_count"], 7)
            self.assertEqual(
                trace_ok["server_snapshot"].get("snapshot_phase"),
                "rerun_complete",
            )

            # Fault-injection test: simulate an unmounted 0x0 AgGrid iframe
            # inside a closed <details> + stuck loading card, and verify the
            # live trace catches it red-handed!
            trace_hazard = await cdp.eval_js(
                """(() => {
                    const det = document.createElement('details');
                    det.id = '__dbs_test_closed_details';
                    const fakeIf = document.createElement('iframe');
                    fakeIf.setAttribute('title', 'st_aggrid.agGrid');
                    fakeIf.setAttribute('data-testid', 'stCustomComponentV1');
                    det.appendChild(fakeIf);
                    const fakeBanner = document.createElement('div');
                    fakeBanner.id = '__dbs_test_fake_banner';
                    fakeBanner.className = 'dbs-clinical-loading-card';
                    fakeBanner.textContent = 'Loading & computing Aperiodic (1/f) Peak Fit — please wait...';
                    document.body.appendChild(det);
                    document.body.appendChild(fakeBanner);
                    try {
                        return window.__dbsBuildLiveTracePayload();
                    } finally {
                        det.remove();
                        fakeBanner.remove();
                    }
                })()"""
            )
            self.assertTrue(trace_hazard["client_runtime"]["is_computing_now"])
            self.assertTrue(
                any(
                    "Loading & computing Aperiodic" in b
                    for b in trace_hazard["client_runtime"][
                        "active_computing_banners"
                    ]
                )
            )
            dom_haz = trace_hazard["client_runtime"][
                "dom_and_iframe_diagnostics"
            ]
            self.assertTrue(dom_haz["mount_hazard_detected"])
            self.assertEqual(dom_haz["hidden_expander_iframes_count"], 1)
            self.assertEqual(
                dom_haz["stall_classification"],
                "frontend_hidden_iframe_mount_hazard",
            )

            # Reproduce multi-modality stack scenario:
            # Stack Multiple Modalities -> Select all -> enable MCR in
            # Indefinite Streaming -> verify zero 0x0 hidden-tab iframes,
            # verify sidebar truncated stack link hover tooltip, and verify
            # BrainSense Survey row selection renders immediately with zero hang
            sw_pt = await cdp.eval_js(
                """(() => {
                    const topSw = document.querySelector(
                        '.st-key-workspace_multi_stack_mode [data-baseweb="checkbox"],'
                        + ' .st-key-workspace_multi_stack_mode label'
                    );
                    if (!topSw) return null;
                    topSw.scrollIntoView({behavior: 'instant', block: 'center'});
                    const r = topSw.getBoundingClientRect();
                    return {x: r.left + 20, y: r.top + r.height / 2};
                })()"""
            )
            self.assertIsNotNone(sw_pt)
            await asyncio.sleep(0.2)
            await cdp.mouse_click(sw_pt["x"], sw_pt["y"])
            await self._wait_idle(cdp, "enable_stack_modalities")

            # Select all modalities into the stack via sidebar Stack Modalities multiselect
            stack_ms_pt = await cdp.eval_js(
                """(() => {
                    const ms = document.querySelector(
                        '.st-key-_sidebar_stacked_modalities_nav'
                    );
                    if (!ms) return null;
                    ms.scrollIntoView({behavior: 'instant', block: 'center'});
                    const btn = ms.querySelector('[aria-label="Open"]')
                        || ms.querySelector('input')
                        || ms.querySelector('[data-baseweb="select"]');
                    if (!btn) return null;
                    const r = btn.getBoundingClientRect();
                    return {x: r.left + r.width / 2, y: r.top + r.height / 2};
                })()"""
            )
            self.assertIsNotNone(stack_ms_pt)
            await asyncio.sleep(0.2)
            await cdp.mouse_click(stack_ms_pt["x"], stack_ms_pt["y"])
            await asyncio.sleep(0.55)
            sel_all_pt = await cdp.eval_js(
                """(() => {
                    const opt = Array.from(document.querySelectorAll('[role="option"]'))
                        .find(o => o.textContent.trim().toLowerCase().includes('select all'));
                    if (!opt) return null;
                    opt.scrollIntoView({behavior: 'instant', block: 'nearest'});
                    const r = opt.getBoundingClientRect();
                    return {x: r.left + 30, y: r.top + r.height / 2};
                })()"""
            )
            self.assertIsNotNone(sel_all_pt)
            await cdp.mouse_click(sel_all_pt["x"], sel_all_pt["y"])
            await asyncio.sleep(0.6)
            await self._wait_idle(
                cdp, "stack_select_all_7_modalities", max_sec=50.0
            )
            sb_stack_state = await cdp.eval_js(
                """(() => {
                    const sb = document.querySelector('[data-testid="stSidebar"]');
                    if (!sb) return null;
                    const exp = Array.from(sb.querySelectorAll('details')).find(
                        d => d.textContent.includes('Stacked Queue')
                    );
                    return {
                        expOpen: exp ? exp.open : false,
                        linkCount: sb.querySelectorAll('.dbs-stack-outline-link').length,
                        hasStacked7: sb.innerText.includes('Stacked (7)'),
                    };
                })()"""
            )
            self.assertIsNotNone(sb_stack_state)
            self.assertTrue(sb_stack_state["expOpen"])
            self.assertEqual(sb_stack_state["linkCount"], 7)
            self.assertTrue(sb_stack_state["hasStacked7"])
            # FQ-UI-01 full-app CDP verification: after Select all (7/7),
            # activeElement is visible and outside .st-key-_sb_stack_adder_partial,
            # and Tab / Shift+Tab + Enter / Space preserve all 7 stacked modalities.
            focus_chk_0 = await cdp.eval_js(
                """(() => {
                    const a = document.activeElement;
                    const h = a ? a.closest('.st-key-_sb_stack_adder_partial') : null;
                    const r = a ? a.getBoundingClientRect() : {width: 0, height: 0};
                    const adder = document.querySelector('.st-key-_sb_stack_adder_partial');
                    return {
                        in_hidden_adder: Boolean(h),
                        width: r.width,
                        height: r.height,
                        adder_inert: Boolean(adder && adder.inert),
                    };
                })()"""
            )
            self.assertFalse(focus_chk_0["in_hidden_adder"], focus_chk_0)
            self.assertGreater(focus_chk_0["width"], 0, focus_chk_0)
            self.assertGreater(focus_chk_0["height"], 0, focus_chk_0)
            self.assertTrue(focus_chk_0["adder_inert"], focus_chk_0)
            for key_ev in (
                {"key": "Tab", "code": "Tab", "vk": 9, "mod": 0},
                {"key": "Enter", "code": "Enter", "vk": 13, "mod": 0},
                {"key": "Tab", "code": "Tab", "vk": 9, "mod": 8},
                {"key": " ", "code": "Space", "vk": 32, "mod": 0},
            ):
                await cdp.call(
                    "Input.dispatchKeyEvent",
                    {
                        "type": "keyDown",
                        "key": key_ev["key"],
                        "code": key_ev["code"],
                        "windowsVirtualKeyCode": key_ev["vk"],
                        "modifiers": key_ev["mod"],
                    },
                )
                await cdp.call(
                    "Input.dispatchKeyEvent",
                    {
                        "type": "keyUp",
                        "key": key_ev["key"],
                        "code": key_ev["code"],
                        "windowsVirtualKeyCode": key_ev["vk"],
                        "modifiers": key_ev["mod"],
                    },
                )
            await asyncio.sleep(0.4)
            focus_chk_after = await cdp.eval_js(
                """(() => {
                    const a = document.activeElement;
                    const h = a ? a.closest('.st-key-_sb_stack_adder_partial') : null;
                    const sb = document.querySelector('[data-testid="stSidebar"]');
                    const topTags = document.querySelectorAll(
                        '.st-key-data_summary [data-tag], .st-key-data_summary span[data-baseweb="tag"]'
                    ).length;
                    return {
                        in_hidden_adder: Boolean(h),
                        linkCount: sb ? sb.querySelectorAll('.dbs-stack-outline-link').length : 0,
                        topTags,
                    };
                })()"""
            )
            self.assertFalse(
                focus_chk_after["in_hidden_adder"], focus_chk_after
            )
            self.assertEqual(focus_chk_after["linkCount"], 7, focus_chk_after)
            self.assertEqual(focus_chk_after["topTags"], 7, focus_chk_after)
            await asyncio.sleep(0.75)
            await cdp.mouse_click(10, 10)
            await asyncio.sleep(0.45)

            # Tick all rows in Indefinite Streaming's AgGrid record table first
            for _ in range(30):
                checked_indef = await cdp.eval_js(
                    """(() => {
                        const box = document.querySelector(
                            '.st-key-_mod_panel_box_indefinite_streaming'
                        );
                        if (!box) return false;
                        box.scrollIntoView({behavior: 'instant', block: 'start'});
                        for (const f of box.querySelectorAll('iframe')) {
                            try {
                                const doc = f.contentDocument;
                                if (!doc) continue;
                                const hdrChk = doc.querySelector(
                                    '.ag-header-select-all input[type="checkbox"]'
                                );
                                if (hdrChk) {
                                    if (!hdrChk.checked) hdrChk.click();
                                    return true;
                                }
                            } catch (e) {}
                        }
                        return false;
                    })()"""
                )
                if checked_indef:
                    break
                await asyncio.sleep(0.35)
            await asyncio.sleep(1.2)
            await self._wait_idle(
                cdp, "select_indefinite_records_in_stack", max_sec=45.0
            )

            # Enable Monopolar Review (MCR) & Lead Map inside Indefinite Streaming
            mcr_pill_pt = None
            for _ in range(45):
                mcr_pill_pt = await cdp.eval_js(
                    """(() => {
                        if (document.querySelector('[data-testid="stStatusWidget"]')) return null;
                        const box = document.querySelector(
                            '.st-key-_mod_panel_box_indefinite_streaming'
                        );
                        if (!box) return null;
                        const groups = Array.from(
                            box.querySelectorAll(
                                '[class*="brainsense_additional_info"], [data-testid="stButtonGroup"]'
                            )
                        );
                        for (const grp of groups) {
                            const btn = Array.from(grp.querySelectorAll('button')).find(
                                b => (b.textContent || '').includes('Monopolar Review')
                            );
                            if (!btn) continue;
                            btn.scrollIntoView({behavior: 'instant', block: 'center'});
                            const r = btn.getBoundingClientRect();
                            if (r.width > 0 && r.height > 0) {
                                return {x: r.left + r.width / 2, y: r.top + r.height / 2};
                            }
                        }
                        return null;
                    })()"""
                )
                if mcr_pill_pt:
                    break
                await asyncio.sleep(0.1)
            self.assertIsNotNone(mcr_pill_pt)
            await cdp.mouse_click(mcr_pill_pt["x"], mcr_pill_pt["y"])
            await self._wait_idle(
                cdp, "enable_indefinite_mcr_in_stack", max_sec=45.0
            )
            await cdp.mouse_click(10, 10)
            await asyncio.sleep(0.35)

            # Verify ZERO 0x0 or hidden-tab AgGrid iframes across all 7 stacked modalities!
            trace_stack = await cdp.eval_js(
                "window.__dbsBuildLiveTracePayload()"
            )
            dom_stack = trace_stack["client_runtime"][
                "dom_and_iframe_diagnostics"
            ]
            self.assertFalse(dom_stack["mount_hazard_detected"])
            self.assertEqual(dom_stack["hidden_expander_iframes_count"], 0)
            self.assertEqual(dom_stack["hidden_tab_iframes_count"], 0)
            self.assertEqual(dom_stack["zero_size_custom_iframes_count"], 0)

            # Expand Stacked Queue & Jump Links (7) in sidebar and test hover tooltip!
            sum_pt = await cdp.eval_js(
                """(() => {
                    const sum = Array.from(
                        document.querySelectorAll('[data-testid="stSidebar"] summary')
                    ).find(el => el.innerText.includes('Stacked Queue'));
                    if (!sum || sum.parentElement.open) return null;
                    sum.scrollIntoView({behavior: 'instant', block: 'center'});
                    const r = sum.getBoundingClientRect();
                    return {x: r.left + 40, y: r.top + r.height / 2};
                })()"""
            )
            if sum_pt:
                await cdp.mouse_click(sum_pt["x"], sum_pt["y"])
                await asyncio.sleep(0.45)
            hover_pt = await cdp.eval_js(
                """(() => {
                    const lnk = Array.from(
                        document.querySelectorAll('a.dbs-stack-outline-link')
                    ).find(a => (a.getAttribute('data-dbs-w-tip') || '').includes('Snapshot'));
                    if (!lnk) return null;
                    lnk.scrollIntoView({behavior: 'instant', block: 'center'});
                    const r = lnk.getBoundingClientRect();
                    return {x: r.left + 35, y: r.top + r.height / 2};
                })()"""
            )
            self.assertIsNotNone(hover_pt)
            await asyncio.sleep(0.15)
            await cdp.call(
                "Input.dispatchMouseEvent",
                {
                    "type": "mouseMoved",
                    "x": hover_pt["x"],
                    "y": hover_pt["y"],
                    "button": "none",
                },
            )
            await asyncio.sleep(0.15)
            sb_tip = await cdp.eval_js(
                """(() => {
                    const el = document.getElementById('dbs-instant-overflow-tooltip');
                    if (!el) return null;
                    return {display: el.style.display, text: el.textContent};
                })()"""
            )
            await cdp.save_png(shot_dir / "sidebar_stack_tooltip.png")
            self.assertIsNotNone(sb_tip)
            self.assertEqual(sb_tip["display"], "block")
            self.assertIn("LFP Frequency Snapshot Events", sb_tip["text"])

            # Now select all 6 rows in BrainSense Survey WHILE all 7 modalities
            # are stacked — verify zero freeze & 30-ch FOOOF horizontal tabs!
            for _ in range(30):
                checked_sv = await cdp.eval_js(
                    """(() => {
                        const svBox = document.querySelector(
                            '.st-key-_mod_panel_box_brainsense_survey'
                        );
                        if (!svBox) return false;
                        svBox.scrollIntoView({behavior: 'instant', block: 'start'});
                        for (const f of svBox.querySelectorAll('iframe')) {
                            try {
                                const doc = f.contentDocument;
                                if (!doc) continue;
                                const hdrChk = doc.querySelector(
                                    '.ag-header-select-all input[type="checkbox"]'
                                );
                                if (hdrChk) {
                                    if (!hdrChk.checked) hdrChk.click();
                                    return true;
                                }
                            } catch (e) {}
                        }
                        return false;
                    })()"""
                )
                if checked_sv:
                    break
                await asyncio.sleep(0.35)
            await asyncio.sleep(1.2)
            await self._wait_idle(
                cdp, "select_all_survey_30ch_in_stack", max_sec=45.0
            )
            sv_no_rec = await cdp.eval_js(
                """(() => {
                    const svBox = document.querySelector(
                        '.st-key-_mod_panel_box_brainsense_survey'
                    );
                    return svBox ? svBox.innerText.includes('No record selected.') : true;
                })()"""
            )
            self.assertFalse(sv_no_rec)
            await cdp.save_png(shot_dir / "survey_loaded_in_stack.png")

            sv_pointer_trace: list[dict] = []
            for sv_sub_lbl in (
                "Monopolar Review",
                "Spectrogram",
                "Scalogram",
                "Aperiodic",
                "Cross-Frequency",
            ):
                sv_pill_pt = None
                for _ in range(45):
                    sv_pill_pt = await cdp.eval_js(
                        f"""(() => {{
                            if (document.querySelector('[data-testid="stStatusWidget"]')) return null;
                            const box = document.querySelector(
                                '.st-key-_mod_panel_box_brainsense_survey'
                            );
                            if (!box) return null;
                            const grp = box.querySelector(
                                '[class*="brainsense_additional_info"]'
                            ) || box;
                            const btn = Array.from(grp.querySelectorAll('button')).find(
                                b => (b.textContent || '').includes({json.dumps(sv_sub_lbl)})
                            );
                            if (!btn) return null;
                            const isActive = btn.hasAttribute('data-selected')
                                || btn.getAttribute('aria-checked') === 'true'
                                || btn.getAttribute('aria-pressed') === 'true'
                                || (btn.getAttribute('kind') || '').includes('Active');
                            btn.scrollIntoView({{behavior: 'instant', block: 'center'}});
                            const r = btn.getBoundingClientRect();
                            if (r.width <= 0 || r.height <= 0) return null;
                            return {{
                                x: r.left + r.width / 2,
                                y: r.top + r.height / 2,
                                isActive,
                                optText: (btn.textContent || '').trim(),
                            }};
                        }})()"""
                    )
                    if sv_pill_pt:
                        break
                    await asyncio.sleep(0.1)
                if sv_pill_pt is None:
                    self.fail(
                        await _collect_dropdown_diag(
                            f"find_sv_pill:{sv_sub_lbl}",
                            {"action": "locate_survey_additional_pill"},
                        )
                    )
                if not sv_pill_pt["isActive"]:
                    await cdp.mouse_click(sv_pill_pt["x"], sv_pill_pt["y"])
                    sv_pointer_trace.append(sv_pill_pt)
                    await asyncio.sleep(0.25)
                    await self._wait_idle(
                        cdp,
                        f"enable_survey_pill_{sv_sub_lbl}",
                        max_sec=65.0,
                        pointer_trace=sv_pointer_trace,
                    )
            await cdp.mouse_click(10, 10)
            await asyncio.sleep(0.3)

            stack_diag = await cdp.eval_js(
                """(() => {
                    const svBox = document.querySelector(
                        '.st-key-_mod_panel_box_brainsense_survey'
                    ) || document;
                    const strips = Array.from(
                        svBox.querySelectorAll(
                            '[class*="st-key-"][class*="_ch_tabstrip"]'
                        )
                    );
                    const stripCounts = strips.map(s => s.querySelectorAll(
                        'button[data-variant="segmented_control"], button'
                    ).length);
                    if (strips.length > 0) {
                        strips[0].scrollIntoView({
                            behavior: 'instant', block: 'center'
                        });
                    }
                    const impBox = document.querySelector(
                        '.st-key-_mod_panel_box_impedance'
                    );
                    const mainTxt = (
                        document.querySelector('[data-testid="stMain"]')
                        || document.body
                    ).innerText || '';
                    return {
                        strip_count: strips.length,
                        max_btns: stripCounts.length
                            ? Math.max(...stripCounts) : 0,
                        has_impedance_panel: Boolean(impBox)
                            || mainTxt.includes('Impedance'),
                        plotly_count: document.querySelectorAll(
                            '.js-plotly-plot'
                        ).length,
                    };
                })()"""
            )
            await asyncio.sleep(0.25)
            await cdp.save_png(shot_dir / "fooof_30ch_tabstrip.png")
            self.assertGreaterEqual(stack_diag["strip_count"], 5)
            self.assertGreater(stack_diag["max_btns"], 12)
            self.assertTrue(
                stack_diag["has_impedance_panel"],
                f"Impedance missing below Survey stack: {stack_diag}",
            )
            self.assertLess(
                stack_diag["plotly_count"],
                95,
                f"Too many live Plotly charts mounted: {stack_diag}",
            )

            # Verify per-panel @st.fragment partial rerun & isolation
            frag_before = await cdp.eval_js(
                """(() => {
                    const p = window.__dbsBuildLiveTracePayload();
                    const d = p.client_runtime.dom_and_iframe_diagnostics;
                    const sv = document.querySelector(
                        '.st-key-_mod_panel_box_brainsense_survey'
                    );
                    const insp = sv.querySelector(
                        '[class*="_sub_panel_box_"][class*="inspector"]'
                    );
                    const scalo = sv.querySelector(
                        '[class*="_sub_panel_box_"][class*="scalogram"]'
                    );
                    const strip = scalo.querySelector(
                        '[class*="st-key-"][class*="_scalogram_ch_tabstrip"]'
                    );
                    const btn = strip.querySelectorAll(
                        'button[data-variant="segmented_control"]'
                    )[8];
                    btn.scrollIntoView({
                        behavior: 'instant', block: 'center', inline: 'center'
                    });
                    const r = btn.getBoundingClientRect();
                    const getKeys = box => Array.from(
                        box.querySelectorAll('.js-plotly-plot')
                    ).map(el => (
                        el.closest('[class*="st-key-"]') || {}
                    ).className || '').join('|');
                    return {
                        comp: d.highest_complete_rerun,
                        insp_keys: getKeys(insp),
                        scalo_keys: getKeys(scalo),
                        x: r.left + r.width / 2,
                        y: r.top + r.height / 2,
                    };
                })()"""
            )
            await asyncio.sleep(0.05)
            await cdp.call(
                "Input.dispatchMouseEvent",
                {
                    "type": "mouseMoved",
                    "x": frag_before["x"],
                    "y": frag_before["y"],
                    "button": "none",
                },
            )
            await cdp.call(
                "Input.dispatchMouseEvent",
                {
                    "type": "mousePressed",
                    "x": frag_before["x"],
                    "y": frag_before["y"],
                    "button": "left",
                    "clickCount": 1,
                },
            )
            frag_mid = await cdp.eval_js(
                """(() => {
                    const sv = document.querySelector(
                        '.st-key-_mod_panel_box_brainsense_survey'
                    );
                    const scalo = sv.querySelector(
                        '[class*="_sub_panel_box_"][class*="scalogram"]'
                    );
                    const strip = scalo.querySelector(
                        '[class*="st-key-"][class*="_scalogram_ch_tabstrip"]'
                    );
                    const btn = strip.querySelectorAll(
                        'button[data-variant="segmented_control"]'
                    )[8];
                    return {
                        opt_active: btn.classList.contains('dbs-ch-opt-active'),
                        strip_switching: strip.classList.contains(
                            'dbs-ch-strip-switching'
                        ),
                        panel_switching: scalo.classList.contains(
                            'dbs-panel-switching'
                        ),
                        ghost_shields: scalo.querySelectorAll(
                            '.dbs-ghost-plot-shield'
                        ).length,
                        min_h: scalo.style.minHeight || '',
                    };
                })()"""
            )
            await cdp.call(
                "Input.dispatchMouseEvent",
                {
                    "type": "mouseReleased",
                    "x": frag_before["x"],
                    "y": frag_before["y"],
                    "button": "left",
                    "clickCount": 1,
                },
            )
            self.assertTrue(frag_mid["opt_active"], frag_mid)
            self.assertTrue(frag_mid["strip_switching"], frag_mid)
            self.assertTrue(frag_mid["panel_switching"], frag_mid)
            self.assertGreaterEqual(frag_mid["ghost_shields"], 1, frag_mid)
            self.assertTrue(frag_mid["min_h"].endswith("px"), frag_mid)
            await asyncio.sleep(0.25)
            await self._wait_idle(cdp, "scalogram_fragment_tab_switch")
            frag_after = await cdp.eval_js(
                """(() => {
                    const p = window.__dbsBuildLiveTracePayload();
                    const d = p.client_runtime.dom_and_iframe_diagnostics;
                    const sv = document.querySelector(
                        '.st-key-_mod_panel_box_brainsense_survey'
                    );
                    const insp = sv.querySelector(
                        '[class*="_sub_panel_box_"][class*="inspector"]'
                    );
                    const scalo = sv.querySelector(
                        '[class*="_sub_panel_box_"][class*="scalogram"]'
                    );
                    const strip = scalo.querySelector(
                        '[class*="st-key-"][class*="_scalogram_ch_tabstrip"]'
                    );
                    const getKeys = box => Array.from(
                        box.querySelectorAll('.js-plotly-plot')
                    ).map(el => (
                        el.closest('[class*="st-key-"]') || {}
                    ).className || '').join('|');
                    return {
                        comp: d.highest_complete_rerun,
                        insp_keys: getKeys(insp),
                        scalo_keys: getKeys(scalo),
                        strip_switching: strip.classList.contains(
                            'dbs-ch-strip-switching'
                        ),
                        panel_switching: scalo.classList.contains(
                            'dbs-panel-switching'
                        ),
                        ghost_shields: scalo.querySelectorAll(
                            '.dbs-ghost-plot-shield'
                        ).length,
                        min_h: scalo.style.minHeight || '',
                    };
                })()"""
            )
            self.assertFalse(frag_after["strip_switching"], frag_after)
            self.assertFalse(frag_after["panel_switching"], frag_after)
            self.assertEqual(frag_after["ghost_shields"], 0, frag_after)
            self.assertEqual(frag_after["min_h"], "", frag_after)
            self.assertEqual(
                frag_after["comp"],
                frag_before["comp"],
                "Channel tab switch triggered full-page rerun instead of "
                f"@st.fragment: {frag_before} -> {frag_after}",
            )
            self.assertNotEqual(
                frag_after["scalo_keys"],
                frag_before["scalo_keys"],
                "Scalogram fragment did not switch active channel plot!",
            )
            self.assertEqual(
                frag_after["insp_keys"],
                frag_before["insp_keys"],
                "Inspector panel mutated during Scalogram fragment switch!",
            )
        finally:
            ws.close()

    async def _enable_and_time(
        self, cdp: _CDPClient, pick_fn, label_substr: str
    ) -> float:
        await pick_fn(label_substr)
        return await self._wait_idle(
            cdp, f"enable_{label_substr}", max_sec=30.0
        )

    def test_real_browser_i18n_layout_redaction_and_offline_report_e2e(
        self,
    ) -> None:
        """Headless Chrome E2E verification for i18n, layout, redaction, and offline HTML."""
        if websocket_connect is None:
            self.skipTest(
                "tornado is not installed (install dev extras for CDP E2E)"
            )
        chrome_bin = _find_chrome_binary()
        if not chrome_bin:
            self.skipTest("Chrome/Chromium binary not installed on this host")

        app_port = _find_free_port()
        cdp_port = _find_free_port()

        with tempfile.TemporaryDirectory() as tmp_dir:
            import numpy as _np_pre  # noqa: F401
            import plotly.graph_objects as _go_pre  # noqa: F401

            from core import i18n as _i18n_pre  # noqa: F401
            from processor import DataProcessor as _dp_pre  # noqa: F401
            from view import DataView as _dv_pre  # noqa: F401

            profile_dir = Path(tmp_dir) / "chrome_e2e_profile"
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
                    self._exercise_i18n_redaction_and_offline_e2e(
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

    async def _exercise_i18n_redaction_and_offline_e2e(
        self, cdp_port: int, app_url: str
    ) -> None:
        with urllib.request.urlopen(  # nosec B310
            f"http://127.0.0.1:{cdp_port}/json/list", timeout=5.0
        ) as resp:
            targets = json.loads(resp.read().decode("utf-8"))
        page_target = next(t for t in targets if t.get("type") == "page")
        ws = await websocket_connect(page_target["webSocketDebuggerUrl"])
        cdp = _CDPClient(ws)
        try:
            await cdp.call("Page.enable")
            await cdp.call("Runtime.enable")
            await cdp.call(
                "Emulation.setDeviceMetricsOverride",
                {
                    "width": 1280,
                    "height": 880,
                    "deviceScaleFactor": 1,
                    "mobile": False,
                },
            )
            await cdp.call("Page.navigate", {"url": app_url})

            for _ in range(50):
                ready = await cdp.eval_js(
                    """Boolean(Array.from(document.querySelectorAll('button'))
                    .find(b => b.innerText.includes('Load Demo Dataset')))"""
                )
                if ready:
                    break
                await asyncio.sleep(0.35)
            await self._wait_idle(cdp, "e2e_landing")

            # Load Demo Dataset -> Switch to BrainSense Streaming
            await cdp.eval_js(
                """(() => {
                    const btn = Array.from(document.querySelectorAll('button'))
                        .find(b => b.innerText.includes('Load Demo Dataset'));
                    if (btn) btn.click();
                })()"""
            )
            await self._wait_idle(cdp, "e2e_load_demo")

            await cdp.eval_js(
                """(() => {
                    const btn = Array.from(document.querySelectorAll('button'))
                        .find(b => b.innerText.includes('BrainSense Stream'));
                    if (btn) btn.click();
                })()"""
            )
            await self._wait_idle(cdp, "e2e_switch_streaming")

            # Ensure AgGrid rows are selected
            for _ in range(30):
                checked_ok = await cdp.eval_js(
                    """(() => {
                        for (const f of document.querySelectorAll('iframe')) {
                            try {
                                const doc = f.contentDocument;
                                if (!doc) continue;
                                const hdr = doc.querySelector(
                                    '.ag-header-select-all input[type="checkbox"]'
                                );
                                if (hdr) {
                                    if (!hdr.checked) hdr.click();
                                    return true;
                                }
                            } catch (e) {}
                        }
                        return false;
                    })()"""
                )
                if checked_ok:
                    break
                await asyncio.sleep(0.35)
            await asyncio.sleep(1.0)
            await self._wait_idle(cdp, "e2e_select_rows")

            # Enable FOOOF / Beta Burst subpanel so KPI stMetric row mounts
            fooof_pill_pt = None
            for _ in range(45):
                fooof_pill_pt = await cdp.eval_js(
                    """(() => {
                        if (document.querySelector('[data-testid="stStatusWidget"]')) return null;
                        const groups = Array.from(
                            document.querySelectorAll(
                                '[class*="brainsense_additional_info"], [data-testid="stButtonGroup"]'
                            )
                        );
                        for (const grp of groups) {
                            const btn = Array.from(grp.querySelectorAll('button')).find(
                                b => (b.textContent || '').includes('Aperiodic')
                            );
                            if (!btn) continue;
                            btn.scrollIntoView({behavior: 'instant', block: 'center'});
                            const r = btn.getBoundingClientRect();
                            if (r.width > 0 && r.height > 0) {
                                return {x: r.left + r.width / 2, y: r.top + r.height / 2};
                            }
                        }
                        return null;
                    })()"""
                )
                if fooof_pill_pt:
                    break
                await asyncio.sleep(0.1)
            self.assertIsNotNone(fooof_pill_pt)
            await cdp.mouse_click(fooof_pill_pt["x"], fooof_pill_pt["y"])
            await self._wait_idle(cdp, "e2e_enable_fooof")
            await cdp.mouse_click(10, 10)
            await asyncio.sleep(0.25)

            async def _switch_lang_and_verify(btn_idx: int, label: str) -> dict:
                pt = await cdp.eval_js(
                    f"""(() => {{
                        const box = document.querySelector(
                            '.st-key-_top_ui_lang_selector'
                        ) || document.querySelector(
                            '.st-key-_sb_ui_lang_selector'
                        );
                        if (!box) return null;
                        box.scrollIntoView({{block: 'center'}});
                        const btns = box.querySelectorAll('button');
                        const b = btns[{btn_idx}];
                        if (!b) return null;
                        const r = b.getBoundingClientRect();
                        return {{x: r.left + r.width / 2, y: r.top + r.height / 2}};
                    }})()"""
                )
                self.assertIsNotNone(pt, f"Lang button {label} missing")
                await cdp.mouse_click(pt["x"], pt["y"])
                await asyncio.sleep(0.8)
                await self._wait_idle(cdp, f"e2e_lang_{label}")
                for _ in range(25):
                    st_state = await cdp.eval_js(
                        """(() => {
                            let checkedRows = 0;
                            for (const f of document.querySelectorAll('iframe')) {
                                try {
                                    const doc = f.contentDocument;
                                    if (!doc) continue;
                                    checkedRows += doc.querySelectorAll(
                                        '.ag-row-selected, '
                                        + '.ag-selection-checkbox input:checked'
                                    ).length;
                                } catch (e) {}
                            }
                            const mainTxt = (
                                document.querySelector('[data-testid="stMain"]')
                                || document.body
                            ).innerText || '';
                            return {
                                checkedRows,
                                plotlyCount: document.querySelectorAll(
                                    '.js-plotly-plot'
                                ).length,
                                hasEmptyWarn: (
                                    mainTxt.includes('Kein Datensatz ausgewählt')
                                    || mainTxt.includes('未选择记录')
                                    || mainTxt.includes('No record selected')
                                ),
                            };
                        })()"""
                    )
                    if (
                        st_state["checkedRows"] > 0
                        and st_state["plotlyCount"] > 0
                    ):
                        return st_state
                    await asyncio.sleep(0.35)
                return st_state

            # Switch EN -> DE -> (responsive KPI check in DE) -> ZH -> EN
            de_state = await _switch_lang_and_verify(1, "DE")
            self.assertGreater(de_state["plotlyCount"], 0, de_state)
            self.assertGreater(de_state["checkedRows"], 0, de_state)
            self.assertFalse(de_state["hasEmptyWarn"], de_state)

            # At 1024x656 with zoom=1.25 in DE, verify FOOOF KPI cards wrap
            await cdp.call(
                "Emulation.setDeviceMetricsOverride",
                {
                    "width": 1024,
                    "height": 656,
                    "deviceScaleFactor": 1,
                    "mobile": False,
                },
            )
            await cdp.eval_js("document.body.style.zoom = '1.25'; true;")
            await asyncio.sleep(0.5)
            kpi_metrics = await cdp.eval_js(
                """(() => {
                    const cards = Array.from(
                        document.querySelectorAll('[data-testid="stMetric"]')
                    ).filter(el => el.offsetParent !== null);
                    if (cards.length > 0) {
                        cards[0].scrollIntoView({block: 'center'});
                    }
                    return cards.map(el => {
                        const r = el.getBoundingClientRect();
                        return {
                            w: r.width,
                            h: r.height,
                            txt: (el.innerText || '').trim().slice(0, 60),
                        };
                    }).filter(m => m.w > 0 && m.h > 0);
                })()"""
            )
            self.assertGreaterEqual(len(kpi_metrics), 4, kpi_metrics)
            for card in kpi_metrics:
                self.assertGreaterEqual(
                    card["w"], 140.0, f"Narrow KPI card stack: {card}"
                )
                self.assertLess(
                    card["h"], 260.0, f"Tall KPI vertical shatter: {card}"
                )

            # Restore viewport & zoom, then complete ZH -> EN checks
            await cdp.eval_js("document.body.style.zoom = ''; true;")
            await cdp.call(
                "Emulation.setDeviceMetricsOverride",
                {
                    "width": 1280,
                    "height": 880,
                    "deviceScaleFactor": 1,
                    "mobile": False,
                },
            )
            await asyncio.sleep(0.3)

            zh_state = await _switch_lang_and_verify(2, "ZH")
            self.assertGreater(zh_state["plotlyCount"], 0, zh_state)
            self.assertGreater(zh_state["checkedRows"], 0, zh_state)
            self.assertFalse(zh_state["hasEmptyWarn"], zh_state)

            en_state = await _switch_lang_and_verify(0, "EN")
            self.assertGreater(en_state["plotlyCount"], 0, en_state)
            self.assertGreater(en_state["checkedRows"], 0, en_state)
            self.assertFalse(en_state["hasEmptyWarn"], en_state)

            # Trusted CDP click on [role="option"] & [data-baseweb="tag"]
            # with PHI string "SYNTH_PATIENT_JANE_DOE" must never leak PHI
            phi_pts = await cdp.eval_js(
                """(() => {
                    const box = document.createElement('div');
                    box.id = '__phi_redaction_probe';
                    box.setAttribute('role', 'listbox');
                    box.style.cssText = (
                        'position:fixed;top:12px;left:12px;z-index:999999;'
                        + 'background:#fff;padding:4px;'
                    );
                    const o0 = document.createElement('div');
                    o0.setAttribute('role', 'option');
                    o0.textContent = 'Baseline';
                    o0.style.cssText = 'width:80px;height:22px;';
                    const o1 = document.createElement('div');
                    o1.setAttribute('role', 'option');
                    o1.textContent = 'SYNTH_PATIENT_JANE_DOE';
                    o1.style.cssText = 'width:120px;height:24px;';
                    const tg = document.createElement('span');
                    tg.setAttribute('data-baseweb', 'tag');
                    tg.textContent = 'SYNTH_PATIENT_JANE_DOE_VISIT.json';
                    tg.style.cssText = 'display:inline-block;width:120px;height:24px;';
                    box.appendChild(o0);
                    box.appendChild(o1);
                    box.appendChild(tg);
                    document.body.appendChild(box);
                    const rOpt = o1.getBoundingClientRect();
                    const rTag = tg.getBoundingClientRect();
                    return {
                        ox: rOpt.left + rOpt.width / 2,
                        oy: rOpt.top + rOpt.height / 2,
                        tx: rTag.left + rTag.width / 2,
                        ty: rTag.top + rTag.height / 2,
                    };
                })()"""
            )
            await cdp.mouse_click(phi_pts["ox"], phi_pts["oy"])
            await cdp.mouse_click(phi_pts["tx"], phi_pts["ty"])
            await asyncio.sleep(0.15)
            redaction_check = await cdp.eval_js(
                """(() => {
                    const el = document.getElementById('__phi_redaction_probe');
                    if (el) el.remove();
                    const evts = window.__dbsClientEvents || [];
                    const rawJson = JSON.stringify(evts);
                    const fullPayload = JSON.stringify(
                        window.__dbsBuildLiveTracePayload()
                    );
                    return {
                        hasPhiEvents: rawJson.includes('SYNTH_PATIENT_JANE_DOE'),
                        hasPhiPayload: fullPayload.includes(
                            'SYNTH_PATIENT_JANE_DOE'
                        ),
                        hasStructuralOpt: rawJson.includes('option#1'),
                        hasStructuralTag: rawJson.includes('tag#0'),
                    };
                })()"""
            )
            self.assertFalse(redaction_check["hasPhiEvents"], redaction_check)
            self.assertFalse(redaction_check["hasPhiPayload"], redaction_check)
            self.assertTrue(
                redaction_check["hasStructuralOpt"], redaction_check
            )
            self.assertTrue(
                redaction_check["hasStructuralTag"], redaction_check
            )

            # Verify aggrid_natural_sort.js in Chrome V8 runtime
            sort_js = (
                APP_DIR / "assets" / "js" / "aggrid_natural_sort.js"
            ).read_text(encoding="utf-8")
            nat_sort_res = await cdp.eval_js(
                f"""(() => {{
                    const cmp = ({sort_js.strip()});
                    return {{
                        c_2_1000: cmp(2, '1,000'),
                        c_1000_1a: cmp('1,000', '1a'),
                        c_2_1a: cmp(2, '1a'),
                        c_nan_nan: cmp(NaN, NaN),
                    }};
                }})()"""
            )
            self.assertLess(nat_sort_res["c_2_1000"], 0, nat_sort_res)
            self.assertLess(nat_sort_res["c_1000_1a"], 0, nat_sort_res)
            self.assertLess(nat_sort_res["c_2_1a"], 0, nat_sort_res)
            self.assertEqual(nat_sort_res["c_nan_nan"], 0, nat_sort_res)

            # Generate readonly clinical HTML report, block ALL HTTP(S)
            # network requests in Chrome, open file:// offline, and assert that
            # embedded Plotly renders SVG chart elements with zero network!
            if str(APP_DIR) not in sys.path:
                sys.path.insert(0, str(APP_DIR))
            import plotly.graph_objects as go

            from core.i18n import get_ui_lang, set_ui_lang
            from core.report_exporter import ClinicalReportExporter
            from processor import DataProcessor
            from unit_tests.test_mcr_method_contracts import (
                _lead_raw_json,
                _synth_bipolar_record,
            )
            from view import DataView

            dv_mcr = DataView()
            ring_rec = _synth_bipolar_record(
                {
                    "0-1": {"tones": [(20.0, 6.0)]},
                    "1-2": {"tones": [(20.0, 9.0)]},
                    "2-3": {"tones": [(20.0, 4.0)]},
                    "0-2": {"tones": [(20.0, 5.0)]},
                    "1-3": {"tones": [(20.0, 7.0)]},
                    "0-3": {"tones": [(20.0, 3.0)]},
                }
            )
            dir_incomp_rec = _synth_bipolar_record(
                {
                    "0-1": {"tones": [(20.0, 5.0)]},
                    "1-2": {"tones": [(20.0, 6.0)]},
                    "2-3": {"tones": [(20.0, 4.0)]},
                    "0-2": {"tones": [(20.0, 5.0)]},
                    "1-3": {"tones": [(20.0, 5.0)]},
                    "0-3": {"tones": [(20.0, 3.0)]},
                    "1A-1B": {"tones": [(20.0, 9.0)]},
                    "1A-1C": {"tones": [(20.0, 8.0)]},
                    "1B-1C": {"tones": [(20.0, 3.0)]},
                    "2A-2B": {"tones": [(20.0, 4.0)]},
                    "2A-2C": {"tones": [(20.0, 4.0)]},
                    "2B-2C": {"tones": [(20.0, 3.0)]},
                }
            )
            dir_full_rec = _synth_bipolar_record(
                {
                    "0-1": {"tones": [(20.0, 5.0)]},
                    "1-2": {"tones": [(20.0, 6.0)]},
                    "2-3": {"tones": [(20.0, 4.0)]},
                    "0-2": {"tones": [(20.0, 4.0)]},
                    "1-3": {"tones": [(20.0, 9.0)]},
                    "0-3": {"tones": [(20.0, 3.0)]},
                    "1A-1B": {"tones": [(20.0, 8.0)]},
                    "1A-1C": {"tones": [(20.0, 7.0)]},
                    "1B-1C": {"tones": [(20.0, 3.0)]},
                    "2A-2B": {"tones": [(20.0, 9.0)]},
                    "2A-2C": {"tones": [(20.0, 3.0)]},
                    "2B-2C": {"tones": [(20.0, 8.0)]},
                    "1A-2A": {"tones": [(20.0, 7.0)]},
                    "1B-2B": {"tones": [(20.0, 8.0)]},
                    "1C-2C": {"tones": [(20.0, 2.0)]},
                }
            )
            mcr_ring = DataProcessor.prepare_monopolar_review_ranking(
                [ring_rec],
                params={"feature_mode": "raw_lin_spec"},
                raw_json=_lead_raw_json(left_model="3389"),
            )
            mcr_incomp = DataProcessor.prepare_monopolar_review_ranking(
                [dir_incomp_rec],
                params={
                    "feature_mode": "raw_lin_spec",
                    "strelow_variant": "horizontal_only_2026",
                },
                raw_json=_lead_raw_json(left_model="B33005"),
            )
            mcr_full = DataProcessor.prepare_monopolar_review_ranking(
                [dir_full_rec],
                params={"feature_mode": "raw_lin_spec"},
                raw_json=_lead_raw_json(left_model="B33005"),
            )
            import copy as _copy

            mcr_split = _copy.deepcopy(mcr_full)
            h_sp = mcr_split["hemispheres"]["Left"]
            h_sp["top1_contact"] = None
            h_sp["agreement"]["status"] = "no_consensus"
            h_sp["agreement"]["presentation_label"] = "No contact consensus"
            h_sp["agreement"]["agreed_contact"] = None
            h_sp["agreement"]["unique_votes"] = {
                "behnke": "2A",
                "strelow": "1A",
                "busch": "2B",
            }
            h_sp["methods"]["behnke"]["unique_top_contact"] = "2A"
            h_sp["methods"]["behnke"]["top_contacts"] = ["2A"]
            h_sp["methods"]["strelow"]["unique_top_contact"] = "1A"
            h_sp["methods"]["strelow"]["top_contacts"] = ["1A"]
            h_sp["methods"]["busch"]["unique_top_contact"] = "2B"
            h_sp["methods"]["busch"]["top_contacts"] = ["2B"]

            mcr_tied = _copy.deepcopy(mcr_full)
            h_td = mcr_tied["hemispheres"]["Left"]
            h_td["top1_contact"] = None
            h_td["agreement"]["status"] = "no_consensus"
            h_td["agreement"]["agreed_contact"] = None
            h_td["agreement"]["abstentions"] = {"behnke": ["1A", "1B"]}
            h_td["methods"]["behnke"]["unique_top_contact"] = None
            h_td["methods"]["behnke"]["top_contacts"] = ["1A", "1B"]
            for r_td in h_td["contact_rows"]:
                if r_td["contact"] in ("1A", "1B"):
                    r_td["method_cells"]["behnke"]["rank"] = 1
                    r_td["method_cells"]["behnke"]["is_tied_top"] = True
                    r_td["method_cells"]["behnke"]["is_top"] = True

            mcr_unavail = DataProcessor.prepare_monopolar_review_ranking(
                [_synth_bipolar_record({"0-1": {"tones": [(20.0, 5.0)]}})],
                params={"feature_mode": "raw_lin_spec"},
                raw_json=_lead_raw_json(left_model="3389"),
            )

            from unittest.mock import MagicMock

            fig_mcr_split = dv_mcr._build_mcr_step1_bipolar_inspector_figure(
                mcr_split["hemispheres"]["Left"]
            )
            h_busch_fig = _copy.deepcopy(mcr_full["hemispheres"]["Left"])
            h_busch_fig["contrib_mode"] = "busch_spectral_product"
            fig_mcr_busch = dv_mcr._build_mcr_step2_weight_matrix_figure(
                h_busch_fig
            )
            self.assertIsNotNone(fig_mcr_busch)
            mock_m_sp = MagicMock()
            mock_m_sp.patient_info = {"Diagnosis": "Parkinson's Disease"}
            mock_m_sp.dev_info = {"Neurostimulator": "Percept PC"}
            mock_m_sp.lead_config_info = {"Left": "SenSight B33005"}
            mock_m_sp._akku_info = {"Battery Percentage": "92%"}
            mock_m_sp._lead_config_info = {"Left": "SenSight B33005"}
            mock_m_sp._json_data = _lead_raw_json(left_model="B33005")
            exp_ctx_sp = {
                "selected_data": ["BrainSense Streaming", "BrainSense Survey"],
                "precomputed_plot_data": {
                    "BrainSense Survey": {
                        "mcr_data": mcr_split,
                        "mcr_ranking": mcr_split,
                    }
                },
            }
            emr_split = ClinicalReportExporter.generate_emr_clinical_note(
                mock_m_sp, exp_ctx_sp, "", lang="en"
            )
            self.assertIn("No contact consensus", emr_split)
            self.assertNotIn("-> Sense", emr_split)

            orig_lang = get_ui_lang()
            try:
                for lang_code in ("en", "de", "zh"):
                    set_ui_lang(lang_code)
                    scenes_html = []
                    for st_key, st_data in (
                        ("ring_only", mcr_ring["hemispheres"]["Left"]),
                        ("incomp_dir", mcr_incomp["hemispheres"]["Left"]),
                        ("split_3way", mcr_split["hemispheres"]["Left"]),
                        ("tied_top", mcr_tied["hemispheres"]["Left"]),
                        ("unavail", mcr_unavail["hemispheres"]["Left"]),
                    ):
                        comp_h = dv_mcr._build_mcr_interactive_html_component(
                            st_data,
                            key_prefix=f"mcr_{st_key}_{lang_code}",
                        )
                        scenes_html.append(
                            f'<section id="mcr_{st_key}">{comp_h}</section>'
                        )
                    doc_str = (
                        "<!DOCTYPE html><html><head><meta charset='utf-8'></head>"
                        "<body>" + "\n".join(scenes_html) + "</body></html>"
                    )
                    with tempfile.NamedTemporaryFile(
                        suffix=f"_{lang_code}.html", delete=False
                    ) as tf_m:
                        tf_m.write(doc_str.encode("utf-8"))
                        tf_m_path = Path(tf_m.name)
                    try:
                        await cdp.call(
                            "Emulation.setDeviceMetricsOverride",
                            {
                                "width": 1024,
                                "height": 656,
                                "deviceScaleFactor": 1,
                                "mobile": False,
                            },
                        )
                        await cdp.call(
                            "Page.navigate",
                            {"url": tf_m_path.resolve().as_uri()},
                        )
                        await asyncio.sleep(0.25)
                        await cdp.eval_js(
                            "document.body.style.zoom = '1.25'; true;"
                        )
                        mcr_dom_check = await cdp.eval_js(
                            """(() => {
                                const ringSec = document.getElementById('mcr_ring_only');
                                const splitSec = document.getElementById('mcr_split_3way');
                                const tiedSec = document.getElementById('mcr_tied_top');
                                const unavSec = document.getElementById('mcr_unavail');
                                if (!ringSec || !splitSec || !tiedSec || !unavSec) {
                                    return {ok: false, reason: 'missing_section'};
                                }
                                // 1. Ring-only has 4 SVG contact nodes, 4 pills, and 1 algorithm button
                                const ringNodes = ringSec.querySelectorAll('g.mcr-contact-node').length;
                                const ringBtns = ringSec.querySelectorAll('.mcr-algo-btn').length;
                                // 2. Split 3-way keyboard navigation (ArrowRight) on .mcr-algo-btn
                                const spBtns = Array.from(splitSec.querySelectorAll('.mcr-algo-btn'));
                                if (spBtns.length >= 2) {
                                    spBtns[0].focus();
                                    spBtns[0].dispatchEvent(
                                        new KeyboardEvent('keydown', {key: 'ArrowRight', bubbles: true})
                                    );
                                }
                                const activeAfterKey = splitSec.querySelector(
                                    '.mcr-algo-btn.mcr-algo-active'
                                );
                                // 3. Matrix button click syncs SVG contact node selection
                                const mBtn = splitSec.querySelector(
                                    '.mcr-matrix-btn[data-matrix-contact="2B"]'
                                );
                                if (mBtn) mBtn.click();
                                const svgNode2B = splitSec.querySelector(
                                    'g.mcr-contact-node[data-contact="2B"]'
                                );
                                // 4. Tied state shows tied #1 in Behnke view
                                const tiedBtn = tiedSec.querySelector(
                                    '.mcr-algo-btn[data-algo="behnke"]'
                                );
                                if (tiedBtn) tiedBtn.click();
                                const tiedTxt = tiedSec.innerText || '';
                                // 5. Small-window 1024x656 @ 125% zoom pill clip check
                                const allAlgoBtns = Array.from(
                                    document.querySelectorAll('.mcr-algo-btn')
                                );
                                const clippedBtns = allAlgoBtns.filter(b => {
                                    const r = b.getBoundingClientRect();
                                    return r.width <= 0 || r.height <= 0;
                                }).length;
                                return {
                                    ok: true,
                                    ringNodes,
                                    ringBtns,
                                    activeAlgo: activeAfterKey ? activeAfterKey.getAttribute('data-algo') : '',
                                    svg2BSelected: Boolean(svgNode2B && svgNode2B.classList.contains('mcr-active')),
                                    hasTiedTxt: tiedTxt.includes('1A') && tiedTxt.includes('1B'),
                                    clippedBtns,
                                    unavHasNodes: unavSec.querySelectorAll('g.mcr-contact-node').length,
                                };
                            })()"""
                        )
                        self.assertTrue(mcr_dom_check.get("ok"), mcr_dom_check)
                        self.assertEqual(
                            mcr_dom_check["ringNodes"], 4, mcr_dom_check
                        )
                        self.assertEqual(
                            mcr_dom_check["ringBtns"], 3, mcr_dom_check
                        )
                        self.assertIn(
                            mcr_dom_check["activeAlgo"],
                            ("behnke", "strelow", "busch"),
                            mcr_dom_check,
                        )
                        self.assertTrue(
                            mcr_dom_check["svg2BSelected"], mcr_dom_check
                        )
                        self.assertTrue(
                            mcr_dom_check["hasTiedTxt"], mcr_dom_check
                        )
                        self.assertEqual(
                            mcr_dom_check["clippedBtns"], 0, mcr_dom_check
                        )
                    finally:
                        tf_m_path.unlink(missing_ok=True)
            finally:
                set_ui_lang(orig_lang)

            fig_off = go.Figure(
                data=[go.Scatter(x=[0.0, 1.0, 2.0], y=[10.0, 25.0, 15.0])]
            )
            html_bytes = ClinicalReportExporter.generate_readonly_html_report(
                patient_info={"First Name": "Offline", "Last Name": "Probe"},
                dev_info={"Device Name": "Percept PC"},
                akku_info={},
                lead_config_info={},
                export_context=exp_ctx_sp,
                clinician_notes="Air-gapped verification",
                captured_figures=[
                    {
                        "section": "BrainSense Streaming",
                        "subsection": "Offline Chart",
                        "fig": fig_off,
                    },
                    {
                        "section": "Monopolar Contact Review (MCR)",
                        "subsection": "MCR Split Comparison",
                        "fig": fig_mcr_split,
                    },
                ],
            )
            with tempfile.NamedTemporaryFile(
                suffix=".html", delete=False
            ) as tmp_html:
                tmp_html.write(html_bytes)
                tmp_html_path = Path(tmp_html.name)
            try:
                await cdp.call("Network.enable")
                await cdp.call(
                    "Network.setBlockedURLs",
                    {"urls": ["http://*/*", "https://*/*"]},
                )
                await cdp.call(
                    "Page.navigate", {"url": tmp_html_path.resolve().as_uri()}
                )
                offline_state = {"hasPlotly": False, "svgCount": 0}
                for _ in range(30):
                    await asyncio.sleep(0.2)
                    offline_state = await cdp.eval_js(
                        """(() => ({
                            hasPlotly: typeof window.Plotly === 'object',
                            svgCount: document.querySelectorAll(
                                '.js-plotly-plot svg.main-svg'
                            ).length,
                        }))()"""
                    )
                    if (
                        offline_state["hasPlotly"]
                        and offline_state["svgCount"] > 0
                    ):
                        break
                self.assertTrue(offline_state["hasPlotly"], offline_state)
                self.assertGreaterEqual(
                    offline_state["svgCount"], 1, offline_state
                )
            finally:
                await cdp.call("Network.setBlockedURLs", {"urls": []})
                tmp_html_path.unlink(missing_ok=True)
        finally:
            ws.close()

    def test_select_all_collapsed_sidebar_adder_keyboard_focus_and_tab_stops(
        self,
    ) -> None:
        """Verify in real headless Chrome via CDP key events (`Tab`, `Shift+Tab`,
        `Enter`, `Space`) that selecting all modalities collapses
        `.st-key-_sb_stack_adder_partial`, moves active focus to a visible
        stacked-queue jump link, removes all collapsed descendants from keyboard
        tab stops, and preserves both visible and canonical session state across
        `en`/`de`/`zh`, initial 1 and 2 selections, idle/no-idle reruns, and
        mounted/existing `AgGrid`.
        """
        chrome_bin = _find_chrome_binary()
        if not chrome_bin:
            self.skipTest("Chrome/Chromium binary not available")
        import textwrap

        fixture_code = textwrap.dedent(
            f"""
            import json
            import sys
            sys.path.insert(0, {str(APP_DIR)!r})
            import streamlit as st
            from core.i18n import install_streamlit_i18n_adapter
            from view import DataView

            st.session_state["commonsense_ui_lang"] = st.query_params.get(
                "lang", st.session_state.get("commonsense_ui_lang", "en")
            )
            install_streamlit_i18n_adapter()
            mods = ["BrainSense Streaming", "BrainSense Survey", "Indefinite Streaming"]
            run_id = st.query_params.get("run", "0")
            if "audit_init" not in st.session_state:
                st.session_state["audit_init"] = True
                init_n = int(st.query_params.get("initial", "2"))
                st.session_state["data_summary"] = mods[:init_n]
                st.session_state["workspace_multi_stack_mode"] = True
                st.session_state["_workspace_multi_stack_prev"] = True
                st.session_state["_sidebar_multi_stack_toggle"] = True
                st.session_state["_sidebar_multi_stack_prev"] = True
            v = DataView()
            v._inject_responsive_typography_css()
            v.display_info_sidebar({{}}, {{}}, {{}}, {{}}, available_modalities=mods)
            v._render_workspace_modality_selector("Fields", mods, True, {{}})
            grid_mode = st.query_params.get("grid", "existing")
            grid_items = (
                list(st.session_state.get("data_summary") or [])
                if grid_mode == "mounted"
                else ["BrainSense Streaming"]
            )
            for item in grid_items:
                v.aggrid_selection(
                    [{{"Recording": "Synthetic " + item, "Channel": "0-3"}}],
                    key="audit_grid_" + item,
                    height=140,
                )
            if st.button("Idle Rerun Trigger", key="_idle_rerun_btn"):
                st.session_state["idle_count"] = (
                    int(st.session_state.get("idle_count", 0)) + 1
                )
            st.text(
                f"AUDIT_RUN_{{run_id}}_STATE:"
                + json.dumps(
                    {{
                        k: st.session_state.get(k)
                        for k in [
                            "data_summary",
                            "_canonical_stack_order",
                            "_sidebar_stacked_modalities_nav",
                            "idle_count",
                        ]
                    }}
                )
            )
            """
        )

        with tempfile.TemporaryDirectory() as tmp_d:
            tmp_dir = Path(tmp_d)
            fixture_py = tmp_dir / "stack_kb_fixture.py"
            fixture_py.write_text(fixture_code, encoding="utf-8")
            st_port = _find_free_port()
            cdp_port = _find_free_port()
            env = {
                **os.environ,
                "PYTHONDONTWRITEBYTECODE": "1",
                "MPLCONFIGDIR": str(tmp_dir / "mpl"),
            }
            server = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "streamlit",
                    "run",
                    str(fixture_py),
                    "--server.address",
                    "127.0.0.1",
                    "--server.port",
                    str(st_port),
                    "--server.headless",
                    "true",
                    "--browser.gatherUsageStats",
                    "false",
                ],
                cwd=str(APP_DIR),
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            chrome = None
            try:
                _wait_http_ok(f"http://127.0.0.1:{st_port}/_stcore/health")
                chrome = subprocess.Popen(
                    [
                        chrome_bin,
                        "--headless=new",
                        "--no-sandbox",
                        "--disable-gpu",
                        "--no-first-run",
                        "--no-default-browser-check",
                        f"--user-data-dir={tmp_dir / 'chrome_profile'}",
                        f"--remote-debugging-port={cdp_port}",
                        "about:blank",
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                _wait_http_ok(f"http://127.0.0.1:{cdp_port}/json/version")

                async def _run_cases() -> None:
                    with urllib.request.urlopen(  # nosec B310
                        f"http://127.0.0.1:{cdp_port}/json/list", timeout=5.0
                    ) as resp:
                        targets = json.loads(resp.read().decode("utf-8"))
                    page_target = next(
                        t for t in targets if t.get("type") == "page"
                    )
                    ws = await websocket_connect(
                        page_target["webSocketDebuggerUrl"]
                    )
                    c = _CDPClient(ws)
                    try:
                        await c.call("Page.enable")
                        await c.call("Runtime.enable")
                        await c.call(
                            "Emulation.setDeviceMetricsOverride",
                            {
                                "width": 1280,
                                "height": 900,
                                "deviceScaleFactor": 1,
                                "mobile": False,
                            },
                        )

                        async def _dom_sig() -> str:
                            return await c.eval_js(
                                "(()=>{"
                                "const p=document.querySelectorAll('[data-baseweb=popover]').length;"
                                "const s=Boolean(document.querySelector('[data-testid=stStatusWidget]'));"
                                "const l=document.querySelectorAll('.st-key-_sb_stack_rows_box a.dbs-stack-outline-link').length;"
                                "const t=document.querySelectorAll('.st-key-data_summary [data-tag], .st-key-data_summary span[data-baseweb=\"tag\"]').length;"
                                "const n=Boolean(document.querySelector('.st-key-_sidebar_stacked_modalities_nav input'));"
                                "return `${p}|${s}|${l}|${t}|${n}`;})()"
                            )

                        async def _click(expr: str) -> None:
                            sig0 = await _dom_sig()
                            pt = await c.eval_js(
                                "(()=>{let e="
                                + expr
                                + ";if(!e)return null;"
                                + "e.scrollIntoView({block:'center'});"
                                + "let r=e.getBoundingClientRect();"
                                + "return {x:r.x+r.width/2,y:r.y+r.height/2}})()"
                            )
                            self.assertIsNotNone(pt, f"Missing element: {expr}")
                            await c.mouse_click(pt["x"], pt["y"])
                            saw_change = False
                            idle_after = 0
                            for _ in range(25):
                                await asyncio.sleep(0.04)
                                sig_now = await _dom_sig()
                                if sig_now != sig0:
                                    saw_change = True
                                if not ("|true|" in sig_now) and (
                                    saw_change or _ >= 4
                                ):
                                    idle_after += 1
                                    if idle_after >= 2:
                                        break
                                else:
                                    idle_after = 0

                        async def _key(
                            key: str, code: str, vk: int, mod: int = 0
                        ) -> None:
                            for ev_t in ("keyDown", "keyUp"):
                                await c.call(
                                    "Input.dispatchKeyEvent",
                                    {
                                        "type": ev_t,
                                        "key": key,
                                        "code": code,
                                        "windowsVirtualKeyCode": vk,
                                        "modifiers": mod,
                                    },
                                )

                        async def _inspect_focus(run_idx: int) -> dict:
                            marker = f"AUDIT_RUN_{run_idx}_STATE:"
                            return await c.eval_js(
                                f"""(() => {{
                                    const a = document.activeElement;
                                    const h = a ? a.closest('.st-key-_sb_stack_adder_partial') : null;
                                    const r = a ? a.getBoundingClientRect() : {{width: 0, height: 0}};
                                    const sbLinks = document.querySelectorAll(
                                        '.st-key-_sb_stack_rows_box a.dbs-stack-outline-link'
                                    ).length;
                                    const topTags = document.querySelectorAll(
                                        '.st-key-data_summary [data-tag], .st-key-data_summary span[data-baseweb="tag"]'
                                    ).length;
                                    const txt = document.body.innerText || '';
                                    const state = txt.includes({marker!r})
                                        ? JSON.parse(txt.split({marker!r}).pop().split('\\n')[0])
                                        : {{}};
                                    return {{
                                        tag: a ? a.tagName : null,
                                        in_hidden_adder: Boolean(h),
                                        width: r.width,
                                        height: r.height,
                                        sbLinks,
                                        topTags,
                                        state,
                                    }};
                                }})()"""
                            )

                        expected_all = [
                            "BrainSense Streaming",
                            "BrainSense Survey",
                            "Indefinite Streaming",
                        ]
                        cases = [
                            ("en", 1, "mounted", False),
                            ("en", 2, "existing", True),
                            ("de", 1, "mounted", False),
                            ("de", 2, "existing", False),
                            ("zh", 2, "mounted", True),
                        ]
                        for idx_c, (
                            lang,
                            init_n,
                            grid_mode,
                            do_idle,
                        ) in enumerate(cases):
                            marker = f"AUDIT_RUN_{idx_c}_STATE:"
                            url = (
                                f"http://127.0.0.1:{st_port}/"
                                f"?lang={lang}&initial={init_n}"
                                f"&grid={grid_mode}&run={idx_c}"
                            )
                            await c.call("Page.navigate", {"url": url})
                            for _ in range(100):
                                ready = await c.eval_js(
                                    f"Boolean(document.body && document.body.innerText.includes({marker!r}))"
                                )
                                if ready:
                                    break
                                await asyncio.sleep(0.2)
                            # Wait for custom component iframes (st_aggrid) to
                            # mount and complete their initial component-ready
                            # rerun before interacting with sidebar popovers.
                            stable_idle_ticks = 0
                            last_ag_diag = None
                            for _ in range(50):
                                last_ag_diag = await c.eval_js(
                                    f"""(() => {{
                                        const allIfs = Array.from(document.querySelectorAll('iframe'));
                                        const agIfs = allIfs.filter(
                                            f => (f.title || '').includes('agGrid') || (f.src || '').includes('st_aggrid')
                                        );
                                        const txt = document.body ? (document.body.innerText || '') : '';
                                        const outerState = txt.includes({marker!r})
                                            ? txt.split({marker!r}).pop().split('\\n')[0]
                                            : null;
                                        const excs = Array.from(document.querySelectorAll('[data-testid="stException"]')).map(
                                            e => (e.innerText || '').slice(0, 160)
                                        );
                                        const busy = Boolean(document.querySelector('[data-testid="stStatusWidget"]'));
                                        if (!agIfs.length) {{
                                            return {{settled: false, busy, agCount: 0, allCount: allIfs.length, outerState, excs}};
                                        }}
                                        const frames = agIfs.map(f => {{
                                            try {{
                                                const doc = f.contentDocument;
                                                return {{
                                                    ready: doc ? doc.readyState : null,
                                                    root: Boolean(doc && doc.querySelector('.ag-root-wrapper')),
                                                    selectedRows: doc ? doc.querySelectorAll('.ag-row-selected').length : 0
                                                }};
                                            }} catch (_) {{
                                                return {{ready: 'cross_origin', root: true, selectedRows: null}};
                                            }}
                                        }});
                                        const allLoaded = frames.every(fr => fr.ready === 'complete' && fr.root);
                                        return {{
                                            settled: Boolean(allLoaded && !busy),
                                            allLoaded,
                                            busy,
                                            agCount: agIfs.length,
                                            allCount: allIfs.length,
                                            frames,
                                            outerState,
                                            excs
                                        }};
                                    }})()"""
                                )
                                if isinstance(
                                    last_ag_diag, dict
                                ) and last_ag_diag.get("settled"):
                                    stable_idle_ticks += 1
                                    if stable_idle_ticks >= 3:
                                        break
                                else:
                                    stable_idle_ticks = 0
                                await asyncio.sleep(0.12)
                            self.assertGreaterEqual(
                                stable_idle_ticks,
                                3,
                                f"st_aggrid iframes did not settle (action=Page.navigate:{url}): {last_ag_diag}",
                            )
                            if not await c.eval_js(
                                "Boolean(document.querySelector("
                                "'.st-key-_sidebar_stacked_modalities_nav input'))"
                            ):
                                await _click(
                                    "Array.from(document.querySelectorAll("
                                    "'[data-testid=stSidebar] details summary'))"
                                    ".find(e=>/Stack|Stapel|堆叠|队列/.test(e.innerText))"
                                )
                            inp_ready = False
                            for _ in range(40):
                                inp_ready = bool(
                                    await c.eval_js(
                                        "(()=>{let e=document.querySelector("
                                        "'.st-key-_sidebar_stacked_modalities_nav input');"
                                        "if(!e)return false;"
                                        "let r=e.getBoundingClientRect();"
                                        "return r.width>0&&r.height>0})()"
                                    )
                                )
                                if inp_ready:
                                    break
                                await asyncio.sleep(0.15)
                            self.assertTrue(
                                inp_ready, await _inspect_focus(idx_c)
                            )
                            await _click(
                                "document.querySelector("
                                "'.st-key-_sidebar_stacked_modalities_nav input')"
                            )
                            opt_ready = False
                            for _ in range(30):
                                opt_ready = bool(
                                    await c.eval_js(
                                        "(()=>{let e=document.querySelector('[role=option]');"
                                        "if(!e)return false;"
                                        "let r=e.getBoundingClientRect();"
                                        "return r.width>0&&r.height>0})()"
                                    )
                                )
                                if opt_ready:
                                    break
                                await asyncio.sleep(0.15)
                            self.assertTrue(
                                opt_ready, await _inspect_focus(idx_c)
                            )
                            await _click(
                                "document.querySelector('[role=option]')"
                            )
                            f0 = await _inspect_focus(idx_c)
                            for _ in range(65):
                                if (
                                    f0["sbLinks"] == 3
                                    and f0["topTags"] == 3
                                    and f0["width"] > 0
                                    and f0["height"] > 0
                                    and f0["state"].get("data_summary")
                                    == expected_all
                                    and f0["state"].get(
                                        "_canonical_stack_order"
                                    )
                                    == expected_all
                                    and f0["state"].get(
                                        "_sidebar_stacked_modalities_nav"
                                    )
                                    == expected_all
                                ):
                                    break
                                await asyncio.sleep(0.15)
                                f0 = await _inspect_focus(idx_c)
                            self.assertFalse(f0["in_hidden_adder"], f0)
                            self.assertGreater(f0["width"], 0, f0)
                            self.assertGreater(f0["height"], 0, f0)
                            self.assertEqual(f0["sbLinks"], 3, f0)
                            self.assertEqual(f0["topTags"], 3, f0)
                            self.assertEqual(
                                f0["state"].get("data_summary"),
                                expected_all,
                                f0,
                            )

                            async def _wait_settled_stack(
                                case_idx: int = idx_c,
                                exp_list: list[str] = expected_all,
                            ) -> dict:
                                snap_f = await _inspect_focus(case_idx)
                                for _ in range(35):
                                    running = await c.eval_js(
                                        "Boolean(document.querySelector("
                                        "'[data-testid=stStatusWidget]'))"
                                    )
                                    snap_f = await _inspect_focus(case_idx)
                                    if (
                                        not running
                                        and snap_f["sbLinks"] == 3
                                        and snap_f["topTags"] == 3
                                        and not snap_f["in_hidden_adder"]
                                        and snap_f["state"].get(
                                            "_canonical_stack_order"
                                        )
                                        == exp_list
                                    ):
                                        break
                                    await asyncio.sleep(0.08)
                                return snap_f

                            # Tab -> Enter
                            await _key("Tab", "Tab", 9, 0)
                            f_tab = await _inspect_focus(idx_c)
                            for _ in range(20):
                                if (
                                    f_tab["width"] > 0
                                    and f_tab["height"] > 0
                                    and not f_tab["in_hidden_adder"]
                                ):
                                    break
                                await asyncio.sleep(0.05)
                                f_tab = await _inspect_focus(idx_c)
                            self.assertFalse(f_tab["in_hidden_adder"], f_tab)
                            self.assertGreater(f_tab["width"], 0, f_tab)
                            self.assertGreater(f_tab["height"], 0, f_tab)
                            await _key("Enter", "Enter", 13, 0)
                            await _wait_settled_stack()

                            # Shift+Tab -> Space
                            await _key("Tab", "Tab", 9, 8)
                            f_stab = await _inspect_focus(idx_c)
                            for _ in range(20):
                                if (
                                    f_stab["width"] > 0
                                    and f_stab["height"] > 0
                                    and not f_stab["in_hidden_adder"]
                                ):
                                    break
                                await asyncio.sleep(0.05)
                                f_stab = await _inspect_focus(idx_c)
                            self.assertFalse(f_stab["in_hidden_adder"], f_stab)
                            self.assertGreater(f_stab["width"], 0, f_stab)
                            self.assertGreater(f_stab["height"], 0, f_stab)
                            await _key(" ", "Space", 32, 0)
                            await _wait_settled_stack()

                            if do_idle:
                                f_pre_idle = await _inspect_focus(idx_c)
                                prev_idle_cnt = int(
                                    f_pre_idle["state"].get("idle_count") or 0
                                )
                                await _click(
                                    "document.querySelector('.st-key-_idle_rerun_btn button')"
                                )
                                idle_ready = False
                                f_idle = await _inspect_focus(idx_c)
                                for _ in range(40):
                                    f_idle = await _inspect_focus(idx_c)
                                    btn_ok = await c.eval_js(
                                        "(()=>{let b=document.querySelector("
                                        "'.st-key-_idle_rerun_btn button');"
                                        "if(!b)return false;"
                                        "const busy=Boolean(document.querySelector("
                                        "'[data-testid=stStatusWidget]'));"
                                        "let r=b.getBoundingClientRect();"
                                        "return !busy&&r.width>0&&r.height>0})()"
                                    )
                                    cur_idle_cnt = int(
                                        f_idle["state"].get("idle_count") or 0
                                    )
                                    if (
                                        btn_ok
                                        and cur_idle_cnt == prev_idle_cnt + 1
                                        and f_idle["sbLinks"] == 3
                                        and f_idle["topTags"] == 3
                                    ):
                                        idle_ready = True
                                        break
                                    await asyncio.sleep(0.15)
                                self.assertTrue(idle_ready, f_idle)
                                await _key("Tab", "Tab", 9, 0)
                                await _key("Enter", "Enter", 13, 0)

                            f_end = await _wait_settled_stack()
                            self.assertFalse(f_end["in_hidden_adder"], f_end)
                            self.assertEqual(f_end["sbLinks"], 3, f_end)
                            self.assertEqual(f_end["topTags"], 3, f_end)
                            for k in (
                                "data_summary",
                                "_canonical_stack_order",
                                "_sidebar_stacked_modalities_nav",
                            ):
                                self.assertEqual(
                                    f_end["state"].get(k),
                                    expected_all,
                                    (lang, init_n, grid_mode, do_idle, f_end),
                                )
                    finally:
                        ws.close()

                asyncio.run(_run_cases())
            finally:
                for proc in (chrome, server):
                    if proc is not None:
                        proc.terminate()
                        try:
                            proc.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            proc.kill()


if __name__ == "__main__":
    unittest.main()
