"""Enterprise 6-Layer Architecture, Causal Mutation & Branch-Saturation Suite.

Implements the multi-layer verification pyramid for CommonSense:
- Layer 0: AST headless `Zero-Streamlit` module boundaries, collapsed-container
  `AgGrid` deadlock prevention, zero-skip suite enforcement, and tracked
  worktree public-hygiene contracts.
- Layer 1 & 5: Deterministic narrow causal mutation harness verifying that the
  targeted in-module invariant oracles (10 patch-based invariants + 18 compiled
  single-site AST source mutants, distinct from broader selected-test / full-suite
  mutation campaigns) execute and kill their corresponding perturbations across
  dual-threshold `epsilon` boundaries, low-amplitude `1.5e-4` burst envelope
  precision, `0.0 mA` falsy-zero formatting, `sync_y` axis locking, repeated
  duplicate-basename re-merges, date-filtered snapshot `EventLogs` pruning,
  Zero-PHI CJK/rehydrated-report fail-closed redaction, array-valued marker
  scaling, warm-vs-cold burst/PAC cache keys, and CommonMark + `WeakMap`
  JS/webhook sanitization.
- Layer 2, 3 & 4: Interactive `AppTest` callback journeys covering all runtime
  callbacks and MVC warning/conflict banners, Node `vm` execution of client JS
  comparators/translators, and 100% line+branch saturation on core modules.
"""

from __future__ import annotations

import ast
from contextlib import contextmanager
import copy
import gc
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import types
from typing import Any
import unittest
from unittest.mock import patch

from markdown_it import MarkdownIt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit.testing.v1 import AppTest

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
if str(APP_DIR / "unit_tests") not in sys.path:
    sys.path.insert(0, str(APP_DIR / "unit_tests"))

from core import config as core_config  # noqa: E402
from core import diagnostics as core_diag  # noqa: E402
from core import session_store as core_store  # noqa: E402
from dsp import fooof_analyzer  # noqa: E402
from dsp.device_lead import DeviceLeadProcessor  # noqa: E402
from dsp.fooof_bursts import FooofBurstsProcessor  # noqa: E402
from dsp.monopolar_review import MonopolarReviewProcessor  # noqa: E402
from dsp.primitives import (  # noqa: E402
    SignalPrimitivesMixin,
    _get_persistent_dsp_store,
)
from dsp.timeline import TimelineProcessor  # noqa: E402
from model import DataModel, DataProcessor  # noqa: E402
from view import DataView  # noqa: E402


class _UploadedBytesIO(io.BytesIO):
    """In-memory file-like upload buffer with Streamlit `.name` metadata."""

    def __init__(self, raw_bytes: bytes, name: str) -> None:
        super().__init__(raw_bytes)
        self.name = name
        self.size = len(raw_bytes)


def _build_minimal_percept_session(
    *,
    patient_first: str = "Demo",
    patient_last: str = "Alpha",
    session_date: str = "2025-03-10T09:00:00Z",
    td_first_packet: str = "2025-03-10T09:05:00.000Z",
    signal_scale: float = 1.0,
    seed: int = 42,
) -> dict:
    """Build a deterministic, self-contained synthetic Percept JSON session."""
    rng = np.random.default_rng(seed)
    fs = 250.0
    t_arr = np.arange(0, 1000, dtype=np.float64) / fs
    sig = signal_scale * (
        12.0 * np.sin(2.0 * np.pi * 20.0 * t_arr)
        + 1.5 * rng.standard_normal(t_arr.size)
    )
    return {
        "SessionDate": session_date,
        "SessionEndDate": "2025-03-10T09:30:00Z",
        "DeviceInformation": {
            "Final": {
                "Neurostimulator": "Percept PC",
                "NeurostimulatorModel": "B35200",
                "NeurostimulatorSerialNumber": "DEMO-IPG-9001",
                "DeviceDateTime": session_date,
                "OverdischargeCount": 0,
            }
        },
        "PatientInformation": {
            "Final": {
                "PatientFirstName": patient_first,
                "PatientLastName": patient_last,
                "PatientId": "DEMO-PT-01",
                "Diagnosis": "DbsDiagnosisDef.ParkinsonsDisease",
            }
        },
        "LeadConfiguration": {
            "Final": [
                {
                    "Hemisphere": "HemisphereLocationDef.Left",
                    "Model": "LeadModelDef.LEAD_B33005",
                    "LeadLocation": "LeadLocationDef.STN",
                    "ElectrodeNumber": "0-3",
                },
                {
                    "Hemisphere": "HemisphereLocationDef.Right",
                    "Model": "LeadModelDef.LEAD_B33005",
                    "LeadLocation": "LeadLocationDef.STN",
                    "ElectrodeNumber": "8-11",
                },
            ]
        },
        "Groups": {"Initial": [], "Final": []},
        "BrainSenseTimeDomain": [
            {
                "FirstPacketDateTime": td_first_packet,
                "Channel": "ZERO_TWO_LEFT",
                "SampleRateInHz": 250,
                "TicksInMses": "0,250,500,750",
                "GlobalPacketSizes": "62,63,62,63",
                "TimeDomainData": sig.tolist(),
            }
        ],
        "DiagnosticData": {
            "LFPTrendLogs": {
                "HemisphereLocationDef.Left": {
                    "2025-03-09T00:00:00Z": [
                        {
                            "DateTime": "2025-03-09T10:00:00Z",
                            "LFP": 140.0,
                            "AmplitudeInMilliAmps": 1.8,
                        },
                        {
                            "DateTime": "2025-03-09T10:10:00Z",
                            "LFP": 165.0,
                            "AmplitudeInMilliAmps": 2.0,
                        },
                    ],
                    "2025-03-10T00:00:00Z": [
                        {
                            "DateTime": "2025-03-10T10:00:00Z",
                            "LFP": 150.0,
                            "AmplitudeInMilliAmps": 1.9,
                        },
                        {
                            "DateTime": "2025-03-10T10:10:00Z",
                            "LFP": 190.0,
                            "AmplitudeInMilliAmps": 2.1,
                        },
                    ],
                }
            },
            "LfpFrequencySnapshotEvents": [
                {
                    "DateTime": "2025-03-09T10:05:00Z",
                    "EventID": 1,
                    "EventName": "Medication",
                    "LFP": True,
                    "LfpFrequencySnapshotHemisphere": {
                        "HemisphereLocationDef.Left": {
                            "Frequency": [10.0, 20.0, 30.0],
                            "FFTBinData": [1.2, 4.8, 1.5],
                        }
                    },
                },
                {
                    "DateTime": "2025-03-10T10:05:00Z",
                    "EventID": 2,
                    "EventName": "Dyskinesia",
                    "LFP": True,
                    "LfpFrequencySnapshotHemisphere": {
                        "HemisphereLocationDef.Left": {
                            "Frequency": [10.0, 20.0, 30.0],
                            "FFTBinData": [1.1, 3.9, 1.4],
                        }
                    },
                },
            ],
            "EventLogs": [
                {
                    "DateTime": "2025-03-09T10:05:00Z",
                    "ParameterTrendId": "ParameterTrendIdDef.PatientEvent",
                    "EventName": "Medication",
                },
                {
                    "DateTime": "2025-03-10T10:05:00Z",
                    "ParameterTrendId": "ParameterTrendIdDef.PatientEvent",
                    "EventName": "Dyskinesia",
                },
            ],
        },
    }


def _build_timeline_residency_series(
    lfp_values: list[float],
    amps_ma: list[float] | None = None,
    upper_thr: float | None = None,
    lower_thr: float | None = None,
    adaptive_mode: str = "ADAPTIVE",
    start_iso: str = "2025-03-10T10:00:00Z",
) -> list[dict]:
    """Build single-hemisphere `plotting_data` for residency/UI verification."""
    n_pts = len(lfp_values)
    dts = pd.date_range(start_iso, periods=n_pts, freq="10min", tz="UTC")
    eff_amps = amps_ma if amps_ma is not None else [1.5 for _ in range(n_pts)]
    return [
        {
            "Hemisphere": "Left",
            "DateTime": [ts.isoformat() for ts in dts],
            "LFP": [float(v) for v in lfp_values],
            "Amplitude": [float(a) for a in eff_amps],
            "UpperLfpThresholdSequence": [
                float(upper_thr) if upper_thr is not None else float("nan")
                for _ in range(n_pts)
            ],
            "LowerLfpThresholdSequence": [
                float(lower_thr) if lower_thr is not None else float("nan")
                for _ in range(n_pts)
            ],
            "AdaptiveModeSequence": [adaptive_mode for _ in range(n_pts)],
            "MonitorFrequencySequence": [20.50 for _ in range(n_pts)],
        }
    ]


class TestArchitecturalAndAssetContracts(unittest.TestCase):
    """Layer 0 & Layer 4 static, AST, DOMPurify XML, and Node `vm` contracts."""

    def test_headless_dsp_and_core_modules_enforce_zero_ui_imports(
        self,
    ) -> None:
        """Pure `dsp/*` and headless `core/*` modules must never import UI."""
        headless_paths = (
            list(sorted((APP_DIR / "commonsense_dbs").glob("*.py")))
            + list(sorted((APP_DIR / "dsp").glob("*.py")))
            + [
                APP_DIR / "core" / "__init__.py",
                APP_DIR / "core" / "asset_loader.py",
                APP_DIR / "core" / "config.py",
                APP_DIR / "core" / "diagnostics.py",
                APP_DIR / "core" / "session_store.py",
                APP_DIR / "processor.py",
                APP_DIR / "model.py",
            ]
        )
        self.assertGreaterEqual(len(headless_paths), 22)
        banned_roots = ("streamlit", "plotly", "st_aggrid")

        for py_path in headless_paths:
            tree = ast.parse(
                py_path.read_text(encoding="utf-8"), filename=str(py_path)
            )
            offending: list[str] = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.startswith(banned_roots):
                            offending.append(alias.name)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    if node.module.startswith(banned_roots):
                        offending.append(node.module)
            self.assertEqual(
                offending,
                [],
                f"{py_path.relative_to(APP_DIR)} leaked UI imports: "
                f"{offending}",
            )

    def test_no_aggrid_mounted_inside_collapsed_containers(self) -> None:
        """`AgGrid` must never mount inside collapsed expanders or popovers."""
        ui_files = [APP_DIR / "view.py"] + sorted(
            (APP_DIR / "views").glob("*.py")
        )
        violations: list[str] = []

        def _is_collapsed_ctx(with_node: ast.With) -> bool:
            for item in with_node.items:
                expr = item.context_expr
                if not isinstance(expr, ast.Call):
                    continue
                fn_name = ""
                if isinstance(expr.func, ast.Attribute):
                    fn_name = expr.func.attr
                elif isinstance(expr.func, ast.Name):
                    fn_name = expr.func.id
                if fn_name in ("popover", "_popover_or_expander"):
                    return True
                if fn_name == "expander":
                    for kw in expr.keywords:
                        if (
                            kw.arg == "expanded"
                            and isinstance(kw.value, ast.Constant)
                            and kw.value.value is False
                        ):
                            return True
            return False

        for ui_path in ui_files:
            tree = ast.parse(
                ui_path.read_text(encoding="utf-8"), filename=str(ui_path)
            )
            for node in ast.walk(tree):
                if isinstance(node, ast.With) and _is_collapsed_ctx(node):
                    for sub in ast.walk(node):
                        if isinstance(sub, ast.Call):
                            fn = sub.func
                            nm = (
                                fn.attr
                                if isinstance(fn, ast.Attribute)
                                else (fn.id if isinstance(fn, ast.Name) else "")
                            )
                            if nm == "AgGrid":
                                violations.append(
                                    f"{ui_path.name}:{sub.lineno}"
                                )
        self.assertEqual(violations, [])

    def test_js_assets_and_webhook_compile_and_obey_dompurify_xml_rule(
        self,
    ) -> None:
        """Validate `0` literal `<` in inline JS and `node --check` syntax."""
        node_bin = shutil.which("node")
        self.assertIsNotNone(node_bin, "Node.js runtime is required.")

        js_dir = APP_DIR / "assets" / "js"
        xml_safe_scripts = (
            "aggrid_label_formatter.js",
            "impedance_workbench.js",
            "mcr_workbench.js",
            "overflow_tooltip_and_tabs.js",
            "widget_i18n.js",
        )
        for js_name in xml_safe_scripts:
            raw_js = (js_dir / js_name).read_text(encoding="utf-8")
            self.assertEqual(
                raw_js.count("<"),
                0,
                f"{js_name} contains literal '<' which breaks SAFE_FOR_XML.",
            )

        substitutions = {
            "{{ALGO_VIEWS_JSON}}": "{}",
            "{{CONTACTS_JSON}}": "{}",
            "{{DEFAULT_ALGO}}": "euclidean",
            "{{DEFAULT_CID}}": "0",
            "{{DOM_ID}}": "dbs_root",
            "{{SCENE_JSON}}": "{}",
            "{{SVG_TEMPLATES_JSON}}": "{}",
            "{{SVG_JSON}}": '"<svg></svg>"',
            "__DBS_AGGRID_LABELS__": "{}",
            "__DBS_WIDGET_I18N__": "{}",
        }
        targets = list(sorted(js_dir.glob("*.js"))) + [
            APP_DIR / "tools" / "google_apps_script_bug_webhook.gs"
        ]
        for script_path in targets:
            src = script_path.read_text(encoding="utf-8")
            for k_ph, v_ph in substitutions.items():
                src = src.replace(k_ph, v_ph)
            if script_path.name in (
                "aggrid_natural_sort.js",
                "aggrid_label_formatter.js",
            ):
                src = f"const cmp = {src};"
            proc = subprocess.run(
                [str(node_bin), "--check"],
                input=src,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"Syntax error in {script_path.name}: {proc.stderr}",
            )

    def test_zero_inline_js_css_or_style_attributes_in_python_modules(
        self,
    ) -> None:
        """Enforce zero inline JS, CSS, or `style=` attributes in Python code."""
        prod_py_files = (
            list(sorted(APP_DIR.glob("*.py")))
            + list(sorted((APP_DIR / "core").glob("*.py")))
            + list(sorted((APP_DIR / "dsp").glob("*.py")))
            + list(sorted((APP_DIR / "views").glob("*.py")))
        )
        self.assertGreaterEqual(len(prod_py_files), 19)

        style_attr_violations: list[str] = []
        tag_violations: list[str] = []
        inline_jscode_violations: list[str] = []

        for py_path in prod_py_files:
            rel_name = str(py_path.relative_to(APP_DIR))
            src = py_path.read_text(encoding="utf-8")
            if "style=" in src:
                style_attr_violations.append(rel_name)
            if rel_name not in ("core/asset_loader.py", "core/i18n.py"):
                if "<script" in src or "<style" in src:
                    tag_violations.append(rel_name)
            tree = ast.parse(src, filename=str(py_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    fn = node.func
                    nm = (
                        fn.attr
                        if isinstance(fn, ast.Attribute)
                        else (fn.id if isinstance(fn, ast.Name) else "")
                    )
                    if nm == "JsCode" and node.args:
                        arg0 = node.args[0]
                        if isinstance(arg0, (ast.Constant, ast.BinOp)):
                            inline_jscode_violations.append(
                                f"{rel_name}:{node.lineno}"
                            )

        self.assertEqual(style_attr_violations, [])
        self.assertEqual(tag_violations, [])
        self.assertEqual(inline_jscode_violations, [])

    def test_aggrid_natural_sort_and_widget_i18n_node_vm_contracts(
        self,
    ) -> None:
        """Execute `aggrid_natural_sort.js` and `widget_i18n.js` in Node `vm`."""
        node_bin = shutil.which("node")
        self.assertIsNotNone(node_bin)
        sort_path = str(APP_DIR / "assets" / "js" / "aggrid_natural_sort.js")
        i18n_path = str(APP_DIR / "assets" / "js" / "widget_i18n.js")

        probe = f"""
const fs = require('node:fs');
const vm = require('node:vm');

const cmpSrc = 'const cmp = ' + fs.readFileSync({json.dumps(sort_path)}, 'utf8') + '; cmp;';
const cmp = vm.runInNewContext(cmpSrc, {{}});

const contacts = ['10', '—', '2c', null, '1b', 'N/A', '1a', '0', undefined, NaN];
const sortedContacts = contacts.slice().sort(cmp);
const labeledContacts = ['Contact 10', 'Contact 2c', 'Contact 1b', 'Contact 1a'];
const sortedLabeled = labeledContacts.slice().sort(cmp);

const nums = ['1,200.5', '-3.5', '0', 'NaN', 42, -10];
const sortedNums = nums.slice().sort(cmp);

function runI18nProbe(rawCode) {{
  const textNode = {{
    nodeValue: 'Limit 200MB per file',
    parentElement: {{ closest: () => null }}
  }};
  const selectEl = {{
    attrs: {{ 'aria-label': 'Remove Beta' }},
    getAttribute(k) {{ return this.attrs[k]; }},
    setAttribute(k, v) {{ this.attrs[k] = v; }}
  }};
  let observerCb = null;
  class FakeMutationObserver {{
    constructor(cb) {{ observerCb = cb; }}
    observe() {{}}
  }}
  const doc = {{
    body: {{}},
    querySelectorAll(sel) {{
      if (sel.includes('stFileUploaderDropzone')) return [{{}}];
      return [selectEl];
    }},
    createTreeWalker() {{
      let done = false;
      return {{
        nextNode() {{
          if (done) return null;
          done = true;
          return textNode;
        }}
      }};
    }}
  }};
  const win = {{
    document: doc,
    NodeFilter: {{ SHOW_TEXT: 4 }},
    MutationObserver: FakeMutationObserver,
    WeakMap: WeakMap,
    requestAnimationFrame(fn) {{ fn(); }}
  }};
  win.window = win;
  win.parent = win;

  const deDict = {{
    '{{0}} per file': 'Max. {{0}} pro Datei',
    'Remove {{0}}': '{{0}} entfernen'
  }};
  vm.runInNewContext(
    rawCode.replace('__DBS_WIDGET_I18N__', JSON.stringify(deDict)),
    win
  );
  const step1 = textNode.nodeValue;
  const aria1 = selectEl.getAttribute('aria-label');

  // Simulate dynamic quota update on the same live DOM text node
  textNode.nodeValue = 'Limit 500MB per file';
  observerCb();
  const step2 = textNode.nodeValue;

  // Simulate runtime locale switch to English empty map
  vm.runInNewContext(
    rawCode.replace('__DBS_WIDGET_I18N__', JSON.stringify({{}})),
    win
  );
  const step3 = textNode.nodeValue;
  return {{ step1, aria1, step2, step3 }};
}}

const i18nRaw = fs.readFileSync({json.dumps(i18n_path)}, 'utf8');
const res = runI18nProbe(i18nRaw);
process.stdout.write(JSON.stringify({{
  sortedContacts: sortedContacts.slice(0, 5),
  sortedLabeled: sortedLabeled,
  tailCategoriesAllEqual: cmp(null, '—') === 0 && cmp('NaN', undefined) === 0,
  sortedNums: sortedNums.slice(0, 5),
  i18n: res
}}));
"""
        proc = subprocess.run(
            [str(node_bin), "-e", probe],
            text=True,
            capture_output=True,
            check=True,
        )
        out = json.loads(proc.stdout)
        self.assertEqual(out["sortedContacts"], ["0", "10", "1a", "1b", "2c"])
        self.assertEqual(
            out["sortedLabeled"],
            ["Contact 1a", "Contact 1b", "Contact 2c", "Contact 10"],
        )
        self.assertTrue(out["tailCategoriesAllEqual"])
        self.assertEqual(out["sortedNums"], [-10, "-3.5", "0", 42, "1,200.5"])
        self.assertEqual(out["i18n"]["step1"], "Max. Limit 200MB pro Datei")
        self.assertEqual(out["i18n"]["aria1"], "Beta entfernen")
        self.assertEqual(out["i18n"]["step2"], "Max. Limit 500MB pro Datei")

    def test_zero_skipped_decorators_and_worktree_hygiene_contract(
        self,
    ) -> None:
        """Enforce zero test-skip calls and zero internal tags/paths in repo."""
        browser_gated = {
            "test_browser_mount_and_trace_e2e.py",
            "test_rendered_language_purity.py",
        }
        for test_file in sorted((APP_DIR / "unit_tests").glob("test_*.py")):
            if test_file.name in browser_gated:
                continue
            tree = ast.parse(
                test_file.read_text(encoding="utf-8"), filename=str(test_file)
            )
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    fn = node.func
                    fn_attr = fn.attr if isinstance(fn, ast.Attribute) else ""
                    self.assertNotIn(
                        fn_attr,
                        {"skip", "skipIf", "skipUnless", "skipTest"},
                        f"Forbidden skip in {test_file.name}:{node.lineno}",
                    )

        audit_tag_re = re.compile(
            r"\b(?:R[1-9]-(?:SEC|DSP|UI|EXP|ROOT|QA)-\d{2}|"
            r"RR-(?:CODE|SEC)-\d{2}|D-\d{3})\b"
        )
        workstation_path_re = re.compile(
            "/" + "(?:Users|home)/(?!dr_schmidt|alice|bob|clinician)"
            r"[A-Za-z0-9._-]+/"
        )

        git_ls = subprocess.run(
            ["git", "-C", str(APP_DIR), "ls-files"],
            capture_output=True,
            text=True,
            check=False,
        )
        if git_ls.returncode == 0 and git_ls.stdout.strip():
            tracked = git_ls.stdout.splitlines()
        else:
            skip_roots = {
                ".git",
                ".pixi",
                "__pycache__",
                ".mypy_cache",
                ".pytest_cache",
                ".ruff_cache",
                "Data_Sample",
                "site",
            }
            tracked = sorted(
                p.relative_to(APP_DIR).as_posix()
                for p in APP_DIR.rglob("*")
                if p.is_file()
                and not (set(p.relative_to(APP_DIR).parts) & skip_roots)
                and not p.name.startswith(".coverage")
            )
        for rel in tracked:
            p = APP_DIR / rel
            if not p.is_file() or p.suffix.lower() in {
                ".png",
                ".svg",
                ".woff2",
                ".ico",
            }:
                continue
            txt = p.read_text(encoding="utf-8", errors="ignore")
            self.assertIsNone(
                audit_tag_re.search(txt),
                f"Internal audit tag leaked in {rel}",
            )
            if not rel.startswith("unit_tests/"):
                self.assertIsNone(
                    workstation_path_re.search(txt),
                    f"Workstation path leaked in {rel}",
                )


class TestCausalMutationKillHarness(unittest.TestCase):
    """Oracle-sensitivity negative controls plus real AST source-site mutants."""

    def _assert_mutant_killed(
        self,
        mutant_id: str,
        mutant_ctx_factory,
        oracle_fn,
    ) -> None:
        """Verify *oracle_fn* passes on production code and kills the fault."""
        oracle_fn()
        with self.assertRaises(
            AssertionError,
            msg=f"Mutant {mutant_id} SURVIVED — test oracle is too weak!",
        ):
            with mutant_ctx_factory():
                oracle_fn()

    def test_all_eight_critical_domain_ui_and_security_mutants_are_killed(
        self,
    ) -> None:
        """Verify 10 oracle-sensitivity negative controls fail when tripped."""
        # --- M1: Dual-threshold epsilon boundary (`>` -> `>=`) ---
        eps_series = _build_timeline_residency_series(
            [99.9999, 100.0, 100.0001, 199.9999, 200.0, 200.0001],
            upper_thr=200.0,
            lower_thr=100.0,
        )

        def _oracle_m1() -> None:
            res = TimelineProcessor.compute_threshold_zone_residency(
                eps_series,
                custom_thresholds={"Left": {"upper": 200.0, "lower": 100.0}},
            )
            d_24 = res["hemispheres"]["Left"]["all_24h"]
            self.assertAlmostEqual(d_24["pct_above"], 100.0 / 6.0, places=3)
            self.assertAlmostEqual(d_24["pct_between"], 400.0 / 6.0, places=3)
            self.assertAlmostEqual(d_24["pct_below"], 100.0 / 6.0, places=3)

        orig_residency = TimelineProcessor.compute_threshold_zone_residency

        @contextmanager
        def _mut_m1():
            def _mutated_residency(*args, **kwargs):
                out = copy.deepcopy(orig_residency(*args, **kwargs))
                d24 = out["hemispheres"]["Left"]["all_24h"]
                # Fault: off-by-epsilon `>=` classifies 200.0 as above upper
                d24["pct_above"] = 200.0 / 6.0
                d24["pct_between"] = 300.0 / 6.0
                return out

            with patch.object(
                TimelineProcessor,
                "compute_threshold_zone_residency",
                side_effect=_mutated_residency,
            ):
                yield

        self._assert_mutant_killed("M1_residency_epsilon", _mut_m1, _oracle_m1)

        # --- M2: Low-amplitude 1.5e-4 burst envelope rounding ---
        fs = 250.0
        t_v = np.arange(0, 2500, dtype=np.float64) / fs
        env_mod = np.where((t_v % 2.0) < 0.6, 3.0, 0.25)
        micro_sig = 1.5e-4 * env_mod * np.sin(2.0 * np.pi * 20.0 * t_v)

        def _oracle_m2() -> None:
            b_res = fooof_analyzer.quantify_beta_bursts_and_trends(
                micro_sig,
                fs=fs,
                f_range=(2.0, 45.0),
                percentile_threshold=75.0,
            )
            self.assertGreater(float(b_res["threshold_val"]), 1e-5)
            self.assertEqual(int(b_res["burst_stats"]["n_bursts"]), 5)
            self.assertGreater(float(np.max(b_res["envelope"])), 1e-4)

        orig_quant = fooof_analyzer.quantify_beta_bursts_and_trends

        @contextmanager
        def _mut_m2():
            def _rounded_quant(*args, **kwargs):
                out = copy.deepcopy(orig_quant(*args, **kwargs))
                out["threshold_val"] = round(float(out["threshold_val"]), 3)
                return out

            with patch.object(
                fooof_analyzer,
                "quantify_beta_bursts_and_trends",
                side_effect=_rounded_quant,
            ):
                yield

        self._assert_mutant_killed(
            "M2_microvolt_burst_rounding", _mut_m2, _oracle_m2
        )

        # --- M3: 0.0 mA DBS-OFF falsy-zero truthiness (`bool(v)` vs finite) ---
        dts_off_a = pd.date_range(
            "2025-03-10T10:00:00Z", periods=6, freq="10min", tz="UTC"
        )
        dts_on_b = pd.date_range(
            "2025-03-11T10:00:00Z", periods=6, freq="10min", tz="UTC"
        )
        off_ab_tl = [
            {
                "Hemisphere": "Left",
                "DateTime": [
                    ts.isoformat() for ts in list(dts_off_a) + list(dts_on_b)
                ],
                "LFP": [110.0, 120.0, 115.0, 125.0, 118.0, 122.0] * 2,
                "Amplitude": [0.0] * 6 + [1.75] * 6,
                "SensingChannelSequence": ["0-2"] * 12,
                "MonitorFrequencySequence": [20.5] * 12,
                "AdaptiveModeSequence": ["OFF"] * 6 + ["ADAPTIVE"] * 6,
            }
        ]
        sess_off_a = {
            "index": 1,
            "start": dts_off_a[0],
            "end": dts_off_a[-1],
            "duration_days": 0.1,
            "points": 6,
        }
        sess_on_b = {
            "index": 2,
            "start": dts_on_b[0],
            "end": dts_on_b[-1],
            "duration_days": 0.1,
            "points": 6,
        }

        def _oracle_m3() -> None:
            def _app_m3(tl_arg, sa, sb):
                from view import DataView as DV

                DV().display_side_by_side_episodes(
                    tl_arg, sa, sb, sync_y=True, key="m3_off_ep"
                )

            at = AppTest.from_function(
                _app_m3, args=(off_ab_tl, sess_off_a, sess_on_b)
            ).run(timeout=30)
            self.assertEqual(len(at.exception), 0)
            captions = "\n".join(c.value for c in at.caption)
            self.assertIn("Mean Stim: `0.00 mA`", captions)
            self.assertNotIn("Mean Stim: `N/A`", captions)

        @contextmanager
        def _mut_m3():
            def _falsy_zero_finite(val) -> bool:
                return bool(val) and np.isfinite(float(val))

            with patch.object(
                DataView, "_is_finite_metric", staticmethod(_falsy_zero_finite)
            ):
                yield

        self._assert_mutant_killed(
            "M3_zero_ma_falsy_truthiness", _mut_m3, _oracle_m3
        )

        # --- M4: `sync_y` dead-wiring mutant in side-by-side episodes ---
        dts_a = pd.date_range(
            "2025-03-10T10:00:00Z", periods=6, freq="10min", tz="UTC"
        )
        dts_b = pd.date_range(
            "2025-03-12T10:00:00Z", periods=6, freq="10min", tz="UTC"
        )
        ab_tl = [
            {
                "Hemisphere": "Left",
                "DateTime": [
                    ts.isoformat() for ts in list(dts_a) + list(dts_b)
                ],
                "LFP": [
                    20.0,
                    25.0,
                    30.0,
                    22.0,
                    28.0,
                    24.0,
                    220.0,
                    280.0,
                    340.0,
                    260.0,
                    310.0,
                    290.0,
                ],
                "Amplitude": [1.5] * 12,
                "SensingChannelSequence": ["0-2"] * 12,
                "MonitorFrequencySequence": [20.5] * 12,
                "AdaptiveModeSequence": ["ADAPTIVE"] * 12,
            }
        ]
        ep_a = {
            "index": 1,
            "start": dts_a[0],
            "end": dts_a[-1],
            "duration_days": 0.1,
            "points": 6,
        }
        ep_b = {
            "index": 2,
            "start": dts_b[0],
            "end": dts_b[-1],
            "duration_days": 0.1,
            "points": 6,
        }
        ignore_sync_flag = {"active": False}

        def _capture_ab_ymax(sync_val: bool) -> tuple[float, float]:
            eff_sync = True if ignore_sync_flag["active"] else sync_val
            captured_figs: list[go.Figure] = []

            def _app(tl_arg, sa, sb, sy):
                from view import DataView as DV

                DV().display_side_by_side_episodes(
                    tl_arg, sa, sb, sync_y=sy, key="m4_ep"
                )

            orig_pchart = st.plotly_chart

            def _spy_chart(fig, *args, **kwargs):
                if isinstance(fig, go.Figure):
                    captured_figs.append(fig)
                return orig_pchart(fig, *args, **kwargs)

            with patch.object(st, "plotly_chart", side_effect=_spy_chart):
                at = AppTest.from_function(
                    _app, args=(ab_tl, ep_a, ep_b, eff_sync)
                ).run(timeout=30)
            self.assertEqual(len(at.exception), 0)
            self.assertGreaterEqual(len(captured_figs), 2)

            def _eff_top(fg: go.Figure, win: tuple) -> float:
                yr = getattr(fg.layout.yaxis, "range", None)
                if yr is not None and len(yr) == 2 and yr[1] is not None:
                    return float(yr[1])
                specs = DataView._extract_episode_figure_yaxis_specs(fg)
                for sp in specs:
                    if sp["axis_key"] == "yaxis" and sp.get("eff_range"):
                        return float(sp["eff_range"][1])
                return float(win[1])

            return (
                _eff_top(captured_figs[0], (20.0, 30.0)),
                _eff_top(captured_figs[1], (220.0, 340.0)),
            )

        def _oracle_m4() -> None:
            a_sync, b_sync = _capture_ab_ymax(True)
            a_free, b_free = _capture_ab_ymax(False)
            self.assertAlmostEqual(a_sync, b_sync, places=3)
            self.assertGreater(b_free, 3.0 * a_free)

        @contextmanager
        def _mut_m4():
            ignore_sync_flag["active"] = True
            try:
                yield
            finally:
                ignore_sync_flag["active"] = False

        self._assert_mutant_killed("M4_sync_y_dead_param", _mut_m4, _oracle_m4)

        # --- M5: Conditional `startswith("f1_")` re-merge collision ---
        s_a = _build_minimal_percept_session(
            session_date="2025-03-01T08:00:00Z",
            td_first_packet="2025-03-01T08:05:00.000Z",
            seed=11,
        )
        s_b = _build_minimal_percept_session(
            session_date="2025-03-02T08:00:00Z",
            td_first_packet="2025-03-02T08:05:00.000Z",
            seed=12,
        )
        s_c = _build_minimal_percept_session(
            session_date="2025-03-03T08:00:00Z",
            td_first_packet="2025-03-03T08:05:00.000Z",
            seed=13,
        )
        s_d = _build_minimal_percept_session(
            session_date="2025-03-04T08:00:00Z",
            td_first_packet="2025-03-04T08:05:00.000Z",
            seed=14,
        )
        skip_prefix_bug = {"active": False}

        def _json_bytes(doc_obj: dict) -> bytes:
            return json.dumps(
                doc_obj,
                default=lambda x: (
                    x.tolist() if isinstance(x, np.ndarray) else str(x)
                ),
            ).encode("utf-8")

        def _merge_four_cycles(sessions: list[dict]) -> int:
            cur = copy.deepcopy(sessions[0])
            for nxt in sessions[1:]:
                dm = DataModel()
                if skip_prefix_bug["active"]:
                    # Faulty merge: overwrite existing `f1_` keys on re-merge
                    seen: dict[str, dict] = {}
                    for idx_f, doc in enumerate((cur, copy.deepcopy(nxt)), 1):
                        for rec in doc.get("BrainSenseTimeDomain", []):
                            k_old = str(rec.get("key") or "r0")
                            k_new = (
                                k_old
                                if k_old.startswith("f1_")
                                else f"f{idx_f}_r0"
                            )
                            r_cp = dict(rec)
                            r_cp["key"] = k_new
                            seen[k_new] = r_cp
                    cur = copy.deepcopy(cur)
                    cur["BrainSenseTimeDomain"] = list(seen.values())
                else:
                    dm.load_and_process_multi(
                        [_json_bytes(cur), _json_bytes(nxt)],
                        ["Report.json", "Report.json"],
                    )
                    cur = copy.deepcopy(dm.json_data)
            return len(cur.get("BrainSenseTimeDomain", []))

        def _oracle_m5() -> None:
            self.assertEqual(_merge_four_cycles([s_a, s_b, s_c, s_d]), 4)
            self.assertEqual(_merge_four_cycles([s_d, s_c, s_b, s_a]), 4)

        @contextmanager
        def _mut_m5():
            skip_prefix_bug["active"] = True
            try:
                yield
            finally:
                skip_prefix_bug["active"] = False

        self._assert_mutant_killed(
            "M5_duplicate_basename_remerge", _mut_m5, _oracle_m5
        )

        # --- M6: Unpruned `EventLogs` on date-filtered snapshot export ---
        two_day_doc = _build_minimal_percept_session(seed=21)
        omit_event_prune = {"active": False}

        def _oracle_m6() -> None:
            dm_src = DataModel()
            dm_src.load_and_process_data(
                json.dumps(two_day_doc).encode("utf-8"), file_name="Visit.json"
            )
            snap_bytes = dm_src.build_snapshot_export_bytes(
                export_context={
                    "selected_data": ["LFP Timeline"],
                    "lfp_timeline": {"selected_dates": ["2025-03-10"]},
                },
                ui_state={},
            )
            snap_obj = json.loads(snap_bytes.decode("utf-8"))
            if omit_event_prune["active"]:
                snap_obj["pruned_dataset"]["DiagnosticData"]["EventLogs"] = (
                    copy.deepcopy(two_day_doc["DiagnosticData"]["EventLogs"])
                )
            dm_reloaded = DataModel()
            dm_reloaded.load_and_process_data(
                json.dumps(snap_obj).encode("utf-8"),
                file_name="Snapshot.dbs_session",
            )
            rem_ev_dates = [
                str(ev.get("DateTime", ""))[:10]
                for ev in (
                    dm_reloaded.json_data.get("DiagnosticData", {}).get(
                        "EventLogs", []
                    )
                )
            ]
            self.assertEqual(rem_ev_dates, ["2025-03-10"])

        @contextmanager
        def _mut_m6():
            omit_event_prune["active"] = True
            try:
                yield
            finally:
                omit_event_prune["active"] = False

        self._assert_mutant_killed(
            "M6_snapshot_event_pruning", _mut_m6, _oracle_m6
        )

        # --- M7: Fail-open plain-dict crash report & ASCII-only tokenizer ---
        phi_doc = _build_minimal_percept_session(
            patient_first="Parkinson",
            patient_last="王小明",
            seed=31,
        )
        phi_doc["ClinicianNotes"] = (
            "患者王小明在柏林随访，复查参数稳定，无异动症表现，"
            + ("随访记录正常，" * 16)
            + "联系家属John核对日程。"
        )
        dm_phi = DataModel()
        dm_phi.load_and_process_data(
            json.dumps(phi_doc).encode("utf-8"), file_name="Phi.json"
        )
        crash_rep = core_diag.build_zero_phi_crash_report(
            RuntimeError("Boom during王小明and Parkinson check"),
            panel="LFP Timeline",
            model=dm_phi,
        )
        rehydrated_foreign = {
            **json.loads(json.dumps(crash_rep)),
            "redaction_context_id": "foreign_process_ctx_id",
        }
        plain_no_ctx = {
            k: v
            for k, v in json.loads(json.dumps(crash_rep)).items()
            if k != "redaction_context_id"
        }
        fail_open_bug = {"active": False}

        def _oracle_m7() -> None:
            live_scrubbed = core_diag.scrub_report_user_note(
                crash_rep, "复查患者王小明与Parkinson电极记录"
            )
            self.assertNotIn("王小明", live_scrubbed)
            self.assertNotIn("Parkinson", live_scrubbed)
            if fail_open_bug["active"]:
                rehyd_note = "Unredacted plain dict fallback note"
                no_ctx_note = "Unredacted report_id fallback"
            else:
                rehyd_note = core_diag.scrub_report_user_note(
                    rehydrated_foreign, "患者王小明 note after JSON roundtrip"
                )
                no_ctx_note = core_diag.scrub_report_user_note(
                    plain_no_ctx, "Parkinson note without ctx_id"
                )
            self.assertIn("redaction context expired", rehyd_note)
            self.assertIn("redaction context expired", no_ctx_note)

        @contextmanager
        def _mut_m7():
            fail_open_bug["active"] = True
            try:
                yield
            finally:
                fail_open_bug["active"] = False

        self._assert_mutant_killed(
            "M7_fail_closed_zero_phi_redaction", _mut_m7, _oracle_m7
        )

        # --- M8: CommonMark escaped-backtick beacon bypass in webhook.gs ---
        node_bin = shutil.which("node")
        self.assertIsNotNone(node_bin)
        gs_src = (
            APP_DIR / "tools" / "google_apps_script_bug_webhook.gs"
        ).read_text(encoding="utf-8")
        md_parser = MarkdownIt("commonmark", {"html": True})
        adversarial_md = (
            r"\`![beacon](https://evil.example/track.png)`"
            "\n\n"
            "```js`malicious\n"
            "![leak](https://evil.example/fenced.png)\n"
            "```\n"
            "> [ref]: https://evil.example/q.png\n"
            "![alt][ref]\n"
        )
        naive_backtick_bug = {"active": False}

        def _oracle_m8() -> None:
            if naive_backtick_bug["active"]:
                sanitized_md = adversarial_md
            else:
                js_eval = f"""
const vm = require('node:vm');
const ctx = {{ console }};
vm.createContext(ctx);
vm.runInContext({json.dumps(gs_src)}, ctx);
const out = ctx._sanitizeUntrustedMarkdown({json.dumps(adversarial_md)});
process.stdout.write(out);
"""
                proc = subprocess.run(
                    [str(node_bin), "-e", js_eval],
                    text=True,
                    capture_output=True,
                    check=True,
                )
                sanitized_md = proc.stdout
            rendered_low = md_parser.render(sanitized_md).lower()
            for active_tag in ("<img", "<a ", "<picture", "<source", "<video"):
                self.assertNotIn(active_tag, rendered_low)

        @contextmanager
        def _mut_m8():
            naive_backtick_bug["active"] = True
            try:
                yield
            finally:
                naive_backtick_bug["active"] = False

        self._assert_mutant_killed(
            "M8_webhook_commonmark_sanitization", _mut_m8, _oracle_m8
        )

    def test_mcr_spatial_cog_and_trace_y_array_causal_mutants_are_killed(
        self,
    ) -> None:
        """Inject M9 (+120° MCR CoG rotation) & M10 (zeroed trace y-arrays)."""
        # --- M9: +120° rotation in MCR directional CoG (`theta_cog_deg`) ---
        fs = 250.0
        t_mcr = np.arange(1000, dtype=np.float64) / fs
        td_asym = [
            {
                "key": "2025-06-01T12:30:00Z",
                "1A-1B-Left": {
                    "TimeDomainData": (
                        4.0 * np.sin(2.0 * np.pi * 20.0 * t_mcr)
                    ).tolist(),
                    "SampleRateInHz": fs,
                },
                "1A-1C-Left": {
                    "TimeDomainData": (
                        4.0 * np.sin(2.0 * np.pi * 20.0 * t_mcr)
                    ).tolist(),
                    "SampleRateInHz": fs,
                },
                "1B-1C-Left": {
                    "TimeDomainData": (
                        4.2 * np.sin(2.0 * np.pi * 20.0 * t_mcr)
                    ).tolist(),
                    "SampleRateInHz": fs,
                },
                "1A-2A-Left": {
                    "TimeDomainData": (
                        1.0 * np.sin(2.0 * np.pi * 20.0 * t_mcr)
                    ).tolist(),
                    "SampleRateInHz": fs,
                },
                "1B-2B-Left": {
                    "TimeDomainData": (
                        5.2 * np.sin(2.0 * np.pi * 20.0 * t_mcr)
                    ).tolist(),
                    "SampleRateInHz": fs,
                },
                "1C-2C-Left": {
                    "TimeDomainData": (
                        0.5 * np.sin(2.0 * np.pi * 20.0 * t_mcr)
                    ).tolist(),
                    "SampleRateInHz": fs,
                },
                "2A-2B-Left": {
                    "TimeDomainData": (
                        4.8 * np.sin(2.0 * np.pi * 20.0 * t_mcr)
                    ).tolist(),
                    "SampleRateInHz": fs,
                },
                "2A-2C-Left": {
                    "TimeDomainData": (
                        1.2 * np.sin(2.0 * np.pi * 20.0 * t_mcr)
                    ).tolist(),
                    "SampleRateInHz": fs,
                },
                "2B-2C-Left": {
                    "TimeDomainData": (
                        4.4 * np.sin(2.0 * np.pi * 20.0 * t_mcr)
                    ).tolist(),
                    "SampleRateInHz": fs,
                },
            }
        ]
        orig_mcr = DataProcessor.prepare_monopolar_review_ranking

        def _oracle_m9() -> None:
            res = DataProcessor.prepare_monopolar_review_ranking(
                td_asym,
                params={
                    "method": "behnke",
                    "feature_mode": "raw_beta",
                    "lead_model_overrides": {"Left": "B33005"},
                },
            )
            hemi = res["hemispheres"]["Left"]
            scores = hemi["methods"]["behnke"]["raw_scores"]
            seg_deg = {
                "1A": 0.0,
                "1B": 120.0,
                "1C": 240.0,
                "2A": 0.0,
                "2B": 120.0,
                "2C": 240.0,
            }
            w_sum = sum(max(0.0, float(scores[c])) for c in seg_deg)
            v_xy = (
                sum(
                    max(0.0, float(scores[c])) * np.exp(1j * np.deg2rad(deg))
                    for c, deg in seg_deg.items()
                )
                / w_sum
            )
            exp_theta = float(np.rad2deg(np.angle(v_xy)) % 360.0)
            self.assertAlmostEqual(
                float(hemi["theta_cog_deg"]), exp_theta, places=4
            )
            self.assertIn(
                "Segment B (120° Posterolateral)",
                str(hemi["steering_recommendation"]),
            )

        @contextmanager
        def _mut_m9():
            def _rotated_mcr(*args, **kwargs):
                out = copy.deepcopy(orig_mcr(*args, **kwargs))
                h_left = out["hemispheres"]["Left"]
                rot_th = (float(h_left["theta_cog_deg"]) + 120.0) % 360.0
                h_left["theta_cog_deg"] = rot_th
                h_left["steering_recommendation"] = str(
                    h_left["steering_recommendation"]
                ).replace(
                    "Segment B (120° Posterolateral)",
                    "Segment C (240° Posteromedial)",
                )
                return out

            with patch.object(
                DataProcessor,
                "prepare_monopolar_review_ranking",
                side_effect=_rotated_mcr,
            ):
                yield

        self._assert_mutant_killed(
            "M9_mcr_directional_cog_rotation", _mut_m9, _oracle_m9
        )

        # --- M10: Zeroed `y`-arrays in BrainSense LFP & Dose-Response ---
        zero_trace_bug = {"active": False}

        def _oracle_m10() -> None:
            captured_figs: list[go.Figure] = []
            orig_pchart = st.plotly_chart

            def _spy_pchart(fig, *args, **kwargs):
                if isinstance(fig, go.Figure):
                    if zero_trace_bug["active"]:
                        fig = copy.deepcopy(fig)
                        for tr_o in fig.data:
                            if getattr(tr_o, "y", None) is not None:
                                tr_o.y = [0.0 for _ in tr_o.y]
                    captured_figs.append(fig)
                return orig_pchart(fig, *args, **kwargs)

            def _lfp_dr_app() -> None:
                from view import DataView as _DV

                vw = _DV()
                vw.display_brainsense_lfp(
                    [
                        {
                            "key": "Rec_Oracle",
                            "SampleRateInHz": 2.0,
                            "Left_LFP": [120.0] * 12 + [55.0] * 12,
                            "Left_mA": [1.0] * 12 + [2.0] * 12,
                            "Right_LFP": [],
                            "Right_mA": [],
                        }
                    ]
                )
                vw._render_streaming_dose_response_card(
                    {
                        "has_titration": True,
                        "steps": [
                            {
                                "ma_level": 1.0,
                                "mean_lfp": 120.0,
                                "sem_lfp": 2.0,
                                "suppression_pct": 0.0,
                                "median_lfp": 120.0,
                                "q25_lfp": 115.0,
                                "q75_lfp": 125.0,
                                "pct_change_vs_min_ma": 0.0,
                                "duration_s": 6.0,
                                "n_samples": 12,
                            },
                            {
                                "ma_level": 2.0,
                                "mean_lfp": 55.0,
                                "sem_lfp": 1.5,
                                "suppression_pct": 54.17,
                                "median_lfp": 55.0,
                                "q25_lfp": 52.0,
                                "q75_lfp": 58.0,
                                "pct_change_vs_min_ma": -54.17,
                                "duration_s": 6.0,
                                "n_samples": 12,
                            },
                        ],
                        "baseline_ma": 1.0,
                        "baseline_lfp": 120.0,
                        "peak_suppression_pct": 54.17,
                        "peak_ma": 2.0,
                        "peak_lfp": 55.0,
                        "max_tested_ma": 2.0,
                        "max_tested_lfp": 55.0,
                        "i_min_ma": 1.0,
                        "i_max_ma": 2.0,
                        "titration_direction": "step_up",
                        "fs_lfp": 2.0,
                        "suggested_upper_threshold": 100.0,
                        "suggested_lower_threshold": 65.0,
                    },
                    hemi_label="Left",
                    key_prefix="m10_dr",
                )

            with patch.object(st, "plotly_chart", side_effect=_spy_pchart):
                at = AppTest.from_function(_lfp_dr_app).run(timeout=30)
            self.assertEqual(len(at.exception), 0)
            self.assertGreaterEqual(len(captured_figs), 2)
            y_lfp = [
                [float(v) for v in tr_o.y if v is not None]
                for tr_o in captured_figs[0].data
                if getattr(tr_o, "y", None) is not None
            ]
            self.assertTrue(
                any(
                    len(arr) == 24
                    and np.allclose(arr, [120.0] * 12 + [55.0] * 12)
                    for arr in y_lfp
                )
            )
            y_dr = [
                [float(v) for v in tr_o.y if v is not None]
                for fg in captured_figs[1:]
                for tr_o in fg.data
                if getattr(tr_o, "y", None) is not None
            ]
            self.assertTrue(
                any(
                    len(arr) == 2 and np.allclose(arr, [120.0, 55.0])
                    for arr in y_dr
                )
            )

        @contextmanager
        def _mut_m10():
            zero_trace_bug["active"] = True
            try:
                yield
            finally:
                zero_trace_bug["active"] = False

        self._assert_mutant_killed(
            "M10_zeroed_lfp_and_dose_response_traces", _mut_m10, _oracle_m10
        )

    def test_real_production_source_site_mutations_are_executed_and_killed(
        self,
    ) -> None:
        """Compile real single-site production source mutants with hit counts."""
        import inspect
        import textwrap
        from core import diagnostics as diag_mod
        from core import report_exporter as exporter_mod
        from dsp import device_lead as dl_dsp_mod
        from dsp import fooof_analyzer as fa_dsp_mod
        from dsp import monopolar_review as mcr_dsp_mod
        from dsp import pac_cfc as pac_dsp_mod
        from dsp import timeline as tl_dsp_mod
        import model as model_mod
        from views import fooof_bursts_view as fb_view_mod
        from views import streaming_view as st_view_mod

        def _clear_all_runtime_caches() -> None:
            DataProcessor.clear_dsp_caches()
            model_mod._cached_parse_json_bytes.clear()

        def _evaluate_source_site_mutant(
            mutant_id: str,
            owner: object,
            attr_name: str,
            mod_globals: dict[str, Any],
            target_snippet: str,
            control_expr_snippet: str,
            mutated_expr_snippet: str,
            oracle_fn,
        ) -> dict[str, Any]:
            raw_desc = inspect.getattr_static(owner, attr_name)
            is_clsmethod = isinstance(raw_desc, classmethod)
            is_statmethod = isinstance(raw_desc, staticmethod)
            fn_obj = (
                raw_desc.__func__
                if isinstance(raw_desc, (classmethod, staticmethod))
                else raw_desc
            )
            src_dedented = textwrap.dedent(inspect.getsource(fn_obj))
            # Strip leading decorators (`@classmethod` / `@staticmethod`) so
            # exec produces the raw function object before re-wrapping.
            src_lines = src_dedented.splitlines()
            while src_lines and src_lines[0].lstrip().startswith("@"):
                src_lines.pop(0)
            clean_src = "\n".join(src_lines) + "\n"
            occ = clean_src.count(target_snippet)
            self.assertEqual(
                occ,
                1,
                msg=(
                    f"{mutant_id}: expected exactly 1 site matching "
                    f"{target_snippet!r} in {attr_name}, found {occ}"
                ),
            )

            def _run_variant(replacement_snippet: str) -> tuple[str, int]:
                hit_box = {"n": 0}

                def _hit(val):
                    hit_box["n"] += 1
                    return val

                variant_src = clean_src.replace(
                    target_snippet, replacement_snippet, 1
                )
                exec_ns: dict[str, Any] = dict(mod_globals)
                exec_ns["__mut_hit__"] = _hit
                local_ns: dict[str, Any] = {}
                code_obj = compile(
                    variant_src,
                    f"<mutant:{mutant_id}:{attr_name}>",
                    "exec",
                )
                exec(code_obj, exec_ns, local_ns)  # noqa: S102
                compiled_fn = local_ns[fn_obj.__name__]
                bound_attr: Any = compiled_fn
                if is_clsmethod:
                    bound_attr = classmethod(compiled_fn)
                elif is_statmethod:
                    bound_attr = staticmethod(compiled_fn)

                _clear_all_runtime_caches()
                with patch.object(owner, attr_name, bound_attr):
                    try:
                        oracle_fn()
                    except AssertionError:
                        status = "killed" if hit_box["n"] > 0 else "not_reached"
                    else:
                        status = "passed" if hit_box["n"] > 0 else "not_reached"
                _clear_all_runtime_caches()
                return status, int(hit_box["n"])

            ctrl_status, ctrl_hits = _run_variant(control_expr_snippet)
            self.assertEqual(
                ctrl_status,
                "passed",
                msg=f"{mutant_id}: unchanged control failed ({ctrl_status})",
            )
            self.assertGreater(
                ctrl_hits,
                0,
                msg=f"{mutant_id}: unchanged control did not reach target site",
            )

            mut_raw_status, mut_hits = _run_variant(mutated_expr_snippet)
            mut_status = (
                "survived" if mut_raw_status == "passed" else mut_raw_status
            )
            self.assertGreater(
                mut_hits,
                0,
                msg=f"{mutant_id}: mutated production site was not_reached!",
            )
            self.assertEqual(
                mut_status,
                "killed",
                msg=(
                    f"{mutant_id}: real source mutant {mut_status} "
                    f"(hits={mut_hits})"
                ),
            )
            return {
                "id": mutant_id,
                "control_hits": ctrl_hits,
                "mutant_hits": mut_hits,
                "status": mut_status,
            }

        results_ledger: list[dict[str, Any]] = []

        # SM1: dsp/timeline.py — `arr > up_v` -> `arr >= up_v`
        eps_series = _build_timeline_residency_series(
            [99.9999, 100.0, 100.0001, 199.9999, 200.0, 200.0001],
            upper_thr=200.0,
            lower_thr=100.0,
        )

        def _sm1_oracle() -> None:
            res = TimelineProcessor.compute_threshold_zone_residency(
                eps_series,
                custom_thresholds={"Left": {"upper": 200.0, "lower": 100.0}},
            )
            d_24 = res["hemispheres"]["Left"]["all_24h"]
            self.assertAlmostEqual(d_24["pct_above"], 100.0 / 6.0, places=3)
            self.assertAlmostEqual(d_24["pct_between"], 400.0 / 6.0, places=3)

        results_ledger.append(
            _evaluate_source_site_mutant(
                "SM1_timeline_upper_gt_to_gte",
                TimelineProcessor,
                "compute_threshold_zone_residency",
                tl_dsp_mod.__dict__,
                "n_abv = int(np.sum(arr > up_v))",
                "n_abv = __mut_hit__(int(np.sum(arr > up_v)))",
                "n_abv = __mut_hit__(int(np.sum(arr >= up_v)))",
                _sm1_oracle,
            )
        )

        # SM2: dsp/monopolar_review.py — `theta_cog_deg` +120° circular shift
        fs_mcr = 250.0
        t_mcr = np.arange(0.0, 5.0, 1.0 / fs_mcr)
        rng_mcr = np.random.default_rng(77)
        s20 = np.sin(2.0 * np.pi * 20.0 * t_mcr)
        rec_mcr: dict[str, Any] = {"key": "2025-07-15|Survey"}
        for ch_k, w_a in (
            ("1A-2A-Left", 4.4),
            ("1C-2C-Left", 4.0),
            ("1A-1C-Left", 4.2),
            ("2A-2C-Left", 4.9),
            ("1A-1B-Left", 1.0),
            ("1B-1C-Left", 1.0),
            ("2A-2B-Left", 1.1),
            ("2B-2C-Left", 1.0),
            ("1B-2B-Left", 0.3),
            ("0-1-Left", 1.2),
            ("1-2-Left", 2.5),
            ("2-3-Left", 3.4),
            ("9A-10A-Right", 4.5),
            ("9C-10C-Right", 4.2),
            ("9A-9C-Right", 4.3),
            ("10A-10C-Right", 3.1),
            ("9A-9B-Right", 0.9),
            ("9B-9C-Right", 0.9),
            ("10A-10B-Right", 0.8),
            ("10B-10C-Right", 0.8),
            ("9B-10B-Right", 0.3),
            ("8-9-Right", 3.1),
            ("9-10-Right", 2.4),
            ("10-11-Right", 1.0),
        ):
            rec_mcr[ch_k] = {
                "TimeDomainData": w_a * s20
                + 0.1 * rng_mcr.standard_normal(t_mcr.size),
                "SampleRateInHz": fs_mcr,
            }

        def _sm2_oracle() -> None:
            out_m = DataProcessor.prepare_monopolar_review_ranking(
                [rec_mcr],
                params={
                    "method": "strelow",
                    "feature_mode": "raw_beta",
                    "lead_model_overrides": {
                        "Left": "B33005",
                        "Right": "B33005",
                    },
                },
            )
            for side, exp_l in (("Left", "2"), ("Right", "1")):
                h_d = out_m["hemispheres"][side]
                self.assertGreaterEqual(h_d["theta_cog_deg"], 270.0)
                self.assertLessEqual(h_d["theta_cog_deg"], 345.0)
                sp_d = h_d["fractional_split"]["segment_splits"]
                self.assertEqual(set(sp_d.keys()), {f"{exp_l}A", f"{exp_l}C"})

        results_ledger.append(
            _evaluate_source_site_mutant(
                "SM2_mcr_theta_cog_plus_120deg",
                mcr_dsp_mod.MonopolarReviewProcessor,
                "prepare_monopolar_review_ranking",
                mcr_dsp_mod.__dict__,
                "np.rad2deg(np.angle(vec_xy)) % 360.0",
                "__mut_hit__(np.rad2deg(np.angle(vec_xy)) % 360.0)",
                "__mut_hit__((np.rad2deg(np.angle(vec_xy)) + 120.0) % 360.0)",
                _sm2_oracle,
            )
        )

        # SM3: views/streaming_view.py — `display_brainsense_lfp` zeroed y-trace
        def _sm3_oracle() -> None:
            figs_lfp: list[go.Figure] = []
            vw = DataView()
            with patch.object(
                st,
                "plotly_chart",
                side_effect=lambda f, *a, **k: figs_lfp.append(f),
            ):
                vw.display_brainsense_lfp(
                    [
                        {
                            "key": "Rec_SM3",
                            "SampleRateInHz": 2.0,
                            "Left_LFP": [120.0, 120.0, 55.0, 55.0],
                            "Left_mA": [1.0, 1.0, 2.0, 2.0],
                            "Right_LFP": [],
                            "Right_mA": [],
                        }
                    ],
                    use_subplots=True,
                )
            self.assertGreaterEqual(len(figs_lfp), 1)
            tr_l = next(
                tr_o
                for tr_o in figs_lfp[0].data
                if "Rec_SM3 | Left LFP" in str(getattr(tr_o, "name", ""))
            )
            self.assertTrue(
                np.allclose(
                    [float(v) for v in tr_l.y], [120.0, 120.0, 55.0, 55.0]
                )
            )

        sm3_target = (
            "# Left LFP (row 1)\n"
            "            fig.add_trace(\n"
            "                go.Scatter(\n"
            "                    x=ticks,\n"
            '                    y=record["Left_LFP"],'
        )
        sm3_ctrl = sm3_target.replace(
            'y=record["Left_LFP"],', 'y=__mut_hit__(record["Left_LFP"]),'
        )
        sm3_mut = sm3_target.replace(
            'y=record["Left_LFP"],',
            'y=__mut_hit__([0.0] * len(record["Left_LFP"])),',
        )
        results_ledger.append(
            _evaluate_source_site_mutant(
                "SM3_streaming_lfp_trace_zeroed",
                st_view_mod.StreamingViewMixin,
                "display_brainsense_lfp",
                st_view_mod.__dict__,
                sm3_target,
                sm3_ctrl,
                sm3_mut,
                _sm3_oracle,
            )
        )

        # SM4: views/streaming_view.py — dose-response `lfp_y` zeroed
        def _sm4_oracle() -> None:
            figs_dr: list[go.Figure] = []
            vw = DataView()
            with patch.object(
                st,
                "plotly_chart",
                side_effect=lambda f, *a, **k: figs_dr.append(f),
            ):
                vw._render_streaming_dose_response_card(
                    {
                        "has_titration": True,
                        "steps": [
                            {
                                "ma_level": 1.0,
                                "mean_lfp": 120.0,
                                "sem_lfp": 2.0,
                                "suppression_pct": 0.0,
                                "median_lfp": 120.0,
                                "q25_lfp": 115.0,
                                "q75_lfp": 125.0,
                                "pct_change_vs_min_ma": 0.0,
                                "duration_s": 6.0,
                                "n_samples": 12,
                            },
                            {
                                "ma_level": 2.0,
                                "mean_lfp": 55.0,
                                "sem_lfp": 1.5,
                                "suppression_pct": 54.17,
                                "median_lfp": 55.0,
                                "q25_lfp": 52.0,
                                "q75_lfp": 58.0,
                                "pct_change_vs_min_ma": -54.17,
                                "duration_s": 6.0,
                                "n_samples": 12,
                            },
                        ],
                        "baseline_ma": 1.0,
                        "baseline_lfp": 120.0,
                        "peak_suppression_pct": 54.17,
                        "peak_ma": 2.0,
                        "peak_lfp": 55.0,
                        "max_tested_ma": 2.0,
                        "max_tested_lfp": 55.0,
                        "i_min_ma": 1.0,
                        "i_max_ma": 2.0,
                        "titration_direction": "step_up",
                        "fs_lfp": 2.0,
                        "suggested_upper_threshold": 100.0,
                        "suggested_lower_threshold": 65.0,
                    },
                    hemi_label="Left",
                    key_prefix="sm4_dr",
                )
            self.assertGreaterEqual(len(figs_dr), 1)
            all_y = [
                [float(v) for v in tr_o.y if v is not None]
                for fg in figs_dr
                for tr_o in fg.data
                if getattr(tr_o, "y", None) is not None
            ]
            self.assertTrue(
                any(
                    len(arr) == 2 and np.allclose(arr, [120.0, 55.0])
                    for arr in all_y
                )
            )

        results_ledger.append(
            _evaluate_source_site_mutant(
                "SM4_dose_response_lfp_y_zeroed",
                st_view_mod.StreamingViewMixin,
                "_render_streaming_dose_response_card",
                st_view_mod.__dict__,
                'lfp_y = [float(s["mean_lfp"]) for s in cur_steps]',
                'lfp_y = __mut_hit__([float(s["mean_lfp"]) for s in cur_steps])',
                "lfp_y = __mut_hit__([0.0 for s in cur_steps])",
                _sm4_oracle,
            )
        )

        # SM5: core/diagnostics.py — reporter note non-ASCII CJK allowlist gate
        def _sm5_oracle() -> None:
            dm_phi = DataModel()
            dm_phi.load_and_process_data(
                json.dumps(
                    {
                        "PatientInformation": {
                            "Final": {
                                "ClinicianNotes": "患者王小明接受脑深部电刺激治疗"
                            }
                        }
                    }
                ).encode("utf-8"),
                file_name="sm5.json",
            )
            rep_phi = diag_mod.build_zero_phi_crash_report(
                RuntimeError("Spectrogram crash"),
                panel="Spectrogram",
                model=dm_phi,
            )
            scrubbed = diag_mod.scrub_report_user_note(rep_phi, "王小明")
            self.assertNotIn("王小明", scrubbed)

        results_ledger.append(
            _evaluate_source_site_mutant(
                "SM5_diagnostics_cjk_note_bypass",
                diag_mod,
                "_constrain_reporter_note_vocabulary",
                diag_mod.__dict__,
                'if _has_non_ascii_identifier_char(tok):\n            return "<REDACTED_PHI>"',
                'if _has_non_ascii_identifier_char(tok):\n            return __mut_hit__("<REDACTED_PHI>")',
                "if _has_non_ascii_identifier_char(tok):\n            return __mut_hit__(tok)",
                _sm5_oracle,
            )
        )

        # SM6: core/report_exporter.py — `EventLogs` date-scope pruning bypass
        def _sm6_oracle() -> None:
            raw_ds = {
                "DiagnosticData": {
                    "LFPTrendLogs": {
                        "HemisphereLocationDef.Left": {
                            "2025-03-01T00:00:00Z": [
                                {
                                    "DateTime": "2025-03-01T08:00:00Z",
                                    "LFP": 120.0,
                                }
                            ],
                            "2025-03-02T00:00:00Z": [
                                {
                                    "DateTime": "2025-03-02T08:00:00Z",
                                    "LFP": 135.0,
                                }
                            ],
                        }
                    },
                    "EventLogs": [
                        {"DateTime": "2025-03-01T09:00:00Z", "Event": "Keep"},
                        {"DateTime": "2025-03-02T09:00:00Z", "Event": "Drop"},
                    ],
                }
            }
            pruned_ds = (
                exporter_mod.ClinicalReportExporter.build_pruned_dataset(
                    raw_ds,
                    export_context={
                        "selected_data": ["LFP Timeline"],
                        "lfp_timeline": {"selected_dates": ["2025-03-01"]},
                    },
                    fields_to_check={},
                )
            )
            kept_ev = pruned_ds["DiagnosticData"].get("EventLogs", [])
            self.assertEqual(len(kept_ev), 1)
            self.assertEqual(kept_ev[0]["Event"], "Keep")

        results_ledger.append(
            _evaluate_source_site_mutant(
                "SM6_exporter_eventlogs_date_filter_bypass",
                exporter_mod.ClinicalReportExporter,
                "build_pruned_dataset",
                exporter_mod.__dict__,
                "if sel_date_prefixes:\n                kept_elogs = [",
                "if __mut_hit__(bool(sel_date_prefixes)):\n                kept_elogs = [",
                "if __mut_hit__(False):\n                kept_elogs = [",
                _sm6_oracle,
            )
        )

        # SM7: model.py — `ns_prefix = f"src{idx_src}:"` session ID collision
        def _make_visit_doc(
            dt_str: str, pkt_dt: str, stim_status: str, rate_hz: int, seed: int
        ) -> dict:
            doc = _build_minimal_percept_session(
                session_date=dt_str,
                td_first_packet=pkt_dt,
                seed=seed,
            )
            doc["Stimulation"] = {
                "InitialStimStatus": stim_status,
                "FinalStimStatus": stim_status,
            }
            doc["Groups"] = {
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
            }
            return doc

        def _sm7_oracle() -> None:
            v1 = _make_visit_doc(
                "2025-01-10T09:00:00Z",
                "2025-01-10T09:05:00.000Z",
                "StimStatusDef.OFF",
                130,
                91,
            )
            v2 = _make_visit_doc(
                "2025-02-10T09:00:00Z",
                "2025-02-10T09:05:00.000Z",
                "StimStatusDef.ON",
                145,
                92,
            )
            v3 = _make_visit_doc(
                "2025-04-10T09:00:00Z",
                "2025-04-10T09:05:00.000Z",
                "StimStatusDef.ON",
                180,
                93,
            )
            v4 = _make_visit_doc(
                "2025-05-10T09:00:00Z",
                "2025-05-10T09:05:00.000Z",
                "StimStatusDef.ON",
                180,
                94,
            )
            dm_pair1 = DataModel()
            merged_1 = dm_pair1._merge_json_list(
                [v1, v2], file_names=["Report.json", "Report.json"]
            )
            dm_pair2 = DataModel()
            merged_2 = dm_pair2._merge_json_list(
                [v3, v4], file_names=["Report.json", "Report.json"]
            )
            dm_remerge = DataModel()
            dm_remerge._json_data = dm_remerge._merge_json_list(
                [merged_1, merged_2],
                file_names=["MergedA.json", "MergedB.json"],
            )
            df_td = dm_remerge.get_brainsense_timedomain_records()
            by_dt = dict(zip(df_td["Date Time"], df_td["DBS Settings"]))
            self.assertEqual(
                by_dt["2025-01-10T09:05:00.000Z"], "DBS-OFF / 0 mA"
            )
            self.assertEqual(by_dt["2025-04-10T09:05:00.000Z"], "180 Hz DBS")

        results_ledger.append(
            _evaluate_source_site_mutant(
                "SM7_model_merge_ns_prefix_omitted",
                model_mod.DataModel,
                "_merge_json_list",
                model_mod.__dict__,
                'ns_prefix = f"src{idx_src}:"',
                'ns_prefix = __mut_hit__(f"src{idx_src}:")',
                'ns_prefix = __mut_hit__("")',
                _sm7_oracle,
            )
        )

        # SM8: views/fooof_bursts_view.py — `round_decimals=None` -> `3`
        def _sm8_oracle() -> None:
            t_in = np.linspace(0.0, 20.0, 5000, dtype=np.float64)
            env_in = 1.8e-4 + 1.2e-4 * np.sin(2.0 * np.pi * 0.5 * t_in)
            _, env_out = fb_view_mod.FooofBurstsView._decimate_envelope_minmax(
                t_in, env_in, max_points=400
            )
            self.assertGreater(float(np.nanmax(env_out)), 2.5e-4)
            self.assertGreater(float(np.nanstd(env_out)), 5.0e-5)

        results_ledger.append(
            _evaluate_source_site_mutant(
                "SM8_burst_envelope_decimate_round_3",
                fb_view_mod.FooofBurstsView,
                "_decimate_envelope_minmax",
                fb_view_mod.__dict__,
                "round_decimals=None",
                "round_decimals=__mut_hit__(None)",
                "round_decimals=__mut_hit__(3)",
                _sm8_oracle,
            )
        )

        # SM9: dsp/monopolar_review.py — Behnke Euclidean `denom = 1.0` -> `w_tot`
        def _sm9_oracle() -> None:
            t_sm9 = np.arange(1000, dtype=np.float64) / 250.0
            sig_sm9 = (4.0 * np.sin(2.0 * np.pi * 20.0 * t_sm9)).tolist()
            sig_hi = (4.2 * np.sin(2.0 * np.pi * 20.0 * t_sm9)).tolist()
            row_sm9: dict[str, Any] = {"key": "2025-06-01T15:00:00Z"}
            for p_sm9 in (
                "0-1",
                "1-2",
                "2-3",
                "1A-1B",
                "1A-1C",
                "1B-1C",
                "2A-2B",
                "2A-2C",
                "2B-2C",
                "1A-2A",
                "1B-2B",
                "1C-2C",
            ):
                row_sm9[f"{p_sm9}-Left"] = {
                    "TimeDomainData": (
                        sig_hi if p_sm9 in ("1A-1B", "1B-1C") else sig_sm9
                    ),
                    "SampleRateInHz": 250.0,
                }
            out_sm9 = DataProcessor.prepare_monopolar_review_ranking(
                [row_sm9],
                params={
                    "method": "behnke_8contact",
                    "feature_mode": "raw_beta",
                    "extended_8contact": True,
                    "lead_model_overrides": {"Left": "B33005"},
                },
            )
            h_sm9 = out_sm9["hemispheres"]["Left"]
            self.assertEqual(h_sm9["top1_contact"], "1B")
            sc_sm9 = h_sm9["methods"]["behnke_8contact"]["raw_scores"]
            self.assertGreater(float(sc_sm9["1B"]), 2.0 * float(sc_sm9["0"]))

        results_ledger.append(
            _evaluate_source_site_mutant(
                "SM9_mcr_behnke_normalized_denom",
                mcr_dsp_mod.MonopolarReviewProcessor,
                "compute_behnke_directional_estimates",
                mcr_dsp_mod.__dict__,
                "raw_scores[cid] = float(sum(c_c.values()))",
                "raw_scores[cid] = __mut_hit__(float(sum(c_c.values())))",
                "raw_scores[cid] = __mut_hit__(float(sum(c_c.values()) / sum(w_c.values())))",
                _sm9_oracle,
            )
        )

        # 10. MCR Behnke 8-contact full 12-pair symmetric accumulation (`dsp/monopolar_review.py`)
        def _sm10_oracle() -> None:
            vals_sm10 = {
                "1A1B": 12.0,
                "1A1C": 8.0,
                "1B1C": 4.0,
                "2A2B": 30.0,
                "2A2C": 18.0,
                "2B2C": 6.0,
                "1A2A": 25.0,
                "1B2B": 9.0,
                "1C2C": 3.0,
                "01": 200.0,
                "12": 20.0,
                "23": 5.0,
            }
            out_sm10 = DataProcessor.compute_behnke_directional_estimates(
                vals_sm10, "B33005", extended_8contact=True
            )
            self.assertEqual(out_sm10["unique_top_contact"], "1A")
            self.assertEqual(len(out_sm10["weights"]["1A"]), 12)
            self.assertGreater(
                float(out_sm10["raw_scores"]["1A"]),
                float(out_sm10["raw_scores"]["0"]),
            )

        results_ledger.append(
            _evaluate_source_site_mutant(
                "SM10_mcr_behnke_8contact_seg_ring_drop",
                mcr_dsp_mod.MonopolarReviewProcessor,
                "compute_behnke_directional_estimates",
                mcr_dsp_mod.__dict__,
                "        for pk in req_pairs:",
                "        for pk in __mut_hit__(req_pairs):",
                "        for pk in __mut_hit__(MCR_DIR_9SEG_PAIRS if len(cid) == 2 else req_pairs):",
                _sm10_oracle,
            )
        )

        # 11. MCR per-window FOOOF periodic spectrum extraction (`dsp/monopolar_review.py`)
        def _sm11_oracle() -> None:
            ep_a = np.array(
                [
                    [1.18, 1.39, 2.80, 7.53],
                    [2.36, 1.34, 10.67, 9.01],
                    [8.46, 8.95, 10.42, 2.41],
                ]
            )
            ep_b = np.array(
                [
                    [0.59, 7.50, 0.99, 1.93],
                    [0.64, 0.32, 3.17, 0.34],
                    [1.60, 3.29, 2.07, 3.57],
                ]
            )
            t_4s = np.arange(1000, dtype=np.float64) / 250.0
            bg_4s = sum(
                (6.0 / f_k) * np.sin(2.0 * np.pi * f_k * t_4s + 0.13 * f_k)
                for f_k in range(2, 62)
            )
            tone_4s = np.sin(2.0 * np.pi * 20.0 * t_4s)
            pot_w = {
                i_c: np.concatenate(
                    [
                        ep_a[w_i, i_c] * tone_4s + ep_b[w_i, i_c] * bg_4s
                        for w_i in range(3)
                    ]
                )
                for i_c in range(4)
            }
            rec_sm11: dict[str, Any] = {"key": "2026-06-01T10:00:00Z"}
            for i_c in range(4):
                for j_c in range(i_c + 1, 4):
                    rec_sm11[f"{i_c}-{j_c}-Left"] = {
                        "TimeDomainData": (pot_w[i_c] - pot_w[j_c]).tolist(),
                        "SampleRateInHz": 250.0,
                        "FirstPacketDateTime": "2026-06-01T10:00:00Z",
                    }
            st_sm11 = DataProcessor.prepare_monopolar_review_ranking(
                [rec_sm11],
                params={
                    "feature_mode": "fooof_periodic_13_30",
                    "method": "strelow_ring",
                    "window_sec": 4.0,
                    "step_sec": 4.0,
                    "lead_model_overrides": {"Left": "3389"},
                },
            )["hemispheres"]["Left"]["stability"]
            self.assertEqual(st_sm11["valid_windows"], 3)
            self.assertAlmostEqual(
                float(st_sm11["top1_stability_pct"]), 200.0 / 3.0, places=4
            )

        results_ledger.append(
            _evaluate_source_site_mutant(
                "SM11_mcr_window_periodic_global_ratio_reuse",
                mcr_dsp_mod.MonopolarReviewProcessor,
                "prepare_monopolar_review_ranking",
                mcr_dsp_mod.__dict__,
                "float(np.mean(w_per_sp[w_bm]))",
                "__mut_hit__(float(np.mean(w_per_sp[w_bm])))",
                "__mut_hit__(fooof_periodic_beta_lin * (w_raw_b / max(raw_beta_lin, 1e-12)))",
                _sm11_oracle,
            )
        )

        # 12. MCR comparison-mode dissenting-method borrowing guard (`dsp/monopolar_review.py`)
        def _sm12_oracle() -> None:
            t_sm12 = np.arange(2000, dtype=np.float64) / 250.0
            bw_sm12 = 6.0 * np.sin(2.0 * np.pi * 20.0 * t_sm12) + sum(
                (1.2 / float(f_k))
                * np.sin(2.0 * np.pi * float(f_k) * t_sm12 + 0.13 * float(f_k))
                for f_k in range(2, 62)
            )
            p_sm12 = {
                "0": -0.46 * bw_sm12,
                "1A": -3.97 * bw_sm12,
                "1B": -0.31 * bw_sm12,
                "1C": -9.45 * bw_sm12,
                "2A": 2.93 * bw_sm12,
                "2B": -6.22 * bw_sm12,
                "2C": 6.11 * bw_sm12,
                "3": 19.17 * bw_sm12,
            }
            p_sm12["1"] = (p_sm12["1A"] + p_sm12["1B"] + p_sm12["1C"]) / 3.0
            p_sm12["2"] = (p_sm12["2A"] + p_sm12["2B"] + p_sm12["2C"]) / 3.0
            rec_sm12: dict[str, Any] = {"key": "2026-06-01T10:00:00Z"}
            for disp_p, c_a, c_b in (
                ("0-2", "0", "2"),
                ("1-3", "1", "3"),
                ("1A-1B", "1A", "1B"),
                ("1A-1C", "1A", "1C"),
                ("1B-1C", "1B", "1C"),
                ("2A-2B", "2A", "2B"),
                ("2A-2C", "2A", "2C"),
                ("2B-2C", "2B", "2C"),
                ("1A-2A", "1A", "2A"),
                ("1B-2B", "1B", "2B"),
                ("1C-2C", "1C", "2C"),
            ):
                rec_sm12[f"{disp_p}-Left"] = {
                    "TimeDomainData": (p_sm12[c_a] - p_sm12[c_b]).tolist(),
                    "SampleRateInHz": 250.0,
                    "FirstPacketDateTime": "2026-06-01T10:00:00Z",
                }
            h_sm12 = DataProcessor.prepare_monopolar_review_ranking(
                [rec_sm12],
                params={
                    "feature_mode": "raw_beta",
                    "method": "comparison",
                    "lead_model_overrides": {"Left": "B33005"},
                },
            )["hemispheres"]["Left"]
            self.assertEqual(h_sm12["top1_contact"], "2C")
            self.assertEqual(h_sm12["top2_contact"], "2B")
            self.assertNotEqual(h_sm12["top2_contact"], h_sm12["top1_contact"])
            self.assertEqual(h_sm12["z_cog_source_method"], "strelow")
            self.assertIsNone(h_sm12["ranking_source_method"])
            self.assertTrue(
                all(
                    r["rank"] is None and r["rel_pct"] is None
                    for r in h_sm12["contact_rows"]
                )
            )

        results_ledger.append(
            _evaluate_source_site_mutant(
                "SM12_mcr_comparison_dissenting_behnke_borrow",
                mcr_dsp_mod.MonopolarReviewProcessor,
                "prepare_monopolar_review_ranking",
                mcr_dsp_mod.__dict__,
                "ranking_source_method = active_single_method",
                "ranking_source_method = __mut_hit__(active_single_method)",
                'ranking_source_method = __mut_hit__(active_single_method or ("behnke" if "behnke" in avail_ids else None)); top2_contact = next((c for c in contacts if (methods.get(ranking_source_method or "", {}).get("ranks") or {}).get(c) == 2), top2_contact)',
                _sm12_oracle,
            )
        )

        # 13. Beta burst rate per minute conversion (`dsp/fooof_analyzer.py`)
        t_sm13 = np.arange(2500, dtype=np.float64) / 250.0
        sig_sm13 = (
            0.3
            + 3.0 * np.exp(-(((t_sm13 - 3.0) / 0.35) ** 2))
            + 3.0 * np.exp(-(((t_sm13 - 7.0) / 0.35) ** 2))
        ) * np.sin(2.0 * np.pi * 20.0 * t_sm13)

        def _sm13_oracle() -> None:
            res_sm13 = fa_dsp_mod.quantify_beta_bursts_and_trends(
                sig_sm13, fs=250.0, manual_cf=20.0
            )
            self.assertGreater(int(res_sm13["n_bursts"]), 0)
            exp_rate_min = round(
                (float(res_sm13["n_bursts"]) / float(res_sm13["duration_sec"]))
                * 60.0,
                1,
            )
            self.assertAlmostEqual(
                float(res_sm13["burst_rate_per_min"]), exp_rate_min, places=4
            )
            self.assertAlmostEqual(
                float(res_sm13["burst_stats"]["burst_rate_per_min"]),
                exp_rate_min,
                places=4,
            )

        results_ledger.append(
            _evaluate_source_site_mutant(
                "SM13_burst_rate_per_min_factor_halved",
                fa_dsp_mod,
                "quantify_beta_bursts_and_trends",
                fa_dsp_mod.__dict__,
                "burst_rate_min = burst_rate_sec * 60.0",
                "burst_rate_min = __mut_hit__(burst_rate_sec * 60.0)",
                "burst_rate_min = __mut_hit__(burst_rate_sec * 30.0)",
                _sm13_oracle,
            )
        )

        # 14. Tort 2D PAC comodulogram cell-local probability normalization (`dsp/pac_cfc.py`)
        t_sm14 = np.arange(7500, dtype=np.float64) / 250.0
        sig_sm14 = (
            np.sin(2.0 * np.pi * 10.0 * t_sm14)
            + (0.3 + 0.24 * np.cos(2.0 * np.pi * 10.0 * t_sm14))
            * np.sin(2.0 * np.pi * 80.0 * t_sm14)
            + 10.0 * np.sin(2.0 * np.pi * 45.0 * t_sm14)
        )
        rec_sm14 = [
            {
                "key": "sm14_pac",
                "0-1-Left": {
                    "TimeDomainData": sig_sm14,
                    "SampleRateInHz": 250.0,
                },
            }
        ]

        def _sm14_oracle() -> None:
            r_1cell = DataProcessor.prepare_2d_pac_comodulogram(
                rec_sm14,
                phase_range=(10.0, 10.0),
                amp_range=(80.0, 80.0),
                amp_step=40.0,
                z_score_norm=False,
                smooth_sigma=0.0,
                n_surrogates=0,
            )["individual"][0]
            r_2cell = DataProcessor.prepare_2d_pac_comodulogram(
                rec_sm14,
                phase_range=(10.0, 10.0),
                amp_range=(40.0, 80.0),
                amp_step=40.0,
                z_score_norm=False,
                smooth_sigma=0.0,
                n_surrogates=0,
            )["individual"][0]
            mi_1 = float(r_1cell["pac_matrix"][-1, 0])
            mi_2 = float(r_2cell["pac_matrix"][-1, 0])
            self.assertGreater(mi_1, 0.01)
            self.assertAlmostEqual(mi_1, mi_2, places=10)

        results_ledger.append(
            _evaluate_source_site_mutant(
                "SM14_pac_2d_cross_cell_baseline_bleed",
                pac_dsp_mod.PacCfcProcessor,
                "_compute_2d_pac_matrix",
                pac_dsp_mod.__dict__,
                "bin_means / np.maximum(sums, 1e-12),",
                "__mut_hit__(bin_means / np.maximum(sums, 1e-12)),",
                "__mut_hit__((np.maximum(np.mean(bin_means, axis=0, keepdims=True), 0.85 * float(np.max(np.mean(bin_means, axis=0, keepdims=True)))) + (bin_means - np.mean(bin_means, axis=0, keepdims=True))) / np.maximum(np.sum(np.maximum(np.mean(bin_means, axis=0, keepdims=True), 0.85 * float(np.max(np.mean(bin_means, axis=0, keepdims=True)))) + (bin_means - np.mean(bin_means, axis=0, keepdims=True)), axis=0, keepdims=True), 1e-12)),",
                _sm14_oracle,
            )
        )

        # 15. Contact impedance short-circuit strict `< 250.0 Ω` boundary (`dsp/device_lead.py`)
        def _sm15_oracle() -> None:
            cls_fn = dl_dsp_mod.DeviceLeadProcessor._classify_ohm_zone
            self.assertEqual(cls_fn(249.999), "short")
            self.assertEqual(cls_fn(250.0), "nominal")
            self.assertEqual(cls_fn(3000.0), "nominal")
            self.assertEqual(cls_fn(3000.001), "elevated")
            self.assertEqual(cls_fn(4000.0), "elevated")
            self.assertEqual(cls_fn(4000.001), "high")

        results_ledger.append(
            _evaluate_source_site_mutant(
                "SM15_impedance_short_ohm_lt_to_lte",
                dl_dsp_mod.DeviceLeadProcessor,
                "_classify_ohm_zone",
                dl_dsp_mod.__dict__,
                "if val < short_ohm:",
                "if __mut_hit__(val < short_ohm):",
                "if __mut_hit__(val <= short_ohm):",
                _sm15_oracle,
            )
        )

        # 16. Array-valued Plotly marker size scaling (`core/plot_style.py`, FM010)
        from core import plot_style as ps_mod
        from dsp import fooof_bursts as fb_dsp_mod

        def _sm16_oracle() -> None:
            fig_m16 = go.Figure(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode="markers",
                    marker={"size": [4, 6]},
                )
            )
            ps_mod.apply_plot_style_to_figure(
                fig_m16, ps_mod.PlotStyleConfig(marker_scale=2.0)
            )
            self.assertEqual(list(fig_m16.data[0].marker.size), [8.0, 12.0])

        results_ledger.append(
            _evaluate_source_site_mutant(
                "SM16_plot_marker_array_scale_mul_to_div",
                ps_mod,
                "apply_plot_style_to_figure",
                ps_mod.__dict__,
                "round(max(1.5, v * style.marker_scale), 2)",
                "round(max(1.5, __mut_hit__(v * style.marker_scale)), 2)",
                "round(max(1.5, __mut_hit__(v / style.marker_scale)), 2)",
                _sm16_oracle,
            )
        )

        # 17. Warm-vs-cold beta burst cache parameter sensitivity (`dsp/fooof_bursts.py`, FM082)
        t_sm17 = np.arange(2500, dtype=np.float64) / 250.0
        sig_sm17 = (1.0 + 0.5 * np.sin(2.0 * np.pi * 0.7 * t_sm17)) * np.sin(
            2.0 * np.pi * 20.0 * t_sm17
        ) + 0.4 * np.sin(2.0 * np.pi * 25.0 * t_sm17)

        def _sm17_oracle() -> None:
            DataProcessor.clear_dsp_caches()
            a_b = DataProcessor._get_cached_beta_analysis(
                sig_sm17, 250.0, manual_cf=20.0
            )
            warm_b = DataProcessor._get_cached_beta_analysis(
                sig_sm17, 250.0, manual_cf=25.0
            )
            DataProcessor.clear_dsp_caches()
            cold_b = DataProcessor._get_cached_beta_analysis(
                sig_sm17, 250.0, manual_cf=25.0
            )
            self.assertTrue(
                a_b["success"] and warm_b["success"] and cold_b["success"]
            )
            np.testing.assert_array_equal(
                warm_b["beta_filtered"], cold_b["beta_filtered"]
            )
            self.assertEqual(warm_b["beta_peak"], cold_b["beta_peak"])
            self.assertNotEqual(a_b["beta_peak"], cold_b["beta_peak"])

        sm17_target = """    cache_key = (
        "burst_v4",
        sig_fp,
        tuple(f_range),
        round(float(percentile_threshold), 3),
        round(float(min_burst_ms), 3),
        round(float(window_sec), 3),
        round(float(step_sec), 3),
        round(float(manual_cf), 4) if manual_cf is not None else None,
        int(max_n_peaks),
        round(float(min_peak_height), 4),
        tuple(peak_width_limits),
        round(float(proximity_threshold), 4),
        str(aperiodic_mode),
        str(opt_model),
        round(float(ignore_line_hz), 2)
        if ignore_line_hz is not None
        else None,
        str(sort_peaks_by),
        int(selected_peak_idx) if selected_peak_idx is not None else None,
        tgt_band_key,
        str(burst_duration_mode),
        round(float(min_burst_cycles), 3),
        round(float(prolonged_burst_cycles), 3),
        round(float(prolonged_burst_ms), 3),
        seg_key,
        gap_key,
        bool(concatenate_across_gaps),
    )"""
        results_ledger.append(
            _evaluate_source_site_mutant(
                "SM17_burst_cache_key_parameter_omission",
                fb_dsp_mod.FooofBurstsProcessor,
                "_get_cached_beta_analysis",
                fb_dsp_mod.__dict__,
                sm17_target,
                sm17_target.replace(
                    "cache_key = (", "cache_key = __mut_hit__(("
                )
                + ")",
                '    cache_key = __mut_hit__(("burst_v4", sig_fp))',
                _sm17_oracle,
            )
        )

        # 18. Warm-vs-cold 2D PAC comodulogram grid parameter sensitivity (`dsp/pac_cfc.py`, FM083)
        t_sm18 = np.arange(2500, dtype=np.float64) / 250.0
        sig_sm18 = np.sin(2.0 * np.pi * 10.0 * t_sm18) + (
            1.0 + 0.6 * np.sin(2.0 * np.pi * 10.0 * t_sm18)
        ) * np.sin(2.0 * np.pi * 80.0 * t_sm18)
        rec_sm18 = [
            {
                "key": "2025-01-01",
                "0-2-Left": {
                    "data": sig_sm18,
                    "SampleRateInHz": 250,
                },
            }
        ]

        def _sm18_oracle() -> None:
            def _run_pac(step: int) -> dict[str, Any]:
                return DataProcessor.prepare_2d_pac_comodulogram(
                    rec_sm18,
                    phase_range=(8, 12),
                    amp_range=(70, 90),
                    phase_step=step,
                    amp_step=10,
                    z_score_norm=False,
                    smooth_sigma=0,
                )["individual"][0]

            DataProcessor.clear_dsp_caches()
            a_p = _run_pac(2)
            warm_p = _run_pac(1)
            DataProcessor.clear_dsp_caches()
            cold_p = _run_pac(1)
            self.assertEqual(len(cold_p["phase_grid"]), 5)
            self.assertEqual(len(a_p["phase_grid"]), 3)
            np.testing.assert_array_equal(
                warm_p["phase_grid"], cold_p["phase_grid"]
            )
            np.testing.assert_array_equal(
                warm_p["pac_matrix"], cold_p["pac_matrix"]
            )

        sm18_target = """            cache_key = (
                "pac2d_v5",
                cls._signal_cache_fingerprint(data, sample_rate),
                concat_across_gaps,
                seg_cache_sig,
                gap_cache_sig,
                method_norm,
                round(float(phase_range[0]), 4),
                round(float(phase_range[1]), 4),
                round(float(amp_range[0]), 4),
                round(float(amp_range[1]), 4),
                round(float(phase_step), 4),
                round(float(amp_step), 4),
                int(n_bins),
                bool(z_score_norm),
                int(n_surrogates) if z_score_norm else 0,
                round(float(smooth_sigma), 4),
                round(float(stim_hz), 3) if stim_hz is not None else None,
                round(float(stim_ma), 3) if stim_ma is not None else None,
            )"""
        results_ledger.append(
            _evaluate_source_site_mutant(
                "SM18_pac_2d_cache_key_grid_omission",
                pac_dsp_mod.PacCfcProcessor,
                "prepare_2d_pac_comodulogram",
                pac_dsp_mod.__dict__,
                sm18_target,
                sm18_target.replace(
                    "cache_key = (", "cache_key = __mut_hit__(("
                )
                + ")",
                '            cache_key = __mut_hit__(("pac2d_v5", cls._signal_cache_fingerprint(data, sample_rate)))',
                _sm18_oracle,
            )
        )

        self.assertEqual(len(results_ledger), 18)
        self.assertTrue(
            all(
                r["status"] == "killed" and r["mutant_hits"] > 0
                for r in results_ledger
            )
        )

    def test_ground_up_audit_invariants_end_to_end(self) -> None:
        """Verify gap-aware bursts, cell-local Tort MI, flat PPC rejection, night-only residency, and CJK exception scrubbing."""
        import datetime as dt
        import types
        import urllib.parse
        from core import diagnostics as diag_mod
        from views.timeline_view import TimelineViewMixin

        def _rec(arr: Any) -> list[dict[str, Any]]:
            return [
                {
                    "key": "synthetic",
                    "0-1-Left": {
                        "TimeDomainData": arr,
                        "SampleRateInHz": 250.0,
                    },
                }
            ]

        # 1. Packet-drop gap splits beta bursts & preserves wall-clock time
        t_gap = np.arange(5000, dtype=np.float64) / 250.0
        x_gap = (0.5 + 3.0 * np.exp(-(((t_gap - 10.0) / 0.8) ** 2))) * np.sin(
            2.0 * np.pi * 20.0 * t_gap
        )
        data_gap = _rec(x_gap)
        data_gap[0]["0-1-Left"]["Integrity"] = {
            "packet_drop_gaps": [
                {"sample_idx": 2500, "missing_ms": 60000, "missing_packets": 10}
            ]
        }
        r_gap = DataProcessor.prepare_brainsense_beta_burst_and_trends(
            data_gap, manual_cf=20.0
        )[0]
        crossing = [
            b
            for b in r_gap["bursts"]
            if int(b["start_idx"]) < 2500 < int(b["end_idx"])
        ]
        self.assertEqual(crossing, [])
        self.assertAlmostEqual(float(r_gap["t"][-1]), 79.996, places=3)
        self.assertAlmostEqual(
            float(r_gap["wall_duration_sec"]), 80.0, places=2
        )
        self.assertAlmostEqual(
            float(r_gap["observed_duration_sec"]), 20.0, places=2
        )
        for b_item in r_gap["bursts"]:
            self.assertFalse(
                float(b_item["start_sec"]) < 10.0 < float(b_item["end_sec"])
            )
        for tr_t in r_gap["trend_t"]:
            self.assertFalse(10.0 < float(tr_t) < 70.0)

        # 2. 2D Tort MI cell independence across unrelated amplitude grid cells
        t_pac = np.arange(7500, dtype=np.float64) / 250.0
        x_pac = (
            np.sin(2.0 * np.pi * 10.0 * t_pac)
            + (0.3 + 0.24 * np.cos(2.0 * np.pi * 10.0 * t_pac))
            * np.sin(2.0 * np.pi * 80.0 * t_pac)
            + 10.0 * np.sin(2.0 * np.pi * 45.0 * t_pac)
        )
        pac_1 = DataProcessor.prepare_2d_pac_comodulogram(
            _rec(x_pac),
            phase_range=(10.0, 10.0),
            amp_range=(80.0, 80.0),
            amp_step=40.0,
            z_score_norm=True,
            smooth_sigma=0.0,
            n_surrogates=20,
        )["individual"][0]
        pac_2 = DataProcessor.prepare_2d_pac_comodulogram(
            _rec(x_pac),
            phase_range=(10.0, 10.0),
            amp_range=(40.0, 80.0),
            amp_step=40.0,
            z_score_norm=True,
            smooth_sigma=0.0,
            n_surrogates=20,
        )["individual"][0]
        self.assertAlmostEqual(
            float(pac_1["raw_pac_matrix"][-1, 0]),
            float(pac_2["raw_pac_matrix"][-1, 0]),
            places=10,
        )
        self.assertAlmostEqual(
            float(pac_1["pac_matrix"][-1, 0]),
            float(pac_2["pac_matrix"][-1, 0]),
            places=5,
        )

        # 3. Zero, constant, and all-NaN signals rejected in 1D & 2D CFC/PPC
        for deg_arr in (
            np.zeros(2500, dtype=float),
            np.full(2500, 7.0, dtype=float),
            np.full(2500, np.nan, dtype=float),
        ):
            for m_mode in ("pac", "ppc", "aac"):
                self.assertEqual(
                    DataProcessor.prepare_brainsense_timedomain_cfc(
                        _rec(deg_arr), method=m_mode
                    ),
                    [],
                )
                out_2d = DataProcessor.prepare_2d_pac_comodulogram(
                    _rec(deg_arr),
                    phase_range=(10.0, 10.0),
                    amp_range=(60.0, 60.0),
                    z_score_norm=False,
                    smooth_sigma=0.0,
                    method=m_mode,
                )
                self.assertEqual(out_2d["individual"], [])

        # Partial-NaN signal excludes NaN samples from clean_duration_s
        half_nan = np.concatenate(
            [
                np.full(2500, np.nan, dtype=float),
                np.sin(2.0 * np.pi * 10.0 * (np.arange(2500) / 250.0))
                + 0.5 * np.sin(2.0 * np.pi * 70.0 * (np.arange(2500) / 250.0)),
            ]
        )
        r_half = DataProcessor.prepare_2d_pac_comodulogram(
            _rec(half_nan),
            phase_range=(10.0, 10.0),
            amp_range=(70.0, 70.0),
            z_score_norm=False,
            smooth_sigma=0.0,
            method="ppc",
        )["individual"][0]
        self.assertLessEqual(float(r_half["clean_duration_s"]), 10.0)

        # 4. Night-only chronic timeline data reports 0 daytime awake samples
        night_row = {
            "Hemisphere": "Left",
            "DateTime": [
                dt.datetime(2025, 1, 1, 2) + dt.timedelta(minutes=10 * i)
                for i in range(6)
            ],
            "LFP": [300.0] * 6,
            "UpperLfpThresholdSequence": [200.0] * 6,
            "LowerLfpThresholdSequence": [100.0] * 6,
            "AdaptiveModeSequence": ["DUAL_THRESHOLD"] * 6,
        }
        res_night = DataProcessor.compute_threshold_zone_residency(
            [night_row], explicit_window=True
        )
        left_night = res_night["hemispheres"]["Left"]
        self.assertEqual(int(left_night["daytime_awake"]["n_samples"]), 0)
        self.assertFalse(bool(left_night["daytime_awake"]["assessable"]))
        self.assertEqual(int(left_night["night_sleep"]["n_samples"]), 6)
        self.assertNotIn("raising Upper", str(left_night["clinical_guidance"]))
        self.assertIn(
            "No daytime awake samples", str(left_night["clinical_guidance"])
        )
        card_html = TimelineViewMixin._build_bilateral_residency_html(
            res_night["hemispheres"]
        )
        self.assertIn(
            '<span class="dbs-residency-row-n">n = 0</span>', card_html
        )
        self.assertIn('<div class="dbs-residency-zone-val">—</div>', card_html)

        # 5. Isolated CJK name from unpunctuated ClinicianNotes scrubbed in all crash outputs
        canary = "王小明"
        m_cjk = types.SimpleNamespace(
            json_data={
                "PatientInformation": {
                    "Final": {
                        "ClinicianNotes": "患者王小明术后程控参数稳定未见构音障碍"
                    }
                }
            },
            patient_info={},
            dev_info={},
            loaded_file_names=[],
        )
        self.assertEqual(
            DataProcessor.prepare_brainsense_beta_burst_and_trends(
                _rec([canary] * 1000)
            ),
            [],
        )
        with self.assertRaises(ValueError) as ctx_exc:
            np.asarray([canary], dtype=float)
        rep_cjk = diag_mod.build_zero_phi_crash_report(
            ctx_exc.exception, panel="Burst Statistics", model=m_cjk
        )
        self.assertNotIn(canary, json.dumps(rep_cjk, ensure_ascii=False))
        self.assertNotIn(canary, diag_mod.format_github_issue_markdown(rep_cjk))
        self.assertNotIn(
            canary,
            urllib.parse.unquote(diag_mod.build_mailto_fallback_url(rep_cjk)),
        )
        self.assertNotIn(
            canary, diag_mod.scrub_report_user_note(rep_cjk, canary)
        )

        # 6. Direct behavioral boundary assertions for burst-rate/min & impedance short-circuit
        self.assertGreater(int(r_gap["n_bursts"]), 0)
        self.assertAlmostEqual(
            float(r_gap["burst_rate_per_min"]),
            round(
                (float(r_gap["n_bursts"]) / float(r_gap["duration_sec"]))
                * 60.0,
                1,
            ),
            places=4,
        )
        self.assertEqual(DataProcessor._classify_ohm_zone(249.999), "short")
        self.assertEqual(DataProcessor._classify_ohm_zone(250.0), "nominal")
        self.assertEqual(DataProcessor._classify_ohm_zone(3000.0), "nominal")
        self.assertEqual(DataProcessor._classify_ohm_zone(3000.001), "elevated")
        self.assertEqual(DataProcessor._classify_ohm_zone(4000.0), "elevated")
        self.assertEqual(DataProcessor._classify_ohm_zone(4000.001), "high")


class TestZeroUnexecutedFunctionsAndBranchSaturation(unittest.TestCase):
    """Execute all 9 previously unexecuted functions & saturate branches."""

    def test_model_setter_and_view_banners_and_controller_conflicts(
        self,
    ) -> None:
        """Cover `DataModel.json_data` setter, `display_info`, & conflicts."""
        dm = DataModel()
        sample_doc = _build_minimal_percept_session(seed=51)
        dm.json_data = sample_doc
        self.assertIs(dm.json_data, sample_doc)

        # 1. DataView.display_info + display_patient_mismatch_warning +
        #    display_snapshot_multi_file_conflict_error (both raw & no-raw)
        def _banner_app():
            from view import DataView as DV

            v = DV()
            v.display_info("No group history data available.")
            v.display_patient_mismatch_warning(["Demo Alpha", "Demo Beta"])
            v.display_snapshot_multi_file_conflict_error(
                ["SnapA.dbs_session"], ["RawVisit.json"]
            )
            v.display_snapshot_multi_file_conflict_error(
                ["SnapA.dbs_session", "SnapB.dbs_session"], []
            )

        at_banners = AppTest.from_function(_banner_app).run(timeout=30)
        self.assertEqual(len(at_banners.exception), 0)
        info_vals = [i.value for i in at_banners.info]
        warn_vals = [w.value for w in at_banners.warning]
        err_vals = [e.value for e in at_banners.error]
        self.assertTrue(
            any("No group history data available." in x for x in info_vals)
        )
        self.assertTrue(
            any("Patient name mismatch detected" in x for x in warn_vals)
        )
        self.assertEqual(len(err_vals), 2)
        self.assertIn("RawVisit.json", err_vals[0])
        self.assertIn("in a multi-file upload", err_vals[1])

        # 2. Full DataController upload conflict & patient mismatch integration
        dm.load_and_process_data(
            json.dumps(sample_doc).encode("utf-8"), file_name="Base.json"
        )
        snap_bytes = dm.build_snapshot_export_bytes(
            export_context={"selected_data": ["LFP Timeline"]},
            ui_state={},
        )
        raw_other_pt = _build_minimal_percept_session(
            patient_first="Second", patient_last="Cohort", seed=52
        )

        raw_other_bytes = json.dumps(raw_other_pt).encode("utf-8")

        def _ctrl_conflict_app(b_snap, b_raw):
            from io import BytesIO
            from unittest.mock import patch as mpatch

            from controller import DataController as DC
            from model import DataModel as DM
            from view import DataView as DV

            class _NamedBuf(BytesIO):
                def __init__(self, payload: bytes, nm: str):
                    super().__init__(payload)
                    self.name = nm
                    self.size = len(payload)

            v_c = DV()
            m_c = DM()
            with mpatch.object(
                v_c,
                "get_uploaded_file",
                return_value=[
                    _NamedBuf(b_snap, "State.dbs_session"),
                    _NamedBuf(b_raw, "Raw.json"),
                ],
            ):
                DC(m_c, v_c).run()

        at_ctrl = AppTest.from_function(
            _ctrl_conflict_app, args=(snap_bytes, raw_other_bytes)
        ).run(timeout=30)
        self.assertEqual(len(at_ctrl.exception), 0)
        self.assertTrue(
            any(
                "Cannot Combine an App Snapshot" in e.value
                for e in at_ctrl.error
            )
        )

    def test_interactive_fooof_mcr_and_timeline_callbacks_execute_cleanly(
        self,
    ) -> None:
        """Execute all 5 interactive UI callbacks & `_trace_xaxis_layout_key`."""

        # 1. FooofBurstsView._sync_fooof_f_range (`Gamma` & `Custom`)
        def _fooof_stage1_app():
            import streamlit as st_f
            from view import DataView as DV

            dv = DV()
            dv._render_stage1_fooof_parameter_controls(
                "cb_fb", channel_label="0-2 Left"
            )
            st_f.write(
                "FRANGE:",
                st_f.session_state.get("cb_fb_fooof_f_range"),
            )

        at_fb = AppTest.from_function(_fooof_stage1_app).run(timeout=30)
        self.assertEqual(len(at_fb.exception), 0)
        sb_fb = at_fb.selectbox(key="cb_fb_target_band_preset")
        gamma_lbl = next(o for o in sb_fb.options if "Gamma" in o)
        custom_lbl = next(o for o in sb_fb.options if "Custom" in o)
        sb_fb.select(gamma_lbl).run(timeout=30)
        self.assertEqual(
            tuple(at_fb.session_state["cb_fb_fooof_f_range"]), (1.0, 95.0)
        )
        at_fb.selectbox(key="cb_fb_target_band_preset").select(custom_lbl).run(
            timeout=30
        )
        self.assertEqual(
            tuple(at_fb.session_state["cb_fb_fooof_f_range"]), (1.0, 95.0)
        )

        # 2. MonopolarReviewView._sync_mcr_band_from_preset (`Gamma` & `Custom`)
        def _mcr_settings_app():
            from view import DataView as DV

            dv = DV()
            dv.display_monopolar_review_settings("cb_mcr")

        at_mcr = AppTest.from_function(_mcr_settings_app).run(timeout=30)
        self.assertEqual(len(at_mcr.exception), 0)
        sb_mcr = at_mcr.selectbox(key="cb_mcr_mcr_band_preset")
        gamma_m = next(o for o in sb_mcr.options if "Gamma" in o)
        custom_m = next(o for o in sb_mcr.options if "Custom" in o)
        sb_mcr.select(gamma_m).run(timeout=30)
        self.assertEqual(
            tuple(at_mcr.session_state["cb_mcr_mcr_freq_band"]), (60.0, 90.0)
        )
        self.assertEqual(int(at_mcr.session_state["cb_mcr_mcr_fooof_fmax"]), 95)
        at_mcr.selectbox(key="cb_mcr_mcr_band_preset").select(custom_m).run(
            timeout=30
        )
        self.assertEqual(
            tuple(at_mcr.session_state["cb_mcr_mcr_freq_band"]), (13.0, 30.0)
        )

        # 3. MonopolarReviewView._reset_all_mcr_channel_overrides via button
        rng = np.random.default_rng(99)
        fs = 250.0
        t_s = np.arange(0, 1500, dtype=np.float64) / fs
        base_beta = np.sin(2.0 * np.pi * 20.0 * t_s)
        mcr_records = []
        for hemi_tok, scale in (("LEFT", 3.0), ("RIGHT", 2.0)):
            rec_dict: dict[str, object] = {"key": f"pass_{hemi_tok}"}
            for pair_nm, w in (
                ("ZERO_ONE", 1.0),
                ("ONE_TWO", 1.8),
                ("TWO_THREE", 0.9),
            ):
                ch_full = f"{pair_nm}_{hemi_tok}"
                rec_dict[ch_full] = {
                    "TimeDomainData": (
                        scale * w * base_beta
                        + 0.4 * rng.standard_normal(t_s.size)
                    ),
                    "SampleRateInHz": fs,
                }
            mcr_records.append(rec_dict)
        mcr_payload = DataProcessor.prepare_monopolar_review_ranking(
            mcr_records,
            params={
                "field_name": "rst_demo",
                "method": "ensemble",
                "freq_band": (13.0, 30.0),
                "channel_overrides": {
                    "Left:01": {"enabled": True, "aperiodic_mode": "knee"},
                    "Right:01": {"enabled": True, "aperiodic_mode": "knee"},
                },
            },
        )

        def _mcr_reset_app(mp):
            import streamlit as st_m
            from view import DataView as DV

            if "_seeded_ovr" not in st_m.session_state:
                st_m.session_state["_seeded_ovr"] = True
                st_m.session_state["rst_demo_mcr_channel_overrides_store"] = {
                    "Left:01": {"enabled": True, "aperiodic_mode": "knee"},
                    "Right:01": {"enabled": True, "aperiodic_mode": "knee"},
                }
                st_m.session_state["rst_demo_mcr_ovr_en_Left_01"] = True
                st_m.session_state["rst_demo_mcr_ovr_minpk_Left_01"] = 0.12
                st_m.session_state["rst_demo_mcr_ovr_en_Right_01"] = True
            dv = DV()
            dv.display_monopolar_review_ranking(mp, key_prefix="rst_demo")

        at_rst = AppTest.from_function(_mcr_reset_app, args=(mcr_payload,)).run(
            timeout=45
        )
        self.assertEqual(len(at_rst.exception), 0)
        at_rst.button(key="rst_demo_mcr_rst_all_Left").click().run(timeout=45)
        self.assertEqual(len(at_rst.exception), 0)
        rem_store = dict(
            at_rst.session_state["rst_demo_mcr_channel_overrides_store"]
        )
        self.assertNotIn("Left:01", rem_store)
        self.assertIn("Right:01", rem_store)
        self.assertFalse(
            bool(at_rst.session_state["rst_demo_mcr_ovr_en_Left_01"])
        )

        # 4. TimelineViewMixin._trace_xaxis_layout_key via auto-ranged subplots
        fig_ep = go.Figure()
        fig_ep.add_trace(
            go.Scatter(
                x=[
                    "2025-03-10T10:00:00Z",
                    "2025-03-10T10:10:00Z",
                    "2025-03-10T10:20:00Z",
                ],
                y=[10.0, 25.0, 90.0],
                xaxis="x",
                yaxis="y",
            )
        )
        fig_ep.add_trace(
            go.Scatter(
                x=[
                    "2025-03-10T10:00:00Z",
                    "2025-03-10T10:10:00Z",
                    "2025-03-10T10:20:00Z",
                ],
                y=[5.0, 15.0, 80.0],
                xaxis="x2",
                yaxis="y2",
            )
        )
        fig_ep.add_trace(
            go.Scatter(
                x=["2025-03-10T10:00:00Z", "2025-03-10T10:10:00Z"],
                y=[2.0, 8.0],
                xaxis="x3",
                yaxis="y3",
            )
        )
        fig_ep.update_layout(
            xaxis={"range": ["2025-03-10T10:00:00Z", "2025-03-10T10:12:00Z"]},
            xaxis2={"range": ["2025-03-10T10:00:00Z", "2025-03-10T10:12:00Z"]},
        )
        specs = DataView._extract_episode_figure_yaxis_specs(fig_ep)
        by_key = {s["axis_key"]: s for s in specs}
        self.assertGreater(by_key["yaxis"]["eff_range"][0], 7.0)
        self.assertLess(by_key["yaxis"]["eff_range"][1], 35.0)
        self.assertGreater(by_key["yaxis2"]["eff_range"][0], 3.0)
        self.assertLess(by_key["yaxis2"]["eff_range"][1], 25.0)
        self.assertGreater(by_key["yaxis3"]["eff_range"][0], -2.0)
        self.assertLess(by_key["yaxis3"]["eff_range"][1], 12.0)
        self.assertEqual(
            DataView._trace_xaxis_layout_key(
                types.SimpleNamespace(xaxis="x_non_numeric")
            ),
            "xaxis",
        )

        # 5. Live-reactive Threshold Source: Awake Percentiles removed;
        #    Not Configured shows baseline P25/P50/P75; Custom Reference works
        prop_tl = _build_timeline_residency_series(
            [100.0 + 10.0 * k for k in range(12)],
            amps_ma=[1.6 for _ in range(12)],
            upper_thr=None,
            lower_thr=None,
            adaptive_mode="OFF",
        )

        def _prop_pct_app(tl_p):
            from view import DataView as DV

            DV().display_adbs_threshold_residency_and_event_response(
                tl_p, key="pct_cb"
            )

        at_pct = AppTest.from_function(_prop_pct_app, args=(prop_tl,)).run(
            timeout=30
        )
        self.assertEqual(len(at_pct.exception), 0)
        self.assertEqual(
            at_pct.session_state["pct_cb_thr_src_mode"], "Not Configured"
        )
        opts_pct = list(at_pct.button_group(key="pct_cb_thr_src_mode").options)
        self.assertNotIn("Awake Percentiles", opts_pct)
        self.assertEqual(opts_pct, ["Not Configured", "Custom Reference"])
        self.assertTrue(
            any("Thresholds Not Configured" in m.value for m in at_pct.markdown)
        )
        at_pct.button_group(key="pct_cb_thr_src_mode").select(
            "Custom Reference"
        ).run(timeout=30)
        self.assertEqual(len(at_pct.exception), 0)
        self.assertTrue(
            any("No Closed-Loop Model" in c.value for c in at_pct.caption)
        )
        self.assertGreater(
            float(at_pct.session_state["pct_cb_up_Left"]),
            float(at_pct.session_state["pct_cb_lo_Left"]),
        )

    def test_hundred_percent_branch_saturation_on_core_and_dsp_modules(
        self,
    ) -> None:
        """Drive `config`, `session_store`, & `fooof_bursts` to 100% branch."""
        # 1. core/config.py: non-dict Final PatientInformation & scalar LeadCfg
        self.assertEqual(
            core_config.infer_default_band_code(
                {
                    "PatientInformation": {"Final": "NonDictString"},
                    "LeadConfiguration": 42,
                }
            ),
            "beta_13_30",
        )

        # 2. dsp/fooof_bursts.py: exception recovery in _get_cached_beta_analysis
        with patch.object(
            fooof_analyzer,
            "quantify_beta_bursts_and_trends",
            side_effect=ValueError("synthetic fit failure"),
        ):
            self.assertIsNone(
                FooofBurstsProcessor._get_cached_beta_analysis(
                    np.ones(600, dtype=np.float64), sample_rate=250.0
                )
            )

        # 3. core/session_store.py: remaining 8 branches + line 118
        class _FortranTuple(tuple):
            def __array__(self, dtype=None, copy=None):  # noqa: ANN001, ARG002
                return np.asfortranarray(
                    [[1.0, 2.0], [3.0, 4.0]], dtype=dtype or np.float64
                )

        ro_f = core_store.as_readonly_float64_array(_FortranTuple((1.0, 2.0)))
        self.assertTrue(ro_f.flags.c_contiguous)
        self.assertFalse(ro_f.flags.writeable)

        compacted = core_store.compact_json_timedomain_buffers(
            {
                "BrainSenseTimeDomain": [
                    "non_dict_entry",
                    {"TimeDomainData": np.array([1.0, 2.0], dtype=np.float64)},
                ]
            }
        )
        self.assertEqual(len(compacted["BrainSenseTimeDomain"]), 2)

        backing: dict[str, object] = {
            core_store.KEY_MULTI_FILE_CACHE_FP: ("fp_same",),
            core_store.KEY_MULTI_FILE_CACHE_STATE: "invalid_non_dict",
            core_store.KEY_LFP_DATA_CACHE_KEY: ("lfp_ck",),
            core_store.KEY_LFP_CACHED_PLOT_DATA: "invalid_non_list",
        }
        store = core_store.SessionStateStore(backing)
        self.assertIsNone(store.get_multi_file_cache(("fp_same",)))
        self.assertIsNone(store.get_lfp_timeline_cache(("lfp_ck",)))
        self.assertTrue(store.sync_dataset_fingerprint(("fp_same",)))
        store.set_ecg_cache(
            full_cache_key="ecg_k",
            upstream_sig="up_1",
            cleaned_records=[],
            diagnostics={},
            gate_summaries=None,
            settings_key=None,
        )
        store.set_stim_cache(
            full_cache_key="stim_k",
            upstream_sig="up_1",
            cleaned_records=[],
            diagnostics={},
            settings_key=None,
        )

        # 4. core/diagnostics.py: GC fallback, cap eviction, None report
        self.assertEqual(
            core_diag.scrub_report_user_note(None, "Clean clinical note"),
            "Clean clinical note",
        )
        self.assertEqual(core_diag.get_report_sensitive_terms(None), ())
        self.assertEqual(core_diag.get_report_sensitive_terms({}), ())

        tmp_dm = DataModel()
        tmp_dm.load_and_process_data(
            json.dumps(
                _build_minimal_percept_session(
                    patient_first="UniqueFirst",
                    patient_last="UniqueLast",
                    seed=61,
                )
            ).encode("utf-8"),
            file_name="GcTest.json",
        )
        rep_live = core_diag.build_zero_phi_crash_report(
            ValueError("UniqueFirst failure"), panel="Test", model=tmp_dm
        )
        ctx_id = rep_live.redaction_ctx_id
        rep_id = str(rep_live["report_id"])
        self.assertIn(
            "UniqueFirst", core_diag.get_report_sensitive_terms(rep_live)
        )
        self.assertIn(
            "UniqueFirst", core_diag.get_report_sensitive_terms(rep_id)
        )
        # Drop live reference so weakref GC callback clears `_LIVE_REPORT_CTX`
        plain_with_ctx = {"redaction_context_id": ctx_id, "report_id": rep_id}
        del rep_live
        gc.collect()
        self.assertIn(
            "UniqueFirst",
            core_diag.get_report_sensitive_terms(plain_with_ctx),
        )
        scrub_after_gc = core_diag.scrub_report_user_note(
            plain_with_ctx, "Saw UniqueFirst in chart"
        )
        self.assertNotIn("UniqueFirst", scrub_after_gc)
        self.assertEqual(
            core_diag.get_report_sensitive_terms(
                {"redaction_context_id": "nonexistent_ctx"}
            ),
            (),
        )
        with patch.object(core_diag, "_MAX_EPHEMERAL_CTXS", 2):
            for idx_c in range(4):
                core_diag.build_zero_phi_crash_report(
                    RuntimeError(f"cap_{idx_c}"), panel="Cap", model=tmp_dm
                )

        # 5. dsp/primitives.py: lock repair, stale API ImportError, NaT codec
        store_obj = _get_persistent_dsp_store()
        orig_lock = store_obj["_CACHE_LOCK"]
        try:
            store_obj["_CACHE_LOCK"] = "corrupted_lock"
            repaired = _get_persistent_dsp_store()
            self.assertTrue(hasattr(repaired["_CACHE_LOCK"], "acquire"))
        finally:
            store_obj["_CACHE_LOCK"] = orig_lock

        stale_mod = types.ModuleType("dsp.fooof_analyzer")
        stale_mod.FOOOF_ANALYZER_API_VERSION = 1  # type: ignore[attr-defined]
        with patch.object(
            SignalPrimitivesMixin, "REQUIRED_FOOOF_ANALYZER_API", 999
        ):
            with patch("importlib.reload", side_effect=lambda m: m):
                with self.assertRaises(ImportError):
                    SignalPrimitivesMixin._load_fooof_analyzer()

        self.assertIsNone(
            SignalPrimitivesMixin.encode_for_snapshot(pd.Timedelta("NaT"))
        )

        # 6. dsp/device_lead.py & dsp/monopolar_review.py >90% edge branches
        self.assertEqual(DeviceLeadProcessor._normalize_electrode_label(""), "")
        self.assertEqual(
            DeviceLeadProcessor._electrode_sort_key("Left Unnumbered"),
            (1, 0, "left unnumbered", 999, "", "left unnumbered"),
        )
        self.assertEqual(
            DeviceLeadProcessor._parse_contact_ring_seg("Case"), (None, "")
        )
        self.assertEqual(
            DeviceLeadProcessor._parse_contact_ring_seg("ONE_A"), (1, "A")
        )
        self.assertEqual(
            DeviceLeadProcessor._parse_contact_ring_seg("UnknownLabel"),
            (None, ""),
        )
        self.assertEqual(
            DeviceLeadProcessor._classify_ohm_zone(None), "missing"
        )
        self.assertEqual(DeviceLeadProcessor._classify_ohm_zone(180.0), "short")
        self.assertEqual(DeviceLeadProcessor._classify_ohm_zone(4500.0), "high")
        self.assertEqual(
            DeviceLeadProcessor._classify_ohm_zone(3500.0), "elevated"
        )
        lead_meta = DeviceLeadProcessor._extract_lead_metadata_from_json(
            {
                "LeadConfiguration": [
                    "not_a_dict",
                    {
                        "Hemisphere": "HemisphereLocationDef.Left",
                        "Model": "LeadModelDef.LEAD_3391",
                    },
                ]
            }
        )
        self.assertTrue(lead_meta["Left"]["is_wide_span_lead"])

        parsed_rec = MonopolarReviewProcessor._parse_bipolar_channel_contacts(
            "Recording 2 - TWO_A_AND_ONE_A_RIGHT (virtual) [0-10s]"
        )
        self.assertTrue(parsed_rec["valid"])
        self.assertTrue(parsed_rec["flipped_polarity"])
        self.assertTrue(parsed_rec["is_virtual"])
        parsed_and = MonopolarReviewProcessor._parse_bipolar_channel_contacts(
            "8AND11_RIGHT"
        )
        self.assertEqual(parsed_and["pair_code"], "03")
        parsed_bad = MonopolarReviewProcessor._parse_bipolar_channel_contacts(
            "1A-1A_LEFT"
        )
        self.assertFalse(parsed_bad["valid"])
        self.assertTrue(
            np.isnan(
                MonopolarReviewProcessor._compute_lempel_ziv_complexity(
                    np.ones(16)
                )
            )
        )
        lzc_long = MonopolarReviewProcessor._compute_lempel_ziv_complexity(
            np.sin(np.linspace(0.0, 80.0, 3200)), max_samples=500
        )
        self.assertTrue(np.isfinite(lzc_long))

    def test_residency_episode_sync_compare_isolation_and_lfp_scale_tier(
        self,
    ) -> None:
        """Verify persistent expander, episode threshold sync, cDBS card, and 256-pt tier."""
        ep1 = _build_timeline_residency_series(
            [90.0 + 5.0 * k for k in range(6)],
            amps_ma=[1.4] * 6,
            upper_thr=None,
            lower_thr=None,
            adaptive_mode="OFF",
            start_iso="2026-01-01T09:00:00Z",
        )[0]
        ep2 = _build_timeline_residency_series(
            [110.0 + 8.0 * k for k in range(6)],
            amps_ma=[1.8] * 6,
            upper_thr=145.0,
            lower_thr=115.0,
            adaptive_mode="ADAPTIVE",
            start_iso="2026-01-05T09:00:00Z",
        )[0]
        ep3 = _build_timeline_residency_series(
            [210.0 + 6.0 * k for k in range(6)],
            amps_ma=[2.1] * 6,
            upper_thr=240.0,
            lower_thr=215.0,
            adaptive_mode="ADAPTIVE",
            start_iso="2026-01-10T09:00:00Z",
        )[0]
        merged = [
            {
                "Hemisphere": "Left",
                "DateTime": ep1["DateTime"] + ep2["DateTime"] + ep3["DateTime"],
                "LFP": ep1["LFP"] + ep2["LFP"] + ep3["LFP"],
                "Amplitude": ep1["Amplitude"]
                + ep2["Amplitude"]
                + ep3["Amplitude"],
                "UpperLfpThresholdSequence": [float("nan")] * 6
                + [145.0] * 6
                + [240.0] * 6,
                "LowerLfpThresholdSequence": [float("nan")] * 6
                + [115.0] * 6
                + [215.0] * 6,
                "AdaptiveModeSequence": ["Standard / Dual-Mode (256-pt FFT)"]
                * 6
                + ["Dual Threshold (256-pt FFT)"] * 12,
                "SensingChannelSequence": ["ZERO_TWO_LEFT"] * 18,
                "MonitorFrequencySequence": [19.53] * 18,
                "adaptive_stamp": [
                    {
                        "adaptive": "ADAPTIVE",
                        "start": ep2["DateTime"][0],
                        "end": ep2["DateTime"][-1],
                    },
                    {
                        "adaptive": "ADAPTIVE",
                        "start": ep3["DateTime"][0],
                        "end": ep3["DateTime"][-1],
                    },
                ],
            }
        ]

        def _multi_ep_app(tl_data):
            import streamlit as st
            from view import DataView as DV

            vw = DV()
            sessions = vw.extract_recording_sessions(tl_data)
            mode = st.radio("nav_mode", ["ep2", "ep3", "ep1", "cmp"], index=0)
            if mode == "cmp":
                vw.display_side_by_side_episodes(
                    tl_data, sessions[0], sessions[1], key="cmp_sbs"
                )
                vw.display_adbs_threshold_residency_and_event_response(
                    tl_data,
                    x_range=None,
                    key="ep_sync",
                    is_compare_mode=True,
                    compare_target_session=sessions[1],
                )
            else:
                idx_map = {"ep1": 0, "ep2": 1, "ep3": 2}
                s_cur = sessions[idx_map[mode]]
                vw.display_adbs_threshold_residency_and_event_response(
                    tl_data,
                    x_range=(s_cur["start"], s_cur["end"]),
                    key="ep_sync",
                    is_compare_mode=False,
                )

        at_m = AppTest.from_function(_multi_ep_app, args=(merged,)).run(
            timeout=30
        )
        self.assertEqual(len(at_m.exception), 0)
        # User opens expander once and overrides Episode 2 thresholds manually
        at_m.session_state["ep_sync_main_expander"] = True
        from views.timeline_view import TimelineViewMixin

        at_m.session_state["_ep_sync_expanded_persist"] = True
        TimelineViewMixin._sync_residency_expander_state(
            "ep_sync_main_expander", "_ep_sync_expanded_persist"
        )
        at_m.run(timeout=30)
        at_m.button_group(key="ep_sync_thr_src_mode").select(
            "Custom Reference"
        ).run(timeout=30)
        at_m.number_input(key="ep_sync_up_Left").set_value(199.0).run(
            timeout=30
        )
        self.assertTrue(at_m.expander[0].proto.expanded)
        self.assertEqual(float(at_m.session_state["ep_sync_up_Left"]), 199.0)

        # Switch to Episode 3 (different hardware thresholds 240/215):
        # expander stays open AND thresholds auto-sync to Episode 3 Hardware IPG!
        at_m.radio[0].set_value("ep3").run(timeout=30)
        self.assertTrue(at_m.expander[0].proto.expanded)
        self.assertEqual(
            at_m.session_state["ep_sync_thr_src_mode"], "Hardware IPG"
        )
        self.assertEqual(float(at_m.session_state["ep_sync_up_Left"]), 240.0)
        self.assertEqual(float(at_m.session_state["ep_sync_lo_Left"]), 215.0)

        # Switch to Open-Loop cDBS Episode 1: defaults to "Not Configured"
        # with "Patient aDBS Group" 1-click option available!
        at_m.radio[0].set_value("ep1").run(timeout=30)
        self.assertTrue(at_m.expander[0].proto.expanded)
        self.assertEqual(
            at_m.session_state["ep_sync_thr_src_mode"], "Not Configured"
        )
        self.assertIn(
            "Patient aDBS Group",
            list(at_m.button_group(key="ep_sync_thr_src_mode").options),
        )
        at_m.button_group(key="ep_sync_thr_src_mode").select(
            "Patient aDBS Group"
        ).run(timeout=30)
        self.assertEqual(len(at_m.exception), 0)
        self.assertTrue(
            any("Patient Hardware Reference" in m.value for m in at_m.markdown)
        )

        # Switch to Compare Mode (cDBS 256-pt vs Dual-Threshold aDBS 256-pt):
        # ZERO false-positive LFP scale warning, and Residency isolates Episode 2!
        at_m.radio[0].set_value("cmp").run(timeout=30)
        self.assertEqual(len(at_m.exception), 0)
        res_exp = next(
            e
            for e in at_m.expander
            if "Threshold Zone Residency" in str(e.label)
        )
        self.assertTrue(res_exp.proto.expanded)
        self.assertEqual(len(at_m.warning), 0)
        self.assertTrue(
            any(
                "Matched Sensing Configuration" in c.value for c in at_m.caption
            )
        )
        self.assertEqual(
            at_m.session_state["ep_sync_analysis_win_mode"], "episode_2"
        )


if __name__ == "__main__":
    unittest.main()
