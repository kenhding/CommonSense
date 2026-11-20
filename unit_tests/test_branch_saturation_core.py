"""100% statement and branch saturation suite for CommonSense core & entry modules.

Targets full line and branch parity across:
1. `main.py`
2. `core/plot_style.py`
3. `core/i18n.py`
4. `core/report_exporter.py`
5. `core/diagnostics.py`
"""

from __future__ import annotations

import builtins
import json
import os
from pathlib import Path
import re
import runpy
import sys
import tempfile
import types
from types import SimpleNamespace
from typing import Any
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import plotly.graph_objects as go

APP_DIR = Path(__file__).resolve().parent.parent
sys.path[:] = [
    str(APP_DIR),
    *[p for p in sys.path if Path(p or ".").resolve() != APP_DIR],
]
_existing_main = sys.modules.get("main")
if _existing_main is not None and (
    Path(getattr(_existing_main, "__file__", "") or "").resolve()
    != (APP_DIR / "main.py").resolve()
):
    sys.modules.pop("main", None)

from core import diagnostics as core_diag  # noqa: E402
from core import i18n as core_i18n  # noqa: E402
from core import plot_style as core_plot_style  # noqa: E402
from core import report_exporter as core_exporter  # noqa: E402
import main as main_mod  # noqa: E402


class _RaisingSessionStateModule:
    """Minimal Streamlit module stub raising RuntimeError on session_state."""

    @property
    def session_state(self) -> dict[str, Any]:
        raise RuntimeError("No active Streamlit session")


class _WeakRefFigStub:
    """Weakref-capable figure double for Plotly i18n and style edge paths."""

    def __init__(self, layout: Any = None, data: Any = ()) -> None:
        self.layout = layout
        self.data = data

    def update_layout(self, **kwargs: Any) -> None:
        self.last_layout_kwargs = kwargs


class _ReadOnlyLineStub:
    """Line double returning finite width on read and rejecting writes."""

    @property
    def width(self) -> float:
        return 2.0

    @width.setter
    def width(self, _value: float) -> None:
        raise AttributeError("read-only line width")


class _ReadOnlyMarkerStub:
    """Marker double returning size/opacity on read and rejecting writes."""

    def __init__(self, size: Any, opacity: Any) -> None:
        self._size = size
        self._opacity = opacity

    @property
    def size(self) -> Any:
        return self._size

    @size.setter
    def size(self, _value: Any) -> None:
        raise AttributeError("read-only marker size")

    @property
    def opacity(self) -> Any:
        return self._opacity

    @opacity.setter
    def opacity(self, _value: Any) -> None:
        raise AttributeError("read-only marker opacity")


class TestMainBranchSaturation(unittest.TestCase):
    """Cover remaining module bootstrap and AST hot-reload branches in main.py."""

    def test_app_dir_inserted_into_sys_path_when_missing(self) -> None:
        """Verify main.py prepends _APP_DIR to sys.path when absent."""
        app_abs = os.path.abspath(str(APP_DIR))
        saved_path = list(sys.path)
        saved_mtime_map = dict(sys.__dict__.get("_commonsense_mtime_map") or {})
        try:
            sys.path[:] = [p for p in sys.path if os.path.abspath(p) != app_abs]
            self.assertNotIn(app_abs, [os.path.abspath(p) for p in sys.path])
            ns = runpy.run_path(
                str(APP_DIR / "main.py"), run_name="_main_bootstrap_probe"
            )
            self.assertEqual(os.path.abspath(sys.path[0]), app_abs)
            self.assertEqual(ns["_APP_DIR"], app_abs)
            with patch.object(main_mod.DataController, "run") as mock_entry_run:
                runpy.run_path(str(APP_DIR / "main.py"), run_name="__main__")
                mock_entry_run.assert_called_once()
        finally:
            sys.path[:] = saved_path
            sys.__dict__["_commonsense_mtime_map"] = saved_mtime_map

    def test_is_in_memory_module_stale_ignores_import_and_tuple_assign(
        self,
    ) -> None:
        """Verify all AST staleness checks, OS errors, and non-Assign targets."""
        self.assertTrue(
            main_mod._is_in_memory_module_stale(
                SimpleNamespace(), "/nonexistent_dir_xyz/missing_mod.py"
            )
        )

        with tempfile.NamedTemporaryFile(
            "w", suffix=".py", encoding="utf-8", delete=False
        ) as fh:
            fh.write(
                "import math\n"
                "from math import *\n"
                "from math import cos as bound_cos\n"
                "(LEFT_A, RIGHT_B) = (1, 2)\n"
                "FOOOF_ANALYZER_API_VERSION = 3\n"
                "VALID_SYM = 7\n"
                "def helper_fn():\n"
                "    return 1\n"
            )
            tmp_path = fh.name
        try:
            self.assertTrue(
                main_mod._is_in_memory_module_stale(SimpleNamespace(), tmp_path)
            )
            self.assertTrue(
                main_mod._is_in_memory_module_stale(
                    SimpleNamespace(
                        bound_cos=1,
                        FOOOF_ANALYZER_API_VERSION=3,
                        VALID_SYM=7,
                    ),
                    tmp_path,
                )
            )
            self.assertTrue(
                main_mod._is_in_memory_module_stale(
                    SimpleNamespace(helper_fn=lambda: 1), tmp_path
                )
            )
            self.assertTrue(
                main_mod._is_in_memory_module_stale(
                    SimpleNamespace(helper_fn=lambda: 1, bound_cos=1), tmp_path
                )
            )
            self.assertTrue(
                main_mod._is_in_memory_module_stale(
                    SimpleNamespace(
                        helper_fn=lambda: 1,
                        bound_cos=1,
                        FOOOF_ANALYZER_API_VERSION=2,
                        VALID_SYM=7,
                    ),
                    tmp_path,
                )
            )
            self.assertFalse(
                main_mod._is_in_memory_module_stale(
                    SimpleNamespace(
                        helper_fn=lambda: 1,
                        bound_cos=1,
                        FOOOF_ANALYZER_API_VERSION=3,
                        VALID_SYM=7,
                    ),
                    tmp_path,
                )
            )
        finally:
            os.unlink(tmp_path)

    def test_sync_hot_reload_modules_and_main_error_boundaries(self) -> None:
        """Verify ghost pruning, DAG reload branches, and main() error handling."""
        with tempfile.NamedTemporaryFile(
            "w", suffix=".py", encoding="utf-8", delete=False
        ) as fh:
            fh.write("X_VAL = 1\n")
            valid_py = fh.name

        saved_pats = sys.modules.get("dsp.pats")
        saved_short = sys.modules.get("pats")
        saved_cfg = sys.modules.get("config")
        saved_asset = sys.modules.get("asset_loader")
        saved_mtime = sys.__dict__.get("_commonsense_mtime_map")
        dag_keys = ("_hr_absent", "_hr_nofile", "_hr_spec", "_hr_nospec")
        try:
            sys.modules.pop("dsp.pats", None)
            sys.modules.pop("pats", None)
            sys.modules["config"] = SimpleNamespace(__file__=valid_py)  # type: ignore[assignment]
            sys.modules["asset_loader"] = SimpleNamespace(  # type: ignore[assignment]
                __file__="/nonexistent_ghost_path.py"
            )
            sys.__dict__.pop("_commonsense_mtime_map", None)

            mod_nofile = types.ModuleType("_hr_nofile")
            mod_nofile.__file__ = None
            mod_spec = types.ModuleType("_hr_spec")
            mod_spec.__file__ = valid_py
            mod_spec.__spec__ = SimpleNamespace(loader=object())  # type: ignore[assignment]
            mod_nospec = types.ModuleType("_hr_nospec")
            mod_nospec.__file__ = valid_py
            mod_nospec.__spec__ = None

            sys.modules["_hr_nofile"] = mod_nofile
            sys.modules["_hr_spec"] = mod_spec
            sys.modules["_hr_nospec"] = mod_nospec

            with (
                patch.object(main_mod, "_HOT_RELOAD_DAG", dag_keys),
                patch.object(
                    main_mod.importlib,
                    "reload",
                    side_effect=lambda m: m,
                ) as mock_reload,
                patch.object(
                    main_mod.importlib,
                    "import_module",
                    return_value=mod_nospec,
                ) as mock_import,
            ):
                main_mod.sync_hot_reload_modules()
                self.assertNotIn("asset_loader", sys.modules)
                self.assertIn("config", sys.modules)
                self.assertNotIn("_hr_nofile", sys.modules)
                self.assertNotIn("pats", sys.modules)
                mock_reload.assert_called_once_with(mod_spec)
                mock_import.assert_called_once_with("_hr_nospec")

                # Second pass with up-to-date mtimes and no reloads needed
                sys.modules["_hr_nospec"] = mod_nospec
                main_mod.sync_hot_reload_modules()
        finally:
            os.unlink(valid_py)
            for dk in dag_keys:
                sys.modules.pop(dk, None)
            if saved_cfg is not None:
                sys.modules["config"] = saved_cfg
            else:
                sys.modules.pop("config", None)
            if saved_asset is not None:
                sys.modules["asset_loader"] = saved_asset
            else:
                sys.modules.pop("asset_loader", None)
            if saved_pats is not None:
                sys.modules["dsp.pats"] = saved_pats
            if saved_short is not None:
                sys.modules["pats"] = saved_short
            if saved_mtime is not None:
                sys.__dict__["_commonsense_mtime_map"] = saved_mtime
            else:
                sys.__dict__.pop("_commonsense_mtime_map", None)

        with patch.object(main_mod.DataController, "run") as mock_run:
            main_mod.main()
            mock_run.assert_called_once()

        with (
            patch.object(
                main_mod.DataController,
                "run",
                side_effect=RuntimeError("headless crash"),
            ),
            patch.object(
                main_mod, "has_active_streamlit_script_ctx", return_value=False
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "headless crash"):
                main_mod.main()

        with (
            patch.object(
                main_mod.DataController,
                "run",
                side_effect=ValueError("ui crash"),
            ),
            patch.object(
                main_mod, "has_active_streamlit_script_ctx", return_value=True
            ),
            patch.object(
                main_mod.DataView, "display_clinical_error_boundary_card"
            ) as mock_boundary,
        ):
            main_mod.main()
            mock_boundary.assert_called_once()
            self.assertEqual(
                mock_boundary.call_args.kwargs["key_suffix"], "global_startup"
            )


class TestPlotStyleBranchSaturation(unittest.TestCase):
    """Cover remaining fallback and defensive branches in core/plot_style.py."""

    def test_from_mapping_ignores_unknown_preset_and_colorscale(self) -> None:
        """Verify invalid preset and default_colorscale preserve base values."""
        cfg = core_plot_style.PlotStyleConfig.from_mapping(
            {
                "preset": "NonExistentPreset",
                "default_colorscale": "NonExistentPalette",
            }
        )
        self.assertEqual(cfg.preset, "Clinical")
        self.assertEqual(cfg.default_colorscale, "Turbo")

    def test_headless_streamlit_fallbacks_when_session_state_raises(
        self,
    ) -> None:
        """Verify get/set/seeded colorscale fall back cleanly without session."""
        custom_cfg = core_plot_style.PlotStyleConfig(
            default_colorscale="Viridis", marker_scale=1.15
        )
        with patch.dict(
            sys.modules, {"streamlit": _RaisingSessionStateModule()}
        ):
            active = core_plot_style.get_active_plot_style(state=None)
            self.assertEqual(
                active, core_plot_style.load_startup_plot_style_config()
            )
            returned = core_plot_style.set_active_plot_style(
                custom_cfg, state=None
            )
            self.assertEqual(returned, custom_cfg)
            idx = core_plot_style.resolve_seeded_colorscale_index(
                "tf_cmap",
                ["Viridis", "Turbo", "Cividis"],
                fallback_palette="Cividis",
                state=None,
            )
            self.assertEqual(idx, 2)

    def test_seeded_colorscale_backfills_missing_last_global_and_invalid_cur(
        self,
    ) -> None:
        """Verify existing widget with missing history or invalid value seeds safely."""
        state: dict[str, Any] = {"spec_cmap": "UnsupportedLegacyPalette"}
        idx = core_plot_style.resolve_seeded_colorscale_index(
            "spec_cmap",
            ["Viridis", "Turbo", "Cividis"],
            state=state,
        )
        self.assertEqual(idx, 1)
        self.assertEqual(state["_last_global_cmap_spec_cmap"], "Turbo")

    def test_snapshot_figure_base_metrics_handles_sparse_marker_shapes(
        self,
    ) -> None:
        """Verify traces without marker/size/opacity or scalar ndarray snapshot."""
        t_no_marker = SimpleNamespace(line=None, marker=None)
        t_bare_marker = SimpleNamespace(line=None, marker=object())
        t_scalar_nd = SimpleNamespace(
            line=None,
            marker=SimpleNamespace(size=np.array(5.5), opacity=0.8),
        )
        fig = _WeakRefFigStub(
            layout=SimpleNamespace(font=SimpleNamespace(size=12)),
            data=(t_no_marker, t_bare_marker, t_scalar_nd),
        )
        try:
            meta = core_plot_style._snapshot_figure_base_metrics(fig)
            self.assertEqual(
                meta["traces"],
                [{}, {}, {"marker_opacity": 0.8}],
            )
        finally:
            core_plot_style._FIG_BASE_REGISTRY.pop(id(fig), None)

    def test_apply_plot_style_evicts_dead_weakref_and_tolerates_readonly_traces(
        self,
    ) -> None:
        """Verify stale weakref eviction and read-only trace property resilience."""
        fig_stale = go.Figure()
        with core_plot_style._FIG_BASE_REGISTRY_LOCK:
            core_plot_style._FIG_BASE_REGISTRY[id(fig_stale)] = {
                "weak_ref": None
            }
        core_plot_style.apply_plot_style_to_figure(
            fig_stale, core_plot_style.PlotStyleConfig()
        )
        self.assertNotIn(id(fig_stale), core_plot_style._FIG_BASE_REGISTRY)

        with core_plot_style._FIG_BASE_REGISTRY_LOCK:
            core_plot_style._FIG_BASE_REGISTRY[id(fig_stale)] = {
                "weak_ref": None
            }
            core_plot_style._FIG_BASE_REGISTRY[-999999] = {"weak_ref": None}
        core_plot_style.apply_plot_style_to_figure(
            fig_stale, core_plot_style.PlotStyleConfig(marker_scale=1.1)
        )
        self.assertNotIn(-999999, core_plot_style._FIG_BASE_REGISTRY)
        core_plot_style._FIG_BASE_REGISTRY.pop(id(fig_stale), None)

        tr_scalar = SimpleNamespace(
            mode="lines+markers",
            line=_ReadOnlyLineStub(),
            marker=_ReadOnlyMarkerStub(size=6.0, opacity=0.8),
        )
        tr_seq_none_op = SimpleNamespace(
            mode="markers",
            line=None,
            marker=_ReadOnlyMarkerStub(size=[4.0, 8.0], opacity=None),
        )
        fig_ro = _WeakRefFigStub(
            layout=SimpleNamespace(font=SimpleNamespace(size=13)),
            data=(tr_scalar, tr_seq_none_op),
        )
        scaled = core_plot_style.PlotStyleConfig(
            marker_scale=1.25,
            marker_opacity=0.75,
            line_width_scale=1.2,
            font_scale=1.15,
        )
        try:
            core_plot_style.apply_plot_style_to_figure(fig_ro, scaled)
            self.assertEqual(fig_ro.last_layout_kwargs["font"]["size"], 15)
        finally:
            core_plot_style._FIG_BASE_REGISTRY.pop(id(fig_ro), None)


class TestI18nBranchSaturation(unittest.TestCase):
    """Cover remaining runtime and adapter edge branches in core/i18n.py."""

    def test_ui_lang_helpers_tolerate_missing_streamlit_session(self) -> None:
        """Verify get_ui_lang and set_ui_lang succeed when session_state raises."""
        with patch.object(core_i18n, "st", _RaisingSessionStateModule()):
            self.assertEqual(core_i18n.get_ui_lang(None), "en")
            self.assertEqual(core_i18n.set_ui_lang("de", state=None), "de")

    def test_compile_patterns_skips_regex_compile_failure(self) -> None:
        """Verify _compile_patterns_for_json skips malformed regex safely."""
        raw_catalog = json.dumps(
            {"patterns": {"Channel {0} active": "Kanal {0} aktiv"}}
        )
        core_i18n._compile_patterns_for_json.cache_clear()
        try:
            with patch.object(
                core_i18n.re, "compile", side_effect=re.error("forced")
            ):
                compiled = core_i18n._compile_patterns_for_json(raw_catalog)
            self.assertEqual(compiled, ())
        finally:
            core_i18n._compile_patterns_for_json.cache_clear()

    def test_colon_suffix_and_recursive_fallback_branches(self) -> None:
        """Verify pre-coloned target, multiline raw line, and empty-pattern paths."""
        self.assertEqual(
            core_i18n._format_colon_suffix("Hinweis:", "", "</b>", ":", "de"),
            "Hinweis:</b>",
        )
        pats = core_i18n._get_compiled_patterns("de")
        self.assertEqual(
            core_i18n._tr_single_line(
                "UnmappedAlpha\nUnmappedBeta",
                "de",
                {"Other": "Andere"},
                pats,
                0,
            ),
            "UnmappedAlpha\nUnmappedBeta",
        )
        self.assertEqual(
            core_i18n._tr_single_line(
                "UnmappedSingleToken", "de", {"Other": "Andere"}, (), 0
            ),
            "UnmappedSingleToken",
        )
        self.assertEqual(
            core_i18n._tr_text_recursive(
                "AlphaLine\nBetaLine",
                "de",
                {"AlphaLine": "AlphaZeile"},
                (),
                0,
            ),
            "AlphaZeile\nBetaLine",
        )

        core_i18n._tr_text_cached.cache_clear()
        try:
            with (
                patch.object(core_i18n, "_get_phrase_lookup", return_value={}),
                patch.object(
                    core_i18n, "_get_compiled_patterns", return_value=()
                ),
            ):
                self.assertEqual(
                    core_i18n._tr_text_cached("RawUntranslated", "es"),
                    "RawUntranslated",
                )
        finally:
            core_i18n._tr_text_cached.cache_clear()

    def test_plotly_snapshot_and_localization_defensive_branches(self) -> None:
        """Verify Plotly i18n handles missing layout, broken JSON, and mutated axes."""
        fig_no_layout = _WeakRefFigStub(
            layout=None,
            data=[SimpleNamespace(name="TraceA", marker=None, colorbar=None)],
        )
        snap_none = core_i18n._snapshot_plotly_english_strings(fig_no_layout)
        self.assertIsNone(snap_none["title"])
        self.assertEqual(snap_none["traces"], [{"idx": 0, "name": "TraceA"}])

        fig_err_json = _WeakRefFigStub(
            layout=SimpleNamespace(
                title=None,
                legend=None,
                annotations=[SimpleNamespace(text="")],
                to_plotly_json=lambda: (_ for _ in ()).throw(
                    ValueError("no json")
                ),
            ),
            data=[],
        )
        snap_err = core_i18n._snapshot_plotly_english_strings(fig_err_json)
        self.assertEqual(snap_err["axes"], {})
        self.assertEqual(snap_err["annotations"], [])

        fig_list_json = _WeakRefFigStub(
            layout=SimpleNamespace(
                title=None,
                legend=None,
                annotations=(),
                to_plotly_json=lambda: ["unexpected"],
            ),
            data=[],
        )
        self.assertEqual(
            core_i18n._snapshot_plotly_english_strings(fig_list_json)["axes"],
            {},
        )

        trace_cbar = SimpleNamespace(
            name="Band",
            hovertemplate=None,
            hovertext=None,
            text=None,
            marker=None,
            colorbar=SimpleNamespace(title=SimpleNamespace(text="Power")),
        )
        layout_mut = SimpleNamespace(
            title=SimpleNamespace(text="Settings"),
            legend=None,
            xaxis2=SimpleNamespace(title=SimpleNamespace(text="Time (s)")),
            annotations=[
                SimpleNamespace(text="First"),
                SimpleNamespace(text="Second"),
            ],
            to_plotly_json=lambda: {"xaxis2": {"title": {"text": "Time (s)"}}},
        )
        fig_mut = _WeakRefFigStub(layout=layout_mut, data=[trace_cbar])
        try:
            core_i18n.localize_plotly_figure(fig_mut, lang="de")
            fig_mut.layout.xaxis2 = None
            fig_mut.layout.annotations = [SimpleNamespace(text="First")]
            trace_cbar.colorbar = None
            core_i18n.localize_plotly_figure(fig_mut, lang="zh")
            self.assertIsNone(trace_cbar.colorbar)

            fig_mut.layout.title = None
            core_i18n.localize_plotly_figure(fig_mut, lang="en")
        finally:
            core_i18n._I18N_FIG_BASE_REGISTRY.pop(id(fig_mut), None)

    def test_dg_wrapper_column_config_and_adapter_edge_cases(self) -> None:
        """Verify empty args, dict column_config shapes, and headless adapter."""
        self.assertEqual(
            core_i18n._localize_first_arg((), {}, "body", "de"),
            ((), {}),
        )
        cfg_out = core_i18n._localize_column_config(
            [{"raw_untranslated_id": 1}],
            {
                "hidden_col": None,
                "status_col": {
                    "help": "Settings",
                    "type_config": {"type": "selectbox", "options": None},
                },
            },
            "de",
        )
        self.assertIsNotNone(cfg_out)
        assert cfg_out is not None
        self.assertIsNone(cfg_out["hidden_col"])
        self.assertIsNone(cfg_out["status_col"]["type_config"]["options"])

        captured_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

        def _orig_stub(_self: Any, *args: Any, **kwargs: Any) -> str:
            captured_calls.append((args, kwargs))
            return "ok"

        tabs_wrap = core_i18n._make_dg_wrapper("tabs", _orig_stub)
        df_wrap = core_i18n._make_dg_wrapper("dataframe", _orig_stub)
        with patch.object(core_i18n, "get_ui_lang", return_value="de"):
            self.assertEqual(tabs_wrap(object()), "ok")
            self.assertEqual(
                df_wrap(object(), [{"untranslated_col_xyz": 42}]), "ok"
            )
        self.assertNotIn("column_config", captured_calls[-1][1])

        class _DummyDG:
            markdown = _orig_stub
            pills = None

        with (
            patch.object(core_i18n, "DeltaGenerator", _DummyDG),
            patch.object(core_i18n.st, "_main", None),
        ):
            core_i18n.install_streamlit_i18n_adapter()
            self.assertTrue(hasattr(_DummyDG, core_i18n._ORIG_DG_METHODS_ATTR))
            self.assertNotIn(
                "pills", getattr(_DummyDG, core_i18n._ORIG_DG_METHODS_ATTR)
            )

    def test_render_ui_lang_switcher_readonly_state_and_null_callback(
        self,
    ) -> None:
        """Verify switcher handles read-only session_state and deselected pill."""

        class _ReadOnlySession:
            def __contains__(self, _key: object) -> bool:
                return False

            def get(self, _key: str, default: Any = None) -> Any:
                return default

            def __setitem__(self, _key: str, _val: Any) -> None:
                raise TypeError("immutable state")

        ro_st = SimpleNamespace(
            session_state=_ReadOnlySession(),
            segmented_control=lambda *a, **kw: "en",
        )
        with patch.object(core_i18n, "st", ro_st):
            self.assertEqual(core_i18n.render_ui_lang_switcher("top"), "en")

        backing: dict[str, Any] = {core_i18n.KEY_UI_LANG: "de"}

        def _fake_seg(*_args: Any, **kwargs: Any) -> str:
            backing[core_i18n.KEY_TOP_UI_LANG_WIDGET] = None
            kwargs["on_change"]()
            return backing[core_i18n.KEY_TOP_UI_LANG_WIDGET]

        cb_st = SimpleNamespace(
            session_state=backing,
            segmented_control=_fake_seg,
        )
        with patch.object(core_i18n, "st", cb_st):
            chosen = core_i18n.render_ui_lang_switcher("top")
        self.assertEqual(chosen, "de")
        self.assertEqual(backing[core_i18n.KEY_SB_UI_LANG_WIDGET], "de")

        deselected_st = SimpleNamespace(
            session_state={core_i18n.KEY_UI_LANG: "zh"},
            segmented_control=lambda *a, **kw: None,
        )
        with patch.object(core_i18n, "st", deselected_st):
            self.assertEqual(core_i18n.render_ui_lang_switcher("top"), "zh")

        # Direct inline badge phrase, multiline pattern hit, empty verbatim HTML,
        # dead figure registry sweep, and empty positional arg localization
        badge_phrases = {":green-badge[DirectBadge]": ":green-badge[Direkt]"}
        self.assertEqual(
            core_i18n._tr_single_line(
                "Status :green-badge[DirectBadge]",
                "de",
                badge_phrases,
                (),
                0,
            ),
            "Status :green-badge[Direkt]",
        )
        ml_patterns = core_i18n._compile_patterns_for_json(
            json.dumps({"patterns": {"Channel {0} active": "Kanal {0} aktiv"}})
        )
        self.assertEqual(
            core_i18n._tr_text_recursive(
                "\nChannel 2 active\n", "de", {}, ml_patterns, 0
            ),
            "\nKanal 2 aktiv\n",
        )
        self.assertEqual(core_i18n.escape_verbatim_html(""), "")
        with core_i18n._I18N_FIG_REGISTRY_LOCK:
            core_i18n._I18N_FIG_BASE_REGISTRY[-888888] = {"_fig_ref": None}
        core_i18n._prune_dead_i18n_fig_entries()
        self.assertNotIn(-888888, core_i18n._I18N_FIG_BASE_REGISTRY)
        self.assertEqual(
            core_i18n._localize_first_arg(("",), {}, "label", "de"),
            (("",), {}),
        )


class TestReportExporterBranchSaturation(unittest.TestCase):
    """Cover remaining pruning, badge, HTML, and EMR branches in report_exporter."""

    def test_logo_uri_oserror_fallback_and_non_package_import_guard(
        self,
    ) -> None:
        """Verify unreadable custom logo falls back to bundled data URI."""
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as fh:
            fh.write(b"png")
            bad_logo = fh.name
        real_open = builtins.open

        def _selective_open(file: Any, *args: Any, **kwargs: Any) -> Any:
            if str(file) == bad_logo:
                raise OSError("locked file")
            return real_open(file, *args, **kwargs)

        try:
            core_exporter._LOGO_DATA_URI_CACHE.clear()
            with patch("builtins.open", side_effect=_selective_open):
                uri = core_exporter._resolve_offline_logo_data_uri(bad_logo)
            self.assertTrue(uri.startswith("data:image/"))
        finally:
            os.unlink(bad_logo)

        ns = runpy.run_path(
            str(APP_DIR / "core" / "report_exporter.py"),
            run_name="_report_exporter_script_probe",
        )
        self.assertIn("ClinicalReportExporter", ns)

    def test_build_pruned_dataset_exhaustive_edge_branches(self) -> None:
        """Verify dataset pruning edge cases across timeline, snapshots, and provenance."""
        exporter = core_exporter.ClinicalReportExporter
        self.assertEqual(
            exporter.build_pruned_dataset(
                {"SessionDate": "2025-03-10T09:00:00Z"},
                {},
                None,  # type: ignore[arg-type]
            ),
            {"SessionDate": "2025-03-10T09:00:00Z"},
        )

        # Timeline: non-dict LFPTrendLogs, absent snapshots, EventLogs-only DiagnosticData
        pruned_elogs_only = exporter.build_pruned_dataset(
            {
                "DiagnosticData": {
                    "LFPTrendLogs": None,
                    "EventLogs": [
                        {
                            "DateTime": "2025-03-10T12:00:00",
                            "_source_session_ids": ["", "  ", "SID_1"],
                            "_source_files": ["", "visit1.json"],
                        }
                    ],
                },
                "_session_therapy_by_id": {"OTHER_SID": {"rate": 130.0}},
                "_session_groups_by_id": {"OTHER_SID": {"grp": "A"}},
            },
            {},
            {
                "selected_data": ["LFP Timeline"],
                "lfp_timeline": {
                    "selected_dates": [
                        "2025-03-10T08:30:00",
                        "2025-03-11Tinvalid_clock",
                    ]
                },
            },
        )
        self.assertEqual(
            len(pruned_elogs_only["DiagnosticData"]["EventLogs"]), 1
        )
        self.assertNotIn("_session_therapy_by_id", pruned_elogs_only)
        self.assertNotIn("_session_groups_by_id", pruned_elogs_only)

        # Timeline: invalid hemi value + unmatched date filter -> empty pruned_lfp_logs
        pruned_empty_tl = exporter.build_pruned_dataset(
            {
                "DiagnosticData": {
                    "LFPTrendLogs": {
                        "InvalidHemi": "not_a_dict",
                        "HemisphereLocationDef.Left": {
                            "2025-03-01": [{"DateTime": "2025-03-01T01:00:00Z"}]
                        },
                    }
                }
            },
            {},
            {
                "selected_data": ["LFP Timeline"],
                "lfp_timeline": {"selected_dates": ["2099-01-01"]},
            },
        )
        self.assertNotIn("DiagnosticData", pruned_empty_tl)

        # Timeline provenance with non-list date entry and non-dict record entry
        pruned_mixed_entries = exporter.build_pruned_dataset(
            {
                "DiagnosticData": {
                    "LFPTrendLogs": {
                        "HemisphereLocationDef.Left": {
                            "2025-03-10": "malformed_entries",
                            "2025-03-11": [
                                "malformed_item",
                                {"DateTime": "2025-03-11T02:00:00Z"},
                            ],
                        }
                    }
                }
            },
            {},
            {"selected_data": ["LFP Timeline"]},
        )
        self.assertIn("LFPTrendLogs", pruned_mixed_entries["DiagnosticData"])

        # Standalone LFP Frequency Snapshot Events: missing list, empty df, and fresh sig
        self.assertNotIn(
            "DiagnosticData",
            exporter.build_pruned_dataset(
                {"DiagnosticData": {}},
                {},
                {"selected_data": ["LFP Frequency Snapshot Events"]},
            ),
        )
        pruned_snap_none = exporter.build_pruned_dataset(
            {
                "DiagnosticData": {
                    "LfpFrequencySnapshotEvents": [
                        {
                            "DateTime": "2025-03-10T10:00:00Z",
                            "EventID": "E1",
                            "EventName": "Medication",
                        }
                    ]
                }
            },
            {},
            {"selected_data": ["LFP Frequency Snapshot Events"]},
        )
        self.assertEqual(
            pruned_snap_none["DiagnosticData"]["LfpFrequencySnapshotEvents"],
            [],
        )
        sel_snap_df = pd.DataFrame(
            [
                {
                    "Date Time": "2025-03-10T10:00:00Z",
                    "Event ID": "E1",
                    "Event Name": "Medication",
                }
            ]
        )
        pruned_snap_hit = exporter.build_pruned_dataset(
            {
                "DiagnosticData": {
                    "LfpFrequencySnapshotEvents": [
                        {
                            "DateTime": "2025-03-10T10:00:00Z",
                            "EventID": "E1",
                            "EventName": "Medication",
                        }
                    ]
                }
            },
            {},
            {
                "selected_data": ["LFP Frequency Snapshot Events"],
                "lfp_frequency_snapshot": {"selected_events": sel_snap_df},
            },
        )
        self.assertEqual(
            len(
                pruned_snap_hit["DiagnosticData"]["LfpFrequencySnapshotEvents"]
            ),
            1,
        )

        # Streaming modalities: missing json_key, non-list raw_list, empty companion_lfp,
        # plus BrainSense LFP and Group History missing/unfiltered branches
        pruned_no_key = exporter.build_pruned_dataset(
            {"BrainSenseTimeDomain": []},
            {},
            {"selected_data": ["BrainSense Streaming"]},
        )
        self.assertNotIn("BrainSenseTimeDomain", pruned_no_key)

        pruned_non_list = exporter.build_pruned_dataset(
            {"BrainSenseTimeDomain": "corrupt"},
            {"BrainSense Streaming": "BrainSenseTimeDomain"},
            {"selected_data": ["BrainSense Streaming"]},
        )
        self.assertNotIn("BrainSenseTimeDomain", pruned_non_list)

        pruned_stream_and_companions = exporter.build_pruned_dataset(
            {
                "BrainSenseTimeDomain": [
                    {
                        "FirstPacketDateTime": "2025-03-10T09:00:00Z",
                        "Channel": "ZERO_TWO_LEFT",
                        "TimeDomainData": [1.0, 2.0],
                    }
                ],
                "BrainSenseLfp": [
                    {
                        "FirstPacketDateTime": "2025-04-01T09:00:00Z",
                        "Channel": "ZERO_TWO_LEFT",
                    }
                ],
                "GroupHistory": [{"SessionDate": "2025-03-10T09:00:00Z"}],
            },
            {"BrainSense Streaming": "BrainSenseTimeDomain"},
            {
                "selected_data": [
                    "BrainSense Streaming",
                    "BrainSense LFP",
                    "Group History",
                ],
                "streaming": {
                    "BrainSense Streaming": {
                        "selected_records": pd.DataFrame(
                            [{"Date Time": "2025-03-10T09:00:00Z"}]
                        )
                    }
                },
            },
        )
        self.assertEqual(len(pruned_stream_and_companions["BrainSenseLfp"]), 1)
        self.assertEqual(len(pruned_stream_and_companions["GroupHistory"]), 1)

        pruned_missing_lists = exporter.build_pruned_dataset(
            {
                "BrainSenseTimeDomain": [
                    {
                        "FirstPacketDateTime": "2025-03-10T09:00:00Z",
                        "Channel": "ZERO_TWO_LEFT",
                        "TimeDomainData": [1.0],
                    }
                ],
                "BrainSenseLfp": [
                    {
                        "FirstPacketDateTime": "2099-01-01T00:00:00Z",
                        "Channel": "ZERO_TWO_LEFT",
                    }
                ],
            },
            {"BrainSense Streaming": "BrainSenseTimeDomain"},
            {
                "selected_data": ["BrainSense Streaming"],
                "streaming": {
                    "BrainSense Streaming": {
                        "selected_records": pd.DataFrame(
                            [{"Date Time": "2025-03-10T09:00:00Z"}]
                        )
                    }
                },
            },
        )
        self.assertNotIn("BrainSenseLfp", pruned_missing_lists)

        pruned_null_bslfp_gh = exporter.build_pruned_dataset(
            {"BrainSenseLfp": None, "GroupHistory": None},
            {},
            {"selected_data": ["BrainSense LFP", "Group History"]},
        )
        self.assertNotIn("BrainSenseLfp", pruned_null_bslfp_gh)
        self.assertNotIn("GroupHistory", pruned_null_bslfp_gh)

    def test_readonly_badges_html_report_and_emr_note_branches(self) -> None:
        """Verify config badges, HTML chart error/nested KV, and EMR regimes."""
        exporter = core_exporter.ClinicalReportExporter

        tl_badges = exporter.build_section_readonly_config_badges(
            "LFP Timeline",
            {
                "lfp_timeline": {
                    "selected_dates": [],
                    "selected_events": pd.DataFrame(),
                }
            },
        )
        self.assertNotIn("Selected Dates", dict(tl_badges))
        self.assertEqual(dict(tl_badges)["Event Markers Selected"], "None")

        st_empty_add = exporter.build_section_readonly_config_badges(
            "BrainSense Streaming",
            {
                "streaming": {
                    "BrainSense Streaming": {"selected_additional_info": []}
                }
            },
        )
        self.assertNotIn("Spectral Analyses Enabled", dict(st_empty_add))

        st_badges = exporter.build_section_readonly_config_badges(
            "BrainSense Streaming",
            {
                "streaming": {
                    "BrainSense Streaming": {
                        "selected_denoising_methods": ["ECG Removal"],
                        "ecg_params": {"channel_decisions": {}},
                        "selected_additional_info": [
                            "Cross-Frequency Coupling"
                        ],
                        "pac2d_params": None,
                        "cfc_params": None,
                    }
                }
            },
        )
        st_badge_keys = {k for k, _ in st_badges}
        self.assertIn("PATS ECG Parameters", st_badge_keys)
        self.assertNotIn("Per-Channel ECG Decisions", st_badge_keys)
        self.assertNotIn("2D PAC Comodulogram", st_badge_keys)
        self.assertNotIn("Time-Resolved CFC", st_badge_keys)

        self.assertEqual(
            exporter.build_section_readonly_config_badges(
                "LFP Frequency Snapshot Events", {}
            ),
            [],
        )
        self.assertEqual(
            len(
                exporter.build_section_readonly_config_badges(
                    "BrainSense LFP", {}
                )
            ),
            2,
        )
        self.assertEqual(
            exporter.build_section_readonly_config_badges("Group History", {}),
            [],
        )

        class _BrokenFig:
            def to_plotly_json(self) -> dict[str, Any]:
                return {}

        model_stub = SimpleNamespace(
            patient_info={
                "Identity": {"First Name": "Clara", "Diagnosis": "Unknown"}
            },
            dev_info={},
            akku_info={},
            lead_config_info={},
        )
        with (
            patch.object(
                core_exporter.pio,
                "to_html",
                side_effect=ValueError("chart serialization error"),
            ),
            patch.object(core_exporter, "DataProcessor", object()),
        ):
            html_bytes = exporter.generate_readonly_html_report(
                model=model_stub,
                export_context={"selected_data": ["Impedance"]},
                captured_figures=[
                    {
                        "section": "Impedance",
                        "subsection": "Contact Matrix",
                        "fig": _BrokenFig(),
                    }
                ],
                ui_state={core_i18n.KEY_UI_LANG: "en"},
            )
        html_txt = html_bytes.decode("utf-8")
        self.assertIn("Clara", html_txt)
        self.assertIn("chart serialization error", html_txt)

        # EMR note: sensing=None, empty residency, all operating regimes, and residency error
        emr_model = SimpleNamespace(
            _clinical_sidebar_summary={
                "patient": {"full_name": "Demo Patient"},
                "hardware": {"impedance": {"available": False}},
                "therapy": {
                    "stim_status": "ON",
                    "active_group": {
                        "group_id": "A",
                        "hemispheres": {
                            "Left": {
                                "amp_ma": 2.0,
                                "pw_us": 60,
                                "rate_hz": 130,
                                "circuit": "1- C+",
                                "sensing": None,
                            }
                        },
                    },
                },
            },
            get_clinical_triage_alerts=lambda: {"alerts": []},
        )
        with patch.object(
            core_exporter.DataProcessor,
            "compute_threshold_zone_residency",
            return_value={"hemispheres": {}},
        ):
            note_empty_hz = exporter.generate_emr_clinical_note(
                emr_model,
                export_context={"precomputed_plot_data": {"lfp_timeline": [1]}},
            )
        self.assertNotIn("CHRONIC LFP", note_empty_hz)

        for regime, expected_tag in (
            ("counterfactual_cdbs", "[Open-Loop Reference Overlay]"),
            ("mixed_cdbs_adbs", "[Mixed cDBS / aDBS Overlay]"),
            ("closed_loop_adbs", "- Left (Thr 10.0–20.0 a.u."),
        ):
            with patch.object(
                core_exporter.DataProcessor,
                "compute_threshold_zone_residency",
                return_value={
                    "hemispheres": {
                        "Left": {
                            "operating_regime": regime,
                            "is_simulated": False,
                            "lower_threshold": 10.0,
                            "upper_threshold": 20.0,
                            "threshold_source": "Configured",
                            "daytime_awake": {
                                "pct_above": 20.0,
                                "pct_between": 60.0,
                                "pct_below": 20.0,
                            },
                        }
                    }
                },
            ):
                note_reg = exporter.generate_emr_clinical_note(
                    emr_model,
                    export_context={
                        "precomputed_plot_data": {"lfp_timeline": [1]}
                    },
                )
            self.assertIn(expected_tag, note_reg)

        # Unconfigured Open-Loop cDBS emits descriptive baseline quantiles
        # (never tautological 25%/50%/25%), both with & without medians
        for dn_mod, expect_med, expect_nt in (
            ({"day_median": 15.0, "night_median": 9.0}, True, True),
            ({"day_median": None, "night_median": None}, False, False),
        ):
            with patch.object(
                core_exporter.DataProcessor,
                "compute_threshold_zone_residency",
                return_value={
                    "hemispheres": {
                        "Left": {
                            "operating_regime": "counterfactual_cdbs",
                            "is_simulated": True,
                            "is_unconfigured_baseline": True,
                            "lower_threshold": 10.0,
                            "upper_threshold": 20.0,
                            "threshold_source": (
                                "Baseline Awake Quartiles "
                                "(P25 / P75 — Unconfigured cDBS)"
                            ),
                            "daytime_awake": {
                                "pct_above": 25.0,
                                "pct_between": 50.0,
                                "pct_below": 25.0,
                            },
                            "day_night_modulation": dn_mod,
                        }
                    }
                },
            ):
                note_uncfg = exporter.generate_emr_clinical_note(
                    emr_model,
                    export_context={
                        "precomputed_plot_data": {"lfp_timeline": [1]}
                    },
                )
            self.assertIn("[Open-Loop cDBS — Unconfigured]", note_uncfg)
            self.assertIn("Awake LFP P25–P75 10.0–20.0 a.u.", note_uncfg)
            self.assertNotIn("Above 25.0%", note_uncfg)
            if expect_med:
                self.assertIn("Median 15.0 a.u.", note_uncfg)
            else:
                self.assertNotIn("Median", note_uncfg)
            if expect_nt:
                self.assertIn("Night Median 9.0 a.u.", note_uncfg)
            else:
                self.assertNotIn("Night Median", note_uncfg)

        with patch.object(
            core_exporter.DataProcessor,
            "compute_threshold_zone_residency",
            side_effect=ValueError("invalid timeline series"),
        ):
            note_err = exporter.generate_emr_clinical_note(
                emr_model,
                export_context={"precomputed_plot_data": {"lfp_timeline": [1]}},
            )
        self.assertIn("ACTIVE STIMULATION", note_err)

        emr_imp_ok_model = SimpleNamespace(
            _clinical_sidebar_summary={
                "patient": {"full_name": "Demo Patient"},
                "hardware": {
                    "impedance": {
                        "available": True,
                        "min_mono_ohm": 850,
                        "max_mono_ohm": 1200,
                        "flagged_contacts": [],
                    }
                },
                "therapy": {"stim_status": "ON", "active_group": None},
            },
            get_clinical_triage_alerts=lambda: {
                "alerts": [{"severity": "info", "title": "InfoNote"}]
            },
        )
        note_imp_mcr_tw = exporter.generate_emr_clinical_note(
            emr_imp_ok_model,
            export_context={
                "precomputed_plot_data": {
                    "mcr": {
                        "visit1": {"hemispheres": {"Right": {"ranking": []}}}
                    }
                }
            },
            ui_state={
                "unrelated_ui_key": 1,
                "_tw_table_Custom": [
                    {"Contact": "0", "Effect_mA": 0.0, "SE_mA": 0.0}
                ],
            },
        )
        self.assertIn("850–1,200 Ω", note_imp_mcr_tw)
        self.assertNotIn("InfoNote", note_imp_mcr_tw)


class TestDiagnosticsBranchSaturation(unittest.TestCase):
    """Cover remaining Zero-PHI, trace pruning, skeleton, and webhook branches."""

    def test_redaction_context_and_streamlit_ctx_fallbacks(self) -> None:
        """Verify stale redaction lookups and missing get_script_run_ctx."""
        self.assertEqual(
            core_diag.get_report_sensitive_terms(
                SimpleNamespace(_redaction_ctx_id="missing_ctx_token")  # type: ignore[arg-type]
            ),
            (),
        )
        self.assertEqual(
            core_diag.get_report_sensitive_terms({"report_id": ""}),
            (),
        )
        self.assertEqual(
            core_diag.get_report_sensitive_terms("ERR-NONEXISTENT"),
            (),
        )

        bare_mod = types.ModuleType("bare_scriptrunner")
        with patch.object(
            core_diag.importlib, "import_module", return_value=bare_mod
        ):
            self.assertFalse(core_diag.has_active_streamlit_script_ctx())
            self.assertFalse(core_diag.is_active_streamlit_fragment_rerun())

        self.assertEqual(
            core_diag.normalize_code_path(
                "/opt/lib/python3.11/Custom Libs/helper_mod.py"
            ),
            "<EXTERNAL>/helper_mod.py",
        )

    def test_unicode_chunking_scalar_extraction_and_scrubbing_edges(
        self,
    ) -> None:
        """Verify token limits, chunk budgets, CJK role stripping, and depth caps."""
        self.assertEqual(
            core_diag._split_unicode_and_script_tokens(
                "one two three", limit=2
            ),
            ["one", "two"],
        )
        self.assertEqual(
            core_diag._split_unicode_and_script_tokens(
                "患者Alice医生", limit=2
            ),
            ["患者", "Alice"],
        )

        sink_chunks: set[str] = set()
        self.assertEqual(
            core_diag._collect_long_run_chunks(
                "",
                sink_chunks,
                allow_explicit_subparts=True,
                remaining_budget=4,
            ),
            0,
        )
        self.assertEqual(
            core_diag._collect_long_run_chunks(
                "Q" * 160,
                sink_chunks,
                allow_explicit_subparts=True,
                remaining_budget=1,
            ),
            1,
        )
        self.assertEqual(
            core_diag._collect_long_run_chunks(
                "leadlocationdef." + "z" * 24,
                sink_chunks,
                allow_explicit_subparts=False,
                remaining_budget=4,
            ),
            0,
        )

        sink_scalars: set[str] = set()
        core_diag._extract_scalar_strings("   ", sink_scalars)
        core_diag._extract_scalar_strings("患者李四", sink_scalars)
        core_diag._extract_scalar_strings("患者" + "王" * 130, sink_scalars)
        core_diag._extract_scalar_strings(
            {"nested_a": "TokenOne", "nested_b": "TokenTwo"}, sink_scalars
        )
        core_diag._extract_scalar_strings(98765, sink_scalars)
        self.assertIn("李四", sink_scalars)
        self.assertIn("TokenOne", sink_scalars)

        sink_keyed: set[str] = set()
        core_diag._extract_keyed_identity_map(
            {"d1": {"d2": {"d3": {"First Name": "TooDeep"}}}},
            sink_keyed,
            max_depth=1,
        )
        self.assertNotIn("TooDeep", sink_keyed)

        terms = core_diag.collect_sensitive_terms_from_model(
            SimpleNamespace(
                patient_info=["ListPatientIdentifier"],
                loaded_file_names=[],
                dev_info=None,
                json_data=None,
            )
        )
        self.assertIn("ListPatientIdentifier", terms)

        scrubbed = core_diag.scrub_zero_phi_text(
            "Loaded record for Clara",
            sensitive_terms=("   ", "Clara"),
        )
        self.assertEqual(scrubbed, "Loaded record for <REDACTED_PHI>")

        state_missing_tid: dict[str, Any] = {
            core_diag.KEY_FLIGHT_RECORDER: {
                "rerun_count": 1,
                "seq": 0,
                "breadcrumbs": [],
            },
            "bad_dict_mode": {"nested": 1},
            "bad_list_elem_mode": [{"nested": 2}],
        }
        rec = core_diag.FlightRecorder(state_missing_tid)
        rec.begin_rerun()
        self.assertEqual(rec.export_state()["total_reruns"], 2)
        self.assertTrue(
            bool(
                state_missing_tid[core_diag.KEY_FLIGHT_RECORDER][
                    "session_trace_id"
                ]
            )
        )

    def test_hang_trace_atomic_write_pruning_and_loader_edges(self) -> None:
        """Verify atomic write cleanup, stale hang trace pruning, and validation."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            with patch.dict(os.environ, {"COMMONSENSE_TRACE_DIR": tmp_dir}):
                with (
                    patch.object(
                        core_diag.os, "replace", side_effect=OSError("fail")
                    ),
                    patch.object(
                        Path, "unlink", side_effect=OSError("unlink fail")
                    ),
                ):
                    self.assertIsNone(
                        core_diag._atomic_write_trace_json("x.json", {"ok": 1})
                    )

                now = 2_000_000_000.0
                expired = Path(tmp_dir) / "last_hang_trace_expired.json"
                expired.write_text("{}", encoding="utf-8")
                os.utime(expired, (now - 7200.0, now - 7200.0))

                fresh_paths: list[Path] = []
                for idx in range(4):
                    fp = Path(tmp_dir) / f"last_hang_trace_0{idx}.json"
                    fp.write_text("{}", encoding="utf-8")
                    os.utime(fp, (now - 50.0 + idx, now - 50.0 + idx))
                    fresh_paths.append(fp)

                with patch.object(core_diag.time, "time", return_value=now):
                    core_diag._prune_stale_hang_traces(
                        max_age_sec=3600.0, max_files=2
                    )
                self.assertFalse(expired.exists())
                self.assertFalse(fresh_paths[0].exists())
                self.assertFalse(fresh_paths[1].exists())
                self.assertTrue(fresh_paths[2].exists())
                self.assertTrue(fresh_paths[3].exists())

                with (
                    patch.object(core_diag.time, "time", return_value=now),
                    patch.object(Path, "unlink", side_effect=OSError("busy")),
                ):
                    core_diag._prune_stale_hang_traces(
                        max_age_sec=3600.0, max_files=1
                    )

                expired_busy = Path(tmp_dir) / "last_hang_trace_busy.json"
                expired_busy.write_text("{}", encoding="utf-8")
                os.utime(expired_busy, (now - 7200.0, now - 7200.0))
                with (
                    patch.object(core_diag.time, "time", return_value=now),
                    patch.object(
                        core_diag,
                        "resolve_live_trace_dir",
                        return_value=Path(tmp_dir),
                    ),
                    patch.object(
                        Path, "unlink", side_effect=OSError("busy expired")
                    ),
                ):
                    core_diag._prune_stale_hang_traces(
                        max_age_sec=3600.0, max_files=1
                    )
                self.assertTrue(expired_busy.exists())
                expired_busy.unlink(missing_ok=True)

                with patch.object(
                    Path, "glob", side_effect=OSError("glob err")
                ):
                    core_diag._prune_stale_hang_traces()

                self.assertIsNone(
                    core_diag.load_recent_hang_trace(session_trace_id="---")
                )
                list_trace = Path(tmp_dir) / "last_hang_trace_aa11.json"
                list_trace.write_text("[1, 2, 3]", encoding="utf-8")
                self.assertIsNone(
                    core_diag.load_recent_hang_trace(session_trace_id="aa11")
                )
                mismatch_trace = Path(tmp_dir) / "last_hang_trace_bb22.json"
                mismatch_trace.write_text(
                    json.dumps({"session_trace_id": "other_id"}),
                    encoding="utf-8",
                )
                self.assertIsNone(
                    core_diag.load_recent_hang_trace(session_trace_id="bb22")
                )

        with patch.object(
            core_diag, "resolve_live_trace_dir", return_value=None
        ):
            core_diag._prune_stale_hang_traces()

    def test_dataset_stage_shapes_and_repro_skeleton_edges(self) -> None:
        """Verify structural summaries across non-numeric arrays and partial dicts."""
        ds = core_diag.summarize_dataset_structure(
            SimpleNamespace(
                loaded_file_names=["a.json"],
                data_summary=[],
                is_snapshot_mode=False,
                dev_info={},
                json_data={
                    "LeadConfiguration": [
                        "not_a_dict",
                        {"Model": "UnknownLeadModel"},
                    ]
                },
            )
        )
        self.assertEqual(ds["lead_models"], [])

        td_str = core_diag.summarize_stage_shapes(
            [
                {
                    "CH0": {
                        "TimeDomainData": np.array(["s1", "s2"]),
                        "SampleRateInHz": 250.0,
                    }
                }
            ]
        )
        self.assertEqual(td_str["nan_count"], 0)
        self.assertEqual(td_str["samples_max"], 2)

        df_no_isna = SimpleNamespace(
            shape=(2, 3),
            dtypes=SimpleNamespace(values=["float64"]),
            dtype=None,
            isna=None,
        )
        self.assertEqual(
            core_diag.summarize_stage_shapes(df_no_isna)["shape"], [2, 3]
        )

        df_err_isna = SimpleNamespace(
            shape=(2, 3),
            dtypes=SimpleNamespace(values=["float64"]),
            dtype=None,
            isna=lambda: (_ for _ in ()).throw(TypeError("isna failed")),
        )
        self.assertNotIn(
            "nan_count", core_diag.summarize_stage_shapes(df_err_isna)
        )

        bare_shaped = SimpleNamespace(shape=(4,), dtypes=None, dtype=None)
        self.assertEqual(
            core_diag.summarize_stage_shapes(bare_shaped)["shape"], [4]
        )

        nd_str = core_diag.summarize_stage_shapes(np.array(["x", "y"]))
        self.assertNotIn("nan_count", nd_str)

        burst_map: dict[str, Any] = {
            f"ch_{i}": {"envelope": [1.0, 2.0], "bursts": [1]}
            for i in range(10)
        }
        burst_map["ch_none_env"] = {"fooof": {}, "envelope": None}
        burst_map["ch_empty_env"] = {"envelope": []}
        burst_map["ch_corrupt_tail"] = "not_a_dict"
        b_sum = core_diag.summarize_stage_shapes(burst_map)
        self.assertEqual(b_sum["kind"], "fooof_burst_map")
        self.assertEqual(b_sum["total_bursts"], 10)

        self.assertEqual(core_diag._clean_device_model_enum(None), "B35300")
        self.assertEqual(core_diag._clean_device_model_enum("   "), "B35300")
        self.assertEqual(
            core_diag._rle_packet_sizes([62, "bad_pkt", 62]),
            ([[62, 2]], 124),
        )

        skel = core_diag.build_zero_phi_repro_skeleton(
            SimpleNamespace(
                json_data={
                    "DeviceInformation": {"Final": "corrupt"},
                    "BrainSenseTimeDomain": [
                        {
                            "Channel": "ZERO_TWO_LEFT",
                            "TimeDomainData": [0.1, 0.2],
                            "SampleRateInHz": 250.0,
                        }
                    ],
                    "BrainSenseLfp": ["corrupt", {"LfpData": [1, 2, 3]}],
                    "DiagnosticData": {
                        "LFPTrendLogs": {
                            "HemisphereLocationDef.Left": {"d1": [{}]},
                            "LEFT": {"d2": [{}]},
                        }
                    },
                    "Impedance": [
                        {
                            "ImpedanceStatus": "OK",
                            "Hemisphere": [
                                {
                                    "SessionImpedance": {
                                        "Monopolar": [
                                            {"ResultValue": 1250},
                                            {"ResultValue": "OK"},
                                        ]
                                    }
                                }
                            ],
                        }
                    ],
                }
            )
        )
        self.assertEqual(skel["device_model"], "B35300")
        self.assertEqual(skel["trend_logs"]["days_per_hemi"]["LEFT"], 2)
        self.assertEqual(skel["impedance_visits"][0]["n_high"], 0)

    def test_sanitized_frames_execution_mode_crash_report_and_webhook_edges(
        self,
    ) -> None:
        """Verify external frame PHI redaction, bundle detection, and webhook 200 responses."""
        caught_exc: RuntimeError | None = None
        try:
            exec(  # noqa: S102
                compile(
                    "raise RuntimeError('probe')",
                    "/tmp/patient_mustermann_helper.py",
                    "exec",
                ),
                {},
            )
        except RuntimeError as exc:
            caught_exc = exc
        assert caught_exc is not None

        frames_redacted = core_diag._extract_sanitized_frames(
            caught_exc, sensitive_terms=("Mustermann",)
        )
        self.assertEqual(frames_redacted[-1]["file"], "<REDACTED_PATH>")

        frames_kept = core_diag._extract_sanitized_frames(
            caught_exc, sensitive_terms=("UnrelatedToken",)
        )
        self.assertEqual(
            frames_kept[-1]["file"],
            "<EXTERNAL>/patient_mustermann_helper.py",
        )

        with patch.object(
            core_diag,
            "__file__",
            "/app/deployment/dbs-json/core/diagnostics.py",
        ):
            self.assertEqual(
                core_diag._detect_execution_mode(), "deployment_bundle"
            )

        class _RecorderWithCorruptCrumb:
            def record(self, *_args: Any, **_kwargs: Any) -> None:
                pass

            def export_state(self) -> dict[str, Any]:
                return {
                    "total_reruns": 1,
                    "breadcrumbs": [
                        "corrupted_entry",
                        {
                            "seq": 1,
                            "rerun": 1,
                            "t_rel_s": 0.1,
                            "category": "ui",
                            "action": "Selected Mustermann",
                        },
                    ],
                    "step_data_trail": [],
                }

        model_phi = SimpleNamespace(
            patient_info={"Last Name": "Mustermann"},
            loaded_file_names=[],
            dev_info={},
            data_summary=[],
            is_snapshot_mode=False,
            json_data={},
        )
        rep = core_diag.build_zero_phi_crash_report(
            caught_exc,
            panel="Streaming",
            model=model_phi,
            recorder=_RecorderWithCorruptCrumb(),  # type: ignore[arg-type]
        )
        crumbs = rep["flight_recorder"]["breadcrumbs"]
        self.assertTrue(all(isinstance(c, dict) for c in crumbs))
        self.assertNotIn("Mustermann", json.dumps(rep))

        for body_bytes in (b"OK-PLAIN", b"[1, 2]"):

            class _FakeResp:
                status = 200

                def getheader(self, _name: str) -> None:
                    return None

                def read(self, _limit: int, _b: bytes = body_bytes) -> bytes:
                    return _b

            class _FakeConn:
                def __init__(self, *_a: Any, **_kw: Any) -> None:
                    pass

                def request(self, *_a: Any, **_kw: Any) -> None:
                    pass

                def getresponse(self) -> _FakeResp:
                    return _FakeResp()

                def close(self) -> None:
                    pass

            with patch.object(
                core_diag.http.client, "HTTPSConnection", _FakeConn
            ):
                send_res = core_diag.send_bug_report_webhook(
                    rep, webhook_url="https://relay.example.org/hook"
                )
            self.assertTrue(send_res.ok)
            self.assertEqual(send_res.status_code, 200)


if __name__ == "__main__":
    unittest.main()
