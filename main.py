"""Application entry point for the CommonSense DBS Analytics Platform."""

import ast
import importlib
import os
import sys

_APP_DIR = os.path.abspath(os.path.dirname(__file__))
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

_HOT_RELOAD_DAG = (
    "core.config",
    "core.asset_loader",
    "core.i18n",
    "core.plot_style",
    "core.session_store",
    "core.diagnostics",
    "core.report_exporter",
    "core",
    "dsp.primitives",
    "dsp.pats",
    "dsp.stim_artifact_remover",
    "dsp.fooof_analyzer",
    "dsp.timeline",
    "dsp.streaming",
    "dsp.fooof_bursts",
    "dsp.pac_cfc",
    "dsp.time_frequency",
    "dsp.monopolar_review",
    "dsp.device_lead",
    "dsp",
    "views.timeline_view",
    "views.streaming_view",
    "views.time_frequency_view",
    "views.fooof_bursts_view",
    "views.pac_cfc_view",
    "views.monopolar_review_view",
    "views.device_lead_view",
    "views",
    "processor",
    "model",
    "view",
    "controller",
)

_GHOST_LEGACY_MODULES = (
    "config",
    "asset_loader",
    "session_store",
    "report_exporter",
    "fooof_analyzer",
    "pats",
    "stim_artifact_remover",
)


def _is_in_memory_module_stale(mod: object, mod_file: str) -> bool:
    """Check if an already-imported module predates current on-disk symbols."""
    try:
        with open(mod_file, "r", encoding="utf-8") as fh:
            tree = ast.parse(fh.read(), filename=mod_file)
    except OSError:
        return True
    mod_dict = getattr(mod, "__dict__", {})
    for stmt in tree.body:
        if isinstance(
            stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ):
            if stmt.name not in mod_dict:
                return True
        elif isinstance(stmt, ast.ImportFrom):
            for alias in stmt.names:
                bound = alias.asname or alias.name
                if bound != "*" and bound not in mod_dict:
                    return True
        elif isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    if target.id not in mod_dict:
                        return True
                    if (
                        target.id == "FOOOF_ANALYZER_API_VERSION"
                        and isinstance(stmt.value, ast.Constant)
                        and mod_dict.get(target.id) != stmt.value.value
                    ):
                        return True
    return False


def sync_hot_reload_modules() -> None:
    """Reload stale companion modules in long-lived Streamlit servers."""
    importlib.invalidate_caches()
    for ghost_name in _GHOST_LEGACY_MODULES:
        ghost_mod = sys.modules.get(ghost_name)
        if ghost_mod is not None:
            ghost_file = getattr(ghost_mod, "__file__", None)
            if not ghost_file or not os.path.isfile(ghost_file):
                sys.modules.pop(ghost_name, None)

    mtime_map: dict[str, int] | None = sys.__dict__.get(
        "_commonsense_mtime_map"
    )
    if mtime_map is None:
        mtime_map = {}
        sys.__dict__["_commonsense_mtime_map"] = mtime_map

    any_reloaded = False
    for mod_name in _HOT_RELOAD_DAG:
        mod = sys.modules.get(mod_name)
        if mod is None:
            continue
        mod_file = getattr(mod, "__file__", None)
        if not mod_file or not os.path.isfile(mod_file):
            sys.modules.pop(mod_name, None)
            mtime_map.pop(mod_name, None)
            any_reloaded = True
            continue
        disk_mtime = os.stat(mod_file).st_mtime_ns
        prev_mtime = mtime_map.get(mod_name)
        is_stale = (
            _is_in_memory_module_stale(mod, mod_file)
            if prev_mtime is None
            else prev_mtime != disk_mtime
        )
        if any_reloaded or is_stale:
            spec = getattr(mod, "__spec__", None)
            if spec is not None and getattr(spec, "loader", None) is not None:
                mod = importlib.reload(mod)
            else:
                sys.modules.pop(mod_name, None)
                mod = importlib.import_module(mod_name)
            any_reloaded = True
        mtime_map[mod_name] = disk_mtime

    for short_name in ("fooof_analyzer", "pats", "stim_artifact_remover"):
        full_name = f"dsp.{short_name}"
        if full_name in sys.modules:
            sys.modules[short_name] = sys.modules[full_name]


sync_hot_reload_modules()

from controller import DataController  # pylint: disable=wrong-import-position
from core.diagnostics import (  # pylint: disable=wrong-import-position
    FlightRecorder,
    build_zero_phi_crash_report,
    has_active_streamlit_script_ctx,
    is_passthrough_control_exception,
)
from model import DataModel  # pylint: disable=wrong-import-position
from view import DataView  # pylint: disable=wrong-import-position


def main():
    """Initialize MVC state and execute the CommonSense Streamlit app."""
    model = DataModel()
    view = DataView()
    try:
        controller = DataController(model=model, view=view)
        controller.run()
    except Exception as exc:  # pylint: disable=broad-exception-caught
        if (
            is_passthrough_control_exception(exc)
            or not has_active_streamlit_script_ctx()
        ):
            raise
        import streamlit as st  # pylint: disable=import-outside-toplevel

        report = build_zero_phi_crash_report(
            exc,
            panel="Application Startup",
            scope="global",
            model=model,
            recorder=FlightRecorder(st.session_state),
            is_demo=bool(st.session_state.get("_use_demo_file", False)),
        )
        view.display_clinical_error_boundary_card(
            report, key_suffix="global_startup"
        )


if __name__ == "__main__":
    main()
