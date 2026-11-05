"""Two-tier plot & marker visual configuration for CommonSense.

Implements industrial-grade configuration layering for both live Streamlit
sessions and compiled standalone bundles (PyInstaller `.app` / `.exe`):
1. Tier 1 (Bundled Read-Only JSON Defaults): `assets/plot_style_defaults.json`,
   parsed once per Python process via `@lru_cache(maxsize=1)`.
2. Tier 2 (External User Override + In-Memory Session State): optional external
   `plot_settings.json` outside `_MEIPASS` (`~/.commonsense/plot_settings.json`
   or `%APPDATA%/CommonSense/plot_settings.json` or portable sidecar next to
   the executable), read once at startup and cached in `st.session_state` with
   zero per-rerun disk I/O.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass, fields
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import sys
import threading
from typing import Any, Mapping, MutableMapping, Sequence
import weakref

from core.asset_loader import resolve_asset_path

KEY_PLOT_STYLE_STATE: str = "_plot_style_config"
KEY_COLORBLIND_SAFE_TOGGLE: str = "ui_colorblind_safe_mode"
_FIG_BASE_STORE: dict[str, Any] = sys.__dict__.setdefault(
    "_commonsense_fig_style_store",
    {"registry": OrderedDict(), "lock": threading.RLock()},
)
_FIG_BASE_REGISTRY: OrderedDict[int, dict[str, Any]] = _FIG_BASE_STORE[
    "registry"
]
_FIG_BASE_REGISTRY_LOCK: threading.RLock = _FIG_BASE_STORE["lock"]

# Nature Methods / Okabe-Ito color-vision-safe qualitative palette on white:
# Deep Blue, Vermilion, Bluish-Teal, Reddish-Purple, Orange-Amber, Sky Blue,
# Dark Slate (replaces low-contrast pale yellow #F0E442), Deep Cyan-Teal.
OKABE_ITO_PALETTE: tuple[str, ...] = (
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#E69F00",
    "#56B4E9",
    "#334155",
    "#0F766E",
)

PLOT_STYLE_PRESETS: tuple[str, ...] = (
    "Compact",
    "Clinical",
    "Presentation",
    "Custom",
)
PLOT_COLORSCALE_OPTIONS: tuple[str, ...] = (
    "Turbo",
    "Viridis",
    "Cividis",
    "Plasma",
    "Inferno",
    "YlGnBu",
)
PLOT_STYLE_PRESET_SCALES: dict[str, dict[str, float]] = {
    "Compact": {
        "marker_scale": 0.85,
        "marker_opacity": 0.84,
        "line_width_scale": 0.92,
        "font_scale": 0.92,
    },
    "Clinical": {
        "marker_scale": 1.00,
        "marker_opacity": 0.88,
        "line_width_scale": 1.00,
        "font_scale": 1.00,
    },
    "Presentation": {
        "marker_scale": 1.18,
        "marker_opacity": 0.92,
        "line_width_scale": 1.25,
        "font_scale": 1.18,
    },
}

_NUMERIC_BOUNDS: dict[str, tuple[float, float]] = {
    "marker_scale": (0.40, 2.20),
    "marker_opacity": (0.35, 1.00),
    "line_width_scale": (0.50, 2.20),
    "font_scale": (0.75, 1.50),
    "fooof_cf_marker_min_px": (2.5, 10.0),
    "fooof_cf_marker_max_px": (4.0, 16.0),
    "fooof_cf_marker_sparse_max_px": (5.0, 18.0),
    "fooof_secondary_marker_px": (2.0, 10.0),
    "fooof_line_width_px": (0.8, 4.0),
    "timeline_line_width_px": (0.8, 4.0),
    "psd_line_width_px": (1.0, 4.5),
    "hover_font_size_px": (9.0, 18.0),
    "base_font_size_px": (9.0, 18.0),
}


def _clamp_float(
    val: Any, default: float, bounds: tuple[float, float]
) -> float:
    """Safely coerce `val` to a finite float clamped within `bounds`."""
    try:
        num = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(num):
        return default
    lo, hi = bounds
    return max(lo, min(hi, num))


@dataclass(frozen=True, slots=True)
class PlotStyleConfig:
    """Immutable plot sizing, palette, and typography tokens."""

    schema_version: int = 1
    preset: str = "Clinical"
    default_colorscale: str = "Turbo"
    colorblind_safe: bool = False
    marker_scale: float = 1.0
    marker_opacity: float = 0.88
    line_width_scale: float = 1.0
    font_scale: float = 1.0
    fooof_cf_marker_min_px: float = 4.2
    fooof_cf_marker_max_px: float = 7.8
    fooof_cf_marker_sparse_max_px: float = 11.0
    fooof_secondary_marker_px: float = 4.2
    fooof_line_width_px: float = 1.5
    timeline_line_width_px: float = 1.5
    psd_line_width_px: float = 2.0
    hover_font_size_px: float = 12.0
    base_font_size_px: float = 12.0

    @classmethod
    def from_mapping(
        cls,
        raw: Mapping[str, Any] | None,
        base: "PlotStyleConfig | None" = None,
    ) -> "PlotStyleConfig":
        """Create a validated `PlotStyleConfig` merged onto `base`."""
        ref = base if base is not None else cls()
        if not isinstance(raw, Mapping):
            return ref
        merged: dict[str, Any] = asdict(ref)
        valid_names = {f.name for f in fields(cls)}
        has_explicit_preset = False
        for key, val in raw.items():
            if key not in valid_names or key == "schema_version":
                continue
            if key == "preset":
                s_val = str(val or "").strip()
                if s_val in PLOT_STYLE_PRESETS:
                    merged["preset"] = s_val
                    has_explicit_preset = True
                continue
            if key == "default_colorscale":
                c_val = str(val or "").strip()
                if c_val in PLOT_COLORSCALE_OPTIONS:
                    merged["default_colorscale"] = c_val
                continue
            if key == "colorblind_safe":
                if isinstance(val, str):
                    merged["colorblind_safe"] = val.strip().lower() in (
                        "1",
                        "true",
                        "yes",
                        "on",
                    )
                else:
                    merged["colorblind_safe"] = bool(val)
                continue
            bounds = _NUMERIC_BOUNDS.get(key, (0.1, 100.0))
            merged[key] = _clamp_float(val, float(merged[key]), bounds)
        if merged["fooof_cf_marker_max_px"] < merged["fooof_cf_marker_min_px"]:
            merged["fooof_cf_marker_max_px"] = merged["fooof_cf_marker_min_px"]
        candidate = cls(**merged)
        inferred = infer_plot_style_preset(candidate)
        if not has_explicit_preset and inferred != candidate.preset:
            merged["preset"] = inferred
            candidate = cls(**merged)
        return candidate

    def to_dict(self) -> dict[str, Any]:
        """Serialize tokens to a JSON-compatible dictionary."""
        return asdict(self)

    def is_default_global_scales(self) -> bool:
        """Return True when global multiplier scales are at unity."""
        return (
            abs(self.marker_scale - 1.0) < 1e-3
            and abs(self.marker_opacity - 0.88) < 1e-3
            and abs(self.line_width_scale - 1.0) < 1e-3
            and abs(self.font_scale - 1.0) < 1e-3
        )

    @property
    def effective_colorscale(self) -> str:
        """Return `'Cividis'` when CVD-safe mode is active, else default."""
        return "Cividis" if self.colorblind_safe else self.default_colorscale

    def cache_token(
        self,
    ) -> tuple[str, bool, float, float, float, float, float]:
        """Compact hashable tuple for cached figure invalidation."""
        return (
            self.default_colorscale,
            bool(self.colorblind_safe),
            round(self.marker_scale, 3),
            round(self.marker_opacity, 3),
            round(self.line_width_scale, 3),
            round(self.font_scale, 3),
            round(self.fooof_cf_marker_max_px, 2),
        )

    def compute_fooof_cf_marker_bounds(
        self,
        n_windows: int,
        include_global_scale: bool = True,
    ) -> tuple[float, float, float]:
        """Compute density-adaptive `(min_px, max_px, secondary_px)` for 2C.

        Automatically shrinks peak markers on long/dense sliding-window streams
        (e.g. 300+ windows) so markers remain legible without blobbing, while
        honoring `marker_scale` and `fooof_cf_marker_max_px`.
        """
        n_eff = max(1, int(n_windows))
        if n_eff <= 40:
            base_max = max(
                self.fooof_cf_marker_max_px,
                min(
                    self.fooof_cf_marker_sparse_max_px,
                    self.fooof_cf_marker_max_px * 1.25,
                ),
            )
            density_damp = 1.0
        elif n_eff <= 110:
            base_max = self.fooof_cf_marker_max_px
            density_damp = 1.0
        else:
            density_damp = max(0.68, (110.0 / float(min(n_eff, 450))) ** 0.26)
            base_max = self.fooof_cf_marker_max_px * density_damp

        min_px = max(2.2, self.fooof_cf_marker_min_px * density_damp)
        max_px = max(min_px + 1.2, base_max)
        sec_px = max(2.2, self.fooof_secondary_marker_px * density_damp)
        scale = self.marker_scale if include_global_scale else 1.0
        return (
            round(min_px * scale, 2),
            round(max_px * scale, 2),
            round(sec_px * scale, 2),
        )


def infer_plot_style_preset(cfg: PlotStyleConfig) -> str:
    """Infer whether `cfg` matches a named preset or `'Custom'`."""
    for name, scales in PLOT_STYLE_PRESET_SCALES.items():
        if (
            abs(cfg.marker_scale - scales["marker_scale"]) <= 0.015
            and abs(cfg.marker_opacity - scales["marker_opacity"]) <= 0.02
            and abs(cfg.line_width_scale - scales["line_width_scale"]) <= 0.015
            and abs(cfg.font_scale - scales["font_scale"]) <= 0.015
        ):
            return name
    return "Custom"


def resolve_user_plot_settings_paths() -> list[Path]:
    """Return candidate external user override paths in priority order."""
    env_override = os.environ.get("COMMONSENSE_PLOT_SETTINGS_PATH", "").strip()
    if env_override:
        return [Path(env_override).expanduser()]

    candidates: list[Path] = []
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        candidates.append(exe_dir / "plot_settings.json")
    else:
        cwd_file = Path.cwd() / "plot_settings.json"
        candidates.append(cwd_file)

    if os.name == "nt":
        appdata = os.environ.get("APPDATA", "").strip()
        base_dir = Path(appdata) if appdata else Path.home()
        candidates.append(base_dir / "CommonSense" / "plot_settings.json")
    else:
        candidates.append(Path.home() / ".commonsense" / "plot_settings.json")
    return candidates


@lru_cache(maxsize=1)
def load_bundled_plot_style_defaults() -> PlotStyleConfig:
    """Load Tier-1 bundled `assets/plot_style_defaults.json` once."""
    asset_path = resolve_asset_path("plot_style_defaults.json")
    try:
        with open(asset_path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        return PlotStyleConfig.from_mapping(raw)
    except (FileNotFoundError, OSError, ValueError, TypeError):
        return PlotStyleConfig()


@lru_cache(maxsize=1)
def load_startup_plot_style_config() -> PlotStyleConfig:
    """Load Tier-1 defaults overlaid with Tier-2 user JSON once per process."""
    defaults = load_bundled_plot_style_defaults()
    for candidate in resolve_user_plot_settings_paths():
        if not candidate.is_file():
            continue
        try:
            with open(candidate, "r", encoding="utf-8") as fh:
                raw = json.load(fh)
            return PlotStyleConfig.from_mapping(raw, base=defaults)
        except (OSError, ValueError, TypeError):
            continue
    return defaults


StateMapping = MutableMapping[str, Any] | MutableMapping[str | int, Any]


def get_active_plot_style(
    state: StateMapping | None = None,
) -> PlotStyleConfig:
    """Return the active session `PlotStyleConfig` from RAM (zero disk I/O)."""
    active_state: StateMapping
    if state is None:
        try:
            import streamlit as st  # pylint: disable=import-outside-toplevel

            active_state = st.session_state
        except Exception:  # pylint: disable=broad-exception-caught
            return load_startup_plot_style_config()
    else:
        active_state = state

    try:
        existing = active_state.get(KEY_PLOT_STYLE_STATE)
    except Exception:  # pylint: disable=broad-exception-caught
        existing = None

    if isinstance(existing, PlotStyleConfig):
        return existing
    if isinstance(existing, Mapping):
        cfg = PlotStyleConfig.from_mapping(
            existing, base=load_bundled_plot_style_config_safe()
        )
        _safe_set_state(active_state, KEY_PLOT_STYLE_STATE, cfg)
        return cfg

    cfg = load_startup_plot_style_config()
    _safe_set_state(active_state, KEY_PLOT_STYLE_STATE, cfg)
    return cfg


def load_bundled_plot_style_config_safe() -> PlotStyleConfig:
    """Safe alias returning Tier-1 bundled defaults."""
    return load_bundled_plot_style_defaults()


def set_active_plot_style(
    cfg: PlotStyleConfig,
    state: StateMapping | None = None,
) -> PlotStyleConfig:
    """Store `cfg` in session RAM so live reruns immediately reflect changes."""
    active_state: StateMapping
    if state is None:
        try:
            import streamlit as st  # pylint: disable=import-outside-toplevel

            active_state = st.session_state
        except Exception:  # pylint: disable=broad-exception-caught
            return cfg
    else:
        active_state = state
    _safe_set_state(active_state, KEY_PLOT_STYLE_STATE, cfg)
    return cfg


def is_colorblind_safe_active(
    state: StateMapping | None = None,
) -> bool:
    """Return True when Colorblind-Safe Mode is active in session state."""
    return bool(get_active_plot_style(state).colorblind_safe)


def set_colorblind_safe_mode(
    enabled: bool,
    state: StateMapping | None = None,
) -> PlotStyleConfig:
    """Update `PlotStyleConfig.colorblind_safe` in session RAM."""
    current = get_active_plot_style(state)
    if bool(current.colorblind_safe) == bool(enabled):
        return current
    updated = PlotStyleConfig.from_mapping(
        {"colorblind_safe": bool(enabled)}, base=current
    )
    return set_active_plot_style(updated, state=state)


def resolve_seeded_colorscale_index(
    widget_key: str,
    options: Sequence[str],
    fallback_palette: str | None = None,
    state: StateMapping | None = None,
) -> int:
    """Seed a per-plot colormap selector from global style without clobbering.

    Follows the 'Global Seeds Default, Local Popover Overrides Win' rule:
    - Before a widget is touched locally, changing `default_colorscale` or
      toggling `colorblind_safe` in the Sidebar updates the widget to the
      effective global palette (`Cividis` when `colorblind_safe=True`).
    - Once a clinician explicitly chooses a different palette inside a plot's
      local popover, that local choice wins for the remainder of the session.
    """
    opts = list(options)
    if not opts:
        return 0
    if state is None:
        try:
            import streamlit as st  # pylint: disable=import-outside-toplevel

            state = st.session_state
        except Exception:  # pylint: disable=broad-exception-caught
            state = None

    cfg = get_active_plot_style(state)
    global_pal = cfg.effective_colorscale
    bundled_pal = load_bundled_plot_style_defaults().default_colorscale

    target_seed = global_pal
    if (
        not cfg.colorblind_safe
        and fallback_palette
        and fallback_palette in opts
        and global_pal == bundled_pal
    ):
        target_seed = fallback_palette
    if target_seed not in opts:
        target_seed = opts[0]

    if state is None:
        return opts.index(target_seed)

    last_global_key = f"_last_global_cmap_{widget_key}"
    seeded_val_key = f"_seeded_val_{widget_key}"

    try:
        has_widget = widget_key in state
    except Exception:  # pylint: disable=broad-exception-caught
        has_widget = False

    if not has_widget:
        _safe_set_state(state, last_global_key, global_pal)
        _safe_set_state(state, seeded_val_key, target_seed)
        return opts.index(target_seed)

    prev_global = state.get(last_global_key)
    seeded_val = state.get(seeded_val_key)
    cur_val = state.get(widget_key)
    if prev_global is not None and global_pal != prev_global:
        if cur_val in (prev_global, seeded_val) and target_seed in opts:
            _safe_set_state(state, widget_key, target_seed)
            _safe_set_state(state, seeded_val_key, target_seed)
            cur_val = target_seed
        _safe_set_state(state, last_global_key, global_pal)
    elif prev_global is None:
        _safe_set_state(state, last_global_key, global_pal)

    if isinstance(cur_val, str) and cur_val in opts:
        return opts.index(cur_val)
    return opts.index(target_seed)


def _safe_set_state(state: StateMapping, key: str, value: Any) -> None:
    """Safely write to Streamlit `session_state` or dict mocks."""
    try:
        state[key] = value
    except (AttributeError, KeyError, RuntimeError, TypeError):
        pass


def _snapshot_figure_base_metrics(fig: Any) -> dict[str, Any]:
    """Capture original trace marker/line sizes once per figure instance."""
    fig_id = id(fig)
    with _FIG_BASE_REGISTRY_LOCK:
        if fig_id in _FIG_BASE_REGISTRY:
            cached = _FIG_BASE_REGISTRY[fig_id]
            wref = cached.get("weak_ref")
            if wref is not None and wref() is fig:
                _FIG_BASE_REGISTRY.move_to_end(fig_id)
                return cached
            _FIG_BASE_REGISTRY.pop(fig_id, None)

    try:
        fig_wref = weakref.ref(fig)
    except TypeError:
        fig_wref = None

    traces_meta: list[dict[str, Any]] = []
    for trace in getattr(fig, "data", ()) or ():
        t_meta: dict[str, Any] = {}
        line_obj = getattr(trace, "line", None)
        if line_obj is not None and hasattr(line_obj, "width"):
            lw = getattr(line_obj, "width", None)
            if isinstance(lw, (int, float)):
                t_meta["line_width"] = float(lw)
        marker_obj = getattr(trace, "marker", None)
        if marker_obj is not None:
            if hasattr(marker_obj, "size"):
                ms: Any = getattr(marker_obj, "size", None)
                if isinstance(ms, (int, float)):
                    t_meta["marker_size"] = float(ms)
                elif hasattr(ms, "tolist"):
                    seq_raw = ms.tolist()
                    if isinstance(seq_raw, list):
                        t_meta["marker_size_seq"] = [
                            float(v) if isinstance(v, (int, float)) else v
                            for v in seq_raw
                        ]
                elif isinstance(ms, (list, tuple)):
                    t_meta["marker_size_seq"] = [
                        float(v) if isinstance(v, (int, float)) else v
                        for v in ms
                    ]
            if hasattr(marker_obj, "opacity"):
                mop = getattr(marker_obj, "opacity", None)
                if isinstance(mop, (int, float)):
                    t_meta["marker_opacity"] = float(mop)
                elif mop is None and (
                    "markers" in str(getattr(trace, "mode", "") or "")
                    or "marker_size" in t_meta
                    or "marker_size_seq" in t_meta
                ):
                    t_meta["marker_opacity_none"] = True
        traces_meta.append(t_meta)

    layout_font = getattr(getattr(fig, "layout", None), "font", None)
    base_font_sz = getattr(layout_font, "size", None)
    meta: dict[str, Any] = {
        "weak_ref": None,
        "n_traces": len(traces_meta),
        "traces": traces_meta,
        "layout_font_size": (
            float(base_font_sz)
            if isinstance(base_font_sz, (int, float))
            else None
        ),
    }

    def _on_fig_gc(unused_ref: Any, fid: int = fig_id) -> None:
        del unused_ref
        with _FIG_BASE_REGISTRY_LOCK:
            if _FIG_BASE_REGISTRY.get(fid) is meta:
                _FIG_BASE_REGISTRY.pop(fid, None)

    try:
        meta["weak_ref"] = weakref.ref(fig, _on_fig_gc)
    except TypeError:
        meta["weak_ref"] = fig_wref

    with _FIG_BASE_REGISTRY_LOCK:
        dead_ids = [
            fid
            for fid, entry in _FIG_BASE_REGISTRY.items()
            if entry.get("weak_ref") is None or entry["weak_ref"]() is None
        ]
        for fid in dead_ids:
            _FIG_BASE_REGISTRY.pop(fid, None)
        if meta["weak_ref"] is not None:
            _FIG_BASE_REGISTRY[fig_id] = meta
    return meta


def apply_plot_style_to_figure(
    fig: Any,
    style: PlotStyleConfig,
    skip_marker_scale: bool = False,
) -> None:
    """Apply marker, opacity, line-width, and font scales idempotently."""
    if fig is None or not hasattr(fig, "update_layout"):
        return

    hover_sz = max(9, round(style.hover_font_size_px * style.font_scale))
    try:
        fig.update_layout(
            hoverlabel=dict(
                namelength=-1,
                bgcolor="rgba(248, 250, 252, 0.96)",
                bordercolor="#cbd5e1",
                font=dict(
                    color="#1e293b",
                    size=hover_sz,
                    family=(
                        "-apple-system, BlinkMacSystemFont, 'Segoe UI', "
                        "Roboto, sans-serif"
                    ),
                ),
            )
        )
    except (AttributeError, TypeError, ValueError, KeyError):
        pass

    if style.is_default_global_scales():
        with _FIG_BASE_REGISTRY_LOCK:
            cached = _FIG_BASE_REGISTRY.get(id(fig))
            if cached is None:
                return
            wref = cached.get("weak_ref")
            if wref is None or wref() is not fig:
                _FIG_BASE_REGISTRY.pop(id(fig), None)
                return

    meta = _snapshot_figure_base_metrics(fig)
    traces = getattr(fig, "data", ()) or ()
    if len(traces) != meta.get("n_traces"):
        with _FIG_BASE_REGISTRY_LOCK:
            _FIG_BASE_REGISTRY.pop(id(fig), None)
        meta = _snapshot_figure_base_metrics(fig)

    op_ratio = style.marker_opacity / 0.88
    for trace, t_meta in zip(traces, meta["traces"]):
        if "line_width" in t_meta:
            try:
                trace.line.width = round(
                    max(0.5, t_meta["line_width"] * style.line_width_scale), 2
                )
            except (AttributeError, TypeError, ValueError):
                pass
        if "marker_opacity" in t_meta:
            try:
                base_op = t_meta["marker_opacity"]
                if abs(style.marker_opacity - 0.88) < 1e-3:
                    trace.marker.opacity = base_op
                elif base_op >= 0.99:
                    trace.marker.opacity = round(style.marker_opacity, 3)
                else:
                    trace.marker.opacity = round(
                        min(1.0, max(0.15, base_op * op_ratio)), 3
                    )
            except (AttributeError, TypeError, ValueError):
                pass
        elif t_meta.get("marker_opacity_none"):
            try:
                trace.marker.opacity = (
                    None
                    if abs(style.marker_opacity - 0.88) < 1e-3
                    else round(style.marker_opacity, 3)
                )
            except (AttributeError, TypeError, ValueError):
                pass
        if not skip_marker_scale:
            if "marker_size" in t_meta:
                try:
                    trace.marker.size = round(
                        max(1.5, t_meta["marker_size"] * style.marker_scale), 2
                    )
                except (AttributeError, TypeError, ValueError):
                    pass
            elif "marker_size_seq" in t_meta:
                try:
                    trace.marker.size = [
                        round(max(1.5, v * style.marker_scale), 2)
                        if isinstance(v, (int, float))
                        else v
                        for v in t_meta["marker_size_seq"]
                    ]
                except (AttributeError, TypeError, ValueError):
                    pass

    if abs(style.font_scale - 1.0) >= 1e-3 or meta["layout_font_size"]:
        base_f = meta["layout_font_size"] or style.base_font_size_px
        try:
            fig.update_layout(
                font=dict(size=max(9, round(base_f * style.font_scale)))
            )
        except (AttributeError, TypeError, ValueError, KeyError):
            pass
