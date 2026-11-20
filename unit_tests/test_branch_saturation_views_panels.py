"""Branch Saturation Test Suite for View & Panel Mixins (Shard 5).

Exercises edge-case rendering, callback sync, clinical fallback modes,
and interactive widget branches across:
- views/pac_cfc_view.py
- views/time_frequency_view.py
- views/fooof_bursts_view.py
- views/monopolar_review_view.py
- views/device_lead_view.py
- view.py
"""

# pylint: disable=protected-access,too-many-lines,too-many-public-methods

from __future__ import annotations

import copy
import io
import logging
import sys
from typing import Any
import unittest
from unittest.mock import MagicMock, patch

from core.i18n import set_ui_lang
from core.plot_style import (
    KEY_COLORBLIND_SAFE_TOGGLE,
    get_active_plot_style,
    set_colorblind_safe_mode,
)
from model import DataProcessor
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import view as view_mod
from view import DataView
import views.device_lead_view as device_lead_mod
import views.monopolar_review_view as mcr_mod


class _DummyCtx:
    """Minimal context manager for mocked Streamlit containers/columns/tabs."""

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def __getattr__(self, name: str):
        del name
        return lambda *_args, **_kwargs: None


class _MockAgGridResponse(dict):
    """AgGrid response shim supporting both dict access and .grid_response."""

    def __init__(self, selected_rows, grid_response=None):
        super().__init__(selected_rows=selected_rows)
        self.grid_response = grid_response


class _SessionStateDict(dict):
    """In-memory session_state dict supporting attribute and item access."""

    def __getattr__(self, name: str):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name: str, value) -> None:
        if name.startswith("_") and name == "_fail_key":
            super().__setattr__(name, value)
            return
        self[name] = value


class _BrokenStateDict(_SessionStateDict):
    """Session-state dict whose __setitem__ raises TypeError on target key."""

    def __init__(self, fail_key: str, *args, **kwargs):
        super().__init__(*args, **kwargs)
        object.__setattr__(self, "_fail_key", fail_key)

    def __setitem__(self, key, value):
        if key == object.__getattribute__(self, "_fail_key"):
            raise TypeError("read-only state slot")
        super().__setitem__(key, value)


def _shim_selectbox(label, options=(), index=0, **kwargs):
    """Bare-mode st.selectbox shim backed by st.session_state."""
    del label
    opts = list(options)
    key = kwargs.get("key")
    if key and key in st.session_state:
        return st.session_state[key]
    val = (
        opts[index]
        if opts and index is not None and index < len(opts)
        else None
    )
    if key:
        st.session_state[key] = val
    return val


def _shim_segmented_control(label, options=(), default=None, **kwargs):
    """Bare-mode st.segmented_control shim backed by st.session_state."""
    del label
    opts = list(options)
    key = kwargs.get("key")
    if key and key in st.session_state:
        return st.session_state[key]
    val = default if default is not None else (opts[0] if opts else None)
    if key:
        st.session_state[key] = val
    return val


def _shim_radio(label, options=(), index=0, **kwargs):
    """Bare-mode st.radio shim backed by st.session_state."""
    return _shim_selectbox(label, options=options, index=index, **kwargs)


def _shim_slider(label, min_value=None, max_value=None, value=None, **kwargs):
    """Bare-mode st.slider shim backed by st.session_state."""
    del label, max_value
    key = kwargs.get("key")
    if key and key in st.session_state:
        return st.session_state[key]
    val = value if value is not None else min_value
    if key:
        st.session_state[key] = val
    return val


def _shim_toggle(label, value=False, **kwargs):
    """Bare-mode st.toggle shim backed by st.session_state."""
    del label
    key = kwargs.get("key")
    if key and key in st.session_state:
        return bool(st.session_state[key])
    if key:
        st.session_state[key] = bool(value)
    return bool(value)


def _shim_checkbox(label, value=False, **kwargs):
    """Bare-mode st.checkbox shim backed by st.session_state."""
    return _shim_toggle(label, value=value, **kwargs)


def _shim_multiselect(label, options=(), default=None, **kwargs):
    """Bare-mode st.multiselect shim backed by st.session_state."""
    del label, options
    key = kwargs.get("key")
    if key and key in st.session_state:
        return list(st.session_state[key])
    val = list(default) if default is not None else []
    if key:
        st.session_state[key] = list(val)
    return val


def _shim_pills(label, options=(), default=None, **kwargs):
    """Bare-mode st.pills shim backed by st.session_state."""
    del label
    opts = list(options) if options is not None else []
    fmt = kwargs.get("format_func")
    if callable(fmt):
        for o_it in opts:
            fmt(o_it)
    key = kwargs.get("key")
    if kwargs.get("selection_mode") == "multi":
        if (
            key
            and key in st.session_state
            and isinstance(st.session_state[key], (list, tuple))
        ):
            val = [x for x in st.session_state[key] if x in opts]
        elif isinstance(default, (list, tuple)):
            val = [x for x in default if x in opts]
        else:
            val = []
        if key:
            st.session_state[key] = list(val)
        return list(val)
    return _shim_segmented_control("", options=opts, default=default, **kwargs)


def _shim_number_input(
    label, min_value=None, max_value=None, value=0.0, **kwargs
):
    """Bare-mode st.number_input shim backed by st.session_state."""
    del label, max_value
    key = kwargs.get("key")
    if key and key in st.session_state:
        return st.session_state[key]
    val = value if value is not None else (min_value or 0.0)
    if key:
        st.session_state[key] = val
    return val


class _ViewTestBase(unittest.TestCase):
    """Shared clean session-state and bare-mode widget fixture."""

    def setUp(self) -> None:
        self._st_logger = logging.getLogger(
            "streamlit.runtime.scriptrunner_utils.script_run_context"
        )
        self._prev_level = self._st_logger.level
        self._st_logger.setLevel(logging.ERROR)

        self._state = _SessionStateDict()
        self._patches: list[Any] = [
            patch.object(st, "session_state", self._state),
            patch.object(st, "selectbox", side_effect=_shim_selectbox),
            patch.object(
                st, "segmented_control", side_effect=_shim_segmented_control
            ),
            patch.object(st, "pills", side_effect=_shim_pills),
            patch.object(st, "radio", side_effect=_shim_radio),
            patch.object(st, "slider", side_effect=_shim_slider),
            patch.object(st, "toggle", side_effect=_shim_toggle),
            patch.object(st, "checkbox", side_effect=_shim_checkbox),
            patch.object(st, "multiselect", side_effect=_shim_multiselect),
            patch.object(st, "number_input", side_effect=_shim_number_input),
            patch.object(
                st,
                "columns",
                side_effect=lambda spec, **kw: [
                    _DummyCtx()
                    for _ in range(spec if isinstance(spec, int) else len(spec))
                ],
            ),
            patch.object(
                st,
                "tabs",
                side_effect=lambda labels, **kw: [_DummyCtx() for _ in labels],
            ),
            patch.object(
                st, "expander", side_effect=lambda *a, **kw: _DummyCtx()
            ),
            patch.object(
                st, "container", side_effect=lambda *a, **kw: _DummyCtx()
            ),
            patch.object(st, "button", return_value=False),
            patch.object(st, "plotly_chart"),
        ]
        for p in self._patches:
            p.start()
        set_colorblind_safe_mode(False)

    def tearDown(self) -> None:
        set_colorblind_safe_mode(False)
        for p in reversed(self._patches):
            p.stop()
        self._st_logger.setLevel(self._prev_level)


class TestPacCfcViewBranchSaturation(_ViewTestBase):
    """100% statement and branch coverage for views/pac_cfc_view.py."""

    def test_cfc_colormaps_and_settings_validation_branches(self) -> None:
        dv = DataView()
        set_colorblind_safe_mode(True)
        self.assertEqual(dv._resolve_cfc_sequential_cmap("Clinical"), "Cividis")
        self.assertEqual(dv._resolve_cfc_sequential_cmap("Viridis"), "Viridis")
        self.assertEqual(dv._resolve_cfc_bar_cmap("Clinical"), "Cividis")
        self.assertEqual(dv._resolve_cfc_diverging_cmap(), dv._CVD_DIV_CMAP)

        set_colorblind_safe_mode(False)
        self.assertEqual(
            dv._resolve_cfc_sequential_cmap(""), dv._CLINICAL_SEQ_CMAP
        )
        self.assertEqual(dv._resolve_cfc_bar_cmap("Viridis"), "Viridis")

        # Quick-select hi_btn_0 + equal min/max invalid band
        st.session_state["cfc_test_hi_btn_0"] = True
        st.session_state["cfc_test_freq_band_1"] = [15, 15]
        cfg_eq = dv.display_cfc_settings("cfc_test")
        self.assertFalse(cfg_eq["valid"])
        self.assertEqual(st.session_state["cfc_test_freq_band_2"], [13, 30])

        # Overlapping low and high frequency bands
        st.session_state.clear()
        st.session_state["cfc_ov_freq_band_1"] = [13, 30]
        st.session_state["cfc_ov_freq_band_2"] = [25, 60]
        cfg_ov = dv.display_cfc_settings("cfc_ov")
        self.assertFalse(cfg_ov["valid"])

    def test_2d_pac_comodulogram_edge_cases_and_multi_session_average(
        self,
    ) -> None:
        dv = DataView()
        figs: list[go.Figure] = []

        # Non-empty dict with no valid individual records -> early return
        dv.display_2d_pac_comodulogram({"individual": [{"pac_matrix": None}]})

        # Single-session AAC with raw_max_mi == 0.0 and 1-bin profile
        p_grid = np.array([10.0, 20.0])
        a_grid = np.array([60.0, 80.0])
        mat = np.array([[0.0, 0.005], [-0.005, 0.025]])
        aac_single = {
            "individual": [
                {
                    "key": "2025-02-10|Rec 1",
                    "channel": "0-2-Left",
                    "method": "aac",
                    "phase_grid": p_grid,
                    "amp_grid": a_grid,
                    "pac_matrix": mat,
                    "max_pac_val": 0.0,
                    "raw_max_mi": 0.0,
                    "max_phase_freq": 20.0,
                    "max_amp_freq": 80.0,
                    "stim_hz": 61.0,
                    "peak_phase_dist": [0.1],
                    "phase_centers_deg": [0.0],
                }
            ]
        }
        set_colorblind_safe_mode(True)
        with patch.object(
            st, "plotly_chart", side_effect=lambda f, *a, **k: figs.append(f)
        ):
            dv.display_2d_pac_comodulogram(aac_single, key_prefix="aac1")
        self.assertEqual(len(figs), 2)
        self.assertEqual(len(figs[1].data), 1)
        hm_pac = next(
            tr_o
            for tr_o in figs[0].data
            if getattr(tr_o, "z", None) is not None
        )
        z_pac = np.asarray(hm_pac.z, dtype=float)
        peak_flat = int(np.nanargmax(z_pac))
        pk_row, pk_col = divmod(peak_flat, z_pac.shape[1])
        self.assertAlmostEqual(float(hm_pac.x[pk_col]), 20.0, places=3)
        self.assertAlmostEqual(float(hm_pac.y[pk_row]), 80.0, places=3)
        self.assertAlmostEqual(float(np.nanmax(z_pac)), 0.025, places=5)
        self.assertIn("Hz", str(figs[0].layout.xaxis.title.text or ""))
        self.assertIn("Hz", str(figs[0].layout.yaxis.title.text or ""))

        # Low-edge stim reference near peak (ref_y_frac < 0.12 & |ref_f - max_af| <= 0.12*span)
        aac_low_ref = copy.deepcopy(aac_single)
        aac_low_ref["individual"][0]["max_amp_freq"] = 61.5
        aac_low_ref["individual"][0]["pac_matrix"] = np.array(
            [[0.005, 0.028], [0.0, 0.002]]
        )
        figs_low: list[go.Figure] = []
        with patch.object(
            st,
            "plotly_chart",
            side_effect=lambda f, *a, **k: figs_low.append(f),
        ):
            dv.display_2d_pac_comodulogram(aac_low_ref, key_prefix="aac_low")
        self.assertEqual(len(figs_low), 2)
        self.assertTrue(
            any(
                "61 Hz" in str(a.text or "")
                for a in figs_low[0].layout.annotations
            )
        )

        # Dual-threshold paired 2 Hz overlay metadata branch (256-pt FFT)
        dual_overlay = DataProcessor.extract_paired_brainsense_lfp_for_channel(
            rec={
                "FirstPacketDateTime": "2025-04-15T10:00:00.000Z",
                "Channel": "ONE_THREE_LEFT",
                "SampleRateInHz": 250.0,
                "TimeDomainData": [0.1] * 250,
            },
            lfp_records=[
                {
                    "FirstPacketDateTime": "2025-04-15T10:00:00.000Z",
                    "Channel": "ONE_THREE_LEFT",
                    "SampleRateInHz": 2.0,
                    "TherapySnapshot": {
                        "Left": {
                            "StreamingAdaptiveMode": "DUAL_THRESHOLD",
                            "FrequencyInHertz": 19.53,
                            "RateInHertz": 125.0,
                            "PulseWidthInMicroSecond": 60,
                        }
                    },
                    "LfpData": [
                        {
                            "Seq": 0,
                            "TicksInMses": 0,
                            "Left": {"LFP": 420.0, "mA": 2.0},
                        },
                        {
                            "Seq": 1,
                            "TicksInMses": 500,
                            "Left": {"LFP": 410.0, "mA": 2.0},
                        },
                    ],
                }
            ],
            ch_key="1-3-Left",
        )
        self.assertEqual(dual_overlay["fft_size"], 256)
        self.assertEqual(
            dual_overlay["threshold_mode_label"],
            "Dual Threshold (256-pt FFT · Δf 0.98 Hz)",
        )

        # Multi-session average:
        # Case A: selected lazy stub + single session per contact
        rec_a1 = {
            "key": "2025-02-10|S1",
            "channel": "Rec1 - 0-2-Left",
            "method": "aac",
            "phase_grid": p_grid,
            "amp_grid": a_grid,
            "pac_matrix": mat,
            "max_pac_val": 0.12,
            "z_score_norm": True,
        }
        rec_stub = {
            "key": "2025-02-10|Stub",
            "channel": "Rec2 - 0-2-Left",
            "_lazy_stub": True,
            "pac_matrix": None,
        }

        def _select_all_editor(df_in, *args, **kwargs):
            del args, kwargs
            out = df_in.copy()
            out["Include in Average?"] = True
            return out

        with patch.object(st, "data_editor", side_effect=_select_all_editor):
            dv.display_2d_pac_comodulogram(
                {"individual": [rec_a1, rec_stub]}, key_prefix="m_stub"
            )

        # Case B: >=2 sessions on same contact for AAC and PPC
        figs.clear()
        rec_a2 = dict(rec_a1, key="2025-02-11|S2")
        rec_p1 = {
            "key": "2025-02-10|P1",
            "channel": "1-3-Right",
            "method": "ppc",
            "phase_grid": p_grid,
            "amp_grid": a_grid,
            "pac_matrix": np.abs(mat) + 0.1,
            "max_pac_val": 0.25,
            "z_score_norm": False,
        }
        rec_p2 = dict(rec_p1, key="2025-02-11|P2")
        with (
            patch.object(st, "data_editor", side_effect=_select_all_editor),
            patch.object(
                st,
                "plotly_chart",
                side_effect=lambda f, *a, **k: figs.append(f),
            ),
        ):
            dv.display_2d_pac_comodulogram(
                {"individual": [rec_a1, rec_a2, rec_p1, rec_p2]},
                key_prefix="m_avg",
            )
        avg_titles = [str(f.layout.title.text or "") for f in figs]
        self.assertTrue(any("Multi-Session Average" in t for t in avg_titles))

    def test_cfc_heatmap_nan_phase_1d_ppc_and_invalid_gap_entry(self) -> None:
        dv = DataView()
        figs: list[go.Figure] = []

        pac_nan_phase = [
            {
                "key": "RecA",
                "channel": "0-2-Left",
                "method": "pac",
                "cfc": np.ones((4, 6)) * 0.05,
                "t": np.array([0.0, 1.0, 2.0, 3.0]),
                "low_freq": (13, 30),
                "high_freq": (60, 120),
                "preferred_phase_deg": [np.nan, np.nan, np.nan, np.nan],
                "gap_windows": [
                    "invalid_gap",
                    (1.0, 1.5),
                    {"wall_start_s": 2.0, "wall_end_s": 2.0},
                ],
            }
        ]
        ppc_1d = [
            {
                "key": "RecB",
                "channel": "1-3-Right",
                "method": "ppc",
                "cfc": np.array([0.15, 0.25, 0.20, 0.30]),
                "t": np.array([0.0, 1.0, 2.0, 3.0]),
                "low_freq": (8, 12),
                "high_freq": (20, 30),
                "nm_ratio": 2,
            }
        ]
        with patch.object(
            st, "plotly_chart", side_effect=lambda f, *a, **k: figs.append(f)
        ):
            dv.display_cfc_heatmap(pac_nan_phase, key_prefix="cfc_nan")
            dv.display_cfc_heatmap(ppc_1d, key_prefix="cfc_1d_ppc")
        self.assertEqual(len(figs), 2)
        self.assertIn("Phase Locking", str(figs[1].layout.yaxis.title.text))
        ppc_y = [
            [float(v) for v in tr_o.y if v is not None]
            for tr_o in figs[1].data
            if getattr(tr_o, "y", None) is not None
        ]
        self.assertTrue(
            any(
                len(arr) == 4 and np.allclose(arr, [0.15, 0.25, 0.20, 0.30])
                for arr in ppc_y
            )
        )
        self.assertTrue(
            any(
                float(getattr(sh, "x0", -1.0)) == 1.0
                and float(getattr(sh, "x1", -1.0)) == 1.5
                for sh in (figs[0].layout.shapes or [])
            )
        )


class TestTimeFrequencyViewBranchSaturation(_ViewTestBase):
    """100% statement and branch coverage for views/time_frequency_view.py."""

    def test_helpers_and_spectrogram_overlap_clamp(self) -> None:
        dv = DataView()
        prefix, sub = dv._format_empirical_band_peak_prefix((13.0, 35.0), 18.0)
        self.assertEqual(prefix, "Extended Beta Peak (13–35 Hz)")
        self.assertIn("Low-Beta", sub)

        lbl = dv._format_channel_display_label(
            "ZERO_TWO_LEFT [Pass 1]", key="Rec1"
        )
        self.assertIn("[Pass 1]", lbl)
        self.assertIn("Rec1", lbl)

        # prev_nperseg_key == curr_nperseg (256), but overlap_key > 255
        st.session_state["tf_ov_spectral_window_brainsense_stream"] = 256
        st.session_state["tf_ov_prev_nperseg_brainsense_stream"] = 256
        st.session_state["tf_ov_overlap_window_brainsense_stream"] = 500
        cfg = dv.display_spectrogram_settings("tf_ov")
        self.assertEqual(
            st.session_state["tf_ov_overlap_window_brainsense_stream"], 255
        )
        self.assertLessEqual(cfg["noverlap"], 255)

        sc_off = dv.display_scalogram_settings("sc_off")
        self.assertEqual(sc_off["interval"], 0)
        st.session_state["sc_on_scalogram_smooth_window"] = 5
        sc_on = dv.display_scalogram_settings("sc_on")
        self.assertEqual(sc_on["interval"], 5)

    def test_time_frequency_map_decimation_seams_fooof_and_nan_branches(
        self,
    ) -> None:
        dv = DataView()
        figs: list[go.Figure] = []

        t_dense = np.linspace(0.0, 20.0, 800)
        f_grid = np.linspace(1.0, 50.0, 25)
        sxx_dense = np.ones((25, 800), dtype=float) * 2.0
        sxx_dense[9, :] = (
            18.0  # Inject prominent beta peak at f_grid[9] ~19.4 Hz
        )
        sxx_dense[:, 10:20] = np.nan

        rec_dense = {
            "key": "2025-02-10|Rec 1",
            "channel": "0-2-Left",
            "f": f_grid,
            "t": t_dense,
            "Sxx": sxx_dense,
            "concatenated_seams_sec": [5.0, 12.0],
            "stitched_recording_starts": [
                {
                    "raw_t_sec": 5.0,
                    "rec_label": "Rec 2",
                    "short_time": "09:15",
                    "inter_gap_s": 8.5,
                },
                {
                    "raw_t_sec": 12.0,
                    "rec_label": "Rec 3",
                    "short_time": "",
                    "inter_gap_s": 3.0,
                },
            ],
        }
        fooof_list = [
            "non_dict_ignored",
            {
                "key": "2025-02-10|Rec 1",
                "channel": "0-2-Left",
                "fooof_global": {"success": True},
                "beta_peak": {"cf": 20.0},
                "sliding_win_sec": 2.0,
                "trend_all_t": [0.5, 8.0],
                "trend_all_cf": [19.0, 21.0],
                "trend_t": [],
                "trend_cf": [],
                "trend_pw": [],
            },
        ]
        rec_gap_fooof = {
            "key": "2025-02-10|Rec 1",
            "channel": "0-2-Left",
            "f": f_grid,
            "t": np.linspace(0.0, 12.0, 60),
            "Sxx": np.ones((25, 60), dtype=float),
            "gap_windows": [
                {
                    "wall_start_s": 5.0,
                    "wall_end_s": 7.0,
                    "missing_s": 2.0,
                    "kind": "packet_drop",
                },
                {
                    "wall_start_s": 99.0,
                    "wall_end_s": 100.0,
                    "missing_s": 1.0,
                    "kind": "packet_drop",
                },
            ],
        }
        rec_all_nan = {
            "key": "RecNan",
            "channel": "1-3-Left",
            "f": np.array([0.2, 55.0]),
            "t": np.array([0.0, 1.0, 2.0]),
            "Sxx": np.full((2, 3), np.nan),
        }
        rec_mismatch = {
            "key": "RecMis",
            "channel": "1-3-Right",
            "f": np.array([10.0, 20.0, 30.0]),
            "t": np.array([0.0, 1.0, 2.0]),
            "Sxx": np.zeros((2, 3)),
        }

        with patch.object(
            st, "plotly_chart", side_effect=lambda f, *a, **k: figs.append(f)
        ):
            dv.display_brainsense_time_frequency_map(
                [rec_dense],
                fooof_data=fooof_list,
                target_band=None,
                key_prefix="tf_dense",
            )
            dv.display_brainsense_time_frequency_map(
                [rec_gap_fooof],
                fooof_data=[
                    {
                        "key": "2025-02-10|Rec 1",
                        "channel": "0-2-Left",
                        "fooof_global": {"success": True},
                        "beta_peak": {"cf": 20.0},
                        "sliding_win_sec": 2.0,
                        "trend_all_t": [],
                        "trend_all_cf": [],
                        "trend_t": [1.0, 3.0],
                        "trend_cf": [19.5, 20.5],
                        "trend_pw": [],
                    }
                ],
                target_band=None,
                key_prefix="tf_gap_f",
            )
            dv.display_brainsense_time_frequency_map(
                [rec_all_nan],
                bandpass_params={"low_freq": 15.0, "high_freq": 20.0},
                target_band=None,
                key_prefix="tf_nan",
            )
            dv.display_brainsense_time_frequency_map(
                [rec_mismatch],
                bandpass_params={"low_freq": 15.0, "high_freq": 20.0},
                target_band=None,
                key_prefix="tf_mis",
            )
        self.assertGreaterEqual(len(figs), 4)
        hm_tf = next(
            tr_o
            for tr_o in figs[0].data
            if getattr(tr_o, "z", None) is not None
        )
        z_tf = np.asarray(hm_tf.z, dtype=float)
        y_tf = np.asarray(hm_tf.y, dtype=float)
        x_tf = np.asarray(hm_tf.x, dtype=float)
        self.assertTrue(np.any(np.isnan(z_tf)))
        finite_row_means = np.nanmean(z_tf, axis=1)
        pk_freq_hz = float(y_tf[int(np.nanargmax(finite_row_means))])
        self.assertAlmostEqual(pk_freq_hz, float(f_grid[9]), delta=1.5)
        self.assertGreater(float(x_tf[-1]), 19.0)
        self.assertIn("Hz", str(figs[0].layout.yaxis.title.text or ""))
        cbar_title = str(
            getattr(getattr(hm_tf, "colorbar", None), "title", "") or ""
        )
        self.assertTrue(
            "dB" in cbar_title or "µV" in cbar_title or cbar_title != ""
        )

        f_pk = np.array([14.0, 18.0, 22.0, 26.0])
        t_pk = np.array([0.0, 0.5, 1.0, 1.5])
        s_pk = np.array(
            [
                [np.nan, 1.00, 1.00, 1.00],
                [np.nan, 1.05, 1.05, 1.05],
                [np.nan, 1.00, 1.00, 1.00],
                [np.nan, 1.00, 1.00, 1.00],
            ]
        )
        t_o, f_o, p_o = dv._compute_tf_beta_peak_track(
            f_pk,
            t_pk,
            s_pk,
            band=(13.0, 30.0),
            bin_sec=0.4,
            min_prominence_db=5.0,
        )
        self.assertGreater(len(t_o), 0)
        self.assertTrue(np.all(f_o == 18.0))
        self.assertTrue(np.all(p_o < 5.0))


class TestFooofBurstsViewBranchSaturation(_ViewTestBase):
    """100% statement and branch coverage for views/fooof_bursts_view.py."""

    def test_persisted_state_helpers_and_extract_burst_params(self) -> None:
        dv = DataView()
        st.session_state["_persisted_burst_ui_bs"] = {
            "bs_0_burst_pct_thr": 80.0
        }
        dv._restore_persisted_burst_state("bs", 2)
        self.assertEqual(st.session_state["bs_0_burst_pct_thr"], 80.0)

        t_dec, y_dec = dv._decimate_envelope_minmax([0.0, 1.0, 2.0], [1.0, 2.0])
        self.assertEqual(len(t_dec), 3)
        self.assertEqual(len(y_dec), 2)
        t_dec2, _ = dv._decimate_envelope_minmax(
            np.arange(20, dtype=float), np.ones(20), max_points=2
        )
        self.assertEqual(len(t_dec2), 20)

        self.assertEqual(dv._band_short_label((4.0, 12.0)), "Theta–Alpha")
        self.assertEqual(dv._band_short_label((60.0, 90.0)), "Gamma")
        self.assertEqual(dv._band_short_label((1.0, 4.0)), "Oscillatory")

        # extract_single_channel_burst_params with custom band, 50 Hz, Peak 2
        st.session_state["ch_target_band_preset"] = "custom"
        st.session_state["ch_target_band_custom"] = (15.0, 28.0)
        st.session_state["ch_fooof_f_range"] = (1.0, 20.0)
        st.session_state["ch_fooof_line_hz"] = "50 Hz"
        st.session_state["ch_fooof_target_peak"] = "Peak 2 · 24.0 Hz"
        p1 = dv.extract_single_channel_burst_params("ch", fallback_prefix=None)
        self.assertEqual(p1["target_band"], (15.0, 28.0))
        self.assertGreaterEqual(p1["f_range"][1], 33.0)
        self.assertEqual(p1["ignore_line_hz"], 50.0)
        self.assertEqual(p1["selected_peak_idx"], 1)

        # Fallback via _persisted_burst_ui_fb dict, invalid custom band, 60 Hz
        st.session_state.clear()
        st.session_state["ch2_0_target_band_preset"] = "custom"
        st.session_state["ch2_0_target_band_custom"] = "invalid_band"
        st.session_state["_persisted_burst_ui_fb"] = {
            "ch2_0_fooof_line_hz": "60 Hz"
        }
        st.session_state["fb_fooof_target_peak"] = "Peak bad"
        p2 = dv.extract_single_channel_burst_params(
            "ch2_0", fallback_prefix="fb"
        )
        self.assertEqual(p2["target_band"], (13.0, 30.0))
        self.assertEqual(p2["ignore_line_hz"], 60.0)
        self.assertIsNone(p2["selected_peak_idx"])

    def test_stage1_stage2_and_peak_switch_branches(self) -> None:
        dv = DataView()

        st.session_state["s2_burst_dur_mode"] = "Fixed Duration (ms)"
        dv._render_stage2_burst_parameter_controls("s2", channel_label="0-2-L")

        dv.display_beta_burst_and_fooof_trends([])

        opts_low = dv._build_target_peak_options(
            [{"cf": 8.0, "pw": 0.4, "bw": 2.0}]
        )
        self.assertTrue(any("8.0 Hz" in o for o in opts_low))

        two_peaks_analysis = {
            "target_band_hz": (13.0, 30.0),
            "beta_peak": {"cf": 22.0, "pw": 0.6, "is_manual": False},
            "all_beta_peaks": [
                {"cf": 16.5, "pw": 0.35, "bw": 2.0},
                {"cf": 22.0, "pw": 0.60, "bw": 3.0},
            ],
        }
        w_key = "pksw_fooof_target_peak"
        st.session_state[w_key] = "Peak 1 · 99.9 Hz"
        choice1 = dv._render_target_beta_peak_switch(two_peaks_analysis, "pksw")
        self.assertTrue(str(choice1).startswith("Peak 1 "))

        st.session_state[w_key] = "Peak 9 · 29.0 Hz"
        with patch.object(st, "segmented_control", return_value=None):
            choice2 = dv._render_target_beta_peak_switch(
                two_peaks_analysis, "pksw"
            )
        self.assertTrue(str(choice2).startswith("Auto "))

        st.session_state.pop(w_key, None)
        dv._render_target_beta_peak_switch(two_peaks_analysis, "pksw")

        st.session_state[w_key] = "Legacy Option"
        dv._render_target_beta_peak_switch(two_peaks_analysis, "pksw")

        dv._render_stage1_fooof_card(
            {"fooof_global": {"success": False}}, "K1", "0-2-Left"
        )
        figs: list[go.Figure] = []
        freqs = np.linspace(2.0, 45.0, 44)
        log_p = -1.5 * np.log10(freqs)
        s1_no_peaks = {
            "target_band_hz": (13.0, 30.0),
            "beta_peak": {"cf": 20.0, "pw": 0.0, "bw": 0.0, "found": False},
            "percept_band_hz": (17.5, 22.5),
            "all_beta_peaks": [],
            "fooof_global": {
                "success": True,
                "freqs": freqs,
                "log_psd": log_p,
                "log_power": log_p,
                "aperiodic_curve": log_p,
                "aperiodic_fit": log_p,
                "modeled_log": log_p,
                "full_model_fit": log_p,
                "flattened": np.zeros_like(log_p),
                "peaks": [],
                "r_squared": 0.96,
                "error": 0.03,
                "exponent": 1.5,
                "offset": 0.0,
            },
        }
        s2_prol_empty_tr = {
            "target_band_hz": (13.0, 30.0),
            "target_band": (17.5, 22.5),
            "trend_locked_to_target": True,
            "beta_peak": {"cf": 20.0, "pw": 0.4, "is_manual": False},
            "percept_band_hz": (17.5, 22.5),
            "t": np.linspace(0.0, 4.0, 40),
            "envelope": np.ones(40) * 2.0,
            "threshold_val": 1.5,
            "percentile_threshold": 75.0,
            "min_burst_ms": 100.0,
            "prolonged_burst_ms": 400.0,
            "bursts": [
                {
                    "start_sec": 0.5,
                    "end_sec": 1.2,
                    "duration_ms": 700.0,
                    "peak_amp": 3.2,
                    "is_prolonged": True,
                }
            ],
            "burst_metrics": {
                "burst_rate_per_min": 15.0,
                "median_duration_ms": 700.0,
                "p90_duration_ms": 700.0,
                "prolonged_pct": 100.0,
                "time_in_burst_pct": 17.5,
                "hist_bins": ["100–200 ms", "≥400 ms"],
                "hist_pcts": [0.0, 100.0],
                "hist_counts": [0, 1],
            },
            "trend_t": [],
            "trend_cf": [],
            "trend_pw": [],
            "trend_exp": [],
            "trend_all_t": [],
            "trend_all_cf": [],
        }
        with patch.object(
            st, "plotly_chart", side_effect=lambda f, *a, **k: figs.append(f)
        ):
            dv._render_stage1_fooof_card(s1_no_peaks, "K1", "0-2-Left")
            for dm in ("Error", "Peaks Only", "Aperiodic Only"):
                dv._render_stage1_fooof_card(
                    dict(s1_no_peaks, display_mode=dm), "K1", "0-2-Left"
                )
            dv._render_stage2_burst_card(
                {"t": [], "envelope": []}, "K1", "0-2-Left"
            )
            dv._render_stage2_burst_card(s2_prol_empty_tr, "K1", "0-2-Left")
            dv._render_stage2_burst_card(
                dict(
                    s2_prol_empty_tr,
                    bursts=[
                        {
                            "start_sec": 0.5,
                            "end_sec": 0.65,
                            "duration_ms": 150.0,
                            "peak_amp": 2.5,
                            "is_prolonged": False,
                        }
                    ],
                ),
                "K1",
                "0-2-Left",
            )
        self.assertGreaterEqual(len(figs), 8)


class TestMonopolarReviewViewBranchSaturation(_ViewTestBase):
    """100% statement and branch coverage for views/monopolar_review_view.py."""

    def test_settings_callbacks_and_figure_builders_edge_cases(self) -> None:
        dv = DataView()

        variants = [
            (
                "Periodic Peak Power (13–35 Hz)",
                "Directional Segments Only (1A–2C)",
                "beta_13_30",
                "fooof_periodic_13_35",
                "segments_only",
            ),
            (
                "Prolonged Burst Share (%)",
                "Ring Levels Only (0, 1, 2, 3)",
                "custom",
                "burst_long_pct",
                "rings_only",
            ),
            (
                "Raw Band Power",
                "All Physical Contacts (Rings 0, 3 + Segments 1A–2C)",
                "alpha_8_12",
                "raw_beta",
                "all",
            ),
            (
                "Spectral Fallback Score",
                "All Physical Contacts (Rings 0, 3 + Segments 1A–2C)",
                "beta_13_30",
                "complexity_fallback",
                "all",
            ),
        ]
        for idx, (feat_lbl, scope_lbl, b_code, exp_f, exp_s) in enumerate(
            variants
        ):
            st.session_state.clear()
            fn = f"mcfg_{idx}"
            st.session_state[f"{fn}_mcr_feature_mode"] = feat_lbl
            st.session_state[f"{fn}_mcr_contact_scope"] = scope_lbl
            st.session_state[f"{fn}_mcr_band_preset"] = b_code
            st.session_state[f"{fn}_mcr_custom_band"] = (
                (14.0, 26.0) if idx == 1 else "bad"
            )
            st.session_state[f"{fn}_mcr_freq_band"] = "not_a_tuple"
            st.session_state[f"{fn}_mcr_channel_overrides_store"] = (
                "not_a_dict"
                if idx == 0
                else {
                    "Left:0-1": {"enabled": False},
                    "Bad": "str",
                }
            )
            st.session_state[f"{fn}_mcr_ovr_en_noUnderscore"] = True
            cfg = dv.display_monopolar_review_settings(fn)
            self.assertEqual(cfg["feature_mode"], exp_f)
            self.assertEqual(cfg["contact_scope"], exp_s)

        for m_idx, (m_lbl, exp_m) in enumerate(
            (
                ("Strelow-Weighted Beta Estimate (1/d, 2022)", "strelow"),
                ("Busch Frequency-Ratio Projection (2023)", "busch"),
                (
                    "Exploratory 3-Method Equal-Weight Aggregate",
                    "comparison",
                ),
                (
                    "Exploratory Equal-Weight Aggregate",
                    "comparison",
                ),
                ("Unknown Custom Method Label", "comparison"),
            )
        ):
            st.session_state.clear()
            fn_m = f"mmeth_{m_idx}"
            st.session_state[f"{fn_m}_mcr_method"] = m_lbl
            cfg_m = dv.display_monopolar_review_settings(fn_m)
            self.assertEqual(cfg_m["method"], exp_m)

        # Scope-pill interactive switching, re-click None fallback, and
        # saved standard method restoration across 6-segment <-> 4-ring scopes
        st.session_state.clear()
        cfg_s0 = dv.display_monopolar_review_settings("mscope")
        self.assertEqual(cfg_s0["contact_scope"], "all")
        self.assertEqual(cfg_s0["method"], "comparison")
        st.session_state["mscope_mcr_scope_pill"] = "scope_rings"
        cfg_s1 = dv.display_monopolar_review_settings("mscope")
        self.assertEqual(cfg_s1["contact_scope"], "rings_only")
        self.assertEqual(cfg_s1["method"], "comparison")
        # Simulate user re-clicking active pill (Streamlit sets key to None)
        st.session_state["mscope_mcr_scope_pill"] = None
        cfg_s2 = dv.display_monopolar_review_settings("mscope")
        self.assertEqual(cfg_s2["contact_scope"], "rings_only")
        # Pin a segment-only method, then switch pill to 4-ring scope ->
        # falls back to method_options[0] ("comparison") when saved_std is seg
        st.session_state["mscope_mcr_scope_pill"] = "scope_segments"
        st.session_state["mscope_mcr_method"] = "Behnke Inverse-Square (2025)"
        cfg_s3 = dv.display_monopolar_review_settings("mscope")
        self.assertEqual(cfg_s3["contact_scope"], "all")
        self.assertEqual(cfg_s3["method"], "behnke")
        st.session_state["mscope_mcr_scope_pill"] = "scope_rings"
        cfg_s3b = dv.display_monopolar_review_settings("mscope")
        self.assertEqual(cfg_s3b["contact_scope"], "rings_only")
        self.assertEqual(cfg_s3b["method"], "comparison")
        # Saved standard method from target scope is restored when incompatible
        st.session_state["mscope_mcr_scope_pill"] = "scope_segments"
        st.session_state["mscope_mcr_method"] = "Behnke Inverse-Square (2025)"
        dv.display_monopolar_review_settings("mscope")
        st.session_state["mscope_mcr_last_standard_method"] = (
            "Muller Pattern-Based Ring Estimate (4 Rings, 2025)"
        )
        st.session_state["mscope_mcr_scope_pill"] = "scope_rings"
        cfg_s4 = dv.display_monopolar_review_settings("mscope")
        self.assertEqual(cfg_s4["method"], "muller_ring")
        st.session_state["mscope_mcr_method"] = (
            "Exploratory Equal-Weight Aggregate"
        )
        cfg_s5 = dv.display_monopolar_review_settings("mscope")
        self.assertEqual(cfg_s5["contact_scope"], "rings_only")
        self.assertEqual(cfg_s5["method"], "comparison")

        # _on_mcr_global_widget_change: missing widget key vs Left -> Right sync
        st.session_state.clear()
        dv._on_mcr_global_widget_change("mc", "min_pk", "Left")
        st.session_state["mc_mcr_min_pk_Left"] = 0.14
        st.session_state["mc_mcr_min_pk_Right"] = 0.08
        dv._on_mcr_global_widget_change("mc", "min_pk", "Left")
        self.assertEqual(st.session_state["mc_mcr_min_pk_Right"], 0.14)

        # _on_mcr_channel_override_change with enabled=False removes override
        st.session_state["mc_mcr_channel_overrides_store"] = {
            "Left:0-1": {"enabled": True}
        }
        st.session_state["mc_mcr_ovr_en_Left_0-1"] = False
        dv._on_mcr_channel_override_change("mc", "Left", "0-1")
        self.assertNotIn(
            "Left:0-1", st.session_state["mc_mcr_channel_overrides_store"]
        )

        # Legacy "BIC Optimal (ms-specparam)" migration in Step 1 controls
        st.session_state["mc_mcr_opt_model"] = "BIC Optimal (ms-specparam)"
        st.session_state["mc_mcr_opt_model_Left"] = "BIC Optimal (ms-specparam)"
        dv._render_mcr_step1_global_controls(
            "mc", "Left", {"freq_band": (13.0, 30.0)}
        )
        self.assertEqual(
            st.session_state["mc_mcr_opt_model"],
            "BIC Peak Model Selection",
        )
        self.assertEqual(
            st.session_state["mc_mcr_opt_model_Left"],
            "BIC Peak Model Selection",
        )

        # Empty-input branches across Step 1 / Step 2 figure builders + OSError
        f1 = dv._build_mcr_step1_bipolar_inspector_figure(
            {
                "freq_band": (13.0, 30.0),
                "bipolar_channels": [
                    {"freqs": [], "psd": [], "display_pair": "0-1"}
                ],
            }
        )
        self.assertIsInstance(f1, go.Figure)
        f1b = dv._build_mcr_step1b_bar_figure(
            {"bipolar_channels": [], "feature_label": "Beta"}
        )
        self.assertIsInstance(f1b, go.Figure)
        f_fit = dv._build_mcr_step1_fooof_fit_figure(
            {
                "display_pair": "0-1",
                "freqs": [],
                "log_power": [],
                "aperiodic_fit": [],
                "full_model_fit": [],
                "peaks_list": [
                    {"cf": None, "pw": 0.2},
                    {"cf": 20.0, "pw": None, "bw": None},
                ],
                "r_squared": 0.9,
                "exponent": 1.5,
            },
            (13.0, 30.0),
        )
        self.assertIsInstance(f_fit, go.Figure)
        f_w = dv._build_mcr_step2_weight_matrix_figure(
            {"weight_matrix": [], "contacts": [], "bipolar_pairs": []}
        )
        self.assertIsInstance(f_w, go.Figure)

        with patch.object(
            mcr_mod, "load_asset_text", side_effect=OSError("missing svg")
        ):
            svg_txt = dv._load_lead_svg_template(True)
        self.assertEqual(svg_txt, "")

    def test_ranking_workbench_wide_span_tw_fusion_and_custom_override(
        self,
    ) -> None:
        dv = DataView()

        dv.display_monopolar_review_ranking({"hemispheres": {}})
        dv.display_monopolar_review_ranking(
            {
                "hemispheres": {
                    "Left": {"n_bipolar_channels": 0, "contact_rows": []}
                }
            }
        )

        rng = np.random.default_rng(42)
        fs = 250.0
        t_s = np.arange(0.0, 6.0, 1.0 / fs)
        base_beta = np.sin(2.0 * np.pi * 20.0 * t_s)
        rec_left: dict[str, dict] = {}
        for pair_nm, w in (
            ("ZERO_ONE", 1.8),
            ("ONE_TWO", 1.1),
            ("TWO_THREE", 0.7),
            ("ZERO_TWO", 1.4),
            ("ONE_THREE", 0.9),
            ("ZERO_THREE", 1.2),
        ):
            rec_left[f"{pair_nm}_LEFT"] = {
                "TimeDomainData": w * base_beta
                + 0.25 * rng.standard_normal(t_s.size),
                "SampleRateInHz": fs,
            }
        mcr_base = DataProcessor.prepare_monopolar_review_ranking(
            [rec_left],
            params={
                "field_name": "mcr_cfg",
                "method": "ensemble",
                "freq_band": (13.0, 30.0),
            },
        )
        h_wide = copy.deepcopy(mcr_base["hemispheres"]["Left"])
        h_wide["lead_model"] = "LeadModelDef.LEAD_3391"
        h_wide["active_span_mm"] = 24.0
        h_wide["d_mm"] = 7.0
        h_wide["used_fallback"] = True
        h_wide["clinical_cathodes"] = ["0"]
        h_wide["clinical_anodes"] = ["1"]
        h_wide["clinical_stim_summary"] = "0- 1+ · 2.0 mA"
        if len(h_wide["contact_rows"]) >= 2:
            h_wide["contact_rows"][0]["is_clinical_stim"] = True
            h_wide["contact_rows"][1]["is_anode_clinical"] = True
        pair_code = str(h_wide["bipolar_channels"][0]["pair_code"])
        h_wide["bipolar_channels"][0]["has_custom_override"] = True
        h_wide["mode_views"] = {
            "ring": {
                "lead_model": "CUSTOM_UNRESOLVED_WIDE",
                "active_span_mm": 24.0,
                "contact_rows": copy.deepcopy(h_wide["contact_rows"]),
                "contacts": list(h_wide.get("contacts", ["0", "1", "2", "3"])),
                "clinical_cathodes": ["0"],
                "clinical_anodes": ["1"],
            },
            "directional": {"contact_rows": []},
        }
        h_no_bip = copy.deepcopy(h_wide)
        h_no_bip["bipolar_channels"] = []
        h_no_bip["mode_views"] = None

        st.session_state[f"mcr_cfg_mcr_ovr_en_Left_{pair_code}"] = True
        st.session_state[f"mcr_cfg_mcr_ovr_opt_Left_{pair_code}"] = (
            "BIC Optimal (ms-specparam)"
        )

        def _mock_tw_editor(df_in, *args, **kwargs):
            del args
            key = kwargs.get("key", "")
            if "Right" in str(key):
                return None
            out = df_in.copy()
            n_rows = len(out)
            out["Effect_mA"] = [1.5 + 0.2 * i for i in range(n_rows)]
            out["SE_mA"] = [3.5 - 0.1 * i for i in range(n_rows)]
            return out

        with (
            patch.object(st, "html", side_effect=TypeError("legacy html")),
            patch.object(st, "data_editor", side_effect=_mock_tw_editor),
            patch.object(dv, "display_readonly_dataframe"),
        ):
            dv.display_monopolar_review_ranking(
                {
                    "params": {"field_name": "mcr_cfg"},
                    "hemispheres": {"Left": h_wide, "Right": h_no_bip},
                },
                key_prefix="mcr_wk",
            )
        self.assertEqual(
            st.session_state[f"mcr_cfg_mcr_ovr_opt_Left_{pair_code}"],
            "BIC Peak Model Selection",
        )

        # Verify bilateral directional wrap-around (0° + 240° -> ~300°) &
        # Right port-2 (8..11 / 9A..10C) carry-through into View UI & figures
        t_dir = np.arange(0.0, 6.0, 1.0 / fs)
        sig_20 = np.sin(2.0 * np.pi * 20.0 * t_dir)
        rec_bilat_dir: dict[str, Any] = {"key": "2025-07-12|Survey"}
        for ch_nm, w_amp in (
            ("1A-2A-Left", 4.2),
            ("1C-2C-Left", 3.9),
            ("1A-1C-Left", 4.0),
            ("2A-2C-Left", 4.8),
            ("1A-1B-Left", 1.1),
            ("1B-1C-Left", 1.0),
            ("2A-2B-Left", 1.2),
            ("2B-2C-Left", 1.1),
            ("1B-2B-Left", 0.3),
            ("0-1-Left", 1.2),
            ("1-2-Left", 2.6),
            ("2-3-Left", 3.4),
            ("9A-10A-Right", 4.5),
            ("9C-10C-Right", 4.1),
            ("9A-9C-Right", 4.4),
            ("10A-10C-Right", 3.0),
            ("9A-9B-Right", 1.0),
            ("9B-9C-Right", 0.9),
            ("10A-10B-Right", 0.8),
            ("10B-10C-Right", 0.7),
            ("9B-10B-Right", 0.3),
            ("8-9-Right", 3.2),
            ("9-10-Right", 2.5),
            ("10-11-Right", 1.1),
        ):
            rec_bilat_dir[ch_nm] = {
                "TimeDomainData": w_amp * sig_20
                + 0.15 * rng.standard_normal(t_dir.size),
                "SampleRateInHz": fs,
            }
        mcr_bilat = DataProcessor.prepare_monopolar_review_ranking(
            [rec_bilat_dir],
            params={
                "field_name": "mcr_wrap",
                "method": "strelow",
                "feature_mode": "raw_beta",
                "lead_model_overrides": {
                    "Left": "B33005",
                    "Right": "B33005",
                },
            },
        )
        rendered_md: list[str] = []
        rendered_dfs: list[pd.DataFrame] = []
        rendered_figs: list[go.Figure] = []
        dv_wrap = DataView()
        with (
            patch.object(
                st,
                "markdown",
                side_effect=lambda body, *a, **k: rendered_md.append(str(body)),
            ),
            patch.object(
                st,
                "caption",
                side_effect=lambda body, *a, **k: rendered_md.append(str(body)),
            ),
            patch.object(
                st,
                "plotly_chart",
                side_effect=lambda f, *a, **k: rendered_figs.append(f),
            ),
            patch.object(
                dv_wrap,
                "display_readonly_dataframe",
                side_effect=lambda df_o, *a, **k: rendered_dfs.append(
                    df_o.copy()
                ),
            ),
        ):
            dv_wrap.display_monopolar_review_ranking(
                mcr_bilat, key_prefix="mcr_bilat_wrap"
            )
        joined_mcr_ui = "\n".join(rendered_md)
        for h_side in ("Left", "Right"):
            h_info = mcr_bilat["hemispheres"][h_side]
            th_deg = float(h_info["theta_cog_deg"])
            self.assertGreaterEqual(th_deg, 270.0)
            self.assertLessEqual(th_deg, 345.0)
            sp_map = h_info["fractional_split"]["segment_splits"]
            self.assertTrue(
                all(c_k.endswith(("A", "C")) for c_k in sp_map),
                msg=f"Unexpected segment split keys for {h_side}: {sp_map}",
            )
            az_str = str(h_info["fractional_split"]["azimuthal_split_str"])
            self.assertIn(az_str.split(" (")[0], joined_mcr_ui)
            self.assertIn(f"{th_deg:.0f}°", joined_mcr_ui)
        self.assertGreaterEqual(len(rendered_dfs), 2)
        self.assertGreaterEqual(len(rendered_figs), 2)
        self.assertGreaterEqual(len(dv_wrap._captured_report_figures), 2)

        # Cover Step 2 ring_anchored_effective_linear & nonlinear_busch_attribution
        # captions, unresolved/tied contact pills, and z_CoG vs Stim badge collision
        rec_bilat_dir["0-2-Left"] = {
            "TimeDomainData": 2.9 * sig_20,
            "SampleRateInHz": fs,
        }
        rec_bilat_dir["1-3-Left"] = {
            "TimeDomainData": 2.2 * sig_20,
            "SampleRateInHz": fs,
        }
        mcr_anc = DataProcessor.prepare_monopolar_review_ranking(
            [rec_bilat_dir],
            params={
                "field_name": "mcr_anc_v",
                "method": "behnke",
                "feature_mode": "raw_beta",
                "lead_model_overrides": {
                    "Left": "B33005",
                    "Right": "B33005",
                },
            },
        )
        mcr_busch = DataProcessor.prepare_monopolar_review_ranking(
            [rec_bilat_dir],
            params={
                "field_name": "mcr_bus_v",
                "method": "busch",
                "feature_mode": "raw_beta",
                "lead_model_overrides": {
                    "Left": "B33005",
                    "Right": "B33005",
                },
            },
        )
        h_coll = copy.deepcopy(mcr_anc["hemispheres"]["Left"])
        for r_item in h_coll["contact_rows"]:
            if r_item["contact"] == "1A":
                r_item["is_active_clinical"] = True
        h_coll["cog_by_algo"]["behnke"]["z_cog_level"] = 1.0
        h_coll["cog_by_algo"]["strelow"]["z_cog_level"] = 0.9
        h_coll["methods"]["busch"]["unique_top_contact"] = None
        mcr_anc["hemispheres"]["Left"] = h_coll
        with patch.object(dv_wrap, "display_readonly_dataframe"):
            dv_wrap.display_monopolar_review_ranking(
                mcr_anc, key_prefix="mcr_anc_ui"
            )
            dv_wrap.display_monopolar_review_ranking(
                mcr_busch, key_prefix="mcr_bus_ui"
            )


class TestDeviceLeadViewBranchSaturation(_ViewTestBase):
    """100% statement and branch coverage for views/device_lead_view.py."""

    def test_clean_str_and_fallback_sidebar_summary(self) -> None:
        dv = DataView()
        self.assertEqual(dv._clean_sb_str("unknown"), "")

        summary = dv._build_fallback_sidebar_summary(
            patient_info={
                "First Name": "Jane",
                "Last Name": "Doe",
                "Diagnosis": "DiagnosisDef.ParkinsonsDisease",
                "Birthday": "1960-05-01T00:00:00Z",
            },
            dev_info={
                "Neurostimulator": "Percept RC",
                "Neurostimulator Model": "B35300R",
                "Device Date Time": "2025-02-10T09:00:00.000Z",
                "Implant Date": "2024-01-15T00:00:00Z",
            },
            akku_info={
                "Battery Percentage": "not_float",
                "Estimated Battery Life Months": "not_float",
            },
            lead_config_info={
                "Left": {
                    "Model": "LeadModelDef.LEAD_B33005",
                    "Lead Location": "STN",
                },
                "Right": {
                    "Model": "CUSTOM_MODEL_X",
                    "Lead Location": "",
                },
                "Center": {
                    "Model": "",
                    "Lead Location": "",
                },
                "Invalid": "not_a_dict",
            },
        )
        self.assertIn("Left", summary["hardware"]["leads"])
        self.assertIn("Right", summary["hardware"]["leads"])
        self.assertIn("Center", summary["hardware"]["leads"])

    def test_display_info_sidebar_stack_single_cards_and_footer(self) -> None:
        dv = DataView()
        opts = ["BrainSenseTimeDomain", "IndefiniteStreaming"]

        # 1) Stack mode OFF transition + empty cards + prog_ver + colorblind
        st.session_state["_sidebar_multi_stack_toggle"] = False
        st.session_state["_sidebar_multi_stack_prev"] = True
        st.session_state["data_summary"] = list(opts)
        st.session_state[KEY_COLORBLIND_SAFE_TOGGLE] = True
        empty_cards_summary = {
            "patient": {},
            "hardware": {
                "leads": {"Left": "not_a_dict"},
                "programmer_version": "4.2",
                "programmer_tz": "",
                "programmer_utc": "",
            },
        }
        captured_mod_cb: list = []

        def _mock_seg_none(*args, **kwargs):
            del args
            if kwargs.get("on_change") is not None:
                captured_mod_cb.append(kwargs["on_change"])
            return None

        with (
            patch.object(st.sidebar, "__enter__", return_value=_DummyCtx()),
            patch.object(st.sidebar, "__exit__", return_value=False),
            patch.object(st, "segmented_control", side_effect=_mock_seg_none),
        ):
            dv.display_info_sidebar(
                {},
                {},
                {},
                {},
                clinical_summary=empty_cards_summary,
                available_modalities=opts,
            )
        self.assertTrue(get_active_plot_style().colorblind_safe)
        if captured_mod_cb:
            st.session_state["_sidebar_active_modality_nav"] = None
            captured_mod_cb[0]()
            st.session_state["_sidebar_active_modality_nav"] = "INVALID_MOD"
            captured_mod_cb[0]()

        # 2) Stack mode OFF with prev=None, fallback selectbox, rich cards 1-3
        st.session_state.clear()
        set_colorblind_safe_mode(False)
        st.session_state["_sidebar_multi_stack_toggle"] = False
        st.session_state["_sidebar_active_modality_nav"] = "INVALID_MOD"
        rich_summary_red = {
            "patient": {
                "full_name": "unknown",
                "gender": "Female",
                "dob": "1960-01-01",
                "patient_id": "P-01",
                "diagnosis": "Parkinson's Disease",
                "n_uploaded_files": 3,
                "n_unique_exports": 2,
                "n_visits": 2,
                "date_range_short": "2025-02 → 2025-03",
            },
            "hardware": {
                "ipg_name": "Percept RC",
                "ipg_model": "B35300R",
                "is_rechargeable": True,
                "ipg_sn": "SN-100",
                "ipg_location": "Chest",
                "battery_pct": 10.0,
                "battery_status": "LOW",
                "battery_eri": "2035-01",
                "battery_voltage": 3.05,
                "previous_devices": [
                    {
                        "ipg_name": "Activa PC",
                        "ipg_sn": "SN-OLD",
                        "last_seen": "2023-12-01",
                        "battery_pct": None,
                        "battery_voltage": None,
                    }
                ],
                "leads": {
                    "Left": {
                        "model": "SenSight (0.5 mm)",
                        "spacing": "",
                        "target": "STN",
                        "contacts": "0-3",
                    },
                    "Right": {
                        "model": "Medtronic 3389",
                        "spacing": "",
                        "target": "GPi",
                        "contacts": "8-11",
                    },
                },
                "programmer_version": "",
                "programmer_tz": "CET",
                "programmer_utc": "",
            },
        }
        orig_hasattr = hasattr

        def _no_seg_hasattr(obj, name):
            if obj is st and name == "segmented_control":
                return False
            return orig_hasattr(obj, name)

        with (
            patch.object(st.sidebar, "__enter__", return_value=_DummyCtx()),
            patch.object(st.sidebar, "__exit__", return_value=False),
            patch("builtins.hasattr", side_effect=_no_seg_hasattr),
        ):
            dv.display_info_sidebar(
                {},
                {},
                {},
                {},
                clinical_summary=rich_summary_red,
                available_modalities=opts,
            )

        # 3) Stack mode ON: external multiselect sync + amber battery (25%)
        st.session_state.clear()
        st.session_state["workspace_multi_stack_mode"] = True
        st.session_state["_sidebar_multi_stack_toggle"] = True
        st.session_state["_sidebar_multi_stack_prev"] = True
        st.session_state["_sidebar_stacked_modalities_nav"] = [
            "IndefiniteStreaming",
            "INVALID_OPT",
        ]
        st.session_state["_sidebar_stacked_modalities_prev"] = [
            "BrainSenseTimeDomain"
        ]
        amber_summary = dict(
            rich_summary_red,
            hardware=dict(
                rich_summary_red["hardware"],
                battery_pct=25.0,
                battery_status="OK",
                eri_date="2035-01",
                is_rechargeable=False,
            ),
        )
        captured_multi_cb: list = []

        def _mock_ms(*args, **kwargs):
            del args
            if kwargs.get("on_change") is not None:
                captured_multi_cb.append(kwargs["on_change"])
            return st.session_state.get("_sidebar_stacked_modalities_nav", [])

        with (
            patch.object(st.sidebar, "__enter__", return_value=_DummyCtx()),
            patch.object(st.sidebar, "__exit__", return_value=False),
            patch.object(st, "multiselect", side_effect=_mock_ms),
        ):
            dv.display_info_sidebar(
                {},
                {},
                {},
                {},
                clinical_summary=amber_summary,
                available_modalities=opts,
            )
        if captured_multi_cb:
            st.session_state["_sidebar_stacked_modalities_nav"] = [
                "INVALID_OPT",
                "BrainSenseTimeDomain",
            ]
            captured_multi_cb[0]()
            with (
                patch.object(st.sidebar, "__enter__", return_value=_DummyCtx()),
                patch.object(st.sidebar, "__exit__", return_value=False),
                patch.object(st, "multiselect", side_effect=_mock_ms),
            ):
                dv.display_info_sidebar(
                    {},
                    {},
                    {},
                    {},
                    clinical_summary=amber_summary,
                    available_modalities=opts,
                )
            self.assertEqual(
                st.session_state["data_summary"], ["BrainSenseTimeDomain"]
            )
            st.session_state["data_summary"] = [opts[0]]
            st.session_state["_canonical_stack_order"] = [opts[0]]
            st.session_state["_sidebar_stacked_modalities_nav"] = list(opts)
            captured_multi_cb[0]()
            self.assertEqual(st.session_state["data_summary"], list(opts))
            self.assertEqual(
                st.session_state["_canonical_stack_order"], list(opts)
            )
            with (
                patch.object(st.sidebar, "__enter__", return_value=_DummyCtx()),
                patch.object(st.sidebar, "__exit__", return_value=False),
                patch.object(st, "multiselect", side_effect=_mock_ms),
            ):
                dv.display_info_sidebar(
                    {},
                    {},
                    {},
                    {},
                    clinical_summary=amber_summary,
                    available_modalities=opts,
                )
            self.assertEqual(st.session_state["data_summary"], list(opts))

        # 4) Single-mode external None clear, empty hardware, voltage-only card
        st.session_state.clear()
        st.session_state["workspace_multi_stack_mode"] = False
        st.session_state["_sidebar_multi_stack_toggle"] = False
        st.session_state["_sidebar_multi_stack_prev"] = False
        st.session_state["_sidebar_active_modality_nav"] = None
        st.session_state["_sidebar_active_modality_prev"] = opts[0]
        with (
            patch.object(st.sidebar, "__enter__", return_value=_DummyCtx()),
            patch.object(st.sidebar, "__exit__", return_value=False),
        ):
            dv.display_info_sidebar(
                {},
                {},
                {},
                {},
                clinical_summary={"patient": {}, "hardware": {}},
                available_modalities=opts,
            )
            volt_only_summary = {
                "patient": {},
                "hardware": {
                    "ipg_name": "Activa PC",
                    "battery_pct": None,
                    "battery_voltage": 3.05,
                    "battery_status": "OK",
                },
            }
            dv.display_info_sidebar(
                {},
                {},
                {},
                {},
                clinical_summary=volt_only_summary,
                available_modalities=opts,
            )

    def test_populate_sidebar_subnav_and_impedance_workbench_branches(
        self,
    ) -> None:
        dv = DataView()
        slot_single = MagicMock()
        slot_single.container.return_value = _DummyCtx()

        # Single-slot mode with empty selected_data and empty sub_items
        dv._sidebar_subnav_slots = {
            "is_stack": False,
            "single_slot": slot_single,
            "short_labels": {},
        }
        dv.populate_sidebar_subnav(
            [], {"BrainSenseTimeDomain": [("k", "Lbl", "anc")]}
        )
        dv.populate_sidebar_subnav(
            ["BrainSenseTimeDomain"], {"BrainSenseTimeDomain": []}
        )

        # Stack-slot mode capturing remove callbacks & unknown kind
        captured_btns: list = []

        def _capture_btn(*args, **kwargs):
            del args
            if kwargs.get("on_click") is not None:
                captured_btns.append(
                    (kwargs["on_click"], kwargs.get("args", ()))
                )
            return False

        dv._sidebar_subnav_slots = {
            "is_stack": True,
            "stack_slots": {"BrainSenseTimeDomain": slot_single},
            "short_labels": {},
        }
        sub_map = {
            "BrainSenseTimeDomain": [
                ("k1", "Sub A", "anc-a"),
                ("k2", "Sub B", "anc-b", ("unknown_kind", "state_k", "x")),
            ]
        }
        with patch.object(st, "button", side_effect=_capture_btn):
            dv.populate_sidebar_subnav(["BrainSenseTimeDomain"], sub_map)
        for cb, cb_args in captured_btns:
            cb(*cb_args)
            cb("not_a_tuple")

        # _canonical_contact_level_label
        self.assertEqual(dv._canonical_contact_level_label("2A"), "2A")
        self.assertEqual(dv._canonical_contact_level_label("10A"), "2A")

        # _build_impedance_workbench_html: critical high, 3-seg & single anode
        hemi_info = {
            "is_directional": True,
            "lead_model": "SenSight B33005",
            "d_mm": 2.0,
            "contacts": [
                {"slot": "0", "ohm": 12000.0, "zone": "high"},
                {"slot": "1A", "ohm": 1100.0, "zone": "nominal"},
                {"slot": "1B", "ohm": 1150.0, "zone": "nominal"},
                {"slot": "1C", "ohm": 1200.0, "zone": "nominal"},
                {"slot": "3", "ohm": 950.0, "zone": "nominal"},
            ],
            "active_contacts": {},
            "anode_contacts": {
                "1A": 33.0,
                "1B": 33.0,
                "1C": 34.0,
                "3": 100.0,
            },
        }
        html_ok = dv._build_impedance_workbench_html(
            "Left", hemi_info, key_prefix="imp_test"
        )
        self.assertIn("\\u003csvg", html_ok)
        self.assertIn("91.2", html_ok)

        orig_load = device_lead_mod.load_asset_text

        def _bad_js_loader(rel_path: str) -> str:
            if "impedance_workbench.js" in rel_path:
                return "if (a < b) {}"
            return orig_load(rel_path)

        with patch.object(
            device_lead_mod, "load_asset_text", side_effect=_bad_js_loader
        ):
            with self.assertRaises(ValueError):
                dv._build_impedance_workbench_html(
                    "Left", hemi_info, key_prefix="imp_err"
                )

        # _fallback_triage_from_matrices with invalid key and NaN bipolar entry
        tri = dv._fallback_triage_from_matrices(
            {
                "InvalidKey": pd.DataFrame(),
                "Left_Monopolar": pd.DataFrame(
                    {"Case": [1200.0, np.nan]}, index=["0", "1"]
                ),
                "Left_Bipolar": pd.DataFrame(
                    [[np.nan, 1800.0], [np.nan, np.nan]],
                    index=["0", "1"],
                    columns=["0", "1"],
                ),
            },
            "OK",
        )
        self.assertIsInstance(tri, dict)

    def test_display_impedance_matrix_heatmaps_visits_hemis_and_longitudinal(
        self,
    ) -> None:
        dv = DataView()
        figs: list[go.Figure] = []

        mono_l = pd.DataFrame({"Case": [150.0, 12500.0]}, index=["0", "1"])
        bip_all_nan = pd.DataFrame(
            [[np.nan, np.nan], [np.nan, np.nan]],
            index=["0", "1"],
            columns=["0", "1"],
        )
        mono_r = pd.DataFrame({"Case": [1100.0, 1200.0]}, index=["8", "9"])

        # 1) Single-visit payload with empty summary_note and 0 active hemis
        single_visit_0hemi = {
            "visits": [
                {
                    "matrix_data": {
                        "Left_Bipolar": pd.DataFrame(
                            [[1200.0]], index=["0"], columns=["1"]
                        )
                    },
                    "clinical_triage": {
                        "severity": "nominal",
                        "summary_note": "",
                        "hemispheres": {},
                    },
                }
            ],
            "longitudinal_rows": [],
        }
        dv.display_impedance_matrix_heatmaps(single_visit_0hemi)

        # 2) Multi-visit without label, triage=None, 1 hemi, all-NaN bipolar
        multi_1hemi = {
            "visits": [
                {
                    "SessionDate": "2025-01-10T09:00:00Z",
                    "matrix_data": {
                        "Left_Monopolar": mono_l,
                        "Left_Bipolar": bip_all_nan,
                    },
                    "clinical_triage": None,
                },
                {
                    "SessionDate": "2025-02-10T09:00:00Z",
                    "matrix_data": {
                        "Left_Monopolar": mono_l,
                        "Left_Bipolar": bip_all_nan,
                    },
                    "clinical_triage": None,
                },
            ],
            "longitudinal_rows": [
                {
                    "Hemisphere": "Left",
                    "Type": "Bipolar",
                    "Pair": "0-1",
                    "Impedance (Ω)": 1800.0,
                }
            ],
        }
        with patch.object(st, "html", side_effect=TypeError("legacy")):
            dv.display_impedance_matrix_heatmaps(multi_1hemi)

        # 3) 2 active hemis + longitudinal Monopolar without Visit column
        st.session_state["imp_traj_focus_select"] = ["Right 1"]
        triage_2hemi = {
            "severity": "critical",
            "summary_note": "",
            "hemispheres": {
                "Left": {
                    "min_ohm": 150.0,
                    "max_ohm": 12500.0,
                    "n_critical": 2,
                    "n_elevated": 0,
                    "n_total": 2,
                    "contacts": [
                        {"slot": "0", "ohm": 150.0, "zone": "short"},
                        {"slot": "1", "ohm": 12500.0, "zone": "high"},
                    ],
                    "active_contacts": {"0": 100.0},
                },
                "Right": {
                    "min_ohm": 1100.0,
                    "max_ohm": 1200.0,
                    "n_critical": 0,
                    "n_elevated": 0,
                    "n_total": 2,
                    "contacts": [
                        {"slot": "0", "ohm": 1100.0, "zone": "nominal"},
                        {"slot": "1", "ohm": 1200.0, "zone": "nominal"},
                    ],
                    "active_contacts": {"0": 100.0},
                },
            },
        }
        two_hemi_long = {
            "visits": [
                {
                    "label": "Visit 1",
                    "matrix_data": {
                        "Left_Monopolar": mono_l,
                        "Right_Monopolar": mono_r,
                    },
                    "clinical_triage": triage_2hemi,
                },
                {
                    "label": "Visit 2",
                    "matrix_data": {
                        "Left_Monopolar": mono_l,
                        "Right_Monopolar": mono_r,
                    },
                    "clinical_triage": triage_2hemi,
                },
            ],
            "longitudinal_rows": [
                {
                    "Session Date": "2025-01-10",
                    "Hemisphere": "Left",
                    "Type": "Monopolar",
                    "Contact": "0",
                    "Impedance (Ω)": 150.0,
                },
                {
                    "Session Date": "2025-02-10",
                    "Hemisphere": "Left",
                    "Type": "Monopolar",
                    "Contact": "0",
                    "Impedance (Ω)": 180.0,
                },
                {
                    "Session Date": "2025-01-10",
                    "Hemisphere": "Right",
                    "Type": "Monopolar",
                    "Contact": "0",
                    "Impedance (Ω)": 1100.0,
                },
                {
                    "Session Date": "2025-02-10",
                    "Hemisphere": "Right",
                    "Type": "Monopolar",
                    "Contact": "0",
                    "Impedance (Ω)": 1120.0,
                },
                {
                    "Session Date": "2025-01-10",
                    "Hemisphere": "Right",
                    "Type": "Monopolar",
                    "Contact": "1",
                    "Impedance (Ω)": 1200.0,
                },
                {
                    "Session Date": "2025-02-10",
                    "Hemisphere": "Right",
                    "Type": "Monopolar",
                    "Contact": "1",
                    "Impedance (Ω)": 1220.0,
                },
            ],
        }
        with (
            patch.object(st, "html", side_effect=TypeError("legacy")),
            patch.object(
                st,
                "plotly_chart",
                side_effect=lambda f, *a, **k: figs.append(f),
            ),
        ):
            dv.display_impedance_matrix_heatmaps(two_hemi_long)
        self.assertGreaterEqual(len(figs), 2)


class TestCoreDataViewBranchSaturation(_ViewTestBase):
    """100% statement and branch coverage for view.py."""

    def test_template_capture_popover_css_and_tab_tooltip_helpers(
        self,
    ) -> None:
        dv = DataView()

        # _install_slim_plotly_white_template exception guard (KeyError)
        with patch.object(
            view_mod.pio,
            "templates",
            MagicMock(
                __getitem__=MagicMock(side_effect=KeyError("plotly_white"))
            ),
        ):
            view_mod._install_slim_plotly_white_template()

        # fragment_report_capture_scope: exception & _captured_report_figures
        with self.assertRaises(ValueError):
            with dv.fragment_report_capture_scope("frag_err", "sec_err"):
                raise ValueError("boom")
        with dv.fragment_report_capture_scope("frag_none", "sec_none"):
            dv._captured_report_figures = None

        # _render_and_capture_plotly when _captured_report_figures is None
        dv._captured_report_figures = None
        dv._render_and_capture_plotly(go.Figure(), key="cap_none")
        dv._captured_report_figures = []

        # popover_or_expander fallback branches
        with patch.object(st, "popover", return_value="not_a_ctx"):
            with dv.popover_or_expander("Lbl") as ctx:
                self.assertIsNotNone(ctx)

        def _pop_type_err(*args, **kwargs):
            del args
            if "width" in kwargs:
                raise TypeError("no width")
            return _DummyCtx()

        with patch.object(st, "popover", side_effect=_pop_type_err):
            with dv.popover_or_expander("Lbl"):
                pass

        def _pop_type_err_non_ctx(*args, **kwargs):
            del args
            if "width" in kwargs:
                raise TypeError("no width")
            return "not_ctx"

        with patch.object(st, "popover", side_effect=_pop_type_err_non_ctx):
            with dv.popover_or_expander("Lbl"):
                pass

        def _pop_type_err_both(*args, **kwargs):
            del args, kwargs
            raise TypeError("no kwargs at all")

        with patch.object(st, "popover", side_effect=_pop_type_err_both):
            with dv.popover_or_expander("Lbl"):
                pass

        with patch.object(
            st, "popover", side_effect=RuntimeError("popover broken")
        ):
            with dv.popover_or_expander("Lbl"):
                pass

        orig_hasattr = hasattr

        def _no_pop_hasattr(obj, name):
            if obj is st and name == "popover":
                return False
            return orig_hasattr(obj, name)

        with patch("builtins.hasattr", side_effect=_no_pop_hasattr):
            with dv.popover_or_expander("Lbl"):
                pass

        # _inject_responsive_typography_css: st.html absent & RuntimeError
        st.session_state.clear()

        def _no_html_hasattr(obj, name):
            if obj is st and name == "html":
                return False
            return orig_hasattr(obj, name)

        with patch("builtins.hasattr", side_effect=_no_html_hasattr):
            dv._inject_responsive_typography_css()
        st.session_state.clear()
        with patch.object(
            st, "html", side_effect=RuntimeError("html runtime err")
        ):
            dv._inject_responsive_typography_css()

        # _extract_clean_datetime_from_key with ": " prefix & LRU >512 eviction
        dt_clean = dv._extract_clean_datetime_from_key(
            "Stitched (2): 2025-02-10T09:00:00Z"
        )
        self.assertEqual(dt_clean, "2025-02-10 09:00:00")
        dv._RECENT_TAB_DATES.clear()
        for idx in range(520):
            dv._register_tab_date_tooltip(
                f"Tab-{idx}", f"2025-02-10T09:00:{idx % 60:02d}Z"
            )
        self.assertLessEqual(len(dv._RECENT_TAB_DATES), 512)

        # _emit_channel_tab_tooltips_payload: empty, blank, and RuntimeError
        dv._emit_channel_tab_tooltips_payload([])

        def _real_md(*args, **kwargs):
            del args, kwargs
            return None

        _real_md.__module__ = "streamlit.elements.markdown"
        with patch.object(st, "markdown", _real_md):
            dv._emit_channel_tab_tooltips_payload([""])

        def _err_md(*args, **kwargs):
            del args, kwargs
            raise RuntimeError("md fail")

        _err_md.__module__ = "streamlit.elements.markdown"
        dv._register_tab_date_tooltip("ValidLbl", "2025-02-10T09:00:00Z")
        with patch.object(st, "markdown", _err_md):
            dv._emit_channel_tab_tooltips_payload(["ValidLbl"])

        lbl_dash = dv._format_channel_tab_label(
            "2025-02-10T09:00:00Z|Rec 1 - ZERO TWO LEFT", ""
        )
        self.assertTrue(len(lbl_dash) > 0)

    def test_channel_tabs_error_boundary_title_upload_and_banners(
        self,
    ) -> None:
        dv = DataView()

        self.assertIsNone(dv._as_valid_tab_idx(5, 2))
        self.assertEqual(dv.peek_active_channel_idx("pk", 0), 0)
        self.assertEqual(dv._resolve_active_channel_tab_idx([], "pk"), 0)

        def _real_seg(*args, **kwargs):
            del args, kwargs
            return None

        _real_seg.__module__ = "streamlit.elements.widgets"
        with patch.object(st, "segmented_control", _real_seg):
            self.assertTrue(dv._use_legacy_mocked_tabs())

        st.session_state["pk2_active_ch_seg"] = "invalid_idx"
        captured_seg_cb: list = []

        def _mock_seg_ctrl(*args, **kwargs):
            del args
            if kwargs.get("on_change") is not None:
                captured_seg_cb.append(kwargs["on_change"])
            return None

        def _container_no_key(*args, **kwargs):
            del args
            if "key" in kwargs:
                raise TypeError("no key")
            return _DummyCtx()

        with (
            patch.object(st, "container", side_effect=_container_no_key),
            patch.object(st, "segmented_control", side_effect=_mock_seg_ctrl),
        ):
            idx_res = dv._resolve_active_channel_tab_idx(
                ["Ch A", "Ch B"], "pk2"
            )
        self.assertEqual(idx_res, 0)
        if captured_seg_cb:
            st.session_state["pk2_active_ch_seg"] = None
            captured_seg_cb[0]()
            st.session_state["pk2_active_ch_seg"] = "not_an_int"
            captured_seg_cb[0]()
            st.session_state["pk2_active_ch_seg"] = -3
            captured_seg_cb[0]()
            st.session_state["pk2_active_ch_seg"] = 1
            captured_seg_cb[0]()

        self.assertEqual(dv._open_channel_tabs([]), [])
        with patch.object(st, "tabs", return_value=[_DummyCtx()]):
            padded_tabs = dv._open_channel_tabs(["A", "B"])
            self.assertEqual(len(padded_tabs), 2)
        self.assertEqual(list(dv._iter_channel_containers([], [])), [])

        # Error boundary card: OSError fallback & st.link_button absent
        orig_hasattr = hasattr

        def _no_link_btn(obj, name):
            if obj is st and name == "link_button":
                return False
            return orig_hasattr(obj, name)

        with (
            patch.object(
                view_mod,
                "render_error_boundary_card_html",
                side_effect=OSError("template missing"),
            ),
            patch.object(
                st, "text_input", return_value="Channel switch context"
            ),
            patch("builtins.hasattr", side_effect=_no_link_btn),
        ):
            dv.display_clinical_error_boundary_card(
                {
                    "report_id": "ERR-001",
                    "scope": "panel",
                    "panel": "Panel X",
                    "issue_url": "https://example.org/issue",
                },
                key_suffix="unit",
            )

        # display_title: st.logo TypeError, st.logo absent, hero_svg OSError
        def _no_logo(obj, name):
            if obj is st and name == "logo":
                return False
            return orig_hasattr(obj, name)

        with (
            patch.object(st, "logo", side_effect=TypeError("logo unsupported")),
            patch.object(
                view_mod, "load_asset_text", side_effect=OSError("no hero")
            ),
        ):
            dv.display_title("CommonSense")
        with patch("builtins.hasattr", side_effect=_no_logo):
            dv.display_title("CommonSense")

        dv.display_markdown("Plain clinical note paragraph.")
        dv.display_snapshot_loaded_banner(None)
        dv.display_snapshot_loaded_banner(
            {
                "exported_at_utc": "2025-02-10T10:00:00Z",
                "source_file_names": ["a.json"],
                "clinician_notes": "",
            }
        )

        st.session_state.clear()
        with (
            patch.object(st, "space", create=True),
            patch.object(st, "image"),
        ):
            dv.display_footer()

        # get_uploaded_file when len(uploaded) == 1 vs 2 prior items
        fake_up = io.BytesIO(b"{}")
        fake_up.name = "visit.json"
        up_key = "percept_json_file_uploader"
        st.session_state[up_key] = ["old1", "old2"]
        with patch.object(st, "file_uploader", return_value=[fake_up]):
            got = dv.get_uploaded_file()
        self.assertEqual(got, [fake_up])

        lbl_snap = dv.build_data_source_drawer_label(
            ["snap.dbs_session"],
            is_snapshot_mode=True,
            integrity_report=None,
            triage_report={"alerts": ["non_dict_alert"]},
        )
        self.assertTrue(len(lbl_snap) > 0)
        lbl_no_tri = dv.build_data_source_drawer_label(
            ["visit.json"], triage_report=None
        )
        self.assertTrue(len(lbl_no_tri) > 0)

        dv.display_multi_file_info([])
        dv.display_multi_file_info(
            [
                {"file_name": "f1.json", "session_date": "2025-01-01"},
                {"file_name": "f2.json", "session_date": "2025-02-01"},
            ],
            modality_file_summary=None,
            inline=True,
        )

    def test_presets_workspace_selector_aggrid_table_filter_and_export(
        self,
    ) -> None:
        dv = DataView()
        orig_hasattr = hasattr

        # 1) display_clinical_visit_presets branches
        dv.display_clinical_visit_presets([])
        captured_preset_cbs: list = []

        def _capture_preset_seg(*args, **kwargs):
            del args
            if kwargs.get("on_change") is not None:
                captured_preset_cbs.append(kwargs["on_change"])
            key = kwargs.get("key")
            return st.session_state.get(key, "Custom Selection")

        # Outpatient Follow-Up with no timeline mods & empty target_mods badge
        st.session_state.clear()
        st.session_state[view_mod.KEY_VISIT_PRESET] = "Outpatient Follow-Up"
        with patch.object(
            st, "segmented_control", side_effect=_capture_preset_seg
        ):
            dv.display_clinical_visit_presets(["Calibration Tests"])

        # Callback no-op when picked == _applied_clinical_visit_preset
        captured_preset_cbs[0]()

        # aDBS Calibration & Audit with 1 matching mod via callback
        st.session_state.clear()
        captured_preset_cbs.clear()
        with patch.object(
            st, "segmented_control", side_effect=_capture_preset_seg
        ):
            dv.display_clinical_visit_presets(["Calibration Tests"])
        st.session_state[view_mod.KEY_VISIT_PRESET] = "aDBS Calibration & Audit"
        captured_preset_cbs[0]()
        self.assertEqual(
            st.session_state.get("_pending_sb_pill_sync"),
            (True, "Calibration Tests"),
        )

        # aDBS Calibration & Audit with 2 matching mods via direct render
        st.session_state.clear()
        st.session_state[view_mod.KEY_VISIT_PRESET] = "aDBS Calibration & Audit"
        dv.display_clinical_visit_presets(
            ["Calibration Tests", "BrainSense LFP"]
        )
        self.assertTrue(st.session_state["workspace_multi_stack_mode"])

        # aDBS Calibration & Audit with LFP Timeline pre-opens residency lens
        st.session_state.clear()
        st.session_state[view_mod.KEY_VISIT_PRESET] = "aDBS Calibration & Audit"
        dv.display_clinical_visit_presets(["LFP Timeline", "Calibration Tests"])
        self.assertEqual(
            st.session_state.get("LFP_additional_info"),
            ["Adaptive Stimulation Threshold Zone Residency"],
        )

        # Custom Selection transition + radio fallback without segmented_control
        def _no_seg(obj, name):
            if obj is st and name == "segmented_control":
                return False
            return orig_hasattr(obj, name)

        st.session_state[view_mod.KEY_VISIT_PRESET] = "Custom Selection"
        with patch("builtins.hasattr", side_effect=_no_seg):
            dv.display_clinical_visit_presets(["Calibration Tests"])

        # 1b) _render_additional_info_pills branches (empty summary_list,
        # stale session_state filtering, show_header=False, counts badge on
        # LFP_additional_info vs brainsense_additional_info, default list,
        # non-list return from st.pills, and no-st.pills multiselect fallback)
        st.session_state.clear()
        self.assertEqual(
            dv.display_data_selection(
                "View Additional Information", [], "LFP_additional_info"
            ),
            [],
        )
        tl_lens_opts = [
            "Adaptive Stimulation Threshold Zone Residency",
            "Peri-Event LFP Response",
            "Circadian Actigraphy Heatmap",
            "Custom Extra Lens",
        ]
        dv.timeline_lens_counts = {
            "Peri-Event LFP Response": 6,
            "Circadian Actigraphy Heatmap": 0,
        }
        st.session_state.clear()
        st.session_state["LFP_additional_info"] = [
            "Peri-Event LFP Response",
            "Stale Removed Lens",
        ]
        out_lens = dv.display_data_selection(
            "View Additional Information",
            tl_lens_opts,
            "LFP_additional_info",
        )
        self.assertEqual(out_lens, ["Peri-Event LFP Response"])

        # Streaming additional_info with default list & show_header=False
        st.session_state.clear()
        bs_opts = [
            "Monopolar Review (MCR) & Lead Map",
            "Spectrogram",
            "Scalogram",
            "Beta Burst & FOOOF Peak Trends",
            "Cross-Frequency Coupling",
        ]
        out_bs = dv.display_data_selection(
            "View Additional Information",
            bs_opts,
            "BrainSense Streamingbrainsense_additional_info",
            show_header=False,
            default=["Spectrogram", "Cross-Frequency Coupling"],
        )
        self.assertEqual(out_bs, ["Spectrogram", "Cross-Frequency Coupling"])

        # Non-list return from st.pills -> []
        with patch.object(st, "pills", return_value=None):
            self.assertEqual(
                dv.display_data_selection(
                    "View Additional Information",
                    bs_opts,
                    "BrainSense Streamingbrainsense_additional_info",
                ),
                [],
            )

        # Fallback to st.multiselect when st.pills is absent
        def _no_pills(obj, name):
            if obj is st and name == "pills":
                return False
            return orig_hasattr(obj, name)

        st.session_state["LFP_additional_info"] = [
            "Adaptive Stimulation Threshold Zone Residency",
            "Peri-Event LFP Response",
        ]
        with patch("builtins.hasattr", side_effect=_no_pills):
            multi_out = dv.display_data_selection(
                "View Additional Information",
                tl_lens_opts,
                "LFP_additional_info",
            )
        self.assertEqual(
            multi_out,
            [
                "Adaptive Stimulation Threshold Zone Residency",
                "Peri-Event LFP Response",
            ],
        )

        # Stale session_state cleanup on standard st.multiselect keys
        st.session_state["denoise_stale_k"] = [
            "Bandpass Filter",
            "Stale Denoise Step",
        ]
        denoise_out = dv.display_data_selection(
            "Select Further Denoising Pipeline",
            ["Bandpass Filter"],
            "denoise_stale_k",
        )
        self.assertEqual(denoise_out, ["Bandpass Filter"])
        self.assertEqual(
            st.session_state["denoise_stale_k"], ["Bandpass Filter"]
        )

        # 2) _render_workspace_modality_selector branches
        opts = ["BrainSense Streaming", "Indefinite Streaming"]
        disp_lbls = {m: m for m in opts}

        # 0) stack_key absent -> False, plus external pill cleared to None
        st.session_state.clear()
        st.session_state["_workspace_active_modality_pill"] = None
        st.session_state["_workspace_active_modality_prev"] = opts[0]
        dv._render_workspace_modality_selector(
            "Select", opts, show_header=False, display_labels=disp_lbls
        )

        # a) stack_key=False, stack_prev_key=False, len(cur_ds) > 1 -> auto-on
        st.session_state.clear()
        st.session_state["workspace_multi_stack_mode"] = False
        st.session_state["_workspace_multi_stack_prev"] = False
        st.session_state["data_summary"] = list(opts)
        dv._render_workspace_modality_selector(
            "Select", opts, show_header=False, display_labels=disp_lbls
        )
        self.assertTrue(st.session_state["workspace_multi_stack_mode"])

        # b) stack_key=True, stack_prev_key=False; capture callbacks
        st.session_state.clear()
        st.session_state["workspace_multi_stack_mode"] = True
        st.session_state["_workspace_multi_stack_prev"] = False
        st.session_state["data_summary"] = [opts[0]]
        captured_ws_cbs: dict[str, object] = {}

        def _cap_toggle(*args, **kwargs):
            del args
            if kwargs.get("on_change") is not None:
                captured_ws_cbs["toggle"] = kwargs["on_change"]
            return st.session_state.get(kwargs.get("key"), False)

        def _cap_ms(*args, **kwargs):
            del args
            if kwargs.get("on_change") is not None:
                captured_ws_cbs["ms"] = kwargs["on_change"]
            return st.session_state.get(kwargs.get("key"), [])

        with (
            patch.object(st, "toggle", side_effect=_cap_toggle),
            patch.object(st, "multiselect", side_effect=_cap_ms),
        ):
            dv._render_workspace_modality_selector(
                "Select", opts, show_header=False, display_labels=disp_lbls
            )

        # Fire toggle callback with stack=False and multiselect callback
        st.session_state["workspace_multi_stack_mode"] = False
        st.session_state["data_summary"] = list(opts)
        captured_ws_cbs["toggle"]()  # type: ignore[operator]
        st.session_state["data_summary"] = ["INVALID", opts[1]]
        captured_ws_cbs["ms"]()  # type: ignore[operator]
        self.assertEqual(
            st.session_state.get("_pending_top_stack_sync"), [opts[1]]
        )
        st.session_state["_canonical_stack_order"] = list(opts)
        st.session_state["data_summary"] = [opts[0], opts[1]]
        captured_ws_cbs["ms"]()  # type: ignore[operator]
        self.assertEqual(
            st.session_state.get("_canonical_stack_order"), [opts[0], opts[1]]
        )
        st.session_state["data_summary"] = [opts[0]]
        captured_ws_cbs["ms"]()  # type: ignore[operator]
        self.assertEqual(
            st.session_state.get("_canonical_stack_order"), [opts[0]]
        )
        self.assertEqual(
            st.session_state.get("_sidebar_stacked_modalities_nav"), [opts[0]]
        )

        # c) stack turned OFF externally + ext_pill=None & pill callback
        st.session_state.clear()
        st.session_state["workspace_multi_stack_mode"] = False
        st.session_state["_workspace_multi_stack_prev"] = True
        st.session_state["_workspace_active_modality_pill"] = None
        st.session_state["_workspace_active_modality_prev"] = opts[0]
        pill_cbs: list = []

        def _ws_seg_none(*args, **kwargs):
            del args
            if kwargs.get("on_change") is not None:
                pill_cbs.append(kwargs["on_change"])
            return None

        with patch.object(st, "segmented_control", side_effect=_ws_seg_none):
            res_ws = dv._render_workspace_modality_selector(
                "Select", opts, show_header=True, display_labels=disp_lbls
            )
        self.assertEqual(res_ws, [])
        if pill_cbs:
            st.session_state["_workspace_active_modality_pill"] = None
            pill_cbs[0]()
            st.session_state["_workspace_active_modality_pill"] = opts[0]
            pill_cbs[0]()

        # d) segmented_control absent & ext_pill="INVALID"
        st.session_state.clear()
        st.session_state["workspace_multi_stack_mode"] = False
        st.session_state["_workspace_active_modality_pill"] = "INVALID"
        st.session_state["_workspace_active_modality_prev"] = opts[0]
        with patch("builtins.hasattr", side_effect=_no_seg):
            dv._render_workspace_modality_selector(
                "Select", opts, show_header=False, display_labels=disp_lbls
            )

        # 3) aggrid_selection & display_readonly_dataframe branches
        st.session_state.clear()
        st.session_state["_snapshot_aggrid_preselect"] = "corrupted_non_dict"
        with patch.object(
            view_mod,
            "AgGrid",
            return_value={"selected_rows": pd.DataFrame([{"CustomCol": "A"}])},
        ):
            sel_a = dv.aggrid_selection(
                [{"CustomCol": "A"}, {"CustomCol": "B"}],
                selection_mode="multiple",
                key="grid_custom",
            )
        self.assertEqual(len(sel_a), 1)

        # saved_rows as DataFrame without standard id_cols + postback with nodes
        st.session_state.clear()
        st.session_state["_snapshot_aggrid_preselect"] = {
            "grid_post": pd.DataFrame([{"CustomCol": "A"}, {"CustomCol": "B"}])
        }
        with patch.object(
            view_mod,
            "AgGrid",
            return_value=_MockAgGridResponse(
                pd.DataFrame([{"CustomCol": "A"}]),
                grid_response={"nodes": [{"id": "0"}]},
            ),
        ):
            dv.aggrid_selection(
                pd.DataFrame([{"CustomCol": "A"}, {"CustomCol": "B"}]),
                key="grid_post",
            )
        self.assertIn(
            "grid_post", st.session_state["_snapshot_aggrid_preselect"]
        )

        # Empty selection postback deletes key from snap_preselect_map:
        # Case i: matched_int_indices non-empty (len == 2) -> hits inner else
        st.session_state["_snapshot_aggrid_preselect"] = {
            "grid_post": ["bad_row", {"CustomCol": "Z"}]
        }
        with patch.object(
            view_mod,
            "AgGrid",
            return_value=_MockAgGridResponse(
                pd.DataFrame(), grid_response={"nodes": []}
            ),
        ):
            dv.aggrid_selection(
                pd.DataFrame([{"CustomCol": "A"}, {"CustomCol": "B"}]),
                key="grid_post",
            )
        self.assertNotIn(
            "grid_post", st.session_state["_snapshot_aggrid_preselect"]
        )

        # Case ii: matched_int_indices empty + slot_changed with non-dict
        st.session_state.clear()
        st.session_state["_aggrid_prev_slot_grid_slot"] = 1
        st.session_state["_active_aggrid_selections"] = {
            "grid_slot": [{"CustomCol": "A"}]
        }
        st.session_state["_snapshot_aggrid_preselect"] = "not_a_dict"
        with patch.object(
            view_mod,
            "AgGrid",
            return_value=_MockAgGridResponse(
                pd.DataFrame(), grid_response={"nodes": []}
            ),
        ):
            dv.aggrid_selection(
                pd.DataFrame([{"CustomCol": "A"}, {"CustomCol": "B"}]),
                key="grid_slot",
            )

        st.session_state.clear()
        st.session_state["_snapshot_aggrid_preselect"] = {
            "grid_unmatched": [{"CustomCol": "Z"}]
        }
        with patch.object(
            view_mod,
            "AgGrid",
            return_value=_MockAgGridResponse(
                pd.DataFrame(), grid_response={"nodes": []}
            ),
        ):
            dv.aggrid_selection(
                pd.DataFrame([{"CustomCol": "A"}, {"CustomCol": "B"}]),
                key="grid_unmatched",
            )
        self.assertNotIn(
            "grid_unmatched", st.session_state["_snapshot_aggrid_preselect"]
        )

        # Broken session_state setter raising TypeError on active selections
        broken_state = _BrokenStateDict(
            "_active_aggrid_selections",
            {"_snapshot_aggrid_preselect": {"grid_brk": []}},
        )
        with (
            patch.object(st, "session_state", broken_state),
            patch.object(
                view_mod,
                "AgGrid",
                return_value={
                    "selected_rows": pd.DataFrame([{"CustomCol": "A"}])
                },
            ),
        ):
            dv.aggrid_selection(
                pd.DataFrame([{"CustomCol": "A"}]), key="grid_brk"
            )

        dv._localize_aggrid_options(
            pd.DataFrame({"Other": [1]}),
            {
                "columnDefs": [
                    {"field": "MissingField", "headerName": "Missing"}
                ]
            },
        )
        de_df = pd.DataFrame(
            {"Hemisphere": ["Left", "UntranslatedX", ""], "Num": [1, 2, 3]}
        )
        de_opts = {
            "columnDefs": [{"field": "Hemisphere", "headerName": "Hemisphere"}]
        }
        set_ui_lang("zh")
        try:
            with patch.object(st, "dataframe"):
                dv._localize_aggrid_options(de_df, de_opts)
                dv.display_readonly_dataframe(de_df, key="ro_de")
        finally:
            set_ui_lang("en")
        self.assertIn("localeText", de_opts)

        dv.display_readonly_dataframe(None, key="ro_none")
        bad_df = pd.DataFrame({"Col": [1, 2]})
        with (
            patch.object(
                pd.DataFrame, "to_json", side_effect=TypeError("unserializable")
            ),
            patch.object(st, "dataframe") as mock_ro_df,
        ):
            dv.display_readonly_dataframe(bad_df, key="ro_ht", height=240)
        self.assertEqual(mock_ro_df.call_args.kwargs.get("height"), 240)

        # 4) display_table_filter branches
        self.assertTrue(dv.display_table_filter([], "empty_sel").empty)

        df_survey = pd.DataFrame(
            [
                {
                    "Survey Pass": "Pass 1/3",
                    "Date Time": "2025-02-10 09:10:00",
                    "Hemisphere": "Left",
                },
                {
                    "Survey Pass": "Pass 2/3",
                    "Date Time": "2025-02-10 09:10:05",
                    "Hemisphere": "Left",
                },
            ]
        )
        # Auto-companion ON -> auto-expands & reruns (non-dict and dict maps)
        for init_map in ("not_a_dict", {}):
            st.session_state.clear()
            st.session_state["_prev_survey_dt_set_survey_sel"] = []
            st.session_state["_snapshot_aggrid_preselect"] = (
                dict(init_map) if isinstance(init_map, dict) else init_map
            )
            st.session_state["_active_aggrid_selections"] = (
                dict(init_map) if isinstance(init_map, dict) else init_map
            )
            with (
                patch.object(
                    dv,
                    "aggrid_selection",
                    return_value=df_survey.iloc[[0]].copy(),
                ),
                patch.object(
                    DataProcessor,
                    "expand_survey_companion_passes",
                    return_value=df_survey.copy(),
                ),
                patch.object(st, "rerun"),
            ):
                dv.display_table_filter(df_survey, "survey_sel")

        # Auto-companion OFF -> button=False and button=True, plus empty reset
        for btn_val in (False, True):
            st.session_state.clear()
            st.session_state["survey_sel_grid_auto_companion"] = False
            st.session_state["_snapshot_aggrid_preselect"] = "not_a_dict"
            st.session_state["_active_aggrid_selections"] = "not_a_dict"
            with (
                patch.object(
                    dv,
                    "aggrid_selection",
                    return_value=df_survey.iloc[[0]].copy(),
                ),
                patch.object(
                    DataProcessor,
                    "expand_survey_companion_passes",
                    return_value=df_survey.copy(),
                ),
                patch.object(st, "button", return_value=btn_val),
                patch.object(st, "rerun"),
            ):
                dv.display_table_filter(df_survey, "survey_sel")

        with patch.object(dv, "aggrid_selection", return_value=pd.DataFrame()):
            dv.display_table_filter(df_survey, "survey_sel")

        # Timeline Event Marker consistency (>3 matched + 1 extra + 1 skipped)
        df_fft_matched = pd.DataFrame(
            [
                {
                    "Date Time": f"2025-02-10 12:0{i}:00",
                    "Event ID": str(i),
                    "Event Name": f"Mark{i}",
                }
                for i in range(4)
            ]
        )
        df_fft_ev = pd.concat(
            [
                df_fft_matched,
                pd.DataFrame(
                    [
                        {
                            "Date Time": "2025-02-10 13:00:00",
                            "Event ID": "50",
                            "Event Name": "ExtraTableRow",
                        }
                    ]
                ),
            ],
            ignore_index=True,
        )
        tl_events = df_fft_matched.to_dict(orient="records") + [
            {
                "Date Time": "2025-02-10 12:59:00",
                "Event ID": "99",
                "Event Name": "NoFFT",
            }
        ]
        st.session_state.clear()
        st.session_state[view_mod.KEY_LFP_SELECTED_EVENTS] = tl_events
        with patch.object(
            dv, "aggrid_selection", return_value=df_fft_matched.copy()
        ):
            dv.display_table_filter(
                df_fft_ev, "lfp_frequency_snapshots_fft_event_selection"
            )

        for pre_init in ("not_a_dict", {}):
            st.session_state["_snapshot_aggrid_preselect"] = (
                dict(pre_init) if isinstance(pre_init, dict) else pre_init
            )
            st.session_state["_active_aggrid_selections"] = (
                dict(pre_init) if isinstance(pre_init, dict) else pre_init
            )
            with (
                patch.object(
                    dv, "aggrid_selection", return_value=pd.DataFrame()
                ),
                patch.object(st, "button", return_value=True),
                patch.object(st, "rerun"),
            ):
                dv.display_table_filter(
                    df_fft_ev.to_dict(orient="records"),
                    "lfp_frequency_snapshots_fft_event_selection",
                )

        # Selected timeline events with zero matches in FFT table
        st.session_state.clear()
        st.session_state[view_mod.KEY_LFP_SELECTED_EVENTS] = [
            {
                "Date Time": "2099-01-01 00:00:00",
                "Event ID": "999",
                "Event Name": "Unmatched",
            }
        ]
        with patch.object(dv, "aggrid_selection", return_value=pd.DataFrame()):
            dv.display_table_filter(
                df_fft_ev, "lfp_frequency_snapshots_fft_event_selection"
            )

        # 5) outlier_removal, loading_banner & bottom_export_report_section
        st.session_state["out_nf_no_filter"] = True
        self.assertIsNone(dv.display_outlier_removal("out_nf", inline=False))
        self.assertIsNotNone(dv.display_outlier_removal("out_in", inline=True))

        with patch.object(
            view_mod,
            "render_loading_banner_html",
            side_effect=OSError("missing banner"),
        ):
            slot = dv.display_loading_banner("Loading...")
            self.assertIsNotNone(slot)

        st.session_state.clear()
        mock_model = MagicMock(
            is_snapshot_mode=True,
            snapshot_meta=None,
            snapshot_ui_state={
                "export_report_clinician_notes": "Restored note from UI state"
            },
            patient_info={
                "First Name": "Jane",
                "Last Name": "Doe",
                "Patient ID": "P1",
            },
            dev_info={},
            akku_info={},
            lead_config_info={},
        )
        mock_model.build_snapshot_export_bytes.return_value = b"{}"
        mock_model.generate_emr_clinical_note.return_value = "Localized EMR"
        dv.display_bottom_export_report_section(mock_model, "not_a_dict")  # type: ignore[arg-type]
        dv.display_bottom_export_report_section(
            mock_model, {"selected_data": []}
        )
        st.session_state["_clinician_notes_owner_id"] = ("old_fp", "", "", "")
        dl_cbs: list = []

        def _cap_dl(*args, **kwargs):
            del args
            if callable(kwargs.get("data")):
                dl_cbs.append(kwargs["data"])
            return False

        with (
            patch.object(
                st, "text_input", side_effect=lambda l, value="", **kw: value
            ),
            patch.object(st, "download_button", side_effect=_cap_dl),
            patch.object(
                dv,
                "generate_readonly_html_report",
                return_value=b"<html></html>",
            ),
        ):
            dv.display_bottom_export_report_section(
                mock_model, {"selected_data": ["BrainSenseTimeDomain"]}
            )
            st.session_state["export_report_emr_lang"] = "DE — Deutsch"
            dv.display_bottom_export_report_section(
                mock_model, {"selected_data": ["BrainSenseTimeDomain"]}
            )
            st.session_state["export_report_emr_lang"] = "ZH — 中文"
            dv.display_bottom_export_report_section(
                mock_model, {"selected_data": ["BrainSenseTimeDomain"]}
            )
        self.assertEqual(
            st.session_state.get("export_report_clinician_notes"),
            "Restored note from UI state",
        )
        for dl_fn in dl_cbs[:2]:
            self.assertIsInstance(dl_fn(), bytes)

        # Cover both _mod present and absent in _bind_view_mixins_to_facade
        mod_name = view_mod.TimelineViewMixin.__module__
        saved_mod = sys.modules.pop(mod_name, None)
        try:
            view_mod._bind_view_mixins_to_facade()
        finally:
            if saved_mod is not None:
                sys.modules[mod_name] = saved_mod
        view_mod._bind_view_mixins_to_facade()
        self.assertIs(sys.modules[mod_name].__dict__["DataView"], DataView)


class TestStackSelectionOrderAndMypyGuards(unittest.TestCase):
    """Regression suite for AppTest/AgGrid selection ordering and Category 1
    supplemental mypy guards.
    """

    def test_stack_selection_order_contract_across_aggrid_idle_and_locales(
        self,
    ) -> None:
        """Verify 1->3->2->1, 2->3->2, and 1->3->1 selection ordering across
        no grid, existing grid, newly mounted grids, idle reruns, and locales.
        """
        from streamlit.testing.v1 import AppTest

        app_code = """
import streamlit as st
from core.i18n import install_streamlit_i18n_adapter
from view import DataView

st.session_state["commonsense_ui_lang"] = st.query_params.get("lang", "en")
install_streamlit_i18n_adapter()
opts = ["BrainSense Streaming", "BrainSense Survey", "Indefinite Streaming"]
if "audit_init" not in st.session_state:
    st.session_state["audit_init"] = True
    st.session_state["data_summary"] = opts[:int(st.query_params.get("initial", "2"))]
    st.session_state["workspace_multi_stack_mode"] = True
    st.session_state["_workspace_multi_stack_prev"] = True
    st.session_state["_sidebar_multi_stack_toggle"] = True
    st.session_state["_sidebar_multi_stack_prev"] = True
v = DataView()
v.display_info_sidebar({}, {}, {}, {}, available_modalities=opts)
selected = v._render_workspace_modality_selector("Fields", opts, True, {})
if st.query_params.get("grid_mode", "mounted") != "none":
    for item in st.session_state.get("data_summary", []):
        v.aggrid_selection(
            [{"Recording": "Synthetic " + item, "Channel": "0-3"}],
            key="audit_grid_" + item,
            height=150,
        )
st.session_state["_observed_selected"] = list(selected)
"""
        opts = [
            "BrainSense Streaming",
            "BrainSense Survey",
            "Indefinite Streaming",
        ]
        for grid_mode in ("none", "mounted"):
            for lang in ("en", "de", "zh"):
                for idle in (0, 1, 2):
                    for initial_count, seq_targets in (
                        (1, [opts[:1], opts, opts[:2], opts[:1]]),
                        (1, [opts[:1], opts, opts[:1]]),
                        (2, [opts[:2], opts, opts[:2], opts[:1]]),
                    ):
                        at = AppTest.from_string(app_code, default_timeout=180)
                        at.query_params["lang"] = lang
                        at.query_params["initial"] = str(initial_count)
                        at.query_params["grid_mode"] = grid_mode
                        at.run()

                        # Step 1: Select all in sidebar multiselect
                        at.multiselect(
                            key="_sidebar_stacked_modalities_nav"
                        ).set_value(seq_targets[1]).run()
                        self.assertEqual(
                            list(
                                at.session_state.filtered_state.get(
                                    "data_summary", []
                                )
                            ),
                            seq_targets[1],
                        )
                        for _ in range(idle):
                            at.run()
                            self.assertEqual(
                                list(
                                    at.session_state.filtered_state.get(
                                        "data_summary", []
                                    )
                                ),
                                seq_targets[1],
                            )

                        # Subsequent user deselections in top multiselect
                        for target in seq_targets[2:]:
                            at.multiselect(key="data_summary").set_value(
                                target
                            ).run()
                            self.assertEqual(
                                list(
                                    at.session_state.filtered_state.get(
                                        "data_summary", []
                                    )
                                ),
                                target,
                            )

    def test_supplemental_mypy_category1_none_metadata_guards(self) -> None:
        """Verify Category 1 guards handle explicit None values in dicts."""
        from dsp.pac_cfc import PacCfcProcessor
        from dsp.streaming import StreamingProcessor

        sig = np.sin(2.0 * np.pi * 20.0 * np.arange(512) / 250.0)
        runs, gaps = PacCfcProcessor._extract_valid_contiguous_runs(
            sig,
            250.0,
            base_segments=[
                {
                    "sample_start": None,
                    "sample_end": None,
                    "wall_start_s": None,
                }
            ],
            base_gaps=[
                {
                    "sample_idx": None,
                    "wall_start_s": None,
                    "wall_end_s": None,
                    "missing_s": None,
                    "missing_ms": None,
                    "missing_packets": None,
                    "type": None,
                    "inter_gap_s": None,
                }
            ],
        )
        self.assertEqual(len(runs), 1)
        self.assertEqual(len(gaps), 1)
        self.assertEqual(gaps[0]["wall_start_s"], 0.0)

        res_pats = StreamingProcessor.apply_pats_ecg_removal(
            [
                {
                    "key": "FlatRec",
                    "SampleRateInHz": None,
                    "TimeDomainData": sig[:64].tolist(),
                },
                {
                    "key": "ChRec",
                    "ZERO_TWO_LEFT": {
                        "SampleRateInHz": None,
                        "TimeDomainData": sig[:64].tolist(),
                    },
                },
            ]
        )
        self.assertIn("timedomain_data", res_pats)

        with patch.object(
            DataProcessor,
            "_get_cached_beta_analysis",
            return_value={
                "success": True,
                "fooof_global": {"freqs": [20.0]},
                "beta_peak": {"is_fallback": False, "cf": None, "pw_db": None},
                "bursts": [{"duration_ms": None}],
            },
        ):
            mcr = DataProcessor.prepare_monopolar_review_ranking(
                [
                    {
                        "key": "Survey-1",
                        "ZERO_ONE_LEFT": {
                            "TimeDomainData": sig.tolist(),
                            "SampleRateInHz": 250.0,
                        },
                    }
                ]
            )
            self.assertIn("hemispheres", mcr)


if __name__ == "__main__":
    unittest.main()
