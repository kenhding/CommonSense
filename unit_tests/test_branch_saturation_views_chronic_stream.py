"""
Exhaustive statement and branch saturation tests for in-clinic streaming and
chronic timeline view mixins (`views/streaming_view.py` and
`views/timeline_view.py`).
"""

# pylint: disable=protected-access,too-many-lines,too-many-public-methods

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from processor import DataProcessor
from view import DataView
import views.timeline_view as timeline_view_mod
from views.streaming_view import _format_target_band_vrect_label
from views.timeline_view import TimelineNavResult


class _SessionDict(dict):
    """Attribute-accessible dict mirroring Streamlit session_state."""

    def __getattr__(self, item):
        try:
            return self[item]
        except KeyError as exc:
            raise AttributeError(item) from exc

    def __setattr__(self, key, value):
        self[key] = value


class _UIHarness:
    """Lightweight in-process Streamlit mock harness for UI tests."""

    def __init__(
        self,
        overrides=None,
        session_init=None,
        invoke_format_func=True,
        reject_vertical_alignment=False,
    ):
        self.overrides = dict(overrides or {})
        self.session_state = _SessionDict(session_init or {})
        self.invoke_format_func = invoke_format_func
        self.reject_vertical_alignment = reject_vertical_alignment
        self.markdowns = []
        self.captions = []
        self.warnings = []
        self.infos = []
        self.errors = []
        self.successes = []
        self.metrics = []
        self.figures = []
        self.widget_options = {}
        self.reruns = 0

    def rerun(self):
        self.reruns += 1

    def _resolve(self, label, key, fallback):
        for lookup in (key, label):
            if lookup is not None and lookup in self.overrides:
                val = self.overrides[lookup]
                return val(label, key, fallback) if callable(val) else val
        if key is not None and key in self.session_state:
            return self.session_state[key]
        return fallback

    def _ctx(self):
        return _UICtx(self)

    def columns(self, spec, **kwargs):
        if self.reject_vertical_alignment and "vertical_alignment" in kwargs:
            raise TypeError("vertical_alignment unsupported")
        count = spec if isinstance(spec, int) else len(spec)
        return [self._ctx() for _ in range(max(1, count))]

    def tabs(self, labels, **kwargs):
        del kwargs
        return [self._ctx() for _ in labels]

    def expander(self, *args, **kwargs):
        del args, kwargs
        return self._ctx()

    def popover(self, *args, **kwargs):
        del args, kwargs
        return self._ctx()

    def container(self, *args, **kwargs):
        del args, kwargs
        return self._ctx()

    def spinner(self, *args, **kwargs):
        del args, kwargs
        return self._ctx()

    def empty(self):
        return self._ctx()

    def markdown(self, body, **kwargs):
        del kwargs
        self.markdowns.append(str(body))

    def html(self, body, **kwargs):
        del kwargs
        self.markdowns.append(str(body))

    def caption(self, body, **kwargs):
        del kwargs
        self.captions.append(str(body))

    def warning(self, body, **kwargs):
        del kwargs
        self.warnings.append(str(body))

    def info(self, body, **kwargs):
        del kwargs
        self.infos.append(str(body))

    def error(self, body, **kwargs):
        del kwargs
        self.errors.append(str(body))

    def success(self, body, **kwargs):
        del kwargs
        self.successes.append(str(body))

    def subheader(self, body, **kwargs):
        del kwargs
        self.markdowns.append(str(body))

    def write(self, *args, **kwargs):
        del kwargs
        self.markdowns.append(" ".join(str(a) for a in args))

    def divider(self):
        return None

    def metric(self, label, value, delta=None, **kwargs):
        del kwargs
        self.metrics.append((str(label), str(value), delta))

    def plotly_chart(self, fig, **kwargs):
        del kwargs
        self.figures.append(fig)

    def button(self, label, key=None, **kwargs):
        on_click = kwargs.get("on_click")
        cb_args = kwargs.get("args", ())
        cb_kwargs = kwargs.get("kwargs", {})
        res = bool(self._resolve(label, key, False))
        if res and callable(on_click):
            on_click(*cb_args, **cb_kwargs)
        return res

    def checkbox(self, label, value=False, key=None, **kwargs):
        del kwargs
        res = bool(self._resolve(label, key, value))
        if key is not None:
            self.session_state[key] = res
        return res

    def toggle(self, label, value=False, key=None, **kwargs):
        del kwargs
        res = bool(self._resolve(label, key, value))
        if key is not None:
            self.session_state[key] = res
        return res

    def radio(self, label, options, index=0, key=None, **kwargs):
        fmt = kwargs.get("format_func")
        opts = list(options)
        if self.invoke_format_func and callable(fmt):
            for opt in opts:
                fmt(opt)
        default = opts[index] if (opts and index is not None) else None
        res = self._resolve(label, key, default)
        if key is not None:
            self.session_state[key] = res
        return res

    def selectbox(self, label, options, index=0, key=None, **kwargs):
        fmt = kwargs.get("format_func")
        opts = list(options)
        if key is not None:
            self.widget_options[key] = opts
        if self.invoke_format_func and callable(fmt):
            for opt in opts:
                fmt(opt)
        default = opts[index] if (opts and index is not None) else None
        res = self._resolve(label, key, default)
        if key is not None:
            self.session_state[key] = res
        return res

    def multiselect(self, label, options, default=None, key=None, **kwargs):
        fmt = kwargs.get("format_func")
        opts = list(options)
        if self.invoke_format_func and callable(fmt):
            for opt in opts:
                fmt(opt)
        fallback = list(default) if default is not None else []
        res = self._resolve(label, key, fallback)
        if key is not None:
            self.session_state[key] = res
        return res

    def segmented_control(
        self, label, options, default=None, key=None, **kwargs
    ):
        del kwargs
        opts = list(options)
        fallback = default if default is not None else (opts[0] if opts else "")
        res = self._resolve(label, key, fallback)
        if key is not None:
            self.session_state[key] = res
        return res

    def pills(self, label, options, default=None, key=None, **kwargs):
        return self.segmented_control(
            label, options, default=default, key=key, **kwargs
        )

    def slider(
        self,
        label,
        min_value=None,
        max_value=None,
        value=None,
        step=None,
        key=None,
        **kwargs,
    ):
        del max_value, step, kwargs
        fallback = value if value is not None else min_value
        res = self._resolve(label, key, fallback)
        if key is not None:
            self.session_state[key] = res
        return res

    def select_slider(self, label, options, value=None, key=None, **kwargs):
        fmt = kwargs.get("format_func")
        opts = list(options)
        if key is not None:
            self.widget_options[key] = opts
        if self.invoke_format_func and callable(fmt):
            for opt in opts[:2]:
                fmt(opt)
        fallback = value if value is not None else (opts[0] if opts else None)
        res = self._resolve(label, key, fallback)
        if key is not None:
            self.session_state[key] = res
        return res

    def number_input(
        self,
        label,
        min_value=None,
        max_value=None,
        value=0.0,
        step=None,
        key=None,
        **kwargs,
    ):
        del min_value, max_value, step, kwargs
        res = self._resolve(label, key, value)
        if key is not None:
            self.session_state[key] = res
        return res

    def text_input(self, label, value="", key=None, **kwargs):
        del kwargs
        res = self._resolve(label, key, value)
        if key is not None:
            self.session_state[key] = res
        return res

    def data_editor(self, df, key=None, **kwargs):
        del kwargs
        return self._resolve(str(key or "data_editor"), key, df)


class _UICtx:
    """Context-manager proxy forwarding widget calls to `_UIHarness`."""

    def __init__(self, harness):
        self._harness = harness

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        del exc_type, exc_val, exc_tb
        return False

    def __getattr__(self, name):
        return getattr(self._harness, name)


@contextmanager
def _patched_st(
    overrides=None,
    session_init=None,
    invoke_format_func=True,
    reject_vertical_alignment=False,
):
    """Patch global `streamlit` attributes with `_UIHarness`."""
    ui = _UIHarness(
        overrides=overrides,
        session_init=session_init,
        invoke_format_func=invoke_format_func,
        reject_vertical_alignment=reject_vertical_alignment,
    )
    with patch.multiple(
        st,
        session_state=ui.session_state,
        columns=ui.columns,
        tabs=ui.tabs,
        expander=ui.expander,
        popover=ui.popover,
        container=ui.container,
        spinner=ui.spinner,
        empty=ui.empty,
        markdown=ui.markdown,
        html=ui.html,
        caption=ui.caption,
        warning=ui.warning,
        info=ui.info,
        error=ui.error,
        success=ui.success,
        subheader=ui.subheader,
        write=ui.write,
        divider=ui.divider,
        metric=ui.metric,
        plotly_chart=ui.plotly_chart,
        button=ui.button,
        checkbox=ui.checkbox,
        toggle=ui.toggle,
        radio=ui.radio,
        selectbox=ui.selectbox,
        multiselect=ui.multiselect,
        segmented_control=ui.segmented_control,
        pills=ui.pills,
        slider=ui.slider,
        select_slider=ui.select_slider,
        number_input=ui.number_input,
        text_input=ui.text_input,
        data_editor=ui.data_editor,
        rerun=ui.rerun,
    ):
        yield ui


class TestStreamingViewBranchSaturation(unittest.TestCase):
    """Exhaustive branch coverage suite for `views/streaming_view.py`."""

    def setUp(self):
        self.view = DataView()

    def test_target_band_label_and_integrity_banner_branches(self):
        """Cover Extended Beta label and critical triage alert branches."""
        self.assertEqual(
            _format_target_band_vrect_label((13.0, 35.0)),
            "Extended Beta (13–35 Hz)",
        )
        self.assertEqual(
            _format_target_band_vrect_label((13.0, 30.0)), "Beta (13–30 Hz)"
        )
        self.assertEqual(
            _format_target_band_vrect_label((4.0, 12.0)),
            "Theta–Alpha (4–12 Hz)",
        )
        self.assertEqual(
            _format_target_band_vrect_label((4.0, 8.0)), "Theta (4–8 Hz)"
        )
        self.assertEqual(
            _format_target_band_vrect_label((60.0, 90.0)), "Gamma (60–90 Hz)"
        )
        self.assertEqual(
            _format_target_band_vrect_label((15.0, 22.0)),
            "Target (15–22 Hz)",
        )

        integrity_report = {
            "has_any_issue": False,
            "total_channels": 2,
            "clean_channels": 2,
            "files": [
                {
                    "filename": "clean.json",
                    "abnormal_end": False,
                    "fully_read": True,
                    "complete_td": 1,
                    "total_td": 1,
                }
            ],
            "channel_issues": [],
        }
        triage_report = {
            "alerts": [
                "non_dict_entry",
                {"severity": "warning", "title": "Minor", "detail": "Warn"},
                {
                    "severity": "critical",
                    "title": "Lead Open Circuit",
                    "detail": "Impedance > 10 kOhm",
                },
            ]
        }
        with _patched_st() as ui_crit:
            self.view.display_session_integrity_banner(
                integrity_report,
                triage_report=triage_report,
                include_critical_triage=True,
            )
            joined = "\n".join(ui_crit.markdowns)
            self.assertIn("Lead Open Circuit", joined)
            self.assertIn("emergency_home", joined)

        with _patched_st() as ui_no_crit:
            self.view.display_session_integrity_banner(
                integrity_report,
                triage_report=triage_report,
                include_critical_triage=False,
            )
            joined_nc = "\n".join(ui_no_crit.markdowns)
            self.assertNotIn("Lead Open Circuit", joined_nc)

    def test_display_brainsense_lfp_fallbacks_and_titration(self):
        """Cover SampleRateInHz fallback, zero-fs fallback, and titration."""
        n_pts = 40
        left_ma = [1.0] * 20 + [2.0] * 20
        left_lfp = [120.0] * 20 + [55.0] * 20
        lfp_data = [
            {
                "key": "Rec_Fs2",
                "SampleRateInHz": 2.0,
                "StimRateHz": "130 Hz",
                "PulseWidthUs": "60 µs",
                "MonitorFreqHz": {"Left": 18.5},
                "Left_LFP": left_lfp,
                "Left_mA": left_ma,
                "Right_LFP": [],
                "Right_mA": [],
            },
            {
                "key": "Rec_ZeroFs",
                "SampleRateInHz": 0.0,
                "Left_LFP": [float(i) for i in range(n_pts)],
                "Left_mA": [0.0] * n_pts,
                "Right_LFP": [10.0] * n_pts,
                "Right_mA": [0.5] * n_pts,
            },
        ]
        with _patched_st() as ui:
            self.view.display_brainsense_lfp(lfp_data)
            self.assertGreaterEqual(len(ui.figures), 1)
            fig0 = ui.figures[0]
            fig0_y = [
                [float(v) for v in tr_obj.y]
                for tr_obj in fig0.data
                if getattr(tr_obj, "y", None) is not None
            ]
            self.assertTrue(
                any(np.allclose(arr, left_lfp) for arr in fig0_y),
                msg=f"Expected Left_LFP y-trace in {fig0_y}",
            )
            self.assertTrue(
                any(np.allclose(arr, left_ma) for arr in fig0_y),
                msg=f"Expected Left_mA y-trace in {fig0_y}",
            )
            lfp_tr = next(
                tr_obj
                for tr_obj in fig0.data
                if "Rec_Fs2 | Left LFP" in str(getattr(tr_obj, "name", ""))
            )
            exp_x = [0.5 * i for i in range(n_pts)]
            self.assertTrue(np.allclose([float(v) for v in lfp_tr.x], exp_x))
            self.assertAlmostEqual(float(np.max(lfp_tr.y)), 120.0, places=3)
            self.assertAlmostEqual(float(np.min(lfp_tr.y)), 55.0, places=3)
            self.assertIn("LFP", str(fig0.layout.yaxis.title.text or ""))
            self.assertIn("mA", str(fig0.layout.yaxis2.title.text or ""))
            self.assertTrue(
                any("Titration" in m or "Adaptive" in m for m in ui.markdowns)
            )

        # Verify gap None preservation and shared-axis (use_subplots=False) mode
        gapped_lfp = [120.0, None, 55.0, 55.0]
        with _patched_st() as ui_gap:
            self.view.display_brainsense_lfp(
                [
                    {
                        "key": "Rec_Gap",
                        "SampleRateInHz": 2.0,
                        "Left_LFP": gapped_lfp,
                        "Left_mA": [1.0, None, 2.0, 2.0],
                        "Right_LFP": [],
                        "Right_mA": [],
                    }
                ],
                use_subplots=False,
            )
            self.assertGreaterEqual(len(ui_gap.figures), 1)
            gap_tr = next(
                tr_obj
                for tr_obj in ui_gap.figures[0].data
                if "Rec_Gap | Left LFP" in str(getattr(tr_obj, "name", ""))
            )
            self.assertIsNone(list(gap_tr.y)[1])
            self.assertEqual([gap_tr.y[0], gap_tr.y[2]], [120.0, 55.0])

    def test_streaming_dose_response_card_all_strategies_and_edges(self):
        """Cover early exits, step-down, peak/manual/landmark & zero-span mA."""
        with _patched_st() as ui_empty:
            self.view._render_streaming_dose_response_card(
                {"has_titration": False}, hemi_label="Left", key_prefix="rec0"
            )
            self.view._render_streaming_dose_response_card(
                {"has_titration": True, "steps": [{"ma_level": 1.0}]},
                hemi_label="Left",
                key_prefix="rec0b",
            )
            self.assertEqual(len(ui_empty.figures), 0)

        steps_zero_span = [
            {
                "ma_level": 1.0,
                "mean_lfp": 40.0,
                "sem_lfp": 2.0,
                "suppression_pct": 0.0,
                "median_lfp": 40.0,
                "q25_lfp": 35.0,
                "q75_lfp": 45.0,
                "pct_change_vs_min_ma": 0.0,
                "duration_s": 12.0,
                "n_samples": 30,
            },
            {
                "ma_level": 2.0,
                "mean_lfp": 90.0,
                "sem_lfp": None,
                "suppression_pct": -125.0,
                "median_lfp": 90.0,
                "q25_lfp": 80.0,
                "q75_lfp": 95.0,
                "pct_change_vs_min_ma": 125.0,
                "duration_s": 12.0,
                "n_samples": 30,
            },
        ]
        td_steps_mismatch = [
            {
                "ma_level": 1.5,
                "mean_lfp": 12.0,
                "sem_lfp": 0.5,
                "suppression_pct": 0.0,
                "median_lfp": 12.0,
                "q25_lfp": 10.0,
                "q75_lfp": 14.0,
                "pct_change_vs_min_ma": 0.0,
                "duration_s": 10.0,
                "n_samples": 2500,
            },
            {
                "ma_level": 2.5,
                "mean_lfp": 6.0,
                "sem_lfp": 0.3,
                "suppression_pct": 50.0,
                "median_lfp": 6.0,
                "q25_lfp": 5.0,
                "q75_lfp": 7.0,
                "pct_change_vs_min_ma": -50.0,
                "duration_s": 10.0,
                "n_samples": 2500,
            },
        ]
        dose_peak = {
            "has_titration": True,
            "steps": steps_zero_span,
            "baseline_ma": 1.0,
            "baseline_lfp": 40.0,
            "peak_suppression_pct": -10.0,
            "peak_ma": 1.0,
            "peak_lfp": 40.0,
            "max_tested_ma": 2.0,
            "max_tested_lfp": 90.0,
            "i_min_ma": None,
            "i_max_ma": None,
            "titration_direction": "step_down",
            "fs_lfp": 2.5,
            "suggested_upper_threshold": 38.0,
            "suggested_lower_threshold": 30.0,
            "td_250hz": {
                "steps": td_steps_mismatch,
                "channel_name": "ZeroTwoLeft",
                "band_label": "13–30 Hz",
                "baseline_ma": 1.5,
                "baseline_uv_rms": 12.0,
                "peak_suppression_pct": -50.0,
                "peak_ma": 2.5,
                "peak_uv_rms": 6.0,
                "max_tested_ma": 2.5,
                "max_tested_uv_rms": 6.0,
                "suggested_upper_uv_rms": 10.0,
                "suggested_lower_uv_rms": 7.5,
                "mapped_upper_au": 80.0,
                "mapped_lower_au": 50.0,
            },
        }
        with _patched_st(
            overrides={
                "rec1_dr_strategy": (
                    "Peak Suppression Step as $I_{\\text{max}}$ "
                    "(with 50% $I_{\\text{max}}$ as $I_{\\text{min}}$)"
                ),
            }
        ) as ui_peak:
            self.view._render_streaming_dose_response_card(
                dose_peak, hemi_label="Left", key_prefix="rec1"
            )
            self.view._render_streaming_dose_response_card(
                {**dose_peak, "titration_direction": "multi_pass"},
                hemi_label="Left",
                key_prefix="rec1_mp",
            )
            self.assertGreaterEqual(len(ui_peak.figures), 2)
            all_dr_y = [
                [float(v) for v in tr_obj.y if v is not None]
                for fig_obj in ui_peak.figures
                for tr_obj in fig_obj.data
                if getattr(tr_obj, "y", None) is not None
            ]
            self.assertTrue(
                any(
                    len(arr) == 2 and np.allclose(arr, [40.0, 90.0])
                    for arr in all_dr_y
                ),
                msg=f"Expected [40.0, 90.0] LFP dose curve in {all_dr_y}",
            )
            self.assertTrue(
                any(
                    len(arr) == 2 and np.allclose(arr, [12.0, 6.0])
                    for arr in all_dr_y
                ),
                msg=f"Expected [12.0, 6.0] 250 Hz dose curve in {all_dr_y}",
            )
            # Also verify x-axis mA steps, secondary-y % suppression, & units
            all_dr_x = [
                [float(v) for v in tr_obj.x if v is not None]
                for fig_obj in ui_peak.figures
                for tr_obj in fig_obj.data
                if getattr(tr_obj, "x", None) is not None
            ]
            self.assertTrue(
                any(
                    len(arr) == 2 and np.allclose(arr, [1.0, 2.0])
                    for arr in all_dr_x
                )
            )
            self.assertTrue(
                any(
                    len(arr) == 2 and np.allclose(arr, [0.0, -125.0])
                    for arr in all_dr_y
                )
            )
            self.assertTrue(
                any(
                    len(arr) == 2 and np.allclose(arr, [0.0, 50.0])
                    for arr in all_dr_y
                )
            )
            self.assertIn("mA", str(ui_peak.figures[0].layout.xaxis.title.text))
            self.assertIn("%", str(ui_peak.figures[0].layout.yaxis2.title.text))

        dose_man = dict(
            dose_peak,
            freq_hz=18.0,
            rate_hz=130.0,
            td_250hz=dict(
                dose_peak["td_250hz"],
                steps=td_steps_mismatch,
                td_bands={
                    "beta": {
                        "steps": td_steps_mismatch,
                        "band_label": "13–30 Hz",
                        "baseline_ma": 1.5,
                        "baseline_uv": 12.0,
                        "peak_suppression_pct": -50.0,
                        "peak_ma": 2.5,
                        "peak_uv": 6.0,
                        "max_tested_ma": 2.5,
                        "max_tested_uv": 6.0,
                        "suggested_upper_uv": 10.0,
                        "suggested_lower_uv": 7.5,
                        "suggested_upper_au": 80.0,
                        "suggested_lower_au": 50.0,
                    }
                },
            ),
        )
        with _patched_st(
            overrides={
                "rec2_dr_strategy": (
                    "Manual Clinician Step Selection (Choose Tested mA)"
                ),
                "rec2_manual_imin": 1.0,
                "rec2_manual_imax": 2.0,
            }
        ) as ui_man:
            self.view._render_streaming_dose_response_card(
                dose_man, hemi_label="Right", key_prefix="rec2"
            )
            self.assertGreaterEqual(len(ui_man.figures), 2)

        dose_man_seeded = dict(
            dose_man,
            i_min_ma=1.0,
            i_max_ma=2.0,
            td_250hz=dict(
                dose_man["td_250hz"],
                steps=steps_zero_span,
                td_bands={
                    "beta": dict(
                        dose_man["td_250hz"]["td_bands"]["beta"],
                        steps=steps_zero_span,
                    )
                },
            ),
        )
        with _patched_st(
            overrides={
                "rec2b_dr_strategy": (
                    "Manual Clinician Step Selection (Choose Tested mA)"
                ),
                "rec2b_manual_imin": 1.0,
                "rec2b_manual_imax": 2.0,
            }
        ) as ui_man2:
            self.view._render_streaming_dose_response_card(
                dose_man_seeded, hemi_label="Right", key_prefix="rec2b"
            )
            self.assertGreaterEqual(len(ui_man2.figures), 2)

        # Equal clinician Imin == Imax + is_ramp_bin=True + terminal cliff note
        steps_with_ramp = [
            dict(dose_man["steps"][0], is_ramp_bin=False),
            dict(
                dose_man["steps"][1],
                is_ramp_bin=True,
                is_brief_hold=True,
            ),
        ]
        dose_man_eq = dict(
            dose_man,
            steps=steps_with_ramp,
            context_blocks=[
                {"ma": 0.0, "lfp": 1800.0, "t_sec": 3.0, "included": True},
                {"ma": 0.5, "lfp": 1200.0, "t_sec": 12.0, "included": False},
            ],
            i_min_ma=1.0,
            i_max_ma=1.0,
            cliff_mode="terminal_cliff_bracket",
        )
        with _patched_st(
            overrides={
                "rec2c_dr_strategy": (
                    "Manual Clinician Step Selection (Choose Tested mA)"
                ),
                "rec2c_manual_imin": 1.0,
                "rec2c_manual_imax": 1.0,
            }
        ) as ui_man_eq:
            self.view._render_streaming_dose_response_card(
                dose_man_eq, hemi_label="Right", key_prefix="rec2c"
            )
            self.assertGreaterEqual(len(ui_man_eq.figures), 1)

        dose_landmarks = dict(
            dose_peak,
            freq_hz=19.53,
            rate_hz=125.0,
            pulse_width_us=60.0,
        )
        dose_landmarks.pop("td_250hz")
        with _patched_st(
            overrides={
                "rec3_dr_strategy": (
                    "LFP Curve Landmarks (ED20 Onset / ED75 Plateau Knee)"
                )
            }
        ) as ui_lm:
            self.view._render_streaming_dose_response_card(
                dose_landmarks, hemi_label="Left", key_prefix="rec3"
            )
            self.assertEqual(len(ui_lm.figures), 1)

        # Cover Tab 2 250 Hz FOI selector modes (Programmed / FOOOF Peak / Custom)
        dose_foi = dict(
            dose_man,
            td_250hz=dict(
                dose_man["td_250hz"],
                foi_source_mode="programmed",
                programmed_foi_hz=15.63,
                fooof_peak_hz=22.4,
                fooof_peak_pw_db=3.8,
                center_hz=15.63,
            ),
        )
        recomp_calls = []

        def _fake_recomp(m_k, c_hz):
            recomp_calls.append((m_k, c_hz))
            if m_k == "fooof_peak":
                return dict(
                    dose_foi["td_250hz"],
                    foi_source_mode="fooof_peak",
                    band_label="FOOOF 22.40 Hz (19.9–24.9 Hz · 256-pt FFT)",
                    center_hz=22.4,
                    f_lo=19.9,
                    f_hi=24.9,
                )
            if c_hz is not None and c_hz > 90.0:
                return {"steps": [{"ma_level": 1.0}]}
            return dict(
                dose_foi["td_250hz"],
                foi_source_mode="custom",
                band_label="Custom FOI 24.50 Hz (22.0–27.0 Hz · 256-pt FFT)",
                center_hz=float(c_hz or 24.5),
                f_lo=22.0,
                f_hi=27.0,
            )

        with _patched_st(
            session_init={"rec_f1_td_tab_pinned": True},
            overrides={"rec_f1_td_foi_mode": "FOOOF Peak (Auto)"},
        ) as ui_foi_auto:
            self.view._render_streaming_dose_response_card(
                dose_foi,
                hemi_label="Left",
                key_prefix="rec_f1",
                td_recompute_fn=_fake_recomp,
            )
            self.assertTrue(any("22.40 Hz" in c for c in ui_foi_auto.captions))
        with _patched_st(
            overrides={
                "rec_f2_td_foi_mode": "Custom (Hz)",
                "rec_f2_td_custom_foi_hz": 24.5,
            }
        ) as ui_foi_cust:
            self.view._render_streaming_dose_response_card(
                dose_foi,
                hemi_label="Left",
                key_prefix="rec_f2",
                td_recompute_fn=_fake_recomp,
            )
            self.assertTrue(any("24.50 Hz" in c for c in ui_foi_cust.captions))
        dose_foi_neg_pw = dict(
            dose_foi,
            freq_hz=None,
            td_250hz=dict(
                dose_foi["td_250hz"],
                programmed_foi_hz=None,
                fooof_peak_hz=None,
                fooof_peak_pw_db=0.0,
            ),
        )
        with _patched_st(overrides={"rec_f3_td_foi_mode": ""}):
            self.view._render_streaming_dose_response_card(
                dose_foi_neg_pw,
                hemi_label="Left",
                key_prefix="rec_f3",
                td_recompute_fn=_fake_recomp,
            )
        with _patched_st(
            overrides={
                "rec_f4_td_foi_mode": "Custom (Hz)",
                "rec_f4_td_custom_foi_hz": 99.0,
            }
        ):
            self.view._render_streaming_dose_response_card(
                dict(
                    dose_foi,
                    td_250hz=dict(dose_foi["td_250hz"], fooof_peak_pw_db=-0.5),
                ),
                hemi_label="Left",
                key_prefix="rec_f4",
                td_recompute_fn=_fake_recomp,
            )
        self.assertGreaterEqual(len(recomp_calls), 3)

    def test_signals_differ_and_decimate_waveform_minmax_edges(self):
        """Cover strided comparison fallback, exact divisibility & all-NaN."""
        self.assertTrue(DataView._signals_differ(np.zeros(5), np.zeros(6)))
        self.assertFalse(DataView._signals_differ(np.array([]), np.array([])))
        self.assertTrue(
            DataView._signals_differ(np.array([0.0, 1.0]), np.array([0.0, 2.0]))
        )
        sig_a = np.zeros(300)
        sig_b = np.zeros(300)
        sig_b[1] = 5.0  # step=2 skips odd indices so strided check is True!
        self.assertTrue(DataView._signals_differ(sig_a, sig_b))

        # Exact divisibility rem == 0: max_points=66 -> n_buckets=32, n_pts=98
        # -> n_mid=96 = 32 * 3 (rem == 0).
        t_98 = np.linspace(0.0, 10.0, 98)
        y_98 = np.sin(t_98)
        td_out, yd_out = DataView._decimate_waveform_minmax(
            t_98, y_98, max_points=66, round_decimals=None
        )
        self.assertLessEqual(len(td_out), 66)
        self.assertEqual(len(td_out), len(yd_out))

        # All-NaN interior -> clean_rows.size == 0
        y_nan = np.full(98, np.nan)
        td_nan, yd_nan = DataView._decimate_waveform_minmax(
            t_98, y_nan, max_points=66
        )
        self.assertGreaterEqual(len(td_nan), 3)
        self.assertTrue(np.isnan(yd_nan[1]))

    def test_streaming_inspector_headers_virtual_seams_and_gaps(self):
        """Cover preview/none header badges, virtual montage, seams & gaps."""
        fs = 250.0
        n_samp = 750
        t_raw = np.arange(n_samp) / fs
        flat_wave = np.zeros(n_samp)

        # Build gap windows containing both stim_switch and packet_drop, and >5
        # pkt_gaps to exercise `+N more` truncation and SQC badge.
        pkt_gaps = [
            {
                "type": "stim_switch" if i in (0, 1) else "packet_drop",
                "gap_kind": "stim_switch" if i in (0, 1) else "packet_drop",
                "sample_before": 50 * (i + 1) - 1,
                "sample_after": 50 * (i + 1),
                "raw_t_sec": float(50 * (i + 1)) / fs,
                "raw_gap_t_s": float(50 * (i + 1)) / fs,
                "t_start": float(50 * (i + 1)) / fs + i * 2.0,
                "t_end": (
                    float(50 * (i + 1)) / fs + i * 2.0
                    if i == 1
                    else float(50 * (i + 1)) / fs + (i + 1) * 2.0
                ),
                "true_t_before_s": float(50 * (i + 1)) / fs + i * 2.0,
                "true_t_after_s": float(50 * (i + 1)) / fs + (i + 1) * 2.0,
                "missing_s": 2.0,
                "gap_duration_s": 2.0,
            }
            for i in range(6)
        ]
        plot_data = [
            {
                "key": "Rec_Stitch",
                "EmptyCh": {"TimeDomainData": None},
                "VirtualLeft": {
                    "TimeDomainData": flat_wave.tolist(),
                    "SampleRateInHz": fs,
                    "VirtualMontage": True,
                    "VirtualFormula": "0-1 = (0-3) - (1-3)",
                    "Integrity": {
                        "packet_drop_gaps": pkt_gaps,
                        "stim_switch_gaps": pkt_gaps[:1],
                        "sqc_artifact": True,
                    },
                    "ConcatenateGaps": True,
                    "ConcatenatedSeamsSec": [0.5, 1.5, 999.0],
                    "StitchedRecordingStarts": [
                        {
                            "raw_t_sec": 0.5,
                            "rec_label": "Recording #2",
                            "short_time": "10:12:00",
                            "inter_gap_s": 6.4,
                        }
                    ],
                    "PairedLfp": {
                        "hemi": "Left",
                        "monitor_freq_hz": 18.0,
                        "stim_rate_hz": "130 Hz",
                        "pulse_width_us": "60 µs",
                        "points": [
                            "not_a_dict",
                            {"sample_idx": 999999, "lfp": 50.0, "ma": 1.0},
                            {"sample_idx": 10, "lfp": 80.0, "ma": None},
                            {"sample_idx": 60, "lfp": 82.0, "ma": None},
                        ],
                    },
                },
            }
        ]
        raw_data = [
            {
                "key": "Rec_Stitch",
                "NonDictMeta": "skip_me",
                "VirtualLeft": {
                    "TimeDomainData": (flat_wave + 1.0).tolist(),
                    "SampleRateInHz": fs,
                },
            }
        ]
        ecg_preview = {
            "Rec_Stitch|VirtualLeft": {
                "applied": False,
                "artifact_suspected": True,
                "r_peaks": [100, 300],
                "template": np.zeros(180),
                "raw_signal": flat_wave + 1.0,
                "clean_signal": flat_wave,
                "cleaned_signal": flat_wave,
                "method": "Template Subtraction",
            }
        }
        stim_preview = {
            "Rec_Stitch|VirtualLeft": {
                "applied": False,
                "artifact_suspected": True,
                "stim_freq_hz": 130.0,
                "period_samples": 1.923,
                "peak_atten_db": 12.0,
                "removed_peaks_hz": [],
                "raw_signal": flat_wave + 1.0,
                "clean_signal": flat_wave,
                "cleaned_signal": flat_wave,
            }
        }

        with (
            patch.object(
                DataProcessor,
                "reconstruct_timedomain_with_gaps",
                return_value=(
                    t_raw + np.linspace(0.0, 12.0, n_samp),
                    flat_wave,
                    pkt_gaps[:3],
                ),
            ),
            _patched_st(
                overrides={
                    "bs_td_gap_time_view_seg": "",
                    "bs_td_gap_axis_mode_seg": "Raw Concatenated Samples",
                }
            ) as ui_raw_axis,
        ):
            fig = self.view.display_brainsense_streaming(
                plot_data,
                "Streaming Test",
                raw_data=raw_data,
                ecg_diagnostics=ecg_preview,
                stim_diagnostics=stim_preview,
                bandpass_params=None,
                key_prefix="bs_td",
                target_band=(150.0, 180.0),
            )
            self.assertIsNotNone(fig)
            self.assertGreaterEqual(len(ui_raw_axis.figures), 2)

        ecg_none_susp = {
            "Rec_Stitch|VirtualLeft": {
                "applied": False,
                "artifact_suspected": False,
                "r_peaks": [100],
                "template": np.zeros(180),
                "raw_signal": flat_wave + 2.0,
                "clean_signal": flat_wave,
                "cleaned_signal": flat_wave,
            }
        }
        stim_none_susp = {
            "Rec_Stitch|VirtualLeft": {
                "applied": False,
                "artifact_suspected": False,
                "stim_freq_hz": 130.0,
                "period_samples": 1.923,
                "peak_atten_db": 0.0,
                "removed_peaks_hz": [120.0],
                "raw_signal": flat_wave + 2.0,
                "clean_signal": flat_wave,
                "cleaned_signal": flat_wave,
            }
        }
        with (
            patch.object(
                DataProcessor,
                "reconstruct_timedomain_with_gaps",
                return_value=(
                    t_raw + np.linspace(0.0, 12.0, n_samp),
                    flat_wave,
                    pkt_gaps[:3],
                ),
            ),
            _patched_st(
                overrides={
                    "bs_td_gap_time_view_seg": None,
                    "bs_td_gap_axis_mode_seg": None,
                }
            ) as ui_recon,
        ):
            self.view.display_brainsense_streaming(
                plot_data,
                "Streaming Recon",
                raw_data=None,
                ecg_diagnostics=ecg_none_susp,
                stim_diagnostics=stim_none_susp,
                bandpass_params=None,
                key_prefix="bs_td",
            )
            self.assertGreaterEqual(len(ui_recon.figures), 2)

        # Header badge fallbacks: unmatched ecg_diagnostics (apply True/False),
        # mixed applied/retained stim_diagnostics, empty unified_time_view_seg
        gap_free_two_ch = [
            {
                "key": "R",
                "ChA": {
                    "TimeDomainData": [1.0, 2.0, 3.0, 4.0] * 10,
                    "SampleRateInHz": fs,
                },
                "ChB": {
                    "TimeDomainData": [2.0, 1.0, 4.0, 3.0] * 10,
                    "SampleRateInHz": fs,
                },
            }
        ]
        for app_flag in (True, False):
            with _patched_st(
                overrides={"bs_td_unified_time_view_seg": ""}
            ) as ui_hdr:
                self.view.display_brainsense_streaming(
                    gap_free_two_ch,
                    "Header Badges",
                    ecg_diagnostics={"Other|Ch": {"applied": True}},
                    ecg_params={"apply_subtraction": app_flag},
                    stim_diagnostics={
                        "R|ChA": {"applied": True},
                        "R|ChB": {"applied": False},
                    },
                    key_prefix="bs_td",
                )
                self.assertGreaterEqual(len(ui_hdr.figures), 1)

    def test_streaming_inspector_zoom_diastole_psd_and_stft_fallbacks(self):
        """Cover 8s zoom, all-QRS diastole, 1-step mA, PSD & STFT errors."""
        fs = 250.0
        bp_on = {"low_freq": 1.0, "high_freq": 100.0, "filter_order": 4}
        short_sig = np.linspace(-5.0, 5.0, 20)
        short_plot = [
            {
                "key": "ShortRec",
                "ZeroThreeLeft": {
                    "TimeDomainData": short_sig.tolist(),
                    "SampleRateInHz": fs,
                    "PairedLfp": {
                        "hemi": "Left",
                        "points": [
                            {"sample_idx": 99999, "lfp": 40.0, "ma": 1.5}
                        ],
                    },
                },
            }
        ]
        short_stim_only = {
            "ShortRec|ZeroThreeLeft": {
                "applied": True,
                "artifact_suspected": True,
                "stim_freq_hz": 130.0,
                "period_samples": 1.923,
                "peak_atten_db": 15.0,
                "removed_peaks_hz": [120.0],
                "raw_signal": short_sig * 1.5,
                "clean_signal": short_sig,
                "cleaned_signal": short_sig,
            }
        }
        short_ecg = {
            "ShortRec|ZeroThreeLeft": {
                "applied": True,
                "artifact_suspected": True,
                "r_peaks": [10],
                "template": np.ones(20),
                "raw_signal": short_sig * 2.0,
                "clean_signal": short_sig,
                "cleaned_signal": short_sig,
            }
        }
        with _patched_st() as ui_stim_fb:
            self.view.display_brainsense_streaming(
                short_plot,
                "Short Stim Only",
                raw_data=None,
                ecg_diagnostics=None,
                stim_diagnostics=short_stim_only,
                bandpass_params=bp_on,
                key_prefix="bs_td",
            )
            self.assertTrue(
                any(
                    "128" in c or "short" in c.lower()
                    for c in ui_stim_fb.captions
                )
            )

        with _patched_st() as ui_diastole:
            self.view.display_brainsense_streaming(
                short_plot,
                "Short Diastole",
                raw_data=None,
                ecg_diagnostics=short_ecg,
                key_prefix="bs_td",
            )
            self.assertGreaterEqual(len(ui_diastole.figures), 1)

        n_long = 2500
        t_long = np.arange(n_long) / fs
        long_sig = np.sin(2.0 * np.pi * 20.0 * t_long) * 20.0
        long_plot = [
            {
                "key": "LongRec",
                "ZeroTwoRight": {
                    "TimeDomainData": (long_sig * 0.75).tolist(),
                    "SampleRateInHz": fs,
                    "PairedLfp": {
                        "hemi": "Right",
                        "monitor_freq_hz": 20.0,
                        "points": [
                            {
                                "sample_idx": 80 * k,
                                "lfp": 75.0 + (k % 3),
                                "ma": (
                                    0.5 if k == 0 else (1.0 if k == 1 else 1.5)
                                ),
                            }
                            for k in range(25)
                        ],
                    },
                },
            }
        ]
        long_ecg = {
            "LongRec|ZeroTwoRight": {
                "applied": True,
                "artifact_suspected": True,
                "r_peaks": [2400],
                "template": np.zeros(180),
                "raw_signal": long_sig
                + np.sin(2.0 * np.pi * 12.0 * t_long) * 10.0,
                "clean_signal": long_sig
                + np.sin(2.0 * np.pi * 90.0 * t_long) * 8.0,
                "cleaned_signal": long_sig
                + np.sin(2.0 * np.pi * 90.0 * t_long) * 8.0,
            }
        }
        long_stim = {
            "LongRec|ZeroTwoRight": {
                "applied": True,
                "artifact_suspected": True,
                "stim_freq_hz": 130.0,
                "period_samples": 1.923,
                "peak_atten_db": 18.0,
                "removed_peaks_hz": [120.0],
                "raw_signal": long_sig
                + np.sin(2.0 * np.pi * 90.0 * t_long) * 8.0,
                "clean_signal": long_sig,
                "cleaned_signal": long_sig,
            }
        }

        with _patched_st(
            session_init={
                "bs_td_LongRec|ZeroTwoRight_0_dr_td_foi_mode": (
                    "FOOOF Peak (Auto)"
                )
            },
            overrides={
                "bs_td_unified_time_view_seg": "Zoomed window (First 8s)",
                "Time span to display": "Zoomed window (First 8s)",
                "bs_td_LongRec|ZeroTwoRight_0_tf_stage_seg": (
                    "PARRM Step (Previous Step Output vs. Post-PARRM "
                    "Cumulative)"
                ),
            },
        ) as ui_parrm_tf:
            self.view.display_brainsense_streaming(
                long_plot,
                "Long PARRM Zoom",
                ecg_diagnostics=long_ecg,
                stim_diagnostics=long_stim,
                bandpass_params=bp_on,
                key_prefix="bs_td",
            )
            self.assertGreaterEqual(len(ui_parrm_tf.figures), 3)
        with _patched_st(
            session_init={
                "bs_td_LongRec|ZeroTwoRight_0_dr_td_foi_mode": "Custom (Hz)",
                "bs_td_LongRec|ZeroTwoRight_0_dr_td_custom_foi_hz": 21.5,
            }
        ):
            self.view.display_brainsense_streaming(
                long_plot, "Long Custom FOI", key_prefix="bs_td"
            )

        nan_psd = {
            "f": np.array([5.0, 20.0, 60.0]),
            "psd": np.array([np.nan, np.nan, np.nan]),
            "nperseg": 256,
            "n_segs": 8,
        }
        with (
            patch.object(
                DataProcessor,
                "compute_inspector_welch_psd",
                side_effect=[nan_psd, None, None, None],
            ),
            patch.object(
                DataProcessor,
                "compute_inspector_ecg_stft_pair",
                return_value=None,
            ),
            _patched_st(
                overrides={
                    "bs_td_LongRec|ZeroTwoRight_0_tf_stage_seg": (
                        "ECG Step (Original Raw vs. Post-PATS)"
                    )
                }
            ) as ui_ecg_tf,
        ):
            self.view.display_brainsense_streaming(
                long_plot,
                "Long ECG Step",
                ecg_diagnostics=long_ecg,
                stim_diagnostics=long_stim,
                bandpass_params=bp_on,
                key_prefix="bs_td",
            )
            self.assertGreaterEqual(len(ui_ecg_tf.figures), 2)

        long_stim_prev = {
            "LongRec|ZeroTwoRight": dict(
                long_stim["LongRec|ZeroTwoRight"], applied=False
            )
        }
        with (
            patch.object(
                DataProcessor,
                "compute_inspector_welch_psd",
                side_effect=[nan_psd, None, None],
            ),
            patch.object(
                DataProcessor,
                "compute_inspector_ecg_stft_pair",
                side_effect=RuntimeError("STFT failure"),
            ),
            _patched_st() as ui_stft_err,
        ):
            self.view.display_brainsense_streaming(
                long_plot,
                "Stim Preview STFT Err",
                ecg_diagnostics=None,
                stim_diagnostics=long_stim_prev,
                bandpass_params=None,
                key_prefix="bs_td",
            )
            self.assertTrue(
                any("unavailable" in c for c in ui_stft_err.captions)
            )

        # PSD returning None, PSD with mask_nyq all False, and PSD raising error
        low_f_psd = {
            "f": np.array([0.1, 0.4]),
            "psd": np.array([1.0, 2.0]),
            "nperseg": 256,
            "n_segs": 4,
        }
        for side_eff in (
            [None],
            [low_f_psd],
            RuntimeError("Welch failure"),
        ):
            with (
                patch.object(
                    DataProcessor,
                    "compute_inspector_welch_psd",
                    side_effect=side_eff,
                ),
                _patched_st() as ui_psd_edge,
            ):
                self.view.display_brainsense_streaming(long_plot, "PSD Edge")
                self.assertGreaterEqual(len(ui_psd_edge.figures), 1)

    def test_streaming_control_widgets_all_branches(self):
        """Cover bandpass, stitch, virtual ring, interval, ECG & PARRM UI."""
        with _patched_st():
            bp_cfg = self.view.display_bandpass_filter("bp_f", inline=True)
            self.assertLess(bp_cfg["low_freq"], bp_cfg["high_freq"])
            bp_exp = self.view.display_bandpass_filter("bp_f", inline=False)
            self.assertEqual(bp_exp["filter_order"], 4)

        with _patched_st():
            self.assertFalse(
                self.view.display_recording_stitch_option("bs_td", [{}])
            )

        td_stitch = [
            "bad_record",
            {
                "key": "rec1",
                "FirstPacketDateTime": "2025-01-01T10:00:00Z",
                "0-3-Left": {
                    "GlobalSequences": "1,2",
                    "GlobalPacketSizes": [250, 250],
                    "TicksInMses": [0.0, 1000.0],
                    "TimeDomainData": [0.0] * 500,
                    "SampleRateInHz": 250.0,
                },
            },
            {
                "key": "rec2",
                "FirstPacketDateTime": "2025-01-01T10:00:10Z",
                "0-3-Left": {
                    "GlobalSequences": "1,2",
                    "GlobalPacketSizes": [250, 250],
                    "TicksInMses": [5000.0, 6000.0],
                    "TimeDomainData": [0.0] * 500,
                    "SampleRateInHz": 250.0,
                },
            },
            {
                "key": "rec3",
                "FirstPacketDateTime": "2025-01-01T10:05:00Z",
                "0-3-Left": {
                    "TicksInMses": [300000.0],
                    "GlobalPacketSizes": [250],
                    "TimeDomainData": [0.0] * 250,
                    "SampleRateInHz": 250.0,
                },
            },
        ]
        td_bad_first_ticks = [
            {
                "key": "rec0",
                "FirstPacketDateTime": "2025-01-01T10:00:00Z",
                "0-3-Left": {
                    "TicksInMses": ["bad_tick"],
                    "GlobalPacketSizes": ["bad_pkt"],
                    "TimeDomainData": [0.0] * 250,
                    "SampleRateInHz": 250.0,
                },
            },
            {
                "key": "rec0b",
                "FirstPacketDateTime": "2025-01-01T10:00:05Z",
                "0-3-Left": {
                    "TicksInMses": ["bad_tick_2"],
                    "GlobalPacketSizes": ["bad_pkt_2"],
                    "TimeDomainData": [0.0] * 250,
                    "SampleRateInHz": 250.0,
                },
            },
        ]
        with _patched_st(overrides={"bs_td_stitch_recordings": True}):
            self.view.display_recording_stitch_option(
                "bs_td", td_stitch, inline=False
            )
            self.view.display_recording_stitch_option(
                "bs_td", td_bad_first_ticks, inline=True
            )

        with _patched_st():
            self.assertFalse(
                self.view.display_virtual_ring_montage_option("bs_td", [])
            )
            self.assertFalse(
                self.view.display_virtual_ring_montage_option(
                    "bs_td",
                    ["not_a_dict", {"0-3-Left": {"TimeDomainData": [1.0]}}],
                )
            )
        td_vring = [
            {
                "0-3-Left": {"TimeDomainData": [1.0]},
                "1-3-Left": {"TimeDomainData": [1.0]},
                "0-3-Right": {"TimeDomainData": [1.0]},
                "0-2-Right": {"TimeDomainData": [1.0]},
            }
        ]
        with _patched_st():
            self.view.display_virtual_ring_montage_option(
                "bs_td", td_vring, inline=False
            )
            self.view.display_virtual_ring_montage_option(
                "bs_td", td_vring, inline=True
            )

        with _patched_st():
            self.assertEqual(
                self.view.display_time_interval_selector("bs_td", []),
                (0.0, None),
            )
            self.assertEqual(
                self.view.display_time_interval_selector("bs_td", ["not_dict"]),
                (0.0, None),
            )
            self.assertEqual(
                self.view.display_time_interval_selector(
                    "bs_td",
                    [{"key": "E", "0-3-Left": {"TimeDomainData": []}}],
                ),
                (0.0, None),
            )
            short_res = self.view.display_time_interval_selector(
                "bs_td",
                [
                    {
                        "key": "Short",
                        "0-3-Left": {
                            "TimeDomainData": [0.0] * 250,
                            "SampleRateInHz": 250.0,
                        },
                    }
                ],
            )
            self.assertIsInstance(short_res, tuple)

        gap_seg_info = {
            "has_gaps": True,
            "n_total": 6000,
            "fs": 250.0,
            "wall_dur_s": 30.0,
            "stored_dur_s": 24.0,
            "missing_dur_s": 6.0,
            "segments": [
                {
                    "seg_idx": 1,
                    "sample_start": 0,
                    "sample_end": 2000,
                    "raw_start_s": 0.0,
                    "raw_end_s": 8.0,
                    "wall_start_s": 0.0,
                    "wall_end_s": 8.0,
                    "dur_s": 8.0,
                    "n_samples": 2000,
                },
                {
                    "seg_idx": 2,
                    "sample_start": 2000,
                    "sample_end": 6000,
                    "raw_start_s": 8.0,
                    "raw_end_s": 24.0,
                    "wall_start_s": 14.0,
                    "wall_end_s": 30.0,
                    "dur_s": 16.0,
                    "n_samples": 4000,
                },
            ],
            "longest_segment": {
                "seg_idx": 2,
                "sample_start": 2000,
                "sample_end": 6000,
                "raw_start_s": 8.0,
                "raw_end_s": 24.0,
                "wall_start_s": 14.0,
                "wall_end_s": 30.0,
                "dur_s": 16.0,
                "n_samples": 4000,
            },
            "gaps": [
                {
                    "type": "stim_switch",
                    "kind": "stim_switch",
                    "gap_kind": "stim_switch",
                    "sample_idx": 2000,
                    "raw_time_s": 8.0,
                    "wall_start_s": 8.0,
                    "wall_end_s": 14.0,
                    "missing_ms": 6000.0,
                    "missing_s": 6.0,
                    "missing_packets": 24,
                    "dur_s": 6.0,
                },
                {
                    "type": "packet_drop",
                    "kind": "packet_drop",
                    "gap_kind": "packet_drop",
                    "sample_idx": 3000,
                    "raw_time_s": 12.0,
                    "wall_start_s": 18.0,
                    "wall_end_s": 18.5,
                    "missing_ms": 500.0,
                    "missing_s": 0.5,
                    "missing_packets": 2,
                    "dur_s": 0.5,
                },
            ],
        }
        td_long = [
            {
                "key": "LongSeg",
                "0-3-Left": {
                    "TimeDomainData": [0.0] * 6000,
                    "SampleRateInHz": 250.0,
                    "ConcatenateGaps": False,
                },
            }
        ]
        with patch.object(
            DataProcessor,
            "compute_timedomain_segments_and_gaps",
            return_value=gap_seg_info,
        ):
            with _patched_st(
                session_init={"bs_td_time_interval_slider": "corrupt"},
                overrides={
                    "bs_td_iv_btn_full": True,
                    "bs_td_iv_btn_clean": True,
                    "bs_td_iv_btn_seg_1": True,
                    "bs_td_time_interval_slider": (1.0, 6.0),
                },
            ):
                sel_sub = self.view.display_time_interval_selector(
                    "bs_td", td_long, inline=True
                )
                self.assertIsInstance(sel_sub, tuple)

            with _patched_st(
                session_init={"bs_td_time_interval_slider": "corrupt"},
                overrides={"bs_td_time_interval_slider": None},
            ):
                sel_corrupt = self.view.display_time_interval_selector(
                    "bs_td", td_long, inline=False
                )
                self.assertIsInstance(sel_corrupt, tuple)

            with _patched_st(
                overrides={
                    "bs_td_iv_btn_full": True,
                    "bs_td_iv_btn_clean": True,
                    "bs_td_iv_btn_seg_1": True,
                    "bs_td_iv_concatenate": True,
                    "bs_td_time_interval_slider": None,
                }
            ):
                sel_none = self.view.display_time_interval_selector(
                    "bs_td", td_long, inline=False
                )
                self.assertIsInstance(sel_none, tuple)

        # 5) display_ecg_removal & display_ecg_clinical_decision
        with _patched_st(
            session_init={
                "ecg_f1_template_mode_seg": "Legacy Bounded Mode",
                "ecg_f1_decision_radio": "Apply PATS ECG Subtraction",
            },
            overrides={"ecg_f1_template_mode_seg": None},
        ):
            ecg_cfg1 = self.view.display_ecg_removal(
                "ecg_f1",
                gate_summaries=None,
                show_clinical_decision=False,
            )
            self.assertTrue(ecg_cfg1["apply_subtraction"])

        gates_two_fail = {
            "Rec1|Ch1": {
                "gate_passed": False,
                "reason": "Low SNR",
                "r_count": 3,
                "snr": 1.1,
                "rr_cv": 0.4,
            },
            "Rec1|Ch2": {
                "gate_passed": False,
                "reason": "No QRS",
                "r_count": 0,
                "snr": 0.5,
                "rr_cv": 0.8,
            },
        }
        with _patched_st(
            session_init={"ecg_f2_template_mode_seg": "Legacy Unbounded"},
            overrides={
                "ecg_f2_template_mode_seg": "Bounded QRS (Conservative)"
            },
        ):
            ecg_cfg2 = self.view.display_ecg_removal(
                "ecg_f2",
                gate_summaries=gates_two_fail,
                show_clinical_decision=False,
            )
            self.assertFalse(ecg_cfg2["apply_subtraction"])

        gates_mixed = {
            "Rec1|Ch1": {
                "gate_passed": True,
                "reason": "Clean QRS",
                "r_count": 20,
                "snr": 4.5,
                "rr_cv": 0.08,
            },
            "Rec1|Ch2": {
                "gate_passed": False,
                "reason": "No QRS",
                "r_count": 0,
                "snr": 0.5,
                "rr_cv": 0.8,
            },
        }
        with _patched_st(overrides={"ecg_g2_dec_bulk_gate": True}):
            dec_f = self.view.display_ecg_clinical_decision(
                "ecg_g2", gate_summaries=gates_mixed
            )
            self.assertTrue(dec_f["apply_subtraction"])

        with _patched_st():
            self.view.display_ecg_clinical_decision(
                "ecg_g2b", gate_summaries=gates_two_fail
            )

        gates_one = {
            "Rec1|Ch1": {
                "gate_passed": True,
                "reason": "Clean QRS",
                "r_count": 24,
                "snr": 5.2,
                "rr_cv": 0.05,
            }
        }
        with _patched_st():
            self.view.display_ecg_clinical_decision(
                "ecg_g1", gate_summaries=gates_one
            )
            self.view.display_ecg_clinical_decision(
                "ecg_g0", gate_summaries=None
            )

        # 6) display_stim_artifact_removal
        with _patched_st():
            stim_cfg0 = self.view.display_stim_artifact_removal(
                "parrm_0", diagnostics=None
            )
            self.assertIsInstance(stim_cfg0, dict)

        diag_clean_one = {
            "Rec1|Ch1": {
                "artifact_suspected": False,
                "applied": False,
                "candidate_peak_atten_db": 2.4,
                "peak_atten_db": 0.0,
                "detected_peaks": [],
                "decision_reason": "Below gate",
            }
        }
        with _patched_st():
            self.view.display_stim_artifact_removal(
                "parrm_1", diagnostics=diag_clean_one
            )

        diag_zero_db = {
            "Rec1|Ch1": {
                "artifact_suspected": True,
                "applied": False,
                "stim_freq_hz": 130.0,
                "candidate_peak_atten_db": 0.1,
                "peak_atten_db": 0.0,
                "detected_peaks": [{"label": "120.0 Hz", "freq_hz": 120.0}],
                "decision_reason": "Skipped",
            },
            "Rec1|Ch2": {
                "artifact_suspected": True,
                "applied": True,
                "stim_freq_hz": 130.0,
                "peak_atten_db": 0.01,
                "detected_peaks": [{"label": "120.0 Hz", "freq_hz": 120.0}],
                "decision_reason": "Applied",
            },
        }
        with _patched_st(overrides={"parrm_2_stim_freq_mode_seg": ""}):
            self.view.display_stim_artifact_removal(
                "parrm_2", diagnostics=diag_zero_db
            )

        # Cover triage table filter pills, bulk buttons, checkbox edits & edges
        with _patched_st(overrides={"ecg_g2_f_ecg_dec_filter": "Flagged Only"}):
            self.view.display_ecg_clinical_decision(
                "ecg_g2_f", gate_summaries=gates_two_fail
            )
        with _patched_st(
            overrides={
                "ecg_g2_m_ecg_dec_filter": "Flagged Only",
                "ecg_g2_m_ecg_dec_table_flagged_v0": pd.DataFrame(
                    {"Apply PATS": [False]}
                ),
            }
        ) as ui_ecg_tog:
            dec_tog = self.view.display_ecg_clinical_decision(
                "ecg_g2_m", gate_summaries=gates_mixed
            )
            self.assertFalse(dec_tog["apply_subtraction"])
            self.assertGreaterEqual(ui_ecg_tog.reruns, 1)
        with _patched_st(
            overrides={
                "ecg_g2_short_ecg_dec_table_all_v0": pd.DataFrame(
                    {"Apply PATS": [True]}
                )
            }
        ):
            self.view.display_ecg_clinical_decision(
                "ecg_g2_short",
                gate_summaries={
                    "BareCh": {"gate_passed": True, "num_peaks": 5},
                    "Rec1|Ch2": {"gate_passed": False, "num_peaks": 0},
                },
            )
        with _patched_st(overrides={"ecg_g2_none_ecg_dec_table_all_v0": None}):
            self.view.display_ecg_clinical_decision(
                "ecg_g2_none", gate_summaries=gates_one
            )
        with _patched_st(
            overrides={
                "ecg_g0_sub_decision_radio": "Apply PATS ECG Subtraction"
            }
        ):
            dec_0s = self.view.display_ecg_clinical_decision(
                "ecg_g0_sub", gate_summaries={}
            )
            self.assertTrue(dec_0s["apply_subtraction"])

        diag_parrm_rich = {
            "BareCh": {
                "artifact_suspected": True,
                "applied": True,
                "stim_freq_hz": 125.0,
                "peak_atten_db": 8.5,
                "detected_peaks": [{"label": "62.5 Hz", "freq_hz": 62.5}],
            },
            "Rec1|Ch2": {
                "artifact_suspected": False,
                "applied": False,
                "stim_freq_hz": 125.0,
                "candidate_peak_atten_db": 0.1,
                "peak_atten_db": 0.0,
                "detected_peaks": [],
            },
        }
        for bulk_k in (
            "parrm_b_parrm_bulk_gate",
            "parrm_b_parrm_bulk_all",
            "parrm_b_parrm_bulk_none",
        ):
            with _patched_st(overrides={bulk_k: True}) as ui_pb:
                self.view.display_stim_artifact_removal(
                    "parrm_b", diagnostics=diag_parrm_rich
                )
                self.assertGreaterEqual(ui_pb.reruns, 1)
        with _patched_st(
            overrides={"parrm_cf_parrm_dec_filter": "Flagged Only"}
        ):
            self.view.display_stim_artifact_removal(
                "parrm_cf", diagnostics=diag_clean_one
            )
        with _patched_st(
            overrides={
                "parrm_ed_parrm_dec_filter": "Flagged Only",
                "parrm_ed_parrm_dec_table_flagged_v0": pd.DataFrame(
                    {"Apply PARRM": [False]}
                ),
            }
        ):
            cfg_ed = self.view.display_stim_artifact_removal(
                "parrm_ed", diagnostics=diag_parrm_rich
            )
            self.assertFalse(cfg_ed["channel_decisions"]["BareCh"])
        with _patched_st(
            overrides={
                "parrm_sh_parrm_dec_table_all_v0": pd.DataFrame(
                    {"Apply PARRM": [False]}
                )
            }
        ):
            self.view.display_stim_artifact_removal(
                "parrm_sh", diagnostics=diag_parrm_rich
            )
        with _patched_st(overrides={"parrm_nn_parrm_dec_table_all_v0": None}):
            self.view.display_stim_artifact_removal(
                "parrm_nn", diagnostics=diag_parrm_rich
            )


class TestTimelineViewBranchSaturation(unittest.TestCase):
    """Exhaustive branch coverage suite for `views/timeline_view.py`."""

    def setUp(self):
        self.view = DataView()

    def test_dt_normalizer_toself_band_date_filter_and_colors(self):
        """Cover timestamp parsing, segmented band splits, date filter & RGB."""
        ref_utc = datetime(2025, 1, 1, tzinfo=timezone.utc)
        self.assertIsNone(DataView._normalize_timeline_dt(pd.NaT, ref_utc))
        self.assertIsNone(DataView._normalize_timeline_dt("   ", ref_utc))
        np_dt = np.datetime64("2025-01-02T03:04:05")
        parsed_np = DataView._normalize_timeline_dt(np_dt, ref_utc)
        self.assertIsNotNone(parsed_np)
        self.assertIsNone(DataView._normalize_timeline_dt(object(), ref_utc))

        fig = go.Figure()
        DataView._add_segmented_toself_band(
            fig,
            x_vals=[0.0, float("nan"), 2.0],
            upper_vals=["bad_float", 2.0, 3.0],
            lower_vals=[0.0, 1.0, 1.0],
            fillcolor="rgba(0,0,0,0.1)",
        )
        self.assertEqual(len(fig.data), 0)

        # Two isolated valid points separated by None -> both split segments
        # have length 1 (`len(seg_idx) < 2` -> `continue`)
        DataView._add_segmented_toself_band(
            fig,
            x_vals=[0.0, 1.0, 2.0],
            upper_vals=[2.0, None, 4.0],
            lower_vals=[1.0, None, 2.0],
            fillcolor="rgba(0,0,0,0.1)",
        )
        self.assertEqual(len(fig.data), 0)

        # display_date_filter empty selection
        with _patched_st(overrides={"Select dates to include:": []}) as ui_df:
            res_dates = self.view.display_date_filter(
                [datetime(2025, 1, 1, 10, 0)], "df_k"
            )
            self.assertEqual(res_dates, [])
            self.assertEqual(len(ui_df.warnings), 1)

        # Color helpers
        self.assertTrue(
            self.view.adjust_color_brightness(
                "rgba(10, 20, 30, 0.5)", 0.8
            ).startswith("rgb(")
        )
        self.assertTrue(
            self.view.adjust_color_brightness(
                "rgb(10, 20, 30)", 1.2
            ).startswith("rgb(")
        )
        self.assertTrue(
            self.view.adjust_color_brightness("royalblue", 0.9).startswith(
                "rgb("
            )
        )
        self.assertEqual(
            self.view.to_rgba("rgba(1, 2, 3, 0.4)", 0.5), "rgba(1, 2, 3, 0.4)"
        )
        self.assertTrue(self.view.to_rgba("royalblue", 0.5).startswith("rgba("))

    def test_circadian_actigraphy_heatmap_all_branches(self):
        """Cover hemisphere sorting, resolutions, scopes, contrast & diurnal."""
        # 1) Missing Hemisphere key -> `if not hemis:` warning & early return;
        # and All-NaN LFP & Amp on a named Hemisphere -> `not sorted_dates`
        with _patched_st() as ui_no_hemi:
            self.assertIsNone(
                self.view.display_circadian_actigraphy_heatmap(
                    [{"DateTime": ["2025-01-01T00:00:00Z"], "LFP": [1.0]}]
                )
            )
            self.assertGreaterEqual(len(ui_no_hemi.warnings), 1)

        nan_data = [
            {
                "Hemisphere": "Left",
                "DateTime": ["2025-01-01T00:00:00Z"],
                "LFP": [np.nan],
                "Amplitude": [np.nan],
            },
            {
                "Hemisphere": "Center",
                "DateTime": [],
                "LFP": [],
                "Amplitude": [],
            },
        ]
        with _patched_st() as ui_nan:
            self.assertIsNone(
                self.view.display_circadian_actigraphy_heatmap(nan_data)
            )
            self.assertGreaterEqual(len(ui_nan.warnings), 1)

        # 2) Build 42-day dataset for Left (starting day 2) and Right (starting
        # day 0) + empty Center hemi to test:
        # - 42 dates in Compact mode (`len - 1 not in tick_idxs` -> appends 41)
        # - Continuous Calendar Grid with Left starting later than Right
        # - 15m / 30m / 1h resolutions
        # - Episode 99 non-match & Episode bad ValueError
        # - Sync colorscale True vs False (95% and 100%)
        # - Diurnal curve with colorblind mode, Mean +- 1 SD, Mean +- 1 SEM,
        #   empty medication string
        base_dt = datetime(2025, 1, 1, 0, 0, tzinfo=timezone.utc)
        right_dts = [
            (base_dt + timedelta(days=d, hours=h)).isoformat()
            for d in range(42)
            for h in (2, 14)
        ]
        left_dts = [
            (base_dt + timedelta(days=d, hours=h)).isoformat()
            for d in range(2, 42)
            for h in (2, 14)
        ]
        bilateral_42d = [
            {
                "Hemisphere": "Left",
                "DateTime": left_dts,
                "LFP": [100.0 + (i % 7) * 10.0 for i in range(len(left_dts))],
                "Amplitude": [
                    1.5 + (i % 3) * 0.2 for i in range(len(left_dts))
                ],
            },
            {
                "Hemisphere": "Right",
                "DateTime": right_dts,
                "LFP": [80.0 + (i % 5) * 12.0 for i in range(len(right_dts))],
                "Amplitude": [
                    2.0 + (i % 2) * 0.3 for i in range(len(right_dts))
                ],
            },
            {
                "Hemisphere": "Center",
                "DateTime": [],
                "LFP": [],
                "Amplitude": [],
            },
        ]

        # Run A: Compact + 15m + Sync=True + Diurnal SD + Colorblind + no med
        with (
            patch.object(
                timeline_view_mod,
                "is_colorblind_safe_active",
                return_value=True,
            ),
            _patched_st(
                overrides={
                    "actigraphy_bin_res": "15 Minutes (96 bins/day)",
                    "actigraphy_sync_colorscale": True,
                    "actigraphy_diurnal_curve": True,
                    "actigraphy_diurnal_stat_mode": "Mean ± 1 SD (Parametric)",
                    "actigraphy_med_schedule": "   ",
                    "Daily Profile Summary:": "Mean ± 1 SD (Parametric)",
                },
            ) as ui_a,
        ):
            self.view.display_circadian_actigraphy_heatmap(bilateral_42d)
            self.assertGreaterEqual(len(ui_a.figures), 2)

        # Run B: Continuous Calendar Grid + 30m + Sync=False + 95% contrast +
        # Diurnal SEM
        with _patched_st(
            overrides={
                "actigraphy_bin_res": "30 Minutes (48 bins/day)",
                "actigraphy_scope": (
                    "Continuous Calendar Grid (Daily Rows with Blank Gaps)"
                ),
                "actigraphy_sync_colorscale": False,
                "actigraphy_contrast": "Robust 95% (High Sensitivity)",
                "actigraphy_diurnal_curve": True,
                "actigraphy_diurnal_stat_mode": (
                    "Mean ± 1 SEM (Standard Error of Mean)"
                ),
                "Daily Profile Summary:": (
                    "Mean ± 1 SEM (Standard Error of Mean)"
                ),
            }
        ) as ui_b:
            self.view.display_circadian_actigraphy_heatmap(bilateral_42d)
            self.assertGreaterEqual(len(ui_b.figures), 2)

        # Run C: Right starting later than Left in Continuous Calendar Grid +
        # 1 Hour resolution + Full 100% contrast + Episode bad/99 fallbacks +
        # Active Timeline Zoom where Left has 0 in-epoch valid_lfp (`748->734`)
        swapped_start = [
            dict(
                bilateral_42d[0],
                DateTime=right_dts,
                LFP=[90.0] * len(right_dts),
                Amplitude=[1.5] * len(right_dts),
            ),
            dict(
                bilateral_42d[1],
                DateTime=left_dts,
                LFP=[70.0] * len(left_dts),
                Amplitude=[1.8] * len(left_dts),
            ),
        ]
        for scope_val in (
            "Continuous Calendar Grid (Daily Rows with Blank Gaps)",
            "Episode 99: Missing",
            "Episode bad: Malformed",
            "Active Timeline Zoom",
        ):
            with _patched_st(
                overrides={
                    "actigraphy_bin_res": "1 Hour (24 bins/day)",
                    "actigraphy_scope": scope_val,
                    "actigraphy_sync_colorscale": False,
                    "actigraphy_contrast": "Full 100% (Uncapped)",
                    "actigraphy_diurnal_curve": False,
                }
            ) as ui_c:
                self.view.display_circadian_actigraphy_heatmap(
                    swapped_start,
                    x_range=("2025-01-01T00:00:00Z", "2025-01-01T23:59:00Z"),
                )
                self.assertGreaterEqual(len(ui_c.figures), 1)

        ep1_right = [
            "2025-01-01T02:00:00Z",
            "2025-01-01T02:10:00Z",
        ]
        ep2_left = [
            "2025-01-10T02:00:00Z",
            "2025-01-10T02:10:00Z",
        ]
        amp_only = [
            {
                "Hemisphere": "Left",
                "DateTime": ep2_left,
                "LFP": [np.nan, np.nan],
                "Amplitude": [1.2, 1.4],
            },
            {
                "Hemisphere": "Right",
                "DateTime": ep1_right,
                "LFP": [np.nan, np.nan],
                "Amplitude": [2.1, 2.3],
            },
        ]
        with _patched_st(
            overrides={
                "actigraphy_scope": "Episode 1: 2025-01-01",
                "actigraphy_diurnal_curve": True,
            }
        ) as ui_amp_only:
            self.view.display_circadian_actigraphy_heatmap(amp_only)
            self.assertGreaterEqual(len(ui_amp_only.figures), 2)

        lfp_only = [
            {
                "Hemisphere": "Right",
                "DateTime": ["2025-01-01T03:00:00Z", "2025-01-01T03:10:00Z"],
                "LFP": [45.0, 50.0],
                "Amplitude": [np.nan, np.nan],
            }
        ]
        with _patched_st(
            overrides={"actigraphy_diurnal_curve": True}
        ) as ui_lfp_only:
            self.view.display_circadian_actigraphy_heatmap(lfp_only)
            self.assertGreaterEqual(len(ui_lfp_only.figures), 2)

    def test_sessions_axis_helpers_and_yaxis_synchronization(self):
        """Cover recording session extraction, axis helpers & y-axis sync."""
        # extract_recording_sessions: all None -> [], 1 valid point -> fallback
        self.assertEqual(
            DataView.extract_recording_sessions(
                [
                    {
                        "DateTime": ["2025-01-01T00:00:00Z"],
                        "LFP": [None],
                        "Amplitude": [None],
                    }
                ]
            ),
            [],
        )
        one_pt_sessions = DataView.extract_recording_sessions(
            [
                {
                    "DateTime": ["2025-01-01T00:00:00Z"],
                    "LFP": [10.0],
                    "Amplitude": [1.0],
                }
            ],
            min_points=2,
        )
        self.assertEqual(len(one_pt_sessions), 1)

        # Amplitude & LFP axis helpers
        self.assertNotIn("range", DataView._amp_axis_params_from_values([]))
        self.assertNotIn("range", DataView._compute_amp_axis_params(None))

        hemi_sample = {
            "DateTime": ["2025-01-01T00:00:00Z", "2025-01-01T01:00:00Z"],
            "Amplitude": [1.0, 2.0],
            "LFP": [50.0, 50.0],
            "LFP_STD": [None, 5.0],
            "UpperLfpThresholdX": [None, "2025-01-01T00:30:00Z"],
            "UpperLfpThresholdY": [None, 80.0],
            "LowerLfpThresholdX": [],
            "LowerLfpThresholdY": [],
        }
        # Invalid x_range & out-of-window x_range
        self.assertIn(
            "range",
            DataView._compute_amp_axis_params(
                hemi_sample, x_range=("bad_x0", "bad_x1")
            ),
        )
        self.assertIn(
            "range",
            DataView._compute_amp_axis_params(
                hemi_sample,
                x_range=("2026-01-01T00:00:00Z", "2026-01-02T00:00:00Z"),
            ),
        )
        self.assertIn(
            "range",
            DataView._compute_combined_amp_axis_params(
                [hemi_sample], x_range=("bad_x0", "bad_x1")
            ),
        )
        self.assertIn(
            "range",
            DataView._compute_combined_amp_axis_params(
                [hemi_sample],
                x_range=("2026-01-01T00:00:00Z", "2026-01-02T00:00:00Z"),
            ),
        )

        # _extract_window_lfp_values & _compute_lfp_axis_params
        self.assertEqual(DataView._extract_window_lfp_values(None), [])
        self.assertTrue(
            len(
                DataView._extract_window_lfp_values(
                    hemi_sample,
                    x_range=(
                        "2025-01-01T00:00:00Z",
                        "2025-01-01T02:00:00Z",
                    ),
                    show_thresholds=True,
                )
            )
            >= 2
        )
        self.assertEqual(
            DataView._extract_window_lfp_values(
                hemi_sample, x_range=("bad", "bad")
            ),
            [50.0, 50.0],
        )
        self.assertTrue(
            len(
                DataView._extract_window_lfp_values(
                    hemi_sample, x_range=None, show_thresholds=True
                )
            )
            >= 2
        )
        self.assertTrue(
            len(
                DataView._extract_window_lfp_values(
                    hemi_sample, x_range=None, show_thresholds=False
                )
            )
            >= 2
        )

        # Empty vals, constant >= 0, constant < 0
        self.assertEqual(
            DataView._compute_lfp_axis_params(
                hemi_sample,
                x_range=("2026-01-01T00:00:00Z", "2026-01-02T00:00:00Z"),
            ),
            {"autorange": True, "range": None},
        )
        const_pos = {"DateTime": ["2025-01-01T00:00:00Z"], "LFP": [25.0]}
        const_neg = {"DateTime": ["2025-01-01T00:00:00Z"], "LFP": [-10.0]}
        self.assertIn("range", DataView._compute_lfp_axis_params(const_pos))
        self.assertIn("range", DataView._compute_lfp_axis_params(const_neg))
        self.assertEqual(
            DataView._compute_combined_lfp_axis_params([]),
            {"autorange": True, "range": None},
        )
        self.assertEqual(
            DataView._compute_combined_lfp_axis_params(
                [hemi_sample],
                x_range=("2026-01-01T00:00:00Z", "2026-01-02T00:00:00Z"),
            ),
            {"autorange": True, "range": None},
        )
        self.assertIn(
            "range",
            DataView._compute_combined_lfp_axis_params(
                [const_pos],
                x_range=("2025-01-01T00:00:00Z", "2025-01-01T01:00:00Z"),
            ),
        )
        self.assertIn(
            "range",
            DataView._compute_combined_lfp_axis_params(
                [const_neg],
                x_range=("2025-01-01T00:00:00Z", "2025-01-01T01:00:00Z"),
            ),
        )
        self.assertIn(
            "range",
            DataView._compute_combined_lfp_axis_params(
                [hemi_sample],
                x_range=("2025-01-01T00:00:00Z", "2025-01-01T02:00:00Z"),
            ),
        )

        # _is_finite_metric, _trace_yaxis_layout_key & empty figure specs
        self.assertEqual(
            len(
                DataView._extract_episode_figure_yaxis_specs(
                    type("EmptyFig", (), {"layout": {}, "data": ()})()
                )
            ),
            1,
        )
        self.assertFalse(DataView._is_finite_metric(None))
        self.assertFalse(DataView._is_finite_metric(True))
        self.assertFalse(DataView._is_finite_metric("not_float"))
        self.assertEqual(
            DataView._trace_yaxis_layout_key(go.Scatter(yaxis="y2")), "yaxis2"
        )
        # Mock object with invalid yaxis ref "y_bad"
        fake_tr = type("FakeTr", (), {"yaxis": "y_bad"})()
        self.assertEqual(DataView._trace_yaxis_layout_key(fake_tr), "yaxis")

        # Episode figure y-axis extraction and cross-figure y-axis sync
        fig_a = go.Figure()
        fig_a.add_trace(
            go.Scatter(
                x=["2025-01-01T00:00:00Z", "2025-01-01T01:00:00Z"],
                y=[1.0, 2.0],
                name="Left + Right Amplitude",
                yaxis="y",
            )
        )
        fig_a.add_trace(go.Scatter(x=[], y=[], name="Left Empty", yaxis="y2"))
        fig_a.add_trace(
            go.Scatter(
                x=["2025-01-01T00:00:00Z"],
                y=[np.nan],
                name="Right NaN",
                yaxis="y3",
            )
        )
        fig_a.update_layout(
            xaxis=dict(range=["bad_start", "bad_end"]),
            yaxis=dict(title=""),
            yaxis2=dict(title="Left LFP"),
            yaxis3=dict(title="Right LFP"),
        )

        fig_b = go.Figure()
        fig_b.add_trace(
            go.Scatter(
                x=["2025-01-01T00:00:00Z", "2025-01-01T01:00:00Z"],
                y=[30.0, 30.0],
                name="Unilateral Signal",
                yaxis="y",
            )
        )
        fig_b.add_trace(
            go.Scatter(
                x=["2025-01-01T00:00:00Z", "2025-01-01T01:00:00Z"],
                y=[-5.0, -5.0],
                name="Neg Constant",
                yaxis="y2",
            )
        )
        fig_b.update_layout(
            yaxis=dict(title="LFP Power"),
            yaxis2=dict(title="LFP Power"),
        )
        DataView._synchronize_episode_figure_yaxes(fig_a, fig_b)
        self.assertIsNotNone(fig_b.layout.yaxis.range)

        # Fallback rem_a / rem_b sync where fig_left has Left LFP and fig_right
        # has Right LFP (no matching hemi_role, so fallback metric_kind pairs!)
        fig_left = go.Figure()
        fig_left.add_trace(
            go.Scatter(x=[0, 1], y=[10.0, 50.0], name="Left LFP", yaxis="y")
        )
        fig_left.update_layout(yaxis=dict(title="Left LFP"))
        fig_right = go.Figure()
        fig_right.add_trace(
            go.Scatter(x=[0, 1], y=[20.0, 80.0], name="Right LFP", yaxis="y")
        )
        fig_right.update_layout(yaxis=dict(title="Right LFP"))
        DataView._synchronize_episode_figure_yaxes(fig_left, fig_right)
        self.assertEqual(
            tuple(fig_left.layout.yaxis.range),
            tuple(fig_right.layout.yaxis.range),
        )

    def test_navigation_legend_and_side_by_side_episodes(self):
        """Cover navigation controls, shared legend & episode mismatches."""
        # Empty plotting_data
        with _patched_st():
            empty_nav = self.view.display_timeline_navigation_controls([])
            self.assertIsInstance(empty_nav, TimelineNavResult)
            x_r, show_rs = empty_nav
            self.assertIsNone(x_r)
            self.assertFalse(show_rs)

        # Multi-session plotting data
        ep1_dts = [
            (
                datetime(2025, 1, 1, 0, 0, tzinfo=timezone.utc)
                + timedelta(hours=6 * k)
            ).isoformat()
            for k in range(8)
        ]
        ep2_dts = [
            (
                datetime(2025, 1, 10, 0, 0, tzinfo=timezone.utc)
                + timedelta(hours=2 * k)
            ).isoformat()
            for k in range(4)
        ]
        nav_data = [
            {
                "Hemisphere": "Left",
                "DateTime": ep1_dts + ep2_dts,
                "LFP": [50.0] * 12,
                "Amplitude": [1.5] * 12,
                "SensingChannelSequence": ["ZERO_TWO_LEFT"] * 4
                + ["ONE_THREE_LEFT"] * 4
                + ["ONE_TWO_LEFT"] * 4,
                "MonitorFrequencySequence": [18.0] * 8 + [24.0] * 4,
                "AdaptiveModeSequence": ["Adaptive"] * 4
                + ["Open-Loop"] * 4
                + ["Single Threshold (64-pt FFT)"] * 4,
            },
            {
                "Hemisphere": "Right",
                "DateTime": [],
                "LFP": [],
                "Amplitude": [],
            },
            {
                "Hemisphere": "Other",
                "DateTime": ["2024-06-01T00:00:00Z"],
                "LFP": [10.0],
                "Amplitude": [1.0],
            },
        ]

        # 1) Legacy view_mode migration + show_rangeslider_override
        with _patched_st(
            session_init={
                "nav_leg_view_mode": "Side-by-Side Episode Comparison"
            }
        ):
            res_sbs = self.view.display_timeline_navigation_controls(
                nav_data,
                key="nav_leg",
                show_rangeslider_override=True,
            )
            self.assertIn(res_sbs["mode"], ("compare", "side_by_side"))

        # 2) Explicit scope_col & win_col + multi-stop window slider clicking
        # Prev and Next + pre-seeded valid slider stop
        with _patched_st() as ui_cols:
            sc_col, wn_col = ui_cols.columns(2)
        with _patched_st(
            overrides={
                "nav_z_zoom_window": "1 Day",
            }
        ) as ui_disc:
            res_zoom = self.view.display_timeline_navigation_controls(
                nav_data,
                key="nav_z",
                scope_col=sc_col,
                win_col=wn_col,
                show_rangeslider_override=None,
            )
            self.assertIsNotNone(res_zoom["x_range"])
            ep1_opt = ui_disc.widget_options["nav_z_session_jump"][1]
            slider_key = next(
                k for k in ui_disc.widget_options if "_win_pos_" in k
            )
            valid_stop = ui_disc.widget_options[slider_key][0]

        # Select specific Episode (`selected_sess_label in session_map`) AND
        # pre-seed valid stop + click Prev and Next buttons (`st.rerun()`)!
        with _patched_st(
            session_init={slider_key: valid_stop},
            overrides={
                "nav_z_zoom_window": "1 Day",
                ":material/chevron_left: Prev": True,
                "Next :material/chevron_right:": True,
            },
        ) as ui_step:
            self.view.display_timeline_navigation_controls(
                nav_data, key="nav_z"
            )
            self.assertGreaterEqual(ui_step.reruns, 2)

        with _patched_st(overrides={"nav_ep_session_jump": ep1_opt}) as ui_ep1:
            res_ep1 = self.view.display_timeline_navigation_controls(
                nav_data, key="nav_ep"
            )
            self.assertIsNotNone(res_ep1["x_range"])
            self.assertGreaterEqual(len(ui_ep1.widget_options), 1)

        dup_short_sess = [
            {
                "index": 1,
                "label": "Episode 1",
                "start": pd.Timestamp("2025-01-10T00:00:00Z"),
                "end": pd.Timestamp("2025-01-10T04:00:00Z"),
                "duration": pd.Timedelta(hours=4),
                "duration_days": 0.16,
                "duration_hours": 4.0,
                "points": 4,
            },
            {
                "index": 1,
                "label": "Episode 1",
                "start": pd.Timestamp("2025-01-10T00:00:00Z"),
                "end": pd.Timestamp("2025-01-10T04:00:00Z"),
                "duration": pd.Timedelta(hours=4),
                "duration_days": 0.16,
                "duration_hours": 4.0,
                "points": 4,
            },
        ]
        with (
            patch.object(
                DataView,
                "extract_recording_sessions",
                return_value=dup_short_sess,
            ),
            _patched_st(overrides={"nav_dup_zoom_window": "1 Day"}),
        ):
            res_single_stop = self.view.display_timeline_navigation_controls(
                nav_data, key="nav_dup"
            )
            self.assertIsNotNone(res_single_stop["x_range"])

        with _patched_st(overrides={"nav_unk_zoom_window": "Custom Span"}):
            res_unk = self.view.display_timeline_navigation_controls(
                nav_data, key="nav_unk"
            )
            self.assertIsNotNone(res_unk["x_range"])

        # 3) Shared comparison legend with present_hemis=None, rolling=False,
        # thresholds=False
        with _patched_st() as ui_leg:
            self.view.display_shared_comparison_legend(
                present_hemis=None,
                show_rolling_trend=False,
                show_thresholds=False,
            )
            self.assertEqual(len(ui_leg.markdowns), 1)

        # 4) Side-by-side episodes with contact/freq/mode intra- & cross-episode
        # warnings AND display_lfp_trend_logs returning None vs real figures
        sessions_real = DataView.extract_recording_sessions(nav_data)
        self.assertEqual(len(sessions_real), 2)
        with _patched_st() as ui_sbs_real:
            self.view.display_side_by_side_episodes(
                nav_data,
                sessions_real[0],
                sessions_real[1],
                selected_events=pd.DataFrame(),
                sync_y=True,
            )
            self.assertGreaterEqual(len(ui_sbs_real.warnings), 1)
            self.assertGreaterEqual(len(ui_sbs_real.figures), 2)

        # Intra-episode switches with matching sets across Episode A & B
        intra_data = [
            {
                "Hemisphere": "Left",
                "DateTime": ep1_dts + ep2_dts,
                "LFP": [50.0] * 12,
                "Amplitude": [1.5] * 12,
                "SensingChannelSequence": [
                    "ZERO_TWO_LEFT",
                    "ONE_THREE_LEFT",
                ]
                * 6,
                "MonitorFrequencySequence": [18.0, 24.0] * 6,
                "AdaptiveModeSequence": [
                    "Adaptive",
                    "Fast Single Threshold",
                ]
                * 6,
            }
        ]
        with _patched_st() as ui_sbs_intra:
            self.view.display_side_by_side_episodes(
                intra_data,
                sessions_real[0],
                sessions_real[1],
                selected_events=pd.DataFrame(),
                sync_y=False,
            )
            self.assertGreaterEqual(len(ui_sbs_intra.warnings), 1)

        with (
            patch.object(DataView, "display_lfp_trend_logs", return_value=None),
            _patched_st() as ui_sbs_none,
        ):
            self.view.display_side_by_side_episodes(
                nav_data,
                sessions_real[0],
                sessions_real[1],
                selected_events=pd.DataFrame(),
                sync_y=True,
            )
            self.assertEqual(len(ui_sbs_none.figures), 0)

    def test_lfp_trend_logs_cache_events_rolling_stamps_and_anchors(self):
        """Cover figure cache, event markers, rolling sort/error & anchors."""
        # Build dataset with unsorted + duplicate timestamps, Center hemi,
        # missing Hemisphere key, multi-epoch SensingChannelSequence, and
        # malformed adaptive_stamps.
        t0 = datetime(2025, 1, 1, 0, 0, tzinfo=timezone.utc)
        dts_unsorted = [
            (t0 + timedelta(minutes=10)).isoformat(),
            t0.isoformat(),
            t0.isoformat(),  # duplicate timestamp
            (t0 + timedelta(minutes=20)).isoformat(),
            (t0 + timedelta(minutes=30)).isoformat(),
            (t0 + timedelta(minutes=40)).isoformat(),
            (t0 + timedelta(hours=60)).isoformat(),  # >48h gap for rangebreak
            (t0 + timedelta(hours=61)).isoformat(),
        ]
        plot_data = [
            {
                "Hemisphere": "Left",
                "DateTime": dts_unsorted,
                "LFP": [40.0, 45.0, 55.0, 50.0, 60.0, 65.0, 70.0, 75.0],
                "LFP_STD": [2.0] * 8,
                "Amplitude": [1.2, 1.3, 1.3, 1.4, 1.5, 1.5, 1.6, 1.7],
                "SensingChannelSequence": ["ZERO_TWO_LEFT"] * 4
                + ["ONE_THREE_LEFT"] * 4,
                "UpperLfpThresholdX": [t0.isoformat()],
                "UpperLfpThresholdY": [90.0],
                "LowerLfpThresholdX": [t0.isoformat()],
                "LowerLfpThresholdY": [30.0],
                "adaptive_stamp": [
                    {"adaptive": False, "start": t0.isoformat()},
                    {"adaptive": True, "start": None, "end": None},
                    {
                        "adaptive": True,
                        "start": "invalid_dt",
                        "end": "invalid_dt",
                    },
                    {
                        "adaptive": True,
                        "start": datetime(
                            9999, 12, 31, 23, 55, tzinfo=timezone.utc
                        ),
                        "end": datetime(
                            9999, 12, 31, 23, 55, tzinfo=timezone.utc
                        ),
                    },
                    {
                        "adaptive": True,
                        "start": t0.isoformat(),
                        "end": (t0 + timedelta(minutes=10)).isoformat(),
                    },
                    {
                        "adaptive": True,
                        "start": (t0 + timedelta(minutes=11)).isoformat(),
                        "end": (t0 + timedelta(minutes=20)).isoformat(),
                    },
                    {
                        "adaptive": True,
                        "start": (t0 + timedelta(minutes=40)).isoformat(),
                        "end": (t0 + timedelta(minutes=50)).isoformat(),
                    },
                ],
            },
            {
                "Hemisphere": "Center",
                "DateTime": [],
            },
            {
                "Hemisphere": "Center",
                "DateTime": [t0.isoformat()],
                "LFP": [35.0],
                "Amplitude": [0.8],
            },
        ]
        events_df = pd.DataFrame(
            [
                {"Date Time": "", "Event Name": "EmptyDt"},
                {"Date Time": "1999-01-01T00:00:00Z", "Event Name": "TooOld"},
                {
                    "Date Time": (t0 + timedelta(minutes=15)).isoformat(),
                    "Event Name": "Medication Taken",
                },
            ]
        )

        # 1) Subplots=True, collapse_gaps=True, show_thresholds=False -> prime
        # base figure cache AND hit cache on 2nd call with x_range AND with
        # render_chart=False + "unittest" temporarily popped from sys.modules!
        shared_state = {}
        x_sub = (
            "2026-01-01T00:00:00Z",
            "2026-01-02T00:00:00Z",
        )  # out-of-window x_range hits event marker fallback LFP loop!
        with _patched_st(session_init=shared_state) as ui_prime:
            fig1 = self.view.display_lfp_trend_logs(
                plot_data,
                events_df,
                use_subplots=True,
                collapse_gaps=True,
                show_thresholds=False,
                x_range=x_sub,
            )
            saved_state = dict(ui_prime.session_state)
            self.assertIsNotNone(fig1)

        # Cache hit with x_range & out-of-range-only events_df
        out_events = pd.DataFrame(
            [{"Date Time": "1999-01-01T00:00:00Z", "Event Name": "Out"}]
        )
        saved_unittest = sys.modules.pop("unittest", None)
        try:
            with _patched_st(session_init=saved_state) as ui_hit:
                fig_hit = self.view.display_lfp_trend_logs(
                    plot_data,
                    out_events,
                    use_subplots=True,
                    collapse_gaps=True,
                    show_thresholds=False,
                    x_range=x_sub,
                    render_chart=False,
                )
                self.assertIsNotNone(fig_hit)
                self.assertEqual(len(ui_hit.figures), 0)
        finally:
            if saved_unittest is not None:
                sys.modules["unittest"] = saved_unittest

        # Subplot cache hit with x_range=None, empty tickvals, and empty
        # annotations (`3334->3351` and `3371->3377`)
        sub_empty_meta_state = dict(saved_state)
        sub_empty_meta_state["_lfp_cached_x_meta"] = {
            "full_range": None,
            "tickvals": [],
            "ticktext": [],
        }
        cached_fig_key = next(
            k
            for k, v in sub_empty_meta_state.items()
            if isinstance(v, go.Figure)
        )
        sub_empty_meta_state[cached_fig_key].layout.annotations = ()
        with _patched_st(session_init=sub_empty_meta_state):
            self.view.display_lfp_trend_logs(
                plot_data,
                pd.DataFrame(),
                use_subplots=True,
                collapse_gaps=True,
                show_thresholds=False,
                x_range=None,
            )

        # 2) Subplots=False, collapse_gaps=True, show_rangeslider=True,
        # show_rolling_trend=False, show_thresholds=False -> prime & hit cache
        # with x_range=None!
        with _patched_st() as ui_ov:
            fig_ov1 = self.view.display_lfp_trend_logs(
                plot_data,
                events_df,
                use_subplots=False,
                collapse_gaps=True,
                show_rangeslider=True,
                show_rolling_trend=False,
                show_thresholds=False,
                x_range=None,
            )
            ov_state = dict(ui_ov.session_state)
            self.assertIsNotNone(fig_ov1)

        with _patched_st(session_init=ov_state):
            fig_ov2 = self.view.display_lfp_trend_logs(
                plot_data,
                events_df,
                use_subplots=False,
                collapse_gaps=True,
                show_rangeslider=True,
                show_rolling_trend=False,
                show_thresholds=False,
                x_range=None,
            )
            self.assertIsNotNone(fig_ov2)

        # 3) Single-point timeline, missing Hemisphere key (`3156`),
        # sparse NaNs (`len(valid_idx) < min_pts`), rolling window error,
        # and epoch `start: None` (`4010->4008`)
        single_pt = [
            {
                "Hemisphere": "Left",
                "DateTime": [t0.isoformat()],
                "LFP": [42.0],
                "Amplitude": [1.0],
            }
        ]
        for sub_flag in (True, False):
            with _patched_st():
                f_sp = self.view.display_lfp_trend_logs(
                    single_pt,
                    pd.DataFrame(),
                    use_subplots=sub_flag,
                    chart_key=f"sp_{sub_flag}",
                )
                self.assertIsNotNone(f_sp)

        with _patched_st():
            self.view.display_lfp_trend_logs(
                [],
                pd.DataFrame(),
                use_subplots=False,
                chart_key="no_hemi_key",
            )

        dts_6 = [(t0 + timedelta(minutes=10 * k)).isoformat() for k in range(6)]
        sparse_6 = [
            {
                "Hemisphere": "Left",
                "DateTime": dts_6,
                "LFP": [10.0, np.nan, np.nan, np.nan, np.nan, np.nan],
                "Amplitude": [1.0] * 6,
            }
        ]
        valid_6 = [
            {
                "Hemisphere": "Left",
                "DateTime": dts_6,
                "LFP": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
                "Amplitude": [1.0] * 6,
            }
        ]
        with _patched_st():
            self.view.display_lfp_trend_logs(
                sparse_6, pd.DataFrame(), chart_key="sparse_6"
            )
            self.view.display_lfp_trend_logs(
                valid_6,
                pd.DataFrame(),
                smooth_window="invalid_window_spec",
                chart_key="bad_roll_win",
            )

        with (
            patch.object(
                DataProcessor,
                "summarize_sensing_epochs",
                return_value=[
                    {"start": t0, "label": "0-2"},
                    {"start": None, "label": "1-3"},
                ],
            ),
            _patched_st(),
        ):
            self.view.display_lfp_trend_logs(
                valid_6,
                pd.DataFrame(),
                use_subplots=True,
                chart_key="ep_none_start",
            )

        # 4) Subplot title empty epoch labels & timestamp/anchor helpers
        with patch.object(
            DataProcessor,
            "summarize_sensing_epochs",
            return_value=[{"label": ""}],
        ):
            self.assertIn(
                "Left",
                DataView._build_lfp_subplot_title(
                    "Left", {"Hemisphere": "Left"}
                ),
            )
        with patch.object(
            DataProcessor,
            "summarize_sensing_epochs",
            return_value=[{"label": ""}, {"label": ""}],
        ):
            self.assertIn(
                "Left",
                DataView._build_lfp_subplot_title(
                    "Left", {"Hemisphere": "Left"}
                ),
            )

        # _extract_finite_timeline_timestamps fallback to all_datetimes
        ts_fb = DataView._extract_finite_timeline_timestamps(
            [
                "not_dict",
                {
                    "DateTime": [None, "bad_date"],
                    "LFP": [10.0, 20.0],
                    "Amplitude": [1.0, 2.0],
                },
            ],
            all_datetimes=[
                None,
                "bad_date",
                "2025-01-01T00:00:00Z",
                "2025-01-01T02:00:00",
            ],
        )
        self.assertEqual(len(ts_fb), 2)

        # _compute_timeline_x_axis_anchors where Episode 2 is tiny near last_ts
        # so `(_vis_sec(last_ts) - _vis_sec(cand)) / vis_total < min_frac_gap`
        ep_long_short = [
            {
                "DateTime": [
                    "2025-01-01T00:00:00Z",
                    "2025-01-05T04:00:00Z",  # 100h Episode 1
                    "2025-01-08T04:00:00Z",  # 72h gap -> Episode 2 start
                    "2025-01-08T05:00:00Z",  # 1h Episode 2 (< 7.2% of 101h!)
                ],
                "LFP": [50.0, 55.0, 60.0, 65.0],
            }
        ]
        anchors = DataView._compute_timeline_x_axis_anchors(
            ep_long_short, None, collapse_gaps=True
        )
        self.assertGreaterEqual(len(anchors["tickvals"]), 2)

    def test_lfp_frequency_smoothing_and_adbs_residency_branches(self):
        """Cover spectral snapshots, smoothing & residency/event UI."""
        # 1) display_lfp_frequency edge cases
        freq_bins = [5.0, 10.0, 15.0, 20.0, 25.0]
        freq_data = [
            {
                "EventID": 1,
                "Hemisphere": "Left",
                "EventName": "Medication",
                "DateTime": datetime(2025, 1, 1, 8, 0),
                "Frequency": freq_bins,
                "FFTBinData": [1.0, np.nan, 3.0, 4.0, np.nan],
            },
            {
                "EventID": 4,
                "Hemisphere": "Left",
                "EventName": "Medication",
                "DateTime": datetime(2025, 1, 1, 8, 2),
                "Frequency": freq_bins,
                "FFTBinData": [2.0, np.nan, 4.0, 5.0, np.nan],
            },
            {
                "EventID": 5,
                "Hemisphere": "Left",
                "EventName": "Tremor",
                "DateTime": datetime(2025, 1, 1, 8, 4),
                "Frequency": freq_bins,
                "FFTBinData": [1.5, 2.5, 3.5, 2.0, 1.0],
            },
            {
                "EventID": 1,
                "Hemisphere": "Right",
                "EventName": "Medication",
                "DateTime": datetime(2025, 1, 1, 8, 5),
                "Frequency": freq_bins,
                "FFTBinData": [np.nan] * 5,
            },
            {
                "EventID": 2,
                "Hemisphere": "Left",
                "EventName": "Mismatch",
                "DateTime": datetime(2025, 1, 1, 9, 0),
                "Frequency": freq_bins,
                "FFTBinData": [1.0, 2.0],
            },
            {
                "EventID": 3,
                "Hemisphere": "Left",
                "EventName": "Mismatch",
                "DateTime": datetime(2025, 1, 1, 9, 5),
                "Frequency": freq_bins,
                "FFTBinData": [1.0, 2.0, 3.0],
            },
        ]
        with _patched_st() as ui_empty_freq:
            empty_fig = self.view.display_lfp_frequency([])
            self.assertIsInstance(empty_fig, go.Figure)
            self.assertEqual(len(ui_empty_freq.infos), 1)

        with _patched_st(overrides={"Filter by Event Type": []}):
            self.assertIsNotNone(self.view.display_lfp_frequency(freq_data[:2]))

        with _patched_st(overrides={"Filter by Event Type": ["NoSuchEvent"]}):
            self.assertIsNotNone(self.view.display_lfp_frequency(freq_data[:2]))

        center_only_freq = [dict(freq_data[0], Hemisphere="Center")]
        with _patched_st():
            self.assertIsNotNone(
                self.view.display_lfp_frequency(center_only_freq)
            )

        with _patched_st(
            overrides={"Spectrum Display Mode": None}
        ) as ui_freq_none:
            self.view.display_lfp_frequency(freq_data[:2])
            self.assertEqual(len(ui_freq_none.figures), 1)

        with _patched_st(
            overrides={
                "Spectrum Display Mode": (
                    "Mean ± 1 SD by Event Type (Recommended for >6 events)"
                )
            }
        ) as ui_freq_env:
            self.view.display_lfp_frequency(freq_data)
            self.assertEqual(len(ui_freq_env.figures), 1)

        # 2) display_lfp_smoothing_controls inline=False
        with _patched_st():
            show_rt, win_m = self.view.display_lfp_smoothing_controls(
                inline=False
            )
            self.assertTrue(show_rt)
            self.assertTrue(bool(win_m))

        # 3) display_adbs_threshold_residency_and_event_response
        render_residency = (
            self.view.display_adbs_threshold_residency_and_event_response
        )
        with patch.object(
            DataProcessor,
            "compute_threshold_zone_residency",
            return_value={"hemispheres": {}},
        ):
            with _patched_st():
                self.assertIsNone(render_residency([{"Hemisphere": "Left"}]))

        # Single unique timestamp (with duplicate in same minute) + x_range
        # bad / 1-point + reject_vertical_alignment + stale win_mode_key
        single_ts_data = [
            {
                "Hemisphere": "Left",
                "DateTime": [
                    "2025-01-01T10:00:05Z",
                    "2025-01-01T10:00:15Z",
                    "2025-01-01T10:00:25Z",
                ],
                "LFP": [100.0, 80.0, 40.0],
                "Amplitude": [1.5, 1.6, 1.7],
                "UpperLfpThresholdX": ["2025-01-01T10:00:05Z"],
                "UpperLfpThresholdY": [90.0],
                "LowerLfpThresholdX": ["2025-01-01T10:00:05Z"],
                "LowerLfpThresholdY": [50.0],
                "MonitorFrequencyHz": 24.0,
            }
        ]
        with _patched_st():
            self.view.display_adbs_threshold_residency_and_event_response(
                single_ts_data,
                selected_events=pd.DataFrame(),
                x_range=("bad_s", "bad_e"),
                key="st_one_win",
            )

        t_start = datetime(2025, 1, 1, 8, 0, tzinfo=timezone.utc)
        multi_dts = [
            (t_start + timedelta(minutes=10 * k)).isoformat() for k in range(36)
        ]
        multi_res_data = [
            {
                "Hemisphere": "Left",
                "DateTime": multi_dts,
                "LFP": [120.0 - 2.0 * (k % 20) for k in range(36)],
                "Amplitude": [1.8] * 36,
                "UpperLfpThresholdX": [multi_dts[0]],
                "UpperLfpThresholdY": [105.0],
                "LowerLfpThresholdX": [multi_dts[0]],
                "LowerLfpThresholdY": [75.0],
                "MonitorFrequencyHz": 24.0,
            }
        ]
        valid_res = DataProcessor.compute_threshold_zone_residency(
            multi_res_data
        )
        # 1-point x_range (`len(ts_sub) < 2`), stale win_mode_key, and
        # reject_vertical_alignment (`5651-5652`)
        with (
            patch.object(
                DataProcessor,
                "compute_threshold_zone_residency",
                return_value=valid_res,
            ),
            _patched_st(
                session_init={"st1_analysis_win_mode": "stale_code"},
                reject_vertical_alignment=True,
            ),
        ):
            self.view.display_adbs_threshold_residency_and_event_response(
                multi_res_data,
                selected_events=pd.DataFrame(),
                x_range=(multi_dts[0], multi_dts[0]),
                key="st1",
            )

        # Two Adaptive ON bouts -> `all_bouts`, `bout_1`, and `custom` (no prev,
        # matching prev, and out-of-bounds prev) + non-med event names
        fake_bouts = [
            {
                "bout_index": 1,
                "label": "Bout 1",
                "start": t_start,
                "end": t_start + timedelta(hours=1),
            },
            {
                "bout_index": 2,
                "label": "Bout 2",
                "start": t_start + timedelta(hours=2),
                "end": t_start + timedelta(hours=3),
            },
        ]
        ev_non_med = [
            {
                "DateTime": t_start + timedelta(minutes=30),
                "EventName": "Tremor",
            },
            {
                "DateTime": t_start + timedelta(minutes=80),
                "EventName": "Freezing",
            },
        ]
        with patch.object(
            DataProcessor,
            "extract_adaptive_therapy_bouts",
            return_value=fake_bouts,
        ):
            for idx_m, (w_mode, init_st) in enumerate(
                (
                    ("all_bouts", {}),
                    ("bout_1", {}),
                    ("custom", {}),
                    ("custom", {"bm3_custom_ts_idx": (0, 2)}),
                    ("custom", {"bm4_custom_ts_idx": (-5, 99999)}),
                )
            ):
                mk = f"bm{idx_m}"
                merged_init = {
                    **init_st,
                    f"{mk}_analysis_win_mode": w_mode,
                }
                with _patched_st(
                    session_init=merged_init,
                    overrides={
                        f"{mk}_thr_src_mode": (
                            "Custom Reference" if idx_m == 0 else "Hardware IPG"
                        ),
                    },
                ):
                    render_residency(
                        multi_res_data,
                        selected_events=None,
                        all_events=ev_non_med,
                        key=mk,
                    )

        # Single Adaptive ON bout (`len(bout_codes) == 1`) auto-selects bout_1
        # + renders caption, and deselected `None` pill / stale sub-keys recover
        with patch.object(
            DataProcessor,
            "extract_adaptive_therapy_bouts",
            return_value=fake_bouts[:1],
        ):
            with _patched_st(
                session_init={
                    "sb1_win_scope_cat": "stale_cat",
                    "sb1_win_bout_sel": "stale_bout",
                    "_sb1_last_win_mode": "synced",
                    "sb1_analysis_win_mode": "synced",
                },
                overrides={"sb1_win_scope_cat": "bouts"},
            ) as ui_sb1:
                render_residency(
                    multi_res_data,
                    selected_events=None,
                    all_events=ev_non_med,
                    key="sb1",
                )
                self.assertEqual(
                    ui_sb1.session_state["sb1_analysis_win_mode"], "bout_1"
                )
                self.assertTrue(any("Bout 1" in c for c in ui_sb1.captions))
            with _patched_st(
                overrides={"sb_none_win_scope_cat": None}
            ) as ui_sb_none:
                render_residency(
                    multi_res_data,
                    selected_events=None,
                    all_events=ev_non_med,
                    key="sb_none",
                )
                self.assertEqual(
                    ui_sb_none.session_state["sb_none_analysis_win_mode"],
                    "synced",
                )

        ev_mix = pd.DataFrame(
            [
                {
                    "DateTime": t_start + timedelta(minutes=30),
                    "Date Time": (t_start + timedelta(minutes=30)).isoformat(),
                    "EventName": "Patient Note",
                    "Event Name": "Patient Note",
                },
                {
                    "DateTime": t_start + timedelta(minutes=70),
                    "Date Time": (t_start + timedelta(minutes=70)).isoformat(),
                    "EventName": "Levodopa Dose",
                    "Event Name": "Levodopa Dose",
                },
            ]
        )
        for idx_h, hz_lbl in enumerate(
            (
                "-30 to +60 min (Short Symptom Marker Window)",
                "-40 to +120 min (2-Hour Extended Window)",
                "-60 to +180 min (3-Hour Extended Window)",
                "-60 to +240 min (4-Hour Extended / Dose-Cycle Window)",
            )
        ):
            kp = f"hz{idx_h}"
            with _patched_st(
                overrides={
                    f"{kp}_ev_horizon": hz_lbl,
                    f"{kp}_ev_agg_mode": "Mean ± 1 SEM (Parametric)",
                    "Trajectory Aggregation Metric": (
                        "Mean ± 1 SEM (Parametric)"
                    ),
                }
            ) as ui_ev:
                self.view.display_adbs_threshold_residency_and_event_response(
                    multi_res_data,
                    selected_events=None,
                    all_events=ev_mix.to_dict("records"),
                    x_range=(multi_dts[0], multi_dts[35]),
                    key=kp,
                )
                self.assertGreaterEqual(len(ui_ev.figures), 1)

        with (
            patch.object(
                DataProcessor,
                "compute_threshold_zone_residency",
                side_effect=[
                    valid_res,
                    {"hemispheres": {}},
                    {"hemispheres": {}},
                ],
            ),
            patch.object(
                DataProcessor,
                "compute_event_triggered_lfp_response",
                side_effect=[
                    {
                        "has_events": True,
                        "n_events": 1,
                        "hemispheres": {"Left": {"curve": []}},
                    },
                    {
                        "has_events": True,
                        "n_events": 1,
                        "hemispheres": {},
                    },
                ],
            ),
        ):
            with _patched_st(
                session_init={"emp_analysis_win_mode": "custom"},
                overrides={
                    "emp_thr_src_mode": "Custom Reference",
                    "emp_up_Left": 150.0,
                },
            ):
                self.view.display_adbs_threshold_residency_and_event_response(
                    multi_res_data,
                    selected_events=ev_mix,
                    x_range=(multi_dts[2], multi_dts[20]),
                    key="emp",
                )
            with (
                patch.object(
                    DataProcessor,
                    "compute_threshold_zone_residency",
                    return_value=valid_res,
                ),
                _patched_st(),
            ):
                self.view.display_adbs_threshold_residency_and_event_response(
                    multi_res_data,
                    selected_events=ev_mix,
                    x_range=(multi_dts[2], multi_dts[20]),
                    key="emp2",
                )

        # Cover multi-episode residency Compare-mode isolation, full_timeline,
        # single-point `hdr_win is None`, unconfigured cDBS card variants,
        # `_extract_patient_hardware_thresholds` edge cases, and Threshold
        # Source branches (`Patient aDBS Group`, empty `prop_hemis`, `up_in=0`,
        # deselected `None` segmented_control, stale `src_mode_key`).
        self.assertEqual(
            self.view._extract_patient_hardware_thresholds(
                [
                    "not-a-dict",
                    {"Hemisphere": "Other", "UpperLfpThresholdY": [100.0]},
                    {"Hemisphere": "Left", "UpperLfpThresholdY": []},
                    {"Hemisphere": "Right", "UpperLfpThresholdY": [120.0]},
                ]
            ),
            {"Right": {"upper": 120.0, "lower": 78.0}},
        )
        html_cvd = self.view._build_unconfigured_cdbs_residency_html(
            {
                "Left": {
                    "lower_threshold": 40.0,
                    "upper_threshold": 80.0,
                    "monitor_band_label": "",
                    "daytime_awake": {"n_samples": 5},
                    "all_24h": {"n_samples": 8},
                    "night_sleep": {"n_samples": 3},
                    "day_night_modulation": {},
                },
                "Right": {
                    "lower_threshold": 45.0,
                    "upper_threshold": 85.0,
                    "monitor_band_label": "19.5 Hz",
                    "daytime_awake": {"n_samples": 6},
                    "all_24h": {"n_samples": 9},
                    "night_sleep": {"n_samples": 3},
                    "day_night_modulation": {
                        "day_median": 65.0,
                        "night_median": 50.0,
                        "pct_delta": -23.1,
                    },
                },
            },
            {},
            colorblind_safe=True,
        )
        self.assertIn("dbs-residency-bento--cvd", html_cvd)
        self.assertIn("Night Median: —", html_cvd)
        self.assertIn("-23.1% vs. Day", html_cvd)

        # Same-minute 2-point timeline (`len(ts_unique) == 1` -> `hdr_win is None`)
        single_pt_tl = [
            {
                "Hemisphere": "Left",
                "DateTime": [
                    "2025-01-01T08:00:05Z",
                    "2025-01-01T08:00:35Z",
                ],
                "LFP": [100.0, 110.0],
                "Amplitude": [1.5, 1.6],
            }
        ]
        with _patched_st(
            session_init={
                "sp1_thr_src_mode": "StaleMode",
                "sp1_main_expander": True,
            },
            overrides={"sp1_thr_src_mode": None},
        ) as ui_sp1:
            self.view._sync_residency_expander_state(
                "sp1_main_expander", "_sp1_expanded_persist"
            )
            self.assertTrue(ui_sp1.session_state["_sp1_expanded_persist"])
            self.view.display_adbs_threshold_residency_and_event_response(
                single_pt_tl, key="sp1"
            )
        with (
            patch.object(
                DataProcessor,
                "compute_adbs_threshold_proposal",
                return_value=None,
            ),
            _patched_st(
                session_init={"sp_noprop_thr_src_mode": "Awake Percentiles"},
                overrides={"sp_noprop_thr_src_mode": "Not Configured"},
            ) as ui_noprop,
        ):
            self.view.display_adbs_threshold_residency_and_event_response(
                single_pt_tl, key="sp_noprop"
            )
            self.assertEqual(
                ui_noprop.session_state["sp_noprop_thr_src_mode"],
                "Not Configured",
            )
        with (
            patch.object(
                DataProcessor,
                "compute_adbs_threshold_proposal",
                return_value={"hemispheres": {}},
            ),
            _patched_st(overrides={"sp_ep_thr_src_mode": "Custom Reference"}),
        ):
            self.view.display_adbs_threshold_residency_and_event_response(
                single_pt_tl, key="sp_ep"
            )
        with _patched_st(
            session_init={"sp_z_up_Left": 0.0},
            overrides={"sp_z_up_Left": 0.0},
        ):
            self.view.display_adbs_threshold_residency_and_event_response(
                single_pt_tl, key="sp_z"
            )

        # Multi-episode (>= 1d and < 1d) Compare-mode transitions & Patient Ref
        ep_a_dts = [
            (t_start + timedelta(hours=6 * k)).isoformat() for k in range(6)
        ]
        ep_b_dts = [
            (t_start + timedelta(days=5, hours=2 * k)).isoformat()
            for k in range(4)
        ]
        two_ep_tl = [
            {
                "Hemisphere": "Left",
                "DateTime": ep_a_dts + ep_b_dts,
                "LFP": [90.0 + 4.0 * k for k in range(10)],
                "Amplitude": [1.6] * 10,
                "UpperLfpThresholdSequence": [float("nan")] * 6 + [130.0] * 4,
                "LowerLfpThresholdSequence": [float("nan")] * 6 + [95.0] * 4,
            }
        ]
        ep_list = self.view.extract_recording_sessions(two_ep_tl)
        with _patched_st() as ui_cmp_trans:
            # 1) Compare mode with None target -> falls back to episode_1
            self.view.display_adbs_threshold_residency_and_event_response(
                two_ep_tl,
                key="cmp_tr",
                is_compare_mode=True,
                compare_target_session=None,
            )
            self.assertEqual(
                ui_cmp_trans.session_state["cmp_tr_analysis_win_mode"],
                "episode_1",
            )
            # 2) Compare target switches to episode_2 -> auto-updates
            self.view.display_adbs_threshold_residency_and_event_response(
                two_ep_tl,
                key="cmp_tr",
                is_compare_mode=True,
                compare_target_session=ep_list[1],
            )
            self.assertEqual(
                ui_cmp_trans.session_state["cmp_tr_analysis_win_mode"],
                "episode_2",
            )
            # 3) User manually selects full_timeline during compare -> preserved
            ui_cmp_trans.session_state["cmp_tr_analysis_win_mode"] = (
                "full_timeline"
            )
            self.view.display_adbs_threshold_residency_and_event_response(
                two_ep_tl,
                key="cmp_tr",
                is_compare_mode=True,
                compare_target_session=ep_list[0],
            )
            self.assertEqual(
                ui_cmp_trans.session_state["cmp_tr_analysis_win_mode"],
                "full_timeline",
            )
            # 4) Exit Compare mode -> resets back to synced
            self.view.display_adbs_threshold_residency_and_event_response(
                two_ep_tl,
                x_range=(ep_list[0]["start"], ep_list[0]["end"]),
                key="cmp_tr",
                is_compare_mode=False,
            )
            self.assertEqual(
                ui_cmp_trans.session_state["cmp_tr_analysis_win_mode"],
                "synced",
            )
            # 5) Select Patient aDBS Group + stale ep_sel_key recovery on Episode 1
            ui_cmp_trans.session_state["cmp_tr_thr_src_mode"] = (
                "Patient aDBS Group"
            )
            ui_cmp_trans.session_state["cmp_tr_win_episode_sel"] = "stale_ep"
            ui_cmp_trans.session_state["cmp_tr_win_scope_cat"] = "episode"
            self.view.display_adbs_threshold_residency_and_event_response(
                two_ep_tl,
                x_range=(ep_list[0]["start"], ep_list[0]["end"]),
                key="cmp_tr",
                is_compare_mode=False,
            )
            self.assertEqual(
                ui_cmp_trans.session_state["cmp_tr_analysis_win_mode"],
                "episode_1",
            )

        # 6) Standalone residency & peri-event lens panels + mixed-regime helpers
        self.assertTrue(
            self.view._has_mixed_timeline_regimes(
                [
                    {
                        "Hemisphere": "Left",
                        "DateTime": ["2025-01-01T08:00:00Z"],
                        "LFP": [100.0],
                        "UpperLfpThresholdY": [120.0, 120.0, None],
                    },
                    {
                        "Hemisphere": "Right",
                        "DateTime": ["2025-01-01T08:00:00Z"],
                        "LFP": [95.0],
                    },
                    "not-a-dict",
                ]
            )
        )
        self.assertTrue(
            self.view._has_mixed_timeline_regimes(
                [
                    {
                        "Hemisphere": "Left",
                        "DateTime": [
                            "2025-01-01T08:00:00Z",
                            "2025-01-01T08:10:00Z",
                        ],
                        "LFP": [100.0, 110.0],
                        "UpperLfpThresholdSequence": [120.0, 120.0],
                        "AdaptiveModeSequence": [False, "DUAL_THRESHOLD"],
                    },
                    {
                        "adaptive_stamp": [
                            "bad",
                            {"other": 1},
                            {"adaptive": True},
                            {"adaptive": False},
                        ]
                    },
                ]
            )
        )
        self.assertIsNone(self.view.display_adbs_threshold_residency_panel([]))
        with patch.object(
            DataProcessor,
            "compute_threshold_zone_residency",
            return_value={"hemispheres": {}},
        ):
            self.assertIsNone(
                self.view.display_adbs_threshold_residency_panel(two_ep_tl)
            )
        with _patched_st(
            overrides={
                "res_only_thr_src_mode": "Custom Reference",
                "res_only_up_Left": 135.0,
                "res_only_lo_Left": 85.0,
            }
        ):
            res_out = self.view.display_adbs_threshold_residency_panel(
                two_ep_tl, key="res_only"
            )
            self.assertIn("Left", res_out)

        self.assertIsNone(self.view.display_peri_event_lfp_response_panel([]))
        peri_dts_1 = [
            (t_start + timedelta(minutes=10 * k)).isoformat() for k in range(16)
        ]
        peri_dts_2 = [
            (t_start + timedelta(days=5, minutes=10 * k)).isoformat()
            for k in range(16)
        ]
        peri_mix_tl = [
            {
                "Hemisphere": "Left",
                "DateTime": peri_dts_1 + peri_dts_2,
                "LFP": ([120.0] * 7 + [80.0] * 9 + [140.0] * 7 + [90.0] * 9),
                "Amplitude": ([1.5] * 16 + [2.5] * 7 + [1.7] * 9),
                "UpperLfpThresholdSequence": [float("nan")] * 16 + [155.0] * 16,
                "LowerLfpThresholdSequence": [float("nan")] * 16 + [85.0] * 16,
                "MonitorFrequencySequence": [16.6] * 16 + [21.5] * 16,
            }
        ]
        peri_ev_df = pd.DataFrame(
            [
                {"DateTime": peri_dts_1[6], "EventName": "Medication"},
                {"DateTime": peri_dts_2[6], "EventName": "Medication"},
            ]
        )
        peri_ep_list = self.view.extract_recording_sessions(peri_mix_tl)
        with _patched_st(
            session_init={
                "pe_st_ev_scope_mode": "stale_scope",
                "pe_st_ev_regime_mode": "stale_regime",
            },
            overrides={
                "pe_st_ev_scope_mode": None,
                "pe_st_ev_regime_mode": None,
            },
        ):
            pe_res = self.view.display_peri_event_lfp_response_panel(
                peri_mix_tl,
                selected_events=None,
                all_events=peri_ev_df,
                key="pe_st",
                show_divider=False,
                default_scope="all_dates",
            )
            self.assertTrue(pe_res["has_events"])

        with _patched_st(
            overrides={
                "pe_cmp_ev_scope_mode": "synced_window",
                "pe_cmp_ev_regime_mode": "adbs",
            }
        ):
            self.view.display_peri_event_lfp_response_panel(
                peri_mix_tl,
                selected_events=None,
                all_events=peri_ev_df,
                key="pe_cmp",
                is_compare_mode=True,
                compare_target_session=peri_ep_list[1],
            )
            self.view.display_peri_event_lfp_response_panel(
                peri_mix_tl,
                selected_events=peri_ev_df.iloc[[1]],
                all_events=peri_ev_df,
                key="pe_cmp",
                is_compare_mode=False,
            )

        # Circadian & Cross-Episode Distribution Shift UI branch saturation:
        # 1. Unavailable / empty early exit & show_dist_shifts=False toggle
        with _patched_st(overrides={"circ_off_dist_shifts": False}):
            self.view._render_circadian_distribution_shifts([], None, "d_none")
            self.view.display_circadian_actigraphy_heatmap(
                peri_mix_tl, key="circ_off"
            )

        # 2. Multi-episode bilateral (single-day + multi-day labels, CVD palette,
        # Follow-Up Episodes vs Circadian Windows, reprogrammed vs compatible)
        dist_bilat = [
            {
                "Hemisphere": "Left",
                "Channel": "1–3",
                "MonitorFrequencyHz": 19.5,
                "DateTime": [
                    "2025-06-01T02:00:00Z",
                    "2025-06-01T09:00:00Z",
                    "2025-06-01T15:00:00Z",
                    "2025-06-05T09:00:00Z",
                    "2025-06-06T15:00:00Z",
                ],
                "LFP": [90.0, 180.0, 200.0, 260.0, 290.0],
                "Amplitude": [1.4, 2.0, 2.1, 2.4, 2.5],
                "UpperLfpThresholdSequence": [280.0] * 5,
                "LowerLfpThresholdSequence": [120.0] * 5,
                "AdaptiveModeSequence": ["DUAL_THRESHOLD"] * 5,
            },
            {
                "Hemisphere": "Right",
                "Channel": "9–11",
                "MonitorFrequencyHz": 19.5,
                "DateTime": [
                    "2025-06-01T10:00:00Z",
                    "2025-06-01T11:00:00Z",
                    "2025-06-05T10:00:00Z",
                    "2025-06-05T11:00:00Z",
                ],
                "LFP": [150.0, 150.0, 200.0, 200.0],
                "Amplitude": [float("nan")] * 4,
                "MonitorFrequencySequence": [16.6, 16.6, 21.5, 21.5],
            },
        ]
        with patch(
            "views.timeline_view.is_colorblind_safe_active", return_value=True
        ):
            with _patched_st(
                overrides={
                    "d_ep_dist_axis_mode": "Follow-Up Episodes (Awake)",
                    "d_cw_dist_axis_mode": (
                        "Circadian Windows (24h Phases & Awake)"
                    ),
                }
            ) as ui_dist:
                self.view._render_circadian_distribution_shifts(
                    dist_bilat, None, "d_ep"
                )
                self.view._render_circadian_distribution_shifts(
                    dist_bilat, None, "d_cw"
                )
                self.assertEqual(len(ui_dist.figures), 2)

        # 3. Single-episode unilateral custom windows:
        # - late_only (23:00–23:20 with Night 00–06 -> empty windows)
        # - awake_only (15:00–15:20 with narrow phases -> idx==4 first item)
        # - cross-year multi-episode unilateral
        late_only = [
            {
                "Hemisphere": "Left",
                "DateTime": [
                    "2025-06-01T23:00:00Z",
                    "2025-06-01T23:20:00Z",
                ],
                "LFP": [130.0, 140.0],
                "Amplitude": [float("nan"), float("nan")],
            }
        ]
        awake_only = [
            {
                "Hemisphere": "Left",
                "DateTime": [
                    "2025-06-01T15:00:00Z",
                    "2025-06-01T15:20:00Z",
                ],
                "LFP": [170.0, 190.0],
                "Amplitude": [2.0, 2.2],
            }
        ]
        unilat_xyear = [
            {
                "Hemisphere": "Left",
                "Channel": "1–3",
                "MonitorFrequencyHz": 19.5,
                "DateTime": [
                    "2025-06-01T09:00:00Z",
                    "2025-06-01T15:00:00Z",
                    "2025-12-31T09:00:00Z",
                    "2026-01-01T15:00:00Z",
                ],
                "LFP": [160.0, 160.0, 210.0, 230.0],
                "Amplitude": [1.8, 1.8, 2.2, 2.4],
                "UpperLfpThresholdSequence": [260.0] * 4,
                "LowerLfpThresholdSequence": [120.0] * 4,
                "AdaptiveModeSequence": ["DUAL_THRESHOLD"] * 4,
            }
        ]
        with _patched_st(
            overrides={
                "d_late_win_night_s": 0,
                "d_aw_win_morning_e": 7,
                "d_aw_win_afternoon_s": 7,
                "d_aw_win_afternoon_e": 8,
                "d_aw_win_evening_s": 8,
                "d_aw_win_evening_e": 9,
            }
        ) as ui_late:
            self.view._render_circadian_distribution_shifts(
                late_only, None, "d_late"
            )
            self.view._render_circadian_distribution_shifts(
                awake_only, None, "d_aw"
            )
            self.view._render_circadian_distribution_shifts(
                unilat_xyear, None, "d_xy"
            )
            self.assertEqual(len(ui_late.figures), 3)


if __name__ == "__main__":
    unittest.main()
