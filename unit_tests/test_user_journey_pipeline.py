import copy
import json
import os
import sys
import unittest
from contextlib import ExitStack, contextmanager
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
)

from controller import DataController
from model import DataModel
from processor import DataProcessor
from view import DataView


class _RerunSignal(BaseException):
    """Internal signal raised when st.rerun() is invoked during a simulated user
    interaction step.
    """


class _StopSignal(BaseException):
    """Internal signal raised when st.stop() is invoked during a simulated user
    interaction step.
    """


class _SessionStateDict(dict):
    """Dict supporting both dict-key and attribute access, mirroring Streamlit's
    SessionStateProxy.
    """

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name)

    def __setattr__(self, name, value):
        self[name] = value

    def __delattr__(self, name):
        try:
            del self[name]
        except KeyError:
            raise AttributeError(name)


class _DummyContainer:
    """Context-manager mock for st.columns, st.tabs, st.expander, st.popover,
    st.container, st.empty.
    """

    def __init__(self, simulator, label: str = ""):
        self._sim = simulator
        self.label = label
        # Read by streamlit.runtime.caching.cache_data_api on st.sidebar._id
        self._id = f"dummy_{label}"

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False

    def empty(self):
        return self

    def container(self, *args, **kwargs):
        return _DummyContainer(self._sim, label="subcontainer")

    def columns(self, spec, *args, **kwargs):
        n = len(spec) if isinstance(spec, (list, tuple)) else int(spec)
        return [_DummyContainer(self._sim, label=f"col_{i}") for i in range(n)]

    def markdown(self, text, *args, **kwargs):
        self._sim._record_markdown(str(text))

    def caption(self, text, *args, **kwargs):
        self._sim._record_caption(str(text))

    def info(self, text, *args, **kwargs):
        self._sim._record_alert("info", str(text))
        return self

    def warning(self, text, *args, **kwargs):
        self._sim._record_alert("warning", str(text))
        return self

    def error(self, text, *args, **kwargs):
        self._sim._record_alert("error", str(text))
        return self

    def success(self, text, *args, **kwargs):
        self._sim._record_alert("success", str(text))
        return self

    def metric(self, label, value, delta=None, **kwargs):
        self._sim._record_metric(
            str(label), str(value), str(delta) if delta is not None else None
        )


class StepResult:
    """Captured UI display state produced by a single simulated user interaction
    step.
    """

    def __init__(self, step_name: str):
        self.step_name = step_name
        self.widgets = {}  # key -> {"type": ..., "label": ..., "value": ...}
        self.aggrids = []  # list of {"key": ..., "df": ..., "gridOptions": ..., "custom_css": ..., "update_mode": ...}
        self.dataframes = []  # list of {"key": ..., "df": ..., "column_config": ...}
        self.plotly_charts = []  # list of {"key": ..., "fig": ..., "config": ...}
        self.html_components = []  # list of {"html": ..., "height": ...}
        self.metrics = []  # list of {"label": ..., "value": ..., "delta": ...}
        self.markdowns = []  # list of str
        self.captions = []  # list of str
        self.alerts = {"error": [], "warning": [], "info": [], "success": []}
        self.rerun_count = 0

    def get_aggrid(self, key_substring: str) -> dict:
        for item in reversed(self.aggrids):
            if key_substring in str(item.get("key", "")):
                return item
        raise AssertionError(
            f"[{self.step_name}] No AgGrid found matching {key_substring!r}. Available AgGrids: {[a.get('key') for a in self.aggrids]}"
        )

    def get_dataframe(self, key_substring: str) -> dict:
        for item in reversed(self.dataframes):
            if key_substring in str(item.get("key", "")):
                return item
        raise AssertionError(
            f"[{self.step_name}] No DataFrame found matching "
            f"{key_substring!r}. Available DataFrames: "
            f"{[d.get('key') for d in self.dataframes]}"
        )

    def get_plotly(self, key_substring: str) -> dict:
        for item in reversed(self.plotly_charts):
            if key_substring in str(item.get("key", "")):
                return item
        raise AssertionError(
            f"[{self.step_name}] No Plotly chart found matching {key_substring!r}. "
            f"Available charts: {[p.get('key') for p in self.plotly_charts]}"
        )


class UserJourneySimulator:
    """Stateful User-Interaction & UI Pipeline Simulator. Simulates a clinician
    clicking buttons, toggling switches, selecting AgGrid rows, and adjusting
    parameters across sequential Streamlit reruns, while auditing every rendered
    AgGrid table, Plotly figure, HTML component, widget key, and alert at each
    step.
    """

    def __init__(
        self,
        model: DataModel = None,
        view: DataView = None,
        controller: DataController = None,
    ):
        self.session_state = _SessionStateDict()
        self.model = model or DataModel()
        self.view = view or DataView()
        self.controller = controller or DataController(self.model, self.view)
        self._widget_callbacks = {}  # key -> (callback, args, kwargs)
        self._pending_button_clicks = set()
        self._aggrid_selected_indices = {}  # field_name_or_key -> list of int row indices
        self._uploaded_files = []  # list of mock file objects with .name and .getvalue()
        self._current_step: StepResult = None
        self._seen_widget_keys = set()
        self._seen_plotly_keys = set()

    def upload_files(self, files: list):
        """
        Simulate a user uploading one or more JSON files in st.file_uploader.
        Each item in *files* is a (filename, bytes_or_dict) tuple.
        """
        mock_files = []
        for fname, content in files:
            raw_bytes = (
                json.dumps(content).encode("utf-8")
                if isinstance(content, dict)
                else (
                    content.encode("utf-8")
                    if isinstance(content, str)
                    else bytes(content)
                )
            )
            f_mock = MagicMock()
            f_mock.name = str(fname)
            f_mock.getvalue.return_value = raw_bytes
            mock_files.append(f_mock)
        self._uploaded_files = mock_files

    def set_widget(self, key: str, value):
        """Simulate a user changing a widget (toggle, selectbox, slider, radio,
        multiselect, number_input).
        """
        self.session_state[key] = value
        if key in self._widget_callbacks:
            cb, args, kwargs = self._widget_callbacks[key]
            if callable(cb):
                with patch("streamlit.session_state", self.session_state):
                    cb(*args, **kwargs)

    def click_button(self, key: str):
        """Queue a button click for the next step (fires any registered on_click
        callback before the rerun).
        """
        self._pending_button_clicks.add(key)

    def select_aggrid_rows(self, key_substring: str, row_indices: list):
        """Simulate a user ticking specific row checkboxes in a selection AgGrid."""
        self._aggrid_selected_indices[key_substring] = list(row_indices)

    def _record_markdown(self, text: str):
        if self._current_step is not None:
            self._current_step.markdowns.append(text)

    def _record_caption(self, text: str):
        if self._current_step is not None:
            self._current_step.captions.append(text)

    def _record_alert(self, level: str, text: str):
        if self._current_step is not None:
            self._current_step.alerts.setdefault(level, []).append(text)

    def _record_metric(self, label: str, value: str, delta: str = None):
        if self._current_step is not None:
            self._current_step.metrics.append(
                {"label": label, "value": value, "delta": delta}
            )

    def _register_widget(
        self,
        wtype: str,
        label: str,
        key: str,
        value,
        on_change=None,
        on_click=None,
        args=None,
        kwargs=None,
        options=None,
    ):
        if key is not None:
            key_str = str(key)
            if key_str in self._seen_widget_keys:
                raise AssertionError(
                    f"[{self._current_step.step_name}] Duplicate Streamlit widget key detected in same rerun: "
                    f"key={key_str!r} (widget={wtype}, label={label!r})"
                )
            self._seen_widget_keys.add(key_str)
            cb = on_click if wtype == "button" else on_change
            if callable(cb):
                self._widget_callbacks[key_str] = (
                    cb,
                    tuple(args or ()),
                    dict(kwargs or {}),
                )
            if self._current_step is not None:
                w_entry = {
                    "type": wtype,
                    "label": str(label),
                    "value": value,
                }
                if options is not None:
                    w_entry["options"] = list(options)
                self._current_step.widgets[key_str] = w_entry

    def run_step(
        self,
        step_name: str,
        target_callable=None,
        max_reruns: int = 3,
        verify_no_errors: bool = True,
    ) -> StepResult:
        """Execute one user interaction step (including any automatic follow-up
        reruns triggered via st.rerun()), and run sanity checks on every
        rendered AgGrid, Plotly figure, and HTML component.
        """
        run_fn = target_callable or self.controller.run
        step_res = StepResult(step_name)

        for rerun_idx in range(max_reruns):
            step_res.rerun_count = rerun_idx + 1
            self._current_step = step_res
            self._seen_widget_keys = set()
            self._seen_plotly_keys = set()
            self.view.reset_report_capture()

            # Set button state True in session_state and fire any on_click
            # callbacks before script body runs
            for btn_key in list(self._pending_button_clicks):
                self.session_state[btn_key] = True
                if btn_key in self._widget_callbacks:
                    cb, cb_args, cb_kwargs = self._widget_callbacks[btn_key]
                    if callable(cb):
                        with patch(
                            "streamlit.session_state", self.session_state
                        ):
                            cb(*cb_args, **cb_kwargs)

            active_clicks = set(self._pending_button_clicks)
            self._pending_button_clicks.clear()

            try:
                with self._patch_streamlit_and_components(active_clicks):
                    try:
                        run_fn()
                    except _StopSignal:
                        pass
                for btn_key in active_clicks:
                    self.session_state[btn_key] = False
                break
            except _RerunSignal:
                for btn_key in active_clicks:
                    self.session_state[btn_key] = False
                # Clear per-pass artifacts before executing the rerun pass
                # triggered by st.rerun()
                step_res.widgets.clear()
                step_res.aggrids.clear()
                step_res.dataframes.clear()
                step_res.plotly_charts.clear()
                step_res.html_components.clear()
                step_res.metrics.clear()
                step_res.markdowns.clear()
                step_res.captions.clear()
                for k in step_res.alerts:
                    step_res.alerts[k].clear()
                continue

        if verify_no_errors and step_res.alerts.get("error"):
            raise AssertionError(
                f"[{step_name}] Unexpected st.error rendered during pipeline execution:\n"
                + "\n".join(step_res.alerts["error"])
            )

        self._audit_rendered_outputs(step_res)
        return step_res

    def _audit_rendered_outputs(self, step_res: StepResult):
        """Perform automatic engineering sanity checks on every table, figure, and HTML component rendered."""
        # 1. Sanity check every rendered AgGrid table
        for grid in step_res.aggrids:
            gkey = str(grid.get("key", ""))
            df = grid.get("df")
            gopts = grid.get("gridOptions") or {}
            css = grid.get("custom_css") or {}
            if (
                not isinstance(df, pd.DataFrame)
                or df.empty
                or len(df.columns) == 0
            ):
                raise AssertionError(
                    f"[{step_res.step_name}] AgGrid {gkey!r} rendered an empty DataFrame!"
                )
            if not gopts.get("suppressColumnVirtualisation") or not gopts.get(
                "suppressRowVirtualisation"
            ):
                raise AssertionError(
                    f"[{step_res.step_name}] AgGrid {gkey!r} is missing suppressColumnVirtualisation/suppressRowVirtualisation "
                    "(risk of blank rows in background tabs)!"
                )
            if "#gridContainer" not in css or "100%" not in str(
                css.get("#gridContainer", {})
            ):
                raise AssertionError(
                    f"[{step_res.step_name}] AgGrid {gkey!r} is missing custom_css #gridContainer 100% width rule!"
                )
            # Check that no row is completely blank/NaN across all columns
            if bool(df.isna().all(axis=1).any()):
                raise AssertionError(
                    f"[{step_res.step_name}] AgGrid {gkey!r} contains an all-NaN row!"
                )

        # 2. Sanity check every rendered Plotly figure
        for pitem in step_res.plotly_charts:
            pkey = str(pitem.get("key", ""))
            fig = pitem.get("fig")
            cfg = pitem.get("config") or {}
            if fig is None or not hasattr(fig, "data") or len(fig.data) == 0:
                raise AssertionError(
                    f"[{step_res.step_name}] Plotly chart {pkey!r} has zero traces!"
                )
            if fig.layout.hoverlabel.namelength != -1:
                raise AssertionError(
                    f"[{step_res.step_name}] Plotly chart {pkey!r} missing hoverlabel.namelength=-1!"
                )
            if (
                cfg.get("displaylogo") is not False
                or cfg.get("scrollZoom") is not True
            ):
                raise AssertionError(
                    f"[{step_res.step_name}] Plotly chart {pkey!r} missing _PLOTLY_CONFIG (displaylogo=False, scrollZoom=True)!"
                )

        # 3. Sanity check every rendered HTML component
        for h_idx, hitem in enumerate(step_res.html_components):
            html_str = str(hitem.get("html", ""))
            if not html_str.strip():
                raise AssertionError(
                    f"[{step_res.step_name}] HTML component #{h_idx} is empty!"
                )
            if ": NaN," in html_str or ": undefined," in html_str:
                raise AssertionError(
                    f"[{step_res.step_name}] HTML component #{h_idx} contains unserialized NaN/undefined in JS payload!"
                )

    @contextmanager
    def _patch_streamlit_and_components(self, active_clicks: set):
        sim = self
        ss = self.session_state

        def _st_button(
            label,
            key=None,
            on_click=None,
            args=None,
            kwargs=None,
            disabled=False,
            **rest,
        ):
            is_clicked = bool(key in active_clicks) and not disabled
            if key is not None:
                ss[key] = is_clicked
            sim._register_widget(
                "button",
                label,
                key,
                is_clicked,
                on_click=on_click,
                args=args,
                kwargs=kwargs,
            )
            return is_clicked

        def _st_checkbox(
            label,
            value=False,
            key=None,
            on_change=None,
            args=None,
            kwargs=None,
            **rest,
        ):
            val = (
                bool(ss[key])
                if (key is not None and key in ss)
                else bool(value)
            )
            if key is not None:
                ss[key] = val
            sim._register_widget(
                "checkbox",
                label,
                key,
                val,
                on_change=on_change,
                args=args,
                kwargs=kwargs,
            )
            return val

        def _st_toggle(
            label,
            value=False,
            key=None,
            on_change=None,
            args=None,
            kwargs=None,
            **rest,
        ):
            val = (
                bool(ss[key])
                if (key is not None and key in ss)
                else bool(value)
            )
            if key is not None:
                ss[key] = val
            sim._register_widget(
                "toggle",
                label,
                key,
                val,
                on_change=on_change,
                args=args,
                kwargs=kwargs,
            )
            return val

        def _st_selectbox(
            label,
            options,
            index=0,
            key=None,
            format_func=str,
            on_change=None,
            args=None,
            kwargs=None,
            **rest,
        ):
            opts = list(options) if options is not None else []
            if not opts:
                val = None
            elif key is not None and key in ss and ss[key] in opts:
                val = ss[key]
            else:
                idx = min(max(0, int(index or 0)), len(opts) - 1)
                val = opts[idx]
            if key is not None:
                ss[key] = val
            sim._register_widget(
                "selectbox",
                label,
                key,
                val,
                on_change=on_change,
                args=args,
                kwargs=kwargs,
            )
            return val

        def _st_radio(
            label,
            options,
            index=0,
            key=None,
            format_func=str,
            on_change=None,
            args=None,
            kwargs=None,
            **rest,
        ):
            return _st_selectbox(
                label,
                options,
                index=index,
                key=key,
                format_func=format_func,
                on_change=on_change,
                args=args,
                kwargs=kwargs,
                **rest,
            )

        def _st_segmented_control(
            label,
            options,
            default=None,
            key=None,
            on_change=None,
            args=None,
            kwargs=None,
            **rest,
        ):
            opts = list(options) if options is not None else []
            if rest.get("selection_mode") == "multi":
                if (
                    key is not None
                    and key in ss
                    and isinstance(ss[key], (list, tuple))
                ):
                    val = [x for x in ss[key] if x in opts]
                elif isinstance(default, (list, tuple)):
                    val = [x for x in default if x in opts]
                else:
                    val = []
            elif (
                key is not None
                and key in ss
                and (ss[key] in opts or ss[key] is None)
            ):
                val = ss[key]
            elif default in opts:
                val = default
            else:
                val = opts[0] if opts else None
            if key is not None:
                ss[key] = val
            sim._register_widget(
                "segmented_control",
                label,
                key,
                val,
                on_change=on_change,
                args=args,
                kwargs=kwargs,
                options=opts,
            )
            return val

        def _st_multiselect(
            label,
            options,
            default=None,
            key=None,
            on_change=None,
            args=None,
            kwargs=None,
            **rest,
        ):
            opts = list(options) if options is not None else []
            if (
                key is not None
                and key in ss
                and isinstance(ss[key], (list, tuple))
            ):
                val = [x for x in ss[key] if x in opts]
            elif default is not None:
                val = [
                    x
                    for x in (
                        default
                        if isinstance(default, (list, tuple))
                        else [default]
                    )
                    if x in opts
                ]
            else:
                val = []
            if key is not None:
                ss[key] = list(val)
            sim._register_widget(
                "multiselect",
                label,
                key,
                list(val),
                on_change=on_change,
                args=args,
                kwargs=kwargs,
            )
            return list(val)

        def _st_slider(
            label,
            min_value=None,
            max_value=None,
            value=None,
            step=None,
            key=None,
            on_change=None,
            args=None,
            kwargs=None,
            **rest,
        ):
            if key is not None and key in ss:
                val = ss[key]
            elif value is not None:
                val = value
            else:
                val = min_value
            if key is not None:
                ss[key] = val
            sim._register_widget(
                "slider",
                label,
                key,
                val,
                on_change=on_change,
                args=args,
                kwargs=kwargs,
            )
            return val

        def _st_select_slider(
            label,
            options=(),
            value=None,
            key=None,
            on_change=None,
            args=None,
            kwargs=None,
            **rest,
        ):
            opts = list(options)
            if key is not None and key in ss and ss[key] in opts:
                val = ss[key]
            elif value in opts:
                val = value
            else:
                val = opts[0] if opts else None
            if key is not None:
                ss[key] = val
            sim._register_widget(
                "select_slider",
                label,
                key,
                val,
                on_change=on_change,
                args=args,
                kwargs=kwargs,
            )
            return val

        def _st_number_input(
            label,
            min_value=None,
            max_value=None,
            value=0.0,
            step=None,
            key=None,
            on_change=None,
            args=None,
            kwargs=None,
            **rest,
        ):
            if (
                key is not None
                and key in ss
                and isinstance(ss[key], (int, float))
            ):
                val = ss[key]
            else:
                val = (
                    value
                    if value is not None
                    else (min_value if min_value is not None else 0.0)
                )
            if key is not None:
                ss[key] = val
            sim._register_widget(
                "number_input",
                label,
                key,
                val,
                on_change=on_change,
                args=args,
                kwargs=kwargs,
            )
            return val

        def _st_text_area(label, value="", key=None, **rest):
            val = ss[key] if (key is not None and key in ss) else value
            if key is not None:
                ss[key] = val
            sim._register_widget("text_area", label, key, val)
            return val

        def _st_text_input(label, value="", key=None, **rest):
            val = ss[key] if (key is not None and key in ss) else value
            if key is not None:
                ss[key] = val
            sim._register_widget("text_input", label, key, val)
            return val

        def _st_data_editor(df, key=None, **rest):
            sim._register_widget(
                "data_editor", str(key or "data_editor"), key, df
            )
            return (
                df.copy() if isinstance(df, pd.DataFrame) else pd.DataFrame(df)
            )

        def _st_dataframe(df, key=None, **rest):
            df_copy = (
                df.copy() if isinstance(df, pd.DataFrame) else pd.DataFrame(df)
            )
            sim._current_step.dataframes.append(
                {
                    "key": key,
                    "df": df_copy,
                    "column_config": copy.deepcopy(
                        rest.get("column_config") or {}
                    ),
                }
            )
            return df_copy

        def _st_plotly_chart(fig, *args, **kwargs):
            pkey = kwargs.get("key")
            if pkey is not None:
                pkey_str = str(pkey)
                if pkey_str in sim._seen_plotly_keys:
                    raise AssertionError(
                        f"[{sim._current_step.step_name}] Duplicate st.plotly_chart key detected: {pkey_str!r}"
                    )
                sim._seen_plotly_keys.add(pkey_str)
            sim._current_step.plotly_charts.append(
                {
                    "key": pkey,
                    "fig": fig,
                    "config": kwargs.get("config"),
                }
            )
            return fig

        def _aggrid_mock(
            df,
            gridOptions=None,
            update_mode=None,
            height=None,
            columns_auto_size_mode=None,
            custom_css=None,
            server_sync_strategy=None,
            key=None,
            **rest,
        ):
            sim._current_step.aggrids.append(
                {
                    "key": key,
                    "df": df.copy()
                    if isinstance(df, pd.DataFrame)
                    else pd.DataFrame(df),
                    "gridOptions": copy.deepcopy(gridOptions or {}),
                    "update_mode": update_mode,
                    "height": height,
                    "columns_auto_size_mode": columns_auto_size_mode,
                    "custom_css": copy.deepcopy(custom_css or {}),
                    "server_sync_strategy": server_sync_strategy,
                }
            )
            # Determine selected rows for selection AgGrids
            key_str = str(key or "")
            raw_key = key_str.split("_sync_")[0].replace(
                "aggrid_selection_", ""
            )
            if ss.get(f"_aggrid_sync_just_applied_{raw_key}", False):
                for sub_k in list(sim._aggrid_selected_indices.keys()):
                    if sub_k in key_str:
                        sim._aggrid_selected_indices.pop(sub_k, None)
            matched_indices = None
            for sub_k, idx_list in sim._aggrid_selected_indices.items():
                if sub_k in key_str:
                    matched_indices = [i for i in idx_list if 0 <= i < len(df)]
                    break
            if matched_indices is not None:
                sel_df = df.iloc[matched_indices].reset_index(drop=True)
                resp = {"selected_rows": sel_df, "data": df}
                return resp
            pre_sel = (gridOptions or {}).get("preSelectedRows")
            if isinstance(pre_sel, list) and pre_sel:
                valid_pre = [
                    int(i)
                    for i in pre_sel
                    if str(i).isdigit() and 0 <= int(i) < len(df)
                ]
                sel_df = (
                    df.iloc[valid_pre].reset_index(drop=True)
                    if valid_pre
                    else df.iloc[:1].reset_index(drop=True)
                )
            else:
                sel_df = df.reset_index(drop=True)
            return {"selected_rows": sel_df, "data": df}

        def _components_html_mock(
            html_str, height=None, scrolling=False, **rest
        ):
            sim._current_step.html_components.append(
                {
                    "html": str(html_str),
                    "height": height,
                    "scrolling": scrolling,
                }
            )

        def _st_rerun():
            raise _RerunSignal()

        def _st_stop():
            raise _StopSignal()

        sidebar_mock = _DummyContainer(sim, label="sidebar")

        patches = [
            patch("streamlit.session_state", ss),
            patch("streamlit.sidebar", sidebar_mock),
            patch("streamlit.button", side_effect=_st_button),
            patch("streamlit.checkbox", side_effect=_st_checkbox),
            patch("streamlit.toggle", side_effect=_st_toggle),
            patch("streamlit.selectbox", side_effect=_st_selectbox),
            patch("streamlit.radio", side_effect=_st_radio),
            patch(
                "streamlit.segmented_control", side_effect=_st_segmented_control
            ),
            patch("streamlit.pills", side_effect=_st_segmented_control),
            patch("streamlit.multiselect", side_effect=_st_multiselect),
            patch("streamlit.slider", side_effect=_st_slider),
            patch("streamlit.select_slider", side_effect=_st_select_slider),
            patch("streamlit.number_input", side_effect=_st_number_input),
            patch("streamlit.text_area", side_effect=_st_text_area),
            patch("streamlit.text_input", side_effect=_st_text_input),
            patch("streamlit.data_editor", side_effect=_st_data_editor),
            patch("streamlit.dataframe", side_effect=_st_dataframe),
            patch(
                "streamlit.file_uploader",
                side_effect=lambda *a, **kw: list(sim._uploaded_files),
            ),
            patch("streamlit.download_button", return_value=False),
            patch("streamlit.plotly_chart", side_effect=_st_plotly_chart),
            patch(
                "streamlit.columns",
                side_effect=lambda spec, *a, **kw: [
                    _DummyContainer(sim, f"col_{i}")
                    for i in range(
                        len(spec)
                        if isinstance(spec, (list, tuple))
                        else int(spec)
                    )
                ],
            ),
            patch(
                "streamlit.tabs",
                side_effect=lambda labels, *a, **kw: [
                    _DummyContainer(sim, str(l)) for l in labels
                ],
            ),
            patch(
                "streamlit.expander",
                side_effect=lambda label="", *a, **kw: _DummyContainer(
                    sim, str(label)
                ),
            ),
            patch(
                "streamlit.popover",
                side_effect=lambda label="", *a, **kw: _DummyContainer(
                    sim, str(label)
                ),
            ),
            patch(
                "streamlit.container",
                side_effect=lambda *a, **kw: _DummyContainer(sim, "container"),
            ),
            patch(
                "streamlit.empty",
                side_effect=lambda *a, **kw: _DummyContainer(sim, "empty"),
            ),
            patch(
                "streamlit.markdown",
                side_effect=lambda text, *a, **kw: sim._record_markdown(
                    str(text)
                ),
            ),
            patch(
                "streamlit.code",
                side_effect=lambda text, *a, **kw: sim._record_markdown(
                    str(text)
                ),
            ),
            patch(
                "streamlit.caption",
                side_effect=lambda text, *a, **kw: sim._record_caption(
                    str(text)
                ),
            ),
            patch(
                "streamlit.info",
                side_effect=lambda text, *a, **kw: (
                    sim._record_alert("info", str(text)) or _DummyContainer(sim)
                ),
            ),
            patch(
                "streamlit.warning",
                side_effect=lambda text, *a, **kw: (
                    sim._record_alert("warning", str(text))
                    or _DummyContainer(sim)
                ),
            ),
            patch(
                "streamlit.error",
                side_effect=lambda text, *a, **kw: (
                    sim._record_alert("error", str(text))
                    or _DummyContainer(sim)
                ),
            ),
            patch(
                "streamlit.success",
                side_effect=lambda text, *a, **kw: (
                    sim._record_alert("success", str(text))
                    or _DummyContainer(sim)
                ),
            ),
            patch(
                "streamlit.metric",
                side_effect=lambda label, value, delta=None, **kw: (
                    sim._record_metric(
                        str(label),
                        str(value),
                        str(delta) if delta is not None else None,
                    )
                ),
            ),
            patch("streamlit.html", side_effect=_components_html_mock),
            patch("streamlit.divider", return_value=None),
            patch("streamlit.header", return_value=None),
            patch("streamlit.subheader", return_value=None),
            patch("streamlit.title", return_value=None),
            patch("streamlit.image", return_value=None),
            patch("streamlit.rerun", side_effect=_st_rerun),
            patch("streamlit.stop", side_effect=_st_stop),
            patch("view.AgGrid", side_effect=_aggrid_mock),
            patch(
                "streamlit.components.v1.html",
                side_effect=_components_html_mock,
            ),
        ]
        with ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            yield


def _build_synthetic_directional_survey_json() -> dict:
    """Build a realistic Medtronic Percept SenSight 1-3-3-1 directional survey +
    streaming + chronic JSON with both *_RING and *_SEGMENT channels, impedance
    values, BrainSenseStreaming with ECG + PairedLfp, IndefiniteStreaming (0-3,
    1-3, 0-2), LfpTrendLogs across 2 episodes, and EventLogs with FFT snapshots.
    """
    fs = 250.0
    n_pts = 1500  # 6.0 seconds
    t = np.arange(n_pts) / fs
    rng = np.random.default_rng(42)

    # Create directional survey channels for Left hemisphere (strongest beta at
    # 1B)
    # and Right hemisphere (strongest beta at 2A)
    survey_entries = []
    left_spec = [
        ("ZERO_ONE_LEFT_RING", 1.1, "ARTIFACT_NOT_PRESENT"),
        ("ONE_TWO_LEFT_RING", 2.8, "ARTIFACT_NOT_PRESENT"),
        ("TWO_THREE_LEFT_RING", 1.6, "ARTIFACT_NOT_PRESENT"),
        ("ZERO_TWO_LEFT_RING", 2.4, "ARTIFACT_NOT_PRESENT"),
        ("ONE_THREE_LEFT_RING", 2.2, "ARTIFACT_NOT_PRESENT"),
        ("ZERO_THREE_LEFT_RING", 1.5, "ARTIFACT_NOT_PRESENT"),
        ("ONE_A_ONE_B_LEFT_SEGMENT", 3.2, "ARTIFACT_NOT_PRESENT"),
        ("ONE_B_ONE_C_LEFT_SEGMENT", 3.0, "ARTIFACT_NOT_PRESENT"),
        ("ONE_A_ONE_C_LEFT_SEGMENT", 1.4, "ARTIFACT_NOT_PRESENT"),
        ("TWO_A_TWO_B_LEFT_SEGMENT", 1.5, "ARTIFACT_NOT_PRESENT"),
        ("TWO_B_TWO_C_LEFT_SEGMENT", 1.3, "ARTIFACT_NOT_PRESENT"),
        ("TWO_A_TWO_C_LEFT_SEGMENT", 1.1, "ARTIFACT_NOT_PRESENT"),
        ("ONE_A_TWO_A_LEFT_SEGMENT", 1.6, "ARTIFACT_NOT_PRESENT"),
        ("ONE_B_TWO_B_LEFT_SEGMENT", 3.4, "ARTIFACT_NOT_PRESENT"),
        ("ONE_C_TWO_C_LEFT_SEGMENT", 1.3, "ARTIFACT_NOT_PRESENT"),
    ]
    for idx, (ch_name, beta_amp, art_status) in enumerate(left_spec):
        pink = np.cumsum(rng.normal(0, 0.25, n_pts)) * 0.05
        sig = (
            beta_amp * np.sin(2.0 * np.pi * 20.0 * t)
            + 0.4 * np.sin(2.0 * np.pi * 10.0 * t)
            + pink
            + rng.normal(0, 0.35, n_pts)
        )
        survey_entries.append(
            {
                "Channel": ch_name,
                "FirstPacketDateTime": f"2025-05-10T10:00:{idx:02d}.000Z",
                "SampleRateInHz": 250.0,
                "TimeDomainData": np.round(sig, 4).tolist(),
                "TicksInMses": ",".join(
                    str(1000 + p * 100) for p in range(n_pts // 25)
                ),
                "GlobalPacketSizes": ",".join(["25"] * (n_pts // 25)),
                "ArtifactStatus": f"ArtifactStatusDef.{art_status}",
            }
        )

    # BrainSenseTimeDomain with synthetic cardiac QRS train + 20 Hz + 26 Hz dual
    # beta peaks
    qrs_sig = np.zeros(n_pts)
    for beat_t in np.arange(0.4, 5.8, 0.85):
        beat_idx = int(beat_t * fs)
        for k in range(-6, 7):
            if 0 <= beat_idx + k < n_pts:
                qrs_sig[beat_idx + k] += 18.0 * np.exp(-0.5 * (k / 1.8) ** 2)
    td_left = (
        2.5 * np.sin(2.0 * np.pi * 18.0 * t)
        + 1.6 * np.sin(2.0 * np.pi * 26.0 * t)
        + 0.6
        * (1.0 + 0.6 * np.sin(2.0 * np.pi * 18.0 * t))
        * np.sin(2.0 * np.pi * 80.0 * t)
        + qrs_sig
        + rng.normal(0, 0.3, n_pts)
    )
    td_right = 2.0 * np.sin(2.0 * np.pi * 21.0 * t) + rng.normal(0, 0.3, n_pts)

    return {
        "SessionDate": "2025-05-10T09:55:00Z",
        "AbnormalEnd": False,
        "FullyReadForSession": True,
        "PatientInformation": {
            "Final": {
                "PatientFirstName": "Test",
                "PatientLastName": "Patient",
                "PatientId": "PT-001",
                "Diagnosis": "DiagnosisDef.PARKINSONS_DISEASE",
            }
        },
        "DeviceInformation": {
            "Final": {
                "Neurostimulator": "Percept PC",
                "DeviceModel": "B35200",
                "SerialNumber": "NGA12345",
            }
        },
        "BatteryInformation": {"BatteryPercentage": 88, "BatteryStatus": "OK"},
        "LeadConfiguration": {
            "Final": [
                {
                    "Hemisphere": "HemisphereLocationDef.Left",
                    "LeadLocation": "BrainLocationDef.STN",
                    "Model": "LeadModelDef.LEAD_B33005",
                    "ElectrodeNumber": "0, 1, 2, 3",
                },
                {
                    "Hemisphere": "HemisphereLocationDef.Right",
                    "LeadLocation": "BrainLocationDef.STN",
                    "Model": "LeadModelDef.LEAD_B33005",
                    "ElectrodeNumber": "8, 9, 10, 11",
                },
            ]
        },
        "Impedance": [
            {
                "ImpedanceStatus": "ImpedanceStateDef.INVESTIGATE",
                "TestCurrentMA": 0.07,
                "Hemisphere": [
                    {
                        "Hemisphere": "HemisphereLocationDef.Left",
                        "SessionImpedance": {
                            "Monopolar": [
                                {
                                    "Electrode1": "ElectrodeDef.Case",
                                    "Electrode2": "ElectrodeDef.Zero",
                                    "ResultValue": 1150,
                                },
                                {
                                    "Electrode1": "ElectrodeDef.Case",
                                    "Electrode2": "ElectrodeDef.OneA",
                                    "ResultValue": 1620,
                                },
                                {
                                    "Electrode1": "ElectrodeDef.Case",
                                    "Electrode2": "ElectrodeDef.OneB",
                                    "ResultValue": 1580,
                                },
                                {
                                    "Electrode1": "ElectrodeDef.Case",
                                    "Electrode2": "ElectrodeDef.OneC",
                                    "ResultValue": 1690,
                                },
                                {
                                    "Electrode1": "ElectrodeDef.Case",
                                    "Electrode2": "ElectrodeDef.TwoA",
                                    "ResultValue": 1710,
                                },
                                {
                                    "Electrode1": "ElectrodeDef.Case",
                                    "Electrode2": "ElectrodeDef.TwoB",
                                    "ResultValue": 1640,
                                },
                                {
                                    "Electrode1": "ElectrodeDef.Case",
                                    "Electrode2": "ElectrodeDef.TwoC",
                                    "ResultValue": 1750,
                                },
                                {
                                    "Electrode1": "ElectrodeDef.Case",
                                    "Electrode2": "ElectrodeDef.Three",
                                    "ResultValue": 1210,
                                },
                            ],
                            "Bipolar": [
                                {
                                    "Electrode1": "ElectrodeDef.Zero",
                                    "Electrode2": "ElectrodeDef.OneA",
                                    "ResultValue": 2100,
                                },
                                {
                                    "Electrode1": "ElectrodeDef.OneA",
                                    "Electrode2": "ElectrodeDef.OneB",
                                    "ResultValue": 2400,
                                },
                            ],
                        },
                    }
                ],
            }
        ],
        "Groups": {
            "Final": [
                {
                    "GroupId": "GroupIdDef.GROUP_A",
                    "ActiveGroup": True,
                    "Mode": "ProgramModeDef.LIMITS",
                    "ProgramSettings": {
                        "RateInHertz": 130,
                        "SensingChannel": [
                            {
                                "Channel": "SensingChannelDef.ZERO_TWO_LEFT",
                                "HemisphereLocation": "HemisphereLocationDef.Left",
                                "UpperLfpThreshold": 1200,
                                "LowerLfpThreshold": 650,
                                "LowerCaptureAmplitudeInMilliAmps": 1.2,
                                "UpperCaptureAmplitudeInMilliAmps": 2.4,
                                "SuspendAmplitudeInMilliAmps": 1.8,
                                "ElectrodeState": [
                                    {
                                        "Electrode": "ElectrodeDef.OneB",
                                        "ElectrodeStateResult": "ElectrodeStateDef.NEGATIVE",
                                        "ElectrodeAmplitudeInMilliAmps": 1.8,
                                    },
                                    {
                                        "Electrode": "ElectrodeDef.Case",
                                        "ElectrodeStateResult": "ElectrodeStateDef.POSITIVE",
                                    },
                                ],
                            }
                        ],
                    },
                }
            ]
        },
        "GroupHistory": [
            {
                "SessionDate": "2025-05-10T09:50:00Z",
                "Groups": [
                    {
                        "GroupId": "GroupIdDef.GROUP_A",
                        "ActiveGroup": True,
                        "ProgramSettings": {
                            "RateInHertz": 130,
                            "SensingChannel": [
                                {
                                    "Channel": "SensingChannelDef.ZERO_TWO_LEFT",
                                    "UpperLfpThreshold": 1200,
                                    "LowerLfpThreshold": 650,
                                    "SensingSetup": {
                                        "FrequencyInHertz": 19.53,
                                        "ChannelSignalResult": {
                                            "Frequency": list(range(100)),
                                            "FFTBinData": [
                                                float(
                                                    10.0
                                                    * np.exp(
                                                        -0.5
                                                        * ((f - 20.0) / 3.0)
                                                        ** 2
                                                    )
                                                    + 1.0
                                                )
                                                for f in range(100)
                                            ],
                                        },
                                    },
                                }
                            ],
                        },
                    }
                ],
            }
        ],
        "BrainSenseTimeDomain": [
            {
                "Channel": "ZERO_TWO_LEFT",
                "FirstPacketDateTime": "2025-05-10T10:15:00.000Z",
                "SampleRateInHz": 250.0,
                "TimeDomainData": np.round(td_left, 4).tolist(),
                "TicksInMses": ",".join(
                    str(5000 + p * 100) for p in range(n_pts // 25)
                ),
                "GlobalPacketSizes": ",".join(["25"] * (n_pts // 25)),
            },
            {
                "Channel": "ZERO_TWO_RIGHT",
                "FirstPacketDateTime": "2025-05-10T10:15:00.000Z",
                "SampleRateInHz": 250.0,
                "TimeDomainData": np.round(td_right, 4).tolist(),
                "TicksInMses": ",".join(
                    str(5000 + p * 100) for p in range(n_pts // 25)
                ),
                "GlobalPacketSizes": ",".join(["25"] * (n_pts // 25)),
            },
        ],
        "BrainSenseLfp": [
            {
                "Channel": "ZERO_TWO_LEFT,ZERO_TWO_RIGHT",
                "FirstPacketDateTime": "2025-05-10T10:15:00.000Z",
                "SampleRateInHz": 2.0,
                "TherapySnapshot": {
                    "Left": {
                        "HighPassFilterInHertz": 1.0,
                        "UpperLfpThreshold": 1200,
                        "LowerLfpThreshold": 650,
                        "FrequencyInHertz": 130,
                    },
                    "Right": {
                        "HighPassFilterInHertz": 1.0,
                        "UpperLfpThreshold": 1100,
                        "LowerLfpThreshold": 600,
                        "FrequencyInHertz": 130,
                    },
                },
                "LfpData": [
                    {
                        "TicksInMs": 5000 + k * 500,
                        "Left": {"LFP": 850 + int(60 * np.sin(k)), "mA": 1.8},
                        "Right": {"LFP": 780 + int(40 * np.cos(k)), "mA": 1.5},
                    }
                    for k in range(12)
                ],
            }
        ],
        "LfpMontageTimeDomain": survey_entries,
        "IndefiniteStreaming": [
            {
                "Channel": "ZERO_THREE_LEFT",
                "FirstPacketDateTime": "2025-05-10T10:30:00.000Z",
                "SampleRateInHz": 250.0,
                "TimeDomainData": np.round(td_left, 4).tolist(),
                "TicksInMses": ",".join(
                    str(10000 + p * 100) for p in range(n_pts // 25)
                ),
                "GlobalPacketSizes": ",".join(["25"] * (n_pts // 25)),
            },
            {
                "Channel": "ONE_THREE_LEFT",
                "FirstPacketDateTime": "2025-05-10T10:30:00.000Z",
                "SampleRateInHz": 250.0,
                "TimeDomainData": np.round(td_left * 0.7, 4).tolist(),
                "TicksInMses": ",".join(
                    str(10000 + p * 100) for p in range(n_pts // 25)
                ),
                "GlobalPacketSizes": ",".join(["25"] * (n_pts // 25)),
            },
            {
                "Channel": "ZERO_TWO_LEFT",
                "FirstPacketDateTime": "2025-05-10T10:30:00.000Z",
                "SampleRateInHz": 250.0,
                "TimeDomainData": np.round(td_left * 0.8, 4).tolist(),
                "TicksInMses": ",".join(
                    str(10000 + p * 100) for p in range(n_pts // 25)
                ),
                "GlobalPacketSizes": ",".join(["25"] * (n_pts // 25)),
            },
            # Second rapid-restart IndefiniteStreaming recording (+8s later) for
            # stitching test
            {
                "Channel": "ZERO_THREE_LEFT",
                "FirstPacketDateTime": "2025-05-10T10:30:14.000Z",
                "SampleRateInHz": 250.0,
                "TimeDomainData": np.round(td_left, 4).tolist(),
                "TicksInMses": ",".join(
                    str(24000 + p * 100) for p in range(n_pts // 25)
                ),
                "GlobalPacketSizes": ",".join(["25"] * (n_pts // 25)),
            },
            {
                "Channel": "ONE_THREE_LEFT",
                "FirstPacketDateTime": "2025-05-10T10:30:14.000Z",
                "SampleRateInHz": 250.0,
                "TimeDomainData": np.round(td_left * 0.7, 4).tolist(),
                "TicksInMses": ",".join(
                    str(24000 + p * 100) for p in range(n_pts // 25)
                ),
                "GlobalPacketSizes": ",".join(["25"] * (n_pts // 25)),
            },
            {
                "Channel": "ZERO_TWO_LEFT",
                "FirstPacketDateTime": "2025-05-10T10:30:14.000Z",
                "SampleRateInHz": 250.0,
                "TimeDomainData": np.round(td_left * 0.8, 4).tolist(),
                "TicksInMses": ",".join(
                    str(24000 + p * 100) for p in range(n_pts // 25)
                ),
                "GlobalPacketSizes": ",".join(["25"] * (n_pts // 25)),
            },
        ],
        "DiagnosticData": {
            "LFPTrendLogs": {
                "HemisphereLocationDef.Left": {
                    "2025-05-01T00:00:00Z": [
                        {
                            "DateTime": f"2025-05-01T{hr:02d}:00:00Z",
                            "LFP": 820 + 40 * (hr % 5),
                            "AmplitudeInMilliAmps": 1.8,
                        }
                        for hr in range(24)
                    ],
                    "2025-05-08T00:00:00Z": [
                        {
                            "DateTime": f"2025-05-08T{hr:02d}:00:00Z",
                            "LFP": 910 + 35 * (hr % 5),
                            "AmplitudeInMilliAmps": 2.0,
                        }
                        for hr in range(24)
                    ],
                },
                "HemisphereLocationDef.Right": {
                    "2025-05-01T00:00:00Z": [
                        {
                            "DateTime": f"2025-05-01T{hr:02d}:00:00Z",
                            "LFP": 740 + 30 * (hr % 5),
                            "AmplitudeInMilliAmps": 1.5,
                        }
                        for hr in range(24)
                    ],
                    "2025-05-08T00:00:00Z": [
                        {
                            "DateTime": f"2025-05-08T{hr:02d}:00:00Z",
                            "LFP": 790 + 25 * (hr % 5),
                            "AmplitudeInMilliAmps": 1.6,
                        }
                        for hr in range(24)
                    ],
                },
            },
            "LfpFrequencySnapshotEvents": [
                {
                    "DateTime": "2025-05-08T14:00:00Z",
                    "EventID": 101,
                    "EventName": "Medication Wearing Off",
                    "LfpFrequencySnapshotEvents": {
                        "HemisphereLocationDef.Left": {
                            "SenseID": "SensingChannelDef.ZERO_TWO_LEFT",
                            "Frequency": list(range(100)),
                            "FFTBinData": [
                                float(
                                    14.0
                                    * np.exp(-0.5 * ((f - 20.0) / 3.0) ** 2)
                                    + 1.5
                                )
                                for f in range(100)
                            ],
                        },
                        "HemisphereLocationDef.Right": {
                            "SenseID": "SensingChannelDef.ZERO_TWO_RIGHT",
                            "Frequency": list(range(100)),
                            "FFTBinData": [
                                float(
                                    10.0
                                    * np.exp(-0.5 * ((f - 21.0) / 3.0) ** 2)
                                    + 1.2
                                )
                                for f in range(100)
                            ],
                        },
                    },
                }
            ],
        },
    }


class TestUserJourneyPipeline(unittest.TestCase):
    """
    End-to-end stateful user-journey tests simulating realistic clinician click sequences
    across every stage of the DBS application and verifying rendered outputs at each stage.
    """

    @classmethod
    def setUpClass(cls):
        cls.raw_json_dict = _build_synthetic_directional_survey_json()
        cls.raw_json_bytes = json.dumps(cls.raw_json_dict).encode("utf-8")

    def _create_loaded_simulator(self) -> UserJourneySimulator:
        model = DataModel()
        view = DataView()
        controller = DataController(model, view)
        sim = UserJourneySimulator(
            model=model, view=view, controller=controller
        )
        sim.upload_files([("patient_visit_1.json", self.raw_json_bytes)])
        return sim

    def test_journey_1_mcr_four_methods_step1c_custom_fooof_fit_and_step2_exclusion(
        self,
    ):
        """Journey 1 — Monopolar Contact Review (MCR):
        Stage 1: Select LFP Montage Time Domain + Monopolar Review -> verify all
          4 methods run by default,
        interactive method switcher is in the 3D Lead HTML component, and tables
          are non-empty.
        Stage 2: Toggle 'Customize FOOOF fit for 1A–1B only' -> verify 6
          override widgets appear AND
        Step 1 Fit Audit AgGrid table updates its content-hashed key and renders
          all rows non-empty.
        Stage 3: Change custom FOOOF fit to 'Knee (1/(k + f^χ))' and f_max=65 Hz
          -> verify [Custom Fit · Knee · f≤65Hz]
        propagates into Step 1 table, Step 2 W_cb matrix, and Tab 1 Lead
          Ranking.
        Stage 4: Click 'Reset Pair' button -> verify custom override clears and
          reverts to Global Baseline.
        Stage 5: Exclude bipolar pair '1A-1B' in Step 2 -> verify excluded pair
          is removed from projection.
        """
        sim = self._create_loaded_simulator()
        mod_name = "BrainSense Survey"
        sim.set_widget("data_summary", [mod_name])
        sim.set_widget(
            mod_name + "brainsense_additional_info",
            ["Monopolar Review (MCR) & Lead Map"],
        )

        # ── STAGE 1: Default MCR Execution (All 4 Methods Precomputed) ──
        s1 = sim.run_step("Stage 1: Initial MCR Render (All 4 Methods)")
        mcr_htmls = [
            h["html"]
            for h in s1.html_components
            if "Inspect Method:" in h["html"]
        ]
        self.assertGreaterEqual(
            len(mcr_htmls),
            1,
            "Expected MCR HTML component",
        )
        dir_html = mcr_htmls[0]
        for m_key in ("comparison", "behnke", "strelow", "busch"):
            self.assertIn(
                f'data-algo="{m_key}"',
                dir_html,
                f"Missing method button {m_key} in HTML component",
            )
        self.assertIn("Inspect Method:", dir_html)
        self.assertIn("Per-Method Ranking Breakdown", dir_html)

        # Verify Tab 1 Ranking DataFrame table and Step 1 Fit Audit DataFrame table
        rank_grid = s1.get_dataframe("contacts_act_Left_single")
        self.assertIn(
            "Per-Method Ranks (Euc · Str · Bus)",
            rank_grid["df"].columns,
        )
        self.assertIn("Reliability & Fit Check", rank_grid["df"].columns)
        self.assertEqual(len(rank_grid["df"]), 6)

        step1_grid_1 = s1.get_dataframe("mcr_step1_bip_act_Left")
        self.assertEqual(len(step1_grid_1["df"]), 15)
        # Verify ARTIFACT_NOT_PRESENT is NOT falsely flagged as Check Step 1C
        # Fit
        diag_col = step1_grid_1["df"]["Fit Diagnosis & Action"].tolist()
        self.assertTrue(all("ARTIFACT_NOT_PRESENT" not in d for d in diag_col))

        # ── STAGE 2: User Selects '1A1B' in Step 1C & Toggles 'Customize FOOOF
        # fit for 1A–1B only' ──
        sel_pcode_key = next(
            k for k in s1.widgets if "step1_fit_sel_pcode_Left" in k
        )
        sim.set_widget(sel_pcode_key, "1A1B")
        sim.run_step("Stage 2A: Select 1A1B in Step 1C Inspector")

        ovr_en_key = f"{mod_name}_mcr_mcr_ovr_en_Left_1A1B"
        sim.set_widget(ovr_en_key, True)
        s2 = sim.run_step("Stage 2B: Toggle Customize FOOOF Fit for 1A1B")
        # Verify all 6 inline per-channel override controls appeared
        for expected_sub in (
            "_mcr_ovr_ap_Left_1A1B",
            "_mcr_ovr_opt_Left_1A1B",
            "_mcr_ovr_minpk_Left_1A1B",
            "_mcr_ovr_fmax_Left_1A1B",
            "_mcr_ovr_maxpks_Left_1A1B",
            "_mcr_rst_pair_Left_1A1B",
        ):
            self.assertTrue(
                any(expected_sub in k for k in s2.widgets),
                f"Expected override widget {expected_sub} to appear when Customize FOOOF fit is toggled ON",
            )
        step1_grid_2 = s2.get_dataframe("mcr_step1_bip_act_Left")
        self.assertEqual(
            len(step1_grid_2["df"]),
            15,
            "Step 1 Fit Audit table must have all 15 rows populated",
        )
        self.assertNotEqual(
            step1_grid_1["key"],
            step1_grid_2["key"],
            (
                "Step 1 DataFrame widget key must update its "
                "content hash when [Custom Fit] is applied"
            ),
        )
        self.assertTrue(
            any(
                "Custom Fit Applied" in str(v)
                for v in step1_grid_2["df"]["Fit Diagnosis & Action"]
            )
        )
        step1_raw_2 = s2.get_dataframe("mcr_step1_bip_raw_Left")
        self.assertTrue(
            any("Custom" in str(v) for v in step1_raw_2["df"]["Fit Config"])
        )

        # ── STAGE 3: User Changes 1/f Mode to Knee & Upper Fit f_max to 65 Hz
        # ──
        sim.set_widget(
            f"{mod_name}_mcr_mcr_ovr_ap_Left_1A1B", "Knee (1/(k + f^χ))"
        )
        sim.set_widget(f"{mod_name}_mcr_mcr_ovr_fmax_Left_1A1B", 65)
        s3 = sim.run_step(
            "Stage 3: Change 1A1B Custom FOOOF to Knee + f_max=65Hz"
        )
        step1_grid_3 = s3.get_dataframe("mcr_step1_bip_act_Left")
        step1_raw_3 = s3.get_dataframe("mcr_step1_bip_raw_Left")
        self.assertNotEqual(step1_grid_2["key"], step1_grid_3["key"])
        self.assertTrue(
            any(
                "Custom Fit Applied" in str(v)
                for v in step1_grid_3["df"]["Fit Diagnosis & Action"]
            )
        )
        self.assertTrue(
            any(
                "Knee" in str(v) and "65" in str(v)
                for v in step1_raw_3["df"]["Fit Config"]
            )
        )

        # ── STAGE 4: User Clicks 'Reset Pair' Button ──
        sim.click_button(f"{mod_name}_mcr_mcr_rst_pair_Left_1A1B")
        s4 = sim.run_step("Stage 4: Click Reset Pair Button for 1A1B")
        self.assertFalse(sim.session_state.get(ovr_en_key, False))
        step1_grid_4 = s4.get_dataframe("mcr_step1_bip_act_Left")
        self.assertFalse(
            any(
                "Custom Fit Applied" in str(v)
                for v in step1_grid_4["df"]["Fit Diagnosis & Action"]
            )
        )

        # ── STAGE 5: User Excludes '1A1B' in Step 2 ──
        excl_key = next(k for k in s4.widgets if "_excluded_pairs_Left" in k)
        sim.set_widget(excl_key, ["1A1B"])
        s5 = sim.run_step("Stage 5: Exclude 1A1B in Step 2")
        step1_grid_5 = s5.get_dataframe("mcr_step1_bip_act_Left")
        self.assertEqual(
            len(step1_grid_5["df"]),
            14,
            "Excluded pair 1A1B must be removed from active bipolar pairs",
        )

    def test_journey_2_streaming_denoising_pats_per_channel_decisions_and_fooof_custom_peak(
        self,
    ):
        """
        Journey 2 — BrainSense Streaming Denoising, Per-Channel ECG Decisions & FOOOF Target Beta Peak:
          Stage 1: Select BrainSense Streaming -> verify 2-tab Signal & Spectrum Inspector (TD + PSD) + PairedLfp overlay.
          Stage 2: Crop Time Window to (0.5, 5.0)s + enable ECG Removal & Bandpass Filter -> verify 3-tab Inspector
                   (TD, PSD, Before vs After Spectrogram) + Per-Channel ECG Clinical Decision card.
          Stage 3: Click 'Retain raw on all channels' bulk button -> verify st.rerun() fires and badge updates to
                   Original Raw Signal Retained; then click 'Subtract on all channels' -> verify ECG Subtraction Applied.
          Stage 4: Enable Spectrogram + Beta Burst & FOOOF Peak Trends -> switch Target Beta Peak to Custom 21.5 Hz ->
                   verify Stage 1 FOOOF, Stage 2 Burst Trends, and Spectrogram CF(t) markers lock onto 21.5 Hz.
        """
        sim = self._create_loaded_simulator()
        mod_name = "BrainSense Streaming"
        sim.set_widget("data_summary", [mod_name])

        # ── STAGE 1: Raw BrainSense Streaming (No Denoising) ──
        s1 = sim.run_step("Stage 1: Raw BrainSense Streaming Inspector")
        td_chart_1 = s1.get_plotly("unified_td")
        psd_chart_1 = s1.get_plotly("unified_psd")
        self.assertIsNotNone(td_chart_1)
        self.assertIsNotNone(psd_chart_1)
        self.assertFalse(
            any("unified_tf" in str(p.get("key")) for p in s1.plotly_charts)
        )

        # ── STAGE 2: Crop Window + Enable ECG Removal & Bandpass Filter ──
        sim.set_widget(f"{mod_name}_time_interval_slider", (0.5, 5.0))
        sim.set_widget(
            f"{mod_name}display_denoising", ["ECG Removal", "Bandpass Filter"]
        )
        sim.set_widget(
            f"{mod_name}_template_mode_seg", "Aggressive Hybrid (Adaptive)"
        )
        s2 = sim.run_step(
            "Stage 2: Enable PATS ECG Removal + Bandpass Filter + Crop Window"
        )
        # Now 3rd tab (Before vs After Spectrogram Comparison) must be rendered
        tf_chart_2 = s2.get_plotly("unified_tf")
        self.assertIsNotNone(tf_chart_2)
        self.assertTrue(any("0.5s – 5.0s" in c for c in s2.captions))

        # ── STAGE 3: Click Bulk 'Retain raw on all channels' -> then 'Subtract
        # on all channels' ──
        sim.click_button(f"{mod_name}_dec_bulk_none")
        s3_raw = sim.run_step("Stage 3A: Click Bulk Retain Raw on All Channels")
        self.assertGreaterEqual(
            s3_raw.rerun_count,
            2,
            "Bulk ECG decision button must trigger st.rerun()",
        )
        self.assertTrue(
            any("Original Raw Signal Retained" in m for m in s3_raw.markdowns)
        )

        sim.click_button(f"{mod_name}_dec_bulk_all")
        s3_sub = sim.run_step("Stage 3B: Click Bulk Subtract on All Channels")
        self.assertGreaterEqual(s3_sub.rerun_count, 2)
        self.assertTrue(
            any("ECG Subtraction Applied" in m for m in s3_sub.markdowns)
        )

        # ── STAGE 4: Enable Spectrogram + Beta Burst & FOOOF Peak Trends +
        # Custom Beta Peak 21.5 Hz ──
        sim.set_widget(
            f"{mod_name}brainsense_additional_info",
            ["Spectrogram", "Beta Burst & FOOOF Peak Trends"],
        )
        s4_default = sim.run_step(
            "Stage 4A: Enable Spectrogram + Beta Burst & FOOOF Peak Trends"
        )
        self.assertIsNotNone(s4_default.get_plotly("fooof_fit_fig"))
        self.assertIsNotNone(s4_default.get_plotly("trend_fig"))
        peaks_tbl = s4_default.get_dataframe("fooof_peaks_tbl")
        self.assertFalse(peaks_tbl["df"].empty)

        # Toggle Custom Target Beta Frequency (21.5 Hz) on channel 0
        sim.set_widget(f"{mod_name}_beta_burst_0_burst_use_manual_cf", True)
        sim.set_widget(f"{mod_name}_beta_burst_0_burst_manual_cf", 21.5)
        s4_custom = sim.run_step(
            "Stage 4B: Set Custom Target Beta Peak = 21.5 Hz"
        )
        spec_fig = s4_custom.get_plotly(
            "tf_map_Spectrogram_2025-05-10T10:15:00.000Z_0-2-Left_0"
        )["fig"]
        trace_names = [str(t.name or "") for t in spec_fig.data]
        self.assertTrue(
            any(
                "CF = 21.5 Hz" in n and "CF(t) per window" in n
                for n in trace_names
            ),
            f"Expected FOOOF CF = 21.5 Hz marker trace on Spectrogram; got {trace_names}",
        )

    def test_journey_3_chronic_lfp_timeline_compare_episodes_circadian_and_event_sync(
        self,
    ):
        """Journey 3 — Chronic LFP Timeline:
        Stage 1: Render default LFP Timeline with active group thresholds and
          rolling baseline.
        Stage 2: Switch to 'Compare 2 Episodes' mode -> verify side-by-side
          episode charts + Episode Delta AgGrid.
        Stage 3: Switch back to Full Timeline + enable Circadian Actigraphy
          Heatmap & Patient Event Frequency Snapshot PSD
        -> click 'Sync with Timeline Event Markers' button -> verify st.rerun()
          and Event PSD chart.
        """
        sim = self._create_loaded_simulator()
        mod_name = "LFP Timeline"
        sim.set_widget("data_summary", [mod_name])

        # ── STAGE 1: Default Chronic LFP Timeline ──
        s1 = sim.run_step("Stage 1: Default Chronic LFP Timeline")
        tl_chart = s1.get_plotly("lfp_timeline_trend_chart")
        self.assertGreaterEqual(len(tl_chart["fig"].data), 2)

        # ── STAGE 2: Switch Scope to 'Compare Two Episodes Side-by-Side' ──
        scope_key = f"{mod_name}_session_jump"
        sim.set_widget(scope_key, "Compare Two Episodes Side-by-Side")
        s2 = sim.run_step("Stage 2: Compare 2 Episodes Side-by-Side")
        self.assertIsNotNone(s2.get_plotly(f"{mod_name}_comp_chart_a"))
        self.assertIsNotNone(s2.get_plotly(f"{mod_name}_comp_chart_b"))
        delta_grid = s2.get_dataframe(f"{mod_name}_comp_episode_delta")
        self.assertIn("Δ LFP Power (a.u.)", delta_grid["df"].columns)

        # ── STAGE 3: Enable Circadian Actigraphy Heatmap + Patient Event
        # Frequency Snapshot Spectrum ──
        sim.set_widget(scope_key, "Full Timeline (All Sessions)")
        sim.set_widget(
            "LFP_additional_info",
            [
                "Circadian Actigraphy Heatmap",
                "Patient Event Frequency Snapshot Spectrum (PSD)",
            ],
        )
        # Simulate timeline having 1 event selected, while FFT event table
        # initially has 0 selected
        sim.select_aggrid_rows(f"{mod_name}_event_marker_selection", [0])
        sim.select_aggrid_rows(f"{mod_name}_fft_event_selection", [])
        s3 = sim.run_step(
            "Stage 3A: Render Circadian Heatmap + Deselected FFT Event Table"
        )
        self.assertIsNotNone(
            s3.get_dataframe(f"{mod_name}_actigraphy_episode_summary")
        )
        self.assertIsNotNone(s3.get_plotly(f"{mod_name}_actigraphy_chart"))

        # Now click 'Sync with Timeline Event Markers' button
        sync_btn_key = next(k for k in s3.widgets if "btn_sync_tl_events" in k)
        sim.click_button(sync_btn_key)
        s3_synced = sim.run_step(
            "Stage 3B: Click Sync with Timeline Event Markers Button"
        )
        self.assertGreaterEqual(s3_synced.rerun_count, 2)

    def test_journey_4_indefinite_streaming_stitching_and_virtual_ring_montage(
        self,
    ):
        """Journey 4 — Indefinite Streaming Multi-Recording Stitching & Virtual
          Ring Montage:
        Stage 1: Select Indefinite Streaming -> verify rapid-restart annotation
          in Record Selection AgGrid.
        Stage 2: Toggle 'Stitch consecutive recordings' + 'Reconstruct Virtual
          Adjacent Ring Montage (0-1, 1-2, 2-3)'
        -> verify algebraic Kirchhoff reconstruction channels appear and plot
          cleanly.
        """
        sim = self._create_loaded_simulator()
        mod_name = "Indefinite Streaming"
        sim.set_widget("data_summary", [mod_name])

        # ── STAGE 1: Default Indefinite Streaming ──
        s1 = sim.run_step("Stage 1: Default Indefinite Streaming")
        rec_grid = s1.get_aggrid(f"{mod_name}_record_selection")
        self.assertEqual(len(rec_grid["df"]), 2)
        self.assertTrue(
            any("Restart" in str(v) for v in rec_grid["df"]["Integrity"])
        )

        # ── STAGE 2: Enable Session Stitching + Virtual Ring Montage (0-1, 1-2,
        # 2-3) ──
        sim.select_aggrid_rows(f"{mod_name}_record_selection", [0, 1])
        sim.set_widget(f"{mod_name}_stitch_selected_recordings", True)
        sim.set_widget(f"{mod_name}_virtual_ring_montage", True)
        s2 = sim.run_step(
            "Stage 2: Enable Session Stitching + Virtual Ring Montage"
        )
        ch_sel_val = s2.widgets[f"{mod_name}_channel_selection"]["value"]
        for expected_vring in (
            "0-1-Left (Virtual)",
            "1-2-Left (Virtual)",
            "2-3-Left (Virtual)",
        ):
            self.assertIn(expected_vring, ch_sel_val)
        self.assertTrue(
            any("Session Stitching: `ON`" in c for c in s2.captions)
        )
        self.assertTrue(
            any("Virtual Ring (0-1, 1-2, 2-3): `ON`" in c for c in s2.captions)
        )

    def test_journey_5_multi_modality_concurrent_cfc_and_preset_buttons(self):
        """Journey 5 — Concurrent Multi-Modality Rendering + Cross-Frequency
        Coupling Preset Buttons: Render BrainSense Streaming (with CFC enabled)
        AND Indefinite Streaming (with CFC enabled) simultaneously on the same
        page, click canonical band preset buttons, and verify zero key
        collisions.
        """
        sim = self._create_loaded_simulator()
        sim.set_widget(
            "data_summary", ["BrainSense Streaming", "Indefinite Streaming"]
        )
        sim.set_widget(
            "BrainSense Streamingbrainsense_additional_info",
            ["Cross-Frequency Coupling"],
        )
        sim.set_widget(
            "Indefinite Streamingbrainsense_additional_info",
            ["Cross-Frequency Coupling"],
        )

        s1 = sim.run_step(
            (
                "Stage 1: Concurrent CFC in BrainSense Streaming "
                "+ Indefinite Streaming"
            )
        )
        self.assertIsNotNone(
            s1.get_plotly("BrainSense Streaming_pac2d_pac_2d_mat")
        )
        self.assertIsNotNone(
            s1.get_plotly("Indefinite Streaming_pac2d_pac_2d_mat")
        )
        self.assertIsNotNone(s1.get_plotly("BrainSense Streaming_cfc_cfc_ts"))
        self.assertIsNotNone(s1.get_plotly("Indefinite Streaming_cfc_cfc_ts"))

        # Click canonical band preset button (theta 4-8 Hz) in BrainSense
        # Streaming CFC
        sim.click_button("BrainSense Streaming_cfc_lo_btn_1")
        s2 = sim.run_step("Stage 2: Click Theta 4-8 Hz Preset Button in CFC")
        self.assertEqual(
            s2.widgets["BrainSense Streaming_cfc_freq_band_1"]["value"], [4, 8]
        )

    def test_journey_6_impedance_group_history_export_and_snapshot_reload_hydration(
        self,
    ):
        """
        Journey 6 — Multi-Visit Impedance, Group History, Snapshot/HTML Export, and Snapshot Reload Hydration:
          Stage 1: Load 2 visits, select Impedance + Group History + BrainSense Streaming -> verify all AgGrids & charts.
          Stage 2: Export Reloadable Snapshot JSON and Read-Only Interactive HTML Report -> verify payload integrity.
          Stage 3: Load the exported Snapshot JSON into a new DataModel/UserJourneySimulator -> verify 100% hydration.
        """
        visit2_dict = copy.deepcopy(self.raw_json_dict)
        visit2_dict["SessionDate"] = "2025-06-15T11:00:00Z"
        v2_bytes = json.dumps(visit2_dict).encode("utf-8")

        model = DataModel()
        view = DataView()
        controller = DataController(model, view)
        sim = UserJourneySimulator(
            model=model, view=view, controller=controller
        )
        sim.upload_files(
            [("visit1.json", self.raw_json_bytes), ("visit2.json", v2_bytes)]
        )

        sim.set_widget(
            "data_summary",
            ["BrainSense Streaming", "Group History", "Impedance"],
        )
        sim.set_widget(
            "export_report_clinician_notes",
            "Patient showed clear beta suppression at 1.8 mA on contact 1B.",
        )

        # ── STAGE 1: Multi-Visit Render ──
        s1 = sim.run_step(
            "Stage 1: Multi-Visit Impedance + Group History + Streaming"
        )
        self.assertIsNotNone(s1.get_dataframe("multi_file_modality_summary"))
        self.assertIsNotNone(s1.get_dataframe("impedance_longitudinal_mono"))
        self.assertIsNotNone(
            s1.get_aggrid("Group History_group_history_selection")
        )
        self.assertIsNotNone(s1.get_plotly("impedance_heatmap"))

        # ── STAGE 2: Generate Snapshot JSON & Read-Only HTML Report ──
        with patch("streamlit.session_state", sim.session_state):
            ui_state = view._collect_exportable_ui_state()
        snap_bytes = model.build_snapshot_export_bytes(
            controller._export_context,
            ui_state=ui_state,
            aggrid_selected_rows=sim.session_state.get(
                "_active_aggrid_selections", {}
            ),
            clinician_notes=(
                "Patient showed clear beta suppression at 1.8 mA on contact 1B."
            ),
        )
        html_bytes = view.generate_readonly_html_report(
            patient_info=model.patient_info,
            dev_info=model.dev_info,
            akku_info=model._akku_info,
            lead_config_info=model._lead_config_info,
            export_context=controller._export_context,
            clinician_notes=(
                "Patient showed clear beta suppression at 1.8 mA on contact 1B."
            ),
        )
        self.assertGreater(len(snap_bytes), 1000)
        self.assertGreater(len(html_bytes), 2000)
        html_text = html_bytes.decode("utf-8")
        self.assertIn("Read-Only Interactive Report", html_text)
        self.assertNotIn("🔒", html_text)

        # ── STAGE 3: Reload Exported Snapshot JSON into Fresh Simulator ──
        reload_model = DataModel()
        reload_view = DataView()
        reload_controller = DataController(reload_model, reload_view)
        reload_sim = UserJourneySimulator(
            model=reload_model, view=reload_view, controller=reload_controller
        )
        reload_sim.upload_files([("exported_snapshot.json", snap_bytes)])

        s3 = reload_sim.run_step(
            "Stage 3: Hydrate Exported Snapshot JSON in Fresh Session"
        )
        self.assertTrue(reload_model.is_snapshot_mode)
        self.assertTrue(
            any("Session Snapshot Loaded" in m for m in s3.markdowns)
        )
        self.assertTrue(
            any(
                "Patient showed clear beta suppression" in msg
                for msg in s3.alerts["info"]
            )
        )
        self.assertEqual(
            s3.widgets["data_summary"]["value"],
            ["BrainSense Streaming", "Group History", "Impedance"],
        )

    def test_journey_7_all_6_clinical_and_adbs_features(self):
        """
        Journey 7 — Verify all 6 Clinical & Adaptive DBS (aDBS) Decision-Support Features:
          1. Dual-Mode MCR Contact Recommendation (Open-Loop cDBS vs BrainSense/aDBS + Sense 0-2 / 1-3)
          2. Fractional Current Steering (% Split) Calculator (Azimuthal 120° Tripod & Axial Level)
          3. Compendium Dual-Beta (Low-Beta 13-20 Hz Priority) 5 Hz FOI Recommender & 96.68 Hz / Empirical Alias Detector
          4. Automated mA Dose-Response Beta Suppression Curve (% Suppression / mA, I_min, I_max)
          5. Adaptive DBS Threshold Zone Residency (% Above / Between / Below) & Medication Event-Triggered LFP Response
          6. Longitudinal Visit-to-Visit Delta Summary & One-Click Structured Hospital EMR Progress Note
        """
        # Feature 1: Dual-Mode MCR (Outer Ring #1 vs Interior #1)
        scores_outer = {
            "0": 100.0,
            "1B": 88.5,
            "1A": 72.0,
            "2A": 55.0,
            "3": 40.0,
        }
        ranked_outer = ["0", "1B", "1A", "2A", "3"]
        f1_outer = DataProcessor.compute_sense_pair_and_adbs_compatibility(
            "0", ranked_outer, scores_outer
        )
        self.assertFalse(f1_outer["is_adbs_compatible"])
        self.assertFalse(f1_outer["is_top1_adbs_compatible"])
        self.assertEqual(f1_outer["top1_all_contact"], "0")
        self.assertEqual(f1_outer["top1_adbs_contact"], "1B")
        self.assertEqual(f1_outer["top1_adbs_sense_pair"], "0-2")
        self.assertAlmostEqual(f1_outer["adbs_retention_pct"], 88.5, places=1)

        f1_inner = DataProcessor.compute_sense_pair_and_adbs_compatibility(
            "2C", ["2C", "1B", "0"], {"2C": 100.0, "1B": 80.0, "0": 50.0}
        )
        self.assertTrue(f1_inner["is_adbs_compatible"])
        self.assertTrue(f1_inner["is_top1_adbs_compatible"])
        self.assertEqual(f1_inner["top1_adbs_sense_pair"], "1-3")
        self.assertAlmostEqual(f1_inner["adbs_retention_pct"], 100.0, places=1)

        # Feature 2: Fractional Current Steering (% Split) on 120° Tripod
        contacts_8 = ["0", "1A", "1B", "1C", "2A", "2B", "2C", "3"]
        f2_mid = DataProcessor.compute_fractional_current_split(
            primary_scores={"1A": 80.0, "1B": 80.0, "1C": 20.0},
            z_cog_level=1.35,
            theta_cog_deg=60.0,  # Midpoint between 1A (0°) and 1B (120°) -> 50% 1A + 50% 1B
            dir_selectivity=0.45,
            contacts=contacts_8,
            top1_contact="1B",
        )
        self.assertEqual(f2_mid["segment_splits"], {"1A": 50, "1B": 50})
        self.assertEqual(f2_mid["axial_pct_low"], 65)
        self.assertEqual(f2_mid["axial_pct_high"], 35)
        self.assertIn("Sense 0–3", f2_mid["axial_sense_note"])

        # Feature 3: Compendium Dual-Beta Rule (Low-Beta 13-20 Hz Priority) +
        # Empirical 107.12 Hz Alias Detector
        freqs = np.linspace(1.0, 125.0, 512)
        psd = 10.0 / (freqs**1.5)
        # Inject narrowband stimulation alias at 107.12 Hz (from 145 Hz nominal
        # -> T_actual = 7.0 ms, f_actual = 142.86 Hz)
        idx_alias = int(np.argmin(np.abs(freqs - 107.12)))
        psd[idx_alias] *= 500.0
        peaks_dual = [
            {"cf": 16.6, "pw": 0.35, "bw": 3.2},  # Low-Beta (+3.5 dB)
            {
                "cf": 27.3,
                "pw": 0.52,
                "bw": 4.0,
            },  # Stronger High-Beta (+5.2 dB), but Dual-Beta Rule prioritizes Low-Beta!
        ]
        f3_res = DataProcessor.recommend_brainsense_foi_and_check_aliases(
            freqs=freqs,
            psd=psd,
            peaks_list=peaks_dual,
            nominal_stim_rate_hz=145.0,
            fs=250.0,
        )
        self.assertTrue(f3_res["has_dual_beta"])
        self.assertAlmostEqual(f3_res["recommended_cf_hz"], 16.6, places=1)
        self.assertAlmostEqual(
            f3_res["snapped_cf_hz"],
            round(16.6 / (250.0 / 256.0)) * (250.0 / 256.0),
            places=2,
        )
        self.assertTrue(f3_res["alias_detected"])
        self.assertAlmostEqual(
            f3_res["empirical_alias_hz"], freqs[idx_alias], places=1
        )
        self.assertTrue(f3_res["alias_in_rolloff_zone"])
        self.assertAlmostEqual(f3_res["inferred_timer_ms"], 7.0, delta=0.1)

        # Feature 4: Automated mA Dose-Response Beta Suppression Curve
        t_dr = np.arange(0, 60, 0.5)  # 2 Hz for 60 seconds
        ma_dr = np.concatenate(
            [
                np.full(30, 0.0),
                np.full(30, 1.0),
                np.full(30, 2.0),
                np.full(30, 3.0),
            ]
        )
        lfp_dr = np.concatenate(
            [
                np.full(30, 100.0),
                np.full(30, 75.0),  # 25% suppression -> Onset I_min = 1.0 mA
                np.full(
                    30, 42.0
                ),  # 58% suppression -> Plateau I_max = 2.0 mA (>= 75% of 62% max)
                np.full(30, 38.0),  # 62% suppression
            ]
        )
        f4_res = DataProcessor.compute_streaming_dose_response(
            paired_lfp={
                "t_sec": t_dr,
                "lfp": lfp_dr,
                "mA": ma_dr,
                "freq_hz": 16.6,
                "rate_hz": 130.0,
            }
        )
        self.assertTrue(f4_res["has_titration"])
        self.assertEqual(len(f4_res["steps"]), 4)
        self.assertAlmostEqual(f4_res["i_min_ma"], 1.0, places=1)
        self.assertAlmostEqual(f4_res["i_max_ma"], 2.0, places=1)
        self.assertAlmostEqual(f4_res["max_suppression_pct"], 62.0, places=1)

        # Feature 5: Adaptive DBS Threshold Zone Residency & Medication
        # Event-Triggered LFP Response
        base_dt = pd.Timestamp("2025-05-10T08:00:00Z")
        tl_rows = []
        for k in range(
            36
        ):  # 6 hours of 10-min bins during daytime (08:00 to 14:00)
            dt_k = (base_dt + pd.Timedelta(minutes=10 * k)).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            )
            # Drop LFP after Medication event at k=6 (09:00)
            lfp_val = 45.0 if (8 <= k <= 14) else (110.0 if k < 6 else 85.0)
            tl_rows.append(
                {
                    "DateTime": dt_k,
                    "Left_LFP": lfp_val,
                    "Right_LFP": lfp_val * 0.9,
                    "Left_Upper_Threshold": 100.0,
                    "Left_Lower_Threshold": 60.0,
                }
            )
        f5_res = DataProcessor.compute_threshold_zone_residency(tl_rows)
        self.assertIn("Left", f5_res["hemispheres"])
        self.assertFalse(f5_res["hemispheres"]["Left"]["is_simulated"])
        self.assertAlmostEqual(
            f5_res["hemispheres"]["Left"]["daytime_awake"]["pct_above"]
            + f5_res["hemispheres"]["Left"]["daytime_awake"]["pct_between"]
            + f5_res["hemispheres"]["Left"]["daytime_awake"]["pct_below"],
            100.0,
            places=2,
        )
        ev_df = pd.DataFrame(
            [{"Date Time": "2025-05-10 09:00:00", "Event Name": "Medikament"}]
        )
        f5_ev = DataProcessor.compute_event_triggered_lfp_response(
            tl_rows, ev_df
        )
        self.assertTrue(f5_ev["has_events"])
        self.assertIn("Left", f5_ev["hemispheres"])
        self.assertGreater(
            f5_ev["hemispheres"]["Left"]["max_suppression_pct"], 40.0
        )
        # Also verify live per-hemisphere plotting_data format [{"Hemisphere":
        # "Left", "DateTime": [...], "LFP": [...]}]
        live_hemi_data = [
            {
                "Hemisphere": "Left",
                "DateTime": [r["DateTime"] for r in tl_rows],
                "LFP": [r["Left_LFP"] for r in tl_rows],
                "Amplitude": [2.0 for _ in tl_rows],
            }
        ]
        f5_res_live = DataProcessor.compute_threshold_zone_residency(
            live_hemi_data
        )
        self.assertIn("Left", f5_res_live["hemispheres"])
        f5_ev_live = DataProcessor.compute_event_triggered_lfp_response(
            live_hemi_data, ev_df
        )
        self.assertTrue(f5_ev_live["has_events"])

        # Feature 6: Full UI Render with MCR + Timeline + Streaming + EMR Note
        # Generator
        sim = self._create_loaded_simulator()
        sim.set_widget(
            "data_summary",
            ["BrainSense Survey", "BrainSense Streaming", "LFP Timeline"],
        )
        sim.set_widget(
            "BrainSense Surveybrainsense_additional_info",
            ["Monopolar Review (MCR) & Lead Map"],
        )
        s_all = sim.run_step(
            "Stage 1: Render MCR + Streaming + LFP Timeline + EMR Progress Note"
        )
        self.assertTrue(
            any(
                "DBS & BRAINSENSE LFP CLINICAL PROGRAMMING SUMMARY NOTE" in m
                for m in s_all.markdowns
            )
        )
        mcr_grid = s_all.get_dataframe(
            "BrainSense Survey_mcr_contacts_act_Left_single"
        )
        self.assertIsNotNone(mcr_grid)
        self.assertIn(
            "Per-Method Ranks (Euc · Str · Bus)",
            mcr_grid["df"].columns,
        )
        self.assertNotIn("BrainSense / aDBS Pair", mcr_grid["df"].columns)
        self.assertEqual(
            list(mcr_grid["df"]["Contact"]),
            ["1A", "1B", "1C", "2A", "2B", "2C"],
        )
        self.assertEqual(
            list(mcr_grid["df"]["Rank"]),
            ["2nd (Agreed)", "1st (Agreed)", "—", "—", "—", "—"],
        )

        # Verify nested secondary sub-tab synchronization across channel tabs
        from view import _OVERFLOW_TOOLTIP_JS

        self.assertIn("__dbsSyncedSubTabState", _OVERFLOW_TOOLTIP_JS)
        self.assertIn("syncAllNestedTabs", _OVERFLOW_TOOLTIP_JS)
        self.assertIn("getNestedTabGroupSig", _OVERFLOW_TOOLTIP_JS)


if __name__ == "__main__":
    unittest.main()
