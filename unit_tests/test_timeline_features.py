"""
Unit tests for Timeline Navigation, Comparison Mode, and Circadian Analytics.
"""

import os
import sys
import unittest
from datetime import UTC, datetime, timedelta
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
)
from view import DataView, TimelineNavResult


class TestTimelineFeatures(unittest.TestCase):
    def setUp(self):
        self.view = DataView()

    def test_timeline_nav_result_dict_and_unpacking(self):
        """Test TimelineNavResult dual support for tuple unpacking and dict access."""
        res = TimelineNavResult(
            mode="single",
            x_range=("2022-01-01", "2022-01-05"),
            show_rangeslider=True,
            custom_val=42,
        )
        # Unpack as 2-tuple
        x_range, show_slider = res
        self.assertEqual(x_range, ("2022-01-01", "2022-01-05"))
        self.assertTrue(show_slider)

        # Dict access
        self.assertEqual(res["mode"], "single")
        self.assertEqual(res.get("custom_val"), 42)
        self.assertEqual(res.get("nonexistent", "default"), "default")

    def test_timeline_nav_result_compare_mode(self):
        """Test TimelineNavResult with compare mode."""
        res = TimelineNavResult(
            mode="compare",
            session_a={"index": 1, "start": "2022-01-01"},
            session_b={"index": 2, "start": "2022-02-01"},
            sync_y=True,
            x_range=None,
            show_rangeslider=False,
        )
        x_range, show_slider = res
        self.assertIsNone(x_range)
        self.assertFalse(show_slider)
        self.assertEqual(res.get("mode"), "compare")
        self.assertTrue(res.get("sync_y"))
        self.assertEqual(res["session_a"]["index"], 1)

    def test_extract_recording_sessions(self):
        """Test session extraction isolates separate epochs based on gap threshold."""
        t0 = datetime(2022, 1, 1, 10, 0)
        # Epoch 1: 10 points spaced by 10 minutes
        dts1 = [t0 + timedelta(minutes=10 * i) for i in range(10)]
        # Epoch 2: 5 points starting 3 days later
        t1 = datetime(2022, 1, 5, 10, 0)
        dts2 = [t1 + timedelta(minutes=10 * i) for i in range(5)]

        sample_data = [
            {
                "Hemisphere": "Left",
                "DateTime": dts1 + dts2,
                "LFP": [10.0] * 15,
                "Amplitude": [2.0] * 15,
            }
        ]

        sessions = self.view.extract_recording_sessions(
            sample_data, gap_threshold_hours=24.0
        )
        self.assertEqual(len(sessions), 2)
        self.assertEqual(sessions[0]["index"], 1)
        self.assertEqual(sessions[0]["points"], 10)
        self.assertEqual(sessions[1]["index"], 2)
        self.assertEqual(sessions[1]["points"], 5)

    def test_rolling_baseline_utc_handling(self):
        """Test that rolling baseline calculation handles mixed string/datetime
        with utc=True without error.
        """
        dts_raw = [
            "2022-01-01T10:00:00.000Z",
            "2022-01-01T10:10:00.000Z",
            "2022-01-01T10:20:00.000Z",
            "2022-01-01T10:30:00.000Z",
            "2022-01-01T10:40:00.000Z",
            "2022-01-01T10:50:00.000Z",
            "2022-01-01T11:00:00.000Z",
        ]
        lfps_raw = [12.0, 14.5, 13.0, 15.2, 14.0, 16.0, 13.5]
        valid_mask = [True] * 7

        valid_dts_raw = [dt for dt, m in zip(dts_raw, valid_mask) if m]
        valid_vals = [float(v) for v, m in zip(lfps_raw, valid_mask) if m]
        valid_dts = pd.to_datetime(valid_dts_raw, utc=True)

        df_roll = pd.DataFrame(
            {"val": valid_vals}, index=valid_dts
        ).sort_index()
        df_roll = df_roll[~df_roll.index.duplicated(keep="first")]
        roll_med = (
            df_roll["val"].rolling("24h", min_periods=6, center=True).median()
        )
        dt_series = pd.to_datetime(dts_raw, utc=True)
        roll_vals = roll_med.reindex(dt_series).tolist()
        self.assertEqual(len(roll_vals), len(dts_raw))
        # Check that median is calculated and non-empty
        non_nan = [v for v in roll_vals if not np.isnan(v)]
        self.assertGreater(len(non_nan), 0)

    def test_multi_file_parallel_ingest(self):
        """Test multi-file concurrent ingestion and shallow merge."""
        import json

        from model import DataModel

        doc1 = {
            "PatientInformation": {
                "Final": {
                    "PatientFirstName": "Alice",
                    "PatientLastName": "Smith",
                }
            },
            "DiagnosticData": {
                "LFPTrendLogs": {
                    "Left": {
                        "2022-01-01": [
                            {
                                "DateTime": "2022-01-01T10:00:00Z",
                                "LFP": 10.0,
                                "AmplitudeInMilliAmps": 2.0,
                            }
                        ]
                    }
                }
            },
        }
        doc2 = {
            "PatientInformation": {
                "Final": {
                    "PatientFirstName": "Alice",
                    "PatientLastName": "Smith",
                }
            },
            "DiagnosticData": {
                "LFPTrendLogs": {
                    "Left": {
                        "2022-01-02": [
                            {
                                "DateTime": "2022-01-02T10:00:00Z",
                                "LFP": 12.0,
                                "AmplitudeInMilliAmps": 2.5,
                            }
                        ]
                    }
                }
            },
        }
        b1 = json.dumps(doc1).encode("utf-8")
        b2 = json.dumps(doc2).encode("utf-8")

        model = DataModel()
        names = model.load_and_process_multi([b1, b2], ["f1.json", "f2.json"])
        self.assertEqual(len(names), 2)
        self.assertEqual(names[0], "Alice Smith")
        # Verify LFP dates merged
        left_logs = model._json_data["DiagnosticData"]["LFPTrendLogs"]["Left"]
        self.assertIn("2022-01-01", left_logs)
        self.assertIn("2022-01-02", left_logs)
        # Verify provenance tags
        self.assertEqual(
            left_logs["2022-01-01"][0]["_source_files"], ["f1.json"]
        )
        self.assertEqual(
            left_logs["2022-01-02"][0]["_source_files"], ["f2.json"]
        )

    @mock.patch("streamlit.plotly_chart")
    @mock.patch("streamlit.checkbox", return_value=False)
    @mock.patch("streamlit.selectbox")
    @mock.patch("streamlit.columns")
    @mock.patch("streamlit.caption")
    @mock.patch("streamlit.markdown")
    def test_circadian_heatmap_order_and_scope(
        self, mock_md, mock_cap, mock_cols, mock_sel, mock_cb, mock_chart
    ):
        # Mock 4 columns for controls
        mock_col = mock.MagicMock()
        mock_cols.return_value = [mock_col, mock_col, mock_col, mock_col]
        # selectbox: 1. scope, 2. res, 3. cmap, 4. contrast
        mock_sel.side_effect = [
            "All Recorded Days (Compact - Uniform Rows)",
            "10 Minutes (144 bins/day - Native)",
            "Viridis",
            "Robust 98% (Artifact Filtered)",
        ]

        # Pass Right first to verify sorting enforces Left row 1, Right row 2
        plot_data = [
            {
                "Hemisphere": "Right",
                "DateTime": [
                    "2023-12-01T10:00:00Z",
                    "2024-06-24T16:21:00Z",
                    "2024-06-25T10:00:00Z",
                ],
                "LFP": [15.0, 20.0, 18.0],
                "Amplitude": [1.5, 2.0, 2.0],
            },
            {
                "Hemisphere": "Left",
                "DateTime": [
                    "2023-12-01T10:00:00Z",
                    "2024-06-24T16:21:00Z",
                    "2024-06-25T10:00:00Z",
                ],
                "LFP": [10.0, 12.0, 11.0],
                "Amplitude": [1.0, 1.2, 1.2],
            },
        ]

        view = DataView()
        view.display_circadian_actigraphy_heatmap(plot_data, key="test_act")

        # Verify chart was rendered
        self.assertTrue(mock_chart.called)
        fig = mock_chart.call_args[0][0]

        # Verify subplot titles: Left should be row 1, Right should be row 2
        titles = [
            ann.text for ann in fig.layout.annotations if "<b>" in ann.text
        ]
        self.assertIn("<b>Left LFP Power (a.u.)</b>", titles[0])
        self.assertIn("<b>Left Stim Amplitude (mA)</b>", titles[1])
        self.assertIn("<b>Right LFP Power (a.u.)</b>", titles[2])
        self.assertIn("<b>Right Stim Amplitude (mA)</b>", titles[3])

        # Verify yaxis type is category in compact mode (preventing multi-month
        # cell stretch)
        self.assertEqual(fig.layout.yaxis.type, "category")
        self.assertEqual(fig.layout.yaxis2.type, "category")

    @mock.patch("streamlit.plotly_chart")
    def test_threshold_hovertemplate_no_truncation_and_workbench_controls(
        self, mock_chart
    ):
        from datetime import datetime

        view = DataView()

        t0 = datetime(2025, 1, 10, 8, 0, tzinfo=UTC)
        t1 = datetime(2025, 1, 10, 8, 10, tzinfo=UTC)
        plot_data = [
            {
                "Hemisphere": "Left",
                "DateTime": [t0, t1],
                "LFP": [280.0, 320.0],
                "Amplitude": [1.8, 1.8],
                "UpperLfpThresholdX": [t0, t1],
                "UpperLfpThresholdY": [312.0, 312.0],
                "LowerLfpThresholdX": [t0, t1],
                "LowerLfpThresholdY": [35.0, 35.0],
                "adaptive_stamp": [{"start": t0, "end": t1, "adaptive": True}],
            }
        ]
        view.display_lfp_trend_logs(
            plot_data,
            events=None,
            use_subplots=True,
            show_thresholds=True,
            chart_key="test_thresh_hover_chart",
        )
        self.assertTrue(mock_chart.called)
        fig = mock_chart.call_args[0][0]
        self.assertEqual(fig.layout.hoverlabel.namelength, -1)
        upper_traces = [
            t for t in fig.data if getattr(t, "name", None) == "Upper Threshold"
        ]
        lower_traces = [
            t for t in fig.data if getattr(t, "name", None) == "Lower Threshold"
        ]
        self.assertEqual(len(upper_traces), 1)
        self.assertEqual(len(lower_traces), 1)
        self.assertIn(
            "<b>Left Upper Threshold</b>: %{y:.1f} a.u.<extra></extra>",
            upper_traces[0].hovertemplate,
        )
        self.assertIn(
            "<b>Left Lower Threshold</b>: %{y:.1f} a.u.<extra></extra>",
            lower_traces[0].hovertemplate,
        )
        self.assertEqual(upper_traces[0].line.color, "#047857")
        self.assertEqual(lower_traces[0].line.color, "#0D9488")
        adbs_shapes = [
            s
            for s in fig.layout.shapes
            if getattr(s, "fillcolor", "") == "rgba(210, 227, 252, 0.52)"
        ]
        self.assertGreaterEqual(len(adbs_shapes), 2)
        left_lfp_traces = [
            t for t in fig.data if getattr(t, "name", None) == "Left - LFP"
        ]
        left_amp_traces = [
            t
            for t in fig.data
            if getattr(t, "name", None) == "Left - Amplitude"
        ]
        self.assertEqual(
            left_lfp_traces[0].line.color, "rgba(82, 109, 145, 0.44)"
        )
        self.assertEqual(left_amp_traces[0].line.color, "#1A73E8")
        self.assertGreaterEqual(fig.layout.margin.t, 135)
        self.assertIsNone(fig.layout.legend.entrywidthmode)

        # Verify white under-halo traces exist for Upper and Lower thresholds so
        # they never vanish inside dense spikes
        halo_names = [
            getattr(t, "name", "")
            for t in fig.data
            if not getattr(t, "showlegend", True)
        ]
        self.assertIn("_Left_upper_thresh_halo", halo_names)
        self.assertIn("_Left_lower_thresh_halo", halo_names)

    @mock.patch("view.AgGrid")
    def test_aggrid_sync_ticks_string_row_ids_and_returns_selected_df(
        self, mock_aggrid
    ):
        import pandas as pd
        import streamlit as st

        df_events = pd.DataFrame(
            [
                {
                    "Date Time": "2025-01-10T08:00:00Z",
                    "Event ID": 4,
                    "Event Name": "Medikament",
                    "Source File": "Synthetic_Visit_2025-01-15_long_filename.json",
                },
                {
                    "Date Time": "2025-01-10T09:00:00Z",
                    "Event ID": 5,
                    "Event Name": "Gut beweglich",
                    "Source File": "Synthetic_Visit_2025-01-15_long_filename.json",
                },
                {
                    "Date Time": "2025-01-10T10:00:00Z",
                    "Event ID": 6,
                    "Event Name": "Schlecht beweglich",
                    "Source File": "Synthetic_Visit_2025-01-15_long_filename.json",
                },
            ]
        )
        st.session_state["_snapshot_aggrid_preselect"] = {
            "LFP Timeline_fft_event_selection": [
                {
                    "Date Time": "2025-01-10T09:00:00Z",
                    "Event ID": 5,
                    "Event Name": "Gut beweglich",
                },
                {
                    "Date Time": "2025-01-10T10:00:00Z",
                    "Event ID": 6,
                    "Event Name": "Schlecht beweglich",
                },
            ]
        }
        mock_aggrid.return_value = {"selected_rows": None}

        view = DataView()
        sel_df = view.aggrid_selection(
            df_events, key="LFP Timeline_fft_event_selection"
        )

        self.assertTrue(mock_aggrid.called)
        passed_grid_opts = mock_aggrid.call_args[1]["gridOptions"]
        # AG Grid v31+ requires string row IDs ('1', '2') to match
        # ::auto_unique_id:: and visibly tick checkboxes
        self.assertEqual(
            passed_grid_opts["initialState"]["rowSelection"], ["1", "2"]
        )
        self.assertEqual(passed_grid_opts["preSelectedRows"], ["1", "2"])
        self.assertNotIn("tooltipShowMode", passed_grid_opts)
        self.assertEqual(passed_grid_opts["tooltipShowDelay"], 60)
        self.assertTrue(passed_grid_opts["tooltipInteraction"])
        col_defs_by_field = {
            c["field"]: c
            for c in passed_grid_opts["columnDefs"]
            if "field" in c
        }
        self.assertIn("Source File", col_defs_by_field)
        self.assertEqual(
            col_defs_by_field["Source File"].get("tooltipField"), "Source File"
        )
        self.assertEqual(
            col_defs_by_field["Source File"].get("headerTooltip"),
            "Originating Percept JSON file in multi-file longitudinal sessions.",
        )
        self.assertEqual(len(sel_df), 2)
        self.assertEqual(list(sel_df["Event ID"]), [5, 6])

    def test_side_by_side_episodes_sync_y_axes_and_zero_ma_mean_stim(self):
        """Verify sync_y locks LFP & Amplitude Y-axis ranges and 0.0 mA renders 0.000 in both orders."""
        import json

        from streamlit.testing.v1 import AppTest

        def _episode_compare_app():
            import json
            import streamlit as st
            from model import DataModel
            from view import DataView

            payload = {
                "SessionDate": "2025-07-01T10:00:00Z",
                "DiagnosticData": {
                    "LFPTrendLogs": {
                        "HemisphereLocationDef.Left": {
                            "2025-01-01T10:00:00Z": [
                                {
                                    "DateTime": f"2025-01-01T10:{10 * i:02d}:00Z",
                                    "LFP": 10.0 + i,
                                    "AmplitudeInMilliAmps": 0.0,
                                }
                                for i in range(6)
                            ],
                            "2025-04-01T10:00:00Z": [
                                {
                                    "DateTime": f"2025-04-01T10:{10 * i:02d}:00Z",
                                    "LFP": 1000.0 + i,
                                    "AmplitudeInMilliAmps": 3.0,
                                }
                                for i in range(6)
                            ],
                        }
                    }
                },
            }
            model = DataModel()
            model.load_and_process_data(
                json.dumps(payload).encode("utf-8"), file_name="episodes.json"
            )
            data = model.get_data("LFP Timeline")
            vw = DataView()
            sessions = vw.extract_recording_sessions(data)

            captured_dfs = {}
            orig_ro_df = vw.display_readonly_dataframe

            def _spy_df(df, *args, **kwargs):
                k = kwargs.get("key", f"df_{len(captured_dfs)}")
                captured_dfs[k] = df.copy()
                return orig_ro_df(df, *args, **kwargs)

            vw.display_readonly_dataframe = _spy_df

            # 1. Verify navigation control state propagates sync_y toggle
            st.session_state["nav_sync_probe_nav_mode"] = "Compare Two Episodes"
            st.session_state["nav_sync_probe_sync_y"] = False
            nav_unsynced = vw.display_timeline_navigation_controls(
                data, key="nav_sync_probe"
            )

            # 2. Run side-by-side comparison across sync_y=(True, False), subplots, and episode orders
            vw.display_side_by_side_episodes(
                data,
                sessions[0],
                sessions[1],
                sync_y=True,
                use_subplots=False,
                key="cmp_sync_fwd",
            )
            vw.display_side_by_side_episodes(
                data,
                sessions[0],
                sessions[1],
                sync_y=False,
                use_subplots=False,
                key="cmp_unsync_fwd",
            )
            vw.display_side_by_side_episodes(
                data,
                sessions[1],
                sessions[0],
                sync_y=True,
                use_subplots=True,
                key="cmp_sync_rev",
            )

            figs_by_key = {}
            for idx, item in enumerate(vw._captured_report_figures):
                figs_by_key[f"fig_{idx}"] = item["fig"]

            def _axis_ranges(fig):
                out = {}
                for attr in ("yaxis", "yaxis2", "yaxis3", "yaxis4"):
                    ax = getattr(fig.layout, attr, None)
                    rng = getattr(ax, "range", None) if ax is not None else None
                    out[attr] = (
                        [float(rng[0]), float(rng[1])]
                        if rng is not None and len(rng) == 2
                        else None
                    )
                return out

            st.session_state["episode_probe_result"] = json.dumps(
                {
                    "nav_sync_y": bool(nav_unsynced.get("sync_y")),
                    "sync_fwd_a": _axis_ranges(figs_by_key["fig_0"]),
                    "sync_fwd_b": _axis_ranges(figs_by_key["fig_1"]),
                    "unsync_fwd_a": _axis_ranges(figs_by_key["fig_2"]),
                    "unsync_fwd_b": _axis_ranges(figs_by_key["fig_3"]),
                    "sync_rev_a": _axis_ranges(figs_by_key["fig_4"]),
                    "sync_rev_b": _axis_ranges(figs_by_key["fig_5"]),
                    "df_fwd": captured_dfs[
                        "cmp_sync_fwd_episode_delta"
                    ].to_dict(orient="records"),
                    "df_rev": captured_dfs[
                        "cmp_sync_rev_episode_delta"
                    ].to_dict(orient="records"),
                }
            )

        at = AppTest.from_function(_episode_compare_app, default_timeout=90)
        at.run()
        self.assertEqual(
            len(at.exception),
            0,
            f"Episode comparison raised: {[str(e.value) for e in at.exception]}",
        )
        res = json.loads(at.session_state["episode_probe_result"])
        self.assertFalse(res["nav_sync_y"])

        # sync_y=True (overlay): shared non-empty LFP (yaxis) and Amplitude (yaxis2) ranges
        self.assertIsNotNone(res["sync_fwd_a"]["yaxis"])
        self.assertEqual(res["sync_fwd_a"]["yaxis"], res["sync_fwd_b"]["yaxis"])
        self.assertLessEqual(res["sync_fwd_a"]["yaxis"][0], 10.0)
        self.assertGreaterEqual(res["sync_fwd_a"]["yaxis"][1], 1005.0)
        self.assertIsNotNone(res["sync_fwd_a"]["yaxis2"])
        self.assertEqual(
            res["sync_fwd_a"]["yaxis2"], res["sync_fwd_b"]["yaxis2"]
        )
        self.assertLessEqual(res["sync_fwd_a"]["yaxis2"][0], 0.0)
        self.assertGreaterEqual(res["sync_fwd_a"]["yaxis2"][1], 3.0)

        # sync_y=False: Episode A and Episode B do NOT share synchronized ranges
        self.assertTrue(
            res["unsync_fwd_a"]["yaxis"] is None
            or res["unsync_fwd_a"]["yaxis"] != res["unsync_fwd_b"]["yaxis"]
        )
        self.assertTrue(
            res["unsync_fwd_a"]["yaxis2"] is None
            or res["unsync_fwd_a"]["yaxis2"] != res["unsync_fwd_b"]["yaxis2"]
        )

        # sync_y=True (subplots + reversed order): shared LFP & Amplitude axes
        self.assertIsNotNone(res["sync_rev_a"]["yaxis"])
        self.assertEqual(res["sync_rev_a"]["yaxis"], res["sync_rev_b"]["yaxis"])
        self.assertIsNotNone(res["sync_rev_a"]["yaxis2"])
        self.assertEqual(
            res["sync_rev_a"]["yaxis2"], res["sync_rev_b"]["yaxis2"]
        )

        # Valid 0.0 mA Episode 1 Mean Stim renders "0.000" (never "N/A") in both episode orders
        row_fwd = res["df_fwd"][0]
        row_rev = res["df_rev"][0]
        self.assertEqual(row_fwd["Ep 1 Mean Stim (mA)"], "0.000")
        self.assertEqual(row_fwd["Ep 2 Mean Stim (mA)"], "3.000")
        self.assertEqual(row_fwd["Δ Stimulation (mA)"], "+3.000")
        self.assertEqual(row_rev["Ep 1 Mean Stim (mA)"], "0.000")
        self.assertEqual(row_rev["Ep 2 Mean Stim (mA)"], "3.000")
        self.assertEqual(row_rev["Δ Stimulation (mA)"], "-3.000")


if __name__ == "__main__":
    unittest.main()
