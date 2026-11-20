"""Unit tests for diagnostics, plot style, cache/UI sync, and Impedance.

Covers all 7 deliverables:
1. Step-by-step `step_data_trail` (`dtype`/shape/NaN) + Zero-PHI
   `repro_skeleton` + `tools/reproduce_from_issue.py` synthetic JSON round-trip.
2. 2-tier `PlotStyleConfig` (`assets/plot_style_defaults.json` + external JSON
   override + live session state) + density-adaptive `2C` FOOOF marker bounds +
   idempotent `apply_plot_style_to_figure`.
3. `st.file_uploader` `DeletedFile` ghost-chip recovery & preset auto-unlock.
4. Removal of legacy `demo.json` from `DEMO_DATASET_SCOPES` UI.
5. 3-visit × 3-month demo spacing + Timeline `collapse_gaps` `rangebreaks`.
6. Clinician-readable `Packet Header Truncation (-450 samples · 1.80s)`.
7. Clinical `Impedance` Hardware Inspector & human-readable triage badges.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import plotly.graph_objects as go

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from core.config import DEMO_DATASET_SCOPES  # noqa: E402
from core.diagnostics import (  # noqa: E402
    FlightRecorder,
    build_zero_phi_crash_report,
    build_zero_phi_repro_skeleton,
    format_github_issue_markdown,
)
from core.plot_style import (  # noqa: E402
    KEY_COLORBLIND_SAFE_TOGGLE,
    OKABE_ITO_PALETTE,
    PlotStyleConfig,
    apply_plot_style_to_figure,
    get_active_plot_style,
    infer_plot_style_preset,
    load_bundled_plot_style_defaults,
    load_startup_plot_style_config,
    resolve_seeded_colorscale_index,
    set_colorblind_safe_mode,
)
from dsp.device_lead import DeviceLeadProcessor  # noqa: E402
from dsp.streaming import StreamingProcessor  # noqa: E402
from model import DataModel, DataProcessor  # noqa: E402
from tools.reproduce_from_issue import (  # noqa: E402
    extract_skeleton_from_payload,
    synthesize_percept_json_from_skeleton,
)
from view import DataView  # noqa: E402


class TestDiagnosticsAndReproducer(unittest.TestCase):
    """Verify step-by-step data tracking and Zero-PHI synthetic reproducer."""

    def test_step_data_trail_and_zero_phi_repro_roundtrip(self) -> None:
        """Verify FlightRecorder logs dtype/shape/NaN and synthesizes JSON."""
        state: dict = {}
        rec = FlightRecorder(state)
        phi_terms = ["Max", "Mustermann", "PAT-998877", "SN-112233"]

        arr = np.array([1.0, 2.5, np.nan, np.inf, -3.0], dtype=np.float64)
        rec.record_step_data(
            "BrainSenseTimeDomain.extract",
            [
                {
                    "ZERO_TWO_LEFT": {
                        "TimeDomainData": arr,
                        "SampleRateInHz": 250.0,
                        "PatientNote": "Max Mustermann",
                    }
                }
            ],
            sensitive_terms=phi_terms,
        )
        trail = rec.export_state()["step_data_trail"]
        self.assertEqual(len(trail), 1)
        snap = trail[0]["shape"]
        self.assertEqual(snap["kind"], "timedomain_records")
        self.assertEqual(snap["dtypes"], ["float64"])
        self.assertEqual(snap["samples_max"], 5)
        self.assertEqual(snap["nan_count"], 1)
        self.assertEqual(snap["inf_count"], 1)

        # Build a realistic model with PHI and generate crash report + skeleton
        raw_payload = {
            "SessionDate": "2025-04-15T09:30:00Z",
            "PatientInformation": {
                "Final": {
                    "PatientFirstName": "Max",
                    "PatientLastName": "Mustermann",
                    "PatientId": "PAT-998877",
                }
            },
            "DeviceInformation": {
                "Final": {
                    "NeurostimulatorModel": "B35300",
                    "NeurostimulatorSerialNumber": "SN-112233",
                }
            },
            "LeadConfiguration": {
                "Final": [
                    {
                        "Hemisphere": "HemisphereLocationDef.Left",
                        "Model": "LeadModelDef.LEAD_B33005",
                        "LeadLocation": "BrainLocationDef.STN",
                    }
                ]
            },
            "BrainSenseTimeDomain": [
                {
                    "Channel": "ZERO_TWO_LEFT",
                    "SampleRateInHz": 250.0,
                    "FirstPacketDateTime": "2025-04-15T09:31:00.000Z",
                    "TicksInMses": "0,200,400",
                    "GlobalPacketSizes": "50,50,50",
                    "TimeDomainData": [0.5] * 140,
                }
            ],
        }
        model = DataModel()
        model.load_and_process_data(
            json.dumps(raw_payload).encode("utf-8"), file_name="secret_Max.json"
        )
        skel = build_zero_phi_repro_skeleton(model)
        skel_str = json.dumps(skel)
        for forbidden in phi_terms:
            self.assertNotIn(forbidden, skel_str)
        self.assertEqual(skel["streams"][0]["n_samples"], 140)
        self.assertEqual(skel["streams"][0]["packet_diff"], -10)

        try:
            raise ValueError("Simulated failure for Max Mustermann PAT-998877")
        except ValueError as exc:
            report = build_zero_phi_crash_report(
                exc,
                panel="BrainSense Streaming",
                recorder=rec,
                model=model,
            )

        md_body = format_github_issue_markdown(report)
        for forbidden in phi_terms:
            self.assertNotIn(forbidden, json.dumps(report))
            self.assertNotIn(forbidden, md_body)
        self.assertIn("repro_skeleton", report)
        self.assertIn("step_data_trail", md_body)
        self.assertIn("Zero-PHI Synthetic Reproducer Skeleton", md_body)

        # Round-trip: extract skeleton from GitHub Issue Markdown -> synthesize
        parsed_skel = extract_skeleton_from_payload(md_body)
        synth_json = synthesize_percept_json_from_skeleton(parsed_skel, seed=7)
        repro_model = DataModel()
        repro_model.load_and_process_data(
            json.dumps(synth_json).encode("utf-8"),
            file_name="repro_synthetic.json",
        )
        self.assertIn("BrainSense Streaming", repro_model.data_summary)


class TestPlotStyleAndAdaptiveMarkers(unittest.TestCase):
    """Verify 2-tier PlotStyleConfig, adaptive 2C markers, and styling."""

    def test_two_tier_plot_style_and_adaptive_bounds(self) -> None:
        """Verify JSON persistence, density scaling, and idempotent Figure."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = os.path.join(tmpdir, "plot_settings.json")
            with patch.dict(
                os.environ, {"COMMONSENSE_PLOT_SETTINGS_PATH": cfg_path}
            ):
                load_bundled_plot_style_defaults.cache_clear()
                load_startup_plot_style_config.cache_clear()
                base = load_startup_plot_style_config()
                self.assertAlmostEqual(base.marker_scale, 1.0)

                custom = PlotStyleConfig(
                    marker_scale=0.80,
                    fooof_cf_marker_max_px=12.0,
                    line_width_scale=1.20,
                    font_scale=1.10,
                )
                Path(cfg_path).write_text(
                    json.dumps(custom.to_dict(), indent=2), encoding="utf-8"
                )
                load_bundled_plot_style_defaults.cache_clear()
                load_startup_plot_style_config.cache_clear()
                reloaded = load_startup_plot_style_config()
                self.assertAlmostEqual(reloaded.marker_scale, 0.80)
                self.assertAlmostEqual(reloaded.fooof_cf_marker_max_px, 12.0)

                state: dict = {"_plot_style_config": custom.to_dict()}
                active = get_active_plot_style(state)
                self.assertEqual(active.cache_token(), custom.cache_token())

        load_bundled_plot_style_defaults.cache_clear()
        load_startup_plot_style_config.cache_clear()

        # Sparse vs dense window count scaling on Plot 2C
        default_cfg = PlotStyleConfig()
        sparse_min, sparse_max, _ = default_cfg.compute_fooof_cf_marker_bounds(
            20
        )
        dense_min, dense_max, _ = default_cfg.compute_fooof_cf_marker_bounds(
            220
        )
        self.assertLess(dense_max, sparse_max)
        self.assertLessEqual(dense_max, 11.0)
        self.assertGreaterEqual(sparse_min, dense_min)

        # Verify weakref idempotency (applying twice does not double-scale)
        fig = go.Figure(
            data=[
                go.Scatter(
                    x=[1, 2, 3],
                    y=[4, 5, 6],
                    mode="lines+markers",
                    marker=dict(size=10.0),
                    line=dict(width=2.0),
                )
            ]
        )
        scale_cfg = PlotStyleConfig(marker_scale=0.5, line_width_scale=1.5)
        apply_plot_style_to_figure(fig, style=scale_cfg)
        first_size = float(fig.data[0].marker.size)
        first_width = float(fig.data[0].line.width)
        apply_plot_style_to_figure(fig, style=scale_cfg)
        self.assertAlmostEqual(float(fig.data[0].marker.size), first_size)
        self.assertAlmostEqual(float(fig.data[0].line.width), first_width)


class TestUploaderStreamingTimelineImpedance(unittest.TestCase):
    """Verify uploader sync, packet truncation wording, timeline, impedance."""

    def test_uploader_ghost_chip_recovery_rotates_generation(self) -> None:
        """Verify empty file_uploader with stale raw widget state recovers."""
        view = DataView()
        fake_state = {
            "_uploader_widget_gen": 0,
            "percept_json_file_uploader": [{"id": "ghost_deleted_file"}],
        }
        rerun_called = []
        with (
            patch("streamlit.session_state", fake_state),
            patch("streamlit.file_uploader", return_value=[]),
            patch(
                "streamlit.rerun", side_effect=lambda: rerun_called.append(True)
            ),
        ):
            res = view.get_uploaded_file()
        self.assertEqual(res, [])
        self.assertEqual(fake_state["_uploader_widget_gen"], 1)
        self.assertNotIn("percept_json_file_uploader", fake_state)
        self.assertEqual(len(rerun_called), 1)

    def test_legacy_demo_removed_from_ui_scopes(self) -> None:
        """Verify legacy demo.json is hidden from UI scopes but kept on disk."""
        self.assertNotIn(
            "Legacy Single-File Benchmark (demo.json)", DEMO_DATASET_SCOPES
        )
        self.assertTrue((APP_DIR / "demo_data" / "demo.json").is_file())

    def test_packet_header_truncation_wording(self) -> None:
        """Verify -450 sample mismatch uses clear clinical truncation wording."""
        raw_rec = {
            "Channel": "ONE_THREE_LEFT",
            "SampleRateInHz": 250.0,
            "TicksInMses": "0,1000,2000,3000",
            "GlobalPacketSizes": "250,250,250,250",
            "TimeDomainData": [0.1] * 550,
        }
        rep = StreamingProcessor.audit_timedomain_record_integrity(raw_rec)
        badge = rep["status_badge"]
        self.assertNotIn("Sample Mismatch", badge)
        self.assertIn("Packet Header Truncation", badge)
        self.assertIn("-450 samples", badge)
        self.assertIn("1.80s", badge)

    def test_timeline_collapse_gaps_applies_rangebreaks(self) -> None:
        """Verify 3-month visit spacing collapses >48h gaps via rangebreaks."""
        view = DataView()
        t_v1 = datetime(2025, 1, 15, 10, 0, tzinfo=timezone.utc)
        t_v2 = datetime(2025, 4, 15, 10, 0, tzinfo=timezone.utc)
        plot_data = [
            {
                "Hemisphere": "Left",
                "DateTime": [
                    t_v1,
                    t_v1 + timedelta(hours=2),
                    t_v2,
                    t_v2 + timedelta(hours=2),
                ],
                "LFP": [120.0, 135.0, 110.0, 115.0],
                "Amplitude": [1.5, 1.5, 2.0, 2.0],
            }
        ]
        captured: list[go.Figure] = []
        with (
            patch("streamlit.session_state", {}),
            patch(
                "streamlit.plotly_chart",
                side_effect=lambda fig, *a, **kw: captured.append(fig),
            ),
        ):
            view.display_lfp_trend_logs(
                plot_data, use_subplots=True, collapse_gaps=True
            )
        self.assertEqual(len(captured), 1)
        rbs = captured[0].layout.xaxis.rangebreaks
        self.assertTrue(rbs and len(rbs) == 1)

    def test_clinical_impedance_triage_eliminates_all_caps_investigate(
        self,
    ) -> None:
        """Verify raw INVESTIGATE maps to human-readable clinical triage."""
        raw_imp = [
            {
                "SessionDate": "2025-01-15T09:00:00Z",
                "ImpedanceStatus": "ImpedanceStatusDef.OK",
                "TestCurrentMA": 0.025,
                "Hemisphere": [
                    {
                        "Hemisphere": "HemisphereLocationDef.Right",
                        "SessionImpedance": {
                            "Monopolar": [
                                {
                                    "Electrode1": "ElectrodeDef.Case",
                                    "Electrode2": "ElectrodeDef.SenSight_3",
                                    "ResultValue": 1950,
                                }
                            ]
                        },
                    }
                ],
            },
            {
                "SessionDate": "2025-07-15T10:00:00Z",
                "ImpedanceStatus": "ImpedanceStatusDef.INVESTIGATE",
                "TestCurrentMA": 0.025,
                "Hemisphere": [
                    {
                        "Hemisphere": "HemisphereLocationDef.Right",
                        "SessionImpedance": {
                            "Monopolar": [
                                {
                                    "Electrode1": "ElectrodeDef.Case",
                                    "Electrode2": "ElectrodeDef.SenSight_3",
                                    "ResultValue": 3640,
                                }
                            ]
                        },
                    }
                ],
            },
        ]
        out = DeviceLeadProcessor.process_impedance_data(raw_imp)
        triage = out["clinical_triage"]
        self.assertEqual(triage["severity"], "elevated")
        self.assertIn("Elevated Watch", triage["badge_label"])
        self.assertNotIn("INVESTIGATE", triage["badge_label"])
        for row in out["longitudinal_rows"]:
            self.assertNotEqual(row["Status"], "INVESTIGATE")

    def test_presets_seeded_colorscale_and_contextual_2c(self) -> None:
        """Verify plot presets, colorscale seeding, and Stage 2 2C control."""
        from core.plot_style import PLOT_STYLE_PRESET_SCALES

        compact = PlotStyleConfig.from_mapping(
            {"preset": "Compact", **PLOT_STYLE_PRESET_SCALES["Compact"]}
        )
        self.assertEqual(compact.preset, "Compact")
        self.assertEqual(infer_plot_style_preset(compact), "Compact")
        pres = PlotStyleConfig.from_mapping(
            {
                "preset": "Presentation",
                **PLOT_STYLE_PRESET_SCALES["Presentation"],
            }
        )
        self.assertEqual(infer_plot_style_preset(pres), "Presentation")
        self.assertGreater(pres.marker_scale, compact.marker_scale)

        custom = PlotStyleConfig.from_mapping(
            {"preset": "Clinical", **PLOT_STYLE_PRESET_SCALES["Clinical"]}
        )
        custom_mod = PlotStyleConfig(
            preset="Custom",
            default_colorscale="Cividis",
            marker_scale=1.13,
            marker_opacity=0.72,
        )
        self.assertEqual(infer_plot_style_preset(custom), "Clinical")
        self.assertEqual(infer_plot_style_preset(custom_mod), "Custom")

        # Marker opacity scaling idempotency
        fig_op = go.Figure(
            data=[
                go.Scatter(
                    x=[1, 2],
                    y=[3, 4],
                    mode="markers",
                    marker=dict(size=8.0, opacity=1.0),
                )
            ]
        )
        apply_plot_style_to_figure(fig_op, style=custom_mod)
        self.assertAlmostEqual(float(fig_op.data[0].marker.opacity), 0.72)
        apply_plot_style_to_figure(fig_op, style=custom_mod)
        self.assertAlmostEqual(float(fig_op.data[0].marker.opacity), 0.72)

        # Global Seeds Default, Local Popover Overrides Win
        options = ["Turbo", "Viridis", "Cividis", "Plasma", "Inferno"]
        state_c: dict = {
            "_plot_style_config": PlotStyleConfig(
                default_colorscale="Viridis"
            ).to_dict()
        }
        idx0 = resolve_seeded_colorscale_index(
            "spec_test_colorscale", options, state=state_c
        )
        self.assertEqual(options[idx0], "Viridis")
        # Simulate Streamlit mounting widget at seeded value (un-overridden)
        state_c["spec_test_colorscale"] = "Viridis"

        # Global changes to Cividis -> un-overridden widget follows global!
        state_c["_plot_style_config"] = PlotStyleConfig(
            default_colorscale="Cividis"
        ).to_dict()
        idx1 = resolve_seeded_colorscale_index(
            "spec_test_colorscale", options, state=state_c
        )
        self.assertEqual(options[idx1], "Cividis")
        self.assertEqual(state_c["spec_test_colorscale"], "Cividis")

        # User locally overrides popover to Plasma -> global change preserves it
        state_c["spec_test_colorscale"] = "Plasma"
        state_c["_plot_style_config"] = PlotStyleConfig(
            default_colorscale="Inferno"
        ).to_dict()
        resolve_seeded_colorscale_index(
            "spec_test_colorscale", options, state=state_c
        )
        self.assertEqual(state_c["spec_test_colorscale"], "Plasma")

        # Verify Stage 2 FOOOF contextual 2C key is not leaked to DSP params
        fooof_src = (APP_DIR / "views" / "fooof_bursts_view.py").read_text(
            encoding="utf-8"
        )
        self.assertIn("_fooof_cf_max_px", fooof_src)
        self.assertIn("2C Peak Marker Max Size (px)", fooof_src)

    def test_canonical_mcr_impedance_workbench_and_90_10_palette(
        self,
    ) -> None:
        """Verify canonical 3D Lead SVG + 90/10 tonal restraint."""
        nom_pal = DataView._zone_palette("nominal", is_stim=False)
        self.assertEqual(nom_pal["surface_hex"], "#E2E8F0")
        self.assertEqual(nom_pal["bar_hex"], "#3B82F6")
        self.assertNotEqual(nom_pal["surface_hex"], "#D1FAE5")

        stim_pal = DataView._zone_palette("nominal", is_stim=True)
        self.assertEqual(stim_pal["surface_hex"], "#ECFDF5")
        self.assertEqual(stim_pal["stroke_col"], "#059669")

        elev_pal = DataView._zone_palette("elevated", is_stim=False)
        self.assertEqual(elev_pal["surface_hex"], "#FDE68A")
        crit_pal = DataView._zone_palette("high", is_stim=False)
        self.assertEqual(crit_pal["surface_hex"], "#E11D48")

        demo_v3 = json.loads(
            (APP_DIR / "demo_data" / "demo_visit3_chronic_adbs.json").read_text(
                encoding="utf-8"
            )
        )
        model = DataModel()
        model.load_and_process_data(
            json.dumps(demo_v3).encode("utf-8"), file_name="demo_v3.json"
        )
        imp_res = model.get_data("Impedance")
        hemi_l = imp_res["clinical_triage"]["hemispheres"]["Left"]
        hemi_r = imp_res["clinical_triage"]["hemispheres"]["Right"]
        self.assertIn("B33005", hemi_r["lead_model"])
        self.assertEqual(hemi_l["ins_port_label"], "Port 8–11")
        self.assertEqual(hemi_r["ins_port_label"], "Port 0–3")

        wb_html = DataView._build_impedance_workbench_html(
            "Right", hemi_r, key_prefix="unit_test_imp"
        )
        self.assertIn("mcr-grid", wb_html)
        self.assertIn("mcr-stage-card", wb_html)
        self.assertIn("mcr-inspector", wb_html)
        self.assertIn("imp-gauge-row", wb_html)
        self.assertIn("Axial Cross-Section", wb_html)
        script_part = wb_html.split("<script>", maxsplit=1)[1].split(
            "</script>", maxsplit=1
        )[0]
        self.assertNotIn("<", script_part)

    def test_clinical_physiology_timeline_seams_and_svg_polish(
        self,
    ) -> None:
        """Verify physiological demo data, gap seams, bento, and SVGs."""
        # 1. Global sidebar Plot & Marker Appearance removed; 2C colorbar active
        self.assertFalse(
            hasattr(DataView, "render_plot_style_sidebar_controls")
        )
        fooof_src = (APP_DIR / "views" / "fooof_bursts_view.py").read_text(
            encoding="utf-8"
        )
        self.assertIn("Prominence<br>(log10)", fooof_src)
        self.assertIn("showscale=True", fooof_src)

        # 2. Collapsed-gap calculation ignores None gap-bridge midpoint sentinels
        t1 = datetime(2025, 1, 15, 10, 0, tzinfo=timezone.utc)
        t_mid = datetime(2025, 2, 23, 11, 55, tzinfo=timezone.utc)
        t2 = datetime(2025, 4, 4, 10, 30, tzinfo=timezone.utc)
        sentinel_plot_data = [
            {
                "Hemisphere": "Left",
                "DateTime": [t1, t1 + timedelta(hours=1), t_mid, t2],
                "LFP": [920.0, 940.0, None, 860.0],
                "Amplitude": [1.8, 1.8, None, 2.2],
            }
        ]
        rbs, seams = DataView._compute_collapsed_gap_breaks(
            sentinel_plot_data, [t1, t1 + timedelta(hours=1), t_mid, t2]
        )
        self.assertEqual(len(rbs), 1)
        self.assertEqual(len(seams), 1)

        # 3. 3-visit longitudinal STN Demo physiology:
        # LFP <= 4500 a.u. (zero 71.5M overflow), Day > Night,
        # real cDBS <-> Dual-Threshold aDBS, and 4h (-60..+240m) Medication
        demo_files = sorted((APP_DIR / "demo_data").glob("demo_visit*.json"))
        self.assertEqual(len(demo_files), 3)
        dm = DataModel()
        dm.load_and_process_multi(
            [f.read_bytes() for f in demo_files], [f.name for f in demo_files]
        )
        tl_data = dm.get_data("LFP Timeline")
        self.assertEqual(len(tl_data), 2)
        for h_item in tl_data:
            lfp_vals = [float(x) for x in h_item["LFP"] if x is not None]
            amp_vals = [float(x) for x in h_item["Amplitude"] if x is not None]
            self.assertLessEqual(max(lfp_vals), 4500.0)
            self.assertGreaterEqual(min(lfp_vals), 20.0)
            self.assertGreater(max(amp_vals) - min(amp_vals), 1.0)
            stamps = h_item.get("adaptive_stamp") or []
            self.assertTrue(any(s.get("adaptive") is True for s in stamps))
            self.assertTrue(any(s.get("adaptive") is False for s in stamps))

        circ = DataProcessor.prepare_circadian_actigraphy_heatmap(tl_data)
        for h_k in ("Left", "Right"):
            self.assertGreater(
                circ["hemispheres"][h_k]["day_median"],
                circ["hemispheres"][h_k]["night_median"],
            )

        # 4. Bilateral residency bento HTML & 4-hour Peri-Event response
        res = DataProcessor.compute_threshold_zone_residency(tl_data)
        bento_html = DataView._build_bilateral_residency_html(
            res["hemispheres"]
        )
        self.assertIn("dbs-residency-bento", bento_html)
        self.assertIn("dbs-residency-hemi-card--left", bento_html)
        self.assertIn("dbs-residency-hemi-card--right", bento_html)
        self.assertIn("dbs-residency-bar", bento_html)

        ev_list = pd.DataFrame(
            dm.get_event_log_dates(filter_by_selected_dates=False)
        )
        ev_resp_4h = DataProcessor.compute_event_triggered_lfp_response(
            tl_data,
            ev_list,
            event_filter="Medication",
            window_min=(-60, 240),
            pre_window_min=(-20, 0),
            post_window_min=(30, 80),
        )
        self.assertTrue(ev_resp_4h["has_events"])
        left_curve = ev_resp_4h["hemispheres"]["Left"]["curve"]
        self.assertEqual(max(r["bin_min"] for r in left_curve), 240)
        self.assertLess(
            ev_resp_4h["hemispheres"]["Left"]["window_median_pct_change"],
            -25.0,
        )

        for win_2h in ((-45, 120), (-40, 120)):
            ev_resp_2h = DataProcessor.compute_event_triggered_lfp_response(
                tl_data,
                ev_list,
                event_filter="Medication",
                window_min=win_2h,
                pre_window_min=(-10, 0),
                post_window_min=(30, 70),
            )
            self.assertTrue(ev_resp_2h["has_events"])
            self.assertGreaterEqual(
                len(ev_resp_2h["hemispheres"]["Left"]["curve"]), 17
            )

        tl_src = (APP_DIR / "views" / "timeline_view.py").read_text(
            encoding="utf-8"
        )
        self.assertIn("Peri-Event LFP", tl_src)
        self.assertNotIn("Medication & Event LFP", tl_src)
        self.assertIn("-40 to +120 min", tl_src)
        self.assertIn("-60 to +240 min", tl_src)

        # 5. Canonical 0,1,2,3 Impedance levels, compact "2.2k", clean Stim −,
        # and z_CoG right-rim de-overlap
        self.assertEqual(DataView._fmt_ohm_compact(2200.0), "2.2k")
        imp_res = dm.get_data("Impedance")
        hemi_l = imp_res["clinical_triage"]["hemispheres"]["Left"]
        wb_left = DataView._build_impedance_workbench_html(
            "Left", hemi_l, key_prefix="unit_test_imp_l"
        )
        self.assertIn("Port 8–11", wb_left)
        self.assertIn("1B · ", wb_left)
        self.assertNotIn("9B · ", wb_left)
        self.assertNotIn("[STIM", wb_left)
        self.assertNotIn("[ANODE", wb_left)
        self.assertTrue("Stim −" in wb_left or "Stim \\u2212" in wb_left)

        for svg_name in (
            "lead_1_3_3_1_directional.svg",
            "lead_4_ring_omni.svg",
        ):
            svg_txt = (APP_DIR / "assets" / "leads" / svg_name).read_text(
                encoding="utf-8"
            )
            self.assertIn('data-role="zcog-callout"', svg_txt)
            self.assertIn('data-role="zcog-leader"', svg_txt)
            self.assertIn('cx="230.0"', svg_txt)
            self.assertNotIn("[STIM", svg_txt)
            self.assertIn("Stim −", svg_txt)

    def test_real_donor_gap_bands_axial_svg_and_workspace_nav(
        self,
    ) -> None:
        """Verify demo builder hygiene, gap bands, edge ticks, SVG & nav."""
        # 1. Verify synthetic LFP generator and private paths are absent in builder
        builder_path = APP_DIR / "tools" / "build_demo_dataset.py"
        if builder_path.is_file():
            builder_src = builder_path.read_text(encoding="utf-8")
            self.assertNotIn("_circadian_beta_factor", builder_src)
            self.assertNotIn("_levodopa_4h_factor", builder_src)
            self.assertNotIn("_curate_visit_lfp_trend_logs", builder_src)
            self.assertIn("COMMONSENSE_COHORT_A_DIR", builder_src)
            self.assertNotIn("PROJECT_ROOT.parent", builder_src)

        # 2. Verify enlarged directional axial cross-section wedges (r=20..77)
        dir_svg = (
            APP_DIR / "assets" / "leads" / "lead_1_3_3_1_directional.svg"
        ).read_text(encoding="utf-8")
        self.assertIn("A 77.0 77.0 0 0 0", dir_svg)
        self.assertIn("A 20.0 20.0 0 0 1", dir_svg)
        self.assertNotIn("A 64.0 64.0 0 0 0", dir_svg)

        # 3. Verify Timeline x-axis start/end anchors & collapsed gap bands
        demo_files = sorted((APP_DIR / "demo_data").glob("demo_visit*.json"))
        dm = DataModel()
        dm.load_and_process_multi(
            [f.read_bytes() for f in demo_files], [f.name for f in demo_files]
        )
        tl_data = dm.get_data("LFP Timeline")
        all_dts = [dt for h in tl_data for dt in h["DateTime"]]
        rbs, gap_spans = DataView._compute_collapsed_gap_breaks(
            tl_data, all_dts
        )
        self.assertEqual(len(rbs), 2)
        self.assertEqual(len(gap_spans), 2)
        self.assertEqual(len(gap_spans[0]), 2)
        for rb_item, (g_s, g_e) in zip(rbs, gap_spans):
            b_s, b_e = rb_item["bounds"]
            vis_cushion = (pd.Timestamp(b_s) - pd.Timestamp(g_s)) + (
                pd.Timestamp(g_e) - pd.Timestamp(b_e)
            )
            self.assertLessEqual(vis_cushion, pd.Timedelta(hours=18.5))
            self.assertGreaterEqual(vis_cushion, pd.Timedelta(hours=12.0))
        x_meta = DataView._compute_timeline_x_axis_anchors(
            tl_data, all_dts, collapse_gaps=True
        )
        t_txt = x_meta["ticktext"]
        self.assertGreaterEqual(len(t_txt), 4)
        self.assertIn("Jan", t_txt[0])
        self.assertIn("Jul 15", t_txt[-1])

        # 4. Verify Single-Active Pill Bar + Left-Sidebar Quick-Switcher sync
        if str(APP_DIR / "unit_tests") not in sys.path:
            sys.path.insert(0, str(APP_DIR / "unit_tests"))
        from test_user_journey_pipeline import UserJourneySimulator

        sim = UserJourneySimulator()
        sim.click_button("load_demo_dataset_btn")
        s_init = sim.run_step("Load Demo in Focus Mode")
        self.assertIn("_workspace_active_modality_pill", s_init.widgets)
        self.assertIn("_sidebar_active_modality_nav", s_init.widgets)
        self.assertIsNone(
            s_init.widgets["_workspace_active_modality_pill"]["value"]
        )

        # Click top pill -> renders single modality & syncs sidebar
        sim.set_widget("_workspace_active_modality_pill", "LFP Timeline")
        s_tl = sim.run_step("Focus LFP Timeline via Top Pill")
        self.assertEqual(sim.session_state["data_summary"], ["LFP Timeline"])
        self.assertEqual(
            s_tl.widgets["_sidebar_active_modality_nav"]["value"],
            "LFP Timeline",
        )
        tl_fig = s_tl.get_plotly("lfp_timeline_trend_chart")["fig"]
        self.assertIsNotNone(tl_fig)
        rect_fills = [
            getattr(sh, "fillcolor", "")
            for sh in (tl_fig.layout.shapes or [])
            if getattr(sh, "type", "") == "rect"
        ]
        self.assertTrue(
            any("rgba(241, 245, 249" in str(fc) for fc in rect_fills)
        )

        # Switch modality directly from Left Sidebar without scrolling up!
        sim.set_widget("_sidebar_active_modality_nav", "Impedance")
        s_imp = sim.run_step("Switch to Impedance via Left Sidebar")
        self.assertEqual(sim.session_state["data_summary"], ["Impedance"])
        self.assertEqual(
            s_imp.widgets["_workspace_active_modality_pill"]["value"],
            "Impedance",
        )
        self.assertGreaterEqual(len(s_imp.html_components), 1)
        self.assertGreaterEqual(len(s_imp.plotly_charts), 1)

        # Toggle Stack Modalities ON right from the Left Sidebar and verify the
        # ordered Page Outline + numbered append sequence!
        sim.set_widget("_sidebar_multi_stack_toggle", True)
        s_stk = sim.run_step("Enable Ordered Stack Mode via Left Sidebar")
        self.assertTrue(sim.session_state["workspace_multi_stack_mode"])
        self.assertIn("data_summary", s_stk.widgets)
        self.assertIn("_sidebar_stacked_modalities_nav", s_stk.widgets)
        self.assertEqual(
            s_stk.widgets["_sidebar_stacked_modalities_nav"]["value"],
            ["Impedance"],
        )
        self.assertTrue(any(">Page Order<" in m for m in s_stk.markdowns))
        self.assertFalse(any("Page Order (Top" in m for m in s_stk.markdowns))
        self.assertTrue(any("#dbs-mod-impedance" in m for m in s_stk.markdowns))

        sim.set_widget(
            "_sidebar_stacked_modalities_nav", ["Impedance", "LFP Timeline"]
        )
        s_stk2 = sim.run_step("Append LFP Timeline from Left Sidebar")
        self.assertEqual(
            sim.session_state["data_summary"], ["Impedance", "LFP Timeline"]
        )
        self.assertTrue(
            any("#dbs-mod-lfp-timeline" in m for m in s_stk2.markdowns)
        )
        self.assertIsNotNone(s_stk2.get_plotly("lfp_timeline_trend_chart"))

        sim.set_widget("_sidebar_multi_stack_toggle", False)
        s_off = sim.run_step("Turning Stack OFF closes all modalities")
        self.assertFalse(sim.session_state["workspace_multi_stack_mode"])
        self.assertEqual(sim.session_state["data_summary"], [])
        self.assertEqual(len(s_off.plotly_charts), 0)

    def test_real_dual_threshold_adbs_amplitude_and_residency(
        self,
    ) -> None:
        """Verify dynamic mA y-axis framing & threshold-coupled 3-visit aDBS."""
        demo_files = sorted((APP_DIR / "demo_data").glob("demo_visit*.json"))
        dm = DataModel()
        dm.load_and_process_multi(
            [f.read_bytes() for f in demo_files], [f.name for f in demo_files]
        )
        tl_data = dm.get_data("LFP Timeline")
        adbs_start = datetime(2025, 7, 1, 0, 0, tzinfo=timezone.utc)

        # 1. Dynamic data-driven [min, max] y-axis when 0.0 mA is absent,
        #    falling back to 0.0 baseline only when 0.0 mA (Stim OFF) is present
        amp_ax = DataView._compute_combined_amp_axis_params(tl_data)
        self.assertFalse(amp_ax["zeroline"])
        self.assertEqual(amp_ax["rangemode"], "normal")
        self.assertGreater(amp_ax["range"][0], 0.8)
        self.assertLess(amp_ax["range"][1], 4.5)

        amp_ax_zero = DataView._compute_amp_axis_params(
            {"Amplitude": [0.0, 2.4, 3.8]}
        )
        self.assertTrue(amp_ax_zero["zeroline"])
        self.assertEqual(amp_ax_zero["rangemode"], "tozero")
        self.assertEqual(amp_ax_zero["range"][0], 0.0)

        by_hemi = {h["Hemisphere"]: h for h in tl_data}
        for h_key in ("Left", "Right"):
            self.assertEqual(by_hemi[h_key]["Channel"], "1-and-3")
            self.assertAlmostEqual(
                float(by_hemi[h_key]["MonitorFrequencyHz"]), 19.53, places=2
            )
            epochs = DataProcessor.summarize_sensing_epochs(by_hemi[h_key])
            self.assertEqual(len(epochs), 1)
            self.assertEqual(epochs[0]["label"], "Contacts 1–3 · 19.53 Hz")

        # 2. Consistent single-patient physiological LFP scale across V1-V3
        #    on both Left and Right (zero artificial FOI-shift baseline drop)
        for h_key, min_med in (("Left", 400.0), ("Right", 600.0)):
            h_dict = by_hemi[h_key]
            for m_num in (1, 4, 7):
                m_vals = [
                    float(v)
                    for dt, v in zip(h_dict["DateTime"], h_dict["LFP"])
                    if v is not None and dt.month == m_num
                ]
                self.assertGreater(float(np.median(m_vals)), min_med)

        # 3. Progressive cDBS (V1) -> wide initial aDBS (V2) -> calibrated aDBS
        for hemi in tl_data:
            amps = [float(a) for a in hemi["Amplitude"] if a is not None]
            self.assertLessEqual(max(amps), 4.05)
            self.assertGreaterEqual(min(amps), 1.25)

            v1_th = [
                u
                for dt, u in zip(
                    hemi["DateTime"], hemi["UpperLfpThresholdSequence"]
                )
                if dt.month == 1 and u is not None
            ]
            self.assertEqual(len(v1_th), 0)

            # Verify 6-interval longitudinal progression across V1-V3:
            # V1 cDBS -> V2 cDBS run-in -> V2 initial aDBS ->
            # V3 recalibrated aDBS -> 48h cDBS fallback -> V3 resumed aDBS
            stamp_modes = [
                bool(s.get("adaptive"))
                for s in (hemi.get("adaptive_stamp") or [])
            ]
            self.assertEqual(
                stamp_modes, [False, False, True, True, False, True]
            )

            adbs_pairs = [
                (float(v), float(a))
                for dt, v, a, u in zip(
                    hemi["DateTime"],
                    hemi["LFP"],
                    hemi["Amplitude"],
                    hemi["UpperLfpThresholdSequence"],
                )
                if v is not None
                and a is not None
                and u is not None
                and dt >= adbs_start
            ]
            adbs_lfp = np.array([p[0] for p in adbs_pairs])
            adbs_amps = np.array([p[1] for p in adbs_pairs])
            r_corr = float(np.corrcoef(adbs_lfp, adbs_amps)[0, 1])
            self.assertGreater(r_corr, 0.45)

            fallback_amps = [
                float(a)
                for dt, a, u in zip(
                    hemi["DateTime"],
                    hemi["Amplitude"],
                    hemi["UpperLfpThresholdSequence"],
                )
                if a is not None and u is None and dt >= adbs_start
            ]
            self.assertGreater(len(fallback_amps), 200)
            self.assertLess(float(np.std(fallback_amps)), 0.05)

            day_amps = [
                float(a)
                for dt, a in zip(hemi["DateTime"], hemi["Amplitude"])
                if a is not None and dt >= adbs_start and 8 <= dt.hour < 20
            ]
            night_amps = [
                float(a)
                for dt, a in zip(hemi["DateTime"], hemi["Amplitude"])
                if a is not None and dt >= adbs_start and 0 <= dt.hour < 6
            ]
            self.assertGreater(
                float(np.mean(day_amps)), float(np.mean(night_amps))
            )

        # 4. Epoch-scoped Dual-Threshold Residency (V3 active vs V1 cDBS vs V2)
        res = DataProcessor.compute_threshold_zone_residency(tl_data)
        left_res = res["hemispheres"]["Left"]
        right_res = res["hemispheres"]["Right"]
        self.assertEqual(
            left_res["threshold_source"], "Hardware Configured (Percept JSON)"
        )
        self.assertEqual(left_res["lower_threshold"], 409.0)
        self.assertEqual(left_res["upper_threshold"], 1100.0)
        self.assertEqual(left_res["clinical_guidance"], "")
        self.assertEqual(
            right_res["threshold_source"], "Hardware Configured (Percept JSON)"
        )
        self.assertEqual(right_res["lower_threshold"], 305.0)
        self.assertEqual(right_res["upper_threshold"], 951.0)
        self.assertGreater(right_res["daytime_awake"]["pct_above"], 40.0)
        self.assertEqual(right_res["clinical_guidance"], "")

        res_v1 = DataProcessor.compute_threshold_zone_residency(
            tl_data,
            x_range=("2025-01-08T00:00:00Z", "2025-01-15T23:59:59Z"),
        )
        self.assertEqual(
            res_v1["hemispheres"]["Left"]["threshold_source"],
            "Baseline Awake Quartiles (P25 / P75 — Unconfigured cDBS)",
        )
        self.assertTrue(
            res_v1["hemispheres"]["Left"]["is_unconfigured_baseline"]
        )

        res_v2 = DataProcessor.compute_threshold_zone_residency(
            tl_data,
            x_range=("2025-04-01T00:00:00Z", "2025-04-15T23:59:59Z"),
        )
        self.assertEqual(
            res_v2["hemispheres"]["Left"]["lower_threshold"], 382.0
        )
        self.assertEqual(
            res_v2["hemispheres"]["Left"]["upper_threshold"], 969.0
        )
        self.assertEqual(
            res_v2["hemispheres"]["Right"]["lower_threshold"], 709.0
        )
        self.assertEqual(
            res_v2["hemispheres"]["Right"]["upper_threshold"], 2003.0
        )
        self.assertLess(
            res_v2["hemispheres"]["Right"]["daytime_awake"]["pct_above"], 5.0
        )

        # 5. Cross-visit FOI reprogramming header & epoch boundary detection
        synth_shift = {
            "Hemisphere": "Right",
            "DateTime": [
                datetime(2025, 1, 10, h, 0, tzinfo=timezone.utc)
                for h in range(8, 16)
            ]
            + [
                datetime(2025, 7, 10, h, 0, tzinfo=timezone.utc)
                for h in range(8, 16)
            ],
            "LFP": [320.0] * 8 + [115.0] * 8,
            "SensingChannelSequence": ["0-and-3"] * 16,
            "MonitorFrequencySequence": [17.58] * 8 + [25.39] * 8,
            "UpperLfpThresholdSequence": [None] * 8 + [136.0] * 8,
            "LowerLfpThresholdSequence": [None] * 8 + [61.0] * 8,
        }
        shift_epochs = DataProcessor.summarize_sensing_epochs(synth_shift)
        self.assertEqual(len(shift_epochs), 2)
        shift_title = DataView._build_lfp_subplot_title("Right", synth_shift)
        self.assertIn(
            "Reprogrammed: Contacts 0–3 · 17.58 Hz → Contacts 0–3 · 25.39 Hz",
            shift_title,
        )

        # 6. Symbol-free anatomical contact labels on MCR 3D Lead & Axial SVGs
        omni_svg = (
            APP_DIR / "assets" / "leads" / "lead_4_ring_omni.svg"
        ).read_text(encoding="utf-8")
        dir_svg = (
            APP_DIR / "assets" / "leads" / "lead_1_3_3_1_directional.svg"
        ).read_text(encoding="utf-8")
        for svg_txt in (omni_svg, dir_svg):
            self.assertNotIn("#1 1", svg_txt)
            self.assertNotIn("#2 2", svg_txt)
            self.assertNotIn("#1 1B", svg_txt)
            self.assertNotIn("#2 2B", svg_txt)
        mcr_html = DataView._build_mcr_interactive_html_component(
            {
                "hemisphere": "Left",
                "d_mm": 2.0,
                "lead_model": "3389 (4-Ring)",
                "target_nucleus": "STN",
                "contact_rows": [
                    {
                        "contact": "1",
                        "rank": 1,
                        "rel_pct": 100.0,
                        "fooof_rel_pct": 100.0,
                        "raw_rel_pct": 96.0,
                        "raw_rank": 1,
                        "burst_long_pct": 18.0,
                        "top2_stability_pct": 92.0,
                        "lzc": 0.62,
                        "aperiodic_exponent": 1.45,
                        "clinical_str": "Cathode (-)",
                    }
                ],
            }
        )
        self.assertIn('"badge_label": "1"', mcr_html)
        self.assertIn('"pill_label": "1"', mcr_html)
        self.assertIn('"score_label": "1st"', mcr_html)
        self.assertNotIn('"badge_label": "#1 1"', mcr_html)

    def test_empty_first_stack_mode_apptest(self) -> None:
        """Verify empty-first Stack Mode via real Streamlit 1.62 AppTest."""
        from streamlit.testing.v1 import AppTest

        app_script = str(APP_DIR / "main.py")

        # Flow A: Load Demo (empty) -> Top Stack ON -> select Top & Sidebar
        at = AppTest.from_file(app_script, default_timeout=180)
        at.run()
        at.button(key="load_demo_dataset_btn").click().run()
        self.assertEqual(at.session_state["data_summary"], [])

        at.toggle(key="workspace_multi_stack_mode").set_value(True).run()
        self.assertTrue(at.toggle(key="_sidebar_multi_stack_toggle").value)
        self.assertEqual(at.multiselect(key="data_summary").value, [])
        self.assertEqual(
            at.multiselect(key="_sidebar_stacked_modalities_nav").value, []
        )
        top_opts = list(at.multiselect(key="data_summary").proto.options)
        self.assertTrue(all(not o.startswith("+ ") for o in top_opts))
        self.assertTrue(
            any(
                "Select modalities below to stack" in m.value
                for m in at.sidebar.markdown
            )
        )

        at.multiselect(key="data_summary").select("Impedance").run()
        self.assertEqual(
            at.multiselect(key="data_summary").value, ["Impedance"]
        )
        self.assertEqual(
            at.multiselect(key="_sidebar_stacked_modalities_nav").value,
            ["Impedance"],
        )
        # Options must remain static after selection (no '1 · ' wire mutation)
        self.assertEqual(
            list(at.multiselect(key="data_summary").proto.options), top_opts
        )

        at.multiselect(key="_sidebar_stacked_modalities_nav").select(
            "Snapshot Events"
        ).run()
        self.assertEqual(
            at.session_state["data_summary"],
            ["Impedance", "LFP Frequency Snapshot Events"],
        )
        self.assertEqual(
            at.multiselect(key="data_summary").value,
            ["Impedance", "LFP Frequency Snapshot Events"],
        )

        # Flow B: Load Demo (empty) -> Sidebar Stack ON -> select Sidebar & Top
        at2 = AppTest.from_file(app_script, default_timeout=180)
        at2.run()
        at2.button(key="load_demo_dataset_btn").click().run()
        at2.toggle(key="_sidebar_multi_stack_toggle").set_value(True).run()
        self.assertTrue(at2.toggle(key="workspace_multi_stack_mode").value)

        at2.multiselect(key="_sidebar_stacked_modalities_nav").select(
            "Impedance"
        ).run()
        self.assertEqual(at2.session_state["data_summary"], ["Impedance"])
        self.assertEqual(
            at2.multiselect(key="data_summary").value, ["Impedance"]
        )

        # Clear stack to empty -> Preset while Stack ON & empty -> Sidebar add
        at2.multiselect(key="data_summary").unselect("Impedance").run()
        self.assertEqual(at2.session_state["data_summary"], [])
        self.assertEqual(
            at2.multiselect(key="_sidebar_stacked_modalities_nav").value, []
        )

        at2.button_group(key="clinical_visit_preset_mode").set_value(
            "Monopolar Review"
        ).run()
        preset_mods = list(at2.session_state["data_summary"])
        self.assertGreaterEqual(len(preset_mods), 2)
        self.assertEqual(
            at2.multiselect(key="_sidebar_stacked_modalities_nav").value,
            preset_mods,
        )
        at2.multiselect(key="_sidebar_stacked_modalities_nav").select(
            "Group History"
        ).run()
        self.assertEqual(
            at2.session_state["data_summary"],
            preset_mods + ["Group History"],
        )

    def test_okabe_ito_defaults_and_colorblind_safe_mode(self) -> None:
        """Verify Okabe-Ito defaults + Colorblind-Safe Mode toggle."""
        from streamlit.testing.v1 import AppTest

        # 1. Default multi-line traces use Okabe-Ito palette with zero red-green
        # solid collision even when colorblind_safe is OFF.
        bip_fig = DataView._build_mcr_step1_bipolar_inspector_figure(
            {
                "freq_band": (13.0, 30.0),
                "bipolar_channels": [
                    {
                        "display_pair": f"Pair-{idx}",
                        "freqs": [10.0, 20.0, 30.0],
                        "periodic_db_spec": [0.1, 0.5, 0.2],
                    }
                    for idx in range(10)
                ],
            }
        )
        trace_colors = [str(tr.line.color) for tr in bip_fig.data]
        self.assertEqual(trace_colors[:8], list(OKABE_ITO_PALETTE))
        self.assertEqual(str(bip_fig.data[0].line.dash), "solid")
        self.assertEqual(str(bip_fig.data[8].line.dash), "dash")
        self.assertNotIn("#DC2626", trace_colors)
        self.assertNotIn("#059669", trace_colors)

        ev_cmap = DataView().generate_event_color_map(
            [
                {"EventName": "Medication", "EventID": 1},
                {"EventName": "Dyskinesia", "EventID": 2},
            ]
        )
        self.assertEqual(ev_cmap[("Medication", 1, "Left")], "#0072B2")
        self.assertEqual(ev_cmap[("Medication", 1, "Right")], "#D55E00")

        # 2. Seeded colorscale resolution respects explicit local overrides
        scales = ["Viridis", "Cividis", "Plasma", "Turbo"]
        fake_ss: dict = {}
        set_colorblind_safe_mode(False, state=fake_ss)
        idx_def = resolve_seeded_colorscale_index(
            "stft_test_cs", scales, fallback_palette="Turbo", state=fake_ss
        )
        self.assertEqual(scales[idx_def], "Turbo")

        set_colorblind_safe_mode(True, state=fake_ss)
        self.assertEqual(
            get_active_plot_style(fake_ss).effective_colorscale, "Cividis"
        )
        idx_cvd = resolve_seeded_colorscale_index(
            "stft_test_cs", scales, fallback_palette="Turbo", state=fake_ss
        )
        self.assertEqual(scales[idx_cvd], "Cividis")

        # User explicitly overrides one plot's popover to Plasma
        fake_ss["stft_test_cs"] = "Plasma"
        idx_user = resolve_seeded_colorscale_index(
            "stft_test_cs", scales, fallback_palette="Turbo", state=fake_ss
        )
        self.assertEqual(scales[idx_user], "Plasma")

        # Turning CVD mode OFF restores un-overridden plots to fallback
        fake_ss.pop("stft_test_cs", None)
        resolve_seeded_colorscale_index(
            "stft_test_cs", scales, fallback_palette="Turbo", state=fake_ss
        )
        set_colorblind_safe_mode(False, state=fake_ss)
        idx_restored = resolve_seeded_colorscale_index(
            "stft_test_cs", scales, fallback_palette="Turbo", state=fake_ss
        )
        self.assertEqual(scales[idx_restored], "Turbo")

        # 3. CVD semantic palettes across Impedance, MCR 3D Lead, and Residency
        crit_cvd = DataView._zone_palette(
            "high", is_stim=False, colorblind_safe=True
        )
        stim_cvd = DataView._zone_palette(
            "nominal", is_stim=True, colorblind_safe=True
        )
        self.assertEqual(crit_cvd["surface_hex"], "#D55E00")
        self.assertEqual(stim_cvd["stroke_col"], "#0072B2")
        self.assertEqual(stim_cvd["surface_hex"], "#E0F2FE")

        demo_v3 = json.loads(
            (APP_DIR / "demo_data" / "demo_visit3_chronic_adbs.json").read_text(
                encoding="utf-8"
            )
        )
        dm = DataModel()
        dm.load_and_process_data(
            json.dumps(demo_v3).encode("utf-8"), file_name="demo_v3.json"
        )
        hemi_r = dm.get_data("Impedance")["clinical_triage"]["hemispheres"][
            "Right"
        ]
        wb_cvd = DataView._build_impedance_workbench_html(
            "Right", hemi_r, key_prefix="imp_cvd_test", colorblind_safe=True
        )
        self.assertIn('"colorblind_safe": true', wb_cvd)
        imp_script = wb_cvd.split("<script>", maxsplit=1)[1].split(
            "</script>", maxsplit=1
        )[0]
        self.assertNotIn("<", imp_script)

        mcr_cvd = DataView._build_mcr_interactive_html_component(
            {
                "hemisphere": "Left",
                "d_mm": 2.0,
                "lead_model": "3389 (4-Ring)",
                "target_nucleus": "STN",
                "contact_rows": [
                    {
                        "contact": "1",
                        "rank": 1,
                        "rel_pct": 100.0,
                        "fooof_rel_pct": 100.0,
                        "raw_rel_pct": 96.0,
                        "raw_rank": 1,
                        "burst_long_pct": 18.0,
                        "top2_stability_pct": 92.0,
                        "lzc": 0.62,
                        "aperiodic_exponent": 1.45,
                        "clinical_str": "Cathode (-)",
                    }
                ],
            },
            colorblind_safe=True,
        )
        self.assertIn("#D55E00", mcr_cvd)
        self.assertIn("#0072B2", mcr_cvd)
        mcr_script = mcr_cvd.split("<script>", maxsplit=1)[1].split(
            "</script>", maxsplit=1
        )[0]
        self.assertNotIn("<", mcr_script)

        tl_data = dm.get_data("LFP Timeline")
        res = DataProcessor.compute_threshold_zone_residency(tl_data)
        bento_cvd = DataView._build_bilateral_residency_html(
            res["hemispheres"], colorblind_safe=True
        )
        self.assertIn("dbs-residency-bento--cvd", bento_cvd)
        theme_css = (
            APP_DIR / "assets" / "styles" / "clinical_theme.css"
        ).read_text(encoding="utf-8")
        self.assertIn("dbs-residency-bento--cvd", theme_css)
        self.assertIn("#0072B2", theme_css)
        self.assertIn("#009E73", theme_css)
        self.assertIn("#D55E00", theme_css)

        # 4. Headless Streamlit AppTest: sidebar toggle updates PlotStyleConfig
        app_script = str(APP_DIR / "main.py")
        at = AppTest.from_file(app_script, default_timeout=180)
        at.run()
        at.button(key="load_demo_dataset_btn").click().run()
        self.assertFalse(at.toggle(key=KEY_COLORBLIND_SAFE_TOGGLE).value)
        self.assertFalse(at.session_state["_plot_style_config"].colorblind_safe)

        at.toggle(key=KEY_COLORBLIND_SAFE_TOGGLE).set_value(True).run()
        self.assertTrue(at.toggle(key=KEY_COLORBLIND_SAFE_TOGGLE).value)
        self.assertTrue(at.session_state["_plot_style_config"].colorblind_safe)
        self.assertEqual(
            at.session_state["_plot_style_config"].effective_colorscale,
            "Cividis",
        )

    def test_contextual_ecg_pocket_advisory_progressive_disclosure(
        self,
    ) -> None:
        """Verify ECG pocket advisory stays hidden until 250 Hz denoising."""
        from streamlit.testing.v1 import AppTest

        sample_triage = {
            "has_alerts": True,
            "left_ipg_pocket": True,
            "alerts": [
                {
                    "category": "impedance",
                    "severity": "warning",
                    "title": "Elevated Monopolar Impedance (>3,000 Ω)",
                    "detail": "R:3 (3,640 Ω)",
                },
                {
                    "category": "ecg_pocket",
                    "severity": "advisory",
                    "title": "Left-Chest IPG Cardiac R-Wave Advisory",
                    "detail": (
                        "IPG pocket (Chest Left) sits over the cardiac dipole "
                        "vector — verify PATS ECG Subtraction Gate on wide "
                        "bipolar channels."
                    ),
                },
            ],
        }
        view = DataView()
        self.assertFalse(hasattr(view, "display_clinical_triage_banner"))
        self.assertFalse(
            hasattr(view, "display_contextual_ecg_pocket_advisory")
        )
        self.assertFalse(hasattr(view, "display_readonly_aggrid"))
        _ = sample_triage

        # Headless AppTest: loading Demo Data & non-streaming panels never show
        # Left-Chest IPG Cardiac R-Wave Advisory at the top of the workspace
        app_script = str(APP_DIR / "main.py")
        at = AppTest.from_file(app_script, default_timeout=180)
        at.run()
        at.button(key="load_demo_dataset_btn").click().run()
        landing_captions = [str(c.value) for c in at.caption]
        self.assertFalse(
            any("Cardiac R-Wave Advisory" in c for c in landing_captions)
        )

        at.button_group(key="clinical_visit_preset_mode").set_value(
            "Outpatient Follow-Up"
        ).run()
        followup_captions = [str(c.value) for c in at.caption]
        self.assertFalse(
            any("Cardiac R-Wave Advisory" in c for c in followup_captions)
        )

    def test_stacked_aggrid_hosts_and_sidebar_remove_icon(self) -> None:
        """Stacked AgGrids use keyed host blocks & sidebar remove uses close icon."""
        css_txt = (
            APP_DIR / "assets" / "styles" / "clinical_theme.css"
        ).read_text(encoding="utf-8")
        self.assertIn(
            '.st-key-_sb_stack_rows_box [data-testid="stBaseButton-secondary"]',
            css_txt,
        )
        self.assertIn("min-width: 30px !important;", css_txt)
        js_txt = (
            APP_DIR / "assets" / "js" / "overflow_tooltip_and_tabs.js"
        ).read_text(encoding="utf-8")
        self.assertIn("ensureAgGridReady", js_txt)
        self.assertIn("streamlit:componentReady", js_txt)

        captured_containers: list[str] = []
        captured_aggrids: list[dict] = []

        class _HostCtx:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def _fake_container(*args, **kwargs):
            if "key" in kwargs and kwargs["key"]:
                captured_containers.append(str(kwargs["key"]))
            return _HostCtx()

        def _fake_aggrid(df, gridOptions=None, key=None, **kwargs):
            captured_aggrids.append(
                {"key": key, "gridOptions": gridOptions or {}, "kwargs": kwargs}
            )
            return {"selected_rows": pd.DataFrame(), "data": df}

        view = DataView()
        df_wide = pd.DataFrame(
            [
                {
                    "Rec #": "Rec #1",
                    "Date Time": "2025-04-15T10:05:00Z",
                    "Channel": "1-3-LEFT",
                    "DBS Settings": "125 Hz DBS",
                    "HPF (Hz)": "1 Hz",
                    "Duration (s)": 251.0,
                    "Sample Rate (Hz)": 250,
                    "Integrity": "OK",
                    "Source File": "visit2.json",
                }
            ]
        )
        fake_ss = {
            "_active_modality_stack_slot": 2,
            "_active_modality_slug": "brainsense_streaming",
        }
        with (
            patch("view.st.session_state", fake_ss),
            patch("view.st.container", side_effect=_fake_container),
            patch("view.AgGrid", side_effect=_fake_aggrid),
        ):
            view.aggrid_selection(
                df_wide, key="BrainSense Streaming_record_selection"
            )

        self.assertEqual(len(captured_aggrids), 1)
        for item in captured_aggrids:
            g_opts = item["gridOptions"]
            self.assertNotIn("sideBar", g_opts)
            self.assertNotIn("autoSizeStrategy", g_opts)
            self.assertNotIn("columns_auto_size_mode", item["kwargs"])
        self.assertEqual(
            captured_aggrids[0]["key"],
            "aggrid_selection_BrainSense Streaming_record_selection",
        )
        self.assertTrue(
            any(k.startswith("_ag_host_") for k in captured_containers)
        )

        # AppTest verification of sidebar stack remove button icon & click removal
        from streamlit.testing.v1 import AppTest

        app_script = str(APP_DIR / "main.py")
        at = AppTest.from_file(app_script, default_timeout=180)
        at.run()
        at.button(key="load_demo_dataset_btn").click().run()
        at.toggle(key="_sidebar_multi_stack_toggle").set_value(True).run()
        at.multiselect(key="_sidebar_stacked_modalities_nav").set_value(
            [
                "LFP Timeline",
                "BrainSense Streaming",
                "BrainSense Survey",
            ]
        ).run()
        rm_btn = at.button(key="_sb_stack_rm_brainsense-streaming")
        self.assertEqual(rm_btn.proto.icon, ":material/close:")
        rm_btn.click().run()
        self.assertEqual(
            list(at.session_state["data_summary"]),
            ["LFP Timeline", "BrainSense Survey"],
        )

    def test_ppc_label_sidebar_subnav_and_low_cognitive_load_landing(
        self,
    ) -> None:
        """
        Verify sidebar sub-navigation and low-cognitive-load landing:
        1. CFC Method options use clean 'Phase-Phase Coupling (PPC)' (no 'n:m')
           and normalize legacy snapshot state ('ppc', 'Phase-Phase Coupling (n:m PPC)').
        2. Demo landing removes top 'Demo mode' info banner, 'Recording & Packet
           Integrity Check' banner, and top non-critical impedance warning, while
           folding 'Elevated Monopolar Impedance (>3,000 Ω)' inside the Integrity
           expander.
        3. Dynamic indented sidebar sub-section jump links ('#dbs-sub-...') appear
           in both Single Mode and Stack Mode only when sub-panels are open.
        4. Modality-scoped JS channel tab auto-sync helpers exist in
           overflow_tooltip_and_tabs.js.
        """
        from unittest.mock import MagicMock

        from streamlit.testing.v1 import AppTest

        js_src = (
            APP_DIR / "assets" / "js" / "overflow_tooltip_and_tabs.js"
        ).read_text(encoding="utf-8")
        self.assertIn("__dbsModalityChannelState", js_src)
        self.assertIn("syncModalityChannelTabs", js_src)
        self.assertIn("normalizeChannelTabLabel", js_src)
        self.assertIn("a.dbs-stack-sublink", js_src)

        view = DataView()
        fake_ss = {
            "test_cfc_cfc_method": ("ppc", "Phase-Phase Coupling (n:m PPC)"),
            "test_pac2d_method": ("ppc", "Phase-Phase Coupling (n:m PPC)"),
        }
        seen_options: list[list] = []

        def _fake_selectbox(_label, options, **kwargs):
            seen_options.append(list(options))
            k = kwargs.get("key")
            return fake_ss.get(k, options[0])

        with (
            patch("views.pac_cfc_view.st.session_state", fake_ss),
            patch(
                "views.pac_cfc_view.st.selectbox", side_effect=_fake_selectbox
            ),
            patch(
                "views.pac_cfc_view.st.slider",
                side_effect=lambda _l, **kw: kw.get("value", 1),
            ),
            patch(
                "views.pac_cfc_view.st.columns",
                side_effect=lambda spec, **_kw: [
                    MagicMock()
                    for _ in range(
                        len(spec) if isinstance(spec, (list, tuple)) else spec
                    )
                ],
            ),
            patch("views.pac_cfc_view.st.button", return_value=False),
            patch("views.pac_cfc_view.st.toggle", return_value=True),
            patch("views.pac_cfc_view.st.caption"),
            patch("views.pac_cfc_view.st.markdown"),
            patch("views.pac_cfc_view.st.divider"),
        ):
            res_cfc = view.display_cfc_settings("test_cfc")
            res_2d = view.display_2d_pac_settings("test_pac2d")

        self.assertEqual(res_cfc["method"], "ppc")
        self.assertEqual(res_2d["method"], "ppc")
        self.assertEqual(
            fake_ss["test_cfc_cfc_method"],
            ("ppc", "Phase-Phase Coupling (PPC)"),
        )
        self.assertEqual(
            fake_ss["test_pac2d_method"],
            ("ppc", "Phase-Phase Coupling (PPC)"),
        )
        for opts in seen_options[:2]:
            labels = [x[1] for x in opts if isinstance(x, tuple)]
            self.assertIn("Phase-Phase Coupling (PPC)", labels)
            self.assertNotIn("Phase-Phase Coupling (n:m PPC)", labels)

        # AppTest verification of low-cognitive-load landing + dynamic sub-nav
        app_script = str(APP_DIR / "main.py")
        at = AppTest.from_file(app_script, default_timeout=180)
        at.run()
        at.button(key="load_demo_dataset_btn").click().run()
        self.assertFalse(at.exception)

        info_vals = [str(x.value) for x in at.info]
        warn_vals = [str(x.value) for x in at.warning]
        succ_vals = [str(x.value) for x in at.success]
        self.assertFalse(any("Demo mode" in v for v in info_vals))
        self.assertFalse(
            any(
                "Recording & Packet Integrity Check" in v
                for v in warn_vals + succ_vals
            )
        )
        self.assertFalse(
            any("Elevated Monopolar Impedance" in v for v in warn_vals)
        )

        # Folded Hardware Notice appears inside the Integrity expander
        int_exp = next(
            e for e in at.expander if "TD Recordings Complete" in e.label
        )
        self.assertIn("Hardware Notice", int_exp.label)
        exp_md = "\n".join(str(m.value) for m in int_exp.markdown)
        self.assertIn("Hardware & Lead Impedance Advisories", exp_md)
        self.assertIn("Elevated Monopolar Impedance (>3,000 Ω)", exp_md)

        # Single-Modality mode: sub-links hidden when 0 sub-panels open
        at.session_state["data_summary"] = ["LFP Timeline"]
        at.session_state["_pending_top_pill_sync"] = (True, "LFP Timeline")
        at.session_state["_pending_sb_pill_sync"] = (True, "LFP Timeline")
        at.run()
        sb_md_closed = "\n".join(str(m.value) for m in at.sidebar.markdown)
        self.assertNotIn("dbs-stack-sublink", sb_md_closed)

        # Open Circadian Actigraphy Heatmap in Single Mode -> sub-link appears!
        at.button_group(key="LFP_additional_info").set_value(
            ["Circadian Actigraphy Heatmap"]
        ).run()
        sb_md_single_open = "\n".join(str(m.value) for m in at.sidebar.markdown)
        self.assertIn("dbs-stack-sublink", sb_md_single_open)
        self.assertIn("#dbs-sub-lfp-timeline-circadian", sb_md_single_open)
        main_md_single = "\n".join(str(m.value) for m in at.markdown)
        self.assertIn("id='dbs-sub-lfp-timeline-circadian'", main_md_single)

        # Switch to Stack Mode -> indented sub-link appears under LFP Timeline!
        at.toggle(key="_sidebar_multi_stack_toggle").set_value(True).run()
        sb_md_stack_open = "\n".join(str(m.value) for m in at.sidebar.markdown)
        self.assertIn("#dbs-mod-lfp-timeline", sb_md_stack_open)
        self.assertIn("#dbs-sub-lfp-timeline-circadian", sb_md_stack_open)
        self.assertIn(">Page Order<", sb_md_stack_open)
        self.assertNotIn("Page Order (Top", sb_md_stack_open)

        # Turning Stack Modalities OFF closes all open modality
        # sections AND collapses inner Additional Information sub-panels!
        at.session_state["BrainSense Streamingbrainsense_additional_info"] = [
            "Spectrogram"
        ]
        at.session_state["_hide_inspector_BrainSense Streaming"] = True
        at.toggle(key="_sidebar_multi_stack_toggle").set_value(False).run()
        self.assertFalse(at.toggle(key="workspace_multi_stack_mode").value)
        self.assertEqual(list(at.session_state["data_summary"]), [])
        self.assertEqual(list(at.session_state["LFP_additional_info"]), [])
        self.assertEqual(
            list(
                at.session_state[
                    "BrainSense Streamingbrainsense_additional_info"
                ]
            ),
            [],
        )
        self.assertFalse(
            bool(at.session_state["_hide_inspector_BrainSense Streaming"])
        )
        sb_md_after_off = "\n".join(str(m.value) for m in at.sidebar.markdown)
        self.assertNotIn("#dbs-mod-lfp-timeline", sb_md_after_off)
        self.assertNotIn("#dbs-sub-lfp-timeline-circadian", sb_md_after_off)

    def test_sidebar_subremove_abbreviations_middle_dot_and_adbs_window(
        self,
    ) -> None:
        """
        Verify clinical UX, terminology, and analytics upgrades:
        1. Instant optimistic removal CSS/JS hooks for sidebar [x] buttons.
        2. No duplicate empty-selection info box in Snapshot Events.
        3. Per-subsection [x] remove buttons in sidebar (including hide/restore
           for Signal & Spectrum Inspector).
        4. Zero abbreviations in headings/tabs/expanders + first-mention full
           clinical term + (ABBR) in prose, and redundant PARRM cards removed.
        5. Middle-dot timeline sensing label & hybrid Adaptive ON / Custom
           time-interval selector in Zone Residency.
        """
        js_txt = (
            APP_DIR / "assets" / "js" / "overflow_tooltip_and_tabs.js"
        ).read_text(encoding="utf-8")
        css_txt = (
            APP_DIR / "assets" / "styles" / "clinical_theme.css"
        ).read_text(encoding="utf-8")
        self.assertIn("handleSidebarOptimisticRemove", js_txt)
        self.assertIn("dbs-optimistic-removing", js_txt)
        self.assertIn(".dbs-optimistic-removing", css_txt)

        # Verify Adaptive ON bout extraction & windowed residency / proposals
        demo_files = sorted((APP_DIR / "demo_data").glob("demo_visit*.json"))
        dm = DataModel()
        dm.load_and_process_multi(
            [p.read_bytes() for p in demo_files], [p.name for p in demo_files]
        )
        tl_data = dm.get_data("LFP Timeline")
        bouts = DataProcessor.extract_adaptive_therapy_bouts(tl_data)
        self.assertEqual(len(bouts), 3)
        self.assertIn("Adaptive ON Bout 1:", bouts[0]["label"])
        bouts_v3 = DataProcessor.extract_adaptive_therapy_bouts(
            tl_data, x_range=("2025-07-01", "2025-07-16")
        )
        self.assertEqual(len(bouts_v3), 2)

        ivs = [(b["start"], b["end"]) for b in bouts_v3]
        res_all_bouts = DataProcessor.compute_threshold_zone_residency(
            tl_data,
            x_range=("2025-07-01", "2025-07-16"),
            allowed_intervals=ivs,
            explicit_window=True,
        )
        self.assertIn("2 Bouts", res_all_bouts["scope_span_label"])
        self.assertTrue(bool(res_all_bouts["hemispheres"]))

        prop_b1 = DataProcessor.compute_adbs_threshold_proposal(
            tl_data,
            x_range=(bouts[0]["start"], bouts[0]["end"]),
            explicit_window=True,
        )
        self.assertTrue(prop_b1["has_proposals"])

        # Custom cDBS fallback sub-window (Jul 08 10:00 -> Jul 10 08:00)
        res_cdbs_gap = DataProcessor.compute_threshold_zone_residency(
            tl_data,
            x_range=("2025-07-08T10:00:00", "2025-07-10T08:00:00"),
            explicit_window=True,
        )
        self.assertTrue(bool(res_cdbs_gap["hemispheres"]))

        # AppTest verification: Snapshot Events empty state, Streaming PARRM
        # deduplication, Inspector hide/restore, and sidebar sub-panel [x]
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(APP_DIR / "main.py"), default_timeout=180)
        at.run()
        demo_btns = [b for b in at.button if "Load Demo Dataset" in b.label]
        demo_btns[0].click().run()
        self.assertFalse(bool(at.exception))

        # Switch to LFP Timeline: verify clean collapsed default (Show Nothing),
        # unified multi-select View Additional Information pills, and sidebar [x]
        at.session_state["data_summary"] = ["LFP Timeline"]
        at.session_state["_pending_top_pill_sync"] = (True, "LFP Timeline")
        at.session_state["_pending_sb_pill_sync"] = (True, "LFP Timeline")
        at.run()
        self.assertEqual(list(at.session_state["LFP_additional_info"]), [])
        lens_pills = at.button_group(key="LFP_additional_info")
        self.assertEqual(list(lens_pills.value), [])
        self.assertEqual(
            [
                e
                for e in at.expander
                if "Adaptive Stimulation Threshold Zone Residency" in e.label
            ],
            [],
        )

        # Open Threshold Residency + Peri-Event Response simultaneously (0..N)
        at.button_group(key="LFP_additional_info").set_value(
            [
                "Adaptive Stimulation Threshold Zone Residency",
                "Peri-Event LFP Response",
            ]
        ).run()
        res_caps = "\n".join(str(c.value) for c in at.caption)
        self.assertIn("Adaptive Deep Brain Stimulation (aDBS)", res_caps)
        self.assertEqual(
            at.segmented_control(
                key="LFP Timeline_adbs_res_ev_scope_mode"
            ).value,
            "all_dates",
        )
        self.assertEqual(
            at.segmented_control(
                key="LFP Timeline_adbs_res_ev_regime_mode"
            ).value,
            "all",
        )

        # Toggle pills back to [] ("Show Nothing")
        at.button_group(key="LFP_additional_info").set_value([]).run()
        self.assertEqual(list(at.session_state["LFP_additional_info"]), [])
        self.assertEqual(
            list(at.button_group(key="LFP_additional_info").value), []
        )

        # Switch to Circadian sub-panel and remove it via sidebar [x] button
        at.button_group(key="LFP_additional_info").set_value(
            ["Circadian Actigraphy Heatmap"]
        ).run()
        rm_circ_btn = at.button(key="_sb_sub_rm_dbs-sub-lfp-timeline-circadian")
        rm_circ_btn.click().run()
        self.assertEqual(list(at.session_state["LFP_additional_info"]), [])
        self.assertEqual(
            list(at.button_group(key="LFP_additional_info").value), []
        )

        # Switch to Snapshot Events with empty AgGrid -> no duplicate info box
        at.session_state["data_summary"] = ["LFP Frequency Snapshot Events"]
        at.session_state["_pending_top_pill_sync"] = (
            True,
            "LFP Frequency Snapshot Events",
        )
        at.session_state["_pending_sb_pill_sync"] = (
            True,
            "LFP Frequency Snapshot Events",
        )
        at.run()
        self.assertTrue(
            any("No record selected." in str(w.value) for w in at.warning)
        )
        self.assertFalse(
            any("No snapshot events selected." in str(i.value) for i in at.info)
        )

        # Switch to BrainSense Streaming with first row selected -> verify no
        # PARRM metric cards in Inspector, Sample period in Suppression
        # expander, and sidebar [x] hide + 1-click restore on Inspector
        def _select_first_row(df, **_kw):
            return {
                "selected_rows": (
                    df.iloc[:1].copy() if len(df) > 0 else pd.DataFrame()
                )
            }

        with patch("view.AgGrid", side_effect=_select_first_row):
            at.session_state["data_summary"] = ["BrainSense Streaming"]
            at.session_state["_pending_top_pill_sync"] = (
                True,
                "BrainSense Streaming",
            )
            at.session_state["_pending_sb_pill_sync"] = (
                True,
                "BrainSense Streaming",
            )
            at.session_state["BrainSense Streamingdisplay_denoising"] = [
                "Stimulation Artifact Removal"
            ]
            at.session_state[
                "BrainSense Streamingbrainsense_additional_info"
            ] = ["Spectrogram"]
            at.run()
            metric_lbls = [str(m.label) for m in at.metric]
            self.assertFalse(
                any("PARRM peak attenuation" in lbl for lbl in metric_lbls)
            )
            df_cols = {
                str(col)
                for df_el in at.dataframe
                for col in getattr(df_el.value, "columns", ())
            }
            self.assertIn("Refined Rate / Period", df_cols)

            exp_lbls = [str(e.label) for e in at.expander]
            self.assertTrue(
                any(
                    "Stimulation Artifact Suppression" in s
                    and "(PARRM)" not in s
                    for s in exp_lbls
                )
            )

            rm_insp_btn = at.button(
                key="_sb_sub_rm_dbs-sub-brainsense-streaming-inspector"
            )
            rm_insp_btn.click().run()
            self.assertTrue(
                bool(at.session_state["_hide_inspector_BrainSense Streaming"])
            )
            restore_btn = at.button(
                key="_restore_inspector_btn_BrainSense Streaming"
            )
            restore_btn.click().run()
            self.assertFalse(
                bool(at.session_state["_hide_inspector_BrainSense Streaming"])
            )

    def test_vectorized_fooof_live_trace_drawer_subscripts_and_legend(
        self,
    ) -> None:
        """
        Verify vectorized FOOOF, live trace export, drawer badges, and legends:
        1. Vectorized `_fit_sliding_fooof_batch` accuracy + multi-channel
           `extract_all_channel_burst_params` parity.
        2. `FlightRecorder.track_stage` + `HangWatchdog` Zero-PHI trace files
           + client-side `data-dbs-export-trace="1"` instant export hook.
        3. Unified auto-collapsed `'Data Source & Integrity'` drawer with
           colored status badges, compact post-load header, and folded critical
           `>4,000 Ω` alerts.
        4. Subscript `Iₘᵢₙ` / `Iₘₐₓ` / `I₀` typography and clickable Legend
           `PARRM Notch` / `Stim Alias` PSD markers (zero colliding annotations).
        """
        import time

        import streamlit as st
        from streamlit.testing.v1 import AppTest

        from dsp.fooof_analyzer import (
            FOOOF_ANALYZER_API_VERSION,
            _fit_sliding_fooof_batch,
            fit_fooof,
        )

        self.assertGreaterEqual(FOOOF_ANALYZER_API_VERSION, 5)

        # 1A. Vectorized 2D batch FOOOF matches single-window fit on beta peak
        freqs = np.linspace(2.0, 55.0, 107)
        log_f = np.log10(freqs)
        aper = 1.6 - 1.45 * log_f
        gauss = 0.65 * np.exp(-0.5 * ((freqs - 18.5) / 2.2) ** 2)
        base_psd = 10.0 ** (aper + gauss)
        psd_2d = np.vstack([base_psd * (1.0 + 0.02 * k) for k in range(12)])
        exp_w, flat_w, peaks_w = _fit_sliding_fooof_batch(
            freqs,
            psd_2d,
            (2.0, 55.0),
            3,
            0.1,
            (1.5, 12.0),
            2.0,
            "default",
            None,
        )
        single_out = fit_fooof(
            freqs,
            psd_2d[0],
            f_range=(2.0, 55.0),
            max_n_peaks=3,
            min_peak_height=0.1,
            peak_width_limits=(1.5, 12.0),
            proximity_threshold=2.0,
            aperiodic_mode="fixed",
            opt_model="default",
        )
        single_beta = [
            pk for pk in single_out["peaks"] if 13.0 <= pk["cf"] <= 30.0
        ]
        batch_beta = [pk for pk in peaks_w[0] if 13.0 <= pk["cf"] <= 30.0]
        self.assertTrue(len(single_beta) >= 1)
        self.assertTrue(len(batch_beta) >= 1)
        self.assertAlmostEqual(
            float(batch_beta[0]["cf"]), float(single_beta[0]["cf"]), delta=0.15
        )
        self.assertAlmostEqual(
            float(exp_w[0]), float(single_out["exponent"]), delta=0.05
        )
        self.assertEqual(flat_w.shape[0], 12)
        self.assertEqual(len(peaks_w), 12)

        # 1B. Active channel extraction parity across >12 channels
        view = DataView()
        with patch.object(st, "session_state", {}):
            self.assertFalse(hasattr(view, "resolve_active_channel_filter"))
            all_p = view.extract_all_channel_burst_params(
                "BrainSense Survey_beta_burst", n_channels=16
            )
            self.assertIn("channel_params", all_p)
            self.assertEqual(len(all_p["channel_params"]), 16)

        # 2. FlightRecorder.track_stage + HangWatchdog Zero-PHI trace persistence
        with tempfile.TemporaryDirectory() as tmp_trace_dir:
            with patch.dict(
                os.environ, {"COMMONSENSE_TRACE_DIR": tmp_trace_dir}
            ):
                ss_diag: dict = {}
                rec = FlightRecorder(ss_diag)
                rec.begin_rerun()
                with rec.track_stage(
                    "Patient_John_Doe.fooof_burst",
                    meta={"file": "Percept_John_Doe.json", "n_records": 16},
                    sensitive_terms=("John_Doe", "John"),
                    hang_threshold_sec=0.04,
                ):
                    time.sleep(0.12)

                live_path = Path(tmp_trace_dir) / "live_flight_trace.json"
                hang_matches = list(
                    Path(tmp_trace_dir).glob("last_hang_trace_*.json")
                )
                self.assertEqual(len(hang_matches), 1)
                hang_path = hang_matches[0]
                self.assertTrue(live_path.is_file())
                self.assertTrue(hang_path.is_file())
                raw_hang = hang_path.read_text(encoding="utf-8")
                self.assertNotIn("John_Doe", raw_hang)
                hang_json = json.loads(raw_hang)
                self.assertEqual(
                    hang_json["schema_version"], "commonsense_live_trace_v1"
                )
                self.assertTrue(len(hang_json["python_stack_frames"]) >= 1)
                snap_client = rec.build_client_live_snapshot(is_demo=True)
                self.assertIsNotNone(snap_client["recent_hang_watchdog"])
                self.assertEqual(
                    snap_client["snapshot_phase"], "rerun_complete"
                )
                snap_sb = rec.build_client_live_snapshot(
                    is_demo=True, phase="sidebar_start"
                )
                self.assertEqual(snap_sb["snapshot_phase"], "sidebar_start")

        js_src = (
            APP_DIR / "assets" / "js" / "overflow_tooltip_and_tabs.js"
        ).read_text(encoding="utf-8")
        self.assertNotIn("<", js_src)
        self.assertIn("__dbsOverflowTooltipInstalled", js_src)
        self.assertIn("CommonSense_Live_Activity_Trace.json", js_src)

        # 3. Unified auto-collapsed Data Source & Integrity drawer + badges +
        #    sidebar live trace export button
        app_script = str(APP_DIR / "main.py")
        at = AppTest.from_file(app_script, default_timeout=180)
        at.run()
        self.assertFalse(at.exception)
        landing_md = "\n".join(str(m.value) for m in at.markdown)
        self.assertIn("Local Deployment", landing_md)
        self.assertLess(
            landing_md.index("Chronic Home LFP & aDBS Timeline"),
            landing_md.index("Intuitive visualization, signal processing"),
        )
        landing_drawer = next(
            e
            for e in at.expander
            if "Upload Percept" in str(e.label) or "Load Demo" in str(e.label)
        )
        self.assertTrue(bool(landing_drawer.proto.expanded))

        at.button(key="load_demo_dataset_btn").click().run()
        self.assertFalse(at.exception)
        loaded_md = "\n".join(str(m.value) for m in at.markdown)
        self.assertIn("Local Deployment · Offline Analysis", loaded_md)
        self.assertLess(
            loaded_md.index("Chronic Home LFP & aDBS Timeline"),
            loaded_md.index("Intuitive visualization, signal processing"),
        )
        ds_drawer = next(
            e for e in at.expander if "Data Source & Integrity" in str(e.label)
        )
        self.assertFalse(bool(ds_drawer.proto.expanded))
        self.assertIn(":blue-badge[3 JSON files]", str(ds_drawer.label))
        self.assertIn("TD Recordings Complete]", str(ds_drawer.label))
        self.assertIn(
            ":orange-badge[6 Flagged Recording(s)]", str(ds_drawer.label)
        )
        self.assertIn(
            ":orange-badge[1 Hardware Notice(s)]", str(ds_drawer.label)
        )

        sb_html = "\n".join(str(m.value) for m in at.sidebar.markdown)
        self.assertIn("data-dbs-export-trace='1'", sb_html)
        self.assertIn("data-dbs-flight-payload=", sb_html)

        # Folded critical >4,000 Ω alert inside Data Source & Integrity
        crit_lbl = view.build_data_source_drawer_label(
            file_names=["visit.json"],
            integrity_report={
                "total_td_recordings": 4,
                "complete_td_recordings": 4,
                "flagged_recordings": [],
            },
            triage_report={
                "has_alerts": True,
                "alerts": [
                    {
                        "severity": "critical",
                        "category": "impedance",
                        "title": "Electrode Impedance Alert",
                        "detail": "Open/High (>4,000 Ω): L:1A (6,185 Ω)",
                    }
                ],
            },
        )
        self.assertIn(":green-badge[4/4 TD Recordings Complete]", crit_lbl)
        self.assertIn(":red-badge[1 Critical Alert(s)]", crit_lbl)

        # 4. Subscript typography (HTML <sub> & KaTeX $I_{\text{min}}$) + Legend
        streaming_src = (APP_DIR / "views" / "streaming_view.py").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("I_min", streaming_src)
        self.assertNotIn("I_max", streaming_src)
        self.assertNotIn("Iₘᵢₙ", streaming_src)
        self.assertNotIn("Iₘₐₓ", streaming_src)
        self.assertIn("I<sub>min</sub>", streaming_src)
        self.assertIn("I<sub>max</sub>", streaming_src)
        self.assertIn(r"$I_{\\text{min}}$", streaming_src)

        captured_figs: list = []

        def _capture_plotly(fig, *_a, **_kw):
            captured_figs.append(fig)

        t_vec = np.arange(1000, dtype=float) / 250.0
        sig_alias = np.sin(2.0 * np.pi * 20.0 * t_vec) + 6.0 * np.sin(
            2.0 * np.pi * 70.0 * t_vec
        )
        td_rec = [
            {
                "key": "2025-07-01 10:00:00",
                "ZERO_TWO_LEFT": {
                    "TimeDomainData": sig_alias,
                    "SampleRateInHz": 250.0,
                    "StimRateInHz": 180.0,
                    "PairedLfp": {
                        "rate_hz": 180.0,
                        "points": [
                            {"sample_idx": 0.0, "lfp": 12.0, "ma": 2.0},
                            {"sample_idx": 500.0, "lfp": 10.0, "ma": 2.5},
                        ],
                    },
                },
            }
        ]
        stim_diag = {
            "2025-07-01 10:00:00|ZERO_TWO_LEFT": {
                "applied": True,
                "skip_reason": None,
                "fs_hz": 250.0,
                "stim_rate_hz": 180.0,
                "estimated_period_samples": 250.0 / 180.0,
                "removed_peaks_hz": [69.8, 70.2],
                "attenuation_db": -14.2,
            }
        }
        with (
            patch.object(st, "session_state", {}),
            patch.object(st, "plotly_chart", side_effect=_capture_plotly),
            patch.object(st, "markdown"),
            patch.object(st, "caption"),
            patch.object(st, "metric"),
        ):
            view.display_brainsense_streaming(
                td_rec,
                raw_data=td_rec,
                stim_diagnostics=stim_diag,
                stim_params={"enabled": True, "method": "PARRM"},
                key_prefix="BrainSense Streaming",
            )
        self.assertTrue(len(captured_figs) >= 2)
        psd_fig = captured_figs[1]
        trace_names = [str(t.name or "") for t in psd_fig.data]
        self.assertTrue(any("PARRM Notch (" in n for n in trace_names))
        self.assertTrue(any("Stim Alias (" in n for n in trace_names))
        ann_texts = [
            str(getattr(a, "text", "") or "")
            for a in (psd_fig.layout.annotations or [])
        ]
        self.assertFalse(
            any("PARRM" in t or "Stim Alias" in t for t in ann_texts)
        )

    def test_layout_batch_dsp_bandpass_defaults_and_subscripts(
        self,
    ) -> None:
        """Verify 2D batch DSP parity, defaults, labels, and subscripts."""
        import inspect

        import pywt
        import streamlit as st

        from dsp.primitives import SignalPrimitivesMixin

        # 1. 2D cross-channel batch DSP parity vs 1D single-channel reference
        rng = np.random.default_rng(213)
        fs = 250.0
        sig_mat = rng.standard_normal((6, 1500))
        bp_batch = SignalPrimitivesMixin.bandpass_batch_2d(
            sig_mat, fs, 1.0, 100.0, order=4
        )
        for ch_idx in range(sig_mat.shape[0]):
            bp_ref = SignalPrimitivesMixin.bandpass(
                sig_mat[ch_idx], fs, 1.0, 100.0, order=4
            )
            np.testing.assert_allclose(bp_batch[ch_idx], bp_ref, atol=1e-12)

        freqs_cwt = np.linspace(4.0, 60.0, 12)
        scales_cwt = pywt.frequency2scale("cmor1.5-1.0", freqs_cwt / fs)
        f_b, cwt_batch = DataProcessor._cwt_morlet_magnitude_fft_batch(
            sig_mat, scales_cwt, "cmor1.5-1.0", 1.0 / fs, 0.5 * fs
        )
        for ch_idx in range(sig_mat.shape[0]):
            f_1, cwt_ref = DataProcessor._cwt_morlet_magnitude_fft(
                sig_mat[ch_idx],
                scales_cwt,
                "cmor1.5-1.0",
                1.0 / fs,
                0.5 * fs,
            )
            np.testing.assert_allclose(f_b, f_1, atol=1e-12)
            np.testing.assert_allclose(
                cwt_batch[ch_idx], cwt_ref, rtol=1e-5, atol=1e-5
            )

        # >12 channels must ALL compute without deferral
        td_16 = [
            {
                "key": f"2025-07-01 10:{idx:02d}:00",
                "RecLabel": f"Recording {idx + 1}",
                "ONE_THREE_LEFT": {
                    "TimeDomainData": rng.standard_normal(750),
                    "SampleRateInHz": 250.0,
                },
            }
            for idx in range(16)
        ]
        spec_16 = DataProcessor.prepare_brainsense_timedomain_spectrogram(td_16)
        self.assertEqual(len(spec_16), 16)
        for item in spec_16:
            self.assertFalse(bool(item.get("deferred")))
            self.assertIn("Sxx", item)

        # 2. Concise Rec k · Channel labels (omitting ISO timestamps)
        view = DataView()
        self.assertEqual(
            view._format_channel_tab_label(
                "2025-04-15T10:05:00.000Z", "1-3-Left", "Recording 1"
            ),
            "Rec 1 · 1-3-Left",
        )
        self.assertEqual(
            view._format_channel_tab_label(
                "2025-04-15 10:05:00 | Rec #3", "0-2-Right"
            ),
            "Rec 3 · 0-2-Right",
        )
        self.assertEqual(
            view._format_channel_tab_label(
                "2025-04-15T10:05:00.000Z", "1-3-Left", "2"
            ),
            "Rec 2 · 1-3-Left",
        )

        # 2b. Full-width multiselect tag CSS & zero-iframe FOOOF peak tables
        css_src = (
            APP_DIR / "assets" / "styles" / "clinical_theme.css"
        ).read_text(encoding="utf-8")
        self.assertIn("max-width: calc(100% - 6px) !important;", css_src)
        self.assertNotIn("max-width: calc(50% - 8px) !important;", css_src)
        fooof_view_src = (APP_DIR / "views" / "fooof_bursts_view.py").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("display_readonly_aggrid", fooof_view_src)

        # 3. Default Bandpass Filter (1.0 - 100.0 Hz)
        with (
            patch.object(st, "session_state", {}),
            patch("views.streaming_view.st.expander") as mock_exp,
            patch(
                "views.streaming_view.st.slider",
                side_effect=lambda *_a, **kw: kw["value"],
            ),
        ):
            mock_exp.return_value.__enter__.return_value = None
            mock_exp.return_value.__exit__.return_value = False
            bp_cfg = view.display_bandpass_filter("BrainSense Streaming")
            self.assertEqual(bp_cfg["low_freq"], 1.0)
            self.assertEqual(bp_cfg["high_freq"], 100.0)
            self.assertEqual(bp_cfg["filter_order"], 4)

        ctrl_src = (APP_DIR / "controller.py").read_text(encoding="utf-8")
        self.assertIn('default=["Bandpass Filter"]', ctrl_src)

        # 4. Target Beta Peak folded inside Adjust Stage 1 Parameters
        card_src = inspect.getsource(DataView._render_stage1_fooof_card)
        ctrl_s1_src = inspect.getsource(
            DataView._render_stage1_fooof_parameter_controls
        )
        self.assertNotIn("_render_target_beta_peak_switch", card_src)
        self.assertIn("_render_target_beta_peak_switch", ctrl_s1_src)

        # 5. Zero broken Unicode subscript glyphs across .py, .md, and locales
        forbidden_glyphs = ("Iₘᵢₙ", "Iₘₐₓ", "I₀")
        for py_path in sorted(APP_DIR.rglob("*.py")):
            if "unit_tests" in py_path.parts or ".pixi" in py_path.parts:
                continue
            txt = py_path.read_text(encoding="utf-8")
            for glyph in forbidden_glyphs:
                self.assertNotIn(glyph, txt, f"{glyph} found in {py_path}")
        for md_path in sorted((APP_DIR / "docs").rglob("*.md")):
            txt = md_path.read_text(encoding="utf-8")
            for glyph in forbidden_glyphs:
                self.assertNotIn(glyph, txt, f"{glyph} found in {md_path}")
        for loc_path in sorted((APP_DIR / "assets" / "locales").glob("*.json")):
            txt = loc_path.read_text(encoding="utf-8")
            for glyph in forbidden_glyphs:
                self.assertNotIn(glyph, txt, f"{glyph} found in {loc_path}")

    def test_fragment_report_capture_scope_replaces_in_place(self) -> None:
        """Partial `@st.fragment` reruns splice figures in place without duplication."""
        view = DataView()
        view.reset_report_capture()
        with patch("view.st.plotly_chart", return_value=None):
            # Initial full-page pass: Streaming fragment followed by Impedance
            view._current_report_section = "BrainSense Streaming"
            view._current_report_subsection = "Signal & Spectrum"
            with view.fragment_report_capture_scope(
                "bs_sig_frag", "BrainSense Streaming", "Signal & Spectrum"
            ):
                view._render_and_capture_plotly(
                    go.Figure(layout={"title": "Ch 0-2"}), key="ch02"
                )

            view._current_report_section = "Impedance"
            view._current_report_subsection = "Multi-Visit Matrix"
            view._render_and_capture_plotly(
                go.Figure(layout={"title": "Impedance Heatmap"}), key="imp_mat"
            )

            self.assertEqual(len(view._captured_report_figures), 2)

            # Partial @st.fragment rerun #1 & #2 while _current_report_section
            # is still stuck on "Impedance" from the end of the full-page pass:
            for ch_title, ch_key in (
                ("Ch 1-3", "ch13"),
                ("Ch 0-3", "ch03"),
            ):
                with view.fragment_report_capture_scope(
                    "bs_sig_frag", "BrainSense Streaming", "Signal & Spectrum"
                ):
                    view._render_and_capture_plotly(
                        go.Figure(layout={"title": ch_title}), key=ch_key
                    )

            captured = view._captured_report_figures
            self.assertEqual(len(captured), 2)
            self.assertEqual(captured[0]["section"], "BrainSense Streaming")
            self.assertEqual(captured[0]["subsection"], "Signal & Spectrum")
            self.assertEqual(captured[0]["key"], "ch03")
            self.assertEqual(captured[1]["section"], "Impedance")
            self.assertEqual(captured[1]["key"], "imp_mat")
            self.assertEqual(view._current_report_section, "Impedance")

    def test_timeline_mixed_timezone_and_malformed_timestamps(
        self,
    ) -> None:
        """Timeline resolvers safely normalize mixed UTC/naive/malformed ISO dates."""
        from dsp.timeline import TimelineProcessor

        mixed_json = {
            "GroupHistory": [
                {
                    "SessionDate": "2026-03-01T08:00:00",  # offset-naive
                    "Groups": [
                        {
                            "GroupId": "GroupIdDef.GROUP_A",
                            "ActiveGroup": True,
                            "ProgramSettings": {
                                "SensingChannel": [
                                    {
                                        "HemisphereLocation": "Left",
                                        "AdaptiveTherapyStatus": "RUNNING",
                                        "UpperLfpThreshold": 1200,
                                        "LowerLfpThreshold": 600,
                                    }
                                ]
                            },
                        }
                    ],
                },
                {
                    "SessionDate": "2026-03-01T12:00:00Z",  # UTC-aware Z
                    "Groups": [
                        {
                            "GroupId": "GroupIdDef.GROUP_B",
                            "ActiveGroup": True,
                        }
                    ],
                },
                {"SessionDate": "NOT_AN_ISO_DATE", "Groups": []},
            ],
            "DiagnosticData": {
                "EventLogs": [
                    {
                        "ParameterTrendId": "ParameterTrendIdDef.ActiveGroup",
                        "DateTime": "2026-03-01T10:00:00Z",
                        "OldGroupId": "GroupIdDef.GROUP_A",
                        "NewGroupId": "GroupIdDef.GROUP_B",
                    },
                    {
                        "ParameterTrendId": "ParameterTrendIdDef.ActiveGroup",
                        "DateTime": "2026-03-01T14:00:00",  # offset-naive
                        "NewGroupId": "GroupIdDef.GROUP_C",
                    },
                    {
                        "ParameterTrendId": "ParameterTrendIdDef.AdbsEnable",
                        "DateTime": "2026-03-01T09:00:00",
                        "AdbsStatus": "OFF",
                    },
                    {
                        "ParameterTrendId": "ParameterTrendIdDef.AdbsEnable",
                        "DateTime": "2026-03-01T11:00:00+00:00",
                        "AdbsStatus": "ON",
                    },
                ]
            },
        }
        gid_res = TimelineProcessor.build_active_group_resolver(mixed_json)
        self.assertEqual(gid_res("2026-03-01T09:00:00Z"), "GroupIdDef.GROUP_A")
        self.assertEqual(gid_res("2026-03-01T11:00:00"), "GroupIdDef.GROUP_B")
        self.assertEqual(gid_res("2026-03-01T15:00:00Z"), "GroupIdDef.GROUP_C")
        self.assertEqual(gid_res("MALFORMED_TIMESTAMP"), "GroupIdDef.GROUP_A")

        adbs_res = TimelineProcessor.build_adbs_enable_resolver(mixed_json)
        self.assertIs(adbs_res("2026-03-01T09:30:00Z"), False)
        self.assertIs(adbs_res("2026-03-01T11:30:00"), True)
        self.assertIsNone(adbs_res("MALFORMED_TIMESTAMP"))

        node_res = TimelineProcessor.build_group_node_resolver(
            mixed_json, "GroupIdDef.GROUP_A", "Left"
        )
        self.assertIsNotNone(node_res("2026-03-01T09:00:00Z"))
        self.assertIsNotNone(node_res("MALFORMED_TIMESTAMP"))

        tl_data = {
            "HemisphereLocationDef.Left": {
                "g0": [
                    {"DateTime": "2026-03-01T09:00:00", "LFP": 500.0},
                    {"DateTime": "2026-03-01T09:10:00Z", "LFP": 520.0},
                    {"DateTime": "CORRUPT_TS", "LFP": 540.0},
                ]
            }
        }
        tl_out = TimelineProcessor.prepare_lfp_plot_data(
            tl_data, raw_json=mixed_json
        )
        self.assertEqual(len(tl_out), 1)
        self.assertEqual(len(tl_out[0]["DateTime"]), 2)

        tl_thresh_out = TimelineProcessor.prepare_lfp_plot_data(
            tl_data,
            active_threshold=[
                {
                    "HemisphereLocation": "Left",
                    "SessionDate": None,
                    "UpperLfpThreshold": 1100,
                    "LowerLfpThreshold": 500,
                },
                {
                    "HemisphereLocation": "Left",
                    "SessionDate": "2026-03-01T09:05:00Z",
                    "UpperLfpThreshold": 1300,
                    "LowerLfpThreshold": 700,
                },
            ],
        )
        self.assertEqual(len(tl_thresh_out), 1)
        self.assertEqual(
            tl_thresh_out[0]["UpperLfpThresholdSequence"], [1300, 1300]
        )

    def test_dsp_cache_arrays_frozen_and_webhook_hardened(self) -> None:
        """DSP LRU cache freezes NumPy arrays read-only & webhook locks/sanitizes."""
        from collections import OrderedDict

        from dsp.primitives import SignalPrimitivesMixin

        test_cache: OrderedDict = OrderedDict()
        payload = {
            "freqs": np.linspace(1.0, 50.0, 32),
            "nested": (np.ones((4, 4), dtype=np.float64),),
        }
        SignalPrimitivesMixin._cache_put(test_cache, "k1", payload)
        fetched = SignalPrimitivesMixin._cache_get(test_cache, "k1")
        self.assertFalse(fetched["freqs"].flags.writeable)
        self.assertFalse(fetched["nested"][0].flags.writeable)
        with self.assertRaises(ValueError):
            fetched["freqs"][0] = -999.0

        gs_src = (
            APP_DIR / "tools" / "google_apps_script_bug_webhook.gs"
        ).read_text(encoding="utf-8")
        self.assertIn("LockService.getScriptLock()", gs_src)
        self.assertIn("function _sanitizeUntrustedMarkdown(", gs_src)

    def test_closed_loop_amp_output_coupling_and_hysteresis_latch(self) -> None:
        """Verify 10-min mA output coupling, Imin/Imax pinning, latch & i18n."""
        import streamlit as st

        from core.i18n import KEY_UI_LANG
        from core.report_exporter import ClinicalReportExporter
        from dsp.timeline import TimelineProcessor

        # 1. _extract_hemi_amp_limits_from_ps edge cases (Programs[0] fallback,
        #    missing hemisphere dict, and degenerate u_lim == l_lim rejection)
        ps_prog_fb = {
            "SensingChannel": [
                {"HemisphereLocation": "HemisphereLocationDef.Right"}
            ],
            "LeftHemisphere": {
                "Programs": [
                    {
                        "LowerLimitInMilliAmps": 1.8,
                        "UpperLimitInMilliAmps": 3.8,
                    }
                ]
            },
        }
        self.assertEqual(
            TimelineProcessor._extract_hemi_amp_limits_from_ps(
                ps_prog_fb, "Left"
            ),
            (3.8, 1.8),
        )
        ps_degen = {
            "SensingChannel": [
                {
                    "HemisphereLocation": "HemisphereLocationDef.Left",
                    "LowerLimitInMilliAmps": 2.5,
                    "UpperLimitInMilliAmps": 2.5,
                }
            ]
        }
        self.assertEqual(
            TimelineProcessor._extract_hemi_amp_limits_from_ps(
                ps_degen, "Left"
            ),
            (None, None),
        )

        # 2. Real 3-visit longitudinal Percept JSON: ceiling latch on V3 Left,
        #    active modulation on V3 Right, and zero fabricated pinning on V1 cDBS
        demo_files = sorted((APP_DIR / "demo_data").glob("demo_visit*.json"))
        dm = DataModel()
        dm.load_and_process_multi(
            [f.read_bytes() for f in demo_files], [f.name for f in demo_files]
        )
        tl_data = dm.get_data("LFP Timeline")
        res = DataProcessor.compute_threshold_zone_residency(tl_data)

        left_c = res["hemispheres"]["Left"]["amp_coupling"]
        right_c = res["hemispheres"]["Right"]["amp_coupling"]
        self.assertTrue(left_c["available"])
        self.assertEqual(left_c["limits_source"], "hardware_limits")
        self.assertEqual(left_c["lower_limit_ma"], 2.5)
        self.assertEqual(left_c["upper_limit_ma"], 4.0)
        self.assertGreater(left_c["awake_pct_at_imax"], 75.0)
        self.assertLess(left_c["sleep_reduction_pct"], -15.0)
        self.assertEqual(left_c["latch_state"], "ceiling_latch")
        self.assertIn("Ceiling-dominant output", left_c["coupling_note"])

        self.assertEqual(right_c["limits_source"], "hardware_limits")
        self.assertEqual(right_c["lower_limit_ma"], 1.3)
        self.assertEqual(right_c["upper_limit_ma"], 2.5)
        self.assertEqual(right_c["latch_state"], "active_modulation")
        self.assertEqual(right_c["coupling_note"], "")

        res_v1 = DataProcessor.compute_threshold_zone_residency(
            tl_data,
            x_range=("2025-01-08T00:00:00Z", "2025-01-15T23:59:59Z"),
        )
        v1_left_c = res_v1["hemispheres"]["Left"]["amp_coupling"]
        self.assertEqual(v1_left_c["limits_source"], "none")
        self.assertIsNone(v1_left_c["awake_pct_at_imax"])
        self.assertIsNone(v1_left_c["awake_pct_at_imin"])
        self.assertEqual(v1_left_c["latch_state"], "open_or_projected")

        # 3. Hysteresis floor latch + daytime-only (no night mA bins)
        dts_day = [
            f"2025-07-10T{9 + (i // 2):02d}:{(i % 2) * 30:02d}:00Z"
            for i in range(10)
        ]
        floor_tl = [
            {
                "Hemisphere": "Left",
                "DateTime": dts_day,
                "LFP": [
                    350.0,
                    600.0,
                    620.0,
                    640.0,
                    650.0,
                    660.0,
                    670.0,
                    680.0,
                    700.0,
                    360.0,
                ],
                "Amplitude": [1.50] * 9 + [2.20],
                "UpperLfpThresholdSequence": [1000.0] * 10,
                "LowerLfpThresholdSequence": [400.0] * 10,
                "UpperAmpLimitSequence": [3.50] * 10,
                "LowerAmpLimitSequence": [1.50] * 10,
                "AdaptiveModeSequence": ["Dual Threshold (256-pt FFT)"] * 10,
            }
        ]
        res_floor = DataProcessor.compute_threshold_zone_residency(floor_tl)
        fl_c = res_floor["hemispheres"]["Left"]["amp_coupling"]
        self.assertEqual(fl_c["latch_state"], "floor_latch")
        self.assertIn("Floor-dominant output", fl_c["coupling_note"])
        self.assertIsNone(fl_c["sleep_mean_ma"])
        self.assertIsNone(fl_c["sleep_reduction_pct"])

        # 4. Nocturnal-only windows (with & without hardware limits) + flat-row schema
        #    + missing Amplitude (`available == False`)
        dts_night = [f"2025-07-10T0{1 + i}:00:00Z" for i in range(4)]
        night_hw_tl = [
            {
                "Hemisphere": "Left",
                "DateTime": dts_night,
                "LFP": [250.0, 260.0, 270.0, 280.0],
                "Amplitude": [1.5, 1.5, 2.5, 2.5],
                "UpperLfpThresholdSequence": [800.0] * 4,
                "LowerLfpThresholdSequence": [400.0] * 4,
                "UpperAmpLimitSequence": [2.5] * 4,
                "LowerAmpLimitSequence": [1.5] * 4,
                "AdaptiveModeSequence": ["Dual Threshold (256-pt FFT)"] * 4,
            },
            {
                "Hemisphere": "Right",
                "DateTime": dts_night,
                "LFP": [300.0, 310.0, 320.0, 330.0],
                "Amplitude": [2.0, 2.0, 2.1, 2.1],
            },
        ]
        res_night = DataProcessor.compute_threshold_zone_residency(night_hw_tl)
        self.assertIsNone(
            res_night["hemispheres"]["Left"]["amp_coupling"]["awake_mean_ma"]
        )
        self.assertIsNone(
            res_night["hemispheres"]["Left"]["amp_coupling"][
                "awake_pct_at_imax"
            ]
        )
        self.assertEqual(
            res_night["hemispheres"]["Right"]["amp_coupling"]["limits_source"],
            "none",
        )

        flat_rows = [
            {
                "DateTime": f"2025-07-10T{8 + i * 5:02d}:00:00Z",
                "Left_LFP": 500.0 + 20.0 * i,
                "Left_Amplitude": 2.4,
                "Left_Upper_Threshold": 800.0,
                "Left_Lower_Threshold": 300.0,
                "Left_Upper_Amp_Limit": 3.0,
                "Left_Lower_Amp_Limit": 1.5,
            }
            for i in range(4)
        ]
        res_flat = DataProcessor.compute_threshold_zone_residency(flat_rows)
        self.assertEqual(
            res_flat["hemispheres"]["Left"]["amp_coupling"]["limits_source"],
            "hardware_limits",
        )

        no_amp_tl = [
            {
                "Hemisphere": "Left",
                "DateTime": dts_day[:4],
                "LFP": [400.0, 420.0, 440.0, 460.0],
            }
        ]
        res_no_amp = DataProcessor.compute_threshold_zone_residency(no_amp_tl)
        self.assertFalse(
            res_no_amp["hemispheres"]["Left"]["amp_coupling"]["available"]
        )

        # 5. UI HTML cards + EMR notes across EN / DE / ZH & CVD mode
        html_v3 = DataView._build_bilateral_residency_html(
            res["hemispheres"], colorblind_safe=True
        )
        self.assertIn("dbs-residency-amp-box", html_v3)
        self.assertIn("dbs-residency-latch-alert", html_v3)
        self.assertIn("I<sub>min</sub>", html_v3)
        self.assertIn("dbs-residency-amp-val--saving", html_v3)

        html_floor = DataView._build_bilateral_residency_html(
            res_floor["hemispheres"], colorblind_safe=False
        )
        self.assertIn("No night mA bins", html_floor)

        html_night = DataView._build_bilateral_residency_html(
            res_night["hemispheres"], colorblind_safe=False
        )
        self.assertIn("24h Mean", html_night)
        self.assertIn("No awake mA bins", html_night)

        html_cdbs = DataView._build_unconfigured_cdbs_residency_html(
            res_v1["hemispheres"], {}, colorblind_safe=False
        )
        self.assertIn("Awake mA Range", html_cdbs)
        self.assertIn("dbs-residency-amp-val--neutral", html_cdbs)

        html_empty_amp = DataView._build_bilateral_residency_html(
            res_no_amp["hemispheres"], colorblind_safe=False
        )
        self.assertNotIn("dbs-residency-amp-box", html_empty_amp)

        prev_lang = st.session_state.get(KEY_UI_LANG)
        try:
            st.session_state[KEY_UI_LANG] = "de"
            html_de = DataView._build_bilateral_residency_html(
                res["hemispheres"], colorblind_safe=False
            )
            self.assertIn("Stimulationsausgangs-Kopplung (mA)", html_de)
            st.session_state[KEY_UI_LANG] = "zh"
            html_zh = DataView._build_bilateral_residency_html(
                res["hemispheres"], colorblind_safe=False
            )
            self.assertIn("刺激电流输出耦合 (mA)", html_zh)
        finally:
            if prev_lang is None:
                st.session_state.pop(KEY_UI_LANG, None)
            else:
                st.session_state[KEY_UI_LANG] = prev_lang

        res_v1_tl = [
            {
                "Hemisphere": "Left",
                "DateTime": dts_day[:4],
                "LFP": [400.0, 420.0, 440.0, 460.0],
                "Amplitude": [3.0, 3.0, 3.0, 3.0],
            }
        ]
        for tl_case in (
            tl_data,
            floor_tl,
            night_hw_tl,
            res_v1_tl,
            no_amp_tl,
        ):
            emr_legacy = DataProcessor.generate_clinical_emr_note_summary(
                model=dm,
                export_context={
                    "precomputed_plot_data": {
                        "LFP Timeline": {"lfp_log_plot_data": tl_case}
                    }
                },
            )
            self.assertIn("CHRONIC LFP TIMELINE", emr_legacy["emr_plain_text"])
            for lang_code in ("EN", "DE", "ZH"):
                note_s = ClinicalReportExporter.generate_emr_clinical_note(
                    dm,
                    export_context={
                        "precomputed_plot_data": {"lfp_timeline": tl_case}
                    },
                    lang=lang_code,
                )
                self.assertTrue(len(note_s) > 50)

    def test_mixed_cdbs_adbs_stratified_residency_and_amp_coupling(self):
        """Verify mixed cDBS + aDBS duty-cycle, awake sub-bout & mA split."""
        import streamlit as st
        from core.i18n import KEY_UI_LANG
        from dsp.timeline import TimelineProcessor
        from views.timeline_view import DataView

        dts_day = [
            f"2026-03-15T{10 + (idx // 6):02d}:{(idx % 6) * 10:02d}:00Z"
            for idx in range(8)
        ]
        # 4 open-loop cDBS bins (3.20 mA, NaN thresholds/limits) +
        # 4 closed-loop aDBS bins modulating 1.20..2.80 mA (mean 2.00 mA)
        mixed_mod_tl = [
            {
                "Hemisphere": "Left",
                "DateTime": dts_day,
                "LFP": [900.0, 920.0, 940.0, 960.0, 350.0, 500.0, 520.0, 750.0],
                "Amplitude": [3.2, 3.2, 3.2, 3.2, 1.2, 2.0, 2.0, 2.8],
                "UpperLfpThresholdSequence": [
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                    700.0,
                    700.0,
                    700.0,
                    700.0,
                ],
                "LowerLfpThresholdSequence": [
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                    400.0,
                    400.0,
                    400.0,
                    400.0,
                ],
                "UpperAmpLimitSequence": [
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                    2.8,
                    2.8,
                    2.8,
                    2.8,
                ],
                "LowerAmpLimitSequence": [
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                    1.2,
                    1.2,
                    1.2,
                    1.2,
                ],
                "AdaptiveModeSequence": [
                    "OPEN_LOOP",
                    "OPEN_LOOP",
                    "OPEN_LOOP",
                    "OPEN_LOOP",
                    "Dual Threshold (256-pt FFT)",
                    "Dual Threshold (256-pt FFT)",
                    "Dual Threshold (256-pt FFT)",
                    "Dual Threshold (256-pt FFT)",
                ],
            }
        ]

        # 1. Default Synced scope isolates ONLY the active aDBS epoch
        res_sync = TimelineProcessor.compute_threshold_zone_residency(
            mixed_mod_tl, explicit_window=False
        )
        lh_sync = res_sync["hemispheres"]["Left"]
        self.assertEqual(lh_sync["operating_regime"], "closed_loop_adbs")
        self.assertEqual(lh_sync["adbs_duty_cycle_pct"], 100.0)
        self.assertEqual(lh_sync["n_closed_loop_bins"], 4)
        self.assertEqual(lh_sync["n_open_loop_bins"], 0)

        # 2. Explicit mixed window stratifies cDBS vs aDBS & detects modulation
        res_mix = TimelineProcessor.compute_threshold_zone_residency(
            mixed_mod_tl, explicit_window=True
        )
        lh_mix = res_mix["hemispheres"]["Left"]
        self.assertEqual(lh_mix["operating_regime"], "mixed_cdbs_adbs")
        self.assertEqual(lh_mix["adbs_duty_cycle_pct"], 50.0)
        self.assertEqual(lh_mix["contemporaneous_awake"]["n_samples"], 4)
        self.assertAlmostEqual(
            lh_mix["contemporaneous_awake"]["pct_between"], 50.0
        )
        ac_mix = lh_mix["amp_coupling"]
        self.assertAlmostEqual(ac_mix["adbs_awake_mean_ma"], 2.00)
        self.assertAlmostEqual(ac_mix["cdbs_awake_mean_ma"], 3.20)
        self.assertEqual(ac_mix["latch_state"], "mixed_modulation")

        html_en = DataView._build_bilateral_residency_html(
            res_mix["hemispheres"], colorblind_safe=False
        )
        self.assertIn("Mixed window split: Adaptive ON 50.0%", html_en)
        self.assertIn("Awake closed-loop aDBS residency:", html_en)
        self.assertIn("aDBS 2.00 · cDBS 3.20 mA", html_en)

        prev_lang = st.session_state.get(KEY_UI_LANG)
        try:
            st.session_state[KEY_UI_LANG] = "de"
            html_de = DataView._build_bilateral_residency_html(
                res_mix["hemispheres"], colorblind_safe=False
            )
            self.assertIn("Gemischtes Zeitfenster: Adaptive EIN 50.0%", html_de)
            self.assertIn("Geschlossene Wach-aDBS-Verweildauer:", html_de)
            st.session_state[KEY_UI_LANG] = "zh"
            html_zh = DataView._build_bilateral_residency_html(
                res_mix["hemispheres"], colorblind_safe=False
            )
            self.assertIn("混合时间窗占比：自适应开启 50.0%", html_zh)
            self.assertIn("日间清醒闭环 aDBS 驻留：", html_zh)
        finally:
            if prev_lang is None:
                st.session_state.pop(KEY_UI_LANG, None)
            else:
                st.session_state[KEY_UI_LANG] = prev_lang

        # 3. Explicit mixed window where aDBS sub-bout is ceiling-latched
        mixed_latch_tl = [
            {
                **mixed_mod_tl[0],
                "LFP": [900.0, 920.0, 940.0, 960.0, 500.0, 520.0, 540.0, 750.0],
                "Amplitude": [3.2, 3.2, 3.2, 3.2, 2.8, 2.8, 2.8, 2.8],
            }
        ]
        res_latch = TimelineProcessor.compute_threshold_zone_residency(
            mixed_latch_tl, explicit_window=True
        )
        self.assertEqual(
            res_latch["hemispheres"]["Left"]["amp_coupling"]["latch_state"],
            "ceiling_latch",
        )

        # 4. Night-only mixed window (01:00..02:10) -> no awake sub-bout samples
        dts_night = [
            f"2026-03-15T{1 + (idx // 6):02d}:{(idx % 6) * 10:02d}:00Z"
            for idx in range(8)
        ]
        mixed_night_tl = [{**mixed_mod_tl[0], "DateTime": dts_night}]
        res_mnight = TimelineProcessor.compute_threshold_zone_residency(
            mixed_night_tl, explicit_window=True
        )
        lh_mn = res_mnight["hemispheres"]["Left"]
        self.assertEqual(lh_mn["contemporaneous_awake"]["n_samples"], 0)
        self.assertIsNone(lh_mn["amp_coupling"]["adbs_awake_mean_ma"])
        self.assertIsNone(lh_mn["amp_coupling"]["cdbs_awake_mean_ma"])
        self.assertEqual(
            lh_mn["amp_coupling"]["latch_state"], "open_or_projected"
        )
        html_mn = DataView._build_bilateral_residency_html(
            res_mnight["hemispheres"], colorblind_safe=False
        )
        self.assertIn("Mixed window split: Adaptive ON 50.0%", html_mn)
        self.assertIn("Contemporaneous per-epoch hardware residency:", html_mn)

        # 5. Reprogrammed multi-epoch closed-loop aDBS HTML note check
        reprog_tl = [
            {
                "Hemisphere": "Left",
                "DateTime": dts_day,
                "LFP": [450.0] * 4 + [550.0] * 4,
                "Amplitude": [2.0] * 8,
                "UpperLfpThresholdSequence": [600.0] * 4 + [750.0] * 4,
                "LowerLfpThresholdSequence": [350.0] * 4 + [450.0] * 4,
                "UpperAmpLimitSequence": [2.8] * 8,
                "LowerAmpLimitSequence": [1.2] * 8,
                "AdaptiveModeSequence": ["Dual Threshold (256-pt FFT)"] * 8,
            }
        ]
        res_reprog = TimelineProcessor.compute_threshold_zone_residency(
            reprog_tl, explicit_window=True
        )
        self.assertEqual(
            res_reprog["hemispheres"]["Left"]["operating_regime"],
            "reprogrammed_closed_loop_adbs",
        )
        html_reprog = DataView._build_bilateral_residency_html(
            res_reprog["hemispheres"], colorblind_safe=False
        )
        self.assertIn(
            "Contemporaneous per-epoch hardware residency:", html_reprog
        )

        # 6. Verify EN/DE/ZH labels for Match Timeline & Monopolar Review pills
        from core.i18n import get_ui_lang, set_ui_lang

        dv_lbl = DataView()
        leg_ss = {"clinical_visit_preset_mode": "Initial Monopolar Review"}
        with patch.object(st, "session_state", leg_ss):
            dv_lbl.display_clinical_visit_presets(
                ["Impedance", "BrainSense Survey"]
            )
        self.assertEqual(
            leg_ss["clinical_visit_preset_mode"], "Monopolar Review"
        )
        prev_lang = get_ui_lang()
        seen_preset_fmt: list[str] = []
        seen_win_fmt: list[str] = []
        orig_seg = st.segmented_control

        def _cap_seg(*args, **kwargs):
            fmt = kwargs.get("format_func", str)
            opts = list(kwargs.get("options") or [])
            key_s = str(kwargs.get("key") or "")
            if key_s == "clinical_visit_preset_mode":
                seen_preset_fmt.extend(str(fmt(o)) for o in opts)
            elif key_s.endswith("_win_scope_cat"):
                seen_win_fmt.extend(str(fmt(o)) for o in opts)
            return orig_seg(*args, **kwargs)

        try:
            for lc, exp_preset_lbl, exp_match_lbl in (
                ("en", "Monopolar Review", "Match Timeline"),
                ("de", "Monopolare Kontaktprüfung", "Wie Zeitachse"),
                ("zh", "单极程控筛查", "跟随时间轴"),
            ):
                seen_preset_fmt.clear()
                seen_win_fmt.clear()
                with (
                    patch.object(st, "session_state", {}),
                    patch.object(st, "segmented_control", side_effect=_cap_seg),
                ):
                    set_ui_lang(lc)
                    dv_lbl.display_clinical_visit_presets(
                        ["Impedance", "BrainSense Survey"]
                    )
                    dv_lbl.display_adbs_threshold_residency_panel(
                        mixed_mod_tl, key=f"mt_lbl_{lc}"
                    )
                self.assertIn(exp_preset_lbl, seen_preset_fmt)
                self.assertNotIn("Initial Monopolar Review", seen_preset_fmt)
                self.assertIn(exp_match_lbl, seen_win_fmt)
                self.assertNotIn("Synced", seen_win_fmt)
        finally:
            set_ui_lang(prev_lang)

    def test_mid_episode_point_by_point_imax_day_night_bar_and_amp_limits(self):
        """Verify point-by-point Imax(t) coupling, safety note, night bar,
        wide-deadband guard, and Chart Layer Imin/Imax rails."""
        from datetime import datetime, timedelta, timezone
        from pathlib import Path

        import streamlit as st
        from dsp.timeline import TimelineProcessor

        demo_dir = Path(__file__).resolve().parent.parent / "demo_data"
        # 1. Mid-episode Imax reprogramming (3.30 -> 2.80 mA halfway through)
        # Epoch 1 (10 awake bins): 8x 2.80 mA (Modulating under 3.30!),
        #   2x 3.30 mA (At Imax = 20.0%). Plus 2 night bins.
        # Epoch 2 (10 awake bins): 8x 2.80 mA (At Imax = 80.0% under 2.80!),
        #   2x 1.80 mA (Modulating). Combined awake At Imax MUST equal 50.0%.
        dts_ep1_night = [
            "2025-04-05T02:00:00Z",
            "2025-04-05T02:10:00Z",
        ]
        dts_ep1_day = [
            f"2025-04-05T{8 + (i // 6):02d}:{(i % 6) * 10:02d}:00Z"
            for i in range(10)
        ]
        dts_ep2_day = [
            f"2025-04-06T{10 + (i // 6):02d}:{(i % 6) * 10:02d}:00Z"
            for i in range(10)
        ]
        dts_all = dts_ep1_night + dts_ep1_day + dts_ep2_day
        lfp_all = (
            [200.0, 600.0]  # night: 50% Below, 50% Hold, 0% Above
            + [
                200.0,
                200.0,
                600.0,
                600.0,
                600.0,
                600.0,
                600.0,
                600.0,
                1200.0,
                1200.0,
            ]
            + [
                200.0,
                200.0,
                600.0,
                600.0,
                600.0,
                600.0,
                600.0,
                600.0,
                1200.0,
                1200.0,
            ]
        )
        amp_all = (
            [1.30, 1.30] + [2.80] * 8 + [3.30] * 2 + [2.80] * 8 + [1.80] * 2
        )
        u_amp_all = [3.30] * 12 + [2.80] * 10
        l_amp_all = [1.30] * 22
        tl_mid = [
            {
                "Hemisphere": "Right",
                "DateTime": dts_all,
                "LFP": lfp_all,
                "Amplitude": amp_all,
                "UpperLfpThresholdSequence": [1000.0] * 22,
                "LowerLfpThresholdSequence": [400.0] * 22,
                "UpperAmpLimitSequence": u_amp_all,
                "LowerAmpLimitSequence": l_amp_all,
                "AdaptiveModeSequence": ["DUAL_THRESHOLD_DIRECT"] * 22,
            }
        ]
        res_mid = TimelineProcessor.compute_threshold_zone_residency(
            tl_mid, explicit_window=True
        )
        rh = res_mid["hemispheres"]["Right"]
        ac = rh["amp_coupling"]
        self.assertTrue(ac["limits_reprogrammed"])
        self.assertEqual(ac["lower_limit_ma"], 1.3)
        self.assertEqual(ac["upper_limit_ma"], 2.8)
        self.assertAlmostEqual(ac["awake_pct_at_imax"], 50.0, places=1)
        self.assertEqual(ac["n_bins_above_imax"], 0)
        self.assertEqual(ac["limit_provenance_note"], "")
        self.assertEqual(len(ac["limit_epochs"]), 2)
        self.assertAlmostEqual(
            ac["limit_epochs"][0]["pct_at_imax_awake"], 20.0, places=1
        )
        self.assertAlmostEqual(
            ac["limit_epochs"][1]["pct_at_imax_awake"], 80.0, places=1
        )
        html_mid = DataView._build_bilateral_residency_html(
            res_mid["hemispheres"], colorblind_safe=False
        )
        self.assertIn(
            "I<sub>min</sub> 1.30 · I<sub>max</sub> 3.30 → 2.80 mA", html_mid
        )
        self.assertIn("dbs-residency-epoch-note", html_mid)
        self.assertIn("Limit reprogrammed:", html_mid)
        self.assertIn("dbs-residency-paired-bars", html_mid)
        self.assertIn("dbs-residency-bar-row", html_mid)
        self.assertIn("dbs-residency-seg--zero", html_mid)
        self.assertIn("Night 50.0%", html_mid)
        self.assertIn("Night 0.0%", html_mid)
        self.assertNotIn("Signal Pattern:", html_mid)

        # 2. Night-only first limit epoch + both Imin & Imax change + Rule 3
        #    incomplete GroupHistory safety fallback (observed 3.30 > logged 2.80)
        tl_over = [
            {
                "Hemisphere": "Left",
                "DateTime": [
                    "2025-04-05T01:00:00Z",
                    "2025-04-05T01:10:00Z",
                    "2025-04-05T10:00:00Z",
                    "2025-04-05T10:10:00Z",
                    "2025-04-05T10:20:00Z",
                    "2025-04-05T10:30:00Z",
                ],
                "LFP": [200.0, 220.0, 600.0, 610.0, 620.0, 630.0],
                "Amplitude": [1.0, 1.0, 3.30, 2.80, 2.50, 2.50],
                "UpperLfpThresholdSequence": [1000.0] * 6,
                "LowerLfpThresholdSequence": [400.0] * 6,
                "UpperAmpLimitSequence": [2.60, 2.60, 2.80, 2.80, 2.80, 2.80],
                "LowerAmpLimitSequence": [1.00, 1.00, 1.30, 1.30, 1.30, 1.30],
                "AdaptiveModeSequence": ["DUAL_THRESHOLD_DIRECT"] * 6,
            }
        ]
        res_over = TimelineProcessor.compute_threshold_zone_residency(
            tl_over, explicit_window=True
        )
        ac_over = res_over["hemispheres"]["Left"]["amp_coupling"]
        self.assertEqual(ac_over["upper_limit_ma"], 2.8)
        self.assertEqual(ac_over["observed_peak_above_imax"], 3.3)
        self.assertEqual(ac_over["n_bins_above_imax"], 1)
        self.assertIn("3.30 mA", ac_over["limit_provenance_note"])
        self.assertIsNone(ac_over["limit_epochs"][0]["pct_at_imax_awake"])
        html_over = DataView._build_bilateral_residency_html(
            res_over["hemispheres"], colorblind_safe=True
        )
        self.assertIn("dbs-residency-prov-note", html_over)
        self.assertIn("Limit Provenance:", html_over)
        self.assertIn(
            "I<sub>min</sub> 1.00 → 1.30 · I<sub>max</sub> 2.60 → 2.80 mA",
            html_over,
        )

        # 2b. Only Imin reprogrammed (1.00 -> 1.30 mA) while Imax stays 2.80 mA
        tl_imin_only = [
            {
                **tl_over[0],
                "Amplitude": [1.0, 1.0, 2.60, 2.50, 2.40, 2.40],
                "UpperAmpLimitSequence": [2.80] * 6,
            }
        ]
        res_imin_only = TimelineProcessor.compute_threshold_zone_residency(
            tl_imin_only, explicit_window=True
        )
        html_imin_only = DataView._build_bilateral_residency_html(
            res_imin_only["hemispheres"], colorblind_safe=False
        )
        self.assertIn(
            "I<sub>min</sub> 1.00 → 1.30 · I<sub>max</sub> 2.80 mA",
            html_imin_only,
        )

        # 3. Wide Deadband (Hold >= 85%) guard: flat vs. active modulation vs.
        #    projected regime, plus daytime-only (0 sleep bins) bar fallback
        dts_day10 = [
            f"2025-04-05T{9 + (i // 6):02d}:{(i % 6) * 10:02d}:00Z"
            for i in range(10)
        ]
        tl_hold_flat = [
            {
                "Hemisphere": "Left",
                "DateTime": dts_day10,
                "LFP": [600.0] * 9 + [1100.0],  # 90% Hold
                "Amplitude": [3.20] * 10,  # flat mid-band mA -> minimal mod
                "UpperLfpThresholdSequence": [1000.0] * 10,
                "LowerLfpThresholdSequence": [400.0] * 10,
                "UpperAmpLimitSequence": [4.0] * 10,
                "LowerAmpLimitSequence": [2.5] * 10,
                "AdaptiveModeSequence": ["DUAL_THRESHOLD_DIRECT"] * 10,
            }
        ]
        res_hf = TimelineProcessor.compute_threshold_zone_residency(
            tl_hold_flat, explicit_window=True
        )
        self.assertIn(
            "Minimal mA modulation observed",
            res_hf["hemispheres"]["Left"]["clinical_guidance"],
        )
        html_no_sleep = DataView._build_bilateral_residency_html(
            res_hf["hemispheres"], colorblind_safe=False
        )
        self.assertIn("dbs-residency-bar--empty", html_no_sleep)
        self.assertIn("No night bins", html_no_sleep)
        self.assertIn("Night —", html_no_sleep)
        self.assertIn("Signal Pattern:", html_no_sleep)

        tl_hold_mod = [
            {
                **tl_hold_flat[0],
                "Amplitude": [2.6, 2.9, 3.2, 3.5, 3.7, 3.1, 2.8, 3.4, 3.6, 3.9],
            }
        ]
        res_hm = TimelineProcessor.compute_threshold_zone_residency(
            tl_hold_mod, explicit_window=True
        )
        self.assertIn(
            "High 10-min hold-zone occupancy",
            res_hm["hemispheres"]["Left"]["clinical_guidance"],
        )

        res_hsim = TimelineProcessor.compute_threshold_zone_residency(
            tl_hold_flat,
            custom_thresholds={"Left": {"lower": 300.0, "upper": 1200.0}},
            explicit_window=True,
        )
        self.assertEqual(
            res_hsim["hemispheres"]["Left"]["clinical_guidance"], ""
        )
        self.assertEqual(
            res_hsim["hemispheres"]["Left"]["threshold_source"],
            "Custom Reference Cutoffs (Historical Count)",
        )

        # 4. Demo Visit 2 & Visit 3 GroupHistory parity: 0 bins above Imax(t)
        from commonsense_dbs import PerceptSession

        for fn in (
            "demo_visit2_titration_calibration.json",
            "demo_visit3_chronic_adbs.json",
        ):
            sess = PerceptSession.from_files([demo_dir / fn])
            r_demo = sess.compute_timeline_residency()
            for h_demo in r_demo["hemispheres"].values():
                self.assertEqual(h_demo["amp_coupling"]["n_bins_above_imax"], 0)

        # 5. Chart Layer toggle & Amplitude Limits (Imin/Imax) overlay rails
        dv = DataView()
        with patch.object(st, "session_state", {}):
            self.assertFalse(dv.display_lfp_amp_limits_toggle("tl_lim_test"))

        t_base = datetime(2025, 4, 5, 8, 0, tzinfo=timezone.utc)
        t_seq = [t_base + timedelta(minutes=10 * i) for i in range(6)]
        lim_plot_data = [
            {
                "Hemisphere": "Right",
                "DateTime": t_seq,
                "LFP": [600.0, 700.0, 650.0, 620.0, 580.0, 610.0],
                "Amplitude": [2.2, 2.5, 2.8, 2.4, 2.1, 2.3],
                "UpperLfpThresholdX": [t_seq[0], t_seq[-1], None],
                "UpperLfpThresholdY": [1000.0, 1000.0, None],
                "LowerLfpThresholdX": [t_seq[0], t_seq[-1], None],
                "LowerLfpThresholdY": [400.0, 400.0, None],
                "UpperAmpLimitX": [
                    t_seq[0],
                    t_seq[2],
                    None,
                    t_seq[3],
                    t_seq[5],
                    None,
                ],
                "UpperAmpLimitY": [3.3, 3.3, None, 2.8, 2.8, None],
                "LowerAmpLimitX": [t_seq[0], t_seq[5], None],
                "LowerAmpLimitY": [1.3, 1.3, None],
            },
            {
                "Hemisphere": "Left",
                "DateTime": t_seq,
                "LFP": [500.0] * 6,
                "Amplitude": [3.0] * 6,
                "UpperAmpLimitX": [],
                "UpperAmpLimitY": [],
                "LowerAmpLimitX": [],
                "LowerAmpLimitY": [],
            },
        ]
        # Axis helper coverage: valid x_range (in & out of bounds, naive dt),
        # invalid x_range, and full span
        naive_h = {
            **lim_plot_data[0],
            "UpperAmpLimitX": [
                datetime(2025, 4, 5, 7, 0),
                datetime(2025, 4, 5, 8, 20),
                None,
            ],
            "UpperAmpLimitY": [3.5, 3.3, float("nan")],
            "LowerAmpLimitX": [datetime(2025, 4, 5, 8, 20), None],
            "LowerAmpLimitY": [1.3, None],
        }
        ax_in = DataView._compute_amp_axis_params(
            naive_h,
            x_range=(t_seq[0], t_seq[3]),
            show_amp_limits=True,
        )
        self.assertGreaterEqual(ax_in["range"][1], 3.3)
        self.assertLessEqual(ax_in["range"][0], 1.3)
        ax_bad = DataView._compute_amp_axis_params(
            naive_h, x_range=("bad", "bad"), show_amp_limits=True
        )
        self.assertGreaterEqual(ax_bad["range"][1], 3.3)
        ax_comb = DataView._compute_combined_amp_axis_params(
            lim_plot_data, x_range=None, show_amp_limits=True
        )
        self.assertGreaterEqual(ax_comb["range"][1], 3.3)

        # Subplots mode + cache hit + overlay mode + shared comparison legend
        with (
            patch.object(st, "session_state", {}),
            patch.object(dv, "_render_and_capture_plotly"),
            patch.object(st, "markdown") as mock_md,
        ):
            fig_off = dv.display_lfp_trend_logs(
                lim_plot_data,
                use_subplots=True,
                show_thresholds=True,
                show_amp_limits=False,
                render_chart=False,
            )
            names_off = [str(tr.name) for tr in fig_off.data]
            self.assertNotIn("Imax Limit", names_off)

            fig_sub = dv.display_lfp_trend_logs(
                lim_plot_data,
                use_subplots=True,
                show_thresholds=True,
                show_amp_limits=True,
                chart_key="lfp_timeline_trend_chart",
                render_chart=False,
            )
            names_sub = [str(tr.name) for tr in fig_sub.data]
            self.assertIn("Imax Limit", names_sub)
            self.assertIn("Imin Limit", names_sub)

            # Fast cache hit path with show_amp_limits=True
            fig_hit = dv.display_lfp_trend_logs(
                lim_plot_data,
                use_subplots=True,
                show_thresholds=True,
                show_amp_limits=True,
                x_range=(t_seq[0], t_seq[3]),
                chart_key="lfp_timeline_trend_chart",
                render_chart=False,
            )
            self.assertIsNotNone(fig_hit)

            # Overlay mode (use_subplots=False) + cache hit
            fig_ov = dv.display_lfp_trend_logs(
                lim_plot_data,
                use_subplots=False,
                show_thresholds=True,
                show_amp_limits=True,
                chart_key="lfp_timeline_trend_chart",
                render_chart=False,
            )
            names_ov = [str(tr.name) for tr in fig_ov.data]
            self.assertIn("Right - Imax Limit", names_ov)
            self.assertIn("Right - Imin Limit", names_ov)
            dv.display_lfp_trend_logs(
                lim_plot_data,
                use_subplots=False,
                show_thresholds=True,
                show_amp_limits=True,
                x_range=(t_seq[0], t_seq[3]),
                chart_key="lfp_timeline_trend_chart",
                render_chart=False,
            )

            # Shared comparison legend with show_amp_limits=True
            dv.display_shared_comparison_legend(
                present_hemis=["Left", "Right"],
                show_thresholds=True,
                show_amp_limits=True,
            )
            leg_html = str(mock_md.call_args[0][0])
            self.assertIn("Imax Limit", leg_html)
            self.assertIn("Imin Limit", leg_html)


if __name__ == "__main__":
    unittest.main()
