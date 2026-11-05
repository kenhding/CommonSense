"""Unit tests for the offline clinical UI localization (`i18n`) engine.

Verifies:
1. 6-language registry readiness (`en`, `de`, `zh`, `es`, `fr`, `ja`) and
   100% key + format-placeholder parity across Tier-1 (`en`, `de`, `zh`)
   static JSON catalogs.
2. Semantic `tr()` and phrase-level `tr_text()` translation, including O(1)
   English passthrough, Markdown `#` headings, `:material/...:` icons, and
   composite `" — "` / `" · "` / `" | "` labels.
3. Zero-recompute `localize_plotly_figure` round-trip (`en -> de -> zh -> en`)
   preserving trace numerical arrays and restoring canonical English strings.
4. Trilingual (`EN`, `DE`, `ZH`) EMR clinical note generation and exclusion of
   UI language state from `.json` Clinical Snapshots for cross-language reload.
"""

from __future__ import annotations

from pathlib import Path
import re
import sys
from typing import Any
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

_APP_ROOT = Path(__file__).resolve().parent.parent
if str(_APP_ROOT) not in sys.path:
    sys.path.insert(0, str(_APP_ROOT))

from core.i18n import (  # noqa: E402
    ALL_PLANNED_UI_LANGS,
    KEY_LAST_SYNCED_EMR_LANG,
    KEY_SB_UI_LANG_WIDGET,
    KEY_TOP_UI_LANG_WIDGET,
    KEY_UI_LANG,
    TIER1_UI_LANGS,
    _localize_column_config,
    _make_dg_wrapper,
    format_ui_lang_pill,
    get_ui_lang,
    load_locale_catalog,
    localize_plotly_figure,
    normalize_ui_lang,
    restore_plotly_english_base,
    set_ui_lang,
    tr,
    tr_html_fragment,
    tr_text,
)
from core.report_exporter import ClinicalReportExporter  # noqa: E402
from views.timeline_view import TimelineViewMixin  # noqa: E402

_PLACEHOLDER_RE = re.compile(r"\{([a-zA-Z0-9_]+)\}")


class TestOfflineI18nLocalization(unittest.TestCase):
    """Test suite for CommonSense offline `i18n` catalogs and adapters."""

    def test_svg_workbench_titles_and_live_stimulation_labels(self):
        """Translate nested model/port titles before HTML and JS composition."""
        import copy
        import html
        import json
        from view import DataView

        model = "SenSight B33005 (1-3-3-1, 0.5mm spacing)"
        row = dict(
            contact="1A",
            rank=1,
            rel_pct=100.0,
            fooof_rel_pct=100.0,
            raw_rel_pct=96.0,
            raw_rank=1,
            burst_long_pct=18.0,
            top2_stability_pct=92.0,
            lzc=0.62,
            aperiodic_exponent=1.45,
            clinical_str="Cathode (−)",
            is_active_clinical=True,
        )
        for lang in ("zh", "de", "en", "zh"):
            for offset, port in ((0, "0–3"), (8, "8–11")):
                port_label = f"Tablet Port {port} (TipOffset={offset})"
                mcr = dict(
                    hemisphere="Left",
                    target_nucleus="STN",
                    lead_model=model,
                    ins_port_label=port_label,
                    contact_rows=[row],
                )
                impedance = dict(
                    target="STN",
                    lead_model=model,
                    ins_port_label=port_label,
                    tip_offset=offset,
                    is_directional=True,
                    active_contacts={"1A": 2.0},
                    contacts=[
                        dict(
                            slot="1A",
                            hemi_label=f"{offset + 1}A",
                            ohm=1000.0,
                            zone="nominal",
                            is_stim_cathode=True,
                        )
                    ],
                )
                original = copy.deepcopy((mcr, impedance))
                with patch("core.i18n.get_ui_lang", return_value=lang):
                    outputs = [
                        DataView._build_mcr_interactive_html_component(
                            mcr, colorblind_safe=False
                        ),
                        DataView._build_impedance_workbench_html(
                            "Left", impedance, colorblind_safe=False
                        ),
                    ]
                self.assertEqual((mcr, impedance), original)
                for output in outputs:
                    title = html.unescape(
                        re.search(
                            r'<span class="mcr-stage-title">(.*?)</span>',
                            output,
                        )[1]
                    )
                    for source in (
                        "Left",
                        model,
                        port_label,
                        "3D Cylindrical Lead & Axial Orientation",
                    ):
                        self.assertIn(tr_text(source, lang), title)
                    self.assertEqual(tr_text(title, lang), title)
                    if lang != "en":
                        for fragment in (
                            "spacing",
                            "Tablet Port",
                            "TipOffset=",
                        ):
                            self.assertNotIn(fragment, title)
                    scene = json.loads(
                        re.search(r"const scene = (.*?);", output)[1]
                    )
                    stim_text = scene["stim_levels"]["1"]["text"]
                    self.assertIn(tr_text("Stim −", lang), stim_text)
                    self.assertIn("1A", stim_text)

    def test_therapeutic_window_formula_uses_localized_thresholds(self):
        source = next(
            key
            for key in load_locale_catalog("en")["phrases"]
            if key.startswith("Enter bedside monopolar testing thresholds")
        )
        for lang, formula in (
            ("zh", "TW = 副作用阈值 − 起效阈值"),
            ("de", "TW = Nebenwirkungsschwelle − Wirkschwelle"),
            ("en", "TW = SE − Effect"),
        ):
            self.assertEqual(tr_text("TW = SE − Effect", lang), formula)
            self.assertIn(formula, tr_text(source, lang))

    def test_fooof_metrics_tables_and_peak_selection_render_localized(self):
        """Exercise the user's real metric values and zero-iframe dataframe."""
        import json
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_string(
            """
import streamlit as st
import numpy as np
from core.i18n import set_ui_lang
from view import DataView
set_ui_lang(st.session_state.get("lang", "zh"))
v = DataView()
pks = [dict(cf=18., pw=.3, bw=3., band="Low-Beta"),
       dict(cf=24.5, pw=.47, bw=4., band="High-Beta", is_highest=True)]
a = dict(
    target_band_hz=(13., 30.),
    beta_peak=dict(cf=24.5, pw=.47, subband="High-Beta (20–30 Hz)",
                   detected=True, all_beta_peaks=pks),
    fooof_global=dict(
        success=True, freqs=np.arange(1., 46.),
        log_psd=np.linspace(2., 0., 45),
        aperiodic_curve=np.linspace(1.8, 0., 45),
        modeled_log=np.linspace(1.9, 0., 45), flattened=np.ones(45)*.2,
        peaks=pks, r2=.938, mse=.03, mae=.094, exponent=1.48,
        offset=.95, knee_freq=8.,
        aperiodic_mode=st.session_state.get("ap_mode", "fixed"),
        bic=-288.5, bayes_factor=.0001),
)
v._render_stage1_fooof_card(a, "audit", "Left 0-2")
v._render_stage2_burst_card(a, "audit", "Left 0-2")
""",
            default_timeout=30,
        )
        original_data = None
        for lang, mode in (
            ("zh", "fixed"),
            ("de", "knee"),
            ("en", "fixed"),
            ("zh", "knee"),
        ):
            app.session_state["lang"] = lang
            app.session_state["ap_mode"] = mode
            selected = "Peak 1 · 18.0 Hz · Low-Beta · 3.0 dB"
            app.session_state["burst_card_fooof_target_peak"] = selected
            app.run()
            self.assertFalse(app.exception)
            self.assertEqual(
                app.session_state["burst_card_fooof_target_peak"], selected
            )
            peak_option = "Peak 2 · 24.5 Hz · High-Beta · 4.7 dB (Highest)"
            if lang != "en":
                self.assertNotIn("Highest", tr_text(peak_option, lang))
            actual = [metric.delta for metric in app.metric[:4]]
            sources = [
                "Acceptable • MAE 0.94 dB",
                "Offset 9.5 dB • Fixed"
                if mode == "fixed"
                else "Offset 9.5 dB • Knee 8.0 Hz",
                "Periodic Favored • BIC -288.5",
                "High-Beta • 4.7 dB (±2.5 Hz)",
            ]
            self.assertEqual(actual, [tr_text(s, lang) for s in sources])
            if lang == "zh":
                self.assertEqual(actual[0], "可接受 • MAE 0.94 dB")
                self.assertIn("截距 9.5 dB", actual[1])
                self.assertEqual(actual[2], "支持周期模型 • BIC -288.5")
                self.assertEqual(actual[3], "高 Beta • 4.7 dB (±2.5 Hz)")
            if lang != "en":
                for metric in app.metric:
                    self.assertNotIn(
                        "Frequency of suprathreshold", metric.proto.help
                    )
                    self.assertNotIn("fixed mode", metric.proto.help)
                    self.assertNotIn("knee mode", metric.proto.help)
                for source, translated in zip(sources, actual):
                    self.assertNotEqual(source, translated)
            self.assertEqual(len(app.dataframe), 1)
            col_proto = json.loads(app.dataframe[0].proto.columns)
            columns = [
                {"field": k, "headerName": v["label"]}
                for k, v in col_proto.items()
                if k != "_index"
            ]
            for column in columns:
                self.assertEqual(
                    column["headerName"], tr_text(column["field"], lang)
                )
            if lang == "zh":
                self.assertIn(
                    "标准差 σ（Hz）", [c["headerName"] for c in columns]
                )
                self.assertIn(
                    "带宽 2σ（Hz）", [c["headerName"] for c in columns]
                )
                band_opts_zh = col_proto["Canonical Band"]["type_config"][
                    "options"
                ]
                self.assertEqual(
                    band_opts_zh,
                    [
                        {"value": "Low-Beta", "label": "低 Beta"},
                        {"value": "High-Beta", "label": "高 Beta"},
                    ],
                )
            df_data = app.dataframe[0].value.to_dict("list")
            if original_data is None:
                original_data = df_data
            self.assertEqual(df_data, original_data)
            self.assertEqual(original_data["SD σ (Hz)"], [1.5, 2.0])
            self.assertEqual(original_data["Bandwidth 2σ (Hz)"], [3.0, 4.0])
            figs = [json.loads(e.proto.spec) for e in app.get("plotly_chart")]
            self.assertEqual(
                figs[0]["data"][0]["name"], tr_text("Empirical Welch PSD", lang)
            )
            if lang == "zh":
                self.assertIn("目标", figs[1]["data"][2]["name"])

    def test_source_coverage_gate_and_literal_recovery(self):
        """Reject new literal UI gaps, including helper text and HTML nodes."""
        import ast
        from tools.audit_localization import (
            VisibleHTML,
            audit,
            source_files,
            templates,
        )

        parser = VisibleHTML()
        parser.handle_starttag("div", [("title", "Inspect fit")])
        parser.handle_data("Visible caption")
        parser.handle_starttag("style", [])
        parser.handle_data("Hidden CSS")
        parser.handle_endtag("style")
        parser.handle_starttag("script", [])
        parser.handle_data("Hidden JavaScript")
        parser.handle_endtag("script")
        self.assertEqual(parser.texts, ["Inspect fit", "Visible caption"])

        self.assertGreaterEqual(len(source_files()), 47)
        self.assertEqual([r for r in audit() if r["status"] == "missing"], [])
        node = ast.parse('f"Episode {index}: {duration:.1f} days"', mode="eval")
        self.assertEqual(list(templates(node.body)), ["Episode {0}: {1} days"])

    def test_mcr_dynamic_math_headings_and_grouping(self):
        """Preserve literal LaTeX braces while translating composed labels."""
        sources = [
            r"**Intermediate Step 3 — 3D Center-of-Gravity ($z_{\text{CoG}}, \theta_{\text{CoG}}$), Simultaneous-Pass $180^\circ$ Dipole Phase-Reversal & Within-Pass wPLI:**",
            r"**:material/ssid_chart: Step 1C · Per-Pair FOOOF $1/f^{\chi}$ Slope, Gaussian Peak Fit & Per-Channel Override** &nbsp; :green-badge[All Pairs Using Global Baseline] &nbsp; :orange-badge[:material/warning: 1 Pair(s) Need Fit Review]",
            ":material/neurology: Left Hemisphere Lead (15 bipolar ch · 3 pass(es))",
            "Active (IQR multiplier: 1.5×)",
            "Analysis time window (seconds):",
            "Survey 15-Ch Pass Grouping: `ON` · Window: `0.0s – 21.2s` · Outlier z ≤ `1.0`",
            "Ensemble 3-Method Vote",
            "Ring-Anchored (RING×SEG)",
            "**:material/clinical_notes: Clinical Monopolar Review Summary — Left STN** &nbsp; :blue-badge[SenSight B33005 (1-3-3-1, 0.5mm spacing)] &nbsp; :gray-badge[Ensemble 3-Method Vote · 13–30 Hz · 15 bipolar pairs across 3 pass(es)] &nbsp; :green-badge[Ring-Anchored (RING×SEG)]",
            ":material/tune: Adjust Step 1 Global Baseline Parameters — 13–30 Hz · Fixed 1/f · BIC Optimal · f_max 45 Hz · All Channels Inherit Global Baseline",
        ]
        for lang in ("de", "zh"):
            for source in sources:
                with self.subTest(lang=lang, source=source):
                    value = tr_text(source, lang)
                    self.assertNotEqual(source, value)
                    for fragment in (
                        "Intermediate Step",
                        "Adjust Step 1",
                        "Fixed 1/f",
                        "bipolar pairs",
                        "spacing",
                        "Per-Pair FOOOF",
                        "Hemisphere Lead",
                        "bipolar ch",
                        "pass(es)",
                        "IQR multiplier",
                        "All Pairs Using Global Baseline",
                        "Pair(s) Need Fit Review",
                        "Survey 15-Ch Pass Grouping",
                        "Window:",
                        "Outlier z",
                    ):
                        self.assertNotIn(fragment, value)
                    self.assertEqual(
                        re.findall(r"\$[^$]+\$", source),
                        re.findall(r"\$[^$]+\$", value),
                    )
                    self.assertEqual(tr_text(value, lang), value)

    def test_aggrid_formats_cells_without_mutating_source(self):
        """Localize episode cells and menus while retaining sortable raw data."""
        import json
        from st_aggrid import GridOptionsBuilder
        from view import DataView

        df = pd.DataFrame(
            {
                "Episode": ["Episode 1", "Episode 2"],
                "Duration": ["6.8 days", "14.4 days"],
                "Gap": [
                    "76 days (2025-01-15 → 2025-04-01)",
                    "— (Latest Session)",
                ],
                "Power": [123.4, 567.8],
            }
        )
        original = df.copy(deep=True)
        for lang in ("zh", "de", "en"):
            options = GridOptionsBuilder.from_dataframe(df).build()
            with (
                patch("view.get_ui_lang", return_value=lang),
                patch("core.i18n.get_ui_lang", return_value=lang),
            ):
                DataView._localize_aggrid_options(df, options)
            pd.testing.assert_frame_equal(df, original)
            for col in options["columnDefs"]:
                field = col["field"]
                if (
                    lang == "en"
                    or field == "Power"
                    or (lang == "de" and field == "Episode")
                ):
                    self.assertNotIn("valueFormatter", col)
                    continue
                code = col["valueFormatter"].js_code
                labels = json.loads(
                    code.split("const labels = ")[1].split(";return")[0]
                )
                for source in df[field]:
                    self.assertEqual(labels[source], tr_text(source, lang))
                    self.assertNotEqual(labels[source], source)
            if lang != "en":
                self.assertEqual(
                    options["localeText"]["selectAll"],
                    tr_text("Select all", lang),
                )

    def test_hover_translation_roundtrip_preserves_plotly_tokens(self):
        """Localize hover prose, never Plotly format expressions or data."""
        hover = "<b>Left</b><br>Freq: %{x:.1f} Hz<br>Periodic Power: %{y:.2f} dB above 1/f<extra></extra>"
        fig = go.Figure(
            go.Scatter(
                x=[13.0, 20.0],
                y=[0.7, 1.1],
                name="Left",
                hovertemplate=hover,
                text=["Episode 1", "Episode 2"],
                hovertext=["6.8 days", "14.4 days"],
            )
        )
        initial = fig.to_json()
        for lang in ("zh", "de", "en"):
            localize_plotly_figure(fig, lang)
            self.assertEqual(tuple(fig.data[0].x), (13.0, 20.0))
            self.assertEqual(tuple(fig.data[0].y), (0.7, 1.1))
            self.assertIn("%{x:.1f}", fig.data[0].hovertemplate)
            self.assertIn("%{y:.2f}", fig.data[0].hovertemplate)
            self.assertIn("<extra></extra>", fig.data[0].hovertemplate)
            if lang != "en":
                self.assertNotIn("Periodic Power", fig.data[0].hovertemplate)
                if lang == "zh":
                    self.assertNotIn("Episode", " ".join(fig.data[0].text))
                self.assertNotIn("days", " ".join(fig.data[0].hovertext))
        self.assertEqual(fig.to_json(), initial)

    def test_clinical_editor_option_labels_keep_canonical_values(self):
        """Translate side-effect choices without storing translated values."""
        import copy
        import streamlit as st

        options = ["", "Dysarthria / Speech", "Capsular / Motor Contraction"]
        config = {
            "SE_Type": st.column_config.SelectboxColumn(
                "Limiting Side-Effect Type", options=options
            )
        }
        original = copy.deepcopy(config)
        data = pd.DataFrame({"SE_Type": ["Dysarthria / Speech"]})
        for lang in ("de", "zh"):
            localized = _localize_column_config(data, config, lang)
            displayed = localized["SE_Type"]["type_config"]["options"]
            self.assertEqual([item["value"] for item in displayed], options)
            self.assertEqual(
                [item["label"] for item in displayed],
                [tr_text(value, lang) for value in options],
            )
            self.assertNotEqual(displayed[1]["label"], options[1])
            self.assertEqual(config, original)
            self.assertEqual(data.iloc[0, 0], options[1])

    def test_default_widget_placeholder_preserves_selection(self):
        """Localize default dropdown placeholders without changing options."""
        for name, expected in (
            ("multiselect", "Choose options"),
            ("selectbox", "Choose an option"),
        ):
            calls = {}

            def fake_widget(_self, *args, _calls=calls, **kwargs):
                _calls.update(kwargs)
                return args[1]

            wrapped = _make_dg_wrapper(name, fake_widget)
            values = ["ECG Removal", "Band-pass Filter"]
            with patch("core.i18n.get_ui_lang", return_value="zh"):
                self.assertIs(wrapped(object(), "Pipeline", values), values)
            self.assertEqual(calls["placeholder"], tr_text(expected, "zh"))

    def test_html_report_localizes_structure_preserves_free_text(self):
        """Translate report headings before inserting patient/clinician text."""
        note = "Left STN: clinician's verbatim note — do not translate."
        for lang in ("zh", "de"):
            with (
                patch("core.i18n.get_ui_lang", return_value=lang),
                patch("core.report_exporter.get_ui_lang", return_value=lang),
            ):
                report = ClinicalReportExporter.generate_readonly_html_report(
                    patient_info={"Name": "Example Person"},
                    clinician_notes=note,
                ).decode("utf-8")
            self.assertIn(f'<html lang="{lang}">', report)
            self.assertIn("Example Person", report)
            self.assertIn("clinician&#x27;s verbatim note", report)
            self.assertNotIn(">Patient Information<", report)
            self.assertNotIn(">No metadata available<", report)
            self.assertIn("Department of Neurology", report)

    def test_six_language_registry_and_tier1_normalization(self) -> None:
        """Verify 6-language registry metadata and Tier-1 normalization."""
        self.assertEqual(
            tuple(ALL_PLANNED_UI_LANGS.keys()),
            ("en", "de", "zh", "es", "fr", "ja"),
        )
        self.assertEqual(TIER1_UI_LANGS, ("en", "de", "zh"))
        self.assertEqual(normalize_ui_lang("DE-AT"), "de")
        self.assertEqual(normalize_ui_lang("zh-CN"), "zh")
        self.assertEqual(normalize_ui_lang("EN_US"), "en")
        # Tier-2 codes fall back safely to 'en' until Tier-2 catalogs activate
        self.assertEqual(normalize_ui_lang("es"), "en")
        self.assertEqual(normalize_ui_lang(None), "en")
        self.assertEqual(format_ui_lang_pill("en"), "EN")
        self.assertEqual(format_ui_lang_pill("de"), "DE")
        self.assertEqual(format_ui_lang_pill("zh"), "中文")

    def test_tier1_catalog_key_and_placeholder_parity(self) -> None:
        """Verify 100% key and `{placeholder}` parity across EN, DE, and ZH."""
        en_cat = load_locale_catalog("en")
        de_cat = load_locale_catalog("de")
        zh_cat = load_locale_catalog("zh")

        self.assertGreaterEqual(len(en_cat["strings"]), 60)
        self.assertGreaterEqual(len(en_cat["phrases"]), 900)
        self.assertGreaterEqual(len(en_cat["patterns"]), 250)
        for sec_name in ("strings", "phrases", "patterns"):
            self.assertEqual(
                set(en_cat[sec_name].keys()), set(de_cat[sec_name].keys())
            )
            self.assertEqual(
                set(en_cat[sec_name].keys()), set(zh_cat[sec_name].keys())
            )

        for section in ("strings", "phrases", "patterns"):
            for key, en_val in en_cat[section].items():
                en_ph = set(_PLACEHOLDER_RE.findall(en_val))
                de_ph = set(_PLACEHOLDER_RE.findall(de_cat[section][key]))
                zh_ph = set(_PLACEHOLDER_RE.findall(zh_cat[section][key]))
                self.assertEqual(
                    en_ph,
                    de_ph,
                    msg=f"DE placeholder mismatch in {section}.{key}",
                )
                self.assertEqual(
                    en_ph,
                    zh_ph,
                    msg=f"ZH placeholder mismatch in {section}.{key}",
                )

    def test_state_sync_tr_and_tr_text_wrappers(self) -> None:
        """Verify `set_ui_lang`, `tr`, and `tr_text` wrapper preservation."""
        mock_state: dict[str, str] = {}
        self.assertEqual(get_ui_lang(mock_state), "en")
        set_ui_lang("de", mock_state)
        self.assertEqual(get_ui_lang(mock_state), "de")
        self.assertEqual(mock_state[KEY_TOP_UI_LANG_WIDGET], "de")
        self.assertEqual(mock_state[KEY_SB_UI_LANG_WIDGET], "de")

        # Semantic key formatting
        msg_de = tr(
            "upload.files_loaded_multi",
            lang="de",
            n_files=3,
            mod_suffix="",
        )
        msg_zh = tr(
            "upload.files_loaded_multi",
            lang="zh",
            n_files=3,
            mod_suffix="",
        )
        self.assertIn("3", msg_de)
        self.assertIn("3", msg_zh)
        self.assertNotEqual(msg_de, msg_zh)

        # English O(1) passthrough
        raw_h = "### Power Spectral Density (PSD)"
        self.assertEqual(tr_text(raw_h, lang="en"), raw_h)

        # Markdown heading prefix preserved
        de_h = tr_text(raw_h, lang="de")
        zh_h = tr_text(raw_h, lang="zh")
        self.assertTrue(de_h.startswith("### "))
        self.assertTrue(zh_h.startswith("### "))
        self.assertNotEqual(de_h, raw_h)
        self.assertNotEqual(zh_h, raw_h)

        # Material icon + bold wrapper preserved
        icon_lbl = ":material/tune: **Plot Options**"
        de_icon = tr_text(icon_lbl, lang="de")
        zh_icon = tr_text(icon_lbl, lang="zh")
        self.assertTrue(de_icon.startswith(":material/tune: **"))
        self.assertTrue(de_icon.endswith("**"))
        self.assertTrue(zh_icon.startswith(":material/tune: **"))

        # Composite separator translation (" — ")
        comp = "LFP Timeline — Power Spectral Density (PSD)"
        self.assertIn(" — ", tr_text(comp, lang="de"))
        self.assertNotEqual(tr_text(comp, lang="zh"), comp)

    def test_repeated_localization_does_not_duplicate_option_labels(self):
        """Keep labels stable when both a view and adapter translate them."""
        for lang in ("de", "zh"):
            for source in ("Spectrogram", "Scalogram", "ECG Removal"):
                expected = load_locale_catalog(lang)["phrases"][source]
                with self.subTest(lang=lang, source=source):
                    self.assertEqual(tr_text(expected, lang), expected)
                    self.assertEqual(
                        tr_text(f"### {expected}", lang), f"### {expected}"
                    )

            captured = {}

            def fake_multiselect(_self, *args, _captured=captured, **kwargs):
                _captured.update(kwargs)
                return args[1]

            wrapped = _make_dg_wrapper("multiselect", fake_multiselect)
            options = ["Spectrogram", "Scalogram"]
            with patch("core.i18n.get_ui_lang", return_value=lang):
                selected = wrapped(
                    object(),
                    "Additional information",
                    options,
                    format_func=lambda value, language=lang: tr_text(
                        value, language
                    ),
                )
            self.assertEqual(selected, options)
            for value in options:
                self.assertEqual(
                    captured["format_func"](value),
                    load_locale_catalog(lang)["phrases"][value],
                )

    def test_reported_runtime_messages_and_badge_composition(self):
        """Translate live integrity, pipeline and MCR text with wrappers."""
        ensemble = (
            ":material/how_to_vote: **3-Method Ensemble Ranking Active:** "
            "Combines **Behnke Euclidean**, **Strelow Distance**, and "
            "**Busch Dir×Level** (`RING×SEG` calibrated)."
        )
        integrity = (
            ":material/assignment: View Recording & Packet Integrity Details "
            "(51/58 TD Recordings Complete · 7 Flagged Recording(s))"
        )
        complete = (
            ":material/assignment: View Recording & Packet Integrity Details "
            "(58/58 TD Recordings Complete)"
        )
        badges = (
            ":gray-badge[:material/waves: Raw Time-Domain Signal "
            "(No Denoising Filter Applied)] "
            ":blue-badge[:material/content_cut: Active Time Interval: "
            "0.0s – 21.2s] "
            ":violet-badge[:material/filter_alt: On-Chip Hardware HPF: 1 Hz]"
        )
        advisory = (
            ":blue-badge[:material/monitor_heart: "
            "Left-Chest IPG Cardiac R-Wave Advisory] "
            "IPG pocket (Chest Left) sits over the cardiac dipole vector — "
            "select **ECG Removal** above to verify PATS ECG Subtraction "
            "Gate on wide bipolar channels (especially 0–3 / 0–2) "
            "before interpreting low-beta peaks."
        )
        for lang in ("de", "zh"):
            for source in (ensemble, integrity, complete, badges, advisory):
                with self.subTest(lang=lang, source=source):
                    localized = tr_text(source, lang)
                    self.assertNotEqual(localized, source)
                    for untranslated in (
                        "3-Method Ensemble Ranking Active",
                        "View Recording & Packet Integrity Details",
                        "TD Recordings Complete",
                        "Flagged Recording(s)",
                        "Raw Time-Domain Signal",
                        "Active Time Interval",
                        "On-Chip Hardware HPF",
                        "IPG pocket (Chest Left)",
                        "select **ECG Removal** above",
                    ):
                        self.assertNotIn(untranslated, localized)
                    for token in (
                        "51/58",
                        "58/58",
                        "7",
                        "0.0",
                        "21.2",
                        "1 Hz",
                        "0–3 / 0–2",
                        "RING×SEG",
                        "Behnke",
                        "Strelow",
                        "Busch",
                    ):
                        if token in source:
                            self.assertIn(token, localized)
                    self.assertEqual(
                        re.findall(r":material/[a-z_]+:", source),
                        re.findall(r":material/[a-z_]+:", localized),
                    )
                    self.assertEqual(tr_text(localized, lang), localized)
                    self.assertEqual(tr_text(source, "en"), source)

    def test_footer_preserves_institution_and_translates_only_email(self):
        """Keep the institution, address and contact identity verbatim."""
        footer = next(
            key
            for key in load_locale_catalog("en")["phrases"]
            if key.startswith("**Neural Engineering")
        )
        for lang, label in (("zh", "联系邮箱："), ("de", "E-Mail:")):
            expected = footer.replace("Email:", label)
            self.assertEqual(tr_text(footer, lang), expected)
            self.assertEqual(tr_text(expected, lang), expected)

    def test_real_view_labels_survive_language_switches(self):
        """Exercise real widgets and captions with Streamlit's renderer."""
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_string(
            """
import streamlit as st
from core.i18n import set_ui_lang
from view import DataView
from views.monopolar_review_view import MonopolarReviewView
set_ui_lang(st.session_state.get("test_language", "zh"))
view = DataView()
options = ["Spectrogram", "Scalogram"]
st.session_state.setdefault("test_additional", options)
view.display_data_selection(
    "View Additional Information", options, "test_additional"
)
view.display_session_integrity_banner({
    "total_td_recordings": 58,
    "complete_td_recordings": 51,
    "flagged_recordings": [{"Channel": "Left 0-2"}] * 7,
    "n_packet_drop_recordings": 7,
})
MonopolarReviewView.display_monopolar_review_settings(view, "Test Survey")
MonopolarReviewView._render_mcr_step1_global_controls(view, "Test Survey", "Left", {})
view.display_footer()
""",
            default_timeout=30,
        )
        for lang in ("zh", "de", "en", "zh"):
            app.session_state["test_language"] = lang
            app.run()
            self.assertFalse(app.exception)
            widget = app.multiselect(key="test_additional")
            self.assertEqual(widget.value, ["Spectrogram", "Scalogram"])
            self.assertEqual(
                widget.options,
                [tr_text(value, lang) for value in widget.value],
            )
            expander = next(
                item for item in app.expander if "51/58" in item.label
            )
            self.assertIn("7", expander.label)
            captions = "\n".join(item.value for item in app.caption)
            self.assertIn("Behnke", captions)
            self.assertNotIn("Cardiac R-Wave Advisory", captions)
            footer = next(
                item.value for item in app.markdown if "NESA-AI" in item.value
            )
            self.assertIn("Department of Neurology", footer)
            self.assertIn("Universitätsklinikum Würzburg", footer)
            if lang != "en":
                self.assertNotIn("TD Recordings Complete", expander.label)
                self.assertNotIn("3-Method Ensemble Ranking Active", captions)
                self.assertNotIn("IPG pocket (Chest Left)", captions)
            if lang == "zh":
                self.assertIn("联系邮箱", footer)

    def test_timeline_episode_and_monitor_label_variants(self):
        """Cover live durations, counts, subbands and signed event ranges."""
        samples = (
            "Episode 1: 2025-01-08 → 2025-01-15 (6.8d, 1,024 pts)",
            "Episode 2: 2025-04-01 → 2025-04-01 (4h, 24 pts)",
            "Compare Two Episodes Side-by-Side",
            "Sense 1–3 · 19.53 Hz (17.0–22.0 Hz Low-Beta) · 10-min IPG Bins",
            "21.48 Hz (19.0–24.0 Hz High-Beta) · 10-min IPG Bins",
            "Sense 0–2 · 8.00 Hz (5.5–10.5 Hz Configured Band) · 10-min IPG Bins",
            "in +30–+70 min vs. Pre (-10–0 min)",
            "Pre Baseline (-10–0m)",
            "Target Effect Window (+30–+70m)",
            "Ep 1: 2025-01-08 → 2025-01-15",
            "**Left**: Day (`08:00–20:00`) `120.0` vs. Night "
            "(`00:00–06:00`) `80.0 a.u.` (`+50.0%` Δ)",
        )
        for lang in ("de", "zh"):
            for source in samples:
                with self.subTest(lang=lang, source=source):
                    localized = tr_text(source, lang)
                    self.assertNotEqual(source, localized)
                    self.assertNotIn("..", localized)
                    self.assertNotIn("**Left**: Day", localized)
                    self.assertEqual(tr_text(localized, lang), localized)
                    if lang == "zh":
                        for word in ("Episode", "Low-Beta", "High-Beta"):
                            self.assertNotIn(word, localized)
                    self.assertEqual(
                        re.findall(r"\d+(?:[.,]\d+)?", source),
                        re.findall(r"\d+(?:[.,]\d+)?", localized),
                    )

    def test_peri_event_plot_annotations_translate_without_data_changes(self):
        """Exercise the production overlays, marker and cached language swap."""
        from views.timeline_view import TimelineViewMixin

        fig = go.Figure(go.Scatter(x=[-10, 0, 30, 70], y=[0, 0, -20, -40]))
        TimelineViewMixin._add_event_window_overlays(
            fig, (-10, 0), (30, 70), False
        )
        fig.add_vline(x=0, annotation_text="Event (t=0m)")
        original = fig.to_plotly_json()
        for lang in ("zh", "de", "en", "zh"):
            localize_plotly_figure(fig, lang)
            for index, annotation in enumerate(fig.layout.annotations):
                source = original["layout"]["annotations"][index]["text"]
                self.assertEqual(annotation.text, tr_text(source, lang))
                if lang != "en":
                    self.assertNotEqual(annotation.text, source)
                    self.assertNotIn("..", annotation.text)
            self.assertEqual(fig.to_plotly_json()["data"], original["data"])
            self.assertEqual(
                fig.to_plotly_json()["layout"]["shapes"],
                original["layout"]["shapes"],
            )
        for text in (
            "Pre Baseline (-10..0m)",
            "Target Effect Window (+30..+70m)",
        ):
            for lang in ("zh", "de"):
                self.assertNotIn("..", tr_text(text, lang))
                self.assertNotEqual(text, tr_text(text, lang))

    def test_calendar_months_dates_and_non_date_text(self):
        """Format all twelve months, leap days and ranges without guessing."""
        english = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
        chinese = "一月 二月 三月 四月 五月 六月 七月 八月 九月 十月 十一月 十二月".split()
        german = "Januar Februar März April Mai Juni Juli August September Oktober November Dezember".split()
        for index, month in enumerate(english):
            source = f"{month} 08, 2025"
            self.assertEqual(
                tr_text(source, "zh"), f"2025年{chinese[index]}8日"
            )
            self.assertEqual(tr_text(source, "de"), f"8. {german[index]} 2025")
            self.assertEqual(tr_text(source, "en"), source)
        source = "Episode 1: Jan 08, 2025 – Jan 15, 2025 (6.8d)"
        self.assertEqual(
            tr_text(source, "zh"),
            "记录片段 1：2025年一月8日 – 2025年一月15日（6.8 天）",
        )
        self.assertEqual(tr_text("Feb 29, 2024", "zh"), "2024年二月29日")
        for source in (
            "Feb 29, 2025",
            "Jan 32, 2025",
            "May improve signal quality",
            "2025-01-08",
            "SampleJan 08, 2025",
            "%{x|%b %d, %Y}",
        ):
            self.assertEqual(tr_text(source, "zh"), source)
        translated = tr_text("Jan 08, 2025", "zh")
        self.assertEqual(tr_text(translated, "zh"), translated)

    def test_circadian_dates_preserve_episode_selection(self):
        """Exercise the real circadian selector through language switches."""
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_string(
            """
from datetime import datetime
import streamlit as st
from core.i18n import set_ui_lang
from view import DataView
set_ui_lang(st.session_state.get("test_language", "en"))
view = DataView()
sessions = [
    dict(index=1, start=datetime(2025, 1, 8), end=datetime(2025, 1, 15),
         duration_days=6.8),
    dict(index=2, start=datetime(2025, 4, 1), end=datetime(2025, 4, 15),
         duration_days=14.4),
]
view.extract_recording_sessions = lambda *args, **kwargs: sessions
plot_data = [{"Hemisphere": "Left",
              "DateTime": [datetime(2025, 1, 8), datetime(2025, 1, 15),
                           datetime(2025, 4, 1), datetime(2025, 4, 15)],
              "LFP": [100., 120., 130., 140.],
              "Amplitude": [2., 2., 2., 2.]}]
view.display_circadian_actigraphy_heatmap(plot_data, key="date_audit")
""",
            default_timeout=30,
        ).run()
        self.assertFalse(app.exception)
        key = "date_audit_scope"
        source = "Episode 1: Jan 08, 2025 – Jan 15, 2025 (6.8d)"
        app.selectbox(key=key).select(source).run()
        for lang in ("zh", "de", "en", "zh"):
            app.session_state["test_language"] = lang
            app.run()
            self.assertFalse(app.exception)
            widget = app.selectbox(key=key)
            self.assertEqual(widget.value, source)
            self.assertEqual(widget.proto.raw_value, tr_text(source, lang))
            self.assertIn(tr_text(source, lang), widget.options)
            self.assertEqual(app.session_state[key], source)

    def test_timeline_selection_resends_label_on_language_change(self):
        """Preserve the episode while updating the closed dropdown label."""
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_string(
            """
from datetime import datetime
import streamlit as st
from core.i18n import set_ui_lang
from view import DataView
set_ui_lang(st.session_state.get("test_language", "en"))
view = DataView()
sessions = [
    dict(index=1, start=datetime(2025, 1, 8), end=datetime(2025, 1, 15),
         duration_days=6.8, points=1024),
    dict(index=2, start=datetime(2025, 4, 1), end=datetime(2025, 4, 1, 4),
         duration_days=4/24, points=24),
]
view.extract_recording_sessions = lambda *args, **kwargs: sessions
nav = view.display_timeline_navigation_controls([], key="audit_nav")
st.session_state["test_nav_mode"] = nav["mode"]
""",
            default_timeout=30,
        ).run()
        key = "audit_nav_session_jump"
        selected = "Episode 1: 2025-01-08 → 2025-01-15 (6.8d, 1,024 pts)"
        app.selectbox(key=key).select(selected).run()
        for lang in ("zh", "de", "en", "zh"):
            app.session_state["test_language"] = lang
            app.run()
            self.assertFalse(app.exception)
            widget = app.selectbox(key=key)
            self.assertEqual(widget.value, selected)
            self.assertTrue(widget.proto.set_value)
            self.assertEqual(widget.proto.raw_value, tr_text(selected, lang))
            app.run()
            self.assertEqual(app.selectbox(key=key).value, selected)
        compare = "Compare Two Episodes Side-by-Side"
        app.selectbox(key=key).select(compare).run()
        self.assertEqual(app.session_state["test_nav_mode"], "compare")
        self.assertEqual(app.selectbox(key="audit_nav_comp_a").value, selected)

    def test_localize_plotly_figure_roundtrip_without_data_mutation(
        self,
    ) -> None:
        """Verify Plotly figure round-trip `en -> de -> zh -> en` safety."""
        x_arr = np.linspace(0.0, 50.0, 25, dtype=np.float64)
        y_arr = np.sin(x_arr)
        fig = make_subplots(
            rows=1,
            cols=2,
            subplot_titles=("Left Hemisphere", "Right Hemisphere"),
        )
        fig.add_trace(
            go.Scatter(
                x=x_arr,
                y=y_arr,
                name="Stimulation Amplitude (mA)",
                marker={
                    "color": y_arr,
                    "colorbar": {"title": {"text": "Power (dB)"}},
                },
            ),
            row=1,
            col=1,
        )
        fig.update_layout(title="Power Spectral Density (PSD)")
        fig.update_xaxes(title_text="Frequency (Hz)", row=1, col=1)
        fig.update_yaxes(title_text="Power (dB)", row=1, col=1)

        # English -> German
        localize_plotly_figure(fig, lang="de")
        self.assertNotEqual(
            fig.layout.title.text, "Power Spectral Density (PSD)"
        )
        self.assertEqual(fig.layout.xaxis.title.text, "Frequenz (Hz)")
        self.assertEqual(fig.layout.annotations[0].text, "Linke Hemisphäre")
        de_trace_name = fig.data[0].name
        self.assertNotEqual(de_trace_name, "Stimulation Amplitude (mA)")

        # German -> Simplified Chinese
        localize_plotly_figure(fig, lang="zh")
        self.assertEqual(fig.layout.xaxis.title.text, "频率 (Hz)")
        self.assertEqual(fig.layout.annotations[0].text, "左侧半球")
        self.assertNotEqual(fig.data[0].name, de_trace_name)

        # Simplified Chinese -> English exact restoration
        localize_plotly_figure(fig, lang="en")
        self.assertEqual(fig.layout.title.text, "Power Spectral Density (PSD)")
        self.assertEqual(fig.layout.xaxis.title.text, "Frequency (Hz)")
        self.assertEqual(fig.layout.yaxis.title.text, "Power (dB)")
        self.assertEqual(fig.layout.annotations[0].text, "Left Hemisphere")
        self.assertEqual(fig.data[0].name, "Stimulation Amplitude (mA)")
        self.assertEqual(
            fig.data[0].marker.colorbar.title.text,
            "Power (dB)",
        )
        np.testing.assert_allclose(np.asarray(fig.data[0].x), x_arr)
        np.testing.assert_allclose(np.asarray(fig.data[0].y), y_arr)

    def test_trilingual_emr_summary_and_snapshot_state_isolation(self) -> None:
        """Verify EN/DE/ZH EMR note output and language-agnostic Snapshots."""

        class _StubModel:
            """Lightweight stub returning canonical sidebar summary."""

            @staticmethod
            def get_clinical_sidebar_summary() -> dict[str, object]:
                """Return mock patient, hardware, and therapy summary."""
                return {
                    "patient": {
                        "full_name": "Demo-01",
                        "diagnosis": "Parkinson's Disease",
                        "lead_model_badge": "SenSight B33005",
                    },
                    "hardware": {"ipg_model": "Percept PC"},
                    "therapy": {
                        "stim_status": "ON",
                        "active_group": {
                            "group_id": "A",
                            "hemispheres": {
                                "Left": {
                                    "circuit": "1A-1B-1C",
                                    "amp_ma": 2.4,
                                    "pw_us": 60,
                                    "rate_hz": 130,
                                    "delta_amp_ma": 0.2,
                                    "limits": "1.0–3.0 mA",
                                    "sensing": {
                                        "channel": "0–2",
                                        "foi_hz": 20.0,
                                        "lower_thr": 100,
                                        "upper_thr": 200,
                                    },
                                }
                            },
                        },
                    },
                }

        stub = _StubModel()
        bedside = {
            "mcr_tw_table_Left": [
                {
                    "Contact": "1A",
                    "Effect_mA": 1.0,
                    "SE_mA": 3.0,
                    "SE_Type": "Dysarthria / Speech",
                }
            ]
        }
        free_text = "Keep clinician wording: Left / 右侧 / unverändert."
        note_en = ClinicalReportExporter.generate_emr_clinical_note(
            stub, lang="EN", ui_state=bedside, clinician_notes=free_text
        )
        note_de = ClinicalReportExporter.generate_emr_clinical_note(
            stub, lang="DE", ui_state=bedside, clinician_notes=free_text
        )
        note_zh = ClinicalReportExporter.generate_emr_clinical_note(
            stub, lang="ZH", ui_state=bedside, clinician_notes=free_text
        )

        self.assertIn("OUTPATIENT DBS PROGRAMMING", note_en)
        self.assertIn("THS-AMBULANZBEFUND", note_de)
        self.assertIn("脑深部电刺激（DBS）门诊程控", note_zh)
        # Clinical values stay identical across all 3 languages
        for note in (note_en, note_de, note_zh):
            self.assertIn("2.40 mA", note)
            self.assertIn("SenSight B33005", note)
            self.assertIn("100–200 a.u.", note)
            self.assertIn(free_text, note)
        self.assertIn("Morbus Parkinson", note_de)
        self.assertIn("Wirkschwelle 1.0 / NW-Schwelle 3.0 mA", note_de)
        self.assertIn("Dysarthrie / Sprechstörung", note_de)
        self.assertIn("帕金森病", note_zh)
        self.assertIn("起效阈值 1.0 / 副作用阈值 3.0 mA", note_zh)
        self.assertIn("构音障碍", note_zh)
        self.assertIn("较初始值", note_zh)
        for note in (note_de, note_zh):
            self.assertNotIn("vs. Initial", note)
            self.assertNotIn("Limits:", note)
            self.assertNotIn("Thr [", note)

        sample_state = {
            KEY_UI_LANG: "zh",
            KEY_TOP_UI_LANG_WIDGET: "zh",
            KEY_SB_UI_LANG_WIDGET: "zh",
            KEY_LAST_SYNCED_EMR_LANG: "zh",
            "_i18n_option_languages": {"scope": "zh"},
            "commonsense_colorblind_safe": True,
            "clinical_visit_preset_pill": "Outpatient Follow-Up",
        }
        exported = ClinicalReportExporter.collect_exportable_ui_state(
            sample_state
        )
        self.assertNotIn(KEY_UI_LANG, exported)
        self.assertNotIn(KEY_TOP_UI_LANG_WIDGET, exported)
        self.assertNotIn(KEY_SB_UI_LANG_WIDGET, exported)
        self.assertNotIn(KEY_LAST_SYNCED_EMR_LANG, exported)
        self.assertNotIn("_i18n_option_languages", exported)
        self.assertTrue(exported["commonsense_colorblind_safe"])
        self.assertEqual(
            exported["clinical_visit_preset_pill"],
            "Outpatient Follow-Up",
        )

    def test_emr_preserves_computed_daytime_residency(self) -> None:
        """Translated notes must use computed percentages, not zero defaults."""
        result = {
            "hemispheres": {
                "Left": {
                    "lower_threshold": 100,
                    "upper_threshold": 200,
                    "threshold_source": "Hardware Configured (Percept JSON)",
                    "daytime_awake": {
                        "pct_above": 23.4,
                        "pct_between": 56.7,
                        "pct_below": 19.9,
                    },
                }
            }
        }
        with patch(
            "core.report_exporter.DataProcessor.compute_threshold_zone_residency",
            return_value=result,
        ):
            for lang in ("EN", "DE", "ZH"):
                note = ClinicalReportExporter.generate_emr_clinical_note(
                    object(),
                    export_context={
                        "precomputed_plot_data": {"lfp_timeline": [{}]}
                    },
                    lang=lang,
                )
                for percentage in ("23.4%", "56.7%", "19.9%"):
                    self.assertIn(percentage, note)
                if lang != "EN":
                    self.assertNotIn("In-Window", note)
                    self.assertNotIn("Hardware Configured", note)

    def test_medtronic_whitepaper_clinical_terminology_guardrails(
        self,
    ) -> None:
        """Enforce Medtronic White Paper & neurophysiology terminology rules."""
        de_cat = load_locale_catalog("de")
        zh_cat = load_locale_catalog("zh")
        zh_blob = "\n".join(
            list(zh_cat["strings"].values())
            + list(zh_cat["phrases"].values())
            + list(zh_cat["patterns"].values())
        )
        de_blob = "\n".join(
            list(de_cat["strings"].values())
            + list(de_cat["phrases"].values())
            + list(de_cat["patterns"].values())
        )

        # Forbidden ZH mistranslations: film '蒙太奇', census '普查',
        # radiology '伪影', industrial '标定', chemical '滴定',
        # pharmacology '剂量-反应', burst '爆发', demo '示范'
        for forbidden_zh in (
            "蒙太奇",
            "普查",
            "伪影",
            "标定",
            "滴定",
            "剂量-反应",
            "爆发",
            "示范",
        ):
            self.assertNotIn(forbidden_zh, zh_blob)

        # All 9 Medtronic Percept Data Modality names stay in canonical English
        # in ZH so clinicians immediately recognize Percept export modalities
        for mod_en in (
            "LFP Timeline",
            "LFP Frequency Snapshot Events",
            "Snapshot Events",
            "BrainSense LFP",
            "BrainSense Streaming",
            "BrainSense Stream",
            "Indefinite Streaming",
            "Indefinite Stream",
            "BrainSense Survey",
            "Impedance",
            "Calibration Tests",
            "Group History",
        ):
            self.assertEqual(zh_cat["phrases"][mod_en], mod_en)

        # Forbidden DE mistranslations / grammar errors
        for forbidden_de in (
            "Montage-Survey",
            "Aktuelles IPG",
            "Farbenblind-Modus",
            "Initiales Monopolares Review",
        ):
            self.assertNotIn(forbidden_de, de_blob)
        self.assertEqual(
            de_cat["strings"]["sidebar.current_ipg"],
            "Aktueller Impulsgeber (IPG)",
        )
        self.assertEqual(de_cat["phrases"]["LFP Timeline"], "LFP-Timeline")
        # FOOOF fixed mode fits the exponent; it does not fix the slope.
        self.assertNotIn("固定斜率", zh_blob)
        self.assertNotIn("感知走廊", zh_blob)
        self.assertNotIn("Sensing-Korridor", de_blob)
        for section in ("phrases", "patterns"):
            for source, translated in zh_cat[section].items():
                if "prolonged" in source.lower() and "patholog" not in source:
                    self.assertNotIn("病理", translated, msg=source)

    def test_adbs_zone_residency_and_pattern_localization(self) -> None:
        """Verify Dual-Threshold aDBS Zone Residency header & HTML cards."""
        hdr_en = (
            "**:material/tune: Dual-Threshold aDBS Zone Residency** &nbsp; "
            ":gray-badge[Synced with Timeline Scope: Full Timeline]"
        )
        hdr_de = tr_text(hdr_en, lang="de")
        hdr_zh = tr_text(hdr_en, lang="zh")
        self.assertNotIn("Dual-Threshold aDBS Zone Residency", hdr_de)
        self.assertNotIn("Dual-Threshold aDBS Zone Residency", hdr_zh)
        self.assertNotIn("Synced with Timeline Scope", hdr_de)
        self.assertNotIn("Synced with Timeline Scope", hdr_zh)
        self.assertIn(":material/tune:", hdr_zh)
        self.assertIn(":gray-badge[", hdr_zh)

        sample_hemi_map = {
            "Left": {
                "upper_threshold": 1200.0,
                "lower_threshold": 650.0,
                "threshold_source": "Hardware Configured (Percept JSON)",
                "monitor_band_label": (
                    "Sense 1–3 · 19.53 Hz (17.0–22.0 Hz Low-Beta) · "
                    "10-min IPG Bins"
                ),
                "daytime_awake": {
                    "pct_below": 12.2,
                    "pct_between": 19.4,
                    "pct_above": 68.4,
                    "n_samples": 420,
                },
                "all_24h": {
                    "pct_below": 24.0,
                    "pct_between": 22.0,
                    "pct_above": 54.0,
                },
                "night_sleep": {
                    "pct_below": 58.5,
                    "n_samples": 180,
                },
                "clinical_guidance": (
                    "Daytime residency is 68.4% above Upper Threshold — "
                    "stimulation may remain pinned near Max Amp; consider "
                    "raising Upper Threshold toward Daytime P75."
                ),
            },
            "Right": {
                "upper_threshold": 980.0,
                "lower_threshold": 520.0,
                "threshold_source": "Simulated (Daytime P25 / P75)",
                "monitor_band_label": (
                    "Sense 9–11 · 21.48 Hz (18.0–24.0 Hz High-Beta) · "
                    "10-min IPG Bins"
                ),
                "daytime_awake": {
                    "pct_below": 25.0,
                    "pct_between": 50.0,
                    "pct_above": 25.0,
                    "n_samples": 420,
                },
                "all_24h": {
                    "pct_below": 31.0,
                    "pct_between": 48.0,
                    "pct_above": 21.0,
                },
                "night_sleep": {
                    "pct_below": 64.0,
                    "n_samples": 180,
                },
                "clinical_guidance": (
                    "Balanced daytime dual-threshold residency across Ramp "
                    "Down, Hold, and Ramp Up zones."
                ),
            },
        }
        forbidden_en = (
            "Left Hemisphere",
            "Right Hemisphere",
            "Daytime Awake Distribution",
            "Below · Ramp",
            "Target Hold",
            "Above · Ramp",
            "Nocturnal Sleep",
            "Calibration Note",
            "Hardware Configured",
            "10-min IPG Bins",
        )
        for lg in ("de", "zh"):
            with patch("core.i18n.get_ui_lang", return_value=lg):
                raw_html = TimelineViewMixin._build_bilateral_residency_html(
                    sample_hemi_map, colorblind_safe=False
                )
                loc_html = tr_html_fragment(raw_html, lang=lg)
            for en_frag in forbidden_en:
                self.assertNotIn(
                    en_frag,
                    loc_html,
                    msg=f"Untranslated '{en_frag}' in {lg} residency HTML",
                )
            self.assertIn("68.4%", loc_html)
            if lg == "zh":
                self.assertNotIn("Low-Beta", loc_html)
                self.assertNotIn("High-Beta", loc_html)
            self.assertIn("a.u.", loc_html)

    def test_tr_html_fragment_preserves_script_and_style_blocks(self) -> None:
        """Verify `<script>` and `<style>` stay byte-identical under i18n."""
        script_blk = (
            "<script>if (a < b && c > d) { const s = "
            '"Power Spectral Density (PSD)"; }</script>'
        )
        style_blk = (
            '<style>.card::after { content: "Left Hemisphere"; }</style>'
        )
        tip_en = (
            "Pure oscillatory Beta power strictly above the fitted 1/f^χ "
            "background slope. Eliminates contact surface-area and impedance "
            "baseline bias."
        )
        html_in = (
            f"{style_blk}"
            f'<div data-tip="{tip_en}">'
            "<span>Rank #1 Candidate Contact</span>"
            "</div>"
            f"{script_blk}"
        )
        for lg in ("de", "zh"):
            out = tr_html_fragment(html_in, lang=lg)
            self.assertIn(script_blk, out)
            self.assertIn(style_blk, out)
            self.assertNotIn("Rank #1 Candidate Contact", out)
            self.assertNotIn("Eliminates contact surface-area", out)
        from core import asset_loader

        asset_loader.load_asset_text("locales/en.json")
        self.assertTrue(
            any(":" in k for k in asset_loader._ASSET_CACHE),
            msg="Asset cache keys must include ':mtime' suffix",
        )

    def test_streamlit_delta_generator_i18n_adapter_preserves_values(
        self,
    ) -> None:
        """Verify `DeltaGenerator` wrappers localize UI without value drift."""
        captured: dict[str, Any] = {}

        def _fake_selectbox(_self: Any, *args: Any, **kwargs: Any) -> list[str]:
            captured["args"] = args
            captured["kwargs"] = kwargs
            return list(args[1]) if len(args) > 1 else []

        wrapped_sb = _make_dg_wrapper("selectbox", _fake_selectbox)
        opts = ["Custom Selection", "Outpatient Follow-Up"]

        with patch("core.i18n.get_ui_lang", return_value="zh"):
            res = wrapped_sb(
                object(),
                ":material/date_range: Display Epoch / Scope",
                opts,
                key="demo_preset_sb",
                help="Choose clinical workflow preset.",
            )
            self.assertEqual(res, opts)
            self.assertEqual(captured["args"][1], opts)
            self.assertNotEqual(
                captured["args"][0],
                ":material/date_range: Display Epoch / Scope",
            )
            fmt_fn = captured["kwargs"]["format_func"]
            self.assertEqual(fmt_fn("Outpatient Follow-Up"), "常规门诊随访")

            # Language switcher keys must keep their own pill formatter intact
            captured.clear()
            wrapped_sb(
                object(),
                "Language",
                ["en", "de", "zh"],
                key=KEY_TOP_UI_LANG_WIDGET,
                format_func=format_ui_lang_pill,
            )
            self.assertIs(
                captured["kwargs"]["format_func"], format_ui_lang_pill
            )

        df = pd.DataFrame({"Contact": ["1A", "1B"], "Impedance": [1100, 1250]})
        orig_cfg = {
            "Contact": {
                "label": "Contact",
                "help": "Physical electrode contact on this lead.",
            }
        }
        loc_cfg = _localize_column_config(df, orig_cfg, "zh")
        self.assertIsNotNone(loc_cfg)
        assert loc_cfg is not None
        self.assertEqual(orig_cfg["Contact"]["label"], "Contact")
        self.assertEqual(list(df.columns), ["Contact", "Impedance"])
        self.assertNotEqual(loc_cfg["Contact"]["label"], "Contact")
        self.assertNotEqual(
            loc_cfg["Contact"]["help"],
            "Physical electrode contact on this lead.",
        )

    def test_cached_lfp_timeline_roundtrip_and_combined_axis_localization(
        self,
    ) -> None:
        """Verify cached LFP timeline `ZH->EN`, `EN->DE->EN`, & `yaxis2`."""
        from streamlit.testing.v1 import AppTest

        self.assertIsNone(restore_plotly_english_base(None))
        self.assertEqual(restore_plotly_english_base("plain"), "plain")

        fig_html = go.Figure()
        fig_html.add_annotation(
            text=(
                "<b>Left LFP</b> "
                "<span style='color:#64748b;'>· Contacts 1–3 · 19.53 Hz</span>"
            ),
            showarrow=False,
        )
        fig_html.add_annotation(text="<b>123</b>", showarrow=False)
        localize_plotly_figure(fig_html, "zh")
        self.assertIn("左侧 LFP", fig_html.layout.annotations[0].text)
        self.assertIn("触点 1–3", fig_html.layout.annotations[0].text)
        self.assertEqual(fig_html.layout.annotations[1].text, "<b>123</b>")
        restore_plotly_english_base(fig_html)
        self.assertIn("<b>Left LFP</b>", fig_html.layout.annotations[0].text)
        self.assertIn("Contacts 1–3", fig_html.layout.annotations[0].text)

        def _timeline_i18n_app() -> None:
            import json as _json
            import streamlit as _st
            from core.i18n import KEY_UI_LANG as _K_LANG, set_ui_lang as _set_l
            from view import DataView as _DV

            lang_now = str(_st.session_state.get("req_lang", "en"))
            sub_mode = bool(_st.session_state.get("req_subplots", True))
            _st.session_state[_K_LANG] = lang_now
            _set_l(lang_now)
            plot_data = [
                {
                    "Hemisphere": "Left",
                    "DateTime": [
                        "2025-03-10T10:00:00Z",
                        "2025-03-10T10:10:00Z",
                        "2025-03-10T10:20:00Z",
                    ],
                    "LFP": [140.0, 165.0, 152.0],
                    "Amplitude": [1.8, 2.0, 1.9],
                    "SensingChannel": "ZERO_TWO_LEFT",
                    "MonitorFrequencyHz": 19.53,
                    "SensingChannelSequence": ["1–3", "1–3", "1–3"],
                    "MonitorFrequencySequence": [19.53, 19.53, 19.53],
                }
            ]
            vw = _DV()
            vw.display_lfp_trend_logs(
                plot_data,
                show_thresholds=False,
                use_subplots=sub_mode,
            )
            fig = vw._captured_report_figures[0]["fig"]
            _st.session_state["fig_traces"] = [
                {
                    "x": [str(v) for v in tr_o.x],
                    "y": [float(v) for v in tr_o.y],
                }
                for tr_o in fig.data[:2]
            ]
            _st.session_state["fig_dump"] = _json.dumps(
                fig.to_plotly_json(), default=str, ensure_ascii=False
            )

        cjk_re = re.compile(r"[\u4e00-\u9fff]")
        expected_x = [
            "2025-03-10T10:00:00Z",
            "2025-03-10T10:10:00Z",
            "2025-03-10T10:20:00Z",
        ]
        expected_lfp = [140.0, 165.0, 152.0]
        expected_amp = [1.8, 2.0, 1.9]

        # Full matrix: stacked (`use_subplots=True`) and combined
        # (`use_subplots=False`) across EN -> ZH -> ZH -> EN -> DE -> DE -> EN
        for sub_flag in (True, False):
            at_mat = AppTest.from_function(
                _timeline_i18n_app, default_timeout=60
            )
            at_mat.session_state["req_subplots"] = sub_flag
            for step_lang in ("en", "zh", "zh", "en", "de", "de", "en"):
                at_mat.session_state["req_lang"] = step_lang
                at_mat.run()
                self.assertEqual(len(at_mat.exception), 0)
                raw_dump = at_mat.session_state["fig_dump"]
                fig_obj = __import__("json").loads(raw_dump)

                # Numeric x/y trace values MUST remain 100% invariant
                data_traces = fig_obj["data"]
                trace_xy = at_mat.session_state["fig_traces"]
                self.assertGreaterEqual(len(data_traces), 2)
                self.assertEqual(trace_xy[0]["x"], expected_x)
                self.assertEqual(trace_xy[0]["y"], expected_lfp)
                self.assertEqual(trace_xy[1]["x"], expected_x)
                self.assertEqual(trace_xy[1]["y"], expected_amp)

                layout_obj = fig_obj["layout"]
                y1_title = layout_obj["yaxis"]["title"]["text"]
                y2_title = layout_obj["yaxis2"]["title"]["text"]
                hov0 = str(data_traces[0].get("hovertemplate", ""))
                anns = [
                    str(a.get("text", ""))
                    for a in layout_obj.get("annotations", [])
                ]

                if step_lang == "en":
                    self.assertIsNone(cjk_re.search(raw_dump), msg=raw_dump)
                    self.assertNotIn("Stimulationsamplitude", raw_dump)
                    self.assertNotIn("Kontakte", raw_dump)
                    self.assertEqual(y1_title, "LFP (a.u.)")
                    self.assertEqual(y2_title, "Amplitude (mA)")
                    self.assertIn("Left LFP", hov0)
                    if sub_flag:
                        self.assertTrue(
                            any(
                                "<b>Left LFP</b>" in a and "Contacts" in a
                                for a in anns
                            )
                        )
                elif step_lang == "zh":
                    self.assertIsNotNone(cjk_re.search(raw_dump))
                    self.assertEqual(y1_title, "LFP 功率 (a.u.)")
                    self.assertEqual(y2_title, "刺激幅值 (mA)")
                    self.assertNotIn("Left LFP", hov0)
                    self.assertIn("左侧 LFP", hov0)
                    if sub_flag:
                        self.assertTrue(
                            any("左侧 LFP" in a and "触点" in a for a in anns)
                        )
                else:
                    self.assertIsNone(cjk_re.search(raw_dump))
                    self.assertEqual(y1_title, "LFP (a.u.)")
                    self.assertEqual(y2_title, "Stimulationsamplitude (mA)")
                    self.assertNotIn("Left LFP", hov0)
                    self.assertIn("Links LFP", hov0)
                    if sub_flag:
                        self.assertTrue(
                            any(
                                "Links LFP" in a and "Kontakte" in a
                                for a in anns
                            )
                        )

        # Also verify initial render starting directly in ZH -> EN
        at_zh_first = AppTest.from_function(
            _timeline_i18n_app, default_timeout=60
        )
        at_zh_first.session_state["req_lang"] = "zh"
        at_zh_first.session_state["req_subplots"] = True
        at_zh_first.run()
        self.assertIsNotNone(
            cjk_re.search(at_zh_first.session_state["fig_dump"])
        )
        at_zh_first.session_state["req_lang"] = "en"
        at_zh_first.run()
        self.assertIsNone(cjk_re.search(at_zh_first.session_state["fig_dump"]))


if __name__ == "__main__":
    unittest.main()
