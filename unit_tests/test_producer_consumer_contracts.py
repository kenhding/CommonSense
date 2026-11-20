"""Producer / consumer contract tests.

These tests exist because unit tests that exercise each layer in isolation (or
that import the deployment bundle in the same process as the modular code)
cannot detect interface drift such as:

TypeError: quantify_beta_bursts_and_trends() got an unexpected keyword argument
'selected_peak_idx'

They check, for BOTH the modular code and the standalone deployment bundle:
1. Helper modules shipped with the deployment are byte-identical to the modular
  ones.
2. Every call site into fooof_analyzer / pats passes only keyword arguments the
  callee accepts (static AST check).
3. The parameter dict produced by the View is fully consumed by the Processor
  (no silently dropped keys).
4. Every result key the View reads from the Processor output actually exists in
  that output.
5. A stale, older fooof_analyzer module held in memory by a long-running server
  is reloaded, not called.
6. The deployment bundle runs end-to-end in its OWN import context (subprocess,
  cwd = deployment folder).
"""

import ast
import copy
import importlib
import inspect
import os
import subprocess
import sys
import textwrap
import unittest
from unittest.mock import patch

import numpy as np

CUR_DIR = os.path.dirname(os.path.abspath(__file__))
APP_DIR = os.path.dirname(CUR_DIR)
DEPLOY_DIR = os.path.join(APP_DIR, "deployment", "dbs-json")
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from model import DataModel
from processor import DataProcessor
from view import DataView

HELPER_MODULES = [
    os.path.join("dsp", "fooof_analyzer.py"),
    os.path.join("dsp", "pats.py"),
    os.path.join("dsp", "stim_artifact_remover.py"),
    os.path.join("core", "__init__.py"),
    os.path.join("core", "config.py"),
    os.path.join("core", "asset_loader.py"),
    os.path.join("core", "session_store.py"),
    os.path.join("core", "report_exporter.py"),
]
HELPER_FUNCS = {
    "quantify_beta_bursts_and_trends": "fooof_analyzer",
    "fit_fooof": "fooof_analyzer",
    "extract_canonical_beta_peak": "fooof_analyzer",
    "compute_robust_welch_psd": "fooof_analyzer",
    "preflight_ecg_gate": "pats",
    "run_pats": "pats",
}
CONSUMER_FILES = {
    "processor.py": os.path.join(APP_DIR, "processor.py"),
    "dsp/streaming.py": os.path.join(APP_DIR, "dsp", "streaming.py"),
    "dsp/fooof_bursts.py": os.path.join(APP_DIR, "dsp", "fooof_bursts.py"),
    "dsp/time_frequency.py": os.path.join(APP_DIR, "dsp", "time_frequency.py"),
    "dsp/monopolar_review.py": os.path.join(
        APP_DIR, "dsp", "monopolar_review.py"
    ),
    "deployment/main.py": os.path.join(DEPLOY_DIR, "main.py"),
}


def _load_module_from(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _bimodal_td(seconds=20.0, fs=250.0, seed=5):
    rng = np.random.default_rng(seed)
    t = np.arange(int(fs * seconds)) / fs
    sig = (
        3.0 * np.sin(2 * np.pi * 16.0 * t)
        + 1.8 * np.sin(2 * np.pi * 25.0 * t)
        + rng.normal(0.0, 0.8, t.size)
    )
    return [
        {
            "key": "ContractRec",
            "0-3-Left": {"TimeDomainData": sig.tolist(), "SampleRateInHz": fs},
        }
    ]


class TestProducerConsumerContracts(unittest.TestCase):
    def test_deployment_helper_modules_identical_to_modular(self):
        for fname in HELPER_MODULES:
            with (
                open(os.path.join(APP_DIR, fname), "rb") as a,
                open(os.path.join(DEPLOY_DIR, fname), "rb") as b,
            ):
                self.assertEqual(
                    a.read(),
                    b.read(),
                    f"deployment/dbs-json/{fname} differs from {fname}: copy it after editing the modular version",
                )
        with open(
            os.path.join(DEPLOY_DIR, "main.py"), "r", encoding="utf-8"
        ) as fh:
            main_src = fh.read()
        self.assertEqual(
            main_src.count('if __name__ == "__main__":'),
            1,
            (
                "deployment/dbs-json/main.py must have exactly "
                "one `if __name__ == '__main__':` entry point"
            ),
        )
        self.assertEqual(
            main_src.count("def main():"),
            1,
            (
                "deployment/dbs-json/main.py must have exactly "
                "one `def main():` definition"
            ),
        )

    def test_helper_call_sites_use_only_accepted_keywords(self):
        """Static AST check: every call to a helper function passes kwargs present in the callee signature
        of BOTH the modular and the deployment copy of the helper module."""
        callee_params = {}
        for label, base in [("modular", APP_DIR), ("deployment", DEPLOY_DIR)]:
            mods = {
                m: _load_module_from(
                    os.path.join(base, "dsp", f"{m}.py"),
                    f"_contract_{label}_{m}",
                )
                for m in ("fooof_analyzer", "pats")
            }
            for fn, mod_name in HELPER_FUNCS.items():
                sig = inspect.signature(getattr(mods[mod_name], fn))
                has_var_kw = any(
                    p.kind == p.VAR_KEYWORD for p in sig.parameters.values()
                )
                callee_params[(label, fn)] = (set(sig.parameters), has_var_kw)

        violations = []
        n_calls = 0
        for c_label, c_path in CONSUMER_FILES.items():
            with open(c_path, encoding="utf-8") as fh:
                tree = ast.parse(fh.read())
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                name = (
                    node.func.id
                    if isinstance(node.func, ast.Name)
                    else (
                        node.func.attr
                        if isinstance(node.func, ast.Attribute)
                        else None
                    )
                )
                if name not in HELPER_FUNCS:
                    continue
                n_calls += 1
                for kw in node.keywords:
                    if kw.arg is None:
                        continue
                    for h_label in ("modular", "deployment"):
                        params, var_kw = callee_params[(h_label, name)]
                        if kw.arg not in params and not var_kw:
                            violations.append(
                                f"{c_label}:{node.lineno} {name}({kw.arg}=...) not accepted by {h_label} helper"
                            )
        self.assertGreater(n_calls, 5, "Expected to find helper call sites")
        self.assertEqual(violations, [], "\n".join(violations))

    def test_view_param_dict_fully_consumed_by_processor(self):
        """Keys produced by DataView._extract_single_channel_burst_params must be read by
        DataProcessor.prepare_brainsense_beta_burst_and_trends (per-channel `ch_cfg.get(...)`)."""
        for label, view_cls, proc_src in [
            (
                "modular",
                DataView,
                inspect.getsource(
                    DataProcessor.prepare_brainsense_beta_burst_and_trends
                ),
            ),
        ]:
            with patch("streamlit.session_state", new_callable=dict):
                produced = set(
                    view_cls._extract_single_channel_burst_params(
                        "x_0", fallback_prefix="x"
                    ).keys()
                )
            tree = ast.parse(textwrap.dedent(proc_src))
            consumed = {
                n.args[0].value
                for n in ast.walk(tree)
                if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
                and n.func.attr == "get"
                and isinstance(n.func.value, ast.Name)
                and n.func.value.id == "ch_cfg"
                and n.args
                and isinstance(n.args[0], ast.Constant)
            }
            missing = produced - consumed
            self.assertEqual(
                missing,
                set(),
                f"{label}: view produces keys the processor never reads: {missing}",
            )

        # Deployment: same check on the bundled classes
        dep = sys.modules.get("deployment_main") or _load_module_from(
            os.path.join(DEPLOY_DIR, "main.py"), "deployment_main"
        )
        with patch("streamlit.session_state", new_callable=dict):
            produced = set(
                dep.DataView._extract_single_channel_burst_params(
                    "x_0", fallback_prefix="x"
                ).keys()
            )
        src = textwrap.dedent(
            inspect.getsource(
                dep.DataProcessor.prepare_brainsense_beta_burst_and_trends
            )
        )
        consumed = {
            n.args[0].value
            for n in ast.walk(ast.parse(src))
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr == "get"
            and isinstance(n.func.value, ast.Name)
            and n.func.value.id == "ch_cfg"
            and n.args
            and isinstance(n.args[0], ast.Constant)
        }
        self.assertEqual(
            produced - consumed,
            set(),
            "deployment: view keys not consumed by processor",
        )

    def test_view_reads_only_keys_the_processor_produces(self):
        """Every `analysis.get("k")` / `beta_pk.get("k")` / `fooof_global.get("k")` the beta-burst and
        time-frequency renderers read must exist in the real producer output."""
        DataProcessor._BETA_BURST_CHANNEL_CACHE.clear()
        out = DataProcessor.prepare_brainsense_beta_burst_and_trends(
            _bimodal_td()
        )[0]
        producer_keys = {
            "analysis": set(out.keys()),
            "fooof_item": set(out.keys()),
            "beta_pk": set(out["beta_peak"].keys()),
            "b_pk": set(out["beta_peak"].keys()),
            "fooof_global": set(out["fooof_global"].keys()),
        }
        renderers = [
            DataView._render_stage1_fooof_card,
            DataView._render_stage2_burst_card,
            DataView._render_target_beta_peak_switch,
            DataView.display_brainsense_time_frequency_map,
        ]
        missing = []
        for fn in renderers:
            tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
            for n in ast.walk(tree):
                if (
                    isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Attribute)
                    and n.func.attr == "get"
                    and isinstance(n.func.value, ast.Name)
                    and n.func.value.id in producer_keys
                    and n.args
                    and isinstance(n.args[0], ast.Constant)
                    and isinstance(n.args[0].value, str)
                ):
                    obj, key = n.func.value.id, n.args[0].value
                    if key not in producer_keys[obj]:
                        missing.append(f"{fn.__name__}: {obj}.get({key!r})")
        # Keys the renderers read that are set by the processor wrapper (not
        # fooof_analyzer) are included in `out`.
        self.assertEqual(
            missing,
            [],
            "View reads keys the producer never emits:\n" + "\n".join(missing),
        )

    def test_stale_in_memory_fooof_module_is_reloaded(self):
        """Simulate a long-running Streamlit server that still holds an older
        fooof_analyzer (v1 signature).
        """
        mod = sys.modules["fooof_analyzer"]
        real_api = mod.FOOOF_ANALYZER_API_VERSION

        def old_signature(
            signal,
            fs=250.0,
            f_range=(1.0, 40.0),
            beta_range=(13.0, 30.0),
            percentile_threshold=75.0,
            min_burst_ms=100.0,
            prolonged_burst_ms=400.0,
            window_sec=4.0,
            step_sec=1.0,
            manual_cf=None,
            max_n_peaks=4,
            min_peak_height=0.08,
            peak_width_limits=(1.5, 12.0),
            proximity_threshold=2.0,
            aperiodic_mode="fixed",
            opt_model="default",
            ignore_line_hz=None,
            sort_peaks_by="frequency",
        ):
            raise AssertionError("stale v1 function must never be called")

        try:
            mod.quantify_beta_bursts_and_trends = old_signature
            del mod.FOOOF_ANALYZER_API_VERSION
            DataProcessor._BETA_BURST_CHANNEL_CACHE.clear()
            res = DataProcessor.prepare_brainsense_beta_burst_and_trends(
                _bimodal_td(), channel_params={0: {"selected_peak_idx": 1}}
            )
            self.assertTrue(res[0]["success"])
            self.assertEqual(
                sys.modules["fooof_analyzer"].FOOOF_ANALYZER_API_VERSION,
                real_api,
            )
        finally:
            fresh = importlib.reload(sys.modules["fooof_analyzer"])
            self.assertIsNot(
                fresh.quantify_beta_bursts_and_trends, old_signature
            )

    def test_deployment_bundle_end_to_end_in_its_own_import_context(self):
        """Run deployment/dbs-json/main.py in a subprocess with cwd = deployment
        folder and ONLY that folder on sys.path, then push View-produced params
        through Model -> Processor -> fooof_analyzer -> View renderers.
        """
        script = textwrap.dedent(r"""
            import sys, os, importlib.util
            sys.path = [os.getcwd()] + [p for p in sys.path if p and os.path.abspath(p) != os.environ["MODULAR_APP_DIR"]]
            from unittest.mock import patch, MagicMock
            import numpy as np
            spec = importlib.util.spec_from_file_location("dep_main", os.path.join(os.getcwd(), "main.py"))
            m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
            from dsp import fooof_analyzer, pats
            assert os.path.dirname(fooof_analyzer.__file__) == os.path.join(os.getcwd(), "dsp"), fooof_analyzer.__file__
            assert os.path.dirname(pats.__file__) == os.path.join(os.getcwd(), "dsp"), pats.__file__
            fs = 250.0; t = np.arange(int(fs * 20)) / fs; rng = np.random.default_rng(5)
            sig = 3*np.sin(2*np.pi*16*t) + 1.8*np.sin(2*np.pi*25*t) + rng.normal(0, .8, t.size)
            td = [{"key": "Rec", "0-3-Left": {"TimeDomainData": sig.tolist(), "SampleRateInHz": fs}}]
            ss = {"bb_0_fooof_target_peak": "Peak 2 · 25.0 Hz · High-Beta · 1.0 dB"}
            with patch("streamlit.session_state", ss), patch("streamlit.plotly_chart"):
                view = m.DataView(); model = m.DataModel()
                params = view.display_beta_burst_settings("bb")
                assert params["channel_params"][0]["selected_peak_idx"] == 1, params["channel_params"][0]
                data = model.get_brainsense_beta_burst_data(td, params)
                assert abs(data[0]["beta_peak"]["cf"] - 25.0) < 1.5, data[0]["beta_peak"]["cf"]
                view.display_beta_burst_and_fooof_trends(data, key_prefix="bb")
                spec_d = model.get_brainsense_spectrogram_data(td) if hasattr(model, "get_brainsense_spectrogram_data") else m.DataProcessor.prepare_brainsense_timedomain_spectrogram(td)
                view.display_brainsense_time_frequency_map(spec_d, "Spectrogram", fooof_data=data)
                cropped = model.crop_timedomain_interval(td, 0.0, 10.0, concatenate_gaps=True)
                assert len(cropped[0]["0-3-Left"]["TimeDomainData"]) == 2500
                g = m.DataProcessor.apply_pats_ecg_removal(td, {"fast_mode": True, "template_mode": "aggressive"})
                assert "diagnostics" in g
            print("CONTRACT_OK", fooof_analyzer.FOOOF_ANALYZER_API_VERSION)
        """)
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=DEPLOY_DIR,
            capture_output=True,
            text=True,
            timeout=300,
            env={**os.environ, "MODULAR_APP_DIR": os.path.abspath(APP_DIR)},
        )
        self.assertIn(
            "CONTRACT_OK",
            proc.stdout,
            f"stdout:\n{proc.stdout[-3000:]}\nstderr:\n{proc.stderr[-6000:]}",
        )

    # 7
    # ─────────────────────────────────────────────────────────────────────────
    def test_multi_visit_impedance_streaming_and_event_fft_producer_consumer_contracts(
        self,
    ):
        """Feed real DataModel / DataProcessor outputs directly into DataView
          consumers for:
        1. Multi-visit Impedance (`process_impedance_data` ->
          `display_impedance_matrix_heatmaps`)
        2. BrainSense Streaming with PairedLfp (`0 mA` amplitude & `0`
          unconfigured aDBS thresholds -> `display_brainsense_streaming`)
        3. Patient Event Frequency Snapshot Spectra (`filter_frequency_snapshot`
          -> `display_lfp_frequency`)
        4. Chronic LFP Timeline with Patient Events (`prepare_plotting_lfp_data`
          -> `display_lfp_trend_logs`)
        """
        import json

        visit1 = {
            "SessionDate": "2025-01-10T09:00:00Z",
            "DeviceInformation": {"Initial": {"Neurostimulator": "Percept PC"}},
            "LeadConfiguration": {
                "Final": [
                    {
                        "Hemisphere": "HemisphereLocationDef.Left",
                        "Model": "LeadModelDef.SENSIIGHT_B33005",
                    }
                ]
            },
            "Impedance": [
                {
                    "ImpedanceStatus": "ImpedanceStatusDef.OK",
                    "TestCurrentMA": 0.04,
                    "Hemisphere": [
                        {
                            "Hemisphere": "HemisphereLocationDef.Left",
                            "SessionImpedance": {
                                "Monopolar": [
                                    {
                                        "Electrode2": "ElectrodeDef.Case",
                                        "Electrode1": "ElectrodeDef.Four",
                                        "ResultValue": 1150,
                                    }
                                ],
                                "Bipolar": [
                                    {
                                        "Electrode2": "ElectrodeDef.Zero",
                                        "Electrode1": "ElectrodeDef.One",
                                        "ResultValue": 1820,
                                    }
                                ],
                            },
                        }
                    ],
                }
            ],
            "DiagnosticData": {
                "LFPTrendLogs": {
                    "HemisphereLocationDef.Left": {
                        "2025-01-10T00:00:00Z": [
                            {
                                "DateTime": "2025-01-10T08:00:00Z",
                                "LFP": 510,
                                "AmplitudeInMilliAmps": 1.8,
                            },
                            {
                                "DateTime": "2025-01-10T08:10:00Z",
                                "LFP": 540,
                                "AmplitudeInMilliAmps": 1.8,
                            },
                        ]
                    }
                },
                "LfpFrequencySnapshotEvents": [
                    {
                        "DateTime": "2025-01-10T08:05:00Z",
                        "EventID": i,
                        "EventName": "Medication Wearing Off"
                        if i % 2 == 0
                        else "Dyskinesia",
                        "LfpFrequencySnapshotEvents": {
                            "HemisphereLocationDef.Left": {
                                "SenseID": "SensingElectrodeConfigDef.ZERO_AND_TWO",
                                "Frequency": [0.0, 10.0, 20.0, 30.0, 90.0],
                                "FFTBinData": [
                                    -1,
                                    1.0 + 0.1 * i,
                                    2.5 + 0.2 * i,
                                    0.8 + 0.05 * i,
                                    -1,
                                ],
                            },
                            "HemisphereLocationDef.Right": {
                                "SenseID": "SensingElectrodeConfigDef.EIGHT_AND_TEN",
                                "Frequency": [0.0, 10.0, 20.0, 30.0, 90.0],
                                "FFTBinData": [
                                    -1,
                                    0.9 + 0.1 * i,
                                    2.1 + 0.15 * i,
                                    0.7 + 0.05 * i,
                                    -1,
                                ],
                            },
                        },
                    }
                    for i in range(1, 9)
                ],
            },
        }
        visit2 = {
            "SessionDate": "2025-02-15T10:00:00Z",
            "DeviceInformation": {"Initial": {"Neurostimulator": "Percept PC"}},
            "LeadConfiguration": {
                "Final": [
                    {
                        "Hemisphere": "HemisphereLocationDef.Left",
                        "Model": "LeadModelDef.SENSIIGHT_B33005",
                    }
                ]
            },
            "Impedance": [
                {
                    "ImpedanceStatus": "ImpedanceStatusDef.OK",
                    "TestCurrentMA": 0.04,
                    "Hemisphere": [
                        {
                            "Hemisphere": "HemisphereLocationDef.Left",
                            "SessionImpedance": {
                                "Monopolar": [
                                    {
                                        "Electrode2": "ElectrodeDef.Case",
                                        "Electrode1": "ElectrodeDef.Four",
                                        "ResultValue": 1090,
                                    }
                                ],
                                "Bipolar": [
                                    {
                                        "Electrode2": "ElectrodeDef.Zero",
                                        "Electrode1": "ElectrodeDef.One",
                                        "ResultValue": 1760,
                                    }
                                ],
                            },
                        }
                    ],
                }
            ],
            "BrainSenseTimeDomain": [
                {
                    "FirstPacketDateTime": "2025-02-15T10:05:00.000Z",
                    "Channel": "ZERO_TWO_LEFT",
                    "SampleRateInHz": 250,
                    "TicksInMses": "0,250,500",
                    "GlobalPacketSizes": "62,62,63",
                    "TimeDomainData": [
                        float(np.sin(k * 0.2) * 15.0) for k in range(187)
                    ],
                }
            ],
            "BrainSenseLfp": [
                {
                    "FirstPacketDateTime": "2025-02-15T10:05:00.000Z",
                    "Channel": "ZERO_TWO_LEFT",
                    "SampleRateInHz": 2,
                    "TherapySnapshot": {
                        "Left": {
                            "FrequencyInHertz": 19.53,
                            "UpperLfpThreshold": 0,
                            "LowerLfpThreshold": 0,
                        }
                    },
                    "LfpData": [
                        {"TicksInMs": 0, "Left": {"LFP": 920, "mA": 0.0}},
                        {"TicksInMs": 500, "Left": {"LFP": 950, "mA": 0.0}},
                        {"TicksInMs": 1000, "Left": {"LFP": 990, "mA": 0.0}},
                    ],
                }
            ],
        }

        m = DataModel()
        m.load_and_process_multi(
            [
                json.dumps(visit1).encode("utf-8"),
                json.dumps(visit2).encode("utf-8"),
            ],
            ["visit1.json", "visit2.json"],
        )
        v = DataView()

        captured_figs = []
        captured_dfs = []
        with (
            patch(
                "streamlit.plotly_chart",
                side_effect=lambda fig, *a, **kw: captured_figs.append(fig),
            ),
            patch(
                "view.AgGrid",
                side_effect=lambda df, *a, **kw: captured_dfs.append(df),
            ),
            patch(
                "streamlit.dataframe",
                side_effect=lambda df, *a, **kw: captured_dfs.append(df),
            ),
        ):
            # 1. Producer -> Consumer: Multi-visit Impedance
            imp_data = m.get_data("Impedance")
            v.display_impedance_matrix_heatmaps(imp_data)
            self.assertGreaterEqual(len(captured_dfs), 1)
            self.assertIn("Left Four", captured_dfs[0].columns)

            # 2. Producer -> Consumer: BrainSense Streaming with PairedLfp (0 mA
            # & 0 unconfigured thresholds)
            captured_figs.clear()
            rec_df = m.get_brainsense_timedomain_records()
            td_data = m.get_data(
                "BrainSense Streaming",
                selected_records=rec_df,
                outlier_threshold=None,
                bandpass_filter=False,
            )
            ch_dict = [
                val for val in td_data[0].values() if isinstance(val, dict)
            ][0]
            self.assertIsNone(ch_dict["PairedLfp"]["upper_thresh"])
            self.assertIsNone(ch_dict["PairedLfp"]["lower_thresh"])
            v.display_brainsense_streaming(td_data)
            self.assertGreaterEqual(len(captured_figs), 1)
            td_fig = captured_figs[0]
            trace_names = [t.name for t in td_fig.data]
            self.assertTrue(
                any("On-Chip LFP Power" in (n or "") for n in trace_names)
            )
            self.assertFalse(
                any("aDBS Threshold" in (n or "") for n in trace_names)
            )
            # Check secondary y-axis on Row 2 (yaxis3) has non-negative range
            # [0.0, ma_hi]
            y3_range = list(td_fig.layout.yaxis3.range)
            self.assertEqual(y3_range[0], 0.0)
            self.assertGreater(y3_range[1], 0.0)

            # 3. Producer -> Consumer: Patient Event Frequency Snapshot Spectra
            # (PSD)
            import pandas as pd

            captured_figs.clear()
            selected_dates = m.get_lfp_log_dates(
                "Chronic LFP Timeline (Trend Logs)"
            )
            m.update_selected_lfp_dates(selected_dates)
            ev_df = pd.DataFrame(
                m.get_event_log_dates(
                    snapshot_only=False, filter_by_selected_dates=True
                )
            )
            fft_ev_df = ev_df[ev_df["Frequency Snapshot"] == True]
            fft_plot_data = m.get_data(
                "LFP Frequency Snapshot Events", selected_events=fft_ev_df
            )
            fft_fig = v.display_lfp_frequency(fft_plot_data)
            self.assertGreater(len(fft_fig.data), 0)
            self.assertEqual(
                fft_fig.layout.yaxis.title.text, "Amplitude (a.u.)"
            )
            toself_traces = [
                t for t in fft_fig.data if getattr(t, "fill", None) == "toself"
            ]
            self.assertGreater(len(toself_traces), 0)
            for t_poly in toself_traces:
                self.assertTrue(
                    np.all(np.isfinite(np.asarray(t_poly.y, dtype=float)))
                )

            # 4. Producer -> Consumer: Chronic LFP Timeline with interactive
            # Event Markers
            captured_figs.clear()
            # Add a second trend day in visit2 so there is a >4h gap bridged by
            # a midpoint sentinel (LFP=None)
            m._json_data["DiagnosticData"]["LFPTrendLogs"][
                "HemisphereLocationDef.Left"
            ]["2025-02-15T00:00:00Z"] = [
                {
                    "DateTime": "2025-02-15T09:00:00Z",
                    "LFP": 620,
                    "AmplitudeInMilliAmps": 2.0,
                },
                {
                    "DateTime": "2025-02-15T09:10:00Z",
                    "LFP": 640,
                    "AmplitudeInMilliAmps": 2.0,
                },
            ]
            selected_dates = m.get_lfp_log_dates(
                "Chronic LFP Timeline (Trend Logs)"
            )
            m.update_selected_lfp_dates(selected_dates)
            trend_plot_data = m.get_data(
                "Chronic LFP Timeline (Trend Logs)",
                selected_dates=selected_dates,
                active_threshold=m.get_lfp_threshold_in_active_group(),
                outlier_threshold=None,
                gap_threshold_hours=4.0,
                raw_json=m._json_data,
            )
            v.display_lfp_trend_logs(trend_plot_data, ev_df)
            self.assertGreaterEqual(len(captured_figs), 1)
            trend_fig = captured_figs[0]
            self.assertTrue(
                any(t.name == "Event Marker" for t in trend_fig.data)
            )
            self.assertEqual(len(trend_fig.layout.shapes or []), 0)

            # 5. Producer -> Consumer: Circadian Actigraphy Heatmap (Compact
            # mode collapses gap-bridge sentinels)
            captured_figs.clear()
            v.display_circadian_actigraphy_heatmap(trend_plot_data)
            self.assertGreaterEqual(len(captured_figs), 1)
            circ_fig = captured_figs[0]
            self.assertEqual(circ_fig.layout.yaxis.type, "category")
            hm_traces = [
                t
                for t in circ_fig.data
                if getattr(t, "type", None) == "heatmap"
            ]
            self.assertGreaterEqual(len(hm_traces), 1)
            # Only the 2 real recorded dates (2025-01-10, 2025-02-15) should
            # appear; midpoint sentinel (2025-01-28) must be excluded
            self.assertEqual(list(hm_traces[0].y), ["2025-01-10", "2025-02-15"])

            # 6. Producer -> Consumer: Modality Detection Summary uses plain '✓'
            # / '—', Data Selection omits file counts, Date Filter defaults to
            # all dates
            captured_dfs.clear()
            v.display_multi_file_info(
                m.loaded_file_names, m.modality_file_summary
            )
            self.assertGreaterEqual(len(captured_dfs), 1)
            statuses = set(captured_dfs[0]["Status"].tolist())
            self.assertTrue(statuses.issubset({"✓", "—"}))
            all_Dates = v.display_date_filter(selected_dates, "test_df")
            self.assertEqual(all_Dates, selected_dates)

    def test_monopolar_review_ranking_and_deployment_docstring_guardrail(self):
        """Verify:
        1. deployment/dbs-json/main.py has zero bare top-level string literals
          after statement 0
        (preventing Streamlit magic from printing bundled module docstrings at
          the top of the app).
        2. 1-Click Survey Companion Pass Grouping
          (expand_survey_companion_passes) groups the 3 passes
        (Ring + Horizontal Segment + Vertical Segment) of a 15-channel
          hemisphere survey.
        3. Tier 1 MCR Ranking (prepare_monopolar_review_ranking) across all 3
          published projection
        algorithms (Behnke 2026 Euclidean, Strelow 2022 Distance-Weighted, Busch
          2023 DirectionalxLevel)
        and feature modes (FOOOF Periodic Beta, Raw Beta, Burst >400ms, LZC
          Complexity fallback),
        plus 2-panel Lead & Polar visualization
          (_build_mcr_lead_and_polar_figure).
        """
        import ast
        import os

        # 1. Verify deployment/dbs-json/main.py has no bare top-level string
        # literals
        deploy_main = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "deployment",
            "dbs-json",
            "main.py",
        )
        if os.path.exists(deploy_main):
            with open(deploy_main, "r", encoding="utf-8") as f:
                tree = ast.parse(f.read(), filename=deploy_main)
            bare_strings = [
                stmt.lineno
                for idx, stmt in enumerate(tree.body)
                if idx > 0
                and isinstance(stmt, ast.Expr)
                and isinstance(getattr(stmt, "value", None), ast.Constant)
                and isinstance(stmt.value.value, str)
            ]
            self.assertEqual(
                bare_strings,
                [],
                f"Bare top-level docstrings found in main.py at lines: {bare_strings}",
            )

        # 2. Construct synthetic 3-pass 15-channel Left SenSight survey with a
        # 20 Hz beta generator centered at 1C
        fs = 250.0
        t = np.arange(0, 10.0, 1.0 / fs)
        rng = np.random.default_rng(42)

        def _make_sig(amp_20hz, phase_rad=0.0):
            return list(
                amp_20hz * np.sin(2.0 * np.pi * 20.0 * t + phase_rad)
                + 0.35 * rng.standard_normal(len(t))
            )

        survey_records = []
        # Pass 1: 6 Ring channels at 12:00:00 (0-1 and 1-2 have 180 deg phase
        # reversal across contact 1)
        ring_specs = [
            ("ZERO_THREE_LEFT_RING", 1.2, 0.0),
            ("ONE_THREE_LEFT_RING", 1.4, 0.0),
            ("ZERO_TWO_LEFT_RING", 2.8, 0.0),
            ("ZERO_ONE_LEFT_RING", 2.4, 0.0),
            ("ONE_TWO_LEFT_RING", 2.3, np.pi),
            ("TWO_THREE_LEFT_RING", 1.0, np.pi),
        ]
        for ch_raw, amp, ph in ring_specs:
            survey_records.append(
                {
                    "FirstPacketDateTime": "2025-05-09T12:00:00.000Z",
                    "Channel": ch_raw,
                    "Pass": "SenseMontagePassDef.FIRST_PASS",
                    "SampleRateInHz": 250,
                    "TimeDomainData": _make_sig(amp, ph),
                }
            )
        # Pass 2: 6 Horizontal Segment channels at 12:01:20 (strongest on 1C
        # pairs: 1A-1C, 1B-1C)
        hseg_specs = [
            ("ONE_A_ONE_B_LEFT_SEGMENT", 1.1, 0.0),
            ("ONE_B_ONE_C_LEFT_SEGMENT", 3.5, 0.0),
            ("ONE_A_ONE_C_LEFT_SEGMENT", 3.4, 0.0),
            ("TWO_A_TWO_B_LEFT_SEGMENT", 0.9, 0.0),
            ("TWO_B_TWO_C_LEFT_SEGMENT", 1.7, 0.0),
            ("TWO_A_TWO_C_LEFT_SEGMENT", 1.6, 0.0),
        ]
        for ch_raw, amp, ph in hseg_specs:
            survey_records.append(
                {
                    "FirstPacketDateTime": "2025-05-09T12:01:20.000Z",
                    "Channel": ch_raw,
                    "Pass": "SenseMontagePassDef.FIRST_PASS",
                    "SampleRateInHz": 250,
                    "TimeDomainData": _make_sig(amp, ph),
                }
            )
        # Pass 3: 3 Vertical Segment channels at 12:01:55 (strongest on 1C-2C)
        vseg_specs = [
            ("ONE_A_TWO_A_LEFT_SEGMENT", 1.2, 0.0),
            ("ONE_B_TWO_B_LEFT_SEGMENT", 1.5, 0.0),
            ("ONE_C_TWO_C_LEFT_SEGMENT", 3.6, 0.0),
        ]
        for ch_raw, amp, ph in vseg_specs:
            survey_records.append(
                {
                    "FirstPacketDateTime": "2025-05-09T12:01:55.000Z",
                    "Channel": ch_raw,
                    "Pass": "SenseMontagePassDef.SECOND_PASS",
                    "SampleRateInHz": 250,
                    "TimeDomainData": _make_sig(amp, ph),
                }
            )

        raw_json = {
            "LfpMontageTimeDomain": survey_records,
            "LFPMontage": [
                {
                    "Hemisphere": "HemisphereLocationDef.Left",
                    "SensingElectrodes": "SenseElectrodesDef.ONE_C_TWO_C",
                    "ArtifactStatus": "ArtifactStatusDef.ARTIFACT_NOT_PRESENT",
                    "PeakFrequencyInHertz": 20.0,
                    "PeakMagnitudeInMicroVolt": 3.5,
                }
            ],
            "LeadConfiguration": {
                "Final": [
                    {
                        "Hemisphere": "HemisphereLocationDef.Left",
                        "Model": "LeadModelDef.SENSIGHT_B33005",
                        "Target": "TargetBlankingDef.STN",
                    }
                ]
            },
            "Groups": {
                "Final": [
                    {
                        "GroupId": "GroupIdDef.GROUP_A",
                        "ActiveGroup": True,
                        "ProgramSettings": {
                            "LeftHemisphere": {
                                "Programs": [
                                    {
                                        "AmplitudeInMilliAmps": 1.8,
                                        "Electrodes": [
                                            {
                                                "Electrode": "ElectrodeDef.Lead0_1C",
                                                "ElectrodeType": "ElectrodeTypeDef.Cathode",
                                            },
                                            {
                                                "Electrode": "ElectrodeDef.Case",
                                                "ElectrodeType": "ElectrodeTypeDef.Anode",
                                            },
                                        ],
                                    }
                                ]
                            }
                        },
                    }
                ]
            },
        }

        m = DataModel()
        m._json_data = raw_json
        all_df = m.get_lfp_montage_timedomain_records()
        self.assertEqual(len(all_df), 3)
        self.assertIn("Survey Pass", all_df.columns)
        self.assertIn("Pass 1/3: Rings", str(all_df.iloc[0]["Survey Pass"]))
        self.assertIn(
            "Pass 2/3: Horiz Segments", str(all_df.iloc[1]["Survey Pass"])
        )
        self.assertIn(
            "Pass 3/3: Vert Segments", str(all_df.iloc[2]["Survey Pass"])
        )

        # Selecting just 1 pass row expands to all 3 passes (15 channels)
        expanded_df = DataProcessor.expand_survey_companion_passes(
            all_df.iloc[[0]], all_df
        )
        self.assertEqual(len(expanded_df), 3)

        td_data = m.get_data(
            "LFP Montage Time Domain (Brainsense Surveys)",
            selected_records=expanded_df,
            outlier_threshold=None,
            bandpass_filter={},
        )
        self.assertEqual(len(td_data), 3)

        for method in ("behnke", "strelow", "busch", "consensus"):
            for feat in (
                "fooof_periodic_13_30",
                "raw_beta",
                "burst_long_pct",
                "complexity_fallback",
            ):
                res = m.get_brainsense_monopolar_review_data(
                    td_data, {"method": method, "feature_mode": feat}
                )
                self.assertIn("Left", res["hemispheres"])
                h_res = res["hemispheres"]["Left"]
                self.assertEqual(h_res["n_bipolar_channels"], 15)
                self.assertEqual(h_res["n_passes"], 3)
                self.assertFalse(h_res["ring_anchored"])
                self.assertEqual(len(h_res["contact_rows"]), 6)
                if feat in ("fooof_periodic_13_30", "raw_beta"):
                    if method in ("behnke", "strelow"):
                        self.assertEqual(len(h_res["weight_matrix"]), 6)
                        self.assertEqual(len(h_res["contrib_matrix"]), 6)
                    elif method == "busch":
                        self.assertEqual(
                            len(
                                h_res["methods"]["busch"][
                                    "spectral_components"
                                ]["contact_spectra"]
                            ),
                            6,
                        )
                    # Contact 1C (240° Posteromedial) must be Rank #1 AND drive
                    # circular CoG, steering label, and fractional split keys.
                    self.assertEqual(h_res["top1_contact"], "1C")
                    self.assertEqual(h_res["agreement"]["agreed_contact"], "1C")
                    self.assertEqual(
                        h_res["agreement"]["contact_support"]["1C"], 3
                    )
                    self.assertGreaterEqual(h_res["theta_cog_deg"], 180.0)
                    self.assertLess(h_res["theta_cog_deg"], 300.0)
                    self.assertIn("Segment C", h_res["steering_recommendation"])
                    seg_splits = h_res["fractional_split"]["segment_splits"]
                    self.assertIn("1C", seg_splits)
                    self.assertEqual(max(seg_splits, key=seg_splits.get), "1C")
                    self.assertEqual(sum(seg_splits.values()), 100)
                self.assertIn("1C", h_res["active_clinical_contacts"])
                self.assertTrue(
                    any(
                        pr["is_reversal"] and pr["shared_contact"] == "1"
                        for pr in h_res["phase_reversals"]
                    )
                )

        v = DataView()
        res_anc = m.get_brainsense_monopolar_review_data(
            td_data,
            {
                "method": "behnke",
                "feature_mode": "fooof_periodic_13_30",
            },
        )
        self.assertFalse(res_anc["hemispheres"]["Left"]["ring_anchored"])
        res_def = m.get_brainsense_monopolar_review_data(
            td_data,
            {"method": "behnke", "feature_mode": "fooof_periodic_13_30"},
        )
        fig_s1 = v._build_mcr_step1_bipolar_inspector_figure(
            res_def["hemispheres"]["Left"]
        )
        self.assertGreaterEqual(len(fig_s1.data), 2)
        fig_s2 = v._build_mcr_step2_weight_matrix_figure(
            res_def["hemispheres"]["Left"]
        )
        self.assertEqual(len(fig_s2.data), 2)

        # Verify standalone local .svg files in assets/leads/ and Pure Frontend
        # Interactive HTML Component
        import re as _re
        import xml.etree.ElementTree as _ET

        svg_dir_tpl = v._load_lead_svg_template(is_directional=True)
        svg_omni_tpl = v._load_lead_svg_template(is_directional=False)
        self.assertNotIn("MCR_DYNAMIC_CONTACTS_START", svg_dir_tpl)
        self.assertNotIn("MCR_DYNAMIC_CONTACTS_START", svg_omni_tpl)
        self.assertIn('data-role="zcog-marker"', svg_dir_tpl)
        self.assertIn('data-role="zcog-marker"', svg_omni_tpl)
        self.assertIn('data-role="theta-vector"', svg_dir_tpl)
        self.assertIn('class="mcr-contact-shape"', svg_dir_tpl)
        self.assertIn('class="mcr-contact-shape"', svg_omni_tpl)
        self.assertIsNotNone(_ET.fromstring(svg_dir_tpl))
        self.assertIsNotNone(_ET.fromstring(svg_omni_tpl))

        html_comp = v._build_mcr_interactive_html_component(
            res_def["hemispheres"]["Left"], key_prefix="test_mcr"
        )
        self.assertNotIn("base64,", html_comp)
        self.assertIn("\\u003csvg", html_comp)
        self.assertIn('data-role="zcog-marker"', html_comp)
        self.assertIn('data-role="theta-vector"', html_comp)
        self.assertIn('data-contact="1C"', html_comp)
        script_match = _re.search(r"<script>([\s\S]*?)</script>", html_comp)
        self.assertIsNotNone(script_match)
        self.assertNotIn("<", script_match.group(1))

    def test_ast_all_self_and_cls_attributes_exist_and_survey_cfc_pipeline(
        self,
    ):
        """1. AST Attribute Contract Audit: Parse every source file (view.py,
          model.py, processor.py,
        controller.py, and all 4 domain mixins) and verify that every
          `self.<attr>` and `cls.<attr>`
        accessed in any method exists on the composed class or instance.
        2. Survey -> 2D PAC Comodulogram & 1D Time-Resolved CFC
          Producer-Consumer Pipeline:
        Verify `get_brainsense_2d_pac_data` -> `display_2d_pac_comodulogram` and
        `get_brainsense_cfc_data` -> `display_brainsense_timedomain_cfc` execute
          cleanly on Survey data.
        """
        import ast

        from controller import DataController

        m_inst = DataModel()
        v_inst = DataView()
        c_inst = DataController(m_inst, v_inst)
        p_inst = DataProcessor()

        class_map = {
            "DataView": (DataView, v_inst),
            "TimelineViewMixin": (DataView, v_inst),
            "TimelineView": (DataView, v_inst),
            "StreamingViewMixin": (DataView, v_inst),
            "StreamingView": (DataView, v_inst),
            "TimeFrequencyView": (DataView, v_inst),
            "FooofBurstsView": (DataView, v_inst),
            "PacCfcView": (DataView, v_inst),
            "MonopolarReviewView": (DataView, v_inst),
            "SpectralCfcViewMixin": (DataView, v_inst),
            "DeviceLeadViewMixin": (DataView, v_inst),
            "DeviceLeadView": (DataView, v_inst),
            "DataProcessor": (DataProcessor, p_inst),
            "SignalPrimitivesMixin": (DataProcessor, p_inst),
            "TimelineProcessorMixin": (DataProcessor, p_inst),
            "TimelineProcessor": (DataProcessor, p_inst),
            "StreamingProcessorMixin": (DataProcessor, p_inst),
            "StreamingProcessor": (DataProcessor, p_inst),
            "TimeFrequencyProcessor": (DataProcessor, p_inst),
            "FooofBurstsProcessor": (DataProcessor, p_inst),
            "PacCfcProcessor": (DataProcessor, p_inst),
            "MonopolarReviewProcessor": (DataProcessor, p_inst),
            "SpectralCfcProcessorMixin": (DataProcessor, p_inst),
            "DeviceLeadProcessorMixin": (DataProcessor, p_inst),
            "DeviceLeadProcessor": (DataProcessor, p_inst),
            "DataModel": (DataModel, m_inst),
            "DataController": (DataController, c_inst),
        }

        src_files = [
            "view.py",
            "model.py",
            "processor.py",
            "controller.py",
            os.path.join("dsp", "primitives.py"),
            os.path.join("dsp", "timeline.py"),
            os.path.join("dsp", "streaming.py"),
            os.path.join("dsp", "time_frequency.py"),
            os.path.join("dsp", "fooof_bursts.py"),
            os.path.join("dsp", "pac_cfc.py"),
            os.path.join("dsp", "monopolar_review.py"),
            os.path.join("dsp", "device_lead.py"),
            os.path.join("views", "timeline_view.py"),
            os.path.join("views", "streaming_view.py"),
            os.path.join("views", "time_frequency_view.py"),
            os.path.join("views", "fooof_bursts_view.py"),
            os.path.join("views", "pac_cfc_view.py"),
            os.path.join("views", "monopolar_review_view.py"),
            os.path.join("views", "device_lead_view.py"),
        ]
        missing_attrs = []
        for fname in src_files:
            fpath = os.path.join(APP_DIR, fname)
            with open(fpath, "r", encoding="utf-8") as f:
                tree = ast.parse(f.read(), filename=fname)
            for node in tree.body:
                if isinstance(node, ast.ClassDef) and node.name in class_map:
                    comp_cls, inst = class_map[node.name]
                    assigned = set()
                    for sub in ast.walk(node):
                        if isinstance(sub, ast.Attribute) and isinstance(
                            sub.ctx, ast.Store
                        ):
                            if isinstance(
                                sub.value, ast.Name
                            ) and sub.value.id in ("self", "cls"):
                                assigned.add(sub.attr)
                    for sub in ast.walk(node):
                        if isinstance(sub, ast.Attribute) and isinstance(
                            sub.ctx, ast.Load
                        ):
                            if isinstance(
                                sub.value, ast.Name
                            ) and sub.value.id in ("self", "cls"):
                                attr = sub.attr
                                if not (
                                    hasattr(comp_cls, attr)
                                    or hasattr(inst, attr)
                                    or attr in assigned
                                ):
                                    missing_attrs.append(
                                        f"{fname}:{sub.lineno} {node.name}.{attr}"
                                    )
                            elif (
                                node.name == "DataController"
                                and isinstance(sub.value, ast.Attribute)
                                and isinstance(sub.value.value, ast.Name)
                                and sub.value.value.id == "self"
                                and sub.value.attr in ("model", "view")
                            ):
                                target_inst = (
                                    m_inst
                                    if sub.value.attr == "model"
                                    else v_inst
                                )
                                target_cls = (
                                    DataModel
                                    if sub.value.attr == "model"
                                    else DataView
                                )
                                if not (
                                    hasattr(target_cls, sub.attr)
                                    or hasattr(target_inst, sub.attr)
                                ):
                                    missing_attrs.append(
                                        f"{fname}:{sub.lineno} self.{sub.value.attr}.{sub.attr}"
                                    )

        self.assertEqual(
            missing_attrs,
            [],
            f"Missing self/cls/model/view attributes detected: {missing_attrs}",
        )

        # 2. Survey -> 2D PAC Comodulogram & 1D Time-Resolved CFC
        # Producer-Consumer Test
        fs = 250.0
        t = np.arange(0, 12.0, 1.0 / fs)
        rng = np.random.default_rng(7)
        sig = (
            2.5 * np.sin(2.0 * np.pi * 20.0 * t)
            + (1.0 + 0.6 * np.sin(2.0 * np.pi * 20.0 * t))
            * np.sin(2.0 * np.pi * 75.0 * t)
            + 0.3 * rng.standard_normal(len(t))
        )
        survey_json = {
            "LfpMontageTimeDomain": [
                {
                    "FirstPacketDateTime": "2025-05-09T12:00:00.000Z",
                    "Channel": "ZERO_TWO_LEFT_RING",
                    "Pass": "SenseMontagePassDef.FIRST_PASS",
                    "SampleRateInHz": 250,
                    "TimeDomainData": sig.tolist(),
                },
                {
                    "FirstPacketDateTime": "2025-05-09T12:01:10.000Z",
                    "Channel": "ONE_A_ONE_B_LEFT_SEGMENT",
                    "Pass": "SenseMontagePassDef.FIRST_PASS",
                    "SampleRateInHz": 250,
                    "TimeDomainData": sig.tolist(),
                },
            ]
        }
        m_survey = DataModel()
        m_survey._json_data = survey_json
        self.assertIn("BrainSense Survey", DataModel.FIELDS_TO_CHECK)
        rec_df = m_survey.get_lfp_montage_timedomain_records()
        exp_df = DataProcessor.expand_survey_companion_passes(
            rec_df.iloc[[0]], rec_df
        )
        td_survey = m_survey.get_data(
            "BrainSense Survey",
            selected_records=exp_df,
            outlier_threshold=None,
            bandpass_filter={},
        )
        td_survey_alias = m_survey.get_data(
            "LFP Montage Time Domain (Brainsense Surveys)",
            selected_records=exp_df,
            outlier_threshold=None,
            bandpass_filter={},
        )
        self.assertEqual(len(td_survey), len(td_survey_alias))

        # Verify 6-contact directional-only HTML component mounts SVG via JS
        # (DOMPurify-safe) and draws passive rings 0/8 & 3/11
        seg_only_rows = [
            {
                "contact": c,
                "rank": idx + 1,
                "rel_pct": 100.0 - idx * 12.0,
                "cluster": "Primary Hotspot (>70%)",
                "fooof_rel_pct": 100.0 - idx * 12.0,
                "raw_rel_pct": 95.0 - idx * 10.0,
                "raw_rank": idx + 1,
                "rank_shift_vs_raw": 0,
                "is_active_clinical": (idx == 0),
                "clinical_str": "Cathode (-)" if idx == 0 else "Passive",
                "burst_long_pct": 18.0,
                "top2_stability_pct": 85.0,
                "lzc": 0.72,
                "aperiodic_exponent": 1.65,
            }
            for idx, c in enumerate(("1A", "1B", "1C", "2A", "2B", "2C"))
        ]
        html_seg_only = DataView._build_mcr_interactive_html_component(
            {
                "hemisphere": "Left",
                "lead_model": "SenSight B33005 (1-3-3-1, 0.5mm spacing)",
                "d_mm": 2.0,
                "target_nucleus": "STN",
                "z_cog_level": 1.35,
                "z_cog_mm": 2.70,
                "theta_cog_deg": 25.0,
                "dir_selectivity": 0.48,
                "contact_rows": seg_only_rows,
            },
            key_prefix="test_seg",
        )
        import re as _re_2

        self.assertIn("_svg_mount", html_seg_only)
        self.assertNotIn("base64,", html_seg_only)
        self.assertIn("\\u003csvg", html_seg_only)
        self.assertIn("Omni Ring", html_seg_only)
        self.assertIn("Omnidirectional ring", html_seg_only)
        self.assertNotIn("((1-3-3-1", html_seg_only)
        seg_script_m = _re_2.search(
            r"<script>([\s\S]*?)</script>", html_seg_only
        )
        self.assertIsNotNone(seg_script_m)
        self.assertNotIn("<", seg_script_m.group(1))

        v_survey = DataView()
        captured_figs = []
        with patch(
            "streamlit.plotly_chart",
            side_effect=lambda fig, *a, **kw: captured_figs.append(fig),
        ):
            m_survey.update_pac_2d_params(
                {
                    "phase_range": (13, 30),
                    "amp_range": (60, 95),
                    "phase_step": 4.0,
                    "amp_step": 15.0,
                    "n_bins": 18,
                    "z_score_norm": False,
                    "n_surrogates": 0,
                }
            )
            pac_2d = m_survey.get_brainsense_2d_pac_data(td_survey)
            v_survey.display_2d_pac_comodulogram(pac_2d)
            self.assertGreaterEqual(len(captured_figs), 2)

            for cfc_method in ("pac", "aac", "ppc"):
                captured_figs.clear()
                m_survey.update_cfc_params(
                    {
                        "method": cfc_method,
                        "window": 4.0,
                        "overlap": 0.5,
                        "low_freq": (13, 30),
                        "high_freq": (60, 90),
                        "n_bins": 18,
                        "nm_ratio": 3,
                        "smooth_windows": 1,
                    }
                )
                cfc_data = m_survey.get_brainsense_cfc_data(td_survey)
                v_survey.display_cfc_heatmap(cfc_data)
                self.assertGreaterEqual(len(captured_figs), 2)

        # Verify 3-Tier Contextual Step & Per-Channel FOOOF Override in
        # prepare_monopolar_review_ranking
        mcr_base = m_survey.get_brainsense_monopolar_review_data(
            td_survey,
            params={
                "field_name": "test_mcr",
                "method": "euclidean",
                "aperiodic_mode": "fixed",
                "opt_model": "bic",
                "min_peak_height": 0.08,
                "fooof_f_max": 45.0,
                "max_n_peaks": 3,
                "channel_overrides": {},
            },
        )
        left_base = mcr_base["hemispheres"]["Left"]
        self.assertEqual(left_base["n_custom_overrides"], 0)
        for b_ch in left_base["bipolar_channels"]:
            self.assertFalse(b_ch["has_custom_override"])
            self.assertIn("Global", b_ch["fit_config_str"])

        mcr_ovr = m_survey.get_brainsense_monopolar_review_data(
            td_survey,
            params={
                "field_name": "test_mcr",
                "method": "euclidean",
                "aperiodic_mode": "fixed",
                "opt_model": "bic",
                "min_peak_height": 0.08,
                "fooof_f_max": 45.0,
                "max_n_peaks": 3,
                "channel_overrides": {
                    "Left:1A1B": {
                        "enabled": True,
                        "aperiodic_mode": "knee",
                        "opt_model": "default",
                        "min_peak_height": 0.22,
                        "fooof_f_max": 60.0,
                        "max_n_peaks": 2,
                    }
                },
            },
        )
        left_ovr = mcr_ovr["hemispheres"]["Left"]
        self.assertEqual(left_ovr["n_custom_overrides"], 1)
        bip_by_code = {b["pair_code"]: b for b in left_ovr["bipolar_channels"]}
        self.assertTrue(bip_by_code["1A1B"]["has_custom_override"])
        self.assertIn("[Custom Fit]", bip_by_code["1A1B"]["fit_config_str"])
        self.assertEqual(bip_by_code["1A1B"]["ch_aperiodic_mode"], "knee")
        self.assertEqual(bip_by_code["1A1B"]["ch_opt_model"], "default")
        self.assertAlmostEqual(bip_by_code["1A1B"]["ch_min_peak_height"], 0.22)
        self.assertAlmostEqual(bip_by_code["1A1B"]["ch_fooof_f_max"], 60.0)
        self.assertEqual(bip_by_code["1A1B"]["ch_max_n_peaks"], 2)
        self.assertFalse(bip_by_code["02"]["has_custom_override"])
        self.assertIn("Global", bip_by_code["02"]["fit_config_str"])

    def test_layered_package_isolation_and_bit_identical_dsp_equivalence(
        self,
    ):
        """Verify layered MVC/DSP package isolation invariants:
        1. Pure DSP layer (`dsp/*.py`) has zero `streamlit`, `plotly`, or
          `st_aggrid` imports.
        2. `processor.py` contains zero `sys.modules` monkey-patching.
        3. Static CSS/JS/SVG assets in `assets/` and
          `deployment/dbs-json/assets/` are byte-identical and load cleanly.
        4. Calling `dsp.*` classes directly returns bit-identical numerical
          arrays to `DataProcessor` and `deployment_main.DataProcessor`.
        """
        from core.asset_loader import load_asset_text
        from dsp import (
            FooofBurstsProcessor,
            PacCfcProcessor,
            TimeFrequencyProcessor,
        )

        # 0. Verify clean root directory hygiene & zero inline HTML/CSS in
        # core/report_exporter.py
        allowed_root_py = {
            "main.py",
            "entrypoint.py",
            "controller.py",
            "model.py",
            "view.py",
            "processor.py",
        }
        actual_root_py = {
            fn for fn in os.listdir(APP_DIR) if fn.endswith(".py")
        }
        self.assertEqual(
            actual_root_py,
            allowed_root_py,
            f"Root folder must contain only entrypoint & MVC/DSP facades; unexpected root .py files: {actual_root_py - allowed_root_py}",
        )
        for legacy_root_util in (
            "config.py",
            "asset_loader.py",
            "session_store.py",
            "report_exporter.py",
        ):
            self.assertFalse(
                os.path.exists(os.path.join(DEPLOY_DIR, legacy_root_util)),
                f"Legacy root utility {legacy_root_util} should not exist in deployment/dbs-json/",
            )

        with open(
            os.path.join(APP_DIR, "core", "report_exporter.py"),
            "r",
            encoding="utf-8",
        ) as fh:
            exporter_src = fh.read()
        for forbidden_html_token in (
            "<!DOCTYPE",
            "<html",
            "<head",
            "<body",
            "<style",
            "<div",
            "<section",
            "<details",
            "style=",
        ):
            self.assertNotIn(
                forbidden_html_token,
                exporter_src,
                f"core/report_exporter.py must use externalized templates without inline HTML/CSS token '{forbidden_html_token}'",
            )

        # 1. Verify zero UI imports inside dsp/
        forbidden_ui_pkgs = {"streamlit", "plotly", "st_aggrid"}
        dsp_dir = os.path.join(APP_DIR, "dsp")
        for fn in sorted(os.listdir(dsp_dir)):
            if not fn.endswith(".py"):
                continue
            fpath = os.path.join(dsp_dir, fn)
            with open(fpath, "r", encoding="utf-8") as fh:
                tree = ast.parse(fh.read(), filename=fpath)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root_pkg = alias.name.split(".")[0]
                        self.assertNotIn(
                            root_pkg,
                            forbidden_ui_pkgs,
                            f"dsp/{fn} must not import {alias.name}",
                        )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    root_pkg = node.module.split(".")[0]
                    self.assertNotIn(
                        root_pkg,
                        forbidden_ui_pkgs,
                        f"dsp/{fn} must not import from {node.module}",
                    )

        # 2. Verify processor.py has no sys.modules monkey-patch
        with open(
            os.path.join(APP_DIR, "processor.py"), "r", encoding="utf-8"
        ) as fh:
            proc_src = fh.read()
        self.assertNotIn("sys.modules", proc_src)

        # 3. Verify static assets exist and match deployment copy
        for rel_asset in [
            "styles/clinical_theme.css",
            "styles/mcr_workbench.css",
            "js/overflow_tooltip_and_tabs.js",
            "js/aggrid_natural_sort.js",
            "js/aggrid_label_formatter.js",
            "js/mcr_workbench.js",
            "templates/clinical_report.css",
            "templates/clinical_report.html",
            "templates/clinical_report_fragments.html",
            "templates/clinical_error_card.html",
            "templates/impedance_workbench.html",
            "templates/loading_banner.html",
            "templates/mcr_workbench.html",
            "templates/ui_components.html",
            "leads/lead_1_3_3_1_directional.svg",
            "leads/lead_4_ring_omni.svg",
        ]:
            content = load_asset_text(rel_asset)
            self.assertGreater(
                len(content), 100, f"Asset {rel_asset} should be non-empty"
            )
            src_asset = os.path.join(APP_DIR, "assets", rel_asset)
            dep_asset = os.path.join(DEPLOY_DIR, "assets", rel_asset)
            with open(src_asset, "rb") as fa, open(dep_asset, "rb") as fb:
                self.assertEqual(
                    fa.read(),
                    fb.read(),
                    f"Deployment asset assets/{rel_asset} out of sync",
                )

        # 4. Bit-identical numerical equivalence between standalone dsp/*
        # classes, DataProcessor, and deployment DataProcessor
        dep = sys.modules.get("deployment_main") or _load_module_from(
            os.path.join(DEPLOY_DIR, "main.py"), "deployment_main"
        )
        td = _bimodal_td(seconds=8.0, fs=250.0, seed=11)

        # Spectrogram equivalence
        sp_dsp = (
            TimeFrequencyProcessor.prepare_brainsense_timedomain_spectrogram(
                copy.deepcopy(td)
            )
        )
        sp_mod = DataProcessor.prepare_brainsense_timedomain_spectrogram(
            copy.deepcopy(td)
        )
        sp_dep = dep.DataProcessor.prepare_brainsense_timedomain_spectrogram(
            copy.deepcopy(td)
        )
        np.testing.assert_allclose(
            sp_dsp[0]["Sxx"], sp_mod[0]["Sxx"], rtol=0, atol=0
        )
        np.testing.assert_allclose(
            sp_mod[0]["Sxx"], sp_dep[0]["Sxx"], rtol=0, atol=0
        )

        # Scalogram equivalence
        sc_dsp = TimeFrequencyProcessor.prepare_brainsense_timedomain_scalogram(
            copy.deepcopy(td)
        )
        sc_mod = DataProcessor.prepare_brainsense_timedomain_scalogram(
            copy.deepcopy(td)
        )
        sc_dep = dep.DataProcessor.prepare_brainsense_timedomain_scalogram(
            copy.deepcopy(td)
        )
        np.testing.assert_allclose(
            sc_dsp[0]["Sxx"], sc_mod[0]["Sxx"], rtol=0, atol=0
        )
        np.testing.assert_allclose(
            sc_mod[0]["Sxx"], sc_dep[0]["Sxx"], rtol=0, atol=0
        )

        # FOOOF & Beta Burst equivalence
        bb_dsp = FooofBurstsProcessor.prepare_brainsense_beta_burst_and_trends(
            copy.deepcopy(td)
        )
        bb_mod = DataProcessor.prepare_brainsense_beta_burst_and_trends(
            copy.deepcopy(td)
        )
        bb_dep = dep.DataProcessor.prepare_brainsense_beta_burst_and_trends(
            copy.deepcopy(td)
        )
        self.assertEqual(
            bb_dsp[0]["beta_peak"]["cf"], bb_mod[0]["beta_peak"]["cf"]
        )
        self.assertEqual(
            bb_mod[0]["beta_peak"]["cf"], bb_dep[0]["beta_peak"]["cf"]
        )
        np.testing.assert_allclose(
            bb_dsp[0]["envelope"], bb_mod[0]["envelope"], rtol=0, atol=0
        )
        np.testing.assert_allclose(
            bb_mod[0]["envelope"], bb_dep[0]["envelope"], rtol=0, atol=0
        )

        # CFC equivalence
        cfc_dsp = PacCfcProcessor.prepare_brainsense_timedomain_cfc(
            copy.deepcopy(td)
        )
        cfc_mod = DataProcessor.prepare_brainsense_timedomain_cfc(
            copy.deepcopy(td)
        )
        np.testing.assert_allclose(
            cfc_dsp[0]["cfc"], cfc_mod[0]["cfc"], rtol=0, atol=0
        )

    def test_no_reexported_config_imports_from_dsp_helpers(self):
        """Canonical core.config symbols must never be imported transitively
        from dsp.fooof_analyzer, dsp.pats, or dsp.stim_artifact_remover."""
        with open(
            os.path.join(APP_DIR, "core", "config.py"), encoding="utf-8"
        ) as fh:
            cfg_tree = ast.parse(fh.read(), filename="core/config.py")
        config_defs = set()
        for stmt in cfg_tree.body:
            if isinstance(stmt, (ast.FunctionDef, ast.ClassDef)):
                config_defs.add(stmt.name)
            elif isinstance(stmt, ast.Assign):
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name):
                        config_defs.add(tgt.id)

        dsp_helper_mods = {
            "dsp.fooof_analyzer",
            "dsp.pats",
            "dsp.stim_artifact_remover",
            "fooof_analyzer",
            "pats",
            "stim_artifact_remover",
        }
        violations = []
        scan_files = dict(CONSUMER_FILES)
        scan_files["main.py"] = os.path.join(APP_DIR, "main.py")
        for label, fpath in scan_files.items():
            with open(fpath, encoding="utf-8") as fh:
                tree = ast.parse(fh.read(), filename=label)
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.ImportFrom)
                    and node.module in dsp_helper_mods
                ):
                    for alias in node.names:
                        if alias.name in config_defs:
                            violations.append(
                                f"{label}:{node.lineno} imports canonical "
                                f"core.config symbol `{alias.name}` from "
                                f"`{node.module}`"
                            )
        self.assertEqual(violations, [], "\n".join(violations))

    def test_hot_reload_recovers_from_stale_pre_multiband_sys_modules(self):
        """Simulate a long-running Streamlit server holding older in-memory
        `core.config` and `dsp.fooof_analyzer` (missing `classify_oscillation_band`
        and `DEMO_DATASET_SCOPES`) when re-executing `main.py` on browser refresh.
        """
        probe_script = textwrap.dedent(r"""
            import importlib.util
            import os
            import sys
            import types

            target_dir = sys.argv[1]
            os.chdir(target_dir)
            sys.path.insert(0, target_dir)

            # Pre-populate sys.modules with stale pre-multiband module objects
            # backed by real __file__ paths (matching a 36h-old Streamlit process).
            stale_cfg = types.ModuleType("core.config")
            stale_cfg.__file__ = os.path.join(target_dir, "core", "config.py")
            stale_cfg.PLOTLY_CONFIG = {}

            stale_core = types.ModuleType("core")
            stale_core.__file__ = os.path.join(target_dir, "core", "__init__.py")
            stale_core.__path__ = [os.path.join(target_dir, "core")]
            stale_core.config = stale_cfg

            stale_fa = types.ModuleType("dsp.fooof_analyzer")
            stale_fa.__file__ = os.path.join(target_dir, "dsp", "fooof_analyzer.py")
            stale_fa.FOOOF_ANALYZER_API_VERSION = 3

            stale_dsp = types.ModuleType("dsp")
            stale_dsp.__file__ = os.path.join(target_dir, "dsp", "__init__.py")
            stale_dsp.__path__ = [os.path.join(target_dir, "dsp")]
            stale_dsp.fooof_analyzer = stale_fa

            ghost_root_fa = types.ModuleType("fooof_analyzer")
            ghost_root_fa.__file__ = os.path.join(target_dir, "deleted_fooof.py")

            sys.modules["core"] = stale_core
            sys.modules["core.config"] = stale_cfg
            sys.modules["dsp"] = stale_dsp
            sys.modules["dsp.fooof_analyzer"] = stale_fa
            sys.modules["fooof_analyzer"] = ghost_root_fa

            spec = importlib.util.spec_from_file_location(
                "hot_reload_main", os.path.join(target_dir, "main.py")
            )
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)

            from core import config as fresh_cfg
            from dsp import fooof_analyzer as fresh_fa

            assert hasattr(fresh_cfg, "classify_oscillation_band")
            assert hasattr(fresh_cfg, "DEMO_DATASET_SCOPES")
            assert getattr(fresh_fa, "FOOOF_ANALYZER_API_VERSION", 0) >= 4
            assert hasattr(fresh_fa, "classify_oscillation_band")
            assert sys.modules["fooof_analyzer"] is fresh_fa
            print("HOT_RELOAD_OK")
        """)

        for label, target_dir in [
            ("deployment", DEPLOY_DIR),
            ("modular", APP_DIR),
        ]:
            proc = subprocess.run(
                [sys.executable, "-c", probe_script, target_dir],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"Hot-reload failed for {label} ({target_dir}):\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
            )
            self.assertIn("HOT_RELOAD_OK", proc.stdout)

    def test_dose_response_alias_precedence_and_explicit_zero_preservation(
        self,
    ):
        """Verify canonical `ma` takes precedence over legacy `mA` (including
        explicit `0.0`), while `None` or absent `ma` falls back to `mA` or `NaN`.
        """
        from processor import DataProcessor

        pts_dual = []
        pts_canon = []
        pts_legacy = []
        for ma_val, lfp_val in [
            (0.0, 100.0),
            (1.0, 80.0),
            (2.0, 60.0),
            (3.0, 40.0),
        ]:
            for _ in range(60):
                idx = len(pts_dual)
                pts_dual.append(
                    {
                        "ma": ma_val,
                        "mA": 5.0,
                        "lfp": lfp_val,
                        "t_sec": idx * 0.5,
                        "sample_idx": idx * 125,
                    }
                )
                pts_canon.append(
                    {
                        "ma": ma_val,
                        "lfp": lfp_val,
                        "t_sec": idx * 0.5,
                        "sample_idx": idx * 125,
                    }
                )
                pts_legacy.append(
                    {
                        "ma": None if idx % 2 == 0 else ma_val,
                        "mA": ma_val,
                        "lfp": lfp_val,
                        "t_sec": idx * 0.5,
                        "sample_idx": idx * 125,
                    }
                )
        # Also include absent/None point entries to verify NaN filtering
        pts_with_missing = pts_dual + [
            {"ma": None, "mA": None, "lfp": 50.0, "t_sec": 999.0},
            {"lfp": 50.0, "t_sec": 1000.0},
        ]

        res_dual = DataProcessor.compute_streaming_dose_response(
            paired_lfp={"points": pts_dual}
        )
        res_canon = DataProcessor.compute_streaming_dose_response(
            paired_lfp={"points": pts_canon}
        )
        res_legacy = DataProcessor.compute_streaming_dose_response(
            paired_lfp={"points": pts_legacy}
        )
        res_missing = DataProcessor.compute_streaming_dose_response(
            paired_lfp={"points": pts_with_missing}
        )

        for res in (res_dual, res_canon, res_legacy, res_missing):
            self.assertTrue(res["has_titration"])
            self.assertAlmostEqual(float(res["baseline_lfp"]), 100.0)
            self.assertAlmostEqual(float(res["i_min_ma"]), 1.0)
            self.assertAlmostEqual(float(res["i_max_ma"]), 3.0)
            self.assertEqual(
                [float(s["ma_level"]) for s in res["steps"]],
                [0.0, 1.0, 2.0, 3.0],
            )

    def test_state_interface_typing_accepts_mappings_and_rejects_non_mappings(
        self,
    ):
        """Verify `SessionStateStore`, `FlightRecorder`, `get_active_plot_style`,
        and `set_colorblind_safe_mode` accept `dict[str, Any]` and
        `st.session_state` while rejecting non-mapping `int` arguments under
        `mypy` with `arg-type`, `operator`, and `union-attr` enabled.
        """
        import tempfile

        valid_src = textwrap.dedent("""
            from typing import Any
            import streamlit as st
            from core.session_store import SessionStateStore
            from core.diagnostics import FlightRecorder
            from core.plot_style import get_active_plot_style, set_colorblind_safe_mode
            state: dict[str, Any] = {}
            SessionStateStore(state)
            SessionStateStore(st.session_state)
            FlightRecorder(state)
            FlightRecorder(st.session_state)
            get_active_plot_style(state)
            get_active_plot_style(st.session_state)
            set_colorblind_safe_mode(True, state)
            set_colorblind_safe_mode(True, st.session_state)
        """)
        invalid_src = textwrap.dedent("""
            from core.session_store import SessionStateStore
            from core.diagnostics import FlightRecorder
            from core.plot_style import get_active_plot_style, set_colorblind_safe_mode
            SessionStateStore(42)
            FlightRecorder(42)
            get_active_plot_style(42)
            set_colorblind_safe_mode(True, 42)
        """)
        with tempfile.TemporaryDirectory() as tmp_d:
            tmp_path = os.path.abspath(tmp_d)
            valid_f = os.path.join(tmp_path, "valid_state_types.py")
            invalid_f = os.path.join(tmp_path, "invalid_state_types.py")
            with open(valid_f, "w", encoding="utf-8") as fh:
                fh.write(valid_src)
            with open(invalid_f, "w", encoding="utf-8") as fh:
                fh.write(invalid_src)

            base_cmd = [
                sys.executable,
                "-m",
                "mypy",
                "--config-file",
                os.path.join(APP_DIR, "pyproject.toml"),
                "--follow-imports=silent",
                "--enable-error-code",
                "arg-type",
                "--enable-error-code",
                "operator",
                "--enable-error-code",
                "union-attr",
            ]
            env = {**os.environ, "MYPYPATH": os.path.abspath(APP_DIR)}
            p_valid = subprocess.run(
                [
                    *base_cmd,
                    "--cache-dir",
                    os.path.join(tmp_path, "cache-valid"),
                    valid_f,
                ],
                cwd=tmp_path,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                p_valid.returncode,
                0,
                f"Valid state types failed mypy:\n{p_valid.stdout}\n{p_valid.stderr}",
            )

            p_invalid = subprocess.run(
                [
                    *base_cmd,
                    "--cache-dir",
                    os.path.join(tmp_path, "cache-invalid"),
                    invalid_f,
                ],
                cwd=tmp_path,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            out_invalid = p_invalid.stdout + p_invalid.stderr
            self.assertEqual(p_invalid.returncode, 1, out_invalid)
            self.assertEqual(out_invalid.count("[arg-type]"), 4, out_invalid)

    def test_fresh_deep_audit_findings_fg_state_dsp_ui_cache_and_qa_oracles(
        self,
    ):
        """Regression suite for all 7 fresh deep audit findings:
        - FG-STATE-01: Bedside therapeutic-window table eviction & ownership
          validation across patient/dataset switches and EMR note export.
        - FG-DSP-01: Burst analysis nonfinite sample intervals excluded from
          observed_duration_sec and burst rate, reported in gap_windows.
        - FG-DSP-02: Inherited hardware lower threshold of 0.0 preserved.
        - FG-DSP-03: Scalogram CWT and bandpass filter isolate nonfinite samples
          without blanking finite segments or returning unfiltered raw signals.
        - FG-UI-01: Mixed selected events and 'All Logged Events' preserved
          without silent medication-only reduction.
        - FG-CACHE-01: Timeline normalization cache invalidated on lower
          threshold sequence mutation.
        - FG-QA-01: Numerical oracle assertions for FM038, FM051, and FM055.
        """
        import json
        import pandas as pd
        from controller import DataController
        from core.diagnostics import FlightRecorder
        from core.report_exporter import ClinicalReportExporter
        from dsp import fooof_analyzer
        from model import DataModel, _parse_json_bytes
        from processor import DataProcessor
        from view import DataView
        import streamlit as st

        # 1. FG-STATE-01: Bedside TW ownership across patient/dataset switch
        st.session_state.clear()
        model = DataModel()
        view = DataView()
        ctrl = DataController(model, view)
        rec = FlightRecorder(st.session_state)
        pat_a = json.dumps(
            {
                "PatientInformation": {
                    "Final": {
                        "PatientFirstName": "Alpha",
                        "PatientLastName": "One",
                        "PatientId": "PAT-A",
                        "Diagnosis": "DiagnosisDef.ParkinsonsDisease",
                    }
                },
                "DeviceInformation": {
                    "Final": {
                        "NeurostimulatorModel": "B35200",
                        "NeurostimulatorSerialNumber": "SN-A",
                    }
                },
                "SessionDate": "2025-01-10T09:00:00Z",
            }
        ).encode("utf-8")
        pat_b = json.dumps(
            {
                "PatientInformation": {
                    "Final": {
                        "PatientFirstName": "Bravo",
                        "PatientLastName": "Two",
                        "PatientId": "PAT-B",
                        "Diagnosis": "DiagnosisDef.ParkinsonsDisease",
                    }
                },
                "DeviceInformation": {
                    "Final": {
                        "NeurostimulatorModel": "B35200",
                        "NeurostimulatorSerialNumber": "SN-B",
                    }
                },
                "SessionDate": "2025-02-10T09:00:00Z",
            }
        ).encode("utf-8")
        ctrl._ingest_dataset_payload([pat_a], ["alpha.json"], False, rec)
        tw_key = "BrainSense Survey_mcr_tw_table_Left"
        st.session_state[tw_key] = [
            {
                "Contact": "1",
                "Effect_mA": 1.2,
                "SE_mA": 2.8,
                "SE_Type": "Dysarthria / Speech",
            }
        ]
        st.session_state["_clinician_notes_owner_id"] = "Alpha|One|PAT-A|SN-A"
        ctrl._ingest_dataset_payload([pat_b], ["bravo.json"], False, rec)
        self.assertIsNone(st.session_state.get(tw_key))
        ui_exported = ClinicalReportExporter.collect_exportable_ui_state(
            st.session_state
        )
        self.assertNotIn(tw_key, ui_exported)
        note_b = ClinicalReportExporter.generate_emr_clinical_note(
            ctrl._model, ui_state=ui_exported, lang="EN"
        )
        self.assertNotIn("Dysarthria / Speech", note_b)
        self.assertNotIn("Bedside Therapeutic Window", note_b)

        # Also verify owner mismatch rejection when stale ui_state is passed directly
        stale_ui = {
            tw_key: [
                {
                    "Contact": "1",
                    "Effect_mA": 1.2,
                    "SE_mA": 2.8,
                    "SE_Type": "Dysarthria / Speech",
                }
            ],
            "_clinician_notes_owner_id": "Alpha|One|PAT-A|SN-A",
        }
        note_stale = ClinicalReportExporter.generate_emr_clinical_note(
            ctrl._model, ui_state=stale_ui, lang="EN"
        )
        self.assertNotIn("Dysarthria / Speech", note_stale)

        # Also verify __owner_fp mismatch filtering in collect_exportable_ui_state
        fp_state = {
            "_active_dataset_fingerprint": ("bravo",),
            tw_key: [{"Contact": "1", "Effect_mA": 1.0, "SE_mA": 2.0}],
            f"{tw_key}__owner_fp": ("alpha",),
        }
        self.assertNotIn(
            tw_key,
            ClinicalReportExporter.collect_exportable_ui_state(fp_state),
        )

        # 2. FG-DSP-01 & FG-DSP-03: Burst analysis, scalogram, and bandpass on NaNs
        fs = 250.0
        t = np.arange(2500, dtype=float) / fs
        rng = np.random.default_rng(12)
        clean_sig = (0.15 + (np.sin(2.0 * np.pi * 0.7 * t) > 0.5)) * np.sin(
            2.0 * np.pi * 20.0 * t
        ) + 0.01 * rng.standard_normal(t.size)
        nan_tail_sig = np.r_[clean_sig, np.full(5000, np.nan)]
        one_nan_sig = np.r_[clean_sig[:1250], np.nan, clean_sig[1251:]]

        def _build_td(arr: np.ndarray) -> list[dict]:
            raw_obj = {
                "BrainSenseTimeDomain": [
                    {
                        "FirstPacketDateTime": "2025-01-01T12:00:00Z",
                        "Channel": "ZERO_TWO_LEFT",
                        "SampleRateInHz": 250,
                        "TimeDomainData": [
                            float(v) if np.isfinite(v) else None for v in arr
                        ],
                    }
                ]
            }
            parsed = _parse_json_bytes(
                json.dumps(raw_obj, allow_nan=False).encode("utf-8")
            )
            return DataProcessor.prepare_brainsense_timedomain_plot_data(
                {
                    "2025-01-01T12:00:00Z": {
                        "ZERO_TWO_LEFT": parsed["BrainSenseTimeDomain"][0]
                    }
                }
            )

        td_clean = _build_td(clean_sig)
        td_tail = _build_td(nan_tail_sig)
        td_one = _build_td(one_nan_sig)

        b_clean = DataProcessor.prepare_brainsense_beta_burst_and_trends(
            td_clean
        )[0]
        b_tail = DataProcessor.prepare_brainsense_beta_burst_and_trends(
            td_tail
        )[0]
        b_one = DataProcessor.prepare_brainsense_beta_burst_and_trends(td_one)[
            0
        ]
        self.assertEqual(b_tail["observed_duration_sec"], 10.0)
        self.assertEqual(b_tail["duration_sec"], 30.0)
        self.assertEqual(b_tail["n_bursts"], b_clean["n_bursts"])
        self.assertEqual(
            b_tail["burst_rate_per_min"], b_clean["burst_rate_per_min"]
        )
        self.assertEqual(len(b_tail["gap_windows"]), 1)
        self.assertEqual(b_tail["gap_windows"][0]["missing_s"], 20.0)
        self.assertTrue(b_one["success"])
        self.assertEqual(len(b_one["gap_windows"]), 1)

        sc_tail = DataProcessor.prepare_brainsense_timedomain_scalogram(
            td_tail
        )[0]
        sc_one = DataProcessor.prepare_brainsense_timedomain_scalogram(td_one)[
            0
        ]
        self.assertEqual(int(np.isfinite(sc_tail["Sxx"]).sum()), 500000)
        self.assertEqual(int(np.isfinite(sc_one["Sxx"]).sum()), 499800)

        bp_tail = DataProcessor.bandpass(nan_tail_sig, 250.0, 13.0, 30.0)
        bp_one = DataProcessor.bandpass(one_nan_sig, 250.0, 13.0, 30.0)
        self.assertFalse(np.array_equal(bp_tail, nan_tail_sig, equal_nan=True))
        self.assertFalse(np.array_equal(bp_one, one_nan_sig, equal_nan=True))
        self.assertTrue(np.all(np.isnan(bp_tail[2500:])))
        self.assertTrue(np.isnan(bp_one[1250]))
        # Short (<4 sample) finite island surrounded by NaNs
        short_nan_sig = np.array([np.nan, 1.0, 3.0, np.nan, 2.0, 4.0, 6.0, 8.0])
        bp_short = DataProcessor.bandpass(short_nan_sig, 250.0, 13.0, 30.0)
        self.assertTrue(np.isnan(bp_short[0]) and np.isnan(bp_short[3]))
        self.assertAlmostEqual(float(bp_short[1] + bp_short[2]), 0.0, places=9)

        # 3. FG-DSP-02 & FG-CACHE-01: Zero lower threshold inheritance & cache key
        dts_12 = [
            f"2026-01-01T{i // 6:02d}:{(i % 6) * 10:02d}:00Z" for i in range(12)
        ]
        plot_zero_lo = [
            {
                "Hemisphere": "Left",
                "DateTime": dts_12,
                "LFP": [100.0] * 12,
                "UpperLfpThresholdSequence": [200.0] * 6 + [None] * 6,
                "LowerLfpThresholdSequence": [0.0] * 6 + [None] * 6,
                "AdaptiveModeSequence": ["DualThreshold"] * 6 + ["CDBS"] * 6,
            }
        ]
        res_zero = DataProcessor.compute_threshold_zone_residency(
            plot_zero_lo,
            x_range=("2026-01-01T01:00:00Z", "2026-01-01T01:50:00Z"),
            explicit_window=True,
        )["hemispheres"]["Left"]
        self.assertEqual(res_zero["lower_threshold"], 0.0)
        self.assertEqual(res_zero["all_24h"]["pct_between"], 100.0)
        self.assertEqual(res_zero["all_24h"]["pct_below"], 0.0)

        # 4. FG-UI-01: Mixed selected events and 'All Logged Events' preserved
        ev_dts = [
            f"2025-01-01T{8 + (i * 10) // 60:02d}:{(i * 10) % 60:02d}:00Z"
            for i in range(36)
        ]
        ev_plot = [
            {"Hemisphere": "Left", "DateTime": ev_dts, "LFP": [100.0] * 36}
        ]
        mixed_ev = pd.DataFrame(
            [
                {
                    "DateTime": "2025-01-01T09:00:00Z",
                    "EventName": "Medication",
                },
                {
                    "DateTime": "2025-01-01T10:30:00Z",
                    "EventName": "Symptom",
                },
            ]
        )
        resp_none = DataProcessor.compute_event_triggered_lfp_response(
            ev_plot, mixed_ev, event_filter=None
        )
        resp_all = DataProcessor.compute_event_triggered_lfp_response(
            ev_plot, mixed_ev, event_filter="All Logged Events"
        )
        self.assertEqual(resp_none["n_events"], 2)
        self.assertEqual(resp_none["event_type"], "Logged Patient Events")
        self.assertEqual(resp_all["n_events"], 2)
        self.assertEqual(resp_all["event_type"], "All Logged Events")

        # 5. FG-QA-01: Direct numerical assertions for FM038, FM051, FM055
        delta_oracle = DataProcessor.compute_longitudinal_session_delta(
            {},
            {
                "Monopolar": {
                    "Left": {
                        "2025-01-01": {"Monopolar 0": 1000.0},
                        "2025-02-01": {"Monopolar 0": 1200.0},
                    }
                }
            },
        )["impedance_deltas"][0]
        self.assertEqual(delta_oracle["delta_ohm"], 200.0)
        self.assertFalse(delta_oracle["is_significant"])

        td_oracle = DataProcessor.audit_timedomain_record_integrity(
            {
                "TimeDomainData": [0.0] * 124,
                "SampleRateInHz": 250.0,
                "TicksInMses": "0,1000",
                "GlobalPacketSizes": "62,62",
                "GlobalSequences": "1,2",
            },
            modality="IndefiniteStreaming",
        )
        self.assertEqual(td_oracle["missing_packets"], 6)
        self.assertAlmostEqual(
            float(fooof_analyzer.gaussian(np.array([22.0]), 1.0, 20.0, 4.0)[0]),
            float(np.exp(-0.5)),
            places=12,
        )


if __name__ == "__main__":
    unittest.main()
