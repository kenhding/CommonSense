"""
Helper runner (not a test module): drives the REAL DataController with Streamlit AppTest and selects a
non-dominant Target Beta Peak on one channel, then reports what every downstream consumer received.

Usage:  python _apptest_target_peak_runner.py <app_dir> <module_kind: modular|deployment>
Prints one line: RESULT_JSON=<json>
Run in a subprocess with cwd=<app_dir> so the app's own fooof_analyzer / pats copies are imported.
"""

import json
import sys

from streamlit.testing.v1 import AppTest

APP_DIR, KIND = sys.argv[1], sys.argv[2]

SCRIPT = f"""
import sys, os, json, importlib.util, numpy as np, pandas as pd
APP_DIR = {APP_DIR!r}
sys.path.insert(0, APP_DIR)
import streamlit as st
if {KIND!r} == "deployment":
    spec = importlib.util.spec_from_file_location("dep_main_apptest", os.path.join(APP_DIR, "main.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    DataView, DataModel, DataController = m.DataView, m.DataModel, m.DataController
else:
    from view import DataView
    from model import DataModel
    from controller import DataController
from dsp import fooof_analyzer
fs = 250.0; t = np.arange(int(fs * 24)) / fs
def mk(seed):
    rng = np.random.default_rng(seed)
    return 3.0*np.sin(2*np.pi*16*t) + 1.8*np.sin(2*np.pi*25*t) + rng.normal(0, .8, t.size)
td = [{{"key": "Rec", "0-3-Left": {{"TimeDomainData": mk(1).tolist(), "SampleRateInHz": fs}},
        "0-3-Right": {{"TimeDomainData": mk(2).tolist(), "SampleRateInHz": fs}}}}]
view, model = DataView(), DataModel()
view.display_table_filter = lambda *a, **k: pd.DataFrame({{"Rec #": ["Rec #1"]}})
model.get_data = lambda *a, **k: [dict(r) for r in td]
view.display_data_selection = lambda title, options, key, **kw: (
    [] if "Denoising" in title else (["Spectrogram", "Beta Burst & FOOOF Peak Trends"] if "Additional" in title else []))
_orig_bb, _orig_tf = view.display_beta_burst_and_fooof_trends, view.display_brainsense_time_frequency_map
def _probe_bb(data, key_prefix="x"):
    st.session_state["_probe_bb"] = json.dumps([{{
        "channel": d["channel"], "cf": d["beta_peak"]["cf"], "sel": d["beta_peak"].get("selected_peak_idx"),
        "band": list(d["percept_band"]), "target_band": list(d.get("target_band", [])),
        "trend_cf": [float(v) for v in d["trend_cf"]], "n_bursts": d["n_bursts"],
        "all_cf": [p["cf"] for p in d["beta_peak"]["all_beta_peaks"]]}} for d in data])
    return _orig_bb(data, key_prefix=key_prefix)
def _probe_tf(spec, title_str="Spectrogram", colorscale="Turbo", bandpass_params=None, fooof_data=None):
    st.session_state["_probe_tf"] = json.dumps(None if fooof_data is None else [d["beta_peak"]["cf"] for d in fooof_data])
    return _orig_tf(spec, title_str=title_str, colorscale=colorscale, bandpass_params=bandpass_params, fooof_data=fooof_data)
view.display_beta_burst_and_fooof_trends, view.display_brainsense_time_frequency_map = _probe_bb, _probe_tf
st.session_state["_probe_api"] = getattr(fooof_analyzer, "FOOOF_ANALYZER_API_VERSION", 0)
st.session_state["_probe_fa_file"] = fooof_analyzer.__file__
DataController(model, view)._handle_streaming_data("BrainSense Streaming", lambda: None)
"""

at = AppTest.from_string(SCRIPT, default_timeout=240)
at.run()
out = {"errors": [str(e.value) for e in at.exception]}
if not at.exception:
    out["before"] = json.loads(at.session_state["_probe_bb"])
    out["before_tf"] = json.loads(at.session_state["_probe_tf"])
    ch_seg = [
        w
        for w in at.segmented_control
        if w.key and w.key.endswith("_beta_burst_active_ch_seg")
    ]
    if ch_seg:
        ch_seg[0].set_value(1).run()
        out["errors"] += [str(e.value) for e in at.exception]
    ctl = [
        w
        for w in at.segmented_control
        if w.key and w.key.endswith("_beta_burst_1_fooof_target_peak")
    ]
    out["switch_options"] = list(ctl[0].options) if ctl else []
    if ctl:
        choice = [
            o
            for o in ctl[0].options
            if o.startswith("Peak ") and "(Highest)" not in o
        ][0]
        out["choice"] = choice
        ctl[0].set_value(choice).run()
        out["errors"] += [str(e.value) for e in at.exception]
        if not at.exception:
            out["after"] = json.loads(at.session_state["_probe_bb"])
            out["after_tf"] = json.loads(at.session_state["_probe_tf"])
            out["after_switch_value"] = [
                w.value
                for w in at.segmented_control
                if w.key and w.key.endswith("_beta_burst_1_fooof_target_peak")
            ][0]
            out["after_metrics"] = [(m.label, m.value) for m in at.metric]
            # Switching back to channel 0 + rerun must preserve channel 1's peak
            ch_seg_after = [
                w
                for w in at.segmented_control
                if w.key and w.key.endswith("_beta_burst_active_ch_seg")
            ]
            if ch_seg_after:
                ch_seg_after[0].set_value(0).run()
            else:
                at.run()
            out["errors"] += [str(e.value) for e in at.exception]
            out["after_rerun"] = json.loads(at.session_state["_probe_bb"])
    out["api"] = at.session_state["_probe_api"]
    out["fa_file"] = at.session_state["_probe_fa_file"]
print("RESULT_JSON=" + json.dumps(out))
