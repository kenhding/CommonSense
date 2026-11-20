"""Zero-PHI crash diagnostics, Flight-Recorder breadcrumbs, and webhook client.

Provides industrial-grade observability tailored for clinical DBS software:
1. Strict Zero-PHI scrubbing (`scrub_zero_phi_text`, `normalize_code_path`) that
   never inspects `frame.f_locals`, strips local OS user paths, and redacts
   dates, filenames, serial numbers, and loaded `PatientInformation` strings.
2. Bounded multi-rerun breadcrumb ring buffer (`FlightRecorder`) capturing UI
   control transitions and DSP pipeline stage entries across Streamlit reruns.
3. Structural data-shape contracts (`summarize_dataset_structure`,
   `summarize_stage_shapes`) reporting array lengths, sampling rates, and `NaN`
   counts with zero neural waveform values.
4. Opt-in 1-click TLS `https://` webhook client (`send_bug_report_webhook`)
   compatible with Google Apps Script (`HTTP 302` redirect to
   `script.googleusercontent.com`) and GitHub Issue relays, plus offline
   `mailto:` and `.json` bundle fallbacks.
"""

from collections import OrderedDict
from collections.abc import Iterator, Mapping, MutableMapping
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import http.client
import importlib
from importlib import metadata as importlib_metadata
import json
import os
from pathlib import Path
import platform
import re
import secrets
import ssl
import sys
import tempfile
import threading
import time
import traceback
from typing import Any
import unicodedata
from urllib.parse import quote, urlsplit
import weakref

import numpy as np

from core.config import (
    APP_RELEASE_VERSION,
    BUG_REPORT_CONTACT_EMAIL,
    BUG_REPORT_GITHUB_REPO,
    BUG_REPORT_MAX_BREADCRUMBS,
    BUG_REPORT_TIMEOUT_SEC,
    extract_lead_configuration_items,
    finite_float_val,
    resolve_bug_report_webhook_url,
    resolve_lead_spec,
    safe_dict_list,
)
from core.session_store import KEY_VISIT_PRESET

KEY_FLIGHT_RECORDER = "_commonsense_flight_recorder"
KEY_SENT_BUG_REPORTS = "_commonsense_sent_bug_reports"
DIAGNOSTIC_SCHEMA_VERSION = "commonsense_bug_report_v1"
LIVE_TRACE_SCHEMA_VERSION = "commonsense_live_trace_v1"
DEFAULT_HANG_THRESHOLD_SEC = 4.0

_DIAG_MAX_PAYLOAD_BYTES = 262144
_DIAG_WEBHOOK_COMPACT_TARGET_BYTES = 28672
_DIAG_MAX_RESPONSE_BYTES = 65536
_DIAG_MAX_REDIRECTS = 3

_DIAG_PASSTHROUGH_EXC_NAMES: frozenset[str] = frozenset(
    {
        "FragmentHandledException",
        "RerunException",
        "StopException",
        "SwitchPageException",
        "BdbQuit",
    }
)

_DIAG_SAFE_CLINICAL_WORDS: frozenset[str] = frozenset(
    {
        "left",
        "right",
        "bilateral",
        "unknown",
        "undefined",
        "none",
        "null",
        "n/a",
        "true",
        "false",
        "stn",
        "gpi",
        "vim",
        "ant",
        "alic",
        "aic",
        "male",
        "female",
        "percept",
        "medtronic",
        "sensight",
        "b33005",
        "b33015",
        "b35200",
        "b35300",
        "3389",
        "3387",
        "3391",
        "parkinson",
        "parkinsons",
        "dystonia",
        "tremor",
        "epilepsy",
        "ocd",
        "patient",
        "demo",
        "session",
        "visit",
        "json",
        "file",
        "data",
        "redacted",
        "redacted_phi",
        "redacted_path",
        "redacted_date",
        "redacted_email",
        "session_file",
        "in",
        "on",
        "at",
        "to",
        "of",
        "is",
        "it",
        "or",
        "by",
        "as",
        "an",
        "be",
        "if",
        "no",
        "so",
        "up",
        "hz",
        "db",
        "ms",
        "uv",
        "mv",
        "ok",
        "vs",
        "and",
        "the",
        "for",
        "with",
        "from",
        "into",
        "not",
    }
)

_SAFE_NON_ASCII_SYMBOLS: frozenset[str] = frozenset(
    "Ωµμ°±×÷—–―·•→←↑↓≥≤≈≠∞™®©§¶†‡‰′″ΔδφχψαβγθλσπΣ√∫"
)

SAFE_ERROR_CONTEXT_TAGS: tuple[str, ...] = (
    "Switching modality or tab",
    "Adjusting filter or frequency band",
    "Changing timeline window or smoothing",
    "Selecting recording row or contact",
    "Uploading or merging JSON exports",
    "Exporting report or snapshot",
    "Reproducible on retry",
)

_SAFE_REPORTER_NOTE_VOCAB: frozenset[str] = (
    _DIAG_SAFE_CLINICAL_WORDS
    | frozenset(
        {
            "0",
            "1",
            "10",
            "10a",
            "10b",
            "10c",
            "11",
            "1a",
            "1b",
            "1c",
            "1f",
            "2",
            "2a",
            "2b",
            "2c",
            "2hz",
            "3",
            "3d",
            "8",
            "9",
            "9a",
            "9b",
            "9c",
            "a",
            "aac",
            "about",
            "above",
            "active",
            "actual",
            "adaptive",
            "adbs",
            "add",
            "added",
            "additional",
            "adjust",
            "adjusted",
            "adjusting",
            "after",
            "aggrid",
            "alert",
            "alerts",
            "all",
            "also",
            "amp",
            "amplitude",
            "analysis",
            "anode",
            "annotation",
            "annotations",
            "app",
            "appears",
            "application",
            "applied",
            "apply",
            "area",
            "artifact",
            "artifacts",
            "au",
            "auto",
            "average",
            "awake",
            "axial",
            "axes",
            "axis",
            "back",
            "badge",
            "band",
            "bandpass",
            "bands",
            "bar",
            "base",
            "baseline",
            "battery",
            "before",
            "below",
            "beta",
            "between",
            "bic",
            "bin",
            "bins",
            "bipolar",
            "blank",
            "block",
            "body",
            "both",
            "bottom",
            "bout",
            "bouts",
            "box",
            "brainsense",
            "broken",
            "browser",
            "bug",
            "bundle",
            "burst",
            "bursts",
            "button",
            "buttons",
            "cache",
            "cached",
            "calibration",
            "call",
            "cannot",
            "card",
            "case",
            "cathode",
            "cause",
            "caused",
            "cdbs",
            "cell",
            "center",
            "centroid",
            "cfc",
            "change",
            "changed",
            "changing",
            "channel",
            "channels",
            "chart",
            "charts",
            "check",
            "checked",
            "checking",
            "chronic",
            "circadian",
            "circuit",
            "clean",
            "clear",
            "cleared",
            "click",
            "clicked",
            "clicking",
            "clinic",
            "clinical",
            "clinician",
            "clip",
            "clipped",
            "clock",
            "close",
            "closed",
            "cluster",
            "code",
            "cog",
            "collapse",
            "collapsed",
            "color",
            "colorbar",
            "colorblind",
            "colorscale",
            "column",
            "columns",
            "combined",
            "comparison",
            "composite",
            "compute",
            "computed",
            "computing",
            "concat",
            "concatenate",
            "concatenated",
            "config",
            "configuration",
            "consensus",
            "contact",
            "contacts",
            "container",
            "context",
            "continuous",
            "contour",
            "contrast",
            "control",
            "controls",
            "copy",
            "core",
            "count",
            "counterfactual",
            "coupling",
            "crash",
            "crashed",
            "crashes",
            "crashing",
            "critical",
            "cross",
            "csv",
            "current",
            "curve",
            "custom",
            "cutoff",
            "cv",
            "cwt",
            "cycle",
            "cycles",
            "dark",
            "dashboard",
            "date",
            "dates",
            "day",
            "days",
            "daytime",
            "dbs",
            "de",
            "debug",
            "default",
            "deg",
            "delay",
            "delta",
            "denoise",
            "denoised",
            "denoising",
            "density",
            "depth",
            "detected",
            "detection",
            "developer",
            "device",
            "diagnostics",
            "diagram",
            "diff",
            "difference",
            "directional",
            "disabled",
            "display",
            "displayed",
            "distance",
            "distribution",
            "diurnal",
            "does",
            "domain",
            "dose",
            "double",
            "down",
            "download",
            "downloaded",
            "downloading",
            "drag",
            "drop",
            "dropped",
            "dropping",
            "dsp",
            "dual",
            "duplicate",
            "duration",
            "during",
            "each",
            "ecg",
            "edge",
            "edit",
            "edited",
            "editing",
            "effect",
            "electrode",
            "electrodes",
            "elevated",
            "empty",
            "emr",
            "en",
            "enable",
            "enabled",
            "enabling",
            "end",
            "ensemble",
            "enter",
            "entered",
            "entry",
            "eos",
            "episode",
            "episodes",
            "epoch",
            "epochs",
            "eri",
            "error",
            "errors",
            "euclidean",
            "eval",
            "event",
            "events",
            "every",
            "exception",
            "executed",
            "expander",
            "expected",
            "export",
            "exported",
            "exporter",
            "exporting",
            "exports",
            "extended",
            "external",
            "failed",
            "failing",
            "fails",
            "failure",
            "fallback",
            "fast",
            "feature",
            "fft",
            "field",
            "figure",
            "figures",
            "files",
            "filter",
            "filtered",
            "filtering",
            "filters",
            "final",
            "first",
            "fit",
            "fitted",
            "fitting",
            "fixed",
            "flag",
            "flagged",
            "flat",
            "flight",
            "float",
            "foi",
            "fold",
            "followup",
            "font",
            "fooof",
            "footer",
            "format",
            "formula",
            "found",
            "fraction",
            "fractional",
            "fragment",
            "frame",
            "freeze",
            "freezes",
            "freq",
            "frequencies",
            "frequency",
            "frozen",
            "fs",
            "full",
            "function",
            "gain",
            "gamma",
            "gap",
            "gaps",
            "gate",
            "general",
            "generate",
            "generated",
            "grid",
            "group",
            "groups",
            "guidance",
            "hang",
            "hangs",
            "hardware",
            "harmonics",
            "has",
            "have",
            "header",
            "heatmap",
            "height",
            "help",
            "hemisphere",
            "hemispheres",
            "hfo",
            "hidden",
            "hide",
            "high",
            "history",
            "hold",
            "horizontal",
            "hour",
            "hours",
            "hover",
            "hpf",
            "html",
            "i0",
            "icon",
            "idx",
            "ignore",
            "image",
            "imax",
            "imin",
            "impedance",
            "impedances",
            "implant",
            "implanted",
            "import",
            "inactive",
            "indefinite",
            "index",
            "info",
            "initial",
            "input",
            "ins",
            "inspector",
            "instant",
            "int",
            "intact",
            "interactive",
            "interrogation",
            "interval",
            "invalid",
            "ipg",
            "iqr",
            "isolated",
            "issue",
            "item",
            "items",
            "js",
            "jsons",
            "jump",
            "key",
            "keys",
            "khz",
            "knee",
            "kohm",
            "kohms",
            "kurtosis",
            "label",
            "labels",
            "lag",
            "lang",
            "language",
            "large",
            "last",
            "latency",
            "latest",
            "layout",
            "lead",
            "leads",
            "legend",
            "length",
            "level",
            "levels",
            "lfp",
            "light",
            "limit",
            "limits",
            "line",
            "linear",
            "lines",
            "link",
            "list",
            "live",
            "load",
            "loaded",
            "loading",
            "local",
            "locale",
            "location",
            "log",
            "logs",
            "long",
            "longitudinal",
            "loop",
            "loss",
            "lost",
            "low",
            "lower",
            "lpf",
            "ma",
            "main",
            "manual",
            "map",
            "margin",
            "marker",
            "markers",
            "mask",
            "matrix",
            "max",
            "maximum",
            "mcr",
            "mean",
            "measured",
            "median",
            "memory",
            "menu",
            "merge",
            "merged",
            "merging",
            "message",
            "meta",
            "metadata",
            "method",
            "methods",
            "metric",
            "metrics",
            "mhz",
            "mid",
            "min",
            "minimum",
            "minute",
            "minutes",
            "missing",
            "mixed",
            "mm",
            "mod",
            "modalities",
            "modality",
            "mode",
            "model",
            "models",
            "module",
            "modules",
            "monitor",
            "monopolar",
            "montage",
            "month",
            "months",
            "more",
            "morlet",
            "multi",
            "multiple",
            "multiselect",
            "nan",
            "nans",
            "narrow",
            "nav",
            "navigation",
            "negative",
            "network",
            "neurostimulator",
            "new",
            "next",
            "night",
            "nocturnal",
            "node",
            "nominal",
            "non",
            "normal",
            "normalized",
            "notch",
            "note",
            "notes",
            "nothing",
            "notice",
            "notices",
            "number",
            "numeric",
            "occurred",
            "occurs",
            "off",
            "offline",
            "offset",
            "ohm",
            "ohms",
            "old",
            "once",
            "one",
            "only",
            "onset",
            "open",
            "opened",
            "opening",
            "operating",
            "option",
            "optional",
            "options",
            "order",
            "orientation",
            "original",
            "other",
            "out",
            "outlier",
            "outliers",
            "output",
            "over",
            "overdischarge",
            "overflow",
            "overlay",
            "override",
            "overrides",
            "overview",
            "pac",
            "packet",
            "packets",
            "page",
            "pair",
            "paired",
            "pairs",
            "palette",
            "pan",
            "panel",
            "panels",
            "param",
            "parameter",
            "parameters",
            "params",
            "parrm",
            "part",
            "passive",
            "path",
            "pats",
            "pattern",
            "pc",
            "pdf",
            "peak",
            "peaks",
            "per",
            "percent",
            "percentile",
            "periodic",
            "periodogram",
            "phase",
            "phi",
            "pill",
            "pipeline",
            "plain",
            "plateau",
            "platform",
            "plot",
            "plotly",
            "plots",
            "plotting",
            "plus",
            "png",
            "pocket",
            "point",
            "points",
            "polar",
            "polarity",
            "popover",
            "port",
            "positive",
            "post",
            "power",
            "pre",
            "precomputed",
            "preset",
            "presets",
            "pressed",
            "preview",
            "previous",
            "primary",
            "print",
            "processed",
            "processing",
            "processor",
            "program",
            "programmed",
            "programmer",
            "programming",
            "progress",
            "projected",
            "projection",
            "psd",
            "pulse",
            "pw",
            "python",
            "qa",
            "quality",
            "query",
            "r2",
            "radio",
            "ram",
            "ramp",
            "range",
            "rangeslider",
            "rank",
            "ranked",
            "ranking",
            "ranks",
            "rate",
            "ratio",
            "raw",
            "rc",
            "read",
            "readonly",
            "recompute",
            "recomputed",
            "record",
            "recorded",
            "recorder",
            "recording",
            "recordings",
            "records",
            "recovery",
            "ref",
            "reference",
            "refresh",
            "refreshed",
            "refractory",
            "regime",
            "region",
            "rejected",
            "relative",
            "reload",
            "reloaded",
            "removal",
            "remove",
            "removed",
            "removing",
            "render",
            "rendered",
            "rendering",
            "reopened",
            "repeat",
            "repeated",
            "report",
            "reported",
            "reporter",
            "reporting",
            "reports",
            "repro",
            "reproduce",
            "reproducible",
            "reproduction",
            "reprogrammed",
            "reprogramming",
            "requested",
            "rerun",
            "reruns",
            "reset",
            "residency",
            "residual",
            "resolution",
            "resolved",
            "response",
            "restore",
            "restored",
            "result",
            "results",
            "retry",
            "retrying",
            "return",
            "returned",
            "review",
            "reviewing",
            "ring",
            "rings",
            "rms",
            "role",
            "rolling",
            "root",
            "rotate",
            "rotated",
            "rotation",
            "row",
            "rows",
            "run",
            "running",
            "runtime",
            "s",
            "safe",
            "sample",
            "samples",
            "sampling",
            "save",
            "saved",
            "saw",
            "scale",
            "scales",
            "scaling",
            "scalogram",
            "scan",
            "scatter",
            "schema",
            "scope",
            "score",
            "scores",
            "screen",
            "script",
            "scroll",
            "sd",
            "sec",
            "second",
            "seconds",
            "section",
            "sections",
            "segment",
            "segmented",
            "segments",
            "select",
            "selected",
            "selecting",
            "selection",
            "selectbox",
            "selector",
            "sem",
            "send",
            "sending",
            "sense",
            "sensing",
            "sensitivity",
            "sent",
            "sequential",
            "series",
            "server",
            "sessions",
            "set",
            "setting",
            "settings",
            "setup",
            "severity",
            "sha1",
            "sha256",
            "shape",
            "shapes",
            "shared",
            "shift",
            "shifted",
            "short",
            "show",
            "showcase",
            "showing",
            "shown",
            "side",
            "sidebar",
            "signal",
            "signals",
            "sim",
            "simulated",
            "simulation",
            "single",
            "size",
            "sizes",
            "skeleton",
            "skip",
            "skipped",
            "sleep",
            "slice",
            "slider",
            "slope",
            "slot",
            "slow",
            "small",
            "smooth",
            "smoothed",
            "smoothing",
            "snapshot",
            "snapshots",
            "snr",
            "sort",
            "sorted",
            "sorting",
            "source",
            "space",
            "spacing",
            "span",
            "spec",
            "specparam",
            "spectra",
            "spectral",
            "spectrogram",
            "spectrum",
            "split",
            "spot",
            "stability",
            "stack",
            "stacked",
            "stage",
            "stages",
            "standard",
            "start",
            "started",
            "state",
            "stat",
            "static",
            "stats",
            "status",
            "steering",
            "step",
            "steps",
            "stft",
            "stim",
            "stimulation",
            "stitch",
            "stitched",
            "stop",
            "stopped",
            "store",
            "strategy",
            "stream",
            "streaming",
            "streams",
            "streamlit",
            "stretch",
            "string",
            "strip",
            "structural",
            "structure",
            "structured",
            "style",
            "sub",
            "subband",
            "subheader",
            "subplot",
            "subplots",
            "subsection",
            "summary",
            "suppression",
            "surface",
            "survey",
            "surveys",
            "svg",
            "sweep",
            "sweet",
            "switch",
            "switched",
            "switcher",
            "switching",
            "sync",
            "synced",
            "synchronize",
            "synchronized",
            "synthetic",
            "system",
            "tab",
            "table",
            "tables",
            "tablet",
            "tabs",
            "tag",
            "tags",
            "target",
            "targets",
            "template",
            "test",
            "tested",
            "testing",
            "tests",
            "text",
            "than",
            "that",
            "theme",
            "then",
            "therapeutic",
            "therapy",
            "these",
            "theta",
            "this",
            "those",
            "three",
            "threshold",
            "thresholds",
            "through",
            "tick",
            "ticks",
            "time",
            "timedomain",
            "timeline",
            "timeout",
            "timestamp",
            "timestamps",
            "tip",
            "title",
            "titration",
            "toggle",
            "toggled",
            "toggling",
            "token",
            "too",
            "tool",
            "toolbar",
            "tooltip",
            "tooltips",
            "top",
            "total",
            "trace",
            "traces",
            "track",
            "trail",
            "transition",
            "translated",
            "translation",
            "trend",
            "trends",
            "triage",
            "trigger",
            "triggered",
            "truncation",
            "try",
            "trying",
            "tw",
            "two",
            "type",
            "types",
            "ui",
            "unable",
            "unexpected",
            "unfiltered",
            "unified",
            "unit",
            "units",
            "unsynced",
            "untested",
            "update",
            "updated",
            "updating",
            "upload",
            "uploaded",
            "uploader",
            "uploading",
            "upper",
            "us",
            "use",
            "used",
            "user",
            "using",
            "utc",
            "v",
            "val",
            "valid",
            "value",
            "values",
            "var",
            "variance",
            "vector",
            "verified",
            "verify",
            "version",
            "vertical",
            "via",
            "view",
            "viewer",
            "viewing",
            "views",
            "virtual",
            "visible",
            "visits",
            "visual",
            "voltage",
            "volume",
            "vote",
            "warning",
            "warnings",
            "was",
            "watchdog",
            "waveform",
            "waveforms",
            "wavelet",
            "webhook",
            "weight",
            "weighted",
            "welch",
            "were",
            "when",
            "where",
            "which",
            "while",
            "white",
            "wide",
            "widget",
            "widgets",
            "width",
            "win",
            "window",
            "windows",
            "without",
            "workflow",
            "workspace",
            "wrong",
            "x",
            "xaxis",
            "y",
            "yaxis",
            "yaxis2",
            "year",
            "years",
            "yes",
            "z",
            "zero",
            "zh",
            "zone",
            "zones",
            "zoom",
            "zoomed",
            "zooming",
        }
    )
)

_CANONICAL_NOTE_PLACEHOLDERS: frozenset[str] = frozenset(
    {
        "<REDACTED_PHI>",
        "<REDACTED_PATH>",
        "<REDACTED_DATE>",
        "<REDACTED_EMAIL>",
        "<SESSION_FILE>",
    }
)
_SAFE_NOTE_ERR_RE = re.compile(r"^ERR-[0-9A-Fa-f]{6}$")
_SAFE_NOTE_NUM_RE = re.compile(r"^\d{1,4}(?:\.\d{1,3})?$")
_NOTE_VOCAB_SCAN_RE = re.compile(
    r"<(?:REDACTED_PHI|REDACTED_PATH|REDACTED_DATE"
    r"|REDACTED_EMAIL|SESSION_FILE)>"
    r"|\bERR-[0-9A-Fa-f]{6}\b"
    r"|(?:[^\s\x00-\x7f"
    + re.escape("".join(sorted(_SAFE_NON_ASCII_SYMBOLS)))
    + r"]|[A-Za-z0-9_])+(?:\.\d+)?"
)
_CONSECUTIVE_REDACTED_PHI_RE = re.compile(
    r"<REDACTED_PHI>(?:[\s,.;:/\\|()\[\]-]+<REDACTED_PHI>)+"
)
_NON_ASCII_IDENT_RUN_RE = re.compile(
    r"[A-Za-z0-9_]*[^\s\x00-\x7f"
    + re.escape("".join(sorted(_SAFE_NON_ASCII_SYMBOLS)))
    + r"\"'`,.;:!?\(\)\[\]\{\}<>/\\|@#$%^&*+=~-]+"
    r"(?:[A-Za-z0-9_]|[^\s\x00-\x7f"
    + re.escape("".join(sorted(_SAFE_NON_ASCII_SYMBOLS)))
    + r"\"'`,.;:!?\(\)\[\]\{\}<>/\\|@#$%^&*+=~-])*"
)

_DIAG_SAFE_UI_SUFFIXES: tuple[str, ...] = (
    "_preset",
    "_band",
    "_f_low",
    "_f_high",
    "_mode",
    "_method",
    "_thr",
    "_outlier",
    "_colorscale",
    "_subplots",
    "_thresholds",
    "_rolling",
    "_smooth",
    "_stitch",
    "_virtual_ring",
    "_concatenate",
    "_rangeslider_toggle",
    "_denoise_methods",
    "data_summary",
    "brainsense_additional_info",
    "LFP_additional_info",
    "demo_dataset_scope",
    "_use_demo_file",
    KEY_VISIT_PRESET,
    "cfg_gap_threshold_hours",
    "_strategy",
    "_seg",
    "_slider",
    "_no_filter",
    "_scope",
    "_bin_res",
    "_cmap_lfp",
    "_contrast",
    "_diurnal_curve",
    "_fast",
    "_gain",
    "_fp1",
    "_fp2",
    "_refractory",
    "_decision_radio",
    "_freq_hz",
    "_win_time",
    "_skip_time",
    "_per_dist",
    "_direction",
    "_refine",
    "_Left",
    "_Right",
    "_order",
    "_fmax",
    "_active_channel",
    "_window_mode",
)

_DIAG_SKIP_UI_SUBSTRINGS: tuple[str, ...] = (
    "clinician_notes",
    "patient_ctx",
    "patient_clinical",
    "streaming_clinical",
    "streaming_titration",
    "stream_ctx",
    "data_summary_draft",
    "summary_append",
    "_tw_",
    "file_uploader",
    "percept_json_uploader",
    "aggrid_",
    "download_",
    "export_",
    "bug_report_",
    "_commonsense_",
)

_DIAG_FILE_EXT_RE = re.compile(
    r"\b[^\s/\\:'\"<>|]+\.(?:json|csv|tsv|xlsx|xls|txt|html|mat|npz|edf)\b",
    re.IGNORECASE,
)
_DIAG_PATH_PROSE_STOP = (
    r"(?:in|at|on|for|from|to|with|by|is|was|were|are|be|been|"
    r"failed|cannot|could|would|should|did|does|has|have|had|"
    r"while|during|when|where|because|after|before|into|onto|"
    r"and|or|but|not|via|per|vs)\b"
)
_DIAG_PATH_TOK = r"[^\s/\\:'\"<>|;,)\]}]+"
_DIAG_PATH_STOP_GUARD = (
    rf"{_DIAG_PATH_PROSE_STOP}(?!(?: {_DIAG_PATH_TOK}){{1,12}}[/\\])"
)
_DIAG_PATH_SEG = (
    rf"{_DIAG_PATH_TOK}(?: (?!{_DIAG_PATH_STOP_GUARD}){_DIAG_PATH_TOK}){{0,14}}"
)
_DIAG_UNIX_USER_PATH_RE = re.compile(
    rf"(?:/Users|/home|/Volumes|/private/var|/var/folders)/{_DIAG_PATH_SEG}"
    rf"(?:/{_DIAG_PATH_SEG})*"
)
_DIAG_WIN_PATH_RE = re.compile(
    rf"(?:\\\\+[?.]\\+|(?<![A-Za-z0-9]))[A-Za-z]:(?:\\\\|\\|/){_DIAG_PATH_SEG}"
    rf"(?:(?:\\\\|\\|/){_DIAG_PATH_SEG})*"
)
_DIAG_UNC_PATH_RE = re.compile(
    rf"\\\\+(?:[?.]\\+UNC\\+)?(?![?.]\\+[A-Za-z]:){_DIAG_PATH_SEG}"
    rf"(?:\\+{_DIAG_PATH_SEG})+"
)
_DIAG_QUOTED_OS_PATH_RE = re.compile(
    r"(?P<q>['\"])"
    r"(?:[A-Za-z]:(?:\\\\|\\|/)"
    r"|\\\\\\\\"
    r"|\\\\"
    r"|(?:/Users|/home|/Volumes|/private/var|/var/folders)/)"
    r"[^'\"\r\n]+"
    r"(?P=q)"
)
_DIAG_SAFE_PY_BASENAME_RE = re.compile(r"^[A-Za-z0-9_.-]+\.py$")
_DIAG_FILE_STEM_EXT_RE = re.compile(
    r"\.(?:json|csv|tsv|xlsx|xls|txt|html|mat|npz|edf)$",
    re.IGNORECASE,
)
_DIAG_ISO_DATETIME_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:19|20)\d{2}[-/._]?(?:0[1-9]|1[0-2])"
    r"[-/._]?(?:0[1-9]|[12]\d|3[01])"
    r"(?:[T\s_-]?\d{2}:?\d{2}(?::?\d{2}(?:\.\d+)?)?"
    r"(?:Z|[+-]\d{2}:?\d{2})?)?(?![A-Za-z0-9])"
)
_DIAG_EU_DATE_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:0?[1-9]|[12]\d|3[01])[./](?:0?[1-9]|1[0-2])"
    r"[./](?:19|20)\d{2}(?![A-Za-z0-9])"
)
_DIAG_EMAIL_RE = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)

_DIAG_IDENTITY_PLACEHOLDERS: frozenset[str] = frozenset(
    {
        "unknown",
        "undefined",
        "none",
        "null",
        "n/a",
        "not reported",
        "anonymized",
        "anonymized patient",
        "anonymized clinical showcase",
        "percept",
        "percept pc",
        "percept rc",
        "activa pc",
        "activa rc",
    }
)


class _CrashReportDict(dict[str, Any]):
    """Zero-PHI crash report dict carrying an unserialized redaction context."""

    __slots__ = ("_redaction_ctx_id", "__weakref__")

    def __init__(
        self, *args: Any, redaction_ctx_id: str = "", **kwargs: Any
    ) -> None:
        super().__init__(*args, **kwargs)
        self._redaction_ctx_id = str(redaction_ctx_id)

    def copy(self) -> "_CrashReportDict":
        return _CrashReportDict(self, redaction_ctx_id=self._redaction_ctx_id)

    @property
    def redaction_ctx_id(self) -> str:
        """Return unserialized per-instance redaction context identifier."""
        return self._redaction_ctx_id


# Ephemeral RAM-only redaction store anchored in sys.__dict__ (unserialized).
_MAX_EPHEMERAL_REPORTS = 256
_MAX_EPHEMERAL_CTXS = 512
_DIAG_REDACTION_STORE: dict[str, Any] = sys.__dict__.setdefault(
    "_commonsense_diag_redaction_store",
    {
        "lock": threading.RLock(),
        "live_ctx": {},
        "by_ctx": OrderedDict(),
        "by_report_id": OrderedDict(),
    },
)
_DIAG_REDACTION_LOCK: threading.RLock = _DIAG_REDACTION_STORE["lock"]
_LIVE_REPORT_CTX: dict[
    str, tuple[weakref.ReferenceType[_CrashReportDict], tuple[str, ...]]
] = _DIAG_REDACTION_STORE["live_ctx"]
_EPHEMERAL_CTX_TERMS: OrderedDict[str, tuple[str, ...]] = _DIAG_REDACTION_STORE[
    "by_ctx"
]
_EPHEMERAL_REPORT_TERMS: OrderedDict[str, tuple[str, ...]] = (
    _DIAG_REDACTION_STORE["by_report_id"]
)
_EXPIRED_NOTE_PLACEHOLDER = "[Reporter note omitted: redaction context expired]"


def _register_report_redaction_context(
    report_obj: _CrashReportDict,
    report_id: str,
    sensitive_terms: tuple[str, ...],
) -> None:
    """Bind *sensitive_terms* to *report_obj* without session collisions."""
    ctx_id = report_obj.redaction_ctx_id

    def _on_report_gc(
        unused_ref: weakref.ReferenceType[_CrashReportDict],
        cid: str = ctx_id,
    ) -> None:
        del unused_ref
        with _DIAG_REDACTION_LOCK:
            _LIVE_REPORT_CTX.pop(cid, None)

    wref = weakref.ref(report_obj, _on_report_gc)
    with _DIAG_REDACTION_LOCK:
        _LIVE_REPORT_CTX[ctx_id] = (wref, sensitive_terms)
        _EPHEMERAL_CTX_TERMS[ctx_id] = sensitive_terms
        _EPHEMERAL_CTX_TERMS.move_to_end(ctx_id)
        while len(_EPHEMERAL_CTX_TERMS) > _MAX_EPHEMERAL_CTXS:
            _EPHEMERAL_CTX_TERMS.popitem(last=False)

        if sensitive_terms and report_id:
            prev = _EPHEMERAL_REPORT_TERMS.get(report_id, ())
            if prev:
                merged = tuple(
                    sorted(
                        set(prev) | set(sensitive_terms), key=len, reverse=True
                    )
                )
            else:
                merged = sensitive_terms
            _EPHEMERAL_REPORT_TERMS[report_id] = merged
            _EPHEMERAL_REPORT_TERMS.move_to_end(report_id)
            while len(_EPHEMERAL_REPORT_TERMS) > _MAX_EPHEMERAL_REPORTS:
                _EPHEMERAL_REPORT_TERMS.popitem(last=False)


def _has_non_ascii_identifier_char(text: str) -> bool:
    """Return True when *text* has CJK or non-ASCII identifier characters."""
    return any(
        ord(ch) > 127 and not ch.isspace() and ch not in _SAFE_NON_ASCII_SYMBOLS
        for ch in text
    )


def get_report_sensitive_terms(
    report_or_id: str | Mapping[str, Any] | None,
) -> tuple[str, ...]:
    """Return cached in-RAM redaction terms for *report_or_id*, or `()`."""
    if not report_or_id:
        return ()
    with _DIAG_REDACTION_LOCK:
        ctx_id = getattr(report_or_id, "_redaction_ctx_id", "") or (
            str(report_or_id.get("redaction_context_id") or "")
            if isinstance(report_or_id, Mapping)
            else ""
        )
        if ctx_id:
            live_entry = _LIVE_REPORT_CTX.get(ctx_id)
            if live_entry is not None and live_entry[0]() is not None:
                return live_entry[1]
            if ctx_id in _EPHEMERAL_CTX_TERMS:
                _EPHEMERAL_CTX_TERMS.move_to_end(ctx_id)
                return _EPHEMERAL_CTX_TERMS[ctx_id]
            if isinstance(report_or_id, Mapping):
                return ()
        if isinstance(report_or_id, Mapping):
            rep_id = str(report_or_id.get("report_id") or "")
        else:
            rep_id = str(report_or_id)
        if not rep_id:
            return ()
        terms = _EPHEMERAL_REPORT_TERMS.get(rep_id, ())
        if terms:
            _EPHEMERAL_REPORT_TERMS.move_to_end(rep_id)
            return terms
        live_merged: set[str] = set()
        for wref, lterms in list(_LIVE_REPORT_CTX.values()):
            robj = wref()
            if robj is not None and robj.get("report_id") == rep_id:
                live_merged.update(lterms)
        if live_merged:
            return tuple(sorted(live_merged, key=len, reverse=True))
        return ()


def normalize_structured_error_tags(tags: Any) -> list[str]:
    """Filter *tags* strictly to canonical `SAFE_ERROR_CONTEXT_TAGS`."""
    if not isinstance(tags, (list, tuple, set, frozenset)):
        return []
    allowed = set(SAFE_ERROR_CONTEXT_TAGS)
    seen: set[str] = set()
    cleaned: list[str] = []
    for item in tags:
        if isinstance(item, str) and item in allowed and item not in seen:
            seen.add(item)
            cleaned.append(item)
    return cleaned


def _constrain_reporter_note_vocabulary(text: str, max_len: int = 240) -> str:
    """Enforce a strict Zero-PHI technical allowlist on reporter note tokens."""

    def _repl_tok(match: re.Match[str]) -> str:
        tok = match.group(0)
        if tok in _CANONICAL_NOTE_PLACEHOLDERS or _SAFE_NOTE_ERR_RE.fullmatch(
            tok
        ):
            return tok
        if _has_non_ascii_identifier_char(tok):
            return "<REDACTED_PHI>"
        if (
            _SAFE_NOTE_NUM_RE.fullmatch(tok)
            or tok.lower() in _SAFE_REPORTER_NOTE_VOCAB
        ):
            return tok
        return "<REDACTED_PHI>"

    constrained = _NOTE_VOCAB_SCAN_RE.sub(_repl_tok, text)
    collapsed = _CONSECUTIVE_REDACTED_PHI_RE.sub("<REDACTED_PHI>", constrained)
    collapsed = re.sub(r"\s+", " ", collapsed).strip()
    if len(collapsed) > max_len:
        cut = collapsed[: max(0, max_len - 3)]
        open_idx = cut.rfind("<")
        if open_idx != -1 and ">" not in cut[open_idx:]:
            cut = cut[:open_idx].rstrip()
        return cut + "..."
    return collapsed


def scrub_report_user_note(
    report: Mapping[str, Any] | None,
    user_note: str | None,
    max_len: int = 240,
) -> str:
    """Scrub optional reporter *user_note* using *report*'s isolated context.

    Applies two-stage Zero-PHI defense-in-depth:
    1. Dynamic model redaction (`scrub_zero_phi_text`) against the isolated
       crash report's `sensitive_terms` (failing closed when expired/evicted).
    2. Strict finite technical/UI vocabulary allowlist
       (`_constrain_reporter_note_vocabulary`) so unpunctuated CJK/non-ASCII
       free text and unseen names or identifiers are always redacted.
    """
    if not user_note or not str(user_note).strip():
        return ""
    raw_str = str(user_note).strip()
    if raw_str == _EXPIRED_NOTE_PLACEHOLDER[:max_len]:
        return raw_str
    terms: tuple[str, ...] = ()
    if report is not None:
        ctx_id = getattr(report, "_redaction_ctx_id", "") or (
            str(report.get("redaction_context_id") or "")
            if isinstance(report, Mapping)
            else ""
        )
        if not ctx_id:
            return _EXPIRED_NOTE_PLACEHOLDER[:max_len]
        with _DIAG_REDACTION_LOCK:
            live_entry = _LIVE_REPORT_CTX.get(ctx_id)
            if live_entry is not None and live_entry[0]() is not None:
                terms = live_entry[1]
            elif ctx_id in _EPHEMERAL_CTX_TERMS:
                _EPHEMERAL_CTX_TERMS.move_to_end(ctx_id)
                terms = _EPHEMERAL_CTX_TERMS[ctx_id]
            else:
                return _EXPIRED_NOTE_PLACEHOLDER[:max_len]
    ascii_terms = tuple(
        t for t in terms if not _has_non_ascii_identifier_char(t)
    )
    stage1 = scrub_zero_phi_text(
        raw_str,
        sensitive_terms=ascii_terms,
        max_len=max(max_len * 2, 280),
        redact_unseen_non_ascii=False,
    )
    return _constrain_reporter_note_vocabulary(stage1, max_len=max_len)


@dataclass(slots=True, frozen=True)
class WebhookSendResult:
    """Structured outcome returned by `send_bug_report_webhook`."""

    ok: bool
    status_code: int
    message: str
    issue_reference: str = ""
    deduplicated: bool = False


def is_passthrough_control_exception(exc: BaseException) -> bool:
    """Return True if *exc* is a system or Streamlit control-flow signal."""
    if isinstance(exc, (KeyboardInterrupt, SystemExit, GeneratorExit)):
        return True
    exc_cls = type(exc)
    if exc_cls.__name__ in _DIAG_PASSTHROUGH_EXC_NAMES:
        return True
    mod_name = getattr(exc_cls, "__module__", "") or ""
    return mod_name.startswith("streamlit.runtime.scriptrunner")


def has_active_streamlit_script_ctx() -> bool:
    """Return True when running inside a live Streamlit or AppTest session."""
    for mod_path in (
        "streamlit.runtime.scriptrunner",
        "streamlit.runtime.scriptrunner_utils.script_run_context",
    ):
        try:
            sr_mod = importlib.import_module(mod_path)
            getter = getattr(sr_mod, "get_script_run_ctx", None)
            if callable(getter):
                return getter(suppress_warning=True) is not None
        except (ImportError, RuntimeError, TypeError):
            continue
    return False


def is_active_streamlit_fragment_rerun() -> bool:
    """Return True when executing a partial `@st.fragment` rerun."""
    for mod_path in (
        "streamlit.runtime.scriptrunner_utils.script_run_context",
        "streamlit.runtime.scriptrunner",
    ):
        try:
            sr_mod = importlib.import_module(mod_path)
            getter = getattr(sr_mod, "get_script_run_ctx", None)
            if callable(getter):
                ctx = getter(suppress_warning=True)
                return bool(getattr(ctx, "fragment_ids_this_run", None))
        except (ImportError, RuntimeError, TypeError):
            continue
    return False


def normalize_code_path(raw_path: str | None) -> str:
    """Rewrite filesystem paths so local usernames/directories never leak."""
    if not raw_path:
        return "<UNKNOWN_FILE>"
    norm = str(raw_path).replace("\\", "/").strip()
    if not norm:
        return "<UNKNOWN_FILE>"
    if norm.startswith("<") and norm.endswith(">"):
        return norm

    deploy_marker = "/deployment/dbs-json/"
    if deploy_marker in norm:
        rel = norm.split(deploy_marker, maxsplit=1)[1]
        return f"<DEPLOY_ROOT>/{rel}"

    here_abs = os.path.abspath(__file__)
    root_dir = (
        os.path.dirname(os.path.dirname(here_abs))
        if os.path.basename(here_abs) == "diagnostics.py"
        else os.path.dirname(here_abs)
    )
    runtime_root = f"{root_dir}/".replace("\\", "/")
    if norm.startswith(runtime_root):
        return f"<APP_ROOT>/{norm[len(runtime_root) :]}"

    for app_marker in ("/CommonSense/", "/commonsense/", "/dbs-json/"):
        if app_marker in norm:
            rel = norm.split(app_marker, maxsplit=1)[1]
            return f"<APP_ROOT>/{rel}"

    for pkg_marker in ("/site-packages/", "/dist-packages/"):
        if pkg_marker in norm:
            rel = norm.split(pkg_marker, maxsplit=1)[1]
            return f"<SITE_PACKAGES>/{rel}"

    py_lib_match = re.search(
        r"/(?:lib/python\d+\.\d+|Python\d+/Lib)/(.+)$",
        norm,
        flags=re.IGNORECASE,
    )
    if py_lib_match:
        rel_std = py_lib_match.group(1)
        if " " not in rel_std:
            return f"<STDLIB>/{rel_std}"

    base = os.path.basename(norm)
    if _DIAG_SAFE_PY_BASENAME_RE.fullmatch(base):
        return f"<EXTERNAL>/{base}"
    return "<REDACTED_PATH>"


def _is_collectible_phi_token(
    token: str,
    *,
    is_subpart: bool = False,
    allow_explicit_identity: bool = False,
) -> bool:
    """Return True if *token* is a valid dynamic PHI redaction term."""
    norm_tok = unicodedata.normalize("NFC", str(token or "").strip())
    if not norm_tok or len(norm_tok) > 128:
        return False
    low = norm_tok.lower()
    if low.startswith(
        (
            "leadlocationdef.",
            "diagnosisdef.",
            "diagnosistypedef.",
            "leadmodeldef.",
            "hemispherelocationdef.",
            "sensingchanneldef.",
            "patientgenderdef.",
            "genderdef.",
            "therapygroup",
        )
    ):
        return False
    if allow_explicit_identity:
        if low in _DIAG_IDENTITY_PLACEHOLDERS:
            return False
        if _has_non_ascii_identifier_char(norm_tok):
            return len(norm_tok) >= 1
        if len(norm_tok) == 1:
            return (not is_subpart) and norm_tok.isalnum()
        if is_subpart and norm_tok.isdigit() and len(norm_tok) <= 2:
            return False
        return any(ch.isalnum() for ch in norm_tok)

    if low in _DIAG_SAFE_CLINICAL_WORDS:
        return False
    if _has_non_ascii_identifier_char(norm_tok):
        return len(norm_tok) >= 1
    if len(norm_tok) == 1:
        return False
    if len(norm_tok) == 2:
        if not norm_tok.isalnum():
            return False
        if is_subpart and norm_tok.isdigit():
            return False
        return True
    return any(ch.isalnum() for ch in norm_tok)


_DIAG_SINGLE_ENUM_TOKEN_RE = re.compile(
    r"^(?:leadlocationdef|diagnosisdef|diagnosistypedef|leadmodeldef"
    r"|hemispherelocationdef|sensingchanneldef|patientgenderdef|genderdef)"
    r"\.[A-Za-z0-9_.-]+$|^therapygroup[A-Za-z0-9_.-]*$",
    re.IGNORECASE,
)
_CJK_ROLE_PREFIX_RE = re.compile(
    r"^(?:患者|病人|病患|受试者|主治医师|住院医师|主任医师|副主任医师"
    r"|主治|医生|医师|主任|教授|大夫|护士|顾问|家属|联系人|姓名)+"
)


def _is_cjk_script_char(ch: str) -> bool:
    """Return True if *ch* belongs to CJK, Kana, or Hangul Unicode blocks."""
    cp = ord(ch)
    return (
        0x3040 <= cp <= 0x30FF
        or 0x3400 <= cp <= 0x4DBF
        or 0x4E00 <= cp <= 0x9FFF
        or 0xF900 <= cp <= 0xFAFF
        or 0xAC00 <= cp <= 0xD7AF
        or 0x20000 <= cp <= 0x2CEAF
    )


def _split_unicode_and_script_tokens(text: str, limit: int = 4096) -> list[str]:
    """Split *text* on Unicode P/S/Z/C delimiters and CJK script transitions."""
    tokens: list[str] = []
    buf: list[str] = []
    prev_cjk: bool | None = None
    for ch in text:
        if ch not in ("_", "-") and unicodedata.category(ch)[0] in {
            "P",
            "S",
            "Z",
            "C",
        }:
            if buf:
                tokens.append("".join(buf))
                if len(tokens) >= limit:
                    return tokens
                buf = []
                prev_cjk = None
            continue
        cur_cjk = _is_cjk_script_char(ch)
        if buf and prev_cjk is not None and cur_cjk != prev_cjk:
            tokens.append("".join(buf))
            if len(tokens) >= limit:
                return tokens
            buf = [ch]
        else:
            buf.append(ch)
        prev_cjk = cur_cjk
    if buf and len(tokens) < limit:
        tokens.append("".join(buf))
    return tokens


def _collect_long_run_chunks(
    segment: str,
    sink: set[str],
    *,
    allow_explicit_subparts: bool,
    remaining_budget: int,
) -> int:
    """Slice >128-char contiguous segments into overlapping 64-char chunks."""
    added = 0
    seg_len = len(segment)
    for start_idx in range(0, seg_len, 32):
        if added >= remaining_budget:
            break
        end_idx = min(start_idx + 64, seg_len)
        if end_idx - start_idx < 64 and seg_len >= 64:
            chunk = segment[seg_len - 64 : seg_len]
        else:
            chunk = segment[start_idx:end_idx]
        if _is_collectible_phi_token(
            chunk,
            is_subpart=True,
            allow_explicit_identity=allow_explicit_subparts,
        ):
            sink.add(chunk)
            added += 1
        if end_idx >= seg_len:
            break
    return added


def _extract_scalar_strings(
    obj: Any,
    sink: set[str],
    max_depth: int = 3,
    *,
    allow_explicit_identity: bool = False,
    allow_explicit_subparts: bool = False,
) -> None:
    """Collect candidate PHI strings from metadata dicts in memory."""
    if max_depth < 0 or obj is None:
        return
    if isinstance(obj, str):
        cleaned = unicodedata.normalize("NFC", obj.strip())
        if not cleaned:
            return
        if _is_collectible_phi_token(
            cleaned,
            is_subpart=False,
            allow_explicit_identity=allow_explicit_identity,
        ):
            sink.add(cleaned)
        # Always tokenize bounded free-text / compound strings even when the
        # full field exceeds the 128-char token cap (e.g. ClinicianNotes).
        if not (
            _DIAG_ISO_DATETIME_RE.fullmatch(cleaned)
            or _DIAG_EU_DATE_RE.fullmatch(cleaned)
            or _DIAG_SINGLE_ENUM_TOKEN_RE.fullmatch(cleaned)
        ):
            stem = _DIAG_FILE_STEM_EXT_RE.sub("", cleaned[:16384])
            stem = _DIAG_ISO_DATETIME_RE.sub(" ", stem)
            stem = _DIAG_EU_DATE_RE.sub(" ", stem)
            chunk_budget = 4096
            for word_tok in _split_unicode_and_script_tokens(stem, limit=4096):
                w_clean = unicodedata.normalize(
                    "NFC", word_tok.strip().strip("_-")
                )
                if not w_clean:
                    continue
                if _is_collectible_phi_token(
                    w_clean,
                    is_subpart=True,
                    allow_explicit_identity=allow_explicit_subparts,
                ):
                    sink.add(w_clean)
                if _is_cjk_script_char(w_clean[0]):
                    stripped_cjk = _CJK_ROLE_PREFIX_RE.sub("", w_clean)
                    if stripped_cjk and stripped_cjk != w_clean:
                        if _is_collectible_phi_token(
                            stripped_cjk,
                            is_subpart=True,
                            allow_explicit_identity=allow_explicit_subparts,
                        ):
                            sink.add(stripped_cjk)
                    for cjk_src in (w_clean, stripped_cjk):
                        for k_len in (2, 3, 4):
                            for idx_c in range(
                                max(0, len(cjk_src) - k_len + 1)
                            ):
                                sink.add(cjk_src[idx_c : idx_c + k_len])
                sub_parts = (
                    re.split(r"[_\-]+", w_clean)
                    if ("_" in w_clean or "-" in w_clean)
                    else [w_clean]
                )
                for sub_tok in sub_parts:
                    p_clean = unicodedata.normalize("NFC", sub_tok.strip())
                    if len(sub_parts) > 1 and _is_collectible_phi_token(
                        p_clean,
                        is_subpart=True,
                        allow_explicit_identity=allow_explicit_subparts,
                    ):
                        sink.add(p_clean)
                    if (
                        allow_explicit_identity
                        and len(p_clean) > 128
                        and chunk_budget > 0
                    ):
                        chunk_budget -= _collect_long_run_chunks(
                            p_clean,
                            sink,
                            allow_explicit_subparts=allow_explicit_subparts,
                            remaining_budget=chunk_budget,
                        )
        return
    if isinstance(obj, dict):
        for val in obj.values():
            _extract_scalar_strings(
                val,
                sink,
                max_depth=max_depth - 1,
                allow_explicit_identity=allow_explicit_identity,
                allow_explicit_subparts=allow_explicit_subparts,
            )
    elif isinstance(obj, (list, tuple, set)):
        for item in list(obj)[:20]:
            _extract_scalar_strings(
                item,
                sink,
                max_depth=max_depth - 1,
                allow_explicit_identity=allow_explicit_identity,
                allow_explicit_subparts=allow_explicit_subparts,
            )


_EXPLICIT_NAME_ID_KEYS: frozenset[str] = frozenset(
    {
        "first name",
        "last name",
        "full name",
        "name",
        "patient name",
        "patient id",
        "id",
        "patientfirstname",
        "patientlastname",
        "patientfullname",
        "patientname",
        "patientid",
        "neurostimulatorserialnumber",
        "deviceserialnumber",
        "serial number",
        "serial",
    }
)
_EXPLICIT_FREETEXT_PHI_KEYS: frozenset[str] = frozenset(
    {
        "clinician notes",
        "cliniciannotes",
        "notes",
        "birthday",
        "date of birth",
        "patientdateofbirth",
        "devicename",
        "device name",
    }
)


def _extract_keyed_identity_map(
    mapping_obj: Any, sink: set[str], max_depth: int = 3
) -> None:
    """Extract PHI tokens from dict fields using key-aware identity priority."""
    if max_depth < 0 or not isinstance(mapping_obj, dict):
        return
    for key, val in mapping_obj.items():
        key_low = str(key).strip().lower()
        if isinstance(val, dict):
            _extract_keyed_identity_map(val, sink, max_depth=max_depth - 1)
        elif key_low in _EXPLICIT_NAME_ID_KEYS:
            _extract_scalar_strings(
                val,
                sink,
                max_depth=max_depth - 1,
                allow_explicit_identity=True,
                allow_explicit_subparts=True,
            )
        elif key_low in _EXPLICIT_FREETEXT_PHI_KEYS:
            _extract_scalar_strings(
                val,
                sink,
                max_depth=max_depth - 1,
                allow_explicit_identity=True,
                allow_explicit_subparts=False,
            )
        else:
            _extract_scalar_strings(
                val,
                sink,
                max_depth=max_depth - 1,
                allow_explicit_identity=False,
                allow_explicit_subparts=False,
            )


def collect_sensitive_terms_from_model(model: Any) -> tuple[str, ...]:
    """Build an in-memory redaction blocklist from loaded patient/file state."""
    if model is None:
        return ()
    candidates: set[str] = set()
    pat_info = getattr(model, "patient_info", None)
    if isinstance(pat_info, dict):
        _extract_keyed_identity_map(pat_info, candidates)
    else:
        _extract_scalar_strings(pat_info, candidates)
    _extract_scalar_strings(
        getattr(model, "loaded_file_names", None), candidates
    )

    dev_info = getattr(model, "dev_info", None)
    if isinstance(dev_info, dict):
        for key, val in dev_info.items():
            key_low = str(key).strip().lower()
            if key_low in _EXPLICIT_NAME_ID_KEYS or "serial" in key_low:
                _extract_scalar_strings(
                    val,
                    candidates,
                    allow_explicit_identity=True,
                    allow_explicit_subparts=True,
                )
            elif any(
                tag in key_low
                for tag in ("id", "name", "implant", "date", "note")
            ):
                _extract_scalar_strings(
                    val,
                    candidates,
                    allow_explicit_identity=True,
                    allow_explicit_subparts=False,
                )

    raw_json = getattr(model, "json_data", None)
    if isinstance(raw_json, dict):
        pat_raw = raw_json.get("PatientInformation")
        if isinstance(pat_raw, dict):
            _extract_keyed_identity_map(pat_raw, candidates)
        else:
            _extract_scalar_strings(pat_raw, candidates)
        _extract_scalar_strings(raw_json.get("_loaded_file_names"), candidates)
        dev_raw = raw_json.get("DeviceInformation")
        if isinstance(dev_raw, dict):
            for sub in (dev_raw.get("Final"), dev_raw.get("Initial"), dev_raw):
                if isinstance(sub, dict):
                    for field_k in (
                        "NeurostimulatorSerialNumber",
                        "DeviceSerialNumber",
                    ):
                        _extract_scalar_strings(
                            sub.get(field_k),
                            candidates,
                            allow_explicit_identity=True,
                            allow_explicit_subparts=True,
                        )
                    for field_k in ("DeviceName", "ClinicianNotes"):
                        _extract_scalar_strings(
                            sub.get(field_k),
                            candidates,
                            allow_explicit_identity=True,
                            allow_explicit_subparts=False,
                        )

    # Sort longest-first so full names are scrubbed before substrings.
    return tuple(sorted(candidates, key=len, reverse=True))


def scrub_zero_phi_text(
    raw_text: str | None,
    sensitive_terms: tuple[str, ...] = (),
    max_len: int = 280,
    *,
    redact_unseen_non_ascii: bool = True,
) -> str:
    """Redact PHI, dates, filenames, emails, and OS user paths from text.

    Applies deterministic regex scrubbing for Unix/Windows/UNC paths (including
    spaced user/folder names), email addresses, ISO-8601 and European calendar
    dates, and `.json`/`.html`/`.csv` session filenames before Unicode NFC-
    normalized, case-insensitive replacement of dynamic patient or clinician
    tokens in `sensitive_terms`.

    Args:
        raw_text: Unsanitized exception message, code line, or breadcrumb text
            (`None` or empty strings return `""`).
        sensitive_terms: Tuple of dynamic patient/session strings (names, IDs,
            serial numbers, notes) collected from the active `DataModel`; non-
            ASCII terms (`len >= 1`) and terms with `>= 6` characters match
            substrings, whereas `1-5` character ASCII terms match identifier
            boundaries.
        max_len: Maximum character length of the returned scrubbed string
            (truncates with trailing `"..."` when exceeded).

    Returns:
        Whitespace-normalized, PHI-redacted string bounded to `max_len`
        characters.
    """
    if not raw_text:
        return ""
    scrubbed = unicodedata.normalize("NFC", str(raw_text).strip())
    if not scrubbed:
        return ""

    # Scrub structured syntactic patterns first while delimiters are intact.
    scrubbed = _DIAG_QUOTED_OS_PATH_RE.sub(
        lambda m: f"{m.group('q')}<REDACTED_PATH>{m.group('q')}",
        scrubbed,
    )
    scrubbed = _DIAG_WIN_PATH_RE.sub("<REDACTED_PATH>", scrubbed)
    scrubbed = _DIAG_UNC_PATH_RE.sub("<REDACTED_PATH>", scrubbed)
    scrubbed = _DIAG_UNIX_USER_PATH_RE.sub("<REDACTED_PATH>", scrubbed)
    scrubbed = _DIAG_EMAIL_RE.sub("<REDACTED_EMAIL>", scrubbed)
    scrubbed = _DIAG_ISO_DATETIME_RE.sub("<REDACTED_DATE>", scrubbed)
    scrubbed = _DIAG_EU_DATE_RE.sub("<REDACTED_DATE>", scrubbed)
    scrubbed = _DIAG_FILE_EXT_RE.sub("<SESSION_FILE>", scrubbed)

    for term in sensitive_terms:
        if not term:
            continue
        t_nfc = unicodedata.normalize("NFC", str(term).strip())
        if not t_nfc:
            continue
        if _has_non_ascii_identifier_char(t_nfc) or len(t_nfc) >= 6:
            scrubbed = re.sub(
                re.escape(t_nfc),
                "<REDACTED_PHI>",
                scrubbed,
                flags=re.IGNORECASE,
            )
        else:
            pattern = f"(?<![A-Za-z0-9_]){re.escape(t_nfc)}(?![A-Za-z0-9_])"
            scrubbed = re.sub(
                pattern, "<REDACTED_PHI>", scrubbed, flags=re.IGNORECASE
            )

    if redact_unseen_non_ascii:
        scrubbed = _NON_ASCII_IDENT_RUN_RE.sub("<REDACTED_PHI>", scrubbed)
    scrubbed = _CONSECUTIVE_REDACTED_PHI_RE.sub("<REDACTED_PHI>", scrubbed)
    scrubbed = re.sub(r"\s+", " ", scrubbed).strip()

    if len(scrubbed) > max_len:
        return scrubbed[: max_len - 3] + "..."
    return scrubbed


_SAFE_META_SCHEMA_KEYS: frozenset[str] = frozenset(
    {
        "kind",
        "n_records",
        "n_channels",
        "samples_min",
        "samples_max",
        "fs_hz",
        "dtypes",
        "nan_count",
        "inf_count",
        "empty_channels",
        "packet_gap_channels",
        "n_rows",
        "n_cols",
        "size",
        "shape",
        "dtype",
        "n_items",
        "n_keys",
        "n_visits",
        "n_hemispheres",
        "points_min",
        "points_max",
        "changed",
        "controls",
    }
)


def _sanitize_meta_value(
    val: Any, sensitive_terms: tuple[str, ...] = ()
) -> Any:
    """Convert breadcrumb metadata values into safe JSON scalars."""
    if val is None or isinstance(val, (bool, int)):
        return val
    if isinstance(val, float):
        if np.isnan(val):
            return "NaN"
        if np.isinf(val):
            return "Inf" if val > 0 else "-Inf"
        return round(val, 4)
    if isinstance(val, str):
        return scrub_zero_phi_text(
            val, sensitive_terms=sensitive_terms, max_len=96
        )
    if isinstance(val, (list, tuple)):
        return [
            _sanitize_meta_value(item, sensitive_terms=sensitive_terms)
            for item in list(val)[:12]
        ]
    if isinstance(val, dict):
        out: dict[str, Any] = {}
        for k, v in list(val.items())[:16]:
            k_str = str(k)
            safe_k = (
                k_str
                if k_str in _SAFE_META_SCHEMA_KEYS
                else scrub_zero_phi_text(
                    k_str, sensitive_terms=sensitive_terms, max_len=64
                )
            )
            out[safe_k] = _sanitize_meta_value(
                v, sensitive_terms=sensitive_terms
            )
        return out
    return scrub_zero_phi_text(
        type(val).__name__, sensitive_terms=sensitive_terms, max_len=48
    )


class FlightRecorder:
    """Bounded multi-rerun breadcrumb ring buffer stored in session state."""

    __slots__ = ("_state",)

    def __init__(
        self,
        backing_state: MutableMapping[str, Any]
        | MutableMapping[str | int, Any],
    ) -> None:
        self._state = backing_state

    def _ensure_bucket(self) -> dict[str, Any]:
        bucket = self._state.get(KEY_FLIGHT_RECORDER)
        if not isinstance(bucket, dict):
            bucket = {
                "session_trace_id": secrets.token_hex(8),
                "boot_monotonic": time.monotonic(),
                "rerun_count": 0,
                "seq": 0,
                "breadcrumbs": [],
                "last_ui_snapshot": {},
            }
            self._state[KEY_FLIGHT_RECORDER] = bucket
        elif not bucket.get("session_trace_id"):
            bucket["session_trace_id"] = secrets.token_hex(8)
        return bucket

    def _snapshot_safe_ui_controls(self) -> dict[str, Any]:
        """Extract non-PHI boolean/numeric/enum control values for diffing."""
        snap: dict[str, Any] = {}
        for raw_key, raw_val in list(self._state.items()):
            key_str = str(raw_key)
            if key_str != "_use_demo_file" and key_str.startswith("_"):
                continue
            if any(skip in key_str for skip in _DIAG_SKIP_UI_SUBSTRINGS):
                continue
            if not any(
                key_str == sfx or key_str.endswith(sfx)
                for sfx in _DIAG_SAFE_UI_SUFFIXES
            ):
                continue
            if isinstance(raw_val, (bool, int)):
                snap[key_str] = raw_val
            elif isinstance(raw_val, float):
                if np.isfinite(raw_val):
                    snap[key_str] = round(raw_val, 4)
            elif isinstance(raw_val, str) and len(raw_val) <= 72:
                snap[key_str] = scrub_zero_phi_text(raw_val, max_len=72)
            elif isinstance(raw_val, (list, tuple)) and len(raw_val) <= 10:
                if all(
                    isinstance(x, (str, int, float, bool)) and len(str(x)) <= 64
                    for x in raw_val
                ):
                    snap[key_str] = [
                        scrub_zero_phi_text(str(x), max_len=64)
                        if isinstance(x, str)
                        else x
                        for x in raw_val
                    ]
        return snap

    def begin_rerun(self) -> int:
        """Advance rerun counter and record any safe UI widget transitions."""
        bucket = self._ensure_bucket()
        bucket["rerun_count"] = int(bucket.get("rerun_count", 0)) + 1
        rerun_no = int(bucket["rerun_count"])

        current_ui = self._snapshot_safe_ui_controls()
        prev_ui = bucket.get("last_ui_snapshot")
        if isinstance(prev_ui, dict) and prev_ui:
            changed: dict[str, Any] = {}
            for k, v in current_ui.items():
                if prev_ui.get(k) != v:
                    changed[k] = v
            for k in prev_ui:
                if k not in current_ui:
                    changed[k] = "<cleared>"
            if changed:
                self.record(
                    "ui.diff",
                    "User control state updated",
                    {"changed": changed},
                )
        bucket["last_ui_snapshot"] = current_ui
        self.persist_live_trace(active_stage="streamlit.rerun_active")
        return rerun_no

    def sync_ui_snapshot(self) -> None:
        """Capture end-of-rerun widget defaults for next-rerun diffs."""
        bucket = self._ensure_bucket()
        current_ui = self._snapshot_safe_ui_controls()
        prev_ui = bucket.get("last_ui_snapshot")
        if isinstance(prev_ui, dict) and prev_ui != current_ui:
            changed = {
                k: v for k, v in current_ui.items() if prev_ui.get(k) != v
            }
            if changed and int(bucket.get("rerun_count", 0)) <= 1:
                self.record(
                    "ui.init",
                    "Initial panel controls hydrated",
                    {"controls": changed},
                )
        bucket["last_ui_snapshot"] = current_ui
        self.persist_live_trace(active_stage=None)

    def record(
        self,
        category: str,
        action: str,
        meta: dict[str, Any] | None = None,
        sensitive_terms: tuple[str, ...] = (),
    ) -> None:
        """Append a Zero-PHI breadcrumb to the bounded ring buffer."""
        bucket = self._ensure_bucket()
        bucket["seq"] = int(bucket.get("seq", 0)) + 1
        boot_t = float(bucket.get("boot_monotonic", time.monotonic()))
        t_rel_s = round(max(0.0, time.monotonic() - boot_t), 3)

        entry: dict[str, Any] = {
            "seq": int(bucket["seq"]),
            "rerun": int(bucket.get("rerun_count", 1)),
            "t_rel_s": t_rel_s,
            "category": scrub_zero_phi_text(
                category, sensitive_terms=sensitive_terms, max_len=40
            ),
            "action": scrub_zero_phi_text(
                action, sensitive_terms=sensitive_terms, max_len=120
            ),
        }
        if meta:
            entry["meta"] = _sanitize_meta_value(
                meta, sensitive_terms=sensitive_terms
            )

        crumbs: list[dict[str, Any]] = bucket.setdefault("breadcrumbs", [])
        crumbs.append(entry)
        max_keep = max(5, int(BUG_REPORT_MAX_BREADCRUMBS))
        if len(crumbs) > max_keep:
            del crumbs[:-max_keep]

    def record_step_data(
        self,
        step_name: str,
        data_obj: Any,
        extra_meta: dict[str, Any] | None = None,
        sensitive_terms: tuple[str, ...] = (),
    ) -> None:
        """Record intermediate pipeline step data types, shapes, and NaNs."""
        shape_meta = summarize_stage_shapes(data_obj)
        if extra_meta:
            shape_meta = {**shape_meta, **extra_meta}
        self.record(
            "pipeline.step",
            step_name,
            shape_meta,
            sensitive_terms=sensitive_terms,
        )

    def export_state(self) -> dict[str, Any]:
        """Return a serializable copy of rerun count and breadcrumbs."""
        bucket = self._ensure_bucket()
        crumbs = list(bucket.get("breadcrumbs", []))
        step_trail = [
            {
                "seq": c.get("seq"),
                "rerun": c.get("rerun"),
                "step": c.get("action"),
                "shape": c.get("meta", {}),
            }
            for c in crumbs
            if c.get("category") == "pipeline.step"
        ][-12:]
        return {
            "total_reruns": int(bucket.get("rerun_count", 0)),
            "breadcrumbs": crumbs,
            "step_data_trail": step_trail,
        }

    def _should_persist_live_trace(self, force: bool = False) -> bool:
        """Return True when live disk flight-trace persistence is active."""
        if force or bool(os.environ.get("COMMONSENSE_TRACE_DIR")):
            return True
        return has_active_streamlit_script_ctx()

    def persist_live_trace(
        self,
        active_stage: str | None = None,
        stage_meta: dict[str, Any] | None = None,
        force: bool = False,
    ) -> Path | None:
        """Persist Zero-PHI live breadcrumbs to `live_flight_trace.json`."""
        if not self._should_persist_live_trace(force=force):
            return None
        bucket = self._ensure_bucket()
        crumbs = list(bucket.get("breadcrumbs", []))[-32:]
        payload: dict[str, Any] = {
            "schema_version": LIVE_TRACE_SCHEMA_VERSION,
            "app_version": APP_RELEASE_VERSION,
            "updated_epoch_s": round(time.time(), 3),
            "total_reruns": int(bucket.get("rerun_count", 0)),
            "active_stage": (
                scrub_zero_phi_text(active_stage, max_len=120)
                if active_stage
                else None
            ),
            "active_stage_meta": (
                _sanitize_meta_value(stage_meta) if stage_meta else None
            ),
            "ui_controls": self._snapshot_safe_ui_controls(),
            "breadcrumbs": crumbs,
        }
        return _atomic_write_trace_json("live_flight_trace.json", payload)

    @contextmanager
    def track_stage(
        self,
        stage_name: str,
        meta: dict[str, Any] | None = None,
        sensitive_terms: tuple[str, ...] = (),
        hang_threshold_sec: float = DEFAULT_HANG_THRESHOLD_SEC,
        force_persist: bool = False,
    ) -> Iterator[None]:
        """Track a DSP/UI stage with live disk flush and HangWatchdog."""
        clean_stage = scrub_zero_phi_text(
            stage_name, sensitive_terms=sensitive_terms, max_len=120
        )
        clean_meta = (
            _sanitize_meta_value(meta, sensitive_terms=sensitive_terms)
            if meta
            else None
        )
        self.record(
            "pipeline.enter",
            clean_stage,
            clean_meta if isinstance(clean_meta, dict) else None,
            sensitive_terms=sensitive_terms,
        )
        persist_on = self._should_persist_live_trace(force=force_persist)
        if persist_on:
            self.persist_live_trace(
                active_stage=clean_stage,
                stage_meta=clean_meta if isinstance(clean_meta, dict) else None,
                force=force_persist,
            )

        t0 = time.monotonic()
        worker_ident = threading.get_ident()
        watchdog: threading.Timer | None = None
        if persist_on and hang_threshold_sec > 0.0:
            bucket = self._ensure_bucket()
            sess_trace_id = str(bucket.get("session_trace_id") or "")
            crumbs_snap = list(bucket.get("breadcrumbs", []))[-24:]
            rerun_no = int(bucket.get("rerun_count", 1))
            ui_snap = self._snapshot_safe_ui_controls()

            def _on_stage_hang() -> None:
                elapsed_s = round(max(0.0, time.monotonic() - t0), 3)
                frames = extract_scrubbed_thread_stack(worker_ident)
                hang_payload: dict[str, Any] = {
                    "schema_version": LIVE_TRACE_SCHEMA_VERSION,
                    "app_version": APP_RELEASE_VERSION,
                    "session_trace_id": sess_trace_id,
                    "captured_epoch_s": round(time.time(), 3),
                    "hang_threshold_sec": float(hang_threshold_sec),
                    "elapsed_sec": elapsed_s,
                    "rerun": rerun_no,
                    "stalled_stage": clean_stage,
                    "stage_meta": clean_meta,
                    "ui_controls": ui_snap,
                    "python_stack_frames": frames,
                    "breadcrumbs": crumbs_snap,
                }
                fname = (
                    f"last_hang_trace_{sess_trace_id}.json"
                    if sess_trace_id
                    else "last_hang_trace.json"
                )
                _atomic_write_trace_json(fname, hang_payload)
                _prune_stale_hang_traces()

            watchdog = threading.Timer(
                float(hang_threshold_sec), _on_stage_hang
            )
            watchdog.daemon = True
            watchdog.start()

        try:
            yield
        finally:
            if watchdog is not None:
                watchdog.cancel()
            elapsed_ms = round(max(0.0, (time.monotonic() - t0) * 1000.0), 1)
            done_meta: dict[str, Any] = {"elapsed_ms": elapsed_ms}
            if isinstance(clean_meta, dict):
                done_meta.update(clean_meta)
            self.record(
                "pipeline.done",
                clean_stage,
                done_meta,
                sensitive_terms=sensitive_terms,
            )
            if persist_on:
                self.persist_live_trace(active_stage=None, force=force_persist)

    def build_client_live_snapshot(
        self,
        model: Any = None,
        is_demo: bool = False,
        phase: str = "rerun_complete",
    ) -> dict[str, Any]:
        """Build a compact Zero-PHI JSON snapshot for instant JS export."""
        bucket = self._ensure_bucket()
        sess_trace_id = str(bucket.get("session_trace_id") or "")
        crumbs = list(bucket.get("breadcrumbs", []))[-25:]
        recent_hang = load_recent_hang_trace(
            max_age_sec=3600.0, session_trace_id=sess_trace_id
        )
        snap: dict[str, Any] = {
            "schema_version": LIVE_TRACE_SCHEMA_VERSION,
            "app_version": APP_RELEASE_VERSION,
            "snapshot_phase": str(phase or "rerun_complete"),
            "emitted_epoch_s": round(time.time(), 3),
            "total_reruns": int(bucket.get("rerun_count", 0)),
            "dataset": summarize_dataset_structure(
                model, is_demo=bool(is_demo)
            ),
            "ui_controls": self._snapshot_safe_ui_controls(),
            "server_breadcrumbs": crumbs,
        }
        if isinstance(recent_hang, dict):
            snap["recent_hang_watchdog"] = recent_hang
        return snap


def resolve_live_trace_dir() -> Path | None:
    """Resolve and create Zero-PHI local flight-trace directory."""
    env_dir = str(os.environ.get("COMMONSENSE_TRACE_DIR") or "").strip()
    candidates = (
        [Path(env_dir)]
        if env_dir
        else [
            Path.home() / ".commonsense_dbs",
            Path(tempfile.gettempdir()) / "commonsense_dbs",
        ]
    )
    for cand in candidates:
        try:
            cand.mkdir(mode=0o700, parents=True, exist_ok=True)
            return cand
        except OSError:
            continue
    return None


def _atomic_write_trace_json(
    filename: str, payload: dict[str, Any]
) -> Path | None:
    """Atomically write *payload* JSON inside `resolve_live_trace_dir()`."""
    trace_dir = resolve_live_trace_dir()
    if trace_dir is None:
        return None
    target = trace_dir / filename
    tmp = trace_dir / f".{filename}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        raw = json.dumps(payload, ensure_ascii=False, indent=2)
        tmp.write_text(raw, encoding="utf-8")
        os.replace(tmp, target)
        return target
    except OSError:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        return None


def _prune_stale_hang_traces(
    max_age_sec: float = 3600.0, max_files: int = 16
) -> None:
    """Remove expired or excess session `last_hang_trace_*.json` files."""
    trace_dir = resolve_live_trace_dir()
    if trace_dir is None:
        return
    now = time.time()
    kept: list[tuple[float, Path]] = []
    try:
        for path in trace_dir.glob("last_hang_trace_*.json"):
            try:
                mtime = path.stat().st_mtime
                if now - mtime > max_age_sec:
                    path.unlink(missing_ok=True)
                else:
                    kept.append((mtime, path))
            except OSError:
                continue
        if len(kept) > max_files:
            kept.sort(key=lambda item: item[0])
            for _, old_path in kept[:-max_files]:
                try:
                    old_path.unlink(missing_ok=True)
                except OSError:
                    continue
    except OSError:
        pass


def load_recent_hang_trace(
    max_age_sec: float = 3600.0,
    session_trace_id: str | None = None,
) -> dict[str, Any] | None:
    """Load recent hang trace if captured within *max_age_sec* for session."""
    trace_dir = resolve_live_trace_dir()
    if trace_dir is None:
        return None
    if session_trace_id is not None:
        clean_id = re.sub(r"[^a-fA-F0-9]", "", str(session_trace_id))
        if not clean_id:
            return None
        candidates = [trace_dir / f"last_hang_trace_{clean_id}.json"]
    else:
        legacy = trace_dir / "last_hang_trace.json"
        scoped = sorted(
            trace_dir.glob("last_hang_trace_*.json"),
            key=lambda p: p.stat().st_mtime if p.exists() else 0.0,
            reverse=True,
        )
        candidates = ([legacy] if legacy.is_file() else []) + scoped
    for target in candidates:
        try:
            if not target.is_file():
                continue
            age = time.time() - target.stat().st_mtime
            if age < 0.0 or age > float(max_age_sec):
                continue
            parsed = json.loads(target.read_text(encoding="utf-8"))
            if not isinstance(parsed, dict):
                continue
            if (
                session_trace_id is not None
                and parsed.get("session_trace_id") != session_trace_id
            ):
                continue
            clean_out = dict(parsed)
            clean_out.pop("session_trace_id", None)
            return clean_out
        except (OSError, ValueError, TypeError):
            continue
    return None


def extract_scrubbed_thread_stack(
    thread_ident: int | None,
) -> list[dict[str, Any]]:
    """Sample normalized Zero-PHI Python call frames without reading locals."""
    if thread_ident is None:
        return []
    frames_fn = getattr(sys, "_current_frames", None)
    if not callable(frames_fn):
        return []
    try:
        frame = frames_fn().get(int(thread_ident))
    except Exception:  # pylint: disable=broad-exception-caught
        frame = None
    chain = []
    depth = 0
    while frame is not None and depth < 24:
        code = frame.f_code
        chain.append(
            {
                "file": normalize_code_path(code.co_filename),
                "line": int(frame.f_lineno),
                "func": scrub_zero_phi_text(code.co_name, max_len=80),
            }
        )
        frame = frame.f_back
        depth += 1
    chain.reverse()
    return chain


def summarize_dataset_structure(
    model: Any, is_demo: bool = False
) -> dict[str, Any]:
    """Extract structural dataset metadata with zero patient identifiers."""
    if model is None:
        return {"loaded": False}

    fnames = getattr(model, "loaded_file_names", None) or []
    modalities = getattr(model, "data_summary", None) or []
    is_snapshot = bool(getattr(model, "is_snapshot_mode", False))

    device_family = "Unknown"
    dev_info = getattr(model, "dev_info", None)
    if isinstance(dev_info, dict):
        dev_str = " ".join(
            str(dev_info.get(k, ""))
            for k in ("Device", "Model", "Neurostimulator", "Type")
        ).upper()
        if "B35300" in dev_str or "PERCEPT RC" in dev_str:
            device_family = "Percept RC (B35300)"
        elif "B35200" in dev_str or "PERCEPT PC" in dev_str:
            device_family = "Percept PC (B35200)"

    lead_codes: set[str] = set()
    raw_json = getattr(model, "json_data", None)
    for item in extract_lead_configuration_items(raw_json):
        spec = resolve_lead_spec(str(item.get("Model") or ""))
        if spec is not None:
            lead_codes.add(spec.code)

    return {
        "loaded": bool(fnames or modalities or raw_json),
        "n_files": len(fnames) if isinstance(fnames, list) else 0,
        "is_demo_dataset": bool(is_demo),
        "is_snapshot_mode": is_snapshot,
        "device_family": device_family,
        "lead_models": sorted(lead_codes),
        "available_modalities": [
            scrub_zero_phi_text(str(m), max_len=64)
            for m in list(modalities)[:16]
        ],
    }


def summarize_stage_shapes(stage_data: Any) -> dict[str, Any]:
    """Summarize array lengths, sampling rates, and NaN counts (zero values)."""
    if stage_data is None:
        return {"kind": "none"}

    if isinstance(stage_data, list):
        if not stage_data:
            return {"kind": "empty_list", "n_items": 0}
        first = stage_data[0]
        if isinstance(first, dict) and (
            "key" in first
            or any(
                isinstance(v, dict)
                and ("TimeDomainData" in v or "SampleRateInHz" in v)
                for k, v in first.items()
                if k != "key"
            )
        ):
            n_channels = 0
            lengths: list[int] = []
            fs_set: set[float] = set()
            dtypes: set[str] = set()
            nan_total = 0
            inf_total = 0
            empty_channels = 0
            gap_channels = 0
            for rec in stage_data:
                if not isinstance(rec, dict):
                    continue
                for ch_k, ch_v in rec.items():
                    if ch_k == "key" or not isinstance(ch_v, dict):
                        continue
                    n_channels += 1
                    sig = ch_v.get("TimeDomainData")
                    if sig is None:
                        sig = ch_v.get("data")
                    fs_f = finite_float_val(ch_v.get("SampleRateInHz"))
                    if fs_f is not None and fs_f > 0:
                        fs_set.add(round(fs_f, 2))
                    integrity = ch_v.get("Integrity")
                    if isinstance(integrity, dict) and integrity.get(
                        "has_gaps"
                    ):
                        gap_channels += 1
                    if sig is None:
                        empty_channels += 1
                        continue
                    arr = np.asarray(sig)
                    dtypes.add(str(arr.dtype))
                    lengths.append(int(arr.size))
                    if arr.size == 0:
                        empty_channels += 1
                    elif np.issubdtype(arr.dtype, np.number):
                        nan_total += int(np.isnan(arr).sum())
                        inf_total += int(np.isinf(arr).sum())
            return {
                "kind": "timedomain_records",
                "n_records": len(stage_data),
                "n_channels": n_channels,
                "samples_min": min(lengths) if lengths else 0,
                "samples_max": max(lengths) if lengths else 0,
                "fs_hz": sorted(fs_set),
                "dtypes": sorted(dtypes),
                "nan_count": nan_total,
                "inf_count": inf_total,
                "empty_channels": empty_channels,
                "packet_gap_channels": gap_channels,
            }

        if isinstance(first, dict) and ("LFP" in first or "DateTime" in first):
            pts: list[int] = []
            dtypes_tl: set[str] = set()
            nan_tl = 0
            for item in stage_data:
                if not isinstance(item, dict):
                    continue
                vals = item.get("LFP")
                if vals is None:
                    pts.append(0)
                    continue
                arr_tl = np.asarray(vals)
                pts.append(int(arr_tl.size))
                dtypes_tl.add(str(arr_tl.dtype))
                if arr_tl.size > 0 and np.issubdtype(arr_tl.dtype, np.number):
                    nan_tl += int(np.isnan(arr_tl).sum())
            return {
                "kind": "timeline_series",
                "n_series": len(stage_data),
                "points_per_series": pts[:8],
                "dtypes": sorted(dtypes_tl),
                "nan_count": nan_tl,
            }

        return {
            "kind": "list",
            "n_items": len(stage_data),
            "item_types": sorted({type(x).__name__ for x in stage_data[:16]}),
        }

    shape_attr = getattr(stage_data, "shape", None)
    if isinstance(shape_attr, tuple):
        summary_nd: dict[str, Any] = {
            "kind": type(stage_data).__name__,
            "shape": [int(dim) for dim in shape_attr[:4]],
        }
        dtypes_attr = getattr(stage_data, "dtypes", None)
        dtype_attr = getattr(stage_data, "dtype", None)
        if dtypes_attr is not None and hasattr(dtypes_attr, "values"):
            summary_nd["dtypes"] = sorted(
                {str(dt) for dt in list(dtypes_attr.values)[:24]}
            )
            isna_fn = getattr(stage_data, "isna", None)
            if callable(isna_fn):
                try:
                    summary_nd["nan_count"] = int(isna_fn().sum().sum())
                except (AttributeError, TypeError, ValueError, RuntimeError):
                    pass
        elif dtype_attr is not None:
            summary_nd["dtype"] = str(dtype_attr)
            if isinstance(stage_data, np.ndarray) and np.issubdtype(
                stage_data.dtype, np.number
            ):
                summary_nd["nan_count"] = int(np.isnan(stage_data).sum())
                summary_nd["inf_count"] = int(np.isinf(stage_data).sum())
        return summary_nd

    if isinstance(stage_data, dict):
        if "visits" in stage_data and isinstance(stage_data["visits"], list):
            return {
                "kind": "impedance_summary",
                "n_visits": len(stage_data["visits"]),
                "n_longitudinal_rows": len(
                    stage_data.get("longitudinal_rows") or []
                ),
                "n_electrodes": len(stage_data.get("electrodes") or []),
            }
        sample_vals = list(stage_data.values())[:12]
        if sample_vals and all(
            isinstance(v, dict) and ("envelope" in v or "fooof" in v)
            for v in sample_vals
        ):
            env_lens: list[int] = []
            env_dtypes: set[str] = set()
            burst_total = 0
            nan_env = 0
            for v in stage_data.values():
                if not isinstance(v, dict):
                    continue
                burst_total += len(v.get("bursts") or [])
                env = v.get("envelope")
                if env is not None:
                    arr_e = np.asarray(env)
                    env_lens.append(int(arr_e.size))
                    env_dtypes.add(str(arr_e.dtype))
                    if arr_e.size > 0 and np.issubdtype(arr_e.dtype, np.number):
                        nan_env += int(np.isnan(arr_e).sum())
            return {
                "kind": "fooof_burst_map",
                "n_channels": len(stage_data),
                "envelope_samples_min": min(env_lens) if env_lens else 0,
                "envelope_samples_max": max(env_lens) if env_lens else 0,
                "dtypes": sorted(env_dtypes),
                "total_bursts": burst_total,
                "nan_count": nan_env,
            }
        return {
            "kind": "dict",
            "n_keys": len(stage_data),
            "value_types": sorted({type(v).__name__ for v in sample_vals}),
        }

    return {"kind": type(stage_data).__name__}


_ALLOWED_TOP_KEYS: frozenset[str] = frozenset(
    {
        "AbnormalEnd",
        "BatteryInformation",
        "BatteryReminder",
        "BrainSenseLfp",
        "BrainSenseSurvey",
        "BrainSenseTimeDomain",
        "CalibrationTests",
        "DeviceInformation",
        "DiagnosticData",
        "ExternalEvents",
        "Groups",
        "Impedance",
        "IndefiniteStreaming",
        "LfpMontageTimeDomain",
        "LFPTrendLogs",
        "LeadConfiguration",
        "MostRecentInSessionSignalCheck",
        "PatientEvents",
        "PatientInformation",
        "PreviousGroups",
        "ProgrammerSoftwareVersion",
        "SenseChannelTests",
    }
)

_CANONICAL_HEMISPHERES: dict[str, str] = {
    "LEFT": "LEFT",
    "L": "LEFT",
    "RIGHT": "RIGHT",
    "R": "RIGHT",
    "UNKNOWN": "UNKNOWN",
}
_CANONICAL_DBS_TARGETS: dict[str, str] = {
    "STN": "STN",
    "SUBTHALAMIC_NUCLEUS": "STN",
    "GPI": "GPI",
    "GLOBUS_PALLIDUS_INTERNUS": "GPI",
    "GLOBUS_PALLIDUS": "GPI",
    "VIM": "VIM",
    "VENTRAL_INTERMEDIATE_NUCLEUS": "VIM",
    "VL": "VL",
    "VO": "VO",
    "ANT": "ANT",
    "ANTERIOR_NUCLEUS_OF_THALAMUS": "ANT",
    "CM_PF": "CM_PF",
    "CMPF": "CMPF",
    "PSA": "PSA",
    "ZI": "ZI",
    "SCG": "SCG",
    "NACC": "NAcc",
    "ALIC": "ALIC",
    "PEDUNCULOPONTINE": "PEDUNCULOPONTINE",
    "PPN": "PEDUNCULOPONTINE",
    "OTHER": "OTHER",
    "UNKNOWN": "UNKNOWN",
}
_ALLOWED_STATUS_ENUMS: frozenset[str] = frozenset(
    {
        "OK",
        "NORMAL",
        "VALID",
        "INVALID",
        "INCOMPLETE",
        "NOT_MEASURED",
        "OUT_OF_RANGE",
        "HIGH",
        "LOW",
        "SHORT",
        "OPEN",
        "ON",
        "OFF",
        "ACTIVE",
        "INACTIVE",
        "ENABLED",
        "DISABLED",
        "SUSPENDED",
        "UNKNOWN",
    }
)
_ALLOWED_DEVICE_ENUMS: dict[str, str] = {
    "B35300": "B35300",
    "35300": "B35300",
    "PERCEPT_RC": "B35300",
    "B35200": "B35200",
    "35200": "B35200",
    "PERCEPT_PC": "B35200",
    "UNKNOWN": "UNKNOWN",
}
_CHANNEL_ENUM_PREFIXES: frozenset[str] = frozenset(
    {
        "SENSINGCHANNELDEF",
        "SENSINGCHANNELTESTS",
        "SENSECHANNELDEF",
        "SENSECHANNELTESTS",
        "CHANNELDEF",
        "ELECTRODEDEF",
    }
)
_CHANNEL_CONTACT_TOKENS: frozenset[str] = frozenset(
    {
        "ZERO",
        "ONE",
        "TWO",
        "THREE",
        "EIGHT",
        "NINE",
        "TEN",
        "ELEVEN",
        "0",
        "1",
        "2",
        "3",
        "8",
        "9",
        "10",
        "11",
        "1A",
        "1B",
        "1C",
        "2A",
        "2B",
        "2C",
        "9A",
        "9B",
        "9C",
        "10A",
        "10B",
        "10C",
        "ONEA",
        "ONEB",
        "ONEC",
        "TWOA",
        "TWOB",
        "TWOC",
        "NINEA",
        "NINEB",
        "NINEC",
        "TENA",
        "TENB",
        "TENC",
    }
)
_CHANNEL_MODIFIER_TOKENS: frozenset[str] = frozenset(
    {
        "A",
        "B",
        "C",
        "AND",
        "LEFT",
        "RIGHT",
        "RING",
        "SEGMENT",
    }
)
_ALL_CHANNEL_TOKENS: frozenset[str] = (
    _CHANNEL_CONTACT_TOKENS | _CHANNEL_MODIFIER_TOKENS
)


def _normalize_enum_tail(raw: Any) -> str:
    """Extract normalized uppercase suffix after optional Medtronic `.`."""
    if not isinstance(raw, str) or not raw.strip():
        return ""
    tail = raw.strip().rsplit(".", maxsplit=1)[-1].upper()
    return re.sub(r"[^A-Z0-9_-]+", "_", tail).strip("_")


def _clean_hemisphere_enum(raw: Any, default: str = "UNKNOWN") -> str:
    """Validate Medtronic hemisphere against strict allowlist."""
    tail = _normalize_enum_tail(raw)
    if not tail:
        return default if default in _CANONICAL_HEMISPHERES else "UNKNOWN"
    return _CANONICAL_HEMISPHERES.get(tail, "UNKNOWN")


def _clean_target_enum(raw: Any, default: str = "UNKNOWN") -> str:
    """Validate anatomical DBS target against strict Medtronic allowlist."""
    tail = _normalize_enum_tail(raw).replace("-", "_")
    if not tail:
        return _CANONICAL_DBS_TARGETS.get(default.upper(), "UNKNOWN")
    return _CANONICAL_DBS_TARGETS.get(tail, "UNKNOWN")


def _clean_status_enum(raw: Any, default: str = "UNKNOWN") -> str:
    """Validate therapy/sensing/impedance status against strict allowlist."""
    tail = _normalize_enum_tail(raw).replace("-", "_")
    if not tail:
        return default if default in _ALLOWED_STATUS_ENUMS else "UNKNOWN"
    return tail if tail in _ALLOWED_STATUS_ENUMS else "UNKNOWN"


def _clean_device_model_enum(raw: Any, default: str = "B35300") -> str:
    """Validate Medtronic neurostimulator model against strict allowlist."""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return _ALLOWED_DEVICE_ENUMS.get(default.upper(), "UNKNOWN")
    tail = _normalize_enum_tail(raw).replace("-", "_")
    if tail in _ALLOWED_DEVICE_ENUMS:
        return _ALLOWED_DEVICE_ENUMS[tail]
    if tail in ("PERCEPTRC", "LEAD_B35300", "INS_B35300"):
        return "B35300"
    if tail in ("PERCEPTPC", "LEAD_B35200", "INS_B35200"):
        return "B35200"
    return "UNKNOWN"


def _clean_percept_channel_enum(raw: Any, default: str = "UNKNOWN") -> str:
    """Validate strict Medtronic Percept sensing channel grammar."""
    if not isinstance(raw, str) or not raw.strip():
        return default if default == "UNKNOWN" else "UNKNOWN"
    sub_channels = [part.strip() for part in raw.strip().split(",")]
    if not sub_channels or len(sub_channels) > 8:
        return "UNKNOWN"

    cleaned_subs: list[str] = []
    for sub in sub_channels:
        if not sub:
            return "UNKNOWN"
        candidate = sub
        if "." in candidate:
            prefix, rest = candidate.split(".", maxsplit=1)
            if prefix.strip().upper() not in _CHANNEL_ENUM_PREFIXES:
                return "UNKNOWN"
            candidate = rest
        if re.search(r"[^A-Za-z0-9_\-\s]", candidate):
            return "UNKNOWN"
        tokens = [
            tok.upper()
            for tok in re.split(r"[-_\s]+", candidate.strip())
            if tok
        ]
        if len(tokens) < 2 or len(tokens) > 12:
            return "UNKNOWN"
        if not all(tok in _ALL_CHANNEL_TOKENS for tok in tokens):
            return "UNKNOWN"
        n_contacts = sum(1 for tok in tokens if tok in _CHANNEL_CONTACT_TOKENS)
        has_side_or_kind = any(
            tok in ("LEFT", "RIGHT", "RING", "SEGMENT") for tok in tokens
        )
        if n_contacts < 2 and not (n_contacts == 1 and has_side_or_kind):
            return "UNKNOWN"
        cleaned_subs.append("_".join(tokens))

    return ",".join(cleaned_subs)


def _rle_packet_sizes(raw_packets: Any) -> tuple[list[list[int]], int]:
    """Run-length compress integer packet sizes (`[[size, count], ...]`)."""
    if isinstance(raw_packets, str):
        parts = [p.strip() for p in raw_packets.split(",") if p.strip()]
        nums: list[int] = []
        for p in parts:
            try:
                p_f = float(p)
                if np.isfinite(p_f):
                    nums.append(int(p_f))
            except (ValueError, OverflowError):
                continue
    elif isinstance(raw_packets, (list, tuple)):
        nums = []
        for p in raw_packets:
            p_f_opt = finite_float_val(p)
            if p_f_opt is not None:
                nums.append(int(p_f_opt))
    else:
        return [], 0

    if not nums:
        return [], 0
    total_sum = int(sum(nums))
    rle: list[list[int]] = []
    for val in nums:
        if rle and rle[-1][0] == val:
            rle[-1][1] += 1
        else:
            rle.append([val, 1])
    return rle[:24], total_sum


def build_zero_phi_repro_skeleton(model: Any) -> dict[str, Any]:
    """Build a 100% Zero-PHI structural JSON skeleton for synthetic repro.

    Records only non-identifying schema topology, Medtronic hardware enums,
    exact sample counts, `NaN` counts, `GlobalPacketSizes` RLE & truncation
    offsets, `LFPTrendLogs` day/row counts, and `Impedance` contact counts.
    Never includes patient strings, dates/timestamps, filenames, or neural
    voltage/power values.
    """
    raw_json = getattr(model, "json_data", None) if model is not None else None
    if not isinstance(raw_json, dict) or not raw_json:
        return {"schema_version": 1, "available": False}

    top_keys = sorted(
        {
            ("LfpMontageTimeDomain" if k == "LFPMontageTimeDomain" else k)
            for k in raw_json
            if k in _ALLOWED_TOP_KEYS or k == "LFPMontageTimeDomain"
        }
    )

    dev_model = "B35300"
    dev_sec = raw_json.get("DeviceInformation")
    if isinstance(dev_sec, dict):
        fin_dev = dev_sec.get("Final") or dev_sec.get("Initial") or {}
        if isinstance(fin_dev, dict):
            dev_model = _clean_device_model_enum(
                fin_dev.get("NeurostimulatorModel"), default="B35300"
            )

    leads_out: list[dict[str, str]] = []
    for item in extract_lead_configuration_items(raw_json)[:4]:
        raw_model = item.get("Model")
        spec = resolve_lead_spec(str(raw_model or ""))
        if spec is not None:
            lead_model_enum = f"LEAD_{spec.code}"
        elif raw_model is None or not str(raw_model).strip():
            lead_model_enum = "LEAD_B33005"
        else:
            lead_model_enum = "UNKNOWN"
        leads_out.append(
            {
                "hemisphere": _clean_hemisphere_enum(
                    item.get("Hemisphere"), "UNKNOWN"
                ),
                "model": lead_model_enum,
                "target": _clean_target_enum(
                    item.get("Target") or item.get("LeadLocation"), "UNKNOWN"
                ),
            }
        )

    streams_out: list[dict[str, Any]] = []
    lfp_list = raw_json.get("BrainSenseLfp")
    paired_lfp_lens: list[int] = []
    if isinstance(lfp_list, list):
        for lfp_entry in lfp_list[:16]:
            if isinstance(lfp_entry, dict):
                ldata = lfp_entry.get("LfpData")
                paired_lfp_lens.append(
                    len(ldata) if isinstance(ldata, list) else 0
                )

    for sec_name in (
        "BrainSenseTimeDomain",
        "IndefiniteStreaming",
        "LfpMontageTimeDomain",
        "CalibrationTests",
        "MostRecentInSessionSignalCheck",
    ):
        sec_list = raw_json.get(sec_name)
        if not isinstance(sec_list, list) and sec_name == (
            "LfpMontageTimeDomain"
        ):
            sec_list = raw_json.get("LFPMontageTimeDomain")
        if not isinstance(sec_list, list):
            continue
        for idx, rec in enumerate(sec_list[:14]):
            if not isinstance(rec, dict):
                continue
            td = rec.get("TimeDomainData")
            if isinstance(td, np.ndarray):
                n_samp = int(td.size)
                n_nans = (
                    int(np.isnan(td).sum())
                    if n_samp > 0 and np.issubdtype(td.dtype, np.number)
                    else 0
                )
            elif isinstance(td, (list, tuple)):
                n_samp = len(td)
                try:
                    arr_td = np.asarray(td, dtype=float)
                    n_nans = int(np.isnan(arr_td).sum())
                except (TypeError, ValueError, OverflowError):
                    n_nans = sum(1 for x in td if finite_float_val(x) is None)
            else:
                n_samp = 0
                n_nans = 0
            fs_raw = rec.get("SampleRateInHz", 250.0)
            fs_f = finite_float_val(fs_raw)
            fs_hz = round(fs_f, 2) if (fs_f is not None and fs_f > 0) else 250.0
            rle_pkts, pkt_sum = _rle_packet_sizes(rec.get("GlobalPacketSizes"))
            diff_samp = (n_samp - pkt_sum) if pkt_sum > 0 else 0
            entry_desc: dict[str, Any] = {
                "section": sec_name,
                "idx": idx,
                "channel": _clean_percept_channel_enum(rec.get("Channel")),
                "fs_hz": fs_hz,
                "n_samples": n_samp,
                "n_nans": n_nans,
            }
            if rle_pkts:
                entry_desc["packet_rle"] = rle_pkts
                entry_desc["packet_diff"] = diff_samp
            if sec_name == "BrainSenseTimeDomain" and idx < len(
                paired_lfp_lens
            ):
                entry_desc["paired_2hz_len"] = paired_lfp_lens[idx]
            streams_out.append(entry_desc)
            if len(streams_out) >= 20:
                break
        if len(streams_out) >= 20:
            break

    trend_summary: dict[str, Any] = {"present": False}
    diag = raw_json.get("DiagnosticData")
    trend_logs = (
        diag.get("LFPTrendLogs")
        if isinstance(diag, dict)
        else raw_json.get("LFPTrendLogs")
    )
    if isinstance(trend_logs, dict) and trend_logs:
        hemis_present: list[str] = []
        day_counts: dict[str, int] = {}
        row_counts: dict[str, int] = {}
        for h_key, h_val in trend_logs.items():
            if not isinstance(h_val, dict):
                continue
            h_clean = _clean_hemisphere_enum(h_key, "UNKNOWN")
            if h_clean not in hemis_present:
                hemis_present.append(h_clean)
            day_counts[h_clean] = day_counts.get(h_clean, 0) + len(h_val)
            row_counts[h_clean] = row_counts.get(h_clean, 0) + sum(
                len(v) for v in h_val.values() if isinstance(v, list)
            )
        trend_summary = {
            "present": bool(hemis_present),
            "hemispheres": sorted(hemis_present),
            "days_per_hemi": day_counts,
            "rows_per_hemi": row_counts,
        }

    snap_events = (
        diag.get("LfpFrequencySnapshotEvents")
        if isinstance(diag, dict)
        else None
    )
    snap_count = len(snap_events) if isinstance(snap_events, list) else 0

    imp_out: list[dict[str, Any]] = []
    imp_raw = raw_json.get("Impedance")
    imp_list = (
        imp_raw
        if isinstance(imp_raw, list)
        else [imp_raw]
        if isinstance(imp_raw, dict)
        else []
    )
    lead_short_by_hemi: dict[str, int] = {}
    for l_it in extract_lead_configuration_items(raw_json):
        lh_u = str(l_it.get("Hemisphere") or "").upper()
        lh_k = (
            "LEFT" if "LEFT" in lh_u else ("RIGHT" if "RIGHT" in lh_u else "")
        )
        sp_z = resolve_lead_spec(str(l_it.get("Model") or ""))
        if lh_k and sp_z is not None:
            lead_short_by_hemi[lh_k] = int(sp_z.short_ohm_threshold)
    default_short_z = max(lead_short_by_hemi.values(), default=250)

    for v_idx, imp_entry in enumerate(imp_list[:6]):
        if not isinstance(imp_entry, dict):
            continue
        status_enum = _clean_status_enum(imp_entry.get("ImpedanceStatus"), "OK")
        mono_cnt = 0
        bi_cnt = 0
        n_short = 0
        n_high = 0
        for h_item in safe_dict_list(imp_entry.get("Hemisphere")):
            hi_u = str(h_item.get("Hemisphere") or "").upper()
            hi_k = (
                "LEFT"
                if "LEFT" in hi_u
                else ("RIGHT" if "RIGHT" in hi_u else "")
            )
            h_short_z = lead_short_by_hemi.get(hi_k, default_short_z)
            sess_imp = h_item.get("SessionImpedance") or {}
            if not isinstance(sess_imp, dict):
                continue
            m_list = sess_imp.get("Monopolar") or []
            b_list = sess_imp.get("Bipolar") or []
            mono_cnt += len(m_list) if isinstance(m_list, list) else 0
            bi_cnt += len(b_list) if isinstance(b_list, list) else 0
            for item_z in safe_dict_list(m_list):
                rv = item_z.get("ResultValue")
                rv_f = finite_float_val(rv)
                if rv_f is not None:
                    if rv_f < h_short_z:
                        n_short += 1
                    elif rv_f > 4000:
                        n_high += 1
                elif isinstance(rv, str) and ">" in rv:
                    n_high += 1
        imp_out.append(
            {
                "visit_idx": v_idx,
                "status_enum": status_enum,
                "monopolar_count": mono_cnt,
                "bipolar_count": bi_cnt,
                "n_short": n_short,
                "n_high": n_high,
            }
        )

    return {
        "schema_version": 1,
        "available": True,
        "top_level_keys": top_keys,
        "device_model": dev_model,
        "leads": leads_out,
        "streams": streams_out,
        "trend_logs": trend_summary,
        "snapshot_events_count": snap_count,
        "impedance_visits": imp_out,
    }


def _collect_runtime_environment() -> dict[str, Any]:
    """Collect OS, Python, and scientific package versions (zero hostnames)."""
    pkgs: dict[str, str] = {}
    for dist_name in (
        "numpy",
        "scipy",
        "pandas",
        "plotly",
        "streamlit",
        "streamlit-aggrid",
        "fooof",
        "PyWavelets",
    ):
        try:
            pkgs[dist_name] = importlib_metadata.version(dist_name)
        except importlib_metadata.PackageNotFoundError:
            pkgs[dist_name] = "not-installed"
    return {
        "python": platform.python_version(),
        "os": platform.system(),
        "arch": platform.machine(),
        "packages": pkgs,
    }


def _extract_sanitized_frames(
    exc: BaseException,
    sensitive_terms: tuple[str, ...] = (),
) -> list[dict[str, Any]]:
    """Extract stack frames without ever accessing `f_locals` or user paths."""
    tb_obj = exc.__traceback__
    if tb_obj is None:
        return []
    raw_frames = traceback.extract_tb(tb_obj, limit=25)
    sanitized: list[dict[str, Any]] = []
    for frame in raw_frames:
        norm_path = normalize_code_path(frame.filename)
        if norm_path.startswith("<EXTERNAL>/") and sensitive_terms:
            if "<REDACTED_PHI>" in scrub_zero_phi_text(
                norm_path, sensitive_terms=sensitive_terms, max_len=120
            ):
                norm_path = "<REDACTED_PATH>"
        fn_raw = str(frame.name or "")
        fn_clean = (
            scrub_zero_phi_text(
                fn_raw, sensitive_terms=sensitive_terms, max_len=80
            )
            if fn_raw and not (fn_raw.startswith("<") and fn_raw.endswith(">"))
            else (fn_raw or "<unknown>")
        )
        frame_entry: dict[str, Any] = {
            "file": norm_path,
            "line": int(frame.lineno or 0),
            "function": fn_clean,
        }
        if frame.line and norm_path.startswith(
            ("<APP_ROOT>/", "<DEPLOY_ROOT>/")
        ):
            frame_entry["code"] = scrub_zero_phi_text(
                frame.line, sensitive_terms=sensitive_terms, max_len=120
            )
        sanitized.append(frame_entry)
    return sanitized


def _detect_execution_mode() -> str:
    """Identify whether CommonSense is running from modular or bundled code."""
    here = os.path.abspath(__file__).replace("\\", "/")
    if "/deployment/dbs-json/" in here:
        return "deployment_bundle"
    main_mod = sys.modules.get("__main__")
    main_file = str(getattr(main_mod, "__file__", "") or "").replace("\\", "/")
    if "/deployment/dbs-json/" in main_file:
        return "deployment_bundle"
    return "modular"


def build_zero_phi_crash_report(
    exc: BaseException,
    panel: str,
    scope: str = "panel",
    model: Any = None,
    recorder: FlightRecorder | None = None,
    stage_data: Any = None,
    is_demo: bool = False,
) -> dict[str, Any]:
    """Construct a deterministic, 100% Zero-PHI diagnostic crash payload.

    Extracts stack frames without ever inspecting Python `f_locals`, normalizes
    all file paths relative to `<APP_ROOT>` / `<DEPLOY_ROOT>`, scrubs dynamic
    PHI tokens from exception messages and chained causes, and computes a
    deterministic `ERR-XXXXXX` SHA-256 issue fingerprint.

    Args:
        exc: Caught `BaseException` instance with attached traceback metadata.
        panel: Human-readable UI panel or pipeline stage name where `exc`
            occurred (scrubbed against `sensitive_terms`).
        scope: Failure containment level (e.g., `"panel"` or `"fatal"`).
        model: Optional active `DataModel` inspected to harvest dynamic
            `sensitive_terms` for redaction and to extract Zero-PHI structural
            dataset/reproduction skeletons.
        recorder: Optional `FlightRecorder` ring buffer recording anonymized UI
            and pipeline breadcrumbs prior to the exception.
        stage_data: Optional intermediate data structure summarized exclusively
            by container types, array shapes, `fs_hz`, and `NaN`/`Inf` counts.
        is_demo: Whether the active dataset originates from the bundled public
            demo session.

    Returns:
        JSON-serializable Zero-PHI crash report dictionary containing
        `report_id`, `schema`, `app_version`, `execution_mode`, `exception`,
        `environment`, `dataset_structure`, `stage_shapes`, `repro_skeleton`,
        `flight_recorder`, and `zero_phi_attestation=True`.
    """
    sensitive_terms = collect_sensitive_terms_from_model(model)
    frames = _extract_sanitized_frames(exc, sensitive_terms=sensitive_terms)
    exc_type = type(exc).__name__
    scrubbed_msg = scrub_zero_phi_text(
        str(exc), sensitive_terms=sensitive_terms, max_len=280
    )

    origin = (
        f"{frames[-1]['file']}:{frames[-1]['function']}:{frames[-1]['line']}"
        if frames
        else "<no_frame>"
    )
    fp_seed = f"{exc_type}|{origin}|{panel}"
    digest = hashlib.sha256(fp_seed.encode("utf-8")).hexdigest()
    report_id = f"ERR-{digest[:6].upper()}"
    ctx_id = secrets.token_hex(12)

    cause_block: dict[str, Any] | None = None
    chained = exc.__cause__ or exc.__context__
    if chained is not None and chained is not exc:
        cause_block = {
            "type": type(chained).__name__,
            "scrubbed_message": scrub_zero_phi_text(
                str(chained), sensitive_terms=sensitive_terms, max_len=200
            ),
            "frames": _extract_sanitized_frames(
                chained, sensitive_terms=sensitive_terms
            )[-8:],
        }

    if recorder is not None:
        recorder.record(
            "error.caught",
            f"{panel} -> {exc_type} ({report_id})",
            {"origin": origin, "scope": scope},
            sensitive_terms=sensitive_terms,
        )
        flight_data = recorder.export_state()
        if sensitive_terms:
            rescrubbed_crumbs: list[dict[str, Any]] = []
            for crumb in flight_data.get("breadcrumbs") or []:
                if not isinstance(crumb, dict):
                    continue
                c_copy = dict(crumb)
                c_copy["category"] = scrub_zero_phi_text(
                    str(c_copy.get("category") or ""),
                    sensitive_terms=sensitive_terms,
                    max_len=40,
                )
                c_copy["action"] = scrub_zero_phi_text(
                    str(c_copy.get("action") or ""),
                    sensitive_terms=sensitive_terms,
                    max_len=120,
                )
                if "meta" in c_copy:
                    c_copy["meta"] = _sanitize_meta_value(
                        c_copy["meta"], sensitive_terms=sensitive_terms
                    )
                rescrubbed_crumbs.append(c_copy)
            flight_data["breadcrumbs"] = rescrubbed_crumbs
            flight_data["step_data_trail"] = [
                {
                    "seq": c.get("seq"),
                    "rerun": c.get("rerun"),
                    "step": c.get("action"),
                    "shape": c.get("meta", {}),
                }
                for c in rescrubbed_crumbs
                if c.get("category") == "pipeline.step"
            ][-12:]
    else:
        flight_data = {"total_reruns": 0, "breadcrumbs": []}

    exc_payload: dict[str, Any] = {
        "type": exc_type,
        "scrubbed_message": scrubbed_msg,
        "origin": origin,
        "frames": frames,
    }
    if cause_block is not None:
        exc_payload["chained_cause"] = cause_block

    report_obj = _CrashReportDict(
        {
            "report_id": report_id,
            "redaction_context_id": ctx_id,
            "schema": DIAGNOSTIC_SCHEMA_VERSION,
            "app_version": APP_RELEASE_VERSION,
            "github_repo": BUG_REPORT_GITHUB_REPO,
            "execution_mode": _detect_execution_mode(),
            "scope": str(scope),
            "panel": scrub_zero_phi_text(
                panel, sensitive_terms=sensitive_terms, max_len=96
            ),
            "exception": exc_payload,
            "environment": _collect_runtime_environment(),
            "dataset_structure": summarize_dataset_structure(
                model, is_demo=is_demo
            ),
            "stage_shapes": summarize_stage_shapes(stage_data),
            "repro_skeleton": build_zero_phi_repro_skeleton(model),
            "flight_recorder": flight_data,
            "zero_phi_attestation": True,
        },
        redaction_ctx_id=ctx_id,
    )
    _register_report_redaction_context(report_obj, report_id, sensitive_terms)
    return report_obj


def format_github_issue_markdown(
    report: dict[str, Any],
    user_note: str = "",
    structured_context: Any = (),
    compact_json: bool = False,
) -> str:
    """Render a crash report into clean GitHub Issue Markdown."""
    rep_id = str(report.get("report_id", "ERR-UNKNOWN"))
    panel = str(report.get("panel", "Application"))
    exc_info = report.get("exception") or {}
    exc_type = str(exc_info.get("type", "Exception"))
    exc_msg = str(exc_info.get("scrubbed_message", ""))
    env_info = report.get("environment") or {}
    ds_info = report.get("dataset_structure") or {}
    shape_info = report.get("stage_shapes") or {}
    repro_skel = report.get("repro_skeleton") or {}
    flight = report.get("flight_recorder") or {}
    crumbs = flight.get("breadcrumbs") or []
    step_trail = flight.get("step_data_trail") or []

    def _dump_md_json(obj: Any) -> str:
        if compact_json:
            return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)
        return json.dumps(obj, indent=2, ensure_ascii=False)

    lines: list[str] = [
        f"## [{rep_id}] `{exc_type}` in **{panel}**",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| **Reference ID** | `{rep_id}` |",
        f"| **Panel / Scope** | `{panel}` (`{report.get('scope', 'panel')}`) |",
        f"| **App Version / Mode** | `v{report.get('app_version', '0.2.0')}` "
        f"(`{report.get('execution_mode', 'unknown')}`) |",
        f"| **OS / Python** | `{env_info.get('os', '?')} "
        f"{env_info.get('arch', '')}` · "
        f"Python `{env_info.get('python', '?')}` |",
        "| **Zero-PHI Scrubbed** | "
        f"`{report.get('zero_phi_attestation', True)}` |",
        "",
    ]

    clean_tags = normalize_structured_error_tags(
        structured_context
        if structured_context
        else report.get("structured_context")
    )
    if clean_tags:
        lines.append("### Structured Reproduction Context (Zero-PHI)")
        lines.extend(f"- `{tag}`" for tag in clean_tags)
        lines.append("")

    clean_note = scrub_report_user_note(report, user_note, max_len=240)
    if clean_note:
        lines.extend(
            [
                "### Reporter Context Note (Scrubbed)",
                f"> {clean_note}",
                "",
            ]
        )

    lines.extend(
        [
            "### Sanitized Exception",
            f"- **Type:** `{exc_type}`",
            f"- **Message:** `{exc_msg or '<empty>'}`",
            f"- **Origin:** `{exc_info.get('origin', '<unknown>')}`",
            "",
            "<details open>",
            "<summary><strong>Sanitized Call Stack</strong></summary>",
            "",
            "```text",
        ]
    )
    for frm in exc_info.get("frames") or []:
        code_sfx = f"  ->  {frm['code']}" if frm.get("code") else ""
        lines.append(
            f"{frm.get('file')}:{frm.get('line')} in "
            f"{frm.get('function')}(){code_sfx}"
        )
    lines.extend(["```", "</details>", ""])

    lines.extend(
        [
            "<details open>",
            "<summary><strong>Flight-Recorder Breadcrumbs "
            f"(Reruns: {flight.get('total_reruns', 0)}, "
            f"Events: {len(crumbs)})</strong></summary>",
            "",
            "```json",
            _dump_md_json(crumbs),
            "```",
            "</details>",
            "",
            "<details>",
            "<summary><strong>Dataset Structure & Stage Data-Shape Contract "
            "(Zero Signal Values)</strong></summary>",
            "",
            "```json",
            _dump_md_json(
                {
                    "dataset_structure": ds_info,
                    "stage_shapes": shape_info,
                    "step_data_trail": step_trail,
                    "packages": env_info.get("packages", {}),
                }
            ),
            "```",
            "</details>",
            "",
            "<details>",
            "<summary><strong>Zero-PHI Synthetic Reproducer Skeleton "
            "(<code>tools/reproduce_from_issue.py</code>)</strong></summary>",
            "",
            "```json",
            _dump_md_json(repro_skel),
            "```",
            "</details>",
        ]
    )
    return "\n".join(lines)


def build_mailto_fallback_url(
    report: dict[str, Any],
    contact_email: str = BUG_REPORT_CONTACT_EMAIL,
    user_note: str = "",
    structured_context: Any = (),
) -> str:
    """Build a compact `<1800`-char `mailto:` link safe for all OS mail apps."""
    rep_id = str(report.get("report_id", "ERR-UNKNOWN"))
    panel = str(report.get("panel", "Application"))
    exc_info = report.get("exception") or {}
    exc_type = str(exc_info.get("type", "Exception"))
    exc_msg = str(exc_info.get("scrubbed_message", ""))
    origin = str(exc_info.get("origin", "<unknown>"))
    env_info = report.get("environment") or {}
    flight = report.get("flight_recorder") or {}
    crumbs = (flight.get("breadcrumbs") or [])[-6:]
    crumb_lines = [
        f"  #{c.get('seq')} [r{c.get('rerun')} +{c.get('t_rel_s')}s] "
        f"{c.get('category')}: {c.get('action')}"
        for c in crumbs
    ]
    clean_tags = normalize_structured_error_tags(
        structured_context
        if structured_context
        else report.get("structured_context")
    )
    clean_note = scrub_report_user_note(report, user_note, max_len=160)

    subject = f"[CommonSense Bug {rep_id}] {panel} ({exc_type})"
    body_lines = [
        f"CommonSense Anonymous Bug Report ({rep_id})",
        "Zero-PHI Verified: No patient names, IDs, dates, or waveforms.",
        "",
        f"Panel: {panel} ({report.get('scope', 'panel')})",
        f"Version: v{report.get('app_version', '0.2.0')} "
        f"({report.get('execution_mode', 'unknown')})",
        f"OS / Python: {env_info.get('os', '?')} {env_info.get('arch', '')} / "
        f"{env_info.get('python', '?')}",
        f"Exception: {exc_type}: {exc_msg}",
        f"Origin: {origin}",
    ]
    if clean_tags:
        body_lines.append(f"Context: {', '.join(clean_tags)}")
    if clean_note:
        body_lines.append(f"Note: {clean_note}")
    if crumb_lines:
        body_lines.append("")
        body_lines.append("Recent Flight-Recorder Trail:")
        body_lines.extend(crumb_lines)
    body_lines.extend(
        [
            "",
            "(Optional: attach the downloaded CommonSense_Diagnostic_"
            f"{rep_id}.json file for full DSP shape diagnostics.)",
        ]
    )
    body = "\n".join(body_lines)[:1350]
    return f"mailto:{contact_email}?subject={quote(subject)}&body={quote(body)}"


def send_bug_report_webhook(
    report: dict[str, Any],
    webhook_url: str | None = None,
    user_note: str = "",
    timeout_sec: float = BUG_REPORT_TIMEOUT_SEC,
    structured_context: Any = (),
) -> WebhookSendResult:
    """POST a Zero-PHI crash report over TLS `https://` to the webhook relay."""
    target_url = (
        webhook_url.strip()
        if isinstance(webhook_url, str) and webhook_url.strip()
        else resolve_bug_report_webhook_url()
    )
    if not target_url:
        return WebhookSendResult(
            ok=False,
            status_code=0,
            message=(
                "Direct 1-click webhook URL is not configured yet. Please use "
                "the Email or Download (.json) option right beside this button."
            ),
        )

    parsed = urlsplit(target_url)
    if parsed.scheme != "https" or not parsed.hostname:
        return WebhookSendResult(
            ok=False,
            status_code=0,
            message="Webhook URL must use encrypted https:// transport.",
        )

    resolved_ctx_id = getattr(report, "_redaction_ctx_id", "") or (
        str(report.get("redaction_context_id") or "")
        if isinstance(report, Mapping)
        else ""
    )
    clean_tags = normalize_structured_error_tags(
        structured_context
        if structured_context
        else report.get("structured_context")
    )
    clean_note = scrub_report_user_note(report, user_note, max_len=240)
    envelope_keys = (
        "report_id",
        "schema",
        "app_version",
        "github_repo",
        "execution_mode",
        "scope",
        "panel",
        "exception",
        "environment",
        "zero_phi_attestation",
    )
    payload_dict: dict[str, Any] = {
        k: report[k] for k in envelope_keys if k in report
    }
    if clean_tags:
        payload_dict["structured_context"] = clean_tags
    if clean_note:
        payload_dict["reporter_note"] = clean_note
    payload_dict["markdown_body"] = format_github_issue_markdown(
        report,
        user_note=clean_note,
        structured_context=clean_tags,
    )

    body_bytes = json.dumps(
        payload_dict, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    if len(body_bytes) > _DIAG_WEBHOOK_COMPACT_TARGET_BYTES:
        payload_dict["markdown_body"] = format_github_issue_markdown(
            report,
            user_note=clean_note,
            structured_context=clean_tags,
            compact_json=True,
        )
        body_bytes = json.dumps(
            payload_dict, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")

    if len(body_bytes) > _DIAG_WEBHOOK_COMPACT_TARGET_BYTES:
        slim_dict = dict(report)
        slim_dict.pop("redaction_context_id", None)
        trimmed_flight = dict(slim_dict.get("flight_recorder") or {})
        raw_crumbs = list(trimmed_flight.get("breadcrumbs") or [])[-12:]
        slim_crumbs: list[dict[str, Any]] = []
        for cr in raw_crumbs:
            if isinstance(cr, Mapping):
                cr_copy = dict(cr)
                if "action" in cr_copy:
                    cr_copy["action"] = str(cr_copy["action"])[:160]
                slim_crumbs.append(cr_copy)
        trimmed_flight["breadcrumbs"] = slim_crumbs
        trimmed_flight["step_data_trail"] = list(
            trimmed_flight.get("step_data_trail") or []
        )[-8:]
        slim_dict["flight_recorder"] = trimmed_flight
        raw_skel = slim_dict.get("repro_skeleton")
        if isinstance(raw_skel, Mapping):
            slim_skel = dict(raw_skel)
            raw_streams = list(slim_skel.get("streams") or [])
            slim_streams: list[dict[str, Any]] = []
            for st_item in raw_streams[:16]:
                if isinstance(st_item, Mapping):
                    st_copy = dict(st_item)
                    if isinstance(st_copy.get("packet_rle"), list):
                        st_copy["packet_rle"] = st_copy["packet_rle"][:6]
                    slim_streams.append(st_copy)
            slim_skel["streams"] = slim_streams
            slim_dict["repro_skeleton"] = slim_skel
        trimmed_report = _CrashReportDict(
            slim_dict,
            redaction_ctx_id=resolved_ctx_id,
        )
        payload_dict["markdown_body"] = format_github_issue_markdown(
            trimmed_report,
            user_note=clean_note,
            structured_context=clean_tags,
            compact_json=True,
        )
        body_bytes = json.dumps(
            payload_dict, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")

    if len(body_bytes) > _DIAG_MAX_PAYLOAD_BYTES:
        size_kb = max(257, int(round(len(body_bytes) / 1024.0)))
        return WebhookSendResult(
            ok=False,
            status_code=413,
            message=(
                "1-Click bug report was not sent because the diagnostic "
                f"content ({size_kb} KB) exceeds the 256 KB limit. Please "
                "use 'Report via Email App' or 'Download Diagnostic (.json)' "
                "and email the file instead."
            ),
        )

    ssl_ctx = ssl.create_default_context()
    method = "POST"
    cur_url = target_url
    req_body: bytes | None = body_bytes

    try:
        for _ in range(_DIAG_MAX_REDIRECTS + 1):
            hop = urlsplit(cur_url)
            if hop.scheme != "https" or not hop.hostname:
                return WebhookSendResult(
                    ok=False,
                    status_code=0,
                    message="Blocked non-HTTPS redirect from webhook endpoint.",
                )
            port = hop.port or 443
            path_and_query = hop.path or "/"
            if hop.query:
                path_and_query = f"{path_and_query}?{hop.query}"

            headers = {
                "Accept": "application/json",
                "User-Agent": f"CommonSense-Diagnostics/{APP_RELEASE_VERSION}",
            }
            if req_body is not None:
                headers["Content-Type"] = "application/json; charset=utf-8"
                headers["Content-Length"] = str(len(req_body))

            conn = http.client.HTTPSConnection(
                hop.hostname,
                port=port,
                timeout=float(timeout_sec),
                context=ssl_ctx,
            )
            try:
                conn.request(
                    method, path_and_query, body=req_body, headers=headers
                )
                resp = conn.getresponse()
                status = int(resp.status)
                location = resp.getheader("Location")
                raw_resp = resp.read(_DIAG_MAX_RESPONSE_BYTES)
            finally:
                conn.close()

            # Google Apps Script executes `doPost(e)` on POST and responds with
            # `302 Found` pointing to `https://script.googleusercontent.com/...`
            # where the JSON result is fetched via GET.
            if status in (301, 302, 303, 307, 308) and location:
                cur_url = location.strip()
                if status in (301, 302, 303):
                    method = "GET"
                    req_body = None
                continue

            if 200 <= status < 300:
                issue_ref = ""
                dedup = False
                try:
                    resp_json = json.loads(
                        raw_resp.decode("utf-8", errors="replace")
                    )
                    if isinstance(resp_json, dict):
                        if resp_json.get("ok") is False:
                            err_detail = scrub_zero_phi_text(
                                str(
                                    resp_json.get("error")
                                    or "Relay rejected diagnostic report."
                                ),
                                max_len=240,
                            )
                            low_err = err_detail.lower()
                            if (
                                ("exceeds" in low_err and "limit" in low_err)
                                or "too large" in low_err
                            ) and "email" not in low_err:
                                err_detail = (
                                    "1-Click bug report was not sent because "
                                    "the diagnostic payload exceeds the relay "
                                    "size limit. Please use 'Report via Email "
                                    "App' or 'Download Diagnostic (.json)' and "
                                    "email the file instead."
                                )
                            return WebhookSendResult(
                                ok=False,
                                status_code=status,
                                message=err_detail,
                            )
                        num = resp_json.get("issue_number")
                        if num:
                            issue_ref = f"#{num}"
                        dedup = bool(resp_json.get("deduplicated", False))
                except ValueError:
                    pass
                ref_id = str(report.get("report_id", "ERR"))
                ref_sfx = f" · GitHub Issue {issue_ref}" if issue_ref else ""
                return WebhookSendResult(
                    ok=True,
                    status_code=status,
                    message=(
                        f"Anonymous report `{ref_id}` sent to developer"
                        f"{ref_sfx}. Thank you — we will review it for the "
                        "next update."
                    ),
                    issue_reference=issue_ref,
                    deduplicated=dedup,
                )

            if status == 413:
                return WebhookSendResult(
                    ok=False,
                    status_code=status,
                    message=(
                        "1-Click bug report was not sent because the "
                        "diagnostic payload exceeds the relay size limit. "
                        "Please use 'Report via Email App' or 'Download "
                        "Diagnostic (.json)' and email the file instead."
                    ),
                )
            return WebhookSendResult(
                ok=False,
                status_code=status,
                message=(
                    f"Webhook endpoint returned HTTP {status}. Please use the "
                    "Email or Download (.json) fallback."
                ),
            )

        return WebhookSendResult(
            ok=False,
            status_code=302,
            message=(
                "Webhook exceeded redirect limit. Please use the Email or "
                "Download (.json) fallback."
            ),
        )
    except (
        OSError,
        ssl.SSLError,
        http.client.HTTPException,
        TimeoutError,
        ValueError,
    ):
        return WebhookSendResult(
            ok=False,
            status_code=0,
            message=(
                "Workstation appears offline or firewall-restricted. Please "
                "use the Email App or Download (.json) option beside this "
                "button."
            ),
        )
