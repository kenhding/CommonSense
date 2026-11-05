"""Core infrastructure and domain services package (`core/`).

Houses:
  - `core.config`: Tunable DSP constants, lead catalog, and band presets
  - `core.asset_loader`: Mtime-cached static CSS/JS/SVG/HTML template loader
  - `core.session_store`: Typed `SessionStateStore` & zero-copy float64 buffers
  - `core.report_exporter`: Snapshot JSON, EMR Note, and HTML Report exporter
"""

import sys as _sys

from core import asset_loader, config, diagnostics, session_store
from core.asset_loader import (
    load_asset_text,
    load_css_style_block,
    load_html_fragments,
    load_js_script_block,
    render_error_boundary_card_html,
    render_html_template,
    render_loading_banner_html,
    resolve_asset_path,
)
from core.config import (
    APP_RELEASE_VERSION,
    BIOMARKER_BAND_LABELS,
    BIOMARKER_BAND_SPECS,
    BUG_REPORT_CONTACT_EMAIL,
    BUG_REPORT_GITHUB_REPO,
    BUG_REPORT_WEBHOOK_URL,
    DBS_TARGET_LABELS,
    MEDTRONIC_LEAD_SPECS,
    BiomarkerBandSpec,
    MedtronicLeadSpec,
    classify_oscillation_band,
    format_dbs_diagnosis,
    format_dbs_target,
    infer_default_band_code,
    resolve_biomarker_band_spec,
    resolve_bug_report_webhook_url,
    resolve_lead_spec,
)
from core.diagnostics import (
    DIAGNOSTIC_SCHEMA_VERSION,
    FlightRecorder,
    KEY_FLIGHT_RECORDER,
    KEY_SENT_BUG_REPORTS,
    SAFE_ERROR_CONTEXT_TAGS,
    WebhookSendResult,
    build_mailto_fallback_url,
    build_zero_phi_crash_report,
    collect_sensitive_terms_from_model,
    format_github_issue_markdown,
    get_report_sensitive_terms,
    has_active_streamlit_script_ctx,
    is_passthrough_control_exception,
    normalize_code_path,
    normalize_structured_error_tags,
    scrub_report_user_note,
    scrub_zero_phi_text,
    send_bug_report_webhook,
    summarize_dataset_structure,
    summarize_stage_shapes,
)
from core.session_store import (
    KEY_DEFAULT_BAND_CODE,
    PatsWidgetConfig,
    SessionStateStore,
    StimArtifactWidgetConfig,
    as_readonly_float64_array,
    clone_timedomain_records_shallow,
    compact_json_timedomain_buffers,
)

# Register backward-compatible module aliases for external callers.
_sys.modules.setdefault("config", config)
_sys.modules.setdefault("asset_loader", asset_loader)
_sys.modules.setdefault("session_store", session_store)

__all__ = [
    "APP_RELEASE_VERSION",
    "BIOMARKER_BAND_LABELS",
    "BIOMARKER_BAND_SPECS",
    "BUG_REPORT_CONTACT_EMAIL",
    "BUG_REPORT_GITHUB_REPO",
    "BUG_REPORT_WEBHOOK_URL",
    "BiomarkerBandSpec",
    "DBS_TARGET_LABELS",
    "DIAGNOSTIC_SCHEMA_VERSION",
    "FlightRecorder",
    "KEY_DEFAULT_BAND_CODE",
    "KEY_FLIGHT_RECORDER",
    "KEY_SENT_BUG_REPORTS",
    "MEDTRONIC_LEAD_SPECS",
    "MedtronicLeadSpec",
    "PatsWidgetConfig",
    "SAFE_ERROR_CONTEXT_TAGS",
    "SessionStateStore",
    "StimArtifactWidgetConfig",
    "WebhookSendResult",
    "as_readonly_float64_array",
    "asset_loader",
    "build_mailto_fallback_url",
    "build_zero_phi_crash_report",
    "classify_oscillation_band",
    "clone_timedomain_records_shallow",
    "collect_sensitive_terms_from_model",
    "compact_json_timedomain_buffers",
    "config",
    "diagnostics",
    "format_dbs_diagnosis",
    "format_dbs_target",
    "format_github_issue_markdown",
    "get_report_sensitive_terms",
    "has_active_streamlit_script_ctx",
    "infer_default_band_code",
    "is_passthrough_control_exception",
    "load_asset_text",
    "load_css_style_block",
    "load_html_fragments",
    "load_js_script_block",
    "normalize_code_path",
    "normalize_structured_error_tags",
    "render_error_boundary_card_html",
    "render_html_template",
    "render_loading_banner_html",
    "resolve_asset_path",
    "resolve_biomarker_band_spec",
    "resolve_bug_report_webhook_url",
    "resolve_lead_spec",
    "scrub_report_user_note",
    "scrub_zero_phi_text",
    "send_bug_report_webhook",
    "session_store",
    "summarize_dataset_structure",
    "summarize_stage_shapes",
]
