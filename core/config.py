"""Global configuration, hardware catalog, and biomarker band presets.

Defines tunable runtime thresholds, the canonical Medtronic Percept PC (B35200)
and Percept RC (B35300) DBS lead catalog (B33005, B33015, 3389, 3387, 3391) per
Medtronic Technical Whitepaper UC202012929dEN (FY25, pp. 2, 16, 33, 36), and
general-purpose neurophysiological frequency band specifications.
"""

import os
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

# Minimum time gap (in hours) between two consecutive LFP data points treated
# as a recording session boundary.
GAP_THRESHOLD_HOURS: float = 4.0

# Canonical interactive Plotly toolbar configuration across all clinical charts.
PLOTLY_CONFIG: dict[str, Any] = {
    "scrollZoom": True,
    "displaylogo": False,
    "modeBarButtonsToRemove": ["lasso2d"],
}


@dataclass(slots=True, frozen=True)
class MedtronicLeadSpec:
    """Physical geometry and compatibility metadata for a Medtronic DBS lead."""

    code: str
    display_name: str
    mcr_label: str
    is_directional: bool
    n_contacts: int
    contact_length_mm: float
    edge_spacing_mm: float
    center_pitch_mm: float
    active_span_mm: float
    diameter_mm: float
    spacing_badge: str
    percept_rc_compatible: bool = True
    short_ohm_threshold: int = 250
    indication_note: str = ""


@dataclass(slots=True, frozen=True)
class BiomarkerBandSpec:
    """General-purpose neurophysiological oscillatory frequency band preset."""

    code: str
    label: str
    short_label: str
    f_low: float
    f_high: float
    default_fooof_max_hz: float
    min_cycles: float = 2.0
    prolonged_cycles: float = 8.0


MEDTRONIC_LEAD_SPECS: dict[str, MedtronicLeadSpec] = {
    "B33005": MedtronicLeadSpec(
        code="B33005",
        display_name="SenSight™ B33005",
        mcr_label="SenSight B33005 (1-3-3-1, 0.5mm spacing)",
        is_directional=True,
        n_contacts=8,
        contact_length_mm=1.5,
        edge_spacing_mm=0.5,
        center_pitch_mm=2.0,
        active_span_mm=7.5,
        diameter_mm=1.36,
        spacing_badge="0.5 mm",
        percept_rc_compatible=True,
        short_ohm_threshold=350,
    ),
    "B33015": MedtronicLeadSpec(
        code="B33015",
        display_name="SenSight™ B33015",
        mcr_label="SenSight B33015 (1-3-3-1, 1.5mm spacing)",
        is_directional=True,
        n_contacts=8,
        contact_length_mm=1.5,
        edge_spacing_mm=1.5,
        center_pitch_mm=3.0,
        active_span_mm=10.5,
        diameter_mm=1.36,
        spacing_badge="1.5 mm",
        percept_rc_compatible=True,
        short_ohm_threshold=350,
    ),
    "3389": MedtronicLeadSpec(
        code="3389",
        display_name="Lead 3389",
        mcr_label="Lead 3389 (4-Ring, 0.5mm spacing)",
        is_directional=False,
        n_contacts=4,
        contact_length_mm=1.5,
        edge_spacing_mm=0.5,
        center_pitch_mm=2.0,
        active_span_mm=7.5,
        diameter_mm=1.27,
        spacing_badge="0.5 mm",
        percept_rc_compatible=True,
        short_ohm_threshold=250,
    ),
    "3387": MedtronicLeadSpec(
        code="3387",
        display_name="Lead 3387",
        mcr_label="Lead 3387 (4-Ring, 1.5mm spacing)",
        is_directional=False,
        n_contacts=4,
        contact_length_mm=1.5,
        edge_spacing_mm=1.5,
        center_pitch_mm=3.0,
        active_span_mm=10.5,
        diameter_mm=1.27,
        spacing_badge="1.5 mm",
        percept_rc_compatible=True,
        short_ohm_threshold=250,
    ),
    "3391": MedtronicLeadSpec(
        code="3391",
        display_name="Lead 3391",
        mcr_label=(
            "Lead 3391 (4-Ring, 3.0mm contacts, 4.0mm spacing, 24.0mm span)"
        ),
        is_directional=False,
        n_contacts=4,
        contact_length_mm=3.0,
        edge_spacing_mm=4.0,
        center_pitch_mm=7.0,
        active_span_mm=24.0,
        diameter_mm=1.27,
        spacing_badge="4.0 mm (3.0 mm ring, 24.0 mm span)",
        percept_rc_compatible=False,
        short_ohm_threshold=250,
        indication_note=(
            "Medtronic Model 3391 (Reclaim™ DBS System; 28 cm / 33 cm lengths "
            "not stored in JSON) is indicated for OCD (AIC/ALIC) with "
            "Percept™ PC (B35200) + A610 v5.0+, and is not indicated for "
            "Percept™ RC (B35300)."
        ),
    ),
}

BIOMARKER_BAND_SPECS: dict[str, BiomarkerBandSpec] = {
    "beta_13_30": BiomarkerBandSpec(
        code="beta_13_30",
        label="Beta (13–30 Hz)",
        short_label="Beta",
        f_low=13.0,
        f_high=30.0,
        default_fooof_max_hz=40.0,
    ),
    "beta_13_35": BiomarkerBandSpec(
        code="beta_13_35",
        label="Extended Beta (13–35 Hz)",
        short_label="Extended Beta",
        f_low=13.0,
        f_high=35.0,
        default_fooof_max_hz=45.0,
    ),
    "theta_alpha_4_12": BiomarkerBandSpec(
        code="theta_alpha_4_12",
        label="Theta–Alpha (4–12 Hz)",
        short_label="Theta–Alpha",
        f_low=4.0,
        f_high=12.0,
        default_fooof_max_hz=40.0,
    ),
    "theta_4_8": BiomarkerBandSpec(
        code="theta_4_8",
        label="Theta (4–8 Hz)",
        short_label="Theta",
        f_low=4.0,
        f_high=8.0,
        default_fooof_max_hz=40.0,
    ),
    "gamma_60_90": BiomarkerBandSpec(
        code="gamma_60_90",
        label="Finely-Tuned Gamma (60–90 Hz)",
        short_label="Gamma",
        f_low=60.0,
        f_high=90.0,
        default_fooof_max_hz=95.0,
    ),
    "custom": BiomarkerBandSpec(
        code="custom",
        label="Custom Band (Hz)",
        short_label="Custom",
        f_low=13.0,
        f_high=30.0,
        default_fooof_max_hz=45.0,
    ),
}

BIOMARKER_BAND_LABELS: tuple[str, ...] = tuple(
    spec.label for spec in BIOMARKER_BAND_SPECS.values()
)

DBS_TARGET_LABELS: dict[str, str] = {
    "STN": "STN",
    "GPI": "GPi",
    "VIM": "VIM",
    "ANT": "ANT",
    "CMPF": "CM-Pf",
    "CM_PF": "CM-Pf",
    "CM-PF": "CM-Pf",
    "AIC": "ALIC (AIC)",
    "ALIC": "ALIC",
    "VCVS": "VC/VS",
    "VC_VS": "VC/VS",
    "VC/VS": "VC/VS",
    "BNST": "BNST",
    "NAC": "NAc",
    "NACC": "NAc",
    "PSA": "PSA",
    "ZI": "ZI",
    "PPN": "PPN",
    "SCC": "SCC (Cg25)",
    "CG25": "SCC (Cg25)",
}


def resolve_lead_spec(raw_model: str | None) -> MedtronicLeadSpec | None:
    """Resolve a Medtronic JSON lead model string to its `MedtronicLeadSpec`."""
    if not raw_model:
        return None
    token = str(raw_model).strip().rsplit(".", maxsplit=1)[-1].upper()
    if not token or token in ("UNKNOWN", "UNDEFINED", "NONE", "NULL", "N/A"):
        return None
    for code in ("B33005", "B33015", "3391", "3389", "3387"):
        if code in token:
            return MEDTRONIC_LEAD_SPECS[code]
    return None


def format_dbs_target(raw_target: str | None) -> str:
    """Format a Medtronic `LeadLocationDef.*` string into clinical notation."""
    if not raw_target:
        return ""
    cleaned = str(raw_target).strip().rsplit(".", maxsplit=1)[-1].strip()
    if cleaned.lower() in ("", "unknown", "undefined", "none", "null", "n/a"):
        return ""
    key = cleaned.upper()
    return DBS_TARGET_LABELS.get(key, cleaned)


def format_dbs_diagnosis(raw_diag: str | None) -> str:
    """Format a Medtronic `DiagnosisDef.*` string into clinical notation."""
    if not raw_diag:
        return ""
    cleaned = str(raw_diag).strip().rsplit(".", maxsplit=1)[-1].strip()
    if cleaned.lower() in ("", "unknown", "undefined", "none", "null", "n/a"):
        return ""
    norm = cleaned.lower().replace("_", "").replace("-", "").replace(" ", "")
    diag_map = {
        "parkinsonsdisease": "Parkinson's Disease",
        "parkinsondisease": "Parkinson's Disease",
        "parkinsons": "Parkinson's Disease",
        "essentialtremor": "Essential Tremor",
        "tremor": "Essential Tremor",
        "dystonia": "Dystonia",
        "primarydystonia": "Primary Dystonia",
        "epilepsy": "Epilepsy",
        "obsessivecompulsivedisorder": "OCD",
        "ocd": "OCD",
    }
    if norm in diag_map:
        return diag_map[norm]
    spaced = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", cleaned)
    return spaced.replace("_", " ").strip()


def classify_oscillation_band(freq_hz: float, short: bool = False) -> str:
    """Classify an oscillation frequency (Hz) into its canonical band label."""
    freq = float(freq_hz)
    if freq < 4.0:
        return "Delta" if short else "Delta (<4 Hz)"
    if freq < 8.0:
        return "Theta" if short else "Theta (4–8 Hz)"
    if freq < 13.0:
        return "Alpha" if short else "Alpha (8–13 Hz)"
    if freq < 20.0:
        return "Low-Beta" if short else "Low-Beta (13–20 Hz)"
    if freq <= 35.0:
        return "High-Beta" if short else "High-Beta (20–35 Hz)"
    return "Gamma" if short else "Gamma (>35 Hz)"


def resolve_biomarker_band_spec(
    code_or_label: str | None,
) -> BiomarkerBandSpec:
    """Resolve a preset code or UI label to its `BiomarkerBandSpec`."""
    if not code_or_label:
        return BIOMARKER_BAND_SPECS["beta_13_30"]
    raw = str(code_or_label).strip()
    if raw in BIOMARKER_BAND_SPECS:
        return BIOMARKER_BAND_SPECS[raw]
    for spec in BIOMARKER_BAND_SPECS.values():
        if raw.lower() in (spec.label.lower(), spec.short_label.lower()):
            return spec
    if "13–35" in raw or "13-35" in raw:
        return BIOMARKER_BAND_SPECS["beta_13_35"]
    if "4–12" in raw or "4-12" in raw:
        return BIOMARKER_BAND_SPECS["theta_alpha_4_12"]
    if "4–8" in raw or "4-8" in raw:
        return BIOMARKER_BAND_SPECS["theta_4_8"]
    if "60–90" in raw or "60-90" in raw or "gamma" in raw.lower():
        return BIOMARKER_BAND_SPECS["gamma_60_90"]
    if "custom" in raw.lower():
        return BIOMARKER_BAND_SPECS["custom"]
    return BIOMARKER_BAND_SPECS["beta_13_30"]


def infer_default_band_code(raw_json: dict[str, Any] | None) -> str:
    """Infer the default frequency band preset code from JSON metadata.

    Inspects `PatientInformation` diagnosis and `LeadConfiguration` lead model /
    anatomical target so non-beta clinical recordings automatically default to
    `theta_alpha_4_12` or `theta_4_8` without exposing disease labels in UI
    controls, while preserving `beta_13_30` as the standard default.
    """
    if not isinstance(raw_json, dict) or not raw_json:
        return "beta_13_30"

    pat_info = raw_json.get("PatientInformation")
    diag_raw = ""
    if isinstance(pat_info, dict):
        fin_pat = pat_info.get("Final") or pat_info.get("Initial") or pat_info
        if isinstance(fin_pat, dict):
            diag_raw = str(fin_pat.get("Diagnosis") or "")
    diag_fmt = format_dbs_diagnosis(diag_raw).lower()

    lead_cfg = raw_json.get("LeadConfiguration")
    lead_items: list[Any] = []
    if isinstance(lead_cfg, dict):
        lead_items = lead_cfg.get("Final") or lead_cfg.get("Initial") or []
    elif isinstance(lead_cfg, list):
        lead_items = lead_cfg

    has_3391 = False
    targets: set[str] = set()
    for item in lead_items or []:
        if not isinstance(item, dict):
            continue
        spec = resolve_lead_spec(str(item.get("Model") or ""))
        if spec is not None and spec.code == "3391":
            has_3391 = True
        loc = (
            str(item.get("LeadLocation") or "")
            .strip()
            .rsplit(".", maxsplit=1)[-1]
            .upper()
        )
        if loc:
            targets.add(loc)

    limbic_or_dystonia_targets = {
        "AIC",
        "ALIC",
        "VCVS",
        "VC_VS",
        "VC/VS",
        "BNST",
        "NAC",
        "NACC",
        "SCC",
        "CG25",
    }
    tremor_or_epilepsy_targets = {"VIM", "ANT", "PSA"}

    if "dystonia" in diag_fmt or "ocd" in diag_fmt or has_3391:
        return "theta_alpha_4_12"
    if targets & limbic_or_dystonia_targets:
        return "theta_alpha_4_12"
    if "tremor" in diag_fmt or "epilepsy" in diag_fmt:
        return "theta_4_8"
    if targets & tremor_or_epilepsy_targets and "parkinson" not in diag_fmt:
        return "theta_4_8"
    return "beta_13_30"


DEFAULT_DEMO_SCOPE_LABEL: str = (
    "All 3 Visits — Full Longitudinal STN Showcase (Default)"
)

DEMO_DATASET_SCOPES: dict[str, tuple[str, ...]] = {
    DEFAULT_DEMO_SCOPE_LABEL: (
        "demo_visit1_mapping.json",
        "demo_visit2_titration_calibration.json",
        "demo_visit3_chronic_adbs.json",
    ),
    "Visit 1 — Post-Op 30-Ch Directional Survey & Indefinite Streaming": (
        "demo_visit1_mapping.json",
    ),
    "Visit 2 — Stepped mA Dose-Response, PATS ECG & PARRM Denoising": (
        "demo_visit2_titration_calibration.json",
    ),
    "Visit 3 — Chronic Closed-Loop aDBS, Circadian & Medication": (
        "demo_visit3_chronic_adbs.json",
    ),
}

# ── Anonymous Zero-PHI Bug Reporting & Error Boundary Configuration ─────────
APP_RELEASE_VERSION: str = "0.2.0"
BUG_REPORT_CONTACT_EMAIL: str = "Hao.ding@acm.org"
BUG_REPORT_GITHUB_REPO: str = "kenhding/CommonSense"
# Paste your Google Apps Script Web App (`https://script.google.com/...`)
# or Cloudflare Worker HTTPS URL below (or set `COMMONSENSE_BUG_WEBHOOK_URL`).
BUG_REPORT_WEBHOOK_URL: str = (
    "https://script.google.com/macros/s/"
    "AKfycbzXsOzIXI5M80KiC609z9tjqFktgWnBElc91lOvPWagZNZ1kB1cHmzSTmgv"
    "Q4FOmRyEyw/exec"
)
BUG_REPORT_MAX_BREADCRUMBS: int = 40
BUG_REPORT_TIMEOUT_SEC: float = 12.0


def resolve_bug_report_webhook_url() -> str:
    """Return the active HTTPS bug-report webhook URL if configured."""
    env_url = os.environ.get("COMMONSENSE_BUG_WEBHOOK_URL", "").strip()
    candidate = env_url or BUG_REPORT_WEBHOOK_URL.strip()
    if candidate.startswith("https://") and len(candidate) > len("https://a.b"):
        return candidate
    return ""


# ── Monopolar Contact Review (MCR) v2 Protocol & Agreement Constants ────────
MCR_SCHEMA_VERSION: str = "2.0"
MCR_ALGORITHM_VERSION: str = "mcr_2026_11_v2"
MCR_TIE_REL_TOL: float = 1e-9
MCR_BUSCH_DENOM_REL_TOL: float = 1e-12

MCR_RING_4_CONTACTS: tuple[str, ...] = ("0", "1", "2", "3")
MCR_DIR_6SEG_CONTACTS: tuple[str, ...] = ("1A", "1B", "1C", "2A", "2B", "2C")
MCR_DIR_ALL_8_CONTACTS: tuple[str, ...] = (
    "0",
    "1A",
    "1B",
    "1C",
    "2A",
    "2B",
    "2C",
    "3",
)

MCR_RING_REQUIRED_PAIRS: tuple[str, ...] = ("01", "02", "03", "12", "13", "23")
MCR_DIR_HORIZ_PAIRS: tuple[str, ...] = (
    "1A1B",
    "1A1C",
    "1B1C",
    "2A2B",
    "2A2C",
    "2B2C",
)
MCR_DIR_VERT_PAIRS: tuple[str, ...] = ("1A2A", "1B2B", "1C2C")
MCR_DIR_9SEG_PAIRS: tuple[str, ...] = MCR_DIR_HORIZ_PAIRS + MCR_DIR_VERT_PAIRS
MCR_BUSCH_REQUIRED_PAIRS: tuple[str, ...] = (
    "02",
    "13",
    "1A2A",
    "1B2B",
    "1C2C",
)

MCR_PROTOCOLS: dict[str, dict[str, Any]] = {
    "strelow_derived_ring_v1": {
        "method_id": "strelow_ring",
        "display_name": "Strelow-derived ring-level estimate",
        "contact_universe": MCR_RING_4_CONTACTS,
        "required_pairs": MCR_RING_REQUIRED_PAIRS,
        "requires_spectral_density": False,
        "is_published_independent_vote": False,
    },
    "strelow_directional_endpoint_v1": {
        "method_id": "strelow",
        "display_name": "Strelow directional (endpoint 9-pair)",
        "contact_universe": MCR_DIR_6SEG_CONTACTS,
        "required_pairs": MCR_DIR_9SEG_PAIRS,
        "requires_spectral_density": False,
        "is_published_independent_vote": True,
    },
    "strelow_directional_horizontal_2026_v1": {
        "method_id": "strelow",
        "display_name": "Strelow directional (horizontal-only 2026 variant)",
        "contact_universe": MCR_DIR_6SEG_CONTACTS,
        "required_pairs": MCR_DIR_HORIZ_PAIRS,
        "requires_spectral_density": False,
        "is_published_independent_vote": True,
    },
    "behnke_directional_6seg_inv_sq_v1": {
        "method_id": "behnke",
        "display_name": "Behnke directional (6-segment inverse-square)",
        "contact_universe": MCR_DIR_6SEG_CONTACTS,
        "required_pairs": MCR_DIR_9SEG_PAIRS,
        "requires_spectral_density": False,
        "is_published_independent_vote": True,
    },
    "behnke_extended_8contact_inv_sq_v1": {
        "method_id": "behnke_8contact",
        "display_name": "Behnke extended 8-contact inverse-square",
        "contact_universe": MCR_DIR_ALL_8_CONTACTS,
        "required_pairs": MCR_DIR_9SEG_PAIRS + ("01", "12", "23"),
        "requires_spectral_density": False,
        "is_published_independent_vote": False,
    },
    "behnke_custom_exponent_variant_v1": {
        "method_id": "behnke",
        "display_name": "Behnke custom-exponent variant",
        "contact_universe": MCR_DIR_6SEG_CONTACTS,
        "required_pairs": MCR_DIR_9SEG_PAIRS,
        "requires_spectral_density": False,
        "is_published_independent_vote": False,
    },
    "busch_directional_freq_ratio_v1": {
        "method_id": "busch",
        "display_name": "Busch directional (ring × vertical spectral ratio)",
        "contact_universe": MCR_DIR_6SEG_CONTACTS,
        "required_pairs": MCR_BUSCH_REQUIRED_PAIRS,
        "requires_spectral_density": True,
        "is_published_independent_vote": True,
    },
    "commonsense_ring_anchored_variant_v1": {
        "method_id": "ring_anchored_variant",
        "display_name": "Exploratory ring-anchored variant",
        "contact_universe": MCR_DIR_6SEG_CONTACTS,
        "required_pairs": MCR_DIR_9SEG_PAIRS + ("02", "13"),
        "requires_spectral_density": False,
        "is_published_independent_vote": False,
    },
}


class ViewMixinHost:
    """Static host contract for `DataView` mixins (`views/*.py`)."""

    if TYPE_CHECKING:
        _left_color: str
        _left_std_color: str
        _right_color: str
        _right_std_color: str
        _default_color: str
        _default_std_color: str
        _amplitude_dash: str
        _popover_or_expander: Any
        display_loading_banner: Any
        display_readonly_dataframe: Any
        _render_and_capture_plotly: Any
        _inject_responsive_typography_css: Any
        to_rgba: Any
        _format_channel_tab_label: Any
        _format_channel_display_label: Any
        _iter_channel_containers: Any
        _open_channel_tabs: Any
        _resolve_active_channel_tab_idx: Any
