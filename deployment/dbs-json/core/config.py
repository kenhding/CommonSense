"""Global configuration, hardware catalog, and biomarker band presets.

Defines tunable runtime thresholds, the canonical Medtronic Percept PC (B35200)
and Percept RC (B35300) DBS lead catalog (B33005, B33015, 3389, 3387, 3391) per
Medtronic Technical Whitepaper UC202012929dEN (FY25, pp. 2, 16, 33, 36), and
general-purpose neurophysiological frequency band specifications.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import math
import numbers
import os
import re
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

    has_3391 = False
    targets: set[str] = set()
    for item in extract_lead_configuration_items(raw_json):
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
MCR_RING_ADJACENT_3_PAIRS: tuple[str, ...] = ("01", "12", "23")
MCR_BUSCH_CENTRAL_LEVEL_CONTACTS: tuple[str, ...] = ("1", "2")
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
        "protocol_id": "strelow_derived_ring_v1",
        "method_id": "strelow_ring",
        "method_family": "strelow",
        "protocol_version": "1.0",
        "display_name": "Strelow-derived ring-level estimate",
        "contact_universe": MCR_RING_4_CONTACTS,
        "output_contacts": MCR_RING_4_CONTACTS,
        "required_pairs": MCR_RING_REQUIRED_PAIRS,
        "permitted_geometry": ("ring_4", "directional_1_3_3_1"),
        "requires_spectral_density": False,
        "is_published_independent_vote": False,
        "implementation_state": "implemented",
        "verification_state": "numerical_verified",
        "evidence_class": "app_adaptation",
        "clinical_validation": (
            "Strelow 2022 level-stage inverse-distance projection "
            "(complete DETEC pipeline includes additional peak selection)"
        ),
        "agreement_group": "ring_4_comparison",
        "selectable_in_standard_mode": True,
    },
    "muller_pattern_based_ring_v1": {
        "protocol_id": "muller_pattern_based_ring_v1",
        "method_id": "muller_ring",
        "method_family": "muller",
        "protocol_version": "1.0",
        "display_name": "Muller pattern-based ring estimate",
        "contact_universe": MCR_RING_4_CONTACTS,
        "output_contacts": MCR_RING_4_CONTACTS,
        "required_pairs": MCR_RING_REQUIRED_PAIRS,
        "permitted_geometry": ("ring_4", "directional_1_3_3_1"),
        "requires_spectral_density": False,
        "is_published_independent_vote": True,
        "implementation_state": "implemented",
        "verification_state": "numerical_verified",
        "evidence_class": "published_projection",
        "clinical_validation": (
            "Muller 2025 pattern-based 4-level matrix & decision tree "
            "(PMC12334580)"
        ),
        "agreement_group": "ring_4_comparison",
        "selectable_in_standard_mode": True,
    },
    "strelow_directional_endpoint_v1": {
        "protocol_id": "strelow_directional_endpoint_v1",
        "method_id": "strelow",
        "method_family": "strelow",
        "protocol_version": "1.0",
        "display_name": "Strelow directional (endpoint 9-pair)",
        "contact_universe": MCR_DIR_6SEG_CONTACTS,
        "output_contacts": MCR_DIR_6SEG_CONTACTS,
        "required_pairs": MCR_DIR_9SEG_PAIRS,
        "permitted_geometry": ("directional_1_3_3_1",),
        "requires_spectral_density": False,
        "is_published_independent_vote": True,
        "implementation_state": "implemented",
        "verification_state": "numerical_verified",
        "evidence_class": "published_projection",
        "clinical_validation": (
            "Strelow 2022 incident endpoint inverse-distance directional "
            "projection"
        ),
        "agreement_group": "directional_6_seg",
        "selectable_in_standard_mode": True,
    },
    "strelow_directional_horizontal_2026_v1": {
        "protocol_id": "strelow_directional_horizontal_2026_v1",
        "method_id": "strelow",
        "method_family": "strelow",
        "protocol_version": "1.0",
        "display_name": "Strelow directional (horizontal-only 2026 variant)",
        "contact_universe": MCR_DIR_6SEG_CONTACTS,
        "output_contacts": MCR_DIR_6SEG_CONTACTS,
        "required_pairs": MCR_DIR_HORIZ_PAIRS,
        "permitted_geometry": ("directional_1_3_3_1",),
        "requires_spectral_density": False,
        "is_published_independent_vote": True,
        "implementation_state": "implemented",
        "verification_state": "numerical_verified",
        "evidence_class": "published_projection",
        "clinical_validation": (
            "Behnke 2026 horizontal-only 6-pair Strelow comparison variant"
        ),
        "agreement_group": "directional_6_seg",
        "selectable_in_standard_mode": True,
    },
    "behnke_directional_6seg_inv_sq_v1": {
        "protocol_id": "behnke_directional_6seg_inv_sq_v1",
        "method_id": "behnke",
        "method_family": "behnke",
        "protocol_version": "1.0",
        "display_name": "Behnke directional (6-segment inverse-square)",
        "contact_universe": MCR_DIR_6SEG_CONTACTS,
        "output_contacts": MCR_DIR_6SEG_CONTACTS,
        "required_pairs": MCR_DIR_9SEG_PAIRS,
        "permitted_geometry": ("directional_1_3_3_1",),
        "requires_spectral_density": False,
        "is_published_independent_vote": True,
        "implementation_state": "implemented",
        "verification_state": "numerical_verified",
        "evidence_class": "published_projection",
        "clinical_validation": (
            "Behnke 2025 / 2026 6-segment 3D midpoint inverse-square projection"
        ),
        "agreement_group": "directional_6_seg",
        "selectable_in_standard_mode": True,
    },
    "behnke_extended_8contact_inv_sq_v1": {
        "protocol_id": "behnke_extended_8contact_inv_sq_v1",
        "method_id": "behnke_8contact",
        "method_family": "behnke",
        "protocol_version": "1.0",
        "display_name": "Behnke extended 8-contact inverse-square",
        "contact_universe": MCR_DIR_ALL_8_CONTACTS,
        "output_contacts": MCR_DIR_ALL_8_CONTACTS,
        "required_pairs": MCR_DIR_9SEG_PAIRS + MCR_RING_ADJACENT_3_PAIRS,
        "permitted_geometry": ("directional_1_3_3_1",),
        "requires_spectral_density": False,
        "is_published_independent_vote": False,
        "implementation_state": "implemented",
        "verification_state": "numerical_verified",
        "evidence_class": "published_projection",
        "clinical_validation": (
            "Behnke 2025 8-contact mixed 12-pair inverse-square projection"
        ),
        "agreement_group": None,
        "selectable_in_standard_mode": True,
    },
    "behnke_custom_exponent_variant_v1": {
        "protocol_id": "behnke_custom_exponent_variant_v1",
        "method_id": "behnke",
        "method_family": "behnke",
        "protocol_version": "1.0",
        "display_name": "Behnke custom-exponent variant",
        "contact_universe": MCR_DIR_6SEG_CONTACTS,
        "output_contacts": MCR_DIR_6SEG_CONTACTS,
        "required_pairs": MCR_DIR_9SEG_PAIRS,
        "permitted_geometry": ("directional_1_3_3_1",),
        "requires_spectral_density": False,
        "is_published_independent_vote": False,
        "implementation_state": "implemented",
        "verification_state": "numerical_verified",
        "evidence_class": "app_adaptation",
        "clinical_validation": "not_established",
        "agreement_group": None,
        "selectable_in_standard_mode": True,
    },
    "busch_directional_freq_ratio_v1": {
        "protocol_id": "busch_directional_freq_ratio_v1",
        "method_id": "busch",
        "method_family": "busch",
        "protocol_version": "1.0",
        "display_name": "Busch directional (ring × vertical spectral ratio)",
        "contact_universe": MCR_DIR_6SEG_CONTACTS,
        "output_contacts": MCR_DIR_6SEG_CONTACTS,
        "required_pairs": MCR_BUSCH_REQUIRED_PAIRS,
        "permitted_geometry": ("directional_1_3_3_1",),
        "requires_spectral_density": True,
        "is_published_independent_vote": True,
        "implementation_state": "implemented",
        "verification_state": "numerical_verified",
        "evidence_class": "published_projection",
        "clinical_validation": (
            "Busch 2023 frequency-dependent vertical-pair share directional "
            "projection"
        ),
        "agreement_group": "directional_6_seg",
        "selectable_in_standard_mode": True,
    },
    "commonsense_behnke_derived_ring3_normalized_v1": {
        "protocol_id": "commonsense_behnke_derived_ring3_normalized_v1",
        "method_id": "behnke_ring_normalized",
        "method_family": "behnke_derived",
        "protocol_version": "1.0",
        "display_name": (
            "Behnke-derived normalized ring estimate — Experimental"
        ),
        "contact_universe": MCR_RING_4_CONTACTS,
        "output_contacts": MCR_RING_4_CONTACTS,
        "required_pairs": MCR_RING_ADJACENT_3_PAIRS,
        "permitted_geometry": ("ring_4", "directional_1_3_3_1"),
        "requires_spectral_density": True,
        "is_published_independent_vote": False,
        "implementation_state": "implemented",
        "verification_state": "numerical_verified",
        "evidence_class": "experimental_extension",
        "clinical_validation": "not_established",
        "agreement_group": None,
        "experimental_agreement_group": "ring_4_comparison",
        "selectable_in_standard_mode": False,
        "equation_detail": "Inverse-square midpoint weighted average",
        "input_coverage_display": "01 · 12 · 23",
    },
    "busch_central_level_bipolar_comparison_v1": {
        "protocol_id": "busch_central_level_bipolar_comparison_v1",
        "method_id": "busch_central_level_comparison",
        "method_family": "busch",
        "protocol_version": "1.0",
        "display_name": "Central-level bipolar comparison (02 vs 13)",
        "contact_universe": MCR_BUSCH_CENTRAL_LEVEL_CONTACTS,
        "output_contacts": MCR_BUSCH_CENTRAL_LEVEL_CONTACTS,
        "required_pairs": ("02", "13"),
        "permitted_geometry": ("ring_4", "directional_1_3_3_1"),
        "requires_spectral_density": True,
        "is_published_independent_vote": False,
        "implementation_state": "implemented",
        "verification_state": "numerical_verified",
        "evidence_class": "app_adaptation",
        "clinical_validation": "not_established",
        "agreement_group": None,
        "selectable_in_standard_mode": False,
    },
    "commonsense_ring_anchored_variant_v1": {
        "protocol_id": "commonsense_ring_anchored_variant_v1",
        "method_id": "ring_anchored_variant",
        "method_family": "commonsense_exploratory",
        "protocol_version": "1.0",
        "display_name": "Exploratory ring-anchored variant",
        "contact_universe": MCR_DIR_6SEG_CONTACTS,
        "output_contacts": MCR_DIR_6SEG_CONTACTS,
        "required_pairs": MCR_DIR_9SEG_PAIRS + ("02", "13"),
        "permitted_geometry": ("directional_1_3_3_1",),
        "requires_spectral_density": False,
        "is_published_independent_vote": False,
        "implementation_state": "implemented",
        "verification_state": "numerical_verified",
        "evidence_class": "experimental_extension",
        "clinical_validation": "not_established",
        "agreement_group": None,
        "experimental_agreement_group": None,
        "selectable_in_standard_mode": False,
    },
}

MCR_CANONICAL_METHOD_LEGACY_MAP: dict[str, str] = {
    "": "comparison",
    "comparison": "comparison",
    "default": "comparison",
    "consensus": "comparison",
    "ensemble": "comparison",
    "multi_method": "comparison",
    "agreement": "comparison",
    "exploratory_aggregate": "comparison",
    "multi-method comparison & agreement": "comparison",
    "multi-method comparison & agreement (default)": "comparison",
    "exploratory equal-weight aggregate": "comparison",
    "exploratory 3-method equal-weight aggregate": "comparison",
    "directional_method_comparison_v2": "comparison",
    "ring_method_comparison_v2": "comparison",
    "strelow_ring": "strelow_ring",
    "strelow_derived_ring_v1": "strelow_ring",
    "strelow-derived ring-level estimate": "strelow_ring",
    "strelow-derived ring-level estimate (4 rings)": "strelow_ring",
    "strelow ring-level estimate": "strelow_ring",
    "strelow_ring_level": "strelow_ring",
    "muller_ring": "muller_ring",
    "muller_pattern_based_ring_v1": "muller_ring",
    "muller": "muller_ring",
    "muller_2025": "muller_ring",
    "muller pattern-based ring estimate": "muller_ring",
    "muller pattern-based ring estimate (4 rings, 2025)": "muller_ring",
    "muller ring-level estimate": "muller_ring",
    "behnke": "behnke",
    "behnke_directional_6seg_inv_sq_v1": "behnke",
    "behnke_custom_exponent_variant_v1": "behnke",
    "euclidean": "behnke",
    "behnke_2025": "behnke",
    "behnke inverse-square (2025)": "behnke",
    "behnke inverse-square (1/d², 2025)": "behnke",
    "behnke inverse-square (1/d^2, 2025)": "behnke",
    "behnke directional (6-segment inverse-square)": "behnke",
    "1/d² euclidean": "behnke",
    "1/d^2 euclidean": "behnke",
    "behnke_8contact": "behnke_8contact",
    "behnke_extended_8contact_inv_sq_v1": "behnke_8contact",
    "behnke_8": "behnke_8contact",
    "extended_8": "behnke_8contact",
    "behnke extended 8-contact inverse-square": "behnke_8contact",
    "strelow": "strelow",
    "strelow_directional_endpoint_v1": "strelow",
    "strelow_directional_horizontal_2026_v1": "strelow",
    "strelow_2022": "strelow",
    "strelow-weighted beta estimate (2022)": "strelow",
    "strelow-weighted beta estimate (1/d, 2022)": "strelow",
    "strelow directional (endpoint 9-pair)": "strelow",
    "strelow directional (horizontal-only 2026 variant)": "strelow",
    "1/d strelow": "strelow",
    "busch": "busch",
    "busch_directional_freq_ratio_v1": "busch",
    "busch_2023": "busch",
    "busch frequency-ratio projection (2023)": "busch",
    "busch directional (ring × vertical spectral ratio)": "busch",
    "busch_freq_ratio": "busch",
    "behnke_ring_normalized": "behnke_ring_normalized",
    "commonsense_behnke_derived_ring3_normalized_v1": "behnke_ring_normalized",
    "behnke-derived normalized ring estimate — experimental": (
        "behnke_ring_normalized"
    ),
    "behnke-derived normalized ring estimate - experimental": (
        "behnke_ring_normalized"
    ),
    "busch_central_level_comparison": "busch_central_level_comparison",
    "busch_central_level_bipolar_comparison_v1": (
        "busch_central_level_comparison"
    ),
    "central-level bipolar comparison": "busch_central_level_comparison",
    "central-level bipolar comparison (02 vs 13)": (
        "busch_central_level_comparison"
    ),
    "ring_anchored_variant": "ring_anchored_variant",
    "commonsense_ring_anchored_variant_v1": "ring_anchored_variant",
    "commonsense_ring_anchored_exploratory_v1": "ring_anchored_variant",
    "exploratory ring-anchored variant": "ring_anchored_variant",
}


def resolve_canonical_mcr_method(raw_method: Any) -> str:
    """Resolve a canonical MCR `method_id` without unsafe substring matching."""
    norm_k = str(raw_method or "").strip().lower()
    return MCR_CANONICAL_METHOD_LEGACY_MAP.get(norm_k, "unknown_protocol")


# ── Display Time Zone & Patient Clinical Context Constants ───────────────────

DISPLAY_TIMEZONE_CATALOG: tuple[tuple[str, str], ...] = (
    ("-12:00", "UTC-12:00 — Baker Island"),
    ("-11:00", "UTC-11:00 — Pago Pago"),
    ("-10:00", "UTC-10:00 — Honolulu"),
    ("-09:00", "UTC-09:00 — Anchorage"),
    ("-08:00", "UTC-08:00 — Los Angeles / Vancouver / San Francisco"),
    ("-07:00", "UTC-07:00 — Denver / Phoenix"),
    ("-06:00", "UTC-06:00 — Chicago / Mexico City / Houston"),
    ("-05:00", "UTC-05:00 — New York / Toronto / Boston / Lima"),
    ("-04:00", "UTC-04:00 — Santiago / Halifax / Caracas"),
    ("-03:30", "UTC-03:30 — St. John's"),
    ("-03:00", "UTC-03:00 — São Paulo / Buenos Aires"),
    ("-02:00", "UTC-02:00 — South Georgia"),
    ("-01:00", "UTC-01:00 — Azores"),
    ("+00:00", "UTC+00:00 — London / Lisbon / UTC"),
    ("+01:00", "UTC+01:00 — Berlin / Paris / Zurich / Madrid / Rome (CET)"),
    (
        "+02:00",
        "UTC+02:00 — Berlin / Paris / Athens / Cairo / Jerusalem (CEST)",
    ),
    ("+03:00", "UTC+03:00 — Istanbul / Tel Aviv / Riyadh / Nairobi"),
    ("+03:30", "UTC+03:30 — Tehran"),
    ("+04:00", "UTC+04:00 — Dubai / Abu Dhabi"),
    ("+04:30", "UTC+04:30 — Kabul"),
    ("+05:00", "UTC+05:00 — Karachi / Tashkent"),
    ("+05:30", "UTC+05:30 — Mumbai / New Delhi / Bengaluru"),
    ("+05:45", "UTC+05:45 — Kathmandu"),
    ("+06:00", "UTC+06:00 — Dhaka / Almaty"),
    ("+06:30", "UTC+06:30 — Yangon"),
    ("+07:00", "UTC+07:00 — Bangkok / Jakarta / Ho Chi Minh City"),
    (
        "+08:00",
        "UTC+08:00 — Beijing / Shanghai / Singapore / Hong Kong / Perth",
    ),
    ("+09:00", "UTC+09:00 — Tokyo / Seoul"),
    ("+09:30", "UTC+09:30 — Adelaide / Darwin"),
    ("+10:00", "UTC+10:00 — Sydney / Melbourne / Brisbane"),
    ("+11:00", "UTC+11:00 — Nouméa"),
    ("+12:00", "UTC+12:00 — Auckland / Fiji"),
    ("+13:00", "UTC+13:00 — Apia / Nuku'alofa"),
    ("+14:00", "UTC+14:00 — Kiritimati"),
)

DISPLAY_TIMEZONE_LABEL_MAP: dict[str, str] = dict(DISPLAY_TIMEZONE_CATALOG)

PATIENT_CLINICAL_CONTEXT_TAGS: tuple[str, ...] = (
    "Comfortable / Well-Controlled",
    "OFF / Bradykinesia",
    "Dyskinesia",
    "Stimulation Side Effects",
    "Sleep Disturbance",
    "Medication Adjustment",
)

STREAMING_MED_STATE_OPTIONS: tuple[str, ...] = (
    "ON Medication",
    "OFF Medication",
    "Not Specified",
)

BEDSIDE_SIDE_EFFECT_TYPES: tuple[str, ...] = (
    "",
    "Capsular / Motor Contraction",
    "Dysarthria / Speech",
    "Paresthesia (Transient/Persistent)",
    "Diplopia / Gaze Deviation",
    "Stim-Induced Dyskinesia",
    "Gait / Ataxia",
    "Autonomic / Mood",
    "None at Max Tested mA",
)

_UTC_OFFSET_STRICT_RE = re.compile(r"^([+-])(\d{2}):(\d{2})$")
_ISO_TS_STRICT_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2})T(\d{2}:\d{2}:\d{2})"
    r"(?:\.\d+)?(Z|[+-]\d{2}:\d{2})?$"
)


def parse_utc_offset_minutes(raw_offset: object) -> int | None:
    """Parse a strict ISO-8601 `±HH:MM` UTC offset into signed minutes.

    Returns `None` for missing, redacted (`XXProgrammerUtcOffsetXX`),
    non-ISO, or out-of-range (`< -12:00` or `> +14:00`) values so callers
    can safely fall back to UTC (`0` min).
    """
    if not isinstance(raw_offset, str):
        return None
    m = _UTC_OFFSET_STRICT_RE.match(raw_offset.strip())
    if not m:
        return None
    sign = 1 if m.group(1) == "+" else -1
    hh = int(m.group(2))
    mm = int(m.group(3))
    if mm >= 60:
        return None
    total = sign * (hh * 60 + mm)
    if total < -720 or total > 840:
        return None
    return total


def _is_bool_like(val: Any) -> bool:
    """Return True for Python ``bool`` and NumPy scalar ``np.bool_`` values."""
    return isinstance(val, bool) or type(val).__name__ in ("bool", "bool_")


def sanitize_utc_offset_minutes(
    offset_minutes: Any,
    default: int = 0,
) -> int:
    """Coerce UTC offset minutes to a valid bounded integer in [-720, 840]."""
    if offset_minutes is None or _is_bool_like(offset_minutes):
        return default
    try:
        mins = int(offset_minutes)
    except (TypeError, ValueError, OverflowError):
        return default
    return mins if -720 <= mins <= 840 else default


def format_utc_offset(offset_minutes: Any) -> str:
    """Format signed offset minutes as strict `±HH:MM` (e.g. `+02:00`)."""
    mins = sanitize_utc_offset_minutes(offset_minutes)
    sign = "+" if mins >= 0 else "-"
    abs_m = abs(mins)
    return f"{sign}{abs_m // 60:02d}:{abs_m % 60:02d}"


def format_utc_badge(offset_minutes: Any) -> str:
    """Format compact clinical clock badge (`UTC` or `UTC+02:00`)."""
    mins = sanitize_utc_offset_minutes(offset_minutes)
    if mins == 0:
        return "UTC"
    return f"UTC{format_utc_offset(mins)}"


def resolve_display_timezone(
    mode: object,
    device_raw_offset: object = None,
) -> tuple[int, str, str]:
    """Resolve `(offset_minutes, badge_label, source)` with safe UTC fallback.

    `source` is one of `"manual"`, `"device"`, or `"fallback_utc"`.
    """
    mode_s = str(mode or "auto").strip()
    if mode_s and mode_s.lower() != "auto":
        parsed_manual = parse_utc_offset_minutes(mode_s)
        if parsed_manual is not None:
            return (
                parsed_manual,
                format_utc_badge(parsed_manual),
                "manual",
            )
    parsed_dev = parse_utc_offset_minutes(device_raw_offset)
    if parsed_dev is not None:
        return (
            parsed_dev,
            format_utc_badge(parsed_dev),
            "device",
        )
    return (0, "UTC", "fallback_utc")


def shift_datetime_obj(
    dt_val: Any,
    offset_minutes: int = 0,
) -> datetime | None:
    """Normalize UTC timestamp and shift by `offset_minutes` to wall-clock."""
    if dt_val is None or isinstance(dt_val, bool):
        return None
    dt_obj: datetime | None = None
    if isinstance(dt_val, datetime):
        dt_obj = (
            dt_val.astimezone(timezone.utc).replace(tzinfo=None)
            if dt_val.tzinfo is not None
            else dt_val
        )
    elif isinstance(dt_val, str):
        s_val = dt_val.strip()
        if not s_val:
            return None
        try:
            parsed = datetime.fromisoformat(s_val.replace("Z", "+00:00"))
            dt_obj = (
                parsed.astimezone(timezone.utc).replace(tzinfo=None)
                if parsed.tzinfo is not None
                else parsed
            )
        except ValueError:
            return None
    else:
        return None
    mins = sanitize_utc_offset_minutes(offset_minutes)
    if mins != 0:
        dt_obj = dt_obj + timedelta(minutes=mins)
    return dt_obj


def shift_iso_timestamp_str(value: str, offset_minutes: Any = 0) -> str:
    """Format ISO-8601 timestamp as `YYYY-MM-DD HH:MM:SS` in target offset."""
    if not isinstance(value, str) or "T" not in value:
        return value
    s_val = value.strip()
    m = _ISO_TS_STRICT_RE.match(s_val)
    if not m:
        return value
    mins = sanitize_utc_offset_minutes(offset_minutes)
    tz_part = m.group(3)
    if mins == 0 and (tz_part is None or tz_part in ("Z", "+00:00", "-00:00")):
        return f"{m.group(1)} {m.group(2)}"
    dt_shifted = shift_datetime_obj(s_val, offset_minutes=mins)
    if dt_shifted is None:
        return f"{m.group(1)} {m.group(2)}"
    return dt_shifted.strftime("%Y-%m-%d %H:%M:%S")


def parse_awake_hours_pair(
    raw_hours: Any, default: tuple[int, int] = (8, 22)
) -> tuple[int, int]:
    """Validate `(wake_hour, bedtime_hour)` pair or return `default`."""
    if isinstance(raw_hours, (tuple, list)) and len(raw_hours) >= 2:
        v0, v1 = raw_hours[0], raw_hours[1]
        if _is_bool_like(v0) or _is_bool_like(v1):
            return default
        try:
            w_h = int(v0) % 24
            b_h = int(v1) % 24
        except (TypeError, ValueError, OverflowError):
            return default
        if w_h != b_h:
            return (w_h, b_h)
    return default


def resolve_precomputed_lfp_plot_data(precomp: Any) -> list | None:
    """Resolve precomputed LFP Timeline plot list across canonical keys."""
    if not isinstance(precomp, Mapping):
        return None
    direct = precomp.get("lfp_timeline")
    if isinstance(direct, list) and direct:
        return direct
    for mod_key in (
        "LFP Timeline",
        "Chronic LFP Timeline (Trend Logs)",
        "LFP Trend Logs",
    ):
        entry = precomp.get(mod_key)
        if isinstance(entry, Mapping):
            pts = entry.get("lfp_log_plot_data")
            if isinstance(pts, list) and pts:
                return pts
    return None


def combine_clinician_and_patient_context_notes(
    clinician_notes: str = "",
    patient_tags: Any = None,
    patient_note: str = "",
    tr_fn: Any = None,
) -> str:
    """Idempotently combine clinician follow-up note with patient context."""
    base = str(clinician_notes or "").strip()
    tr_loc = tr_fn if callable(tr_fn) else (lambda s: s)
    tags_clean = [
        tr_loc(str(t).strip())
        for t in (
            patient_tags if isinstance(patient_tags, (list, tuple)) else []
        )
        if t is not None and str(t).strip()
    ]
    note_clean = str(patient_note or "").strip()
    ctx_parts: list[str] = []
    if tags_clean:
        ctx_parts.append(f"{tr_loc('Status')}: " + ", ".join(tags_clean))
    if note_clean:
        ctx_parts.append(note_clean)
    if not ctx_parts:
        return base
    ctx_blob = " — ".join(ctx_parts)
    if not base:
        return ctx_blob
    if ctx_blob in base:
        return base
    return f"{base}\n{ctx_blob}"


def append_note_to_clinician_notes(existing_notes: str, entry: str) -> str:
    """Append a clinical observation idempotently to clinician notes."""
    base = str(existing_notes or "").strip()
    add = str(entry or "").strip()
    if not add:
        return base
    if not base:
        return add
    if "\n" in add:
        if add in base:
            return base
        return f"{base}\n{add}"
    existing_lines = [ln.strip() for ln in base.splitlines() if ln.strip()]
    if add in existing_lines:
        return base
    return f"{base}\n{add}"


def compute_text_digest(text: str) -> str:
    """Return a short deterministic SHA-256 hex digest for draft checks."""
    return hashlib.sha256(str(text or "").encode("utf-8")).hexdigest()[:16]


def is_non_assignable_widget_state_key(key: str, val: Any) -> bool:
    """Return True for Streamlit `st.button`/`st.data_editor` state keys."""
    if not isinstance(key, str):
        return True
    if (
        key.endswith(("_btn", "_prev", "_next"))
        or key.startswith(
            ("btn_", "_sb_stack_rm_", "_sb_sub_rm_", "_restore_inspector_")
        )
        or any(
            tok in key
            for tok in (
                "_iv_btn_",
                "_btn_",
                "_tw_sync_summary_",
                "_tw_editor_",
                "_mcr_rst_",
                "_dec_bulk_",
                "_parrm_bulk_",
                "_dec_table_",
                "_pac_avg_session_table",
                "_stream_ctx_save_",
                "_stream_ctx_clear_",
                "file_uploader",
            )
        )
    ):
        return True
    return isinstance(val, Mapping) and {
        "edited_rows",
        "added_rows",
        "deleted_rows",
    }.issubset(val.keys())


def _finite_float_val(val: Any, min_val: float | None = None) -> float | None:
    """Return finite float (excluding bool) optionally bounded by `min_val`."""
    if _is_bool_like(val) or not isinstance(val, numbers.Real):
        return None
    try:
        f_val = float(val)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(f_val):
        return None
    if min_val is not None and f_val < min_val:
        return None
    return f_val


finite_float_val = _finite_float_val


def clean_enum_token(val: Any, default: str = "") -> str:
    """Return uppercase suffix token of a Percept enum string, else default."""
    if not isinstance(val, str) or not val.strip():
        return default
    tok = val.strip().rsplit(".", maxsplit=1)[-1].strip().upper()
    return tok or default


def safe_dict_list(val: Any) -> list[dict[str, Any]]:
    """Coerce a dict or list of dicts to a clean ``list[dict]``, else ``[]``."""
    if isinstance(val, dict):
        return [val]
    if isinstance(val, list):
        return [item for item in val if isinstance(item, dict)]
    return []


def extract_lead_configuration_items(raw_json: Any) -> list[dict[str, Any]]:
    """Extract normalized LeadConfiguration dicts from Final/Initial/list."""
    if not isinstance(raw_json, Mapping):
        return []
    lead_cfg = raw_json.get("LeadConfiguration")
    if isinstance(lead_cfg, Mapping):
        fin_items = safe_dict_list(lead_cfg.get("Final"))
        if fin_items:
            return fin_items
        return safe_dict_list(lead_cfg.get("Initial"))
    return safe_dict_list(lead_cfg)


def normalize_bedside_tw_entries(
    ui_state: Any,
) -> dict[str, list[dict[str, Any]]]:
    """Deduplicate bedside `_tw_table_` rows per hemisphere and contact."""
    if not isinstance(ui_state, Mapping):
        return {}
    by_hemi: dict[str, dict[str, dict[str, Any]]] = {}
    for k_ui, v_ui in ui_state.items():
        if (
            not isinstance(k_ui, str)
            or "_tw_table_" not in k_ui
            or not isinstance(v_ui, list)
        ):
            continue
        if k_ui.endswith("Left"):
            h_lbl = "Left"
        elif k_ui.endswith("Right"):
            h_lbl = "Right"
        else:
            h_lbl = k_ui
        hemi_bucket = by_hemi.setdefault(h_lbl, {})
        for row in v_ui:
            if not isinstance(row, Mapping):
                continue
            eff_f = _finite_float_val(row.get("Effect_mA"), min_val=0.0)
            se_f = _finite_float_val(row.get("SE_mA"), min_val=0.0)
            if (
                eff_f is not None
                and se_f is not None
                and (eff_f > 0 or se_f > 0)
            ):
                contact_raw = str(row.get("Contact") or "").strip()
                c_key = contact_raw.upper() or f"ROW_{len(hemi_bucket)}"
                hemi_bucket[c_key] = {
                    "Contact": contact_raw or str(row.get("Contact")),
                    "Effect_mA": eff_f,
                    "SE_mA": se_f,
                    "SE_Type": str(row.get("SE_Type") or "").strip(),
                }
    return {h: list(cmap.values()) for h, cmap in by_hemi.items() if cmap}


def resolve_summary_timezone_info(
    model: Any,
    export_context: Any = None,
    ui_state: Any = None,
) -> tuple[int, str]:
    """Resolve `(offset_minutes, badge_label)` for cross-modality summaries."""
    ctx = export_context if isinstance(export_context, Mapping) else {}
    ui = ui_state if isinstance(ui_state, Mapping) else {}
    for src, off_k, lbl_k in (
        (ctx, "display_tz_offset_min", "display_tz_label"),
        (ui, "_dbs_display_tz_offset_min", "_dbs_display_tz_label"),
    ):
        raw_off = src.get(off_k)
        if raw_off is not None and not _is_bool_like(raw_off):
            try:
                off_i = int(raw_off)
            except (TypeError, ValueError, OverflowError):
                continue
            if -720 <= off_i <= 840:
                lbl_s = str(src.get(lbl_k) or "").strip()
                return (off_i, lbl_s or format_utc_badge(off_i))
    resolver = getattr(model, "resolve_display_timezone", None)
    if callable(resolver):
        res_tz = resolver("auto")
        if isinstance(res_tz, tuple) and len(res_tz) >= 2:
            return (int(res_tz[0]), str(res_tz[1]))
    return (0, "UTC")


def resolve_summary_lfp_plot_data(
    model: Any,
    precomp: Any,
    tz_offset_minutes: Any = 0,
) -> list | None:
    """Resolve LFP Timeline plot data even when the Timeline tab is closed."""
    target_off = sanitize_utc_offset_minutes(tz_offset_minutes)
    direct = resolve_precomputed_lfp_plot_data(precomp)
    if direct:
        first_d = direct[0] if isinstance(direct[0], Mapping) else {}
        cached_off = first_d.get("utc_offset_minutes")
        if cached_off is None:
            if target_off == 0:
                return direct
        elif not _is_bool_like(cached_off):
            try:
                if int(cached_off) == target_off:
                    return direct
            except (TypeError, ValueError, OverflowError):
                pass
    raw_json = getattr(model, "_json_data", None)
    diag = (
        raw_json.get("DiagnosticData")
        if isinstance(raw_json, Mapping)
        else None
    )
    if not (isinstance(diag, Mapping) and diag.get("LFPTrendLogs")):
        return None
    get_data_fn = getattr(model, "get_data", None)
    if not callable(get_data_fn):
        return None
    try:
        pts = get_data_fn("LFP Timeline", utc_offset_minutes=target_off)
        return pts if isinstance(pts, list) and pts else None
    except (AttributeError, KeyError, TypeError, ValueError, RuntimeError):
        return None


def summarize_model_events_and_modalities(
    model: Any,
) -> tuple[list[str], list[tuple[str, int]]]:
    """Extract recorded modalities and patient-logged event counts."""
    raw_mods = getattr(model, "data_summary", None)
    modalities = (
        [str(m).strip() for m in raw_mods if m is not None and str(m).strip()]
        if isinstance(raw_mods, (list, tuple))
        else []
    )
    ev_counts: list[tuple[str, int]] = []
    get_ev = getattr(model, "get_event_log_dates", None)
    if callable(get_ev):
        try:
            raw_ev = get_ev(snapshot_only=False, filter_by_selected_dates=False)
            if isinstance(raw_ev, list):
                names_iter = [
                    ev.get("Event Name")
                    for ev in raw_ev
                    if isinstance(ev, Mapping)
                ]
            elif (
                raw_ev is not None
                and hasattr(raw_ev, "empty")
                and not raw_ev.empty
                and "Event Name" in raw_ev.columns
            ):
                names_iter = raw_ev["Event Name"].tolist()
            else:
                names_iter = []
            counts_map: dict[str, int] = {}
            for raw_nm in names_iter:
                nm_s = str(raw_nm or "").strip()
                if nm_s:
                    counts_map[nm_s] = counts_map.get(nm_s, 0) + 1
            ev_counts = sorted(
                counts_map.items(), key=lambda kv: (-kv[1], kv[0])
            )[:6]
        except (AttributeError, KeyError, TypeError, ValueError):
            ev_counts = []
    return (modalities, ev_counts)


def format_streaming_summary_lines(
    ui_state: Any,
    owner_matches: bool,
    lang: str = "EN",
    tr_fn: Any = None,
    bullet_indent: str = "  ",
) -> list[str]:
    """Build localized Data Summary lines for ON-state streaming & TW."""
    if not (owner_matches and isinstance(ui_state, Mapping)):
        return []
    lang_k = str(lang or "EN").strip().upper()
    tr_loc = tr_fn if callable(tr_fn) else (lambda s: s)
    lex_map = {
        "EN": {
            "tit": "Titration Sweep",
            "peak": "Peak Suppression",
            "eff": "Eff",
            "se": "SE",
            "tw": "TW",
            "inv": "[inverted]",
        },
        "DE": {
            "tit": "Titrationsverlauf",
            "peak": "Max. Suppression",
            "eff": "Wirkschwelle",
            "se": "NW-Schwelle",
            "tw": "TW",
            "inv": "[invertiert]",
        },
        "ZH": {
            "tit": "程控滴定曲线",
            "peak": "峰值抑制",
            "eff": "起效阈值",
            "se": "副作用阈值",
            "tw": "治疗窗",
            "inv": "[反向]",
        },
    }
    lx = lex_map.get(lang_k, lex_map["EN"])
    out: list[str] = []

    raw_tit = ui_state.get("_dbs_streaming_titration_cache")
    if isinstance(raw_tit, Mapping):
        for ch_lbl, t_obj in sorted(raw_tit.items(), key=lambda kv: str(kv[0])):
            if not isinstance(t_obj, Mapping):
                continue
            b_ma = _finite_float_val(t_obj.get("baseline_ma"), min_val=0.0)
            m_ma = _finite_float_val(t_obj.get("max_tested_ma"), min_val=0.0)
            if b_ma is None or m_ma is None:
                continue
            foi_v = _finite_float_val(t_obj.get("foi_hz"), min_val=0.0)
            foi_part = f" (FOI {foi_v:.1f} Hz)" if foi_v is not None else ""
            segs = [f"{b_ma:.1f}–{m_ma:.1f} mA{foi_part}"]
            pk_s = _finite_float_val(t_obj.get("peak_supp_pct"))
            pk_m = _finite_float_val(t_obj.get("peak_ma"), min_val=0.0)
            if pk_s is not None and pk_m is not None:
                segs.append(f"{lx['peak']} {pk_s:.1f}% @ {pk_m:.2f} mA")
            imin_v = _finite_float_val(t_obj.get("i_min_ma"), min_val=0.0)
            imax_v = _finite_float_val(t_obj.get("i_max_ma"), min_val=0.0)
            if imin_v is not None and imax_v is not None:
                segs.append(f"Imin={imin_v:.2f} / Imax={imax_v:.2f} mA")
            out.append(
                f"{bullet_indent}- {tr_loc(str(ch_lbl))} ({lx['tit']}): "
                + " | ".join(segs)
            )

    raw_find = ui_state.get("_dbs_streaming_clinical_findings")
    if isinstance(raw_find, Mapping):
        for ch_lbl, f_obj in sorted(
            raw_find.items(), key=lambda kv: str(kv[0])
        ):
            if not isinstance(f_obj, Mapping):
                continue
            med_s = str(f_obj.get("med_state") or "").strip()
            eff_f = _finite_float_val(f_obj.get("effect_ma"), min_val=0.0)
            se_f = _finite_float_val(f_obj.get("se_ma"), min_val=0.0)
            se_t = str(f_obj.get("se_type") or "").strip()
            note_s = str(f_obj.get("note") or "").strip()
            bits: list[str] = []
            if eff_f is not None and se_f is not None:
                tw_v = se_f - eff_f
                inv_sfx = f" {lx['inv']}" if tw_v < 0.0 else ""
                bits.append(
                    f"{lx['eff']} {eff_f:.1f} / {lx['se']} "
                    f"{se_f:.1f} mA -> {lx['tw']} {tw_v:.1f} mA{inv_sfx}"
                )
            elif eff_f is not None:
                bits.append(f"{lx['eff']} {eff_f:.1f} mA")
            elif se_f is not None:
                bits.append(f"{lx['se']} {se_f:.1f} mA")
            if se_t:
                bits.append(f"({tr_loc(se_t)})")
            if note_s:
                note_fmt = f"\n{bullet_indent}  ".join(note_s.splitlines())
                bits.append(f"— {note_fmt}")
            if bits:
                med_tag = f" [{tr_loc(med_s)}]" if med_s else ""
                out.append(
                    f"{bullet_indent}- {tr_loc(str(ch_lbl))}{med_tag}: "
                    + " ".join(bits)
                )
    return out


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
        _format_iso_timestamp_display: Any
        _iter_channel_containers: Any
        _open_channel_tabs: Any
        _resolve_active_channel_tab_idx: Any
