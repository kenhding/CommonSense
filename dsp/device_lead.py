"""Multi-Visit Electrode Impedance, Group History & Clinical EMR Summary Engine.

Layer 1 — Pure DSP. Zero UI dependencies (no streamlit, plotly, or st_aggrid
imports).
"""

from collections.abc import Mapping
import re
from typing import Any

import numpy as np
import pandas as pd

from core.config import (
    clean_enum_token,
    combine_clinician_and_patient_context_notes,
    extract_lead_configuration_items,
    finite_float_val,
    format_streaming_summary_lines,
    normalize_bedside_tw_entries,
    parse_awake_hours_pair,
    resolve_lead_spec,
    resolve_summary_lfp_plot_data,
    resolve_summary_timezone_info,
    shift_iso_timestamp_str,
    summarize_model_events_and_modalities,
)
from core.session_store import (
    KEY_PATIENT_CLINICAL_NOTE,
    KEY_PATIENT_CLINICAL_TAGS,
    KEY_RESIDENCY_AWAKE_HOURS,
    is_ui_state_owner_matching_model,
)
from dsp.monopolar_review import MonopolarReviewProcessor
from dsp.timeline import TimelineProcessor


class DeviceLeadProcessor(TimelineProcessor, MonopolarReviewProcessor):
    """Impedance matrix, group history, longitudinal delta, and EMR note DSP."""

    @staticmethod
    def _extract_lead_metadata_from_json(raw_json: dict | None) -> dict:
        """Extract per-hemisphere `MedtronicLeadSpec` geometry metadata."""
        out: dict[str, dict] = {}
        for item in extract_lead_configuration_items(raw_json):
            hemi_u = str(item.get("Hemisphere") or "").upper()
            hemi = (
                "Left"
                if "LEFT" in hemi_u
                else ("Right" if "RIGHT" in hemi_u else "")
            )
            spec = resolve_lead_spec(str(item.get("Model") or ""))
            if hemi and spec is not None:
                out[hemi] = {
                    "model_code": spec.code,
                    "display_name": spec.display_name,
                    "mcr_label": spec.mcr_label,
                    "is_directional": spec.is_directional,
                    "contact_length_mm": float(spec.contact_length_mm),
                    "edge_spacing_mm": float(spec.edge_spacing_mm),
                    "center_pitch_mm": float(spec.center_pitch_mm),
                    "active_span_mm": float(spec.active_span_mm),
                    "is_wide_span_lead": bool(spec.active_span_mm >= 20.0),
                    "short_ohm_threshold": int(spec.short_ohm_threshold),
                }
        return out

    @staticmethod
    def _normalize_electrode_label(lbl: str) -> str:
        """Normalize Medtronic raw JSON electrode casing inconsistencies.

        Maps 'Sensight_1b' / 'Sensight 1b' vs. 'SenSight_1a' / 'SenSight 1a' so
        all directional and ring contacts share canonical 'SenSight' casing.
        """
        if not lbl:
            return ""
        return re.sub(r"(?i)sensight", "SenSight", str(lbl))

    @staticmethod
    def _electrode_sort_key(lbl: str) -> tuple:
        """Natural anatomical & numerical sort key for DBS electrode labels.

        Orders 'Hemisphere Contact' columns as:
          - 'Case' sorts first (group 0) to anchor monopolar row/column 0
          - Hemisphere order: Left (0) -> Right (1) -> unspecified (2)
          - Contact ring/segment order: 0 -> 1 -> 1a -> 1b -> 1c -> 2 -> 2a ->
            2b -> 2c -> 3 -> ... -> 15
        """
        s = str(lbl or "").strip()
        s_low = s.lower()
        if "case" in s_low:
            return (0, 0, "", -1, "", s_low)
        hemi_rank = (
            0
            if s_low.startswith("left ")
            else (1 if s_low.startswith("right ") else 2)
        )
        m = re.search(r"(\d+)([a-z]?)\s*$", s_low)
        if m:
            ring_num = int(m.group(1))
            seg_char = m.group(2) or ""
            prefix = re.sub(r"[\s\-_]*\d+[a-z]?\s*$", "", s_low).strip()
            return (1, hemi_rank, prefix, ring_num, seg_char, s_low)
        return (1, hemi_rank, s_low, 999, "", s_low)

    _WORD_NUM_MAP = (
        ("fifteen", "15"),
        ("fourteen", "14"),
        ("thirteen", "13"),
        ("twelve", "12"),
        ("eleven", "11"),
        ("ten", "10"),
        ("nine", "9"),
        ("eight", "8"),
        ("seven", "7"),
        ("six", "6"),
        ("five", "5"),
        ("four", "4"),
        ("three", "3"),
        ("two", "2"),
        ("one", "1"),
        ("zero", "0"),
    )

    @classmethod
    def _parse_contact_ring_seg(cls, raw_lbl: str) -> tuple[int | None, str]:
        """Parse Medtronic electrode label into `(ring_int, seg_upper)`."""
        s = str(raw_lbl or "").strip()
        if not s or "case" in s.lower():
            return None, ""
        s_clean = s.rsplit(".", maxsplit=1)[-1]
        s_clean = re.sub(r"(?i)^sensight[\s_\-]*", "", s_clean).strip()
        s_low = (
            s_clean.lower().replace("_", "").replace("-", "").replace(" ", "")
        )
        for word, digit in cls._WORD_NUM_MAP:
            if s_low.startswith(word):
                rest = s_low[len(word) :]
                if rest in ("", "a", "b", "c"):
                    return int(digit), rest.upper()
        m = re.search(r"(\d+)([a-z]?)\s*$", s_clean, flags=re.IGNORECASE)
        if m:
            return int(m.group(1)), (m.group(2) or "").upper()
        return None, ""

    @classmethod
    def _classify_ohm_zone(
        cls,
        ohm: float | None,
        short_ohm: float = 250.0,
        watch_ohm: float = 3000.0,
        high_ohm: float = 4000.0,
    ) -> str:
        """Classify contact impedance (Ohm) into clinical health zones."""
        val = cls._parse_finite_ohm(ohm)
        if not np.isfinite(val):
            return "missing"
        if val < short_ohm:
            return "short"
        if val > high_ohm:
            return "high"
        if val > watch_ohm:
            return "elevated"
        return "nominal"

    @staticmethod
    def parse_finite_ohm(raw_val: Any) -> float:
        """Return finite float impedance in Ohms, or NaN for bool/invalid."""
        if raw_val is None or isinstance(raw_val, (bool, np.bool_)):
            return np.nan
        try:
            f_v = float(raw_val)
        except (TypeError, ValueError, OverflowError):
            return np.nan
        return f_v if np.isfinite(f_v) else np.nan

    _parse_finite_ohm = parse_finite_ohm

    @classmethod
    def _build_visit_clinical_triage(
        cls,
        flat_items: list[dict],
        raw_status: str,
        lead_meta: dict | None = None,
        baseline_mono_map: dict[tuple[str, str], float] | None = None,
        clin_ctx: dict | None = None,
    ) -> dict:
        """Build human-readable structured clinical triage for one visit."""
        hemi_out: dict[str, dict] = {}
        flagged_critical: list[str] = []
        flagged_elevated: list[str] = []
        short_thrs_triggered: list[int] = []
        n_valid_mono = 0
        n_valid_bi = 0

        def _safe_short_thr(meta_obj: Any, default_thr: int = 250) -> int:
            raw_v = (
                meta_obj.get("short_ohm_threshold")
                if isinstance(meta_obj, dict)
                else None
            )
            f_v = cls.parse_finite_ohm(raw_v)
            return (
                int(f_v) if (np.isfinite(f_v) and int(f_v) > 0) else default_thr
            )

        lm_map = lead_meta if isinstance(lead_meta, dict) else {}
        clin_map = clin_ctx if isinstance(clin_ctx, dict) else {}

        for hemi in ("Left", "Right"):
            raw_lm_h = lm_map.get(hemi)
            l_meta_h = raw_lm_h if isinstance(raw_lm_h, dict) else {}
            raw_clin_h = clin_map.get(hemi)
            clin_h = raw_clin_h if isinstance(raw_clin_h, dict) else {}
            short_thr = float(_safe_short_thr(l_meta_h, 250))
            mono_raw = [
                it
                for it in flat_items
                if it.get("Hemisphere") == hemi
                and it.get("Type") == "Monopolar"
            ]
            parsed_rows = []
            rings_seen: list[int] = []
            has_seg = False
            for it in mono_raw:
                e1 = str(it.get("Electrode1") or "")
                e2 = str(it.get("Electrode2") or "")
                c_lbl = e2 if "case" in e1.lower() else e1
                r_num, seg = cls._parse_contact_ring_seg(c_lbl)
                if r_num is not None:
                    rings_seen.append(r_num)
                if seg in ("A", "B", "C"):
                    has_seg = True
                ohm_val = cls._parse_finite_ohm(it.get("ResultValue"))
                parsed_rows.append((c_lbl, r_num, seg, ohm_val))

            # Map Right 8..11 -> physical lead slots 0..3 when 4-level lead
            shift_eight = bool(
                rings_seen and min(rings_seen) >= 8 and max(rings_seen) <= 11
            )

            # Summarize bipolar pairs involving each physical contact slot
            bi_by_slot: dict[str, list[float]] = {}
            for it in flat_items:
                if it.get("Hemisphere") != hemi or it.get("Type") != "Bipolar":
                    continue
                b_val = cls._parse_finite_ohm(it.get("ResultValue"))
                if not np.isfinite(b_val):
                    continue
                for e_key in ("Electrode1", "Electrode2"):
                    rn_b, sg_b = cls._parse_contact_ring_seg(
                        str(it.get(e_key) or "")
                    )
                    if rn_b is None:
                        continue
                    pr_b = (rn_b - 8) if (shift_eight and rn_b >= 8) else rn_b
                    bi_by_slot.setdefault(f"{pr_b}{sg_b}", []).append(
                        float(b_val)
                    )

            active_cathodes = dict(clin_h.get("active_contacts") or {})
            anode_contacts = dict(clin_h.get("anode_contacts") or {})

            contacts_list = []
            valid_ohms: list[float] = []
            n_nom, n_elev, n_crit = 0, 0, 0
            for c_lbl, r_num, seg, ohm_val in parsed_rows:
                if r_num is not None:
                    phys_ring = (r_num - 8) if shift_eight else r_num
                    slot = f"{phys_ring}{seg}"
                    hemi_lbl = f"{r_num}{seg}"
                    disp = f"{slot} ({hemi_lbl})" if shift_eight else slot
                else:
                    slot = cls._normalize_electrode_label(c_lbl)
                    hemi_lbl = slot
                    disp = slot
                zone = cls._classify_ohm_zone(ohm_val, short_ohm=short_thr)
                if np.isfinite(ohm_val):
                    valid_ohms.append(float(ohm_val))
                    n_valid_mono += 1
                if zone == "nominal":
                    n_nom += 1
                elif zone == "elevated":
                    n_elev += 1
                    flagged_elevated.append(f"{hemi} {slot} ({ohm_val:,.0f} Ω)")
                elif zone in ("short", "high"):
                    n_crit += 1
                    if zone == "short":
                        short_thrs_triggered.append(int(short_thr))
                    tag = "short" if zone == "short" else "high"
                    flagged_critical.append(
                        f"{hemi} {slot} ({ohm_val:,.0f} Ω {tag})"
                    )
                base_ohm = (
                    (baseline_mono_map or {}).get((hemi, slot))
                    if baseline_mono_map
                    else None
                )
                delta_v1 = (
                    float(ohm_val - base_ohm)
                    if (
                        base_ohm is not None
                        and np.isfinite(ohm_val)
                        and np.isfinite(base_ohm)
                    )
                    else None
                )
                bi_vals = bi_by_slot.get(slot, [])
                if bi_vals:
                    bi_summary = (
                        f"{len(bi_vals)} pairs · "
                        f"{min(bi_vals):,.0f}–{max(bi_vals):,.0f} Ω"
                    )
                else:
                    bi_summary = "No bipolar pairs recorded"

                if slot in active_cathodes:
                    amp_ma = active_cathodes.get(slot)
                    therapy_role = (
                        f"Cathode (−) · {amp_ma:.1f} mA"
                        if isinstance(amp_ma, (int, float))
                        else "Cathode (−)"
                    )
                    is_stim = True
                elif slot in anode_contacts:
                    therapy_role = "Anode (+)"
                    is_stim = False
                else:
                    therapy_role = "Passive"
                    is_stim = False

                contacts_list.append(
                    {
                        "slot": slot,
                        "hemi_label": hemi_lbl,
                        "display": disp,
                        "raw_label": c_lbl,
                        "ohm": float(ohm_val) if np.isfinite(ohm_val) else None,
                        "zone": zone,
                        "delta_vs_v1": delta_v1,
                        "bipolar_count": len(bi_vals),
                        "bipolar_summary": bi_summary,
                        "therapy_role": therapy_role,
                        "is_stim_cathode": is_stim,
                    }
                )

            contacts_list.sort(
                key=lambda d, h=hemi: cls._electrode_sort_key(
                    f"{h} {d['slot']}"
                )
            )
            is_dir_meta = l_meta_h.get("is_directional")
            is_dir_eff = (
                bool(is_dir_meta) if is_dir_meta is not None else has_seg
            )
            tip_off = (
                8
                if (shift_eight or int(clin_h.get("tip_offset") or 0) == 8)
                else 0
            )
            default_model = (
                "1-3-3-1 Directional Lead"
                if is_dir_eff
                else "4-Ring Omnidirectional Lead"
            )
            lead_model_lbl = str(
                l_meta_h.get("mcr_label")
                or clin_h.get("model")
                or default_model
            )
            d_mm_val = next(
                (
                    float(v)
                    for raw_d in (
                        l_meta_h.get("center_pitch_mm"),
                        clin_h.get("d_mm"),
                    )
                    for v in (cls.parse_finite_ohm(raw_d),)
                    if np.isfinite(v) and v > 0.0
                ),
                2.0,
            )
            hemi_out[hemi] = {
                "contacts": contacts_list,
                "is_directional": is_dir_eff,
                "lead_model": lead_model_lbl,
                "target": str(clin_h.get("target") or ""),
                "d_mm": d_mm_val,
                "tip_offset": tip_off,
                "ins_port_label": ("Port 8–11" if tip_off == 8 else "Port 0–3"),
                "active_contacts": active_cathodes,
                "anode_contacts": anode_contacts,
                "short_ohm_threshold": short_thr,
                "min_ohm": min(valid_ohms) if valid_ohms else None,
                "max_ohm": max(valid_ohms) if valid_ohms else None,
                "n_total": len(contacts_list),
                "n_nominal": n_nom,
                "n_elevated": n_elev,
                "n_critical": n_crit,
            }

        lead_short_thr = max(
            (
                _safe_short_thr(lm, 250)
                for lm in lm_map.values()
                if isinstance(lm, dict)
            ),
            default=250,
        )

        # Inspect Monopolar items with missing/non-standard Hemisphere labels
        flagged_other_mono: list[str] = []
        for it in flat_items:
            if it.get("Type") != "Monopolar" or it.get("Hemisphere") in (
                "Left",
                "Right",
            ):
                continue
            u_ohm = cls._parse_finite_ohm(it.get("ResultValue"))
            if not np.isfinite(u_ohm):
                continue
            n_valid_mono += 1
            e1_u = str(it.get("Electrode1") or "")
            e2_u = str(it.get("Electrode2") or "")
            c_u = e2_u if "case" in e1_u.lower() else e1_u
            h_u = str(it.get("Hemisphere") or "?")
            z_u = cls._classify_ohm_zone(u_ohm, short_ohm=float(lead_short_thr))
            if z_u in ("short", "high"):
                if z_u == "short":
                    short_thrs_triggered.append(lead_short_thr)
                lbl_u = f"{h_u} {c_u} ({u_ohm:,.0f} Ω {z_u})"
                flagged_critical.append(lbl_u)
                flagged_other_mono.append(lbl_u)
            elif z_u == "elevated":
                flagged_elevated.append(f"{h_u} {c_u} ({u_ohm:,.0f} Ω)")

        # Also inspect bipolar pairs if firmware flagged without monopolar hit
        bi_flags: list[str] = []
        for it in flat_items:
            if it.get("Type") != "Bipolar":
                continue
            b_ohm = cls._parse_finite_ohm(it.get("ResultValue"))
            if not np.isfinite(b_ohm):
                continue
            n_valid_bi += 1
            b_short_thr = float(
                _safe_short_thr(
                    lm_map.get(it.get("Hemisphere")), lead_short_thr
                )
            )
            b_zone = cls._classify_ohm_zone(b_ohm, short_ohm=b_short_thr)
            if b_zone in ("short", "high"):
                if b_zone == "short":
                    short_thrs_triggered.append(int(b_short_thr))
                bi_flags.append(
                    f"{it.get('Hemisphere') or '?'} {it.get('Electrode1')}–"
                    f"{it.get('Electrode2')} ({b_ohm:,.0f} Ω)"
                )

        raw_code = clean_enum_token(raw_status, "")
        fw_check = raw_code not in ("", "OK", "NORMAL", "NOMINAL")
        short_thr_txt = (
            max(short_thrs_triggered)
            if short_thrs_triggered
            else lead_short_thr
        )

        if flagged_critical or bi_flags:
            n_tot_crit = len(flagged_critical) + len(bi_flags)
            severity = "critical"
            badge_label = (
                f"Attention Needed · {n_tot_crit} "
                f"{'Contact' if n_tot_crit == 1 else 'Contacts'}"
            )
            items_txt = ", ".join((flagged_critical + bi_flags)[:4])
            summary_note = (
                f"Out-of-range contact impedance detected on {items_txt}. "
                "Verify active stimulation and sensing montage avoids "
                f"short (<{short_thr_txt} Ω) or open (>4,000 Ω) circuits."
            )
        elif flagged_elevated:
            n_el = len(flagged_elevated)
            severity = "elevated"
            badge_label = (
                f"Elevated Watch · {n_el} "
                f"{'Contact' if n_el == 1 else 'Contacts'}"
            )
            items_txt = ", ".join(flagged_elevated[:4])
            summary_note = (
                f"Elevated tissue-capsule impedance (3,000–4,000 Ω) on "
                f"{items_txt}. Safe to monitor when unused; Percept™ "
                "firmware flags contacts above 3,000 Ω for review."
            )
        elif fw_check:
            severity = "elevated"
            badge_label = "Check Contacts · Firmware Flag"
            if n_valid_mono > 0:
                summary_note = (
                    "Device diagnostic reported a contact review flag, though "
                    f"loaded monopolar contacts are within {short_thr_txt}"
                    "–3,000 Ω."
                )
            else:
                summary_note = (
                    "Device diagnostic reported a contact review flag "
                    "(no numeric monopolar contact impedances recorded)."
                )
        elif n_valid_mono == 0 and n_valid_bi == 0:
            severity = "nominal"
            badge_label = "No Measurements Recorded"
            summary_note = (
                "No numeric electrode impedance measurements recorded in "
                "this visit."
            )
        else:
            severity = "nominal"
            badge_label = "All Contacts Nominal"
            summary_note = (
                "All tested monopolar and bipolar contacts are within the "
                f"nominal clinical operating range ({short_thr_txt}–3,000 Ω)."
            )

        return {
            "severity": severity,
            "badge_label": badge_label,
            "firmware_flag": "Check Contact" if fw_check else "Nominal",
            "summary_note": summary_note,
            "hemispheres": hemi_out,
            "n_valid_monopolar": n_valid_mono,
            "n_valid_bipolar": n_valid_bi,
            "short_ohm_threshold": int(short_thr_txt),
            "flagged_bipolar": list(bi_flags),
            "flagged_other_monopolar": list(flagged_other_mono),
        }

    @classmethod
    def process_impedance_data(cls, raw_data, **unused_kwargs) -> dict:
        """Organize monopolar and bipolar electrode impedances into matrices.

        Supports both single-session and multi-JSON longitudinal visit lists
        with hardware integrity triage in Ohms (`Ω`) and test current (`mA`):
          - Preserves every visit independently in `visits` (`SessionDate`,
            `SourceFiles`, `ImpedanceStatus`, `TestCurrentMA` in mA,
            `matrix_data` in Ohm, `electrodes`, and `clinical_triage`) without
            overwriting earlier visits.
          - Builds `longitudinal_rows` comparing monopolar contact impedances
            (Ohm) across visits and flagging short (`< 250 Ohm`) or high / open
            (`> 4,000` / `> 10,000 Ohm`) circuits.
          - Populates top-level `matrix_data`, `electrodes`, `ImpedanceStatus`,
            and `TestCurrentMA` from the most recent visit for compatibility.

        Args:
            raw_data (list): List of parsed Medtronic `Impedance` visit
                dictionaries containing hemisphere `Monopolar` and `Bipolar`
                measurements in Ohm and `TestCurrentMA` in mA.
            **unused_kwargs (Any): Ignored keyword arguments for API
                compatibility (supports optional `raw_json` dict for lead
                geometry and active clinical contact context).

        Returns:
            Dictionary containing latest-visit `matrix_data` (`pd.DataFrame` in
            Ohm), `electrodes`, `ImpedanceStatus`, `TestCurrentMA` (mA),
            `clinical_triage`, multi-visit `visits`, `longitudinal_rows`, and
            optional `lead_metadata` (or `{}` when `raw_data` is empty).
        """
        if not raw_data or not isinstance(raw_data, list):
            return {}

        raw_json = unused_kwargs.get("raw_json")
        lead_meta = cls._extract_lead_metadata_from_json(raw_json)
        clin_ctx = (
            cls._extract_active_clinical_contacts(raw_json)
            if isinstance(raw_json, dict)
            else {}
        )
        hemis = ["Left", "Right"]
        types = ["Monopolar", "Bipolar"]
        visits = []
        longitudinal_rows = []
        global_electrodes_set = set()
        baseline_mono_map: dict[tuple[str, str], float] = {}

        for v_idx, entry in enumerate(raw_data):
            if not isinstance(entry, dict):
                continue
            raw_v_st = entry.get("ImpedanceStatus")
            v_status = raw_v_st.strip() if isinstance(raw_v_st, str) else ""
            tc_f = cls.parse_finite_ohm(entry.get("TestCurrentMA"))
            v_current: Any = (
                float(tc_f) if (np.isfinite(tc_f) and tc_f > 0.0) else ""
            )
            v_session_dt = next(
                (
                    cand.strip()
                    for cand in (
                        entry.get("_session_date"),
                        entry.get("SessionDate"),
                        entry.get("DateTime"),
                    )
                    if isinstance(cand, str) and cand.strip()
                ),
                "",
            )
            v_src_files = entry.get("_source_files", [])
            if isinstance(v_src_files, list):
                v_src_str = ", ".join(str(s) for s in v_src_files if s)
            else:
                v_src_str = str(v_src_files or "")

            short_dt = (
                v_session_dt.replace("T", " ").replace(".000Z", "Z")
                if v_session_dt
                else f"Visit #{v_idx + 1}"
            )
            if v_src_str and v_session_dt:
                v_label = f"Visit #{v_idx + 1}: {short_dt} ({v_src_str})"
            elif v_session_dt:
                v_label = f"Visit #{v_idx + 1}: {short_dt}"
            elif v_src_str:
                v_label = f"Visit #{v_idx + 1} ({v_src_str})"
            else:
                v_label = f"Visit #{v_idx + 1}"

            flat = []
            hemispheres = entry.get("Hemisphere", [])
            if isinstance(hemispheres, list):
                for hemi in hemispheres:
                    if not isinstance(hemi, dict):
                        continue
                    raw_h_str = str(hemi.get("Hemisphere") or "")
                    raw_h_u = raw_h_str.upper()
                    hemi_name = (
                        "Left"
                        if "LEFT" in raw_h_u
                        else (
                            "Right"
                            if "RIGHT" in raw_h_u
                            else raw_h_str.rsplit(".", maxsplit=1)[-1]
                        )
                    )
                    session_imp = hemi.get("SessionImpedance", {})
                    if not isinstance(session_imp, dict):
                        continue
                    for imp_type in types:
                        imp_list = session_imp.get(imp_type, [])
                        if not isinstance(imp_list, list):
                            continue
                        for imp in imp_list:
                            if not isinstance(imp, dict):
                                continue
                            e1_raw = (
                                str(imp.get("Electrode1") or "")
                                .rsplit(".", maxsplit=1)[-1]
                                .replace("_", " ")
                            )
                            e2_raw = (
                                str(imp.get("Electrode2") or "")
                                .rsplit(".", maxsplit=1)[-1]
                                .replace("_", " ")
                            )
                            e1 = cls._normalize_electrode_label(e1_raw)
                            e2 = cls._normalize_electrode_label(e2_raw)
                            r_val = imp.get("ResultValue", None)
                            flat.append(
                                {
                                    "Hemisphere": hemi_name,
                                    "Type": imp_type,
                                    "Electrode1": e1,
                                    "Electrode2": e2,
                                    "ResultValue": r_val,
                                }
                            )
                            if imp_type == "Monopolar":
                                contact_lbl = e2 if "CASE" in e1.upper() else e1
                                clean_lbl = contact_lbl.replace(
                                    "ElectrodeDef.", ""
                                ).replace(" ", "_")
                                contact_short = cls._normalize_electrode_label(
                                    cls.transform_channel(clean_lbl)
                                )
                                raw_st_code = clean_enum_token(v_status, "OK")
                                status_short = (
                                    "Nominal"
                                    if raw_st_code.upper() in ("", "OK")
                                    else (
                                        "Check Contact"
                                        if raw_st_code.upper() == "INVESTIGATE"
                                        else raw_st_code.title()
                                    )
                                )
                                r_clean = cls._parse_finite_ohm(r_val)
                                longitudinal_rows.append(
                                    {
                                        "Visit": f"Visit #{v_idx + 1}",
                                        "Session Date": short_dt,
                                        "Source File": v_src_str or "—",
                                        "Hemisphere": hemi_name,
                                        "Contact": contact_short or contact_lbl,
                                        "Impedance (Ω)": (
                                            r_clean
                                            if np.isfinite(r_clean)
                                            else None
                                        ),
                                        "Status": status_short,
                                        "Test Current (mA)": v_current,
                                    }
                                )

            raw_st_code = clean_enum_token(v_status, "OK")
            if not flat and raw_st_code in ("", "OK", "NORMAL", "NOMINAL"):
                continue

            elec_set = set()
            grouped_entries: dict[tuple[str, str], list] = {}
            for item in flat:
                e1 = item["Electrode1"]
                e2 = item["Electrode2"]
                elec_set.add(e1)
                elec_set.add(e2)
                grouped_entries.setdefault(
                    (str(item["Hemisphere"]), str(item["Type"])), []
                ).append((e2, e1, item["ResultValue"]))

            v_electrodes = sorted(elec_set, key=cls._electrode_sort_key)
            global_electrodes_set.update(v_electrodes)
            elec_idx = {e: idx for idx, e in enumerate(v_electrodes)}
            n_e = len(v_electrodes)

            v_matrix_data = {}
            for hemi in hemis:
                for imp_type in types:
                    sub_items = grouped_entries.get((hemi, imp_type))
                    if not sub_items:
                        continue
                    mat_arr = np.full((n_e, n_e), np.nan, dtype=float)
                    for e2, e1, r_val_raw in sub_items:
                        mat_arr[elec_idx[e2], elec_idx[e1]] = (
                            cls._parse_finite_ohm(r_val_raw)
                        )
                    v_matrix_data[f"{hemi}_{imp_type}"] = pd.DataFrame(
                        mat_arr,
                        index=v_electrodes,
                        columns=v_electrodes,
                        dtype=float,
                    )

            triage = cls._build_visit_clinical_triage(
                flat,
                raw_status=v_status,
                lead_meta=lead_meta,
                baseline_mono_map=baseline_mono_map or None,
                clin_ctx=clin_ctx,
            )
            if not baseline_mono_map:
                for h_nm, h_info in triage["hemispheres"].items():
                    for c_item in h_info.get("contacts", []):
                        if c_item.get("ohm") is not None:
                            baseline_mono_map[(h_nm, c_item["slot"])] = float(
                                c_item["ohm"]
                            )

            v_label_human = f"{v_label} — {triage['badge_label']}"
            visits.append(
                {
                    "visit_idx": v_idx + 1,
                    "label": v_label_human,
                    "SessionDate": v_session_dt,
                    "SourceFile": v_src_str,
                    "ImpedanceStatus": v_status,
                    "TestCurrentMA": v_current,
                    "matrix_data": v_matrix_data,
                    "electrodes": v_electrodes,
                    "clinical_triage": triage,
                }
            )

        if not visits:
            return {}

        latest_visit = visits[-1]
        out_dict = {
            "matrix_data": latest_visit["matrix_data"],
            "electrodes": (
                sorted(global_electrodes_set, key=cls._electrode_sort_key)
                if global_electrodes_set
                else latest_visit["electrodes"]
            ),
            "ImpedanceStatus": latest_visit["ImpedanceStatus"],
            "TestCurrentMA": latest_visit["TestCurrentMA"],
            "clinical_triage": latest_visit["clinical_triage"],
            "visits": visits,
            "longitudinal_rows": longitudinal_rows,
        }
        if lead_meta:
            out_dict["lead_metadata"] = lead_meta
        return out_dict

    @classmethod
    def filter_group_history(
        cls, raw_data, selected_records: pd.DataFrame
    ) -> list:
        """Filter group history data by matching `SessionDate` to selection."""
        if selected_records is None or selected_records.empty:
            return []

        filtered_data = []
        for _, sel in selected_records.iterrows():
            sel_datetime = sel["Date Time"]
            for rec in raw_data:
                if rec.get("SessionDate") == sel_datetime:
                    filtered_data.append(
                        {
                            "SessionDate": sel_datetime,
                            "Groups": rec.get("Groups", []),
                        }
                    )

        return cls.prepare_group_history_plot_data(filtered_data)

    @staticmethod
    def prepare_group_history_plot_data(filtered_data) -> list:
        """Prepare group history PSD snapshots per `SensingChannel`."""
        plot_data = []
        for session in filtered_data or []:
            if not isinstance(session, dict):
                continue
            session_date = session.get("SessionDate")
            raw_groups = session.get("Groups")
            groups = raw_groups if isinstance(raw_groups, list) else []
            for group in groups:
                if not isinstance(group, dict):
                    continue
                group_id = clean_enum_token(group.get("GroupId"))
                raw_ps = group.get("ProgramSettings")
                prog_settings = raw_ps if isinstance(raw_ps, dict) else {}
                raw_sc = prog_settings.get("SensingChannel")
                sensing_channels = raw_sc if isinstance(raw_sc, list) else []
                for sc in sensing_channels:
                    if not isinstance(sc, dict):
                        continue
                    hemi = clean_enum_token(
                        sc.get("HemisphereLocation")
                    ).capitalize()
                    raw_ch_sc = sc.get("Channel")
                    channel = (
                        raw_ch_sc.strip() if isinstance(raw_ch_sc, str) else ""
                    )
                    raw_ss = sc.get("SensingSetup")
                    sensing_setup = raw_ss if isinstance(raw_ss, dict) else {}
                    raw_cs = sensing_setup.get("ChannelSignalResult")
                    chan_sig = raw_cs if isinstance(raw_cs, dict) else {}
                    freq = chan_sig.get("SignalFrequencies", [])
                    psd = chan_sig.get("SignalPsdValues", [])
                    if freq and psd:
                        grp_short = group_id.rsplit(".", maxsplit=1)[-1]
                        ch_short = channel.rsplit(".", maxsplit=1)[-1]
                        plot_data.append(
                            {
                                "DateTime": session_date,
                                "GroupId": grp_short,
                                "Hemisphere": hemi,
                                "Channel": ch_short,
                                "Frequency": freq,
                                "FFTBinData": psd,
                                "EventName": ch_short,
                                "EventID": grp_short,
                            }
                        )
        return plot_data

    @classmethod
    def compute_longitudinal_session_delta(
        cls,
        raw_json: dict | None = None,
        impedance_data: dict | list | None = None,
    ) -> dict:
        """Compute longitudinal impedance and Initial-to-Final therapy deltas.

        Summarizes cross-visit hardware stability and within-session programming
        changes per hemisphere:
          1. **Monopolar Impedance Delta**: Compares earliest vs. latest visit
             monopolar impedances (Ohm / `Ω`), flagging contacts with
             `|dZ| >= 500 Ohm`, `Z > 4,000 Ohm`, or `Z < short_ohm_threshold`
             (typically `250 Ohm`).
          2. **Therapy & BrainSense Programming Delta**: Computes Initial vs.
             Final active group amplitude (`delta_amp_ma` in mA), BrainSense
             sensing FOI (`delta_foi_hz` in Hz), pulse width (`pw_us` in µs),
             and stimulation rate (`rate_hz` in Hz), alongside `lead_metadata`.

        Args:
            raw_json: Optional parsed Medtronic session dictionary providing
                `LeadConfiguration` and `Groups` (`Initial` and `Final` therapy
                settings in mA, µs, and Hz).
            impedance_data: Optional structured impedance dictionary mapping
                `"Monopolar"` -> hemisphere -> timestamp -> contact Ohm values.

        Returns:
            Dictionary containing `has_multi_visit_impedance` (`bool`),
            `impedance_deltas` (list of per-contact Ohm change dicts),
            `flagged_impedance_contacts`, `therapy_deltas` (per-hemisphere mA,
            Hz, and µs deltas), and physical `lead_metadata`.
        """
        lead_metadata = cls._extract_lead_metadata_from_json(raw_json)
        z_deltas = []
        flagged_contacts = []
        flagged_bipolar: list[str] = []
        impedance_safety_alerts: list[str] = []
        tested_monopolar_contacts = 0
        tested_bipolar_contacts = 0
        has_multi_visit_z = False

        if isinstance(impedance_data, list):
            impedance_data = cls.process_impedance_data(
                impedance_data, raw_json=raw_json
            )

        if isinstance(impedance_data, dict):
            imp_src = (
                impedance_data["impedance_plot_data"]
                if isinstance(impedance_data.get("impedance_plot_data"), dict)
                else impedance_data
            )
            if not lead_metadata:
                cand_lm = imp_src.get("lead_metadata") or impedance_data.get(
                    "lead_metadata"
                )
                if isinstance(cand_lm, dict):
                    lead_metadata = cand_lm
            latest_ct = (
                imp_src.get("clinical_triage")
                if isinstance(imp_src.get("clinical_triage"), dict)
                else None
            )
            hemi_visit_series: dict[str, list[tuple[str, dict]]] = {
                "Left": [],
                "Right": [],
            }
            mono_dict = imp_src.get("Monopolar")
            if isinstance(mono_dict, dict):
                for hemi in ("Left", "Right"):
                    h_dates = mono_dict.get(hemi, {})
                    if isinstance(h_dates, dict) and h_dates:
                        hemi_visit_series[hemi] = [
                            (str(dt_k), h_dates.get(dt_k) or {})
                            for dt_k in sorted(h_dates.keys())
                        ]
            elif isinstance(imp_src.get("visits"), list):
                for idx_v, v_obj in enumerate(imp_src["visits"]):
                    if not isinstance(v_obj, dict):
                        continue
                    v_dt = str(
                        v_obj.get("SessionDate") or f"Visit #{idx_v + 1}"
                    )
                    v_ct = v_obj.get("clinical_triage")
                    if isinstance(v_ct, dict):
                        latest_ct = v_ct
                        ct_h = v_ct.get("hemispheres") or {}
                    else:
                        ct_h = {}
                    for hemi in ("Left", "Right"):
                        c_rows = (ct_h.get(hemi) or {}).get("contacts") or []
                        c_map = {
                            str(c["slot"]): c.get("ohm")
                            for c in c_rows
                            if isinstance(c, dict) and c.get("slot") is not None
                        }
                        if c_map:
                            hemi_visit_series[hemi].append((v_dt, c_map))

            if isinstance(latest_ct, dict):
                tested_bipolar_contacts = int(
                    latest_ct.get("n_valid_bipolar") or 0
                )
                flagged_bipolar.extend(
                    str(bf)
                    for bf in (latest_ct.get("flagged_bipolar") or [])
                    if bf
                )
                flagged_contacts.extend(
                    str(mf)
                    for mf in (latest_ct.get("flagged_other_monopolar") or [])
                    if mf
                )
                if (
                    latest_ct.get("severity") == "critical"
                    or latest_ct.get("firmware_flag") == "Check Contact"
                ):
                    al_note = str(
                        latest_ct.get("summary_note")
                        or latest_ct.get("badge_label")
                        or "Contact impedance alert"
                    ).strip()
                    impedance_safety_alerts.append(al_note)

            for hemi in ("Left", "Right"):
                v_list = hemi_visit_series[hemi]
                if not v_list:
                    continue
                raw_hm_meta = lead_metadata.get(hemi)
                ct_hemis = (
                    latest_ct.get("hemispheres")
                    if isinstance(latest_ct, dict)
                    else None
                )
                raw_ct_h = (
                    ct_hemis.get(hemi) if isinstance(ct_hemis, dict) else None
                )
                cand_sthr = cls._parse_finite_ohm(
                    raw_hm_meta.get("short_ohm_threshold")
                    if isinstance(raw_hm_meta, dict)
                    else None
                )
                if not (np.isfinite(cand_sthr) and int(cand_sthr) > 0):
                    cand_sthr = cls._parse_finite_ohm(
                        raw_ct_h.get("short_ohm_threshold")
                        if isinstance(raw_ct_h, dict)
                        else None
                    )
                short_thr = (
                    int(cand_sthr)
                    if np.isfinite(cand_sthr) and int(cand_sthr) > 0
                    else 250
                )
                first_dt, first_map = v_list[0]
                latest_dt, latest_map = v_list[-1]
                hemi_multi = len(v_list) >= 2
                if hemi_multi:
                    has_multi_visit_z = True
                for c_key, z_now in latest_map.items():
                    z_prev = first_map.get(c_key)
                    c_short = (
                        str(c_key)
                        .replace("Monopolar ", "")
                        .rsplit("_", maxsplit=1)[-1]
                    )
                    z_now_f = cls._parse_finite_ohm(z_now)
                    if np.isfinite(z_now_f):
                        tested_monopolar_contacts += 1
                        if z_now_f > 4000 or z_now_f < short_thr:
                            flagged_contacts.append(
                                f"{hemi} {c_short} ({z_now_f:,.0f} Ω)"
                            )
                        z_prev_f = cls._parse_finite_ohm(z_prev)
                        if hemi_multi and np.isfinite(z_prev_f):
                            dz = float(z_now_f - z_prev_f)
                            z_deltas.append(
                                {
                                    "hemisphere": hemi,
                                    "contact": c_short,
                                    "first_date": first_dt,
                                    "latest_date": latest_dt,
                                    "z_first_ohm": z_prev_f,
                                    "z_latest_ohm": z_now_f,
                                    "delta_ohm": dz,
                                    "is_significant": (
                                        abs(dz) >= 500.0 or z_now_f > 4000.0
                                    ),
                                }
                            )
            if isinstance(latest_ct, dict):
                tested_monopolar_contacts = max(
                    tested_monopolar_contacts,
                    int(latest_ct.get("n_valid_monopolar") or 0),
                )

        # Compare Initial vs Final active group settings in raw_json
        therapy_deltas = {}
        if isinstance(raw_json, dict):
            groups_obj = raw_json.get("Groups", {})
            if isinstance(groups_obj, dict):

                def _extract_active_grp_hemi(stage_list: list) -> dict:
                    if not isinstance(stage_list, list) or not stage_list:
                        return {}
                    has_active_flag = any(
                        isinstance(g, dict)
                        and ("Active" in g or "ActiveGroup" in g)
                        for g in stage_list
                    )
                    act_grps = [
                        g
                        for g in stage_list
                        if isinstance(g, dict)
                        and (g.get("Active") or g.get("ActiveGroup"))
                    ]
                    if act_grps:
                        grp = act_grps[0]
                    elif not has_active_flag and isinstance(
                        stage_list[0], dict
                    ):
                        grp = stage_list[0]
                    else:
                        return {}
                    gid = clean_enum_token(grp.get("GroupId"), "?")
                    ps = (
                        grp.get("ProgramSettings", {})
                        if isinstance(grp.get("ProgramSettings"), dict)
                        else {}
                    )

                    def _clean_pos_param(raw_v: Any) -> int | float | None:
                        f_v = cls.parse_finite_ohm(raw_v)
                        if not (np.isfinite(f_v) and f_v > 0.0):
                            return None
                        return (
                            int(f_v) if float(f_v).is_integer() else float(f_v)
                        )

                    out = {}
                    for h_key in ("LeftHemisphere", "RightHemisphere"):
                        h_lbl = "Left" if "Left" in h_key else "Right"
                        h_obj = ps.get(h_key, {})
                        if isinstance(h_obj, dict):
                            progs = h_obj.get("Programs", [])
                            if (
                                isinstance(progs, list)
                                and progs
                                and isinstance(progs[0], dict)
                            ):
                                p0 = progs[0]
                                pw_p = _clean_pos_param(
                                    p0.get("PulseWidthInMicroSecond")
                                ) or _clean_pos_param(
                                    p0.get("PulseWidthInMicroSeconds")
                                )
                                out[h_lbl] = {
                                    "group_id": gid,
                                    "amp_ma": p0.get("AmplitudeInMilliAmps"),
                                    "pw_us": pw_p,
                                    "rate_hz": (
                                        _clean_pos_param(p0.get("RateInHertz"))
                                        or _clean_pos_param(
                                            ps.get("RateInHertz")
                                        )
                                    ),
                                    "foi_hz": None,
                                }
                    raw_sc = ps.get("SensingChannel")
                    for sc in raw_sc if isinstance(raw_sc, list) else ():
                        if not isinstance(sc, dict):
                            continue
                        loc_str = str(sc.get("HemisphereLocation", ""))
                        h_lbl = (
                            "Left"
                            if "Left" in loc_str
                            else ("Right" if "Right" in loc_str else "")
                        )
                        if h_lbl:
                            ss = (
                                sc.get("SensingSetup", {})
                                if isinstance(sc.get("SensingSetup"), dict)
                                else {}
                            )
                            if h_lbl not in out:
                                pw_sc = _clean_pos_param(
                                    sc.get("PulseWidthInMicroSecond")
                                ) or _clean_pos_param(
                                    sc.get("PulseWidthInMicroSeconds")
                                )
                                out[h_lbl] = {
                                    "group_id": gid,
                                    "amp_ma": sc.get(
                                        "SuspendAmplitudeInMilliAmps"
                                    ),
                                    "pw_us": pw_sc,
                                    "rate_hz": (
                                        _clean_pos_param(sc.get("RateInHertz"))
                                        or _clean_pos_param(
                                            ps.get("RateInHertz")
                                        )
                                    ),
                                    "foi_hz": None,
                                }
                            out[h_lbl]["foi_hz"] = ss.get("FrequencyInHertz")
                    return out

                init_map = _extract_active_grp_hemi(
                    groups_obj.get("Initial") or []
                )
                fin_map = _extract_active_grp_hemi(
                    groups_obj.get("Final") or []
                )
                for hemi in ("Left", "Right"):
                    i_h = init_map.get(hemi, {})
                    f_h = fin_map.get(hemi, {})
                    if i_h or f_h:
                        a0 = cls._parse_finite_ohm(i_h.get("amp_ma"))
                        a1 = cls._parse_finite_ohm(f_h.get("amp_ma"))
                        f0 = cls._parse_finite_ohm(i_h.get("foi_hz"))
                        f1 = cls._parse_finite_ohm(f_h.get("foi_hz"))
                        a0_ok = float(a0) if np.isfinite(a0) else None
                        a1_ok = float(a1) if np.isfinite(a1) else None
                        f0_ok = float(f0) if np.isfinite(f0) else None
                        f1_ok = float(f1) if np.isfinite(f1) else None
                        d_amp = (
                            (a1_ok - a0_ok)
                            if (a0_ok is not None and a1_ok is not None)
                            else None
                        )
                        d_foi = (
                            (f1_ok - f0_ok)
                            if (f0_ok is not None and f1_ok is not None)
                            else None
                        )
                        therapy_deltas[hemi] = {
                            "initial_group": i_h.get("group_id", "—"),
                            "final_group": f_h.get("group_id", "—"),
                            "initial_amp_ma": a0_ok,
                            "final_amp_ma": a1_ok,
                            "delta_amp_ma": d_amp,
                            "initial_foi_hz": f0_ok,
                            "final_foi_hz": f1_ok,
                            "delta_foi_hz": d_foi,
                            "rate_hz": f_h.get("rate_hz") or i_h.get("rate_hz"),
                            "pw_us": f_h.get("pw_us") or i_h.get("pw_us"),
                        }

        return {
            "has_multi_visit_impedance": has_multi_visit_z,
            "impedance_deltas": z_deltas,
            "flagged_impedance_contacts": flagged_contacts,
            "flagged_bipolar_pairs": flagged_bipolar,
            "impedance_safety_alerts": impedance_safety_alerts,
            "tested_monopolar_contacts": tested_monopolar_contacts,
            "tested_bipolar_contacts": tested_bipolar_contacts,
            "therapy_deltas": therapy_deltas,
            "lead_metadata": lead_metadata,
        }

    @classmethod
    def generate_clinical_emr_note_summary(
        cls,
        model=None,
        export_context: dict | None = None,
        clinician_notes: str = "",
        ui_state: dict | None = None,
    ) -> dict:
        """Generate structured hospital EMR / clinical progress note summary.

        Produces Epic / Cerner / Orbis compatible plain-text synthesizing:
          1. Patient, Neurostimulator, Battery & Lead Configuration
          2. Electrode Impedance & Longitudinal Delta Alerts
          3. Active Therapy & Initial -> Final Programming Delta
          4. Monopolar Contact Review (MCR), Fractional Current Steering
             (% Split), and Recommended 5 Hz BrainSense FOI
          5. Chronic LFP Timeline & BrainSense Streaming Summary
          6. Clinician Assessment & Plan
        """
        pat_info = getattr(model, "patient_info", {}) or {}
        dev_info = getattr(model, "dev_info", {}) or {}
        akku_info = getattr(model, "_akku_info", {}) or {}
        lead_info = getattr(model, "_lead_config_info", {}) or {}
        raw_json = getattr(model, "_json_data", {}) or {}
        raw_precomp = (
            export_context.get("precomputed_plot_data")
            if isinstance(export_context, Mapping)
            else None
        )
        precomp = raw_precomp if isinstance(raw_precomp, Mapping) else {}

        # Extract impedance summary
        raw_imp_pre = precomp.get("Impedance")
        imp_data = (
            raw_imp_pre if isinstance(raw_imp_pre, (dict, list)) else None
        )
        if (
            imp_data is None
            and model is not None
            and hasattr(model, "get_data")
        ):
            try:
                imp_data = model.get_data("Impedance")
            except (AttributeError, KeyError, ValueError, TypeError):
                imp_data = None
        long_delta = cls.compute_longitudinal_session_delta(
            raw_json=raw_json, impedance_data=imp_data
        )
        lead_meta = long_delta.get("lead_metadata", {})

        ui_map = ui_state if isinstance(ui_state, Mapping) else {}
        owner_ok = is_ui_state_owner_matching_model(ui_map, model)
        tz_off_min, tz_lbl = resolve_summary_timezone_info(
            model, export_context, ui_map if owner_ok else None
        )
        avail_mods, ev_counts = summarize_model_events_and_modalities(model)

        pat_name = (
            f"{pat_info.get('First Name', '')} "
            f"{pat_info.get('Last Name', '')}".strip()
            or "Anonymous Patient"
        )
        diag = pat_info.get("Diagnosis", "DBS Clinical Programming")
        raw_dt_cand = ""
        for cand_dt in (
            dev_info.get("Session Date"),
            raw_json.get("SessionDate") if isinstance(raw_json, dict) else None,
            dev_info.get("Device Date Time"),
        ):
            s_cand = cand_dt.strip() if isinstance(cand_dt, str) else ""
            if s_cand and s_cand.lower() not in ("unknown", "undefined", "n/a"):
                raw_dt_cand = s_cand
                break
        if raw_dt_cand:
            shifted_dt = shift_iso_timestamp_str(raw_dt_cand, tz_off_min)
            sess_dt = shifted_dt[:16] if "T" in raw_dt_cand else shifted_dt
        else:
            sess_dt = "N/A"
        dev_name = dev_info.get("Neurostimulator", "Medtronic Percept PC / RC")
        raw_batt_pct = akku_info.get("Battery Percentage")
        if raw_batt_pct is None or isinstance(raw_batt_pct, (bool, np.bool_)):
            batt_pct: Any = "N/A"
        elif isinstance(raw_batt_pct, (int, float, np.integer, np.floating)):
            batt_pct = (
                raw_batt_pct
                if np.isfinite(cls._parse_finite_ohm(raw_batt_pct))
                else "N/A"
            )
        else:
            batt_pct = raw_batt_pct
        if str(batt_pct).strip().lower() in ("", "unknown", "n/a"):
            bv_f = cls.parse_finite_ohm(akku_info.get("Battery Voltage"))
            if np.isfinite(bv_f):
                batt_pct = f"{bv_f:.2f} V"

        sep_line = "=" * 74
        lines_txt = [
            sep_line,
            "DBS & BRAINSENSE LFP CLINICAL PROGRAMMING SUMMARY NOTE",
            sep_line,
            f"Patient: {pat_name} | Diagnosis: {diag} | "
            f"Session Date: {sess_dt} ({tz_lbl})",
            f"Device: {dev_name} | Battery Status: {batt_pct}",
        ]
        if avail_mods:
            lines_txt.append("Recorded Modalities: " + " · ".join(avail_mods))
        if lead_info:
            lead_parts = [f"{k}: {v}" for k, v in lead_info.items() if v]
            if lead_parts:
                lines_txt.append(
                    "Lead Configuration: " + " | ".join(lead_parts)
                )
        for h_k, lm in (lead_meta or {}).items():
            if isinstance(lm, dict) and lm.get("is_wide_span_lead"):
                lines_txt.append(
                    f"Lead Geometry Note ({h_k}): {lm.get('display_name')} "
                    f"(contact={lm.get('contact_length_mm')} mm, "
                    f"spacing={lm.get('edge_spacing_mm')} mm, "
                    f"span={lm.get('active_span_mm')} mm wide-span lead)"
                )

        # Section 1: Impedance & Hardware Integrity
        lines_txt.append("")
        lines_txt.append("1. ELECTRODE IMPEDANCE & HARDWARE INTEGRITY:")
        flagged_z = long_delta["flagged_impedance_contacts"]
        flagged_bi = long_delta.get("flagged_bipolar_pairs") or []
        safety_z = long_delta.get("impedance_safety_alerts") or []
        n_mono_tested = int(long_delta.get("tested_monopolar_contacts") or 0)
        n_bi_tested = int(long_delta.get("tested_bipolar_contacts") or 0)
        emr_short_thr = max(
            (
                int(s_v)
                for lm in (lead_meta or {}).values()
                if isinstance(lm, dict)
                for s_v in (
                    cls.parse_finite_ohm(lm.get("short_ohm_threshold")),
                )
                if np.isfinite(s_v) and int(s_v) > 0
            ),
            default=250,
        )
        if flagged_z:
            flagged_str = ", ".join(flagged_z)
            lines_txt.append(
                "   - [ALERT] Flagged Monopolar Impedance "
                f"(>4,000 Ohm or Short): {flagged_str}"
            )
        if flagged_bi:
            lines_txt.append(
                "   - [ALERT] Flagged Bipolar Impedance "
                f"(>4,000 Ohm or Short): {', '.join(flagged_bi)}"
            )
        if not flagged_z and not flagged_bi:
            if safety_z:
                for al_z in safety_z:
                    lines_txt.append(f"   - [ALERT] {al_z}")
            elif n_mono_tested > 0:
                lines_txt.append(
                    "   - All tested monopolar contacts within normal clinical "
                    f"range ({emr_short_thr}-4,000 Ohm)."
                )
            elif n_bi_tested > 0:
                lines_txt.append(
                    "   - All tested bipolar pairs within normal clinical "
                    "range (no monopolar contacts recorded)."
                )
            else:
                lines_txt.append(
                    "   - No electrode impedance measurements recorded in this "
                    "session."
                )
        sig_z = [
            d for d in long_delta["impedance_deltas"] if d.get("is_significant")
        ]
        if sig_z:
            dz_str = ", ".join(
                f"{d['hemisphere']} {d['contact']} "
                f"({d['z_first_ohm']:.0f} -> {d['z_latest_ohm']:.0f} Ohm, "
                f"{d['delta_ohm']:+.0f} Ohm)"
                for d in sig_z[:6]
            )
            lines_txt.append(
                f"   - Longitudinal Impedance Shift (|dZ| >= 500 Ohm): {dz_str}"
            )

        # Section 2: Active Therapy & Initial -> Final Programming Delta
        lines_txt.append("")
        lines_txt.append("2. ACTIVE STIMULATION & SESSION PROGRAMMING DELTA:")
        t_deltas = long_delta.get("therapy_deltas", {})
        if t_deltas:
            for hemi, td in t_deltas.items():
                a_init = (
                    f"{td['initial_amp_ma']:.2f} mA"
                    if isinstance(td.get("initial_amp_ma"), (int, float))
                    else "OFF"
                )
                a_fin = (
                    f"{td['final_amp_ma']:.2f} mA"
                    if isinstance(td.get("final_amp_ma"), (int, float))
                    else "OFF"
                )
                d_a = (
                    f" ({td['delta_amp_ma']:+.2f} mA)"
                    if isinstance(td.get("delta_amp_ma"), (int, float))
                    else ""
                )
                foi_s = (
                    f" | BrainSense FOI: {td['final_foi_hz']:.2f} Hz"
                    if isinstance(td.get("final_foi_hz"), (int, float))
                    else ""
                )
                rate_s = (
                    f" | Rate: {td['rate_hz']} Hz" if td.get("rate_hz") else ""
                )
                pw_s = f" | PW: {td['pw_us']} us" if td.get("pw_us") else ""
                grp_lbl = td.get("final_group") or td.get("initial_group")
                lines_txt.append(
                    f"   - {hemi} Hemisphere (Group {grp_lbl}): "
                    f"Amplitude {a_init} -> {a_fin}{d_a}{pw_s}{rate_s}{foi_s}"
                )
        else:
            lines_txt.append(
                "   - No active stimulation group change recorded in this "
                "session JSON."
            )

        # Section 3: Monopolar Contact Review (MCR), Method Agreement & 5 Hz FOI
        lines_txt.append("")
        lines_txt.append(
            "3. LFP MONOPOLAR CONTACT REVIEW (MCR), AGREEMENT & 5 HZ FOI:"
        )
        mcr_res = None
        arch_mcr_list: list[dict] = []
        for k_pre, v_pre in sorted(precomp.items(), key=lambda kv: str(kv[0])):
            if k_pre == "archived_mcr" or not isinstance(v_pre, dict):
                continue
            arch_d = v_pre.get("archived_mcr_data")
            if isinstance(arch_d, dict) and "hemispheres" in arch_d:
                arch_mcr_list.append(arch_d)
            cand_m = v_pre.get("mcr_data") or v_pre.get("mcr_ranking")
            if (
                isinstance(cand_m, dict)
                and isinstance(cand_m.get("hemispheres"), dict)
                and cand_m["hemispheres"]
            ):
                if cand_m.get("archived_experimental_result"):
                    arch_mcr_list.append(cand_m)
                elif mcr_res is None:
                    mcr_res = cand_m
        if isinstance(precomp.get("mcr"), dict):
            for _, cand_m in sorted(
                precomp["mcr"].items(), key=lambda kv: str(kv[0])
            ):
                if (
                    isinstance(cand_m, dict)
                    and isinstance(cand_m.get("hemispheres"), dict)
                    and cand_m["hemispheres"]
                ):
                    if cand_m.get("archived_experimental_result"):
                        arch_mcr_list.append(cand_m)
                    elif mcr_res is None:
                        mcr_res = cand_m
        snap_arch_m = (
            (getattr(model, "snapshot_precomputed", None) or {}).get(
                "archived_mcr"
            )
            if getattr(model, "is_snapshot_mode", False)
            and isinstance(getattr(model, "snapshot_precomputed", None), dict)
            else None
        )
        for raw_am in (precomp.get("archived_mcr"), snap_arch_m):
            if isinstance(raw_am, dict):
                for _, v_am in sorted(
                    raw_am.items(), key=lambda kv: str(kv[0])
                ):
                    if isinstance(v_am, dict) and "hemispheres" in v_am:
                        arch_mcr_list.append(v_am)
        if (
            mcr_res is None
            and model is not None
            and hasattr(cls, "prepare_monopolar_review_ranking")
        ):
            try:
                raw_ext_recs = (
                    model.extract_unfiltered_mcr_timedomain_records()
                    if callable(
                        getattr(
                            model,
                            "extract_unfiltered_mcr_timedomain_records",
                            None,
                        )
                    )
                    else None
                )
                survey_recs = (
                    list(raw_ext_recs) if isinstance(raw_ext_recs, list) else []
                )
                if not survey_recs:
                    for mod_name in (
                        "BrainSense Survey",
                        "LFP Montage Time Domain",
                        "Indefinite Streaming",
                    ):
                        try:
                            recs = model.get_data(mod_name)
                            if isinstance(recs, list) and recs:
                                survey_recs.extend(recs)
                        except (
                            AttributeError,
                            KeyError,
                            ValueError,
                            TypeError,
                            OverflowError,
                        ):
                            pass
                if survey_recs:
                    mcr_res = cls.prepare_monopolar_review_ranking(
                        survey_recs, raw_json=raw_json
                    )
            except (
                AttributeError,
                KeyError,
                ValueError,
                TypeError,
                RuntimeError,
                OverflowError,
            ):
                mcr_res = None

        hemis_mcr = (
            (mcr_res or {}).get("hemispheres", {})
            if isinstance(mcr_res, dict)
            else {}
        )
        if hemis_mcr:
            for hemi, h_m in hemis_mcr.items():
                if not isinstance(h_m, dict):
                    continue
                ag_obj = h_m.get("agreement") or {}
                ag_lbl = str(
                    ag_obj.get("presentation_label") or "Estimate unavailable"
                )
                agreed_c = ag_obj.get("agreed_contact")
                single_c = ag_obj.get("single_method_contact")
                m_map = h_m.get("methods") or {}
                scope_v = str(h_m.get("contact_scope") or "")
                lead_m = str(h_m.get("lead_model") or "Unspecified Lead")
                proto_v = str(h_m.get("protocol_id") or "")
                foi_r = h_m.get("foi_recommendation") or {}

                m_summaries = []
                m_order = (
                    ("strelow_ring", "muller_ring", "behnke_ring_normalized")
                    if (
                        scope_v == "ring_4"
                        and bool(h_m.get("experimental_extensions_enabled"))
                    )
                    else (
                        ("strelow_ring", "muller_ring")
                        if scope_v == "ring_4"
                        else ("behnke", "strelow", "busch")
                    )
                )
                for mk in m_order:
                    mo = m_map.get(mk)
                    if not isinstance(mo, dict):
                        continue
                    st_m = str(mo.get("status") or "unavailable")
                    if st_m == "available":
                        u_top = mo.get("unique_top_contact")
                        t_list = mo.get("top_contacts") or []
                        if u_top:
                            m_summaries.append(f"{mk}={u_top}")
                        elif t_list:
                            m_summaries.append(f"{mk}=tied({'/'.join(t_list)})")
                    else:
                        rs_list = mo.get("reason_codes") or [st_m]
                        m_summaries.append(f"{mk}=unavailable({rs_list[0]})")
                m_detail = ", ".join(m_summaries) if m_summaries else "none"
                leader_note = (
                    f" | Agreed Contact: {agreed_c}"
                    if agreed_c
                    else (
                        f" | Single-Method Top Contact: {single_c}"
                        if single_c
                        else ""
                    )
                )
                lines_txt.append(
                    f"   - {hemi} {h_m.get('target_nucleus', 'STN')} "
                    f"[{lead_m}; {proto_v}]: Method agreement = {ag_lbl}"
                    f"{leader_note} ({m_detail})"
                )
                ext_mo = m_map.get("behnke_ring_normalized")
                if (
                    bool(h_m.get("experimental_extensions_enabled"))
                    and str(
                        h_m.get("method")
                        or h_m.get("active_single_method")
                        or ""
                    )
                    == "behnke_ring_normalized"
                    and isinstance(ext_mo, dict)
                ):
                    ext_st = str(ext_mo.get("status") or "unavailable")
                    if ext_st == "available":
                        ext_top = ext_mo.get("unique_top_contact")
                        ext_ties = ext_mo.get("top_contacts") or []
                        ext_res_s = (
                            f"highest estimate={ext_top}"
                            if ext_top
                            else f"tied({'/'.join(ext_ties)})"
                        )
                    else:
                        ext_rc = (ext_mo.get("reason_codes") or [ext_st])[0]
                        ext_res_s = f"unavailable({ext_rc})"
                    live_proto = str(
                        ext_mo.get("protocol_id")
                        or h_m.get("protocol_id")
                        or "—"
                    )
                    lines_txt.append(
                        "     * Experimental ring-level estimate "
                        f"[{live_proto}; "
                        "clinical validation not established]: "
                        f"{ext_res_s}"
                    )
                lines_txt.append(
                    "     * Recommended 5 Hz BrainSense FOI: "
                    f"{foi_r.get('foi_display', '—')} "
                    f"[{foi_r.get('phenotype', '')}]"
                )
        elif not arch_mcr_list:
            lines_txt.append(
                "   - No multi-channel BrainSense Survey / Montage LFP "
                "available for MCR ranking."
            )
        for arch_obj in arch_mcr_list:
            for hemi_a, h_arch in (arch_obj.get("hemispheres") or {}).items():
                if not isinstance(h_arch, dict):
                    continue
                raw_ext_mo = (h_arch.get("methods") or {}).get(
                    "behnke_ring_normalized"
                )
                ext_mo = (
                    raw_ext_mo
                    if isinstance(raw_ext_mo, dict)
                    else (
                        h_arch
                        if isinstance(h_arch.get("raw_scores"), dict)
                        else None
                    )
                )
                if ext_mo is None:
                    continue
                arch_proto = str(
                    ext_mo.get("protocol_id")
                    or h_arch.get("protocol_id")
                    or "—"
                )
                ext_st = str(
                    ext_mo.get("status")
                    or (
                        "available"
                        if (
                            ext_mo.get("unique_top_contact")
                            or ext_mo.get("top_contacts")
                        )
                        else "unavailable"
                    )
                )
                if ext_st == "available":
                    ext_top = ext_mo.get("unique_top_contact")
                    ext_ties = ext_mo.get("top_contacts") or []
                    ext_res_s = (
                        f"highest estimate={ext_top}"
                        if ext_top
                        else f"tied({'/'.join(ext_ties)})"
                    )
                else:
                    ext_rc = (ext_mo.get("reason_codes") or [ext_st])[0]
                    ext_res_s = f"unavailable({ext_rc})"
                arch_line = (
                    f"   - {hemi_a} Archived snapshot experimental ring-level "
                    "estimate [Behnke-derived normalized ring estimate — "
                    "Experimental; "
                    f"{arch_proto}; "
                    f"clinical validation not established]: {ext_res_s}"
                )
                if arch_line not in lines_txt:
                    lines_txt.append(arch_line)

        # Append deduplicated bedside Therapeutic Window (TW = SE - EFF mA)
        if owner_ok:
            tw_lines = []
            for h_lbl, rows_h in normalize_bedside_tw_entries(ui_map).items():
                parts = []
                for row in rows_h:
                    eff = float(row["Effect_mA"])
                    se = float(row["SE_mA"])
                    se_t = f" ({row['SE_Type']})" if row.get("SE_Type") else ""
                    parts.append(
                        f"{row['Contact']}: Eff {eff:.1f} / "
                        f"SE {se:.1f} mA -> TW {se - eff:.1f} mA{se_t}"
                    )
                tw_lines.append(
                    f"   - {h_lbl} Bedside Therapeutic Window: "
                    + "; ".join(parts)
                )
            if tw_lines:
                lines_txt.extend(tw_lines)

        # Section 4+: Chronic LFP Timeline, Events, ON-State Streaming & Plan
        sec_num = 4
        emitted_events = False
        lfp_plot_data = resolve_summary_lfp_plot_data(
            model, precomp, tz_offset_minutes=tz_off_min
        )
        if lfp_plot_data and hasattr(cls, "compute_threshold_zone_residency"):
            emr_ah = parse_awake_hours_pair(
                ui_map.get(KEY_RESIDENCY_AWAKE_HOURS) if owner_ok else None
            )
            res_tl = cls.compute_threshold_zone_residency(
                lfp_plot_data, awake_hours=emr_ah
            )
            raw_hemis = res_tl.get("hemispheres")
            hemi_map = raw_hemis if isinstance(raw_hemis, Mapping) else {}
            tl_lines: list[str] = []
            for hemi, h_r in hemi_map.items():
                if not isinstance(h_r, Mapping):
                    continue
                up_v = finite_float_val(h_r.get("upper_threshold"))
                lo_v = finite_float_val(h_r.get("lower_threshold"))
                if up_v is None or lo_v is None:
                    continue
                raw_aw = h_r.get("daytime_awake")
                aw = raw_aw if isinstance(raw_aw, Mapping) else {}
                raw_nt = h_r.get("night_sleep")
                nt = raw_nt if isinstance(raw_nt, Mapping) else {}
                raw_ac = h_r.get("amp_coupling")
                amp_c = raw_ac if isinstance(raw_ac, Mapping) else {}
                amp_tail = ""
                aw_ma = finite_float_val(amp_c.get("awake_mean_ma"))
                if amp_c.get("available") and aw_ma is not None:
                    amp_parts = [f"Awake Mean={aw_ma:.2f} mA"]
                    p_hi = finite_float_val(amp_c.get("awake_pct_at_imax"))
                    p_lo = finite_float_val(amp_c.get("awake_pct_at_imin"))
                    if (
                        amp_c.get("limits_source") == "hardware_limits"
                        and p_hi is not None
                        and p_lo is not None
                    ):
                        amp_parts.append(
                            f"Imax/Imin Pinning={p_hi:.1f}%/{p_lo:.1f}%"
                        )
                    s_red = finite_float_val(amp_c.get("sleep_reduction_pct"))
                    if s_red is not None:
                        amp_parts.append(f"Sleep mA Δ={s_red:+.1f}%")
                    amp_tail = f" | {', '.join(amp_parts)}"
                if h_r.get("is_unconfigured_baseline"):
                    raw_dn = h_r.get("day_night_modulation")
                    dn_m = raw_dn if isinstance(raw_dn, Mapping) else {}
                    d_med = finite_float_val(dn_m.get("day_median"))
                    n_med = finite_float_val(dn_m.get("night_median"))
                    b_scope = (
                        str(h_r.get("baseline_scope") or "").strip().lower()
                    )
                    b_lbl = {
                        "nocturnal": "Nocturnal LFP P25–P75",
                        "all_24h": "24h LFP P25–P75",
                    }.get(b_scope, "Awake LFP P25–P75")
                    b_p50 = finite_float_val(h_r.get("baseline_p50"))
                    if b_scope == "nocturnal":
                        p50_disp = None
                    elif b_scope == "all_24h":
                        p50_disp = b_p50
                    else:
                        p50_disp = b_p50 if b_p50 is not None else d_med
                    med_s = (
                        f" (Median={p50_disp:.1f} a.u.)"
                        if p50_disp is not None
                        else ""
                    )
                    nt_m_s = (
                        f" | Night Median={n_med:.1f} a.u."
                        if n_med is not None
                        else ""
                    )
                    tl_lines.append(
                        f"   - {hemi} Hemisphere "
                        "[Open-Loop cDBS — Unconfigured]: "
                        f"{b_lbl}={lo_v:.1f}–{up_v:.1f} a.u."
                        f"{med_s}{nt_m_s}{amp_tail}"
                    )
                    continue
                op_reg = str(h_r.get("operating_regime") or "")
                if op_reg == "counterfactual_cdbs":
                    reg_tag = " [Open-Loop Reference Overlay]"
                elif op_reg == "mixed_cdbs_adbs":
                    reg_tag = " [Mixed cDBS / aDBS Overlay]"
                elif op_reg != "closed_loop_adbs" or bool(
                    h_r.get("is_simulated")
                ):
                    reg_tag = " [Static Reference Overlay]"
                else:
                    reg_tag = ""
                nt_n_f = finite_float_val(nt.get("n_samples"))
                nt_abv = finite_float_val(nt.get("pct_above")) or 0.0
                nt_btw = finite_float_val(nt.get("pct_between")) or 0.0
                nt_blw = finite_float_val(nt.get("pct_below")) or 0.0
                nt_part = (
                    f" | Night Above={nt_abv:.1f}%, "
                    f"Hold={nt_btw:.1f}%, Below={nt_blw:.1f}%"
                    if (nt_n_f is not None and int(nt_n_f) > 0)
                    else ""
                )
                aw_n_raw = aw.get("n_samples")
                aw_n_f = finite_float_val(aw_n_raw)
                has_aw = aw_n_raw is None or (
                    aw_n_f is not None and int(aw_n_f) > 0
                )
                aw_abv = finite_float_val(aw.get("pct_above")) or 0.0
                aw_btw = finite_float_val(aw.get("pct_between")) or 0.0
                aw_blw = finite_float_val(aw.get("pct_below")) or 0.0
                aw_part = (
                    f"Daytime Awake Above={aw_abv:.1f}%, "
                    f"Between (Hold)={aw_btw:.1f}%, "
                    f"Below={aw_blw:.1f}%"
                    if has_aw
                    else "Daytime Awake=Unavailable (nocturnal bins only)"
                )
                tl_lines.append(
                    f"   - {hemi} Hemisphere{reg_tag} "
                    f"({h_r.get('threshold_source', '')}, "
                    f"Upper={up_v:.1f} / Lower={lo_v:.1f} a.u.): "
                    f"{aw_part}{nt_part}{amp_tail}"
                )
            if tl_lines:
                lines_txt.append("")
                lines_txt.append(
                    f"{sec_num}. CHRONIC LFP TIMELINE & ADAPTIVE DBS RESIDENCY "
                    f"(Awake {emr_ah[0]:02d}:00–{emr_ah[1]:02d}:00, {tz_lbl}):"
                )
                sec_num += 1
                lines_txt.extend(tl_lines)
                if ev_counts:
                    ev_str = ", ".join(f"{nm} ×{cnt}" for nm, cnt in ev_counts)
                    lines_txt.append(f"   - Patient-Logged Events: {ev_str}")
                    emitted_events = True

        if ev_counts and not emitted_events:
            ev_str = ", ".join(f"{nm} ×{cnt}" for nm, cnt in ev_counts)
            lines_txt.append("")
            lines_txt.append(f"{sec_num}. PATIENT-LOGGED EVENTS:")
            lines_txt.append(f"   - {ev_str}")
            sec_num += 1

        stream_lines = format_streaming_summary_lines(
            ui_map, owner_ok, lang="EN", bullet_indent="   "
        )
        if stream_lines:
            lines_txt.append("")
            lines_txt.append(
                f"{sec_num}. ACUTE ON-STATE BRAINSENSE STREAMING & "
                "THERAPEUTIC RANGE:"
            )
            lines_txt.extend(stream_lines)
            sec_num += 1

        eff_clin_notes = combine_clinician_and_patient_context_notes(
            clinician_notes or "",
            ui_map.get(KEY_PATIENT_CLINICAL_TAGS) if owner_ok else None,
            (ui_map.get(KEY_PATIENT_CLINICAL_NOTE) or "") if owner_ok else "",
        )
        if eff_clin_notes:
            lines_txt.append("")
            lines_txt.append(f"{sec_num}. CLINICIAN ASSESSMENT & PLAN:")
            lines_txt.extend(f"   {ln}" for ln in eff_clin_notes.splitlines())

        lines_txt.append(sep_line)
        emr_plain_text = "\n".join(lines_txt)

        return {
            "emr_plain_text": emr_plain_text,
            "longitudinal_delta": long_delta,
            "lead_metadata": lead_meta,
            "patient_name": pat_name,
            "session_date": sess_dt,
        }


DeviceLeadProcessorMixin = DeviceLeadProcessor
