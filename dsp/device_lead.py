"""Multi-Visit Electrode Impedance, Group History & Clinical EMR Summary Engine.

Layer 1 — Pure DSP. Zero UI dependencies (no streamlit, plotly, or st_aggrid
imports).
"""

from datetime import datetime
import re

import numpy as np
import pandas as pd

from core.config import resolve_lead_spec
from core.session_store import is_clinician_notes_owner_matching_model
from dsp.monopolar_review import MonopolarReviewProcessor
from dsp.timeline import TimelineProcessor


class DeviceLeadProcessor(TimelineProcessor, MonopolarReviewProcessor):
    """Impedance matrix, group history, longitudinal delta, and EMR note DSP."""

    @staticmethod
    def _extract_lead_metadata_from_json(raw_json: dict | None) -> dict:
        """Extract per-hemisphere `MedtronicLeadSpec` geometry metadata."""
        if not isinstance(raw_json, dict):
            return {}
        lead_cfg = raw_json.get("LeadConfiguration")
        lead_items: list = []
        if isinstance(lead_cfg, dict):
            lead_items = lead_cfg.get("Final") or lead_cfg.get("Initial") or []
        elif isinstance(lead_cfg, list):
            lead_items = lead_cfg

        out: dict[str, dict] = {}
        for item in lead_items or []:
            if not isinstance(item, dict):
                continue
            hemi_raw = str(item.get("Hemisphere") or "")
            hemi = (
                "Left"
                if "Left" in hemi_raw
                else ("Right" if "Right" in hemi_raw else "")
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

    @staticmethod
    def _classify_ohm_zone(
        ohm: float | None,
        short_ohm: float = 250.0,
        watch_ohm: float = 3000.0,
        high_ohm: float = 4000.0,
    ) -> str:
        """Classify contact impedance (Ohm) into clinical health zones."""
        if ohm is None or not np.isfinite(float(ohm)):
            return "missing"
        val = float(ohm)
        if val < short_ohm:
            return "short"
        if val > high_ohm:
            return "high"
        if val > watch_ohm:
            return "elevated"
        return "nominal"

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

        for hemi in ("Left", "Right"):
            l_meta_h = (lead_meta or {}).get(hemi) or {}
            clin_h = (clin_ctx or {}).get(hemi) or {}
            short_thr = float(l_meta_h.get("short_ohm_threshold", 250))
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
                try:
                    ohm_val = (
                        float(it["ResultValue"])
                        if it.get("ResultValue") is not None
                        else np.nan
                    )
                except (TypeError, ValueError):
                    ohm_val = np.nan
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
                try:
                    b_val = (
                        float(it["ResultValue"])
                        if it.get("ResultValue") is not None
                        else np.nan
                    )
                except (TypeError, ValueError):
                    continue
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
                if zone == "nominal":
                    n_nom += 1
                elif zone == "elevated":
                    n_elev += 1
                    flagged_elevated.append(f"{hemi} {slot} ({ohm_val:,.0f} Ω)")
                elif zone in ("short", "high"):
                    n_crit += 1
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
            d_mm_val = float(
                l_meta_h.get("center_pitch_mm") or clin_h.get("d_mm") or 2.0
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

        # Also inspect bipolar pairs if firmware flagged without monopolar hit
        bi_flags: list[str] = []
        for it in flat_items:
            if it.get("Type") != "Bipolar":
                continue
            try:
                b_ohm = (
                    float(it["ResultValue"])
                    if it.get("ResultValue") is not None
                    else np.nan
                )
            except (TypeError, ValueError):
                continue
            b_zone = cls._classify_ohm_zone(b_ohm)
            if b_zone in ("short", "high"):
                bi_flags.append(
                    f"{it.get('Hemisphere')} {it.get('Electrode1')}–"
                    f"{it.get('Electrode2')} ({b_ohm:,.0f} Ω)"
                )

        raw_code = str(raw_status or "").rsplit(".", maxsplit=1)[-1].upper()
        fw_check = raw_code not in ("", "OK", "NORMAL", "NOMINAL")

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
                "short (<250 Ω) or open (>4,000 Ω) circuits."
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
            summary_note = (
                "Device diagnostic reported a contact review flag, though "
                "loaded monopolar contacts are within 250–3,000 Ω."
            )
        else:
            severity = "nominal"
            badge_label = "All Contacts Nominal"
            summary_note = (
                "All tested monopolar and bipolar contacts are within the "
                "nominal clinical operating range (250–3,000 Ω)."
            )

        return {
            "severity": severity,
            "badge_label": badge_label,
            "firmware_flag": "Check Contact" if fw_check else "Nominal",
            "summary_note": summary_note,
            "hemispheres": hemi_out,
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
            v_status = entry.get("ImpedanceStatus", "") or ""
            v_current = entry.get("TestCurrentMA", "") or ""
            v_session_dt = str(
                entry.get("_session_date")
                or entry.get("SessionDate")
                or entry.get("DateTime")
                or ""
            ).strip()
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
                    hemi_name = hemi.get("Hemisphere", "").rsplit(
                        ".", maxsplit=1
                    )[-1]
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
                                imp.get("Electrode1", "")
                                .rsplit(".", maxsplit=1)[-1]
                                .replace("_", " ")
                            )
                            e2_raw = (
                                imp.get("Electrode2", "")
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
                                raw_st_code = (
                                    v_status.rsplit(".", maxsplit=1)[-1]
                                    if v_status
                                    else "OK"
                                )
                                status_short = (
                                    "Nominal"
                                    if raw_st_code.upper() in ("", "OK")
                                    else (
                                        "Check Contact"
                                        if raw_st_code.upper() == "INVESTIGATE"
                                        else raw_st_code.title()
                                    )
                                )
                                longitudinal_rows.append(
                                    {
                                        "Visit": f"Visit #{v_idx + 1}",
                                        "Session Date": short_dt,
                                        "Source File": v_src_str or "—",
                                        "Hemisphere": hemi_name,
                                        "Contact": contact_short or contact_lbl,
                                        "Impedance (Ω)": r_val,
                                        "Status": status_short,
                                        "Test Current (mA)": v_current,
                                    }
                                )

            if not flat:
                continue

            elec_set = set()
            grouped_entries: dict[tuple[str, str], list] = {}
            for item in flat:
                e1 = item["Electrode1"]
                e2 = item["Electrode2"]
                elec_set.add(e1)
                elec_set.add(e2)
                grouped_entries.setdefault(
                    (item["Hemisphere"], item["Type"]), []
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
                        try:
                            r_num = (
                                float(r_val_raw)
                                if r_val_raw is not None
                                else np.nan
                            )
                        except (ValueError, TypeError):
                            r_num = np.nan
                        mat_arr[elec_idx[e2], elec_idx[e1]] = r_num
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
        for session in filtered_data:
            session_date = session.get("SessionDate")
            groups = session.get("Groups", [])
            for group in groups:
                group_id = group.get("GroupId", "")
                prog_settings = group.get("ProgramSettings", {})
                sensing_channels = prog_settings.get("SensingChannel", [])
                for sc in sensing_channels:
                    hemi = (
                        sc.get("HemisphereLocation", "")
                        .rsplit(".", maxsplit=1)[-1]
                        .capitalize()
                    )
                    channel = sc.get("Channel", "")
                    sensing_setup = sc.get("SensingSetup", {})
                    chan_sig = sensing_setup.get("ChannelSignalResult", {})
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
        impedance_data: dict | None = None,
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
        has_multi_visit_z = False

        if isinstance(impedance_data, dict):
            mono_dict = impedance_data.get("Monopolar", {})
            if isinstance(mono_dict, dict):
                for hemi in ("Left", "Right"):
                    h_dates = mono_dict.get(hemi, {})
                    if not isinstance(h_dates, dict) or not h_dates:
                        continue
                    short_thr = int(
                        (lead_metadata.get(hemi) or {}).get(
                            "short_ohm_threshold", 250
                        )
                    )
                    sorted_dates = sorted(h_dates.keys())
                    latest_dt = sorted_dates[-1]
                    first_dt = sorted_dates[0]
                    if len(sorted_dates) >= 2:
                        has_multi_visit_z = True
                    latest_map = h_dates.get(latest_dt, {}) or {}
                    first_map = h_dates.get(first_dt, {}) or {}
                    for c_key, z_now in latest_map.items():
                        z_prev = first_map.get(c_key)
                        c_short = (
                            str(c_key)
                            .replace("Monopolar ", "")
                            .rsplit("_", maxsplit=1)[-1]
                        )
                        if isinstance(z_now, (int, float)) and np.isfinite(
                            z_now
                        ):
                            if z_now > 4000 or z_now < short_thr:
                                flagged_contacts.append(
                                    f"{hemi} {c_short} ({z_now:,.0f} Ω)"
                                )
                            if (
                                has_multi_visit_z
                                and isinstance(z_prev, (int, float))
                                and np.isfinite(z_prev)
                            ):
                                dz = float(z_now - z_prev)
                                z_deltas.append(
                                    {
                                        "hemisphere": hemi,
                                        "contact": c_short,
                                        "first_date": first_dt,
                                        "latest_date": latest_dt,
                                        "z_first_ohm": float(z_prev),
                                        "z_latest_ohm": float(z_now),
                                        "delta_ohm": dz,
                                        "is_significant": (
                                            abs(dz) >= 500.0 or z_now > 4000.0
                                        ),
                                    }
                                )

        # Compare Initial vs Final active group settings in raw_json
        therapy_deltas = {}
        if isinstance(raw_json, dict):
            groups_obj = raw_json.get("Groups", {})
            if isinstance(groups_obj, dict):

                def _extract_active_grp_hemi(stage_list: list) -> dict:
                    if not isinstance(stage_list, list) or not stage_list:
                        return {}
                    act_grps = [
                        g
                        for g in stage_list
                        if isinstance(g, dict)
                        and (g.get("Active") or g.get("ActiveGroup"))
                    ]
                    grp = (
                        act_grps[0]
                        if act_grps
                        else (
                            stage_list[0]
                            if isinstance(stage_list[0], dict)
                            else {}
                        )
                    )
                    gid = str(grp.get("GroupId", "")).rsplit(".", maxsplit=1)[
                        -1
                    ]
                    ps = (
                        grp.get("ProgramSettings", {})
                        if isinstance(grp.get("ProgramSettings"), dict)
                        else {}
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
                                out[h_lbl] = {
                                    "group_id": gid,
                                    "amp_ma": p0.get("AmplitudeInMilliAmps"),
                                    "pw_us": p0.get("PulseWidthInMicroSeconds"),
                                    "rate_hz": (
                                        p0.get("RateInHertz")
                                        or ps.get("RateInHertz")
                                    ),
                                    "foi_hz": None,
                                }
                    for sc in ps.get("SensingChannel") or []:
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
                            out.setdefault(
                                h_lbl,
                                {
                                    "group_id": gid,
                                    "amp_ma": None,
                                    "pw_us": None,
                                    "rate_hz": ps.get("RateInHertz"),
                                    "foi_hz": None,
                                },
                            )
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
                        a0, a1 = i_h.get("amp_ma"), f_h.get("amp_ma")
                        f0, f1 = i_h.get("foi_hz"), f_h.get("foi_hz")
                        d_amp = (
                            (float(a1) - float(a0))
                            if (
                                isinstance(a0, (int, float))
                                and isinstance(a1, (int, float))
                            )
                            else None
                        )
                        d_foi = (
                            (float(f1) - float(f0))
                            if (
                                isinstance(f0, (int, float))
                                and isinstance(f1, (int, float))
                            )
                            else None
                        )
                        therapy_deltas[hemi] = {
                            "initial_group": i_h.get("group_id", "—"),
                            "final_group": f_h.get("group_id", "—"),
                            "initial_amp_ma": a0,
                            "final_amp_ma": a1,
                            "delta_amp_ma": d_amp,
                            "initial_foi_hz": f0,
                            "final_foi_hz": f1,
                            "delta_foi_hz": d_foi,
                            "rate_hz": f_h.get("rate_hz") or i_h.get("rate_hz"),
                            "pw_us": f_h.get("pw_us") or i_h.get("pw_us"),
                        }

        return {
            "has_multi_visit_impedance": has_multi_visit_z,
            "impedance_deltas": z_deltas,
            "flagged_impedance_contacts": flagged_contacts,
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
        precomp = (
            (export_context or {}).get("precomputed_plot_data", {})
            if isinstance(export_context, dict)
            else {}
        )

        # Extract impedance summary
        imp_data = precomp.get("Impedance")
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

        pat_name = (
            f"{pat_info.get('First Name', '')} "
            f"{pat_info.get('Last Name', '')}".strip()
            or "Anonymous Patient"
        )
        diag = pat_info.get("Diagnosis", "DBS Clinical Programming")
        sess_dt = dev_info.get(
            "Session Date", datetime.now().strftime("%Y-%m-%d %H:%M")
        )
        dev_name = dev_info.get("Neurostimulator", "Medtronic Percept PC / RC")
        batt_pct = akku_info.get("Battery Percentage", "N/A")

        sep_line = "=" * 74
        lines_txt = [
            sep_line,
            "DBS & BRAINSENSE LFP CLINICAL PROGRAMMING SUMMARY NOTE",
            sep_line,
            f"Patient: {pat_name} | Diagnosis: {diag} | "
            f"Session Date: {sess_dt}",
            f"Device: {dev_name} | Battery Status: {batt_pct}",
        ]
        if lead_info:
            lead_parts = [f"{k}: {v}" for k, v in lead_info.items() if v]
            if lead_parts:
                lines_txt.append(
                    "Lead Configuration: " + " | ".join(lead_parts)
                )
        for h_k, lm in lead_meta.items():
            if lm.get("is_wide_span_lead"):
                lines_txt.append(
                    f"Lead Geometry Note ({h_k}): {lm.get('display_name')} "
                    f"(contact={lm.get('contact_length_mm')} mm, "
                    f"spacing={lm.get('edge_spacing_mm')} mm, "
                    f"span={lm.get('active_span_mm')} mm wide-span lead)"
                )

        # Section 1: Impedance & Hardware Integrity
        lines_txt.append("")
        lines_txt.append("1. ELECTRODE IMPEDANCE & HARDWARE INTEGRITY:")
        if long_delta["flagged_impedance_contacts"]:
            flagged_str = ", ".join(long_delta["flagged_impedance_contacts"])
            lines_txt.append(
                "   - [ALERT] Flagged Monopolar Impedance "
                f"(>4,000 Ohm or Short): {flagged_str}"
            )
        else:
            lines_txt.append(
                "   - All tested monopolar contacts within normal clinical "
                "range (250-4,000 Ohm)."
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
        for v_pre in precomp.values():
            if isinstance(v_pre, dict):
                cand_m = v_pre.get("mcr_data") or v_pre.get("mcr_ranking")
                if isinstance(cand_m, dict) and "hemispheres" in cand_m:
                    mcr_res = cand_m
                    break
        if (
            mcr_res is None
            and isinstance(precomp.get("mcr"), dict)
            and precomp["mcr"]
        ):
            for cand_m in precomp["mcr"].values():
                if isinstance(cand_m, dict) and "hemispheres" in cand_m:
                    mcr_res = cand_m
                    break
        if (
            mcr_res is None
            and model is not None
            and hasattr(cls, "prepare_monopolar_review_ranking")
        ):
            try:
                survey_recs = []
                for mod_name in (
                    "BrainSense Survey",
                    "LFP Montage Time Domain",
                    "Indefinite Streaming",
                ):
                    try:
                        recs = model.get_data(mod_name)
                        if isinstance(recs, list) and recs:
                            survey_recs.extend(recs)
                    except (AttributeError, KeyError, ValueError, TypeError):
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
                    ("strelow_ring",)
                    if scope_v == "ring_4"
                    else ("behnke", "strelow", "busch")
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
                lines_txt.append(
                    "     * Recommended 5 Hz BrainSense FOI: "
                    f"{foi_r.get('foi_display', '—')} "
                    f"[{foi_r.get('phenotype', '')}]"
                )
        else:
            lines_txt.append(
                "   - No multi-channel BrainSense Survey / Montage LFP "
                "available for MCR ranking."
            )

        # Append bedside Therapeutic Window (TW = SE - EFF mA) entries in UI
        if isinstance(
            ui_state, dict
        ) and is_clinician_notes_owner_matching_model(
            ui_state.get("_clinician_notes_owner_id"), model
        ):
            tw_lines = []
            for k_ui, v_ui in ui_state.items():
                if (
                    isinstance(k_ui, str)
                    and "_tw_table_" in k_ui
                    and isinstance(v_ui, list)
                ):
                    h_lbl = (
                        "Left"
                        if k_ui.endswith("Left")
                        else ("Right" if k_ui.endswith("Right") else k_ui)
                    )
                    parts = []
                    for row in v_ui:
                        if not isinstance(row, dict):
                            continue
                        eff, se = row.get("Effect_mA"), row.get("SE_mA")
                        if (
                            isinstance(eff, (int, float))
                            and isinstance(se, (int, float))
                            and (eff > 0 or se > 0)
                        ):
                            se_t = (
                                f" ({row.get('SE_Type')})"
                                if row.get("SE_Type")
                                else ""
                            )
                            parts.append(
                                f"{row.get('Contact')}: Eff {eff:.1f} / "
                                f"SE {se:.1f} mA -> TW {se - eff:.1f} mA{se_t}"
                            )
                    if parts:
                        tw_lines.append(
                            f"   - {h_lbl} Bedside Therapeutic Window: "
                            + "; ".join(parts)
                        )
            if tw_lines:
                lines_txt.extend(tw_lines)

        # Section 4: Chronic LFP Timeline Residency
        lfp_tl_entry = precomp.get("LFP Timeline", {})
        lfp_plot_data = (
            lfp_tl_entry.get("lfp_log_plot_data")
            if isinstance(lfp_tl_entry, dict)
            else None
        )
        if lfp_plot_data and hasattr(cls, "compute_threshold_zone_residency"):
            res_tl = cls.compute_threshold_zone_residency(lfp_plot_data)
            if res_tl.get("hemispheres"):
                lines_txt.append("")
                lines_txt.append(
                    "4. CHRONIC LFP TIMELINE & ADAPTIVE DBS RESIDENCY:"
                )
                for hemi, h_r in res_tl["hemispheres"].items():
                    aw = h_r.get("daytime_awake", {})
                    up_v = h_r.get("upper_threshold", 0.0)
                    lo_v = h_r.get("lower_threshold", 0.0)
                    op_reg = str(h_r.get("operating_regime") or "")
                    if op_reg == "counterfactual_cdbs":
                        reg_tag = " [Counterfactual cDBS Projection]"
                    elif op_reg == "mixed_cdbs_adbs":
                        reg_tag = " [Mixed cDBS / aDBS Projection]"
                    elif op_reg != "closed_loop_adbs" or bool(
                        h_r.get("is_simulated")
                    ):
                        reg_tag = " [Projected / Simulated]"
                    else:
                        reg_tag = ""
                    lines_txt.append(
                        f"   - {hemi} Hemisphere{reg_tag} "
                        f"({h_r.get('threshold_source', '')}, "
                        f"Upper={up_v:.1f} / Lower={lo_v:.1f} a.u.): "
                        f"Daytime Awake Above={aw.get('pct_above', 0.0):.1f}%, "
                        f"Between (Hold)={aw.get('pct_between', 0.0):.1f}%, "
                        f"Below={aw.get('pct_below', 0.0):.1f}%"
                    )

        if clinician_notes and str(clinician_notes).strip():
            lines_txt.append("")
            lines_txt.append("5. CLINICIAN ASSESSMENT & PLAN:")
            lines_txt.append(f"   {str(clinician_notes).strip()}")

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
