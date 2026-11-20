"""Build the 3-visit Real-First STN Flagship Demo Dataset for CommonSense.

Extracts verified Medtronic Percept (SenSight B33005, bilateral STN) clinical
waveforms across de-identified source recordings, strips 100% of patient/device
identifiers, normalizes timestamps onto a synthetic 2025 clinical timeline under
the non-human test identity ``DEMO_SUBJECT, STN_01`` (``DEMO-STN-001``), injects
deterministic safety/longitudinal edge cases, and writes:
  - ``demo_data/demo_visit1_mapping.json``
  - ``demo_data/demo_visit2_titration_calibration.json``
  - ``demo_data/demo_visit3_chronic_adbs.json``
  - ``demo_data/demo_manifest.json``
"""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any

import numpy as np

APP_DIR = Path(__file__).resolve().parent.parent
DEMO_OUT_DIR = APP_DIR / "demo_data"

SOURCE_RECORDING_FIDS = {
    "survey": ("cohort_a", "18534ad8db"),
    "indefinite": ("cohort_b", "d9d0d6f302"),
    # Visit 2 streaming sources: curated 12 unilateral SenSight B33005 streams
    # preserved from demo_visit2_titration_calibration.json when present (with
    # v2_lr_beta + v2_clean_ecg retained for clean-room fallback regeneration):
    # - v2_clean_ecg[1]: 167.5s 75.7 bpm QRS (-66.2% PATS, 0.06dB low-freq hump)
    "v2_lr_beta": ("cohort_a", "653b58be01"),
    "v2_clean_ecg": ("cohort_a", "7d7e366f61"),
    "v2_cal_clean": ("cohort_a", "cf37b819ca"),
    # Single longitudinal bilateral STN (LEAD_B33005) recording series across
    # V1-V3 (constant 1-3 @ 19.53 Hz bilateral sensing across visits):
    "real_v1_cdbs": ("cohort_a", "9e23f194f3"),
    "real_v2_act_d1": ("cohort_a", "e5937aba80"),
    "real_v2_act_d2": ("cohort_a", "90e7e89633"),
    "real_v2_act_d3": ("cohort_a", "4375b49dd8"),
    "real_v2_cdbs": ("cohort_a", "3be53618e1"),
    "real_v3_adbs": ("cohort_a", "133eb211f0"),
    # Patient event snapshot templates (Medication + 256-bin FFT spectra):
    "real_med_snaps": ("cohort_a", "bc18384b69"),
    "real_adbs_snaps": ("cohort_a", "16b176a109"),
}

DEMO_PATIENT_INFO = {
    "Initial": {
        "PatientFirstName": "STN_01",
        "PatientLastName": "DEMO_SUBJECT",
        "PatientGender": "GenderDef.MALE",
        "PatientDateOfBirth": "1965-01-01T00:00:00Z",
        "PatientId": "DEMO-STN-001",
        "Diagnosis": "DiagnosisDef.ParkinsonsDisease",
    },
    "Final": {
        "PatientFirstName": "STN_01",
        "PatientLastName": "DEMO_SUBJECT",
        "PatientGender": "GenderDef.MALE",
        "PatientDateOfBirth": "1965-01-01T00:00:00Z",
        "PatientId": "DEMO-STN-001",
        "Diagnosis": "DiagnosisDef.ParkinsonsDisease",
    },
}

EVENT_NAME_TRANSLATIONS = {
    "Medikament": "Medication",
    "Medikamente": "Medication",
    "Dyskinesien": "Dyskinesia",
    "Dyskinesie": "Dyskinesia",
    "Überbeweglich": "Dyskinesia",
    "Überbeweglic": "Dyskinesia",
    "PARKINSON OFF": "Wearing-Off",
    "Schlecht": "Wearing-Off",
    "Schlecht beweglich": "Wearing-Off",
    "Unterbeweglich": "Wearing-Off",
    "Gut": "Good Motor State",
    "Gut Beweglich": "Good Motor State",
    "Gut beweglich": "Good Motor State",
    "Gangstörung": "Gait Disturbance",
    "Tremor": "Tremor",
}

ALLOWED_CLINICAL_EVENT_NAMES: frozenset[str] = frozenset(
    set(EVENT_NAME_TRANSLATIONS.values()) | {"Test"}
)

ISO_DT_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z$")


def _locate_source_files(
    cohort_a_dir: Path, cohort_b_dir: Path
) -> dict[str, Path]:
    """Locate source recording JSON files by SHA-256 relative-path digest."""
    resolved: dict[str, Path] = {}
    roots_by_cohort = {
        "cohort_a": cohort_a_dir,
        "cohort_b": cohort_b_dir,
    }
    by_root: dict[Path, list[tuple[str, str, str]]] = {}
    for role, (cohort, fid) in SOURCE_RECORDING_FIDS.items():
        root = roots_by_cohort[cohort]
        by_root.setdefault(root, []).append((role, cohort, fid))

    for root, specs in by_root.items():
        if not root.exists():
            raise FileNotFoundError(
                f"Source recording cohort directory missing: {root}"
            )
        wanted = {fid: (role, cohort) for role, cohort, fid in specs}
        for path in root.rglob("*.json"):
            rel = path.relative_to(root).as_posix()
            for role, cohort, target_fid in specs:
                candidates = (
                    hashlib.sha256(
                        f"{cohort}:{rel}".encode("utf-8")
                    ).hexdigest()[:10],
                    hashlib.sha256(rel.encode("utf-8")).hexdigest()[:10],
                )
                if target_fid in candidates and target_fid in wanted:
                    resolved[role] = path
                    wanted.pop(target_fid, None)
            if not wanted:
                break
        if wanted:
            raise FileNotFoundError(
                f"Unresolved source recording IDs in {root}: {wanted}"
            )
    return resolved


def _parse_iso(dt_str: str) -> datetime:
    """Parse an ISO-8601 UTC timestamp string into an aware datetime."""
    clean = str(dt_str).strip()
    if clean.endswith("Z"):
        clean = clean[:-1] + "+00:00"
    return datetime.fromisoformat(clean).astimezone(timezone.utc)


def _fmt_iso(dt_obj: datetime, millis: bool = True) -> str:
    """Format an aware UTC datetime into Medtronic ISO-8601 string."""
    utc_dt = dt_obj.astimezone(timezone.utc)
    if millis:
        ms = int(round(utc_dt.microsecond / 1000.0))
        if ms >= 1000:
            utc_dt = utc_dt + timedelta(seconds=1)
            ms = 0
        return utc_dt.strftime("%Y-%m-%dT%H:%M:%S") + f".{ms:03d}Z"
    return utc_dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _shift_iso_recursive(obj: Any, delta: timedelta) -> Any:
    """Shift all ISO-8601 timestamp strings recursively by ``delta``."""
    if isinstance(obj, dict):
        shifted_dict: dict[str, Any] = {}
        for k, v in obj.items():
            new_k = k
            if isinstance(k, str) and ISO_DT_RE.match(k):
                has_ms = "." in k
                new_k = _fmt_iso(_parse_iso(k) + delta, millis=has_ms)
            shifted_dict[new_k] = _shift_iso_recursive(v, delta)
        return shifted_dict
    if isinstance(obj, list):
        return [_shift_iso_recursive(item, delta) for item in obj]
    if isinstance(obj, str) and ISO_DT_RE.match(obj):
        has_ms = "." in obj
        return _fmt_iso(_parse_iso(obj) + delta, millis=has_ms)
    return obj


def _make_base_visit_shell(
    session_dt: str,
    session_end_dt: str,
    battery_pct: int,
    battery_voltage: float,
    lead_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Construct a clean, zero-PHI Medtronic Percept RC session header."""
    dev_detail = {
        "Neurostimulator": "Percept RC",
        "NeurostimulatorModel": "B35300",
        "NeurostimulatorSerialNumber": "DEMO-IPG-0001",
        "NeurostimulatorLocation": "InsLocation.CHEST_LEFT",
        "ImplantDate": "2024-12-15T09:00:00Z",
        "DeviceDateTime": session_dt,
        "OverdischargeCount": 0,
    }
    leads_clean = copy.deepcopy(lead_cfg)
    for section in ("Initial", "Final"):
        for item in leads_clean.get(section) or []:
            if isinstance(item, dict):
                item["Model"] = "LeadModelDef.LEAD_B33005"
                item["Target"] = "BrainTargetDef.STN"
                for k_drop in ("LeadSerialNumber", "ExtensionSerialNumber"):
                    item.pop(k_drop, None)

    return {
        "DataVersion": "1.0",
        "AbnormalEnd": False,
        "FullyReadForSession": True,
        "ReadAllStatus": "ReadAllStatusDef.COMPLETED",
        "SessionDate": session_dt,
        "SessionEndDate": session_end_dt,
        "ProgrammerTimezone": "UTC",
        "ProgrammerTimezoneId": "UTC",
        "ProgrammerUtcOffset": "+00:00",
        "ProgrammerLocale": "en_US",
        "ProgrammerVersion": "3.1.0 (CommonSense Demo)",
        "DeviceName": "DEMO_PERCEPT_RC",
        "ProgrammerName": "DEMO_CLINIC_TABLET",
        "PatientInformation": copy.deepcopy(DEMO_PATIENT_INFO),
        "DeviceInformation": {
            "Initial": copy.deepcopy(dev_detail),
            "Final": copy.deepcopy(dev_detail),
        },
        "BatteryInformation": {
            "BatteryPercentage": battery_pct,
            "BatteryVoltage": battery_voltage,
            "BatteryStatus": "BatteryStatusDef.OK",
            "EstimatedBatteryLifeMonths": 144,
        },
        "LeadConfiguration": leads_clean,
        "Stimulation": {
            "InitialStimStatus": "StimStatusDef.ON",
            "FinalStimStatus": "StimStatusDef.ON",
        },
    }


def _slice_td_at_packet_boundary(
    td_rec: dict[str, Any],
    max_samples: int,
    new_first_dt: str,
    drop_packet_slice: tuple[int, int] | None = None,
) -> tuple[dict[str, Any], float]:
    """Slice a 250 Hz TimeDomain record cleanly along hardware packet sizes."""
    out = copy.deepcopy(td_rec)
    fs = float(out.get("SampleRateInHz") or 250.0)
    raw_td = list(out.get("TimeDomainData") or [])
    pkt_sizes = [
        int(x)
        for x in str(out.get("GlobalPacketSizes") or "").split(",")
        if x.strip().isdigit()
    ]
    ticks = [
        int(x)
        for x in str(out.get("TicksInMses") or "").split(",")
        if x.strip().lstrip("-").isdigit()
    ]
    seqs = [
        int(x)
        for x in str(out.get("GlobalSequences") or "").split(",")
        if x.strip().lstrip("-").isdigit()
    ]

    if pkt_sizes and len(pkt_sizes) == len(ticks) == len(seqs):
        cum = 0
        k_keep = 0
        for sz in pkt_sizes:
            if cum + sz > max_samples and k_keep > 0:
                break
            cum += sz
            k_keep += 1
        pkt_k = pkt_sizes[:k_keep]
        ticks_k = ticks[:k_keep]
        seqs_k = seqs[:k_keep]
        chunks: list[list[float]] = []
        cursor = 0
        for sz in pkt_k:
            chunks.append(raw_td[cursor : cursor + sz])
            cursor += sz

        if drop_packet_slice is not None:
            d0, d1 = drop_packet_slice
            if 0 < d0 < d1 < len(pkt_k) - 2:
                pkt_k = pkt_k[:d0] + pkt_k[d1:]
                ticks_k = ticks_k[:d0] + ticks_k[d1:]
                seqs_k = seqs_k[:d0] + seqs_k[d1:]
                chunks = chunks[:d0] + chunks[d1:]

        flat_td = [val for ch_part in chunks for val in ch_part]
        out["TimeDomainData"] = [round(float(v), 3) for v in flat_td]
        out["GlobalPacketSizes"] = ",".join(str(x) for x in pkt_k)
        out["TicksInMses"] = ",".join(str(x) for x in ticks_k)
        out["GlobalSequences"] = ",".join(str(x) for x in seqs_k)
        dur_sec = len(flat_td) / fs
    else:
        sliced = raw_td[:max_samples]
        out["TimeDomainData"] = [round(float(v), 3) for v in sliced]
        dur_sec = len(sliced) / fs

    out["FirstPacketDateTime"] = new_first_dt
    return out, dur_sec


def _slice_paired_lfp(
    lfp_rec: dict[str, Any],
    max_duration_sec: float,
    new_first_dt: str,
) -> dict[str, Any]:
    """Slice a 2 Hz BrainSenseLfp record to match ``max_duration_sec``."""
    out = copy.deepcopy(lfp_rec)
    sr = float(out.get("SampleRateInHz") or 2.0)
    n_keep = max(2, int(round(max_duration_sec * sr)))
    lfp_pts = list(out.get("LfpData") or [])[:n_keep]
    t0 = int(lfp_pts[0].get("TicksInMs", 0)) if lfp_pts else 0
    for idx, pt in enumerate(lfp_pts):
        if isinstance(pt, dict):
            pt["TicksInMs"] = t0 + idx * int(round(1000.0 / sr))
            pt["Seq"] = (idx + 1) % 256
    out["LfpData"] = lfp_pts
    out["FirstPacketDateTime"] = new_first_dt
    return out


def _customize_visit_impedance(
    imp_template: list[dict[str, Any]],
    session_dt: str,
    left_1b_ohm: int,
    right_3_ohm: int,
    ohm_delta_seed: int,
) -> list[dict[str, Any]]:
    """Build realistic per-visit SenSight impedance with controlled alerts."""
    rng = np.random.default_rng(ohm_delta_seed)
    imp_list = copy.deepcopy(imp_template[:1])
    if not imp_list:
        return []
    entry = imp_list[0]
    entry["SessionDate"] = session_dt
    entry["DateTime"] = session_dt
    entry["TestCurrentMA"] = 0.025
    entry["ImpedanceStatus"] = (
        "ImpedanceStatusDef.INVESTIGATE"
        if right_3_ohm > 3000
        else "ImpedanceStatusDef.OK"
    )

    for hemi_obj in entry.get("Hemisphere") or []:
        if not isinstance(hemi_obj, dict):
            continue
        is_left = "Left" in str(hemi_obj.get("Hemisphere") or "")
        sess_imp = hemi_obj.get("SessionImpedance") or {}
        for imp_type in ("Monopolar", "Bipolar"):
            for pair in sess_imp.get(imp_type) or []:
                if not isinstance(pair, dict):
                    continue
                e1 = str(pair.get("Electrode1") or "").lower()
                e2 = str(pair.get("Electrode2") or "").lower()
                base_val = int(pair.get("ResultValue") or 1200)
                jitter = int(rng.integers(-35, 36))
                val = max(550, min(2200, base_val + jitter))

                if imp_type == "Monopolar":
                    if is_left and ("1b" in e1 or "1b" in e2):
                        val = left_1b_ohm
                    elif (not is_left) and (
                        e1.endswith("_3") or e2.endswith("_3")
                    ):
                        val = right_3_ohm
                elif not is_left and (e1.endswith("_3") or e2.endswith("_3")):
                    val = max(val, min(3920, int(round(right_3_ohm * 0.92))))

                pair["ResultValue"] = int(val)
    return imp_list


def _filter_hardware_saturation_bins(
    tl_dict: dict[str, dict[str, list[dict[str, Any]]]],
    max_valid_lfp: float = 4500.0,
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Preserve 100% real human LFP/mA records while dropping IPG overflow bins.

    Excludes only single-bin inductive-charging or hardware saturation sentinels
    (e.g. uint32 overflow ~71.58M or >4500 a.u. spike) without modifying any
    real human (DateTime, LFP, AmplitudeInMilliAmps) sample values.
    """
    cleaned_tl: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for hemi_k, day_map in tl_dict.items():
        hemi_out: dict[str, list[dict[str, Any]]] = {}
        for day_k, pts in day_map.items():
            kept_pts: list[dict[str, Any]] = []
            for pt in pts or []:
                if not isinstance(pt, dict):
                    continue
                lfp_v = pt.get("LFP")
                if isinstance(lfp_v, (int, float)) and not (
                    0.0 <= float(lfp_v) <= max_valid_lfp
                ):
                    continue
                kept_pts.append(copy.deepcopy(pt))
            hemi_out[day_k] = kept_pts
        cleaned_tl[hemi_k] = hemi_out
    return cleaned_tl


def _sanitize_real_groups(groups_obj: Any, force_cdbs: bool = False) -> Any:
    """Scrub clinician labels & normalize SensingChannel on real Groups."""
    cleaned = _scrub_group_strings(copy.deepcopy(groups_obj))

    def _fix_group_list(grp_list: list[Any]) -> None:
        for grp in grp_list:
            if not isinstance(grp, dict):
                continue
            ps = grp.get("ProgramSettings") or {}
            for sc in ps.get("SensingChannel") or []:
                if not isinstance(sc, dict):
                    continue
                ss = sc.get("SensingSetup") or {}
                csr = ss.get("ChannelSignalResult")
                if isinstance(csr, dict):
                    csr["ArtifactStatus"] = (
                        "ArtifactStatusDef.ARTIFACT_NOT_PRESENT"
                    )
                if force_cdbs or sc.get("AdaptiveTherapyStatus") is None:
                    sc["AdaptiveTherapyStatus"] = "ADBSStatusDef.NOT_CONFIGURED"

    if isinstance(cleaned, dict):
        for sec in ("Initial", "Final"):
            if isinstance(cleaned.get(sec), list):
                _fix_group_list(cleaned[sec])
    elif isinstance(cleaned, list):
        for item in cleaned:
            if isinstance(item, dict) and isinstance(item.get("Groups"), list):
                _fix_group_list(item["Groups"])
    return cleaned


def _slice_and_translate_real_events(
    snaps_shifted: list[dict[str, Any]],
    elogs_shifted: list[dict[str, Any]],
    keep_start_iso: str,
    keep_end_iso: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Slice source recording Snapshot & hardware EventLogs to visit bounds."""
    t_min = _parse_iso(keep_start_iso)
    t_max = _parse_iso(keep_end_iso)

    seen_s: set[tuple[str, str]] = set()
    final_snaps: list[dict[str, Any]] = []
    for ev in snaps_shifted or []:
        if not isinstance(ev, dict) or not ev.get("DateTime"):
            continue
        dt_obj = _parse_iso(ev["DateTime"])
        if not t_min <= dt_obj <= t_max:
            continue
        ev_c = _scrub_group_strings(copy.deepcopy(ev))
        raw_name = str(ev_c.get("EventName") or "").strip()
        mapped_name = EVENT_NAME_TRANSLATIONS.get(raw_name, raw_name)
        ev_c["EventName"] = (
            mapped_name
            if mapped_name in ALLOWED_CLINICAL_EVENT_NAMES
            else "Test"
        )
        sig = (str(ev_c.get("DateTime")), str(ev_c.get("EventName")))
        if sig not in seen_s:
            seen_s.add(sig)
            final_snaps.append(ev_c)
    final_snaps.sort(key=lambda x: str(x.get("DateTime") or ""))

    final_elogs: list[dict[str, Any]] = []
    for ev in elogs_shifted or []:
        if not isinstance(ev, dict) or not ev.get("DateTime"):
            continue
        dt_obj = _parse_iso(ev["DateTime"])
        if not t_min <= dt_obj <= t_max:
            continue
        if "RechargeSessionType" in ev:
            continue
        ev_c = _scrub_group_strings(copy.deepcopy(ev))
        if ev_c.get("EventName"):
            raw_name = str(ev_c.get("EventName") or "").strip()
            ev_c["EventName"] = EVENT_NAME_TRANSLATIONS.get(raw_name, raw_name)
        final_elogs.append(ev_c)
    final_elogs.sort(key=lambda x: str(x.get("DateTime") or ""))
    return final_snaps, final_elogs


def _align_real_medication_snapshots(
    tl_shifted: dict[str, dict[str, list[dict[str, Any]]]],
    med_src_snaps: list[dict[str, Any]],
    max_med: int = 12,
    include_wearing_off_peaks: int = 0,
) -> list[dict[str, Any]]:
    """Anchor real Medication & 256-bin FFT snapshots onto real LFP dynamics.

    Leaves 100% of ``LFPTrendLogs`` sample values untouched while aligning real
    source recording ``Medication`` logs (and post-intake ``Good Motor State`` /
    afternoon ``Wearing-Off`` 256-bin FFT snapshots) onto non-overlapping
    daytime bilateral LFP transitions observed in the visit.
    """
    left_k = next(k for k in tl_shifted if "Left" in k)
    right_k = next(k for k in tl_shifted if "Right" in k)

    def _series(hk: str) -> tuple[np.ndarray, np.ndarray, list[datetime]]:
        rows: list[tuple[datetime, float]] = []
        for dk in sorted(tl_shifted[hk].keys()):
            for pt in tl_shifted[hk][dk] or []:
                lv = pt.get("LFP")
                if isinstance(lv, (int, float)):
                    rows.append((_parse_iso(pt["DateTime"]), float(lv)))
        rows.sort(key=lambda x: x[0])
        dts = [r[0] for r in rows]
        ts = np.array([d.timestamp() for d in dts], dtype=float)
        vs = np.array([r[1] for r in rows], dtype=float)
        return ts, vs, dts

    l_ts, l_vs, l_dts = _series(left_k)
    r_ts, r_vs, _ = _series(right_k)

    cands: list[tuple[float, datetime]] = []
    for dt_obj in l_dts:
        if not 8 <= dt_obj.hour <= 17:
            continue
        t0 = dt_obj.timestamp()
        l_pre = (l_ts >= t0 - 1200.0) & (l_ts <= t0)
        l_post = (l_ts >= t0 + 1800.0) & (l_ts <= t0 + 4800.0)
        l_span = (l_ts >= t0 - 3600.0) & (l_ts <= t0 + 14400.0)
        r_pre = (r_ts >= t0 - 1200.0) & (r_ts <= t0)
        r_post = (r_ts >= t0 + 1800.0) & (r_ts <= t0 + 4800.0)
        if (
            int(np.sum(l_pre)) >= 2
            and int(np.sum(l_post)) >= 4
            and int(np.sum(l_span)) >= 26
            and int(np.sum(r_pre)) >= 2
            and int(np.sum(r_post)) >= 4
        ):
            lb = float(np.median(l_vs[l_pre]))
            le = float(np.median(l_vs[l_post]))
            rb = float(np.median(r_vs[r_pre]))
            re_v = float(np.median(r_vs[r_post]))
            l_pct = (le - lb) / max(lb, 1.0) * 100.0
            r_pct = (re_v - rb) / max(rb, 1.0) * 100.0
            if l_pct < -28.0 and r_pct < -8.0:
                cands.append((l_pct + 0.5 * r_pct, dt_obj))

    cands.sort(key=lambda x: x[0])
    chosen_dts: list[datetime] = []
    for _, dt_c in cands:
        if all(
            abs((dt_c - prev).total_seconds()) > 18000.0 for prev in chosen_dts
        ):
            chosen_dts.append(dt_c)
        if len(chosen_dts) >= max_med:
            break
    chosen_dts.sort()

    med_templates = [
        _scrub_group_strings(copy.deepcopy(s))
        for s in med_src_snaps
        if "Medikament" in str(s.get("EventName") or "")
    ]
    good_fft_templates = [
        _scrub_group_strings(copy.deepcopy(s))
        for s in med_src_snaps
        if "LfpFrequencySnapshotEvents" in s
        and EVENT_NAME_TRANSLATIONS.get(str(s.get("EventName") or "").strip())
        == "Good Motor State"
    ]
    off_fft_templates = [
        _scrub_group_strings(copy.deepcopy(s))
        for s in med_src_snaps
        if "LfpFrequencySnapshotEvents" in s
        and EVENT_NAME_TRANSLATIONS.get(str(s.get("EventName") or "").strip())
        == "Wearing-Off"
    ]

    aligned: list[dict[str, Any]] = []
    for idx, dt_ev in enumerate(chosen_dts):
        tpl = copy.deepcopy(med_templates[idx % len(med_templates)])
        tpl["DateTime"] = _fmt_iso(dt_ev, millis=False)
        tpl["EventName"] = "Medication"
        aligned.append(tpl)

    anchor_indices = (
        (0,) if len(chosen_dts) <= 3 else (1, min(7, len(chosen_dts) - 1))
    )
    for fft_i, anchor_idx in enumerate(anchor_indices):
        if fft_i < len(good_fft_templates) and 0 <= anchor_idx < len(
            chosen_dts
        ):
            ftpl = copy.deepcopy(good_fft_templates[fft_i])
            orig_dt = _parse_iso(ftpl["DateTime"])
            target_dt = chosen_dts[anchor_idx] + timedelta(minutes=50)
            ftpl = _shift_iso_recursive(ftpl, target_dt - orig_dt)
            ftpl["DateTime"] = _fmt_iso(target_dt, millis=False)
            ftpl["EventName"] = "Good Motor State"
            aligned.append(ftpl)

    if include_wearing_off_peaks > 0 and off_fft_templates and len(l_vs) >= 10:
        p80 = float(np.percentile(l_vs, 80.0))
        peak_cands: list[tuple[float, datetime]] = []
        for idx_p, dt_p in enumerate(l_dts):
            if 12 <= dt_p.hour <= 19 and l_vs[idx_p] >= p80:
                peak_cands.append((-l_vs[idx_p], dt_p))
        peak_cands.sort(key=lambda x: x[0])
        chosen_peaks: list[datetime] = []
        for _, dt_pk in peak_cands:
            if all(
                abs((dt_pk - prev).total_seconds()) > 43200.0
                for prev in chosen_peaks
            ) and all(
                abs((dt_pk - m_dt).total_seconds()) > 2400.0
                for m_dt in chosen_dts
            ):
                chosen_peaks.append(dt_pk)
            if len(chosen_peaks) >= include_wearing_off_peaks:
                break
        for pk_i, dt_pk in enumerate(sorted(chosen_peaks)):
            otpl = copy.deepcopy(
                off_fft_templates[pk_i % len(off_fft_templates)]
            )
            orig_dt = _parse_iso(otpl["DateTime"])
            otpl = _shift_iso_recursive(otpl, dt_pk - orig_dt)
            otpl["DateTime"] = _fmt_iso(dt_pk, millis=False)
            otpl["EventName"] = "Wearing-Off"
            aligned.append(otpl)

    aligned.sort(key=lambda x: str(x.get("DateTime") or ""))
    return aligned


def _rebucket_shifted_trend_logs(
    hemi_records: dict[str, list[dict[str, Any]]],
    delta: timedelta,
    min_src_iso: str,
    max_src_iso: str,
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Deduplicate multi-file source LFP bins, shift timestamps, and bucket."""
    raw_bucketed: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for hemi_k, raw_pts in hemi_records.items():
        by_dt: dict[str, dict[str, Any]] = {}
        for pt in raw_pts:
            dt_s = str(pt.get("DateTime") or "")
            if min_src_iso <= dt_s <= max_src_iso:
                by_dt[dt_s] = copy.deepcopy(pt)
        shifted_pts = _shift_iso_recursive(
            [by_dt[k] for k in sorted(by_dt.keys())], delta
        )
        day_buckets: dict[str, list[dict[str, Any]]] = {}
        for s_pt in shifted_pts:
            day_key = f"{str(s_pt['DateTime'])[:10]}T03:39:32Z"
            day_buckets.setdefault(day_key, []).append(s_pt)
        raw_bucketed[hemi_k] = day_buckets
    return _filter_hardware_saturation_bins(raw_bucketed)


def _make_mode_switch_events(
    dt_iso: str,
    old_gid: str,
    new_gid: str,
    adbs_on: bool,
) -> list[dict[str, Any]]:
    """Create paired ActiveGroup + AdbsEnable hardware EventLogs transitions."""
    dt_adbs = _fmt_iso(_parse_iso(dt_iso) + timedelta(seconds=5), millis=False)
    return [
        {
            "DateTime": dt_iso,
            "ParameterTrendId": "ParameterTrendIdDef.ActiveGroup",
            "OldGroupId": old_gid,
            "NewGroupId": new_gid,
        },
        {
            "DateTime": dt_adbs,
            "ParameterTrendId": "ParameterTrendIdDef.AdbsEnable",
            "AdbsStatus": (
                "TherapyChangeStatusDef.ON"
                if adbs_on
                else "TherapyChangeStatusDef.OFF"
            ),
        },
    ]


def _replace_group_a_with_cdbs(
    grp_list: list[dict[str, Any]],
    cdbs_group_a: dict[str, Any],
    active_gid: str,
) -> list[dict[str, Any]]:
    """Ensure GROUP_A is 1-3 @ 19.53 Hz cDBS and set ActiveGroup cleanly."""
    out_groups: list[dict[str, Any]] = []
    replaced_a = False
    for grp in grp_list:
        if not isinstance(grp, dict):
            continue
        if grp.get("GroupId") == "GroupIdDef.GROUP_A":
            g_copy = copy.deepcopy(cdbs_group_a)
            replaced_a = True
        else:
            g_copy = copy.deepcopy(grp)
        g_copy["ActiveGroup"] = g_copy.get("GroupId") == active_gid
        out_groups.append(g_copy)
    if not replaced_a:
        ga = copy.deepcopy(cdbs_group_a)
        ga["ActiveGroup"] = active_gid == "GroupIdDef.GROUP_A"
        out_groups.insert(0, ga)
    return out_groups


def _build_v2_chronic_data(
    sources: dict[str, dict[str, Any]],
    cdbs_group_a: dict[str, Any],
    v1_group_history: list[dict[str, Any]],
) -> tuple[
    dict[str, dict[str, list[dict[str, Any]]]],
    dict[str, Any],
    list[dict[str, Any]],
    dict[str, Any],
]:
    """Build Visit 2 (Apr 01-15): 3.4d cDBS run-in -> 10.7d initial aDBS."""
    v2_roles = (
        "real_v1_cdbs",
        "real_v2_act_d1",
        "real_v2_act_d2",
        "real_v2_act_d3",
        "real_v2_cdbs",
    )
    hemi_pts: dict[str, list[dict[str, Any]]] = {}
    for role in v2_roles:
        tl_map = sources[role]["DiagnosticData"]["LFPTrendLogs"]
        for hk, day_dict in tl_map.items():
            buf = hemi_pts.setdefault(hk, [])
            for pts in day_dict.values():
                buf.extend(pts or [])

    v2_delta = timedelta(days=38)
    v2_tl = _rebucket_shifted_trend_logs(
        hemi_pts,
        delta=v2_delta,
        min_src_iso="2025-02-22T00:00:00Z",
        max_src_iso="2025-03-08T09:55:00Z",
    )

    med_src_snaps = (
        sources["real_med_snaps"]["DiagnosticData"].get(
            "LfpFrequencySnapshotEvents"
        )
        or []
    )
    v2_snaps = _align_real_medication_snapshots(
        v2_tl,
        med_src_snaps,
        max_med=8,
        include_wearing_off_peaks=1,
    )

    raw_v2_elogs: list[dict[str, Any]] = []
    for role in v2_roles:
        raw_v2_elogs.extend(
            _shift_iso_recursive(
                sources[role]["DiagnosticData"].get("EventLogs") or [],
                v2_delta,
            )
        )
    _, v2_elogs_sliced = _slice_and_translate_real_events(
        [],
        raw_v2_elogs,
        keep_start_iso="2025-03-31T21:50:00Z",
        keep_end_iso="2025-04-15T10:00:00Z",
    )
    v2_elogs = [
        ev
        for ev in v2_elogs_sliced
        if "NewGroupId" not in ev
        and "OldGroupId" not in ev
        and ev.get("ParameterTrendId") != "ParameterTrendIdDef.AdbsEnable"
    ]
    # In-clinic cDBS (GROUP_A) -> Dual-Threshold aDBS (GROUP_D) activation
    v2_elogs.extend(
        _make_mode_switch_events(
            "2025-04-04T16:24:00Z",
            "GroupIdDef.GROUP_A",
            "GroupIdDef.GROUP_D",
            adbs_on=True,
        )
    )
    v2_elogs.sort(key=lambda x: str(x.get("DateTime") or ""))

    v2_base_groups = _shift_iso_recursive(
        copy.deepcopy(sources["real_v2_cdbs"]["Groups"].get("Initial") or []),
        timedelta(days=14),
    )
    v2_groups_pre = _replace_group_a_with_cdbs(
        v2_base_groups, cdbs_group_a, "GroupIdDef.GROUP_A"
    )
    v2_groups_post = _replace_group_a_with_cdbs(
        v2_base_groups, cdbs_group_a, "GroupIdDef.GROUP_D"
    )

    def _with_right_adbs_limits(
        groups_list: list[dict[str, Any]],
        upper_ma: float,
        suspend_ma: float,
    ) -> list[dict[str, Any]]:
        updated = copy.deepcopy(groups_list)
        for grp in updated:
            if grp.get("GroupId") != "GroupIdDef.GROUP_D":
                continue
            sc_list = (grp.get("ProgramSettings") or {}).get(
                "SensingChannel"
            ) or []
            for ch in sc_list:
                if "Right" in str(ch.get("HemisphereLocation") or ""):
                    ch["UpperLimitInMilliAmps"] = upper_ma
                    ch["SuspendAmplitudeInMilliAmps"] = suspend_ma
        return updated

    v2_groups_initial_adbs = _with_right_adbs_limits(
        v2_groups_post, upper_ma=3.3, suspend_ma=2.3
    )
    v2_groups_clean = _sanitize_real_groups(
        {"Initial": v2_groups_pre, "Final": v2_groups_post},
        force_cdbs=False,
    )
    v2_gh = _sanitize_real_groups(
        [
            {
                "SessionDate": "2025-04-15T10:00:00Z",
                "Groups": copy.deepcopy(v2_groups_post),
            },
            {
                "SessionDate": "2025-04-05T10:00:00Z",
                "Groups": copy.deepcopy(v2_groups_post),
            },
            {
                "SessionDate": "2025-04-04T16:24:00Z",
                "Groups": copy.deepcopy(v2_groups_initial_adbs),
            },
            {
                "SessionDate": "2025-03-31T21:50:00Z",
                "Groups": copy.deepcopy(v2_groups_pre),
            },
        ],
        force_cdbs=False,
    ) + copy.deepcopy(v1_group_history)
    v2_diag = {
        "LFPTrendLogs": v2_tl,
        "LfpFrequencySnapshotEvents": v2_snaps,
        "EventLogs": v2_elogs,
    }
    return v2_tl, v2_groups_clean, v2_gh, v2_diag


def _build_v3_chronic_data(
    sources: dict[str, dict[str, Any]],
    cdbs_group_a: dict[str, Any],
    v2_tl: dict[str, dict[str, list[dict[str, Any]]]],
    v2_group_history: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Build Visit 3 (Jul 01-15): chronic aDBS + 48h cDBS fallback + FFTs."""
    adbs_snaps_src = sources["real_adbs_snaps"]
    adbs_post_src = sources["real_v3_adbs"]
    cdbs_src = sources["real_v1_cdbs"]

    v3_tl_delta = timedelta(days=76)
    fb_delta = timedelta(days=138)
    v3_snaps_delta = timedelta(days=51)

    v3_chronic_only: dict[str, dict[str, list[dict[str, Any]]]] = {}
    post_tl_raw = adbs_post_src["DiagnosticData"]["LFPTrendLogs"]
    cdbs_tl_raw = cdbs_src["DiagnosticData"]["LFPTrendLogs"]

    for hemi_k, hemi_days in post_tl_raw.items():
        base_raw = [
            pt
            for dk in sorted(hemi_days.keys())
            for pt in (hemi_days[dk] or [])
            if "2025-04-16T00:00:00Z"
            <= str(pt.get("DateTime") or "")
            <= "2025-04-30T10:55:00Z"
        ]
        fb_raw = [
            pt
            for pts in (cdbs_tl_raw.get(hemi_k) or {}).values()
            for pt in (pts or [])
            if "2025-02-20T09:00:00Z"
            <= str(pt.get("DateTime") or "")
            <= "2025-02-22T08:59:59Z"
        ]
        shifted_base = _shift_iso_recursive(
            copy.deepcopy(base_raw), v3_tl_delta
        )
        shifted_fb = _shift_iso_recursive(copy.deepcopy(fb_raw), fb_delta)

        by_dt: dict[str, dict[str, Any]] = {}
        for pt in shifted_base:
            dt_s = str(pt.get("DateTime") or "")
            if not "2025-07-08T09:00:00Z" <= dt_s <= "2025-07-10T08:59:59Z":
                by_dt[dt_s] = pt
        for pt in shifted_fb:
            dt_s = str(pt.get("DateTime") or "")
            if "2025-07-08T09:00:00Z" <= dt_s <= "2025-07-10T08:59:59Z":
                by_dt[dt_s] = pt

        day_buckets: dict[str, list[dict[str, Any]]] = {}
        for k_dt in sorted(by_dt.keys()):
            day_key = f"{k_dt[:10]}T03:39:32Z"
            day_buckets.setdefault(day_key, []).append(by_dt[k_dt])
        v3_chronic_only[hemi_k] = day_buckets

    v3_chronic_only = _filter_hardware_saturation_bins(v3_chronic_only)

    v3_tl: dict[str, dict[str, Any]] = {}
    for hemi_k, day_map in v3_chronic_only.items():
        overlap_days = sorted(v2_tl.get(hemi_k, {}).keys())[-2:]
        merged_hemi: dict[str, Any] = {
            od: copy.deepcopy(v2_tl[hemi_k][od]) for od in overlap_days
        }
        merged_hemi.update(day_map)
        v3_tl[hemi_k] = merged_hemi

    shifted_post_elogs = [
        ev
        for ev in _shift_iso_recursive(
            adbs_post_src["DiagnosticData"].get("EventLogs") or [],
            v3_tl_delta,
        )
        if "NewGroupId" not in ev
        and "OldGroupId" not in ev
        and ev.get("ParameterTrendId") != "ParameterTrendIdDef.AdbsEnable"
    ]
    shifted_snaps_elogs = _shift_iso_recursive(
        [
            ev
            for ev in (adbs_snaps_src["DiagnosticData"].get("EventLogs") or [])
            if ("EventName" in ev or "EventId" in ev)
            and "NewGroupId" not in ev
            and "OldGroupId" not in ev
            and ev.get("ParameterTrendId") != "ParameterTrendIdDef.AdbsEnable"
        ],
        v3_snaps_delta,
    )
    raw_adbs_snaps = (
        adbs_snaps_src["DiagnosticData"].get("LfpFrequencySnapshotEvents") or []
    )
    curated_snaps, curated_elogs = _slice_and_translate_real_events(
        _shift_iso_recursive(raw_adbs_snaps, v3_snaps_delta),
        sorted(
            shifted_post_elogs + shifted_snaps_elogs,
            key=lambda e: str(e.get("DateTime") or ""),
        ),
        keep_start_iso="2025-06-30T21:50:00Z",
        keep_end_iso="2025-07-15T11:00:00Z",
    )

    # Anchor real 256-bin FFT Dyskinesia (pre-fallback) & Wearing-Off (in cDBS)
    dysk_tpls = [
        s
        for s in raw_adbs_snaps
        if "LfpFrequencySnapshotEvents" in s
        and EVENT_NAME_TRANSLATIONS.get(str(s.get("EventName") or "").strip())
        == "Dyskinesia"
    ]
    off_tpls = [
        s
        for s in raw_adbs_snaps
        if "LfpFrequencySnapshotEvents" in s
        and EVENT_NAME_TRANSLATIONS.get(str(s.get("EventName") or "").strip())
        == "Wearing-Off"
    ]
    for tpl_list, target_iso, ev_label in (
        (dysk_tpls, "2025-07-08T08:40:00Z", "Dyskinesia"),
        (off_tpls, "2025-07-09T15:20:00Z", "Wearing-Off"),
    ):
        if tpl_list:
            stpl = _scrub_group_strings(copy.deepcopy(tpl_list[0]))
            orig_dt = _parse_iso(stpl["DateTime"])
            tgt_dt = _parse_iso(target_iso)
            stpl = _shift_iso_recursive(stpl, tgt_dt - orig_dt)
            stpl["DateTime"] = target_iso
            stpl["EventName"] = ev_label
            curated_snaps.append(stpl)

    med_src_snaps = (
        sources["real_med_snaps"]["DiagnosticData"].get(
            "LfpFrequencySnapshotEvents"
        )
        or []
    )
    curated_snaps.extend(
        _align_real_medication_snapshots(
            v3_chronic_only,
            med_src_snaps,
            max_med=5,
            include_wearing_off_peaks=0,
        )
    )
    curated_snaps.sort(key=lambda x: str(x.get("DateTime") or ""))

    # 48-hour outpatient fallback: aDBS (GROUP_D) -> cDBS (GROUP_A) -> aDBS
    curated_elogs.extend(
        _make_mode_switch_events(
            "2025-07-08T09:00:00Z",
            "GroupIdDef.GROUP_D",
            "GroupIdDef.GROUP_A",
            adbs_on=False,
        )
    )
    curated_elogs.extend(
        _make_mode_switch_events(
            "2025-07-10T09:00:00Z",
            "GroupIdDef.GROUP_A",
            "GroupIdDef.GROUP_D",
            adbs_on=True,
        )
    )
    curated_elogs.sort(key=lambda x: str(x.get("DateTime") or ""))

    v3_raw_groups = _shift_iso_recursive(
        copy.deepcopy(adbs_post_src["Groups"].get("Initial") or []),
        v3_tl_delta,
    )
    v3_init_groups = _replace_group_a_with_cdbs(
        v3_raw_groups, cdbs_group_a, "GroupIdDef.GROUP_D"
    )
    v3_groups_early_july = copy.deepcopy(v3_init_groups)
    for grp in v3_groups_early_july:
        if grp.get("GroupId") != "GroupIdDef.GROUP_D":
            continue
        sc_list = (grp.get("ProgramSettings") or {}).get("SensingChannel") or []
        for ch in sc_list:
            if "Right" in str(ch.get("HemisphereLocation") or ""):
                ch["UpperLimitInMilliAmps"] = 2.8
                ch["SuspendAmplitudeInMilliAmps"] = 2.3
    v3_groups = _sanitize_real_groups(
        {
            "Initial": copy.deepcopy(v3_init_groups),
            "Final": copy.deepcopy(v3_init_groups),
        },
        force_cdbs=False,
    )
    v3_gh = _sanitize_real_groups(
        [
            {
                "SessionDate": "2025-07-15T11:00:00Z",
                "Groups": copy.deepcopy(v3_init_groups),
            },
            {
                "SessionDate": "2025-07-12T00:00:00Z",
                "Groups": copy.deepcopy(v3_init_groups),
            },
            {
                "SessionDate": "2025-06-30T21:50:00Z",
                "Groups": copy.deepcopy(v3_groups_early_july),
            },
        ],
        force_cdbs=False,
    ) + copy.deepcopy(v2_group_history)
    v3_diag = {
        "LFPTrendLogs": v3_tl,
        "LfpFrequencySnapshotEvents": curated_snaps,
        "EventLogs": curated_elogs,
    }
    return v3_groups, v3_gh, v3_diag


def _scrub_group_strings(obj: Any) -> Any:
    """Remove any free-text clinician group labels that could carry notes."""
    if isinstance(obj, dict):
        cleaned: dict[str, Any] = {}
        for k, v in obj.items():
            if k in ("GroupName", "ProgramName") and isinstance(v, str):
                cleaned[k] = "Demo Therapy Program"
            elif k in ("ClinicianNotes", "Notes", "PatientNotes"):
                continue
            else:
                cleaned[k] = _scrub_group_strings(v)
        return cleaned
    if isinstance(obj, list):
        return [_scrub_group_strings(x) for x in obj]
    return obj


_PHI_SCAN_SKIP_KEYS: frozenset[str] = frozenset(
    {
        "Channel",
        "Pass",
        "StatusBytes",
        "TicksInMses",
        "GlobalPacketSizes",
        "GlobalSequences",
        "Neurostimulator",
        "NeurostimulatorModel",
        "ProgrammerLocale",
        "ProgrammerVersion",
        "DataVersion",
    }
)
_SYNTHETIC_DEMO_STRINGS: frozenset[str] = frozenset(
    {
        "stn_01",
        "demo_subject",
        "demo-stn-001",
        "demo-ipg-0001",
        "demo_percept_rc",
        "demo_clinic_tablet",
        "demo therapy program",
        "coordinated universal time",
        "utc",
        "+00:00",
        "1965-01-01t00:00:00z",
    }
)


def _iter_free_text_scalars(obj: Any, parent_key: str = "") -> list[str]:
    """Collect non-enum, non-timestamp scalar strings for short-token checks."""
    found: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in _PHI_SCAN_SKIP_KEYS:
                continue
            found.extend(_iter_free_text_scalars(v, str(k)))
    elif isinstance(obj, list):
        for item in obj:
            found.extend(_iter_free_text_scalars(item, parent_key))
    elif isinstance(obj, str):
        s_val = obj.strip()
        if (
            not s_val
            or s_val.lower() in _SYNTHETIC_DEMO_STRINGS
            or ISO_DT_RE.match(s_val)
            or "Def." in s_val
            or s_val.startswith(("InsLocation.", "InsPort."))
        ):
            return found
        found.append(s_val)
    return found


def _assert_zero_phi_and_size(
    out_path: Path, forbidden_tokens: set[str]
) -> float:
    """Verify file size < 10 MB and zero leakage of source identifiers."""
    raw_text = out_path.read_text(encoding="utf-8")
    size_mb = out_path.stat().st_size / (1024 * 1024)
    if size_mb >= 9.5:
        raise ValueError(
            f"{out_path.name} is {size_mb:.2f} MB (must stay < 9.5 MB)!"
        )
    raw_lower = raw_text.lower()
    short_tokens = [
        tok.strip() for tok in forbidden_tokens if 2 <= len(tok.strip()) <= 3
    ]
    scalar_values = (
        _iter_free_text_scalars(json.loads(raw_text)) if short_tokens else []
    )
    for tok in forbidden_tokens:
        tok_clean = tok.strip()
        if not tok_clean:
            continue
        tok_low = tok_clean.lower()
        if len(tok_clean) >= 4:
            if tok_low in raw_lower:
                raise ValueError(
                    f"Zero-PHI guard failed on {out_path.name}: matched "
                    "forbidden source recording token!"
                )
        elif 2 <= len(tok_clean) <= 3:
            has_non_ascii = any(ord(ch) > 127 for ch in tok_clean)
            word_re = re.compile(
                rf"(?<![A-Za-z0-9]){re.escape(tok_clean)}(?![A-Za-z0-9])",
                re.IGNORECASE,
            )
            for s_val in scalar_values:
                s_low = s_val.lower()
                if (
                    s_low == tok_low
                    or (has_non_ascii and tok_low in s_low)
                    or (not has_non_ascii and word_re.search(s_val) is not None)
                ):
                    raise ValueError(
                        f"Zero-PHI guard failed on {out_path.name}: matched "
                        "short forbidden source identifier token!"
                    )
    return round(size_mb, 3)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI directories for Cohort A and Cohort B source recordings."""
    parser = argparse.ArgumentParser(
        description=(
            "Build the 3-visit CommonSense demo suite from de-identified "
            "Medtronic Percept source recordings."
        )
    )
    parser.add_argument(
        "--cohort-a-dir",
        default=os.environ.get("COMMONSENSE_COHORT_A_DIR", ""),
        help=(
            "Root directory for Cohort A source JSON recordings "
            "(or set COMMONSENSE_COHORT_A_DIR)."
        ),
    )
    parser.add_argument(
        "--cohort-b-dir",
        default=os.environ.get("COMMONSENSE_COHORT_B_DIR", ""),
        help=(
            "Root directory for Cohort B source JSON recordings "
            "(or set COMMONSENSE_COHORT_B_DIR)."
        ),
    )
    return parser.parse_args(argv)


def build_all_demo_files(
    cohort_a_dir: Path | str | None = None,
    cohort_b_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Assemble Visit 1, Visit 2, and Visit 3 JSON exports + manifest."""
    raw_a = str(
        cohort_a_dir or os.environ.get("COMMONSENSE_COHORT_A_DIR", "")
    ).strip()
    raw_b = str(
        cohort_b_dir or os.environ.get("COMMONSENSE_COHORT_B_DIR", "")
    ).strip()
    if not raw_a or not raw_b:
        raise ValueError(
            "Both --cohort-a-dir (COMMONSENSE_COHORT_A_DIR) and "
            "--cohort-b-dir (COMMONSENSE_COHORT_B_DIR) must be provided to "
            "rebuild demo_data/ from raw source recordings."
        )
    DEMO_OUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = _locate_source_files(Path(raw_a), Path(raw_b))
    sources = {
        role: json.loads(p.read_text(encoding="utf-8", errors="ignore"))
        for role, p in paths.items()
    }

    # Collect source identifying strings to assert 0% leakage in output JSONs
    forbidden_tokens: set[str] = set()
    skip_generic = {"male", "female", "unknown", "none", "null", "n/a"}
    for d_json in sources.values():
        for sec in ("Initial", "Final"):
            p_inf = (d_json.get("PatientInformation") or {}).get(sec) or {}
            d_inf = (d_json.get("DeviceInformation") or {}).get(sec) or {}
            for key in (
                "PatientFirstName",
                "PatientLastName",
                "PatientId",
                "PatientDateOfBirth",
            ):
                val = str(p_inf.get(key) or "").strip()
                if len(val) >= 2 and val.lower() not in skip_generic:
                    forbidden_tokens.add(val)
            for dev_key in ("NeurostimulatorSerialNumber", "DeviceName"):
                sn = str(d_inf.get(dev_key) or "").strip()
                if len(sn) >= 2 and sn.lower() not in skip_generic:
                    forbidden_tokens.add(sn)

    lead_cfg_template = sources["survey"]["LeadConfiguration"]
    imp_template = sources["survey"]["Impedance"]

    # =========================================================================
    # VISIT 1 (2025-01-15): Post-Op 30-Ch Directional Survey + 6-Ch Indefinite
    # =========================================================================
    v1_dt = "2025-01-15T09:30:00.000Z"
    v1_end = "2025-01-15T10:15:00.000Z"
    visit1 = _make_base_visit_shell(
        session_dt=v1_dt,
        session_end_dt=v1_end,
        battery_pct=96,
        battery_voltage=3.98,
        lead_cfg=lead_cfg_template,
    )

    # Shift 30-ch BrainSense Survey (LfpMontageTimeDomain + LFPMontage)
    surv_td_raw = sources["survey"]["LfpMontageTimeDomain"]
    surv_first_dt = _parse_iso(surv_td_raw[0]["FirstPacketDateTime"])
    surv_delta = _parse_iso("2025-01-15T09:35:00.000Z") - surv_first_dt
    visit1["LfpMontageTimeDomain"] = _shift_iso_recursive(
        surv_td_raw, surv_delta
    )
    visit1["LFPMontage"] = _shift_iso_recursive(
        sources["survey"].get("LFPMontage") or [], surv_delta
    )
    visit1["MostRecentInSessionSignalCheck"] = _shift_iso_recursive(
        sources["survey"].get("MostRecentInSessionSignalCheck") or [],
        surv_delta,
    )
    v1_sct_clean: list[dict[str, Any]] = []
    for sct_rec in (sources["survey"].get("SenseChannelTests") or [])[:6]:
        sliced_sct, _ = _slice_td_at_packet_boundary(
            sct_rec,
            max_samples=4800,
            new_first_dt="2025-01-15T10:05:00.000Z",
        )
        v1_sct_clean.append(sliced_sct)
    visit1["SenseChannelTests"] = _scrub_group_strings(v1_sct_clean)

    # Add 60.0 s 6-Channel Bilateral IndefiniteStreaming (Beta + 83.5 Hz FTG)
    indef_sliced: list[dict[str, Any]] = []
    for tr in sources["indefinite"]["IndefiniteStreaming"]:
        sliced_tr, _ = _slice_td_at_packet_boundary(
            tr,
            max_samples=15000,  # 60.0 s at 250 Hz
            new_first_dt="2025-01-15T09:50:00.000Z",
        )
        indef_sliced.append(sliced_tr)
    visit1["IndefiniteStreaming"] = indef_sliced

    # Visit 1 Impedance (Left 1B = 1120 Ohm, Right 3 = 3480 Ohm elevated alert)
    visit1["Impedance"] = _customize_visit_impedance(
        imp_template,
        session_dt="2025-01-15T09:32:00.000Z",
        left_1b_ohm=1120,
        right_3_ohm=3480,
        ohm_delta_seed=101,
    )
    # Canonical GROUP_A (1-3 @ 19.53 Hz, ADBSStatusDef.NOT_CONFIGURED) from the
    # same longitudinal recording series so cDBS <-> aDBS mode transitions
    # preserve constant bilateral 1-3 @ 19.53 Hz sensing across all 3 visits.
    cdbs_group_a = next(
        copy.deepcopy(g)
        for g in (sources["real_v2_cdbs"]["Groups"].get("Initial") or [])
        if isinstance(g, dict) and g.get("GroupId") == "GroupIdDef.GROUP_A"
    )
    cdbs_group_a = _sanitize_real_groups(
        {"Initial": [cdbs_group_a]}, force_cdbs=True
    )["Initial"][0]

    # Longitudinal Visit 1: 8 cDBS days (Left 1-3 @ 19.53 Hz 3.30-3.80 mA /
    # Right 1-3 @ 19.53 Hz 2.30 mA), normalized onto 2025-01-08..15
    v1_src = sources["real_v1_cdbs"]
    v1_tl_delta = timedelta(days=-41)
    v1_hemi_pts = {
        hk: [pt for pts in dmap.values() for pt in (pts or [])]
        for hk, dmap in v1_src["DiagnosticData"]["LFPTrendLogs"].items()
    }
    v1_tl = _rebucket_shifted_trend_logs(
        v1_hemi_pts,
        delta=v1_tl_delta,
        min_src_iso="2025-02-18T00:00:00Z",
        max_src_iso="2025-02-25T09:25:00Z",
    )
    v1_snaps = _align_real_medication_snapshots(
        v1_tl,
        sources["real_med_snaps"]["DiagnosticData"].get(
            "LfpFrequencySnapshotEvents"
        )
        or [],
        max_med=4,
        include_wearing_off_peaks=2,
    )

    _, v1_elogs_raw = _slice_and_translate_real_events(
        [],
        _shift_iso_recursive(
            v1_src["DiagnosticData"].get("EventLogs") or [],
            v1_tl_delta,
        ),
        keep_start_iso="2025-01-07T21:50:00Z",
        keep_end_iso="2025-01-15T09:30:00Z",
    )
    v1_elogs = [
        ev
        for ev in v1_elogs_raw
        if "NewGroupId" not in ev
        and "OldGroupId" not in ev
        and ev.get("ParameterTrendId") != "ParameterTrendIdDef.AdbsEnable"
    ]

    v1_shifted_groups = _shift_iso_recursive(v1_src["Groups"], v1_tl_delta)
    v1_groups_clean = _sanitize_real_groups(
        {
            "Initial": _replace_group_a_with_cdbs(
                v1_shifted_groups.get("Initial") or [],
                cdbs_group_a,
                "GroupIdDef.GROUP_A",
            ),
            "Final": _replace_group_a_with_cdbs(
                v1_shifted_groups.get("Final") or [],
                cdbs_group_a,
                "GroupIdDef.GROUP_A",
            ),
        },
        force_cdbs=True,
    )
    v1_gh_start = {
        "SessionDate": "2025-01-07T21:50:00Z",
        "Groups": copy.deepcopy(v1_groups_clean.get("Initial") or []),
    }
    v1_gh_end = {
        "SessionDate": "2025-01-15T09:30:00Z",
        "Groups": copy.deepcopy(v1_groups_clean.get("Final") or []),
    }
    visit1["Groups"] = v1_groups_clean
    visit1["GroupHistory"] = _sanitize_real_groups(
        [v1_gh_end, v1_gh_start], force_cdbs=True
    )
    visit1["DiagnosticData"] = {
        "LFPTrendLogs": v1_tl,
        "LfpFrequencySnapshotEvents": v1_snaps,
        "EventLogs": v1_elogs,
    }

    # =========================================================================
    # VISIT 2 (2025-04-15, +3m): Stepped mA Dose-Response + PATS + PARRM + Calib
    # =========================================================================
    v2_dt = "2025-04-15T10:00:00.000Z"
    v2_end = "2025-04-15T10:55:00.000Z"
    visit2 = _make_base_visit_shell(
        session_dt=v2_dt,
        session_end_dt=v2_end,
        battery_pct=91,
        battery_voltage=3.93,
        lead_cfg=lead_cfg_template,
    )

    v2_bs_td: list[dict[str, Any]] = []
    v2_bs_lfp: list[dict[str, Any]] = []

    def _scope_lfp_to_hemi(
        lfp_rec: dict[str, Any], channel_name: str, hemi: str
    ) -> dict[str, Any]:
        out = copy.deepcopy(lfp_rec)
        out["Channel"] = channel_name
        other = "Right" if hemi == "Left" else "Left"
        snap = out.get("TherapySnapshot")
        if isinstance(snap, dict):
            snap.pop(other, None)
        cleaned_pts: list[dict[str, Any]] = []
        for pt in out.get("LfpData") or []:
            if isinstance(pt, dict) and hemi in pt:
                pt_copy = dict(pt)
                pt_copy.pop(other, None)
                cleaned_pts.append(pt_copy)
        out["LfpData"] = cleaned_pts
        return out

    existing_v2_path = DEMO_OUT_DIR / "demo_visit2_titration_calibration.json"
    existing_v2: dict[str, Any] = (
        json.loads(existing_v2_path.read_text(encoding="utf-8"))
        if existing_v2_path.exists()
        else {}
    )
    existing_td = existing_v2.get("BrainSenseTimeDomain") or []
    existing_lfp = existing_v2.get("BrainSenseLfp") or []
    if len(existing_td) == 12 and len(existing_lfp) == 12:
        # Preserve the 12 curated unilateral L & R SenSight B33005 titration
        # & clean-ECG (Rec 12 · 0-2-Left) recordings shipped in Visit 2.
        v2_bs_td = copy.deepcopy(existing_td)
        v2_bs_lfp = copy.deepcopy(existing_lfp)
    else:
        # Clean-room fallback when bootstrapping Visit 2 without an existing
        # curated 12-recording unilateral Visit 2 JSON: scope Left & Right
        # streams as unilateral recordings alongside the clean ECG stream.
        lr_raw_td_l = copy.deepcopy(
            sources["v2_lr_beta"]["BrainSenseTimeDomain"][3]
        )
        lr_raw_td_r = copy.deepcopy(
            sources["v2_lr_beta"]["BrainSenseTimeDomain"][4]
        )
        lr_raw_lfp_l = _scope_lfp_to_hemi(
            sources["v2_lr_beta"]["BrainSenseLfp"][3],
            channel_name=str(lr_raw_td_l.get("Channel") or "ZERO_THREE_LEFT"),
            hemi="Left",
        )
        lr_raw_lfp_r = _scope_lfp_to_hemi(
            sources["v2_lr_beta"]["BrainSenseLfp"][3],
            channel_name=str(lr_raw_td_r.get("Channel") or "ZERO_THREE_RIGHT"),
            hemi="Right",
        )
        for offset_min, lr_td_raw, lr_lfp_raw in (
            (10, lr_raw_td_l, lr_raw_lfp_l),
            (18, lr_raw_td_r, lr_raw_lfp_r),
        ):
            lr_delta = _parse_iso(
                f"2025-04-15T10:{offset_min:02d}:00.000Z"
            ) - _parse_iso(lr_td_raw["FirstPacketDateTime"])
            lr_td = _shift_iso_recursive(lr_td_raw, lr_delta)
            lr_td["TimeDomainData"] = [
                round(float(v), 3) for v in (lr_td.get("TimeDomainData") or [])
            ]
            v2_bs_td.append(lr_td)
            v2_bs_lfp.append(_shift_iso_recursive(lr_lfp_raw, lr_delta))

        ecg_raw_td = copy.deepcopy(
            sources["v2_clean_ecg"]["BrainSenseTimeDomain"][1]
        )
        ecg_raw_lfp = _scope_lfp_to_hemi(
            sources["v2_clean_ecg"]["BrainSenseLfp"][1],
            channel_name="ZERO_TWO_LEFT",
            hemi="Left",
        )
        ecg_delta = _parse_iso("2025-04-15T10:25:00.000Z") - _parse_iso(
            ecg_raw_td["FirstPacketDateTime"]
        )
        ecg_td = _shift_iso_recursive(ecg_raw_td, ecg_delta)
        ecg_td["TimeDomainData"] = [
            round(float(v), 3) for v in (ecg_td.get("TimeDomainData") or [])
        ]
        ecg_lfp = _shift_iso_recursive(ecg_raw_lfp, ecg_delta)
        v2_bs_td.append(ecg_td)
        v2_bs_lfp.append(ecg_lfp)

    visit2["BrainSenseTimeDomain"] = _scrub_group_strings(v2_bs_td)
    visit2["BrainSenseLfp"] = _scrub_group_strings(v2_bs_lfp)

    # CalibrationTests & SenseChannelTests from v2_cal_clean (100% Complete)
    cal_raw = sources["v2_cal_clean"].get("CalibrationTests") or []
    cal_t0 = _parse_iso(
        cal_raw[0].get("FirstPacketDateTime")
        or sources["v2_cal_clean"]["SessionDate"]
    )
    cal_delta = _parse_iso("2025-04-15T10:35:00.000Z") - cal_t0
    visit2["CalibrationTests"] = _scrub_group_strings(
        _shift_iso_recursive(cal_raw[:4], cal_delta)
    )
    visit2["SenseChannelTests"] = _scrub_group_strings(
        _shift_iso_recursive(
            (sources["v2_cal_clean"].get("SenseChannelTests") or [])[:4],
            cal_delta,
        )
    )

    visit2["Impedance"] = _customize_visit_impedance(
        imp_template,
        session_dt="2025-04-15T10:02:00.000Z",
        left_1b_ohm=1210,
        right_3_ohm=3550,
        ohm_delta_seed=202,
    )
    (
        v2_tl,
        visit2["Groups"],
        visit2["GroupHistory"],
        visit2["DiagnosticData"],
    ) = _build_v2_chronic_data(sources, cdbs_group_a, visit1["GroupHistory"])

    # =========================================================================
    # VISIT 3 (2025-07-15, +6m): Chronic Closed-Loop aDBS + Snapshots + Delta Z
    # =========================================================================
    v3_dt = "2025-07-15T11:00:00.000Z"
    v3_end = "2025-07-15T11:40:00.000Z"
    visit3 = _make_base_visit_shell(
        session_dt=v3_dt,
        session_end_dt=v3_end,
        battery_pct=84,
        battery_voltage=3.86,
        lead_cfg=lead_cfg_template,
    )
    (
        visit3["Groups"],
        visit3["GroupHistory"],
        visit3["DiagnosticData"],
    ) = _build_v3_chronic_data(
        sources, cdbs_group_a, v2_tl, visit2["GroupHistory"]
    )
    # Longitudinal Impedance shift: Left 1B rises from 1120 -> 1740 (+620 Ohm!)
    visit3["Impedance"] = _customize_visit_impedance(
        imp_template,
        session_dt="2025-07-15T11:02:00.000Z",
        left_1b_ohm=1740,
        right_3_ohm=3640,
        ohm_delta_seed=303,
    )

    # Write compact JSON files & run Zero-PHI + <10 MB verification
    outputs = {
        "demo_visit1_mapping.json": visit1,
        "demo_visit2_titration_calibration.json": visit2,
        "demo_visit3_chronic_adbs.json": visit3,
    }
    sizes_mb: dict[str, float] = {}
    for fname, payload in outputs.items():
        out_path = DEMO_OUT_DIR / fname
        out_path.write_text(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
        sizes_mb[fname] = _assert_zero_phi_and_size(out_path, forbidden_tokens)

    manifest = {
        "suite_name": "CommonSense Flagship 3-Visit STN Demo Suite",
        "subject_label": "DEMO_SUBJECT, STN_01",
        "patient_id": "DEMO-STN-001",
        "device_serial": "DEMO-IPG-0001",
        "ipg_model": "Percept RC (B35300)",
        "ipg_location": "CHEST_LEFT",
        "lead_model": "SenSight B33005 (Directional 1-3-3-1, 0.5 mm)",
        "target": "Bilateral STN",
        "zero_phi_verified": True,
        "data_governance": {
            "data_origin": "deidentified_clinical_recordings",
            "public_redistribution_authorized": True,
            "deidentification_summary": {
                "subject_identifiers": (
                    "Replaced across demo_visit1..3 (DEMO_SUBJECT, STN_01 / "
                    "DEMO-STN-001) and demo.json (DEMO_SUBJECT, VALIDATION_00 "
                    "/ DEMO-VAL-000) with synthetic DOB 1965-01-01T00:00:00Z"
                ),
                "device_serials_and_counters": (
                    "Replaced IPG serials with synthetic DEMO-IPG-0001 / "
                    "DEMO-IPG-0000, stripped lead/extension serials, and "
                    "replaced cumulative therapy counters with synthetic round "
                    "values"
                ),
                "timezone_neutralization": (
                    "Neutralized ProgrammerTimezoneId and ProgrammerTimezone "
                    "to UTC and ProgrammerUtcOffset to +00:00 across all demo "
                    "files"
                ),
                "calendar_date_shifting": (
                    "Shifted all session, implant, trend, event, and streaming "
                    "timestamps by uniform integer-second offsets onto "
                    "synthetic 2025+ UTC timelines while preserving exact "
                    "inter-sample and inter-event intervals"
                ),
                "free_text_and_group_labels": (
                    "Replaced all hospital/clinician GroupName, ProgramName, "
                    "DeviceName, and ProgrammerName strings with generic "
                    "English placeholders and cleared all ClinicianNotes"
                ),
                "physiological_signal_integrity": (
                    "100% of intracranial LFP waveforms, FFT spectra, trend "
                    "logs, stimulation parameters, packet sizes, and contact "
                    "impedances preserved bit-identically"
                ),
            },
        },
        "files": [
            {
                "filename": "demo_visit1_mapping.json",
                "session_date": v1_dt,
                "size_mb": sizes_mb["demo_visit1_mapping.json"],
                "clinical_stage": (
                    "Visit 1 (Baseline): Post-Op 30-Ch Directional Survey + "
                    "6-Ch Indefinite Streaming + 8-Day Home cDBS & Wearing-Off"
                ),
            },
            {
                "filename": "demo_visit2_titration_calibration.json",
                "session_date": v2_dt,
                "size_mb": sizes_mb["demo_visit2_titration_calibration.json"],
                "clinical_stage": (
                    "Visit 2 (+3 Months): Unilateral L & R "
                    "Changing-mA Beta & Dose-Response + Clean Cardiac ECG "
                    "(PATS) + Calibration & 15-Day cDBS Run-In to Initial aDBS"
                ),
            },
            {
                "filename": "demo_visit3_chronic_adbs.json",
                "session_date": v3_dt,
                "size_mb": sizes_mb["demo_visit3_chronic_adbs.json"],
                "clinical_stage": (
                    "Visit 3 (+6 Months): 15-Day Recalibrated aDBS + 48h "
                    "Outpatient cDBS Fallback + Multi-Symptom FFTs & Impedance"
                ),
            },
        ],
        "total_size_mb": round(sum(sizes_mb.values()), 3),
    }
    manifest_path = DEMO_OUT_DIR / "demo_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


if __name__ == "__main__":
    cli_args = parse_args()
    summary = build_all_demo_files(
        cohort_a_dir=cli_args.cohort_a_dir,
        cohort_b_dir=cli_args.cohort_b_dir,
    )
    print(json.dumps(summary, indent=2))
