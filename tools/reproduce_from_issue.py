"""Synthesize a runnable Zero-PHI Percept JSON from a bug report skeleton.

Usage:
    pixi run --locked python tools/reproduce_from_issue.py \\
        --input CommonSense_Diagnostic_ERR-XXXXXX.json \\
        --output /tmp/repro_percept.json
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np

_FENCED_JSON_RE = re.compile(r"```json\s*(\{.*?\})\s*```", re.DOTALL)

_DIRECTIONAL_CONTACTS = (
    "Zero",
    "OneA",
    "OneB",
    "OneC",
    "TwoA",
    "TwoB",
    "TwoC",
    "Three",
)
_RING_CONTACTS = ("Zero", "One", "Two", "Three")


def extract_skeleton_from_payload(raw_input: str | dict[str, Any]) -> dict:
    """Extract `repro_skeleton` from a report dict, JSON string, or Issue MD."""
    if isinstance(raw_input, dict):
        if "repro_skeleton" in raw_input and isinstance(
            raw_input["repro_skeleton"], dict
        ):
            return raw_input["repro_skeleton"]
        return raw_input

    text = str(raw_input).strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return extract_skeleton_from_payload(parsed)
    except ValueError:
        pass

    for match in reversed(list(_FENCED_JSON_RE.finditer(text))):
        try:
            block = json.loads(match.group(1))
        except ValueError:
            continue
        if isinstance(block, dict):
            if "repro_skeleton" in block:
                return block["repro_skeleton"]
            if "streams" in block or "top_level_keys" in block:
                return block

    raise ValueError(
        "Could not locate a valid `repro_skeleton` JSON object in input."
    )


def _synth_waveform(
    rng: np.random.Generator,
    n_samples: int,
    fs_hz: float,
    n_nans: int = 0,
) -> list[float]:
    """Generate a synthetic LFP waveform (`1/f` + 20 Hz beta) with `n_nans`."""
    if n_samples <= 0:
        return []
    t = np.arange(n_samples, dtype=np.float64) / max(1.0, float(fs_hz))
    sig = (
        14.0 * np.sin(2.0 * math.pi * 20.0 * t)
        + 5.0 * np.sin(2.0 * math.pi * 8.0 * t)
        + rng.normal(0.0, 4.5, size=n_samples)
    )
    sig = np.round(sig, 4)
    if n_nans > 0:
        nan_cnt = min(int(n_nans), n_samples)
        idx = np.linspace(0, n_samples - 1, num=nan_cnt, dtype=int)
        sig[idx] = np.nan
    return [float(x) for x in sig]


def _expand_packet_rle(
    packet_rle: list[list[int]] | None, n_samples: int
) -> tuple[str, str]:
    """Reconstruct `GlobalPacketSizes` and `TicksInMses` strings from RLE."""
    sizes: list[int] = []
    if isinstance(packet_rle, list):
        for pair in packet_rle:
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                sz = max(1, int(pair[0]))
                cnt = max(0, int(pair[1]))
                sizes.extend([sz] * min(cnt, 50000))
    if not sizes and n_samples > 0:
        n_pkts = max(1, int(round(n_samples / 62.5)))
        sizes = [62 if i % 2 == 0 else 63 for i in range(n_pkts)]

    ticks: list[int] = []
    cur_ms = 1000
    for sz in sizes:
        ticks.append(cur_ms)
        cur_ms += max(4, int(round(sz * 4.0)))
    return (
        ",".join(str(s) for s in sizes),
        ",".join(str(t) for t in ticks),
    )


def synthesize_percept_json_from_skeleton(
    report_or_skeleton: str | dict[str, Any],
    seed: int = 42,
) -> dict[str, Any]:
    """Deterministically reconstruct a synthetic Percept JSON for debugging."""
    skel = extract_skeleton_from_payload(report_or_skeleton)
    rng = np.random.default_rng(seed)

    dev_model = str(skel.get("device_model") or "B35300")
    base_dt = datetime(2025, 1, 15, 10, 0, 0, tzinfo=timezone.utc)

    leads_raw = skel.get("leads") or [
        {"hemisphere": "LEFT", "model": "LEAD_B33005", "target": "STN"},
        {"hemisphere": "RIGHT", "model": "LEAD_B33005", "target": "STN"},
    ]
    lead_objs: list[dict[str, Any]] = []
    is_directional = False
    for idx, ld in enumerate(leads_raw[:2]):
        hemi = (
            "Left"
            if "LEFT" in str(ld.get("hemisphere", "")).upper()
            else ("Right")
        )
        m_code = str(ld.get("model") or "LEAD_B33005")
        if "B33005" in m_code or "B33015" in m_code:
            is_directional = True
        tgt = str(ld.get("target") or "STN")
        elec_nums = "0, 1, 2, 3" if idx == 0 else "8, 9, 10, 11"
        lead_objs.append(
            {
                "Hemisphere": f"HemisphereLocationDef.{hemi}",
                "Model": f"LeadModelDef.{m_code}",
                "LeadLocation": f"BrainLocationDef.{tgt}",
                "Target": f"BrainTargetDef.{tgt}",
                "ElectrodeNumber": elec_nums,
            }
        )

    doc: dict[str, Any] = {
        "SessionDate": base_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "SessionEndDate": (base_dt + timedelta(minutes=30)).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
        "ProgrammerSoftwareVersion": "3.0.0",
        "PatientInformation": {
            "Initial": {
                "PatientFirstName": "CASE_01",
                "PatientLastName": "SYNTHETIC_REPRO",
                "PatientId": "REPRO-0001",
                "PatientGender": "PatientGenderDef.UNKNOWN",
                "PatientDateOfBirth": "1970-01-01T00:00:00Z",
                "Diagnosis": "DiagnosisDef.PARKINSONS_DISEASE",
            },
            "Final": {
                "PatientFirstName": "CASE_01",
                "PatientLastName": "SYNTHETIC_REPRO",
                "PatientId": "REPRO-0001",
                "PatientGender": "PatientGenderDef.UNKNOWN",
                "PatientDateOfBirth": "1970-01-01T00:00:00Z",
                "Diagnosis": "DiagnosisDef.PARKINSONS_DISEASE",
            },
        },
        "DeviceInformation": {
            "Initial": {
                "Neurostimulator": "Percept",
                "NeurostimulatorModel": dev_model,
                "NeurostimulatorSerialNumber": "REPRO-IPG-0001",
                "NeurostimulatorLocation": "InsLocation.CHEST_LEFT",
                "DeviceDateTime": base_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            },
            "Final": {
                "Neurostimulator": "Percept",
                "NeurostimulatorModel": dev_model,
                "NeurostimulatorSerialNumber": "REPRO-IPG-0001",
                "NeurostimulatorLocation": "InsLocation.CHEST_LEFT",
                "DeviceDateTime": base_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            },
        },
        "BatteryInformation": {"BatteryPercentage": 92},
        "LeadConfiguration": {"Initial": lead_objs, "Final": lead_objs},
    }

    bs_lfp_entries: list[dict[str, Any]] = []
    for st_idx, st_desc in enumerate(skel.get("streams") or []):
        if not isinstance(st_desc, dict):
            continue
        sec_name = str(st_desc.get("section") or "BrainSenseTimeDomain")
        ch_tok = str(st_desc.get("channel") or "ZERO_TWO_LEFT")
        fs_hz = float(st_desc.get("fs_hz") or 250.0)
        n_samp = max(0, int(st_desc.get("n_samples") or 0))
        n_nans = max(0, int(st_desc.get("n_nans") or 0))
        pkt_str, tick_str = _expand_packet_rle(
            st_desc.get("packet_rle"), n_samp
        )
        pkt_dt = (base_dt + timedelta(minutes=st_idx)).strftime(
            "%Y-%m-%dT%H:%M:%S.000Z"
        )
        rec_obj: dict[str, Any] = {
            "FirstPacketDateTime": pkt_dt,
            "Channel": ch_tok,
            "SampleRateInHz": fs_hz,
            "TicksInMses": tick_str,
            "GlobalPacketSizes": pkt_str,
            "GlobalSequences": ",".join(
                str(i % 256) for i in range(max(1, len(pkt_str.split(","))))
            ),
            "TimeDomainData": _synth_waveform(rng, n_samp, fs_hz, n_nans),
        }
        doc.setdefault(sec_name, []).append(rec_obj)

        paired_len = int(st_desc.get("paired_2hz_len") or 0)
        if sec_name == "BrainSenseTimeDomain" and paired_len > 0:
            lfp_pts = [
                {
                    "TicksInMs": idx_p * 500,
                    "Left": {
                        "LFP": int(220 + 35 * math.sin(idx_p * 0.2)),
                        "mA": 1.8,
                    },
                    "Right": {
                        "LFP": int(195 + 30 * math.cos(idx_p * 0.2)),
                        "mA": 1.6,
                    },
                }
                for idx_p in range(paired_len)
            ]
            bs_lfp_entries.append(
                {
                    "FirstPacketDateTime": pkt_dt,
                    "Channel": ch_tok,
                    "SampleRateInHz": 2.0,
                    "TherapySnapshot": {
                        "Left": {
                            "FrequencyInHertz": 19,
                            "PulseRateInHertz": 130,
                            "UpperLfpThreshold": 320,
                            "LowerLfpThreshold": 140,
                        },
                        "Right": {
                            "FrequencyInHertz": 20,
                            "PulseRateInHertz": 130,
                            "UpperLfpThreshold": 300,
                            "LowerLfpThreshold": 130,
                        },
                    },
                    "LfpData": lfp_pts,
                }
            )
    if bs_lfp_entries:
        doc["BrainSenseLfp"] = bs_lfp_entries

    trend_info = skel.get("trend_logs") or {}
    diag_block: dict[str, Any] = {}
    if isinstance(trend_info, dict) and trend_info.get("present"):
        logs_obj: dict[str, dict[str, list[dict[str, Any]]]] = {}
        days_map = trend_info.get("days_per_hemi") or {}
        rows_map = trend_info.get("rows_per_hemi") or {}
        for hemi_tok in trend_info.get("hemispheres") or ["LEFT", "RIGHT"]:
            hemi_enum = (
                "HemisphereLocationDef.Left"
                if "LEFT" in str(hemi_tok).upper()
                else "HemisphereLocationDef.Right"
            )
            n_days = max(1, int(days_map.get(hemi_tok, 3)))
            tot_rows = max(n_days, int(rows_map.get(hemi_tok, n_days * 24)))
            per_day = max(1, tot_rows // n_days)
            hemi_days: dict[str, list[dict[str, Any]]] = {}
            for d_idx in range(n_days):
                day_dt = base_dt - timedelta(days=n_days - 1 - d_idx)
                day_key = day_dt.strftime("%Y-%m-%dT00:00:00Z")
                entries = []
                step_min = max(10, int(1440 // max(1, per_day)))
                for r_i in range(min(per_day, 144)):
                    ts = (
                        day_dt.replace(hour=0, minute=0, second=0)
                        + timedelta(minutes=r_i * step_min)
                    ).strftime("%Y-%m-%dT%H:%M:%SZ")
                    entries.append(
                        {
                            "DateTime": ts,
                            "LFP": float(
                                round(210.0 + 40.0 * math.sin(r_i * 0.25), 2)
                            ),
                            "AmplitudeInMilliAmps": 1.8,
                        }
                    )
                hemi_days[day_key] = entries
            logs_obj[hemi_enum] = hemi_days
        diag_block["LFPTrendLogs"] = logs_obj

    snap_cnt = int(skel.get("snapshot_events_count") or 0)
    if snap_cnt > 0:
        freqs = [round(i * 0.98, 2) for i in range(98)]
        snaps = []
        for s_i in range(min(snap_cnt, 16)):
            ev_dt = (base_dt - timedelta(hours=s_i * 4)).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            )
            bins = [
                round(
                    1.5 / (1.0 + 0.08 * f)
                    + 0.6 * math.exp(-((f - 20.0) ** 2) / 12.0),
                    4,
                )
                for f in freqs
            ]
            snaps.append(
                {
                    "DateTime": ev_dt,
                    "EventID": s_i + 1,
                    "EventName": f"Synthetic Event {s_i + 1}",
                    "LFP": True,
                    "LfpFrequencySnapshotEvents": {
                        "HemisphereLocationDef.Left": {
                            "SenseID": "SensingChannel.ZERO_TWO_LEFT",
                            "FFTBinData": bins,
                            "Frequency": freqs,
                        },
                        "HemisphereLocationDef.Right": {
                            "SenseID": "SensingChannel.ZERO_TWO_RIGHT",
                            "FFTBinData": bins,
                            "Frequency": freqs,
                        },
                    },
                }
            )
        diag_block["LfpFrequencySnapshotEvents"] = snaps

    if diag_block:
        doc["DiagnosticData"] = diag_block

    imp_visits = skel.get("impedance_visits") or []
    if imp_visits:
        contacts = _DIRECTIONAL_CONTACTS if is_directional else _RING_CONTACTS
        imp_arr: list[dict[str, Any]] = []
        for v_desc in imp_visits:
            st_enum = str(v_desc.get("status_enum") or "OK")
            rem_short = int(v_desc.get("n_short") or 0)
            rem_high = int(v_desc.get("n_high") or 0)
            hemi_list: list[dict[str, Any]] = []
            for h_lbl in ("Left", "Right"):
                mono_items: list[dict[str, Any]] = []
                for c_idx, c_name in enumerate(contacts):
                    val_z = 1150 + c_idx * 65
                    if rem_short > 0:
                        val_z = 160
                        rem_short -= 1
                    elif rem_high > 0:
                        val_z = 4850
                        rem_high -= 1
                    mono_items.append(
                        {
                            "Electrode1": "ElectrodeDef.Case",
                            "Electrode2": f"ElectrodeDef.{c_name}",
                            "ResultValue": val_z,
                        }
                    )
                bi_items: list[dict[str, Any]] = []
                for i_c in range(len(contacts)):
                    for j_c in range(i_c + 1, len(contacts)):
                        bi_items.append(
                            {
                                "Electrode1": f"ElectrodeDef.{contacts[i_c]}",
                                "Electrode2": f"ElectrodeDef.{contacts[j_c]}",
                                "ResultValue": 1650 + (i_c + j_c) * 45,
                            }
                        )
                hemi_list.append(
                    {
                        "Hemisphere": f"HemisphereLocationDef.{h_lbl}",
                        "SessionImpedance": {
                            "Monopolar": mono_items,
                            "Bipolar": bi_items,
                        },
                    }
                )
            imp_arr.append(
                {
                    "ImpedanceStatus": f"ImpedanceStateDef.{st_enum}",
                    "TestCurrentMA": 0.07,
                    "Hemisphere": hemi_list,
                }
            )
        doc["Impedance"] = imp_arr

    return doc


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint to generate a synthetic Percept JSON from a report."""
    parser = argparse.ArgumentParser(
        description=(
            "Synthesize a Zero-PHI Medtronic Percept JSON from a CommonSense "
            "diagnostic report or GitHub Issue skeleton."
        )
    )
    parser.add_argument(
        "--input",
        "-i",
        required=True,
        help="Path to diagnostic .json report or GitHub Issue .md file.",
    )
    parser.add_argument(
        "--output",
        "-o",
        required=True,
        help="Output path for the synthesized Percept .json file.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic PRNG seed (default: 42).",
    )
    args = parser.parse_args(argv)

    raw_text = Path(args.input).read_text(encoding="utf-8")
    synth_doc = synthesize_percept_json_from_skeleton(raw_text, seed=args.seed)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(synth_doc, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Synthesized Percept reproducer JSON -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
