#!/usr/bin/env python3
"""
Clinical Validation Benchmark over Percept Survey Sessions (~2,039 JSON files).

Evaluates:
  1. Optional Ring-Anchored (`*_RING x *_SEGMENT`) Calibration
     (`ring_anchor_mode="auto"`) vs. Published Unanchored Projection
     (`ring_anchor_mode="off"`)
  2. Individual Published Method Votes (`Behnke Inverse-Square 1/d^2 2025/2026`,
     `Strelow Endpoint 1/d 2022`, `Busch Vertical x Ring Ratio 2023`)
  3. Exploratory 3-Method Equal-Weight Aggregate & Cross-Method Agreement
     (`Ensemble Vote`)
  4. Clinical Concordance against:
     (A) Clinician-Selected LFP Monitoring / Sensing Channel
         (`Groups.Final/Initial[].ProgramSettings.SensingChannel`,
         `BrainSenseTimeDomain`, `BrainSenseLfp`) in same & follow-up sessions.
     (B) Clinician-Programmed Active Stimulation Contact(s)
         (`ElectrodeState` / `ProgramSettings` Cathodes) in same & follow-up
         sessions.
"""

import argparse
from collections import defaultdict
import glob
import json
import os
import re
import sys
import time

import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from model import DataModel  # pylint: disable=wrong-import-position
from processor import DataProcessor  # pylint: disable=wrong-import-position

DEFAULT_JSON_DIR = os.environ.get(
    "ECG_BENCHMARK_JSON_DIR", os.path.join(PROJECT_DIR, "demo_data")
)
DEFAULT_OUTPUT_DIR = os.environ.get(
    "ECG_BENCHMARK_OUTPUT_DIR", os.path.join(PROJECT_DIR, "build", "benchmarks")
)


def _parse_sensing_channel_config(
    ch_str: str, hemi_hint: str | None = None
) -> list:
    """
    Parse Medtronic Percept SensingChannel / BrainSense channel strings into:
      - hemisphere: "Left" | "Right" | None
      - pair_code: e.g. "02", "13", "03", "01", "12", "23"
      - flanked_levels: set of ring levels {"1"}, {"2"}, {"1", "2"}, or poles
    """
    if not ch_str:
        return []
    s_raw = str(ch_str).upper().strip()
    # Handle comma-separated BrainSenseLfp channels
    if "," in s_raw:
        out = []
        for part in s_raw.split(","):
            out.extend(_parse_sensing_channel_config(part, hemi_hint=hemi_hint))
        return out

    hemi = hemi_hint
    if "LEFT" in s_raw:
        hemi = "Left"
    elif "RIGHT" in s_raw:
        hemi = "Right"

    # Strip prefixes
    s_clean = (
        s_raw.replace("SENSINGELECTRODECONFIGDEF.", "")
        .replace("SENSEELECTRODESDEF.", "")
        .replace("_LEFT", "")
        .replace("_RIGHT", "")
        .replace("_RING", "")
        .replace("_SEGMENT", "")
    )
    word_map = [
        ("ZERO", "0"),
        ("ONE", "1"),
        ("TWO", "2"),
        ("THREE", "3"),
        ("EIGHT", "0"),
        ("NINE", "1"),
        ("TEN", "2"),
        ("ELEVEN", "3"),
    ]
    for word, digit in word_map:
        s_clean = re.sub(rf"\b{word}\b", digit, s_clean)
        s_clean = s_clean.replace(word, digit)
    s_clean = s_clean.replace("_AND_", "").replace("_", "")

    # Identify pair code
    pair_code = ""
    if s_clean in ("02", "13", "03", "01", "12", "23"):
        pair_code = s_clean
    else:
        parsed = DataProcessor.parse_bipolar_channel_contacts(ch_str)
        if parsed.get("valid"):
            pair_code = parsed["pair_code"]
            if not hemi:
                hemi = parsed["hemisphere"]

    if not pair_code:
        return []

    # Map bipolar sensing pair to its flanked target level(s) and sensing poles
    # In Medtronic Percept BrainSense:
    #   0-2 (ZERO_AND_TWO) flanks Level 1 (Contacts 1 / 1A, 1B, 1C)
    #   1-3 (ONE_AND_THREE) flanks Level 2 (Contacts 2 / 2A, 2B, 2C)
    #   0-3 (ZERO_AND_THREE) flanks Levels 1 & 2
    if pair_code == "02":
        flanked_levels = {"1"}
        poles = {"0", "2"}
    elif pair_code == "13":
        flanked_levels = {"2"}
        poles = {"1", "3"}
    elif pair_code == "03":
        flanked_levels = {"1", "2"}
        poles = {"0", "3"}
    elif pair_code == "01":
        flanked_levels = {"0", "1"}
        poles = {"0", "1"}
    elif pair_code == "12":
        flanked_levels = {"1", "2"}
        poles = {"1", "2"}
    elif pair_code == "23":
        flanked_levels = {"2", "3"}
        poles = {"2", "3"}
    else:
        c1 = pair_code[:2] if len(pair_code) == 4 else pair_code[0]
        c2 = pair_code[2:] if len(pair_code) == 4 else pair_code[-1]
        flanked_levels = {c1[0], c2[0]}
        poles = {c1, c2}

    return [
        {
            "hemisphere": hemi,
            "pair_code": pair_code,
            "flanked_levels": flanked_levels,
            "poles": poles,
        }
    ]


def _extract_session_sensing_and_stim(raw_json: dict) -> dict:
    """
    Extract per-hemisphere clinician-configured LFP sensing channels and active
    stimulation contacts from a single Percept JSON dictionary.
    """
    info: dict[str, dict] = {
        "Left": {
            "active_sensing_pairs": [],
            "all_sensing_pairs": [],
            "bs_streamed_pairs": [],
            "active_stim_contacts": {},
        },
        "Right": {
            "active_sensing_pairs": [],
            "all_sensing_pairs": [],
            "bs_streamed_pairs": [],
            "active_stim_contacts": {},
        },
    }

    # 1. Active stimulation contacts via canonical parser
    lead_meta = DataProcessor.extract_active_clinical_contacts(raw_json)
    for hemi in ("Left", "Right"):
        info[hemi]["active_stim_contacts"] = dict(
            (lead_meta.get(hemi) or {}).get("active_contacts") or {}
        )

    # 2. Groups.Final (preferred) and Groups.Initial SensingChannel
    groups_obj = raw_json.get("Groups")
    if isinstance(groups_obj, dict):
        for stage in ("Final", "Initial"):
            g_list = groups_obj.get(stage)
            if not isinstance(g_list, list):
                continue
            for grp in g_list:
                if not isinstance(grp, dict):
                    continue
                is_active_grp = bool(grp.get("ActiveGroup"))
                ps = grp.get("ProgramSettings")
                if not isinstance(ps, dict):
                    continue
                sc_list = ps.get("SensingChannel")
                if not isinstance(sc_list, list):
                    continue
                for sc in sc_list:
                    if not isinstance(sc, dict):
                        continue
                    h_loc = str(sc.get("HemisphereLocation") or "")
                    h_hint = (
                        "Left"
                        if "Left" in h_loc
                        else ("Right" if "Right" in h_loc else None)
                    )
                    ch_cfg = sc.get("Channel")
                    parsed_list = _parse_sensing_channel_config(
                        ch_cfg, hemi_hint=h_hint
                    )
                    for p_item in parsed_list:
                        h_k = p_item["hemisphere"]
                        if h_k in ("Left", "Right"):
                            pcode = p_item["pair_code"]
                            if pcode not in info[h_k]["all_sensing_pairs"]:
                                info[h_k]["all_sensing_pairs"].append(pcode)
                            if (
                                is_active_grp
                                and stage == "Final"
                                and pcode
                                not in info[h_k]["active_sensing_pairs"]
                            ):
                                info[h_k]["active_sensing_pairs"].append(pcode)
        for hemi in ("Left", "Right"):
            if (
                not info[hemi]["active_sensing_pairs"]
                and info[hemi]["all_sensing_pairs"]
            ):
                info[hemi]["active_sensing_pairs"] = list(
                    info[hemi]["all_sensing_pairs"][:1]
                )

    # 3. BrainSenseTimeDomain & BrainSenseLfp streamed channels
    for bs_key in ("BrainSenseTimeDomain", "BrainSenseLfp"):
        bs_list = raw_json.get(bs_key)
        if isinstance(bs_list, list):
            for rec in bs_list:
                if not isinstance(rec, dict):
                    continue
                ch_str = rec.get("Channel")
                for p_item in _parse_sensing_channel_config(ch_str):
                    h_k = p_item["hemisphere"]
                    pcode = p_item["pair_code"]
                    if h_k in ("Left", "Right"):
                        if pcode not in info[h_k]["bs_streamed_pairs"]:
                            info[h_k]["bs_streamed_pairs"].append(pcode)
                        if pcode not in info[h_k]["all_sensing_pairs"]:
                            info[h_k]["all_sensing_pairs"].append(pcode)
                        if not info[h_k]["active_sensing_pairs"]:
                            info[h_k]["active_sensing_pairs"].append(pcode)

    # 4. DiagnosticData.LFPTrendLogs (chronic at-home LFP trend logs)
    diag = raw_json.get("DiagnosticData")
    if isinstance(diag, dict):
        trends = diag.get("LFPTrendLogs")
        if isinstance(trends, dict):
            for h_raw, h_k in (
                ("HemisphereLocationDef.Left", "Left"),
                ("HemisphereLocationDef.Right", "Right"),
            ):
                if trends.get(h_raw):
                    info[h_k]["has_chronic_lfp_trends"] = True

    return info


def _flanked_levels_for_pairs(pair_codes: list) -> set:
    """Return flanked target ring levels for a list of sensing pair codes."""
    levels = set()
    for pc in pair_codes:
        if pc == "02":
            levels.add("1")
        elif pc == "13":
            levels.add("2")
        elif pc == "03":
            levels.update({"1", "2"})
        elif pc == "01":
            levels.update({"0", "1"})
        elif pc == "12":
            levels.update({"1", "2"})
        elif pc == "23":
            levels.update({"2", "3"})
    return levels


def _single_flanked_level_for_pairs(pair_codes: list) -> str:
    """
    Return the specific single target level ('1' for 0-2, '2' for 1-3) when a
    level-specific BrainSense sensing configuration is selected.
    """
    for pc in pair_codes:
        if pc == "02":
            return "1"
        if pc == "13":
            return "2"
    return ""


def _adjacent_ring_to_sensing_sandwich(ring_level: str) -> str:
    """
    Map a ranked monopolar contact/level to its standard flanking sensing pair:
      - Level 1 (1, 1A, 1B, 1C) -> '02' (ZERO_AND_TWO)
      - Level 2 (2, 2A, 2B, 2C) -> '13' (ONE_AND_THREE)
      - Ring 0 -> '02'
      - Ring 3 -> '13'
    """
    lvl = ring_level[0] if ring_level else ""
    if lvl in ("0", "1"):
        return "02"
    if lvl in ("2", "3"):
        return "13"
    return ""


def _eval_subset(sub_df: pd.DataFrame, label: str) -> None:
    print(f"\n=== {label} (n = {len(sub_df)} hemispheres) ===")
    if sub_df.empty:
        return

    # 1. Consensus breakdown
    vc = sub_df["ensemble_vote_type"].value_counts()
    print("Ensemble Vote Consensus Breakdown:")
    for k_lbl, count_val in vc.items():
        pct = 100.0 * count_val / len(sub_df)
        print(f"  - {k_lbl}: {count_val}/{len(sub_df)} ({pct:.1f}%)")

    # 2. Accuracy vs Level-Specific Clinician LFP Monitor (0-2 -> 1, 1-3 -> 2)
    spec_df = sub_df[sub_df["specific_sense_lvl_ref"].isin(["1", "2"])]
    if not spec_df.empty:
        print(
            "\n[A] Concordance with Clinician Level-Specific LFP Monitor "
            f"(0-2 vs 1-3) (n = {len(spec_df)}):"
        )
        for m_lbl, col_t1, col_t2 in [
            ("Euclidean (Ring-Anchored)", "vote_euclidean", "top2_euc_list"),
            ("Strelow   (Ring-Anchored)", "vote_strelow", "top2_str_list"),
            ("Busch     (Dir x Level)  ", "vote_busch", "top2_bus_list"),
            ("ENSEMBLE  (3-Method Vote)", "vote_ensemble", "top2_ens_list"),
            (
                "Euclidean (Unanchored Seg)",
                "unanc_vote_euclidean",
                "unanc_top2_euc_list",
            ),
            (
                "Strelow   (Unanchored Seg)",
                "unanc_vote_strelow",
                "unanc_top2_str_list",
            ),
            (
                "ENSEMBLE  (Unanchored Seg)",
                "unanc_vote_ensemble",
                "unanc_top2_ens_list",
            ),
        ]:
            t1_hits = sum(
                1
                for _, row in spec_df.iterrows()
                if str(row[col_t1])[:1] == str(row["specific_sense_lvl_ref"])
            )
            t2_hits = sum(
                1
                for _, row in spec_df.iterrows()
                if any(
                    str(c)[:1] == str(row["specific_sense_lvl_ref"])
                    for c in row[col_t2]
                )
            )
            sand_hits = sum(
                1
                for _, row in spec_df.iterrows()
                if _adjacent_ring_to_sensing_sandwich(str(row[col_t1]))
                in str(row["ref_sensing_all"]).split(",")
            )
            n_spec = len(spec_df)
            print(
                f"  {m_lbl}: Top-1 Level Match = {t1_hits}/{n_spec} "
                f"({100.0 * t1_hits / n_spec:.1f}%) | "
                f"Top-2 Level Match = {t2_hits}/{n_spec} "
                f"({100.0 * t2_hits / n_spec:.1f}%) | "
                f"Sensing Pair Match = {sand_hits}/{n_spec} "
                f"({100.0 * sand_hits / n_spec:.1f}%)"
            )

    # 3. Accuracy vs All Configured Clinician LFP Monitors (incl. 0-3)
    all_sense_df = sub_df[sub_df["flanked_lvls_ref"] != ""]
    if not all_sense_df.empty:
        print(
            "\n[B] Concordance with Clinician Configured LFP Monitor Flanked "
            f"Level(s) (n = {len(all_sense_df)}):"
        )
        for m_lbl, col_t1, col_t2 in [
            ("Euclidean (Ring-Anchored)", "vote_euclidean", "top2_euc_list"),
            ("Strelow   (Ring-Anchored)", "vote_strelow", "top2_str_list"),
            ("Busch     (Dir x Level)  ", "vote_busch", "top2_bus_list"),
            ("ENSEMBLE  (3-Method Vote)", "vote_ensemble", "top2_ens_list"),
            (
                "Euclidean (Unanchored Seg)",
                "unanc_vote_euclidean",
                "unanc_top2_euc_list",
            ),
            (
                "Strelow   (Unanchored Seg)",
                "unanc_vote_strelow",
                "unanc_top2_str_list",
            ),
        ]:
            t1_hits = sum(
                1
                for _, row in all_sense_df.iterrows()
                if str(row[col_t1])[:1]
                in str(row["flanked_lvls_ref"]).split(",")
            )
            t2_hits = sum(
                1
                for _, row in all_sense_df.iterrows()
                if any(
                    str(c)[:1] in str(row["flanked_lvls_ref"]).split(",")
                    for c in row[col_t2]
                )
            )
            n_all = len(all_sense_df)
            print(
                f"  {m_lbl}: Top-1 Flanked Match = {t1_hits}/{n_all} "
                f"({100.0 * t1_hits / n_all:.1f}%) | "
                f"Top-2 Flanked Match = {t2_hits}/{n_all} "
                f"({100.0 * t2_hits / n_all:.1f}%)"
            )

    # 4. Accuracy vs Clinician Active Stimulation Contact(s) ([STIM -])
    stim_df = sub_df[sub_df["stim_contacts"] != ""]
    if not stim_df.empty:
        print(
            "\n[C] Concordance with Clinician Active Stimulation Contact(s) "
            f"[STIM -] (n = {len(stim_df)}):"
        )
        for m_lbl, col_t1, col_t2 in [
            ("Euclidean (Ring-Anchored)", "vote_euclidean", "top2_euc_list"),
            ("Strelow   (Ring-Anchored)", "vote_strelow", "top2_str_list"),
            ("Busch     (Dir x Level)  ", "vote_busch", "top2_bus_list"),
            ("ENSEMBLE  (3-Method Vote)", "vote_ensemble", "top2_ens_list"),
            (
                "Euclidean (Unanchored Seg)",
                "unanc_vote_euclidean",
                "unanc_top2_euc_list",
            ),
            (
                "Strelow   (Unanchored Seg)",
                "unanc_vote_strelow",
                "unanc_top2_str_list",
            ),
            (
                "ENSEMBLE  (Unanchored Seg)",
                "unanc_vote_ensemble",
                "unanc_top2_ens_list",
            ),
        ]:
            lvl_t1 = sum(
                1
                for _, row in stim_df.iterrows()
                if str(row[col_t1])[:1] in str(row["stim_levels"]).split(",")
            )
            lvl_t2 = sum(
                1
                for _, row in stim_df.iterrows()
                if any(
                    str(c)[:1] in str(row["stim_levels"]).split(",")
                    for c in row[col_t2]
                )
            )
            exact_t1 = sum(
                1
                for _, row in stim_df.iterrows()
                if (
                    str(row[col_t1]) in str(row["stim_contacts"]).split(",")
                    or str(row[col_t1])[:1]
                    in str(row["stim_contacts"]).split(",")
                )
            )
            exact_t2 = sum(
                1
                for _, row in stim_df.iterrows()
                if any(
                    (
                        str(c) in str(row["stim_contacts"]).split(",")
                        or str(c)[:1] in str(row["stim_contacts"]).split(",")
                    )
                    for c in row[col_t2]
                )
            )
            n_stim = len(stim_df)
            print(
                f"  {m_lbl}: Top-1 Level = {lvl_t1}/{n_stim} "
                f"({100.0 * lvl_t1 / n_stim:.1f}%) | "
                f"Top-2 Level = {lvl_t2}/{n_stim} "
                f"({100.0 * lvl_t2 / n_stim:.1f}%) | "
                f"Top-1 Exact = {exact_t1}/{n_stim} "
                f"({100.0 * exact_t1 / n_stim:.1f}%) | "
                f"Top-2 Exact = {exact_t2}/{n_stim} "
                f"({100.0 * exact_t2 / n_stim:.1f}%)"
            )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the MCR 3-method ensemble benchmark."""
    parser = argparse.ArgumentParser(
        description="Run MCR 3-method ensemble benchmark on Percept JSON files."
    )
    parser.add_argument(
        "--json-dir",
        "--dataset-dir",
        dest="json_dir",
        default=DEFAULT_JSON_DIR,
        help="Root directory containing organized Percept JSON session files.",
    )
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for benchmark output artifacts.",
    )
    parser.add_argument(
        "--out-csv",
        default=None,
        help="Optional explicit CSV path overriding --output-dir.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Run the MCR 3-method ensemble benchmark across Percept JSON sessions."""
    args = parse_args(argv)
    dataset_root = os.path.abspath(args.json_dir)
    out_csv_path = os.path.abspath(
        args.out_csv
        if args.out_csv
        else os.path.join(args.output_dir, "mcr_ensemble_benchmark_results.csv")
    )

    t0 = time.time()
    all_json_paths = sorted(
        glob.glob(os.path.join(dataset_root, "**", "*.json"), recursive=True)
    )
    main_json_paths = [p for p in all_json_paths if "LFP_Montage_TD" not in p]
    sub_json_paths = [p for p in all_json_paths if "LFP_Montage_TD" in p]

    print(f"Total JSON files found in dataset folder: {len(all_json_paths)}")
    print(f"  - Unique main session JSON files: {len(main_json_paths)}")
    print(
        f"  - Duplicate LFP_Montage_TD subfolder copies: {len(sub_json_paths)}"
    )

    patient_sessions = defaultdict(list)
    total_with_survey = 0
    total_with_sensing_cfg = 0
    total_with_bs_stream = 0
    total_with_lfp_trends = 0

    for fpath in main_json_paths:
        rel = os.path.relpath(fpath, dataset_root)
        pat_dir = rel.split(os.sep, maxsplit=1)[0]
        try:
            with open(fpath, "r", encoding="utf-8") as fp:
                raw_json = json.load(fp)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
            continue

        s_date = str(raw_json.get("SessionDate") or "")
        td_survey = raw_json.get("LfpMontageTimeDomain")
        has_survey = bool(isinstance(td_survey, list) and len(td_survey) > 0)
        if has_survey:
            total_with_survey += 1

        sess_clin = _extract_session_sensing_and_stim(raw_json)
        if (
            sess_clin["Left"]["all_sensing_pairs"]
            or sess_clin["Right"]["all_sensing_pairs"]
        ):
            total_with_sensing_cfg += 1
        if (
            sess_clin["Left"]["bs_streamed_pairs"]
            or sess_clin["Right"]["bs_streamed_pairs"]
        ):
            total_with_bs_stream += 1
        if sess_clin["Left"].get("has_chronic_lfp_trends") or sess_clin[
            "Right"
        ].get("has_chronic_lfp_trends"):
            total_with_lfp_trends += 1

        patient_sessions[pat_dir].append(
            {
                "patient_dir": pat_dir,
                "file_path": fpath,
                "file_name": os.path.basename(fpath),
                "session_date": s_date,
                "has_survey": has_survey,
                "clin_info": sess_clin,
            }
        )

    for pat_dir in patient_sessions:
        patient_sessions[pat_dir].sort(
            key=lambda x: (x["session_date"], x["file_name"])
        )

    print(
        f"Loaded {len(patient_sessions)} patients "
        f"({len(main_json_paths)} unique sessions):"
    )
    print(f"  - Sessions with LfpMontageTimeDomain: {total_with_survey}")
    print(
        "  - Sessions with Clinician SensingChannel / BrainSense: "
        f"{total_with_sensing_cfg}"
    )
    print(
        "  - Sessions with BrainSenseTimeDomain / BrainSenseLfp: "
        f"{total_with_bs_stream}"
    )
    print(
        "  - Sessions with DiagnosticData.LFPTrendLogs: "
        f"{total_with_lfp_trends}"
    )

    rows = []
    survey_idx = 0

    for pat_dir, sess_list in sorted(patient_sessions.items()):
        for s_pos, s_meta in enumerate(sess_list):
            if not s_meta["has_survey"]:
                continue
            survey_idx += 1
            fpath = s_meta["file_path"]
            try:
                with open(fpath, "r", encoding="utf-8") as fp:
                    raw_json = json.load(fp)
            except (
                OSError,
                UnicodeDecodeError,
                json.JSONDecodeError,
                ValueError,
            ):
                continue

            model_inst = DataModel()
            model_inst.json_data = raw_json
            all_df = model_inst.get_lfp_montage_timedomain_records()
            if all_df is None or all_df.empty:
                continue

            td_data = model_inst.get_data(
                "LFP Montage Time Domain (Brainsense Surveys)",
                selected_records=all_df,
                outlier_threshold=None,
                bandpass_filter={},
            )
            if not td_data:
                continue

            res_anchored = DataProcessor.prepare_monopolar_review_ranking(
                td_data,
                raw_json=raw_json,
                params={
                    "method": "ensemble",
                    "feature_mode": "fooof_periodic_13_30",
                    "ring_anchor_mode": "auto",
                },
            )
            res_unanchored = DataProcessor.prepare_monopolar_review_ranking(
                td_data,
                raw_json=raw_json,
                params={
                    "method": "ensemble",
                    "feature_mode": "fooof_periodic_13_30",
                    "ring_anchor_mode": "off",
                },
            )

            future_sessions = sess_list[s_pos + 1 :]

            for hemi in ("Left", "Right"):
                h_anc = (res_anchored.get("hemispheres") or {}).get(hemi)
                if not h_anc:
                    continue
                h_unanc = (res_unanchored.get("hemispheres") or {}).get(
                    hemi, {}
                )

                mv_anc = h_anc.get("mode_views") or {}
                v_dir_anc = mv_anc.get("directional", h_anc)
                v_ring_anc = mv_anc.get("rings", h_anc)

                mv_unanc = h_unanc.get("mode_views") or {}
                v_dir_unanc = mv_unanc.get("directional", h_unanc)

                t1_anc_map = v_dir_anc.get("top1_by_algo", {})
                euc_vote = t1_anc_map.get("euclidean", "")
                str_vote = t1_anc_map.get("strelow", "")
                bus_vote = t1_anc_map.get("busch", "")
                ens_vote = v_dir_anc.get(
                    "ensemble_top1", t1_anc_map.get("ensemble", "")
                )
                ens_top2 = v_dir_anc.get("top2_contact", "")
                ens_vtype = v_dir_anc.get("ensemble_vote_type", "")
                ens_vcount = int(v_dir_anc.get("ensemble_vote_count", 0))

                sc_anc_by_algo = v_dir_anc.get("scores_by_algo", {})
                top2_by_algo = {}
                for a_k in ("euclidean", "strelow", "busch", "ensemble"):
                    s_map = sc_anc_by_algo.get(a_k, {})
                    ranked_a = [
                        k
                        for k, _ in sorted(
                            s_map.items(), key=lambda kv: kv[1], reverse=True
                        )
                    ]
                    top2_by_algo[a_k] = ranked_a[:2]

                t1_unanc_map = v_dir_unanc.get("top1_by_algo", {})
                euc_unanc_vote = t1_unanc_map.get("euclidean", "")
                str_unanc_vote = t1_unanc_map.get("strelow", "")
                bus_unanc_vote = t1_unanc_map.get("busch", "")
                ens_unanc_vote = v_dir_unanc.get(
                    "ensemble_top1", t1_unanc_map.get("ensemble", "")
                )
                sc_unanc_by_algo = v_dir_unanc.get("scores_by_algo", {})
                top2_unanc_by_algo = {}
                for a_k in ("euclidean", "strelow", "busch", "ensemble"):
                    s_map = sc_unanc_by_algo.get(a_k, {})
                    ranked_a = [
                        k
                        for k, _ in sorted(
                            s_map.items(), key=lambda kv: kv[1], reverse=True
                        )
                    ]
                    top2_unanc_by_algo[a_k] = ranked_a[:2]

                t1_ring_map = v_ring_anc.get("top1_by_algo", {})
                euc_ring_vote = t1_ring_map.get("euclidean", "")
                str_ring_vote = t1_ring_map.get("strelow", "")
                bus_ring_vote = t1_ring_map.get("busch", "")
                ens_ring_vote = v_ring_anc.get(
                    "ensemble_top1", t1_ring_map.get("ensemble", "")
                )

                same_clin = s_meta["clin_info"][hemi]
                same_sense_active = list(same_clin["active_sensing_pairs"])
                same_sense_all = list(same_clin["all_sensing_pairs"])
                same_bs_stream = list(same_clin["bs_streamed_pairs"])
                same_stim_map = dict(same_clin["active_stim_contacts"])

                next_sense_active = []
                next_sense_all = []
                next_bs_stream = []
                next_stim_map = {}
                for fut_s in future_sessions:
                    f_clin = fut_s["clin_info"][hemi]
                    if not next_sense_active and f_clin["active_sensing_pairs"]:
                        next_sense_active = list(f_clin["active_sensing_pairs"])
                    for pc in f_clin["all_sensing_pairs"]:
                        if pc not in next_sense_all:
                            next_sense_all.append(pc)
                    for pc in f_clin["bs_streamed_pairs"]:
                        if pc not in next_bs_stream:
                            next_bs_stream.append(pc)
                    if not next_stim_map and f_clin["active_stim_contacts"]:
                        next_stim_map = dict(f_clin["active_stim_contacts"])

                ref_sense_active = (
                    same_sense_active
                    if same_sense_active
                    else next_sense_active
                )
                ref_sense_all = list(
                    dict.fromkeys(same_sense_all + next_sense_all)
                )
                ref_stim_map = same_stim_map if same_stim_map else next_stim_map

                specific_sense_lvl_same = _single_flanked_level_for_pairs(
                    same_sense_active or same_sense_all
                )
                specific_sense_lvl_next = _single_flanked_level_for_pairs(
                    next_sense_active or next_sense_all
                )
                specific_sense_lvl_ref = (
                    specific_sense_lvl_same or specific_sense_lvl_next
                )
                flanked_lvls_ref = _flanked_levels_for_pairs(
                    ref_sense_active or ref_sense_all
                )

                stim_contacts = sorted(ref_stim_map.keys())
                stim_levels = sorted({c[0] for c in stim_contacts if c})

                rows.append(
                    {
                        "patient_dir": pat_dir,
                        "file_name": s_meta["file_name"],
                        "session_date": s_meta["session_date"],
                        "hemisphere": hemi,
                        "lead_model": h_anc.get("lead_model", ""),
                        "n_bipolar_channels": h_anc.get(
                            "n_bipolar_channels", 0
                        ),
                        "has_rings": bool(h_anc.get("has_rings")),
                        "has_segments": bool(h_anc.get("has_segments")),
                        "ring_anchored": bool(v_dir_anc.get("ring_anchored")),
                        "used_fallback": bool(h_anc.get("used_fallback")),
                        "vote_euclidean": euc_vote,
                        "vote_strelow": str_vote,
                        "vote_busch": bus_vote,
                        "vote_ensemble": ens_vote,
                        "top2_ensemble": f"{ens_vote},{ens_top2}".strip(","),
                        "ensemble_vote_type": ens_vtype,
                        "ensemble_vote_count": ens_vcount,
                        "unanc_vote_euclidean": euc_unanc_vote,
                        "unanc_vote_strelow": str_unanc_vote,
                        "unanc_vote_busch": bus_unanc_vote,
                        "unanc_vote_ensemble": ens_unanc_vote,
                        "ring_vote_euclidean": euc_ring_vote,
                        "ring_vote_strelow": str_ring_vote,
                        "ring_vote_busch": bus_ring_vote,
                        "ring_vote_ensemble": ens_ring_vote,
                        "top2_euc_list": top2_by_algo["euclidean"],
                        "top2_str_list": top2_by_algo["strelow"],
                        "top2_bus_list": top2_by_algo["busch"],
                        "top2_ens_list": top2_by_algo["ensemble"],
                        "unanc_top2_euc_list": top2_unanc_by_algo["euclidean"],
                        "unanc_top2_str_list": top2_unanc_by_algo["strelow"],
                        "unanc_top2_bus_list": top2_unanc_by_algo["busch"],
                        "unanc_top2_ens_list": top2_unanc_by_algo["ensemble"],
                        "same_sensing_active": ",".join(same_sense_active),
                        "same_sensing_all": ",".join(same_sense_all),
                        "same_bs_stream": ",".join(same_bs_stream),
                        "next_sensing_active": ",".join(next_sense_active),
                        "next_sensing_all": ",".join(next_sense_all),
                        "next_bs_stream": ",".join(next_bs_stream),
                        "ref_sensing_active": ",".join(ref_sense_active),
                        "ref_sensing_all": ",".join(ref_sense_all),
                        "specific_sense_lvl_same": specific_sense_lvl_same,
                        "specific_sense_lvl_next": specific_sense_lvl_next,
                        "specific_sense_lvl_ref": specific_sense_lvl_ref,
                        "flanked_lvls_ref": ",".join(sorted(flanked_lvls_ref)),
                        "stim_contacts": ",".join(stim_contacts),
                        "stim_levels": ",".join(stim_levels),
                    }
                )

            if survey_idx % 25 == 0:
                print(
                    f"  Processed {survey_idx}/{total_with_survey} survey "
                    f"sessions ({len(rows)} hemispheres)..."
                )

    df = pd.DataFrame(rows)
    if df.empty:
        print("No evaluated survey hemispheres found.")
        return

    df_csv = df.copy()
    for col in df_csv.columns:
        if df_csv[col].apply(lambda x: isinstance(x, list)).any():
            df_csv[col] = df_csv[col].apply(
                lambda x: ",".join(x) if isinstance(x, list) else str(x)
            )
    os.makedirs(os.path.dirname(out_csv_path), exist_ok=True)
    df_csv.to_csv(out_csv_path, index=False)
    elapsed_s = time.time() - t0
    print(
        f"\nSaved {len(df)} evaluated survey hemispheres to {out_csv_path} "
        f"in {elapsed_s:.1f}s"
    )

    _eval_subset(df, "ALL SURVEY HEMISPHERES")
    _eval_subset(
        df[df["ring_anchored"].astype(bool)],
        "DIRECTIONAL SURVEY HEMISPHERES WITH BOTH RING + SEGMENT PASSES "
        "(RING-ANCHORED)",
    )
    _eval_subset(
        df[~df["has_segments"].astype(bool)],
        "OMNIDIRECTIONAL 4-RING SURVEY HEMISPHERES",
    )


if __name__ == "__main__":
    main()
