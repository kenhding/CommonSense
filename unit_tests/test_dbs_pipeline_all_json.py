"""Comprehensive end-to-end Percept JSON pipeline verification suite & CLI."""

from __future__ import annotations

import json
import os
import sys
import traceback
from typing import Any
import unittest

import numpy as np

# Add parent directory to sys.path to import modular MVC modules
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
if PARENT_DIR not in sys.path:
    sys.path.insert(0, PARENT_DIR)

from model import DataModel  # noqa: E402
from processor import DataProcessor  # noqa: E402


def _discover_json_files(
    explicit_dir: str | None = None,
) -> tuple[str, list[str]]:
    """Resolve JSON test directory (defaulting to bundled demo_data)."""
    if explicit_dir:
        candidate_dirs = [os.path.abspath(explicit_dir)]
    else:
        candidate_dirs = [
            os.path.abspath(os.path.join(PARENT_DIR, "demo_data")),
        ]
    json_dir = next(
        (d for d in candidate_dirs if os.path.isdir(d)), candidate_dirs[-1]
    )
    is_demo_fallback = os.path.basename(json_dir) == "demo_data"
    json_files: list[str] = []
    if os.path.isdir(json_dir):
        for root, _, files in os.walk(json_dir):
            for file in sorted(files):
                if not file.endswith(".json"):
                    continue
                if is_demo_fallback and file in (
                    "demo.json",
                    "demo_manifest.json",
                ):
                    continue
                json_files.append(os.path.join(root, file))
    return json_dir, json_files


def run_comprehensive_tests(
    explicit_dir: str | None = None,
    *,
    verbose: bool = True,
    exit_on_finish: bool = True,
) -> dict[str, Any]:
    """Run end-to-end DataModel + 2D PAC verification across all JSON files."""
    json_dir, json_files = _discover_json_files(explicit_dir)
    total_files = len(json_files)
    if verbose:
        print(
            "=== Starting Comprehensive Pipeline Test Suite on "
            f"{total_files:,} JSON Files ==="
        )
    if total_files == 0:
        msg = f"No JSON files found in {json_dir}"
        if exit_on_finish:
            print(f"ERROR: {msg}", flush=True)
            sys.exit(1)
        raise AssertionError(msg)

    passed_files = 0
    failed_files = 0
    total_td_records = 0
    total_pac_matrices = 0
    error_log: list[str] = []

    for idx, fpath in enumerate(json_files, 1):
        rel_path = os.path.relpath(fpath, json_dir)
        try:
            with open(fpath, "rb") as f:
                raw_bytes = f.read()
            json_data = json.loads(raw_bytes.decode("utf-8"))

            model = DataModel()
            model.load_and_process_data(
                raw_bytes, file_name=os.path.basename(fpath)
            )

            td_df = model.get_brainsense_timedomain_records()
            montage_df = model.get_lfp_montage_timedomain_records()
            indef_df = model.get_indefinite_streaming_records()
            calib_df = model.get_calibration_timedomain_records()

            for df, label in [
                (td_df, "BrainSense Streaming"),
                (montage_df, "BrainSense Survey"),
                (indef_df, "Indefinite Streaming"),
                (calib_df, "Calibration"),
            ]:
                if not df.empty:
                    assert "DBS Settings" in df.columns, (
                        f"Missing 'DBS Settings' column in {label} dataframe"
                    )
                    assert "Channel" in df.columns, (
                        f"Missing 'Channel' column in {label} dataframe"
                    )

            raw_bstd = model.get_nested_field(
                json_data, model.FIELDS_TO_CHECK["BrainSense Streaming"]
            )
            raw_survey = model.get_nested_field(
                json_data, model.FIELDS_TO_CHECK["BrainSense Survey"]
            )

            processed_list: list = []
            if raw_bstd and not td_df.empty:
                processed_list = DataProcessor.filter_brainsense_timedomain(
                    raw_bstd,
                    td_df.head(2),
                    outlier_threshold=None,
                    bandpass_filter={},
                    raw_json=model.json_data,
                    modality="BrainSenseTimeDomain",
                )
            elif raw_survey and not montage_df.empty:
                processed_list = DataProcessor.filter_lfp_montage_timedomain(
                    raw_survey,
                    montage_df.head(1),
                    outlier_threshold=None,
                    bandpass_filter={},
                    raw_json=model.json_data,
                    modality="LfpMontageTimeDomain",
                )

            if processed_list:
                total_td_records += len(processed_list)
                pac_res = DataProcessor.prepare_2d_pac_comodulogram(
                    processed_list,
                    phase_range=(13, 35),
                    amp_range=(60, 90),
                    phase_step=2.0,
                    amp_step=5.0,
                    n_bins=18,
                    z_score_norm=True,
                    n_surrogates=10,
                    smooth_sigma=0.8,
                )
                assert isinstance(pac_res, dict), "PAC output must be a dict"
                pac_items = pac_res.get("individual")
                assert isinstance(pac_items, list) and len(pac_items) > 0, (
                    "Expected non-empty 'individual' PAC list for processed TD records"
                )
                total_pac_matrices += len(pac_items)
                for rec in pac_items:
                    mat = rec.get("pac_matrix")
                    assert isinstance(mat, np.ndarray), (
                        "PAC matrix is not numpy array"
                    )
                    assert mat.ndim == 2 and mat.size > 0, (
                        "PAC matrix must be non-empty 2D ndarray"
                    )
                    assert np.all(np.isfinite(mat)), (
                        "PAC matrix contains non-finite values"
                    )

            passed_files += 1
            if verbose and (idx % 50 == 0 or idx == total_files):
                print(
                    f"[{idx:4d}/{total_files}] Processed {rel_path[:50]:50s} | Status: PASSED",
                    flush=True,
                )

        except Exception as e:
            failed_files += 1
            err_msg = (
                f"Failed file: {rel_path} | Error: {e!s}\n"
                f"{traceback.format_exc()}"
            )
            error_log.append(err_msg)
            if verbose:
                print(
                    f"[{idx:4d}/{total_files}] Processed {rel_path[:50]:50s} | Status: FAILED ({e!s})",
                    flush=True,
                )

    summary = {
        "json_dir": json_dir,
        "total_files": total_files,
        "passed_files": passed_files,
        "failed_files": failed_files,
        "total_td_records": total_td_records,
        "total_pac_matrices": total_pac_matrices,
        "errors": error_log,
    }

    if verbose:
        print("\n" + "=" * 70)
        print("=== COMPREHENSIVE PIPELINE TEST RESULTS ===")
        print("=" * 70)
        print(f"Total JSON Files Evaluated:          {total_files}")
        print(
            "Successfully Processed Files:       "
            f"{passed_files} ({passed_files / total_files * 100:.2f}%)"
        )
        print(f"Failed Files:                        {failed_files}")
        print(f"Total Time-Domain Records Processed: {total_td_records}")
        print(f"Total 2D PAC Matrices Calculated:   {total_pac_matrices}")
        print("=" * 70)

    if failed_files > 0:
        if verbose:
            print("\n--- Error Log Summary ---")
            for err in error_log[:5]:
                print(err)
        if exit_on_finish:
            sys.exit(1)
    else:
        if verbose:
            print(
                f"\nSUCCESS: ALL {total_files:,} JSON FILES PASSED 100% WITHOUT ERRORS!"
            )
        if exit_on_finish:
            sys.exit(0)
    return summary


class TestComprehensivePipelineDemoCohort(unittest.TestCase):
    """Discoverable unittest gate verifying end-to-end JSON + 2D PAC schema."""

    def test_bundled_demo_cohort_end_to_end_pipeline_and_pac(self) -> None:
        """Run comprehensive pipeline assertions across bundled demo visits."""
        demo_dir = os.path.join(PARENT_DIR, "demo_data")
        res = run_comprehensive_tests(
            explicit_dir=demo_dir, verbose=False, exit_on_finish=False
        )
        self.assertGreaterEqual(res["total_files"], 3)
        self.assertEqual(res["failed_files"], 0, msg="\n".join(res["errors"]))
        self.assertEqual(res["passed_files"], res["total_files"])
        self.assertGreater(res["total_td_records"], 0)
        self.assertGreater(res["total_pac_matrices"], 0)


if __name__ == "__main__":
    run_comprehensive_tests()
