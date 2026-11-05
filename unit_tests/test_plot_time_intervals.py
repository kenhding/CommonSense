"""
Unit tests for verifying plot time interval alignment.

These tests ensure that:
1. LFP Trend Log data fed to plots has correct min/max date bounds
2. Streaming data (BrainSense, Indefinite) has correct time bounds
3. The unified DateTime axis matches the expected range from source data
4. Tracked `demo_data/` fixtures are always tested non-vacuously without
   swallowing pipeline exceptions.
"""

import glob
import json
import os
import sys
import unittest
from datetime import datetime, timezone

sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
)

from model import DataModel  # noqa: E402


def _parse_utc_naive(dt_val) -> datetime:
    """Parse an ISO-8601 string or datetime into a tz-naive UTC datetime."""
    if isinstance(dt_val, datetime):
        dt_obj = dt_val
    else:
        s_val = str(dt_val).strip()
        if s_val.endswith("Z"):
            s_val = s_val[:-1] + "+00:00"
        elif "Z" in s_val:
            s_val = s_val.replace("Z", "+00:00")
        dt_obj = datetime.fromisoformat(s_val)
    if dt_obj.tzinfo is not None:
        return dt_obj.astimezone(timezone.utc).replace(tzinfo=None)
    return dt_obj


class TestPlotTimeIntervals(unittest.TestCase):
    """Test that plot data has correctly aligned time intervals."""

    EXCLUDED_BASENAMES = {
        "package.json",
        "pydeck.json",
        "install.json",
        "results.json",
        "demo_manifest.json",
    }

    @classmethod
    def setUpClass(cls):
        """Collect tracked demo fixtures in demo_data/."""
        base_dir = os.path.dirname(__file__)
        cls.demo_dir = os.path.abspath(os.path.join(base_dir, "../demo_data"))

        demo_candidates = [
            "demo.json",
            "demo_visit1_mapping.json",
            "demo_visit2_titration_calibration.json",
            "demo_visit3_chronic_adbs.json",
        ]
        discovered = []
        seen_paths = set()

        for fname in demo_candidates:
            fpath = os.path.join(cls.demo_dir, fname)
            if os.path.isfile(fpath) and fpath not in seen_paths:
                seen_paths.add(fpath)
                discovered.append(fpath)

        for fpath in sorted(glob.glob(os.path.join(cls.demo_dir, "*.json"))):
            if (
                os.path.basename(fpath) not in cls.EXCLUDED_BASENAMES
                and fpath not in seen_paths
            ):
                seen_paths.add(fpath)
                discovered.append(fpath)

        cls.test_files = discovered

    def _get_expected_lfp_dates(self, json_data):
        """Extract expected UTC min/max datetimes from raw LFP Trend Logs."""
        diag = json_data.get("DiagnosticData", {})
        lfp_logs = diag.get("LFPTrendLogs", {})
        dates = []
        for records in lfp_logs.values():
            if not isinstance(records, dict):
                continue
            for date_str, entries in records.items():
                if isinstance(entries, list) and entries:
                    for rec in entries:
                        if isinstance(rec, dict) and rec.get("DateTime"):
                            try:
                                dates.append(_parse_utc_naive(rec["DateTime"]))
                            except ValueError:
                                continue
                else:
                    try:
                        dates.append(_parse_utc_naive(date_str))
                    except ValueError:
                        continue
        if not dates:
            return None, None
        return min(dates), max(dates)

    def _get_expected_streaming_dates(self, json_data, field_name):
        """Extract expected UTC min/max datetimes from streaming records."""
        streaming_data = json_data.get(field_name, [])
        if not streaming_data:
            return None, None

        dates = []
        for rec in streaming_data:
            if not isinstance(rec, dict):
                continue
            dt_str = rec.get("FirstPacketDateTime")
            if dt_str:
                try:
                    dates.append(_parse_utc_naive(dt_str))
                except ValueError:
                    continue
        if not dates:
            return None, None
        return min(dates), max(dates)

    @staticmethod
    def _extract_df_datetime_bounds(streaming_df):
        """Extract UTC-normalized min/max datetimes from a streaming DataFrame."""
        dt_col = None
        for cand in ("Date Time", "FirstPacketDateTime", "DateTime"):
            if cand in streaming_df.columns:
                dt_col = cand
                break
        if dt_col is None:
            raise AssertionError(
                f"Expected timestamp column missing from {list(streaming_df.columns)}"
            )
        parsed = [
            _parse_utc_naive(val)
            for val in streaming_df[dt_col].dropna().tolist()
            if str(val).strip()
        ]
        if not parsed:
            raise AssertionError(f"Column {dt_col!r} contained no timestamps")
        return min(parsed), max(parsed)

    def test_lfp_trend_log_time_interval_alignment(self):
        """Verify that LFP plot data DateTime bounds match raw data bounds."""
        self.assertGreater(
            len(self.test_files), 0, "No test JSON fixtures found"
        )
        executed = []

        for file_path in self.test_files:
            basename = os.path.basename(file_path)
            with self.subTest(file=basename):
                with open(file_path, "rb") as f:
                    json_bytes = f.read()

                json_data = json.loads(json_bytes)
                expected_min, expected_max = self._get_expected_lfp_dates(
                    json_data
                )
                if expected_min is None:
                    continue

                model = DataModel()
                model.load_and_process_data(json_bytes)
                plot_data = model.get_data("LFP Trend Logs")
                self.assertTrue(
                    plot_data,
                    f"Expected non-empty LFP plot_data for {basename}",
                )

                all_datetimes = [
                    _parse_utc_naive(dt)
                    for hemi_data in plot_data
                    for dt in hemi_data.get("DateTime", [])
                    if dt is not None
                ]
                self.assertGreater(
                    len(all_datetimes),
                    0,
                    f"Expected non-empty DateTime axis for {basename}",
                )

                actual_min = min(all_datetimes)
                actual_max = max(all_datetimes)
                self.assertEqual(
                    actual_min.date(),
                    expected_min.date(),
                    f"LFP min date mismatch in {basename}",
                )
                self.assertEqual(
                    actual_max.date(),
                    expected_max.date(),
                    f"LFP max date mismatch in {basename}",
                )
                executed.append(basename)

        self.assertGreater(
            len(executed),
            0,
            "LFP interval alignment test executed zero assertions",
        )

    def test_brainsense_streaming_time_interval_alignment(self):
        """Verify that BrainSense streaming records match raw time bounds."""
        self.assertGreater(
            len(self.test_files), 0, "No test JSON fixtures found"
        )
        executed = []

        for file_path in self.test_files:
            basename = os.path.basename(file_path)
            with self.subTest(file=basename):
                with open(file_path, "rb") as f:
                    json_bytes = f.read()

                json_data = json.loads(json_bytes)
                expected_min, expected_max = self._get_expected_streaming_dates(
                    json_data, "BrainSenseTimeDomain"
                )
                if expected_min is None:
                    continue

                model = DataModel()
                model.load_and_process_data(json_bytes)
                streaming_df = model.get_brainsense_timedomain_records()
                self.assertFalse(
                    streaming_df.empty,
                    f"Expected BrainSense records for {basename}",
                )

                actual_min, actual_max = self._extract_df_datetime_bounds(
                    streaming_df
                )
                self.assertEqual(
                    actual_min.date(),
                    expected_min.date(),
                    f"BrainSense min date mismatch in {basename}",
                )
                self.assertEqual(
                    actual_max.date(),
                    expected_max.date(),
                    f"BrainSense max date mismatch in {basename}",
                )
                executed.append(basename)

        self.assertGreater(
            len(executed),
            0,
            "BrainSense streaming interval test executed zero assertions",
        )

    def test_indefinite_streaming_time_interval_alignment(self):
        """Verify that Indefinite streaming records match raw time bounds."""
        self.assertGreater(
            len(self.test_files), 0, "No test JSON fixtures found"
        )
        executed = []

        for file_path in self.test_files:
            basename = os.path.basename(file_path)
            with self.subTest(file=basename):
                with open(file_path, "rb") as f:
                    json_bytes = f.read()

                json_data = json.loads(json_bytes)
                expected_min, expected_max = self._get_expected_streaming_dates(
                    json_data, "IndefiniteStreaming"
                )
                if expected_min is None:
                    continue

                model = DataModel()
                model.load_and_process_data(json_bytes)
                streaming_df = model.get_indefinite_streaming_records()
                self.assertFalse(
                    streaming_df.empty,
                    f"Expected Indefinite Streaming records for {basename}",
                )

                actual_min, actual_max = self._extract_df_datetime_bounds(
                    streaming_df
                )
                self.assertEqual(
                    actual_min.date(),
                    expected_min.date(),
                    f"Indefinite Streaming min date mismatch in {basename}",
                )
                self.assertEqual(
                    actual_max.date(),
                    expected_max.date(),
                    f"Indefinite Streaming max date mismatch in {basename}",
                )
                executed.append(basename)

        self.assertGreater(
            len(executed),
            0,
            "Indefinite streaming interval test executed zero assertions",
        )


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        TestPlotTimeIntervals
    )
    result = runner.run(suite)
    print(f"\nTotal tests run: {result.testsRun}")
    passed = result.testsRun - len(result.failures) - len(result.errors)
    print(f"Total tests passed: {passed}")
