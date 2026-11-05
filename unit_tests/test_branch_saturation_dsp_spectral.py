"""Branch-saturation unit tests for CommonSense DSP & Spectral modules.

Covers edge-case numerical inputs, fallback pathways, cache invariants, and
clinical guardrails across:
- `dsp.primitives`
- `dsp.pac_cfc`
- `dsp.time_frequency`
- `dsp.stim_artifact_remover`
- `dsp.device_lead`
- `dsp.fooof_analyzer`
- `dsp.pats`
"""

# pylint: disable=protected-access,wrong-import-position

from __future__ import annotations

import builtins
from collections import OrderedDict
import importlib
from pathlib import Path
import sys
import types
from typing import Any
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import pywt
import scipy.signal

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from dsp import (  # noqa: E402
    fooof_analyzer,
    pac_cfc,
    pats,
    primitives,
    stim_artifact_remover,
)
from dsp.device_lead import DeviceLeadProcessor  # noqa: E402
from dsp.pac_cfc import PacCfcProcessor  # noqa: E402
from dsp.primitives import SignalPrimitivesMixin  # noqa: E402
from dsp.time_frequency import TimeFrequencyProcessor  # noqa: E402
from processor import DataProcessor  # noqa: E402


class _UnfreezableArray(np.ndarray):
    """NumPy ndarray subclass whose `.setflags(...)` raises ValueError."""

    def setflags(
        self,
        write: bool | None = None,
        align: bool | None = None,
        uic: bool | None = None,
    ) -> None:
        raise ValueError("Read-only view cannot toggle writeable flag")


class _BrokenMoveOrderedDict(OrderedDict):  # type: ignore[type-arg]
    """OrderedDict subclass whose `move_to_end` raises KeyError."""

    def move_to_end(self, key: Any, last: bool = True) -> None:
        raise KeyError(key)


class _BrokenIterDict(dict):  # type: ignore[type-arg]
    """Dict subclass whose `__iter__` raises RuntimeError on eviction."""

    def __iter__(self) -> Any:
        raise RuntimeError("Concurrent mutation during iteration")


class _CallableHookNoQualname:
    """Callable object with an empty `__qualname__` attribute."""

    __qualname__ = ""

    def __call__(self) -> None:
        pass


class _AmbiguousIsnaObject:
    """Custom object causing `bool(pd.isna(obj))` to raise ValueError."""

    def __array__(self, dtype: Any = None) -> np.ndarray:
        return np.array([np.nan, 1.0], dtype=dtype or float)


class TestPrimitivesBranchSaturation(unittest.TestCase):
    """Saturate remaining statement and branch paths in `dsp/primitives.py`."""

    def test_module_store_and_fooof_hot_reload_without_core_config(
        self,
    ) -> None:
        store = primitives._get_persistent_dsp_store()
        saved_fn = store.get("_BUTTER_SOS_FN")
        try:
            # Reload when `_BUTTER_SOS_FN` is already populated -> False branch
            self.assertIsNotNone(saved_fn)
            importlib.reload(primitives)
            # Reload when `_BUTTER_SOS_FN` is None -> True branch
            store["_BUTTER_SOS_FN"] = None
            importlib.reload(primitives)
            self.assertIsNotNone(store.get("_BUTTER_SOS_FN"))
        finally:
            if saved_fn is not None:
                store["_BUTTER_SOS_FN"] = saved_fn
            importlib.reload(primitives)

        # Trigger `_load_fooof_analyzer` reload when `core.config` is absent
        saved_cfg = sys.modules.pop("core.config", None)
        fa_mod: Any = sys.modules.get("dsp.fooof_analyzer") or fooof_analyzer
        real_ver = getattr(fa_mod, "FOOOF_ANALYZER_API_VERSION", 5)
        try:
            fa_mod.FOOOF_ANALYZER_API_VERSION = 0
            reloaded = SignalPrimitivesMixin._load_fooof_analyzer()
            self.assertGreaterEqual(
                getattr(reloaded, "FOOOF_ANALYZER_API_VERSION", 0), 5
            )
        finally:
            if saved_cfg is not None:
                sys.modules["core.config"] = saved_cfg
            fa_mod.FOOOF_ANALYZER_API_VERSION = real_ver

    def test_cache_hooks_freezing_and_eviction_fallbacks(self) -> None:
        hook_obj = _CallableHookNoQualname()
        orig_hooks = list(SignalPrimitivesMixin._EXTERNAL_CACHE_CLEAR_HOOKS)
        try:
            SignalPrimitivesMixin.register_cache_clear_hook(hook_obj)
            # Registering the exact same no-qualname hook a second time skips
            # append
            SignalPrimitivesMixin.register_cache_clear_hook(hook_obj)
            self.assertEqual(
                SignalPrimitivesMixin._EXTERNAL_CACHE_CLEAR_HOOKS.count(
                    hook_obj
                ),
                1,
            )
        finally:
            SignalPrimitivesMixin._EXTERNAL_CACHE_CLEAR_HOOKS[:] = orig_hooks

        class _NonDictCacheSub(SignalPrimitivesMixin):
            _RAW_SPECTROGRAM_CACHE = None  # type: ignore[assignment]

        _NonDictCacheSub.clear_dsp_caches()

        # `_freeze_cached_arrays` ValueError catch on unfreezable ndarray
        unfreezable = np.zeros(4, dtype=float).view(_UnfreezableArray)
        cache_payload = {"arr": unfreezable}
        SignalPrimitivesMixin._freeze_cached_arrays(cache_payload)
        self.assertIn("arr", cache_payload)

        # `_cache_get` KeyError catch during `move_to_end` returns default
        # (`None`)
        broken_lru = _BrokenMoveOrderedDict([("k1", {"val": 42})])
        got = SignalPrimitivesMixin._cache_get(broken_lru, "k1")
        self.assertIsNone(got)

        # `_cache_put` plain dict branch (`not isinstance(cache_dict,
        # OrderedDict)`)
        plain_cache: dict[str, Any] = {"old": 1}
        SignalPrimitivesMixin._cache_put(plain_cache, "new", 2, max_entries=5)
        self.assertEqual(plain_cache["new"], 2)

        # `_cache_put` RuntimeError fallback `.clear()` on broken iterator
        # eviction
        broken_iter = _BrokenIterDict({"a": 1, "b": 2})
        SignalPrimitivesMixin._cache_put(broken_iter, "c", 3, max_entries=1)
        self.assertEqual(dict(broken_iter), {"c": 3})

    def test_bandpass_outliers_and_snapshot_codec_edge_cases(self) -> None:
        # Short (<4 samples) 2D batch where all rows contain NaN
        all_nan_short = np.array([[np.nan, 1.0, 2.0], [0.0, np.nan, 1.0]])
        out_bp = SignalPrimitivesMixin.bandpass_batch_2d(
            all_nan_short, 13.0, 30.0, 250.0
        )
        self.assertEqual(out_bp.shape, (2, 3))

        # `remove_outliers`: finite input with negative threshold turns all
        # entries NaN
        all_masked = SignalPrimitivesMixin.remove_outliers(
            [1.0, 2.0, 3.0, 4.0], threshold=-1.0, interpolate=True
        )
        self.assertEqual(len(all_masked), 4)
        self.assertTrue(np.all(np.isnan(np.asarray(all_masked, dtype=float))))

        # `encode_for_snapshot`: Timedelta with mocked `pd.isna` True -> None
        # (line 530)
        td_val = pd.Timedelta(seconds=5)
        orig_isna = primitives.pd.isna
        with patch.object(
            primitives.pd,
            "isna",
            side_effect=lambda x: (
                True if isinstance(x, pd.Timedelta) else orig_isna(x)
            ),
        ):
            self.assertIsNone(SignalPrimitivesMixin.encode_for_snapshot(td_val))

        # `encode_for_snapshot`: `pd.NA` hits `bool(pd.isna(obj))` True -> None
        # (line 553)
        self.assertIsNone(SignalPrimitivesMixin.encode_for_snapshot(pd.NA))

        # `encode_for_snapshot`: custom object raising ValueError in
        # `bool(pd.isna(obj))`
        ambig = _AmbiguousIsnaObject()
        self.assertEqual(
            SignalPrimitivesMixin.encode_for_snapshot(ambig), str(ambig)
        )

        # `encode_for_snapshot`: custom object where `bool(pd.isna(obj))` is
        # False
        class _PlainCustomObj:
            def __str__(self) -> str:
                return "custom_token"

        self.assertEqual(
            SignalPrimitivesMixin.encode_for_snapshot(_PlainCustomObj()),
            "custom_token",
        )

        # `decode_from_snapshot`: non-dict/non-list primitive passthrough (line
        # 599)
        self.assertEqual(
            SignalPrimitivesMixin.decode_from_snapshot(12345), 12345
        )
        self.assertEqual(
            SignalPrimitivesMixin.decode_from_snapshot(("a", "b")), ("a", "b")
        )


class TestPacCfcBranchSaturation(unittest.TestCase):
    """Saturate remaining statement and branch paths in `dsp/pac_cfc.py`."""

    def test_1d_cfc_edge_segments_methods_and_smoothing(self) -> None:
        rng = np.random.default_rng(101)
        SignalPrimitivesMixin.clear_dsp_caches()

        # Channel missing TimeDomainData / SampleRateInHz skipped alongside
        # low-fs record
        # `fs=8.0, n_seg=32` -> `pad_len = min(int(8.0), 30) = 8 <= 8` ->
        # `pad_len = 0`!
        sig_low_fs = (
            np.sin(2.0 * np.pi * 1.5 * (np.arange(32) / 8.0))
            + 0.2 * rng.standard_normal(32)
        ).tolist()
        td_records = [
            {
                "key": "cfc_edge",
                "bad_ch": {"TimeDomainData": None, "SampleRateInHz": None},
                # Multi-segment gapped channel where first segment is < max(fs,
                # 32)
                "0-1-Left": {
                    "TimeDomainData": [0.1] * 10 + sig_low_fs,
                    "SampleRateInHz": 8.0,
                    "Integrity": {
                        "packet_drop_gaps": [
                            {"sample_idx": 10, "missing_ms": 500.0}
                        ]
                    },
                },
            }
        ]
        res_pac = PacCfcProcessor.prepare_brainsense_timedomain_cfc(
            td_records,
            low_freq=(1.0, 2.0),
            high_freq=(2.5, 3.5),
            window_sec=1.0,
            step_sec=1.0,
            n_bins=64,
            method="pac",
            interval=5,
        )
        self.assertEqual(len(res_pac), 1)

        # Single-window `interval=5` (`coup_arr.size <= 2` skips
        # gaussian_filter)
        res_1win = PacCfcProcessor.prepare_brainsense_timedomain_cfc(
            [
                {
                    "key": "cfc_1win",
                    "0-1-Left": {
                        "TimeDomainData": sig_low_fs,
                        "SampleRateInHz": 8.0,
                    },
                }
            ],
            low_freq=(1.0, 2.0),
            high_freq=(2.5, 3.5),
            window_sec=4.0,
            step_sec=4.0,
            n_bins=12,
            method="pac",
            interval=5,
        )
        self.assertEqual(len(res_1win), 1)

        # Flat zero signal rejected in `prepare_brainsense_timedomain_cfc`
        zero_td = [
            {
                "key": "cfc_zero",
                "0-2-Left": {
                    "TimeDomainData": [0.0] * 1000,
                    "SampleRateInHz": 250.0,
                },
            }
        ]
        res_zero_pac = PacCfcProcessor.prepare_brainsense_timedomain_cfc(
            zero_td, method="pac", window_sec=2.0
        )
        self.assertEqual(len(res_zero_pac), 0)
        res_zero_aac = PacCfcProcessor.prepare_brainsense_timedomain_cfc(
            zero_td, method="aac", window_sec=2.0
        )
        self.assertEqual(len(res_zero_aac), 0)

        # Gapped signal with one flat segment + one oscillatory segment
        gapped_flat_td = [
            {
                "key": "cfc_gapped_flat",
                "0-2-Left": {
                    "TimeDomainData": [0.0] * 500
                    + [
                        float(np.sin(2.0 * np.pi * 20.0 * (i / 250.0)))
                        for i in range(500)
                    ],
                    "SampleRateInHz": 250.0,
                    "Integrity": {
                        "packet_drop_gaps": [
                            {
                                "sample_idx": 500,
                                "missing_ms": 1000.0,
                                "missing_packets": 1,
                            }
                        ]
                    },
                },
            }
        ]
        res_gapped_flat = PacCfcProcessor.prepare_brainsense_timedomain_cfc(
            gapped_flat_td, method="aac", window_sec=1.5
        )
        self.assertEqual(len(res_gapped_flat), 1)

        # Force `starts = []` fallback (`if not starts and n_seg >=
        # int(sample_rate):`)
        orig_range = builtins.range
        with patch.object(
            pac_cfc,
            "range",
            side_effect=lambda *args: (
                [] if len(args) == 3 else orig_range(*args)
            ),
            create=True,
        ):
            SignalPrimitivesMixin.clear_dsp_caches()
            res_empty_starts = (
                PacCfcProcessor.prepare_brainsense_timedomain_cfc(
                    [
                        {
                            "key": "cfc_starts_fallback",
                            "0-2-Left": {
                                "TimeDomainData": rng.standard_normal(
                                    500
                                ).tolist(),
                                "SampleRateInHz": 250.0,
                            },
                        }
                    ],
                    window_sec=1.5,
                )
            )
            self.assertEqual(len(res_empty_starts), 1)

        # Partial missing runs (NaN/Inf tails), zero-energy subwindows, and
        # 2-sample micro-plateau (< min_flat_diffs) regression lock
        t_10s = np.arange(2500) / 250.0
        x_10s = np.sin(2.0 * np.pi * 10.0 * t_10s) + 0.5 * np.sin(
            2.0 * np.pi * 70.0 * t_10s
        )
        cfc_cfg = {
            "method": "ppc",
            "low_freq": (8.0, 12.0),
            "high_freq": (68.0, 72.0),
            "window_sec": 2.0,
            "step_sec": 1.0,
            "interval": 0,
        }
        ctrl_1d = PacCfcProcessor.prepare_brainsense_timedomain_cfc(
            [
                {
                    "key": "ctrl",
                    "0-1-Left": {
                        "TimeDomainData": x_10s,
                        "SampleRateInHz": 250.0,
                    },
                }
            ],
            **cfc_cfg,
        )[0]
        self.assertEqual(len(ctrl_1d["t"]), 9)
        for tail in (
            np.full(5000, np.nan),
            np.full(5000, np.inf),
            np.zeros(5000),
            np.full(5000, 7.0),
        ):
            r_tail = PacCfcProcessor.prepare_brainsense_timedomain_cfc(
                [
                    {
                        "key": "tail",
                        "0-1-Left": {
                            "TimeDomainData": np.r_[x_10s, tail],
                            "SampleRateInHz": 250.0,
                        },
                    }
                ],
                **cfc_cfg,
            )[0]
            np.testing.assert_array_equal(r_tail["t"], ctrl_1d["t"])
            np.testing.assert_allclose(
                r_tail["coupling_trace"],
                ctrl_1d["coupling_trace"],
                rtol=0.0,
                atol=0.0,
            )
            self.assertEqual(len(r_tail["gap_windows"]), 1)
            self.assertEqual(r_tail["gap_windows"][0]["wall_start_s"], 10.0)
            self.assertEqual(r_tail["gap_windows"][0]["wall_end_s"], 30.0)

        # Interior zero-energy subwindow + 2-sample micro-plateau
        x_micro = x_10s.copy()
        x_micro[100] = x_micro[99]
        mid_flat = np.r_[x_micro, np.zeros(2500), x_10s]
        r_mid = PacCfcProcessor.prepare_brainsense_timedomain_cfc(
            [
                {
                    "key": "mid",
                    "0-1-Left": {
                        "TimeDomainData": mid_flat,
                        "SampleRateInHz": 250.0,
                    },
                }
            ],
            **cfc_cfg,
        )[0]
        self.assertEqual(len(r_mid["t"]), 18)
        np.testing.assert_array_equal(r_mid["t"][9:], ctrl_1d["t"] + 20.0)
        np.testing.assert_allclose(
            r_mid["coupling_trace"][9:],
            ctrl_1d["coupling_trace"],
            rtol=0.0,
            atol=0.0,
        )

        # 2D alternating NaNs rejected instead of compacting non-contiguous samples
        t_30s = np.arange(7500) / 250.0
        y_alt = np.sin(2.0 * np.pi * 10.0 * t_30s) + 0.5 * np.sin(
            2.0 * np.pi * 70.0 * t_30s
        )
        y_alt[1::2] = np.nan
        res_alt_2d = PacCfcProcessor.prepare_2d_pac_comodulogram(
            [
                {
                    "key": "alt",
                    "0-1-Left": {
                        "TimeDomainData": y_alt,
                        "SampleRateInHz": 250.0,
                    },
                }
            ],
            method="ppc",
            phase_range=(10.0, 20.0),
            phase_step=10.0,
            amp_range=(70.0, 110.0),
            amp_step=40.0,
            z_score_norm=False,
            smooth_sigma=0.0,
        )
        self.assertEqual(res_alt_2d["individual"], [])

    def test_2d_comodulogram_ppc_aac_gapped_and_multisession_branches(
        self,
    ) -> None:
        rng = np.random.default_rng(202)
        PacCfcProcessor._PAC_2D_CHANNEL_CACHE.clear()

        # Direct `_compute_2d_ppc_matrix` with `amp <= phase` entries (`mask_m`
        # False)
        # and `z_score_norm=False`
        p_grid = np.array([20.0, 25.0])
        a_grid = np.array(
            [15.0, 50.0]
        )  # row 0 has `a <= p` so `valid_pair` False
        p_ang = rng.uniform(-np.pi, np.pi, (2, 300))
        a_ang = rng.uniform(-np.pi, np.pi, (2, 300))
        raw_ppc, fin_ppc, nm_ppc = PacCfcProcessor._compute_2d_ppc_matrix(
            p_ang,
            a_ang,
            p_grid,
            a_grid,
            z_score_norm=False,
            n_surrogates=4,
        )
        self.assertEqual(raw_ppc.shape, (2, 2))
        self.assertEqual(nm_ppc.shape, (2, 2))
        np.testing.assert_allclose(raw_ppc, fin_ppc)

        # Also with `n_surrogates > 0` and `valid_pair` all False so `mask_m`
        # False in surrogate loop
        raw_p2, fin_p2, _ = PacCfcProcessor._compute_2d_ppc_matrix(
            rng.uniform(-np.pi, np.pi, (1, 200)),
            rng.uniform(-np.pi, np.pi, (1, 200)),
            np.array([30.0]),
            np.array([20.0]),  # `20 <= 30` -> `valid_pair` all False!
            z_score_norm=True,
            n_surrogates=4,
        )
        self.assertEqual(raw_p2.shape, (1, 1))
        self.assertEqual(fin_p2.shape, (1, 1))

        # `prepare_2d_pac_comodulogram`:
        # 1) Invalid channel skipped (`717->718`)
        # 2) Gapped >30s saturation (`rem_s <= 0.5 -> break` at line 822)
        # 3) Gapped tiny segments (`dur_s < 1.0` -> `len(seg_epoch) < fs` ->
        # `continue` at 852 & 927)
        fs_hi = 250.0
        long_seg_a = rng.standard_normal(int(20.0 * fs_hi)).tolist()
        long_seg_b = rng.standard_normal(int(15.0 * fs_hi)).tolist()
        long_seg_c = rng.standard_normal(int(10.0 * fs_hi)).tolist()
        tiny_segs = rng.standard_normal(
            int(2.4 * fs_hi)
        ).tolist()  # 3 x 0.8s < 1.0s!
        td_gapped = [
            {
                "key": "pac2d_gaps",
                "bad_ch": {"TimeDomainData": None, "SampleRateInHz": None},
                "0-1-Left": {
                    "TimeDomainData": long_seg_a + long_seg_b + long_seg_c,
                    "SampleRateInHz": fs_hi,
                    "Integrity": {
                        "packet_drop_gaps": [
                            {
                                "sample_idx": len(long_seg_a),
                                "missing_ms": 500.0,
                            },
                            {
                                "sample_idx": len(long_seg_a) + len(long_seg_b),
                                "missing_ms": 500.0,
                            },
                        ]
                    },
                },
                "1-2-Left": {
                    "TimeDomainData": tiny_segs,
                    "SampleRateInHz": fs_hi,
                    "Integrity": {
                        "packet_drop_gaps": [
                            {
                                "sample_idx": int(0.8 * fs_hi),
                                "missing_ms": 500.0,
                            },
                            {
                                "sample_idx": int(1.6 * fs_hi),
                                "missing_ms": 500.0,
                            },
                        ]
                    },
                },
            }
        ]
        res_ppc_nosmooth = PacCfcProcessor.prepare_2d_pac_comodulogram(
            td_gapped,
            phase_range=(13.0, 20.0),
            amp_range=(50.0, 70.0),
            phase_step=7.0,
            amp_step=20.0,
            method="ppc",
            smooth_sigma=0.0,
            n_surrogates=0,
            z_score_norm=False,
        )
        self.assertEqual(len(res_ppc_nosmooth["individual"]), 1)
        self.assertEqual(len(res_ppc_nosmooth["averaged"]), 0)

        # Low `fs=16.0` (`pad_n = int(16.0 * 0.5) = 8 <= 8 -> pad_n = 0`) +
        # `amp_range` above Nyquist (`lo_a >= hi_a` at line 894) +
        # `method="aac"` with `smooth_sigma=0.0`
        low_fs_sig = [
            float(
                np.sin(2.0 * np.pi * 2.5 * (i / 16.0))
                + 0.4 * np.sin(2.0 * np.pi * 5.0 * (i / 16.0))
            )
            for i in range(128)
        ]
        td_low_fs = [
            {
                "key": "pac2d_lowfs_1",
                "0-3-Left": {
                    "TimeDomainData": low_fs_sig,
                    "SampleRateInHz": 16.0,
                },
            },
            {
                "key": "pac2d_lowfs_2",
                "0-3-Left": {
                    "TimeDomainData": low_fs_sig,
                    "SampleRateInHz": 16.0,
                },
            },
        ]
        res_aac_multi = PacCfcProcessor.prepare_2d_pac_comodulogram(
            td_low_fs,
            phase_range=(2.0, 3.0),
            amp_range=(
                4.0,
                12.0,
            ),  # 12.0 > nyq=8.0 -> last amp grid has `lo_a >= hi_a`!
            phase_step=1.0,
            amp_step=4.0,
            method="aac",
            smooth_sigma=0.0,
            n_surrogates=0,
            z_score_norm=False,
        )
        self.assertEqual(len(res_aac_multi["individual"]), 2)
        self.assertEqual(len(res_aac_multi["averaged"]), 1)

        # `method="aac"` where `n_pk < n_bins` (`128 < 256` -> `1063->1075` False branch)
        res_aac_many_bins = PacCfcProcessor.prepare_2d_pac_comodulogram(
            td_low_fs[:1],
            phase_range=(2.0, 3.0),
            amp_range=(4.0, 6.0),
            phase_step=1.0,
            amp_step=2.0,
            n_bins=256,
            method="aac",
            smooth_sigma=0.0,
            n_surrogates=0,
            z_score_norm=False,
        )
        self.assertEqual(len(res_aac_many_bins["individual"]), 1)


class TestTimeFrequencyBranchSaturation(unittest.TestCase):
    """Saturate statement and branch paths in `dsp/time_frequency.py`."""

    def test_spectrogram_short_gapped_and_stim_switch_branches(self) -> None:
        rng = np.random.default_rng(303)
        TimeFrequencyProcessor._RAW_SPECTROGRAM_CACHE.clear()

        # 1) Non-zero length-3 signal (`len < 4` skips pre-bandpass &
        # post-bandpass)
        # 2) Gapped recording with `interval=0` (unsmoothed) and `stim_switch`
        # gap
        # 3) Gapped recording where all segments have <8 samples (`f_ref is
        # None`)
        seg_a = rng.standard_normal(500).tolist()
        seg_b = rng.standard_normal(500).tolist()
        td_spec = [
            {
                "key": "spec_edge",
                "short_ch": {
                    "TimeDomainData": [1.0, -2.0, 1.5],
                    "SampleRateInHz": 250.0,
                },
                "gap_ch": {
                    "TimeDomainData": seg_a + seg_b,
                    "SampleRateInHz": 250.0,
                    "ConcatenateGaps": False,
                    "Integrity": {
                        "stim_switch_gaps": [
                            {"sample_idx": 500, "missing_ms": 400.0}
                        ]
                    },
                },
                "tiny_gap_ch": {
                    "TimeDomainData": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                    "SampleRateInHz": 250.0,
                    "ConcatenateGaps": False,
                    "Integrity": {
                        "packet_drop_gaps": [
                            {"sample_idx": 3, "missing_ms": 1000.0}
                        ]
                    },
                },
            }
        ]
        out = TimeFrequencyProcessor.prepare_brainsense_timedomain_spectrogram(
            td_spec,
            nperseg=64,
            noverlap=32,
            interval=0,
            target_band=(13.0, 30.0),
        )
        keys_out = [item["channel"] for item in out]
        self.assertIn("gap_ch", keys_out)
        self.assertNotIn("tiny_gap_ch", keys_out)

    def test_cwt_single_and_batch_fft_trim_and_error_branches(self) -> None:
        rng = np.random.default_rng(404)
        sig_1d = rng.standard_normal(64)
        sig_2d = rng.standard_normal((2, 64))

        # 1) Scalar-yielding 1-element scale + ascending scales
        # (`reverse_rows=True`)
        with patch.object(pywt, "scale2frequency", return_value=25.0):
            f1, m1 = TimeFrequencyProcessor._cwt_morlet_magnitude_fft(
                sig_1d, np.array([10.0]), "cmor1.0-6.0", 250.0, 125.0
            )
            self.assertEqual(m1.shape, (1, 64))
            self.assertEqual(f1.shape, (1,))

            fb1, mb1 = TimeFrequencyProcessor._cwt_morlet_magnitude_fft_batch(
                sig_2d, np.array([10.0]), "cmor1.0-6.0", 250.0, 125.0
            )
            self.assertEqual(mb1.shape, (2, 1, 64))
            self.assertEqual(fb1.shape, (1,))

        # Ascending scales (`[5.0, 10.0]`) -> descending frequencies
        # (`reverse_rows=True`)
        f_rev, m_rev = TimeFrequencyProcessor._cwt_morlet_magnitude_fft(
            sig_1d, np.array([5.0, 10.0]), "cmor1.0-6.0", 250.0, 1000.0
        )
        self.assertLess(f_rev[0], f_rev[1])
        self.assertEqual(m_rev.shape, (2, 64))

        fb_rev, mb_rev = TimeFrequencyProcessor._cwt_morlet_magnitude_fft_batch(
            sig_2d, np.array([5.0, 10.0]), "cmor1.0-6.0", 250.0, 1000.0
        )
        self.assertLess(fb_rev[0], fb_rev[1])
        self.assertEqual(mb_rev.shape, (2, 2, 64))

        # 2) `d == 0` (`int_psi_scale.size == 2`): `scale * x_span` in `(1.0,
        # 2.0)`
        # Single scale (`b_len == 1`) AND two scales sharing `sz` (`b_len > 1`)
        _, x_wav = pywt.integrate_wavelet(
            pywt.ContinuousWavelet("cmor1.0-6.0"), precision=12
        )
        x_span = float(x_wav[-1] - x_wav[0])
        sc_d0_a = 1.3 / x_span
        sc_d0_b = 1.7 / x_span
        _, m_d0_single = TimeFrequencyProcessor._cwt_morlet_magnitude_fft(
            sig_1d, np.array([sc_d0_a]), "cmor1.0-6.0", 1.0, 1e6
        )
        self.assertEqual(m_d0_single.shape, (1, 64))

        _, m_d0_multi = TimeFrequencyProcessor._cwt_morlet_magnitude_fft(
            sig_1d, np.array([sc_d0_a, sc_d0_b]), "cmor1.0-6.0", 1.0, 1e6
        )
        self.assertEqual(m_d0_multi.shape, (2, 64))

        _, mb_d0 = TimeFrequencyProcessor._cwt_morlet_magnitude_fft_batch(
            sig_2d, np.array([sc_d0_a, sc_d0_b]), "cmor1.0-6.0", 1.0, 1e6
        )
        self.assertEqual(mb_d0.shape, (2, 2, 64))

        # 3) `d < 0` (`int_psi_scale.size == 1` -> `coef.shape[-1] < n_sig` ->
        # ValueError)
        with self.assertRaises(ValueError):
            TimeFrequencyProcessor._cwt_morlet_magnitude_fft(
                sig_1d, np.array([0.03]), "cmor1.0-6.0", 1.0, 1e6
            )
        with self.assertRaises(ValueError):
            TimeFrequencyProcessor._cwt_morlet_magnitude_fft(
                sig_1d, np.array([0.02, 0.03]), "cmor1.0-6.0", 1.0, 1e6
            )
        with self.assertRaises(ValueError):
            TimeFrequencyProcessor._cwt_morlet_magnitude_fft_batch(
                sig_2d, np.array([0.02, 0.03]), "cmor1.0-6.0", 1.0, 1e6
            )

    def test_scalogram_gapped_stitch_switch_and_wavelet_errors(self) -> None:
        rng = np.random.default_rng(505)
        TimeFrequencyProcessor._RAW_SCALOGRAM_CACHE.clear()

        # Invalid wavelet across >=2 equal-length continuous channels triggers:
        # - pre-batch exception handler (`740-741`)
        # - single-channel exception handler (`1008-1009`)
        # - gapped segment exception handler (`849-850`) + `freqs_filtered is
        # None` (`939-940`)
        s1 = rng.standard_normal(128).tolist()
        s2 = rng.standard_normal(128).tolist()
        td_invalid = [
            {
                "key": "scalo_err",
                "0-1-Left": {"TimeDomainData": s1, "SampleRateInHz": 250.0},
                "1-2-Left": {"TimeDomainData": s2, "SampleRateInHz": 250.0},
                "2-3-Left": {
                    "TimeDomainData": s1 + s2,
                    "SampleRateInHz": 250.0,
                    "ConcatenateGaps": False,
                    "Integrity": {
                        "packet_drop_gaps": [
                            {"sample_idx": 128, "missing_ms": 500.0}
                        ]
                    },
                },
            }
        ]
        out_err = (
            TimeFrequencyProcessor.prepare_brainsense_timedomain_scalogram(
                td_invalid, wavelet="nonexistent_wavelet_test"
            )
        )
        self.assertEqual(out_err, [])

        # Valid gapped scalogram covering:
        # - `missing_s == 0.0` (`865->883`) + `type == "recording_stitch"`
        # (`892->893`, with & without `short_time`)
        # - `type == "stim_switch"` (`901->902`)
        # - `interval=0` unsmoothed (`960->980`)
        seg_x = rng.standard_normal(64).tolist()
        td_gaps = [
            {
                "key": "scalo_gaps",
                "0-2-Left": {
                    "TimeDomainData": seg_x + seg_x + seg_x + seg_x + seg_x,
                    "SampleRateInHz": 250.0,
                    "ConcatenateGaps": False,
                    "Integrity": {
                        "recording_stitch_gaps": [
                            {
                                "sample_idx": 64,
                                "inter_gap_ms": 1200.0,
                                "rec_label": "Rec 2",
                                "short_time": "10:15",
                            },
                            {
                                "sample_idx": 128,
                                "inter_gap_ms": 800.0,
                                "rec_label": "Rec 3",
                            },
                        ],
                        "stim_switch_gaps": [
                            {"sample_idx": 192, "missing_ms": 500.0}
                        ],
                        "packet_drop_gaps": [
                            {"sample_idx": 256, "missing_ms": 250.0}
                        ],
                    },
                },
            }
        ]
        out_unsm = (
            TimeFrequencyProcessor.prepare_brainsense_timedomain_scalogram(
                td_gaps, interval=0
            )
        )
        self.assertEqual(len(out_unsm), 1)

        # Gapped scalogram with `interval=5` where cached `seg_col_spans`
        # includes a 1-column span
        # (`(c1 - c0) <= 1` -> `971->970` false branch)
        TimeFrequencyProcessor._RAW_SCALOGRAM_CACHE.clear()
        orig_cwt = TimeFrequencyProcessor._cwt_morlet_magnitude_fft

        def _one_col_first_seg(
            sig_arr: np.ndarray, *args: Any, **kwargs: Any
        ) -> tuple[np.ndarray, np.ndarray]:
            freqs, mag = orig_cwt(sig_arr, *args, **kwargs)
            if sig_arr.size == 8:
                return freqs, mag[:, :1]
            return freqs, mag

        td_1col = [
            {
                "key": "scalo_1col",
                "0-3-Left": {
                    "TimeDomainData": rng.standard_normal(8).tolist()
                    + rng.standard_normal(32).tolist(),
                    "SampleRateInHz": 250.0,
                    "ConcatenateGaps": False,
                    "Integrity": {
                        "packet_drop_gaps": [
                            {"sample_idx": 8, "missing_ms": 200.0}
                        ]
                    },
                },
            }
        ]
        with patch.object(
            TimeFrequencyProcessor,
            "_cwt_morlet_magnitude_fft",
            side_effect=_one_col_first_seg,
        ):
            out_1col = (
                TimeFrequencyProcessor.prepare_brainsense_timedomain_scalogram(
                    td_1col, interval=5
                )
            )
            self.assertEqual(len(out_1col), 1)


class TestStimArtifactRemoverBranchSaturation(unittest.TestCase):
    """Saturate statement and branch paths in `dsp/stim_artifact_remover.py`."""

    def test_fminsearch_and_contiguous_harmonic_stage_fallbacks(self) -> None:
        # Default `max_fun_evals=None, max_iter=None` (`67->68`, `69->70`)
        x_opt, _ = stim_artifact_remover._matlab_fminsearch_1d(
            lambda x: (x - 2.5) ** 2, 2.0
        )
        self.assertAlmostEqual(x_opt, 2.5, places=3)

        # `max_iter=1` -> immediate loop skip (`87->139`)
        x_iter1, _ = stim_artifact_remover._matlab_fminsearch_1d(
            lambda x: (x - 2.5) ** 2, 2.0, max_iter=1
        )
        self.assertTrue(np.isfinite(x_iter1))

        # `_ContiguousHarmonicStage` with `bw == 0` -> `206->207`, `323->324`
        y_sig = np.linspace(-1.0, 1.0, 24)
        stage_bw0 = stim_artifact_remover._ContiguousHarmonicStage(
            0, y_sig, 0, 1.0
        )
        expected_var = float(np.var(y_sig))
        np.testing.assert_allclose(
            stage_bw0.eval_batch(np.array([2.5, 3.5])),
            np.full(2, expected_var),
        )
        self.assertAlmostEqual(stage_bw0.eval_single(2.5), expected_var)

        # Normal stage with all-degenerate periods `[1.0, 2.0]` (`sin_half == 0`
        # -> `288->292`)
        stage = stim_artifact_remover._ContiguousHarmonicStage(0, y_sig, 2, 1.0)
        res_degen = stage.eval_batch(np.array([1.0, 2.0]))
        self.assertEqual(res_degen.shape, (2,))

        # `LinAlgError` fallback in `eval_batch` (lines 299-306) and
        # `eval_single` (lines 399-400)
        orig_solve = np.linalg.solve
        call_counter = {"n": 0}

        def _flaky_solve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            call_counter["n"] += 1
            # Call 1 is the 3D batch solve; call 2 succeeds on item 0; call 3
            # raises on item 1
            if call_counter["n"] in (1, 3):
                raise np.linalg.LinAlgError("Singular harmonic matrix")
            return orig_solve(a, b)

        with patch("numpy.linalg.solve", side_effect=_flaky_solve):
            res_fb = stage.eval_batch(np.array([2.7, 3.3]))
            self.assertEqual(res_fb.shape, (2,))
            self.assertTrue(np.all(np.isfinite(res_fb)))

        with patch(
            "numpy.linalg.solve",
            side_effect=np.linalg.LinAlgError("Singular single solve"),
        ):
            val_single = stage.eval_single(2.7)
            self.assertTrue(np.isfinite(val_single))

    def test_parrm_period_filter_and_attenuation_edges(self) -> None:
        # Flat constant LFP (`mean_abs == 0`) & short LFP (`seg_len < 16`)
        p_flat = stim_artifact_remover.find_period_lfp_parrm(
            np.ones(64), seed_period=1.923
        )
        self.assertTrue(np.isfinite(p_flat))

        p_short = stim_artifact_remover.find_period_lfp_parrm(
            np.arange(10, dtype=float), seed_period=1.923
        )
        self.assertAlmostEqual(p_short, 1.923)

        # Long LFP (`seg_len = 27000` -> `seg_len * use_c[2] = 25650 >= 25000`
        # -> `473-476`)
        lfp_long = np.sin(np.arange(27002, dtype=float) * (2.0 * np.pi / 2.0))
        p_long = stim_artifact_remover.find_period_lfp_parrm(
            lfp_long, seed_period=2.0
        )
        self.assertAlmostEqual(p_long, 2.0, places=2)

        # `n_span < 8` (`479->480` and `stage_ev is None` `509->517`)
        with patch.object(
            stim_artifact_remover.np,
            "unique",
            return_value=np.array([2]),
        ):
            p_tiny_stage = stim_artifact_remover.find_period_lfp_parrm(
                np.sin(np.arange(32, dtype=float)), seed_period=2.1
            )
            self.assertAlmostEqual(p_tiny_stage, 2.1)

        # `periodic_filter_parrm`: `omit_width >= 10**6` skips auto-width while
        # loop (`547->562`)
        kern = stim_artifact_remover.periodic_filter_parrm(
            period=2.0, temporal_width=None, omit_width=10**6, period_width=0.02
        )
        self.assertGreater(kern.size, 0)

        # Invalid `direction` -> ValueError (`572->573`)
        with self.assertRaises(ValueError):
            stim_artifact_remover.periodic_filter_parrm(
                period=2.0, temporal_width=20, direction="sideways"
            )

        # `apply_parrm_filter`: empty signal (`596->597`)
        empty_out = stim_artifact_remover.apply_parrm_filter(
            np.array([], dtype=float), kern
        )
        self.assertEqual(empty_out.size, 0)

        # `compute_aliased_stim_frequencies`: powerline already in `freqs` /
        # above Nyquist (`642->640`)
        freqs_pl = stim_artifact_remover.compute_aliased_stim_frequencies(
            60.0, 150.0, max_harmonic=2, include_powerline_hz=60.0
        )
        self.assertIn(60.0, freqs_pl)

        # `_compute_peak_attenuation_db`: out-of-range target frequency
        # (`674->670`, `682->683`)
        att = stim_artifact_remover._compute_peak_attenuation_db(
            np.sin(np.arange(256, dtype=float)),
            np.sin(np.arange(256, dtype=float)) * 0.5,
            250.0,
            [5000.0],
        )
        self.assertEqual(att, (0.0, 0.0))

    def test_scan_narrowband_peaks_and_auto_detect_stim_branches(self) -> None:
        rng = np.random.default_rng(606)
        fs = 250.0
        t = np.arange(2000, dtype=float) / fs

        # 1) `precomputed_welch` with <4 bins (`746->747`; `len(raw) >= 2 * fs`)
        self.assertEqual(
            stim_artifact_remover.scan_narrowband_artifact_peaks(
                rng.standard_normal(600),
                fs,
                precomputed_welch=(
                    np.array([0.0, 1.0, 2.0]),
                    np.array([1.0, 1.0, 1.0]),
                ),
            ),
            [],
        )

        # 2) `min_freq_hz` above Nyquist (`max_bin <= min_bin` -> `797->798`) +
        #    duplicate/invalid `candidate_rates_hz` (`753->752`)
        self.assertEqual(
            stim_artifact_remover.scan_narrowband_artifact_peaks(
                rng.standard_normal(600),
                fs,
                candidate_rates_hz=[0.0, 130.0, 130.0],
                min_freq_hz=200.0,
            ),
            [],
        )

        # 3) Coarse 5-bin `precomputed_welch` so `len(bg_left) + len(bg_right)
        # == 0` (`823`)
        self.assertEqual(
            stim_artifact_remover.scan_narrowband_artifact_peaks(
                rng.standard_normal(200),
                60.0,
                min_freq_hz=10.0,
                precomputed_welch=(
                    np.array([0.0, 10.0, 20.0, 30.0, 40.0]),
                    np.array([0.0, 0.0, 100.0, 0.0, 0.0]),
                ),
            ),
            [],
        )

        # 3) Coarse Welch where background flank `[min_bin..max_bin]` is
        # completely excluded (`822->823`)
        f_coarse = np.array([0.0, 30.0, 60.0, 90.0, 120.0])
        p_coarse = np.array([1.0, 1.0, 1.0, 1.0, 50.0])
        self.assertEqual(
            stim_artifact_remover.scan_narrowband_artifact_peaks(
                rng.standard_normal(256),
                fs,
                min_freq_hz=115.0,
                precomputed_welch=(f_coarse, p_coarse),
            ),
            [],
        )

        # 4) Strong peak failing strict `max_fwhm_hz=0.01` (`854->855`)
        tone_120 = 10.0 * np.sin(
            2.0 * np.pi * 120.0 * t
        ) + 0.1 * rng.standard_normal(t.size)
        self.assertEqual(
            stim_artifact_remover.scan_narrowband_artifact_peaks(
                tone_120, fs, max_fwhm_hz=0.01
            ),
            [],
        )

        # 5) `auto_detect_stim_frequency`:
        # - `_local_prominence` with negative `f_center` (`i1 <= i0` -> `920`)
        # - `_local_prominence` with tiny 4-bin Welch so `bg` is empty (`938`)
        with (
            patch.object(
                stim_artifact_remover,
                "compute_aliased_stim_frequencies",
                return_value=[-1000.0, 50.0],
            ),
            patch.object(
                scipy.signal,
                "welch",
                return_value=(
                    np.array([49.8, 49.9, 50.0, 50.1]),
                    np.array([1.0, 2.0, 10.0, 2.0]),
                ),
            ),
        ):
            det_edge = stim_artifact_remover.auto_detect_stim_frequency(
                rng.standard_normal(128),
                fs,
                candidate_rates_hz=[0.0, 130.0, 130.0],
            )
            self.assertIn("artifact_suspected", det_edge)

        # 6) Candidate `rate = 260.0 > nyq` where `rate >= k_mult * fs`
        # (`967->970` -> `k_mult*fs + f_ex`),
        # and `detected_peaks` forced empty while `best_ratio >= 8.0`
        # (`981->1002`)
        tone_10 = 15.0 * np.sin(
            2.0 * np.pi * 10.0 * t
        ) + 0.1 * rng.standard_normal(t.size)
        with patch.object(
            stim_artifact_remover,
            "scan_narrowband_artifact_peaks",
            return_value=[],
        ):
            det_260 = stim_artifact_remover.auto_detect_stim_frequency(
                tone_10, fs, candidate_rates_hz=[260.0]
            )
            self.assertTrue(det_260["artifact_suspected"])
            self.assertAlmostEqual(det_260["stim_freq_hz"], 260.0, delta=1.0)

        # 7) Low `fs = 60.0` (`nyq = 30 < 35.0` -> `np.any(m_hf)` False
        # `983->1002`)
        #    and ultra-low `fs = 6.0` (`len(bg_l) + len(bg_r) == 0` -> `938`)
        det_low_fs = stim_artifact_remover.auto_detect_stim_frequency(
            rng.standard_normal(300), 60.0
        )
        self.assertFalse(det_low_fs["artifact_suspected"])

        det_ultra_low = stim_artifact_remover.auto_detect_stim_frequency(
            rng.standard_normal(200), 6.0
        )
        self.assertFalse(det_ultra_low["artifact_suspected"])

        # 8) Non-standard high-frequency tone at 82 Hz over a flat deterministic
        # floor
        # (`detected_peaks=[]`, `best_ratio < 8`, `ratio_hf >= 8.0` ->
        # `987->988..990`)
        flat_floor = np.sin(
            2.0 * np.pi * np.linspace(36.0, 124.0, 177)[:, None] * t[None, :]
        ).sum(axis=0)
        tone_82 = 50.0 * np.sin(2.0 * np.pi * 82.0 * t) + 0.5 * flat_floor
        with patch.object(
            stim_artifact_remover,
            "scan_narrowband_artifact_peaks",
            return_value=[],
        ):
            det_82 = stim_artifact_remover.auto_detect_stim_frequency(
                tone_82, fs, candidate_rates_hz=None
            )
            self.assertTrue(det_82["artifact_suspected"])
            self.assertAlmostEqual(det_82["stim_freq_hz"], 82.0, delta=1.0)


class TestDeviceLeadBranchSaturation(unittest.TestCase):
    """Saturate remaining statement and branch paths in `dsp/device_lead.py`."""

    def test_contact_parser_and_clinical_triage_branches(self) -> None:
        # Word prefix with invalid suffix (`"ones"` -> `rest="s"` loops
        # `130->127`)
        self.assertEqual(
            DeviceLeadProcessor._parse_contact_ring_seg("ones"), (None, "")
        )

        # `_extract_lead_metadata_from_json` with unknown hemisphere/model
        # (`44->34`)
        self.assertEqual(
            DeviceLeadProcessor._extract_lead_metadata_from_json(
                {
                    "LeadConfiguration": [
                        {"Hemisphere": "UnknownHemi", "Model": ""}
                    ]
                }
            ),
            {},
        )

        # `_build_visit_clinical_triage` with nominal contacts + firmware flag
        # (`413-415`)
        triage_fw = DeviceLeadProcessor._build_visit_clinical_triage(
            [
                {
                    "Hemisphere": "Left",
                    "Type": "Monopolar",
                    "Electrode1": "Case",
                    "Electrode2": "0",
                    "ResultValue": 1000,
                }
            ],
            raw_status="ImpedanceStatus.Investigate",
        )
        self.assertEqual(triage_fw["severity"], "elevated")
        self.assertIn("Firmware Flag", triage_fw["badge_label"])

        # `_build_visit_clinical_triage`:
        # - Unparseable monopolar label + invalid float ResultValue (`ohm_val =
        # np.nan`, zone="missing")
        # - Anode contact role (`"Anode (+)"`)
        # - Bipolar entries with invalid string, `None`, `Case` electrode, and
        # `<250` short ohm
        flat_items = [
            {
                "Hemisphere": "Left",
                "Type": "Monopolar",
                "Electrode1": "Case",
                "Electrode2": "CustomUnparsed",
                "ResultValue": "invalid_ohm",
            },
            {
                "Hemisphere": "Left",
                "Type": "Monopolar",
                "Electrode1": "Case",
                "Electrode2": "1a",
                "ResultValue": 1100,
            },
            {
                "Hemisphere": "Left",
                "Type": "Bipolar",
                "Electrode1": "0",
                "Electrode2": "1a",
                "ResultValue": "bad_bi",
            },
            {
                "Hemisphere": "Left",
                "Type": "Bipolar",
                "Electrode1": "0",
                "Electrode2": "1a",
                "ResultValue": None,
            },
            {
                "Hemisphere": "Left",
                "Type": "Bipolar",
                "Electrode1": "Case",
                "Electrode2": "1a",
                "ResultValue": 120.0,
            },
        ]
        triage = DeviceLeadProcessor._build_visit_clinical_triage(
            flat_items,
            raw_status="OK",
            clin_ctx={
                "Left": {
                    "active_contacts": {},
                    "anode_contacts": {"1A": True},
                }
            },
        )
        self.assertEqual(triage["severity"], "critical")
        roles = [
            c["therapy_role"] for c in triage["hemispheres"]["Left"]["contacts"]
        ]
        self.assertIn("Anode (+)", roles)

    def test_process_impedance_filter_group_and_longitudinal_delta(
        self,
    ) -> None:
        # `process_impedance_data`: empty input (`466`), and non-list
        # `Hemisphere` with
        # non-empty `SessionDate` and no `_source_files` (`507`, `515->589`,
        # `590`, `663`)
        self.assertEqual(DeviceLeadProcessor.process_impedance_data([]), {})
        self.assertEqual(
            DeviceLeadProcessor.process_impedance_data(
                [
                    {
                        "SessionDate": "2025-05-01T10:00:00Z",
                        "Hemisphere": "not_a_list",
                    }
                ]
            ),
            {},
        )

        # `prepare_group_history_plot_data` with empty `SignalFrequencies`
        # (`727->716`)
        self.assertEqual(
            DeviceLeadProcessor.prepare_group_history_plot_data(
                [
                    {
                        "SessionDate": "2025-01-01",
                        "Groups": [
                            {
                                "GroupId": "A",
                                "ProgramSettings": {
                                    "SensingChannel": [
                                        {
                                            "HemisphereLocation": "Left",
                                            "Channel": "0-2",
                                            "SensingSetup": {
                                                "ChannelSignalResult": {
                                                    "SignalFrequencies": [],
                                                    "SignalPsdValues": [],
                                                }
                                            },
                                        }
                                    ]
                                },
                            }
                        ],
                    }
                ]
            ),
            [],
        )

        # `process_impedance_data` malformed items + string `_source_files` +
        # empty SessionDate
        raw_imp: list[Any] = [
            "not_a_dict",
            {
                "SessionDate": "",
                "_source_files": "single_visit.json",
                "ImpedanceStatus": "OK",
                "Hemisphere": [
                    "not_a_hemi_dict",
                    {
                        "Hemisphere": "Left",
                        "SessionImpedance": "not_a_dict",
                    },
                    {
                        "Hemisphere": "Left",
                        "SessionImpedance": {
                            "Monopolar": "not_a_list",
                            "Bipolar": [
                                "not_an_imp_dict",
                                {
                                    "Electrode1": "0",
                                    "Electrode2": "1",
                                    "ResultValue": "non_numeric",
                                },
                            ],
                        },
                    },
                    {
                        "Hemisphere": "Left",
                        "SessionImpedance": {
                            "Monopolar": [
                                {
                                    "Electrode1": "Case",
                                    "Electrode2": "0",
                                    "ResultValue": "non_numeric",
                                },
                                {
                                    "Electrode1": "Case",
                                    "Electrode2": "1",
                                    "ResultValue": 950,
                                },
                            ],
                        },
                    },
                ],
            },
        ]
        imp_res = DeviceLeadProcessor.process_impedance_data(raw_imp)
        self.assertEqual(len(imp_res["visits"]), 1)
        self.assertIn("(single_visit.json)", imp_res["visits"][0]["label"])

        # `filter_group_history` with empty DataFrame (`688->689`)
        self.assertEqual(
            DeviceLeadProcessor.filter_group_history(
                [{"Group": "A"}], pd.DataFrame()
            ),
            [],
        )

        # `compute_longitudinal_session_delta` edge cases:
        # 1) `Monopolar` not a dict + `raw_json=None` (`783->836`, `837->958`)
        d1 = DeviceLeadProcessor.compute_longitudinal_session_delta(
            raw_json=None, impedance_data={"Monopolar": "invalid"}
        )
        self.assertEqual(d1["impedance_deltas"], [])

        # 2) Multi-visit with `z_now=None` (`807->800`), `z_prev=None`
        # (`814->800`),
        #    and `Groups` not a dict (`839->958`)
        d2 = DeviceLeadProcessor.compute_longitudinal_session_delta(
            raw_json={"Groups": "not_a_dict"},
            impedance_data={
                "Monopolar": {
                    "Left": {
                        "2025-01-01": {"0": 1000.0},
                        "2025-02-01": {"0": None, "1": 1200.0},
                    }
                }
            },
        )
        self.assertEqual(d2["impedance_deltas"], [])

        # 3) `_extract_active_grp_hemi` with `LeftHemisphere=None`, non-dict
        # `SensingChannel`,
        # and unknown `HemisphereLocation` (`871->868`, `890->891`, `898->889`)
        d3 = DeviceLeadProcessor.compute_longitudinal_session_delta(
            raw_json={
                "Groups": {
                    "Initial": [
                        {
                            "Active": True,
                            "GroupId": "A",
                            "ProgramSettings": {
                                "LeftHemisphere": None,
                                "SensingChannel": [
                                    "bad_sc",
                                    {"HemisphereLocation": "CenterUnknown"},
                                ],
                            },
                        }
                    ],
                    "Final": [],
                }
            }
        )
        self.assertEqual(d3["therapy_deltas"], {})

    def test_emr_note_summary_error_and_residency_branches(self) -> None:
        rng = np.random.default_rng(707)
        sig = (
            3.0 * np.sin(2.0 * np.pi * 20.0 * (np.arange(1000) / 250.0))
            + 0.3 * rng.standard_normal(1000)
        ).tolist()

        class _StubModel:
            """Minimal patient/session data model stub for EMR branches."""

            def __init__(self, survey_mode: str = "valid") -> None:
                self._json_data: dict[str, Any] = {}
                self._patient_info = {"First Name": "Demo", "Last Name": "Pt"}
                self._device_info = {"Neurostimulator": "Percept PC"}
                self._lead_config_info = {
                    "Left": ""
                }  # non-empty dict, empty value!
                self._akku_info = {"Battery Percentage": "92%"}
                self._survey_mode = survey_mode

            def get_data(self, name: str) -> Any:
                if name == "Impedance":
                    raise KeyError("No impedance block")
                if name == "BrainSense Survey":
                    if self._survey_mode == "valid":
                        return [
                            {
                                "key": "srv",
                                "0-1-Left": {
                                    "TimeDomainData": sig,
                                    "SampleRateInHz": 250.0,
                                },
                            }
                        ]
                    return []
                return []

        # 1) `model.get_data("Impedance")` raising KeyError + `lead_parts` empty
        # +
        #    live `BrainSense Survey` MCR ranking + malformed `ui_state` row +
        #    `mixed_cdbs_adbs` and `open_loop` residency tags!
        fake_residency = {
            "hemispheres": {
                "Left": {
                    "operating_regime": "mixed_cdbs_adbs",
                    "upper_threshold": 200.0,
                    "lower_threshold": 100.0,
                    "threshold_source": "Firmware",
                    "daytime_awake": {
                        "pct_above": 25.0,
                        "pct_between": 50.0,
                        "pct_below": 25.0,
                    },
                },
                "Right": {
                    "operating_regime": "open_loop",
                    "is_simulated": True,
                    "upper_threshold": 200.0,
                    "lower_threshold": 100.0,
                    "threshold_source": "Simulated",
                    "daytime_awake": {
                        "pct_above": 10.0,
                        "pct_between": 80.0,
                        "pct_below": 10.0,
                    },
                },
            }
        }
        with patch.object(
            DataProcessor,
            "compute_threshold_zone_residency",
            return_value=fake_residency,
        ):
            note_res = DataProcessor.generate_clinical_emr_note_summary(
                model=_StubModel("valid"),
                export_context={
                    "precomputed_plot_data": {
                        "LFP Timeline": {"lfp_log_plot_data": [{"x": 1}]}
                    }
                },
                ui_state={
                    "mcr_tw_table_Left": [
                        "not_a_dict",
                        {"Contact": "1A", "Effect_mA": 1.2, "SE_mA": 3.4},
                    ]
                },
            )
        self.assertIn(
            "[Mixed cDBS / aDBS Projection]", note_res["emr_plain_text"]
        )
        self.assertIn("[Projected / Simulated]", note_res["emr_plain_text"])
        self.assertIn("Bedside Therapeutic Window", note_res["emr_plain_text"])

        # 2) `prepare_monopolar_review_ranking` raising RuntimeError
        # (`1151-1158`) +
        # empty survey modality list (`1143->1136`) + empty residency
        # `hemispheres` (`1249->1278`)
        with (
            patch.object(
                DataProcessor,
                "prepare_monopolar_review_ranking",
                side_effect=RuntimeError("MCR solver failure"),
            ),
            patch.object(
                DataProcessor,
                "compute_threshold_zone_residency",
                return_value={"hemispheres": {}},
            ),
        ):
            note_err = DataProcessor.generate_clinical_emr_note_summary(
                model=_StubModel("valid"),
                export_context={
                    "precomputed_plot_data": {
                        "LFP Timeline": {"lfp_log_plot_data": [{"x": 1}]}
                    }
                },
            )
        self.assertIn(
            "No multi-channel BrainSense Survey", note_err["emr_plain_text"]
        )

        empty_model = _StubModel("empty")
        empty_model._lead_config_info = {}  # `1033->1039` false branch
        note_empty_srv = DataProcessor.generate_clinical_emr_note_summary(
            model=empty_model,
            export_context={},
        )
        self.assertIn(
            "No multi-channel BrainSense Survey",
            note_empty_srv["emr_plain_text"],
        )


class TestFooofAnalyzerBranchSaturation(unittest.TestCase):
    """Saturate statement and branch paths in `dsp/fooof_analyzer.py`."""

    def test_lm_single_and_batch_singular_and_damping_limits(self) -> None:
        # 1) `abs(det) < 1e-18` (`131->132` in `_fit_gaussian_lm`, `274->275` in
        # `_fit_gaussian_lm_batch`):
        #    At `u = sqrt(46) ≈ 6.7823`, `e = exp(-23) ≈ 1e-10`. With `y = 1e6`,
        # `b0 = e * y ≈ 1e-4 >= 1e-6` while `a00, a11, a22 <= 1e-18` so `det ≈
        # (1e-9)^3 = 1e-27 < 1e-18`!
        f_sing = np.array([10.0 + np.sqrt(46.0)], dtype=np.float64)
        y_sing = np.array([1e6], dtype=np.float64)
        p_out = fooof_analyzer._fit_gaussian_lm(
            f_sing,
            y_sing,
            p0=[1.0, 10.0, 2.0],
            bounds=([0.01, 5.0, 0.5], [100.0, 30.0, 12.0]),
        )
        self.assertEqual(len(p_out), 3)

        pb_out = fooof_analyzer._fit_gaussian_lm_batch(
            f_sing,
            y_sing.reshape(1, 1),
            np.array([1.0]),
            np.array([10.0]),
            np.array([2.0]),
            np.array([0.01]),
            np.array([100.0]),
            np.array([5.0]),
            np.array([30.0]),
            0.5,
            12.0,
            np.array([True]),
        )
        self.assertEqual(pb_out[0].shape, (1,))

        # 2) `active_mask` all False in `_fit_gaussian_lm_batch` (`205->206`)
        pb_inactive = fooof_analyzer._fit_gaussian_lm_batch(
            np.linspace(1.0, 10.0, 8),
            np.zeros((2, 8)),
            np.ones(2),
            np.full(2, 5.0),
            np.full(2, 2.0),
            np.full(2, 0.1),
            np.full(2, 5.0),
            np.full(2, 1.0),
            np.full(2, 10.0),
            0.5,
            8.0,
            np.array([False, False]),
        )
        self.assertEqual(pb_inactive[0].shape, (2,))

        # 3) Consecutive rejected steps driving `lam > 1e5`:
        #    - `163->164` in `_fit_gaussian_lm`
        # - `324` + next-iteration `233->234` (`if not np.any(active): break`)
        # in `_fit_gaussian_lm_batch`
        # Distant outlier `y[1] = -1e30` at `f=100` dominates IEEE-754 float64
        # `cost == 1e60`
        # while `f=10` drives `b0 ≈ +1e6` (`step_max >= 1e-6`), so `cost_n <
        # cost` is False on every step.
        f_adv = np.array([10.0, 100.0], dtype=np.float64)
        y_adv = np.array([1e6, -1e30], dtype=np.float64)
        fooof_analyzer._fit_gaussian_lm(
            f_adv,
            y_adv,
            p0=[1.0, 10.0, 2.0],
            bounds=([0.5, 9.0, 2.0], [1e7, 20.0, 12.0]),
            max_iter=25,
        )
        fooof_analyzer._fit_gaussian_lm_batch(
            f_adv,
            y_adv.reshape(1, -1),
            np.array([1.0]),
            np.array([10.0]),
            np.array([2.0]),
            np.array([0.5]),
            np.array([1e7]),
            np.array([9.0]),
            np.array([20.0]),
            2.0,
            12.0,
            np.array([True]),
            max_iter=25,
        )

    def test_sliding_fooof_batch_and_eval_subset_branches(self) -> None:
        # 1) `ignore_line_hz=50.0` where coarse grid has 0 points in `[48, 52]`
        # (`369->365`),
        # and `n_freq = 10` (`< 12` -> `385->399`) + `proximity_threshold=0.0`
        # (`480->488`)
        f_10 = np.array(
            [2.0, 6.0, 10.0, 14.0, 18.0, 24.0, 30.0, 38.0, 44.0, 56.0],
            dtype=np.float64,
        )
        p_10 = 10.0 ** (-1.5 * np.log10(f_10)) + np.where(
            f_10 == 14.0, 5.0, 0.0
        )
        exp_v, flat_m, pks_b = fooof_analyzer._fit_sliding_fooof_batch(
            f_10,
            p_10.reshape(1, -1),
            f_range=(2.0, 60.0),
            max_n_peaks=3,
            min_peak_height=0.05,
            peak_width_limits=(1.0, 10.0),
            proximity_threshold=0.0,
            opt_model="default",
            ignore_line_hz=50.0,
        )
        self.assertEqual(exp_v.shape, (1,))
        self.assertEqual(flat_m.shape, (1, 10))
        self.assertEqual(len(pks_b), 1)

        # 2) `n_freq >= 12` with <3 points `<= low_limit` (`388->399`)
        f_high_dense = np.concatenate([[2.0], np.linspace(15.0, 35.0, 14)])
        p_high_dense = (10.0 ** (-1.2 * np.log10(f_high_dense))).reshape(1, -1)
        fooof_analyzer._fit_sliding_fooof_batch(
            f_high_dense,
            p_high_dense,
            f_range=(2.0, 35.0),
            max_n_peaks=2,
            min_peak_height=0.1,
            peak_width_limits=(1.5, 8.0),
            proximity_threshold=2.0,
            opt_model="bic",
            ignore_line_hz=None,
        )

        # 3) `n_freq < 10` branch at line 405 (`405->415`) via first `np.sum`
        # guard override
        f_8 = np.linspace(2.0, 16.0, 8)
        p_8 = (10.0 ** (-1.2 * np.log10(f_8))).reshape(1, -1)
        orig_sum = np.sum
        sum_calls = {"n": 0}

        def _first_sum_12(*args: Any, **kwargs: Any) -> Any:
            sum_calls["n"] += 1
            if sum_calls["n"] == 1:
                return 12
            return orig_sum(*args, **kwargs)

        with patch.object(fooof_analyzer.np, "sum", side_effect=_first_sum_12):
            fooof_analyzer._fit_sliding_fooof_batch(
                f_8,
                p_8,
                f_range=(2.0, 16.0),
                max_n_peaks=2,
                min_peak_height=0.1,
                peak_width_limits=(1.5, 8.0),
                proximity_threshold=2.0,
                opt_model="default",
                ignore_line_hz=None,
            )

        # 4) `ok_k` all False (`467->432`) when `_fit_gaussian_lm_batch` returns
        # `amp_f < min_h`
        f_std = np.linspace(2.0, 40.0, 40)
        p_bump = 10.0 ** (
            -1.5 * np.log10(f_std)
            + 0.5 * np.exp(-0.5 * ((f_std - 20.0) / 2.0) ** 2)
        )
        with patch.object(
            fooof_analyzer,
            "_fit_gaussian_lm_batch",
            return_value=(np.array([0.01]), np.array([20.0]), np.array([3.0])),
        ):
            fooof_analyzer._fit_sliding_fooof_batch(
                f_std,
                p_bump.reshape(1, -1),
                f_range=(2.0, 40.0),
                max_n_peaks=2,
                min_peak_height=0.10,
                peak_width_limits=(1.5, 10.0),
                proximity_threshold=2.0,
                opt_model="default",
                ignore_line_hz=None,
            )

        # 5) `_eval_k_subset_batch`:
        # - `sub_has[:, j_i]` all False (`561->559` and `583->584`) when
        # `comp_ord` leaves a False column
        orig_argsort = np.argsort

        def _rev_stable_argsort(
            a: np.ndarray, *args: Any, **kwargs: Any
        ) -> np.ndarray:
            res = orig_argsort(a, *args, **kwargs)
            if kwargs.get("kind") == "stable":
                return res[:, ::-1]
            return res

        with patch.object(
            fooof_analyzer.np, "argsort", side_effect=_rev_stable_argsort
        ):
            fooof_analyzer._fit_sliding_fooof_batch(
                f_std,
                p_bump.reshape(1, -1),
                f_range=(2.0, 40.0),
                max_n_peaks=3,
                min_peak_height=0.10,
                peak_width_limits=(1.5, 10.0),
                proximity_threshold=2.0,
                opt_model="default",
                ignore_line_hz=None,
            )

        # - `act_j` all False (`593->594`): initial peak shifted into
        # stopband/gap so `loc_m` empty
        f_gap = np.concatenate(
            [np.linspace(2.0, 16.0, 15), np.linspace(24.0, 40.0, 17)]
        )
        p_gap = 10.0 ** (
            -1.5 * np.log10(f_gap) + np.where(np.isclose(f_gap, 16.0), 0.4, 0.0)
        )
        with patch.object(
            fooof_analyzer,
            "_fit_gaussian_lm_batch",
            return_value=(np.array([0.4]), np.array([20.0]), np.array([1.5])),
        ):
            fooof_analyzer._fit_sliding_fooof_batch(
                f_gap,
                p_gap.reshape(1, -1),
                f_range=(2.0, 40.0),
                max_n_peaks=1,
                min_peak_height=0.10,
                peak_width_limits=(1.5, 8.0),
                proximity_threshold=2.0,
                opt_model="default",
                ignore_line_hz=None,
            )

        # - `valid_j` all False (`632->581`): call 1 succeeds, call 2 (inside
        # `_eval_k_subset_batch`) returns tiny `amp_r`
        lm_batch_calls = {"n": 0}

        def _second_call_tiny(
            *_args: Any, **_kwargs: Any
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            lm_batch_calls["n"] += 1
            if lm_batch_calls["n"] == 1:
                return np.array([0.4]), np.array([20.0]), np.array([3.0])
            return np.array([0.01]), np.array([20.0]), np.array([3.0])

        with patch.object(
            fooof_analyzer,
            "_fit_gaussian_lm_batch",
            side_effect=_second_call_tiny,
        ):
            fooof_analyzer._fit_sliding_fooof_batch(
                f_std,
                p_bump.reshape(1, -1),
                f_range=(2.0, 40.0),
                max_n_peaks=1,
                min_peak_height=0.10,
                peak_width_limits=(1.5, 10.0),
                proximity_threshold=2.0,
                opt_model="default",
                ignore_line_hz=None,
            )

        # - `ok_f` all False (`685->670`): after `s_pol` polish, `ap_pol` shifts
        # UP so `flat_final < 0.60*min_h`
        orig_linreg = fooof_analyzer._batch_masked_linreg
        linreg_calls = {"n": 0}

        def _high_polish_linreg(
            x_1d: np.ndarray, y_2d: np.ndarray, mask_2d: np.ndarray
        ) -> tuple[np.ndarray, np.ndarray]:
            linreg_calls["n"] += 1
            s, b = orig_linreg(x_1d, y_2d, mask_2d)
            if linreg_calls["n"] >= 4:
                return s, b + 10.0
            return s, b

        with patch.object(
            fooof_analyzer,
            "_batch_masked_linreg",
            side_effect=_high_polish_linreg,
        ):
            fooof_analyzer._fit_sliding_fooof_batch(
                f_std,
                p_bump.reshape(1, -1),
                f_range=(2.0, 40.0),
                max_n_peaks=1,
                min_peak_height=0.10,
                peak_width_limits=(1.5, 10.0),
                proximity_threshold=2.0,
                opt_model="default",
                ignore_line_hz=None,
            )

    def test_single_spectrum_fooof_aperiodic_and_passband_edges(self) -> None:
        self.assertAlmostEqual(
            float(fooof_analyzer.gaussian(np.array([22.0]), 1.0, 20.0, 4.0)[0]),
            float(np.exp(-0.5)),
            places=12,
        )
        # `_detect_passband_mask` edge cases:
        # 1) `< 12` points (`771->772`)
        m_short = fooof_analyzer._detect_passband_mask(
            np.linspace(1.0, 10.0, 8), np.zeros(8)
        )
        self.assertTrue(np.all(m_short))

        # 2) `>= 12` points with `< 3` points `<= low_limit` (`775->787`)
        f_hi = np.concatenate([[2.0], np.linspace(15.0, 35.0, 14)])
        m_hi = fooof_analyzer._detect_passband_mask(f_hi, np.zeros(15))
        self.assertTrue(np.all(m_hi))

        # 3) Roll-off near upper end so `np.sum(cand_mask) < 8` (`785->787`)
        f_12 = np.array(
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0]
        )
        lp_late_roll = np.array(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 1.8, 1.5, 1.3, 1.1, 1.0]
        )
        m_late = fooof_analyzer._detect_passband_mask(f_12, lp_late_roll)
        self.assertTrue(np.all(m_late))

        # `_fit_aperiodic_curve`:
        # - `passband_mask=None` (`808->813..815`)
        # - `robust_floor=True` with NaN so `np.sum(floor_mask) < 6`
        # (`821->826`)
        # - `aperiodic_mode="knee"` where `curve_fit` raises RuntimeError
        # (`853-854`)
        f_ap = np.linspace(2.0, 30.0, 15)
        lp_nan = -1.5 * np.log10(f_ap)
        lp_nan_with_nan = lp_nan.copy()
        lp_nan_with_nan[0] = np.nan
        ap_c, _, _, _, _ = fooof_analyzer._fit_aperiodic_curve(
            f_ap,
            lp_nan_with_nan,
            aperiodic_mode="fixed",
            passband_mask=None,
            robust_floor=True,
        )
        self.assertEqual(ap_c.shape, f_ap.shape)

        with patch.object(
            fooof_analyzer,
            "curve_fit",
            side_effect=RuntimeError("Knee curve_fit failed to converge"),
        ):
            ap_k, _, _, _, _ = fooof_analyzer._fit_aperiodic_curve(
                f_ap,
                -1.5 * np.log10(f_ap),
                aperiodic_mode="knee",
                passband_mask=None,
            )
            self.assertEqual(ap_k.shape, f_ap.shape)

        # `fit_fooof`:
        # - `< 10` points (`920->921`)
        res_short = fooof_analyzer.fit_fooof(
            np.linspace(1.0, 8.0, 8), np.ones(8), f_range=(1.0, 8.0)
        )
        self.assertFalse(res_short["success"])

        # - `ignore_line_hz=50.0` with no grid points in `[48, 52]`
        # (`946->942`),
        #   `proximity_threshold=0.0` (`1015->1022` and `1126->1133`)
        f_14 = np.concatenate(
            [np.linspace(2.0, 16.0, 7), np.linspace(24.0, 44.0, 7)]
        )
        p_14 = 10.0 ** (
            -1.5 * np.log10(f_14)
            + 0.6 * np.exp(-0.5 * ((f_14 - 12.0) / 1.5) ** 2)
        )
        res_noprox = fooof_analyzer.fit_fooof(
            f_14,
            p_14,
            f_range=(2.0, 58.0),
            proximity_threshold=0.0,
            ignore_line_hz=50.0,
            opt_model="default",
        )
        self.assertTrue(res_noprox["success"])

        # - `_fit_gaussian_lm` raising RuntimeError in initial loop (`994-995`)
        f_std = np.linspace(2.0, 40.0, 40)
        p_bump = 10.0 ** (
            -1.5 * np.log10(f_std)
            + 0.5 * np.exp(-0.5 * ((f_std - 20.0) / 2.0) ** 2)
        )
        with patch.object(
            fooof_analyzer,
            "_fit_gaussian_lm",
            side_effect=RuntimeError("LM initial failure"),
        ):
            res_lm_err = fooof_analyzer.fit_fooof(f_std, p_bump)
            self.assertTrue(res_lm_err["success"])

        # - `fit_fooof._eval_subset`:
        # (a) `loc_mask` empty (`1063->1064`) when initial peak `cf` lands in
        # frequency gap
        with patch.object(
            fooof_analyzer,
            "_fit_gaussian_lm",
            return_value=(0.5, 20.0, 1.5),
        ):
            fooof_analyzer.fit_fooof(
                f_14,
                p_14,
                f_range=(2.0, 38.0),
                max_n_peaks=1,
                opt_model="default",
            )

        # (b) `loc_max < min_h * 0.75` (`1067->1068`) when
        # `_fit_aperiodic_curve` raises `ap_sub`
        orig_ap = fooof_analyzer._fit_aperiodic_curve
        ap_calls = {"n": 0}

        def _boost_second_ap(*args: Any, **kwargs: Any) -> Any:
            ap_calls["n"] += 1
            ap, off, exp, kn, kf = orig_ap(*args, **kwargs)
            if ap_calls["n"] == 3:
                return ap + 5.0, off + 5.0, exp, kn, kf
            return ap, off, exp, kn, kf

        with patch.object(
            fooof_analyzer, "_fit_aperiodic_curve", side_effect=_boost_second_ap
        ):
            res_drop = fooof_analyzer.fit_fooof(
                f_std, p_bump, max_n_peaks=1, opt_model="default"
            )
            self.assertEqual(res_drop["peaks"], [])

        # (c) `_fit_gaussian_lm` raising ValueError on second call (`1092-1098`)
        # +
        # polished `ap_sub` shifted up on 3rd `_fit_aperiodic_curve` call
        # (`1158->1153`)
        lm_calls = {"n": 0}
        orig_lm = fooof_analyzer._fit_gaussian_lm

        def _fail_second_lm(*args: Any, **kwargs: Any) -> Any:
            lm_calls["n"] += 1
            if lm_calls["n"] >= 2:
                raise ValueError("Refit LM error")
            return orig_lm(*args, **kwargs)

        ap_calls_3 = {"n": 0}

        def _boost_third_ap(*args: Any, **kwargs: Any) -> Any:
            ap_calls_3["n"] += 1
            ap, off, exp, kn, kf = orig_ap(*args, **kwargs)
            if ap_calls_3["n"] >= 3:
                return ap + 5.0, off + 5.0, exp, kn, kf
            return ap, off, exp, kn, kf

        with (
            patch.object(
                fooof_analyzer, "_fit_gaussian_lm", side_effect=_fail_second_lm
            ),
            patch.object(
                fooof_analyzer,
                "_fit_aperiodic_curve",
                side_effect=_boost_third_ap,
            ),
        ):
            fooof_analyzer.fit_fooof(
                f_std,
                p_bump,
                max_n_peaks=1,
                opt_model="default",
                compute_null_bic=False,
            )

    def test_welch_canonical_peak_and_quantify_bursts_trends_edges(
        self,
    ) -> None:
        rng = np.random.default_rng(808)

        # `compute_robust_welch_psd` with < 16 samples (`1298->1299`)
        fw_e, pw_e = fooof_analyzer.compute_robust_welch_psd(
            np.ones(8), fs=250.0
        )
        self.assertEqual(fw_e.size, 0)
        self.assertEqual(pw_e.size, 0)

        # `extract_canonical_beta_peak` with no peaks & out-of-range `b_mask`
        # (`1403->1411, 1416, 1417`)
        pk_fb1 = fooof_analyzer.extract_canonical_beta_peak(
            {"peaks": [], "freqs": [1.0, 2.0], "flattened": [0.1, 0.2]},
            beta_range=(13.0, 30.0),
        )
        self.assertEqual(pk_fb1["cf"], 20.0)
        pk_fb2 = fooof_analyzer.extract_canonical_beta_peak(
            {"peaks": [], "freqs": [1.0, 2.0], "flattened": [0.1, 0.2]},
            beta_range=(60.0, 90.0),
        )
        self.assertEqual(pk_fb2["cf"], 75.0)

        # `quantify_beta_bursts_and_trends`:
        # 1) `target_band` alias + `fs=4.0` (`w_freqs.size = 9 < 10` ->
        # `1527->1528` & `1571->1572`)
        r_short_psd = fooof_analyzer.quantify_beta_bursts_and_trends(
            rng.standard_normal(32), fs=4.0, target_band=(8.0, 12.0)
        )
        self.assertFalse(r_short_psd["success"])

        # 2) Non-finite `sosfiltfilt` fallback (`1631->1632`) + `n_samples <
        # win_len` (`1800->1988`)
        #    (`n_samples=50 >= 32` at `fs=100.0` -> `win_len = 150 > 50`!)
        with patch.object(
            scipy.signal,
            "sosfiltfilt",
            return_value=np.full(50, np.nan),
        ):
            r_nan_filt = fooof_analyzer.quantify_beta_bursts_and_trends(
                rng.standard_normal(50), fs=100.0, window_sec=4.0
            )
            self.assertTrue(r_nan_filt["success"])
            self.assertEqual(r_nan_filt["trend_t"], [])

        # 3) `smooth_len == 1` (`1637->1641` at `fs=9.0` -> `round(0.10 * 9.0) =
        # 1`) +
        # `threshold_val <= 1e-12` on sparse impulse (`1656->1657,1658`: 90%
        # zeros, 10% oscillation)
        sig_sparse = np.zeros(90, dtype=float)
        t_tail = np.arange(10, dtype=float) / 9.0
        sig_sparse[-10:] = 2.0 * np.sin(2.0 * np.pi * 2.5 * t_tail)
        # Note `sig = sig - np.mean(sig)`: make tail zero-mean so the first 80
        # samples stay 0.0!
        sig_sparse[-10:] -= np.mean(sig_sparse[-10:])
        # Ensure `hilbert` envelope is 0 on the quiet 80% via patched `hilbert`
        # returning sparse envelope
        sparse_analytic = np.zeros(90, dtype=complex)
        sparse_analytic[-8:] = 1.0 + 0.0j
        with patch.object(
            scipy.signal, "hilbert", return_value=sparse_analytic
        ):
            r_sparse = fooof_analyzer.quantify_beta_bursts_and_trends(
                sig_sparse,
                fs=9.0,
                beta_range=(1.5, 3.5),
                percentile_threshold=70.0,
            )
            self.assertTrue(r_sparse["success"])
            self.assertEqual(r_sparse["threshold_val"], 0.0)

        # 4) Stage 3 Welch returning `f_seg.size < 10` (`1833->1988`)
        sig_norm = rng.standard_normal(600)
        orig_welch = scipy.signal.welch

        def _stage3_short_welch(
            x_in: np.ndarray, *args: Any, **kwargs: Any
        ) -> tuple[np.ndarray, np.ndarray]:
            if np.asarray(x_in).ndim == 2:
                return np.linspace(0.0, 4.0, 8), np.ones(
                    (np.asarray(x_in).shape[0], 8)
                )
            return orig_welch(x_in, *args, **kwargs)

        with patch.object(
            scipy.signal, "welch", side_effect=_stage3_short_welch
        ):
            r_fseg_short = fooof_analyzer.quantify_beta_bursts_and_trends(
                sig_norm, fs=100.0, window_sec=2.0, step_sec=1.0
            )
            self.assertTrue(r_fseg_short["success"])
            self.assertEqual(r_fseg_short["trend_t"], [])

        # 5) Coarse Stage 3 `f_seg` skipping `b_mask` (`1835->1841`) &
        # `fb_mask_b` (`1901->1908..1913`),
        #    for both default `(13, 30)` and custom `(15, 25)`!
        f_skip_beta = np.array(
            [
                0.0,
                2.0,
                4.0,
                6.0,
                8.0,
                10.0,
                12.0,
                31.0,
                34.0,
                37.0,
                40.0,
                43.0,
                46.0,
            ]
        )

        def _fake_coarse_welch(
            wins_c: np.ndarray, *args: Any, **kwargs: Any
        ) -> tuple[np.ndarray, np.ndarray]:
            if np.asarray(wins_c).ndim == 2:
                n_w = np.asarray(wins_c).shape[0]
                return f_skip_beta, np.ones((n_w, f_skip_beta.size))
            return orig_welch(wins_c, *args, **kwargs)

        with patch.object(
            scipy.signal, "welch", side_effect=_fake_coarse_welch
        ):
            r_skip_def = fooof_analyzer.quantify_beta_bursts_and_trends(
                sig_norm,
                fs=100.0,
                beta_range=(13.0, 30.0),
                window_sec=2.0,
                step_sec=1.0,
            )
            self.assertEqual(r_skip_def["trend_band_db"][0], -120.0)
            self.assertEqual(r_skip_def["trend_cf"][0], 20.0)

            r_skip_custom = fooof_analyzer.quantify_beta_bursts_and_trends(
                sig_norm,
                fs=100.0,
                beta_range=(15.0, 25.0),
                window_sec=2.0,
                step_sec=1.0,
            )
            self.assertEqual(r_skip_custom["trend_cf"][0], 20.0)

        # 6) `aperiodic_mode="knee"` with `manual_cf=20.0`
        # (`lock_to_target=True`) and `in_band=[]` (`1954->1959`):
        #    - normal `f_seg` (`np.any(c_mask)` True -> `1966->1967..1969`)
        #    - coarse `f_skip_beta` (`np.any(c_mask)` False -> `1966->1971`)
        flat_white = np.sin(2.0 * np.pi * 8.0 * (np.arange(600) / 100.0))
        r_knee_norm = fooof_analyzer.quantify_beta_bursts_and_trends(
            flat_white,
            fs=100.0,
            aperiodic_mode="knee",
            manual_cf=22.0,
            min_peak_height=0.50,
            window_sec=2.0,
            step_sec=2.0,
        )
        self.assertTrue(r_knee_norm["success"])

        with patch.object(
            scipy.signal, "welch", side_effect=_fake_coarse_welch
        ):
            r_knee_skip = fooof_analyzer.quantify_beta_bursts_and_trends(
                flat_white,
                fs=100.0,
                aperiodic_mode="knee",
                manual_cf=22.0,
                min_peak_height=0.50,
                window_sec=2.0,
                step_sec=2.0,
            )
            self.assertEqual(r_knee_skip["trend_cf"][0], 22.0)


class TestPatsBranchSaturation(unittest.TestCase):
    """Saturate remaining statement and branch paths in `dsp/pats.py`."""

    @staticmethod
    def _make_synthetic_ecg_lfp(
        fs: float = 250.0,
        duration_s: float = 12.0,
        rr_s: float = 0.80,
        seed: int = 12,
    ) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        n_samp = int(round(fs * duration_s))
        t = np.arange(n_samp, dtype=float) / fs
        sig = 0.3 * np.sin(2.0 * np.pi * 20.0 * t) + 0.1 * rng.standard_normal(
            n_samp
        )
        beat_locs = np.arange(
            int(0.4 * fs), n_samp - int(0.4 * fs), int(round(rr_s * fs))
        )
        for r_idx in beat_locs:
            w = np.arange(-12, 13)
            idx = r_idx + w
            idx = idx[(idx >= 0) & (idx < n_samp)]
            sig[idx] += 8.0 * np.exp(-0.5 * ((idx - r_idx) / 2.5) ** 2)
        return sig, beat_locs

    def test_detrend_pan_tompkins_and_template_refinement_edges(self) -> None:
        rng = np.random.default_rng(909)
        # `_detrend_for_qrs`: odd `med_win` (`96->98`: `fs=10, fp1=2 ->
        # med_win=5`) +
        # `med_win < 3` fallback (`99->100`)
        d_odd = pats._detrend_for_qrs(np.ones(20), fs=10.0, fp1=2.0)
        self.assertEqual(d_odd.shape, (20,))

        with patch.object(builtins, "min", return_value=1):
            d_tiny = pats._detrend_for_qrs(
                np.array([1.0, 2.0, 3.0]), fs=250.0, fp1=5.0
            )
            np.testing.assert_allclose(d_tiny, np.array([-1.0, 0.0, 1.0]))

        # `detect_r_peaks_pan_tompkins`:
        # 1) Short signal `< fs` (`191->192`)
        self.assertEqual(
            pats.detect_r_peaks_pan_tompkins(np.zeros(20), fs=250.0).size, 0
        )

        sig_noise = rng.standard_normal(800)
        prep_base = pats._prepare_qrs_detection_signals(sig_noise, 250.0)

        # 2) `refine=False, polarity=None` with pre-populated `_polarity_flag`
        # (`210->221`)
        prep_with_flag = dict(prep_base, _polarity_flag=True)
        pats.detect_r_peaks_pan_tompkins(
            sig_noise, 250.0, refine=False, polarity=None, _prep=prep_with_flag
        )

        # 3) `refine=False, polarity=None` with immutable mapping
        # (`isinstance(prep, dict)` False: `219->221` & `618->623`)
        ro_prep = types.MappingProxyType(dict(prep_base))
        pats.detect_r_peaks_pan_tompkins(
            sig_noise,
            250.0,
            refine=False,
            polarity=None,
            _prep=ro_prep,  # type: ignore[arg-type]
        )

        # 4) `refine=False, polarity=1` (`242->271` & `271->272`)
        pats.detect_r_peaks_pan_tompkins(
            sig_noise, 250.0, refine=False, polarity=1
        )

        # 5) `refine=True, polarity=None` on flat zeros (`best_score <= 0.0` ->
        # `279->280..289` and `288->290`)
        zero_sig = np.zeros(800)
        pats.detect_r_peaks_pan_tompkins(
            zero_sig, 250.0, refine=True, polarity=None
        )
        ro_zero_prep = types.MappingProxyType(
            pats._prepare_qrs_detection_signals(zero_sig, 250.0)
        )
        pats.detect_r_peaks_pan_tompkins(
            zero_sig,
            250.0,
            refine=True,
            polarity=None,
            _prep=ro_zero_prep,  # type: ignore[arg-type]
        )

        # `refine_r_peaks_with_template` edge cases:
        sig_ecg, beat_locs = self._make_synthetic_ecg_lfp(
            fs=250.0, duration_s=8.0
        )
        # (a) `< 4` in-bounds beats (`382->383`)
        pk_oob = np.array([0, 1, 2, 200, 399])
        r_a, s_a = pats.refine_r_peaks_with_template(
            sig_ecg[:400], 250.0, pk_oob, 1.0
        )
        self.assertEqual(s_a, 0.0)
        self.assertEqual(r_a.size, 5)

        # (b) Flat zero data (`tn < 1e-9` -> `388->389`)
        _, s_b = pats.refine_r_peaks_with_template(
            np.zeros(1000), 250.0, np.array([100, 250, 400, 550, 700]), 1.0
        )
        self.assertEqual(s_b, 0.0)

        # (c) `coherence < min_template_coherence=1.01` (`401->402`)
        _, s_c = pats.refine_r_peaks_with_template(
            sig_ecg, 250.0, beat_locs, 1.0, min_template_coherence=1.01
        )
        self.assertEqual(s_c, 0.0)

        # (d) `rr_phys.size < 3` via `refractory_sec=2.5` (`min_rr > 1.8*fs` ->
        # `406->407`)
        _, s_d = pats.refine_r_peaks_with_template(
            sig_ecg, 250.0, beat_locs, 1.0, refractory_sec=2.5
        )
        self.assertEqual(s_d, 0.0)

        # (e) `cand.size < 4` via huge `v_thresh` in `_prep` (`432->433`)
        prep_hi_thr = pats._prepare_qrs_detection_signals(sig_ecg, 250.0)
        prep_hi_thr["v_thresh"] = np.full_like(prep_hi_thr["v"], 1e18)
        _, s_e = pats.refine_r_peaks_with_template(
            sig_ecg, 250.0, beat_locs, 1.0, _prep=prep_hi_thr
        )
        self.assertEqual(s_e, 0.0)

        # (f) Searchback `hi <= lo` (`448->443`) AND single-spike snap collapse
        # (`474->483`, `485->486`):
        fs_m = 400.0
        n_m = 200
        h_m = max(3, int(round(0.09 * fs_m)))  # 36
        raw_m = np.zeros(n_m)
        raw_m[100] = 500.0
        x0_m = np.zeros(n_m)
        x0_m[100] = 500.0
        x_qrs_m = np.zeros(n_m)
        for idx_p in (92, 94, 96, 98, 100, 102, 104):
            x_qrs_m[idx_p] = 10.0
        l_win_m = 2 * h_m + 1
        c1 = np.concatenate([[0.0], np.cumsum(x_qrs_m)])
        c2 = np.concatenate([[0.0], np.cumsum(x_qrs_m * x_qrs_m)])
        local_ssq_m = np.maximum(
            (c2[l_win_m:] - c2[:-l_win_m])
            - (c1[l_win_m:] - c1[:-l_win_m]) ** 2 / l_win_m,
            0.0,
        )
        prep_collapse: dict[str, Any] = {
            "raw": raw_m,
            "x0": x0_m,
            "v": np.ones(n_m),
            "v_thresh": np.full(n_m, 0.1),
            "lo_f": 5.0,
            "hi_f": 12.0,
            "min_rr": 0,
            "_qrs_morph_cache": {(h_m, 5.0, 12.0): (x_qrs_m, local_ssq_m)},
        }
        _, s_collapse = pats.refine_r_peaks_with_template(
            raw_m,
            fs_m,
            np.array([96, 97, 98, 99, 100]),
            1.0,
            min_template_coherence=0.1,
            _prep=prep_collapse,
        )
        self.assertEqual(s_collapse, 0.0)

        # (g) Multi-pass searchback completing all 3 iterations (`441->463`):
        fs_sb = 100.0
        n_sb = 320
        h_sb = max(3, int(round(0.09 * fs_sb)))  # 9
        l_win_sb = 2 * h_sb + 1
        x_qrs_sb = np.zeros(n_sb)
        for idx_strong in (20, 30, 40, 50, 260):
            x_qrs_sb[idx_strong] = 10.0
        # Sub-threshold beats (`0.72 * thr_ncc <= ncc < thr_ncc`) recovered in 3
        # searchback passes
        x_qrs_sb[155] = 2.7
        x_qrs_sb[105] = 2.6
        x_qrs_sb[75] = 2.5
        c1_sb = np.concatenate([[0.0], np.cumsum(x_qrs_sb)])
        c2_sb = np.concatenate([[0.0], np.cumsum(x_qrs_sb * x_qrs_sb)])
        local_ssq_sb = np.maximum(
            (c2_sb[l_win_sb:] - c2_sb[:-l_win_sb])
            - (c1_sb[l_win_sb:] - c1_sb[:-l_win_sb]) ** 2 / l_win_sb,
            0.0,
        )
        prep_sb: dict[str, Any] = {
            "raw": x_qrs_sb.copy(),
            "x0": x_qrs_sb.copy(),
            "v": np.ones(n_sb),
            "v_thresh": np.full(n_sb, 0.1),
            "lo_f": 5.0,
            "hi_f": 12.0,
            "min_rr": 5,
            "_qrs_morph_cache": {(h_sb, 5.0, 12.0): (x_qrs_sb, local_ssq_sb)},
        }
        r_sb, _ = pats.refine_r_peaks_with_template(
            x_qrs_sb,
            fs_sb,
            np.array([20, 30, 40, 50, 260]),
            1.0,
            thr=0.20,
            refractory_sec=0.05,
            _prep=prep_sb,
        )
        self.assertGreaterEqual(r_sb.size, 8)

        # `_select_beat_train_dp` empty `cand` (`517->518`)
        self.assertEqual(pats._select_beat_train_dp([], np.zeros(10), 50.0), [])

    def test_detect_core_kf_rts_and_snr_measured_edges(self) -> None:
        # `_detect_r_peaks_core`:
        # 1) Out-of-range `_vpeakloc` (`s_end <= s_start` -> `631->628`)
        prep_oob: dict[str, Any] = {
            "raw": np.ones(20),
            "x0": np.ones(20),
            "v": np.ones(20),
            "v_thresh": np.zeros(20),
            "min_rr": 5,
            "_vpeakloc": np.array([500]),
        }
        r_oob = pats._detect_r_peaks_core(
            np.ones(20), 100.0, 0.15, 5.0, 12.0, 0.2, 1.0, 0.4, _prep=prep_oob
        )
        self.assertEqual(r_oob.size, 0)

        # 2) `len(r_peaks) >= 4` with `< 3` inside `[align_half, n_samp -
        # align_half)` (`651->695`)
        # Negative ramp `-np.arange(200)` ensures `argmax` snaps
        # deterministically to left window bound!
        dec_ramp = -np.arange(200, dtype=float)
        prep_few_valid: dict[str, Any] = {
            "raw": dec_ramp.copy(),
            "x0": dec_ramp.copy(),
            "v": np.ones(200),
            "v_thresh": np.zeros(200),
            "min_rr": 1,
            "_vpeakloc": np.array(
                [12, 18, 50, 205]
            ),  # -> r_peaks = [0, 6, 38, 193]
        }
        pats._detect_r_peaks_core(
            dec_ramp,
            100.0,
            0.15,
            5.0,
            12.0,
            0.2,
            1.0,
            0.01,
            _prep=prep_few_valid,
        )

        # 3) `len(valid_p) >= 3` with flat `x0 == 0` (`avg_norm <= 1e-8` ->
        # `657->695`)
        prep_zero_x0: dict[str, Any] = {
            "raw": np.zeros(200),
            "x0": np.zeros(200),
            "v": np.ones(200),
            "v_thresh": np.zeros(200),
            "min_rr": 10,
            "_vpeakloc": np.array(
                [30, 60, 90, 120]
            ),  # -> r_peaks = [18, 48, 78, 108]
        }
        pats._detect_r_peaks_core(
            np.zeros(200),
            100.0,
            0.15,
            5.0,
            12.0,
            0.2,
            1.0,
            0.1,
            _prep=prep_zero_x0,
        )

        # 4) `len(valid_p) >= 3` where interior peaks sit in `[align_half,
        # align_half + max_lag)`
        # so `in_bounds` is all False (`len(ib_peaks) == 0` `667->679` &
        # `682->689`)!
        prep_edge_ib: dict[str, Any] = {
            "raw": dec_ramp.copy(),
            "x0": dec_ramp.copy(),
            "v": np.ones(200),
            "v_thresh": np.zeros(200),
            "min_rr": 1,
            "_vpeakloc": np.array(
                [22, 24, 26, 199]
            ),  # -> r_peaks = [10, 12, 14, 187]
        }
        pats._detect_r_peaks_core(
            dec_ramp, 100.0, 0.15, 5.0, 12.0, 0.2, 1.0, 0.01, _prep=prep_edge_ib
        )

        # `kf_rts`:
        # - `m==1, r==1, P0=None, C=[[2.0]]` (`c_val != 1.0` -> `827->865`)
        res_c2 = pats.kf_rts(
            Y=np.array([[1.0, 2.0, 3.0]]),
            A=np.array([[0.9]]),
            C=np.array([[2.0]]),
            Q=np.array([[0.1]]),
            R=0.5,
        )
        self.assertEqual(res_c2["X_smooth"].shape, (1, 3))

        # - `m==1, r==1, P0=None, C=[[1.0]]` with `R` of length `n_samp` &
        # `B=None, u=None` (`838->840`, `840->846`)
        res_1d = pats.kf_rts(
            Y=np.array([[1.0, 2.0, 3.0]]),
            A=np.array([[0.9]]),
            C=np.array([[1.0]]),
            Q=np.array([[0.1]]),
            R=np.array([0.5, 0.5, 0.5]),
            B=None,
            u=None,
        )
        self.assertEqual(res_1d["X_smooth"].shape, (1, 3))

        # `snr_measured`:
        # - Out-of-bounds `r_peaks` (`1020->1019`) + 100% masked signal so
        # `len(act_vals)==0` (`1038->1053`)
        snr_all_qrs = pats.snr_measured(
            np.ones(30), np.array([-5, 15, 999]), fs=100.0
        )
        self.assertEqual(snr_all_qrs["activity_only"].size, 0)

        # - `TypeError` fallback on `np.quantile(..., method="hazen")`
        # (`1041-1042`)
        orig_quantile = np.quantile

        def _no_method_quantile(
            a: Any, q: Any, *_args: Any, **kwargs: Any
        ) -> Any:
            if "method" in kwargs:
                raise TypeError("method keyword unsupported")
            return orig_quantile(a, q)

        with patch.object(pats.np, "quantile", side_effect=_no_method_quantile):
            snr_fb = pats.snr_measured(
                np.sin(np.arange(200, dtype=float)), np.array([50]), fs=100.0
            )
            self.assertIn("SNR", snr_fb)

    def test_run_pats_matlab_exact_and_modern_mode_branches(self) -> None:
        rng = np.random.default_rng(1010)

        # 1) `matlab_exact=True` on short signal (`n_samp <= 2 * edge5` ->
        # `1497->1500` & `1509->1512`),
        # even `1.2 * mean(distance)` (`1349->1350`: `distance=[100, 100] -> 120
        # -> 121`, `half=60`),
        #    `r_peaks[0] == 60` (`overlap_left == 0` -> `1620`),
        #    `r_peaks[-1] == n_samp - 1 - 60` (`overlap_right == 0` -> `1660`),
        # and low `fs = 100.0, fpl = 50.0` (`fs <= 2*(fpl+1)` -> `1665->1675`)!
        # Let `r_peaks = [60, 160, 260]` (`distance = [100, 100]`, `template_len
        # = 121`, `half = 60`),
        #    `n_samp = 260 + 60 + 1 = 321` (`<= 2 * 500 = 1000`!).
        sig_m1 = rng.standard_normal(321)
        res_m1 = pats.run_pats(
            sig_m1,
            fs=100.0,
            r_peaks=np.array([60, 160, 260]),
            matlab_exact=True,
            fpl=50.0,
            fast_mode=True,
        )
        self.assertEqual(res_m1["clean_signal"].shape, (321,))

        # 2) `matlab_exact=True` with:
        # (a) Wide gap between beats so `overlap_left < 0` (`1595->1596..1605`)
        # & `overlap_right < 0` (`1629->1630..1639`):
        # `r_peaks = [50, 60, 70, 300]` (`mean(distance) = (10 + 10 + 230)/3 =
        # 83.33 -> template_len = 101`,
        # gap `300 - 70 = 230 > 101` so `overlap_right(ii=2) < 0` and
        # `overlap_left(ii=3) < 0`!)
        sig_m2 = rng.standard_normal(400)
        res_m2 = pats.run_pats(
            sig_m2,
            fs=100.0,
            r_peaks=np.array([50, 60, 70, 300]),
            matlab_exact=True,
            fast_mode=True,
        )
        self.assertEqual(res_m2["clean_signal"].shape, (400,))

        # (b) Dense `r_peaks` masking all samples (`len(valid_act) <= 6` ->
        # `1502`, `np.any(mask_var)` False -> `1516->1523`)
        sig_m3 = rng.standard_normal(120)
        res_m3 = pats.run_pats(
            sig_m3,
            fs=100.0,
            r_peaks=np.arange(10, 115, 10),
            matlab_exact=True,
            fast_mode=True,
        )
        self.assertEqual(res_m3["clean_signal"].shape, (120,))

        # 3) Modern `run_pats` branches:
        # (a) Dense `r_peaks` on short `< 2s` signal (`n_samp = 150 <= 200` at
        # `fs = 100.0`, `fpl = 50.0`):
        #        - `len(non_cardiac_vals) == 0 <= 20` (`1802->1806`)
        #        - `len(quiet_indices) == 0 <= 50` (`1818->1822`)
        #        - `len(all_quiet_indices) == 0 <= win_var` (`1830->1839`)
        #        - `n_samp <= int(fs * 2.0)` (`2125->2135`)
        #        - `fs <= 2 * fpl` (`2135->2144`)
        # - `fast_mode=False` with `num_qrs = 3 <= 4` (`em_mask` all False ->
        # `1994->2026`)
        sig_dense = rng.standard_normal(150)
        res_dense = pats.run_pats(
            sig_dense,
            fs=100.0,
            r_peaks=np.array([10, 40, 70, 100, 130]),
            fpl=50.0,
            fast_mode=True,
            template_mode="continuous",
        )
        self.assertEqual(res_dense["ar_coeffs"].tolist(), [1.0])

        # Also `fast_mode=False` with `num_qrs = 3 <= 4` (`em_mask` all False ->
        # `1994->2026`)
        pats.run_pats(
            rng.standard_normal(300),
            fs=100.0,
            r_peaks=np.array([50, 150, 250]),
            fast_mode=False,
            template_mode="continuous",
        )

        # (b) Long recording (`> 15s` at `fs=20.0`, `n_samp = 340 > 3 * 100 =
        # 300`) where interior `[100, 240)`
        # is fully covered by cardiac masks (`len(interior_quiet) == 0 <= 50` ->
        # `1815->1818`) while
        # edges `[0, 90)` and `[250, 340)` are quiet (`len(quiet_indices) >
        # 50`)!
        sig_long_int = rng.standard_normal(340)
        interior_beats = np.arange(98, 245, 4)
        res_long_int = pats.run_pats(
            sig_long_int,
            fs=20.0,
            r_peaks=interior_beats,
            fast_mode=True,
            template_mode="continuous",
        )
        self.assertEqual(res_long_int["clean_signal"].shape, (340,))

        # (c) `LinAlgError` during exogenous shape regression (`variant=1`,
        # lines `1956-1957`),
        #        EM step where `improved` contains `False` (`2021->2020`),
        # and `sosfiltfilt` raising `ValueError` in Step 6 (`2131-2132` &
        # `2141-2142`)!
        sig_em, beats_em = self._make_synthetic_ecg_lfp(
            fs=250.0, duration_s=6.0, rr_s=0.75
        )
        orig_kf_batch = pats._kf_rts_1d_batch
        kf_calls = {"n": 0}

        def _worse_em_energy(*args: Any, **kwargs: Any) -> dict[str, Any]:
            kf_calls["n"] += 1
            out = orig_kf_batch(*args, **kwargs)
            if kf_calls["n"] == 2:
                out = dict(out, energy=out["energy"] + 1e9)
            return out

        with (
            patch(
                "numpy.linalg.solve",
                side_effect=np.linalg.LinAlgError("singular"),
            ),
            patch.object(
                pats, "_kf_rts_1d_batch", side_effect=_worse_em_energy
            ),
            patch.object(
                scipy.signal,
                "sosfiltfilt",
                side_effect=ValueError("filter edge error"),
            ),
        ):
            res_err_paths = pats.run_pats(
                sig_em,
                fs=250.0,
                r_peaks=beats_em,
                variant=1,
                fast_mode=False,
                fpl=50.0,
                template_mode="continuous",
            )
            self.assertEqual(res_err_paths["clean_signal"].shape, sig_em.shape)

        # (d) Duplicate beat index `[40, 40, 90]` (`left_len <= 0`, `right_len
        # <= 0`),
        # plus exact abutting templates `[50, 83, 132]` (`template_len == 49 ==
        # 132 - 83`
        # -> `overlap_left == 0` & `gap_end < gap_start` -> `2070->2087`)!
        pats.run_pats(
            rng.standard_normal(120),
            fs=50.0,
            r_peaks=np.array([40, 40, 90]),
            fast_mode=True,
            template_mode="continuous",
        )
        pats.run_pats(
            rng.standard_normal(250),
            fs=50.0,
            r_peaks=np.array([50, 83, 132]),
            fast_mode=True,
            template_mode="continuous",
        )

        # (e) Defensive zero-span guards (`1861->1871`, `1877->1880`,
        # `2080->2084`, `2109->2113`)
        # via targeted `min` zero-clamp on Tukey/cross-fade window lengths
        orig_min = builtins.min

        def _zero_tukey_and_fade_min(*args: Any, **kwargs: Any) -> Any:
            val = orig_min(*args, **kwargs)
            # Zero out only `g1`, `e1`, `fade_len`, `fade_len_r` inside
            # `run_pats`
            if len(args) == 2 and isinstance(args[0], (int, np.integer)):
                a0, a1 = int(args[0]), int(args[1])
                if a0 == 91 or (0 < a0 < 30 and 0 < a1 < 60):
                    return 0
            return val

        # Use `r_peaks = [50, 125, 200]` (`mean_rr = 75 -> template_len =
        # round(90) -> 91`,
        # `overlap = 91 - 75 = 16` in `(0, 30)` and `left_len / right_len` in
        # `(0, 60)`!)
        with patch.object(
            builtins, "min", side_effect=_zero_tukey_and_fade_min
        ):
            pats.run_pats(
                rng.standard_normal(260),
                fs=100.0,
                r_peaks=np.array([50, 125, 200]),
                fast_mode=True,
                template_mode="continuous",
            )

        # (f) `template_mode="bounded"` with >=3 beats including edge beat at
        # `0` & low `fs=10.0`
        # (`1731-1733` edge padding AND `len(seg) == 3 <= 4` -> `2152->2156`)
        res_bnd = pats.run_pats(
            rng.standard_normal(40),
            fs=10.0,
            r_peaks=np.array([0, 20, 39]),
            fast_mode=True,
            template_mode="bounded",
        )
        self.assertEqual(res_bnd["clean_signal"].shape, (40,))

        # (g) `template_mode="aggressive"` on flat zero signal with 3 beats
        # (`[10, 300, 590]`):
        #        - `denom <= 1e-4` -> `alpha = 1.0` (`2193->2207`)
        # - `len(valid_qrs_pks) == 1 < 3` -> skips ensemble residual
        # (`2226->2243`)
        res_agg = pats.run_pats(
            np.zeros(600),
            fs=100.0,
            r_peaks=np.array([10, 300, 590]),
            fast_mode=True,
            template_mode="aggressive",
        )
        np.testing.assert_allclose(res_agg["clean_signal"], np.zeros(600))


if __name__ == "__main__":
    unittest.main()
