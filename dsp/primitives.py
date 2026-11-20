"""DSP Primitives & Shared Caching Mixin (Layer 1 — Pure DSP Layer).

Zero UI dependencies (no streamlit, plotly, or st_aggrid imports).
"""

from collections import OrderedDict
from collections.abc import Mapping
from datetime import datetime
from functools import lru_cache
import hashlib
import importlib
import sys
import threading
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

_DSP_STORE_INIT_LOCK: threading.RLock = sys.__dict__.setdefault(
    "_dbs_persistent_dsp_store_lock", threading.RLock()
)


def _get_persistent_dsp_store() -> dict:
    """Return process-persistent DSP cache store surviving bundle reruns."""
    with _DSP_STORE_INIT_LOCK:
        store = sys.__dict__.get("_dbs_persistent_dsp_store")
        if not isinstance(store, dict):
            store = {
                "_RAW_SPECTROGRAM_CACHE": OrderedDict(),
                "_SMOOTHED_SPECTROGRAM_CACHE": OrderedDict(),
                "_RAW_SCALOGRAM_CACHE": OrderedDict(),
                "_SMOOTHED_SCALOGRAM_CACHE": OrderedDict(),
                "_BETA_BURST_CHANNEL_CACHE": OrderedDict(),
                "_INSPECTOR_PSD_CACHE": OrderedDict(),
                "_INSPECTOR_STFT_CACHE": OrderedDict(),
                "_PAC_2D_CHANNEL_CACHE": OrderedDict(),
                "_PATS_CHANNEL_CACHE": OrderedDict(),
                "_STIM_ARTIFACT_CHANNEL_CACHE": OrderedDict(),
                "_CACHE_ENTRY_BYTES": {},
                "_CACHE_TOTAL_BYTES": {},
                "_EXTERNAL_CACHE_CLEAR_HOOKS": [],
                "_BUTTER_SOS_FN": None,
                "_CACHE_LOCK": threading.RLock(),
            }
            sys.__dict__["_dbs_persistent_dsp_store"] = store
        elif not isinstance(store.get("_CACHE_LOCK"), type(threading.RLock())):
            store["_CACHE_LOCK"] = threading.RLock()
        return store


_DSP_STORE = _get_persistent_dsp_store()


def _build_butter_sos_cache():
    @lru_cache(maxsize=512)
    def _compute(order: int, low_norm: float, high_norm: float) -> np.ndarray:
        return np.ascontiguousarray(
            butter(order, [low_norm, high_norm], btype="band", output="sos"),
            dtype=np.float64,
        )

    return _compute


if _DSP_STORE.get("_BUTTER_SOS_FN") is None:
    _DSP_STORE["_BUTTER_SOS_FN"] = _build_butter_sos_cache()

_cached_butter_bandpass_sos = _DSP_STORE["_BUTTER_SOS_FN"]


class SignalPrimitivesMixin:
    """Shared signal-processing primitives, snapshot codecs, and LRU caches."""

    REQUIRED_FOOOF_ANALYZER_API = 5

    @classmethod
    def _load_fooof_analyzer(cls):
        """Return the `fooof_analyzer` module satisfying the API contract.

        Guarantees `FOOOF_ANALYZER_API_VERSION >= REQUIRED_FOOOF_ANALYZER_API`.
        A long-running Streamlit server keeps previously imported helper modules
        in `sys.modules`; if the main script was updated but the helper module
        object is stale, it is reloaded from disk instead of failing with an
        unexpected-keyword TypeError.
        """
        # pylint: disable=import-outside-toplevel
        from dsp import fooof_analyzer as fa_mod

        if (
            getattr(fa_mod, "FOOOF_ANALYZER_API_VERSION", 0)
            < cls.REQUIRED_FOOOF_ANALYZER_API
        ):
            if "core.config" in sys.modules:
                importlib.reload(sys.modules["core.config"])
            fa_mod = importlib.reload(fa_mod)
        sys.modules["fooof_analyzer"] = fa_mod
        if (
            getattr(fa_mod, "FOOOF_ANALYZER_API_VERSION", 0)
            < cls.REQUIRED_FOOOF_ANALYZER_API
        ):
            mod_file = getattr(fa_mod, "__file__", "?")
            mod_ver = getattr(fa_mod, "FOOOF_ANALYZER_API_VERSION", 0)
            raise ImportError(
                f"fooof_analyzer at {mod_file} provides API v{mod_ver}, "
                f"but v{cls.REQUIRED_FOOOF_ANALYZER_API} is required. "
                "Copy the matching dsp/fooof_analyzer.py next to the app."
            )
        return fa_mod

    _RAW_SPECTROGRAM_CACHE: OrderedDict = _DSP_STORE["_RAW_SPECTROGRAM_CACHE"]
    _SMOOTHED_SPECTROGRAM_CACHE: OrderedDict = _DSP_STORE[
        "_SMOOTHED_SPECTROGRAM_CACHE"
    ]
    _RAW_SCALOGRAM_CACHE: OrderedDict = _DSP_STORE["_RAW_SCALOGRAM_CACHE"]
    _SMOOTHED_SCALOGRAM_CACHE: OrderedDict = _DSP_STORE[
        "_SMOOTHED_SCALOGRAM_CACHE"
    ]
    _BETA_BURST_CHANNEL_CACHE: OrderedDict = _DSP_STORE[
        "_BETA_BURST_CHANNEL_CACHE"
    ]
    _INSPECTOR_PSD_CACHE: OrderedDict = _DSP_STORE["_INSPECTOR_PSD_CACHE"]
    _INSPECTOR_STFT_CACHE: OrderedDict = _DSP_STORE["_INSPECTOR_STFT_CACHE"]
    _PAC_2D_CHANNEL_CACHE: OrderedDict = _DSP_STORE["_PAC_2D_CHANNEL_CACHE"]
    _PATS_CHANNEL_CACHE: OrderedDict = _DSP_STORE["_PATS_CHANNEL_CACHE"]
    _STIM_ARTIFACT_CHANNEL_CACHE: OrderedDict = _DSP_STORE[
        "_STIM_ARTIFACT_CHANNEL_CACHE"
    ]
    _MAX_TF_CACHE_ENTRIES = 2048
    _MAX_TF_CACHE_BYTES = 1024 * 1024 * 1024
    _MAX_BURST_CACHE_ENTRIES = 4096
    _MAX_BURST_CACHE_BYTES = 512 * 1024 * 1024
    _CACHE_ENTRY_BYTES: dict[int, dict] = _DSP_STORE["_CACHE_ENTRY_BYTES"]
    _CACHE_TOTAL_BYTES: dict[int, int] = _DSP_STORE["_CACHE_TOTAL_BYTES"]
    _EXTERNAL_CACHE_CLEAR_HOOKS: list = _DSP_STORE[
        "_EXTERNAL_CACHE_CLEAR_HOOKS"
    ]
    _CACHE_LOCK: threading.RLock = _DSP_STORE["_CACHE_LOCK"]

    @classmethod
    def register_cache_clear_hook(cls, hook_fn) -> None:
        """Register an external cache-clear callback (e.g. st.cache_data)."""
        if not callable(hook_fn):
            return
        with cls._CACHE_LOCK:
            qname = getattr(hook_fn, "__qualname__", None)
            if qname:
                cls._EXTERNAL_CACHE_CLEAR_HOOKS[:] = [
                    fn
                    for fn in cls._EXTERNAL_CACHE_CLEAR_HOOKS
                    if getattr(fn, "__qualname__", None) != qname
                ]
            if hook_fn not in cls._EXTERNAL_CACHE_CLEAR_HOOKS:
                cls._EXTERNAL_CACHE_CLEAR_HOOKS.append(hook_fn)

    @classmethod
    def clear_dsp_caches(cls) -> None:
        """Release in-memory 2D time-frequency and burst cache dicts."""
        with cls._CACHE_LOCK:
            for attr in (
                "_RAW_SPECTROGRAM_CACHE",
                "_SMOOTHED_SPECTROGRAM_CACHE",
                "_RAW_SCALOGRAM_CACHE",
                "_SMOOTHED_SCALOGRAM_CACHE",
                "_BETA_BURST_CHANNEL_CACHE",
                "_INSPECTOR_PSD_CACHE",
                "_INSPECTOR_STFT_CACHE",
                "_PAC_2D_CHANNEL_CACHE",
                "_PATS_CHANNEL_CACHE",
                "_STIM_ARTIFACT_CHANNEL_CACHE",
            ):
                cache_obj = getattr(cls, attr, None)
                if isinstance(cache_obj, dict):
                    cache_obj.clear()
            cls._CACHE_ENTRY_BYTES.clear()
            cls._CACHE_TOTAL_BYTES.clear()
            hooks = list(cls._EXTERNAL_CACHE_CLEAR_HOOKS)
        for hook_fn in hooks:
            try:
                hook_fn()
            # pylint: disable-next=broad-exception-caught
            except Exception:  # nosec B110
                pass

    @staticmethod
    def _freeze_cached_arrays(obj, depth: int = 0) -> None:
        """Mark cached NumPy arrays read-only to prevent in-place mutation."""
        if isinstance(obj, np.ndarray):
            try:
                obj.setflags(write=False)
            except ValueError:
                pass
            return
        if depth > 3:
            return
        if isinstance(obj, dict):
            for val in obj.values():
                SignalPrimitivesMixin._freeze_cached_arrays(val, depth + 1)
        elif isinstance(obj, (list, tuple)):
            for val in obj:
                SignalPrimitivesMixin._freeze_cached_arrays(val, depth + 1)

    @staticmethod
    def _signal_cache_fingerprint(data: np.ndarray, sample_rate: float) -> str:
        """Compute deterministic SHA-1 fingerprint for channel array + fs."""
        arr = np.ascontiguousarray(data, dtype=np.float64)
        digest = hashlib.sha1(arr.tobytes(), usedforsecurity=False).hexdigest()
        return f"{digest}_{len(arr)}_{float(sample_rate):.4f}"

    @staticmethod
    def _estimate_payload_bytes(obj, depth: int = 0) -> int:
        """Estimate NumPy + container memory footprint in O(1) array checks."""
        if isinstance(obj, np.ndarray):
            return int(obj.nbytes)
        if depth > 2:
            return 64
        if isinstance(obj, dict):
            return 64 + sum(
                SignalPrimitivesMixin._estimate_payload_bytes(v, depth + 1)
                for v in obj.values()
            )
        if isinstance(obj, tuple):
            return 48 + sum(
                SignalPrimitivesMixin._estimate_payload_bytes(v, depth + 1)
                for v in obj
            )
        if isinstance(obj, list):
            if not obj:
                return 64
            if len(obj) > 16 and not isinstance(obj[0], np.ndarray):
                return 64 + len(obj) * (
                    SignalPrimitivesMixin._estimate_payload_bytes(
                        obj[0], depth + 1
                    )
                )
            return 64 + sum(
                SignalPrimitivesMixin._estimate_payload_bytes(v, depth + 1)
                for v in obj
            )
        return 64

    @classmethod
    def _cache_get(cls, cache_dict: dict, cache_key, default=None):
        """Retrieve a cached entry and promote it to MRU in OrderedDict."""
        with cls._CACHE_LOCK:
            if cache_key not in cache_dict:
                return default
            if isinstance(cache_dict, OrderedDict):
                try:
                    cache_dict.move_to_end(cache_key)
                except KeyError:
                    return default
            return cache_dict.get(cache_key, default)

    @classmethod
    def _cache_put(
        cls,
        cache_dict: dict,
        cache_key,
        value,
        max_entries: int | None = None,
        max_bytes: int | None = None,
    ):
        """Insert into an LRU cache bounded by entry count and RAM byte cap."""
        is_channel_1d = cache_dict in (
            getattr(cls, "_BETA_BURST_CHANNEL_CACHE", None),
            getattr(cls, "_PATS_CHANNEL_CACHE", None),
            getattr(cls, "_STIM_ARTIFACT_CHANNEL_CACHE", None),
        )
        eff_max_entries = (
            (
                cls._MAX_BURST_CACHE_ENTRIES
                if is_channel_1d
                else cls._MAX_TF_CACHE_ENTRIES
            )
            if max_entries is None
            else max(1, int(max_entries))
        )
        eff_max_bytes = (
            (
                cls._MAX_BURST_CACHE_BYTES
                if is_channel_1d
                else cls._MAX_TF_CACHE_BYTES
            )
            if max_bytes is None
            else max(1024, int(max_bytes))
        )

        val_bytes = max(64, cls._estimate_payload_bytes(value))
        if val_bytes > eff_max_bytes:
            return value
        cls._freeze_cached_arrays(value)

        with cls._CACHE_LOCK:
            cid = id(cache_dict)
            if not cache_dict:
                cls._CACHE_ENTRY_BYTES[cid] = {}
                cls._CACHE_TOTAL_BYTES[cid] = 0

            entry_sizes = cls._CACHE_ENTRY_BYTES.setdefault(cid, {})
            if cache_key in cache_dict:
                old_b = entry_sizes.pop(cache_key, 0)
                cls._CACHE_TOTAL_BYTES[cid] = max(
                    0, cls._CACHE_TOTAL_BYTES.get(cid, 0) - old_b
                )
                cache_dict.pop(cache_key, None)

            while cache_dict and (
                len(cache_dict) >= eff_max_entries
                or cls._CACHE_TOTAL_BYTES.get(cid, 0) + val_bytes
                > eff_max_bytes
            ):
                try:
                    oldest_k = next(iter(cache_dict))
                    cache_dict.pop(oldest_k, None)
                    ev_b = entry_sizes.pop(oldest_k, 0)
                    cls._CACHE_TOTAL_BYTES[cid] = max(
                        0, cls._CACHE_TOTAL_BYTES.get(cid, 0) - ev_b
                    )
                except (StopIteration, KeyError, RuntimeError):
                    cache_dict.clear()
                    entry_sizes.clear()
                    cls._CACHE_TOTAL_BYTES[cid] = 0
                    break

            cache_dict[cache_key] = value
            if isinstance(cache_dict, OrderedDict):
                cache_dict.move_to_end(cache_key)
            entry_sizes[cache_key] = val_bytes
            cls._CACHE_TOTAL_BYTES[cid] = (
                cls._CACHE_TOTAL_BYTES.get(cid, 0) + val_bytes
            )
            return value

    @staticmethod
    # Mapping for channel names
    def transform_channel(channel_str):
        """Normalize Medtronic word-spelled contact tokens to digits."""
        channel_map = {
            "ZERO": "0",
            "ONE": "1",
            "TWO": "2",
            "THREE": "3",
            "FOUR": "4",
            "FIVE": "5",
            "SIX": "6",
            "SEVEN": "7",
            "EIGHT": "8",
            "NINE": "9",
            "TEN": "10",
            "ELEVEN": "11",
            "TWELVE": "12",
            "THIRTEEN": "13",
            "FOURTEEN": "14",
            "FIFTEEN": "15",
            "AND": "and",
        }
        ordered_words = sorted(
            channel_map.items(), key=lambda kv: len(kv[0]), reverse=True
        )
        # Split by comma for multiple channels
        if not isinstance(channel_str, str):
            return ""
        channels = channel_str.split(",")
        transformed = []
        for ch in channels:
            for word, num in ordered_words:
                ch = ch.replace(word, num)
            # Optional: replace underscores with dashes
            ch = ch.replace("_", "-")
            transformed.append(ch)
        return ",".join(transformed)

    @staticmethod
    def bandpass(data, fs, low, high, order=3):
        """Apply zero-phase SOS Butterworth bandpass filter in Hz."""
        arr = np.asarray(data, dtype=float)
        if arr.size == 0 or fs is None or fs <= 0 or float(low) >= float(high):
            return arr
        if arr.size < 4:
            return (
                (arr - float(np.nanmean(arr)))
                if np.all(np.isfinite(arr))
                else arr
            )
        nyq = 0.5 * float(fs)
        low_norm = max(1e-4, min(float(low) / nyq, 0.999))
        high_norm = max(low_norm + 1e-4, min(float(high) / nyq, 0.9999))
        sos = _cached_butter_bandpass_sos(int(order), low_norm, high_norm)
        zero_tail = min((sos[:, 2] == 0).sum(), (sos[:, 5] == 0).sum())
        default_padlen = 3 * (2 * len(sos) + 1 - zero_tail)
        padlen = (
            default_padlen
            if arr.size > default_padlen
            else max(0, arr.size - 2)
        )
        filtered = sosfiltfilt(sos, arr, padlen=padlen)
        if np.all(np.isfinite(filtered)):
            return filtered
        out = np.full(arr.shape, np.nan, dtype=float)
        flat_in = arr.ravel()
        flat_out = out.ravel()
        padded_fin = np.concatenate(([False], np.isfinite(flat_in), [False]))
        fin_diffs = np.diff(padded_fin.astype(int))
        for r0, r1 in zip(
            np.flatnonzero(fin_diffs == 1), np.flatnonzero(fin_diffs == -1)
        ):
            seg = flat_in[r0:r1]
            s_pad = (
                default_padlen
                if seg.size > default_padlen
                else max(0, seg.size - 2)
            )
            flat_out[r0:r1] = (
                sosfiltfilt(sos, seg, padlen=s_pad)
                if seg.size >= 4
                else (seg - float(np.mean(seg)))
            )
        return out

    @staticmethod
    def bandpass_batch_2d(data_2d, fs, low, high, order=3) -> np.ndarray:
        """Apply 2D batched zero-phase SOS Butterworth along axis=-1."""
        arr = np.asarray(data_2d, dtype=np.float64)
        if (
            arr.ndim != 2
            or arr.size == 0
            or fs is None
            or fs <= 0
            or float(low) >= float(high)
        ):
            return arr
        n_samples = arr.shape[1]
        if n_samples < 4:
            finite_rows = np.all(np.isfinite(arr), axis=1)
            out = arr.copy()
            if np.any(finite_rows):
                out[finite_rows] -= np.mean(
                    out[finite_rows], axis=1, keepdims=True
                )
            return out
        nyq = 0.5 * float(fs)
        low_norm = max(1e-4, min(float(low) / nyq, 0.999))
        high_norm = max(low_norm + 1e-4, min(float(high) / nyq, 0.9999))
        sos = _cached_butter_bandpass_sos(int(order), low_norm, high_norm)
        zero_tail = min((sos[:, 2] == 0).sum(), (sos[:, 5] == 0).sum())
        default_padlen = 3 * (2 * len(sos) + 1 - zero_tail)
        padlen = (
            default_padlen
            if n_samples > default_padlen
            else max(0, n_samples - 2)
        )
        filtered = sosfiltfilt(sos, arr, axis=-1, padlen=padlen)
        finite_rows = np.all(np.isfinite(filtered), axis=1)
        if np.all(finite_rows):
            return filtered
        out = arr.copy()
        out[finite_rows] = filtered[finite_rows]
        for r_idx in np.flatnonzero(~finite_rows):
            out[r_idx] = SignalPrimitivesMixin.bandpass(
                arr[r_idx], fs, low, high, order=order
            )
        return out

    @staticmethod
    def safe_sample_rate_hz(raw_fs: Any, default: float = 250.0) -> float:
        """Parse positive finite sample rate in Hz, falling back to default."""
        if raw_fs is None or isinstance(raw_fs, (bool, np.bool_)):
            return default
        try:
            fs_val = float(raw_fs)
        except (TypeError, ValueError, OverflowError):
            return default
        return (
            fs_val
            if (np.isfinite(fs_val) and 0.01 <= fs_val <= 1_000_000.0)
            else default
        )

    _safe_sample_rate_hz = safe_sample_rate_hz

    @staticmethod
    def safe_float_signal_array(raw_sig: Any) -> np.ndarray:
        """Convert 1-D raw signal to float64 array, or empty on bad input."""
        if raw_sig is None:
            return np.empty(0, dtype=np.float64)
        try:
            arr = np.asarray(raw_sig, dtype=np.float64)
        except (TypeError, ValueError, OverflowError):
            return np.empty(0, dtype=np.float64)
        return arr if arr.ndim == 1 else np.empty(0, dtype=np.float64)

    @staticmethod
    def remove_outliers(data, threshold, interpolate=False):
        """Replace outliers in numerical data with None/NaN via the IQR method.

        Optionally interpolate outlier values using linear interpolation.
        """
        if (
            not isinstance(data, (list, tuple, np.ndarray))
            or getattr(data, "ndim", 1) != 1
            or len(data) == 0
        ):
            return data

        was_ndarray = isinstance(data, np.ndarray)
        try:
            arr = np.array(data, dtype=np.float64)
        except (TypeError, ValueError, OverflowError):
            return data
        if arr.ndim != 1:
            return data
        valid_vals = arr[~np.isnan(arr)]
        if len(valid_vals) == 0:
            if interpolate and was_ndarray:
                arr.setflags(write=False)
                return arr
            return arr.tolist() if interpolate else [None for _ in arr]

        # Calculate Q1, Q3, and IQR
        q1 = np.percentile(valid_vals, 25)
        q3 = np.percentile(valid_vals, 75)
        iqr = q3 - q1

        # Define the lower and upper bounds
        lower_bound = q1 - threshold * iqr
        upper_bound = q3 + threshold * iqr

        # Replace outliers with np.nan
        arr = np.where((arr >= lower_bound) & (arr <= upper_bound), arr, np.nan)

        if interpolate:
            nans = np.isnan(arr)
            if nans.any():
                not_nan = ~nans
                if not_nan.any():
                    arr[nans] = np.interp(
                        np.flatnonzero(nans),
                        np.flatnonzero(not_nan),
                        arr[not_nan],
                    )
            if was_ndarray:
                arr = np.ascontiguousarray(arr, dtype=np.float64)
                arr.setflags(write=False)
                return arr
            return arr.tolist()
        return [None if np.isnan(x) else x for x in arr]

    @classmethod
    def encode_for_snapshot(cls, obj):
        """Losslessly encode Python/Pandas/NumPy/datetime structures to JSON.

        Produces strict JSON-serializable dictionaries (with no NaN/Inf tokens)
        so App Snapshot JSON files can be reloaded with 100% type fidelity.
        """
        if obj is None:
            return None
        if isinstance(obj, (bool, np.bool_)):
            return bool(obj)
        if isinstance(obj, (int, np.integer)):
            return int(obj)
        if isinstance(obj, (float, np.floating)):
            val = float(obj)
            if np.isnan(val) or np.isinf(val):
                return None
            return val
        if isinstance(obj, str):
            return obj
        if isinstance(obj, pd.DataFrame):
            return {
                "__dbs_type__": "DataFrame",
                "columns": [str(c) for c in obj.columns],
                "records": [
                    cls.encode_for_snapshot(r)
                    for r in obj.to_dict(orient="records")
                ],
            }
        if isinstance(obj, pd.Series):
            return cls.encode_for_snapshot(obj.tolist())
        if isinstance(obj, np.ndarray):
            return {
                "__dbs_type__": "ndarray",
                "dtype": str(obj.dtype),
                "data": cls.encode_for_snapshot(obj.tolist()),
            }
        if isinstance(obj, (datetime, pd.Timestamp)):
            if pd.isna(obj):
                return None
            return {
                "__dbs_type__": "datetime",
                "iso": obj.isoformat(),
            }
        if isinstance(obj, pd.Timedelta):
            if pd.isna(obj):
                return None
            return {
                "__dbs_type__": "timedelta",
                "seconds": float(obj.total_seconds()),
            }
        if isinstance(obj, set):
            return {
                "__dbs_type__": "set",
                "items": [
                    cls.encode_for_snapshot(x) for x in sorted(obj, key=str)
                ],
            }
        if isinstance(obj, tuple):
            return {
                "__dbs_type__": "tuple",
                "items": [cls.encode_for_snapshot(x) for x in obj],
            }
        if isinstance(obj, Mapping):
            return {str(k): cls.encode_for_snapshot(v) for k, v in obj.items()}
        if isinstance(obj, (list, pd.Index)):
            return [cls.encode_for_snapshot(x) for x in obj]
        try:
            if bool(pd.isna(obj)):
                return None
        except (TypeError, ValueError):
            pass
        return str(obj)

    @classmethod
    def decode_from_snapshot(cls, obj):
        """Restore typed objects encoded by `encode_for_snapshot`."""
        if obj is None or isinstance(obj, (bool, int, float, str)):
            return obj
        if isinstance(obj, list):
            return [cls.decode_from_snapshot(x) for x in obj]
        if isinstance(obj, dict):
            tag = obj.get("__dbs_type__")
            if tag == "DataFrame":
                cols = obj.get("columns", [])
                recs = [
                    cls.decode_from_snapshot(r) for r in obj.get("records", [])
                ]
                return (
                    pd.DataFrame(recs, columns=cols)
                    if recs
                    else pd.DataFrame(columns=cols)
                )
            if tag == "ndarray":
                data_list = cls.decode_from_snapshot(obj.get("data", []))
                dtype_str = obj.get("dtype", "float64")
                try:
                    return np.array(data_list, dtype=dtype_str)
                except (TypeError, ValueError):
                    return np.array(data_list)
            if tag == "datetime":
                iso_str = obj.get("iso", "")
                try:
                    return datetime.fromisoformat(
                        str(iso_str).replace("Z", "+00:00")
                    )
                except (TypeError, ValueError):
                    return pd.to_datetime(iso_str, utc=True)
            if tag == "timedelta":
                return pd.Timedelta(seconds=float(obj.get("seconds", 0.0)))
            if tag == "set":
                return set(cls.decode_from_snapshot(obj.get("items", [])))
            if tag == "tuple":
                return tuple(cls.decode_from_snapshot(obj.get("items", [])))
            return {k: cls.decode_from_snapshot(v) for k, v in obj.items()}
        return obj
