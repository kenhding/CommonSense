"""STFT Spectrogram & FFT-Accelerated Morlet CWT Scalogram DSP Engine.

Layer 1 — Pure DSP. Zero UI dependencies (no streamlit, plotly, or st_aggrid
imports).
"""

import numpy as np
import pywt
from scipy.fft import fft as sp_fft
from scipy.fft import ifft as sp_ifft
from scipy.fft import next_fast_len
from scipy.ndimage import gaussian_filter
from scipy.signal import spectrogram

from dsp.fooof_bursts import FooofBurstsProcessor


class TimeFrequencyProcessor(FooofBurstsProcessor):
    """Gap-aware STFT spectrogram and FFT Morlet CWT scalogram processor."""

    @classmethod
    def prepare_brainsense_timedomain_spectrogram(
        cls,
        td_plot_data,
        nperseg=256,
        noverlap=None,
        interval=0,
        target_band: tuple[float, float] = (13.0, 30.0),
    ) -> list:
        """Compute gap-aware STFT spectrograms for 250 Hz BrainSense LFP data.

        Evaluates Short-Time Fourier Transform (STFT) power spectral density
        matrices (`Sxx`, µV²/Hz) on 250 Hz TimeDomain LFP signals (µV) with
        two-tier caching and hardware packet-gap protection:
          - **Tier 1 Cache**: Stores unsmoothed `(f, t, sxx_raw)` keyed by
            `(signal, nperseg, noverlap)` so UI smoothing (`interval`) or
            colormap adjustments never recompute the STFT.
          - **Tier 2 Cache**: Stores Gaussian-smoothed `Sxx` and extracts the
            empirical peak frequency in `target_band` (Hz) without triggering
            full FOOOF parameterization unless explicitly requested.
          - **Gap Awareness**: Computes STFT independently on each contiguous
            packet-drop-free segment and inserts `NaN` columns across hardware
            packet drops or stimulation-switch gaps on wall-clock time `t` (s).

        Args:
            td_plot_data (list): List of TimeDomain record dicts containing
                250 Hz LFP `TimeDomainData` (µV), `SampleRateInHz` (Hz), and
                packet timing.
            nperseg (int): STFT Hann window length in samples (256 samples =
                1.024 s at 250 Hz, yielding ~0.98 Hz frequency resolution).
            noverlap (int | None): Number of overlapping samples between
                adjacent STFT windows. Defaults to `nperseg // 2` when `None`.
            interval (float | int): Temporal Gaussian smoothing parameter (`0`
                disables smoothing; positive values apply
                `sigma = (0.5, interval/10)`).
            target_band: Tuple `(low_hz, high_hz)` in Hz used to locate the
                empirical dominant oscillation peak (`default (13.0, 30.0)`).

        Returns:
            List of per-channel spectrogram dicts containing `key`, `channel`,
            `f` (Hz), `t` (s), `Sxx` (µV²/Hz, rendered as dB in views),
            `sample_rate` (Hz), `beta_peak_hz` (Hz), `target_band_hz`, and
            hardware `gap_windows` / `concatenated_seams_sec` metadata.
        """
        tgt_band = (float(target_band[0]), float(target_band[1]))

        # Pre-batch uncached gap-free channels sharing (N, fs, seg_len, olap)
        stft_batches: dict[
            tuple[int, float, int, int, int], list[tuple[tuple, np.ndarray]]
        ] = {}
        for rec_pre in td_plot_data:
            for ch_pre, obj_pre in rec_pre.items():
                if ch_pre == "key" or not isinstance(obj_pre, dict):
                    continue
                cd_pre = obj_pre.get("TimeDomainData")
                fs_pre = cls.safe_sample_rate_hz(
                    obj_pre.get("SampleRateInHz"), default=0.0
                )
                if cd_pre is None or fs_pre <= 0.0:
                    continue
                arr_pre = cls.safe_float_signal_array(cd_pre)
                if not arr_pre.any() or not np.all(np.isfinite(arr_pre)):
                    continue
                sl_pre = min(
                    len(arr_pre), int(nperseg if nperseg is not None else 256)
                )
                if sl_pre < 4:
                    continue
                ol_pre = (
                    min(int(0.90 * sl_pre), sl_pre - 1)
                    if (noverlap is None or noverlap < 0)
                    else min(int(noverlap), sl_pre - 1)
                )
                nf_pre = (
                    max(
                        512,
                        1 << int(np.ceil(np.log2(max(sl_pre * 2, 512)))),
                    )
                    if len(arr_pre) >= 16
                    else sl_pre
                )
                seg_pre = cls.compute_timedomain_segments_and_gaps(obj_pre)
                if seg_pre.get("gaps") and not obj_pre.get("ConcatenateGaps"):
                    continue
                fp_pre = cls._signal_cache_fingerprint(arr_pre, fs_pre)
                rk_pre = (fp_pre, int(sl_pre), int(ol_pre), int(nf_pre))
                if cls._cache_get(cls._RAW_SPECTROGRAM_CACHE, rk_pre) is None:
                    b_key = (
                        int(arr_pre.size),
                        fs_pre,
                        int(sl_pre),
                        int(ol_pre),
                        int(nf_pre),
                    )
                    stft_batches.setdefault(b_key, []).append((rk_pre, arr_pre))

        for (_, fs_b, sl_b, ol_b, nf_b), b_items in stft_batches.items():
            if len(b_items) < 2:
                continue
            mat_b = np.vstack([a for _, a in b_items])
            f_b, t_b, sxx_3d = spectrogram(
                mat_b,
                fs=fs_b,
                window="hann",
                nperseg=sl_b,
                noverlap=ol_b,
                nfft=nf_b,
                scaling="density",
                mode="psd",
                axis=-1,
            )
            for row_i, (rk_i, _) in enumerate(b_items):
                cls._cache_put(
                    cls._RAW_SPECTROGRAM_CACHE,
                    rk_i,
                    (f_b, t_b, sxx_3d[row_i]),
                )

        spectrogram_results = []
        for record in td_plot_data:
            key = record.get("key")
            for channel in record:
                if channel == "key":
                    continue
                ch_obj = record[channel]
                if not isinstance(ch_obj, dict):
                    continue
                channel_data = ch_obj.get("TimeDomainData")
                fs = cls.safe_sample_rate_hz(
                    ch_obj.get("SampleRateInHz"), default=0.0
                )
                if channel_data is None or fs <= 0.0:
                    continue
                sample_rate = fs
                data = cls.safe_float_signal_array(channel_data)
                if not data.any():
                    continue

                # Defensive window and overlap sizing
                seg_len = min(
                    len(data), int(nperseg if nperseg is not None else 256)
                )
                if seg_len < 4:
                    continue
                if noverlap is None or noverlap < 0:
                    olap = min(int(0.90 * seg_len), seg_len - 1)
                else:
                    olap = min(int(noverlap), seg_len - 1)

                # Zero-padded DFT length (>= 512 -> <=0.488 Hz spacing at 250Hz)
                if len(data) >= 16:
                    nfft_len = max(
                        512, 1 << int(np.ceil(np.log2(max(seg_len * 2, 512))))
                    )
                else:
                    nfft_len = seg_len

                seg_info = cls.compute_timedomain_segments_and_gaps(ch_obj)
                gaps = seg_info.get("gaps", [])
                concat_gaps = bool(ch_obj.get("ConcatenateGaps", False))
                lead_off = (
                    0.0
                    if concat_gaps
                    else cls._channel_reconstructed_lead_offset_s(ch_obj)
                )
                concat_seams = (
                    ch_obj.get("ConcatenatedSeamsSec", [])
                    if isinstance(ch_obj.get("ConcatenatedSeamsSec"), list)
                    else []
                )

                if gaps and not concat_gaps:
                    # Segment-wise STFT on wall-clock timeline with NaN blanking
                    step_samples = max(1, seg_len - olap)
                    dt_stft = step_samples / fs
                    f_ref = None
                    t_parts = []
                    sxx_raw_parts = []
                    sxx_sm_parts = []
                    gap_windows = []
                    short_segments = []

                    for idx_s, seg in enumerate(seg_info.get("segments", [])):
                        s_data = data[seg["sample_start"] : seg["sample_end"]]
                        if len(s_data) >= 8:
                            s_nperseg = min(len(s_data), seg_len)
                            s_olap = max(
                                0, min(s_nperseg - 1, s_nperseg - step_samples)
                            )
                            s_centered = s_data - float(np.mean(s_data))
                            half_pad = s_nperseg // 2
                            s_padded = np.pad(
                                s_centered,
                                (half_pad, half_pad),
                                mode="constant",
                            )
                            f_s, t_s, sxx_s = spectrogram(
                                s_padded,
                                fs=fs,
                                window="hann",
                                nperseg=s_nperseg,
                                noverlap=s_olap,
                                nfft=nfft_len,
                                scaling="density",
                                mode="psd",
                            )
                            t_s = t_s - (half_pad / fs)
                            valid_t = (t_s >= -1e-6) & (
                                t_s <= max(float(seg["dur_s"]) - 1e-6, 0.0)
                            )
                            t_s = np.maximum(0.0, t_s[valid_t])
                            sxx_s = sxx_s[:, valid_t]
                            f_ref = f_s
                            if (
                                interval
                                and int(interval) > 1
                                and sxx_s.shape[1] > 1
                            ):
                                sxx_s_sm = gaussian_filter(
                                    sxx_s, sigma=(0.5, float(interval) / 10.0)
                                )
                            else:
                                sxx_s_sm = sxx_s
                            t_parts.append(
                                lead_off + float(seg["wall_start_s"]) + t_s
                            )
                            sxx_raw_parts.append(sxx_s)
                            sxx_sm_parts.append(sxx_s_sm)
                            if len(s_data) < seg_len:
                                short_segments.append(
                                    {
                                        "seg_idx": int(seg["seg_idx"]),
                                        "wall_start_s": lead_off
                                        + float(seg["wall_start_s"]),
                                        "wall_end_s": lead_off
                                        + float(seg["wall_end_s"]),
                                        "dur_s": float(seg["dur_s"]),
                                        "n_samples": len(s_data),
                                        "nominal_nperseg": int(seg_len),
                                        "nominal_window_s": round(
                                            seg_len / fs, 3
                                        ),
                                        "nominal_df_hz": round(fs / seg_len, 2),
                                        "effective_df_hz": round(
                                            fs / len(s_data), 2
                                        ),
                                    }
                                )

                        if idx_s < len(gaps) and f_ref is not None:
                            g = gaps[idx_s]
                            g_ws = lead_off + float(g["wall_start_s"])
                            g_we = lead_off + float(g["wall_end_s"])
                            if float(g.get("missing_s", 0.0)) > 0.0:
                                n_g_cols = max(
                                    2,
                                    int(
                                        round(
                                            g["missing_s"] / max(dt_stft, 0.05)
                                        )
                                    ),
                                )
                                t_g = np.linspace(
                                    g_ws + 1e-4,
                                    g_we - 1e-4,
                                    n_g_cols,
                                )
                                nan_cols = np.full(
                                    (len(f_ref), len(t_g)), np.nan, dtype=float
                                )
                                t_parts.append(t_g)
                                sxx_raw_parts.append(nan_cols)
                                sxx_sm_parts.append(nan_cols)
                            rec_lbl = str(
                                g.get("rec_label", "Next Rec") or "Next Rec"
                            )
                            short_t = str(g.get("short_time", "") or "")
                            inter_g_s = float(
                                g.get("inter_gap_s", g.get("missing_s", 0.0))
                            )
                            if g["type"] == "recording_stitch":
                                label = (
                                    f"{rec_lbl} Start "
                                    f"({short_t}, +{inter_g_s:.2f}s "
                                    "inter-rec pause)"
                                    if short_t
                                    else f"{rec_lbl} Start "
                                    f"(+{inter_g_s:.2f}s inter-rec pause)"
                                )
                            elif g["type"] == "stim_switch":
                                label = (
                                    "Stim-Switch Blanking "
                                    f"({g['missing_s']:.2f}s)"
                                )
                            else:
                                label = (
                                    "Dropped Packets "
                                    f"({g['missing_packets']} pkt, "
                                    f"{g['missing_s']:.2f}s)"
                                )
                            gap_windows.append(
                                {
                                    "t_start": g_ws,
                                    "t_end": g_we,
                                    "wall_start_s": g_ws,
                                    "wall_end_s": g_we,
                                    "missing_s": g["missing_s"],
                                    "inter_gap_s": inter_g_s,
                                    "missing_packets": int(
                                        g.get("missing_packets", 1)
                                    ),
                                    "type": g["type"],
                                    "kind": g["type"],
                                    "label": label,
                                    "rec_label": (
                                        rec_lbl
                                        if g["type"] == "recording_stitch"
                                        else ""
                                    ),
                                    "short_time": (
                                        short_t
                                        if g["type"] == "recording_stitch"
                                        else ""
                                    ),
                                }
                            )

                    if f_ref is None or not t_parts:
                        continue
                    f = f_ref
                    t = np.concatenate(t_parts)
                    sxx_raw = np.concatenate(sxx_raw_parts, axis=1)
                    sxx_mat = np.concatenate(sxx_sm_parts, axis=1)
                    smooth_str = (
                        " (Smoothed)"
                        if (interval and int(interval) > 1)
                        else ""
                    )
                else:
                    gap_windows = []
                    short_segments = []
                    sig_fp = cls._signal_cache_fingerprint(data, fs)
                    raw_key = (sig_fp, int(seg_len), int(olap), int(nfft_len))
                    cached_spec = cls._cache_get(
                        cls._RAW_SPECTROGRAM_CACHE, raw_key
                    )
                    if cached_spec is not None:
                        f, t_rel, sxx_raw = cached_spec
                    else:
                        f, t_rel, sxx_raw = spectrogram(
                            data,
                            fs=sample_rate,
                            window="hann",
                            nperseg=seg_len,
                            noverlap=olap,
                            nfft=nfft_len,
                            scaling="density",
                            mode="psd",
                        )
                        cls._cache_put(
                            cls._RAW_SPECTROGRAM_CACHE,
                            raw_key,
                            (f, t_rel, sxx_raw),
                        )
                    t = t_rel + lead_off

                    # Smooth spectrogram if requested (cached separately)
                    if interval and int(interval) > 1:
                        sm_key = (raw_key, int(interval))
                        cached_sm = cls._cache_get(
                            cls._SMOOTHED_SPECTROGRAM_CACHE, sm_key
                        )
                        if cached_sm is not None:
                            sxx_mat = cached_sm
                        else:
                            sxx_mat = gaussian_filter(
                                sxx_raw, sigma=(0.5, float(interval) / 10.0)
                            )
                            cls._cache_put(
                                cls._SMOOTHED_SPECTROGRAM_CACHE, sm_key, sxx_mat
                            )
                        smooth_str = " (Smoothed)"
                    else:
                        sxx_mat = sxx_raw
                        smooth_str = ""

                beta_peak_hz = cls._extract_empirical_beta_peak_hz(
                    f, sxx_raw, target_band=tgt_band
                )

                spectrogram_results.append(
                    {
                        "key": key,
                        "channel": channel,
                        "rec_label": str(ch_obj.get("RecLabel", "") or ""),
                        "f": f,
                        "t": t,
                        "Sxx": sxx_mat,
                        "smooth_str": smooth_str,
                        "sample_rate": sample_rate,
                        "beta_peak_hz": beta_peak_hz,
                        "empirical_beta_peak_hz": beta_peak_hz,
                        "target_band_hz": tgt_band,
                        "gap_windows": gap_windows,
                        "concatenated_seams_sec": concat_seams,
                        "stitched_recording_starts": (
                            ch_obj.get("StitchedRecordingStarts", [])
                            if isinstance(
                                ch_obj.get("StitchedRecordingStarts"), list
                            )
                            else []
                        ),
                        "short_segments": short_segments,
                    }
                )
        return spectrogram_results

    @staticmethod
    def _cwt_morlet_magnitude_fft(
        sig_1d: np.ndarray,
        scales_arr: np.ndarray,
        wavelet_name: str,
        sampling_period: float,
        nyquist: float,
    ) -> tuple:
        """Batched 2D-FFT Continuous Wavelet Transform magnitude (`|CWT|`).

        Uses the exact `pywt.integrate_wavelet(..., precision=12)` and PocketFFT
        convolution math of `pywt.cwt(..., method='fft')`, batching scales that
        share FFT length into 2D `scipy.fft` transforms and storing `|CWT|` in
        `float32` to halve RAM while maintaining <1e-5 relative precision.
        """
        data = np.asarray(sig_1d, dtype=np.float64)
        wav = (
            pywt.ContinuousWavelet(wavelet_name)
            if not isinstance(
                wavelet_name, (pywt.ContinuousWavelet, pywt.Wavelet)
            )
            else wavelet_name
        )
        int_psi, x = pywt.integrate_wavelet(wav, precision=12)
        int_psi = (
            np.conj(int_psi) if getattr(wav, "complex_cwt", True) else int_psi
        )
        int_psi = np.asarray(int_psi, dtype=np.complex128)
        x = np.asarray(x, dtype=data.real.dtype)

        scales = np.atleast_1d(scales_arr)
        freqs = pywt.scale2frequency(wav, scales, 12)
        if np.isscalar(freqs):
            freqs = np.array([freqs])
        freqs = freqs / float(sampling_period)

        freq_mask = freqs <= nyquist
        kept_indices = np.flatnonzero(freq_mask)
        freqs_filtered = freqs[kept_indices]
        reverse_rows = (
            len(freqs_filtered) > 1 and freqs_filtered[0] > freqs_filtered[-1]
        )
        if reverse_rows:
            freqs_filtered = freqs_filtered[::-1]

        n_sig = data.size
        n_kept = len(kept_indices)
        if not np.all(np.isfinite(data)):
            sxx_nan = np.full((n_kept, n_sig), np.nan, dtype=np.float32)
            padded_fin = np.concatenate(([False], np.isfinite(data), [False]))
            fin_diffs = np.diff(padded_fin.astype(int))
            for r0, r1 in zip(
                np.flatnonzero(fin_diffs == 1), np.flatnonzero(fin_diffs == -1)
            ):
                sxx_nan[:, r0:r1] = (
                    TimeFrequencyProcessor._cwt_morlet_magnitude_fft(
                        data[r0:r1],
                        scales_arr,
                        wavelet_name,
                        sampling_period,
                        nyquist,
                    )[1]
                    if (r1 - r0) >= 8
                    else np.nan
                )
            return freqs_filtered, sxx_nan
        sxx_out = np.empty((n_kept, n_sig), dtype=np.float32)
        step = x[1] - x[0]
        x_span = x[-1] - x[0]

        wav_items = []
        for pos, i_sc in enumerate(kept_indices):
            scale = float(scales[i_sc])
            j = (np.arange(scale * x_span + 1) / (scale * step)).astype(int)
            if j[-1] >= int_psi.size:
                j = j[j < int_psi.size]
            int_psi_scale = int_psi[j][::-1]
            size_scale = next_fast_len(n_sig + int_psi_scale.size - 1)
            row_idx = (n_kept - 1 - pos) if reverse_rows else pos
            wav_items.append((size_scale, scale, int_psi_scale, row_idx))

        size_scale0 = -1
        fft_data = None
        idx_w = 0
        max_batch = 24
        while idx_w < n_kept:
            sz = wav_items[idx_w][0]
            end_w = idx_w + 1
            while (
                end_w < n_kept
                and wav_items[end_w][0] == sz
                and (end_w - idx_w) < max_batch
            ):
                end_w += 1
            if sz != size_scale0:
                fft_data = sp_fft(data, n=sz, axis=-1)
                size_scale0 = sz
            b_len = end_w - idx_w
            if b_len == 1:
                _, scale, int_psi_scale, row_idx = wav_items[idx_w]
                fft_wav = sp_fft(int_psi_scale, n=sz, axis=-1)
                fft_wav *= fft_data
                conv = sp_ifft(fft_wav, axis=-1, overwrite_x=True)[
                    : n_sig + int_psi_scale.size - 1
                ]
                coef = -np.sqrt(scale) * np.diff(conv, axis=-1)
                d = (coef.shape[-1] - n_sig) / 2.0
                if d > 0:
                    coef = coef[int(np.floor(d)) : -int(np.ceil(d))]
                elif d < 0:
                    raise ValueError(f"Selected scale of {scale} too small.")
                sxx_out[row_idx] = np.abs(coef).astype(np.float32)
            else:
                wav_batch = np.zeros((b_len, sz), dtype=np.complex128)
                for k_b in range(b_len):
                    w_arr = wav_items[idx_w + k_b][2]
                    wav_batch[k_b, : w_arr.size] = w_arr
                fft_wav = sp_fft(wav_batch, axis=-1, overwrite_x=True)
                fft_wav *= fft_data
                conv_batch = np.asarray(
                    sp_ifft(fft_wav, axis=-1, overwrite_x=True)
                )
                for k_b in range(b_len):
                    _, scale, int_psi_scale, row_idx = wav_items[idx_w + k_b]
                    conv = conv_batch[k_b, : n_sig + int_psi_scale.size - 1]
                    coef = -np.sqrt(scale) * np.diff(conv, axis=-1)
                    d = (coef.shape[-1] - n_sig) / 2.0
                    if d > 0:
                        coef = coef[int(np.floor(d)) : -int(np.ceil(d))]
                    elif d < 0:
                        raise ValueError(
                            f"Selected scale of {scale} too small."
                        )
                    sxx_out[row_idx] = np.abs(coef).astype(np.float32)
            idx_w = end_w

        return freqs_filtered, sxx_out

    @staticmethod
    def _cwt_morlet_magnitude_fft_batch(
        sigs_2d: np.ndarray,
        scales_arr: np.ndarray,
        wavelet_name: str,
        sampling_period: float,
        nyquist: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Cross-channel 3D-FFT Continuous Wavelet Transform (`|CWT|`).

        Evaluates `int_psi` and wavelet kernel FFTs once across all `C` equal-
        length channels `(C, N)` and batches `scipy.fft` along `axis=-1`.
        """
        data_2d = np.asarray(sigs_2d, dtype=np.float64)
        n_ch, n_sig = data_2d.shape
        wav = (
            pywt.ContinuousWavelet(wavelet_name)
            if not isinstance(
                wavelet_name, (pywt.ContinuousWavelet, pywt.Wavelet)
            )
            else wavelet_name
        )
        int_psi, x = pywt.integrate_wavelet(wav, precision=12)
        int_psi = (
            np.conj(int_psi) if getattr(wav, "complex_cwt", True) else int_psi
        )
        int_psi = np.asarray(int_psi, dtype=np.complex128)
        x = np.asarray(x, dtype=data_2d.real.dtype)

        scales = np.atleast_1d(scales_arr)
        freqs = pywt.scale2frequency(wav, scales, 12)
        if np.isscalar(freqs):
            freqs = np.array([freqs])
        freqs = freqs / float(sampling_period)

        kept_indices = np.flatnonzero(freqs <= nyquist)
        freqs_filtered = freqs[kept_indices]
        reverse_rows = (
            len(freqs_filtered) > 1 and freqs_filtered[0] > freqs_filtered[-1]
        )
        if reverse_rows:
            freqs_filtered = freqs_filtered[::-1]

        n_kept = len(kept_indices)
        sxx_batch = np.empty((n_ch, n_kept, n_sig), dtype=np.float32)
        step = x[1] - x[0]
        x_span = x[-1] - x[0]

        wav_items = []
        for pos, i_sc in enumerate(kept_indices):
            scale = float(scales[i_sc])
            j = (np.arange(scale * x_span + 1) / (scale * step)).astype(int)
            if j[-1] >= int_psi.size:
                j = j[j < int_psi.size]
            int_psi_scale = int_psi[j][::-1]
            size_scale = next_fast_len(n_sig + int_psi_scale.size - 1)
            row_idx = (n_kept - 1 - pos) if reverse_rows else pos
            wav_items.append((size_scale, scale, int_psi_scale, row_idx))

        size_scale0 = -1
        fft_data: np.ndarray = np.empty((n_ch, 0), dtype=np.complex128)
        idx_w = 0
        max_batch = max(2, min(12, 32 // max(1, n_ch)))
        while idx_w < n_kept:
            sz = wav_items[idx_w][0]
            end_w = idx_w + 1
            while (
                end_w < n_kept
                and wav_items[end_w][0] == sz
                and (end_w - idx_w) < max_batch
            ):
                end_w += 1
            if sz != size_scale0:
                fft_data = np.asarray(sp_fft(data_2d, n=sz, axis=-1))
                size_scale0 = sz
            b_len = end_w - idx_w
            wav_batch = np.zeros((b_len, sz), dtype=np.complex128)
            for k_b in range(b_len):
                w_arr = wav_items[idx_w + k_b][2]
                wav_batch[k_b, : w_arr.size] = w_arr
            fft_wav = np.asarray(sp_fft(wav_batch, axis=-1, overwrite_x=True))
            prod_3d = fft_data[:, np.newaxis, :] * fft_wav[np.newaxis, :, :]
            conv_3d = np.asarray(sp_ifft(prod_3d, axis=-1, overwrite_x=True))
            for k_b in range(b_len):
                _, scale, int_psi_scale, row_idx = wav_items[idx_w + k_b]
                conv = conv_3d[:, k_b, : n_sig + int_psi_scale.size - 1]
                coef = -np.sqrt(scale) * np.diff(conv, axis=-1)
                d = (coef.shape[-1] - n_sig) / 2.0
                if d > 0:
                    coef = coef[:, int(np.floor(d)) : -int(np.ceil(d))]
                elif d < 0:
                    raise ValueError(f"Selected scale of {scale} too small.")
                sxx_batch[:, row_idx, :] = np.abs(coef).astype(np.float32)
            idx_w = end_w

        return freqs_filtered, sxx_batch

    @classmethod
    def prepare_brainsense_timedomain_scalogram(  # pylint: disable=invalid-name
        cls,
        td_plot_data,
        wavelet: str = "cmor",
        B: float = 1.0,
        C: float = 6.0,
        interval=0,
        target_band: tuple[float, float] = (13.0, 30.0),
    ) -> list:
        """Compute gap-aware Morlet CWT scalograms for 250 Hz BrainSense LFP.

        Evaluates Continuous Wavelet Transform (CWT) magnitude matrices
        (`|CWT|`, µV) from `1 Hz` up to `min(100 Hz, Nyquist)` on 250 Hz
        TimeDomain LFP signals (µV) via row-streaming FFT convolution:
          - **Tier 1 Cache**: Caches unsmoothed `(f, t, sxx_raw)` keyed by
            `(signal, wavelet, B, C)` so UI smoothing (`interval`) or palette
            updates never recompute wavelet convolutions.
          - **Tier 2 Cache**: Caches Gaussian-smoothed `Sxx` and locates the
            empirical `target_band` peak (Hz) from squared wavelet power.
          - **Gap Awareness**: Evaluates CWT independently per contiguous
            gap-free segment (preventing cross-gap wavelet cone-of-influence
            bleeding) and inserts `NaN` columns across hardware packet gaps on
            true wall-clock time `t` (s).

        Args:
            td_plot_data (list): List of TimeDomain record dicts containing
                250 Hz LFP `TimeDomainData` (µV), `SampleRateInHz` (Hz), and gap
                metadata.
            wavelet: PyWavelets continuous wavelet family name (`"cmor"` builds
                complex Morlet `cmor{B}-{C}`).
            B: Complex Morlet time-decay bandwidth parameter (`cmorB-C`).
            C: Complex Morlet center frequency parameter (`cmorB-C`, cycles).
            interval (float | int): Temporal Gaussian smoothing strength (`0`
                disables smoothing; positive values apply
                `sigma = (0.5, interval/10)`).
            target_band: Tuple `(low_hz, high_hz)` in Hz used to identify the
                empirical peak frequency (`default (13.0, 30.0)`).

        Returns:
            List of per-channel scalogram dicts containing `key`, `channel`,
            `f` (Hz), `t` (s), `Sxx` (`|CWT|` magnitude in µV), `wavelet`,
            `sample_rate` (Hz), `beta_peak_hz` (Hz), `target_band_hz`, and
            hardware `gap_windows` / `concatenated_seams_sec` metadata.
        """
        tgt_band = (float(target_band[0]), float(target_band[1]))
        wavelet_name = f"cmor{B}-{C}" if wavelet == "cmor" else wavelet

        # Pre-batch uncached gap-free channels sharing (N, fs) for 3D-FFT CWT
        cwt_batches: dict[
            tuple[int, float], list[tuple[tuple, np.ndarray]]
        ] = {}
        for rec_pre in td_plot_data:
            for ch_pre, obj_pre in rec_pre.items():
                if ch_pre == "key" or not isinstance(obj_pre, dict):
                    continue
                cd_pre = obj_pre.get("TimeDomainData")
                fs_pre = cls.safe_sample_rate_hz(
                    obj_pre.get("SampleRateInHz"), default=0.0
                )
                if cd_pre is None or fs_pre <= 0.0:
                    continue
                arr_pre = cls.safe_float_signal_array(cd_pre)
                if not arr_pre.any() or not np.all(np.isfinite(arr_pre)):
                    continue
                seg_pre = cls.compute_timedomain_segments_and_gaps(obj_pre)
                if seg_pre.get("gaps") and not obj_pre.get("ConcatenateGaps"):
                    continue
                fp_pre = cls._signal_cache_fingerprint(arr_pre, fs_pre)
                rk_pre = (
                    fp_pre,
                    str(wavelet_name),
                    round(float(B), 4),
                    round(float(C), 4),
                )
                if cls._cache_get(cls._RAW_SCALOGRAM_CACHE, rk_pre) is None:
                    cwt_batches.setdefault(
                        (int(arr_pre.size), fs_pre), []
                    ).append((rk_pre, arr_pre))

        for (n_b, fs_b), b_items in cwt_batches.items():
            if len(b_items) < 2:
                continue
            try:
                nyq_b = fs_b / 2.0
                des_f = np.linspace(1.0, min(100.0, nyq_b), 200)
                sc_b = (float(C) * fs_b) / des_f
                mat_b = np.vstack([a for _, a in b_items])
                f_b, sxx_3d = cls._cwt_morlet_magnitude_fft_batch(
                    mat_b, sc_b, wavelet_name, 1.0 / fs_b, nyq_b
                )
                t_b = np.arange(n_b) / fs_b
                for row_i, (rk_i, _) in enumerate(b_items):
                    sxx_i = sxx_3d[row_i]
                    sxx_f64 = np.asarray(sxx_i, dtype=np.float64)
                    mp_i = np.nanmean(sxx_f64 * sxx_f64, axis=1, keepdims=True)
                    cls._cache_put(
                        cls._RAW_SCALOGRAM_CACHE,
                        rk_i,
                        (f_b, t_b, sxx_i, mp_i),
                    )
            except (ValueError, TypeError, RuntimeError):
                pass

        scalogram_results = []
        for record in td_plot_data:
            key = record.get("key")
            for channel in record:
                if channel == "key":
                    continue
                ch_obj = record[channel]
                if not isinstance(ch_obj, dict):
                    continue
                channel_data = ch_obj.get("TimeDomainData")
                fs = cls.safe_sample_rate_hz(
                    ch_obj.get("SampleRateInHz"), default=0.0
                )
                if channel_data is None or fs <= 0.0:
                    continue
                sample_rate = fs
                data = cls.safe_float_signal_array(channel_data)
                if not data.any():
                    continue

                nyquist = fs / 2.0
                desired_freqs = np.linspace(1.0, min(100.0, nyquist), 200)
                scales_arr = (float(C) * fs) / desired_freqs

                seg_info = cls.compute_timedomain_segments_and_gaps(ch_obj)
                gaps = seg_info.get("gaps", [])
                concat_gaps = bool(ch_obj.get("ConcatenateGaps", False))
                lead_off = (
                    0.0
                    if concat_gaps
                    else cls._channel_reconstructed_lead_offset_s(ch_obj)
                )
                concat_seams = (
                    ch_obj.get("ConcatenatedSeamsSec", [])
                    if isinstance(ch_obj.get("ConcatenatedSeamsSec"), list)
                    else []
                )

                if gaps and not concat_gaps:
                    sig_fp = cls._signal_cache_fingerprint(data, fs)
                    seg_spec = tuple(
                        (
                            int(s["sample_start"]),
                            int(s["sample_end"]),
                            round(lead_off + float(s["wall_start_s"]), 6),
                        )
                        for s in seg_info.get("segments", [])
                    )
                    gap_spec = tuple(
                        (
                            round(
                                lead_off + float(g.get("wall_start_s", 0.0)), 6
                            ),
                            round(
                                lead_off + float(g.get("wall_end_s", 0.0)), 6
                            ),
                            round(float(g.get("missing_s", 0.0)), 6),
                            round(
                                float(
                                    g.get(
                                        "inter_gap_s", g.get("missing_s", 0.0)
                                    )
                                ),
                                6,
                            ),
                            str(g.get("type", "")),
                            str(g.get("rec_label", "")),
                            str(g.get("short_time", "")),
                            int(g.get("missing_packets", 1)),
                        )
                        for g in gaps
                    )
                    gap_raw_key = (
                        "gapped",
                        sig_fp,
                        str(wavelet_name),
                        round(float(B), 4),
                        round(float(C), 4),
                        seg_spec,
                        gap_spec,
                    )
                    cached_gap = cls._cache_get(
                        cls._RAW_SCALOGRAM_CACHE, gap_raw_key
                    )
                    if cached_gap is not None:
                        (
                            freqs_filtered,
                            t,
                            sxx_raw,
                            gap_windows,
                            seg_col_spans,
                            mean_pow_col,
                        ) = cached_gap
                    else:
                        freqs_filtered = None
                        t_parts = []
                        sxx_raw_parts = []
                        gap_windows = []
                        seg_col_spans = []
                        col_cursor = 0

                        for idx_s, seg in enumerate(
                            seg_info.get("segments", [])
                        ):
                            s_data = data[
                                seg["sample_start"] : seg["sample_end"]
                            ]
                            if len(s_data) >= 8:
                                try:
                                    f_seg, sxx_seg = (
                                        cls._cwt_morlet_magnitude_fft(
                                            s_data,
                                            scales_arr,
                                            wavelet_name,
                                            1.0 / fs,
                                            nyquist,
                                        )
                                    )
                                except (ValueError, TypeError, RuntimeError):
                                    continue
                                freqs_filtered = f_seg
                                t_seg = (
                                    lead_off
                                    + float(seg["wall_start_s"])
                                    + np.arange(len(s_data), dtype=float) / fs
                                )
                                t_parts.append(t_seg)
                                sxx_raw_parts.append(sxx_seg)
                                seg_col_spans.append(
                                    (col_cursor, col_cursor + sxx_seg.shape[1])
                                )
                                col_cursor += sxx_seg.shape[1]

                            if idx_s < len(gaps) and freqs_filtered is not None:
                                g = gaps[idx_s]
                                g_ws = lead_off + float(g["wall_start_s"])
                                g_we = lead_off + float(g["wall_end_s"])
                                if float(g.get("missing_s", 0.0)) > 0.0:
                                    n_gap = max(
                                        2, int(round(g["missing_s"] * fs))
                                    )
                                    t_g = np.linspace(
                                        g_ws,
                                        g_we,
                                        n_gap,
                                        endpoint=False,
                                    )
                                    nan_cols = np.full(
                                        (len(freqs_filtered), n_gap),
                                        np.nan,
                                        dtype=np.float32,
                                    )
                                    t_parts.append(t_g)
                                    sxx_raw_parts.append(nan_cols)
                                    col_cursor += n_gap
                                rec_lbl = str(
                                    g.get("rec_label", "Next Rec") or "Next Rec"
                                )
                                short_t = str(g.get("short_time", "") or "")
                                inter_g_s = float(
                                    g.get(
                                        "inter_gap_s", g.get("missing_s", 0.0)
                                    )
                                )
                                if g["type"] == "recording_stitch":
                                    label = (
                                        f"{rec_lbl} Start "
                                        f"({short_t}, +{inter_g_s:.2f}s "
                                        "inter-rec pause)"
                                        if short_t
                                        else f"{rec_lbl} Start "
                                        f"(+{inter_g_s:.2f}s inter-rec pause)"
                                    )
                                elif g["type"] == "stim_switch":
                                    label = (
                                        "Stim-Switch Blanking "
                                        f"({g['missing_s']:.2f}s)"
                                    )
                                else:
                                    label = (
                                        "Dropped Packets "
                                        f"({g['missing_packets']} pkt, "
                                        f"{g['missing_s']:.2f}s)"
                                    )
                                gap_windows.append(
                                    {
                                        "t_start": g_ws,
                                        "t_end": g_we,
                                        "wall_start_s": g_ws,
                                        "wall_end_s": g_we,
                                        "missing_s": g["missing_s"],
                                        "inter_gap_s": inter_g_s,
                                        "missing_packets": int(
                                            g.get("missing_packets", 1)
                                        ),
                                        "type": g["type"],
                                        "kind": g["type"],
                                        "label": label,
                                        "rec_label": (
                                            rec_lbl
                                            if g["type"] == "recording_stitch"
                                            else ""
                                        ),
                                        "short_time": (
                                            short_t
                                            if g["type"] == "recording_stitch"
                                            else ""
                                        ),
                                    }
                                )

                        if freqs_filtered is None or not t_parts:
                            continue
                        t = np.concatenate(t_parts)
                        sxx_raw = np.concatenate(sxx_raw_parts, axis=1)
                        sxx_f64 = np.asarray(sxx_raw, dtype=np.float64)
                        mean_pow_col = np.nanmean(
                            sxx_f64 * sxx_f64, axis=1, keepdims=True
                        )
                        cls._cache_put(
                            cls._RAW_SCALOGRAM_CACHE,
                            gap_raw_key,
                            (
                                freqs_filtered,
                                t,
                                sxx_raw,
                                gap_windows,
                                tuple(seg_col_spans),
                                mean_pow_col,
                            ),
                        )

                    if interval and int(interval) > 1:
                        sm_key = (gap_raw_key, int(interval))
                        cached_gap_sm = cls._cache_get(
                            cls._SMOOTHED_SCALOGRAM_CACHE, sm_key
                        )
                        if cached_gap_sm is not None:
                            sxx_mat = cached_gap_sm
                        else:
                            sxx_mat = sxx_raw.copy()
                            sig_hw = (0.5, float(interval) / 10.0)
                            for c0, c1 in seg_col_spans:
                                if (c1 - c0) > 1:
                                    sxx_mat[:, c0:c1] = gaussian_filter(
                                        sxx_raw[:, c0:c1], sigma=sig_hw
                                    )
                            cls._cache_put(
                                cls._SMOOTHED_SCALOGRAM_CACHE, sm_key, sxx_mat
                            )
                        smooth_str = " (Smoothed)"
                    else:
                        sxx_mat = sxx_raw
                        smooth_str = ""
                else:
                    gap_windows = []
                    sig_fp = cls._signal_cache_fingerprint(data, fs)
                    raw_key = (
                        sig_fp,
                        str(wavelet_name),
                        round(float(B), 4),
                        round(float(C), 4),
                    )

                    cached_scal = cls._cache_get(
                        cls._RAW_SCALOGRAM_CACHE, raw_key
                    )
                    if cached_scal is not None:
                        freqs_filtered, t_rel, sxx_raw, mean_pow_col = (
                            cached_scal
                        )
                    else:
                        try:
                            freqs_filtered, sxx_raw = (
                                cls._cwt_morlet_magnitude_fft(
                                    data,
                                    scales_arr,
                                    wavelet_name,
                                    1.0 / sample_rate,
                                    nyquist,
                                )
                            )
                        except (ValueError, TypeError, RuntimeError):
                            continue

                        t_rel = np.arange(len(data)) / sample_rate
                        sxx_f64 = np.asarray(sxx_raw, dtype=np.float64)
                        mean_pow_col = np.nanmean(
                            sxx_f64 * sxx_f64, axis=1, keepdims=True
                        )
                        cls._cache_put(
                            cls._RAW_SCALOGRAM_CACHE,
                            raw_key,
                            (freqs_filtered, t_rel, sxx_raw, mean_pow_col),
                        )
                    t = t_rel + lead_off

                    if interval and int(interval) > 1:
                        sm_key = (raw_key, int(interval))
                        cached_scal_sm = cls._cache_get(
                            cls._SMOOTHED_SCALOGRAM_CACHE, sm_key
                        )
                        if cached_scal_sm is not None:
                            sxx_mat = cached_scal_sm
                        else:
                            sxx_mat = gaussian_filter(
                                sxx_raw, sigma=(0.5, float(interval) / 10.0)
                            )
                            cls._cache_put(
                                cls._SMOOTHED_SCALOGRAM_CACHE, sm_key, sxx_mat
                            )
                        smooth_str = " (Smoothed)"
                    else:
                        sxx_mat = sxx_raw
                        smooth_str = ""

                beta_peak_hz = cls._extract_empirical_beta_peak_hz(
                    freqs_filtered,
                    mean_pow_col,
                    target_band=tgt_band,
                )

                scalogram_results.append(
                    {
                        "key": key,
                        "channel": channel,
                        "rec_label": str(ch_obj.get("RecLabel", "") or ""),
                        "f": freqs_filtered,
                        "t": t,
                        "Sxx": sxx_mat,
                        "wavelet": wavelet_name,
                        "smooth_str": smooth_str,
                        "sample_rate": sample_rate,
                        "beta_peak_hz": beta_peak_hz,
                        "empirical_beta_peak_hz": beta_peak_hz,
                        "target_band_hz": tgt_band,
                        "gap_windows": gap_windows,
                        "concatenated_seams_sec": concat_seams,
                        "stitched_recording_starts": (
                            ch_obj.get("StitchedRecordingStarts", [])
                            if isinstance(
                                ch_obj.get("StitchedRecordingStarts"), list
                            )
                            else []
                        ),
                        "short_segments": [],
                    }
                )
        return scalogram_results
