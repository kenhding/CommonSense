# `dsp.time_frequency`

Gap-safe Short-Time Fourier Transform (`STFT`) spectrograms and segment-isolated Complex Morlet Wavelet (`CWT`) scalograms.

```python
from dsp.time_frequency import TimeFrequencyProcessor
```

## Classes

<div class="cs-autosummary" markdown>

| Class | Description |
|---|---|
| [`TimeFrequencyProcessor`](../generated/dsp.time_frequency.TimeFrequencyProcessor.md) | Gap-aware STFT spectrogram and FFT Morlet CWT scalogram processor. |

</div>

## Time-Frequency Spectrogram & Scalogram Methods

<div class="cs-autosummary" markdown>

| Function / Method | Description |
|---|---|
| [`TimeFrequencyProcessor.prepare_brainsense_timedomain_spectrogram`](../generated/dsp.time_frequency.TimeFrequencyProcessor.prepare_brainsense_timedomain_spectrogram.md) | Compute gap-aware STFT spectrograms for 250 Hz BrainSense LFP data. |
| [`TimeFrequencyProcessor.prepare_brainsense_timedomain_scalogram`](../generated/dsp.time_frequency.TimeFrequencyProcessor.prepare_brainsense_timedomain_scalogram.md) | Compute gap-aware Morlet CWT scalograms for 250 Hz BrainSense LFP. |

</div>
