# `dsp.time_frequency`

Lückensichere Kurzzeit-Fourier-Spektrogramme (`STFT`) und segmentisolierte komplexe Morlet-Wavelet-Skalogramme (`CWT`).

```python
from dsp.time_frequency import TimeFrequencyProcessor
```

## Klassen

<div class="cs-autosummary" markdown>

| Klasse | Kurzbeschreibung |
|---|---|
| [`TimeFrequencyProcessor`](../generated/dsp.time_frequency.TimeFrequencyProcessor.md) | Gap-aware STFT spectrogram and FFT Morlet CWT scalogram processor. |

</div>

## Zeit-Frequenz-Spektrogramm- & Skalogramm-Methoden

<div class="cs-autosummary" markdown>

| Funktion / Methode | Kurzbeschreibung |
|---|---|
| [`TimeFrequencyProcessor.prepare_brainsense_timedomain_spectrogram`](../generated/dsp.time_frequency.TimeFrequencyProcessor.prepare_brainsense_timedomain_spectrogram.md) | Compute gap-aware STFT spectrograms for 250 Hz BrainSense LFP data. |
| [`TimeFrequencyProcessor.prepare_brainsense_timedomain_scalogram`](../generated/dsp.time_frequency.TimeFrequencyProcessor.prepare_brainsense_timedomain_scalogram.md) | Compute gap-aware Morlet CWT scalograms for 250 Hz BrainSense LFP. |

</div>
