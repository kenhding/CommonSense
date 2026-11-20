# `dsp.time_frequency`

丢包安全的短时傅里叶变换（`STFT`）时频谱与分段隔离复 Morlet 连续小波（`CWT`）尺度谱引擎。

```python
from dsp.time_frequency import TimeFrequencyProcessor
```

## 核心类

<div class="cs-autosummary" markdown>

| 类名 | 功能简述 |
|---|---|
| [`TimeFrequencyProcessor`](../generated/dsp.time_frequency.TimeFrequencyProcessor.md) | Gap-aware STFT spectrogram and FFT Morlet CWT scalogram processor. |

</div>

## 时频谱图与小波尺度谱方法

<div class="cs-autosummary" markdown>

| 函数 / 方法 | 功能简述 |
|---|---|
| [`TimeFrequencyProcessor.prepare_brainsense_timedomain_spectrogram`](../generated/dsp.time_frequency.TimeFrequencyProcessor.prepare_brainsense_timedomain_spectrogram.md) | Compute gap-aware STFT spectrograms for 250 Hz BrainSense LFP data. |
| [`TimeFrequencyProcessor.prepare_brainsense_timedomain_scalogram`](../generated/dsp.time_frequency.TimeFrequencyProcessor.prepare_brainsense_timedomain_scalogram.md) | Compute gap-aware Morlet CWT scalograms for 250 Hz BrainSense LFP. |

</div>
