# `dsp.pac_cfc`

基于 Tort KL 调制指数的一维滑动窗跨频耦合（`PAC`/`PPC`/`AAC`）与二维替代数据归一化共调制谱引擎。

```python
from dsp.pac_cfc import PacCfcProcessor
```

## 核心类

<div class="cs-autosummary" markdown>

| 类名 | 功能简述 |
|---|---|
| [`PacCfcProcessor`](../generated/dsp.pac_cfc.PacCfcProcessor.md) | Sliding-window PAC/PPC/AAC and 2D surrogate-normalized PAC processor. |

</div>

## 一维动态跨频耦合与二维共调制谱方法

<div class="cs-autosummary" markdown>

| 函数 / 方法 | 功能简述 |
|---|---|
| [`PacCfcProcessor.prepare_brainsense_timedomain_cfc`](../generated/dsp.pac_cfc.PacCfcProcessor.prepare_brainsense_timedomain_cfc.md) | Compute time-resolved cross-frequency coupling (PAC, PPC, or AAC). |
| [`PacCfcProcessor.prepare_2d_pac_comodulogram`](../generated/dsp.pac_cfc.PacCfcProcessor.prepare_2d_pac_comodulogram.md) | Compute 2D cross-frequency comodulograms (PAC, PPC, or AAC). |

</div>
