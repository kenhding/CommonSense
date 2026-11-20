# API 接口参考

以下为 CommonSense 公共 Python 模块总目录。点击任一模块查看**函数与类汇总目录表（Autosummary）**，再点击具体函数或方法即可打开独立的参数、返回值与代码示例页面。端到端科研队列与智能体示例请参阅 [**Python 工具箱与智能体 SDK 指南**](../technical/python-toolbox-and-api.md)。

---

## 1. 无界面 Python 工具箱与智能体 SDK (`commonsense_dbs`)

<div class="cs-autosummary" markdown>

| 模块路径 | 功能概述 | 条目数 |
|---|---|---|
| [`commonsense_dbs.engine`](commonsense_dbs-engine/index.md) | 覆盖全部 10 类 Medtronic Percept JSON 数据模态的无界面会话门面类（`PerceptSession`）。 | `33` |
| [`commonsense_dbs.tools_api`](commonsense_dbs-tools_api/index.md) | 兼容 OpenAI / Gemini / MCP 的 `22` 个 JSON-Schema 工具注册表、调度器与严格 `allow_nan=False` 序列化器。 | `3` |

</div>

---

## 2. 核心数字信号处理引擎模块 (`dsp`)

<div class="cs-autosummary" markdown>

| 模块路径 | 功能概述 | 条目数 |
|---|---|---|
| [`dsp.timeline`](dsp-timeline/index.md) | 慢性 10 分钟 `LFPTrendLogs` 区间驻留率、混合 `cDBS + aDBS` 分层、昼夜节律热图与事件前后响应轨迹引擎。 | `10` |
| [`dsp.streaming`](dsp-streaming/index.md) | `250 Hz` 丢包完整性审查、基尔霍夫虚拟环重建、`PATS`/`PARRM` 编排与阶梯 `mA` 滴定量效引擎。 | `9` |
| [`dsp.pats`](dsp-pats/index.md) | 基于概率自适应模板减除（`PATS`）与 Kalman-RTS 状态空间平滑的心电伪迹去除引擎。 | `6` |
| [`dsp.stim_artifact_remover`](dsp-stim_artifact_remover/index.md) | 基于周期重建的刺激伪迹去除算法（`PARRM`）与窄带折叠混叠峰扫描器。 | `7` |
| [`dsp.fooof_analyzer`](dsp-fooof_analyzer/index.md) | 抗异常值中位数 Welch 功率谱、`1/f` 与高斯谱峰参数化（`FOOOF` / `ms-specparam`）及 Tinkhauser 簇发动力学引擎。 | `4` |
| [`dsp.monopolar_review`](dsp-monopolar_review/index.md) | 方向性（`1A–2C`）与环状（`0–3`）单极触点审查排序（`MCR v2.1`）、多算法共识、`5%` 电流分流与感知 `FOI` 推荐引擎。 | `12` |
| [`dsp.time_frequency`](dsp-time_frequency/index.md) | 丢包安全的短时傅里叶变换（`STFT`）时频谱与分段隔离复 Morlet 连续小波（`CWT`）尺度谱引擎。 | `3` |
| [`dsp.pac_cfc`](dsp-pac_cfc/index.md) | 基于 Tort KL 调制指数的一维滑动窗跨频耦合（`PAC`/`PPC`/`AAC`）与二维替代数据归一化共调制谱引擎。 | `3` |
| [`dsp.device_lead`](dsp-device_lead/index.md) | 单极/双极电极阻抗矩阵（`Ω`）、跨随访阻抗漂移（`ΔΩ`）与无界面纯文本病历摘要生成引擎。 | `4` |

</div>

---

## 3. 摘要报告导出与零隐私诊断 (`core`)

<div class="cs-autosummary" markdown>

| 模块路径 | 功能概述 | 条目数 |
|---|---|---|
| [`core.report_exporter`](core-report_exporter/index.md) | 精简数据集裁剪、可重载 `.json` 会话快照、离线交互式 `.html` 摘要报告及多语言病历参数摘要导出服务。 | `5` |
| [`core.diagnostics`](core-diagnostics/index.md) | 确定性零患者隐私（Zero-PHI）文本脱敏器与飞行记录仪匿名诊断包构建器。 | `2` |

</div>
