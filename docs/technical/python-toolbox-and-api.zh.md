# 无界面 Python 工具箱与智能体函数调用 SDK (`commonsense_dbs`)

CommonSense 同时提供交互式临床 Web 工作站与独立的零界面 Python 工具包（**`commonsense_dbs`**）。针对 **Medtronic Percept™ 全部 10 类 JSON 数据模态**的数据解析、伪迹去噪与临床/信号处理（DSP）算法均可在 Jupyter Notebook、多中心队列批处理脚本以及 LLM/MCP 函数调用智能体中无界面运行——与临床界面共享同一套数学引擎并保证**逐位一致的计算结果**，且全程不导入 `streamlit`、`plotly` 或 `st_aggrid`。

---

## 1. 架构设计与双层安装模式

```mermaid
flowchart TB
    subgraph Consumers["科研批处理与智能体调用方"]
        NB["Jupyter / 队列批处理脚本<br/>import commonsense_dbs as csd"]
        MCP["LLM / MCP 函数调用智能体<br/>ENGINE_TOOL_SCHEMAS + invoke_engine_tool"]
        APP["Streamlit 临床工作站<br/>main.py + controller.py + views/*"]
    end

    subgraph SDK["公共无界面 API 层 (commonsense_dbs/)"]
        INIT["__init__.py (顶层导出)"]
        ENG["engine.py (PerceptSession — 32 个公开接口成员)"]
        TOOLS["tools_api.py (22 个 JSON-Schema 工具 + to_json_safe)"]
    end

    subgraph Core["零 UI 领域与 DSP 核心引擎 (pip install -e .)"]
        MOD["model.py (DataModel: 多随访 JSON 合并、丢包审查、LRU 缓存)"]
        PROC["processor.py + dsp/* (Timeline, Streaming, PATS, PARRM, FOOOF/Bursts, TF, PAC/CFC, MCR v2.1, Impedance)"]
    end

    NB --> INIT --> ENG
    MCP --> TOOLS --> ENG
    ENG --> MOD --> PROC
    APP --> MOD
```

### 双层 Python 包安装（`pyproject.toml`）

| 安装模式 | 命令 | 安装依赖 | 适用环境 |
|---|---|---|---|
| **无界面 Python 工具箱（核心版）** | `pip install -e .` | `numpy`、`scipy`、`pandas`、`PyWavelets`、`fooof`、`matplotlib`（**`0` 个前端/UI 依赖**） | 高性能计算集群（HPC）、Jupyter、多中心队列流水线、MCP 服务端 |
| **交互式临床工作站（完整版）** | `pip install -e ".[ui]"` | 核心版 + `streamlit`、`plotly`、`streamlit-aggrid` | 门诊桌面交互阅片（`streamlit run main.py`） |

!!! tip "严格的零 UI 隔离保证"
    导入并运行 `commonsense_dbs` 绝不会加载 `streamlit`、`plotly` 或 `st_aggrid`（已在 CI 中通过静态 AST 检查及 `sys.modules["streamlit" | "plotly" | "st_aggrid"] = None` 子进程隔离验证）。`model.py` 采用确定性线程安全有界 LRU 缓存（`OrderedDict` + `RLock` + `SHA-256` 波形哈希），无需 `@st.cache_data`。

---

## 2. 端到端科研与智能体应用示例

### 示例 1 · 多中心纵向慢性 `aDBS` 队列批处理流水线
按患者合并多次随访的 Percept™ `.json` 文件，批量量化日间清醒期（`08:00–22:00`）与全天 24 小时双阈值区间驻留率、闭环 `mA` 输出耦合（`I_min`/`I_max` 钳位比例、夜间睡眠 `mA` 降幅、迟滞锁死诊断）及昼夜节律调制指标，并导出为 `pandas.DataFrame`：

```python
from pathlib import Path
import pandas as pd
import commonsense_dbs as csd

cohort_rows = []
for subj_dir in sorted(Path("cohort_exports").glob("sub-*")):
    json_files = sorted(subj_dir.glob("*.json"))
    session = csd.PerceptSession.from_files(json_files)

    res = session.compute_timeline_residency(awake_hours=(8, 22))
    circ = session.compute_circadian_heatmap(bin_minutes=10)

    for hemi, h_res in res["hemispheres"].items():
        awake = h_res.get("daytime_awake") or {}
        amp = h_res.get("amp_coupling") or {}
        c_hemi = (circ["heatmap"].get("hemispheres") or {}).get(hemi, {})
        cohort_rows.append(
            {
                "subject": subj_dir.name,
                "hemisphere": hemi,
                "operating_regime": h_res.get("operating_regime"),
                "adbs_duty_cycle_pct": h_res.get("adbs_duty_cycle_pct"),
                "awake_above_upper_pct": awake.get("pct_above"),
                "awake_in_zone_pct": awake.get("pct_between"),
                "awake_below_lower_pct": awake.get("pct_below"),
                "awake_mean_ma": amp.get("awake_mean_ma"),
                "sleep_reduction_pct": amp.get("sleep_reduction_pct"),
                "latch_state": amp.get("latch_state"),
                "circadian_day_night_delta_pct": c_hemi.get("pct_delta"),
            }
        )

df_cohort = pd.DataFrame(cohort_rows)
df_cohort.to_csv("chronic_adbs_cohort_summary.csv", index=False)
```

### 示例 2 · `250 Hz` 伪迹去噪（`PATS` + `PARRM`）→ `FOOOF`、Beta 簇发、`FOI` 混叠检查与 `2D PAC`
去除左胸囊袋心电 QRS 谐波（`PATS`）与高频刺激折叠混叠（`PARRM`），查看去噪质控指标，并在洁净信号上执行 `FOOOF`（`specparam`）、Tinkhauser Beta 簇发、`FOI` 推荐与 `2D PAC`：

```python
import commonsense_dbs as csd

session = csd.PerceptSession.from_files(
    "demo_data/demo_visit2_titration_calibration.json"
)

recs = session.list_streaming_recordings("BrainSense Streaming")
rec_id = [recs[0]["Recording"]]

cleaned = session.clean_streaming_artifacts(
    modality="BrainSense Streaming",
    recording_indices=rec_id,
    clean_ecg=True,
    clean_stim=True,
)
print("ECG 门控评估:", cleaned["ecg_cleaning"]["gate_summaries"])
print("PARRM 诊断:", cleaned["stim_cleaning"]["diagnostics"])

bursts = session.analyze_streaming_fooof_bursts(
    recording_indices=rec_id,
    target_band=(13.0, 30.0),
    percentile_threshold=75.0,
    clean_ecg=True,
    clean_stim=True,
)
foi = session.recommend_sensing_foi(
    recording_indices=rec_id,
    nominal_stim_rate_hz=130.0,
    clean_ecg=True,
    clean_stim=True,
)
pac_2d = session.compute_pac_comodulogram(
    recording_indices=rec_id,
    phase_range=(13.0, 35.0),
    amp_range=(60.0, 120.0),
    n_surrogates=100,
    clean_ecg=True,
    clean_stim=True,
)
```

### 示例 3 · 术后方向性（`1A–2C`）与环状（`0–3`）触点排序（`MCR v2.1`）及治疗窗融合
评估 6 分段方向性多算法一致性（Behnke 2025、Strelow 2022、Busch 2023 `3/3` 共识）、切换至 `4 Rings (0–3)` 启用实验性归一化 Behnke 环估计扩展（`/2 -> /3` 共识），并与床旁治疗窗（`mA`）融合：

```python
import commonsense_dbs as csd

session = csd.PerceptSession.from_files("demo_data/demo_visit1_mapping.json")

mcr_seg = session.rank_monopolar_contacts(
    method="comparison",
    contact_scope="directional_6",
    feature_mode="fooof_periodic_13_30",
)
left_seg = mcr_seg["hemispheres"]["Left"]
print(
    "6 分段 #1:",
    left_seg["top1_contact"],
    left_seg["agreement"]["presentation_label"],
)

mcr_tw = session.rank_monopolar_contacts(
    method="behnke",
    contact_scope="directional_6",
    feature_mode="fooof_periodic_13_30",
    therapeutic_windows={
        "Left": [
            {"Contact": "1A", "Effect_mA": 1.2, "SE_mA": 4.2},
            {"Contact": "1B", "Effect_mA": 1.8, "SE_mA": 3.6},
        ]
    },
)
print("治疗窗融合:", mcr_tw["hemispheres"]["Left"]["therapeutic_window_fusion"])

mcr_ring = session.rank_monopolar_contacts(
    method="comparison",
    contact_scope="ring_4",
    experimental_extensions_enabled=True,
)
print(
    "4 环一致性:",
    mcr_ring["hemispheres"]["Left"]["agreement"]["presentation_label"],
)
```

### 示例 4 · 诊室阶梯 `mA` 滴定量效曲线与描述性 LFP 基线分位数

```python
import commonsense_dbs as csd

session = csd.PerceptSession.from_files(
    [
        "demo_data/demo_visit2_titration_calibration.json",
        "demo_data/demo_visit3_chronic_adbs.json",
    ]
)

dose_curves = session.compute_streaming_dose_response(target_band=(13.0, 30.0))
for item in dose_curves:
    dr = item["dose_response"]
    if dr.get("has_titration"):
        print(
            item["hemisphere"],
            "I_min:",
            dr.get("i_min_ma"),
            "I_max:",
            dr.get("i_max_ma"),
        )

# 描述性慢性清醒期基线分位数（P25 / P50 / P75 — 仅作历史参考统计，不含闭环模型）
proposal = session.propose_adbs_thresholds(
    lower_pct=25.0, upper_pct=75.0, waking_only=True
)
print(proposal["hemispheres"])
```

### 示例 5 · LLM / MCP 函数调用智能体集成（`ENGINE_TOOL_SCHEMAS`）
将全部 `22` 个确定性信号处理与临床分析工具注册至 OpenAI、Gemini、Anthropic 或 MCP 服务，确保严格的 `allow_nan=False` JSON 序列化与长数组自动预览截断：

```python
import json
import commonsense_dbs as csd

tools = csd.list_engine_tools()  # 22 个严格 JSON-Schema 工具定义

session = csd.PerceptSession.from_files(
    ["demo_data/demo_visit3_chronic_adbs.json"]
)
resp = csd.invoke_engine_tool(
    "compute_event_lfp_response",
    arguments={"event_filter": "Medication", "regime_filter": "adbs"},
    session=session,
    max_array_len=256,
)
payload_json = json.dumps(resp, allow_nan=False)

stateless_resp = csd.invoke_engine_tool(
    "inspect_session",
    arguments={"file_paths": ["demo_data/demo_visit1_mapping.json"]},
)
```

---

## 3. `PerceptSession` 全函数详解与用法指南

以下所有方法均位于 `commonsense_dbs.PerceptSession`（`commonsense_dbs/engine.py`）。

### 3.1 会话加载、硬件元数据、跨随访增量与导出

| 函数 / 属性 | 参数与默认值 | 返回值 | 功能说明与典型用途 |
|---|---|---|---|
| `PerceptSession.from_files(paths)` | `paths: str \| Path \| Sequence[str \| Path]` | `PerceptSession` | 从磁盘加载单个或多个 Percept `.json` 文件，按 `SessionDate` 时间排序并对重叠的 `LFPTrendLogs` 自动去重合并。 |
| `PerceptSession.from_bytes(payloads, file_names=None)` | `payloads: bytes \| Sequence[bytes]`, `file_names=None` | `PerceptSession` | 直接从内存中的 UTF-8 JSON 字节流构建会话对象。 |
| `PerceptSession.from_dicts(payloads, file_names=None)` | `payloads: Mapping \| Sequence[Mapping]`, `file_names=None` | `PerceptSession` | 从已解析的 Python 字典列表构建会话对象。 |
| `session.model` *(属性)* | — | `DataModel` | 访问底层 `DataModel` 实例以进行高级内部查询。 |
| `session.json_data` *(属性)* | — | `dict[str, Any]` | 合并并去重后的完整 Percept JSON 字典。 |
| `session.available_modalities()` | — | `list[str]` | 返回当前会话包含的所有临床数据模态名称列表。 |
| `session.session_summary()` | — | `dict[str, Any]` | 返回 `loaded_files`、`available_modalities`、`patient_info`、`device_info`、`battery_info`、`lead_config`、`session_integrity`（`AbnormalEnd` 与丢包审查）及 `triage_alerts`。 |
| `session.export_merged_json(indent=None)` | `indent: int \| None = None` | `bytes` | 将多随访合并去重后的 Percept JSON 导出为 UTF-8 字节流。 |
| `session.compute_longitudinal_delta()` | — | `dict[str, Any]` | 计算跨随访单极/双极阻抗漂移（`ΔΩ`，`>= 400 Ω` 标记）与刺激参数变化（`mA`、`µs`、`Hz`）。 |
| `session.extract_group_history()` | — | `dict[str, Any]` | 提取 `Group History`（`Groups A–D` 纵向参数、`aDBS` 阈值及保存的 FFT 频谱），返回 `{"records": [...], "spectra": [...]}`。 |
| `session.analyze_impedance()` | — | `dict[str, Any]` | 提取单极阻抗（`Ω`）、双极 `触点 × 触点` 矩阵、多随访轨迹及 `< 250 Ω` / `3,000–4,000 Ω` / `> 4,000 Ω` 分诊标记。 |
| `session.generate_emr_summary(clinician_notes="")` | `clinician_notes: str = ""` | `dict[str, Any]` | 生成纯文本 `"emr_plain_text"` 病历摘要及结构化硬件、阻抗、慢性驻留率与 MCR 章节字典。 |

### 3.2 慢性 `10 分钟` `LFP Timeline`、`aDBS` 驻留率、昼夜节律与事件快照频谱

| 函数 | 参数与默认值 | 返回值 | 功能说明与典型用途 |
|---|---|---|---|
| `session.prepare_timeline(...)` | `selected_dates=None`, `outlier_threshold=None`, `gap_threshold_hours=0.5`, `utc_offset_minutes=None` | `list[dict[str, Any]]` | 提取双侧 10 分钟 `LFPTrendLogs`（`Percept LFP LSB / a.u.`）与同步 `mA` 序列，自动剔除固件删失值（`< 0`、`71,582,788`）并在 `>= gap_threshold_hours` 处插入 `NaN` 断点。 |
| `session.estimate_circadian_sleep_window(...)` | `selected_dates=None`, `utc_offset_minutes=None`, `min_sleep_hours=6`, `max_sleep_hours=8`, `min_days=3` | `dict[str, Any]` | 基于多日 10 分钟 LFP 序列执行带可靠性门控的环形双态睡眠低谷拟合（`reliable`、`awake_hours`、`sleep_start_hour`、`wake_hour`、`r2`、`drop_pct`、`n_days`）。 |
| `session.compute_timeline_residency(...)` | `selected_dates=None`, `custom_thresholds=None`, `awake_hours=(8, 22)`, `x_range=None`, `allowed_intervals=None`, `explicit_window=False` | `dict[str, Any]` | 计算全天 24h、日间清醒期（`08:00–22:00`）与夜间睡眠区间占比（`pct_below`、`pct_between`、`pct_above`）、`adaptive_bouts`、混合 `cDBS + aDBS` 分层占比、`amp_coupling`（`I_min`/`I_max` 钳位率、`sleep_reduction_pct`、`latch_state`）及未配置阈值时的描述性基线分位数（`is_unconfigured_baseline`、`baseline_scope`、`baseline_p25`/`p50`/`p75`/`iqr`）。传入 `custom_thresholds` 仅作静态历史分箱计数（不含闭环反馈模型）。 |
| `session.propose_adbs_thresholds(...)` | `selected_dates=None`, `lower_pct=25.0`, `upper_pct=75.0`, `awake_hours=(8, 22)`, `waking_only=True`, `explicit_window=False` | `dict[str, Any]` | 计算不受夜间睡眠 Beta 下降干扰的日间清醒期描述性基线 LFP 分位数（`P_low`、`P50`、`P_high`，单位 `a.u.`）。仅为历史分布参考统计，不预测调参后的闭环反馈驻留率。 |
| `session.compute_event_lfp_response(...)` | `selected_dates=None`, `event_filter=None`, `window_min=(-30, 90)`, `pre_window_min=(-10, 0)`, `post_window_min=(30, 70)`, `regime_filter="all"` | `dict[str, Any]` | 对齐患者标记事件前后的 LFP 轨迹（支持 `"all"`、`"cdbs"`、`"adbs"` 模式分层）。 |
| `session.compute_circadian_heatmap(...)` | `selected_dates=None`, `bin_minutes=10`, `window_hours=None` | `dict[str, Any]` | 生成 `日期 × 时刻` 昼夜节律矩阵（`day_median`、`night_median`、`% Day–Night Delta`）、`distribution_shifts`（`P10–P90` LFP 与 `mA` 跨阶段/昼夜分布偏移）及双侧 `sensing_epochs`。 |
| `session.extract_frequency_snapshots(...)` | `event_name_filter=None` | `dict[str, Any]` | 提取患者事件触发的片上 `0–96.68 Hz` `LFP Frequency Snapshot Events` 频谱（`µVp`，自动识别 `256-pt` 与 `64-pt` 模式）。 |

### 3.3 `250 Hz` 时域波形提取、伪迹去噪与急性 `2 Hz` 滴定分析

| 函数 | 参数与默认值 | 返回值 | 功能说明与典型用途 |
|---|---|---|---|
| `session.list_streaming_recordings(modality="BrainSense Streaming")` | `modality`（`"BrainSense Streaming"`、`"Indefinite Streaming"`、`"BrainSense Survey"`、`"Calibration Tests"`） | `list[dict[str, Any]]` | 列出从 `1` 编号的 `"Recording"` 索引、时间戳、通道、时长（`s`）、DBS 参数与丢包完整性标记。 |
| `session.preprocess_timedomain(td_data, ...)` | `td_data`, `*, reconstruct_virtual_rings=False`, `clean_ecg=False`, `clean_stim=False`, `stim_freq_hz=None`, `bandpass_hz=None`, `bandpass_order=3`, `crop_sec=None`, `concatenate_gaps=False` | `dict[str, Any]` | 按标准顺序执行：基尔霍夫虚拟环重建 → `PATS` 心电减除 → `PARRM` 刺激伪迹去除 → 零相位 Butterworth 带通滤波 → 时间窗裁剪。 |
| `session.extract_streaming_timedomain(...)` | `modality="BrainSense Streaming"`, `recording_indices=None`, `stitch=False`, `outlier_threshold=None`, + 预处理开关 | `list[dict[str, Any]]` | 提取 `250 Hz` 微伏波形（`µV`），支持多段拼接（保留 `NaN` 丢包边界）及一键 `PATS`/`PARRM` 去噪。 |
| `session.clean_streaming_artifacts(...)` | `modality="BrainSense Streaming"`, `recording_indices=None`, `clean_ecg=True`, `clean_stim=True`, `stim_freq_hz=None`, `bandpass_hz=None`, `crop_sec=None`, `concatenate_gaps=False`, `reconstruct_virtual_rings=False` | `dict[str, Any]` | 一键返回去噪后 `"timedomain_data"` 以及 `"ecg_cleaning"`（`PATS` 三级门控与 R 波统计）和 `"stim_cleaning"`（`PARRM` 刺激周期与 `dB` 衰减量）。 |
| `session.extract_brainsense_lfp(...)` | `recording_indices=None`, `outlier_threshold=None` | `dict[str, Any]` | 提取诊室急性 `2 Hz` / `20 Hz` 片上 `BrainSense LFP`（`LSB / a.u.`）与同步 `mA` 电流轨迹。 |
| `session.compute_streaming_dose_response(...)` | `recording_indices=None`, `target_band=(13.0, 30.0)`, `td_foi_mode="programmed"`, `td_custom_foi_hz=None`, `*, clean_ecg=False`, `clean_stim=False` | `list[dict[str, Any]]` | 基于因果 `3.0 s` 硬件块归属（`>= 6 s` 保底生成平台点；`< 3 秒/档` 扫频按窗口平均 `mA` 分箱为 `◇`）与全样本无偏 `均值 ± SEM`（零平滑）计算量效曲线，并确保 `I_min < I_max`（`上阈值 > 下阈值`）。 |

### 3.4 频谱参数化（`FOOOF`）、Beta 簇发、时频谱、跨频耦合与 `MCR v2.1`

| 函数 | 参数与默认值 | 返回值 | 功能说明与典型用途 |
|---|---|---|---|
| `session.analyze_streaming_fooof_bursts(...)` | `modality="BrainSense Streaming"`, `recording_indices=None`, `freq_range=(1.0, 40.0)`, `target_band=(13.0, 30.0)`, `percentile_threshold=75.0`, `aperiodic_mode="fixed"`, `*, clean_ecg=False`, `clean_stim=False` | `list[dict[str, Any]]` | 拟合中位数 Welch + `FOOOF`（`1/f` 背景与高斯谱峰）并量化 Tinkhauser Hilbert 簇发（`bursts/min`、均值/P90 时长 `ms`、`>= 400 ms` 长簇发占比）。 |
| `session.recommend_sensing_foi(...)` | `modality="BrainSense Streaming"`, `recording_indices=None`, `freq_band=(13.0, 30.0)`, `nominal_stim_rate_hz=None`, `*, clean_ecg=False`, `clean_stim=False` | `list[dict[str, Any]]` | 推荐最优 `±2.5 Hz` Percept 感知中心频率（`FOI Hz`），校验 `SNR >= 1.2 dB` 并排查高频刺激折叠混叠冲突。 |
| `session.compute_spectrogram(...)` | `modality="BrainSense Streaming"`, `recording_indices=None`, `nperseg=256`, `noverlap=192`, `interval=0`, `target_band=(13.0, 30.0)`, `*, clean_ecg=False`, `clean_stim=False` | `list[dict[str, Any]]` | 计算丢包安全的 `STFT` 短时傅里叶时频谱（`250 Hz` 下 `1.024 s` 窗长、`75%` 重叠）。 |
| `session.compute_scalogram(...)` | `modality="BrainSense Streaming"`, `recording_indices=None`, `bandwidth=1.5`, `center_freq=1.0`, `interval=0`, `target_band=(13.0, 30.0)`, `*, clean_ecg=False`, `clean_stim=False` | `list[dict[str, Any]]` | 计算分段隔离的复 Morlet 连续小波变换（`cmor1.5-1.0`）时频尺度谱。 |
| `session.compute_cfc(...)` | `modality="BrainSense Streaming"`, `recording_indices=None`, `low_freq=(13.0, 30.0)`, `high_freq=(60.0, 120.0)`, `n_bins=18`, `method="pac"`, `window_sec=4.0`, `step_sec=0.5`, `*, clean_ecg=False`, `clean_stim=False` | `list[dict[str, Any]]` | 计算一维滑动窗跨频段耦合轨迹（`"pac"`、`"ppc"`、`"aac"`）。 |
| `session.compute_pac_comodulogram(...)` | `modality="BrainSense Streaming"`, `recording_indices=None`, `phase_range=(4.0, 35.0)`, `amp_range=(45.0, 120.0)`, `phase_step=2.0`, `amp_step=5.0`, `n_bins=18`, `n_surrogates=0`, `method="pac"`, `*, clean_ecg=False`, `clean_stim=False` | `dict[str, Any]` | 计算二维 Tort KL 调制指数共调制谱（保留边带带宽 `BW_A >= 2 * f_phase`，支持块移位替代数据 `Z` 分数）。 |
| `session.rank_monopolar_contacts(...)` | `preferred_modality=""`, `method="comparison"`, `feature_mode="fooof_periodic_13_30"`, `custom_band=(13.0, 30.0)`, `*, contact_scope="auto"`, `experimental_extensions_enabled=False`, `selected_extension_protocol_id=""`, `strelow_variant=None`, `clean_ecg=False`, `clean_stim=False`, `therapeutic_windows=None` | `dict[str, Any]` | 完整 MCR v2.1 触点排序：支持 `directional_6`（`/3` 共识）与 `ring_4`（`/2` 或启用实验扩展后 `/3` 共识），返回 `#1`/`#2` 触点、`5%` 分流建议、`0–2`/`1–3` 闭环感知兼容性、窗口稳定性及可选床旁治疗窗融合。 |

---

## 4. `ENGINE_TOOL_SCHEMAS`（`22` 个智能体工具）完整参数表

`commonsense_dbs.ENGINE_TOOL_SCHEMAS`（`commonsense_dbs/tools_api.py`）中的全部 `22` 个工具均支持通过 `invoke_engine_tool(tool_name, arguments, session=..., max_array_len=512)` 进行有状态（传入 `session`）或无状态（传入 `"file_paths"`）调用：

| # | 工具名称 | Schema 参数（除可选 `file_paths` 外） | 对应方法 |
|---|---|---|---|
| 1 | `inspect_session` | *(无)* | `session.session_summary()` |
| 2 | `compute_longitudinal_delta` | *(无)* | `session.compute_longitudinal_delta()` |
| 3 | `extract_group_history` | *(无)* | `session.extract_group_history()` |
| 4 | `compute_timeline_residency` | `awake_start_hour=8`, `awake_end_hour=22`, `explicit_window=False`, `custom_thresholds` | `session.compute_timeline_residency(...)` |
| 5 | `estimate_circadian_sleep_window` | `utc_offset_minutes`, `min_sleep_hours=6`, `max_sleep_hours=8`, `min_days=3` | `session.estimate_circadian_sleep_window(...)` |
| 6 | `propose_adbs_thresholds` | `lower_pct=25.0`, `upper_pct=75.0`, `awake_start_hour=8`, `awake_end_hour=22`, `waking_only=True` | `session.propose_adbs_thresholds(...)` |
| 7 | `compute_event_lfp_response` | `event_filter`, `regime_filter="all"` (`"all" \| "cdbs" \| "adbs"`) | `session.compute_event_lfp_response(...)` |
| 8 | `compute_circadian_heatmap` | `bin_minutes=10`, `window_hours` | `session.compute_circadian_heatmap(...)` |
| 9 | `extract_frequency_snapshots` | `event_name_filter` | `session.extract_frequency_snapshots(...)` |
| 10 | `list_streaming_recordings` | `modality="BrainSense Streaming"`（支持全部 `4` 类 `250 Hz` 模态） | `session.list_streaming_recordings(...)` |
| 11 | `clean_streaming_artifacts` | `modality`, `recording_indices`, `clean_ecg=True`, `clean_stim=True`, `stim_freq_hz`, `bandpass_low_hz`, `bandpass_high_hz`, `crop_start_sec`, `crop_end_sec`, `concatenate_gaps=False`, `reconstruct_virtual_rings=False` | `session.clean_streaming_artifacts(...)` |
| 12 | `extract_brainsense_lfp` | `recording_indices` | `session.extract_brainsense_lfp(...)` |
| 13 | `compute_streaming_dose_response` | `recording_indices`, `band_low_hz=13.0`, `band_high_hz=30.0`, `td_foi_mode="programmed"`, `td_custom_foi_hz`, `clean_ecg=False`, `clean_stim=False` | `session.compute_streaming_dose_response(...)` |
| 14 | `recommend_sensing_foi` | `modality`, `recording_indices`, `band_low_hz=13.0`, `band_high_hz=30.0`, `nominal_stim_rate_hz`, `clean_ecg=False`, `clean_stim=False` | `session.recommend_sensing_foi(...)` |
| 15 | `analyze_streaming_fooof_bursts` | `modality`, `recording_indices`, `band_low_hz=13.0`, `band_high_hz=30.0`, `percentile_threshold=75.0`, `clean_ecg=False`, `clean_stim=False` | `session.analyze_streaming_fooof_bursts(...)` |
| 16 | `compute_spectrogram` | `modality`, `recording_indices`, `nperseg=256`, `noverlap=192`, `band_low_hz=13.0`, `band_high_hz=30.0`, `clean_ecg=False`, `clean_stim=False` | `session.compute_spectrogram(...)` |
| 17 | `compute_scalogram` | `modality`, `recording_indices`, `bandwidth=1.5`, `center_freq=1.0`, `band_low_hz=13.0`, `band_high_hz=30.0`, `clean_ecg=False`, `clean_stim=False` | `session.compute_scalogram(...)` |
| 18 | `compute_cfc` | `modality`, `recording_indices`, `method="pac"`, `window_sec=4.0`, `step_sec=0.5`, `clean_ecg=False`, `clean_stim=False` | `session.compute_cfc(...)` |
| 19 | `compute_pac_comodulogram` | `modality`, `recording_indices`, `method="pac"`, `n_surrogates=0`, `clean_ecg=False`, `clean_stim=False` | `session.compute_pac_comodulogram(...)` |
| 20 | `rank_monopolar_contacts` | `preferred_modality=""`, `method="comparison"`, `feature_mode="fooof_periodic_13_30"`, `contact_scope="auto"`, `experimental_extensions_enabled=False`, `strelow_variant`, `clean_ecg=False`, `clean_stim=False`, `therapeutic_windows` | `session.rank_monopolar_contacts(...)` |
| 21 | `analyze_impedance` | *(无)* | `session.analyze_impedance()` |
| 22 | `generate_emr_summary` | `clinician_notes=""` | `session.generate_emr_summary(...)` |

---

## 5. 无状态底层 NumPy 数组信号处理（无需 Percept JSON）

对于外部采集的 LFP 信号（如 BrainVision、EDF、NWB 或自定义 NumPy 数组），可直接从 `commonsense_dbs` 调用无状态底层 DSP 模块：

```python
import numpy as np
from commonsense_dbs import (
    DataProcessor,
    fooof_analyzer,
    pats,
    stim_artifact_remover,
)

fs = 250.0
raw_lfp_uv = np.random.default_rng(42).normal(0.0, 5.0, size=15000)

gate = pats.preflight_ecg_gate(raw_lfp_uv, fs=fs)
pats_out = pats.run_pats(raw_lfp_uv, gate["r_peaks"], fs=fs)
parrm_out = stim_artifact_remover.run_parrm(
    pats_out["clean_signal"], fs=fs, stim_freq_hz=130.0
)

freqs, psd = fooof_analyzer.compute_robust_welch_psd(
    parrm_out["clean_signal"], fs=fs
)
fit = fooof_analyzer.fit_fooof(freqs, psd, f_range=(2.0, 45.0), opt_model="bic")
bursts = fooof_analyzer.quantify_beta_bursts_and_trends(
    parrm_out["clean_signal"],
    fs=fs,
    target_band=(13.0, 30.0),
    percentile_threshold=75.0,
)

muller_res = DataProcessor.compute_muller_ring_level_estimates(
    {"01": 12.4, "02": 18.1, "03": 9.5, "12": 24.0, "13": 15.2, "23": 8.7},
    lead_model_or_pitch="B33005",
)
```

如需查看全部 `commonsense_dbs`、`dsp` 与 `core` 模块的分模块汇总目录及独立函数详情页，请参阅 [**API 接口参考**](../api/index.md)。
