# `LFP Timeline` 与自适应脑深部电刺激（`aDBS`）

**`LFP Timeline`**（即 **`Chronic LFP Timeline`**，居家慢性 LFP 时间轴）模块专门用于分析患者在院外居家数周至数月期间，由 Medtronic（美敦力）Percept™ 神经刺激器连续记录的 **10 分钟 `LFPTrendLogs`**、**同步刺激幅值（`mA`）轨迹**、**患者手持器标记事件** 以及 **`LfpFrequencySnapshotEvents`**（患者事件频谱快照）。

---

## 1. 双侧 10 分钟 LFP 功率与刺激幅值时间轴

针对左、右两侧大脑半球，CommonSense 通过紧凑的 **五栏式时间轴工作台工具栏**（涵盖 `时间范围 / 记录片段`、`时间窗口`、`数据过滤`、`临床事件标记` 与 `图层与平滑`），将慢性局部场电位（LFP）频段功率（**`Percept LFP LSB / a.u.`**，在临床医师选定的 `FOI ± 2.5 Hz` 共 `5 Hz` 窄带内对 FFT 频点求和，其中 **`1 LSB ≈ 0.01 µV²`**；Medtronic plc, `UC202012929dEN`; Thenaisie et al., 2021）与同步输出的刺激电流（`mA`）及已程控治疗组（`Groups A–D`）精确对齐：

- **断层感知纵向绘图与多日空白折叠：** 跨随访读取间隔（默认会话间隔阈值 `> 4.0 h`）通过显式 `NaN` / `None` 间断标记自然断开，避免产生误导性的跨月直线连接；开启 **图层与平滑 -> `折叠多日无记录间隔 (>48h)`** 可将两次随访间长达数月的停录空白紧凑压缩在同一横轴上。
- **固件屏蔽数值剔除与异常值保护：** 自动剔除刺激消隐、放大器饱和、充电或单侧感知期间由固件写入的屏蔽或超量程采样点（`< 0`、`4,294,967,295` 或 `71,582,788`；Medtronic plc, `UC202012929dEN`, 第 22 页）；同时 **`数据过滤`** 支持按日期范围裁剪及可选的 **`1.5× IQR` 异常值围栏**，在抑制瞬态体动伪迹尖峰的同时完整保留真实的剂末期（Wearing-Off）功率攀升。
- **滚动趋势线与图层开关：** 在 **`图层与平滑`** 中可直接开关 **`24h` 滚动趋势线**、**`上 / 下 LFP 阈值`**（*Upper / Lower LFP Thresholds*）、**`显示自适应刺激幅值上下限（Imin / Imax）`**（按需在闭环 `aDBS` 激活区间于刺激幅值子图及分期对比中叠加随程控变更阶梯跳变的 `I_max(t)` 上限与 `I_min(t)` 下限参考线）、刺激幅值子图以及底部的交互式 **`底部时间轴缩略滑块（Timeline scrubber）`**。

### 开环 `cDBS` 与 `双阈值 aDBS` 疗程自动识别

患者常在门诊（`GroupHistory`）或院外居家使用患者手持程控器在 **连续脑深部电刺激（`cDBS`）** 与 **自适应脑深部电刺激（`aDBS`）** 之间切换。CommonSense 会在每一个 10 分钟时间戳精确解析当时实际生效的治疗模式：

| 激活治疗状态 | 时间轴视觉编码 | 临床电生理含义 |
|---|---|---|
| **激活闭环 `aDBS`（`单阈值` 或 `双阈值`）** | 柔和临床浅蓝底色（`#E8F0FE`）+ 翠绿色虚线 **上阈值（`P_high`, `#047857`）** 与青绿色点状 **下阈值（`P_low`, `#0D9488`）** 边界 + 动态 `mA` 电流轨迹 | 闭环控制器正根据 LFP 频段功率在 I<sub>min</sub> 与 I<sub>max</sub> 之间动态自适应调节刺激电流（左侧 `#0B57D0` / 右侧 `#BE123C` 滚动趋势线）。 |
| **纯开环 `cDBS`（或院外居家 `cDBS` 回退）** | 无底色白色背景 + 自动隐藏 `aDBS` 阈值参考线 + 平坦恒定的 `mA` 电流轨迹 | 刺激器正在输送固定的开环恒定电流（例如基线 `cDBS` 导入期，或患者出现异动症后主动回退至恒流模式）。 |
| **折叠的跨随访未记录间隔（`> 48 h`）** | 中性冷灰底色带（`#F1F5F9`）配浅灰虚线边界（`#94A3B8`） | 将门诊随访之间的未记录停顿期与激活的浅蓝色闭环 `aDBS` 疗程在视觉上清晰区分。 |
| **跨随访 `FOI` 或感知触点重编程** | 垂直虚线疗程边界 + **感知重编程提示横幅（Sensing Reprogramming Banner）** | 提醒临床医师两次随访间更改了双极感知配对（如 `0–3 -> 1–3`）或中心频率（`FOI Hz`），因此分界线前后的原始 `a.u.` 幅值绝不可直接等同比较。 |

<figure class="cs-figure">
  <div class="cs-figure__canvas">
    <img src="../../../assets/figures/chronic_adbs_timeline.svg" alt="LFP Timeline 与双阈值自适应脑深部电刺激">
  </div>
  <figcaption>
    <strong>图 1 · 跨随访 10 分钟 LFP 趋势与闭环自适应刺激时间轴。</strong>
    柔和临床浅蓝区域（<code>#E8F0FE</code>）表示激活的 <code>Dual-Threshold aDBS</code>（双阈值闭环刺激）疗程，由翠绿色虚线上阈值（<code>P_high</code>）与青绿色点状下阈值（<code>P_low</code>）Percept™ <code>a.u.</code> 边界限定并伴随动态 <code>mA</code> 电流调节；无底色跨度则代表开环 <code>cDBS</code> 基线或患者主动回退阶段。
  </figcaption>
</figure>

---

## 2. 底部停靠分析透镜栏与双阈值区间驻留率

紧邻慢性时间轴正下方为**底部停靠分析透镜栏（Flush Docked Lens Bar）**（`阈值驻留与电流输出` | `事件前后响应` | `昼夜节律热图` | `事件快照频谱` + `收起面板`），默认保持时间轴主画布清爽，一键切换任一深度分析视图：

- **两步渐进式 `分析时间窗（Analysis Time Window）`：** 支持切换 **`跟随时间轴（Match Timeline）`**（同步当前时间轴缩放/日期范围并自动隔离最近一段激活 `aDBS` 时期）、**`单段记录（Episode）`**、**`aDBS 闭环片段（aDBS Bouts 1..N）`** 或 **`自定义区间（Custom Start → End）`**。
- **实时响应 `阈值来源（Threshold Source）` 切换器与开环 `cDBS` 基线卡：** 可在 **`硬件程控（Hardware IPG）`**（`UpperLfpThreshold` / `LowerLfpThreshold`）、**`患者 aDBS 程控组（Patient aDBS Group）`**（复用其他阶段的硬件阈值作参考）与 **`自定义参考线（Custom Reference）`**（手动静态参考界线）间切换。对于未配置自适应阈值的纯开环 `cDBS` 会话，系统默认停留在 **`未配置（Not Configured）`** 并展示 **`开环刺激 — 尚未配置自适应阈值`** 基线卡片，仅汇报描述性 **日间清醒期 `清醒期 P25` / `清醒期中位数 (P50)`（`IQR`） / `清醒期 P75`** 与 **夜间睡眠中位数变化 `%`**，彻底避免用分位数反向模拟驻留率产生的同义反复。所有非硬件参考叠加（`自定义参考线` 或跨阶段参考）均明确标注为 **历史 LFP 区间分布（仅静态参考叠加，无闭环反馈模型）**，提示调整阈值会改变刺激电流与闭环脑电反馈，不能预测调参后的闭环驻留率。

### 区间驻留率、等高昼夜对比条、可编辑作息与逐点闭环 `mA` 输出耦合

CommonSense 会自动读取 Percept™ JSON 中的 `ProgrammerUtcOffset`，将原始 UTC（`...Z`）时间戳换算为患者当地时钟时间（脱敏或缺失时安全回退为 `UTC`，同时在左侧栏提供带城市名称的 **显示时区** 手动覆盖开关，跨所有模态统一显示日期时间且绝不修改原始 UTC 数据或快照）。在此基础上，系统分别针对 **全天 24 小时**、**日间清醒时段**（默认 `08:00–22:00`）与 **夜间睡眠时段（`22:00–08:00`）** 统计各阈值区间占比，并以 **等高（`11 px`）像素对齐的紧凑双行昼夜堆叠条** 及 **三张区间 KPI 卡片内嵌的 `夜间 XX.X%`** 并列呈现：

1. **高于上阈值（`> P_high`）：** 测得的 LFP 功率高于上阈值（直接型双阈值模式下驱动电流趋向 I<sub>max</sub>）。
2. **位于两阈值之间（`P_low` 至 `P_high`）：** 测得的 LFP 功率处于目标保持区间内（实时双阈值 IPG 控制器保持当前电流恒定 `ΔmA = 0`；Velisar et al., 2019; Stanslaski et al., 2024）。
3. **低于下阈值（`< P_low`）：** 测得的 LFP 功率低于下阈值（驱动电流趋向 I<sub>min</sub>）。

- **可编辑作息时间与受控昼夜 LFP 低谷拟合（`作息时间`）：** 点击工具栏中的 **`作息时间`** 即可手动调整 **`起床时刻`** 与 **`入睡时刻`**（完整支持跨午夜倒班作息），或一键点击 **`从 LFP 曲线估计`** 运行受控循环两态低谷拟合（约束在 **`6–8 小时` 核心睡眠时长** 并报告非参数 `L5` 低谷时刻；`estimate_circadian_sleep_window`，仅在同时满足 `≥ 3` 天、`≥ 18/24` 时钟小时覆盖、`R² ≥ 0.25` 且原始日夜降幅 `≥ 15%` 时采纳，否则保持当前作息不变）。
- **逐点闭环 `mA` 输出耦合、内联微 KDE 分布与多阶段 `I_max(t)` / `I_min(t)` 溯源（`amp_coupling`）：** 针对每一个 10 分钟采样点严格按其当时生效的硬件上下限 `[I_min(t), I_max(t)]` 逐点核算，在卡片内绘制从 `I_min`（左）至 `I_max`（右）的 **清醒期 mA 分布** 内联微 KDE 密度曲线，下方按从左至右顺序展示 **`I_min · 中间 · I_max`** 三段占比并配备 **`?`** 悬停/聚焦说明气泡（清晰注明容差 `τ = max(0.05 mA, 跨度的 5%)` 与 10 分钟均值提示），对比 **日间平均电流** 与 **夜间睡眠电流**（`夜间睡眠 mA 降幅 %`），并客观记录 **输出耦合特征**（`ceiling_latch`、`floor_latch` 或 `mixed_modulation`）。当时间窗跨越临床医生中途下调或上调上下限（如 `I_max: 3.30 → 2.80 mA`）时，徽章显示方向性变更轨迹（`I_min · I_max 3.30 → 2.80 mA`）并附带一行 **分阶段钳位对比（`上下限程控变更：`）**；若真实医院导出 JSON 缺失历史 `GroupHistory` 导致实测电流高于记录上限，系统绝不篡改硬件 `I_max`，而是自动展示 **`上下限溯源提示：`** 安全说明。
- **仅异常触发的中性客观信号特征（`维持区间 ≥ 85%`）与患者感受与临床情境记录：** 横幅提示（**`信号模式：`** 与 **`输出耦合模式：`**）仅陈述客观电生理与硬件输出特征、**不包含任何指令性调参动词**，且不重复堆叠条与 KPI 卡片中已显示的占比数字。**`信号模式：`** 仅在存在非直观异常时显示——纯夜间时间窗（`n_awake = 0`）、实测 `closed_loop_adbs` 且日间维持区间 `≥ 85%`（区分 **死区偏宽 / 调节幅度极小** 与 **10 分钟均值维持区间偏高但存在活跃亚分钟级 `mA` 调节**），或 `< 40 min` 小样本提示。在驻留卡片正下方可展开 **`患者感受与临床情境记录`**，勾选症状标签并填写自由文本备注（随会话快照持久化、导出至 HTML 报告与病历摘要、切换患者自动清空，且严格屏蔽于零隐私错误报告之外）。
- **混合 `cDBS + aDBS` 时间窗分层：** 当所选单段记录或自定义窗口同时跨越开环 `cDBS` 与闭环 `aDBS` 时段（`operating_regime = "mixed_cdbs_adbs"`）时，系统自动汇报 **占空比拆分**（`adbs_duty_cycle_pct`：`Adaptive ON %` vs. `Open-Loop cDBS %`）、纯闭环日间清醒驻留率（`contemporaneous_awake`）以及分层平均电流（**`adbs_awake_mean_ma`** vs. **`cdbs_awake_mean_ma`**），防止恒流 `cDBS` 采样点稀释闭环耦合指标或掩盖 `aDBS` 片段锁死。

!!! tip "时钟昼夜窗口与显示时区"
    默认 `08:00–22:00` 日间窗口（或手动编辑 / LFP 拟合的作息时段）按解析后的本地显示时区（`自动` 读取 `ProgrammerUtcOffset`，或在侧边栏手动选择城市时区）筛选采样点，并不直接等同于多导睡眠监测。请结合患者的睡眠作息、服药时间及临床背景备注综合判读；基线分位数与静态参考叠加仅作描述统计，不构成经验证阈值或闭环预测。

---

## 3. 24 小时昼夜 LFP 热图

在 **`LFP Timeline`** 下方的底部停靠分析透镜栏点击 **`昼夜节律热图`**，即可将跨多日的 `LFPTrendLogs` 折叠映射至 `日期 × 每日时刻（00:00–23:50）` 二维矩阵：

- **排列布局、分箱分辨率与服药时间表控件：** 支持在 **`紧凑模式 — 折叠空白间隔`** 与 **`连续日历网格`** 之间切换，调节时间分辨率（`10`、`15`、`30` 或 `60 min` 时间箱），开关 **`24 小时平均 LFP 与刺激日节律曲线`**，并通过 **`每日服药时刻叠加线 (HH:MM)`** 叠加规律服药时刻标线。
- **昼夜调制指数（`prepare_circadian_actigraphy_heatmap`）：** 在所有有效时间箱上自动计算 **`日间中位数 day_median`（`08:00–20:00`）**、**`夜间中位数 night_median`（`00:00–06:00`）** 以及 **`昼夜相对变化率（% Day–Night Delta）`**（`100 × [Day − Night] / |Night|`；van Rheede et al., *npj Parkinson's Dis.* 2022）。
- **昼夜节律与跨随访阶段 LFP / 刺激电流分布偏移（`compute_circadian_distribution_shifts`）：** 将 `P10–P90` LFP 分位数（`a.u.`）与配对刺激电流分位数（`mA`）跨连续 **随访阶段（`> 24 h` 间隔，日间清醒 `08:00–22:00`）** 及 **5 个可自定义 24 小时昼夜时段（`上午 06–12`、`下午 12–18`、`晚间 18–22`、`夜间 22–06`、`日间清醒 06–22`）** 同轴对比，并自动校核跨阶段感知触点对、`FOI Hz` 及 `64 点` vs. `256 点` FFT 标度兼容性（`scale_compatible`），以区分闭环电流抑制、基线阈值漂移与下午剂末上尾波动。
- **临床判读要点：**
    - 正向的昼夜相对变化率反映了相对于夜间睡眠期抑制的日间生理性 Beta 功率升高（van Rheede et al., 2022），但单纯存在时间节律变化并不足以单独证明患者适合开启 `aDBS`。
    - 平坦或倒置的昼夜分布提示需进一步复核记录信号质量（例如未掩蔽的心电 ECG 伪迹拾取）、电刺激参数、服药时间及睡眠记录；仅凭热图本身无法确定其具体成因。

---

## 4. 事件前后 LFP 响应轨迹（默认 `-30` 至 `+90 min`）

当患者在手持程控器上记录临床事件（例如 **`Medication` / *Medikament*（服药）**、**`Wearing-Off`（剂末现象）**、**`Dyskinesia`（异动症）** 或 **`Tremor`（震颤）**）时：

- CommonSense 会将所有匹配事件的慢性 LFP 轨迹对齐至事件发生时刻（`t = 0 min`），支持自定义观察时间窗（默认 **`-30 至 +90 min`**，另可选 **`-30 至 +60`**、**`-40 至 +120`**、**`-60 至 +180`** 以及完整覆盖 4 小时左旋多巴药效周期的 **`-60 至 +240 min`**）。
- 定量对比 **事件前基线窗（`-10..0 min`）** 与 **事件后观察窗（`+30..+70 min`）** 内的 LFP 功率（Kühn et al., *Eur. J. Neurosci.* 2006; Feldmann et al., *Eur. J. Neurol.* 2021），并提供独立的 **治疗模式分层过滤**（`全部模式`、`仅开环 cDBS` 或 `仅闭环 aDBS`，对应 `regime_filter`）及跨边界全缓冲前后回溯。稳健默认视图绘制跨事件中位数曲线配 **`P25–P75` 四分位阴影区间**，而 `均值 ± 1 SEM` 则展示围绕均值曲线的参数化标准误不确定性（`SD / √N`）。仅凭事件前后的相关数值变化并不能单独确立因果性的药物效应。

---

## 5. 患者事件频谱快照 PSD（`LfpFrequencySnapshotEvents`）

每当患者在 Percept™ 患者端应用上触发标记事件时，神经刺激器都会在芯片端存储感知通道的一帧片上功率谱（`0–96.68 Hz`，单位为 **峰值微伏 `µVp`**，对应 `FFTBinData` 字段；Medtronic plc, `UC202012929dEN`; Thenaisie et al., *J. Neural Eng.* 2021）：

- **按治疗模式自适应兼容的硬件 FFT 分箱：** 在 Percept™ PC（`B35200`）与 Percept™ RC（`B35300`）两代设备上，系统均会自动识别并精准渲染在 **纯感知（Sensing Only）**、**双阈值 `aDBS`** 及 **单阈值反向** 模式下采集的 **`256 点`（`0.98 Hz/bin`，共 `99` 个频点）** 频谱快照，以及在高速 **单阈值 `aDBS`** 模式下采集的 **`64 点`（`3.91 Hz/bin`，共 `25` 个频点）** 频谱快照（Medtronic plc, `UC202012929dEN`, Table 1; Busch et al., *Brain Stimul.* 2024）。
- **多临床状态叠加对比：** 可将多种事件类型（例如 **`Wearing-Off`**、**`Good Motor State`** 与 **`Dyskinesia`**）同图叠加，直观验证当前程控的 `±2.5 Hz` `aDBS` 监测频带（`FOI`）是否准确覆盖状态反应性谱峰，同时避开 `96.68 Hz` 以上的前端抗混叠滚降区。

---

## 6. 慢性时间轴核心参数参考表（`dsp/timeline.py` 与 `PerceptSession`）

| 参数名称 | 默认值 | 单位 / 可选项 | 临床与算法作用 |
|---|---|---|---|
| `gap_threshold_hours` | `0.5`（`4.0 h` 片段切分） | `小时` | 在遥测中断间隔处插入 `NaN` 断点，避免跨缺失数据点绘制虚假直线。 |
| `outlier_threshold` | `None`（开启时为 `1.5`） | `× IQR` | 可选 Tukey `1.5× IQR` 异常值围栏，抑制孤立运动尖峰并保留真实剂末升高。 |
| `awake_hours` | `(8, 22)` | `24 小时制时钟` | 划分日间清醒期（`08:00–22:00`）与互补夜间睡眠期（`22:00–08:00`）驻留率及电流指标。 |
| `lower_pct` / `upper_pct` | `25.0` / `75.0` | `百分位数 (%)` | `propose_adbs_thresholds` 中的描述性基线 LFP 分位点（`P_low` / `P_high`，`Percept LFP a.u.`，非因果）。 |
| `explicit_window` | `False` | `bool` | `False`（`跟随时间轴`）自动隔离最近激活的 `aDBS` 时期；`True`（单段/自定义窗口）启用混合 `cDBS + aDBS` 分层统计。 |
| `bin_minutes` | `10` | `10, 15, 30, 60 min` | `prepare_circadian_actigraphy_heatmap` 的时刻分箱分辨率。 |
| `window_hours` | `06–12, 12–18, 18–22, 22–06, 06–22` | `dict[str, (int, int)]` | `compute_circadian_distribution_shifts` 与面板 `时间窗口` 过滤器中的自定义 24 小时时段边界（`morning`、`afternoon`、`evening`、支持跨午夜的 `night` 及汇总 `awake`）。 |
| `window_min` / `pre_window_min` / `post_window_min` | `(-30, 90)` / `(-10, 0)` / `(30, 70)` | `分钟` | `compute_event_triggered_lfp_response` 的对齐时间窗、基线窗与事件后评估窗。 |
| `regime_filter` | `"all"` | `"all"`, `"cdbs"`, `"adbs"` | 按开环 `cDBS` 与闭环 `aDBS` 状态分层评估事件前后 LFP 响应。 |

---

## 参考文献

1. **Medtronic plc.** *Medtronic Percept™ PC and Percept™ RC Neurostimulators with BrainSense™ Technology: Sensing White Paper.* Medtronic Technical Manual `UC202012929dEN`.
2. **Thenaisie Y, Palmisano C, Canessa A, et al.** (2021). *Towards adaptive deep brain stimulation: clinical and technical notes on a novel commercial device for chronic brain sensing.* **Journal of Neural Engineering**, 18(4), 042002. DOI: [10.1088/1741-2552/ac1d5b](https://doi.org/10.1088/1741-2552/ac1d5b).
3. **Stanslaski S, Summers RLS, Tonder L, et al.** (2024). *Sensing data and methodology from the Adaptive DBS Algorithm for Personalized Therapy in Parkinson's Disease (ADAPT-PD) clinical trial.* **npj Parkinson's Disease**, 10, 174. DOI: [10.1038/s41531-024-00772-5](https://doi.org/10.1038/s41531-024-00772-5).
4. **Neumann WJ, Gilron R, Little S, Tinkhauser G.** (2023). *Adaptive deep brain stimulation: From experimental evidence toward clinical implementation.* **Movement Disorders**, 38(6), 937–948. DOI: [10.1002/mds.29354](https://doi.org/10.1002/mds.29354).
5. **van Rheede JJ, Feldmann LK, Busch JL, et al.** (2022). *Diurnal modulation of subthalamic beta oscillatory power in Parkinson's disease patients during deep brain stimulation.* **npj Parkinson's Disease**, 8(1), 88. DOI: [10.1038/s41531-022-00350-7](https://doi.org/10.1038/s41531-022-00350-7).
6. **Busch JL, Kaplan J, Habets JGV, et al.** (2024). *Single threshold adaptive deep brain stimulation in Parkinson's disease depends on parameter selection, movement state and controllability of subthalamic beta activity.* **Brain Stimulation**, 17(1), 125–133. DOI: [10.1016/j.brs.2024.01.007](https://doi.org/10.1016/j.brs.2024.01.007).
7. **Kühn AA, Kupsch A, Schneider GH, Brown P.** (2006). *Reduction in subthalamic 8–35 Hz oscillatory activity correlates with clinical improvement in Parkinson's disease.* **European Journal of Neuroscience**, 23(7), 1956–1960. DOI: [10.1111/j.1460-9568.2006.04717.x](https://doi.org/10.1111/j.1460-9568.2006.04717.x).
8. **Feldmann LK, Neumann WJ, Krause P, et al.** (2021). *Subthalamic beta band suppression reflects effective neuromodulation in chronic recordings.* **European Journal of Neurology**, 28(7), 2372–2377. DOI: [10.1111/ene.14801](https://doi.org/10.1111/ene.14801).
9. **Velisar A, Syrkin-Nikolau J, Blumenfeld Z, et al.** (2019). *Dual threshold neural closed loop deep brain stimulation in Parkinson disease patients.* **Brain Stimulation**, 12(4), 868–876. DOI: [10.1016/j.brs.2019.02.020](https://doi.org/10.1016/j.brs.2019.02.020).
