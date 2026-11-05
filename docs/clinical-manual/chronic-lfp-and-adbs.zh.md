# `LFP Timeline` 与自适应脑深部电刺激（`aDBS`）

**`LFP Timeline`**（即 **`Chronic LFP Timeline`**，居家慢性 LFP 时间轴）模块专门用于分析患者在院外居家数周至数月期间，由 Medtronic（美敦力）Percept™ 神经刺激器连续记录的 **10 分钟 `LFPTrendLogs`**、**同步刺激幅值（`mA`）轨迹**、**患者手持器标记事件** 以及 **`LfpFrequencySnapshotEvents`**（患者事件频谱快照）。

---

## 1. 双侧 10 分钟 LFP 功率与刺激幅值时间轴

针对左、右两侧大脑半球，CommonSense 通过紧凑的 **五栏式时间轴工作台工具栏**（涵盖 `时间范围 / 记录片段`、`时间窗口`、`数据过滤`、`临床事件标记` 与 `图层与平滑`），将慢性局部场电位（LFP）频段功率（**`Percept LFP LSB / a.u.`**，在临床医师选定的 `FOI ± 2.5 Hz` 共 `5 Hz` 窄带内对 FFT 频点求和，其中 **`1 LSB ≈ 0.01 µV²`**；Medtronic plc, `UC202012929dEN`; Thenaisie et al., 2021）与同步输出的刺激电流（`mA`）及已程控治疗组（`Groups A–D`）精确对齐：

- **断层感知纵向绘图与多日空白折叠：** 跨随访读取间隔（默认会话间隔阈值 `> 4.0 h`）通过显式 `NaN` / `None` 间断标记自然断开，避免产生误导性的跨月直线连接；开启 **图层与平滑 -> `折叠多日无记录间隔 (>48h)`** 可将两次随访间长达数月的停录空白紧凑压缩在同一横轴上。
- **固件屏蔽数值剔除与异常值保护：** 自动剔除刺激消隐、放大器饱和、充电或单侧感知期间由固件写入的屏蔽或超量程采样点（`< 0`、`4,294,967,295` 或 `71,582,788`；Medtronic plc, `UC202012929dEN`, 第 22 页）；同时 **`数据过滤`** 支持按日期范围裁剪及可选的 **`1.5× IQR` 异常值围栏**，在抑制瞬态体动伪迹尖峰的同时完整保留真实的剂末期（Wearing-Off）功率攀升。
- **滚动趋势线与图层开关：** 在 **`图层与平滑`** 中可直接开关 **`24h` 滚动趋势线**、**`上 / 下 LFP 阈值`**（*Upper / Lower LFP Thresholds*）、刺激幅值子图以及底部的交互式 **`底部时间轴缩略滑块（Timeline scrubber）`**。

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
    <img src="../../assets/figures/chronic_adbs_timeline.svg" alt="LFP Timeline 与双阈值自适应脑深部电刺激">
  </div>
  <figcaption>
    <strong>图 1 · 跨随访 10 分钟 LFP 趋势与闭环自适应刺激时间轴。</strong>
    柔和临床浅蓝区域（<code>#E8F0FE</code>）表示激活的 <code>Dual-Threshold aDBS</code>（双阈值闭环刺激）疗程，由翠绿色虚线上阈值（<code>P_high</code>）与青绿色点状下阈值（<code>P_low</code>）Percept™ <code>a.u.</code> 边界限定并伴随动态 <code>mA</code> 电流调节；无底色跨度则代表开环 <code>cDBS</code> 基线或患者主动回退阶段。
  </figcaption>
</figure>

---

## 2. 自适应 DBS 阈值区间驻留率与阈值模拟器

该面板紧邻慢性时间轴正下方，用于定量评估闭环控制器的运行状态，并辅助校准 Percept™ **双阈值（Dual-Threshold）** 或 **单阈值（Single-Threshold）** 上下边界：

- **Percept™ JSON 字段映射（`上 / 下 LFP 阈值`）：** 界面中的 **上 / 下 LFP 阈值**（*Upper / Lower LFP Thresholds*，即 `P_high` 与 `P_low`，单位为 `Percept LFP a.u.`）直接对应 Percept™ `.json` 导出文件 `Groups` / `SensingConfig` 双阈值自适应 DBS 配置中的 **`UpperLfpThreshold`** 与 **`LowerLfpThreshold`** 字段。当会话 `.json` 中尚未配置 `UpperLfpThreshold` 与 `LowerLfpThreshold`（例如处于纯开环 `cDBS` 基线感知导入期）时，CommonSense 会自动回退采用 **日间清醒时段（`08:00–22:00`）经验分位数 `P75`（上阈值）与 `P25`（下阈值）** 作为参考边界，避免夜间睡眠期生理性 Beta 功率回落拉偏日间阈值校准。

### 阈值区间驻留率（`全天 24h` vs. `日间清醒时段 08:00–22:00`）

CommonSense 分别针对 **全天 24 小时** 与 **日间清醒时段（默认 `08:00–22:00`）** 独立统计有效 10 分钟采样点在各个阈值区间的占比：

1. **高于上阈值（`> P_high`）：** 测得的 LFP 功率高于当前设定的上阈值。
2. **位于两阈值之间（`P_low` 至 `P_high`）：** 测得的 LFP 功率处于设定的上下阈值区间之内。
3. **低于下阈值（`< P_low`）：** 测得的 LFP 功率低于当前设定的下阈值。

上述百分比描述的是采样记录到的 LFP 功率分布，并不直接等同于临床观察到的药物开/关期状态或生理睡眠。在直接响应型双阈值控制器中，高于上阈值或低于下阈值的功率会分别驱动刺激电流趋向 I<sub>max</sub> 或 I<sub>min</sub>；请结合设备实际激活的程控模式综合判读。

!!! tip "日间时钟过滤（`08:00–22:00`）"
    默认的 `08:00–22:00` 过滤条件仅按当地时钟小时筛选样本，并不会直接检测生理清醒或睡眠状态。日间与全天 24 小时的功率分布可能存在差异；请同时对比两者，并结合患者记录的睡眠作息与服药时间表综合判读。该计算器提供的是经验百分位数参考，而非经验证的患者个体化治疗阈值。

### 交互式分位数模拟器（`P25` / `P75`）
拖动 **下阈值百分位数**（默认 `P25`）与 **上阈值百分位数**（默认 `P75`）滑块，即可在患者日间经验 LFP 分布上实时预览拟设定的 Percept™ `a.u.` 阈值位置，确认后再录入医生程控平板。

---

## 3. 24 小时昼夜 LFP 热图

在 **`LFP Timeline`** 内的 **展开进阶电生理分析面板** 下开启 **`昼夜 LFP 热图`**，即可将跨多日的 `LFPTrendLogs` 折叠映射至 `日期 × 每日时刻（00:00–23:50）` 二维矩阵：

- **排列布局、分箱分辨率与服药时间表控件：** 支持在 **`紧凑模式 — 折叠空白间隔`** 与 **`连续日历网格`** 之间切换，调节时间分辨率（`10`、`15`、`30` 或 `60 min` 时间箱），开关 **`24 小时平均 LFP 与刺激日节律曲线`**，并通过 **`每日服药时刻叠加线 (HH:MM)`** 叠加规律服药时刻标线。
- **昼夜调制指数（`prepare_circadian_actigraphy_heatmap`）：** 在所有有效时间箱上自动计算 **`日间中位数 day_median`（`08:00–20:00`）**、**`夜间中位数 night_median`（`00:00–06:00`）** 以及 **`昼夜相对变化率（% Day–Night Delta）`**（`100 × [Day − Night] / |Night|`；van Rheede et al., *npj Parkinson's Dis.* 2022）。
- **临床判读要点：**
    - 正向的昼夜相对变化率反映了相对于夜间睡眠期抑制的日间生理性 Beta 功率升高（van Rheede et al., 2022），但单纯存在时间节律变化并不足以单独证明患者适合开启 `aDBS`。
    - 平坦或倒置的昼夜分布提示需进一步复核记录信号质量（例如未掩蔽的心电 ECG 伪迹拾取）、电刺激参数、服药时间及睡眠记录；仅凭热图本身无法确定其具体成因。

---

## 4. 事件前后 LFP 响应轨迹（默认 `-30` 至 `+90 min`）

当患者在手持程控器上记录临床事件（例如 **`Medication` / *Medikament*（服药）**、**`Wearing-Off`（剂末现象）**、**`Dyskinesia`（异动症）** 或 **`Tremor`（震颤）**）时：

- CommonSense 会将所有匹配事件的慢性 LFP 轨迹对齐至事件发生时刻（`t = 0 min`），支持自定义观察时间窗（默认 **`-30 至 +90 min`**，另可选 **`-30 至 +60`**、**`-40 至 +120`**、**`-60 至 +180`** 以及完整覆盖 4 小时左旋多巴药效周期的 **`-60 至 +240 min`**）。
- 定量对比 **事件前基线窗（`-10..0 min`）** 与 **事件后观察窗（`+30..+70 min`）** 内的 LFP 功率（Kühn et al., *Eur. J. Neurosci.* 2006; Feldmann et al., *Eur. J. Neurol.* 2021）。稳健默认视图绘制跨事件中位数曲线配 **`P25–P75` 四分位阴影区间**，而 `均值 ± 1 SEM` 则展示围绕均值曲线的参数化标准误不确定性（`SD / √N`）。仅凭事件前后的相关数值变化并不能单独确立因果性的药物效应。

---

## 5. 患者事件频谱快照 PSD（`LfpFrequencySnapshotEvents`）

每当患者在 Percept™ 患者端应用上触发标记事件时，神经刺激器都会在芯片端存储感知通道的一帧片上功率谱（`0–96.68 Hz`，单位为 **峰值微伏 `µVp`**，对应 `FFTBinData` 字段；Medtronic plc, `UC202012929dEN`; Thenaisie et al., *J. Neural Eng.* 2021）：

- **按治疗模式自适应兼容的硬件 FFT 分箱：** 在 Percept™ PC（`B35200`）与 Percept™ RC（`B35300`）两代设备上，系统均会自动识别并精准渲染在 **纯感知（Sensing Only）**、**双阈值 `aDBS`** 及 **单阈值反向** 模式下采集的 **`256 点`（`0.98 Hz/bin`，共 `99` 个频点）** 频谱快照，以及在高速 **单阈值 `aDBS`** 模式下采集的 **`64 点`（`3.91 Hz/bin`，共 `25` 个频点）** 频谱快照（Medtronic plc, `UC202012929dEN`, Table 1; Busch et al., *Brain Stimul.* 2024）。
- **多临床状态叠加对比：** 可将多种事件类型（例如 **`Wearing-Off`**、**`Good Motor State`** 与 **`Dyskinesia`**）同图叠加，直观验证当前程控的 `±2.5 Hz` `aDBS` 监测频带（`FOI`）是否准确覆盖状态反应性谱峰，同时避开 `96.68 Hz` 以上的前端抗混叠滚降区。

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
