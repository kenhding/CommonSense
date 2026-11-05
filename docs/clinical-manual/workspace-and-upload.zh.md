# 工作区、多文件纵向合并与界面布局

CommonSense 采用单屏临床驾驶舱（Clinical Cockpit）设计理念，旨在最大限度减少门诊脑深部电刺激（DBS）程控随访期间的页面滚动、无效警报疲劳与重复性表格筛选操作。

---

## 1. 上传 Percept™ `.json` 程控会话文件

从运行 **Medtronic（美敦力）A610 医生程控应用** 的临床程控仪导出一个或多个 `ReportJson` `.json` 文件，再拖入 CommonSense 上传区域。

**程控设备术语说明：** `A610` 指医生程控软件应用程序，而非平板电脑硬件型号；Medtronic 将 `CT900` 列为平板硬件平台。核对界面标签与参数设置时，请以当前已安装的应用版本及所在地区的设备说明书为准。[Medtronic 系统组件说明](https://europe.medtronic.com/uk-en/healthcare-professionals/products/neurological/deep-brain-stimulation-systems/percept-pc.html)。

### 跨随访多 JSON 纵向合并
当您同时上传同一患者的 **多次连续随访 `.json` 文件** 时：

- **按时间自动排序与重叠去重：** CommonSense 会自动依据 `SessionDate` 对会话按时间升序排列，对重叠的 10 分钟 `LFPTrendLogs` 采样点自动去重（当两次门诊程控间隔处于 Percept™ 芯片 35–60 天滚动存储缓冲区内时尤为常见），并将 `LfpFrequencySnapshotEvents`、`GroupHistory`、流式传输采集记录以及 `Impedance` 阻抗测量无缝整合为一条统一的纵向病程档案。
- **患者身份与序列号防混校验：** 若上传的多个 `.json` 文件之间存在 `PatientId`、脉冲发生器（IPG）序列号或电极型号不一致，CommonSense 会在进入分析前弹出醒目的 **患者信息不匹配警告（Patient Mismatch Warning）**，严防误将不同患者的数据混合分析。
- **临床会话快照重载：** 上传此前由 CommonSense 导出的 `.json` **临床会话快照（Snapshot）**，可在数秒内精准恢复裁剪后的数据集、通道筛选条件、已选记录行、`PATS`/`PARRM` 去伪迹开关及临床随访备注。

---

## 2. 会话预检与数据包完整性分级核查

文件上传后，CommonSense 会在计算任何频谱或临床指标前，第一时间对所有记录流执行自动化质量审查：

| 完整性审查项 | CommonSense 检测内容 | 自动化保护机制 |
|---|---|---|
| **会话中断标志** | Percept™ `.json` 根元数据中的 **`AbnormalEnd = True`**（联合核查 **`FullyReadForSession = False`** 与达到 `COMPLETED` 前中断的 **`ReadAllStatus`**），提示医生程控平板（`A610`）遥测会话提前终止或无线连接断开 | 在顶部预检数据完整性摘要栏显示会话级预警徽章，同时完整保留中断前已写入的有效记录。 |
| **固件屏蔽 / 超量程 LFP 数值** | `LFPTrendLogs` / `LfpFrequencySnapshotEvents` 中的负值记录（`< 0`）、`2 Hz` `BrainSenseLfp` 数据包中的 `4,294,967,295`（`2^32 − 1`）超量程值，或在刺激消隐、放大器饱和、充电及单侧感知期间写入并经缩放的 `71,582,788`（`4,294,967,295 / 60`）`10-min` 趋势点（Medtronic plc, `UC202012929dEN`, 第 22 页） | 自动从趋势中位数、昼夜节律热图、事件频谱及 `aDBS` 分位数阈值计算中剔除所有固件屏蔽与超量程数据点。 |
| **预期数据包计数与硬件数据包时间戳（`250 Hz`）** | **预期数据包计数**（`GlobalPacketSizes` 与 `TimeDomainData` 样本长度比对及 `GlobalSequences` 序列连续性）和 **硬件数据包时间戳**（`TicksInMses` / `TicksInSec`，并精确处理 Percept™ 硬件 `15-bit` `TicksInMsec` 计数器每 `3,276,800 ms`［`54.6 min`］的溢出回绕；Thenaisie et al., 2021）在无线丢包及 `~6–7 s` 刺激切换消隐暂停处的不连续 | 在丢包与暂停边界显式插入 `NaN` 间断点，绝不跨缺失包进行线性插值，从源头杜绝人为合成的频谱伪迹。 |
| **电极阻抗分级预警** | 单极或双极触点阻抗 `< 250 Ω`（低阻抗 / 短路复核）、`> 4,000 Ω`（高阻抗 / 断路复核）、偏高区间 `3,000 < Z ≤ 4,000 Ω` 或跨随访纵向漂移 `abs(ΔZ) >= 400 Ω` | 呈现简明分级临床提示横幅，严格区分 **当前激活的刺激/感知触点** 与 **未启用的闲置触点**。 |

!!! info "理解预检核查中的会话中断标志（`AbnormalEnd = True`）"
    预检数据完整性核查中的 **会话中断标志**（`Interrupted Session Flag`）直接源自 Medtronic Percept™ `.json` 根元数据中的 `"AbnormalEnd": true`（并结合 `"FullyReadForSession": false` 与未完成的 `"ReadAllStatus"` 综合评估），用于标示医生程控平板遥测会话在完整读取结束前提前终止或丢失无线通讯连接（例如未点击“结束会话［End Session］”即关闭程控软件）。由于已完成的遥测记录按时间顺序落盘，**在中断发生前已成功写入且经校验 `100%` 完整的临床有效数据包与 `250 Hz` 记录依然完好可用**；而未完成的历史日志缓冲区传输（`ReadAllStatus != COMPLETED`）或断连瞬间末尾被截断的数据包块（`TimeDomainData` 样本数少于 `GlobalPacketSizes`）则应审慎判读。

---

## 3. 患者与植入硬件固定边栏

左侧边栏在整个分析会话期间常驻固定，提供一目了然的临床基准信息：

- **患者信息与靶点摘要（`患者信息与数据范围`）：** 匿名化/已加载受试者标签、神经系统适应证（帕金森病 `PD`、特发性震颤 `ET`、肌张力障碍 `Dystonia`、强迫症 `OCD`、癫痫 `Epilepsy`）、解剖核团靶点（丘脑底核 `STN`、苍白球内侧部 `GPi`、丘脑腹中间核 `VIM`）以及脉冲发生器（IPG）囊袋位置（左前胸 `Chest Left` / 右前胸 `Chest Right` / 腹部 `Abdomen`）。
- **脉冲发生器与电池状态（`脉冲发生器与电池`）：** 设备型号（`Percept™ PC` 或 `Percept™ RC`）、充电/电池健康状态及当前激活的治疗程序组（`Group A–D`）。
- **植入电极与当前治疗/感知配置（`植入电极配置`）：** 左右两侧当前激活的刺激触点、刺激幅值（`mA`）、脉宽（`µs`）、频率（`Hz`）、双极感知配对（`0–3`、`0–2`、`1–3`）、中心监测频率（`FOI Hz`）以及开环 `cDBS` 或闭环 `aDBS` 模式。
- **页面跳转大纲、多语言与无障碍底栏：** 当开启多模态叠加时实时渲染 **页面顺序** 快速跳转目录；底部集成同步的 **100% 本地离线界面语言切换器（`EN · DE · 中文`）**（上传前亦可直接在页面右上角切换）以及单行精简的 **色觉无障碍模式** 开关。

---

## 4. 临床工作流预设、数据模态与导航模式

### 一键式 `临床门诊工作流预设` 栏
在数据模态选择器正上方，点击对应的门诊随访场景预设，即可自动勾选匹配的主数据模态与进阶电生理分析子面板：

| 临床门诊工作流预设 | 自动展开的工作区面板组合 |
|---|---|
| **`自定义选择`（默认）** | 手动自由选择任意单一数据模态或自定义多模态纵向叠加顺序。 |
| **`首次单极程控筛查`** | 自动打开 **`Impedance`** + **`BrainSense Survey`**（或 **`Indefinite Streaming`**），并预先开启 **`单极触点排序 (MCR) 与三维电极图`**。 |
| **`常规门诊随访`** | 自动打开 **`LFP Timeline`**（含 **`昼夜 LFP 热图`**）、**`LFP Frequency Snapshot Events`**、**`Group History`** 与 **`Impedance`**。 |
| **`闭环 aDBS 校准与审查`** | 自动打开 **`LFP Timeline`**、**`BrainSense Streaming`**、**`Calibration Tests`** 与 **`BrainSense LFP`**。 |

### 聚焦模式 vs. `纵向平铺多个数据模态`

=== "聚焦模式（`一键切换`，默认）"

    通过 **选择当前分析模态（一键切换 — 左侧边栏同步固定）** 单次仅聚焦展示 **1 个顶层数据模态**（仅列出当前上传 `.json` 文件中实际存在的数据模态）：

    1. **`LFP Timeline`** — 居家慢性 `10-min` LFP 趋势（`Percept LFP LSB / a.u.`，其中 `1 LSB ≈ 0.01 µV²`）、`cDBS` / `aDBS` 阈值区间驻留率及事件前后响应轨迹 *（`展开进阶电生理分析面板` 下的二级子面板：**`昼夜 LFP 热图`**、**`患者标记事件功率谱密度 (PSD)`**）*
    2. **`LFP Frequency Snapshot Events`** — 患者标记事件的芯片端频谱（`0–96.68 Hz`，单位 `µVp`；纯感知 / 双阈值 / 反向模式下为 `256 点`［`0.98 Hz/bin`］，单阈值 `aDBS` 模式下为 `64 点`［`3.91 Hz/bin`］）
    3. **`BrainSense LFP`** — 诊室 `2 Hz` / `20 Hz` 芯片端窄带 LFP 频段功率（`LSB / a.u.`）与同步 `mA` 刺激电流轨迹
    4. **`BrainSense Streaming`** — 开刺激 `250 Hz` 实时流式传输（`µV`）、`PATS` / `PARRM` 伪迹去除及双标签页阶梯 `mA` 量效关系分析
    5. **`Indefinite Streaming`** — 关刺激同步 6 通道 `250 Hz` 环形电极连续流式传输（`µV`），支持 `Virtual Ring (0-1, 1-2, 2-3)` 基尔霍夫虚拟窄环重建
    6. **`BrainSense Survey`** — 关刺激 `15 通道` 方向性/环形电极感知扫描（`µV`），支持同侧 3 个 `Survey 轮次` 自动关联聚合
    7. **`Calibration Tests`** — `250 Hz` 闭环感知校准时域记录（`µV`）
    8. **`Impedance`** — 包含 **`电极触点阻抗视图`**、**`双极配对阻抗矩阵`** 与 **`跨随访阻抗演变轨迹`**（`Ω`）三个标签页
    9. **`Group History`** — 跨随访 `Groups A–D` 治疗程序组与刺激参数历史记录

    在任意 `250 Hz` 时域数据模态（第 `4–7` 项）中，可通过 **展开进阶电生理分析面板** 按需开启二级频谱子面板：**`单极触点排序 (MCR) 与三维电极图`** *（严格限定于关刺激多触点模态：`BrainSense Survey`、`Indefinite Streaming`、`Calibration Tests`）*、**`短时傅里叶时频图 (Spectrogram)`**（`STFT`）、**`小波尺度图 (Scalogram)`**（`Morlet CWT`）、**`非周期（1/f）与谱峰拟合`** / **`振荡簇发动态`**（底层基于 `FOOOF` / `specparam` 与 `ms-specparam` **BIC 谱峰模型优选**）以及 **`跨频段耦合 (CFC)`**（二维 `PAC` 与时间分辨 `CFC`）。

=== "有序平铺模式（`纵向平铺多个数据模态`）"

    在 `选择数据模态` 旁开启 **纵向平铺多个数据模态**，即可将 **多个数据模态按选定顺序自上而下固定在同一画布** 中进行对照检视：

    - 左侧固定边栏会实时显示 **页面顺序** 大纲卡片，附带编号快速跳转链接（`1 · Impedance`、`2 · LFP Timeline`……），点击即可直达任意叠加模块。
    - 关闭 **叠加多个模态** 开关时会自动关闭所有已展开的数据模态并收起内部进阶子面板，使工作区立即回到清爽的一键切换状态。
    - 即使在尚未选择任何模态前先行开启平铺开关，随后勾选的第一个模态也会立即作为 `1 ·` 自动追加并渲染。
    - 导出 **只读交互式临床报告（`.html`）** 时，所有已叠加面板将严格按照当前页面顺序一并打包归档。

---

## 5. 交互式记录筛选表格与视觉无障碍设计

- **交互式记录筛选表（`AgGrid`）：** 多轮次流式传输与感知扫描会话（`BrainSenseTimeDomain`、`IndefiniteStreaming`、`LFPMontage`、`CalibrationTests`）均以紧凑可排序表格呈现，直观列出采集时间戳、记录时长、感知通道、当时的 `mA` / `Hz` / `µs` 治疗参数快照及无线数据包完整性状态。
- **双层色觉无障碍体系：** 多通道频谱叠加曲线默认采用色觉安全的 **Okabe–Ito** 定性调色板（Wong, 2011）；点击锚定于左侧边栏底部的单行 **色觉无障碍模式** 开关，即可将所有二维连续热图切换为 **`Cividis`** 色阶（Nuñez et al., 2018），并将语义红/绿临床状态区间重映射为朱红/蓝绿安全配色。

---

## 参考文献

1. **Medtronic plc.** *Medtronic Percept™ PC and Percept™ RC Neurostimulators with BrainSense™ Technology: Sensing White Paper.* Medtronic Technical Manual `UC202012929dEN`.
2. **Thenaisie Y, Palmisano C, Canessa A, et al.** (2021). *Towards adaptive deep brain stimulation: clinical and technical notes on a novel commercial device for chronic brain sensing.* **Journal of Neural Engineering**, 18(4), 042002. DOI: [10.1088/1741-2552/ac1d5b](https://doi.org/10.1088/1741-2552/ac1d5b).
3. **Wong B.** (2011). *Points of view: Color blindness.* **Nature Methods**, 8(6), 441. DOI: [10.1038/nmeth.1618](https://doi.org/10.1038/nmeth.1618).
4. **Nuñez JR, Anderton CR, Renslow RS.** (2018). *Optimizing colormaps with consideration for color vision deficiency to enable accurate interpretation of scientific data.* **PLOS ONE**, 13(7), e0199239. DOI: [10.1371/journal.pone.0199239](https://doi.org/10.1371/journal.pone.0199239).
