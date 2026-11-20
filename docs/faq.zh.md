# 临床常见问题与 Percept™ 物理单位、核心指标及术语指南

本临床参考指南结合 Medtronic（美敦力）BrainSense™ 官方技术白皮书与经同行评审的脑深部电刺激（DBS）权威文献，系统阐释 CommonSense 各模块所展示的物理单位、底层硬件数值、电生理生物标志物及临床决策支持指标的真实物理与生理学含义。

---

## 1. Percept™ 信号物理单位、FFT 模式与固件屏蔽数值

| 界面显示标签 / 数值 | 物理与电生理含义 | 界面显示位置 |
|---|---|---|
| **`LFP Power (LSB / a.u.)`** | 芯片端在 **`FOI ± 2.5 Hz`**（总宽 `5 Hz`）窄带内对各 FFT 频点功率求和得到的片上频段功率。**`1 LSB (a.u.) ≈ 0.01 µV²`**（例如 `500 a.u. ≈ 5.0 µV²`）。 | `LFP Timeline`（`10-min` 慢性趋势）、`BrainSense LFP`（`2 Hz` / `20 Hz`）、**上 / 下 LFP 阈值**（`Upper / Lower LFP Thresholds`，对应 `UpperLfpThreshold` / `LowerLfpThreshold` 的 `P_high` / `P_low`）。 |
| **`Amplitude (µV)` 与 `PSD (µV²/Hz)`** | 以 **`250 Hz`**（每采样点 `4 ms`）采样的经模拟校准时域局部场电位（LFP）微伏电压，及其每 `1 Hz` 频率分箱的功率谱密度。 | `BrainSense Streaming`、`Indefinite Streaming`、`BrainSense Survey`、`Calibration Tests`。 |
| **`谱峰突出度（高于 1/f 背景的 dB）`** | 高于所拟合 `1/f` 非周期背景的窄带周期振荡峰高度，满足 **`1.0 dB = 0.10` `log10` 单位**（例如 `3.0 dB ≈ 2.0×`、`10.0 dB = 10×` 高于 `1/f` 底噪功率）。 | **非周期（`1/f`）与谱峰拟合**（`Aperiodic (1/f) & Peak Fit`）、**BIC 谱峰模型优选**、簇发趋势及 `MCR`。 |
| **`Band Envelope (µV_rms)`** | 在 `1.0 s` 滑动时间窗内计算的窄带（`FOI ± 2.5 Hz`）均方根电压幅值（`µV_rms²` 与以 `µV²` 计的频段功率成正比）。 | `阶梯刺激测试与量效关系分析` 的标签页 2（`250 Hz 时域感知`）。 |
| **`Snapshot Magnitude (µVp)`** | 当患者在手持端应用上记录临床事件时，神经刺激器在芯片端存储的 FFT 后各频率分箱（`0–96.68 Hz`）频谱峰值微伏幅值。 | `LFP Frequency Snapshot Events`（`FFTBinData`）。 |
| **`会话中断标志`** | 会话预检数据完整性标志（`Interrupted Session Flag`），直接反映 Percept™ `.json` 根元数据中的 **`AbnormalEnd = True`**（并结合 `FullyReadForSession = False` 与未完成的 `ReadAllStatus`），提示程控平板遥测会话提前终止。 | `会话预检与数据包完整性分级核查` 横幅及展开详情。 |
| **`< 0`、`4,294,967,295`、`71,582,788`** | Percept™ 固件在刺激消隐期、放大器瞬态饱和、无线遥测中断、充电期间或单侧感知对侧未启用通道中写入的 **固件屏蔽或超量程数值**。 | 在绘图与统计计算前自动掩蔽剔除（见 `会话预检与数据包完整性分级核查`）。 |

???+ question "`Percept LFP Power (a.u. / LSB)` 代表什么物理量？为何不能跨不同频率、触点对或 `aDBS` 模式直接比较原始 `a.u.` 数值？"
    在 **Percept™ PC（`B35200`）** 与 **Percept™ RC（`B35300`）** 神经刺激器中，芯片端会实时执行快速傅里叶变换（FFT），并将临床医师选定的 **`5 Hz` 窄带（`FOI ± 2.5 Hz`）** 内所有频点的幅值平方相加——物理上类似于曲线下面积（`AUC`）频段功率积分（Medtronic plc, `UC202012929dEN`; Thenaisie et al., 2021）。

    - **物理换算关系（`1 LSB ≈ 0.01 µV²`）：** Medtronic 以 **最低有效位（`LSB`）** 报告该积分频段功率，在医生程控平板上通常标示为 **任意单位（`a.u.`）** 或 *LFP 单位（LFP units）*，其中 **`1 LFP 单位 (LSB) ≈ 0.01 µV²`**。
    - **为何重编程后原始 `a.u.` 读数会发生基线跃变：** 一方面，`1/f` 神经背景功率在低频段（`8–15 Hz`）远高于高频段（`25–35 Hz`）；另一方面，不同双极感知配对的触点中心间距不同（例如在 `0.5 mm` 间距的 SenSight™ 电极上，`0–3` 间距为 `6.0 mm`，而 `0–2` 或 `1–3` 为 `4.0 mm`）。因此，一旦跨随访更改了 **双极感知配对** 或 **中心频率（`FOI Hz`）**，原始 `a.u.` 的数值基线就会随之改变。CommonSense 会在每次感知触点或 `FOI` 变更处显式绘制垂直 **感知重编程分界线（Sensing Reprogramming Boundary）**。
    - **为何 `单阈值`（`64 点`）与 `双阈值`（`256 点`）`aDBS` 模式的阈值不可直接照搬：** 无论是 Percept™ PC 还是 Percept™ RC，在 **纯感知（Sensing Only）**、**双阈值 `aDBS`（Dual-Threshold `aDBS`）** 及 **单阈值反向 `aDBS`（Single-Threshold Inverse `aDBS`）** 模式下均采用 **`256 点` FFT（分箱宽度 `0.98 Hz`、窗长 `1,024 ms`、`2 Hz` 更新率）**；而在 **单阈值 `aDBS`（Single-Threshold `aDBS`）** 模式下，硬件累加器会切换为高速 **`64 点` FFT（分箱宽度 `3.91 Hz`、窗长 `256 ms`、`20 Hz` 更新率、`250 ms` 电流调节斜坡）**，以快速响应瞬态 Beta 簇发（Medtronic plc, `UC202012929dEN`, Table 1; Busch et al., 2024）。由于频率分箱宽度与窗长缩放比例截然不同（`3.91 Hz` vs. `0.98 Hz`），在 `双阈值` 模式下校准的 LFP 阈值绝不可原封不动地直接复制到 `单阈值` 模式中。

??? question "原始 Percept™ `.json` 文件中的负值（`< 0`）、`4,294,967,295` 或 `71,582,788`（约 `71.6M`）代表什么含义？"
    在 Medtronic 官方发布的《*Percept™ PC and Percept™ RC Sensing White Paper*》（`UC202012929dEN`，第 22 页）中，官方将此类记录明确定义为 **屏蔽数据（censored）** 或 **超量程（over-range）** LFP 数据（*"Data may be censored to avoid artifacts, censored data is negative"*）。当感知放大器在电刺激状态切换期间短暂消隐、因电刀或剧烈体动瞬态发生饱和、在无线充电期间中断感知，或在单侧 `aDBS` 运行时对侧半球通道处于未激活状态时，固件会向 `32-bit` 硬件寄存器写入全 1 编码（`0xFFFFFFFF`）：

    - 有符号导出字段（`LFPTrendLogs`、`LfpFrequencySnapshotEvents`）将该寄存器序列化为 **负数（`< 0`，例如 `-1`）**。
    - 无符号 `2 Hz` `BrainSenseLfp` 数据包将其序列化为 **`4,294,967,295`**（\(2^{32} - 1\)）。
    - `10 分钟` 慢性趋势均值累加器将 `4,294,967,295` 除以 `60`，从而产生 **`71,582,788.25`（约 `71.6M a.u.`）**。

    若不加以掩蔽，哪怕单个 `71.6M` 采样点也会将数周内真实的 `100–2,000 a.u.` 生理波动彻底压缩在零轴上，并导致 `aDBS` 分位数计算严重失真。CommonSense 在文件加载阶段会自动剔除所有固件屏蔽与超量程数值（`<= 0` 或 `>= 71,582,788` / `4,294,967,295`），并在顶部 **会话预检与数据包完整性分级核查** 摘要中透明列出被屏蔽的数据点数量。

??? question "为何平板事件频谱在 `96.68 Hz` 处截止，而 `250 Hz` 流式传输频谱图可显示至 `125 Hz`？"
    Percept™ 以 **`250 Hz`** 采集时域 LFP 波形，这使得导出的 `250 Hz` 时域数据流（`BrainSense Streaming`、`Indefinite Streaming`、`BrainSense Survey`）的数学奈奎斯特（Nyquist）上限为 **`125 Hz`**。然而，为防止高频电刺激脉冲（`130–180 Hz`）未经衰减直接混叠进入低频生理频段，神经刺激器模拟/数字前端在 **`96.68 Hz`** 以上施加了陡峭的抗混叠低通滚降滤波（对应 `0.98 Hz/bin` 下的 `99` 个频点，或 `3.91 Hz/bin` 下的 `25` 个频点；Medtronic plc, `UC202012929dEN`, Table 1; Thenaisie et al., 2021）。因此，芯片端直接导出的 `LfpFrequencySnapshotEvents` 终止于 `96.68 Hz`；而 `250 Hz` Welch 功率谱密度（PSD）则完整展示至 `125 Hz`，以便临床医师同时检视 `60–90 Hz` 窄带精细 Gamma（FTG）以及折叠落入 `105–120 Hz` 区间的刺激混叠谱线。

??? question "预检数据完整性核查中的 `会话中断标志`（`Interrupted Session Flag`）代表什么？哪些 Percept™ `.json` 字段驱动会话与数据包校验？"
    在会话预检与数据包完整性摘要中，**会话中断标志**（`Interrupted Session Flag`）直接反映 Medtronic Percept™ `.json` 根元数据中的 **`AbnormalEnd = True`**——并联合核查 **`FullyReadForSession = False`** 与未完成的 **`ReadAllStatus`**（在达到 `COMPLETED` 前中断的历史缓冲区传输）——表示医生程控平板（`A610`）遥测会话在完整读取结束前提前终止或无线通讯连接断开（例如未点击“结束会话［End Session］”即关闭应用或无线链路丢失）：

    - **为何中断前已写入的数据包仍完全具备临床可用性：** 由于程控仪按时间顺序依次落盘已完成的遥测记录，所有在中断发生前已完成写入并经校验 `100%` 无丢包的临床有效数据包及 `250 Hz` 通道记录均保持完好，可直接用于临床评估；而中断瞬间未完成的历史诊断缓冲区传输（`ReadAllStatus != COMPLETED`）或末尾截断的数据包块则应审慎判读。
    - **驱动丢包与刺激切换空白检测的原始 JSON 键名：** CommonSense 将前端临床预检指标直接映射至底层 Percept™ `.json` 遥测键名，便于临床医师与临床工程师精准溯源每一项完整性提示：
        - **预期数据包计数**（`Expected Packet Count`）核查 **`GlobalPacketSizes`**（每包预期采样点数，与实际导出的 `TimeDomainData` 样本长度比对以识别末尾停止截断）及 **`GlobalSequences`**（单调递增的数据包序列号）。
        - **硬件数据包时间戳**（`Hardware Packet Timestamps`）核查 **`TicksInMses`** 与 **`TicksInSec`**（以及 `TicksInMsec`），用于精确区分无线射频微丢包与开/关电刺激切换触发的 `~6–7 s` 硬件重初始化消隐暂停。

??? question "什么是无线数据包微丢包（`TicksInMses` / `TicksInSec`）？为何 CommonSense 插入 `NaN` 间断而不做线性插值？"
    在诊室内植入式神经刺激器与医用通讯器之间进行 `250 Hz` 实时无线遥测时，偶发短暂的射频微丢包（`0.2–2.0 s`）十分常见。CommonSense 会将 **预期数据包计数**（`GlobalPacketSizes` / `GlobalSequences`）与 **硬件数据包时间戳**（`TicksInMses` / `TicksInSec`，并精确解缠绕每 **`3,276,800 ms`［`54.61 分钟`］** 回绕归零一次的 Percept™ `15-bit` 硬件计时器 `TicksInMsec`；Thenaisie et al., 2021）交叉核验。凡检测到无线丢包或刺激切换暂停处，系统均显式插入 **`NaN` 间断标记**，并在每一段无丢包的连续有效数据块上独立运行零相位滤波（`SOS`）、`PATS`、`PARRM`、**非周期（`1/f`）与谱峰拟合**（`FOOOF` / `specparam`）及 `PAC` 分析，绝不在缺失数据两端人为伪造合成电压连线。

---

## 2. 居家慢性时间轴、昼夜节律与 `aDBS` 闭环控制指标

???+ question "`LFP Timeline` 中的 `上 / 下 LFP 阈值`（`P_low`、`P_high`）、I<sub>min</sub>、I<sub>max</sub> 与阈值区间驻留率（`%`）分别代表什么？"
    在 **直接响应型双阈值自适应脑深部电刺激（Direct Dual-Threshold `aDBS`）** 中，界面显示的 **上 / 下 LFP 阈值**（`Upper / Lower LFP Thresholds`，即 `P_high` 与 `P_low`，单位为 `Percept LFP a.u.`）直接对应 Percept™ `.json` 文件 **`Groups` / `SensingConfig`** 双阈值自适应配置中的 **`UpperLfpThreshold`** 与 **`LowerLfpThreshold`**（当开环 `cDBS` 会话未配置硬件阈值时，CommonSense 仅展示描述性基线分位数——`清醒期 P25 / P50 / P75`——绝不生成同义反复的模拟驻留条；可选的 **`自定义参考线`** 亦仅作历史分箱计数，不含闭环反馈模型）。已配置的硬件阈值将患者的 `FOI ± 2.5 Hz` 生物标志物划分为三个闭环运行区间（Stanslaski et al., 2024; Neumann et al., 2023）：

    - **高于上阈值（`LFP > P_high`）：** 生物标志物功率升高（例如剂末期运动迟缓-肌强直伴随的 Beta 飙升），驱动刺激幅值向上渐升趋向 **I<sub>max</sub>（`mA`）**。
    - **位于两阈值之间（`P_low <= LFP <= P_high`）：** 目标治疗维持区——刺激电流保持在当前 `mA` 水平稳定输出，不发生上下斜坡调节。
    - **低于下阈值（`LFP < P_low`）：** 生物标志物功率受抑下降（例如多巴胺能药物峰值开期或夜间睡眠期），驱动刺激幅值向下渐降趋向 **I<sub>min</sub>（`mA`）**，从而降低异动症风险并节省神经刺激器电池能耗。

    *（注：在 **单阈值反向［Single-Threshold Inverse］** 模式下——例如追踪促运动性的 `60–90 Hz` 窄带精细 Gamma 而非抗运动性的 Beta 功率时——电流调节方向相反；请始终结合当前激活的程控 `aDBS` 模式判读阈值区间驻留率 `%`。）*

??? question "为何 CommonSense 在统计驻留率与基线 `P25 / P50 / P75` 分位数时将 `日间清醒时段（08:00–22:00）` 与 `夜间睡眠` 分开？什么是 `昼夜相对变化率（% Day–Night Delta）`？"
    丘脑底核（STN）Beta 振荡功率在夜间非快速眼动（non-REM）睡眠期间会出现 **`30–60%`** 的生理性下降（van Rheede et al., 2022）。若将全天 24 小时数据混池统计，会将夜间低功率采样点混入白天基线，拉低分位数并掩盖清醒期真实的区间分布。

    - **`日间清醒时段（08:00–22:00）` 时钟过滤：** 将日间硬件驻留率与描述性基线 `P25 / P50 / P75` 统计同夜间睡眠分开（默认 `08:00–22:00`，可在 `作息时间` 中按患者作息调整）。由于时钟窗口无法替代多导睡眠监测，请结合日/夜两行及患者睡眠记录综合判读；基线分位数仅作描述统计，不构成闭环驻留预测。
    - **昼夜节律 `% Day–Night Delta`（昼夜相对变化率）：** 在 **昼夜 LFP 热图** 中按公式 \(100 \times (\text{Day Median}_{08\text{–}20\text{h}} - \text{Night Median}_{00\text{–}06\text{h}}) / |\text{Night Median}_{00\text{–}06\text{h}}|\) 自动计算（van Rheede et al., 2022）。正值验证了符合生理预期的日间 Beta 高于夜间的节律特征；接近零或负值则提示需进一步复核感知信噪比、未掩蔽的心电伪迹污染或夜间运动不能（nocturnal akinesia）。

??? question "在事件前后 LFP 响应（`-30` 至 `+90 min`）中，`中位数及 P25–P75 区间` 与 `均值 ± 1 SEM` 有何区别？"
    当围绕患者标记事件（例如 `t = 0 min` 口服 **左旋多巴 / `Medication`**）对齐 `10 分钟` 慢性 LFP 趋势记录时，CommonSense 会定量对比 **事件前基线窗（`-10..0 min`）** 与 **事件后效应窗（`+30..+70 min`）**（Kühn et al., 2006; Feldmann et al., 2021）：

    - **`中位数及 P25–P75 区间`（稳健默认项）：** 绘制跨事件中位数轨迹，并以 **第 25 至第 75 百分位数（`P25–P75`）** 渲染四分位阴影带，防止单次异常记录或异动症体动尖峰扭曲典型药效响应曲线。
    - **`均值 ± 1 SEM`：** 绘制算术均值轨迹加减一倍标准误（`SD / √N`），反映跨 `N` 次记录事件的均值曲线参数化估计不确定性。

---

## 3. `250 Hz` 伪迹去除、非周期（`1/f`）与谱峰拟合（`FOOOF` / `specparam`）、振荡簇发与 `PAC` 指标

???+ question "为何心电 ECG 会污染 `13–30 Hz` Beta LFP？三级 `PATS` 预检门控指标（`Autocorr r`、`RR CV%`、`Kurtosis`）分别代表什么？"
    锁骨下神经刺激器囊袋——尤其是与心脏电偶极子高度同轴的 **左前胸（`CHEST_LEFT`）** 植入位置——只要触点或延伸导线存在极其微小的阻抗不对称削弱了共模抑制比，容积传导的心电 QRS 复合波就会耦合进入宽间距双极感知配对（`0–3`、`0–2`、`1–3`）（Neumann et al., 2021; Thenaisie et al., 2021; Stam et al., 2023）。尽管心率基频仅位于 `1–1.5 Hz`（`60–90 bpm`）附近，但陡峭的 `~40 ms` R 波尖峰会在 **`5–25 Hz`** 范围内投射密集的谐波梳状谱，制造出虚假的低频 Beta 峰。

    在调用 **概率自适应模板减除（`PATS`；Petersen et al., 2020; Petersen, 2021）** 之前，CommonSense 会先在独立的 `5–12 Hz` QRS 检测支路上对每个通道进行客观筛查（Stam et al., 2023）：

    - **心搏自相关峰值（`r_max >= 0.15–0.20`）：** 度量生理心率延迟范围内（`400–1,500 ms`，即 `40–150 bpm`）的周期性重复强度。
    - **心搏间期规整度（`RR CV% <= 35%`）：** 相邻 R–R 间期的变异系数（`SD / Mean`）——真实窦性心律高度规整（`CV` 通常为 `3–15%`），而随机体动伪迹则杂乱无章（`CV > 35%`）。
    - **一阶导数尖峰峰度（`Kurtosis >= 4.0`）：** 信号一阶导数的四阶标准化矩；高斯型背景神经活动约为 `~3.0`，而陡峭尖锐的 QRS 脉冲尖峰则显著超过 `4.0`。未检出污染的纯净通道将保持原貌不予改动（`推荐保留原始信号`）。

??? question "为何标称 `145 Hz` 电刺激会在 `~107.1 Hz` 而非 `105 Hz` 处产生窄带伪迹尖峰？`PARRM` 周期（`T`）与峰值衰减率（`dB`）代表什么？"
    在开启电刺激的 `250 Hz` 实时流式传输过程中，两种底层硬件效应共同决定了混叠峰位置（Medtronic plc, `UC202012929dEN`; Dastin-van Rijn et al., 2021）：

    1. **硬件时钟节拍量化：** Percept™ 按离散内部定时器节拍调度刺激脉冲——标称 **`145 Hz`** 的设置实际按精确的 **`7.0 ms` 周期（精确频率 `142.86 Hz`）** 发放脉冲，而非理论上的 `6.8966 ms`。
    2. **奈奎斯特折叠（`f_s = 250 Hz`）：** 任何高于 `125 Hz` 的频率分量都会按 \(|f_{\text{stim}} - 250\text{ Hz}|\) 折叠回 `0–125 Hz` 通带内——因此 `142.86 Hz` 会折叠至 **`107.14 Hz`**（并在 `71.4 Hz` 与 `35.7 Hz` 附近产生分数次谐波），而非口算的 `105 Hz`。

    **`PARRM`**（Dastin-van Rijn et al., 2021）不依赖标称 `Hz` 标签猜测，也不使用会挖出宽频凹坑的陷波滤波器，而是将真实采样周期 **`T = f_s / f_stim`**（例如 `1.750000` 个采样点）精化锁定至亚微秒级精度并减去滑动周期脉冲模板，同时报告窄带 **`峰值伪迹衰减率（Peak Attenuation, dB）`**（`20 dB` 代表伪迹谱线处功率降低 `100×`），完好保留周围真实的生理神经振荡。

??? question "`非周期（1/f）与谱峰拟合` 及 `BIC 谱峰模型优选`（`FOOOF` / `specparam` / `ms-specparam`）各项参数（`指数 χ`、`偏移量 b`、`CF`、`突出度 dB`、`BW`、`R²`、`BF_01`）在临床上代表什么？"
    原始 LFP 功率谱同时混杂了窄带周期性神经振荡与宽带 **`1/f` 非周期背景** 活动。界面中的 **非周期（`1/f`）与谱峰拟合**（`Aperiodic (1/f) & Peak Fit`）和 **BIC 谱峰模型优选**（`BIC Peak Model Selection`）底层分别实现了频谱参数化（**`FOOOF` / `specparam`**；Donoghue et al., *Nat. Neurosci.* 2020）与贝叶斯信息准则多峰模型选择（**`ms-specparam`**；Wilson et al., *Imaging Neurosci.* 2024），在 `2–45 Hz`（默认）区间内将对数功率谱解耦为：

    - **非周期 `1/f` 指数（`χ`，无量纲）与偏移量（`b`，`log10 µV²/Hz`）：** 分别表征非振荡性神经背景的频谱滚降陡峭度（STN 中 `χ` 通常为 `1.0–2.5`）与宽带垂直基线高度（`b`）（与局部兴奋/抑制平衡及电极-组织界面阻抗密切相关）。
    - **周期峰中心频率（`CF`，`Hz`）、谱峰突出度（高于 `1/f` 背景的 `dB`，`PW`）与带宽（`BW`，`Hz`）：** 度量高于 `1/f` 非周期背景的纯粹窄带振荡显著度，界面统一以 **临床分贝（高于 `1/f` 背景的 `dB`）报告，满足 `1.0 dB = 0.10` `log10` 单位**（例如 `3.0 dB = 0.30 log10 ≈ 2.0×` 高于 `1/f` 底噪功率，`10.0 dB = 1.0 log10 = 10×` 高于 `1/f` 底噪功率）。采用扣除 `1/f` 后的峰值突出度排序，可防止表面积较小、阻抗较高的方向性分段触点仅因宽带热噪声抬升而在排名上反超环形触点。
    - **`BIC 谱峰模型优选`、`R²` 与零模型贝叶斯因子（`BF_01`）：** **BIC 谱峰模型优选**（`ms-specparam`；Wilson et al., *Imaging Neurosci.* 2024）在所选非周期背景模式（`Fixed` 或 `Knee`）下遍历比较 `0` 至 `K_max` 个周期峰的候选模型，自动选取使 `BIC` 最小化的最优简约模型。`R²`（`0–1`，通常 `> 0.95`）衡量模型解释的频谱方差比例；**`BF_01`**（基于 `BIC` 近似的纯非周期零模型相对于含峰模型的贝叶斯因子）用于客观判定是否存在真实振荡峰（`BF_01 < 0.33` 支持存在显著周期峰；`BF_01 > 3.0` 表明频谱符合纯 `1/f` 背景而无独立窄带峰）。

??? question "什么是 Tinkhauser 长时程 Beta 簇发（`P75`，`>= 400 ms` / `8 个周期`）以及二维 `PAC`（`Tort MI` 与替代数据 `Z` 分数）？"
    - **Beta 振荡簇发指标（Tinkhauser et al., 2017a, 2017b）：** 丘脑底核 Beta 活动并非连续恒定的正弦波，而是以瞬态簇发（Burst）形式出现。短时程簇发（`100–200 ms`）参与正常的生理运动门控，而 **长时程簇发（超过第 `75` 幅值百分位数且持续 `>= 400 ms`，或在周期归一化模式下 `>= 8 个周期`）** 则与运动迟缓和肌强直密切相关，且会被有效的闭环 `aDBS` 与左旋多巴选择性削减。
    - **二维 `PAC` Tort 调制指数（`MI`）与替代数据 `Z` 分数（Tort et al., 2010; Berman et al., 2012）：** 定量评估 **相位-幅值耦合（`PAC`）**——例如未用药帕金森病状态下病理性 `13–30 Hz` Beta 相位对 `60–120 Hz` 宽带 Gamma/高频振荡（HFO）幅值的锁定调制。原始 `MI`（`0` 表示各相位上幅值均匀无耦合；`> 10^-3` 表示存在可测耦合）会通过 `100` 次时间循环移位替代洗牌标准化为 **`Z` 分数**，其中 **`Z >= 1.96`（`p < 0.05`）** 或 **`Z >= 3.0`（`p < 0.003`）** 表明耦合强度显著超出非正弦波形不对称所致的随机水平。

??? question "在阶梯 `mA` 量效关系分析中，`ED20`（I<sub>min</sub>）与 `ED75`（I<sub>max</sub>）分别代表什么？"
    在阶梯式电流递增测试（`0 -> 5 mA`）过程中，当刺激电流进入有效治疗窗时，丘脑底核 Beta 功率通常呈现经典的 S 型（Sigmoidal）量效抑制曲线（Feldmann et al., 2021, 2022; Binder et al., 2023; Swinnen et al., 2023; Stanslaski et al., 2024）：

    - **I<sub>min</sub>（`ED20` 响应起始特征点，`mA`）：** 达到总 LFP Beta 抑制幅度 **`>= 20%`** 的最低实测测试电流——建议作为闭环 `aDBS` 的电流下限（与作为 LFP 上触发阈值的 `P_high` 配对），使基础刺激维持在亚治疗零值以上，同时避免在药物开期输送多余电流。
    - **I<sub>max</sub>（`ED75` 平台拐点特征点，`mA`）：** 达到最大 Beta 抑制幅度 **`>= 75%`** 的最低实测测试电流——精准捕捉量效曲线趋于平坦并逼近内囊收缩/构音障碍副作用前的有效拐点（与作为 LFP 下触发阈值的 `P_low` 配对）。临床写入前请务必结合床旁运动症状缓解与副作用阈值复核确认 I<sub>min</sub> 与 I<sub>max</sub>。
    - **每档电流至少维持 `6 秒`（`2 × 3 s`）、连续爬升恢复与 `上阈值 > 下阈值` 保证：** 由于 Percept™ 在纯感知模式下每 `3.0 s`（`AveragingDurationInMilliSeconds = 3000`）才输出一个无重叠的硬件平均块，临床测试时每档电流建议**至少维持 `6 秒`（`>= 2 × AveragingDuration`）**以保底生成纯净平台点（`●` 稳态 `>= 4` 块；`○` 短时 `1–3` 块，需连续累计 `>= 6` 块触发 `ED20`）。若采用 `< 3 秒/档` 连续递增调流，算法会按窗口平均 `mA` 因果分箱（`◇` 空心菱形）；遇到单步陡降时自动推进至 `起效后拐点档位` 或包裹 `跃变前平台档位`，始终确保 `I_min < I_max` 且 `建议上阈值 > 建议下阈值`。

---

## 4. 方向性触点排序（`MCR`）、比例电流分流与电极阻抗指标

???+ question "单极触点审查（`MCR`）中三种已发表投影方法（`Behnke 1/d²`、`Strelow 1/d`、`Busch`）有何区别？纯环形记录与方法一致性如何处理？"
    在 **SenSight™ `1-3-3-1` 方向性电极（`B33005` / `B33015`，`r = 0.65 mm`）** 上，Percept™ 采集 **15 路双极电位差**（`0–1`、`1–2`、`2–3`、`0–2`、`1–3`、`0–3` 以及第 `1`、`2` 层内与层间共 `9` 组方向性配对），但不采集 `0–1A/B/C` 或 `3–2A/B/C`。CommonSense 默认在 `1A–2C` 上展示三种方向性方法的 **`方法一致性`**（各方法独立按最大值 `= 100` 归一化展示）：

    - **Behnke 逆平方投影（`1/d²`，2025）：** 在 `9` 个方向性分段双极中点上对 `1A–2C` 计算未归一化逆平方求和 \(S_c = \sum_b P_b / \|\mathbf{x}_c - \mathbf{m}_b\|^2\)（Behnke et al., 2025, 2026）。
    - **Strelow 衍生方向性分段估计（`1/d`，2022）：** 仅对直接连接分段触点 \(c \in \{1A..2C\}\) 的水平与纵向分段双极对计算端点 `1/d` 加权平均（源自 Strelow et al., 2022 与 OSF MATLAB `osf.io/94yfw/` 的空间加权公式，并与原文献先定环层再定方位的分层流程明确区分）。
    - **Busch 逐频点比值投影（`纵向 × 侧翼环`，2023）：** 对 `1A–2C` 逐频点计算纵向分段功率占比与侧翼环功率谱（第 `1` 层配 `0–2`，第 `2` 层配 `1–3`）的乘积并在目标频段内积分（Busch et al., 2023）。
    - **环形触点排序（`3389`/`3387`/`3391` 或纯环形记录）与方法一致性：** 在 `4` 环全向电极或仅含 `6` 组环形配对（`0–1`、`1–2`、`2–3`、`0–2`、`1–3`、`0–3`）的记录中，CommonSense 采用 **Strelow 环形层级估计**（`0:{01,02,03}`、`1:{01,12,13}`、`2:{02,12,23}`、`3:{03,13,23}`），并将 `Behnke` 与 `Busch` 明确标为不可用（`缺少分段触点记录`）。在方向性记录中，**`方法一致性`** 明确报告 `3/3 种方法一致`、`2/3 种方法一致`、`2/2 种可用方法一致`、`单一方法估计` 或 `触点选择无共识`（`1/1/1` 分歧或并列最高分时），绝不通过跨方法平均合成单一优胜触点。

??? question "`MCR` 摘要卡片上的 `z_CoG (mm)`、`θ_CoG (°)`、`DSI`、`180° 相位反转`、`wPLI` 与 `LZC` 分别代表什么？"
    - **轴向与方位角三维质心（`z_CoG` 单位 `mm`，`θ_CoG` 单位 `°`）：** 步骤 3 沿电极轴向（在 `B33005` 上从触点 `0` 中心 `z = 0.0 mm` 至触点 `3` 中心 `6.0 mm`，中心间距 `2.0 mm`）及绕电极 `360°` 圆周方向（前侧 `A = 0°`、`B = 120°`、`C = 240°`）估计出的三维空间电偶极子位置。
    - **方向选择性指数（`DSI`，`0–1`）与探索性 `5%` 电流分流：** 衡量最优环层内 `A`、`B`、`C` 三枚分段触点之间的径向非对称程度。当 **`DSI >= 0.20`** 时，CommonSense 应用探索性 **`120°` 三脚架正弦定理软件几何启发式算法** 按 **`5%` 程控步长** 量化分流比例（例如 `1A 70% / 1B 30%`）；当 **`DSI < 0.12`** 时，径向非对称性微弱，提示考虑 **`全向整环模式（33% / 33% / 34%）`** 以节省刺激器电池能耗。
    - **`180° 相位反转` 与 `同轮次 wPLI`（`0–1`）：** 同轮次跨越局灶性电偶极子两侧的同步相邻双极对（例如环绕触点 `1` 的 `0–1` 与 `1–2`）会呈现反相（`~180°`）极性倒置；而 **加权相位滞后指数（`wPLI`；Vinck et al., 2011）** 则用于区分真实的非零延迟神经同步耦合与零延迟容积传导。
    - **无周期性 Beta 峰时的 `无法判定` 策略与 `Lempel–Ziv 复杂度（LZC）` 提示：** 约 `15–20%` 的帕金森病大脑半球在关刺激状态下缺乏离散 Beta 周期峰（`BF_01 > 3`；Darcy et al., 2022）。当所有通道的 `FOOOF` 周期峰显著度均为零时，CommonSense 会将 Beta 触点排序明确标为 **无法判定** 而绝不静默替换为 `LZC`，同时保留非线性波形复杂度（**`LZC`**；Lempel & Ziv, 1976）作为独立的探索性参考指标。

??? question "为何同步开启 `BrainSense™` / `aDBS` 感知必须使用 `0–2`、`1–3` 或 `0–3`？床旁治疗窗（`TW`）融合是如何工作的？"
    为了在同步发放电刺激期间利用共模抑制抵消高幅刺激脉冲，Percept™ 硬件要求配置 **对称夹持在激活刺激阴极两侧的环形感知触点**（Medtronic plc, `UC202218323b EN`; Thenaisie et al., 2021; Binder et al., 2023）：

    - 在 **第 `1` 层（`1A/1B/1C`）** 刺激时，必须使用 **`0–2`** 进行双极感知。
    - 在 **第 `2` 层（`2A/2B/2C`）** 刺激时，必须使用 **`1–3`** 进行双极感知。
    - 跨 **第 `1 + 2` 双层** 联合刺激时，必须使用最外侧宽双极 **`0–3`** 感知；而以最外端 **触点 `0` 或 `3`** 作为单极阴极时则 **仅支持开环 `cDBS`**（同侧电极上不存在对称侧翼环）。
    - **床旁临床治疗窗（`TW = 副作用阈值 − 起效阈值`，单位 `mA`）：** 在标签页 1 录入床旁实测 `mA` 阈值后，系统会将归一化电生理 LFP 得分（`50%`）与归一化临床 `TW`（`50%`）等权融合，自动降低内囊副作用阈值偏低触点的综合推荐顺位。

??? question "CommonSense 的电极阻抗（`Ω`）复核分类与 `|ΔZ| >= 400 Ω` 标记代表什么？"
    在 **`Impedance`** 模块中，CommonSense 将 **当前激活的刺激/感知触点** 与 **未启用的闲置触点** 分开列示，并应用以下非诊断性临床复核分类：

    - **`< 250 Ω`（低阻抗复核）：** 提示潜在的导线绝缘层磨损或短路风险（若 `.json` 元数据中自带程控仪短路阈值，则优先采用该设备阈值）。
    - **`250 – 3,000 Ω`（典型工作阻抗范围）：** 环形触点（通常 `~500–1,500 Ω`）与表面积较小的方向性分段触点（通常 `~1,000–2,800 Ω`）术后预期的正常电极-组织界面阻抗区间。
    - **`3,001 – 4,000 Ω`（偏高关注）与 `> 4,000 Ω`（高阻抗 / 断路复核）：** 提示排查术后急性期微气泡、电极周围胶质包膜增生，或延伸导线/电极断裂风险——若该触点恰好属于对称 BrainSense™ 双极感知配对（`0–2`、`1–3`、`0–3`）之一，阻抗失衡还会显著放大心电 ECG 伪迹拾取。
    - **`|ΔZ| >= 400 Ω`（跨随访纵向漂移标记）：** 高亮标出多份合并 `.json` 随访间的显著阻抗变化（例如术后早期胶质包裹趋稳过程或新发导体异常）。最终的断路/短路硬件定性诊断请始终以 Medtronic 医生程控仪实测结果为准。

---

## 参考文献

1. **Medtronic plc.** *Medtronic Percept™ PC and Percept™ RC Neurostimulators with BrainSense™ Technology: Sensing White Paper.* Medtronic Technical Manual `UC202012929dEN`.
2. **Medtronic plc.** *BrainSense™ Technology Clinical & Scientific Compendium.* Medtronic Clinical Compendium `UC202218323b EN`.
3. **Thenaisie Y, Palmisano C, Canessa A, et al.** (2021). *Towards adaptive deep brain stimulation: clinical and technical notes on a novel commercial device for chronic brain sensing.* **Journal of Neural Engineering**, 18(4), 042002. DOI: [10.1088/1741-2552/ac1d5b](https://doi.org/10.1088/1741-2552/ac1d5b).
4. **Stanslaski S, Summers RLS, Tonder L, et al.** (2024). *Sensing data and methodology from the Adaptive DBS Algorithm for Personalized Therapy in Parkinson's Disease (ADAPT-PD) clinical trial.* **npj Parkinson's Disease**, 10, 174. DOI: [10.1038/s41531-024-00772-5](https://doi.org/10.1038/s41531-024-00772-5).
5. **Neumann WJ, Gilron R, Little S, Tinkhauser G.** (2023). *Adaptive deep brain stimulation: From experimental evidence toward clinical implementation.* **Movement Disorders**, 38(6), 937–948. DOI: [10.1002/mds.29354](https://doi.org/10.1002/mds.29354).
6. **van Rheede JJ, Feldmann LK, Busch JL, et al.** (2022). *Diurnal modulation of subthalamic beta oscillatory power in Parkinson's disease patients during deep brain stimulation.* **npj Parkinson's Disease**, 8(1), 88. DOI: [10.1038/s41531-022-00350-7](https://doi.org/10.1038/s41531-022-00350-7).
7. **Busch JL, Kaplan J, Habets JGV, et al.** (2024). *Single threshold adaptive deep brain stimulation in Parkinson's disease depends on parameter selection, movement state and controllability of subthalamic beta activity.* **Brain Stimulation**, 17(1), 125–133. DOI: [10.1016/j.brs.2024.01.007](https://doi.org/10.1016/j.brs.2024.01.007).
8. **Kühn AA, Kupsch A, Schneider GH, Brown P.** (2006). *Reduction in subthalamic 8–35 Hz oscillatory activity correlates with clinical improvement in Parkinson's disease.* **European Journal of Neuroscience**, 23(7), 1956–1960. DOI: [10.1111/j.1460-9568.2006.04717.x](https://doi.org/10.1111/j.1460-9568.2006.04717.x).
9. **Feldmann LK, Neumann WJ, Krause P, et al.** (2021). *Subthalamic beta band suppression reflects effective neuromodulation in chronic recordings.* **European Journal of Neurology**, 28(7), 2372–2377. DOI: [10.1111/ene.14801](https://doi.org/10.1111/ene.14801).
10. **Feldmann LK, Lofredi R, Neumann WJ, et al.** (2022). *Toward therapeutic electrophysiology: beta-band suppression as a biomarker in chronic local field potential recordings.* **npj Parkinson's Disease**, 8(1), 44. DOI: [10.1038/s41531-022-00301-2](https://doi.org/10.1038/s41531-022-00301-2).
11. **Binder T, Lange F, Pozzi NG, et al.** (2023). *Feasibility of local field potential-guided programming for deep brain stimulation in Parkinson's disease: A comparison with clinical and neuro-imaging guided approaches in a randomized, controlled pilot trial.* **Brain Stimulation**, 16(5), 1243–1251. DOI: [10.1016/j.brs.2023.08.017](https://doi.org/10.1016/j.brs.2023.08.017).
12. **Swinnen BEKS, Stam MJ, Buijink AWG, et al.** (2023). *Employing LFP recording to optimize stimulation location and amplitude in chronic DBS for Parkinson's disease: A proof-of-concept pilot study.* **Deep Brain Stimulation**, 2, 1–5. DOI: [10.1016/j.jdbs.2023.05.003](https://doi.org/10.1016/j.jdbs.2023.05.003).
13. **Neumann WJ, Sorkhabi MM, Benjaber M, Feldmann LK, et al.** (2021). *The sensitivity of ECG contamination to surgical implantation site in brain computer interfaces.* **Brain Stimulation**, 14(5), 1301–1306. DOI: [10.1016/j.brs.2021.08.016](https://doi.org/10.1016/j.brs.2021.08.016).
14. **Stam MJ, van Wijk BCM, Sharma P, Beudel M, et al.** (2023). *A comparison of methods to suppress electrocardiographic artifacts in local field potential recordings.* **Clinical Neurophysiology**, 146, 147–161. DOI: [10.1016/j.clinph.2022.11.011](https://doi.org/10.1016/j.clinph.2022.11.011).
15. **Petersen E, Sauer J, Graßhoff J, Rostalski P.** (2020). *Removing Cardiac Artifacts from Single-Channel Respiratory Electromyograms.* **IEEE Access**, 8, 30905–30917. DOI: [10.1109/ACCESS.2020.2972731](https://doi.org/10.1109/ACCESS.2020.2972731); **Petersen E.** (2021). *Model-Based Probabilistic Inference for Monitoring Respiratory Effort Using the Surface Electromyogram* (`PATS` state-space cardiac subtraction, University of Lübeck).
16. **Dastin-van Rijn EM, Provenza NR, Calvert JS, Gilron R, et al.** (2021). *Uncovering biomarkers during therapeutic neuromodulation with PARRM: Period-based Artifact Reconstruction and Removal Method.* **Cell Reports Methods**, 1(2), 100010. DOI: [10.1016/j.crmeth.2021.100010](https://doi.org/10.1016/j.crmeth.2021.100010).
17. **Donoghue T, Haller M, Peterson EJ, et al.** (2020). *Parameterizing neural power spectra into periodic and aperiodic components.* **Nature Neuroscience**, 23(12), 1655–1665. DOI: [10.1038/s41593-020-00744-x](https://doi.org/10.1038/s41593-020-00744-x).
18. **Wilson LE, da Silva Castanheira J, Kinder BL, Baillet S.** (2024). *Model selection for spectral parameterization (`ms-specparam`).* **bioRxiv**, DOI: [10.1101/2024.08.01.606216](https://doi.org/10.1101/2024.08.01.606216).
19. **Tinkhauser G, Pogosyan A, Little S, et al.** (2017a). *The modulatory effect of adaptive deep brain stimulation on beta bursts in Parkinson's disease.* **Brain**, 140(4), 1053–1067. DOI: [10.1093/brain/awx010](https://doi.org/10.1093/brain/awx010).
20. **Tinkhauser G, Pogosyan A, Tan H, et al.** (2017b). *Beta burst dynamics in Parkinson's disease OFF and ON dopaminergic medication.* **Brain**, 140(11), 2968–2981. DOI: [10.1093/brain/awx252](https://doi.org/10.1093/brain/awx252).
21. **Tort ABL, Komorowski R, Eichenbaum H, Kopell N.** (2010). *Measuring phase-amplitude coupling between neuronal oscillations of different frequencies.* **Journal of Neurophysiology**, 104(2), 1195–1210. DOI: [10.1152/jn.00106.2010](https://doi.org/10.1152/jn.00106.2010).
22. **Berman JI, McDaniel J, Liu S, et al.** (2012). *Variable bandwidth filtering for improved sensitivity of cross-frequency coupling metrics.* **Brain Connectivity**, 2(3), 155–163. DOI: [10.1089/brain.2012.0085](https://doi.org/10.1089/brain.2012.0085).
23. **Strelow JN, Dembek TA, Baldermann JC, et al.** (2022). *Local Field Potential-Guided Contact Selection Using Chronically Implanted Sensing Devices for Deep Brain Stimulation in Parkinson's Disease.* **Brain Sciences**, 12(12), 1726. DOI: [10.3390/brainsci12121726](https://doi.org/10.3390/brainsci12121726).
24. **Busch JL, Kaplan J, Bahners BH, et al.** (2023). *Local Field Potentials Predict Motor Performance in Deep Brain Stimulation for Parkinson's Disease.* **Movement Disorders**, 38(12), 2185–2196. DOI: [10.1002/mds.29626](https://doi.org/10.1002/mds.29626).
25. **Behnke JK, Peach RL, Habets JGV, Busch JL, et al.** (2025). *Long-Term Stability of Spatial Distribution and Peak Dynamics of Subthalamic Beta Power in Parkinson's Disease Patients.* **Movement Disorders**, 40(6), 1070–1081. DOI: [10.1002/mds.30169](https://doi.org/10.1002/mds.30169).
26. **Behnke JK, Peach R, et al.** (2026). *Predicting Optimal Deep Brain Stimulation Contacts for Parkinson's Disease Using Directionally Resolved Beta Power.* **npj Parkinson's Disease**, DOI: [10.1038/s41531-026-01380-1](https://doi.org/10.1038/s41531-026-01380-1).
27. **Darcy N, Lofredi R, Al-Fatly B, et al.** (2022). *Spectral and spatial distribution of subthalamic beta peak activity in Parkinson's disease patients.* **Experimental Neurology**, 356, 114150. DOI: [10.1016/j.expneurol.2022.114150](https://doi.org/10.1016/j.expneurol.2022.114150).
28. **Vinck M, Oostenveld R, van Wingerden M, Battaglia F, Pennartz CMA.** (2011). *An improved index of phase-synchronization for electrophysiological data in the presence of volume-conduction, noise and sample-size bias.* **NeuroImage**, 55(4), 1548–1565. DOI: [10.1016/j.neuroimage.2011.01.055](https://doi.org/10.1016/j.neuroimage.2011.01.055).
29. **Lempel A, Ziv J.** (1976). *On the complexity of finite sequences.* **IEEE Transactions on Information Theory**, 22(1), 75–81. DOI: [10.1109/TIT.1976.1055501](https://doi.org/10.1109/TIT.1976.1055501).
