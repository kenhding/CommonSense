# 软件架构与零患者隐私（Zero-PHI）诊断体系

CommonSense 采用清晰的 **四层模块化 Python 架构**，既可确定性地编译为面向云端演示的单文件部署包（`deployment/dbs-json/main.py`），亦可打包为跨平台独立离线医院桌面客户端（基于 `PyInstaller`）。

---

## 1. 四层模块化软件架构

```mermaid
flowchart TD
    UI["第 3 层：临床视图层 (view.py + views/*.py)<br/>Streamlit 与 Plotly 图表、AgGrid 表格、SVG 电极示意图"]
    CTRL["第 4 层：工作流控制器 (controller.py)<br/>临床预设路由、会话状态同步与计算缓存编排"]
    MODEL["第 2 层：领域数据模型层 (model.py + core/*)<br/>多 JSON 纵向合并、状态水合、会话快照与摘要报告导出"]
    DSP["第 1 层：纯信号处理引擎 (processor.py + dsp/*.py)<br/>零 Streamlit/UI 依赖 — NumPy、SciPy、PyWavelets、FOOOF"]

    CTRL --> UI
    CTRL --> MODEL
    MODEL --> DSP
    UI -.->|只读绘图数据载荷| MODEL
```

| 架构分层 | 源码模块路径 | 模块边界契约 |
|---|---|---|
| **第 1 层 — 纯数字信号处理引擎** | `dsp/*.py`, `processor.py` | **严禁引入 `streamlit` 或任何 UI 依赖。** 仅接收强类型 NumPy 数组与标准 Python 字典，返回纯数学结果结构体，便于无头自动化测试与离线大规模队列验证。 |
| **第 2 层 — 领域数据模型与核心服务** | `model.py`, `core/config.py`, `core/session_store.py`, `core/report_exporter.py` | 负责多 JSON 按时间纵向合并与去重、电极三维几何参数库、零拷贝 `float64` 信号缓冲区紧缩、`.json` 会话快照序列化，以及独立 `.html` 摘要报告与多语言病历摘要生成。 |
| **第 3 层 — 临床可视化视图层** | `view.py`, `views/*.py`, `assets/*` | 渲染交互式 Plotly 图表、AgGrid 筛选表，以及外部化的 CSS/JS/SVG 视觉模板与本地化字典（`core/asset_loader.py`、`core/i18n.py`）。 |
| **第 4 层 — 控制器与应用入口** | `controller.py`, `main.py`, `entrypoint.py` | 统筹单模态聚焦/多模态平铺导航、数据集指纹缓存失效控制，以及面板级零患者隐私（Zero-PHI）异常隔离边界。 |
| **无界面 Python 工具箱与智能体 SDK** | `commonsense_dbs/__init__.py`, `engine.py`, `tools_api.py` | **零 UI 依赖（不加载 `streamlit`、`plotly`、`st_aggrid`）。** 通过 `PerceptSession`（`32` 个公开接口成员：`27` 个实例方法、`3` 个加载器、`2` 个属性）与 `ENGINE_TOOL_SCHEMAS`（`22` 个 JSON-Schema 工具）完整封装全部 10 类 Percept 模态与信号处理引擎。详见 [Python 工具箱与智能体 SDK](python-toolbox-and-api.md)。 |

### 单文件云部署拓扑编译器（`tools/build_deployment.py`）
面向 Streamlit Community Cloud 在线演示环境（`deployment/dbs-json/main.py`），`tools/build_deployment.py` 通过抽象语法树（AST）校验对模块化源码树进行拓扑缝合，并自动同步静态资源 `assets/` 与示例数据 `demo_data/`：

```bash
pixi run python tools/build_deployment.py
```

---

## 2. 零患者隐私（Zero-PHI）飞行记录仪与机构内部 Webhook 配置

`core/diagnostics.py` 提供了一套完全由用户自主控制、严格保护患者隐私的崩溃隔离与诊断恢复系统（`FlightRecorder` + `scrub_zero_phi_text`）：

- **确定性脱敏剥离字段：** 患者姓名、患者 ID、出生日期、脉冲发生器（IPG）及电极序列号、临床医师随访备注、ISO/欧洲/美式日历日期、原始文件名、电子邮箱地址以及操作系统本地用户目录路径（如 `<USER_HOME>/<name>/...`、`C:\Users\<name>\...`）。
- **仅保留的纯技术诊断骨架：** Python 异常类名、模块代码行号调用栈、匿名化多维数组形状与数据类型骨架（可供 `tools/reproduce_from_issue.py` 本地复现边界条件）及 CommonSense 版本号。

### 可选机构内网错误报告中继配置（供医院信息科 / 实验室私有部署使用）
运行私有部署实例的科研团队或医院 IT 部门，可按需配置轻量级 HTTPS 中继，将经临床医师审阅确认后的 Zero-PHI 脱敏错误报告转发至机构内部代码仓库：

1. 部署一个最小化 HTTPS POST 中继服务，接收 `{ "title": "...", "body": "...", "labels": ["zero-phi-report"] }` JSON 负载，并使用仅授予 `Issues: Read & Write` 最小权限的细粒度令牌转发至 GitHub Issues REST API。
2. 通过环境变量或 `.streamlit/secrets.toml` 配置中继端点 URL：
   ```toml
   BUG_REPORT_WEBHOOK_URL = "https://bugs.example.org/zero-phi-webhook"
   ```
3. 若未配置任何 Webhook URL，CommonSense 将默认提供 **通过邮件客户端报告**（`mailto:`）、**下载匿名诊断文件（`.json`）** 与 **查看匿名诊断负载**，全程保持零外部网络请求。

---

## 3. 离线本地化维护

英文参考、德文及简体中文词典位于 `assets/locales/`。修改译文时，请保留键名、编号占位符、LaTeX 表达式和 Plotly 格式标记。`core/i18n.py` 处理文本、动态模板和图表标签；视图层仅格式化表格单元格和临床编辑器的选项标签，不改变其存储值。`assets/js/widget_i18n.js` 负责下拉菜单的内置标签。

在仓库根目录运行：

```bash
pixi run python tools/audit_localization.py
pixi run python -m unittest unit_tests/test_i18n_offline_localization.py
pixi run python tools/build_deployment.py
pixi run python tools/build_deployment.py --check
```

审计扫描运行时 Python 及 HTML/SVG/JS 资源，检查可静态提取的界面文本是否缺少译文。添加 `--report /tmp/localization-audit.json` 可导出完整清单。明确保留原文的例外记录在 `tools/localization_exemptions.json`。源码检查通过后，仍需在浏览器中验证组合标签、第三方控件和语言切换。修改词典后请重启应用，以清除翻译缓存。
