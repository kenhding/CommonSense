# 安装与首次启动

根据临床数据隐私与使用场景的不同，CommonSense 支持以下三种运行方式：

1. **离线独立桌面客户端（医院门诊与真实患者数据首选）：** 面向 Windows、macOS 与 Linux 的预打包可执行程序——无需安装 Python 环境，亦无需任何互联网连接。
2. **在线浏览器实时演示版（仅供教学培训与功能评估）：** 零安装网页预览版，内置全匿名 3 次随访纵向示例数据集。
3. **本地 Pixi / Python 源码环境：** 适合需要扩展数字信号处理（DSP）流水线或本地构建文档的临床研究人员与生物医学工程师。

---

## 1. 离线独立桌面客户端

请前往 [**CommonSense GitHub Releases 发布页面**](https://github.com/kenhding/CommonSense/releases) 下载对应操作系统的最新安装包：

| 操作系统 | 推荐安装包 | 备选便携压缩包 |
|---|---|---|
| **Windows (64-bit)** | `Setup_CommonSense_v1.0.0.exe`（安装向导） | `dbs-json-windows-amd64.zip` |
| **macOS (Apple Silicon)** | `Setup_CommonSense_macos_arm64.dmg`（磁盘映像） | — |
| **Linux (Ubuntu / Debian)** | `Setup_CommonSense_ubuntu_amd64.deb` | `dbs-json-linux-x86_64.tar.gz` |

启动后，CommonSense 会自动绑定本地空闲回环端口（例如 `http://127.0.0.1:8501`）并唤醒系统默认桌面浏览器。所有患者 `.json` 导出文件均严格保留在您的本地计算机内存中。

### 首次启动操作系统安全提示与证书放行指南

医院临床工作站通常会对新下载的桌面二进制程序校验商业发行商数字签名。在机构代码签名证书附加至发行包之前，Windows 与 macOS 会在首次启动时弹出一次性安全确认提示（Linux 安装包不会拦截运行）：

=== "Windows (SmartScreen)"

    首次双击运行 `Setup_CommonSense_v1.0.0.exe` 或 `CommonSense.exe` 时，Microsoft Defender SmartScreen 可能会提示 **“Windows 已保护你的电脑 — 未知发布者”（Windows protected your PC — Unknown Publisher）**：

    1. 点击 SmartScreen 对话框中的 **更多信息（More info）**。
    2. 点击 **仍要运行（Run anyway）**（Windows 会记住此次授权，后续启动不再弹窗）。

=== "macOS (Gatekeeper)"

    macOS Gatekeeper 会为从 GitHub 浏览器下载的未签名 `.dmg` / `.app` 附加隔离属性标记（`com.apple.quarantine`）：

    1. 将 **CommonSense** 拖入 `Applications`（应用程序）文件夹。
    2. 在访达（Finder）中，**右键点击**（或按住 `Control` 键点击）**CommonSense.app**，然后选择 **打开（Open）**。
    3. 在弹出的确认框中点击 **打开（Open）**（若使用 macOS Sequoia 及更高版本，也可前往 **系统设置 -> 隐私与安全性 -> 仍要打开** 进行放行）。

    若 Gatekeeper 仍拦截启动，可在 **终端（Terminal）** 中执行一次以下命令以清除下载隔离属性：

    ```bash
    xattr -cr /Applications/CommonSense.app
    ```

=== "Linux (Ubuntu / Debian)"

    Linux 不会强制校验商业 Gatekeeper/SmartScreen 发布者证书。可通过 `apt` 直接安装 Debian 软件包：

    ```bash
    sudo apt install ./Setup_CommonSense_ubuntu_amd64.deb
    ```

    或解压便携版归档包，赋予可执行权限后直接启动：

    ```bash
    tar -xzf dbs-json-linux-x86_64.tar.gz
    chmod +x ./CommonSense
    ./CommonSense
    ```

---

## 2. 在线浏览器实时演示版

如需在任意浏览器中立即体验用户界面与内置的 3 次随访双侧丘脑底核（STN）纵向患者数据集，可直接访问：

- **访问地址：** [**https://percept-dbs-json.streamlit.app/**](https://percept-dbs-json.streamlit.app/)

!!! warning "请勿向公共云演示站点上传含患者身份信息的真实数据"
    公共 Streamlit Cloud 演示版仅限配合内置的 **加载示例数据集（Load Demo Dataset）** 按钮或已彻底去标识化的科研数据使用。在涉及可识别患者信息的日常临床程控工作中，请务必使用 **离线独立桌面客户端** 或医院内网私有部署实例。

---

## 3. 本地源码环境部署（Pixi / Python 3.11）

对于需要扩展信号处理算法或在本地编译文档的转化医学研究人员，CommonSense 采用 [**Pixi**](https://pixi.sh/) 实现跨平台确定性依赖管理（支持 `win-64`、`osx-arm64`、`linux-64`）。

### 安装与运行

```bash
git clone https://github.com/kenhding/CommonSense.git
cd CommonSense
pixi install
pixi run app
```

也可使用双层打包配置（`Python 3.11`）在虚拟环境中按需安装：

```bash
python3.11 -m venv .venv
source .venv/bin/activate

# 选项 A：仅安装无界面 Python 科研工具箱与智能体 SDK（零 Streamlit/Plotly 依赖）
pip install -e .

# 选项 B：安装完整交互式临床工作站（包含 Streamlit、Plotly 与 AgGrid）
pip install -e ".[ui]"
streamlit run main.py
```

关于多中心队列批处理脚本与 LLM/MCP 智能体工具调用用法，请参阅 [**Python 工具箱与智能体 SDK (`commonsense_dbs`)**](../technical/python-toolbox-and-api.md)。

### 本地构建用户手册文档

文档构建依赖（`mkdocs-material` 与 `mkdocstrings[python]`）独立隔离在 `docs/requirements.txt` 中，以确保临床运行环境保持极致轻量：

```bash
pip install -r docs/requirements.txt
mkdocs serve -a 127.0.0.1:8008
```

---

## 下一步

继续阅读 [**3 次随访示例数据集导览**](demo-tour.md)，在 5 分钟内循序体验 CommonSense 的全部核心临床程控工作流。
