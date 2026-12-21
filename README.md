# ACLllmcontrol (H4.7)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![CI](https://github.com/hmmmmmm555/ACLllmcontrol/actions/workflows/ci.yml/badge.svg)](https://github.com/hmmmmmm555/ACLllmcontrol/actions/workflows/ci.yml)
[![Version](https://img.shields.io/badge/Release-H4.7%20(v9.2)-brightgreen.svg)](CHANGELOG.md)

UR5e + MuJoCo 双隧道解剖 ACL 重建仿真与 **LLM 主导（Chief Surgeon）** 多智能体手术安全控制、视觉驾驶舱及高可靠组织治理框架。

> **扩展文档**：[前沿调研与消融设计](docs/RESEARCH_AND_DESIGN.md) · [更新日志](CHANGELOG.md) · [外部依赖清单](docs/DEPENDENCIES.md) · [实验报告总账](artifacts/reports/EXPERIMENTS_INDEX.md) · [贡献指南](CONTRIBUTING.md) · [安全策略](SECURITY.md)

---

## 一、核心架构

系统遵循**“LLM 作为手术唯一直线主导者 + 参谋量化情报 + 根信任安全底线”**的四层解耦架构：

```text
  [Chief Surgeon LLM (DeepSeek-V4.1-Flash-1214 / Multimodal)]
    ├─ 双速认知路由 (CognitiveRouter: System-1 快思考 / System-2 慢思考自适应升档)
    ├─ 8 工具并行诊断工具箱 (SurgicalToolBox: 几何/配准/护栏/误差/ROI/恢复/避障候选/SPC-FMEA态势)
    ├─ 1280×960 手术视觉驾驶舱 (h4_cockpit.py: 3×4:3 相机 + 零真值 AR/SoM + CBF 雷达 + 10 按钮 GUI)
    └─ 主刀治理指令 (plan_id 审批 / L1-L4 权变授权 & step_scale / WHO 四眼双签 / 魔鬼代言人裁决)
                 │
                 ▼  (显式主刀指令 + 独立参谋 QA 双钥匙核验)
  ╔══════════════════════════════════════════════════════════════════╗
  ║  H4.7 高可靠组织治理与根信任安全底线 (h4_governance + h4_shield)  ║
  ║  1. SPC 统计过程控制 (EWMA + 趋势规则) + 动态 FMEA (RPN=S×O×D)    ║
  ║  2. 权变领导与动态控制跨度 (L1-L4 伸缩，LLM 主动收紧 100% 优先)   ║
  ║  3. WHO 阶段门控四眼双签 (SIGN_IN / TIME_OUT / SIGN_OUT) + 红队   ║
  ║  4. RoboGuard 不变式 + 避障方案否决 + 离散 CBF + 幻觉复算闸门     ║
  ╚══════════════════════════════════════════════════════════════════╝
                 │                            │ (安灯停线 / 漂移预警 / 拒签)
                 ▼ (合规且安全投影后的短段)     ▼
     [UR5e 双骨独立光学追踪 + 避障轨迹 + h5_trace 字节归档]  [SRT-H 有界自愈 & 高低频双监]
```

### 核心特性
- **真实双隧道解剖 ACL 重建**：独立胫骨（26 mm）+ 股骨（36 mm，37° 解剖夹角）双隧道、9 通道 HSV 零重叠双骨纯视觉追踪、穿刺前动腿与屈膝角实时感知、全流程严格 `TARGET_FROM_TRUTH = 0`。
- **视觉驾驶舱与零真值避障**：将 3 路相机压缩合成单张 `1280×960` AR/SoM 驾驶舱（载荷压缩 ~75%）；底层先规划多候选无碰路径交由主刀 LLM 显式审批 `plan_id`，并由安全护栏执行根信任否决。
- **高可靠组织治理（H4.7）**：直线-参谋 RACI、例外管理 MBE、安灯停线与 PDCA 闭环、SPC 领先指标控制图 + 动态 FMEA、LLM 主导的 `L1–L4` 权变授权与步长缩放、WHO 四眼双签门控与有界魔鬼代言人质询。
- **全链路留痕与离线复现**：字节级通信归档（`h5_trace` / `h5_audit` / `h5_replay`）、思考链与 Token/费用自动核算（`h4_telemetry`）、15 套件离线自测（含 181 项 H4 创新断言）。

---

## 二、仓库结构

```text
ACLllmcontrol/
├── .github/                   # GitHub Actions CI 工作流与 Issue 模板
├── artifacts/                 # 视觉驾驶舱样图、消融基准与精简中文实验总账
├── config/                    # 配置模板与双隧道 / 多点病例定义
├── docs/                      # 前沿调研设计文档与外部依赖说明
├── scripts/                   # 统一启动入口 (launch_h4.py) 与离线测试运行器 (run_tests.py)
├── src/
│   ├── _paths.py              # 统一路径解析与模块引导
│   ├── core/                  # MuJoCo 仿真、双骨导航、授权、逆解与主循环 (h3_*.py)
│   ├── procedures/            # 术式与动作声明层 (procedure*.py, actions.py)
│   ├── workflow/              # 阶段图规划、独占游标与配准渲染 (h6_*.py)
│   ├── governance/            # 组织治理、安全护栏、避障、驾驶舱、认知路由与总控 (h4_*.py)
│   └── audit/                 # 字节级留痕、审计、离线回放与冻结脚本 (h5_*.py)
├── tests/                     # 15 个离线回归与创新自测套件 (selftest_*.py)
├── .gitattributes             # 跨平台行尾与二进制资产规范
├── .gitignore                 # 排除本地密钥配置、runs/ 与中间产物
├── CHANGELOG.md               # 完整版本更新日志
├── CITATION.cff               # GitHub 标准学术引用元数据
├── CONTRIBUTING.md            # 贡献与工程红线规范
├── LICENSE                    # MIT 开源许可证
├── pyproject.toml             # PEP 621 项目元数据与工具配置
├── README.md                  # 项目门面文档
├── requirements.txt           # 第三方 Python 依赖清单
└── SECURITY.md                # 安全漏洞报告与非临床科研免责声明
```

---

## 三、安装与快速开始

### 1. 安装依赖（Python 3.10+）

```bash
pip install -r requirements.txt
```

如需运行在线 LLM / Vision 实验，将 [config/h4_user_config.example.json](config/h4_user_config.example.json) 复制为根目录下的 `h4_user_config.json`（已被 `.gitignore` 忽略，绝不会入库）并填入 `api.api_key`。

### 2. 常用命令（Windows PowerShell / Linux / macOS）

```bash
# 1) 脱敏配置体检（不启仿真、不发网络请求）
python scripts/launch_h4.py --dry-run

# 2) 一键静态编译 + 全部 15 个离线自测套件（零外网）
python scripts/run_tests.py

# 3) 零 API 离线试跑双隧道全流程
python scripts/launch_h4.py --offline --procedure acl:dual_tunnel --run-id h4_offline_dual

# 4) 填好 api.api_key 并将 api.allow_api 设为 true 后正式联网运行
python scripts/launch_h4.py --run-id h4_api_01

# 5) 命令行临时切换消融开关（示例）
python scripts/launch_h4.py --run-id h4_gui_01 --cockpit-mode gui_click --thinking-policy adaptive --parallel-tools

# 6) 运维：刷新实验台账 / 清理临时产物 / 推送前隐私体检
python src/governance/h4_run_manager.py rebuild-index
python src/governance/h4_run_manager.py clean --clean-xml
python src/governance/h4_run_manager.py privacy-check
```

### 常用消融与治理开关
- 认知与视觉：`--thinking-policy {adaptive,always_on,always_off,omit}`、`--cockpit-mode {off,hybrid_vision,gui_click}`、`--no-cockpit-ar`、`--parallel-tools`
- 安全与治理：`--no-shield`、`--no-recovery`、`--no-spc-fmea`、`--no-dynamic-delegation`、`--dual-key-gates` / `--no-dual-key-gates`、`--devils-advocate` / `--no-devils-advocate`

---

## 四、实测样图与实验报告

- **视觉驾驶舱样图**：[AR/SoM 叠加版](artifacts/sample_cockpit_1280x960_ar.png) · [无叠加对照版](artifacts/sample_cockpit_1280x960_raw.png)
- **离线消融基准**：[ablation_report.md](artifacts/ablation_report.md) · [ablation_summary.json](artifacts/ablation_summary.json)
- **历史实验总账**：[EXPERIMENTS_INDEX.md](artifacts/reports/EXPERIMENTS_INDEX.md)

---

## 五、引用与许可

- **学术引用**：仓库内置标准 [CITATION.cff](CITATION.cff)，可直接通过 GitHub 右侧栏 **"Cite this repository"** 导出 BibTeX / APA 引用格式。
- **开源协议**：本项目基于 **[MIT License](LICENSE)** 开源。
- **科研免责声明**：本项目仅用于机器人仿真与大模型安全控制学术研究，**非临床医疗器械，严禁用于任何真实临床诊断或手术操作**（详见 [SECURITY.md](SECURITY.md)）。
