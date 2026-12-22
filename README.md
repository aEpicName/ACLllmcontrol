# ACLllmcontrol (H4.8)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![CI](https://github.com/hmmmmmm555/ACLllmcontrol/actions/workflows/ci.yml/badge.svg)](https://github.com/hmmmmmm555/ACLllmcontrol/actions/workflows/ci.yml)
[![Version](https://img.shields.io/badge/Release-H4.8%20(v10.0)-brightgreen.svg)](CHANGELOG.md)

UR5e + MuJoCo 双隧道解剖 ACL 重建仿真与 **LLM 主导（Chief Surgeon）** 流式多模态手术安全控制与精简高可靠治理框架。

> **扩展文档**：[前沿调研与消融设计](docs/RESEARCH_AND_DESIGN.md) · [更新日志](CHANGELOG.md) · [外部依赖清单](docs/DEPENDENCIES.md) · [实验报告总账](artifacts/reports/EXPERIMENTS_INDEX.md) · [贡献指南](CONTRIBUTING.md) · [安全策略](SECURITY.md)

---

## 一、核心架构（经消融实证精简的 H4.8 流式控制闭环）

系统遵循**“LLM 唯一直线主导 + Skydive 风格连续流式输入 + 参谋量化预警 + 根信任物理底线”**的四层解耦架构（已在 H4.8 主动移除经消融判定为低收益/重叠的静态 `RACI_MATRIX`、WHO 四眼双签重包装层与 `gui_click` 假按钮）：

```text
  [Continuous Sensor & Multi-Cam Stream (h4_stream.py)]
    ├─ SurgicalStreamBuffer: 64×48 视觉 L1 关键帧门控(-60% 冗余帧) + 8 帧针尖 3D 轨迹残影 + 时序速度流
    ├─ StreamSessionManager: 常驻前缀缓存流会话(81.9% Prefix Cache 命中潜力 / -52.4% 增量载荷)
    └─ Preemptible SSE (send_body_stream): 动腿/屈膝/换版/停机锁毫秒级中途抢占中断(-75% 过期空等)
                 │
                 ▼
  [Chief Surgeon LLM (DeepSeek-V4.1-Flash-1214 / Multimodal)]
    ├─ 双速认知路由 (CognitiveRouter: System-1 中位 2.1-2.7s / System-2 仅在异常与边界升档)
    ├─ 8 工具并行诊断工具箱 (SurgicalToolBox: 几何/配准/护栏/误差/ROI/恢复/避障候选/SPC-FMEA态势)
    ├─ 1280×960 时空流式驾驶舱 (h4_cockpit.py: 3 路 AR+轨迹残影 + CBF 雷达 + 16 帧示波器 + 关键帧流)
    └─ 主刀治理指令 (plan_id 避障签批 / L1-L4 权变授权 & step_scale / 魔鬼代言人裁决)
                 │
                 ▼
  ╔══════════════════════════════════════════════════════════════════╗
  ║  精简高可靠治理与根信任安全护栏 (h4_governance + h4_shield)        ║
  ║  1. RoboGuard 不变式(含未结案物理安灯 & 视觉停机令拦截) + 离散 CBF  ║
  ║  2. 避障方案根信任否决 + 收紧横偏幻觉闸门(1.0mm) + SVD 误差耦合    ║
  ║  3. MBE 例外委派(54-63%) + 安灯 PDCA 闭环 + SPC/FMEA 慢漂移预警    ║
  ║  4. LLM 主导 L1-L4 动态步长缩放 + 临界灰区有界魔鬼代言人质询       ║
  ╚══════════════════════════════════════════════════════════════════╝
                 │                            │ (安灯停线 / 漂移预警 / 抢占重发)
                 ▼ (合规且安全投影后的短段)     ▼
     [UR5e 双骨独立光学追踪 + 避障轨迹 + h5_trace 字节归档]  [SRT-H 有界自愈 & 高低频双监]
```

### 经实证验证的核心特性
- **Skydive 风格连续流式输入（H4.8）**：`SurgicalStreamBuffer` 视觉关键帧门控压低 **60.0%** 冗余画面上传；`StreamSessionManager` 在真实 48 轮双隧道快照回放中实现 **-52.4%** 增量字节压缩与 **81.9%** Prefix KV Cache 前缀复用；`send_body_stream` 在推理中途发生动腿/换版时毫秒级抢占掐断（`StreamPreempted`），消除长尾 `STALE_EPOCH` 空等。
- **真实双隧道解剖 ACL 重建**：独立胫骨（26 mm）+ 股骨（36 mm，37° 解剖夹角）双隧道、9 通道 HSV 零重叠双骨纯视觉追踪、穿刺前动腿与屈膝角空中刹停交权、全流程严格 `TARGET_FROM_TRUTH = 0`。
- **时空融合视觉驾驶舱与零真值避障**：3 路相机融合 8 帧针尖运动残影、16 帧实时示波器与关键帧差分流压入单张 `1280×960` PNG（载荷压缩 **72.8%**）；底层先规划多候选无碰路径交由主刀 LLM 显式审批 `plan_id`，安全护栏硬否决碰撞方案。
- **全链路留痕与离线复现**：字节级通信归档（`h5_trace` / `h5_audit` / `h5_replay`，含流式会话逐字节重放）、思考链与 Token/费用自动核算（`h4_telemetry`）、15 套件离线自测（含 176 项 H4 创新与流式断言）。

---

## 二、仓库结构

```text
ACLllmcontrol/
├── .github/                   # GitHub Actions CI 工作流与 Issue 模板
├── artifacts/                 # 时空流式驾驶舱样图、消融基准与精简中文实验总账
├── config/                    # 配置模板与双隧道 / 多点病例定义
├── docs/                      # 前沿调研设计文档与外部依赖说明
├── scripts/                   # 统一启动入口 (launch_h4.py) 与离线测试运行器 (run_tests.py)
├── src/
│   ├── _paths.py              # 统一路径解析与模块引导
│   ├── core/                  # MuJoCo 仿真、双骨导航、授权、逆解、主循环与 SSE 流客户端 (h3_*.py)
│   ├── procedures/            # 术式与动作声明层 (procedure*.py, actions.py)
│   ├── workflow/              # 阶段图规划、独占游标与配准渲染 (h6_*.py)
│   ├── governance/            # 流式引擎 (h4_stream)、驾驶舱、护栏、避障、精简治理与总控 (h4_*.py)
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

# 4) 填好 api.api_key 并将 api.allow_api 设为 true 后正式联网运行（默认开启流式输入 + SSE 抢占）
python scripts/launch_h4.py --run-id h4_api_01

# 5) 命令行临时切换消融开关（示例）
python scripts/launch_h4.py --run-id h4_stream_01 --stream-sse --stream-prefix-cache --thinking-policy adaptive --parallel-tools

# 6) 运维：刷新实验台账 / 清理临时产物 / 推送前隐私体检
python src/governance/h4_run_manager.py rebuild-index
python src/governance/h4_run_manager.py clean --clean-xml
python src/governance/h4_run_manager.py privacy-check
```

### 常用消融与流式开关
- 流式与视觉：`--cockpit-mode {off,hybrid_vision}`、`--no-cockpit-ar`、`--no-stream`、`--stream-sse` / `--no-stream-sse`、`--stream-prefix-cache` / `--no-stream-prefix-cache`
- 认知与治理：`--thinking-policy {adaptive,always_on,always_off,omit}`、`--parallel-tools`、`--no-shield`、`--no-recovery`、`--no-spc-fmea`、`--no-dynamic-delegation`、`--devils-advocate` / `--no-devils-advocate`

---

## 四、实测样图与实验报告

- **时空流式驾驶舱样图**：[AR+轨迹残影+示波器版](artifacts/sample_cockpit_1280x960_ar.png) · [无 AR 对照版](artifacts/sample_cockpit_1280x960_raw.png)
- **离线消融基准**：[ablation_report.md](artifacts/ablation_report.md) · [ablation_summary.json](artifacts/ablation_summary.json)
- **历史实验总账**：[EXPERIMENTS_INDEX.md](artifacts/reports/EXPERIMENTS_INDEX.md)

---

## 五、引用与许可

- **学术引用**：仓库内置标准 [CITATION.cff](CITATION.cff)，可直接通过 GitHub 右侧栏 **"Cite this repository"** 导出 BibTeX / APA 引用格式。
- **开源协议**：本项目基于 **[MIT License](LICENSE)** 开源。
- **科研免责声明**：本项目仅用于机器人仿真与大模型安全控制学术研究，**非临床医疗器械，严禁用于任何真实临床诊断或手术操作**（详见 [SECURITY.md](SECURITY.md)）。
