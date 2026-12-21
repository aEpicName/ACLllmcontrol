# H4 — LLM 主导的通用骨穿刺机器人安全控制、视觉驾驶舱与高可靠治理框架（H4.7）

> 本目录是 `H3v1` 冻结基线的全新创新迭代版本（独立目录，未修改 `H3v1` 任何文件）。  
> 完整前沿调研与论文消融设计见 [docs/RESEARCH_AND_DESIGN.md](docs/RESEARCH_AND_DESIGN.md)；外部历史依赖清单见 [docs/DEPENDENCIES.md](docs/DEPENDENCIES.md)；历史实验总账与单次运行报告汇总见 [artifacts/reports/EXPERIMENTS_INDEX.md](artifacts/reports/EXPERIMENTS_INDEX.md)。

---

## 一、架构总览（LLM 主导的手术高可靠组织架构：零训练 8 维创新）

H4 完整继承 `H3v1` 的四层解耦架构（术式声明 / 流程规划游标 / 多智能体视觉监督 / 授权执行与字节级审计），并围绕**“LLM 作为手术唯一直线主导者（Chief Surgeon）+ 参谋量化情报 + 根信任安全底线”**演进至 **H4.7（v9）**：

```text
  [Chief Surgeon LLM (DeepSeek-V4.1-Flash-1214 / Multimodal)]
    ├─ 双速认知路由 (CognitiveRouter: System-1 快思考 / System-2 慢思考自适应升档)
    ├─ 8 工具并行诊断工具箱 (SurgicalToolBox: 几何/配准/护栏/误差/ROI/恢复/避障候选/SPC-FMEA态势)
    ├─ 1280×960 手术视觉驾驶舱 (h4_cockpit.py: 3×4:3 相机 + 零真值 AR/SoM + CBF雷达 + 10 按钮 GUI)
    └─ LLM 主导治理指令 (plan_id 审批 / L1-L4 权变授权 & step_scale / WHO 四眼双签 / 魔鬼代言人裁决)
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

---

## 二、仓库目录结构与核心文件清单

```text
ACLllmcontrol/
├── README.md                  # 项目总览、架构说明与变更日志
├── .gitignore                 # 严格排除密钥配置、本地 runs/ 与缓存
├── launch_h4.py               # 统一启动入口（离线/在线/消融 CLI）
├── run_tests.py               # 一键静态检查 + 全部 15 个离线自测入口
├── config/                    # 配置模板与双隧道/多点病例定义
├── docs/                      # 前沿调研报告与外部依赖清单
├── src/
│   ├── _paths.py              # 统一路径解析与模块自动引导
│   ├── core/                  # 物理仿真、双骨导航、授权、逆解、主循环与客户端 (h3_*.py, scene_adapter.py)
│   ├── procedures/            # 术式与动作声明层 (procedure*.py, actions.py)
│   ├── workflow/              # 阶段图规划、独占游标、病例与配准渲染 (h6_*.py)
│   ├── governance/            # H4–H4.7 创新治理、护栏、避障、驾驶舱、认知路由与总控 (h4_*.py)
│   └── audit/                 # 字节级留痕、审计、离线回放与归档冻结 (h5_*.py, mark_frozen.py)
├── tests/                     # 全部 15 个离线测试套件 (selftest_*.py)
└── artifacts/                 # 驾驶舱实测样图、消融基准与精简中文实验报告汇总
```

### 1. H4–H4.7 核心创新与入口模块
- `h4_user_config.json`（不入库，模板见 [config/h4_user_config.example.json](config/h4_user_config.example.json)）：用户统一配置文件，集中填写 `api.api_key`、`api.allow_api`、MuJoCo 场景路径与全部 H4 消融参数（已加入 [.gitignore](.gitignore) 防止密钥误提交）。
- [launch_h4.py](launch_h4.py)：H4 统一启动入口，读取 `h4_user_config.json`、自动脱敏打印配置、支持 `--dry-run` / `--offline` 及所有 H4–H4.7 消融命令行覆盖项，密钥仅在进程内存中传递给客户端，绝不落盘到 `runs/<run_id>/config.json`。
- [run_tests.py](run_tests.py)：一键静态编译、AST 语法核验与全部 15 个离线自测套件运行器。
- [src/governance/h4_governance.py](src/governance/h4_governance.py)：**LLM 主导的高可靠组织管理层**——直线-参谋 RACI、例外管理 MBE、安灯拉绳与 PDCA 闭环工单、动态 FMEA（`RPN = S×O×D` 与四级态势）、LLM 主导权变授权与步长缩放（`L1–L4` & `step_scale`）、WHO 阶段门控四眼双签（`SIGN_IN` / `TIME_OUT_FEED` / `TIME_OUT_TUNNEL_SWITCH` / `SIGN_OUT`）及有界 HRO 魔鬼代言人质询。
- [src/governance/h4_obstacle_planner.py](src/governance/h4_obstacle_planner.py)：零真值底层多候选避障规划器（`direct` / `elevated_arc` / `repulsive_detour`，支持术中禁飞障碍球）与高频底层安全监测器（腿移/屈膝角/骨外避障间隙）。
- [src/procedures/procedure_acl_dual.py](src/procedures/procedure_acl_dual.py) & [config/acl_dual_tunnel_case.json](config/acl_dual_tunnel_case.json)：真实临床双隧道解剖 ACL 重建术式（26 mm 胫骨隧道 + 36 mm 独立股骨隧道，37° 解剖夹角，9 通道 HSV 零重叠双骨追踪）。
- [src/governance/h4_telemetry.py](src/governance/h4_telemetry.py) & [src/governance/h4_run_manager.py](src/governance/h4_run_manager.py)：运行级全量信息采集、思考链日志、Token/成本核算、跨实验台账索引、中间产物安全清理、一键审计与推送前隐私安全体检（`privacy-check`）。
- [src/governance/h4_cockpit.py](src/governance/h4_cockpit.py)：`1280×960` 手术视觉驾驶舱合成器、零真值 MuJoCo 3D→2D AR+SoM 投影、像素/`[0..1000]` 确定性按钮点击反解、相机 ROI 局部高清裁切、单图消息组包与抗欺骗解析。
- [src/governance/h4_shield.py](src/governance/h4_shield.py)：RoboGuard 上下文时序不变式校验（`check_action`）、候选避障方案根信任否决（`check_plan_choice`）、虚拟夹具离散 CBF 短段滤波器（`filter_segment`）、代码侧模型自报幻觉复算闸门（`verify_claims`）。
- [src/governance/h4_deepseek_agent.py](src/governance/h4_deepseek_agent.py)：`CognitiveRouter` 双速思考路由器、`SurgicalToolBox` **8 个只读确定性诊断工具**（含 `inspect_obstacle_plans` 与 `inspect_risk_posture`）、遵循严格 `tool_call_id` 回环的并行工具调用引擎 `run_parallel_tool_loop`。
- [src/governance/h4_recovery.py](src/governance/h4_recovery.py)：SRT-H 风格有界闭环恢复引擎（`GEOMETRY_REALIGN` / `OCCLUSION_MICRO_RETREAT` / `STALE_OBS_REOBSERVE` / `SHIELD_VETO_ADJUST`），骨内严格禁止非轴向退避，预算耗尽升级 `REVIEW`。
- [src/governance/h4_error_budget.py](src/governance/h4_error_budget.py)：4 标识物 SVD 构型病态与共面监测（`marker_svd_metrics`）、解析三角化深度误差 `analytical_triang_error_mm`、6 项误差预算分解器 `ErrorBudgetTracker` 与 **H4.7 `SPCControlChart` 统计过程控制图（EWMA + Western Electric 趋势规则）**。
- [tests/selftest_h4_innovations.py](tests/selftest_h4_innovations.py)：H4–H4.7 创新架构 **181 项离线断言自检**（全模块 + 控制器集成 + `h5_replay` 逐字节重放验证）。
- [src/governance/h4_ablation_bench.py](src/governance/h4_ablation_bench.py)：真实 MuJoCo 三相机驾驶舱渲染与 5 组 × 120 场景离线消融基准脚本。
- [docs/RESEARCH_AND_DESIGN.md](docs/RESEARCH_AND_DESIGN.md) & [docs/DEPENDENCIES.md](docs/DEPENDENCIES.md)：前沿调研、消融设计与外部历史依赖说明。
- 实测产出（`artifacts/`）：
  - [sample_cockpit_1280x960_ar.png](artifacts/sample_cockpit_1280x960_ar.png)（真实 MuJoCo 3 相机 + AR/SoM 驾驶舱）
  - [sample_cockpit_1280x960_raw.png](artifacts/sample_cockpit_1280x960_raw.png)（关闭 AR/SoM 对照）
  - [ablation_summary.json](artifacts/ablation_summary.json) / [ablation_report.md](artifacts/ablation_report.md)
  - [EXPERIMENTS_INDEX.md](artifacts/reports/EXPERIMENTS_INDEX.md)（历次离线/模拟/实盘实验总账与精简中文报告汇总）

### 2. 在 H3v1 基线上扩展集成的核心文件（7 个）
- [src/core/h3_config.py](src/core/h3_config.py)：新增 H4–H4.7 全部配置与消融开关（默认 `strict_no_truth_fallback=True`、`enable_spc_fmea=True`、`enable_dynamic_delegation=True`）。
- [src/core/h3_llm_client.py](src/core/h3_llm_client.py)：`build_body()` 支持可选顶层 `thinking`、`tools`、`tool_choice`（默认不设 `max_tokens`，100% 向后兼容）。
- [src/governance/h4_vision_client.py](src/governance/h4_vision_client.py)：`build_messages()` 支持可选顶层 `thinking`。
- [src/workflow/h6_planner.py](src/workflow/h6_planner.py)：`plan()` 透传 `thinking`（默认由 `CognitiveRouter` 路由至 System-2 `enabled`）。
- [src/audit/h5_replay.py](src/audit/h5_replay.py)：重放重建自动保留 `body_gz` 中的 `thinking` / `tools` / `tool_choice`，确保新旧归档及单图驾驶舱归档均逐字节匹配。
- [src/governance/h4_controller.py](src/governance/h4_controller.py)：全链路集成安全护栏、避障审批、高低频监测、SPC+FMEA、LLM 主导权变授权、WHO 四眼双签与魔鬼代言人质询。
- [src/core/h3_run.py](src/core/h3_run.py)：双骨场景、穿刺前行进安灯刹停、自动遥测导出与消融 CLI 参数。

---

## 三、快速运行与验证命令（Windows PowerShell 5.1）

### 0. 一键启动与运维入口（推荐）
打开本地 `h4_user_config.json`（从 [config/h4_user_config.example.json](config/h4_user_config.example.json) 复制），把 DeepSeek Key 填进 `api.api_key`：
```powershell
Set-Location '<PROJECT_ROOT>\experiments\results\H4'

# 1) 仅检查配置（密钥自动脱敏，不启仿真、不发请求）
python launch_h4.py --dry-run

# 2) 零 API 离线试跑完整流程（强制关闭联网、切为 rules/script）
python launch_h4.py --offline --procedure acl:align_recheck --run-id h4_offline_ar

# 3) 填好 api.api_key 并将 api.allow_api 设为 true 后正式联网运行
python launch_h4.py --run-id h4_api_01

# 4) 命令行临时切换消融档位（无需改 JSON）
python launch_h4.py --run-id h4_gui_01 --cockpit-mode gui_click --thinking-policy adaptive --parallel-tools

# 5) 一键全量静态检查 + 全部 15 个离线自测套件（零外网）
python run_tests.py

# 6) 文件管理、缓存/临时XML清理与推送前隐私安全体检
python src/governance/h4_run_manager.py rebuild-index
python src/governance/h4_run_manager.py clean --clean-xml
python src/governance/h4_run_manager.py privacy-check
```

### 1. 单独运行 H4 创新自检（181 条断言）或消融基准
```powershell
$env:DSH_R5_ALLOW_API='0'
python tests/selftest_h4_innovations.py
python src/governance/h4_ablation_bench.py
```

### 2. 直接调用主运行器（离线 `rules` 或消融开关示例）
```powershell
$env:DSH_R5_ALLOW_API='0'
$env:E6C_SRC_XML='<PROJECT_ROOT>\11\universal_robots_ur5e\_acl90s_base.xml'
$env:V2_XML_OUT='<PROJECT_ROOT>\11\universal_robots_ur5e\_e6d_v2.xml'
Remove-Item Env:H3_MARKERS_CFG -ErrorAction SilentlyContinue
python src/core/h3_run.py --goal r5 --task tunnel_sim --main-mode rules --smoke-ticks 5 `
  --thinking-policy adaptive --cockpit-mode hybrid_vision --parallel-tools
```
支持开关：`--thinking-policy {adaptive,always_on,always_off,omit}`、`--cockpit-mode {off,hybrid_vision,gui_click}`、`--no-cockpit-ar`、`--parallel-tools`、`--no-shield`、`--no-recovery`。

---

## 四、修改记录（Changelog）

### `2026-12-21 (v9.1)` — 模块化目录重构与推送前隐私治理
- 将原根目录平铺的 66 个文件按架构职责整合为清晰的多层工程结构：根目录仅保留 **9 项**（`src/`、`config/`、`docs/`、`tests/`、`artifacts/`、`launch_h4.py`、`run_tests.py`、`README.md`、`.gitignore`）；
- `src/` 细分为 5 个清晰子层（`core/`、`procedures/`、`workflow/`、`governance/`、`audit/`）并新增统一路径引导模块 [src/_paths.py](src/_paths.py)，零破坏兼容所有模块导入与 12 项历史外部依赖；
- 新增一键全量静态编译 + 15 套件离线自测入口 [run_tests.py](run_tests.py) 与 `h4_run_manager.py privacy-check` / `clean --clean-xml`，全量复跑 **43/43 源码零报错、15/15 离线自测零失败（181 条 H4 创新断言全绿）**。

### `2026-12-21 (v9 / H4.7)` — LLM 主导的高可靠组织治理升级（SPC+动态FMEA / 权变动态控制跨度 / WHO 四眼双签 + HRO 魔鬼代言人）
核心设计原则：**LLM 是手术的唯一直线主导者（Chief Surgeon）**；底层 SPC/FMEA、独立参谋 QA 与安全护栏只提供量化情报、领先预警与物理底线，绝不越权代替 LLM 下达手术指令。
1. **SPC 统计过程控制 + 动态 FMEA 领先指标预警（`h4_error_budget.py`、`h4_governance.py`、`h4_controller.py`）**：
   - 新增 `SPCControlChart`：对 `rss_total_mm`、`r_mm`（精准穿刺区）、`q_err_mm`、`pose_age_s`、`planarity_ratio` 建立 EWMA + Western Electric 单调趋势控制图，并在实测三目光学标称基线上完成工程限值标定（修复 `ALIGN` 高空避障弧线离轴距污染走廊误差预算及语义去重冷却），在触碰硬红线前提前发出 `PRE_ANDON_DRIFT` 并将自主续推控制权即刻交回主导 LLM；
   - 新增动态 FMEA 风险优先级评估（`RPN = S × O × D`，划分为 `GREEN / YELLOW / ORANGE / RED` 四级态势并记录完整 `risk_timeline`）。
2. **LLM 主导的权变领导与动态控制跨度（`h4_governance.py`、`h4_controller.py`、`h4_agents.py`）**：
   - 建立 `L1(DIRECT) / L2(COACH) / L3(SUPERVISE) / L4(DELEGATE)` 四级权变授权档位与真实物理步长缩放（`step_scale` 生效于 `_entry_step` / `_feed_step` / `_withdraw_step`）；
   - 主导 LLM 可通过 JSON 字段 `"delegation"` / `"step_scale"` 随时掌控手术节拍与 MBE 自主跨度——当 LLM 主动要求比参谋建议更严格（如 `GREEN/L4` 下主动收紧至 `L2/0.6`）时 **100% 优先尊重执行**，仅在试图越过高危安全上限时封顶并透明留痕（`H4_DELEGATION_CAPPED`）。
3. **HRO WHO 阶段门控“四眼双签制” + 有界魔鬼代言人质询（`h4_governance.py`、`h4_controller.py`、`h4_agents.py`、`h4_deepseek_agent.py`）**：
   - 在 `SIGN_IN`、`TIME_OUT_FEED`、`TIME_OUT_TUNNEL_SWITCH`、`SIGN_OUT` 四类关键门控建立双钥匙签核（Key 1 主刀 LLM 显式 `gate_signoff` + Key 2 独立参谋 QA 清单）；主刀签发 `verdict="HOLD"` 时系统无条件立即停顿服从（`H4_STAGE_GATE_LLM_HOLD`），门控暂缓保持当前游标不倒退；
   - 在视觉 `WARN` 冲突、SPC 漂移或高危临界余量时触发有界 **魔鬼代言人（Devil's Advocate）** 反向质询，交由主导 LLM 调工具核查并以 `challenge_response` 拍板缓解推进或采纳暂缓；
   - 同步扩充 `SurgicalToolBox` 至 **8 个并行只读诊断工具**（新增 `inspect_risk_posture`），扩展 `CognitiveRouter` 与 `parallel_tools_policy="adaptive"` 响应 SPC 漂移 / FMEA 橙红 / 双签门控 / 魔鬼代言人 / LLM 紧授权，并在 `h4_telemetry.py`、`h3_config.py`、`launch_h4.py` 全链路暴露遥测与消融开关；
   - 顺手根治 H4.6 实测暴露的“在途总控请求期间重复刷新候选 `plan_id` 导致 `INV_OBSTACLE_PLAN_NOT_FOUND` 竞态”（增加 `_avoid_plan_registry` 与在途锁定）。
4. **全量自测与双隧道真实 MuJoCo 压力验收（零 DeepSeek 峰价外网调用）**：
   - `selftest_h4_innovations.py` 新增 `test_h47_llm_dominant_management()`（共 **181 条断言** 全部通过），13/13 继承离线自测全绿，41/41 非测试 `.py` 静态编译与 AST 零报错；
   - **离线 H4.7 全套压力验证（`h4_offline_h47_stress_01`）**：`outcome=done`、`TARGET_FROM_TRUTH=0`，胫骨 `25.593 mm / r=0.018 mm`、股骨 `35.619 mm / r=0.051 mm`，**6/6 WHO 四眼双签放行**、8/8 安灯闭环、1/1 魔鬼代言人闭环、`h5_audit ok=True`、`replay 54/54`；
   - **Gemini 子 Agent 主刀全链路验证（`h4_gemini_sim_h47_01`，硬熔断外网 TCP）**：`outcome=done`、`backend=llm`、`planner_source=model`、`max_tokens_seen=0`、`TARGET_FROM_TRUTH=0`，胫骨 `25.620 mm / r=0.014 mm`、股骨 `35.634 mm / r=0.053 mm`；**全部 8 工具 45 次真实并行调用**（含 `inspect_risk_posture` 11 次）、**14 次 1280×960 驾驶舱视觉巡检**、**25 次 LLM 权变授权指令（含 16 次主刀主动越级收紧 + 2 次安全上限封顶）**、**1 次主刀 `TIME_OUT_FEED` 无条件 `LLM_HOLD` + 6/6 WHO 双签放行**、**2/2 HRO 魔鬼代言人质询闭环**、`h5_audit ok=True`、`replay 80/80`。

### `2026-12-16 (v8 / H4.6)` — 异常即刻刹停交权、先规划多候选后审批、安灯-视觉即刻联动、自适应并行 7 工具箱与对抗压力双隧道实测
1. **行进中异常即刻刹停交权（`h3_run.py`、`h3_config.py`）**：
   - 新增 `travel_andon_halt=True`：在 `90°→s=-150mm` 预定位行走期间，高频安全监测一旦捕获 `LEG_SHIFT` 或 `KNEE_FLEXION_SHIFT`，立即物理刹停冻结关节、释放 `PREPOSITION` 授权、唤起视觉 LLM 驾驶舱即刻巡检，并由底层规划器生成多套重规划候选路径连同安灯工单一起上交总控 LLM 审批（`TRAVEL_HALTED_ANDON_ESCALATED`），不再默默在底层改目标继续走。
2. **先规划多候选、后 LLM 显式签批 + 安全护栏否决（`h4_obstacle_planner.py`、`h4_shield.py`、`h4_controller.py`、`h4_agents.py`）**：
   - `ObstacleAvoidancePlanner.plan_candidates()` 新增多候选轨迹生成（即使 `direct` 可行也提供 `elevated_arc` 对比权衡）及 CT/解剖系术中禁飞障碍球支持（`keepout_obstacles_ct`，严格按估计骨位姿投影、零真值），在 `ALIGN` 请求总控前预先算好写入 `snapshot["obstacle_candidates"]`；
   - 未获总控审批（`authorized=True`）时 `_align_step` 拒绝擅自运动（`H4_OBSTACLE_AWAITING_AUTH`）；总控可在回包中显式指定 `"plan_id"`；
   - `SafetyShield.check_plan_choice()` 对所选候选方案执行根信任校验：一旦 LLM 误选存在碰撞穿透风险的方案立即拦截（`INV_OBSTACLE_UNSAFE_PLAN`）并拉响 `SHIELD_VETO` 安灯迫使重选安全路径；同时修复同方案二次续权重置 `avoid_wp_idx=0` 的问题并放开已验证远场安全段步长至 80 mm。
3. **高频安灯 ↔ 低频视觉 LLM 即刻联动 + 三目双视冗余修复（`h4_controller.py`、`h4_agents.py`）**：
   - 新增 `andon_triggers_vision=True`：安灯拉响或跨隧道切换立即设置 `vision_urgent=True` 突破 60 s 冷却发送 `1280×960` AR+SoM 驾驶舱巡检，总控自动等待紧急视觉落地并将 `vision_latest` 写入决策快照；
   - 修复三目相机在股骨皮质入口被机械臂遮挡单目时 `RecheckSpecialist` / `_bind_recheck` 仍死要求 3/3 相机齐现的缺陷，改为满足双目冗余（`≥ min(2, len(want_cams))` 且仍严格拒绝单视角）。
4. **自适应并行诊断工具箱（`h4_deepseek_agent.py`、`h4_controller.py`、`launch_h4.py`）**：
   - `SurgicalToolBox` 扩充至 **7 个只读诊断工具**（新增 `inspect_obstacle_plans`）；新增 `parallel_tools_policy="adaptive"`，在安灯未结案、候选避障审批、`VERIFY`/`NEXT_TUNNEL`/`DONE` 门控与护栏拦截恢复时自动启用并行工具取证。
5. **对抗压力双隧道真实 MuJoCo 实测与全量回归（零 DeepSeek 峰价消耗）**：
   - **离线对抗压力实测（`h4_offline_dual_stress_01`，零 API）**：穿刺前 `(8,-6,5)mm` + `3.5°` + `8°` 屈膝触发 3.6 s 空中刹停交权 + 跨膝 28 mm 关节镜障碍强迫 `elevated_arc`（`+20.12 mm` 间隙）高空绕行 + 二次 `3°` 屈膝（纯光学测得 `10.52°`）：`outcome=done`、胫骨 `25.609 mm`（横偏 `0.020 mm`）、股骨 `35.594 mm`（横偏 `0.028 mm`）、`h5_audit ok=True`、`replay 52/52`。
   - **Gemini 子 Agent 深度介入对抗压力实测（`h4_gemini_sim_dual_02`，外网硬封禁零峰价）**：`outcome=done`、`PLANNER_SRC=model`、`max_tokens_seen=0`、`TARGET_FROM_TRUTH=0`；触发 3.9 s 空中刹停、**10 次实渲 `1280×960` 驾驶舱视觉巡检**、**26 次全部 7 工具真实并行诊断调用**、实盘对抗探针触发 `SafetyShield` 硬否决 `direct (-24.26 mm)`（`INV_OBSTACLE_UNSAFE_PLAN`）后显式签批 `elevated_arc (+20.12 mm)` 高空越障，胫骨横偏 `0.020 mm`、股骨横偏 `0.028 mm`、`seg_clamped=0`、均值 RSS `2.00 mm`、安灯 8/8（1.0 轮结案）、`h5_audit ok=True`、`replay 61/61`。
   - `selftest_h4_innovations.py` 新增 `test_h46_deep_llm_intervention()`（共 **161 条断言**全部通过），全部离线自测与 41 个非测试 `.py` 静态检查零报错。

### `2026-12-16 (v7 / H4.5)` — 封堵真值回退、穿刺前动腿与屈膝追踪、双隧道解剖 ACL、无真值避障规划、双频监测与管理学治理层
1. **彻底封堵真值回退 & 修正 3 项真机在线 Bug（`h4_cockpit.py`、`h3_run.py`、`h3_nav.py`、`h4_controller.py`、`h3_config.py`）**：
   - `h4_cockpit.build_ar_overlays_from_runtime` 移除 `rt.plan` 真值 `R0/x0` 回退分支；`h3_config.RunConfig.strict_no_truth_fallback` 默认置 `True`，`h3_run.py` 的 `preposition_mm` 与 `target_now` 严禁退回场景真值（全流程 `TARGET_FROM_TRUTH = 0`）；
   - `h3_nav.py` 新增 3 相机离群视角剔除（单相机机械臂擦边遮挡时自动验证并采纳干净双目解），根治 `REG_Q_CHECK(2.23mm)` 误触发 10 s 死人开关；
   - `h4_controller._grant_align` 复用有效 `ALIGN` 授权并使用单调递增 `intent_id`，`_act_align` 支持 `local_continue` 推进，彻底消除 `DUPLICATE_INTENT`；
   - `R4_PREREQ_NOT_MET` / `R4_PREREQ_UNMET` 立即拉响 `PREREQ_DENIED` 安灯回灌 `snapshot["governance"]` 并触发 `CognitiveRouter` 单轮升档 System-2 深思考，杜绝 20 轮重复误判；
   - `ErrorBudget` 改为实时光学位移推导 `motion_speed_mm_s` 且仅统计工作走廊内横向误差，消除 90° 待机 862 mm 假峰值（全流程均值 RSS 降至 `1.8–2.0 mm`）。
2. **穿刺前患者整腿移位 + 大小腿屈膝角变化 + 9 通道零重叠双骨纯视觉追踪（`h3_core.py`、`h3_nav.py`、`h3_exec.py`、`h3_run.py`）**：
   - `h3_core.py` 新增 `API6_CAMERA_POSES`、关节可动胫骨刚体 `tibia_rig`（绕真实膝关节旋转轴屈伸）、4 枚胫骨独立光学标志球 `T1..T4`（橙/青/青柠/玫红，与股骨 `M1..M4`+绿球共 9 通道 HSV 零重叠），以及 `BoneMotion` 穿刺前整腿平移/旋转与大小腿屈膝平滑运动学；
   - `h3_nav.py` 同步从三路 RGB 像素独立求解股骨 `pose_femur`、胫骨 `pose_tibia` 与纯视觉屈膝角变化 `knee_flex_est_deg`；
   - `h3_run._travel_step` 在 `90°→s=-150mm` 待机接近途中实时监测腿移与屈膝角变化，发现超限即时拉安灯并用最新光学估计动态重规划目标位姿（`TRAVEL_REPLANNED_LEG_MOTION`）。
3. **真实临床双隧道解剖 ACL 重建术式（`acl_dual_tunnel_case.json`、`h6_case_plan.py`、`procedure_acl_dual.py`、`h4_controller.py`）**：
   - 规划并实测验证两条独立解剖骨隧道：**隧道 1（胫骨隧道 `tibial`，`tibia`，26 mm）** + **隧道 2（独立股骨隧道 `femoral`，`femur`，36 mm，与胫骨隧道呈 37.0° 独立解剖夹角）**；
   - 独立注册术式 `acl:dual_tunnel`（不侵入 `procedure_acl.py` 的 3 模式契约），支持 `NEXT_TUNNEL` 跨骨安全切换（含双骨 `pose_for_bone()` 靶点/轨道/撤回全链路隔离）与双隧道双重终态判据（`DUAL_TUNNEL_VERDICT`）。
4. **底层无真值避障规划 + 高低频双层监测 + 管理学治理架构（`h4_obstacle_planner.py`、`h4_governance.py`、`h4_deepseek_agent.py`、`h4_telemetry.py`、`launch_h4.py`）**：
   - 新增 `h4_obstacle_planner.py`：`ObstacleAvoidancePlanner`（仅依据估计双骨位姿校验 `bone_clearance_mm`，自动在 `direct / elevated_arc / repulsive_detour` 中规划无碰对齐与跨膝路径提交 LLM 授权）与 `HighFreqSafetyMonitor`（高频底层确定性监测腿移/屈膝角/骨外避障间隙，沿轴穿刺期自动静默避障误报并防抖）；
   - 新增 `h4_governance.py`：落地 **直线-参谋制（Line-Staff + RACI 矩阵）+ 例外管理（MBE 委派率统计）+ 丰田安灯拉绳与 PDCA 闭环工单 + 三道防线**，在 `h4_telemetry.py` 报告中自动呈现治理与双隧道指标。
5. **实测验收与零峰价验证（全部通过 `h5_audit` & `h5_replay` 100%）**：
   - **离线全真 MuJoCo 双隧道实测（`h4_offline_dual_01`，零 API）**：带穿刺前 `(8,-6,5) mm` 移位 + `3.5°` 旋转 + `8.0°` 屈膝角变化，完整钻通并安全撤回两条隧道（`outcome=done`、`TARGET_FROM_TRUTH=0`、`DUPLICATE_INTENT=0`；胫骨达靶 `25.605 / 26.0 mm`、横偏 `0.020 mm`；股骨达靶 `35.611 / 36.0 mm`、横偏 `0.052 mm`；避障最小间隙 `119.86 mm`；安灯 7/7 1 轮结案；MBE 委派率 `57.5%`；`h5_audit ok=True`，`replay 41/41`）。
   - **Gemini 子 Agent 模拟 DeepSeek API 全链路双隧道实测（`h4_gemini_sim_dual_01`，硬封禁外网零峰价消耗）**：由 Gemini 子 Agent 真实审阅规划提示、11 阶段快照与实渲 `1280×960` 双骨驾驶舱 PNG，驱动完整 `llm` 策划者（`plan_source=model`）+ `llm` 总控/专员 + 低频 `hybrid_vision` 视觉监督（6 次实渲驾驶舱巡检）+ 高频监测 + `adaptive` 双速路由 + 护栏/治理全栈：`outcome=done`、`max_tokens_seen=0`、`seg_clamped=0`、胫骨横偏 `0.006 mm`、股骨横偏 `0.037 mm`、均值 RSS `1.96 mm`、安灯 4/4 1 轮结案、MBE 委派率 `58.1%`、`h5_audit ok=True`、`replay 47/47`。
   - 新增 `test_h45_dual_tunnel_governance()` 回归测试（`selftest_h4_innovations.py` 增至 **150 条断言**全部通过；全部本地离线自测零失败；41 个非测试 `.py` 文件 `py_compile` 与 AST 未定义变量零报错；`H3v1` 保持零改动）。

### `2026-12-16 (v6)` — 文件管理与跨实验总账体系、清理中间产物、彻底不设 `max_tokens`
1. **新增文件与实验记录总管（`h4_run_manager.py`）**：
   - 自动扫描 `runs/<run_id>/` 生成跨实验台账 `runs/experiments_index.jsonl` 与可读中文总表 `runs/EXPERIMENTS_INDEX.md`（汇聚每次实验配置、结局、几何精度、护栏拦截、Token/思考占比、谷/峰费用及报告链接，并统计累计成本）；
   - 提供一键命令行：`list`（列出全部实验）、`rebuild-index`（重建总账）、`clean`（安全清理 `__pycache__`、`runs/_selftest`、`*.pyc`/`*.tmp`/`*.bak`，绝不误删真实实验或配置）、`audit <run_id>`（联合运行 `h5_audit` + `h5_replay` + 遥测核验）。
   - 已自动接入 `h3_run.run()`：每次落盘到 `runs/<run_id>/` 后自动刷新 `runs/EXPERIMENTS_INDEX.md` 与 `experiments_index.jsonl`。
2. **杜绝 `max_tokens` 截断（`launch_h4.py`）**：
   - `apply_environment()` 主动清除外部残余的 `DEEPSEEK_MAX_TOKENS` / `DEEPSEEK_VISION_MAX_TOKENS` 环境变量，确认所有文本/规划/专员/视觉/驾驶舱请求均省略 `max_tokens`（交由服务端按推理上限控制），并在 `--dry-run` 摘要中显式打印 `max_tokens: "(omitted / server default)"`。
3. **卫生与回归**：
   - 更新 `.gitignore` 补全 `*.pyo`/`*.tmp`/`*.bak`/`.pytest_cache/`；在 `selftest_h4_innovations.py` 新增 `h4_run_manager` 与零 `max_tokens` 回归断言（共 130 条断言）；执行 `python h4_run_manager.py clean` 清理全部中间产物后启动实盘带 API 实验。

### `2026-12-16 (v5)` — 上线前全链路复查与无外网真实 MuJoCo Mock-LLM 双模式彩排加固
1. **P1（`h4_controller.py`）— 规划器超时透传**：
   - `_plan_from_model` 不再写死 `timeout_s=40.0`，改为 `max(40.0, rt.cfg.model_timeout_s)`，防止开启推理的阶段图规划在慢网络下误超时。
2. **P2（`h4_cockpit.py`、`h4_controller.py`）— 驾驶舱多模态上下文补全**：
   - `build_cockpit_messages()` 新增 `extra_context` 参数；`hybrid_vision` 透传 `batch_ids`、`scene.motion_kind`、`scene.identical_frames_expected` 并在 `COCKPIT_VISION_SYSTEM` 补充静态场景不误报 `DUP_STREAM` 规则；`gui_click` 透传 `node`、`recheck`、`paused`、`warnings_open_n`、`entry_proof_ok`。
3. **P3（`h4_cockpit.py`）— 驾驶舱 `max_tokens` 与全框架口径统一**：
   - `build_cockpit_messages()` 默认复用 `h4_vision_client.resolve_max_tokens()`（默认省略由服务端按推理上限控制，同时响应 `DEEPSEEK_VISION_MAX_TOKENS` / `DEEPSEEK_MAX_TOKENS` 覆盖）。
4. **P4（`h4_controller.py`）— 多模态 GUI 点击与多轮并行工具超时防误杀**：
   - `gui_click` 上传 1280×960 base64 图像时自动将 `timeout_s` 与 `deadline` 放宽至 `>= max(model_timeout_s, vision_timeout_s, 45.0)`；
   - `use_parallel_tools=True` 时主循环等待截止时间 `deadline` 放宽至 `max(2 * model_timeout_s, model_timeout_s + 30.0)`（含重试路径），避免 2–3 轮工具回环在第二轮尚未收包前被主循环误判超时。
5. **P5（`launch_h4.py`）— 启动器防呆提示**：
   - 当配置为 `allow_api=false` 但启用了在线 `llm`/`vision` 角色且未传 `--offline` 时，在 `--dry-run` 与启动摘要后打印明确提醒（提示改 `api.allow_api=true`、加 `--allow-api` 或加 `--offline`）。
6. **无外网全链路真物理彩排与回归测试**：
   - 在硬阻断 `socket.create_connection` + 内存 mock `httpx.post` 的前提下，完整跑通 2 组真实 MuJoCo 手术全流程彩排：
     - **彩排 A（`hybrid_vision` + `parallel_tools` + LLM 规划器/专员/视觉/总控 + `adaptive` 思考 + `REPLY_NOT_JSON` 自动重试）**：`outcome=done`、`phase=DONE`，4 个并行诊断工具实测取回真实 MuJoCo 配准/误差预算/相机 ROI，多轮 token（`3400/320/190`）与 `[Round 1]/[Round 2]` 思考链精确累加，`h5_audit` `ok=True`，`h5_replay` `15/15` 逐字节匹配；
     - **彩排 B（`gui_click` Skydive 坐标点击 + 禁用按钮护栏拦截）**：首轮点击禁用 `DONE` 按钮被 `SafetyShield` 当场拦截，后续点击推进至 `outcome=done`、`phase=DONE`，`h5_audit` `ok=True`，`h5_replay` `14/14`（含 `cockpit_multimodal`）逐字节匹配。
   - 在 `selftest_h4_innovations.py` 新增 P1–P5 专项回归断言（共 126 条断言），并复跑全部 15 个离线自测、严格 `SyntaxWarning` 编译与 AST 未定义变量检查、`launch_h4.py --dry-run`。

### `2026-12-16 (v4)` — 补齐运行级全量信息采集、思考链集中日志与 Token/成本核算
- 新增 `h4_telemetry.py`：每次运行结束在 `manifest.json` 封存前自动扫描全部 `calls/*/*`，产出：
  1. `metrics.json["cost_and_usage"]`：全局及分角色/分 `thinking` 模式的 Prompt（含缓存命中/未命中与命中率）、Completion（含 `reasoning_tokens` 思考占比）、延迟（均值/P50/P95/最大）、工具调用统计与 DeepSeek 谷时/峰时 USD & CNY 估算费用；
  2. `api_ledger.jsonl`：逐次 API 调用账本；
  3. `thinking_log.jsonl`：集中可读的完整思考链原文（`reasoning_content` + `reasoning_rounds` + `visible_text` + `tool_calls_log`）；
  4. `run_report.md`：中文单次实验总报告。
- 修复 `h4_deepseek_agent.py`（`run_parallel_tool_loop`）多轮工具调用覆盖 `last_meta` 导致丢弃中间轮次 `usage`、`latency_s` 与 `reasoning_content` 的 Bug，改为全轮次累加并保留 `reasoning_rounds` / `round_metas`。
- 接入 `h3_run.py`（`run()` 在 `trace.manifest()` 前自动调用 `export_run_telemetry`）与 `launch_h4.py`（运行结束打印成本/思考摘要与报告路径，支持 `h4_user_config.json` 可选 `pricing` 覆盖）。
- 扩展 `selftest_h4_innovations.py` 增加多轮工具成本/思考累计与 `h4_telemetry` 端到端断言（增至 116 条断言），并用 `h4_telemetry.py --readonly` 在真实 `H3v1/runs/api6` 归档上实测通过。

### `2026-12-16 (v3)` — 新增统一用户配置文件与启动入口
- 新增 `h4_user_config.json`、`h4_user_config.example.json` 与 `.gitignore`：集中管理 `api.api_key`、`api.allow_api`（默认 `false`）、MuJoCo 场景路径、术式与全部 H4 消融参数，防止密钥误提交。
- 新增统一启动入口 `launch_h4.py`：支持 `--dry-run`（脱敏体检）、`--offline`（一键零 API 离线跑完整 MuJoCo 流程）、`--config` 与全部消融 CLI 覆盖项；密钥仅注入内存环境变量，绝不写入 `runs/<run_id>/config.json` 或日志。
- 增强 `h3_llm_client.py`：`resolve_key()` 支持自动读取 `h4_user_config.json` 中的非占位符 `api.api_key`（环境变量 `DEEPSEEK_API_KEY` 仍优先）。
- 扩展 `selftest_h4_innovations.py` 增加启动器与密钥脱敏/占位符回归测试（增至 106 条断言）。

### `2026-12-16 (v2)` — 离线真实 MuJoCo 全链路排查并修复 9 项集成与控制 Bug（B1–B9）
1. **B1（`h4_cockpit.py`、`h4_controller.py`、`h5_replay.py`）— `gui_click` 驾驶舱全链路修复**：
   - `build_cockpit_messages()` 增加 `batch_ids` 字段传入 `user_text`，避免真实模型因看不到批次号而被 `validate_reply` 拒成 `UNKNOWN_EVIDENCE`；
   - `_main_request` / `_vision_prepare` / `render_cockpit` 在开启 `cockpit_ar_overlay` 时自动调用 `build_ar_overlays_from_runtime(rt)` 实时绘制 AR+SoM 叠加；
   - `gui_click` 归档改为完整多模态 `payload`（含 `images`、`user_text`、`system_prompt`、`snapshot`），同步扩展 `h5_replay.rebuild` 识别多模态总控尝试并实现逐字节对账通过。
2. **B2（`h4_cockpit.py`、`h4_shield.py`）— 修复相机视口 ROI 点击被安全护栏误拦**：
   - `decode_gui_click` 对 `camera_roi` 返回 `enabled = (not stop_latched)`，`SafetyShield.check_action` 放行合法视口缩放复观，并新增 `INV_COCKPIT_OUTSIDE` 拦截画布外/非交互区误点。
3. **B3（`h4_shield.py`、`h4_controller.py`）— 消除 `verify_claims` 67%–75% 假阳性幻觉拦截**：
   - `_local_claim_truth` 改以决策时冻结快照 `rec["frozen"]` 为复算基准（消除在途运动导致的 20 mm 假偏差），并在 `tunnel_sim` 隧道期屏蔽无意义的接近点 `dist_mm`；
   - 正则 `_CLAIM_PATTERNS` 排除“误差带/门限/容差/横向误差”等非自报文案；确定性 `rules` 脚本不把抄录旧专员文本计入大模型幻觉（显式结构化 `claims` 仍始终核验）。
4. **B4（`h4_agents.py`）— 修复 `align_recheck` 终态 `done` 节点死锁超时**：
   - `Orchestrator._decide` 在阶段图已达 `DONE` 且复核满足时直接输出 `DONE`，避免因过期丢弃的 `align_view` 误返 `REOBSERVE` 导致无限 `R4_PREREQ_NOT_MET` 直到 60 s 超时。
5. **B5（`h4_controller.py`）— 接入连续遮挡恢复监测与恢复状态自动清除**：
   - `_update_h4_telemetry` 追踪连续 `ESTIMATE_FAILED` 批次（`>= 2` 时触发 `OCCLUSION_MICRO_RETREAT` 并记 `H4_RECOVERY_PLAN`）；有效观测恢复后自动调用 `recovery.clear_active()`，使 `CognitiveRouter` 回归 System-1 快思考而非永久锁死在 System-2。
6. **B6（`h4_deepseek_agent.py`、`h4_controller.py`）— 修复 `SurgicalToolBox` 在真实 MuJoCo `Runtime` 下的读取失效**：
   - `_tool_inspect_registration` 兼容 `pose.reg.fit_rms_mm` / `pose.reg.q_err_mm`；
   - `_cockpit_cam_images` 增加 `rt._last_frames` 兜底，`_tool_inspect_camera_roi` 改走 `_cockpit_cam_images` 在真机仿真中可直接裁切 ROI。
7. **B7（`h4_deepseek_agent.py`、`h4_controller.py`）— 加固 `run_parallel_tool_loop`**：
   - 新增 `request_id` 一致性核验（`MISMATCHED_RESULT`）、捕获 `resp.json()` 异常保留 `meta`/`raw_text`、多轮工具调用保留 `reasoning_content`、`try/finally` 确保末轮强制 JSON 提醒必弹栈。
8. **B8（`h4_cockpit.py`）— 修复 `targets_ct()["end"]` 键名不匹配**：
   - `build_ar_overlays_from_runtime` 兼容 `end`/`exit`，使骨内计划轴线 `[E]→[X]` 与针尖准星 `[T]` 同步精确投影到三路真实 MuJoCo 相机。
9. **B9（`h4_ablation_bench.py`）— 修正真实 MuJoCo 场景标识物配置**：
   - 移除对 `H3_MARKERS_CFG` 的错误覆盖并补上 `init_q_deg=90.0` 预配准步骤，使离线 MuJoCo 预配准实测达到 `rms_px≈0.36`、`q_err_mm≈0.20 mm`、`PREREG_ACCEPTED=True`。
10. **回归测试与全量验收**：
    - `selftest_h4_innovations.py` 扩展 B1–B8 专项回归断言（增至 94 条断言）；同步保持 `selftest_procedure.py` 术式解耦红线（`_local_claim_truth` 按动作语义而非硬编码术式名判断）；复跑 3 个真实离线 MuJoCo 全流程场景（`align_recheck` 与 `survey` 均 `outcome=done` 且零假阳性幻觉拦截，`tunnel_sim` 实测触发 `OCCLUSION_MICRO_RETREAT`，`h5_replay` 全部 100% 逐字节通过）与全部 15 个离线自测套件。

### `2026-12-16 (v1)` — 创建 H4 目录并完成五大创新模块与离线验收
1. **目录建立（冻结基线保护）**：
   - 从 `H3v1` 完整复制 48 个纯净基线文件（`.py`、`survey_case*.json`、`DEPENDENCIES.md`，不含 `runs/` 与缓存）至新建目录 `experiments/results/H4`，`H3v1` 保持零改动。
2. **新增 5 大创新模块**：
   - 新增 `h4_error_budget.py`：实现四标识物去质心 SVD 条件数与共面预警（`marker_svd_metrics`）、解析三角化深度误差（`analytical_triang_error_mm`）与 6 项误差预算分解（`ErrorBudgetTracker`）。
   - 新增 `h4_shield.py`：实现 RoboGuard 上下文时序不变式校验（`check_action`）、虚拟夹具离散 CBF 圆柱/深度/间隙短段滤波（`filter_segment`）及代码侧模型自报幻觉复算闸门（`verify_claims`）。
   - 新增 `h4_recovery.py`：实现 SRT-H 风格 4 剧本有界闭环恢复引擎（`RecoveryEngine`），含骨内禁止侧向退避红线与预算耗尽转 `REVIEW`。
   - 新增 `h4_cockpit.py`：实现 `1280×960` 手术视觉驾驶舱合成器（3 路 4:3 无畸变相机 + MuJoCo 3D→2D AR/SoM 投影 + CBF 安全雷达 + 6 项误差预算 + 10 个 Skydive 风格离散语义按钮）、`decode_gui_click()`、`crop_camera_roi()`、`build_cockpit_messages()` 与防欺骗 `parse_cockpit_reply()`。
   - 新增 `h4_deepseek_agent.py`：实现 `CognitiveRouter` 双速思考路由、`SurgicalToolBox` 6 个只读诊断工具（修正了工具内时间戳改用 `rt.clock.wall()` 而非系统 `time.time()` 的缺陷）及严格离线门控的并行工具回环 `run_parallel_tool_loop()`。
3. **核心链路集成（零破坏向后兼容）**：
   - 修改 `h3_config.py`：新增 6 项 H4 配置字段并更新 `scenario_version = "h4-2026-12-16"`。
   - 修改 `h3_llm_client.py`、`h4_vision_client.py`、`h6_planner.py`：支持可选顶层 `thinking` 及 `tools`/`tool_choice` 参数（为 `None` 时完全省略以兼容旧协议）。
   - 修改 `h5_replay.py`：重建请求体时保留归档 `body_gz` 中的 `thinking`、`tools`、`tool_choice`，确保新旧及单图驾驶舱归档均逐字节对账通过。
   - 修改 `h4_controller.py`：集成五大创新组件（每 tick 误差预算与高可见度追踪、双速思考路由、单图驾驶舱视觉与 GUI 点击模式、并行工具回环、`SafetyShield` 不变式与幻觉拦截、`_entry_step`/`_feed_step`/`_withdraw_step` CBF 滤波、入口几何拒签触发 `RecoveryEngine`、`metrics()["h4"]` 指标导出）。
   - 修改 `h3_run.py`：新增 6 个 H4 消融 CLI 参数。
4. **验证、基准与文档产出**：
   - 新增 `selftest_h4_innovations.py`（77 条离线断言全部通过），连同继承的 14 个自测套件全部验证通过。
   - 新增并执行 `h4_ablation_bench.py`：在真实 MuJoCo UR5e+ACL90s 场景生成 `sample_cockpit_1280x960_ar.png` / `sample_cockpit_1280x960_raw.png`（实测 6 图 `847 KB` → 单张驾驶舱 `211 KB`，载荷压缩 **75.07%**），完成 5 组 × 120 场景对抗压力消融并落盘 `ablation_summary.json` / `ablation_report.md`。
   - 优化 `h4_cockpit.py` AR/SoM 标签布局：对 `[M1]..[M4]` 徽章增加交错偏移与严格视口内裁切，经肉眼审图确认零重叠、零跨边界溢出。
   - 修复 `h4_shield.py` 文档字符串为原始字符串 `r"""`，消除 Python 3.12 `\m` 转义告警，35 个非测试 `.py` 文件实现零编译错误、零未定义变量、零语法警告。
   - 撰写 `RESEARCH_AND_DESIGN.md` 与本 `README.md`。
