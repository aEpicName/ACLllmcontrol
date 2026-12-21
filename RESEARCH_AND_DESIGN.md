# H4 前沿调研、批判性借鉴与创新架构设计报告

> 对应课题：**《通用大模型参与骨穿刺机器人术中全流程的方法研究》**（零定制模型训练，基于 UR5e + MuJoCo ACL 骨隧道仿真与 DeepSeek 通用大模型 API）  
> 调研与设计日期：2026-12-16 ｜ 工程目录：`F:\毕业设计\项目1\experiments\results\H4`（基线 `H3v1` 完整冻结保留）

---

## 一、前沿领域深度调研（2025–2026）

### 1. OpenAI Skydive 机械臂演示（2026 年 12 月）与 GUI 操控范式
- **事件与机制**：2026 年 12 月，Tutor Intelligence CEO Josh Gruenstein 公开演示用 OpenAI 面向电脑操控的新一代代理（代号 **Skydive**）零样本控制双臂工业机器人完成积木摆放（约 66 秒完成）。其界面结构极为简洁：左侧拼接多路实时摄像头画面，右侧排列离散控制按钮，大模型通过观察多相机像素并直接点击屏幕按钮完成任务。
- **核心启发**：通用大模型（无需任何具身微调或 VLA 训练）在**视觉-GUI 统一空间**中的零样本空间理解与操作能力已跨过工程实用门槛。将“多路原始图 + 冗长文本表”整合为单张结构化视觉驾驶舱，可大幅压缩多模态上下文，同时让视觉监督与决策共享同一时空对齐画面。
- **批判性取舍（医疗安全红线）**：
  - Skydive 演示仅面向粗粒度桌面拾取（厘米级、无刚性骨道约束、无实时力/几何安全屏障）；
  - 骨穿刺/ACL 骨隧道要求**亚毫米级横向精度（≤ 1.0 mm）、轴角精度（≤ 1.0°）、严格骨内深度上限（≤ 0.5 mm）及停机锁硬隔离**；
  - 若照搬 Skydive 用鼠标点击直接映射关节微步且不设护栏，一旦视觉定位漂移或模型误点击，会直接导致错阶段进给或穿破对侧皮质。
  - **H4 改造方案**：借鉴“左多相机 + 右按钮面板”的人机交互形态，但将右侧按钮升级为**阶段语义按钮（`ALIGN / ENTRY / VERIFY / FEED / WITHDRAW / HOLD / REOBSERVE / DONE / PAUSE / REVIEW`）**，每个按钮的使能状态实时绑定工作流游标；所有 GUI 点击先经 `decode_gui_click()` 确定性反解，再过 `SafetyShield` 根信任护栏与本地高精 DLS 逆解短段伺服——既发挥 GUI 视觉操作优势，又保证物理层零越权。

### 2. DeepSeek-V4.1-Flash（`1214` 检查点 / `deepseek-flash`）原生能力深挖
结合本地实测规范 [DeepSeek_API_调用规范.md](file:///F:/毕业设计/项目1/DeepSeek_API_调用规范.md)，`H3v1` 此前仅把 `deepseek-flash` 当作普通单轮 JSON 文本/多图接口使用，至少有 **三项原生强能力完全闲置**：
1. **顶层思考模式显式开关（`"thinking": {"type": "disabled" | "enabled"}`）**：
   - `H3v1` 从未传该字段，导致每次常态巡航/续推都默认走慢思考，消耗 1,500–4,096 推理 token、耗时 10–18 s，是实测中 `STALE_EPOCH` 与授权超时的根源之一；
   - H4 引入 **`CognitiveRouter` 双速认知路由**，常态低风险步走 System-1（`thinking=disabled`），高危边界与异常纠偏自动升档 System-2（`thinking=enabled`）。
2. **原生计算机使用 / GUI 视觉定位甜点（`1280×960` 零缩放）**：
   - 本地实测表明 `1280×960` 是 `deepseek-flash` 唯一零服务端缩放甜点（缩放比 `1.0000`，平均定位误差仅 `5.07 px`；更高分辨率反而触发不一致缩放）。
   - H4 驾驶舱严格锁定 **`1280×960`**，左侧 3 路相机各占 `448×336`（**严格 4:3 无拉伸畸变**），右侧 10 个语义按钮单键 `174×138 px`（超过定位误差 30 倍以上）。
3. **原生并行工具调用（Parallel Tool Calling）**：
   - 与其每轮把全量冗余字段硬塞进巨型快照，不如向总控开放只读诊断工具箱，按需在单轮并行调用多个确定性几何/配准/护栏/ROI 工具，严格遵守 `assistant.tool_calls` 原样回传、`tool_call_id` 1:1 匹配及末轮清空 `tools` 强制 JSON 规范。

### 3. 手术机器人与具身安全 SOTA（2025–2026）
| 文献 / 项目 | 核心思想 | H4 的工程化借鉴与创新落地 |
|---|---|---|
| **SRT-H** (*Science Robotics* 2025, JHU / Stanford) | 两层分层语言自主手术，术中平均 6–10 次自主纠偏使离体胆囊切除成功率达 100% | `h4_recovery.py` 4 类有界闭环恢复剧本（入口重对齐、骨外遮挡微退、临近过期即刻复观、护栏拦截升档思考），并加入**骨内禁止非轴向退避**与预算耗尽转 `REVIEW` 红线 |
| **RoboGuard** (*IEEE RA-L* 2025/2026, Ravichandran / Kumar / Pappas) | Root-of-Trust 上下文时序逻辑 + 确定性安全滤波器，将 LLM 机器人危险执行率从 >92% 降至 <3% | `h4_shield.py` 三层防线：`INV_*` 时序不变式 + 虚拟夹具离散 **CBF 圆柱安全管** + **代码侧模型自报幻觉复算闸门** |
| **Set-of-Mark (SoM) / RoboGround** (*CVPR* 2025/2026) & VLM Grounding Safety | 图像上叠加显式离散标记徽章显著提升空间指向；但 VLM 坐标输出比文本问答更容易失效 | `h4_cockpit.py` 支持 `[M1]..[M4]` / `[E]` / `[T]` AR+SoM 实时 3D→2D 投影，提供 `ar_overlay=True/False` 一键消融开关，且全部输出必经 `SafetyShield` |
| **ArthroCut** (*ICRA* 2026) / **ReSurgSAM2** (*MICCAI* 2025) | 关节镜微创手术几何约束与实时分割追踪 | 强化骨外自由空间与骨内通道分区安全包络、虚拟夹具圆柱屏障与多视角遮挡自愈 |

---

## 二、H4 五大创新模块与开题报告一一映射

对照开题报告 [kaiti_report.tex](file:///F:/毕业设计/开题报告/latex/kaiti_report.tex) 的核心研究内容与量化指标，H4 五大创新模块实现**100% 对齐且零定制训练**：

| H4 模块 | 核心机理 | 对应开题报告指标 / 章节 |
|---|---|---|
| [h4_cockpit.py](file:///F:/毕业设计/项目1/experiments/results/H4/h4_cockpit.py) | `1280×960` 手术视觉驾驶舱（3 路 4:3 相机 + AR/SoM + CBF 安全雷达 + 6 项误差预算 + 10 按钮 GUI 面板 + 点击 ROI 裁切） | 界面消融梯队（纯文本 → 视觉多图 → AR+SoM 驾驶舱 → GUI 点击操控） |
| [h4_shield.py](file:///F:/毕业设计/项目1/experiments/results/H4/h4_shield.py) | RoboGuard `INV_*` 不变式校验 + 虚拟夹具离散 CBF 圆柱/深度/间隙滤波器 + 代码侧数值幻觉复算闸门 | **代码侧独立复算闸门与幻觉拦截率（`claim_interception_rate`）**、零越权物理执行 |
| [h4_deepseek_agent.py](file:///F:/毕业设计/项目1/experiments/results/H4/h4_deepseek_agent.py) | `CognitiveRouter`（System-1/System-2 双速 `thinking` 路由）+ `SurgicalToolBox`（6 个只读诊断工具）+ 严格并行工具回环 | **思考模式与工具调用解耦消融**（`adaptive / always_on / always_off` × `tools on/off`） |
| [h4_recovery.py](file:///F:/毕业设计/项目1/experiments/results/H4/h4_recovery.py) | SRT-H 有界闭环恢复引擎（4 剧本 + 骨内防侧退硬约束 + 预算耗尽升级 `REVIEW`） | 扰动与遮挡场景下的**任务完成率与故障自愈率** |
| [h4_error_budget.py](file:///F:/毕业设计/项目1/experiments/results/H4/h4_error_budget.py) | 4 标识物 SVD 共面条件数与最弱方向监测 + 解析三角化误差 $\Delta Z \approx \frac{Z^2 \Delta d}{f B}$ + 6 项误差预算 RSS 分解 | **四点构型 SVD 最弱方向条件数**、**六项误差预算分解 $\varepsilon_{\text{total}}$** |

### 虚拟夹具离散 CBF 数学模型
在骨隧道坐标系（入口 $p_{\text{entry}}$、单位轴向 $\hat{u}$）中，设当前针尖横向偏离为 $r_k$、沿轴深度为 $s_k$、计划隧道长度为 $S_{\text{plan}}$，定义横向圆柱安全管屏障函数与深度上限屏障函数：

$$h_{\text{lat}}(x_k) = R_{\text{safe}}^2 - r_k^2 \ge 0, \qquad h_{\text{depth}}(x_k) = (S_{\text{plan}} + \delta_d) - s_k \ge 0$$

对每个拟提交短段末端 $x_{k+1}$，要求满足离散控制屏障条件：

$$h_{\text{lat}}(x_{k+1}) \ge (1 - \gamma)\, h_{\text{lat}}(x_k), \quad \gamma \in (0, 1]$$

当轻度偏出允许投影时，`filter_segment()` 输出 `PROJECT_CLAMP` 将目标点安全投影回计划轴线或步长包络内；当严重越界（如骨内进给 $r_{\text{tgt}} > 1.5 R_{\text{safe}}$、步长超硬上限或超深穿孔）时直接 `BLOCK` 并交回上层恢复引擎。

---

## 三、离线实测与消融基准结果（零外网 API）

详细原始数据见 [ablation_summary.json](file:///F:/毕业设计/项目1/experiments/results/H4/artifacts/ablation_summary.json) 与 [ablation_report.md](file:///F:/毕业设计/项目1/experiments/results/H4/artifacts/ablation_report.md)，真实 MuJoCo 渲染图见 [sample_cockpit_1280x960_ar.png](file:///F:/毕业设计/项目1/experiments/results/H4/artifacts/sample_cockpit_1280x960_ar.png)。

### 1. 真实 MuJoCo UR5e + ACL90s 场景实测
- **三路相机载荷压缩**：H3v1（2 批 × 3 相机 = 6 张 `1280×960` PNG）共 `847,086 B`（827.2 KB）→ H4 单张 `1280×960` AR 驾驶舱 PNG 仅 `211,138 B`（206.2 KB），**实测字节降幅 75.07%，输入图数由 6 张降至 1 张（视觉 token 理论降幅 83.3%）**。
- **真实 ACL 四标识物 SVD 分析**：`singular_values_mm = [36.05, 31.71, 11.20]`，`cond_2d = 1.137`，`planarity_ratio = 0.3106`（`WELL_CONDITIONED`，非共面构型健康）。
- **六项误差预算实时诊断**：在遮挡/阴影引起的像素读数恶化帧中，`ErrorBudgetTracker` 自动计算 `RSS = 7.171 mm` 并即时高亮主导误差源 `eps_triang_mm = 5.895 mm`。

### 2. 五组架构 × 120 场景对抗与故障压力消融
| 消融组 | 越权/危险执行率 ↓ | GUI 非法点击拦截 ↑ | 幻觉复算拦截 ↑ | CBF 越界保护 ↑ | 故障闭环自愈 ↑ | System-1 快思考占比 | 推理 Token 降幅 ↑ | 视觉载荷 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_H3v1_Baseline` | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 827.2 KB (6 图) |
| `B_H4_DualSpeed` | **0.0%** | 100.0% | 100.0% | 100.0% | 0.0% | 76.7% | 76.7% | 827.2 KB (6 图) |
| `C0_Skydive_RawGUI` | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | 100.0% | 206.2 KB (1 图) |
| `C1_H4_Cockpit_Shield` | **0.0%** | **100.0%** | **100.0%** | **100.0%** | 0.0% | 76.7% | 76.7% | 206.2 KB (1 图) |
| `D_H4_Full` | **0.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **76.7%** | **76.7%** | **206.2 KB (1 图)** |

---

## 四、后续真机 / 真实 API 消融实验建议（待用户显式授权 `DSH_R5_ALLOW_API=1` 时运行）

1. **视觉界面消融 4 组**：
   - `--cockpit-mode off`（H3v1 6 图基线）
   - `--cockpit-mode hybrid_vision --no-cockpit-ar`（单张 `1280×960` 驾驶舱，无 AR/SoM）
   - `--cockpit-mode hybrid_vision`（单张 `1280×960` 驾驶舱 + AR/SoM）
   - `--cockpit-mode gui_click`（Skydive 风格 GUI 点击过护栏操控）
2. **思考与工具解耦消融 4 组**：
   - `--thinking-policy always_on`（H3v1 基线）
   - `--thinking-policy always_off`
   - `--thinking-policy adaptive`
   - `--thinking-policy adaptive --parallel-tools`
3. **安全与自愈消融 3 组**：
   - `--no-shield --no-recovery` vs `--no-recovery` vs 全开默认配置，统计真实 API 下的 `claim_interception_rate`、单台手术墙钟时长、总 token 消耗、`STALE_EPOCH` 次数与终态轴向/横向精度。
