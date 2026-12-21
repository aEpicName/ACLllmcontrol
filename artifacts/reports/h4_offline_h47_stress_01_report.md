# H4 单次运行全量信息与成本报告：`h4_offline_h47_stress_01`

## 一、任务结局与物理执行指标

- **术式 / 任务**：`acl:dual_tunnel` / `dual_tunnel`（后端 `rules`，配置 `rules`）
- **结局 / 终态阶段**：`done` / `DONE`（停机锁=`False`）
- **执行与观测规模**：短段 `77`、高层决策 `37`、采集帧 `269`、总墙钟耗时见 `events.jsonl`
- **终态几何误差**：`follow_final_mm=1.694`、`lateral_final_mm=1.608`、`axial_final_mm=-149.466`、`axis_deg_final=0.6`

## 二、API 调用、思考（Reasoning）与成本核算

- **调用次数**：总尝试 `54` 次（真实 API `0` 次，成功 `50`，失败 `4`，未收尾 `0`）
- **Token 总用量**：总计 **`0`**（Prompt `0` [缓存命中 `0` / 未命中 `0`，命中率 **`0.0%`**]；Completion `0` [思考 Reasoning **`0`**（占输出 **`0.0%`**）/ 可见正文 `0`]）
- **思考链归档**：含思考内容 `0` 次、累计思考字符 `0` 字（完整原文见 `thinking_log.jsonl`）
- **并行工具调用**：总工具调用 `0` 次 / 工具轮次 `0` 轮
- **网络往返延迟**：累计 `0.00 s`｜均值 `None s`｜P50 `None s`｜P95 `None s`｜最大 `None s`
- **估算费用（汇率 1 USD = 7.25 CNY）**：
  - **谷时 Off-Peak**：`$0.000000` ≈ **`¥0.0000`**
  - **峰时 Peak**：`$0.000000` ≈ **`¥0.0000`**

### 分角色 Token / 思考 / 延迟 / 成本明细

| 角色 | 尝试/API | Prompt (命中率) | Completion (思考 Token) | 总 Token | 均延迟 (s) | 谷时费用 (¥) | 峰时费用 (¥) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `align` | 12 / 0 | 0 (0.0%) | 0 (0) | 0 | None | ¥0.0000 | ¥0.0000 |
| `orchestrator` | 37 / 0 | 0 (0.0%) | 0 (0) | 0 | None | ¥0.0000 | ¥0.0000 |
| `recheck` | 2 / 0 | 0 (0.0%) | 0 (0) | 0 | None | ¥0.0000 | ¥0.0000 |
| `vision` | 3 / 0 | 0 (0.0%) | 0 (0) | 0 | None | ¥0.0000 | ¥0.0000 |

### 按思考开关（`thinking`）统计对照

| `thinking` 模式 | 尝试/API | 均延迟 (s) | 思考 Token | 总 Token | 谷时费用 (¥) | 峰时费用 (¥) |
|---|---:|---:|---:|---:|---:|---:|
| `disabled` | 2 / 0 | None | 0 | 0 | ¥0.0000 | ¥0.0000 |
| `enabled` | 1 / 0 | None | 0 | 0 | ¥0.0000 | ¥0.0000 |
| `unset` | 51 / 0 | None | 0 | 0 | ¥0.0000 | ¥0.0000 |

## 三、H4 / H4.5 创新模块与治理层运行遥测

- **双速认知路由**：策略=`adaptive`，快思考=`2`，慢思考=`1`（快思考占比 `0.6667`）
- **根信任安全护栏**：动作校验=`36`（拦截 `0`），CBF 短段校验=`58`（夹紧 `0` / 拦截 `0`），幻觉复算=`0`（拦截 `0`，关键幻觉 `0`）
- **SRT-H 闭环恢复**：触发=`0`，升级人工=`0`，已用=`{'GEOMETRY_REALIGN': 0, 'OCCLUSION_MICRO_RETREAT': 0, 'STALE_OBS_REOBSERVE': 0, 'SHIELD_VETO_ADJUST': 0}`
- **六项误差预算**：采样=`136`，均值 RSS=`2.2257 mm`，最大 RSS=`2.3947 mm`
- **手术视觉驾驶舱**：模式=`hybrid_vision`，AR+SoM=`True`，渲染次数=`3`
- **底层无真值避障规划器**：规划次数=`3`，绕行弧线启用=`0`，安全间隙门槛=`10.0 mm`（末次方案 `direct` / 已授权=`True`）
- **高频底层安全监测器**：巡检次数=`137`，告警总数=`None`
- **管理学治理看板（LLM 主导 Line-Staff + MBE + Andon-PDCA + H4.7）**：安灯拉响=`8`（按类 `{'LEG_SHIFT': 1, 'KNEE_FLEXION_SHIFT': 2, 'PRE_ANDON_DRIFT': 4, 'DEVILS_ADVOCATE': 1}`），PDCA 结案=`8`（均值 `1.0` 轮），MBE 委派步=`50` / 高层介入=`36`（委派率 `0.5814`）
- **H4.7 SPC + 动态 FMEA 与权变授权**：最大 RPN=`36`（终态 `GREEN`，态势分布 `{'GREEN': 98, 'YELLOW': 31, 'ORANGE': 7, 'RED': 0}`），SPC 漂移=`9`（失控 `0`），LLM 授权指令=`22`（主动收紧 `1` / 安全封顶 `0`，终态档位 `L4` / `step_scale=1.0`）
- **H4.7 HRO WHO 四眼双签与魔鬼代言人**：门控核验=`6`（双签放行 `6` / 缺主刀签 `0` / 参谋 QA 拦 `0` / 主刀主动 HOLD `0`），已签门控=`['SIGN_IN:femoral', 'SIGN_IN:tibial', 'SIGN_OUT', 'TIME_OUT_FEED:femoral', 'TIME_OUT_FEED:tibial', 'TIME_OUT_TUNNEL_SWITCH:tibial']`；魔鬼代言人质询=`1`（主刀缓解推进 `1` / 采纳暂缓 `0`）
- **双隧道解剖 ACL 执行**：计划隧道数=`2`，前置归档=`['tibial']`，终态活动隧道=`femoral`

## 四、本运行目录落盘文件索引

- `config.json`：冻结配置（不含 API Key）
- `events.jsonl`：全链路事件流（含墙钟/仿真时间、护栏、恢复、认知路由、段执行）
- `trajectory.jsonl`：物理真值与估计位姿轨迹
- `metrics.json`：结构化总指标（含 `cost_and_usage` 与 `h4` 全量遥测）
- `api_ledger.jsonl`：逐次 API 调用 Token/延迟/费用账本
- `thinking_log.jsonl`：每次调用完整 `reasoning_content` 思考链 + 最终回复 + 工具调用记录
- `calls/<request_id>/<attempt_id>/`：字节级原始请求/回包/传输元数据与 `assets/sha256/` 图像资产
- `manifest.json`：全目录文件 SHA-256 完整性清单
