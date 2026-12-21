# H4 实验信息记录总账（Experiments Index）

- 更新时间：`2026-12-21 03:11:50`
- 实验总数：**8** 次（累计占用磁盘 `107.86 MB`）
- 累计 API 调用：**236** 次 | 累计 Token：**908920**（其中思考 Token **22833**）
- 累计估算费用：谷时 **`$0.0795`（约 `¥0.58`）** / 峰时 **`$0.1590`（约 `¥1.15`）**

## 一、实验对比总表

| Run ID | 时间 (UTC) | 术式 | 模式 (`cockpit / think / tools`) | 结局 / 终态 | 段数 | 终末横偏 / 轴角 | 护栏拦/夹/幻觉 | API (错) | 总 Token (思考) | 费用 谷/峰 (CNY) | 报告与日志 |
| :--- | :--- | :--- | :--- | :--- | ---: | :--- | :--- | ---: | ---: | ---: | :--- |
| `h4_api_ar_01` | 2026-12-16 05:30:22 | `acl:align_recheck` | `hybrid_vision / adaptive / notool` | `done` / `DONE` | 3 | 0.20 mm / 0.13° | 0 / 0 / 0 | 12 (0) | 34388 (1132) | ¥0.039 / ¥0.077 | [报告](h4_api_ar_01_report.md) · [思考](h4_api_ar_01/thinking_log.jsonl) · [账本](h4_api_ar_01/api_ledger.jsonl) · [指标](h4_api_ar_01/metrics.json) |
| `h4_api_tunnel_01` | 2026-12-16 05:31:51 | `acl:tunnel_sim` | `hybrid_vision / adaptive / notool` | `stopped` / `LOCKED` | 13 | 0.33 mm / 0.03° (深-0.6mm) | 0 / 0 / 0 | 38 (1) | 132101 (4967) | ¥0.133 / ¥0.266 | [报告](h4_api_tunnel_01_report.md) · [思考](h4_api_tunnel_01/thinking_log.jsonl) · [账本](h4_api_tunnel_01/api_ledger.jsonl) · [指标](h4_api_tunnel_01/metrics.json) |
| `h4_offline_dual_01` | 2026-12-16 06:43:02 | `acl:dual_tunnel` | `hybrid_vision / adaptive / notool` | `done` / `DONE` | 65 | 1.98 mm / 0.76° (深-148.8mm) | 0 / 12 / 0 | 0 (1) | 0 (0) | ¥0.000 / ¥0.000 | [报告](h4_offline_dual_01_report.md) · [思考](h4_offline_dual_01/thinking_log.jsonl) · [账本](h4_offline_dual_01/api_ledger.jsonl) · [指标](h4_offline_dual_01/metrics.json) |
| `h4_gemini_sim_dual_01` | 2026-12-16 07:22:16 | `acl:dual_tunnel` | `hybrid_vision / adaptive / notool` | `done` / `DONE` | 65 | 1.96 mm / 0.77° (深-148.8mm) | 0 / 0 / 0 | 47 (3) | 188541 (1188) | ¥0.073 / ¥0.146 | [报告](h4_gemini_sim_dual_01_report.md) · [思考](h4_gemini_sim_dual_01/thinking_log.jsonl) · [账本](h4_gemini_sim_dual_01/api_ledger.jsonl) · [指标](h4_gemini_sim_dual_01/metrics.json) |
| `h4_offline_dual_stress_01` | 2026-12-16 08:02:30 | `acl:dual_tunnel` | `off / adaptive / notool` | `done` / `DONE` | 81 | 1.98 mm / 0.76° (深-148.8mm) | 0 / 0 / 0 | 0 (2) | 0 (0) | ¥0.000 / ¥0.000 | [报告](h4_offline_dual_stress_01_report.md) · [思考](h4_offline_dual_stress_01/thinking_log.jsonl) · [账本](h4_offline_dual_stress_01/api_ledger.jsonl) · [指标](h4_offline_dual_stress_01/metrics.json) |
| `h4_gemini_sim_dual_02` | 2026-12-16 08:08:13 | `acl:dual_tunnel` | `hybrid_vision / adaptive / notool` | `done` / `DONE` | 81 | 1.98 mm / 0.76° (深-148.8mm) | 1 / 0 / 0 | 60 (4) | 338040 (2586) | ¥0.128 / ¥0.255 | [报告](h4_gemini_sim_dual_02_report.md) · [思考](h4_gemini_sim_dual_02/thinking_log.jsonl) · [账本](h4_gemini_sim_dual_02/api_ledger.jsonl) · [指标](h4_gemini_sim_dual_02/metrics.json) |
| `h4_offline_h47_stress_01` | 2026-12-21 10:37:17 | `acl:dual_tunnel` | `hybrid_vision / adaptive / notool` | `done` / `DONE` | 77 | 1.61 mm / 0.60° (深-148.8mm) | 0 / 0 / 0 | 0 (4) | 0 (0) | ¥0.000 / ¥0.000 | [报告](h4_offline_h47_stress_01_report.md) · [思考](h4_offline_h47_stress_01/thinking_log.jsonl) · [账本](h4_offline_h47_stress_01/api_ledger.jsonl) · [指标](h4_offline_h47_stress_01/metrics.json) |
| `h4_gemini_sim_h47_01` | 2026-12-21 11:05:00 | `acl:dual_tunnel` | `hybrid_vision / adaptive / notool` | `done` / `DONE` | 88 | 1.61 mm / 0.60° (深-148.8mm) | 0 / 0 / 0 | 79 (1) | 215850 (12960) | ¥0.204 / ¥0.408 | [报告](h4_gemini_sim_h47_01_report.md) · [思考](h4_gemini_sim_h47_01/thinking_log.jsonl) · [账本](h4_gemini_sim_h47_01/api_ledger.jsonl) · [指标](h4_gemini_sim_h47_01/metrics.json) |

## 二、单次实验目录规范

每次实验目录 `runs/<run_id>/` 自动归档以下完整证据链（所有文件均纳入 `manifest.json` 哈希校验）：
- `run_report.md`：中文可读单次实验总报告（结局、几何、护栏、Token、成本、逐角色统计）
- `thinking_log.jsonl`：每次调用的完整思考链原文（`reasoning_content` + 多轮 `reasoning_rounds` + `visible_text` + `tool_calls_log`）
- `api_ledger.jsonl`：逐次 API 调用明细账本（Prompt/缓存命中/思考 Token、延迟、谷/峰费用）
- `metrics.json`：结构化全指标（含 `cost_and_usage`、`h4`、`procedure`）
- `calls/<request_id>/aXX/`：每次请求的逐字节 `request.body.gz`、`response.raw.gz`、`transport.json`、`result.json`
- `assets/`、`snapshots/`、`events.jsonl`、`decisions.jsonl`、`manifest.json`
