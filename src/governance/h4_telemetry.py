# -*- coding: utf-8 -*-
"""H4 运行级信息采集、思考链日志与 Token/成本核算模块（零外网，全归档兼容）。

每次运行结束（`h3_run.run()` 封存 `manifest.json` 之前）自动产出：
1. `metrics.json["cost_and_usage"]` : 全局及分角色/分思考模式汇总（token、缓存命中率、
   思考 token、延迟 P50/P95、峰/谷时估算 USD & CNY 成本、工具调用统计）
2. `api_ledger.jsonl`               : 逐次 API 尝试账本（一行一条，方便 Pandas/Excel 画论文表）
3. `thinking_log.jsonl`             : 逐次完整思考链（`reasoning_content` + `visible_text` +
   解析动作 + 并行工具调用轨迹），集中到一个文件便于审阅与案例分析
4. `run_report.md`                  : 人类可读的中文单次实验汇总报告

也可独立命令行分析任意历史运行目录（包括 H3v1 的 `runs/api6` 等，支持 `--readonly` 只读不改原目录）：
    python h4_telemetry.py ../H3v1/runs/api6 --readonly
"""
import argparse
import gzip
import json
import os
import sys
from pathlib import Path

_H4_ROOT = Path(__file__).resolve().parents[2]
if str(_H4_ROOT) not in sys.path:
    sys.path.insert(0, str(_H4_ROOT))
from src._paths import bootstrap as _bootstrap_h4  # noqa: E402
_bootstrap_h4()

# DeepSeek-V4.1-Flash 官方美元定价（每百万 token，分谷时 Off-Peak / 峰时 Peak）
# 谷时：周末、中国法定节假日及工作日 01:00-04:00 / 06:00-10:00 UTC 之外（即北京时间 09:00-12:00 / 14:00-18:00 为峰时）
DEFAULT_PRICING = {
    "currency_base": "USD",
    "usd_to_cny": 7.25,
    "per_1m_usd": {
        "deepseek-flash": {
            "offpeak": {"cache_hit": 0.003, "cache_miss": 0.15, "output": 0.60},
            "peak":    {"cache_hit": 0.006, "cache_miss": 0.30, "output": 1.20},
        },
        "deepseek-pro": {
            "offpeak": {"cache_hit": 0.022, "cache_miss": 0.66, "output": 1.98},
            "peak":    {"cache_hit": 0.044, "cache_miss": 1.32, "output": 3.96},
        },
        "default": {
            "offpeak": {"cache_hit": 0.003, "cache_miss": 0.15, "output": 0.60},
            "peak":    {"cache_hit": 0.006, "cache_miss": 0.30, "output": 1.20},
        },
    },
}


def resolve_pricing(override=None):
    """合并默认定价、环境变量 H4_PRICING_JSON 与显式覆盖。"""
    base = json.loads(json.dumps(DEFAULT_PRICING))
    env_raw = (os.environ.get("H4_PRICING_JSON") or "").strip()
    sources = []
    if env_raw:
        try:
            sources.append(json.loads(env_raw))
        except Exception:
            pass
    if isinstance(override, dict):
        sources.append(override)
    for src in sources:
        if not isinstance(src, dict):
            continue
        if src.get("usd_to_cny") is not None:
            try:
                base["usd_to_cny"] = float(src["usd_to_cny"])
            except (TypeError, ValueError):
                pass
        if isinstance(src.get("per_1m_usd"), dict):
            for mk, mv in src["per_1m_usd"].items():
                if isinstance(mv, dict):
                    base["per_1m_usd"][str(mk).lower()] = mv
    return base


def _rates_for(model_name, pricing):
    table = (pricing or DEFAULT_PRICING).get("per_1m_usd") or {}
    m = str(model_name or "").strip().lower()
    if m in table:
        return table[m]
    for k, v in table.items():
        if k != "default" and k in m:
            return v
    return table.get("default") or DEFAULT_PRICING["per_1m_usd"]["default"]


def parse_usage(usage):
    """标准化 DeepSeek / OpenAI usage 字段，兼容缓存命中与思考 token 细项。"""
    u = usage if isinstance(usage, dict) else {}
    prompt = int(u.get("prompt_tokens") or 0)
    comp = int(u.get("completion_tokens") or 0)
    total = int(u.get("total_tokens") or (prompt + comp))

    p_det = u.get("prompt_tokens_details") if isinstance(u.get("prompt_tokens_details"), dict) else {}
    hit = u.get("prompt_cache_hit_tokens")
    if hit is None:
        hit = p_det.get("cached_tokens")
    hit = max(0, int(hit or 0))
    miss = u.get("prompt_cache_miss_tokens")
    if miss is None:
        miss = max(0, prompt - hit)
    miss = max(0, int(miss or 0))

    c_det = u.get("completion_tokens_details") if isinstance(u.get("completion_tokens_details"), dict) else {}
    rsn_tok = max(0, int(c_det.get("reasoning_tokens") or 0))
    vis_tok = max(0, comp - rsn_tok)
    return {
        "prompt_tokens": prompt,
        "cache_hit_tokens": hit,
        "cache_miss_tokens": miss,
        "completion_tokens": comp,
        "reasoning_tokens": rsn_tok,
        "visible_completion_tokens": vis_tok,
        "total_tokens": total,
    }


def estimate_cost(usage_norm, model_name, pricing=None):
    """按 DeepSeek 谷时/峰时分段单价估算单次或汇总 USD & CNY 成本。"""
    pr = pricing or resolve_pricing()
    rates = _rates_for(model_name, pr)
    fx = float(pr.get("usd_to_cny", 7.25))
    hit = float(usage_norm.get("cache_hit_tokens") or 0) / 1e6
    miss = float(usage_norm.get("cache_miss_tokens") or 0) / 1e6
    out = float(usage_norm.get("completion_tokens") or 0) / 1e6

    off_r = rates.get("offpeak") or DEFAULT_PRICING["per_1m_usd"]["default"]["offpeak"]
    pk_r = rates.get("peak") or DEFAULT_PRICING["per_1m_usd"]["default"]["peak"]
    usd_off = hit * float(off_r["cache_hit"]) + miss * float(off_r["cache_miss"]) + out * float(off_r["output"])
    usd_pk = hit * float(pk_r["cache_hit"]) + miss * float(pk_r["cache_miss"]) + out * float(pk_r["output"])
    return {
        "cost_usd_offpeak": round(usd_off, 6),
        "cost_usd_peak": round(usd_pk, 6),
        "cost_cny_offpeak": round(usd_off * fx, 5),
        "cost_cny_peak": round(usd_pk * fx, 5),
    }


def _load_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return None


def _load_gz_json(path):
    try:
        return json.loads(gzip.decompress(Path(path).read_bytes()).decode("utf-8"))
    except Exception:
        return None


def _percentile(vals, q):
    if not vals:
        return None
    s = sorted(float(v) for v in vals)
    if len(s) == 1:
        return round(s[0], 3)
    pos = (len(s) - 1) * float(q)
    lo = int(pos)
    hi = min(len(s) - 1, lo + 1)
    frac = pos - lo
    return round(s[lo] * (1.0 - frac) + s[hi] * frac, 3)


def collect_call_records(run_dir, pricing=None):
    """扫描 `<run_dir>/calls/*/*`，返回 (ledger_rows, thinking_rows, summary_dict)。"""
    run_p = Path(run_dir)
    pr = resolve_pricing(pricing)
    calls_root = run_p / "calls"
    ledger = []
    thinking_rows = []

    if calls_root.is_dir():
        pairs = []
        for rd in sorted(calls_root.glob("*")):
            if not rd.is_dir():
                continue
            for ad in sorted(rd.glob("a*")):
                if ad.is_dir():
                    pairs.append((rd.name, ad.name, ad))

        for rid, aid, adir in pairs:
            meta = _load_json(adir / "meta.json") or {}
            res = _load_json(adir / "result.json") or {}
            tr = _load_json(adir / "transport.json") or (res.get("transport") if isinstance(res.get("transport"), dict) else {}) or {}
            req_body = _load_gz_json(adir / "request.body.gz") or {}

            role = str(meta.get("role") or "unknown")
            status = str(meta.get("status") or "unknown")
            backend = str(meta.get("backend") or "")
            sent_wall = meta.get("sent_wall")
            recv_wall = meta.get("recv_wall") or res.get("recv_wall")

            # 读取请求中是否显式声明了 DeepSeek thinking 开关
            th_obj = req_body.get("thinking") if isinstance(req_body, dict) else None
            if isinstance(th_obj, dict) and th_obj.get("type") in ("enabled", "disabled"):
                thinking_req = str(th_obj["type"])
            else:
                thinking_req = "unset"

            model_name = (tr.get("model_actual") or tr.get("model_requested")
                          or meta.get("model") or (req_body.get("model") if isinstance(req_body, dict) else None)
                          or "")
            has_http = bool(tr.get("http_status") is not None or tr.get("usage") is not None)
            latency_s = tr.get("latency_s")
            if latency_s is None and sent_wall is not None and recv_wall is not None:
                latency_s = round(max(0.0, float(recv_wall) - float(sent_wall)), 3)

            u = parse_usage(tr.get("usage"))
            cost = estimate_cost(u, model_name, pr)

            rsn_text = str(tr.get("reasoning_content") or "")
            rsn_rounds = tr.get("reasoning_rounds") if isinstance(tr.get("reasoning_rounds"), list) else None
            tlog = tr.get("tool_calls_log") if isinstance(tr.get("tool_calls_log"), list) else []
            n_tcalls = int(tr.get("n_tool_calls") or len(tlog))
            t_rounds = int(tr.get("tool_rounds") or (1 if has_http else 0))

            res_obj = res.get("result") if isinstance(res.get("result"), dict) else {}
            act_or_lvl = (res_obj.get("action") or res_obj.get("level")
                          or res_obj.get("status") or ("PLAN" if role == "planner" and not res.get("error") else None))
            vis_text = res.get("visible_text")
            if vis_text is None and isinstance(res_obj, dict):
                vis_text = res_obj.get("_raw_text")

            row = {
                "request_id": rid,
                "attempt_id": aid,
                "role": role,
                "backend": backend,
                "status": status,
                "has_http": has_http,
                "http_status": tr.get("http_status"),
                "sent_wall": sent_wall,
                "recv_wall": recv_wall,
                "latency_s": None if latency_s is None else round(float(latency_s), 3),
                "model": model_name or None,
                "thinking_requested": thinking_req,
                "request_bytes": int(meta.get("request_bytes") or 0),
                "prompt_tokens": u["prompt_tokens"],
                "cache_hit_tokens": u["cache_hit_tokens"],
                "cache_miss_tokens": u["cache_miss_tokens"],
                "completion_tokens": u["completion_tokens"],
                "reasoning_tokens": u["reasoning_tokens"],
                "visible_completion_tokens": u["visible_completion_tokens"],
                "total_tokens": u["total_tokens"],
                "reasoning_chars": len(rsn_text),
                "n_tool_calls": n_tcalls,
                "tool_rounds": t_rounds,
                "cost_usd_offpeak": cost["cost_usd_offpeak"],
                "cost_usd_peak": cost["cost_usd_peak"],
                "cost_cny_offpeak": cost["cost_cny_offpeak"],
                "cost_cny_peak": cost["cost_cny_peak"],
                "action_or_level": act_or_lvl,
                "error": res.get("error") or (meta.get("reason") if status == "unfinished_at_run_end" else None),
            }
            ledger.append(row)

            # 只要有思考过程、工具调用或真实可见回包文本，就写入集中可读的 thinking_log.jsonl
            if rsn_text or tlog or (has_http and (vis_text or row["error"])):
                t_entry = {
                    "request_id": rid,
                    "attempt_id": aid,
                    "role": role,
                    "sent_wall": sent_wall,
                    "latency_s": row["latency_s"],
                    "model": row["model"],
                    "thinking_requested": thinking_req,
                    "reasoning_tokens": u["reasoning_tokens"],
                    "completion_tokens": u["completion_tokens"],
                    "action_or_level": act_or_lvl,
                    "error": row["error"],
                    "reasoning_content": rsn_text,
                    "visible_text": vis_text,
                }
                if rsn_rounds:
                    t_entry["reasoning_rounds"] = rsn_rounds
                if tlog:
                    t_entry["tool_calls_log"] = tlog
                thinking_rows.append(t_entry)

    # 按发送时间排序，保持阅读时间线自然
    ledger.sort(key=lambda r: (float(r["sent_wall"] or 0.0), r["request_id"], r["attempt_id"]))
    thinking_rows.sort(key=lambda r: (float(r["sent_wall"] or 0.0), r["request_id"], r["attempt_id"]))

    summary = _aggregate_ledger(ledger, pr)
    return ledger, thinking_rows, summary


def _empty_bucket():
    return {
        "attempts": 0, "api_attempts": 0, "ok": 0, "errors": 0,
        "prompt_tokens": 0, "cache_hit_tokens": 0, "cache_miss_tokens": 0,
        "completion_tokens": 0, "reasoning_tokens": 0, "visible_completion_tokens": 0,
        "total_tokens": 0, "reasoning_chars": 0, "n_with_reasoning": 0,
        "n_tool_calls": 0, "tool_rounds": 0,
        "total_latency_s": 0.0, "_lats": [],
        "cost_usd_offpeak": 0.0, "cost_usd_peak": 0.0,
        "cost_cny_offpeak": 0.0, "cost_cny_peak": 0.0,
    }


def _accum_bucket(b, r):
    b["attempts"] += 1
    if r["has_http"]:
        b["api_attempts"] += 1
    if r["status"] == "done" and not r["error"]:
        b["ok"] += 1
    elif r["status"] != "unfinished_at_run_end" and (r["error"] or r["status"] == "error"):
        b["errors"] += 1
    for k in ("prompt_tokens", "cache_hit_tokens", "cache_miss_tokens",
              "completion_tokens", "reasoning_tokens", "visible_completion_tokens",
              "total_tokens", "reasoning_chars", "n_tool_calls", "tool_rounds"):
        b[k] += int(r.get(k) or 0)
    if int(r.get("reasoning_chars") or 0) > 0 or int(r.get("reasoning_tokens") or 0) > 0:
        b["n_with_reasoning"] += 1
    if r.get("latency_s") is not None and r["has_http"]:
        lat = float(r["latency_s"])
        b["total_latency_s"] += lat
        b["_lats"].append(lat)
    for ck in ("cost_usd_offpeak", "cost_usd_peak", "cost_cny_offpeak", "cost_cny_peak"):
        b[ck] += float(r.get(ck) or 0.0)


def _finalize_bucket(b):
    lats = b.pop("_lats")
    out = dict(b)
    out["total_latency_s"] = round(out["total_latency_s"], 3)
    out["avg_latency_s"] = round(sum(lats) / len(lats), 3) if lats else None
    out["p50_latency_s"] = _percentile(lats, 0.50)
    out["p95_latency_s"] = _percentile(lats, 0.95)
    out["max_latency_s"] = round(max(lats), 3) if lats else None
    out["cache_hit_rate"] = (
        round(out["cache_hit_tokens"] / out["prompt_tokens"], 4)
        if out["prompt_tokens"] > 0 else 0.0
    )
    out["reasoning_share_of_completion"] = (
        round(out["reasoning_tokens"] / out["completion_tokens"], 4)
        if out["completion_tokens"] > 0 else 0.0
    )
    out["cost_usd_offpeak"] = round(out["cost_usd_offpeak"], 6)
    out["cost_usd_peak"] = round(out["cost_usd_peak"], 6)
    out["cost_cny_offpeak"] = round(out["cost_cny_offpeak"], 4)
    out["cost_cny_peak"] = round(out["cost_cny_peak"], 4)
    return out


def _aggregate_ledger(ledger, pricing):
    tot = _empty_bucket()
    by_role = {}
    by_think = {}
    unfinished = 0
    for r in ledger:
        if r["status"] == "unfinished_at_run_end":
            unfinished += 1
        _accum_bucket(tot, r)
        role = r["role"]
        by_role.setdefault(role, _empty_bucket())
        _accum_bucket(by_role[role], r)
        tm = r["thinking_requested"]
        by_think.setdefault(tm, _empty_bucket())
        _accum_bucket(by_think[tm], r)

    tot_f = _finalize_bucket(tot)
    roles_f = {k: _finalize_bucket(v) for k, v in sorted(by_role.items())}
    think_f = {k: _finalize_bucket(v) for k, v in sorted(by_think.items())}
    return {
        "total_attempts": tot_f["attempts"],
        "api_attempts": tot_f["api_attempts"],
        "ok_attempts": tot_f["ok"],
        "error_attempts": tot_f["errors"],
        "unfinished_attempts": unfinished,
        "tokens": {
            "prompt_tokens": tot_f["prompt_tokens"],
            "cache_hit_tokens": tot_f["cache_hit_tokens"],
            "cache_miss_tokens": tot_f["cache_miss_tokens"],
            "cache_hit_rate": tot_f["cache_hit_rate"],
            "completion_tokens": tot_f["completion_tokens"],
            "reasoning_tokens": tot_f["reasoning_tokens"],
            "visible_completion_tokens": tot_f["visible_completion_tokens"],
            "reasoning_share_of_completion": tot_f["reasoning_share_of_completion"],
            "total_tokens": tot_f["total_tokens"],
        },
        "thinking": {
            "n_with_reasoning": tot_f["n_with_reasoning"],
            "total_reasoning_chars": tot_f["reasoning_chars"],
            "by_mode": {
                k: {
                    "attempts": v["attempts"],
                    "api_attempts": v["api_attempts"],
                    "avg_latency_s": v["avg_latency_s"],
                    "reasoning_tokens": v["reasoning_tokens"],
                    "total_tokens": v["total_tokens"],
                    "cost_cny_offpeak": v["cost_cny_offpeak"],
                    "cost_cny_peak": v["cost_cny_peak"],
                }
                for k, v in think_f.items()
            },
        },
        "tools": {
            "total_tool_calls": tot_f["n_tool_calls"],
            "total_tool_rounds": tot_f["tool_rounds"],
        },
        "latency_s": {
            "total": tot_f["total_latency_s"],
            "avg": tot_f["avg_latency_s"],
            "p50": tot_f["p50_latency_s"],
            "p95": tot_f["p95_latency_s"],
            "max": tot_f["max_latency_s"],
        },
        "cost": {
            "usd_offpeak": tot_f["cost_usd_offpeak"],
            "usd_peak": tot_f["cost_usd_peak"],
            "cny_offpeak": tot_f["cost_cny_offpeak"],
            "cny_peak": tot_f["cost_cny_peak"],
            "usd_to_cny": pricing.get("usd_to_cny", 7.25),
            "pricing_basis": "DeepSeek API USD/1M tokens (configurable via H4_PRICING_JSON / h4_user_config.json)",
        },
        "by_role": roles_f,
    }


def render_run_report(run_id, metrics, summary):
    """生成可读的中文单次实验汇总 Markdown 报告（直接存为 run_report.md）。"""
    m = metrics or {}
    tok = summary["tokens"]
    cost = summary["cost"]
    lat = summary["latency_s"]
    h4m = m.get("h4") or {}
    sh = h4m.get("shield") or {}
    cg = h4m.get("cognitive") or {}
    rc = h4m.get("recovery") or {}
    eb = h4m.get("error_budget") or {}
    ck = h4m.get("cockpit") or {}

    lines = [
        "# H4 单次运行全量信息与成本报告：`%s`" % (run_id or m.get("run_id") or "-"),
        "",
        "## 一、任务结局与物理执行指标",
        "",
        "- **术式 / 任务**：`%s` / `%s`（后端 `%s`，配置 `%s`）"
        % ((m.get("procedure") or {}).get("id") or "-", m.get("task") or "-",
           m.get("backend") or "-", m.get("backend_configured") or "-"),
        "- **结局 / 终态阶段**：`%s` / `%s`（停机锁=`%s`）"
        % (m.get("outcome"), m.get("phase_final"), m.get("stop_latched")),
        "- **执行与观测规模**：短段 `%s`、高层决策 `%s`、采集帧 `%s`、总墙钟耗时见 `events.jsonl`"
        % (m.get("segments"), m.get("decisions"), m.get("frames")),
        "- **终态几何误差**：`follow_final_mm=%s`、`lateral_final_mm=%s`、`axial_final_mm=%s`、`axis_deg_final=%s`"
        % (m.get("follow_final_mm"), m.get("lateral_final_mm"),
           m.get("axial_final_mm"), m.get("axis_deg_final")),
        "",
        "## 二、API 调用、思考（Reasoning）与成本核算",
        "",
        "- **调用次数**：总尝试 `%d` 次（真实 API `%d` 次，成功 `%d`，失败 `%d`，未收尾 `%d`）"
        % (summary["total_attempts"], summary["api_attempts"], summary["ok_attempts"],
           summary["error_attempts"], summary["unfinished_attempts"]),
        "- **Token 总用量**：总计 **`%d`**（Prompt `%d` [缓存命中 `%d` / 未命中 `%d`，命中率 **`%.1f%%`**]；Completion `%d` [思考 Reasoning **`%d`**（占输出 **`%.1f%%`**）/ 可见正文 `%d`]）"
        % (tok["total_tokens"], tok["prompt_tokens"], tok["cache_hit_tokens"],
           tok["cache_miss_tokens"], tok["cache_hit_rate"] * 100.0,
           tok["completion_tokens"], tok["reasoning_tokens"],
           tok["reasoning_share_of_completion"] * 100.0, tok["visible_completion_tokens"]),
        "- **思考链归档**：含思考内容 `%d` 次、累计思考字符 `%d` 字（完整原文见 `thinking_log.jsonl`）"
        % (summary["thinking"]["n_with_reasoning"], summary["thinking"]["total_reasoning_chars"]),
        "- **并行工具调用**：总工具调用 `%d` 次 / 工具轮次 `%d` 轮"
        % (summary["tools"]["total_tool_calls"], summary["tools"]["total_tool_rounds"]),
        "- **网络往返延迟**：累计 `%.2f s`｜均值 `%s s`｜P50 `%s s`｜P95 `%s s`｜最大 `%s s`"
        % (lat["total"], lat["avg"], lat["p50"], lat["p95"], lat["max"]),
        "- **估算费用（汇率 1 USD = %.2f CNY）**：" % float(cost["usd_to_cny"]),
        "  - **谷时 Off-Peak**：`$%.6f` ≈ **`¥%.4f`**" % (cost["usd_offpeak"], cost["cny_offpeak"]),
        "  - **峰时 Peak**：`$%.6f` ≈ **`¥%.4f`**" % (cost["usd_peak"], cost["cny_peak"]),
        "",
        "### 分角色 Token / 思考 / 延迟 / 成本明细",
        "",
        "| 角色 | 尝试/API | Prompt (命中率) | Completion (思考 Token) | 总 Token | 均延迟 (s) | 谷时费用 (¥) | 峰时费用 (¥) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for role, r in summary["by_role"].items():
        lines.append(
            "| `%s` | %d / %d | %d (%.1f%%) | %d (%d) | %d | %s | ¥%.4f | ¥%.4f |"
            % (role, r["attempts"], r["api_attempts"], r["prompt_tokens"],
               r["cache_hit_rate"] * 100.0, r["completion_tokens"], r["reasoning_tokens"],
               r["total_tokens"], r["avg_latency_s"], r["cost_cny_offpeak"], r["cost_cny_peak"])
        )

    lines += [
        "",
        "### 按思考开关（`thinking`）统计对照",
        "",
        "| `thinking` 模式 | 尝试/API | 均延迟 (s) | 思考 Token | 总 Token | 谷时费用 (¥) | 峰时费用 (¥) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for tm, tv in (summary["thinking"].get("by_mode") or {}).items():
        lines.append(
            "| `%s` | %d / %d | %s | %d | %d | ¥%.4f | ¥%.4f |"
            % (tm, tv["attempts"], tv["api_attempts"], tv["avg_latency_s"],
               tv["reasoning_tokens"], tv["total_tokens"],
               tv["cost_cny_offpeak"], tv["cost_cny_peak"])
        )

    if h4m:
        op = h4m.get("obstacle_planner") or {}
        hf = h4m.get("hf_monitor") or {}
        gv = h4m.get("governance") or {}
        lines += [
            "",
            "## 三、H4 / H4.5 创新模块与治理层运行遥测",
            "",
            "- **双速认知路由**：策略=`%s`，快思考=`%s`，慢思考=`%s`（快思考占比 `%s`）"
            % (cg.get("policy"), cg.get("fast_calls"), cg.get("slow_calls"), cg.get("fast_ratio")),
            "- **根信任安全护栏**：动作校验=`%s`（拦截 `%s`），CBF 短段校验=`%s`（夹紧 `%s` / 拦截 `%s`），幻觉复算=`%s`（拦截 `%s`，关键幻觉 `%s`）"
            % (sh.get("action_checked"), sh.get("action_blocked"), sh.get("seg_checked"),
               sh.get("seg_clamped"), sh.get("seg_blocked"), sh.get("claims_checked"),
               sh.get("claims_intercepted"), sh.get("critical_hallucinations")),
            "- **SRT-H 闭环恢复**：触发=`%s`，升级人工=`%s`，已用=`%s`"
            % (rc.get("total_triggers"), rc.get("escalations"), rc.get("used")),
            "- **六项误差预算**：采样=`%s`，均值 RSS=`%s mm`，最大 RSS=`%s mm`"
            % (eb.get("n_samples"), eb.get("rss_mean_mm"), eb.get("rss_max_mm")),
            "- **手术视觉驾驶舱**：模式=`%s`，AR+SoM=`%s`，渲染次数=`%s`"
            % (ck.get("mode"), ck.get("ar_overlay"), ck.get("renders")),
            "- **底层无真值避障规划器**：规划次数=`%s`，绕行弧线启用=`%s`，安全间隙门槛=`%s mm`（末次方案 `%s` / 已授权=`%s`）"
            % (op.get("plans_built"), op.get("detours_used"), op.get("safe_clearance_mm"),
               (op.get("last_plan") or {}).get("strategy"),
               (op.get("last_plan") or {}).get("authorized")),
            "- **高频底层安全监测器**：巡检次数=`%s`，告警总数=`%s`"
            % (hf.get("checks"), hf.get("n_alerts")),
            "- **管理学治理看板（LLM 主导 Line-Staff + MBE + Andon-PDCA + H4.7）**：安灯拉响=`%s`（按类 `%s`），PDCA 结案=`%s`（均值 `%s` 轮），MBE 委派步=`%s` / 高层介入=`%s`（委派率 `%s`）"
            % (gv.get("andon_pulls"), gv.get("andon_by_code"), gv.get("pdca_closed"),
               gv.get("mean_resolution_rounds"), gv.get("mbe_delegated_ops"),
               gv.get("mbe_executive_calls"), gv.get("mbe_delegation_ratio")),
            "- **H4.7 SPC + 动态 FMEA 与权变授权**：最大 RPN=`%s`（终态 `%s`，态势分布 `%s`），SPC 漂移=`%s`（失控 `%s`），LLM 授权指令=`%s`（主动收紧 `%s` / 安全封顶 `%s`，终态档位 `%s` / `step_scale=%s`）"
            % (gv.get("fmea_max_rpn"), (gv.get("fmea_last") or {}).get("band"),
               gv.get("fmea_band_counts"),
               (eb.get("spc") or {}).get("n_drift_events", 0),
               (eb.get("spc") or {}).get("n_ooc_events", 0),
               (gv.get("delegation") or {}).get("llm_commands", 0),
               (gv.get("delegation") or {}).get("llm_tighter_overrides", 0),
               (gv.get("delegation") or {}).get("safety_ceiling_caps", 0),
               (gv.get("delegation") or {}).get("effective_level"),
               (gv.get("delegation") or {}).get("effective_step_scale")),
            "- **H4.7 HRO WHO 四眼双签与魔鬼代言人**：门控核验=`%s`（双签放行 `%s` / 缺主刀签 `%s` / 参谋 QA 拦 `%s` / 主刀主动 HOLD `%s`），已签门控=`%s`；魔鬼代言人质询=`%s`（主刀缓解推进 `%s` / 采纳暂缓 `%s`）"
            % ((gv.get("stage_gates") or {}).get("evaluated", 0),
               (gv.get("stage_gates") or {}).get("approved", 0),
               (gv.get("stage_gates") or {}).get("blocked_missing_llm", 0),
               (gv.get("stage_gates") or {}).get("blocked_staff_qa", 0),
               (gv.get("stage_gates") or {}).get("llm_held", 0),
               (gv.get("stage_gates") or {}).get("approved_keys", []),
               (gv.get("devils_advocate") or {}).get("opened", 0),
               (gv.get("devils_advocate") or {}).get("resolved_mitigated", 0),
               (gv.get("devils_advocate") or {}).get("resolved_deferred", 0)),
        ]
        tm = (m.get("procedure") or {}).get("task_metrics") or {}
        if tm.get("n_tunnels_planned") and int(tm.get("n_tunnels_planned") or 0) > 1:
            lines += [
                "- **双隧道解剖 ACL 执行**：计划隧道数=`%s`，前置归档=`%s`，终态活动隧道=`%s`"
                % (tm.get("n_tunnels_planned"),
                   [c.get("id") for c in (tm.get("tunnels_completed") or [])],
                   tm.get("active_tunnel")),
            ]

    lines += [
        "",
        "## 四、本运行目录落盘文件索引",
        "",
        "- `config.json`：冻结配置（不含 API Key）",
        "- `events.jsonl`：全链路事件流（含墙钟/仿真时间、护栏、恢复、认知路由、段执行）",
        "- `trajectory.jsonl`：物理真值与估计位姿轨迹",
        "- `metrics.json`：结构化总指标（含 `cost_and_usage` 与 `h4` 全量遥测）",
        "- `api_ledger.jsonl`：逐次 API 调用 Token/延迟/费用账本",
        "- `thinking_log.jsonl`：每次调用完整 `reasoning_content` 思考链 + 最终回复 + 工具调用记录",
        "- `calls/<request_id>/<attempt_id>/`：字节级原始请求/回包/传输元数据与 `assets/sha256/` 图像资产",
        "- `manifest.json`：全目录文件 SHA-256 完整性清单",
        "",
    ]
    return "\n".join(lines)


def export_run_telemetry(run_dir, metrics=None, pricing=None, write_files=True):
    """汇总并写出 `api_ledger.jsonl`、`thinking_log.jsonl`、`run_report.md`，返回 `summary`。"""
    run_p = Path(run_dir)
    ledger, thinking_rows, summary = collect_call_records(run_p, pricing=pricing)
    if write_files:
        (run_p / "api_ledger.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ledger),
            encoding="utf-8",
        )
        (run_p / "thinking_log.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in thinking_rows),
            encoding="utf-8",
        )
        run_id = (metrics or {}).get("run_id") or run_p.name
        report_md = render_run_report(run_id, metrics, summary)
        (run_p / "run_report.md").write_text(report_md, encoding="utf-8")
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description="H4 单次运行思考链、Token 与成本统计工具")
    ap.add_argument("run_dir", help="运行目录路径，如 runs/h4_api_01 或 ../H3v1/runs/api6")
    ap.add_argument("--readonly", action="store_true",
                    help="只读模式：仅打印汇总 JSON，不向目标目录写入任何文件")
    a = ap.parse_args(argv)
    run_p = Path(a.run_dir)
    met = _load_json(run_p / "metrics.json") or {}
    summary = export_run_telemetry(run_p, metrics=met, write_files=not a.readonly)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
