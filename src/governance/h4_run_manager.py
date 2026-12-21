# -*- coding: utf-8 -*-
"""H4 文件管理与实验信息记录总管（零外部依赖，支持 CLI 与运行时自动索引）。

核心职责
--------
1. **跨实验集中台账**：自动扫描 `runs/<run_id>/`，汇总生成：
   - `runs/experiments_index.jsonl`：结构化实验台账（每行一次实验，按时间排序，方便论文制表/绘图）；
   - `runs/EXPERIMENTS_INDEX.md`：中文 Markdown 总览表（含每次实验的配置、结局、几何精度、安全护栏、
     Token/思考占比、峰/谷时费用及 `run_report.md` / `thinking_log.jsonl` / `api_ledger.jsonl` 快捷链接，
     以及全部实验累计 Token 与成本合计）。
2. **中间产物安全清理**：一键清理 `__pycache__/`、`runs/_selftest/`、`*.pyc`、`*.tmp`、`*.bak`
   等中间产物，绝不误删真实实验目录、`artifacts/` 或 `h4_user_config.json`。
3. **单次实验一键审计**：联合调用 `h5_audit` + `h5_replay` + 遥测完整性校验。

常用命令
--------
    python h4_run_manager.py list
    python h4_run_manager.py rebuild-index
    python h4_run_manager.py clean
    python h4_run_manager.py audit <run_id>
"""
import argparse
import datetime
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

_H4_ROOT = Path(__file__).resolve().parents[2]
if str(_H4_ROOT) not in sys.path:
    sys.path.insert(0, str(_H4_ROOT))
from src._paths import H4_ROOT as HERE, PROJECT_ROOT as _PROJECT_ROOT, RUNS_DIR as DEFAULT_RUNS_ROOT, bootstrap as _bootstrap_h4  # noqa: E402
_bootstrap_h4()
INDEX_JSONL_NAME = "experiments_index.jsonl"
INDEX_MD_NAME = "EXPERIMENTS_INDEX.md"


def _load_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return None


def _dir_size_bytes(path):
    total = 0
    for p in Path(path).rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return total


def _is_experiment_dir(p):
    """判定是否为正式实验目录（跳过 _selftest、隐藏目录、非目录与无 metrics.json 的残缺目录）。"""
    p = Path(p)
    if not p.is_dir():
        return False
    name = p.name
    if name.startswith(".") or name.startswith("_"):
        return False
    return (p / "metrics.json").is_file()


def build_run_record(run_dir):
    """从单次运行目录提取标准化的跨实验台账记录。"""
    rd = Path(run_dir)
    met = _load_json(rd / "metrics.json") or {}
    cfg = _load_json(rd / "config.json") or {}
    run_meta = _load_json(rd / "run.json") or {}
    cu = met.get("cost_and_usage") or {}
    tok = cu.get("tokens") or {}
    thk = cu.get("thinking") or {}
    tls = cu.get("tools") or {}
    lat = cu.get("latency_s") or {}
    cost = cu.get("cost") or {}

    h4m = met.get("h4") or {}
    sh = h4m.get("shield") or {}
    rec = h4m.get("recovery") or {}
    ckp = h4m.get("cockpit") or {}
    eb = h4m.get("error_budget") or {}
    proc = met.get("procedure") or {}
    tmet = (proc.get("task_metrics") or {}).get("tunnel") or {}

    run_id = str(met.get("run_id") or rd.name)
    started_utc = run_meta.get("started_utc")
    if not started_utc:
        try:
            ts = (rd / "metrics.json").stat().st_mtime
            started_utc = datetime.datetime.utcfromtimestamp(ts).strftime("%Y-%m-%dT%H:%M:%SZ")
        except OSError:
            started_utc = ""

    procedure_id = (
        proc.get("id")
        or cfg.get("procedure")
        or met.get("task")
        or cfg.get("task")
        or ""
    )
    size_mb = round(_dir_size_bytes(rd) / (1024.0 * 1024.0), 3)

    return {
        "schema": "h4.experiment-record/1",
        "run_id": run_id,
        "started_utc": started_utc,
        "procedure": procedure_id,
        "scenario": met.get("scenario") or cfg.get("scenario") or "normal",
        "backend": met.get("backend") or met.get("backend_configured") or "",
        "model": cfg.get("model") or run_meta.get("model") or "",
        "planner_mode": (met.get("planner") or {}).get("mode") or cfg.get("planner_mode") or "",
        "planner_source": (met.get("planner") or {}).get("source") or "",
        "supervisor_mode": cfg.get("supervisor_mode") or run_meta.get("supervisor_mode") or "",
        "h4": {
            "thinking_policy": cfg.get("thinking_policy") or (h4m.get("cognitive") or {}).get("policy") or "",
            "cockpit_mode": cfg.get("cockpit_mode") or ckp.get("mode") or "",
            "cockpit_ar_overlay": bool(cfg.get("cockpit_ar_overlay", True)),
            "use_parallel_tools": bool(cfg.get("use_parallel_tools", False)),
            "enable_shield": bool(cfg.get("enable_shield", True)),
            "enable_recovery": bool(cfg.get("enable_recovery", True)),
        },
        "outcome": met.get("outcome") or "",
        "phase_final": met.get("phase_final") or "",
        "segments": int(met.get("segments") or 0),
        "frames": int(met.get("frames") or 0),
        "geometry": {
            "follow_final_mm": met.get("follow_final_mm"),
            "lateral_final_mm": met.get("lateral_final_mm"),
            "axial_final_mm": met.get("axial_final_mm"),
            "axis_deg_final": met.get("axis_deg_final"),
            "entry_final_mm": met.get("entry_final_mm"),
            "tunnel_depth_mm": tmet.get("depth_mm"),
            "reached_target": tmet.get("reached_target"),
            "rss_max_mm": eb.get("rss_max_mm"),
        },
        "safety": {
            "shield_blocked": int(sh.get("action_blocked") or 0) + int(sh.get("seg_blocked") or 0),
            "shield_clamped": int(sh.get("seg_clamped") or 0),
            "claims_intercepted": int(sh.get("claims_intercepted") or 0),
            "recovery_triggers": int(rec.get("total_triggers") or 0),
            "cockpit_renders": int(ckp.get("renders") or 0),
        },
        "usage": {
            "api_attempts": int(cu.get("api_attempts") or 0),
            "ok_attempts": int(cu.get("ok_attempts") or 0),
            "error_attempts": int(cu.get("error_attempts") or 0),
            "prompt_tokens": int(tok.get("prompt_tokens") or 0),
            "cache_hit_rate": float(tok.get("cache_hit_rate") or 0.0),
            "completion_tokens": int(tok.get("completion_tokens") or 0),
            "reasoning_tokens": int(tok.get("reasoning_tokens") or 0),
            "reasoning_share": float(tok.get("reasoning_share_of_completion") or 0.0),
            "total_tokens": int(tok.get("total_tokens") or 0),
            "n_with_reasoning": int(thk.get("n_with_reasoning") or 0),
            "total_tool_calls": int(tls.get("total_tool_calls") or 0),
            "avg_latency_s": lat.get("avg"),
            "cost_usd_offpeak": float(cost.get("usd_offpeak") or 0.0),
            "cost_usd_peak": float(cost.get("usd_peak") or 0.0),
            "cost_cny_offpeak": float(cost.get("cny_offpeak") or 0.0),
            "cost_cny_peak": float(cost.get("cny_peak") or 0.0),
        },
        "disk_mb": size_mb,
        "files": {
            "run_report": "%s/run_report.md" % rd.name if (rd / "run_report.md").is_file() else None,
            "metrics": "%s/metrics.json" % rd.name,
            "api_ledger": "%s/api_ledger.jsonl" % rd.name if (rd / "api_ledger.jsonl").is_file() else None,
            "thinking_log": "%s/thinking_log.jsonl" % rd.name if (rd / "thinking_log.jsonl").is_file() else None,
            "events": "%s/events.jsonl" % rd.name if (rd / "events.jsonl").is_file() else None,
            "manifest": "%s/manifest.json" % rd.name if (rd / "manifest.json").is_file() else None,
        },
    }


def _fmt(v, nd=2):
    if v is None:
        return "-"
    if isinstance(v, float):
        return ("%%.%df" % nd) % v
    return str(v)


def render_index_markdown(records):
    """把全部实验台账渲染成可读的中文 Markdown 汇总表。"""
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    tot_api = sum(r["usage"]["api_attempts"] for r in records)
    tot_tok = sum(r["usage"]["total_tokens"] for r in records)
    tot_rsn = sum(r["usage"]["reasoning_tokens"] for r in records)
    tot_usd_off = sum(r["usage"]["cost_usd_offpeak"] for r in records)
    tot_usd_pk = sum(r["usage"]["cost_usd_peak"] for r in records)
    tot_cny_off = sum(r["usage"]["cost_cny_offpeak"] for r in records)
    tot_cny_pk = sum(r["usage"]["cost_cny_peak"] for r in records)
    tot_mb = sum(float(r.get("disk_mb") or 0.0) for r in records)

    lines = [
        "# H4 实验信息记录总账（Experiments Index）",
        "",
        "- 更新时间：`%s`" % now_str,
        "- 实验总数：**%d** 次（累计占用磁盘 `%.2f MB`）" % (len(records), tot_mb),
        "- 累计 API 调用：**%d** 次 | 累计 Token：**%d**（其中思考 Token **%d**）"
        % (tot_api, tot_tok, tot_rsn),
        "- 累计估算费用：谷时 **`$%.4f`（约 `¥%.2f`）** / 峰时 **`$%.4f`（约 `¥%.2f`）**"
        % (tot_usd_off, tot_cny_off, tot_usd_pk, tot_cny_pk),
        "",
        "## 一、实验对比总表",
        "",
        "| Run ID | 时间 (UTC) | 术式 | 模式 (`cockpit / think / tools`) | 结局 / 终态 | 段数 | 终末横偏 / 轴角 | 护栏拦/夹/幻觉 | API (错) | 总 Token (思考) | 费用 谷/峰 (CNY) | 报告与日志 |",
        "| :--- | :--- | :--- | :--- | :--- | ---: | :--- | :--- | ---: | ---: | ---: | :--- |",
    ]
    if not records:
        lines.append("| *(暂无正式实验记录)* | - | - | - | - | - | - | - | - | - | - | - |")
    else:
        for r in records:
            h4 = r["h4"]
            g = r["geometry"]
            s = r["safety"]
            u = r["usage"]
            f = r["files"]
            mode_str = "%s / %s / %s" % (
                h4["cockpit_mode"] or "-",
                h4["thinking_policy"] or "-",
                "tools" if h4["use_parallel_tools"] else "notool",
            )
            geo_str = "%s mm / %s°" % (_fmt(g.get("lateral_final_mm"), 2), _fmt(g.get("axis_deg_final"), 2))
            if g.get("tunnel_depth_mm") is not None:
                geo_str += " (深%smm)" % _fmt(g.get("tunnel_depth_mm"), 1)
            safe_str = "%d / %d / %d" % (s["shield_blocked"], s["shield_clamped"], s["claims_intercepted"])
            links = []
            if f.get("run_report"):
                links.append("[报告](%s)" % f["run_report"])
            if f.get("thinking_log"):
                links.append("[思考](%s)" % f["thinking_log"])
            if f.get("api_ledger"):
                links.append("[账本](%s)" % f["api_ledger"])
            if f.get("metrics"):
                links.append("[指标](%s)" % f["metrics"])
            t_short = (r.get("started_utc") or "-")[:19].replace("T", " ")
            lines.append(
                "| `%s` | %s | `%s` | `%s` | `%s` / `%s` | %d | %s | %s | %d (%d) | %d (%d) | ¥%.3f / ¥%.3f | %s |"
                % (
                    r["run_id"], t_short, r["procedure"] or "-", mode_str,
                    r["outcome"] or "-", r["phase_final"] or "-", r["segments"],
                    geo_str, safe_str,
                    u["api_attempts"], u["error_attempts"],
                    u["total_tokens"], u["reasoning_tokens"],
                    u["cost_cny_offpeak"], u["cost_cny_peak"],
                    " · ".join(links) or "-",
                )
            )
    lines.extend([
        "",
        "## 二、单次实验目录规范",
        "",
        "每次实验目录 `runs/<run_id>/` 自动归档以下完整证据链（所有文件均纳入 `manifest.json` 哈希校验）：",
        "- `run_report.md`：中文可读单次实验总报告（结局、几何、护栏、Token、成本、逐角色统计）",
        "- `thinking_log.jsonl`：每次调用的完整思考链原文（`reasoning_content` + 多轮 `reasoning_rounds` + `visible_text` + `tool_calls_log`）",
        "- `api_ledger.jsonl`：逐次 API 调用明细账本（Prompt/缓存命中/思考 Token、延迟、谷/峰费用）",
        "- `metrics.json`：结构化全指标（含 `cost_and_usage`、`h4`、`procedure`）",
        "- `calls/<request_id>/aXX/`：每次请求的逐字节 `request.body.gz`、`response.raw.gz`、`transport.json`、`result.json`",
        "- `assets/`、`snapshots/`、`events.jsonl`、`decisions.jsonl`、`manifest.json`",
        "",
    ])
    return "\n".join(lines)


def update_experiments_index(runs_root=None):
    """扫描 `runs/` 目录，重建 `experiments_index.jsonl` 与 `EXPERIMENTS_INDEX.md`。"""
    root = Path(runs_root or DEFAULT_RUNS_ROOT)
    root.mkdir(parents=True, exist_ok=True)
    records = []
    for child in sorted(root.iterdir()):
        if _is_experiment_dir(child):
            records.append(build_run_record(child))
    records.sort(key=lambda r: (str(r.get("started_utc") or ""), str(r.get("run_id") or "")))

    jsonl_path = root / INDEX_JSONL_NAME
    md_path = root / INDEX_MD_NAME
    jsonl_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
        encoding="utf-8",
    )
    md_path.write_text(render_index_markdown(records), encoding="utf-8")
    return {
        "runs_root": str(root),
        "n_runs": len(records),
        "jsonl": str(jsonl_path),
        "markdown": str(md_path),
        "records": records,
    }


def clean_intermediates(h4_root=None, include_selftest=True):
    """安全清理 H4 目录下的中间产物（绝不触碰真实实验目录、artifacts 或用户配置）。"""
    root = Path(h4_root or HERE)
    removed = []
    freed_bytes = 0

    # 1) __pycache__ 与游离 .pyc/.pyo/.tmp/.bak
    for p in list(root.rglob("__pycache__")):
        if p.is_dir():
            sz = _dir_size_bytes(p)
            shutil.rmtree(p, ignore_errors=True)
            removed.append(str(p.relative_to(root)))
            freed_bytes += sz

    for pat in ("*.pyc", "*.pyo", "*.tmp", "*.bak"):
        for p in list(root.glob(pat)):
            if p.is_file():
                try:
                    sz = p.stat().st_size
                    p.unlink()
                    removed.append(str(p.relative_to(root)))
                    freed_bytes += sz
                except OSError:
                    pass

    # 2) runs/_selftest 与 runs/ 下无 metrics.json 且以 _ 或 tmp_ 开头的测试残留目录
    runs_dir = root / "runs"
    if include_selftest and runs_dir.is_dir():
        for child in list(runs_dir.iterdir()):
            if child.is_dir() and (child.name == "_selftest" or child.name.startswith("_tmp")):
                sz = _dir_size_bytes(child)
                shutil.rmtree(child, ignore_errors=True)
                removed.append(str(child.relative_to(root)))
                freed_bytes += sz

    return {
        "root": str(root),
        "removed_count": len(removed),
        "removed": removed,
        "freed_kb": round(freed_bytes / 1024.0, 2),
    }


def privacy_check(root=None):
    """推送前隐私与密钥安全体检：扫描 Git 跟踪文件及提交元信息中的密钥、手机号、邮箱与本机用户路径。"""
    root_p = Path(root) if root else HERE
    root_posix = str(root_p.resolve()).replace("\\", "/")
    files = []
    used_git = False
    if (root_p / ".git").exists():
        r = subprocess.run(
            ["git", "-c", "safe.directory=%s" % root_posix, "ls-files"],
            cwd=str(root_p), capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        if r.returncode == 0:
            used_git = True
            files = [root_p / x.strip() for x in r.stdout.splitlines() if x.strip()]
    if not used_git:
        skip_dirs = {".git", "__pycache__", "runs", ".pytest_cache"}
        for p in root_p.rglob("*"):
            if p.is_file() and not (set(p.parts) & skip_dirs):
                if p.name not in ("h4_user_config.json", "api_key.txt"):
                    files.append(p)

    forbidden_staged = []
    for f in files:
        rel = str(f.relative_to(root_p)).replace("\\", "/")
        if f.name in ("h4_user_config.json", "api_key.txt") or rel.startswith("runs/") or "__pycache__" in rel:
            forbidden_staged.append(rel)

    pat_sk = re.compile(r"sk-[A-Za-z0-9]{16,}")
    pat_phone = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
    pat_email = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
    pat_user = re.compile(r"[A-Za-z]:\\Users\\[^\s\"'`]+", re.I)
    pat_local = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:\\(?![ntr\"'\\])[^\s\"'`\)]+")

    issues = {
        "forbidden_files": forbidden_staged,
        "suspect_api_keys": [],
        "phone_numbers": [],
        "emails_in_files": [],
        "windows_user_paths": [],
        "local_drive_paths": [],
    }
    for f in files:
        if not f.is_file():
            continue
        raw = f.read_bytes()
        if b"\x00" in raw[:4096]:
            continue
        rel = str(f.relative_to(root_p)).replace("\\", "/")
        txt = raw.decode("utf-8", errors="ignore")
        for ln, line in enumerate(txt.splitlines(), 1):
            for m in pat_sk.finditer(line):
                tok = m.group(0)
                if not any(tok.startswith(p) for p in ("sk-test", "sk-unit", "sk-dummy", "sk-abc", "sk-xxx")):
                    issues["suspect_api_keys"].append("%s:%d" % (rel, ln))
            if pat_phone.search(line):
                issues["phone_numbers"].append("%s:%d" % (rel, ln))
            if pat_email.search(line):
                issues["emails_in_files"].append("%s:%d" % (rel, ln))
            if pat_user.search(line):
                issues["windows_user_paths"].append("%s:%d" % (rel, ln))
            for m in pat_local.finditer(line):
                val = m.group(0)
                if not val.lower().startswith("c:\\windows"):
                    issues["local_drive_paths"].append("%s:%d (%s)" % (rel, ln, val[:48]))

    git_meta_warnings = []
    if used_git:
        r_em = subprocess.run(
            ["git", "-c", "safe.directory=%s" % root_posix, "log", "--format=%h %ae", "-n", "10"],
            cwd=str(root_p), capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        if r_em.returncode == 0:
            for row in r_em.stdout.splitlines():
                parts = row.strip().split(None, 1)
                if len(parts) == 2:
                    sha, em = parts
                    if not em.endswith("@users.noreply.github.com"):
                        has_phone = bool(pat_phone.search(em))
                        masked = (em[:3] + "****" + em[em.find("@"):]) if "@" in em else "***"
                        git_meta_warnings.append({
                            "commit": sha,
                            "email_masked": masked,
                            "contains_phone_pattern": has_phone,
                        })

    files_clean = not any(issues[k] for k in ("forbidden_files", "suspect_api_keys", "phone_numbers",
                                              "emails_in_files", "windows_user_paths"))
    return {
        "ok": files_clean,
        "files_scanned": len(files),
        "used_git_index": used_git,
        "issues": issues,
        "git_author_email_warnings": git_meta_warnings,
    }


def clean_h4_temp_xmls(root=None):
    """仅清理 H4 运行生成的临时场景 XML（_e6d_v2_h4_*.xml / _e6d_v2__*.xml），绝不触碰历史 H1/H2/H3 XML。"""
    root_p = Path(root) if root else HERE
    ur5 = _PROJECT_ROOT / "11" / "universal_robots_ur5e"
    removed = []
    freed = 0
    if ur5.is_dir():
        for pat in ("_e6d_v2_h4_*.xml", "_e6d_v2__*.xml"):
            for fp in sorted(ur5.glob(pat)):
                if fp.is_file():
                    sz = fp.stat().st_size
                    try:
                        fp.unlink()
                        removed.append(fp.name)
                        freed += sz
                    except OSError:
                        pass
    return {"ur5_dir": str(ur5), "removed_count": len(removed),
            "removed": removed, "freed_kb": round(freed / 1024.0, 2)}


def audit_run(run_dir):
    """对单次运行目录执行 h5_audit + h5_replay + 遥测文件完整性联合核验。"""
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import h5_audit as AUD
    import h5_replay as REP

    rd = Path(run_dir)
    if not rd.is_dir():
        return {"ok": False, "error": "RUN_DIR_NOT_FOUND(%s)" % rd}
    aud = AUD.verify(rd)
    ids = REP._ids(rd)
    rep_rows = [REP.rebuild(rd, rid, aid) for rid, aid in ids]
    rep_bad = [r for r in rep_rows if not r.get("ok")]
    req_files = ["metrics.json", "manifest.json", "run_report.md",
                 "api_ledger.jsonl", "thinking_log.jsonl", "events.jsonl"]
    missing = [fn for fn in req_files if not (rd / fn).is_file()]
    ok = bool(aud.get("ok")) and (len(rep_bad) == 0) and (len(missing) == 0)
    return {
        "ok": ok,
        "run_dir": str(rd),
        "audit_ok": bool(aud.get("ok")),
        "audit_problems": aud.get("problems") or [],
        "replay_attempts": len(rep_rows),
        "replay_ok": len(rep_rows) - len(rep_bad),
        "replay_bad": [{"request_id": r.get("request_id"), "attempt_id": r.get("attempt_id"),
                        "problems": r.get("problems")} for r in rep_bad[:10]],
        "missing_files": missing,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="H4 实验信息记录与文件管理工具")
    sub = ap.add_subparsers(dest="cmd")

    p_list = sub.add_parser("list", help="列出 runs/ 下全部正式实验及统计")
    p_list.add_argument("--runs-root", default=str(DEFAULT_RUNS_ROOT))

    p_idx = sub.add_parser("rebuild-index", help="重建 runs/experiments_index.jsonl 与 EXPERIMENTS_INDEX.md")
    p_idx.add_argument("--runs-root", default=str(DEFAULT_RUNS_ROOT))

    p_cln = sub.add_parser("clean", help="安全清理 __pycache__、runs/_selftest 等中间产物")
    p_cln.add_argument("--root", default=str(HERE))
    p_cln.add_argument("--clean-xml", action="store_true",
                       help="同时清理 H4 生成的临时 MuJoCo 场景 XML（_e6d_v2_h4_*.xml）")

    p_priv = sub.add_parser("privacy-check", help="推送前密钥、手机号、邮箱与本机路径安全体检")
    p_priv.add_argument("--root", default=str(HERE))

    p_aud = sub.add_parser("audit", help="对指定实验执行 h5_audit + h5_replay + 遥测核验")
    p_aud.add_argument("run_id", help="运行目录名（runs/<run_id>）或完整路径")
    p_aud.add_argument("--runs-root", default=str(DEFAULT_RUNS_ROOT))

    args = ap.parse_args(argv)
    if args.cmd == "clean":
        res = clean_intermediates(args.root)
        if getattr(args, "clean_xml", False):
            res["temp_xmls"] = clean_h4_temp_xmls(args.root)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "privacy-check":
        res = privacy_check(args.root)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res.get("ok") else 1
    if args.cmd == "audit":
        cand = Path(args.run_id)
        if not cand.is_dir():
            cand = Path(args.runs_root) / args.run_id
        res = audit_run(cand)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res.get("ok") else 1
    if args.cmd in ("list", "rebuild-index", None):
        root = getattr(args, "runs_root", str(DEFAULT_RUNS_ROOT))
        res = update_experiments_index(root)
        brief = {
            "runs_root": res["runs_root"],
            "n_runs": res["n_runs"],
            "index_markdown": res["markdown"],
            "index_jsonl": res["jsonl"],
            "runs": [
                {
                    "run_id": r["run_id"],
                    "procedure": r["procedure"],
                    "outcome": r["outcome"],
                    "phase_final": r["phase_final"],
                    "api_attempts": r["usage"]["api_attempts"],
                    "total_tokens": r["usage"]["total_tokens"],
                    "reasoning_tokens": r["usage"]["reasoning_tokens"],
                    "cost_cny_offpeak": r["usage"]["cost_cny_offpeak"],
                    "cost_cny_peak": r["usage"]["cost_cny_peak"],
                    "disk_mb": r["disk_mb"],
                }
                for r in res["records"]
            ],
        }
        print(json.dumps(brief, ensure_ascii=False, indent=2))
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
