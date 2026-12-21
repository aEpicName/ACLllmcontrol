# -*- coding: utf-8 -*-
"""R5 审计：校验归档、展开一次输入、重建跨运行索引。"""
import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

_H4_ROOT = Path(__file__).resolve().parents[2]
if str(_H4_ROOT) not in sys.path:
    sys.path.insert(0, str(_H4_ROOT))
from src._paths import bootstrap as _bootstrap_h4  # noqa: E402
_bootstrap_h4()


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def _load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


REQUIRED = ("config.json", "events.jsonl", "metrics.json")


def _norm(rel):
    """清单里的相对路径统一成 POSIX。

    审查第 8 条：旧清单用 Windows 分隔符存路径，在别的系统上原样校验会全部失败。
    这里把两侧都规范化，旧清单也能验。
    """
    return str(rel).replace("\\", "/")


def verify(run_dir, against_frozen=None):
    run = Path(run_dir)
    problems, checked = [], 0
    man_p = run / "manifest.json"
    if not man_p.exists():
        return {"ok": False, "problems": ["manifest.json 缺失"], "files": 0,
                "attempts": 0}
    man = _load(man_p)
    listed = set()
    for row in man["files"]:
        rel = _norm(row["path"])
        listed.add(rel)
        p = run / rel
        if not p.exists():
            problems.append("缺失文件 %s" % rel)
            continue
        data = p.read_bytes()
        checked += 1
        if _sha(data) != row["sha256"]:
            problems.append("哈希不符 %s" % rel)
    # 请求体与 meta 对账
    for meta_p in sorted((run / "calls").glob("*/*/meta.json")):
        meta = _load(meta_p)
        body_p = meta_p.parent / "request.body.gz"
        if not body_p.exists():
            problems.append("缺 request.body.gz：%s" % meta_p.parent)
            continue
        raw = gzip.decompress(body_p.read_bytes())
        if _sha(raw) != meta.get("request_body_sha256"):
            problems.append("请求体哈希不符：%s" % meta_p.parent)
        try:
            json.loads(raw)
        except Exception:
            problems.append("请求体不是合法 JSON：%s" % meta_p.parent)
        if meta.get("status") == "prepared":
            problems.append("尝试未收尾：%s" % meta_p.parent)
    # 清单覆盖性：磁盘上有、清单里没有 ⇒ 封存之后又被写过（审查第 8 条）
    on_disk = {p.relative_to(run).as_posix() for p in run.rglob("*") if p.is_file()}
    on_disk.discard("manifest.json")
    unlisted = sorted(on_disk - listed)
    if unlisted:
        problems.append("清单未列 %d 个文件（如 %s）"
                        % (len(unlisted), unlisted[0]))
    absent = [n for n in REQUIRED if n not in listed and (run / n).exists()]
    if absent:
        problems.append("必需文件未进清单: " + ", ".join(absent))
    if against_frozen:
        fz = _load(against_frozen).get("runs", {}).get(run.name)
        if fz and fz.get("manifest_sha256") and fz["manifest_sha256"] != _sha(
                man_p.read_bytes()):
            problems.append("manifest 与冻结记录不符（归档被改写过）")
    return {"ok": not problems, "problems": problems, "files": checked,
            "unlisted": unlisted,
            "attempts": len(list((run / "calls").glob("*/*/meta.json")))}


def show_input(run_dir, request_id, attempt_id, full=False):
    run = Path(run_dir)
    adir = run / "calls" / request_id / attempt_id
    if not adir.exists():
        return {"ok": False, "error": "没有这次尝试：%s" % adir}
    meta = _load(adir / "meta.json")
    body = json.loads(gzip.decompress((adir / "request.body.gz").read_bytes()))
    payload = _load(adir / "input.json")
    sid = meta.get("snapshot_id")
    # payload 对主控/专员是快照对象，对视觉监督是带图引用的请求体；
    # 报"n_messages"会把字典键数当成消息数，这里如实给形状。
    if isinstance(payload, list):
        shape = {"kind": "list", "n": len(payload)}
    elif isinstance(payload, dict):
        shape = {"kind": "object", "n": len(payload)}
    else:
        shape = {"kind": type(payload).__name__, "n": 0}
    # 审查记录缺口 3：原来只给前 1200 字符预览，看不到原始回包。
    # --full 时给完整输入、完整请求体与完整回包。
    out = {"ok": True, "meta": meta, "body_keys": sorted(body),
           "payload_shape": shape,
           "payload_preview": payload if full else
           json.dumps(payload, ensure_ascii=False)[:1200],
           "request_body": body if full else None,
           "snapshot": None if not sid else
           json.loads((run / "snapshots" / ("%s.json" % sid)).read_text(encoding="utf-8"))}
    if isinstance(payload, dict) and payload.get("images") is not None:
        out["n_images"] = payload.get("n_images")
        out["images"] = payload.get("images")
    res_p = adir / "result.json"
    if res_p.is_file():
        res = _load(res_p)
        out["result"] = res if full else {
            k: res.get(k) for k in ("result", "error", "recv_wall", "transport")}
        raw_p = adir / "response.raw.gz"
        if raw_p.is_file():
            out["response_raw"] = gzip.decompress(raw_p.read_bytes()).decode(
                "utf-8", "replace")[:8000 if not full else None] or None
    return out


def _archive_ok(run_dir, against_frozen=None):
    """索引时顺手校验归档，并把结论写成 runs.csv 的一列。

    之前 `--against-frozen` 只是 verify 的一个开关，从没进过流程；
    现在每次建索引都会跑一遍，坏掉的归档不会静悄悄混在表里。
    """
    try:
        r = verify(run_dir, against_frozen=against_frozen)
        return "ok" if r.get("ok") else "FAIL:%d" % len(r.get("problems") or [])
    except Exception as exc:
        return "ERROR:%s" % type(exc).__name__


def _run_kind(run_dir, met, cfg, state):
    """给每条记录标类型：实验 / 自测 / 不完整。

    ★ 只按"目录里有文件"判定，会把只有 `events.jsonl` 的 `_selftest` 也当成一次
      实验：它没有 `RUN_START`/`RUN_END`，却照样出现在 runs.csv 里，
      统计"跑了多少次实验"时就多算了（复审第四轮 §10）。
      判定只看**可观测的事实**，不看目录名里有没有 test 字样。
    """
    has_metrics = bool(met)
    has_state = bool(state)
    has_start = has_end = False
    ev_p = run_dir / "events.jsonl"
    if ev_p.exists():
        try:
            with ev_p.open(encoding="utf-8") as fh:
                for line in fh:
                    if "RUN_START" in line:
                        has_start = True
                    if "RUN_END" in line:
                        has_end = True
                    if has_start and has_end:
                        break
        except Exception:
            pass
    if has_start and has_end and (has_metrics or has_state):
        return "run"
    if has_metrics or has_state:
        return "incomplete"          # 有终态产物但事件流不完整
    if not has_start and not has_end:
        return "selftest"            # 只有事件流片段：单元自测的落盘
    return "incomplete"


def _run_dirs(root):
    """按运行元数据发现运行目录，不靠文件名前缀。

    旧实现两处写死 `glob("r5_*")`，于是 api3 / tun12 / sv3 这些运行全被过滤掉：
    包里 26 个运行，索引报 `runs=0`（审查 P2-10）。
    """
    out = []
    for d in sorted(Path(root).iterdir()):
        if not d.is_dir():
            continue
        if any((d / n).exists() for n in ("run.json", "metrics.json",
                                          "config.json", "events.jsonl")):
            out.append(d)
    return out


def index(runs_root, out_dir, against_frozen=None):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    runs, attempts = [], []
    for run_dir in _run_dirs(runs_root):
        cfg_p, met_p, state_p = (run_dir / "config.json", run_dir / "metrics.json",
                                 run_dir / "run.json")
        cfg = _load(cfg_p) if cfg_p.exists() else {}
        met = _load(met_p) if met_p.exists() else {}
        st = _load(state_p) if state_p.exists() else {}
        runs.append({"run_id": run_dir.name,
                     # ★ 类型：run / selftest / incomplete。实验统计要按类型筛，
                     #   否则"这次项目跑了多少次实验"会被自测落盘污染（复审第四轮 §10）。
                     "kind": _run_kind(run_dir, met, cfg, st),
                     "task": cfg.get("task"), "scenario": cfg.get("scenario"),
                     "backend": met.get("backend"), "model": cfg.get("model"),
                     "supervisor_mode": met.get("supervisor_mode"),
                     "outcome": met.get("outcome"), "decisions": met.get("decisions"),
                     "archive_ok": _archive_ok(run_dir, against_frozen),
                     "vision_warn": met.get("vision_warn"),
                     "stop_latched": met.get("stop_latched"),
                     "started_utc": st.get("started_utc"),
                     "wall_s": met.get("wall_s")})
        for meta_p in sorted((run_dir / "calls").glob("*/*/meta.json")):
            m = _load(meta_p)
            attempts.append({"run_id": run_dir.name, "role": m.get("role"),
                             "request_id": m.get("request_id"),
                             "attempt_id": m.get("attempt_id"),
                             "backend": m.get("backend"), "model": m.get("model"),
                             "status": m.get("status"),
                             "sent_wall": m.get("sent_wall"),
                             "recv_wall": m.get("recv_wall"),
                             "snapshot_id": m.get("snapshot_id"),
                             "request_body_sha256": m.get("request_body_sha256")})
    dec, ev = [], []
    for run_dir in _run_dirs(runs_root):
        p = run_dir / "decisions.jsonl"
        # 证据展开需要批次的采集时刻与有效性（审查记录缺口 3）
        batch_by_id = {}
        bp = run_dir / "batches.jsonl"
        if bp.exists():
            for line in bp.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    b = json.loads(line)
                    batch_by_id[b.get("batch_id")] = b
        if not p.exists():
            continue
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            d = json.loads(line)
            sh = d.get("shadow") or {}
            dec.append({"run_id": run_dir.name, "seq": i, "t": d.get("t"),
                        "action": d.get("action"),
                        "request_id": d.get("request_id"),
                        "attempt_id": d.get("attempt_id"),
                        "applied_from": d.get("applied_from"),
                        "reg_version": d.get("reg_version"),
                        "warnings_read": d.get("warnings_read"),
                        "warnings_consumed": d.get("warnings_consumed"),
                        "warn_ids": ";".join(d.get("warn_ids") or []),
                        "shadow_action": sh.get("action"),
                        "evidence_ids": ";".join(d.get("evidence_ids") or []),
                        "reason": (d.get("reason") or "")[:120]})
            for eid in d.get("evidence_ids") or []:
                b = batch_by_id.get(eid) or {}
                ev.append({"run_id": run_dir.name, "decision_seq": i,
                           "t": d.get("t"), "action": d.get("action"),
                           "request_id": d.get("request_id"),
                           "attempt_id": d.get("attempt_id"),
                           "evidence_id": eid,
                           "capture_wall": b.get("capture_wall"),
                           "age_s": b.get("age_s"),
                           "valid": b.get("valid"), "n_markers": b.get("n_markers"),
                           "rms_px": b.get("rms_px"),
                           "reg_version": b.get("reg_version"),
                           "cams_seen": ";".join(b.get("cams_seen") or [])})
    for name, rows in (("runs.csv", runs), ("attempts.csv", attempts),
                       ("decisions.csv", dec), ("evidence.csv", ev)):
        cols = list(rows[0].keys()) if rows else []
        p = out / name
        with p.open("w", encoding="utf-8") as fh:
            fh.write(",".join(cols) + "\n")
            for r in rows:
                fh.write(",".join('"%s"' % str(r.get(c, "")).replace('"', "'")
                                  for c in cols) + "\n")
    _by_kind = {}
    for r in runs:
        _by_kind[r.get("kind") or "?"] = _by_kind.get(r.get("kind") or "?", 0) + 1
    dict_p = out / "data_dictionary.md"
    if dict_p.exists():
        # 手写字段说明不能被自动生成覆盖（之前每次 index 都会冲掉追加内容）
        return {"runs": len(runs), "by_kind": _by_kind,
                "n_run": _by_kind.get("run", 0),
                "attempts": len(attempts), "decisions": len(dec),
                "evidence": len(ev), "out": str(out), "dictionary": "kept"}
    dict_p.write_text(
        "# R5 索引字段\n\n"
        "| 文件 | 粒度 | 主键 |\n|---|---|---|\n"
        "| runs.csv | 每次实验一行 | run_id |\n"
        "| attempts.csv | 每次模型尝试一行 | run_id + request_id + attempt_id |\n"
        "| decisions.csv | 每次提案/本地处置一行 | run_id + seq |\n"
        "| evidence.csv | 每条证据引用一行（本轮由 decisions.evidence 展开） | run_id + request_id |\n\n"
        "`runs.csv.kind` 取值：`run`（有 RUN_START 与 RUN_END，且落下了终态产物）、"
        "`selftest`（只有事件流片段，无起止事件）、`incomplete`（有终态产物但没有完整事件流）。"
        "统计实验次数请按 `kind=run` 筛选。\n\n"
        "空值表示该字段未采集（例如规则组无 token/成本）。\n", encoding="utf-8")
    return {"runs": len(runs), "by_kind": _by_kind,
            "n_run": _by_kind.get("run", 0),
            "attempts": len(attempts), "decisions": len(dec),
            "evidence": len(ev), "out": str(out)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verify"); v.add_argument("run")
    v.add_argument("--against-frozen", default=None,
                   help="对照 runs/_frozen.json 检查归档是否被改写过")
    s = sub.add_parser("show-input"); s.add_argument("run")
    s.add_argument("--request", required=True); s.add_argument("--attempt", default="a01")
    s.add_argument("--full", action="store_true", help="输出完整输入与原始回包")
    i = sub.add_parser("index"); i.add_argument("--runs-root", default="runs")
    i.add_argument("--against-frozen", default=None,
                   help="对照 runs/_frozen.json 检查归档是否被改写过")
    i.add_argument("--out", default="analysis/r5")
    a = ap.parse_args()
    if a.cmd == "verify":
        r = verify(a.run, against_frozen=a.against_frozen)
        print(json.dumps(r, ensure_ascii=False, indent=1))
        sys.exit(0 if r["ok"] else 1)
    if a.cmd == "show-input":
        print(json.dumps(show_input(a.run, a.request, a.attempt, full=a.full),
                         ensure_ascii=False, indent=1))
    else:
        print(json.dumps(index(a.runs_root, a.out, against_frozen=a.against_frozen),
                         ensure_ascii=False, indent=1))
