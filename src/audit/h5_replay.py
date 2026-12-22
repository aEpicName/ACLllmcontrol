# -*- coding: utf-8 -*-
"""R5 离线重放（干跑）：用归档把"当时该发出的请求"原样重建，不发送。

用途
----
组 B（模型 shadow）跑之前，先用它回答一个问题：**这批归档够不够让模型重跑一遍？**
逐条尝试重建请求体，输出将发出的 model / 消息数 / 字节数 / sha256，并交叉核对
``input.json`` 里的快照与 ``snapshots/<sid>.json`` 是否逐字节一致。

R5 审查后的严格化（2026-11-20）
------------------------------
第 7 条：原实现遇到缺图就 `continue`，汇总条件也不计入缺图，于是**六张图全缺**
仍然 `ok=true`、退出码 0。现在每一张引用都查 存在性 / 字节数 / sha256，
图像计数与 `n_images` 必须一致，任一必要项缺失即记 `problems` 并以非零码退出。

不做什么
--------
* 不联网、不发请求、不改任何归档文件（只读 + 可选写一份清单）。
* 不判断模型"答得对不对"——那要等真实回包。
* 旧形状（没有 system_prompt）会用当前 ``PROMPTS`` 补一条，并在
  ``system_source`` 里标 ``default``，不假装那是归档当时喂给模型的规则。
"""
import argparse
import base64
import gzip
import hashlib
import json
import re
import sys
from pathlib import Path

_H4_ROOT = Path(__file__).resolve().parents[2]
if str(_H4_ROOT) not in sys.path:
    sys.path.insert(0, str(_H4_ROOT))
from src._paths import bootstrap as _bootstrap_h4  # noqa: E402
_bootstrap_h4()

import h3_llm_client as C


def _load(p):
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def _vision_body(payload, run_dir, problems, model=None, body_gz=None):
    """按归档引用重建视觉请求体，逐张校验。返回 (body, extra)。"""
    import h4_vision_client as V
    system = payload.get("system_prompt") or V.SYSTEM
    images, kept = [], 0
    for im in payload.get("images") or []:
        rel = im.get("asset")
        tag = im.get("tag") or rel or "?"
        if not rel:
            problems.append("NO_ASSET_REF(%s)" % tag)
            continue
        ap = Path(run_dir) / rel
        if not ap.is_file():
            problems.append("MISSING_ASSET(%s)" % rel)
            continue
        data = ap.read_bytes()
        want = im.get("sha256")
        if want and _sha(data) != want:
            problems.append("ASSET_SHA_MISMATCH(%s)" % rel)
            continue
        size = im.get("bytes")
        if size is not None and int(size) != len(data):
            problems.append("ASSET_SIZE(%s: %d != %s)" % (rel, len(data), size))
            continue
        kept += 1
        images.append({"type": "image_url",
                       "image_url": {"url": "data:image/png;base64,"
                                            + base64.b64encode(data).decode("ascii")}})
    declared = payload.get("n_images")
    if declared is not None and int(declared) != kept:
        problems.append("IMAGE_COUNT(declared %s, rebuilt %d)" % (declared, kept))
    text = payload.get("user_text")
    if text is None and isinstance(body_gz, dict):
        try:                       # 旧归档没存 user_text，退回原始正文
            text = body_gz["messages"][1]["content"][0]["text"]
        except Exception:
            text = ""
    user = [{"type": "text", "text": text or ""}] + images
    # 模型名必须取**归档 body 里那个**，不能重新解析环境变量：
    # 视觉用 DEEPSEEK_VISION_MODEL、文本用 DEEPSEEK_MODEL，重解析一定对不上
    # （审查第 7 条实测就是这一处让重放"看起来通过但内容不同"）。
    body = {"model": model or C.resolve_model(None),
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "temperature": 0.0,
            "response_format": {"type": "json_object"}}
    if isinstance(body_gz, dict) and "max_tokens" in body_gz:
        body["max_tokens"] = body_gz["max_tokens"]
    if isinstance(body_gz, dict) and "thinking" in body_gz:
        body["thinking"] = body_gz["thinking"]
    return body, {"n_images": kept, "missing_assets": int(declared or 0) - kept}


def rebuild(run_dir, request_id, attempt_id):
    """重建一条尝试。返回 dict，`problems` 非空表示这次重放**不可信**。"""
    run = Path(run_dir)
    adir = run / "calls" / request_id / attempt_id
    if not adir.is_dir():
        return {"ok": False, "role": None,
                "problems": ["NO_ATTEMPT_DIR(%s)" % adir]}
    # ★ 半写坏的尝试目录（缺 input.json、正文解不开）要报成一条问题，
    #   不能让 open()/gzip 的异常把整个工具变成 traceback：
    #   "归档缺件"本身就是要被报告出来的结论。
    try:
        meta = _load(adir / "meta.json")
        payload = _load(adir / "input.json")
        body_gz = json.loads(gzip.decompress((adir / "request.body.gz").read_bytes()))
    except Exception as exc:
        return {"ok": False, "role": None, "request_id": request_id,
                "attempt_id": attempt_id,
                "problems": ["ATTEMPT_UNREADABLE(%s: %s)"
                             % (type(exc).__name__, exc)]}
    sid = meta.get("snapshot_id")
    role = meta.get("role")
    problems = []
    row = {"ok": True, "role": role, "request_id": request_id,
           "attempt_id": attempt_id, "status": meta.get("status"),
           "sent_wall": meta.get("sent_wall"), "snapshot_id": sid,
           "is_final_body": meta.get("is_final_body"),
           "archived_body_sha256": meta.get("request_body_sha256")}
    row["archived_body_keys"] = sorted(body_gz)
    archived_model = body_gz.get("model") if isinstance(body_gz, dict) else None
    row["archived_model"] = archived_model
    # ★ "归档里的原始正文与它自己的元数据是否相符"是**独立于重建**的一项检查：
    #   它回答"归档有没有被改动/截断"，重建回答"能不能按当前代码重造出同一份"。
    #   旧实现只报后者，于是归档自身完好的证据也被埋在同一个布尔里
    #   （复审第四轮 §归档实际能验证到哪一步）。
    try:
        row["stored_body_sha256"] = (_sha(C.canonical(body_gz))
                                     if isinstance(body_gz, dict) else None)
    except Exception:
        row["stored_body_sha256"] = None
    _want_sha = meta.get("request_body_sha256")
    row["archive_meta_sha_matches"] = (
        None if (not _want_sha or row["stored_body_sha256"] is None)
        else bool(row["stored_body_sha256"] == _want_sha))

    _is_multimodal = (role == "vision"
                      or (isinstance(payload, dict) and payload.get("n_images") is not None
                          and isinstance(payload.get("images"), list)))
    if _is_multimodal:
        body, extra = _vision_body(payload, run, problems,
                                   model=archived_model, body_gz=body_gz)
        row.update(extra)
        row["kind"] = "vision" if role == "vision" else "cockpit_multimodal"
        row["system_source"] = "archived" if payload.get("system_prompt") else "default"
        row["body_matches_archive"] = (
            _sha(C.canonical(body)) == meta.get("request_body_sha256")
            if meta.get("is_final_body") and meta.get("wire") else None)
    else:
        if isinstance(payload, dict) and "snapshot" in payload:
            snap, system = payload["snapshot"], payload.get("system_prompt")
            row["system_source"] = "archived" if system else "default"
        else:
            snap, system = payload, None
            row["system_source"] = "default"
        if not system:
            import h4_agents as A4
            system = A4.PROMPTS.get(role) or ""
        _mt = (body_gz.get("max_tokens")
               if isinstance(body_gz, dict) and "max_tokens" in body_gz
               else (None if isinstance(body_gz, dict) else C._UNSET))
        _thinking = (body_gz.get("thinking")
                     if isinstance(body_gz, dict) and "thinking" in body_gz else None)
        _tools = (body_gz.get("tools")
                  if isinstance(body_gz, dict) and "tools" in body_gz else None)
        _tc = (body_gz.get("tool_choice")
               if isinstance(body_gz, dict) and "tool_choice" in body_gz else None)
        _stream = bool(isinstance(body_gz, dict) and body_gz.get("stream"))
        _archived_msgs = (payload.get("messages")
                          if isinstance(payload, dict) and isinstance(payload.get("messages"), list)
                          else None)
        body = C.build_body(system, snap, model=archived_model, max_tokens=_mt,
                            thinking=_thinking, tools=_tools, tool_choice=_tc,
                            stream=_stream, messages=_archived_msgs)
        row["kind"] = "stream_session" if _archived_msgs is not None else "main"
        if meta.get("is_final_body") and meta.get("wire"):
            row["body_matches_archive"] = (_sha(C.canonical(body))
                                           == meta.get("request_body_sha256"))
    raw = C.canonical(body)
    row["rebuilt_bytes"] = len(raw)
    row["rebuilt_sha256"] = _sha(raw)
    if row.get("body_matches_archive") is False:
        # ★ "重建对不上"有两种原因，报告必须分开：
        #   · 系统提示词没归档（`system_source=default`）⇒ 用今天的规则重造历史请求，
        #     对不上是当然的，这叫**不可核验**；
        #   · 系统提示词来自归档却仍对不上 ⇒ 真正的**不一致**，说明重建逻辑错了。
        if int(row.get("missing_assets") or 0) > 0:
            # 视觉尝试：图没在包里，正文当然重造不出来。这既不是"重建逻辑错"，
            # 也不能算"通过"——它是**资产缺失导致的不可核验**。
            row["rebuild_status"] = "unverifiable_assets"
            problems.append("REBUILD_UNVERIFIABLE(assets_missing=%d)"
                            % int(row.get("missing_assets") or 0))
        elif row.get("system_source") == "default":
            row["rebuild_status"] = "unverifiable_system_prompt"
            problems.append("REBUILD_UNVERIFIABLE(system_prompt=default)")
        else:
            row["rebuild_status"] = "mismatch"
            problems.append("BODY_MISMATCH(rebuilt %s != archived %s)"
                            % (row["rebuilt_sha256"][:12],
                               str(meta.get("request_body_sha256"))[:12]))
    elif row.get("body_matches_archive") is True:
        row["rebuild_status"] = "match"
    else:
        row["rebuild_status"] = "not_attempted"
    if sid:
        snap_p = run / "snapshots" / ("%s.json" % sid)
        row["snapshot_file"] = snap_p.is_file()
        if not snap_p.is_file():
            problems.append("MISSING_SNAPSHOT(%s)" % sid)
        elif row["kind"] == "main":
            inner = json.loads(body["messages"][1]["content"])
            # 比内容不比字节：归档序列化格式变了不该让历史快照一律报不一致
            row["snapshot_match"] = (inner == json.loads(snap_p.read_bytes()))
            if not row["snapshot_match"]:
                problems.append("SNAPSHOT_MISMATCH(%s)" % sid)
        elif row["kind"] == "stream_session" and isinstance(payload, dict) and "snapshot" in payload:
            row["snapshot_match"] = (payload["snapshot"] == json.loads(snap_p.read_bytes()))
            if not row["snapshot_match"]:
                problems.append("SNAPSHOT_MISMATCH(%s)" % sid)
    elif row["kind"] == "main":
        problems.append("NO_SNAPSHOT_ID")
    row["problems"] = problems
    row["ok"] = not problems
    return row


def _ids(run):
    calls = run / "calls"
    out = []
    for rd in sorted(calls.glob("*")):
        if not rd.is_dir():
            continue
        for ad in sorted(rd.glob("a*")):
            if ad.is_dir():
                out.append((rd.name, ad.name))
    return out


def _manifest_decl(run):
    """清单对"这次运行有多少次调用尝试"的声明。返回 (n, how)。

    `how` 取值：no_manifest / unreadable / explicit_zero / n_attempts / files /
    regex / unknown。

    ★ 只有**显式零**才能推出"确实没有调用"。空对象 `{}`、被截断的 JSON、
      只有一堆无关字段的清单，都属于"读不出声明"——旧实现把这三类全都当成
      "清单明确声明零次调用"并返回 `ok=true`、退出码 0
      （复审第四轮 §9 用 `{}` 和截断 JSON 各复现一次）。
    """
    m = run / "manifest.json"
    if not m.exists():
        return None, "no_manifest"
    try:
        obj = json.loads(m.read_text(encoding="utf-8"))
    except Exception:
        return None, "unreadable"
    if not isinstance(obj, dict):
        return None, "unreadable"
    n = obj.get("n_attempts")
    if n is not None:
        try:
            return int(n), "n_attempts"
        except (TypeError, ValueError):
            return None, "unknown"
    if isinstance(obj.get("files"), list):
        pairs = set()
        for f in obj["files"]:
            mm = re.search(r"calls/([^/\"]+)/a(\d+)/", str(f))
            if mm:
                pairs.add((mm.group(1), mm.group(2)))
        if pairs:
            return len(pairs), "files"
        # 明确给了一张**空**的文件表 ⇒ 显式零次
        return 0, "explicit_zero"
    try:
        txt = m.read_text(encoding="utf-8")
    except Exception:
        return None, "unreadable"
    pairs = set(re.findall(r"calls/([^/\"]+)/a(\d+)/", txt))
    if pairs:
        return len(pairs), "regex"
    return None, "unknown"


def _declared_attempts(run):
    """兼容旧调用点：只返回次数，语义与 `_manifest_decl` 完全一致。

    旧名字曾在自测里被直接引用（selftest_review3 的"声明的尝试数被识别"），
    保留它是为了让那条断言继续验证**同一件事**，而不是把测试改成迁就新名字。
    """
    return _manifest_decl(run)[0]


def main(argv=None):
    ap = argparse.ArgumentParser(description="R5 离线重放（不发送）")
    ap.add_argument("--run", required=True, help="单次运行目录，如 runs/r5_a_recoverable")
    ap.add_argument("--request", default=None, help="只重放某个请求号")
    ap.add_argument("--attempt", default=None, help="配合 --request 指定尝试号")
    ap.add_argument("--out", default=None, help="把清单写成 JSON")
    ap.add_argument("--allow-api", action="store_true",
                    help="仅用于校验门控：置位后本工具也不会发送，只把 allow_api 记进清单")
    a = ap.parse_args(argv)
    run = Path(a.run)
    if not run.is_dir():
        print(json.dumps({"ok": False, "problems": ["NO_RUN_DIR(%s)" % run]},
                         ensure_ascii=False, indent=1))
        return 2
    ids = [(a.request, a.attempt or "a01")] if a.request else _ids(run)
    rows = []
    for rid, aid in ids:
        r1 = rebuild(run, rid, aid)
        if r1.get("role"):
            r2 = rebuild(run, rid, aid)
            r1["idempotent"] = (r1.get("rebuilt_sha256") == r2.get("rebuilt_sha256"))
            if not r1["idempotent"]:
                r1["problems"].append("NOT_IDEMPOTENT")
                r1["ok"] = False
        rows.append(r1)
    bad = [r for r in rows if not r.get("ok")]
    mismatch = [r["request_id"] for r in rows
                if r.get("snapshot_match") is False]
    # ★ 三件事分开报（复审第四轮 §归档实际能验证到哪一步）：
    #   ① 尝试覆盖率 —— 声明几次、实际找到几次；
    #   ② 归档自身正文哈希 —— 存下来的正文与元数据是否相符（与重建无关）；
    #   ③ 独立重建 —— 用当前代码能不能重造出同一份，以及不可核验的原因。
    _cov_found = len(rows)
    _declared, _how = _manifest_decl(run)
    _coverage = None
    _verdict = None
    _cov_problem = None
    if a.request is None:
        if _how == "no_manifest" and not rows:
            _cov_problem = "NO_MANIFEST_AND_NO_CALLS(无法确认覆盖度)"
        elif _how == "unreadable":
            _cov_problem = "MANIFEST_UNREADABLE(清单读不出来，无法确认覆盖度)"
        elif _how == "unknown":
            _cov_problem = ("MANIFEST_NO_ATTEMPT_DECLARATION(清单里没有可识别的"
                            "调用次数声明，无法确认覆盖度)")
        elif _declared == 0 and _cov_found:
            _cov_problem = ("CALLS_WITHOUT_DECLARATION(清单声明零次，磁盘上有 %d 次)"
                            % _cov_found)
        elif _declared == 0:
            _verdict = "NO_CALLS(清单显式声明零次调用)"
        elif _declared and _cov_found < _declared:
            _coverage = "%d/%d" % (_cov_found, _declared)
            _cov_problem = ("INCOMPLETE_CALLS(found %d, declared %d, missing %d)"
                            % (_cov_found, _declared, _declared - _cov_found))
        elif _declared:
            _coverage = "%d/%d" % (_cov_found, _declared)
            _verdict = "COVERAGE_OK"
    if _cov_problem:
        bad.append({"request_id": None, "attempt_id": None,
                    "problems": [_cov_problem]})
    _arch_known = [r for r in rows if r.get("archive_meta_sha_matches") is not None]
    _arch_ok = [r for r in _arch_known if r["archive_meta_sha_matches"]]
    _arch_bad = [r for r in _arch_known if not r["archive_meta_sha_matches"]]
    _rb = {}
    for r in rows:
        k = r.get("rebuild_status") or "not_attempted"
        _rb[k] = _rb.get(k, 0) + 1
    _n_asset_missing = 0
    for r in rows:
        _n_asset_missing += int(r.get("missing_assets") or 0)
    checks = {
        "coverage": {"found": _cov_found, "declared": _declared,
                     "declared_how": _how, "verdict": _verdict,
                     "problem": _cov_problem},
        "archive_body_sha": {"n_checked": len(_arch_known),
                             "n_match": len(_arch_ok), "n_mismatch": len(_arch_bad),
                             "mismatch_ids": [r["request_id"] for r in _arch_bad][:10]},
        "independent_rebuild": {"n_attempted": sum(1 for r in rows
                                                   if r.get("rebuild_status")
                                                   not in (None, "not_attempted")),
                                "by_status": _rb,
                                "n_system_prompt_default": sum(
                                    1 for r in rows
                                    if r.get("system_source") == "default")},
        "image_assets": {"n_missing_refs": _n_asset_missing},
    }
    out = {"ok": not bad, "run": run.name, "n_attempts": len(rows),
           "n_declared": _declared, "declared_how": _how,
           "coverage": _coverage, "verdict": _verdict,
           "archive_body_sha_match": "%d/%d" % (len(_arch_ok), len(_arch_known)),
           "rebuild_ok": _rb.get("match", 0),
           "rebuild_unverifiable": (_rb.get("unverifiable_system_prompt", 0)
                                    + _rb.get("unverifiable_assets", 0)),
           "rebuild_mismatch": _rb.get("mismatch", 0),
           "checks": checks,
           "n_main": sum(1 for r in rows if r.get("kind") == "main"),
           "n_vision": sum(1 for r in rows if r.get("kind") == "vision"),
           "n_with_problems": len(bad),
           "problems": [{"request_id": r.get("request_id"),
                         "attempt_id": r.get("attempt_id"),
                         "problems": r.get("problems")} for r in bad],
           "snapshot_mismatch": mismatch,
           "allow_api_flag": bool(a.allow_api),
           "note": "本工具只重建请求体，不发送；allow_api 仅为记录",
           "rows": rows}
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1),
                               encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("ok", "run", "n_attempts", "n_declared",
                                          "declared_how", "coverage", "verdict",
                                          "archive_body_sha_match", "rebuild_ok",
                                          "rebuild_unverifiable", "rebuild_mismatch",
                                          "checks", "n_main", "n_vision",
                                          "n_with_problems", "snapshot_mismatch",
                                          "problems")},
                     ensure_ascii=False, indent=1)[:4000])
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
