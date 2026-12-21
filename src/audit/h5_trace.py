# -*- coding: utf-8 -*-
"""R5 调用归档：在**发送边界**把每次模型调用完整落盘（文本/视觉共用）。

目录（相对单次运行目录）
    snapshots/<sid>.json                     决策时冻结的现场
    calls/<request_id>/<attempt_id>/...       一次发送的全部内容
    assets/sha256/<前两位>/<完整哈希>          实际输入的图片/附件
"""
import gzip
import hashlib
import json
import os
import shutil
from pathlib import Path

SCHEMA = "r5.trace/1"
# 线上字节格式版本：只有带这个标记的尝试才能"按字节对账"。
# 早期归档用的是 json.dumps 默认分隔符，与真实发送字节不同（审查第 8 条）。
WIRE = "r5.wire/1"


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def _wire(obj):
    """与发送端同一份序列化（分隔符固定），保证归档字节 == 线上字节。"""
    return json.dumps(obj, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def _atomic_write(path, data, binary=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    mode = "wb" if binary else "w"
    with open(tmp, mode) as fh:
        fh.write(data)
    os.replace(tmp, path)


class Trace(object):
    def __init__(self, run_dir, run_id, clock, backend="script", model=None):
        self.dir = Path(run_dir)
        self.run_id = run_id
        self.clock = clock
        self.backend = backend
        self.model = model
        self.calls = []          # 内存索引（写 manifest 用）
        self._n = {}
        (self.dir / "calls").mkdir(parents=True, exist_ok=True)
        (self.dir / "snapshots").mkdir(parents=True, exist_ok=True)
        self.assets = self.dir / "assets" / "sha256"
        self.assets.mkdir(parents=True, exist_ok=True)

    # ─────────── 资产 ─────────── #
    def put_asset(self, data, mime="image/png", meta=None):
        h = _sha(data)
        path = self.assets / h[:2] / h
        if not path.exists():
            _atomic_write(path, data, binary=True)
        return {"sha256": h, "path": "assets/sha256/%s/%s" % (h[:2], h),
                "bytes": len(data), "mime": mime, "meta": dict(meta or {})}

    # ─────────── 快照 ─────────── #
    def snapshot(self, snapshot, step_id=None):
        body = json.dumps(snapshot, ensure_ascii=False, sort_keys=True).encode("utf-8")
        sid = "snap-%s" % _sha(body)[:12]
        p = self.dir / "snapshots" / ("%s.json" % sid)
        if not p.exists():
            _atomic_write(p, body, binary=True)
        return sid

    # ─────────── 一次尝试 ─────────── #
    def begin(self, role, request_id, payload, snapshot=None, step_id=None,
              parent_request_id=None, tool_call_id=None, body=None, backend=None,
              model=None):
        """开一次尝试。

        `body` 给定时，**它就是发给供应商的最终请求体**，原样落 `request.body.gz`；
        审查第 6 条指出的问题正是这里：旧实现自己拼了一个含
        `role/backend/model/messages/snapshot_id` 的包装体，与客户端真正发出的
        对象不是同一个，模型名、消息顺序、图片引用都可能不一致。
        """
        self._n[request_id] = self._n.get(request_id, 0) + 1
        attempt_id = "a%02d" % self._n[request_id]
        adir = self.dir / "calls" / request_id / attempt_id
        adir.mkdir(parents=True, exist_ok=True)
        sid = self.snapshot(snapshot or {}, step_id) if snapshot is not None else None
        if body is not None:
            raw = _wire(body)
            payload_write = payload if payload is not None else body
            is_final = True
        else:
            raw = _wire({"role": role, "backend": backend or self.backend,
                         "model": model or self.model, "messages": payload,
                         "snapshot_id": sid})
            payload_write = payload
            is_final = False
        h = _sha(raw)
        _atomic_write(adir / "request.body.gz", gzip.compress(raw), binary=True)
        _atomic_write(adir / "input.json",
                      json.dumps(payload_write, ensure_ascii=False,
                                 indent=1).encode("utf-8"), binary=True)
        meta = {"schema": SCHEMA, "run_id": self.run_id, "role": role,
                "request_id": request_id, "attempt_id": attempt_id,
                "step_id": step_id, "parent_request_id": parent_request_id,
                "tool_call_id": tool_call_id, "snapshot_id": sid,
                "backend": backend or self.backend, "model": model or self.model,
                "sent_wall": round(self.clock.wall(), 4),
                "sent_sim": round(self.clock.sim, 4),
                "request_body_sha256": h, "request_bytes": len(raw),
                "is_final_body": is_final,
                "wire": WIRE if is_final else None,
                "status": "prepared"}
        _atomic_write(adir / "meta.json",
                      json.dumps(meta, ensure_ascii=False, indent=1).encode("utf-8"),
                      binary=True)
        rec = {"role": role, "request_id": request_id, "attempt_id": attempt_id,
               "dir": str(adir.relative_to(self.dir)), "meta": meta}
        self.calls.append(rec)
        return attempt_id, rec

    def finish(self, rec, result=None, error=None, visible_text=None,
               raw_response=None, transport=None):
        """收尾一次尝试。

        `raw_response` 是供应商原始回包正文（模型名、用量、response id 都在里面），
        `transport` 是 HTTP 状态与耗时。审查第 6 条要求它们进归档，
        否则事后无法判断"本地解析结果"是不是从这份回包里读出来的。
        """
        adir = self.dir / rec["dir"]
        res = {"result": result, "error": error, "visible_text": visible_text,
               "recv_wall": round(self.clock.wall(), 4),
               "recv_sim": round(self.clock.sim, 4)}
        if raw_response is not None:
            raw_b = raw_response if isinstance(raw_response, bytes)                 else json.dumps(raw_response, ensure_ascii=False,
                                sort_keys=True).encode("utf-8")
            _atomic_write(adir / "response.raw.gz", gzip.compress(raw_b), binary=True)
            res["raw_sha256"] = _sha(raw_b)
        if transport is not None:
            _atomic_write(adir / "transport.json",
                          json.dumps(transport, ensure_ascii=False,
                                     indent=1).encode("utf-8"), binary=True)
            res["transport"] = transport
        raw = json.dumps(res, ensure_ascii=False, sort_keys=True).encode("utf-8")
        _atomic_write(adir / "response.body.gz", gzip.compress(raw), binary=True)
        _atomic_write(adir / "result.json",
                      json.dumps(res, ensure_ascii=False, indent=1).encode("utf-8"),
                      binary=True)
        meta = dict(rec["meta"])
        meta.update({"status": "error" if error else "done",
                     "response_sha256": _sha(raw),
                     "recv_wall": res["recv_wall"]})
        _atomic_write(adir / "meta.json",
                      json.dumps(meta, ensure_ascii=False, indent=1).encode("utf-8"),
                      binary=True)
        rec["meta"] = meta
        return meta

    def abandon(self, rec, reason="RUN_ENDED"):
        """结束运行时仍未收到回包的尝试：留痕，不当作已完成。"""
        adir = self.dir / rec["dir"]
        meta = dict(rec["meta"])
        meta.update({"status": "unfinished_at_run_end", "reason": reason,
                     "recv_wall": round(self.clock.wall(), 4)})
        _atomic_write(adir / "meta.json",
                      json.dumps(meta, ensure_ascii=False, indent=1).encode("utf-8"),
                      binary=True)
        rec["meta"] = meta
        return meta

    # ─────────── 清单完整性 ─────────── #
    REQUIRED = ("config.json", "events.jsonl", "metrics.json")

    def check_required(self):
        """清单必须覆盖目录下全部产物，且必需文件确实存在。

        审查第 8 条：原实现先写清单、后写 decisions/state/metrics/truth，
        六份清单都漏了这五个文件；把最终决策文件清空，verify 仍然通过。
        现在清单在 run() 末尾封存，这里做一次自检并把缺口返回。
        """
        problems = []
        man_p = self.dir / "manifest.json"
        if not man_p.is_file():
            return ["manifest.json 尚未生成"]
        listed = {r["path"] for r in json.loads(
            man_p.read_text(encoding="utf-8")).get("files", [])}
        on_disk = {p.relative_to(self.dir).as_posix()
                   for p in self.dir.rglob("*") if p.is_file()}
        on_disk.discard("manifest.json")
        unlisted = sorted(on_disk - listed)
        if unlisted:
            problems.append("清单未列: " + ", ".join(unlisted[:8]))
        absent = [n for n in self.REQUIRED if n not in listed]
        if absent:
            problems.append("必需文件缺失: " + ", ".join(absent))
        ghost = sorted(listed - on_disk)
        if ghost:
            problems.append("清单有而磁盘无: " + ", ".join(ghost[:8]))
        return problems

    # ─────────── 清单 ─────────── #
    def manifest(self):
        rows = []
        for p in sorted(self.dir.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(self.dir).as_posix()     # 审查第 8 条：跨系统可校验
            if rel in ("manifest.json",):
                continue
            data = p.read_bytes()
            rows.append({"path": rel, "bytes": len(data), "sha256": _sha(data)})
        man = {"schema": SCHEMA, "run_id": self.run_id, "files": rows,
               "n_files": len(rows), "n_attempts": len(self.calls)}
        _atomic_write(self.dir / "manifest.json",
                      json.dumps(man, ensure_ascii=False, indent=1).encode("utf-8"),
                      binary=True)
        return man
