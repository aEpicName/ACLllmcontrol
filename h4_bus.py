# -*- coding: utf-8 -*-
"""R4 消息总线：按请求号冻结记录、按请求号交付、迟到/越权/串号一律拒收。

修 R3 的已知缺陷
----------------
R3 的 `LlmMain._result` 是**共享字段**：若 A 超时后 B 先发、A 才返回，A 的回复会被
当成 B 的答复交付。这里改成 `results[request_id]`，投递时按 request_id 匹配。

R5 审查补的四道校验（2026-11-20）
---------------------------------
审查报告第 3 条：原实现只看"有没有这个请求号"，于是
  · 截止 3.0 s 的请求在 3.1 s 投递、3.2 s 收取，仍返回动作；
  · 以复观角色投递、内含错误请求号的测试回包，被标成总控回复；
  · 外层请求号与角色覆盖回包字段，掩盖了串号。
现在 `post()` 依次核对 回包内请求号 → 发送角色 → 是否已应答 → 送达时刻，
四者任一不过即拒收并计数，不写入 `results`。
"""
import threading
import time


class Bus(object):
    def __init__(self, log, clock):
        self.log = log
        self.clock = clock
        self.pending = {}          # request_id -> record
        self.results = {}          # request_id -> reply
        self.inbox = []            # 未读告警（总控读）
        self.warns = {}            # 指纹 -> 工单（open 期）
        self.warns_by_id = {}      # warn_id -> 同一张工单
        self._lock = threading.Lock()
        self.n_mismatch = 0
        self.n_late = 0
        self.n_wrong_role = 0
        self.n_duplicate = 0
        self.n_warn = 0
        self.n_recur = 0           # 同类复发次数（不新开单）
        self.n_resolved = 0        # 已闭环单数
        self._seq = {}             # 每个角色单调递增，避免 rid 复用

    # ───────────── 请求 ───────────── #
    def submit(self, role, payload, now, deadline, meta=None):
        with self._lock:
            self._seq[role] = self._seq.get(role, 0) + 1
            n = self._seq[role]
        rid = "req-%s-%03d" % (role, n)
        rec = {"request_id": rid, "role": role, "payload": payload,
               "issued": float(now), "deadline": float(deadline),
               "meta": dict(meta or {}), "status": "inflight",
               "answered_at": None}
        with self._lock:
            self.pending[rid] = rec
        self.log.write("R4_REQUEST", source="bus", request_id=rid, role=role,
                       issued=round(rec["issued"], 4), deadline=round(rec["deadline"], 4),
                       evidence=rec["meta"].get("evidence"))
        return rid

    # ───────────── 回复 ───────────── #
    def post(self, request_id, reply, now, source=""):
        """投递回包。四道校验任一不过即拒收，返回 False。"""
        body = dict(reply or {})
        with self._lock:
            rec = self.pending.get(request_id)
            if rec is None:
                self.n_mismatch += 1
                self.log.write("R4_REPLY_ORPHAN", source=source or "unknown",
                               request_id=request_id,
                               reason="NO_SUCH_REQUEST")
                return False
            inner = body.get("request_id")
            if inner not in (None, "", request_id):
                self.n_mismatch += 1
                self.log.write("R4_REPLY_REJECTED", source=source or rec["role"],
                               request_id=request_id, role=rec["role"],
                               reason="MISMATCHED_REPLY(%s)" % inner)
                return False
            if source and source != rec["role"]:
                self.n_wrong_role += 1
                self.log.write("R4_REPLY_REJECTED", source=source,
                               request_id=request_id, role=rec["role"],
                               reason="WRONG_ROLE(expected %s)" % rec["role"])
                return False
            if rec["status"] == "answered":
                self.n_duplicate += 1
                self.log.write("R4_REPLY_REJECTED", source=source or rec["role"],
                               request_id=request_id, role=rec["role"],
                               reason="DUPLICATE_REPLY")
                return False
            if float(now) > rec["deadline"]:
                self.n_late += 1
                rec["status"] = "late"
                self.log.write("R4_REPLY_REJECTED", source=source or rec["role"],
                               request_id=request_id, role=rec["role"],
                               reason="LATE_REPLY(%.3fs > deadline %.3fs)"
                                      % (float(now), rec["deadline"]))
                return False
            rec["status"] = "answered"
            rec["answered_at"] = float(now)
            self.results[request_id] = dict(body, _answered=float(now))
        self.log.write("R4_REPLY", source=source or rec["role"], request_id=request_id,
                       role=rec["role"],
                       action=(body.get("action") or body.get("level")
                               or body.get("status")),
                       latency_s=round(float(now) - rec["issued"], 3))
        return True

    def collect(self, request_id, now):
        """按 request_id 取结果；过期或未到都返回 None（不猜、不串号）。"""
        with self._lock:
            rec = self.pending.get(request_id)
            if rec is None:
                return None
            if request_id not in self.results:
                if now > rec["deadline"]:
                    rec["status"] = "timeout"
                    self.pending.pop(request_id, None)
                    self.log.write("R4_TIMEOUT", source="bus", request_id=request_id,
                                   role=rec["role"],
                                   waited_s=round(float(now) - rec["issued"], 3))
                    return {"request_id": request_id, "role": rec["role"],
                            "error": "TIMEOUT"}
                return None
            reply = self.results.pop(request_id)
            self.pending.pop(request_id, None)
        # 角色以登记为准；投递方写的角色不覆盖它（post 已核对过一致）
        reply["role"] = rec["role"]
        reply["request_id"] = request_id
        reply["latency_s"] = round(float(now) - rec["issued"], 3)
        return reply

    # ───────────── 告警：有生命周期的工单，不是一次性消息 ───────────── #
    # 改造前只有"入箱—读走"两步，读走即消失。于是同一个问题每轮重新开一张单：
    # 总控看到的是"永远有未闭环告警"，最后只能转人工
    # （实测 llm4：fixed_c 取景每轮一条新 warn，n=2 之后模型直接 REVIEW）。
    # 现在三件事：
    #   · 按**指纹**归并——同因复发只加计数、不换单号；
    #   · 关闭由**本地判据**决定（条件不再成立 / 后续复核转正常 / 长期无复发），
    #     不接受"我处理完了"这种口头声称；
    #   · 带 severity：blocking 才挡路（证据不可用），advisory 只记账。
    def _fp(self, source, payload):
        k = str((payload or {}).get("kind") or "")
        f = (payload or {}).get("focus") or {}
        return "%s|%s|%s|%s" % (source, k,
                                f.get("camera") or f.get("primary_view") or "",
                                f.get("marker") or "")

    def warn(self, payload, now, source="vision", fingerprint=None,
             severity="advisory", affects=None):
        payload = dict(payload or {})
        fp = fingerprint or self._fp(source, payload)
        with self._lock:
            rec = self.warns.get(fp)
            reuse = rec is not None
            if rec is None:
                self.n_warn += 1
                rec = {"warn_id": "warn-%03d" % self.n_warn, "fp": fp,
                       "source": source, "kind": str(payload.get("kind") or ""),
                       "t": float(now), "last_seen": float(now), "n": 1,
                       "severity": str(severity or "advisory"),
                       "affects": list(affects or []), "payload": payload,
                       "state": "open"}
                self.warns[fp] = rec
                self.warns_by_id[rec["warn_id"]] = rec
            else:
                rec["n"] += 1
                rec["last_seen"] = float(now)
                rec["payload"] = payload
                self.n_recur += 1
            item = {"warn_id": rec["warn_id"], "kind": "WARN", "t": rec["t"],
                    "source": source, "payload": payload, "n": rec["n"],
                    "age_s": round(float(now) - rec["t"], 3),
                    "severity": rec["severity"], "affects": list(rec["affects"]),
                    "recurrence": reuse}
            self.inbox.append(item)
        self.log.write("R4_WARN_RECUR" if reuse else "R4_WARN", source=source,
                       t=round(float(now), 4), warn_id=rec["warn_id"], n=rec["n"],
                       severity=rec["severity"], affects=rec["affects"],
                       focus=payload.get("focus"),
                       evidence=payload.get("evidence_ids"),
                       reason=str(payload.get("reason") or "")[:100])
        return rec

    def resolve(self, warn_id, now, reason, evidence=None):
        """按单号销账。返回是否真的关掉了一张开着的单。"""
        with self._lock:
            rec = self.warns_by_id.get(warn_id)
            if rec is None or rec.get("state") != "open":
                return False
            rec["state"] = "resolved"
            rec["resolved_wall"] = float(now)
            rec["resolve_reason"] = str(reason)
            self.warns.pop(rec.get("fp"), None)
            self.n_resolved += 1
            info = {"warn_id": warn_id, "kind": rec.get("kind"),
                    "warn_source": rec.get("source"), "n": rec.get("n"),
                    "age_s": round(max(0.0, float(now) - rec["t"]), 3)}
        self.log.write("R4_WARN_RESOLVED", source="local", reason=reason,
                       at_wall=round(float(now), 4), evidence=evidence, **info)
        return True

    def resolve_where(self, predicate, now, reason, evidence=None):
        """按条件批量销账，返回关掉几张。"""
        with self._lock:
            ids = [r["warn_id"] for r in self.warns.values()
                   if r.get("state") == "open" and predicate(r)]
        n = 0
        for wid in ids:
            if self.resolve(wid, now, reason, evidence=evidence):
                n += 1
        return n

    def lapse_stale(self, now, ttl_s):
        """长期无复发即销账。给"问题确实不在了，但没人再来一次复核"兜底。"""
        with self._lock:
            ids = [r["warn_id"] for r in self.warns.values()
                   if r.get("state") == "open"
                   and (float(now) - float(r.get("last_seen") or r["t"])) > float(ttl_s)]
        n = 0
        for wid in ids:
            if self.resolve(wid, now, "NO_RECURRENCE(%.0fs)" % float(ttl_s)):
                n += 1
        return n

    def open_warns(self):
        """给快照看的未结单摘要（含年龄与复发次数，模型据此判断是新问题还是老问题）。"""
        with self._lock:
            out = []
            for r in self.warns.values():
                if r.get("state") != "open":
                    continue
                out.append({"warn_id": r["warn_id"], "kind": r.get("kind"),
                            "source": r.get("source"), "n": r.get("n"),
                            "severity": r.get("severity"),
                            "affects": list(r.get("affects") or []),
                            "age_s": round(max(0.0, float(self.clock.wall()) - r["t"]), 3),
                            "reason": str((r.get("payload") or {}).get("reason") or "")[:120]})
        return out

    def take_warnings(self, now):
        """读出并清空收件箱。返回的每条都带 warn_id，供决策记录逐条销账。"""
        with self._lock:
            out = list(self.inbox)
            self.inbox = []
        for w in out:
            self.log.write("R4_WARN_READ", source="orchestrator", t=round(float(now), 4),
                           warn_id=w.get("warn_id"), warn_t=round(w["t"], 4),
                           recurrence=bool(w.get("recurrence")),
                           evidence=w["payload"].get("evidence_ids"))
        return out

    def stats(self):
        return {"n_mismatch": self.n_mismatch, "n_late": self.n_late,
                "n_wrong_role": self.n_wrong_role, "n_duplicate": self.n_duplicate,
                "pending": len(self.pending), "inbox": len(self.inbox),
                "n_warn": self.n_warn, "n_recur": self.n_recur,
                "n_resolved": self.n_resolved, "n_open": len(self.warns)}
