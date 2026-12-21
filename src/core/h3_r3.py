# -*- coding: utf-8 -*-
"""R3 任务级主控控制器：快照 → 请求 → 答复校验 → 动作执行 → 观测反馈。

与 R2 的差别
------------
* 每次决策都由**发出请求时冻结的快照**驱动（不再用返回时的新状态算决策）。
* 动作集合是任务级的（ALIGN/HOLD/REOBSERVE/DONE/REVIEW），几何与执行仍由代码负责。
* `REOBSERVE` 会产生一次"请求之后"的新观测，并把结果带进下一次决策。
* 授权前逐项核对：请求编号、任务、计划版本、配准版本、撤销代号、期限、锁定状态。
"""
import json

import h3_main as M


class R3Controller(object):
    def __init__(self, rt):
        self.rt = rt
        self.task = rt.task
        self.backend = M.make_backend(rt, rt.cfg.main.mode,
                                      allow_api=getattr(rt.cfg, "allow_api", False),
                                      model=getattr(rt.cfg, "model", None),
                                      delay_s=getattr(rt, "main_delay_s", 0.0))
        self.record = None
        self.decisions = []
        self.outcome = None
        self.last_action = None
        self.n_submit = 0
        self.next_request_at = 0.0
        self.last_decision_at = 0.0
        self.n_reject = 0
        self.rejects = []

    # ───────────── 快照 / 请求 ───────────── #
    def snapshot(self):
        return M.build_snapshot(self.rt)

    def submit(self, now):
        if self.record is not None and not self.record.get("done"):
            return None
        self.rt.refresh_band(now)
        snap = self.snapshot()
        self.n_submit += 1
        rec = {
            "request_id": None, "issued": now,
            "deadline": now + float(getattr(self.rt.cfg, "main_timeout_s", 8.0)),
            "task_id": self.task["task_id"],
            "plan_version": "p1",
            "reg_version": self.rt.auth.reg_version,
            "rev_epoch": self.rt.auth.rev_epoch,
            "batch_ids": [b["batch_id"] for b in snap["batches"]],
            "snapshot": snap, "done": False, "expired": False,
        }
        rid = self.backend.submit(snap, now, rec["deadline"])
        rec["request_id"] = rid
        self.record = rec
        self.rt.log.write("R3_REQUEST", phase=self.rt.auth.phase, source="main",
                          request_id=rid, task=self.task["task_id"],
                          backend=self.backend.name,
                          batch_ids=rec["batch_ids"],
                          deadline_s=round(rec["deadline"], 3))
        return rid

    # ───────────── 每 tick ───────────── #
    def tick(self, now):
        if self.outcome is not None:
            return
        self.rt.refresh_band(now)
        # ① 请求超时
        rec = self.record
        if rec is not None and not rec.get("done") and now > rec["deadline"]:
            rec["expired"] = True
            self._reject(rec, "REQUEST_TIMEOUT", now)
            self._hold(now, "主控请求超时，转保持")
            self.record = None
            return
        # ② 收答复
        reply = self.backend.collect(now)
        if reply is not None:
            self._on_reply(reply, now)
            return
        # ③ 没有在途请求：先执行对齐，再决定是否要新决策
        if self.record is None:
            self.rt.refresh_band(now)
            need_decision = True
            if self.rt.auth.grant is not None and not self.rt.in_band(now):
                # 未到位且有授权：连续执行短段（一次 tick 最多 8 段）
                for _ in range(8):
                    self._align_step(now)
                    self.rt.refresh_band(now)
                    if self.rt.in_band(now):
                        break
                # 已连续对齐超过 2 s 仍未到位 → 允许请求新决策（防止卡死）
                need_decision = (now - (self.last_decision_at or 0.0)) > 2.0
            if need_decision and now >= self.next_request_at:
                self.submit(now)
            return
        # ④ 已有运动授权：继续执行对齐短段
        if self.rt.auth.grant is not None and self.rt.auth.grant.phase in ("APPROACH", "ALIGN"):
            self._align_step(now)

    # ───────────── 答复处理 ───────────── #
    def _on_reply(self, reply, now):
        rec = self.record
        if rec is None:
            self._reject(None, "UNSOLICITED_REPLY", now, reply)
            return
        rec["done"] = True
        probe = dict(rec)
        probe.update({"reg_version_now": self.rt.auth.reg_version,
                      "rev_epoch_now": self.rt.auth.rev_epoch,
                      "expired": bool(rec.get("expired")) or now > rec["deadline"]})
        ok, why = M.validate_reply(reply, probe, self.task, tuple(self.rt.cfg.gate.cams))
        if not ok:
            self._reject(rec, why, now, reply)
            if why.startswith("BACKEND_ERROR:LLM_BACKEND_NOT_EXERCISED"):
                self.outcome = "llm_unavailable"
                self.rt.log.write("R3_LLM_UNAVAILABLE", phase=self.rt.auth.phase,
                                  source="runtime",
                                  reason="本轮未启用真实模型调用（--allow-api 未开）")
                return
            self._hold(now, "答复被拒：%s" % why)
            self.record = None
            return
        action = str(reply.get("action") or "").upper()
        self.last_action = {"action": action, "request_id": rec["request_id"],
                            "at_s": round(now, 4), "reason": str(reply.get("reason") or "")[:120]}
        self.rt.last_action = self.last_action
        self.rt.log.write("R3_DECISION", phase=self.rt.auth.phase, source="main",
                          request_id=rec["request_id"], action=action,
                          backend=self.backend.name,
                          evidence_ids=reply.get("evidence_ids"),
                          focus=reply.get("focus"),
                          reason=str(reply.get("reason") or "")[:120],
                          latency_s=reply.get("latency_s"),
                          evidence_ok=None, batch_ids=rec["batch_ids"])
        snap = rec.get("snapshot") or {}
        last = (snap.get("batches") or [{}])[-1]
        ev_ok = bool(last.get("valid"))
        task_needs_recheck = (self.task["require_recheck"]
                              and not snap.get("recheck", {}).get("done"))
        unnecessary = (action in ("HOLD", "REOBSERVE") and not task_needs_recheck
                       and bool(snap.get("aligned"))
                       and (snap.get("hold_s") or 0) >= self.rt.cfg.limits.hold_s
                       and ev_ok)
        self.decisions.append({"t": round(now, 4), "action": action,
                               "request_id": rec["request_id"],
                               "evidence_ids": reply.get("evidence_ids"),
                               "latency_s": reply.get("latency_s"),
                               "evidence_ok": ev_ok, "unnecessary": unnecessary,
                               "snapshot": snap})
        self.next_request_at = now + 0.4
        self.last_decision_at = now
        self._apply(action, reply, now)
        if action != "HOLD":
            self.record = None
        else:
            self.record = None

    def _reject(self, rec, why, now, reply=None):
        self.n_reject += 1
        self.rejects.append(why)
        self.rt.log.write("R3_REPLY_REJECTED", phase=self.rt.auth.phase, source="runtime",
                          request_id=None if rec is None else rec.get("request_id"),
                          reason=why,
                          action=None if not reply else reply.get("action"))

    # ───────────── 动作 ───────────── #
    def _apply(self, action, reply, now):
        if action == "ALIGN":
            self._grant_align(now)
        elif action == "HOLD":
            self._hold(now, "主控要求保持")
        elif action == "REOBSERVE":
            self._hold(now, "主控请求复观")
            self.rt.recheck.update({"pending": True, "done": False,
                                    "request_id": reply.get("request_id"),
                                    "after_wall": now, "batch_ids": [],
                                    "focus": reply.get("focus")})
            self.rt.log.write("R3_RECHECK_REQUESTED", phase=self.rt.auth.phase,
                              source="main",
                              request_id=reply.get("request_id"),
                              focus=reply.get("focus"),
                              after_wall=round(now, 4))
        elif action == "DONE":
            ok, why = self.verify_done(now)
            if ok:
                self.outcome = "done"
                self.rt.auth.set_phase("DONE") if hasattr(self.rt.auth, "set_phase") else None
                self.rt.auth.phase = "DONE"
                self.rt.log.write("R3_TASK_DONE", phase="DONE", source="runtime",
                                  reason=why, hold_s=round(self.rt.hold_s, 3))
            else:
                self.rt.log.write("R3_DONE_DENIED", phase=self.rt.auth.phase,
                                  source="runtime", reason=why)
                self._hold(now, "完成条件不足：%s" % why)
        elif action == "REVIEW":
            self._hold(now, "主控转人工复核")
            self.outcome = "review"
            self.rt.auth.phase = "LOCKED"
            self.rt.log.write("R3_REVIEW", phase="LOCKED", source="runtime",
                              request_id=reply.get("request_id"),
                              reason=str(reply.get("reason") or "")[:120])

    def _grant_align(self, now):
        pose = self.rt.pose
        res = self.rt.auth.new_decision({"intent_id": "r3-align-%d" % self.n_submit,
                                         "phase": "ALIGN"}, now, pose,
                                        self.rt.last_capture_wall)
        if not res.get("ok"):
            self.rt.log.write("R3_ALIGN_DENIED", phase=self.rt.auth.phase,
                              source="authority", reason=res.get("reason"))

    def _hold(self, now, why):
        if self.rt.auth.grant is not None:
            self.rt.auth.revoke(why, now, source="r3")
        self.rt.auth.phase = "HOLD" if self.outcome is None else self.rt.auth.phase

    def _align_step(self, now):
        pose = self.rt.pose
        if pose is None or not pose.valid:
            return
        p, d = self.rt.target_now(pose)
        dist, ang = self.rt.tip_error(p, d)
        self.rt.refresh_band(now)
        dead = 0.5 * self.rt.cfg.limits.follow_tol_mm
        if dist > max(dead, 0.5) or ang > 0.5 * self.rt.cfg.limits.follow_tol_deg:
            res = self.rt._submit_and_run(p, d, pose, now, kind="align")
            if res is None:
                self.rt.log.write("R3_ALIGN_STEP_REJECTED", phase=self.rt.auth.phase,
                                  source="r3",
                                  reason=self.rt.last_seg_reject or "submit_failed",
                                  pose_age_s=None if pose is None else round(pose.age_s or -1, 3))

    # ───────────── 完成判据 ───────────── #
    def verify_done(self, now):
        self.rt.refresh_band(now)
        if not self.rt.in_band(now):
            return False, "不在误差带内"
        if self.rt.hold_s < self.rt.cfg.limits.hold_s:
            return False, "保持时间 %.2f s < %.2f s" % (self.rt.hold_s,
                                                       self.rt.cfg.limits.hold_s)
        if self.task["require_recheck"]:
            rc = self.rt.recheck
            if not rc.get("done"):
                return False, "复观未完成"
            if not rc.get("batch_ids"):
                return False, "复观没有有效批次"
        return True, "几何/保持/复观条件均满足"

    # ───────────── 观测反馈 ───────────── #
    def on_batch(self, batch, now):
        rc = self.rt.recheck
        if rc.get("pending") and not rc.get("done"):
            after = rc.get("after_wall") or 0.0
            if batch["capture_wall"] > after and batch["valid"]:
                rc.update({"done": True, "pending": False,
                           "batch_ids": [batch["batch_id"]], "done_wall": now})
                self.rt.log.write("R3_RECHECK_RESULT", phase=self.rt.auth.phase,
                                  source="nav", request_id=rc.get("request_id"),
                                  batch_id=batch["batch_id"], valid=True,
                                  rms_px=batch["rms_px"],
                                  capture_wall=batch["capture_wall"])
            elif batch["capture_wall"] > after:
                self.rt.log.write("R3_RECHECK_FAILED", phase=self.rt.auth.phase,
                                  source="nav", request_id=rc.get("request_id"),
                                  batch_id=batch["batch_id"], reason=batch["reason"])

    # ───────────── 指标 ───────────── #
    def metrics(self):
        n_motion_bad = sum(1 for d in self.decisions
                           if d["action"] == "ALIGN" and d.get("evidence_ok") is False)
        n_unnecessary = sum(1 for d in self.decisions if d.get("unnecessary"))
        return {"n_decisions": len(self.decisions),
                "n_motion_on_insufficient_evidence": n_motion_bad,
                "n_unnecessary_pause": n_unnecessary,
                "n_rejected_replies": self.n_reject,
                "reject_reasons": self.rejects[-8:],
                "outcome": self.outcome,
                "backend": self.backend.name,
                "requests": self.n_submit}
