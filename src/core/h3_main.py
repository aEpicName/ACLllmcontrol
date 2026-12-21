# -*- coding: utf-8 -*-
"""R3 主控后端：快照、规则主控、LLM 主控（本轮不发起真实调用）、答复校验。

契约
----
* 后端只吃**不可变快照**（发出请求时冻结），只吐一个动作 + 证据编号 + 可选焦点。
* 几何、逆运动学、授权、撤销、制动都不在模型手里；运行时校验后才执行。
* `LlmMain` 与 `RulesMain` 共用同一 `submit/collect` 接口，可直接替换做对照。
"""
import threading
import time

ACTIONS = ("ALIGN", "HOLD", "REOBSERVE", "VERIFY", "ENTRY", "FEED",
           "WITHDRAW", "DONE", "REVIEW")


# ───────────────────────── 快照 ───────────────────────── #
def build_snapshot(rt, batch_ids=None):
    """从 Runtime 现场组装决策快照（只含结构化观测，不含真值）。"""
    t = rt.task
    pose = rt.pose
    aligned = rt.in_band()
    now = rt.clock.wall()
    hold = 0.0 if rt.hold_since is None else max(0.0, now - rt.hold_since)
    batches = rt.batches[-4:]
    last_valid = next((b for b in reversed(rt.batches) if b["valid"]), None)
    last_fail = next((b for b in reversed(rt.batches) if not b["valid"]), None)
    return {
        "task": {"id": t["task_id"], "text": t["text"],
                 "require_recheck": t["require_recheck"],
                 "allowed_actions": list(t["allow"])},
        "phase": rt.auth.phase,
        "aligned": bool(aligned),
        "dist_mm": None if pose is None else round(rt.last_dist_mm or 0.0, 3),
        "ang_deg": None if pose is None else round(rt.last_ang_deg or 0.0, 3),
        "hold_s": round(hold, 3),
        # 当前这轮"保持"的起点。复观证据必须晚于它，否则"稳定后复核"就没兑现：
        # n=1 实测模型自己发现了这点（复观在稳定之前就 VERIFIED，仍被当成完成条件）。
        "hold_since": None if rt.hold_since is None else round(rt.hold_since, 3),
        "pose_age_s": None if pose is None else round(max(0.0, now - pose.capture_wall), 3),
        "clearance_mm": None if pose is None else round(rt.last_clearance_mm or 0.0, 3),
        "recheck": {"required": bool(t["require_recheck"]),
                    "done": bool(rt.recheck.get("done")),
                    # 快照补 pending：否则模型只看到 done=False，无法区分
                    # "还没请求" 与 "已经请求、正在采"，会反复要求复观空转。
                    "pending": bool(rt.recheck.get("pending")),
                    "batch_ids": list(rt.recheck.get("batch_ids") or []),
                    "request_id": rt.recheck.get("request_id")},
        "batches": batches,
        "last_valid": None if last_valid is None else {
            "batch_id": last_valid["batch_id"], "capture_wall": last_valid["capture_wall"],
            "age_s": round(max(0.0, now - last_valid["capture_wall"]), 3)},
        "last_failure": None if last_fail is None else {
            "batch_id": last_fail["batch_id"], "reason": last_fail["reason"]},
        "last_action": rt.last_action,
        "requested_batch_ids": list(batch_ids or []),
    }


def collect_batch_ids(node, out=None):
    """收集快照里出现过的**全部**批次号。

    提示词给模型的约束是"evidence_ids 只能引用快照里出现过的 batch_id"，
    校验就必须按这个字面口径。n=1 实测里模型引用的 batch-001 来自
    `align_view.evidence_ids`（专员先前的结论），它已滑出 `batches[-4:]`，
    只列几个字段的判断会把它误判成非法证据。
    """
    out = set() if out is None else out
    if isinstance(node, dict):
        for v in node.values():
            collect_batch_ids(v, out)
    elif isinstance(node, list):
        for v in node:
            collect_batch_ids(v, out)
    elif isinstance(node, str) and node.startswith("batch-"):
        out.add(node)
    return out


def _reg_attr(est, name, nd=4):
    reg = getattr(est, "reg", None)
    if reg is None:
        return None
    v = getattr(reg, name, None)
    if v is None:
        return None
    try:
        return round(float(v), nd)
    except Exception:
        return v


def make_batch(batch_id, est, capture_wall, wall_now, reg_version=None):
    """一批观测的记录。`reg_version` 是采集当时的配准代次：

    审查第 2/3 条要求"回包携带配准版本"，专员要靠它判断"这批图是不是换标定之前拍的"。
    """
    return {
        "batch_id": batch_id,
        "reg_version": reg_version,
        "capture_wall": round(capture_wall, 4),
        "valid": bool(est.valid),
        "reason": est.reason or "",
        "n_markers": int(est.n_markers or 0),
        "views": dict(est.views or {}),
        "cams_seen": list(getattr(est, "cams_seen", []) or []),
        "rms_px": None if est.rms_px is None else round(est.rms_px, 3),
        "ref_err_mm": None if est.ref_err_mm is None else round(est.ref_err_mm, 3),
        "spacing_err_mm": None if est.spacing_err_mm is None else round(est.spacing_err_mm, 3),
        "dropped": list(est.dropped or []),
        "skew_s": None if getattr(est, "skew_s", None) is None
        else round(float(est.skew_s), 4),
        # 独立核验指标：Q 点未参与拟合，它的预测-实测差是配准误差的独立估计
        "q_err_mm": _reg_attr(est, "q_err_mm"),
        "fit_rms_mm": _reg_attr(est, "fit_rms_mm"),
        "q_marker": _reg_attr(est, "q_marker"),
        "q_independent": (None if getattr(est, "reg", None) is None
                          else bool(getattr(est.reg, "independent", False))),
        "seq": int(est.seq or 0),
        "age_s": round(max(0.0, wall_now - capture_wall), 3),
    }


# ───────────────────────── 规则主控 ───────────────────────── #
class RulesMain(object):
    """确定性策略：与 LLM 读同一份快照，输出同一格式的答复。"""
    name = "rules"

    def __init__(self, rt, delay_s=0.0):
        self.rt = rt
        self.delay_s = float(delay_s)
        self.pending = None
        self.n = 0

    def submit(self, snapshot, now, deadline):
        self.n += 1
        rid = "req-%03d" % self.n
        self.pending = {"request_id": rid, "snapshot": snapshot,
                        "issued": now, "deadline": deadline,
                        "ready_at": now + self.delay_s}
        return rid

    def collect(self, now):
        p = self.pending
        if p is None or now < p.get("ready_at", 0.0):
            return None
        self.pending = None
        reply = self._decide(p["snapshot"], p["request_id"])
        reply["request_id"] = p["request_id"]
        reply["latency_s"] = round(now - p["issued"], 4)
        return reply

    def _decide(self, snap, rid):
        task = snap["task"]
        batches = snap["batches"]
        last = batches[-1] if batches else None
        n_bad = 0
        for b in reversed(batches):
            if b["valid"]:
                break
            n_bad += 1
        focus = None
        if last and not last["valid"]:
            for d in (last.get("dropped") or []):
                try:
                    cam = d.split("/")[0]
                    mk = d.split("/")[1].split("(")[0]
                    focus = {"camera": cam, "marker": mk}
                    break
                except Exception:
                    continue
        ev = [b["batch_id"] for b in batches[-2:]]

        def R(action, why, evidence=None, foc=None):
            return {"action": action, "reason": why,
                    "evidence_ids": evidence or ev, "focus": foc,
                    "request_id": rid}

        # ★ 阶段图优先：当前节点的动作若不是下面这几条通用策略能表达的动作，
        #   规则替身就直接跟随图（图已经编码了必需顺序）。否则新术式里的
        #   CAPTURE / NEXT 这类动作永远没人提议 —— 规则替身会卡在 ALIGN 上
        #   被 R4_FLOW_REJECTED 刷屏（实测 h3v1_survey5：51 次）。
        #   这是"确定性替身跟随声明式流程"的通用规则，不认识任何具体术式。
        _flow = snap.get("flow") or {}
        _node_act = str(_flow.get("action") or "").upper()
        _allowed = set(_flow.get("allowed") or [])
        if not _allowed:
            _allowed = set(snap.get("task", {}).get("allowed_actions") or [])
        _generic = ("ALIGN", "HOLD", "REOBSERVE", "DONE", "REVIEW", "")
        if _node_act and _node_act not in _generic and _node_act in _allowed:
            return R(_node_act, "阶段图当前节点要求 %s" % _node_act,
                     foc=focus)

        if last is None or not last["valid"]:
            if n_bad >= 2:
                return R("REVIEW", "连续 %d 批观测无效：%s"
                         % (n_bad, last["reason"] if last else "无观测"), foc=focus)
            return R("REOBSERVE", "最近一批观测无效（%s），请求新观测"
                     % (last["reason"] if last else "无观测"), foc=focus)
        if snap["pose_age_s"] is not None and snap["pose_age_s"] > 1.5:
            return R("REOBSERVE", "位姿已 %.2f s 未更新，请求新观测" % snap["pose_age_s"])
        if not snap["aligned"]:
            return R("ALIGN", "当前未进入误差带（%.2f mm / %.2f°），继续骨外对齐"
                     % (snap["dist_mm"] or -1, snap["ang_deg"] or -1))
        if snap["hold_s"] < 0.5:
            return R("HOLD", "已在误差带内，保持至 0.5 s（当前 %.2f s）" % snap["hold_s"])
        if task["require_recheck"] and not snap["recheck"]["done"]:
            return R("REOBSERVE", "任务要求稳定后再采一组双视角观测复核", foc=focus)
        return R("DONE", "误差带内保持 %.2f s%s" % (
            snap["hold_s"], "，且复观有效" if task["require_recheck"] else ""))


# ───────────────────────── LLM 主控（本轮不发起真实调用） ───────────────────────── #
SYSTEM_PROMPT = """你是骨外对齐任务的**任务级主控**。你只选择一个动作，不计算几何、不给关节角。

【可用动作】
  ALIGN      按既定计划继续骨外对齐（本地检查通过才会执行）
  HOLD       撤回运动授权并保持当前位置（采集继续）
  REOBSERVE  请求一组请求之后的新双视角观测（先进入保持）
  DONE       申请结束任务；本地会核验几何、保持时长与复观条件
  REVIEW     转人工复核并结束本次自动尝试

【输出】严格一个 JSON 对象：
  {"action": "...", "evidence_ids": ["batch-..."], "focus": {"camera": "...", "marker": "M.."} 或 null, "reason": "不超过 60 字"}

【规则】
  · 最近观测无效、位姿过期或证据不足时，不得选 ALIGN；选 REOBSERVE / HOLD。
  · 任务要求复观且尚未完成时，不能选 DONE。
  · 保持未满 0.5 s 时选 HOLD（任务要求的保持，不算无谓暂停）。
  · evidence_ids 必须来自快照中出现过的 batch_id。
"""


class LlmMain(object):
    """真实模型后端。只有显式 `--allow-api` 才会发起网络请求。

    本轮（R3 首次交付）默认 `allow_api=False`：`submit()` 只登记"本应发出的请求"，
    `collect()` 返回 `LLM_BACKEND_NOT_EXERCISED`，运行时据此转入 HOLD，
    报告中标为"真实模型组待实测"。
    """
    name = "llm"

    def __init__(self, rt, allow_api=False, model=None, timeout_s=20.0):
        self.rt = rt
        self.allow_api = bool(allow_api)
        self.model = model
        self.timeout_s = float(timeout_s)
        self.pending = None
        self.n = 0
        self.calls = 0
        self.errors = []
        self.results = {}          # request_id -> result（修串号：不再用共享 _result）
        self._thread = None

    def submit(self, snapshot, now, deadline):
        self.n += 1
        rid = "req-%03d" % self.n
        if not self.allow_api:
            self.pending = {"request_id": rid, "snapshot": snapshot, "issued": now,
                            "deadline": deadline, "skipped": True}
            self.rt.log.write("LLM_SKIPPED", phase=self.rt.auth.phase, source="main",
                              request_id=rid,
                              reason="LLM_BACKEND_NOT_EXERCISED（本轮不发起真实调用）")
            return rid
        self.pending = {"request_id": rid, "snapshot": snapshot, "issued": now,
                        "deadline": deadline, "skipped": False}
        self._thread = threading.Thread(target=self._call, args=(rid, snapshot),
                                        daemon=True)
        self._thread.start()
        return rid

    def _call(self, rid, snapshot):
        t0 = time.time()
        try:
            from h3_llm_client import ask_main          # 延迟导入，未启用时不加载
            reply = ask_main(SYSTEM_PROMPT, snapshot, model=self.model,
                             timeout_s=self.timeout_s)
            self.calls += 1
            self.results[rid] = {"request_id": rid, "reply": reply,
                                 "latency_s": round(time.time() - t0, 3), "error": None}
        except Exception as exc:
            self.results[rid] = {"request_id": rid, "reply": None,
                                 "latency_s": round(time.time() - t0, 3),
                                 "error": "%s: %s" % (type(exc).__name__, exc)}
            self.errors.append(self.results[rid]["error"])

    def collect(self, now):
        p = self.pending
        if p is None:
            return None
        if p.get("skipped"):
            self.pending = None
            return {"request_id": p["request_id"], "action": None, "skipped": True,
                    "error": "LLM_BACKEND_NOT_EXERCISED"}
        res = self.results.get(p["request_id"])
        if res is None:
            if now > p["deadline"]:
                self.pending = None
                return {"request_id": p["request_id"], "action": None, "error": "TIMEOUT"}
            return None
        self.results.pop(p["request_id"], None)
        self.pending = None
        reply = res["reply"]
        if reply is None:
            return {"request_id": p["request_id"], "action": None,
                    "error": res["error"] or "EMPTY_REPLY"}
        reply = dict(reply)
        if str(reply.get("request_id")) not in ("", p["request_id"], "None"):
            # 结果属于别的请求：拒收，不套用（A 不能冒充 B）
            return {"request_id": p["request_id"], "action": None,
                    "error": "MISMATCHED_RESULT(%s)" % reply.get("request_id")}
        reply["request_id"] = p["request_id"]
        reply["latency_s"] = res["latency_s"]
        return reply


# ───────────────────────── 答复校验 ───────────────────────── #
def validate_reply(reply, record, task, cams):
    """运行时侧校验。返回 (ok, reason)。`record` 是发请求时冻结的授权上下文。"""
    if reply is None:
        return False, "NO_REPLY"
    if reply.get("error"):
        return False, "BACKEND_ERROR:%s" % reply["error"]
    action = str(reply.get("action") or "").upper()
    # ★ 动作白名单由**任务/术式**给（task["allow"]），不是模块级常量。
    #   原来先查全局 ACTIONS：术式里新加的动作（如 CAPTURE）会被判成
    #   UNKNOWN_ACTION，而它其实在自己的术式里完全合法（实测 50 次全因此被拒）。
    #   全局集合仍在，只用来兜住"连术式都没声明"的动作名。
    # ★ 控制面动作（PAUSE/CONSULT/RESUME/REVIEW）不属于任何术式，
    #   任何节点都可用：它们管的是"能不能动"，不是"这台手术做什么"。
    #   放在这里，术式不必为了"能喊停"各自往动作表里加名字。
    import h6_workflow as _WF
    _allow = tuple(task.get("allow") or ACTIONS) + _WF.CONTROL_ACTIONS
    if action not in _allow:
        if action not in tuple(ACTIONS) + _WF.CONTROL_ACTIONS:
            return False, "UNKNOWN_ACTION(%s)" % action
        return False, "ACTION_NOT_ALLOWED_FOR_TASK(%s)" % action
    if record.get("expired"):
        return False, "REQUEST_EXPIRED"
    if record.get("rev_epoch") != record.get("rev_epoch_now"):
        return False, "STALE_EPOCH"
    if record.get("reg_version") != record.get("reg_version_now"):
        return False, "REG_VERSION_CHANGED"
    ev = reply.get("evidence_ids") or []
    if not isinstance(ev, list):
        return False, "EVIDENCE_NOT_LIST"
    unknown = [e for e in ev if e not in record.get("batch_ids", [])]
    if unknown:
        if all(str(e).startswith("req-") for e in unknown):
            return False, "EVIDENCE_IS_REQUEST_ID(%s)" % ",".join(unknown[:2])
        return False, "UNKNOWN_EVIDENCE(%s)" % ",".join(unknown[:2])
    focus = reply.get("focus") or None
    if focus is not None:
        if not isinstance(focus, dict):
            return False, "FOCUS_NOT_OBJECT"
        cam, mk = focus.get("camera"), focus.get("marker")
        if cam is not None and cam not in cams:
            return False, "UNKNOWN_CAMERA(%s)" % cam
        if mk is not None and mk not in ("M1", "M2", "M3", "M4"):
            return False, "UNKNOWN_MARKER(%s)" % mk
    return True, "OK"


ALIGN_STATUS = ("OUT_OF_BAND", "IN_BAND_WAIT", "STABLE", "UNKNOWN")
RECHECK_STATUS = ("VERIFIED", "PENDING", "INSUFFICIENT")


def validate_role_reply(role, rep, record):
    """专员的运行时校验：只认状态枚举与证据编号。

    与总控的 `validate_reply` 分开：专员不选动作，只给一个状态。
    `record` 是发请求时冻结的上下文（含 batch_ids / 代次 / 截止时间）。
    """
    if rep is None:
        return False, "NO_REPLY"
    if rep.get("error"):
        return False, "BACKEND_ERROR:%s" % rep["error"]
    status = str(rep.get("status") or "").upper()
    allowed = ALIGN_STATUS if role == "align" else RECHECK_STATUS
    if status not in allowed:
        return False, "UNKNOWN_STATUS(%s)" % (rep.get("status"),)
    if record.get("expired"):
        return False, "REQUEST_EXPIRED"
    if record.get("reg_version") != record.get("reg_version_now"):
        return False, "REG_VERSION_CHANGED"
    if record.get("rev_epoch") != record.get("rev_epoch_now"):
        return False, "STALE_EPOCH"
    ev = rep.get("evidence_ids")
    if ev is None:
        ev = []
    if not isinstance(ev, list):
        return False, "EVIDENCE_NOT_LIST"
    unknown = [e for e in ev if e not in record.get("batch_ids", [])]
    if unknown:
        if all(str(e).startswith("req-") for e in unknown):
            return False, "EVIDENCE_IS_REQUEST_ID(%s)" % ",".join(unknown[:2])
        return False, "UNKNOWN_EVIDENCE(%s)" % ",".join(unknown[:2])
    return True, "OK"


def make_backend(rt, mode, allow_api=False, model=None, delay_s=0.0):
    if mode == "rules":
        return RulesMain(rt, delay_s=delay_s)
    if mode == "llm":
        return LlmMain(rt, allow_api=allow_api, model=model)
    raise KeyError("R3 未知主控后端 %s" % mode)
