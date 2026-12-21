# -*- coding: utf-8 -*-
"""术式包（第二个）：依次访问多个观察目标，并为每个目标取得新图像。

这个包存在的唯一目的，是**检验边界**：它不应该让主循环、授权器、消息总线
改一行源码。它自带：
  * 病例格式（一串目标点 + 各自法向）；
  * 自己的动作执行器（CAPTURE / NEXT —— 以可调用对象形式传入，不往控制器里加方法）；
  * 自己的参考阶段图（按目标数生成）；
  * 自己的完成判据（每个目标都拿到了"到达之后"的新证据）。

跑法：`python h3_run.py --procedure survey --case <survey_case.json> ...`
"""
import json
from dataclasses import dataclass, field

import numpy as np

import h6_workflow as WF
import procedure as P

PROC_ID = "survey"
PROC_VERSION = 1


# ───────────────────────────── 病例 ───────────────────────────── #
@dataclass
class SurveyCase(object):
    """目标点用 CT 坐标给出；法向决定"从哪一侧靠近"。"""
    plan_id: str = ""
    version: int = 1
    frame_id: str = "CT"
    units: str = "m"
    axis_convention: str = "right-handed"
    points_ct: list = field(default_factory=list)
    normals_ct: list = field(default_factory=list)
    approach_m: float = 0.05
    idx: int = 0
    ready: bool = False
    issues: list = field(default_factory=list)
    # 与 CasePlan 兼容的字段（核心若干处会读）
    entry_ct: object = None
    exit_ct: object = None
    dir_ct: object = None
    depth_m: float = 0.0
    markers_ct: dict = field(default_factory=dict)
    q_marker: str = ""
    fit_markers: tuple = ()
    q_lateral_m: float = None
    bone_mesh: str = ""

    # --- 核心用到的接口 ---
    def n_targets(self):
        return len(self.points_ct)

    def track_length_m(self):
        return 0.0                      # 没有"隧道深度"这个概念

    def current(self):
        if self.idx >= self.n_targets():
            return None
        return np.asarray(self.points_ct[self.idx], float), \
            np.asarray(self.normals_ct[self.idx], float)

    def targets_ct(self):
        """当前目标：入口=目标点，方向=法向，接近点=目标点沿法向退 approach_m。"""
        cur = self.current()
        if cur is None or not self.ready:
            return {"entry": None, "end": None, "approach": None, "dir": None}
        p, n = cur
        return {"entry": p.copy(), "end": p.copy(),
                "approach": p - float(self.approach_m) * n, "dir": n.copy()}

    def can_advance(self):
        """还能不能换点：N 个目标只需要 N-1 次换点。"""
        return self.idx < self.n_targets() - 1

    def advance(self):
        """换点。**不允许**把索引推到 N —— 推过去 targets_ct() 会给空，
        运行时还可能回落到默认几何（复审 §2.3 第一项）。"""
        if not self.can_advance():
            return False
        self.idx += 1
        return True

    def all_visited(self):
        """走完的定义是"最后一个目标也已到达"，即 idx == N-1。"""
        return bool(self.n_targets()) and self.idx >= self.n_targets() - 1

    def to_dict(self):
        return {"plan_id": self.plan_id, "version": self.version,
                "frame_id": self.frame_id, "units": self.units,
                "n_targets": self.n_targets(), "idx": self.idx,
                "approach_m": self.approach_m, "ready": self.ready,
                "issues": list(self.issues),
                "points_ct": [list(map(float, p)) for p in self.points_ct]}


def load_case(cfg_path, plan_id=""):
    with open(cfg_path, encoding="utf-8") as fh:
        cfg = json.load(fh)
    return build_case(cfg, plan_id=plan_id)


def build_case(cfg, plan_id=""):
    c = SurveyCase(plan_id=plan_id or str(cfg.get("plan_id") or "survey"),
                   version=int(cfg.get("version") or 1),
                   frame_id=str(cfg.get("frame") or "CT"),
                   units=str(cfg.get("units") or "m").lower(),
                   # 显式 0 不能被"or"吞掉当成缺省值：那是调用方写错了，要报出来
                   approach_m=(0.05 if cfg.get("approach_m") is None
                               else float(cfg.get("approach_m"))))
    issues = []
    pts = cfg.get("points") or []
    nrm = cfg.get("normals") or []
    if len(pts) < 1:
        issues.append("NO_TARGET")
    if len(nrm) != len(pts):
        issues.append("NORMAL_COUNT(%d!=%d)" % (len(nrm), len(pts)))
    if c.units not in ("m", "meter", "metre", "meters", "metres"):
        # 单位不是米就直接拒：静默按米用会把 mm 当 m，目标瞬间跑到 1000 倍远。
        issues.append("BAD_UNITS(%s)" % c.units)
    try:
        c.points_ct = [np.asarray(p, float).reshape(3) for p in pts]
        c.normals_ct = [np.asarray(n, float).reshape(3) for n in nrm]
    except Exception:
        issues.append("BAD_VECTOR")
        c.points_ct, c.normals_ct = [], []
    for i, p in enumerate(c.points_ct):
        if not np.all(np.isfinite(p)):
            issues.append("NONFINITE_POINT[%d]" % i)
    for i, n in enumerate(c.normals_ct):
        ln = float(np.linalg.norm(n))
        if not np.isfinite(ln) or ln <= 0:
            issues.append("ZERO_NORMAL[%d]" % i)
        else:
            c.normals_ct[i] = n / ln
    if not np.isfinite(float(c.approach_m)) or c.approach_m <= 0:
        issues.append("BAD_APPROACH")

    # 标识物属于**场景**，不属于术式：用法与 ACL 完全相同（三点拟合 + 一点留出作 Q）。
    # 病例里给了就用病例的，没给就退回场景配置。
    import h3_core as C
    import h6_case_plan as CP
    mk = {}
    src = cfg.get("markers")
    if src is None:
        try:
            src = json.loads(C.MARKERS_CFG.read_text(encoding="utf-8")).get("markers")
        except Exception:
            src = None
    for k in CP.MARKER_ORDER:
        v = (src or {}).get(k)
        if v is not None:
            try:
                mk[k] = np.asarray(v, float).reshape(3)
            except Exception:
                pass
    c.markers_ct = mk
    if len(mk) < 4:
        issues.append("TOO_FEW_MARKERS(%d)" % len(mk))
    else:
        q, fit, q_lat = CP._pick_q(mk, None, None)
        c.q_marker, c.fit_markers, c.q_lateral_m = (q or ""), tuple(fit or ()), q_lat
        if not q:
            issues.append("NO_CHECK_POINT")
    c.issues = issues
    c.ready = not issues
    return c


# ───────────────────────────── 动作执行器 ───────────────────────────── #
def act_capture(ctl, now, rep):
    """为**当前目标**取一次新证据：等价于"请求一次复观"。"""
    idx = ctl.rt.case.idx
    ctl._request_recheck(now, "survey: 目标 %d 取证" % idx,
                         mode=(rep.get("mode") or "NEXT_SYNC_PAIR"))
    req = ctl.last_recheck_req or {}
    # 记下"这次取证是为哪个目标、哪一次请求"——后面归属证据全靠它。
    ctl.proc_state["capture_req"] = {"idx": idx,
                                     "request_id": req.get("request_id")}
    ctl.rt.log.write("SURVEY_CAPTURE_REQUESTED", source="procedure", idx=idx,
                     request_id=req.get("request_id"),
                     n_targets=ctl.rt.case.n_targets())


def succ_capture(ctl, now, rep=None):
    """取证成功 = 结论已落地、**绑定在当前目标的那次请求**上。

    只读查询：不满足就返回 None；满足时把证据**记一次**并清掉待归属标记，
    同一份 verified 再被查询也不会写给别的目标（复审 §2.3 第二项）。
    """
    pending = ctl.proc_state.get("capture_req")
    if not pending:
        return None                      # 本节点还没发起取证
    ver = (ctl.rt.recheck or {}).get("verified") or {}
    if not ver or ver.get("parent_request_id") != pending.get("request_id"):
        return None                      # 还在进行中，不是失败
    if ctl.rt.case.idx != pending.get("idx"):
        return None                      # 目标已经换过，这份证据不属于现在这个
    ctl.proc_state.setdefault("captured", {})[int(pending["idx"])] = {
        "request_id": pending.get("request_id"),
        "evidence_ids": list(ver.get("evidence_ids") or []),
        "batch_id": ver.get("evidence_batch_id"),
        "capture_wall": ver.get("evidence_capture_wall"),
        "reg_version": ver.get("reg_version"),
        "at_idx": int(pending["idx"]),
    }
    ctl.proc_state.pop("capture_req", None)
    ctl.rt.log.write("SURVEY_EVIDENCE_BOUND", source="procedure",
                     idx=int(pending["idx"]),
                     request_id=pending.get("request_id"),
                     batch_id=ver.get("evidence_batch_id"))
    return True


def act_next(ctl, now, rep):
    """推进到下一个目标。"""
    case = ctl.rt.case
    if not case.can_advance():
        ctl.rt.log.write("SURVEY_NEXT_REFUSED", source="procedure",
                         idx=case.idx, n_targets=case.n_targets(),
                         why="已是最后一个目标")
        return
    prev = case.idx
    case.advance()
    ctl.proc_state["next_at"] = case.idx
    # 目标变了：上一目标的在途取证与授权都作废
    ctl.proc_state.pop("capture_req", None)
    ctl.rt.log.write("SURVEY_NEXT", source="procedure", from_index=prev,
                     to_index=case.idx, n_targets=case.n_targets())
    ctl.rt.auth.release("SURVEY_NEXT_TARGET", now, source="procedure")


def succ_next(ctl, now, rep=None):
    """换点成功 = 索引确实前进到了"这次换点之后的那个目标"。"""
    nxt = ctl.proc_state.get("next_at")
    if nxt is None:
        return None                      # 还没执行换点
    return True if int(nxt) == int(ctl.rt.case.idx) else None


# ───────────────────────────── 参考流程 ───────────────────────────── #
def reference_flow(flow_version=1, n_targets=2):
    """每个目标：align → hold → capture；目标之间用 next 连接。

    失败分支全部**回到本目标自己**：`align_k.on_fail → align_k`。
    曾经把 align 的失败分支接到 reob_k（动作是 REOBSERVE），结果规则总控
    出带时仍只肯选 ALIGN，游标停在 reob_k 上再也不动（NOT_ALLOWED ×N）。
    能把状态推回去的边，必须能由"当前节点允许的动作"走出去。
    """
    nodes, required = [], []
    for k in range(int(n_targets)):
        nxt = ("next_%d" % k) if k < n_targets - 1 else "done"
        nodes += [
            {"id": "align_%d" % k, "action": "ALIGN", "pre": [],
             "on_success": "hold_%d" % k, "on_fail": "align_%d" % k, "budget": 8},
            {"id": "hold_%d" % k, "action": "HOLD", "pre": ["align_%d" % k],
             "on_success": "capture_%d" % k, "on_fail": "align_%d" % k},
            {"id": "capture_%d" % k, "action": "CAPTURE",
             "pre": ["hold_%d" % k], "on_success": nxt,
             "on_fail": "hold_%d" % k, "budget": 3},
        ]
        required += ["align_%d" % k, "hold_%d" % k, "capture_%d" % k]
        if k < n_targets - 1:
            nodes.append({"id": "next_%d" % k, "action": "NEXT",
                          "pre": ["capture_%d" % k],
                          "on_success": "align_%d" % (k + 1),
                          "on_fail": "hold_%d" % k})
            required.append("next_%d" % k)
    nodes.append({"id": "done", "action": "DONE", "pre": [],
                  "on_success": "", "on_fail": "align_%d" % (n_targets - 1)})
    required.append("done")
    return WF.WorkflowPlan(nodes=nodes, entry="align_0", goal="done",
                           flow_version=flow_version, source="rules")


# ───────────────────────────── 完成判据 ───────────────────────────── #
def terminal(ctl):
    """每个目标都必须有"到达之后"的独立证据，且目标全部走完。"""
    rt = ctl.rt
    case = rt.case
    n = int(case.n_targets())
    if not case.all_visited():
        return False, "还有目标没访问（%d/%d）" % (case.idx + 1, n)
    captured = ctl.proc_state.get("captured") or {}
    missing = [k for k in range(n) if k not in captured]
    if missing:
        return False, "目标 %s 没有有效证据" % missing
    used = {}
    for k in range(n):
        ev = captured[k]
        if ev.get("at_idx") != k:
            return False, "目标 %d 的证据挂在了目标 %s 上" % (k, ev.get("at_idx"))
        if ev.get("reg_version") != rt.auth.reg_version:
            return False, "目标 %d 的证据版本已过期" % k
        bid = ev.get("batch_id")
        if bid is None:
            return False, "目标 %d 的证据没有记下批次号" % k
        if bid in used:
            return False, "目标 %d 与目标 %d 共享同一批证据（%s）" % (k, used[bid], bid)
        used[bid] = k
    return True, "全部 %d 个目标已访问并各自取得独立证据" % n


def metrics(ctl):
    rt = ctl.rt
    captured = ctl.proc_state.get("captured") or {}
    # ★ 这里必须用 succ_capture 实际写下的键名（`capture_wall`）。
    #   写成 `evidence_capture_wall` 会一直取到 None：取证明明成功了，
    #   指标里每个目标的时刻都是 null，谁也发现不了（除非去读事件流对照）。
    return {"procedure": PROC_ID, "procedure_version": PROC_VERSION,
            "n_targets": rt.case.n_targets(), "idx": rt.case.idx,
            "captured": {str(k): v.get("capture_wall")
                         for k, v in sorted(captured.items())},
            "batch_ids": {str(k): v.get("batch_id")
                          for k, v in sorted(captured.items())}}


# ───────────────────────────── 术式定义 ───────────────────────────── #
def configure(case):
    """按病例的目标数重新定型：图、必需节点、动作集都要跟着变。

    旧实现 `register()` 固定用默认 2 目标建图，于是 1/3 目标病例跑的都是双目标图
    （复审 §2.3 第三项）。
    """
    return build(int(getattr(case, "n_targets", lambda: 2)()))


def build(n_targets=2):
    return P.ProcedureDef(
        id=PROC_ID, version=PROC_VERSION, mode="multi_target",
        text="依次访问多个观察目标，并为每个目标取得一张【到达之后】的新图像。",
        actions=(
            P.ActionSpec("ALIGN", "align", "ALIGN", "align", "align_in_band",
                         "none", ("speed_mm_s",), "向当前目标的接近点走一段"),
            P.ActionSpec("HOLD", "-", "ALIGN", "hold", "hold_elapsed",
                         "none", (), "原地保持"),
            P.ActionSpec("CAPTURE", "-", "", act_capture, succ_capture,
                         "fresh_batch", ("mode",), "为当前目标取一张新证据",
                         exec_required=True),
            P.ActionSpec("NEXT", "-", "", act_next, succ_next,
                         "none", (), "推进到下一个目标", exec_required=True),
            P.ActionSpec("DONE", "-", "", "done", "done_settled",
                         "fresh_batch", (), "声明完成"),
            P.ActionSpec("REVIEW", "-", "", "review", "review_requested",
                         "none", (), "转人工复核"),
        ),
        required_nodes=tuple(_required_for(n_targets)),
        goal_actions=("DONE",),
        roles={"orchestrator_extra":
               "本次术式是 SURVEY：ALIGN 对准**当前目标**，进带后 HOLD，"
               "再 CAPTURE 取证；取证成功后用 NEXT 换下一个目标。"},
        evidence_rules={"capture": "单批新鲜、晚于请求、绑定当前请求",
                        "done": "所有目标都有有效证据"},
        reference_flow=lambda fv=1, _n=n_targets: reference_flow(fv, _n),
        terminal=terminal,
        metrics=metrics,
        load_case=load_case,
        configure=configure,
    )


def _required_for(n_targets):
    out = []
    for k in range(int(n_targets)):
        out += ["align_%d" % k, "hold_%d" % k, "capture_%d" % k]
        if k < n_targets - 1:
            out.append("next_%d" % k)
    out.append("done")
    return out


def register():
    return P.register(build())
