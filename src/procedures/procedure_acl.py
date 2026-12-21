# -*- coding: utf-8 -*-
"""术式包：ACL 骨隧道（骨外对齐 / 复观 / 进给撤回三个变体）。

这个文件是"ACL 这台手术"的全部知识：
  * 有哪些动作，每个动作需要什么授权、什么证据、由谁执行、由谁判成功；
  * 参考阶段图长什么样，哪些阶段必须按序经过；
  * 什么算完成；
  * 要报哪些任务指标；
  * 病例怎么读。

主循环（`h4_controller`）只认 `ProcedureDef`，不再认识 `"tunnel_sim"` 这种字符串。
"""
import h6_workflow as WF
import h6_case_plan as CP
import procedure as P

PROC_ID = "acl"
PROC_VERSION = 2          # 旧版把任务知识散在主循环里；v2 起收进本文件

# 三个变体仍然是三种"模式"，不是三个术式：动作集与病例格式相同。
MODES = ("align_hold", "align_recheck", "tunnel_sim")

ALIASES = {
    "hold": "align_hold",
    "recheck": "align_recheck",
    "tunnel": "tunnel_sim",
}


def norm_mode(mode):
    m = str(mode or "").strip().lower()
    m = ALIASES.get(m, m)
    if m not in MODES:
        raise KeyError("术式 acl 没有模式 %s（可选 %s）" % (mode, list(MODES)))
    return m


# ───────────────────────────── 动作 ───────────────────────────── #
# run / success 写的是**控制器方法名**：规格保持纯数据，可序列化进 metrics。
_ALIGN = ("ALIGN", "align", "ALIGN", "align", "align_in_band",
          "none", ("speed_mm_s",),
          "向计划接近点走一段（一次决策一段，靠近降速）")
_HOLD = ("HOLD", "-", "ALIGN", "hold", "hold_elapsed",
         "none", (), "原地保持当前位姿")
_REOB = ("REOBSERVE", "-", "", "reobserve", "recheck_done",
         "fresh_batch", ("mode",), "请求一次新的双视角观测并复核")
_VERIFY = ("VERIFY", "-", "", "verify_entry", "entry_proof_ready",
           "fresh_batch", (), "入口复核：证据晚于最近一次运动结束")
_ENTRY = ("ENTRY", "entry", "ENTRY", "entry", "entry_reached",
          "none", (), "沿计划轴定位到骨隧道入口")
_FEED = ("FEED", "feed", "FEED", "feed", "feed_reached",
         "none", (), "按段进给到计划深度（到制动区收尾）")
_WD = ("WITHDRAW", "withdraw", "WITHDRAW", "withdraw", "withdraw_reached",
       "none", (), "受控撤回至骨外接近点，器械朝向保持朝前")
_DONE = ("DONE", "-", "", "done", "done_settled",
         "fresh_batch", (), "声明完成；本地复核几何/保持/证据后才算数")
_REVIEW = ("REVIEW", "-", "", "review", "review_requested",
           "none", (), "转人工复核，停机锁置位")

ACTIONS = (
    P.ActionSpec(*_ALIGN),
    P.ActionSpec(*_HOLD),
    P.ActionSpec(*_REOB),
    P.ActionSpec(*_VERIFY),
    P.ActionSpec(*_ENTRY),
    P.ActionSpec(*_FEED),
    P.ActionSpec(*_WD),
    P.ActionSpec(*_DONE),
    P.ActionSpec(*_REVIEW),
)

# 三个变体各自允许哪些动作（模型只能在这种集合里选）
MODE_ACTIONS = {
    "align_hold": ("ALIGN", "HOLD", "REOBSERVE", "DONE", "REVIEW"),
    "align_recheck": ("ALIGN", "HOLD", "REOBSERVE", "DONE", "REVIEW"),
    "tunnel_sim": ("ALIGN", "HOLD", "REOBSERVE", "VERIFY", "ENTRY",
                   "FEED", "WITHDRAW", "DONE", "REVIEW"),
}

REQUIRED = {
    "align_hold": ("align", "hold", "done"),
    "align_recheck": ("align", "hold", "verify", "done"),
    "tunnel_sim": ("align", "hold", "entry", "verify_entry", "feed",
                   "withdraw", "done"),
}


# ───────────────────────────── 参考流程 ───────────────────────────── #
def reference_flow(flow_version=1, mode="align_recheck"):
    """规则阶段的参考图。术式拥有它，`h6_workflow` 只负责校验与推进。"""
    mode = norm_mode(mode)
    if mode == "align_hold":
        nodes = [
            {"id": "align", "action": "ALIGN", "pre": [], "on_success": "hold",
             "on_fail": "align", "budget": 20},
            {"id": "hold", "action": "HOLD", "pre": ["align"], "on_success": "done",
             "on_fail": "reob"},
            {"id": "reob", "action": "REOBSERVE", "pre": [], "on_success": "align",
             "on_fail": "hold", "budget": 6},
            {"id": "done", "action": "DONE", "pre": ["hold"], "on_success": "",
             "on_fail": "reob"},
        ]
    elif mode == "align_recheck":
        nodes = [
            {"id": "align", "action": "ALIGN", "pre": [], "on_success": "hold",
             "on_fail": "align", "budget": 20},
            {"id": "hold", "action": "HOLD", "pre": ["align"], "on_success": "verify",
             "on_fail": "reob"},
            # 复核节点的动作就是"发起一次复观"；写成等着，图会原地空转
            {"id": "verify", "action": "REOBSERVE", "pre": ["hold"],
             "on_success": "done", "on_fail": "reob", "budget": 4},
            {"id": "reob", "action": "REOBSERVE", "pre": [], "on_success": "align",
             "on_fail": "hold", "budget": 6},
            {"id": "done", "action": "DONE", "pre": ["verify"], "on_success": "",
             "on_fail": "reob"},
        ]
    else:
        nodes = [
            {"id": "align", "action": "ALIGN", "zone": "extra_bone",
             "pre": [], "on_success": "hold", "on_fail": "align", "budget": 20},
            {"id": "hold", "action": "HOLD", "zone": "extra_bone",
             "pre": ["align"], "on_success": "entry", "on_fail": "reob"},
            {"id": "entry", "action": "ENTRY", "zone": "extra_bone",
             "seg_mm": 20.0, "auto_continue": True, "max_segs": 10,
             "pre": ["hold"], "on_success": "verify_entry", "on_fail": "reob", "budget": 4},
            {"id": "verify_entry", "action": "VERIFY", "zone": "boundary",
             "pre": ["entry"], "on_success": "feed", "on_fail": "reob"},
            {"id": "feed", "action": "FEED", "zone": "intra_bone",
             "seg_mm": 10.0, "auto_continue": False,
             "pre": ["verify_entry"], "on_success": "withdraw_intra",
             "on_fail": "hold", "budget": 12},
            # ★ 骨内/骨外撤回两段式：骨内 10 mm 细步长退至骨面（stop_at_s_mm=0.0），
            #   退出骨面即自动切入骨外 withdraw（20 mm）并交总控复核一次。
            {"id": "withdraw_intra", "action": "WITHDRAW", "zone": "intra_bone",
             "stop_at_s_mm": 0.0, "seg_mm": 10.0, "auto_continue": True, "max_segs": 10,
             "pre": ["feed"], "on_success": "withdraw", "on_fail": "hold", "budget": 6},
            {"id": "withdraw", "action": "WITHDRAW", "zone": "extra_bone",
             "seg_mm": 20.0, "auto_continue": True, "max_segs": 10,
             "pre": ["withdraw_intra"], "on_success": "done",
             "on_fail": "hold", "budget": 6},
            {"id": "reob", "action": "REOBSERVE", "zone": "extra_bone",
             "pre": [], "on_success": "align", "on_fail": "hold", "budget": 6},
            # ★ DONE 失败要**原地重试**，不能退回 hold：退回 hold 会让图重新走
            #   一遍 entry→feed→withdraw——一次"声明完成被拒"就重做整台手术
            #   （实测 tun10：DONE 以"不在误差带内"被拒后游标回到 hold，
            #   随后又准备重新进骨，最后被预算截断）。预算用完 = 反复申明不成立
            #   → 流程判死 → 转人工，这比重做安全。
            {"id": "done", "action": "DONE", "zone": "extra_bone",
             "pre": ["withdraw"], "on_success": "", "on_fail": "done", "budget": 3},
        ]
    return WF.WorkflowPlan(nodes=nodes, entry="align", goal="done",
                           flow_version=flow_version, source="rules")


# ───────────────────────────── 完成判据 ───────────────────────────── #
def terminal(ctl):
    """术式自己的完成条件（核心已经查过：停机锁、误差带、保持时长、阶段顺序）。

    返回 (ok, why)。**不改状态**——置 `outcome` 是控制器的事。
    """
    rt = ctl.rt
    mode = ctl.mode
    ok, why = True, "几何/保持满足"

    if mode == "tunnel_sim":
        st = rt.track_state()
        lim = rt.cfg.limits
        appr_mm = float(rt.case.approach_m) * 1000.0
        if st is None:
            ok, why = False, "没有轨道状态"
        elif not rt.reached_target:
            ok, why = False, "尚未达到计划深度（s=%.2f mm）" % st["s_mm"]
        elif not (rt.entry_proof or {}).get("consumed"):
            ok, why = False, "入口复核没有被消费"
        elif st["s_mm"] > -appr_mm + float(lim.withdraw_tol_mm):
            ok, why = False, ("尚未撤回至骨外接近点（s=%.2f mm，目标 %.2f mm）"
                              % (st["s_mm"], -appr_mm))
        elif st["r_mm"] > float(lim.lateral_tol_mm):
            ok, why = False, "横向偏差 %.2f mm 超限" % st["r_mm"]
        if ok:
            rt.log.write("TUNNEL_VERDICT", source="runtime",
                         depth_mm=None if st is None else st["s_mm"],
                         lateral_mm=None if st is None else st["r_mm"],
                         entry_proof=(rt.entry_proof or {}).get("request_id"))

    if ok and mode == "tunnel_sim":
        # 隧道的证据绑定由**入口凭证**承担：它在 VERIFY 时已按"证据晚于最近一次
        # 运动结束"核过，并把 request_id 与两个时刻一起记进凭证。之后器械在隧道里
        # 走到计划深度再撤回，实时 recheck 已被新的保持窗口取代——继续要求
        # "当前 verified 绑定当前请求"，只会把一次合格的手术判成未完成
        # （实测 tun7：撤回到位后 DONE 被拒，流程回退到 hold→entry 重做）。
        pf = rt.entry_proof or {}
        _cap = pf.get("evidence_capture_wall")
        _lm = pf.get("last_motion_end_wall")
        if not pf.get("request_id"):
            ok, why = False, "没有入口复核凭证"
        elif _cap is None:
            ok, why = False, "入口凭证没有记录证据采集时刻"
        elif _lm is not None and float(_cap) <= float(_lm):
            ok, why = False, ("入口证据采集于 %.3f s，不晚于最近一次运动结束 %.3f s"
                              % (float(_cap), float(_lm)))
    elif ok and mode == "align_recheck":
        req = ctl.last_recheck_req or {}
        ver = (rt.recheck or {}).get("verified") or {}
        if not ver:
            ok, why = False, "没有与当前请求绑定的复观结论"
        elif ver.get("parent_request_id") != req.get("request_id"):
            ok, why = False, ("复观结论属于旧请求 %s（当前 %s）"
                              % (ver.get("parent_request_id"), req.get("request_id")))
        elif ver.get("reg_version") != rt.auth.reg_version:
            ok, why = False, "复观结论的配准版本已过期"
        elif float(ver.get("evidence_capture_wall") or 0.0) <= \
                float(req.get("after_wall") or 0.0):
            ok, why = False, ("复观证据采集于 %.3f s，不晚于请求 %.3f s"
                              % (float(ver.get("evidence_capture_wall") or 0.0),
                                 float(req.get("after_wall") or 0.0)))
        elif not ctl._recheck_fresh(ver)[0]:
            # 任务文本是"稳定后再采一次双视角观测"。复观若发生在进入保持之前，
            # 它复核的是运动中的位姿，不能算这次稳定的证据。
            ok, why = False, ctl._recheck_fresh(ver)[1]
    return ok, why


# ───────────────────────────── 指标 ───────────────────────────── #
def metrics(ctl):
    """术式报的任务指标。核心只负责把它们原样落盘。"""
    rt = ctl.rt
    out = {"mode": ctl.mode, "procedure": PROC_ID, "procedure_version": PROC_VERSION}
    if ctl.mode in ("align_recheck", "align_hold"):
        out["alignment"] = {"follow_final_mm": getattr(rt, "last_dist_mm", None),
                            "axis_final_deg": getattr(rt, "last_ang_deg", None)}
    if ctl.mode == "tunnel_sim":
        st = rt.track_state()
        # ★ 三个阶段三个数，别混成一个（审查 P2-14）：
        #   reached_*  = 达靶那一刻的实测值与横向偏差
        #   depth_mm   = 运行结束时的轴向坐标（撤回之后是负值）
        #   withdraw_* = 撤回结束时的轴向坐标
        _snap = getattr(rt, "reached_snapshot", None) or {}
        out["tunnel"] = {
            "depth_mm": None if st is None else st["s_mm"],
            "lateral_mm": None if st is None else st["r_mm"],
            "plan_mm": None if st is None else st["plan_mm"],
            "reached_depth_mm": _snap.get("s_mm"),
            "reached_lateral_mm": _snap.get("r_mm"),
            "reached_wall": _snap.get("wall"),
            "withdraw_final_mm": (None if st is None or not _snap else st["s_mm"]),
            "entry_proof": (rt.entry_proof or {}).get("request_id"),
            "entry_proof_consumed": bool((rt.entry_proof or {}).get("consumed")),
            "reached_target": bool(getattr(rt, "reached_target", False)),
        }
    return out


# ───────────────────────────── 病例 ───────────────────────────── #
def load_case(cfg_path, plan_id=""):
    """ACL 病例就是一个 CT 计划：入口 + 方向 + 隧道长度 + 四个标识物。"""
    return CP.load(cfg_path, plan_id=plan_id)


# ───────────────────────────── 术式定义 ───────────────────────────── #
def build(mode="align_recheck"):
    mode = norm_mode(mode)
    allow = MODE_ACTIONS[mode]
    return P.ProcedureDef(
        id=PROC_ID, version=PROC_VERSION, mode=mode,
        text=("ACL 骨隧道：术中对齐到 CT 计划轴线，稳定后取证；"
              "需要时沿轴线定位入口、进给到计划深度并受控撤回。"),
        actions=tuple(a for a in ACTIONS if a.name in allow),
        required_nodes=REQUIRED[mode],
        goal_actions=("DONE",),
        roles={"orchestrator_extra":
               "本次术式为 ACL（%s）。NEVER 把 HOLD 当成达靶；"
               "FEED/WITHDRAW 只在 tunnel_sim 模式下出现。" % mode},
        evidence_rules={"recheck": "single_batch_fresh_after_request",
                        "done": "recheck_verified_and_in_band"},
        # 隧道不走实时复观门控：它的证据由一次性入口凭证承担（见 terminal）。
        recheck_gates_live=(mode != "tunnel_sim"),
        reference_flow=lambda fv=1, _m=mode: reference_flow(fv, _m),
        terminal=terminal,
        metrics=metrics,
        load_case=load_case,
    )


def register_all():
    """三个模式各注册一个术式 id：acl:<mode>。"""
    ids = []
    for m in MODES:
        p = build(m)
        p.id = "%s:%s" % (PROC_ID, m)
        P.register(p)
        ids.append(p.id)
    return tuple(ids)
