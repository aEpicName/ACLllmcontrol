# -*- coding: utf-8 -*-
"""术式包：真实临床双隧道解剖 ACL 重建（胫骨隧道 + 独立股骨隧道）。

特点（完全不侵入既有 `procedure_acl.py` 与 `selftest_procedure.py` 边界）：
1. 独立注册术式 id：`acl:dual_tunnel`；
2. 完整覆盖真实 ACL 双隧道全流程：
   - 阶段一（胫骨骨隧道 `tibia`，深度 ~26 mm）：
     `align_t1 → hold_t1 → entry_t1 → verify_t1 → feed_t1 → withdraw_intra_t1 → withdraw_t1`
   - 跨隧道安全转移（`switch_tunnel` → `NEXT_TUNNEL`）：
     切换病例活动隧道至股骨隧道，基于现场双骨光学位姿（`pose_femur` + `pose_tibia`）
     规划无碰安全避障弧线绕过病人膝关节，经高层 LLM 授权后执行骨外对齐
   - 阶段二（股骨骨隧道 `femur`，深度 ~36 mm，与胫骨隧道呈 37° 独立解剖夹角）：
     `align_t2 → hold_t2 → entry_t2 → verify_t2 → feed_t2 → withdraw_intra_t2 → withdraw_t2 → done`
3. 终态 `terminal()` 严格核验**两条隧道全部达靶且全部受控撤回至骨外接近点**，缺一不可。
"""
import h6_case_plan as CP
import h6_workflow as WF
import procedure as P
import procedure_acl as PA

PROC_ID = "acl:dual_tunnel"
PROC_VERSION = 1

_NEXT_TUNNEL = (
    "NEXT_TUNNEL", "-", "", "next_tunnel", "tunnel_switched",
    "none", (),
    "完成当前骨隧道并撤回骨外后，切换至下一条解剖骨隧道并规划无碰避障转移路径",
    True,
)

ACTIONS = PA.ACTIONS + (P.ActionSpec(*_NEXT_TUNNEL),)

ALLOWED = (
    "ALIGN", "HOLD", "REOBSERVE", "VERIFY", "ENTRY",
    "FEED", "WITHDRAW", "NEXT_TUNNEL", "DONE", "REVIEW",
)

REQUIRED = (
    "align_t1", "hold_t1", "entry_t1", "verify_t1", "feed_t1", "withdraw_t1",
    "switch_tunnel",
    "align_t2", "hold_t2", "entry_t2", "verify_t2", "feed_t2", "withdraw_t2",
    "done",
)


def reference_flow(flow_version=1):
    """标准双隧道 ACL 参考阶段图（骨外/边界/骨内三区分离 + 跨隧道避障转移）。"""
    nodes = [
        # ── 隧道 1：胫骨隧道（tibia） ──
        {"id": "align_t1", "action": "ALIGN", "zone": "extra_bone",
         "seg_mm": 25.0, "auto_continue": True, "max_segs": 10,
         "pre": [], "on_success": "hold_t1", "on_fail": "align_t1", "budget": 25},
        {"id": "hold_t1", "action": "HOLD", "zone": "extra_bone",
         "pre": ["align_t1"], "on_success": "entry_t1", "on_fail": "reob_t1", "budget": 6},
        {"id": "entry_t1", "action": "ENTRY", "zone": "extra_bone",
         "seg_mm": 20.0, "auto_continue": True, "max_segs": 10,
         "pre": ["hold_t1"], "on_success": "verify_t1", "on_fail": "reob_t1", "budget": 6},
        {"id": "verify_t1", "action": "VERIFY", "zone": "boundary",
         "auto_continue": False,
         "pre": ["entry_t1"], "on_success": "feed_t1", "on_fail": "reob_t1", "budget": 6},
        {"id": "feed_t1", "action": "FEED", "zone": "intra_bone",
         "seg_mm": 10.0, "auto_continue": False,
         "pre": ["verify_t1"], "on_success": "withdraw_intra_t1", "on_fail": "hold_t1", "budget": 10},
        {"id": "withdraw_intra_t1", "action": "WITHDRAW", "zone": "intra_bone",
         "stop_at_s_mm": 0.0, "seg_mm": 10.0, "auto_continue": True, "max_segs": 8,
         "pre": ["feed_t1"], "on_success": "withdraw_t1", "on_fail": "hold_t1", "budget": 6},
        {"id": "withdraw_t1", "action": "WITHDRAW", "zone": "extra_bone",
         "seg_mm": 20.0, "auto_continue": True, "max_segs": 10,
         "pre": ["withdraw_intra_t1"], "on_success": "switch_tunnel", "on_fail": "hold_t1", "budget": 6},
        {"id": "reob_t1", "action": "REOBSERVE", "zone": "extra_bone",
         "pre": [], "on_success": "align_t1", "on_fail": "hold_t1", "budget": 6},

        # ── 跨隧道安全切换（tibia → femur） ──
        {"id": "switch_tunnel", "action": "NEXT_TUNNEL", "zone": "extra_bone",
         "auto_continue": False,
         "pre": ["withdraw_t1"], "on_success": "align_t2", "on_fail": "switch_tunnel", "budget": 4},

        # ── 隧道 2：股骨隧道（femur） ──
        {"id": "align_t2", "action": "ALIGN", "zone": "extra_bone",
         "seg_mm": 25.0, "auto_continue": True, "max_segs": 12,
         "pre": ["switch_tunnel"], "on_success": "hold_t2", "on_fail": "align_t2", "budget": 25},
        {"id": "hold_t2", "action": "HOLD", "zone": "extra_bone",
         "pre": ["align_t2"], "on_success": "entry_t2", "on_fail": "reob_t2", "budget": 6},
        {"id": "entry_t2", "action": "ENTRY", "zone": "extra_bone",
         "seg_mm": 20.0, "auto_continue": True, "max_segs": 10,
         "pre": ["hold_t2"], "on_success": "verify_t2", "on_fail": "reob_t2", "budget": 6},
        {"id": "verify_t2", "action": "VERIFY", "zone": "boundary",
         "auto_continue": False,
         "pre": ["entry_t2"], "on_success": "feed_t2", "on_fail": "reob_t2", "budget": 6},
        {"id": "feed_t2", "action": "FEED", "zone": "intra_bone",
         "seg_mm": 10.0, "auto_continue": False,
         "pre": ["verify_t2"], "on_success": "withdraw_intra_t2", "on_fail": "hold_t2", "budget": 10},
        {"id": "withdraw_intra_t2", "action": "WITHDRAW", "zone": "intra_bone",
         "stop_at_s_mm": 0.0, "seg_mm": 10.0, "auto_continue": True, "max_segs": 8,
         "pre": ["feed_t2"], "on_success": "withdraw_t2", "on_fail": "hold_t2", "budget": 6},
        {"id": "withdraw_t2", "action": "WITHDRAW", "zone": "extra_bone",
         "seg_mm": 20.0, "auto_continue": True, "max_segs": 10,
         "pre": ["withdraw_intra_t2"], "on_success": "done", "on_fail": "hold_t2", "budget": 6},
        {"id": "reob_t2", "action": "REOBSERVE", "zone": "extra_bone",
         "pre": ["switch_tunnel"], "on_success": "align_t2", "on_fail": "hold_t2", "budget": 6},

        {"id": "done", "action": "DONE", "zone": "extra_bone",
         "pre": ["withdraw_t2"], "on_success": "", "on_fail": "done", "budget": 3},
    ]
    return WF.WorkflowPlan(nodes=nodes, entry="align_t1", goal="done",
                           flow_version=flow_version, source="rules",
                           note="双隧道 ACL：胫骨隧道 → 避障切换 → 股骨隧道")


def terminal(ctl):
    """终态判据：全部隧道均已完成达靶并撤回骨外接近点。"""
    rt = ctl.rt
    n_tot = rt.case.n_tunnels() if hasattr(rt.case, "n_tunnels") else 1
    completed = list(getattr(rt, "completed_tunnels", None) or [])
    # 当前最后一条隧道也在终态核验
    st = rt.track_state()
    lim = rt.cfg.limits
    appr_mm = float(rt.case.approach_m) * 1000.0
    if rt.case.has_more_tunnels():
        return False, "尚有未完成骨隧道（当前 %d/%d）" % (rt.case.cur_tunnel_idx + 1, n_tot)
    if len(completed) < max(0, n_tot - 1):
        return False, "前置隧道未记录完成（已完成 %d，需 %d）" % (len(completed), n_tot - 1)
    if st is None:
        return False, "没有当前隧道轨道状态"
    if not rt.reached_target:
        return False, "当前隧道尚未达到计划深度（s=%.2f mm）" % st["s_mm"]
    if not (rt.entry_proof or {}).get("consumed"):
        return False, "当前隧道入口凭证未消费"
    if st["s_mm"] > -appr_mm + float(lim.withdraw_tol_mm):
        return False, "当前隧道尚未撤回至骨外接近点（s=%.2f mm）" % st["s_mm"]
    if st["r_mm"] > float(lim.lateral_tol_mm):
        return False, "当前隧道横向偏差 %.2f mm 超限" % st["r_mm"]
    rt.log.write("DUAL_TUNNEL_VERDICT", source="runtime",
                 n_tunnels=n_tot,
                 prior_completed=[c.get("id") for c in completed],
                 final_tunnel=(rt.case.active_tunnel() or {}).get("id"),
                 depth_mm=st["s_mm"], lateral_mm=st["r_mm"])
    return True, "双隧道（胫骨+股骨）全部达靶并受控撤回"


def metrics(ctl):
    rt = ctl.rt
    st = rt.track_state()
    _snap = getattr(rt, "reached_snapshot", None) or {}
    cur_t = rt.case.active_tunnel() if hasattr(rt.case, "active_tunnel") else None
    completed = list(getattr(rt, "completed_tunnels", None) or [])
    return {
        "mode": "dual_tunnel",
        "procedure": PROC_ID,
        "procedure_version": PROC_VERSION,
        "n_tunnels_planned": rt.case.n_tunnels() if hasattr(rt.case, "n_tunnels") else 1,
        "tunnels_completed": completed,
        "active_tunnel": (cur_t.get("id") if cur_t else "default"),
        "tunnel": {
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
        },
    }


def load_case(cfg_path, plan_id=""):
    return CP.load(cfg_path, plan_id=plan_id)


def build():
    return P.ProcedureDef(
        id=PROC_ID,
        version=PROC_VERSION,
        mode="dual_tunnel",
        text=("双隧道解剖 ACL 重建：先完成胫骨骨隧道（避障对齐→保持→入口定位→入口复核→"
              "骨内分段进给→分阶段撤回），再跨骨无碰切换至独立股骨骨隧道并完成穿刺与撤回。"),
        actions=tuple(a for a in ACTIONS if a.name in ALLOWED),
        required_nodes=REQUIRED,
        goal_actions=("DONE",),
        roles={
            "orchestrator_extra": (
                "本次术式为真实临床双隧道 ACL 重建（胫骨隧道 + 股骨隧道）。"
                "对齐与跨隧道切换阶段由底层避障算法规划无碰路径、经你授权执行；"
                "高频底层监测发现患者腿动/屈膝角变化或间隙过近时会拉响安灯（governance.open_andon）"
                "并附带候选避障重规划方案，请结合现场观测授权重对齐或安全动作。"
            ),
        },
        evidence_rules={"recheck": "single_batch_fresh_after_request",
                        "done": "dual_tunnel_all_reached_and_withdrawn"},
        recheck_gates_live=False,
        reference_flow=lambda fv=1: reference_flow(fv),
        terminal=terminal,
        metrics=metrics,
        load_case=load_case,
    )


def register():
    p = build()
    P.register(p)
    return p.id
