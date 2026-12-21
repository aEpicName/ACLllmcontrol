# -*- coding: utf-8 -*-
"""复审（H3v1_术式分层复审与修改建议）里每一条阻断项的回归。

这份文件与 `selftest_procedure.py` 的分工：
  * `selftest_procedure` 查**契约与分层**（声明、绑定、病例、终态）；
  * 这里查**执行**：动作真的调到了实现、换点真的只加一次索引、
    凭证真的在提交成功后才消费、错图真的被拒。
评审方明确指出"只测注册或只跑 align_recheck 覆盖不到回归"，
所以这一份里没有一条是"检查源码里有没有某个字符串"。
"""
import sys as _sys_boot
from pathlib import Path as _Path_boot
if str(_Path_boot(__file__).resolve().parent) not in _sys_boot.path:
    _sys_boot.path.insert(0, str(_Path_boot(__file__).resolve().parent))
import _bootstrap as _H4B  # noqa: E402
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

N = {"ok": 0, "bad": 0}
FAILS = []


def ck(name, cond, extra=""):
    if cond:
        N["ok"] += 1
        print("  ok   %s" % name)
    else:
        N["bad"] += 1
        FAILS.append("%s %s" % (name, extra))
        print("  FAIL %s %s" % (name, extra))


def head(t):
    print("== %s" % t)


class _Log(object):
    def __init__(self):
        self.rows = []

    def write(self, event, **kw):
        self.rows.append(dict(kw, event=event))


class _Auth(object):
    def __init__(self):
        self.reg_version = 1
        self.phase = "ALIGN"
        self.released = []

    def release(self, reason, now, source=""):
        self.released.append(reason)
        return True


class _BusStub(object):
    """只提供控制器会用到的那三个入口，不模拟投递与销账。"""

    def resolve_where(self, *a, **kw):
        return 0

    def warn(self, *a, **kw):
        return None

    def open_warns(self):
        return []


def _ctl(cls=None, case=None):
    """造一个只有外壳的控制器：只绑真正要测的方法，其余显式替身。"""
    import h4_controller as R4
    c = object.__new__(R4.H4Controller)
    c.log = _Log()
    c.rt = type("RT", (), {})()
    # 段长补偿入口：不补偿 == 旧行为（补偿本身由 selftest_review4 §10 覆盖）
    c.rt.compensated_step_mm = lambda kind, nom, rem: (min(float(nom), float(rem)), "OFF")
    c.rt.seg_rate = lambda kind: 1.0
    c.rt.log = c.log
    c.rt.auth = _Auth()
    c.rt.case = case
    c.rt.cfg = type("C", (), {"reobserve_budget": 6,
                              "limits": type("L", (), {"max_pose_age_s": 5.0})()})()
    c.rt.last_seg_reject = None
    c.proc_state = {}
    c.node_exec = {}
    # 控制器现在会往总线里开工单（横向偏差闸门）。这里放一份最小替身，
    # 真正的总线行为由 selftest_guard / selftest_warn 覆盖。
    c.bus = _BusStub()
    c.last_recheck_req = None
    c.outcome = None
    c.decisions = []
    return c


# ───────────── §2.1 隧道三个动作必须真的能执行 ───────────── #
def t_tunnel_actions():
    head("§2.1 注册的动作必须真有实现（不能再抛 AttributeError）")
    import h4_controller as R4
    import procedure_acl
    import actions as ACT

    # 1) 类上必须存在这些实现，而不是只有调用点
    for name in ("_ensure_grant", "_entry_step", "_feed_step", "_withdraw_step",
                 "_verify_entry"):
        ck("H4Controller 有 %s" % name, hasattr(R4.H4Controller, name))

    # 2) 绑定后逐条真调：用替身拦截，确认调用链到得了实现
    c = _ctl()
    proc = procedure_acl.build("tunnel_sim")
    tab = ACT.bind(c, proc)
    ck("隧道术式的 9 个动作都绑上了", len(tab.names()) == 9, str(tab.names()))

    calls, seen = [], set()

    def fake_step(nm, nargs=1):
        def _f(*a, **k):
            calls.append(nm)
            seen.add(nm)
        return _f

    # 被调用的实现签名不一致：_grant_align/_hold/_apply_done 只收 now，
    # 其余收 (now) 或 (now, rep)。统一用 *a 接住，避免测试自己报参数错。
    c._entry_step = fake_step("entry")
    c._feed_step = fake_step("feed")
    c._withdraw_step = fake_step("withdraw")
    c._verify_entry = fake_step("verify")
    c._grant_align = fake_step("grant")
    c._hold = fake_step("hold")
    c._request_recheck = fake_step("reobserve")
    c._apply_done = fake_step("done")
    tab = ACT.bind(c, proc)
    _expect = {"ENTRY": "entry", "FEED": "feed", "WITHDRAW": "withdraw",
               "VERIFY": "verify", "ALIGN": "grant", "HOLD": "hold",
               "REOBSERVE": "reobserve", "DONE": "done"}
    for act, want in _expect.items():
        calls.clear()
        found, _ret = tab.run(act, 0.0, {})
        ck("%s 真的调到了 %s" % (act, want), found and want in calls, str(calls))
    ck("ENTRY 落到 _entry_step", "entry" in seen)
    ck("FEED 落到 _feed_step", "feed" in seen)
    ck("WITHDRAW 落到 _withdraw_step", "withdraw" in seen)

    # 3) _ensure_grant 真的能发授权（不再 AttributeError）
    c2 = _ctl()
    c2.rt.pose = type("P", (), {"valid": True, "seq": 1, "age_s": 0.0,
                                "capture_wall": 0.0})()
    c2.rt.cfg = type("C", (), {"limits": type("L", (), {"max_pose_age_s": 5.0})()})()
    c2.rt.last_capture_wall = 0.0
    c2.rt.auth = type("A", (), {})()
    issued = {}

    class _A2(object):
        grant = None
        reg_version = 1

        def new_decision(self, intent, now, pose, cap):
            issued.update(intent)
            self.grant = type("G", (), {"grant_id": 1})()
            return {"ok": True}

    c2.rt.auth = _A2()
    ok = R4.H4Controller._ensure_grant(c2, 0.0, "FEED")
    ck("_ensure_grant 能发授权", bool(ok) and issued.get("phase") == "FEED",
       str(issued))


# ───────────── §2.2 换点动作必须有执行记录才允许推进 ───────────── #
def t_next_gating():
    head("§2.2 只有真的执行过换点，游标才允许走过 NEXT")
    import procedure_survey as S
    case = S.build_case({"frame": "CT", "units": "m",
                         "points": [[0.47, 0.38, 0.44], [0.45, 0.39, 0.45]],
                         "normals": [[-0.77, 0.44, 0.46], [-0.77, 0.44, 0.46]]})
    c = _ctl(case=case)
    proc = S.configure(case)
    ck("按病例定型后仍是双目标图", proc.mode == "multi_target")

    # 未执行换点时，succ_next 必须报"进行中"（None），不能报成功
    ck("未执行换点时 succ_next = None", S.succ_next(c, 0.0) is None)
    S.act_next(c, 0.0, {})
    ck("执行换点后索引 +1", case.idx == 1, str(case.idx))
    ck("换点后 succ_next = True", S.succ_next(c, 0.0) is True)
    ck("换点事件写出了 to_index",
       any(r.get("event") == "SURVEY_NEXT" and r.get("to_index") == 1
           for r in c.log.rows))
    # 最后一个目标不允许再换点（再推就会越界，targets_ct 返回空）
    ck("最后一个目标不能再换点", S.act_next(c, 0.0, {}) is None and case.idx == 1)


# ───────────── §2.3 目标数与证据归属 ───────────── #
def t_survey_targets():
    head("§2.3 目标数、索引与证据归属")
    import procedure_survey as S

    for n in (1, 2, 3):
        case = S.build_case({"frame": "CT", "units": "m",
                             "points": [[0.4 + 0.02 * i, 0.42, 0.44]
                                        for i in range(n)],
                             "normals": [[-0.77, 0.44, 0.46]] * n})
        proc = S.configure(case)
        ck("n=%d 病例就绪" % n, case.ready, str(case.issues))
        ck("n=%d 参考图有 %d 个 next" % (n, n - 1),
           sum(1 for x in proc.reference_flow(1).nodes
               if x.get("action") == "NEXT") == n - 1)
        # 走完图里全部换点：索引必须停在 n-1，而不是 n
        for _ in range(n - 1):
            case.advance()
        ck("n=%d 走完后 idx = n-1 且 all_visited" % n,
           case.idx == n - 1 and case.all_visited(), "%d/%d" % (case.idx, n))
        ck("n=%d 走完后 targets_ct 仍给出目标" % n,
           case.targets_ct()["entry"] is not None)

    # 证据归属：同一份 verified 不能算到两个目标头上
    case = S.build_case({"frame": "CT", "units": "m",
                         "points": [[0.47, 0.38, 0.44], [0.45, 0.39, 0.45]],
                         "normals": [[-0.77, 0.44, 0.46]] * 2})
    c = _ctl(case=case)
    c.rt.recheck = {"done": True,
                    "verified": {"parent_request_id": "req-1", "reg_version": 1,
                                 "evidence_capture_wall": 12.0,
                                 "evidence_batch_id": "batch-001"}}
    c.proc_state["capture_req"] = {"idx": 0, "request_id": "req-1"}
    ck("目标 0 取证成功", S.succ_capture(c, 0.0) is True)
    ck("再查询不会重复记账", S.succ_capture(c, 0.0) is None)
    c.proc_state["capture_req"] = {"idx": 1, "request_id": "req-1"}
    c.rt.case.idx = 1
    S.succ_capture(c, 0.0)
    cap = c.proc_state["captured"]
    ck("两个目标各自记了自己的批次",
       cap[0]["batch_id"] == "batch-001" and cap[1]["batch_id"] == "batch-001")
    proc = S.configure(case)
    ok, why = proc.terminal(c)
    ck("两目标共用同一批证据 ⇒ 终态拒绝", (not ok) and "共享" in why, why)

    # 换成两批独立证据才通过
    c.proc_state["captured"][1]["batch_id"] = "batch-002"
    c.proc_state["captured"][1]["evidence_ids"] = ["batch-002"]
    ok, why = proc.terminal(c)
    ck("两批独立证据 ⇒ 终态通过", ok, why)


# ───────────── §2.4 进给凭证 ───────────── #
def t_feed_proof():
    head("§2.4 入口凭证只在首段提交成功后消费，连续多段不算复用")
    import h4_controller as R4

    c = _ctl()
    c.rt.cfg = type("C", (), {"limits": type("L", (), {
        "depth_tol_mm": 0.5, "feed_brake_margin_mm": 2.0, "feed_seg_mm": 10.0,
        "lateral_tol_mm": 1.0, "withdraw_tol_mm": 2.0,
        # 朝向判据的容差与 follow 同源（复审第四轮 §3）
        "follow_tol_deg": 5.0})(),
        "target_update": "follow"})()
    # 器械轴与计划轴同向：本用例只关心凭证消费，不关心朝向
    c.rt.execu = type("E", (), {"tip": lambda self=None: np.zeros(3),
                                "tip_axis": lambda self=None: np.array([0.0, 0.0, 1.0])})()
    c.rt.dir_world_to_base = lambda d: (np.asarray(d, float)
                                        / (np.linalg.norm(np.asarray(d, float)) or 1.0), "")
    c.rt.pose = type("P", (), {"valid": True, "R": np.eye(3), "x": np.zeros(3),
                               "seq": 1, "age_s": 0.0, "capture_wall": 0.0})()
    st = {"s_mm": 0.0, "r_mm": 0.1, "plan_mm": 30.0,
          "entry_B": np.zeros(3), "dir_B": np.array([0.0, 0.0, 1.0])}
    c.rt.track_state = lambda: st
    c.rt.entry_proof = {"request_id": "req-1", "consumed": False}
    c.rt.reached_target = False
    c._ensure_grant = lambda now, ph: True
    c._hold = lambda now, why: None

    results = []

    def fake_submit(p, d, pose, now, kind="align", feed_mm=0.0, speed_mm_s=None):
        return results.pop(0) if results else None

    c.rt._submit_and_run = fake_submit
    c.rt.last_seg_reject = None

    # 首段被拒：凭证不能消费
    results.append(None)
    R4.H4Controller._feed_step(c, 0.0)
    ck("首段被拒后 consumed 仍为假", c.rt.entry_proof["consumed"] is False)
    ck("首段被拒写了 FEED_SUBMIT_REJECTED",
       any(r.get("event") == "FEED_SUBMIT_REJECTED" for r in c.log.rows))

    # 首段成功：消费一次
    results.append({"completed": True})
    st["s_mm"] = 0.0
    R4.H4Controller._feed_step(c, 1.0)
    ck("首段成功后消费一次", c.rt.entry_proof["consumed"] is True
       and c.rt.entry_proof.get("n_consume") == 1)
    ck("开了一个进给会话", bool(c.rt.entry_proof.get("session_id")))

    # 同一会话的第二段：不再消费
    results.append({"completed": True})
    st["s_mm"] = 10.0
    R4.H4Controller._feed_step(c, 2.0)
    ck("同一会话第二段不重复消费", c.rt.entry_proof.get("n_consume") == 1,
       str(c.rt.entry_proof.get("n_consume")))

    # 合规检查不应因此要求停机
    c.audits = []
    c.audit_n = 0
    c.rt.auth.stop_latched = lambda: False
    c.rt.auth.grant = None
    c.last_recheck_req = {"request_id": "req-1"}
    c.rt.recheck = {"verified": {"parent_request_id": "req-1"}}
    c._request_stop = lambda now, r, s: setattr(c, "stop_called", True)
    c.stop_called = False
    R4.H4Controller._compliance_check(c, 3.0, "FEED", {})
    ck("连续两段不触发 A2 停机", not c.stop_called,
       str(c.audits[-1].get("problems") if c.audits else None))


# ───────────── §3 规划器：错图必须被拒 ───────────── #
def t_planner():
    head("§3 规划器拿术式的必需阶段，只有终点的图被拒")
    import json
    import h6_planner as PL
    import procedure_survey as S

    proc = S.build(2)
    ck("survey 声明了 8 个必需节点", len(proc.required_nodes) == 8)

    def sender(factory):
        def _send(body, **kw):
            text = json.dumps(factory())
            return {"_raw_text": text}, {"stub": True}
        return _send

    only_done = {"entry": "done", "goal": "done",
                 "nodes": [{"id": "done", "action": "DONE", "pre": [],
                            "on_success": "", "on_fail": ""}]}
    p, _meta, err = PL.plan(None, {"task_id": "multi_target"}, None, None,
                            proc.action_names(), required=proc.required_nodes,
                            send=sender(lambda: only_done))
    ck("只有 DONE 的图被拒", p is None and err and "PLAN_INVALID" in err, str(err))

    # 同一张图、required 传空 ⇒ 旧行为会放过它；现在直接拒（不许没有必需阶段）
    p2, _m2, err2 = PL.plan(None, {"task_id": "multi_target"}, None, None,
                            proc.action_names(), required=(),
                            send=sender(lambda: only_done))
    ck("术式没声明必需阶段 ⇒ 规划直接拒",
       p2 is None and "NO_REQUIRED_NODES" in str(err2), str(err2))


# ───────────── §3 病例输入的坏值 ───────────── #
def t_case_inputs():
    head("§3 病例：NaN 点 / 单位 / 显式零退距")
    import procedure_survey as S

    nan_case = {"frame": "CT", "units": "m",
                "points": [[float("nan"), 0.42, 0.44]],
                "normals": [[-0.77, 0.44, 0.46]]}
    ck("NaN 目标点 ⇒ 未就绪", not S.build_case(nan_case).ready,
       str(S.build_case(nan_case).issues))
    mm = {"frame": "CT", "units": "mm", "points": [[470, 380, 440]],
          "normals": [[-0.77, 0.44, 0.46]]}
    ck("units=mm ⇒ 未就绪", not S.build_case(mm).ready,
       str(S.build_case(mm).issues))
    zero = {"frame": "CT", "units": "m", "approach_m": 0,
            "points": [[0.47, 0.38, 0.44]], "normals": [[-0.77, 0.44, 0.46]]}
    cz = S.build_case(zero)
    ck("显式 approach_m=0 不被静默改成 0.05",
       cz.approach_m == 0.0 or (not cz.ready), "approach=%s ready=%s"
       % (cz.approach_m, cz.ready))


DATA = {"tunnel": t_tunnel_actions, "next": t_next_gating,
        "targets": t_survey_targets, "feed": t_feed_proof,
        "planner": t_planner, "inputs": t_case_inputs}


def main():
    only = sys.argv[1:] or list(DATA)
    for key in only:
        try:
            DATA[key]()
        except Exception as exc:
            import traceback
            N["bad"] += 1
            FAILS.append("%s 抛异常 %s: %s" % (key, type(exc).__name__, exc))
            print("  FAIL %s 抛异常" % key)
            traceback.print_exc()
    print("=" * 56)
    if N["bad"]:
        print("FAILED %d / %d" % (N["bad"], N["ok"] + N["bad"]))
        for f in FAILS:
            print("  - %s" % f)
        return 1
    print("ALL PASS（%d 条断言）" % N["ok"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
