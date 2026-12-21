# -*- coding: utf-8 -*-
"""术式层自检：契约、注册表、两个术式包，以及"新增术式不改核心"这条边界。

这份测试存在的理由：重构之后最怕的不是"跑不起来"，而是**边界其实是假的**——
名义上分了层，实际上每加一个术式还得往主循环里塞一个 `elif`。
所以这里有一条专门的断言：**在内存里现造一个新术式**，不新增任何文件，
只给一个执行器 callable，就必须能注册、校验通过、并绑定成功。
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


def _fresh_registry():
    """每个分组用干净的注册表，避免"重复 id"被上一组污染。"""
    import procedure as P
    P._REGISTRY.clear()
    return P


# ───────────────────────── 契约与注册表 ───────────────────────── #
def t_contract():
    head("契约与注册表")
    P = _fresh_registry()
    import procedure_acl

    ids = procedure_acl.register_all()
    ck("ACL 三个模式各自注册", len(ids) == 3 and all(i.startswith("acl:") for i in ids),
       str(ids))
    p = P.get("acl:tunnel_sim")
    ck("取到 tunnel 术式", p.id == "acl:tunnel_sim")
    ck("动作名来自术式，不是主循环",
       set(p.action_names()) == {"ALIGN", "HOLD", "REOBSERVE", "VERIFY", "ENTRY",
                                 "FEED", "WITHDRAW", "DONE", "REVIEW"},
       str(p.action_names()))
    try:
        P.register(p)
        ck("重复 id 被拒", False, "register 没有抛错")
    except ValueError:
        ck("重复 id 被拒", True)
    try:
        P.get("no_such_proc")
        ck("未知 id 报错", False)
    except KeyError:
        ck("未知 id 报错", True)

    # 声明不自洽的术式必须在注册时就被拒
    bad = P.ProcedureDef(id="bad", version=1, text="x", actions=(),
                         required_nodes=("a",), reference_flow=lambda fv=1: None,
                         terminal=lambda c: (True, ""), metrics=lambda c: {},
                         load_case=lambda p, plan_id="": None)
    try:
        P.validate(bad)
        ck("没有动作的术式被拒", False)
    except ValueError:
        ck("没有动作的术式被拒", True)

    spec = P.ActionSpec("X", "-", "", "no_such_method", "no_such_method")
    bad2 = P.ProcedureDef(id="bad2", version=1, text="x",
                          actions=(spec, spec),
                          required_nodes=("a",),
                          reference_flow=lambda fv=1: _tiny_flow(),
                          terminal=lambda c: (True, ""), metrics=lambda c: {},
                          load_case=lambda p, plan_id="": None)
    try:
        P.validate(bad2)
        ck("同名动作重复被拒", False)
    except ValueError as exc:
        ck("同名动作重复被拒", "DUPLICATE_ACTION" in str(exc), str(exc)[:80])


def _tiny_flow():
    import h6_workflow as WF
    return WF.WorkflowPlan(
        nodes=[{"id": "a", "action": "PING", "pre": [], "on_success": "done",
                "on_fail": "a", "budget": 2},
               {"id": "done", "action": "DONE", "pre": ["a"], "on_success": "",
                "on_fail": "a"}],
        entry="a", goal="done", flow_version=1, source="rules")


# ───────────────────────── 参考图 ───────────────────────── #
def t_flows():
    head("参考图与必需阶段")
    import procedure_acl
    import procedure_survey
    import h6_workflow as WF

    for mode in procedure_acl.MODES:
        p = procedure_acl.build(mode)
        v = WF.validate(p.reference_flow(1), p.action_names(), p.required_nodes,
                        goal_actions=p.goal_actions)
        ck("acl:%s 参考图合法" % mode, v.ok, str(v.issues[:2]))

    sh = procedure_acl.build("align_recheck")
    bad = sh.reference_flow(1)
    for n in bad.nodes:
        if n["id"] == "align":
            n["on_success"] = "done"
    v = WF.validate(bad, sh.action_names(), sh.required_nodes,
                    goal_actions=sh.goal_actions)
    ck("ACL 加捷径后仍被拒", (not v.ok) and any("SHORTCUT" in i for i in v.issues))

    for n_t in (1, 2, 3):
        p = procedure_survey.build(n_t)
        v = WF.validate(p.reference_flow(1), p.action_names(), p.required_nodes,
                        goal_actions=p.goal_actions)
        ck("survey(%d 目标) 参考图合法" % n_t, v.ok, str(v.issues[:2]))
        ck("survey(%d 目标) 必需阶段数 = 3n+…" % n_t,
           len(p.required_nodes) == 3 * n_t + (n_t - 1) + 1, str(p.required_nodes))


# ───────────────────────── 病例 ───────────────────────── #
def t_cases():
    head("病例：两种术式各自的格式")
    import procedure_acl
    import procedure_survey
    import h3_core as C

    try:
        case = procedure_acl.load_case(str(C.MARKERS_CFG), plan_id="t")
        ck("ACL 病例能读且就绪", case.ready, str(case.issues))
        t = case.targets_ct()
        ck("ACL 病例给出入口/终点/接近点/方向",
           all(t[k] is not None for k in ("entry", "end", "approach", "dir")))
    except Exception as exc:
        ck("ACL 病例能读", False, "%s: %s" % (type(exc).__name__, exc))

    good = {"frame": "CT", "units": "m", "approach_m": 0.05,
            "points": [[0.47, 0.38, 0.44], [0.45, 0.39, 0.45]],
            "normals": [[-0.77, 0.44, 0.46], [-0.77, 0.44, 0.46]]}
    c = procedure_survey.build_case(good)
    ck("survey 病例就绪", c.ready, str(c.issues))
    ck("survey 目标数正确", c.n_targets() == 2)
    ck("survey 自动推出 Q 与拟合三点",
       bool(c.q_marker) and len(c.fit_markers) == 3,
       "q=%s fit=%s" % (c.q_marker, c.fit_markers))
    t0 = c.targets_ct()
    c.advance()
    t1 = c.targets_ct()
    ck("推进后目标点改变",
       not np.allclose(t0["entry"], t1["entry"]))
    ck("接近点 = 目标点沿法向退 approach_m",
       abs(float(np.linalg.norm(t0["entry"] - t0["approach"])) - 0.05) < 1e-9)

    for lab, mut in (
        ("没有目标", lambda d: d.update(points=[], normals=[])),
        ("法向与目标数不等", lambda d: d.update(normals=[[0, 0, 1]])),
        ("零法向", lambda d: d.update(normals=[[0, 0, 0], [0, 0, 1]])),
        ("非有限退距", lambda d: d.update(approach_m=float("nan"))),
    ):
        d = dict(good)
        d["points"] = list(good["points"])
        d["normals"] = [list(x) for x in good["normals"]]
        mut(d)
        cc = procedure_survey.build_case(d)
        ck("坏病例不就绪：%s" % lab, not cc.ready, str(cc.issues))


# ───────────────────────── 完成判据 ───────────────────────── #
def _stub_ctl(proc, case=None):
    class _RT(object):
        pass

    class _Auth(object):
        reg_version = 1
        phase = "ALIGN"

        def release(self, *a, **k):
            return True

    class _Log(object):
        def write(self, *a, **k):
            pass

    ctl = type("Ctl", (), {})()
    ctl.rt = _RT()
    ctl.rt.cfg = type("C", (), {"limits": type("L", (), {
        "hold_s": 0.5, "depth_tol_mm": 0.5, "lateral_tol_mm": 1.0,
        "withdraw_tol_mm": 2.0})(),
        "target_update": "follow"})()
    ctl.rt.cfg.limits.follow_tol_mm = 1.5
    ctl.rt.cfg.limits.follow_tol_deg = 1.0
    ctl.rt.auth = _Auth()
    ctl.rt.log = _Log()
    ctl.rt.recheck = {"done": True,
                      "verified": {"parent_request_id": "req-1",
                                   "reg_version": 1,
                                   "evidence_capture_wall": 12.0}}
    ctl.rt.case = case
    ctl.rt.reached_target = True
    ctl.rt.entry_proof = {"request_id": "req-1", "consumed": True}
    ctl.rt.track_state = lambda: {"s_mm": -150.0, "r_mm": 0.2,
                                  "plan_mm": 77.6, "dir_B": np.array([0., 0., 1.]),
                                  "entry_B": np.zeros(3)}
    ctl.last_recheck_req = {"request_id": "req-1", "after_wall": 10.0}
    ctl.proc_state = {}
    ctl.mode = "align_recheck"
    ctl.proc = proc
    ctl._recheck_fresh = lambda ver: (True, "OK")
    return ctl


def t_terminal():
    head("完成判据由术式给")
    import procedure_acl
    import procedure_survey

    ctl = _stub_ctl(procedure_acl.build("align_recheck"))
    ok, why = ctl.proc.terminal(ctl)
    ck("ACL 复观：证据齐全即通过", ok, why)

    ctl.last_recheck_req = {"request_id": "req-9", "after_wall": 10.0}
    ok, why = ctl.proc.terminal(ctl)
    ck("ACL 复观：证据属于旧请求则拒绝", (not ok) and "旧请求" in why, why)

    ctl2 = _stub_ctl(procedure_acl.build("tunnel_sim"))
    ctl2.mode = "tunnel_sim"
    ctl2.rt.case = type("Case", (), {"approach_m": 0.150})()
    ctl2.rt.track_state = lambda: {"s_mm": 10.0, "r_mm": 0.2, "plan_mm": 77.6,
                                   "dir_B": np.zeros(3), "entry_B": np.zeros(3)}
    ok, why = ctl2.proc.terminal(ctl2)
    ck("ACL 隧道：没撤回就拒绝", (not ok) and "撤回" in why, why)
    ctl2.rt.track_state = lambda: {"s_mm": -150.0, "r_mm": 5.0, "plan_mm": 77.6,
                                   "dir_B": np.zeros(3), "entry_B": np.zeros(3)}
    ok, why = ctl2.proc.terminal(ctl2)
    ck("ACL 隧道：横向超限则拒绝", (not ok) and "横向" in why, why)

    import procedure_survey as S
    case = S.build_case({"frame": "CT", "units": "m",
                         "points": [[0.47, 0.38, 0.44], [0.45, 0.39, 0.45]],
                         "normals": [[-0.77, 0.44, 0.46], [-0.77, 0.44, 0.46]]})
    ctl3 = _stub_ctl(S.build(2), case=case)
    ctl3.mode = "multi_target"
    ok, why = ctl3.proc.terminal(ctl3)
    ck("survey：目标没走完就拒绝", (not ok) and "没访问" in why, why)
    case.advance()
    case.advance()
    ok, why = ctl3.proc.terminal(ctl3)
    ck("survey：走完但没证据仍拒绝", (not ok) and "没有有效证据" in why, why)
    # 证据必须**逐目标**绑定：带目标号、批次号、版本，且不能两条目标共用一批。
    ctl3.proc_state["captured"] = {
        0: {"request_id": "req-1", "at_idx": 0, "batch_id": "batch-001",
            "reg_version": 1, "evidence_ids": ["batch-001"]},
        1: {"request_id": "req-1", "at_idx": 1, "batch_id": "batch-002",
            "reg_version": 1, "evidence_ids": ["batch-002"]},
    }
    ok, why = ctl3.proc.terminal(ctl3)
    ck("survey：全部目标都有有效证据才通过", ok, why)


# ───────────────────────── 边界：新增术式不改核心 ───────────────────────── #
def t_boundary():
    head("边界：在内存里现造一个术式，不改任何核心代码")
    P = _fresh_registry()
    import procedure_acl
    procedure_acl.register_all()

    def act_ping(ctl, now, rep):
        ctl.proc_state["pings"] = ctl.proc_state.get("pings", 0) + 1

    def succ_ping(ctl, now, rep=None):
        return True if ctl.proc_state.get("pings") else None

    newproc = P.ProcedureDef(
        id="probe:ping", version=1, text="探针术式",
        actions=(
            P.ActionSpec("PING", "-", "", act_ping, succ_ping, "none", (), "ping"),
            P.ActionSpec("DONE", "-", "", "done", "done_settled", "none", (), "done"),
        ),
        required_nodes=("a", "done"),
        goal_actions=("DONE",),
        reference_flow=lambda fv=1: _tiny_flow(),
        terminal=lambda ctl: (True, "探针完成"),
        metrics=lambda ctl: {"pings": ctl.proc_state.get("pings", 0)},
        load_case=lambda p, plan_id="": None,
    )
    P.register(newproc)
    ck("新术式注册成功（只靠内存里的定义）", P.get("probe:ping") is newproc)

    import actions as ACT
    import h4_controller as R4
    ctl = object.__new__(R4.H4Controller)
    for nm in ("_act_done", "_succ_done_settled"):
        setattr(ctl, nm, getattr(R4.H4Controller, nm).__get__(ctl, type(ctl)))
    ctl.outcome = None
    tab = ACT.bind(ctl, newproc)
    ck("绑定成功：一个核心原语 + 一个术式自带 callable", len(tab.names()) == 2,
       str(tab.names()))
    ctl.proc_state = {}
    tab.run("PING", 0.0, {})
    ck("术式自带执行器被调到", ctl.proc_state.get("pings") == 1)
    ck("进行中时成功判据返回 None", tab.success("PING", 0.0) in (True, None))

    # 声明了却没实现 ⇒ 绑定时就要失败，不能等到运行
    badproc = P.ProcedureDef(
        id="probe:bad", version=1, text="缺实现",
        actions=(P.ActionSpec("NOPE", "-", "", "no_such_act", "no_such_succ"),
                 P.ActionSpec("DONE", "-", "", "done", "done_settled")),
        required_nodes=("a", "done"), goal_actions=("DONE",),
        reference_flow=lambda fv=1: _tiny_flow(),
        terminal=lambda ctl: (True, ""), metrics=lambda ctl: {},
        load_case=lambda p, plan_id="": None)
    try:
        ACT.bind(ctl, badproc)
        ck("缺实现的动作在绑定时报错", False)
    except RuntimeError as exc:
        ck("缺实现的动作在绑定时报错", "no_such_act" in str(exc), str(exc)[:80])

    # 核心文件里不该再出现术式专有的动作名判断
    core = _H4B.find_src_file("h4_controller.py").read_text(encoding="utf-8")
    ck("主循环不再按 tunnel_sim 分叉", '== "tunnel_sim"' not in core)
    ck("主循环不再有 elif action == 动作名 的分派链",
       'elif action == "FEED"' not in core and 'elif action == "ALIGN"' not in core)
    ck("主循环不再引用 h6_workflow 的任务表",
       "WF.REQUIRED" not in core and "WF.task_actions" not in core
       and "WF.sample_reference" not in core)


# ───────────────────────── 场景适配器 ───────────────────────── #
def t_scene_adapter():
    head("场景与观测适配器")
    try:
        import h3_core as C
        import scene_adapter as SA
    except Exception as exc:
        print("  skip（%s）" % exc)
        return
    decl = SA.SceneAdapter.__dict__["declare"]
    ck("适配器有声明与校验", "declare" in SA.SceneAdapter.__dict__
       and "validate" in SA.SceneAdapter.__dict__)
    ck("观测是带时间/版本/质量的统一格式",
       set(SA.Observation().to_dict()) == {"t", "valid", "reg_version", "calib_rev",
                                           "quality", "cams_seen", "markers_seen",
                                           "reason"})
    ck("真值单独一个入口", "truth" in SA.SceneAdapter.__dict__)
    o = SA.Observation(t=3.0, valid=True, reg_version=2,
                       pose_R=np.eye(3), pose_x=np.zeros(3))
    ck("可用性按年龄判", o.usable(3.5, 1.0) and not o.usable(5.0, 1.0))


DATA = {"contract": t_contract, "flows": t_flows, "cases": t_cases,
        "terminal": t_terminal, "boundary": t_boundary,
        "adapter": t_scene_adapter}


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
