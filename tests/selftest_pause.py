# -*- coding: utf-8 -*-
"""暂停（PAUSE）/ 会诊（CONSULT）/ 恢复（RESUME）的回归。

这三件事是**控制面**的，不属于任何术式：术式说的是"这台手术做什么"，
它们管的是"能不能动"。所以断言分两处：
  · 阶段图：暂停不改游标、不扣预算，暂停期只放行复盘相关动作；
  · 授权层：暂停期一律不签授权；暂停时有段被中止则拒绝恢复。
"""
import sys
from pathlib import Path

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

    def count(self, event):
        return sum(1 for r in self.rows if r["event"] == event)


import sys as _sys_boot
from pathlib import Path as _Path_boot
if str(_Path_boot(__file__).resolve().parent) not in _sys_boot.path:
    _sys_boot.path.insert(0, str(_Path_boot(__file__).resolve().parent))
import _bootstrap as _H4B  # noqa: E402
import h6_workflow as WF

head("阶段图：暂停是控制权，不是流程权")

_f = WF.FlowRunner(WF.sample_reference("align_recheck"))
_al0 = _f.allowed_actions()
ck("P01 未暂停时放行 PAUSE", "PAUSE" in _al0, _al0)
ck("P02 未暂停时不给 RESUME/CONSULT",
   "RESUME" not in _al0 and "CONSULT" not in _al0, _al0)

_cur0 = _f.cur
_used0 = dict(_f.used)
_node, _why = _f.advance("PAUSE", True, count=False)
ck("P03 暂停不移动游标", _f.cur == _cur0 and _why == "CONTROL", (_f.cur, _why))
ck("P04 暂停不扣节点预算", dict(_f.used) == _used0, _f.used)
ck("P05 历史里记成 control",
   _f.history and _f.history[-1][1] == "PAUSE" and _f.history[-1][2] == "control",
   _f.history[-1] if _f.history else None)

_al1 = set(_f.allowed_actions())
ck("P06 暂停后只放行复盘相关动作",
   _al1 == {"REOBSERVE", "CONSULT", "RESUME", "REVIEW"}, sorted(_al1))
ck("P07 暂停期任何运动动作都不出现",
   not ({"ALIGN", "ENTRY", "FEED", "WITHDRAW"} & _al1), sorted(_al1))

_f.advance("CONSULT", True, count=False)
ck("P08 会诊也不推进游标", _f.cur == _cur0, _f.cur)
_f.advance("RESUME", True, count=False)
ck("P09 恢复后又能喊停", "PAUSE" in _f.allowed_actions(), _f.allowed_actions())
ck("P10 恢复后不再给 RESUME", "RESUME" not in _f.allowed_actions())

import h3_auth as A

head("授权层：暂停不签任何运动授权")


def _auth(phase="ALIGN"):
    a = A.Authority(_Log(), max_pose_age_s=9.0, grant_ttl_s=3.0)
    a.phase = phase
    a.grant = type("G", (), {"grant_id": 1, "expires_wall": 99.0, "phase": phase})()
    return a


a = _auth("ALIGN")
a.pause("看不清", 10.0)
ck("P11 暂停后阶段是 PAUSED", a.phase == "PAUSED", a.phase)
ck("P12 暂停撤销了手上的授权", a.grant is None)
ck("P13 暂停不动停机锁（不是出事，是想一想）", a.stop_latched() is False)
ck("P14 暂停留下独立事件", a.log.count("AUTH_PAUSED") == 1, a.log.rows[-1])

r = a.new_decision({"intent_id": "i1", "phase": "ALIGN"}, 11.0, None, 10.5)
ck("P15 暂停期申请运动授权被拒，理由是 PAUSED",
   r.get("ok") is False and r.get("reason") == "PAUSED", r)

ck("P16 恢复回到暂停前的阶段", a.resume(12.0, "想清楚了") is True
   and a.phase == "ALIGN", a.phase)
ck("P17 恢复留下事件", a.log.count("AUTH_RESUMED") == 1)

b = _auth("FEED")
b.pending = type("S", (), {"seg_id": 3})()      # 暂停瞬间有一段在走
b.pause("发现异常", 10.0)
ck("P18 暂停时记下'有段被中止'", getattr(b, "_paused_had_seg", False) is True)
ck("P19 这种情况下拒绝恢复", b.resume(11.0, "继续") is False and b.phase == "LOCKED",
   b.phase)
ck("P20 拒绝恢复有独立事件", b.log.count("AUTH_RESUME_REFUSED") == 1)

head("运行时校验：控制面动作不被当成年术式动作")

import h3_main as M

_rec = {"batch_ids": ["batch-1"], "rev_epoch": 7, "rev_epoch_now": 7,
        "reg_version": 1, "reg_version_now": 1, "expired": False}
_task = {"allow": ["ALIGN", "HOLD", "DONE"], "task_id": "align_recheck"}
for _a in ("PAUSE", "CONSULT", "RESUME"):
    ok, why = M.validate_reply({"action": _a}, _rec, _task, ("fixed_b",))
    ck("P21-%s %s 被接受（不判 UNKNOWN_ACTION）" % (_a, _a), ok, why)

ok, why = M.validate_reply({"action": "FEED"}, _rec, _task, ("fixed_b",))
ck("P22 术式没声明的动作仍被拒", (not ok) and "ACTION_NOT_ALLOWED" in why, why)


head("控制器入口：状态不对时不动手")

import h4_controller as R4C


class _RT(object):
    class cfg(object):
        max_pauses = 1
        pause_max_s = 60.0

    class auth(object):
        phase = "ALIGN"

        def pause(self, why, now, **kw):
            self.phase = "PAUSED"
            return True

        def resume(self, now, why="", **kw):
            return True

        # 这个 stub 是"类当对象用"，所以得用 staticmethod，
        # 否则 rt.auth.stop_latched() 会当成未绑定方法报错。
        stop_latched = staticmethod(lambda: False)

    def __init__(self):
        self.log = _Log()

    clock = None


def _ctl(paused=False, n_pause=0):
    c = R4C.H4Controller.__new__(R4C.H4Controller)
    c.rt = _RT()
    c.paused = paused
    c.n_pause = n_pause
    c.pause_t0 = 10.0
    c.pause_total_s = 0.0
    c.consult = None
    c.n_consult = 0
    c.outcome = None
    c.flow = None
    c.vision_wanted = False
    c.role_jobs = {}
    c.records = {}
    return c


_c = _ctl(paused=False)
_c._apply_consult(12.0, {"roles": ["align"], "reason": "看一下"})
ck("P23 没暂停就要求会诊 → 拒绝",
   any(r["event"] == "R4_CONSULT_REJECTED"
       and r.get("reason") == "NOT_PAUSED" for r in _c.rt.log.rows),
   _c.rt.log.rows)

_c2 = _ctl(paused=False)
_c2._apply_resume(12.0, {})
ck("P24 没暂停就要求恢复 → 忽略",
   any(r["event"] == "R4_RESUME_IGNORED" for r in _c2.rt.log.rows),
   _c2.rt.log.rows)

_c3 = _ctl(paused=False, n_pause=1)          # 上限 1，已经用过
_c3._apply_pause(12.0, {"reason": "再停一下"})
ck("P25 暂停次数用尽 → 直接转人工，不进入暂停",
   _c3.outcome == "review" and _c3.rt.auth.phase == "LOCKED"
   and any(r["event"] == "R4_PAUSE_BUDGET_EXHAUSTED" for r in _c3.rt.log.rows),
   (_c3.outcome, _c3.rt.auth.phase))


head("自查补上的四处：锁下降级 / 授权侧漂移 / 会诊结案 / 暂停冻结推进")

# S1 停机锁下不许把 PAUSE 降级成"可自恢复"
_c5 = _ctl(paused=False)
_c5.rt.auth = type("A", (), {"phase": "LOCKED",
                             "stop_latched": staticmethod(lambda: True)})()
_ok = _c5._apply_pause(12.0, {"reason": "想停一下"})
ck("P26 已停机锁时拒绝暂停（不能降级成可自恢复）",
   _ok is False and _c5.paused is False
   and any(r["event"] == "R4_PAUSE_REJECTED" for r in _c5.rt.log.rows),
   _c5.rt.log.rows)

# S2 授权侧已经不在暂停态（被停机锁/换图推走了）→ 不能冒充恢复
_c6 = _ctl(paused=True)
_c6.flow = WF.FlowRunner(WF.sample_reference("align_recheck"))
_c6.rt.auth = type("A", (), {"phase": "LOCKED",
                             "stop_latched": staticmethod(lambda: False)})()
_ok = _c6._apply_resume(20.0, {})
ck("P27 授权侧漂移时恢复被拒并转人工",
   _ok is False and _c6.outcome == "review"
   and any(r["event"] == "R4_RESUME_REFUSED" and r.get("reason") == "AUTH_NOT_PAUSED"
           for r in _c6.rt.log.rows),
   (_c6.outcome, _c6.rt.log.rows))

# S3 恢复即结案：会诊单不再挂着
_c7 = _ctl(paused=True)
_c7.flow = WF.FlowRunner(WF.sample_reference("align_recheck"))
_c7.rt.auth = type("A", (), {"phase": "PAUSED",
                             "stop_latched": staticmethod(lambda: False),
                             "resume": staticmethod(lambda now, why="", **kw: True)})()
_c7.consult = {"id": "consult-01", "roles": ["align"], "replies": {}, "closed": False}
_ok = _c7._apply_resume(20.0, {"reason": "看清楚了"})
ck("P28 恢复后暂停解除且会诊单结案",
   _ok is True and _c7.paused is False and _c7.consult["closed"] is True, _c7.consult)

# S4 暂停期不得自动推进游标（这里故意不挂 proc/actions：
#    若守卫被删，函数会去用它们并抛 AttributeError）
_c8 = _ctl(paused=True)
_c8.flow = WF.FlowRunner(WF.sample_reference("align_recheck"))
_cur = _c8.flow.cur
_c8._flow_autoadvance(30.0)
ck("P29 暂停期自动推进被冻结（游标不动，且不碰术式执行器）",
   _c8.flow.cur == _cur, _c8.flow.cur)

# S5 授权层自身的同类保护：锁着的时候不许被改成 PAUSED
_d = _auth("ALIGN")
_d.stop_lock["latched"] = True
_ok = _d.pause("想停", 10.0)
ck("P30 授权层拒绝在停机锁上再叠一个暂停",
   _ok is False and _d.phase != "PAUSED", (_ok, _d.phase))

# S6 暂停成功路径：阶段必须还是 PAUSED，且能真的恢复回去
_e = _ctl(paused=False)
_e.flow = WF.FlowRunner(WF.sample_reference("align_recheck"))
_e.rt.auth = type("A", (), {
    "phase": "ALIGN",
    "stop_latched": staticmethod(lambda: False),
    "pause": lambda self, why, now, **kw: setattr(self, "phase", "PAUSED") or True,
    "resume": staticmethod(lambda now, why="", **kw: True),
})()
_ok = _e._apply_pause(12.0, {"reason": "看不清了"})
ck("P31 暂停成功后阶段仍是 PAUSED（不被 _hold 冲成 HOLD）",
   _ok is True and _e.rt.auth.phase == "PAUSED" and _e.paused is True,
   (_ok, _e.rt.auth.phase))
_ok2 = _e._apply_resume(20.0, {"reason": "看清楚了"})
ck("P32 暂停之后还能真的恢复（不会被误判成授权侧漂移）",
   _ok2 is True and _e.paused is False and _e.outcome is None,
   (_ok2, _e.paused, _e.outcome))

# S7 迟到的回执不能记到下一张单上
_f = _ctl(paused=True)
_f.consult = {"id": "consult-09", "roles": ["align"], "replies": {}, "closed": True}
_got = _f._record_consult_reply("align", {"status": "STABLE", "reason": "迟到了"}, 30.0)
ck("P33 已结案的会诊单不再接收回执", _got is False and _f.consult["replies"] == {},
   _f.consult)

_f2 = _ctl(paused=True)
_f2.consult = {"id": "consult-10", "roles": ["align"], "replies": {}, "closed": False}
_got2 = _f2._record_consult_reply("align", {"status": "STABLE", "reason": "在等的时候答的"},
                                  31.0)
ck("P34 未结案的单正常收下回执",
   _got2 is True and _f2.consult["replies"]["align"]["status"] == "STABLE",
   _f2.consult["replies"])

_got3 = _f2._record_consult_reply("vision", {"level": "WARN"}, 32.0)
ck("P35 没被点名的角色回执不收", _got3 is False and "vision" not in _f2.consult["replies"])

head("会诊：追加而不是重开（api1 卡死的那个）")


class _RT2(object):
    class cfg(object):
        max_pauses = 3
        pause_max_s = 60.0
        max_consults_per_pause = 2

    def __init__(self):
        self.log = _Log()


def _ctl2():
    c = R4C.H4Controller.__new__(R4C.H4Controller)
    c.rt = _RT2()
    c.paused = True
    c.n_pause = 1
    c.pause_t0 = 100.0
    c.pause_deadline = 160.0
    c.pause_total_s = 0.0
    c.consult = None
    c.n_consult = 0
    c.outcome = None
    c.flow = WF.FlowRunner(WF.sample_reference("align_recheck"))
    c.vision_wanted = False
    c.role_jobs = {}
    c.records = {}
    c._hold = lambda now, why: None
    c._role_request = lambda role, now: None      # 不真的发请求
    return c


k = _ctl2()
ok1 = k._apply_consult(110.0, {"roles": ["align"], "reason": "第一问"})
cid = k.consult["id"]
k.consult["replies"]["align"] = {"status": "STABLE", "reason": "第一次回答"}
ok2 = k._apply_consult(120.0, {"roles": ["align", "recheck"], "reason": "第二问"})
ck("P36 同一轮暂停里再次会诊不新开单",
   ok1 and ok2 and k.consult["id"] == cid and k.n_consult == 1, (k.n_consult, k.consult["id"], cid))
ck("P37 追加后问题与角色都保留",
   len(k.consult["asks"]) == 2 and set(k.consult["roles"]) == {"align", "recheck"},
   (k.consult["asks"], k.consult["roles"]))
ck("P38 已有回执不被新一次会诊冲掉",
   k.consult["replies"].get("align", {}).get("status") == "STABLE", k.consult["replies"])

ok3 = k._apply_consult(130.0, {"roles": ["align"], "reason": "第三问"})
ck("P39 会诊次数用尽后被拒（不会无限追加）",
   ok3 is False and len(k.consult["asks"]) == 2, k.consult["asks"])

ck("P40 会诊给暂停续命，但不超过两倍上限",
   160.0 < k.pause_deadline <= 220.0, k.pause_deadline)

head("回执到达也算进展：给暂停续命")
_m = _ctl2()
_m._apply_consult(110.0, {"roles": ["align"], "reason": "问一句"})
_d0 = _m.pause_deadline
_m._record_consult_reply("align", {"status": "STABLE", "reason": "答了"}, 130.0)
ck("P41 收到回执会延长暂停截止时间（但有硬上限）",
   _m.pause_deadline > _d0 and _m.pause_deadline <= _m.pause_t0 + 120.0,
   (_d0, _m.pause_deadline))

head("结果")
print("=" * 56)
print("ALL PASS（%d 条断言）" % N["ok"] if not N["bad"]
      else "FAIL %d / PASS %d" % (N["bad"], N["ok"]))
if FAILS:
    for f in FAILS:
        print("  - %s" % f)
    sys.exit(1)
