# -*- coding: utf-8 -*-
"""告警闭环 + 授权自然到期的回归。

覆盖两件这轮才有的行为，之前一条断言都没有：
  1. 告警是**工单**不是消息：同因复发只涨计数、不换单号；关闭由本地判据决定；
  2. 授权**自然到期**（lapse）不是撤销（revoke）：不递增撤销代号，
     否则模型往返期间到点会把它的答复判成 STALE_EPOCH 作废。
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

    def names(self):
        return [r["event"] for r in self.rows]

    def count(self, event):
        return sum(1 for r in self.rows if r["event"] == event)


class _Clock(object):
    def __init__(self, t=0.0):
        self.t = float(t)

    def wall(self):
        return self.t


import sys as _sys_boot
from pathlib import Path as _Path_boot
if str(_Path_boot(__file__).resolve().parent) not in _sys_boot.path:
    _sys_boot.path.insert(0, str(_Path_boot(__file__).resolve().parent))
import _bootstrap as _H4B  # noqa: E402
import h4_bus as B

head("告警工单：归并、销账、超时")

log = _Log()
clk = _Clock(0.0)
bus = B.Bus(log, clk)

w1 = bus.warn({"kind": "VISION", "reason": "fixed_c 取景不对",
               "focus": {"camera": "fixed_c"}}, 1.0, source="vision",
              severity="advisory", affects=["fixed_c"])
ck("A01 首次告警开一张单，n=1", w1["n"] == 1 and w1["warn_id"] == "warn-001", w1)

clk.t = 5.0
w2 = bus.warn({"kind": "VISION", "reason": "fixed_c 取景不对",
               "focus": {"camera": "fixed_c"}}, 5.0, source="vision")
ck("A02 同因复发只涨计数，不换单号",
   w2["warn_id"] == w1["warn_id"] and w2["n"] == 2, (w2["warn_id"], w2["n"]))
ck("A03 复发写的是 R4_WARN_RECUR（不重复开单）",
   log.count("R4_WARN") == 1 and log.count("R4_WARN_RECUR") == 1, log.names())

w3 = bus.warn({"kind": "VISION", "reason": "fixed_a 偏了",
               "focus": {"camera": "fixed_a"}}, 6.0, source="vision")
ck("A04 不同相机不合并", w3["warn_id"] != w1["warn_id"] and w3["n"] == 1, w3)

clk.t = 6.0
ck("A05 未结单列表含年龄与复发次数",
   len(bus.open_warns()) == 2
   and any(x["warn_id"] == w1["warn_id"] and x["n"] == 2 and x["age_s"] == 5.0
           for x in bus.open_warns()), bus.open_warns())

ck("A06 severity 透传到未结单",
   all(x["severity"] in ("advisory", "blocking") for x in bus.open_warns()))

n = bus.resolve_where(lambda r: r.get("source") == "vision", 7.0, "VISION_NORMAL_AGAIN")
ck("A07 按来源批量销账", n == 2 and bus.open_warns() == [], (n, bus.open_warns()))
ck("A08 销账有独立事件", log.count("R4_WARN_RESOLVED") == 2, log.names())
ck("A09 已关的单再关一次是幂等的",
   bus.resolve(w1["warn_id"], 8.0, "AGAIN") is False)

clk.t = 20.0
w4 = bus.warn({"kind": "VISION", "reason": "fixed_c 取景不对",
               "focus": {"camera": "fixed_c"}}, 20.0, source="vision")
ck("A10 关掉之后再复发算新单，n 从 1 起",
   w4["warn_id"] != w1["warn_id"] and w4["n"] == 1, (w4["warn_id"], w4["n"]))

ck("A11 超时未复发才销账（未到期不销）",
   bus.lapse_stale(30.0, 180.0) == 0 and bus.lapse_stale(300.0, 180.0) == 1,
   bus.lapse_stale(301.0, 180.0))
ck("A12 超时销账的理由是'没再复发'而不是'已解决'",
   any(r.get("reason") == "NO_RECURRENCE(180s)" for r in log.rows
       if r["event"] == "R4_WARN_RESOLVED"), log.rows[-1])

st = bus.stats()
ck("A13 统计自洽", st["n_warn"] == 3 and st["n_recur"] == 1
   and st["n_resolved"] == 3 and st["n_open"] == 0, st)

head("收件箱语义未变")
bus.take_warnings(390.0)            # 先把前面几轮的未读清掉
bus.warn({"kind": "POSE_STALE", "reason": "位姿过期"}, 400.0, source="executor",
         severity="blocking")
got = bus.take_warnings(400.0)
ck("A14 读走即清空，且带 warn_id 与 severity",
   len(got) == 1 and got[0]["warn_id"].startswith("warn-")
   and got[0]["severity"] == "blocking" and bus.take_warnings(401.0) == [], got)

import h3_auth as A

head("授权自然到期（lapse）不计入撤销代号")


class _G(object):
    def __init__(self, gid, exp):
        self.grant_id = gid
        self.expires_wall = exp
        self.phase = "FEED"


def _auth(phase="FEED"):
    a = A.Authority(_Log(), max_pose_age_s=9.0, grant_ttl_s=3.0)
    a.phase = phase
    a.grant = _G(7, 10.0)
    return a


a = _auth()
ep0 = a.rev_epoch
r = a.watchdog(11.0, None)
ck("B01 到期返回 GRANT_EXPIRED", r == "GRANT_EXPIRED", r)
ck("B02 自然到期不递增撤销代号", a.rev_epoch == ep0, (ep0, a.rev_epoch))
ck("B03 到期留的是 GRANT_LAPSED，不是 REVOKED",
   a.log.count("GRANT_LAPSED") == 1 and a.log.count("REVOKED") == 0, a.log.names())
ck("B04 授权被清掉", a.grant is None)

a2 = _auth()
a2.rev_epoch = 4
a2.watchdog(11.0, None)
a2.grant = _G(8, 20.0)
a2.pending = type("S", (), {"seg_id": 99})()   # 在途段：到期就是"段被中止"
a2.watchdog(21.0, None)
ck("B05 有在途段时退化为撤销（递增代号）", a2.rev_epoch == 5, a2.rev_epoch)
ck("B06 段被中止即锁死（进给中止必须人工复位）", a2.phase == "LOCKED", a2.phase)

a3 = _auth()
a3.pending = None
a3.watchdog(11.0, None)
ck("B07 段与段之间到期不锁死（仍停在 FEED）", a3.phase == "FEED", a3.phase)

head("结果")
print("=" * 56)
print("ALL PASS（%d 条断言）" % N["ok"] if not N["bad"]
      else "FAIL %d / PASS %d" % (N["bad"], N["ok"]))
if FAILS:
    for f in FAILS:
        print("  - %s" % f)
    sys.exit(1)
