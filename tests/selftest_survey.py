# -*- coding: utf-8 -*-
"""多目标取证术式的指标与终态回归。

这轮的 bug 是"指标读错键"：取证成功、指标里全是 null，而且没有任何断言会发现。
所以这里直接拿 succ_capture 写下的真实结构喂给 metrics，再喂给 terminal。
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


import numpy as np
import sys as _sys_boot
from pathlib import Path as _Path_boot
if str(_Path_boot(__file__).resolve().parent) not in _sys_boot.path:
    _sys_boot.path.insert(0, str(_Path_boot(__file__).resolve().parent))
import _bootstrap as _H4B  # noqa: E402
import procedure_survey as S


class _Case(S.SurveyCase):
    """真病例结构，只是不连场景。"""


def _case(n=2, idx=None):
    c = _Case(plan_id="t", ready=True,
              points_ct=[np.array([0.01 * i, 0, 0]) for i in range(n)],
              normals_ct=[np.array([0, 0, 1.0]) for _ in range(n)])
    c.idx = (n - 1) if idx is None else idx
    return c


class _Auth(object):
    def __init__(self, v=1):
        self.reg_version = v


class _RT(object):
    def __init__(self, case, ver=1):
        self.case = case
        self.auth = _Auth(ver)


class _Ctl(object):
    def __init__(self, case, ver=1):
        self.rt = _RT(case, ver)
        self.proc_state = {}


def _captured(n, batch="batch-1", ver=1, wall=12.5):
    return {k: {"request_id": "req-%d" % k, "evidence_ids": [batch],
                "batch_id": batch if k == 0 else batch + "-%d" % k,
                "capture_wall": wall + k, "reg_version": ver, "at_idx": k}
            for k in range(n)}


head("指标：取证时刻必须真的读出来")

ctl = _Ctl(_case(2))
ctl.proc_state["captured"] = _captured(2)
m = S.metrics(ctl)
ck("S01 每个目标的取证时刻非空", all(v is not None for v in m["captured"].values()),
   m["captured"])
ck("S02 取证时刻与 succ_capture 写下的值一致",
   m["captured"]["0"] == 12.5 and m["captured"]["1"] == 13.5, m["captured"])
ck("S03 指标里同时给出批次号", m["batch_ids"]["1"] == "batch-1-1", m["batch_ids"])

head("终态：证据链的三条硬要求")

ctl2 = _Ctl(_case(2))
ctl2.proc_state["captured"] = _captured(2)
ok, why = S.terminal(ctl2)
ck("S04 两个目标各有独立证据时通过", ok is True, why)

ctl3 = _Ctl(_case(2))
_c = _captured(2)
_c[1]["batch_id"] = _c[0]["batch_id"]          # 两个目标共用一批
ctl3.proc_state["captured"] = _c
ok, why = S.terminal(ctl3)
ck("S05 共用同一批证据被判不合格", ok is False and "共享" in why, why)

ctl4 = _Ctl(_case(2), ver=2)                    # 配准版本变了
ctl4.proc_state["captured"] = _captured(2, ver=1)
ok, why = S.terminal(ctl4)
ck("S06 证据版本过期被判不合格（并说清原因）",
   ok is False and "过期" in why, why)

ctl5 = _Ctl(_case(2, idx=0))                    # 还没走完
ctl5.proc_state["captured"] = _captured(1)
ok, why = S.terminal(ctl5)
ck("S07 目标没走完时拒绝完成", ok is False and "没访问" in why, why)

head("结果")
print("=" * 56)
print("ALL PASS（%d 条断言）" % N["ok"] if not N["bad"]
      else "FAIL %d / PASS %d" % (N["bad"], N["ok"]))
if FAILS:
    for f in FAILS:
        print("  - %s" % f)
    sys.exit(1)
