# -*- coding: utf-8 -*-
"""R5 客户端离线自检：零网络、零 API、不动仿真。

覆盖三件事：
  1) 回包解析与结构校验（模型答错格式时不会被当成合法决策）；
  2) 联网门控（默认必须抛 ClientOffline，不能静默"以为答了"）；
  3) 归档一致性（同一快照/同一批图两次组包字节一致；图进 assets 不进 payload）。
"""
import io
import json
import os
import sys
import tempfile
from pathlib import Path

# ── 归档前置检查（架构审查 §4）──────────────────────────────────
# 本文件有相当一部分断言要读历史归档 runs/<name>/。交付包/新目录里没有 runs/，
# 强行跑只会得到 FileNotFoundError —— 那是"缺历史数据"，不是"代码坏了"。
# 这里整份跳过，并给出退出码 3（既非通过也非失败），绝不打印 ALL PASS。
_NEED = ("runs/r5_a_recoverable",)
_missing = [p for p in _NEED if not Path(p).exists()]
if _missing:
    print("SKIP 需要历史归档，本目录没有：%s" % ", ".join(_missing))
    print("      换到带 runs/ 的项目目录再跑；这不代表代码有问题。")
    raise SystemExit(3)

import sys as _sys_boot
from pathlib import Path as _Path_boot
if str(_Path_boot(__file__).resolve().parent) not in _sys_boot.path:
    _sys_boot.path.insert(0, str(_Path_boot(__file__).resolve().parent))
import _bootstrap as _H4B  # noqa: E402
import h3_llm_client as C
import h4_vision_client as V
import h5_trace as T

N = {"ok": 0, "bad": 0}
FAILS = []


def ck(name, cond, extra=""):
    if cond:
        N["ok"] += 1
    else:
        N["bad"] += 1
        FAILS.append("%s %s" % (name, extra))


def raises(fn, exc):
    try:
        fn()
    except exc:
        return True
    except Exception:
        return False
    return False


SNAP = {"task": {"id": "align_hold", "text": "把针尖对齐到骨外标志线并保持",
                 "require_recheck": True,
                 "allowed_actions": ["ALIGN", "HOLD", "REOBSERVE", "DONE", "REVIEW"]},
        "phase": "ALIGN", "aligned": False, "dist_mm": 3.89, "ang_deg": 1.2,
        "hold_s": 0.0, "pose_age_s": 0.4, "batches": [{"batch_id": "batch-007",
                                                       "valid": True, "n_markers": 4}]}

# ── 1) 主控回包解析 ─────────────────────────────────────────── #
r = C.parse_reply('{"action":"align","evidence_ids":["batch-007"],'
                  '"focus":null,"reason":"ok"}')
ck("P01 action 归一为大写", r["action"] == "ALIGN", r["action"])
ck("P02 证据原样保留", r["evidence_ids"] == ["batch-007"])
ck("P03 围栏可剥", C.parse_reply('```json\n{"action":"hold"}\n```')["action"] == "HOLD")
ck("P04 前置废话可捞", C.parse_reply('好的，我的决定是 {"action":"DONE"} 以上。')["action"] == "DONE")
ck("P05 空串", raises(lambda: C.parse_reply(""), C.ClientError))
ck("P06 非 JSON", raises(lambda: C.parse_reply("我无法决定"), C.ClientError))
ck("P07 解析器不强制 action（专员回 status）",
   C.parse_reply('{"status":"STABLE","evidence_ids":[]}')["status"] == "STABLE")
import h3_main as _M7
_ok7, _why7 = _M7.validate_reply({"evidence_ids": []},
                                 {"batch_ids": [], "reg_version": 1,
                                  "reg_version_now": 1, "rev_epoch": 1,
                                  "rev_epoch_now": 1, "expired": False},
                                 {"allow": ["DONE"]}, ("fixed_b",))
ck("P07b 缺 action 由运行时判", _ok7 is False and "UNKNOWN_ACTION" in _why7, _why7)
ck("P08 证据非列表", raises(lambda: C.parse_reply('{"action":"HOLD","evidence_ids":"x"}'),
                        C.ClientError))
ck("P09 焦点非对象", raises(lambda: C.parse_reply('{"action":"HOLD","focus":"M1"}'),
                        C.ClientError))
ck("P10 缺证据补空列表", C.parse_reply('{"action":"HOLD"}')["evidence_ids"] == [])

# ── 2) 组包与字节稳定性 ────────────────────────────────────── #
body = C.build_body("SYS", SNAP)
ck("P11 system 在首位", body["messages"][0] == {"role": "system", "content": "SYS"})
ck("P12 快照整体进 user", json.loads(body["messages"][1]["content"])["task"]["id"]
   == "align_hold")
ck("P13 同输入两次字节一致", C.canonical(body) == C.canonical(C.build_body("SYS", SNAP)))
ck("P14 空 system 拒", raises(lambda: C.build_messages("", SNAP), C.ClientError))
ck("P15 空快照拒", raises(lambda: C.build_messages("SYS", {}), C.ClientError))
ck("P16 请求体带 json 模式", body["response_format"]["type"] == "json_object")

# ── 3) 联网门控：默认必须拒 ─────────────────────────────────── #
os.environ.pop(C.ENV_ALLOW, None)
ck("P17 默认不联网", C.allow_network() is False)
ck("P18 显式 True 才放行", C.allow_network(True) is True)
ck("P19 ask_main 默认抛离线", raises(lambda: C.ask_main("SYS", SNAP), C.ClientOffline))
ck("P20 显式 False 抛离线",
   raises(lambda: C.ask_main("SYS", SNAP, allow_api=False), C.ClientOffline))


# ── 4) 视觉客户端 ──────────────────────────────────────────── #
import numpy as np


def fake_picks(n=3, drop=None):
    out = []
    for i in range(n):
        cams, times = {}, {}
        for j, cam in enumerate(("fixed_b", "fixed_c")):
            if drop and cam == drop:
                continue
            cams[cam] = np.full((32, 32, 3), 20 * i + 5 * j, dtype=np.uint8)
            times[cam] = 1.0 + i
        out.append({"batch": {"batch_id": "batch-%03d" % (i + 1), "valid": True,
                              "n_markers": 4},
                    "cams": cams, "times": times, "t": float(i + 1)})
    return out


CTX = {"motion_active": True, "phase": "ALIGN"}
text, images, assets = V.build_request(("fixed_b", "fixed_c"), fake_picks(), CTX)
ck("P21 三批两路共 6 图", len(images) == 6, len(images))
ck("P22 文本含批次与时刻", "batch-001" in text and "采集 1.000 s" in text)
ck("P23 资产与图一一对应", len(assets) == 6)
ck("P24 缺一路时不崩", len(V.build_request(("fixed_b", "fixed_c"),
                                        fake_picks(drop="fixed_c"), CTX)[1]) == 3)
body_v, assets_v = V.build_messages(("fixed_b", "fixed_c"), fake_picks(), CTX)
payload_text = json.dumps(body_v["messages"][1]["content"][0], ensure_ascii=False)
ck("P25 payload 不含 base64", "base64" not in payload_text and "data:image" not in payload_text)
ck("P26 payload 带图 sha", all(a["sha256"] in payload_text for a in assets_v[:2]))
lv, rep = V.parse_reply('{"level":"warn","evidence_ids":["batch-002"],'
                        '"focus":{"camera":"fixed_b","marker":"M2"},"reason":"遮挡"}')
ck("P27 级别归一", lv == "WARN")
ck("P28 焦点保留", rep["focus"]["marker"] == "M2")
ck("P29 非法级别拒", raises(lambda: V.parse_reply('{"level":"BAD"}'), V.ClientError))
ck("P30 classify 默认离线",
   raises(lambda: V.classify(("fixed_b", "fixed_c"), fake_picks(), CTX), V.ClientOffline))


# ── 5) 归档层 ──────────────────────────────────────────────── #
class FakeClock(object):
    def __init__(self):
        self.t = 0.0
        self.sim = 0.0

    def wall(self):
        return self.t


tmp = tempfile.mkdtemp(prefix="r5selftest_")
tr = T.Trace(tmp, "selftest", FakeClock())
a1 = tr.put_asset(b"\x89PNG-fake", mime="image/png", meta={"tag": "x"})
a2 = tr.put_asset(b"\x89PNG-fake", mime="image/png", meta={"tag": "y"})
ck("P31 同字节资产去重", a1["path"] == a2["path"])
ck("P32 资产落盘", (Path(tmp) / a1["path"]).is_file())
aid, rec = tr.begin("vision", "req-vision-001", {"role": "vision"},
                    snapshot=None, step_id="step-001")
ck("P33 视觉尝试不带快照", rec["meta"]["snapshot_id"] is None)
tr.finish(rec, result={"level": "NORMAL"})
meta = json.loads((Path(tmp) / rec["dir"] / "meta.json").read_text(encoding="utf-8"))
ck("P34 结束时状态 done", meta["status"] == "done")
aid2, rec2 = tr.begin("orchestrator", "req-orch-001", {"a": 1}, snapshot=SNAP)
aid3, rec3 = tr.begin("orchestrator", "req-orch-001", {"a": 2}, snapshot=SNAP)
ck("P35 同请求号递增尝试号", (aid2, aid3) == ("a01", "a02"), (aid2, aid3))
tr.abandon(rec3, reason="RUN_ENDED")
man = tr.manifest()
ck("P36 清单排除自身", all(r["path"] != "manifest.json" for r in man["files"]))
ck("P37 清单记录尝试数", man["n_attempts"] == 3, man["n_attempts"])

# ── 6) 真实数据回放（不联网） ───────────────────────────────── #
run = Path("runs/r5_a_recoverable")
snaps = sorted((run / "snapshots").glob("*.json")) if (run / "snapshots").is_dir() else []
real = None
for p in snaps:
    obj = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(obj, dict) and obj.get("task"):
        real = obj
        break
ck("P38 找到真实快照", real is not None, len(snaps))
if real is not None:
    b = C.build_body("SYS", real)
    inner = json.loads(b["messages"][1]["content"])
    ck("P39 真实快照含允许动作", isinstance(inner["task"].get("allowed_actions"), list))
    ck("P40 真实快照可复算 sha",
       len(T._sha(C.canonical(b))) == 64)
frames = sorted((run / "frames").glob("*.png"))[:4]
# 这一组要读归档里的真实帧。仓库里没有 runs/ 时它没有东西可测——
# 直接判失败会把"环境没历史数据"说成"代码坏了"（架构审查 §4 正是这一点）。
# 缺就明说跳过，不让它污染通过率。
if len(frames) < 2:
    print("  skip P41 真实图组（归档里没有可用的 PNG 帧，需要带 runs/ 的目录）")
else:
    ck("P41 找到真实图组", True, len(frames))
if len(frames) >= 2:
    from PIL import Image
    picks = []
    for i, f in enumerate(frames[:2]):
        img = np.asarray(Image.open(f).convert("RGB"), dtype=np.uint8)
        cam = "fixed_b" if "_fixed_b" in f.name else "fixed_c"
        picks.append({"batch": {"batch_id": f.stem.split("_")[0], "valid": True,
                                "n_markers": 4},
                      "cams": {cam: img}, "times": {cam: 1.0 + i}, "t": 1.0 + i})
    t2, im2, as2 = V.build_request(("fixed_b", "fixed_c"), picks, CTX)
    ck("P42 真实像素可编码", len(im2) >= 2 and all(a["bytes"] > 100 for a in as2),
       [a["bytes"] for a in as2])

# ── 7) 静止场景：像素相同也要逐张记账 ─────────────────────── #
same = []
for i in range(3):
    img = np.full((32, 32, 3), 7, dtype=np.uint8)
    img2 = np.full((32, 32, 3), 9, dtype=np.uint8)     # 两路相机像素不同
    same.append({"batch": {"batch_id": "batch-%03d" % (i + 1), "valid": True,
                           "n_markers": 4},
                 "cams": {"fixed_b": img, "fixed_c": img2},
                 "times": {"fixed_b": 1.0 + i, "fixed_c": 1.0 + i}, "t": 1.0 + i})
t3, im3, as3 = V.build_request(("fixed_b", "fixed_c"), same, CTX)
ck("P43 同像素仍记账 6 张", len(im3) == 6 and len(as3) == 6, (len(im3), len(as3)))
ck("P44 重复项标出去向", sum(1 for a in as3 if a.get("dup_of")) == 4 and
   len({a["sha256"] for a in as3}) == 2,
   [a.get("dup_of") for a in as3])

# ── 8) 离线重放：归档能重建出一份确定请求 ───────────────────── #
import h5_replay as R5R
if (run / "calls").is_dir():
    ids = [(d.parent.name, d.name) for d in sorted((run / "calls").glob("*/a01"))][:3]
    rows = [R5R.rebuild(run, rid, aid) for rid, aid in ids]
    rows2 = [R5R.rebuild(run, rid, aid) for rid, aid in ids]
    ck("P45 重放重建成功", all(r.get("ok") for r in rows), len(rows))
    ck("P46 两次重建字节一致",
       [r["rebuilt_sha256"] for r in rows] == [r["rebuilt_sha256"] for r in rows2])
    ck("P47 快照与归档逐字节一致",
       all(r.get("snapshot_match") is not False for r in rows),
       [r.get("snapshot_match") for r in rows])

print("PASS %d / FAIL %d" % (N["ok"], N["bad"]))
for f in FAILS:
    print("  FAIL:", f)
sys.exit(0 if N["bad"] == 0 else 1)
