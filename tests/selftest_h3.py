# -*- coding: utf-8 -*-
"""H3 离线自检（不联网、不渲染、不需要 MuJoCo 模型）。

覆盖：撤销代号 / 授权期限 / 迟到结果 / 重复意图 / 位姿年龄 / 骨运动曲线 / 计划帧换算。
运行：python selftest_h3.py   返回码 0 = 全过。
"""
import numpy as np

import sys as _sys_boot
from pathlib import Path as _Path_boot
if str(_Path_boot(__file__).resolve().parent) not in _sys_boot.path:
    _sys_boot.path.insert(0, str(_Path_boot(__file__).resolve().parent))
import _bootstrap as _H4B  # noqa: E402
import h3_core as C
import h3_auth as A

OK, FAIL = 0, []


def chk(cond, label, detail=""):
    global OK
    if cond:
        OK += 1
        print("  ok   %s" % label)
    else:
        FAIL.append("%s %s" % (label, detail))
        print("  FAIL %s %s" % (label, detail))


class _Pose(object):
    # reg_version/calib_rev：位姿自报版本。授权层现在要在签授权、提交段、段内复核
    # 三处核对它们（复审第四轮 §4），所以桩也必须像真实位姿那样带上版本。
    reg_version = 1
    calib_rev = None

    def __init__(self, seq=1, age=0.1, valid=True, reg_version=None):
        self.seq, self.age_s, self.valid = seq, age, valid
        self.R, self.x = np.eye(3), np.zeros(3)
        if reg_version is not None:
            self.reg_version = int(reg_version)


def main():
    clk = C.Clock()
    log = C.EventLog("runs/_selftest/events.jsonl", "selftest", clk)
    auth = A.Authority(log, max_pose_age_s=0.8, grant_ttl_s=1.0, max_frame_age_s=1.0)

    print("== §1 授权与去重")
    r = auth.new_decision({"intent_id": "i1", "phase": "ALIGN"}, 0.0, _Pose(), 0.0)
    chk(r["ok"], "首次意图发放授权")
    chk(not auth.new_decision({"intent_id": "i1", "phase": "ALIGN"}, 0.1, _Pose(), 0.1)["ok"],
        "同一 intent_id 去重")

    print("== §2 短段提交条件")
    seg = auth.submit(lambda sid, g, p, now: A.Segment(
        sid, g.grant_id, g.rev_epoch, [0] * 6, [0] * 6, [0, 0, 0], [0, 0, 1],
        p.seq, p.age_s, now), _Pose(age=0.1), 0.2)
    chk(seg["ok"], "正常提交短段")
    chk(not auth.submit(lambda *a: None, _Pose(age=0.9), 0.25)["ok"], "位姿过旧拒绝提交")
    chk(not auth.submit(lambda *a: None, _Pose(), 1.3)["ok"], "授权过期拒绝提交")

    print("== §3 撤销与迟到结果")
    old_epoch = auth.rev_epoch
    auth.revoke("jump", 0.3)
    chk(auth.rev_epoch == old_epoch + 1, "撤销使代号 +1")
    chk(auth.pending is None, "撤销清空在途短段")
    chk(not auth.accept_result({"rev_epoch": old_epoch, "result_id": "r1"}, 0.4),
        "旧代号结果被拒收")
    chk(auth.accept_result({"rev_epoch": auth.rev_epoch, "result_id": "r2"}, 0.5),
        "当前代号结果被接受")
    chk(not auth.accept_result({"rev_epoch": auth.rev_epoch, "result_id": "r2"}, 0.6),
        "同一 result_id 重复被拒收")

    print("== §4 锁定与定时器")
    auth.new_decision({"intent_id": "i2", "phase": "ALIGN"}, 0.7, _Pose(), 0.7)
    auth.lock("test", 0.8)
    chk(not auth.new_decision({"intent_id": "i3", "phase": "FEED"}, 0.9, _Pose(), 0.9)["ok"],
        "锁定后拒绝进入 FEED")
    auth2 = A.Authority(log, max_pose_age_s=0.8, grant_ttl_s=5.0, max_frame_age_s=1.0)
    auth2.new_decision({"intent_id": "i4", "phase": "ALIGN"}, 0.0, _Pose(), 0.0)
    chk(auth2.watchdog(2.0, 0.0) == "FRAME_STARVED", "停帧 2 s 触发撤销")
    auth3 = A.Authority(log, max_pose_age_s=0.8, grant_ttl_s=1.0, max_frame_age_s=9.0)
    auth3.new_decision({"intent_id": "i5", "phase": "ALIGN"}, 0.0, _Pose(), 0.0)
    chk(auth3.watchdog(1.5, 1.4) == "GRANT_EXPIRED", "授权到期触发撤销")

    print("== §5 骨运动曲线")
    from h3_config import Motion
    bm = C.BoneMotion(Motion(kind="translate", t_start_s=1.0, duration_s=2.0,
                             amplitude_mm=6.0, axis=(0, 1, 0)), 1.0)
    R0, x0 = bm.delta(0.5)
    chk(np.allclose(x0, 0), "扰动前位移为 0")
    R1, x1 = bm.delta(2.0)
    chk(abs(x1[1] * 1000 - 3.0) < 1e-6, "中点为幅值一半", x1)
    R2, x2 = bm.delta(9.0)
    chk(abs(x2[1] * 1000 - 6.0) < 1e-6, "结束后停在幅值", x2)
    chk(bm.v_max > 0, "速度上界可用于延迟预算", bm.v_max)
    rbm = C.BoneMotion(Motion(kind="rotate", t_start_s=0.0, duration_s=1.0,
                              angle_deg=10.0, axis=(0, 0, 1)), 0.0)
    Rr, xr = rbm.delta(1.0)
    ang = np.degrees(np.arccos(np.clip((np.trace(Rr) - 1) / 2, -1, 1)))
    chk(abs(ang - 10.0) < 1e-6, "旋转幅值正确", ang)

    print("== §7 观测有效期回归（指导书 §2.3）")
    class _P(object):
        reg_version = 1
        calib_rev = None

        def __init__(self, cap, seq=1, valid=True):
            self.capture_wall, self.age_s, self.seq, self.valid = cap, 0.25, seq, valid
            self.R, self.x = np.eye(3), np.zeros(3)
    a7 = A.Authority(log, max_pose_age_s=0.8, grant_ttl_s=5.0, max_frame_age_s=9.0)
    p7 = _P(cap=0.00)
    chk(a7.new_decision({"intent_id": "e1", "phase": "ALIGN"}, 0.30, p7, 0.30)["ok"],
        "帧采于 0.00 / 发布龄 0.25 / 期限 0.80：0.30 s 时授权有效")
    chk(not a7.new_decision({"intent_id": "e2", "phase": "ALIGN"}, 1.00, p7, 1.00)["ok"],
        "同一帧在 1.00 s 提交被拒（帧龄 1.00 > 0.80）")
    seg7 = a7.submit(lambda sid, g, p, now: A.Segment(
        sid, g.grant_id, g.rev_epoch, [0]*6, [0]*6, [0,0,0], [0,0,1], p.seq, 0.0, now),
        _P(cap=0.30), 0.35)
    if seg7["ok"]:
        ok7, why7 = a7.segment_ok(seg7["segment"], _P(cap=0.30), 1.20)
        chk(not ok7 and why7.startswith("POSE_TOO_OLD"), "已接收短段在 1.20 s 子步被拒", why7)
    else:
        chk(False, "短段提交应通过", seg7.get("reason"))
    chk(A.pose_age(_P(cap=0.0), 1.0) == 1.0, "pose_age 按 now-capture 重算")

    print("== §8 R3 主控接口回归")
    import h3_main as M
    import h3_tasks as T3
    t_rech = T3.task("align_recheck")
    t_hold = T3.task("align_hold")

    rec = {"batch_ids": ["batch-001", "batch-002"], "rev_epoch": 1, "rev_epoch_now": 1,
           "reg_version": 2, "reg_version_now": 2, "expired": False}
    okr = M.validate_reply({"action": "REOBSERVE", "evidence_ids": ["batch-001"],
                            "focus": {"camera": "fixed_b", "marker": "M3"}},
                           rec, t_rech, ("fixed_b", "fixed_c"))
    chk(okr == (True, "OK"), "合法答复通过", okr)
    chk(M.validate_reply({"action": "FLY"}, rec, t_rech, ("fixed_b",))[1].startswith("UNKNOWN_ACTION"),
        "未知动作被拒")
    chk(M.validate_reply({"action": "ALIGN"}, dict(rec, rev_epoch_now=2), t_rech,
                         ("fixed_b",))[1] == "STALE_EPOCH", "撤销代号变更后旧答复被拒")
    chk(M.validate_reply({"action": "ALIGN"}, dict(rec, reg_version_now=3), t_rech,
                         ("fixed_b",))[1] == "REG_VERSION_CHANGED", "配准版本变更后旧答复被拒")
    chk(M.validate_reply({"action": "ALIGN", "evidence_ids": ["batch-999"]}, rec, t_rech,
                         ("fixed_b",))[1].startswith("UNKNOWN_EVIDENCE"), "不存在的证据被拒")
    chk(M.validate_reply({"action": "ALIGN"}, dict(rec, expired=True), t_rech,
                         ("fixed_b",))[1] == "REQUEST_EXPIRED", "过期请求被拒")
    chk(M.validate_reply({"action": "REOBSERVE", "focus": {"camera": "fixed_z"}}, rec,
                         t_rech, ("fixed_b",))[1].startswith("UNKNOWN_CAMERA"), "未知相机被拒")
    chk(M.validate_reply({"action": "REOBSERVE", "focus": {"marker": "M9"}}, rec,
                         t_rech, ("fixed_b",))[1].startswith("UNKNOWN_MARKER"), "未知标识物被拒")
    chk(M.validate_reply({"action": "DONE"}, rec, {"allow": ("ALIGN",)}, ("fixed_b",))[1]
        .startswith("ACTION_NOT_ALLOWED"), "任务不允许的动作被拒")

    rules = M.RulesMain.__new__(M.RulesMain)           # 只测策略，不接运行时
    def snap(**kw):
        base = {"task": {"id": "align_recheck", "text": "", "require_recheck": True,
                         "allowed_actions": list(t_rech["allow"])},
                "phase": "ALIGN", "aligned": False, "dist_mm": 3.0, "ang_deg": 1.0,
                "hold_s": 0.0, "pose_age_s": 0.3, "clearance_mm": 50.0,
                "recheck": {"required": True, "done": False, "batch_ids": [],
                            "request_id": None},
                "batches": [{"batch_id": "batch-001", "capture_wall": 1.0, "valid": True,
                             "reason": "", "n_markers": 4, "views": {}, "rms_px": 2.0,
                             "ref_err_mm": 0.2, "spacing_err_mm": 1.0, "dropped": [],
                             "seq": 1, "age_s": 0.3}],
                "last_valid": None, "last_failure": None, "last_action": None,
                "requested_batch_ids": []}
        base.update(kw)
        return base
    chk(rules._decide(snap(), "req")["action"] == "ALIGN", "未对齐 -> ALIGN")
    bad = {"batch_id": "b9", "capture_wall": 1.0, "valid": False, "reason": "RMS_HIGH(4.1 px)",
           "n_markers": 3, "views": {}, "rms_px": 4.1, "ref_err_mm": 0.2,
           "spacing_err_mm": 1.0, "dropped": ["fixed_b/M3(136 vs 381)"], "seq": 0, "age_s": 0.3}
    r1 = rules._decide(snap(batches=[bad]), "req")
    chk(r1["action"] == "REOBSERVE" and r1["focus"] == {"camera": "fixed_b", "marker": "M3"},
        "单批无效 -> 复观并指出相机/标识物", r1)
    r2 = rules._decide(snap(batches=[bad, bad]), "req")
    chk(r2["action"] == "REVIEW", "连续两批无效 -> 转人工复核", r2["action"])
    chk(rules._decide(snap(aligned=True, hold_s=0.2), "req")["action"] == "HOLD",
        "已对齐但保持未满 -> HOLD")
    r3 = rules._decide(snap(aligned=True, hold_s=0.8), "req")
    chk(r3["action"] == "REOBSERVE", "任务要求复观且未完成 -> REOBSERVE", r3["action"])
    r4 = rules._decide(snap(aligned=True, hold_s=0.8,
                            recheck={"required": True, "done": True,
                                     "batch_ids": ["batch-002"], "request_id": "req-x"}),
                       "req")
    chk(r4["action"] == "DONE", "复观完成且仍在带内 -> DONE", r4["action"])
    r5 = rules._decide(snap(task={"id": "align_hold", "text": "", "require_recheck": False,
                                  "allowed_actions": list(t_hold["allow"])},
                            aligned=True, hold_s=0.8), "req")
    chk(r5["action"] == "DONE", "align_hold 不需要复观 -> DONE", r5["action"])

    class _E(object):
        valid, reason, n_markers, views, rms_px = True, "", 4, {"M1": 2}, 2.1
        ref_err_mm, spacing_err_mm, dropped, seq = 0.2, 1.0, [], 7
    b = M.make_batch("batch-007", _E(), 3.0, 3.5)
    chk(b["batch_id"] == "batch-007" and b["age_s"] == 0.5, "批次构造：编号与帧龄", b)

    print("== §6 变换约定")
    q = C.mat_to_quat_wxyz(C.rot_axis_angle([0, 1, 0], 0.4))
    R_back = C.quat_wxyz_to_mat(q)
    chk(np.allclose(R_back, C.rot_axis_angle([0, 1, 0], 0.4), atol=1e-9), "四元数往返一致")

    print("=" * 56)
    if FAIL:
        print("FAILED %d / %d" % (len(FAIL), OK + len(FAIL)))
        return 1
    print("ALL PASS（%d 条断言）" % OK)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
