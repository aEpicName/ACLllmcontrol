# -*- coding: utf-8 -*-
"""本地执行端：DLS 求解、可中断短段、停驱动与制动测量、骨相对间隙。

口径
----
* 短段 = 从**实测关节位置**出发到目标 q 的线性插值（`waypoints × substeps`）；
  每个子步前复核：撤销代号 / 授权期限 / 位姿年龄 / 关节限位 / 间隙。
* 任何一项不过 → 段内立即停止（不是等段跑完），并把原因写进事件流。
* 制动：撤销后保持当前 q 指令，继续推进物理，直到尖端速度 < 阈值或超过制动时长，
  记录这段期间的前向位移（沿计划轴）。
"""
import math
import time

import numpy as np
import mujoco

import h1_v3 as H

# 测距上限与"不可用"语义由 h3_core 统一声明（避免两处各写一份常量）。
from h3_core import CLEARANCE_DISTMAX_M


def solve_dls(model, data, q_start, P, D, limits, iters=160, damping=1e-3, step=0.6):
    """阻尼最小二乘：把针尖送到 P、轴对准 D。返回 (q, info)。"""
    lo, hi = np.asarray(limits[0], float), np.asarray(limits[1], float)
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "needle_tip")
    d2 = mujoco.MjData(model)
    q = np.clip(np.asarray(q_start, float).copy(), lo, hi)
    d2.qpos[:6] = q
    D = np.asarray(D, float)
    D = D / (np.linalg.norm(D) or 1.0)
    hit = False
    used = 0
    antiparallel = False
    for i in range(int(iters)):
        used = i + 1
        mujoco.mj_forward(model, d2)
        tip = d2.site_xpos[sid].copy()
        axis = d2.site_xmat[sid].reshape(3, 3)[:, 2]
        e_pos = np.asarray(P, float) - tip
        cos = float(np.clip(float(axis @ D), -1.0, 1.0))
        e_rot = np.cross(axis, D)
        # ★ 叉积为零有两种含义：完全对齐，以及**完全反向**。旧实现只看模长，
        #   于是"针尖已到位、方向差 180°"被判成"旋转误差为零"，第 1 次迭代就退出，
        #   返回 converged=False 却被调用方照常提交（复审第四轮 §5）。
        #   这里先按点积分辨：反向时叉积为零但误差最大，必须给一个确定的
        #   脱离方向，否则阻尼最小二乘原地不动。
        if cos < -0.999999:
            antiparallel = True
            _perp = np.cross(axis, np.array([1.0, 0.0, 0.0]))
            if float(np.linalg.norm(_perp)) < 1e-6:
                _perp = np.cross(axis, np.array([0.0, 1.0, 0.0]))
            _n = float(np.linalg.norm(_perp)) or 1.0
            e_rot = (_perp / _n) * 2.0        # 满量程旋转误差
        if np.linalg.norm(e_pos) < 2e-5 and np.linalg.norm(e_rot) < 2e-4:
            break
        jacp = np.zeros((3, model.nv))
        jacr = np.zeros((3, model.nv))
        mujoco.mj_jacSite(model, d2, jacp, jacr, sid)
        J = np.vstack([jacp[:, :6], 0.5 * jacr[:, :6]])
        e = np.concatenate([e_pos, 0.5 * e_rot])
        dq = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(6), e)
        q_new = np.clip(q + step * dq, lo, hi)
        if float(np.max(np.abs(q_new - q))) < 1e-9:
            hit = True
        q = q_new
        d2.qpos[:6] = q
    mujoco.mj_forward(model, d2)
    tip = d2.site_xpos[sid].copy()
    axis = d2.site_xmat[sid].reshape(3, 3)[:, 2]
    axis = axis / (np.linalg.norm(axis) or 1.0)
    dist = float(np.linalg.norm(np.asarray(P, float) - tip)) * 1000.0
    cos_end = float(np.clip(float(axis @ D), -1.0, 1.0))
    ang = float(np.degrees(np.arccos(cos_end)))
    # 收敛 = 位置到量 + 方向到量 + **方向没反过来**。
    # 只判两个模长的话，180° 反向也会被算成"旋转误差趋零"。
    ok = bool(dist < 1.0 and ang < 0.5 and cos_end > 0.0)
    return q, {"dist_mm": dist, "ang_deg": ang, "iters": used, "hit_limit": hit,
               "cos_axis_target": cos_end,
               # `antiparallel` 指的是**结果**反向，不是"中途曾经反向"：
               # 中途反向正是这个求解器要修的情形，把它当成终局会让修复白做。
               "antiparallel": bool(cos_end <= 0.0),
               "was_antiparallel": bool(antiparallel),
               "converged": ok, "residual_finite": bool(np.isfinite(dist)
                                                        and np.isfinite(ang))}


def bone_clearance_mm(scene, R_est, x_est, distmax_m=None, tibia_pose=None):
    """用**估计骨位姿 + 已注册网格**算"针身到骨面"的最小距离（主闭环使用，零真值）。

    做法：临时把模型里骨的位姿换成估计值（双骨场景下同时按光学估计的股骨/胫骨相对旋转
    更新 `tibia_rig`），算一次几何距离，再恢复。
    `scene`/`scene.data` 是单线程使用的，调用期间不推进物理。
    """
    m, d = scene.model, scene.data
    gids = tuple(getattr(scene, "clearance_gids", ()) or ())
    if not gids:
        return None
    gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "needle_geom")
    if gid < 0:
        return None
    dmax = float(CLEARANCE_DISTMAX_M if distmax_m is None else distmax_m)
    kb, = (scene.knee_bid,)
    tb = int(getattr(scene, "tibia_bid", -1))
    p_save = m.body_pos[kb].copy()
    q_save = m.body_quat[kb].copy()
    tq_save = m.body_quat[tb].copy() if tb >= 0 else None
    try:
        import h3_core as C
        # ★ 估计给的是 T_W_from_CT（标识物装配帧）；knee 体要的是 T_W_from_knee。
        #   直接写估计位姿会把"装配偏移"当成骨的位置误差（旧版就是这么错的）。
        R_kn, x_kn = scene.knee_pose_from_ct(R_est, x_est)
        new_q = C.mat_to_quat_wxyz(R_kn)
        m.body_pos[kb] = x_kn
        m.body_quat[kb] = new_q
        if tb >= 0 and isinstance(tibia_pose, (tuple, list)) and len(tibia_pose) == 2 and tibia_pose[0] is not None:
            # 用纯光学估计的股骨/胫骨相对旋转更新 tibia_rig（转换到 knee 局部系）
            R_fem = np.asarray(R_est, float)
            R_tib = np.asarray(tibia_pose[0], float)
            R_rel_W = R_tib @ R_fem.T
            R_rel_knee = R_kn.T @ R_rel_W @ R_kn
            m.body_quat[tb] = C.quat_mul(C.mat_to_quat_wxyz(R_rel_knee), scene.tibia_base_quat)
        mujoco.mj_forward(m, d)
        ft = np.zeros(6)
        lo = None
        for g in gids:
            v = float(mujoco.mj_geomDistance(m, d, gid, int(g), dmax, ft))
            if not math.isfinite(v):
                return None
            if v >= dmax:
                continue                      # 该几何体在测距上限外，不参与取最小
            lo = v if lo is None else min(lo, v)
        if lo is None:
            return None                       # 全部超出上限 ⇒ 测不到
        return lo * 1000.0
    finally:
        m.body_pos[kb] = p_save
        m.body_quat[kb] = q_save
        if tb >= 0 and tq_save is not None:
            m.body_quat[tb] = tq_save
        mujoco.mj_forward(m, d)


class Executor(object):
    def __init__(self, scene, clock, log, limits, kp, stepper,
                 waypoints=5, substeps=10, clearance_min_mm=2.0, traj_writer=None,
                 busy=None, clearance_every=1, pace=False, pace_factor=1.0):
        self.scene = scene
        self.model = scene.model
        self.data = scene.data
        self.clock = clock
        self.log = log
        self.limits = limits
        self.kp = np.asarray(kp, float)
        self.step_physics = stepper          # 由 Runtime 提供：推进一个物理步（含骨运动）
        self.waypoints = int(waypoints)
        self.substeps = int(substeps)
        self.clearance_min_mm = float(clearance_min_mm)
        # 审查第 3 条：原实现只在第一个航点的第一个子步查间隙，默认 50 个子步里
        # 后 49 步一律不看。间隙随针位姿变化，必须逐子步复核。
        self.clearance_every = max(1, int(clearance_every))
        self.traj_writer = traj_writer
        self.busy = busy if busy is not None else {"exec": False}
        self.tip_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "needle_tip")
        self.last_result = None
        # 2026-11-23：段执行原来一口气跑完物理步，墙钟上只有 0.15 s，
        # 于是「8 mm/s」只在仿真时间里成立，视觉看不到逼近过程。
        # pace=True 时按墙钟把物理步配速。
        self.pace = bool(pace)
        self.pace_factor = max(1e-6, float(pace_factor))
        self.dt_model = float(self.model.opt.timestep)
        self.pace_lag_s = 0.0

    # ---------- 工具 ---------- #
    def q_measured(self):
        return self.data.qpos[:6].copy()

    def tip(self):
        return self.data.site_xpos[self.tip_sid].copy()

    def tip_axis(self):
        a = self.data.site_xmat[self.tip_sid].reshape(3, 3)[:, 2]
        return a / (np.linalg.norm(a) or 1.0)

    def tip_speed_mm_s(self):
        """用 qvel 估尖端速度（数值雅可比）。"""
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.tip_sid)
        v = jacp[:, :6] @ self.data.qvel[:6]
        return float(np.linalg.norm(v)) * 1000.0

    def _planar_path(self, q_to):
        q_from = self.q_measured()
        pts = []
        for i in range(self.waypoints):
            a = (i + 1) / float(self.waypoints)
            pts.append(q_from + a * (np.asarray(q_to, float) - q_from))
        return pts

    # ---------- 短段执行 ---------- #
    def run_segment(self, seg, pose, auth, phase_getter=None,
                    on_yield=None, yield_every=64, max_s=None):
        """执行一个短段。每个子步前复核授权/代号/位姿年龄/限位/间隙。

        返回 dict：completed / stopped_at_step / reason / rows（轨迹）/ n_steps

        ★ 长段会占住控制循环：采集、视觉回包处理、基于 tick 的停机注入都要等
          控制权返回（架构审查 §3「长运动段占住控制循环」）。这里补两件事：
          1) `on_yield(now)` —— 每 `yield_every` 个物理步交还一次控制权，
             让调用方把**已经返回**的视觉结果收掉（停机请求因此能当场置锁）；
          2) `max_s` —— 段的墙钟上限。段再长也必须有个界，
             段内自己判死的只有锁/代号/授权期限，位姿年龄按提交时刻算，
             所以"很久以前提交、一直在跑"这件事本身需要一条独立约束。
        """
        lo, hi = np.asarray(self.limits[0], float), np.asarray(self.limits[1], float)
        q_to = np.clip(np.asarray(seg.q_to, float), lo, hi)
        path = self._planar_path(q_to)
        rows, n = [], 0
        reason = ""
        completed = True
        t_start = self.clock.wall()
        tip_start = self.tip().copy()
        yields = 0
        self.busy["exec"] = True

        for wi, q_wp in enumerate(path):
            start = self.q_measured()
            for k in range(self.substeps):
                now = self.clock.wall()
                if max_s is not None and (now - t_start) > float(max_s):
                    reason, completed = "SEGMENT_BUDGET(%.2fs)" % (now - t_start), False
                    self.log.write("SEGMENT_ABORTED", phase=auth.phase,
                                   source="executor", seg_id=seg.seg_id,
                                   reason=reason, n_steps=n, yields=yields)
                    break
                if (on_yield is not None and yield_every
                        and n > 0 and (n % int(yield_every) == 0)):
                    yields += 1
                    try:
                        on_yield(now, seg)
                    except Exception as exc:            # 交还回调不能把段带崩
                        self.log.write("SEGMENT_YIELD_FAILED", phase=auth.phase,
                                       source="executor", seg_id=seg.seg_id,
                                       error="%s: %s" % (type(exc).__name__, exc))
                ok, why = auth.segment_ok(seg, pose, now,
                                          age_ref=getattr(seg, "created_wall", None))
                if not ok:
                    reason, completed = why, False
                    break
                # 关节限位
                a = (k + 1) / float(self.substeps)
                q_cmd = (1 - a) * start + a * q_wp
                if np.any(q_cmd < lo - 1e-6) or np.any(q_cmd > hi + 1e-6):
                    reason, completed = "JOINT_LIMIT", False
                    break
                # 间隙（用估计骨姿的已注册网格）
                # ★ 穿透类动作不适用"到骨面最小距离"这条约束：
                #   进给/撤回本来就是沿骨隧道在骨内走，针尖到骨面的距离必然趋于 0，
                #   拿 2 mm 的骨外间隙阈值去卡它，等于让隧道任务永远做不了
                #   （实测 tun1：ENTRY 每段都以 CLEARANCE(1.95mm) 中止）。
                #   骨内风险由别的判据负责：横向偏差 r_mm、深度容差、入口复核。
                _PENETRATING = ("entry", "feed", "withdraw")
                _skip_clear = str(getattr(seg, "kind", "")) in _PENETRATING
                if _skip_clear and not getattr(self, "_clear_skip_logged", None) == seg.kind:
                    self._clear_skip_logged = seg.kind
                    self.log.write("CLEARANCE_SKIPPED", phase=auth.phase,
                                   source="executor", kind=seg.kind,
                                   why="穿透类动作不按骨外间隙约束判定")
                if (not _skip_clear and pose is not None and pose.R is not None
                        and (n % self.clearance_every == 0)):
                    _tp = ((pose.tibia_R, pose.tibia_x)
                           if getattr(pose, "tibia_valid", False) and getattr(pose, "tibia_R", None) is not None
                           else None)
                    cl = bone_clearance_mm(self.scene, pose.R, pose.x, tibia_pose=_tp)
                    if cl is None:
                        # 距离不可用 ⇒ 拒绝依赖该结果的运动。
                        # 旧实现此时拿到 inf，判据恒真，等于没有间隙约束。
                        reason, completed = "CLEARANCE_UNAVAILABLE", False
                        self.log.write("SEGMENT_ABORTED", phase=auth.phase,
                                       source="executor", seg_id=seg.seg_id,
                                       reason=reason, clearance_mm=None)
                        break
                    if cl < self.clearance_min_mm:
                        reason, completed = "CLEARANCE(%.2fmm)" % cl, False
                        self.log.write("SEGMENT_ABORTED", phase=auth.phase,
                                       source="executor", seg_id=seg.seg_id,
                                       reason=reason, clearance_mm=round(cl, 3))
                        break
                self.data.ctrl[:6] = q_cmd + self.data.qfrc_bias[:6] / self.kp
                self.step_physics()
                n += 1
                if self.pace:
                    # 每 10 步对一次墙钟，避免 2 ms 一次的 sleep 开销
                    if n % 10 == 0:
                        import time as _t
                        _target = t_start + n * self.dt_model * self.pace_factor
                        _gap = _target - self.clock.wall()
                        if _gap > 0.001:
                            _t.sleep(_gap)
                        else:
                            self.pace_lag_s = max(self.pace_lag_s, -_gap)
                if n == 1:
                    self.log.write("CONTROL_EFFECTIVE", phase=auth.phase,
                                   source="executor", seg_id=seg.seg_id,
                                   grant_id=seg.grant_id, pose_seq=seg.pose_seq,
                                   kind=seg.kind, cmd_wall=round(now, 4),
                                   eff_wall=round(self.clock.wall(), 4),
                                   eff_sim=round(self.clock.sim, 4))
                if n % max(1, self.substeps // 2) == 0 or n == 1:
                    tr = self.scene.truth()
                    row = {"wall_s": round(self.clock.wall(), 4),
                           "sim_s": round(self.clock.sim, 4),
                           "q_cmd": [round(float(x), 5) for x in q_cmd],
                           "q_meas": [round(float(x), 5) for x in self.q_measured()],
                           "tip_W": [round(float(x), 6) for x in tr["tip_W"]],
                           "tip_axis": [round(float(x), 6) for x in self.tip_axis()],
                           "seg_id": seg.seg_id, "kind": seg.kind,
                           "pose_seq": getattr(pose, "seq", None),
                           "truth_bone_x": [round(float(x), 6) for x in tr["x_WB"]],
                           "obj_wall": round(self.clock.wall(), 4)}
                    rows.append(row)
                    if self.traj_writer:
                        self.traj_writer(row)
            if not completed:
                break

        # ★ 归还"正在执行"的标记，并**把这一段的结局一起交给授权层**。
        #   授权层靠它区分三种情形（审查 P0-3 / 复审第四轮 §1）：
        #     · 正常走完   —— 段与段之间，空闲到期可以续签；
        #     · 跑了一半停 —— 针已经动过，不许把下一段当"什么都没发生"接着跑；
        #     · 一步没走   —— 等价于没动。
        #   旧实现只清 `running`，于是"跑了 3 步被 TTL 停掉"与"段间空闲"在
        #   授权层眼里完全一样，下一段照样获批。
        try:
            auth.finish_segment(seg, self.clock.wall(), completed=completed,
                                reason=reason, n_steps=n)
        except Exception:
            pass
        self.busy["exec"] = False
        tip_now = self.tip()
        # 段内被停机锁打断时，把"锁置位"到"本段真的让开"之间的延迟记下来。
        _stop_at = (auth.stop_lock or {}).get("at_wall")
        _abort_delay = (None if (_stop_at is None or completed)
                        else round(self.clock.wall() - float(_stop_at), 4))
        res = {"seg_id": seg.seg_id, "kind": seg.kind, "completed": completed,
               "q_delta": round(float(np.max(np.abs(self.q_measured() - seg.q_from))), 5),
               "q_to_delta": round(float(np.max(np.abs(np.asarray(seg.q_to) - seg.q_from))), 5),
               "tip_move_mm": round(float(np.linalg.norm(tip_now - tip_start))*1000, 3),
               "reason": reason, "n_steps": n, "rows": rows, "yields": yields,
               "stop_to_abort_s": _abort_delay,
               "duration_s": round(self.clock.wall() - t_start, 4),
               "rev_epoch": auth.rev_epoch, "grant_id": seg.grant_id}
        self.last_result = res
        self.log.write("SEGMENT_DONE" if completed else "SEGMENT_ABORTED",
                       phase=auth.phase, source="executor", seg_id=seg.seg_id,
                       kind=seg.kind, n_steps=n, reason=reason or None,
                       yields=yields, stop_to_abort_s=_abort_delay,
                       duration_s=res["duration_s"])
        return res

    # ---------- 停驱动与制动 ---------- #
    def brake(self, axis_W, stop_window_s=0.4, vel_eps_mm_s=1.0):
        """撤销后：保持当前指令，推进物理直到尖端速度低于阈值。

        返回：{stop_wall, stop_sim, extra_fwd_mm, decel_s, samples}
        """
        self.busy["exec"] = True
        q_hold = self.q_measured()
        tip0 = self.tip()
        axis = np.asarray(axis_W, float)
        axis = axis / (np.linalg.norm(axis) or 1.0)
        t0 = self.clock.wall()
        samples = []
        stopped_wall = None
        while self.clock.wall() - t0 <= stop_window_s:
            # 制动观察窗必须按墙钟推进：仿真不能跑到墙钟前面去
            if self.clock.sim >= self.clock.wall():
                import time as _t
                _t.sleep(0.0005)
                continue
            self.data.ctrl[:6] = q_hold + self.data.qfrc_bias[:6] / self.kp
            self.step_physics()
            v = self.tip_speed_mm_s()
            tip = self.tip()
            samples.append({"wall_s": round(self.clock.wall(), 4),
                            "sim_s": round(self.clock.sim, 4),
                            "tip_W": [round(float(x), 6) for x in tip],
                            "speed_mm_s": round(v, 3),
                            "fwd_mm": round(float((tip - tip0) @ axis) * 1000, 3)})
            if v < vel_eps_mm_s and stopped_wall is None:
                stopped_wall = self.clock.wall()        # 首次达到停止判据，但继续观察窗口
        stop_s = next((x for x in samples if x["speed_mm_s"] < vel_eps_mm_s), None)
        fwd_at_stop = 0.0 if stop_s is None else float(stop_s["fwd_mm"])
        fwd_end = 0.0 if not samples else float(samples[-1]["fwd_mm"])
        out = {"stop_wall": None if stopped_wall is None else round(stopped_wall, 4),
               "extra_fwd_at_stop_mm": round(fwd_at_stop, 3),
               "post_stop_drift_mm": round(fwd_end - fwd_at_stop, 3),
               "stop_sample_wall": None if stop_s is None else stop_s["wall_s"],
               "stop_sim": round(self.clock.sim, 4),
               "decel_s": None if stopped_wall is None else round(stopped_wall - t0, 4),
               "extra_fwd_mm": round(max([abs(s_["fwd_mm"]) for s_ in samples] or [0.0]), 3),
               "extra_fwd_signed_mm": round(float((self.tip() - tip0) @ axis) * 1000, 3),
               "samples": samples[-12:]}
        self.busy["exec"] = False
        self.log.write("BRAKE_DONE", source="executor",
                       stop_wall=out["stop_wall"], decel_s=out["decel_s"],
                       extra_fwd_mm=out["extra_fwd_mm"],
                       extra_fwd_at_stop_mm=out.get("extra_fwd_at_stop_mm"),
                       post_stop_drift_mm=out.get("post_stop_drift_mm"),
                       stop_sample_wall=out.get("stop_sample_wall"),
                       n_samples=len(samples))
        return out
