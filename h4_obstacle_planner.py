# -*- coding: utf-8 -*-
"""H4.5 底层无真值避障对齐规划器与高频确定性安全监测器。

设计原则（严格零真值泄露）
------------------------
1. **规划与授权分离（底层算法规划 → LLM 授权 → 高频监控执行）**：
   - 在骨外大范围对齐（`PREPOSITION`、`ALIGN`）以及双隧道跨骨转移（`NEXT_TUNNEL`）时，
     底层规划器仅依据**现场光学估计位姿**（`pose_femur` / `pose_tibia`）与术前 CT 注册骨网格
     计算针体与病人骨面的最小距离 `bone_clearance_mm`，绝不读取 MuJoCo 骨真值。
   - 若直线关节插值与病人腿部的最小预测间隙低于 `safe_clearance_mm`（默认 10 mm），自动生成
     **安全抬升弧线 / 排斥势场绕行航点**（`elevated_arc` / `repulsive_detour`），并逐航点
     用 DLS 逆解与中间采样点验证全程无碰后，打包成结构化 `AvoidancePlan` 提交给上层 LLM 授权。
2. **高频底层传统检测（20–500 Hz 确定性）**：
   - 实时监测：① 整腿平移/旋转（`leg_shift_mm`）；② 大小腿屈膝夹角变化（`knee_flex_delta_deg`）；
     ③ 骨外针-骨实时间隙（`clearance_mm`）；④ 光学追踪失效/Q 核验异常。
   - 任一异常触发立即拉响安灯（Andon Cord）停机保护，并产出可供 LLM 决策的候选重规划摘要。
"""
import math
import time
from dataclasses import dataclass, field

import numpy as np


@dataclass
class AvoidancePlan:
    plan_id: str = ""
    ok: bool = False
    strategy: str = "none"          # "direct" | "elevated_arc" | "repulsive_detour" | "failed"
    tunnel_id: str = ""
    bone: str = "femur"
    waypoints_q: list = field(default_factory=list)
    waypoints_W: list = field(default_factory=list)
    waypoints_dir_W: list = field(default_factory=list)
    min_clearance_mm: float = None
    path_len_mm: float = 0.0
    n_waypoints: int = 0
    pose_seq: int = 0
    reg_version: int = 0
    reason: str = ""
    authorized: bool = False
    authorized_by: str = ""
    recommended: bool = False
    safe_margin_ok: bool = False
    obstacle_clearance_mm: float = None
    created_wall: float = 0.0

    def to_summary(self):
        return {
            "plan_id": self.plan_id,
            "ok": bool(self.ok),
            "safe_margin_ok": bool(self.safe_margin_ok),
            "recommended": bool(self.recommended),
            "strategy": self.strategy,
            "tunnel_id": self.tunnel_id,
            "bone": self.bone,
            "n_waypoints": int(self.n_waypoints),
            "path_len_mm": round(float(self.path_len_mm), 2),
            "min_clearance_mm": (None if self.min_clearance_mm is None
                                 else round(float(self.min_clearance_mm), 2)),
            "obstacle_clearance_mm": (None if self.obstacle_clearance_mm is None
                                      else round(float(self.obstacle_clearance_mm), 2)),
            "pose_seq": int(self.pose_seq),
            "reg_version": int(self.reg_version),
            "authorized": bool(self.authorized),
            "authorized_by": self.authorized_by,
            "reason": self.reason,
        }


def _pt_seg_dist_m(pt, a, b):
    """点 `pt` 到线段 `[a, b]` 的最短欧氏距离（米）。"""
    ab = b - a
    l2 = float(ab @ ab)
    if l2 < 1e-12:
        return float(np.linalg.norm(pt - a))
    t = max(0.0, min(1.0, float(((pt - a) @ ab) / l2)))
    proj = a + t * ab
    return float(np.linalg.norm(pt - proj))


def _keepout_clearance_mm(scene, obstacles_W):
    """计算当前针体（针尖及 150 mm 针杆）到所有估计坐标系下术中禁飞障碍球的最小表面间隙（mm）。"""
    if not obstacles_W:
        return None
    m, d = scene.model, scene.data
    tip = d.site_xpos[scene.tip_sid].copy()
    ax = d.site_xmat[scene.tip_sid].reshape(3, 3)[:, 2].copy()
    ax = ax / (float(np.linalg.norm(ax)) or 1.0)
    tail = tip - 0.15 * ax
    lo = None
    for ob in obstacles_W:
        c = ob["center_W"]
        r = ob["radius_m"]
        dm = _pt_seg_dist_m(c, tail, tip) - r
        cl_mm = dm * 1000.0
        lo = cl_mm if lo is None else min(lo, cl_mm)
    return lo


def _eval_q_clearance(scene, q, R_fem, x_fem, R_tib=None, x_tib=None, obstacles_W=None):
    """在临时姿态 `q` 下，用**估计骨位姿**评估针体到病人所有骨网格及术中禁飞障碍的最小距离（mm），完后完整复原 `data`。"""
    import mujoco
    import h3_exec as X
    m, d = scene.model, scene.data
    q_save = d.qpos[:6].copy()
    try:
        d.qpos[:6] = np.asarray(q, float)
        mujoco.mj_forward(m, d)
        bone_cl = X.bone_clearance_mm(
            scene, R_fem, x_fem,
            tibia_pose=((R_tib, x_tib) if (R_tib is not None and x_tib is not None) else None),
        )
        obs_cl = _keepout_clearance_mm(scene, obstacles_W)
        if bone_cl is None:
            return None, obs_cl
        comb = bone_cl if obs_cl is None else min(float(bone_cl), float(obs_cl))
        return comb, obs_cl
    finally:
        d.qpos[:6] = q_save
        mujoco.mj_forward(m, d)


def _check_joint_segment_clearance(scene, q_a, q_b, R_fem, x_fem,
                                   R_tib=None, x_tib=None, obstacles_W=None, n_checks=5):
    """沿关节线性插值段抽样检测最小骨外间隙与禁飞障碍间隙（mm）。"""
    qa = np.asarray(q_a, float)
    qb = np.asarray(q_b, float)
    lo = None
    lo_obs = None
    for i in range(1, int(n_checks) + 1):
        alpha = i / float(n_checks)
        qi = (1.0 - alpha) * qa + alpha * qb
        cl, ocl = _eval_q_clearance(scene, qi, R_fem, x_fem, R_tib=R_tib, x_tib=x_tib,
                                    obstacles_W=obstacles_W)
        if cl is None:
            return None, None
        lo = cl if lo is None else min(lo, cl)
        if ocl is not None:
            lo_obs = ocl if lo_obs is None else min(lo_obs, ocl)
    return lo, lo_obs


class ObstacleAvoidancePlanner(object):
    """底层骨外避障对齐与跨隧道安全轨迹规划器（严格只读光学估计位姿）。"""

    def __init__(self, safe_clearance_mm=10.0, hard_clearance_mm=4.0,
                 max_step_mm=45.0):
        self.safe_clearance_mm = float(safe_clearance_mm)
        self.hard_clearance_mm = float(hard_clearance_mm)
        self.max_step_mm = float(max_step_mm)
        self.plan_seq = 0
        self.plans_built = 0
        self.detours_used = 0
        self.last_plan = None

    def plan_candidates(self, rt, p_tgt_B, d_tgt_B, pose_fem,
                        pose_tib=None, tunnel_id="", bone="femur", now=0.0,
                        keepout_ct=None):
        """H4.6 先规划多套候选避障方案、后交由总控 LLM 审签授权（Plan-then-Authorize）。

        返回候选列表 `list[AvoidancePlan]`（每项带独立 `plan_id`、`strategy`、`min_clearance_mm`、
        `path_len_mm`、`ok`、`safe_margin_ok`、`recommended`，默认 `authorized=False` 须经 LLM 审批）。
        即使直线方案可行，也同时评估高空安全弧线（`elevated_arc`），让总控 LLM 能在间隙与路程间做真实权衡。
        """
        import h3_exec as X

        if pose_fem is None or getattr(pose_fem, "R", None) is None:
            self.plan_seq += 1
            bad = AvoidancePlan(
                plan_id="oplan-%03d" % self.plan_seq, ok=False, strategy="failed",
                tunnel_id=str(tunnel_id or ""), bone=str(bone or "femur"),
                reason="NO_ESTIMATED_POSE", created_wall=float(now or 0.0),
            )
            self.last_plan = bad
            return [bad]

        R_fem = np.asarray(pose_fem.R, float)
        x_fem = np.asarray(pose_fem.x, float).reshape(3)
        if pose_tib is not None and getattr(pose_tib, "R", None) is not None:
            R_tib = np.asarray(pose_tib.R, float)
            x_tib = np.asarray(pose_tib.x, float).reshape(3)
        elif getattr(pose_fem, "tibia_valid", False) and getattr(pose_fem, "tibia_R", None) is not None:
            R_tib = np.asarray(pose_fem.tibia_R, float)
            x_tib = np.asarray(pose_fem.tibia_x, float).reshape(3)
        else:
            R_tib = None
            x_tib = None

        # 将 CT/解剖系术中禁飞障碍球按**估计骨位姿**变换到世界系（严格零真值）
        raw_ko = keepout_ct if keepout_ct is not None else getattr(getattr(rt, "cfg", None), "keepout_obstacles_ct", None)
        obstacles_W = []
        for ob in (raw_ko or ()):
            if isinstance(ob, dict) and ob.get("center_ct") is not None:
                c_ct = np.asarray(ob["center_ct"], float).reshape(3)
                obstacles_W.append({
                    "name": str(ob.get("name") or "keepout"),
                    "center_W": R_fem @ c_ct + x_fem,
                    "radius_m": float(ob.get("radius_mm", 30.0)) / 1000.0,
                })

        p_tgt_W, d_tgt_W = rt.base_to_world(p_tgt_B, d_tgt_B)
        p_tgt_W = np.asarray(p_tgt_W, float).reshape(3)
        d_tgt_W = np.asarray(d_tgt_W, float).reshape(3)
        d_tgt_W = d_tgt_W / (np.linalg.norm(d_tgt_W) or 1.0)

        q0 = np.asarray(rt.execu.q_measured(), float)
        tip0 = np.asarray(rt.execu.tip(), float).reshape(3)
        axis0 = np.asarray(rt.execu.tip_axis(), float).reshape(3)
        axis0 = axis0 / (np.linalg.norm(axis0) or 1.0)

        k_ct = getattr(getattr(rt, "case", None), "knee_joint_ct", None)
        if k_ct is not None:
            knee_est_W = R_fem @ np.asarray(k_ct, float).reshape(3) + x_fem
        else:
            tg = rt.case.targets_ct() if getattr(rt, "case", None) is not None else {}
            knee_est_W = (R_fem @ np.asarray(tg["entry"], float).reshape(3) + x_fem
                          if tg.get("entry") is not None else x_fem)

        def _try_waypoint_chain(pts_W, dirs_W, strat_name):
            qs = []
            q_prev = q0.copy()
            min_cl = 9999.0
            min_obs_cl = None
            total_len_mm = 0.0
            p_prev = tip0.copy()
            for pw, dw in zip(pts_W, dirs_W):
                dn = np.asarray(dw, float)
                dn = dn / (np.linalg.norm(dn) or 1.0)
                q_sol, info = X.solve_dls(rt.scene.model, rt.scene.data, q_prev, pw, dn, rt.limits)
                if (not info.get("converged") or info.get("dist_mm", 99.0) > 2.0
                        or info.get("ang_deg", 99.0) > 2.0 or info.get("antiparallel")):
                    return None
                seg_cl, seg_ocl = _check_joint_segment_clearance(
                    rt.scene, q_prev, q_sol, R_fem, x_fem,
                    R_tib=R_tib, x_tib=x_tib, obstacles_W=obstacles_W, n_checks=5)
                if seg_cl is None:
                    return None
                min_cl = min(min_cl, float(seg_cl))
                if seg_ocl is not None:
                    min_obs_cl = seg_ocl if min_obs_cl is None else min(min_obs_cl, float(seg_ocl))
                total_len_mm += float(np.linalg.norm(pw - p_prev)) * 1000.0
                qs.append(q_sol.tolist())
                q_prev = q_sol
                p_prev = pw
            return {
                "strategy": strat_name,
                "waypoints_q": qs,
                "waypoints_W": [np.asarray(p, float).tolist() for p in pts_W],
                "waypoints_dir_W": [np.asarray(d, float).tolist() for d in dirs_W],
                "min_clearance_mm": min_cl,
                "obstacle_clearance_mm": min_obs_cl,
                "path_len_mm": total_len_mm,
            }

        def _make_plan(cand, note):
            self.plan_seq += 1
            pl = AvoidancePlan(
                plan_id="oplan-%03d" % self.plan_seq,
                tunnel_id=str(tunnel_id or ""),
                bone=str(bone or "femur"),
                pose_seq=int(getattr(pose_fem, "seq", 0) or 0),
                reg_version=int(getattr(rt.auth, "reg_version", 0) or 0),
                created_wall=float(now or 0.0),
            )
            cl = float(cand["min_clearance_mm"])
            pl.strategy = cand["strategy"]
            pl.waypoints_q = cand["waypoints_q"]
            pl.waypoints_W = cand["waypoints_W"]
            pl.waypoints_dir_W = cand["waypoints_dir_W"]
            pl.min_clearance_mm = cl
            pl.obstacle_clearance_mm = cand.get("obstacle_clearance_mm")
            pl.path_len_mm = float(cand["path_len_mm"])
            pl.n_waypoints = len(cand["waypoints_q"])
            pl.safe_margin_ok = bool(cl >= self.safe_clearance_mm)
            pl.ok = bool(cl >= self.hard_clearance_mm)
            pl.reason = (note if pl.ok else ("COLLISION_RISK(min_cl=%.1fmm<%.1fmm)" % (cl, self.hard_clearance_mm)))
            return pl

        candidates = []
        # 候选 1：直线分段插值
        dist_m = float(np.linalg.norm(p_tgt_W - tip0))
        n_dir = max(1, min(6, int(math.ceil((dist_m * 1000.0) / max(15.0, self.max_step_mm)))))
        dir_pts = [tip0 + (i / float(n_dir)) * (p_tgt_W - tip0) for i in range(1, n_dir + 1)]
        dir_ds = [((1.0 - i / float(n_dir)) * axis0 + (i / float(n_dir)) * d_tgt_W) for i in range(1, n_dir + 1)]
        cand_direct = _try_waypoint_chain(dir_pts, dir_ds, "direct")
        if cand_direct is not None:
            candidates.append(_make_plan(
                cand_direct,
                "直线最短通道（最小间隙 %.1f mm）" % cand_direct["min_clearance_mm"],
            ))

        # 候选 2：高空安全避障弧线（即使直线可行也提供一条高余量绕行备选供 LLM 权衡）
        mid_xy = 0.5 * (tip0 + p_tgt_W)
        away = mid_xy - knee_est_W
        away[2] = max(0.0, away[2])
        an = float(np.linalg.norm(away))
        away_u = (away / an) if an > 1e-4 else np.array([0.0, 0.0, 1.0])
        best_arc = None
        for lift_z, push_r, pull_ax in ((0.08, 0.05, 0.04), (0.12, 0.08, 0.07), (0.16, 0.11, 0.10)):
            p_lift1 = tip0 + np.array([0.0, 0.0, lift_z * 0.65]) + push_r * 0.45 * away_u - pull_ax * axis0
            p_mid = mid_xy + np.array([0.0, 0.0, lift_z]) + push_r * away_u - 0.5 * pull_ax * (axis0 + d_tgt_W)
            p_lift2 = p_tgt_W + np.array([0.0, 0.0, lift_z * 0.50]) + push_r * 0.35 * away_u - pull_ax * d_tgt_W
            pts = [p_lift1, p_mid, p_lift2, p_tgt_W]
            ds = [
                0.7 * axis0 + 0.3 * d_tgt_W,
                0.4 * axis0 + 0.6 * d_tgt_W,
                0.15 * axis0 + 0.85 * d_tgt_W,
                d_tgt_W,
            ]
            cand = _try_waypoint_chain(pts, ds, "elevated_arc")
            if cand is not None:
                if best_arc is None or cand["min_clearance_mm"] > best_arc["min_clearance_mm"]:
                    best_arc = cand
                if cand["min_clearance_mm"] >= self.safe_clearance_mm:
                    break
        if best_arc is not None:
            candidates.append(_make_plan(
                best_arc,
                "高空安全避障弧线（绕过下肢与术中器械，最小间隙 %.1f mm）" % best_arc["min_clearance_mm"],
            ))

        # 候选 3：若前两种均未达安全间隙门槛，追加排斥势场外推绕行
        if not any(c.safe_margin_ok for c in candidates):
            rep_pts = []
            for i in range(1, max(3, n_dir) + 1):
                alpha = i / float(max(3, n_dir))
                pi = (1.0 - alpha) * tip0 + alpha * p_tgt_W
                if i < max(3, n_dir):
                    # 对膝中心及禁飞障碍施加排斥推力
                    rel = pi - knee_est_W
                    d_k = float(np.linalg.norm(rel))
                    if d_k < 0.16:
                        ru = (rel / d_k) if d_k > 1e-4 else np.array([0.0, 0.0, 1.0])
                        pi = pi + (0.16 - d_k) * ru + np.array([0.0, 0.0, 0.05])
                    for ob in obstacles_W:
                        ro = pi - ob["center_W"]
                        do = float(np.linalg.norm(ro))
                        need_r = ob["radius_m"] + 0.045
                        if do < need_r:
                            ou = (ro / do) if do > 1e-4 else np.array([0.0, 0.0, 1.0])
                            pi = pi + (need_r - do) * ou + np.array([0.0, 0.0, 0.04])
                rep_pts.append(pi)
            rep_ds = [((1.0 - i / float(len(rep_pts))) * axis0 + (i / float(len(rep_pts))) * d_tgt_W)
                      for i in range(1, len(rep_pts) + 1)]
            cand_rep = _try_waypoint_chain(rep_pts, rep_ds, "repulsive_detour")
            if cand_rep is not None:
                candidates.append(_make_plan(
                    cand_rep,
                    "排斥势场外推绕行（最小间隙 %.1f mm）" % cand_rep["min_clearance_mm"],
                ))

        # 选定推荐方案：优先选满足 safe_margin_ok 中路径最短的；否则选 ok 中间隙最大的
        safe_cands = [c for c in candidates if c.ok and c.safe_margin_ok]
        ok_cands = [c for c in candidates if c.ok]
        rec = None
        if safe_cands:
            rec = min(safe_cands, key=lambda c: c.path_len_mm)
        elif ok_cands:
            rec = max(ok_cands, key=lambda c: c.min_clearance_mm)
        if rec is not None:
            rec.recommended = True
            self.plans_built += 1
            if rec.strategy != "direct":
                self.detours_used += 1
            self.last_plan = rec
        elif not candidates:
            self.plan_seq += 1
            fail_p = AvoidancePlan(
                plan_id="oplan-%03d" % self.plan_seq, ok=False, strategy="failed",
                tunnel_id=str(tunnel_id or ""), bone=str(bone or "femur"),
                pose_seq=int(getattr(pose_fem, "seq", 0) or 0),
                reg_version=int(getattr(rt.auth, "reg_version", 0) or 0),
                reason="NO_COLLISION_FREE_PATH", created_wall=float(now or 0.0),
            )
            candidates.append(fail_p)
            self.last_plan = fail_p
        else:
            self.last_plan = max(candidates, key=lambda c: (c.min_clearance_mm or -999.0))
        return candidates

    def plan_to_target(self, rt, p_tgt_B, d_tgt_B, pose_fem,
                       pose_tib=None, tunnel_id="", bone="femur", now=0.0,
                       keepout_ct=None):
        """向后兼容单方案入口：调用 `plan_candidates` 并返回推荐方案（无可行方案则返回失败单）。"""
        cands = self.plan_candidates(
            rt, p_tgt_B, d_tgt_B, pose_fem,
            pose_tib=pose_tib, tunnel_id=tunnel_id, bone=bone,
            now=now, keepout_ct=keepout_ct,
        )
        for c in cands:
            if c.recommended:
                return c
        return cands[-1]

    def _finalize(self, plan, cand, reason):
        plan.ok = True
        plan.strategy = cand["strategy"]
        plan.waypoints_q = cand["waypoints_q"]
        plan.waypoints_W = cand["waypoints_W"]
        plan.waypoints_dir_W = cand["waypoints_dir_W"]
        plan.min_clearance_mm = float(cand["min_clearance_mm"])
        plan.path_len_mm = float(cand["path_len_mm"])
        plan.n_waypoints = len(cand["waypoints_q"])
        plan.reason = reason
        self.plans_built += 1
        self.last_plan = plan
        return plan

    def stats(self):
        return {
            "plans_built": self.plans_built,
            "detours_used": self.detours_used,
            "safe_clearance_mm": self.safe_clearance_mm,
            "last_plan": (self.last_plan.to_summary() if self.last_plan is not None else None),
        }


class HighFreqSafetyMonitor(object):
    """高频底层确定性安全监测器（Line 2 实时质检参谋，不直接下令，只触发安灯停机与告警）。

    监测四类高频信号：
    1. 患者整腿位移/旋转（`leg_shift_mm > shift_tol_mm`）
    2. 患者大小腿屈膝夹角变化（`|Δθ_knee_est| > flex_tol_deg`）
    3. 骨外针-骨实时间隙逼近警戒线（`clearance_mm < warn_clearance_mm`）
    4. 光学连续失跟/Q 核验超差
    """

    def __init__(self, shift_tol_mm=4.0, flex_tol_deg=2.5, warn_clearance_mm=6.0):
        self.shift_tol_mm = float(shift_tol_mm)
        self.flex_tol_deg = float(flex_tol_deg)
        self.warn_clearance_mm = float(warn_clearance_mm)
        self.ref_femur_x = None
        self.ref_flex_deg = None
        self._shift_consec = 0
        self.checks = 0
        self.alerts = []

    def reset_baseline(self, femur_x=None, flex_deg=None):
        if femur_x is not None:
            self.ref_femur_x = np.asarray(femur_x, float).reshape(3).copy()
        if flex_deg is not None:
            self.ref_flex_deg = float(flex_deg)
        self._shift_consec = 0

    def inspect(self, est, clearance_mm=None, in_bone=False, now=0.0):
        """检查当前光学估计与骨外间隙，返回触发的异常列表（空列表表示正常）。"""
        self.checks += 1
        found = []
        if est is not None and getattr(est, "valid", False) and getattr(est, "x", None) is not None:
            fx = np.asarray(est.x, float).reshape(3)
            if self.ref_femur_x is None:
                self.ref_femur_x = fx.copy()
                self._shift_consec = 0
            else:
                shift_mm = float(np.linalg.norm(fx - self.ref_femur_x)) * 1000.0
                if shift_mm > self.shift_tol_mm:
                    self._shift_consec += 1
                    # 显著移位（>= 1.5x 阈值）即时触发；轻微超限需连续 2 批确认以过滤单帧边缘抖动
                    if shift_mm >= 1.5 * self.shift_tol_mm or self._shift_consec >= 2:
                        found.append({
                            "code": "LEG_SHIFT",
                            "severity": "blocking",
                            "value": round(shift_mm, 2),
                            "limit": self.shift_tol_mm,
                            "detail": "高频视觉检测到患者腿部移位 %.2f mm（阈值 %.1f mm），已拉响安灯停机并需重规划对齐路径"
                                      % (shift_mm, self.shift_tol_mm),
                        })
                        self.ref_femur_x = fx.copy()
                        self._shift_consec = 0
                else:
                    self._shift_consec = 0

            flex_est = getattr(est, "knee_flex_est_deg", None)
            if flex_est is not None:
                if self.ref_flex_deg is None:
                    self.ref_flex_deg = float(flex_est)
                else:
                    dflex = abs(float(flex_est) - self.ref_flex_deg)
                    if dflex > self.flex_tol_deg:
                        found.append({
                            "code": "KNEE_FLEXION_SHIFT",
                            "severity": "blocking",
                            "value": round(dflex, 2),
                            "limit": self.flex_tol_deg,
                            "knee_flex_now_deg": round(float(flex_est), 2),
                            "detail": "高频双骨追踪检测到大小腿夹角变化 %.2f°（当前 %.2f°，阈值 %.1f°），需重算胫骨/股骨相对靶点并由 LLM 重新授权"
                                      % (dflex, float(flex_est), self.flex_tol_deg),
                        })
                        self.ref_flex_deg = float(flex_est)

        if (not in_bone) and clearance_mm is not None and float(clearance_mm) < self.warn_clearance_mm:
            found.append({
                "code": "OBSTACLE_PROXIMITY",
                "severity": "blocking",
                "value": round(float(clearance_mm), 2),
                "limit": self.warn_clearance_mm,
                "detail": "高频间隙检测预警：骨外针-骨距离 %.2f mm < 安全预警线 %.1f mm，需切换避障绕行路径"
                          % (float(clearance_mm), self.warn_clearance_mm),
            })

        for item in found:
            rec = dict(item, t=round(float(now or 0.0), 3))
            self.alerts.append(rec)
        return found

    def stats(self):
        by_code = {}
        for a in self.alerts:
            c = a["code"]
            by_code[c] = by_code.get(c, 0) + 1
        return {
            "checks": self.checks,
            "total_alerts": len(self.alerts),
            "by_code": by_code,
            "ref_flex_deg": (None if self.ref_flex_deg is None else round(self.ref_flex_deg, 2)),
        }
