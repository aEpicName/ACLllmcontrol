# -*- coding: utf-8 -*-
"""Registration：把「估个位姿」变成可核验、带版本的配准产物。

设计书要求
----------
* `T(B←CT) = T(B←S)·T(S←CT)`：分解要显式，不能把一次四点拟合的结果直接当世界位姿用；
* 三点拟合、**第四点留作 Q 独立核验**，Q 优先选靠近轨道的那一点；
* 每份配准发布变换、质量、独立核验误差、`calib_rev`、`reg_version`、`pose_seq`；
* 视图数、重投影残差、点间距、相机采集时差、位姿年龄五项分别记录。

本模块只用 numpy，不碰 MuJoCo，可离线单测。
"""
from dataclasses import dataclass, field

import numpy as np


def kabsch(P, Q):
    """CT(A) → S(B) 的刚体最小二乘。P、Q 是 N×3 对应点。"""
    P = np.asarray(P, float)
    Q = np.asarray(Q, float)
    if P.shape != Q.shape or P.shape[0] < 3:
        return None, None, None
    pc, qc = P.mean(0), Q.mean(0)
    H = (P - pc).T @ (Q - qc)
    U, sv, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    t = qc - R @ pc
    resid = np.linalg.norm((R @ P.T).T + t - Q, axis=1)
    return R, t, resid


@dataclass
class Registration:
    R: np.ndarray = None          # T(S←CT) 的旋转
    t: np.ndarray = None          # T(S←CT) 的平移
    reg_version: int = 0
    calib_rev: int = 0
    pose_seq: int = 0
    fit_markers: tuple = ()
    q_marker: str = ""
    q_err_mm: float = None        # 独立核验误差（未参与拟合的那一点）
    fit_rms_mm: float = None
    rms_px: float = None
    n_views: int = 0
    skew_s: float = None
    age_s: float = None
    valid: bool = False
    independent: bool = False   # 是否真的做过 Q 独立核验
    reason: str = ""

    def transform(self):
        if self.R is None:
            return None
        T = np.eye(4)
        T[:3, :3] = self.R
        T[:3, 3] = self.t
        return T

    def to_dict(self):
        return {"reg_version": self.reg_version, "calib_rev": self.calib_rev,
                "pose_seq": self.pose_seq, "fit_markers": list(self.fit_markers),
                "q_marker": self.q_marker, "q_err_mm": _r(self.q_err_mm),
                "fit_rms_mm": _r(self.fit_rms_mm), "rms_px": _r(self.rms_px),
                "n_views": self.n_views, "skew_s": _r(self.skew_s),
                "age_s": _r(self.age_s), "valid": self.valid,
                "reason": self.reason,
                "R": None if self.R is None else [list(map(float, r)) for r in self.R],
                "t": None if self.t is None else [float(x) for x in self.t]}


def _r(x, n=4):
    return None if x is None else round(float(x), n)


def solve(markers_ct, world_S, fit_markers, q_marker, q_tol_mm=2.0,
          fit_tol_mm=1.5, reg_version=0, calib_rev=0, pose_seq=0):
    """三点拟合 + 一点独立核验。

    `world_S` 是三角化得到的 S 系坐标 {marker: xyz}。Q 点**不参与拟合**，
    用它预测值与实测值之差作为配准误差的独立估计。
    """
    reg = Registration(reg_version=reg_version, calib_rev=calib_rev,
                       pose_seq=pose_seq, fit_markers=tuple(fit_markers),
                       q_marker=q_marker)
    fit = [k for k in fit_markers if k in markers_ct and k in world_S]
    if len(fit) < 3:
        reg.reason = "FIT_POINTS(%d<3)" % len(fit)
        return reg
    P = np.array([markers_ct[k] for k in fit])
    Qp = np.array([world_S[k] for k in fit])
    R, t, resid = kabsch(P, Qp)
    if R is None:
        reg.reason = "KABSCH_FAILED"
        return reg
    reg.R, reg.t = R, t
    reg.fit_rms_mm = float(np.sqrt(np.mean(resid ** 2)) * 1000.0)
    if reg.fit_rms_mm > fit_tol_mm:
        reg.reason = "FIT_RESIDUAL(%.2fmm)" % reg.fit_rms_mm
        return reg
    if q_marker and q_marker in markers_ct and q_marker in world_S:
        pred = R @ np.asarray(markers_ct[q_marker], float) + t
        reg.q_err_mm = float(np.linalg.norm(pred - np.asarray(world_S[q_marker], float))
                             * 1000.0)
        if reg.q_err_mm > q_tol_mm:
            reg.reason = "Q_CHECK(%.2fmm>%.1fmm)" % (reg.q_err_mm, q_tol_mm)
            return reg
        reg.independent = True
        reg.valid = True
        reg.reason = "OK"
        return reg
    # Q 看不到（只被一路相机看到、或被遮挡）：不假装核验过。
    # 退回全部可观测点拟合，标 independent=False，交给上层如实记账。
    allk = [k for k in markers_ct if k in world_S]
    if len(allk) >= 3:
        R2, t2, resid2 = kabsch(np.array([markers_ct[k] for k in allk]),
                                np.array([world_S[k] for k in allk]))
        if R2 is not None:
            reg.R, reg.t = R2, t2
            reg.fit_rms_mm = float(np.sqrt(np.mean(resid2 ** 2)) * 1000.0)
    reg.independent = False
    reg.valid = True
    reg.reason = "Q_UNAVAILABLE"
    return reg


def compose(bone_in_S, base_in_S=None):
    """T(B←CT) = T(B←S)·T(S←CT)。

    返回 (T_B_CT, T_B_S)。`base_in_S` 缺省为单位阵——但**不许静默假设**：
    调用方应当把基座相对 S 的位姿写进计划，这里只做乘法。
    """
    T_S_CT = np.eye(4)
    if bone_in_S is not None:
        T_S_CT[:3, :3] = np.asarray(bone_in_S[0], float)
        T_S_CT[:3, 3] = np.asarray(bone_in_S[1], float)
    T_B_S = np.eye(4) if base_in_S is None else np.asarray(base_in_S, float)
    return T_B_S @ T_S_CT, T_B_S
