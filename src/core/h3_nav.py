# -*- coding: utf-8 -*-
"""H3 动态导航：渲染 → 颜色识别标识物 → 三角化 + Kabsch → 带时间戳的骨位姿估计。

与 H2v2 的差别
--------------
* H2v2 的识别由 LLM 读图完成（每轮一次 API 往返，数秒）。H3 的主闭环不允许等待模型：
  普通跟踪帧走本地检测（CPU 颜色分割 + 连通域质心），模型只在阶段决策时介入。
* 每帧带**采集时刻**（墙钟），位姿估计带 `pose_seq`（每次有效估计递增）与 `capture_wall`。
* 质量门：视图数、重投影残差、标识物间距一致性、绿球自检。任一不过 → `valid=False`，
  由执行端按"失跟"处理（撤销 + 重获），而不是继续用旧位姿。
"""
import time
from dataclasses import dataclass, field

import numpy as np

import h1_v3 as H
import mujoco
from e6d_v3_tools import solve_T

MARKERS = ("M1", "M2", "M3", "M4")
TIBIA_MARKERS = ("T1", "T2", "T3", "T4")
# 颜色阈值（HSV）：H 归一化到 0..1（股骨 4 色 + 静态绿球 + 胫骨 4 色，9 通道零重叠）
HUES = {"M1": (0.96, 0.04), "M2": (0.55, 0.75), "M3": (0.12, 0.215), "M4": (0.78, 0.895),
        "ref": (0.285, 0.45)}
TIBIA_HUES = {
    "T1": (0.055, 0.110),   # Orange
    "T2": (0.460, 0.540),   # Cyan
    "T3": (0.222, 0.278),   # Lime
    "T4": (0.905, 0.955),   # Rose
}
SAT_MIN = 0.70      # 标识物是高饱和纯色；机械臂连杆 S≈0.38，必须挡掉
VAL_MIN = 0.25
AREA_MIN = 40       # 单位 px（1280×960 下球面积 200–1000）
AREA_MAX = 3000


def rgb_to_hsv(img):
    """uint8/float RGB -> HSV（0..1）。纯 numpy，避免图像库往返。"""
    a = img[..., :3].astype(np.float32) / 255.0
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    mx = a.max(axis=-1)
    mn = a.min(axis=-1)
    d = mx - mn
    h = np.zeros_like(mx)
    mask = d > 1e-6
    # 按最大分量分段
    rmask = mask & (mx == r)
    gmask = mask & (mx == g) & ~rmask
    bmask = mask & (mx == b) & ~rmask & ~gmask
    h[rmask] = ((g - b)[rmask] / d[rmask]) % 6.0
    h[gmask] = ((b - r)[gmask] / d[gmask]) + 2.0
    h[bmask] = ((r - g)[bmask] / d[bmask]) + 4.0
    h = h / 6.0
    s = np.where(mx > 1e-6, d / np.maximum(mx, 1e-6), 0.0)
    return h, s, mx


def _component_centroid(mask):
    """最大连通域的质心与包围盒。返回 None 表示没有连通域。"""
    from scipy import ndimage
    lab, n = ndimage.label(mask)
    if n == 0:
        return None
    sizes = ndimage.sum(mask, lab, index=np.arange(1, n + 1))
    k = int(np.argmax(sizes)) + 1
    ys, xs = np.nonzero(lab == k)
    if xs.size < AREA_MIN or xs.size > AREA_MAX:
        return None
    bb = [int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())]
    return {"u": float(xs.mean()), "v": float(ys.mean()), "area": int(xs.size),
            "bbox": bb,
            "u_b": 0.5 * (bb[0] + bb[1]), "v_b": 0.5 * (bb[2] + bb[3])}


def detect(img, include_tibia=False):
    """在一张 RGB 图里找股骨 4 个标识物、绿球（及可选胫骨 4 个标识物）。返回 {name: obs}。"""
    h, s, v = rgb_to_hsv(img)
    out = {}
    table = dict(HUES)
    if include_tibia:
        table.update(TIBIA_HUES)
    for name, (lo, hi) in table.items():
        if lo < hi:
            m = (h >= lo) & (h <= hi)
        else:                                  # 红色跨 0
            m = (h >= lo) | (h <= hi)
        m = m & (s >= SAT_MIN) & (v >= VAL_MIN)
        c = _component_centroid(m)
        if c is not None:
            out[name] = c
    return out


def mask_markers(img, names, radius=None):
    """把指定标识物的**像素**涂掉（供遮挡场景用）。

    审查第 9 条：原场景在检测之后删检测点，图像本身没变，于是"遮挡批次"与
    "正常批次"在同一路相机内 RGB 逐字节相同，任何视觉模型都不可能分出差异。
    这里改成直接改像素：以该标识物检测到的质心为中心，用它周围的局部底色覆盖。
    """
    import numpy as np
    out = img.copy()
    det = detect(img)
    h, w = out.shape[0], out.shape[1]
    for name in names:
        obs = det.get(name)
        if not obs:
            continue
        cx, cy = int(obs["u"]), int(obs["v"])
        bb = obs.get("bbox") or [cx - 8, cx + 8, cy - 8, cy + 8]
        span = max(bb[1] - bb[0] + 1, bb[3] - bb[2] + 1)
        r = int(radius if radius is not None else max(span * 0.8, 10))
        y0, y1 = max(0, cy - r), min(h, cy + r + 1)
        x0, x1 = max(0, cx - r), min(w, cx + r + 1)
        pad = out[max(0, y0 - r):y0, x0:x1]           # 取正上方一条作底色
        if pad.size:
            fill = pad.reshape(-1, 3).mean(axis=0).astype(np.uint8)
        else:
            fill = np.array([24, 24, 24], dtype=np.uint8)
        out[y0:y1, x0:x1] = fill
    return out


@dataclass
class PoseEstimate:
    seq: int = 0
    capture_wall: float = 0.0
    R: np.ndarray = None
    x: np.ndarray = None
    valid: bool = False
    reason: str = ""
    reg: object = None          # h6_registration.Registration（三点拟合 + Q 核验）
    rms_px: float = None
    n_markers: int = 0
    views: dict = field(default_factory=dict)
    ref_err_mm: float = None
    spacing_err_mm: float = None
    det_ms: float = None
    render_ms: dict = field(default_factory=dict)
    age_s: float = None
    skew_s: float = 0.0
    dropped: list = field(default_factory=list)
    ref_views: list = field(default_factory=list)
    cams_seen: list = field(default_factory=list)
    # H4.5 胫骨独立光学刚体估计与现场纯视觉屈膝角变化量（零真值）
    tibia_R: np.ndarray = None
    tibia_x: np.ndarray = None
    tibia_valid: bool = False
    tibia_reg: object = None
    tibia_rms_px: float = None
    knee_flex_est_deg: float = None

    def pose(self):
        return self.R, self.x

    def tibia_pose(self):
        return self.tibia_R, self.tibia_x


class Navigator(object):
    """本地导航：帧 → 骨位姿估计。不做阶段决策，不读真值。"""

    def __init__(self, markers_ct, ref_point_W, cams, width, height,
                 rms_tol_px=4.0, ref_tol_mm=5.0, spacing_tol_mm=3.0, min_markers=3,
                 skew_tol_s=0.10, fit_markers=(), q_marker="",
                 q_tol_mm=2.0, fit_tol_mm=1.5,
                 tibia_markers_ct=None, tibia_fit_markers=(), tibia_q_marker=""):
        self.markers_ct = {k: np.asarray(v, float) for k, v in markers_ct.items()}
        self.tibia_markers_ct = ({k: np.asarray(v, float) for k, v in (tibia_markers_ct or {}).items()}
                                 if tibia_markers_ct else {})
        self.tibia_fit_markers = tuple(tibia_fit_markers or ())
        self.tibia_q_marker = str(tibia_q_marker or "")
        self.ref_point_W = np.asarray(ref_point_W, float)
        self.cams = list(cams)
        self.w, self.h = int(width), int(height)
        self.rms_tol_px = float(rms_tol_px)
        self.ref_tol_mm = float(ref_tol_mm)
        self.spacing_tol_mm = float(spacing_tol_mm)
        self.min_markers = int(min_markers)
        # 审查第 4 条：时差算出来了却没用。同一帧组内两路相差超过上限时，
        # 三角化把不同时刻的像素当成同时刻，位姿是错的。
        self.skew_tol_s = float(skew_tol_s)
        # 设计书：三点拟合 + 第四点 Q 独立核验。Q 不参与拟合，只用来看预测与实测差多少。
        # 未配置时退回旧的"全部点一起拟合"，但那不算通过独立核验。
        self.fit_markers = tuple(fit_markers or ())
        self.q_marker = str(q_marker or "")
        self.q_tol_mm = float(q_tol_mm)
        self.fit_tol_mm = float(fit_tol_mm)
        self.seq = 0
        self.last_capture = None
        self.n_stale = 0
        self.area_ref = {}
        self.dropped = []
        self._ct_dist = self._pairwise_ct()

    def _pairwise_ct(self):
        ks = [k for k in MARKERS if k in self.markers_ct]
        d = {}
        for i in range(len(ks)):
            for j in range(i + 1, len(ks)):
                d[(ks[i], ks[j])] = float(np.linalg.norm(
                    self.markers_ct[ks[i]] - self.markers_ct[ks[j]]))
        return d

    def render(self, model, data, renderer=None, occlude=None):
        """渲染一帧组。每台相机单独记时刻与耗时。返回 (frames, render_ms, renderer)。

        ``occlude`` = {camera: [marker, ...]}：渲染后**直接改像素**再交给下游，
        导航与视觉监督拿到的是同一份被遮挡的图。
        """
        ms = {}
        frames = []
        r = renderer or mujoco.Renderer(model, height=self.h, width=self.w)
        for cam in self.cams:
            t0 = time.monotonic()
            r.update_scene(data, camera=cam)
            img = r.render()
            if occlude and occlude.get(cam):
                img = mask_markers(img, occlude[cam])
            ms[cam] = round((time.monotonic() - t0) * 1000, 1)
            frames.append((cam, img, time.monotonic()))
        return frames, ms, r

    def estimate(self, frames, camparams, wall_now, drop=None):
        """frames: [(cam, img, capture_wall)]。返回 PoseEstimate。"""
        t0 = time.monotonic()
        obs, per_view, dropped = {}, {}, []
        raw_obs, raw_views = {}, {}
        ref_obs = {}
        tibia_obs = {}
        use_tibia = bool(getattr(self, "tibia_markers_ct", None))
        for cam, img, cap_wall in frames:
            det = detect(img, include_tibia=use_tibia)
            if drop:
                pairs = drop if isinstance(drop, list) else [drop]
                for (dc, dm) in pairs:
                    if dc == cam and dm in det:
                        det.pop(dm, None)       # 场景注入：该相机该标识物被遮挡
            pts = {}
            for k in MARKERS:
                if k not in det:
                    continue
                a = det[k]["area"]
                key = (cam, k)
                ref = self.area_ref.get(key)
                if ref is None:
                    self.area_ref[key] = float(a)
                elif a < 0.55 * ref or a > 1.8 * ref:
                    # 面积异常 → 被机械臂/骨遮挡或与别的东西粘连，质心会偏
                    dropped.append("%s/%s(%.0f vs %.0f)" % (cam, k, a, ref))
                    continue
                else:
                    self.area_ref[key] = 0.85 * ref + 0.15 * float(a)
                pts[k] = [det[k]["u_b"], det[k]["v_b"]]
                per_view.setdefault(k, []).append(cam)
            if pts:
                obs[cam] = pts
            if use_tibia:
                tpts = {}
                for tk in TIBIA_MARKERS:
                    if tk in det:
                        tpts["M" + tk[1]] = [det[tk]["u_b"], det[tk]["v_b"]]
                if tpts:
                    tibia_obs[cam] = tpts
            raw = {}
            for k in MARKERS:
                if k in det:
                    raw[k] = [det[k]["u_b"], det[k]["v_b"]]
                    raw_views.setdefault(k, []).append(cam)
            if "ref" in det:
                ref_obs[cam] = {"ref": [det["ref"]["u_b"], det["ref"]["v_b"]]}
            if raw:
                raw_obs[cam] = raw
        caps = [f[2] for f in frames] if frames else []
        if caps and self.last_capture is not None and min(caps) <= self.last_capture + 1e-9:
            est0 = PoseEstimate(capture_wall=min(caps), det_ms=0.0)
            est0.reason = "STALE_FRAME_DISCARDED"
            self.n_stale += 1
            return est0
        # 回退：过滤后不足以解算时，退回未过滤的观测（宁可质心略偏，也不要丢跟踪）
        n_ok = sum(1 for k in MARKERS if len(per_view.get(k, [])) >= 2)
        if n_ok < self.min_markers and raw_obs:
            obs, per_view, dropped = raw_obs, raw_views, dropped + ["FILTER_FALLBACK"]
        cap = min(caps) if caps else None          # 最老参与帧的采集时刻（观测年龄按它算）
        est_skew = (max(caps) - min(caps)) if caps else 0.0
        meas_ms = round((time.monotonic() - t0) * 1000, 1)
        est = PoseEstimate(capture_wall=cap, det_ms=meas_ms)
        est.skew_s = est_skew
        est.views = {k: len(v) for k, v in per_view.items()}
        est.cams_seen = sorted(obs.keys())
        self.dropped = dropped
        est.dropped = dropped
        if not obs:
            est.reason = "NO_DETECTION"
            return est
        sol = solve_T(obs, self.markers_ct, camparams)
        if "T_W_CT" not in sol:
            est.reason = "TRIANGULATION_FAILED: %s" % str(sol.get("error"))[:80]
            est.n_markers = len((sol.get("per_marker") or {}))
            return est
        world = sol.get("triangulated_world_m") or {}
        if self.fit_markers and self.q_marker:
            import h6_registration as RG
            reg = RG.solve(self.markers_ct, world, self.fit_markers, self.q_marker,
                           q_tol_mm=self.q_tol_mm, fit_tol_mm=self.fit_tol_mm,
                           reg_version=getattr(self, "reg_version_in", 0),
                           calib_rev=getattr(self, "calib_rev_in", 0))
            # H4.5 鲁棒多目离群视角剔除（纯现场像素）：当 3 路相机中 1 路被机械臂轻微遮挡
            # 拉偏质心导致 REG_Q_CHECK 失败或 rms_px>1.5 时，尝试逐个剔除单路异常相机，
            # 若 2 路干净相机同时满足 q_err<=q_tol 且 rms_px<1.2，则采纳干净双目解。
            if (not reg.valid or float(sol.get("rms_reproj_px") or 0.0) > 1.5) and len(obs) >= 3:
                best_sub = None
                for drop_cam in list(obs.keys()):
                    sub_obs = {c: v for c, v in obs.items() if c != drop_cam}
                    sub_sol = solve_T(sub_obs, self.markers_ct, camparams)
                    if "T_W_CT" not in sub_sol:
                        continue
                    sub_w = sub_sol.get("triangulated_world_m") or {}
                    sub_reg = RG.solve(self.markers_ct, sub_w, self.fit_markers, self.q_marker,
                                       q_tol_mm=self.q_tol_mm, fit_tol_mm=self.fit_tol_mm,
                                       reg_version=getattr(self, "reg_version_in", 0),
                                       calib_rev=getattr(self, "calib_rev_in", 0))
                    sub_rms = float(sub_sol.get("rms_reproj_px") or 99.0)
                    if sub_reg.valid and sub_rms <= 1.2:
                        score = (sub_reg.q_err_mm if sub_reg.q_err_mm is not None else 1.5) + 0.5 * sub_rms
                        if best_sub is None or score < best_sub[0]:
                            best_sub = (score, drop_cam, sub_sol, sub_reg)
                if best_sub is not None:
                    _, _dc, sol, reg = best_sub
                    dropped.append("OUTLIER_VIEW(%s)" % _dc)
                    est.dropped = list(dropped)
            est.reg = reg
            if not reg.valid:
                est.reason = "REG_%s" % reg.reason
                est.n_markers = int(sol.get("n_markers_triangulated") or 0)
                est.rms_px = float(sol.get("rms_reproj_px") or float("nan"))
                return est
            est.R, est.x = reg.R.copy(), reg.t.copy()
            if not reg.independent:
                est.reg_note = reg.reason
        else:
            T = np.asarray(sol["T_W_CT"], float)
            est.R, est.x = T[:3, :3].copy(), T[:3, 3].copy()

        # H4.5 胫骨独立光学刚体估计 + 现场纯视觉屈膝角变化量（零真值）
        if use_tibia and len(tibia_obs) >= 2:
            t_ct_m = {"M" + k[1]: v for k, v in self.tibia_markers_ct.items()}
            t_sol = solve_T(tibia_obs, t_ct_m, camparams)
            if "T_W_CT" in t_sol:
                import h6_registration as RG
                tw = {"T" + k[1]: v for k, v in (t_sol.get("triangulated_world_m") or {}).items()}
                t_fit = self.tibia_fit_markers or tuple(sorted(self.tibia_markers_ct.keys())[:3])
                t_q = self.tibia_q_marker or [k for k in sorted(self.tibia_markers_ct.keys()) if k not in t_fit][0]
                t_reg = RG.solve(self.tibia_markers_ct, tw, t_fit, t_q,
                                 q_tol_mm=self.q_tol_mm, fit_tol_mm=self.fit_tol_mm,
                                 reg_version=getattr(self, "reg_version_in", 0),
                                 calib_rev=getattr(self, "calib_rev_in", 0))
                if (not t_reg.valid or float(t_sol.get("rms_reproj_px") or 0.0) > 1.5) and len(tibia_obs) >= 3:
                    best_t = None
                    for dc in list(tibia_obs.keys()):
                        so = {c: v for c, v in tibia_obs.items() if c != dc}
                        ss = solve_T(so, t_ct_m, camparams)
                        if "T_W_CT" not in ss:
                            continue
                        sw = {"T" + k[1]: v for k, v in (ss.get("triangulated_world_m") or {}).items()}
                        sr = RG.solve(self.tibia_markers_ct, sw, t_fit, t_q,
                                      q_tol_mm=self.q_tol_mm, fit_tol_mm=self.fit_tol_mm,
                                      reg_version=getattr(self, "reg_version_in", 0),
                                      calib_rev=getattr(self, "calib_rev_in", 0))
                        srms = float(ss.get("rms_reproj_px") or 99.0)
                        if sr.valid and srms <= 1.2:
                            sc_t = (sr.q_err_mm if sr.q_err_mm is not None else 1.5) + 0.5 * srms
                            if best_t is None or sc_t < best_t[0]:
                                best_t = (sc_t, ss, sr)
                    if best_t is not None:
                        _, t_sol, t_reg = best_t
                est.tibia_reg = t_reg
                est.tibia_rms_px = float(t_sol.get("rms_reproj_px") or float("nan"))
                if t_reg.valid and t_reg.R is not None:
                    est.tibia_R = t_reg.R.copy()
                    est.tibia_x = t_reg.t.copy()
                    est.tibia_valid = True
                    if est.R is not None:
                        R_rel = est.R.T @ est.tibia_R
                        est.knee_flex_est_deg = round(
                            float(np.degrees(np.arccos(np.clip((np.trace(R_rel) - 1.0) / 2.0, -1.0, 1.0)))),
                            3,
                        )
        est.rms_px = float(sol.get("rms_reproj_px") or float("nan"))
        est.n_markers = int(sol.get("n_markers_triangulated") or 0)
        # 绿球自检：三角化 ref 与已知世界坐标比较（ref 世界固定，不随骨动）
        ref = self._ref_check(ref_obs, camparams)
        est.ref_views = sorted(ref_obs)
        est.ref_err_mm = ref
        est.spacing_err_mm = self._spacing_check(sol)
        est.valid = self._gate(est)
        if not est.valid and not est.reason:
            est.reason = self._gate_reason(est)
        if est.valid:
            self.seq += 1
            est.seq = self.seq
            self.last_capture = cap
        est.age_s = None if cap is None else round(wall_now - cap, 3)
        return est

    # ---------- 质量门 ---------- #
    def _gate(self, est):
        if est.R is None or est.n_markers < self.min_markers:
            return False
        if est.rms_px is not None and not (est.rms_px <= self.rms_tol_px):
            return False
        if est.ref_err_mm is not None and est.ref_err_mm > self.ref_tol_mm:
            return False
        if est.spacing_err_mm is not None and est.spacing_err_mm > self.spacing_tol_mm:
            return False
        if est.skew_s is not None and self.skew_tol_s > 0                 and est.skew_s > self.skew_tol_s:
            return False
        return True

    def _gate_reason(self, est):
        if est.n_markers < self.min_markers:
            return "FEW_MARKERS(%d)" % est.n_markers
        if est.rms_px is not None and est.rms_px > self.rms_tol_px:
            return "RMS_HIGH(%.2f px)" % est.rms_px
        if est.ref_err_mm is not None and est.ref_err_mm > self.ref_tol_mm:
            return "REF_ERR(%.2f mm)" % est.ref_err_mm
        if est.spacing_err_mm is not None and est.spacing_err_mm > self.spacing_tol_mm:
            return "SPACING_ERR(%.2f mm)" % est.spacing_err_mm
        if est.skew_s is not None and self.skew_tol_s > 0                 and est.skew_s > self.skew_tol_s:
            return "FRAME_SKEW(%.3f s > %.3f s)" % (est.skew_s, self.skew_tol_s)
        return "GATE_FAILED"

    def _spacing_check(self, sol):
        """三角化出的标识物两两距离 vs CT 距离，取最大偏差（mm）。"""
        world = sol.get("triangulated_world_m") or {}
        ks = [k for k in MARKERS if k in world]
        worst = 0.0
        for i in range(len(ks)):
            for j in range(i + 1, len(ks)):
                a, b = ks[i], ks[j]
                d_w = float(np.linalg.norm(np.asarray(world[a]) - np.asarray(world[b])))
                d_ct = self._ct_dist.get((a, b))
                if d_ct:
                    worst = max(worst, abs(d_w - d_ct) * 1000.0)
        return worst

    def _ref_check(self, obs, camparams):
        """绿球三角化自检：与已知世界坐标比较。

        绿球（m_ref）留在静态容器 v2 上，不随骨运动，所以它可以独立校核
        「相机参数 + 像素检测」这条链路，与骨是否移动无关。
        """
        rays = [(cam, pts["ref"]) for cam, pts in obs.items() if "ref" in pts]
        if len(rays) < 2:
            return None
        try:
            from e6d_v3_tools import _ray_of, _triangulate
            rr = [_ray_of(uv, camparams[c]) for c, uv in rays]
            P = _triangulate(rr)
            if P is None:
                return None
            return float(np.linalg.norm(P - self.ref_point_W)) * 1000.0
        except Exception:
            return None
