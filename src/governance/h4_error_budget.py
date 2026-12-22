# -*- coding: utf-8 -*-
"""H4 误差预算、标识物构型 SVD 病态监测与 H4.7 统计过程控制（SPC）领先指标引擎。

核心职责
--------
1. **标识物构型 SVD 条件数监测**（`marker_svd_metrics`）：
   四点近似共面时，刚体配准的旋转分量条件数迅速恶化。通过对去质心 3×N 坐标矩阵做奇异值分解，
   量化最小奇异值、共面比（σ3/σ1）、平面条件数（σ1/σ2）与最弱约束方向，实时预警病态构型。
2. **多视图三角化解析误差界**（`analytical_triang_error_mm`）：
   ΔZ ≈ Z² · Δd / (f · B)，与实测残差互验。
3. **六项误差预算分解**（`ErrorBudgetTracker`）：
   ε_total = {ε_calib, ε_marker, ε_triang, ε_pnp, ε_sync, ε_exec}，
   实时计算 RSS 合成界、最坏线性上界并标出主导误差项，供工具调用与 `metrics.json` 归档。
4. **H4.7 统计过程控制领先指标（`SPCControlChart`）**：
   采用 EWMA 指数加权移动平均控制图 + Western Electric 单调趋势规则，在硬红线触发之前
   捕获 `rss_total_mm`、`r_mm`、`q_err_mm`、`pose_age_s`、`planarity_ratio` 的早期退化漂移，
   主动将控制权与量化情报呈报给主导手术的 LLM（只参谋预警，绝不越权代替 LLM 决策）。
"""
import math
import numpy as np


def marker_svd_metrics(pts_3d):
    """计算 3D 标识物点集（米或毫米均可，自动保留输入单位并换算 mm）的 SVD 几何条件数。

    参数
    ----
    pts_3d : dict[str, array-like(3)] 或 array-like(N, 3)，默认单位为米（若跨度 > 5 自动按 mm 处理）。
    """
    if isinstance(pts_3d, dict):
        arr = [np.asarray(v, float).reshape(3) for v in pts_3d.values() if v is not None]
    else:
        arr = [np.asarray(v, float).reshape(3) for v in (pts_3d or []) if v is not None]
    n = len(arr)
    if n < 3:
        return {
            "n_points": n, "valid": False, "reason": "INSUFFICIENT_POINTS(%d<3)" % n,
            "singular_values_mm": [], "cond_2d": None, "planarity_ratio": None,
            "coplanar_risk": True, "weakest_dir": None,
        }
    P = np.vstack(arr)
    if not np.all(np.isfinite(P)):
        return {
            "n_points": n, "valid": False, "reason": "NON_FINITE_POINTS",
            "singular_values_mm": [], "cond_2d": None, "planarity_ratio": None,
            "coplanar_risk": True, "weakest_dir": None,
        }
    span = float(np.linalg.norm(P.max(axis=0) - P.min(axis=0)))
    scale = 1000.0 if span < 5.0 else 1.0
    P_mm = (P - P.mean(axis=0)) * scale
    U, S, _Vt = np.linalg.svd(P_mm.T, full_matrices=True)
    s1 = float(S[0]) if len(S) > 0 else 0.0
    s2 = float(S[1]) if len(S) > 1 else 0.0
    s3 = float(S[2]) if len(S) > 2 else 0.0
    cond_2d = float(s1 / max(s2, 1e-9)) if s1 > 1e-9 else float("inf")
    planarity = float(s3 / max(s1, 1e-9)) if s1 > 1e-9 else 0.0
    coplanar_risk = bool(n < 4 or planarity < 0.08 or cond_2d > 8.0)
    weakest = U[:, 2].tolist() if U.shape == (3, 3) else None
    return {
        "n_points": n,
        "valid": True,
        "reason": "COPLANAR_RISK" if coplanar_risk else "WELL_CONDITIONED",
        "singular_values_mm": [round(s1, 3), round(s2, 3), round(s3, 3)],
        "sigma_min_mm": round(s3, 3),
        "cond_2d": round(cond_2d, 3) if math.isfinite(cond_2d) else None,
        "planarity_ratio": round(planarity, 4),
        "coplanar_risk": coplanar_risk,
        "weakest_dir": [round(float(x), 4) for x in weakest] if weakest else None,
    }


def analytical_triang_error_mm(Z_m=0.8, delta_d_px=0.5, f_px=1150.0, baseline_m=0.40):
    """解析三角化深度误差公式：ΔZ ≈ Z² · Δd / (f · B)（返回 mm）。"""
    Z = float(Z_m)
    dd = float(delta_d_px)
    f = max(1e-6, float(f_px))
    B = max(1e-6, float(baseline_m))
    dz_m = (Z * Z * dd) / (f * B)
    return round(dz_m * 1000.0, 4)


class SPCControlChart(object):
    """H4.7 统计过程控制（SPC）领先指标控制图（EWMA + Western Electric 单调漂移规则）。

    在硬件/护栏触发硬红线之前提前捕捉 5 个关键通道的过程退化趋势：
    - `rss_total_mm`    ：六项合成误差界（上限型）
    - `r_mm`            ：穿刺走廊内横向残差（上限型，相对 `lateral_tol_mm`）
    - `q_err_mm`        ：独立 Q 点配准核验残差（上限型）
    - `pose_age_s`      ：光学位姿新鲜度年龄（上限型，相对 `max_pose_age_s`）
    - `planarity_ratio` ：标识物 3D 构型共面比 σ3/σ1（下限型，越低越病态）
    """

    def __init__(self, ewma_lambda=0.30, window=24, trend_run=4):
        self.ewma_lambda = max(0.05, min(0.80, float(ewma_lambda)))
        self.window = max(6, int(window))
        self.trend_run = max(3, int(trend_run))
        self.series = {}       # metric -> list[float]
        self.ewma = {}         # metric -> float
        self.n_obs = 0
        self.n_drift_events = 0
        self.n_ooc_events = 0
        self.last = {
            "status": "IN_CONTROL",
            "drift_detected": False,
            "ooc_detected": False,
            "triggered_rules": [],
            "ewma": {},
            "n_obs": 0,
            "n_drift_events": 0,
            "n_ooc_events": 0,
        }

    def _push(self, key, val):
        if val is None:
            return None
        try:
            x = float(val)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(x):
            return None
        hist = self.series.setdefault(key, [])
        hist.append(x)
        if len(hist) > self.window:
            del hist[:-self.window]
        if key not in self.ewma:
            self.ewma[key] = x
        else:
            lam = self.ewma_lambda
            self.ewma[key] = lam * x + (1.0 - lam) * self.ewma[key]
        return x

    def _monotonic_worsening(self, hist, direction="high", min_step=0.03, min_span=0.10):
        """Western Electric 趋势规则：最近 trend_run 个点单调恶化且累计变化超过防噪门限。"""
        k = self.trend_run
        if len(hist) < k:
            return False
        seg = hist[-k:]
        if direction == "high":
            ok_steps = all((seg[i + 1] - seg[i]) >= float(min_step) for i in range(k - 1))
            span = seg[-1] - seg[0]
        else:
            ok_steps = all((seg[i] - seg[i + 1]) >= float(min_step) for i in range(k - 1))
            span = seg[0] - seg[-1]
        return bool(ok_steps and span >= float(min_span))

    def _ewma_sigma_breach(self, hist, ew, direction="high", min_sigma=0.05):
        """相对历史前段基线（不含最近 2 帧）检测 2.5σ EWMA 偏移。"""
        if len(hist) < 8:
            return False
        base = hist[:-2]
        mu = sum(base) / float(len(base))
        var = sum((v - mu) * (v - mu) for v in base) / float(len(base))
        sigma = max(float(min_sigma), math.sqrt(max(0.0, var)))
        lam = self.ewma_lambda
        sig_ew = sigma * math.sqrt(lam / max(1e-6, 2.0 - lam))
        if direction == "high":
            return bool(ew > mu + 2.5 * sig_ew and (ew - mu) >= 2.0 * float(min_sigma))
        return bool(ew < mu - 2.5 * sig_ew and (mu - ew) >= 2.0 * float(min_sigma))

    def update(self, rss_total_mm=None, r_mm=None, q_err_mm=None,
               pose_age_s=None, planarity_ratio=None,
               lateral_tol_mm=1.0, max_pose_age_s=1.6,
               in_corridor=False, now=None):
        self.n_obs += 1
        lat_tol = max(0.2, float(lateral_tol_mm or 1.0))
        age_lim = max(0.5, float(max_pose_age_s or 1.6))

        # 工程领先警戒门限（对齐真实三目光学 Z=0.8m 标称基线：rss≈1.9mm、pose_age≈0.9s，先于硬红线且不误报常态噪声）
        specs = [
            ("rss_total_mm", rss_total_mm, "high", 2.65, 3.60, 0.08, 0.25, 0.12),
            ("q_err_mm", q_err_mm, "high", 1.80, 2.80, 0.06, 0.20, 0.10),
            ("pose_age_s", pose_age_s, "high", 0.80 * age_lim, 0.95 * age_lim, 0.08, 0.26, 0.08),
            ("planarity_ratio", planarity_ratio, "low", 0.12, 0.08, 0.01, 0.04, 0.015),
        ]
        if in_corridor and r_mm is not None:
            specs.append(("r_mm", r_mm, "high", 0.70 * lat_tol, 0.92 * lat_tol, 0.04, 0.15, 0.06))

        warn_rules = []
        ooc_rules = []
        for name, val, direction, warn_lim, ooc_lim, m_step, m_span, m_sig in specs:
            x = self._push(name, val)
            if x is None:
                continue
            hist = self.series[name]
            ew = self.ewma[name]
            if direction == "high":
                if ew >= ooc_lim or x >= 1.15 * ooc_lim:
                    ooc_rules.append("SPC_OOC_HIGH(%s:ew=%.3f>=%.2f)" % (name, ew, ooc_lim))
                elif ew >= warn_lim:
                    warn_rules.append("SPC_EWMA_WARN(%s:ew=%.3f>=%.2f)" % (name, ew, warn_lim))
                if self._monotonic_worsening(hist, "high", m_step, m_span):
                    warn_rules.append("SPC_TREND_UP(%s:%.2f->%.2f)" % (name, hist[-self.trend_run], hist[-1]))
                if ew >= 0.45 * warn_lim and self._ewma_sigma_breach(hist, ew, "high", m_sig):
                    warn_rules.append("SPC_SIGMA_SHIFT(%s:ew=%.3f)" % (name, ew))
            else:
                if ew <= ooc_lim or x <= 0.85 * ooc_lim:
                    ooc_rules.append("SPC_OOC_LOW(%s:ew=%.3f<=%.2f)" % (name, ew, ooc_lim))
                elif ew <= warn_lim:
                    warn_rules.append("SPC_EWMA_WARN(%s:ew=%.3f<=%.2f)" % (name, ew, warn_lim))
                if self._monotonic_worsening(hist, "low", m_step, m_span):
                    warn_rules.append("SPC_TREND_DOWN(%s:%.3f->%.3f)" % (name, hist[-self.trend_run], hist[-1]))
                if ew <= 1.35 * warn_lim and self._ewma_sigma_breach(hist, ew, "low", m_sig):
                    warn_rules.append("SPC_SIGMA_SHIFT(%s:ew=%.3f)" % (name, ew))

        all_rules = ooc_rules + warn_rules
        if ooc_rules:
            status = "OUT_OF_CONTROL"
            self.n_ooc_events += 1
            self.n_drift_events += 1
        elif warn_rules:
            status = "DRIFT_WARN"
            self.n_drift_events += 1
        else:
            status = "IN_CONTROL"

        rec = {
            "t": None if now is None else round(float(now), 4),
            "status": status,
            "drift_detected": bool(all_rules),
            "ooc_detected": bool(ooc_rules),
            "triggered_rules": all_rules[:6],
            "ewma": {k: round(float(v), 4) for k, v in self.ewma.items()},
            "n_obs": self.n_obs,
            "n_drift_events": self.n_drift_events,
            "n_ooc_events": self.n_ooc_events,
        }
        self.last = rec
        return rec

    def summary(self):
        return dict(self.last)


class ErrorBudgetTracker(object):
    """术中六项误差预算实时分解器 + H4.7 SPC 控制图。"""

    def __init__(self, eps_calib_mm=0.15, Z_m=0.80, f_px=1150.0, baseline_m=0.40):
        self.eps_calib_mm = float(eps_calib_mm)
        self.Z_m = float(Z_m)
        self.f_px = float(f_px)
        self.baseline_m = float(baseline_m)
        self.samples = []
        self.last = None
        self.spc = SPCControlChart()

    def update(self, rms_px=None, fit_rms_mm=None, q_err_mm=None,
               skew_s=None, motion_speed_mm_s=0.0, exec_err_mm=None,
               markers_3d=None, now=None, pose_age_s=None,
               lateral_tol_mm=1.0, max_pose_age_s=1.6, in_corridor=False):
        """基于本帧观测与执行残差更新六项误差分解与 SPC 控制图。"""
        _px = float(rms_px) if rms_px is not None else 0.5
        # 1) 标定项（仿真真值内外参默认给保守工程下界，真机可替换为标定重投影残差）
        e_calib = self.eps_calib_mm
        # 2) 标记点像平面读数折算至物方（Δd · Z / f）
        e_marker = round((_px * self.Z_m / max(1e-6, self.f_px)) * 1000.0, 4)
        # 3) 多视图三角化深度项 ΔZ ≈ Z² Δd / (f B)
        e_triang = analytical_triang_error_mm(
            Z_m=self.Z_m, delta_d_px=_px, f_px=self.f_px, baseline_m=self.baseline_m)
        # 4) 刚体配准 / PnP 项（取 fit_rms 与独立 Q 核验较大者；若四标识物退化为近共面，按几何病态比放大）
        svd = marker_svd_metrics(markers_3d) if markers_3d is not None else None
        _pnp_vals = [float(v) for v in (fit_rms_mm, q_err_mm) if v is not None]
        _e_pnp_raw = max(_pnp_vals) if _pnp_vals else 0.0
        _cop_factor = 1.0
        if isinstance(svd, dict) and svd.get("coplanar_risk"):
            _pr = max(0.01, float(svd.get("planarity_ratio") or 0.01))
            _cop_factor = min(4.0, 0.08 / _pr)
        e_pnp = round(_e_pnp_raw * _cop_factor, 4)
        # 5) 时间同步项：帧组内时差 × 相对运动速度
        e_sync = round(max(0.0, float(skew_s or 0.0)) * max(0.0, float(motion_speed_mm_s or 0.0)), 4)
        # 6) 执行跟踪项（伺服/横向残差）
        e_exec = round(max(0.0, float(exec_err_mm or 0.0)), 4)

        terms = {
            "eps_calib_mm": round(e_calib, 4),
            "eps_marker_mm": e_marker,
            "eps_triang_mm": e_triang,
            "eps_pnp_mm": e_pnp,
            "eps_sync_mm": e_sync,
            "eps_exec_mm": e_exec,
        }
        rss = round(math.sqrt(sum(v * v for v in terms.values())), 4)
        linear = round(sum(terms.values()), 4)
        dominant = max(terms.items(), key=lambda kv: kv[1])[0]
        spc_rec = self.spc.update(
            rss_total_mm=rss,
            r_mm=(exec_err_mm if in_corridor else None),
            q_err_mm=q_err_mm,
            pose_age_s=pose_age_s,
            planarity_ratio=(svd.get("planarity_ratio") if isinstance(svd, dict) else None),
            lateral_tol_mm=lateral_tol_mm,
            max_pose_age_s=max_pose_age_s,
            in_corridor=in_corridor,
            now=now,
        )
        rec = {
            "t": None if now is None else round(float(now), 4),
            "terms": terms,
            "rss_total_mm": rss,
            "linear_bound_mm": linear,
            "dominant_term": dominant,
            "svd": svd,
            "spc": spc_rec,
        }
        self.last = rec
        self.samples.append(rec)
        if len(self.samples) > 500:
            self.samples = self.samples[-500:]
        return rec

    def summary(self):
        if not self.samples:
            return {"n_samples": 0, "last": None, "spc": self.spc.summary()}
        rss_vals = [s["rss_total_mm"] for s in self.samples]
        dom_counts = {}
        for s in self.samples:
            d = s["dominant_term"]
            dom_counts[d] = dom_counts.get(d, 0) + 1
        return {
            "n_samples": len(self.samples),
            "rss_mean_mm": round(sum(rss_vals) / len(rss_vals), 4),
            "rss_max_mm": round(max(rss_vals), 4),
            "dominant_counts": dom_counts,
            "spc": self.spc.summary(),
            "last": self.last,
        }
