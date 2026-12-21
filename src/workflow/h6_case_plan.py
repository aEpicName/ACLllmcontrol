# -*- coding: utf-8 -*-
"""CasePlan：把 CT 计划固化成一份可校验、带版本的只读对象。

设计书要求（§CT 计划与自主配准 · 冻结几何计划）
------------------------------------------------
* 记录 CT 坐标系标识、轴向约定、单位和版本；
* 轨道由「入口 + 终点」定义，或由「入口 + 方向 + 显式深度」定义；
* 缺单位、缺坐标系、轨道长度为零、两种定义冲突 ⇒ **计划保持未就绪**；
* 骨外接近点取 `E - a·u`，`a` 是任务显式配置的骨外退距，存在 CT 侧。

未就绪的计划不参与任何目标计算：`build()` 返回 ready=False 的对象，
调用方拿到就应当停在待机位，而不是拿半份计划去驱动机械臂。
"""
import json
import math
from dataclasses import dataclass, field

import numpy as np

MARKER_ORDER = ("M1", "M2", "M3", "M4")
UNIT_OK = ("m", "meter", "metre", "meters", "metres")


def _vec3(x):
    try:
        v = np.asarray(x, float).reshape(3)
    except Exception:
        return None
    return v if np.all(np.isfinite(v)) else None


def derive(entry_ct, exit_ct, dir_ct, depth_m, approach_m):
    """由计划字段推导 入口 / 终点 / 骨外接近点 / 单位方向；推不出就返回 None。

    ★ 「入口+终点」与「入口+方向+深度」是本模块**声明支持**的两种写法，
      派生必须对两种写法等价（架构审查 §3「CT 计划可能就绪却给不出目标」）。
      旧实现只认 `dir`：只给入口和终点时 `ready=True`，四个派生量却全是 None；
      正深度配零方向也能就绪。
    """
    if entry_ct is None:
        return None
    e = np.asarray(entry_ct, float)
    u, end = None, None
    if exit_ct is not None:
        v = np.asarray(exit_ct, float) - e
        n = float(np.linalg.norm(v))
        if n <= 0.0 or not math.isfinite(n):
            return None
        u = v / n
        end = np.asarray(exit_ct, float)
    elif dir_ct is not None and depth_m is not None:
        d = np.asarray(dir_ct, float)
        n = float(np.linalg.norm(d))
        if n <= 0.0 or not math.isfinite(n):
            return None
        u = d / n
        end = e + float(depth_m) * u
    if u is None or end is None:
        return None
    try:
        appr = e - float(approach_m) * u
    except Exception:
        return None
    out = {"entry": e, "end": np.asarray(end, float), "approach": appr, "dir": u}
    for v in out.values():
        if not np.all(np.isfinite(np.asarray(v, float))):
            return None
    return out


@dataclass
class CasePlan:
    plan_id: str = ""
    version: int = 0
    frame_id: str = ""
    units: str = ""
    axis_convention: str = ""
    entry_ct: np.ndarray = None
    exit_ct: np.ndarray = None
    dir_ct: np.ndarray = None
    depth_m: float = None
    approach_m: float = None
    markers_ct: dict = field(default_factory=dict)
    q_marker: str = ""
    fit_markers: tuple = ()
    q_lateral_m: float = None
    bone_mesh: str = ""
    # H4.5 多隧道与双骨刚体追踪扩展（默认空，保持单隧道完全兼容）
    tunnels: list = field(default_factory=list)
    cur_tunnel_idx: int = 0
    tibia_markers_ct: dict = field(default_factory=dict)
    tibia_q_marker: str = ""
    tibia_fit_markers: tuple = ()
    knee_joint_ct: np.ndarray = None
    knee_flex_axis_w: np.ndarray = None
    ready: bool = False
    issues: list = field(default_factory=list)

    # ── 多隧道访问辅助 ──
    def n_tunnels(self):
        return len(self.tunnels) if self.tunnels else 1

    def active_tunnel(self):
        if self.tunnels and 0 <= self.cur_tunnel_idx < len(self.tunnels):
            return self.tunnels[self.cur_tunnel_idx]
        return None

    def active_bone(self):
        t = self.active_tunnel()
        if t is not None and t.get("bone"):
            return str(t["bone"]).strip().lower()
        return "femur"

    def has_more_tunnels(self):
        return bool(self.tunnels) and (self.cur_tunnel_idx + 1 < len(self.tunnels))

    def advance_tunnel(self):
        if not self.has_more_tunnels():
            return False
        self.cur_tunnel_idx += 1
        t = self.active_tunnel()
        if t is not None:
            self.entry_ct = np.asarray(t["entry"], float)
            self.dir_ct = np.asarray(t["dir"], float)
            self.depth_m = float(t["depth_m"])
            self.exit_ct = self.entry_ct + self.depth_m * self.dir_ct
            if t.get("approach_m") is not None:
                self.approach_m = float(t["approach_m"])
        return True

    # ── 派生量（全部在 CT 系，不经过世界系）──
    def u_ct(self):
        t = self.active_tunnel()
        d = (np.asarray(t["dir"], float) if (t is not None and t.get("dir") is not None)
             else self.dir_ct)
        if d is None:
            return None
        n = float(np.linalg.norm(d))
        return None if n == 0 else d / n

    def track_length_m(self):
        t = self.active_tunnel()
        if t is not None and t.get("depth_m") is not None:
            return float(t["depth_m"])
        if self.exit_ct is not None and self.entry_ct is not None:
            return float(np.linalg.norm(self.exit_ct - self.entry_ct))
        if self.depth_m is not None:
            return float(self.depth_m)
        return None

    def targets_ct(self):
        """返回 CT 系里的当前活动隧道入口/终点/骨外接近点/方向。计划未就绪或推不出时全为 None。"""
        if not self.ready:
            return {"entry": None, "end": None, "approach": None, "dir": None}
        at = self.active_tunnel()
        if at is not None:
            e = np.asarray(at["entry"], float)
            d = np.asarray(at["dir"], float)
            dep = float(at["depth_m"])
            appr = float(at.get("approach_m") if at.get("approach_m") is not None else self.approach_m)
            t = derive(e, None, d, dep, appr)
        else:
            t = derive(self.entry_ct, self.exit_ct, self.dir_ct,
                       self.depth_m, self.approach_m)
        if t is None:
            return {"entry": None, "end": None, "approach": None, "dir": None}
        return t

    def to_dict(self):
        t = self.targets_ct()
        return {"plan_id": self.plan_id, "version": self.version,
                "frame_id": self.frame_id, "units": self.units,
                "axis_convention": self.axis_convention,
                "entry_ct": None if self.entry_ct is None else self.entry_ct.tolist(),
                "exit_ct": None if self.exit_ct is None else self.exit_ct.tolist(),
                "dir_ct": None if self.dir_ct is None else self.dir_ct.tolist(),
                "depth_m": self.depth_m, "approach_m": self.approach_m,
                "track_length_m": self.track_length_m(),
                "q_marker": self.q_marker, "fit_markers": list(self.fit_markers),
                "bone_mesh": self.bone_mesh, "ready": self.ready,
                "issues": list(self.issues),
                "targets_ct": {k: (None if v is None else np.asarray(v).tolist())
                               for k, v in t.items()}}


def _pick_q(markers_ct, entry_ct, dir_ct):
    """在四点里枚举"三点拟合 + 一点留出"，选几何条件最好的一组。

    设计书要求"三个分布良好的非共线拟合点"。原先按"Q 离轨道最近"先定 Q、
    剩下的就是拟合集，结果拟合三点几乎共线，Q 的预测误差被放大成恒定的
    2.04 mm（实测 13 个批次完全一样，是系统性偏差而非噪声）。
    这里反过来：先挑条件数最好的三点，剩者作 Q；同时把 Q 离轨道的距离
    一并返回，供审计参考。
    """
    from itertools import combinations
    keys = [k for k in MARKER_ORDER if k in markers_ct]
    if len(keys) < 4:
        return None, tuple(), None
    best, best_ratio = None, -1.0
    for tri in combinations(keys, 3):
        P = np.array([markers_ct[k] for k in tri])
        sv = np.linalg.svd(P - P.mean(0), compute_uv=False)
        if sv[0] <= 0:
            continue
        ratio = float(sv[1] / sv[0])
        if ratio > best_ratio:
            best, best_ratio = tri, ratio
    if best is None:
        return None, tuple(), None
    q = [k for k in keys if k not in best][0]
    u = None
    if dir_ct is not None:
        n = float(np.linalg.norm(dir_ct))
        u = None if n == 0 else np.asarray(dir_ct, float) / n
    q_lateral = None
    if entry_ct is not None:
        rel = np.asarray(markers_ct[q], float) - np.asarray(entry_ct, float)
        if u is not None:
            axial = float(rel @ u)
            q_lateral = float(np.linalg.norm(rel - axial * u))
        else:
            q_lateral = float(np.linalg.norm(rel))
    return q, tuple(best), q_lateral


def _collinearity(markers_ct, keys):
    """返回 (是否共线, 第二奇异值比)。

    设计书要的是"非共线"，不是"非共面"：四个标识物本来就贴在同一片骨面上，
    要求三维都不退化会把正常配置判死。共面程度另算一个比值供审计参考。
    """
    if len(keys) < 3:
        return True, 0.0
    P = np.array([markers_ct[k] for k in keys])
    sv = np.linalg.svd(P - P.mean(0), compute_uv=False)
    if sv[0] <= 0:
        return True, 0.0
    return bool(sv[1] / sv[0] <= 1e-3), float(sv[1] / sv[0])


def build(cfg, plan_id="h3_default", version=1, approach_m=0.150,
          bone_mesh="", strict_units=True):
    """从标识物配置文件构造 CasePlan，并逐条校验。

    `cfg` 是 markers.json 的内容：含 entry / dir / target_line_len_mm / markers。
    缺的字段不补默认值——缺就是缺，计划留在未就绪状态。
    """
    issues = []
    plan = CasePlan(plan_id=plan_id, version=int(version))
    plan.frame_id = str(cfg.get("frame") or cfg.get("frame_id") or "").strip()
    plan.units = str(cfg.get("units") or "").strip().lower()
    plan.axis_convention = str(cfg.get("axis_convention") or "").strip()
    plan.bone_mesh = str(bone_mesh or cfg.get("bone_mesh") or "")

    if not plan.frame_id:
        issues.append("MISSING_FRAME")
    if not plan.units:
        issues.append("MISSING_UNITS")
    elif strict_units and plan.units not in UNIT_OK:
        issues.append("BAD_UNITS(%s)" % plan.units)

    entry = _vec3(cfg.get("entry"))
    plan.entry_ct = entry
    if entry is None:
        issues.append("BAD_ENTRY")

    exit_ct = _vec3(cfg.get("exit")) if cfg.get("exit") is not None else None
    dir_ct = _vec3(cfg.get("dir"))
    # 原始方向先留一份：下面用"入口→终点"覆盖 dir_ct 时，还要拿它比对
    dir_in = None if dir_ct is None else np.asarray(dir_ct, float).copy()
    depth = cfg.get("depth_m")
    if depth is None and cfg.get("target_line_len_mm") is not None:
        depth = float(cfg["target_line_len_mm"]) / 1000.0
    if depth is not None:
        try:
            depth = float(depth)
        except (TypeError, ValueError):
            issues.append("BAD_DEPTH")
            depth = None
        else:
            if not math.isfinite(depth) or depth <= 0:
                issues.append("ZERO_LENGTH" if depth == 0 else "BAD_DEPTH")
                depth = None if not math.isfinite(depth) else depth

    has_exit = exit_ct is not None
    has_dir = dir_ct is not None and depth is not None
    if not has_exit and not has_dir:
        issues.append("NO_TRACK")
    elif entry is not None:
        if has_exit:
            # ★ 只给入口和终点也是合法写法：方向由两点之差归一化得到。
            v = exit_ct - entry
            n = float(np.linalg.norm(v))
            if n <= 0.0:
                issues.append("ENTRY_EQUALS_EXIT")
            else:
                # ★ 方向与终点同时给出时必须一致。旧实现直接把 dir 覆盖成"入口→终点"，
                #   写反的方向被静默丢弃，病例照样 ready（审查 P1-12）。
                if dir_in is not None:
                    _dn = float(np.linalg.norm(dir_in))
                    if _dn > 0.0:
                        _cos = float((dir_in / _dn) @ (v / n))
                        if _cos < 0.999:
                            issues.append("DIR_END_CONFLICT(cos=%.3f)" % _cos)
                dir_ct = v / n
                if depth is None:
                    depth = n
                elif abs(float(depth) - n) > 5e-4:
                    issues.append("TRACK_DEFINITION_CONFLICT(%.4fmm)"
                                  % (abs(float(depth) - n) * 1000))
        elif has_dir:
            n = float(np.linalg.norm(dir_ct))
            if n <= 0.0:
                # 正深度配零方向：方向推不出来，计划不能就绪
                issues.append("ZERO_DIRECTION")
            else:
                dir_ct = dir_ct / n
                exit_ct = entry + float(depth) * dir_ct

    plan.exit_ct = exit_ct
    plan.dir_ct = dir_ct
    plan.depth_m = None if depth is None else float(depth)

    plan.approach_m = float(approach_m)
    if (not math.isfinite(plan.approach_m)) or plan.approach_m <= 0:
        issues.append("BAD_APPROACH")

    mk = {}
    for k in MARKER_ORDER:
        v = _vec3((cfg.get("markers") or {}).get(k))
        if v is not None:
            mk[k] = v
    plan.markers_ct = mk
    if len(mk) < 4:
        issues.append("TOO_FEW_MARKERS(%d)" % len(mk))

    q, fit, q_lat = _pick_q(mk, entry, dir_ct)
    plan.q_lateral_m = q_lat
    if q is not None:
        plan.q_marker, plan.fit_markers = q, fit
        _col, _ratio = _collinearity(mk, fit)
        if _col:
            issues.append("FIT_MARKERS_COLLINEAR(%s,%.5f)" % (",".join(fit), _ratio))
    elif len(mk) >= 4:
        issues.append("NO_CHECK_POINT")

    length = plan.track_length_m()
    if length is not None and (not math.isfinite(length) or length <= 0):
        issues.append("ZERO_LENGTH")

    # ★ 就绪前先确认四个派生量都推得出来、且全部有限。
    #   否则会出现"ready=True 却给不出目标"的计划（审查 §3）。
    if not issues:
        _t = derive(entry, plan.exit_ct, plan.dir_ct, plan.depth_m,
                    plan.approach_m)
        if _t is None:
            issues.append("TARGETS_NOT_DERIVABLE")

    # H4.5 可选多隧道与胫骨标识物解析
    raw_tunnels = cfg.get("tunnels")
    if isinstance(raw_tunnels, list) and raw_tunnels:
        parsed_t = []
        for idx_t, rt_item in enumerate(raw_tunnels):
            if not isinstance(rt_item, dict):
                issues.append("BAD_TUNNEL(%d)" % idx_t)
                continue
            te = _vec3(rt_item.get("entry"))
            td = _vec3(rt_item.get("dir"))
            tdep = rt_item.get("depth_m")
            if tdep is None and rt_item.get("target_line_len_mm") is not None:
                tdep = float(rt_item["target_line_len_mm"]) / 1000.0
            if te is None or td is None or tdep is None or float(tdep) <= 0:
                issues.append("BAD_TUNNEL_GEOM(%d)" % idx_t)
                continue
            td = td / (float(np.linalg.norm(td)) or 1.0)
            tappr = float(rt_item.get("approach_m") if rt_item.get("approach_m") is not None else plan.approach_m)
            parsed_t.append({
                "id": str(rt_item.get("id") or ("tunnel_%d" % (idx_t + 1))),
                "label": str(rt_item.get("label") or rt_item.get("id") or ("tunnel_%d" % (idx_t + 1))),
                "bone": str(rt_item.get("bone") or "femur").strip().lower(),
                "entry": te,
                "dir": td,
                "depth_m": float(tdep),
                "approach_m": tappr,
            })
        plan.tunnels = parsed_t
        plan.cur_tunnel_idx = 0
        if parsed_t:
            t0 = parsed_t[0]
            plan.entry_ct = t0["entry"]
            plan.dir_ct = t0["dir"]
            plan.depth_m = t0["depth_m"]
            plan.exit_ct = t0["entry"] + t0["depth_m"] * t0["dir"]
            plan.approach_m = t0["approach_m"]

    raw_tmk = cfg.get("tibia_markers")
    if isinstance(raw_tmk, dict) and raw_tmk:
        tmk = {}
        for k in ("T1", "T2", "T3", "T4"):
            v = _vec3(raw_tmk.get(k))
            if v is not None:
                tmk[k] = v
        plan.tibia_markers_ct = tmk
        if len(tmk) == 4:
            # 复用 _pick_q 选胫骨最优 3 拟合 + 1 独立核验点
            mapped = {"M" + k[1]: v for k, v in tmk.items()}
            tq_m, tfit_m, _ = _pick_q(mapped, plan.entry_ct, plan.dir_ct)
            if tq_m is not None:
                plan.tibia_q_marker = "T" + tq_m[1]
                plan.tibia_fit_markers = tuple("T" + x[1] for x in tfit_m)

    if cfg.get("knee_joint_ct") is not None:
        plan.knee_joint_ct = _vec3(cfg.get("knee_joint_ct"))
    if cfg.get("knee_flex_axis_w") is not None:
        _fa = _vec3(cfg.get("knee_flex_axis_w"))
        if _fa is not None and float(np.linalg.norm(_fa)) > 1e-6:
            plan.knee_flex_axis_w = _fa / float(np.linalg.norm(_fa))

    plan.issues = list(dict.fromkeys(issues))
    plan.ready = not plan.issues
    return plan


def load(cfg_path, **kw):
    with open(cfg_path, encoding="utf-8") as fh:
        return build(json.load(fh), **kw)
