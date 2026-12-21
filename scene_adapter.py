# -*- coding: utf-8 -*-
"""场景与观测适配器：把"仿真里有什么"收敛成一份可校验的声明 + 一种观测格式。

为什么要有这一层
----------------
改造前，解剖几何体名、器械末端、相机、标识物、标定、坐标变换这六件事分散在
`h3_core.Scene`、`h3_nav.Navigator`、`h3_exec.bone_clearance_mm` 三处，各自
拿名字去 `mj_name2id`，谁也说不清"整套东西是否齐全"。最直接的后果就是
`bone_clearance_mm` 按 `knee_g` 前缀筛，而场景里根本没有那个前缀，
距离恒为 `inf`——而这件事在跑完全程之前无人发现。

这一层做三件事：
  1. **声明并校验**：缺任何一个对象就在启动时拒绝，点出缺的名字；
  2. **统一观测**：对上层只输出 `Observation`（带时间、配准版本、质量、
     可用性），上层不再直接摸 `Navigator` 的字段；
  3. **真值隔离**：`truth()` 只给评分器用，主闭环拿不到。

它**不是**新的物理层：`Scene` 与 `Navigator` 原样保留，这里只做收口与校验。
"""
from dataclasses import dataclass, field

import numpy as np

import h3_core as C


@dataclass
class Observation:
    """主闭环能看到的唯一观测格式。"""
    t: float = 0.0               # 采集时刻（墙钟，与运行起点同一时钟域）
    valid: bool = False
    pose_R: object = None
    pose_x: object = None
    reg_version: int = 0
    calib_rev: int = 0
    quality: dict = field(default_factory=dict)
    cams_seen: tuple = ()
    markers_seen: tuple = ()
    reason: str = ""

    def age_s(self, now):
        return max(0.0, float(now) - float(self.t))

    def usable(self, now, max_age_s):
        return bool(self.valid) and self.pose_R is not None \
            and self.age_s(now) <= float(max_age_s)

    def to_dict(self):
        return {"t": round(float(self.t), 4), "valid": bool(self.valid),
                "reg_version": int(self.reg_version),
                "calib_rev": int(self.calib_rev),
                "quality": dict(self.quality),
                "cams_seen": list(self.cams_seen),
                "markers_seen": list(self.markers_seen),
                "reason": self.reason}


def _mat(v):
    """矩阵 → 可序列化的嵌套 list（声明要进 metrics，不能塞 ndarray）。"""
    if v is None:
        return None
    try:
        return [[round(float(x), 9) for x in row] for row in np.asarray(v, float)]
    except Exception:
        return None


class SceneAdapter(object):
    """声明 + 校验 + 观测收口。"""

    def __init__(self, scene, nav=None):
        self.scene = scene
        self.nav = nav
        self.decl = self.declare()
        self.validate()

    # ---------- 声明 ---------- #
    def declare(self):
        """把"这一次要用到哪些对象"明确写出来。名字可被环境变量覆盖。"""
        import mujoco
        m = self.scene.model

        def has(kind, name):
            return mujoco.mj_name2id(m, getattr(mujoco.mjtObj, kind), name) >= 0

        info = getattr(self.scene, "instrument_info", None) or {}
        decl = {
            "anatomy_geoms": list(C.clearance_geom_names()),
            "instrument": {
                "geom": "needle_geom" if has("mjOBJ_GEOM", "needle_geom") else None,
                "tip_site": ("needle_tip" if has("mjOBJ_SITE", "needle_tip")
                             else None),
                "length_mm": info.get("needle_len_mm"),
                "radius_mm": info.get("radius_mm"),
            },
            "cameras": list(getattr(self.nav, "cams", ()) or
                            getattr(self.scene, "cams", ()) or ()),
            "markers": list(C.MARKERS),
            "calib_rev": int(getattr(self.scene, "calib_rev", 0) or 0),
            "frame": {"CT_from_knee": _mat(getattr(self.scene, "T_CT_from_knee", None)),
                      "base_in_S": _mat(getattr(self.scene, "base_in_S", None))},
        }
        # 解剖几何体是否真的解析得到（名字在名单里，但模型里可能没有）
        gids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
                for n in decl["anatomy_geoms"]]
        decl["anatomy_missing"] = [n for n, g in zip(decl["anatomy_geoms"], gids)
                                   if g < 0]
        return decl

    def validate(self):
        """缺对象就启动失败。返回 True，或抛 RuntimeError 并点出缺什么。"""
        d = self.decl
        problems = []
        if not d["anatomy_geoms"]:
            problems.append("anatomy_geoms 为空（间隙测距将不可用）")
        if d.get("anatomy_missing"):
            problems.append("解剖几何体不存在：%s" % ",".join(d["anatomy_missing"]))
        if not d["instrument"].get("geom"):
            problems.append("缺器械几何 needle_geom")
        if not d["instrument"].get("tip_site"):
            problems.append("缺器械末端 site needle_tip")
        if not d["cameras"]:
            problems.append("没有相机")
        if len(d["markers"]) < 4:
            problems.append("标识物少于 4 个（无法做 Q 独立核验）")
        if problems:
            raise RuntimeError("场景声明不完整：%s" % "；".join(problems))
        return True

    # ---------- 观测 ---------- #
    def observe(self, est, now=None):
        """把一次估计转成 `Observation`。上层不再需要知道 Navigator 的字段名。"""
        reg = getattr(est, "reg", None)
        q = {"rms_px": getattr(est, "rms_px", None),
             "n_markers": getattr(est, "n_markers", 0),
             "ref_err_mm": getattr(est, "ref_err_mm", None),
             "spacing_err_mm": getattr(est, "spacing_err_mm", None),
             "fit_rms_mm": getattr(reg, "fit_rms_mm", None) if reg else None,
             "q_err_mm": getattr(reg, "q_err_mm", None) if reg else None,
             "q_independent": (None if reg is None
                               else bool(getattr(reg, "independent", False))),
             "skew_s": getattr(est, "skew_s", None)}
        return Observation(
            t=float(getattr(est, "capture_wall", 0.0) or 0.0),
            valid=bool(getattr(est, "valid", False)),
            pose_R=getattr(est, "R", None), pose_x=getattr(est, "x", None),
            reg_version=int(getattr(reg, "reg_version", 0) or 0) if reg else 0,
            calib_rev=int(getattr(reg, "calib_rev", 0) or 0) if reg else 0,
            quality=q,
            cams_seen=tuple(getattr(est, "cams_seen", ()) or ()),
            markers_seen=tuple(sorted((getattr(est, "views", {}) or {}).keys())),
            reason=str(getattr(est, "reason", "") or ""))

    # ---------- 真值（只给评分器） ---------- #
    def truth(self):
        return self.scene.truth()
