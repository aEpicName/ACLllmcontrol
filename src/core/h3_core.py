# -*- coding: utf-8 -*-
"""H3 核心：时钟、事件流、骨运动注入、场景构建（骨与标识物绑定）、真值采样。

与 H2v2 的差异
--------------
1. **骨会动**：H3 把标识物从静态容器 `v2` 重新挂到膝关节体 `knee` 下，形成一个
   `bone_markers` 刚体；世界固定绿球 `m_ref` 留在 `v2` 中不动。扰动只写
   `knee` 与 `bone_markers` 两个体的位姿，机械臂不受影响（contype/conaffinity=0，无接触耦合）。
2. **两套时钟**：`Clock` 同时给单调墙钟与被逐步推进的仿真时钟；每条事件都带两者。
3. **真值集中在一处**：`Truth` 采样真实骨位姿、真实针尖与标识物质心，只写 trajectory，
   主闭环不读（主闭环读 `h3_nav` 的估计值）。
"""
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

_H4_ROOT = Path(__file__).resolve().parents[2]
if str(_H4_ROOT) not in sys.path:
    sys.path.insert(0, str(_H4_ROOT))
from src._paths import EXPERIMENTS_ROOT as _ROOT, H4_ROOT as _HERE, bootstrap as _bootstrap_h4  # noqa: E402
_bootstrap_h4()
sys.path.insert(0, str(_ROOT / "results" / "H1_V3"))
sys.path.insert(0, str(_ROOT / "results" / "E6_handcamera_v2"))
sys.path.insert(0, str(_ROOT / "runners"))
sys.path.insert(0, str(_ROOT / "results" / "H2v2"))

import mujoco                     # noqa: E402
import h1_v3 as H                 # noqa: E402
import _v2_poses as P2            # noqa: E402

MARKERS = ("M1", "M2", "M3", "M4")
MARKERS_CFG = (Path(os.environ["H3_MARKERS_CFG"]) if os.environ.get("H3_MARKERS_CFG")
                else _ROOT / "results" / "H2_markers_nc" / "markers.json")

# ── 参与"器械—骨面"测距的解剖几何体（显式声明，不用名字前缀猜） ──
# 旧实现按 `knee_g` 前缀筛，而 `_acl90s_base.xml` 里的名字是
# femur_geom/tibia_geom/fibula_geom/menisci_geom ⇒ 命中 0 个，距离恒为 inf，
# 于是 `cl < clearance_min_mm` 永远为假（2026-11-23 架构审查 §2.1）。
# 实测证据：runs/acl90s_api8/calls/*/input.json 里 "clearance_mm": Infinity。
CLEARANCE_GEOMS = ("femur_geom", "tibia_geom", "fibula_geom", "menisci_geom")
CLEARANCE_GEOMS_ENV = "H3_CLEARANCE_GEOMS"
CLEARANCE_DISTMAX_M = 20.0        # 超过这个距离视为"测不到"，不当作"很远"


def clearance_geom_names():
    """本次运行要参与测距的几何体名单（环境变量可换，用于反例回归）。"""
    env = os.environ.get(CLEARANCE_GEOMS_ENV)
    if env is not None and env.strip() != "":
        return tuple(s.strip() for s in env.split(",") if s.strip())
    return tuple(CLEARANCE_GEOMS)


# ───────────────────────────── 时钟 ───────────────────────────── #
class Clock(object):
    """单调墙钟 + 仿真时钟。仿真时刻由 Runtime 逐步推进后显式 set。"""

    def __init__(self, t0_wall=None):
        self.t0 = time.monotonic() if t0_wall is None else float(t0_wall)
        self.sim = 0.0

    def wall(self):
        return time.monotonic() - self.t0

    def set_sim(self, t):
        self.sim = float(t)

    def stamp(self):
        return {"wall_s": round(self.wall(), 4), "sim_s": round(self.sim, 4)}


# ───────────────────────────── 事件流 ───────────────────────────── #
class EventLog(object):
    """JSONL 事件流。字段：run / seq / wall_s / sim_s / event / phase / source + 自定义。"""

    def __init__(self, path, run_id, clock):
        self.path = Path(path)
        self.run_id = run_id
        self.clock = clock
        self.seq = 0
        self.rows = []
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("", encoding="utf-8")

    def write(self, event, phase="", source="", **fields):
        self.seq += 1
        rec = {"run": self.run_id, "seq": self.seq}
        rec.update(self.clock.stamp())
        rec.update({"event": event, "phase": phase, "source": source})
        rec.update({k: v for k, v in fields.items() if v is not None})
        self.rows.append(rec)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + chr(10))
        return rec

    def counts(self):
        out = {}
        for r in self.rows:
            out[r["event"]] = out.get(r["event"], 0) + 1
        return out


# ───────────────────────────── 旋转工具 ───────────────────────────── #
def quat_wxyz_to_mat(q):
    w, x, y, z = [float(v) for v in q]
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def mat_to_quat_wxyz(R):
    R = np.asarray(R, float)
    tr = float(np.trace(R))
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], float)
    return q / (np.linalg.norm(q) or 1.0)


def quat_mul(a, b):
    w1, x1, y1, z1 = [float(v) for v in a]
    w2, x2, y2, z2 = [float(v) for v in b]
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def rot_axis_angle(axis, angle_rad):
    a = np.asarray(axis, float)
    n = np.linalg.norm(a) or 1.0
    a = a / n
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(angle_rad) * K + (1 - math.cos(angle_rad)) * (K @ K)


def smoothstep(u):
    u = min(1.0, max(0.0, float(u)))
    return u * u * (3 - 2 * u)


# ───────────────────────────── 骨运动 ───────────────────────────── #
class BoneMotion(object):
    """把配置里的 Motion 变成随墙钟变化的刚体变换 ΔT（作用在基础骨位姿上）。

    速度上界用于延迟预算：`(v + r·ω)·h`（任务书 §7.2）。
    """

    def __init__(self, motion, t0_wall):
        self.m = motion
        self.t0 = float(t0_wall)
        axis = np.asarray(motion.axis, float)
        self.axis = axis / (np.linalg.norm(axis) or 1.0)
        self.center = np.asarray(motion.center_mm, float) / 1000.0
        dur = max(1e-6, float(motion.duration_s))
        if motion.kind == "translate":
            self.v_max = abs(motion.amplitude_mm) / 1000.0 / dur
            self.w_max = 0.0
        elif motion.kind == "rotate":
            self.v_max = 0.0
            self.w_max = abs(math.radians(motion.angle_deg)) / dur
        elif motion.kind == "step":
            self.v_max = float("inf")
            self.w_max = float("inf")
        else:
            self.v_max = 0.0
            self.w_max = 0.0

    def delta(self, wall_s):
        """返回 (R, x)，把世界点 p 映射为 R p + x。"""
        m = self.m
        R = np.eye(3)
        x = np.zeros(3)
        # ① 穿刺前患者整腿平移+旋转（从 90° 待机到 s=-150mm 接近期间可触发）
        sh_mm = getattr(m, "pre_puncture_shift_mm", (0.0, 0.0, 0.0)) or (0.0, 0.0, 0.0)
        rot_d = float(getattr(m, "pre_puncture_rot_deg", 0.0) or 0.0)
        if any(abs(float(v)) > 1e-6 for v in sh_mm) or abs(rot_d) > 1e-6:
            pt0 = float(getattr(m, "pre_puncture_t0_s", 1.5) or 1.5)
            pdur = max(1e-6, float(getattr(m, "pre_puncture_dur_s", 2.0) or 2.0))
            if float(wall_s) >= pt0:
                sp = smoothstep((float(wall_s) - pt0) / pdur)
                R_pre = rot_axis_angle([0.0, 0.0, 1.0], math.radians(rot_d) * sp) if abs(rot_d) > 1e-6 else np.eye(3)
                # 绕默认膝中心旋转避免放大平移杠杆
                c_pre = np.array([0.509, 0.337, 0.415], float)
                x_pre = (c_pre - R_pre @ c_pre) + (np.asarray(sh_mm, float) / 1000.0) * sp
                R = R_pre @ R
                x = R_pre @ x + x_pre

        # ② 既有术中刚体骨扰动曲线
        u = (float(wall_s) - self.t0) / max(1e-6, float(m.duration_s))
        if m.kind != "static" and wall_s >= self.t0:
            if m.kind == "step":
                s = float(m.amplitude_mm) / 1000.0
                x = x + self.axis * s
            elif m.kind == "translate":
                s = smoothstep(u)
                x = x + self.axis * (float(m.amplitude_mm) / 1000.0) * s
            elif m.kind == "rotate":
                s = smoothstep(u)
                ang = math.radians(float(m.angle_deg)) * s
                R2 = rot_axis_angle(self.axis, ang)
                x2 = self.center - R2 @ self.center
                R = R2 @ R
                x = R2 @ x + x2
        return R, x

    def knee_flex_rad(self, wall_s, extra_deg=0.0):
        """穿刺前/跨隧道大小腿相对屈膝角变化量（弧度）。默认 0。"""
        m = self.m
        deg = float(getattr(m, "knee_flex_delta_deg", 0.0) or 0.0)
        tot_deg = float(extra_deg or 0.0)
        if abs(deg) > 1e-6:
            kt0 = float(getattr(m, "knee_flex_t0_s", 1.8) or 1.8)
            kdur = max(1e-6, float(getattr(m, "knee_flex_dur_s", 2.0) or 2.0))
            if float(wall_s) >= kt0:
                tot_deg += deg * smoothstep((float(wall_s) - kt0) / kdur)
        return math.radians(tot_deg)


# ───────────────────────────── 场景 ───────────────────────────── #
def prepare_h3_doc(pose="poseA_Q0", cfg_path=None):
    """与 h2v2.prepare_doc 同口径：H._prepare_doc 只提供 (R,t) 与基础字段，
    标识物 CT 坐标**一律从 cfg 文件重建**，保证"画面里的球"和"给导航的坐标"是同一套。

    （实测教训：直接使用 H._prepare_doc 的 markers_ct_m 会在非共面配置下串套，
      solve_T 的 rms 71 px、位姿偏 850 mm。）
    """
    cfg_path = Path(cfg_path or MARKERS_CFG)
    base, p, R, t = H._prepare_doc(pose)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    mk = {k: np.asarray(cfg["markers"][k], float) for k in MARKERS}
    cen = np.mean([mk[k] for k in MARKERS], axis=0)
    entry = np.asarray(cfg["entry"], float)
    # 2026-11-22：计划轴优先取 cfg 里的 dir（老引擎把它写死在 H1 里，
    #   换模型后会出现"入口来自 cfg、轴线来自旧模型"的串套）。
    dct = np.asarray(cfg.get("dir") if cfg.get("dir") is not None else base["line_dir_ct"], float)
    dct = dct / (np.linalg.norm(dct) or 1.0)
    d = dict(base)
    d["markers_ct_m"] = {k: mk[k].tolist() for k in MARKERS}
    d["centroid_ct_m"] = cen.tolist()
    d["entry_offset_ct_m"] = (entry - cen).tolist()
    d["entry_W"] = (np.asarray(R, float) @ entry + np.asarray(t, float)).tolist()
    d["line_dir_ct"] = dct.tolist()
    d["line_dir_W"] = (np.asarray(R, float) @ dct).tolist()
    if cfg.get("target_line_len_mm") is not None:
        d["track_length_m"] = float(cfg["target_line_len_mm"]) / 1000.0
    d["markers_cfg"] = str(cfg_path)
    return d, p, np.asarray(R, float), np.asarray(t, float)



def apply_h3_config(cams, width, height):
    """标识物配置 + 相机列表 + 分辨率（与 H2v2 的 apply_h2_config 同源）。"""
    cfg = json.loads(MARKERS_CFG.read_text(encoding="utf-8"))
    P2.configure_markers(cfg["markers"])
    H.W, H.H = int(width), int(height)
    os.environ["E6C_OFFW"] = str(max(2048, H.W))
    os.environ["E6C_OFFH"] = str(max(2048, H.H))
    H.CAMS = list(cams)
    return cfg


API6_CAMERA_POSES = {
    "fixed_a": 'pos="0.934667 0.666469 0.520000" quat="0.430459 0.430459 0.560986 0.560986" fovy="45.00"',
    "fixed_b": 'pos="0.181802 0.868198 0.520000" quat="-0.270598 -0.270598 0.653281 0.653281" fovy="45.00"',
    "fixed_c": 'pos="0.348429 0.133563 0.598142" quat="0.754407 0.633022 -0.111619 -0.133022" fovy="45.00"',
}

TIBIA_MARKER_COLORS = {
    "T1": "1 0.48 0 1",     # Orange H≈0.080
    "T2": "0 1 1 1",        # Cyan   H≈0.500
    "T3": "0.52 1 0 1",     # Lime   H≈0.247
    "T4": "1 0 0.45 1",     # Rose   H≈0.925
}


def build_h3_scene(R, t, tag="h3_scene", use_api6_cams=False, dual_bone_cfg=None):
    """生成 H3/H4 场景：把 4 个股骨标识物移入 knee/bone_markers；
    可选启用 api6 三目优化相机与可屈伸双骨（股骨 + tibia_rig + T1..T4 胫骨光学阵）。

    世界固定绿球 m_ref 与相机留在 v2（不动）。返回 (xml_path, info)。
    """
    base = P2.build_scene(R, t, tag=tag)
    text = Path(base).read_text(encoding="utf-8")

    if use_api6_cams:
        for cn, attrs in API6_CAMERA_POSES.items():
            text = re.sub(r'<camera name="%s"[^>]*/>' % cn,
                          '<camera name="%s" %s/>' % (cn, attrs), text)

    m_knee = re.search(r'<body name="knee" pos="([^"]+)" quat="([^"]+)">', text)
    if not m_knee:
        raise RuntimeError("场景中没有 knee body")
    p_knee = np.array([float(v) for v in m_knee.group(1).split()])
    q_knee = np.array([float(v) for v in m_knee.group(2).split()])
    R_knee = quat_wxyz_to_mat(q_knee)

    marker_pat = re.compile(
        r'<geom name="(m_M\d)" type="sphere" pos="([^"]+)" size="([^"]+)" rgba="([^"]+)"'
        r' contype="0" conaffinity="0"/>')
    found = marker_pat.findall(text)
    if len(found) != 4:
        raise RuntimeError("标识物 geom 数量异常：%d" % len(found))

    child, local = [], {}
    for name, pos, size, rgba in found:
        p_w = np.array([float(v) for v in pos.split()])
        p_local = R_knee.T @ (p_w - p_knee)
        local[name] = p_local
        child.append('<geom name="%s" type="sphere" pos="%.6f %.6f %.6f" size="%s"'
                     ' rgba="%s" contype="0" conaffinity="0"/>'
                     % (name, p_local[0], p_local[1], p_local[2], size, rgba))

    text = marker_pat.sub("", text)                     # 从 v2 中删除
    ins = ('\n      <body name="bone_markers" pos="0 0 0" quat="1 0 0 0">'
           + "".join(child) + "</body>")
    text = text.replace(m_knee.group(0), m_knee.group(0) + ins, 1)

    extra_info = {}
    if isinstance(dual_bone_cfg, dict) and dual_bone_cfg.get("tibia_markers_ct"):
        m_rig = re.search(r'<body name="bone_rig" pos="([^"]+)" quat="([^"]+)">([\s\S]*?)</body>', text)
        if m_rig:
            rig_pos, rig_quat, rig_inner = m_rig.group(1), m_rig.group(2), m_rig.group(3)
            _k_raw = dual_bone_cfg.get("knee_joint_ct")
            k_ct = np.asarray(
                _k_raw if _k_raw is not None else [0.4473, 0.3874, 0.4518], float)
            R_ct0 = np.asarray(R, float)
            t_ct0 = np.asarray(t, float)
            K_W = R_ct0 @ k_ct + t_ct0
            K_local = R_knee.T @ (K_W - p_knee)
            t_geoms = []
            for tn, pt_ct in (dual_bone_cfg.get("tibia_markers_ct") or {}).items():
                pw = R_ct0 @ np.asarray(pt_ct, float).reshape(3) + t_ct0
                pl = R_knee.T @ (pw - K_W)
                rgba_t = TIBIA_MARKER_COLORS.get(tn, "0 1 1 1")
                t_geoms.append(
                    '<geom name="m_%s" type="sphere" pos="%.6f %.6f %.6f" size="0.005" '
                    'rgba="%s" contype="0" conaffinity="0"/>'
                    % (tn, pl[0], pl[1], pl[2], rgba_t)
                )
            femur_lines = [ln for ln in rig_inner.splitlines() if "femur_geom" in ln]
            tibia_lines = [ln for ln in rig_inner.splitlines()
                           if any(g in ln for g in ("tibia_geom", "fibula_geom", "menisci_geom"))]
            if femur_lines and tibia_lines:
                new_rig = (
                    '<body name="bone_rig" pos="%s" quat="%s">\n%s\n      </body>\n'
                    '      <body name="tibia_rig" pos="%.6f %.6f %.6f" quat="1 0 0 0">\n'
                    '        <body name="tibia_mesh_offset" pos="%.6f %.6f %.6f" quat="%s">\n%s\n        </body>\n'
                    '        %s\n'
                    '      </body>'
                    % (rig_pos, rig_quat, "\n".join(femur_lines),
                       K_local[0], K_local[1], K_local[2],
                       -K_local[0], -K_local[1], -K_local[2], rig_quat, "\n".join(tibia_lines),
                       "\n        ".join(t_geoms))
                )
                text = text.replace(m_rig.group(0), new_rig, 1)
                _f_raw = dual_bone_cfg.get("knee_flex_axis_w")
                flex_w = np.asarray(
                    _f_raw if _f_raw is not None else [-0.0403, -0.8945, 0.4453], float)
                flex_w = flex_w / (np.linalg.norm(flex_w) or 1.0)
                extra_info = {
                    "dual_bone": True,
                    "knee_joint_local": K_local.tolist(),
                    "knee_flex_axis_local": (R_knee.T @ flex_w).tolist(),
                }

    out = Path(base).with_name("_h3_%s.xml" % tag)
    out.write_text(text, encoding="utf-8")
    info = {"knee_pos": p_knee.tolist(), "knee_quat": q_knee.tolist(),
            "markers_local": {k: v.tolist() for k, v in local.items()}}
    info.update(extra_info)
    return str(out), info


class Scene(object):
    """模型 + 数据 + 骨体基准位姿 + 真值读取。"""

    def __init__(self, pose="poseA_Q0", tag="h3_scene", needle_mm=60.0,
                 cams=("fixed_b", "fixed_c"), width=1280, height=960,
                 use_api6_cams=False, dual_bone_cfg=None):
        # ★ 顺序不能反：先 configure_markers（决定画面里的球），再 _prepare_doc
        #   （决定给导航的 CT 坐标）。反过来就是著名的"两个读取入口不一致"，
        #   实测表现为 solve_T 的 rms 71 px、位姿偏 850 mm。
        self.markers_cfg = apply_h3_config(cams, width, height)
        self.doc, self.pose_path, R, t = prepare_h3_doc(pose)
        self.doc["reference_point_w_m"] = json.loads(
            (_ROOT / "results" / "E6_handcamera_v2" / "poses.json")
            .read_text(encoding="utf-8")).get("reference_point_w_m", [0.51, 0.46, 0.45])
        self.R_true, self.t_true = np.asarray(R, float), np.asarray(t, float)
        self.xml, self.info = build_h3_scene(
            R, t, tag=tag, use_api6_cams=use_api6_cams, dual_bone_cfg=dual_bone_cfg)
        self.model, self.data = H.load_model(self.xml)
        H.apply_instrument(self.model, self.data)
        self.instrument_info = apply_instrument_shape(
            self.model, self.data, needle_mm, radius_mm=H.DRILL_D_MM / 2000.0)
        mujoco.mj_forward(self.model, self.data)
        # 器械自检：几何远端必须落在针尖上，半径必须保持申请值。
        # 旧实现把半径写成 30 mm、半高写成 0，这里会直接判失败。
        self.instrument_check = instrument_consistency(
            self.model, self.data, needle_mm, H.DRILL_D_MM / 2.0)
        if not self.instrument_check.get("ok"):
            raise RuntimeError("器械装配自检失败：%s" % (self.instrument_check,))
        # ★ 测距对象在加载时就解析并校验。缺一个就启动失败，而不是让距离恒为 inf
        #   继续跑完全程（旧行为，见架构审查 §2.1）。
        self.clearance_gids, self.clearance_report = self._resolve_clearance_geoms()
        self.knee_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "knee")
        self.tibia_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "tibia_rig")
        self.dual_bone = bool(self.tibia_bid >= 0)
        self.knee_flex_axis_local = np.asarray(
            self.info.get("knee_flex_axis_local") or [0.0, -1.0, 0.0], float)
        _fn = float(np.linalg.norm(self.knee_flex_axis_local)) or 1.0
        self.knee_flex_axis_local = self.knee_flex_axis_local / _fn
        self.tibia_base_quat = (self.model.body_quat[self.tibia_bid].copy()
                                if self.tibia_bid >= 0 else np.array([1.0, 0.0, 0.0, 0.0]))
        self.bm_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "bone_markers")
        self.tip_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "needle_tip")
        self.knee_base_pos = self.model.body_pos[self.knee_bid].copy()
        self.knee_base_quat = self.model.body_quat[self.knee_bid].copy()
        # 装配标定：标识物装配帧(CT) 与 膝关节体(knee) 之间的固定变换。
        # 估计算出来的是 T_W_from_CT，而 MuJoCo 里要写的是 knee 体的位姿，
        # 两者差一个常值 T_CT_from_knee（见 DELIVERABLE_P0_R2 §A04）。
        R_ct0, t_ct0 = np.asarray(self.R_true, float), np.asarray(self.t_true, float)
        R_kn0 = quat_wxyz_to_mat(self.knee_base_quat)
        x_kn0 = self.knee_base_pos
        T_ct = np.eye(4); T_ct[:3, :3] = R_ct0; T_ct[:3, 3] = t_ct0
        T_kn = np.eye(4); T_kn[:3, :3] = R_kn0; T_kn[:3, 3] = x_kn0
        self.T_CT_from_knee = np.linalg.inv(T_ct) @ T_kn
        # 标定版本：装配标定或相机内参一改就该递增，之后旧配准随之失效。
        self.calib_rev = 1
        # 基座相对 S（世界）的位姿。设计书要求 T(B←CT)=T(B←S)·T(S←CT) 显式分解，
        # 不能默认"基座就在世界原点"——这个假设要写出来，而不是藏在乘法里。
        self.base_in_S = np.eye(4)

    def _resolve_clearance_geoms(self, names=None):
        """把声明名单解析成 geom id，并逐条校验。

        返回 (gids, report)。`report["ok"]` 为假时调用方应当拒绝启动：
        名单为空或存在解析不到的 ID，都意味着"器械—骨面距离"不可用，
        而这个结果是间隙判据的唯一来源。
        """
        names = tuple(clearance_geom_names() if names is None else names)
        gids, missing, resolved = [], [], []
        for nm in names:
            gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, nm)
            if gid < 0:
                missing.append(nm)
            else:
                gids.append(int(gid))
                resolved.append(nm)
        ok = bool(gids) and not missing
        rep = {"declared": list(names), "resolved": resolved,
               "missing": missing, "n": len(gids), "ok": bool(ok),
               "needle_geom": ("needle_geom" if mujoco.mj_name2id(
                   self.model, mujoco.mjtObj.mjOBJ_GEOM, "needle_geom") >= 0 else None)}
        if not ok:
            raise RuntimeError(
                "间隙测距对象不可用：declared=%s resolved=%s missing=%s。"
                "拒绝在【距离不可用】的状态下继续——旧实现会返回 inf 让间隙判据恒真。"
                % (list(names), resolved, missing))
        return gids, rep

    def bump_calib_rev(self, reason=""):
        self.calib_rev += 1
        return self.calib_rev

    def knee_pose_from_ct(self, R_est, x_est):
        """由估计的 T_W_from_CT 求 knee 体位姿：T_W_from_knee = T_W_from_CT · T_CT_from_knee。"""
        T_est = np.eye(4)
        T_est[:3, :3] = np.asarray(R_est, float)
        T_est[:3, 3] = np.asarray(x_est, float)
        T = T_est @ self.T_CT_from_knee
        return T[:3, :3].copy(), T[:3, 3].copy()

    def apply_delta(self, R_d, x_d, knee_flex_rad=0.0):
        """把整腿刚体 ΔT 施加到 knee，并可选施加大小腿屈膝角变化 `knee_flex_rad` 到 tibia_rig。"""
        p0, q0 = self.knee_base_pos, self.knee_base_quat
        self.model.body_pos[self.knee_bid] = R_d @ p0 + x_d
        self.model.body_quat[self.knee_bid] = quat_mul(mat_to_quat_wxyz(R_d), q0)
        if getattr(self, "tibia_bid", -1) >= 0:
            R_fl = (rot_axis_angle(self.knee_flex_axis_local, float(knee_flex_rad))
                    if abs(float(knee_flex_rad or 0.0)) > 1e-7 else np.eye(3))
            self.model.body_quat[self.tibia_bid] = quat_mul(
                mat_to_quat_wxyz(R_fl), self.tibia_base_quat)
        mujoco.mj_forward(self.model, self.data)

    def truth(self):
        """真实骨位姿、针尖、标识物世界坐标（仅供评分与扰动注入读取）。"""
        R_WB = quat_wxyz_to_mat(self.model.body_quat[self.knee_bid])
        x_WB = self.model.body_pos[self.knee_bid].copy()
        tip = self.data.site_xpos[self.tip_sid].copy()
        marks = {}
        for k in MARKERS:
            gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "m_" + k)
            marks[k] = self.data.geom_xpos[gid].copy()
        return {"R_WB": R_WB, "x_WB": x_WB, "tip_W": tip, "markers_W": marks}

    def tip_axis(self):
        axis = self.data.site_xmat[self.tip_sid].reshape(3, 3)[:, 2].copy()
        return axis / (np.linalg.norm(axis) or 1.0)

    def set_q(self, q):
        self.data.qpos[:6] = np.asarray(q, float)
        mujoco.mj_forward(self.model, self.data)


def apply_instrument_shape(model, data, length_mm, radius_mm=None,
                           geom="needle_geom", tip_site="needle_tip"):
    """由**同一份器械定义**生成半径、轴线两端与针尖 site。

    旧实现 `_apply_needle_length` 写的是 `geom_size = [half, 0, 0]`：MuJoCo 圆柱的
    size 依次是 (半径, 半高)，于是一次"改长度"把半径写成 30 mm、半高写成 0，
    器械退化成一片 60 mm 直径的圆盘，且圆盘中心仍在 z=0.075、针尖在 z=0.06
    ——几何远端与针尖差 15 mm（2026-11-23 架构审查 §2.2，已实测复现）。

    本函数把三者一起算：半径沿用现值（未被破坏就是把原半径原样传回），
    半长 = L/2，几何中心 = L/2，针尖 = L。针体惯性中心同步搬到 L/2。
    """
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom)
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, tip_site)
    if gid < 0 or sid < 0:
        return None
    L = float(length_mm) / 1000.0
    if not (L > 0.0):
        raise ValueError("器械长度必须为正：%r mm" % (length_mm,))
    r_old = float(model.geom_size[gid][0])
    r = float(radius_mm) if radius_mm is not None else r_old
    if not (r > 0.0):
        raise ValueError("器械半径必须为正：%r m" % (r,))
    model.geom_size[gid] = [r, L / 2.0, 0.0]
    model.geom_pos[gid] = [0.0, 0.0, L / 2.0]
    model.site_pos[sid] = [0.0, 0.0, L]
    # 针体（geom 的父 body）的惯量中心与长度同比缩放，否则质量集中在旧位置上。
    bid = int(model.geom_bodyid[gid])
    if bid > 0:
        model.body_ipos[bid] = [0.0, 0.0, L / 2.0]
        _scale = (L / 0.15) ** 2
        model.body_inertia[bid] = [float(model.body_inertia[bid][0]) * _scale,
                                  float(model.body_inertia[bid][1]) * _scale,
                                  float(model.body_inertia[bid][2])]
    mujoco.mj_forward(model, data)
    return {"needle_len_mm": float(length_mm), "radius_mm": r * 1000.0,
            "geom_half_mm": L * 500.0, "tip_local_m": [0.0, 0.0, L],
            "radius_before_mm": r_old * 1000.0,
            "body_bid": bid, "geom_gid": int(gid), "tip_sid": int(sid)}


def instrument_consistency(model, data, expected_len_mm, expected_radius_mm,
                           geom="needle_geom", tip_site="needle_tip", tol_mm=0.01):
    """加载后自检：几何远端 ≈ 针尖，半径保持预期值。

    架构审查 §2.2 要求"比较几何体远端与针尖的位置，并检查更改长度时半径保持预期值"。
    返回 dict，`ok` 为假即视为器械装配失败。
    """
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom)
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, tip_site)
    if gid < 0 or sid < 0:
        return {"ok": False, "reason": "MISSING_GEOM_OR_SITE"}
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, model.geom_quat[gid])
    R = R.reshape(3, 3)
    half = float(model.geom_size[gid][1])
    c = np.asarray(model.geom_pos[gid], float)
    # 圆柱对 z 轴没有方向性：MuJoCo 从 fromto 生成 quat 时可能给出 +z 也可能给出 −z
    # （本场景实测 geom_quat=(0,1,0,0)，即绕 x 转 180°）。两端都算，取近端/远端。
    e1, e2 = c + R[:, 2] * half, c - R[:, 2] * half
    tip = np.asarray(model.site_pos[sid], float)
    d1 = float(np.linalg.norm(e1 - tip)) * 1000.0
    d2 = float(np.linalg.norm(e2 - tip)) * 1000.0
    far, near = (e1, e2) if d1 <= d2 else (e2, e1)
    tip_err_mm = min(d1, d2)
    root_err_mm = float(min(np.linalg.norm(e1), np.linalg.norm(e2))) * 1000.0
    rad_mm = float(model.geom_size[gid][0]) * 1000.0
    len_mm = half * 2000.0
    rad_err = abs(rad_mm - float(expected_radius_mm))
    len_err = abs(len_mm - float(expected_len_mm))
    ok = (tip_err_mm <= tol_mm and rad_err <= tol_mm and len_err <= tol_mm
          and root_err_mm <= tol_mm)
    return {"ok": bool(ok), "tip_err_mm": round(tip_err_mm, 6),
            "root_err_mm": round(root_err_mm, 6),
            "radius_mm": round(rad_mm, 6), "len_mm": round(len_mm, 6),
            "expected_radius_mm": round(float(expected_radius_mm), 6),
            "expected_len_mm": round(float(expected_len_mm), 6),
            "axis_flip": bool(d2 < d1),
            "near_m": [round(float(v), 6) for v in near],
            "far_m": [round(float(v), 6) for v in far],
            "tip_m": [round(float(v), 6) for v in tip]}


def bone_plan_frames(scene, doc, target_depth_mm=64.8, approach_mm=150.0):
    """把计划（入口/终点/方向）表达进骨坐标系，供跟随与评分使用。

    骨系原点 = 标识物质心在 CT 系的参考帧（即 T_W←CT 的骨系），
    与估计器输出同源，避免"用膝体原点换算"引入的杠杆臂放大。
    """
    R0 = quat_wxyz_to_mat(scene.knee_base_quat)
    x0 = scene.knee_base_pos
    R_ct = np.asarray(scene.R_true, float)
    t_ct = np.asarray(scene.t_true, float)
    p_entry_B = R_ct.T @ (np.asarray(doc["entry_W"], float) - t_ct)
    d_B = R_ct.T @ np.asarray(doc["line_dir_W"], float)
    d_B = d_B / (np.linalg.norm(d_B) or 1.0)
    p_end_B = p_entry_B + float(target_depth_mm) / 1000.0 * d_B
    # 设计书：「骨外接近点取 E − a·u」，退距从**入口**量，不是从终点量。
    # 原实现从终点退，导致评分用的接近点与 CasePlan 给目标的接近点差一个轨道长度：
    # 实测 follow_final_mm 报 36.666 mm，正好等于 track_length。
    p_appr_B = p_entry_B - float(approach_mm) / 1000.0 * d_B
    return {"p_entry_B": p_entry_B, "p_end_B": p_end_B, "p_appr_B": p_appr_B,
            "d_B": d_B, "R0": R_ct, "x0": t_ct}
