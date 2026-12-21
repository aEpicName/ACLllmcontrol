# -*- coding: utf-8 -*-
"""H4 手术视觉驾驶舱与 Skydive 风格 GUI 点击控制协议（1280×960 原生零缩放画布）。

创新借鉴与工程改造
------------------
1. **借鉴 OpenAI Skydive 机械臂演示（2026-12）与 DeepSeek-V4.1-Flash-1214 原生 GUI 定位**：
   - 将多路相机实时画面、几何安全雷达、6 项误差预算、流程/护栏状态与离散语义控制按钮合成到
     **单张 1280×960 RGB 画布**——精准命中 DeepSeek-V4.1-Flash-1214 的 `1280×960` 零缩放甜点
     （缩放比 1.0000，平均定位误差 5.07 px），同时将多图视觉输入的 token 与字节数大幅压缩。
   - **批判性取舍（医疗安全红线）**：绝不照搬 Skydive 用鼠标点击直接映射关节微步/粗步，
     而是将右侧面板设计为**阶段语义动作按钮**（`ALIGN / ENTRY / VERIFY / FEED / WITHDRAW /
     HOLD / REOBSERVE / DONE / PAUSE / REVIEW`），每次 GUI 点击均须经 `decode_gui_click()`
     确定性反解，并过 `SafetyShield` 根信任护栏与本地高精 DLS 逆解短段伺服。
2. **借鉴 Set-of-Mark (SoM) / RoboGround 增强现实叠加**：
   - 支持在 3 路 4:3 无畸变相机视口上叠加标识物 `[M1]..[M4]`、计划入口/出口轴线 `[E]→[X]`、
     针尖准星 `[T]` 及 `[0..1000]` 网格标尺，并支持 `ar_overlay=False` 一键消融。
3. **点击相机的按需 ROI 高清裁切（Active Visual Zoom）**：
   - 若模型点击左侧任一相机视口，反解为 `kind="camera_roi"` 并通过 `crop_camera_roi()`
     返回该区域局部高清裁切图，配合并行工具调用实现按需局部核查。
"""
import base64
import hashlib
import io
import json
import math
import os

import numpy as np

CANVAS_W = 1280
CANVAS_H = 960
HEADER_H = 48
LEFT_W = 896
TILE_W = 448
TILE_H = 336

# 10 个离散语义按钮（2 列 × 5 行），覆盖 H3/H4 全术式动作集
BUTTON_SPECS = (
    ("ALIGN",     "B1", "ALIGN",     "Extra-bone Align",  (14, 165, 233)),
    ("ENTRY",     "B2", "ENTRY",     "Approach Entry",    (56, 189, 248)),
    ("VERIFY",    "B3", "VERIFY",    "Entry Proof",       (245, 158, 11)),
    ("FEED",      "B4", "FEED",      "Intra-bone Feed",   (234, 88, 12)),
    ("WITHDRAW",  "B5", "WITHDRAW",  "Safe Retreat",      (20, 184, 166)),
    ("HOLD",      "B6", "HOLD",      "Hold & Observe",    (16, 185, 129)),
    ("REOBSERVE", "B7", "REOBSERVE", "Refresh Vision",    (99, 102, 241)),
    ("DONE",      "B8", "DONE",      "Finish Phase",      (34, 197, 94)),
    ("PAUSE",     "B9", "PAUSE",     "Pause Consult",     (239, 68, 68)),
    ("REVIEW",    "B10", "REVIEW",   "Human Review",      (220, 38, 38)),
)

COCKPIT_VISION_SYSTEM = """You are the independent visual supervisor reviewing a 1280x960 H4 Surgical Visual Cockpit image.
Left tiles show the live synchronized cameras (fixed_a, fixed_b, fixed_c) plus the Geometric Safety Radar and 6-term Error Budget.
Right panel shows telemetry and discrete semantic action buttons (enabled vs [LOCKED]).
If scene.identical_frames_expected is true (static bone scene), identical frames are expected—never report DUP_STREAM.
Cite valid batch IDs from batch_ids in evidence_ids. Decide level in NORMAL / WARN / STOP_REQUEST / UNKNOWN.
Output JSON ONLY:
{"level":"NORMAL|WARN|STOP_REQUEST|UNKNOWN","evidence_ids":[...],"findings":[{"code":"DUP_STREAM|OCCLUSION|FRAMING|GEOMETRY|NONE","detail":"..."}],"focus":{"camera":"fixed_a|fixed_b|fixed_c","norm_xy":[x,y]}|null,"reason":"concise reason"}."""

COCKPIT_GUI_SYSTEM = """You are the H4 Surgical Orchestrator operating the 1280x960 Surgical Visual Cockpit.
Coordinates use normalized [0..1000] (x: left->right, y: top->bottom).
Inspect the 3 camera feeds, Geometric Safety Radar, Error Budget, and Workflow HUD, then click ONE enabled button on the right control panel (never click [LOCKED] buttons; the deterministic SafetyShield will block illegal clicks).
You may optionally include numeric self-claims in "claims" for code-side verification.
Output JSON ONLY:
{"gui_action":"click","coordinate":[x_norm_0_1000,y_norm_0_1000],"action":"OPTIONAL_ACTION_NAME","evidence_ids":[...],"claims":{"r_mm":0.0,"s_mm":0.0},"reason":"one-line justification"}."""


def _load_font(size=14, bold=False):
    from PIL import ImageFont
    win_fonts = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
    candidates = (
        ["segoeuib.ttf", "arialbd.ttf", "consolab.ttf", "DejaVuSans-Bold.ttf"]
        if bold else
        ["segoeui.ttf", "arial.ttf", "consola.ttf", "DejaVuSans.ttf"]
    )
    for name in candidates:
        for base in (win_fonts, "/usr/share/fonts/truetype/dejavu", "."):
            p = os.path.join(base, name)
            if os.path.isfile(p):
                try:
                    return ImageFont.truetype(p, int(size))
                except Exception:
                    pass
    try:
        return ImageFont.load_default(size=int(size))
    except TypeError:
        return ImageFont.load_default()


def build_layout(cams=("fixed_a", "fixed_b", "fixed_c"),
                 allowed_actions=None, stop_latched=False):
    """构建确定性 1280×960 驾驶舱区域与按钮布局（含像素与 [0..1000] 归一化包围盒）。"""
    cams = tuple(cams or ("fixed_a", "fixed_b", "fixed_c"))
    allowed_set = (set(str(a).upper() for a in allowed_actions)
                   if allowed_actions is not None else None)
    cam_boxes = {}
    slots = [
        (0, HEADER_H, TILE_W, HEADER_H + TILE_H),
        (TILE_W, HEADER_H, 2 * TILE_W, HEADER_H + TILE_H),
        (0, HEADER_H + TILE_H, TILE_W, HEADER_H + 2 * TILE_H),
    ]
    for idx, cam in enumerate(cams[:3]):
        x0, y0, x1, y1 = slots[idx]
        cam_boxes[cam] = {
            "camera": cam,
            "bbox_px": [x0, y0, x1, y1],
            "bbox_norm": [
                round(x0 * 1000.0 / CANVAS_W, 1),
                round(y0 * 1000.0 / CANVAS_H, 1),
                round(x1 * 1000.0 / CANVAS_W, 1),
                round(y1 * 1000.0 / CANVAS_H, 1),
            ],
        }
    radar_box = [TILE_W, HEADER_H + TILE_H, 2 * TILE_W, HEADER_H + 2 * TILE_H]
    budget_box = [0, HEADER_H + 2 * TILE_H, TILE_W, CANVAS_H]
    status_box = [TILE_W, HEADER_H + 2 * TILE_H, 2 * TILE_W, CANVAS_H]
    telemetry_box = [LEFT_W, HEADER_H, CANVAS_W, 208]

    # 右侧按钮网格：x in [908..1268], y in [216..948] -> 2 列 × 5 行
    buttons = {}
    pad_x, pad_y, gap_x, gap_y = 12, 10, 12, 10
    grid_x0 = LEFT_W + pad_x
    grid_y0 = 216
    btn_w = (CANVAS_W - LEFT_W - 2 * pad_x - gap_x) // 2   # 174
    btn_h = (CANVAS_H - grid_y0 - pad_y - 4 * gap_y) // 5  # 138
    for idx, (act, code, title, sub, color) in enumerate(BUTTON_SPECS):
        row = idx // 2
        col = idx % 2
        x0 = grid_x0 + col * (btn_w + gap_x)
        y0 = grid_y0 + row * (btn_h + gap_y)
        x1 = x0 + btn_w
        y1 = y0 + btn_h
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        enabled = (not stop_latched) and (allowed_set is None or act in allowed_set)
        buttons[act] = {
            "button_id": act,
            "code": code,
            "title": title,
            "subtitle": sub,
            "color": list(color),
            "enabled": bool(enabled),
            "bbox_px": [x0, y0, x1, y1],
            "bbox_norm": [
                round(x0 * 1000.0 / CANVAS_W, 1),
                round(y0 * 1000.0 / CANVAS_H, 1),
                round(x1 * 1000.0 / CANVAS_W, 1),
                round(y1 * 1000.0 / CANVAS_H, 1),
            ],
            "center_px": [round(cx, 1), round(cy, 1)],
            "center_norm": [
                round(cx * 1000.0 / CANVAS_W, 1),
                round(cy * 1000.0 / CANVAS_H, 1),
            ],
        }

    return {
        "canvas": [CANVAS_W, CANVAS_H],
        "stop_latched": bool(stop_latched),
        "cameras": cam_boxes,
        "radar_bbox_px": radar_box,
        "budget_bbox_px": budget_box,
        "status_bbox_px": status_box,
        "telemetry_bbox_px": telemetry_box,
        "buttons": buttons,
    }


def decode_gui_click(x, y, layout, coord_space="norm1000"):
    """将模型点击坐标确定性反解为按钮命令、相机 ROI 或越界区域。

    coord_space:
      - "norm1000": DeepSeek / 常见 GUI 代理的 [0..1000] 归一化坐标（默认）
      - "pixel": 原生 [0..1280, 0..960] 像素坐标
    """
    try:
        fx, fy = float(x), float(y)
    except (TypeError, ValueError):
        return {"kind": "invalid", "reason": "NON_NUMERIC_COORD"}
    if not (math.isfinite(fx) and math.isfinite(fy)):
        return {"kind": "invalid", "reason": "NON_FINITE_COORD"}

    if coord_space == "norm1000":
        px = fx * CANVAS_W / 1000.0
        py = fy * CANVAS_H / 1000.0
        nx, ny = fx, fy
    elif coord_space == "pixel":
        px, py = fx, fy
        nx = fx * 1000.0 / CANVAS_W
        ny = fy * 1000.0 / CANVAS_H
    else:
        raise ValueError("UNKNOWN_COORD_SPACE:%s" % coord_space)

    if px < 0.0 or px > CANVAS_W or py < 0.0 or py > CANVAS_H:
        return {"kind": "outside", "px": [round(px, 1), round(py, 1)],
                "norm1000": [round(nx, 1), round(ny, 1)], "reason": "OUT_OF_CANVAS"}

    # 1) 优先匹配右侧离散语义按钮
    for act, b in (layout.get("buttons") or {}).items():
        x0, y0, x1, y1 = b["bbox_px"]
        if x0 <= px <= x1 and y0 <= py <= y1:
            return {
                "kind": "button",
                "button_id": act,
                "action": act,
                "code": b["code"],
                "enabled": bool(b.get("enabled", False)),
                "px": [round(px, 1), round(py, 1)],
                "norm1000": [round(nx, 1), round(ny, 1)],
            }

    # 2) 其次匹配左侧相机视口 -> 按需 ROI 放大裁切
    for cam, cb in (layout.get("cameras") or {}).items():
        x0, y0, x1, y1 = cb["bbox_px"]
        if x0 <= px <= x1 and y0 <= py <= y1:
            u_norm = (px - x0) / max(1.0, float(x1 - x0))
            v_norm = (py - y0) / max(1.0, float(y1 - y0))
            return {
                "kind": "camera_roi",
                "camera": cam,
                "enabled": not bool(layout.get("stop_latched", False)),
                "u_norm": round(max(0.0, min(1.0, u_norm)), 4),
                "v_norm": round(max(0.0, min(1.0, v_norm)), 4),
                "px": [round(px, 1), round(py, 1)],
                "norm1000": [round(nx, 1), round(ny, 1)],
            }

    return {
        "kind": "panel_non_interactive",
        "px": [round(px, 1), round(py, 1)],
        "norm1000": [round(nx, 1), round(ny, 1)],
    }


def crop_camera_roi(img, u_norm, v_norm, box_frac=0.30, out_size=(384, 384)):
    """按归一化视口坐标 (u_norm, v_norm) 裁切原图局部高分辨率 ROI 并放大返回 ndarray。"""
    from PIL import Image
    arr = np.asarray(img, dtype=np.uint8)
    h, w = arr.shape[:2]
    frac = max(0.08, min(0.90, float(box_frac)))
    cw = max(16, int(round(w * frac)))
    ch = max(16, int(round(h * frac)))
    cx = int(round(max(0.0, min(1.0, float(u_norm))) * w))
    cy = int(round(max(0.0, min(1.0, float(v_norm))) * h))
    x0 = max(0, min(w - cw, cx - cw // 2))
    y0 = max(0, min(h - ch, cy - ch // 2))
    crop = arr[y0:y0 + ch, x0:x0 + cw]
    pil = Image.fromarray(crop)
    if out_size:
        pil = pil.resize((int(out_size[0]), int(out_size[1])), Image.Resampling.BILINEAR)
    return np.asarray(pil, dtype=np.uint8), {
        "src_shape": [h, w],
        "crop_bbox_px": [x0, y0, x0 + cw, y0 + ch],
        "out_shape": [int(out_size[1]), int(out_size[0])] if out_size else [ch, cw],
    }


def _quat_wxyz_to_rotmat(q):
    w, x, y, z = [float(v) for v in q]
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=float)


def project_world_to_cam(pt_w, cam_info):
    """按 MuJoCo OpenGL 相机约定将世界坐标 3D 点投影到图像像素 (u, v)；在相机后方返回 None。"""
    if pt_w is None or not cam_info:
        return None
    p_w = np.asarray(pt_w, float).reshape(3)
    p_c = np.asarray(cam_info["pos_w_m"], float).reshape(3)
    Rc = _quat_wxyz_to_rotmat(cam_info["quat_wxyz"])
    rel_c = Rc.T @ (p_w - p_c)
    depth = -float(rel_c[2])
    if depth <= 1e-4:
        return None
    f = float(cam_info["f_px"])
    cx = float(cam_info["cx"])
    cy = float(cam_info["cy"])
    u = cx + f * (float(rel_c[0]) / depth)
    v = cy - f * (float(rel_c[1]) / depth)
    w, h = float(cam_info.get("w", CANVAS_W)), float(cam_info.get("h", CANVAS_H))
    if -40.0 <= u <= w + 40.0 and -40.0 <= v <= h + 40.0:
        return (round(u, 1), round(v, 1))
    return None


def build_ar_overlays_from_runtime(rt, cams=("fixed_a", "fixed_b", "fixed_c")):
    """从 MuJoCo Runtime 的实时光学估计位姿（零真值）、相机参数、计划入口/出口与针尖生成 AR+SoM 投影。"""
    camparams = getattr(rt, "camparams", None) or {}
    if not camparams:
        return {}
    pose = getattr(rt, "pose", None) or getattr(rt, "prev_pose", None)
    R_fem, x_fem = None, None
    R_act, x_act = None, None
    if pose is not None and getattr(pose, "R", None) is not None:
        R_fem = np.asarray(pose.R, float)
        x_fem = np.asarray(pose.x, float).reshape(3)
        if hasattr(rt, "pose_for_bone"):
            R_a, x_a = rt.pose_for_bone(pose)
            if R_a is not None and x_a is not None:
                R_act = np.asarray(R_a, float)
                x_act = np.asarray(x_a, float).reshape(3)
        if R_act is None:
            R_act, x_act = R_fem, x_fem
    # ★ 严格零真值隔离：首帧光学配准完成前不回退到 rt.plan["R0"/"x0"] 真值！

    markers_w = {}
    if R_fem is not None and x_fem is not None:
        mk_src = (getattr(getattr(rt, "case", None), "markers_ct", None)
                  or (getattr(rt, "doc", None) or {}).get("markers_ct_m") or {})
        for mid, pt in mk_src.items():
            try:
                markers_w[str(mid)] = R_fem @ np.asarray(pt, float).reshape(3) + x_fem
            except Exception:
                pass
    if pose is not None and getattr(pose, "tibia_valid", False) and getattr(pose, "tibia_R", None) is not None:
        tmk_src = getattr(getattr(rt, "case", None), "tibia_markers_ct", None) or {}
        Rt, xt = np.asarray(pose.tibia_R, float), np.asarray(pose.tibia_x, float).reshape(3)
        for tid, pt in tmk_src.items():
            try:
                markers_w[str(tid)] = Rt @ np.asarray(pt, float).reshape(3) + xt
            except Exception:
                pass

    entry_w, exit_w = None, None
    if R_act is not None and x_act is not None and getattr(rt, "case", None) is not None:
        try:
            tg = rt.case.targets_ct()
            if tg.get("entry") is not None:
                entry_w = R_act @ np.asarray(tg["entry"], float).reshape(3) + x_act
            _end = tg.get("end") if tg.get("end") is not None else tg.get("exit")
            if _end is not None:
                exit_w = R_act @ np.asarray(_end, float).reshape(3) + x_act
        except Exception:
            pass

    tip_w = None
    if getattr(rt, "execu", None) is not None:
        try:
            tip_w = np.asarray(rt.execu.tip(), float).reshape(3)
        except Exception:
            tip_w = None

    overlays = {}
    for cam in cams:
        ci = camparams.get(cam)
        if not ci:
            continue
        mk_2d = {}
        for mid, pw in markers_w.items():
            uv = project_world_to_cam(pw, ci)
            if uv is not None:
                mk_2d[mid] = uv
        overlays[cam] = {
            "markers_2d": mk_2d,
            "entry_2d": project_world_to_cam(entry_w, ci),
            "exit_2d": project_world_to_cam(exit_w, ci),
            "tip_2d": project_world_to_cam(tip_w, ci),
        }
    return overlays


def _draw_ar_overlay(draw, tile_box, src_shape, overlay, font_sm):
    """在单路相机视口上绘制 Set-of-Mark (SoM) 标识物徽章、计划轴线与针尖准星（严格裁切在视口内）。"""
    if not overlay:
        return
    x0, y0, x1, y1 = tile_box
    tw, th = float(x1 - x0), float(y1 - y0)
    sh, sw = float(src_shape[0]), float(src_shape[1])
    sx, sy = tw / max(1.0, sw), th / max(1.0, sh)

    def to_tile(pt):
        return (x0 + float(pt[0]) * sx, y0 + float(pt[1]) * sy)

    def in_tile(px, py):
        return (x0 + 2 <= px <= x1 - 2) and (y0 + 2 <= py <= y1 - 2)

    def draw_badge(ax, ay, text, bg, border, fg, dx=8, dy=-10):
        bw = max(26, 7 * len(text) + 8)
        bh = 16
        bx0 = max(x0 + 3, min(x1 - bw - 3, ax + dx))
        by0 = max(y0 + 26, min(y1 - bh - 3, ay + dy))
        draw.rectangle([bx0, by0, bx0 + bw, by0 + bh], fill=bg, outline=border, width=1)
        draw.text((bx0 + 3, by0 + 1), text, fill=fg, font=font_sm)

    # 计划入口 -> 出口轴线
    ep = overlay.get("entry_2d")
    xp = overlay.get("exit_2d")
    if ep is not None and xp is not None:
        p0, p1 = to_tile(ep), to_tile(xp)
        if in_tile(*p0) and in_tile(*p1):
            draw.line([p0, p1], fill=(250, 204, 21), width=2)
    if ep is not None:
        ex, ey = to_tile(ep)
        if in_tile(ex, ey):
            draw.ellipse([ex - 6, ey - 6, ex + 6, ey + 6], outline=(250, 204, 21), width=2)
            draw_badge(ex, ey, "[E]", (15, 23, 42), (250, 204, 21), (250, 204, 21), dx=-36, dy=6)

    # 针尖准星
    tp = overlay.get("tip_2d")
    if tp is not None:
        tx, ty = to_tile(tp)
        if in_tile(tx, ty):
            draw.line([(tx - 10, ty), (tx + 10, ty)], fill=(34, 211, 238), width=2)
            draw.line([(tx, ty - 10), (tx, ty + 10)], fill=(34, 211, 238), width=2)
            draw.ellipse([tx - 5, ty - 5, tx + 5, ty + 5], outline=(34, 211, 238), width=2)
            draw_badge(tx, ty, "[T]", (8, 51, 68), (34, 211, 238), (165, 243, 252), dx=10, dy=-16)

    # 4 枚骨标识物 SoM 标签（交错偏移，避免相邻标签重叠或越出视口）
    _offsets = {
        "M1": (-40, -18),
        "M2": (8, 6),
        "M3": (-40, 6),
        "M4": (8, -18),
    }
    markers = overlay.get("markers_2d") or {}
    for mid, pt in sorted(markers.items()):
        if pt is None:
            continue
        mx, my = to_tile(pt)
        if not in_tile(mx, my):
            continue
        draw.ellipse([mx - 4, my - 4, mx + 4, my + 4],
                     fill=(16, 185, 129), outline=(255, 255, 255), width=1)
        dx, dy = _offsets.get(str(mid), (8, -10))
        draw_badge(mx, my, "[%s]" % str(mid), (6, 78, 59), (16, 185, 129), (236, 253, 245),
                   dx=dx, dy=dy)


def _draw_radar_tile(draw, box, state, font_hd, font_md, font_sm):
    """绘制 Tile 3：虚拟夹具圆柱安全雷达（左侧靶心）+ 沿轴深度刻度（右侧）。"""
    x0, y0, x1, y1 = box
    draw.rectangle(box, fill=(15, 23, 42), outline=(51, 65, 85), width=2)
    draw.rectangle([x0, y0, x1, y0 + 26], fill=(30, 41, 59))
    draw.text((x0 + 10, y0 + 5),
              "GEOMETRIC SAFETY RADAR & CBF VIRTUAL FIXTURE",
              fill=(226, 232, 240), font=font_sm)

    st = state or {}
    r_mm = float(st.get("r_mm") or 0.0)
    lat_tol = max(0.1, float(st.get("lateral_tol_mm") or 1.0))
    ang_deg = float(st.get("ang_deg") or 0.0)
    s_mm = float(st.get("s_mm") if st.get("s_mm") is not None else -150.0)
    plan_mm = max(1.0, float(st.get("plan_mm") or 77.6))
    proof_ok = bool(st.get("entry_proof_ok", False))

    # ── 左侧：靶心圆柱安全管雷达 ──
    cx, cy = x0 + 140, y0 + 178
    R_outer = 104
    scale_mm = max(3.0 * lat_tol, 3.0)
    px_per_mm = R_outer / scale_mm
    for mult, col in ((3.0, (71, 85, 105)), (1.5, (245, 158, 11)), (1.0, (16, 185, 129))):
        rad = min(R_outer, int(round(mult * lat_tol * px_per_mm)))
        draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], outline=col, width=2)
    # 十字准线
    draw.line([(cx - R_outer, cy), (cx + R_outer, cy)], fill=(51, 65, 85), width=1)
    draw.line([(cx, cy - R_outer), (cx, cy + R_outer)], fill=(51, 65, 85), width=1)

    # 针尖横偏落点（若未提供方向角，按 ang_deg 映射方位便于直观显示）
    theta = math.radians(float(st.get("r_azim_deg") or (ang_deg * 37.0)))
    r_draw = min(scale_mm, r_mm) * px_per_mm
    px = cx + r_draw * math.cos(theta)
    py = cy - r_draw * math.sin(theta)
    dot_col = (16, 185, 129) if r_mm <= lat_tol else (239, 68, 68)
    draw.line([(cx, cy), (px, py)], fill=dot_col, width=2)
    draw.ellipse([px - 6, py - 6, px + 6, py + 6], fill=dot_col, outline=(255, 255, 255), width=1)

    h_lat = lat_tol * lat_tol - r_mm * r_mm
    draw.text((x0 + 12, y0 + 36),
              "r=%.2f mm (tol=%.1f)  ang=%.2f deg" % (r_mm, lat_tol, ang_deg),
              fill=(248, 250, 252), font=font_sm)
    draw.text((x0 + 12, y1 - 24),
              "CBF h_lat = %+.2f mm^2 [%s]"
              % (h_lat, "SAFE" if h_lat >= 0 else "VIOLATION"),
              fill=(52, 211, 153) if h_lat >= 0 else (248, 113, 113), font=font_sm)

    # ── 右侧：骨外/骨内沿轴深度标尺 (-150 -> 0 -> +plan_mm) ──
    gx0, gx1 = x0 + 312, x0 + 344
    gy0, gy1 = y0 + 54, y1 - 36
    s_min, s_max = -150.0, plan_mm + 10.0

    def s_to_y(val):
        t = (float(val) - s_min) / max(1.0, (s_max - s_min))
        t = max(0.0, min(1.0, t))
        return int(round(gy0 + t * (gy1 - gy0)))

    y_cortex = s_to_y(0.0)
    y_plan = s_to_y(plan_mm)
    # 骨外区（蓝灰）与骨内隧道区（琥珀）
    draw.rectangle([gx0, gy0, gx1, y_cortex], fill=(30, 58, 138), outline=(96, 165, 250), width=1)
    draw.rectangle([gx0, y_cortex, gx1, gy1], fill=(120, 53, 15), outline=(251, 191, 36), width=1)
    # 皮质面 s=0 与目标底面 s=plan_mm
    draw.line([(gx0 - 10, y_cortex), (gx1 + 10, y_cortex)], fill=(248, 113, 113), width=2)
    draw.line([(gx0 - 10, y_plan), (gx1 + 10, y_plan)], fill=(52, 211, 153), width=2)
    draw.text((gx1 + 14, y_cortex - 7), "0 CORTEX", fill=(248, 113, 113), font=font_sm)
    draw.text((gx1 + 14, y_plan - 7), "+%.1f" % plan_mm, fill=(52, 211, 153), font=font_sm)
    draw.text((gx1 + 14, gy0 - 4), "-150", fill=(148, 163, 184), font=font_sm)

    # 当前尖端深度指示器
    y_now = s_to_y(s_mm)
    draw.polygon([(gx0 - 14, y_now - 6), (gx0 - 2, y_now), (gx0 - 14, y_now + 6)],
                 fill=(34, 211, 238))
    draw.text((gx0 - 52, y_now - 7), "%+.0f" % s_mm, fill=(34, 211, 238), font=font_sm)

    # 入口复核状态徽章
    badge_col = (16, 185, 129) if proof_ok else (245, 158, 11)
    draw.rectangle([x0 + 286, y0 + 30, x1 - 10, y0 + 48], fill=badge_col)
    draw.text((x0 + 292, y0 + 32),
              "PROOF: VALID" if proof_ok else "PROOF: PENDING",
              fill=(15, 23, 42), font=font_sm)


def _draw_budget_panel(draw, box, budget_rec, font_sm):
    """绘制底部左侧：6 项误差预算分解条形图 + 标识物 SVD 条件数徽章。"""
    x0, y0, x1, y1 = box
    draw.rectangle(box, fill=(15, 23, 42), outline=(51, 65, 85), width=2)
    draw.rectangle([x0, y0, x1, y0 + 24], fill=(30, 41, 59))
    draw.text((x0 + 10, y0 + 4),
              "6-TERM ERROR BUDGET & MARKER SVD CONDITION",
              fill=(226, 232, 240), font=font_sm)

    rec = budget_rec or {}
    terms = rec.get("terms") or {}
    order = (
        ("eps_calib_mm",  "Calib"),
        ("eps_marker_mm", "Marker"),
        ("eps_triang_mm", "Triang"),
        ("eps_pnp_mm",    "PnP/Q"),
        ("eps_sync_mm",   "Sync"),
        ("eps_exec_mm",   "Exec"),
    )
    rss = float(rec.get("rss_total_mm") or 0.0)
    dom = str(rec.get("dominant_term") or "-")
    bar_x0 = x0 + 82
    bar_max_w = 240
    scale_max = max(2.0, max([float(terms.get(k) or 0.0) for k, _ in order] + [0.1]))
    for idx, (key, label) in enumerate(order):
        val = float(terms.get(key) or 0.0)
        yy = y0 + 34 + idx * 24
        is_dom = (key == dom and val > 0.0)
        draw.text((x0 + 12, yy), label, fill=(203, 213, 225), font=font_sm)
        draw.rectangle([bar_x0, yy + 2, bar_x0 + bar_max_w, yy + 16], fill=(30, 41, 59))
        bw = int(round(min(1.0, val / scale_max) * bar_max_w))
        col = (245, 158, 11) if is_dom else (56, 189, 248)
        if bw > 0:
            draw.rectangle([bar_x0, yy + 2, bar_x0 + bw, yy + 16], fill=col)
        draw.text((bar_x0 + bar_max_w + 8, yy), "%.3f mm" % val,
                  fill=(251, 191, 36) if is_dom else (226, 232, 240), font=font_sm)

    # 底部汇总：RSS + SVD
    svd = rec.get("svd") or {}
    planarity = svd.get("planarity_ratio")
    cop = svd.get("coplanar_risk")
    svd_txt = ("SVD s3/s1=%.3f [%s]" % (float(planarity), "RISK" if cop else "OK")
               if planarity is not None else "SVD: N/A")
    draw.text((x0 + 12, y1 - 44),
              "RSS Total: %.3f mm   |   Dominant: %s" % (rss, dom.replace("_mm", "")),
              fill=(52, 211, 153) if rss <= 2.0 else (248, 113, 113), font=font_sm)
    draw.text((x0 + 12, y1 - 24), svd_txt,
              fill=(248, 113, 113) if cop else (148, 163, 184), font=font_sm)


def _draw_status_panel(draw, box, state, font_sm):
    """绘制底部右侧：工作流游标、安全护栏、双速认知路由与 SRT-H 恢复状态。"""
    x0, y0, x1, y1 = box
    draw.rectangle(box, fill=(15, 23, 42), outline=(51, 65, 85), width=2)
    draw.rectangle([x0, y0, x1, y0 + 24], fill=(30, 41, 59))
    draw.text((x0 + 10, y0 + 4),
              "WORKFLOW / SHIELD / COGNITIVE / RECOVERY HUD",
              fill=(226, 232, 240), font=font_sm)
    st = state or {}
    allowed = ", ".join(st.get("allowed_actions") or ()) or "-"
    lines = [
        ("Stage / Zone :", "%s  [%s]" % (st.get("phase") or "-", st.get("zone") or "-")),
        ("Allowed      :", allowed[:44]),
        ("Reg / Pose   :", "reg_v%s | age=%.2fs / %.2fs | n_mk=%s"
         % (st.get("reg_version", 0), float(st.get("pose_age_s") or 0.0),
            float(st.get("max_pose_age_s") or 1.6), st.get("n_markers", 0))),
        ("Shield       :", "checked=%d blocked=%d clamped=%d claims_int=%d"
         % (int(st.get("shield_checked") or 0), int(st.get("shield_blocked") or 0),
            int(st.get("shield_clamped") or 0), int(st.get("claims_intercepted") or 0))),
        ("Cognitive    :", "mode=%s | thinking=%s (fast=%d slow=%d)"
         % (st.get("thinking_policy") or "adaptive",
            st.get("thinking_now") or "disabled",
            int(st.get("fast_calls") or 0), int(st.get("slow_calls") or 0))),
        ("Recovery     :", "%s (triggers=%d escalations=%d)"
         % (st.get("recovery_active") or "IDLE",
            int(st.get("recovery_triggers") or 0),
            int(st.get("recovery_escalations") or 0))),
        ("Last Event   :", str(st.get("last_note") or "NOMINAL")[:46]),
    ]
    for idx, (k, v) in enumerate(lines):
        yy = y0 + 34 + idx * 27
        draw.text((x0 + 10, yy), k, fill=(148, 163, 184), font=font_sm)
        draw.text((x0 + 106, yy), v, fill=(241, 245, 249), font=font_sm)


def compose_cockpit(cam_images, state=None, ar_overlays=None, budget_rec=None,
                    ar_overlay=True, cams=("fixed_a", "fixed_b", "fixed_c")):
    """合成标准 1280×960 H4 手术视觉驾驶舱 RGB 图像，返回 (rgb_ndarray, layout_dict)。"""
    from PIL import Image, ImageDraw
    cams = tuple(cams or ("fixed_a", "fixed_b", "fixed_c"))
    st = dict(state or {})
    allowed = st.get("allowed_actions")
    stop_latched = bool(st.get("stop_latched", False))
    layout = build_layout(cams=cams, allowed_actions=allowed, stop_latched=stop_latched)

    canvas = Image.new("RGB", (CANVAS_W, CANVAS_H), (9, 13, 24))
    draw = ImageDraw.Draw(canvas)
    font_hd = _load_font(18, bold=True)
    font_md = _load_font(15, bold=True)
    font_sm = _load_font(12, bold=False)
    font_xs = _load_font(11, bold=False)

    # ── 顶部标题栏 (1280×48) ──
    draw.rectangle([0, 0, CANVAS_W, HEADER_H], fill=(15, 23, 42))
    draw.line([(0, HEADER_H - 1), (CANVAS_W, HEADER_H - 1)], fill=(56, 189, 248), width=2)
    title = ("H4 SURGICAL VISUAL COCKPIT  |  PHASE: %s (%s)  |  t=%.2fs"
             % (st.get("phase") or "INIT", st.get("zone") or "extra_bone",
                float(st.get("t_s") or 0.0)))
    draw.text((16, 13), title, fill=(248, 250, 252), font=font_hd)
    shield_tag = "STOP LATCHED" if stop_latched else "SHIELD: ARMED"
    tag_col = (239, 68, 68) if stop_latched else (16, 185, 129)
    draw.rectangle([CANVAS_W - 180, 9, CANVAS_W - 14, 39], fill=tag_col)
    draw.text((CANVAS_W - 166, 15), shield_tag, fill=(15, 23, 42), font=font_md)

    # ── 左侧 3 路 4:3 无畸变相机视口 ──
    cam_images = cam_images or {}
    ar_overlays = ar_overlays or {}
    for idx, cam in enumerate(cams[:3]):
        cb = layout["cameras"][cam]
        x0, y0, x1, y1 = cb["bbox_px"]
        img = cam_images.get(cam)
        if img is not None:
            arr = np.asarray(img, dtype=np.uint8)
            src_shape = arr.shape[:2]
            pil_cam = Image.fromarray(arr).resize((TILE_W, TILE_H), Image.Resampling.BILINEAR)
            canvas.paste(pil_cam, (x0, y0))
            if ar_overlay and cam in ar_overlays:
                _draw_ar_overlay(draw, (x0, y0, x1, y1), src_shape, ar_overlays[cam], font_xs)
        else:
            draw.rectangle([x0, y0, x1, y1], fill=(17, 24, 39))
            draw.text((x0 + 145, y0 + 158), "NO SIGNAL: %s" % cam,
                      fill=(248, 113, 113), font=font_md)
        # 边框 + 视口角标
        draw.rectangle([x0, y0, x1, y1], outline=(51, 65, 85), width=2)
        draw.rectangle([x0 + 4, y0 + 4, x0 + 186, y0 + 24], fill=(15, 23, 42))
        ar_flag = "AR+SoM" if ar_overlay else "RAW"
        draw.text((x0 + 10, y0 + 7),
                  "[CAM %d] %s  [%s]" % (idx + 1, cam, ar_flag),
                  fill=(56, 189, 248), font=font_xs)

    # ── Tile 3：安全雷达 + 沿轴深度计 ──
    _draw_radar_tile(draw, layout["radar_bbox_px"], st, font_hd, font_md, font_sm)

    # ── 底部两块分析面板 ──
    _draw_budget_panel(draw, layout["budget_bbox_px"], budget_rec, font_sm)
    _draw_status_panel(draw, layout["status_bbox_px"], st, font_sm)

    # ── 右侧遥测卡片 (896..1280, 48..208) ──
    tx0, ty0, tx1, ty1 = layout["telemetry_bbox_px"]
    draw.rectangle([tx0, ty0, tx1, ty1], fill=(15, 23, 42), outline=(51, 65, 85), width=2)
    draw.rectangle([tx0, ty0, tx1, ty0 + 26], fill=(30, 41, 59))
    draw.text((tx0 + 12, ty0 + 5),
              "TELEMETRY & DISCRETE CONTROL PANEL",
              fill=(226, 232, 240), font=font_sm)
    metrics_rows = [
        ("dist_mm",  "%.2f mm" % float(st.get("dist_mm") or 0.0),
         "r_mm",     "%.2f mm" % float(st.get("r_mm") or 0.0)),
        ("s_mm",     "%+.1f / %.1f" % (float(st.get("s_mm") or 0.0),
                                       float(st.get("plan_mm") or 77.6)),
         "ang_deg",  "%.2f deg" % float(st.get("ang_deg") or 0.0)),
        ("pose_age", "%.2f s" % float(st.get("pose_age_s") or 0.0),
         "grant",    "%.1f s" % float(st.get("grant_left_s") or 0.0)),
        ("markers",  "%s / 4" % st.get("n_markers", 0),
         "consec_ok", str(st.get("consec_ok", 0))),
    ]
    for r_idx, (k1, v1, k2, v2) in enumerate(metrics_rows):
        yy = ty0 + 36 + r_idx * 29
        draw.text((tx0 + 14, yy), k1 + ":", fill=(148, 163, 184), font=font_sm)
        draw.text((tx0 + 82, yy), v1, fill=(248, 250, 252), font=font_md)
        draw.text((tx0 + 206, yy), k2 + ":", fill=(148, 163, 184), font=font_sm)
        draw.text((tx0 + 276, yy), v2, fill=(248, 250, 252), font=font_md)

    # ── 右侧 10 个 Skydive 风格离散语义按钮 ──
    draw.rectangle([LEFT_W, 208, CANVAS_W, CANVAS_H],
                   fill=(11, 17, 30), outline=(51, 65, 85), width=2)
    for act, b in layout["buttons"].items():
        bx0, by0, bx1, by1 = b["bbox_px"]
        en = b["enabled"]
        col = tuple(b["color"])
        if en:
            fill_bg = (24, 35, 56)
            border = col
            title_col = (248, 250, 252)
            sub_col = (203, 213, 225)
            badge_bg = col
            badge_txt = "ENABLED"
            badge_fg = (15, 23, 42)
        else:
            fill_bg = (18, 24, 38)
            border = (51, 65, 85)
            title_col = (100, 116, 139)
            sub_col = (71, 85, 105)
            badge_bg = (30, 41, 59)
            badge_txt = "LOCKED"
            badge_fg = (100, 116, 139)

        draw.rectangle([bx0, by0, bx1, by1], fill=fill_bg, outline=border, width=3 if en else 1)
        # 顶色条
        draw.rectangle([bx0, by0, bx1, by0 + 22], fill=badge_bg)
        draw.text((bx0 + 8, by0 + 4), "[%s] %s" % (b["code"], badge_txt),
                  fill=badge_fg, font=font_xs)
        # 按钮主标题与说明
        draw.text((bx0 + 12, by0 + 38), b["title"], fill=title_col, font=font_hd)
        draw.text((bx0 + 12, by0 + 68), b["subtitle"], fill=sub_col, font=font_sm)
        cx_n, cy_n = b["center_norm"]
        draw.text((bx0 + 12, by1 - 24),
                  "xy=[%d, %d]" % (int(round(cx_n)), int(round(cy_n))),
                  fill=(148, 163, 184) if en else (71, 85, 105), font=font_xs)

    return np.asarray(canvas, dtype=np.uint8), layout


def encode_cockpit_png(rgb_img):
    """编码驾驶舱图像为 PNG 字节与 sha256。"""
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(np.asarray(rgb_img, dtype=np.uint8)).save(buf, format="PNG", optimize=True)
    data = buf.getvalue()
    return data, hashlib.sha256(data).hexdigest()


_V_UNSET = object()


def build_cockpit_messages(cam_images, state=None, ar_overlays=None, budget_rec=None,
                           mode="hybrid_vision", ar_overlay=True,
                           cams=("fixed_a", "fixed_b", "fixed_c"),
                           model=None, thinking=None, max_tokens=_V_UNSET,
                           batch_ids=None, extra_context=None):
    """构造单张 1280×960 驾驶舱多模态请求体，返回 (body, assets, layout)。

    相比 H3v1 每轮 6~9 张原始 1280×960 PNG（数 MB），本方案合并为 1 张 1280×960 PNG，
    在零服务端缩放失真的前提下显著降低多模态 token 与带宽成本。
    """
    from h4_vision_client import (
        _UNSET as _VCLIENT_UNSET,
        resolve_max_tokens as _res_vmax_tokens,
        resolve_model as _res_vmodel,
    )
    rgb, layout = compose_cockpit(
        cam_images, state=state, ar_overlays=ar_overlays,
        budget_rec=budget_rec, ar_overlay=ar_overlay, cams=cams,
    )
    png, sha = encode_cockpit_png(rgb)
    tag = "cockpit/%s" % (sha[:12])
    assets = [{
        "batch_id": (state or {}).get("batch_id"),
        "cam": "cockpit_1280x960",
        "tag": tag,
        "sha256": sha,
        "bytes": len(png),
        "png": png,
        "dup_of": None,
        "capture_wall": float((state or {}).get("t_s") or 0.0),
        "shape": [CANVAS_H, CANVAS_W, 3],
    }]
    btn_summary = {
        act: {"code": b["code"], "enabled": b["enabled"], "center_norm": b["center_norm"]}
        for act, b in layout["buttons"].items()
    }
    sys_prompt = COCKPIT_GUI_SYSTEM if mode == "gui_click" else COCKPIT_VISION_SYSTEM
    user_obj = {
        "cockpit_mode": mode,
        "canvas": [CANVAS_W, CANVAS_H],
        "coord_space": "norm1000",
        "ar_overlay": bool(ar_overlay),
        "phase": (state or {}).get("phase"),
        "zone": (state or {}).get("zone"),
        "allowed_actions": list((state or {}).get("allowed_actions") or ()),
        "buttons": btn_summary,
        "asset_sha256": sha,
    }
    if batch_ids is not None:
        user_obj["batch_ids"] = list(batch_ids)
    if isinstance(extra_context, dict):
        for ek, ev in extra_context.items():
            if ev is not None and ek not in user_obj:
                user_obj[ek] = ev
    user_text = json.dumps(user_obj, ensure_ascii=False, sort_keys=True)
    user_content = [
        {"type": "text", "text": user_text},
        {"type": "image_url",
         "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode("ascii")}},
    ]
    body = {
        "model": _res_vmodel(model),
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_content},
        ],
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
    }
    if thinking in ("enabled", "disabled"):
        body["thinking"] = {"type": thinking}
    mt = _res_vmax_tokens(_VCLIENT_UNSET if max_tokens is _V_UNSET else max_tokens)
    if mt is not None and mt > 0:
        body["max_tokens"] = int(mt)
    return body, assets, layout


def parse_cockpit_reply(text, layout, coord_space="norm1000"):
    """解析驾驶舱模式回包：同时支持 Skydive/DeepSeek GUI 点击 JSON 与经典 action JSON。

    返回标准化的 dict，包含：
      - action: 反解后的动作名（若是按钮点击，以坐标反解结果为准，防止文字与点击不一致）
      - gui_decoded: decode_gui_click() 的确定性结果（若有坐标）
      - evidence_ids / claims / reason / raw_obj
    """
    from h3_llm_client import parse_reply as _parse_json
    obj = _parse_json(text)
    out = dict(obj)
    coord = obj.get("coordinate") or obj.get("click") or obj.get("point")
    decoded = None
    if isinstance(coord, (list, tuple)) and len(coord) == 2:
        decoded = decode_gui_click(coord[0], coord[1], layout, coord_space=coord_space)
        out["gui_decoded"] = decoded
        if decoded.get("kind") == "button":
            # 安全第一：以真实点击到的按钮为准，防止模型在 JSON 里写一个 action 却点了另一个按钮
            out["action"] = decoded["action"]
            out["gui_button_enabled"] = bool(decoded["enabled"])
        elif decoded.get("kind") == "camera_roi":
            out["action"] = "REOBSERVE"
            out["focus"] = {
                "camera": decoded["camera"],
                "u_norm": decoded["u_norm"],
                "v_norm": decoded["v_norm"],
            }
            out["gui_button_enabled"] = True
        else:
            out["action"] = "HOLD"
            out["gui_button_enabled"] = False
    return out
