# -*- coding: utf-8 -*-
"""H4.8 时空融合手术视觉驾驶舱（1280×960 零缩放画布，纯流式观测，已移除低收益 gui_click 假按钮）。

核心价值（已由实测消融证明）：
1. **单图多视角载荷压缩**：将 3 路同步 1280×960 相机合成单张 1280×960 RGB 画布，
   载荷字节压缩 ~72%，输入图数从 6→1，精准命中 DeepSeek 零缩放分辨率甜点。
2. **零真值 AR + SoM + 时序轨迹残影（4D 时空融合）**：
   - 仅依据实时光学估计位姿投影标识物 `[M1..M4]`/`[T1..T4]`、计划轴线 `[E]→[X]`、针尖准星 `[T]`；
   - 叠加最近 8 帧连续针尖运动轨迹残影（`tip_trail_2d`），单张画面同时传递空间位置与时间运动趋势。
3. **Skydive 风格右侧实时时序流面板**（替代原 10 个冗余 GUI 按钮）：
   - 实时遥测与 FMEA/权变授权态势卡片；
   - 连续 16 帧实时波形示波器（`r_mm`、`rss_total_mm`、`pose_age_s` 含警戒/红线）；
   - 最近 6 条关键帧差分事件流（`t | Δs | Δr | Δleg | Δknee | 触发原因`）。
4. **按需 ROI 高清裁切**：保留 `crop_camera_roi()` 供 `SurgicalToolBox.inspect_camera_roi` 调用。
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

COCKPIT_VISION_SYSTEM = """You are the independent visual supervisor reviewing a 1280x960 H4 Spatiotemporal Surgical Visual Cockpit image.
Left tiles show the live synchronized cameras (fixed_a, fixed_b, fixed_c) with zero-truth AR/SoM overlays and 8-frame tip motion trails, plus the Geometric Safety Radar and 6-term Error Budget.
Right panel shows live telemetry, continuous time-series sparklines (r_mm, RSS error, pose_age), and keyframe delta stream events.
If scene.identical_frames_expected is true (static bone scene), identical frames are expected—never report DUP_STREAM.
Cite valid batch IDs from batch_ids in evidence_ids. Decide level in NORMAL / WARN / STOP_REQUEST / UNKNOWN.
Output JSON ONLY:
{"level":"NORMAL|WARN|STOP_REQUEST|UNKNOWN","evidence_ids":[...],"findings":[{"code":"DUP_STREAM|OCCLUSION|FRAMING|GEOMETRY|NONE","detail":"..."}],"focus":{"camera":"fixed_a|fixed_b|fixed_c","norm_xy":[x,y]}|null,"reason":"concise reason"}."""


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
    """构建确定性 1280×960 时空流式驾驶舱区域布局。"""
    cams = tuple(cams or ("fixed_a", "fixed_b", "fixed_c"))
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
    return {
        "canvas": [CANVAS_W, CANVAS_H],
        "stop_latched": bool(stop_latched),
        "cameras": cam_boxes,
        "radar_bbox_px": [TILE_W, HEADER_H + TILE_H, 2 * TILE_W, HEADER_H + 2 * TILE_H],
        "budget_bbox_px": [0, HEADER_H + 2 * TILE_H, TILE_W, CANVAS_H],
        "status_bbox_px": [TILE_W, HEADER_H + 2 * TILE_H, 2 * TILE_W, CANVAS_H],
        "telemetry_bbox_px": [LEFT_W, HEADER_H, CANVAS_W, 240],
        "sparkline_bbox_px": [LEFT_W, 240, CANVAS_W, 592],
        "stream_log_bbox_px": [LEFT_W, 592, CANVAS_W, CANVAS_H],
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


def build_ar_overlays_from_runtime(rt, cams=("fixed_a", "fixed_b", "fixed_c"),
                                   tip_trail_w=None):
    """从 MuJoCo Runtime 的实时光学估计位姿（零真值）与连续针尖轨迹生成 AR+SoM+时序残影投影。"""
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
    # ★ 严格零真值隔离：首帧光学配准完成前不回退到 rt.plan["R0"/"x0"] 真值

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
        trail_2d = []
        for ptw in (tip_trail_w or ()):
            uv = project_world_to_cam(ptw, ci)
            if uv is not None:
                trail_2d.append(uv)
        overlays[cam] = {
            "markers_2d": mk_2d,
            "entry_2d": project_world_to_cam(entry_w, ci),
            "exit_2d": project_world_to_cam(exit_w, ci),
            "tip_2d": project_world_to_cam(tip_w, ci),
            "tip_trail_2d": trail_2d,
        }
    return overlays


def _draw_ar_overlay(draw, tile_box, src_shape, overlay, font_sm):
    """在单路相机视口上绘制 SoM 标识物、计划轴线、8 帧连续运动残影与针尖准星。"""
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

    # 8 帧连续针尖运动轨迹残影（从暗青渐变至亮青）
    trail = overlay.get("tip_trail_2d") or []
    if len(trail) >= 2:
        pts_t = [to_tile(p) for p in trail]
        n_seg = len(pts_t) - 1
        for i in range(n_seg):
            a, b = pts_t[i], pts_t[i + 1]
            if in_tile(*a) and in_tile(*b):
                frac = float(i + 1) / float(max(1, n_seg))
                col = (int(14 + 20 * frac), int(95 + 116 * frac), int(130 + 108 * frac))
                draw.line([a, b], fill=col, width=2)
                draw.ellipse([a[0] - 2, a[1] - 2, a[0] + 2, a[1] + 2], fill=col)

    # 针尖准星
    tp = overlay.get("tip_2d")
    if tp is not None:
        tx, ty = to_tile(tp)
        if in_tile(tx, ty):
            draw.line([(tx - 10, ty), (tx + 10, ty)], fill=(34, 211, 238), width=2)
            draw.line([(tx, ty - 10), (tx, ty + 10)], fill=(34, 211, 238), width=2)
            draw.ellipse([tx - 5, ty - 5, tx + 5, ty + 5], outline=(34, 211, 238), width=2)
            draw_badge(tx, ty, "[T]", (8, 51, 68), (34, 211, 238), (165, 243, 252), dx=10, dy=-16)

    # 骨标识物 SoM 标签
    _offsets = {
        "M1": (-40, -18),
        "M2": (8, 6),
        "M3": (-40, 6),
        "M4": (8, -18),
    }
    markers = overlay.get("markers_2d") or {}
    for mid, pt in sorted(markers.items()):
        mx, my = to_tile(pt)
        if in_tile(mx, my):
            draw.ellipse([mx - 4, my - 4, mx + 4, my + 4], outline=(16, 185, 129), width=2)
            dx, dy = _offsets.get(str(mid), (8, -12))
            draw_badge(mx, my, "[%s]" % mid, (6, 78, 59), (52, 211, 153), (209, 250, 229), dx=dx, dy=dy)


def _draw_radar_tile(draw, box, st, font_hd, font_md, font_sm):
    """Tile 3：几何安全雷达（CBF 虚拟夹具圆柱靶心 + 沿轴深度进度条 + 位姿新鲜度条）。"""
    x0, y0, x1, y1 = box
    draw.rectangle([x0, y0, x1, y1], fill=(15, 23, 42), outline=(51, 65, 85), width=2)
    draw.rectangle([x0, y0, x1, y0 + 28], fill=(30, 41, 59))
    draw.text((x0 + 10, y0 + 6), "GEOMETRIC SAFETY RADAR (CBF VIRTUAL FIXTURE)",
              fill=(56, 189, 248), font=font_sm)

    cx = x0 + 128
    cy = y0 + 165
    rad = 94
    lat_tol = max(0.2, float(st.get("lateral_tol_mm") or 1.0))
    r_mm = float(st.get("r_mm") or 0.0)
    ang_deg = float(st.get("ang_deg") or 0.0)
    for frac, col in ((1.0, (239, 68, 68)), (0.67, (245, 158, 11)), (0.33, (16, 185, 129))):
        rr = int(rad * frac)
        draw.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=col, width=2 if frac == 1.0 else 1)
    draw.line([(cx - rad, cy), (cx + rad, cy)], fill=(51, 65, 85), width=1)
    draw.line([(cx, cy - rad), (cx, cy + rad)], fill=(51, 65, 85), width=1)

    norm_r = min(1.0, r_mm / (1.5 * lat_tol))
    dx = int(norm_r * rad * math.cos(math.radians(min(89.0, ang_deg * 20.0))))
    dy = int(norm_r * rad * math.sin(math.radians(min(89.0, ang_deg * 20.0))))
    dot_col = (16, 185, 129) if r_mm <= lat_tol else (239, 68, 68)
    draw.ellipse([cx + dx - 6, cy - dy - 6, cx + dx + 6, cy - dy + 6],
                 fill=dot_col, outline=(248, 250, 252), width=2)
    draw.text((x0 + 16, y1 - 54),
              "r=%.2f / %.2f mm  |  ang=%.2f deg" % (r_mm, lat_tol, ang_deg),
              fill=(226, 232, 240), font=font_sm)
    draw.text((x0 + 16, y1 - 30),
              "h_CBF = R^2 - r^2 = %+.3f mm^2" % (lat_tol * lat_tol - r_mm * r_mm),
              fill=(52, 211, 153) if r_mm <= lat_tol else (248, 113, 113), font=font_sm)

    bx = x0 + 258
    by0, by1 = y0 + 52, y1 - 68
    s_mm = float(st.get("s_mm") or -60.0)
    plan_mm = max(10.0, float(st.get("plan_mm") or 77.6))
    draw.text((bx - 6, y0 + 32), "DEPTH s_mm", fill=(148, 163, 184), font=font_sm)
    draw.rectangle([bx, by0, bx + 28, by1], fill=(17, 24, 39), outline=(71, 85, 105), width=2)
    s_min, s_max = -150.0, plan_mm + 10.0

    def s_to_y(val):
        f = max(0.0, min(1.0, (val - s_min) / max(1.0, s_max - s_min)))
        return int(by0 + f * (by1 - by0))

    y_zero = s_to_y(0.0)
    y_plan = s_to_y(plan_mm)
    y_cur = s_to_y(s_mm)
    draw.rectangle([bx + 2, y_zero, bx + 26, y_plan], fill=(30, 58, 138))
    draw.line([(bx - 6, y_zero), (bx + 34, y_zero)], fill=(250, 204, 21), width=2)
    draw.line([(bx - 6, y_plan), (bx + 34, y_plan)], fill=(239, 68, 68), width=2)
    draw.polygon([(bx - 8, y_cur - 5), (bx - 8, y_cur + 5), (bx, y_cur)], fill=(34, 211, 238))
    draw.text((bx + 38, y_zero - 7), "ENTRY 0", fill=(250, 204, 21), font=font_sm)
    draw.text((bx + 38, y_plan - 7), "END %.0f" % plan_mm, fill=(248, 113, 113), font=font_sm)
    draw.text((bx + 38, max(by0, min(by1 - 14, y_cur - 7))),
              "NOW %.1f" % s_mm, fill=(34, 211, 238), font=font_md)


def _draw_budget_panel(draw, box, budget_rec, font_sm):
    """底部左面板：6 项误差预算分解条形图 + SVD 共面构型告警。"""
    x0, y0, x1, y1 = box
    draw.rectangle([x0, y0, x1, y1], fill=(15, 23, 42), outline=(51, 65, 85), width=2)
    draw.rectangle([x0, y0, x1, y0 + 26], fill=(30, 41, 59))
    rss = (budget_rec or {}).get("rss_total_mm")
    dom = (budget_rec or {}).get("dominant_term") or "-"
    hdr = "6-TERM ERROR BUDGET  |  RSS=%s mm  (dom:%s)" % (
        "-" if rss is None else "%.2f" % float(rss), dom.replace("eps_", "").replace("_mm", ""))
    draw.text((x0 + 10, y0 + 5), hdr, fill=(56, 189, 248), font=font_sm)

    terms = (budget_rec or {}).get("terms") or {}
    items = [
        ("calib", terms.get("eps_calib_mm", 0.0), (148, 163, 184)),
        ("marker", terms.get("eps_marker_mm", 0.0), (56, 189, 248)),
        ("triang", terms.get("eps_triang_mm", 0.0), (99, 102, 241)),
        ("pnp", terms.get("eps_pnp_mm", 0.0), (245, 158, 11)),
        ("sync", terms.get("eps_sync_mm", 0.0), (236, 72, 153)),
        ("exec", terms.get("eps_exec_mm", 0.0), (16, 185, 129)),
    ]
    bar_x0 = x0 + 78
    bar_w = max(40, (x1 - bar_x0) - 76)
    max_v = max([1.5] + [float(v or 0.0) for _, v, _ in items])
    for idx, (label, val, col) in enumerate(items):
        yy = y0 + 34 + idx * 28
        v = float(val or 0.0)
        bw = int(min(1.0, v / max_v) * bar_w)
        draw.text((x0 + 12, yy + 2), label, fill=(203, 213, 225), font=font_sm)
        draw.rectangle([bar_x0, yy + 3, bar_x0 + bar_w, yy + 17], fill=(30, 41, 59))
        if bw > 0:
            draw.rectangle([bar_x0, yy + 3, bar_x0 + bw, yy + 17], fill=col)
        draw.text((bar_x0 + bar_w + 8, yy + 2), "%.2f" % v, fill=(226, 232, 240), font=font_sm)

    svd = (budget_rec or {}).get("svd") or {}
    if svd:
        pr = svd.get("planarity_ratio")
        cr = bool(svd.get("coplanar_risk", False))
        stxt = "SVD planarity=%s  coplanar_risk=%s" % (
            "-" if pr is None else "%.3f" % float(pr), cr)
        draw.text((x0 + 12, y1 - 24), stxt,
                  fill=(248, 113, 113) if cr else (52, 211, 153), font=font_sm)


def _draw_status_panel(draw, box, st, font_sm):
    """底部右面板：认知路由、安全护栏、自愈引擎与流式会话统计。"""
    x0, y0, x1, y1 = box
    draw.rectangle([x0, y0, x1, y1], fill=(15, 23, 42), outline=(51, 65, 85), width=2)
    draw.rectangle([x0, y0, x1, y0 + 26], fill=(30, 41, 59))
    draw.text((x0 + 10, y0 + 5), "COGNITIVE ROUTER / SHIELD / RECOVERY",
              fill=(56, 189, 248), font=font_sm)
    rows = [
        ("Thinking Policy", "%s (now: %s)" % (st.get("thinking_policy") or "adaptive",
                                              st.get("thinking_now") or "disabled")),
        ("Fast / Slow", "%s / %s" % (st.get("fast_calls", 0), st.get("slow_calls", 0))),
        ("SafetyShield", "chk=%s blk=%s clamp=%s claim=%s" % (
            st.get("shield_checked", 0), st.get("shield_blocked", 0),
            st.get("shield_clamped", 0), st.get("claims_intercepted", 0))),
        ("Recovery (SRT-H)", "state=%s  trig=%s  esc=%s" % (
            st.get("recovery_active") or "IDLE",
            st.get("recovery_triggers", 0), st.get("recovery_escalations", 0))),
        ("Reg / Proof", "reg_v=%s  entry_proof=%s" % (
            st.get("reg_version", 0), bool(st.get("entry_proof_ok", False)))),
        ("Governance", "FMEA=%s  Deleg=%s (step=%.2f)  Andon=%s" % (
            st.get("fmea_band") or "GREEN", st.get("delegation_level") or "L4",
            float(st.get("step_scale") or 1.0), st.get("open_andon_n", 0))),
        ("Note", str(st.get("last_note") or "NOMINAL")[:46]),
    ]
    for idx, (k, v) in enumerate(rows):
        yy = y0 + 34 + idx * 27
        draw.text((x0 + 12, yy), k + ":", fill=(148, 163, 184), font=font_sm)
        draw.text((x0 + 148, yy), str(v)[:34], fill=(241, 245, 249), font=font_sm)


def _draw_sparkline_panel(draw, box, stream_series, st, font_sm, font_xs):
    """右侧中面板：Skydive 风格连续时序流示波器（r_mm / rss_total_mm / pose_age_s）。"""
    x0, y0, x1, y1 = box
    draw.rectangle([x0, y0, x1, y1], fill=(13, 19, 34), outline=(51, 65, 85), width=2)
    draw.rectangle([x0, y0, x1, y0 + 26], fill=(30, 41, 59))
    draw.text((x0 + 10, y0 + 5), "LIVE TEMPORAL STREAM (LAST 16 FRAMES)",
              fill=(56, 189, 248), font=font_sm)

    series = stream_series or {}
    lat_tol = float(st.get("lateral_tol_mm") or 1.5)
    max_age = float(st.get("max_pose_age_s") or 1.6)
    plots = [
        ("Lateral r_mm", series.get("r_mm") or [], lat_tol, max(lat_tol * 1.35, 2.0), (52, 211, 153)),
        ("Error Budget RSS (mm)", series.get("rss_total_mm") or [], 2.65, 4.0, (56, 189, 248)),
        ("Pose Age (s)", series.get("pose_age_s") or [], max_age * 0.80, max(max_age * 1.2, 2.0), (250, 204, 21)),
    ]
    ph = (y1 - y0 - 40) // 3
    for idx, (label, vals, warn_lim, ymax, col) in enumerate(plots):
        py0 = y0 + 34 + idx * ph
        py1 = py0 + ph - 10
        px0, px1 = x0 + 12, x1 - 12
        draw.rectangle([px0, py0 + 16, px1, py1], fill=(17, 24, 39), outline=(51, 65, 85), width=1)
        clean = [float(v) for v in vals if v is not None]
        last_s = ("%.2f" % clean[-1]) if clean else "-"
        draw.text((px0, py0), "%s  [now=%s | warn=%.2f]" % (label, last_s, warn_lim),
                  fill=(203, 213, 225), font=font_xs)
        # 警戒线
        wy = int(py1 - min(1.0, warn_lim / max(1e-6, ymax)) * (py1 - (py0 + 18)))
        draw.line([(px0 + 2, wy), (px1 - 2, wy)], fill=(239, 68, 68), width=1)
        if len(clean) >= 2:
            n = len(clean)
            pts = []
            for i, v in enumerate(clean):
                xx = px0 + 4 + int((px1 - px0 - 8) * (i / float(max(1, n - 1))))
                yy = int(py1 - 2 - min(1.0, max(0.0, v / max(1e-6, ymax))) * (py1 - py0 - 22))
                pts.append((xx, yy))
            draw.line(pts, fill=col, width=2)
            draw.ellipse([pts[-1][0] - 3, pts[-1][1] - 3, pts[-1][0] + 3, pts[-1][1] + 3], fill=(248, 250, 252))


def _draw_stream_log_panel(draw, box, stream_series, st, font_sm, font_xs):
    """右侧下面板：关键帧差分流日志与视觉冗余跳过统计。"""
    x0, y0, x1, y1 = box
    draw.rectangle([x0, y0, x1, y1], fill=(11, 17, 30), outline=(51, 65, 85), width=2)
    draw.rectangle([x0, y0, x1, y0 + 26], fill=(30, 41, 59))
    stats = (stream_series or {}).get("stats") or {}
    hdr = "KEYFRAME DELTA STREAM  (kf=%s/%s skip=%.0f%%)" % (
        stats.get("keyframes_emitted", 0), stats.get("frames_ingested", 0),
        100.0 * float(stats.get("visual_skip_ratio") or 0.0),
    )
    draw.text((x0 + 10, y0 + 5), hdr, fill=(56, 189, 248), font=font_sm)

    kfs = (stream_series or {}).get("keyframes") or []
    yy = y0 + 36
    if not kfs:
        draw.text((x0 + 12, yy), "Waiting for continuous sensor stream...", fill=(100, 116, 139), font=font_sm)
    else:
        for kf in reversed(kfs[-7:]):
            reasons = ",".join(kf.get("kf_reasons") or ["KF"])[:28]
            line1 = "#%03d t=%.1fs  ds=%+.1f dr=%+.2f  L1=%.1f" % (
                int(kf.get("seq", 0)), float(kf.get("t", 0.0)),
                float(kf.get("ds_mm", 0.0)), float(kf.get("dr_mm", 0.0)),
                float(kf.get("visual_l1", 0.0)),
            )
            line2 = "     %s | %s" % (kf.get("phase") or "-", reasons)
            draw.rectangle([x0 + 10, yy - 2, x1 - 10, yy + 36], fill=(19, 28, 46), outline=(38, 52, 74), width=1)
            draw.text((x0 + 16, yy + 1), line1, fill=(226, 232, 240), font=font_xs)
            draw.text((x0 + 16, yy + 17), line2, fill=(56, 189, 248), font=font_xs)
            yy += 44
            if yy + 38 > y1 - 6:
                break


def compose_cockpit(cam_images, state=None, ar_overlays=None, budget_rec=None,
                    ar_overlay=True, cams=("fixed_a", "fixed_b", "fixed_c"),
                    stream_series=None):
    """合成标准 1280×960 H4 时空流式手术驾驶舱 RGB 图像，返回 (rgb_ndarray, layout_dict)。"""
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
    title = ("H4.8 STREAMING SURGICAL COCKPIT  |  PHASE: %s (%s)  |  t=%.2fs"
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
        draw.rectangle([x0, y0, x1, y1], outline=(51, 65, 85), width=2)
        draw.rectangle([x0 + 4, y0 + 4, x0 + 206, y0 + 24], fill=(15, 23, 42))
        ar_flag = "AR+TRAIL" if ar_overlay else "RAW"
        draw.text((x0 + 10, y0 + 7),
                  "[CAM %d] %s  [%s]" % (idx + 1, cam, ar_flag),
                  fill=(56, 189, 248), font=font_xs)

    # ── Tile 3 & 底部两块分析面板 ──
    _draw_radar_tile(draw, layout["radar_bbox_px"], st, font_hd, font_md, font_sm)
    _draw_budget_panel(draw, layout["budget_bbox_px"], budget_rec, font_sm)
    _draw_status_panel(draw, layout["status_bbox_px"], st, font_sm)

    # ── 右上：实时遥测卡片 (896..1280, 48..240) ──
    tx0, ty0, tx1, ty1 = layout["telemetry_bbox_px"]
    draw.rectangle([tx0, ty0, tx1, ty1], fill=(15, 23, 42), outline=(51, 65, 85), width=2)
    draw.rectangle([tx0, ty0, tx1, ty0 + 26], fill=(30, 41, 59))
    draw.text((tx0 + 12, ty0 + 5), "LIVE TELEMETRY & RISK POSTURE",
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
        ("FMEA",     "%s (RPN=%s)" % (st.get("fmea_band") or "GREEN", st.get("fmea_rpn", 0)),
         "Deleg",    "%s (%.2fx)" % (st.get("delegation_level") or "L4", float(st.get("step_scale") or 1.0))),
    ]
    for r_idx, (k1, v1, k2, v2) in enumerate(metrics_rows):
        yy = ty0 + 34 + r_idx * 30
        draw.text((tx0 + 14, yy), k1 + ":", fill=(148, 163, 184), font=font_sm)
        draw.text((tx0 + 82, yy), v1, fill=(248, 250, 252), font=font_md)
        draw.text((tx0 + 206, yy), k2 + ":", fill=(148, 163, 184), font=font_sm)
        draw.text((tx0 + 276, yy), v2, fill=(248, 250, 252), font=font_md)

    # ── 右中：实时时序流示波器 & 右下：关键帧差分流日志 ──
    _draw_sparkline_panel(draw, layout["sparkline_bbox_px"], stream_series, st, font_sm, font_xs)
    _draw_stream_log_panel(draw, layout["stream_log_bbox_px"], stream_series, st, font_sm, font_xs)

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
                           batch_ids=None, extra_context=None, stream_series=None):
    """构造单张 1280×960 时空流式驾驶舱多模态请求体，返回 (body, assets, layout)。"""
    from h4_vision_client import (
        _UNSET as _VCLIENT_UNSET,
        resolve_max_tokens as _res_vmax_tokens,
        resolve_model as _res_vmodel,
    )
    rgb, layout = compose_cockpit(
        cam_images, state=state, ar_overlays=ar_overlays,
        budget_rec=budget_rec, ar_overlay=ar_overlay, cams=cams,
        stream_series=stream_series,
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
    user_obj = {
        "cockpit_mode": "hybrid_vision",
        "canvas": [CANVAS_W, CANVAS_H],
        "ar_overlay": bool(ar_overlay),
        "phase": (state or {}).get("phase"),
        "zone": (state or {}).get("zone"),
        "allowed_actions": list((state or {}).get("allowed_actions") or ()),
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
            {"role": "system", "content": COCKPIT_VISION_SYSTEM},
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
