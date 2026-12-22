# -*- coding: utf-8 -*-
"""H4.8 Skydive 风格连续流式输入、关键帧门控与前缀缓存会话引擎（零外部新依赖）。

为什么引入而不是“为了堆加而堆加”：
1. **打破“停-拍-等-动”冷启动快照瓶颈**：
   - 传统方案每轮把全部静态背景+孤立单帧重发给 LLM，既丢弃帧间速度/漂移趋势，又浪费大量输入带宽。
   - `SurgicalStreamBuffer` 在每个控制 tick 持续入流多路相机帧与双骨状态：
     * 极速计算 `64×48` 视觉帧间 L1 差分 + 物理位移增量，执行**视觉关键帧门控**（静止/无实质变化期跳过冗余图像编码，压低视觉上传量）；
     * 输出紧凑时序流窗口（`stream_window`：速度、横偏/误差斜率、腿移/屈膝动态）与 8 帧针尖 3D 轨迹残影供单图驾驶舱融合时空信息。
2. **常驻流式会话与前缀缓存复用（`StreamSessionManager`）**：
   - 锁死稳定系统提示与病例前缀（最大化 DeepSeek Automatic Prefix Caching 命中率），后续轮次仅追加
     **相对上一轮变化的紧凑 `StreamDeltaPacket`**，显著降低增量输入字节与首字延迟（TTFT）。
   - 严格遵循 DeepSeek 多轮协议：历史 assistant 消息不回传过时 `reasoning_content`，窗口超限时自动折叠锚点。
3. **硬件/安灯毫秒级中途抢占（Mid-Stream Barge-In Preemption）**：
   - 配合 `h3_llm_client.send_body_stream()` 的 `abort_check()` 回调，在 LLM 推理流传输中途若底层高频监测捕获
     患者腿移、屈膝、配准换版（`reg_version` 递增）、停机锁或阻塞物理安灯，立即掐断过时 SSE 流并用最新流状态重发，
     从根源消除等待 10~180 秒后收到过期废决策的 `STALE_EPOCH` 浪费。
"""
import copy
import hashlib
import json
from collections import deque

import numpy as np


def _downsample_luma(img, size=(64, 48)):
    """将任意 RGB/灰度图像极速下采样为 (48, 64) float32 亮度缩略图（<0.5ms，零 PIL 依赖）。"""
    arr = np.asarray(img)
    if arr.ndim == 3 and arr.shape[2] >= 3:
        # 快速整数加权转灰度，再用步长切片下采样
        h, w = arr.shape[0], arr.shape[1]
        sy = max(1, h // size[1])
        sx = max(1, w // size[0])
        sub = arr[::sy, ::sx, :3].astype(np.float32)
        gray = 0.299 * sub[:, :, 0] + 0.587 * sub[:, :, 1] + 0.114 * sub[:, :, 2]
        return gray[:size[1], :size[0]]
    h, w = arr.shape[0], arr.shape[1]
    sy = max(1, h // size[1])
    sx = max(1, w // size[0])
    return arr[::sy, ::sx].astype(np.float32)[:size[1], :size[0]]


def _visual_l1_diff(thumbs_a, thumbs_b):
    """计算两组多路相机缩略图之间的最大通道平均 L1 像素差分（[0..255]）。"""
    if not thumbs_a or not thumbs_b:
        return 255.0
    diffs = []
    for cam, ta in thumbs_a.items():
        tb = thumbs_b.get(cam)
        if tb is None or ta.shape != tb.shape:
            diffs.append(255.0)
        else:
            diffs.append(float(np.mean(np.abs(ta - tb))))
    return max(diffs) if diffs else 255.0


class SurgicalStreamBuffer(object):
    """连续多模态状态/视频流环形缓冲区 + 视觉关键帧门控 + 时空轨迹残影。"""

    def __init__(self, maxlen=16, keyframe_l1_thresh=1.8, max_keyframe_gap_s=12.0,
                 ds_keyframe_mm=4.0, dr_keyframe_mm=0.25, leg_keyframe_mm=1.5,
                 knee_keyframe_deg=0.5, trail_len=8):
        self.maxlen = max(4, int(maxlen))
        self.keyframe_l1_thresh = float(keyframe_l1_thresh)
        self.max_keyframe_gap_s = float(max_keyframe_gap_s)
        self.ds_keyframe_mm = float(ds_keyframe_mm)
        self.dr_keyframe_mm = float(dr_keyframe_mm)
        self.leg_keyframe_mm = float(leg_keyframe_mm)
        self.knee_keyframe_deg = float(knee_keyframe_deg)
        self.trail_len = max(2, int(trail_len))

        self.ring = deque(maxlen=self.maxlen)
        self.keyframes = deque(maxlen=self.maxlen)
        self.tip_world_trail = deque(maxlen=self.trail_len)

        self._last_kf_thumbs = None
        self._last_kf_t = None
        self._last_kf_state = None

        self.frames_ingested = 0
        self.keyframes_emitted = 0
        self.visual_frames_skipped = 0
        self.last_visual_l1 = 0.0

    def ingest(self, now, cam_images=None, state=None, tip_world=None,
               force_keyframe=False, reason_hint=""):
        """每个控制/采集 tick 推入最新帧与物理状态，返回紧凑帧流记录与关键帧判定。"""
        t = float(now or 0.0)
        st = dict(state or {})
        self.frames_ingested += 1

        if tip_world is not None:
            try:
                p = np.asarray(tip_world, float).reshape(3)
                if np.all(np.isfinite(p)):
                    self.tip_world_trail.append([round(float(v), 5) for v in p])
            except Exception:
                pass

        # 1) 相对上一帧的物理增量与速度
        prev = self.ring[-1] if self.ring else None
        dt = max(1e-3, t - float(prev["t"])) if prev is not None else 0.0

        def _f(val):
            try:
                return None if val is None else float(val)
            except (TypeError, ValueError):
                return None

        s_mm = _f(st.get("s_mm"))
        r_mm = _f(st.get("r_mm"))
        rss_mm = _f(st.get("rss_total_mm"))
        pose_age_s = _f(st.get("pose_age_s"))
        leg_mm = _f(st.get("leg_shift_mm")) or 0.0
        knee_deg = _f(st.get("knee_flex_deg")) or 0.0
        phase = str(st.get("phase") or "")
        tunnel = str(st.get("tunnel_id") or "")

        ds_mm = (s_mm - prev["s_mm"]) if (prev and s_mm is not None and prev.get("s_mm") is not None) else 0.0
        dr_mm = (r_mm - prev["r_mm"]) if (prev and r_mm is not None and prev.get("r_mm") is not None) else 0.0
        d_leg = (leg_mm - prev["leg_shift_mm"]) if prev else 0.0
        d_knee = (knee_deg - prev["knee_flex_deg"]) if prev else 0.0

        # 2) 视觉帧差分与关键帧门控
        thumbs = None
        if isinstance(cam_images, dict) and cam_images:
            thumbs = {}
            for cam, im in cam_images.items():
                if im is not None:
                    try:
                        thumbs[str(cam)] = _downsample_luma(im)
                    except Exception:
                        pass

        kf_reasons = []
        vis_l1 = 0.0
        if self._last_kf_t is None:
            kf_reasons.append("INIT_STREAM")
            vis_l1 = 255.0 if thumbs else 0.0
        else:
            if force_keyframe:
                kf_reasons.append(reason_hint or "FORCED_EVENT")
            if (t - self._last_kf_t) >= self.max_keyframe_gap_s:
                kf_reasons.append("HEARTBEAT(%.1fs)" % (t - self._last_kf_t))
            if self._last_kf_state is not None:
                lks = self._last_kf_state
                if phase and phase != lks.get("phase"):
                    kf_reasons.append("PHASE_CHANGE(%s->%s)" % (lks.get("phase"), phase))
                if tunnel and tunnel != lks.get("tunnel_id"):
                    kf_reasons.append("TUNNEL_CHANGE(%s->%s)" % (lks.get("tunnel_id"), tunnel))
                if s_mm is not None and lks.get("s_mm") is not None and abs(s_mm - lks["s_mm"]) >= self.ds_keyframe_mm:
                    kf_reasons.append("MOTION_S(%.1fmm)" % (s_mm - lks["s_mm"]))
                if r_mm is not None and lks.get("r_mm") is not None and abs(r_mm - lks["r_mm"]) >= self.dr_keyframe_mm:
                    kf_reasons.append("DRIFT_R(%.2fmm)" % (r_mm - lks["r_mm"]))
                if abs(leg_mm - float(lks.get("leg_shift_mm") or 0.0)) >= self.leg_keyframe_mm:
                    kf_reasons.append("LEG_SHIFT(%.1fmm)" % leg_mm)
                if abs(knee_deg - float(lks.get("knee_flex_deg") or 0.0)) >= self.knee_keyframe_deg:
                    kf_reasons.append("KNEE_FLEX(%.1fdeg)" % knee_deg)
            if thumbs:
                vis_l1 = _visual_l1_diff(thumbs, self._last_kf_thumbs)
                if vis_l1 >= self.keyframe_l1_thresh:
                    kf_reasons.append("VISUAL_L1(%.2f)" % vis_l1)

        self.last_visual_l1 = round(float(vis_l1), 3)
        is_kf = bool(kf_reasons)
        if is_kf:
            self.keyframes_emitted += 1
            if thumbs:
                self._last_kf_thumbs = thumbs
            self._last_kf_t = t
            self._last_kf_state = {
                "phase": phase, "tunnel_id": tunnel,
                "s_mm": s_mm, "r_mm": r_mm,
                "leg_shift_mm": leg_mm, "knee_flex_deg": knee_deg,
            }
        elif thumbs:
            self.visual_frames_skipped += 1

        rec = {
            "seq": self.frames_ingested,
            "t": round(t, 3),
            "dt_s": round(dt, 3),
            "phase": phase,
            "tunnel_id": tunnel,
            "s_mm": None if s_mm is None else round(s_mm, 2),
            "r_mm": None if r_mm is None else round(r_mm, 3),
            "rss_total_mm": None if rss_mm is None else round(rss_mm, 3),
            "pose_age_s": None if pose_age_s is None else round(pose_age_s, 3),
            "leg_shift_mm": round(leg_mm, 2),
            "knee_flex_deg": round(knee_deg, 2),
            "ds_mm": round(ds_mm, 2),
            "dr_mm": round(dr_mm, 3),
            "d_leg_mm": round(d_leg, 2),
            "d_knee_deg": round(d_knee, 2),
            "visual_l1": self.last_visual_l1,
            "keyframe": is_kf,
            "kf_reasons": kf_reasons[:3],
        }
        self.ring.append(rec)
        if is_kf:
            self.keyframes.append(rec)
        return rec

    def should_send_visual_frame(self, now=None, force=False):
        """供低频视觉督导查询：当前是否有尚未消费的新关键帧（静止期跳过冗余图片上传）。"""
        if force or not self.ring:
            return True
        if self.ring[-1].get("keyframe"):
            return True
        if now is not None and self._last_kf_t is not None:
            if (float(now) - self._last_kf_t) >= self.max_keyframe_gap_s:
                return True
        return False

    def _slope(self, key):
        pts = [(r["t"], r[key]) for r in self.ring if r.get(key) is not None]
        if len(pts) < 2:
            return 0.0
        dt = pts[-1][0] - pts[0][0]
        if dt <= 1e-3:
            return 0.0
        return round((pts[-1][1] - pts[0][1]) / dt, 4)

    def stream_window_view(self, max_points=6):
        """生成注入总控快照与流式驾驶舱的紧凑连续时序流窗口。"""
        pts = list(self.ring)[-int(max_points):]
        compact = [
            {
                "seq": r["seq"],
                "t": r["t"],
                "s": r["s_mm"],
                "r": r["r_mm"],
                "rss": r["rss_total_mm"],
                "ds": r["ds_mm"],
                "dr": r["dr_mm"],
                "kf": r["keyframe"],
            }
            for r in pts
        ]
        tot_vis = self.keyframes_emitted + self.visual_frames_skipped
        skip_ratio = round(self.visual_frames_skipped / float(tot_vis), 4) if tot_vis > 0 else 0.0
        return {
            "frames_ingested": self.frames_ingested,
            "keyframes_emitted": self.keyframes_emitted,
            "visual_skip_ratio": skip_ratio,
            "last_visual_l1": self.last_visual_l1,
            "trend": {
                "s_vel_mm_s": self._slope("s_mm"),
                "r_slope_mm_s": self._slope("r_mm"),
                "rss_slope_mm_s": self._slope("rss_total_mm"),
                "leg_shift_mm": pts[-1]["leg_shift_mm"] if pts else 0.0,
                "knee_flex_deg": pts[-1]["knee_flex_deg"] if pts else 0.0,
            },
            "recent": compact,
        }

    def cockpit_series(self):
        """供 1280×960 流式驾驶舱右侧示波器与关键帧流面板渲染。"""
        items = list(self.ring)
        return {
            "t": [r["t"] for r in items],
            "r_mm": [r["r_mm"] for r in items],
            "rss_total_mm": [r["rss_total_mm"] for r in items],
            "pose_age_s": [r["pose_age_s"] for r in items],
            "keyframes": list(self.keyframes)[-6:],
            "tip_world_trail": list(self.tip_world_trail),
            "stats": self.stats(),
        }

    def stats(self):
        tot_vis = self.keyframes_emitted + self.visual_frames_skipped
        skip_ratio = round(self.visual_frames_skipped / float(tot_vis), 4) if tot_vis > 0 else 0.0
        return {
            "frames_ingested": self.frames_ingested,
            "keyframes_emitted": self.keyframes_emitted,
            "visual_frames_skipped": self.visual_frames_skipped,
            "visual_skip_ratio": skip_ratio,
            "last_visual_l1": self.last_visual_l1,
            "trail_len": len(self.tip_world_trail),
        }


def _dict_delta(prev_d, cur_d, depth=0, max_depth=2):
    """递归浅层差分（最多 2 层），仅发送真正变化的子字段。"""
    if depth >= max_depth or not isinstance(prev_d, dict) or not isinstance(cur_d, dict):
        return cur_d
    out = {}
    for k, v in cur_d.items():
        if k not in prev_d:
            out[k] = v
        elif prev_d[k] != v:
            if isinstance(prev_d[k], dict) and isinstance(v, dict):
                sub = _dict_delta(prev_d[k], v, depth + 1, max_depth)
                if sub:
                    out[k] = sub
            else:
                out[k] = v
    return out


def compute_snapshot_delta(prev_snap, cur_snap):
    """计算两轮决策快照之间的结构化差分包（嵌套字典增量 + batches 按 batch_id 增量追加）。"""
    if not isinstance(prev_snap, dict) or not prev_snap:
        return {"delta_mode": "full_anchor", "snapshot": cur_snap}

    # 始终保留的小体量必选锚点（防止模型在长流中忘记当前节点与可引用证据）
    always_keep = ("t_s", "flow", "requested_batch_ids", "stream_window")
    changed = {}
    removed = []
    for k, v in cur_snap.items():
        if k in always_keep:
            changed[k] = v
        elif k == "batches" and isinstance(v, list) and isinstance(prev_snap.get("batches"), list):
            prev_ids = {b.get("batch_id") for b in prev_snap["batches"] if isinstance(b, dict)}
            new_b = [b for b in v if not (isinstance(b, dict) and b.get("batch_id") in prev_ids)]
            if new_b:
                changed["batches_added"] = new_b
        elif k not in prev_snap:
            changed[k] = v
        elif prev_snap[k] != v:
            if isinstance(prev_snap[k], dict) and isinstance(v, dict):
                sub = _dict_delta(prev_snap[k], v, depth=0, max_depth=2)
                if sub:
                    changed[k] = sub
            else:
                changed[k] = v
    for k in prev_snap:
        if k not in cur_snap:
            removed.append(k)
    pkt = {
        "delta_mode": "stream_delta",
        "changed": changed,
    }
    if removed:
        pkt["removed"] = removed
    return pkt


class StreamSessionManager(object):
    """常驻前缀缓存流会话管理器（仿 Skydive 常驻上下文 + DeepSeek Prefix KV Cache 复用）。

    核心原理：
    - 锁定不变的 `system` 与首轮全量锚点快照，使 DeepSeek 服务端 100% 命中 Prefix KV Cache；
    - 后续轮次仅在对话尾部追加紧凑的 `StreamDeltaPacket`（只含变化字段 + 时序流窗口）；
    - assistant 历史只保存精简动作 JSON（自动剥离 `reasoning_content`，符合 DeepSeek 多轮协议）；
    - 当轮次超过 `max_turns` 或 `system` 变化时自动安全滚动重置锚点。
    """

    def __init__(self, max_turns=8):
        self.max_turns = max(2, int(max_turns))
        self.system_prompt = None
        self.messages = []          # 不含 system 的 [user, assistant, user, ...] 滚动历史
        self.last_snap = None
        self.turns_in_window = 0

        self.total_turns = 0
        self.delta_turns = 0
        self.window_resets = 0
        self.cold_start_bytes_equiv = 0
        self.stream_new_bytes_actual = 0
        self.prefix_cached_bytes_est = 0

    def reset(self):
        self.system_prompt = None
        self.messages = []
        self.last_snap = None
        self.turns_in_window = 0

    def build_messages(self, system, snap):
        """构造用于本轮流式请求的完整 messages（稳定前缀 + 本轮增量 delta）。

        返回 (messages_list, info_dict)。不修改已提交的历史，直到 `commit_turn()` 被调用。
        """
        full_json = json.dumps(snap, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        full_bytes = len(full_json.encode("utf-8"))
        self.cold_start_bytes_equiv += full_bytes

        need_reset = (
            self.system_prompt is None
            or self.system_prompt != system
            or self.turns_in_window >= self.max_turns
            or self.last_snap is None
        )
        if need_reset:
            if self.total_turns > 0:
                self.window_resets += 1
            base_msgs = [{"role": "system", "content": system}]
            user_content = full_json
            mode = "full_anchor"
            prefix_bytes = 0
            new_bytes = len(user_content.encode("utf-8"))
            delta_obj = None
        else:
            delta_obj = compute_snapshot_delta(self.last_snap, snap)
            user_content = json.dumps(delta_obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            # 保护：如果差分包反而不比全量小，仍可发送差分但标记真实字节
            base_msgs = [{"role": "system", "content": system}] + copy.deepcopy(self.messages)
            prefix_bytes = sum(len(str(m.get("content") or "").encode("utf-8")) for m in base_msgs)
            new_bytes = len(user_content.encode("utf-8"))
            mode = "stream_delta"

        msgs = base_msgs + [{"role": "user", "content": user_content}]
        self.stream_new_bytes_actual += new_bytes
        self.prefix_cached_bytes_est += prefix_bytes
        self.total_turns += 1
        if mode == "stream_delta":
            self.delta_turns += 1

        prefix_sha = hashlib.sha256(
            json.dumps(base_msgs, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()[:12]
        info = {
            "mode": mode,
            "need_reset": need_reset,
            "turn_in_window": 0 if need_reset else self.turns_in_window,
            "full_bytes": full_bytes,
            "new_bytes": new_bytes,
            "prefix_bytes": prefix_bytes,
            "prefix_sha12": prefix_sha,
            "delta_saving_pct": round((1.0 - new_bytes / float(max(1, full_bytes))) * 100.0, 2),
            "user_content": user_content,
            "delta_obj": delta_obj,
        }
        return msgs, info

    def commit_turn(self, system, snap, user_content, reply):
        """本轮决策成功后提交进常驻前缀历史（自动剥离 reasoning_content 与私有字段）。"""
        if self.system_prompt != system or self.turns_in_window >= self.max_turns:
            self.system_prompt = system
            self.messages = []
            self.turns_in_window = 0
        # 仅保留紧凑结构化决策结论，避免思考链与冗余字段撑爆后续前缀
        compact_rep = {}
        if isinstance(reply, dict):
            for k in ("action", "plan_id", "delegation", "step_scale",
                      "challenge_response", "evidence_ids", "reason"):
                if k in reply and reply[k] is not None:
                    compact_rep[k] = reply[k]
        asst_txt = json.dumps(compact_rep, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        self.messages.append({"role": "user", "content": user_content})
        self.messages.append({"role": "assistant", "content": asst_txt})
        self.last_snap = copy.deepcopy(snap)
        self.turns_in_window += 1

    def stats(self):
        tot_cold = max(1, self.cold_start_bytes_equiv)
        new_ratio = round(self.stream_new_bytes_actual / float(tot_cold), 4)
        tot_sent = self.prefix_cached_bytes_est + self.stream_new_bytes_actual
        cache_ratio = round(self.prefix_cached_bytes_est / float(max(1, tot_sent)), 4)
        return {
            "session_turns": self.total_turns,
            "delta_turns": self.delta_turns,
            "window_resets": self.window_resets,
            "cold_start_bytes_equiv": self.cold_start_bytes_equiv,
            "stream_new_bytes_actual": self.stream_new_bytes_actual,
            "new_payload_reduction_pct": round((1.0 - new_ratio) * 100.0, 2),
            "prefix_cache_eligible_ratio": cache_ratio,
        }
