# -*- coding: utf-8 -*-
"""R5 视觉监督客户端：把**真实像素**按采集时间排好送给多模态模型。

与 h3_llm_client 同一套门控与记账约定
------------------------------------
* 默认不联网（``DSH_R5_ALLOW_API=1`` 才发）。未启用时抛 ``ClientOffline``，
  ``VisionSupervisor.tick`` 已有的 except 会把它记成 ``VISION_BACKEND_UNAVAILABLE``，
  级别回落 UNKNOWN —— 不会把"没看图"伪装成 NORMAL。
* 图片只在 `build_request` 里编码一次，返回的 assets 交给 ``Trace.put_asset``
  落 ``assets/sha256/``；payload 里只放 sha 与文件名，不塞 base64，
  否则 snapshots/ 会被图片撑爆，审计时也没法逐张核对。
* 图序固定：picks 顺序 → cams 元组顺序。同一次请求重放两次，字节应完全一致。
"""
import base64
import hashlib
import io
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ENV_ALLOW = "DSH_R5_ALLOW_API"
# 视觉与文本共用 deepseek-flash（端点实测它接受图像输入）。
# 原先写的 deepseek-vl2 在该端点不存在，会直接 HTTP 400。
DEFAULT_MODEL = os.environ.get("DEEPSEEK_VISION_MODEL", "deepseek-flash")
DEFAULT_MAX_TOKENS = None  # 省略该字段：避免推理用完较小上限而不输出正文
LEVELS = ("NORMAL", "WARN", "STOP_REQUEST", "UNKNOWN")
SCHEMA = "r5.vision-client/2"
_UNSET = object()

SYSTEM = """你是独立视觉监督。检查实际收到的各路相机原图，按采集时间比较过去几秒。
level ∈ NORMAL / WARN / STOP_REQUEST / UNKNOWN。WARN 建议复观焦点；实测运动仍在进行且关键区域
被挡住时可直接 STOP_REQUEST，不等总控。只输出 JSON：{"level":..., "evidence_ids":[...],
"findings":[...], "focus":{...}|null, "reason":"..."}。

**先看这一条再判"帧逐字节相同"**：请求体会给出 scene.motion_kind 与
scene.identical_frames_expected。当 identical_frames_expected 为 true（场景声明为静态：
骨不动、相机固定）时，不同批次像素逐字节相同是**预期**，不是故障征象——
· 不要因为"三路图哈希相同 / 疑似取流冻结"判 WARN 或 STOP_REQUEST；
· 也不要把"帧相同"写进 reason 当异常依据，否则复核方会误以为采集停了；
· 此时只按构图是否覆盖关键区、有无遮挡、器械与目标的几何关系来判断。
只有 identical_frames_expected 为 false（场景应当有运动）时，帧相同才值得报警，
此时写进 findings，code 标 DUP_STREAM。
findings 用固定 code：DUP_STREAM / OCCLUSION / FRAMING / GEOMETRY / NONE。"""


def scene_context(motion_kind=None, extra=None):
    """把"本场景该不该动"作为**本地事实**交给模型，而不是让它自己从像素里猜。

    帧是否相同是本地可测的（sha256 逐张记在 assets 里），而"相同是否正常"取决于
    场景声明。让模型去推断"这台手术此刻该不该有运动"，它只能猜；猜的结果就是
    静止场景里每轮都报"疑似冻结"（实测 api4：29 次视觉调用 8 次 WARN，
    主题集中在帧重复，烧掉 28.2 万 token，占全场 token 的 35%）。
    """
    kind = str(motion_kind or "").strip().lower()
    ctx = {"motion_kind": kind or None,
           # 只有明确声明为静态才把"帧相同"降级为预期；未知一律按"不该相同"处理。
           "identical_frames_expected": bool(kind == "static")}
    if extra:
        ctx.update(extra)
    return ctx


class ClientOffline(Exception):
    """未启用联网，不是网络错误。"""


class ClientError(Exception):
    """输入或回包不可用。"""

    def __init__(self, msg, meta=None, visible_text=None):
        super().__init__(msg)
        self.meta = meta
        self.visible_text = visible_text


def allow_network(explicit=None):
    if explicit is not None:
        return bool(explicit)
    return os.environ.get(ENV_ALLOW, "").strip() in ("1", "true", "TRUE", "yes")


def resolve_model(model=None):
    return (model or os.environ.get("DEEPSEEK_VISION_MODEL") or DEFAULT_MODEL).strip()


def png_bytes(img):
    """ndarray -> PNG bytes。PIL 优先；没有就退回 matplotlib 临时文件。"""
    import numpy as np
    arr = np.asarray(img, dtype=np.uint8)
    try:
        from PIL import Image
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="PNG")
        return buf.getvalue()
    except Exception:
        import tempfile
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fd, path = tempfile.mkstemp(suffix=".png")
        os.close(fd)
        try:
            plt.imsave(path, arr)
            with open(path, "rb") as fh:
                return fh.read()
        finally:
            try:
                os.remove(path)
            except OSError:
                pass


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def build_request(cams, picks, ctx):
    """picks -> (text, images, assets)。

    text 进 user 消息首段；images 是 data URI 列表；assets 交给归档层。
    """
    cams = tuple(cams or ())
    ctx = dict(ctx or {})
    lines = ["审阅下面 %d 组图像（按采集时间从早到晚）。" % len(picks),
             "运动进行中：%s；阶段：%s。"
             % (bool(ctx.get("motion_active")), ctx.get("phase") or "-")]
    # ★ 把"本场景该不该动"作为**本地事实**写进请求，而不是让模型从像素里猜。
    #   缺这一行时，静态场景每轮都会出现"三路图哈希相同 → 疑似取流冻结"的告警，
    #   而它反映的是"骨没动"，不是"采集坏了"（实测 api4：8/29 次 WARN，
    #   视觉 token 占全场 35%）。
    _kind = str(ctx.get("motion_kind") or "").strip().lower()
    _exp = ctx.get("identical_frames_expected")
    if _exp is None:
        _exp = bool(_kind == "static")
    if _kind:
        lines.append("场景：motion.kind=%s；本场景%s相邻批次像素逐字节相同。"
                     % (_kind,
                        "**预期**" if _exp else "**不应出现**"))
        if _exp:
            lines.append("  ⇒ 帧相同不构成异常，不要据此判 WARN/STOP，也不要写进 reason；"
                         "只按构图覆盖、遮挡、器械与目标的几何关系判断。")
        else:
            lines.append("  ⇒ 帧逐字节相同说明采集可能停滞，值得写进 findings "
                         "(code=DUP_STREAM)。")
    images, assets, seen = [], [], {}
    for idx, pick in enumerate(picks or []):
        batch = pick.get("batch") or {}
        times = pick.get("times") or {}
        bid = batch.get("batch_id")
        # 审查第 9 条：导航的有效性与标记数会直接泄漏"这批有问题"，
        # 默认不写进提示。需要做"图像+导航摘要"这一组实验时显式打开。
        if ctx.get("include_nav_summary"):
            lines.append("批次 %s（采集 %.3f s，有效=%s，标记数=%s）："
                         % (bid, float(pick.get("t") or 0.0),
                            batch.get("valid"), batch.get("n_markers")))
        else:
            lines.append("批次 %s（采集 %.3f s）：" % (bid, float(pick.get("t") or 0.0)))
        for cam in cams:
            img = (pick.get("cams") or {}).get(cam)
            if img is None:
                lines.append("  - %s：本次没有图像" % cam)
                continue
            try:
                data = png_bytes(img)
            except Exception as exc:
                lines.append("  - %s：编码失败（%s）" % (cam, type(exc).__name__))
                continue
            sha = _sha(data)
            tag = "%s/%s" % (bid, cam)
            lines.append("  - %s：%d×%d，采集 %.3f s，图 %02d"
                         % (cam, img.shape[1], img.shape[0],
                            float(times.get(cam) or 0.0), len(images) + 1))
            # 每条都进 assets：静止场景下多批图像素可能完全相同，若在此按 sha 丢弃，
            # 归档就只剩"送过 2 张"，看不出实际送的是 6 张、按什么顺序。
            # 磁盘去重交给 Trace.put_asset（同 sha 落同一路径），记录必须逐张保留。
            assets.append({"batch_id": bid, "cam": cam, "tag": tag,
                           "sha256": sha, "bytes": len(data), "png": data,
                           "dup_of": seen.get(sha),
                           "capture_wall": float(times.get(cam) or 0.0),
                           "shape": list(img.shape)})
            seen.setdefault(sha, tag)
            images.append({"type": "image_url",
                           "image_url": {"url": "data:image/png;base64,"
                                                + base64.b64encode(data).decode("ascii")}})
        if idx == 0:
            lines.append("（以上为最早一组）")
    focus = ctx.get("focus")
    if focus:
        lines.append("当前建议焦点：%s" % json.dumps(focus, ensure_ascii=False))
    return "\n".join(lines), images, assets


def resolve_max_tokens(max_tokens=_UNSET):
    if max_tokens is None:
        return None
    if max_tokens is not _UNSET:
        return int(max_tokens)
    env = (os.environ.get("DEEPSEEK_VISION_MAX_TOKENS")
           or os.environ.get("DEEPSEEK_MAX_TOKENS") or "").strip()
    if env:
        try:
            return int(env)
        except ValueError:
            pass
    return DEFAULT_MAX_TOKENS


def build_messages(cams, picks, ctx, model=None, max_tokens=_UNSET, thinking=None):
    """完整请求体 + assets。payload 里不放 base64。"""
    text, images, assets = build_request(cams, picks, ctx)
    refs = [{"tag": a["tag"], "sha256": a["sha256"], "bytes": a["bytes"],
             "capture_wall": a["capture_wall"], "shape": a["shape"],
             "dup_of": a.get("dup_of")} for a in assets]
    user = [{"type": "text", "text": text + "\n\n原图引用：" +
             json.dumps(refs, ensure_ascii=False)}] + images
    body = {"model": resolve_model(model),
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": user}],
            "temperature": 0.0,
            "response_format": {"type": "json_object"}}
    mt = resolve_max_tokens(max_tokens)
    if mt is not None and mt > 0:
        body["max_tokens"] = mt
    if isinstance(thinking, dict) and thinking.get("type") in ("enabled", "disabled"):
        body["thinking"] = {"type": thinking["type"]}
    elif thinking in ("enabled", "disabled"):
        body["thinking"] = {"type": thinking}
    return body, assets


def parse_reply(text):
    """-> (level, reply)。结构不合法就抛，不猜级别。"""
    if not isinstance(text, str) or not text.strip():
        raise ClientError("EMPTY_REPLY")
    from h3_llm_client import _first_object, _strip_fence
    s = _strip_fence(text)
    obj = None
    try:
        obj = json.loads(s)
    except ValueError:
        obj = _first_object(s, key_hint=("level",))
    if not isinstance(obj, dict):
        raise ClientError("REPLY_NOT_JSON")
    level = str(obj.get("level") or "").strip().upper()
    if level not in LEVELS:
        raise ClientError("UNKNOWN_LEVEL(%s)" % (obj.get("level"),))
    ev = obj.get("evidence_ids")
    if ev is not None and not isinstance(ev, list):
        raise ClientError("EVIDENCE_NOT_LIST")
    out = dict(obj)
    out["level"] = level
    out["evidence_ids"] = list(ev or [])
    focus = out.get("focus")
    if focus is not None and not isinstance(focus, dict):
        raise ClientError("FOCUS_NOT_OBJECT")
    out.setdefault("reason", "")
    return level, out


def send_body(body, timeout_s=30.0, allow_api=None):
    """发送一份**已经构造好**的请求体。返回 (level, reply, meta)。

    审查第 6 条：原实现里 `build_messages` 与 `classify` 各构造一次请求体，
    归档下来的那份和真正发出去的那份不是同一个对象，模型名也可能取到不同值。
    现在构造只发生在 `build_messages`，发送只发生在这里，调用方把同一个 `body`
    交给归档与发送端。
    """
    if not allow_network(allow_api):
        raise ClientOffline("DSH_R5_ALLOW_API != 1（本轮零 API）")
    from h3_llm_client import resolve_key, resolve_base_url
    key = resolve_key()
    if not key:
        raise ClientError("NO_API_KEY")
    import time
    import httpx
    t0 = time.time()
    from h3_llm_client import canonical as _wire
    resp = httpx.post(resolve_base_url() + "/chat/completions",
                      headers={"Authorization": "Bearer " + key,
                               "Content-Type": "application/json"},
                      content=_wire(body), timeout=float(timeout_s))
    latency = round(time.time() - t0, 3)
    meta = {"http_status": resp.status_code, "latency_s": latency,
            "model_requested": body.get("model")}
    if resp.status_code != 200:
        meta["raw_text"] = resp.text[:2000]
        raise ClientError("HTTP_%d:%s" % (resp.status_code, resp.text[:200]),
                          meta=meta)
    try:
        env = resp.json()
    except Exception as exc:
        meta["raw_text"] = resp.text[:4000]
        raise ClientError("BAD_ENVELOPE:%s" % type(exc).__name__, meta=meta)
    meta["model_actual"] = env.get("model")
    meta["usage"] = env.get("usage")
    meta["response_id"] = env.get("id")
    try:
        _msg = env["choices"][0]["message"]
        content = _msg.get("content") or ""
    except Exception as exc:
        meta["raw_text"] = json.dumps(env, ensure_ascii=False)[:4000]
        raise ClientError("BAD_ENVELOPE:%s" % type(exc).__name__, meta=meta)
    # 审查第 6 条要的是「供应商原始回包」：这里存完整信封，不是解析后的正文。
    # 思考内容（reasoning_content）也一并留档，否则无法复核模型是怎么得出判断的。
    meta["reasoning_content"] = _msg.get("reasoning_content") or ""
    meta["raw_text"] = json.dumps(env, ensure_ascii=False, sort_keys=True)
    try:
        level, reply = parse_reply(content)
    except ClientError as exc:
        raise ClientError(str(exc), meta=meta, visible_text=content) from exc
    reply["_raw_text"] = content
    return level, reply, meta


def classify(cams, picks, ctx, model=None, timeout_s=30.0, allow_api=None):
    """组包 + 发送 -> (level, reply)。未启用抛 ClientOffline。"""
    body, _assets = build_messages(cams, picks, ctx, model=model)
    level, reply, _meta = send_body(body, timeout_s=timeout_s, allow_api=allow_api)
    return level, reply
