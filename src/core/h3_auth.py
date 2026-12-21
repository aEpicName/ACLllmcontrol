# -*- coding: utf-8 -*-
"""阶段授权、撤销代号、短段队列与迟到结果拒收（任务书 §5）。

契约
----
* 主控给出 **意图**（阶段 + 目标 + 所据快照 + 恢复分支），状态机核验后发放**有期限的授权**。
* 授权绑定：阶段、计划版本、配准版本、撤销代号、有效期、允许动作。
* 一次撤销 = 代号 +1，**所有旧代号的授权与在途结果立即失效**。
* 执行端每提交一个短段都要重新核验；过期 / 被撤销 / 失配 → 拒收（记录理由）。
* 独立定时器核查"最近有效采集时刻"，即使不再送帧也会到期撤销（A05）。
"""
import time
from dataclasses import dataclass, field, asdict

# 设计书：MotionGrant 要带阶段。隧道把运动分成入口定位 / 进给 / 撤回三段，
# 阶段集合必须覆盖它们，否则这三段永远签不出授权（实测 UNKNOWN_PHASE ×5）。
PHASES = ("IDLE", "APPROACH", "ALIGN", "ENTRY", "VERIFY", "FEED", "WITHDRAW",
          "PAUSED", "LOCKED", "DONE")
# 这些阶段需要一份**新鲜有效**的位姿才能授权
NEED_POSE = ("ALIGN", "ENTRY", "FEED", "WITHDRAW")

# 授权要绑定到**动作类型**，不能只看"有没有授权"。
# 旧实现里 `Grant.phase == "ALIGN"` 会接受 `kind="entry"` 的段：一个是骨外平移、
# 一个是骨内进给，风险完全不同（架构审查 §3「运动授权没有绑定到具体动作」）。
# PREPOSITION 是本轮新增的预定位阶段：只允许 kind="travel"，且它自己就要
# 通过同一个 `submit()` 入口，不再由构造函数里顺手算一遍目标。
KIND_FOR_PHASE = {
    "APPROACH": ("travel",),
    "PREPOSITION": ("travel",),
    "ALIGN": ("align",),
    "ENTRY": ("entry",),
    "FEED": ("feed",),
    "WITHDRAW": ("withdraw",),
}
PHASES = PHASES + ("PREPOSITION",)
NEED_POSE = NEED_POSE + ("PREPOSITION",)


def pose_age(pose, now):
    """帧龄一律在使用时重算：now - capture_wall（同一时钟域）。

    旧版直接用发布时算好的 age_s，长等待期间会"冻住"，导致过期位姿被当成新鲜。
    """
    if pose is None:
        return None
    cap = getattr(pose, "capture_wall", None)
    if cap is None:
        return getattr(pose, "age_s", None)
    return max(0.0, float(now) - float(cap))


def pose_reg_version(pose):
    """位姿**自己携带的**配准版本（优先直接字段，其次它的配准对象）。

    为什么位姿要带版本：授权的 `reg_version` 是"签发那一刻的运行版本"，
    而位姿可能是在换版之前采的。二者混为一谈时，换版当轮用旧位姿就能拿到
    新版本的授权，随后整段运动都建立在过期几何上（复审第四轮 §4）。
    """
    if pose is None:
        return None
    v = getattr(pose, "reg_version", None)
    if v is None:
        v = getattr(getattr(pose, "reg", None), "reg_version", None)
    if v is None:
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def pose_calib_rev(pose):
    """位姿自己携带的标定版本（旧位姿/旧样本没有这个字段时返回 None）。"""
    if pose is None:
        return None
    v = getattr(pose, "calib_rev", None)
    if v is None:
        v = getattr(getattr(pose, "reg", None), "calib_rev", None)
    if v is None:
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


@dataclass
class Grant:
    grant_id: int
    phase: str
    plan_version: str
    reg_version: int
    rev_epoch: int
    issued_wall: float
    expires_wall: float
    allowed: tuple
    intent_id: str = ""

    def to_dict(self):
        return asdict(self)


@dataclass
class Segment:
    seg_id: int
    grant_id: int
    rev_epoch: int
    q_from: list
    q_to: list
    target_W: list
    dir_W: list
    pose_seq: int
    pose_age_s: float
    created_wall: float
    kind: str = "align"          # align | feed
    feed_mm: float = 0.0

    def to_dict(self):
        return asdict(self)


class Authority(object):
    def __init__(self, log, max_pose_age_s=0.6, grant_ttl_s=3.0,
                 max_frame_age_s=1.5, allowed=("align", "feed", "hold", "reobserve")):
        self.log = log
        self.max_pose_age_s = float(max_pose_age_s)
        self.grant_ttl_s = float(grant_ttl_s)
        self.max_frame_age_s = float(max_frame_age_s)
        # 配置原值单独留一份：运行期可能按实测观测周期放宽生效值，
        # 报告里要同时给出"配的"和"实际执行的"。
        self.max_frame_age_cfg = float(max_frame_age_s)
        self.allowed = tuple(allowed)
        self.phase = "IDLE"
        # ── R4 停机锁：与 phase 解耦；只有人工复位能解除 ──
        self.stop_lock = {"latched": False, "reason": None, "source": None,
                          "at_wall": None, "reset_epoch": 0, "n_latch": 0,
                          "n_dup": 0}
        self.rev_epoch = 0
        self.reg_version = 1
        # 标定版本：由运行时从场景同步（`h3_run` 构造函数）。None = 不做该项核对，
        # 供不关心标定的旧单元测试使用；运行时一律设成真实值。
        self.calib_rev = None
        # ★ 位姿自带的配准版本必须与当前一致，才允许用它签授权 / 提交段 / 段内复核。
        #   这条开关默认**开**：运行时的每一帧位姿都会被 `h3_run.capture()` 盖上版本戳，
        #   关掉它只是为了让人能构造"没有版本的旧式位姿"做对照实验，不是生产路径。
        self.require_pose_reg = True
        self._grant_id = 0
        self._seg_id = 0
        self.grant = None
        self.pending = None            # 只允许一个待执行短段（队列长度 1）
        self.running = None            # 正在执行的段（pop 之后、执行器归还之前）
        self.done = set()              # 已处理 intent_id（去重）
        # ★ 凭证消费发生在**首次提交成功**那一刻，不是发放授权那一刻。
        #   旧实现把 iid 在 new_decision 里就写进 done：首个进给段若被拒，
        #   同一意图再提交会以 DUPLICATE_INTENT 被挡，等于凭证白烧（审查 §3）。
        #   `reserved` 只表示"这个意图已经换到一张还没用掉的授权"，撤销即释放。
        self.consumed = set()
        self.reserved = {}
        self.n_submit_ok = 0
        self.n_submit_reject = 0
        self.rejects = []
        # 部分执行的段（跑了一部分被子步复核判停）。它不是"段间空闲"，
        # 也不该被下一次决策当成"什么都没发生"翻篇（复审第四轮 §1）。
        self.partial_aborts = []
        self.last_valid_capture = None
        self.lock_reason = ""
        self.history = []

    # ---------- 授权 ---------- #
    def request_stop(self, reason, now, source="vision"):
        """置停机锁。重复请求只记一次（幂等），不重复制动。"""
        st = self.stop_lock
        if st["latched"]:
            st["n_dup"] += 1
            self.log.write("STOP_DUPLICATE", phase=self.phase, source=source,
                           reason=reason, n_dup=st["n_dup"])
            return False
        st.update({"latched": True, "reason": str(reason)[:160], "source": source,
                   "at_wall": float(now), "n_latch": st["n_latch"] + 1})
        self.grant = None
        self.pending = None
        self.log.write("STOP_LATCHED", phase=self.phase, source=source,
                       reason=st["reason"], reset_epoch=st["reset_epoch"])
        return True

    def reset_stop(self, operator, now, reason=""):
        """人工复位：递增复位代次，回到保持（不自动恢复运动）。"""
        st = self.stop_lock
        if not st["latched"]:
            return False
        st.update({"latched": False, "reason": None, "source": None,
                   "reset_epoch": st["reset_epoch"] + 1})
        self.phase = "HOLD"
        self.grant = None
        self.pending = None
        self.log.write("STOP_RESET", phase=self.phase, source="operator",
                       operator=operator, reset_epoch=st["reset_epoch"],
                       reason=str(reason)[:120])
        return True

    def stop_latched(self):
        return bool(self.stop_lock.get("latched"))

    def new_decision(self, intent, now, pose, frame_wall):
        """主控决定的入口。intent: {intent_id, phase, plan_version, reg_version?}"""
        if self.stop_latched():
            return self._reject("STOP_LOCKED", intent, now)
        iid = str(intent.get("intent_id") or "")
        if iid:
            # 已消费 ⇒ 永久去重；已换到一张**仍然有效**的授权 ⇒ 这一轮里是重复决策。
            # 授权被撤销/过期后释放，允许同一个 intent_id 重新进入。
            _rid = self.reserved.get(iid)
            if iid in self.consumed:
                return self._reject("DUPLICATE_INTENT", intent, now)
            if (_rid is not None and self.grant is not None
                    and self.grant.grant_id == _rid):
                return self._reject("DUPLICATE_INTENT", intent, now)
        want = str(intent.get("phase") or "").upper()
        if want not in PHASES:
            return self._reject("UNKNOWN_PHASE", intent, now)
        if self.phase == "LOCKED" and want not in ("LOCKED", "IDLE", "APPROACH"):
            return self._reject("LOCKED", intent, now)
        if self.phase == "PAUSED" and want != "PAUSED":
            # 暂停期间**任何**运动授权都不签。这是"能不能动"的总闸：
            # 不管调用方是术式动作、还是别的路径，一律拒。
            return self._reject("PAUSED", intent, now)
        if want in NEED_POSE and (pose is None or not getattr(pose, "valid", False)):
            return self._reject("NO_VALID_POSE", intent, now)
        if want in NEED_POSE and pose is not None:
            age = pose_age(pose, now)
            age = 9e9 if age is None else age
            if age > self.max_pose_age_s:
                return self._reject("POSE_TOO_OLD(%.2fs)" % age, intent, now)
        if want in NEED_POSE:
            # ★ 位姿**自己**的版本，不是"这一轮运行的版本"。写在 intent 里的
            #   reg_version 是调用方抄的，可抄错；位姿带的那个是采集时盖的。
            _vok, _vwhy = self.pose_version_ok(pose)
            if not _vok:
                return self._reject(_vwhy, intent, now)
        self._grant_id += 1
        g = Grant(grant_id=self._grant_id, phase=want,
                  plan_version=str(intent.get("plan_version") or "v1"),
                  reg_version=int(intent.get("reg_version") or self.reg_version),
                  rev_epoch=self.rev_epoch,
                  issued_wall=float(now), expires_wall=float(now) + self.grant_ttl_s,
                  allowed=self.allowed, intent_id=iid)
        self.grant = g
        self.phase = want
        if iid:
            self.reserved[iid] = g.grant_id
        self.log.write("GRANT_ISSUED", phase=want, source="authority",
                       grant_id=g.grant_id, rev_epoch=g.rev_epoch,
                       ttl_s=self.grant_ttl_s, intent_id=iid,
                       allows=list(KIND_FOR_PHASE.get(want, ())),
                       pose_seq=getattr(pose, "seq", None))
        self.history.append(("grant", g.grant_id, want))
        return {"ok": True, "grant": g}

    def _reject(self, reason, intent, now):
        self.rejects.append({"reason": reason, "intent": dict(intent or {}), "wall_s": now})
        self.log.write("INTENT_REJECTED", phase=self.phase, source="authority",
                       reason=reason, intent_id=str((intent or {}).get("intent_id") or ""))
        return {"ok": False, "reason": reason}

    # ---------- 位姿版本核对 ---------- #
    def pose_version_ok(self, pose):
        """位姿自带的配准/标定版本是否与当前一致。返回 (ok, why)。

        三处必须用同一个判据：签授权、提交段、段内逐子步复核。分开写三份的话，
        漏掉哪一处，换版当轮就能从那一处溜进去（复审第四轮 §4 实测：签授权处
        漏了，于是 v1 位姿拿到 v2 授权并提交 ENTRY，合规仍记 PASS）。
        """
        if pose is None:
            return False, "POSE_NONE"
        if not bool(getattr(self, "require_pose_reg", True)):
            return True, ""
        v = pose_reg_version(pose)
        if v is None:
            return False, "POSE_REG_UNKNOWN"
        if int(v) != int(self.reg_version):
            return False, "POSE_REG_%d_NE_CUR_%d" % (int(v), int(self.reg_version))
        c = pose_calib_rev(pose)
        if c is not None and self.calib_rev is not None:
            if int(c) != int(self.calib_rev):
                return False, "POSE_CALIB_%d_NE_CUR_%d" % (int(c), int(self.calib_rev))
        return True, ""

    # ---------- 撤销 ---------- #
    def revoke(self, reason, now, source="local"):
        self.rev_epoch += 1
        cleared = 0
        _gid = self.grant.grant_id if self.grant is not None else None
        if self.pending is not None:
            cleared = 1
            self.log.write("SEGMENT_DROPPED", phase=self.phase, source=source,
                           seg_id=self.pending.seg_id, reason="revoked")
            self.pending = None
        if self.running is not None:
            # 有段正在跑却被撤销 = 真中止
            cleared = 1
            self.log.write("SEGMENT_DROPPED", phase=self.phase, source=source,
                           seg_id=self.running.seg_id, reason="revoked_running")
            self.running = None
        self.grant = None
        # 撤销 ⇒ 该授权对应的"预留"作废，同一个 intent_id 可以重新决策。
        if _gid is not None:
            self.reserved = {k: v for k, v in self.reserved.items() if v != _gid}
        self.log.write("REVOKED", phase=self.phase, source=source,
                       reason=reason, rev_epoch=self.rev_epoch, cleared=cleared)
        if self.stop_latched():
            self.phase = "LOCKED"
        elif self.phase == "FEED" and not self._no_segment_to_abort(reason, cleared):
            # 进给中止 = 必须人工复位。但"没有在途段被丢弃"的情况不算中止：
            #   · GRANT_EXPIRED  —— 授权 TTL 到点（段与段之间本来就没动）；
            #   · NO_FRESH_FRAME —— 帧流短暂断档，这一刻只是**不签新授权**而已，
            #     `new_decision` 会用 NEED_POSE 继续挡住新段。
            # 把这两件时钟事件当违规处理，一次抖动就把整条隧道锁死
            # （实测 tun11：主循环被专员超时卡住 19 s，帧龄 5.45 s，
            #  阶段直接 LOCKED，其后 45 次 FEED 授权全被拒，只能等预算耗尽）。
            self.phase = "LOCKED"
        elif self.phase in ("ALIGN", "APPROACH", "PREPOSITION"):
            # 预定位正常结束落在这里：回到"已就位、可开始接近"，不是 LOCKED。
            # （第一次写成 PREPOSITION→LOCKED，结果预定位完成反而把后续 ALIGN 全挡了。）
            self.phase = "APPROACH"
        self.history.append(("revoke", self.rev_epoch, reason))
        return self.rev_epoch

    def _no_segment_to_abort(self, reason, cleared):
        """这次撤销有没有"真的中止了一段运动"。没有的话，就不该按"进给中止"锁死。"""
        if cleared:
            return False
        r = str(reason or "")
        return (r == "GRANT_EXPIRED") or r.startswith("NO_FRESH_FRAME")

    def lapse(self, reason, now, source="timer"):
        """授权**自然到期**：清授权，但**不动撤销代号**。

        与 `revoke()` 的区别是"世界变了"和"这张纸过期了"的区别：
        · revoke = 现场变了（停机、失帧、换图、段被中止），此前算出的东西不能再用；
        · lapse  = 期限到了，什么都没发生。
        模型往返要 6–10 s，授权 TTL 期间到点很常见；若照样递增撤销代号，
        模型基于同一份几何给出的答复会以 STALE_EPOCH 被作废
        （实测 llm4：mreq-align-011 因此被拒，白丢一次调用）。
        到期时**确有在途段**就不算"什么都没发生"，交回 revoke。
        """
        if self.pending is not None or self.running is not None:
            return self.revoke(reason, now, source=source)
        gid = self.grant.grant_id if self.grant is not None else None
        self.grant = None
        if gid is not None:
            self.reserved = {k: v for k, v in self.reserved.items() if v != gid}
        self.log.write("GRANT_LAPSED", phase=self.phase, source=source,
                       reason=reason, grant_id=gid, rev_epoch=self.rev_epoch,
                       note="自然到期，不计入撤销代号")
        self.history.append(("lapse", self.rev_epoch, reason))
        return self.rev_epoch

    # ---------- 暂停 / 恢复 ---------- #
    def pause(self, reason, now, source="orchestrator"):
        """喊停：撤销在途授权并进入 PAUSED。**观测不受影响**。

        与停机锁的区别是"谁关门"：
        · 停机锁 = 出了事，必须人工复位；
        · 暂停   = 主动停下来想一想，想清楚可以自己继续（RESUME）。
        所以暂停不动 `stop_lock`，但要撤销运动授权，并且让 `new_decision` 一律拒签。
        """
        if self.stop_latched():
            # 已经出事了：那是停机锁，不是"想一想"。不许被降级成可自恢复的暂停。
            self.log.write("AUTH_PAUSE_REFUSED", phase=self.phase, source=source,
                           reason="STOP_LATCHED")
            return False
        had_seg = self.pending is not None or self.running is not None
        from_phase = self.phase
        self.revoke("PAUSE:%s" % str(reason or "")[:80], now, source=source)
        self.phase = "PAUSED"
        self._paused_from = (from_phase if from_phase not in ("PAUSED", "LOCKED")
                             else "ALIGN")
        self._paused_had_seg = bool(had_seg)
        self.log.write("AUTH_PAUSED", phase="PAUSED", source=source,
                       reason=str(reason or "")[:120], from_phase=self._paused_from,
                       seg_aborted=bool(had_seg), rev_epoch=self.rev_epoch)
        return True

    def resume(self, now, reason="", source="orchestrator"):
        """复盘后继续。暂停期间若有段被中止，**拒绝恢复**——那种现场必须人工看。"""
        if self.phase != "PAUSED":
            return False
        if getattr(self, "_paused_had_seg", False):
            self.phase = "LOCKED"
            self.log.write("AUTH_RESUME_REFUSED", phase="LOCKED", source=source,
                           reason="SEGMENT_ABORTED_DURING_PAUSE",
                           detail="暂停时有一段被中止，必须人工确认")
            return False
        self.phase = getattr(self, "_paused_from", "ALIGN")
        self.log.write("AUTH_RESUMED", phase=self.phase, source=source,
                       reason=str(reason or "")[:120])
        return True

    def release(self, reason, now, source="local"):
        """**正常归还**授权：清授权与在途段，但不递增撤销代号。

        与 `revoke()` 的区别是语义：revoke = "这段不许再走了"（要作废在途结果、
        让旧代号失效）；release = "这段本来就走完了"。预定位正常结束若用 revoke，
        会把同一时刻在途的专员回包一起作废（实测 src_smoke3：align-002 以
        STALE_EPOCH 被拒，白丢一轮）。
        """
        if self.grant is None and self.pending is None:
            return False
        _gid = self.grant.grant_id if self.grant is not None else None
        self.grant = None
        self.pending = None
        if _gid is not None:
            self.reserved = {k: v for k, v in self.reserved.items() if v != _gid}
        if self.phase == "PREPOSITION" or self.phase == "ALIGN":
            self.phase = "APPROACH"
        self.log.write("GRANT_RELEASED", phase=self.phase, source=source,
                       reason=reason, grant_id=_gid)
        return True

    def lock(self, reason, now):
        self.phase = "LOCKED"
        self.lock_reason = str(reason)
        self.grant = None
        self.pending = None
        self.log.write("LOCKED", phase=self.phase, source="authority", reason=reason)

    # ---------- 短段 ---------- #
    def submit(self, seg_builder, pose, now):
        """提交一个短段前核验：授权、代号、时效、位姿年龄、**动作类型**。"""
        if self.stop_latched():
            return self._seg_reject("STOP_LOCKED")
        if self.grant is None:
            return self._seg_reject("NO_GRANT")
        g = self.grant
        if g.rev_epoch != self.rev_epoch:
            return self._seg_reject("STALE_EPOCH")
        if now > g.expires_wall:
            return self._seg_reject("GRANT_EXPIRED")
        if g.phase not in NEED_POSE:
            return self._seg_reject("PHASE_NOT_EXECUTABLE(%s)" % g.phase)
        if pose is None or not pose.valid:
            return self._seg_reject("POSE_INVALID")
        _age = pose_age(pose, now)
        if _age is None or _age > self.max_pose_age_s:
            return self._seg_reject("POSE_TOO_OLD")
        if g.reg_version != self.reg_version:
            return self._seg_reject("REG_VERSION_CHANGED")
        # 授权版本一致还不够：位姿可能是换版之前采的那一帧
        _vok, _vwhy = self.pose_version_ok(pose)
        if not _vok:
            return self._seg_reject(_vwhy)
        self._seg_id += 1
        seg = seg_builder(self._seg_id, g, pose, now)
        # ★ 授权绑定动作类型：ALIGN 授权不能执行 entry/feed 段。
        allowed = KIND_FOR_PHASE.get(g.phase)
        if allowed is not None and str(seg.kind) not in allowed:
            self._seg_id -= 1
            return self._seg_reject("KIND_PHASE_MISMATCH(%s not in %s)"
                                    % (seg.kind, list(allowed)))
        self.pending = seg
        # ★ 凭证消费与"首次提交成功"在同一次状态更新里完成。
        self.n_submit_ok += 1
        if g.intent_id:
            self.consumed.add(g.intent_id)
            self.reserved.pop(g.intent_id, None)
        self.log.write("SEGMENT_SUBMITTED", phase=self.phase, source="authority",
                       seg_id=seg.seg_id, grant_id=g.grant_id, pose_seq=pose.seq,
                       pose_age_s=round(pose.age_s or 0, 3), kind=seg.kind,
                       feed_mm=seg.feed_mm, intent_id=g.intent_id,
                       n_submit_ok=self.n_submit_ok)
        return {"ok": True, "segment": seg}

    def _seg_reject(self, reason):
        self.n_submit_reject += 1
        self.rejects.append({"reason": reason, "kind": "segment", "wall_s": time.time()})
        self.log.write("SEGMENT_REJECTED", phase=self.phase, source="authority",
                       reason=reason, n_submit_reject=self.n_submit_reject)
        return {"ok": False, "reason": reason}

    def pop(self, now):
        seg, self.pending = self.pending, None
        # ★ 段"正在执行"也是状态，不能只靠 `pending` 记：`pop()` 一清，授权层就以为
        #   "段与段之间，什么都没发生"。于是进给段跑到一半 TTL 到期时，看门狗会按
        #   `lapse`（自然到期）处理，阶段留 FEED，下一段照样获批（审查 P0-3）。
        #   现在执行器在收尾时调用 `finish_segment()` 显式归还。
        self.running = seg
        return seg

    def finish_segment(self, seg=None, now=None, completed=True, reason="",
                       n_steps=0):
        """执行器归还"正在跑的段"，并**把这段的结局一起交回来**。

        ★ 只归还、不交结局是不够的。旧实现把 `running` 一清，授权层对"刚刚有段
          跑到一半被中止"这件事就一无所知了；紧接着看门狗到期，`lapse()` 看到
          `pending`/`running` 都空，就按"段间空闲自然到期"处理（阶段留在 FEED，
          下一段照样获批）。复审第四轮 §1 用 TTL=0.05 s、每子步 0.02 s 复现：
          第一段跑 3 步被 `GRANT_EXPIRED` 停掉，第二段以同一张入口凭证继续进给。

          所以结局必须由执行器说，不能由授权层猜：
            `completed=True`          —— 正常走完，段间空闲（可以续签）；
            `completed=False, n>0`    —— **部分执行**，针已经动过了（不许续签）；
            `completed=False, n==0`   —— 一步没走就被拒（等价于没动）。

          部分执行的**进给**另有后果：这次进给会话转入复核（`revoke` → LOCKED），
          因为针已经在骨内多走了一段而没人核算过这段的深度与横向偏差。
          撤回与入口定位不做同等处理：它们被停在中途时，继续沿同一轴线走完
          比原地锁死更安全，锁定留给上层判断。
        """
        if self.running is None:
            return False
        if seg is not None and seg is not self.running:
            return False
        _seg = self.running
        kind = str(getattr(_seg, "kind", "") or "")
        try:
            n = int(n_steps or 0)
        except (TypeError, ValueError):
            n = 0
        self.running = None
        if completed or n <= 0:
            return True
        row = {"seg_id": getattr(_seg, "seg_id", None), "kind": kind,
               "reason": str(reason or "")[:80], "n_steps": n,
               "wall_s": None if now is None else round(float(now), 4)}
        self.partial_aborts.append(row)
        self.log.write("SEGMENT_PARTIAL", phase=self.phase, source="authority",
                       seg_id=row["seg_id"], kind=kind, n_steps=n,
                       reason=row["reason"],
                       phase_after=("LOCKED" if kind == "feed" and
                                    self.phase == "FEED" else self.phase))
        if kind == "feed" and self.phase == "FEED":
            # 进给跑了一部分就停 ⇒ 必须复核。用 revoke 而不是 lapse：
            # 世界已经变了（针动了），不是"什么都没发生"。
            self.revoke("PARTIAL_FEED(%s)" % row["reason"],
                        float(now if now is not None else 0.0), source="executor")
        return True

    def segment_ok(self, seg, pose, now, age_ref=None):
        """段执行**每一子步**前的复核：代号、授权期限、位姿年龄。

        `age_ref` 给定时用它算年龄（通常传段的提交时刻）。段一旦提交，用的就是
        提交时那一帧；段内年龄必然增长，继续用"当前年龄"判，段越长越必然被自己
        判死——实测 0.4 s 的段每段都在段末中止。合法性属于提交那一刻，
        其余检查（锁、代次、授权期限）仍然实时。
        """
        if self.stop_latched():
            return False, "STOP_LOCKED"
        if seg.rev_epoch != self.rev_epoch:
            return False, "STALE_EPOCH"
        if self.grant is None or self.grant.grant_id != seg.grant_id:
            return False, "GRANT_GONE"
        if now > self.grant.expires_wall:
            return False, "GRANT_EXPIRED"
        if self.grant.reg_version != self.reg_version:
            return False, "REG_VERSION_CHANGED"
        if pose is None or not pose.valid:
            return False, "POSE_INVALID"
        # 段跑到一半换版：段用的那条几何已经不算数了，必须当场停
        _vok, _vwhy = self.pose_version_ok(pose)
        if not _vok:
            return False, _vwhy
        _age = pose_age(pose, age_ref if age_ref is not None else now)
        if _age is None or _age > self.max_pose_age_s:
            return False, "POSE_TOO_OLD(%.2fs)" % (_age if _age is not None else -1)
        return True, ""

    # ---------- 迟到 / 重复结果 ---------- #
    def accept_result(self, result, now):
        """结果携带产生时的 rev_epoch；旧代号一律拒收并记录。"""
        ep = int((result or {}).get("rev_epoch", -1))
        rid = str((result or {}).get("result_id") or "")
        if ep != self.rev_epoch:
            self.log.write("RESULT_REJECTED", phase=self.phase, source="authority",
                           reason="STALE_EPOCH", rev_epoch_result=ep,
                           rev_epoch_now=self.rev_epoch, result_id=rid)
            return False
        if rid and rid in self.done:
            self.log.write("RESULT_REJECTED", phase=self.phase, source="authority",
                           reason="DUPLICATE", result_id=rid)
            return False
        if rid:
            self.done.add(rid)
        return True

    # ---------- 独立定时器（A05） ---------- #
    def watchdog(self, now, last_capture_wall):
        """只停送帧也会到期撤销：最近有效采集 + 授权期限。"""
        if self.grant is None:
            return None
        if now > self.grant.expires_wall:
            self.lapse("GRANT_EXPIRED", now, source="timer")
            return "GRANT_EXPIRED"
        if last_capture_wall is None:
            return None
        if now - last_capture_wall > self.max_frame_age_s:
            self.revoke("NO_FRESH_FRAME(%.2fs)" % (now - last_capture_wall), now,
                        source="timer")
            return "FRAME_STARVED"
        return None
