"""自动读屏 → 对局状态 → 建议。

一帧画面就能推出整个局面：手牌区读我的牌，记牌器读外面还剩什么，
出牌区告诉我要压哪一手。不需要跟踪每一手的历史。
"""
from __future__ import annotations

import json
import logging
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .cards import RANK_NAMES, fmt
from .paths import logs_dir
from .combo import Combo, detect
from .search import Advice, suggest
from .state import GameState, Played, side
from .tracker import Tracker
from .vision import Screen

log = logging.getLogger("auto")
LOG_DIR = logs_dir()
DECISION_LOG = "decisions.log"

SEATS = {"我": 0, "下家": 1, "上家": 2}
NAMES = {0: "我", 1: "下家", 2: "上家"}
CARD_RANK_JOKER_S = 13
CARD_RANK_JOKER_B = 14


@dataclass
class Snapshot:
    hand: list[int] = field(default_factory=list)
    counter: dict[int, int] = field(default_factory=dict)
    counter_ok: bool = True          # 记牌器是不是真的读到了（没开道具/被弹窗遮住 = False）
    my_turn: bool = False
    table: dict[str, list[int]] = field(default_factory=dict)
    landlord: int | None = None
    bottom_shown: bool = False       # 三张底牌是否已翻开（= 地主已定）
    table_bad: bool = False          # 桌上有牌却认不成合法牌型（漏读 / 动画还没画完）
    dark: bool = False               # 截图是不是全黑（窗口被最小化）
    result: bool = False             # 是不是停在结算页

    def hand_text(self) -> str:
        return fmt(self.hand)


class AutoCoach:
    def __init__(self, screen: Screen | None = None) -> None:
        self.screen = screen or Screen()
        self.landlord: int | None = None
        self._advice_len: int | None = None     # 上一次算建议时的手牌张数（判断 17→20 的过渡）
        self.last_snapshot: Snapshot | None = None
        self.last_hand: list[int] = []
        self.last_advice: Advice | None = None
        self.round_id = time.strftime("%H%M%S")
        self.tracker = Tracker()
        self._votes: dict[int, int] = {}
        self._locked = False
        self.engine = "pimc"
        self.douzero = None
        self._load_engine()

    def _load_engine(self) -> None:
        """只用 DouZero。加载失败就是没有引擎，不再退回 PIMC。"""
        try:
            from .douzero_backend import DouZeroAdvisor, available

            if available():
                self.douzero = DouZeroAdvisor()
                self.engine = "douzero"
            else:
                self.douzero = None
                self.engine = "无引擎"
                log.error("找不到 DouZero 权重：检查 douzero_src/baselines/douzero_WP/ 下三个 .ckpt")
        except Exception as exc:  # noqa: BLE001
            log.error("DouZero 加载失败：%s: %s", type(exc).__name__, exc)
            self.douzero = None
            self.engine = "无引擎"

    # ---------- 读屏 ----------
    def snapshot_from(self, img: np.ndarray) -> Snapshot:
        dark = float(img.mean()) < 5.0
        if dark:
            # 窗口最小化时 PrintWindow 只会返回一张全黑图，这时候任何识别都没意义
            self.last_snapshot = Snapshot(dark=True)
            return self.last_snapshot
        snap = Snapshot(
            hand=self.screen.read_hand(img),
            counter=self.screen.read_counter(img),
            counter_ok=self.screen.counter_ok,
            my_turn=self.screen.my_turn(img),
            table={k: self.screen.read_table(img, k) for k in SEATS},
            landlord=self.screen.read_landlord(img),
            bottom_shown=self.screen.bottom_shown(img),
            result=self.screen.result_screen(img),
        )
        # 桌上有牌、却一张都组不成合法牌型 = 只认到了半手牌（六连顺只看到五张，
        # 或者还在出牌动画里）。这种帧绝对不能当成「桌上没牌 → 自由出牌」，
        # 否则就会出现「地主出顺子，建议你出对二」这种谁看都离谱的东西。
        # 桌面牌与我手牌冲突（同一张牌出现两次）时先剔掉
        dropped = AutoCoach._fix_impossible_table(snap)
        shown = [v for v in snap.table.values() if v]
        snap.table_bad = dropped or (bool(shown) and all(detect(list(v)) is None for v in shown))
        if not snap.hand:
            self._dump(img)
        elif self.last_hand and len(snap.hand) <= len(self.last_hand):
            # 局内手牌只会越打越少。张数没涨却冒出上一帧没有的牌 = 这一帧多认了
            # （牌叠着时同一张被匹配两次），只把多出来的那几张剔掉。
            #
            # 张数上涨时**绝对不能碰**：那只有三种可能——新一局、上一帧读漏了、
            # 地主拿了三张底牌。前两种都该整帧接受，第三种剔了就是凭空少三张牌。
            # 老代码不看张数方向一律剔除，后果是一帧误读之后永远回不来：
            # 削成 3 张 → 下一帧真读出 17 张 → 又削回 3 张 → 张数「没变」所以不 reset。
            extra = Counter(snap.hand) - Counter(self.last_hand)
            if extra:
                log.debug("手牌多认 %s，剔掉", dict(extra))
                fixed = list(snap.hand)
                for r, n in extra.items():
                    for _ in range(n):
                        if r in fixed:
                            fixed.remove(r)
                snap.hand = fixed
        if (not self.tracker.started or not self.tracker.last_hand
                or len(snap.hand) - len(self.tracker.last_hand) > 3):
            # 只有「手牌从无到有」或者张数暴涨（新一局）才重开一局。
            # 识别偶尔多认一两张牌时绝对不能 reset，否则张数和地主全被冲掉。
            self.tracker.reset(snap.hand, self.landlord if self.landlord is not None else 1)
            self.round_id = time.strftime("%H%M%S")     # 每局一个新 id，否则日志会把多局混在一起
            if hasattr(self, "_counts_stable"):
                del self._counts_stable                 # 新局清掉张数平滑的旧值
            if hasattr(self.screen, "reset_smoothing"):
                self.screen.reset_smoothing()           # 新局清掉桌面牌的平滑旧值
            self._votes.clear()
            self._locked = len(snap.hand) >= 20
            if self._locked:
                self.landlord = 0
        self._resolve_landlord(snap)
        self.tracker.observe(snap)
        self._track_hand(snap)
        self.last_snapshot = snap
        return snap

    def _resolve_landlord(self, snap: Snapshot) -> None:
        """谁的地主，按可靠程度依次判：

        1. 手上 20 张 —— 铁定是我
        2. 画面上的地主标记 —— 模板分够高就直接认（实测真地主 0.98，别的位置 0.4~0.55）
        3. 谁第一个出牌 —— 兜底，要等出过牌才知道
        """
        if self._locked:
            return
        if len(snap.hand) >= 20:
            self._set_landlord(0)
            return
        if snap.landlord is not None:
            self._set_landlord(snap.landlord)
            return
        first = self.tracker.first_actor()
        if first is not None and first != 0:
            self._set_landlord(first)

    def _set_landlord(self, seat: int) -> None:
        """地主定了：AutoCoach 和 tracker 必须同时改，否则张数会按错的人算。"""
        self.landlord = seat
        if self.tracker.landlord != seat:
            self.tracker.set_landlord(seat)
        self._locked = True

    def snapshot(self) -> Snapshot:
        return self.snapshot_from(self.screen.grab())

    def _dump(self, img: np.ndarray) -> None:
        """读不到手牌时把画面存下来，出问题能直接看当时到底在哪一屏。"""
        now = time.time()
        if now - getattr(self, "_last_dump", 0) < 20:
            return
        self._last_dump = now
        try:
            import cv2

            LOG_DIR.mkdir(exist_ok=True)
            cv2.imencode(".png", img)[1].tofile(str(LOG_DIR / "last_shot.png"))
        except Exception as exc:  # noqa: BLE001
            log.debug("存图失败: %s", exc)

    # ---------- 复盘日志 ----------
    def _write(self, rec: dict) -> None:
        try:
            LOG_DIR.mkdir(exist_ok=True)
            payload = {"t": time.strftime("%H:%M:%S"), "round": self.round_id, **rec}
            with open(LOG_DIR / DECISION_LOG, "a", encoding="utf-8") as fp:
                fp.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except Exception as exc:  # noqa: BLE001
            log.debug("写日志失败: %s", exc)

    def _track_hand(self, snap: Snapshot) -> None:
        """手牌变少 = 我出牌了。记下实际出了什么，好跟建议对照。"""
        if not snap.hand:
            if self.last_hand:
                self._write({"event": "round_end"})
                self.last_hand = []
            return
        if self.last_hand and len(snap.hand) < len(self.last_hand):
            left = Counter(self.last_hand)
            left.subtract(Counter(snap.hand))
            cards = [r for r, n in left.items() for _ in range(max(0, n))]
            if cards:
                # 只认 3 秒内的建议：自由出牌连出两手时，中间没有新的 advise，
                # 直接拿 last_advice 会把上上手的建议记到这一手头上（复盘全是错的）。
                fresh = time.time() - getattr(self, "_advice_at", 0.0) < 3.0
                self._write({
                    "event": "play", "cards": fmt(cards),
                    "advice": self.last_advice.headline()
                    if (self.last_advice and fresh) else None,
                })
        self.last_hand = list(snap.hand)

    # ---------- 状态 ----------
    def build(self, snap: Snapshot) -> GameState:
        landlord = self.landlord if self.landlord is not None else self._guess_landlord(snap)
        st = GameState(my_hand=list(snap.hand), landlord_seat=landlord,
                       first_seat=landlord, counter=dict(snap.counter))
        counts = self._counts(len(snap.hand), snap.counter, landlord) if snap.counter_ok else None
        if counts is not None:
            # 记牌器是游戏自己给的权威数据，只要读到了就以它为准。
            # tracker 的逐手记账会漏记/重复记，累计下来能把一家算成 0 张。
            counted = self._clamp_counts(counts, len(snap.hand), landlord)
            st.counts = self._smooth_counts(counted)
        elif self.tracker.started and self.tracker.counts[0] == len(snap.hand):
            st.counts = self._smooth_counts(
                self._clamp_counts(list(self.tracker.counts), len(snap.hand), landlord))
        else:
            # 记牌器没开（或没读到）时的兜底估算。
            # 关键是**必须按地主座位分配 20 张**：以前一律写 [我, 17, 17]，
            # 我是农民时地主的 20 张被算成 17，DouZero 会以为地主少三张牌，
            # 于是刚选完地主就给出莫名其妙的建议。
            base = list(self.tracker.counts) if self.tracker.started \
                else self._initial_counts(len(snap.hand), landlord)
            st.counts = self._smooth_counts(
                self._clamp_counts(base, len(snap.hand), landlord))
        # 用整局完整历史（含过牌），DouZero 的 LSTM 和 played_cards 都靠它
        if self.tracker.history:
            st.history = [Played(seat, combo) for seat, combo in self.tracker.history]
        else:
            st.history = self._history(snap)

        # 屏幕显示轮到我、桌面上却一张牌都没有 = 上一手已经被两家过掉，这手作废。
        # 补两条过牌记录，让 last_combo() 自然返回 None（自由出牌）。
        # 以前只判「最后出牌的是我自己」，于是「上家出 → 下家过 → 我过 → 上家再出」
        # 这种循环会一直卡在「要不起」——而游戏里你其实可以随便出。
        shown = [v for v in snap.table.values() if v]
        if snap.my_turn and not snap.table_bad:
            owner = st.last_owner()
            if owner == 0:
                # 最后出牌的是我自己，现在又轮到我 —— 说明另外两家都过了，
                # 这一手已经作废，我该自由出牌。
                # 以前只判「桌面全空」，可我自己那手（尤其王炸）在动画期间
                # 还会留在屏幕上，于是 last 一直是我自己的牌，
                # DouZero 就让我去「压」自己的王炸 —— 结果永远是「不出」。
                st.history.append(Played(1, None))
                st.history.append(Played(2, None))
            elif not shown and owner is not None:
                # 桌面已经清空、又轮到我：同理，补两条过牌
                st.history.append(Played((owner + 1) % 3, None))
                st.history.append(Played((owner + 2) % 3, None))
        return st

    def _smooth_counts(self, counts: list[int], need: int = 2) -> list[int]:
        """各家张数连续 need 帧一致才采纳。

        这是「建议一直在变」的最后一个源头：手牌没变、桌面没人出牌，但
        tracker 的逐手记账一抖，推算出来的张数就跳（实测 17,19,17 → 17,14,7
        → 13,20,1），DouZero 的 num_cards_left 跟着跳，它给的答案自然跟着跳。
        张数是慢变量——真出牌才会少，不可能一秒变三次。
        """
        if not hasattr(self, "_counts_stable"):
            self._counts_stable = list(counts)
            self._counts_pending = None
            self._counts_hits = 0
            return self._counts_stable
        if counts == self._counts_stable:
            self._counts_pending = None
            self._counts_hits = 0
            return self._counts_stable
        if counts == self._counts_pending:
            self._counts_hits += 1
        else:
            self._counts_pending = list(counts)
            self._counts_hits = 1
        if self._counts_hits >= need:
            self._counts_stable = list(counts)
            self._counts_pending = None
            self._counts_hits = 0
        return self._counts_stable

    @staticmethod
    def _initial_counts(my_len: int, landlord: int | None) -> list[int]:
        """没有记牌器时的初始张数：地主 20、两个农民 17。

        地主座位已知就按座位分配；未知时按常见布局猜座位 1。
        这一步不能省：算错地主张数，DouZero 对「对手还剩多少」的判断直接偏三张。
        """
        c = [my_len, 17, 17]
        who = landlord if landlord in (0, 1, 2) else (0 if my_len >= 20 else 1)
        if who == 0:
            c[0] = max(my_len, 17)
        else:
            c[who] = 20
            c[3 - who] = 17
        return c

    @staticmethod
    def _clamp_counts(counts: list[int], my_len: int, landlord: int | None = None) -> list[int]:
        """给各家张数兜一道物理约束。

        日志里出现过 [9, 29, 0] 这种——单人 29 张、或者某家 0 张。
        单人上限就是 20（地主），三家加起来不可能超过「54 − 我的手牌」。
        记牌器误读（把空格读成数字）或逐手记账重复扣减都会造出这种数，
        直接喂给模拟会让发牌彻底失真。

        越界时**保留记牌器给的总数**，只按「地主 20 : 农民 17」重新分摊，
        而不是硬截断——硬截断会把误差全压到某一家头上，造出「农民 0 张」。
        """
        total_other = max(0, 54 - my_len)
        c = [max(0, int(v)) for v in counts]
        c[0] = max(0, min(c[0], my_len))
        # 上限按身份分：地主 20、农民 17。这个限制不只是"合理"，还是硬需求——
        # DouZero 的 one_hot 表农民只有 17 格，喂进 18 张它会 IndexError 崩掉。
        lord_seat = landlord if landlord in (1, 2) else (1 if c[1] >= c[2] else 2)
        for seat in (1, 2):
            cap = 20 if seat == lord_seat else 17
            c[seat] = max(0, min(c[seat], cap))
        # 两个对手都该还有牌：真的出完了，这局就结束了，不会再来要建议。
        # 所以出现 0 张一定是记账/记牌器读错，必须重算。
        zero_opp = (c[1] == 0 or c[2] == 0) and my_len >= 3
        bad = (c[1] + c[2]) > total_other or zero_opp
        if not bad:
            return c

        opp = max(0, min(counts[1] + counts[2] if len(counts) > 2 else 0, total_other, 37))
        lord = lord_seat
        other = 3 - lord
        lord_n = int(round(opp * 20 / 37))
        c[lord] = max(0, min(20, lord_n))
        c[other] = max(0, min(17, opp - c[lord]))
        return c

    @staticmethod
    def _fix_impossible_table(snap) -> bool:
        """把桌面上不可能出现的牌剔掉，返回是否剔过。

        一副牌里大王只有一张、每样点数最多四张。如果桌面识别出来的牌
        跟「我手里的牌」加起来超过了这个上限，那一定是把别的牌认错了
        （实测把一对 99 认成「王炸 小王大王」，而我手里正握着大王）。

        不修的话会出两种鬼事：一是让你「要不起」一个根本不存在的王炸；
        二是记牌器推算的剩余张数全错。
        """
        have = Counter(snap.hand)
        cap = {r: (1 if r >= 13 else 4) for r in range(15)}
        dropped = False
        for who, cards in snap.table.items():
            if not cards or who == "我":
                continue
            # 王炸跳过冲突检查：它本来就是最大的一手，谁都压不过。
            # 如果这里把它拆掉，剩下的单张会被当成「能压的牌」，
            # 或者整帧被判成「桌面牌没认全」直接不给建议——
            # 用户看到的就是「被王炸之后没有任何提示」。
            if sorted(cards) == [13, 14]:
                continue
            kept: list[int] = []
            for r in cards:
                limit = max(0, cap.get(r, 4) - have.get(r, 0))
                if limit > kept.count(r):
                    kept.append(r)
                else:
                    dropped = True
                    log.debug("桌面(%s) 的 %s 与我手牌冲突，已剔除", who, RANK_NAMES[r])
            if len(kept) != len(cards):
                snap.table[who] = kept
        return dropped

    @staticmethod
    def _guess_landlord(snap: Snapshot) -> int:
        """认不出地主标记时：20 张牌的人一定是地主，否则按农民算。"""
        return 0 if len(snap.hand) >= 20 else 1

    def _counts(self, my_len: int, counter: dict[int, int],
                landlord: int | None = None) -> list[int]:
        """按记牌器给的「外面还剩几张」推三家张数。

        老算法直接按 20:17 的比例切 opp，等于假设地主和农民出得一样多，一局打到
        中盘能差出五六张（实测：地主还剩 7 张，算成 13 张）。改成「各自起始张数
        减去各自已出的张数」，再用记牌器的总数做最后校正——总数是游戏给的，
        一定准；两家的比例靠本局的出牌记录。
        """
        who = landlord if landlord is not None else self.landlord
        if who is None:
            who = 1
        opp = sum(counter.values())
        counts = [my_len, 0, 0]
        if who == 0:                      # 我是地主：两个农民平分
            counts[1] = opp // 2
            counts[2] = opp - counts[1]
            return counts

        other = 1 if who == 2 else 2
        base = [0, 17, 17]
        base[who] = 20
        played = [0, 0, 0]
        for seat, combo in self.tracker.history:
            if combo is not None:
                played[seat] += combo.size
        lord_left = max(0, base[who] - played[who])
        other_left = max(0, base[other] - played[other])

        total = lord_left + other_left
        if total > 0 and total != opp:
            # 总数必须以记牌器为准（出牌记录会漏手），按比例缩放到 opp。
            counts[who] = int(round(lord_left * opp / total))
            counts[who] = min(counts[who], opp)
            counts[other] = max(0, opp - counts[who])
        elif total > 0:
            counts[who], counts[other] = lord_left, other_left
        else:
            counts[who] = round(opp * 20 / 37)
            counts[other] = max(0, opp - counts[who])
        return counts

    def _history(self, snap: Snapshot) -> list[Played]:
        """场上谁还在亮牌，谁就是最近出的那一手。"""
        order = ["上家", "下家", "我"]
        for name in order:
            cards = snap.table.get(name)
            if not cards:
                continue
            combo = detect(cards)
            if combo is None:
                continue
            combo = self._fix_joker(combo, snap.hand)
            seat = SEATS[name]
            if seat == 0:                      # 是我上一手，说明两家都过了 → 我自由出牌
                return [Played(0, combo), Played(1, None), Played(2, None)]
            return [Played(seat, combo)]
        return []

    @staticmethod
    def _fix_joker(combo: Combo, hand: list[int]):
        """大王只有一张，不可能同时在场上又在我手里。

        大小王靠颜色区分，模板又是一样的灰度图，偶尔会认反——
        撞上了就说明认错了，换成另一张。否则会出现"别人出小王，
        我拿大王却说压不过"这种鬼事。
        """
        if combo.size != 1:
            return combo
        jokers = (CARD_RANK_JOKER_S, CARD_RANK_JOKER_B)
        if combo.main in jokers and combo.main in hand:
            other = CARD_RANK_JOKER_B if combo.main == CARD_RANK_JOKER_S else CARD_RANK_JOKER_S
            if other not in hand:
                return Combo("single", other, (other,))
        return combo

    # ---------- 建议 ----------
    # ---------- 阶段判断 ----------
    @staticmethod
    def phase(snap: Snapshot) -> str:
        """idle=不在牌桌 / bid=叫抢地主 / play=打牌。

        只要满足任意一条就说明地主已经定了、进入打牌阶段：
          - 我手上有 20 张（底牌已经进我手里）
          - 认出了画面上的地主标记
          - 顶部三张底牌已经翻开
          - 已经有人出过牌
        四条都不满足、且我手上 17 张，才是叫牌阶段。

        例外：记牌器不可信（没开道具、或被商店/任务弹窗压住）时，「已出张数」
        这条算式会凭空多出十几张，把还没开局的一帧算成打牌中。这时候只能靠
        手牌张数 / 地主标记 / 底牌这三个证据。
        """
        if not snap.hand:
            return "idle"
        if snap.counter_ok:
            played = 54 - len(snap.hand) - sum(snap.counter.values())
            if played > 0:
                return "play"
        if len(snap.hand) >= 20 or snap.landlord is not None or snap.bottom_shown:
            return "play"
        if len(snap.hand) <= 17:
            return "bid"
        return "play"

    def bid_advice(self, snap: Snapshot) -> tuple[str, str]:
        """叫地主建议：牌力分 + 拆分手数。"""
        from .split import bid_score, hands_left

        score = bid_score(snap.hand)
        moves = hands_left(snap.hand)
        cnt = Counter(snap.hand)
        notes: list[str] = []
        if cnt[14] and cnt[13]:
            notes.append("王炸")
        elif cnt[14] or cnt[13]:
            notes.append("有王")
        if cnt[12]:
            notes.append(f"{cnt[12]} 个 2")
        bombs = sum(1 for r in range(13) if cnt[r] == 4)
        if bombs:
            notes.append(f"{bombs} 个炸弹")
        detail = f"牌力 {score:.1f} · {moves} 手能走完" + (f" · {'+'.join(notes)}" if notes else "")
        if score >= 7:
            verdict = "叫地主"
        elif score >= 4.5:
            verdict = "可以叫"
        else:
            verdict = "不叫"
        return verdict, detail

    def _douzero_advice(self, st: GameState) -> Advice | None:
        """完全由 DouZero 决定出什么，不掺任何规则。

        （曾经在能一手走完时强制直出、对手剩 1-2 张时强制压制、
        自由出牌时屏蔽炸弹——都删了。这些干预会把模型的选择改掉，
        用户要的是模型本身的判断。）
        """
        last = st.last_combo()
        best, rate, ranking, pairs = self.douzero.decide(st)
        # 「压不过」由 DouZero 自己的动作表判断：除了「不出」没有任何出牌动作，
        # 就是真的压不过。不再自己用 combos_beating 判一遍。
        cannot = last is not None and all(lb == "不出" for lb, _ in ranking)

        if best is None:
            owner = st.last_owner()
            if cannot:
                why = f"手上没有能压过「{last.text()}」的牌"
            elif owner is not None and side(owner, st.landlord_seat) == side(0, st.landlord_seat):
                why = f"队友出的「{last.text() if last else ''}」，不抢"
            else:
                why = "这手让过"
        else:
            why = "DouZero 的最优手"
        return Advice(best, rate, f"{why}（{self.engine} 评分 {rate:.2f}）",
                      ranking, cannot)

    # ---------- 建议 ----------
    def advise(self, snap: Snapshot | None = None, samples: int = 60) -> tuple[Advice | None, GameState]:
        """决策只走 DouZero。

        原来这里在 DouZero 失败时静默退回 PIMC。那个降级有两个坏处：
        一是把「模型没跑起来」这件事藏成一行 warning，界面看起来还在工作，
        用户以为是 DouZero 在给建议其实一直是 PIMC；
        二是 PIMC 的强度和对局观跟 DouZero 完全不同，混着用根本没法复盘。
        现在失败就是失败，界面会显示「重算中」，不再拿另一套逻辑顶替。
        """
        snap = snap or self.snapshot()
        st = self.build(snap)
        if not st.my_hand:
            return None, st
        if self.douzero is None:
            log.error("DouZero 未加载，无法给建议：检查 douzero_src/baselines/douzero_WP/ 下三个 .ckpt")
            return None, st
        # 手牌只会在两种情况下变多：开了新一局、或者地主拿了底牌 17→20。
        # 这期间常有一两帧只认出 18/19 张（底牌动画还没画完），
        # 拿这种半截手牌去算，建议就跟实际对不上——也就是「刚选完地主乱提示」。
        # 先空一帧，等下一帧张数稳定了再算。
        prev_len = self._advice_len
        self._advice_len = len(st.my_hand)
        if prev_len is not None and len(st.my_hand) > prev_len:
            log.debug("手牌从 %s 涨到 %s 张，等这一帧过去再算", prev_len, len(st.my_hand))
            return None, st
        try:
            adv = self._douzero_advice(st)
        except Exception as exc:  # noqa: BLE001
            log.error("DouZero 推理失败：%s: %s", type(exc).__name__, exc, exc_info=True)
            return None, st
        if adv is None:
            return None, st
        self.last_advice = adv
        self._advice_at = time.time()
        last = st.last_combo()
        self._write({
            "event": "advice",
            "hand": fmt(snap.hand),
            "counts": st.counts,
            "landlord": st.landlord_seat,
            "last": last.text() if last else None,
            # 谁出的这一手：复盘时「不出」到底是配合队友还是真的压不过，
            # 全看这一列。之前只记牌型不记座位，每次都得靠猜。
            "owner": st.last_owner() if last is not None else None,
            # 最近几手的完整顺序。复盘时经常需要对「当时前面发生过什么」，
            # 只记最后一手根本没法判断某个建议是配合还是失误。
            "seq": [f"{p.seat}:{p.combo.short() if p.combo is not None else '过'}"
                    for p in st.history[-8:]],
            "pick": adv.headline(),
            "win": round(adv.winrate, 3),
            "ranking": [[t, round(v, 3)] for t, v in adv.ranking[:6]],
        })
        return adv, st

    def describe(self, snap: Snapshot, st: GameState) -> str:
        role = "地主" if side(0, st.landlord_seat) == "landlord" else "农民"
        last = st.last_combo()
        tail = f"要压 {last.text()}" if last else "自由出牌"
        return (f"{role} · 剩 {len(snap.hand)} 张 · 各家 {st.counts} · "
                f"{tail} · 外面 {sum(snap.counter.values())} 张")
