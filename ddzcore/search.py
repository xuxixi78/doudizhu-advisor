"""出牌建议：PIMC（完全信息蒙特卡洛）。

思路：外面还剩哪些牌是已知的（记牌器），只是不知道在谁手上。
那就把剩余牌随机分给两个对手若干次，每次用"完全信息"的规则模拟到结束，
统计每个候选出法的胜率。所有候选共用同一批随机发牌（共同随机数），
否则不同候选之间的差异会被发牌噪声淹没。
"""
from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, field

from .cards import RANK_NAMES
from .combo import KIND_NAMES, Combo
from .gen import combos_beating
from .policy import choose as policy_choose
from .split import best_split
from .state import GameState, is_teammate, side
from .tactics import FastHand, fast_beat

MAX_CANDIDATES = 8
ROLLOUT_LIMIT = 300          # 单次模拟最多走多少步，防死循环
OPP_LOW_CARDS = 2            # 对手剩这么少时，开始防单张
BOMB_PENALTY = 0.45          # 没到残局就扔炸弹，扣分
BREAK_BOMB_PENALTY = 0.30    # 拆炸弹当普通牌打，扣分


@dataclass
class Advice:
    combo: Combo | None
    winrate: float
    reason: str
    ranking: list[tuple[str, float]] = field(default_factory=list)
    cannot: bool = False          # 压不动（手上没有任何能压过的牌）

    def headline(self) -> str:
        if self.combo is None:
            return "要不起" if self.cannot else "不出"
        return f"{KIND_NAMES[self.combo.kind]} {self.combo.short()}"


# ---------------- 模拟 ----------------

def _deal(unseen: dict[int, int], n1: int, n2: int, rng: random.Random,
          constraints: list[tuple[int, Combo]] | None = None) -> tuple[list[int], list[int]]:
    """随机发牌。constraints 是「某人当时压不住某手牌」——发出来能压过的就是矛盾，重发。"""
    need = n1 + n2
    fallback: tuple[list[int], list[int]] | None = None
    for _ in range(10):
        pool = [r for r, k in unseen.items() for _ in range(k)]
        rng.shuffle(pool)
        if len(pool) < need:
            return pool[:n1], pool[n1:]
        d1, d2 = pool[:n1], pool[n1:need]
        if fallback is None:
            fallback = (d1, d2)
        if not constraints or _fits(d1, d2, constraints):
            return d1, d2
    return fallback or (d1, d2)


def _fits(d1: list[int], d2: list[int], constraints: list[tuple[int, Combo]]) -> bool:
    """发出来的牌不能跟已知的过牌矛盾。"""
    for seat, last in constraints:
        cards = d1 if seat == 1 else d2
        if fast_beat(cards, last) is not None:
            return False
    return True


def _run(hands: dict[int, FastHand], turn: int, last: Combo | None,
         owner: int | None, landlord: int) -> int | None:
    for _ in range(ROLLOUT_LIMIT):
        h = hands[turn]
        if h.total == 0:
            return turn
        combo = policy_choose(h, turn, last, owner, hands, landlord)
        if combo is None:
            turn = (turn + 1) % 3
            continue
        h.remove(combo)
        last, owner = combo, turn
        if h.total == 0:
            return turn
        turn = (turn + 1) % 3
    return None


def _playout(my_hand, cand: Combo | None, last: Combo | None, owner: int | None,
             deal: tuple[list[int], list[int]], landlord: int) -> int | None:
    hands = {0: FastHand(my_hand), 1: FastHand(deal[0]), 2: FastHand(deal[1])}
    turn = 1
    if cand is not None:
        hands[0].remove(cand)
        if hands[0].total == 0:
            return 0
        last, owner, turn = cand, 0, 1
    return _run(hands, turn, last, owner, landlord)


# ---------------- 候选与评估 ----------------

def _candidate_list(state: GameState, last: Combo | None) -> list[Combo | None]:
    hand = state.my_hand
    if last is None:
        plan = best_split(hand)
        cands: list[Combo | None] = list(plan)
        for m in combos_beating(hand, None):
            if m.kind in ("straight", "pair_straight", "plane", "plane_single", "plane_pair"):
                cands.append(m)
    else:
        cands = list(combos_beating(hand, last))
        if not cands:
            return [None]
        cands.append(None)
        cands.sort(key=lambda m: (m is None, m.is_bomb, m.size, m.main) if m else (True, False, 0, 0))
    uniq: list[Combo | None] = []
    seen = set()
    for m in cands:
        k = "pass" if m is None else m.key()
        if k in seen:
            continue
        seen.add(k)
        uniq.append(m)
    return uniq[:MAX_CANDIDATES]


def _prior(state: GameState, cand: Combo | None) -> float:
    """策略先验：蒙特卡洛在"该不该扔炸弹"这类事上不可靠，用规则把它按下去。"""
    if cand is None:
        return 0.0
    bonus = 0.0
    before = Counter(state.my_hand)
    for r in {r for r in before if before[r] == 4}:
        used = cand.cards.count(r)
        bonus -= {1: 0.05, 2: 0.10, 3: 0.18, 4: 0.30}.get(used, 0.0)
    last = state.last_combo()
    enemies = [s for s in (1, 2)
               if side(s, state.landlord_seat) != side(0, state.landlord_seat)]
    enemy_min = min((state.counts[s] for s in enemies), default=99)
    if cand.is_bomb and (last is None or not last.is_bomb) and enemy_min > 3:
        bonus -= BOMB_PENALTY
    if cand.size == len(state.my_hand):
        bonus += 0.2
    return bonus


def suggest(state: GameState, samples: int = 60, seed: int | None = None,
            constraints: list[tuple[int, Combo]] | None = None) -> Advice:
    hand = list(state.my_hand)
    if not hand:
        return Advice(None, 0.0, "没有手牌")
    last = state.last_combo()
    owner = state.last_owner() if last is not None else None

    unseen = state.unseen()
    cands = _candidate_list(state, last)
    cannot = last is not None and not [m for m in combos_beating(hand, last)]

    rng = random.Random(seed)
    deals = [_deal(unseen, state.counts[1], state.counts[2], rng, constraints)
             for _ in range(samples)]

    my_side = side(0, state.landlord_seat)
    scores: list[tuple[Combo | None, float, float]] = []     # (候选, 原始胜率, 排序分)
    for cand in cands:
        wins = 0
        for deal in deals:
            winner = _playout(hand, cand, last, owner, deal, state.landlord_seat)
            if winner is not None and side(winner, state.landlord_seat) == my_side:
                wins += 1
        rate = wins / max(1, len(deals))
        scores.append((cand, rate, rate + _prior(state, cand)))

    scores.sort(key=lambda x: -x[2])
    best, rate, _ = scores[0]
    ranking = [("不出" if m is None else m.text(), r) for m, r, _ in scores]
    reason = _explain(state, best, last, rate, cannot)
    return Advice(best, rate, reason, ranking, cannot)


def _explain(state: GameState, best: Combo | None, last: Combo | None,
             rate: float, cannot: bool = False) -> str:
    if best is None:
        if cannot:
            return f"手上没有能压过「{last.text()}」的牌，只能过" if last else "只能过"
        parts = ["这手先让过"]
        if last is not None:
            plain = [m for m in combos_beating(state.my_hand, last) if not m.is_bomb]
            bombs = [m for m in combos_beating(state.my_hand, last) if m.is_bomb]
            if plain:
                cheap = min(plain, key=lambda m: (m.size, m.main))
                parts.append(f"能压的最小是「{cheap.short()}」，但不值得用它换牌权")
            elif bombs:
                parts.append(f"只有「{bombs[0].short()}」能压，炸弹留着等关键手")
        return "；".join(parts) + f"（局部胜率 {rate:.0%}）"
    parts: list[str] = []
    if best.is_bomb:
        parts.append("炸弹出场抢牌权")
    if last is None:
        parts.append("自由出牌，先走这手最省手数")
    else:
        others = [m for m in combos_beating(state.my_hand, last) if not m.is_bomb]
        if others and best.key() == min(others, key=lambda m: (m.size, m.main)).key():
            parts.append("用最小的牌压住，省大牌")
    enemy_low = [i for i in (1, 2)
                 if side(i, state.landlord_seat) != side(0, state.landlord_seat)
                 and state.counts[i] <= 2]
    if enemy_low:
        parts.append("对手只剩 " + "/".join(str(state.counts[i]) for i in enemy_low) + " 张，别放小牌")
    if not parts:
        parts.append("综合手数与牌权的最优解")
    return "；".join(parts) + f"（局部胜率 {rate:.0%}）"


def unseen_pretty(state: GameState) -> str:
    left = state.unseen()
    if not left:
        return "（全部出完）"
    return " ".join(f"{RANK_NAMES[r]}×{left[r]}" for r in sorted(left))
