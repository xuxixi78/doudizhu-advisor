"""牌型识别与大小比较。

约定：
    Combo.kind   牌型标识
    Combo.main   比大小用的主点数（顺子类取最大那张；带牌型取主体点数）
    Combo.cards  实际打出的 rank 元组（升序）
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from .cards import CHAIN_MAX, JOKER_BIG, JOKER_SMALL, RANK_NAMES

KIND_NAMES: dict[str, str] = {
    "single": "单张", "pair": "对子", "trio": "三张",
    "trio_single": "三带一", "trio_pair": "三带二",
    "straight": "顺子", "pair_straight": "连对",
    "plane": "飞机", "plane_single": "飞机带单", "plane_pair": "飞机带对",
    "four_two": "四带二", "four_two_pair": "四带两对",
    "bomb": "炸弹", "rocket": "王炸",
}

KIND_ORDER: tuple[str, ...] = (
    "single", "pair", "trio", "trio_single", "trio_pair", "straight",
    "pair_straight", "plane", "plane_single", "plane_pair",
    "four_two", "four_two_pair", "bomb", "rocket",
)
_KIND_RANK = {k: i for i, k in enumerate(KIND_ORDER)}

# 这些牌型的 main 不直观，展示时显式标出
_MAIN_HINT = {"trio_single", "trio_pair", "plane_single", "plane_pair",
              "four_two", "four_two_pair"}


@dataclass(frozen=True, slots=True)
class Combo:
    kind: str
    main: int
    cards: tuple[int, ...]

    @property
    def size(self) -> int:
        return len(self.cards)

    @property
    def is_bomb(self) -> bool:
        return self.kind in ("bomb", "rocket")

    def text(self) -> str:
        body = " ".join(RANK_NAMES[r] for r in self.cards)
        hint = f"(主{RANK_NAMES[self.main]})" if self.kind in _MAIN_HINT else ""
        return f"{KIND_NAMES[self.kind]}{hint}[{body}]"

    def short(self) -> str:
        return " ".join(RANK_NAMES[r] for r in self.cards)

    def key(self) -> tuple[str, int, int]:
        return (self.kind, self.main, self.size)


def consecutive(run) -> bool:
    return all(b - a == 1 for a, b in zip(run, run[1:]))


def runs(ranks) -> list[list[int]]:
    """把升序 rank 切成极大连续段。"""
    out: list[list[int]] = []
    for r in sorted(ranks):
        if out and r == out[-1][-1] + 1:
            out[-1].append(r)
        else:
            out.append([r])
    return out


def _plane_combo(cnt: Counter, n: int) -> Combo | None:
    """飞机（纯机 / 带单 / 带对）。主体必须连续且不超过 A。"""
    body = [r for r in sorted(cnt) if cnt[r] >= 3 and r <= CHAIN_MAX]
    for run in runs(body):
        length = len(run)
        for m in range(length, 1, -1):
            for start in range(length - m + 1):
                chain = run[start:start + m]
                left = Counter(cnt)
                for r in chain:
                    left[r] -= 3
                if any(v < 0 for v in left.values()):
                    continue
                left = +left
                rest = n - 3 * m
                triple = tuple(r for r in chain for _ in range(3))
                if rest == 0 and sum(left.values()) == 0:
                    return Combo("plane", chain[-1], tuple(sorted(triple)))
                if rest == m and sum(left.values()) == m:
                    wings = tuple(r for r in left.elements())
                    return Combo("plane_single", chain[-1], tuple(sorted(triple + wings)))
                if rest == 2 * m and sum(left.values()) == 2 * m \
                        and all(v % 2 == 0 for v in left.values()):
                    wings = tuple(r for r in left.elements())
                    return Combo("plane_pair", chain[-1], tuple(sorted(triple + wings)))
    return None


def detect(cards) -> Combo | None:
    """识别一手牌；非法牌型返回 None。"""
    cards = tuple(sorted(cards))
    n = len(cards)
    if n == 0:
        return None
    cnt = Counter(cards)
    uniq = sorted(cnt)
    vals = sorted(cnt.values())

    if n == 2 and set(cards) == {JOKER_SMALL, JOKER_BIG}:
        return Combo("rocket", JOKER_BIG, cards)
    if n == 4 and len(cnt) == 1:
        return Combo("bomb", uniq[0], cards)
    if n == 1:
        return Combo("single", cards[0], cards)
    if n == 2 and len(cnt) == 1:
        return Combo("pair", uniq[0], cards)
    if n == 3 and len(cnt) == 1:
        return Combo("trio", uniq[0], cards)
    if n == 4 and vals == [1, 3]:
        return Combo("trio_single", next(r for r in uniq if cnt[r] == 3), cards)
    if n == 5 and vals == [2, 3]:
        return Combo("trio_pair", next(r for r in uniq if cnt[r] == 3), cards)

    if n >= 5 and len(cnt) == n and uniq[-1] <= CHAIN_MAX and consecutive(uniq):
        return Combo("straight", uniq[-1], cards)
    if n >= 6 and n % 2 == 0 and all(v == 2 for v in vals) \
            and uniq[-1] <= CHAIN_MAX and consecutive(uniq):
        return Combo("pair_straight", uniq[-1], cards)
    if n >= 6 and n % 3 == 0 and all(v == 3 for v in vals) \
            and uniq[-1] <= CHAIN_MAX and consecutive(uniq):
        return Combo("plane", uniq[-1], cards)

    quads = [r for r in uniq if cnt[r] == 4]
    if n == 6 and len(quads) == 1:
        return Combo("four_two", quads[0], cards)
    if n == 8 and len(quads) == 1:
        rest = Counter({r: cnt[r] for r in uniq if r != quads[0]})
        if rest and all(v % 2 == 0 for v in rest.values()):
            return Combo("four_two_pair", quads[0], cards)

    return _plane_combo(cnt, n)


def beats(m: Combo, other: Combo | None) -> bool:
    """m 能否压过 other；other=None 表示自由出牌。"""
    if other is None:
        return True
    if m.kind == "rocket":
        return True
    if other.kind == "rocket":
        return False
    if m.kind == "bomb" and other.kind != "bomb":
        return True
    if other.kind == "bomb" and m.kind != "bomb":
        return False
    if m.kind != other.kind or m.size != other.size:
        return False
    return m.main > other.main


def sort_key(m: Combo) -> tuple[int, int, int]:
    return (_KIND_RANK[m.kind], m.main, m.size)


def is_bomb(m: Combo | None) -> bool:
    return bool(m) and m.is_bomb
