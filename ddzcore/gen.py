"""合法动作枚举。

按牌型枚举而非幂集：同一 (kind, main, size) 只保留一个代表，
翅膀优先挑"最不心疼"的散牌，最后用 detect() 回验剔除自相矛盾的动作。
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache

from .cards import CHAIN_MAX, JOKER_BIG, JOKER_SMALL
from .combo import Combo, beats, detect, sort_key

# 拆牌代价：散牌最适合当翅膀，炸弹最不适合
_WING_COST = {1: 0, 2: 3, 3: 6, 4: 11}


def _wing_cost(cnt: Counter, r: int) -> int:
    if r >= JOKER_SMALL:
        return 9
    return _WING_COST.get(cnt[r], 12)


def _pick_singles(cnt: Counter, exclude: set[int], k: int) -> list[int] | None:
    pool: list[int] = []
    for r in sorted((r for r in cnt if r not in exclude),
                    key=lambda x: (_wing_cost(cnt, x), x)):
        pool.extend([r] * cnt[r])
    return sorted(pool[:k]) if len(pool) >= k else None


def _pick_pairs(cnt: Counter, exclude: set[int], k: int) -> list[int] | None:
    ranks = sorted((r for r in cnt if r not in exclude and cnt[r] >= 2),
                   key=lambda x: (_wing_cost(cnt, x), x))
    chosen: list[int] = []
    for r in ranks:
        take = min(cnt[r] // 2, k - len(chosen))
        chosen.extend([r] * take)
        if len(chosen) >= k:
            break
    if len(chosen) < k:
        return None
    return sorted([r for r in chosen for _ in range(2)])


def _all_singles(cnt: Counter, exclude: set[int], k: int) -> list[list[int]]:
    """枚举 k 张单牌翅膀的所有组合（DouZero 的动作空间就是这么细的）。"""
    from itertools import combinations_with_replacement

    ranks = sorted(r for r in cnt if r not in exclude)
    out: list[list[int]] = []
    for combo in combinations_with_replacement(ranks, k):
        need = Counter(combo)
        if all(need[r] <= cnt[r] for r in need):
            out.append(sorted(combo))
    return out


def _all_pairs(cnt: Counter, exclude: set[int], k: int) -> list[list[int]]:
    """枚举 k 个对子翅膀的所有组合。"""
    ranks = [r for r in sorted(cnt) if r not in exclude and cnt[r] >= 2]
    out: list[list[int]] = []

    def walk(start: int, chosen: list[int]) -> None:
        if len(chosen) == k:
            out.append(sorted(r for r in chosen for _ in range(2)))
            return
        for i in range(start, len(ranks)):
            r = ranks[i]
            for take in range(min(cnt[r] // 2, k - len(chosen)), 0, -1):
                walk(i + 1, chosen + [r] * take)

    walk(0, [])
    return out


def _chain_runs(cnt: Counter, need: int) -> list[list[int]]:
    """返回所有连续段（rank 数量 >= need，且不超过 A）。"""
    body = [r for r in sorted(cnt) if r <= CHAIN_MAX and cnt[r] >= need]
    out: list[list[int]] = []
    for r in body:
        if out and r == out[-1][-1] + 1:
            out[-1].append(r)
        else:
            out.append([r])
    return out


@lru_cache(maxsize=4096)
def _all_combos_cached(hand: tuple[int, ...], exhaustive: bool = False) -> tuple[Combo, ...]:
    cnt = Counter(hand)
    ranks = sorted(cnt)
    out: list[Combo] = []

    for r in ranks:
        c = cnt[r]
        if c >= 1:
            out.append(Combo("single", r, (r,)))
        if c >= 2:
            out.append(Combo("pair", r, (r, r)))
        if c >= 3:
            out.append(Combo("trio", r, (r, r, r)))
        if c >= 4:
            out.append(Combo("bomb", r, (r, r, r, r)))

    if cnt.get(JOKER_SMALL) and cnt.get(JOKER_BIG):
        out.append(Combo("rocket", JOKER_BIG, (JOKER_SMALL, JOKER_BIG)))

    for r in ranks:
        if cnt[r] < 3:
            continue
        body = (r, r, r)
        if exhaustive:
            for w in _all_singles(cnt, {r}, 1):
                out.append(Combo("trio_single", r, tuple(sorted(body + tuple(w)))))
            for w in _all_pairs(cnt, {r}, 1):
                out.append(Combo("trio_pair", r, tuple(sorted(body + tuple(w)))))
        else:
            w1 = _pick_singles(cnt, {r}, 1)
            if w1:
                out.append(Combo("trio_single", r, tuple(sorted(body + tuple(w1)))))
            w2 = _pick_pairs(cnt, {r}, 1)
            if w2:
                out.append(Combo("trio_pair", r, tuple(sorted(body + tuple(w2)))))

    for r in ranks:
        if cnt[r] < 4:
            continue
        body = (r, r, r, r)
        if exhaustive:
            for w in _all_singles(cnt, {r}, 2):
                out.append(Combo("four_two", r, tuple(sorted(body + tuple(w)))))
            for w in _all_pairs(cnt, {r}, 2):
                out.append(Combo("four_two_pair", r, tuple(sorted(body + tuple(w)))))
        else:
            w1 = _pick_singles(cnt, {r}, 2)
            if w1:
                out.append(Combo("four_two", r, tuple(sorted(body + tuple(w1)))))
            w2 = _pick_pairs(cnt, {r}, 2)
            if w2:
                out.append(Combo("four_two_pair", r, tuple(sorted(body + tuple(w2)))))

    for run in _chain_runs(cnt, 1):
        for length in range(5, len(run) + 1):
            for s in range(len(run) - length + 1):
                chain = run[s:s + length]
                out.append(Combo("straight", chain[-1], tuple(chain)))

    for run in _chain_runs(cnt, 2):
        for length in range(3, len(run) + 1):
            for s in range(len(run) - length + 1):
                chain = run[s:s + length]
                out.append(Combo("pair_straight", chain[-1],
                                 tuple(r for r in chain for _ in range(2))))

    for run in _chain_runs(cnt, 3):
        for length in range(2, len(run) + 1):
            for s in range(len(run) - length + 1):
                chain = run[s:s + length]
                triple = tuple(r for r in chain for _ in range(3))
                out.append(Combo("plane", chain[-1], triple))
                if exhaustive:
                    for w in _all_singles(cnt, set(chain), length):
                        out.append(Combo("plane_single", chain[-1],
                                         tuple(sorted(triple + tuple(w)))))
                    for w in _all_pairs(cnt, set(chain), length):
                        out.append(Combo("plane_pair", chain[-1],
                                         tuple(sorted(triple + tuple(w)))))
                    continue
                w1 = _pick_singles(cnt, set(chain), length)
                if w1:
                    out.append(Combo("plane_single", chain[-1],
                                     tuple(sorted(triple + tuple(w1)))))
                w2 = _pick_pairs(cnt, set(chain), length)
                if w2:
                    out.append(Combo("plane_pair", chain[-1],
                                     tuple(sorted(triple + tuple(w2)))))

    seen: dict[object, Combo] = {}
    for m in out:
        parsed = detect(m.cards)
        if parsed is None or parsed.key() != m.key():
            continue          # 自相矛盾的动作直接丢弃
        # 精简模式下同一 (kind, main, size) 只留一个代表；
        # 穷举模式下带牌不同也算不同动作，不能合并
        key: object = m.cards if exhaustive else m.key()
        seen.setdefault(key, m)
    return tuple(sorted(seen.values(), key=sort_key))


def all_combos(hand, exhaustive: bool = False) -> list[Combo]:
    """手牌能打出的所有牌型（不考虑上一手）。

    exhaustive=True 时把三带一/三带二/四带二的带牌也全部枚举——
    DouZero 的动作空间就是这粒度，喂精简版会让它在一个残缺的菜单里点菜。
    """
    return list(_all_combos_cached(tuple(sorted(hand)), exhaustive))


def combos_beating(hand, last: Combo | None, exhaustive: bool = False) -> list[Combo]:
    """当前能压过 last 的全部动作；last=None 表示自由出牌。"""
    if last is None:
        return all_combos(hand, exhaustive)
    out: list[Combo] = []
    for m in all_combos(hand, exhaustive):
        if beats(m, last):
            out.append(m)
    return out


def find_finish(hand, last: Combo | None) -> Combo | None:
    """一手走完的牌；没有则 None。"""
    for m in combos_beating(hand, last):
        if m.size == len(hand):
            return m
    return None


def cheapest_beat(hand, last: Combo) -> Combo | None:
    """压过 last 代价最小的一手（同牌型优先、点数最小、不轻易动炸弹）。"""
    cands = combos_beating(hand, last)
    if not cands:
        return None
    plain = [m for m in cands if m.kind == last.kind and m.size == last.size]
    if plain:
        return min(plain, key=lambda m: m.main)
    bombs = [m for m in cands if m.is_bomb]
    if bombs:
        return min(bombs, key=lambda m: (m.kind == "rocket", m.main))
    return None
