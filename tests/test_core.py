"""核心引擎自检：牌型、生成、拆分、模拟性能。

    python tests\\test_core.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ddzcore.cards import fmt, parse                     # noqa: E402
from ddzcore.combo import beats, detect                  # noqa: E402
from ddzcore.gen import all_combos, combos_beating       # noqa: E402
from ddzcore.search import suggest                       # noqa: E402
from ddzcore.split import best_split, hands_left         # noqa: E402
from ddzcore.state import GameState                      # noqa: E402

FAIL = 0


def check(name: str, got, want) -> None:
    global FAIL
    if got != want:
        FAIL += 1
        print(f"  [x] {name}: got={got!r} want={want!r}")
    else:
        print(f"  [v] {name}")


def test_detect() -> None:
    print("\n== 牌型识别 ==")
    cases = [
        ("3", "single", 0),
        ("33", "pair", 0),
        ("333", "trio", 0),
        ("3334", "trio_single", 0),
        ("33344", "trio_pair", 0),
        ("34567", "straight", 4),
        ("334455", "pair_straight", 2),
        ("333444", "plane", 1),
        ("33344456", "plane_single", 1),
        ("3334445566", "plane_pair", 1),
        ("3333", "bomb", 0),
        ("小王大王", "rocket", 14),
        ("333344", "four_two", 0),
        ("33334455", "four_two_pair", 0),
    ]
    for text, kind, main in cases:
        m = detect(parse(text))
        check(f"{text} -> {kind}", (m.kind, m.main) if m else None, (kind, main))

    bad = ["3456", "3344", "3334445", "2 3 4 5 6", "33 44 55 66 7"]
    for text in bad:
        check(f"{text} 非法", detect(parse(text)), None)


def test_compare() -> None:
    print("\n== 大小比较 ==")
    a, b = detect(parse("44")), detect(parse("33"))
    check("44 > 33", beats(a, b), True)
    check("33 不压 44", beats(b, a), False)
    check("炸弹压对子", beats(detect(parse("3333")), a), True)
    check("王炸最大", beats(detect(parse("小王大王")), detect(parse("2222"))), True)
    check("顺子长度不同不能压",
          beats(detect(parse("456789")), detect(parse("34567"))), False)


def test_gen() -> None:
    print("\n== 动作生成 ==")
    hand = parse("3344556677 89 10JQKA2 2 小王 大王")
    moves = all_combos(hand)
    kinds = {m.kind for m in moves}
    check("能生成顺子", "straight" in kinds, True)
    check("能生成连对", "pair_straight" in kinds, True)
    check("能生成王炸", "rocket" in kinds, True)
    # 每个动作都必须能被 detect 反解回同样的牌型
    bad_moves = [m for m in moves if detect(m.cards) is None]
    check("所有动作可反解", len(bad_moves), 0)
    # 生成的动作不能超出手里有的牌
    from collections import Counter
    cnt = Counter(hand)
    over = [m for m in moves if any(m.cards.count(r) > cnt[r] for r in set(m.cards))]
    check("动作不超出手牌", len(over), 0)


def test_split() -> None:
    print("\n== 手牌拆分 ==")
    cases = [
        ("3344556677 89", 2),
        ("333444555", 1),
        ("3 4 5 6 7 8 9 10 J", 1),
        ("34567 小王 大王 2222", 2),
    ]
    for text, want in cases:
        hand = parse(text)
        plan = best_split(hand)
        check(f"{text} 手数={len(plan)}", len(plan), want)
        flat = sorted(c for m in plan for c in m.cards)
        check(f"{text} 拆分不丢牌", flat, sorted(hand))


def test_suggest() -> None:
    print("\n== 出牌建议 ==")
    st = GameState(my_hand=parse("3 3 4 5 6 7 8 9 10 J Q K A 2 2 小王"),
                   landlord_seat=0, counts=[17, 17, 17])
    t0 = time.perf_counter()
    adv = suggest(st, samples=40, seed=1)
    dt = time.perf_counter() - t0
    print(f"  自由出牌建议: {adv.headline()}  {adv.winrate:.0%}  {dt * 1000:.0f}ms")
    check("建议耗时 < 3s", dt < 3.0, True)
    check("有备选排序", len(adv.ranking) > 0, True)

    st2 = GameState(my_hand=parse("3 4 5 6 7 8 9 10 J Q K A 2 2 小王"),
                    landlord_seat=1, counts=[14, 15, 12])
    st2.push(2, parse("88"))
    t0 = time.perf_counter()
    adv2 = suggest(st2, samples=40, seed=2)
    dt = time.perf_counter() - t0
    print(f"  跟牌建议: {adv2.headline()}  {adv2.winrate:.0%}  {dt * 1000:.0f}ms")
    check("跟牌耗时 < 3s", dt < 3.0, True)


def test_finish() -> None:
    print("\n== 一手走完 ==")
    st = GameState(my_hand=parse("34567"), landlord_seat=0, counts=[5, 17, 17])
    adv = suggest(st, samples=8, seed=3)
    check("检测到一手走完", adv.combo is not None and adv.combo.size == 5, True)


def main() -> int:
    test_detect()
    test_compare()
    test_gen()
    test_split()
    test_suggest()
    test_finish()
    print(f"\n{'全部通过' if FAIL == 0 else f'{FAIL} 项失败'}")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
