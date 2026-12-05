"""强度自测：让 PIMC 决策的一方对上纯贪心的一方，看胜率。

    python tools\\bench.py --games 20 --samples 40

只用于验证引擎能打，不是严格评测（对手模型固定、没有叫地主博弈）。
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ddzcore.cards import FULL_DECK                        # noqa: E402
from ddzcore.combo import Combo                            # noqa: E402
from ddzcore.policy import choose as policy_choose          # noqa: E402
from ddzcore.search import suggest                         # noqa: E402
from ddzcore.state import GameState, Played, side          # noqa: E402
from ddzcore.tactics import FastHand, fast_beat            # noqa: E402


def deal(rng: random.Random) -> tuple[list[list[int]], int]:
    deck = list(FULL_DECK)
    rng.shuffle(deck)
    hands = [deck[0:17], deck[17:34], deck[34:51]]
    landlord = rng.randrange(3)
    hands[landlord] = hands[landlord] + deck[51:54]
    return hands, landlord


def build_state(hands, history, counts, seat: int, landlord: int) -> GameState:
    st = GameState(my_hand=list(hands[seat]), landlord_seat=landlord, counts=list(counts))
    st.history = list(history)
    return st


def greedy_turn(hand: FastHand, last: Combo | None, owner: int | None,
                seat: int, landlord: int, hands: dict[int, FastHand]) -> Combo | None:
    """陪练：用通用策略（含农民配合四条），比最小压制更接近真人。"""
    return policy_choose(hand, seat, last, owner, hands, landlord)


def play(seed: int, smart_seat: int, samples: int,
         advisor=None) -> tuple[int, int, int]:
    rng = random.Random(seed)
    hands, landlord = deal(rng)
    fast = [FastHand(h) for h in hands]
    counts = [len(h) for h in hands]
    history: list[Played] = []
    turn = landlord
    last: Combo | None = None
    owner: int | None = None
    moves = 0

    def smart_pick(st):
        if advisor is not None:
            best, *_ = advisor.decide(st)
            return best
        return suggest(st, samples=samples, seed=seed * 97 + moves).combo

    for _ in range(400):
        if fast[turn].total == 0:
            return turn, moves, landlord
        smart = turn == smart_seat
        if last is None or owner == turn:
            if smart:
                st = build_state(hands, history, counts, turn, landlord)
                combo = smart_pick(st) or fast[turn].play_free()
            else:
                combo = policy_choose(fast[turn], turn, last, owner, fast, landlord)
        else:
            if smart:
                st = build_state(hands, history, counts, turn, landlord)
                combo = smart_pick(st)
            else:
                combo = policy_choose(fast[turn], turn, last, owner, fast, landlord)
        moves += 1
        if combo is None:
            history.append(Played(turn, None))
            turn = (turn + 1) % 3
            continue
        fast[turn].remove(combo)
        counts[turn] = fast[turn].total
        hands[turn] = list(fast[turn].cards())
        history.append(Played(turn, combo))
        last, owner = combo, turn
        if fast[turn].total == 0:
            return turn, moves, landlord
        turn = (turn + 1) % 3
    return -1, moves, landlord


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--samples", type=int, default=40)
    ap.add_argument("--seat", type=int, default=None, help="智能方固定座位，默认轮流")
    ap.add_argument("--engine", default="pimc", choices=["pimc", "douzero"])
    args = ap.parse_args()

    advisor = None
    if args.engine == "douzero":
        from ddzcore.douzero_backend import DouZeroAdvisor
        advisor = DouZeroAdvisor()
        print("引擎: DouZero")
    else:
        print("引擎: PIMC")

    wins = 0
    decided = 0
    t0 = time.perf_counter()
    for g in range(args.games):
        seat = args.seat if args.seat is not None else g % 3
        winner, moves, landlord = play(g + 1, seat, args.samples, advisor)
        if winner < 0:
            print(f"  局{g + 1:>2} 座位={seat} 超时")
            continue
        decided += 1
        ok = side(winner, landlord) == side(seat, landlord)
        wins += 1 if ok else 0
        print(f"  局{g + 1:>2} 座位={seat} 地主={landlord} 赢家={winner} "
              f"步数={moves:>2} {'胜' if ok else '负'}")
    dt = time.perf_counter() - t0
    rate = wins / decided if decided else 0
    print(f"\n智能方 {wins}/{decided} 胜（{rate:.0%}）· 用时 {dt:.1f}s · 每手 {args.samples} 采样")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
