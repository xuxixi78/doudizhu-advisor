"""命令行版斗地主军师。

    python cli.py
    python cli.py --hand "3344556677 89 10JQKA2 2" --role farmer --landlord 1

交互命令（回车执行）：
    直接输牌面   按当前该出牌的人记录一手，比如 33 / 34567 / 33344
    过           当前该出牌的人过牌
    建议         算一手（轮到你时会自动算）
    撤           撤销上一条记录
    牌           打印局面
    新 <牌面>    重新开一局
    身份 <0|1|2> 重设地主座位（0=我 1=下家 2=上家）
    q            退出
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ddzcore.cards import fmt, parse                        # noqa: E402
from ddzcore.search import suggest, unseen_pretty           # noqa: E402
from ddzcore.split import hands_left, split_strength        # noqa: E402
from ddzcore.state import GameState, side                   # noqa: E402

log = logging.getLogger("cli")
SEAT_NAME = {0: "我", 1: "下家", 2: "上家"}


def show(st: GameState) -> None:
    role = "地主" if side(0, st.landlord_seat) == "landlord" else "农民"
    print(f"\n[{role}] 手牌({len(st.my_hand)}): {fmt(st.my_hand)}")
    print(f"  手数 {hands_left(st.my_hand)} · 牌力 {split_strength(st.my_hand):.1f} · "
          f"各家剩 {st.counts} · 轮到 {SEAT_NAME[st.next_seat()]}")
    print(f"  外面还剩: {unseen_pretty(st)}")
    if st.history:
        tail = st.history[-5:]
        print("  最近: " + " | ".join(
            f"{SEAT_NAME[p.seat]}:{'过' if p.combo is None else p.combo.text()}" for p in tail))


def advice(st: GameState, samples: int = 60) -> None:
    adv = suggest(st, samples=samples)
    print(f"\n>>> 建议：{adv.headline()}   胜率 {adv.winrate:.0%}")
    print(f"    {adv.reason}")
    if adv.ranking:
        print("    备选：" + " · ".join(f"{t} {v:.0%}" for t, v in adv.ranking[:5]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hand", default="", help="我的手牌，如 3344556677 89 10JQKA2")
    ap.add_argument("--role", default="farmer", choices=["farmer", "landlord"])
    ap.add_argument("--landlord", type=int, default=1, help="地主席位 0=我 1=下家 2=上家")
    ap.add_argument("--samples", type=int, default=60)
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.debug else "WARNING",
                        format="%(levelname)s %(message)s")

    st = GameState()
    if args.hand:
        st.my_hand = parse(args.hand)
        st.landlord_seat = 0 if args.role == "landlord" else args.landlord
        st.first_seat = st.landlord_seat
        n = len(st.my_hand)
        st.counts = [n, 17, 17]
        if st.landlord_seat == 1:
            st.counts = [n, 20, 17]
        elif st.landlord_seat == 2:
            st.counts = [n, 17, 20]
        show(st)
        advice(st, args.samples)

    print("\n输牌面回车记录，命令见 cli.py 顶部说明。")
    while True:
        try:
            line = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            return 0
        if not line:
            continue
        if line in ("q", "quit", "exit"):
            return 0
        if line in ("牌", "show", "s"):
            show(st)
            continue
        if line in ("撤", "undo"):
            st.rewind()
            show(st)
            continue
        if line in ("建议", "hint", "?"):
            if not st.my_hand:
                print("先开一局")
                continue
            advice(st, args.samples)
            continue
        if line.startswith("新 "):
            st.reset()
            st.my_hand = parse(line[2:])
            n = len(st.my_hand)
            st.first_seat = st.landlord_seat
            st.counts = [n, 20, 17] if st.landlord_seat == 1 else (
                [n, 17, 20] if st.landlord_seat == 2 else [n, 17, 17])
            show(st)
            continue
        if line.startswith("身份"):
            st.landlord_seat = int(line.split()[1]) % 3
            st.first_seat = st.landlord_seat
            show(st)
            continue
        if line in ("过", "pass", "p"):
            seat = st.next_seat()
            st.push_pass(seat)
            print(f"  {SEAT_NAME[seat]} 过")
            if st.next_seat() == 0:
                advice(st, args.samples)
            continue

        try:
            cards = parse(line)
        except ValueError as exc:
            print(f"  ! {exc}")
            continue
        seat = st.next_seat()
        try:
            combo = st.push(seat, cards)
        except ValueError as exc:
            print(f"  ! {exc}")
            continue
        print(f"  {SEAT_NAME[seat]} 出 {combo.text()}")
        if st.next_seat() == 0 and st.my_hand:
            advice(st, args.samples)


if __name__ == "__main__":
    raise SystemExit(main())
