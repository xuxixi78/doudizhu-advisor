"""叫地主评分自检：四档典型手牌，看判决合不合理。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ddzcore.cards import parse            # noqa: E402
from ddzcore.split import bid_score, hands_left  # noqa: E402

CASES = [
    ("王炸+3个2", "3 4 5 6 7 8 9 10 J Q K A 2 2 2 小王 大王"),
    ("有王+2个2", "3 4 5 6 7 8 9 10 J Q K A 2 2 小王 3 3"),
    ("无王无2多顺子", "3 3 4 4 5 5 6 6 7 7 8 9 10 J Q K A"),
    ("一手烂牌", "3 4 6 8 9 J Q K 3 5 7 9 10 Q K A 2"),
]


def main() -> int:
    for name, text in CASES:
        hand = parse(text)
        score = bid_score(hand)
        verdict = "叫地主" if score >= 7 else ("可以叫" if score >= 4.5 else "不叫")
        print(f"{name:12} 牌力 {score:5.1f}  {hands_left(hand)} 手  -> {verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
