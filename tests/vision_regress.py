"""识别回归：拿钉死答案的真实截图跑 vision，改完必须全绿。

    python tests\vision_regress.py

样本只覆盖「手牌」和「底牌/记牌器在哪」这类能人工核对的项，
答案都是从截图上逐张点出来的，不是识别输出拷回来的。
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ddzcore.cards import fmt, parse                       # noqa: E402
from ddzcore.vision import Screen                          # noqa: E402

SAMPLES = ROOT / "tests" / "samples"

# 文件名 -> (手牌, 记牌器是否可用, 阶段, 说明)
CASES: dict[str, tuple[str, bool, str, str]] = {
    "live_now.png": (
        "3 7 10 10 10 J J J Q Q Q Q K A A 2 大王", True, "play",
        "打牌中，记牌器可见"),
    "bid_17.png": (
        "3 3 3 4 4 7 8 Q Q Q Q K K A A 小王 大王", False, "bid",
        "叫地主，无记牌器"),
    "bid_17b.png": (
        "3 6 7 8 9 9 10 10 J J Q Q K K A 小王 大王", False, "bid",
        "叫地主，无记牌器"),
    "opening.png": (
        "3 4 6 7 7 7 8 10 Q Q K K A A 2 2 小王", False, "bid",
        "明牌开始界面，商店弹窗压住记牌器和底牌区"),
}


def load(p: Path) -> np.ndarray:
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)


def main() -> int:
    from ddzcore.auto import AutoCoach, Snapshot

    screen = Screen()
    bad = 0
    for name, (want_text, want_counter_ok, want_phase, note) in CASES.items():
        path = SAMPLES / name
        if not path.exists():
            print(f"跳过（缺样本）{name}")
            continue
        img = load(path)
        got = screen.read_hand(img)
        want = parse(want_text)
        counter = screen.read_counter(img)
        snap = Snapshot(hand=got, counter=counter, counter_ok=screen.counter_ok,
                        landlord=screen.read_landlord(img),
                        bottom_shown=screen.bottom_shown(img))
        phase = AutoCoach.phase(snap)

        problems: list[str] = []
        if got != want:
            problems.append(f"手牌 期望 {len(want)} 张 {fmt(want)} / 实得 {len(got)} 张 {fmt(got)}")
        if screen.counter_ok != want_counter_ok:
            problems.append(f"记牌器可用性 期望 {want_counter_ok} / 实得 {screen.counter_ok}")
        if phase != want_phase:
            problems.append(f"阶段 期望 {want_phase} / 实得 {phase}")
        bad += bool(problems)
        mark = "OK  " if not problems else "FAIL"
        print(f"[{mark}] {name:14} {note}")
        for p in problems:
            print(f"       {p}")
    print(f"\n{len(CASES) - bad}/{len(CASES)} 通过")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
