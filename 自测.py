"""离线全链路自测：不连游戏、不花豆子，把三层都压一遍。

    python 自测.py

A 识别层   —— 用项目自带截图，手牌必须一字不差
B 决策层   —— 随机局面 200 个，检查不抛异常、建议合法、自由出牌不给「不出」
C 状态层   —— counts 物理约束，任何输入都不能越界
D 回放     —— 把 logs/decisions.log 里真实出现过的局面重放一遍，检查还崩不崩
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from ddzcore.cards import fmt, parse  # noqa: E402
from ddzcore.combo import detect  # noqa: E402
from ddzcore.gen import all_combos, combos_beating  # noqa: E402
from ddzcore.state import GameState, Played  # noqa: E402

FULL = [r for r in range(13) for _ in range(4)] + [13, 14]
PASS_ = "\033[32m通过\033[0m"
FAIL_ = "\033[31m失败\033[0m"


def hline(t: str) -> None:
    print(f"\n{'=' * 54}\n {t}\n{'=' * 54}")


# ---------------- A 识别层 ----------------
def test_vision() -> list[str]:
    hline("A 识别层（模板匹配，离线截图）")
    errs: list[str] = []
    cases = [
        (ROOT / "tests/fixtures/live_probe.png",
         "3 4 6 7 7 7 8 10 Q Q K K A A 2 2 小王", 17),
        (ROOT / "tests/fixtures/live_hand.png",
         "3 3 4 5 5 6 7 9 9 J Q K K A A A 2 2 小王 大王", 20),
        (ROOT / "tests/fixtures/game_running.png",
         "3 6 7 8 9 9 10 10 J J Q Q K K A 小王 大王", 17),
    ]
    from ddzcore.vision import Screen

    ys = Screen()
    import cv2

    def load(p: Path):
        """读图并归一化到 1440×810（模板识别要求基准尺寸）。"""
        if not p.exists():
            return None
        buf = np.fromfile(str(p), dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is not None and img.shape[:2] != (810, 1440):
            img = cv2.resize(img, (1440, 810), interpolation=cv2.INTER_AREA)
        return img

    for p, expect, n in cases:
        img = load(p)
        if img is None:
            continue
        hand = ys.read_hand(img)
        got = fmt(hand)
        ok = got == expect and len(hand) == n
        print(f"  {p.name:20} {len(hand):2} 张  {'OK' if ok else 'X '}  {got}")
        if not ok:
            errs.append(f"{p.name}: 期望 {expect}")
    # 缩放鲁棒性：模拟真实流程 —— 窗口被缩小 → grab 归一化回 1440×810 → 识别
    # 注意 read_hand 期望输入已是基准尺寸，所以这里要经过一次往返 resize
    base = load(ROOT / "tests/fixtures/live_probe.png")
    if base is not None:
        for s in (0.9, 1.1):
            small = cv2.resize(base, (int(base.shape[1] * s), int(base.shape[0] * s)),
                               interpolation=cv2.INTER_AREA)
            restored = cv2.resize(small, (1440, 810), interpolation=cv2.INTER_LINEAR)
            got = fmt(ys.read_hand(restored))
            ok = got == "3 4 6 7 7 7 8 10 Q Q K K A A 2 2 小王"
            print(f"  窗口 {s:.1f}x 往返 -> {got == '3 4 6 7 7 7 8 10 Q Q K K A A 2 2 小王' and 'OK' or 'X '}"
                  f" {got[:28]}")
            if not ok:
                errs.append(f"缩放往返 {s}x 后识别不一致（模板版对大幅缩放的已知限制）")
    return errs


# ---------------- B 决策层 ----------------
def _advisor():
    from ddzcore.douzero_backend import DouZeroAdvisor, available
    if available():
        return DouZeroAdvisor(), "douzero"
    return None, "pimc"


def test_decide(n_games: int = 40) -> list[str]:
    hline(f"B 决策层（{n_games} 局随机局面）")
    errs: list[str] = []
    rng = random.Random(20261205)
    adv, engine = _advisor()
    print(f"  引擎: {engine}")
    from ddzcore.search import suggest

    checked = 0
    for g in range(n_games):
        deck = list(FULL)
        rng.shuffle(deck)
        landlord = rng.randrange(3)
        seats = [[], [], []]
        for i in range(3):
            seats[i] = deck[i * 17:(i + 1) * 17]
        seats[landlord] += deck[51:54]
        counts = [len(h) for h in seats]
        turn = landlord
        last = None
        owner = None
        hist: list[Played] = []
        for _ in range(120):
            st = GameState(my_hand=list(seats[0]), landlord_seat=landlord, counts=list(counts))
            st.history = list(hist)
            # 只检查「轮到我」时的建议质量
            if turn == 0 and seats[0]:
                # 必须用 st.last_combo()，不能用本地 last：
                # GameState 会按「谁出的 + 下一个该谁」重新推断是否自由出牌，
                # 两者不一致时本地变量会把自由出牌误判成跟牌（上一版就这样误报 51 处）。
                need = st.last_combo()
                try:
                    combo = adv.decide(st)[0] if adv else suggest(st, samples=15, seed=g * 7 + len(hist)).combo
                except Exception as exc:  # noqa: BLE001
                    errs.append(f"局{g} decide 抛异常 {type(exc).__name__}: {exc}")
                    break
                checked += 1
                if need is None and combo is None:
                    errs.append(f"局{g} 自由出牌却返回不出（手牌 {len(seats[0])} 张）")
                if need is not None and combo is not None:
                    from ddzcore.combo import beats
                    if not beats(combo, need):
                        errs.append(f"局{g} 给出压不过的牌 {combo.text()} vs {need.text()}")
                if combo is not None:
                    have = Counter(seats[0])
                    if any(have[r] < n for r, n in Counter(combo.cards).items()):
                        errs.append(f"局{g} 建议的牌不在手上 {combo.text()}")
            # 推进一步（模拟里用规则走，保证能跑完）
            from ddzcore.policy import choose as policy_choose
            from ddzcore.tactics import FastHand
            hands = {i: FastHand(seats[i]) for i in range(3)}
            c = policy_choose(hands[turn], turn, last, owner, hands, landlord)
            if c is None:
                hist.append(Played(turn, None))
                turn = (turn + 1) % 3
                continue
            hands[turn].remove(c)
            seats[turn] = list(hands[turn].cards())
            counts[turn] = len(seats[turn])
            hist.append(Played(turn, c))
            last, owner = c, turn
            if not seats[turn]:
                break
            turn = (turn + 1) % 3
    print(f"  检查了 {checked} 个决策点")
    if not errs:
        print(f"  {PASS_}")
    for e in errs[:8]:
        print(f"  X  {e}")
    return errs


# ---------------- C 状态层 ----------------
def test_counts() -> list[str]:
    hline("C 状态层（counts 物理约束）")
    from ddzcore.auto import AutoCoach
    errs = []
    cases = [([17, 18, 16], 17, 2), ([17, 19, 17], 17, 2), ([16, 20, 16], 16, 1),
             ([9, 29, 0], 9, 2), ([4, 40, 3], 4, 1), ([3, 2, 14], 3, 2),
             ([0, 17, 17], 17, 1), ([20, 17, 17], 20, 0)]
    for c, ml, l in cases:
        r = AutoCoach._clamp_counts(c, ml, l)
        lord = l if l in (1, 2) else (1 if c[1] >= c[2] else 2)
        ok = (0 <= r[0] <= ml and 0 <= r[1] <= 20 and 0 <= r[2] <= 20
              and r[lord] <= 20 and r[3 - lord] <= 17
              and sum(r[1:]) <= max(0, 54 - ml))
        print(f"  {str(c):14} 地主={l} -> {str(r):16} {'OK' if ok else 'X'}")
        if not ok:
            errs.append(f"counts {c} -> {r}")
    return errs


# ---------------- D 回放真实日志 ----------------
def test_replay() -> list[str]:
    hline("D 回放 logs/decisions.log 里的真实局面")
    log = ROOT / "logs" / "decisions.log"
    if not log.exists():
        print("  没有日志，跳过")
        return []
    errs: list[str] = []
    adv, engine = _advisor()
    from ddzcore.search import suggest

    rows = []
    for line in log.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except Exception:  # noqa: BLE001
            continue
        if r.get("event") == "advice" and r.get("hand"):
            rows.append(r)
    print(f"  共 {len(rows)} 条历史建议，引擎 {engine}")
    bad_free = bad_beat = crash = 0
    for r in rows:
        hand = parse(r["hand"])
        if not hand:
            continue
        counts = r.get("counts") or [len(hand), 17, 17]
        landlord = r.get("landlord")
        st = GameState(my_hand=list(hand), landlord_seat=landlord if landlord is not None else 1,
                       counts=list(counts))
        last = None
        if r.get("last"):
            try:
                last = _parse_combo(r["last"])
            except Exception:  # noqa: BLE001
                last = None
        if last is not None:
            st.history.append(Played(1, last))
        try:
            combo = adv.decide(st)[0] if adv else suggest(st, samples=15, seed=1).combo
        except Exception as exc:  # noqa: BLE001
            crash += 1
            if crash <= 3:
                errs.append(f"崩溃 {type(exc).__name__}: {exc} | last={r.get('last')}")
            continue
        # 同样以 st.last_combo() 为准
        need = st.last_combo()
        if need is None and combo is None:
            bad_free += 1
            if bad_free <= 6:
                errs.append(f"自由出牌返回不出 | hand={r['hand'][:40]} counts={r.get('counts')}")
        if need is not None and combo is not None:
            from ddzcore.combo import beats
            if not beats(combo, need):
                bad_beat += 1
                if bad_beat <= 3:
                    errs.append(f"压不过 {combo.text()} < {need.text()}")
    print(f"  崩溃 {crash} · 自由出牌给不出 {bad_free} · 压不过 {bad_beat}")
    if not (crash or bad_free or bad_beat):
        print(f"  {PASS_}")
    return errs


def _parse_combo(text: str):
    """从 '对子[7 7]' 这种文本还原 Combo。"""
    if "[" not in text:
        return None
    inner = text[text.index("[") + 1:text.rindex("]")]
    ranks = parse(inner)
    return detect(ranks) if ranks else None


# ---------------- E 建议稳定性 ----------------
def test_stability() -> list[str]:
    """同一局面重复调用，建议必须一模一样。

    HUD 每 0.6 秒要一次建议，如果同一个局面两次给出不同答案，
    屏幕上就是「建议一直在变、跳来跳去」——这是用户直接抱怨过的现象。
    """
    hline("E 建议稳定性（同一局面连问 15 次）")
    errs: list[str] = []
    adv, engine = _advisor()
    from ddzcore.search import suggest
    from ddzcore.combo import detect as _detect

    cases = [
        ("开局自由出牌", sorted([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 10, 10]), None),
        ("要压对子 8", sorted([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 9, 9]), _detect([5, 5])),
        ("要压单张 A", sorted([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 12, 12]), _detect([11])),
    ]
    for tag, hand, last in cases:
        outs = []
        for i in range(15):
            st = GameState(my_hand=list(hand), landlord_seat=1, counts=[17, 17, 17])
            if last is not None:
                st.history = [Played(1, last)]
            try:
                combo = adv.decide(st)[0] if adv else suggest(st, samples=60, seed=99).combo
            except Exception as exc:  # noqa: BLE001
                combo = f"异常{type(exc).__name__}"
            outs.append(combo.text() if hasattr(combo, "text") else str(combo if combo else "不出"))
        uniq = set(outs)
        ok = len(uniq) == 1
        print(f"  {tag:14} 15 次 -> {'唯一答案' if ok else str(len(uniq)) + ' 种不同答案'}  {outs[0] if ok else sorted(uniq)}")
        if not ok:
            errs.append(f"{tag} 不稳定：{sorted(uniq)}")
    return errs


# ---------------- F 状态机 ----------------
def test_phase() -> list[str]:
    """阶段判断：等开局 / 叫牌 / 打牌，以及新局能不能正确重置。"""
    hline("F 状态机（阶段判断）")
    from ddzcore.auto import AutoCoach, Snapshot
    errs = []

    # 用一副真牌构造，否则「17 张全 3」这种非法局面会让记牌器推算得出荒唐结果
    rng = random.Random(7)
    deck = [r for r in range(13) for _ in range(4)] + [13, 14]
    rng.shuffle(deck)
    hand17 = sorted(deck[:17])
    rest37 = deck[17:]
    counter_full = dict(Counter(rest37))          # 外面还剩 37 张（刚发完牌）

    cases = [
        ("空手牌", Snapshot(hand=[], table={}, counter_ok=False), "idle"),
        ("17 张 · 记牌器没读", Snapshot(hand=hand17, table={}, counter_ok=False), "bid"),
        ("17 张 · 记牌器满格", Snapshot(hand=hand17, table={}, counter=counter_full, counter_ok=True), "bid"),
        ("20 张（拿了底牌）", Snapshot(hand=sorted(deck[:20]), table={}, counter_ok=False), "play"),
        ("17 张但认出地主标记", Snapshot(hand=hand17, table={}, landlord=1, counter_ok=False), "play"),
        ("17 张但底牌已翻开", Snapshot(hand=hand17, table={}, bottom_shown=True, counter_ok=False), "play"),
    ]
    for tag, snap, expect in cases:
        got = AutoCoach.phase(snap)
        ok = got == expect
        print(f"  {tag:22} -> {got:6} {'OK' if ok else 'X 期望 ' + expect}")
        if not ok:
            errs.append(f"{tag}: {got} != {expect}")

    # 结算页必须落在 idle
    snap = Snapshot(hand=[], table={}, result=True)
    got = AutoCoach.phase(snap)
    print(f"  {'结算页':22} -> {got:6} {'OK' if got == 'idle' else 'X'}")
    if got != "idle":
        errs.append(f"结算页: {got}")

    # 全黑帧
    snap = Snapshot(dark=True)
    got = AutoCoach.phase(snap)
    print(f"  {'窗口最小化(黑屏)':20} -> {got:6} {'OK' if got == 'idle' else 'X'}")
    if got != "idle":
        errs.append(f"黑屏: {got}")
    return errs


def main() -> int:
    print("斗地主军师 · 离线全链路自测（不连游戏）")
    all_errs: list[str] = []
    for fn in (test_vision, test_decide, test_counts, test_replay, test_stability, test_phase):
        try:
            all_errs += fn()
        except Exception as exc:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            all_errs.append(f"{fn.__name__} 自身异常：{exc}")

    hline("结论")
    if all_errs:
        print(f"{FAIL_}：{len(all_errs)} 处问题")
        for e in all_errs[:15]:
            print(f"  - {e}")
        return 1
    print(f"{PASS_}：识别 / 决策 / 状态 / 回放 / 稳定性 / 阶段，全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
