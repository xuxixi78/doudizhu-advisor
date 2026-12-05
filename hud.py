"""悬浮提示条：阶段、身份、建议、剩余牌一次看全，但不挡游戏。

    python hud.py

拖动移动，双击切迷你/详细，右键退出。
"""
from __future__ import annotations

import queue
import sys
import threading
import time
import tkinter as tk
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ddzcore.auto import AutoCoach            # noqa: E402
from ddzcore.cards import RANK_NAMES          # noqa: E402
from ddzcore.state import side                # noqa: E402

BG = "#0f1116"
LINE = "#262a34"
FG = "#eef1f6"
MUTED = "#7f8798"
GOLD = "#ffcf4d"
GREEN = "#4dd07a"
ORANGE = "#ff9f45"
RED = "#ff6b6b"
BLUE = "#5aa9ff"

WIDTH = 356
TALL = f"{WIDTH}x272"
SHORT = f"{WIDTH}x70"
SEAT_NAME = {0: "我", 1: "下家", 2: "上家"}


def compact_hand(hand) -> str:
    """3 7 10×3 J×3 Q×4 K A×2 2 王 —— 短且看得懂。"""
    cnt = Counter(hand)
    out: list[str] = []
    for r in sorted(cnt):
        name = RANK_NAMES[r]
        if name == "小王":
            out.append("小王")
        elif name == "大王":
            out.append("大王")
        elif cnt[r] > 1:
            out.append(f"{name}×{cnt[r]}")
        else:
            out.append(name)
    return " ".join(out)


def key_cards(counter: dict[int, int], limit: int = 7) -> str:
    """外面还剩的大牌，从大到小，只列有剩的。"""
    rows = []
    for r in sorted(counter, reverse=True):
        if counter[r] > 0:
            rows.append(f"{RANK_NAMES[r]}×{counter[r]}")
        if len(rows) >= limit:
            break
    return " ".join(rows) if rows else "全部出完"


class Hud:
    def __init__(self) -> None:
        self.root = tk.Tk()
        r = self.root
        r.overrideredirect(True)
        r.attributes("-topmost", True)
        r.attributes("-alpha", 0.9)
        r.configure(bg=BG)

        sw = r.winfo_screenwidth()
        self.pos = (max(0, sw - WIDTH - 24), 140)
        r.geometry(f"{TALL}+{self.pos[0]}+{self.pos[1]}")

        self.top = tk.Label(r, text="等待开局…", bg=BG, fg=BLUE, anchor="w",
                            font=("Microsoft YaHei", 10))
        self.top.pack(fill="x", padx=14, pady=(9, 0))

        self.rule1 = tk.Frame(r, bg=LINE, height=1)
        self.rule1.pack(fill="x", padx=14, pady=(5, 0))

        self.main = tk.Label(r, text="…", bg=BG, fg=MUTED, anchor="w",
                             font=("Microsoft YaHei", 22, "bold"))
        self.main.pack(fill="x", padx=14, pady=(2, 0))

        self.sub = tk.Label(r, text="", bg=BG, fg=FG, anchor="w", justify="left",
                            wraplength=WIDTH - 24, font=("Microsoft YaHei", 10))
        self.sub.pack(fill="x", padx=12)

        self.rule2 = tk.Frame(r, bg=LINE, height=1)
        self.rule2.pack(fill="x", padx=12, pady=(5, 0))

        # 两家剩几张：窄条放得下，而且比放在身份行更好扫
        self.counts = tk.Label(r, text="", bg=BG, fg="#a8b0c2", anchor="w", justify="left",
                               wraplength=WIDTH - 24, font=("Microsoft YaHei", 9))
        self.counts.pack(fill="x", padx=12, pady=(4, 0))

        self.outside = tk.Label(r, text="", bg=BG, fg=GOLD, anchor="w", justify="left",
                                wraplength=WIDTH - 24, font=("Microsoft YaHei", 9))
        self.outside.pack(fill="x", padx=12, pady=(2, 0))

        self.rule3 = tk.Frame(r, bg=LINE, height=1)
        self.rule3.pack(fill="x", padx=12, pady=(5, 0))

        self.recent = tk.Label(r, text="", bg=BG, fg="#96a0b4", anchor="w", justify="left",
                               wraplength=WIDTH - 24, font=("Microsoft YaHei", 9))
        self.recent.pack(fill="x", padx=12, pady=(4, 0))

        self.hand = tk.Label(r, text="", bg=BG, fg=MUTED, anchor="w", justify="left",
                             wraplength=WIDTH - 24, font=("Microsoft YaHei", 9))
        self.hand.pack(fill="x", padx=14, pady=(0, 8))

        for w in (r, self.top, self.main, self.sub, self.counts,
                  self.outside, self.recent, self.hand):
            w.bind("<Button-1>", self._press)
            w.bind("<B1-Motion>", self._move)
            w.bind("<Double-Button-1>", self._toggle_size)
            w.bind("<Button-3>", lambda _e: self.root.destroy())

        self.q: queue.Queue = queue.Queue()
        self.compact = False
        self.current = None          # 当前这一手要显示的建议
        self.current_st = None
        self.last_len = 0
        self.hold_until = 0.0        # 出牌后建议继续留在屏幕上的截止时间
        threading.Thread(target=self._worker, daemon=True).start()
        r.after(120, self._poll)

    # ---------- 窗口 ----------
    def _press(self, event) -> None:
        self._drag = (event.x_root - self.root.winfo_x(), event.y_root - self.root.winfo_y())

    def _move(self, event) -> None:
        if not getattr(self, "_drag", None):
            return
        dx, dy = self._drag
        self.pos = (event.x_root - dx, event.y_root - dy)
        self.root.geometry(f"+{self.pos[0]}+{self.pos[1]}")

    def _toggle_size(self, _event=None) -> None:
        self.compact = not self.compact
        size = SHORT if self.compact else TALL
        self.root.geometry(f"{size}+{self.pos[0]}+{self.pos[1]}")
        for w in (self.sub, self.counts, self.outside, self.recent, self.hand,
                  self.rule2, self.rule3):
            if self.compact:
                w.pack_forget()
        if self.compact:
            return
        self.sub.pack(fill="x", padx=12)
        self.rule2.pack(fill="x", padx=12, pady=(5, 0))
        self.counts.pack(fill="x", padx=12, pady=(4, 0))
        self.outside.pack(fill="x", padx=12, pady=(2, 0))
        self.rule3.pack(fill="x", padx=12, pady=(5, 0))
        self.recent.pack(fill="x", padx=12, pady=(4, 0))
        self.hand.pack(fill="x", padx=12, pady=(2, 8))

    # ---------- 读屏 ----------
    def _worker(self) -> None:
        self.q.put(("info", "启动中…"))
        from ddzcore.auto import AutoCoach

        try:
            reader = AutoCoach()
        except Exception as exc:  # noqa: BLE001
            self.q.put(("error", f"初始化失败：{exc}"))
            return
        self.q.put(("info", "就绪，等牌局"))
        sig = ""
        while True:
            try:
                snap = reader.snapshot()
            except Exception as exc:  # noqa: BLE001
                self.q.put(("error", str(exc)))
                time.sleep(1.2)
                continue
            phase = AutoCoach.phase(snap)
            adv = st = None
            bid: tuple[str, str] | None = None
            track = reader.tracker.summary()
            recent = reader.tracker.recent(3)
            if reader.tracker.passes:
                seat, combo = reader.tracker.passes[-1]
                recent += f"  ‖  {SEAT_NAME[seat]}压不住 {combo.short()}"
            recent = f"[{reader.engine}] " + recent if recent else f"[{reader.engine}]"
            key = (f"{phase}|{snap.hand}|{sorted(snap.counter.items())}|{snap.counter_ok}"
                   f"|{snap.my_turn}|{snap.table}")
            if key != sig:
                sig = key
                try:
                    if phase == "bid":
                        bid = reader.bid_advice(snap)
                    elif phase == "play" and snap.my_turn and not getattr(snap, "table_bad", False):
                        # 桌面牌只认到半手时不算建议——拿半手牌去推「要压什么」
                        # 会得出完全离谱的答案（比如顺子还没认全，就建议你出对二）。
                        adv, st = reader.advise(snap)
                except Exception as exc:  # noqa: BLE001
                    # 单帧出错不能让整个读屏线程死掉，否则界面会永远停在旧数据上
                    self.q.put(("error", f"算牌失败：{exc}"))
            self.q.put(("snap", (snap, phase, adv, st, bid, track, recent)))
            time.sleep(0.6)

    def _poll(self) -> None:
        try:
            while True:
                kind, payload = self.q.get_nowait()
                if kind == "snap":
                    self._apply(*payload)
                elif kind == "info":
                    self.top.config(text=payload, fg=MUTED)
                else:
                    self.top.config(text="读屏出错", fg=RED)
                    self.main.config(text="—", fg=RED)
                    self.sub.config(text=payload[:70])
        except queue.Empty:
            pass
        except Exception as exc:  # noqa: BLE001
            self.top.config(text=f"界面异常：{exc}"[:60], fg=RED)
        self.root.after(150, self._poll)

    # ---------- 渲染 ----------
    def _apply(self, snap, phase: str, adv, st, bid, track: str = "", recent: str = "") -> None:
        if getattr(snap, "dark", False):
            self.current = None
            self.last_len = 0
            self.top.config(text="读不到画面", fg=RED)
            self.main.config(text="游戏窗口最小化了", fg=ORANGE)
            self.sub.config(text="把欢乐斗地主还原出来，别最小化也不要切成缩略图")
            self.outside.config(text="")
            self.counts.config(text="")
            self.recent.config(text="")
            self.hand.config(text="")
            return
        if phase == "idle":
            self.current = None
            self.last_len = 0
            if getattr(snap, "result", False):
                self.top.config(text="结算页", fg=MUTED)
                self.main.config(text="点「继续游戏」", fg=ORANGE)
                self.sub.config(text="开下一局就自动接管，不用管这个窗口")
            else:
                self.top.config(text="不在牌桌上", fg=MUTED)
                self.main.config(text="开一局", fg=MUTED)
                self.sub.config(text="发完牌自动接管；如果已经在牌桌上，说明窗口大小被改过")
            self.outside.config(text="")
            self.counts.config(text="")
            self.recent.config(text="")
            self.hand.config(text="")
            return

        # 手牌变少 = 我出了牌。建议再留 3 秒，免得刚看到就没了
        if self.last_len and len(snap.hand) < self.last_len:
            self.hold_until = time.time() + 3.0
        self.last_len = len(snap.hand)
        if self.current is not None and time.time() > self.hold_until and not snap.my_turn:
            self.current = None
        if adv is not None:
            self.current = adv
            self.current_st = st

        landlord = st.landlord_seat if st else snap.landlord
        if landlord is None:
            role = "?"
            head = "地主未识别 · 等画面出现地主标记" if len(snap.hand) < 20 else "地主 · 我先出"
        else:
            role = "地主" if side(0, landlord) == "landlord" else "农民"
            head = f"{role} · 地主是{SEAT_NAME.get(landlord, '?')}" if role == "农民" else "地主 · 我先出"
        if phase == "bid":
            head = "叫牌阶段 · 三家各 17 张（有人叫过就抢）"
        if track:
            head = f"{head}    {track}"
        self.top.config(text=head, fg=BLUE if role == "农民" else GOLD)

        if phase == "bid" and bid is not None:
            verdict, detail = bid
            color = GREEN if verdict == "叫地主" else (ORANGE if verdict == "可以叫" else MUTED)
            self.main.config(text=verdict, fg=color)
            self.sub.config(text=detail)
        elif self.current is not None:
            cur = self.current
            fresh = snap.my_turn or time.time() <= self.hold_until
            color = (ORANGE if cur.combo is None else GREEN) if fresh else MUTED
            self.main.config(text=cur.headline(), fg=color)
            self.sub.config(text=cur.reason)
        elif snap.my_turn and getattr(snap, "table_bad", False):
            self.main.config(text="桌面牌没认全", fg=ORANGE)
            self.sub.config(text="对方那手牌只认出几张，组不成牌型。这一帧不给建议，"
                                 "半秒后自己会重算")
        elif snap.my_turn:
            self.main.config(text="想…", fg=MUTED)
            self.sub.config(text="")
        else:
            last = st.last_combo() if st else None
            self.main.config(text="等对手", fg=MUTED)
            self.sub.config(text=f"当前要压：{last.text()}" if last else "等待对手出牌")

        if st is not None:
            self.counts.config(text="下家 " + str(st.counts[1]) + " · 上家 " + str(st.counts[2]))
        else:
            self.counts.config(text="")
        if getattr(snap, "counter_ok", True):
            self.outside.config(text="外面剩 " + key_cards(snap.counter, limit=8), fg=GOLD)
        else:
            # 记牌器是付费道具，没开或者被商店/任务弹窗压住时一格都读不到。
            # 这时候必须说清楚「不是坏了，是没数据」，否则满屏 0 看着就像识别挂了。
            self.outside.config(text="外面剩 —— 记牌器没读到", fg=ORANGE)
        self.recent.config(text=recent.replace(" | ", "\n") if recent else "")
        self.hand.config(text="我  " + compact_hand(snap.hand))

    @staticmethod
    def _landlord_of(snap) -> int:
        """地主优先看画面上的标记；认不出时，20 张的人一定是地主。"""
        if snap.landlord is not None:
            return snap.landlord
        return 0 if len(snap.hand) >= 20 else 1

    def run(self) -> None:
        self.root.mainloop()


def main() -> int:
    Hud().run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())