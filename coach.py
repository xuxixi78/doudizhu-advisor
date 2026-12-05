"""斗地主军师 — 主界面。

用法：
    python coach.py

流程：粘贴手牌 → 回车开始 → 之后每出一手就输一次牌面回车（自动轮转座位），
轮到你自己时右侧会给建议、胜率与理由。
"""
from __future__ import annotations

import queue
import sys
import threading
import time
import tkinter as tk
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ddzcore.cards import RANK_NAMES, fmt, parse          # noqa: E402
from ddzcore.combo import KIND_NAMES, detect              # noqa: E402
from ddzcore.search import suggest, unseen_pretty         # noqa: E402
from ddzcore.split import hands_left, split_strength      # noqa: E402
from ddzcore.state import GameState, side                 # noqa: E402

BG = "#14161c"
PANEL = "#1c1f27"
FG = "#e8e8ee"
MUTED = "#8b93a7"
GOLD = "#ffcf4d"
GREEN = "#4dd07a"
RED = "#ff6b6b"
CARD_BG = "#2a2f3a"
CARD_ON = "#ffcf4d"

ROLE_OPTIONS = ("我是地主", "我是农民 · 下家是地主", "我是农民 · 上家是地主")


class Coach:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        root.title("斗地主军师")
        root.configure(bg=BG)
        root.geometry("1040x820")
        root.minsize(960, 720)

        self.state = GameState()
        self.selected: set[int] = set()
        self.advice = None
        self.started = False
        self.auto_stop = True
        self.auto_thread = None
        self.queue: queue.Queue = queue.Queue()
        self.auto_sig = ""
        self.reader = None

        self._build_header()
        self._build_body()
        self._build_footer()
        self._render()
        self._poll()

    # ---------------- 布局 ----------------
    def _build_header(self) -> None:
        bar = tk.Frame(self.root, bg=BG)
        bar.pack(fill="x", padx=16, pady=(12, 4))

        tk.Label(bar, text="斗地主军师", bg=BG, fg=GOLD,
                 font=("Microsoft YaHei", 18, "bold")).pack(side="left")

        self.role_var = tk.StringVar(value=ROLE_OPTIONS[1])
        role = tk.OptionMenu(bar, self.role_var, *ROLE_OPTIONS, command=lambda _=None: self._render())
        role.config(bg=PANEL, fg=FG, activebackground=PANEL, highlightthickness=0, bd=0)
        role.pack(side="right", padx=(8, 0))

        tk.Label(bar, text="身份", bg=BG, fg=MUTED).pack(side="right")
        self._btn(bar, "撤销", self.on_undo).pack(side="right", padx=6)
        self._btn(bar, "新的一局", self.on_reset).pack(side="right", padx=6)
        self.auto_btn = self._btn(bar, "自动读牌", self.toggle_auto, color="#2d6cdf")
        self.auto_btn.pack(side="right", padx=6)

        self.status = tk.Label(bar, text="", bg=BG, fg=MUTED, font=("Microsoft YaHei", 10))
        self.status.pack(side="left", padx=16)

    def _build_body(self) -> None:
        body = tk.Frame(self.root, bg=BG)
        body.pack(fill="both", expand=True, padx=16, pady=4)

        left = tk.Frame(body, bg=PANEL, bd=0)
        left.pack(side="left", fill="both", expand=True)
        tk.Label(left, text="我的手牌", bg=PANEL, fg=MUTED,
                 font=("Microsoft YaHei", 10)).pack(anchor="w", padx=12, pady=(10, 0))
        self.hand_frame = tk.Frame(left, bg=PANEL)
        self.hand_frame.pack(fill="x", padx=10, pady=6)
        self.tip = tk.Label(left, text="", bg=PANEL, fg=MUTED, justify="left",
                            font=("Microsoft YaHei", 10), anchor="nw")
        self.tip.pack(fill="both", expand=True, padx=12, pady=(0, 10))

        right = tk.Frame(body, bg=PANEL, width=300)
        right.pack(side="right", fill="y", padx=(12, 0))
        right.pack_propagate(False)
        tk.Label(right, text="记牌器 · 外面还剩", bg=PANEL, fg=MUTED,
                 font=("Microsoft YaHei", 10)).pack(anchor="w", padx=12, pady=(10, 4))
        self.counter_frame = tk.Frame(right, bg=PANEL)
        self.counter_frame.pack(fill="x", padx=10)
        self.unseen_label = tk.Label(right, text="", bg=PANEL, fg=FG, justify="left",
                                     wraplength=270, font=("Microsoft YaHei", 10), anchor="nw")
        self.unseen_label.pack(fill="both", expand=True, padx=12, pady=10)

    def _build_footer(self) -> None:
        foot = tk.Frame(self.root, bg=BG)
        foot.pack(fill="x", padx=16, pady=(4, 14))

        top = tk.Frame(foot, bg=PANEL)
        top.pack(fill="x")
        self.advice_label = tk.Label(top, text="等待开始", bg=PANEL, fg=GOLD,
                                     font=("Microsoft YaHei", 24, "bold"), anchor="w")
        self.advice_label.pack(fill="x", padx=14, pady=(8, 0))
        self.reason_label = tk.Label(top, text="", bg=PANEL, fg=FG, anchor="w", justify="left",
                                     wraplength=940, font=("Microsoft YaHei", 10))
        self.reason_label.pack(fill="x", padx=14, pady=(2, 4))
        self.rank_label = tk.Label(top, text="", bg=PANEL, fg=MUTED, anchor="w",
                                   font=("Microsoft YaHei", 9))
        self.rank_label.pack(fill="x", padx=14, pady=(0, 8))

        row = tk.Frame(foot, bg=BG)
        row.pack(fill="x", pady=(8, 0))
        self.entry = tk.Entry(row, bg=PANEL, fg=FG, insertbackground=FG, bd=0,
                              font=("Consolas", 14))
        self.entry.pack(side="left", fill="x", expand=True, ipady=8, padx=(0, 8))
        self.entry.bind("<Return>", lambda _e: self.on_input())
        self.entry.bind("<Escape>", lambda _e: self.entry.delete(0, "end"))
        self.root.bind("<Control-z>", lambda _e: self.on_undo())
        self.entry.focus_set()

        self.hint_label = tk.Label(row, text="输牌面回车", bg=BG, fg=MUTED,
                                   font=("Microsoft YaHei", 9))
        self.hint_label.pack(side="left", padx=(0, 8))

        self._btn(row, "过", self.on_pass, color="#9aa4b8").pack(side="left", padx=4)
        self._btn(row, "建议", self.on_advice, color=GOLD, fg="#1a1a1a").pack(side="left", padx=4)

        self._build_keyboard(foot)

    def _build_keyboard(self, parent) -> None:
        """点选牌面，免得手打。左键加一张，右键去掉一张。"""
        kb = tk.Frame(parent, bg=BG)
        kb.pack(fill="x", pady=(8, 0))
        for r in range(15):
            b = tk.Button(kb, text=RANK_NAMES[r], width=3, bg=CARD_BG, fg=FG, bd=0,
                          activebackground=GOLD, activeforeground="#1a1a1a",
                          font=("Microsoft YaHei", 11, "bold"), cursor="hand2")
            b.config(command=lambda rr=r: self._tap(rr))
            b.bind("<Button-3>", lambda _e, rr=r: self._untap(rr))
            b.pack(side="left", padx=1)
        tk.Button(kb, text="清空", bg=PANEL, fg=MUTED, bd=0, font=("Microsoft YaHei", 10),
                  command=lambda: (self.entry.delete(0, "end"), self.entry.focus_set())
                  ).pack(side="left", padx=(10, 0))

    def _tap(self, rank: int) -> None:
        self.entry.insert("end", " " + RANK_NAMES[rank])
        self.entry.focus_set()

    def _untap(self, rank: int) -> None:
        text = self.entry.get()
        token = RANK_NAMES[rank]
        parts = text.split()
        if token in parts:
            parts.remove(token)
        self.entry.delete(0, "end")
        self.entry.insert(0, " ".join(parts))
        self.entry.focus_set()

    def _btn(self, parent, text, cmd, color=PANEL, fg=FG):
        b = tk.Button(parent, text=text, command=cmd, bg=color, fg=fg, bd=0,
                      activebackground=GOLD, activeforeground="#1a1a1a",
                      font=("Microsoft YaHei", 10), padx=12, pady=4, cursor="hand2")
        return b

    # ---------------- 渲染 ----------------
    def _render(self) -> None:
        for w in self.hand_frame.winfo_children():
            w.destroy()
        for i, r in enumerate(self.state.my_hand):
            on = i in self.selected
            lab = tk.Label(self.hand_frame, text=RANK_NAMES[r], bg=CARD_ON if on else CARD_BG,
                           fg="#1a1a1a" if on else FG, width=3, height=2,
                           font=("Microsoft YaHei", 12, "bold"), cursor="hand2")
            lab.grid(row=i // 10, column=i % 10, padx=2, pady=2)
            lab.bind("<Button-1>", lambda _e, idx=i: self._toggle(idx))
        self._render_counter()
        self._render_status()

    def _render_counter(self) -> None:
        for w in self.counter_frame.winfo_children():
            w.destroy()
        left = self.state.unseen()
        for r in range(15):
            n = left.get(r, 0)
            color = MUTED if n == 0 else (RED if n >= 3 else FG)
            cell = tk.Label(self.counter_frame, text=f"{RANK_NAMES[r]}\n{n}", bg=PANEL, fg=color,
                            font=("Microsoft YaHei", 9), width=3)
            cell.grid(row=r // 5, column=r % 5, padx=1, pady=2)
        self.unseen_label.config(text=unseen_pretty(self.state))

    def _render_status(self) -> None:
        st = self.state
        if not st.my_hand:
            self.status.config(text="粘贴 17 张手牌后回车开始")
            return
        nxt = st.next_seat()
        who = {0: "轮到你", 1: "轮到下家", 2: "轮到上家"}[nxt]
        role = "地主" if side(0, st.landlord_seat) == "landlord" else "农民"
        self.status.config(
            text=f"{role} · {who} · 手数 {hands_left(st.my_hand)} · "
                 f"牌力 {split_strength(st.my_hand):.1f} · 各家剩 {st.counts}")

        lines = []
        for p in st.history[-6:]:
            name = {0: "我", 1: "下家", 2: "上家"}[p.seat]
            lines.append(f"{name}: {'过' if p.combo is None else p.combo.text()}")
        self.tip.config(text="\n".join(lines) if lines else "还没有出牌记录")

    def _render_advice(self) -> None:
        adv = self.advice
        if adv is None:
            self.advice_label.config(text="点「建议」算一手", fg=MUTED)
            self.reason_label.config(text="")
            self.rank_label.config(text="")
            return
        self.advice_label.config(text=adv.headline(), fg=GREEN if adv.combo else "#ff9f45")
        self.reason_label.config(text=adv.reason)
        rows = " · ".join(f"{t} {v:.0%}" for t, v in adv.ranking[:5])
        self.rank_label.config(text=f"备选：{rows}" if rows else "")

    # ---------------- 交互 ----------------
    def _toggle(self, idx: int) -> None:
        if idx in self.selected:
            self.selected.discard(idx)
        else:
            self.selected.add(idx)
        self._render()

    def _landlord_seat(self) -> int:
        return {ROLE_OPTIONS[0]: 0, ROLE_OPTIONS[1]: 1, ROLE_OPTIONS[2]: 2}[self.role_var.get()]

    def on_reset(self) -> None:
        self.state = GameState()
        self.selected.clear()
        self.advice = None
        self.started = False
        self.entry.delete(0, "end")
        self.advice_label.config(text="粘贴 17 张手牌后回车开始", fg=MUTED)
        self.reason_label.config(text="")
        self.rank_label.config(text="")
        self._render()

    def on_undo(self) -> None:
        self.state.rewind()
        self.advice = None
        self._render()

    def on_pass(self) -> None:
        if not self.started:
            return
        seat = self.state.next_seat()
        self.state.push_pass(seat)
        if seat == 0:
            self.advice = None
        self._render()

    def on_input(self) -> None:
        text = self.entry.get().strip()
        if not text:
            return
        try:
            cards = parse(text)
        except ValueError as exc:
            self._flash(str(exc), RED)
            return

        if not self.started:
            self._start(cards)
            return

        seat = self.state.next_seat()
        if seat == 0:
            if self.selected:
                cards = [self.state.my_hand[i] for i in sorted(self.selected)]
            missing = [c for c in cards if c not in self.state.my_hand]
            if missing:
                self._flash(f"手里没有 {fmt(missing)}", RED)
                return
        try:
            self.state.push(seat, cards)
        except ValueError as exc:
            self._flash(str(exc), RED)
            return
        self.selected.clear()
        self.entry.delete(0, "end")
        self.advice = None
        self._render()
        if self.state.next_seat() == 0:
            self.on_advice()

    def _start(self, cards: list[int]) -> None:
        if len(cards) < 17:
            self._flash(f"手牌只有 {len(cards)} 张，至少 17 张", RED)
            return
        self.state = GameState(my_hand=sorted(cards), landlord_seat=self._landlord_seat(),
                               first_seat=self._landlord_seat())
        n = len(cards)
        if self.state.landlord_seat == 1:
            others = [20, 17]
        elif self.state.landlord_seat == 2:
            others = [17, 20]
        else:
            others = [17, 17]
        self.state.counts = [n, others[0], others[1]]
        self.started = True
        self.selected.clear()
        self.entry.delete(0, "end")
        self._render()
        if self.state.next_seat() == 0:
            self.on_advice()
        else:
            self.advice_label.config(text="等地主先出牌", fg=MUTED)

    def on_advice(self) -> None:
        if not self.started or not self.state.my_hand:
            return
        try:
            self.advice = suggest(self.state, samples=60)
        except Exception as exc:  # noqa: BLE001
            self._flash(f"计算出错：{exc}", RED)
            return
        self._render_advice()
        if self.advice.combo is not None:
            self.selected = self._match_selection(self.advice.combo)
            self._render()

    def _match_selection(self, combo) -> set[int]:
        need = list(combo.cards)
        out: set[int] = set()
        for i, r in enumerate(self.state.my_hand):
            if r in need:
                need.remove(r)
                out.add(i)
        return out

    def _flash(self, msg: str, color: str = MUTED) -> None:
        self.hint_label.config(text=msg, fg=color)
        self.root.after(2500, lambda: self.hint_label.config(text="输牌面回车", fg=MUTED))

    # ---------------- 自动读屏 ----------------
    def toggle_auto(self) -> None:
        if self.auto_thread is not None and self.auto_thread.is_alive():
            self.auto_stop = True
            self.auto_btn.config(text="自动读牌")
            self._flash("已停止读屏")
            return
        self.auto_stop = False
        self.auto_sig = ""
        self.auto_btn.config(text="停止读牌")
        self.auto_thread = threading.Thread(target=self._auto_loop, daemon=True)
        self.auto_thread.start()
        self._flash("正在读屏…", GREEN)

    def _auto_loop(self) -> None:
        from ddzcore.auto import AutoCoach

        try:
            if self.reader is None:
                self.reader = AutoCoach()
            reader = self.reader
        except Exception as exc:  # noqa: BLE001
            self.queue.put(("error", f"读屏初始化失败：{exc}"))
            self.auto_stop = True
            return

        while not self.auto_stop:
            try:
                snap = reader.snapshot()
            except Exception as exc:  # noqa: BLE001
                self.queue.put(("error", str(exc)))
                time.sleep(1.0)
                continue
            sig = f"{snap.hand}|{sorted(snap.counter.items())}|{snap.my_turn}|{snap.table}"
            adv = st = None
            if snap.my_turn and snap.hand and sig != self.auto_sig:
                self.auto_sig = sig
                try:
                    adv, st = reader.advise(snap)
                except Exception as exc:  # noqa: BLE001
                    self.queue.put(("error", str(exc)))
            self.queue.put(("snap", (snap, adv, st)))
            time.sleep(0.6)

    def _poll(self) -> None:
        try:
            while True:
                kind, payload = self.queue.get_nowait()
                if kind == "snap":
                    self._apply_snapshot(*payload)
                else:
                    self._flash(payload, RED)
        except queue.Empty:
            pass
        self.root.after(150, self._poll)

    def _apply_snapshot(self, snap, adv, st) -> None:
        changed = snap.hand != self.state.my_hand
        if snap.landlord is not None:
            self.role_var.set(ROLE_OPTIONS[snap.landlord])
        if snap.hand:
            self.state.my_hand = list(snap.hand)
            self.started = True
        self.state.counter = dict(snap.counter)
        if st is not None:
            self.state.counts = list(st.counts)
            self.state.landlord_seat = st.landlord_seat
            self.state.first_seat = st.first_seat
            self.state.history = list(st.history)
        self.selected.clear()
        if changed or adv is not None:
            self._render()
        if adv is not None:
            self.advice = adv
            self._render_advice()
            if adv.combo is not None:
                self.selected = self._match_selection(adv.combo)
                self._render()
        if not snap.my_turn:
            self.advice_label.config(text="等对手…", fg=MUTED)


def main() -> int:
    root = tk.Tk()
    Coach(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
