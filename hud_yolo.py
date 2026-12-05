"""斗地主军师 · YOLO 版悬浮条。

和 hud.py 的区别：
  - 识别走 YOLO（ddzcore.yolo_vision），窗口大小随便改，不用标定坐标；
  - 不显示「理由」和出牌流水，只留：身份 / 建议 / 要压什么 / 外面剩 / 我的手牌。

操作：拖动移动 · 双击切迷你/详细 · 右键退出。
"""
from __future__ import annotations

import queue
import sys
import threading
import time
import tkinter as tk
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ddzcore.cards import RANK_NAMES  # noqa: E402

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
SHORT = f"{WIDTH}x64"
SEAT_NAME = {0: "我", 1: "下家", 2: "上家"}


def compact_hand(hand) -> str:
    """3 7 10×3 J×3 Q×4 K A×2 2 王 —— 短且看得懂。"""
    from collections import Counter

    cnt = Counter(hand)
    out: list[str] = []
    for r in sorted(cnt):
        name = RANK_NAMES[r]
        if name in ("小王", "大王"):
            out.append(name)
        elif cnt[r] > 1:
            out.append(f"{name}×{cnt[r]}")
        else:
            out.append(name)
    return " ".join(out)


def key_cards(counter: dict[int, int], limit: int = 7) -> str:
    rows = []
    for r in sorted(counter, reverse=True):
        if counter[r] > 0:
            rows.append(f"{RANK_NAMES[r]}×{counter[r]}")
        if len(rows) >= limit:
            break
    return " ".join(rows) if rows else "全部出完"


class Hud:
    def __init__(self, demo: bool = False) -> None:
        self.demo = demo
        self.root = tk.Tk()
        r = self.root
        r.overrideredirect(True)
        r.attributes("-topmost", True)
        r.attributes("-alpha", 0.92)
        r.configure(bg=BG)

        sw = r.winfo_screenwidth()
        self.pos = (max(0, sw - WIDTH - 24), 140)
        r.geometry(f"{TALL}+{self.pos[0]}+{self.pos[1]}")

        self.top = tk.Label(r, text="加载识别模型…", bg=BG, fg=BLUE, anchor="w",
                            font=("Microsoft YaHei", 10))
        self.top.pack(fill="x", padx=14, pady=(9, 0))

        self.rule1 = tk.Frame(r, bg=LINE, height=1)
        self.rule1.pack(fill="x", padx=14, pady=(5, 0))

        self.main = tk.Label(r, text="…", bg=BG, fg=MUTED, anchor="w",
                             font=("Microsoft YaHei", 22, "bold"))
        self.main.pack(fill="x", padx=12, pady=(2, 0))

        self.sub = tk.Label(r, text="", bg=BG, fg=FG, anchor="w", justify="left",
                            wraplength=WIDTH - 24, font=("Microsoft YaHei", 10))
        self.sub.pack(fill="x", padx=12)

        self.rule2 = tk.Frame(r, bg=LINE, height=1)
        self.rule2.pack(fill="x", padx=12, pady=(5, 0))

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
        self.hand.pack(fill="x", padx=12, pady=(2, 8))

        for w in (r, self.top, self.main, self.sub, self.counts,
                  self.outside, self.recent, self.hand):
            w.bind("<Button-1>", self._press)
            w.bind("<B1-Motion>", self._move)
            w.bind("<Double-Button-1>", self._toggle_size)
            w.bind("<Button-3>", lambda _e: self.root.destroy())

        self.q: queue.Queue = queue.Queue()
        self.compact = False
        self.current = None
        self.current_st = None
        self.last_len = 0
        self.hold_until = 0.0
        if demo:
            self._fill_demo()
            self.engine_name = "demo"
        else:
            self.engine_name = "…"
            threading.Thread(target=self._worker, daemon=True).start()
        r.after(120, self._poll)

    # ---------- 演示数据 ----------
    def _fill_demo(self) -> None:
        """用一局真实牌面渲染，方便看效果（不连游戏）。"""
        from ddzcore.auto import Snapshot
        from ddzcore.combo import detect
        from ddzcore.search import Advice
        from ddzcore.state import GameState, Played

        hand = [0, 1, 3, 4, 4, 4, 5, 7, 9, 9, 10, 10, 11, 11, 12, 12, 13]  # 3 4 6 7 7 7 8 10 QQ KK AA 22 小王
        snap = Snapshot(
            hand=sorted(hand),
            counter={14: 1, 12: 1, 11: 2, 10: 3, 8: 2, 6: 3, 5: 3, 2: 2},
            counter_ok=True,
            my_turn=True,
            table={"上家": [2, 2, 2, 2, 11, 6], "下家": [0, 0], "我": []},
            landlord=2,
        )
        last = detect([0, 0])          # 下家出的对子 3，轮到我压
        st = GameState(my_hand=list(snap.hand), landlord_seat=2, counts=[17, 20, 6])
        if last:
            st.history.append(Played(1, last))
        combo = detect([12, 12])       # 建议出对子 2
        adv = Advice(combo, 0.71, "", [])
        self.q.put(("info", "演示模式（未连接游戏）"))
        self.q.put(("snap", (snap, "play", adv, st, None, "上家:顺子[3 4 5 6 7]\n下家:不出")))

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
        extra = (self.sub, self.counts, self.outside, self.recent, self.hand)
        for w in extra:
            if self.compact:
                w.pack_forget()
        if not self.compact:
            self.sub.pack(fill="x", padx=12)
            self.counts.pack(fill="x", padx=12, pady=(4, 0))
            self.outside.pack(fill="x", padx=12, pady=(2, 0))
            self.recent.pack(fill="x", padx=12, pady=(4, 0))
            self.hand.pack(fill="x", padx=12, pady=(2, 8))
        for w in (self.rule2, self.rule3):
            if self.compact:
                w.pack_forget()
        if not self.compact:
            self.rule2.pack(fill="x", padx=12, pady=(5, 0))
            self.rule3.pack(fill="x", padx=12, pady=(5, 0))

    # ---------- 读屏 ----------
    def _worker(self) -> None:
        from ddzcore.auto import AutoCoach
        from ddzcore.yolo_vision import YoloScreen

        try:
            self.q.put(("info", "加载识别模型…"))
            screen = YoloScreen()
            self.q.put(("info", "加载决策引擎…"))
            reader = AutoCoach(screen=screen)
        except Exception as exc:  # noqa: BLE001
            self.q.put(("fatal", f"初始化失败：{exc}"))
            return

        self.q.put(("info", f"就绪（{reader.engine}）· 等牌局"))
        self.engine_name = reader.engine
        sig = ""
        while True:
            try:
                snap = reader.snapshot()
            except Exception as exc:  # noqa: BLE001
                self.q.put(("error", f"读屏失败：{exc}"))
                time.sleep(1.2)
                continue
            phase = AutoCoach.phase(snap)
            adv = st = None
            bid = None
            # 每帧都算，不再用 key 缓存。
            #
            # 缓存过之后出过一次很典型的怪事：局面已经变成「自由出牌」，
            # 但这一帧的 key 没变（或算了却失败），adv 是 None，
            # 而 _apply 在 adv is None 时不动 self.current ——
            # 屏幕上就留着上一手的「不出」，变成「自由出牌却让你不出」。
            try:
                if phase == "bid":
                    bid = reader.bid_advice(snap)
                elif phase == "play" and not getattr(snap, "table_bad", False):
                    adv, st = reader.advise(snap)
            except Exception as exc:  # noqa: BLE001
                self.q.put(("error", f"算牌失败：{exc}"))
            recent = reader.tracker.recent(3)
            self.q.put(("snap", (snap, phase, adv, st, bid, recent)))
            time.sleep(0.6)

    def _poll(self) -> None:
        try:
            while True:
                kind, payload = self.q.get_nowait()
                if kind == "snap":
                    self._apply(*payload)
                elif kind == "info":
                    self.top.config(text=payload, fg=MUTED)
                elif kind == "fatal":
                    self.top.config(text="启动失败", fg=RED)
                    self.main.config(text="—", fg=RED)
                    self.sub.config(text=str(payload)[:120])
                else:
                    self.top.config(text="读屏出错", fg=RED)
                    self.main.config(text="—", fg=RED)
                    self.sub.config(text=str(payload)[:120])
        except queue.Empty:
            pass
        except Exception as exc:  # noqa: BLE001
            self.top.config(text=f"界面异常：{exc}"[:60], fg=RED)
        self.root.after(150, self._poll)

    # ---------- 渲染 ----------
    def _apply(self, snap, phase: str, adv, st, bid, recent: str = "") -> None:
        if getattr(snap, "dark", False):
            self.current = None
            self.last_len = 0
            self.top.config(text="读不到画面", fg=RED)
            self.main.config(text="窗口最小化了", fg=ORANGE)
            self.sub.config(text="把欢乐斗地主还原出来，别最小化")
            self.counts.config(text="")
            self.outside.config(text="")
            self.recent.config(text="")
            self.hand.config(text="")
            return

        if phase == "idle":
            self.current = None
            self.last_len = 0
            if getattr(snap, "result", False):
                self.top.config(text="结算页", fg=MUTED)
                self.main.config(text="点「继续游戏」", fg=ORANGE)
                self.sub.config(text="开下一局自动接管")
            else:
                self.top.config(text="不在牌桌上", fg=MUTED)
                self.main.config(text="开一局", fg=MUTED)
                self.sub.config(text="发完牌自动接管")
            self.counts.config(text="")
            self.outside.config(text="")
            self.recent.config(text="")
            self.hand.config(text="")
            return

        if self.last_len and len(snap.hand) < self.last_len:
            self.hold_until = time.time() + 3.0
        self.last_len = len(snap.hand)
        # 建议每帧覆盖，adv 为 None 就真的清空——宁可不给，也别拿上一手的答案冒充这一手
        self.current = adv
        if adv is not None:
            self.current_st = st

        # 身份行（带上引擎名，出问题时一眼能看出是 DouZero 还是 PIMC 在给建议）
        engine = getattr(self, "engine_name", "…")
        landlord = st.landlord_seat if st else snap.landlord
        if phase == "bid":
            head, color = "叫牌阶段", BLUE
        elif landlord is None:
            head, color = ("地主 · 我先出" if len(snap.hand) >= 20 else "农民 · 地主未识别"), GOLD
        elif landlord == 0:
            head, color = "地主 · 我先出", GOLD
        else:
            head, color = f"农民 · 地主是{SEAT_NAME.get(landlord, '?')}", BLUE
        self.top.config(text=f"{head}    手牌 {len(snap.hand)}    [{engine}]", fg=color)

        # 大字：建议
        if phase == "bid" and bid is not None:
            verdict, detail = bid
            c = GREEN if verdict == "叫地主" else (ORANGE if verdict == "可以叫" else MUTED)
            self.main.config(text=verdict, fg=c)
            self.sub.config(text=detail)
        elif self.current is not None:
            cur = self.current
            self.main.config(text=cur.headline(), fg=ORANGE if cur.combo is None else GREEN)
            last = st.last_combo() if st else None
            if cur.combo is not None:
                hint = f"要压：{last.text()}" if last else "自由出牌"
                if last is None:
                    # 自由出牌却给出牌，顺带说一下别的选择里为什么没选
                    hint = "自由出牌 · 出这手最省手数"
            elif getattr(cur, "cannot", False):
                hint = f"压不过 {last.text()}" if last else "这手没牌能出"
            else:
                # 能压但主动让过 —— 多半是队友快走完，别抢他牌权。
                # 不写清楚的话，用户只看到「不出」，会以为程序坏了。
                mate = None
                if st is not None:
                    from ddzcore.state import side as _side
                    mates = [s for s in (1, 2) if _side(s, st.landlord_seat) == _side(0, st.landlord_seat)]
                    if mates:
                        mate = min(st.counts[s] for s in mates)
                hint = "主动让过"
                if mate is not None and mate <= 5:
                    hint += f" · 队友只剩 {mate} 张，不抢他牌权"
                elif last is not None:
                    hint += f" · 让 {last.text()}"
            if snap.my_turn:
                hint += "    ← 你的回合"
            self.sub.config(text=hint)
        elif getattr(snap, "table_bad", False):
            self.main.config(text="桌面牌没认全", fg=ORANGE)
            self.sub.config(text="这帧不给建议，半秒后自动重算")
        elif phase == "play":
            # 没算出建议。要分清两种：没人出牌（自由出牌却算不出来）vs 在等对手。
            last = st.last_combo() if st else None
            if last is None:
                self.main.config(text="重算中", fg=MUTED)
                self.sub.config(text="自由出牌 · 这帧没算出建议")
            else:
                self.main.config(text="等对手", fg=MUTED)
                self.sub.config(text=f"当前要压：{last.text()}")
        else:
            self.main.config(text="等对手", fg=MUTED)
            self.sub.config(text="等待对手出牌")

        if getattr(snap, "counter_ok", True):
            self.outside.config(text="外面剩 " + key_cards(snap.counter, limit=8), fg=GOLD)
        else:
            self.outside.config(text="外面剩 —— 记牌器没读到", fg=ORANGE)
        if st is not None:
            self.counts.config(text="下家 " + str(st.counts[1]) + " · 上家 " + str(st.counts[2]))
        else:
            self.counts.config(text="")
        # 窄条一行放不下三家流水，换行显示，每手一行更好扫
        self.recent.config(text=recent.replace(" | ", "\n") if recent else "")
        self.hand.config(text="我  " + compact_hand(snap.hand))

    def run(self) -> None:
        self.root.mainloop()


def main() -> int:
    Hud(demo="--demo" in sys.argv).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
