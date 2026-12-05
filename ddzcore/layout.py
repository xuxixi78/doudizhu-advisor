"""窗口自标定布局：从一帧画面推出缩放比与各区域坐标，之后只靠窗口尺寸换算。

设计原则：
  1. 能从检测结果推出来的，绝不硬编码；
  2. 硬编码只保留「基准分辨率下的参考值」，且必须能被实测值覆盖；
  3. 任何时刻保留一份已被验证的 scale，画面读不到时退回上一份，而不是当成 1.0。

用法：
    cal = Calibrator()
    cal.update(frame, dets)            # 每帧喂一次
    x, y = cal.screen(682, 636)        # 基准坐标 -> 当前画面坐标
    box  = cal.rect((180, 526, 1100, 158))
"""
from __future__ import annotations

import statistics
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

BASE_W, BASE_H = 1440, 810
CARD_H_BASE = 50.6      # 1440x810 下 YOLO 检测框的中位高度（多帧实测 50.1~51.2）
SCALE_TOL = 0.03        # 与已验证 scale 相差超过 3% 就判为窗口变了
HISTORY = 15            # 滑动窗口长度


def content_box(img: np.ndarray, dark: float = 14.0, flat: float = 6.0) -> tuple[int, int, int, int]:
    """有效渲染区（去 letterbox 黑边）。"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    cols = np.where(~((gray.mean(axis=0) < dark) & (gray.std(axis=0) < flat)))[0]
    rows = np.where(~((gray.mean(axis=1) < dark) & (gray.std(axis=1) < flat)))[0]
    if not len(cols) or not len(rows):
        return 0, 0, img.shape[1], img.shape[0]
    x0, y0 = int(cols[0]), int(rows[0])
    return x0, y0, int(cols[-1]) - x0 + 1, int(rows[-1]) - y0 + 1


def scale_from_client(box: tuple[int, int, int, int]) -> float:
    _, _, w, h = box
    return (w / BASE_W + h / BASE_H) / 2.0


def scale_from_cards(boxes: list[list[float]], base_h: float = CARD_H_BASE) -> float:
    """用检测框高度反推缩放比。box 是 [x0,y0,x1,y1]。"""
    if not boxes:
        return 0.0
    hs = sorted(b[3] - b[1] for b in boxes)
    return statistics.median(hs) / base_h


@dataclass
class Zone:
    name: str
    x0: int
    y0: int
    x1: int
    y1: int
    n: int

    def as_box(self) -> tuple[int, int, int, int]:
        return self.x0, self.y0, self.x1 - self.x0, self.y1 - self.y0


def bootstrap_zones(boxes: list[list[float]], frame_h: int = 0, frame_w: int = 0,
                    hand_ratio: float = 0.65, bottom_ratio: float = 0.20) -> list[Zone]:
    """按位置分出 底牌 / 上家出牌 / 下家出牌 / 手牌。

    用**相对位置**而不是「数量最多的那簇」：对手两家一起出牌时桌面牌能到
    十几张，比手牌还多，按数量判定会把桌面当成手牌——实测读出手牌 36 张
    （手牌 17 + 上家 6 + 下家 5 + 我出的 5 + 底牌 3）。

    斗地主界面的布局是不变量，跟分辨率无关：
      - 手牌永远在画面最下方（中心 y > 65% 画面高）
      - 底牌在最上方（< 20%）且最多 5 张
      - 出牌区在中间，左右两家按 x 分开
    """
    if not boxes:
        return []
    if not frame_h:
        hi = max(b[3] for b in boxes)
        frame_h = int(hi * 1.15) or 810
    if not frame_w:
        frame_w = int(max(b[2] for b in boxes) * 1.1) or 1440

    def cy(b: list[float]) -> float:
        return (b[1] + b[3]) / 2 / frame_h

    def cy_mid(b: list[float]) -> float:
        return (b[1] + b[3]) / 2

    hand = [b for b in boxes if cy(b) > hand_ratio]
    bottom = [b for b in boxes if cy(b) < bottom_ratio]
    middle = [b for b in boxes if b not in hand and b not in bottom]

    # 相对位置没命中任何手牌（布局异常/画面被裁），退回按 y 聚类
    if not hand:
        med_h = statistics.median(b[3] - b[1] for b in boxes)
        ordered = sorted(boxes, key=cy_mid)
        band = ordered[-1]
        top = cy_mid(band) - med_h
        hand = [b for b in ordered if cy_mid(b) >= top]
        middle = [b for b in boxes if b not in hand and b not in bottom]

    zones: list[Zone] = []

    def add(name: str, group: list[list[float]]) -> None:
        if not group:
            return
        zones.append(Zone(name, int(min(b[0] for b in group)), int(min(b[1] for b in group)),
                          int(max(b[2] for b in group)), int(max(b[3] for b in group)), len(group)))

    add("hand", hand)
    add("bottom", bottom)

    if middle:
        middle.sort(key=lambda b: b[0])
        med_h = statistics.median(b[3] - b[1] for b in boxes)
        groups: list[list[list[float]]] = []
        for b in middle:
            if groups and b[0] - groups[-1][-1][2] <= med_h * 2.0:
                groups[-1].append(b)
            else:
                groups.append([b])
        groups.sort(key=lambda g: min(x[0] for x in g))
        for i, g in enumerate(groups):
            add("table_left" if i == 0 else "table_right", g)
    return zones


@dataclass
class Calibrator:
    scale: float = 1.0
    ox: int = 0
    oy: int = 0
    confirmed: bool = False
    _hist: deque = field(default_factory=lambda: deque(maxlen=HISTORY))

    # ---------- 更新 ----------
    def update(self, img: np.ndarray | None, boxes: list[list[float]] | None = None) -> bool:
        """喂一帧；返回 True 表示缩放比发生了需要重新标定的变化。"""
        changed = False
        if img is not None:
            bx, by, _, _ = content_box(img)
            self.ox, self.oy = bx, by
            s_client = scale_from_client((bx, by, _w(img), _h(img)))
        else:
            s_client = 0.0

        s_card = scale_from_cards(boxes or [])

        # 牌高比客户区可靠得多（能感知游戏内 UI 缩放），有牌就用牌
        if s_card:
            self._hist.append(s_card)
            s_new = statistics.median(self._hist)
        elif s_client:
            s_new = s_client
        else:
            return False

        if self.confirmed and abs(s_new - self.scale) / self.scale > SCALE_TOL:
            changed = True
            self._hist.clear()
            if s_card:
                self._hist.append(s_card)
            s_new = s_card or s_client
        self.scale = s_new
        self.confirmed = True
        return changed

    # ---------- 换算 ----------
    def screen(self, bx: float, by: float) -> tuple[int, int]:
        """基准坐标 -> 当前画面坐标。"""
        return int(round(self.ox + bx * self.scale)), int(round(self.oy + by * self.scale))

    def rect(self, base: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        x, y = self.screen(base[0], base[1])
        return x, y, int(round(base[2] * self.scale)), int(round(base[3] * self.scale))

    def inverse(self, x: float, y: float) -> tuple[float, float]:
        """当前画面坐标 -> 基准坐标（拿检测框去对比旧常量时用）。"""
        return (x - self.ox) / self.scale, (y - self.oy) / self.scale

    def in_base(self, box: list[float]) -> tuple[float, float, float, float]:
        x0, y0 = self.inverse(box[0], box[1])
        x1, y1 = self.inverse(box[2], box[3])
        return x0, y0, x1, y1


def _w(img: np.ndarray) -> int:
    return img.shape[1]


def _h(img: np.ndarray) -> int:
    return img.shape[0]
