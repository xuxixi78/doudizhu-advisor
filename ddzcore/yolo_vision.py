"""YOLO 识别层：与 vision.Screen 接口兼容，可直接替换。

为什么要有它：
  模板匹配靠固定像素坐标和皮肤截图，窗口一变、界面一换就失效（这是前几版
  反复返工的原因）。这里改成在**原始分辨率**上做目标检测：
    - 缩放：不再 resize 到 1440x810（resize 会糊掉牌角），尺度由牌自身高度反推；
    - 区域：手牌/上家/下家/底牌的位置由检测结果聚类得出，不用写死坐标；
    - 记牌器、按钮、地主标记这类「形状固定、状态少」的东西仍走模板，
      但坐标统一经 Calibrator 换算。

权重：assets/yolo/best.pt（yolov11s768，15 类，按点数不分花色）
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .layout import Calibrator, bootstrap_zones
from .paths import assets_dir
from .vision import Screen as TplScreen

WEIGHTS = assets_dir() / "yolo" / "best.pt"
IMGSZ = (480, 768)

# 连续这么多帧一致才采纳。0.6 秒轮询下约 1.2 秒确认。
# 桌面牌在出牌动画/遮挡期会被识别成「三张」「炸弹」「三带一」来回变，
# 不做平滑的话 last 每帧都在变，建议跟着一起跳（实测一局里桌面变了 21 次）。
STABLE_NEED = 2

# YOLO 类别名 -> ddzcore 的 rank（3=0 … 2=12 小王=13 大王=14）
RANK_OF = {"three": 0, "four": 1, "five": 2, "six": 3, "seven": 4, "eight": 5,
           "nine": 6, "ten": 7, "J": 8, "Q": 9, "K": 10, "A": 11,
           "two": 12, "joker": 13, "JOKER": 14}
RANK_LIMIT = {r: 4 for r in range(13)}
RANK_LIMIT[13] = 1
RANK_LIMIT[14] = 1


@dataclass
class Det:
    x0: float
    y0: float
    x1: float
    y1: float
    name: str
    conf: float

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2

    @property
    def rank(self) -> int:
        return RANK_OF.get(self.name, -1)


class YoloScreen(TplScreen):
    """替换 Screen 用。除 grab 返回值（原始分辨率）外，接口与父类一致。"""

    def __init__(self, image: np.ndarray | None = None) -> None:
        super().__init__()
        if not WEIGHTS.exists():
            raise FileNotFoundError(f"缺少识别权重：{WEIGHTS}")
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # noqa: BLE001
            raise ImportError("没装 ultralytics，先运行 pip install ultralytics") from exc

        self.model = YOLO(str(WEIGHTS))
        self.cal = Calibrator()
        self.cal.confirmed = False
        self._dets: list[Det] = []
        self._cache_key = None
        self.last_zones: dict[str, tuple[int, int, int, int]] = {}
        self._offline = image is not None
        self._stable_cache: dict[str, object] = {}
        self._pending: dict[str, tuple[object, int]] = {}

    # ---------- 时序平滑 ----------
    def _stable(self, key: str, value, need: int = STABLE_NEED):
        """连续 need 帧一致才采纳新值，否则沿用上一次稳定的值。

        识别在出牌动画、遮挡、叠牌时会出现「同一手牌被读成三张 / 炸弹 / 三带一」
        的来回跳变。不平滑的话，上层看到的就是「桌面每帧都不一样」，
        于是每帧重算建议——这正是用户感觉「建议一直在变、很混乱」的来源。
        """
        if key not in self._stable_cache:
            self._stable_cache[key] = value
            return value
        prev = self._stable_cache[key]
        if value == prev:
            self._pending.pop(key, None)
            return prev
        pv, count = self._pending.get(key, (None, 0))
        count = count + 1 if value == pv else 1
        self._pending[key] = (value, count)
        if count >= need:
            self._stable_cache[key] = value
            self._pending.pop(key, None)
            return value
        return prev

    def reset_smoothing(self) -> None:
        """新一局开始时清掉平滑状态，否则新局的第一手会被上一局的旧值挡住。"""
        self._stable_cache.clear()
        self._pending.clear()

    # ---------- 截图：不 resize ----------
    def grab(self) -> np.ndarray:
        """抓客户区，**保持原始分辨率**。

        父类 grab() 会 resize 回 1440x810，那是给模板匹配用的；
        对 YOLO 来说这一步会把牌角糊掉，窗口放大时还会白丢分辨率。
        """
        import ctypes
        import ctypes.wintypes as wt

        from .vision import _bitmap_info, find_window, gdi32, user32

        if not self.hwnd:
            self.hwnd = find_window()
        if not self.hwnd:
            raise RuntimeError("找不到斗地主窗口，先把游戏打开")
        rect = wt.RECT()
        user32.GetWindowRect(self.hwnd, ctypes.byref(rect))
        w, h = rect.right - rect.left, rect.bottom - rect.top
        hdc = user32.GetWindowDC(self.hwnd)
        mem = gdi32.CreateCompatibleDC(hdc)
        bmp = gdi32.CreateCompatibleBitmap(hdc, w, h)
        old = gdi32.SelectObject(mem, bmp)
        try:
            user32.PrintWindow(self.hwnd, mem, 3)
            info = _bitmap_info(w, h)
            buf = ctypes.create_string_buffer(w * h * 4)
            gdi32.GetDIBits(mem, bmp, 0, h, buf, ctypes.byref(info), 0)
            arr = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 4)
            img = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
        finally:
            gdi32.SelectObject(mem, old)
            gdi32.DeleteObject(bmp)
            gdi32.DeleteDC(mem)
            user32.ReleaseDC(self.hwnd, hdc)

        pt = wt.POINT(0, 0)
        user32.ClientToScreen(self.hwnd, ctypes.byref(pt))
        wr = wt.RECT()
        user32.GetWindowRect(self.hwnd, ctypes.byref(wr))
        ox, oy = pt.x - wr.left, pt.y - wr.top
        cr = wt.RECT()
        user32.GetClientRect(self.hwnd, ctypes.byref(cr))
        cw, ch = cr.right - cr.left, cr.bottom - cr.top
        if cw <= 0 or ch <= 0 or ox + cw > img.shape[1] or oy + ch > img.shape[0]:
            ox, oy, cw, ch = 0, 0, img.shape[1], img.shape[0]
        crop = img[oy:oy + ch, ox:ox + cw]
        if crop.size == 0:
            crop = img
        self.client_size = (cw, ch)
        return crop

    # ---------- 检测（一帧只跑一次） ----------
    def _run(self, img: np.ndarray) -> list[Det]:
        r = self.model.predict(img, imgsz=IMGSZ, conf=0.25, iou=0.5, verbose=False)[0]
        dets: list[Det] = []
        if r.boxes is not None and len(r.boxes):
            for xyxy, c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
                name = self.model.names[int(c)]
                if name in RANK_OF:
                    dets.append(Det(float(xyxy[0]), float(xyxy[1]), float(xyxy[2]),
                                    float(xyxy[3]), name, float(s)))
        dets.sort(key=lambda d: d.cx)
        return dets

    def detect(self, img: np.ndarray) -> list[Det]:
        key = (img.__array_interface__["data"][0], img.shape)
        if key != self._cache_key:
            self._cache_key = key
            self._frame_shape = img.shape[:2]          # (h, w)，区域划分要用
            self._dets = self._run(img)
            self.cal.update(img, [[d.x0, d.y0, d.x1, d.y1] for d in self._dets])
            self._rebuild_zones()
        return self._dets

    def _rebuild_zones(self) -> None:
        """区域按**相对位置**划分（手牌总在画面底部），不按数量多少。

        按数量会把「两家出牌 + 我出的牌 + 底牌」当成手牌：实测读出手牌 36 张，
        每帧结果都不同，建议于是乱跳。
        """
        boxes = [[d.x0, d.y0, d.x1, d.y1] for d in self._dets]
        h, w = getattr(self, "_frame_shape", (0, 0))
        zones = bootstrap_zones(boxes, frame_h=h, frame_w=w)
        self.last_zones = {z.name: z.as_box() for z in zones}

    # ---------- 牌面 ----------
    @staticmethod
    def _dedupe(dets: list[Det]) -> list[Det]:
        """同一排牌里两个框中心挨得太近 = 同一张牌被检出两次，保留置信度高的。

        阈值用**相邻中心距的中位数**（真实牌步长）的一半。
        不能用牌宽：检测框有的框整张牌、有的只框牌角，宽度不稳定，
        拿它当阈值会把叠得紧的正常相邻牌误删。
        也必须在区域内调用——手牌与出牌区的 x 会重叠，全画面去重会把两张真牌合成一张。
        """
        if len(dets) < 3:
            return dets
        xs = sorted(d.cx for d in dets)
        gaps = sorted(b - a for a, b in zip(xs, xs[1:]) if b - a > 1.0)
        if not gaps:
            return dets
        thr = gaps[len(gaps) // 2] * 0.5
        kept: list[Det] = []
        for d in sorted(dets, key=lambda x: x.cx):
            if kept and d.cx - kept[-1].cx < thr:
                if d.conf > kept[-1].conf:
                    kept[-1] = d
            else:
                kept.append(d)
        return kept

    def read_hand(self, img: np.ndarray) -> list[int]:
        dets = self.detect(img)
        hand = self._dedupe(self._zone_of(dets, "hand"))
        ranks = [d.rank for d in sorted(hand, key=lambda d: d.cx) if d.rank >= 0]
        # 手牌不做时序平滑：刚出的牌要多留一帧会看起来像「没出掉」。
        # 误多读的张数由上层（auto.snapshot_from）按「局内手牌只减不增」剔除。
        return self._sanitize(ranks)

    def read_table(self, img: np.ndarray, who: str) -> list[int]:
        dets = self.detect(img)
        if who == "上家":
            group = self._zone_of(dets, "table_left")
        elif who == "下家":
            group = self._zone_of(dets, "table_right")
        else:
            group = self._middle_table(dets)
        group = self._dedupe(group)
        raw = tuple(d.rank for d in sorted(group, key=lambda d: d.cx) if d.rank >= 0)
        # 桌面牌走平滑：这一手牌要连续两帧读成同一组才认，消除动画期抖动
        return list(self._stable(f"table_{who}", raw))

    # ---------- 辅助 ----------
    def _zone_of(self, dets: list[Det], name: str) -> list[Det]:
        """严格按检测框中心是否落在区域内判断，不加纵向 padding。

        区域每帧都按当前检测结果重算，本来就是紧的；加 padding 会把上一手
        桌面牌吃进手牌（实测 17 张读成 21 张）。
        """
        z = self.last_zones.get(name)
        if not z:
            return []
        x, y, w, h = z
        pad_x = int(0.02 * w)
        return [d for d in dets
                if x - pad_x <= d.cx <= x + w + pad_x and y <= d.cy <= y + h]

    def _middle_table(self, dets: list[Det]) -> list[Det]:
        """我打出去的牌：手牌上方、左右两区之间。"""
        hand = self.last_zones.get("hand")
        left = self.last_zones.get("table_left")
        right = self.last_zones.get("table_right")
        if not hand:
            return []
        lo = left[0] + left[2] if left else 0
        hi = right[0] if right else 10 ** 6
        y_top = (min(left[1], right[1]) - 40) if (left and right) else 0
        return [d for d in dets if lo <= d.cx <= hi and y_top <= d.cy <= hand[1]]

    @staticmethod
    def _sanitize(ranks: list[int]) -> list[int]:
        """牌面物理约束自检：每种牌不超上限就原样返回，超了整帧丢弃。

        丢弃比猜一个安全：空手牌会让上层保持上一帧状态；猜错会把整局搞乱。
        """
        for r, n in Counter(ranks).items():
            if n > RANK_LIMIT.get(r, 4):
                return []
        return ranks

    # ---------- 需要模板的部分：内部换算回基准坐标 ----------
    def _to_base(self, img: np.ndarray) -> np.ndarray:
        if img.shape[1] == 1440 and img.shape[0] == 810:
            return img
        return cv2.resize(img, (1440, 810), interpolation=cv2.INTER_AREA)

    def read_counter(self, img: np.ndarray) -> dict[int, int]:
        return super().read_counter(self._to_base(img))

    def my_turn(self, img: np.ndarray) -> bool:
        """轮到我出牌了吗。

        不再只看 (430,478,130,62) 这个写死的格子——窗口比例或 UI 一变，
        那个格子就永远落不到按钮上，于是界面永久停在「等对手」。

        现在两级判定：
          1. 先看原来那个精确格子；
          2. 不中就在整条底部按钮带里找「亮色块」，用滑动窗口取最大占比。
        亮色取橙 + 绿两族：出牌键高亮时是橙的，「提示/不出」有些皮肤是绿的。
        扫描范围避开了右下角的「排序 / 聊天」。
        """
        base = self._to_base(img)
        hsv = cv2.cvtColor(base, cv2.COLOR_BGR2HSV)
        mask = (cv2.inRange(hsv, (10, 110, 140), (32, 255, 255))
                | cv2.inRange(hsv, (35, 90, 120), (85, 255, 255)))

        from .vision import PLAY_BTN_BOX

        x, y, w, h = PLAY_BTN_BOX
        if float(mask[y:y + h, x:x + w].mean() / 255) > 0.25:
            return True

        band = mask[470:560, 280:1160]
        if band.size == 0:
            return False
        col = band.mean(axis=0) / 255.0
        win = 130
        if len(col) < win:
            return False
        smooth = np.convolve(col, np.ones(win) / win, mode="valid")
        return float(smooth.max()) > 0.35

    def read_landlord(self, img: np.ndarray) -> int | None:
        return super().read_landlord(self._to_base(img))

    def bottom_shown(self, img: np.ndarray) -> bool:
        return super().bottom_shown(self._to_base(img))

    def result_screen(self, img: np.ndarray) -> bool:
        return super().result_screen(self._to_base(img))
