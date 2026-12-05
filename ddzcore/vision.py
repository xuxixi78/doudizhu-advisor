"""屏幕读取：从欢乐斗地主窗口里读出我的手牌、记牌器和场上牌。

基准分辨率 1440x810（客户区）。窗口被缩放时先抓整窗再 resize 回基准，
所以下面的坐标都是固定值，不随 DPI 变。
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
from pathlib import Path

import cv2
import numpy as np

BASE_W, BASE_H = 1440, 810
# 打包成 exe 后 assets 在临时解压目录，开发时在项目目录 —— 统一走 paths
from .paths import assets_dir  # noqa: E402

ASSETS = assets_dir()
TPL_DIR = ASSETS / "templates"
DIG_DIR = ASSETS / "digits"

HAND_BOX = (180, 526, 1100, 158)          # 我的手牌区
# 上界放到 526 而不是贴着手牌顶：点选/「提示」高亮时整排牌会往上抬十几像素，
# 牌角一顶出框就整张读不到——这正是「明明看得见却只认出几张」的常见原因。
# 下界 684 留够牌角高度，再往下就是背景，收窄反而更快。
COUNTER_ROW = (94, 134)                   # 记牌器数字行的 y 范围
COUNTER_CENTERS = [105, 139, 174, 203, 233, 264, 292, 322, 352,
                   382, 412, 441, 470, 500, 529]
PLAY_BTN_BOX = (430, 478, 130, 62)        # 「出牌」按钮
TABLE_BOXES = {
    # 宽 250 只够放五张牌：地主一出手就是六连顺（3 4 5 6 7 8）时，最右那张
    # 掉在框外，读出来是 4~5 张不连续的牌 → detect 失败 → 上层当成「桌上没牌」，
    # 于是给出「自由出牌」的建议（典型症状：地主出顺子，推荐你出对二）。
    # 放宽到 340 能装下七张，误命中靠 read_table 里的孤立点过滤挡。
    "上家": (280, 318, 340, 100),
    "下家": (860, 318, 340, 100),
    "我": (520, 400, 400, 120),
}
LANDLORD_BOXES = {              # 地主标记的三个可能位置
    2: (95, 165, 210, 150),
    # 右边那家的标记贴在头像右上方，实测中心在 x≈1286——旧框只到 1255，
    # 一直差 30px 盖不到，所以「下家是地主」永远认不出、张数按农民算。
    1: (1130, 145, 310, 190),
    0: (10, 600, 200, 210),
}
BOTTOM_BOX = (660, 50, 140, 65)  # 顶部三张底牌：翻开就说明地主已定

CARDS = ["3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A", "2", "X", "D"]
CARD_RANK = {c: i for i, c in enumerate(CARDS)}
COUNTER_ORDER = list(range(14, -1, -1))   # 记牌器从左到右：大王…3

LOCATE_THR = 0.62          # 定位候选点：宁低勿高，后面还要逐位比对
CLASSIFY_THR = 0.58        # 逐位分类的接受阈值
CARD_STEP = 28             # 手牌相邻两张的最小 x 步长，比它近就是同一张
KING_LOCATE_THR = 0.72     # 王模板只有 21x28，面积小、误命中多，定位阈值单独抬
TABLE_THR = 0.72           # 桌面牌比手牌小，噪声大，阈值要高一档
TABLE_STEP = 22            # 桌面相邻牌的 x 步长，比它近就是同一张
DIGIT_THR = 0.58           # 记牌器数字模板的接受阈值
DIGIT_MIN_CELLS = 10       # 15 格里至少这么多格读到数字，才认为记牌器真在显示

user32 = ctypes.windll.user32
gdi32 = ctypes.windll.gdi32
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:  # noqa: BLE001
    user32.SetProcessDPIAware()


def _imread(path: Path) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def find_window() -> int:
    """按标题找游戏窗口（不写死窗口类名）。"""
    found: list[int] = []

    @ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
    def cb(hwnd, _):
        if not user32.IsWindowVisible(hwnd):
            return True
        n = user32.GetWindowTextLengthW(hwnd)
        if n:
            buf = ctypes.create_unicode_buffer(n + 1)
            user32.GetWindowTextW(hwnd, buf, n + 1)
            if "欢乐斗地主" in buf.value:
                found.append(hwnd)
        return True

    user32.EnumWindows(cb, 0)
    if not found:
        raise RuntimeError("没找到「欢乐斗地主」窗口，先把游戏开起来")
    return found[0]


class Screen:
    def __init__(self, image: np.ndarray | None = None) -> None:
        self.hwnd = 0 if image is not None else 0
        self._offline = image is not None
        self.counter_ok = True      # 最近一次 read_counter 是否读到真的记牌器
        self.samples = {}
        for p in sorted(TPL_DIR.glob("*.png")):
            img = _imread(p)
            if img is not None:
                self.samples[p.stem] = img
        self.digits = {}
        for p in sorted(DIG_DIR.glob("*.png")):
            img = _imread(p)
            if img is not None:
                self.digits[int(p.stem)] = img

    # ---------- 截图 ----------
    def grab(self) -> np.ndarray:
        if not self.hwnd:
            self.hwnd = find_window()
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

        croft = wt.POINT(0, 0)
        user32.ClientToScreen(self.hwnd, ctypes.byref(croft))
        wr = wt.RECT()
        user32.GetWindowRect(self.hwnd, ctypes.byref(wr))
        ox, oy = croft.x - wr.left, croft.y - wr.top
        cr = wt.RECT()
        user32.GetClientRect(self.hwnd, ctypes.byref(cr))
        cw, ch = cr.right - cr.left, cr.bottom - cr.top
        if cw <= 0 or ch <= 0 or ox + cw > img.shape[1] or oy + ch > img.shape[0]:
            ox, oy, cw, ch = 0, 0, img.shape[1], img.shape[0]
        crop = img[oy:oy + ch, ox:ox + cw]
        if crop.size == 0:
            crop = img
        if crop.shape[:2] != (BASE_H, BASE_W):
            # 窗口被缩小时 INTER_AREA 最干净；被放大时 AREA 会退化成近似双线性，
            # 糊成一团，数字和牌角都跟着糊，所以按方向选插值。
            interp = cv2.INTER_LINEAR if crop.shape[0] < BASE_H else cv2.INTER_AREA
            crop = cv2.resize(crop, (BASE_W, BASE_H), interpolation=interp)
        self.client_size = (cw, ch)
        return crop

    # ---------- 读牌 ----------
    def read_hand(self, img: np.ndarray) -> list[int]:
        """读我的手牌。

        两步走，别混在一起：
          1) 定位：所有 m* 模板的响应并集，按分数降序做非极大值抑制（x 相距
             不到一个牌步长的算同一张牌）。手牌是叠着的，只露出左上角，
             单靠某一个模板不一定命中，所以并集比逐模板阈值更稳。
          2) 分类：每个位点用 15 个模板各自取局部最大分再 argmax。不能
             「谁过阈值谁算数」——3 和 8、6 和 9 形状太像，会互相抢位。
        """
        x, y, w, h = HAND_BOX
        roi = img[y:y + h, x:x + w]
        hits: list[tuple[float, int, int]] = []           # (score, x, y)
        for name, tpl in self.samples.items():
            if not name.startswith("m"):
                continue
            card = name[1:]
            if card not in CARD_RANK:
                continue
            th, tw = tpl.shape[:2]
            if th > roi.shape[0] or tw > roi.shape[1]:
                continue
            thr = KING_LOCATE_THR if card in ("X", "D") else LOCATE_THR
            res = cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED)
            ys, xs = np.where(res >= thr)
            for px, py in zip(xs, ys):
                hits.append((float(res[py, px]), int(px + x), int(py + y)))

        hits.sort(key=lambda z: -z[0])
        kept: list[tuple[int, int]] = []
        for _, px, py in hits:
            if all(abs(px - qx) > CARD_STEP for qx, _ in kept):
                kept.append((px, py))
        kept.sort()
        kept = _drop_isolated(kept)

        out: list[int] = []
        for px, py in kept:
            rank, _score = self._classify(img, px, py)
            if rank is not None:
                out.append(rank)
        return sorted(out)

    def _classify(self, img: np.ndarray, x: int, y: int, pad: int = 4,
                  prefix: str = "m"):
        """在一个牌位点上比全部同前缀模板，返回 (rank, score)。

        每个模板用自己的尺寸开窗（不共用一个固定大小的窗），否则大模板会被
        窗口边界截断，小模板又会吃到隔壁牌的笔画。
        """
        scores: dict[str, float] = {}
        for name, tpl in self.samples.items():
            if not name.startswith(prefix):
                continue
            card = name[1:]
            if card not in CARD_RANK:
                continue
            th, tw = tpl.shape[:2]
            x0, y0 = max(0, x - pad), max(0, y - pad)
            x1, y1 = min(img.shape[1], x + tw + pad), min(img.shape[0], y + th + pad)
            win = img[y0:y1, x0:x1]
            if win.shape[0] < th or win.shape[1] < tw:
                continue
            res = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED)
            scores[card] = float(res.max())
        if not scores:
            return None, 0.0
        best = max(scores, key=lambda c: scores[c])
        score = scores[best]
        if best in ("X", "D"):
            # 大小王的模板是从同一张红王截的，灰度完全一样，只能看颜色定大小
            box = (20, 20) if prefix == "o" else (22, 30)
            best = "D" if self._is_red(img, x, y, *box) else "X"
        thr = TABLE_THR if prefix == "o" else CLASSIFY_THR
        return (CARD_RANK[best], score) if score >= thr else (None, score)

    @staticmethod
    def _is_red(img: np.ndarray, x: int, y: int, w: int = 22, h: int = 30) -> bool:
        """这块牌面红不红。王的模板只有 21x28，框大了会被白底稀释，所以按模板尺寸量。"""
        roi = img[max(0, y):y + h, max(0, x):x + w]
        if roi.size == 0:
            return False
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        m1 = cv2.inRange(hsv, (0, 90, 90), (10, 255, 255))
        m2 = cv2.inRange(hsv, (156, 90, 90), (180, 255, 255))
        ratio = float(((m1 > 0) | (m2 > 0)).mean())
        return ratio > 0.12

    def read_counter(self, img: np.ndarray) -> dict[int, int]:
        """读游戏自带记牌器：返回 rank -> 外面还剩几张。

        数字行是固定间距的 15 格，但截图缩放会有几像素漂移，所以每格先按紧边界
        裁出数字、归一化到 24x32 再比模板，比整格比对稳得多。

        记牌器是付费道具，没开、或者被商店/任务弹窗压住时，这 15 格读出来全是
        垃圾。所以这里同时给出 `counter_ok`：格子里真的是数字的够不够多。
        调用方必须看它——把垃圾数字当成「外面还剩什么」，建议就全错了。
        """
        out: dict[int, int] = {}
        good = 0
        for i, cx in enumerate(COUNTER_CENTERS):
            rank = COUNTER_ORDER[i]
            patch = self._digit_patch(img, cx)
            if patch is None:
                out[rank] = 0
                continue
            best_val, best_score = 0, -9.0
            for val, tpl in self.digits.items():
                if tpl.shape[:2] != patch.shape[:2]:
                    continue
                res = cv2.matchTemplate(patch, tpl, cv2.TM_CCOEFF_NORMED)
                s = float(res.max())
                if s > best_score:
                    best_val, best_score = val, s
            if best_score < DIGIT_THR:
                out[rank] = 0
                continue
            out[rank] = best_val
            good += 1
        self.counter_ok = good >= DIGIT_MIN_CELLS
        return out

    @staticmethod
    def _digit_patch(img: np.ndarray, cx: int, pad: int = 11):
        """裁出格子中心的数字并归一化；蓝通道比底色暗，用它的暗像素定紧边界。

        返回 None 表示这格里不像数字（没开记牌器 / 被弹窗盖住 / 只有底色）。
        判据只看高度：记牌器数字约 20~26px 高，撑满整格（≈40px）说明是别的东西
        压在上面。宽度不能用——裁切窗口本身就是 22px 宽，数字挨着边，量不出东西，
        所以横向的真假交给后面的模板分数判。
        """
        p = img[COUNTER_ROW[0]:COUNTER_ROW[1], cx - pad:cx + pad]
        if p.size == 0:
            return None
        mask = p[:, :, 0] < 210
        ys, xs = np.where(mask)
        if len(xs) == 0:
            return None
        h = int(ys.max() - ys.min() + 1)
        if not (14 <= h <= 32):
            return None
        crop = p[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        if crop.size == 0:
            return None
        return cv2.resize(crop, (24, 32), interpolation=cv2.INTER_AREA)

    def my_turn(self, img: np.ndarray) -> bool:
        x, y, w, h = PLAY_BTN_BOX
        roi = img[y:y + h, x:x + w]
        if roi.size == 0:
            return False
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (10, 110, 140), (32, 255, 255))
        return float(mask.mean() / 255) > 0.25

    def read_table(self, img: np.ndarray, who: str, confidence: float = TABLE_THR) -> list[int]:
        """读某一家桌上亮着的牌。桌面牌比手牌小，用 o* 模板。

        和 read_hand 同一套路：定位用模板并集 + 非极大值抑制，分类用逐位 argmax。
        以前是「谁过阈值谁算数」，同一个位置常有好几个模板都能过（8 和 5、
        6 和 9 长得很像），谁先谁算数——那会把 88 读成 55。
        """
        x, y, w, h = TABLE_BOXES[who]
        roi = img[y:y + h, x:x + w]
        hits: list[tuple[float, int, int]] = []
        for name, tpl in self.samples.items():
            if not name.startswith("o"):
                continue
            card = name[1:]
            if card not in CARD_RANK:
                continue
            th, tw = tpl.shape[:2]
            if th > roi.shape[0] or tw > roi.shape[1]:
                continue
            res = cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED)
            ys, xs = np.where(res >= confidence)
            for px, py in zip(xs, ys):
                hits.append((float(res[py, px]), int(px + x), int(py + y)))

        hits.sort(key=lambda z: -z[0])
        kept: list[tuple[int, int]] = []
        for _, px, py in hits:
            if all(abs(px - qx) > TABLE_STEP for qx, _ in kept):
                kept.append((px, py))
        kept.sort()
        kept = _drop_isolated(kept)

        out: list[int] = []
        for px, py in kept:
            rank, _score = self._classify(img, px, py, prefix="o")
            if rank is not None:
                out.append(rank)
        return sorted(out)

    def result_screen(self, img: np.ndarray, threshold: float = 0.25) -> bool:
        """是不是停在结算页——底部那颗橙色「继续游戏」按钮就是标志。"""
        roi = img[720:790, 720:1000]
        if roi.size == 0:
            return False
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (10, 120, 160), (32, 255, 255))
        return float(mask.mean() / 255) > threshold

    def bottom_shown(self, img: np.ndarray, threshold: float = 0.15) -> bool:
        """顶部三张底牌翻开了没有。

        牌背是蓝色花纹，翻开后是白色牌面——量白色占比最稳，比模板匹配可靠
        （底牌的尺寸和手上牌不一样）。实测：翻开约 0.26、未翻开 0.02。

        但商店/任务/活动弹窗也是大片白（实测盖住这块时 0.82），只量白度会把
        「弹窗压在上面」当成「底牌已翻开」，进而误判成已进入打牌阶段。
        真牌面上有牌角笔画，纯白弹窗没有，所以再加一道深色像素检查。
        """
        x, y, w, h = BOTTOM_BOX
        roi = img[y:y + h, x:x + w]
        if roi.size == 0:
            return False
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        white = cv2.inRange(hsv, (0, 0, 170), (180, 45, 255))
        dark = cv2.inRange(hsv, (0, 0, 0), (180, 255, 90))
        white_ratio = float(white.mean() / 255)
        dark_ratio = float(dark.mean() / 255)
        self._bottom_white = white_ratio
        return white_ratio > threshold and dark_ratio >= 0.004

    def read_landlord(self, img: np.ndarray, confidence: float = 0.70) -> int | None:
        """谁头上有地主标记：0=我 1=下家(右) 2=上家(左)。认不出返回 None。

        两个判据：模板匹配（左家实测 0.98，非地主位置 0.41~0.54），
        以及地主标识那套金黄配色的占比（差值约 10 倍）。模板没过阈值时用颜色兜底。
        """
        tpl = self.samples.get("landlord")
        scores: dict[int, float] = {}
        golds: dict[int, float] = {}
        for seat, (x, y, w, h) in LANDLORD_BOXES.items():
            roi = img[y:y + h, x:x + w]
            if roi.size == 0:
                continue
            if tpl is not None and tpl.shape[0] <= roi.shape[0] and tpl.shape[1] <= roi.shape[1]:
                res = cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED)
                scores[seat] = float(res.max())
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            gold = cv2.inRange(hsv, (15, 120, 150), (35, 255, 255))
            golds[seat] = float(gold.mean() / 255)

        if scores:
            best = max(scores, key=lambda s: scores[s])
            if scores[best] >= confidence:
                return best
        if golds:
            order = sorted(golds, key=lambda s: -golds[s])
            top = golds[order[0]]
            second = golds[order[1]] if len(order) > 1 else 0.0
            if top > 0.045 and top > second * 2:
                return order[0]
        return None


def _drop_isolated(kept: list[tuple[int, int]], k: float = 1.8) -> list[tuple[int, int]]:
    """掐掉牌列两端的孤立点。

    手牌是等距排开的，因此「离最近邻居 1.8 个步长以上」的位点一定是背景花纹
    误命中——最典型的是手牌区左边缘那块空地，J 模板在缩放糊掉之后能混到 0.55。
    只在两端裁，中间的缺口是真空隙（比如刚出一张牌），不能动。
    """
    if len(kept) < 3:
        return kept
    step = float(np.median([b[0] - a[0] for a, b in zip(kept, kept[1:])]))
    if step <= 0:
        return kept
    while len(kept) >= 3 and kept[1][0] - kept[0][0] > step * k:
        kept = kept[1:]
    while len(kept) >= 3 and kept[-1][0] - kept[-2][0] > step * k:
        kept = kept[:-1]
    return kept


def _bitmap_info(w: int, h: int):
    class BIH(ctypes.Structure):
        _fields_ = [("biSize", wt.DWORD), ("biWidth", wt.LONG), ("biHeight", wt.LONG),
                    ("biPlanes", wt.WORD), ("biBitCount", wt.WORD), ("biCompression", wt.DWORD),
                    ("biSizeImage", wt.DWORD), ("biXPelsPerMeter", wt.LONG),
                    ("biYPelsPerMeter", wt.LONG), ("biClrUsed", wt.DWORD),
                    ("biClrImportant", wt.DWORD)]

    class BI(ctypes.Structure):
        _fields_ = [("bmiHeader", BIH), ("bmiColors", wt.DWORD * 3)]

    info = BI()
    info.bmiHeader.biSize = ctypes.sizeof(BIH)
    info.bmiHeader.biWidth = w
    info.bmiHeader.biHeight = -h
    info.bmiHeader.biPlanes = 1
    info.bmiHeader.biBitCount = 32
    return info
