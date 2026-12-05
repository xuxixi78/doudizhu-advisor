"""生成应用图标：深色圆角 + 扑克牌 + 军师标识。输出 .ico 和 .png。"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT_ICO = ROOT / "assets" / "app.ico"
OUT_PNG = ROOT / "assets" / "app.png"

BG = (15, 17, 22, 255)
CARD = (238, 241, 246, 255)
GOLD = (255, 207, 77, 255)
DARK = (15, 17, 22, 255)
RED = (220, 70, 90, 255)

S = 512


def font(size: int) -> ImageFont.FreeTypeFont:
    for name in ("msyhbd.ttc", "msyh.ttc", "simhei.ttf"):
        p = Path(r"C:\Windows\Fonts") / name
        if p.exists():
            try:
                return ImageFont.truetype(str(p), size)
            except Exception:  # noqa: BLE001
                continue
    return ImageFont.load_default()


def draw_icon() -> Image.Image:
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)

    # 圆角底
    d.rounded_rectangle([16, 16, S - 16, S - 16], radius=96, fill=BG,
                        outline=(38, 42, 52, 255), width=6)

    # 后面一张牌（倾斜感用偏移模拟）
    d.rounded_rectangle([286, 118, 430, 400], radius=24, fill=(52, 58, 72, 255))
    # 前面一张牌
    d.rounded_rectangle([96, 100, 320, 420], radius=28, fill=CARD)

    # 牌面：黑桃
    cx, cy = 208, 250
    r = 58
    d.polygon([(cx, cy - r), (cx + r * 0.86, cy - r * 0.06),
               (cx + r * 0.60, cy + r * 0.52), (cx + r * 0.20, cy + r * 0.30),
               (cx + r * 0.36, cy + r * 0.86), (cx - r * 0.36, cy + r * 0.86),
               (cx - r * 0.20, cy + r * 0.30), (cx - r * 0.60, cy + r * 0.52),
               (cx - r * 0.86, cy - r * 0.06)], fill=DARK)

    # 牌角：金色 A
    f = font(64)
    d.text((124, 116), "A", font=f, fill=DARK)
    d.text((272, 372), "A", font=f, fill=DARK)

    # 右下角金色徽记：一个圆 + 军
    d.ellipse([300, 300, 452, 452], fill=GOLD, outline=BG, width=8)
    f2 = font(78)
    tb = d.textbbox((0, 0), "军", font=f2)
    d.text((376 - (tb[2] - tb[0]) / 2 - tb[0], 376 - (tb[3] - tb[1]) / 2 - tb[1]),
           "军", font=f2, fill=DARK)
    return img


def main() -> int:
    img = draw_icon()
    img.save(OUT_PNG)
    sizes = [(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)]
    img.save(OUT_ICO, sizes=sizes)
    print(f"生成 {OUT_PNG}  {OUT_PNG.stat().st_size / 1024:.1f} KB")
    print(f"生成 {OUT_ICO}  {OUT_ICO.stat().st_size / 1024:.1f} KB")
    for s in sizes:
        small = img.resize(s, Image.LANCZOS)
        small.save(ROOT / "assets" / f"app_{s[0]}.png")
    print("同时导出多尺寸 png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
