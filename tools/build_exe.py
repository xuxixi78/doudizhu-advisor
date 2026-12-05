"""打包成「双击即用」的绿色目录（不需要对方装 Python）。

为什么用 --onedir 而不是 --onefile：
  torch 520 MB + cv2 168 MB，单文件模式每次启动都要把 700 MB 解压到临时目录，
  冷启动 30–60 秒。目录模式下双击 exe 三秒出界面。

    python tools\\build_exe.py

产物：dist\\斗地主军师\\斗地主军师.exe
分发：把 dist\\斗地主军师 整个文件夹压成 zip 给对方，解压后双击 exe 即可。
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ddzcore.paths import douzero_root  # noqa: E402

NAME = "斗地主军师"
DOUZERO_SRC = douzero_root()
BUILD = ROOT / "build_exe_tmp"
DIST = ROOT / "dist"


def main() -> int:
    for need in ("app_main.py", "hud.py", "assets"):
        if not (ROOT / need).exists():
            print(f"缺少 {need}")
            return 1
    try:
        import PyInstaller  # noqa: F401
    except ImportError:
        print("缺 PyInstaller：python -m pip install pyinstaller")
        return 1

    # DouZero 只要源码 + 权重，把无关的跑批产物排除掉
    stage = BUILD / "douzero_src"
    if stage.exists():
        shutil.rmtree(stage)
    keep = ["douzero", "baselines"]
    for name in keep:
        src = DOUZERO_SRC / name
        if src.exists():
            shutil.copytree(src, stage / name,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git"))

    args = [
        sys.executable, "-m", "PyInstaller",
        str(ROOT / "app_main.py"),
        "--name", NAME,
        "--onedir",
        "--noconsole",
        "--icon", str(ROOT / "assets" / "app.ico"),
        "--add-data", f"{ROOT / 'assets'}{';'}assets",
        "--add-data", f"{stage}{';'}douzero_src",
        # 不再 --collect-all torch：那会把 torch 的 testing / distributed /
        # inductor 全拖进来，还会顺着 hook 链把环境里装的 transformers、sklearn、
        # yt_dlp 一起收进去（实测 1174 MB / 17439 个文件）。
        # PyInstaller 自带的 hook-torch 只收运行时必需的 dll 和模块。
        "--collect-all", "cv2",
        "--hidden-import", "douzero",
        "--hidden-import", "douzero.env.env",
        "--hidden-import", "douzero.env.game",
        "--hidden-import", "douzero.env.utils",
        "--hidden-import", "douzero.env.move_generator",
        "--hidden-import", "douzero.env.move_selector",
        "--hidden-import", "douzero.env.move_detector",
        "--hidden-import", "douzero.evaluation.deep_agent",
        "--hidden-import", "torch",
        "--hidden-import", "torch.nn",
        "--hidden-import", "tkinter",
        "--paths", str(stage),
    ]
    # 明确排除：这些是环境里存在的第三方包，跟本项目毫无关系，
    # 但会被 torch / cv2 的 hook 链间接引进来
    for mod in ("ultralytics", "matplotlib", "pandas", "scipy", "sklearn",
                "transformers", "librosa", "yt_dlp", "grpc", "numba", "llvmlite",
                "soundfile", "pyarrow", "nacl", "Crypto", "websockets",
                "onnxruntime", "tensorflow", "jax", "IPython", "notebook",
                "pytest", "sqlalchemy", "msgpack", "yaml", "imageio", "tifffile"):
        args += ["--exclude-module", mod]
    args += [
        "--distpath", str(DIST),
        "--workpath", str(BUILD / "work"),
        "--specpath", str(BUILD),
        "--clean", "--noconfirm",
    ]
    print("开始打包（约 3–10 分钟）…")
    r = subprocess.run(args, cwd=str(ROOT))
    if r.returncode != 0:
        print("打包失败，看上面错误")
        return r.returncode

    out = DIST / NAME
    exe = out / f"{NAME}.exe"
    if not exe.exists():
        print(f"没找到 {exe}")
        return 1
    total = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"\n完成：{exe}")
    print(f"整个目录 {total / 1e6:.0f} MB / {sum(1 for _ in out.rglob('*') if _.is_file())} 个文件")
    print("\n分发：把这个文件夹压成 zip 给别人，解压后双击 exe")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
