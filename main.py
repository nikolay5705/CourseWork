"""
main.py - Єдина точка входу | macOS M2 Pro, Python 3.11.6

Використання:
    python main.py sfm     [--images data/raw/images/] [--config configs/sfm.yaml]
    python main.py stereo  --left left.jpg --right right.jpg
    python main.py tsdf    [--mode demo]
    python main.py nerf
    python main.py compare [--mode real --gt gt.ply --sfm outputs/sfm/result.ply]

Приклади:
    python main.py sfm --images data/raw/images/ --fx 1440 --fy 1440 --cx 960 --cy 540
    python main.py stereo --left l.jpg --right r.jpg --baseline 0.12
    python main.py tsdf --mode demo
    python main.py compare
"""

from __future__ import annotations
import subprocess
import sys
from pathlib import Path

# Перевірка Python версії
if sys.version_info[:2] != (3, 11):
    print(
        f"УВАГА: Рекомендується Python 3.11.x, виявлено {sys.version_info.major}.{sys.version_info.minor}.\n"
        "Деякі залежності (open3d==0.18.0) можуть не працювати на інших версіях."
    )

SCRIPTS = {
    "sfm":     "scripts/run_sfm.py",
    "stereo":  "scripts/run_stereo.py",
    "patchmatch":   "scripts/run_patchmatch.py",
    "tsdf":    "scripts/run_nerf_tsdf.py",
    "nerf":    "scripts/run_nerf_tsdf.py",
    "compare": "scripts/compare_methods.py",
}

HELP = """
3D Reconstruction Coursework | macOS M2 Pro, Python 3.11.6
===========================================================

Доступні команди:
  sfm      - Structure from Motion з фотографій
  stereo   - Стерео-реконструкція SGM
  tsdf     - TSDF об'ємна реконструкція (RGB-D)
  nerf     - Демонстрація Tiny NeRF
  compare  - Порівняльний аналіз всіх методів

Швидкий старт (без реальних даних):
  python main.py compare

Запуск тестів:
  python -m pytest tests/ -v
"""


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help", "help"):
        print(HELP)
        sys.exit(0)

    cmd = sys.argv[1]
    if cmd not in SCRIPTS:
        print(f"Невідома команда: '{cmd}'")
        print(f"Доступні команди: {list(SCRIPTS.keys())}")
        sys.exit(1)

    script = Path(__file__).parent / SCRIPTS[cmd]
    if not script.exists():
        print(f"Скрипт не знайдено: {script}")
        sys.exit(1)

    proc = subprocess.run(
        [sys.executable, str(script)] + sys.argv[2:],
        check=False,
    )
    sys.exit(proc.returncode)


if __name__ == "__main__":
    main()