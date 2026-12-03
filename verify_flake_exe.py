"""Verify the standalone exe from a moved folder without Python on PATH.

Uses synthetic images only. Run with the personal uv environment after building.
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import tifffile
from PIL import Image


def main():
    project = Path(__file__).parent
    latest = project / "dist" / "updated" / "FlakeLocator.exe"
    executable = (Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else
                  (latest if latest.exists() else project / "dist" / "FlakeLocator.exe"))
    environment = {k: v for k, v in os.environ.items()
                   if not k.upper().startswith(("PYTHON", "PYINSTALLER", "_PYI"))
                   and k.upper() not in {"VIRTUAL_ENV", "TCL_LIBRARY", "TK_LIBRARY"}}
    windows = Path(os.environ["SystemRoot"])
    environment["PATH"] = str(windows / "System32") + os.pathsep + str(windows)
    with tempfile.TemporaryDirectory(prefix="flake-exe-verification-") as folder:
        root = Path(folder)
        moved = root / "옮긴 폴더"
        moved.mkdir()
        standalone = moved / executable.name
        shutil.copy2(executable, standalone)
        report = root / "runtime-check.txt"

        def run(*args):
            process = subprocess.run([str(standalone), *map(str, args)], cwd=root,
                                     env=environment, timeout=180,
                                     creationflags=subprocess.CREATE_NO_WINDOW)
            if process.returncode:
                raise RuntimeError(f"exe exited {process.returncode}; report: "
                                   + (report.read_text(encoding="utf-8") if report.exists() else "none"))

        run("--self-test", report)
        print(report.read_text(encoding="utf-8").strip())
        rng = np.random.default_rng(42)
        pixels = np.full((1000, 1400, 3), (100, 90, 160), dtype=np.uint8)
        for _ in range(1000):
            center = tuple(int(x) for x in rng.integers([10, 10], [1390, 990]))
            color = tuple(int(x) for x in rng.integers(40, 240, 3))
            cv2.circle(pixels, center, int(rng.integers(2, 13)), color, -1)
        map_path = root / "검증 sample_map.tif"
        photo_path = root / "검증 sample_1x5.tif"
        tifffile.imwrite(map_path, pixels, photometric="rgb")
        photo = cv2.resize(pixels[300:650, 500:1000], None, fx=1.6, fy=1.6)
        Image.fromarray(photo).save(photo_path, compression="tiff_lzw")
        run("--map", map_path, "--photos", photo_path, "--max-side", "3000", "--crops", "--delete-original")
        assert not map_path.exists(), "Synthetic source-map deletion did not complete"
        assert photo_path.exists(), "Input photograph should be preserved"
        with Image.open(root / "검증 sample_map_marked.jpg") as image:
            image.load()
            assert image.size == (1400, 1000), image.size
        assert len(list(root.glob("*detail.tif"))) == 1
        assert not list(root.glob("*.json")) and not list(root.glob("*.csv"))
        print("OK: moved single exe, Korean/spaced paths, matching, LZW input, JPEG/detail export, optional source deletion")
        print(f"EXE: {executable} ({executable.stat().st_size / 1024**2:.1f} MiB)")


if __name__ == "__main__":
    main()
