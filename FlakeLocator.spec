# Build from the personal uv environment with:
# uv run pyinstaller --noconfirm FlakeLocator.spec
from pathlib import Path

project = Path(SPECPATH)
analysis = Analysis(
    [str(project / "flake_locator_launcher.py")],
    pathex=[str(project)],
    binaries=[],
    datas=[],
    hiddenimports=["PIL._tkinter_finder"],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["matplotlib", "pandas", "scipy", "IPython", "pytest", "pyautogui"],
    noarchive=False,
)
archive = PYZ(analysis.pure)
executable = EXE(
    archive,
    analysis.scripts,
    analysis.binaries,
    analysis.datas,
    [],
    name="FlakeLocator",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    uac_admin=False,
)
