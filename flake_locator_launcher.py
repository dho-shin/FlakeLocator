"""Windowed executable entry point and packaged-runtime diagnostic."""
import os
import sys
import traceback
from pathlib import Path


def run():
    # Windowed PyInstaller builds have no console streams. Native libraries and
    # batch-mode progress logging must still be able to write to them.
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")

    if len(sys.argv) == 3 and sys.argv[1] == "--self-test":
        report = Path(sys.argv[2])
        app = None
        try:
            import flake_locator as locator
            app = locator.App()
            app.root.withdraw()
            app.root.update()
            if app.dnd_type is None:
                raise RuntimeError("TkDnD failed: " + app.dnd_error)
            report.write_text("OK: GUI, TkDnD, OpenCV, NumPy, Pillow and TIFF imports\n", encoding="utf-8")
            return 0
        except Exception:
            report.write_text(traceback.format_exc(), encoding="utf-8")
            return 1
        finally:
            if app is not None:
                app.root.destroy()

    try:
        from flake_locator import main
        return main()
    except Exception:
        details = traceback.format_exc()
        log = Path(tempfile_dir()) / "FlakeLocator-error.log"
        try:
            log.write_text(details, encoding="utf-8")
        except OSError:
            pass
        if len(sys.argv) == 1:
            import tkinter as tk
            from tkinter import messagebox
            root = tk.Tk()
            root.withdraw()
            messagebox.showerror("Flake Locator", f"프로그램 실행에 실패했습니다.\n\n오류 기록: {log}\n\n{details[-1500:]}")
            root.destroy()
        return 1


def tempfile_dir():
    import tempfile
    return tempfile.gettempdir()


if __name__ == "__main__":
    raise SystemExit(run())
