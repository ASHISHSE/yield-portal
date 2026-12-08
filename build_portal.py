"""Build a double-click desktop app for the OS you are on:  python build_portal.py
Output: dist/YieldPortal/  (YieldPortal.exe on Windows, YieldPortal on Linux, YieldPortal.app on macOS)"""
import importlib.util
import os

import PyInstaller.__main__ as pi

sep = os.pathsep
args = ["portal.py", "--name", "YieldPortal", "--noconfirm", "--clean", "--windowed",
        "--hidden-import=yield_core", "--collect-submodules=sklearn", "--collect-data=sklearn",
        "--collect-data=matplotlib", "--exclude-module=tensorflow", "--exclude-module=tkinter"]
for pkg in ("xgboost", "lightgbm", "docx", "geopandas", "pyogrio", "shapely", "pyproj", "openpyxl", "torch"):
    if importlib.util.find_spec(pkg):
        args.append(f"--collect-all={pkg}")
    else:
        print(f"(optional package not installed, skipped: {pkg})")
pi.run(args)
