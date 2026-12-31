# -*- mode: python ; coding: utf-8 -*-
"""Windows build spec for ManKes. Run: pyinstaller --noconfirm --clean mankes.spec"""
from PyInstaller.utils.hooks import collect_all, collect_submodules, copy_metadata

datas = [("app/assets", "app/assets")]
binaries = []
hiddenimports = [
    "matplotlib.backends.backend_tkagg",
    "PIL._tkinter_finder",
]
hiddenimports += collect_submodules("sklearn")

for package in (
    "customtkinter",
    "sklearn",
    "pandas",
    "scipy",
    "matplotlib",
    "PIL",
    "pyarrow",
    "openpyxl",
):
    pkg_datas, pkg_binaries, pkg_hidden = collect_all(package)
    datas += pkg_datas
    binaries += pkg_binaries
    hiddenimports += pkg_hidden

for dist in (
    "scikit-learn",
    "pandas",
    "numpy",
    "scipy",
    "matplotlib",
    "pillow",
    "pyarrow",
    "openpyxl",
    "customtkinter",
):
    datas += copy_metadata(dist)

a = Analysis(
    ["main.py"],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["pytest", "tkinter.test"],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="ManKes",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon="app/assets/icon.ico",
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="ManKes",
)
