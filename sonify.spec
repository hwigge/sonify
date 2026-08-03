# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec — cross-platform.

Build with:  pyinstaller sonify.spec
Output goes to dist/sonify/  (one-folder; the launcher binary is `sonify`
on Linux/macOS, `sonify.exe` on Windows).

A one-file build is also possible (`pyinstaller --onefile sonify.spec`)
but launches noticeably slower because it self-extracts on every run, so
we default to the folder layout.
"""
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_dynamic_libs, collect_submodules

block_cipher = None
APP_NAME = "sonify"

# pyo's _pyo C extension dynamically links to PortAudio/PortMidi/libsndfile/
# liblo and pulls in some Python submodules at runtime — give PyInstaller
# explicit hints so it bundles them.
hiddenimports = collect_submodules("pyo")
binaries = collect_dynamic_libs("pyo")

a = Analysis(
    ["sonify/__main__.py"],
    pathex=[str(Path(".").resolve())],
    binaries=binaries,
    datas=[],
    hiddenimports=hiddenimports + [
        # PySide6 plugins are normally auto-discovered, but be explicit.
        "PySide6.QtSvg",
        # matplotlib's Qt backend.
        "matplotlib.backends.backend_qtagg",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        # Pyo tries these GUI toolkits at import time and prints a warning
        # when missing; we don't use either, so skip the search entirely.
        "wx",
        "tkinter",
        # Cut a few hundred MB from the bundle.
        "PyQt5",
        "PyQt6",
        "IPython",
        "jupyter",
        "notebook",
        "pytest",
    ],
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=APP_NAME,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,        # no terminal window on Windows
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name=APP_NAME,
)

# On macOS, also build a .app bundle.
if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name=f"{APP_NAME.capitalize()}.app",
        icon=None,
        bundle_identifier="net.wigge.sonify",
        info_plist={
            "NSHighResolutionCapable": "True",
            "NSMicrophoneUsageDescription": "Sonify does not record audio; this entry is required by macOS for any app that links the audio framework.",
        },
    )
