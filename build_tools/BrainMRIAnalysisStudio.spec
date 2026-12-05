# -*- mode: python ; coding: utf-8 -*-
# PyInstaller specification for Brain MRI Analysis Studio (Windows, one-folder, no console).
#
# Build:   build_tools\build_windows.bat         (recommended)
#    or:   pyinstaller --noconfirm --clean build_tools\BrainMRIAnalysisStudio.spec
#
# Set BMAS_EXCLUDE_AI=1 to produce a lightweight DIP-only build without PyTorch/Ultralytics
# (the app then reports "AI libraries missing" on the YOLO page instead of crashing).
import os
from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))
EXCLUDE_AI = os.environ.get("BMAS_EXCLUDE_AI", "0") == "1"

datas = [(os.path.join(ROOT, "assets"), "assets")]
binaries = []
hiddenimports = [
    "matplotlib.backends.backend_qtagg",
    "matplotlib.backends.backend_agg",
    "reportlab.graphics.barcode.common",
]
excludes = [
    "tkinter", "PyQt5", "PyQt6", "IPython", "jupyter", "notebook", "tensorboard", "pytest",
    "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.Qt3DCore", "PySide6.QtQuick3D",
    "PySide6.QtMultimedia", "PySide6.QtCharts", "PySide6.QtDataVisualization", "PySide6.QtPdf",
    "sklearn", "skimage",          # not used by the application
]

if EXCLUDE_AI:
    excludes += ["torch", "torchvision", "ultralytics", "triton", "polars", "scipy", "pandas"]
else:
    # Ultralytics needs its YAML configs and must be able to un-pickle every module class
    datas += collect_data_files("ultralytics")
    hiddenimports += collect_submodules("ultralytics")
    # torchvision registers its compiled operators (NMS used by YOLO) from torchvision/_C.pyd at
    # import time; collect the package completely and keep its .py sources on disk so the
    # extension is found next to them in the frozen app.
    tv_datas, tv_bins, tv_hidden = collect_all("torchvision")
    datas += tv_datas
    binaries += tv_bins
    hiddenimports += tv_hidden

a = Analysis(
    [os.path.join(ROOT, "main.py")],
    pathex=[ROOT],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    module_collection_mode={} if EXCLUDE_AI else {"torchvision": "pyz+py"},
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="BrainMRIAnalysisStudio",
    debug=False,
    strip=False,
    upx=False,                     # UPX can corrupt Qt / torch DLLs
    console=False,                 # normal desktop release: no terminal window
    icon=os.path.join(ROOT, "assets", "icons", "app.ico"),
    version=os.path.join(ROOT, "build_tools", "version_info.txt"),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="BrainMRIAnalysisStudio",
)
