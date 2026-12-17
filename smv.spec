# PyInstaller spec: one-folder build of sheet-music-visualizer.
#   pyinstaller smv.spec --noconfirm
# Output: dist/sheet-music-visualizer/sheet-music-visualizer(.exe)
# Download Oemer's models before building (scripts/build_exe.ps1 does) so
# they ship inside the folder instead of downloading on first run.
import os
from PyInstaller.utils.hooks import (
    collect_data_files, collect_dynamic_libs, collect_submodules, copy_metadata,
)

datas = []
binaries = []
hiddenimports = []

# Oemer: model checkpoints (*.onnx, arch.json, metadata.pkl), sklearn models.
datas += collect_data_files("oemer", include_py_files=False,
                            excludes=["**/*.h5", "**/__pycache__/**"])
hiddenimports += collect_submodules("oemer")

# onnxruntime native libraries; metadata is read to check its version and
# edition. The GPU edition (onnxruntime-gpu) adds onnxruntime_providers_cuda.dll
# (~600 MB); CUDA and cuDNN themselves come from the user's install (gpu.py).
from importlib.metadata import PackageNotFoundError, distribution
for _ort in ("onnxruntime-gpu", "onnxruntime"):
    try:
        distribution(_ort)
    except PackageNotFoundError:
        continue
    datas += copy_metadata(_ort)
    print(f"onnxruntime build: {_ort}")
    break
binaries += [b for b in collect_dynamic_libs("onnxruntime")
             if "tensorrt" not in os.path.basename(b[0]).lower()]  # TensorRT is not used

# music21 needs its non-corpus data; the corpus (~100 MB of scores) is unused.
datas += collect_data_files("music21", excludes=["corpus/**", "**/__pycache__/**"])
hiddenimports += ["music21.musicxml.xmlToM21", "music21.midi.translate"]

# ffmpeg binary from imageio-ffmpeg (GPLv3 build with libx264).
datas += collect_data_files("imageio_ffmpeg", subdir="binaries")

# fluidsynth and the piano SoundFont, downloaded into vendor/ by
# scripts/build_exe.ps1. Found at runtime by smv.bundle under _internal/tools.
for sub in ("fluidsynth", "soundfonts"):
    src = os.path.join("vendor", sub)
    if os.path.isdir(src):
        datas.append((src, os.path.join("tools", sub)))
    else:
        print(f"WARNING: {src} missing; the app will need it installed separately")

# scikit-learn models are unpickled by Oemer.
hiddenimports += collect_submodules("sklearn.svm") + collect_submodules("sklearn.ensemble")
hiddenimports += collect_submodules("sklearn.tree") + collect_submodules("sklearn.neighbors")

a = Analysis(
    ["run.py"],
    pathex=["src"],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=["tensorflow", "tf2onnx", "torch", "IPython", "pytest",
              "PyQt5", "PySide6"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="sheet-music-visualizer",
    console=True,  # CLI from a terminal; double-click hides it and opens the window (gui.py)
    upx=False,  # UPX-packed DLLs trigger antivirus false positives
)
coll = COLLECT(exe, a.binaries, a.datas, name="sheet-music-visualizer", upx=False)
