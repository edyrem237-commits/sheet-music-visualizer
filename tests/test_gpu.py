import os
import sys
from pathlib import Path

import pytest

from smv import cli, gpu, gui


def test_candidate_dirs_prefers_cuda12_and_cudnn_for_cuda12(tmp_path):
    pf = tmp_path / "pf"
    for v in ("v12.4", "v12.8", "v13.0"):
        (pf / "NVIDIA GPU Computing Toolkit" / "CUDA" / v / "bin").mkdir(parents=True)
    for sub in ("12.9", "13.0"):
        (pf / "NVIDIA" / "CUDNN" / "v9.8" / "bin" / sub).mkdir(parents=True)
    env = {"ProgramFiles": str(pf), "CUDA_PATH_V12_6": str(tmp_path / "c126"),
           "PATH": str(tmp_path / "onpath"), gpu.DIRS_ENV: str(tmp_path / "mine")}
    dirs = [str(d) for d in gpu.candidate_dirs(env)]
    cuda = pf / "NVIDIA GPU Computing Toolkit" / "CUDA"
    assert dirs[0] == str(tmp_path / "mine")
    assert dirs[1] == str(tmp_path / "c126" / "bin")
    assert dirs.index(str(cuda / "v12.8" / "bin")) < dirs.index(str(cuda / "v12.4" / "bin"))
    assert str(cuda / "v13.0" / "bin") not in dirs  # CUDA 13 DLLs have other names
    assert str(pf / "NVIDIA" / "CUDNN" / "v9.8" / "bin" / "12.9") in dirs
    assert str(pf / "NVIDIA" / "CUDNN" / "v9.8" / "bin" / "13.0") not in dirs
    assert dirs[-1] == str(tmp_path / "onpath")


def test_find_dlls(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    (b / "cudart64_12.dll").write_bytes(b"")
    (a / "cudnn64_9.dll").write_bytes(b"")
    (b / "cudnn64_9.dll").write_bytes(b"")
    found = gpu.find_dlls([a, b])
    assert found["cudart64_12.dll"] == b / "cudart64_12.dll"
    assert found["cudnn64_9.dll"] == a / "cudnn64_9.dll"  # first folder wins
    assert found["cublas64_12.dll"] is None


def test_probe_never_raises_and_cpu_edition_says_so(monkeypatch):
    monkeypatch.setattr(gpu, "_probe_cache", None)
    s = gpu.probe()
    assert isinstance(s.ok, bool) and s.detail
    if not gpu.is_gpu_build():
        assert not s.ok and "CPU edition" in s.detail


def test_probe_model_runs_on_cpu():
    import numpy as np
    import onnxruntime as rt

    sess = rt.InferenceSession(gpu._PROBE_MODEL, providers=["CPUExecutionProvider"])
    y = sess.run(None, {"x": np.ones((1, 1, 8, 8), np.float32)})[0]
    assert y[0, 0, 4, 4] == 9.0 and y[0, 0, 0, 0] == 4.0


def test_setup_for_oemer_cpu_forces_cpu_provider(monkeypatch, capsys):
    import onnxruntime as rt

    monkeypatch.setenv(gpu.DEVICE_ENV, "cpu")
    monkeypatch.setattr(rt, "InferenceSession", rt.InferenceSession)  # undo patch afterwards
    assert gpu.setup_for_oemer() == "cpu"
    assert gpu.parse_device_line(capsys.readouterr().out).startswith("CPU")
    # Oemer asks for CUDA first; the patched session must ignore that.
    sess = rt.InferenceSession(gpu._PROBE_MODEL,
                               providers=[("CUDAExecutionProvider", {"device_id": 0}),
                                          "CPUExecutionProvider"])
    assert sess.get_providers() == ["CPUExecutionProvider"]


def test_setup_for_oemer_gpu_required_but_missing(monkeypatch):
    monkeypatch.setenv(gpu.DEVICE_ENV, "gpu")
    monkeypatch.setattr(gpu, "_probe_cache", gpu.GpuStatus(False, "no CUDA", True))
    with pytest.raises(gpu.GpuUnavailable):
        gpu.setup_for_oemer()


def test_requested_device():
    assert gpu.requested_device({}) == "auto"
    assert gpu.requested_device({gpu.DEVICE_ENV: "GPU"}) == "gpu"
    assert gpu.requested_device({gpu.DEVICE_ENV: "bogus"}) == "auto"


def test_gpu_failure_detection():
    assert gpu.looks_like_gpu_failure("CUDA failure 2: out of memory")
    assert gpu.looks_like_gpu_failure("CUDNN_STATUS_EXECUTION_FAILED cudnn")
    assert not gpu.looks_like_gpu_failure("max() arg is an empty sequence")


def test_check_and_status_flag_show_gpu_line(capsys):
    cli.check_report()
    assert "GPU" in capsys.readouterr().out
    assert cli.main(["--gpu-status"]) == 0
    out = capsys.readouterr().out.strip()
    assert out.startswith(("ok ", "-- "))


def test_device_option_reaches_cli(tmp_path):
    img = tmp_path / "song.png"
    img.write_bytes(b"x")
    args = gui.Options(input=str(img), device="cpu").to_args()
    assert args[args.index("--device") + 1] == "cpu"
    assert cli.build_parser().parse_args(args).device == "cpu"
    assert "--device" not in gui.Options(input=str(img)).to_args()


def test_gui_gpu_status_line():
    line = gui.gpu_status_line()
    assert line.startswith(("GPU: ", "GPU not used: "))


def test_windows_missing_cuda_falls_back_with_install_hint(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(gpu, "is_gpu_build", lambda: True)
    monkeypatch.setattr(gpu, "candidate_dirs", lambda: [tmp_path])
    (tmp_path / "cudart64_12.dll").write_bytes(b"")
    s = gpu._probe()
    assert not s.ok and s.gpu_build
    assert "cudnn64_9.dll" in s.detail and "cudart64_12.dll" not in s.detail
    assert "using CPU" in s.detail and "CUDA Toolkit 12" in s.detail


def test_onnxruntime_edition_detected():
    name, version = gpu.ort_distribution()
    assert name in ("onnxruntime", "onnxruntime-gpu") and version.startswith("1.19")
