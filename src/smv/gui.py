"""Desktop window for the visualizer (tkinter).

The window builds a command line and runs the normal CLI in a child process
(the exe itself when frozen, else `python run.py`), so the GUI and the
terminal tool always do exactly the same thing. The child's output is shown
in the log box; encoding progress drives the progress bar.

Review step: the child is started with SMV_GUI_CHILD=1, so instead of waiting
for Enter on a terminal it prints a REVIEW_MARKER line and waits for a line on
stdin. The window then enables "Continue" (and "Open MusicXML").
"""

from __future__ import annotations

import os
import queue
import re
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path

GUI_CHILD_ENV = "SMV_GUI_CHILD"
REVIEW_MARKER = "@@SMV_REVIEW "
INPUT_TYPES = (".pdf", ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
XML_TYPES = (".musicxml", ".xml", ".mxl")
OUTPUTS = {
    "video": "MP4 video",
    "play": "Live preview only (no MP4)",
    "both": "MP4 video, then live preview",
    "midi": "MIDI file only",
}
DEVICES = {
    "auto": "Auto (NVIDIA GPU if it works, else CPU)",
    "gpu": "GPU only",
    "cpu": "CPU only",
}
_PCT = re.compile(r"Encoding video\s+(\d+)%")
_WROTE = re.compile(r"^Wrote (.+?\.(mp4|mid|musicxml))\b")


# -------------------------------------------------------------- options ---

@dataclass
class Options:
    """What the window's fields hold. `to_args` turns it into CLI arguments."""

    input: str = ""
    out_dir: str = ""
    output: str = "video"  # key of OUTPUTS
    review: bool = True
    fps: int = 60
    quick: bool = False
    engine: str = "oemer"
    device: str = "auto"  # key of DEVICES
    extra: list[str] = field(default_factory=list)

    def to_args(self) -> list[str]:
        src = Path(self.input)
        is_xml = src.suffix.lower() in XML_TYPES
        args = ["--from-xml", str(src)] if is_xml else [str(src)]
        out = self.out_dir or str(src.parent / "out")
        args += ["--out", out, "--fps", str(self.fps)]
        if not is_xml:
            args += ["--engine", self.engine]
            if self.device != "auto":
                args += ["--device", self.device]
            if not self.review:
                args.append("--no-review")
        if self.output == "play":
            args.append("--play")
        elif self.output == "both":
            args.append("--play-after")
        elif self.output == "midi":
            args.append("--no-video")
        if self.quick:
            args += ["--preset", "veryfast"]
        return args + list(self.extra)

    def problem(self) -> str | None:
        """Why the job cannot start, or None."""
        if not self.input:
            return "Choose a PDF, image or MusicXML file first."
        p = Path(self.input)
        if not p.is_file():
            return f"File not found:\n{p}"
        if p.suffix.lower() not in INPUT_TYPES + XML_TYPES:
            return f"Unsupported file type {p.suffix!r}. Use PDF, PNG, JPG or MusicXML."
        return None


def child_command(args: list[str]) -> list[str]:
    """How to run the CLI: the frozen exe itself, or this Python with run.py."""
    if getattr(sys, "frozen", False):
        return [sys.executable, *args]
    run_py = Path(__file__).resolve().parents[2] / "run.py"
    return [sys.executable, "-u", str(run_py), *args]


def default_out_dir(input_path: str) -> str:
    return str(Path(input_path).parent / "out") if input_path else ""


def open_path(path: Path) -> None:
    """Open a file or folder with the system's default app."""
    if sys.platform == "win32":
        os.startfile(str(path))  # noqa: S606
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])


# ------------------------------------------------------------- console ---

def owns_console() -> bool:
    """True when the exe was started from Explorer (double-click or a file
    dropped on it), i.e. Windows made a console just for this process."""
    if sys.platform != "win32":
        return False
    try:
        import ctypes

        procs = (ctypes.c_uint * 4)()
        return ctypes.windll.kernel32.GetConsoleProcessList(procs, 4) <= 1
    except Exception:  # noqa: BLE001
        return False


def hide_own_console() -> None:
    """Hide the black console window behind the GUI (only if it is ours)."""
    if not owns_console():
        return
    import ctypes

    hwnd = ctypes.windll.kernel32.GetConsoleWindow()
    if hwnd:
        ctypes.windll.user32.ShowWindow(hwnd, 0)  # SW_HIDE


def gpu_status_line() -> str:
    """Ask the CLI (child process, so a CUDA crash can't close the window)
    whether the GPU works. Returns the text for the window's GPU line."""
    from .gpu import STATUS_FLAG

    try:
        out = subprocess.run(child_command([STATUS_FLAG]), capture_output=True, text=True,
                             timeout=120, encoding="utf-8", errors="replace",
                             env=dict(os.environ, **{GUI_CHILD_ENV: "1"}),
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError) as e:
        return f"GPU: could not check ({e})"
    last = (out.stdout or "").strip().splitlines()
    if out.returncode != 0 or not last:
        return "GPU: could not check; notes are read on the CPU"
    ok, _, detail = last[-1].partition(" ")
    return ("GPU: " if ok == "ok" else "GPU not used: ") + detail


# ---------------------------------------------------------------- runner ---

class Job:
    """One run of the CLI in a child process; output lines go to a queue."""

    def __init__(self, args: list[str], events: "queue.Queue[tuple[str, object]]"):
        self.events = events
        env = dict(os.environ, **{GUI_CHILD_ENV: "1", "PYTHONUNBUFFERED": "1",
                                  "PYTHONIOENCODING": "utf-8"})
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)  # no console popups
        self.proc = subprocess.Popen(
            child_command(args), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, env=env, creationflags=flags)
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self) -> None:
        buf = b""
        out = self.proc.stdout
        while True:
            chunk = out.read1(4096) if hasattr(out, "read1") else out.read(1)
            if not chunk:
                break
            buf += chunk
            # "\r" is used for the in-place encoding progress line.
            parts = re.split(rb"\r\n|\n|\r", buf)
            buf = parts.pop()
            for raw in parts:
                self.events.put(("line", raw.decode("utf-8", errors="replace")))
        if buf:
            self.events.put(("line", buf.decode("utf-8", errors="replace")))
        self.events.put(("exit", self.proc.wait()))

    def answer(self) -> None:
        """Let a paused review step continue."""
        try:
            self.proc.stdin.write(b"\n")
            self.proc.stdin.flush()
        except OSError:
            pass

    def stop(self) -> None:
        if self.proc.poll() is not None:
            return
        if sys.platform == "win32":  # also end Oemer / ffmpeg / the preview
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(self.proc.pid)],
                           capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
        else:
            self.proc.kill()


# ---------------------------------------------------------------- window ---

class App:
    def __init__(self, root, initial: str | None = None):
        import tkinter as tk
        from tkinter import ttk

        from . import __version__

        self.tk, self.ttk = tk, ttk
        self.root = root
        root.title(f"Sheet Music Visualizer {__version__}")
        root.minsize(640, 520)
        self.events: "queue.Queue[tuple[str, object]]" = queue.Queue()
        self.job: Job | None = None
        self.outputs: dict[str, Path] = {}
        self.review_xml: Path | None = None

        self.v_input = tk.StringVar(value=initial or "")
        self.v_out = tk.StringVar(value=default_out_dir(initial or ""))
        self.v_output = tk.StringVar(value=OUTPUTS["video"])
        self.v_review = tk.BooleanVar(value=True)
        self.v_fps = tk.StringVar(value="60")
        self.v_quick = tk.BooleanVar(value=False)
        self.v_engine = tk.StringVar(value="oemer")
        self.v_device = tk.StringVar(value=DEVICES["auto"])
        self.v_gpu = tk.StringVar(value="GPU: checking ...")
        self.v_status = tk.StringVar(value="Choose a sheet music file to start.")
        self._out_auto = True  # follow the input folder until the user picks one

        pad = {"padx": 8, "pady": 4}
        frm = ttk.Frame(root, padding=10)
        frm.pack(fill="both", expand=True)
        frm.columnconfigure(1, weight=1)

        ttk.Label(frm, text="Sheet music:").grid(row=0, column=0, sticky="w", **pad)
        ttk.Entry(frm, textvariable=self.v_input).grid(row=0, column=1, sticky="ew", **pad)
        ttk.Button(frm, text="Browse...", command=self.pick_input).grid(row=0, column=2, **pad)
        ttk.Label(frm, text="PDF, PNG or JPG of one page, or a MusicXML file you already fixed.",
                  foreground="#666").grid(row=1, column=1, columnspan=2, sticky="w", padx=8)

        ttk.Label(frm, text="Save to folder:").grid(row=2, column=0, sticky="w", **pad)
        ttk.Entry(frm, textvariable=self.v_out).grid(row=2, column=1, sticky="ew", **pad)
        ttk.Button(frm, text="Browse...", command=self.pick_out).grid(row=2, column=2, **pad)

        opts = ttk.LabelFrame(frm, text="Options", padding=8)
        opts.grid(row=3, column=0, columnspan=3, sticky="ew", **pad)
        opts.columnconfigure(1, weight=1)
        ttk.Label(opts, text="Make:").grid(row=0, column=0, sticky="w", padx=4, pady=3)
        ttk.Combobox(opts, textvariable=self.v_output, values=list(OUTPUTS.values()),
                     state="readonly", width=32).grid(row=0, column=1, sticky="w", padx=4, pady=3)
        ttk.Label(opts, text="Frame rate:").grid(row=1, column=0, sticky="w", padx=4, pady=3)
        ttk.Combobox(opts, textvariable=self.v_fps, values=["30", "60"], state="readonly",
                     width=6).grid(row=1, column=1, sticky="w", padx=4, pady=3)
        ttk.Checkbutton(opts, text="Pause after reading the notes so I can fix them in MuseScore",
                        variable=self.v_review).grid(row=2, column=0, columnspan=2, sticky="w",
                                                      padx=4, pady=3)
        ttk.Checkbutton(opts, text="Quick encode (faster, slightly bigger video file)",
                        variable=self.v_quick).grid(row=3, column=0, columnspan=2, sticky="w",
                                                     padx=4, pady=3)
        ttk.Label(opts, text="Read notes on:").grid(row=4, column=0, sticky="w", padx=4, pady=3)
        ttk.Combobox(opts, textvariable=self.v_device, values=list(DEVICES.values()),
                     state="readonly", width=36).grid(row=4, column=1, sticky="w", padx=4, pady=3)
        ttk.Label(opts, textvariable=self.v_gpu, foreground="#666", wraplength=560).grid(
            row=5, column=0, columnspan=2, sticky="w", padx=4, pady=(0, 3))

        bar = ttk.Frame(frm)
        bar.grid(row=4, column=0, columnspan=3, sticky="ew", **pad)
        self.b_start = ttk.Button(bar, text="Start", command=self.start)
        self.b_start.pack(side="left")
        self.b_stop = ttk.Button(bar, text="Stop", command=self.stop, state="disabled")
        self.b_stop.pack(side="left", padx=6)
        self.b_continue = ttk.Button(bar, text="Continue", command=self.continue_review,
                                     state="disabled")
        self.b_continue.pack(side="left")
        self.b_folder = ttk.Button(bar, text="Open folder", command=self.open_folder)
        self.b_folder.pack(side="right")
        self.b_video = ttk.Button(bar, text="Open video", command=self.open_video,
                                  state="disabled")
        self.b_video.pack(side="right", padx=6)
        self.b_xml = ttk.Button(bar, text="Open MusicXML", command=self.open_xml,
                                state="disabled")
        self.b_xml.pack(side="right")

        self.progress = ttk.Progressbar(frm, mode="determinate", maximum=100)
        self.progress.grid(row=5, column=0, columnspan=3, sticky="ew", **pad)
        ttk.Label(frm, textvariable=self.v_status).grid(row=6, column=0, columnspan=3,
                                                         sticky="w", **pad)

        logf = ttk.Frame(frm)
        logf.grid(row=7, column=0, columnspan=3, sticky="nsew", **pad)
        frm.rowconfigure(7, weight=1)
        self.log = tk.Text(logf, height=12, wrap="word", state="disabled",
                           font=("Consolas", 9) if sys.platform == "win32" else ("Courier", 9))
        sb = ttk.Scrollbar(logf, command=self.log.yview)
        self.log.configure(yscrollcommand=sb.set)
        self.log.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

        self.v_input.trace_add("write", self._input_changed)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(100, self._poll)
        threading.Thread(target=lambda: self.events.put(("gpu", gpu_status_line())),
                         daemon=True).start()

    # ------------------------------------------------------------ fields --

    def _input_changed(self, *_):
        if self._out_auto:
            self.v_out.set(default_out_dir(self.v_input.get().strip()))
        is_xml = Path(self.v_input.get()).suffix.lower() in XML_TYPES
        self.v_status.set("MusicXML input: note reading is skipped." if is_xml
                          else "Ready.")

    def pick_input(self):
        from tkinter import filedialog

        path = filedialog.askopenfilename(
            title="Choose sheet music",
            filetypes=[("Sheet music", " ".join("*" + e for e in INPUT_TYPES + XML_TYPES)),
                       ("PDF", "*.pdf"), ("Images", " ".join("*" + e for e in INPUT_TYPES[1:])),
                       ("MusicXML", " ".join("*" + e for e in XML_TYPES)), ("All files", "*.*")])
        if path:
            self.v_input.set(path)

    def pick_out(self):
        from tkinter import filedialog

        path = filedialog.askdirectory(title="Save results to", mustexist=False)
        if path:
            self._out_auto = False
            self.v_out.set(path)

    def options(self) -> Options:
        key = next(k for k, v in OUTPUTS.items() if v == self.v_output.get())
        return Options(input=self.v_input.get().strip().strip('"'),
                       out_dir=self.v_out.get().strip().strip('"'),
                       output=key, review=self.v_review.get(), fps=int(self.v_fps.get()),
                       quick=self.v_quick.get(), engine=self.v_engine.get(),
                       device=next(k for k, v in DEVICES.items() if v == self.v_device.get()))

    # --------------------------------------------------------------- run --

    def start(self):
        from tkinter import messagebox

        opts = self.options()
        problem = opts.problem()
        if problem:
            messagebox.showwarning("Sheet Music Visualizer", problem, parent=self.root)
            return
        self.outputs.clear()
        self.review_xml = None
        self._clear_log()
        args = opts.to_args()
        self._append("> " + " ".join(f'"{a}"' if " " in a else a for a in args))
        try:
            self.job = Job(args, self.events)
        except OSError as e:
            self._append(f"Could not start: {e}")
            return
        self._set_running(True)
        self.progress.configure(mode="indeterminate")
        self.progress.start(15)
        self.v_status.set("Working... reading the notes can take a few minutes.")

    def stop(self):
        if self.job:
            self.job.stop()
            self._append("Stopped.")

    def continue_review(self):
        if self.job:
            self.job.answer()
        self.b_continue.configure(state="disabled")
        self.v_status.set("Continuing...")

    def close(self):
        if self.job and self.job.proc.poll() is None:
            from tkinter import messagebox

            if not messagebox.askyesno("Sheet Music Visualizer",
                                       "A job is still running. Stop it and quit?",
                                       parent=self.root):
                return
            self.job.stop()
        self.root.destroy()

    def _set_running(self, running: bool):
        self.b_start.configure(state="disabled" if running else "normal")
        self.b_stop.configure(state="normal" if running else "disabled")
        if not running:
            self.b_continue.configure(state="disabled")

    def _poll(self):
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind == "line":
                    self._on_line(str(value))
                elif kind == "gpu":
                    self.v_gpu.set(str(value))
                else:
                    self._on_exit(int(value))
        except queue.Empty:
            pass
        self.root.after(80, self._poll)

    def _on_line(self, line: str):
        if line.startswith(REVIEW_MARKER):
            self.review_xml = Path(line[len(REVIEW_MARKER):].strip())
            self.outputs["musicxml"] = self.review_xml
            self.b_xml.configure(state="normal")
            self.b_continue.configure(state="normal")
            self.progress.stop()
            self.progress.configure(mode="determinate", value=0)
            self.v_status.set("Check the notes in MuseScore, export MusicXML over the same "
                              "file, then press Continue.")
            return
        m = _PCT.search(line)
        if m:
            if str(self.progress.cget("mode")) != "determinate":
                self.progress.stop()
                self.progress.configure(mode="determinate")
            self.progress.configure(value=int(m.group(1)))
            self.v_status.set(line.strip())
            return  # don't flood the log with progress lines
        m = _WROTE.match(line.strip())
        if m:
            path = Path(m.group(1))
            self.outputs[m.group(2)] = path
            if m.group(2) == "mp4":
                self.b_video.configure(state="normal")
            if m.group(2) == "musicxml":
                self.b_xml.configure(state="normal")
        if line.startswith("Rendering") or line.startswith("Playing"):
            self.v_status.set(line.strip())
        if line.strip():
            self._append(line)

    def _on_exit(self, rc: int):
        self.progress.stop()
        self._set_running(False)
        self.job = None
        if rc == 0:
            self.progress.configure(mode="determinate", value=100)
            self.v_status.set("Done." + ("  Press Open video to watch it."
                                         if "mp4" in self.outputs else ""))
        else:
            self.progress.configure(mode="determinate", value=0)
            self.v_status.set("Failed. See the messages below.")
            self._append(f"(exit code {rc})")

    # ------------------------------------------------------------ opens --

    def _out_path(self, p: Path) -> Path:
        return p if p.is_absolute() else Path(self.v_out.get()) / p.name

    def open_video(self):
        if "mp4" in self.outputs:
            open_path(self._out_path(self.outputs["mp4"]))

    def open_xml(self):
        if "musicxml" in self.outputs:
            open_path(self.outputs["musicxml"] if self.outputs["musicxml"].is_absolute()
                      else self._out_path(self.outputs["musicxml"]))

    def open_folder(self):
        d = Path(self.v_out.get() or ".")
        d.mkdir(parents=True, exist_ok=True)
        open_path(d)

    # -------------------------------------------------------------- log --

    def _append(self, text: str):
        self.log.configure(state="normal")
        self.log.insert("end", text + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def _clear_log(self):
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")


def tk_available() -> bool:
    try:
        import tkinter  # noqa: F401

        return True
    except ImportError:
        return False


def run_gui(initial: str | None = None) -> int:
    """Open the window. Returns an exit code."""
    try:
        import tkinter as tk
    except ImportError:
        print("This Python has no tkinter, so the window cannot open. Use the command line "
              "(--help).", file=sys.stderr)
        return 2
    hide_own_console()
    root = tk.Tk()
    try:
        from tkinter import ttk

        style = ttk.Style(root)
        if "vista" in style.theme_names():
            style.theme_use("vista")
    except Exception:  # noqa: BLE001
        pass
    App(root, initial)
    root.mainloop()
    return 0
