# Sheet music visualizer

Turns a PDF or image of printed sheet music into a MIDI file and a
falling-notes piano video (1080p, 60 fps, with piano audio), or plays it live
in a window.

```
sample.png  ->  OMR (Oemer)  ->  MusicXML  ->  [you fix it in MuseScore]  ->  MIDI  ->  MP4 / live preview
```

## Quick start (Windows app)

Nothing else to install: ffmpeg, fluidsynth and a piano SoundFont are inside
the app.

1. Unzip `sheet-music-visualizer-win64.zip` into a normal folder, for example
   `C:\smv`. Do not run it from inside the zip.
2. Double-click `sheet-music-visualizer\sheet-music-visualizer.exe`. A window
   opens (you can also drag a PDF or image onto the exe to open the window with
   that file filled in).
3. In the window:
   - **Sheet music**: Browse to a PDF or image of one page (or a MusicXML file
     you already fixed, which skips the note reading).
   - **Save to folder**: defaults to an `out` folder next to your file.
   - **Make**: MP4 video, a live preview only, MP4 then live preview, or the
     MIDI file only. **Frame rate**: 60 or 30.
   - **Pause after reading the notes**: opens the MusicXML in MuseScore (if
     installed) and waits. Fix the notes, export MusicXML over the same file,
     then press **Continue**.
   - **Quick encode**: faster video encoding, slightly bigger file.
   - Press **Start**. Messages and progress show at the bottom; reading the
     notes takes a few minutes. When it is done, press **Open video**.

The command line still works the same way. From PowerShell in that folder:

```
.\sheet-music-visualizer\sheet-music-visualizer.exe --check
.\sheet-music-visualizer\sheet-music-visualizer.exe mysong.pdf
```

`--check` should say `bundled` for ffmpeg, fluidsynth and SoundFont. Output
goes to `out\`: `mysong.musicxml`, `mysong.mid`, `mysong.mp4`. Use `--gui` to
open the window from a terminal.

If Windows SmartScreen says "Windows protected your PC", click
**More info > Run anyway** (the app is not code-signed).

## GPU edition (NVIDIA)

`sheet-music-visualizer-gpu-win64.zip` is the same app, but Oemer reads the
notes on an NVIDIA GPU (CUDA) when it can. Everything else (rendering, audio,
encoding) is the same as the normal zip. It uses the CUDA and cuDNN already
installed on your PC; they are not inside the zip.

It needs:

- An NVIDIA GPU (GTX 900 series or newer; an RTX 3070 is fine) with a recent
  driver.
- **CUDA Toolkit 12.x**, for example 12.8. Not CUDA 13: its DLLs have other
  names and this build cannot use them. CUDA 12 and 13 can be installed side
  by side.
- **cuDNN 9 for CUDA 12** (the Windows installer, or the zip unpacked into
  `C:\Program Files\NVIDIA\CUDNN\v9.x\` or into CUDA's `bin` folder).

The app looks for these DLLs: `cudart64_12`, `cublas64_12`, `cublasLt64_12`,
`cufft64_11` and `cudnn64_9`, in the `CUDA_PATH_V12_*` folders, the default
install folders and `PATH`. To point it somewhere else, set `SMV_CUDA_DIRS`
to the folder(s), separated by `;`.

Check it with `--check`. The `GPU` line names your card when it works, or
says what is missing and that the CPU is used instead. The window shows the
same line under **Options**. If the GPU is missing or fails, the app reads
the notes on the CPU instead, so it always works. Choose **Read notes on:
GPU only / CPU only** in the window, or pass `--device gpu|cpu`, to force
one. After each run the log says how long the note reading took and where.

## Optional tools and overrides

| Tool | Default | Override |
|---|---|---|
| ffmpeg | bundled (GPLv3 build with x264) | `SMV_FFMPEG` = path to ffmpeg.exe |
| fluidsynth | bundled (official release) | `SMV_FLUIDSYNTH` = path to fluidsynth.exe |
| SoundFont | bundled Upright Piano KW (FreePats, CC0) | `--soundfont PATH` or `SMV_SOUNDFONT` |
| MuseScore 4 | optional, for the review step | found in Program Files, or `--musescore PATH` |
| Audiveris | optional fallback OMR engine | used if `audiveris` is on PATH |

For a different piano sound, pass any General MIDI `.sf2` (for example a
Salamander Grand Piano SoundFont) with `--soundfont`. Licences of the bundled
tools are in `THIRD_PARTY_LICENSES.txt` and `licenses\` next to the exe.

## The review step (MuseScore)

OMR is never perfect. After recognition the program pauses:

1. It opens `out\<name>.musicxml` in MuseScore (if found).
2. Fix wrong notes, durations and rests. The program prints a warning listing
   bars whose length looks wrong; check those first.
3. In MuseScore use **File > Export > MusicXML** and overwrite the same file.
   (Plain Save writes a `.mscz`, which this tool does not read.)
4. Press Enter in the terminal to continue to MIDI and video.

Skip the pause with `--no-review`. Start again from an edited file, without
running OMR, with `--from-xml out\<name>.musicxml`.

## Command line

```
sheet-music-visualizer INPUT [options]           (PDF, PNG, JPG ...)
sheet-music-visualizer --from-xml FILE [options] (.musicxml, .xml, .mxl)
```

| Option | Meaning |
|---|---|
| `--out DIR` | output folder (default `out`) |
| `--engine oemer\|audiveris` | OMR engine (default oemer, falls back to the other if it fails) |
| `--no-fallback` | do not try the other engine |
| `--timeout SEC` | OMR time limit (default 1200) |
| `--no-review` | do not pause for MuseScore |
| `--musescore PATH` | MuseScore executable |
| `--soundfont SF2` | SoundFont for the audio |
| `--no-video` | stop after the MIDI file |
| `--fps N` | video frame rate (default 60) |
| `--lead-in SEC` | falling notes before the first sound (default 2) |
| `--preset NAME` | x264 preset; `veryfast` encodes quicker (default `medium`) |
| `--play` | live preview window instead of an MP4 |
| `--play-after` | MP4, then the live preview |
| `--preview-png` | also save 4 still frames |
| `--check` | list the helper tools found, then exit |
| `--version` | print the version |

Live preview keys: **space** pause, **left/right** seek 5 s, **up/down**
speed (other than 1x plays muted), **Esc** quit.

## Input tips

- One page only (page 1 of a PDF is used). Multi-page scores are not supported.
- Printed music only, not handwritten.
- PDFs are rendered at 300 dpi. For images, use the highest resolution you
  have; scans at 300 dpi work best. Small screenshots are upscaled, but
  anything below about 150 dpi may fail.
- One system (a pair of staves) per image is fine: the image is placed on an
  A4 page at print scale before OMR.
- Oemer takes about 3 to 5 minutes per page on a CPU. The first run downloads
  its models (about 110 MB) unless the app was built with them.

### Screenshot tips

The command is the same for any image (`sheet-music-visualizer.exe song.png`);
what matters is the picture. Oemer needs to see all five lines of every staff.

- **Zoom in before you take it.** Zoom your score viewer or PDF reader to
  150-200% so staff lines are at least about 10 px apart (roughly 40 px
  from the top to the bottom line of one staff). Bigger is better.
- **Crop to the music.** Leave out window borders, toolbars, the mouse
  pointer, page shadows and anything overlapping the staves. A little white
  margin around the music is fine.
- **One system or a few per image.** A single row (or a grand staff pair) up
  to one full page works; split long scores into several images.
- **Plain background.** White or light grey works best; dark mode is
  handled but plain black-on-white is safest. No highlights or colour marks.
- **Use PNG, not JPG** (JPG blurs thin lines), and take it straight from
  the screen, not a phone photo of a screen.
- **A PDF beats a screenshot.** If the score is a PDF, pass the PDF itself.

If OMR still fails, the error says why and the full Oemer output is in
`out/work/<name>_oemer.log`.

## Running from source

Python 3.11. ffmpeg comes with the `imageio-ffmpeg` package; fluidsynth and a
SoundFont must be on PATH / set with `SMV_FLUIDSYNTH` and `SMV_SOUNDFONT`
(or run `scripts\build_exe.ps1` once, which downloads both into `vendor\`
where the source version finds them too).

```
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -e .[dev]
pip install --no-deps -r requirements-oemer.txt
python run.py tests\data\sample.png
python run.py     # no arguments: opens the window
pytest            # fast tests
pytest -m slow    # real OMR and MP4 tests (minutes)
```

Oemer is installed with `--no-deps` on purpose: its package asks for the
newest `onnxruntime-gpu`, but onnxruntime 1.20 and newer cannot load its
model, and OpenCV 5 breaks it. `pyproject.toml` pins working versions.

## Building the Windows app

```
powershell -ExecutionPolicy Bypass -File scripts\build_exe.ps1
```

This makes a build venv, installs everything, downloads Oemer's models,
the latest FluidSynth Windows release and the Upright Piano KW SoundFont,
runs PyInstaller with `smv.spec` (one-folder, no UPX) and writes
`dist\sheet-music-visualizer-win64.zip`. Add `-Edition gpu` for the GPU
edition (onnxruntime-gpu 1.19.2 instead of onnxruntime 1.19.2), written to
`dist\sheet-music-visualizer-gpu-win64.zip`. The GitHub Actions workflow
`windows-exe.yml` does the same on `windows-latest` and runs the sample page
through the exe with nothing on PATH but Windows itself.

The zip is about 390 MB (Oemer's models, onnxruntime, OpenCV, SciPy, ffmpeg,
fluidsynth and the SoundFont). Some antivirus tools flag new PyInstaller apps; the build does not use
UPX packing, which reduces that.
