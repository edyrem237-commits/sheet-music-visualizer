# Sheet music visualizer

Turns a PDF or image of printed sheet music into a MIDI file and a
falling-notes piano video (1080p, 60 fps, with piano audio), or plays it live
in a window.

```
sample.png  ->  OMR (Oemer)  ->  MusicXML  ->  [you fix it in MuseScore]  ->  MIDI  ->  MP4 / live preview
```

## Quick start (Windows app)

1. Unzip `sheet-music-visualizer-win64.zip` anywhere (not under
   `C:\Program Files`: Oemer writes its model files next to itself).
2. Install the helpers (see [Setup](#setup)): ffmpeg, fluidsynth and a SoundFont.
3. Open a terminal in the unzipped folder and check everything is found:

   ```
   sheet-music-visualizer\sheet-music-visualizer.exe --check
   ```

4. Run it on one page of music:

   ```
   sheet-music-visualizer\sheet-music-visualizer.exe mysong.pdf --soundfont C:\sf2\FluidR3_GM.sf2
   ```

   Output goes to `out\`: `mysong.musicxml`, `mysong.mid`, `mysong.mp4`.

## Setup

| Tool | Needed for | How to get it |
|---|---|---|
| ffmpeg | MP4 output | `winget install ffmpeg`, or a build from ffmpeg.org, on PATH |
| fluidsynth | piano audio | Zip from github.com/FluidSynth/fluidsynth/releases (`*win10-x64*.zip`). Add its `bin` folder to PATH or set `SMV_FLUIDSYNTH` to `fluidsynth.exe` |
| SoundFont (.sf2) | piano audio | Any General MIDI SoundFont, for example FluidR3_GM.sf2 or a Salamander Grand Piano .sf2. Pass `--soundfont PATH` or set `SMV_SOUNDFONT` |
| MuseScore 4 (optional) | review step | musescore.org. Found automatically in Program Files, or pass `--musescore PATH` |
| Audiveris (optional) | fallback OMR engine | Used only if `audiveris` is on PATH |

To set the SoundFont once instead of passing it every time:

```
setx SMV_SOUNDFONT "C:\sf2\FluidR3_GM.sf2"
```

`--check` lists what was found. If something is missing, the program stops
before the slow OMR step and says what to install. `--no-video` stops at the
MIDI file and needs none of the helpers.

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

## Running from source

Python 3.11:

```
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -e .[dev]
pip install --no-deps -r requirements-oemer.txt
python run.py tests\data\sample.png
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

This makes a build venv, installs everything, downloads Oemer's models into
the package, runs PyInstaller with `smv.spec` (one-folder, no UPX) and writes
`dist\sheet-music-visualizer-win64.zip`. The GitHub Actions workflow
`windows-exe.yml` does the same on `windows-latest` and runs the sample page
through the exe with no Python on PATH.

The folder is large (several hundred MB: Oemer's models, onnxruntime, OpenCV,
SciPy). Some antivirus tools flag new PyInstaller apps; the build does not use
UPX packing, which reduces that.
