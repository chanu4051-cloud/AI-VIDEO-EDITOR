# AI VIDEO EDITOR

Automated AI video editing pipeline connected **exclusively** to Google Drive using **HyperFrames** (`heygen-com/hyperframes`), **yt-dlp**, **FFmpeg**, and **Faster-Whisper**.

## Google Drive Structure

```text
/content/drive/MyDrive/AI EDITOR/
├── REFERENCES/   # Reference videos (or links.txt) for pacing, cut rhythm & style
├── RAW/          # Raw videos (or links.txt) to edit
└── EXPORTS/      # Finished .mp4 videos, .srt captions & style_profile.json
```

## Quick Start (Google Colab)

1. Upload your reference videos (or a `links.txt` with one URL per line) to `MyDrive/AI EDITOR/REFERENCES/`.
2. Upload your raw footage (or a `links.txt`) to `MyDrive/AI EDITOR/RAW/`.
3. Open [`AI_Editor.ipynb`](AI_Editor.ipynb) in Google Colab (recommended runtime: **T4 GPU**).
4. Run all cells — the notebook:
   - Mounts Google Drive and ensures `REFERENCES/`, `RAW/`, and `EXPORTS/` exist.
   - Clones or pulls the latest code from this repository.
   - Installs **Node.js 22+** (>= 22.19), **FFmpeg**, **yt-dlp**, **faster-whisper**, and **HyperFrames** (+ Chromium via `hyperframes browser ensure`).
   - Runs `python edit_pipeline.py`.

## How `edit_pipeline.py` Works

1. **Google Drive validation**: Strictly reads from and writes to `/content/drive/MyDrive/AI EDITOR/`.
2. **URL ingestion (`yt-dlp`)**: If `links.txt` exists in `REFERENCES/` or `RAW/`, downloads each URL (with `.yt_dlp_archive.txt` tracking so re-runs skip already-downloaded links).
3. **Reference style analysis (`FFmpeg` / `FFprobe`)**: Detects scene cuts, shot pacing (`fast` / `medium` / `calm`), brightness/luminance, and dominant accent colors from `REFERENCES/`, saving the result to `EXPORTS/style_profile.json`.
4. **Word-level transcription (`faster-whisper`)**: Transcribes each `RAW/` video (GPU `float16` when CUDA is available, CPU `int8` otherwise) with VAD and trailing-silence hallucination filtering.
5. **Jump-cuts & normalization (`FFmpeg`)**: Trims long pauses according to the reference pacing tier, adds short audio fades, preserves orientation (`1080×1920` portrait or `1920×1080` landscape), and re-encodes with a 1-second GOP (`-g 30`) for frame-accurate HyperFrames seeking.
6. **Composition generation (`HyperFrames`)**: Builds a lint-clean HyperFrames HTML/CSS/GSAP project featuring:
   - Dynamic punch-ins & cut transitions synced to jump-cut seams.
   - Frame-0 hook title badge, callout/stat cards, timeline progress bar, and outro pill.
   - Word-by-word animated captions inside platform safe zones (9:16 TikTok/Reels/Shorts safe area or 16:9 title-safe area).
7. **Render & delivery (`HyperFrames` + `FFmpeg`)**: Lints and renders via the HyperFrames CLI, then finalizes a universal H.264 (`yuv420p`) / AAC (`+faststart`) `.mp4` and `.srt` sidecar in `EXPORTS/`.

## CLI Options

```bash
python edit_pipeline.py \
  --whisper-model small \   # tiny, base, small, medium, large-v3-turbo (or WHISPER_MODEL env)
  --quality looks \         # draft, looks, delivery (or RENDER_QUALITY env)
  --fps 30 \                # target frame rate (or RENDER_FPS env)
  --no-jump-cuts \          # keep full raw timeline without pause trimming
  --force                   # re-render even if export already exists
```

## HyperFrames Agent Skills

HyperFrames skills were installed into this workspace with:

```bash
npx skills add heygen-com/hyperframes
```

`skills-lock.json` tracks the installed skill versions and commits. The large `hyperframes-docs` documentation bundle (129 MB) is excluded via `.gitignore`.