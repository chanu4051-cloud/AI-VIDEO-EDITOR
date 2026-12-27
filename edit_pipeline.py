#!/usr/bin/env python3
"""
AI Video Editing Pipeline (Google Drive + HyperFrames + yt-dlp + FFmpeg + Faster-Whisper)

Connects exclusively to Google Drive:
    /content/drive/MyDrive/AI EDITOR/
        ├── REFERENCES/   # Reference videos (or links.txt) for pacing/style analysis
        ├── RAW/          # Raw input videos (or links.txt) to edit
        └── EXPORTS/      # Finished rendered .mp4 videos (+ .srt & style_profile.json)

Workflow:
    1. Ensure Google Drive folders exist under /content/drive/MyDrive/AI EDITOR/.
    2. If links.txt exists in REFERENCES/ or RAW/, download URLs with yt-dlp.
    3. Analyze REFERENCES/ videos with FFmpeg/FFprobe to extract pacing, cut rhythm,
       color palette, luminance, and typography/motion parameters.
    4. Transcribe each RAW/ video with faster-whisper for word-level timestamps
       (filtering silence hallucinations).
    5. Build intelligent jump-cuts and normalize footage with FFmpeg (-g fps for
       smooth frame-accurate seeking in HyperFrames).
    6. Generate a HyperFrames HTML/CSS/GSAP composition with motion graphics,
       animated word-by-word captions, and reference-modeled cut transitions/punch-ins.
    7. Lint and render the composition via the HyperFrames CLI.
    8. Finalize, optimize (+faststart, H.264/yuv420p/AAC), and verify the output .mp4
       using FFmpeg/FFprobe directly in /content/drive/MyDrive/AI EDITOR/EXPORTS/.
"""

from __future__ import annotations

import argparse
import colorsys
import dataclasses
import html
import json
import logging
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Exclusive Google Drive Directory Layout
# ---------------------------------------------------------------------------
DRIVE_MOUNT = Path("/content/drive/MyDrive")
DRIVE_ROOT = DRIVE_MOUNT / "AI EDITOR"
REFERENCES_DIR = DRIVE_ROOT / "REFERENCES"
RAW_DIR = DRIVE_ROOT / "RAW"
EXPORTS_DIR = DRIVE_ROOT / "EXPORTS"

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi"}
GSAP_CDN_URL = "https://cdn.jsdelivr.net/npm/gsap@3/dist/gsap.min.js"

# Stop words ignored when selecting emphasis / callout keywords
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
    "can", "could", "did", "do", "does", "doing", "done", "for", "from", "get",
    "got", "had", "has", "have", "having", "he", "her", "here", "him", "his",
    "how", "i", "if", "in", "into", "is", "it", "its", "just", "know", "like",
    "make", "me", "more", "most", "my", "no", "not", "now", "of", "on", "one",
    "only", "or", "other", "our", "out", "over", "really", "right", "said",
    "say", "see", "she", "should", "so", "some", "than", "that", "the", "their",
    "them", "then", "there", "these", "they", "thing", "think", "this", "those",
    "to", "too", "up", "us", "very", "want", "was", "way", "we", "well", "were",
    "what", "when", "where", "which", "while", "who", "will", "with", "would",
    "yeah", "yes", "you", "your", "youre", "dont", "cant", "wont", "im", "ive",
    "thats", "its", "well", "also", "going", "gonna", "wanna", "actually",
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("ai_video_editor")


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------
@dataclass
class MediaInfo:
    path: Path
    duration: float
    width: int
    height: int
    fps: float
    has_audio: bool
    codec_name: str = ""
    audio_codec: str = ""

    @property
    def is_portrait(self) -> bool:
        return self.height > self.width

    @property
    def aspect_ratio(self) -> float:
        return self.width / self.height if self.height else 16 / 9


@dataclass
class WordToken:
    id: str
    text: str
    start: float
    end: float


@dataclass
class KeepSegment:
    start: float
    end: float

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass
class CaptionGroup:
    index: int
    start: float
    end: float
    words: list[WordToken] = field(default_factory=list)


@dataclass
class CalloutCard:
    index: int
    start: float
    end: float
    kicker: str
    headline: str
    kind: str = "emphasis"  # "stat" | "emphasis" | "chapter"


@dataclass
class StyleProfile:
    pacing_profile: str = "medium"          # "fast" | "medium" | "calm"
    median_shot_len: float = 3.2
    avg_shot_len: float = 3.5
    cuts_per_minute: float = 18.0
    avg_luminance: float = 110.0            # 0..255
    color_ground: str = "#0B0D14"
    color_ink: str = "#FFFFFF"
    color_accent: str = "#F59E0B"
    color_accent_secondary: str = "#38BDF8"
    color_scrim: str = "rgba(11, 13, 20, 0.72)"
    font_display: str = "Montserrat"
    font_body: str = "Inter"
    words_per_caption_group: int = 3
    min_pause_cut_sec: float = 0.55
    punch_in_scale: float = 1.07
    punch_in_every_sec: float = 6.5
    card_density_sec: float = 8.0
    transition_style: str = "blur_swap"     # "whip" | "blur_swap" | "soft_cut"
    caption_ease: str = "power4.out"
    reference_count: int = 0
    reference_files: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Subprocess & Tooling Helpers
# ---------------------------------------------------------------------------
def run_cmd(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    check: bool = True,
    capture: bool = True,
    timeout: int | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a command without shell interpolation so Drive paths with spaces are safe."""
    log.debug("CMD: %s", " ".join(cmd))
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        check=check,
        text=True,
        capture_output=capture,
        timeout=timeout,
    )


def resolve_hyperframes_cmd() -> list[str]:
    """Prefer globally installed `hyperframes`, falling back to `npx --yes hyperframes`."""
    binary = shutil.which("hyperframes")
    if binary:
        return [binary]
    if shutil.which("npx"):
        return ["npx", "--yes", "hyperframes"]
    raise RuntimeError(
        "Neither `hyperframes` nor `npx` was found on PATH. "
        "Install Node.js 22+ and run `npm install -g hyperframes`."
    )


def require_drive_directories() -> None:
    """Validate Google Drive mount and ensure REFERENCES/, RAW/, and EXPORTS/ exist."""
    if not DRIVE_MOUNT.exists():
        raise RuntimeError(
            f"Google Drive is not mounted at '{DRIVE_MOUNT}'.\n"
            "In Google Colab, run:\n"
            "    from google.colab import drive\n"
            "    drive.mount('/content/drive')\n"
            f"This pipeline connects exclusively to '{DRIVE_ROOT}'."
        )
    for folder in (DRIVE_ROOT, REFERENCES_DIR, RAW_DIR, EXPORTS_DIR):
        folder.mkdir(parents=True, exist_ok=True)
    log.info("Google Drive workspace ready: %s", DRIVE_ROOT)


def verify_prerequisites(skip_hyperframes: bool = False) -> list[str]:
    """Ensure required external tools exist before processing."""
    for tool in ("ffmpeg", "ffprobe", "yt-dlp"):
        if not shutil.which(tool):
            raise RuntimeError(f"Required tool `{tool}` is missing from PATH.")
    return [] if skip_hyperframes else resolve_hyperframes_cmd()


def list_videos(folder: Path) -> list[Path]:
    """Return sorted media video files directly inside a folder (ignoring hidden files)."""
    if not folder.exists():
        return []
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in VIDEO_EXTENSIONS
    )


# ---------------------------------------------------------------------------
# Color & Contrast Math (Pure Python stdlib)
# ---------------------------------------------------------------------------
def rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    r, g, b = (max(0, min(255, int(c))) for c in rgb)
    return f"#{r:02X}{g:02X}{b:02X}"


def hex_to_rgb(color: str) -> tuple[int, int, int]:
    c = color.strip().lstrip("#")
    if len(c) == 3:
        c = "".join(ch * 2 for ch in c)
    return (int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16))


def relative_luminance(rgb: tuple[int, int, int]) -> float:
    def channel(v: int) -> float:
        s = v / 255.0
        return s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4

    r, g, b = rgb
    return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b)


def contrast_ratio(c1: str, c2: str) -> float:
    l1 = relative_luminance(hex_to_rgb(c1))
    l2 = relative_luminance(hex_to_rgb(c2))
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def ensure_readable_accent(rgb: tuple[int, int, int], fallback: str = "#F59E0B") -> str:
    """Boost saturation/value slightly so extracted accents stay legible on dark scrims."""
    r, g, b = (c / 255.0 for c in rgb)
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    if s < 0.25:
        return fallback
    s = max(0.65, min(0.95, s))
    v = max(0.78, min(0.98, v))
    rr, gg, bb = colorsys.hsv_to_rgb(h, s, v)
    candidate = rgb_to_hex((int(rr * 255), int(gg * 255), int(bb * 255)))
    if contrast_ratio(candidate, "#0B0D14") < 4.5:
        return fallback
    return candidate


# ---------------------------------------------------------------------------
# Step 1: yt-dlp Downloader
# ---------------------------------------------------------------------------
def parse_links_file(links_path: Path) -> list[str]:
    """Read deduplicated http/https URLs from links.txt, ignoring blanks and # comments."""
    if not links_path.is_file():
        return []
    seen: set[str] = set()
    urls: list[str] = []
    for raw_line in links_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if not re.match(r"^https?://", line, re.IGNORECASE):
            log.warning("Skipping non-URL line in %s: %s", links_path, line)
            continue
        if line not in seen:
            seen.add(line)
            urls.append(line)
    return urls


def download_links_if_present(folder: Path) -> int:
    """Download URLs listed in <folder>/links.txt using yt-dlp into <folder>."""
    links_path = folder / "links.txt"
    urls = parse_links_file(links_path)
    if not urls:
        return 0

    log.info("Found %d URL(s) in %s — downloading via yt-dlp...", len(urls), links_path)
    archive_file = folder / ".yt_dlp_archive.txt"
    downloaded = 0

    for idx, url in enumerate(urls, start=1):
        log.info("[%d/%d] Downloading: %s", idx, len(urls), url)
        cmd = [
            "yt-dlp",
            "--no-playlist",
            "--ignore-errors",
            "-f",
            (
                "bestvideo[ext=mp4][vcodec^=avc1][height<=1080]+bestaudio[ext=m4a]/"
                "bestvideo[ext=mp4][height<=1080]+bestaudio/"
                "best[ext=mp4]/best"
            ),
            "--merge-output-format", "mp4",
            "--download-archive", str(archive_file),
            "--restrict-filenames",
            "--no-overwrites",
            "-o", str(folder / "%(title).80s_%(id)s.%(ext)s"),
            url,
        ]
        proc = run_cmd(cmd, check=False, capture=True)
        if proc.returncode == 0:
            downloaded += 1
        else:
            log.warning("yt-dlp failed for %s (exit %d): %s", url, proc.returncode, proc.stderr.strip()[-300:])

    log.info("Finished yt-dlp batch in %s (%d/%d succeeded).", folder.name, downloaded, len(urls))
    return downloaded


# ---------------------------------------------------------------------------
# FFprobe / FFmpeg Media Inspection
# ---------------------------------------------------------------------------
def _parse_fps(rate_str: str | None) -> float:
    if not rate_str or rate_str in {"0/0", "N/A"}:
        return 30.0
    if "/" in rate_str:
        num_s, den_s = rate_str.split("/", 1)
        try:
            num, den = float(num_s), float(den_s)
            if den > 0 and num > 0:
                return max(1.0, min(120.0, num / den))
        except ValueError:
            return 30.0
    try:
        return max(1.0, min(120.0, float(rate_str)))
    except ValueError:
        return 30.0


def probe_media(path: Path) -> MediaInfo:
    """Inspect video metadata using ffprobe, accounting for rotation metadata."""
    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_format",
        "-show_streams",
        "-of", "json",
        str(path),
    ]
    proc = run_cmd(cmd, check=True, capture=True)
    data = json.loads(proc.stdout)

    video_stream: dict[str, Any] | None = None
    audio_stream: dict[str, Any] | None = None
    for stream in data.get("streams", []):
        ctype = stream.get("codec_type")
        if ctype == "video" and video_stream is None:
            video_stream = stream
        elif ctype == "audio" and audio_stream is None:
            audio_stream = stream

    if not video_stream:
        raise RuntimeError(f"No video stream found in {path}")

    width = int(video_stream.get("width", 1920))
    height = int(video_stream.get("height", 1080))

    # Account for mobile video rotation metadata
    rotation = 0
    tags = video_stream.get("tags") or {}
    if "rotate" in tags:
        try:
            rotation = int(float(tags["rotate"])) % 360
        except ValueError:
            rotation = 0
    for side in video_stream.get("side_data_list") or []:
        if "rotation" in side:
            try:
                rotation = int(float(side["rotation"])) % 360
            except ValueError:
                pass
    if rotation in (90, 270):
        width, height = height, width

    fps = _parse_fps(video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate"))
    duration = float(
        data.get("format", {}).get("duration")
        or video_stream.get("duration")
        or 0.0
    )

    return MediaInfo(
        path=path,
        duration=max(0.0, duration),
        width=width,
        height=height,
        fps=fps,
        has_audio=audio_stream is not None,
        codec_name=str(video_stream.get("codec_name", "")),
        audio_codec=str(audio_stream.get("codec_name", "")) if audio_stream else "",
    )


def detect_scene_cuts(video_path: Path, threshold: float = 0.28) -> list[float]:
    """Detect visual cut timestamps (seconds) using FFmpeg scene-change filter."""
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-i", str(video_path),
        "-vf", f"select='gt(scene,{threshold})',showinfo",
        "-an",
        "-f", "null",
        "-",
    ]
    proc = run_cmd(cmd, check=False, capture=True)
    cuts: list[float] = []
    for match in re.finditer(r"pts_time:([0-9]+(?:\.[0-9]+)?)", proc.stderr):
        t = float(match.group(1))
        if not cuts or (t - cuts[-1]) >= 0.25:
            cuts.append(t)
    return cuts


def detect_trailing_silence_start(video_path: Path, duration: float) -> float | None:
    """Detect start timestamp of a trailing silence (>= 0.6s at -35 dB)."""
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-i", str(video_path),
        "-af", "silencedetect=noise=-35dB:d=0.6",
        "-vn",
        "-f", "null",
        "-",
    ]
    proc = run_cmd(cmd, check=False, capture=True)
    last_start: float | None = None
    for line in proc.stderr.splitlines():
        m_start = re.search(r"silence_start:\s*([0-9]+(?:\.[0-9]+)?)", line)
        if m_start:
            last_start = float(m_start.group(1))
        m_end = re.search(r"silence_end:\s*([0-9]+(?:\.[0-9]+)?)", line)
        if m_end and last_start is not None:
            end_val = float(m_end.group(1))
            if end_val < duration - 0.35:
                last_start = None
    return last_start


def sample_video_colors(video_path: Path, duration: float, samples: int = 8) -> tuple[float, list[tuple[int, int, int]]]:
    """
    Sample evenly spaced frames via FFmpeg raw RGB pipe to compute mean scene
    luminance (0..255) and vibrant dominant accent RGB colors with zero extra deps.
    """
    w, h = 64, 36
    frame_bytes = w * h * 3
    if duration <= 0.2:
        return 110.0, [(245, 158, 11), (56, 189, 248)]

    timestamps = [
        max(0.05, min(duration - 0.05, duration * (i + 0.5) / samples))
        for i in range(samples)
    ]
    luma_values: list[float] = []
    vibrant_buckets: dict[tuple[int, int, int], int] = {}

    for ts in timestamps:
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel", "error",
            "-ss", f"{ts:.3f}",
            "-i", str(video_path),
            "-frames:v", "1",
            "-vf", f"scale={w}:{h}",
            "-f", "rawvideo",
            "-pix_fmt", "rgb24",
            "-",
        ]
        proc = subprocess.run(cmd, capture_output=True, check=False)
        raw = proc.stdout
        if len(raw) < frame_bytes:
            continue
        frame_luma = 0.0
        pixels = w * h
        for idx in range(0, frame_bytes, 3):
            r, g, b = raw[idx], raw[idx + 1], raw[idx + 2]
            frame_luma += 0.299 * r + 0.587 * g + 0.114 * b
            _, sat, val = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
            if sat >= 0.35 and 0.25 <= val <= 0.95:
                bucket = (r // 24 * 24 + 12, g // 24 * 24 + 12, b // 24 * 24 + 12)
                vibrant_buckets[bucket] = vibrant_buckets.get(bucket, 0) + 1
        luma_values.append(frame_luma / pixels)

    avg_luma = statistics.mean(luma_values) if luma_values else 110.0
    ranked = sorted(vibrant_buckets.items(), key=lambda kv: kv[1], reverse=True)
    dominant = [rgb for rgb, _ in ranked[:6]]
    return avg_luma, dominant


# ---------------------------------------------------------------------------
# Step 2: Reference Style & Pacing Analysis
# ---------------------------------------------------------------------------
def analyze_references(ref_dir: Path) -> StyleProfile:
    """Analyze videos in REFERENCES/ to derive pacing, cut cadence, palette, and motion style."""
    ref_videos = list_videos(ref_dir)
    if not ref_videos:
        log.info("No reference videos in %s — using default modern editorial StyleProfile.", ref_dir)
        return StyleProfile()

    log.info("Analyzing %d reference video(s) for pacing and visual style...", len(ref_videos))
    all_shots: list[float] = []
    all_cpm: list[float] = []
    all_luma: list[float] = []
    all_colors: list[tuple[int, int, int]] = []
    used_files: list[str] = []

    for ref in ref_videos:
        try:
            info = probe_media(ref)
            if info.duration < 0.5:
                continue
            cuts = detect_scene_cuts(ref)
            boundaries = [0.0, *cuts, info.duration]
            shots = [
                boundaries[i + 1] - boundaries[i]
                for i in range(len(boundaries) - 1)
                if (boundaries[i + 1] - boundaries[i]) >= 0.25
            ]
            if shots:
                all_shots.extend(shots)
            cpm = (len(cuts) / max(info.duration, 1.0)) * 60.0
            all_cpm.append(cpm)

            avg_luma, dom_colors = sample_video_colors(ref, info.duration)
            all_luma.append(avg_luma)
            all_colors.extend(dom_colors)
            used_files.append(ref.name)
            log.info(
                "  Ref %-36s | %.1fs | %d cuts (%.1f/min) | luma %.0f",
                ref.name[:36], info.duration, len(cuts), cpm, avg_luma,
            )
        except Exception as exc:
            log.warning("Skipping reference %s due to analysis error: %s", ref.name, exc)

    if not used_files:
        return StyleProfile()

    median_shot = statistics.median(all_shots) if all_shots else 3.2
    avg_shot = statistics.mean(all_shots) if all_shots else 3.5
    avg_cpm = statistics.mean(all_cpm) if all_cpm else 18.0
    mean_luma = statistics.mean(all_luma) if all_luma else 110.0

    # Derive pacing tier & HyperFrames motion tokens from measured reference shot lengths
    if median_shot < 2.5 or avg_cpm >= 24.0:
        pacing = "fast"
        words_per_group = 2
        min_pause_cut = 0.35
        punch_scale = 1.12
        punch_every = 4.2
        card_density = 6.0
        transition = "whip"
        caption_ease = "back.out(1.4)"
        font_display = "Archivo Black"
        font_body = "Montserrat"
    elif median_shot <= 5.0 and avg_cpm >= 10.0:
        pacing = "medium"
        words_per_group = 3
        min_pause_cut = 0.55
        punch_scale = 1.07
        punch_every = 6.5
        card_density = 8.5
        transition = "blur_swap"
        caption_ease = "power4.out"
        font_display = "Montserrat"
        font_body = "Inter"
    else:
        pacing = "calm"
        words_per_group = 5
        min_pause_cut = 0.85
        punch_scale = 1.035
        punch_every = 10.0
        card_density = 12.0
        transition = "soft_cut"
        caption_ease = "power2.out"
        font_display = "Playfair Display"
        font_body = "Inter"

    accent_primary = ensure_readable_accent(all_colors[0], "#F59E0B") if all_colors else "#F59E0B"
    accent_secondary = "#38BDF8"
    for rgb in all_colors[1:]:
        cand = ensure_readable_accent(rgb, "")
        if cand and cand != accent_primary:
            accent_secondary = cand
            break

    # Stronger dark scrim over bright reference footage per HyperFrames captions.md
    if mean_luma >= 180:
        scrim = "rgba(8, 10, 16, 0.84)"
    elif mean_luma >= 100:
        scrim = "rgba(10, 12, 18, 0.72)"
    else:
        scrim = "rgba(10, 12, 18, 0.58)"

    profile = StyleProfile(
        pacing_profile=pacing,
        median_shot_len=round(median_shot, 2),
        avg_shot_len=round(avg_shot, 2),
        cuts_per_minute=round(avg_cpm, 1),
        avg_luminance=round(mean_luma, 1),
        color_ground="#0B0D14",
        color_ink="#FFFFFF",
        color_accent=accent_primary,
        color_accent_secondary=accent_secondary,
        color_scrim=scrim,
        font_display=font_display,
        font_body=font_body,
        words_per_caption_group=words_per_group,
        min_pause_cut_sec=min_pause_cut,
        punch_in_scale=punch_scale,
        punch_in_every_sec=punch_every,
        card_density_sec=card_density,
        transition_style=transition,
        caption_ease=caption_ease,
        reference_count=len(used_files),
        reference_files=used_files,
    )
    log.info(
        "Style profile -> pacing=%s | median_shot=%.2fs | cuts/min=%.1f | accent=%s | font=%s | group=%d words",
        profile.pacing_profile,
        profile.median_shot_len,
        profile.cuts_per_minute,
        profile.color_accent,
        profile.font_display,
        profile.words_per_caption_group,
    )
    return profile


# ---------------------------------------------------------------------------
# Step 3: Faster-Whisper Word-Level Transcription
# ---------------------------------------------------------------------------
def load_whisper_model(model_size: str | None = None):
    """Initialize Faster-Whisper once, preferring CUDA float16 on Colab GPUs."""
    from faster_whisper import WhisperModel

    size = model_size or os.environ.get("WHISPER_MODEL", "small")
    device = "cpu"
    compute_type = "int8"

    try:
        import ctranslate2
        if ctranslate2.get_cuda_device_count() > 0:
            device = "cuda"
            compute_type = "float16"
    except Exception:
        pass

    log.info("Loading faster-whisper model '%s' on %s (%s)...", size, device, compute_type)
    return WhisperModel(size, device=device, compute_type=compute_type)


def clean_word_text(text: str) -> str:
    """Clean Whisper tokens and strip hallucinated/non-word symbols."""
    cleaned = text.strip()
    cleaned = re.sub(r"[\u266a\u266b\ufffd]+", "", cleaned)
    cleaned = re.sub(r"^\[[^\]]*\]$", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def extract_audio_wav(video_path: Path, wav_path: Path) -> Path:
    """Extract a 16kHz mono PCM WAV file from a video using FFmpeg."""
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(video_path),
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", "16000",
        "-ac", "1",
        str(wav_path),
    ]
    run_cmd(cmd, check=True)
    return wav_path


def _load_pcm16_wav_as_float32(wav_path: Path) -> Any:
    """Load a 16kHz mono PCM16 WAV into a float32 NumPy array (bypasses PyAV)."""
    import wave
    import numpy as np

    with wave.open(str(wav_path), "rb") as wf:
        raw_pcm = wf.readframes(wf.getnframes())
    return np.frombuffer(raw_pcm, dtype=np.int16).astype(np.float32) / 32768.0


def transcribe_video(
    model: Any,
    media: MediaInfo,
) -> list[WordToken]:
    """Transcribe a video with faster-whisper for word-level timestamps."""
    if not media.has_audio:
        log.info("No audio stream in %s — skipping transcription.", media.path.name)
        return []

    trailing_silence = detect_trailing_silence_start(media.path, media.duration)
    tokens: list[WordToken] = []
    word_idx = 0

    with tempfile.TemporaryDirectory(prefix="ai_editor_audio_") as audio_tmp:
        wav_path = extract_audio_wav(media.path, Path(audio_tmp) / "audio_16k_mono.wav")
        log.info("  Extracted 16kHz mono WAV for transcription: %s", wav_path.name)

        try:
            segments, info = model.transcribe(
                str(wav_path),
                word_timestamps=True,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 300},
            )
        except TypeError as exc:
            if "metadata_errors" not in str(exc):
                raise
            log.warning(
                "  PyAV rejected `metadata_errors`; falling back to direct PCM WAV decode "
                "(pin `av<14.0.0` in Colab to avoid this warning)."
            )
            audio_array = _load_pcm16_wav_as_float32(wav_path)
            segments, info = model.transcribe(
                audio_array,
                word_timestamps=True,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 300},
            )

        log.info(
            "  Detected language=%s (prob=%.2f) for %s",
            getattr(info, "language", "?"),
            getattr(info, "language_probability", 0.0),
            media.path.name,
        )

        # Consume the lazy segments generator inside the temp dir context so wav_path stays valid.
        for seg in segments:
            if not getattr(seg, "words", None):
                continue
            for w in seg.words:
                raw_text = clean_word_text(getattr(w, "word", ""))
                if not raw_text:
                    continue
                start = max(0.0, float(w.start))
                end = min(media.duration, max(start + 0.04, float(w.end)))
                # Drop Whisper hallucinations occurring inside trailing silence
                if trailing_silence is not None and start >= trailing_silence + 0.15:
                    continue
                # Ensure a single word per timed entry per HyperFrames captions.md
                parts = raw_text.split()
                if len(parts) == 1:
                    tokens.append(WordToken(id=f"w{word_idx}", text=parts[0], start=start, end=end))
                    word_idx += 1
                else:
                    step = (end - start) / len(parts)
                    for p_i, part in enumerate(parts):
                        p_start = start + p_i * step
                        p_end = p_start + max(0.04, step)
                        tokens.append(WordToken(id=f"w{word_idx}", text=part, start=p_start, end=p_end))
                        word_idx += 1

    log.info("  Extracted %d word-level timestamp token(s).", len(tokens))
    return tokens


# ---------------------------------------------------------------------------
# Step 4: Intelligent Jump-Cuts & FFmpeg Pre-processing
# ---------------------------------------------------------------------------
def build_keep_segments(
    words: list[WordToken],
    duration: float,
    min_pause_cut_sec: float,
    enable_jump_cuts: bool = True,
    pre_pad: float = 0.10,
    post_pad: float = 0.16,
) -> list[KeepSegment]:
    """Compute timeline keep-segments by cutting pauses longer than min_pause_cut_sec."""
    if not enable_jump_cuts or not words or duration <= 0.5:
        return [KeepSegment(start=0.0, end=max(0.1, duration))]

    raw_spans: list[KeepSegment] = []
    for w in words:
        s = max(0.0, w.start - pre_pad)
        e = min(duration, w.end + post_pad)
        if e <= s:
            continue
        if raw_spans and (s - raw_spans[-1].end) <= min_pause_cut_sec:
            raw_spans[-1].end = max(raw_spans[-1].end, e)
        else:
            raw_spans.append(KeepSegment(start=s, end=e))

    # Keep small natural clips at start/end if nearly full length
    if not raw_spans:
        return [KeepSegment(start=0.0, end=duration)]
    if raw_spans[0].start <= 0.35:
        raw_spans[0].start = 0.0
    if (duration - raw_spans[-1].end) <= 0.45:
        raw_spans[-1].end = duration

    # Filter micro-segments (< 0.15s) that can cause audio clicks
    cleaned = [seg for seg in raw_spans if seg.duration >= 0.15]
    if not cleaned:
        return [KeepSegment(start=0.0, end=duration)]

    # If cuts removed less than 0.6s total, keep the continuous footage
    kept_total = sum(seg.duration for seg in cleaned)
    if (duration - kept_total) < 0.6:
        return [KeepSegment(start=0.0, end=duration)]

    return cleaned


def remap_words_to_segments(
    words: list[WordToken],
    segments: list[KeepSegment],
) -> tuple[list[WordToken], list[float]]:
    """
    Remap original word timestamps onto the concatenated jump-cut timeline.
    Returns (remapped_words, cut_seam_timestamps_on_new_timeline).
    """
    remapped: list[WordToken] = []
    seams: list[float] = []
    offset = 0.0
    out_idx = 0

    for seg_idx, seg in enumerate(segments):
        if seg_idx > 0:
            seams.append(round(offset, 3))
        for w in words:
            if w.end <= seg.start or w.start >= seg.end:
                continue
            clipped_s = max(seg.start, w.start)
            clipped_e = min(seg.end, w.end)
            new_s = offset + (clipped_s - seg.start)
            new_e = max(new_s + 0.04, offset + (clipped_e - seg.start))
            remapped.append(
                WordToken(
                    id=f"w{out_idx}",
                    text=w.text,
                    start=round(new_s, 3),
                    end=round(new_e, 3),
                )
            )
            out_idx += 1
        offset += seg.duration

    return remapped, seams


def prepare_edited_source(
    media: MediaInfo,
    segments: list[KeepSegment],
    output_path: Path,
    target_w: int,
    target_h: int,
    target_fps: int = 30,
) -> MediaInfo:
    """
    Cut, scale/pad, normalize audio, and re-encode with 1-second GOP (-g fps)
    so HyperFrames seeking is fast and frame-accurate.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    scale_filter = (
        f"scale={target_w}:{target_h}:force_original_aspect_ratio=decrease,"
        f"pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2:color=#0B0D14,"
        f"fps={target_fps},format=yuv420p"
    )

    if len(segments) == 1 and segments[0].start <= 0.05 and abs(segments[0].end - media.duration) <= 0.15:
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(media.path),
            "-vf", scale_filter,
            "-c:v", "libx264", "-preset", "fast", "-crf", "18",
            "-g", str(target_fps), "-keyint_min", str(target_fps), "-sc_threshold", "0",
            "-pix_fmt", "yuv420p",
        ]
        if media.has_audio:
            cmd += ["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2"]
        else:
            cmd += ["-an"]
        cmd += ["-movflags", "+faststart", str(output_path)]
        run_cmd(cmd, check=True)
    else:
        filter_parts: list[str] = []
        concat_inputs: list[str] = []
        for idx, seg in enumerate(segments):
            s = f"{seg.start:.3f}"
            e = f"{seg.end:.3f}"
            filter_parts.append(
                f"[0:v]trim=start={s}:end={e},setpts=PTS-STARTPTS,{scale_filter}[v{idx}]"
            )
            if media.has_audio:
                fade_d = min(0.015, max(0.004, seg.duration * 0.1))
                fade_out_st = max(0.0, seg.duration - fade_d)
                filter_parts.append(
                    f"[0:a]atrim=start={s}:end={e},asetpts=PTS-STARTPTS,"
                    f"aresample=48000,afade=t=in:st=0:d={fade_d:.3f},"
                    f"afade=t=out:st={fade_out_st:.3f}:d={fade_d:.3f}[a{idx}]"
                )
                concat_inputs.append(f"[v{idx}][a{idx}]")
            else:
                concat_inputs.append(f"[v{idx}]")

        if media.has_audio:
            filter_parts.append(
                f"{''.join(concat_inputs)}concat=n={len(segments)}:v=1:a=1[outv][outa]"
            )
        else:
            filter_parts.append(
                f"{''.join(concat_inputs)}concat=n={len(segments)}:v=1:a=0[outv]"
            )

        filter_complex = ";".join(filter_parts)
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(media.path),
            "-filter_complex", filter_complex,
            "-map", "[outv]",
        ]
        if media.has_audio:
            cmd += ["-map", "[outa]", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2"]
        else:
            cmd += ["-an"]
        cmd += [
            "-c:v", "libx264", "-preset", "fast", "-crf", "18",
            "-g", str(target_fps), "-keyint_min", str(target_fps), "-sc_threshold", "0",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            str(output_path),
        ]
        run_cmd(cmd, check=True)

    return probe_media(output_path)


# ---------------------------------------------------------------------------
# Caption Grouping & Motion Graphic Extraction
# ---------------------------------------------------------------------------
def build_caption_groups(
    words: list[WordToken],
    max_words: int,
    duration: float,
    pause_break_sec: float = 0.15,
) -> list[CaptionGroup]:
    """Group word timestamps into clean, readable, non-overlapping caption groups."""
    if not words:
        return []

    max_words = max(2, min(6, max_words))
    groups: list[CaptionGroup] = []
    bucket: list[WordToken] = []

    for i, w in enumerate(words):
        bucket.append(w)
        is_last = i == len(words) - 1
        ends_sentence = w.text.endswith((".", "!", "?"))
        has_pause = (not is_last) and (words[i + 1].start - w.end >= pause_break_sec)
        hit_limit = len(bucket) >= max_words

        if is_last or ends_sentence or has_pause or hit_limit:
            start = max(0.12 if not groups else groups[-1].end + 0.02, bucket[0].start)
            raw_end = bucket[-1].end + 0.08
            if not is_last:
                next_start = words[i + 1].start
                end = min(raw_end, next_start - 0.01) if next_start > start + 0.18 else raw_end
            else:
                end = min(duration - 0.05, max(raw_end, start + 0.35))
            end = min(duration - 0.02, end)
            if end > start + 0.10:
                groups.append(CaptionGroup(index=len(groups), start=round(start, 3), end=round(end, 3), words=list(bucket)))
            bucket = []

    # Ensure strictly non-overlapping group windows
    for idx in range(len(groups) - 1):
        if groups[idx].end >= groups[idx + 1].start:
            groups[idx].end = round(max(groups[idx].start + 0.08, groups[idx + 1].start - 0.01), 3)

    return groups


def _human_title_from_stem(stem: str) -> str:
    cleaned = re.sub(r"[_-]+", " ", stem).strip()
    cleaned = re.sub(r"\s+[A-Za-z0-9]{11}$", "", cleaned).strip()  # drop trailing YT IDs
    words = cleaned.split()[:5]
    return " ".join(words).title() if words else "Featured Cut"


def derive_hook_title(words: list[WordToken], fallback_stem: str) -> str:
    """Create a punchy short hook headline from opening speech or filename."""
    if words:
        opening = " ".join(w.text for w in words[:6])
        opening = re.sub(r"[^\w\s'$%!?-]", "", opening).strip()
        if len(opening) >= 4:
            return opening.upper()[:42]
    return _human_title_from_stem(fallback_stem).upper()[:42]


def extract_callout_cards(
    words: list[WordToken],
    duration: float,
    card_density_sec: float,
) -> list[CalloutCard]:
    """Select high-signal moments (stats/numbers/emphasis keywords) for motion-graphic cards."""
    if duration < 5.0 or not words:
        return []

    cards: list[CalloutCard] = []
    min_gap = max(4.5, card_density_sec)
    last_card_time = 2.6  # leave room for opening hook badge

    for i, w in enumerate(words):
        if w.start < last_card_time or w.start > duration - 3.0:
            continue
        clean = re.sub(r"[^\w$%+.-]", "", w.text)
        alpha_lower = re.sub(r"[^a-z]", "", clean.lower())

        is_stat = bool(re.search(r"(\$|%|\d+(?:\.\d+)?[kKmMbBxX]?$|\b\d{2,}\b)", clean))
        is_key_word = len(alpha_lower) >= 7 and alpha_lower not in STOP_WORDS

        if not (is_stat or is_key_word):
            continue

        snippet_words = [t.text for t in words[max(0, i): min(len(words), i + 3)]]
        headline = re.sub(r"[^\w\s'$%.,!?+-]", "", " ".join(snippet_words)).strip().upper()
        if len(headline) < 3:
            continue

        card_dur = min(2.4, max(1.6, duration - w.start - 0.5))
        card_start = round(w.start, 3)
        card_end = round(min(duration - 0.25, card_start + card_dur), 3)
        if card_end <= card_start + 0.8:
            continue

        cards.append(
            CalloutCard(
                index=len(cards),
                start=card_start,
                end=card_end,
                kicker="KEY STAT" if is_stat else "HIGHLIGHT",
                headline=headline[:28],
                kind="stat" if is_stat else "emphasis",
            )
        )
        last_card_time = card_start + min_gap
        if len(cards) >= 8:
            break

    return cards


def write_srt(groups: list[CaptionGroup], srt_path: Path) -> None:
    """Export standard SRT sidecar alongside the rendered MP4."""
    def fmt_ts(sec: float) -> str:
        ms_total = max(0, int(round(sec * 1000)))
        hrs, rem = divmod(ms_total, 3600_000)
        mins, rem = divmod(rem, 60_000)
        secs, ms = divmod(rem, 1000)
        return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"

    lines: list[str] = []
    for i, g in enumerate(groups, start=1):
        text = " ".join(w.text for w in g.words).strip()
        if not text:
            continue
        lines.append(f"{i}\n{fmt_ts(g.start)} --> {fmt_ts(g.end)}\n{text}\n")
    srt_path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Step 5: HyperFrames HTML/CSS/GSAP Composition Generator
# ---------------------------------------------------------------------------
def _safe_json_for_script(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False).replace("</", "<\\/")


def _try_cache_gsap(assets_dir: Path) -> str:
    """Cache GSAP locally in assets/ when online so headless Chromium has zero CDN flake."""
    local_gsap = assets_dir / "gsap.min.js"
    if local_gsap.is_file() and local_gsap.stat().st_size > 10_000:
        return "assets/gsap.min.js"
    try:
        req = urllib.request.Request(GSAP_CDN_URL, headers={"User-Agent": "ai-video-editor/1.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = resp.read()
        if len(data) > 10_000:
            local_gsap.write_bytes(data)
            return "assets/gsap.min.js"
    except Exception as exc:
        log.debug("Could not cache GSAP locally (%s); falling back to CDN.", exc)
    return GSAP_CDN_URL


def build_hyperframes_project(
    project_dir: Path,
    source_info: MediaInfo,
    words: list[WordToken],
    cut_seams: list[float],
    style: StyleProfile,
    raw_stem: str,
    target_fps: int = 30,
) -> tuple[list[CaptionGroup], list[CalloutCard]]:
    """
    Generate a valid HyperFrames composition project:
        index.html
        assets/transcript.json
        compositions/motion_graphics.html
        compositions/captions.html
    """
    comp_dir = project_dir / "compositions"
    assets_dir = project_dir / "assets"
    comp_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    duration = round(max(0.5, source_info.duration), 3)
    width, height = source_info.width, source_info.height
    is_portrait = height > width

    # Save transcript JSON inside assets/
    transcript_payload = [asdict(w) for w in words]
    (assets_dir / "transcript.json").write_text(
        json.dumps(transcript_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    gsap_src = _try_cache_gsap(assets_dir)
    caption_groups = build_caption_groups(words, style.words_per_caption_group, duration)
    hook_title = derive_hook_title(words, raw_stem)
    callouts = extract_callout_cards(words, duration, style.card_density_sec)

    # Composition-level editable variables (HyperFrames Studio + render --variables compatible)
    comp_vars = [
        {"id": "color-ground", "type": "color", "label": "Background", "default": style.color_ground},
        {"id": "color-ink", "type": "color", "label": "Text", "default": style.color_ink},
        {"id": "color-accent", "type": "color", "label": "Accent", "default": style.color_accent},
        {"id": "color-accent-2", "type": "color", "label": "Secondary Accent", "default": style.color_accent_secondary},
        {"id": "font-display", "type": "string", "label": "Display Font", "default": style.font_display},
        {"id": "font-body", "type": "string", "label": "Body Font", "default": style.font_body},
    ]
    comp_vars_attr = html.escape(json.dumps(comp_vars), quote=True)

    video_audio_attr = 'data-has-audio="true"' if source_info.has_audio else "muted"

    # Compute punch-in timestamps modeled on reference pacing & cut seams
    # Keep at least 2.6s between punch-ins so GSAP scale tweens never overlap
    raw_candidates = [round(seam, 3) for seam in cut_seams if 0.4 <= seam <= duration - 1.2]
    if not raw_candidates and duration >= 5.0:
        t = style.punch_in_every_sec
        while t < duration - 2.0:
            raw_candidates.append(round(t, 3))
            t += style.punch_in_every_sec

    punch_times: list[float] = []
    for t in sorted(raw_candidates):
        if not punch_times or (t - punch_times[-1]) >= 2.6:
            punch_times.append(t)

    # --- 1. Build root index.html ---
    index_html = f"""<!doctype html>
<html lang="en" data-composition-variables='{comp_vars_attr}'>
<head>
  <meta charset="UTF-8" />
  <title>{html.escape(raw_stem)}</title>
  <script src="{html.escape(gsap_src, quote=True)}"></script>
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    html, body {{
      width: {width}px;
      height: {height}px;
      overflow: hidden;
      background: var(--color-ground, {style.color_ground});
      font-family: "{style.font_body}", "Inter", sans-serif;
    }}
    #root {{
      position: relative;
      width: {width}px;
      height: {height}px;
      overflow: hidden;
      background: var(--color-ground, {style.color_ground});
    }}
    #video-stage {{
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      transform-origin: 50% 42%;
      z-index: 1;
    }}
    #main-video {{
      position: absolute;
      left: 0;
      top: 0;
      width: {width}px;
      height: {height}px;
      object-fit: contain;
    }}
    #edge-vignette {{
      position: absolute;
      inset: 0;
      pointer-events: none;
      z-index: 2;
      background: radial-gradient(ellipse at 50% 45%, rgba(0,0,0,0) 56%, rgba(0,0,0,0.34) 100%);
    }}
    .scene-host {{
      position: absolute;
      inset: 0;
      width: {width}px;
      height: {height}px;
      pointer-events: none;
    }}
  </style>
</head>
<body>
  <div
    id="root"
    data-composition-id="main"
    data-start="0"
    data-duration="{duration:.3f}"
    data-width="{width}"
    data-height="{height}"
    data-fps="{target_fps}"
  >
    <div id="video-stage" data-layout-ignore>
      <video
        id="main-video"
        class="clip"
        src="assets/source.mp4"
        data-start="0"
        data-duration="{duration:.3f}"
        data-track-index="0"
        playsinline
        {video_audio_attr}
      ></video>
    </div>

    <div id="edge-vignette" data-layout-ignore></div>

    <div
      id="graphics"
      class="scene-host"
      style="z-index: 3;"
      data-composition-id="graphics"
      data-composition-src="compositions/motion_graphics.html"
      data-start="0"
      data-duration="{duration:.3f}"
      data-track-index="1"
      data-track-kind="graphics"
      data-width="{width}"
      data-height="{height}"
    ></div>

    <div
      id="captions"
      class="scene-host"
      style="z-index: 4;"
      data-composition-id="captions"
      data-composition-src="compositions/captions.html"
      data-start="0"
      data-duration="{duration:.3f}"
      data-track-index="2"
      data-track-kind="captions"
      data-width="{width}"
      data-height="{height}"
    ></div>
  </div>

  <script>
    (function () {{
      const tl = gsap.timeline({{ paused: true }});
      const punchTimes = {_safe_json_for_script(punch_times)};
      const punchScale = {style.punch_in_scale:.3f};
      const totalDur = {duration:.3f};

      // Subtle dynamic punch-ins synced to jump-cut seams & reference cadence
      tl.set("#video-stage", {{ scale: 1 }}, 0);
      let zoomed = false;
      punchTimes.forEach((t) => {{
        const target = zoomed ? 1.0 : punchScale;
        const holdEnd = Math.min(totalDur - 0.1, t + 1.8);
        tl.fromTo(
          "#video-stage",
          {{ scale: zoomed ? punchScale : 1.0 }},
          {{ scale: target, duration: 0.28, ease: "expo.out" }},
          t
        );
        if (!zoomed && holdEnd > t + 0.5) {{
          tl.to("#video-stage", {{ scale: 1.0, duration: 0.45, ease: "power2.inOut" }}, holdEnd);
          zoomed = false;
        }} else {{
          zoomed = !zoomed;
        }}
      }});

      window.__timelines = window.__timelines || {{}};
      window.__timelines["main"] = tl;
    }})();
  </script>
</body>
</html>
"""
    (project_dir / "index.html").write_text(index_html, encoding="utf-8")

    # --- 2. Build compositions/motion_graphics.html ---
    hook_dur = min(2.8, max(1.2, duration * 0.4))
    outro_dur = 2.4
    show_outro = duration >= 8.0
    outro_start = round(max(0.0, duration - outro_dur - 0.05), 3)

    if is_portrait:
        safe_top = 304
        safe_left = 120
        safe_right = 192
        hook_font = 52
        callout_font = 38
        kicker_font = 22
        callout_top = 470
        progress_h = 8
    else:
        safe_top = 56
        safe_left = 96
        safe_right = 96
        hook_font = 56
        callout_font = 36
        kicker_font = 18
        callout_top = 96
        progress_h = 6

    callout_markup: list[str] = []
    callout_tweens: list[str] = []
    for c in callouts:
        c_dur = round(c.end - c.start, 3)
        callout_markup.append(
            f'      <div id="gfx-card-{c.index}" class="clip gfx-card-host" '
            f'data-start="{c.start:.3f}" data-duration="{c_dur:.3f}" data-track-index="1" data-layout-allow-overlap>\n'
            f'        <div id="gfx-card-inner-{c.index}" class="gfx-card-inner gfx-card--{c.kind}">\n'
            f'          <div class="gfx-card-accent"></div>\n'
            f'          <div class="gfx-card-text">\n'
            f'            <span class="gfx-card-kicker">{html.escape(c.kicker)}</span>\n'
            f'            <span class="gfx-card-headline">{html.escape(c.headline)}</span>\n'
            f'          </div>\n'
            f'        </div>\n'
            f'      </div>'
        )
        exit_t = round(max(c.start + 0.35, c.end - 0.25), 3)
        callout_tweens.append(
            f'      tl.fromTo("#gfx-card-inner-{c.index}", '
            f'{{ opacity: 0, x: -34, scale: 0.96 }}, '
            f'{{ opacity: 1, x: 0, scale: 1, duration: 0.36, ease: "{style.caption_ease}" }}, {c.start:.3f});\n'
            f'      tl.to("#gfx-card-inner-{c.index}", '
            f'{{ opacity: 0, x: 18, duration: 0.22, ease: "power3.in" }}, {exit_t:.3f});\n'
            f'      tl.set("#gfx-card-inner-{c.index}", {{ opacity: 0, visibility: "hidden" }}, {c.end:.3f});'
        )

    # Cut seam transition flashes (subtle accent pulse on fast/medium pacing)
    flash_markup: list[str] = []
    flash_tweens: list[str] = []
    if style.pacing_profile in {"fast", "medium"}:
        for s_idx, seam in enumerate(cut_seams[:20]):
            if seam < 0.25 or seam > duration - 0.25:
                continue
            f_start = round(max(0.0, seam - 0.05), 3)
            f_dur = 0.16
            peak_opacity = 0.22 if style.pacing_profile == "fast" else 0.12
            flash_markup.append(
                f'      <div id="gfx-seam-{s_idx}" class="clip gfx-seam-host" '
                f'data-start="{f_start:.3f}" data-duration="{f_dur:.3f}" data-track-index="2" data-layout-ignore>\n'
                f'        <div id="gfx-seam-inner-{s_idx}" class="gfx-seam-inner"></div>\n'
                f'      </div>'
            )
            flash_tweens.append(
                f'      tl.fromTo("#gfx-seam-inner-{s_idx}", '
                f'{{ opacity: 0 }}, {{ opacity: {peak_opacity}, duration: 0.05, ease: "power2.out" }}, {f_start:.3f});\n'
                f'      tl.to("#gfx-seam-inner-{s_idx}", '
                f'{{ opacity: 0, duration: 0.10, ease: "power2.in" }}, {f_start + 0.05:.3f});'
            )

    outro_html = ""
    outro_js = ""
    if show_outro:
        outro_html = f"""      <div id="gfx-outro" class="clip gfx-outro-host" data-start="{outro_start:.3f}" data-duration="{outro_dur:.3f}" data-track-index="1" data-layout-allow-overlap>
        <div id="gfx-outro-inner" class="gfx-outro-inner">
          <span class="gfx-outro-dot"></span>
          <span class="gfx-outro-label">WATCH NEXT</span>
        </div>
      </div>"""
        outro_exit = round(outro_start + outro_dur - 0.28, 3)
        outro_js = f"""
      tl.fromTo("#gfx-outro-inner",
        {{ opacity: 0, y: 20 }},
        {{ opacity: 1, y: 0, duration: 0.35, ease: "expo.out" }}, {outro_start:.3f});
      tl.to("#gfx-outro-inner",
        {{ opacity: 0, y: -8, duration: 0.24, ease: "power3.in" }}, {outro_exit:.3f});"""

    graphics_html = f"""<template id="graphics-template">
  <div id="root" data-composition-id="graphics" data-width="{width}" data-height="{height}">
    <style>
      #root {{
        position: absolute;
        inset: 0;
        background: transparent;
        overflow: hidden;
        pointer-events: none;
        font-family: "{style.font_body}", "Inter", sans-serif;
      }}
      #gfx-progress-track {{
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: {progress_h}px;
        background: rgba(255, 255, 255, 0.16);
      }}
      #gfx-progress-fill {{
        height: 100%;
        width: 100%;
        background: var(--color-accent, {style.color_accent});
        transform-origin: 0% 50%;
      }}
      .gfx-hook-host {{
        position: absolute;
        top: {safe_top}px;
        left: {safe_left}px;
        right: {safe_right}px;
      }}
      .gfx-hook-inner {{
        display: inline-flex;
        flex-direction: column;
        gap: 8px;
        padding: 16px 24px;
        border-radius: 14px;
        background: rgba(15, 16, 22, 0.80);
        border-left: 6px solid var(--color-accent, {style.color_accent});
        max-width: 100%;
      }}
      .gfx-hook-kicker {{
        font-size: {kicker_font}px;
        font-weight: 700;
        letter-spacing: 0.16em;
        text-transform: uppercase;
        color: var(--color-accent, {style.color_accent});
      }}
      .gfx-hook-title {{
        font-family: "{style.font_display}", "Montserrat", sans-serif;
        font-size: {hook_font}px;
        font-weight: 900;
        line-height: 1.06;
        letter-spacing: -0.02em;
        color: var(--color-ink, {style.color_ink});
      }}
      .gfx-card-host {{
        position: absolute;
        top: {callout_top}px;
        left: {safe_left}px;
        right: {safe_right}px;
      }}
      .gfx-card-inner {{
        display: inline-flex;
        align-items: center;
        gap: 16px;
        padding: 14px 22px;
        border-radius: 14px;
        background: rgba(15, 16, 22, 0.82);
        border: 1px solid rgba(255, 255, 255, 0.14);
        max-width: {"720px" if is_portrait else "640px"};
      }}
      .gfx-card-accent {{
        width: 6px;
        height: 46px;
        border-radius: 4px;
        background: var(--color-accent, {style.color_accent});
        flex-shrink: 0;
      }}
      .gfx-card--stat .gfx-card-accent {{
        background: var(--color-accent-2, {style.color_accent_secondary});
      }}
      .gfx-card-text {{
        display: flex;
        flex-direction: column;
        gap: 2px;
      }}
      .gfx-card-kicker {{
        font-size: {kicker_font}px;
        font-weight: 700;
        letter-spacing: 0.14em;
        color: var(--color-accent, {style.color_accent});
      }}
      .gfx-card--stat .gfx-card-kicker {{
        color: var(--color-accent-2, {style.color_accent_secondary});
      }}
      .gfx-card-headline {{
        font-family: "{style.font_display}", "Montserrat", sans-serif;
        font-size: {callout_font}px;
        font-weight: 800;
        line-height: 1.1;
        color: var(--color-ink, {style.color_ink});
      }}
      .gfx-outro-host {{
        position: absolute;
        top: {safe_top}px;
        left: {safe_left}px;
        right: {safe_right}px;
      }}
      .gfx-outro-inner {{
        display: inline-flex;
        align-items: center;
        gap: 12px;
        padding: 12px 22px;
        border-radius: 999px;
        background: rgba(15, 16, 22, 0.84);
        border: 2px solid var(--color-accent, {style.color_accent});
      }}
      .gfx-outro-dot {{
        width: 12px;
        height: 12px;
        border-radius: 50%;
        background: var(--color-accent, {style.color_accent});
      }}
      .gfx-outro-label {{
        font-family: "{style.font_display}", "Montserrat", sans-serif;
        font-size: {kicker_font + 6}px;
        font-weight: 800;
        letter-spacing: 0.12em;
        color: var(--color-ink, {style.color_ink});
      }}
      .gfx-seam-host {{
        position: absolute;
        inset: 0;
      }}
      .gfx-seam-inner {{
        position: absolute;
        inset: 0;
        background: #000000;
        opacity: 0;
      }}
    </style>

    <div id="gfx-progress-track" data-layout-ignore>
      <div id="gfx-progress-fill"></div>
    </div>

    <div id="gfx-hook" class="clip gfx-hook-host" data-start="0.000" data-duration="{hook_dur:.3f}" data-track-index="1" data-layout-allow-overlap>
      <div id="gfx-hook-inner" class="gfx-hook-inner">
        <span class="gfx-hook-kicker">{html.escape(style.pacing_profile.upper())} CUT</span>
        <span class="gfx-hook-title">{html.escape(hook_title)}</span>
      </div>
    </div>

{chr(10).join(callout_markup)}
{outro_html}
{chr(10).join(flash_markup)}

    <script>
      (function () {{
        const tl = gsap.timeline({{ paused: true }});
        const totalDur = {duration:.3f};
        const hookEnd = {hook_dur:.3f};

        // Top timeline progress bar (linear deterministic tween)
        tl.fromTo(
          "#gfx-progress-fill",
          {{ scaleX: 0 }},
          {{ scaleX: 1, duration: totalDur, ease: "none" }},
          0
        );

        // Opening hook badge visible from Frame 0 (thumbnail-ready) then exits cleanly
        tl.fromTo(
          "#gfx-hook-inner",
          {{ opacity: 1, y: 0 }},
          {{ opacity: 1, y: 0, duration: Math.max(0.1, hookEnd - 0.32) }},
          0
        );
        tl.to(
          "#gfx-hook-inner",
          {{ opacity: 0, y: -18, duration: 0.28, ease: "power3.in" }},
          Math.max(0.2, hookEnd - 0.30)
        );
        tl.set("#gfx-hook-inner", {{ opacity: 0, visibility: "hidden" }}, hookEnd);

{chr(10).join(callout_tweens)}
{outro_js}
{chr(10).join(flash_tweens)}

        window.__timelines = window.__timelines || {{}};
        window.__timelines["graphics"] = tl;
      }})();
    </script>
  </div>
</template>
"""
    (comp_dir / "motion_graphics.html").write_text(graphics_html, encoding="utf-8")

    # --- 3. Build compositions/captions.html ---
    if is_portrait:
        # Strict 9:16 safe zone per HyperFrames vertical.md & captions.md:
        # bottom >= 672px (y <= 1248), horizontal margins clear TikTok/Reels/Shorts rail
        cap_bottom = 684
        cap_pad_left = 120
        cap_pad_right = 192
        cap_font_size = 64 if style.pacing_profile == "fast" else (58 if style.pacing_profile == "medium" else 52)
    else:
        cap_bottom = 96
        cap_pad_left = 160
        cap_pad_right = 160
        cap_font_size = 56 if style.pacing_profile == "fast" else (50 if style.pacing_profile == "medium" else 44)

    group_markup: list[str] = []
    group_tweens: list[str] = []

    for g in caption_groups:
        g_dur = round(g.end - g.start, 3)
        spans_html: list[str] = []
        for w in g.words:
            spans_html.append(
                f'<span id="cap-{w.id}" class="cap-word">{html.escape(w.text)}</span>'
            )
            w_start = round(max(g.start, min(g.end - 0.08, w.start)), 3)
            w_end = round(max(w_start + 0.04, min(g.end - 0.04, w.end)), 3)
            pop_dur = round(min(0.07, max(0.02, w_end - w_start)), 3)
            reset_dur = round(min(0.09, max(0.0, g.end - 0.01 - w_end)), 3)
            # Active word highlight pop synced to word-level faster-whisper timestamps
            group_tweens.append(
                f'        tl.fromTo("#cap-{w.id}", '
                f'{{ color: "#FFFFFF", scale: 1.0 }}, '
                f'{{ color: "{style.color_accent}", scale: 1.10, duration: {pop_dur:.3f}, ease: "power2.out" }}, {w_start:.3f});'
            )
            if reset_dur >= 0.02:
                group_tweens.append(
                    f'        tl.to("#cap-{w.id}", '
                    f'{{ color: "#FFFFFF", scale: 1.0, duration: {reset_dur:.3f}, ease: "power2.in" }}, {w_end:.3f});'
                )

        group_markup.append(
            f'    <div id="cap-group-{g.index}" class="clip cap-group-host" '
            f'data-start="{g.start:.3f}" data-duration="{g_dur:.3f}" data-track-index="0">\n'
            f'      <div id="cap-inner-{g.index}" class="cap-group-inner">\n'
            f'        <div class="cap-pill">{" ".join(spans_html)}</div>\n'
            f'      </div>\n'
            f'    </div>'
        )
        exit_t = round(max(g.start + 0.08, g.end - 0.12), 3)
        group_tweens.append(
            f'        tl.fromTo("#cap-inner-{g.index}", '
            f'{{ opacity: 0, y: 14, scale: 0.95 }}, '
            f'{{ opacity: 1, y: 0, scale: 1.0, duration: 0.14, ease: "{style.caption_ease}" }}, {g.start:.3f});\n'
            f'        tl.to("#cap-inner-{g.index}", '
            f'{{ opacity: 0, duration: 0.10, ease: "power2.in" }}, {exit_t:.3f});\n'
            f'        tl.set("#cap-inner-{g.index}", {{ opacity: 0, visibility: "hidden" }}, {g.end:.3f});'
        )

    captions_html = f"""<template id="captions-template">
  <div id="root" data-composition-id="captions" data-width="{width}" data-height="{height}">
    <style>
      #root {{
        position: absolute;
        inset: 0;
        background: transparent;
        overflow: visible;
        pointer-events: none;
      }}
      .cap-group-host {{
        position: absolute;
        left: 0;
        right: 0;
        bottom: {cap_bottom}px;
        padding-left: {cap_pad_left}px;
        padding-right: {cap_pad_right}px;
        text-align: center;
        overflow: visible;
      }}
      .cap-group-inner {{
        display: inline-block;
        max-width: 100%;
        overflow: visible;
      }}
      .cap-pill {{
        display: inline-flex;
        flex-wrap: wrap;
        justify-content: center;
        align-items: baseline;
        gap: 0.24em;
        padding: 12px 24px;
        border-radius: 16px;
        background: {style.color_scrim};
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
      }}
      .cap-word {{
        display: inline-block;
        font-family: "{style.font_display}", "Montserrat", sans-serif;
        font-size: {cap_font_size}px;
        font-weight: 900;
        line-height: 1.12;
        letter-spacing: -0.015em;
        text-transform: {"uppercase" if style.pacing_profile == "fast" else "none"};
        color: var(--color-ink, {style.color_ink});
        text-shadow: 0 3px 10px rgba(0, 0, 0, 0.65);
        transform-origin: 50% 60%;
      }}
    </style>

{chr(10).join(group_markup)}

    <script>
      (function () {{
        const tl = gsap.timeline({{ paused: true }});
{chr(10).join(group_tweens)}
        window.__timelines = window.__timelines || {{}};
        window.__timelines["captions"] = tl;
      }})();
    </script>
  </div>
</template>
"""
    (comp_dir / "captions.html").write_text(captions_html, encoding="utf-8")

    return caption_groups, callouts


# ---------------------------------------------------------------------------
# Step 6: Render via HyperFrames CLI + Finalize via FFmpeg
# ---------------------------------------------------------------------------
def render_with_hyperframes(
    hf_cmd: list[str],
    project_dir: Path,
    raw_render_path: Path,
    fps: int,
    quality: str,
) -> None:
    """Lint and render the HyperFrames HTML composition to an MP4."""
    lint_cmd = [*hf_cmd, "lint", str(project_dir)]
    lint_proc = run_cmd(lint_cmd, check=False, capture=True)
    if lint_proc.returncode != 0:
        log.warning("HyperFrames lint reported issues:\n%s", (lint_proc.stdout + "\n" + lint_proc.stderr).strip())
    else:
        log.info("  HyperFrames lint passed.")

    render_cmd = [
        *hf_cmd,
        "render",
        str(project_dir),
        "--fps", str(fps),
        "--quality", quality,
        "--output", str(raw_render_path),
    ]
    log.info("  Rendering with HyperFrames (%s, %d fps)...", quality, fps)
    proc = run_cmd(render_cmd, check=False, capture=False)
    if proc.returncode != 0 or not raw_render_path.is_file() or raw_render_path.stat().st_size == 0:
        raise RuntimeError(f"HyperFrames render failed (exit {proc.returncode}).")


def finalize_with_ffmpeg(
    input_mp4: Path,
    output_mp4: Path,
    expected_info: MediaInfo,
) -> MediaInfo:
    """
    Finalize the rendered MP4 into EXPORTS/ with universal H.264/yuv420p/AAC
    encoding and +faststart for instant Google Drive / mobile playback.
    """
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    probed = probe_media(input_mp4)
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(input_mp4),
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-pix_fmt", "yuv420p",
    ]
    if probed.has_audio:
        cmd += ["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2"]
    else:
        cmd += ["-an"]
    cmd += ["-movflags", "+faststart", str(output_mp4)]
    run_cmd(cmd, check=True)

    final_info = probe_media(output_mp4)
    if final_info.width != expected_info.width or final_info.height != expected_info.height:
        log.warning(
            "Output dimensions (%dx%d) differ from expected (%dx%d).",
            final_info.width, final_info.height, expected_info.width, expected_info.height,
        )
    if abs(final_info.duration - expected_info.duration) > 1.0:
        log.warning(
            "Output duration (%.2fs) differs from expected (%.2fs).",
            final_info.duration, expected_info.duration,
        )
    return final_info


# ---------------------------------------------------------------------------
# End-to-End Orchestrator
# ---------------------------------------------------------------------------
def process_raw_video(
    raw_video: Path,
    style: StyleProfile,
    whisper_model: Any | None,
    hf_cmd: list[str],
    *,
    fps: int = 30,
    quality: str = "looks",
    enable_jump_cuts: bool = True,
    force: bool = False,
) -> Path | None:
    """Process one video from RAW/ and save the finished MP4 to EXPORTS/."""
    stem = raw_video.stem
    export_mp4 = EXPORTS_DIR / f"{stem}_edited.mp4"
    export_srt = EXPORTS_DIR / f"{stem}_edited.srt"

    if export_mp4.exists() and not force and export_mp4.stat().st_mtime >= raw_video.stat().st_mtime:
        log.info("Skipping %s (already exported as %s; set FORCE_REBUILD=1 to re-render).", raw_video.name, export_mp4.name)
        return export_mp4

    log.info("=" * 72)
    log.info("Processing RAW video: %s", raw_video.name)
    raw_info = probe_media(raw_video)
    log.info(
        "  Source: %dx%d | %.2fs | %.2f fps | audio=%s",
        raw_info.width, raw_info.height, raw_info.duration, raw_info.fps, raw_info.has_audio,
    )

    # Target canvas preserves source orientation (1080x1920 portrait or 1920x1080 landscape)
    if raw_info.is_portrait:
        target_w, target_h = 1080, 1920
    else:
        target_w, target_h = 1920, 1080

    # Transcribe with faster-whisper for word-level timestamps
    words: list[WordToken] = []
    if raw_info.has_audio and whisper_model is not None:
        words = transcribe_video(whisper_model, raw_info)

    # Build jump-cuts modeled after reference pacing
    keep_segments = build_keep_segments(
        words,
        raw_info.duration,
        min_pause_cut_sec=style.min_pause_cut_sec,
        enable_jump_cuts=enable_jump_cuts,
    )
    remapped_words, cut_seams = remap_words_to_segments(words, keep_segments)
    if len(keep_segments) > 1:
        kept_sec = sum(s.duration for s in keep_segments)
        log.info(
            "  Jump-cut plan: %d segments (%.2fs -> %.2fs, trimmed %.2fs)",
            len(keep_segments), raw_info.duration, kept_sec, raw_info.duration - kept_sec,
        )
    else:
        log.info("  Jump-cut plan: continuous clip (no long pauses removed).")

    with tempfile.TemporaryDirectory(prefix="ai_editor_") as tmp:
        project_dir = Path(tmp) / "project"
        assets_dir = project_dir / "assets"
        source_mp4 = assets_dir / "source.mp4"

        log.info("  Preparing keyframe-locked source (%dx%d @ %dfps) with FFmpeg...", target_w, target_h, fps)
        source_info = prepare_edited_source(
            raw_info, keep_segments, source_mp4, target_w, target_h, target_fps=fps
        )

        # Build HyperFrames composition
        caption_groups, callouts = build_hyperframes_project(
            project_dir=project_dir,
            source_info=source_info,
            words=remapped_words,
            cut_seams=cut_seams,
            style=style,
            raw_stem=stem,
            target_fps=fps,
        )
        log.info(
            "  Generated HyperFrames composition (%d caption groups, %d callout cards, %d seam cuts).",
            len(caption_groups), len(callouts), len(cut_seams),
        )

        # Render via HyperFrames CLI
        raw_render = Path(tmp) / "hf_render.mp4"
        render_with_hyperframes(hf_cmd, project_dir, raw_render, fps=fps, quality=quality)

        # Finalize into Google Drive EXPORTS/ using FFmpeg
        log.info("  Finalizing MP4 with FFmpeg -> %s", export_mp4)
        final_info = finalize_with_ffmpeg(raw_render, export_mp4, source_info)

        if caption_groups:
            write_srt(caption_groups, export_srt)
            log.info("  Saved SRT subtitles -> %s", export_srt)

        size_mb = export_mp4.stat().st_size / (1024 * 1024)
        log.info(
            "DONE: %s (%.2f MB | %dx%d | %.2fs)",
            export_mp4.name, size_mb, final_info.width, final_info.height, final_info.duration,
        )
        return export_mp4


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "AI Video Editing Pipeline exclusively connected to Google Drive "
            f"('{DRIVE_ROOT}')."
        )
    )
    parser.add_argument(
        "--whisper-model",
        default=os.environ.get("WHISPER_MODEL", "small"),
        help="Faster-Whisper model size (tiny, base, small, medium, large-v3-turbo). Default: small",
    )
    parser.add_argument(
        "--quality",
        choices=["draft", "looks", "delivery"],
        default=os.environ.get("RENDER_QUALITY", "looks"),
        help="HyperFrames render quality tier. Default: looks",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=int(os.environ.get("RENDER_FPS", "30")),
        help="Target output frame rate. Default: 30",
    )
    parser.add_argument(
        "--no-jump-cuts",
        action="store_true",
        default=os.environ.get("ENABLE_JUMP_CUTS", "1") == "0",
        help="Disable pause-removal jump cuts and keep full raw timeline.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        default=os.environ.get("FORCE_REBUILD", "0") == "1",
        help="Re-render RAW videos even if a newer export already exists in EXPORTS/.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    # 1. Verify Google Drive workspace (exclusive storage) & required CLI tools
    require_drive_directories()
    hf_cmd = verify_prerequisites()

    # 2. Download URLs from links.txt in REFERENCES/ and RAW/ if present
    download_links_if_present(REFERENCES_DIR)
    download_links_if_present(RAW_DIR)

    # 3. Check RAW/ videos
    raw_videos = list_videos(RAW_DIR)
    if not raw_videos:
        log.warning(
            "No video files found in '%s'. Add videos or a links.txt file and re-run.",
            RAW_DIR,
        )
        return 0

    # 4. Analyze REFERENCES/ for pacing, cuts, and visual style
    style = analyze_references(REFERENCES_DIR)
    style_path = EXPORTS_DIR / "style_profile.json"
    style_path.write_text(json.dumps(dataclasses.asdict(style), indent=2), encoding="utf-8")
    log.info("Saved analyzed style profile -> %s", style_path)

    # 5. Load faster-whisper only if at least one RAW video has audio
    needs_whisper = any(probe_media(v).has_audio for v in raw_videos)
    whisper_model = load_whisper_model(args.whisper_model) if needs_whisper else None

    # 6. Process each RAW video into EXPORTS/
    succeeded = 0
    failed = 0
    for video in raw_videos:
        try:
            process_raw_video(
                video,
                style,
                whisper_model,
                hf_cmd,
                fps=max(1, min(60, args.fps)),
                quality=args.quality,
                enable_jump_cuts=not args.no_jump_cuts,
                force=args.force,
            )
            succeeded += 1
        except Exception as exc:
            failed += 1
            log.exception("Failed processing %s: %s", video.name, exc)

    log.info("Pipeline complete: %d succeeded, %d failed. Exports: %s", succeeded, failed, EXPORTS_DIR)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
