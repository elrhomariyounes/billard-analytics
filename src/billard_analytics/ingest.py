"""Media ingest, CFR normalization, audio extraction, and YouTube offset mapping.

Phase 1 (zero paid AI APIs): designed for Google Colab CPU execution with
idempotent caching in Google Drive and clean local `-c copy` fallback commands
if datacenter IPs trigger YouTube rate limits.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import time
from typing import Any

import yaml

DEFAULT_DRIVE_SLICES_DIR = "/content/drive/MyDrive/billard-analytics-cache/slices"

_RATE_LIMIT_PATTERNS = (
    r"sign in to confirm",
    r"not a bot",
    r"http error 429",
    r"http error 403",
    r"403: forbidden",
    r"too many requests",
    r"rate[- ]?limit",
    r"captcha",
    r"--cookies-from-browser",
    r"use --cookies",
    r"login required",
)
_RATE_LIMIT_RE = re.compile("|".join(_RATE_LIMIT_PATTERNS), re.IGNORECASE)
_TIMESTAMP_RE = re.compile(
    r"^(?:(?P<hours>\d+):)?(?P<minutes>\d{1,2}):(?P<seconds>\d{1,2}(?:\.\d+)?)$"
)
_YOUTUBE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_YOUTUBE_URL_ID_RE = re.compile(
    r"(?:v=|youtu\.be/|/shorts/|/live/|/embed/)([A-Za-z0-9_-]{11})"
)


class ColabRateLimitError(RuntimeError):
    """Raised when yt-dlp encounters YouTube bot-check or HTTP 429 rate limits."""

    def __init__(
        self,
        message: str,
        *,
        fallback_command: str,
        drive_target_path: str,
        stderr: str = "",
    ) -> None:
        self.fallback_command = fallback_command
        self.drive_target_path = drive_target_path
        self.stderr = stderr
        instructions = (
            f"{message}\n\n"
            "Colab datacenter IP appears rate-limited or bot-checked by YouTube.\n"
            "Run this lightweight local stream-copy (-c copy, zero re-encode) command once:\n"
            f"  {fallback_command}\n\n"
            "Then upload the downloaded file to Google Drive at:\n"
            f"  {drive_target_path}\n"
            "and re-run ingest_slice(...) with local_raw_path pointing to that file "
            "(or with the file already placed at the expected raw cache path)."
        )
        super().__init__(instructions)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _is_rate_limit_error(stderr: str) -> bool:
    return bool(stderr and _RATE_LIMIT_RE.search(stderr))


def _detect_js_runtime_args() -> list[str]:
    """Use Node.js for yt-dlp if Deno is absent (Colab ships /usr/bin/node)."""
    if shutil.which("deno") is None and shutil.which("node") is not None:
        return ["--js-runtimes", "node"]
    return []


def _normalize_youtube_id(youtube_id_or_url: str) -> str:
    raw = youtube_id_or_url.strip()
    if _YOUTUBE_ID_RE.match(raw):
        return raw
    match = _YOUTUBE_URL_ID_RE.search(raw)
    if match:
        return match.group(1)
    raise ValueError(f"Could not extract a valid YouTube ID from: {youtube_id_or_url!r}")


def _parse_ratio(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(float(value)) else None
    text = str(value).strip()
    if not text or text in {"0/0", "N/A", "none"}:
        return None
    if "/" in text:
        num_s, den_s = text.split("/", 1)
        try:
            num = float(num_s)
            den = float(den_s)
        except ValueError:
            return None
        if den == 0.0:
            return None
        result = num / den
        return result if math.isfinite(result) else None
    try:
        result = float(text)
    except ValueError:
        return None
    return result if math.isfinite(result) else None


def _parse_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _parse_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _build_format_selector(max_height: int = 720, max_fps: int = 30) -> str:
    if max_height <= 0:
        raise ValueError(f"max_height must be positive, got {max_height}")
    if max_fps <= 0:
        raise ValueError(f"max_fps must be positive, got {max_fps}")
    return (
        f"bv*[height<={max_height}][fps<={max_fps}]+ba/"
        f"b[height<={max_height}][fps<={max_fps}]/"
        f"bv*[height<={max_height}]+ba/"
        f"b[height<={max_height}]"
    )


def _format_section_spec(start_sec: float, end_sec: float | None) -> str:
    start_str = format_sec_to_timestamp(start_sec)
    end_str = "inf" if end_sec is None else format_sec_to_timestamp(end_sec)
    return f"*{start_str}-{end_str}"


def _run_subprocess(
    cmd: list[str],
    *,
    timeout_sec: int | None = None,
    cwd: str | Path | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_sec,
        cwd=str(cwd) if cwd is not None else None,
        check=False,
    )


# ---------------------------------------------------------------------------
# 1. Config & timestamp helpers
# ---------------------------------------------------------------------------


def parse_timestamp_to_sec(value: str | int | float | None) -> float | None:
    """Parse `HH:MM:SS`, `MM:SS`, fractional seconds, or numeric values to seconds."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"Boolean is not a valid timestamp: {value!r}")
    if isinstance(value, (int, float)):
        sec = float(value)
        if not math.isfinite(sec) or sec < 0.0:
            raise ValueError(f"Timestamp must be finite and non-negative, got {value!r}")
        return sec

    text = str(value).strip()
    if not text:
        return None

    # Plain numeric string (e.g. "95", "95.25")
    try:
        sec = float(text)
    except ValueError:
        sec = None
    if sec is not None:
        if not math.isfinite(sec) or sec < 0.0:
            raise ValueError(f"Timestamp must be finite and non-negative, got {value!r}")
        return sec

    match = _TIMESTAMP_RE.match(text)
    if not match:
        raise ValueError(f"Invalid timestamp format: {value!r}")

    hours = int(match.group("hours")) if match.group("hours") is not None else 0
    minutes = int(match.group("minutes"))
    seconds = float(match.group("seconds"))
    if hours > 0 and minutes >= 60:
        raise ValueError(f"Minutes must be < 60 in HH:MM:SS timestamp: {value!r}")
    if seconds >= 60.0:
        raise ValueError(f"Seconds must be < 60 in timestamp: {value!r}")

    return hours * 3600.0 + minutes * 60.0 + seconds


def format_sec_to_timestamp(sec: float) -> str:
    """Format seconds as `HH:MM:SS`, or `HH:MM:SS.mmm` when fractional ms are present."""
    value = float(sec)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"Seconds must be finite and non-negative, got {sec!r}")

    total_ms = int(round(value * 1000.0))
    hours, rem_ms = divmod(total_ms, 3_600_000)
    minutes, rem_ms = divmod(rem_ms, 60_000)
    seconds, ms = divmod(rem_ms, 1000)

    if ms == 0:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{ms:03d}"


def load_matches_config(config_path: str | Path) -> dict[str, Any]:
    """Load `config/matches.yaml` and validate its top-level structure."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Matches config file not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)

    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(data).__name__}")

    matches = data.get("matches")
    if matches is None or not isinstance(matches, dict):
        raise ValueError(f"Expected 'matches' mapping keyed by match_id in {path}")

    if "milestone_1_slices" in data and not isinstance(data["milestone_1_slices"], list):
        raise ValueError(f"Expected 'milestone_1_slices' to be a list in {path}")

    return data


def resolve_padded_window(
    start_sec: float | None,
    end_sec: float | None,
    pad_sec: float = 15.0,
    video_duration_sec: float | None = None,
) -> tuple[float, float | None]:
    """Resolve a padded `[start, end]` window clamped to `[0.0, video_duration_sec]`."""
    if pad_sec < 0.0:
        raise ValueError(f"pad_sec must be non-negative, got {pad_sec}")
    if start_sec is not None and start_sec < 0.0:
        raise ValueError(f"start_sec must be non-negative, got {start_sec}")
    if end_sec is not None and end_sec < 0.0:
        raise ValueError(f"end_sec must be non-negative, got {end_sec}")
    if start_sec is not None and end_sec is not None and end_sec < start_sec:
        raise ValueError(
            f"end_sec ({end_sec}) must be >= start_sec ({start_sec})"
        )
    if video_duration_sec is not None and video_duration_sec < 0.0:
        raise ValueError(
            f"video_duration_sec must be non-negative, got {video_duration_sec}"
        )

    padded_start = 0.0 if start_sec is None else max(0.0, float(start_sec) - float(pad_sec))
    if video_duration_sec is not None:
        padded_start = min(padded_start, float(video_duration_sec))

    if end_sec is None:
        padded_end = float(video_duration_sec) if video_duration_sec is not None else None
    else:
        padded_end = float(end_sec) + float(pad_sec)
        if video_duration_sec is not None:
            padded_end = min(padded_end, float(video_duration_sec))

    if padded_end is not None and padded_end < padded_start:
        padded_end = padded_start

    return padded_start, padded_end


# ---------------------------------------------------------------------------
# 2. Exact YouTube offset back-mapping
# ---------------------------------------------------------------------------


def map_local_to_youtube_sec(local_sec: float, source_offset_sec: float) -> float:
    """Map a local normalized-video timestamp back to the original YouTube timeline."""
    return float(source_offset_sec) + float(local_sec)


def build_youtube_timestamp_url(youtube_id: str, youtube_t_sec: float) -> str:
    """Build a public clickable YouTube URL pinned to `youtube_t_sec`."""
    yt_id = _normalize_youtube_id(youtube_id)
    t_int = int(round(max(0.0, float(youtube_t_sec))))
    return f"https://www.youtube.com/watch?v={yt_id}&t={t_int}s"


# ---------------------------------------------------------------------------
# 3. yt-dlp metadata probe & padded section download
# ---------------------------------------------------------------------------


def build_local_fallback_command(
    youtube_id: str,
    padded_start_sec: float,
    padded_end_sec: float | None,
    output_path: str | Path,
    max_height: int = 720,
    max_fps: int = 30,
) -> str:
    """Build a lightweight local zero-re-encode (`-c copy`) download command."""
    yt_id = _normalize_youtube_id(youtube_id)
    url = f"https://www.youtube.com/watch?v={yt_id}"
    fmt = _build_format_selector(max_height=max_height, max_fps=max_fps)
    out = str(output_path)

    parts = [
        "yt-dlp",
        "-f",
        fmt,
        "--merge-output-format",
        "mkv",
    ]
    if padded_start_sec > 0.0 or padded_end_sec is not None:
        parts.extend(["--download-sections", _format_section_spec(padded_start_sec, padded_end_sec)])
    parts.extend(
        [
            "--downloader-args",
            "ffmpeg:-c copy",
            "-o",
            out,
            url,
        ]
    )
    return shlex.join(parts)


def _summarize_best_capped_format(
    formats: list[dict[str, Any]],
    *,
    max_height: int = 720,
    max_fps: int = 30,
) -> tuple[dict[str, Any] | None, bool]:
    video_candidates: list[dict[str, Any]] = []
    has_audio = False

    for fmt in formats:
        vcodec = fmt.get("vcodec")
        acodec = fmt.get("acodec")
        if acodec and acodec != "none":
            has_audio = True
        if not vcodec or vcodec == "none":
            continue
        height = _parse_int(fmt.get("height"))
        fps = _parse_float(fmt.get("fps"))
        if height is not None and height <= max_height and (fps is None or fps <= max_fps):
            video_candidates.append(fmt)

    if not video_candidates:
        return None, has_audio

    def _sort_key(item: dict[str, Any]) -> tuple[int, float, float, int]:
        height = _parse_int(item.get("height")) or 0
        fps = _parse_float(item.get("fps")) or 0.0
        tbr = _parse_float(item.get("tbr")) or 0.0
        has_muxed_audio = 1 if (item.get("acodec") and item.get("acodec") != "none") else 0
        return (height, fps, tbr, has_muxed_audio)

    best = max(video_candidates, key=_sort_key)
    summary = {
        "format_id": best.get("format_id"),
        "ext": best.get("ext"),
        "width": _parse_int(best.get("width")),
        "height": _parse_int(best.get("height")),
        "fps": _parse_float(best.get("fps")),
        "vcodec": best.get("vcodec"),
        "acodec": best.get("acodec"),
        "tbr": _parse_float(best.get("tbr")),
        "protocol": best.get("protocol"),
    }
    return summary, has_audio


def probe_youtube_metadata(
    youtube_id_or_url: str,
    yt_dlp_bin: str = "yt-dlp",
    timeout_sec: int = 60,
) -> dict[str, Any]:
    """Probe YouTube video metadata via `yt-dlp --skip-download -J`."""
    yt_id = _normalize_youtube_id(youtube_id_or_url)
    url = (
        youtube_id_or_url.strip()
        if youtube_id_or_url.strip().startswith(("http://", "https://"))
        else f"https://www.youtube.com/watch?v={yt_id}"
    )

    cmd = [yt_dlp_bin, *_detect_js_runtime_args(), "--skip-download", "-J", url]
    proc = _run_subprocess(cmd, timeout_sec=timeout_sec)

    if proc.returncode != 0:
        if _is_rate_limit_error(proc.stderr):
            fallback_out = f"{yt_id}_raw.mkv"
            fallback_cmd = build_local_fallback_command(
                yt_id,
                padded_start_sec=0.0,
                padded_end_sec=None,
                output_path=fallback_out,
            )
            raise ColabRateLimitError(
                f"yt-dlp metadata probe failed for {yt_id} (exit {proc.returncode}).",
                fallback_command=fallback_cmd,
                drive_target_path=f"{DEFAULT_DRIVE_SLICES_DIR}/{fallback_out}",
                stderr=proc.stderr,
            )
        raise RuntimeError(
            f"yt-dlp metadata probe failed for {yt_id} (exit {proc.returncode}): "
            f"{proc.stderr.strip()}"
        )

    try:
        info = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Failed to parse yt-dlp JSON output for {yt_id}: {exc}") from exc

    formats = info.get("formats") or []
    best_capped, has_audio = _summarize_best_capped_format(formats, max_height=720, max_fps=30)

    return {
        "youtube_id": info.get("id") or yt_id,
        "title": info.get("title"),
        "uploader": info.get("uploader"),
        "duration_sec": _parse_float(info.get("duration")),
        "webpage_url": info.get("webpage_url") or url,
        "is_live": bool(info.get("is_live", False)),
        "was_live": bool(info.get("was_live", False)),
        "availability": info.get("availability"),
        "best_capped_format": best_capped,
        "has_capped_video_format": best_capped is not None,
        "has_audio_format": has_audio,
        "raw_format_count": len(formats),
    }


def download_padded_section(
    youtube_id: str,
    output_path: str | Path,
    start_sec: float | None = None,
    end_sec: float | None = None,
    pad_sec: float = 15.0,
    max_height: int = 720,
    max_fps: int = 30,
    yt_dlp_bin: str = "yt-dlp",
    drive_target_dir: str = DEFAULT_DRIVE_SLICES_DIR,
) -> dict[str, Any]:
    """Download a padded YouTube section capped at `<=max_height` and `<=max_fps`."""
    yt_id = _normalize_youtube_id(youtube_id)
    url = f"https://www.youtube.com/watch?v={yt_id}"
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    padded_start_sec, padded_end_sec = resolve_padded_window(
        start_sec=start_sec,
        end_sec=end_sec,
        pad_sec=pad_sec,
    )
    fmt = _build_format_selector(max_height=max_height, max_fps=max_fps)

    cmd = [
        yt_dlp_bin,
        *_detect_js_runtime_args(),
        "--no-playlist",
        "-f",
        fmt,
        "--merge-output-format",
        out_path.suffix.lstrip(".") or "mkv",
    ]
    bounded = padded_start_sec > 0.0 or padded_end_sec is not None
    if bounded:
        cmd.extend(["--download-sections", _format_section_spec(padded_start_sec, padded_end_sec)])
    cmd.extend(["-o", str(out_path), url])

    t0 = time.monotonic()
    proc = _run_subprocess(cmd)
    elapsed_sec = time.monotonic() - t0

    if proc.returncode != 0:
        if _is_rate_limit_error(proc.stderr):
            fallback_cmd = build_local_fallback_command(
                youtube_id=yt_id,
                padded_start_sec=padded_start_sec,
                padded_end_sec=padded_end_sec,
                output_path=out_path.name,
                max_height=max_height,
                max_fps=max_fps,
            )
            drive_target_path = f"{drive_target_dir.rstrip('/')}/{out_path.name}"
            raise ColabRateLimitError(
                f"yt-dlp download failed for {yt_id} (exit {proc.returncode}).",
                fallback_command=fallback_cmd,
                drive_target_path=drive_target_path,
                stderr=proc.stderr,
            )
        raise RuntimeError(
            f"yt-dlp download failed for {yt_id} (exit {proc.returncode}): "
            f"{proc.stderr.strip()}"
        )

    file_size_bytes = out_path.stat().st_size if out_path.exists() else None
    return {
        "youtube_id": yt_id,
        "youtube_url": url,
        "raw_path": str(out_path),
        "requested_start_sec": start_sec,
        "requested_end_sec": end_sec,
        "pad_sec": float(pad_sec),
        "padded_start_sec": padded_start_sec,
        "padded_end_sec": padded_end_sec,
        "max_height": int(max_height),
        "max_fps": int(max_fps),
        "format_selector": fmt,
        "command": cmd,
        "elapsed_sec": elapsed_sec,
        "file_size_bytes": file_size_bytes,
    }


# ---------------------------------------------------------------------------
# 4. ffprobe inspection & ffmpeg CFR normalization
# ---------------------------------------------------------------------------


def probe_media_stream(
    media_path: str | Path,
    ffprobe_bin: str = "ffprobe",
) -> dict[str, Any]:
    """Inspect video/audio stream metadata and A/V start drift via `ffprobe`."""
    path = Path(media_path)
    if not path.is_file():
        raise FileNotFoundError(f"Media file not found: {path}")

    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-show_entries",
        (
            "stream=index,codec_type,codec_name,width,height,"
            "avg_frame_rate,r_frame_rate,start_time,duration,sample_rate,channels"
        ),
        "-show_entries",
        "format=duration,start_time,size,bit_rate",
        "-of",
        "json",
        str(path),
    ]
    proc = _run_subprocess(cmd)
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffprobe failed for {path} (exit {proc.returncode}): {proc.stderr.strip()}"
        )

    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Failed to parse ffprobe JSON for {path}: {exc}") from exc

    streams = payload.get("streams") or []
    fmt = payload.get("format") or {}

    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    avg_frame_rate = video_stream.get("avg_frame_rate") if video_stream else None
    r_frame_rate = video_stream.get("r_frame_rate") if video_stream else None
    fps = _parse_ratio(avg_frame_rate)
    if fps is None or fps <= 0.0:
        fps = _parse_ratio(r_frame_rate)

    format_duration_sec = _parse_float(fmt.get("duration"))
    video_duration_sec = _parse_float(video_stream.get("duration")) if video_stream else None
    duration_sec = video_duration_sec if video_duration_sec is not None else format_duration_sec

    video_start_time = _parse_float(video_stream.get("start_time")) if video_stream else None
    audio_start_time = _parse_float(audio_stream.get("start_time")) if audio_stream else None
    av_start_drift_sec = (
        abs(video_start_time - audio_start_time)
        if video_start_time is not None and audio_start_time is not None
        else None
    )

    return {
        "path": str(path),
        "has_video": video_stream is not None,
        "has_audio": audio_stream is not None,
        "video_codec": video_stream.get("codec_name") if video_stream else None,
        "audio_codec": audio_stream.get("codec_name") if audio_stream else None,
        "width": _parse_int(video_stream.get("width")) if video_stream else None,
        "height": _parse_int(video_stream.get("height")) if video_stream else None,
        "fps": fps,
        "avg_frame_rate": avg_frame_rate,
        "r_frame_rate": r_frame_rate,
        "duration_sec": duration_sec,
        "format_duration_sec": format_duration_sec,
        "format_start_time": _parse_float(fmt.get("start_time")),
        "video_start_time": video_start_time,
        "audio_start_time": audio_start_time,
        "av_start_drift_sec": av_start_drift_sec,
        "audio_sample_rate": _parse_int(audio_stream.get("sample_rate")) if audio_stream else None,
        "audio_channels": _parse_int(audio_stream.get("channels")) if audio_stream else None,
        "file_size_bytes": _parse_int(fmt.get("size")),
    }


def normalize_to_cfr(
    input_path: str | Path,
    output_path: str | Path,
    target_fps: float = 25.0,
    trim_start_offset_sec: float = 0.0,
    trim_duration_sec: float | None = None,
    source_window_start_sec: float = 0.0,
    target_resolution: tuple[int, int] | None = None,
    crf: int = 20,
    preset: str = "veryfast",
    ffmpeg_bin: str = "ffmpeg",
    ffprobe_bin: str = "ffprobe",
) -> dict[str, Any]:
    """Normalize a raw slice to constant frame rate (H.264 `yuv420p` + AAC + faststart)."""
    if target_fps <= 0.0:
        raise ValueError(f"target_fps must be positive, got {target_fps}")
    if trim_start_offset_sec < 0.0:
        raise ValueError(
            f"trim_start_offset_sec must be non-negative, got {trim_start_offset_sec}"
        )
    if trim_duration_sec is not None and trim_duration_sec <= 0.0:
        raise ValueError(f"trim_duration_sec must be positive, got {trim_duration_sec}")

    scale_args: list[str] = []
    if target_resolution is not None:
        if len(target_resolution) != 2:
            raise ValueError(
                f"target_resolution must be a (width, height) tuple, got {target_resolution!r}"
            )
        w, h = target_resolution
        if (
            isinstance(w, bool)
            or isinstance(h, bool)
            or not isinstance(w, int)
            or not isinstance(h, int)
            or w <= 0
            or h <= 0
            or w % 2 != 0
            or h % 2 != 0
        ):
            raise ValueError(
                f"target_resolution dimensions must be positive even integers for yuv420p, got {target_resolution!r}"
            )
        scale_args = ["-vf", f"scale={w}:{h}"]

    in_path = Path(input_path)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    input_probe = probe_media_stream(in_path, ffprobe_bin=ffprobe_bin)
    container_video_start_time = float(input_probe.get("video_start_time") or 0.0)

    cmd = [ffmpeg_bin, "-y"]
    if trim_start_offset_sec > 0.0:
        cmd.extend(["-ss", f"{float(trim_start_offset_sec):.6f}"])
    cmd.extend(["-i", str(in_path)])
    if trim_duration_sec is not None:
        cmd.extend(["-t", f"{float(trim_duration_sec):.6f}"])

    cmd.extend(scale_args)
    cmd.extend(
        [
            "-fps_mode",
            "cfr",
            "-r",
            f"{float(target_fps):g}",
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-crf",
            str(int(crf)),
            "-pix_fmt",
            "yuv420p",
        ]
    )
    if input_probe.get("has_audio"):
        cmd.extend(["-c:a", "aac", "-b:a", "128k"])
    else:
        cmd.append("-an")
    cmd.extend(["-movflags", "+faststart", str(out_path)])

    proc = _run_subprocess(cmd)
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffmpeg CFR normalization failed for {in_path} (exit {proc.returncode}): "
            f"{proc.stderr.strip()}"
        )

    output_probe = probe_media_stream(out_path, ffprobe_bin=ffprobe_bin)
    source_offset_sec = (
        float(source_window_start_sec)
        + container_video_start_time
        + float(trim_start_offset_sec)
    )

    return {
        "input_path": str(in_path),
        "output_path": str(out_path),
        "target_fps": float(target_fps),
        "source_window_start_sec": float(source_window_start_sec),
        "container_video_start_time": container_video_start_time,
        "trim_start_offset_sec": float(trim_start_offset_sec),
        "trim_duration_sec": float(trim_duration_sec) if trim_duration_sec is not None else None,
        "source_offset_sec": source_offset_sec,
        "av_start_drift_sec": output_probe.get("av_start_drift_sec"),
        "input_probe": input_probe,
        "output_probe": output_probe,
        "command": cmd,
    }


# ---------------------------------------------------------------------------
# 5. 16 kHz mono WAV extraction
# ---------------------------------------------------------------------------


def extract_audio_wav_16k_mono(
    input_path: str | Path,
    output_wav_path: str | Path,
    ffmpeg_bin: str = "ffmpeg",
) -> Path:
    """Extract a 16 kHz mono PCM WAV track for impulsive strike-onset analysis."""
    in_path = Path(input_path)
    if not in_path.is_file():
        raise FileNotFoundError(f"Input media file not found: {in_path}")

    out_path = Path(output_wav_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(in_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(out_path),
    ]
    proc = _run_subprocess(cmd)
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffmpeg audio extraction failed for {in_path} (exit {proc.returncode}): "
            f"{proc.stderr.strip()}"
        )
    return out_path


# ---------------------------------------------------------------------------
# 6. SliceManifest, git provenance & high-level idempotent ingest orchestrator
# ---------------------------------------------------------------------------


@dataclass
class SliceManifest:
    """Provenance and timing manifest for a cached CFR slice and its WAV track."""

    slice_id: str
    match_id: str
    youtube_id: str
    youtube_url: str
    requested_start_sec: float | None
    requested_end_sec: float | None
    pad_sec: float
    padded_start_sec: float
    padded_end_sec: float | None
    container_video_start_time: float
    trim_start_offset_sec: float
    trim_duration_sec: float | None
    source_offset_sec: float
    target_fps: float
    max_height: int
    max_fps: int
    raw_path: str | None
    cfr_path: str
    audio_wav_path: str
    manifest_path: str
    width: int | None
    height: int | None
    fps: float | None
    duration_sec: float | None
    av_start_drift_sec: float | None
    audio_sample_rate: int | None
    audio_channels: int | None
    git_commit_sha: str | None
    created_at_utc: str
    youtube_start_url: str
    youtube_end_url: str | None
    source_mode: str = "yt_dlp"
    notes: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SliceManifest:
        return cls(**data)

    def map_local_sec(self, local_sec: float) -> float:
        return map_local_to_youtube_sec(local_sec, self.source_offset_sec)

    def youtube_url_at(self, local_sec: float) -> str:
        return build_youtube_timestamp_url(self.youtube_id, self.map_local_sec(local_sec))


def get_git_commit_sha(repo_dir: str | Path | None = None) -> str | None:
    """Return the current Git HEAD commit SHA, or `None` if unavailable."""
    try:
        proc = _run_subprocess(
            ["git", "rev-parse", "HEAD"],
            timeout_sec=10,
            cwd=repo_dir,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    sha = proc.stdout.strip()
    return sha or None


def save_slice_manifest(manifest: SliceManifest, manifest_path: str | Path) -> Path:
    """Persist a `SliceManifest` as formatted UTF-8 JSON."""
    path = Path(manifest_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(manifest.to_dict(), fh, indent=2, sort_keys=False)
        fh.write("\n")
    return path


def load_slice_manifest(manifest_path: str | Path) -> SliceManifest:
    """Load a `SliceManifest` from a JSON file."""
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"Slice manifest not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in slice manifest {path}")
    return SliceManifest.from_dict(data)


def ingest_slice(
    *,
    match_id: str,
    youtube_id: str,
    output_dir: str | Path,
    slice_id: str | None = None,
    start_sec: float | int | str | None = None,
    end_sec: float | int | str | None = None,
    pad_sec: float = 15.0,
    target_fps: float = 25.0,
    target_resolution: tuple[int, int] | None = None,
    max_height: int = 720,
    max_fps: int = 30,
    crf: int = 20,
    preset: str = "veryfast",
    overwrite: bool = False,
    local_raw_path: str | Path | None = None,
    repo_dir: str | Path | None = None,
    yt_dlp_bin: str = "yt-dlp",
    ffmpeg_bin: str = "ffmpeg",
    ffprobe_bin: str = "ffprobe",
    drive_target_dir: str = DEFAULT_DRIVE_SLICES_DIR,
    notes: dict[str, Any] | None = None,
) -> SliceManifest:
    """Idempotently download/cache, CFR-normalize, extract WAV, and save a `SliceManifest`."""
    yt_id = _normalize_youtube_id(youtube_id)
    effective_slice_id = slice_id or match_id
    req_start = parse_timestamp_to_sec(start_sec)
    req_end = parse_timestamp_to_sec(end_sec)
    padded_start, padded_end = resolve_padded_window(req_start, req_end, pad_sec=pad_sec)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_path = Path(local_raw_path) if local_raw_path is not None else out_dir / f"{effective_slice_id}_raw.mkv"
    cfr_path = out_dir / f"{effective_slice_id}_cfr_{float(target_fps):g}fps.mp4"
    wav_path = out_dir / f"{effective_slice_id}_16k_mono.wav"
    manifest_path = out_dir / f"{effective_slice_id}_manifest.json"

    # Idempotent cache hit: skip re-download and re-encoding when outputs already exist.
    if not overwrite and cfr_path.is_file() and wav_path.is_file():
        if manifest_path.is_file():
            return load_slice_manifest(manifest_path)

        cfr_probe = probe_media_stream(cfr_path, ffprobe_bin=ffprobe_bin)
        trim_start_offset = 0.0 if req_start is None else max(0.0, req_start - padded_start)
        trim_duration = (
            (req_end - req_start) if (req_start is not None and req_end is not None) else None
        )
        source_offset_sec = padded_start + trim_start_offset
        yt_end_sec = (
            source_offset_sec + cfr_probe["duration_sec"]
            if cfr_probe.get("duration_sec") is not None
            else req_end
        )
        manifest = SliceManifest(
            slice_id=effective_slice_id,
            match_id=match_id,
            youtube_id=yt_id,
            youtube_url=f"https://www.youtube.com/watch?v={yt_id}",
            requested_start_sec=req_start,
            requested_end_sec=req_end,
            pad_sec=float(pad_sec),
            padded_start_sec=padded_start,
            padded_end_sec=padded_end,
            container_video_start_time=0.0,
            trim_start_offset_sec=trim_start_offset,
            trim_duration_sec=trim_duration,
            source_offset_sec=source_offset_sec,
            target_fps=float(target_fps),
            max_height=int(max_height),
            max_fps=int(max_fps),
            raw_path=str(raw_path) if raw_path.exists() else None,
            cfr_path=str(cfr_path),
            audio_wav_path=str(wav_path),
            manifest_path=str(manifest_path),
            width=cfr_probe.get("width"),
            height=cfr_probe.get("height"),
            fps=cfr_probe.get("fps"),
            duration_sec=cfr_probe.get("duration_sec"),
            av_start_drift_sec=cfr_probe.get("av_start_drift_sec"),
            audio_sample_rate=cfr_probe.get("audio_sample_rate"),
            audio_channels=cfr_probe.get("audio_channels"),
            git_commit_sha=get_git_commit_sha(repo_dir=repo_dir),
            created_at_utc=_utc_now_iso(),
            youtube_start_url=build_youtube_timestamp_url(yt_id, source_offset_sec),
            youtube_end_url=build_youtube_timestamp_url(yt_id, yt_end_sec) if yt_end_sec is not None else None,
            source_mode="cached_cfr",
            notes=dict(notes or {}),
        )
        save_slice_manifest(manifest, manifest_path)
        return manifest

    # Acquire raw padded section (either pre-supplied local fallback or live yt-dlp download).
    if local_raw_path is not None:
        if not raw_path.is_file():
            raise FileNotFoundError(f"Supplied local_raw_path does not exist: {raw_path}")
        source_mode = "local_cached_raw"
    elif raw_path.is_file() and not overwrite:
        source_mode = "local_cached_raw"
    else:
        download_padded_section(
            youtube_id=yt_id,
            output_path=raw_path,
            start_sec=req_start,
            end_sec=req_end,
            pad_sec=pad_sec,
            max_height=max_height,
            max_fps=max_fps,
            yt_dlp_bin=yt_dlp_bin,
            drive_target_dir=drive_target_dir,
        )
        source_mode = "yt_dlp"

    trim_start_offset_sec = 0.0 if req_start is None else max(0.0, req_start - padded_start)
    trim_duration_sec = (
        (req_end - req_start) if (req_start is not None and req_end is not None) else None
    )

    cfr_info = normalize_to_cfr(
        input_path=raw_path,
        output_path=cfr_path,
        target_fps=target_fps,
        trim_start_offset_sec=trim_start_offset_sec,
        trim_duration_sec=trim_duration_sec,
        source_window_start_sec=padded_start,
        target_resolution=target_resolution,
        crf=crf,
        preset=preset,
        ffmpeg_bin=ffmpeg_bin,
        ffprobe_bin=ffprobe_bin,
    )

    extract_audio_wav_16k_mono(
        input_path=cfr_path,
        output_wav_path=wav_path,
        ffmpeg_bin=ffmpeg_bin,
    )

    out_probe = cfr_info["output_probe"]
    source_offset_sec = float(cfr_info["source_offset_sec"])
    duration_sec = out_probe.get("duration_sec")
    yt_end_sec = (
        source_offset_sec + duration_sec
        if duration_sec is not None
        else req_end
    )

    manifest = SliceManifest(
        slice_id=effective_slice_id,
        match_id=match_id,
        youtube_id=yt_id,
        youtube_url=f"https://www.youtube.com/watch?v={yt_id}",
        requested_start_sec=req_start,
        requested_end_sec=req_end,
        pad_sec=float(pad_sec),
        padded_start_sec=padded_start,
        padded_end_sec=padded_end,
        container_video_start_time=float(cfr_info["container_video_start_time"]),
        trim_start_offset_sec=float(cfr_info["trim_start_offset_sec"]),
        trim_duration_sec=cfr_info["trim_duration_sec"],
        source_offset_sec=source_offset_sec,
        target_fps=float(target_fps),
        max_height=int(max_height),
        max_fps=int(max_fps),
        raw_path=str(raw_path),
        cfr_path=str(cfr_path),
        audio_wav_path=str(wav_path),
        manifest_path=str(manifest_path),
        width=out_probe.get("width"),
        height=out_probe.get("height"),
        fps=out_probe.get("fps"),
        duration_sec=duration_sec,
        av_start_drift_sec=out_probe.get("av_start_drift_sec"),
        audio_sample_rate=out_probe.get("audio_sample_rate"),
        audio_channels=out_probe.get("audio_channels"),
        git_commit_sha=get_git_commit_sha(repo_dir=repo_dir),
        created_at_utc=_utc_now_iso(),
        youtube_start_url=build_youtube_timestamp_url(yt_id, source_offset_sec),
        youtube_end_url=build_youtube_timestamp_url(yt_id, yt_end_sec) if yt_end_sec is not None else None,
        source_mode=source_mode,
        notes=dict(notes or {}),
    )
    save_slice_manifest(manifest, manifest_path)
    return manifest
