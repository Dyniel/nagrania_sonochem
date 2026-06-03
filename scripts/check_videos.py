from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path


VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v", ".mkv", ".avi"}


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def ffprobe_json(path: Path) -> dict:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return json.loads(result.stdout)


def video_stream(info: dict) -> dict | None:
    for stream in info.get("streams", []):
        if stream.get("codec_type") == "video":
            return stream
    return None


def parse_rate(rate: str | None) -> float | None:
    if not rate or rate == "0/0":
        return None
    if "/" in rate:
        num, den = rate.split("/", 1)
        den_f = float(den)
        return float(num) / den_f if den_f else None
    return float(rate)


def inspect_video(path: Path) -> tuple[bool, str]:
    try:
        info = ffprobe_json(path)
    except (subprocess.CalledProcessError, json.JSONDecodeError) as exc:
        return False, f"ffprobe failed: {exc}"

    stream = video_stream(info)
    if stream is None:
        return False, "no video stream"

    codec = stream.get("codec_name", "?")
    pix_fmt = stream.get("pix_fmt", "?")
    width = stream.get("width", "?")
    height = stream.get("height", "?")
    fps = parse_rate(stream.get("avg_frame_rate") or stream.get("r_frame_rate"))
    duration = info.get("format", {}).get("duration") or stream.get("duration") or "?"
    size_mb = path.stat().st_size / 1024 / 1024

    warnings = []
    if path.suffix.lower() == ".mp4" and codec not in {"h264", "hevc", "mpeg4"}:
        warnings.append(f"codec={codec}")
    if pix_fmt not in {"yuv420p", "yuvj420p", "yuv422p", "yuv444p"}:
        warnings.append(f"pix_fmt={pix_fmt}")

    fps_text = f"{fps:.2f}" if fps else "?"
    summary = (
        f"{path}: {codec}, {pix_fmt}, {width}x{height}, "
        f"{fps_text} fps, {duration}s, {size_mb:.1f} MB"
    )
    if warnings:
        summary += " [check " + ", ".join(warnings) + "]"
    return True, summary


def iter_videos(root: Path) -> list[Path]:
    if root.is_file():
        return [root] if root.suffix.lower() in VIDEO_SUFFIXES else []
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in VIDEO_SUFFIXES)


def main() -> int:
    parser = argparse.ArgumentParser(description="Check video files with ffprobe.")
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        default=[repo_root() / "preview" / "compressed_mp4"],
        help="Files or directories to inspect. Defaults to preview/compressed_mp4.",
    )
    args = parser.parse_args()

    if shutil.which("ffprobe") is None:
        print("[ERROR] ffprobe not found. Install ffmpeg first.")
        return 2

    videos: list[Path] = []
    for path in args.paths:
        videos.extend(iter_videos(path))

    if not videos:
        print("[ERROR] No video files found.")
        return 1

    ok = True
    for video in videos:
        passed, summary = inspect_video(video)
        print(("[OK] " if passed else "[FAIL] ") + summary)
        ok = ok and passed

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
