from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

from tqdm import tqdm


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def iter_mp4(input_dir: Path) -> list[Path]:
    return sorted(input_dir.glob("*.mp4"))


def compress_one(src: Path, dst: Path, seconds: float, height: int, fps: int, crf: int) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    vf = f"scale=-2:{height},fps={fps},format=yuv420p"
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-t",
        str(seconds),
        "-i",
        str(src),
        "-vf",
        vf,
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "slow",
        "-crf",
        str(crf),
        "-movflags",
        "+faststart",
        str(dst),
    ]
    subprocess.run(cmd, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Create small MP4 files for GitHub preview.")
    parser.add_argument("--input-dir", type=Path, default=repo_root() / "raw" / "nagrania sonochem")
    parser.add_argument("--output-dir", type=Path, default=repo_root() / "preview" / "compressed_mp4")
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--height", type=int, default=960)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--crf", type=int, default=30)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if shutil.which("ffmpeg") is None:
        print("[ERROR] ffmpeg not found. Install ffmpeg first.")
        return 2

    videos = iter_mp4(args.input_dir)
    if not videos:
        print(f"[ERROR] No .mp4 files found in {args.input_dir}")
        return 1

    for src in tqdm(videos, desc="Compressing previews"):
        dst = args.output_dir / f"{src.stem}_ref_{args.height}p{args.fps}_crf{args.crf}.mp4"
        if dst.exists() and not args.overwrite:
            continue
        compress_one(src, dst, args.seconds, args.height, args.fps, args.crf)

    print(f"[DONE] Preview videos written to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
