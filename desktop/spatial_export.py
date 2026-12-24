"""Export a calibrated scene review as a normal-speed MP4 with embedded speech."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import wave

import cv2
from PIL import Image, ImageDraw, ImageFont, ImageOps

from prototype.spatial_preview import render
from .spatial_review import direction


VIDEO_SIZE = (896, 672)
VIDEO_ORIGIN = (40, 126)


def font(size, *, bold=False):
    name = "segoeuib.ttf" if bold else "segoeui.ttf"
    windows_font = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / name
    if windows_font.is_file():
        return ImageFont.truetype(str(windows_font), size)
    return ImageFont.load_default(size=size)


def draw_panel(run, facts, output, preview):
    render(run, preview, facts["clip_seconds"])
    canvas = Image.new("RGB", (1600, 900), "#101820")
    draw = ImageDraw.Draw(canvas)
    draw.text((40, 24), "Drishti", font=font(42, bold=True), fill="#f0f5fa")
    draw.text((40, 80), "Recorded camera video", font=font(24), fill="#afc5d6")
    draw.text((968, 57), f"Measured scene at {facts['clip_seconds']:g} s",
              font=font(26, bold=True), fill="#f0f5fa")
    with Image.open(preview) as image:
        chart = ImageOps.contain(image.convert("RGB"), (592, 330), Image.Resampling.LANCZOS)
        canvas.paste(chart, (968, 126))
    draw.text((968, 425), "Object ranges from the camera", font=font(22, bold=True), fill="#afc5d6")
    measured = sorted((item for item in facts["objects"] if item["camera_range_m"] is not None),
                      key=lambda item: item["camera_range_m"])
    by_label = {}
    for item in measured:
        by_label.setdefault(item["label"], item)
    for index, item in enumerate(list(by_label.values())[:7]):
        y = 471 + 44 * index
        draw.line((968, y - 6, 1560, y - 6), fill="#304455")
        draw.text((968, y), item["label"].capitalize(), font=font(22), fill="#f0f5fa")
        place = f"{item['camera_range_m']:.1f} m  ·  {direction(item['azimuth_deg'])}"
        draw.text((1554, y), place, font=font(22), fill="#a9dbea", anchor="rt")
    draw.text((40, 828), "The voice and map describe the measured frame while the recording continues.",
              font=font(24), fill="#afc5d6")
    canvas.save(output)


def video_info(clip):
    capture = cv2.VideoCapture(str(clip))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        if not capture.isOpened() or not math.isfinite(fps) or not math.isfinite(count) or min(fps, count) <= 0:
            raise ValueError("Could not read the recorded clip.")
        return fps, count / fps
    finally:
        capture.release()


def export(run, clip, seconds, narration, output):
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
    except ImportError:
        raise RuntimeError("Install imageio-ffmpeg to export the spatial review.") from None
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    if summary["clip"] != clip.name:
        raise ValueError(f"Choose the source clip used for this run, {summary['clip']}.")
    with (run / "narration-facts.jsonl").open(encoding="utf-8") as source:
        facts = next((row for line in source if abs((row := json.loads(line))["clip_seconds"] - seconds) <= 0.025), None)
    if facts is None:
        raise ValueError("This clip time has no matched replay frame.")
    start = facts["clip_seconds"]
    fps, duration = video_info(clip)
    if start >= duration:
        raise ValueError("The selected frame falls outside the clip.")
    with wave.open(str(narration), "rb") as audio:
        spoken_seconds = audio.getnframes() / audio.getframerate()
    if spoken_seconds <= 0:
        raise ValueError("The narration WAV has no audio samples.")
    tail = max(0, spoken_seconds - (duration - start))
    width, height = VIDEO_SIZE
    x, y = VIDEO_ORIGIN
    with TemporaryDirectory(prefix=".spatial-export-", dir=output.parent) as temp:
        board = Path(temp) / "board.png"
        temporary_video = Path(temp) / "review.mp4"
        draw_panel(run, facts, board, Path(temp) / "map.png")
        layout = (f"[0:v]scale={width}:{height}:force_original_aspect_ratio=decrease,"
                  f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1,"
                  f"tpad=stop_mode=clone:stop_duration={tail:.6f}[clip];"
                  f"[1:v][clip]overlay={x}:{y}:shortest=1,format=yuv420p[review]")
        command = [get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-nostdin", "-ss", str(start),
                   "-i", str(clip), "-loop", "1", "-framerate", str(fps), "-i", str(board), "-i", str(narration),
                   "-filter_complex", layout, "-map", "[review]", "-map", "2:a:0", "-af", "apad",
                   "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-c:a", "aac", "-b:a", "128k",
                   "-movflags", "+faststart", "-shortest", str(temporary_video)]
        subprocess.run(command, check=True)
        temporary_video.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--clip", type=Path, required=True)
    parser.add_argument("--at", type=float, required=True, help="Clip time for the narrated sample")
    parser.add_argument("--wav", type=Path, required=True, help="Speech WAV generated for that sample")
    parser.add_argument("--output", type=Path, required=True, help="Destination MP4")
    args = parser.parse_args()
    if not math.isfinite(args.at) or args.at < 0:
        parser.error("Clip time must be nonnegative and finite.")
    if args.output.suffix.lower() != ".mp4" or args.output.exists():
        parser.error("Choose a new MP4 filename.")
    try:
        export(args.run, args.clip, args.at, args.wav, args.output)
    except (OSError, ValueError, RuntimeError, wave.Error, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Drishti spatial export: {exc}\n")
    print(f"Review video with narration: {args.output.resolve()}")


if __name__ == "__main__":
    main()
