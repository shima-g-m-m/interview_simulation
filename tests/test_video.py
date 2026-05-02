"""
test_video.py — Smoke-test for the video audio-extraction pipeline.

Usage:
    # Auto-generate a synthetic MP4 and run all tests:
    python tests/test_video.py --generate

    # Test with a real video file:
    python tests/test_video.py path/to/video.mp4

Run from inside career_ai/ so imports resolve correctly.
"""

import os, sys, subprocess, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from video.video_processor import (
    get_video_info,
    extract_audio_from_video,
    extract_audio_to_temp,
)


def _generate_test_video() -> str:
    """Creates a 3-second MP4 with a 440 Hz tone + black frames via ffmpeg."""
    tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    tmp.close()
    r = subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error",
         "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
         "-f", "lavfi", "-i", "color=c=black:s=320x240:duration=3",
         "-map", "0:a", "-map", "1:v",
         "-c:v", "libx264", "-c:a", "aac",
         tmp.name],
        capture_output=True, text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed creating test video: {r.stderr}")
    return tmp.name


def _generate_silent_video() -> str:
    """Creates a 2-second MP4 with NO audio track (for the no-audio test)."""
    tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    tmp.close()
    r = subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error",
         "-f", "lavfi", "-i", "color=c=blue:s=320x240:duration=2",
         "-c:v", "libx264", "-an",   # -an = no audio
         tmp.name],
        capture_output=True, text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {r.stderr}")
    return tmp.name


# ── Tests ──────────────────────────────────────────────────────────────────

def t1_probe_valid(path):
    print("\n[TEST 1] Probe a valid video file")
    info = get_video_info(path)
    assert info["has_video"] or info["has_audio"], "Expected at least one stream"
    for k, v in info.items():
        print(f"  {k:<20}: {v}")
    print("  PASS")


def t2_probe_missing():
    print("\n[TEST 2] FileNotFoundError on missing file")
    try:
        get_video_info("/no/such/video.mp4")
        raise AssertionError("FAIL — expected FileNotFoundError")
    except FileNotFoundError:
        print("  PASS")


def t3_extract_audio(path):
    print("\n[TEST 3] Extract audio to explicit output path")
    out = tempfile.mktemp(suffix=".wav")
    try:
        result_path = extract_audio_from_video(path, out)
        assert os.path.exists(result_path), "Output WAV file not created"
        size = os.path.getsize(result_path)
        assert size > 0, "Output WAV is empty"
        print(f"  PASS  output={result_path}  size={size:,} bytes")
    finally:
        if os.path.exists(out):
            os.remove(out)
        # wav path may differ (extension forced to .wav)
        wav = os.path.splitext(out)[0] + ".wav"
        if os.path.exists(wav):
            os.remove(wav)


def t4_extract_to_temp(path):
    print("\n[TEST 4] Extract audio to temp file (convenience helper)")
    tmp_wav = extract_audio_to_temp(path)
    try:
        assert os.path.exists(tmp_wav), "Temp WAV not created"
        size = os.path.getsize(tmp_wav)
        assert size > 0, "Temp WAV is empty"
        print(f"  PASS  temp={tmp_wav}  size={size:,} bytes")
    finally:
        if os.path.exists(tmp_wav):
            os.remove(tmp_wav)


def t5_no_audio_track():
    print("\n[TEST 5] RuntimeError when video has no audio track")
    silent_path = _generate_silent_video()
    try:
        extract_audio_to_temp(silent_path)
        raise AssertionError("FAIL — expected RuntimeError for silent video")
    except RuntimeError as e:
        print(f"  PASS  ({e})")
    finally:
        os.remove(silent_path)


def t6_invalid_file():
    print("\n[TEST 6] RuntimeError on a corrupt/non-video file")
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        f.write(b"not a real video")
        bad = f.name
    try:
        get_video_info(bad)
        raise AssertionError("FAIL — expected RuntimeError")
    except RuntimeError as e:
        print(f"  PASS  ({e})")
    finally:
        os.remove(bad)


# ── Runner ─────────────────────────────────────────────────────────────────

def main():
    gen = "--generate" in sys.argv
    path_arg = next((a for a in sys.argv[1:] if not a.startswith("-")), None)

    if gen or path_arg is None:
        print("Generating synthetic 3-second test video (black frames + 440 Hz tone)...")
        video_path = _generate_test_video()
        cleanup = True
    else:
        video_path = path_arg
        cleanup = False

    print(f"\nVideo file : {video_path}")
    print("=" * 55)

    try:
        t1_probe_valid(video_path)
        t2_probe_missing()
        t3_extract_audio(video_path)
        t4_extract_to_temp(video_path)
        t5_no_audio_track()
        t6_invalid_file()
        print("\n✅  All video pipeline tests passed.")
    finally:
        if cleanup and os.path.exists(video_path):
            os.remove(video_path)


if __name__ == "__main__":
    main()
