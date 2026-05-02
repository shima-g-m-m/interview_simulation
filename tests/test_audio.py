"""
test_audio.py — Smoke-test for the audio transcription pipeline.

Usage:
    # Auto-generate a synthetic tone and run all tests:
    python tests/test_audio.py --generate

    # Test with a real audio file:
    python tests/test_audio.py path/to/audio.mp3

Run from inside career_ai/ so imports resolve correctly.
"""

import os, sys, subprocess, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from audio.speech_to_text import _validate_audio, transcribe_audio


def _generate_test_tone() -> str:
    """Creates a 3-second 440 Hz sine-wave WAV via ffmpeg."""
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.close()
    r = subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error",
         "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
         "-ar", "16000", "-ac", "1", tmp.name],
        capture_output=True, text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {r.stderr}")
    return tmp.name


# ── Tests ──────────────────────────────────────────────────────────────────

def t1_validate_valid(path):
    print("\n[TEST 1] Validate a valid audio file")
    info = _validate_audio(path)
    assert info["duration"] > 0 and info["codec"], "Expected non-empty info"
    print(f"  PASS  duration={info['duration']:.1f}s  codec={info['codec']}  "
          f"sample_rate={info['sample_rate']} Hz")


def t2_validate_missing():
    print("\n[TEST 2] FileNotFoundError on missing file")
    try:
        _validate_audio("/no/such/file.wav")
        raise AssertionError("FAIL — expected FileNotFoundError")
    except FileNotFoundError:
        print("  PASS")


def t3_validate_non_audio():
    print("\n[TEST 3] RuntimeError on a non-audio file")
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
        f.write(b"not audio")
        bad = f.name
    try:
        _validate_audio(bad)
        raise AssertionError("FAIL — expected RuntimeError")
    except RuntimeError as e:
        print(f"  PASS  ({e})")
    finally:
        os.remove(bad)


def t4_transcribe(path):
    print("\n[TEST 4] Full transcription (backend=auto)")
    print("  NOTE: Whisper will attempt local model, then cloud API if needed.")
    print("        A sine-wave tone may produce empty/nonsense text — that is OK;")
    print("        this test checks the pipeline does not raise an unhandled exception.")

    # Try to import openai so we can catch its specific exception types
    try:
        import openai as _openai
        _auth_error = _openai.AuthenticationError
        _api_error  = _openai.APIError
    except ImportError:
        _auth_error = None
        _api_error  = None

    try:
        text = transcribe_audio(path)
        print(f"  PASS  transcription={text!r}")

    except RuntimeError as e:
        msg = str(e)
        if any(k in msg for k in ("OPENAI_API_KEY", "openai-whisper", "openai package")):
            print(f"  SKIP  Missing packages or no API key set:\n"
                  f"        {msg}\n"
                  f"        Run: pip install openai-whisper openai")
        else:
            raise

    except ImportError as e:
        print(f"  SKIP  Missing packages: {e}\n"
              f"        Run: pip install openai-whisper openai")

    except Exception as e:
        # Catch openai.AuthenticationError and similar API errors by checking
        # the class name — handles cases where the import above failed.
        etype = type(e).__name__
        emsg  = str(e)
        if ("AuthenticationError" in etype
                or "401" in emsg
                or "invalid_api_key" in emsg
                or "Incorrect API key" in emsg):
            print(f"  SKIP  API key is invalid or not set (expected in test env):\n"
                  f"        {etype}: {emsg[:120]}")
        else:
            raise


# ── Runner ─────────────────────────────────────────────────────────────────

def main():
    gen = "--generate" in sys.argv
    path_arg = next((a for a in sys.argv[1:] if not a.startswith("-")), None)

    if gen or path_arg is None:
        print("Generating synthetic 3-second sine-wave audio...")
        audio_path = _generate_test_tone()
        cleanup = True
    else:
        audio_path = path_arg
        cleanup = False

    print(f"\nAudio file : {audio_path}")
    print("=" * 55)

    try:
        t1_validate_valid(audio_path)
        t2_validate_missing()
        t3_validate_non_audio()
        t4_transcribe(audio_path)
        print("\n✅  All audio pipeline tests passed.")
    finally:
        if cleanup and os.path.exists(audio_path):
            os.remove(audio_path)


if __name__ == "__main__":
    main()
