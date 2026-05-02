"""
AI Interview Simulation System
================================
Entry point for both the API-ready functions and the CLI test flow.
"""

import os
import uuid
from typing import Any, Dict, List, Optional

from config import Config
from rag.cv_loader import CVLoader
from rag.vector_store import get_vector_store, save_vector_store
from rag.retriever import get_retriever
from chains.question_chain import generate_question_chain
from chains.followup_chain import generate_followup_chain
from chains.evaluation_chain import evaluate_answer_chain
from chains.weakness_chain import detect_weaknesses_chain
from audio.speech_to_text import transcribe_audio
from video.video_processor import extract_audio_from_video, extract_audio_to_temp
from utils.parser import parse_json_output


# ---------------------------------------------------------------------------
# In-memory state (replace with a DB in production)
# ---------------------------------------------------------------------------
_vector_stores: Dict[str, Any] = {}
_retrievers: Dict[str, Any] = {}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _get_user_id() -> str:
    """Returns a stable user ID for the current session (env-based mock)."""
    if "CURRENT_USER_ID" not in os.environ:
        os.environ["CURRENT_USER_ID"] = str(uuid.uuid4())
    return os.environ["CURRENT_USER_ID"]


def _load_vector_store(user_id: str):
    """Loads or fetches the cached vector store for a user."""
    if user_id not in _vector_stores or _vector_stores[user_id] is None:
        try:
            _vector_stores[user_id] = get_vector_store(user_id)
        except FileNotFoundError:
            _vector_stores[user_id] = None
    return _vector_stores[user_id]


def _require_retriever(user_id: str):
    """Returns a retriever or raises a clear error if no CV is loaded."""
    if user_id not in _retrievers:
        vs = _load_vector_store(user_id)
        if vs is None:
            raise ValueError("No CV uploaded yet. Call upload_cv() first.")
        _retrievers[user_id] = get_retriever(vs)
    return _retrievers[user_id]


def _save_uploaded_file(source_path: str) -> str:
    """Copies a file into the uploads directory and returns the new path."""
    os.makedirs(Config.UPLOAD_DIR, exist_ok=True)
    filename = os.path.basename(source_path)
    dest = os.path.join(Config.UPLOAD_DIR, filename)
    if os.path.abspath(source_path) != os.path.abspath(dest):
        import shutil
        shutil.copy2(source_path, dest)
    return dest


# ---------------------------------------------------------------------------
# API-Ready Functions
# ---------------------------------------------------------------------------

def upload_cv(file_path: str) -> Dict[str, str]:
    """
    Uploads and processes a CV PDF. Creates a user-specific FAISS vector store.

    Args:
        file_path: Absolute or relative path to the CV PDF.

    Returns:
        {"status": "success"|"error", "message": str}
    """
    user_id = _get_user_id()
    try:
        saved_path = _save_uploaded_file(file_path)
        loader = CVLoader(saved_path)
        chunks = loader.load_and_split()
        vs = get_vector_store(user_id, documents=chunks)
        save_vector_store(vs, user_id)
        _vector_stores[user_id] = vs
        _retrievers[user_id] = get_retriever(vs)
        return {
            "status": "success",
            "message": f"CV processed successfully. {len(chunks)} chunks indexed.",
        }
    except (FileNotFoundError, ValueError) as e:
        return {"status": "error", "message": str(e)}
    except Exception as e:
        return {"status": "error", "message": f"Unexpected error: {e}"}


def generate_question(level: str = Config.DEFAULT_INTERVIEW_LEVEL) -> Dict[str, str]:
    """
    Generates a CV-tailored interview question.

    Args:
        level: "junior", "mid", or "senior"

    Returns:
        {"status": ..., "question": str} or {"status": "error", "message": str}
    """
    user_id = _get_user_id()
    try:
        retriever = _require_retriever(user_id)
        chain = generate_question_chain(retriever)
        question = chain.invoke({"level": level})
        return {"status": "success", "question": question.strip()}
    except ValueError as e:
        return {"status": "error", "message": str(e)}
    except Exception as e:
        return {"status": "error", "message": f"Failed to generate question: {e}"}


def generate_followup(question: str, answer: str) -> Dict[str, str]:
    """
    Generates a follow-up question based on the candidate's previous answer.

    Args:
        question: The interview question that was asked.
        answer:   The candidate's answer.

    Returns:
        {"status": ..., "question": str} or {"status": "error", "message": str}
    """
    user_id = _get_user_id()
    if not answer.strip():
        return {"status": "error", "message": "Answer cannot be empty."}
    try:
        retriever = _require_retriever(user_id)
        chain = generate_followup_chain(retriever)
        followup = chain.invoke({"question": question, "answer": answer})
        return {"status": "success", "question": followup.strip()}
    except ValueError as e:
        return {"status": "error", "message": str(e)}
    except Exception as e:
        return {"status": "error", "message": f"Failed to generate follow-up: {e}"}


def detect_cv_weaknesses() -> Dict[str, Any]:
    """
    Detects weaknesses in the uploaded CV and returns targeted interview questions.

    Returns:
        {"status": ..., "weaknesses": [...]} or {"status": "error", "message": str}
    """
    user_id = _get_user_id()
    try:
        retriever = _require_retriever(user_id)
        chain = detect_weaknesses_chain(retriever)
        raw = chain.invoke({})
        parsed = parse_json_output(raw)
        return {"status": "success", "weaknesses": parsed.get("weaknesses", [])}
    except ValueError as e:
        return {"status": "error", "message": str(e)}
    except Exception as e:
        return {"status": "error", "message": f"Failed to detect weaknesses: {e}"}


def evaluate_answer(question: str, answer: str) -> Dict[str, Any]:
    """
    Evaluates a candidate's answer and returns structured feedback.

    Args:
        question: The interview question.
        answer:   The candidate's answer (text).

    Returns:
        {
            "status": "success",
            "question": str,
            "answer": str,
            "score": float,
            "feedback": str,
            "improvements": [str, ...]
        }
    """
    user_id = _get_user_id()
    if not answer.strip():
        return {"status": "error", "message": "Answer cannot be empty."}
    try:
        retriever = _require_retriever(user_id)
        chain = evaluate_answer_chain(retriever)
        raw = chain.invoke({"question": question, "answer": answer})
        evaluation = parse_json_output(raw)
        return {
            "status": "success",
            "question": question,
            "answer": answer,
            "score": evaluation.get("score", 0),
            "feedback": evaluation.get("feedback", ""),
            "improvements": evaluation.get("improvements", []),
        }
    except ValueError as e:
        return {"status": "error", "message": str(e)}
    except Exception as e:
        return {"status": "error", "message": f"Failed to evaluate answer: {e}"}


def interview_text(question: str, answer: str) -> Dict[str, Any]:
    """Processes a text-mode interview answer and returns evaluation."""
    if not answer.strip():
        return {"status": "error", "message": "Answer cannot be empty."}
    result = evaluate_answer(question, answer)
    if result.get("status") == "success":
        result["mode"] = "text"
    return result


def interview_audio(file_path: str, question: str) -> Dict[str, Any]:
    """
    Processes an audio-mode interview answer.
    Validates the file, transcribes with Whisper (local or cloud), then evaluates.
    """
    try:
        transcribed = transcribe_audio(file_path)
    except FileNotFoundError as e:
        return {"status": "error", "message": str(e)}
    except RuntimeError as e:
        return {"status": "error", "message": f"Audio transcription failed: {e}"}
    except Exception as e:
        return {"status": "error", "message": f"Unexpected error: {e}"}

    if not transcribed.strip():
        return {
            "status": "error",
            "message": (
                "Whisper could not detect any speech in the audio file. "
                "Please check the recording has audible speech and try again."
            ),
        }

    result = evaluate_answer(question, transcribed)
    if result.get("status") == "success":
        result["mode"] = "audio"
        result["transcription"] = transcribed
    return result


def interview_video(file_path: str, question: str) -> Dict[str, Any]:
    """
    Processes a video-mode interview answer.
    Extracts audio with ffmpeg (WAV, 16kHz mono), transcribes with Whisper, then evaluates.
    """
    audio_path = None
    try:
        # extract_audio_to_temp returns path to a temp WAV file
        audio_path = extract_audio_to_temp(file_path)
        transcribed = transcribe_audio(audio_path)
    except FileNotFoundError as e:
        return {"status": "error", "message": str(e)}
    except RuntimeError as e:
        return {"status": "error", "message": f"Video processing failed: {e}"}
    except Exception as e:
        return {"status": "error", "message": f"Unexpected error: {e}"}
    finally:
        if audio_path and os.path.exists(audio_path):
            os.remove(audio_path)

    if not transcribed.strip():
        return {
            "status": "error",
            "message": (
                "Whisper could not detect any speech in the video audio. "
                "Please check the recording has audible speech and try again."
            ),
        }

    result = evaluate_answer(question, transcribed)
    if result.get("status") == "success":
        result["mode"] = "video"
        result["transcription"] = transcribed
    return result


def run_interview_session(
    num_questions: int = Config.DEFAULT_NUM_QUESTIONS,
    level: str = Config.DEFAULT_INTERVIEW_LEVEL,
    mode: str = "text",
) -> List[Dict[str, Any]]:
    """
    Runs a full multi-question interview session programmatically.

    Args:
        num_questions: How many questions to ask (default 5).
        level: Interview level — "junior", "mid", "senior".
        mode: Answer mode — "text". (audio/video require file paths; use cli instead)

    Returns:
        List of session records, each containing question, answer, score, feedback,
        improvements, and mode.
    """
    session: List[Dict[str, Any]] = []
    current_question_result = generate_question(level)
    if current_question_result["status"] == "error":
        print(f"Error generating first question: {current_question_result['message']}")
        return session

    for i in range(num_questions):
        question = current_question_result["question"]
        print(f"\n[Question {i + 1}/{num_questions}] {question}")

        if mode == "text":
            answer = input("Your answer: ").strip()
            if not answer:
                print("  ⚠ Skipping empty answer.")
                continue
            eval_result = interview_text(question, answer)
        else:
            print(f"  Mode '{mode}' not supported in programmatic session. Use CLI.")
            break

        if eval_result.get("status") == "error":
            print(f"  Evaluation error: {eval_result['message']}")
            continue

        record = {
            "turn": i + 1,
            "question": question,
            "answer": answer,
            "mode": mode,
            "score": eval_result.get("score"),
            "feedback": eval_result.get("feedback"),
            "improvements": eval_result.get("improvements", []),
        }
        session.append(record)

        print(f"  Score   : {eval_result.get('score')}/10")
        print(f"  Feedback: {eval_result.get('feedback')}")
        if eval_result.get("improvements"):
            print("  Improvements:")
            for tip in eval_result["improvements"]:
                print(f"    • {tip}")

        # Generate follow-up or next question for the next turn
        if i < num_questions - 1:
            followup_result = generate_followup(question, answer)
            if followup_result["status"] == "success":
                current_question_result = followup_result
            else:
                # Fall back to generating a fresh question
                current_question_result = generate_question(level)
                if current_question_result["status"] == "error":
                    print("Could not generate next question. Ending session.")
                    break

    return session


# ---------------------------------------------------------------------------
# CLI Test Flow
# ---------------------------------------------------------------------------

def run_cli_test_flow():
    print("\n" + "=" * 60)
    print("   AI Interview Simulation System — CLI Mode")
    print("=" * 60)
    user_id = _get_user_id()
    print(f"Session User ID: {user_id}\n")

    # ── Step 1: Upload CV ──────────────────────────────────────────────────
    cv_path = input("📄 Enter path to CV PDF: ").strip()
    if not os.path.exists(cv_path):
        print("❌ File not found. Exiting.")
        return

    print("⏳ Processing CV...")
    result = upload_cv(cv_path)
    print(f"   {result['message']}")
    if result["status"] == "error":
        return

    # ── Step 2: Weakness Detection (optional) ─────────────────────────────
    show_weaknesses = input("\n🔍 Run weakness detection? (y/n): ").strip().lower()
    if show_weaknesses == "y":
        print("⏳ Analyzing CV for weaknesses...")
        w_result = detect_cv_weaknesses()
        if w_result["status"] == "success":
            print("\n📊 Detected Weaknesses:")
            for idx, w in enumerate(w_result["weaknesses"], 1):
                print(f"  {idx}. [{w.get('area')}] {w.get('description')}")
                print(f"     → Probe question: {w.get('question')}")
        else:
            print(f"  ⚠ {w_result['message']}")

    # ── Step 3: Interview ─────────────────────────────────────────────────
    level = input("\n🎯 Interview level (junior/mid/senior) [mid]: ").strip() or "mid"
    try:
        num_q = int(input("❓ Number of questions [5]: ").strip() or "5")
    except ValueError:
        num_q = 5

    print(f"\n🚀 Starting {num_q}-question {level.upper()} interview...\n")
    session_log = []

    current_q_result = generate_question(level)
    if current_q_result["status"] == "error":
        print(f"❌ {current_q_result['message']}")
        return

    for turn in range(1, num_q + 1):
        question = current_q_result["question"]
        print(f"\n{'─' * 55}")
        print(f"Question {turn}/{num_q}: {question}")
        print("─" * 55)

        mode = input("Answer mode (text/audio/video) [text]: ").strip().lower() or "text"

        if mode == "text":
            answer = input("Your answer: ").strip()
            if not answer:
                print("⚠ Empty answer skipped.")
                continue
            eval_result = interview_text(question, answer)

        elif mode == "audio":
            audio_file = input("Path to audio file: ").strip()
            if not os.path.exists(audio_file):
                print("❌ Audio file not found. Skipping.")
                continue
            print("⏳ Transcribing audio...")
            eval_result = interview_audio(audio_file, question)
            if eval_result.get("status") == "success":
                print(f"   Transcription: {eval_result.get('transcription')}")

        elif mode == "video":
            video_file = input("Path to video file: ").strip()
            if not os.path.exists(video_file):
                print("❌ Video file not found. Skipping.")
                continue
            print("⏳ Extracting & transcribing video audio...")
            eval_result = interview_video(video_file, question)
            if eval_result.get("status") == "success":
                print(f"   Transcription: {eval_result.get('transcription')}")

        else:
            print("❌ Invalid mode. Defaulting to text.")
            answer = input("Your answer: ").strip()
            eval_result = interview_text(question, answer)

        if eval_result.get("status") == "error":
            print(f"⚠ Evaluation error: {eval_result['message']}")
            continue

        # Display evaluation
        print(f"\n✅ Score     : {eval_result.get('score')}/10")
        print(f"   Feedback  : {eval_result.get('feedback')}")
        if eval_result.get("improvements"):
            print("   Improvements:")
            for tip in eval_result["improvements"]:
                print(f"     • {tip}")

        session_log.append({
            "turn": turn,
            "question": question,
            "mode": eval_result.get("mode", mode),
            "score": eval_result.get("score"),
            "feedback": eval_result.get("feedback"),
            "improvements": eval_result.get("improvements", []),
        })

        # Generate next question
        if turn < num_q:
            answer_text = eval_result.get("answer", "")
            followup_result = generate_followup(question, answer_text or "")
            if followup_result["status"] == "success":
                current_q_result = followup_result
            else:
                current_q_result = generate_question(level)
                if current_q_result["status"] == "error":
                    print("❌ Could not generate next question. Ending session.")
                    break

    # ── Summary ───────────────────────────────────────────────────────────
    print(f"\n{'=' * 55}")
    print("📋 INTERVIEW SUMMARY")
    print("=" * 55)
    scores = [r["score"] for r in session_log if r.get("score") is not None]
    if scores:
        avg = round(sum(scores) / len(scores), 1)
        print(f"Questions answered : {len(scores)}/{num_q}")
        print(f"Average score      : {avg}/10")
        for r in session_log:
            print(f"  Q{r['turn']}: {r['score']}/10 — {r['feedback'][:80]}...")
    else:
        print("No answers recorded.")
    print("=" * 55 + "\n")


if __name__ == "__main__":
    run_cli_test_flow()
