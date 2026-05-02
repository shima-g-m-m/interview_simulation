"""
api.py — FastAPI backend for the AI Interview System
=====================================================
Exposes all interview functions as HTTP endpoints.
Run with:  uvicorn api:app --reload --port 8000
"""

import os
import uuid
import shutil
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

import main as interview

app = FastAPI(title="AI Interview System")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve the web UI
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def root():
    return FileResponse("static/index.html")


@app.post("/upload-cv")
async def upload_cv(file: UploadFile = File(...)):
    os.makedirs("uploads", exist_ok=True)
    path = f"uploads/{uuid.uuid4()}_{file.filename}"
    with open(path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    result = interview.upload_cv(path)
    if result["status"] == "error":
        raise HTTPException(status_code=400, detail=result["message"])
    return result


@app.get("/question")
def get_question(level: str = "mid"):
    result = interview.generate_question(level)
    if result["status"] == "error":
        raise HTTPException(status_code=400, detail=result["message"])
    return result


@app.post("/answer/text")
async def answer_text(question: str = Form(...), answer: str = Form(...)):
    return interview.interview_text(question, answer)


@app.post("/answer/audio")
async def answer_audio(question: str = Form(...), file: UploadFile = File(...)):
    os.makedirs("uploads", exist_ok=True)
    # preserve extension so ffprobe can identify the format
    ext = os.path.splitext(file.filename)[-1] or ".webm"
    path = f"uploads/audio_{uuid.uuid4()}{ext}"
    with open(path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    try:
        result = interview.interview_audio(path, question)
    finally:
        if os.path.exists(path):
            os.remove(path)
    return result


@app.post("/answer/video")
async def answer_video(question: str = Form(...), file: UploadFile = File(...)):
    os.makedirs("uploads", exist_ok=True)
    ext = os.path.splitext(file.filename)[-1] or ".webm"
    path = f"uploads/video_{uuid.uuid4()}{ext}"
    with open(path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    try:
        result = interview.interview_video(path, question)
    finally:
        if os.path.exists(path):
            os.remove(path)
    return result


@app.post("/followup")
async def followup(question: str = Form(...), answer: str = Form(...)):
    return interview.generate_followup(question, answer)


@app.get("/weaknesses")
def weaknesses():
    return interview.detect_cv_weaknesses()
