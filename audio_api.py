import modal
import io
import time
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from typing import List, Optional

# 1. Define the Container Image
# We pre-download the model into the image to avoid cold-start delays.
# Optimized image for Faster-Whisper with CUDA 12 support
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg")
    .pip_install(
        "faster-whisper",
        "fastapi[standard]",
        "python-multipart",
        "nvidia-cublas-cu12",  # Missing library 1
        "nvidia-cudnn-cu12",  # Missing library 2
    )
    # This environment variable tells Python exactly where to find the .so files
    .env(
        {
            "LD_LIBRARY_PATH": "/usr/local/lib/python3.11/site-packages/nvidia/cublas/lib:/usr/local/lib/python3.11/site-packages/nvidia/cudnn/lib"
        }
    )
)

app = modal.App("faster-whisper-api")
web_app = FastAPI(title="Audio Transcription Service")

# 2. Define the Pydantic Response Model for Metadata
class WordMetadata(BaseModel):
    word: str
    start: float
    end: float

class TranscriptionResponse(BaseModel):
    text: str
    language: str
    language_probability: float
    duration_seconds: float
    word_count: int
    processing_time_v2: float
    segments_count: int


# 3. The Audio Processing Engine
@app.cls(
    image=image,
    gpu="T4",
    scaledown_window=60,  # New name (matches Modal 1.0)
    max_containers=2,
)
class WhisperEngine:
    @modal.enter()
    def load_model(self):
        from faster_whisper import WhisperModel
        # "base" or "small" are fast and cheap. Use "large-v3" for high accuracy.
        self.model = WhisperModel("base", device="cuda", compute_type="float16")

    @modal.method()
    def transcribe_audio(self, audio_bytes: bytes):
        start_time = time.time()

        # Load audio from memory
        audio_file = io.BytesIO(audio_bytes)
        segments, info = self.model.transcribe(audio_file, beam_size=5)

        # Process segments into a single text and collect metadata
        all_segments = list(segments)
        full_text = " ".join([s.text.strip() for s in all_segments])

        # Basic NLP/Metadata logic
        word_count = len(full_text.split())

        return {
            "text": full_text,
            "language": info.language,
            "language_probability": info.language_probability,
            "duration_seconds": info.duration,
            "word_count": word_count,
            "processing_time": time.time() - start_time,
            "segments_count": len(all_segments)
        }

# 4. FastAPI Endpoints
@web_app.get("/health")
def health():
    return {"status": "healthy", "timestamp": time.time()}

@web_app.post("/transcribe", response_model=TranscriptionResponse)
async def transcribe(file: UploadFile = File(...)):
    if not file.content_type.startswith("audio/"):
        raise HTTPException(status_code=400, detail="Invalid file type. Please upload audio.")

    audio_data = await file.read()

    # Call the Modal GPU function remotely
    engine = WhisperEngine()
    result = engine.transcribe_audio.remote(audio_data)

    return TranscriptionResponse(
        text=result["text"],
        language=result["language"],
        language_probability=result["language_probability"],
        duration_seconds=result["duration_seconds"],
        word_count=result["word_count"],
        processing_time_v2=result["processing_time"],
        segments_count=result["segments_count"]
    )

@app.function(image=image)
@modal.asgi_app()
def api():
    return web_app
