import modal
import httpx
import time
from fastapi import FastAPI, UploadFile, File, BackgroundTasks, HTTPException

# 1. Define the optimized GPU image
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg")
    .pip_install(
        "faster-whisper",
        "fastapi[standard]",
        "python-multipart",
        "nvidia-cublas-cu12",
        "nvidia-cudnn-cu12",
        "httpx",
    )
    .env(
        {
            "LD_LIBRARY_PATH": "/usr/local/lib/python3.11/site-packages/nvidia/cublas/lib:/usr/local/lib/python3.11/site-packages/nvidia/cudnn/lib"
        }
    )
)

app = modal.App("faster-whisper-webhook-api")
web_app = FastAPI()


# 2. The GPU Processing Class
@app.cls(gpu="T4", image=image, container_idle_timeout=60)
class WhisperEngine:
    @modal.enter()
    def load_model(self):
        from faster_whisper import WhisperModel

        # Pre-loading the model into GPU memory
        self.model = WhisperModel("base", device="cuda", compute_type="float16")

    @modal.method()
    def transcribe_audio(self, audio_binary: bytes):
        import io

        start_time = time.time()

        # Convert bytes to file-like object for the model
        audio_file = io.BytesIO(audio_binary)
        segments, info = self.model.transcribe(audio_file, beam_size=5)

        full_text = "".join([segment.text for segment in segments])

        return {
            "text": full_text.strip(),
            "language": info.language,
            "duration": info.duration,
            "processing_time": round(time.time() - start_time, 2),
        }


# 3. Background Task: The actual "Webhook" sender
async def process_and_notify(audio_data: bytes, callback_url: str, request_id: str):
    try:
        engine = WhisperEngine()
        # Perform the heavy GPU work
        result = engine.transcribe_audio.remote(audio_data)

        # Add metadata so Django knows which record this belongs to
        result["request_id"] = request_id

        # Send result to Django
        async with httpx.AsyncClient() as client:
            await client.post(callback_url, json=result, timeout=30.0)

    except Exception as e:
        # In a real app, you'd notify your callback_url about the error too
        print(f"Background Task Error: {e}")


# 4. The Web Endpoint
@web_app.post("/transcribe")
async def transcribe(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    callback_url: str = None,
    request_id: str = "default_id",
):
    if not callback_url:
        raise HTTPException(
            status_code=400, detail="callback_url is required for webhook mode."
        )

    # Read the file into memory
    audio_data = await file.read()

    # Schedule the background task
    background_tasks.add_task(process_and_notify, audio_data, callback_url, request_id)

    # Return immediately to the user
    return {
        "status": "accepted",
        "request_id": request_id,
        "message": f"Transcription started. Result will be sent to {callback_url}",
    }


@app.function(image=image)
@modal.asgi_app()
def api():
    return web_app
