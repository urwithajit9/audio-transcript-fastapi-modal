# 🎙️ Faster-Whisper on Modal (Cloud GPU)

This project provides a high-performance, auto-scaling API for transcribing audio using the `faster-whisper` engine. It is designed to run on **Modal.com**, allowing you to use powerful NVIDIA T4/A10G GPUs without managing infrastructure.

## 🚀 Key Features

* **Faster-Whisper**: 4x faster than OpenAI's standard Whisper.
* **Auto-Scaling**: Only pay when the GPU is actually transcribing.
* **FastAPI Wrapper**: Professional REST API with automatic Swagger docs.
* **Webhook Support**: Perfect for long audio files; returns data to your Django app once finished.

---

## 🛠️ 1. Setup Modal.com

Before deploying, you need a Modal account.

1. **Sign up**: Go to [Modal.com](https://modal.com) (you get $30 free monthly credits).
2. **Install CLI**:
```bash
pip install modal

```


3. **Authenticate**:
```bash
modal setup

```


*This will open a browser window to link your Ubuntu machine to your account.*

---

## 💻 2. Local Project Setup

Create a dedicated folder for your project on your Ubuntu machine.

```bash
mkdir audio-transcriber && cd audio-transcriber
# Create a virtual environment (optional but recommended)
python3 -m venv venv
source venv/bin/activate
# Install requirements
pip install modal fastapi[standard] python-multipart faster-whisper httpx python-dotenv

```

---

## 🔑 3. Using `.env` for Deploying Anywhere

To deploy from any system (CI/CD, another laptop, etc.) without running `modal setup`, use environment variables.

1. Create a `.env` file:
```text
MODAL_TOKEN_ID=ak-xxxxxx
MODAL_TOKEN_SECRET=as-xxxxxx

```


2. **Get your tokens**: Visit [Modal Settings > Tokens](https://modal.com/settings) to generate them.
3. **Deploy using .env**:
```bash
export $(cat .env | xargs) && modal deploy audio_api.py

```



---

## 🚀 4. Deployment Versions

### Version A: Standard (Synchronous)

*Use this for short clips (< 1 min) where you want the result immediately.*

* **File**: `audio_api.py` (Standard version)
* **Command**: `modal deploy audio_api.py`

### Version B: Webhook (Asynchronous)

*Use this for production/Django apps. It handles long audio by "calling back" your server.*

* **File**: `audio_api_webhook.py`
* **Command**: `modal deploy audio_api_webhook.py`

---

## 🧪 5. How to Test

### Download Sample Audio

```bash
wget -O test.mp3 http://www.moviesoundclips.net/movies1/darkknightrises/darkness.mp3

```

### Test via CURL (Standard)

```bash
curl -X POST 'https://your-modal-url.modal.run/transcribe' \
     -F 'file=@test.mp3'

```

### Test via Web Interface

Go to `https://your-modal-url.modal.run/docs` to use the interactive Swagger UI.

---

## 🔗 6. Django Webhook Integration (The "Django Part")

When using the Webhook version, Modal sends the result back to your Django app.

### Step 1: Django View (`views.py`)

```python
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
import json

@csrf_exempt
def whisper_callback(request):
    if request.method == "POST":
        data = json.loads(request.body)

        # Extract data sent by Modal
        text = data.get("text")
        req_id = data.get("request_id") # Use this to find your DB record

        # Update your model
        # AudioRecord.objects.filter(id=req_id).update(transcript=text, status="completed")

        print(f"Transcription received for {req_id}: {text[:50]}...")
        return JsonResponse({"status": "success"})

```

### Step 2: Requesting from Django

```python
import requests

def send_to_modal(audio_file_path, record_id):
    modal_url = "https://your-app-api.modal.run/transcribe"
    callback_url = "https://your-domain.com/api/whisper-callback/"

    files = {'file': open(audio_file_path, 'rb')}
    data = {
        'callback_url': callback_url,
        'request_id': record_id
    }

    response = requests.post(modal_url, files=files, data=data)
    return response.json()

```

---

## ⚠️ 7. Common Issues & Commands

### Common Issues

* **`libcublas.so.12 not found`**: Ensure you have `nvidia-cublas-cu12` in your `pip_install` and the `LD_LIBRARY_PATH` set in the Modal image.
* **Internal Server Error (500)**: Check logs immediately: `modal app logs <app-name>`.
* **Timeout**: If transcription takes longer than 5 mins, increase `timeout=600` in the `@app.cls` decorator.

### Essential Modal Commands

| Command | Purpose |
| --- | --- |
| `modal deploy script.py` | Deploy permanently to the cloud. |
| `modal serve script.py` | Run locally with "Hot Reload" for testing. |
| `modal app list` | See all your running/deployed apps. |
| `modal app stop <name>` | Shut down an app to stop credit usage. |
| `modal volume ls <name>` | List files stored in a Modal Volume. |

