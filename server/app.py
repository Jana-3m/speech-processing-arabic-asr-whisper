"""REST API + web page for the Arabic ASR model (FastAPI).

    uvicorn server.app:app --host 0.0.0.0 --port 8000

Endpoints
  GET  /            web page (record or upload audio, show the transcription)
  GET  /health      model and device status
  POST /api/transcribe   multipart form: file (audio), beam_size (1-8), normalise (true/false)

Environment variables
  MODEL_ID      Hugging Face repo or local folder of the model (default Jana-3m/whisper-small-ar)
  MAX_AUDIO_S   longest accepted recording in seconds (default 120)
  MAX_UPLOAD_MB largest accepted upload in megabytes (default 25)
  ALLOWED_ORIGINS  comma-separated CORS origins (default "*")
"""
from __future__ import annotations

import logging
import os
import sys
import tempfile
import threading
from contextlib import asynccontextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from fastapi import FastAPI, File, Form, HTTPException, UploadFile  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402

from arasr.text import PAPER  # noqa: E402

log = logging.getLogger("arasr.server")

MODEL_ID = os.environ.get("MODEL_ID", "Jana-3m/whisper-small-ar")
MAX_AUDIO_S = float(os.environ.get("MAX_AUDIO_S", "120"))
MAX_UPLOAD_BYTES = int(float(os.environ.get("MAX_UPLOAD_MB", "25")) * 1024 * 1024)
STATIC = Path(__file__).resolve().parent / "static"

state: dict = {"transcriber": None, "error": None, "loading": False}
_lock = threading.Lock()  # one transcription at a time: protects memory on small machines


def _load_model() -> None:
    """Load the model (called in a background thread so the server answers /health while loading)."""
    try:
        from arasr.infer import Transcriber

        state["transcriber"] = Transcriber(MODEL_ID)
        log.info("model %s loaded on %s", MODEL_ID, state["transcriber"].device)
    except Exception as e:  # pragma: no cover - depends on network / hardware
        state["error"] = f"{type(e).__name__}: {e}"
        log.exception("model loading failed")
    finally:
        state["loading"] = False


@asynccontextmanager
async def lifespan(app: FastAPI):
    if state["transcriber"] is None and not os.environ.get("ARASR_SKIP_LOAD"):
        state["loading"] = True
        threading.Thread(target=_load_model, daemon=True).start()
    yield


app = FastAPI(title="Arabic speech recognition", version="1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=[o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "*").split(",")],
                   allow_methods=["GET", "POST"], allow_headers=["*"])


@app.get("/health")
def health() -> dict:
    tr = state["transcriber"]
    status = "ready" if tr is not None else ("error" if state["error"] else "loading")
    return {"status": status, "model": MODEL_ID, "device": getattr(tr, "device", None), "error": state["error"],
            "max_audio_s": MAX_AUDIO_S}


@app.post("/api/transcribe")
def transcribe(file: UploadFile = File(...), beam_size: int = Form(1), normalise: bool = Form(True)) -> dict:
    tr = state["transcriber"]
    if tr is None:
        raise HTTPException(503, state["error"] or "model is still loading, try again in a minute")
    if not 1 <= beam_size <= 8:
        raise HTTPException(422, "beam_size must be between 1 and 8")
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if not data:
        raise HTTPException(400, "empty file")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"file larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB")
    suffix = Path(file.filename or "audio.wav").suffix or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(data)
        path = f.name
    try:
        try:
            import soundfile as sf

            info = sf.info(path)
            duration = info.frames / info.samplerate
            if duration > MAX_AUDIO_S:
                raise HTTPException(413, f"audio longer than {MAX_AUDIO_S:.0f} s ({duration:.0f} s)")
        except HTTPException:
            raise
        except Exception:
            pass  # format soundfile cannot inspect: the length is checked after decoding by the transcriber
        with _lock:
            res = tr.transcribe(path, beam_size=beam_size, n_best=1, norm=PAPER if normalise else None)
    except HTTPException:
        raise
    except Exception as e:
        log.exception("transcription failed")
        raise HTTPException(400, f"could not process this audio: {type(e).__name__}") from e
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
    if res.duration_s > MAX_AUDIO_S:
        raise HTTPException(413, f"audio longer than {MAX_AUDIO_S:.0f} s")
    return {
        "text": res.text,
        "confidence": res.confidence,
        "duration_s": round(res.duration_s, 2),
        "elapsed_s": round(res.elapsed_s, 2),
        "rtf": None if res.rtf != res.rtf else round(res.rtf, 3),
        "segments": [{"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text, "confidence": s.confidence}
                     for s in res.segments],
        "flags": res.flags,
        "model": MODEL_ID,
        "device": tr.device,
    }


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")
