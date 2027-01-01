"""Score one aerial photo per request. Run with: uvicorn predict:app"""

import os
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock

import onnxruntime
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from starlette.datastructures import Headers

from damage.labels import LABELS, review_score
from damage.photo import fit, location

STATIC = Path(__file__).parent / "static"
MAX_BYTES = 20 * 1024 * 1024
MAX_BODY = MAX_BYTES + 64 * 1024  # room for the form around the photo
MAX_PIXELS = 50_000_000

# predict() checks MAX_PIXELS itself, before Pillow's looser limit could raise.
Image.MAX_IMAGE_PIXELS = None

# The free host has memory for one decoded photo and one model run at a time.
one_at_a_time = Lock()


def load_model():
    path = os.environ.get("MODEL_PATH", "models/model.onnx")
    if not Path(path).is_file():
        raise FileNotFoundError(f"No model file at {path}. Set MODEL_PATH to an ONNX file.")
    options = onnxruntime.SessionOptions()
    options.enable_cpu_mem_arena = False
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return onnxruntime.InferenceSession(path, options, providers=["CPUExecutionProvider"])


@asynccontextmanager
async def lifespan(app):
    app.state.model = load_model()
    _, app.state.height, app.state.width, _ = app.state.model.get_inputs()[0].shape
    app.state.version = app.state.model.get_modelmeta().custom_metadata_map["model_version"]
    yield


app = FastAPI(title="Disaster Damage Triage", lifespan=lifespan)


class BodyLimit:
    """Stop an upload that is too big, from Content-Length or as its bytes arrive.

    FastAPI's own max_body_size answers in plain text when Content-Length is too large.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        received = 0

        async def limited():
            nonlocal received
            if int(Headers(scope=scope).get("content-length", 0)) > MAX_BODY:
                raise HTTPException(413)
            message = await receive()
            received += len(message.get("body", b""))
            if received > MAX_BODY:
                raise HTTPException(413)
            return message

        await self.app(scope, limited if scope["type"] == "http" else receive, send)


app.add_middleware(BodyLimit)
app.mount("/static", StaticFiles(directory=STATIC))


@app.exception_handler(RequestValidationError)
async def no_file(request, error):
    return JSONResponse({"detail": "Send one JPEG in the form field 'file'."}, 422)


@app.exception_handler(413)
async def too_big(request, error):
    return JSONResponse({"detail": "Photos can be up to 20 MB and 50 megapixels."}, 413)


@app.get("/", include_in_schema=False)
async def page():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(file: UploadFile):
    """Return the review score, its reason, all 12 label probabilities and the location."""
    # Not async: FastAPI runs this in a worker thread, so /health still answers.
    if file.size > MAX_BYTES:
        raise HTTPException(413)
    start = file.file.read(3)
    file.file.seek(0)
    if start != b"\xff\xd8\xff":
        raise HTTPException(415, "This file is not a JPEG.")
    with one_at_a_time:
        try:
            image = Image.open(file.file, formats=["JPEG"])
            if image.width * image.height > MAX_PIXELS:
                raise HTTPException(413)
            # Read first: fit() changes the image.
            where = location(image)
            pixels = fit(image, app.state.width, app.state.height)
        except HTTPException:
            raise
        except Exception as error:  # Pillow raises many types on damaged photo details
            raise HTTPException(400, "This JPEG is damaged.") from error
        probabilities = app.state.model.run(["probabilities"], {"photo": pixels[None]})[0][0]
    score, reason = review_score(probabilities)
    return {
        "score": score,
        "top_reason": reason,
        "labels": dict(zip(LABELS, probabilities.tolist())),
        "location": where,
        "model_version": app.state.version,
    }
