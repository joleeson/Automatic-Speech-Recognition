"""FastAPI service for NVIDIA Parakeet-TDT ASR inference."""

from __future__ import annotations

import os
import tempfile
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import librosa
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile

MODEL_ID = os.getenv("ASR_MODEL_ID", "nvidia/parakeet-tdt-0.6b-v3")
ASR_DEVICE = os.getenv("ASR_DEVICE", "auto").lower()
ASR_TORCH_DTYPE = os.getenv("ASR_TORCH_DTYPE", "auto").lower()
ASR_BACKEND = os.getenv("ASR_BACKEND", "direct-tdt").lower()

app = FastAPI(title="Parakeet ASR API", version="1.0.0")


@app.get("/ping")
def ping() -> str:
    """Return a liveness response without loading the ASR model."""

    return "pong"


@app.get("/device")
def device_info() -> dict[str, str | bool | int | None]:
    """Return the device that will be used for ASR inference."""

    cuda_available = torch.cuda.is_available()
    selected_device, selection_error = _select_device(strict=False)
    return {
        "requested_device": ASR_DEVICE,
        "requested_torch_dtype": ASR_TORCH_DTYPE,
        "requested_backend": ASR_BACKEND,
        "cuda_available": cuda_available,
        "cuda_device_count": torch.cuda.device_count(),
        "selected_device": selected_device,
        "selected_torch_dtype": str(_select_dtype(selected_device)).replace("torch.", ""),
        "device_name": torch.cuda.get_device_name(0) if cuda_available else None,
        "selection_error": selection_error,
    }


def _select_device(strict: bool = True) -> tuple[int, str | None]:
    if ASR_DEVICE == "cpu":
        return -1, None
    if ASR_DEVICE.startswith("cuda"):
        if not torch.cuda.is_available():
            message = "ASR_DEVICE requested CUDA, but torch.cuda.is_available() is false."
            if strict:
                raise RuntimeError(message)
            return -1, message
        if ":" in ASR_DEVICE:
            return int(ASR_DEVICE.split(":", maxsplit=1)[1]), None
        return 0, None
    return (0 if torch.cuda.is_available() else -1), None


def _select_dtype(device: int) -> torch.dtype:
    if ASR_TORCH_DTYPE in {"float32", "fp32"}:
        return torch.float32
    if ASR_TORCH_DTYPE in {"float16", "fp16"}:
        return torch.float16
    if ASR_TORCH_DTYPE in {"bfloat16", "bf16"}:
        return torch.bfloat16
    return torch.float16 if device >= 0 else torch.float32


@lru_cache(maxsize=1)
def get_asr_pipeline() -> Any:
    """Load the ASR pipeline once and reuse it for all requests."""

    from transformers import pipeline

    device, _ = _select_device()
    dtype = _select_dtype(device)
    return pipeline(
        task="automatic-speech-recognition",
        model=MODEL_ID,
        dtype=dtype,
        device=device,
        model_kwargs={"low_cpu_mem_usage": True},
    )


def load_audio_for_asr(audio_path: str, sampling_rate: int = 16000) -> tuple[Any, int]:
    """Load audio without torchcodec so Windows inference does not depend on it."""

    audio, _ = librosa.load(audio_path, sr=sampling_rate, mono=True)
    return audio, sampling_rate


@lru_cache(maxsize=1)
def get_tdt_model() -> tuple[Any, Any, torch.device, torch.dtype]:
    """Load Parakeet-TDT directly using the model-card path."""

    from transformers import AutoModelForTDT, AutoProcessor

    selected_device, _ = _select_device()
    device = torch.device(f"cuda:{selected_device}" if selected_device >= 0 else "cpu")
    dtype = _select_dtype(selected_device)
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForTDT.from_pretrained(
        MODEL_ID,
        dtype=dtype,
        device_map=str(device),
    )
    model.eval()
    return processor, model, device, dtype


def transcribe_with_direct_tdt(audio_path: str) -> str:
    processor, model, device, dtype = get_tdt_model()
    audio, sampling_rate = load_audio_for_asr(audio_path, processor.feature_extractor.sampling_rate)
    inputs = processor(audio=[audio], sampling_rate=sampling_rate)
    inputs.to(device=model.device, dtype=dtype)
    with torch.inference_mode():
        output = model.generate(**inputs, return_dict_in_generate=True)
    decoded = processor.decode(output.sequences, skip_special_tokens=True)
    if isinstance(decoded, list):
        return str(decoded[0])
    return str(decoded)


def transcribe_with_backend(audio_path: str) -> str:
    if ASR_BACKEND == "pipeline":
        pipe = get_asr_pipeline()
        audio, sampling_rate = load_audio_for_asr(audio_path)
        return _extract_text(pipe({"array": audio, "sampling_rate": sampling_rate})).strip()
    if ASR_BACKEND == "direct-tdt":
        return transcribe_with_direct_tdt(audio_path).strip()
    raise ValueError(f"Unsupported ASR_BACKEND={ASR_BACKEND!r}. Use 'direct-tdt' or 'pipeline'.")


def _extract_text(model_output: Any) -> str:
    if isinstance(model_output, dict):
        return str(model_output.get("text", ""))
    if isinstance(model_output, list) and model_output:
        return _extract_text(model_output[0])
    return str(model_output)


@app.post("/asr")
async def transcribe_audio(file: UploadFile = File(...)) -> dict[str, str]:
    """Transcribe one uploaded audio file and delete the temporary copy."""

    suffix = Path(file.filename or "uploaded_audio.mp3").suffix or ".mp3"
    temp_path: str | None = None

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            temp_path = tmp.name
            while chunk := await file.read(1024 * 1024):
                tmp.write(chunk)

        start = time.perf_counter()
        transcription = transcribe_with_backend(temp_path)
        elapsed = time.perf_counter() - start

        return {
            "transcription": transcription,
            "duration": f"{elapsed:.3f}",
        }
    except Exception as exc:  # pragma: no cover - exercised in deployed service
        raise HTTPException(status_code=500, detail=f"ASR inference failed: {exc}") from exc
    finally:
        await file.close()
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("asr_api:app", host="0.0.0.0", port=8001, reload=False)
