# Parakeet ASR on YCSEP

This repository contains an ASR inference service, YCSEP decoding utilities, and prepared notebooks for Parakeet fine-tuning experiments.

## Contents

- `requirements.txt` - Python dependencies.
- `.gitignore` - Local environment, cache, data, and checkpoint exclusions.
- `asr/` - ASR inference microservice, decode client, and Docker packaging.
- `asr-train/` - notebooks for fine-tuning and evaluating Parakeet on YCSEP.

## Assumptions

- The YCSEP metadata file is available locally as `YCSEP_static.csv`.
- The `audio` column in `YCSEP_static.csv` contains either local audio paths or downloadable URLs.
- The reference transcript column is named one of `text`, `transcript`, `transcription`, `sentence`, or `reference_text`.
- The channel column is named one of `channel`, `channel_name`, `youtube_channel`, or `uploader`.
- NVIDIA Parakeet-TDT support is loaded through Hugging Face Transformers. Install from the current Transformers GitHub source if the latest PyPI package does not yet include `AutoModelForTDT`.
- GPU is strongly recommended for inference and required for practical fine-tuning. The fine-tuning code is prepared but has not been run to fine-tune a model.

## Setup

Use Python 3.11 or 3.12. Python 3.14 is not recommended because several ASR
dependencies may not have Windows wheels yet, causing pip to build packages such as
`pandas` from source.

Recommended conda setup:

```bash
conda env remove -n asr-ycsep
conda env create -f environment.yml
conda activate asr-ycsep
```

For NVIDIA GPU acceleration on Windows, install a CUDA-enabled PyTorch build in the
active environment. For example, for CUDA 12.1:

```bash
conda activate asr-ycsep
python -m pip install --upgrade torch torchaudio --index-url https://download.pytorch.org/whl/cu121
```

Verify that PyTorch can see the GPU:

```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
```

Alternative venv setup:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

Linux/macOS activation:

```bash
source .venv/bin/activate
```

Install `ffmpeg` on the host or in the Docker image so MP3 inputs can be decoded by the audio stack.

## ASR API

Run the Parakeet API locally from Command Prompt:

```bat
cd "C:\path\to\parakeet-asr-ycsep"
conda activate asr-ycsep
set ASR_MODEL_ID=nvidia/parakeet-tdt-0.6b-v3
set ASR_BACKEND=direct-tdt
set ASR_DEVICE=cuda:0
set ASR_TORCH_DTYPE=float16
set HF_HUB_DISABLE_XET=1
python -m uvicorn asr.asr_api:app --host 0.0.0.0 --port 8001
```

The direct TDT backend uses `AutoModelForTDT` and loads uploaded audio with
`librosa`, avoiding Windows `torchcodec` issues.

Health check:

```bat
curl http://localhost:8001/ping
```

Device check:

```bat
curl http://localhost:8001/device
```

Expected device response should include the Parakeet backend and GPU selection:

```json
{
  "requested_device": "cuda:0",
  "requested_torch_dtype": "float16",
  "requested_backend": "direct-tdt",
  "cuda_available": true,
  "selected_device": 0
}
```

By default the API uses CUDA automatically when `torch.cuda.is_available()` is true.
You can force a device with `ASR_DEVICE`:

```bat
set ASR_DEVICE=cuda:0
python -m uvicorn asr.asr_api:app --host 0.0.0.0 --port 8001
```

Use `set ASR_DEVICE=cpu` to force CPU.

Transcribe an MP3 file:

```bat
curl -v -F "file=@test_clip.mp3" http://localhost:8001/asr
```

Expected JSON response:

```json
{
  "transcription": "transcribed text",
  "duration": "1.234"
}
```

To download one known YCSEP clip for a smoke test:

```bat
curl --ssl-no-revoke -L -G "https://ycsep-fastapi-viewer-ycsep-test.2.rahtiapp.fi/clip" --data-urlencode "url=https://a3s.fi/swift/v1/YCSEP_v2/20210625--YUlPy8W5gtM--Should%20You%20Check%20Your%20Sperm%EF%BC%9F%20%EF%BD%9C%20The%20Daily%20Ketchup%20Podcast.wav" --data-urlencode "start=0.000" --data-urlencode "end=5.003" --data-urlencode "fmt=mp3" --output test_clip.mp3
```

## Decode YCSEP The Daily Ketchup Subset

With the API running:

```bat
python asr\ycsep_decode.py --ycsep-csv "data\YCSEP_static.csv" --api-url http://localhost:8001/asr --output asr\TDK_subset.csv --limit 10
```

This creates `asr/TDK_subset.csv`, containing rows from The Daily Ketchup channel and a new `generated_text` column. If a reference transcript column is detected, row-level WER/CER columns are also added.

For a quick local test, keep `--limit` small. Increase it only after the one-file
`curl -F` test succeeds.

If using the YCSEP viewer CSV for debugging direct `audio_url` values:

```bat
curl --ssl-no-revoke -L -G "https://ycsep-fastapi-viewer-ycsep-test.2.rahtiapp.fi/download/csv" --data-urlencode "channels=The_Daily_Ketchup_Podcast" --output data\YCSEP_TDK.csv
python asr\ycsep_decode.py --ycsep-csv "data\YCSEP_TDK.csv" --api-url http://localhost:8001/asr --output asr\TDK_subset.csv --limit 10
```

## Docker

Build and run the ASR service:

```bash
docker compose -f asr/docker-compose.yml up --build
```

The compose service is named `asr-api` and exposes `http://localhost:8001`.
For Docker GPU inference, install NVIDIA Container Toolkit and uncomment `gpus: all`
in `asr/docker-compose.yml`.

## Fine-Tuning Preparation

The notebooks are:

- `asr-train/ycsep-train-3a.ipynb` - prepared fine-tuning notebook for `parakeet-tdt-0.6b-v3-ycsep`, excluding all The Daily Ketchup clips from training and validation.
- `asr-train/ycsep-train-3b.ipynb` - prepared evaluation notebook that loads the fine-tuned model, transcribes `TDK_subset.csv`, writes `generated_text_ft`, and reports WER/CER.

The fine-tuning cells have not been executed.
