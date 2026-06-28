"""Decode The Daily Ketchup clips from YCSEP through the local ASR API."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path
from typing import Iterable
from urllib.parse import unquote, urlencode, urlparse, urlunparse

import pandas as pd
import requests
from jiwer import cer, wer
from tqdm import tqdm

CHANNEL_NAME = "The_Daily_Ketchup_Podcast"
YCSEP_VIEWER_BASE_URL = "https://ycsep-fastapi-viewer-ycsep-test.2.rahtiapp.fi"
DOWNLOAD_HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; parakeet-ycsep-decode/1.0)",
    "Accept": "audio/*,*/*",
}


def find_column(columns: Iterable[str], candidates: Iterable[str]) -> str:
    lower_to_original = {column.lower(): column for column in columns}
    for candidate in candidates:
        if candidate.lower() in lower_to_original:
            return lower_to_original[candidate.lower()]
    raise ValueError(f"Could not find any of these columns: {', '.join(candidates)}")


def optional_column(columns: Iterable[str], candidates: Iterable[str]) -> str | None:
    try:
        return find_column(columns, candidates)
    except ValueError:
        return None


def _download_audio(url: str, local_path: Path) -> None:
    """Download an audio URL, retrying once with a decoded URL variant."""

    urls = [url]
    decoded_url = unquote(url)
    if decoded_url != url:
        urls.append(decoded_url)

    last_error: Exception | None = None
    for candidate_url in urls:
        try:
            with requests.get(candidate_url, headers=DOWNLOAD_HEADERS, stream=True, timeout=120) as response:
                response.raise_for_status()
                with local_path.open("wb") as handle:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            handle.write(chunk)
                return
        except requests.RequestException as exc:
            last_error = exc

    raise RuntimeError(f"Failed to download audio URL after retries: {last_error}") from last_error


def _ycsep_clip_url(audio_url: str) -> str | None:
    """Convert YCSEP audio_url with #t=start,end into the service's clip endpoint."""

    parsed = urlparse(audio_url)
    if not parsed.fragment.startswith("t="):
        return None

    times = parsed.fragment.removeprefix("t=").split(",", maxsplit=1)
    if len(times) != 2:
        return None

    base_audio_url = urlunparse(parsed._replace(fragment=""))
    clip_query = urlencode(
        {
            "url": base_audio_url,
            "start": times[0],
            "end": times[1],
            "fmt": "mp3",
        }
    )
    return f"{YCSEP_VIEWER_BASE_URL}/clip?{clip_query}"


def _ycsep_static_audio_url_to_clip_url(audio_value: str) -> str | None:
    """Convert YCSEP_static.csv viewer /audio URLs into the service's clip endpoint."""

    parsed = urlparse(audio_value)
    if parsed.netloc != urlparse(YCSEP_VIEWER_BASE_URL).netloc or not parsed.path.startswith("/audio/"):
        return None

    clip_id = unquote(Path(parsed.path).name)
    parts = clip_id.split("--", maxsplit=2)
    if len(parts) != 3:
        return None

    source_prefix, video_id, title_and_times = parts
    date_part = source_prefix.rsplit(".", maxsplit=1)[-1]
    try:
        title_part, start_ms_text, end_ms_text = title_and_times.rsplit("_", maxsplit=2)
    except ValueError:
        return None
    if not start_ms_text.isdigit() or not end_ms_text.isdigit():
        return None

    start = int(start_ms_text) / 1000
    end = int(end_ms_text) / 1000
    base_audio_url = f"https://a3s.fi/swift/v1/YCSEP_v2/{date_part}--{video_id}--{title_part}.wav"
    clip_query = urlencode(
        {
            "url": base_audio_url,
            "start": f"{start:.3f}",
            "end": f"{end:.3f}",
            "fmt": "mp3",
        }
    )
    return f"{YCSEP_VIEWER_BASE_URL}/clip?{clip_query}"


def _local_audio_candidates(audio_value: str, base_dir: Path, audio_dir: Path | None) -> Iterable[Path]:
    parsed = urlparse(str(audio_value))
    raw_names = [str(audio_value)]
    if parsed.path:
        raw_names.append(Path(unquote(parsed.path)).name)
        raw_names.append(Path(parsed.path).name)

    roots = [base_dir]
    if audio_dir is not None:
        roots.insert(0, audio_dir)

    suffixes = ["", ".mp3", ".wav", ".m4a", ".flac", ".ogg"]
    for root in roots:
        for raw_name in raw_names:
            name = Path(raw_name).name
            if not name:
                continue
            for suffix in suffixes:
                candidate = root / f"{name}{suffix}"
                if candidate.exists():
                    yield candidate


def materialize_audio(
    audio_value: str,
    base_dir: Path,
    audio_dir: Path | None = None,
) -> tuple[Path, tempfile.TemporaryDirectory[str] | None]:
    """Return a local audio path, downloading URL inputs into a temporary directory."""

    parsed = urlparse(str(audio_value))
    for candidate in _local_audio_candidates(audio_value, base_dir, audio_dir):
        return candidate, None

    if parsed.scheme in {"http", "https"}:
        tmp_dir = tempfile.TemporaryDirectory()
        download_url = (
            _ycsep_clip_url(str(audio_value))
            or _ycsep_static_audio_url_to_clip_url(str(audio_value))
            or str(audio_value)
        )
        suffix = ".mp3" if download_url.startswith(YCSEP_VIEWER_BASE_URL + "/clip?") else Path(parsed.path).suffix or ".mp3"
        local_path = Path(tmp_dir.name) / f"ycsep_audio{suffix}"
        _download_audio(download_url, local_path)
        return local_path, tmp_dir

    local_path = Path(str(audio_value))
    if not local_path.is_absolute():
        local_path = base_dir / local_path
    return local_path, None


def transcribe_file(api_url: str, audio_path: Path) -> str:
    with audio_path.open("rb") as handle:
        response = requests.post(
            api_url,
            files={"file": (audio_path.name, handle, "audio/mpeg")},
            timeout=600,
        )
    response.raise_for_status()
    return str(response.json()["transcription"])


def decode_subset(
    ycsep_csv: Path,
    api_url: str,
    output: Path,
    fail_fast: bool = False,
    limit: int | None = None,
    sample_size: int | None = None,
    random_state: int = 42,
    audio_dir: Path | None = None,
) -> pd.DataFrame:
    df = pd.read_csv(ycsep_csv)
    channel_col = find_column(df.columns, ["channel", "channel_name", "youtube_channel", "uploader"])
    audio_col = find_column(df.columns, ["audio_url", "audio"])
    reference_col = optional_column(
        df.columns,
        ["text", "transcript", "transcription", "sentence", "reference_text"],
    )

    subset = df[df[channel_col].astype(str).str.casefold() == CHANNEL_NAME.casefold()].copy()
    if subset.empty:
        raise ValueError(f"No rows found for channel {CHANNEL_NAME!r} in column {channel_col!r}.")
    if sample_size is not None:
        subset = subset.sample(n=min(sample_size, len(subset)), random_state=random_state).copy()
    if limit is not None:
        subset = subset.head(limit).copy()

    generated_text: list[str] = []
    errors: list[str] = []
    for audio_value in tqdm(subset[audio_col], desc="Transcribing TDK clips"):
        tmp_dir: tempfile.TemporaryDirectory[str] | None = None
        try:
            audio_path, tmp_dir = materialize_audio(str(audio_value), ycsep_csv.parent, audio_dir=audio_dir)
            generated_text.append(transcribe_file(api_url, audio_path))
            errors.append("")
        except Exception as exc:
            if fail_fast:
                raise
            generated_text.append("")
            errors.append(str(exc))
        finally:
            if tmp_dir is not None:
                tmp_dir.cleanup()

    subset["generated_text"] = generated_text
    subset["asr_error"] = errors

    if reference_col is not None:
        subset["wer_base"] = [
            None if error else wer(str(reference), str(prediction))
            for reference, prediction, error in zip(subset[reference_col], subset["generated_text"], subset["asr_error"])
        ]
        subset["cer_base"] = [
            None if error else cer(str(reference), str(prediction))
            for reference, prediction, error in zip(subset[reference_col], subset["generated_text"], subset["asr_error"])
        ]

    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        subset.to_csv(output, index=False)
    except PermissionError:
        fallback_output = output.with_name(f"{output.stem}_new{output.suffix}")
        subset.to_csv(fallback_output, index=False)
        print(f"Could not write {output}; wrote {fallback_output} instead.")
    return subset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ycsep-csv", type=Path, required=True, help="Path to YCSEP_static.csv.")
    parser.add_argument("--api-url", default="http://localhost:8001/asr", help="ASR API URL.")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("TDK_subset.csv"))
    parser.add_argument("--fail-fast", action="store_true", help="Stop immediately when a row fails.")
    parser.add_argument("--limit", type=int, help="Transcribe only the first N matching TDK rows.")
    parser.add_argument("--sample-size", type=int, help="Randomly sample N matching TDK rows before applying --limit.")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed for --sample-size.")
    parser.add_argument("--audio-dir", type=Path, help="Optional directory containing locally downloaded audio files.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = decode_subset(
        args.ycsep_csv,
        args.api_url,
        args.output,
        fail_fast=args.fail_fast,
        limit=args.limit,
        sample_size=args.sample_size,
        random_state=args.random_state,
        audio_dir=args.audio_dir,
    )
    print(f"Wrote {len(result)} rows to {args.output}")
    if "asr_error" in result.columns:
        print(f"Successful transcriptions: {(result['asr_error'] == '').sum()}/{len(result)}")
        print(f"Failed transcriptions: {(result['asr_error'] != '').sum()}/{len(result)}")
    if "wer_base" in result.columns:
        print(f"Mean WER: {result['wer_base'].mean():.4f}")
        print(f"Mean CER: {result['cer_base'].mean():.4f}")


if __name__ == "__main__":
    main()
