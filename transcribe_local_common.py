"""Shared local inference and CSV checkpointing for Nepali ASR models."""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path
from typing import Any


SUPPORTED_EXTENSIONS = {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".webm", ".mp4", ".mpeg", ".mpga"}
FIELDS = ("filename", "transcript", "status", "error")
_DLL_DIRECTORY_HANDLES: list[Any] = []


def add_nvidia_cublas_dll_directory() -> None:
    """Expose the optional NVIDIA PyPI cuBLAS wheel to Windows DLL loading."""
    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return
    try:
        import nvidia.cublas
    except ImportError:
        return

    for package_path in nvidia.cublas.__path__:
        dll_directory = Path(package_path) / "bin"
        if dll_directory.is_dir():
            dll_path = str(dll_directory)
            current_path = os.environ.get("PATH", "")
            if dll_path.lower() not in {entry.lower() for entry in current_path.split(os.pathsep)}:
                os.environ["PATH"] = dll_path + os.pathsep + current_path
            _DLL_DIRECTORY_HANDLES.append(os.add_dll_directory(str(dll_directory)))


def read_results(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return {
            row["filename"]: row
            for row in csv.DictReader(handle)
            if row.get("filename")
        }


def write_results(path: Path, rows: dict[str, dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for filename in sorted(rows):
            writer.writerow({field: rows[filename].get(field, "") for field in FIELDS})
    # Windows can briefly deny replacing a file while antivirus/indexing software
    # scans it. Excel also holds a lock for as long as the CSV is open.
    for attempt in range(6):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 5:
                raise PermissionError(
                    f"Cannot update {path}. Close the CSV in Excel or any other app, "
                    f"then rerun the command; completed clips will be skipped. "
                    f"The latest checkpoint is preserved at {temporary}."
                )
            time.sleep(0.25 * (attempt + 1))


def read_audio_16khz_mono(path: Path):
    """Decode supported files with PyAV and return a float32 mono waveform."""
    import av
    import numpy as np

    audio_frames: list[Any] = []
    with av.open(str(path)) as container:
        if not container.streams.audio:
            raise ValueError("No audio stream found")
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=16000)
        for frame in container.decode(audio=0):
            converted = resampler.resample(frame)
            if converted is None:
                continue
            if not isinstance(converted, list):
                converted = [converted]
            audio_frames.extend(converted)
        tail = resampler.resample(None)
        if tail is not None:
            if not isinstance(tail, list):
                tail = [tail]
            audio_frames.extend(tail)

    if not audio_frames:
        raise ValueError("Audio stream was empty")
    return np.concatenate([frame.to_ndarray().reshape(-1) for frame in audio_frames]).astype(np.float32)


def load_transcriber(
    model_id: str,
    device: str,
    language: str | None = None,
    architecture: str = "seq2seq",
    backend: str = "transformers",
):
    if backend == "faster-whisper":
        add_nvidia_cublas_dll_directory()
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError(
                "faster-whisper is required for this CTranslate2 checkpoint. "
                "Install it with: python -m pip install -r requirements.txt"
            ) from exc

        # Auto intentionally selects CPU here: PyTorch's CUDA availability does
        # not guarantee that CTranslate2's separate CUDA libraries are installed.
        if device == "auto":
            device = "cpu"
        compute_type = "int8" if device == "cpu" else "int8_float16"
        print(
            f"Loading {model_id} on {device} with {compute_type} "
            "(first run may download model files)...",
            flush=True,
        )
        model = WhisperModel(model_id, device=device, compute_type=compute_type)

        class FasterWhisperAdapter:
            def __call__(self, inputs: dict[str, Any], generate_kwargs: dict[str, Any] | None = None):
                kwargs = dict(generate_kwargs or {})
                if language and "language" not in kwargs:
                    kwargs["language"] = language
                segments, _info = model.transcribe(inputs["raw"], **kwargs)
                return {"text": "".join(segment.text for segment in segments)}

        return FasterWhisperAdapter()

    if backend != "transformers":
        raise ValueError(f"Unsupported inference backend: {backend}")

    try:
        import torch
        from transformers import AutoModelForCTC, AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
    except ImportError as exc:
        raise RuntimeError(
            "Local ASR dependencies are missing. Install them with: "
            "python -m pip install -r requirements.txt"
        ) from exc

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but PyTorch cannot find a CUDA device")

    device_index = 0 if device == "cuda" else -1
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"Loading {model_id} on {device} (first run may download model files)...", flush=True)

    processor = AutoProcessor.from_pretrained(model_id)
    if architecture == "ctc":
        model = AutoModelForCTC.from_pretrained(model_id, torch_dtype=dtype)
    else:
        model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, torch_dtype=dtype)
    if language:
        # Use the decoder prompt directly. Older Whisper checkpoints ship an English
        # forced_decoder_ids value, and current Transformers rejects combining that
        # legacy field with the newer language/task generate arguments.
        decoder_ids = processor.get_decoder_prompt_ids(language=language, task="transcribe")
        model.generation_config.forced_decoder_ids = decoder_ids
        model.config.forced_decoder_ids = decoder_ids
    return pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        device=device_index,
    )


def main(
    model_id: str,
    default_output: str,
    generate_kwargs: dict[str, Any] | None = None,
    language: str | None = None,
    default_device: str = "auto",
    architecture: str = "seq2seq",
    backend: str = "transformers",
) -> int:
    parser = argparse.ArgumentParser(description=f"Transcribe Nepali audio locally with {model_id}.")
    parser.add_argument("--input-dir", type=Path, default=Path("clips"), help="Folder containing audio clips")
    parser.add_argument("--output", type=Path, default=Path(default_output), help=f"CSV output/checkpoint (default: {default_output})")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default=default_device, help=f"Inference device (default: {default_device})")
    parser.add_argument("--limit", type=int, default=0, help="Process only the first N sorted clips (0 means all)")
    args = parser.parse_args()

    if not args.input_dir.is_dir():
        parser.error(f"Input folder does not exist: {args.input_dir}")
    if args.limit < 0:
        parser.error("--limit must be 0 or a positive integer")
    if args.output.resolve() == Path("transcripts.csv").resolve():
        parser.error("Choose a separate output file so the original transcripts.csv is preserved")

    files = sorted(
        path for path in args.input_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if args.limit:
        files = files[:args.limit]
    if not files:
        parser.error(f"No supported audio files found in {args.input_dir}")

    rows = read_results(args.output)
    pending = [path for path in files if rows.get(str(path), {}).get("status") != "done"]
    print(f"Found {len(files)} audio files; {len(pending)} need transcription.")
    if not pending:
        print(f"All selected files already have successful results in {args.output}.")
        return 0

    try:
        transcriber = load_transcriber(model_id, args.device, language, architecture, backend)
    except Exception as exc:
        print(f"Could not load model: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    failures = 0
    for index, path in enumerate(pending, start=1):
        key = str(path)
        print(f"[{index}/{len(pending)}] {path.name}", flush=True)
        try:
            audio = read_audio_16khz_mono(path)
            inputs = {"raw": audio, "sampling_rate": 16000}
            if generate_kwargs:
                result = transcriber(inputs, generate_kwargs=generate_kwargs)
            else:
                result = transcriber(inputs)
            transcript = str(result.get("text", "")).strip()
            if not transcript:
                raise ValueError("Model returned an empty transcript")
            rows[key] = {
                "filename": key,
                "transcript": transcript,
                "status": "done",
                "error": "",
            }
        except Exception as exc:
            failures += 1
            rows[key] = {
                "filename": key,
                "transcript": "",
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            }
            print(f"  Failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        write_results(args.output, rows)

    successful = sum(1 for path in files if rows.get(str(path), {}).get("status") == "done")
    print(f"Finished. CSV saved to {args.output}. Successful: {successful}; failed this run: {failures}.")
    return 1 if failures else 0
