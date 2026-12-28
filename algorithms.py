import importlib
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import wave
from collections.abc import Callable
from hashlib import file_digest
from pathlib import Path
from time import perf_counter

Converter = Callable[[Path, Path], dict[str, float] | None]
COMMAND_TOKEN = re.compile(r"(\{input\}|\{output\})")


def sha256(path: Path) -> str:
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def identity() -> Converter:
    def convert(source: Path, output: Path) -> None:
        shutil.copyfile(source, output)

    return convert


def command(argv: list[str]) -> Converter:
    if (
        not isinstance(argv, list)
        or not argv
        or not all(isinstance(arg, str) for arg in argv)
        or not all(any(token in arg for arg in argv) for token in ("{input}", "{output}"))
    ):
        raise ValueError("command requires an argv list containing {input} and {output}")

    def convert(source: Path, output: Path) -> None:
        paths = {"{input}": str(source), "{output}": str(output)}
        arguments = [
            "".join(paths.get(part, part) for part in COMMAND_TOKEN.split(arg))
            for arg in argv
        ]
        subprocess.run(arguments, check=True, stdin=subprocess.DEVNULL)

    return convert


MODELS = Path(__file__).resolve().parent / "models"
DEFAULT_VOICES = {
    "en": MODELS / "piper/en/en_US/ljspeech/medium/en_US-ljspeech-medium.onnx",
    "ru": MODELS / "piper/ru/ru_RU/irina/medium/ru_RU-irina-medium.onnx",
}
ASR_FILES = ("config.json", "model.bin", "tokenizer.json", "vocabulary.txt")


def download_models() -> None:
    from huggingface_hub import hf_hub_download

    piper = MODELS / "piper"
    voices = [path.relative_to(piper).as_posix() for path in DEFAULT_VOICES.values()]
    for repo, directory, files in (
        ("Systran/faster-whisper-base", MODELS / "asr", ASR_FILES),
        ("rhasspy/piper-voices", piper, voices + [f"{voice}.json" for voice in voices]),
    ):
        for filename in files:
            path = directory / filename
            if path.is_file() and path.stat().st_size:
                continue
            print(f"Downloading {repo}/{filename}", flush=True)
            hf_hub_download(repo, filename, local_dir=directory, force_download=True)


def download_comparison_models():
    from huggingface_hub import snapshot_download

    for repo, revision, folder, patterns in (
        ("mobiuslabsgmbh/faster-whisper-large-v3-turbo", "0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf",
         "turbo", ["*.json", "model.bin"]),
        ("ai-sage/GigaAM-v4", "180301a192bb45bc2b2ca122e0d4aab24ffe7a96",
         "gigaam", ["*.json", "*.model", "*.safetensors", "modeling_gigaam.py"]),
    ):
        snapshot_download(repo, revision=revision, local_dir=MODELS / folder, allow_patterns=patterns)


def load_speech_models(
    asr_dir: str | Path = MODELS / "asr",
    voice: str | Path | None = None,
    language: str = "en",
    cpu_threads: int = 4,
) -> tuple:
    asr = Path(asr_dir)
    if voice is None:
        if language not in DEFAULT_VOICES:
            raise ValueError(f"Specify a Piper voice for language {language!r}")
        voice = DEFAULT_VOICES[language]
    voice_path = Path(voice)
    required = [
        asr / name for name in ASR_FILES if name != "vocabulary.txt" or not (asr / "vocabulary.json").is_file()
    ] + [voice_path, Path(f"{voice_path}.json")]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise ValueError("Missing local model files: " + ", ".join(missing))
    os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        from faster_whisper import WhisperModel
        from piper import PiperVoice
    except ImportError as error:
        raise ValueError("Install faster-whisper and piper-tts to use whisper-piper") from error

    recognizer = WhisperModel(
        str(asr), device="cpu", compute_type="int8",
        cpu_threads=cpu_threads, local_files_only=True,
    )
    synthesizer = PiperVoice.load(str(voice_path))
    return recognizer, synthesizer


def transcribe(recognizer, source, language: str, beam_size: int = 1) -> tuple[str, float]:
    segments, info = recognizer.transcribe(
        source, language=language, task="transcribe", beam_size=beam_size,
        vad_filter=True, condition_on_previous_text=False,
    )
    text = " ".join(text for segment in segments if (text := segment.text.strip()))
    return text, info.duration


def whisper_piper(
    asr_dir: str | Path = MODELS / "asr",
    voice: str | Path | None = None,
    language: str = "en",
    cpu_threads: int = 4,
) -> Converter:
    recognizer, synthesizer = load_speech_models(asr_dir, voice, language, cpu_threads)

    def convert(source: Path, output: Path) -> dict[str, float]:
        started = perf_counter()
        transcript, duration = transcribe(recognizer, str(source), language)
        recognized = perf_counter()
        if not transcript:
            raise ValueError("No usable speech detected")
        with wave.open(str(output), "wb") as audio:
            synthesizer.synthesize_wav(transcript, audio)
        return {
            "input_seconds": duration,
            "asr_seconds": recognized - started,
            "tts_seconds": perf_counter() - recognized,
        }

    return convert


def load(spec: str, options: dict) -> tuple[Converter, dict]:
    builtins = {"identity": identity, "command": command, "whisper-piper": whisper_piper}
    record = {"spec": spec, "options": options}
    if spec in builtins:
        factory = builtins[spec]
    else:
        location, separator, name = spec.rpartition(":")
        if not separator or not location or not name:
            raise ValueError("Use identity, command, whisper-piper, module:factory, or script.py:factory")
        if location.endswith(".py"):
            path = Path(location).resolve(strict=True)
            digest = sha256(path)
            module_spec = importlib.util.spec_from_file_location(f"_algorithm_{digest}", path)
            module = importlib.util.module_from_spec(module_spec)
            sys.modules[module_spec.name] = module
            module_spec.loader.exec_module(module)
            record["script_sha256"] = digest
        else:
            module = importlib.import_module(location)
        factory = getattr(module, name)

    converter = factory(**options)
    if not callable(converter):
        raise ValueError(f"{spec} must construct a callable converter")
    return converter, record
