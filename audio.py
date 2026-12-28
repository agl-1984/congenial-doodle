import shutil
import subprocess
import sys
import wave
from pathlib import Path


def wav_metadata(path: Path, *, verify: bool = False) -> dict:
    with wave.open(str(path), "rb") as audio:
        frames = audio.getnframes()
        rate = audio.getframerate()
        channels = audio.getnchannels()
        sample_width = audio.getsampwidth()
        if not frames:
            raise ValueError("WAV contains no audio frames")
        if rate <= 0:
            raise ValueError("WAV has an invalid sample rate")
        if verify:
            remaining = frames
            while remaining:
                count = min(remaining, 65536)
                if len(audio.readframes(count)) != count * channels * sample_width:
                    raise ValueError("WAV audio data is truncated")
                remaining -= count
    return {
        "frames": frames,
        "sample_rate": rate,
        "channels": channels,
        "sample_width_bytes": sample_width,
        "seconds": frames / rate,
    }


def playback_command(player: str | None) -> list[str]:
    if player:
        executable = shutil.which(player)
        if executable:
            return [executable]
        raise ValueError(f"Player executable not found: {player}")
    if sys.platform == "darwin" and shutil.which("afplay"):
        return ["afplay"]
    if shutil.which("ffplay"):
        return ["ffplay", "-nodisp", "-autoexit", "-loglevel", "error"]
    if shutil.which("aplay"):
        return ["aplay", "-q"]
    if sys.platform == "win32":
        return [
            sys.executable, "-c",
            "import sys, winsound\n"
            "winsound.PlaySound(sys.argv[1], winsound.SND_FILENAME | winsound.SND_NODEFAULT)",
        ]
    raise ValueError("No audio player found. Install ffplay or specify --player.")


def play(command: list[str], path: Path) -> None:
    subprocess.run([*command, str(path)], check=True, stdin=subprocess.DEVNULL)
