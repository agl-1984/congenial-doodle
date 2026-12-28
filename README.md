# PTG voice playground

Run these commands from this directory with Python 3.11 or newer. The harness,
WAV identity baseline, and script runner use the standard library.

```sh
# Save one clip and play it through your headphones.
python3 playground.py run --file "samples/voice.wav" --algorithm identity \
  --output-dir runs --run-name one-clip --headphones

# Save a repeatable baseline for a folder, including subfolders.
python3 playground.py run --folder samples --mask '**/*.wav' --algorithm identity \
  --output-dir runs --run-name baseline

# Play without saving a run.
python3 playground.py run --file "samples/voice.wav" --algorithm identity --headphones
```

Select your headphones as the system's default audio output before using
`--headphones`. Playback is sequential. The harness uses `afplay` on macOS,
`ffplay` or `aplay` when available, or Windows' built-in WAV playback.
`--player /path/to/player` overrides the player. It receives the WAV path as
its only argument and should return after playback.

`--mask` defaults to `*.wav`. Quote it so Python expands it, and use
`**/*.wav` for recursive matching. Input formats depend on the algorithm.
`identity` accepts PCM WAV. Every algorithm writes PCM WAV readable by
Python's `wave` module. `--mic` is reserved for future capture support.

## Run an experiment

### Existing command or script

Pass an argument list. The harness replaces `{input}` and `{output}` with
absolute paths and runs the command directly. A nonzero exit marks that clip
as failed.

```sh
python3 playground.py run --folder samples --mask '**/*.wav' --algorithm command \
  --options '{"argv":["python3","my_converter.py","{input}","{output}"]}' \
  --output-dir runs --run-name experiment
```

### Python library adapter

Save a factory in a Python file and select it with `path/to/adapter.py:create`.
For installed modules, use `module_name:create`. The factory receives
`--options` as keyword arguments and runs once per experiment, so models can
stay loaded across clips. The returned callable receives two `Path` objects.
Read the source, write the WAV at the requested path, and optionally return
a dictionary of numeric measurements. Raise an exception for a failed clip.

```python
from pathlib import Path
from shutil import copyfile


def create():
    def convert(source: Path, output: Path):
        copyfile(source, output)

    return convert
```

`input_seconds` is the optional metric used for the real-time factor when
the input's duration cannot be read as WAV. Give comparable metrics the same
names and units across adapters.

### Optional local Whisper and Piper baseline

Setup installs the dependencies and downloads missing model files from Hugging Face.
Once downloaded, the models work offline.

```sh
./setup.sh
source ./activate.sh
python playground.py run --folder input/baseline --mask 'en_*.wav' \
  --algorithm whisper-piper --output-dir runs --headphones
```

The default `asr_dir` is `models/asr` under the playground directory. It holds
the multilingual faster-whisper base model for automatic speech recognition.
The `language` option selects both the transcription language and the default
Piper voice. English (`en`, default) uses LJSpeech and Russian (`ru`) uses Irina.
Override `asr_dir` or `voice` with `--options` for custom models.

```sh
python playground.py run --folder input/baseline --mask 'ru_*.wav' \
  --algorithm whisper-piper --options '{"language":"ru"}' --headphones
```

The adapter loads both models from local files, runs them on CPU, and reports
ASR and TTS timings. It keeps the transcript in memory.

## Live speech playground

Run from this directory after setup. Use headphones for microphone input
to avoid feeding the synthesized voice back into the microphone.

```sh
./setup.sh
source ./activate.sh
python stream.py
python stream.py input/baseline/ru_balalaika_train-0.wav --language ru
```

Choose **Open audio** or **Microphone**, select the input language and press
**Play**. Files advance at real time. **Pause** freezes both waveforms and
stops capture and playback. **Play** resumes. At EOF the app finishes the
last phrase and plays the remaining output before offering **Replay**.
**Reset** clears the session. **Mute output** or `--mute` simulates playback
at the same speed without opening a speaker device.

Toggle **STT → TTS** during playback or while paused. With it off, the app
plays the decoded mono input directly at 16 kHz and stops adding transcript
text. Switching discards pending phrases and queued audio from the old mode
and keeps the current input position. Start in direct mode with `--no-filter`.

The waveforms show the last eight seconds. Input time tracks consumed audio.
Output time starts with the first synthesized audio and includes playback gaps.
The transcript appears as each phrase is recognized. Whisper processes chunks
after roughly 240 ms of quiet or a low-energy cut in the fourth second. Recognition and synthesis use separate workers while audio plays. A fallback cut can
split words and introduce recognition errors. The queue indicator shows audio
waiting for playback. The app uses the system default input and output devices.
On Linux, install the system PortAudio library if sounddevice cannot load it.

### Comparing live recognizers

Run `./setup.sh --compare` to install Whisper large-v3-turbo and the pinned
GigaAM-v4 RNN-T model and runtime alongside Whisper base. Select a model
before Play or Replay. Reset lets you change models before the file ends.
GigaAM keeps recognition state across 320 ms packets and uses 320 ms of
future context. The app batches recognized words for Piper.
The STT indicator compares worker processing time with input chunk duration.
Amber means that chunk exceeded real time. Model loading, queueing, synthesis
and sound-device latency are outside this measurement.

## Compare saved runs

```sh
python3 playground.py compare runs/baseline runs/experiment --per-clip
```

Each saved run gets its own subfolder under `--output-dir`. Omit
`--run-name` for an automatically assigned name. Open the WAVs referenced by
each `manifest.json` for paired listening. The manifest records the algorithm
and options, setup and conversion times, input hashes, WAV metadata, plugin
measurements, and per-clip errors. Audio files are under `audio/` in the run
folder, with a separate directory for each relative source filename.

Comparison pairs clips by relative filename and SHA-256 of the input bytes.
It reports changed, unshared, and failed clips separately, and calculates mean
deltas for successful pairs. The real-time factor divides conversion time by
input duration. Conversion timing includes the adapter call and excludes
setup, hashing, WAV validation, and playback. Listen to the paired WAVs to
judge how the voice sounds.

The runner continues after failed clips and exits nonzero if any clip or
playback fails. Completed clips remain available after an interrupted run.
Keep fixtures stable during runs. Use the same input folder and mask, and keep
dependency and model versions fixed when measuring the effect of an algorithm
change.

Run the harness checks with `python3 -m unittest -v`.
