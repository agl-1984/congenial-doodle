import argparse
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Lock
from time import monotonic

import av
import numpy as np
import sounddevice as sd
import soxr
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QLabel,
    QMessageBox, QPushButton, QTextEdit, QVBoxLayout, QWidget,
)

from algorithms import MODELS, DEFAULT_VOICES, load_speech_models, transcribe

RATE = 16000
BLOCK = RATE // 50


class FileInput:
    def __init__(self, path):
        self.container = av.open(str(path))
        if not self.container.streams.audio:
            self.container.close()
            raise ValueError("The selected file has no audio stream.")
        self.frames = self.container.decode(audio=0)
        self.resampler = av.AudioResampler(format="flt", layout="mono", rate=RATE)
        self.pending = np.empty(0, np.float32)
        self.eof = False

    def read(self, count):
        while len(self.pending) < count and not self.eof:
            frame = next(self.frames, None)
            self.eof = frame is None
            for converted in self.resampler.resample(frame):
                self.pending = np.concatenate((self.pending, converted.to_ndarray().ravel()))
        result = self.pending[:count]
        self.pending = self.pending[count:]
        return result

    def close(self):
        self.container.close()


class Microphone:
    def __init__(self):
        self.blocks = SimpleQueue()
        rate = int(sd.query_devices(kind="input")["default_samplerate"])
        self.resampler = soxr.ResampleStream(rate, RATE, 1, dtype="float32")
        self.stream = sd.InputStream(
            samplerate=rate, channels=1, dtype="float32", blocksize=rate // 50,
            callback=lambda data, frames, timing, status: self.blocks.put(data[:, 0].copy()),
        )

    def read(self):
        blocks = []
        while not self.blocks.empty():
            blocks.append(self.blocks.get_nowait())
        if not blocks:
            return np.empty(0, np.float32)
        return self.resampler.resample_chunk(np.concatenate(blocks))

    def close(self):
        self.stream.close()


class Phrases:
    def __init__(self):
        self.pending = np.empty(0, np.float32)
        self.lead = deque(maxlen=10)
        self.speech = []
        self.quiet = 0

    def feed(self, samples):
        self.pending = np.concatenate((self.pending, samples))
        while len(self.pending) >= BLOCK:
            block = self.pending[:BLOCK]
            self.pending = self.pending[BLOCK:]
            loud = np.mean(block * block) > 0.008 ** 2
            if not self.speech and not loud:
                self.lead.append(block)
                continue
            if not self.speech:
                self.speech.extend(self.lead)
                self.lead.clear()
            self.speech.append(block)
            self.quiet = 0 if loud else self.quiet + 1
            if self.quiet >= 12:
                yield self.finish()
            elif len(self.speech) >= 200:
                energy = [np.mean(part * part) for part in self.speech[-50:]]
                cut = len(self.speech) - 50 + int(np.argmin(energy)) + 1
                yield np.concatenate(self.speech[:cut])
                self.speech = self.speech[cut:]

    def finish(self):
        samples = np.concatenate(self.speech)
        self.speech.clear()
        self.quiet = 0
        return samples

    def flush(self):
        if self.speech or np.any(np.abs(self.pending) > 0.008):
            self.speech.append(self.pending)
            self.pending = np.empty(0, np.float32)
            return self.finish()
        return None


class Playback:
    def __init__(self):
        self.lock = Lock()
        self.pending = deque()
        self.played = SimpleQueue()
        self.size = 0
        self.started = False

    def append(self, pcm):
        with self.lock:
            self.pending.append(pcm)
            self.size += len(pcm)

    def consume(self, count):
        data = bytearray()
        with self.lock:
            while self.pending and len(data) < count:
                chunk = self.pending.popleft()
                take = min(len(chunk), count - len(data))
                data.extend(chunk[:take])
                if take < len(chunk):
                    self.pending.appendleft(chunk[take:])
            self.size -= len(data)
            if data:
                self.started = True
            data.extend(bytes(count - len(data)))
            if self.started:
                self.played.put(bytes(data))
        return data

class Waveform(QWidget):
    def __init__(self, color):
        super().__init__()
        self.color = QColor(color)
        self.setMinimumHeight(100)
        self.reset(RATE)

    def reset(self, rate):
        self.rate = rate
        self.total = 0
        self.samples = np.zeros(8 * rate, np.float32)
        self.update()

    def add(self, data):
        self.total += len(data)
        data = data[-len(self.samples):]
        if len(data):
            self.samples[:-len(data)] = self.samples[len(data):]
            self.samples[-len(data):] = data
            self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#101f2c"))
        center = self.height() // 2
        painter.setPen(QColor("#405467"))
        painter.drawLine(0, center, self.width(), center)
        painter.setPen(QPen(self.color, 1))
        width = max(1, self.width())
        stride = max(1, len(self.samples) // width)
        peaks = np.abs(self.samples[-stride * width:]).reshape(-1, stride).max(axis=1)
        for x, peak in enumerate(peaks):
            height = int(min(1, peak) * (center - 3))
            if height:
                painter.drawLine(x, center - height, x, center + height)


class GigaRecognizer:
    def __init__(self):
        import torch
        import os
        os.environ.setdefault("HF_MODULES_CACHE", str(MODELS.parent / ".tools" / "modules"))
        from transformers import AutoModel
        torch.set_num_threads(4)
        self.model = AutoModel.from_pretrained(
            str(MODELS / "gigaam"), trust_remote_code=True, local_files_only=True,
            device="cpu", fp16_encoder=False,
        ).eval()

    def new_stream(self, language):
        return self.model.create_stream(future_context_ms=320, language=language, word_timestamps=True)


def load_selected(language, model):
    if model != "asr" and not (MODELS / model).is_dir():
        raise ValueError("Install the comparison models with ./setup.sh --compare")
    if model == "gigaam":
        from piper import PiperVoice
        return GigaRecognizer(), PiperVoice.load(str(DEFAULT_VOICES[language]))
    return load_speech_models(asr_dir=MODELS / model, language=language)


def recognize(recognizer, language, samples, texts, timings, live=None, final=False):
    started = monotonic()
    if live is None:
        text, _ = transcribe(recognizer, samples, language, beam_size=5)
    else:
        import torch
        with torch.inference_mode():
            text = live.transcribe_partial(torch.from_numpy(samples))["e2e"].text if len(samples) else ""
            if final:
                text += live.flush()["e2e"].text
    if len(samples):
        timings.put((monotonic() - started, len(samples) / RATE))
    if text.strip():
        texts.put(text.strip())


def synthesize(voice, text, playback):
    for part in voice.synthesize(text):
        samples = soxr.resample(part.audio_float_array, part.sample_rate, RATE)
        playback.append(pcm16(samples))


def pcm16(samples):
    return np.clip(samples * 32768, -32768, 32767).astype(np.int16).tobytes()


def clock(seconds):
    return f"{int(seconds // 60):02d}:{seconds % 60:04.1f}"


class Window(QWidget):
    def __init__(self, path=None, language="en", silent=False, filtered=True):
        super().__init__()
        self.setWindowTitle("Speech playground")
        self.resize(820, 620)
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.tts_pool = ThreadPoolExecutor(max_workers=1)
        self.tts_jobs = deque()
        self.models = None
        self.loaded_language = None
        self.loaded_model = None
        self.source = self.output = self.job = None
        self.path = path
        self.state = "ready"
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(20)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 18, 22, 18)
        layout.setSpacing(12)
        controls = QHBoxLayout()
        layout.addLayout(controls)
        self.file = QPushButton("Open audio…")
        self.file.clicked.connect(self.open_file)
        self.mic = QPushButton("Microphone")
        self.mic.clicked.connect(lambda: self.select(None))
        self.language = QComboBox()
        for code, name in (("en", "English"), ("ru", "Russian")):
            self.language.addItem(name, code)
        self.language.setCurrentIndex(self.language.findData(language))
        self.model = QComboBox()
        for name, key in (("Whisper base", "asr"), ("Whisper turbo", "turbo"), ("GigaAM v4 · 320 ms", "gigaam")):
            self.model.addItem(name, key)
        self.model.setAccessibleName("Speech recognition model")
        self.silent = QCheckBox("Mute output")
        self.silent.setChecked(silent)
        self.filter = QCheckBox("STT → TTS")
        self.filter.setChecked(filtered)
        self.filter.toggled.connect(self.switch_filter)
        self.play = QPushButton("Play")
        self.play.clicked.connect(self.toggle)
        self.stop = QPushButton("Reset")
        self.stop.clicked.connect(self.reset)
        for widget in (self.file, self.mic, self.language, self.model, self.filter, self.silent):
            controls.addWidget(widget)
        controls.addStretch()
        controls.addWidget(self.stop)
        controls.addWidget(self.play)
        self.source_label = QLabel()
        self.status = QLabel()
        layout.addWidget(self.source_label)
        self.input_label = QLabel()
        self.output_label = QLabel()
        self.input = Waveform("#5ed5ca")
        self.output_wave = Waveform("#f4b762")
        self.text = QTextEdit()
        self.text.setReadOnly(True)
        self.text.setAcceptRichText(False)
        self.text.setPlaceholderText("Recognized speech will appear here.")
        layout.addWidget(self.input_label)
        layout.addWidget(self.input, 1)
        layout.addWidget(QLabel("Transcript"))
        layout.addWidget(self.text, 2)
        layout.addWidget(self.output_label)
        layout.addWidget(self.output_wave, 1)
        self.speed = QLabel()
        layout.addWidget(self.speed)
        layout.addWidget(self.status)
        self.setStyleSheet("""
            QWidget { background: #172534; color: #e4edf5; font-size: 14px; }
            QPushButton, QComboBox { background: #304357; padding: 8px; border-radius: 5px; }
            QPushButton:hover { background: #425b74; }
            QPushButton:disabled, QComboBox:disabled { color: #8293a5; }
            QTextEdit { background: #101f2c; padding: 10px; border: 0; font-size: 17px; }
        """)
        self.play.setStyleSheet("background: #5ed5ca; color: #102837; min-width: 76px;")
        self.select(path)

    def open_file(self):
        name, _ = QFileDialog.getOpenFileName(self, "Open audio", "", "Audio (*.wav *.flac *.mp3 *.m4a *.ogg);;All files (*)")
        if name:
            self.select(Path(name))

    def select(self, path):
        self.path = path
        self.source_label.setText(str(path) if path else "Default microphone")
        self.reset()

    def reset(self):
        if self.source:
            self.source.close()
        if self.output:
            self.output.close()
        self.source = self.output = None
        self.clear_pending()
        self.input.reset(RATE)
        self.output_wave.reset(RATE)
        self.text.clear()
        self.set_state("ready")
        self.display()

    def clear_pending(self):
        while self.tts_jobs:
            self.tts_jobs.popleft().cancel()
        if self.job:
            self.job.cancel()
        self.job = None
        self.live = None
        self.live_pending = np.empty(0, np.float32)
        self.live_final = False
        self.speech_text = ""
        self.last_text_at = 0.0
        self.timings = SimpleQueue()
        self.speed.clear()
        self.phrases = Phrases()
        self.queue = deque()
        self.texts = SimpleQueue()
        self.playback = Playback()

    def switch_filter(self, enabled):
        if self.state in ("ready", "ended"):
            return
        try:
            if self.state == "loading":
                self.clear_pending()
                self.open_streams()
                return
            if self.output and self.state != "paused":
                self.output.abort()
            self.clear_pending()
            if self.output and self.state != "paused":
                self.output.start()
            if enabled and (self.loaded_language, self.loaded_model) != (self.language.currentData(), self.model.currentData()):
                self.job = self.pool.submit(load_selected, self.language.currentData(), self.model.currentData())
            self.display()
        except Exception as error:
            self.fail(error)

    def set_state(self, state):
        self.state = state
        idle = state in ("ready", "ended")
        for widget in (self.language, self.model, self.silent, self.mic, self.file):
            widget.setEnabled(idle)
        self.play.setEnabled(state != "loading")
        self.filter.setEnabled(state != "draining" and not (
            state == "paused" and self.resume_state == "draining"
        ))
        self.play.setText({"running": "Pause", "draining": "Pause", "ended": "Replay"}.get(state, "Play"))
        self.status.setText({
            "ready": "Ready", "loading": "Loading speech models…", "paused": "Paused",
            "running": "Streaming", "draining": "Finishing output…", "ended": "End of file",
        }[state])

    def toggle(self):
        try:
            if self.state in ("running", "draining"):
                self.resume_state = self.state
                if isinstance(self.source, Microphone):
                    self.source.stream.stop()
                if self.output:
                    self.output.stop()
                self.set_state("paused")
            elif self.state == "paused":
                self.start(self.resume_state)
            else:
                self.reset()
                self.set_state("loading")
                language = self.language.currentData()
                if not self.filter.isChecked() or (self.loaded_language, self.loaded_model) == (language, self.model.currentData()):
                    self.open_streams()
                else:
                    self.job = self.pool.submit(load_selected, language, self.model.currentData())
        except Exception as error:
            self.fail(error)

    def open_streams(self):
        self.source = FileInput(self.path) if self.path else Microphone()
        if not self.silent.isChecked():
            self.output = sd.RawOutputStream(
                samplerate=RATE, channels=1, dtype="int16",
                callback=self.play_audio,
            )
        self.start("running")

    def play_audio(self, output, frames, timing, status):
        output[:] = self.playback.consume(frames * 2)

    def start(self, state):
        if self.output:
            self.output.start()
        if isinstance(self.source, Microphone):
            self.source.stream.start()
        self.started = monotonic()
        self.input_offset = self.input.total
        self.output_offset = 0
        self.set_state(state)

    def fail(self, error):
        self.reset()
        QMessageBox.warning(self, "Speech playground", str(error))

    def tick(self):
        try:
            if self.state == "loading" and self.job and self.job.done():
                self.models = self.job.result()
                self.loaded_language = self.language.currentData()
                self.loaded_model = self.model.currentData()
                self.job = None
                self.open_streams()
            if self.state not in ("running", "draining"):
                return
            self.advance()
        except Exception as error:
            self.fail(error)

    def advance(self):
        elapsed = monotonic() - self.started
        if self.state == "running":
            if isinstance(self.source, FileInput):
                count = int(elapsed * RATE) + self.input_offset - self.input.total
                samples = self.source.read(max(0, count))
            else:
                samples = self.source.read()
            self.input.add(samples)
            if self.filter.isChecked():
                if self.model.currentData() == "gigaam":
                    self.live_pending = np.concatenate((self.live_pending, samples))
                    while len(self.live_pending) >= 5120:
                        self.queue.append(self.live_pending[:5120])
                        self.live_pending = self.live_pending[5120:]
                else:
                    self.queue.extend(self.phrases.feed(samples))
            elif len(samples):
                self.playback.append(pcm16(samples))
            if isinstance(self.source, FileInput) and self.source.eof and not len(self.source.pending):
                tail = self.phrases.flush() if self.filter.isChecked() else None
                if self.filter.isChecked() and self.model.currentData() == "gigaam":
                    self.live_final = True
                    tail = self.live_pending
                if tail is not None:
                    self.queue.append(tail)
                self.set_state("draining")

        if self.job and self.job.done():
            result = self.job.result()
            if result is not None:
                self.models = result
                self.loaded_language = self.language.currentData()
                self.loaded_model = self.model.currentData()
            self.job = None
        if self.queue and not self.job:
            if self.loaded_model == "gigaam" and self.live is None:
                self.live = self.models[0].new_stream(self.loaded_language)
            self.job = self.pool.submit(
                recognize, self.models[0], self.loaded_language, self.queue.popleft(),
                self.texts, self.timings, self.live, self.live_final and not self.queue,
            )
        while not self.timings.empty():
            elapsed_stt, duration = self.timings.get_nowait()
            slow = elapsed_stt > duration
            self.speed.setStyleSheet("color: #ffc469" if slow else "")
            self.speed.setText(f"STT {elapsed_stt:.2f} s / {duration:.2f} s audio"
                               + ("  ·  Slower than real time" if slow else ""))
        while not self.texts.empty():
            text = self.texts.get_nowait()
            self.last_text_at = monotonic()
            self.speech_text = (self.speech_text + " " + text).strip()
            self.text.moveCursor(self.text.textCursor().MoveOperation.End)
            self.text.insertPlainText(text + (" " if self.live else "\n"))
            self.text.ensureCursorVisible()
        final = self.state == "draining" and not self.queue and not self.job
        if self.speech_text and (not self.live or final or len(self.speech_text.split()) >= 6
                                 or monotonic() - self.last_text_at >= 0.65
                                 or self.speech_text.endswith((".", "!", "?"))):
            self.tts_jobs.append(self.tts_pool.submit(synthesize, self.models[1], self.speech_text, self.playback))
            self.speech_text = ""
        while self.tts_jobs and self.tts_jobs[0].done():
            self.tts_jobs.popleft().result()
        if not self.output:
            target = int(elapsed * RATE)
            self.playback.consume((target - self.output_offset) * 2)
            self.output_offset = target
        while not self.playback.played.empty():
            data = self.playback.played.get_nowait()
            self.output_wave.add(np.frombuffer(data, np.int16).astype(np.float32) / 32768)
        self.display()
        if (self.state == "draining" and not self.queue and not self.job
                and not self.tts_jobs and not self.playback.size and self.playback.played.empty()):
            if self.output:
                self.output.stop()
                self.output.close()
                self.output = None
            self.source.close()
            self.source = None
            self.set_state("ended")

    def display(self):
        self.input_label.setText(f"Input   {clock(self.input.total / RATE)}")
        self.output_label.setText(f"Output   {clock(self.output_wave.total / self.output_wave.rate)}")
        if self.state in ("running", "draining"):
            queued = self.playback.size / (2 * RATE)
            mode = "STT → TTS" if self.filter.isChecked() else "Direct audio"
            status = "Streaming" if self.state == "running" else "Finishing output"
            self.status.setText(f"{status}   ·   {mode}   ·   {queued:.1f} s of audio queued")

    def closeEvent(self, event):
        self.timer.stop()
        self.reset()
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.tts_pool.shutdown(wait=False, cancel_futures=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("file", nargs="?", type=Path)
    parser.add_argument("--language", choices=DEFAULT_VOICES, default="en")
    parser.add_argument("--mute", action="store_true")
    parser.add_argument("--no-filter", action="store_true", help="start with direct audio")
    args = parser.parse_args()
    app = QApplication(sys.argv[:1])
    window = Window(args.file, args.language, args.mute, not args.no_filter)
    window.show()
    sys.exit(app.exec())
