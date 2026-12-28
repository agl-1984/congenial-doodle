import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import playground

PLAYGROUND = Path(__file__).resolve().with_name("playground.py")


def write_wav(path: Path, frames: int = 160) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        audio.writeframes(b"\x00\x00" * frames)


class PlaygroundTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.samples = self.root / "samples"
        self.runs = self.samples / "runs"

    def invoke(self, *args):
        return subprocess.run(
            [sys.executable, "-B", str(PLAYGROUND), *map(str, args)],
            cwd=self.root, capture_output=True, text=True,
        )

    def batch(self, name, algorithm, *args):
        return self.invoke(
            "run", "--folder", self.samples, "--mask", "**/*.wav", "--output-dir",
            self.runs, "--run-name", name, "--algorithm", algorithm, *args,
        )

    def manifest(self, name):
        return json.loads((self.runs / name / "manifest.json").read_text(encoding="utf-8"))

    def test_batch_and_comparison(self):
        first = self.samples / "a" / "same.wav"
        second = self.samples / "b" / "same.wav"
        write_wav(second)
        write_wav(first)
        baseline = self.batch("baseline", "identity")
        self.assertEqual(baseline.returncode, 0, baseline.stderr)
        original_manifest = self.manifest("baseline")
        clips = original_manifest["clips"]
        self.assertEqual([clip["input"] for clip in clips], ["a/same.wav", "b/same.wav"])
        for source, clip in zip((first, second), clips):
            saved = self.runs / "baseline" / clip["output"]
            self.assertEqual(saved.read_bytes(), source.read_bytes())

        write_wav(second, frames=320)
        candidate = self.batch("candidate", "identity")
        self.assertEqual(candidate.returncode, 0, candidate.stderr)
        comparison = self.invoke(
            "compare", self.runs / "baseline", self.runs / "candidate", "--per-clip",
        )
        self.assertEqual(comparison.returncode, 0, comparison.stderr)
        self.assertIn("Paired 1 | Unshared 0 | Changed 1 | Failed 0", comparison.stdout)
        self.assertIn("Changed: b/same.wav", comparison.stdout)

        duplicate = self.batch("baseline", "identity")
        self.assertNotEqual(duplicate.returncode, 0)
        self.assertEqual(self.manifest("baseline"), original_manifest)

    def test_script_factory_reuse_and_failed_output(self):
        for name in ("a.wav", "b.wav", "c.wav"):
            write_wav(self.samples / name)
        script = self.root / "test adapter.py"
        script.write_text(
            "from shutil import copyfile\n"
            "def create(offset):\n"
            "    count = offset\n"
            "    def convert(source, output):\n"
            "        nonlocal count\n"
            "        count += 1\n"
            "        copyfile(source, output)\n"
            "        if source.name == 'b.wav':\n"
            "            output.write_bytes(output.read_bytes()[:-1])\n"
            "        return {'counter': count}\n"
            "    return convert\n",
            encoding="utf-8",
        )
        run = self.batch("plugin", f"{script}:create", "--options", '{"offset":10}')
        self.assertEqual(run.returncode, 1, run.stderr)
        self.assertIn("WAV audio data is truncated", run.stderr)
        manifest = self.manifest("plugin")
        self.assertTrue(manifest["complete"])
        self.assertEqual(len(manifest["algorithm"]["script_sha256"]), 64)
        self.assertEqual([clip["status"] for clip in manifest["clips"]], ["ok", "failed", "ok"])
        self.assertEqual([clip["metrics"]["counter"] for clip in manifest["clips"]], [11, 12, 13])
        outputs = (self.runs / "plugin" / "audio").rglob("*.wav")
        self.assertEqual(sum(path.is_file() for path in outputs), 2)

    def test_external_command_accepts_paths_with_spaces_and_literal_tokens(self):
        source = self.samples / "input {output}.wav"
        write_wav(source)
        options = {
            "argv": [
                sys.executable, "-c",
                "import shutil, sys\nshutil.copyfile(sys.argv[1], sys.argv[2])",
                "{input}", "{output}",
            ],
        }
        run = self.invoke(
            "run", "--file", source, "--algorithm", "command", "--options",
            json.dumps(options), "--output-dir", self.runs, "--run-name", "external",
        )
        self.assertEqual(run.returncode, 0, run.stderr)
        clip = self.manifest("external")["clips"][0]
        self.assertEqual((self.runs / "external" / clip["output"]).read_bytes(), source.read_bytes())

    def test_headphones_only_cleans_up_and_combined_run_retains_wav(self):
        source = self.samples / "clip.wav"
        write_wav(source)
        paths = []

        def play(command, path):
            self.assertEqual(command, ["player"])
            self.assertEqual(path.read_bytes(), source.read_bytes())
            paths.append(path)
            if len(paths) == 2:
                raise subprocess.CalledProcessError(3, command)

        args = ["playground.py", "run", "--file", str(source), "--algorithm", "identity", "--headphones"]
        with (
            patch.object(playground, "playback_command", return_value=["player"]),
            patch.object(playground, "play", side_effect=play),
            patch.object(sys, "argv", args),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(playground.main(), 0)
            self.assertFalse(paths[0].exists())
            args.extend(("--output-dir", str(self.runs), "--run-name", "combined"))
            self.assertEqual(playground.main(), 1)

        self.assertTrue(paths[1].is_file())
        clip = self.manifest("combined")["clips"][0]
        self.assertEqual(clip["status"], "ok")
        self.assertIn("playback_error", clip)

    def test_mic_placeholder(self):
        run = self.invoke("run", "--mic", "--algorithm", "identity", "--headphones")
        self.assertEqual(run.returncode, 1)
        self.assertIn("reserved for future work", run.stderr)


if __name__ == "__main__":
    unittest.main()
