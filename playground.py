import argparse
import json
import math
import platform
import re
import subprocess
import sys
import wave
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory, mkdtemp
from time import perf_counter

import algorithms
from audio import play, playback_command, wav_metadata

MANIFEST_VERSION = 1


def discover(args: argparse.Namespace) -> list[tuple[Path, Path]]:
    if args.mic:
        raise ValueError("Microphone input is reserved for future work. Use --file or --folder.")
    if args.file:
        if args.mask is not None:
            raise ValueError("--mask requires --folder")
        if not args.file.is_file():
            raise ValueError(f"Input file does not exist: {args.file}")
        return [(Path(args.file.name), args.file.resolve())]

    root = args.folder.resolve()
    if not root.is_dir():
        raise ValueError(f"Input folder does not exist: {root}")
    output_root = args.output_dir.resolve() if args.output_dir else None
    if output_root == root:
        raise ValueError("Choose an output folder different from the input folder")
    excluded = output_root if output_root and output_root.is_relative_to(root) else None
    mask = args.mask if args.mask is not None else "*.wav"
    if not mask or Path(mask).is_absolute() or ".." in Path(mask).parts:
        raise ValueError("--mask must be a relative glob within --folder")
    inputs = []
    for path in set(root.glob(mask)):
        if path.is_file() and (excluded is None or not path.resolve().is_relative_to(excluded)):
            inputs.append((path.relative_to(root), path))
    if not inputs:
        raise ValueError(f"No files match {mask!r} in {root}")
    return sorted(inputs, key=lambda item: item[0].as_posix())


def create_run_dir(output_dir: Path, name: str | None) -> Path:
    if name is not None and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
        raise ValueError("--run-name must start with a letter or digit and use only letters, digits, _ or -")
    root = output_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if name is None:
        return Path(mkdtemp(prefix="run-", dir=root))
    target = root / name
    target.mkdir(exist_ok=False)
    return target


def write_manifest(run_dir: Path, manifest: dict) -> None:
    staged = run_dir / ".manifest.json.tmp"
    staged.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    staged.replace(run_dir / "manifest.json")


def validate_metrics(metrics: object) -> dict:
    if metrics is None:
        return {}
    if not isinstance(metrics, dict) or any(
        not isinstance(key, str) or type(value) not in (float, int) or not math.isfinite(value)
        for key, value in metrics.items()
    ):
        raise ValueError("Converter metrics must be a dictionary of names and finite numbers")
    return metrics


def convert_clip(
    converter: algorithms.Converter,
    relative: Path,
    source: Path,
    staged: Path,
    run_dir: Path | None,
) -> dict:
    entry = {"input": relative.as_posix()}
    try:
        entry["input_sha256"] = algorithms.sha256(source)
        try:
            entry["input_audio"] = wav_metadata(source)
        except (EOFError, ValueError, wave.Error):
            pass
        started = perf_counter()
        metrics = converter(source, staged)
        entry["conversion_seconds"] = perf_counter() - started
        entry["metrics"] = validate_metrics(metrics)
        entry["output_audio"] = wav_metadata(staged, verify=True)
        input_seconds = entry.get("input_audio", {}).get("seconds")
        if input_seconds is None:
            input_seconds = entry["metrics"].get("input_seconds")
        if input_seconds is not None and input_seconds > 0:
            factor = entry["conversion_seconds"] / input_seconds
            if math.isfinite(factor):
                entry["real_time_factor"] = factor
        if run_dir:
            output = Path("audio") / relative / relative.with_suffix(".wav").name
            target = run_dir / output
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                raise FileExistsError(f"Output path collides with an earlier clip: {output}")
            staged.replace(target)
            entry["output"] = output.as_posix()
        entry["status"] = "ok"
    except Exception as error:
        entry.update(status="failed", error=f"{type(error).__name__}: {error}")
    return entry


def run(args: argparse.Namespace) -> int:
    inputs = discover(args)
    if not (args.output_dir or args.headphones):
        raise ValueError("Choose --output-dir, --headphones, or both")
    if args.run_name is not None and not args.output_dir:
        raise ValueError("--run-name requires --output-dir")
    if args.player and not args.headphones:
        raise ValueError("--player requires --headphones")
    player = playback_command(args.player) if args.headphones else None
    options = json.loads(args.options)
    if not isinstance(options, dict):
        raise ValueError("--options must be a JSON object")
    json.dumps(options, allow_nan=False)

    started = perf_counter()
    converter, algorithm = algorithms.load(args.algorithm, options)
    setup_seconds = perf_counter() - started
    run_dir = create_run_dir(args.output_dir, args.run_name) if args.output_dir else None
    manifest = {
        "version": MANIFEST_VERSION,
        "algorithm": algorithm,
        "environment": {"python": platform.python_version(), "platform": platform.platform()},
        "setup_seconds": setup_seconds,
        "planned_clips": len(inputs),
        "complete": False,
        "clips": [],
    }
    if run_dir:
        print(f"Run directory: {run_dir}", flush=True)
        write_manifest(run_dir, manifest)
    print(f"{args.algorithm}: {len(inputs)} clip(s), setup {setup_seconds:.3f}s", flush=True)

    failures = 0
    with TemporaryDirectory(prefix=".playground-", dir=run_dir) as workspace:
        staged = Path(workspace) / "converted.wav"
        for index, (relative, source) in enumerate(inputs, start=1):
            staged.unlink(missing_ok=True)
            entry = convert_clip(converter, relative, source, staged, run_dir)
            manifest["clips"].append(entry)
            label = f"[{index}/{len(inputs)}] {entry['input']}"
            try:
                if entry["status"] == "failed":
                    failures += 1
                    print(f"{label}: {entry['error']}", file=sys.stderr)
                    continue
                print(
                    f"{label}: {entry['output_audio']['seconds']:.3f}s audio "
                    f"in {entry['conversion_seconds']:.3f}s",
                    flush=True,
                )
                if player:
                    try:
                        play(player, run_dir / entry["output"] if run_dir else staged)
                    except (OSError, ValueError, subprocess.SubprocessError) as error:
                        failures += 1
                        entry["playback_error"] = str(error)
                        print(f"{label}: playback failed: {error}", file=sys.stderr)
            finally:
                if run_dir:
                    write_manifest(run_dir, manifest)
    if run_dir:
        manifest["complete"] = True
        write_manifest(run_dir, manifest)
    return 1 if failures else 0


def read_manifest(path: Path) -> dict:
    if path.is_dir():
        path = path / "manifest.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("version") != MANIFEST_VERSION:
        raise ValueError(f"Unsupported manifest version: {path}")
    return data


def report_pair(baseline: dict, candidate: dict, name: Path, *, per_clip: bool) -> bool:
    reference_clips = {clip["input"]: clip for clip in baseline["clips"]}
    candidate_clips = {clip["input"]: clip for clip in candidate["clips"]}
    absent = reference_clips.keys() ^ candidate_clips.keys()
    changed = []
    failed = []
    pairs = []
    for name_in_run in sorted(reference_clips.keys() & candidate_clips.keys()):
        reference = reference_clips[name_in_run]
        experiment = candidate_clips[name_in_run]
        if not reference.get("input_sha256") or not experiment.get("input_sha256"):
            failed.append(name_in_run)
        elif reference["input_sha256"] != experiment["input_sha256"]:
            changed.append(name_in_run)
        elif reference["status"] == experiment["status"] == "ok":
            pairs.append((name_in_run, reference, experiment))
        else:
            failed.append(name_in_run)

    print(f"\n{name} ({candidate['algorithm']['spec']})")
    print(
        f"Paired {len(pairs)} | Unshared {len(absent)} | "
        f"Changed {len(changed)} | Failed {len(failed)}"
    )
    print(f"Setup (s): {baseline['setup_seconds']:.3f} -> {candidate['setup_seconds']:.3f}")
    if pairs:
        print_mean("Conversion time (s)", [
            (a["conversion_seconds"], b["conversion_seconds"]) for _, a, b in pairs
        ])
        print_mean("Output duration (s)", [
            (a["output_audio"]["seconds"], b["output_audio"]["seconds"]) for _, a, b in pairs
        ])
        print_mean("Real-time factor", [
            (a["real_time_factor"], b["real_time_factor"])
            for _, a, b in pairs if "real_time_factor" in a and "real_time_factor" in b
        ])
        metrics = {}
        for _, a, b in pairs:
            for metric in a["metrics"].keys() & b["metrics"].keys():
                metrics.setdefault(metric, []).append((a["metrics"][metric], b["metrics"][metric]))
        for metric, values in sorted(metrics.items()):
            print_mean(metric, values)
    if per_clip:
        for input_id, a, b in pairs:
            delta = b["conversion_seconds"] - a["conversion_seconds"]
            duration = b["output_audio"]["seconds"] - a["output_audio"]["seconds"]
            print(f"  {input_id}: conversion {delta:+.3f}s, output duration {duration:+.3f}s")
        for label, names in (("Unshared", sorted(absent)), ("Changed", changed), ("Failed", failed)):
            for input_id in names:
                print(f"  {label}: {input_id}")
    if not baseline["complete"] or not candidate["complete"]:
        print("At least one run is incomplete")
    return bool(pairs)


def print_mean(label: str, values: list[tuple[float, float]]) -> None:
    if values:
        before, after = map(mean, zip(*values))
        print(f"Mean {label}: {before:.3f} -> {after:.3f} ({after - before:+.3f}, n={len(values)})")


def compare(args: argparse.Namespace) -> int:
    baseline = read_manifest(args.baseline)
    print(f"Baseline: {args.baseline} ({baseline['algorithm']['spec']})")
    paired = [
        report_pair(baseline, read_manifest(candidate), candidate, per_clip=args.per_clip)
        for candidate in args.candidates
    ]
    return 0 if all(paired) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Run and compare local audio conversion experiments.")
    commands = parser.add_subparsers(dest="command", required=True)
    runner = commands.add_parser("run", help="convert one file or a batch")
    inputs = runner.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--file", type=Path, help="one input audio file")
    inputs.add_argument("--folder", type=Path, help="input folder")
    inputs.add_argument("--mic", action="store_true", help="reserved for future microphone input")
    runner.add_argument("--mask", help="quoted folder glob (default: *.wav)")
    runner.add_argument("--output-dir", type=Path, help="parent folder for converted audio and run manifests")
    runner.add_argument("--run-name", help="name of the new run folder")
    runner.add_argument("--headphones", action="store_true", help="play converted clips on the default audio device")
    runner.add_argument("--player", help="override the playback executable, which receives the WAV path")
    runner.add_argument("--algorithm", required=True, help="identity, command, whisper-piper, module:factory, or script.py:factory")
    runner.add_argument("--options", default="{}", help="JSON object passed as keyword arguments to the algorithm factory")
    runner.set_defaults(handler=run)

    comparison = commands.add_parser("compare", help="compare saved runs on identical inputs")
    comparison.add_argument("baseline", type=Path, help="baseline run folder or manifest.json")
    comparison.add_argument("candidates", type=Path, nargs="+", help="candidate run folders or manifests")
    comparison.add_argument("--per-clip", action="store_true", help="show per-clip differences and mismatches")
    comparison.set_defaults(handler=compare)
    args = parser.parse_args()
    try:
        return args.handler(args)
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        return 130
    except Exception as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
