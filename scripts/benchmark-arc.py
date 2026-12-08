"""Measure end-to-end warm streaming latency on one visible Intel GPU."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from voxtream.config import DeviceConfiguration, SpeechGeneratorConfig, XPUDevice
from voxtream.generator import SpeechGenerator
from voxtream.utils.generator import set_seed, text_generator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--graphs", choices=["auto", "true", "false"], default="auto")
    parser.add_argument("--config", type=Path, default=Path("configs/generator.json"))
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    config = SpeechGeneratorConfig.load(args.config)
    selection = XPUDevice(
        args.device_id, {"auto": None, "true": True, "false": False}[args.graphs]
    )
    config.device_configuration = DeviceConfiguration(selection)
    device = config.device_configuration.resolve_device()
    with torch.xpu.device(device):
        print(
            f"torch={torch.__version__} device={device} gpu={torch.xpu.get_device_name(device)} "
            f"graphs={args.graphs}",
            flush=True,
        )
        set_seed()
        generator = SpeechGenerator(
            config, json.loads(Path("configs/speaking_rate.json").read_text())
        )
        rtfs, latencies = [], []
        for run in range(args.runs + 1):
            set_seed()
            torch.xpu.manual_seed_all(42)
            torch.xpu.synchronize(device)
            start = perf_counter()
            first_ms = None
            frames = []
            for frame, _ in generator.generate_stream(
                prompt_audio_path=Path("assets/audio/english_male.flac"),
                text=text_generator("Testing speech synthesis on stable PyTorch."),
            ):
                if first_ms is None:
                    first_ms = 1000 * (perf_counter() - start)
                frames.append(frame)
            torch.xpu.synchronize(device)
            elapsed = perf_counter() - start
            if not frames or first_ms is None:
                raise RuntimeError("No audio generated")
            waveform = np.concatenate(frames)
            if not np.isfinite(waveform).all() or not waveform.any():
                raise RuntimeError("Invalid or silent output")
            audio = waveform.size / config.mimi_sr
            digest = hashlib.sha256(waveform.tobytes()).hexdigest()
            rtf = elapsed / audio
            print(
                f"{'warmup' if run == 0 else f'run={run}'} audio_s={audio:.3f} "
                f"elapsed_s={elapsed:.3f} first_ms={first_ms:.1f} rtf={rtf:.3f} sha256={digest}",
                flush=True,
            )
            if run:
                rtfs.append(rtf)
                latencies.append(first_ms)
        print(
            f"RESULT torch={torch.__version__} device={device} graphs={args.graphs} "
            f"runs={args.runs} median_rtf={median(rtfs):.3f} median_first_ms={median(latencies):.1f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
