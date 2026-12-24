# /// script
# requires-python = ">=3.12"
# dependencies = ["tomli-w==1.2.0", "packaging>=24.2"]
# ///
"""Build downstream inference wheels from one source distribution."""

import subprocess
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

import tomli_w
import tomllib
from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[1]
MOSHI = "git+https://github.com/LiveMindIO/moshi.git@2ed4eb2d626659f577eaac381d84ee2829cce667#subdirectory=moshi"


def build() -> None:
    with TemporaryDirectory() as tmp:
        subprocess.run(["uv", "build", "--sdist", "--out-dir", tmp, ROOT], check=True)
        with tarfile.open(next(Path(tmp).glob("*.tar.gz"))) as archive:
            archive.extractall(tmp, filter="data")
        manifest = next(Path(tmp).glob("*/pyproject.toml"))
        metadata = tomllib.loads(manifest.read_text())
        project = metadata["project"]
        version = project["version"]
        common = [
            dep
            for dep in project["dependencies"]
            if Requirement(dep).name not in {"torch", "torchaudio", "moshi"}
        ]
        for profile, torch_build in (("cpu", "cpu"), ("cuda", "cu132"), ("xpu", "xpu")):
            audio = "xpu" if profile == "xpu" else "cpu"
            project["version"] = version if profile == "cpu" else f"{version}+{profile}"
            project["dependencies"] = common + [
                f"torch==2.15.0+{torch_build}",
                f"torchaudio==2.11.0+{audio}",
                "torchcodec==0.17.0+cpu",
                f"moshi @ {MOSHI}",
            ]
            manifest.write_text(tomli_w.dumps(metadata))
            dest = ROOT / "dist" / profile
            subprocess.run(
                ["uv", "build", "--wheel", "--out-dir", dest, manifest.parent],
                check=True,
            )
            links = [f"{torch_build}/torch", f"{audio}/torchaudio", "cpu/torchcodec"]
            if profile == "xpu":
                links.append("xpu/triton-xpu")
            (dest / "links.txt").write_text(
                "".join(
                    f"--find-links https://download.pytorch.org/whl/{link}/\n"
                    for link in links
                )
            )


if __name__ == "__main__":
    build()
