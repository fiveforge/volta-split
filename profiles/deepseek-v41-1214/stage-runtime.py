"""Create a path-independent 1214 runtime using the pinned PP2 wheel and patched sources."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sysconfig

import yaml

parser = argparse.ArgumentParser(description=__doc__)
for option in ("engine", "weights", "official", "draft", "output"):
    parser.add_argument(f"--{option}", type=Path, required=True)
parser.add_argument("--port", type=int, default=18042)
args = parser.parse_args()

here = Path(__file__).resolve().parent
repo = here.parents[1]
engine, source = args.engine.resolve(), args.engine.resolve() / "src-pp2"
out = args.output.resolve()
site = Path(sysconfig.get_path("purelib")).resolve()
assert site.is_relative_to(engine / ".venv-pp2"), "Run with the PP2 venv's Python"
wheel_pkg = site / "vllm"
for pattern in ("_C.*.so", "_C_gguf.*.so"):
    assert list(wheel_pkg.glob(pattern)), pattern

config = yaml.safe_load((repo / "engine/configs/serve-pp2.yaml").read_text())
config.update(
    model=str(args.weights.resolve() / "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00005.gguf"),
    tokenizer=str(args.official.resolve()),
    port=args.port,
)
config["hf-config-path"] = config["tokenizer"]
config["served-model-name"] = [
    "deepseek-v4.1-flash-1214", "deepseek-v4.1-flash", "deepseek-v4.1-flash-1214-512k"
]
config["max-model-len"] = 524288
config["max-num-batched-tokens"] = 8192
config["model-loader-extra-config"]["engram_path"] = str(
    args.weights.resolve() / "DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf"
)
config["speculative-config"]["model"] = str(args.draft.resolve())
config["enable-prompt-tokens-details"] = True

for model_file in (Path(config["model"]),
                   Path(config["model-loader-extra-config"]["engram_path"]),
                   args.official / "config.json", args.draft / "config.json"):
    assert model_file.is_file(), model_file
manifest = here / "overlay.sha256"
subprocess.run(["sha256sum", "--check", str(manifest)], cwd=source, check=True)
prefill = source / "benchmarks/deepseek_v41/v41prefmoe/build/v41prefmoe.so"
assert prefill.is_file(), prefill
out.mkdir(parents=True, exist_ok=True)
overlay = out / "overlay"
staged = out / "overlay.build"
assert not overlay.exists(), overlay
shutil.copytree(wheel_pkg, staged / "vllm", copy_function=os.symlink,
                ignore=shutil.ignore_patterns("__pycache__"))
for line in manifest.read_text().splitlines():
    relative = line.split(maxsplit=1)[1]
    dest = staged / relative
    dest.unlink(missing_ok=True)
    shutil.copyfile(source / relative, dest)
prefill_dest = staged / "vllm/model_executor/layers/quantization/v41prefmoe.so"
prefill_dest.unlink(missing_ok=True)
prefill_dest.symlink_to(prefill)
staged.rename(overlay)
(out / "serve.yaml").write_text(yaml.safe_dump(config, sort_keys=False))

env_path = repo / "engine/configs/env.sh"
payload = env_path.read_bytes()
setup, marker, check = payload.decode().partition("# fail fast (seconds, before a model load):")
if marker and check.count("import sys, vllm, vllm._C, vllm._C_gguf;") == 1:
    env = {**os.environ, "ENGINE_HOME": str(engine), "MODEL_HOME": str(out),
           "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")}
    subprocess.run(["bash", "-c", 'source "$1"', "bash", str(env_path)], env=env, check=True)
    (out / "engine-env.sh").write_text(setup)
    (out / "engine-env.sha256").write_text(f"{hashlib.sha256(payload).hexdigest()}  {env_path}\n")
