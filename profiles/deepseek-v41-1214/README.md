# FiveForge DeepSeek V4.1 Flash 1214 profile

This is the 524,288-token profile for eight V100-SXM2 GPUs. It uses a 14/26 pipeline split with TP4 per stage, all 384 routed experts resident per layer, IQ2_XXS-family GGUF backbone weights, IQ4_NL Engram, and the native FP8 DSpark-5 draft.

The base wheel is `1.5.2.dev1277+ds41v100.pli.e082b9540245`. The original source is 1Cat-vLLM commit `899e9ed3319a776416fc7042c6a9ece188a67b64`, with the inherited 49 patches and production patches 0050–0059. The resulting Git tree is `e082b9540245059686c0da2afd943e434a85cefb`. FiveForge's additional kernel and Python patches are under [patches](patches/). The chat adapter reuses the FiveForge 1Cat-vLLM adapter at `e54607c36408ca4215c5a9e1551414234123f45a` and uses DeepSeek's official 1214 encoder.

## Build

Use the pinned Python and CUDA dependencies in the [original production build guide](../../docs/production.md) and [engine build steps](../../engine/README.md). Set `ENGINE_HOME` to a build directory containing `src-pp2` and `.venv-pp2`. Start with a clean source checkout at the base commit.

```bash
profile=$PWD/profiles/deepseek-v41-1214
src=$ENGINE_HOME/src-pp2
py=$ENGINE_HOME/.venv-pp2/bin/python

bash "$profile/apply-engine.sh" base "$src"
export TORCH_CUDA_ARCH_LIST=7.0 CMAKE_CUDA_ARCHITECTURES=70 VLLM_TARGET_DEVICE=cuda
export VLLM_VERSION_OVERRIDE=1.5.2.dev1277+ds41v100.pli.e082b9540245
(cd "$src" && "$py" -m build --wheel --no-isolation --outdir "$ENGINE_HOME/wheel")

# Install that wheel in the pinned venv before applying the runtime patches.
bash "$profile/apply-engine.sh" profile "$src" "$OFFICIAL/encoding/encoding.py"
for lib in v41k v41idx v41pidx v41prefmoe; do
    mkdir -p "$src/benchmarks/deepseek_v41/$lib/build"
    "$py" "$src/benchmarks/deepseek_v41/$lib/build.py"
done
```

The base wheel supplies vLLM and its compiled operators. Build the four libraries after applying the profile patches. The launcher stages the patched Python modules over the installed wheel, and checks their source digests against [the live overlay manifest](overlay.sha256). The original deployment used CUDA 12.8 and GCC 14. Toolchain differences can change binary hashes.

## Model assets

- Official metadata, encoding, draft and Engram gate tensors come from [DeepSeek 1214 at `1589eba`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522). Use the index to select the `mtp.*` shards and the `layers.{1,14}.engram.{q,k}_weight` tensors’ shards. Stage the draft with the base engine's `benchmarks.deepseek_v41.prepare_dspark` utility, following the directory layout in the [production guide](../../docs/production.md).
- Fetch the seven `IQ2_XXS/` files and the HF file-size and LFS digest manifest from [AtomicChat at `949a27a`](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/tree/949a27ad5e29edba78b29036212dbaa947031e48). The manifest is available through the Hugging Face model API with `?blobs=true`.
- Use the four 1017 IQ2_XXS backbone headers from [ISTA-DASLab at `ad1e899`](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF/tree/ad1e899190574bee6c66d0112afc00a945737869) as the loader layout reference. The conversion reads their names, shapes, and types. All output payloads come from 1214.
- Put ISTA-DASLab's [`convert_ds41_upstream.py` at `65d53bc`](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF/blob/65d53bc8be65123e255ff02f3ded958b6dbf54fd/convert_ds41_upstream.py) on `PYTHONPATH`. Its SHA-256 is `183614c38666af34174d71b5e593f2d12d1b25f5a02d9c0c7184f1f2cc0274f5`. Run the following with an empty destination. It verifies the source digests and emits five backbone shards and an Engram sidecar in the PP2 loader layout.

```bash
PYTHONPATH="$GGUF_HELPER_DIR" "$py" "$profile/convert.py" \
    --source "$GGUF_DOWNLOAD/IQ2_XXS" --manifest "$GGUF_MANIFEST" \
    --reference "$REFERENCE_1017" --checkpoint "$OFFICIAL" --destination "$WEIGHTS"
```

## Serve

```bash
mkdir -p "$ENGINE_HOME/run-pp2"
"$py" "$profile/stage-runtime.py" --engine "$ENGINE_HOME" --weights "$WEIGHTS" \
    --official "$OFFICIAL" --draft "$DRAFT" --output "$PROFILE_HOME" --port 18042
export ENGINE_HOME PROFILE_HOME CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
bash "$profile/serve.sh"
```

Set `NUMA_NODE` to pin the launcher when the host topology calls for it. The service binds loopback. The optimized launcher records the verified environment at staging time and reuses it on subsequent starts. It runs the original native import check if the environment source changes.

## Verification

All 15 Python overlay files were reconstructed from the patch stack and matched the live files by SHA-256. This publication reconstructed the source tree and checked the scripts. A fresh CUDA build and full GPU qualification of the published wrapper remain to be run.

The running profile passed chat, tool calls with thinking on and off, and recovered all three needles at the full context limit. Three short-code streams per mode measured 182.7 tok/s with thinking off and 141.8 tok/s with thinking on after the startup update.
