"""Restore the PP2 loader's GGUF layout from the pinned upstream-layout 1214 pack."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import struct

from convert_ds41_upstream import (
    GGUFFile, T_STRING, Tensor, engram_gate, encode_value, split_kv,
    verify_gguf, write_gguf,
)

REVISION = "949a27ad5e29edba78b29036212dbaa947031e48"
PREFIX = "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS"
ARCH = "deepseek41."
TABLE = "per_layer_token_embd.weight"


def value(key, text):
    return [key, T_STRING, encode_value(T_STRING, text)]


def official_bf16(checkpoint, index, name, shape):
    with (checkpoint / index[name]).open("rb") as stream:
        length, = struct.unpack("<Q", stream.read(8))
        tensor = json.loads(stream.read(length))[name]
        assert tensor["dtype"] == "BF16" and tensor["shape"] == list(shape), name
        start, end = tensor["data_offsets"]
        stream.seek(8 + length + start)
        payload = stream.read(end - start)
        assert len(payload) == end - start, name
        return payload


def integers(values, dtype):
    return struct.pack(f"<{len(values)}{dtype}", *values)


def plan(sources, reference, checkpoint, check_payload):
    config = json.loads((checkpoint / "config.json").read_text())
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    text = config["text_config"]
    meta = sources[0]
    layers = meta.get(ARCH + "ple.layers")
    counts = meta.get(ARCH + "ple.head_vocab_sizes")
    offsets = meta.get(ARCH + "ple.head_offsets")
    multipliers = meta.get(ARCH + "ple.layer_multipliers")
    token_map = meta.get(ARCH + "engram.token_map")
    assert layers == text["engram_layer_ids"] == [1, 14]
    assert len(counts) == len(offsets) == 48 and offsets[0] == 0
    assert all(i + n == j for i, n, j in zip(offsets, counts, offsets[1:]))
    assert len(multipliers) == 8 and all(m > 0 and m % 2 for m in multipliers)
    assert len(token_map) == text["vocab_size"]
    assert meta.get(ARCH + "engram.pad_token_id") == config["pad_token_id"]

    source_index = {
        name: (src, offset, dims, code)
        for src in sources
        for name, (offset, dims, code, _) in src.tensors.items()
    }
    assert len(source_index) == sum(len(src.tensors) for src in sources)
    expected = {
        name: (dims, code)
        for path in sorted(reference.glob("*.gguf"))
        for name, (_, dims, code, _) in GGUFFile(path).tensors.items()
    }
    assert expected
    approved_extra = {TABLE} | {
        f"blk.{i}.exp_probs_b_vl.bias" for i in range(text["num_hidden_layers"])
    }
    restored = [
        Tensor("engram_token_map.weight", [len(token_map)], 26, data=integers(token_map, "i")),
        Tensor("engram_primes.weight", [24, 2], 27, data=integers(counts, "q")),
        Tensor("engram_offsets.weight", [24, 2], 27,
               data=integers([v - offsets[(i // 24) * 24] for i, v in enumerate(offsets)], "q")),
        Tensor("engram_multipliers.weight", [4, 2], 27, data=integers(multipliers, "q")),
    ]
    rows = [sum(counts[24*i:24*(i+1)]) for i in range(2)]
    assert rows == text["engram_num_embeddings"]
    table, offset, dims, code = source_index[TABLE]
    assert dims == [256, sum(rows)] and code == 20
    tables = []
    for layer, nrows in zip(layers, rows):
        tensor = Tensor(f"blk.{layer}.engram_embd.weight", [256, nrows], code, table.path, offset)
        tables.append(tensor)
        offset += tensor.nbytes
        gate_name = f"blk.{layer}.engram_gate.weight"
        gate_shard, _, gate_dims, gate_type = source_index[gate_name]
        assert gate_dims == [5120, 4] and gate_type == 0
        native = {}
        for suffix in ("q", "k"):
            data = official_bf16(checkpoint, index, f"layers.{layer}.engram.{suffix}_weight", (4, 5120))
            native[suffix] = data
            restored.append(Tensor(f"blk.{layer}.engram_{suffix}.weight", gate_dims, 30, data=data))
        if check_payload:
            assert gate_shard.read_tensor(gate_name) == engram_gate(native["q"], native["k"]), gate_name
        approved_extra.add(gate_name)

    parts = []
    for source in sources:
        part = []
        for raw, (offset, dims, code, _) in source.tensors.items():
            if raw in approved_extra:
                continue
            name = raw.replace(".engram_kv.", ".engram_wkv.")
            required_dims, required_type = expected[name]
            if raw.endswith(".attn_output_a.weight"):
                assert dims == [required_dims[0], required_dims[1] * required_dims[2]], raw
                dims = required_dims
            assert dims == required_dims, raw
            assert code == required_type or (raw.endswith(".ffn_gate_inp.weight") and code == 0), raw
            part.append(Tensor(name, dims, code, source.path, offset))
        if part:
            parts.append(part)
    parts[0].extend(restored)
    mapped = {item.name: item for part in parts for item in part}
    assert len(mapped) == sum(map(len, parts)) and set(mapped) == set(expected)
    for layer in range(text["num_hidden_layers"]):
        gate, up = (mapped[f"blk.{layer}.ffn_{side}_exps.weight"] for side in ("gate", "up"))
        assert gate.type == up.type, layer
    return parts, tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--headers-only", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    assert manifest["sha"] == REVISION
    files = sorted(
        (entry for entry in manifest["siblings"] if entry["rfilename"].startswith("IQ2_XXS/")),
        key=lambda entry: entry["rfilename"],
    )
    assert len(files) == 7

    def open_source(entry):
        path = args.source / Path(entry["rfilename"]).name
        if not args.headers_only:
            assert path.stat().st_size == entry["size"], path
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            assert digest == entry["lfs"]["sha256"], path
            print("Verified", path.name, flush=True)
        return GGUFFile(path)

    with ThreadPoolExecutor(max_workers=3) as pool:
        sources = list(pool.map(open_source, files))
    parts, tables = plan(sources, args.reference, args.checkpoint, not args.headers_only)
    count = sum(map(len, parts))
    print(f"Layout validated for {count} backbone tensors and {len(tables)} Engram tables", flush=True)
    if args.headers_only:
        return

    destination = args.destination
    destination.mkdir(parents=True, exist_ok=True)
    kv = [item for item in sources[0].kv if not item[0].startswith("split.")]
    for i, part in enumerate(parts):
        path = destination / f"{PREFIX}-{i+1:05d}-of-{len(parts):05d}.gguf"
        header = (kv if i == 0 else []) + split_kv(i, len(parts), count)
        write_gguf(str(path), header, part)
        verify_gguf(str(path), header, part)
        print("Verified converted", path.name, flush=True)
    engram = destination / "DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf"
    header = [value("general.architecture", "deepseek41-engram"),
              value(ARCH + "engram.source", REVISION)]
    write_gguf(str(engram), header, tables)
    verify_gguf(str(engram), header, tables)
    (destination / "READY").write_text(REVISION + "\n")
    print("Verified converted", engram.name, flush=True)


if __name__ == "__main__":
    main()
