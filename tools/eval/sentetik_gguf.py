#!/usr/bin/env python3
import argparse
import math
import os
import random
import struct
from pathlib import Path


GGUF_TYPES = {
    0: ("u8", 1),
    1: ("i8", 1),
    2: ("u16", 2),
    4: ("u32", 4),
    5: ("i32", 4),
    6: ("f32", 4),
    7: ("bool", 1),
    8: ("string", None),
    9: ("array", None),
    10: ("u64", 8),
    11: ("i64", 8),
    12: ("f64", 8),
}


class Reader:
    def __init__(self, data):
        self.data = data
        self.pos = 0

    def read(self, size):
        out = self.data[self.pos:self.pos + size]
        if len(out) != size:
            raise ValueError("GGUF EOF")
        self.pos += size
        return out

    def u8(self):
        return self.read(1)[0]

    def u16(self):
        return struct.unpack("<H", self.read(2))[0]

    def i32(self):
        return struct.unpack("<i", self.read(4))[0]

    def u32(self):
        return struct.unpack("<I", self.read(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.read(8))[0]

    def i64(self):
        return struct.unpack("<q", self.read(8))[0]

    def f32(self):
        return struct.unpack("<f", self.read(4))[0]

    def f64(self):
        return struct.unpack("<d", self.read(8))[0]

    def string(self):
        size = self.u64()
        return self.read(size).decode("utf-8")

    def metadata_value(self, typ):
        if typ == 0:
            return ("u8", self.u8())
        if typ == 1:
            return ("i8", struct.unpack("<b", self.read(1))[0])
        if typ == 2:
            return ("u16", self.u16())
        if typ == 3:
            return ("i16", struct.unpack("<h", self.read(2))[0])
        if typ == 4:
            return ("u32", self.u32())
        if typ == 5:
            return ("i32", self.i32())
        if typ == 6:
            return ("f32", self.f32())
        if typ == 7:
            return ("bool", bool(self.u8()))
        if typ == 8:
            return ("string", self.string())
        if typ == 9:
            element_type = self.u32()
            count = self.u64()
            element_name = GGUF_TYPES.get(element_type, ("unknown", 1))[0]
            vals = []
            for _ in range(count):
                if element_type == 8:
                    vals.append(self.string())
                elif element_type == 4:
                    vals.append(self.u32())
                elif element_type == 5:
                    vals.append(self.i32())
                elif element_type == 6:
                    vals.append(self.f32())
                elif element_type == 10:
                    vals.append(self.u64())
                elif element_type == 11:
                    vals.append(self.i64())
                elif element_type == 12:
                    vals.append(self.f64())
                else:
                    vals.append(("unsupported-array-element", element_type))
            return ("array", (element_type, element_name, vals))
        if typ == 10:
            return ("u64", self.u64())
        if typ == 11:
            return ("i64", self.i64())
        if typ == 12:
            return ("f64", self.f64())
        raise ValueError("unsupported metadata type %d" % typ)


class Writer:
    def __init__(self):
        self.data = bytearray()

    def u8(self, value):
        self.data += struct.pack("<B", value)

    def u16(self, value):
        self.data += struct.pack("<H", value)

    def i16(self, value):
        self.data += struct.pack("<h", value)

    def u32(self, value):
        self.data += struct.pack("<I", value)

    def i32(self, value):
        self.data += struct.pack("<i", value)

    def u64(self, value):
        self.data += struct.pack("<Q", value)

    def i64(self, value):
        self.data += struct.pack("<q", value)

    def f32(self, value):
        self.data += struct.pack("<f", value)

    def f64(self, value):
        self.data += struct.pack("<d", value)

    def string(self, value):
        raw = value.encode("utf-8")
        self.u64(len(raw))
        self.data += raw

    def metadata(self, name, kind, value):
        self.string(name)
        typemap = {"u8": 0, "i8": 1, "u16": 2, "i16": 3,
                   "u32": 4, "i32": 5, "f32": 6, "bool": 7,
                   "string": 8, "array": 9, "u64": 10, "i64": 11, "f64": 12}
        self.u32(typemap[kind])
        if kind == "u8":
            self.u8(value)
        elif kind == "i8":
            self.data += struct.pack("<b", value)
        elif kind == "u16":
            self.u16(value)
        elif kind == "i16":
            self.i16(value)
        elif kind == "u32":
            self.u32(value)
        elif kind == "i32":
            self.i32(value)
        elif kind == "f32":
            self.f32(value)
        elif kind == "bool":
            self.u8(1 if value else 0)
        elif kind == "string":
            self.string(value)
        elif kind == "array":
            element_type, _, vals = value
            self.u32(element_type)
            self.u64(len(vals))
            for v in vals:
                if element_type == 8:
                    self.string(v)
                elif element_type == 4:
                    self.u32(v)
                elif element_type == 5:
                    self.i32(v)
                elif element_type == 6:
                    self.f32(v)
                elif element_type == 10:
                    self.u64(v)
                elif element_type == 11:
                    self.i64(v)


def read_source(path):
    data = Path(path).read_bytes()
    r = Reader(data)
    if r.read(4) != b"GGUF":
        raise ValueError("bad GGUF magic")
    version = r.u32()
    tensor_count = r.u64()
    kv_count = r.u64()
    meta = {}
    for _ in range(kv_count):
        key = r.string()
        typ = r.u32()
        meta[key] = r.metadata_value(typ)
    alignment = meta.get("general.alignment", ("u32", 32))[1]
    tensors = []
    for _ in range(tensor_count):
        name = r.string()
        ndim = r.u32()
        dims = [r.u64() for _ in range(ndim)]
        dtype = r.u32()
        rel = r.u64()
        tensors.append((name, dims, dtype, rel))
    data_start = (r.pos + alignment - 1) & ~(alignment - 1)
    return version, meta, tensors, data_start, data


def f32_bytes(rng, count):
    vals = [rng.uniform(-0.15, 0.15) for _ in range(count)]
    if not vals:
        return b""
    return struct.pack("<%df" % count, *vals)


def q8_bytes(rng, count):
    scale = rng.uniform(0.0002, 0.001)
    scale_f16 = float(struct.unpack("<e", struct.pack("<e", scale))[0])
    scale_u16 = struct.unpack("<H", struct.pack("<e", scale_f16))[0]
    vals = bytearray(struct.pack("<H", scale_u16))
    vals += bytes(rng.randint(-128, 127) & 0xff for _ in range(count))
    return bytes(vals)


def matrix_q8(rng, rows, cols):
    if rows * cols % 32:
        raise ValueError("tensor element count is not divisible by 32")
    out = bytearray()
    for _ in range(rows * cols // 32):
        out += q8_bytes(rng, 32)
    return bytes(out)


def make_metadata(source_meta, d, layers, ffn, heads, kv_heads, head_dim, vocab, ctx, alignment):
    meta = dict(source_meta)
    meta["general.architecture"] = ("string", "llama")
    meta["general.type"] = ("string", "model")
    meta["general.name"] = ("string", "Synthetic Tier15")
    meta["general.size_label"] = ("string", "%dM" % (105 if d == 640 else 90))
    meta["llama.block_count"] = ("u32", layers)
    meta["llama.context_length"] = ("u32", ctx)
    meta["llama.embedding_length"] = ("u32", d)
    meta["llama.feed_forward_length"] = ("u32", ffn)
    meta["llama.attention.head_count"] = ("u32", heads)
    meta["llama.attention.head_count_kv"] = ("u32", kv_heads)
    meta["llama.attention.key_length"] = ("u32", head_dim)
    meta["llama.attention.value_length"] = ("u32", head_dim)
    meta["llama.vocab_size"] = ("u32", vocab)
    if "general.alignment" in meta:
        meta["general.alignment"] = ("u32", alignment)

    tokens = list(source_meta["tokenizer.ggml.tokens"][1][2])
    existing = len(tokens)
    while len(tokens) < vocab:
        i = len(tokens) - existing
        if i % 8 < 6:
            token = "Ġsentetik%05d" % i
        else:
            token = "syntetik%05d" % i
        if token not in tokens:
            tokens.append(token)

    merges = list(source_meta.get("tokenizer.ggml.merges", ("array", (0, "", [])))[1][2])
    meta["tokenizer.ggml.tokens"] = ("array", (8, "string", tokens))
    meta["tokenizer.ggml.merges"] = ("array", (8, "string", merges))
    if "tokenizer.ggml.token_type" in meta:
        old_types = list(meta["tokenizer.ggml.token_type"][1][2])
        old_types += [6] * (vocab - len(old_types))
        meta["tokenizer.ggml.token_type"] = ("array", (5, "i32", old_types))
    return meta, tokens


def tensor_layout(d, layers, ffn, heads, kv_heads, head_dim, vocab):
    tensors = [
        ("token_embd.weight", [d, vocab], 8),
        ("output_norm.weight", [d], 0),
    ]
    for l in range(layers):
        tensors += [
            ("blk.%d.attn_norm.weight" % l, [d], 0),
            ("blk.%d.ffn_norm.weight" % l, [d], 0),
            ("blk.%d.attn_q.weight" % l, [d, heads * head_dim], 8),
            ("blk.%d.attn_k.weight" % l, [d, kv_heads * head_dim], 8),
            ("blk.%d.attn_v.weight" % l, [d, kv_heads * head_dim], 8),
            ("blk.%d.attn_output.weight" % l, [d, heads * head_dim], 8),
            ("blk.%d.ffn_gate.weight" % l, [d, ffn], 8),
            ("blk.%d.ffn_up.weight" % l, [d, ffn], 8),
            ("blk.%d.ffn_down.weight" % l, [ffn, d], 8),
        ]
    return tensors


def write_gguf(path, meta, tensors, rng):
    alignment = meta.get("general.alignment", ("u32", 32))[1]
    w = Writer()
    w.u32(0x46554747)
    w.u32(3)
    w.u64(len(tensors))
    w.u64(len(meta))
    for key, (kind, value) in meta.items():
        w.metadata(key, kind, value)

    rel_offsets = []
    cursor = 0
    for name, dims, dtype in tensors:
        elems = 1
        for dim in dims:
            elems *= dim
        if dtype == 0:
            byte_len = elems * 4
        elif dtype == 8:
            if elems % 32:
                raise ValueError("not divisible tensor: " + name)
            byte_len = elems // 32 * 34
        else:
            raise ValueError("unsupported dtype")
        rel_offsets.append((name, dims, dtype, cursor))
        cursor += byte_len
        cursor = (cursor + alignment - 1) & ~(alignment - 1)

    for name, dims, dtype, rel in rel_offsets:
        w.string(name)
        w.u32(len(dims))
        for dim in dims:
            w.u64(dim)
        w.u32(dtype)
        w.u64(rel)

    pos = len(w.data)
    padding = (alignment - (pos % alignment)) % alignment
    w.data += b"\x00" * padding
    data_start = len(w.data)

    for name, dims, dtype, rel in rel_offsets:
        assert len(w.data) == data_start + rel
        elems = 1
        for dim in dims:
            elems *= dim
        if dtype == 0:
            if "_norm.weight" in name:
                vals = [rng.uniform(0.85, 1.15) for _ in range(elems)]
                w.data += struct.pack("<%df" % elems, *vals)
            else:
                w.data += f32_bytes(rng, elems)
        else:
            w.data += matrix_q8(rng, 1, elems)
        while len(w.data) % alignment:
            w.data += b"\x00"

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(w.data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--seed", type=int, default=20261226)
    args = parser.parse_args()

    version, source_meta, _, _, _ = read_source(args.source)
    alignment = source_meta.get("general.alignment", ("u32", 32))[1]
    out_dir = Path(args.out_dir)
    models = [
        ("trflow-90m-q8_0.gguf", 576, 16, 1536, 9, 3, 64),
        ("trflow-105m-q8_0.gguf", 640, 16, 1792, 10, 2, 64),
    ]
    for filename, d, layers, ffn, heads, kv_heads, head_dim in models:
        rng = random.Random(args.seed + d)
        meta, tokens = make_metadata(
            source_meta, d, layers, ffn, heads, kv_heads, head_dim,
            32768, 512, alignment,
        )
        tensors = tensor_layout(d, layers, ffn, heads, kv_heads, head_dim, 32768)
        write_gguf(out_dir / filename, meta, tensors, rng)
        size = (out_dir / filename).stat().st_size
        print("%s vocab=%d size=%d" % (filename, len(tokens), size))


if __name__ == "__main__":
    main()
