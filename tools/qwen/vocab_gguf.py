#!/usr/bin/env python3
"""A tensor-less GGUF for a Qwen model's image encoder: `almond-vision` opens the text model with `vocab_only`
(hyperparameters and tokenizer, no weights), so shard 1's metadata stands in for the model.

Qwen4-35B-A3B's GGUF says tokenizer.ggml.pre = "qwen4", which the llama.cpp almond-vision is built against
(build-vision, pinned before llama.cpp #33626) refuses; this copy says "qwen35", the same pre-tokenizer pattern
(Qwen's tokenization_qwen4.py pat_str). The encoder reads the vocabulary, not the text's splitting.

    python3 tools/qwen/vocab_gguf.py models/qwen4-35b/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
        models/qwen4-35b/Qwen4-35B-A3B-vocab.gguf
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "third_party", "llama.cpp", "gguf-py"))
from gguf import GGUFReader, GGUFWriter, GGUFValueType  # noqa: E402

PRE = {"qwen4": "qwen35"}   # a pre-tokenizer name the pinned llama.cpp does not know -> the one it does


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    src, out = sys.argv[1:3]
    r = GGUFReader(src)
    arch = r.fields["general.architecture"].contents()
    w = GGUFWriter(out, arch)
    for k, f in r.fields.items():
        if k.startswith("GGUF.") or k.startswith("split.") or k in ("general.architecture", "general.alignment"):
            continue
        t = f.types[0]
        v = f.contents()
        if k == "tokenizer.ggml.pre":
            v = PRE.get(v, v)
        if t == GGUFValueType.ARRAY:
            w.add_key_value(k, v, t, sub_type=f.types[-1])
        else:
            w.add_key_value(k, v, t)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out}: {len(r.fields)} keys, no tensors")
    return 0


if __name__ == "__main__":
    sys.exit(main())
