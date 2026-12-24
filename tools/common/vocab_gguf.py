#!/usr/bin/env python3
"""Create a tensor-less vocab-only GGUF for `almond-vision`.

Supports two modes:
  1. Copy metadata from a model shard (e.g. Qwen4-35B-A3B, mapping tokenizer.ggml.pre qwen4 -> qwen35):
       python3 tools/common/vocab_gguf.py SRC.gguf OUT.gguf
  2. Copy hyperparameters from an MTP/base GGUF and inject a tokenizer directory (e.g. Hy4-flash):
       python3 tools/common/vocab_gguf.py SRC.gguf TOKENIZER_DIR OUT.gguf
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import add_gguf_py  # noqa: E402

add_gguf_py()
from gguf import GGUFReader, GGUFValueType, GGUFWriter  # noqa: E402

PRE = {"qwen4": "qwen35"}


def main() -> int:
    if len(sys.argv) == 3:
        src, tokdir, out = sys.argv[1], None, sys.argv[2]
    elif len(sys.argv) == 4:
        src, tokdir, out = sys.argv[1:4]
    else:
        print(__doc__, file=sys.stderr)
        return 2

    r = GGUFReader(src)
    arch = r.fields["general.architecture"].contents()
    w = GGUFWriter(out, arch)
    for k, f in r.fields.items():
        if k.startswith("GGUF.") or k in ("general.architecture", "general.alignment"):
            continue
        if tokdir is None and k.startswith("split."):
            continue
        t = f.types[0]
        v = f.contents()
        if k == "tokenizer.ggml.pre":
            v = PRE.get(v, v)
        if t == GGUFValueType.ARRAY:
            w.add_key_value(k, v, t, sub_type=f.types[-1])
        else:
            w.add_key_value(k, v, t)

    ntoks = 0
    if tokdir is not None:
        vocab = json.load(open(os.path.join(tokdir, "vocab.json"), encoding="utf-8"))
        toks = [None] * len(vocab)
        for tok, i in vocab.items():
            toks[i] = tok
        ntoks = len(toks)
        merges = open(os.path.join(tokdir, "merges.txt"), encoding="utf-8").read().split("\n")
        types = json.load(open(os.path.join(tokdir, "token_type.json")))
        cfg = json.load(open(os.path.join(tokdir, "tokenizer.json"), encoding="utf-8"))
        w.add_tokenizer_model("gpt2")
        w.add_tokenizer_pre(cfg["pre"])
        w.add_token_list(toks)
        w.add_token_types(types)
        w.add_token_merges([m for m in merges if m])
        sp = cfg["special_ids"]
        w.add_bos_token_id(sp["tokenizer.ggml.bos_token_id"])
        w.add_eos_token_id(sp["tokenizer.ggml.eos_token_id"])
        w.add_pad_token_id(sp["tokenizer.ggml.padding_token_id"])
        w.add_add_bos_token(False)
        w.add_add_eos_token(False)
        w.add_bool("tokenizer.ggml.clean_spaces", False)
        w.add_chat_template(open(os.path.join(tokdir, "chat_template.jinja"), encoding="utf-8").read())

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    if tokdir is not None:
        print(f"{out}: {len(r.fields)} keys, {ntoks} tokens, no tensors")
    else:
        print(f"wrote {out}: {len(r.fields)} keys, no tensors")
    return 0


if __name__ == "__main__":
    sys.exit(main())
