#!/usr/bin/env python3
"""A tensor-less GGUF for Hy4's image encoder: `almond-vision` opens the text model with `vocab_only` (hyperparameters
and tokenizer, no weights), so the MTP block's metadata (Tencent's hyperparameters) plus the tokenizer written by
tools/hy4/pack_tokenizer.py stand in for a full GGUF of the model.

    python3 tools/hy4/vocab_gguf.py models/hy4-mtp/Hy4-Flash-mtp-BF16.gguf models/hy4-exl3-3.0/tokenizer \
        models/hy4-exl3-3.0/hy4-vocab.gguf
"""
import json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "third_party", "llama.cpp", "gguf-py"))
from gguf import GGUFReader, GGUFWriter, GGUFValueType  # noqa: E402


def main():
    mtp, tokdir, out = sys.argv[1:4]
    r = GGUFReader(mtp)
    arch = r.fields["general.architecture"].contents()
    w = GGUFWriter(out, arch)
    for k, f in r.fields.items():
        if k.startswith("GGUF.") or k in ("general.architecture", "general.alignment"):
            continue
        t = f.types[0]
        if t == GGUFValueType.ARRAY:
            w.add_key_value(k, f.contents(), t, sub_type=f.types[-1])
        else:
            w.add_key_value(k, f.contents(), t)
    vocab = json.load(open(os.path.join(tokdir, "vocab.json"), encoding="utf-8"))
    toks = [None] * len(vocab)
    for t, i in vocab.items():
        toks[i] = t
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
    print("%s: %d keys, %d tokens, no tensors" % (out, len(r.fields), len(toks)))


if __name__ == "__main__":
    main()
