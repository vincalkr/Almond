#!/usr/bin/env python3
"""Hy4's tokenizer directory (the server's format: vocab.json, merges.txt, token_type.json, tokenizer.json,
chat_template.jinja, as tools/common/almond_tokenizer.py writes from a GGUF) from the EXL3 pack's own Hugging Face files,
so that the pack alone serves Hy4 (no GGUF downloaded for its tokenizer).

    python3 tools/models/hy4/pack_tokenizer.py models/hy4-exl3-3.0 models/hy4-exl3-3.0   -> models/hy4-exl3-3.0/tokenizer/
"""
import json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "qwen"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import almond_tokenizer as AT  # noqa: E402

def main():
    src, out = sys.argv[1], os.path.join(sys.argv[2], "tokenizer")
    h = json.load(open(os.path.join(src, "tokenizer.json"), encoding="utf-8"))
    cfg = json.load(open(os.path.join(src, "tokenizer_config.json"), encoding="utf-8"))
    m = h["model"]
    vocab = dict(m["vocab"])
    added = {a["id"]: a for a in h.get("added_tokens", [])}
    for i, a in added.items():
        vocab[a["content"]] = i
    n = max(vocab.values()) + 1
    toks = [None] * n
    for t, i in vocab.items():
        toks[i] = t
    if any(t is None for t in toks):
        sys.exit("pack_tokenizer: the vocabulary has holes")
    # GGUF token types: 1 normal, 3 control (special added tokens), 4 user-defined (other added tokens)
    types = [1] * n
    for i, a in added.items():
        # the GGUFs mark the two placeholders Hugging Face leaves non-special (no 13, no 14) as control too
        types[i] = 3 if a.get("special") or "hy_place" in a["content"] else 4
    merges = [" ".join(x) if isinstance(x, list) else x for x in m["merges"]]
    ids = lambda key: vocab.get(cfg[key]) if isinstance(cfg.get(key), str) else None
    special = {k2: ids(k1) for k1, k2 in (("bos_token", "tokenizer.ggml.bos_token_id"),
                                           ("eos_token", "tokenizer.ggml.eos_token_id"),
                                           ("pad_token", "tokenizer.ggml.padding_token_id")) if ids(k1) is not None}
    os.makedirs(out, exist_ok=True)
    json.dump({t: i for i, t in enumerate(toks)}, open(os.path.join(out, "vocab.json"), "w", encoding="utf-8"), ensure_ascii=False)
    open(os.path.join(out, "merges.txt"), "w", encoding="utf-8").write("\n".join(merges))
    json.dump(types, open(os.path.join(out, "token_type.json"), "w"))
    cfg_out = {"model": "gpt2", "pre": "hy_v4", "vocab_size": n, "n_merges": len(merges), "special_ids": special,
               "add_bos_token": False, "pre_pattern": AT.QWEN35_PATTERN,
               "pre_pattern_source": ".ref/llama.cpp src/llama-vocab.cpp L396 (LLAMA_VOCAB_PRE_TYPE_QWEN35)"}
    json.dump(cfg_out, open(os.path.join(out, "tokenizer.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    tpl = os.path.join(src, "chat_template.jinja")
    open(os.path.join(out, "chat_template.jinja"), "w", encoding="utf-8").write(open(tpl, encoding="utf-8").read())
    print("%s: vocab %d, merges %d, specials %s" % (out, n, len(merges), special))
    return special

if __name__ == "__main__":
    main()
