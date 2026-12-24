#!/usr/bin/env python3
"""gguf_tokenizer.py SHARD1.gguf OUT_DIR TOKENIZER_JSON [CHAT_TEMPLATE] - the tokenizer directory Almond's DeepSeek server reads
(vocab.json, merges.txt, token_type.json; tools/models/ds41/export_tokenizer.py's layout) taken from a GGUF's own
tokenizer.ggml.* metadata, so a pack downloaded without the HF checkpoint gets its tokenizer from its first shard
(Unsloth's 1214 shard 1 holds only metadata).  The token types come from the checkpoint's tokenizer.json (3 = special
added token, 4 = added, not special, 1 = normal), as export_tokenizer.py writes them: the GGUF marks the 49
added-not-special ones (<｜User｜>, <｜Assistant｜>, the tool-call markers...) as control (3), which would change how
the server matches them.  CHAT_TEMPLATE (a .jinja) is copied in as chat_template.jinja: the
server renders with DeepSeek's own encoder, the file is a marker.  Needs llama.cpp's gguf-py (third_party)."""
import json, os, shutil, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../third_party/llama.cpp/gguf-py"))
from gguf import GGUFReader  # noqa: E402


def field(r, key):
    f = r.fields[key]
    return [f.parts[i] for i in f.data]


def main():
    src, out = sys.argv[1], sys.argv[2]
    r = GGUFReader(src)
    toks = [bytes(p).decode("utf-8") for p in field(r, "tokenizer.ggml.tokens")]
    merges = [bytes(p).decode("utf-8") for p in field(r, "tokenizer.ggml.merges")]
    tj = json.load(open(sys.argv[3], encoding="utf-8"))
    special = {a["id"] for a in tj["added_tokens"] if a["special"]}
    added = {a["id"] for a in tj["added_tokens"]}
    for a in tj["added_tokens"]:
        if a["id"] >= len(toks) or toks[a["id"]] != a["content"]:
            sys.exit(f"tokenizer.json's added token {a['id']} ({a['content']!r}) is not the GGUF's")
    types = [3 if i in special else 4 if i in added else 1 for i in range(len(toks))]
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump({t: i for i, t in enumerate(toks)}, f, ensure_ascii=False)
    with open(os.path.join(out, "merges.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(merges))   # no newline after the last, as export_tokenizer.py writes it
    with open(os.path.join(out, "token_type.json"), "w") as f:
        json.dump(types, f)
    if len(sys.argv) > 4:
        shutil.copy(sys.argv[4], os.path.join(out, "chat_template.jinja"))
    print(f"{out}: {len(toks)} tokens, {len(merges)} merges")


if __name__ == "__main__":
    main()
