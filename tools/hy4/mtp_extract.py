"""Hy4-flash's MTP block (layer 42) out of a GGUF that has one into a small GGUF of its own (all the source's metadata,
only the blk.42 tensors, byte for byte), for --mtp-from of the quantizations that ship without it.
  python tools/hy4/mtp_extract.py SRC_SHARD_1.gguf OUT.gguf"""
import sys; import pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'third_party/llama.cpp/gguf-py'))
import gguf
src, dst = sys.argv[1], sys.argv[2]
r = gguf.GGUFReader(src)
arch = bytes(r.fields['general.architecture'].parts[-1]).decode()
w = gguf.GGUFWriter(dst, arch)
for k, f in r.fields.items():
    if k.startswith('GGUF.') or k.startswith('split.') or k == 'general.architecture': continue
    t = f.types[0]
    if t == gguf.GGUFValueType.ARRAY:
        st = f.types[1]
        vals = [bytes(f.parts[i]).decode() if st == gguf.GGUFValueType.STRING else f.parts[i].tolist()[0] for i in f.data]
        w.add_key_value(k, vals, t, sub_type=st)
    elif t == gguf.GGUFValueType.STRING:
        w.add_key_value(k, bytes(f.parts[f.data[0]]).decode(), t)
    else:
        w.add_key_value(k, f.parts[f.data[0]].tolist()[0], t)
n = 0
for x in r.tensors:
    if not x.name.startswith('blk.42.'): continue
    w.add_tensor(x.name, x.data, raw_shape=x.data.shape, raw_dtype=x.tensor_type); n += 1
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print('tensors', n)
