"""A vocabulary-only GGUF of a model whose architecture llama.cpp does not know: every metadata key of SRC, the
architecture renamed to ARCH (its keys with it), no tensors.  almond-vision loads its text model with vocab_only; for
SenseNova-Loop-9B (sensenova_loop) it reads this one (ARCH qwen35, the same tokenizer).
  python tools/qwen/vocab_gguf.py SRC.gguf OUT.gguf qwen35"""
import sys; import pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'third_party/llama.cpp/gguf-py'))
import gguf
src,dst,arch=sys.argv[1],sys.argv[2],sys.argv[3]
r=gguf.GGUFReader(src)
old=bytes(r.fields['general.architecture'].parts[-1]).decode()
w=gguf.GGUFWriter(dst,arch)
for k,f in r.fields.items():
    if k.startswith('GGUF.') or k=='general.architecture': continue
    nk=arch+k[len(old):] if k.startswith(old+'.') else k
    t=f.types[0]
    if t==gguf.GGUFValueType.ARRAY:
        st=f.types[1]
        vals=[bytes(f.parts[i]).decode() if st==gguf.GGUFValueType.STRING else f.parts[i].tolist()[0] for i in f.data]
        w.add_key_value(nk,vals,t,sub_type=st)
    elif t==gguf.GGUFValueType.STRING: w.add_key_value(nk,bytes(f.parts[f.data[0]]).decode(),t)
    else: w.add_key_value(nk,f.parts[f.data[0]].tolist()[0],t)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
