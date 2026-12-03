#!/usr/bin/env python3
"""KL and top-1 agreement between two top-64 log-prob files (Almond's hy4 --ppl-save format: per scored row 64 int32
ids then 64 float32 log-probs), the same arithmetic as --ppl-ref: the reference's 64 ids renormalized on both sides.

    python3 local/hy4-topk-kl.py REF.bin OTHER.bin
"""
import struct
import sys
import math

K = 64
ROW = K * 8


def rows(path):
    with open(path, "rb") as f:
        while True:
            b = f.read(ROW)
            if len(b) < ROW:
                return
            yield struct.unpack("<%di" % K, b[:K * 4]), struct.unpack("<%df" % K, b[K * 4:])


kl = agree = n = 0
for (ti, tl), (oi, ol) in zip(rows(sys.argv[1]), rows(sys.argv[2])):
    other = dict(zip(oi, ol))
    floor = ol[-1]                      # an id outside the other's top-64 gets at most its 64th log-prob
    pt = [math.exp(x) for x in tl]
    po = [math.exp(other.get(i, floor)) for i in ti]
    zt, zo = sum(pt), sum(po)
    kl += sum(p / zt * (math.log(p / zt) - math.log(max(q / zo, 1e-30))) for p, q in zip(pt, po))
    agree += ti[0] == oi[0]
    n += 1
print("KL %.5f, top-1 agreement %.2f%% over %d rows" % (kl / max(n, 1), 100.0 * agree / max(n, 1), n))
