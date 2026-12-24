import json
import os
import tempfile
import threading
import unittest
from unittest import mock

from serve import server


def mp(v, r):
    return {"sources": ["vram", "ram"], "experts": 2, "layers": [{"layer": 1, "vram": v, "ram": r}]}


class FillFromMap(unittest.TestCase):
    def test_request_routes_are_the_difference(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "map.json")
            svc = mock.Mock(spec=[])
            svc.status_lock = threading.Lock()
            cls = next(c for c in vars(server).values() if isinstance(c, type) and "_fill_from_map" in vars(c))
            with mock.patch.dict(os.environ, {"ALMOND_EXPERT_MAP": path}):
                for v, r, want in (([3, 5], [1, 1], (8, 10)), ([10, 6], [2, 2], (8, 10))):
                    json.dump(mp(v, r), open(path, "w"))
                    os.utime(path, ns=(len(v) + sum(v) * 10**9, sum(v) * 10**9))   # a new mtime each time
                    e = {}
                    cls._fill_from_map(svc, e)
                    self.assertEqual((e["vram_hits"], e["lookups"]), want)
                    self.assertAlmostEqual(e["hit_rate"], round(want[0] / want[1], 3))


if __name__ == "__main__":
    unittest.main()
