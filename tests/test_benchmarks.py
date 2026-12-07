"""Our parser + distance must reproduce SINTEF's best-known solutions exactly."""
import unittest
from pathlib import Path

from src.baselines import schedule
from src.instance import read_solomon
from src.objective import total_distance

DATA = Path(__file__).resolve().parent.parent / "data"


class TestBKS(unittest.TestCase):
    def test_200_customer_bks(self):
        for name, vehicles, dist in [("c1_2_1", 20, 2704.57), ("r1_2_1", 20, 4784.11),
                                     ("rc1_2_1", 18, 3602.80)]:
            inst = read_solomon(DATA / f"{name}.txt")
            text = (DATA / "bks_solutions" / f"{name}.txt").read_text(encoding="latin-1")
            routes = [list(map(int, ln.split(":")[1].split()))
                      for ln in text.splitlines() if ln.startswith("Route")]
            self.assertEqual(len(routes), vehicles, name)
            self.assertEqual(sorted(c for r in routes for c in r), inst.customers, name)
            self.assertTrue(all(schedule(inst, r) for r in routes), name)
            self.assertAlmostEqual(total_distance(inst, routes), dist, places=2, msg=name)

    def test_25_customer_cut(self):
        for name in ("c101", "r101", "rc101"):
            inst = read_solomon(DATA / f"{name}.txt", n_customers=25)
            self.assertEqual(inst.n, 25)


if __name__ == "__main__":
    unittest.main()
