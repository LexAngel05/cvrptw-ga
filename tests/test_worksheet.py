"""The hand worksheet (hoja a mano del proyecto) as a test suite.

Run from the project root:  python -m unittest -v
"""
import itertools
import os
import tempfile
import unittest

from src.baselines import i1
from src.decoder import decode
from src.ga import ScriptedChoices, run_ga
from src.instance import Instance, read_solomon
from src.objective import evaluate, objective, total_distance
from src.operators import ox

D = [
    [0, 4, 5, 4, 4, 4, 2],
    [4, 0, 6, 8, 8, 5, 2],
    [5, 6, 0, 5, 8, 9, 4],
    [4, 8, 5, 0, 4, 8, 6],
    [4, 8, 8, 4, 0, 5, 6],
    [4, 5, 9, 8, 5, 0, 5],
    [2, 2, 4, 6, 6, 5, 0],
]


def worksheet():
    return Instance(
        name="worksheet",
        demand=[0, 4, 3, 4, 3, 4, 2],
        ready=[0] * 7,
        due=[10**9, 12, 20, 16, 30, 30, 8],
        service=[0] * 7,
        Q=12, K=2, D=D, penalty=100,
    )


def p(s):
    return [int(ch) for ch in s]


def s(perm):
    return "".join(map(str, perm))


class TestDecoder(unittest.TestCase):
    def test_examples(self):
        inst = worksheet()
        cases = {
            "142563": ([[1, 4, 2], [5], [6, 3]], 45, 145),
            "324615": ([[3, 2, 4], [6, 1, 5]], 34, 34),
            "625314": ([[6, 2, 5], [3, 1, 4]], 43, 43),
            "615234": ([[6, 1, 5], [2, 3, 4]], 31, 31),
        }
        for perm, (routes, dist, f) in cases.items():
            r = decode(inst, p(perm))
            self.assertEqual(r, routes, perm)
            self.assertEqual(total_distance(inst, r), dist, perm)
            self.assertEqual(objective(inst, r), f, perm)

    def test_global_optimum_brute_force(self):
        inst = worksheet()
        fs = {s(q): evaluate(inst, q)[0] for q in itertools.permutations(range(1, 7))}
        self.assertEqual(len(fs), 720)
        self.assertEqual(min(fs.values()), 31)
        self.assertEqual(fs["615234"], 31)  # 234615 ties: same two routes, swapped


class TestOX(unittest.TestCase):
    def test_worksheet_examples(self):
        # 1-based inclusive positions in the worksheet -> 0-based here
        self.assertEqual(s(ox(p("653412"), p("316524"), 2, 3)), "163452")
        self.assertEqual(s(ox(p("316524"), p("653412"), 2, 3)), "346512")
        self.assertEqual(s(ox(p("514263"), p("625314"), 2, 4)), "534261")
        self.assertEqual(s(ox(p("625314"), p("514263"), 2, 4)), "425316")

    def test_wrap_is_permutation(self):
        c = ox(p("653412"), p("316524"), 2, 3, fill="wrap")
        self.assertEqual(c[2:4], [3, 4])
        self.assertEqual(sorted(c), list(range(1, 7)))

    def test_child_fitness(self):
        inst = worksheet()
        self.assertEqual(evaluate(inst, p("163452"))[0], 39)
        self.assertEqual(evaluate(inst, p("346512"))[0], 138)


class TestI1(unittest.TestCase):
    def test_simplified(self):
        inst = worksheet()
        routes = i1(inst, mu=1, lam=0, a1=1, a2=0, seed_rule="due")
        self.assertEqual(routes, [[1, 6, 2, 4], [5, 3]])
        self.assertEqual(objective(inst, routes), 38)


def pair(t1, t2, cut, inv1=None, sw1=None, inv2=None, sw2=None):
    """One offspring pair from the worksheet tape, converted to 0-based."""
    z = lambda xy: None if xy is None else (xy[0] - 1, xy[1] - 1)
    return [
        ("tournament", [i - 1 for i in t1]),
        ("tournament", [i - 1 for i in t2]),
        ("crossover", z(cut)),
        ("inversion", z(inv1)), ("swap", z(sw1)),
        ("inversion", z(inv2)), ("swap", z(sw2)),
    ]


TAPE = (
    pair((5, 1), (3, 4), (3, 5))
    + pair((5, 4), (4, 1), (4, 5), inv2=(1, 4))
    + pair((5, 1), (2, 1), (2, 3), sw2=(2, 5))
    + pair((6, 4), (1, 5), (3, 4))
    + pair((4, 1), (1, 6), (2, 3), inv2=(3, 6))
    + pair((4, 5), (6, 2), (3, 5), sw2=(5, 6))
)

GEN0 = ["142563", "345261", "625314", "365412", "514263", "523146"]


class TestGATape(unittest.TestCase):
    def test_full_run(self):
        inst = worksheet()
        res = run_ga(inst, pop_size=6, generations=3, choices=ScriptedChoices(TAPE),
                     initial=[p(x) for x in GEN0], keep_populations=True)
        expected = [
            GEN0,
            ["625314", "345261", "534261", "425316", "365412", "456312"],
            ["625314", "345261", "625314", "615324", "256314", "465312"],
            ["615324", "625314", "615234", "624315", "465321", "135246"],
        ]
        self.assertEqual([[s(q) for q in pop] for pop in res.populations], expected)
        self.assertEqual([f for _, f in res.history], [43, 43, 34, 31])
        self.assertEqual(res.evals, 18)
        self.assertEqual(res.best_f, 31)
        self.assertEqual(res.routes, [[6, 1, 5], [2, 3, 4]])

    def test_random_baseline_same_budget(self):
        inst = worksheet()
        extra = ["236145", "134526", "152643", "546231", "245316", "362541",
                 "652341", "465321", "642135", "432156", "251463", "152364"]
        perms = GEN0 + extra
        self.assertEqual(len(perms), 18)
        best = min(perms, key=lambda q: evaluate(inst, p(q))[0])
        self.assertEqual(best, "152643")
        self.assertEqual(evaluate(inst, p(best)), (39, [[1, 5, 2], [6, 4, 3]]))


class TestParser(unittest.TestCase):
    def test_solomon_format(self):
        text = """C101

VEHICLE
NUMBER     CAPACITY
  25         200

CUSTOMER
CUST NO.  XCOORD.   YCOORD.    DEMAND   READY TIME  DUE DATE   SERVICE   TIME

    0      40         50          0          0       1236          0
    1      45         68         10        912        967         90
    2      45         70         30        825        870         90
    3      42         66         10         65        146         90
"""
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "C101.txt")
            with open(path, "w") as f:
                f.write(text)
            inst = read_solomon(path, n_customers=2, K=3)
        self.assertEqual(inst.n, 2)
        self.assertEqual((inst.Q, inst.K), (200, 3))
        self.assertEqual(inst.due, [1236, 967, 870])
        self.assertAlmostEqual(inst.D[0][1], (25 + 18**2) ** 0.5)


if __name__ == "__main__":
    unittest.main()
