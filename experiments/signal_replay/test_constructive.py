"""Isolated smoke tests and exhaustive checks for the three constructive tasks."""

from itertools import combinations, product
import tempfile
import subprocess
import sys
from pathlib import Path

from remaining_cases.constructive import VALIDATORS, ExpectedOutput, different_color
from batch_judge import private_runner


def cases():
    yield (
        "train2711",
        "2\n",
        ["2 1 1 2 2", "4 " + "1 2 1 2 " * 4],
        [
            "1 1",
            "2 1 1 1 2",
            "2 1 1 2 2 2",
            "999 1",
            "AA",
        ],
    )
    yield (
        "train3983",
        "3 2\n2 2 3\n1 2\n2 3\n",
        [
            "WBW 2 3",
            "BWW 2 1",
            "WBB 2 1",
        ],
        [
            "-1",
            "BBB 2 1",
            "BBW 2 1",
            "BBB 2 3",
            "WBW 2 2",
            "WBW 2 3 0",
            "WWA 2 1",
            "WBW 2 -3",
        ],
    )
    yield "train3983", "3 2\n1 2 1\n1 2\n2 3\n", ["-1"], ["WBW 1 1", "-1 0", "BBW 1 2"]
    yield (
        "train4312",
        "2 3 2\n",
        ["RYB RGB", "GBY GRY"],
        ["RRR RRR", "RYB GRB", "RYB GB", "XXX RGY", "RYB RGB Q"],
    )


def sandbox_check():
    with tempfile.TemporaryDirectory() as tmp:
        run = private_runner(tmp)
        for task, test, good, bad in cases():
            expected = ExpectedOutput(test, VALIDATORS[task])
            for t in good + bad:
                answer = run(f"print({t!r})", (test, expected))
                assert answer == ("pass" if t in good else "wrong"), (task, t, answer)


def test_sandbox_check():
    # Keep the private namespace in a child, independent of test order.
    subprocess.run([sys.executable, str(Path(__file__).resolve()), "smoke"], check=True)


def test_no_solution():
    # Exhaust the connected simple graphs on three vertices. For desired
    # lengths <=3 no larger edge is needed, as it cannot lie on a witness.
    for edges in [*combinations([(0, 1), (0, 2), (1, 2)], 2), ((0, 1), (0, 2), (1, 2))]:
        reachable = set()
        for weights in product(range(1, 4), repeat=len(edges)):
            dist = [[0 if i == j else 99 for i in range(3)] for j in range(3)]
            for (u, v), w in zip(edges, weights):
                dist[u][v] = dist[v][u] = w
            for i in range(3):
                for j in range(3):
                    for k in range(3):
                        if len({i, j, k}) == 3:
                            dist[i][j] = min(dist[i][j], dist[i][k] + dist[k][j])
            for lonely in range(3):
                ds = [dist[lonely][i] for i in range(3)]
                ds[lonely] = min(x for x in ds if x)
                reachable.add(tuple(ds))
        for ds in product(range(1, 4), repeat=3):
            data = [3, len(edges), *ds, *[v + 1 for e in edges for v in e]]
            x = " ".join(map(str, data))
            assert different_color(x, [b"-1"]) == (ds not in reachable)


if __name__ == "__main__":
    assert sys.argv[1:] == ["smoke"]
    sandbox_check()
