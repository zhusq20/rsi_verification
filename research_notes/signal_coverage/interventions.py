"""Mechanism diagnostics ONLY. Extra paid tests are needed beyond the 128 cap.

Inputs are the four paid test outcomes per answer in shared test order.
No held-out audit is accepted. Each returned arm maps group -> (winner, loser).
Run the budgeted selector before exposing the matrix, then supply its output.
"""


def build(outcomes, order, budgeted, rng):
    common1, common4, noise, recovered = {}, {}, {}, {}
    for g, (matrix, perm, pair) in enumerate(
        zip(outcomes, order, budgeted, strict=True)
    ):
        if (
            sorted(perm) != list(range(4))
            or len(matrix) != 4
            or any(
                len(row) != 4 or any(type(bit) is not bool for bit in row)
                for row in matrix
            )
        ):
            raise ValueError(
                "expected four candidates with four Boolean paid checks each"
            )
        # Mirror confirm4: pop the first three live candidates LIFO, then try slot four.
        ranking = list(perm[:3])[::-1] + [perm[3]]
        weak = next((a for a in ranking if matrix[a][0]), None)
        strong = next((a for a in ranking if all(matrix[a])), None)
        loser = next((a for a in perm if not matrix[a][0]), None)
        if loser is not None and weak is not None:
            if strong is None:
                noise[g] = weak, loser
            else:
                common1[g] = weak, loser
                common4[g] = strong, loser
        elif loser is None and strong is not None:
            late = next((a for a in perm if not all(matrix[a])), None)
            if late is not None:
                recovered[g] = strong, late
        if pair is not None and common4.get(g) != pair:
            raise ValueError("budgeted pair differs from unlimited confirm4")
    d = {g: pair for g, pair in enumerate(budgeted) if pair is not None}
    full = common4 | recovered
    subset = rng.sample(sorted(full), len(d))
    return {
        "W": common1 | noise,
        "X": common4 | noise,
        "U": common4,
        "D": d,
        "H": full,
        "HN": full | noise,
        "L": {g: full[g] for g in subset},
    }
