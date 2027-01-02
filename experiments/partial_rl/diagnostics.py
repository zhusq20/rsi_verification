"""Post-hoc output composition and coverage. All denominators include invalid answers."""

from metrics import MODELS, groups, output, stratify, partial, full
from design import OUT, read
from collections import defaultdict


def report(models=MODELS):
    strata = read(OUT / "eligibility.json")
    out = []
    for m in models:
        by = defaultdict(list)
        for k, rs in groups(m):
            rows = rs[32:] if m == "base" else rs
            for band in stratify(strata[k]):
                by[strata[k]["split"], band].append(rows)
        for (split, band), batches in by.items():
            rows = sum(batches, [])
            assert all(
                r["stopped"] or r["length"] == 2048 and r["scores"] == "IIIIIIII"
                for r in rows
            )
            n = len(rows)
            out.append(
                dict(
                    model=m,
                    split=split,
                    band=band,
                    n=len(batches),
                    programs=n,
                    cutoff=sum(not r["stopped"] for r in rows) / n,
                    other_invalid=sum(r["stopped"] and "I" in r["scores"] for r in rows)
                    / n,
                    one_full=sum(any(full(r["scores"]) for r in b) for b in batches),
                    both=sum(
                        any(full(r["scores"]) for r in b)
                        and any(partial(r["scores"]) for r in b)
                        for b in batches
                    ),
                )
            )
    output(OUT / "diagnostics.csv", out)


if __name__ == "__main__":
    report()
