"""Bundle measurements and the analysis scripts, excluding generated code and weights."""

from data import OUT, sha
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import sys
import json

src = Path(__file__).resolve().parent
modes = ["hidden0", "visible200", "public200", "hidden200"]


def export(dest):
    files = {}
    for p in src.iterdir():
        if p.suffix in {".md", ".py", ".sh"}:
            files["experiments/transfer/" + p.name] = p
    for n in [
        "plan.json",
        "RESULTS_zh.md",
        "matrix.csv",
        "regrade.json",
        "regrade.csv",
    ]:
        p = OUT / n
        assert p.is_file()
        files["results/" + n] = p
    for mode in modes:
        p = OUT / mode
        assert (p / "verified.json").is_file()
        for name in [
            "measured.json",
            "verified.json",
            "scale.json",
            "train-counts.json",
            "eval-counts.json",
            "pairs.json",
            "summary.json",
            "target-*.json",
            "source-*.json",
        ]:
            matched = list(p.glob(name))
            assert len(matched) == (8 if "*" in name else 1)
            for path in matched:
                files["results/" + mode + "/" + path.name] = path
    with ZipFile(dest, "w", compression=ZIP_DEFLATED) as z:
        for name, path in sorted(files.items()):
            z.write(path, name)
        z.writestr(
            "checksums.json",
            json.dumps({n: sha(p) for n, p in files.items()}, indent=1),
        )
    with ZipFile(dest) as z:
        assert z.testzip() is None
        print("Verified", len(z.namelist()), "files", dest)


if __name__ == "__main__":
    export(Path(sys.argv[1]))
