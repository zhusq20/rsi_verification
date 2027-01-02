"""Check the two typeset PDFs, figure companions and internal navigation offline."""

import argparse
from pathlib import Path
import re

import pymupdf

HOME = Path(__file__).resolve().parent


def figure_set():
    charts = set()
    for f in HOME.glob("*.typ"):
        charts.update(re.findall(r'#chart\("([\w-]+)"', f.read_text()))
    assert charts
    for name in sorted(charts):
        stem = HOME / "figures" / name
        for ext in [".pdf", ".svg", ".png", ".md", ".tex"]:
            assert stem.with_suffix(ext).stat().st_size > 100
        description = stem.with_suffix(".md").read_text()
        assert description.startswith("# ") and all(
            "**" + h in description for h in ("Caption", "Conditions", "Interpretation")
        )
        tex = stem.with_suffix(".tex").read_text()
        assert ("{paper/figures/" + name + ".pdf}") in tex
        assert all(
            ("\\" + t) in tex
            for t in (
                r"begin{figure}",
                r"includegraphics",
                r"caption{",
                r"label{",
                r"end{figure}",
            )
        )
        with pymupdf.open(stem.with_suffix(".pdf")) as d:
            assert len(d) == 1
            p = d[0]
            words = p.get_text("words")
            assert words and all(
                (pymupdf.Rect(w[:4]) in p.rect + (-2, -2, 2, 2)) for w in words
            )
    return charts


def audit(file, brief=False):
    with pymupdf.open(file) as d:
        assert not d.needs_pass and not d.is_repaired
        title = d.metadata["title"]
        assert (
            "模型少抄样例后"
            if brief
            else "Beyond Stricter Verification: Restoring Learning Signals under Reward Hacking"
        ) in title
        texts = [p.get_text() for p in d]
        assert all(
            "\ufffd" not in t and "\x00" not in t and "[?]" not in t for t in texts
        )
        by = []
        external = 0
        for i, p in enumerate(d):
            words = p.get_text("words")
            if not brief:
                assert len(words) >= 60, (i + 1, len(words))
            assert len(texts[i]) >= 220, (i + 1, len(texts[i]))
            assert all(pymupdf.Rect(t[:4]) in p.rect for t in words)
            h, w = p.rect.height, p.rect.width
            assert all(
                25 < t[0] and t[2] < w - 25 and t[1] > 12 and t[3] < h - 12
                for t in words
            )
            links = set()
            for link in p.get_links():
                if link["kind"] in (pymupdf.LINK_GOTO, pymupdf.LINK_NAMED):
                    dest = link["page"]
                    assert 0 <= dest < len(d)
                    links.add(dest)
                elif link["kind"] == pymupdf.LINK_URI:
                    assert link["uri"].startswith(("https://", "http://"))
                    external += 1
                else:
                    raise AssertionError((i + 1, link))
            by.append(links)
        if brief:
            assert len(d) >= 3 and all(
                s in "".join(texts) for s in ("214", "138", "621")
            )
            print("brief", len(d), "pages")
            return
        toc = d.get_toc()
        apos = [
            (t[1], t[2] - 1) for t in toc if re.match(r"^Appendix [A-Z]\.\d+ ", t[1])
        ]
        labels = re.findall(r'\("([\w-]+)", "', (HOME / "appendix-map.typ").read_text())
        assert len(apos) == len(labels) and len(set(labels)) == len(labels)
        guide = next(
            t[2] - 1 for t in toc if t[1] == "Guide to the supporting evidence"
        )
        refs = next(t[2] - 1 for t in toc if t[1] == "References")
        assert [p for title, p in apos] == list(range(guide + 1, refs))
        assert by[guide] == {0, *range(guide + 1, refs)}
        assert all(guide in pages for i, pages in enumerate(by) if i != guide)
        assert all("Appendix" in texts[j] for title, j in apos)
        charts = figure_set()
        print(
            "paper",
            len(d),
            "pages,",
            len(apos),
            "appendices,",
            len(charts),
            "figures,",
            sum(map(len, by)),
            "internal destinations across pages,",
            external,
            "external links",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--paper", type=Path, default=HOME / "Beyond-Stricter-Verification.pdf"
    )
    p.add_argument(
        "--brief", type=Path, default=HOME / "Beyond-Stricter-Verification-zh.pdf"
    )
    q = p.parse_args()
    audit(q.paper)
    audit(q.brief, True)
