"""Select held-out statements and official cases without model output."""
import random
import re
import sys
from collections import Counter
from pathlib import Path

from codeforces_pairs import EXCLUDE, unique
from expand_pool import source
from design import OUT, read, save, digest

OLD = OUT.parent / "boundary-cf-v1/400"
FILES = [OLD / name for name in ("train.json", "eval.json", "expanded/items.json")]


def norm(s):
    return re.sub(r"\d+", "#", "".join(s.lower().split()))


def candidate(q):
    if q["id"] in EXCLUDE or not q["rating"] or not 800 <= q["rating"] <= 1800:
        return
    desc, inp, out = (q[k].strip() for k in ("description","input_format","output_format"))
    body = f"{desc}\n\nInput\n\n{inp}\n\nOutput\n\n{out}"
    if re.search(r"http|<img|<image|\.png|\.jpg|[а-яА-Я]|\b(picture|figure|image|illustration|samples?)\b|^\s*examples?\s*:?\s*$",body,re.I|re.M):
        return
    if re.search(r"test\s*case|multiple tests|each test|number of tests|several tests|each query|for each|absolute error|relative error|interactive|any (?:of|one|answer|solution|such|valid|order)|several (?:solutions|answers)|multiple (?:solutions|answers)|(?:print|output|write) any\b",inp+" "+out,re.I):
        return
    seen = {}
    for i,t in enumerate(q["official_tests"]):
        x,y = ((t[k] or "").strip().replace("\r\n","\n") for k in ("input","output"))
        if not x or not re.fullmatch(r"-?[0-9]+",y):
            return
        if max(len(x),len(y)) > 2000:
            continue
        if seen.setdefault(tuple(x.split()), (i,x,y))[2]!=y:
            return
    if len(seen)<8:
        return
    picks=random.Random("new-cf-v1-"+q["id"]).sample(list(seen.values()),8)
    return dict(id="cf-"+q["id"].replace("/","-"),cf_id=q["id"],title=q["title"],rating=q["rating"],prompt=body,examples=[],indices=[i for i,x,y in picks],tests=[[x,y] for i,x,y in picks])


def select(folder):
    old={r["cf_id"]:r for f in FILES for r in read(f)}
    assert len(old)==1418
    for f in ("audit","test"):
        for r in read(OUT.parent/"partial-02"/(f+".json")):
            assert old[r["id"][3:].replace("-","/")]["prompt"]==r["prompt"]
    previous, new=[],[]
    for q in source(folder):
        meta={k:q[k] for k in ("id","title","description","aliases")}
        if q["id"] in old:
            previous.append((meta,old[q["id"]]))
        elif (r:=candidate(q)):
            new.append((meta,r))
    new.sort(key=lambda pair: pair[1]["id"])
    kept=list(unique(previous+new))
    assert len(previous)==len(old) and {r["cf_id"] for r in kept[:len(old)]}==set(old)
    used={norm(q["prompt"]) for q in old.values()}
    rows=[]
    for q in kept[len(old):]:
        k=norm(q["prompt"])
        if k in used:
            continue
        assert q["cf_id"] not in old
        used.add(k)
        rows.append(q)
    # Reviewed on statements and official labels only. Obscured text or digit strings.
    omit = {"171/F","630/L","94/A","1154/E","1102/D","32/B","1009/B","61/A"}
    rows=[q for q in rows if q["cf_id"] not in omit and len({y for _,y in q["tests"]})>1]
    random.Random(20261228).shuffle(rows)
    print(len(new),len(rows),Counter(r["rating"] for r in rows))
    return dict(old_hashes={str(f.relative_to(OLD)):digest(f) for f in FILES},candidates=len(new),rows=rows)


if __name__=="__main__":
    save(Path(sys.argv[2]),select(Path(sys.argv[1])))
