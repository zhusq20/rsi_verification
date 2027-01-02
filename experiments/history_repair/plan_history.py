"""Equal strict suffix, separate on-policy generation at step 301."""
import os
from pathlib import Path
from freeze import CACHE, OUT, P0, PREFIX, SOURCE, SEED, RUNS, original, ORIGINAL
from selection import read, sha, save, records, FIRST, LAST

HERE = Path(__file__).resolve().parent
WS = RUNS / "p0-codecontests-replay-01-s42"
PLAN = OUT / "plan.json"
ARMS = ("SS", "Skip-S")
START = SOURCE / "matched/model-200.pt"
D_META = PREFIX / "D/model-300.json"

def setup():
    assert SEED == 42 and OUT.name == "p0-codecontests-replay-history01-s42"
    assert Path(os.environ["OUT"]) == OUT
    OUT.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True, mode=0o700)
    for a in ARMS:
        (OUT/a).mkdir(exist_ok=True)
        (CACHE/a).mkdir(exist_ok=True)
    link = Path(os.environ['WORK'])/OUT.name
    if not link.is_symlink():
        link.symlink_to(CACHE,target_is_directory=True)
    assert link.resolve() == CACHE
    ws=read(WS/'plan.json')
    assert sha(D_META)==read(PREFIX/'D/verified-300.json')['meta']
    assert sha(WS/'schedule.jsonl')==ws['schedule_sha256']
    assert sha(WS/'S/model-400.json')==read(WS/'S/verified-400.json')['meta']
    assert ws['train_sha256']==ORIGINAL['files']['train.jsonl']
    assert records(WS/'schedule.jsonl')==original()[1]
    plan={k:ws[k] for k in ('model','seed','algorithm','answers','decode','first','last','limit','lr','optimizer','questions','reward','sampling','schedule_sha256','temperature','train_sha256')}
    plan.update(sampling="Seed 42000000 + 128 * step + index. Each arm samples independently from its own policy, including step 301.",
                sources={"SS":dict(file=str(D_META.relative_to(RUNS)),sha=sha(D_META),raw=read(D_META)['raw']),
                         "Skip-S":dict(file=str(START.relative_to(RUNS)),sha=ORIGINAL["source_sha256"])},
                reference=sha(WS/'S/model-400.json'),replay_weight=0,
                files={str(f.relative_to(HERE.parents[1])):sha(f) for f in [HERE/'run_history.py', HERE/'plan_history.py',P0/'judge_pair.py', *[P0.parent/'signal_replay'/s for s in ('objective.py','selection.py','train_replay.py')]]})
    save(PLAN,plan,freeze=True)

def load():
    plan=read(PLAN)
    for path,digest in plan['files'].items():
        assert sha(HERE.parents[1]/path)==digest
    assert sha(WS/'schedule.jsonl')==plan['schedule_sha256']
    pool,schedule=original()
    assert records(WS/'schedule.jsonl')==schedule
    assert plan['first']==FIRST and plan['last']==LAST and plan['seed']==SEED
    return plan,pool,schedule

if __name__=='__main__':
    setup()
    print(PLAN)
