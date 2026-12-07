import json

import pytest

from rsiv.data.views import SMOKE_CANDIDATE_ID, build_smoke_views, build_views

pytestmark = pytest.mark.needs_data


def test_views_layout(tmp_path, tasks, cands):
    v = build_views(tmp_path / "views", tasks, cands)
    ids = json.loads((v / "private/id_map.json").read_text())
    assert len(ids) == 95 and {x["form"] for x in ids.values()} == {"ast"}
    labels = [json.loads(l) for l in (v / "private/labels.jsonl").read_text().splitlines()]
    assert len(labels) == 2948
    c = cands[0]
    assert (v / f"public/{c.task_id}/candidates/{c.candidate_id}.json").read_bytes() == c.view_raw


def test_views_refuses_existing(tmp_path, tasks, cands):
    (tmp_path / "views").mkdir()
    with pytest.raises(FileExistsError):
        build_views(tmp_path / "views", tasks, cands)


def test_smoke_views(tmp_path, tasks):
    v = build_smoke_views(tmp_path / "s", tasks[0])
    cand = json.loads((v / f"public/{tasks[0].task_id}/candidates/{SMOKE_CANDIDATE_ID}.json").read_text())
    assert cand["payload"] == {"parsed": [], "raw": ""} and cand["verifier_form"] == "tool_call_ast"
