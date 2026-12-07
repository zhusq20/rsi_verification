import gzip
import json
import threading

import pytest

from rsiv.store import ConfigMismatch, RunStore


def test_roundtrip(tmp_path):
    s = RunStore(tmp_path / "r")
    s.append("generations", {"a": 1, "t": "héllo"})
    s.append("generations", {"a": 2})
    assert s.rows("generations") == [{"a": 1, "t": "héllo"}, {"a": 2}]
    assert s.rows("missing") == []
    assert "héllo" in (tmp_path / "r" / "generations.jsonl").read_text("utf-8")


def test_trailing_partial_line_ignored(tmp_path):
    s = RunStore(tmp_path)
    s.append("t", {"a": 1})
    s.append("t", {"a": 2})
    with open(tmp_path / "t.jsonl", "a") as f:
        f.write('{"a": 1')
    assert len(s.rows("t")) == 2


def test_torn_tail_truncated_before_append(tmp_path):
    s = RunStore(tmp_path)
    s.append("t", {"a": 1})
    s.append("t", {"a": 2})
    with open(tmp_path / "t.jsonl", "a") as f:
        f.write('{"a": 1')
    s2 = RunStore(tmp_path)
    s2.append("t", {"a": 3})
    assert s2.rows("t") == [{"a": 1}, {"a": 2}, {"a": 3}]
    s2.append("t", {"a": 4})
    assert len(s2.rows("t")) == 4


def test_corrupt_middle_line_raises(tmp_path):
    (tmp_path / "t.jsonl").write_text('{"a": 1}\n{oops\n{"a": 3}\n')
    with pytest.raises(ValueError, match=r"t.*line 2"):
        RunStore(tmp_path).rows("t")


def test_bad_table_name(tmp_path):
    s = RunStore(tmp_path)
    for bad in ["../x", "A", "a.b", "", "a1"]:
        with pytest.raises(ValueError):
            s.append(bad, {})
        with pytest.raises(ValueError):
            s.rows(bad)


def test_put_text_idempotent_and_gzipped(tmp_path):
    s = RunStore(tmp_path)
    sha = s.put_text("héllo")
    assert s.put_text("héllo") == sha
    p = tmp_path / "blobs" / sha[:2] / f"{sha}.txt.gz"
    assert gzip.decompress(p.read_bytes()).decode() == "héllo"
    assert s.get_text(sha) == "héllo"
    import hashlib
    assert sha == hashlib.sha256("héllo".encode()).hexdigest()
    assert [q.name for q in p.parent.iterdir()] == [p.name]


def test_put_text_leaves_no_partial_on_failure(tmp_path, monkeypatch):
    s = RunStore(tmp_path)
    import os
    def boom(*a, **k):
        raise OSError("killed")
    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        s.put_text("x")
    monkeypatch.undo()
    assert not list((tmp_path / "blobs").rglob("*.txt.gz"))
    sha = s.put_text("x")
    assert s.get_text(sha) == "x"


def test_get_text_rejects_path(tmp_path):
    s = RunStore(tmp_path)
    with pytest.raises(ValueError):
        s.get_text("../x")
    with pytest.raises(FileNotFoundError):
        s.get_text("0" * 64)


def test_concurrent_appends(tmp_path):
    s = RunStore(tmp_path)

    def work(i):
        for j in range(200):
            s.append("t", {"i": i, "j": j, "pad": "x" * 100})

    ts = [threading.Thread(target=work, args=(i,)) for i in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(s.rows("t")) == 1600


def test_append_many_keeps_each_batch_together(tmp_path):
    s = RunStore(tmp_path)
    s.append("t", {"i": -1, "j": 0})
    s.append_many("t", [])

    def work(i):
        for _ in range(20):
            s.append_many("t", [{"i": i, "j": j} for j in range(30)])

    ts = [threading.Thread(target=work, args=(i,)) for i in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    rows = s.rows("t")
    assert rows[0] == {"i": -1, "j": 0} and len(rows) == 1 + 8 * 20 * 30
    for k in range(1, len(rows), 30):
        batch = rows[k:k + 30]
        assert batch == [{"i": batch[0]["i"], "j": j} for j in range(30)]


def test_append_many_truncates_a_torn_tail_first(tmp_path):
    RunStore(tmp_path).append("t", {"a": 1})
    with open(tmp_path / "t.jsonl", "a") as f:
        f.write('{"a": 2')
    s = RunStore(tmp_path)
    s.append_many("t", [{"a": 3}, {"a": 4}])
    assert s.rows("t") == [{"a": 1}, {"a": 3}, {"a": 4}]


def test_init_conflict(tmp_path):
    s = RunStore(tmp_path / "r")
    s.init({"a": 1})
    s.init({"a": 1})
    with pytest.raises(ValueError):
        s.init({"a": 2})
    d = json.loads((tmp_path / "r" / "run.json").read_text())
    assert d["config"] == {"a": 1} and d["identity"] == {"a": 1} and len(d["identity_sha256"]) == 64
    assert d["created"]
    assert not list((tmp_path / "r").glob("*.tmp*"))


def test_init_hashes_only_the_identity(tmp_path):
    s = RunStore(tmp_path / "r")
    s.init({"a": 1, "workers": 4}, identity={"a": 1, "b": [1, 2]})
    s.init({"a": 1, "workers": 2}, identity={"b": [1, 2], "a": 1})   # the record may differ: resumes
    assert json.loads((tmp_path / "r" / "run.json").read_text())["config"] == {"a": 1, "workers": 4}
    with pytest.raises(ConfigMismatch) as e:
        s.init({"a": 1}, identity={"a": 2, "b": [1, 2], "c": 0})
    assert e.value.keys == ["a", "c"] and "differing keys: a, c" in str(e.value)


def test_init_refuses_a_run_json_without_identity(tmp_path):
    (tmp_path / "run.json").write_text(json.dumps({"config": {"a": 1}, "config_sha256": "0" * 64}))
    with pytest.raises(ConfigMismatch, match="no identity record"):
        RunStore(tmp_path).init({"a": 1})


def test_bundle_dir(tmp_path):
    s = RunStore(tmp_path)
    p = s.bundle_dir("m__t__s0")
    assert p == tmp_path / "bundles" / "m__t__s0" and not p.exists()


def test_replay_out_never_in_use(tmp_path):
    s = RunStore(tmp_path)
    a = s.replay_out("v")
    assert a == tmp_path / "replays" / "v.jsonl" and a.parent.is_dir() and not a.exists()
    a.with_name("v.jsonl.decisions").write_text("")
    b = s.replay_out("v")
    assert b.name == "v.r1.jsonl"
    b.write_text("")
    assert s.replay_out("v").name == "v.r2.jsonl"
    a.with_name("v.r2.jsonl.decisions").write_text("")
    assert s.replay_out("v").name == "v.r3.jsonl"
    # A runner that died before writing any output still leaves its log, which replay refuses to reuse.
    a.with_name("v.r3.log").write_text("")
    assert s.replay_out("v").name == "v.r4.jsonl"


@pytest.mark.parametrize("bad", ["a/b", "a\0b", ".", ".."])
def test_bad_verifier_id(tmp_path, bad):
    s = RunStore(tmp_path)
    with pytest.raises(ValueError):
        s.bundle_dir(bad)
    with pytest.raises(ValueError):
        s.replay_out(bad)
