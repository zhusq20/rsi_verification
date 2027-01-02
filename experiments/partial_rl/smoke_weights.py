from pathlib import Path
import tempfile
import torch
import weights


class Fixture:
    def state_dict(self):
        x = {
            k: torch.from_numpy(v.copy()).view(torch.bfloat16)
            for k, v in weights.reference()
        }
        x["lm_head.weight"] = x["model.embed_tokens.weight"]
        x["model.embed_tokens.weight"][1, 2] = 7.0
        return x


with tempfile.TemporaryDirectory() as tmp:
    weights.OUT = Path(tmp) / "test"
    weights.WORK = Path(tmp) / "work"
    (weights.OUT / "A").mkdir(parents=True)
    weights.path("A", 1).parent.mkdir(parents=True)
    weights.pack(Fixture(), "A", 1)
    x = weights.restore("A", 1)
    assert x["lm_head.weight"][1, 2] == 7.0
    print("delta roundtrip passed", len(x))
