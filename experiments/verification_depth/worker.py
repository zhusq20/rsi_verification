"""Use the same optimizer, sampler, loader and restart path as sequential4."""

import sys
from experiments.hidden_confirm.from_zero.worker import run
from study import ARMS

if __name__ == "__main__":
    assert sys.argv[2] in ARMS and sys.argv[2] != "sequential4"
    run(int(sys.argv[1]), sys.argv[2])
