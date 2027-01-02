"""One release model per run, with the original release tensor checks."""

import sys
from experiments.hidden_confirm.from_zero.worker import run
import online
from study import HERE, RUN

if __name__ == "__main__":
    assert online.RUN == RUN and online.HERE == HERE
    run(int(sys.argv[1]), sys.argv[2])
