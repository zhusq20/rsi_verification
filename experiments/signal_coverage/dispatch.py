"""Use the existing two-slot vacant-device scheduler; finish one seed's arms first."""

import sys
from experiments.hidden_confirm import dispatch as base
from study import ARMS, SEEDS

if __name__ == "__main__":
    base.JOBS = [(seed, arm) for seed in SEEDS for arm in ARMS]
    if len(sys.argv) > 1:
        assert sys.argv[1] == "guard"
        sys.exit(base.run_guard(int(sys.argv[2]), *sys.argv[3:]))
    base.main()
