"""Route the shared isolated verifier to the main run's own frozen files."""

import sys
from experiments.hidden_confirm.verifier import main
from study import FIRST

if __name__ == "__main__":
    assert FIRST == 1
    main(sys.argv[1])
