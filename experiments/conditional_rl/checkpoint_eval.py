"""Read a published model independently of subsequent training on the same run."""

import sys
from eval_game import main

if __name__ == "__main__":
    main("C", int(sys.argv[1]), published_snapshot=True)
