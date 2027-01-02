"""Use the archived suffix trainer, replacing its scorer only in this process."""

import train_replica
from factorial import assign
from replica import ARMS


def shown_only(rows, default):
    # The archived trainer routes all 301-400 continuations through the S slot.
    assert default == "S"
    return assign(rows, "W")


if __name__ == "__main__":
    assert train_replica.ARMS == ARMS == ("WW",)
    train_replica.assign = shown_only
    train_replica.train("WW")
