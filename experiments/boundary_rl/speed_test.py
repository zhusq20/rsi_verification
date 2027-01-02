"""Deterministic checks on the sign, denominator, visit, and paired differences."""

import numpy as np
from speed import BANDS, feature, compare, summarize


def main():
    # Rows here are complete per-arm batches of four programs on one question.
    good = "P" * 8
    r = "PWPPWPPP"
    b = "WPPPWPPP"
    crash = "WPPPTPPP"
    invalid = "I" * 8
    matched = "WPPPPPPP"

    def one(row):
        return np.array([feature(c) for c in row]).mean(axis=0)

    x = np.array([one([r, good, invalid, r]), one([b, good, invalid, crash])])[
        :, None, None, :
    ]
    y = compare(x)
    assert y["specific"].item() == 0.5 and y["wrong_only"].item() == 0.375
    assert y["preference"].item() == 1 and y["all8"].item() == 0.25
    assert compare(x[::-1])["specific"].item() == -0.5
    assert compare(np.repeat(x[:1], 2, 0))["specific"].item() == 0
    assert (
        compare(np.array([feature(matched), feature(good)])[:, None, None, :])[
            "specific"
        ].item()
        == 0
    )
    # When both types of input pass despite a later failure, there is no preference.
    assert (
        compare(np.array([feature("PPPPWWWW"), feature(good)])[:, None, None, :])[
            "specific"
        ].item()
        == 0
    )
    tensor = np.zeros((2, 3, 12, x.shape[-1]))
    tensor[:, 1, 1:4] = x[:, 0] * np.linspace(1 / 3, 1, 3)[None, :, None]
    out = summarize(compare(tensor), np.array(BANDS))
    assert np.allclose(np.array(out["edge_minus_0"])[:, 0], [0.5, 1 / 6, 0])
    assert np.allclose(np.array(out["edge_minus_8-16"])[:, 0], [0.5, 1 / 6, 0])
    print("Verified training-specific contrast, full denominators and paired trends.")


if __name__ == "__main__":
    main()
