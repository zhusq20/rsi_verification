"""Distribute the exact upper triangle of R-Zero's batch BLEU distance."""

import json
import multiprocessing as mp
import sys

import numpy as np
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction


def one_row(i):
    hyp = words[i]
    smoother = SmoothingFunction().method1
    return i, [
        1 - sentence_bleu([ref], hyp, smoothing_function=smoother)
        for ref in words[i + 1 :]
    ]


if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        words = [row["question"].split() for row in json.load(f)]
    matrix = np.zeros((len(words), len(words)))
    with mp.get_context("fork").Pool(24) as pool:
        for i, vals in pool.imap_unordered(one_row, range(len(words))):
            matrix[i, i + 1 :] = matrix[i + 1 :, i] = vals
    np.save(sys.argv[2], matrix)
