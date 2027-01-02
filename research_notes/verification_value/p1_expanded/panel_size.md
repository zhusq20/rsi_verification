# Development panel size and cross-question test selection

![Development panel size and gain](panel_size.png)

The left panel measures how often the two halves agree on the sign of the one-step preference change across 24 distinct interventions. The right panel compares selecting an extra test using one half and evaluating on the other with choosing a test uniformly at random. Gains use natural log probability per response token, multiplied by one million. The four training batches have equal weight. The directions are swapped and averaged.

The fixed sets expand in the original hash order. The resampled sets draw disjoint halves from a pool of 157, increasing the size of each half within each draw. Each point averages 5,000 splits. At 157 questions both lines use the same pool with separate split seeds. All splits exclude questions in the current training batch. Repeated splits describe sensitivity to the development set and do not represent independent training runs.

The large deficit on the original 24 questions is sensitive to which questions were chosen. At the largest size both estimates are close to zero, with no consistent gain over random selection.

[Vector figure](panel_size.pdf) · [LaTeX](panel_size.tex) · [Data](sizes.csv) · [Plot script](../p1_size_plot.py)
