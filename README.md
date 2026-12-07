# Learning to predict the distractor slowed cue recall

The cue-only GRU took 70 updates on average to reach sustained 90% recall. Adding a next-distractor prediction loss raised that to 78.75 updates across 16 paired seeds (mean difference 8.75, 95% seed-bootstrap interval 5.63–11.88).

![Fraction of runs still below the sustained-recall criterion, by training objective and evaluation update](study/acquisition.png)

The entrance cue determines the turn. The intervening symbols follow a learnable pattern independent of that cue. Both objectives used the same width-12 GRU and the same evaluation visits every ten updates. Measuring every update later gave a difference of 8.81 updates under an eleven-consecutive-pass rule. [Planned comparison](study/confirmatory-time.md) · [Results by threshold, delay and cell](study/time_summary.csv)

On a second delayed task built from smartphone movement data, the auxiliary objective also took longer in all twelve pairs. One failed run accounted for 88% of the summed final accuracy gap. On intact activity windows the mean macro-F1 difference across four seeds was only 0.66 percentage points. [Measured-task results](study/measured_label_summary.csv)

`python study/verify.py` checks the archived curves and survival summaries without training a network. The [CPU training instructions](study/README.md) give the dependencies and measured-data cache for retraining. The simulator and results in the repository root predate this study.

Learning experiment by Vedant Thaker. [Edition history](study/PREPARATION.md) · [Technical-report catalog](https://github.com/VEDANT1602/research-library/blob/main/CATALOG.md)

[Paper (PDF)](manuscript.pdf) · [Editable text](manuscript.md) · [Methods and study files](study/README.md) · [Manuscript history](study/VERSION.md)

[Author-owned software license](LICENSE) · [Third-party terms](LICENSING.md) · [Previous version](https://github.com/VEDANT1602/delayed-cue-recall/tree/cd872c60f76cf462f21d640185c099bb2c1359fa)
