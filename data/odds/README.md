# Betting-odds inputs

The final model replaces the Elo-based team-strength input of the reproduced Bayesian win-probability model with a pre-game prior derived from betting odds.

The original research workflow used one CSV for each 2015/16 league:

```text
E0.csv
D1.csv
I1.csv
F1.csv
SP1.csv
```

and a local team-name mapping between the odds source and StatsBomb team IDs.

These third-party files are **not redistributed** in this repository. Place them locally in this directory if you want to reproduce the complete feature-preparation workflow.

The preprocessing functions expect the legacy average-odds columns:

```text
HomeTeam
AwayTeam
BbAvH
BbAvD
BbAvA
BbAv>2.5
BbAv<2.5
```

The code removes the bookmaker overround using the `shin` package and derives anticipated home/away goals using an inverted-Poisson approximation.
