# xImpact

**Expected Impact on Match Outcome — Context-sensitive soccer action evaluation**

Research code accompanying the final manuscript:

> **Paul, Y., Memmert, D., & Klemp, M. (2026).**  
> *Expected Impact on Match Outcome: A Multi-Level Probabilistic Framework for Context-Sensitive Soccer Action Evaluation.*  
> **Final manuscript — official publication metadata pending.**

> [!NOTE]
> The manuscript is final, but the official publication record is not yet available.  
> DOI, venue, volume, pages, and the final publisher citation will be added once published.

## Overview

Existing soccer action-value models such as xT and VAEP primarily evaluate actions through their contribution to **scoring or preventing goals**. This is useful, but it implicitly treats a goal as having roughly the same value regardless of match state.

xImpact adds a second valuation layer:

> **How much does the scoring or conceding consequence of an action matter for the final match outcome at that moment?**

A late equalizer can dramatically shift win/draw probabilities, whereas an additional goal in an already-decided match can have almost no effect on the expected result.

xImpact therefore connects **action-level evaluation** to **match-level objectives**.

## Framework

The framework is grounded in the three components of Vroom's Expectancy Theory:

| Decision component | Soccer implementation |
|---|---|
| **Expectancy** | xSuccess — probability that the action is successfully executed |
| **Instrumentality** | Risk-adjusted VAEP — contribution to scoring/conceding probabilities |
| **Valence** | Bayesian in-game win probability — context-dependent value of scoring/conceding |

```mermaid
flowchart LR
    A[On-ball action] --> B[xSuccess]
    B --> C[Execution probability]

    A --> D[Risk-adjusted VAEP]
    D --> E["ΔP(score | success)adj"]
    D --> F["ΔP(concede | fail)adj"]

    G[Current match state] --> H[Bayesian in-game win probability]
    H --> I["Counterfactual: team scores"]
    H --> J["Counterfactual: team concedes"]

    I --> K["ΔP(outcome | scores)"]
    J --> L["ΔP(outcome | concedes)"]

    E --> M["xImpact | scores"]
    K --> M

    F --> N["xImpact | concedes"]
    L --> N

    M --> O[xImpact win / draw]
    N --> O
    O --> P[xImpact points]
```

The first stage is implemented in the related **Beyond Outcome Bias** repository:

https://github.com/yannikpaul/beyond-outcome-bias

## Mathematical Definition

For an action \(a_i\) in time frame \(t_i\), Stage 1 provides the risk-adjusted action components

\[
\Delta P(scores \mid success)_{adj}(a_i)
\]

and

\[
\Delta P(concedes \mid fail)_{adj}(a_i).
\]

The match-context layer estimates how a hypothetical goal would change an outcome probability:

\[
\Delta P(outcome \mid scores)(t)
=
P(outcome \mid team\ scores)(t)
-
P(outcome \mid current\ state)(t-1)
\]

\[
\Delta P(outcome \mid concedes)(t)
=
P(outcome \mid team\ concedes)(t)
-
P(outcome \mid current\ state)(t-1).
\]

The components are combined multiplicatively:

\[
xImpact \mid scores(a_i)
=
\Delta P(scores \mid success)_{adj}(a_i)
\cdot
\Delta P(outcome \mid scores)(t_i)
\]

\[
xImpact \mid concedes(a_i)
=
\Delta P(concedes \mid fail)_{adj}(a_i)
\cdot
\Delta P(outcome \mid concedes)(t_i).
\]

For win probability:

\[
xImpact_{win}(a_i)
=
xImpact_{win}\mid scores(a_i)
-
xImpact_{win}\mid concedes(a_i).
\]

The same calculation is performed for draw probability.

Finally,

\[
xImpact_{points}(a_i)
=
3 \cdot xImpact_{win}(a_i)
+
xImpact_{draw}(a_i).
\]

`xImpact_win` can be interpreted as the expected contribution of an action to winning probability, while `xImpact_points` translates the framework into expected league points.

## Data and Experimental Setup

The empirical analysis uses the same public StatsBomb sample as the preceding study:

- **1,823 matches**
- approximately **3.6 million on-ball actions**
- **2015/16**
- Europe's top-five leagues
- **50/50 stratified train/test split**

xSuccess and risk-adjusted VAEP follow the methodology of the preceding *Beyond Outcome Bias* study.

### Bayesian in-game win probability model

The match-context component reproduces the Bayesian modeling approach of Robberechts et al. with a modified team-strength prior.

The final xImpact implementation uses:

- **100 relative time frames** per match
- independent Poisson models for remaining home and away goals
- **time-varying coefficients** implemented as a Gaussian random walk
- a **pre-game win/loss prior derived from betting odds** instead of Elo
- **PyMC ADVI**
- **200,000 optimization iterations**
- minibatch size **50,000**
- **2,000 posterior samples** for inference

The public package defines the final covariate specification explicitly in `src/ximpact/features.py`.

## Counterfactual Match Context

For every time frame, three states are evaluated:

1. the observed/current game state,
2. a hypothetical state in which the acting team **scores**, and
3. a hypothetical state in which the acting team **concedes**.

The counterfactual outcome probabilities are compared with the **preceding baseline frame**.

For physical consistency:

- \(\Delta P(win \mid scores) \ge 0\)
- \(\Delta P(win \mid concedes) \le 0\)

Small violations caused by simulation noise are clipped to zero. In the final analysis, these cases are rare and small in magnitude.

## Model Evaluation

<p align="center">
  <img src="figures/win_probability_model_evaluation.png" alt="Evaluation of Bayesian in-game win probability model" width="950">
</p>

The final manuscript reports:

| Evaluation | Result |
|---|---:|
| Overall Expected Calibration Error | **0.022** |
| ECE in final 10% of match time | **0.010** |
| Anticipated-goals MAE — home | **0.13** |
| Anticipated-goals MAE — away | **0.10** |
| Anticipated-goals correlation — home | **r = 0.95** |
| Anticipated-goals correlation — away | **r = 0.95** |

The Ranked Probability Score decreases over match time and improves over the pre-game baseline as additional match information becomes available.

## Player-Level Results

<p align="center">
  <img src="figures/player_level_comparison.png" alt="Player-level comparison of VAEP, adjusted VAEP and xImpact" width="1000">
</p>

Among **611 outfield players** with at least 500 actions and appearances in at least 15 matches:

- Kendall's \(\tau = 0.72\)
- Spearman's \(\rho = 0.89\)
- **32.9%** change quartile between risk-adjusted VAEP and xImpact
- mean absolute rank shift: **58.9 positions**
- mean rank shift among the top 20% by adjusted VAEP: **51.5 positions**

The three highest xImpact values in the analysis highlight different player profiles, including **Francesc Fàbregas, Joël Matip, and Pascal Groß**.

This is important conceptually: xImpact is not designed to simply reproduce an existing action-value ranking. It introduces a **match-leverage dimension**.

At team-match level, `xImpact_points` identifies the winner in **93.7% of decided matches**, compared with **85.7% for risk-adjusted VAEP**.

## Action-Level Case Study

The final manuscript revisits Borussia Dortmund's 3–1 match against Hoffenheim and compares all four scoring sequences.

<p align="center">
  <img src="figures/dortmund_hoffenheim_goal_sequences.png" alt="Goal sequences from Dortmund vs Hoffenheim" width="1000">
</p>

The contrast illustrates why match context matters:

| Goal | xG | VAEP adjusted | xImpact points |
|---|---:|---:|---:|
| Rudy, 0–1 (25') | 0.445 | 0.600 | **0.406** |
| Mkhitaryan, 1–1 (80') | 0.246 | 0.713 | **0.828** |
| Ramos, 2–1 (85') | 0.115 | 0.235 | **0.297** |
| Aubameyang, 3–1 (92') | 0.670 | 0.509 | **0.014** |

Aubameyang's stoppage-time goal has the **highest xG**, but virtually no remaining match-outcome leverage.

Mkhitaryan's equalizer has a much smaller xG but the **highest xImpact_points**, because equalizing late in the match substantially shifts expected win/draw probabilities.

The case therefore shows that similar goal- or action-oriented values can translate into very different match-outcome impact.

## Repository Structure

```text
ximpact/
├── README.md
├── LICENSE
├── CITATION.cff
├── pyproject.toml
├── .gitignore
│
├── src/
│   └── ximpact/
│       ├── __init__.py
│       ├── paths.py
│       ├── odds.py
│       ├── features.py
│       ├── win_probability.py
│       ├── metric.py
│       ├── evaluation.py
│       └── io.py
│
├── scripts/
│   ├── train_win_probability.py
│   ├── predict_win_probability.py
│   ├── compute_ximpact.py
│   └── reproduce_results.py
│
├── notebooks/
│   └── dortmund_hoffenheim_case_study.ipynb
│
├── figures/
│   ├── win_probability_model_evaluation.png
│   ├── player_level_comparison.png
│   ├── dortmund_hoffenheim_goal_sequences.png
│   └── example_ingame_win_probabilities.png
│
├── data/
│   ├── README.md
│   └── odds/
│       └── README.md
│
├── models/
├── results/
└── tests/
```

## Relationship to `beyond-outcome-bias`

xImpact deliberately builds on the preceding research code rather than pretending that xSuccess and risk-adjusted VAEP are new components of this project.

The conceptual pipeline is:

```text
Beyond Outcome Bias
│
├── xSuccess
│
└── risk-adjusted VAEP
        │
        ▼
xImpact
│
├── Bayesian in-game win probabilities
├── score/concede counterfactuals
├── match-leverage weighting
└── xImpact_win / xImpact_points
```

This keeps the public repositories aligned with the research contributions:

- **`beyond-outcome-bias`** → execution risk + risk-adjusted action value
- **`ximpact`** → match-outcome context + multi-level valuation

## Installation

Python 3.10–3.12 is recommended.

```bash
git clone https://github.com/yannikpaul/ximpact.git
cd ximpact

python -m venv .venv
pip install -e .
```

For the notebook and tests:

```bash
pip install -e ".[dev]"
```

## Reproduction Workflow

### Stage 1 — Risk-adjusted action values

Use the related repository to generate xSuccess and adjusted VAEP components:

```text
https://github.com/yannikpaul/beyond-outcome-bias
```

The xImpact calculation expects action-level `offensive_value` and `defensive_value` columns corresponding to the two risk-adjusted delta components.

### Stage 2 — Prepare frame-level match context

The final in-game model uses 100 relative match frames and contextual features including score state, pre-game team-strength prior, player advantage, cards, attacking activity, goal-scoring opportunities, xThreat, and duel strength.

Betting-odds inputs are documented in [`data/odds/README.md`](data/odds/README.md).

### Stage 3 — Train the Bayesian win-probability model

```bash
python scripts/train_win_probability.py \
    --home-h5 data/context_train_home.h5 \
    --away-h5 data/context_train_away.h5
```

### Stage 4 — Generate baseline and counterfactual probabilities

```bash
python scripts/predict_win_probability.py \
    --home-h5 data/context_test_home.h5 \
    --away-h5 data/context_test_away.h5
```

### Stage 5 — Compute xImpact

```bash
python scripts/compute_ximpact.py \
    --adjusted-actions-h5 data/adjusted_actions_test.h5
```

The core calculation is intentionally compact:

```python
ximpact_win_scores = offensive_value * delta_win_if_scores
ximpact_win_concedes = defensive_value * delta_win_if_concedes

ximpact_win = ximpact_win_scores - ximpact_win_concedes
ximpact_points = 3 * ximpact_win + ximpact_draw
```

## Tests

```bash
pytest
```

The tests directly verify:

- the multiplicative xImpact formulation,
- `xImpact_points = 3 × xImpact_win + xImpact_draw`, and
- the use of the previous baseline frame for counterfactual outcome deltas.

## Interpretation

xImpact is deliberately **context-sensitive**.

A high xImpact value does not mean that an action has a universally higher football value. It means that, given the specific match state in which the action occurred, its expected scoring/conceding contribution was particularly consequential for the final outcome.

For this reason, xImpact should be treated as a **complement to context-independent action-value metrics**, not as a standalone measure of player quality.

## Reproducibility Note

The repository is aligned with the **final manuscript revision**. The official publisher citation is intentionally not fabricated before publication and will be added to `README.md` and `CITATION.cff` once available.

The complete numerical reproduction additionally requires:

- the public event-data sample,
- the Stage-1 risk-adjusted action values,
- the original betting-odds inputs used for the pre-game priors, and
- the corresponding team-name mapping.

These generated/third-party datasets are intentionally excluded from Git.

## Citation

Until the official publication metadata are available, please cite the manuscript as:

```text
Paul, Y., Memmert, D., & Klemp, M. (2026).
Expected Impact on Match Outcome: A Multi-Level Probabilistic Framework
for Context-Sensitive Soccer Action Evaluation.
Manuscript, final revision.
```

`CITATION.cff` will be updated with the official DOI and proceedings metadata after publication.

## Acknowledgements

xImpact builds on:

- the risk-adjusted xSuccess/VAEP framework from **Beyond Outcome Bias**,
- the open-source `socceraction` ecosystem,
- publicly available StatsBomb event data, and
- the Bayesian in-game win-probability framework introduced by Robberechts, Van Haaren, and Davis.

## License

The source code in this repository is released under the [MIT License](LICENSE). Third-party datasets, betting-odds files, and software remain subject to their respective licenses and terms of use.
