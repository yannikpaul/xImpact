# Data

The repository intentionally does not redistribute generated research datasets.

The final manuscript uses the same public StatsBomb event-data sample as the preceding **Beyond Outcome Bias** project:

- 2015/16 seasons
- European top-five leagues
- 1,823 matches
- approximately 3.6 million on-ball actions
- 50/50 stratified train/test split

xSuccess and risk-adjusted VAEP are Stage 1 of xImpact. The cleaned implementation is maintained separately at:

https://github.com/yannikpaul/beyond-outcome-bias

For the xImpact pipeline, the Stage-1 action table should contain at least:

```text
game_id
action_id
relative_frame
team_id
home_team_id
offensive_value
defensive_value
```

where `offensive_value` and `defensive_value` are the risk-adjusted VAEP delta components.

The in-game win-probability model additionally requires the contextual frame-level features documented in the repository README.
