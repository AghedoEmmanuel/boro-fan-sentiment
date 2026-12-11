# Boro fan sentiment: do fans react to results or to surprise?

Do Middlesbrough FC supporters react to the result of a match, or to how surprising that result was? And does that reaction show up in attendance at the next home game?

Answering this needs an honest measure of what was *expected* before kick-off. Stage 1 builds that measure and shows how easily match-prediction features can leak the result.

## Status

| Stage | Work | Status |
|---|---|---|
| 1. Match expectations | Pre-match model, leakage test, bookmaker benchmark | Done |
| 2. Fan sentiment | YouTube/Reddit comments, pre-trained sentiment model, 200-comment accuracy check | In progress |
| 3. Linking | Sentiment vs result and surprise; sentiment vs next home attendance | Planned |

## Stage 1: Match expectations

### Data

Championship (E1) results and bookmaker odds from [football-data.co.uk](https://www.football-data.co.uk/englandm.php), split by time so the model never sees the future:

| Use | Seasons | Matches |
|---|---|---|
| Warm-up (rating history only) | 2016/17 | 552 |
| Train | 2017/18 to 2022/23 | 3,312 |
| Test | 2023/24 to 2025/26 | 1,656 |

### Pre-match features

Every feature uses only matches played before the one being predicted.

- **Elo rating difference:** ratings updated after each match, with a home advantage of 60 points and 20% regression to the mean between seasons ([`features.py`](src/features.py), `add_elo`)
- **Recent form:** points, goals and shots on target over the previous 5 matches, shifted so the current match is excluded (`add_form`)
- **Rest days** since the previous match, capped at 14
- **No-crowd flag** for matches played behind closed doors (June 2020 to May 2021)

### Results on the test seasons (1,656 matches)

| Model | Log-loss | Brier | Accuracy |
|---|---|---|---|
| Class frequencies (no features) | 1.073 | 0.649 | 0.440 |
| *Leaked:* final score | 0.023 | 0.001 | 1.000 |
| *Leaked:* in-match stats, no goals | 0.875 | 0.517 | 0.591 |
| Pre-match: Elo + form + rest | 1.047 | 0.630 | 0.460 |
| **Pre-match: Elo only** | **1.045** | **0.629** | 0.463 |
| Bookmaker (average closing odds) | 1.026 | 0.616 | 0.479 |

Lower is better for log-loss and Brier. Assigning one third to every outcome gives a log-loss of 1.099. Log-loss is the main metric because the surprise measure in Stage 3 depends on the probabilities, not only on which outcome is ranked first.

### Findings

1. **In-match statistics leak the result.** A model given only shots, shots on target, corners, fouls and cards (no goals) beats closing bookmaker odds by 0.151 log-loss. Closing odds are the strongest public pre-match forecast, so a margin that large means the features carry information from the match itself. These statistics are only known after the final whistle.
2. **The honest model closes about 60% of the gap between no information and the bookmaker.** Elo alone improves log-loss by 0.028, against the bookmaker's 0.047.
3. **Recent form adds nothing beyond Elo** (1.045 vs 1.047). Elo already summarises recent results, so the simpler model is preferred.

Earlier work on Middlesbrough match prediction <!-- TODO: cite the paper: authors, year, title, link --> proposed restricting features to pre-match metrics as future work. This stage implements that restriction and measures the difference it makes.

### Use in Stage 3

Each test match gets expected points per team: `3 × P(win) + P(draw)`. Surprise is actual points minus expected points. Bookmaker probabilities are the main expectation because they are better calibrated. The Elo-only model's probabilities serve as a robustness check.

## Limitations

- Teams new to the division start at the default Elo rating (1500), so relegated Premier League sides are under-rated for their first few matches. This affects the training seasons only.
- Elo parameters (k = 20, home advantage = 60, carry-over = 0.8) are conventional values and have not been tuned.
- No-crowd dates are approximate.
- Pinnacle closing odds stop partway through 2025/26, so the benchmark uses market-average closing odds for every match, trading a little sharpness for consistency.
- Results restricted to Middlesbrough's 138 test matches are too few to distinguish the models.

## Ethics and data handling

Fan comments (Stage 2) are public, but they are still personal data. Only aggregate sentiment per match is stored. Usernames, profile links and raw comment text are not kept in this repository.

## Reproduce

Requires Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/download_data.py      # downloads E1 CSVs to data/raw/
python src/week1.py              # Stage 1 results, saved to data/processed/
```

## Repository structure

```
src/
  download_data.py   download and check season files
  data.py            load and combine seasons
  features.py        Elo, form, rest days (pre-match only)
  week1.py           leakage test, models, bookmaker benchmark
data/                not committed; recreated by the scripts
```

## Data sources

- Match results, statistics and odds: [football-data.co.uk](https://www.football-data.co.uk/)
Full run history and decisions: [docs/experimental_log.md](docs/experimental_log.md)