# Experimental log

A record of what was run, with what settings, what came out and what went wrong. Numbers are copied from script output and not rounded further.

## Setup

- **Hardware:** Windows laptop, CPU only
- **Software:** Python with pandas, NumPy, scikit-learn (see `requirements.txt`)
- **Match data:** football-data.co.uk, English Championship (E1), 2016/17 to 2025/26, 552 matches per season
  - Warm-up (rating history only): 2016/17
  - Train: 2017/18 to 2022/23 (3,312 matches)
  - Test: 2023/24 to 2025/26 (1,656 matches; 138 involve Middlesbrough)
- **Benchmark:** bookmaker closing odds converted to probabilities, with the margin removed by proportional normalisation
- **Metrics:** log-loss (main), Brier score, accuracy. One third for every outcome gives log-loss 1.099 and Brier 0.667.

### Fixed settings (not tuned)

| Setting | Value |
|---|---|
| Elo starting rating | 1500 (also used for teams new to the division) |
| Elo k | 20 |
| Elo home advantage | 60 points |
| Elo carry-over between seasons | 0.8 (ratings move 20% back to 1500) |
| Form window | previous 5 matches, current match excluded |
| Rest days cap | 14 |
| No-crowd period | 1 June 2020 to 31 May 2021 |
| Model | multinomial logistic regression, scikit-learn defaults (C = 1), median imputation, standardised features |

## Runs

### 7 Dec 2026: data download

`python src/download_data.py`

| Season | Matches | Middlesbrough matches |
|---|---|---|
| 2016/17 | 552 | 0 (Premier League that season) |
| 2017/18 to 2025/26 | 552 each | 46 each |

The 2026/27 file did not appear in the output. Not needed for Stage 1; to re-download before Stage 2.

### 8 Dec 2026: Stage 1 models, test seasons (n = 1,656)

`python src/week1.py`

| Run | What changed | Model | Log-loss | Brier | Accuracy |
|---|---|---|---|---|---|
| 1 | First run | Class frequencies | 1.073 | 0.649 | 0.440 |
| 1 | | Leaked: final score | 0.023 | 0.001 | 1.000 |
| 1 | | Leaked: in-match stats, no goals | 0.875 | 0.517 | 0.591 |
| 1 | | Pre-match (Elo + form + rest + no-crowd) | 1.047 | 0.630 | 0.460 |
| 1 | | Bookmaker (Pinnacle closing, average closing where missing) | 1.025 | 0.616 | 0.478 |
| 2 | Added Elo-only ablation | Elo only | 1.045 | 0.629 | 0.463 |
| 3 | Bookmaker switched to average closing odds for all matches | Bookmaker (average closing) | 1.026 | 0.616 | 0.479 |

Middlesbrough test matches only (n = 138), run 3:

| Model | Log-loss | Brier | Accuracy |
|---|---|---|---|
| Pre-match (full) | 1.095 | 0.665 | 0.442 (61 correct) |
| Bookmaker (average closing) | 1.086 | 0.659 | 0.464 (64 correct) |

### 11 Dec 2026: YouTube coverage check

`python src/youtube_check.py @MiddlesbroughFC`. Metadata only, no comments downloaded.

Channel: Middlesbrough FC, 2,330 uploads. Videos with "highlight" in the title, excluding pre-season, U21/U18/U23, women's, academy and friendlies (33 excluded, all pre-season in the sample shown):

| Season | Videos | Comments off | Median comments | Min | Max |
|---|---|---|---|---|---|
| 2014/15 | 6 | 0 | 6 | 5 | 10 |
| 2015/16 | 5 | 0 | 11 | 3 | 21 |
| 2016/17 | 28 | 0 | 16 | 3 | 1,180 |
| 2017/18 | 3 | 0 | 2 | 0 | 8 |
| 2018/19 | 2 | 0 | 2 | 2 | 2 |
| 2019/20 | 3 | 0 | 19 | 10 | 77 |
| 2021/22 | 2 | 0 | 13 | 7 | 19 |
| 2022/23 | 1 | 0 | 70 | 70 | 70 |
| 2023/24 | 54 | 3 | 42 | 4 | 240 |
| 2024/25 | 47 | 2 | 30 | 5 | 78 |
| 2025/26 | 81 | 0 | 28 | 3 | 81 |
| 2026/27 (to 9 Dec) | 36 | 0 | 26 | 13 | 88 |

No highlights videos found for 2020/21.

## Findings so far

1. In-match statistics without goals beat the bookmaker by 0.151 log-loss (0.875 vs 1.026). A genuinely pre-match model cannot do that, so these features carry information from the match itself.
2. The Elo-only model improves on class frequencies by 0.028 log-loss, against the bookmaker's 0.047: about 60% of the gap.
3. Recent form adds nothing beyond Elo (1.047 with form, 1.045 without).
4. The Middlesbrough-only comparison (61 vs 64 correct out of 138) cannot separate the models.
5. Usable YouTube highlights exist from 2023/24 onward only, which matches the test seasons.

## What failed or needed fixing

- **pandas PerformanceWarnings** on loading: the CSVs have 100+ odds columns, which fragments the DataFrame. Fixed with `.copy()` in `data.py`. No effect on results.
- **Mixed bookmaker sources:** Pinnacle closing odds are missing for 281 of the 552 matches in 2025/26. Run 1 fell back to average closing odds for those, mixing two sources in one season. Run 3 uses average closing odds for every match. Bookmaker log-loss moved from 1.025 to 1.026.
- **Date formats differ** between seasons (`dd/mm/yy` in older files, `dd/mm/yyyy` in newer ones). Handled by choosing the format per file.
- **Form features did not help** (finding 3). Kept in the code for the comparison; Elo only is the preferred pre-match model.
- **Sparse YouTube coverage before 2023/24**, probably because of highlights rights. Sentiment analysis is limited to 2023/24 onward.

## Decisions

| Date | Decision | Reason |
|---|---|---|
| 7 Dec | Keep 2016/17 as warm-up only | Gives continuing teams real Elo and form at the start of 2017/18 |
| 7 Dec | Split by time, not at random | A random split lets the model learn from later seasons |
| 8 Dec | Log-loss as the main metric | Surprise depends on the probabilities, not only on the top pick |
| 8 Dec | Average closing odds as the single benchmark | Pinnacle coverage stops partway through 2025/26 |
| 8 Dec | Bookmaker probabilities as the main expectation for surprise; Elo only as a robustness check | Bookmaker is better calibrated (1.026 vs 1.045) |
| 11 Dec | League matches only for sentiment | Cup matches have no E1 odds, so no surprise measure |
| 11 Dec | Combine "Highlights" and "Extended Highlights" per match; assign videos to the latest Boro league match before upload | From 2025/26 the channel posts two videos per match |
| 11 Dec | Only use comments posted before the next match | Later comments are often about the following game |

## Open items

- Re-download 2026/27 E1 data.
- Check whether Reddit API access now needs approval before planning around it.
- Elo parameters are conventional values, not tuned.
- No-crowd dates are approximate.