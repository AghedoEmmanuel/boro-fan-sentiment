"""Stage 3: do fans react to the result, or to how surprising it was?

For each Boro league match:
  points     = Boro's actual points (3 / 1 / 0)
  xpts       = expected points from closing bookmaker odds, 3 x P(win) + P(draw)
  surprise   = points - xpts
Test, with match sentiment as the outcome:
  sentiment = a + b*points + c*xpts + d*home
  "result only"   ->  c = 0         (expectations don't matter)
  "surprise only" ->  b + c = 0     (only the gap between result and expectation matters)

Run from the project root (after score_sentiment.py):  python src/stage3_surprise.py
"""

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from data import PROCESSED, load_seasons

SEASONS = ["2324", "2425", "2526", "2627"]
BORO = "Middlesbrough"
BOOKIE_PREFIXES = ["AvgC", "Avg", "B365"]
MIN_COMMENTS = 10  # robustness check threshold


def bookmaker_probs(df):
    """Margin-free H/D/A probabilities, best available odds column per match."""
    P = np.full((len(df), 3), np.nan)
    for prefix in BOOKIE_PREFIXES:
        cols = [f"{prefix}{x}" for x in "HDA"]
        if not all(c in df.columns for c in cols):
            continue
        odds = df[cols].to_numpy(dtype=float)
        rows = np.isnan(P).any(1) & ~np.isnan(odds).any(1) & (odds > 1).all(1)
        inv = 1 / odds[rows]
        P[rows] = inv / inv.sum(1, keepdims=True)
    return P


def boro_matches():
    df = load_seasons(SEASONS)
    df = (
        df[(df["HomeTeam"] == BORO) | (df["AwayTeam"] == BORO)]
        .copy()
        .reset_index(drop=True)
    )
    df["match_key"] = (
        df["Date"].dt.strftime("%Y-%m-%d") + "_" + df["HomeTeam"] + "_" + df["AwayTeam"]
    )
    P = bookmaker_probs(df)
    df["home"] = (df["HomeTeam"] == BORO).astype(int)
    df["p_win"] = np.where(df["home"] == 1, P[:, 0], P[:, 2])
    df["p_draw"] = P[:, 1]
    df["xpts"] = 3 * df["p_win"] + df["p_draw"]
    boro_goals = np.where(df["home"] == 1, df["FTHG"], df["FTAG"])
    opp_goals = np.where(df["home"] == 1, df["FTAG"], df["FTHG"])
    df["points"] = np.select(
        [boro_goals > opp_goals, boro_goals == opp_goals], [3, 1], 0
    )
    df["result"] = df["points"].map({3: "W", 1: "D", 0: "L"})
    df["surprise"] = df["points"] - df["xpts"]
    return df[
        [
            "match_key",
            "Season",
            "Date",
            "HomeTeam",
            "AwayTeam",
            "FTHG",
            "FTAG",
            "home",
            "result",
            "points",
            "p_win",
            "p_draw",
            "xpts",
            "surprise",
        ]
    ]


def fit(formula, data, weights=None):
    model = (
        smf.wls(formula, data=data, weights=weights)
        if weights is not None
        else smf.ols(formula, data=data)
    )
    return model.fit(cov_type="HC1")  # robust standard errors


def report(name, data, weights):
    m_res = fit("mean_sentiment ~ points + home", data, weights)
    m_sur = fit("mean_sentiment ~ surprise + home", data, weights)
    m_both = fit("mean_sentiment ~ points + xpts + home", data, weights)
    t_res_only = m_both.t_test("xpts = 0")
    t_sur_only = m_both.t_test("points + xpts = 0")

    print(f"\n=== {name} (n = {len(data)} matches) ===")
    print(
        f"Result only    R2 = {m_res.rsquared:.3f}   points coef = {m_res.params['points']:.4f} "
        f"(p = {m_res.pvalues['points']:.4f})"
    )
    print(
        f"Surprise only  R2 = {m_sur.rsquared:.3f}   surprise coef = {m_sur.params['surprise']:.4f} "
        f"(p = {m_sur.pvalues['surprise']:.4f})"
    )
    print("Combined: sentiment = a + b*points + c*xpts + d*home")
    print(
        m_both.summary2().tables[1][["Coef.", "Std.Err.", "P>|z|"]].round(4).to_string()
    )
    print(
        f"  Test c = 0      (fans ignore expectations):  p = {float(t_res_only.pvalue):.4f}"
    )
    lo, hi = np.asarray(t_sur_only.conf_int()).ravel()
    bc = m_both.params["points"] + m_both.params["xpts"]
    print(
        f"  Test b + c = 0  (fans react only to surprise): p = {float(t_sur_only.pvalue):.4f}"
    )
    print(f"  b + c = {bc:.4f}, 95% CI [{lo:.4f}, {hi:.4f}]")
    return {
        "sample": name,
        "n": len(data),
        "r2_result": m_res.rsquared,
        "r2_surprise": m_sur.rsquared,
        "b_points": m_both.params["points"],
        "c_xpts": m_both.params["xpts"],
        "p_c_eq_0": float(t_res_only.pvalue),
        "p_b_plus_c_eq_0": float(t_sur_only.pvalue),
        "b_plus_c": bc,
        "b_plus_c_ci_low": lo,
        "b_plus_c_ci_high": hi,
    }


def main():
    matches = boro_matches()
    sentiment = pd.read_csv(PROCESSED / "comments_per_match.csv")
    windows = pd.read_csv(PROCESSED / "match_comments.csv")[
        ["match_key", "window_complete"]
    ]
    df = matches.merge(sentiment, on="match_key").merge(
        windows, on="match_key", how="left"
    )

    dropped_odds = df["xpts"].isna().sum()
    dropped_window = (~df["window_complete"].fillna(False).astype(bool)).sum()
    df = df.dropna(subset=["xpts", "mean_sentiment"])
    df = df[df["window_complete"].fillna(False).astype(bool)]
    print(
        f"Matches with sentiment and odds: {len(df)} "
        f"(dropped: {dropped_odds} no odds, {dropped_window} reaction window still open)"
    )

    print("\nMean sentiment by result (comment-weighted)")
    by_res = df.groupby("result").apply(
        lambda g: pd.Series(
            {
                "matches": len(g),
                "mean_sentiment": np.average(
                    g["mean_sentiment"], weights=g["n_comments"]
                ),
            }
        ),
        include_groups=False,
    )
    by_res = by_res.reindex(["W", "D", "L"])
    by_res["matches"] = by_res["matches"].astype(int)
    print(by_res.round(3).to_string())

    rows = [
        report("All matches, weighted by comments", df, df["n_comments"]),
        report(
            f"Matches with {MIN_COMMENTS}+ comments, unweighted",
            df[df["n_comments"] >= MIN_COMMENTS],
            None,
        ),
    ]

    df.to_csv(PROCESSED / "stage3_matches.csv", index=False)
    pd.DataFrame(rows).round(4).to_csv(PROCESSED / "stage3_results.csv", index=False)
    print(f"\nsaved {PROCESSED / 'stage3_results.csv'}")


if __name__ == "__main__":
    main()
