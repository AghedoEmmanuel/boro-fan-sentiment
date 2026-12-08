import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data import GOALS, IN_MATCH, PROCESSED, TEST, TRAIN, WARMUP, load_seasons
from features import add_elo, add_form, pre_match_features

CLASSES = np.array(["A", "D", "H"])  # sklearn orders labels alphabetically
BOOKIE_PREFIXES = ["PSC", "AvgC", "PS", "Avg", "B365"]  # best source first


def brier(y, P):
    Y = (y.to_numpy()[:, None] == CLASSES).astype(float)
    return np.mean(np.sum((P - Y) ** 2, axis=1))


def score(name, y, P):
    return {"model": name, "n": len(y),
            "accuracy": accuracy_score(y, CLASSES[P.argmax(1)]),
            "log_loss": log_loss(y, P, labels=CLASSES),
            "brier": brier(y, P)}


def fit_predict(train, test, feats):
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression(max_iter=2000))
    model.fit(train[feats], train["FTR"])
    assert (model.classes_ == CLASSES).all()
    return model.predict_proba(test[feats]), model


def bookmaker_probs(df):
    P = np.full((len(df), 3), np.nan)
    source = pd.Series("none", index=df.index)
    for prefix in BOOKIE_PREFIXES:
        cols = [f"{prefix}{x}" for x in "ADH"]
        if not all(c in df.columns for c in cols):
            continue
        odds = df[cols].to_numpy(dtype=float)
        rows = np.isnan(P).any(1) & ~np.isnan(odds).any(1) & (odds > 1).all(1)
        inv = 1 / odds[rows]
        P[rows] = inv / inv.sum(1, keepdims=True)
        source[rows] = prefix
    return P, source


def main():
    df = load_seasons(WARMUP + TRAIN + TEST)
    df = add_elo(df)
    df = add_form(df)

    train = df[df["Season"].isin(TRAIN)].reset_index(drop=True)
    test = df[df["Season"].isin(TEST)].reset_index(drop=True)
    print(f"train {len(train)} matches, test {len(test)} matches")

    in_match = [c for c in IN_MATCH if c in df.columns]
    pre = pre_match_features()
    results = []

    # Baseline: always predict the training-set result frequencies
    prior = train["FTR"].value_counts(normalize=True).reindex(CLASSES).to_numpy()
    results.append(score("Class frequencies (no features)", test["FTR"],
                         np.tile(prior, (len(test), 1))))

    # Leakage demonstration: features only known after the final whistle
    P, _ = fit_predict(train, test, GOALS)
    results.append(score("LEAKED: final score", test["FTR"], P))
    P, _ = fit_predict(train, test, in_match)
    results.append(score("LEAKED: in-match stats, no goals", test["FTR"], P))

    # Honest model: pre-match information only
    P_pre, model = fit_predict(train, test, pre)
    results.append(score("Pre-match model", test["FTR"], P_pre))
    
    #Abolation: does form add anything beyond Elo?
    P_elo, _ = fit_predict(train, test, ["elo_diff"])
    results.append(score("Elo-only model", test["FTR"], P_elo))

    # Bookmaker benchmark
    P_book, source = bookmaker_probs(test)
    ok = ~np.isnan(P_book).any(1)
    results.append(score("Bookmaker odds", test.loc[ok, "FTR"], P_book[ok]))
    print("bookmaker odds source:", source.value_counts().to_dict())
    print(pd.crosstab(test["Season"], source).to_string())

    table = pd.DataFrame(results).round(3)
    print("\nAll test matches")
    print(table.to_string(index=False))

    # Same comparison on Boro matches only (small n: treat as indicative)
    boro = ((test["HomeTeam"] == "Middlesbrough") | (test["AwayTeam"] == "Middlesbrough")).to_numpy()
    boro_ok = boro & ok
    boro_table = pd.DataFrame([
        score("Pre-match model", test.loc[boro_ok, "FTR"], P_pre[boro_ok]),
        score("Bookmaker odds", test.loc[boro_ok, "FTR"], P_book[boro_ok]),
    ]).round(3)
    print("\nMiddlesbrough test matches")
    print(boro_table.to_string(index=False))

    coefs = pd.DataFrame(model[-1].coef_.T, index=pre, columns=CLASSES).round(3)
    print("\nPre-match model coefficients (standardised features)")
    print(coefs.to_string())

    # Save predictions for week 3 (surprise = actual points - expected points)
    out = test[["match_id", "Date", "Season", "HomeTeam", "AwayTeam",
                "FTHG", "FTAG", "FTR"]].copy()
    for name, P in [("model", P_pre), ("book", P_book)]:
        out[[f"{name}_pA", f"{name}_pD", f"{name}_pH"]] = P
        out[f"{name}_xpts_home"] = 3 * P[:, 2] + P[:, 1]
        out[f"{name}_xpts_away"] = 3 * P[:, 0] + P[:, 1]
    PROCESSED.mkdir(parents=True, exist_ok=True)
    out.to_csv(PROCESSED / "test_predictions.csv", index=False)
    table.to_csv(PROCESSED / "week1_results.csv", index=False)
    print(f"\nsaved {PROCESSED / 'test_predictions.csv'}")


if __name__ == "__main__":
    main()