import pandas as pd
from transformers import pipeline
from data import PROCESSED,RAW

MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
SAMPLE_SIZE = 200
SEED = 42
LABELS = ["negative", "neutral", "positive"]

def score(texts):
    clf = pipeline("sentiment-analysis", model=MODEL, top_k=None, truncation=True, max_length=256)
    out = clf(texts, batch_size=8)
    rows=[]
    for results in out:
        p = {d["label"].lower(): d["score"] for d in results}
        rows.append([p["negative"], p["neutral"], p["positive"]])
    return pd.DataFrame(rows, columns=["p_neg", "p_neu", "p_pos"])
    

def main():
    comments = pd.read_csv(RAW/"comments.csv")
    comments["text"] = comments["text"].astype(str)
    print(f"Scoring {len(comments)} comments...")
    
    probs = score(comments["text"].tolist())
    comments = pd.concat([comments.reset_index(drop=True), probs], axis=1)
    comments["model_label"] = probs.idxmax(axis=1).map({"p_neg": "negative", "p_neu": "neutral", "p_pos": "positive" })
    comments["sentiment"]= comments["p_pos"] - comments["p_neg"]
    comments.to_csv(RAW/"comments_scored.csv", index=False)
    
    per_match = comments.groupby("match_key").agg(
        n_comments=("text", "count"),
        mean_sentiment=("sentiment", "mean"),
        std_sentiment=("sentiment", "std"),
        share_positive=("model_label", lambda x: (x=="positive").mean()),
        share_negative=("model_label", lambda x: (x=="negative").mean()),
    ).reset_index()
    per_match.to_csv(PROCESSED/"comments_per_match.csv", index=False)
    
    sample = comments.sample(n=min(SAMPLE_SIZE, len(comments)), random_state=SEED)
    sample = sample.reset_index(drop=True)
    sample["sample_id"] = sample.index + 1
    to_label = sample[["sample_id", "text"]].assign(your_label="", sarcasm="")
    to_label.to_excel(RAW / "label_sample.xlsx", index=False)
    sample[["sample_id", "match_key", "model_label", "sentiment"]].to_csv(RAW / "label_sample_model.csv", index=False)

    print("\nModel labels across all comments:")
    print(comments["model_label"].value_counts(normalize=True).round(3).to_string())
    print(f"\nMatches scored: {len(per_match)}, "
          f"median comments per match: {per_match['n_comments'].median():.0f}")
    print(f"saved {PROCESSED / 'comments_per_match.csv'}")
    print(f"saved {RAW / 'label_sample.xlsx'}  <- label these next")


if __name__ == "__main__":
    main()