"""Stage 2: compare your hand labels with the model's on the 200-comment sample.

Fill in data/raw/label_sample.xlsx first:
  your_label: negative, neutral or positive (neg / neu / pos also accepted)
  sarcasm:    y if the comment is sarcastic, otherwise leave blank
Run from the project root:  python src/evaluate_labels.py
"""
import sys

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from data import PROCESSED, RAW

LABELS = ["negative", "neutral", "positive"]
SHORT = {"neg": "negative", "neu": "neutral", "pos": "positive",
         "negative": "negative", "neutral": "neutral", "positive": "positive"}


def main():
    mine = pd.read_excel(RAW / "label_sample.xlsx")
    model = pd.read_csv(RAW / "label_sample_model.csv")
    df = mine.merge(model, on="sample_id")
    df["your_label"] = df["your_label"].astype(str).str.strip().str.lower().map(SHORT)
    missing = df["your_label"].isna().sum()
    if missing:
        print(f"{missing} rows have no valid label and are left out.")
    df = df.dropna(subset=["your_label"])
    if df.empty:
        sys.exit("No labelled rows found.")
    df["sarcastic"] = df["sarcasm"].astype(str).str.strip().str.lower().isin(["y", "yes", "1"])

    y, p = df["your_label"], df["model_label"]
    majority = y.value_counts(normalize=True).max()
    print(f"Labelled comments: {len(df)}")
    print(f"Accuracy:  {accuracy_score(y, p):.3f}  "
          f"(always guessing the most common label would give {majority:.3f})")
    print(f"Macro F1:  {f1_score(y, p, labels=LABELS, average='macro'):.3f}")

    print("\nConfusion matrix (rows = your label, columns = model label)")
    cm = pd.DataFrame(confusion_matrix(y, p, labels=LABELS), index=LABELS, columns=LABELS)
    print(cm.to_string())
    print("\n" + classification_report(y, p, labels=LABELS, digits=3, zero_division=0))

    for flag, name in [(True, "sarcastic"), (False, "not sarcastic")]:
        part = df[df["sarcastic"] == flag]
        if len(part):
            acc = accuracy_score(part["your_label"], part["model_label"])
            print(f"Accuracy on {name} comments: {acc:.3f} (n = {len(part)})")

    # Stage 3 uses the continuous score, so check it tracks your labels
    human = df["your_label"].map({"negative": -1, "neutral": 0, "positive": 1})
    print(f"\nCorrelation of model score (-1 to +1) with your labels: "
          f"Spearman {human.corr(df['sentiment'], method='spearman'):.3f}, "
          f"Pearson {human.corr(df['sentiment']):.3f}")
    print(f"Mean of your labels: {human.mean():.3f}, mean model score: {df['sentiment'].mean():.3f}")
    polar = df[(df["your_label"] != "neutral") & (df["model_label"] != "neutral")]
    print(f"Accuracy where neither you nor the model said neutral: "
          f"{accuracy_score(polar['your_label'], polar['model_label']):.3f} (n = {len(polar)})")

    if "context_changed" in df.columns:
        changed = df["context_changed"].astype(str).str.strip().str.lower().isin(["y", "yes", "1"])
        if changed.any():
            part = df[changed]
            acc = accuracy_score(part["your_label"], part["model_label"])
            print(f"Labels where match context changed your answer: {int(changed.sum())}, "
                  f"model accuracy on those: {acc:.3f}")

    summary = pd.DataFrame([{
        "n": len(df), "accuracy": accuracy_score(y, p),
        "macro_f1": f1_score(y, p, labels=LABELS, average="macro"),
        "majority_baseline": majority, "n_sarcastic": int(df["sarcastic"].sum()),
        "spearman_score_vs_labels": human.corr(df["sentiment"], method="spearman"),
    }]).round(3)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    summary.to_csv(PROCESSED / "label_check.csv", index=False)
    print(f"\nsaved {PROCESSED / 'label_check.csv'}")


if __name__ == "__main__":
    main()