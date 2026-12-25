import shutil
import pandas as pd
from data import PROCESSED, RAW

BORO = "Middlesbrough"


def main():
    sheet_path = RAW / "label_sample.xlsx"
    shutil.copy(sheet_path, RAW / "label_sample_backup.xlsx")

    sheet = pd.read_excel(sheet_path)
    model = pd.read_csv(RAW / "label_sample_model.csv")[["sample_id", "match_key"]]
    matches = pd.read_csv(PROCESSED / "match_comments.csv")[
        ["match_key", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]]
    # Video each comment came from (first match on match and text)
    scored = pd.read_csv(RAW / "comments_scored.csv")[["match_key", "text", "video_id"]]
    scored = scored.drop_duplicates(["match_key", "text"])

    df = (sheet.merge(model, on="sample_id", how="left")
               .merge(matches, on="match_key", how="left")
               .merge(scored, on=["match_key", "text"], how="left"))

    boro_home = df["HomeTeam"] == BORO
    boro_goals = df["FTHG"].where(boro_home, df["FTAG"])
    opp_goals = df["FTAG"].where(boro_home, df["FTHG"])
    df["match"] = (df["HomeTeam"] + " " + df["FTHG"].astype("Int64").astype(str) + "-"
                   + df["FTAG"].astype("Int64").astype(str) + " " + df["AwayTeam"])
    df["boro_result"] = pd.Series("D", index=df.index).mask(boro_goals > opp_goals, "W") \
                                                     .mask(boro_goals < opp_goals, "L")
    df["video_link"] = "https://www.youtube.com/watch?v=" + df["video_id"].astype(str)

    for col in ["your_label", "sarcasm", "context_changed"]:
        if col not in df.columns:
            df[col] = ""
    out = df[["sample_id", "match", "boro_result", "text",
              "your_label", "sarcasm", "context_changed", "video_link"]]
    out.to_excel(sheet_path, index=False)
    print(f"Updated {sheet_path} ({len(out)} rows). "
          f"Rows with no video found: {int(df['video_id'].isna().sum())}")


if __name__ == "__main__":
    main()