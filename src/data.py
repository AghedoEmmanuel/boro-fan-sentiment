from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

WARMUP = ["1617"]
TRAIN = ["1718", "1819", "1920", "2021", "2122", "2223"]
TEST = ["2324", "2425", "2526","2627"]

GOALS = ["FTHG", "FTAG"]
IN_MATCH = ["HS", "AS", "HST", "AST", "HC", "AC", "HF", "AF", "HY", "AY", "HR", "AR"]


def load_seasons(seasons):
    frames = []
    for s in seasons:
        df = pd.read_csv(RAW / f"E1_{s}.csv", encoding="latin-1")
        df = df.dropna(subset=["HomeTeam"]).copy()
        # Parse per file: older seasons use dd/mm/yy, newer dd/mm/yyyy
        year = str(df["Date"].iloc[0]).split("/")[-1]
        df["Date"] = pd.to_datetime(
            df["Date"], format="%d/%m/%y" if len(year) == 2 else "%d/%m/%Y"
        )
        df["Season"] = s
        frames.append(df)

    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values(["Date", "HomeTeam"]).reset_index(drop=True).copy()
    df["match_id"] = df.index
    # Behind closed doors (COVID): Championship restarted 20 Jun 2020 without fans,
    # and crowds were absent for almost all of 2020/21.
    df["no_crowd"] = df["Date"].between("2020-06-01", "2021-05-31").astype(int)
    return df
