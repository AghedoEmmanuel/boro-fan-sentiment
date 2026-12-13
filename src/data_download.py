"""
Download football-data.co.uk Championship (E1) results and check row counts.

Run from the project root:  python src/download_data.py
Saves files to data/raw/E1_<season>.csv
"""

from pathlib import Path
import time
import pandas as pd
import requests

# 1617 = Elo/form warm-up only. 1718-2223 = train. 2324-2526 = test.

SEASONS = ["1617", "1718","1819", "1920", "2021", "2122", "2223", "2324", "2425", "2526", "2627"]
Base_URL = "https://www.football-data.co.uk/mmz4281/{season}/E1.csv"
OUT = Path(__file__).resolve().parent.parent/"data"/"raw"

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for s in SEASONS:
        dest = OUT/f"E1_{s}.csv"
        if not dest.exists():
            try:
                r = requests.get(Base_URL.format(season=s), timeout=30)
                r.raise_for_status()
            except requests.RequestException as e:
                print(f"{s}: download failed ({e})")
                continue
            dest.write_bytes(r.content)
            time.sleep(1)
            
            
            # Sanity check: a full Championship season is 24 teams x 46 games / 2 = 552 matches
            df = pd.read_csv(dest, encoding="latin-1")
            df = df.dropna(subset=["HomeTeam"])
            boro = df[(df["HomeTeam"] == "Middlesbrough") | (df["AwayTeam"] == "Middlesbrough")]
            print(f"{s}: {len(df)} rows, {len(boro)} Middlesbrough rows")
            
if __name__ == "__main__":
    main()
