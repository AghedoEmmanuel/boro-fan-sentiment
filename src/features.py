import pandas as pd

RESULT_SCORES = {"H":1.0, "D":0.5, "A":0.0}

def add_elo(df, k=20, home_adv=60, carry=0.8, base=1500):
    ratings,season = {},None
    elo_home,elo_away=[],[]
    for row in df.itertuples(index=False):
        if row.Season != season:
            season = row.Season
            ratings = {t:base+carry*(r-base)for t,r in ratings.items()}
        rh = ratings.get(row.HomeTeam,base)
        ra = ratings.get(row.AwayTeam,base)
        elo_home.append(rh)
        elo_away.append(ra)
        exp_home = 1/(1+10**((ra-rh-home_adv)/400))
        delta = k*(RESULT_SCORES[row.FTR]-exp_home)
        ratings[row.HomeTeam] = rh + delta
        ratings[row.AwayTeam] = ra -delta
    df = df.copy()
    df["elo_home"] = elo_home
    df["elo_away"] = elo_away
    df["elo_diff"] = df["elo_home"] +home_adv - df["elo_away"]
    return df

def _term_rows(df):
    home = pd.DataFrame({
        "match_id":df["match_id"],
        "Date":df["Date"],
        "Team":df["HomeTeam"],
        "gf":df["FTHG"],
        "ga":df["FTAG"],
        "sot_f":df["HST"],
        "sot_a":df["AST"],
        "pts":df["FTR"].map({"H":3,"D":1,"A":0}),
    })
    
    away = pd.DataFrame({
            "match_id":df["match_id"],
            "Date":df["Date"],
            "Team":df["AwayTeam"],
            "gf":df["FTAG"],
            "ga":df["FTHG"],
            "sot_f":df["AST"],
            "sot_a":df["HST"],
            "pts":df["FTR"].map({"H":3,"D":1,"A":0}),
        })
    return pd.concat([home, away]).sort_values(["Team", "Date"]).reset_index(drop=True)


def add_form(df, n=5):
    long = _term_rows(df)
    g = long.groupby("Team")
    cols = []
    for c in ["gf", "ga", "sot_f", "sot_a", "pts"]:
        name = f"{c}_l{n}"
        long[name] = g[c].transform(lambda s:s.shift(1).rolling(n, min_periods=1).mean())
        cols.append(name)
        
        # Gap since previous match; capped so the summer break doesn't dominate
    long["rest_days"] = g["Date"].diff().dt.days.clip(upper=14).fillna(14)
    cols.append("rest_days")
    out = df.copy()
    for side, team_col in [("home", "HomeTeam"), ("away", "AwayTeam")]:
        part = long[["match_id", "team"] + cols].rename(
            columns={c: f"{side}_{c}" for c in cols} | {"team": team_col})
        out = out.merge(part, on=["match_id", team_col], how="left")
    return out


def pre_match_features(n=5):
    sides = [f"{s}_{c}_l{n}" for c in ["pts", "gf", "ga", "sot_f", "sot_a"]
             for s in ("home", "away")]
    return ["elo_diff"] + sides + ["home_rest_days", "away_rest_days", "no_crowd"]