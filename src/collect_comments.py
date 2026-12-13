import os
import re
import sys
import time

import pandas as pd
import requests
from dotenv import load_dotenv

from data import PROCESSED, RAW, ROOT, load_seasons

API = "https://www.googleapis.com/youtube/v3"
SEASONS = ["2324", "2425", "2526", "2627"]
BORO = "Middlesbrough"
UPLOAD_WINDOW_DAYS = 3    
COMMENT_WINDOW_DAYS = 7   


def boro_fixtures():
    df = load_seasons(SEASONS)
    df = df[(df["HomeTeam"] == BORO) | (df["AwayTeam"] == BORO)].copy()
    df = df.sort_values("Date").reset_index(drop=True)
    
    df["match_key"] = (df["Date"].dt.strftime("%Y-%m-%d") + "_"
                       + df["HomeTeam"] + "_" + df["AwayTeam"])
    cap = df["Date"] + pd.Timedelta(days=COMMENT_WINDOW_DAYS)
    df["cutoff"] = pd.concat([df["Date"].shift(-1), cap], axis=1).min(axis=1)
    df[["FTHG", "FTAG"]] = df[["FTHG", "FTAG"]].astype(int)
    return df[["match_key", "Season", "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "cutoff"]]


def title_score(title):
    """Score from the part of the title that names Boro, e.g. 'Wrexham 2 Boro 0'
    or 'Boro 2-1 Sunderland'. None if not exactly two numbers there."""
    for part in title.split("|"):
        if re.search(r"\bboro\b|middlesbrough", part, re.I):
            nums = re.findall(r"(?<!\w)\d+(?!\w)", part)  
            if len(nums) == 2:
                return int(nums[0]), int(nums[1])
    return None


def assign_videos(videos, fixtures):
    matched, unmatched = [], []
    for v in videos.itertuples(index=False):
        day = v.published.normalize()
        cands = fixtures[(fixtures["Date"] <= day) &
                         (fixtures["Date"] >= day - pd.Timedelta(days=UPLOAD_WINDOW_DAYS))]
        score = title_score(v.title)
        if score is not None:
            ok = [score in ((f.FTHG, f.FTAG), (f.FTAG, f.FTHG)) for f in cands.itertuples()]
            cands = cands[ok]
        if cands.empty:
            unmatched.append({"video_id": v.video_id, "title": v.title, "published": v.published})
            continue
        matched.append({"video_id": v.video_id, "title": v.title, "published": v.published,
                        "match_key": cands.iloc[-1]["match_key"],
                        "method": "date+score" if score else "date only"})
    return pd.DataFrame(matched), pd.DataFrame(unmatched)


def fetch_comments(key, video_id):
    out, token = [], None
    while True:
        r = requests.get(f"{API}/commentThreads", timeout=30, params={
            "part": "snippet", "videoId": video_id, "maxResults": 100,
            "textFormat": "plainText", "pageToken": token, "key": key})
        if r.status_code in (403, 404) and ("commentsDisabled" in r.text or "videoNotFound" in r.text):
            print(f"  {video_id}: comments off or video gone, skipped")
            return out
        if r.status_code != 200:
            sys.exit(f"YouTube API error {r.status_code}: {r.text[:300]}")
        data = r.json()
        for item in data.get("items", []):
            s = item["snippet"]["topLevelComment"]["snippet"]
            out.append({"published": s["publishedAt"], "likes": s.get("likeCount", 0),
                        "text": s.get("textOriginal") or s.get("textDisplay", "")})
        token = data.get("nextPageToken")
        if not token:
            return out
        time.sleep(0.1)


def clean(text):
    text = re.sub(r"@\S+", "@user", text)       
    text = re.sub(r"https?://\S+", "http", text)
    return re.sub(r"\s+", " ", text).strip()


def main():
    load_dotenv(ROOT / ".env")
    key = os.getenv("YOUTUBE_API_KEY")
    if not key:
        sys.exit("YOUTUBE_API_KEY not found. Add it to .env in the project root.")

    fixtures = boro_fixtures()
    videos = pd.read_csv(PROCESSED / "youtube_highlights.csv")
    videos["published"] = pd.to_datetime(videos["published"], utc=True).dt.tz_localize(None)
    videos = videos[videos["published"] >= fixtures["Date"].min()]

    matched, unmatched = assign_videos(videos, fixtures)
    print(f"{len(matched)} videos matched to league matches, {len(unmatched)} not matched")
    print("match method:", matched["method"].value_counts().to_dict())

    rows = []
    for i, v in enumerate(matched.itertuples(index=False), 1):
        print(f"[{i}/{len(matched)}] {v.title}")
        for c in fetch_comments(key, v.video_id):
            rows.append({"match_key": v.match_key, "video_id": v.video_id, **c})
    comments = pd.DataFrame(rows, columns=["match_key", "video_id", "published", "likes", "text"])
    comments["published"] = pd.to_datetime(comments["published"], utc=True).dt.tz_localize(None)
    comments["text"] = comments["text"].astype(str).map(clean)
    comments = comments[comments["text"] != ""]

    
    comments = comments.merge(fixtures[["match_key", "cutoff"]], on="match_key")
    comments["in_window"] = comments["published"] < comments["cutoff"]
    
    comments = comments.drop_duplicates(["match_key", "text", "published"])

    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    per_match = fixtures.merge(
        matched.groupby("match_key").agg(videos=("video_id", "count")), on="match_key", how="left")
    counts = comments.groupby("match_key").agg(
        comments_all=("text", "size"), comments_in_window=("in_window", "sum"))
    per_match = per_match.merge(counts, on="match_key", how="left")
    per_match[["videos", "comments_all", "comments_in_window"]] = (
        per_match[["videos", "comments_all", "comments_in_window"]].fillna(0).astype(int))
    per_match["window_complete"] = per_match["cutoff"] < now

    RAW.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    comments[comments["in_window"]][["match_key", "video_id", "published", "likes", "text"]].to_csv(
        RAW / "comments.csv", index=False)
    per_match.to_csv(PROCESSED / "match_comments.csv", index=False)
    unmatched.to_csv(PROCESSED / "unmatched_videos.csv", index=False)

    covered = per_match[per_match["videos"] > 0]
    summary = per_match.groupby("Season").agg(
        league_matches=("match_key", "count"),
        with_videos=("videos", lambda s: int((s > 0).sum())),
        comments_in_window=("comments_in_window", "sum"),
    )
    summary["median_per_covered_match"] = covered.groupby("Season")["comments_in_window"].median()
    print("\nCoverage by season")
    print(summary.to_string())
    print(f"\nComments kept: {int(per_match['comments_in_window'].sum())} "
          f"(dropped as after the window: {int((~comments['in_window']).sum())})")
    if not unmatched.empty:
        print("\nUnmatched videos (cup games, or titles the matcher missed):")
        print(unmatched["title"].head(15).to_string(index=False))


if __name__ == "__main__":
    main()