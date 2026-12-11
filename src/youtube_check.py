import os
import re
import sys
import pandas as pd
import requests
from dotenv import load_dotenv
from data import PROCESSED, ROOT

API = "https://www.googleapis.com/youtube/v3"
HIGHLIGHTS = re.compile(r"highlight", re.I)

EXCLUDE = re.compile(
    r"u21|u18|u23|women|ladies|pre-?season|friendly|academy|legends|reserves", re.I
)


def get(endpoint, key, **params):
    r = requests.get(f"{API}/{endpoint}", params={**params, "key": key}, timeout=30)
    if r.status_code != 200:
        sys.exit(f"YouTube API error {r.status_code}: {r.text[:300]}")
    return r.json()


def uploads_playlist(key, handle):
    data = get("channels", key, part="snippet,contentDetails", forHandle=handle)
    if not data.get("items"):
        sys.exit(
            f"No channel found for {handle}. Copy the @handle from the channel's URL"
        )
    channel = data["items"][0]
    print(f"Channel: {channel['snippet']['title']}")
    return channel["contentDetails"]["relatedPlaylists"]["uploads"]


def all_uploads(key, playlist_id):
    videos, token = [], None
    while True:
        data = get(
            "playlistItems",
            key,
            part="snippet",
            playlistId=playlist_id,
            maxResults=50,
            pageToken=token,
        )
        for item in data["items"]:
            s = item["snippet"]
            videos.append(
                {
                    "video_id": s["resourceId"]["videoId"],
                    "title": s["title"],
                    "published_at": s["publishedAt"],
                }
            )
        token = data.get("nextPageToken")
        if not token:
            return pd.DataFrame(videos)


def add_stats(key, df):
    rows, ids = [], df["video_id"].tolist()
    for i in range(0, len(ids), 50):
        data = get("videos", key, part="statistics", id=",".join(ids[i : i + 50]))
        for item in data["items"]:
            st = item.get("statistics", {})
            rows.append(
                {
                    "video_id": item["id"],
                    "views": int(st.get("viewCount", 0)),
                    # Missing commentCount means comments are switched off
                    "comments": int(st["commentCount"])
                    if "commentCount" in st
                    else None,
                }
            )
    return df.merge(pd.DataFrame(rows), on="video_id", how="left")


def season_code(ts):
    start = ts.year if ts.month >= 7 else ts.year - 1
    return f"{start % 100:02d}{(start + 1) % 100:02d}"


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python src/youtube_check.py @ChannelHandle")
    load_dotenv(ROOT / ".env")
    key = os.getenv("YOUTUBE_API_KEY")
    if not key:
        sys.exit("YOUTUBE_API_KEY not found. Add it to .env in the project root.")

    uploads = all_uploads(key, uploads_playlist(key, sys.argv[1]))
    print(f"Total uploads: {len(uploads)}")

    is_hl = uploads["title"].str.contains(HIGHLIGHTS)
    excluded = uploads[is_hl & uploads["title"].str.contains(EXCLUDE)]
    hl = uploads[is_hl & ~uploads["title"].str.contains(EXCLUDE)].copy()
    hl = add_stats(key, hl)
    hl["published"] = pd.to_datetime(hl["published_at"])
    hl = hl.drop(columns="published_at")
    hl["season"] = hl["published"].apply(season_code)
    hl = hl.sort_values("published")

    PROCESSED.mkdir(parents=True, exist_ok=True)
    hl.to_csv(PROCESSED / "youtube_highlights.csv", index=False)

    summary = hl.groupby("season").agg(
        videos=("video_id", "count"),
        comments_off=("comments", lambda c: int(c.isna().sum())),
        median_comments=("comments", "median"),
        min_comments=("comments", "min"),
        max_comments=("comments", "max"),
    )
    print(
        "\nHighlights videos per season (a league season has 46 matches, cups add more)"
    )
    print(summary.to_string())

    print("\n10 most recent highlights titles (check these are first-team matches):")
    print(hl[["published", "title", "comments"]].tail(10).to_string(index=False))
    print(f"\nExcluded {len(excluded)} highlights titles, e.g.:")
    print(excluded["title"].head(5).to_string(index=False))
    print(f"\nsaved {PROCESSED / 'youtube_highlights.csv'}")


if __name__ == "__main__":
    main()
