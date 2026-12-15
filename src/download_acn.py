"""Download Caltech ACN-Data charging sessions via the ACN-Data REST API.

Usage:
    ACN_API_TOKEN=<token> python src/download_acn.py --site caltech \
        --start 2018-01-01 --end 2021-01-01

Get a free token at https://ev.caltech.edu/dataset. Without one this falls back
to the public DEMO_TOKEN, which is rate-limited and may only expose a subset.
"""
import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from urllib.parse import urljoin

import requests

API = "https://ev.caltech.edu/api/v1/sessions"
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


def fetch(site, start, end, token):
    # API takes RFC-1123 timestamps in a `where` filter on connectionTime.
    fmt = "%a, %d %b %Y %H:%M:%S GMT"
    where = (
        f'connectionTime>="{start.strftime(fmt)}"'
        f' and connectionTime<="{end.strftime(fmt)}"'
    )
    url = f"{API}/{site}"
    params = {"where": where, "pretty": "false", "max_results": 500}
    items = []
    while url:
        r = requests.get(url, params=params, auth=(token, ""), timeout=60)
        r.raise_for_status()
        page = r.json()
        items.extend(page["_items"])
        nxt = page.get("_links", {}).get("next")
        url = urljoin("https://ev.caltech.edu/api/v1/", nxt["href"]) if nxt else None
        params = None  # the next link already carries the query
        print(f"{len(items)} sessions", end="\r", flush=True)
    print()
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default="caltech", choices=["caltech", "jpl", "office001"])
    ap.add_argument("--start", default="2018-01-01")
    ap.add_argument("--end", default="2021-01-01")
    args = ap.parse_args()

    token = os.environ.get("ACN_API_TOKEN", "DEMO_TOKEN")
    start = datetime.fromisoformat(args.start)
    end = datetime.fromisoformat(args.end)

    items = fetch(args.site, start, end, token)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out = RAW_DIR / f"{args.site}_{args.start}_{args.end}.json"
    out.write_text(json.dumps(items))
    print(f"wrote {len(items)} sessions to {out}")


if __name__ == "__main__":
    main()
