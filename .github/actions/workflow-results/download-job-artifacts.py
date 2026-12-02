#!/usr/bin/env python3

"""Fetch the files that the workflow-results action reads from each job's
zz_jobs-* artifact into jobs/<job id>/.

Reads GITHUB_API_URL, GITHUB_REPOSITORY, GITHUB_RUN_ID and GH_TOKEN from the environment.
"""

import io
import json
import os
import re
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import PurePosixPath

WANTED_FILES = ("success", "sccache_stats.json")
PARALLEL_DOWNLOADS = 16


def api_get(url):
    request = urllib.request.Request(url)
    # Not sent on redirect: the artifact storage host rejects the GitHub token.
    request.add_unredirected_header("Authorization", f"Bearer {os.environ['GH_TOKEN']}")
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read(), response.headers


def list_job_artifacts():
    url = (
        f"{os.environ['GITHUB_API_URL']}/repos/{os.environ['GITHUB_REPOSITORY']}"
        f"/actions/runs/{os.environ['GITHUB_RUN_ID']}/artifacts?per_page=100"
    )
    # If a name repeats, the newest artifact holds the job's current result.
    newest = {}
    while url:
        body, headers = api_get(url)
        for artifact in json.loads(body)["artifacts"]:
            name = artifact["name"]
            if name.startswith("zz_jobs-") and not artifact["expired"]:
                newest[name] = max(
                    artifact, newest.get(name, artifact), key=lambda a: a["id"]
                )
        next_page = re.search(r'<([^>]+)>; rel="next"', headers.get("Link", ""))
        url = next_page.group(1) if next_page else None
    return newest


def fetch(name, artifact):
    try:
        body, _ = api_get(artifact["archive_download_url"])
        with zipfile.ZipFile(io.BytesIO(body)) as archive:
            for member in archive.namelist():
                path = PurePosixPath(member)
                if len(path.parts) == 2 and path.name in WANTED_FILES:
                    archive.extract(member, "jobs")
    except (OSError, zipfile.BadZipFile) as error:
        print(f"::error::Failed to fetch artifact {name}: {error}")
        return False
    return True


def main():
    artifacts = list_job_artifacts()
    with ThreadPoolExecutor(PARALLEL_DOWNLOADS) as pool:
        fetched = list(pool.map(fetch, artifacts.keys(), artifacts.values()))

    print(f"Fetched {sum(fetched)} of {len(fetched)} job artifacts.")
    if not all(fetched):
        sys.exit(1)


if __name__ == "__main__":
    main()
