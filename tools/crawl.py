#!/usr/bin/env python3
"""Crawl GitHub orgs and repos for Julia packages and their dependencies.

Writes data/inventory.json: one entry per Julia package (a Project.toml with a
`name`), with repo metadata and deps. Needs the `gh` CLI with a token
(GH_TOKEN in CI). Only public repos are crawled.

    python tools/crawl.py [--config data/ecosystem.yaml] [--out data/inventory.json]
"""
import argparse, json, os, subprocess, sys, tempfile, tomllib
from pathlib import Path

import yaml

SKIP_DIRS = {"test", "tests", "docs", "benchmark", "benchmarks", "example", "examples", "dev"}


def gh(*args):
    return json.loads(subprocess.check_output(["gh", "api", *args], text=True))


def list_repos(org):
    repos, page = [], 1
    while True:
        r = gh("-X", "GET", "search/repositories", "-f", f"q=org:{org} is:public",
               "-f", "per_page=100", "-f", f"page={page}")
        repos += r["items"]
        if len(r["items"]) < 100:
            return repos
        page += 1


def repo_meta(full):
    return gh(f"repos/{full}")


def project_files(full, branch, workdir):
    """Sparse, blobless clone; check out only Project.toml files."""
    d = Path(workdir) / full.replace("/", "__")
    subprocess.run(["git", "clone", "-q", "--depth", "1", "--filter=blob:none", "--no-checkout",
                    "-b", branch, f"https://github.com/{full}", str(d)], check=True, stderr=subprocess.DEVNULL)
    names = subprocess.check_output(["git", "-C", str(d), "ls-tree", "-r", "--name-only", "HEAD"],
                                    text=True).split()
    want = [n for n in names if n.endswith("Project.toml") and n.split("/")[-1] == "Project.toml"
            and not SKIP_DIRS & {p.lower() for p in n.split("/")[:-1]}]
    if want:
        subprocess.run(["git", "-C", str(d), "checkout", "-q", "HEAD", "--", *want], check=True)
    return [(n, d / n) for n in want]


def meta(r):
    return dict(repo=r["full_name"], url=r["html_url"], description=r.get("description") or "",
                stars=r["stargazers_count"], pushed=r["pushed_at"][:10], archived=r["archived"],
                fork=r["fork"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="data/ecosystem.yaml")
    ap.add_argument("--out", default="data/inventory.json")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    src = cfg["sources"]
    repos = {}
    for org in src.get("orgs", []):
        for r in list_repos(org):
            repos[r["full_name"]] = r
    for full in src.get("repos", []):
        repos.setdefault(full, repo_meta(full))
    skip = set(src.get("skip_repos", []))

    pkgs = {}
    with tempfile.TemporaryDirectory() as tmp:
        for full, r in sorted(repos.items()):
            if full in skip or r.get("private") or r["fork"]:
                continue
            try:
                files = project_files(full, r["default_branch"], tmp)
            except subprocess.CalledProcessError:
                print(f"skip {full}: clone failed (empty repo?)", file=sys.stderr)
                continue
            for rel, path in files:
                try:
                    t = tomllib.load(open(path, "rb"))
                except tomllib.TOMLDecodeError as e:
                    print(f"bad toml {full}/{rel}: {e}", file=sys.stderr)
                    continue
                name = t.get("name")
                if not name:
                    continue
                sub = str(Path(rel).parent)
                if name in pkgs and pkgs[name]["pushed"] >= r["pushed_at"][:10]:
                    continue  # same name in two repos: keep the most recently pushed
                pkgs[name] = dict(meta(r), name=name, subdir="" if sub == "." else sub,
                                  version=t.get("version"), deps=sorted(t.get("deps", {})),
                                  weakdeps=sorted(t.get("weakdeps", {})))
    json.dump(dict(sorted(pkgs.items())), open(a.out, "w"), indent=1)
    print(f"{len(pkgs)} packages from {len(repos)} repos -> {a.out}")


if __name__ == "__main__":
    main()
