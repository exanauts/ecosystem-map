#!/usr/bin/env python3
"""Crawl GitHub orgs and repos for Julia packages and their dependencies.

Writes data/inventory.json: one entry per Julia package (a Project.toml with a
`name`), with repo metadata and deps. Needs the `gh` CLI with a token
(GH_TOKEN in CI). Repos found through `orgs` are crawled only if public; a private repo is
crawled only when listed by name under `sources.repos`.

    python tools/crawl.py [--config data/ecosystem.yaml] [--out data/inventory.json]
"""
import argparse, datetime, json, os, subprocess, sys, tempfile, tomllib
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
    subprocess.run(["git", "clone", "-q", "--filter=blob:none", "--no-checkout",
                    "-b", branch, f"https://github.com/{full}", str(d)], check=True, stderr=subprocess.DEVNULL)
    names = subprocess.check_output(["git", "-C", str(d), "ls-tree", "-r", "--name-only", "HEAD"],
                                    text=True).split()
    want = [n for n in names if n.endswith("Project.toml") and n.split("/")[-1] == "Project.toml"
            and not SKIP_DIRS & {p.lower() for p in n.split("/")[:-1]}]
    if want:
        subprocess.run(["git", "-C", str(d), "checkout", "-q", "HEAD", "--", *want], check=True)
    return d, [(n, d / n) for n in want]


BOTS = ("[bot]", "CompatHelper", "github-actions", "dependabot", "JuliaTagBot")


def activity(repo_dir, subdir, window_days):
    """Human commits per day on the default branch touching `subdir`, over the
    last `window_days` days or since the package's first commit if younger."""
    now = datetime.datetime.now(datetime.timezone.utc)
    since = now - datetime.timedelta(days=window_days)
    path = ["--", subdir] if subdir else []
    log = subprocess.check_output(["git", "-C", str(repo_dir), "log", "--format=%ct%x09%an%x09%ae", *path],
                                  text=True).splitlines()
    rows = [l.split("\t") for l in log if l]
    if not rows:
        return dict(commits=0, days=window_days, per_day=0.0, first=None)
    first = datetime.datetime.fromtimestamp(int(rows[-1][0]), datetime.timezone.utc)
    start = max(since, first)
    n = sum(1 for t, an, ae in rows
            if datetime.datetime.fromtimestamp(int(t), datetime.timezone.utc) >= start
            and not any(b.lower() in (an + ae).lower() for b in BOTS))
    days = max((now - start).days, 14)   # don't let a week-old repo spike
    return dict(commits=n, days=days, per_day=round(n / days, 3), first=first.date().isoformat())


def meta(r):
    return dict(repo=r["full_name"], url=r["html_url"], description=r.get("description") or "",
                stars=r["stargazers_count"], pushed=r["pushed_at"][:10], archived=r["archived"],
                fork=r["fork"])


def merge(base, over):
    """Deep-merge two config dicts; lists under `sources` are concatenated."""
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge(out[k], v)
        elif isinstance(v, list) and isinstance(out.get(k), list) and k in ("orgs", "repos", "skip_repos"):
            out[k] = out[k] + [x for x in v if x not in out[k]]
        else:
            out[k] = v
    return out


def load_config(path):
    """Load a map config; `extends: other.yaml` (relative path) inherits from another."""
    cfg = yaml.safe_load(open(path))
    if "extends" in cfg:
        base = load_config(str(Path(path).parent / cfg.pop("extends")))
        cfg = merge(base, cfg)
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="data/ecosystem.yaml")
    ap.add_argument("--out", default="data/inventory.json")
    a = ap.parse_args()
    cfg = load_config(a.config)
    src = cfg["sources"]
    repos = {}
    for org in src.get("orgs", []):
        for r in list_repos(org):
            repos[r["full_name"]] = r
    for full in src.get("repos", []):
        repos.setdefault(full, repo_meta(full))
    skip = set(src.get("skip_repos", []))
    window = cfg.get("activity", {}).get("window_days", 182)

    pkgs = {}
    with tempfile.TemporaryDirectory() as tmp:
        for full, r in sorted(repos.items()):
            explicit = full in src.get("repos", [])
            if full in skip or r["fork"] or (r.get("private") and not explicit):
                continue
            try:
                repo_dir, files = project_files(full, r["default_branch"], tmp)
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
                                  weakdeps=sorted(t.get("weakdeps", {})),
                                  # a monorepo's namesake package (MadNLP in MadNLP.jl) gets the whole
                                  # repo's history, since moves into subfolders cut path history
                                  activity=activity(repo_dir, "" if sub == "." or full.split("/")[1].removesuffix(".jl") == name
                                                    else sub, window))
    json.dump(dict(sorted(pkgs.items())), open(a.out, "w"), indent=1)
    print(f"{len(pkgs)} packages from {len(repos)} repos -> {a.out}")


if __name__ == "__main__":
    main()
