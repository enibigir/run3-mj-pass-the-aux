#!/usr/bin/env python3
"""
Find all datasets matching a DAS pattern with dasgoclient, then write one
file list per dataset (e.g. Signal_M-1000.txt).

Usage:
  python make_filelists.py -o filelists
  python make_filelists.py -p "/RPVGluino.../*/NANOAODSIM" --prefix Signal --redirector root://cms-xrd-global.cern.ch/
"""
import argparse
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

DEFAULT_PATTERN = (
    "/RPVGluinoGluinoto6Q-UDD112_Par-M-*_TuneCP5_13p6TeV_madgraphMLM-pythia8/"
    "RunIII2024Summer24NanoAODv15-150X_mcRun3_2024_realistic_v2-v2/NANOAODSIM"
)


def das(query):
    """Run a dasgoclient query, return list of non-empty output lines."""
    out = subprocess.run(["dasgoclient", "-query", query],
                         capture_output=True, text=True)
    if out.returncode != 0:
        sys.exit(f"dasgoclient failed for '{query}':\n{out.stderr}")
    return [l.strip() for l in out.stdout.splitlines() if l.strip()]


def mass_tag(dataset):
    """Extract 'M-<value>' from the dataset name (Par-M-1000 -> M-1000)."""
    m = re.search(r"Par-(M-[^_/]+)", dataset)
    return m.group(1) if m else dataset.split("/")[1]


def write_list(dataset, prefix, redirector, outdir):
    files = sorted(das(f"file dataset={dataset}"))
    name = f"{outdir}/{prefix}_{mass_tag(dataset)}.txt"
    with open(name, "w") as f:
        f.writelines(f"{redirector}{x}\n" for x in files)
    return dataset, name, len(files)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-p", "--pattern", default=DEFAULT_PATTERN)
    ap.add_argument("--prefix", default="Signal")
    ap.add_argument("--redirector", default="",
                    help="prepend to each LFN, e.g. root://cms-xrd-global.cern.ch/")
    ap.add_argument("-o", "--outdir", default=".")
    ap.add_argument("-j", "--jobs", type=int, default=4)
    args = ap.parse_args()

    datasets = sorted(set(das(f"dataset={args.pattern}")))
    print(f"Found {len(datasets)} datasets")
    if not datasets:
        sys.exit(1)

    os.makedirs(args.outdir, exist_ok=True)

    with ThreadPoolExecutor(args.jobs) as ex:
        for ds, name, n in ex.map(
                lambda d: write_list(d, args.prefix, args.redirector, args.outdir),
                datasets):
            print(f"{n:5d} files -> {name}   ({ds})")


if __name__ == "__main__":
    main()

