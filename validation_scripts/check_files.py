#!/usr/bin/env python3
"""Quick check that every ROOT file in a --file-list can be opened.

  check_files.py --file-list files.txt
  check_files.py --file-list files.txt --write-list files_ok.txt

A file is OK if it opens, was closed properly when written, and has an 'Events'
tree. Event data is not read, so damage inside a file can go unnoticed.

Keep this next to sample_validation_plots.py: the list and redirector rules are
shared. Exit code is 1 if any file is bad.
"""

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

RESULT = "CHECK_RESULT "
DEFAULT_TIMEOUT = 60.0      # seconds per file
DEFAULT_JOBS = 4


def check_one(path):
    """Runs in a child process: open one file and print the result."""
    import ROOT
    ROOT.gROOT.SetBatch(True)
    try:
        f = ROOT.TFile.Open(path)
    except OSError as e:
        print(RESULT + "BAD OSError: %s" % e)
        return
    if not f or f.IsZombie():
        print(RESULT + "BAD could not open file")
    elif f.TestBit(ROOT.TFile.kRecovered):
        print(RESULT + "BAD file was not closed properly (truncated?)")
    else:
        tree = f.Get("Events")
        if tree and isinstance(tree, ROOT.TTree):
            print(RESULT + "OK %d events" % tree.GetEntries())
        else:
            print(RESULT + "BAD no 'Events' tree")


def run_check(path, timeout):
    """(ok, message). A separate process survives hangs and ROOT crashes."""
    try:
        p = subprocess.run([sys.executable, os.path.abspath(__file__),
                            "--check-one", path],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           timeout=timeout)
    except subprocess.TimeoutExpired:
        return False, "no answer within %g s" % timeout
    out = p.stdout.decode("utf-8", "replace").splitlines()
    err = p.stderr.decode("utf-8", "replace").splitlines()

    for line in out:
        if line.startswith(RESULT):
            status, _, message = line[len(RESULT):].partition(" ")
            if status == "OK":
                return True, message
            # ROOT's own message says why, e.g. "Auth failed"
            detail = [e.strip() for e in err if e.startswith("Error in")]
            return False, message + ("\n       " + detail[0] if detail else "")
    return False, "check crashed (exit code %s)%s" % (
        p.returncode, ": " + err[-1] if err else "")


def check_all(files, timeout=DEFAULT_TIMEOUT, jobs=DEFAULT_JOBS, show_ok=True):
    """Check files in parallel, printing results as they come: {bad path: why}."""
    bad = {}
    with ThreadPoolExecutor(jobs) as pool:
        futures = {pool.submit(run_check, path, timeout): path for path in files}
        for n, future in enumerate(as_completed(futures), start=1):
            path = futures[future]
            ok, message = future.result()
            if not ok:
                bad[path] = message
            if show_ok or not ok:
                print("[%d/%d] %-4s %s  (%s)" % (
                    n, len(files), "OK" if ok else "BAD", path, message), flush=True)
    return bad


def write_list(args, bad, nvp):
    """Copy the list with the bad files commented out."""
    with open(args.file_list, encoding="utf-8") as f:
        lines = [nvp.clean_line(line) for line in f]
    with open(args.write_list, "w", encoding="utf-8") as f:
        for line in lines:
            if nvp.add_redirector(line, args.redirector) in bad:
                line = "#" + line
            f.write(line + "\n")


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--check-one":
        check_one(sys.argv[2])
        return 0

    import sample_validation_plots as nvp

    p = argparse.ArgumentParser(
        description="Check that the ROOT files in a list can be opened")
    p.add_argument("--file-list", required=True, metavar="TXT",
                   help="Text file with one ROOT file per line")
    p.add_argument("--redirector", default=nvp.DEFAULT_REDIRECTOR,
                   help="XRootD redirector for /store/... entries "
                        "(default: %(default)s)")
    p.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT,
                   help="Seconds to wait for each file (default: %(default)g)")
    p.add_argument("--jobs", type=int, default=DEFAULT_JOBS,
                   help="Files to check at the same time (default: %(default)s)")
    p.add_argument("--write-list", metavar="TXT",
                   help="Write a copy of the list with bad files commented out")
    args = p.parse_args()
    if args.jobs < 1 or args.timeout <= 0:
        p.error("--jobs and --timeout must be positive")
    if args.write_list and nvp.same_file(args.write_list, args.file_list):
        p.error("--write-list must not be the same file as --file-list")

    files = nvp.read_file_list(args.file_list, args.redirector)
    print("Checking %d file(s) from %s" % (len(files), args.file_list), flush=True)

    bad = check_all(files, args.timeout, args.jobs)

    print("\n%d OK, %d bad" % (len(files) - len(bad), len(bad)))
    if bad:
        print("Bad files:")
        for path in files:
            if path in bad:
                print("  %s" % path)
    if args.write_list:
        write_list(args, bad, nvp)
        print("Wrote %s with bad files commented out" % args.write_list)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
