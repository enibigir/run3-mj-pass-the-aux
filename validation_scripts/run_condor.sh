#!/bin/bash
# Runs one file list inside an HTCondor job (LPC and LXPLUS).
# Called by submit.sub:
#
#   run_condor.sh TAG REDIRECTOR PROXY_FILE
#
# PROXY_FILE is the path on the submit machine; only its file name is used here.
# TAG.txt, the proxy and the two Python scripts are in the job's start folder.

TAG=$1
REDIRECTOR=$2
PROXY=$(basename "$3")
VIEW=/cvmfs/sft.cern.ch/lcg/views/LCG_108/x86_64-el9-gcc13-opt/setup.sh

if [ $# -ne 3 ]; then
    echo "usage: run_condor.sh TAG REDIRECTOR PROXY_FILE" >&2
    exit 2
fi

TOP=$PWD
echo "Host: $(hostname)   Start: $(date)   Tag: $TAG"

# --- software: ROOT, uproot, awkward, fsspec-xrootd --------------------------
if [ -f "$VIEW" ]; then
    source "$VIEW"
else
    echo "[warn] $VIEW not found, trying the python3 already on this machine"
fi
if ! python3 -c "import ROOT"; then
    echo "ERROR: no working ROOT on $(hostname)" >&2
    exit 3
fi

# --- grid proxy --------------------------------------------------------------
if [ ! -s "$TOP/$PROXY" ]; then
    echo "ERROR: proxy file $PROXY did not arrive with the job" >&2
    exit 4
fi
chmod 600 "$TOP/$PROXY"
export X509_USER_PROXY=$TOP/$PROXY
if [ ! -d /etc/grid-security/certificates ]; then
    export X509_CERT_DIR=/cvmfs/grid.cern.ch/etc/grid-security/certificates
fi
if command -v openssl >/dev/null \
        && ! openssl x509 -in "$X509_USER_PROXY" -noout -checkend 0 >/dev/null; then
    echo "ERROR: the grid proxy has expired or is not valid" >&2
    exit 4
fi

# --- run in a subfolder; HTCondor only returns files from the start folder ---
mkdir -p work && cd work || exit 5
python3 "$TOP/sample_validation_plots.py" \
    --file-list "$TOP/$TAG.txt" \
    --redirector "$REDIRECTOR" \
    --tag "$TAG" \
    --skip-bad-files
STATUS=$?

# Return the skipped-file list even after a failure, plots only after success.
NAME=sample_validation_plots_$TAG
[ -f "${NAME}_skipped.txt" ] && mv "${NAME}_skipped.txt" "$TOP/"
if [ $STATUS -eq 0 ]; then
    mv "$NAME.pdf" "${NAME}_hists.root" "$TOP/" || STATUS=6
fi

echo "End: $(date)   Exit code: $STATUS"
exit $STATUS
