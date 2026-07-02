#!/bin/bash
set -euo pipefail

# Downloads and extracts AL032 session tars from figshare.
# Args: pairs of "filename url" passed via stdin, one per line.
#   e.g.  AL032_2019-11-21.tar https://ndownloader.figshare.com/files/43409814
# Behavior per session:
#   1. If the extracted directory already exists and is non-empty -> skip.
#   2. Download tar to RawData/<name> (resume with -C -).
#   3. Extract into RawData/, verifying tar integrity first.
#   4. Delete the tar on success.

DEST=/scratch/am15577/UnitMatch/RawData
cd "$DEST"

while read -r name url; do
    [ -z "$name" ] && continue
    session="${name%.tar}"

    echo "==== [$(date '+%F %T')] $session ===="

    if [ -d "$session" ] && [ "$(ls -A "$session" 2>/dev/null)" ]; then
        echo "[$session] already extracted, skipping"
        continue
    fi

    echo "[$session] downloading -> $name"
    curl -L --fail --retry 10 --retry-delay 30 --retry-all-errors \
         -C - -o "$name" "$url"

    echo "[$session] verifying tar"
    tar -tf "$name" > /dev/null

    echo "[$session] extracting"
    tar -xf "$name" -C "$DEST"

    echo "[$session] removing tar"
    rm -f "$name"

    echo "[$session] DONE at $(date '+%F %T')"
done
