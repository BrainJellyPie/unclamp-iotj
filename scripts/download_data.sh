#!/usr/bin/env bash
# Downloads the public NextGen and Cyprus source files into raw/ (or $UNCLAMP_RAW_DIR).
# The UK PV and Low Carbon London files are obtained as described in README.md.
set -euo pipefail
cd "$(dirname "$0")/.."
RAW="${UNCLAMP_RAW_DIR:-raw}"
mkdir -p "$RAW/nextgen" "$RAW/cyprus" "$RAW/ukpv" "$RAW/lcl"

# NextGen energy storage trial, ACT, Australia (Zenodo record 14885589): one CSV per home
while read -r name url; do
  [ -s "$RAW/nextgen/$name" ] || curl -sS -L -o "$RAW/nextgen/$name" "$url"
done < scripts/nextgen_files.txt

# Cyprus energy community, 20 prosumers, 2016 (Zenodo record 23043383)
[ -s "$RAW/cyprus/cyprus20.xlsx" ] || curl -sS -L -o "$RAW/cyprus/cyprus20.xlsx" \
  "https://zenodo.org/api/records/23043383/files/Dataset%20-%2020%20energy%20community%20prosumers%20net%20conumption%2001012016%20-%2031122016.xlsx/content"

echo "NextGen and Cyprus files are in $RAW"
