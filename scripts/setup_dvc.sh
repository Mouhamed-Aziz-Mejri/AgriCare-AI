#!/usr/bin/env bash
# Day 12: one-time DVC setup. Run from the project root.
set -e
git init 2>/dev/null || true
dvc init -q 2>/dev/null || true
dvc add data/raw                       # versions the raw dataset (creates data/raw.dvc)
git add data/raw.dvc data/.gitignore .dvc .gitignore params.yaml dvc.yaml
git commit -m "Track dataset with DVC and define pipeline" || true
# Optional remote storage (Google Drive / S3 / local folder), e.g.:
#   dvc remote add -d storage /path/to/shared/folder && dvc push
echo "Now run: dvc repro      (reproduces validate -> split -> train -> evaluate)"
echo "Compare experiments: dvc params diff / dvc metrics diff"
