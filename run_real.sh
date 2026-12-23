#!/usr/bin/env bash
# Real-data build, run by Claude once ~/.kaggle/kaggle.json exists.
# 1) list competition files  2) download only the tabular data + label files + first photo per demo pet
# 3) train  4) build web data  5) notebook  6) writeup
set -euo pipefail
cd "$(dirname "$0")"
COMP=petfinder-ai-fur-good
mkdir -p data output
python -m kaggle --version >/dev/null 2>&1 || python -m pip install --quiet kaggle
python -m kaggle competitions files -c "$COMP" --page-size 200 | grep -Ei "adoption-prediction/.*(train\.csv|labels\.csv)" || true
echo "Next: download the files listed above into data/petfinder-adoption-prediction/, then:"
echo "  PETFINDER_DIR=data/petfinder-adoption-prediction WAITLIST_OUT=output python notebook/waitlist_fund_model.py"
echo "  python tools/make_demo_pets.py data/petfinder-adoption-prediction output web 24"
echo "  python tools/py_to_ipynb.py notebook/waitlist_fund_model.py notebook/waitlist_fund_model.ipynb"
echo "  python tools/make_writeup.py web/data/model.json WRITEUP.md <demo> <repo> <video>"
echo "  (site served on :8765) python tools/make_video.py web/data/model.json output/video   # cover.png + <3 min mp4; re-check crops"
