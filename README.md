# WaitList Fund

Sponsor the wait of the rescue animals who will wait longest for a home. Built for the
[PetFinder.my AI Fur Good](https://www.kaggle.com/competitions/petfinder-ai-fur-good) hackathon.

- **Live demo:** the `web/` folder, served as a static site (GitHub Pages)
- **Model:** gradient boosting + bag-of-words text model, trained on 14,993 PetFinder.my listings with
  GroupKFold-by-rescuer validation (`notebook/waitlist_fund_model.ipynb`)
- **Inference:** the model is exported to `web/data/model.json` and runs in the browser, at $0 per user
- **Parity test:** `web/test.html` checks that browser probabilities match sklearn on 50 held-out listings

## Run locally
```
python -m http.server 8765 --directory web
```
Then open http://127.0.0.1:8765.

## Rebuild from data
```
PETFINDER_DIR=<dir with train.csv + *_labels.csv> WAITLIST_OUT=output python notebook/waitlist_fund_model.py
python tools/make_demo_pets.py <data dir> output web 24
python tools/make_writeup.py web/data/model.json WRITEUP.md <demo> <repo> <video>
python tools/make_video.py web/data/model.json output/video     # needs the site served on :8765
```

## Notes
- Payments in the demo are simulated. In production, each Sponsor button opens the shelter's own
  hosted checkout link, so the platform never holds money.
- Demo pets are historical listings from the starter dataset (2018–19), with contact details removed.
  Nothing is taken from the live PetFinder.my site.
- Listing Doctor suggestions are associations, not causal effects.

License: MIT (see LICENSE).
