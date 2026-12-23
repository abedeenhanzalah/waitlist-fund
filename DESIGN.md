# WaitList Fund — PetFinder.my "AI Fur Good" entry

Competition: https://www.kaggle.com/competitions/petfinder-ai-fur-good
Deadline: 28 Feb 2027, 23:59 UTC. Prizes: 1st $20k, 2nd $10k, 3rd $5k + three $5k category awards.
Target: Main Track + **Budget Deployment Award** (near-zero hosting/inference cost).

## The problem we attack
Animals that wait longest for adoption cost the most to feed and treat, yet get the least
attention (donors and adopters click on the "easy" cute listings). A plain "Donate Now"
button doesn't change that.

## The product (three parts, one model underneath)
1. **Sponsor the Wait** (donor side). Each listing gets a *data-driven, transparent*
   fundraising goal: `expected days still in care × daily care cost + outstanding vet needs`.
   The "expected days" come from an adoption-speed model trained on 14,993 historical
   PetFinder.my listings. A "Waiting Longest" spotlight ranks pets by predicted
   probability of a long stay, so donor money flows to the animals that need it most.
2. **Listing Doctor** (rescuer side). A rescuer types in a listing; the model estimates the
   chance it is adopted within 30 days and shows which *editable* listing factors (photo
   count, description length/content, fee, vaccination status) are associated with faster
   adoption in the historical data. It is a free tool that brings rescuers onto the platform.
   The optional premium "Boost pack" (pay-what-you-want) is the Premium Feature hook.
3. **Share card + sponsor matching** (community). One-click shareable image card per pet
   ("Help Milo through his wait: RM 312 to go"), plus a simulated corporate *matching pool*
   that doubles donations to long-stay pets only.

## Why it is cheap (Budget Deployment Award)
- Entire site is static (GitHub Pages: $0). No backend, no database, no paid API.
- Model runs **in the browser**: gradient-boosted trees + a bag-of-words text model exported
  to JSON (~hundreds of KB). Inference cost per 1,000 users: $0.00.
- Payments: hosted checkout links (Stripe Payment Links / ToyyibPay / Billplz) point
  straight at the shelter's own account, so the system never holds money and needs no server.
  In the demo they are **simulated** (sandbox), as the rules require.

## Modeling plan (notebook)
- Data: PetFinder.my Adoption Prediction `train.csv` (tabular + Description text).
- Target: AdoptionSpeed 0–4 (same day, 1–7 d, 8–30 d, 31–90 d, not adopted after 100 d).
- Validation: **GroupKFold by RescuerID** (the same rescuer's listings never span folds, which
  avoids the leakage that inflated many public scores in the original competition).
- Baselines: class prior; multinomial logistic regression; then gradient boosting.
- Text: binary bag-of-words logistic model → out-of-fold class probabilities stacked into GBM.
- Metrics: quadratic weighted kappa (the original competition metric), multiclass log loss,
  ROC-AUC for "long stay" (class ≥ 3), calibration table.
- Error analysis: per-species, per-age-band, per-photo-count slices.
- Export: trees + vocab weights → `web/model.json`, with a parity test (Python vs JS
  predictions agree to 1e-6 on held-out rows).

## Honesty rules for the writeup
- Listing Doctor suggestions are **associations**, not causal effects. Say so in the UI.
- Daily care costs are editable defaults, labelled as assumptions.
- Every number in the writeup is produced by the notebook. Nothing is typed in by hand.
