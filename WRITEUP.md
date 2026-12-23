# WaitList Fund: sponsor the wait of the animals who will wait longest

**Live demo:** https://abedeenhanzalah.github.io/waitlist-fund/ · **Code:** https://github.com/abedeenhanzalah/waitlist-fund · **Video:** https://youtu.be/QhB5yUEF6zA

## The problem
A shelter pays for food and care every day an animal waits. The animals that wait longest (older,
plainer, less photogenic) cost the most, yet donors and adopters click on the easy, cute listings.
A lone "Donate Now" button does nothing to change that.

## What we built
WaitList Fund is a static web app that runs its model entirely in the visitor's browser. It has three parts.

1. **Sponsor the wait (donors).** Each animal gets a *transparent, data-driven goal*:
   `expected days in care × daily care cost + outstanding vet needs` (vaccination, deworming,
   sterilisation). Every card shows the calculation. Animals the model expects to wait 31+ days are
   shown first. Only they qualify for a corporate **matching pool**, so sponsor money goes where it
   changes the most.
2. **Listing Doctor (rescuers, free).** A rescuer enters a listing and sees the estimated chance of
   adoption within 30 days, the expected days in care, a suggested fundraising goal, and the
   editable changes (photos, video, vaccination, fee, name) that historical data links with faster
   adoption. An optional pay-what-you-want **Boost pack** pins the animal to the top for 7 days.
3. **Share cards (community).** One click makes a 1080×1080 image ("Help Milo through the wait:
   RM 240 to go") for WhatsApp, Instagram or Facebook, showing how much the animal still needs.

## Who pays, and how the money arrives
* **Donors** pay through a hosted checkout link (Stripe Payment Link, ToyyibPay or Billplz) owned by
  the shelter or rescuer and tagged with the pet ID. Money goes **directly** to them. WaitList Fund
  never holds funds, so it needs no backend.
* **Corporate sponsors** fund the matching pool, which matches gifts to long-wait animals 1:1.
* **Rescuers** may buy a Boost pack, which pays into PetFinder.my's general rescue fund.
* Progress bars update from a static JSON file. A free scheduled job (e.g. a GitHub Action) reads the
  provider's payment list each day and rewrites that file.
* **Simulated in the demo:** all payments, the matching pool and Boost purchases. No real money moves.

**Abuse safeguards:** payment providers handle card fraud. The site adds a hidden honeypot field,
a per-device cooldown between payments and amount limits (RM 2–5,000). In production, matching
would only count payments the provider has confirmed as settled.

## Data science
**Data.** PetFinder.my Adoption Prediction starter dataset: 14,993 listings with
tabular fields, free-text descriptions and the historical adoption speed (5 bands, from same day to
not adopted after 100 days). We use only fields a rescuer can type into a form, so the same features
can be computed in the browser.

**Leakage-safe validation.** One rescuer often lists many similar animals. A random K-fold split lets
"this rescuer's pets go fast" leak into validation. We use **5-fold GroupKFold by RescuerID**: no
rescuer appears in both training and validation. Inside each fold, the text model is re-fit with an
inner grouped split, so stacked text features are also out-of-fold.

**Models (cross-validated on held-out rescuers):**

| Model | QWK | Log loss | AUC (31+ days) |
|---|---|---|---|
| class prior | -0.0297 | 1.4673 | 0.4762 |
| logistic regression (tabular) | 0.2215 | 1.4033 | 0.632 |
| text-only bag of words | 0.1206 | 1.5533 | 0.5763 |
| gradient boosting (tabular + text) | 0.3257 | 1.3684 | 0.6898 |
| gradient boosting (tabular only) | 0.3221 | 1.3726 | 0.6868 |

The final model, gradient boosting on tabular features plus a stacked bag-of-words text model,
improves on the class prior from QWK -0.0297 to 0.3257, log loss
1.4673 → 1.3684, and AUC for spotting long waits 0.6898.
The description text adds only a small amount of signal over tabular-only boosting (log loss 1.3726 → 1.3684). Most of the signal is in age, breed, photo count, fee and the rescuer's history.

**Does the product use of the model work?** The "longest wait first" spotlight is what steers money.
On held-out rescuers, the top 10% of listings by predicted risk waited 31+ days
**79%** of the time, versus 50% overall.
They were never adopted within 100 days 63% of the time, versus 28% overall.
A calibration table (predicted vs observed rate by decile) is in the notebook and in the app's
"How it works" tab. Slice analysis covers species, age bands, photo counts, short descriptions and
single-listing rescuers.

*Reproducibility:* the tables above come from the run that produced the deployed model. Re-running the attached notebook on Kaggle, which has a different scikit-learn version, gives the same picture within about 0.01 (QWK 0.3302, log loss 1.362, AUC 0.693).


**Browser export.** Trees and text weights are exported to JSON (1322 KB). A parity test
(`test.html`) checks that browser probabilities match sklearn to within 1e-5 on 50 held-out listings.

## Operating cost per 1,000 active users
| Item | Cost |
|---|---|
| Hosting (static, GitHub Pages or any free static host) | $0 |
| Model inference (in the visitor's browser) | $0 |
| Bandwidth (~1322 KB model, cached, plus small photos), within free-tier limits | $0 |
| Payment processing | charged by the provider per donation, paid from the donation |
| **Total platform cost** | **≈ $0 / month** |

Because the platform cost is effectively zero, every ringgit raised, minus the provider's fee,
reaches the animals. Even one RM 10 donation per 1,000 visitors covers the platform.

## Limitations
* Listings are from 2018–19, and adoption behaviour may have shifted since then.
* Adoption speed is banded, so expected days is an approximation. The "100+ days" band uses an
  editable 150-day assumption.
* Listing Doctor shows **associations, not causal effects**. The UI says so.
* Daily care costs in the demo are placeholders. Each shelter enters its own.
* Only the photo count is used, not photo content, to keep inference tiny.

## Reproduce
Run the attached notebook end to end. It writes `model.json`, which the static site loads.
`tools/make_demo_pets.py` builds the demo listings with contact details stripped. The site is
plain HTML/CSS/JS with no build step.
