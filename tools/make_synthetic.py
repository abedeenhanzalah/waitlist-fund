"""Synthetic stand-in for PetFinder.my Adoption Prediction, used ONLY to smoke-test the
pipeline before the real Kaggle data is downloaded. No metric from this data is ever
reported. Same column names/encodings as the real train.csv and label files.

usage: python tools/make_synthetic.py OUT_DIR
"""
import sys, os
import numpy as np
import pandas as pd

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(0)
n = 3000

words_fast = "playful cute puppy kitten friendly active healthy adorable".split()
words_slow = "old shy sick injured blind adult senior quiet".split()
filler = "she he is very loves to play with people and other dogs cats please adopt contact me".split()

typ = rng.integers(1, 3, n)
age = np.where(rng.random(n) < 0.6, rng.integers(1, 6, n), rng.integers(6, 120, n))
photo = rng.poisson(3, n)
fee = np.where(rng.random(n) < 0.8, 0, rng.choice([50, 100, 150, 300], n))
health = rng.choice([1, 2, 3], n, p=[0.95, 0.04, 0.01])
lat = -0.02 * age + 0.25 * np.minimum(photo, 6) - 0.002 * fee - 0.8 * (health - 1) + rng.normal(0, 1, n)
speed = np.digitize(-lat, np.quantile(-lat, [0.03, 0.22, 0.49, 0.72]))
desc = []
for l in lat:
    k = rng.integers(5, 60)
    pool = filler + (words_fast if l > 0 else words_slow)
    desc.append(" ".join(rng.choice(pool, k)))
df = pd.DataFrame({
    "Type": typ, "Name": pd.Series(np.where(rng.random(n) < 0.9, "Milo", ""), dtype=object).replace("", None), "Age": age,
    "Breed1": np.where(typ == 1, 307, 266), "Breed2": 0,
    "Gender": rng.integers(1, 4, n), "Color1": rng.integers(1, 8, n), "Color2": rng.integers(0, 8, n),
    "Color3": 0, "MaturitySize": rng.integers(1, 4, n), "FurLength": rng.integers(1, 4, n),
    "Vaccinated": rng.integers(1, 4, n), "Dewormed": rng.integers(1, 4, n),
    "Sterilized": rng.integers(1, 4, n), "Health": health, "Quantity": rng.choice([1, 1, 1, 2, 3], n),
    "Fee": fee, "State": rng.choice([41326, 41401, 41327], n),
    "RescuerID": [f"r{x}" for x in rng.integers(0, 600, n)], "VideoAmt": 0,
    "Description": desc, "PetID": [f"p{i:05d}" for i in range(n)], "PhotoAmt": photo.astype(float),
    "AdoptionSpeed": speed,
})
df.to_csv(os.path.join(out, "train.csv"), index=False)
pd.DataFrame({"BreedID": [307, 266], "Type": [1, 2], "BreedName": ["Mixed Breed", "Domestic Short Hair"]}).to_csv(
    os.path.join(out, "breed_labels.csv"), index=False)
pd.DataFrame({"StateID": [41326, 41401, 41327], "StateName": ["Selangor", "Kuala Lumpur", "Penang"]}).to_csv(
    os.path.join(out, "state_labels.csv"), index=False)
pd.DataFrame({"ColorID": range(1, 8), "ColorName": ["Black", "Brown", "Golden", "Yellow", "Cream", "Gray", "White"]}).to_csv(
    os.path.join(out, "color_labels.csv"), index=False)
print("wrote synthetic data to", out)
