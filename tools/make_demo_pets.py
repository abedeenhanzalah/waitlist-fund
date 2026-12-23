"""Build the web app's data folder from the training output and the starter dataset.

usage: python tools/make_demo_pets.py DATA_DIR MODEL_OUT_DIR WEB_DIR [N]

- copies model.json and parity_fixture.json into WEB_DIR/data/
- picks N historical listings (single animals, varied adoption speed) as demo pets,
  strips phone numbers / emails / URLs from descriptions, and writes WEB_DIR/data/pets.json
- if DATA_DIR/train_images exists and Pillow is installed, writes 360px thumbnails to WEB_DIR/img/

Historical starter-dataset listings only; nothing is taken from the live PetFinder.my site.
"""
import os, re, sys, json, shutil
import pandas as pd

data_dir, model_out, web = sys.argv[1], sys.argv[2], sys.argv[3]
n = int(sys.argv[4]) if len(sys.argv) > 4 else 24
os.makedirs(os.path.join(web, "data"), exist_ok=True)
for f in ("model.json", "parity_fixture.json"):
    shutil.copy(os.path.join(model_out, f), os.path.join(web, "data", f))

df = pd.read_csv(os.path.join(data_dir, "train.csv"))
rescuer_counts = df["RescuerID"].value_counts()
pool = df[(df["Quantity"] == 1) & df["Name"].notna() & (df["Description"].fillna("").str.len() > 80)
          & ~df["Name"].str.lower().str.contains("no name|unknown|^\\s*$", na=True)]
# stratify across the 5 speed classes so the demo shows the full range
per = max(1, n // 5)
picked = (pool.groupby("AdoptionSpeed", group_keys=False)
              .apply(lambda g: g.sample(min(len(g), per), random_state=7), include_groups=False))
picked = picked.sample(frac=1, random_state=7).head(n)

CONTACT = re.compile(r"(\+?\d[\d\s\-]{6,}\d)|(\S+@\S+)|(https?://\S+)|(www\.\S+)", re.I)

def clean(s):
    s = CONTACT.sub("[contact removed]", str(s))
    return re.sub(r"\s+", " ", s).strip()[:600]

img_dir = os.path.join(data_dir, "train_images")
have_imgs = os.path.isdir(img_dir)
if have_imgs:
    try:
        from PIL import Image
    except ImportError:
        have_imgs = False
os.makedirs(os.path.join(web, "img"), exist_ok=True)

keep = ["PetID", "Type", "Name", "Age", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3",
        "MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized", "Health", "Quantity",
        "Fee", "State", "VideoAmt", "PhotoAmt", "Description"]
pets = []
for _, r in picked.iterrows():
    p = {k: (None if pd.isna(r[k]) else (r[k].item() if hasattr(r[k], "item") else r[k])) for k in keep}
    p["Description"] = clean(r["Description"])
    p["rescuer_listings"] = int(rescuer_counts[r["RescuerID"]])
    p["img"] = None
    src = os.path.join(img_dir, f"{r['PetID']}-1.jpg")
    if have_imgs and os.path.exists(src):
        im = Image.open(src).convert("RGB")
        im.thumbnail((360, 360))
        dst = f"img/{r['PetID']}.jpg"
        im.save(os.path.join(web, dst), quality=80)
        p["img"] = dst
    pets.append(p)

with open(os.path.join(web, "data", "pets.json"), "w", encoding="utf-8") as fh:
    json.dump(pets, fh, ensure_ascii=False)
print(f"wrote {len(pets)} demo pets ({sum(1 for p in pets if p['img'])} with photos)")
