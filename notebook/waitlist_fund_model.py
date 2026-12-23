# %% [markdown]
# # WaitList Fund: adoption-speed model behind a $0-to-run fundraising system
#
# This notebook trains the model used by the **WaitList Fund** web app (PetFinder.my "AI Fur Good").
# The app turns each pet listing into a transparent fundraising goal
# (`expected days still in care × daily care cost + outstanding vet needs`) and puts
# the animals most likely to wait longest in front of donors.
#
# Everything runs **in the visitor's browser**: the trained model is exported to a JSON file,
# so hosting is a static site and inference costs $0.
#
# Sections: 1) data, 2) features, 3) leakage-safe validation (GroupKFold by rescuer),
# 4) baselines vs text model vs gradient boosting, 5) error analysis and calibration,
# 6) export to JSON and a Python-vs-export parity check.

# %%
import os, json, re, time
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import cohen_kappa_score, log_loss, roc_auc_score, accuracy_score

SEED = 42
N_FOLDS = 5
CLASSES = np.arange(5)
# Midpoint days per AdoptionSpeed class: same day, 1-7, 8-30, 31-90, not adopted after 100 days.
# Class 4 is open-ended. 150 days is an explicit, editable ASSUMPTION used in the app.
CLASS_DAYS = [0.0, 4.0, 19.0, 60.5, 150.0]

def find_data_dir():
    cands = [os.environ.get("PETFINDER_DIR", ""),
             "/kaggle/input/petfinder-ai-fur-good/petfinder-adoption-prediction",
             "/kaggle/input/petfinder-adoption-prediction",
             "data/petfinder-adoption-prediction",
             "../data/petfinder-adoption-prediction"]
    for c in cands:
        if c and os.path.exists(os.path.join(c, "train.csv")):
            return c
    # some Kaggle mounts put train.csv in a train/ subfolder
    for c in cands:
        if c and os.path.exists(os.path.join(c, "train", "train.csv")):
            return os.path.join(c, "train")
    # last resort: search the Kaggle input mount for the adoption-prediction train.csv
    import glob
    hits = [p for p in glob.glob("/kaggle/input/**/train.csv", recursive=True) if "adoption" in p.lower()]
    if hits:
        return os.path.dirname(sorted(hits, key=len)[0])
    raise FileNotFoundError("train.csv not found; set PETFINDER_DIR")

DATA = find_data_dir()
OUT = os.environ.get("WAITLIST_OUT", "output")
os.makedirs(OUT, exist_ok=True)
print("data:", DATA)

def read_labels(name):
    for p in [os.path.join(DATA, name), os.path.join(os.path.dirname(DATA), name)]:
        if os.path.exists(p):
            return pd.read_csv(p)
    return None

# %% [markdown]
# ## 1. Data

# %%
df = pd.read_csv(os.path.join(DATA, "train.csv"))
breeds = read_labels("breed_labels.csv")
states = read_labels("state_labels.csv")
colors = read_labels("color_labels.csv")
print(df.shape)
print(df["AdoptionSpeed"].value_counts(normalize=True).sort_index().round(3))

# %% [markdown]
# ## 2. Features
# Only fields a rescuer can type into a listing form are used, so the same features
# can be computed in the browser. `rescuer_listings` (how many pets this rescuer has listed)
# is asked in the form as a number.

# %%
MIXED_BREED_ID = 307
TOKEN_RE = re.compile(r"[a-z]{2,}")

def tokenize(s):
    return TOKEN_RE.findall(str(s).lower()) if isinstance(s, str) else []

breed_counts = df["Breed1"].value_counts().to_dict()
rescuer_counts = df["RescuerID"].value_counts().to_dict()

def build_features(d, breed_counts, rescuer_listings):
    f = pd.DataFrame(index=d.index)
    f["type"] = d["Type"]
    f["age"] = d["Age"]
    f["breed1"] = d["Breed1"]
    f["breed1_count"] = d["Breed1"].map(breed_counts).fillna(0)
    f["is_mixed"] = ((d["Breed1"] == MIXED_BREED_ID) | ((d["Breed2"] != 0) & (d["Breed2"] != d["Breed1"]))).astype(int)
    f["gender"] = d["Gender"]
    f["color1"] = d["Color1"]
    f["n_colors"] = (d[["Color1", "Color2", "Color3"]] > 0).sum(axis=1)
    f["maturity"] = d["MaturitySize"]
    f["fur"] = d["FurLength"]
    f["vaccinated"] = d["Vaccinated"]
    f["dewormed"] = d["Dewormed"]
    f["sterilized"] = d["Sterilized"]
    f["health"] = d["Health"]
    f["quantity"] = d["Quantity"]
    f["fee"] = d["Fee"]
    f["fee_per_pet"] = d["Fee"] / d["Quantity"].clip(lower=1)
    f["is_free"] = (d["Fee"] == 0).astype(int)
    f["state"] = d["State"]
    f["video_amt"] = d["VideoAmt"]
    f["photo_amt"] = d["PhotoAmt"].fillna(0)
    words = d["Description"].apply(tokenize)
    f["desc_words"] = words.apply(len)
    f["desc_unique_words"] = words.apply(lambda w: len(set(w)))
    name = d["Name"].fillna("").astype(str)
    f["has_name"] = ((name.str.len() > 0) & ~name.str.lower().str.contains("no name")).astype(int)
    f["name_len"] = name.str.len()
    f["rescuer_listings"] = rescuer_listings
    return f

X_tab = build_features(df, breed_counts, df["RescuerID"].map(rescuer_counts))
y = df["AdoptionSpeed"].values
groups = df["RescuerID"].values
TAB_COLS = list(X_tab.columns)
print(len(TAB_COLS), "tabular features")

# %% [markdown]
# ## 3. Leakage-safe validation
# Many public notebooks for the original competition used a plain KFold. One rescuer often lists
# many similar pets, so a random split leaks "this rescuer's pets get adopted fast" into
# validation. We use **GroupKFold on RescuerID**: no rescuer appears in both train and validation.

# %%
gkf = GroupKFold(n_splits=N_FOLDS)
folds = list(gkf.split(X_tab, y, groups))

def qwk(y_true, y_pred):
    return cohen_kappa_score(y_true, y_pred, weights="quadratic")

def summarize(name, P):
    pred = P.argmax(1)
    ev = P @ CLASSES
    ev_cls = np.clip(np.rint(ev), 0, 4).astype(int)
    long_true = (y >= 3).astype(int)
    return {
        "model": name,
        "log_loss": round(log_loss(y, P, labels=CLASSES), 4),
        "accuracy": round(accuracy_score(y, pred), 4),
        "qwk_argmax": round(qwk(y, pred), 4),
        "qwk_expected_value": round(qwk(y, ev_cls), 4),
        "auc_long_stay(>=31d)": round(roc_auc_score(long_true, P[:, 3] + P[:, 4]), 4),
        "auc_not_adopted(>100d)": round(roc_auc_score((y == 4).astype(int), P[:, 4]), 4),
    }

results = []

# Baseline 0: class prior (from training folds)
P_prior = np.zeros((len(y), 5))
for tr, va in folds:
    P_prior[va] = np.bincount(y[tr], minlength=5) / len(tr)
results.append(summarize("class prior", P_prior))

# %% [markdown]
# ## 4a. Baseline 1: multinomial logistic regression on tabular features

# %%
P_lr = np.zeros((len(y), 5))
for tr, va in folds:
    sc = StandardScaler().fit(X_tab.iloc[tr])
    lr = LogisticRegression(max_iter=2000, C=0.5)
    lr.fit(sc.transform(X_tab.iloc[tr]), y[tr])
    P_lr[va] = lr.predict_proba(sc.transform(X_tab.iloc[va]))
results.append(summarize("logistic regression (tabular)", P_lr))

# %% [markdown]
# ## 4b. Text model: bag-of-words logistic regression on the listing description
# Out-of-fold probabilities become 5 stacked features for the tree model. The tokenizer is a
# single regex (`[a-z]{2,}` on lower-cased text), reproduced exactly in JavaScript.

# %%
def make_vectorizer():
    return CountVectorizer(binary=True, lowercase=True, token_pattern=r"[a-z]{2,}",
                           min_df=5, max_features=3000)

texts = df["Description"].fillna("")
P_txt = np.zeros((len(y), 5))
for tr, va in folds:
    vec = make_vectorizer().fit(texts.iloc[tr])
    m = LogisticRegression(max_iter=3000, C=0.1)
    m.fit(vec.transform(texts.iloc[tr]), y[tr])
    P_txt[va] = m.predict_proba(vec.transform(texts.iloc[va]))
results.append(summarize("text-only bag of words", P_txt))

# %% [markdown]
# ## 4c. Gradient boosting on tabular + stacked text probabilities
# Inside each fold the text model is re-fit on that fold's training rows only, with an inner
# GroupKFold to make the training rows' text features out-of-fold too (no leakage).

# %%
GBM_PARAMS = dict(learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=40,
                  l2_regularization=1.0, max_iter=600, early_stopping=True,
                  validation_fraction=0.12, n_iter_no_change=40, random_state=SEED)
TXT_COLS = [f"text_p{k}" for k in range(5)]

def text_oof(idx_train, idx_apply):
    """Text probs for idx_train (inner out-of-fold) and idx_apply (model fit on all idx_train)."""
    inner = GroupKFold(n_splits=4)
    oof = np.zeros((len(idx_train), 5))
    for itr, iva in inner.split(idx_train, y[idx_train], groups[idx_train]):
        vec = make_vectorizer().fit(texts.iloc[idx_train[itr]])
        m = LogisticRegression(max_iter=3000, C=0.1).fit(vec.transform(texts.iloc[idx_train[itr]]), y[idx_train[itr]])
        oof[iva] = m.predict_proba(vec.transform(texts.iloc[idx_train[iva]]))
    vec = make_vectorizer().fit(texts.iloc[idx_train])
    m = LogisticRegression(max_iter=3000, C=0.1).fit(vec.transform(texts.iloc[idx_train]), y[idx_train])
    return oof, m.predict_proba(vec.transform(texts.iloc[idx_apply]))

P_gbm = np.zeros((len(y), 5))
best_iters = []
t0 = time.time()
for k, (tr, va) in enumerate(folds):
    txt_tr, txt_va = text_oof(tr, va)
    Xtr = np.hstack([X_tab.iloc[tr].values, txt_tr])
    Xva = np.hstack([X_tab.iloc[va].values, txt_va])
    gbm = HistGradientBoostingClassifier(**GBM_PARAMS).fit(Xtr, y[tr])
    P_gbm[va] = gbm.predict_proba(Xva)
    best_iters.append(gbm.n_iter_)
    print(f"fold {k}: iters={gbm.n_iter_}  ({time.time()-t0:.0f}s)")
results.append(summarize("gradient boosting (tabular + text)", P_gbm))

# Also: GBM without the text features, to show what text adds
P_gbm_tab = np.zeros((len(y), 5))
for tr, va in folds:
    g = HistGradientBoostingClassifier(**GBM_PARAMS).fit(X_tab.iloc[tr].values, y[tr])
    P_gbm_tab[va] = g.predict_proba(X_tab.iloc[va].values)
results.append(summarize("gradient boosting (tabular only)", P_gbm_tab))

res = pd.DataFrame(results).set_index("model")
res

# %% [markdown]
# ## 5. Error analysis and calibration
# The app uses two quantities: P(long stay) = P(31-90 d) + P(>100 d), and the expected days in
# care. Here we check them on held-out rescuers.

# %%
P = P_gbm
p_long = P[:, 3] + P[:, 4]
exp_days = P @ np.array(CLASS_DAYS)
true_days = np.array(CLASS_DAYS)[y]

calib = pd.DataFrame({"p_long": p_long, "is_long": (y >= 3).astype(int)})
calib["decile"] = pd.qcut(calib["p_long"], 10, labels=False, duplicates="drop")
calib_tbl = calib.groupby("decile").agg(n=("is_long", "size"), mean_pred=("p_long", "mean"),
                                         observed=("is_long", "mean")).round(3)
print("Calibration of P(long stay), by predicted decile:")
calib_tbl

# %%
def slice_report(mask_dict):
    rows = []
    for name, m in mask_dict.items():
        if m.sum() < 30:
            continue
        rows.append({"slice": name, "n": int(m.sum()),
                     "qwk": round(qwk(y[m], P[m].argmax(1)), 3),
                     "auc_long": round(roc_auc_score((y[m] >= 3).astype(int), p_long[m]), 3)
                                 if len(set((y[m] >= 3).astype(int))) > 1 else np.nan,
                     "mean_abs_err_days": round(np.abs(exp_days[m] - true_days[m]).mean(), 1)})
    return pd.DataFrame(rows).set_index("slice")

slices = {
    "dogs": df["Type"].values == 1, "cats": df["Type"].values == 2,
    "age < 6 months": df["Age"].values < 6, "age 6-36 months": (df["Age"].values >= 6) & (df["Age"].values <= 36),
    "age > 36 months": df["Age"].values > 36,
    "0 photos": df["PhotoAmt"].fillna(0).values == 0, "1-3 photos": df["PhotoAmt"].fillna(0).between(1, 3).values,
    "4+ photos": df["PhotoAmt"].fillna(0).values >= 4,
    "short description (<20 words)": X_tab["desc_words"].values < 20,
    "single-listing rescuers": X_tab["rescuer_listings"].values == 1,
}
slice_tbl = slice_report(slices)
slice_tbl

# %% [markdown]
# **Business check: does the "Waiting Longest" spotlight pick the right animals?**
# If the app highlights the top 10% of listings by P(long stay), what share of them actually
# waited 31+ days, compared with the base rate?

# %%
top = p_long >= np.quantile(p_long, 0.9)
spotlight = {"base_rate_long_stay": round(float((y >= 3).mean()), 3),
             "top10pct_long_stay_rate": round(float((y[top] >= 3).mean()), 3),
             "top10pct_not_adopted_rate": round(float((y[top] == 4).mean()), 3),
             "base_rate_not_adopted": round(float((y == 4).mean()), 3)}
spotlight

# %% [markdown]
# ## 6. Final model and export to the browser
# Fit the text model and the GBM on all rows (GBM iterations = median of the CV early-stopping
# iterations), then export to compact JSON.

# %%
n_iter_final = int(np.median(best_iters))
all_idx = np.arange(len(y))
txt_all_oof, _ = text_oof(all_idx, all_idx[:1])
vec_final = make_vectorizer().fit(texts)
txt_final = LogisticRegression(max_iter=3000, C=0.1).fit(vec_final.transform(texts), y)
final_params = {**GBM_PARAMS, "max_iter": n_iter_final, "early_stopping": False}
X_all = np.hstack([X_tab.values, txt_all_oof])
gbm_final = HistGradientBoostingClassifier(**final_params).fit(X_all, y)
print("final GBM iterations:", gbm_final.n_iter_)

# %%
def export_hgb(model):
    """Export sklearn HistGradientBoostingClassifier trees (numeric splits only) to plain lists."""
    trees = []
    for it in model._predictors:
        per_class = []
        for pred in it:
            nd = pred.nodes
            assert not nd["is_categorical"].any(), "categorical splits not supported by the exporter"
            per_class.append({
                "f": nd["feature_idx"].astype(int).tolist(),
                "t": [float(x) for x in nd["num_threshold"]],
                "l": nd["left"].astype(int).tolist(),
                "r": nd["right"].astype(int).tolist(),
                "m": nd["missing_go_to_left"].astype(int).tolist(),
                "leaf": nd["is_leaf"].astype(int).tolist(),
                "v": [round(float(x), 10) for x in nd["value"]],
            })
        trees.append(per_class)
    base = np.asarray(model._baseline_prediction).ravel().tolist()
    return {"baseline": base, "trees": trees}

def predict_exported(exp, X):
    raw = np.tile(np.array(exp["baseline"]), (X.shape[0], 1))
    for it in exp["trees"]:
        for k, t in enumerate(it):
            for i in range(X.shape[0]):
                n = 0
                while not t["leaf"][n]:
                    x = X[i, t["f"][n]]
                    if np.isnan(x):
                        n = t["l"][n] if t["m"][n] else t["r"][n]
                    else:
                        n = t["l"][n] if x <= t["t"][n] else t["r"][n]
                raw[i, k] += t["v"][n]
    raw -= raw.max(1, keepdims=True)
    e = np.exp(raw)
    return e / e.sum(1, keepdims=True)

gbm_json = export_hgb(gbm_final)
# Parity: exported trees vs sklearn on 300 rows
idx = np.random.default_rng(0).choice(len(y), size=min(300, len(y)), replace=False)
diff = np.abs(predict_exported(gbm_json, X_all[idx]) - gbm_final.predict_proba(X_all[idx])).max()
print("max |exported - sklearn| probability difference:", diff)
assert diff < 1e-5

# %%
vocab = vec_final.vocabulary_
inv = sorted(vocab.items(), key=lambda kv: kv[1])
text_json = {
    "token_regex": "[a-z]{2,}",
    "vocab": [w for w, _ in inv],
    "coef": [[round(float(c), 9) for c in row] for row in txt_final.coef_],
    "intercept": [round(float(c), 9) for c in txt_final.intercept_],
}

def labels_json(frame, id_col, name_col, extra=None):
    if frame is None:
        return []
    cols = [id_col, name_col] + ([extra] if extra else [])
    return frame[cols].rename(columns={id_col: "id", name_col: "name"}).to_dict("records")

model_json = {
    "version": 1,
    "trained_on_rows": int(len(y)),
    "features": TAB_COLS + TXT_COLS,
    "class_days": CLASS_DAYS,
    "breed_counts": {str(int(k)): int(v) for k, v in breed_counts.items()},
    "breeds": labels_json(breeds, "BreedID", "BreedName", "Type"),
    "states": labels_json(states, "StateID", "StateName"),
    "colors": labels_json(colors, "ColorID", "ColorName"),
    "gbm": gbm_json,
    "text": text_json,
    "cv_metrics": res.reset_index().to_dict("records"),
    "calibration": calib_tbl.reset_index().to_dict("records"),
    "spotlight": spotlight,
}
path = os.path.join(OUT, "model.json")
with open(path, "w") as fh:
    json.dump(model_json, fh, separators=(",", ":"))
print(f"wrote {path}: {os.path.getsize(path)/1024:.0f} KB")

# Parity fixture for the JavaScript test: raw rows + expected probabilities
fixture_rows = df.iloc[idx[:50]].copy()
# This fixture ships with the public site, so strip phone numbers / emails / URLs from descriptions
# and drop RescuerID (the browser only needs the rescuer's listing count).
CONTACT = re.compile(r"(\+?\d[\d\s\-]{6,}\d)|(\S+@\S+)|(https?://\S+)|(www\.\S+)", re.I)
fixture_rows["Description"] = fixture_rows["Description"].fillna("").map(lambda s: CONTACT.sub("[contact removed]", s))
fixture = {"rows": json.loads(fixture_rows.drop(columns=["AdoptionSpeed", "RescuerID"]).to_json(orient="records")),
           "rescuer_listings": [int(rescuer_counts[r]) for r in fixture_rows["RescuerID"]]}
# expected probs computed with the FINAL text model (the browser has no out-of-fold text probs)
X_fix_tab = build_features(fixture_rows, breed_counts, pd.Series(fixture["rescuer_listings"], index=fixture_rows.index))
X_fix = np.hstack([X_fix_tab.values, txt_final.predict_proba(vec_final.transform(fixture_rows["Description"].fillna("")))])
fixture["expected_proba"] = gbm_final.predict_proba(X_fix).round(7).tolist()
with open(os.path.join(OUT, "parity_fixture.json"), "w") as fh:
    json.dump(fixture, fh)
print("wrote parity fixture")

# %% [markdown]
# ## Limitations
# * AdoptionSpeed is banded, so "expected days" is an approximation; class 4 ("not adopted
#   after 100 days") is open-ended and its 150-day value is an assumption the rescuer can edit.
# * The data is historical (2018-2019 listings). Adoption behaviour may have shifted since then.
# * Listing Doctor shows **associations** learned from history, not causal effects. Adding photos
#   is associated with faster adoption, but the model cannot prove that adding photos causes it.
# * Photos themselves are not used (only photo count) to keep in-browser inference tiny.
