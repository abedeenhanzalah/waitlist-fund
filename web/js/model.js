// In-browser inference for WaitList Fund. Mirrors build_features() and the exported
// text + gradient-boosting model in notebook/waitlist_fund_model.py exactly.
// No network calls, no server: this is why inference costs $0.

const MIXED_BREED_ID = 307;

export function tokenize(s, re) {
  if (typeof s !== "string") return [];
  return s.toLowerCase().match(re) || [];
}

function softmax(z) {
  const m = Math.max(...z);
  const e = z.map((v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}

export class AdoptionModel {
  constructor(json) {
    this.j = json;
    this.re = new RegExp(json.text.token_regex, "g");
    this.vocabIndex = new Map(json.text.vocab.map((w, i) => [w, i]));
    this.classDays = json.class_days.slice();
  }

  // listing: object with the same field names as train.csv (Type, Age, Breed1, ...).
  tabularFeatures(listing, rescuerListings) {
    const L = listing;
    const num = (v, d = 0) => (v === null || v === undefined || v === "" || Number.isNaN(+v) ? d : +v);
    const breed1 = num(L.Breed1), breed2 = num(L.Breed2);
    const qty = num(L.Quantity, 1), fee = num(L.Fee);
    const words = tokenize(L.Description, this.re);
    const name = L.Name == null ? "" : String(L.Name);
    const f = {
      type: num(L.Type),
      age: num(L.Age),
      breed1,
      breed1_count: this.j.breed_counts[String(breed1)] || 0,
      is_mixed: breed1 === MIXED_BREED_ID || (breed2 !== 0 && breed2 !== breed1) ? 1 : 0,
      gender: num(L.Gender),
      color1: num(L.Color1),
      n_colors: [L.Color1, L.Color2, L.Color3].filter((c) => num(c) > 0).length,
      maturity: num(L.MaturitySize),
      fur: num(L.FurLength),
      vaccinated: num(L.Vaccinated),
      dewormed: num(L.Dewormed),
      sterilized: num(L.Sterilized),
      health: num(L.Health),
      quantity: qty,
      fee,
      fee_per_pet: fee / Math.max(qty, 1),
      is_free: fee === 0 ? 1 : 0,
      state: num(L.State),
      video_amt: num(L.VideoAmt),
      photo_amt: num(L.PhotoAmt),
      desc_words: words.length,
      desc_unique_words: new Set(words).size,
      has_name: name.length > 0 && !name.toLowerCase().includes("no name") ? 1 : 0,
      name_len: [...name].length,
      rescuer_listings: num(rescuerListings, 1),
    };
    return { f, words };
  }

  textProba(words) {
    const t = this.j.text;
    const z = t.intercept.slice();
    for (const w of new Set(words)) {
      const i = this.vocabIndex.get(w);
      if (i === undefined) continue;
      for (let k = 0; k < z.length; k++) z[k] += t.coef[k][i];
    }
    return softmax(z);
  }

  gbmProba(x) {
    const g = this.j.gbm;
    const raw = g.baseline.slice();
    for (const it of g.trees) {
      for (let k = 0; k < it.length; k++) {
        const t = it[k];
        let n = 0;
        while (!t.leaf[n]) {
          const v = x[t.f[n]];
          if (Number.isNaN(v)) n = t.m[n] ? t.l[n] : t.r[n];
          else n = v <= t.t[n] ? t.l[n] : t.r[n];
        }
        raw[k] += t.v[n];
      }
    }
    return softmax(raw);
  }

  predict(listing, rescuerListings = 1) {
    const { f, words } = this.tabularFeatures(listing, rescuerListings);
    const tp = this.textProba(words);
    const x = this.j.features.map((name) => {
      if (name.startsWith("text_p")) return tp[+name.slice(6)];
      return f[name];
    });
    const p = this.gbmProba(x);
    const expDays = p.reduce((a, pk, k) => a + pk * this.classDays[k], 0);
    return {
      proba: p,
      pAdopted30: p[0] + p[1] + p[2],
      pLongStay: p[3] + p[4],
      pNotAdopted100: p[4],
      expectedDays: expDays,
      features: f,
    };
  }
}

export async function loadModel(url = "data/model.json") {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`model load failed: ${r.status}`);
  return new AdoptionModel(await r.json());
}
