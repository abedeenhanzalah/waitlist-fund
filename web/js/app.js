import { loadModel } from "./model.js";

// ---------- settings (editable assumptions, persisted per device) ----------
const DEFAULTS = {
  dailyCost: { 1: 8, 2: 6 },        // RM per animal per day, dog / cat: PLACEHOLDER, rescuer edits
  class4Days: 150,                   // days assumed for "not adopted after 100 days"
  vet: { vaccine: 80, deworm: 20, sterilise: { 1: 200, 2: 120 } }, // RM placeholders
  matchPool: 2000,                   // simulated sponsor matching pool (RM)
  matchThreshold: 0.5,               // match only pets with P(long stay) >= this
};
const LS = "waitlist-fund-v1";
const state = load() || { settings: structuredClone(DEFAULTS), raised: {}, poolUsed: 0, lastPay: 0, boosts: {} };
function load() { try { return JSON.parse(localStorage.getItem(LS)); } catch { return null; } }
function save() { try { localStorage.setItem(LS, JSON.stringify(state)); } catch { /* private mode */ } }

const $ = (s, el = document) => el.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const rm = (v) => "RM " + Math.round(v).toLocaleString("en-MY");
const pct = (v) => Math.round(v * 100) + "%";
const pctP = (v) => Math.min(99, Math.max(1, Math.round(v * 100))) + "%"; // probabilities: never show 0% or 100%

let model, pets = [], breedName = new Map(), stateName = new Map();

function toast(msg) {
  const t = $("#toast");
  t.textContent = msg;
  t.classList.add("show");
  clearTimeout(toast.h);
  toast.h = setTimeout(() => t.classList.remove("show"), 3200);
}

// ---------- fundraising maths ----------
function vetNeeds(L) {
  const v = state.settings.vet, items = [];
  if (+L.Vaccinated === 2) items.push(["Vaccination", v.vaccine]);
  if (+L.Dewormed === 2) items.push(["Deworming", v.deworm]);
  if (+L.Sterilized === 2 && +L.Age >= 6) items.push(["Sterilisation", v.sterilise[+L.Type] ?? v.sterilise[1]]);
  return items;
}
function assess(L, rescuerListings) {
  model.classDays[4] = +state.settings.class4Days;
  const p = model.predict(L, rescuerListings);
  const qty = Math.max(1, +L.Quantity || 1);
  const daily = +state.settings.dailyCost[+L.Type] || 7;
  const careCost = p.expectedDays * daily * qty;
  const vet = vetNeeds(L);
  const goal = Math.max(20, Math.round((careCost + vet.reduce((a, [, c]) => a + c, 0)) / 5) * 5);
  return { ...p, daily, careCost, vet, goal };
}
function waitLabel(pLong) {
  if (pLong >= 0.65) return ["Very likely long wait", "hi"];
  if (pLong >= 0.45) return ["Likely long wait", "mid"];
  return ["Likely adopted sooner", "lo"];
}

// ---------- donate tab ----------
function renderPool() {
  const s = state.settings, left = Math.max(0, s.matchPool - state.poolUsed);
  $("#pool").innerHTML = `
    <div class="pool-inner">
      <div><strong>Matching pool (simulated sponsor):</strong> ${rm(left)} left of ${rm(s.matchPool)}.
      Donations to pets with a <em>≥ ${pct(s.matchThreshold)}</em> predicted chance of waiting 31+ days are matched 1:1.</div>
      <div class="bar"><span style="width:${(100 * left) / s.matchPool}%"></span></div>
    </div>`;
}

function petCard(p) {
  const a = p._a, raised = state.raised[p.PetID] || 0;
  const [label, cls] = waitLabel(a.pLongStay);
  const breed = breedName.get(+p.Breed1) || (+p.Type === 1 ? "Dog" : "Cat");
  const ageTxt = +p.Age < 12 ? `${p.Age} mo` : `${Math.floor(p.Age / 12)} yr${+p.Age >= 24 ? "s" : ""}`;
  const img = p.img
    ? `<img src="${esc(p.img)}" alt="Photo of ${esc(p.Name)}" loading="lazy">`
    : `<div class="ph" aria-hidden="true">${+p.Type === 1 ? "🐕" : "🐈"}</div>`;
  const boosted = state.boosts[p.PetID] ? `<span class="chip boost">Boosted</span>` : "";
  return `
  <article class="card pet" data-id="${esc(p.PetID)}">
    ${img}
    <div class="body">
      <h3>${esc(p.Name)} ${boosted}</h3>
      <p class="meta">${esc(breed)} · ${ageTxt} · ${esc(stateName.get(+p.State) || "Malaysia")}</p>
      <p><span class="chip ${cls}" title="Model estimate from historical PetFinder.my listings">${label}: ${pctP(a.pLongStay)} chance of 31+ days</span></p>
      <p class="desc">${esc(String(p.Description || "").slice(0, 180))}${String(p.Description || "").length > 180 ? "…" : ""}</p>
      <details><summary>How the goal of ${rm(a.goal)} is calculated</summary>
        <ul class="tiny">
          <li>Expected days in care: <strong>${a.expectedDays.toFixed(0)}</strong> (model)</li>
          <li>× daily care cost ${rm(a.daily)} = ${rm(a.careCost)}</li>
          ${a.vet.map(([n, c]) => `<li>+ ${esc(n)} ${rm(c)}</li>`).join("")}
        </ul>
      </details>
      <div class="progress" aria-label="Raised ${rm(raised)} of ${rm(a.goal)}">
        <div class="bar"><span style="width:${Math.min(100, (100 * raised) / a.goal)}%"></span></div>
        <span class="tiny">${rm(raised)} of ${rm(a.goal)}</span>
      </div>
      <div class="actions">
        <button class="primary" data-act="donate">Sponsor ${esc(p.Name)}'s wait</button>
        <button data-act="share">Share card</button>
      </div>
    </div>
  </article>`;
}

function renderGrid() {
  const type = $("#filter-type").value, sort = $("#sort").value;
  let list = pets.filter((p) => type === "all" || String(p.Type) === type);
  const gap = (p) => p._a.goal - (state.raised[p.PetID] || 0);
  list.sort((a, b) =>
    (state.boosts[b.PetID] ? 1 : 0) - (state.boosts[a.PetID] ? 1 : 0) ||
    (sort === "long" ? b._a.pLongStay - a._a.pLongStay : sort === "goal" ? gap(b) - gap(a) : a.Age - b.Age));
  $("#grid").innerHTML = list.map(petCard).join("") || `<p class="muted">No animals match.</p>`;
}

let current = null;
function openDonate(p) {
  current = p;
  const a = p._a;
  $("#dd-title").textContent = `Sponsor ${p.Name}'s wait`;
  $("#dd-sub").textContent = `${rm(a.daily)} covers one day of food and care. ${p.Name} is expected to need about ${a.expectedDays.toFixed(0)} days of care.`;
  $("#dd-amounts").innerHTML = [1, 7, 30].map((d) =>
    `<button type="button" data-amt="${Math.round(d * a.daily)}">${d} day${d > 1 ? "s" : ""}<br><strong>${rm(d * a.daily)}</strong></button>`).join("");
  $("#dd-custom").value = "";
  const matched = a.pLongStay >= state.settings.matchThreshold && state.poolUsed < state.settings.matchPool;
  $("#dd-match").textContent = matched ? "This animal qualifies for sponsor matching: your gift is doubled." : "";
  $("#donate-dialog").showModal();
}

function simulatePay(amount, honeypot) {
  const now = Date.now();
  if (honeypot) return toast("Payment blocked.");                        // bot filled hidden field
  if (now - state.lastPay < 8000) return toast("Please wait a few seconds between payments.");
  if (!(amount >= 2 && amount <= 5000)) return toast("Enter an amount between RM 2 and RM 5,000.");
  const a = current._a;
  let match = 0;
  if (a.pLongStay >= state.settings.matchThreshold)
    match = Math.min(amount, Math.max(0, state.settings.matchPool - state.poolUsed));
  state.poolUsed += match;
  state.raised[current.PetID] = (state.raised[current.PetID] || 0) + amount + match;
  state.lastPay = now;
  save();
  renderPool(); renderGrid();
  toast(`Simulated payment of ${rm(amount)}${match ? ` + ${rm(match)} matched` : ""} for ${current.Name}. Thank you!`);
}

async function shareCard(p) {
  const a = p._a, c = document.createElement("canvas");
  c.width = 1080; c.height = 1080;
  const g = c.getContext("2d");
  g.fillStyle = "#fff8ef"; g.fillRect(0, 0, 1080, 1080);
  if (p.img) {
    try {
      const im = new Image(); im.src = p.img; await im.decode();
      const s = Math.max(1080 / im.width, 620 / im.height);
      g.drawImage(im, (1080 - im.width * s) / 2, 0, im.width * s, im.height * s);
    } catch { /* no image */ }
  } else {
    g.font = "280px serif"; g.textAlign = "center"; g.fillText(+p.Type === 1 ? "🐕" : "🐈", 540, 420);
  }
  g.fillStyle = "#fff8ef"; g.fillRect(0, 620, 1080, 460);
  g.fillStyle = "#3b2414"; g.textAlign = "left";
  g.font = "bold 64px system-ui"; g.fillText(`Help ${p.Name} through the wait`, 60, 710);
  g.font = "40px system-ui";
  const raised = state.raised[p.PetID] || 0;
  g.fillText(`${rm(Math.max(0, a.goal - raised))} to go · ${rm(a.daily)} = one day of care`, 60, 790);
  g.fillText(`Animals like ${p.Name} often wait 1–3 months or more.`, 60, 850);
  g.fillStyle = "#e9dccb"; g.fillRect(60, 900, 960, 36);
  g.fillStyle = "#d9692b"; g.fillRect(60, 900, 960 * Math.min(1, raised / a.goal), 36);
  g.fillStyle = "#3b2414"; g.font = "bold 36px system-ui"; g.fillText("WaitList Fund × PetFinder.my", 60, 1010);
  const url = c.toDataURL("image/png");
  const link = Object.assign(document.createElement("a"), { href: url, download: `waitlist-${p.PetID}.png` });
  link.click();
  toast("Share card downloaded.");
}

// ---------- listing doctor ----------
function formListing(form) {
  const d = Object.fromEntries(new FormData(form).entries());
  const nc = Math.min(3, Math.max(1, +d.n_colors_ui || 1));
  return {
    listing: {
      Type: +d.Type, Name: d.Name.trim(), Age: +d.Age, Breed1: +d.Breed1, Breed2: 0, Gender: +d.Gender,
      Color1: +d.Color1, Color2: nc >= 2 ? 7 : 0, Color3: nc >= 3 ? 6 : 0, MaturitySize: +d.MaturitySize,
      FurLength: +d.FurLength, Vaccinated: +d.Vaccinated, Dewormed: +d.Dewormed, Sterilized: +d.Sterilized,
      Health: +d.Health, Quantity: 1, Fee: +d.Fee, State: +d.State, VideoAmt: +d.VideoAmt,
      PhotoAmt: +d.PhotoAmt, Description: d.Description,
    },
    rescuer: Math.max(1, +d.rescuer_listings || 1),
    honeypot: d.website,
  };
}

function whatIfs(L, rescuer, base) {
  const tries = [];
  const add = (label, patch, note) => tries.push({ label, patch, note });
  if (+L.PhotoAmt < 5) add(`Add photos (${L.PhotoAmt} → 5)`, { PhotoAmt: 5 }, "Clear, well-lit photos of the face.");
  if (+L.VideoAmt === 0) add("Add a short video", { VideoAmt: 1 }, "10–20 seconds of play or walking.");
  if (+L.Vaccinated !== 1) add("Vaccinate and say so", { Vaccinated: 1 }, "Adds cost but reassures adopters.");
  if (+L.Dewormed !== 1) add("Deworm and say so", { Dewormed: 1 }, "");
  if (+L.Fee > 0) add(`Waive the fee (RM ${L.Fee} → 0)`, { Fee: 0 }, "Or explain what the fee covers.");
  if (!L.Name) add("Give the animal a name", { Name: "Buddy" }, "Named listings feel more personal.");
  const words = (L.Description || "").trim().split(/\s+/).filter(Boolean).length;
  return {
    rows: tries.map((t) => {
      const p = model.predict({ ...L, ...t.patch }, rescuer);
      return { ...t, delta: p.pAdopted30 - base.pAdopted30 };
    }).filter((t) => t.delta > 0.005).sort((a, b) => b.delta - a.delta),
    words,
  };
}

function renderDoctor(e) {
  e.preventDefault();
  const { listing: L, rescuer, honeypot } = formListing(e.target);
  if (honeypot) return;
  if (!(L.Age >= 0)) return toast("Enter the age in months.");
  const a = assess(L, rescuer);
  const wi = whatIfs(L, rescuer, a);
  const [label, cls] = waitLabel(a.pLongStay);
  $("#doctor-result").innerHTML = `
    <h2>${esc(L.Name || "This listing")}</h2>
    <div class="gauges">
      <div class="gauge"><span class="big">${pctP(a.pAdopted30)}</span><span>chance of adoption within 30 days</span></div>
      <div class="gauge"><span class="big">${a.expectedDays.toFixed(0)}</span><span>expected days in care</span></div>
      <div class="gauge"><span class="big">${rm(a.goal)}</span><span>suggested fundraising goal</span></div>
    </div>
    <p><span class="chip ${cls}">${label}</span></p>
    <h3>Changes linked with faster adoption</h3>
    ${wi.rows.length ? `<ul class="whatif">${wi.rows.map((r) =>
      `<li><strong>${esc(r.label)}</strong>: chance of adoption within 30 days goes up ${Math.round(r.delta * 100)} percentage point${Math.round(r.delta * 100) === 1 ? "" : "s"}${r.note ? ` <span class="muted">(${esc(r.note)})</span>` : ""}</li>`).join("")}</ul>`
      : `<p class="muted">No single change makes a meaningful difference. This listing already looks strong.</p>`}
    ${wi.words < 40 ? `<p>Your description has ${wi.words} words. Longer, more specific descriptions (temperament, habits, health) are common in listings that were adopted quickly.</p>` : ""}
    <p class="tiny muted">These are <strong>associations</strong> learned from 2018–19 PetFinder.my listings, not guaranteed effects.
      Listings with more photos were adopted faster on average, but the model cannot prove the photos caused it.</p>
    <div class="boost">
      <strong>Boost pack (optional, pay what you want):</strong> pin this animal to the top of "Sponsor the wait" for 7 days.
      <button class="primary" id="boost-btn">Simulate RM 5 boost</button>
    </div>`;
  $("#boost-btn").onclick = () => toast("Simulated: boost purchased. In production the RM 5 goes to the platform's general rescue fund.");
}

// ---------- how it works ----------
function renderHow() {
  const j = model.j, s = state.settings;
  const metrics = j.cv_metrics.map((m) => `<tr><td>${esc(m.model)}</td><td>${m.qwk_argmax}</td><td>${m.log_loss}</td><td>${m["auc_long_stay(>=31d)"]}</td></tr>`).join("");
  const cal = j.calibration.map((c) => `<tr><td>${c.decile + 1}</td><td>${c.n}</td><td>${pct(c.mean_pred)}</td><td>${pct(c.observed)}</td></tr>`).join("");
  const sp = j.spotlight;
  $("#how").innerHTML = `
  <h2>How WaitList Fund works</h2>
  <ol>
    <li><strong>Predict the wait.</strong> A gradient-boosted tree model, trained on ${j.trained_on_rows.toLocaleString()} historical PetFinder.my listings,
      estimates how long each animal is likely to wait (same day, 1–7 days, 8–30, 31–90, or 100+ days).</li>
    <li><strong>Set a transparent goal.</strong> Goal = expected days in care × daily care cost + outstanding vet needs. Every card shows the calculation.</li>
    <li><strong>Send donors to the animals who need it most.</strong> Pets most likely to wait 31+ days are shown first, and only they qualify for sponsor matching.</li>
    <li><strong>Help rescuers write better listings.</strong> The Listing Doctor is free. The optional Boost pack is the paid add-on.</li>
  </ol>
  <h3>Where the money goes</h3>
  <p>Each "Sponsor" button opens a hosted checkout link (Stripe Payment Link, ToyyibPay or Billplz) that belongs to the shelter or rescuer, tagged with the pet's ID.
    The money goes straight to them. A free scheduled job (e.g. a GitHub Action) reads the day's payments from the provider and updates the progress bars as a static JSON file.
    Corporate sponsors fund the matching pool. Boost packs pay into PetFinder.my's general rescue fund.</p>
  <h3>Model quality (cross-validated, grouped by rescuer)</h3>
  <table><thead><tr><th>Model</th><th>QWK</th><th>Log loss</th><th>AUC (31+ days)</th></tr></thead><tbody>${metrics}</tbody></table>
  <p>Does the "longest wait" ranking pick the right animals? In held-out data, the top 10% of listings by predicted risk waited 31+ days
    <strong>${pct(sp.top10pct_long_stay_rate)}</strong> of the time, versus ${pct(sp.base_rate_long_stay)} overall.</p>
  <details><summary>Calibration of P(31+ days)</summary>
    <table><thead><tr><th>Decile</th><th>n</th><th>Predicted</th><th>Observed</th></tr></thead><tbody>${cal}</tbody></table></details>
  <h3>Running cost</h3>
  <table><tbody>
    <tr><td>Hosting (static site on GitHub Pages)</td><td>$0 / month</td></tr>
    <tr><td>Model inference (runs in the visitor's browser)</td><td>$0 per 1,000 users</td></tr>
    <tr><td>Model download</td><td>about ${Math.round(JSON.stringify(j).length / 1024)} KB, once per visitor (cached)</td></tr>
    <tr><td>Payment fees</td><td>charged by the payment provider per donation, not by WaitList Fund</td></tr>
  </tbody></table>
  <h3>Assumptions you can change</h3>
  <form id="settings" class="row">
    <label>Daily care cost, dog (RM) <input type="number" name="dog" min="1" max="100" value="${s.dailyCost[1]}"></label>
    <label>Daily care cost, cat (RM) <input type="number" name="cat" min="1" max="100" value="${s.dailyCost[2]}"></label>
    <label>Days assumed for "100+ days" <input type="number" name="c4" min="100" max="365" value="${s.class4Days}"></label>
    <button class="primary">Save</button>
  </form>
  <p class="tiny muted">Default costs are placeholders for the demo. Each shelter enters its real costs.</p>
  <h3>Limitations</h3>
  <ul>
    <li>The training data comes from 2018–19 listings, and adoption patterns may have changed since then.</li>
    <li>Adoption speed is recorded in bands, so "expected days" is an approximation.</li>
    <li>Listing Doctor suggestions are associations, not proven effects.</li>
  </ul>`;
  $("#settings").onsubmit = (e) => {
    e.preventDefault();
    const f = new FormData(e.target);
    s.dailyCost = { 1: +f.get("dog"), 2: +f.get("cat") };
    s.class4Days = +f.get("c4");
    save(); rescore(); toast("Saved. Goals recalculated.");
  };
}

function rescore() { pets.forEach((p) => (p._a = assess(p, p.rescuer_listings))); renderPool(); renderGrid(); }

// ---------- wiring ----------
function fillSelects() {
  const breeds = model.j.breeds.slice().sort((a, b) => a.name.localeCompare(b.name));
  const opt = (v, t, sel) => `<option value="${esc(v)}"${sel ? " selected" : ""}>${esc(t)}</option>`;
  const typeSel = $('#doctor-form [name="Type"]');
  const fillBreeds = () => {
    const t = +typeSel.value;
    $("#breed-select").innerHTML = breeds.filter((b) => !b.Type || +b.Type === t)
      .map((b) => opt(b.id, b.name, (t === 1 && b.id === 307) || (t === 2 && b.id === 266))).join("");
  };
  typeSel.onchange = fillBreeds; fillBreeds();
  $("#color-select").innerHTML = model.j.colors.map((c) => opt(c.id, c.name)).join("");
  $("#state-select").innerHTML = model.j.states.map((s) => opt(s.id, s.name, s.id === 41326)).join("");
}

function showTab(name) {
  document.querySelectorAll('[role="tab"]').forEach((x) => x.setAttribute("aria-selected", x.dataset.tab === name));
  document.querySelectorAll(".tab").forEach((t) => (t.hidden = t.id !== "tab-" + name));
}

// Deep links (#donate, #doctor, #how, #doctor-demo, #donate-open) let the demo video and judges
// jump straight to a view.
function route() {
  const h = location.hash.slice(1);
  if (h === "doctor" || h === "how" || h === "donate") showTab(h);
  if (h === "doctor-demo") {
    showTab("doctor");
    const f = $("#doctor-form");
    Object.entries({ Type: 1, Name: "Bobo", Age: 30, Gender: 1, MaturitySize: 2, FurLength: 1, Vaccinated: 2,
      Dewormed: 2, Sterilized: 2, Health: 1, Fee: 150, PhotoAmt: 1, VideoAmt: 0, rescuer_listings: 1,
      Description: "Bobo is a calm adult dog. Good with kids." }).forEach(([k, v]) => { if (f[k]) f[k].value = v; });
    f.requestSubmit();
  }
  if (h === "donate-open") { showTab("donate"); const p = pets.slice().sort((a, b) => b._a.pLongStay - a._a.pLongStay)[0]; if (p) openDonate(p); }
}

function wire() {
  document.querySelectorAll('[role="tab"]').forEach((b) => b.addEventListener("click", () => showTab(b.dataset.tab)));
  window.addEventListener("hashchange", route);
  $("#filter-type").onchange = renderGrid;
  $("#sort").onchange = renderGrid;
  $("#grid").addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-act]");
    if (!btn) return;
    const p = pets.find((x) => x.PetID === btn.closest(".pet").dataset.id);
    if (btn.dataset.act === "donate") openDonate(p); else shareCard(p);
  });
  $("#dd-amounts").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-amt]");
    if (b) $("#dd-custom").value = b.dataset.amt;
  });
  $("#dd-cancel").onclick = () => $("#donate-dialog").close();
  $("#donate-form").addEventListener("submit", (e) => {
    const hp = e.target.querySelector(".hp").value;
    simulatePay(+$("#dd-custom").value, hp);
  });
  $("#doctor-form").addEventListener("submit", renderDoctor);
}

(async function main() {
  try {
    model = await loadModel("data/model.json");
    pets = await (await fetch("data/pets.json")).json();
  } catch (err) {
    $("main").innerHTML = `<p class="card">Could not load the model: ${esc(err.message)}</p>`;
    return;
  }
  model.j.breeds.forEach((b) => breedName.set(+b.id, b.name));
  model.j.states.forEach((s) => stateName.set(+s.id, s.name));
  fillSelects(); wire(); rescore(); renderHow(); route();
})();
