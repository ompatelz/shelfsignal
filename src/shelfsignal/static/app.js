"use strict";
const $ = (id) => document.getElementById(id);
const labels = { urgent: "Urgent", reorder: "Reorder", ok: "Covered" };
let items = [];
let currency = "";

const fmt = (n, digits = 0) =>
  n.toLocaleString("en-GB", { maximumFractionDigits: digits, minimumFractionDigits: digits });

function cell(row, text, className, hint) {
  const td = row.insertCell();
  td.textContent = text;
  if (className) td.className = className;
  if (hint) {
    const small = document.createElement("small");
    small.textContent = hint;
    td.append(small);
  }
  return td;
}

function render() {
  const status = $("filter").value;
  const query = $("search").value.trim().toLowerCase();
  const shown = items.filter(
    (i) =>
      (!status || i.status === status) &&
      (!query || `${i.sku} ${i.description}`.toLowerCase().includes(query)),
  );
  $("rows").replaceChildren();
  for (const i of shown) {
    const row = $("rows").insertRow();
    row.className = i.status;
    const badge = document.createElement("span");
    badge.className = `badge ${i.status}`;
    badge.textContent = labels[i.status];
    row.insertCell().append(badge);
    cell(row, i.description || i.sku, "", i.description ? i.sku : "");
    cell(row, fmt(i.on_hand), "n", i.stock_assumed ? "assumed" : "");
    cell(
      row,
      i.days_left === null ? "8+ weeks" : `${i.days_left} days`,
      "n",
      i.days_left_early === null ? "" : `could be ${i.days_left_early}`,
    );
    cell(row, fmt(i.demand_p50), "n", `${fmt(i.demand_p10)} to ${fmt(i.demand_p90)} in ${i.window_weeks} wk`);
    cell(row, fmt(i.order_qty), "n");
    cell(row, currency + fmt(i.revenue_at_risk), "n");
  }
  $("count").textContent = `${shown.length} of ${items.length} products shown.`;
}

function show(data, source) {
  items = data.items;
  $("t-urgent").textContent = fmt(data.urgent);
  $("t-reorder").textContent = fmt(data.reorder);
  $("t-risk").textContent = currency + fmt(data.revenue_at_risk);
  let note = `${source}. Forecast from sales up to ${data.as_of}.`;
  if (data.assumed_stock_count) {
    note += ` Stock levels for ${data.assumed_stock_count} of ${data.products} products are ASSUMED (made up), so their run-out dates are illustrative. Upload a stock file to use real levels.`;
  }
  if (data.skipped_products) {
    note += ` ${data.skipped_products} products skipped (under 8 weeks of history or no recent sales).`;
  }
  $("notice").textContent = note;
  render();
}

async function request(url, options) {
  const response = await fetch(url, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = typeof body.detail === "string" ? body.detail : "please check the inputs";
    throw new Error(detail);
  }
  return body;
}

async function loadModel() {
  const { champion, drift } = await request("/api/model");
  const h = champion.holdout;
  const pct = (x) => `${(x * 100).toFixed(1)}%`;
  let text =
    `Model ${champion.version}, trained on sales up to ${champion.train_end}. ` +
    `On the 12 weeks after that: weighted absolute error ${pct(h.model.wape)} ` +
    `(moving average ${pct(h.moving_avg.wape)}, last week repeated ${pct(h.naive.wape)}). ` +
    `The low-to-high range was meant to contain actual demand 80% of the time and did ${pct(h.model.coverage_10_90)} of the time.`;
  if (drift) {
    text += drift.drift ? ` Drift warning: ${drift.reasons.join("; ")}.` : " Latest drift check: no drift flagged.";
  }
  $("model").textContent = text;
}

$("filter").addEventListener("change", render);
$("search").addEventListener("input", render);
$("upload").addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = event.target.querySelector("button");
  button.disabled = true;
  $("notice").textContent = "Forecasting…";
  try {
    const data = await request("/api/forecast", { method: "POST", body: new FormData(event.target) });
    currency = "";
    show(data, "Your uploaded file");
  } catch (error) {
    $("notice").textContent = `Upload failed: ${error.message} The list below is unchanged.`;
  } finally {
    button.disabled = false;
  }
});

request("/api/demo")
  .then((data) => {
    currency = "£";
    show(data, "Demo: a real UK online retailer (2009 to 2011)");
  })
  .catch((error) => ($("notice").textContent = `Could not load the demo: ${error.message}`));
loadModel().catch((error) => ($("model").textContent = error.message));
