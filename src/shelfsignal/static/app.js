"use strict";
const $ = (id) => document.getElementById(id);
const labels = { urgent: "Urgent", reorder: "Reorder", ok: "Covered" };
let items = [];
let currency = "";
let selected = null;

const fmt = (n, digits = 0) =>
  n.toLocaleString("en-GB", { maximumFractionDigits: digits, minimumFractionDigits: digits });

function cell(row, text, className, hint, hintClass) {
  const td = row.insertCell();
  td.textContent = text;
  if (className) td.className = className;
  if (hint) {
    const small = document.createElement("small");
    small.textContent = hint;
    if (hintClass) small.className = hintClass;
    td.append(small);
  }
  return td;
}

function svg(parent, tag, attributes, text) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  if (text !== undefined) node.textContent = text;
  parent.append(node);
  return node;
}

function drawForecast(item) {
  const chart = $("d-forecast");
  chart.replaceChildren();
  const top = Math.max(item.forecast[7][2], item.on_hand, 1) * 1.08;
  const x = (week) => 40 + week * 38;
  const y = (units) => 175 - (units / top) * 165;
  for (const share of [0, 0.5, 1]) {
    svg(chart, "line", { class: "grid", x1: 40, x2: 344, y1: y(top * share), y2: y(top * share) });
    svg(chart, "text", { x: 35, y: y(top * share) + 4, "text-anchor": "end" }, fmt(top * share));
  }
  for (let week = 0; week <= 8; week += 2) {
    svg(chart, "text", { x: x(week), y: 192, "text-anchor": "middle" }, week ? `wk ${week}` : "now");
  }
  const rows = [[0, 0, 0], ...item.forecast];
  const points = (i) => rows.map((q, week) => `${x(week)},${y(q[i])}`);
  svg(chart, "polygon", { class: "band", points: [...points(2), ...points(0).reverse()].join(" ") });
  svg(chart, "polyline", { class: "mid", points: points(1).join(" ") });
  svg(chart, "line", { class: "stock", x1: 40, x2: 344, y1: y(item.on_hand), y2: y(item.on_hand) });
  const lead = x(Math.min(item.lead_time_days / 7, 8));
  svg(chart, "line", { class: "lead", x1: lead, x2: lead, y1: 8, y2: 175 });
  chart.setAttribute(
    "aria-label",
    `Cumulative demand in 8 weeks: likely ${fmt(item.forecast[7][1])}, low ${fmt(item.forecast[7][0])}, high ${fmt(item.forecast[7][2])}. Stock ${fmt(item.on_hand)}.`,
  );
}

function drawHistory(item) {
  const chart = $("d-history");
  chart.replaceChildren();
  const top = Math.max(...item.history, 1);
  const width = 360 / item.history.length;
  item.history.forEach((units, i) => {
    const height = Math.max((units / top) * 56, 0.5);
    svg(chart, "rect", { class: "hist", x: i * width + 1, y: 68 - height, width: width - 2, height });
  });
  svg(chart, "text", { x: 0, y: 10 }, `peak ${fmt(top)} units`);
  chart.setAttribute("aria-label", `Weekly sales over the last ${item.history.length} weeks, peak ${fmt(top)}.`);
}

function select(item) {
  selected = item;
  $("d-name").textContent = item.description || item.sku;
  $("d-sub").textContent = `SKU ${item.sku} · stock ${fmt(item.on_hand)}${item.stock_assumed ? " (ASSUMED, made up)" : ""} · lead time ${fmt(item.lead_time_days)} days`;
  $("d-text").textContent =
    `In ${item.window_weeks} weeks: likely ${fmt(item.demand_p50)} units, range ${fmt(item.demand_p10)} to ${fmt(item.demand_p90)}. ` +
    (item.order_qty ? `Order ${fmt(item.order_qty)} to cover the high case.` : "Current stock covers the high case.");
  drawForecast(item);
  drawHistory(item);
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
    if (i === selected) row.className = "selected";
    row.addEventListener("click", () => {
      select(i);
      for (const other of $("rows").rows) other.classList.toggle("selected", other === row);
    });
    const badge = document.createElement("span");
    badge.className = `badge ${i.status}`;
    badge.textContent = labels[i.status];
    row.insertCell().append(badge);
    const name = document.createElement("button");
    name.type = "button";
    name.className = "product";
    name.textContent = i.description || i.sku;
    const product = cell(row, "", "", i.description ? i.sku : "");
    product.prepend(name);
    cell(row, fmt(i.on_hand), "n", i.stock_assumed ? "assumed" : "", "assumed");
    cell(
      row,
      i.days_left === null ? "8+ weeks" : `${i.days_left} days`,
      "n",
      i.days_left_early === null ? "" : `could be ${i.days_left_early}`,
    );
    cell(row, fmt(i.order_qty), "n");
    cell(row, currency + fmt(i.revenue_at_risk), "n");
  }
  $("count").textContent = `${shown.length} of ${items.length} products shown.`;
}

function show(data, source) {
  items = data.items;
  $("t-products").textContent = fmt(data.products);
  select(items[0]);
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
