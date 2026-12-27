"use strict";
const $ = (id) => document.getElementById(id);
const labels = { urgent: "Urgent", reorder: "Reorder", ok: "Covered" };
const PAGE = matchMedia("(max-width: 640px)").matches ? 6 : 12;
const narrow = matchMedia("(max-width: 1000px)");
// the GitHub Pages copy (scripts/build_demo.py): recorded replies, no server
const STATIC = document.documentElement.hasAttribute("data-static");
let items = [];
let currency = "";
let asOf = "";
let selected = null;
let status = "";
let limit = PAGE;
let week = 8;

const fmt = (n, digits = 0) =>
  n.toLocaleString("en-GB", { maximumFractionDigits: digits, minimumFractionDigits: digits });
let priced = true;
const money = (n) => (priced ? currency + fmt(n) : "–");
const name = (item) => item.description || item.sku;
const runsOut = (item) => (item.days_left === null ? "8+ weeks" : `${item.days_left} days`);

function el(parent, tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  parent.append(node);
  return node;
}

function svg(parent, tag, attributes, text) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  if (text !== undefined) node.textContent = text;
  parent.append(node);
  return node;
}

// Cumulative demand band (P10 to P90), likely line and stock level, shared by rows and detail.
function plot(chart, item, x, y) {
  const rows = [[0, 0, 0], ...item.forecast];
  const points = (i) => rows.map((q, w) => `${x(w)},${y(q[i])}`);
  svg(chart, "polygon", { class: "band", points: [...points(2), ...points(0).reverse()].join(" ") });
  svg(chart, "polyline", { class: "mid", points: points(1).join(" "), pathLength: 1 });
  svg(chart, "line", { class: "stock", x1: x(0), x2: x(8), y1: y(item.on_hand), y2: y(item.on_hand) });
}

const ceiling = (item) => Math.max(item.forecast[7][2], item.on_hand, 1) * 1.08;

function spark(parent, item) {
  const chart = svg(parent, "svg", { class: "spark", viewBox: "0 0 160 44", "aria-hidden": "true", preserveAspectRatio: "none" });
  const top = ceiling(item);
  plot(chart, item, (w) => w * 20, (units) => 43 - (units / top) * 41);
}

function drawForecast() {
  const item = selected;
  const chart = $("d-forecast");
  chart.replaceChildren();
  // drawn at the width on screen, so text keeps its size on a phone
  const width = Math.round(chart.getBoundingClientRect().width) || 400;
  const height = 240;
  chart.setAttribute("viewBox", `0 0 ${width} ${height}`);
  const top = ceiling(item);
  const x = (w) => 46 + (w * (width - 56)) / 8;
  const y = (units) => height - 24 - (units / top) * (height - 38);
  for (const share of [0, 0.5, 1]) {
    svg(chart, "line", { class: "grid", x1: x(0), x2: x(8), y1: y(top * share), y2: y(top * share) });
    svg(chart, "text", { x: x(0) - 7, y: y(top * share) + 4, "text-anchor": "end" }, fmt(top * share));
  }
  for (let w = 0; w <= 8; w += 2) {
    svg(chart, "text", { x: x(w), y: height - 6, "text-anchor": w === 8 ? "end" : "middle" }, w ? `wk ${w}` : "now");
  }
  plot(chart, item, x, y);
  const lead = x(Math.min(item.lead_time_days / 7, 8));
  svg(chart, "line", { class: "lead", x1: lead, x2: lead, y1: y(top), y2: y(0) });
  if (item.days_left !== null) {
    svg(chart, "circle", { class: "out", cx: x(item.days_left / 7), cy: y(item.on_hand), r: 6 });
  }
  svg(chart, "line", { class: "cursor", x1: x(week), x2: x(week), y1: y(top), y2: y(0) });
  const [low, mid, high] = item.forecast[week - 1];
  for (const value of [low, mid, high]) svg(chart, "circle", { class: "at", cx: x(week), cy: y(value), r: 3.5 });
  $("d-read").textContent = `By week ${week}: likely ${fmt(mid)} units, range ${fmt(low)} to ${fmt(high)}.`;
  chart.setAttribute(
    "aria-label",
    `Cumulative demand in 8 weeks: likely ${fmt(item.forecast[7][1])}, low ${fmt(item.forecast[7][0])}, high ${fmt(item.forecast[7][2])}. Stock ${fmt(item.on_hand)}. Use left and right arrow keys to read each week.`,
  );
  // pointerdown too: a tap on a phone moves nothing
  chart.onpointerdown = chart.onpointermove = (event) => {
    const box = chart.getBoundingClientRect();
    pickWeek(((event.clientX - box.left - 46) / (box.width - 56)) * 8);
  };
}

function pickWeek(value) {
  const next = Math.min(8, Math.max(1, Math.round(value)));
  if (next !== week) {
    week = next;
    drawForecast();
  }
}

function drawHistory() {
  const chart = $("d-history");
  chart.replaceChildren();
  const item = selected;
  const history = item.history;
  if (!history) {
    // the static demo keeps each product's history in its own file
    request(`data/history/${item.id}.json`)
      .then((loaded) => {
        item.history = loaded;
        if (selected === item) drawHistory();
      })
      .catch(() => {
        if (selected === item) svg(chart, "text", { x: 0, y: 12 }, "Sales history could not be loaded.");
      });
    return;
  }
  const size = Math.round(chart.getBoundingClientRect().width) || 400;
  chart.setAttribute("viewBox", `0 0 ${size} 80`);
  const top = Math.max(...history, 1);
  const step = size / history.length;
  history.forEach((units, i) => {
    const height = Math.max((units / top) * 58, 1);
    svg(chart, "rect", { class: "hist", x: i * step + 1, y: 80 - height, width: step - 2, height, rx: 2 });
  });
  svg(chart, "text", { x: 0, y: 12 }, `peak week: ${fmt(top)} units`);
  chart.setAttribute("aria-label", `Weekly sales over the last ${history.length} weeks, peak ${fmt(top)}.`);
}

function select(item, reveal) {
  selected = item;
  week = item.window_weeks;
  $("d-status").className = `badge ${item.status}`;
  $("d-status").textContent = labels[item.status];
  $("d-name").textContent = name(item);
  $("d-sub").textContent = `SKU ${item.sku}, stock ${fmt(item.on_hand)}${item.stock_assumed ? " (ASSUMED, made up)" : ""}, lead time ${fmt(item.lead_time_days)} days`;
  $("d-text").textContent =
    (item.order_qty ? `Order ${fmt(item.order_qty)} to cover the high case. ` : "Current stock covers the high case. ") +
    `In ${item.window_weeks} weeks: likely ${fmt(item.demand_p50)} units, range ${fmt(item.demand_p10)} to ${fmt(item.demand_p90)}.`;
  drawForecast();
  drawHistory();
  for (const button of document.querySelectorAll("[data-sku]")) {
    button.setAttribute("aria-current", String(button.dataset.sku === item.sku));
  }
  if (reveal) {
    if (narrow.matches || reveal === "scroll") $("detail").scrollIntoView({ block: "nearest" });
    if (narrow.matches || reveal === "scroll") $("d-name").focus({ preventScroll: true });
  }
}

function pickButton(parent, item, className, reveal) {
  const button = el(parent, "button", className);
  button.type = "button";
  button.dataset.sku = item.sku;
  button.setAttribute("aria-current", String(item === selected));
  button.addEventListener("click", () => select(item, reveal));
  return button;
}

const byRisk = (a, b) => b.revenue_at_risk - a.revenue_at_risk;

// A cell starting with = + - @ tab or CR would run as a formula in a spreadsheet: mark it as text.
function csvCell(value) {
  let text = String(value ?? "");
  if (typeof value === "string" && /^[=+\-@\t\r\n]/.test(text)) text = `'${text}`;
  // ; and tab separate columns in some spreadsheet locales, which would start a new cell mid-value
  return /[",;\t\r\n]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text;
}

// The products in the list as a stock file to fill in: levels from an uploaded stock file are kept,
// made-up ones are left blank so that they can never be read back as real.
function stockSheet(list) {
  const rows = list.map((i) => [i.sku, i.description, i.stock_assumed ? "" : i.on_hand,
    i.stock_assumed ? "" : i.lead_time_days]);
  return [["sku", "description", "on_hand", "lead_time_days"], ...rows]
    .map((row) => row.map(csvCell).join(",")).join("\r\n") + "\r\n";
}

function save(filename, text) {
  const link = document.createElement("a");
  // the byte order mark makes Excel read it as UTF-8
  link.href = URL.createObjectURL(new Blob(["\ufeff" + text], { type: "text/csv" }));
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

function download() {
  const head = ["sku", "description", "status", "order_qty", "on_hand_used", "stock_source", "lead_time_days",
    "days_until_out_likely", "days_until_out_high_demand", "cover_weeks", "demand_low", "demand_likely",
    "demand_high", "unit_price", "revenue_at_risk"];
  const rows = items.map((i) => [i.sku, i.description, labels[i.status], i.order_qty, i.on_hand,
    i.stock_assumed ? "ASSUMED (made up)" : "your stock file", i.lead_time_days,
    i.days_left ?? "over 56", i.days_left_early ?? "over 56", i.window_weeks, i.demand_p10, i.demand_p50,
    i.demand_p90, priced ? i.price : "", priced ? i.revenue_at_risk : ""]);
  const text = [head, ...rows].map((row) => row.map(csvCell).join(",")).join("\r\n") + "\r\n";
  save(`reorder-list-${asOf}.csv`, text);
}

function drawTimeline() {
  const soon = items.filter((i) => i.days_left !== null);
  const shown = soon.slice().sort(byRisk).slice(0, 10).sort((a, b) => a.days_left - b.days_left);
  // the axis ends just after the last product shown (4 to 8 weeks), so the chart uses its width
  const weeks = Math.min(8, Math.max(4, Math.ceil((Math.max(0, ...shown.map((i) => i.days_left)) * 1.2) / 7)));
  const percent = (days) => `${Math.min(days / (weeks * 7), 1) * 100}%`;
  $("timeline-sub").textContent = soon.length
    ? `${fmt(soon.length)} of ${fmt(items.length)} products likely run out within 8 weeks. ${shown.length < soon.length ? `These ${shown.length} ${priced ? "have the most money at risk" : "are shown"}.` : ""}`
    : "No product is likely to run out within 8 weeks.";
  $("axis").replaceChildren();
  for (let w = 0; w <= weeks; w += 1) {
    const tick = el($("axis"), "span", w % 2 ? "odd" : "", w ? `wk ${w}` : "today");
    tick.style.left = percent(w * 7);
  }
  $("timeline").replaceChildren();
  shown.forEach((item, row) => {
    const li = el($("timeline"), "li");
    const button = pickButton(li, item, `lane ${item.status}`, "scroll");
    const atRisk = priced
      ? `${money(item.revenue_at_risk)} at risk${item.stock_assumed ? ", made-up stock" : ""}`
      : "no price";
    // starts with the visible text, so voice control can address it
    button.setAttribute("aria-label", `${name(item)}, ${atRisk}, ${runsOut(item)} until it runs out`);
    const label = el(button, "span", "lane-name", name(item));
    label.append(" "); // screen readers and axe would otherwise join the two
    el(label, "small", "", atRisk);
    button.append(" ");
    const track = el(button, "span", "track");
    el(track, "i", "zone").style.width = percent(item.lead_time_days);
    const early = item.days_left_early ?? item.days_left;
    const range = el(track, "i", "range");
    range.style.left = percent(early);
    range.style.width = `calc(${percent(item.days_left)} - ${percent(early)})`;
    const dot = el(track, "i", "dot");
    dot.style.left = percent(item.days_left);
    dot.style.animationDelay = `${row * 60}ms`;
    // near the right edge the label goes before the range bar, never on top of it
    const flip = item.days_left > weeks * 6;
    const days = el(track, "b", flip ? "left" : "", runsOut(item));
    days.style.left = percent(flip ? early : item.days_left);
  });
}

function drawHero() {
  const urgent = items.filter((i) => i.status === "urgent").sort(byRisk).slice(0, 4);
  $("hero-next").replaceChildren();
  for (const item of urgent) {
    const li = el($("hero-next"), "li");
    el(li, "span", "", name(item));
    el(li, "em", "", item.days_left === 0 ? "out now" : `${item.days_left} days left`);
    el(li, "b", "", `order ${fmt(item.order_qty)}`);
  }
  if (!urgent.length) el($("hero-next"), "li", "", "Nothing is likely to run out before a new order could arrive.");
}

// Money is a headline only when every stock level behind it came from the user's file.
function drawTicket(data) {
  const assumed = data.assumed_stock_count;
  let head = assumed === data.products ? "No stock levels yet: stock is made up" : "Some stock levels are still made up";
  let big = fmt(data.products);
  let note = "products forecast from your sales. Add your real stock to see what to reorder and the money at risk.";
  if (!assumed && data.priced) {
    head = "Estimated revenue at risk in your file";
    big = money(data.revenue_at_risk);
    note = `${currency ? "" : "In your file's price units. "}Expected unmet demand × price, over lead time + 1 week.`;
  } else if (!assumed) {
    head = "From your sales and stock files";
    big = fmt(data.urgent + data.reorder);
    note = "products to reorder. Your file gives no usable prices, so there is no money estimate.";
  }
  $("t-head").textContent = head;
  $("t-big").textContent = big;
  $("t-note").textContent = note;
  $("t-list").textContent = assumed ? "Urgent, as an example only (made-up stock):" : "Urgent in your file:";
}

function render() {
  const query = $("search").value.trim().toLowerCase();
  const matches = items.filter(
    (i) => (!status || i.status === status) && (!query || `${i.sku} ${i.description}`.toLowerCase().includes(query)),
  );
  $("rows").replaceChildren();
  for (const item of matches.slice(0, limit)) {
    const button = pickButton(el($("rows"), "li"), item, `row ${item.status}`, true);
    const product = el(button, "span", "product");
    el(product, "strong", "", name(item));
    const meta = el(product, "small");
    el(meta, "span", `badge ${item.status}`, labels[item.status]);
    el(meta, "span", "", `${item.description ? item.sku + ", " : ""}${fmt(item.on_hand)} on hand`);
    if (item.stock_assumed) el(meta, "span", "assumed", "assumed");
    spark(button, item);
    const out = el(button, "span", "num out-in");
    el(out, "i", "sr-only", "Runs out in ");
    el(out, "span", "", runsOut(item));
    if (item.days_left_early !== null) el(out, "small", "", `could be ${item.days_left_early}`);
    const order = el(button, "span", "num order");
    el(order, "i", "sr-only", "Order quantity ");
    el(order, "span", "", fmt(item.order_qty));
    const risk = el(button, "span", "num risk");
    el(risk, "i", "sr-only", "Revenue at risk ");
    el(risk, "span", "", money(item.revenue_at_risk));
    if (priced && item.stock_assumed) el(risk, "small", "", "made-up stock");
  }
  if (!matches.length) el($("rows"), "li", "empty", "No product matches. Clear the search or choose All.");
  $("count").textContent = `${Math.min(limit, matches.length)} of ${matches.length} products shown.`;
  $("more").hidden = matches.length <= limit;
}

function show(data, source, demo = false) {
  items = data.items;
  $("download").disabled = false;
  currency = data.currency || currency;
  priced = data.priced;
  asOf = data.as_of;
  // a new list starts unfiltered, so an old search cannot hide it
  limit = PAGE;
  status = "";
  $("search").value = "";
  for (const chip of document.querySelectorAll("[data-status]")) {
    chip.setAttribute("aria-pressed", String(chip.dataset.status === ""));
  }
  $("t-products").textContent = fmt(data.products);
  $("t-urgent").textContent = fmt(data.urgent);
  $("t-reorder").textContent = fmt(data.reorder);
  $("t-ok").textContent = fmt(data.products - data.urgent - data.reorder);
  if (!demo) drawTicket(data);
  let note = `${source}. Forecast from sales up to ${data.as_of}.`;
  if (data.assumed_stock_count) {
    note += ` Stock levels for ${data.assumed_stock_count} of ${data.products} products are ASSUMED (made up), so their run-out dates are illustrative. Upload a stock file to use real levels.`;
  }
  if (data.skipped_products) {
    note += ` ${data.skipped_products} products skipped (under 8 weeks of history or no recent sales).`;
  }
  if (data.notes.length) note += ` Check: ${data.notes.join("; ")}.`;
  $("notice").textContent = note;
  report(data, demo);
  selected = items[0];
  drawHero();
  drawTimeline();
  render();
  select(items[0]);
}

// what the import code made of an uploaded file: columns it read and rows it could not use
function report(data, demo) {
  $("report").hidden = demo;
  if (demo) return;
  const assumed = data.assumed_stock_count;
  $("r-stock").hidden = !assumed;
  $("r-stock-count").textContent = assumed === data.products ? "any of your products" : `${assumed} of your ${data.products} products`;
  const used = (columns) => Object.entries(columns).map(([field, header]) => `${field === "order" ? "order number" : field.replaceAll("_", " ")} from "${header}"`).join(", ");
  $("r-columns").textContent = `Sales file: ${used(data.columns)}.` +
    (Object.keys(data.stock_columns).length ? ` Stock file: ${used(data.stock_columns)}.` : "");
  const problems = [...data.notes];
  if (data.skipped_products) problems.push(`${data.skipped_products} products not forecast (under 8 weeks of history or no sale in the last 13 weeks)`);
  $("r-problems").replaceChildren();
  for (const problem of problems) el($("r-problems"), "li", "", problem);
  if (!problems.length) el($("r-problems"), "li", "", "No rows skipped or changed.");
}

// Static demo: the same Python import and model code, run by Pyodide in a worker. The worker is
// started from a blob so that it inherits this page's Content-Security-Policy.
let worker;
async function inBrowser(form, say) {
  const { sales, stock, lead_days } = form.elements;
  const read = async (input) => {
    const file = input.files[0];
    if (!file) return null;
    // refused here so that a huge file is never read into memory
    if (file.size > 20 * 1024 * 1024) throw new Error("File is larger than 20 MB.");
    return file.arrayBuffer();
  };
  const job = {
    sales: await read(sales),
    stock: await read(stock),
    leadDays: Number(lead_days.value),
    root: new URL(".", location.href).href,
  };
  if (!worker) {
    const script = `importScripts(${JSON.stringify(`${job.root}static/worker.js`)});`;
    worker = new Worker(URL.createObjectURL(new Blob([script], { type: "text/javascript" })));
  }
  return new Promise((resolve, reject) => {
    const fail = (message) => {
      worker.terminate(); // the next try starts again from a clean state
      worker = undefined;
      reject(new Error(message));
    };
    worker.onerror = () => fail("could not start Python in this browser.");
    worker.onmessage = ({ data }) => {
      if (data.progress) say(data.progress);
      else if (data.crash) fail(data.crash);
      else if (data.result.detail) reject(new Error(data.result.detail));
      else resolve(data.result);
    };
    worker.postMessage(job);
  });
}

async function request(url, options) {
  const response = await fetch(url, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = typeof body.detail === "string" ? body.detail : "please check the inputs";
    throw new Error(response.status >= 500 && response.status !== 503 ? "something went wrong on the server." : detail);
  }
  return body;
}

async function loadModel() {
  const { champion, drift } = await request(STATIC ? "data/model.json" : "api/model");
  const h = champion.holdout;
  const pct = (x) => `${(x * 100).toFixed(1)}%`;
  let text =
    `Model ${champion.version}, trained on sales up to ${champion.train_end}. ` +
    `On the 12 weeks after that: weighted absolute error ${pct(h.model.wape)} ` +
    // a model retrained by an older version has no exponential smoothing score
    (h.exp_smoothing ? `(exponential smoothing ${pct(h.exp_smoothing.wape)}). ` : `(moving average ${pct(h.moving_avg.wape)}). `) +
    `The low-to-high range was meant to contain actual demand 80% of the time and did ${pct(h.model.coverage_10_90)} of the time.`;
  if (drift) {
    text += drift.drift ? ` Drift warning: ${drift.reasons.join("; ")}.` : " Latest drift check: no drift flagged.";
  }
  $("model").textContent = text;
}

for (const chip of document.querySelectorAll("[data-status]")) {
  chip.addEventListener("click", () => {
    status = chip.dataset.status;
    limit = PAGE;
    for (const other of document.querySelectorAll("[data-status]")) {
      other.setAttribute("aria-pressed", String(other === chip));
    }
    render();
  });
}
$("search").addEventListener("input", () => {
  limit = PAGE;
  render();
});
$("download").addEventListener("click", download);
$("template").addEventListener("click", () => save("my-stock.csv", stockSheet(items)));
$("more").addEventListener("click", () => {
  const first = limit;
  limit += 24;
  render();
  // the button may now be hidden, which would drop keyboard focus to the top of the page
  $("rows").querySelectorAll("button")[first]?.focus();
});
$("d-forecast").addEventListener("keydown", (event) => {
  const step = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
  if (step && selected) {
    event.preventDefault();
    pickWeek(week + step);
  }
});
let resize;
addEventListener("resize", () => {
  clearTimeout(resize);
  resize = setTimeout(() => {
    if (selected) {
      drawForecast();
      drawHistory();
    }
  }, 150);
});

// drag and drop: the file inputs stay the source of truth, so keyboard and click work unchanged
for (const zone of document.querySelectorAll(".drop")) {
  const input = zone.querySelector("input");
  for (const type of ["dragenter", "dragover"]) {
    zone.addEventListener(type, (event) => {
      event.preventDefault();
      zone.classList.add("over");
    });
  }
  zone.addEventListener("dragleave", () => zone.classList.remove("over"));
  zone.addEventListener("drop", (event) => {
    event.preventDefault();
    zone.classList.remove("over");
    if (input.disabled || !event.dataTransfer.files.length) return;
    const one = new DataTransfer();
    one.items.add(event.dataTransfer.files[0]);
    input.files = one.files;
    input.dispatchEvent(new Event("change", { bubbles: true }));
  });
  input.addEventListener("change", () => zone.classList.toggle("filled", input.files.length > 0));
}
// a file dropped beside a zone must not replace the page
for (const type of ["dragover", "drop"]) addEventListener(type, (event) => event.preventDefault());

$("upload").addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = event.target.querySelector("button");
  const say = (text) => ($("upload-status").textContent = text);
  button.disabled = true;
  say("Forecasting…");
  try {
    const data = STATIC
      ? await inBrowser(event.target, say)
      : await request("api/forecast", { method: "POST", body: new FormData(event.target) });
    currency = "";
    show(data, "Your uploaded file");
    say("Done. Your list is shown above.");
    $("app").scrollIntoView();
    $("notice").tabIndex = -1;
    $("notice").focus({ preventScroll: true });
  } catch (error) {
    say(`Upload failed: ${error.message} The list is unchanged.`);
  } finally {
    button.disabled = false;
    // disabling the button while it had focus dropped focus to the page
    if (document.activeElement === document.body) button.focus({ preventScroll: true });
  }
});

request(STATIC ? "data/demo.json" : "api/demo")
  .then((data) => {
    currency = "£";
    show(data, "Demo: a real UK online retailer (2009 to 2011)", true);
  })
  .catch((error) => ($("notice").textContent = `Could not load the demo: ${error.message}`));
loadModel().catch((error) => ($("model").textContent = error.message));
