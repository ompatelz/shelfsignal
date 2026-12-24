"use strict";
// Runs the project's Python import and forecasting code in the browser (static demo only).
// Nothing here sends data anywhere: it only downloads code and the model.
const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v0.29.4/full/"; // also in scripts/build_demo.py
// Unpacked from its file, so that scikit-learn, an optional dependency of LightGBM, is not
// downloaded. Pyodide does not check packages installed this way, so the hash from its own
// pyodide-lock.json is checked here.
const LIGHTGBM = "lightgbm-4.6.0-py3-none-pyemscripten_2025_0_wasm32.whl";
const LIGHTGBM_HASH = "sha256-7P8eGSZ9BHP+GXgULBO94DFtqmKUiDHyTGRF6EB8aRA=";
let ready;

async function start(root) {
  const say = (progress) => postMessage({ progress });
  say("Downloading Python (first run only)…");
  importScripts(`${PYODIDE}pyodide.js`);
  const python = await loadPyodide({ indexURL: PYODIDE });
  say("Downloading NumPy, pandas and LightGBM…");
  await python.loadPackage(["numpy", "pandas", "scipy"]);
  const wheel = await fetch(PYODIDE + LIGHTGBM, { integrity: LIGHTGBM_HASH });
  if (!wheel.ok) throw new Error("could not download LightGBM.");
  // unpacked from memory: loadPackage would fetch it a second time, unchecked
  python.unpackArchive(await wheel.arrayBuffer(), "wheel");
  say("Downloading the trained model…");
  python.FS.mkdirTree("/app/shelfsignal");
  python.FS.mkdirTree("/app/model");
  const copy = async (from, to) => {
    const response = await fetch(root + from);
    if (!response.ok) throw new Error(`could not download ${from}.`);
    python.FS.writeFile(to, new Uint8Array(await response.arrayBuffer()));
  };
  await Promise.all([
    ...["__init__", "data", "model", "inventory", "service", "browser"].map((name) =>
      copy(`py/shelfsignal/${name}.py`, `/app/shelfsignal/${name}.py`),
    ),
    ...["meta.json", "q10.txt", "q50.txt", "q90.txt"].map((name) => copy(`model/${name}`, `/app/model/${name}`)),
  ]);
  python.runPython("import sys; sys.path.insert(0, '/app')");
  return python;
}

onmessage = async ({ data }) => {
  try {
    ready ??= start(data.root);
    const python = await ready;
    postMessage({ progress: "Reading your file and forecasting…" });
    python.globals.set("job_sales", new Uint8Array(data.sales));
    python.globals.set("job_stock", data.stock ? new Uint8Array(data.stock) : undefined);
    python.globals.set("job_lead", data.leadDays);
    const result = python.runPython(`
from shelfsignal import browser
browser.forecast(
    "/app/model", bytes(job_sales.to_py()),
    None if job_stock is None else bytes(job_stock.to_py()), float(job_lead))
`);
    postMessage({ result: JSON.parse(result) });
  } catch (error) {
    console.error(error);
    postMessage({ crash: "Python stopped in this browser (the download may have failed, or the file needs too much memory)." });
  }
};
