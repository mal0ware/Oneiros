// Runs the page's own script in Node with a stand-in DOM and canvas, no browser.
// Checks that every element the script uses exists in index.html, that the
// controls work, that an episode runs to the end, and that nothing is drawn at
// a NaN or infinite coordinate. Run from the repo root:  node web/test_page.mjs
import { readFileSync, writeFileSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { pathToFileURL } from "node:url";

const here = (f) => new URL(f, import.meta.url);
const html = readFileSync(here("index.html"), "utf8");
let failed = 0;
const check = (name, ok, detail = "") => { console.log(`${ok ? "PASS" : "FAIL"}  ${name}${detail ? "  " + detail : ""}`); if (!ok) failed++; };

// ---- stand-in DOM built from the ids in the page ----
const ids = [...html.matchAll(/\bid="([^"]+)"/g)].map((m) => m[1]);
const values = { planner: "cem", noise: "0", world: "open", modelPick: "open" };
let drawCalls = 0, badCalls = 0;
function fakeContext() {
  return new Proxy({}, {
    get(t, k) {
      if (k in t) return t[k];
      return (...args) => {
        drawCalls++;
        if (args.some((a) => typeof a === "number" && !Number.isFinite(a))) badCalls++;
      };
    },
    set(t, k, v) { t[k] = v; return true; },
  });
}
const elements = Object.fromEntries(ids.map((id) => [id, {
  id, textContent: "", disabled: false, value: values[id] ?? "", style: {},
  width: 480, height: 480, getContext: () => fakeContext(),
}]));
const missing = new Set();
globalThis.document = { getElementById: (id) => elements[id] ?? (missing.add(id), { style: {} }) };
globalThis.fetch = async (url) => ({ json: async () => JSON.parse(readFileSync(here(url), "utf8")) });

// ---- the page's module script, with its import pointed at the real file ----
const src = html.match(/<script type="module">([\s\S]*?)<\/script>/)[1]
  .replace('"./oneiros.js"', JSON.stringify(here("oneiros.js").href));
const dir = mkdtempSync(join(tmpdir(), "oneiros-page-"));
const file = join(dir, "page.mjs");
writeFileSync(file, src);
const errors = [];
process.on("unhandledRejection", (e) => errors.push(e));
try {
  await import(pathToFileURL(file).href);
} finally {
  rmSync(dir, { recursive: true, force: true });
}
const el = (id) => elements[id];
const waitFor = async (cond, ms = 60000) => {
  const t0 = Date.now();
  while (!cond()) { if (Date.now() - t0 > ms) return false; await new Promise((r) => setTimeout(r, 20)); }
  return true;
};

check("model loads and buttons unlock", await waitFor(() => !el("run").disabled), el("status").textContent);
check("latent view reports its fit", /of the spread/.test(el("latInfo").textContent), el("latInfo").textContent);

// a full episode with the default settings
el("run").onclick();
const finished = await waitFor(() => !el("run").disabled, 120000);
check("an episode runs to the end", finished && /reached|not reached/.test(el("lSteps").textContent) && el("sEp").textContent === 1,
  `planner: ${el("lSteps").textContent}; random: ${el("rSteps").textContent}`);

// each control rebuilds the episode and resets the counters
el("planner").value = "random"; el("planner").onchange();
check("planner switch resets counters", el("sEp").textContent === 0 && /Planner changed/.test(el("status").textContent));
el("noise").value = "0.3"; el("noise").oninput(); el("noise").onchange();
check("model error slider shows the one-step error", /next step off by \d+% of a step/.test(el("noiseOut").textContent), el("noiseOut").textContent);
el("world").value = "wall"; el("world").onchange();
check("wall toggle shows the warning", el("wallNote").style.display === "inline" && /Wall on/.test(el("status").textContent));

el("modelPick").value = "walls"; el("modelPick").onchange();
check("model picker switches to the model trained with walls",
  /Model changed/.test(el("status").textContent) && /half of its training episodes/.test(el("wallNote").textContent));

// a few steps in the hardest setting: random shooting, noisy model, wall, walls model
el("run").onclick();
await waitFor(() => /step [3-9]|reached/.test(el("lSteps").textContent), 60000);
el("stop").onclick();
await waitFor(() => !el("run").disabled, 60000);
check("runs with every option on", /step|reached/.test(el("lSteps").textContent), el("lSteps").textContent);

el("next").onclick();
check("new start and goal", /New start/.test(el("status").textContent));

check("every element the script asks for exists", missing.size === 0, [...missing].join(", "));
check("no NaN or infinite drawing coordinates", drawCalls > 1000 && badCalls === 0, `${drawCalls} canvas calls, ${badCalls} bad`);
check("no uncaught errors", errors.length === 0, errors.map(String).join("; "));

console.log(failed ? `\n${failed} FAILED` : "\nall passed");
process.exit(failed ? 1 : 0);
