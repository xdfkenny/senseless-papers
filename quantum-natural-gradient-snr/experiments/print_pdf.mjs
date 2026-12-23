// Robust PDF printing through the Chrome DevTools Protocol.
// Waits until MathJax has finished typesetting (window.__MJ_DONE__ === true)
// before calling Page.printToPDF, avoiding partially rendered equations.
import { spawn } from "node:child_process";
import { setTimeout as sleep } from "node:timers/promises";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const [url, outPdf] = process.argv.slice(2);
if (!url || !outPdf) {
  console.error("usage: node print_pdf.mjs <file-url> <out.pdf>");
  process.exit(1);
}
const chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const port = 9333 + Math.floor(Math.random() * 200);
const userDir = fs.mkdtempSync(path.join(os.tmpdir(), "qna-chrome-"));
const proc = spawn(chrome, [
  "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
  "--allow-file-access-from-files", `--remote-debugging-port=${port}`,
  `--user-data-dir=${userDir}`, "about:blank",
], { stdio: "ignore" });

async function getJson(pathname, method = "GET") {
  const res = await fetch(`http://127.0.0.1:${port}${pathname}`, { method });
  return res.json();
}

async function main() {
  // wait for devtools endpoint
  let version;
  for (let i = 0; i < 100; i++) {
    try { version = await getJson("/json/version"); break; } catch { await sleep(200); }
  }
  if (!version) throw new Error("Chrome DevTools endpoint did not start");
  const target = await getJson(`/json/new?${encodeURIComponent(url)}`, "PUT");
  const ws = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => { ws.onopen = resolve; ws.onerror = reject; });
  let id = 0;
  const pending = new Map();
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.id && pending.has(msg.id)) {
      const { resolve, reject } = pending.get(msg.id);
      pending.delete(msg.id);
      if (msg.error) reject(new Error(JSON.stringify(msg.error))); else resolve(msg.result);
    }
  };
  const send = (method, params = {}) => new Promise((resolve, reject) => {
    const mid = ++id;
    pending.set(mid, { resolve, reject });
    ws.send(JSON.stringify({ id: mid, method, params }));
  });
  await send("Page.enable");
  await send("Runtime.enable");
  await send("Page.navigate", { url });
  const t0 = Date.now();
  let done = false;
  while (Date.now() - t0 < 180000) {
    const r = await send("Runtime.evaluate", { expression: "window.__MJ_DONE__ === true", returnByValue: true });
    if (r.result && r.result.value === true) { done = true; break; }
    await sleep(250);
  }
  // small settle time for fonts/layout
  await sleep(800);
  if (!done) throw new Error("MathJax did not finish within 180 s");
  const pdf = await send("Page.printToPDF", {
    printBackground: true, preferCSSPageSize: true, displayHeaderFooter: false,
    marginTop: 0, marginBottom: 0, marginLeft: 0, marginRight: 0,
  });
  fs.writeFileSync(outPdf, Buffer.from(pdf.data, "base64"));
  ws.close();
  console.log("MathJax finished in", ((Date.now() - t0) / 1000).toFixed(1), "s; wrote", outPdf);
}

try {
  await main();
} catch (e) {
  console.error("print_pdf error:", e.message);
  process.exitCode = 1;
} finally {
  try { proc.kill("SIGKILL"); } catch {}
}
