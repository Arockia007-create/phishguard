let API = "http://127.0.0.1:8000";
const ready = chrome.storage.sync.get({server: API}).then(s => { API = s.server.replace(/\/+$/, ""); });
const esc = s => String(s == null ? "" : s).replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const app = document.getElementById("app");
function render(r, tab) {
  const reasons = (r.reasons || []).slice(0, 4).map(x => "<li>" + esc(x.text) + "</li>").join("");
  const good = (r.good_signs || []).slice(0, 2).map(x => "<li>" + esc(x) + "</li>").join("");
  app.innerHTML = '<div class="top ' + r.level + '"><span class="score">' + r.risk_score + '<small>/100</small></span><h1>' + esc(r.headline) + '</h1><div class="h">' + esc(r.host) + ' - ' + esc(r.classification) + '</div></div>' +
    '<div class="body">' + (r.flags && r.flags.length ? '<div class="s">' + r.flags.map(esc).join(" | ") + '</div>' : "") +
    (reasons ? "<b>Why</b><ul>" + reasons + "</ul>" : (good ? "<b>Reassuring signs</b><ul>" + good + "</ul>" : "")) +
    (r.did_you_mean ? '<div class="dym">Did you mean <b>' + esc(r.did_you_mean) + '</b>?</div>' : "") +
    '<div class="rec">' + esc(r.recommendation) + '</div>' +
    '<button id="full">' + (r.live_checked ? "Re-run live check" : "Run full live check") + '</button><a class="b" id="dash" href="#">Open dashboard</a></div>';
  document.getElementById("full").onclick = async () => {
    app.querySelector(".h").textContent = "Running live checks...";
    try { const res = await fetch(API + "/api/analyze/url", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({url: tab.url, live: true})}); const j = await res.json(); await chrome.storage.local.set({["tab" + tab.id]: j}); render(j, tab); } catch (e) { fail(); }
  };
  document.getElementById("dash").onclick = () => chrome.tabs.create({url: API + "/check"});
}
function fail() { app.innerHTML = '<div class="top none"><h1>PhishGuard is not running</h1><div class="h">Start it on your computer with: python phishguard.py</div></div>'; }
(async () => {
  await ready;
  const [tab] = await chrome.tabs.query({active: true, currentWindow: true});
  if (!tab || !/^https?:/.test(tab.url || "")) { app.innerHTML = '<div class="top none"><h1>Nothing to check</h1><div class="h">Open a normal website (http or https).</div></div>'; return; }
  const key = "tab" + tab.id;
  const st = await chrome.storage.local.get(key);
  if (st[key]) { render(st[key], tab); return; }
  try { const res = await fetch(API + "/api/analyze/url", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({url: tab.url, live: false})}); if (!res.ok) throw 0; render(await res.json(), tab); } catch (e) { fail(); }
})();
