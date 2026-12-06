let API = "http://127.0.0.1:8000", AUTO = true;
const ready = chrome.storage.sync.get({server: API, auto: true}).then(s => { API = s.server.replace(/\/+$/, ""); AUTO = s.auto; });
chrome.storage.onChanged.addListener(c => { if (c.server) API = c.server.newValue.replace(/\/+$/, ""); if (c.auto) AUTO = c.auto.newValue; });
const BADGE = {low: ["OK", "#1b7f5c"], medium: ["MED", "#b7791f"], high: ["HIGH", "#c2410c"], critical: ["STOP", "#9b1c31"]};
const lastUrl = {};

async function analyze(url, live) {
  await ready;
  const r = await fetch(API + "/api/analyze/url", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({url, live})});
  if (!r.ok) throw new Error("HTTP " + r.status);
  return r.json();
}
function badge(tabId, res) {
  const [text, color] = res ? BADGE[res.level] : ["?", "#6b7280"];
  chrome.action.setBadgeText({tabId, text});
  chrome.action.setBadgeBackgroundColor({tabId, color});
}
function skip(url) {
  try {
    const u = new URL(url);
    if (!/^https?:$/.test(u.protocol)) return true;
    if (u.hostname === "localhost" || u.hostname === "127.0.0.1" || u.hostname.endsWith(".local")) return true;
    return false;
  } catch (e) { return true; }
}
async function check(tabId, url) {
  await ready;
  if (!AUTO) return;
  if (skip(url)) { chrome.action.setBadgeText({tabId, text: ""}); return; }
  if (lastUrl[tabId] === url) return;
  lastUrl[tabId] = url;
  const key = "tab" + tabId;
  try {
    const quick = await analyze(url, false);
    await chrome.storage.local.set({[key]: quick});
    badge(tabId, quick);
    const full = await analyze(url, true);
    if (lastUrl[tabId] === url) { await chrome.storage.local.set({[key]: full}); badge(tabId, full); }
  } catch (e) { badge(tabId, null); }
}
chrome.tabs.onUpdated.addListener((tabId, info, tab) => { if (info.status === "complete" && tab.url) check(tabId, tab.url); });
chrome.tabs.onActivated.addListener(async ({tabId}) => { const t = await chrome.tabs.get(tabId); if (t.url) check(tabId, t.url); });
chrome.tabs.onRemoved.addListener(tabId => { delete lastUrl[tabId]; chrome.storage.local.remove("tab" + tabId); });
