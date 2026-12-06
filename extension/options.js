const $ = id => document.getElementById(id), DEF = "http://127.0.0.1:8000";
chrome.storage.sync.get({server: DEF, auto: true}).then(s => { $("s").value = s.server; $("a").checked = s.auto; });
const say = (t, ok) => { $("msg").textContent = t; $("msg").style.color = ok ? "#1b7f5c" : "#9b1c31"; };
$("save").onclick = async () => {
  const server = $("s").value.trim().replace(/\/+$/, "");
  try {
    const u = new URL(server);
    if (!["127.0.0.1", "localhost"].includes(u.hostname)) { const ok = await chrome.permissions.request({origins: [u.origin + "/*"]}); if (!ok) return say("Permission was not granted.", false); }
    await chrome.storage.sync.set({server, auto: $("a").checked}); say("Saved.", true);
  } catch (e) { say("Please enter a valid address, for example " + DEF, false); }
};
$("test").onclick = async () => { try { const r = await fetch($("s").value.trim().replace(/\/+$/, "") + "/api/health"); const j = await r.json(); say(j.models_ready ? "Connected. Models ready." : "Connected, but models are not trained.", j.models_ready); } catch (e) { say("Cannot reach the server.", false); } };
