"""Character-level neural baselines (CNN and transformer), shared by rev_A.py and rev_E.py."""
import math
import numpy as np

# ---------------- character transformer (trained from scratch) and CNN ----------------
def enc_batch(urls, maxlen):
    import torch
    a = np.zeros((len(urls), maxlen), dtype=np.int64)
    for i, u in enumerate(urls):
        c = [min(ord(ch), 127) if ord(ch) < 128 else 1 for ch in u[:maxlen]]
        a[i, :len(c)] = c
    return torch.tensor(a)

def train_char(kind, tr_urls, ytr, va_urls, yva, te_list, seed, epochs, maxlen, patience=None):
    """patience: stop after this many epochs without a lower validation loss (None: run all epochs)."""
    import torch, torch.nn as nn
    torch.manual_seed(seed); torch.set_num_threads(2)
    Xt, Xv = enc_batch(tr_urls, maxlen), enc_batch(va_urls, maxlen); yt = torch.tensor(ytr, dtype=torch.float32); yv = torch.tensor(yva, dtype=torch.float32)
    if kind == "cnn":
        class Net(nn.Module):
            def __init__(s):
                super().__init__(); s.e = nn.Embedding(128, 32, padding_idx=0)
                s.c = nn.ModuleList([nn.Conv1d(32, 64, k) for k in (3, 5, 7)]); s.d = nn.Dropout(0.3); s.o = nn.Linear(192, 1)
            def forward(s, x):
                h = s.e(x).transpose(1, 2); h = torch.cat([torch.relu(c(h)).max(2).values for c in s.c], 1); return s.o(s.d(h)).squeeze(1)
        lr = 2e-3
    else:
        class Net(nn.Module):
            def __init__(s, d=64):
                super().__init__(); s.e = nn.Embedding(128, d, padding_idx=0); s.pos = nn.Parameter(torch.zeros(1, maxlen, d))
                layer = nn.TransformerEncoderLayer(d, 4, 128, dropout=0.1, batch_first=True)
                s.enc = nn.TransformerEncoder(layer, 2); s.d = nn.Dropout(0.1); s.o = nn.Linear(d, 1)
            def forward(s, x):
                m = x == 0; h = s.enc(s.e(x) + s.pos, src_key_padding_mask=m)
                h = h.masked_fill(m.unsqueeze(-1), 0).sum(1) / (~m).sum(1, keepdim=True).clamp(min=1)
                return s.o(s.d(h)).squeeze(1)
        lr = 1e-3
    net = Net(); opt = torch.optim.Adam(net.parameters(), lr); lossf = nn.BCEWithLogitsLoss(); best, best_state, best_ep = 1e9, None, 0; curve = []
    for ep in range(epochs):
        net.train(); perm = torch.randperm(len(Xt)); tl = 0.0
        for i in range(0, len(Xt), 128):
            b = perm[i:i + 128]; opt.zero_grad(); l = lossf(net(Xt[b]), yt[b]); l.backward(); opt.step(); tl += l.item() * len(b)
        net.eval()
        with torch.no_grad():
            vl = float(np.mean([lossf(net(Xv[i:i + 512]), yv[i:i + 512]).item() * len(Xv[i:i + 512]) for i in range(0, len(Xv), 512)]) * math.ceil(len(Xv) / 512) / len(Xv))
        curve.append({"epoch": ep + 1, "train_loss": tl / len(Xt), "val_loss": vl})
        if vl < best:
            best, best_state, best_ep = vl, {k: v.clone() for k, v in net.state_dict().items()}, ep
        elif patience is not None and ep - best_ep >= patience:
            break
    net.load_state_dict(best_state); net.eval(); outs = []
    with torch.no_grad():
        for urls in te_list:
            Z = enc_batch(urls, maxlen); outs.append(np.concatenate([torch.sigmoid(net(Z[i:i + 512])).numpy() for i in range(0, len(Z), 512)]) if len(urls) else np.array([]))
    return outs, curve

