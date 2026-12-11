"""Data, model, SGD training and the black-box objective shared by GA and BO.

Objective f(B, act) = macro-F1 on the 20 % validation split of an MLP (784-128-10, hidden activation `act`)
trained with plain mini-batch SGD (batch size B) until convergence (early stopping on validation F1).
The test split is loaded only by `load_test()`, which is called only by the final-training scripts.
"""
import hashlib
import json
import os

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
CACHE = os.path.join(ROOT, "results", "cache")
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ACTS = ("relu", "sigmoid", "tanh")
B_MIN, B_MAX = 16, 1024
# fixed training settings (not tuned: only B and the activation are searched)
LR = 0.05
HIDDEN = 128
MAX_EPOCHS = 100
PATIENCE = 10         # epochs without a val-F1 improvement of at least MIN_DELTA -> converged
MIN_DELTA = 1e-3


def _load_pooled(split):
    """Return (X, y) with digits only. Accepts either the Canvas A4 files (train_X.npy ...) or the A3 per-client files."""
    fx, fy = os.path.join(DATA, f"{split}_X.npy"), os.path.join(DATA, f"{split}_y.npy")
    if os.path.exists(fx):
        X, y = np.load(fx), np.load(fy)
    else:
        d = np.load(os.path.join(DATA, f"{split}_data.npy"), allow_pickle=True)
        X = np.concatenate([np.asarray(c["images"]) for c in d])
        y = np.concatenate([np.asarray(c["labels"]) for c in d])
    X = X.reshape(len(X), -1).astype(np.float32)
    y = y.astype(np.int64)
    keep = y < 10                      # digits only (labels 0-9); no-op if the file already holds digits only
    X, y = X[keep], y[keep]
    if X.max() > 1.5:                  # edge case: 0-255 images -> scale to [0, 1]
        X = X / 255.0
    if X.mean() > 0.5:                 # edge case: LEAF/FEMNIST stores white background (1) and dark ink (0).
        X = 1.0 - X                    # with mean pixel 0.96 ReLU nets at B=16 die (val F1 0.02); invert to ink = 1
    return X, y


def load_train_val(seed=0):
    X, y = _load_pooled("train")
    Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
    return Xtr, ytr, Xva, yva


def load_test():
    return _load_pooled("test")


def make_model(act, hidden=HIDDEN, n_in=784, n_out=10):
    a = {"relu": nn.ReLU(), "sigmoid": nn.Sigmoid(), "tanh": nn.Tanh()}[act]
    return nn.Sequential(nn.Linear(n_in, hidden), a, nn.Linear(hidden, n_out))


def macro_f1(y, p):
    # zero_division=0: a class that is never predicted gets F1 = 0 instead of a warning/NaN
    return float(f1_score(y, p, average="macro", labels=np.arange(10), zero_division=0))


@torch.no_grad()
def predict(model, X, bs=4096):
    model.eval()
    out = [model(X[i:i + bs]).argmax(1) for i in range(0, len(X), bs)]
    return torch.cat(out).cpu().numpy()


def clamp_batch(B, n):
    """Edge cases: non-integer / out-of-range B. Round, clip to [16, 1024] and never exceed the training-set size."""
    B = int(round(float(B)))
    return max(1, min(max(B_MIN, min(B, B_MAX)), n))


def train(B, act, Xtr, ytr, Xva=None, yva=None, seed=0, lr=LR, max_epochs=MAX_EPOCHS, patience=PATIENCE,
          fixed_epochs=None, record_train_f1=False):
    """Mini-batch SGD. With a validation set: early stopping, returns best-val-F1 state.
    With fixed_epochs (final training on train+val): trains exactly that many epochs.
    Returns dict with history and the trained model."""
    torch.manual_seed(seed)
    g = torch.Generator(device="cpu").manual_seed(seed)
    Xt = torch.as_tensor(Xtr, device=DEV)
    yt = torch.as_tensor(ytr, device=DEV)
    Xv = torch.as_tensor(Xva, device=DEV) if Xva is not None else None
    n = len(Xt)
    B = clamp_batch(B, n)
    model = make_model(act).to(DEV)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    lossf = nn.CrossEntropyLoss()
    hist = {"val_f1": [], "train_f1": [], "loss": []}
    best, best_ep, best_state, since = -1.0, 0, None, 0
    epochs = fixed_epochs or max_epochs
    diverged = False
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, generator=g).to(DEV)
        tot = 0.0
        # keep the last partial batch (drop_last would silently discard up to B-1 samples per epoch when B is large)
        for i in range(0, n, B):
            idx = perm[i:i + B]
            loss = lossf(model(Xt[idx]), yt[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        hist["loss"].append(tot / n)
        if not np.isfinite(tot):          # edge case: divergence -> stop, fitness of a diverged net is its (poor) F1
            diverged = True
            break
        if record_train_f1:
            hist["train_f1"].append(macro_f1(ytr, predict(model, Xt)))
        if Xv is not None:
            f = macro_f1(yva, predict(model, Xv))
            hist["val_f1"].append(f)
            if f > best + MIN_DELTA:
                best, best_ep, since = f, ep, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            elif f > best:                  # tiny improvement: keep the better weights but do not reset patience
                best, best_ep = f, ep
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                since += 1
            else:
                since += 1
            if fixed_epochs is None and since >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return {"B": B, "act": act, "best_val_f1": max(best, 0.0), "best_epoch": best_ep, "epochs_run": len(hist["loss"]),
            "diverged": diverged, "hist": hist, "model": model}


_DATA = {}


def _data(seed):
    if seed not in _DATA:
        _DATA[seed] = load_train_val(seed)
    return _DATA[seed]


def objective(B, act, seed=0, split_seed=0, use_cache=True):
    """Black-box fitness: validation macro-F1 at convergence. Cached on disk by (B, act, seed, split_seed, settings),
    so GA duplicates / BO re-visits cost nothing and every reported number is reproducible."""
    Xtr, ytr, Xva, yva = _data(split_seed)
    B = clamp_batch(B, len(Xtr))
    key = json.dumps({"B": B, "act": act, "seed": seed, "split": split_seed, "lr": LR, "h": HIDDEN,
                      "me": MAX_EPOCHS, "p": PATIENCE}, sort_keys=True)
    path = os.path.join(CACHE, hashlib.md5(key.encode()).hexdigest() + ".json")
    if use_cache and os.path.exists(path):
        return json.load(open(path))
    r = train(B, act, Xtr, ytr, Xva, yva, seed=seed)
    out = {k: r[k] for k in ("B", "act", "best_val_f1", "best_epoch", "epochs_run", "diverged")}
    out["val_curve"] = r["hist"]["val_f1"]
    os.makedirs(CACHE, exist_ok=True)
    json.dump(out, open(path, "w"))
    return out


def final_fit(B, act, epochs, seed=0):
    """Train on train+val (100 % of the training file) for `epochs` epochs, record training F1, evaluate on test."""
    Xtr, ytr, Xva, yva = _data(0)
    X = np.concatenate([Xtr, Xva]); y = np.concatenate([ytr, yva])
    r = train(B, act, X, y, seed=seed, fixed_epochs=epochs, record_train_f1=True)
    Xte, yte = load_test()
    p = predict(r["model"], torch.as_tensor(Xte, device=DEV))
    return {"B": r["B"], "act": act, "epochs": epochs, "train_f1": r["hist"]["train_f1"], "loss": r["hist"]["loss"],
            "test_f1": macro_f1(yte, p), "test_acc": float((p == yte).mean()), "n_train": len(X), "n_test": len(yte)}
