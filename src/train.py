"""Training loop, evaluation, gradient diagnostics, saving / loading models."""
import copy
import json
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import CLASS_GLYPHS, CLASS_ROMAN, MODEL_DIR, set_seed
from .data import DataBundle, Preprocessor, Split, augment_batch
from .models import build_model, count_params


def _batches(n, batch_size, shuffle, device):
    idx = torch.randperm(n, device=device) if shuffle else torch.arange(n, device=device)
    for i in range(0, n, batch_size):
        yield idx[i:i + batch_size]


def _inputs(split: Split, idx, pre: Preprocessor):
    return pre(split.X[idx]).unsqueeze(1)  # (B, 1, 32, 32)


@torch.no_grad()
def evaluate(model, split: Split, pre: Preprocessor, batch_size=1024):
    """Return (mean cross-entropy loss, accuracy)."""
    model.eval()
    total_loss, correct = 0.0, 0
    for idx in _batches(len(split), batch_size, False, split.y.device):
        logits = model(_inputs(split, idx, pre))
        y = split.y[idx]
        total_loss += F.cross_entropy(logits, y, reduction="sum").item()
        correct += (logits.argmax(1) == y).sum().item()
    n = len(split)
    return total_loss / n, correct / n


@torch.no_grad()
def predict_proba(model, split: Split, pre: Preprocessor, batch_size=1024):
    """Softmax probabilities, numpy array (N, 46)."""
    model.eval()
    out = []
    for idx in _batches(len(split), batch_size, False, split.y.device):
        out.append(F.softmax(model(_inputs(split, idx, pre)), 1).cpu())
    return torch.cat(out).numpy()


def make_optimizer(model, name, lr, momentum, weight_decay):
    params = model.parameters()
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, weight_decay=weight_decay)
    if name == "momentum":
        return torch.optim.SGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay)
    if name == "adam":
        # weight_decay here = L2 penalty (lambda/2)||w||^2 added to the loss, as in Bishop Eq. 4.23
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    raise ValueError(name)


def train_model(model: nn.Module, data: DataBundle, *, epochs=15, optimizer="adam", lr=1e-3,
                momentum=0.9, weight_decay=0.0, augment=False, batch_size=128,
                scheduler="cosine", patience=None, seed=42, label="", verbose=True):
    """Train with mini-batch SGD-type optimisers; keep the weights of the best
    validation epoch (early stopping, Prince Ch 9). Returns a history dict."""
    set_seed(seed)
    device = data.train.y.device
    model.to(device)
    opt = make_optimizer(model, optimizer, lr, momentum, weight_decay)
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
             if scheduler == "cosine" else None)

    hist = {k: [] for k in ("train_loss", "train_acc", "val_loss", "val_acc", "epoch_time")}
    best_state, best_acc, best_epoch, bad = None, -1.0, 0, 0
    for ep in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        run_loss, run_correct, seen = 0.0, 0, 0
        for idx in _batches(len(data.train), batch_size, True, device):
            x = _inputs(data.train, idx, data.pre)
            if augment:
                x = augment_batch(x)
            y = data.train.y[idx]
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            if not torch.isfinite(loss):
                print(f"  [{label}] loss became NaN/inf at epoch {ep} - stopping (diverged).")
                hist["diverged"] = True
                break
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            run_loss += loss.item() * len(y)
            run_correct += (logits.argmax(1) == y).sum().item()
            seen += len(y)
        if hist.get("diverged"):
            break
        if sched:
            sched.step()
        if device.type == "mps":
            torch.mps.synchronize()
        hist["epoch_time"].append(time.time() - t0)
        # training metrics measured during the epoch (with augmentation/dropout on)
        hist["train_loss"].append(run_loss / seen)
        hist["train_acc"].append(run_correct / seen)
        vl, va = evaluate(model, data.val, data.pre)
        hist["val_loss"].append(vl)
        hist["val_acc"].append(va)
        if verbose:
            print(f"  [{label}] epoch {ep:2d}/{epochs}  train loss {run_loss/seen:.3f} "
                  f"acc {run_correct/seen:.3f} | val loss {vl:.3f} acc {va:.3f} "
                  f"| {hist['epoch_time'][-1]:.1f}s")
        if va > best_acc:
            best_acc, best_epoch, bad = va, ep, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if patience and bad >= patience:
                if verbose:
                    print(f"  [{label}] early stop: no val improvement for {patience} epochs")
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    hist.update(best_val_acc=best_acc, best_epoch=best_epoch, label=label,
                params=count_params(model), total_time=float(sum(hist["epoch_time"])))
    # clean (no augmentation / dropout) train accuracy of the selected weights
    _, hist["final_train_acc"] = evaluate(model, data.train, data.pre)
    return hist


def grad_norms_at_init(model, data: DataBundle, batch_size=256):
    """Gradient norm of each weight layer for one batch (Prince Ch 7: vanishing/exploding)."""
    device = data.train.y.device
    model.to(device).train()
    idx = torch.arange(min(batch_size, len(data.train)), device=device)
    loss = F.cross_entropy(model(_inputs(data.train, idx, data.pre)), data.train.y[idx])
    model.zero_grad()
    loss.backward()
    return [p.grad.norm().item() for n, p in model.named_parameters()
            if p.grad is not None and p.dim() > 1]


@torch.no_grad()
def time_inference(model, device, n_runs=50):
    """Median milliseconds to classify ONE image."""
    model.eval().to(device)
    x = torch.randn(1, 1, 32, 32, device=device)
    for _ in range(5):
        model(x)
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        model(x)
        if device.type == "mps":
            torch.mps.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))


# =====================================================================
# Save / load for the web UI
# =====================================================================
def save_for_web(model, arch: str, arch_kwargs: dict, pre: Preprocessor,
                 dark_background: bool, metrics: dict, name="best_model"):
    torch.save(model.state_dict(), MODEL_DIR / f"{name}.pt")
    meta = dict(arch=arch, arch_kwargs=arch_kwargs, pre_mode=pre.mode, mean=pre.mean,
                std=pre.std, dark_background=dark_background, image_size=32,
                class_glyphs=CLASS_GLYPHS, class_roman=CLASS_ROMAN, metrics=metrics)
    with open(MODEL_DIR / f"{name}.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"Saved {MODEL_DIR / (name + '.pt')} and its metadata .json")


def load_for_web(name="best_model", device="cpu"):
    with open(MODEL_DIR / f"{name}.json", encoding="utf-8") as f:
        meta = json.load(f)
    model = build_model(meta["arch"], **meta["arch_kwargs"])
    model.load_state_dict(torch.load(MODEL_DIR / f"{name}.pt", map_location=device))
    model.eval()
    pre = Preprocessor(mode=meta["pre_mode"], mean=meta["mean"], std=meta["std"])
    return model, pre, meta
