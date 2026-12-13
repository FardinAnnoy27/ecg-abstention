"""Train ECGResNet on TRAIN_RECORDS with the same protocol as the CNN (train.py).

Differences from ECGAbstainNet are architectural only: model class, checkpoint
directory, and prediction directory. Seeds, splits, normalization, loss,
optimizer, batch size, and epochs are imported from ecgabs.config.
Writes models_resnet/seed{s}.pt and preds_resnet/{val,ds2,incart}_seed{s}.npz.
"""
import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ecgabs.config import TRAIN_RECORDS, VAL_RECORDS, SEEDS, EPOCHS, BATCH, LR, N_CLASSES
from ecgabs.train import fit_rr_stats, class_weights, load, predict_logits
from ecgabs.models_resnet import ECGResNet, assert_parameter_match

PROC = Path("data/processed")
MODELS = Path("models_resnet")
PREDS = Path("preds_resnet")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(8)


def train_seed(seed):
    t0 = time.time()
    set_seed(seed)
    d1 = load("mitdb_ds1")
    is_train = np.isin(d1["rec"], TRAIN_RECORDS)
    is_val = np.isin(d1["rec"], VAL_RECORDS)
    assert not (is_train & is_val).any(), "leakage: TRAIN and VAL overlap"

    X = torch.from_numpy(d1["beats"][is_train])
    rr_raw = d1["rr"][is_train]
    y_np = d1["y"][is_train]
    mu, sd = fit_rr_stats(rr_raw)
    R = torch.from_numpy(((rr_raw - mu) / sd).astype(np.float32))
    y = torch.from_numpy(y_np)

    model = ECGResNet()
    n_params = assert_parameter_match(model)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(y_np))
    gen = torch.Generator().manual_seed(seed)
    n = len(y)
    for _ in range(EPOCHS):
        model.train()
        perm = torch.randperm(n, generator=gen)
        for k in range(0, n, BATCH):
            idx = perm[k:k + BATCH]
            opt.zero_grad()
            loss = loss_fn(model(X[idx], R[idx]), y[idx])
            loss.backward()
            opt.step()

    MODELS.mkdir(exist_ok=True)
    torch.save({"state": model.state_dict(), "rr_mu": mu, "rr_sd": sd,
                "seed": seed, "epochs": EPOCHS, "train_records": TRAIN_RECORDS,
                "arch": "ECGResNet", "n_params": n_params},
               MODELS / f"seed{seed}.pt")
    print(f"seed {seed}: params={n_params} n_train={n} "
          f"class_counts={np.bincount(y_np, minlength=N_CLASSES).tolist()} "
          f"time={time.time() - t0:.1f}s")
    return model, mu, sd, d1, is_val


def save_preds(seed, model, mu, sd, d1, is_val):
    PREDS.mkdir(exist_ok=True)
    d2 = load("mitdb_ds2")
    di = load("incart")
    splits = {
        "val": (d1["beats"][is_val], d1["rr"][is_val], d1["y"][is_val],
                d1["rec"][is_val], d1["pat"][is_val]),
        "ds2": (d2["beats"], d2["rr"], d2["y"], d2["rec"], d2["pat"]),
        "incart": (di["beats"], di["rr"], di["y"], di["rec"], di["pat"]),
    }
    for name, (b, r, y, rec, pat) in splits.items():
        lg = predict_logits(model, b, r, mu, sd)
        np.savez(PREDS / f"{name}_seed{seed}.npz", logits=lg, y=y, rec=rec, pat=pat)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="*", default=SEEDS)
    args = p.parse_args()
    for s in args.seeds:
        model, mu, sd, d1, is_val = train_seed(s)
        save_preds(s, model, mu, sd, d1, is_val)


if __name__ == "__main__":
    main()