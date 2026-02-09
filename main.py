#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import pickle
import random
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import StratifiedKFold

from training.dataset import MOSEIDataset, collate_fn, load_emotion_embeddings
from training.model import MultiModalModel
from training.trainer import run_epoch


MODAL_DIMS = {"text": 768, "audio": 74, "image": 713, "fmri": 360}

MODALITY_COMBINATIONS = [
    ("fmri", "text"),
    ("fmri", "audio"),
    ("fmri", "image"),
    ("fmri", "text", "audio"),
    ("fmri", "text", "image"),
    ("fmri", "audio", "image"),
    ("fmri", "text", "audio", "image"),
]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_pkl", type=str, required=True)
    p.add_argument("--seed", type=int, default=1130251)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--n_splits", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda", "auto"])
    return p.parse_args()


def resolve_device(device_str: str):
    if device_str == "cpu":
        return torch.device("cpu")
    if device_str == "cuda":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    args = parse_args()
    set_seed(args.seed)

    device = resolve_device(args.device)
    print("device:", device)

    with open(args.data_pkl, "rb") as f:
        raw = pickle.load(f)

    labels = [int(x["valence_label"]) for x in raw]
    print("items:", len(raw))
    print("label_dist:", dict(Counter(labels)))

    dataset = MOSEIDataset(raw)

    sentiment = torch.tensor(load_emotion_embeddings(args.data_pkl), dtype=torch.float32).to(device)

    n_splits = min(args.n_splits, len(raw))
    if n_splits < 2:
        raise ValueError("Need at least 2 samples for CV")

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=args.seed)

    for modalities in MODALITY_COMBINATIONS:
        name = "-".join(modalities)
        print("\n=== modalities:", name, "===")

        fold_best_accs = []
        for fold, (tr_idx, te_idx) in enumerate(skf.split(np.zeros(len(labels)), labels), start=1):
            train_loader = DataLoader(
                Subset(dataset, tr_idx),
                batch_size=args.batch_size,
                shuffle=True,
                collate_fn=collate_fn,
                pin_memory=(device.type == "cuda"),
            )
            test_loader = DataLoader(
                Subset(dataset, te_idx),
                batch_size=args.batch_size,
                shuffle=False,
                collate_fn=collate_fn,
                pin_memory=(device.type == "cuda"),
            )

            model = MultiModalModel(
                modal_dims={m: MODAL_DIMS[m] for m in modalities},
                sentiment_embed_dim=sentiment.shape[1],
                attention_dim=32,
                device=device,
            ).to(device)

            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
            criterion = nn.CrossEntropyLoss()

            best_acc = -1.0
            for ep in range(1, args.epochs + 1):
                tr_loss, tr_acc, tr_f1 = run_epoch(
                    model, train_loader, optimizer, criterion, device, modalities, sentiment, train=True
                )
                te_loss, te_acc, te_f1 = run_epoch(
                    model, test_loader, optimizer, criterion, device, modalities, sentiment, train=False
                )

                if te_acc > best_acc:
                    best_acc = te_acc

                print(
                    f"mod={name} | fold={fold}/{n_splits} | ep={ep}/{args.epochs} | "
                    f"tr_acc={tr_acc:.3f} tr_f1={tr_f1:.3f} | te_acc={te_acc:.3f} te_f1={te_f1:.3f}"
                )

            fold_best_accs.append(best_acc)
            print(f"mod={name} | fold={fold} best_acc={best_acc:.3f}")

        print(
            f"mod={name} | CV mean_acc={float(np.mean(fold_best_accs)):.3f} "
            f"std={float(np.std(fold_best_accs)):.3f}"
        )


if __name__ == "__main__":
    main()
