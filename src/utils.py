import os
import csv
import time
import yaml
import random
import pathlib
import datetime
import torch
import numpy as np


def set_seed(seed):
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def merge_dict(a, b):
    out = dict(a)
    for k, v in b.items():
        out[k] = v
    return out


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.sum = 0.0
        self.cnt = 0

    def update(self, val, n=1):
        self.sum += float(val) * int(n)
        self.cnt += int(n)

    @property
    def avg(self):
        if self.cnt == 0:
            return 0.0
        return self.sum / self.cnt


def accuracy_top1(logits, targets):
    preds = logits.argmax(dim=1)
    correct = (preds == targets).sum().item()
    total = targets.numel()
    return correct / total


def make_run_dir(root, model_name):
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = pathlib.Path(root) / str(model_name) / ts
    path.mkdir(parents=True, exist_ok=True)
    return str(path)


def save_yaml(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(obj, f, sort_keys=False)


def save_checkpoint(path, model, optimizer, scheduler, epoch, best_acc):
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "epoch": epoch,
        "best_acc": best_acc,
    }
    torch.save(state, path)


def write_csv_row(csv_path, header, row_dict):
    exists = os.path.exists(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        if not exists:
            writer.writeheader()
        writer.writerow(row_dict)
