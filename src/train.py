import os
import math
import time
import torch
import torch.nn as nn
from tqdm import tqdm

from .data import build_loaders
from .utils import (
    set_seed,
    load_yaml,
    merge_dict,
    AverageMeter,
    accuracy_top1,
    make_run_dir,
    save_yaml,
    save_checkpoint,
    write_csv_row,
)
from .models import create_model


def build_optimizer(cfg, model):
    name = str(cfg.get("optimizer", "adamw")).lower()
    lr = float(cfg.get("lr", 4e-4))
    wd = float(cfg.get("weight_decay", 0.05))

    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    if name == "sgd":
        momentum = float(cfg.get("momentum", 0.9))
        return torch.optim.SGD(model.parameters(), lr=lr, weight_decay=wd, momentum=momentum)

    raise ValueError(f"Unknown optimizer: {name}")


def build_scheduler(cfg, optimizer, steps_per_epoch):
    name = str(cfg.get("scheduler", "cosine")).lower()
    epochs = int(cfg.get("epochs", 100))
    warmup_epochs = int(cfg.get("warmup_epochs", 0))
    total_steps = epochs * steps_per_epoch
    warmup_steps = warmup_epochs * steps_per_epoch

    if name == "none":
        return None

    if name != "cosine":
        raise ValueError(f"Unsupported scheduler: {name}")

    def lr_lambda(step):
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


@torch.no_grad()
def evaluate(model, loader, device, criterion):
    model.eval()
    loss_meter = AverageMeter()
    acc_meter = AverageMeter()

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, labels)
        acc = accuracy_top1(logits, labels)

        loss_meter.update(loss.item(), n=images.size(0))
        acc_meter.update(acc, n=images.size(0))

    return loss_meter.avg, acc_meter.avg


def train_one_epoch(model, loader, device, criterion, optimizer, scheduler, scaler, cfg, epoch):
    model.train()
    loss_meter = AverageMeter()
    acc_meter = AverageMeter()

    amp = bool(cfg.get("amp", True))
    grad_accum = int(cfg.get("grad_accum", 1))
    clip = float(cfg.get("clip_grad_norm", 0.0))
    log_every = int(cfg.get("log_every", 50))

    optimizer.zero_grad(set_to_none=True)
    pbar = tqdm(enumerate(loader), total=len(loader), desc=f"train epoch {epoch}", leave=False)

    for step, (images, labels) in pbar:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.cuda.amp.autocast(enabled=amp):
            logits = model(images)
            loss = criterion(logits, labels)
            loss = loss / grad_accum

        if amp:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        if (step + 1) % grad_accum == 0:
            if amp:
                scaler.unscale_(optimizer)
            if clip and clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip)

            if amp:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            optimizer.zero_grad(set_to_none=True)

        if scheduler is not None:
            scheduler.step()

        with torch.no_grad():
            acc = accuracy_top1(logits, labels)
        loss_meter.update(loss.item() * grad_accum, n=images.size(0))
        acc_meter.update(acc, n=images.size(0))

        if (step + 1) % log_every == 0:
            pbar.set_postfix(loss=f"{loss_meter.avg:.4f}", acc=f"{acc_meter.avg:.4f}")

    return loss_meter.avg, acc_meter.avg


def main(base_cfg_path, model_cfg_path):
    base_cfg = load_yaml(base_cfg_path)
    model_cfg = load_yaml(model_cfg_path)
    cfg = merge_dict(base_cfg, model_cfg)

    set_seed(cfg.get("seed", 42))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, test_loader = build_loaders(cfg)
    cfg["steps_per_epoch"] = len(train_loader)

    model = create_model(cfg).to(device)
    criterion = nn.CrossEntropyLoss()

    optimizer = build_optimizer(cfg, model)
    scheduler = build_scheduler(cfg, optimizer, steps_per_epoch=len(train_loader))

    amp = bool(cfg.get("amp", True))
    scaler = torch.cuda.amp.GradScaler(enabled=amp)

    run_dir = make_run_dir(cfg.get("run_dir", "./runs"), cfg["model"])
    save_yaml(cfg, os.path.join(run_dir, "merged_config.yaml"))
    csv_path = os.path.join(run_dir, "log.csv")

    best_acc = 0.0
    header = ["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "lr", "time_sec"]

    for epoch in range(1, int(cfg.get("epochs", 100)) + 1):
        t0 = time.time()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, device, criterion, optimizer, scheduler, scaler, cfg, epoch
        )
        val_loss, val_acc = evaluate(model, test_loader, device, criterion)

        lr = optimizer.param_groups[0]["lr"]
        dt = time.time() - t0

        write_csv_row(
            csv_path,
            header,
            {
                "epoch": epoch,
                "train_loss": f"{train_loss:.6f}",
                "train_acc": f"{train_acc:.6f}",
                "val_loss": f"{val_loss:.6f}",
                "val_acc": f"{val_acc:.6f}",
                "lr": f"{lr:.8f}",
                "time_sec": f"{dt:.2f}",
            },
        )

        save_checkpoint(os.path.join(run_dir, "last.pth"), model, optimizer, scheduler, epoch, best_acc)

        if val_acc > best_acc:
            best_acc = val_acc
            save_checkpoint(os.path.join(run_dir, "best.pth"), model, optimizer, scheduler, epoch, best_acc)

        print(
            f"epoch {epoch:03d}  "
            f"train acc {train_acc:.4f}  val acc {val_acc:.4f}  "
            f"train loss {train_loss:.4f}  val loss {val_loss:.4f}  "
            f"lr {lr:.6f}  best {best_acc:.4f}"
        )

    print(f"done  best val acc {best_acc:.4f}")
    print(f"run dir {run_dir}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 3:
        print("usage: python -m src.train configs/base.yaml configs/models/convnext_tiny.yaml")
        sys.exit(1)

    main(sys.argv[1], sys.argv[2])
