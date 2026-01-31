import os
import glob
import pandas as pd
import matplotlib

# GUI 없는 서버에서 필수
matplotlib.use("Agg")

import matplotlib.pyplot as plt


def find_latest_run_dir(run_root: str, model_name: str) -> str:
    model_dir = os.path.join(run_root, model_name)
    if not os.path.isdir(model_dir):
        raise FileNotFoundError(f"Missing model dir: {model_dir}")

    candidates = sorted([d for d in glob.glob(os.path.join(model_dir, "*")) if os.path.isdir(d)])
    if not candidates:
        raise FileNotFoundError(f"No run folders found under: {model_dir}")

    return candidates[-1]


def load_log_csv(run_dir: str) -> pd.DataFrame:
    csv_path = os.path.join(run_dir, "log.csv")
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Missing log.csv: {csv_path}")

    df = pd.read_csv(csv_path)
    df["epoch"] = df["epoch"].astype(int)
    for c in ["train_loss", "train_acc", "val_loss", "val_acc", "lr", "time_sec"]:
        if c in df.columns:
            df[c] = df[c].astype(float)
    return df


def save_fig(path: str):
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def main():
    run_root = "./runs"
    out_dir = "./plots"
    os.makedirs(out_dir, exist_ok=True)

    models = [
        ("ResNeXt", "resnext50_32x4d"),
        ("ConvNeXt", "convnext_tiny_custom"),
        ("Swin-T", "swin_tiny"),
    ]

    logs = {}
    for label, model_name in models:
        latest_dir = find_latest_run_dir(run_root, model_name)
        df = load_log_csv(latest_dir)
        logs[label] = (df, latest_dir)

    # 1) Val Acc 비교 (한 장)
    plt.figure()
    for label, (df, _) in logs.items():
        plt.plot(df["epoch"], df["val_acc"], label=label)
    plt.xlabel("epoch")
    plt.ylabel("val_acc")
    plt.title("Validation Accuracy (CIFAR10 224)")
    plt.legend()
    plt.grid(True)
    save_fig(os.path.join(out_dir, "val_acc_all.png"))

    # 2) Val Loss 비교 (한 장)
    plt.figure()
    for label, (df, _) in logs.items():
        plt.plot(df["epoch"], df["val_loss"], label=label)
    plt.xlabel("epoch")
    plt.ylabel("val_loss")
    plt.title("Validation Loss (CIFAR10 224)")
    plt.legend()
    plt.grid(True)
    save_fig(os.path.join(out_dir, "val_loss_all.png"))

    # 3) 모델별 Train vs Val Acc (모델당 1장씩)
    for label, (df, run_dir) in logs.items():
        plt.figure()
        plt.plot(df["epoch"], df["train_acc"], label="train_acc")
        plt.plot(df["epoch"], df["val_acc"], label="val_acc")
        plt.xlabel("epoch")
        plt.ylabel("accuracy")
        plt.title(f"{label} Train vs Val Acc")
        plt.legend()
        plt.grid(True)
        save_fig(os.path.join(out_dir, f"{label.lower().replace('-', '').replace(' ', '_')}_train_val_acc.png"))

    # 4) (옵션) Time per epoch 비교
    plt.figure()
    for label, (df, _) in logs.items():
        plt.plot(df["epoch"], df["time_sec"], label=label)
    plt.xlabel("epoch")
    plt.ylabel("time_sec")
    plt.title("Time per Epoch")
    plt.legend()
    plt.grid(True)
    save_fig(os.path.join(out_dir, "time_per_epoch.png"))

    # 5) best val acc 요약 텍스트 파일
    summary_path = os.path.join(out_dir, "summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        for label, (df, run_dir) in logs.items():
            best_idx = df["val_acc"].idxmax()
            best_epoch = int(df.loc[best_idx, "epoch"])
            best_acc = float(df.loc[best_idx, "val_acc"])
            last_acc = float(df.iloc[-1]["val_acc"])
            f.write(f"{label}\n")
            f.write(f"  run_dir: {run_dir}\n")
            f.write(f"  best  : epoch {best_epoch}, val_acc {best_acc:.6f}\n")
            f.write(f"  last  : epoch {int(df.iloc[-1]['epoch'])}, val_acc {last_acc:.6f}\n\n")

    print("Saved plots to:", out_dir)
    print("Saved summary to:", summary_path)


if __name__ == "__main__":
    main()
