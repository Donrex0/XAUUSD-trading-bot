from pathlib import Path
import json

import numpy as np
import torch
import torch.nn as nn
import yaml

from sklearn.metrics import accuracy_score, precision_score, classification_report
from torch.utils.data import Dataset, DataLoader


BATCH_SIZE = 4096
EPOCHS = 25
LEARNING_RATE = 0.001

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")


def load_config(path="config/config.yaml"):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_sequences():
    config = load_config()
    seq_dir = Path(config["paths"]["processed_data"]) / "sequences"

    X_train = np.load(seq_dir / "X_train.npy", mmap_mode="r")
    y_train = np.load(seq_dir / "y_train.npy", mmap_mode="r")

    X_valid = np.load(seq_dir / "X_valid.npy", mmap_mode="r")
    y_valid = np.load(seq_dir / "y_valid.npy", mmap_mode="r")

    X_test = np.load(seq_dir / "X_test.npy", mmap_mode="r")
    y_test = np.load(seq_dir / "y_test.npy", mmap_mode="r")

    return (
        X_train,
        y_train,
        X_valid,
        y_valid,
        X_test,
        y_test,
    )


class SequenceDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.from_numpy(np.array(X, copy=True)).float()
        self.y = torch.from_numpy(np.array(y, copy=True)).long()

    def __len__(self):
        return self.y.shape[0]

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class LSTMModel(nn.Module):
    def __init__(
        self,
        input_size,
        hidden1=256,
        hidden2=128,
        hidden3=64,
        dropout=0.35,
        num_classes=3,
    ):
        super().__init__()

        self.lstm1 = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden1,
            batch_first=True,
        )

        self.lstm2 = nn.LSTM(
            input_size=hidden1,
            hidden_size=hidden2,
            batch_first=True,
        )

        self.lstm3 = nn.LSTM(
            input_size=hidden2,
            hidden_size=hidden3,
            batch_first=True,
        )

        self.dropout = nn.Dropout(dropout)

        self.fc1 = nn.Linear(hidden3, 64)
        self.relu = nn.ReLU()

        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x):
        x, _ = self.lstm1(x)
        x, _ = self.lstm2(x)
        x, _ = self.lstm3(x)

        x = x[:, -1, :]

        x = self.dropout(x)

        x = self.fc1(x)
        x = self.relu(x)

        x = self.fc2(x)

        return x


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0):
        super().__init__()
        self.gamma = gamma
        self.ce = nn.CrossEntropyLoss(reduction="none")

    def forward(self, logits, targets):
        ce_loss = self.ce(logits, targets)
        pt = torch.exp(-ce_loss)
        focal = ((1 - pt) ** self.gamma) * ce_loss
        return focal.mean()


def build_dataloader(X, y, shuffle=False):
    dataset = SequenceDataset(X, y)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=True,
    )

    return loader


def evaluate(model, loader):
    model.eval()

    preds_all = []
    targets_all = []

    with torch.no_grad():
        for X, y in loader:
            X = X.to(DEVICE, non_blocking=True)
            y = y.to(DEVICE, non_blocking=True)

            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(X)

            preds = torch.argmax(logits, dim=1)

            preds_all.extend(preds.cpu().numpy())
            targets_all.extend(y.cpu().numpy())

    preds_all = np.array(preds_all)
    targets_all = np.array(targets_all)

    accuracy = accuracy_score(targets_all, preds_all)

    buy_precision = precision_score(
        targets_all,
        preds_all,
        labels=[2],
        average="macro",
        zero_division=0,
    )

    sell_precision = precision_score(
        targets_all,
        preds_all,
        labels=[0],
        average="macro",
        zero_division=0,
    )

    return {
        "accuracy": accuracy,
        "buy_precision": buy_precision,
        "sell_precision": sell_precision,
        "report": classification_report(
            targets_all,
            preds_all,
            target_names=["SELL", "HOLD", "BUY"],
            zero_division=0,
        ),
    }


def train():
    print(f"Using device: {DEVICE}")

    (
        X_train,
        y_train,
        X_valid,
        y_valid,
        X_test,
        y_test,
    ) = load_sequences()

    train_loader = build_dataloader(X_train, y_train, shuffle=True)
    valid_loader = build_dataloader(X_valid, y_valid)
    test_loader = build_dataloader(X_test, y_test)

    model = LSTMModel(input_size=X_train.shape[2]).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=EPOCHS,
    )

    criterion = FocalLoss(gamma=2.0)

    scaler = torch.amp.GradScaler("cuda")

    best_valid = 0.0
    patience = 0
    max_patience = 5

    for epoch in range(EPOCHS):
        model.train()

        running_loss = 0.0

        for X, y in train_loader:
            X = X.to(DEVICE, non_blocking=True)
            y = y.to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(X)
                loss = criterion(logits, y)

            scaler.scale(loss).backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )

            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()

        scheduler.step()

        valid_metrics = evaluate(model, valid_loader)

        print(f"\nEpoch {epoch + 1}/{EPOCHS}")
        print(f"Loss: {running_loss:.4f}")
        print(f"Valid Accuracy: {valid_metrics['accuracy']:.4f}")
        print(f"Valid BUY Precision: {valid_metrics['buy_precision']:.4f}")
        print(f"Valid SELL Precision: {valid_metrics['sell_precision']:.4f}")

        score = (
            valid_metrics["buy_precision"]
            + valid_metrics["sell_precision"]
        ) / 2

        if score > best_valid:
            best_valid = score
            patience = 0

            save_model(model)

        else:
            patience += 1

        #if patience >= max_patience:
         #   print("Early stopping triggered.")
          #  break

    #print("\nLoading best model...")
    #model = load_saved_model(
        #input_size=X_train.shape[2],
    #)

    test_metrics = evaluate(model, test_loader)

    print("\nTEST RESULTS")
    print("=" * 60)

    print(f"Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"BUY Precision: {test_metrics['buy_precision']:.4f}")
    print(f"SELL Precision: {test_metrics['sell_precision']:.4f}")

    print("\nClassification Report:")
    print(test_metrics["report"])

    save_metrics(test_metrics)


def save_model(model):
    config = load_config()

    models_dir = Path(config["paths"]["models"])
    models_dir.mkdir(parents=True, exist_ok=True)

    path = models_dir / "lstm_model.pt"

    torch.save(model.state_dict(), path)

    print(f"Saved best model: {path}")


def load_saved_model(input_size):
    config = load_config()

    path = Path(config["paths"]["models"]) / "lstm_model.pt"

    model = LSTMModel(input_size=input_size).to(DEVICE)

    model.load_state_dict(
        torch.load(path, map_location=DEVICE)
    )

    model.eval()

    return model


def save_metrics(metrics):
    config = load_config()

    logs_dir = Path(config["paths"]["logs"])
    logs_dir.mkdir(parents=True, exist_ok=True)

    path = logs_dir / "lstm_metrics.json"

    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "accuracy": float(metrics["accuracy"]),
                "buy_precision": float(metrics["buy_precision"]),
                "sell_precision": float(metrics["sell_precision"]),
            },
            f,
            indent=4,
        )

    print(f"Saved metrics: {path}")


if __name__ == "__main__":
    train()