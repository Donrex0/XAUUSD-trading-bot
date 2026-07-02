from pathlib import Path
import json
import numpy as np
import torch
import torch.nn as nn
import yaml

from sklearn.metrics import accuracy_score, precision_score, classification_report
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler


BATCH_SIZE = 1024
EPOCHS = 35
LEARNING_RATE = 2e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")


def load_config(path="config/config.yaml"):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_transformer_data():
    config = load_config()
    data_dir = Path(config["paths"]["processed_data"]) / "transformer"

    return (
        np.load(data_dir / "X_train.npy", mmap_mode="r"),
        np.load(data_dir / "y_train.npy", mmap_mode="r"),
        np.load(data_dir / "X_valid.npy", mmap_mode="r"),
        np.load(data_dir / "y_valid.npy", mmap_mode="r"),
        np.load(data_dir / "X_test.npy", mmap_mode="r"),
        np.load(data_dir / "y_test.npy", mmap_mode="r"),
    )


class SequenceDataset(Dataset):
    def __init__(self, X, y):
        X = np.array(X, copy=True).astype(np.float32)

        mean = X.mean(axis=1, keepdims=True)
        std = X.std(axis=1, keepdims=True) + 1e-6
        X = (X - mean) / std

        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(np.array(y, copy=True)).long()

    def __len__(self):
        return self.y.shape[0]

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class PrecisionTransformer(nn.Module):
    def __init__(
        self,
        input_size,
        d_model=128,
        nhead=4,
        num_layers=3,
        dim_feedforward=384,
        dropout=0.25,
        num_classes=3,
    ):
        super().__init__()

        self.input_norm = nn.LayerNorm(input_size)
        self.input_projection = nn.Linear(input_size, d_model)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embedding = nn.Parameter(torch.zeros(1, 256, d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )

        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.pos_embedding, std=0.02)

    def forward(self, x):
        batch_size, seq_len, _ = x.shape

        x = self.input_norm(x)
        x = self.input_projection(x)

        cls = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat([cls, x], dim=1)

        x = x + self.pos_embedding[:, : seq_len + 1, :]

        x = self.encoder(x)

        cls_out = x[:, 0, :]

        return self.head(cls_out)


class WeightedFocalLoss(nn.Module):
    def __init__(self, class_weights, gamma=1.5):
        super().__init__()
        self.class_weights = class_weights
        self.gamma = gamma

    def forward(self, logits, targets):
        ce = nn.functional.cross_entropy(
            logits,
            targets,
            weight=self.class_weights,
            reduction="none",
            label_smoothing=0.03,
        )

        pt = torch.exp(-ce)
        loss = ((1 - pt) ** self.gamma) * ce

        return loss.mean()


def make_balanced_sampler(y):
    y_np = np.array(y)
    class_counts = np.bincount(y_np, minlength=3)
    class_weights = 1.0 / np.maximum(class_counts, 1)
    sample_weights = class_weights[y_np]

    return WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=len(sample_weights),
        replacement=True,
    )


def build_loader(X, y, train=False):
    dataset = SequenceDataset(X, y)

    if train:
        sampler = make_balanced_sampler(y)
        return DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            sampler=sampler,
            num_workers=0,
            pin_memory=True,
        )

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )


def evaluate(model, loader):
    model.eval()

    preds_all = []
    targets_all = []
    probs_all = []

    with torch.no_grad():
        for X, y in loader:
            X = X.to(DEVICE, non_blocking=True)
            y = y.to(DEVICE, non_blocking=True)

            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(X)

            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)

            preds_all.append(preds.cpu().numpy())
            targets_all.append(y.cpu().numpy())
            probs_all.append(probs.cpu().numpy())

    preds_all = np.concatenate(preds_all)
    targets_all = np.concatenate(targets_all)
    probs_all = np.vstack(probs_all)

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

    threshold_precision = precision_at_thresholds(probs_all, targets_all)

    return {
        "accuracy": accuracy,
        "buy_precision": buy_precision,
        "sell_precision": sell_precision,
        "threshold_precision": threshold_precision,
        "report": classification_report(
            targets_all,
            preds_all,
            target_names=["SELL", "HOLD", "BUY"],
            zero_division=0,
        ),
    }


def precision_at_thresholds(probs, y):
    rows = {}

    for threshold in [0.50, 0.55, 0.60, 0.65, 0.70]:
        buy_mask = probs[:, 2] >= threshold
        sell_mask = probs[:, 0] >= threshold

        trade_mask = buy_mask | sell_mask

        if trade_mask.sum() == 0:
            rows[str(threshold)] = {
                "count": 0,
                "precision": 0.0,
            }
            continue

        correct = (
            ((y[buy_mask] == 2).sum())
            + ((y[sell_mask] == 0).sum())
        )

        rows[str(threshold)] = {
            "count": int(trade_mask.sum()),
            "precision": float(correct / trade_mask.sum()),
        }

    return rows


def save_model(model):
    config = load_config()
    models_dir = Path(config["paths"]["models"])
    models_dir.mkdir(parents=True, exist_ok=True)

    path = models_dir / "transformer_model.pt"
    torch.save(model.state_dict(), path)
    print(f"Saved best model: {path}")


def load_saved_model(input_size):
    config = load_config()
    path = Path(config["paths"]["models"]) / "transformer_model.pt"

    model = PrecisionTransformer(input_size=input_size).to(DEVICE)
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    model.eval()

    return model


def save_metrics(metrics):
    config = load_config()
    logs_dir = Path(config["paths"]["logs"])
    logs_dir.mkdir(parents=True, exist_ok=True)

    path = logs_dir / "transformer_metrics.json"

    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "accuracy": float(metrics["accuracy"]),
                "buy_precision": float(metrics["buy_precision"]),
                "sell_precision": float(metrics["sell_precision"]),
                "threshold_precision": metrics["threshold_precision"],
            },
            f,
            indent=4,
        )

    print(f"Saved metrics: {path}")


def train():
    print(f"Using device: {DEVICE}")

    X_train, y_train, X_valid, y_valid, X_test, y_test = load_transformer_data()

    train_loader = build_loader(X_train, y_train, train=True)
    valid_loader = build_loader(X_valid, y_valid)
    test_loader = build_loader(X_test, y_test)

    model = PrecisionTransformer(input_size=X_train.shape[2]).to(DEVICE)

    class_counts = np.bincount(np.array(y_train), minlength=3)
    weights = class_counts.sum() / (3 * np.maximum(class_counts, 1))
    weights = torch.tensor(weights, dtype=torch.float32).to(DEVICE)

    criterion = WeightedFocalLoss(
        class_weights=weights,
        gamma=1.5,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=EPOCHS,
    )

    scaler = torch.amp.GradScaler("cuda")

    best_score = -1.0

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
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()

        scheduler.step()

        valid_metrics = evaluate(model, valid_loader)

        threshold_score = valid_metrics["threshold_precision"]["0.65"]["precision"]
        directional_score = (
            valid_metrics["buy_precision"]
            + valid_metrics["sell_precision"]
        ) / 2

        score = (threshold_score * 0.7) + (directional_score * 0.3)

        print(f"\nEpoch {epoch + 1}/{EPOCHS}")
        print(f"Loss: {running_loss:.4f}")
        print(f"Valid Accuracy: {valid_metrics['accuracy']:.4f}")
        print(f"Valid BUY Precision: {valid_metrics['buy_precision']:.4f}")
        print(f"Valid SELL Precision: {valid_metrics['sell_precision']:.4f}")
        print(f"Valid threshold 0.65: {valid_metrics['threshold_precision']['0.65']}")

        if score > best_score:
            best_score = score
            save_model(model)

    print("\nLoading best transformer model...")
    model = load_saved_model(input_size=X_train.shape[2])

    test_metrics = evaluate(model, test_loader)

    print("\nTRANSFORMER TEST RESULTS")
    print("=" * 60)
    print(f"Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"BUY Precision: {test_metrics['buy_precision']:.4f}")
    print(f"SELL Precision: {test_metrics['sell_precision']:.4f}")
    print("\nThreshold precision:")
    print(test_metrics["threshold_precision"])
    print("\nClassification Report:")
    print(test_metrics["report"])

    save_metrics(test_metrics)


if __name__ == "__main__":
    train()