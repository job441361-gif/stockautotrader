#!/usr/bin/env python3
"""
GPU shadow learner for pctradescan AutoTrader.

Reads autotrader/trade_memory.jsonl, builds a supervised dataset from
entry_features + label, trains a small MLP on GPU (if available),
and saves weights to autotrader/ml_gpu/shadow_model.pt.

This does NOT affect live trading. It is purely offline training.
"""

import os
import json
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split

# --------- Paths ---------
ROOT = Path.home() / "pctradescan-app"
AUTOTRADER_DIR = ROOT / "autotrader"
TRADE_MEM = AUTOTRADER_DIR / "trade_memory.jsonl"
MODEL_OUT = AUTOTRADER_DIR / "ml_gpu" / "shadow_model.pt"


# --------- Dataset ---------
class TradeDataset(Dataset):
    """
    Each sample:
      x = [ret1, sma_diff, rsi14, vol20]   (4 floats)
      y = 0 or 1                            (profitable or not)
    """

    def __init__(self, path: Path):
        self.X: List[List[float]] = []
        self.y: List[int] = []
        self._load(path)

    def _load(self, path: Path):
        if not path.exists():
            raise FileNotFoundError(f"Trade memory file not found: {path}")

        with path.open("r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue

                # Support both BUY/SELL logs we wrote earlier
                feats = obj.get("entry_features") or obj.get("features")
                label = obj.get("label")

                if feats is None or label is None:
                    # Skip records without supervised label
                    continue

                # Expect list of 4 numbers
                if not isinstance(feats, (list, tuple)) or len(feats) != 4:
                    continue

                try:
                    x = [float(v) for v in feats]
                    y = int(label)
                    if y not in (0, 1):
                        continue
                except Exception:
                    continue

                self.X.append(x)
                self.y.append(y)

        if not self.X:
            raise RuntimeError(
                f"No usable samples found in {path}. "
                f"Run the AutoTrader longer so it logs more trades."
            )

        print(f"[DATA] Loaded {len(self.X)} samples from {path}")

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.tensor(self.X[idx], dtype=torch.float32)
        y = torch.tensor(self.y[idx], dtype=torch.float32)
        return x, y


# --------- Model ---------
class ShadowMLP(nn.Module):
    def __init__(self, in_dim: int = 4, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),  # logits for binary classification
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)  # shape: (batch,)


# --------- Training loop ---------
def train_shadow_model(
    batch_size: int = 64,
    epochs: int = 20,
    lr: float = 1e-3,
    val_frac: float = 0.2,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("[GPU] Using device:", device)

    dataset = TradeDataset(TRADE_MEM)

    n_total = len(dataset)
    n_val = max(1, int(n_total * val_frac))
    n_train = n_total - n_val
    train_ds, val_ds = random_split(dataset, [n_train, n_val])

    print(f"[DATA] Train samples: {len(train_ds)}, Val samples: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = ShadowMLP(in_dim=4, hidden=32).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_loss = float("inf")
    best_state = None

    for epoch in range(1, epochs + 1):
        # ----- Train -----
        model.train()
        total_loss = 0.0
        total = 0
        correct = 0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * xb.size(0)
            total += xb.size(0)

            with torch.no_grad():
                preds = (torch.sigmoid(logits) >= 0.5).float()
                correct += (preds == yb).sum().item()

        train_loss = total_loss / max(total, 1)
        train_acc = correct / max(total, 1)

        # ----- Validation -----
        model.eval()
        val_loss = 0.0
        val_total = 0
        val_correct = 0

        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)

                logits = model(xb)
                loss = criterion(logits, yb)

                val_loss += loss.item() * xb.size(0)
                val_total += xb.size(0)

                preds = (torch.sigmoid(logits) >= 0.5).float()
                val_correct += (preds == yb).sum().item()

        val_loss /= max(val_total, 1)
        val_acc = val_correct / max(val_total, 1)

        print(
            f"[EPOCH {epoch:02d}] "
            f"train_loss={train_loss:.4f} acc={train_acc:.3f} | "
            f"val_loss={val_loss:.4f} acc={val_acc:.3f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = model.state_dict()

    # Save best model
    if best_state is not None:
        MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, MODEL_OUT)
        print(f"[SAVE] Best model saved to {MODEL_OUT}")
    else:
        print("[WARN] No best_state captured; nothing saved.")


if __name__ == "__main__":
    print("[TRAIN] Starting GPU shadow training...")
    train_shadow_model()
    print("[TRAIN] Done.")
