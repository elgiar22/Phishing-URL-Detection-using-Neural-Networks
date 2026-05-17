import os
import re
import math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from urllib.parse import urlparse

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, confusion_matrix, accuracy_score,
    f1_score, precision_score, recall_score
)
import tldextract

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# Constants
RANDOM_STATE = 42
TEST_SIZE = 0.2
EPOCHS = 20
BATCH_SIZE = 64

# --- 1. SETUP ---
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")
os.makedirs("results", exist_ok=True)
csv_path = os.path.join("data", "dataset.csv")

if not os.path.exists(csv_path):
    print(f"Error: Dataset not found at {csv_path}")
    exit()

# --- 2. LOAD DATA ---
print(f"Loading data from {csv_path}...")
df = pd.read_csv(csv_path)
df = df.dropna(subset=["URL", "Label"]).drop_duplicates(subset=["URL"])

# --- 3. FEATURE EXTRACTION ---
print("Extracting features...")
all_features = []

for url in df["URL"].tolist():
    url = str(url).strip().lower()
    if not url.startswith(("http://", "https://")):
        url = "http://" + url

    try:
        parsed = urlparse(url)
    except ValueError:
        parsed = urlparse("http://malformed")
    ext = tldextract.extract(url)

    domain = f"{ext.domain}.{ext.suffix}"
    url_len = len(url)
    digit_cnt = sum(c.isdigit() for c in url)
    special_cnt = sum(not c.isalnum() for c in url)
    # Entropy
    probs = [url.count(c) / url_len for c in set(url)]
    entropy = -sum(p * math.log2(p) for p in probs)

    all_features.append({
        "url_len": url_len,
        "dom_len": len(domain),
        "digit_cnt": digit_cnt,
        "special_cnt": special_cnt,
        "dot_cnt": url.count("."),
        "dash_cnt": url.count("-"),
        "slash_cnt": url.count("/"),
        "subdom_cnt": len(ext.subdomain.split(".")) if ext.subdomain else 0,
        "has_ip": 1 if re.search(r"(?:\d{1,3}\.){3}\d{1,3}", parsed.netloc) else 0,
        "has_port": 1 if re.search(r":\d+", parsed.netloc) else 0,
        "is_https": 1 if parsed.scheme == "https" else 0,
        "path_depth": len([p for p in parsed.path.split("/") if p]),
        "digit_ratio": digit_cnt / (url_len + 1),
        "special_ratio": special_cnt / (url_len + 1),
        "entropy": entropy,
    })

X_df = pd.DataFrame(all_features)

# --- 4. PREPROCESSING & TENSORS ---
X = X_df.values
y = np.where(df["Label"].astype(str).str.lower() == "bad", 1, 0)

# Split BEFORE scaling to prevent data leakage
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_train_full
)

# Fit scaler on training data ONLY
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

X_train_t = torch.FloatTensor(X_train).to(DEVICE)
y_train_t = torch.FloatTensor(y_train).view(-1, 1).to(DEVICE)
X_val_t = torch.FloatTensor(X_val).to(DEVICE)
y_val_t = torch.FloatTensor(y_val).view(-1, 1).to(DEVICE)
X_test_t = torch.FloatTensor(X_test).to(DEVICE)
y_test_t = torch.FloatTensor(y_test).view(-1, 1).to(DEVICE)

# --- 5. EXPERIMENTS ---
learning_rates = [0.001, 0.01]

for exp_idx, lr in enumerate(learning_rates, start=1):
    print(f"\n{'='*50}")
    print(f"Experiment {exp_idx}: learning rate = {lr}")
    print(f"{'='*50}")

    # Model
    input_dim = X.shape[1]
    model = nn.Sequential(
        nn.Linear(input_dim, 128),
        nn.BatchNorm1d(128),
        nn.LeakyReLU(0.1),
        nn.Dropout(0.3),

        nn.Linear(128, 64), 
        nn.BatchNorm1d(64), 
        nn.LeakyReLU(0.1), 
        nn.Dropout(0.3),

        nn.Linear(64, 32),      
        nn.BatchNorm1d(32),  
        nn.ReLU(),   
        nn.Dropout(0.2),
           
        nn.Linear(32, 1),
    ).to(DEVICE)

    # Loss with class weighting
    num_neg = (y_train == 0).sum()
    num_pos = (y_train == 1).sum()
    pos_weight = torch.tensor([num_neg / num_pos], dtype=torch.float32).to(DEVICE)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)

    train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val_t, y_val_t), batch_size=BATCH_SIZE, shuffle=False)

    # Tracking
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    print("\nStarting training...")
    for epoch in range(EPOCHS):
        model.train()
        epoch_train_loss, correct_train = 0.0, 0
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            logits = model(batch_X)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            epoch_train_loss += loss.item() * batch_X.size(0)
            correct_train += ((torch.sigmoid(logits) > 0.5).float() == batch_y).sum().item()
        
        epoch_train_loss /= len(train_loader.dataset)
        epoch_train_acc = correct_train / len(train_loader.dataset)
        train_losses.append(epoch_train_loss)
        train_accs.append(epoch_train_acc)

        model.eval()
        epoch_val_loss, correct_val = 0.0, 0
        with torch.no_grad():
            for vX, vy in val_loader:
                v_logits = model(vX)
                epoch_val_loss += criterion(v_logits, vy).item() * vX.size(0)
                correct_val += ((torch.sigmoid(v_logits) > 0.5).float() == vy).sum().item()
        
        epoch_val_loss /= len(val_loader.dataset)
        epoch_val_acc = correct_val / len(val_loader.dataset)
        val_losses.append(epoch_val_loss)
        val_accs.append(epoch_val_acc)

        current_lr = optimizer.param_groups[0]['lr']
        scheduler.step(epoch_val_loss)
        print(f"Epoch {epoch+1:02d}/{EPOCHS} | Train Loss: {epoch_train_loss:.4f} | Val Loss: {epoch_val_loss:.4f} | Train Acc: {epoch_train_acc:.4f} | Val Acc: {epoch_val_acc:.4f} | LR: {current_lr:.6f}")

    print("Training complete.")

    # --- Plotting ---
    plt.style.use('ggplot')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(train_losses, label='Train', color='#1f77b4', linewidth=2, marker='o', markersize=4)
    ax1.plot(val_losses, label='Validation', color='#ff7f0e', linewidth=2, marker='s', markersize=4)
    ax1.set(title=f'Exp {exp_idx} (lr={lr}): Loss', xlabel='Epoch', ylabel='Loss')
    ax1.legend()
    ax1.grid(True, linestyle='--', alpha=0.7)

    ax2.plot(train_accs, label='Train', color='#2ca02c', linewidth=2, marker='^', markersize=4)
    ax2.plot(val_accs, label='Validation', color='#d62728', linewidth=2, marker='v', markersize=4)
    ax2.set(title=f'Exp {exp_idx} (lr={lr}): Accuracy', xlabel='Epoch', ylabel='Accuracy')
    ax2.legend()
    ax2.grid(True, linestyle='--', alpha=0.7)

    plt.tight_layout()
    plt.savefig(f"results/training_metrics_exp{exp_idx}.png", dpi=150)
    plt.close()

    # --- Evaluation ---
    print("\nEvaluating on Test Set...")
    model.eval()
    with torch.no_grad():
        logits_test = model(X_test_t)
        probs = torch.sigmoid(logits_test).cpu().numpy()
        preds = (probs > 0.5).astype(int).flatten()
        probs = probs.flatten() 
                

    print(f"  Loss:      {criterion(logits_test, y_test_t).item():.4f}")
    print(f"  Accuracy:  {accuracy_score(y_test, preds):.4f}")
    print(f"  F1 Score:  {f1_score(y_test, preds):.4f}")
    print(f"  Precision: {precision_score(y_test, preds):.4f}")
    print(f"  Recall:    {recall_score(y_test, preds):.4f}")
    print(f"  ROC-AUC:   {roc_auc_score(y_test, probs):.4f}")
    print(f"\nConfusion Matrix:\n{confusion_matrix(y_test, preds)}")
