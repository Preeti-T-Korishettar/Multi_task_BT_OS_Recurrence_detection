#!/usr/bin/env python3
# src/multitask_survival.py
"""
Multi-task survival model (shared encoder + two Cox heads: OS & PFS)
Usage:
  python src/multitask_survival.py --data_csv ./data/final_wide.csv --out_dir ./outputs --epochs 200
"""

import os
import argparse
import joblib
import numpy as np
import pandas as pd
from lifelines.utils import concordance_index
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.optim as optim

# --------------------------
# Utility: Cox partial log-likelihood (negative) for batch (full-batch)
# --------------------------
def cox_ph_loss(risk_scores, times, events):
    """
    Compute negative partial log-likelihood for Cox model.
    Arguments:
      - risk_scores: torch.tensor (N,) higher = higher risk
      - times: torch.tensor (N,) event/censor times
      - events: torch.tensor (N,) 1 if event observed, 0 if censored
    Returns:
      - loss (scalar): negative partial log-likelihood
    Implementation: sum_i event_i * (s_i - logsumexp_{j in R_i} s_j)
    where s_i = risk_score_i, R_i = set with time >= time_i.
    """
    # Ensure float
    scores = risk_scores.reshape(-1)
    times = times.reshape(-1)
    events = events.reshape(-1).float()

    # Sort by descending time so risk set is a prefix
    order = torch.argsort(times, descending=True)
    scores_ord = scores[order]
    events_ord = events[order]
    times_ord = times[order]

    # cumulative log-sum-exp for denominator
    # For each i, denom = logsumexp(scores_ord[0:i+1])
    # We use a running log-sum-exp
    def logcumsumexp(x):
        # x is 1D tensor
        out = []
        current = None
        for xi in x:
            if current is None:
                current = xi
            else:
                # logsumexp(current, xi) = max + log(1 + exp(min-max))
                m = torch.max(current, xi)
                current = m + torch.log(torch.exp(current - m) + torch.exp(xi - m))
            out.append(current)
        return torch.stack(out)

    denom = logcumsumexp(scores_ord)
    numer = scores_ord  # s_i
    # only sum where events_ord == 1
    loss_terms = events_ord * (numer - denom)
    neg_log_likelihood = -torch.sum(loss_terms)
    # normalize by number of events to stabilize scale
    n_events = torch.clamp(torch.sum(events_ord), min=1.0)
    return neg_log_likelihood / n_events

# --------------------------
# Model: encoder + two Cox heads
# --------------------------
class MultiTaskCoxModel(nn.Module):
    def __init__(self, input_dim, hidden_dims=[128,64], dropout=0.2):
        super().__init__()
        layers = []
        last = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(last, h))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(dropout))
            last = h
        self.encoder = nn.Sequential(*layers)
        # two linear heads (produce scalar risk scores)
        self.head_os = nn.Linear(last, 1)
        self.head_pfs = nn.Linear(last, 1)

    def forward(self, x):
        z = self.encoder(x)
        r_os = self.head_os(z).squeeze(-1)   # shape (N,)
        r_pfs = self.head_pfs(z).squeeze(-1) # shape (N,)
        return r_os, r_pfs

# --------------------------
# Data prep: load CSV, build X, and two survival targets
# --------------------------
def prepare_data(df, target_cols, pid_col='patient_id'):
    """
    df: final_wide.csv DataFrame
    target_cols: dict{'os_time':'OS','os_event':'Right Censored', 'pfs_time':'PFS'}
    returns: X_df (features), y dict with tensors, feature_names
    """

    # Standardize pid col name
    if pid_col not in df.columns:
        # try common alternative
        for c in df.columns:
            if c.lower().strip() in ('patient id','patient_id','patientid','patient'):
                pid_col = c
                break
    df = df.copy()
    df['patient_id'] = df[pid_col].astype(str)

    # Targets
    if target_cols['os_time'] not in df.columns:
        raise ValueError(f"OS time column '{target_cols['os_time']}' not found in data")
    os_time = df[target_cols['os_time']].astype(float)

    # map Right Censored -> event indicator: 'no' means event observed
    rc_col = target_cols['os_event']
    if rc_col in df.columns:
        os_event = df[rc_col].astype(str).str.lower().map(lambda x: 0 if x in ('yes','true','1') else 1)
        # If mapping yields NaN, fallback: if OS time present, assume event observed
        os_event = os_event.fillna(os_time.notna().astype(int))
    else:
        # assume events observed when OS present
        os_event = os_time.notna().astype(int)

    # PFS handling: if PFS exists -> event observed; else censored at OS time
    pfs_time_col = target_cols['pfs_time']
    if pfs_time_col in df.columns:
        pfs_time_raw = df[pfs_time_col].astype(float)
        pfs_event = (~pfs_time_raw.isna()).astype(int)
        # where PFS is NaN, censor at OS time
        pfs_time = pfs_time_raw.fillna(os_time)
    else:
        # if no PFS column, treat PFS censored at OS time (no events)
        pfs_time = os_time.copy()
        pfs_event = pd.Series(0, index=df.index)

    # Drop rows missing OS time
    mask_keep = ~os_time.isna()
    df = df.loc[mask_keep].reset_index(drop=True)
    os_time = os_time[mask_keep].reset_index(drop=True)
    os_event = os_event[mask_keep].reset_index(drop=True)
    pfs_time = pfs_time[mask_keep].reset_index(drop=True)
    pfs_event = pfs_event[mask_keep].reset_index(drop=True)

    # Feature selection: use numeric columns except target cols and patient id
    exclude = set([pid_col, target_cols['os_time'], target_cols['os_event'], target_cols['pfs_time']])
    # Keep columns that look like numeric features (float or int)
    feature_candidates = [c for c in df.columns if c not in exclude]
    # drop columns that are full-path strings to images (contain backslash or .nii)
    feature_cols = []
    for c in feature_candidates:
        # try to coerce to numeric
        coerced = pd.to_numeric(df[c], errors='coerce')
        # if at least some finite numbers, take it (this also keeps age, volume, etc.)
        if coerced.notna().sum() > 0:
            feature_cols.append(c)
    if len(feature_cols) == 0:
        raise ValueError("No numeric feature columns detected. Ensure final_wide.csv contains numeric features.")

    X = df[feature_cols].copy()
    # impute missing
    imp = SimpleImputer(strategy='median')
    X_imp = pd.DataFrame(imp.fit_transform(X), columns=feature_cols)
    # scale
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X_imp), columns=feature_cols)

    # prepare outputs
    out = {
        'X': X_scaled.values.astype(np.float32),
        'feature_names': feature_cols,
        'patient_id': df['patient_id'].values,
        'os_time': os_time.values.astype(np.float32),
        'os_event': os_event.values.astype(np.float32),
        'pfs_time': pfs_time.values.astype(np.float32),
        'pfs_event': pfs_event.values.astype(np.float32),
        'imputer': imp,
        'scaler': scaler
    }
    return out

# --------------------------
# Training / evaluation
# --------------------------
def train_model(X, os_time, os_event, pfs_time, pfs_event, feature_names,
                out_dir, epochs=200, lr=1e-3, batch_size=None, seed=42, hidden=[128,64], dropout=0.2):
    torch.manual_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    N, D = X.shape

    # Train / val split (patient-level)
    idx = np.arange(N)
    train_idx, val_idx = train_test_split(idx, test_size=0.2, random_state=seed, stratify=None)

    X_train = torch.tensor(X[train_idx]).to(device)
    X_val = torch.tensor(X[val_idx]).to(device)
    os_time_train = torch.tensor(os_time[train_idx]).to(device)
    os_event_train = torch.tensor(os_event[train_idx]).to(device)
    os_time_val = torch.tensor(os_time[val_idx]).to(device)
    os_event_val = torch.tensor(os_event[val_idx]).to(device)
    pfs_time_train = torch.tensor(pfs_time[train_idx]).to(device)
    pfs_event_train = torch.tensor(pfs_event[train_idx]).to(device)
    pfs_time_val = torch.tensor(pfs_time[val_idx]).to(device)
    pfs_event_val = torch.tensor(pfs_event[val_idx]).to(device)

    model = MultiTaskCoxModel(input_dim=D, hidden_dims=hidden, dropout=dropout).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_val = -np.inf
    best_state = None

    for epoch in range(1, epochs+1):
        model.train()
        optimizer.zero_grad()
        r_os, r_pfs = model(X_train)
        loss_os = cox_ph_loss(r_os, os_time_train, os_event_train)
        loss_pfs = cox_ph_loss(r_pfs, pfs_time_train, pfs_event_train)
        loss = loss_os + loss_pfs
        loss.backward()
        optimizer.step()

        # eval
        model.eval()
        with torch.no_grad():
            r_os_val, r_pfs_val = model(X_val)
            # c-index using lifelines (requires numpy)
            r_os_val_np = r_os_val.cpu().numpy()
            r_pfs_val_np = r_pfs_val.cpu().numpy()
            ci_os = concordance_index(os_time_val.cpu().numpy(), -r_os_val_np, os_event_val.cpu().numpy())
            ci_pfs = concordance_index(pfs_time_val.cpu().numpy(), -r_pfs_val_np, pfs_event_val.cpu().numpy())
            # monitor average
            score = 0.5*(ci_os + ci_pfs)

        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:03d} loss={loss.item():.4f} OS_CI={ci_os:.4f} PFS_CI={ci_pfs:.4f}")

        if score > best_val:
            best_val = score
            best_state = {
                'model_state': model.state_dict(),
                'scaler': None
            }

    # save best model
    os.makedirs(out_dir, exist_ok=True)
    model_path = os.path.join(out_dir, 'multitask_cox_model.pt')
    torch.save(best_state['model_state'], model_path)
    print(f"Saved model state to {model_path}")
    # return model for immediate evaluation
    model.load_state_dict(best_state['model_state'])
    return model

# --------------------------
# Main CLI
# --------------------------
def main(args):
    df = pd.read_csv(args.data_csv)
    # detect pid col
    pid_guess = None
    for c in df.columns:
        if c.lower().strip() in ('patient id','patient_id','patientid','patient'):
            pid_guess = c
            break
    if pid_guess is None:
        pid_guess = df.columns[0]

    target_cols = {'os_time': args.os_time_col, 'os_event': args.os_event_col, 'pfs_time': args.pfs_time_col}

    print("Preparing data...")
    data = prepare_data(df, target_cols, pid_col=pid_guess)
    X = data['X']
    feature_names = data['feature_names']
    os_time = data['os_time']
    os_event = data['os_event']
    pfs_time = data['pfs_time']
    pfs_event = data['pfs_event']

    print("Features used:", feature_names)
    print("N patients:", X.shape[0], "features:", X.shape[1])

    model = train_model(X, os_time, os_event, pfs_time, pfs_event, feature_names,
                        out_dir=args.out_dir, epochs=args.epochs, lr=args.lr,
                        hidden=[int(x) for x in args.hidden.split(',')], dropout=args.dropout)

    # final eval on full data
    model.eval()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    X_all = torch.tensor(X).to(device)
    with torch.no_grad():
        r_os_all, r_pfs_all = model(X_all)
        ci_os_all = concordance_index(os_time, -r_os_all.cpu().numpy(), os_event)
        ci_pfs_all = concordance_index(pfs_time, -r_pfs_all.cpu().numpy(), pfs_event)
    print(f"Final C-index OS (full): {ci_os_all:.4f}  PFS (full): {ci_pfs_all:.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_csv", type=str, default="./data/final_wide.csv", help="Path to final_wide.csv")
    parser.add_argument("--out_dir", type=str, default="./outputs", help="Where to save model/results")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=str, default="128,64", help="comma-separated hidden dims")
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--os_time_col", type=str, default="OS", help="column name for overall survival time (days)")
    parser.add_argument("--os_event_col", type=str, default="Right Censored", help="column name used to create OS event indicator (values 'no' -> event observed)")
    parser.add_argument("--pfs_time_col", type=str, default="PFS", help="column name for progression-free survival time (days)")
    args = parser.parse_args()
    main(args)
