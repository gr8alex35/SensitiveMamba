#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Reconstruction / Error / Uncertainty / Anomaly Score visualization script
- Uses SensitiveMamba + Trainer
- Saves a 4-panel plot (Figure 6 style)
- By default, visualizes only the 0–5000 range

Examples:
python visualize.py \
    --config_path ./config/star.yaml \
    --data_name SWaT \
    --feature_idx 1 \
    --select_pos mid \
    --start_idx 0 --end_idx 550 \
    --out_dir ./visualize

For multi-entity datasets, a specific entity:
python visualize.py --config_path ./config/star.yaml --data_name SMD \
    --select_pos mid \
    --start_idx 0 --end_idx 7000 \
    --feature_idx 1 \
    --entity_id 2 --out_dir ./visualize

python visualize.py --config_path ./config/star.yaml --data_name MSL \
    --select_pos mid \
    --start_idx 0 --end_idx 7000 \
    --feature_idx 1 \
    --entity_id 2 --out_dir ./visualize

python visualize.py --config_path ./config/star.yaml --data_name SMAP \
    --select_pos mid \
    --start_idx 0 --end_idx 7000 \
    --feature_idx 10 \
    --entity_id 11 --out_dir ./visualize
"""

#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Reconstruction / Error / Uncertainty / Anomaly Score (with preds_adjust) visualization
- Applies the same threshold logic as in Trainer.py
- Builds a timeline by concatenating pos(mid/tail) time points from 0~N
- Slice a desired range with (--start_idx, --end_idx)
"""

import os
import argparse
import time
from datetime import datetime
import numpy as np
import torch
import torch.optim as optim
import matplotlib.pyplot as plt

import sensitive_mamba
from sensitive_mamba.model import SensitiveMamba
from config.parser import YAMLParser
from torch.utils.data import DataLoader

from base import get_best_threshold, adjust_predicts  # threshold/PA logic

# --------------------- Data Loading Utils --------------------- #
def _split_dataset(x, split_ratio=0.8):
    total_len = x.shape[0]
    train_len = int(total_len * split_ratio)
    return x[:train_len], x[train_len:]

class TSAD_Dataset(torch.utils.data.Dataset):
    def __init__(self, x, label=None):
        self.x = x
        self.label = label

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        if self.label is not None:
            return self.x[idx], self.label[idx]
        else:
            return self.x[idx]

def _get_data_loaders(data_args, data_name, data_dir=None):
    step_num_in = data_args.step_num_in
    batch_size = data_args.batch_size
    if data_dir is not None:
        x_trn = np.load(f'{data_dir}/x_trn_{step_num_in}.npy')
        x_tst = np.load(f'{data_dir}/x_tst_{step_num_in}.npy')
        test_label = np.load(f'{data_dir}/labels_{step_num_in}.npy')
    else:
        x_trn = np.load(f'./data/{data_name}/x_trn_{step_num_in}.npy')
        x_tst = np.load(f'./data/{data_name}/x_tst_{step_num_in}.npy')
        test_label = np.load(f'./data/{data_name}/labels_{step_num_in}.npy')
    train, val = _split_dataset(x_trn, split_ratio=0.8)
    train_loader = DataLoader(TSAD_Dataset(train), batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(TSAD_Dataset(val),   batch_size=batch_size, shuffle=False)
    test_loader  = DataLoader(TSAD_Dataset(x_tst,  test_label), batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader

# --------------------- Plotting Core --------------------- #
@torch.no_grad()
def plot_reconstruction(
    trainer: sensitive_mamba.Trainer,
    data_loader: DataLoader,
    feature_idx: int,
    select_pos: str,
    start_idx: int,
    end_idx: int,
    out_path: str,
    title_prefix: str = ""
):
    assert select_pos in ("mid", "tail")
    trainer.model.eval()
    if os.path.exists(trainer.model_save_path):
        trainer.model.load_state_dict(torch.load(trainer.model_save_path, map_location=trainer.device))

    # Values for Figures 1–3 (single channel)
    gts_f, recs_f, errs_f, mse_f, sigmas_f = [], [], [], [], []
    # For pred/pred_adjust: all-feature errors (pre-normalization) and labels
    errs_allfeat, lbls = [], []

    for og, label in data_loader:
        og = og.to(trainer.device).float() if torch.is_tensor(og) else torch.tensor(og, dtype=torch.float32, device=trainer.device)
        label = label.to(trainer.device)

        rec, log_var_recip = trainer.model(og)  # [B,T,D], [B,T,D]
        T = og.size(1)
        pos = (T // 2) if select_pos == 'mid' else (T - 1)

        # --- per-feature anomaly_score (same as Trainer._get_anomaly_score) ---
        mse = (rec - og) ** 2  # MSE per feature
        if trainer._use_prob:
            anomaly_score = mse * torch.exp(log_var_recip) - log_var_recip

        # Keep all-feature errors/labels (for preds_adjust computation)
        errs_allfeat.append(anomaly_score[:, pos].detach().cpu().numpy())   # [B, D]
        if label.dim() == 3 and label.size(-1) == 1:
            label = label.squeeze(-1)
        lbls.append(label[:, pos].detach().cpu().numpy())                   # [B]

        # Single channel (for the first three subplots)
        gts_f.append(og[:, pos, feature_idx].detach().cpu().numpy())
        recs_f.append(rec[:, pos, feature_idx].detach().cpu().numpy())
        errs_f.append(anomaly_score[:, pos, feature_idx].detach().cpu().numpy())
        mse_f.append(mse[:, pos, feature_idx].detach().cpu().numpy())
        # σ = sqrt(var) = exp(-0.5 * log(1/var))
        sigmas_f.append(torch.exp(-0.5 * log_var_recip[:, pos, feature_idx]).detach().cpu().numpy())

    # ---- Concatenate to build the full timeline ----
    gt_all     = np.concatenate(gts_f, axis=0)
    rec_all    = np.concatenate(recs_f, axis=0)
    err_f_all  = np.concatenate(errs_f, axis=0)          # selected channel error
    mse_f_all  = np.concatenate(mse_f, axis=0)
    sigma_all  = np.concatenate(sigmas_f, axis=0)
    errors_mat = np.concatenate(errs_allfeat, axis=0)    # [N, D]
    labels_vec = np.concatenate(lbls, axis=0).astype(int)  # [N]

    # ---- Reproduce Trainer.get_pred_results logic ----
    median = np.median(errors_mat, axis=0)
    iqr_   = np.subtract(*np.percentile(errors_mat, [75, 25], axis=0))  # replace scipy iqr
    errors_norm = (errors_mat - median) / (iqr_ + 1e-9)

    # If you need ignore_dims, apply here (currently not used)
    final_errors = errors_norm.max(axis=1)  # time-wise anomaly score

    thr, _ = get_best_threshold(final_errors, labels_vec, adjust=False)
    preds = (final_errors >= thr).astype(int)

    thr_adjust, _ = get_best_threshold(final_errors, labels_vec, adjust=True)
    preds_adjust = (final_errors >= thr_adjust).astype(int)
    preds_adjust = adjust_predicts(preds_adjust, labels_vec)

    print(f"[THR] raw={thr:.6f} | adjusted={thr_adjust:.6f}")
    print(f"[CNT] positives raw={preds.sum()} | adjusted={preds_adjust.sum()} / N={len(preds)}")

    # ---- Slice the desired range ----
    N = len(gt_all)
    start_idx = max(0, start_idx)
    end_idx = N if (end_idx <= 0 or end_idx > N) else end_idx

    sl = slice(start_idx, end_idx)
    x = np.arange(N)[sl]
    gt_all, rec_all      = gt_all[sl], rec_all[sl]
    err_f_all, sigma_all = err_f_all[sl], sigma_all[sl]
    mse_f_all            = mse_f_all[sl]
    final_errors_slice   = final_errors[sl]
    labels_slice         = labels_vec[sl]
    preds_adjust_slice   = preds_adjust[sl]

    # ---- Plot: 4 panels ----
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig, axes = plt.subplots(4, 1, figsize=(5, 8), sharex=True)

    # 1) Real vs Reconstructed
    axes[0].plot(x, gt_all,  label='Real')
    axes[0].plot(x, rec_all, label='Reconstructed', alpha=0.85)
    axes[0].set_ylabel('Series Value'); axes[0].legend(loc='upper left'); axes[0].grid(False)

    # 2) Reconstruction Error (selected channel)
    axes[1].plot(x, mse_f_all); axes[1].set_ylabel('Reconstruction Error'); axes[1].grid(False)

    # 3) Uncertainty (σ)
    axes[2].plot(x, sigma_all); axes[2].set_ylabel('Uncertainty'); axes[2].grid(False)

    # 4) Anomaly Score (final_errors) + Threshold (adjusted)
    # If you want 0–1 normalization, compute below (currently plotting raw scale)
    # final_min, final_max = final_errors_slice.min(), final_errors_slice.max()
    # final_errors_normed = (final_errors_slice - final_min) / (final_max - final_min + 1e-9)
    # final_thr_adjust = (thr_adjust - final_min) / (final_max - final_min + 1e-9)

    axes[3].plot(x, final_errors_slice)
    axes[3].axhline(thr_adjust, linestyle='--', label='Threshold')
    # To enforce [0,1] on y-axis:
    # axes[3].set_ylim(0, 1)

    # Shade regions where preds_adjust == 1
    if preds_adjust_slice.sum() > 0:
        axes[3].fill_between(
            x, 0, 1, where=(preds_adjust_slice == 1),
            alpha=0.18, color='red', transform=axes[3].get_xaxis_transform(),
            label='Detected'
        )

    # Optionally shade ground-truth anomaly regions in all panels
    if labels_slice.sum() > 0:
        axes[0].fill_between(
            x, 0, 1, where=(labels_slice == 1),
            alpha=0.12, color=None, transform=axes[0].get_xaxis_transform(),
            label='Anomaly'
        )
        axes[1].fill_between(
            x, 0, 1, where=(labels_slice == 1),
            alpha=0.12, color=None, transform=axes[1].get_xaxis_transform(),
            label='Anomaly'
        )
        axes[2].fill_between(
            x, 0, 1, where=(labels_slice == 1),
            alpha=0.12, color=None, transform=axes[2].get_xaxis_transform(),
            label='Anomaly'
        )
        axes[3].fill_between(
            x, 0, 1, where=(labels_slice == 1),
            alpha=0.12, color=None, transform=axes[3].get_xaxis_transform(),
            label='Anomaly'
        )

    axes[3].set_ylabel('Anomaly Score'); axes[3].set_xlabel('Time Index')
    axes[3].legend(loc='upper left'); axes[3].grid(False)

    # title = f'{title_prefix} — Feature {feature_idx} (pos="{select_pos}")'
    # fig.suptitle(title, fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out_path, dpi=500, bbox_inches='tight')
    plt.close()
    print(f'✅ saved: {out_path}')

# --------------------- Main --------------------- #
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config_path', type=str, default='./config/star.yaml')
    parser.add_argument('--data_name',   type=str, default='SWaT')
    parser.add_argument('--entity_id',   type=int, default=None)
    parser.add_argument('--feature_idx', type=int, default=0)
    parser.add_argument('--select_pos',  type=str, default='mid', choices=['mid','tail'])
    parser.add_argument('--start_idx',   type=int, default=0)
    parser.add_argument('--end_idx',     type=int, default=5000)
    parser.add_argument('--out_dir',     type=str, default='./visualize')
    parser.add_argument('--lr',          type=float, default=1e-3)
    parser.add_argument('--max_epoch',   type=int, default=20)
    parser.add_argument('--seed',        type=int, default=2025)
    parser.add_argument('--train_if_missing', action='store_true')
    args = parser.parse_args()

    torch.manual_seed(args.seed); torch.cuda.manual_seed(args.seed)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    cfg = YAMLParser(args.config_path)
    data_args = getattr(cfg, args.data_name, None)
    if data_args is None:
        raise KeyError(f'{args.data_name} not found in configs.')

    data_dir = None
    title_prefix = args.data_name
    if hasattr(data_args, 'range') and args.entity_id is not None:
        base_dir = data_args.data_dir
        data_dir = os.path.join(base_dir, f'{args.data_name}_{args.entity_id}')
        title_prefix = f'{args.data_name}-{args.entity_id}'
        print(f'[INFO] Use entity_id={args.entity_id}  data_dir={data_dir}')

    train_loader, val_loader, test_loader = _get_data_loaders(data_args, args.data_name, data_dir)

    model = SensitiveMamba(
        data_args.step_num_in, data_args.f_in, data_args.dim_model, cfg.head_num,
        data_args.dim_hidden_fc, data_args.encode_layer_num, 0.2
    ).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, 5, 0.5)
    trainer = sensitive_mamba.Trainer(
        model, optimizer, data_args.alpha, args.max_epoch, data_args.model_save_dir,
        scheduler, use_prob=True,
        model_save_suffix=(f'_{args.entity_id}' if args.entity_id is not None else f'{data_args.step_num_in}')
    )

    if args.train_if_missing and not os.path.exists(trainer.model_save_path):
        print('[INFO] No checkpoint found. Start quick training...')
        start = time.perf_counter(); trainer.train(train_loader, val_loader)
        print(f'[INFO] Training done in {time.perf_counter()-start:.1f}s')

    os.makedirs(args.out_dir, exist_ok=True)
    fname = f"{args.data_name}"
    if args.entity_id is not None:
        fname += f"_{args.entity_id}"
    fname += f"_f{args.feature_idx}_{args.select_pos}_{args.start_idx}_{args.end_idx}.png"
    out_path = os.path.join(args.out_dir, fname)

    plot_reconstruction(
        trainer=trainer,
        data_loader=test_loader,
        feature_idx=args.feature_idx,
        select_pos=args.select_pos,
        start_idx=args.start_idx,
        end_idx=args.end_idx,
        out_path=out_path,
        title_prefix=title_prefix
    )

if __name__ == '__main__':
    print(f"[VISUALIZE START] {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    main()
    print(f"[VISUALIZE END]   {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
