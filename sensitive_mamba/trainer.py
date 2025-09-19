import os
import numpy as np
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

from torch.optim import Optimizer
from typing import Tuple
from .model import SensitiveMamba
from scipy.stats import iqr
from collections import OrderedDict
from utils import EarlyStop, Logger
from base import ADTrainer, get_best_threshold, adjust_predicts
from base.metrics import *
from sklearn.metrics import roc_auc_score

class Trainer(ADTrainer):
    def __init__(self, model, optimizer, alpha, max_epoch, model_save_dir,
                 scheduler=None, use_prob=True, model_save_suffix=''):
        self.model: SensitiveMamba = model
        self.optimizer: Optimizer = optimizer
        self.alpha: float = alpha
        self.max_epoch: int = max_epoch
        self.scheduler = scheduler
        self.device = next(model.parameters()).device
        self.early_stop = EarlyStop(tol_num=10, min_is_best=True)
        self.metrics = ('precision', 'recall', 'f1')
        self._mse_loss = nn.MSELoss(reduction='none')
        self._use_prob = use_prob

        self.beta = 0.5
        self.gamma = 1

        if not os.path.exists(model_save_dir):
            os.makedirs(model_save_dir)

        self.logger = Logger().get_logger(
            str(model), os.path.join(model_save_dir, f'log_{model.__class__.__name__}{model_save_suffix}.txt'))

        self.model_save_name = f'{model.__class__.__name__}{model_save_suffix}.pkl'
        self.model_save_path: str = os.path.join(model_save_dir, self.model_save_name)

        self.loss_keys = ('rec', 'prob')

    def _show_param_nums(self):
        params_num = 0
        for p in filter(lambda p: p.requires_grad, self.model.parameters()):
            params_num += np.prod(p.size())
        self.logger.info('Trainable params num: {}'.format(params_num))

    def _show_flops(self, example_input=None, input_shape=None, use_custom_ops=True, macs_to_flops=True):
        """
        Print FLOPs with the logger.
        - example_input: a real batch tensor (recommended), e.g., next(iter(val_loader)).to(self.device)
        - input_shape: if example_input is None, create a dummy tensor with shape (B, T, D)
        - use_custom_ops: use approximate counters for custom ops like Mamba
        - macs_to_flops: whether to report FLOPs as 2x the MACs returned by thop
        """
        # prepare logger
        logger = getattr(self, "logger", None)
        if logger is None:
            import logging
            logger = logging.getLogger("Trainer")
            if not logger.handlers:
                logging.basicConfig(level=logging.INFO)

        # prepare thop
        try:
            from thop import profile, clever_format
        except Exception:
            logger.info("[FLOPs] thop is not installed: please `pip install thop` to use this feature.")
            return None

        # prepare input tensor
        if example_input is None:
            if input_shape is None or len(input_shape) != 3:
                logger.info("[FLOPs] Please provide example_input or input_shape=(B, T, D).")
                return None
            B, T, D = input_shape
            example_input = torch.randn(B, T, D, device=self.device, dtype=torch.float32)

        x = example_input
        self.model.eval()

        # approximate counters for custom ops (e.g., Mamba)
        custom_ops = {}
        if use_custom_ops:
            try:
                from mamba_ssm import Mamba
                def count_mamba(m, inputs, outputs):
                    # Approximate MACs formula (tune if needed)
                    xin = inputs[0]
                    if isinstance(xin, (tuple, list)):
                        xin = xin[0]
                    B_, T_, D_ = xin.shape
                    d_state = getattr(m, "d_state", 16)
                    d_conv  = getattr(m, "d_conv", 2)
                    macs = B_ * T_ * (D_ * D_ + D_ * d_state + D_ * d_conv)
                    m.total_ops += torch.DoubleTensor([macs])
                custom_ops[Mamba] = count_mamba
            except Exception:
                pass

        # profile
        try:
            macs, params = profile(self.model, inputs=(x,), custom_ops=custom_ops, verbose=False)
            flops = macs * 2 if macs_to_flops else macs
            per_sample = flops / x.size(0)

            flops_str, params_str, per_sample_str = clever_format([flops, params, per_sample], "%.3f")
            mode_note = "(MACs×2→FLOPs)" if macs_to_flops else "(raw from tool)"
            logger.info(f"[FLOPs] input={tuple(x.shape)} | Params={params_str} | "
                        f"FLOPs(total)={flops_str} | FLOPs/sample={per_sample_str} {mode_note}")
            return {"FLOPs_total": flops, "Params": params, "FLOPs_per_sample": per_sample}
        except Exception as e:
            logger.info(f"[FLOPs] profiling failed: {repr(e)}")
            return None

    def show_metric_results(self, preds, preds_adjust, labels, prefix='Test'):
        temp_prefix = ('Before PA', 'After PA')
        for i, pred_result in enumerate((preds, preds_adjust)):
            test_results = self.get_metric_results(pred_result, labels, self.metrics)
            log_info = f'{prefix}\t{temp_prefix[i]}\t'
            for metric_name, ret in zip(self.metrics, test_results):
                log_info += '{}:\t{:.4f}\t'.format(metric_name, ret)
            self.logger.info(log_info)
        
        auc = roc_auc_score(labels, preds)
        auc_adj = roc_auc_score(labels, preds_adjust)
        print(f"📈 AUC          = {auc:.4f}")
        print(f"📈 AUC (adjust) = {auc_adj:.4f}")

    # TS2Vec-style random cropping (aligned overlap)
    def augment_time_series(self, x, temporal_unit=0, use_mask=False, mask_ratio=0.0):
        # x: [B, T, D]  (may be on CPU; move to the right device here)
        x = x.to(self.device)
        B, T, D = x.shape

        # 1) sample crop length (variable length)
        min_l = 2 ** (temporal_unit + 1)
        crop_l = int(torch.randint(low=min_l, high=T + 1, size=(1,), device=x.device).item())

        # 2) reference and slack intervals
        crop_left  = int(torch.randint(0, T - crop_l + 1, (1,), device=x.device).item())
        crop_right = crop_left + crop_l

        crop_eleft  = int(torch.randint(0, crop_left + 1, (1,), device=x.device).item())
        crop_eright = int(torch.randint(low=crop_right, high=T + 1, size=(1,), device=x.device).item())

        # 3) per-batch shift (generate on GPU!)
        offset_low  = -crop_eleft
        offset_high = T - crop_eright
        # Note: high is exclusive → +1
        crop_offset = torch.randint(low=offset_low, high=offset_high + 1, size=(B,), device=x.device, dtype=torch.long)

        def take_rows(x, starts, length):
            # x: [B, T, D], starts: [B] (long, same device), length: int
            # build index tensor on the same device/dtype
            idx = torch.arange(length, device=x.device, dtype=torch.long).unsqueeze(0)  # [1, L]
            idx = idx + starts.unsqueeze(1)                                            # [B, L]
            # clamp safely to valid range
            idx = idx.clamp_(0, x.size(1) - 1)
            return x.gather(dim=1, index=idx.unsqueeze(-1).expand(-1, -1, x.size(2)))  # [B, L, D]

        # 4) create two aligned views
        v1 = take_rows(x, crop_offset + torch.as_tensor(crop_eleft, device=x.device, dtype=torch.long),
                       crop_right - crop_eleft)
        v2 = take_rows(x, crop_offset + torch.as_tensor(crop_left,  device=x.device, dtype=torch.long),
                       crop_eright - crop_left)

        # align to the same length crop_l
        v1 = v1[:, -crop_l:, :]
        v2 = v2[:, : crop_l, :]

        # (optional) temporal masking; also on GPU and with long indices
        if use_mask and mask_ratio > 0:
            mlen = max(1, int(crop_l * mask_ratio))
            mstart = torch.randint(0, crop_l - mlen + 1, (B,), device=x.device, dtype=torch.long)
            # lightly mask one view
            for b in range(B):
                v2[b, mstart[b]:mstart[b] + mlen, :] = 0

        return v1, v2

    def instance_contrastive_loss(self, h1, h2):
        B, T, D = h1.size()
        if B == 1:
            return h1.new_tensor(0.)

        # 2B x T x D -> T x 2B x D
        z = torch.cat([h1, h2], dim=0).transpose(0, 1)   # T x 2B x D

        # T x 2B x 2B (similarity across batch at each time step)
        sim = torch.matmul(z, z.transpose(1, 2))

        # remove diagonal (exclude self-similarity) by combining lower/upper triangles
        logits = torch.tril(sim, diagonal=-1)[:, :, :-1]  # T x 2B x (2B-1)
        logits += torch.triu(sim, diagonal=1)[:, :, 1:]   # T x 2B x (2B-1)

        # softmax then negative log-likelihood
        logits = -F.log_softmax(logits, dim=-1)          # T x 2B x (2B-1)

        # select positives (TS2Vec indexing)
        i = torch.arange(B, device=h1.device)
        loss = (logits[:, i, B + i - 1].mean() + logits[:, B + i, i].mean()) / 2
        return loss

    def temporal_contrastive_loss(self, h1, h2):
        B, T, D = h1.size()
        if T == 1:
            return h1.new_tensor(0.)

        # B x 2T x D
        z = torch.cat([h1, h2], dim=1)

        # B x 2T x 2T (similarity across time steps within each batch element)
        sim = torch.matmul(z, z.transpose(1, 2))

        # remove diagonal (exclude self-similarity)
        logits = torch.tril(sim, diagonal=-1)[:, :, :-1]  # B x 2T x (2T-1)
        logits += torch.triu(sim, diagonal=1)[:, :, 1:]   # B x 2T x (2T-1)

        logits = -F.log_softmax(logits, dim=-1)           # B x 2T x (2T-1)

        # select positives (TS2Vec indexing)
        t = torch.arange(T, device=h1.device)
        loss = (logits[:, t, T + t - 1].mean() + logits[:, T + t, t].mean()) / 2
        return loss

    def hierarchical_contrastive_loss(self, h1, h2, alpha: float = 0.5, temporal_unit: int = 0):
        """
        alpha: weight for instance-level vs. temporal-level loss (same meaning as in TS2Vec)
        temporal_unit: enable temporal loss starting from this depth level
        """
        z1, z2 = h1, h2
        loss = z1.new_tensor(0.)
        d = 0

        # iterate while temporal length > 1 (halve by max-pooling each step)
        while z1.size(1) > 1:
            if alpha != 0:
                loss = loss + alpha * self.instance_contrastive_loss(z1, z2)
            if d >= temporal_unit and (1 - alpha) != 0:
                loss = loss + (1 - alpha) * self.temporal_contrastive_loss(z1, z2)

            d += 1
            # temporal max-pooling (kernel=2)
            z1 = F.max_pool1d(z1.transpose(1, 2), kernel_size=2).transpose(1, 2)
            z2 = F.max_pool1d(z2.transpose(1, 2), kernel_size=2).transpose(1, 2)

        # at the final length=1 stage, apply instance loss once more (as in the original)
        if z1.size(1) == 1:
            if alpha != 0:
                loss = loss + alpha * self.instance_contrastive_loss(z1, z2)
            d += 1

        return loss / d

    def loss_func(self, x_hat, x, log_var_recip, h=None, h_aug1=None, h_aug2=None, with_weight=True):
        rec_loss = self._mse_loss(x_hat, x)

        sigma_loss = rec_loss * log_var_recip.exp() - log_var_recip
        if with_weight:
            var = (-log_var_recip).exp().detach()
            mean_var = var.mean(dim=0, keepdim=True) ** self.alpha
            weighted_loss = (var * sigma_loss / mean_var).mean()
        else:
            weighted_loss = sigma_loss.mean()

        total_loss = weighted_loss

        # Hierarchical Contrastive loss phase
        contrastive = torch.tensor(0.0, device=x.device)
        if h_aug1 is not None and h_aug2 is not None:
            contrastive = self.hierarchical_contrastive_loss(
                h_aug1, h_aug2
            )

        total_loss += self.gamma * contrastive

        return rec_loss.mean(), total_loss, contrastive

    def train_one_epoch(self, data_loader, epoch):
            loss_dict = OrderedDict(**{k: 0 for k in self.loss_keys})
            iter_times = []

            # reset peak memory stats at the start of each epoch
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(self.device)

            for og in data_loader:
                start_time = time.time()  # record start time

                og = og.type(torch.float32).to(self.device)
                # With Contrastive Learning
                # augmentation for contrastive learning
                x_1, x_2 = self.augment_time_series(og)
                # encode original and augmented views
                rec, log_var_recip, h = self.model(og, return_rep=True)
                # TS2Vec-style contrastive learning
                _, _, h_aug1 = self.model(x_1, return_rep=True)
                _, _, h_aug2 = self.model(x_2, return_rep=True)

                rec_loss, prob_loss, cl_loss = self.loss_func(
                    rec, og, log_var_recip,
                    h=h, h_aug1=h_aug1, h_aug2=h_aug2
                )

                # # Without Contrastive Learning
                # # encode original
                # rec, log_var_recip = self.model(og, return_rep=False)
                # rec_loss, prob_loss, cl_loss = self.loss_func(
                #     rec, og, log_var_recip
                # )

                for k, v in zip(loss_dict, (rec_loss, prob_loss)):
                    loss_dict[k] += v.item()

                loss = prob_loss if self._use_prob else rec_loss
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                end_time = time.time()
                iter_times.append((end_time - start_time) * 1000.0)  # store in milliseconds

            # average iteration time per epoch
            avg_iter_time = np.mean(iter_times)

            # GPU memory (MB & GB)
            gpu_mem_mb, gpu_mem_gb = 0, 0
            if torch.cuda.is_available():
                gpu_mem_mb = torch.cuda.max_memory_allocated(self.device) / (1024 ** 2)
                gpu_mem_gb = torch.cuda.max_memory_allocated(self.device) / (1024 ** 3)

            # log
            self.logger.info(f"[Epoch {epoch}] Avg Training Time per Iter: {avg_iter_time:.2f} ms/iter")
            self.logger.info(f"[Epoch {epoch}] GPU Memory Usage (peak): {gpu_mem_mb:.2f} MB ({gpu_mem_gb:.2f} GB)")

            for k in loss_dict:
                loss_dict[k] /= len(data_loader)
            return loss_dict

    @torch.no_grad()
    def evaluate(self, data_loader):
        self.model.eval()
        loss_dict = OrderedDict(**{k: 0 for k in self.loss_keys})
        for og in data_loader:
            og = og.type(torch.float32).to(self.device)
            
            rec, log_var_recip = self.model(og)
            rec_loss, prob_loss, _ = self.loss_func(rec, og, log_var_recip, with_weight=False)

            for k, v in zip(loss_dict, (rec_loss, prob_loss)):
                loss_dict[k] += v.item()

        for k in loss_dict:
            loss_dict[k] /= len(data_loader)

        return loss_dict

    def train(self, train_data_loader, eval_data_loader):
        min_loss_valid = float('inf')
        key = self.loss_keys[int(self._use_prob)]

        for epoch in range(1, self.max_epoch + 1):
            
            self.model.train()
            loss_dict_train = self.train_one_epoch(train_data_loader, epoch)
            loss_dict_val = self.evaluate(eval_data_loader)

            if loss_dict_val[key] < min_loss_valid:
                min_loss_valid = loss_dict_val[key]
                torch.save(self.model.state_dict(), self.model_save_path)

            log_msg = 'Epoch {:02}/{:02}\tTrain:'.format(epoch, self.max_epoch)
            for k, v in loss_dict_train.items():
                log_msg += '\t{}:{:.6f}'.format(k, v)
            log_msg += '\tValid:'
            for k, v in loss_dict_val.items():
                log_msg += '\t{}:{:.6f}'.format(k, v)
            self.logger.info(log_msg)

            if self.early_stop.reach_stop_criteria(loss_dict_val[key]):
                break

            if self.scheduler:
                self.scheduler.step()
        self.logger.info('Training is over...')
        

    @torch.no_grad()
    def _get_anomaly_score(self, data_loader, load_state=True, select_pos='mid'):
        assert select_pos in ('mid', 'tail')
        if load_state:
            self.model.load_state_dict(torch.load(self.model_save_path))
        self.model.eval()

        errors, labels = [], []
        recons_all, inputs_all = [], []
        for og, label in data_loader:
            og = og.type(torch.float32).to(self.device)
            
            rec, log_var_recip = self.model(og)

            anomaly_score = self._mse_loss(rec, og)
            if self._use_prob:
                anomaly_score = anomaly_score * log_var_recip.exp() - log_var_recip
            
            pos = og.size(1) // 2 if select_pos == 'mid' else og.size(1) - 1
            errors.append(anomaly_score[:, pos])
            labels.append(label[:, pos])
            recons_all.append(rec[:, pos].detach().cpu())
            inputs_all.append(og[:, pos].detach().cpu())

        errors = torch.cat(errors, dim=0).cpu().numpy()
        labels = torch.cat(labels, dim=0).cpu().numpy()

        ## Visualization Code
        recons_all = torch.cat(recons_all, dim=0).numpy()
        inputs_all = torch.cat(inputs_all, dim=0).numpy()
        save_dir = os.path.dirname(self.model_save_path)
        plot_save_path = os.path.join(save_dir, f"reconstruction_vs_gt_pos{pos}.png")

        num_features = inputs_all.shape[1]
        rows = num_features
        cols = 2  # Left: GT/Rec, Right: Error

        fig, axes = plt.subplots(rows, cols, figsize=(14, rows * 2), sharex=True)

        for f in range(num_features):
            # ax_left: GT vs Rec
            ax_left = axes[f, 0] if rows > 1 else axes[0]
            ax_left.plot(inputs_all[:, f], label='GT', color='tab:blue', linewidth=1.0)
            ax_left.plot(recons_all[:, f], label='Rec', color='tab:orange', linewidth=1.0)
            ax_left.set_ylabel(f'F{f}')
            ax_left.grid(True)
            if f == 0:
                ax_left.legend(loc='upper right', fontsize='small')

            # ax_right: Error
            ax_right = axes[f, 1] if rows > 1 else axes[1]
            ax_right.plot(errors[:, f], label='Err', color='red', linewidth=1.0)
            ax_right.set_ylabel(f'F{f}')
            ax_right.grid(True)
            if f == 0:
                ax_right.set_title('Anomaly Score')

        # set_xlabel
        axes[-1, 0].set_xlabel('Sample Index')
        axes[-1, 1].set_xlabel('Sample Index')

        # suptitle + savefig
        fig.suptitle(f'Reconstruction + Error View at Time Index {pos}', fontsize=14)
        fig.tight_layout(rect=[0, 0, 1, 0.97])
        plt.savefig(plot_save_path)
        plt.close()

        print(f"✅ GT/Rec + Error dual-column subplot saved at: {plot_save_path}")

        return errors, labels

    def test(self, data_loader, ignore_dims=None, select_pos='mid'):
        errors, labels = self._get_anomaly_score(data_loader, True, select_pos)
        labels = labels.astype(int)
        preds, preds_adjust = self.get_pred_results(errors, labels, ignore_dims)
        self.show_metric_results(preds, preds_adjust, labels)
        self.plot_preds_with_fn_full(preds, preds_adjust, labels) # For Visualization

        f1 = get_f1(preds, labels)
        f1_adj = get_f1(preds_adjust, labels)
        auc = roc_auc_score(labels, preds)
        auc_adj = roc_auc_score(labels, preds_adjust)

        print(f"📊 F1           = {f1:.4f}")
        print(f"📊 F1 (adjust)  = {f1_adj:.4f}")
        print(f"📈 AUC          = {auc:.4f}")
        print(f"📈 AUC (adjust) = {auc_adj:.4f}")

        print("Length of preds:", len(preds))
        print("Length of labels:", len(labels))

        return np.stack((preds, preds_adjust, labels), axis=0)

    def get_pred_results(self, errors: np.ndarray, labels: np.ndarray, ignore_dims=None):
        # Normalization
        median, iqr_ = np.median(errors, axis=0), iqr(errors, axis=0)
        errors = (errors - median) / (iqr_ + 1e-9)

        if ignore_dims:
            errors[:, ignore_dims] = 0
        final_errors = errors.max(axis=1)

        thr, _ = get_best_threshold(final_errors, labels, adjust=False)
        print(f"Threshold: {thr}")
        preds = (final_errors >= thr).astype(int)

        thr_adjust, _ = get_best_threshold(final_errors, labels, adjust=True)
        print(f"Threshold Adjusted: {thr_adjust}")
        preds_adjust = (final_errors >= thr_adjust).astype(int)
        preds_adjust = adjust_predicts(preds_adjust, labels)

        return preds, preds_adjust

    # Visualization code for false negatives
    def plot_preds_with_fn_full(self, preds, preds_adjust, labels):
        preds = np.array(preds)
        preds_adjust = np.array(preds_adjust)
        labels = np.array(labels)
        save_dir = os.path.dirname(self.model_save_path)
        plot_save_path = os.path.join(save_dir, f"fn_visualize.png")

        x = np.arange(len(labels))

        fig, axes = plt.subplots(2, 2, figsize=(20, 6), sharex=True, gridspec_kw={'height_ratios': [1, 1]})

        for col, (pred, title) in enumerate(zip([preds, preds_adjust], ['Raw Prediction', 'Adjusted Prediction'])):
            # (0, col): Predicted label vs Ground truth
            axes[0, col].plot(x, pred, label='Prediction', color='blue', alpha=0.7)
            fn_mask = (labels == 1) & (pred == 0)
            axes[0, col].fill_between(x, 0, 1, where=fn_mask, color='orange', alpha=0.3,
                                      transform=axes[0, col].get_xaxis_transform(), label='False Negative')
            axes[0, col].set_title(title)
            axes[0, col].legend()
            axes[0, col].grid(True)

            # (1, col): Ground truth + False negative
            axes[1, col].plot(x, labels, label='Ground Truth', color='red', alpha=0.5)
            axes[1, col].set_xlabel("Time Index")
            axes[1, col].grid(True)
            if col == 0:
                axes[1, col].set_ylabel("Label Only")
            axes[1, col].legend()

        plt.tight_layout()
        plt.savefig(plot_save_path)
        plt.close()
        print(f"✅ False negative visualization saved to: {plot_save_path}")
