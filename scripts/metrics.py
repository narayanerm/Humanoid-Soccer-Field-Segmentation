from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
import cv2
import matplotlib.pyplot as plt


CLASS_NAMES = ('background', 'field')


@dataclass
class EpochStats:
    loss_train: float
    loss_val: float
    iou_val: float
    seconds: float


def confusion_matrix(pred: np.ndarray, target: np.ndarray, num_classes: int) -> np.ndarray:
    mask = (target >= 0) & (target < num_classes)
    idx = num_classes * target[mask].astype(np.int64) + pred[mask].astype(np.int64)
    bincount = np.bincount(idx, minlength=num_classes * num_classes)
    return bincount.reshape(num_classes, num_classes)


def per_class_metrics(cm: np.ndarray) -> dict:
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    tn = cm.sum() - (tp + fp + fn)
    iou = tp / np.clip(tp + fp + fn, 1, None)
    dice = 2 * tp / np.clip(2 * tp + fp + fn, 1, None)
    precision = tp / np.clip(tp + fp, 1, None)
    recall = tp / np.clip(tp + fn, 1, None)
    accuracy = (tp + tn) / np.clip(cm.sum(), 1, None)
    pixel_acc = tp.sum() / np.clip(cm.sum(), 1, None)
    return dict(iou=iou, dice=dice, precision=precision, recall=recall,
                accuracy=accuracy, pixel_acc=float(pixel_acc),
                miou=float(iou.mean()), mdice=float(dice.mean()))


def boundary_f_score(pred: np.ndarray, target: np.ndarray, tolerance_px: int = 2) -> float:
    pred_u8 = pred.astype(np.uint8)
    tgt_u8 = target.astype(np.uint8)
    pred_edge = cv2.Canny(pred_u8 * 255, 50, 150) > 0
    tgt_edge = cv2.Canny(tgt_u8 * 255, 50, 150) > 0
    if not pred_edge.any() and not tgt_edge.any():
        return 1.0
    if not pred_edge.any() or not tgt_edge.any():
        return 0.0
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tolerance_px + 1, 2 * tolerance_px + 1))
    tgt_dil = cv2.dilate(tgt_edge.astype(np.uint8), kernel) > 0
    pred_dil = cv2.dilate(pred_edge.astype(np.uint8), kernel) > 0
    precision = (pred_edge & tgt_dil).sum() / max(1, pred_edge.sum())
    recall = (tgt_edge & pred_dil).sum() / max(1, tgt_edge.sum())
    if precision + recall == 0:
        return 0.0
    return float(2 * precision * recall / (precision + recall))


@torch.no_grad()
def evaluate(model, loader, device, num_classes: int = 2) -> dict:
    model.eval()
    cm_total = np.zeros((num_classes, num_classes), dtype=np.int64)
    per_image_iou = []
    bf1, bf2, bf3 = [], [], []
    all_probs, all_targets = [], []
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        logits = model(xb)
        probs = torch.softmax(logits.float(), dim=1)
        pred = probs.argmax(1).cpu().numpy()
        tgt = yb.numpy()
        for p, t, prob in zip(pred, tgt, probs.cpu().numpy()):
            cm_total += confusion_matrix(p, t, num_classes)
            inter = ((p == 1) & (t == 1)).sum()
            union = ((p == 1) | (t == 1)).sum()
            per_image_iou.append(inter / union if union > 0 else 1.0)
            bf1.append(boundary_f_score(p, t, 1))
            bf2.append(boundary_f_score(p, t, 2))
            bf3.append(boundary_f_score(p, t, 3))
            all_probs.append(prob[1].ravel())
            all_targets.append((t == 1).astype(np.uint8).ravel())
    stats = per_class_metrics(cm_total)
    stats['confusion'] = cm_total
    stats['per_image_iou'] = np.asarray(per_image_iou)
    stats['bf_score'] = dict(tol1=float(np.mean(bf1)), tol2=float(np.mean(bf2)), tol3=float(np.mean(bf3)))
    stats['probs'] = np.concatenate(all_probs)
    stats['targets'] = np.concatenate(all_targets)
    return stats


def _pr_curve(probs: np.ndarray, targets: np.ndarray, n_thresh: int = 101):
    th = np.linspace(0, 1, n_thresh)
    pos = targets == 1
    n_pos = pos.sum()
    precisions = np.zeros_like(th)
    recalls = np.zeros_like(th)
    for i, t in enumerate(th):
        pr = probs >= t
        tp = (pr & pos).sum()
        fp = (pr & ~pos).sum()
        precisions[i] = tp / max(1, tp + fp)
        recalls[i] = tp / max(1, n_pos)
    return th, precisions, recalls


def _roc_curve(probs: np.ndarray, targets: np.ndarray, n_thresh: int = 101):
    th = np.linspace(0, 1, n_thresh)
    pos = targets == 1
    neg = ~pos
    n_pos = pos.sum()
    n_neg = neg.sum()
    tpr = np.zeros_like(th)
    fpr = np.zeros_like(th)
    for i, t in enumerate(th):
        pr = probs >= t
        tpr[i] = (pr & pos).sum() / max(1, n_pos)
        fpr[i] = (pr & neg).sum() / max(1, n_neg)
    return fpr, tpr


def print_summary(stats: dict, class_names: Sequence[str] = CLASS_NAMES) -> None:
    print(f"Pixel accuracy : {stats['pixel_acc']:.4f}")
    print(f"mean IoU       : {stats['miou']:.4f}")
    print(f"mean Dice      : {stats['mdice']:.4f}")
    print(f"BF@1/2/3 px    : {stats['bf_score']['tol1']:.3f} / "
          f"{stats['bf_score']['tol2']:.3f} / {stats['bf_score']['tol3']:.3f}")
    print(f"{'class':<12} {'IoU':>7} {'Dice':>7} {'Prec':>7} {'Rec':>7} {'Acc':>7}")
    for i, name in enumerate(class_names):
        print(f"{name:<12} {stats['iou'][i]:>7.4f} {stats['dice'][i]:>7.4f} "
              f"{stats['precision'][i]:>7.4f} {stats['recall'][i]:>7.4f} {stats['accuracy'][i]:>7.4f}")


def plot_history(history, out_path=None):
    xs = [h['epoch'] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
    ax[0].plot(xs, [h['train_loss'] for h in history], label='train')
    ax[0].plot(xs, [h['val_loss']   for h in history], label='val')
    ax[0].set_xlabel('epoch'); ax[0].set_ylabel('loss'); ax[0].set_title('Loss'); ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[1].plot(xs, [h['val_iou'] for h in history], color='C2')
    ax[1].set_xlabel('epoch'); ax[1].set_ylabel('IoU'); ax[1].set_title('Validation IoU (field)'); ax[1].grid(alpha=0.3)
    fig.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=120, bbox_inches='tight')
    plt.show()


def plot_evaluation(stats: dict, class_names: Sequence[str] = CLASS_NAMES, out_path=None):
    cm = stats['confusion']
    cm_norm = cm / np.clip(cm.sum(axis=1, keepdims=True), 1, None)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))

    ax = axes[0, 0]
    im = ax.imshow(cm_norm, cmap='Blues', vmin=0, vmax=1)
    ax.set_xticks(range(len(class_names))); ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names); ax.set_yticklabels(class_names)
    ax.set_xlabel('predicted'); ax.set_ylabel('target'); ax.set_title('Confusion (row-normalized)')
    for i in range(cm_norm.shape[0]):
        for j in range(cm_norm.shape[1]):
            ax.text(j, i, f"{cm_norm[i, j]:.2f}", ha='center', va='center',
                    color='white' if cm_norm[i, j] > 0.5 else 'black')
    plt.colorbar(im, ax=ax, fraction=0.045)

    ax = axes[0, 1]
    width = 0.18
    x = np.arange(len(class_names))
    for k, key in enumerate(('iou', 'dice', 'precision', 'recall')):
        ax.bar(x + (k - 1.5) * width, stats[key], width, label=key)
    ax.set_xticks(x); ax.set_xticklabels(class_names)
    ax.set_ylim(0, 1.05); ax.set_title('Per-class metrics'); ax.legend(fontsize=8); ax.grid(alpha=0.3, axis='y')

    ax = axes[0, 2]
    ax.hist(stats['per_image_iou'], bins=20, color='C2', edgecolor='k')
    ax.set_xlabel('IoU (field)'); ax.set_ylabel('# images')
    ax.set_title(f"Per-image IoU (median={np.median(stats['per_image_iou']):.3f})"); ax.grid(alpha=0.3)

    th, prec, rec = _pr_curve(stats['probs'], stats['targets'])
    ax = axes[1, 0]
    ax.plot(rec, prec)
    ap = -np.trapz(prec, rec)
    ax.set_xlabel('recall'); ax.set_ylabel('precision'); ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.set_title(f'PR curve (AP={ap:.3f})'); ax.grid(alpha=0.3)

    fpr, tpr = _roc_curve(stats['probs'], stats['targets'])
    ax = axes[1, 1]
    ax.plot(fpr, tpr)
    auc = -np.trapz(tpr, fpr)
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.4)
    ax.set_xlabel('FPR'); ax.set_ylabel('TPR'); ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.set_title(f'ROC (AUC={auc:.3f})'); ax.grid(alpha=0.3)

    ax = axes[1, 2]
    bf = stats['bf_score']
    tols = [1, 2, 3]
    ax.bar(tols, [bf['tol1'], bf['tol2'], bf['tol3']], color='C4')
    ax.set_xticks(tols); ax.set_xlabel('tolerance (px)'); ax.set_ylabel('BF score')
    ax.set_ylim(0, 1.05); ax.set_title('Boundary F-score'); ax.grid(alpha=0.3, axis='y')

    fig.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=120, bbox_inches='tight')
    plt.show()
    return dict(ap=float(ap), auc=float(auc))
