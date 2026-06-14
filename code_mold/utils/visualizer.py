import os
import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from vit_keras import vit
def _collect_scores(model: tf.keras.Model, ds, max_batches=None):
    """Thu thập cặp (score, label) từ một bộ dữ liệu (dataset).
    - score: đầu ra sigmoid của mô hình trong khoảng [0, 1]
    - label: 0=fake, 1=real
    """
    scores = []
    labels = []
    for i, (x, y) in enumerate(ds):
        if max_batches is not None and i >= max_batches:
            break
        # Đảm bảo y có dạng phù hợp để chuyển đổi
        y_np = tf.reshape(y, [-1]).numpy().astype("int32")
        pred = model(x, training=False)
        pred_np = tf.reshape(pred, [-1]).numpy().astype("float32")
        scores.extend(pred_np.tolist())
        labels.extend(y_np.tolist())
    return scores, labels

def plot_score_histogram(real_scores, fake_scores, output_path, bins=25, title=None):
    plt.figure(figsize=(11, 6))
    if fake_scores:
        plt.hist(fake_scores, bins=bins, alpha=0.65, color="crimson", label="Fake (label=0)", edgecolor="black")
    if real_scores:
        plt.hist(real_scores, bins=bins, alpha=0.65, color="forestgreen", label="Real (label=1)", edgecolor="black")
    plt.title(title or "ViT score distribution (sigmoid output)")
    plt.xlabel("Predicted score (0→fake, 1→real)")
    plt.ylabel("Count")
    plt.xlim(-0.05, 1.05)
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.legend(loc="upper center")
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    plt.savefig(output_path, dpi=250, bbox_inches="tight")
    plt.close()

def _binary_confusion_counts(y_true: list, y_score: list, threshold: float = 0.5):
    """Tính toán ma trận nhầm lẫn nhị phân (TN, FP, FN, TP) sử dụng mảng phẳng numpy."""
    # Chuyển đổi list sang mảng numpy phẳng để tính toán chính xác
    y_true_arr = np.array(y_true, dtype=np.int32).flatten()
    y_score_arr = np.array(y_score, dtype=np.float32).flatten()
    
    # Ép ngưỡng dự đoán: Nếu xác suất > threshold (0.5) thì gán là nhãn 1 (real), ngược lại là 0 (fake)
    y_pred_arr = (y_score_arr >= threshold).astype(np.int32)
    
    # Tính toán các giá trị của Ma trận nhầm lẫn
    tp = int(np.sum((y_true_arr == 1) & (y_pred_arr == 1)))
    tn = int(np.sum((y_true_arr == 0) & (y_pred_arr == 0)))
    fp = int(np.sum((y_true_arr == 0) & (y_pred_arr == 1)))
    fn = int(np.sum((y_true_arr == 1) & (y_pred_arr == 0)))
    
    return tn, fp, fn, tp

def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den != 0 else 0.0

def _compute_basic_metrics_from_confusion(tn: int, fp: int, fn: int, tp: int):
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    accuracy = _safe_div(tp + tn, tp + tn + fp + fn)
    return {"tn": tn, "fp": fp, "fn": fn, "tp": tp, "accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1}

def _roc_curve(y_true, y_score):
    # Ép kiểu chủ động sang Numpy Array ngay khi vào hàm để triệt tiêu lỗi list
    y_true = np.asarray(y_true, dtype=np.int32).flatten()
    y_score = np.asarray(y_score, dtype=np.float32).flatten()
    
    order = np.argsort(-y_score)
    y_true_sorted = y_true[order]
    p = np.sum(y_true_sorted == 1)
    n = np.sum(y_true_sorted == 0)
    if p == 0 or n == 0:
        return np.array([0.0, 1.0]), np.array([0.0, 1.0]), None, 0.0
    tps = np.cumsum(y_true_sorted == 1)
    fps = np.cumsum(y_true_sorted == 0)
    tpr = np.concatenate([[0.0], tps / p])
    fpr = np.concatenate([[0.0], fps / n])
    return fpr, tpr, None, float(np.trapz(tpr, fpr))

def _pr_curve(y_true, y_score):
    # Ép kiểu chủ động sang Numpy Array
    y_true = np.asarray(y_true, dtype=np.int32).flatten()
    y_score = np.asarray(y_score, dtype=np.float32).flatten()
    
    order = np.argsort(-y_score)
    y_true_sorted = y_true[order]
    p = np.sum(y_true_sorted == 1)
    if p == 0:
        return np.array([0.0, 1.0]), np.array([1.0, 0.0]), None, 0.0
    tps = np.cumsum(y_true_sorted == 1)
    fps = np.cumsum(y_true_sorted == 0)
    precision = np.concatenate([[1.0], tps / (tps + fps)])
    recall = np.concatenate([[0.0], tps / p])
    return recall, precision, None, float(np.trapz(precision, recall))

def _plot_confusion_matrix(tn, fp, fn, tp, output_path, title=None):
    cm = np.array([[tn, fp], [fn, tp]], dtype=np.int64)
    plt.figure(figsize=(5.5, 5))
    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.title(title or "Confusion matrix")
    plt.colorbar()
    plt.xticks([0, 1], ["Fake(0)", "Real(1)"])
    plt.yticks([0, 1], ["Fake(0)", "Real(1)"])
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(2):
        for j in range(2):
            plt.text(j, i, format(cm[i, j], "d"), ha="center", va="center", color="white" if cm[i, j] > thresh else "black", fontsize=12)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=250, bbox_inches="tight")
    plt.close()

def _plot_roc_curve(fpr, tpr, roc_auc, output_path, title=None):
    plt.figure(figsize=(6.5, 6))
    plt.plot(fpr, tpr, color="navy", lw=2, label=f"ROC (AUC={roc_auc:.4f})")
    plt.plot([0, 1], [0, 1], color="gray", lw=1, linestyle="--")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title or "ROC curve")
    plt.grid(alpha=0.3)
    plt.legend(loc="lower right")
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=250, bbox_inches="tight")
    plt.close()

def _plot_pr_curve(recall, precision, auc_pr, output_path, title=None):
    plt.figure(figsize=(6.5, 6))
    plt.plot(recall, precision, color="darkorange", lw=2, label=f"PR (AUC={auc_pr:.4f})")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(title or "Precision-Recall curve")
    plt.grid(alpha=0.3)
    plt.legend(loc="lower left")
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=250, bbox_inches="tight")
    plt.close()