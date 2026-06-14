import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

# ====================================================================
# 📊 BƯỚC 1: TRÍCH XUẤT LỊCH SỬ HUẤN LUYỆN (TRAINING HISTORY) - GIỮ NGUYÊN
# ====================================================================
epochs = np.arange(1, 11)
train_acc = [0.6941, 0.7157, 0.7326, 0.7607, 0.7883, 0.7926, 0.7994, 0.8098, 0.8215, 0.8127]
train_loss = [0.6967, 0.5950, 0.5396, 0.5362, 0.5080, 0.4965, 0.4499, 0.4477, 0.4383, 0.4293]
val_loss = [0.5767, 0.5559, 0.5458, 0.4967, 0.4496, 0.4483, 0.4220, 0.4125, 0.4023, 0.3982]

# ====================================================================
# 🧩 BƯỚC 2: CẬP NHẬT THÔNG SỐ TẬP TEST MỚI (CHUẨN GIỚI HẠN 4,000 ẢNH)
# ====================================================================
# Cấu hình lại ma trận nhầm lẫn dựa trên log thực tế:
# True Negative = 1459, False Positive = 561, False Negative = 194, True Positive = 1786
cm = np.array([[1459, 561],    # [TN, FP]
               [194, 1786]])   # [FN, TP]

# Cập nhật chính xác các chỉ số Precision, Recall, F1-Score từ Classification Report tập Test
metrics_data = {
    'Class': ['Real (0)', 'Fake (1)'],
    'Precision': [0.8826, 0.7610],
    'Recall': [0.7223, 0.9020],
    'F1-Score': [0.7944, 0.8255]
}

# ====================================================================
# 🎨 BƯỚC 3: KHỞI TẠO KHUNG ĐỒ THỊ BÁO CÁO (2x2 GRID)
# ====================================================================
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('🔬 MoLD-ViT MODEL TRAINING & EVALUATION REPORT (40K SUBSET)', fontsize=18, fontweight='bold', y=0.96)

# --- ĐỒ THỊ 1: Đường cong Loss (Model Loss Curve) ---
axes[0, 0].plot(epochs, train_loss, label='Train Loss', color='#1f77b4', marker='o', linewidth=2)
axes[0, 0].plot(epochs, val_loss, label='Val Loss', color='#ff7f0e', linestyle='--', marker='s', linewidth=2)
axes[0, 0].set_title('1. Training & Validation Loss', fontsize=12, fontweight='bold')
axes[0, 0].set_xlabel('Epochs')
axes[0, 0].set_ylabel('Loss Value')
axes[0, 0].set_xticks(epochs)
axes[0, 0].grid(True, linestyle=':', alpha=0.6)
axes[0, 0].legend()

# --- ĐỒ THỊ 2: Đường cong Accuracy (Model Accuracy Curve) ---
axes[0, 1].plot(epochs, train_acc, label='Train Accuracy', color='#2ca02c', marker='^', linewidth=2)
axes[0, 1].set_title('2. Model Training Accuracy Trend', fontsize=12, fontweight='bold')
axes[0, 1].set_xlabel('Epochs')
axes[0, 1].set_ylabel('Accuracy Score')
axes[0, 1].set_xticks(epochs)
axes[0, 1].grid(True, linestyle=':', alpha=0.6)
axes[0, 1].legend()

# --- ĐỒ THỊ 3: Ma trận nhầm lẫn trên tập Test cập nhật mới ---
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=axes[1, 0],
            xticklabels=['Predicted Real (0)', 'Predicted Fake (1)'],
            yticklabels=['Actual Real (0)', 'Actual Fake (1)'],
            annot_kws={'size': 14, 'weight': 'bold'})
axes[1, 0].set_title('3. Test Set Confusion Matrix (Total: 4,000 images)', fontsize=12, fontweight='bold')

# --- ĐỒ THỊ 4: Chỉ số Classification Metrics trên tập Test mới ---
df_metrics = pd.DataFrame(metrics_data)
df_melted = df_metrics.melt(id_vars='Class', var_name='Metric', value_name='Score')
sns.barplot(x='Metric', y='Score', hue='Class', data=df_melted, ax=axes[1, 1], palette='Set2')
axes[1, 1].set_ylim(0, 1.1)
axes[1, 1].set_title('4. Test Set Classification Metrics (Accuracy: 81.13%)', fontsize=12, fontweight='bold')
axes[1, 1].set_ylabel('Score')

# Hiển thị số % trên đầu các cột
for p in axes[1, 1].patches:
    if p.get_height() > 0:
        axes[1, 1].annotate(f"{p.get_height()*100:.2f}%", 
                            (p.get_x() + p.get_width() / 2., p.get_height() + 0.02),
                            ha='center', va='center', fontsize=10, fontweight='bold')

# Căn chỉnh bố cục tổng thể
plt.tight_layout()
fig.subplots_adjust(top=0.88, bottom=0.08, left=0.08, right=0.95, hspace=0.35, wspace=0.25)
plt.show()