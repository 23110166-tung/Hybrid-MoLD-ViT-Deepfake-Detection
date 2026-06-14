import os
import sys
import numpy as np
import tensorflow as tf
import keras

# ====================================================================
# CẤU HÌNH HỆ THỐNG - TỐI ƯU HÓA LUỒNG CHẠY VÀ ẨN CẢNH BÁO RÁC
# ====================================================================
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
tf.get_logger().setLevel('ERROR')

options = tf.data.Options()
options.experimental_distribute.auto_shard_policy = tf.data.experimental.AutoShardPolicy.OFF

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"[SUCCESS] Đã kích hoạt Card đồ họa: {gpus}")
    except RuntimeError as e:
        print(e)

keras.mixed_precision.set_global_policy("float32")

# Nạp thư viện Pre-trained ViT và các thành phần bổ trợ của đồ án
from vit_keras import vit
from data.dataset_loader import make_datasets
from utils.visualizer import (
    plot_score_histogram, 
    _collect_scores, 
    _binary_confusion_counts, 
    _compute_basic_metrics_from_confusion,
    _roc_curve,
    _pr_curve,
    _plot_confusion_matrix,
    _plot_roc_curve,
    _plot_pr_curve
)

if hasattr(sys.stdout, "reconfigure"):
    try: sys.stdout.reconfigure(encoding="utf-8")
    except Exception: pass

def main():
    print("================================================================")
    print("   KHỞI CHẠY HỆ THỐNG KIẾN TRÚC MoLD (VISION TRANSFORMER)       ")
    print("================================================================")
    print(f"[INFO] TensorFlow Version: {tf.__version__}")

    # ==========================================
    # 1. CẤU HÌNH THAM SỐ MÔ HÌNH
    # ==========================================
    IMAGE_SIZE = 256
    NUM_CLASSES = 1          
    BATCH_SIZE = 32          
    EPOCHS = 20                  
    STEPS_PER_EPOCH_LIMIT = 300  
    SEED = 42
    LOG_DIR = "logs"
    
    DATASET_ROOT = r"C:\Users\ztung\Downloads\Vision_Transformer_Keras-master\Vision_Transformer_Keras-master\archive\real_vs_fake\real-vs-fake"
    
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs("weights", exist_ok=True)

    # ==========================================
    # 2. BỘ NẠP DỮ LIỆU (DATA LOADER COMPONENT)
    # ==========================================
    print("\n[BƯỚC 1] Đang nạp dữ liệu từ các tập độc lập (Train / Valid / Test)...")
    train_ds, val_ds, test_ds = make_datasets(
        dataset_root=DATASET_ROOT,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        seed=SEED,
    )
    
    if train_ds is not None: 
        train_ds = train_ds.with_options(options).prefetch(buffer_size=1)
    if val_ds is not None: 
        val_ds = val_ds.with_options(options).prefetch(buffer_size=1)
    if test_ds is not None: 
        test_ds = test_ds.with_options(options).prefetch(buffer_size=1)

    # ===================================================================
    # 3. KHỞI TẠO MÔ HÌNH MoLD (CHẮT LỌC ĐA TẦNG & MLP HEAD CHUẨN SLIDE)
    # ===================================================================
    print("\n[BƯỚC 2] Đang thiết lập cấu trúc MoLD dựa trên Pre-trained ViT-B16...")
    
    # Nạp mạng nền tảng ViT-B16 học sẵn trên ImageNet, đóng băng trọng số trích xuất
    vit_backbone = vit.vit_b16(
        image_size=IMAGE_SIZE,
        activation='linear',
        pretrained=r"weights\ViT-B_16_imagenet21k+imagenet2012.npz",
        include_top=False,
        pretrained_top=False
    )
    vit_backbone.trainable = False 

    # Thiết lập luồng đồ thị Functional mã hóa cấu trúc MoLD
    inputs = keras.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3), name="input_image")
    
    # [TIỀN XỬ LÝ]: Chuẩn hóa dải màu đưa về [0.0, 1.0] bám sát mục 2 - Page 4 của Slide
    x_preprocessed = keras.layers.Rescaling(1.0 / 255.0, name="pixel_rescaling_0_1")(inputs)
    
    # Tiến hành rút các tầng mạng trung gian (Layer 1, Layer 6, Layer 12) ra khỏi Backbone
    try:
        block_1_out = vit_backbone.get_layer("TransformerBlock_0").output   # Kết quả đầu ra Layer 1
        block_6_out = vit_backbone.get_layer("TransformerBlock_5").output   # Kết quả đầu ra Layer 6
        block_12_out = vit_backbone.get_layer("TransformerBlock_11").output # Kết quả đầu ra Layer 12
    except Exception:
        # Cơ chế dự phòng tự động dò tìm nếu phiên bản đặt tên layer của thư viện có thay đổi
        transformer_blocks = [l for l in vit_backbone.layers if "block" in l.name.lower() or "transformer" in l.name.lower()]
        block_1_out = transformer_blocks[0].output
        block_6_out = transformer_blocks[5].output
        block_12_out = transformer_blocks[11].output

    # Đóng gói đồ thị trích xuất các đầu ra trung gian kết nối với luồng ảnh đầu vào
    extractor_model = keras.Model(inputs=vit_backbone.input, outputs=[block_1_out, block_6_out, block_12_out])
    b1, b6, b12 = extractor_model(x_preprocessed)

    # Trích xuất riêng Vector CLS Token (nằm cố định tại vị trí index 0 của chuỗi tokens) từ mỗi tầng
    cls_1 = keras.layers.Lambda(lambda t: t[:, 0], name="cls_token_layer_1")(b1)
    cls_6 = keras.layers.Lambda(lambda t: t[:, 0], name="cls_token_layer_6")(b6)
    cls_12 = keras.layers.Lambda(lambda t: t[:, 0], name="cls_token_layer_12")(b12)

    # STAGE 3: MoLD INNOVATION - DYNAMIC INTEGRATION (TỔNG HỢP ĐẶC TRƯNG ĐA TẦNG)
    # Lấy trung gian tích hợp động tạo thành Aggregate Feature Vector (Kích thước D = 768 chuẩn Slide)
    aggregate_feature = keras.layers.Average(name="aggregate_feature_vector")([cls_1, cls_6, cls_12])

    # STAGE 4: CLASSIFICATION LAYER (MLP HEAD) - Thiết kế chuẩn sơ đồ hình vẽ Page 4
    # 1. Chuẩn hóa Vector tổng hợp thông qua Layer Normalization (LN)
    x_head = keras.layers.LayerNormalization(epsilon=1e-6, name="mold_layer_normalization")(aggregate_feature)
    
    # 2. Linear Layer 1 + Hàm kích hoạt học thuật GELU
    x_head = keras.layers.Dense(768, activation="gelu", name="mold_linear_layer_1")(x_head)
    x_head = keras.layers.Dropout(0.3)(x_head)
    
    # 3. Linear Layer 2 + Hàm kích hoạt học thuật GELU
    x_head = keras.layers.Dense(768, activation="gelu", name="mold_linear_layer_2")(x_head)
    x_head = keras.layers.Dropout(0.3)(x_head)
    
    # 4. Final Linear Layer + Hàm kích hoạt Sigmoid đưa ra xác suất phân loại nhị phân (Real/Fake)
    outputs = keras.layers.Dense(NUM_CLASSES, activation="sigmoid", name="probability_output")(x_head)
    
    # Đóng gói thành mô hình MoLD Pipeline hoàn chỉnh
    model = keras.Model(inputs=inputs, outputs=outputs, name="MoLD_VisionTransformer_Pipeline")

    # Biên dịch mô hình MoLD
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-4),
        loss=keras.losses.BinaryCrossentropy(),
        metrics=[
            keras.metrics.BinaryAccuracy(name="accuracy"),
            keras.metrics.AUC(name="auc"),
        ],
    )

    monitor_metric = "val_loss" if val_ds is not None else "loss"
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor=monitor_metric, patience=10, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(filepath=os.path.join("weights", "best.weights.h5"), save_best_only=True, save_weights_only=True, monitor=monitor_metric, mode="min"),
        tf.keras.callbacks.ReduceLROnPlateau(monitor=monitor_metric, factor=0.2, patience=3, min_delta=1e-4, min_lr=1e-7, verbose=1)
    ]

    # ==========================================
    # 4. TIẾN TRÌNH HUÂN LUYỆN (TRAINING PIPELINE)
    # ==========================================
    print("\n[BƯỚC 3] Kích hoạt tiến trình huấn luyện mô hình MoLD...")
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        steps_per_epoch=STEPS_PER_EPOCH_LIMIT,
        callbacks=callbacks,
        validation_steps=20, 
        verbose=2            
    )

    out_model_path = os.path.join(LOG_DIR, "vit_real_vs_fake.keras")
    model.save(out_model_path)
    print(f"\n[SUCCESS] Đã đóng gói và lưu mô hình hoàn chỉnh tại: {out_model_path}")

    # ==========================================
    # 5. ĐÁNH GIÁ VÀ XUẤT ĐỒ THỊ (EVALUATION)
    # ==========================================
    if test_ds is not None:
        print("\n[BƯỚC 4] Đang tiến hành đánh giá khách quan trên tập dữ liệu ẩn (Test Split)...")
        model.evaluate(test_ds)

        print("\n[BƯỚC 5] Thu thập dữ liệu dự đoán và kết xuất các biểu đồ học thuật...")
        scores, labels = _collect_scores(model, test_ds, max_batches=200)
        
        y_true = np.array(labels, dtype=np.int32).flatten()
        y_score = np.array(scores, dtype=np.float32).flatten()

        real_scores = y_score[y_true == 1].tolist()
        fake_scores = y_score[y_true == 0].tolist()
        hist_out_path = os.path.join(LOG_DIR, "score_histogram.png")
        plot_score_histogram(
            real_scores=real_scores,
            fake_scores=fake_scores,
            output_path=hist_out_path,
            title=f"Score Histogram Distribution (n={len(scores)})"
        )

        tn, fp, fn, tp = _binary_confusion_counts(y_true.tolist(), y_score.tolist(), threshold=0.5)
        m = _compute_basic_metrics_from_confusion(tn, fp, fn, tp)

        print("\n========================================================")
        print("      📊 KẾT QUẢ CẬP NHẬT CHÍNH XÁC (MỚI NHẤT) 📊")
        print("========================================================")
        print(f" * Ma trận nhầm lẫn: TN={m['tn']} | FP={m['fp']} | FN={m['fn']} | TP={m['tp']}")
        print(f" * Độ chính xác (Accuracy):  {m['accuracy']:.4f}")
        print(f" * Độ chính xác dự đoán (Precision): {m['precision']:.4f}")
        print(f" * Độ thu hồi / Nhạy (Recall):       {m['recall']:.4f}")
        print(f" * Chỉ số F1-Score:          {m['f1']:.4f}")
        print("========================================================")

        cm_path = os.path.join(LOG_DIR, "confusion_matrix_test.png")
        _plot_confusion_matrix(tn=tn, fp=fp, fn=fn, tp=tp, output_path=cm_path, title="Confusion Matrix (Test Split)")

        fpr, tpr, _, roc_auc = _roc_curve(y_true, y_score)
        roc_path = os.path.join(LOG_DIR, "roc_curve_test.png")
        _plot_roc_curve(fpr, tpr, roc_auc, roc_path, title="ROC Curve (Test Split)")

        recall_vals, precision_vals, _, pr_auc = _pr_curve(y_true, y_score)
        pr_path = os.path.join(LOG_DIR, "pr_curve_test.png")
        _plot_pr_curve(recall_vals, precision_vals, pr_auc, pr_path, title="Precision-Recall Curve (Test Split)")
        
        print(f"\n[INFO] Toàn bộ file ảnh đồ thị báo cáo (.png) đã được lưu gọn gàng tại thư mục: /{LOG_DIR}")

if __name__ == "__main__":
    main()