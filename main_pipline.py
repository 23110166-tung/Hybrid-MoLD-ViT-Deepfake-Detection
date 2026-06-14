import os
import sys
import numpy as np
import tensorflow as tf
import keras
from keras import layers
from keras.layers import Dense, Dropout, LayerNormalization
from keras import ops
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
# ====================================================================
# 1. CẤU HÌNH HỆ THỐNG VÀ TỐI ƯU HÓA CARD ĐỒ HỌA GPU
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
        print(f"[SUCCESS] Hệ thống kích hoạt GPU thành công: {gpus}")
    except RuntimeError as e:
        print(e)

# ====================================================================
# 2. KHỐI LUỒNG NẠP DỮ LIỆU ĐỘC LẬP
# ====================================================================
def make_datasets(dataset_root: str, image_size: int, batch_size: int, seed: int = 42):
    train_dir = os.path.join(dataset_root, "train")
    valid_dir = os.path.join(dataset_root, "valid")
    test_dir = os.path.join(dataset_root, "test")

    def preprocess_fn(images, labels):
        images = images / 255.0
        return images, labels

    train_ds = keras.utils.image_dataset_from_directory(
        train_dir, image_size=(image_size, image_size), batch_size=batch_size, label_mode="int", seed=seed, shuffle=True
    )
    
    val_ds = keras.utils.image_dataset_from_directory(
        valid_dir, image_size=(image_size, image_size), batch_size=8, label_mode="int", seed=seed, shuffle=True
    ) if os.path.isdir(valid_dir) else None
    
    test_ds = keras.utils.image_dataset_from_directory(
        test_dir, image_size=(image_size, image_size), batch_size=8, label_mode="int", seed=seed, shuffle=True
    ) if os.path.isdir(test_dir) else None

    # Tìm đoạn này trong hàm make_datasets của bạn:
    if train_ds: 
        train_ds = train_ds.map(preprocess_fn, num_parallel_calls=1).prefetch(buffer_size=1)
    if val_ds: 
        val_ds = val_ds.map(preprocess_fn, num_parallel_calls=1).prefetch(buffer_size=1)
    if test_ds: 
        test_ds = test_ds.map(preprocess_fn, num_parallel_calls=1).prefetch(buffer_size=1)

    return train_ds, val_ds, test_ds

# ====================================================================
# 3. KẾ THỪA CÁC PHÉP TOÁN TOÁN HỌC TRANSFORMER NỀN (FROM SCRATCH)
# ====================================================================
class MultiHeadSelfAttention(layers.Layer):
    def __init__(self, embed_dim, num_heads=8, **kwargs):
        super(MultiHeadSelfAttention, self).__init__(**kwargs)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.projection_dim = embed_dim // num_heads
        self.query_dense = Dense(embed_dim)
        self.key_dense = Dense(embed_dim)
        self.value_dense = Dense(embed_dim)
        self.combine_heads = Dense(embed_dim)

    def call(self, inputs):
        batch_size = tf.shape(inputs)[0]
        query = self.query_dense(inputs)
        key = self.key_dense(inputs)
        value = self.value_dense(inputs)
        
        query = tf.transpose(tf.reshape(query, (batch_size, -1, self.num_heads, self.projection_dim)), perm=[0, 2, 1, 3])
        key = tf.transpose(tf.reshape(key, (batch_size, -1, self.num_heads, self.projection_dim)), perm=[0, 2, 1, 3])
        value = tf.transpose(tf.reshape(value, (batch_size, -1, self.num_heads, self.projection_dim)), perm=[0, 2, 1, 3])
        
        score = tf.matmul(query, key, transpose_b=True)
        dim_key = tf.cast(tf.shape(key)[-1], tf.float32)
        scaled_score = score / tf.math.sqrt(dim_key)
        weights = tf.nn.softmax(scaled_score, axis=-1)
        
        output = tf.matmul(weights, value)
        output = tf.transpose(output, perm=[0, 2, 1, 3])
        output = tf.reshape(output, (batch_size, -1, self.embed_dim))
        return self.combine_heads(output)

class TransformerEncoderBlock(layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout_rate=0.1, **kwargs):
        super(TransformerEncoderBlock, self).__init__(**kwargs)
        self.att = MultiHeadSelfAttention(embed_dim, num_heads)
        self.ffn = keras.Sequential([Dense(ff_dim, activation="gelu"), Dense(embed_dim)])
        self.layernorm1 = LayerNormalization(epsilon=1e-6)
        self.layernorm2 = LayerNormalization(epsilon=1e-6)
        self.dropout1 = Dropout(dropout_rate)
        self.dropout2 = Dropout(dropout_rate)

    def call(self, inputs, training=False):
        attn_output = self.att(inputs)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(inputs + attn_output)
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        return self.layernorm2(out1 + ffn_output)

# ====================================================================
# 4. MẠNG CỔNG TÍCH HỢP THÍCH ỨNG MOLD (ADAPTIVE GATING FUSION)
# ====================================================================
class AdaptiveGatingFusion(layers.Layer):
    def __init__(self, num_taps=3, **kwargs):
        super(AdaptiveGatingFusion, self).__init__(**kwargs)
        self.num_taps = num_taps

    def build(self, input_shape):
        self.gating_weights = self.add_weight(
            name="gating_weights", shape=(self.num_taps,), initializer="ones", trainable=True
        )
        super(AdaptiveGatingFusion, self).build(input_shape)

    def call(self, inputs):
        normalized_weights = tf.nn.softmax(self.gating_weights)
        weighted_features = [inputs[i] * normalized_weights[i] for i in range(self.num_taps)]
        return tf.add_n(weighted_features)

# ====================================================================
# 5. XÂY DỰNG KIẾN TRÚC HYBRID MOLD-ViT (NẠP TRÍ TUỆ KHÔNG LỖI THƯ VIỆN)
# ====================================================================
def create_pure_mold_vit_model(image_size=256, d_model=768, num_layers=12, num_heads=12, ff_dim=1536):
    inputs = layers.Input(shape=(image_size, image_size, 3), name="input_image")
    
    # 1. Gọi ResNet50V2 làm backbone trích xuất đặc trưng ảnh thông minh
    print("🤖 [MoLD] Đang nạp mạng nền trích xuất đặc trưng ảnh thông minh...")
    backbone = keras.applications.ResNet50V2(include_top=False, weights="imagenet", input_tensor=inputs)
    backbone.trainable = False  
    
    features = backbone.output  # Tensor đầu ra có dạng: (Batch, 8, 8, 2048)
    
    # 2. Sử dụng lớp layers.Reshape chuẩn Keras thay cho tf.reshape để phẳng hóa không gian ảnh thành Patches
    # Biến đổi từ (8, 8, 2048) -> (64, 2048) tự động tính Batch
    patches = layers.Reshape((64, 2048), name="patch_flatten")(features)
    
    # 3. Chiếu đặc trưng (Projection) về chiều ẩn chuẩn ViT-Base (D = 768)
    x = Dense(d_model, name="patch_projection")(patches)
    
    # 4. Tạo bộ khởi tạo chuẩn hóa TruncatedNormal
    initializer = tf.keras.initializers.TruncatedNormal(stddev=0.02)
    
    # Tạo Class Token và Position Embedding dưới dạng Keras trainable weights
    class_emb = tf.Variable(initial_value=initializer(shape=[1, 1, d_model]), name="class_emb", trainable=True)
    pos_emb = tf.Variable(initial_value=initializer(shape=[1, 64 + 1, d_model]), name="pos_emb", trainable=True)
    
    # Sử dụng layers.Lambda để bọc các phép toán toán học phân phối tensor an toàn trên Keras 3
    def add_embeddings(inputs_tensor):
        # Lấy dynamic batch size từ tensor đầu vào bằng ops.shape thay vì tf.shape
        b_size = ops.shape(inputs_tensor)[0]
        # Phát sóng (Broadcast) class token tương thích với kích thước Batch hiện tại
        c_emb_broadcasted = ops.broadcast_to(class_emb, [b_size, 1, d_model])
        # Nối mạch (Concat) dọc theo trục sequence axis=1
        concated = ops.concatenate([c_emb_broadcasted, inputs_tensor], axis=1)
        # Cộng ma trận nhúng vị trí (Position Embedding)
        return concated + pos_emb

    # Kích hoạt tầng nhúng qua lớp Lambda bọc an toàn
    x = layers.Lambda(add_embeddings, name="vit_embedding_layer")(x)
    
    # 5. Đẩy qua chuỗi 12 tầng Transformer Encoder MoLD của bạn
    saved_taps = {}
    for i in range(num_layers):
        x = TransformerEncoderBlock(embed_dim=d_model, num_heads=num_heads, ff_dim=ff_dim, name=f"transformer_layer_{i+1}")(x)
        
        # Trích xuất chính xác cấu trúc đa phân đoạn MoLD (Layer 1, Layer 6, Layer 12) chuẩn Keras 3
        if i == 0:
            saved_taps['l1'] = layers.Lambda(lambda t: t[:, 0], name="tap_low_L1")(x)
        elif i == 5:
            saved_taps['l6'] = layers.Lambda(lambda t: t[:, 0], name="tap_mid_L6")(x)
            
    saved_taps['l12'] = layers.Lambda(lambda t: t[:, 0], name="tap_high_L12")(x)

    # Học tỷ trọng động qua mạng Cổng thích ứng MoLD 
    aggregate_feature_vector = AdaptiveGatingFusion(num_taps=3, name="adaptive_gating_fusion")([
        saved_taps['l1'], saved_taps['l6'], saved_taps['l12']
    ])
    
    # ---- KHỐI PHÂN LOẠI MLP HEAD CHUẨN ĐỒ THỊ ----
    x_head = LayerNormalization(epsilon=1e-6, name="MLP_Head_LayerNorm")(aggregate_feature_vector)
    x_head = Dense(256, name="MLP_Linear_Layer_1")(x_head)
    x_head = layers.Lambda(lambda v: tf.nn.gelu(v), name="GELU_Activation_1")(x_head)
    x_head = Dropout(0.3)(x_head)
    
    x_head = Dense(128, name="MLP_Linear_Layer_2")(x_head)
    x_head = layers.Lambda(lambda v: tf.nn.gelu(v), name="GELU_Activation_2")(x_head)
    x_head = Dropout(0.3)(x_head)
    
    outputs = Dense(2, activation='softmax', name="Final_Softmax_Output")(x_head)
    return keras.Model(inputs=inputs, outputs=outputs, name="MoLD_Hybrid_ViT")
# ====================================================================
# 6. LỚP TÍCH LŨY ĐẠO HÀM CHUẨN ĐỒ THỊ ĐỘC LẬP (GRADIENT ACCUMULATION)
# ====================================================================
class AccGradModel(keras.Model):
    def __init__(self, n_gradients, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.n_gradients = n_gradients
        self.gradient_accumulation = None
        self.step_counter = tf.Variable(0, trainable=False, dtype=tf.int32)

    def train_step(self, data):
        x, y = data
        if self.gradient_accumulation is None:
            self.gradient_accumulation = [tf.Variable(tf.zeros_like(v), trainable=False) for v in self.trainable_variables]
            
        with tf.GradientTape() as tape:
            y_pred = self(x, training=True)
            # ✅ SỬA THEO TIÊU CHUẨN KERAS 3: Dùng compute_loss thay vì compiled_loss
            loss = self.compute_loss(x=x, y=y, y_pred=y_pred)
            loss = loss / tf.cast(self.n_gradients, tf.float32)

        gradients = tape.gradient(loss, self.trainable_variables)
        for i in range(len(gradients)):
            if gradients[i] is not None:
                self.gradient_accumulation[i].assign_add(gradients[i])

        for metric in self.metrics:
            if metric.name != "loss":
                metric.update_state(y, y_pred)
            else:
                metric.update_state(loss * tf.cast(self.n_gradients, tf.float32))

        self.step_counter.assign_add(1)
        
        def apply_grads_fn():
            self.optimizer.apply_gradients(zip(self.gradient_accumulation, self.trainable_variables))
            for i in range(len(self.gradient_accumulation)):
                self.gradient_accumulation[i].assign(tf.zeros_like(self.gradient_accumulation[i]))
            return tf.constant(0)

        def do_nothing_fn():
            return tf.constant(0)

        is_accumulated = tf.equal(tf.math.mod(self.step_counter, self.n_gradients), 0)
        tf.cond(is_accumulated, apply_grads_fn, do_nothing_fn)
                
        return {m.name: m.result() for m in self.metrics}

    def test_step(self, data):
        x, y = data
        y_pred = self(x, training=False)
        loss = self.compute_loss(x=x, y=y, y_pred=y_pred)
        
        for metric in self.metrics:
            if metric.name != "loss":
                metric.update_state(y, y_pred)
            else:
                metric.update_state(loss)
                
        return {m.name: m.result() for m in self.metrics}

# ====================================================================
# 7. TIẾN TRÌNH ĐIỀU KHIỂN CHÍNH HỆ THỐNG
# ====================================================================
if __name__ == "__main__":
    # ====================================================================
    # ⚙️ 1. CẤU HÌNH ĐƯỜNG DẪN VÀ THAM SỐ SIÊU THAM SỐ (HYPERPARAMETERS)
    # ====================================================================
    DATASET_ROOT = "./archive/real_vs_fake/real-vs-fake" # Đường dẫn đến thư mục chứa 3 thư mục train, valid, test
    IMAGE_SIZE = 256
    BATCH_SIZE = 2           
    ACCUMULATION_STEPS = 8   
    
    # Cấu hình chia đều 16.000 steps (tương ứng 32k ảnh Train với Batch Size = 2) vào 20 Epochs
    TOTAL_TRAIN_STEPS = 16000  
    EPOCHS = 10  
    STEPS_PER_EPOCH_LIMIT = TOTAL_TRAIN_STEPS // EPOCHS  # Tự động tính ra đúng 800 steps/epoch
    
    # Tạo thư mục lưu trọng số nếu chưa tồn tại
    os.makedirs("weights", exist_ok=True)

    # ====================================================================
    # 📦 2. NẠP TẬP DỮ LIỆU SỬ DỤNG HÀM MAKE_DATASETS ĐÃ SỬA LỖI
    # ====================================================================
    print("📦 [MoLD] Đang nạp tập dữ liệu ảnh từ ổ cứng...")
    train_ds, val_ds, test_ds = make_datasets(DATASET_ROOT, image_size=IMAGE_SIZE, batch_size=BATCH_SIZE)

    # ====================================================================
    # 🚀 3. KHỞI TẠO MÔ HÌNH VÀ BIÊN DỊCH (COMPILE) THEO TIÊU CHUẨN KERAS 3
    # ====================================================================
    print(f"🚀 [MoLD] Khởi tạo mô hình Hybrid MoLD-ViT...")
    base_graph = create_pure_mold_vit_model(image_size=IMAGE_SIZE)
    
    # Sử dụng lớp tích lũy đạo hàm AccGradModel đã sửa lỗi compute_loss
    model = AccGradModel(
        n_gradients=ACCUMULATION_STEPS, 
        inputs=base_graph.inputs, 
        outputs=base_graph.outputs, 
        name="MoLD_ViT_40K"
    )
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=2e-5), 
        loss='sparse_categorical_crossentropy', 
        metrics=['accuracy']
    )
    
    # Cấu hình các hàm Callbacks tự động theo dõi và tối ưu khi học
    monitor_metric = "val_loss" if val_ds is not None else "loss"
    callbacks = [
        # Dừng sớm nếu val_loss không giảm sau 2 Epochs (thay vì 4)
        tf.keras.callbacks.EarlyStopping(monitor=monitor_metric, patience=2, restore_best_weights=True),
        
        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join("weights", "best_pure_mold.weights.h5"), 
            save_best_only=True, 
            save_weights_only=True, 
            monitor=monitor_metric, 
            mode="min", 
            verbose=1
        ),
        
        # Tự động giảm một nửa học vị (Learning Rate) nếu val_loss không giảm sau 1 Epoch (thay vì 2)
        tf.keras.callbacks.ReduceLROnPlateau(monitor=monitor_metric, factor=0.5, patience=1, min_lr=1e-6, verbose=1)
    ]
    
    # ====================================================================
    # 🏋️ 4. KÍCH NỔ TIẾN TRÌNH HUẤN LUYỆN (TRAINING PROCESS)
    # ====================================================================
    print("\n🏋️ [START] Kích nổ tiến trình huấn luyện MoLD-ViT bằng GPU Local...")
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        steps_per_epoch=STEPS_PER_EPOCH_LIMIT,
        callbacks=callbacks,                   
        verbose=1
    )
    print("\n✅ [SUCCESS] Quá trình huấn luyện hoàn tất chuẩn đồ án bài báo khoa học!")

    # ====================================================================
    # ♻️ 5. GIẢI PHÓNG BỘ NHỚ RÁC (RAM/VRAM) TRƯỚC KHI CHẠY TEST
    # ====================================================================
    print("🔥 Đang tiến hành dọn dẹp và giải phóng bộ nhớ Train/Val...")
    del train_ds
    if val_ds is not None:
        del val_ds
    import gc
    gc.collect()
    keras.backend.clear_session()

    # ====================================================================
    # 📊 6. ĐÁNH GIÁ VÀ IN THỐNG KÊ CHI TIẾT TẬP TEST BÍ MẬT (EVALUATION)
    # ====================================================================
    if test_ds is not None:
        print("\n🔍 [EVALUATE] Đang tiến hành đánh giá mô hình trên tập TEST (Quét toàn bộ ảnh test gốc)...")
        
        y_true = []
        y_pred_classes = []
        
        # Duyệt qua từng batch trong tập test để lấy nhãn thật và dự đoán nhãn giả
        for x_batch, y_batch in test_ds:
            preds = model.predict(x_batch, verbose=0)
            preds_idx = np.argmax(preds, axis=1)
            
            y_true.extend(y_batch.numpy())
            y_pred_classes.extend(preds_idx)
            
        y_true = np.array(y_true)
        y_pred_classes = np.array(y_pred_classes)
        
        # 📊 6.1. In báo cáo tổng quan: Precision, Recall, F1-Score cho từng class
        print("\n=================== 📊 CLASSIFICATION REPORT ===================")
        print(classification_report(y_true, y_pred_classes, target_names=["Real (0)", "Fake (1)"], digits=4))
        
        # 🧩 6.2. In Ma trận nhầm lẫn (Confusion Matrix) chi tiết để vẽ biểu đồ đồ án
        print("=================== 🧩 CONFUSION MATRIX ===================")
        cm = confusion_matrix(y_true, y_pred_classes)
        print(f"True Negative (Đoán đúng ảnh thật Real): {cm[0][0]}")
        print(f"False Positive (Ảnh thật đoán nhầm thành Fake): {cm[0][1]}")
        print(f"False Negative (Ảnh giả đoán nhầm thành Real): {cm[1][0]}")
        print(f"True Positive (Đoán đúng ảnh giả Fake): {cm[1][1]}")
        print("===========================================================")
    else:
        print("\n🚨 [WARNING] Không tìm thấy tập Test để đánh giá thống kê!")