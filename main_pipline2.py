import os
import sys
import numpy as np
import tensorflow as tf
import keras
from keras import layers
from keras.layers import Dense, Dropout, LayerNormalization
from keras import ops
from sklearn.metrics import classification_report, confusion_matrix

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
# 5. XÂY DỰNG KIẾN TRÚC HYBRID MOLD-ViT
# ====================================================================
def create_pure_mold_vit_model(image_size=256, d_model=768, num_layers=12, num_heads=12, ff_dim=1536):
    inputs = layers.Input(shape=(image_size, image_size, 3), name="input_image")
    
    print("🤖 [MoLD] Đang nạp mạng nền trích xuất đặc trưng ảnh thông minh...")
    backbone = keras.applications.ResNet50V2(include_top=False, weights="imagenet", input_tensor=inputs)
    backbone.trainable = False  
    
    features = backbone.output  
    patches = layers.Reshape((64, 2048), name="patch_flatten")(features)
    x = Dense(d_model, name="patch_projection")(patches)
    
    initializer = tf.keras.initializers.TruncatedNormal(stddev=0.02)
    class_emb = tf.Variable(initial_value=initializer(shape=[1, 1, d_model]), name="class_emb", trainable=True)
    pos_emb = tf.Variable(initial_value=initializer(shape=[1, 64 + 1, d_model]), name="pos_emb", trainable=True)
    
    def add_embeddings(inputs_tensor):
        b_size = ops.shape(inputs_tensor)[0]
        c_emb_broadcasted = ops.broadcast_to(class_emb, [b_size, 1, d_model])
        concated = ops.concatenate([c_emb_broadcasted, inputs_tensor], axis=1)
        return concated + pos_emb

    x = layers.Lambda(add_embeddings, name="vit_embedding_layer")(x)
    
    saved_taps = {}
    for i in range(num_layers):
        x = TransformerEncoderBlock(embed_dim=d_model, num_heads=num_heads, ff_dim=ff_dim, name=f"transformer_layer_{i+1}")(x)
        if i == 0:
            saved_taps['l1'] = layers.Lambda(lambda t: t[:, 0], name="tap_low_L1")(x)
        elif i == 5:
            saved_taps['l6'] = layers.Lambda(lambda t: t[:, 0], name="tap_mid_L6")(x)
            
    saved_taps['l12'] = layers.Lambda(lambda t: t[:, 0], name="tap_high_L12")(x)

    aggregate_feature_vector = AdaptiveGatingFusion(num_taps=3, name="adaptive_gating_fusion")([
        saved_taps['l1'], saved_taps['l6'], saved_taps['l12']
    ])
    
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
# 6. LỚP TÍCH LŨY ĐẠO HÀM GRADIENT ACCUMULATION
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
    DATASET_ROOT = "./archive/real_vs_fake/real-vs-fake" 
    IMAGE_SIZE = 256
    BATCH_SIZE = 2           
    ACCUMULATION_STEPS = 8   
    
    TOTAL_TRAIN_STEPS = 16000  
    EPOCHS = 10  
    STEPS_PER_EPOCH_LIMIT = TOTAL_TRAIN_STEPS // EPOCHS  
    
    os.makedirs("weights", exist_ok=True)

    print("📦 [MoLD] Đang nạp tập dữ liệu ảnh từ ổ cứng...")
    train_ds, val_ds, test_ds = make_datasets(DATASET_ROOT, image_size=IMAGE_SIZE, batch_size=BATCH_SIZE)

    print(f"🚀 [MoLD] Khởi tạo mô hình Hybrid MoLD-ViT...")
    base_graph = create_pure_mold_vit_model(image_size=IMAGE_SIZE)
    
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
    
    # ----------------------------------------------------------------
    # ⚙️ THAY ĐỔI 1: KHÓA TRÂN VÀ NẠP LẠI TRỌNG SỐ ĐÃ HUẤN LUYỆN (32K ẢNH)
    # ----------------------------------------------------------------
    print("\n🔄 [MoLD] Đang tiến hành nạp lại trọng số tối ưu từ checkpoint...")
    PATH_TO_WEIGHTS = os.path.join("weights", "best_pure_mold.weights.h5")
    if os.path.exists(PATH_TO_WEIGHTS):
        model.load_weights(PATH_TO_WEIGHTS)
        print("✅ Đã nạp thành công bộ trọng số ứng với 32k ảnh Train!")
    else:
        print(f"❌ Không tìm thấy file trọng số tại {PATH_TO_WEIGHTS}! Hãy kiểm tra lại.")
        sys.exit()

    # ----------------------------------------------------------------
    # ⚙️ THAY ĐỔI 2: ĐÁNH GIÁ TẬP VALIDATION GIỚI HẠN ĐÚNG 4.000 ẢNH
    # ----------------------------------------------------------------
    if val_ds is not None:
        print("\n🔍 [EVALUATE] Đang đánh giá mô hình trên tập VALIDATION giới hạn (4000 ảnh)...")
        y_true_val = []
        y_pred_val = []
        MAX_VAL_IMAGES = 4000  
        val_count = 0
        
        for x_batch, y_batch in val_ds:
            if val_count >= MAX_VAL_IMAGES:
                break
            preds = model.predict(x_batch, verbose=0)
            preds_idx = np.argmax(preds, axis=1)
            y_true_val.extend(y_batch.numpy())
            y_pred_val.extend(preds_idx)
            val_count += len(y_batch)
            
        print("\n=================== 📊 VALIDATION REPORT (4000 ảnh) ===================")
        print(classification_report(np.array(y_true_val), np.array(y_pred_val), target_names=["Real (0)", "Fake (1)"], digits=4))
        print("=======================================================================")

    # ----------------------------------------------------------------
    # ⚙️ THAY ĐỔI 3: ĐÁNH GIÁ TẬP TEST GIỚI HẠN ĐÚNG 4.000 ẢNH
    # ----------------------------------------------------------------
    if test_ds is not None:
        print("\n🔍 [EVALUATE] Đang đánh giá mô hình trên tập TEST giới hạn (4000 ảnh)...")
        y_true_test = []
        y_pred_test = []
        MAX_TEST_IMAGES = 4000  
        test_count = 0
        
        for x_batch, y_batch in test_ds:
            if test_count >= MAX_TEST_IMAGES:
                break
            preds = model.predict(x_batch, verbose=0)
            preds_idx = np.argmax(preds, axis=1)
            y_true_test.extend(y_batch.numpy())
            y_pred_test.extend(preds_idx)
            test_count += len(y_batch)
            
        y_true_test = np.array(y_true_test)
        y_pred_test = np.array(y_pred_test)
        
        print("\n=================== 📊 CLASSIFICATION REPORT (4000 ảnh) ===================")
        print(classification_report(y_true_test, y_pred_test, target_names=["Real (0)", "Fake (1)"], digits=4))
        
        print("=================== 🧩 CONFUSION MATRIX ===================")
        cm = confusion_matrix(y_true_test, y_pred_test)
        print(f"True Negative (Đoán đúng ảnh thật Real): {cm[0][0]}")
        print(f"False Positive (Ảnh thật đoán nhầm thành Fake): {cm[0][1]}")
        print(f"False Negative (Ảnh giả đoán nhầm thành Real): {cm[1][0]}")
        print(f"True Positive (Đoán đúng ảnh giả Fake): {cm[1][1]}")
        print("===========================================================")
    else:
        print("\n🚨 [WARNING] Không tìm thấy tập Test để đánh giá!")