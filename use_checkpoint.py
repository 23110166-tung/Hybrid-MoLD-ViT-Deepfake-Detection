import os
import sys
import numpy as np
import tensorflow as tf
import keras

# Import chính xác các hàm dựng mô hình từ file main của bạn
from main_pipline import create_pure_mold_vit_model, AccGradModel

# ====================================================================
# 🚀 KHỞI TẠO HỆ THỐNG VÀ TỐI ƯU HÓA CARD ĐỒ HỌA GPU (ĐỒNG BỘ FILE CHÍNH)
# ====================================================================
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
tf.get_logger().setLevel('ERROR')

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"[SUCCESS] Hệ thống kích hoạt GPU thành công!")
    except RuntimeError as e:
        print(e)

# ==========================================
# 🧱 BƯỚC 1: KHỞI TẠO LẠI ĐÚNG CẤU TRÚC MÔ HÌNH (ĐỒNG BỘ 40K)
# ==========================================
IMAGE_SIZE = 256             
ACCUMULATION_STEPS = 8       

print("🧱 Đang khởi tạo lại cấu trúc nền mạng Hybrid MoLD-ViT...")
base_graph = create_pure_mold_vit_model(image_size=IMAGE_SIZE)

# Tên mạng được đổi thành MoLD_ViT_40K cho đồng nhất với đồ án 40k mẫu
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
print("✅ Bước 1: Khởi tạo lại cấu trúc mô hình thành công!")

# ==========================================
# 💾 BƯỚC 2: NẠP TRỌNG SỐ TỪ CHECKPOINT (.weights.h5)
# ==========================================
checkpoint_path = r"C:\Users\ztung\Downloads\Vision_Transformer_Keras-master\Vision_Transformer_Keras-master\weights\best_pure_mold.weights.h5"

if os.path.exists(checkpoint_path):
    # Khởi chạy một batch giả lập để Keras xây dựng cấu trúc tầng trước khi nạp
    dummy_input = tf.zeros((1, IMAGE_SIZE, IMAGE_SIZE, 3))
    _ = model(dummy_input, training=False)
    
    # Tiến hành nạp trọng số tối ưu
    model.load_weights(checkpoint_path)
    print("✅ Bước 2: Đã đổ bộ thành công trọng số tối ưu từ checkpoint vào khung mạng!")
else:
    print(f"❌ Lỗi: Không tìm thấy file checkpoint tại đường dẫn: {checkpoint_path}")
    sys.exit()

# ==========================================
# 🔮 BƯỚC 3: SỬ DỤNG MÔ HÌNH ĐỂ DỰ ĐOÁN 1 ẢNH BẤT KỲ (INFERENCE)
# ==========================================
print("\n🚀 Mô hình đã sẵn sàng hoạt động!")

def predict_single_image(image_path):
    if not os.path.exists(image_path):
        print(f"❌ Không tìm thấy ảnh tại: {image_path}")
        return

    # 1. Đọc ảnh và tiền xử lý chuẩn hóa y hệt lúc train
    img = keras.utils.load_img(image_path, target_size=(IMAGE_SIZE, IMAGE_SIZE))
    img_array = keras.utils.img_to_array(img)
    img_array = img_array / 255.0  # Chuẩn hóa về [0, 1]
    img_array = np.expand_dims(img_array, axis=0)  # Tạo chiều batch (1, 256, 256, 3)

    # 2. Đưa vào mô hình dự đoán
    predictions = model.predict(img_array, verbose=0)
    score = predictions[0]
    predicted_class = np.argmax(score)
    
    class_names = ["Real (Ảnh Thật)", "Fake (Ảnh Giả AI)"]
    print(f"\n🔍 KẾT QUẢ PHÂN TÍCH ẢNH '{os.path.basename(image_path)}':")
    print(f"  [+] Nhãn dự đoán: {class_names[predicted_class]}")
    print(f"  [+] Độ tự tin (Confidence): {score[predicted_class]*100:.2f}%")

# --- Thử nghiệm dự đoán ---
# Bạn chỉ cần thay đường dẫn ảnh demo của bạn tại đây để kiểm tra trực quan
path_to_demo_image = r"C:\Users\ztung\Downloads\khuon-mat-do-ai-tao-ra-2.jpg"
predict_single_image(path_to_demo_image)