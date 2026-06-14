import os
import shutil
import random
from tqdm import tqdm

def shrink_dir(src_dir, dst_dir, target_count):
    """Trích xuất ngẫu nhiên một số lượng ảnh nhất định từ thư mục gốc sang thư mục mới"""
    if not os.path.exists(src_dir):
        print(f"[WARNING] Không tìm thấy thư mục gốc: {src_dir}")
        return
        
    os.makedirs(dst_dir, exist_ok=True)
    
    # Lấy danh sách toàn bộ file ảnh
    all_files = [f for f in os.listdir(src_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    # Tính toán số lượng ảnh thực tế cần lấy
    actual_target = min(target_count, len(all_files))
    print(f" -> Đang xử lý {os.path.basename(src_dir)}: Lọc {actual_target} từ {len(all_files)} ảnh.")
    
    # Lấy ngẫu nhiên không trùng lặp
    selected_files = random.sample(all_files, actual_target)
    
    # Copy ảnh sang thư mục rút gọn mới
    for file_name in tqdm(selected_files, desc=f"Copying to {os.path.basename(dst_dir)}"):
        src_path = os.path.join(src_dir, file_name)
        dst_path = os.path.join(dst_dir, file_name)
        shutil.copy(src_path, dst_path)

def main():
    # 📂 1. ĐƯỜNG DẪN BỘ DỮ LIỆU GỐC (140K ảnh)
    # Thay đổi đường dẫn này trỏ đến thư mục 'real-vs-fake' hiện tại của bạn
    ORIGINAL_DATASET = r"C:\Users\ztung\Downloads\Vision_Transformer_Keras-master\Vision_Transformer_Keras-master\archive\real_vs_fake\real-vs-fake"
    
    # 📂 2. ĐƯỜNG DẪN THƯ MỤC RÚT GỌN MỚI (Sẽ chứa ~40K ảnh)
    SHRINK_DATASET = r"C:\Users\ztung\Downloads\Vision_Transformer_Keras-master\Vision_Transformer_Keras-master\archive\real_vs_fake_40k"

    print("====================================================")
    print(" ✂️ TIẾN TRÌNH RÚT GỌN BỘ DỮ LIỆU XUỐNG 40K ✂️")
    print("====================================================")
    
    # Định nghĩa chỉ tiêu phân phối đều 40K ảnh dựa trên tỉ lệ chuẩn (Train: 70%, Val: 15%, Test: 15%)
    # Đảm bảo mỗi lớp Real và Fake nhận một nửa số lượng để cân bằng 50-50
    split_config = {
        "train": {"real": 14000, "fake": 14000},  # Tổng Train = 28,000 ảnh
        "valid": {"real": 3000,  "fake": 3000},   # Tổng Valid = 6,000 ảnh
        "test":  {"real": 3000,  "fake": 3000}    # Tổng Test  = 6,000 ảnh
    }                                              # 🎯 TỔNG CỘNG TOÀN BỘ = 40,000 ảnh
    
    for split in ["train", "valid", "test"]:
        for label in ["real", "fake"]:
            src_folder = os.path.join(ORIGINAL_DATASET, split, label)
            dst_folder = os.path.join(SHRINK_DATASET, split, label)
            
            target = split_config[split][label]
            shrink_dir(src_folder, dst_folder, target)
            
    print("\n[SUCCESS] Hoàn thành! Bộ dữ liệu cân bằng 40K ảnh mới đã sẵn sàng tại:")
    print(SHRINK_DATASET)

if __name__ == "__main__":
    random.seed(42) # Giữ seed cố định để có thể tái lặp kết quả
    main()