# 🛡️ Deepfake Detection Toolkit — Cuối Kỳ Deep Learning

> **Đồ án cuối kỳ môn Deep Learning** — Phát hiện video Deepfake sử dụng bộ dữ liệu **FaceForensics++** với hai pipeline mô hình: **XceptionNet (PyTorch)** và **Hybrid MoLD-ViT (Keras/TensorFlow + PyTorch)**.

---

## 📋 Mục lục

1. [Tổng quan](#-tổng-quan)
2. [Kiến trúc mô hình](#-kiến-trúc-mô-hình)
3. [Kết quả thực nghiệm](#-kết-quả-thực-nghiệm)
4. [Cấu trúc thư mục](#-cấu-trúc-thư-mục)
5. [Cài đặt môi trường](#-cài-đặt-môi-trường)
6. [Chuẩn bị dữ liệu](#-chuẩn-bị-dữ-liệu)
7. [Huấn luyện (Training)](#-huấn-luyện-training)
8. [Đánh giá (Evaluation)](#-đánh-giá-evaluation)
9. [Demo & Inference](#-demo--inference)
10. [Workflow Kaggle](#-workflow-kaggle)
11. [Kiểm thử](#-kiểm-thử)

---

## 🔍 Tổng quan

Hệ thống phát hiện Deepfake end-to-end, được xây dựng để tái hiện benchmark **FaceForensics++ (FF++)** với mức nén **c23** (High Quality - HQ, H.264). Hệ thống phân loại ảnh/video thành **Real** (thật) hoặc **Fake** (giả mạo) bằng cách phân tích đặc trưng khuôn mặt ở cấp độ từng khung hình (frame-level).

### Bộ dữ liệu FaceForensics++

| Phương pháp giả mạo | Mô tả kỹ thuật |
|---|---|
| **Deepfakes (DF)** | Thay thế khuôn mặt bằng Autoencoder học sâu |
| **Face2Face (F2F)** | Chuyển đổi biểu cảm khuôn mặt theo thời gian thực |
| **FaceSwap (FS)** | Tráo đổi khuôn mặt bằng kỹ thuật dựng hình 3D |
| **NeuralTextures (NT)** | Chỉnh sửa kết cấu bề mặt bằng mạng nơ-ron sinh |

### Phân chia dữ liệu (actor-disjoint split: 72% / 14% / 14%)

| Tập dữ liệu | Real | Fake | Tổng |
|---|---|---|---|
| **Train** | 720 video | 720 video | 1440 video |
| **Validation** | 140 video | 140 video | 280 video |
| **Test** | 70 video / 2000 ảnh | 70 video / 2000 ảnh | 4000 ảnh |

> Tỉ lệ Real:Fake = 1:1 trên tất cả các tập — loại bỏ hoàn toàn class imbalance bias.

---

## 🧠 Kiến trúc mô hình

### 1. XceptionNet (Pipeline chính — PyTorch)

- **Backbone**: XceptionNet pre-trained trên ImageNet, fine-tuned cho bài toán Real vs. Fake.
- **Input**: Ảnh khuôn mặt crop + mở rộng biên 40%, resize **299×299**, normalize về `[-1.0, 1.0]`.
- **Face Detection**: Haar Cascade (OpenCV) để định vị và crop khuôn mặt.
- **Data Augmentation**: Random Horizontal Flip (p=0.5), Random Rotation (±10°), Color Jitter (brightness/contrast/saturation ±20%, hue ±10%).
- **Tại sao XceptionNet?** Depthwise Separable Convolutions nắm bắt tốt nhiễu tần số cao và lỗi bất thường ở vùng biên ghép mặt — đặc trưng điển hình của Deepfake.

### 2. Hybrid MoLD-ViT (Pipeline nâng cao)

- **MoLD (Multi-Layer Deepfake Detector)**: Khai thác **CLS token từ tất cả 24 tầng ẩn** của CLIP ViT-L/14, dùng gating mechanism để tổng hợp quyết định đa tầng.
- **Backbone CLIP**: `openai/clip-vit-large-patch14` (frozen), Input **224×224** chuẩn hóa CLIP.
- **Điểm đặc biệt**: Phân tích toàn bộ hierarchy của ViT thay vì chỉ dùng output cuối — phát hiện deepfake ở nhiều cấp độ trừu tượng.
- **Keras variant**: Cũng có phiên bản Hybrid MoLD-ViT huấn luyện trên Keras/TF (`best_pure_mold.weights.h5`).

---

## 📊 Kết quả thực nghiệm

Môi trường: GPU **Nvidia Tesla T4 (16GB VRAM)**, Python 3.12, PyTorch 2.2.2, thời gian ~85–110 phút/mô hình.

| Phương pháp | Accuracy | F1-Score | Precision | Recall | AUC-ROC | Epoch tốt nhất |
|---|---|---|---|---|---|---|
| **Deepfakes** | 95.25% | 0.9526 | 0.9548 | 0.9500 | 0.9700 | Epoch 4 |
| **Face2Face** | **97.12%** | **0.9712** | **0.9724** | **0.9700** | **0.9712** | Epoch 4 |
| **FaceSwap** | 96.63% | 0.9663 | 0.9651 | 0.9675 | 0.9663 | Epoch 6 |
| **NeuralTextures** | 94.50% | 0.9451 | 0.9472 | 0.9425 | 0.9450 | Epoch 1 |

> ✅ **Tất cả 4 mô hình vượt ngưỡng 94% accuracy**, Face2Face đạt cao nhất **97.12%**.

---

## 📁 Cấu trúc thư mục

```text
cuoi_ki_DL/
├── README.md                         ← File này
├── requirements.txt                  ← Dependencies đầy đủ (GPU training)
├── requirements_local.txt            ← Dependencies tối giản (chỉ inference CPU)
├── setup.py
│
├── 📂 models/                        ← Định nghĩa kiến trúc mạng
│   └── model_factory.py              ← Factory: XceptionNet, MesoNet, v.v.
│
├── 📂 datasets/                      ← Dataset loaders
│   ├── ff_dataset.py                 ← FaceForensicsDataset (face crops)
│   │                                    FaceForensicsVideoDataset (on-the-fly)
│   └── transforms.py                 ← Augmentation & preprocessing pipelines
│
├── 📂 training/                      ← Training loop
│   └── trainer.py                    ← Main trainer (early stopping, checkpointing)
│
├── 📂 evaluation/                    ← Evaluation modules
│   └── evaluate.py                   ← Frame-level & video-level evaluation
│
├── 📂 inference/                     ← Inference modules
│   ├── face_detector.py              ← Face detector wrapper (MTCNN / Haar)
│   ├── predict_image.py              ← Inference trên ảnh đơn
│   └── predict_video.py              ← Inference trên video
│
├── 📂 configs/                       ← YAML config files
│   ├── xception_c23.yaml             ← Config mặc định Xception + c23
│   └── meso_c0.yaml                  ← Config MesoNet + c0
│
├── 📂 scripts/                       ← Preprocessing scripts
├── 📂 notebooks/                     ← Jupyter notebooks thực nghiệm
│   └── Hybrid_MoLD_ViT_Notebook.ipynb
│
├── 📂 checkpoints/                   ← Trọng số mô hình (sau khi train)
│   ├── best_Deepfakes_c23.pth
│   ├── best_Face2Face_c23.pth
│   ├── best_FaceSwap_c23.pth
│   ├── best_NeuralTextures_c23.pth
│   ├── best_pure_mold.weights.h5     ← Keras MoLD-ViT weights
│   └── mold_best.pth                 ← MoLD PyTorch weights
│
├── 📂 test/                          ← Dữ liệu test cục bộ
│   └── SNGAN/                        ← Tập SNGAN (GAN-generated images)
│
├── demo_app.py                       ← Streamlit demo app (Web UI)
├── evaluate_all_models.py            ← Đánh giá tất cả 5 mô hình cùng lúc
├── evaluate_local_folder.py          ← Đánh giá trên thư mục ảnh cục bộ
├── retest_mold_pytorch.py            ← Re-test MoLD (PyTorch) trên tập SNGAN
├── retest_mold_archive.py            ← Re-test MoLD từ archive.zip
├── test_load_keras.py                ← Test nạp mô hình Keras MoLD-ViT
├── local_inference.py                ← CLI inference đơn giản
├── generate_plots.py                 ← Vẽ biểu đồ kết quả
├── FINAL_DATASET.csv                 ← Metadata dataset đã xử lý
├── bao_cao_nghien_cuu.md             ← Báo cáo thực nghiệm chi tiết
├── FaceForensics++_Implementation_Guide.md
└── KAGGLE_TRAINING_HANDOFF.md        ← Hướng dẫn huấn luyện trên Kaggle
```

---

## ⚙️ Cài đặt môi trường

### Yêu cầu hệ thống

- Python **3.10+**
- GPU NVIDIA với CUDA (khuyến nghị cho training, không bắt buộc cho inference)

### Cài đặt đầy đủ (training + inference)

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

### Dependencies chính

| Thư viện | Phiên bản | Mục đích |
|---|---|---|
| `torch` | ≥2.0.0 | Deep learning framework chính |
| `torchvision` | ≥0.15.0 | Image transforms, pretrained models |
| `timm` | ≥0.9.0 | XceptionNet pretrained weights |
| `transformers` | — | CLIP ViT-L/14 (MoLD backbone) |
| `tensorflow` | — | Keras pipeline cho Hybrid MoLD-ViT |
| `opencv-python` | ≥4.8.0 | Đọc video, Haar face detection |
| `facenet-pytorch` | ≥2.5.3 | MTCNN face detector |
| `scikit-learn` | ≥1.3.0 | Metrics: AUC, F1, confusion matrix |
| `streamlit` | — | Demo Web App |
| `pandas` | ≥2.0.0 | Xuất kết quả CSV |

### Cài đặt tối giản (chỉ local inference CPU)

```bash
pip install -r requirements_local.txt
```

---

## 📦 Chuẩn bị dữ liệu

### Cấu trúc thư mục dữ liệu FF++

```text
<DATA_ROOT>/
├── original_sequences/youtube/c23/videos/
├── manipulated_sequences/
│   ├── Deepfakes/c23/videos/
│   ├── Face2Face/c23/videos/
│   ├── FaceSwap/c23/videos/
│   └── NeuralTextures/c23/videos/
└── splits/
    ├── train.json
    ├── val.json
    └── test.json
```

> Split files chính thức: https://github.com/ondyari/FaceForensics/tree/master/dataset/splits

### Tiền xử lý (nếu tự extract face crops)

```bash
# Extract face crops từ video (MTCNN, tối đa 270 frames/video)
python -m data.extract_faces \
  --data-root /path/to/FaceForensics++ \
  --output-root /path/to/output \
  --compression c23 \
  --backend mtcnn \
  --num-frames 270

# Pipeline preprocess đầy đủ
python -m data.preprocess_videos \
  --data-root /path/to/FaceForensics++ \
  --output-root ./artifacts/preprocessed \
  --compression c23
```

> **Lưu ý**: Nếu training trên Kaggle với `use_video_dataset: true`, bước extract **không cần thiết** — script tự extract on-the-fly trong lúc train.

---

## 🚀 Huấn luyện (Training)

### Huấn luyện XceptionNet (PyTorch)

```bash
# Khuyến nghị chạy Deepfakes trước
python -m training.trainer \
  --config configs/xception_c23.yaml \
  --data-root /path/to/FaceForensics++ \
  --manipulation Deepfakes \
  --compression c23

# Train các phương pháp khác
python -m training.trainer --config configs/xception_c23.yaml --manipulation Face2Face
python -m training.trainer --config configs/xception_c23.yaml --manipulation FaceSwap
python -m training.trainer --config configs/xception_c23.yaml --manipulation NeuralTextures
```

### Cấu hình siêu tham số (Hyperparameters)

| Tham số | Giá trị | Ghi chú |
|---|---|---|
| Batch Size | 16 | Tối ưu cho GPU T4 16GB |
| Learning Rate | 0.0002 | Adam optimizer |
| Epochs | 10 | Đủ hội tụ với dữ liệu đã preprocess |
| Input Size | 299×299 | Chuẩn XceptionNet |
| Optimizer | Adam | Adaptive learning rate |
| Loss Function | Cross Entropy | Binary classification |

### Checkpoint được lưu tự động

```text
checkpoints/
├── best_<manipulation>_c23.pth      # Epoch có val_acc cao nhất
└── latest_<manipulation>_c23.pth    # Epoch cuối cùng
```

---

## 📈 Đánh giá (Evaluation)

### Đánh giá một mô hình (XceptionNet)

```bash
python -m evaluation.evaluate \
  --checkpoint checkpoints/best_Deepfakes_c23.pth \
  --data-root /path/to/FaceForensics++ \
  --model xception \
  --manipulation Deepfakes \
  --compression c23
```

### Đánh giá đồng thời tất cả 5 mô hình

Chạy cả 4 mô hình XceptionNet (PyTorch) lẫn Hybrid MoLD-ViT (Keras):

```bash
python evaluate_all_models.py \
  --data-dir /path/to/test/real_vs_fake \
  --limit 150 \
  --output-dir evaluation_results
```

Kết quả xuất ra: `evaluation_results/ORIGINAL_TEST_150_predictions.csv`

### Re-test MoLD PyTorch trên tập SNGAN

```bash
# Sửa DATA_ROOT trong file retest_mold_pytorch.py trước khi chạy
python retest_mold_pytorch.py
```

Script tự động:
1. Tải CLIP ViT-L/14 từ HuggingFace
2. Nạp `checkpoints/mold_best.pth`
3. Trích xuất CLS token từ 24 tầng ẩn của ViT
4. Xuất kết quả ra `retest_mold_sgan_results.json`

### Đánh giá trên thư mục ảnh tùy ý

```bash
python evaluate_local_folder.py --data-dir /path/to/images
```

---

## 🖥️ Demo & Inference

### Streamlit Demo App (Web UI)

```bash
streamlit run demo_app.py
```

Trình duyệt mở tại `http://localhost:8501` với giao diện Dark Mode, hỗ trợ:
- Upload ảnh hoặc video
- Chọn mô hình (Xception × 4 + MoLD-ViT)
- Hiển thị kết quả Real/Fake với confidence score

### CLI Inference đơn giản (CPU hoạt động tốt)

```bash
# Inference trên video
python local_inference.py checkpoints/best_Deepfakes_c23.pth /path/to/video.mp4

# Inference trên ảnh đơn
python -m inference.predict_image \
  --checkpoint checkpoints/best_Deepfakes_c23.pth \
  --input /path/to/image.jpg

# Inference trên video (chi tiết)
python -m inference.predict_video \
  --checkpoint checkpoints/best_Deepfakes_c23.pth \
  --input /path/to/video.mp4
```

---

## ☁️ Workflow Kaggle

Dành cho trường hợp cần GPU mạnh hơn (Kaggle cung cấp T4 miễn phí):

```text
1. Upload FF++ dataset lên Kaggle (private dataset: ffpp-c23-full)
2. Upload codebase lên Kaggle (private dataset: ffpp-training-code)
3. Tạo Kaggle Notebook — GPU T4 + Internet: On
4. Cài dependencies: pip install timm facenet-pytorch scikit-learn ...
5. Copy code vào /kaggle/working và tạo config Kaggle
6. Chạy training: python -m training.trainer --config ... --device cuda
7. Download best_*.pth về máy vào thư mục checkpoints/
8. Chạy local inference bằng: python local_inference.py checkpoints/best_*.pth
```

> Chi tiết đầy đủ step-by-step xem tại [KAGGLE_TRAINING_HANDOFF.md](KAGGLE_TRAINING_HANDOFF.md)

**Lưu ý quan trọng về config Kaggle** (`use_video_dataset: true`):
- Không cần extract face crops trước — script tự làm on-the-fly
- Batch size 16 an toàn; giảm xuống 8 nếu GPU OOM
- Khuyến nghị: `Deepfakes + c23` trước, sau đó mới train các phương pháp còn lại

---

## 🧪 Kiểm thử

```bash
# Chạy toàn bộ test suite
pytest

# Smoke test cú pháp (không cần dependency nặng)
python -m compileall .
```

---

## ⚠️ Lưu ý quan trọng

**Label convention** (quan trọng khi so sánh kết quả giữa hai pipeline):
- Pipeline **XceptionNet**: `FAKE=0, REAL=1`
- Pipeline **MoLD PyTorch**: `REAL=0, FAKE=1`

**Hardcoded paths**: File `retest_mold_pytorch.py` có hardcode `DATA_ROOT` trỏ tới máy cục bộ — nhớ sửa lại trước khi chạy.

**Windows & DataLoader**: Lỗi đa luồng trên Windows tự động được xử lý (`num_workers=0` khi chạy CPU trong `retest_mold_pytorch.py`).

---

## 📄 Tài liệu thêm

| File | Mô tả |
|---|---|
| [bao_cao_nghien_cuu.md](bao_cao_nghien_cuu.md) | Báo cáo thực nghiệm chi tiết: preprocessing, training, kết quả, phân tích thống kê |
| [FaceForensics++_Implementation_Guide.md](FaceForensics++_Implementation_Guide.md) | Hướng dẫn triển khai đầy đủ theo paper gốc |
| [KAGGLE_TRAINING_HANDOFF.md](KAGGLE_TRAINING_HANDOFF.md) | Hướng dẫn step-by-step train trên Kaggle GPU |
