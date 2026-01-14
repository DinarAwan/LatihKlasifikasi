from ultralytics import YOLO

# Muat model dasar KLASIFIKASI (bukan deteksi)
# yolo11n-cls.pt (atau yolov8n-cls.pt)
model = YOLO('yolo11n-cls.pt') 

# Mulai training klasifikasi!
print("Memulai training model klasifikasi ekspresi...")
results = model.train(
    data='dataset_ekspresi',  # Path ke folder utama dataset Anda
    epochs=50,                   # 50-100 epochs
    imgsz=64,                    # Gambar ekspresi biasanya kecil (64x64)
    name='latihan_ekspresi_saya'
)

print("Training klasifikasi selesai!")