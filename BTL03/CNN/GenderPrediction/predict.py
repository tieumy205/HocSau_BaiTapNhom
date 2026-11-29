from pathlib import Path
import sys
import torch
from PIL import Image
from dataset import CLASS_NAMES, val_transform
from model import GenderCNN

# 1. DUONG DAN
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "gender_cnn_final.pth"

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# 2. KHOI TAO VA LOAD MODEL
model = GenderCNN().to(device)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )
)

model.eval()

# 3. NHAP DUONG DAN ANH
if len(sys.argv) >= 2:
    image_path = Path(sys.argv[1])
else:
    image_path = Path(input("Nhap duong dan anh: ").strip().strip('"'))

# 4. KIEM TRA ANH
if not image_path.exists():
    print("Khong tim thay anh:", image_path)
    sys.exit(1)

# 5. DOC VA TIEN XU LY ANH
try:
    with Image.open(image_path) as image:
        image = image.convert("RGB")
        image = val_transform(image)
except Exception as error:
    print("Khong the doc anh:", error)
    sys.exit(1)

image = image.unsqueeze(0).to(device)

# 6. DU DOAN
with torch.no_grad():
    outputs = model(image)
    probabilities = torch.softmax(outputs, dim=1)

    confidence, predicted_class = torch.max(
        probabilities, dim=1
    )

# 7. HIEN THI KET QUA
label = CLASS_NAMES[predicted_class.item()]

print("\n===== KET QUA DU DOAN =====")
print("Ten anh:", image_path.name)
print("Nhan du doan:", label)
print(f"Do tin cay cua mo hinh: {confidence.item() * 100:.2f}%")