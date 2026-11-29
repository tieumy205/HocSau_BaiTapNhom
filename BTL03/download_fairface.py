from pathlib import Path
from datasets import load_dataset
# Duong dan luu du lieu
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "CNN" / "GenderPrediction" / "data"
# So anh toi da cho moi nhan
TARGET_PER_CLASS = 300
# Gioi han so mau duoc quet
MAX_SAMPLES_TO_SCAN = 20000
# Ma nhan trong FairFace
LABELS = {
    0: "Male",
    1: "Female"
}
# Tao thu muc Male va Female
for folder in LABELS.values():
    (DATA_DIR / folder).mkdir(parents=True, exist_ok=True)
# Dem so anh da luu
counts = {
    0: 0,
    1: 0
}
print("Dang ket noi FairFace...")
ds = load_dataset(
    "HuggingFaceM4/FairFace",
    "0.25",
    split="train",
    streaming=True
)
print("Bat dau thu thap anh...")
print("Chi lay nhom tuoi tu 20 tro len.")
iterator = iter(ds)
scanned = 0
while scanned < MAX_SAMPLES_TO_SCAN:
    if all(counts[label] >= TARGET_PER_CLASS for label in LABELS):
        break
    try:
        item = next(iterator)
    except StopIteration:
        print("Dataset da doc het.")
        break
    except Exception as e:
        print("Loi khi doc du lieu:", e)
        break
    scanned += 1
    age = item["age"]
    gender = item["gender"]
    # Bo qua nhom tuoi duoi 20
    if age < 3:
        continue
    # Bo qua nhan khong hop le hoac da du so anh
    if gender not in LABELS:
        continue
    if counts[gender] >= TARGET_PER_CLASS:
        continue
    try:
        image = item["image"]
        # Chuyen anh sang RGB va resize 64x64
        image = image.convert("RGB")
        image = image.resize((64, 64))
        folder = LABELS[gender]
        filename = f"{folder.lower()}_{counts[gender] + 1:04d}.jpg"
        save_path = DATA_DIR / folder / filename
        image.save(save_path, "JPEG", quality=90)
        counts[gender] += 1
        print(
            f"Da luu {folder}: "
            f"{counts[gender]}/{TARGET_PER_CLASS}"
        )
    except Exception as e:
        print(f"Khong the xu ly anh mau {scanned}: {e}")
print("\n===== KET QUA =====")
print("Tong so mau da quet:", scanned)

for label, folder in LABELS.items():
    print(f"{folder}: {counts[label]} anh")
print("\nHoan tat!")
