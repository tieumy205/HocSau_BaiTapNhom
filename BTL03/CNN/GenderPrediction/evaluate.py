from pathlib import Path
import torch
from dataset import create_dataloaders, CLASS_NAMES
from model import GenderCNN

# 1. DUONG DAN VA THIET BI
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "gender_cnn_final.pth"

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# 2. LOAD DU LIEU
_, val_loader = create_dataloaders(batch_size=16)

# 3. LOAD MO HINH
model = GenderCNN().to(device)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )
)

model.eval()

# 4. KHOI TAO CONFUSION MATRIX
confusion_matrix = torch.zeros(
    2, 2, dtype=torch.int64
)

# 5. DU DOAN
with torch.no_grad():
    for images, labels in val_loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        predictions = torch.argmax(outputs, dim=1)

        for true_label, predicted_label in zip(
            labels, predictions
        ):
            confusion_matrix[
                true_label.item(),
                predicted_label.item()
            ] += 1

# 6. TINH CAC CHI SO
total = confusion_matrix.sum().item()
correct = confusion_matrix.diag().sum().item()

print("===== KET QUA DANH GIA CNN =====")
print(f"Tong so anh: {total}")
print(f"So anh du doan dung: {correct}")
print(f"So anh du doan sai: {total - correct}")
print(f"Accuracy: {correct / total * 100:.2f}%")

print("\nConfusion Matrix:")
print("Hang: Nhan thuc te")
print("Cot: Nhan du doan")
print(confusion_matrix)

# 7. PRECISION, RECALL, F1-SCORE
print("\n===== CHI SO THEO TUNG LOP =====")

for i, class_name in enumerate(CLASS_NAMES):

    true_positive = confusion_matrix[i, i].item()

    false_positive = (
        confusion_matrix[:, i].sum().item()
        - true_positive
    )

    false_negative = (
        confusion_matrix[i, :].sum().item()
        - true_positive
    )

    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive > 0
        else 0
    )

    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative > 0
        else 0
    )

    f1_score = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0
    )

    print(f"\n{class_name}:")
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall:    {recall * 100:.2f}%")
    print(f"F1-score:  {f1_score * 100:.2f}%")