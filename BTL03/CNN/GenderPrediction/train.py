from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from dataset import create_dataloaders
from model import GenderCNN
# 1. CAU HINH
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODEL_DIR / "gender_cnn_final.pth"
BATCH_SIZE = 16
EPOCHS = 20
LEARNING_RATE = 0.001
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Thiet bi huan luyen:", device)
# 2. LOAD DATASET
train_loader, val_loader = create_dataloaders(
    batch_size=BATCH_SIZE
)
# 3. KHOI TAO MODEL
model = GenderCNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)
# Giam learning rate neu val_loss khong cai thien
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.1,
    patience=5,
    min_lr=0.0001
)
# 4. EARLY STOPPING
best_val_loss = float("inf")
early_stopping_patience = 10
early_stopping_counter = 0
# 5. TRAINING
for epoch in range(EPOCHS):
    # ----- TRAIN -----
    model.train()
    train_loss = 0.0
    train_correct = 0
    train_total = 0
    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)
        # Xoa gradient cu
        optimizer.zero_grad()
        # Lan truyen xuoi
        outputs = model(images)
        # Tinh loss
        loss = criterion(outputs, labels)
        # Lan truyen nguoc
        loss.backward()
        # Cap nhat trong so
        optimizer.step()
        train_loss += loss.item() * images.size(0)
        predictions = torch.argmax(outputs, dim=1)
        train_correct += (predictions == labels).sum().item()
        train_total += labels.size(0)
    train_loss /= train_total
    train_accuracy = train_correct / train_total
    # ----- VALIDATION -----
    model.eval()
    val_loss = 0.0
    val_correct = 0
    val_total = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item() * images.size(0)
            predictions = torch.argmax(outputs, dim=1)
            val_correct += (predictions == labels).sum().item()
            val_total += labels.size(0)
    val_loss /= val_total
    val_accuracy = val_correct / val_total
    # ----- REDUCE LEARNING RATE -----
    scheduler.step(val_loss)
    current_lr = optimizer.param_groups[0]["lr"]
    # ----- HIEN THI KET QUA -----
    print(f"\nEpoch [{epoch + 1}/{EPOCHS}]")
    print(f"Train Loss: {train_loss:.4f}")
    print(f"Train Accuracy: {train_accuracy * 100:.2f}%")
    print(f"Val Loss: {val_loss:.4f}")
    print(f"Val Accuracy: {val_accuracy * 100:.2f}%")
    print(f"Learning Rate: {current_lr:.6f}")
    # ----- SAVE BEST MODEL -----
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        early_stopping_counter = 0
        torch.save(model.state_dict(), MODEL_PATH)
        print("Da luu mo hinh tot nhat!")
    else:
        early_stopping_counter += 1
        print(
            "Early Stopping counter:",
            early_stopping_counter,
            "/",
            early_stopping_patience
        )
    # ----- EARLY STOPPING -----
    if early_stopping_counter >= early_stopping_patience:

        print("\nEarly Stopping: Dung huan luyen!")
        break
# 6.Ket thuc
print("\n===== HOAN TAT HUAN LUYEN =====")
print(f"Best Validation Loss: {best_val_loss:.4f}")
print(f"Model saved at: {MODEL_PATH}")