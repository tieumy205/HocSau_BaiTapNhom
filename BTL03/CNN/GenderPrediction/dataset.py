from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CLASS_NAMES = ["Male", "Female"]
# Transform danh cho tap Train
train_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),
    transforms.ColorJitter(
        brightness=0.15,
        contrast=0.15
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5)
    )
])
# Transform danh cho tap Validation
val_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5)
    )
])
class FairFaceDataset(Dataset):
    def __init__(self, root_dir, samples=None, transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform
        if samples is not None:
            self.samples = samples
        else:
            self.samples = []
            for label, class_name in enumerate(CLASS_NAMES):
                class_dir = self.root_dir / class_name
                if not class_dir.exists():
                    raise FileNotFoundError(
                        f"Khong tim thay thu muc: {class_dir}"
                    )
                for image_path in sorted(class_dir.glob("*.jpg")):
                    self.samples.append((image_path, label))
        if len(self.samples) == 0:
            raise RuntimeError("Khong tim thay anh JPG!")
    def __len__(self):
        return len(self.samples)
    def __getitem__(self, index):
        image_path, label = self.samples[index]
        with Image.open(image_path) as image:
            image = image.convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label
def create_dataloaders(batch_size=16):
    # Dataset goc chua bien doi
    full_dataset = FairFaceDataset(
        root_dir=DATA_DIR
    )
    # Chia train va validation
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_subset, val_subset = random_split(
        full_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    # Tao hai Dataset rieng voi transform khac nhau
    train_dataset = FairFaceDataset(
        root_dir=DATA_DIR,
        samples=train_subset.dataset.samples,
        transform=train_transform
    )
    val_dataset = FairFaceDataset(
        root_dir=DATA_DIR,
        samples=val_subset.dataset.samples,
        transform=val_transform
    )
    # Lay cac chi so mau trong subset
    train_dataset.samples = [
        train_subset.dataset.samples[i]
        for i in train_subset.indices
    ]
    val_dataset.samples = [
        val_subset.dataset.samples[i]
        for i in val_subset.indices
    ]
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False
    )
    return train_loader, val_loader
if __name__ == "__main__":
    train_loader, val_loader = create_dataloaders()
    print("===== KIEM TRA DATA AUGMENTATION =====")
    print("So anh train:", len(train_loader.dataset))
    print("So anh validation:", len(val_loader.dataset))
    print("Cac lop:", CLASS_NAMES)
    images, labels = next(iter(train_loader))
    print("Kich thuoc batch anh:", images.shape)
    print("Kich thuoc batch nhan:", labels.shape)
    print("Nhan trong batch:", labels)