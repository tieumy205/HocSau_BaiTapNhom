import torch
import torch.nn as nn
class GenderCNN(nn.Module):
    def __init__(self):
        super(GenderCNN, self).__init__()
        # Khoi CNN
        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )
        # Khoi Fully Connected co Dropout
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 16 * 16, 1024),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(1024, 1024),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(1024, 2)
        )
    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        return x
if __name__ == "__main__":
    model = GenderCNN()
    sample = torch.randn(16, 3, 64, 64)
    output = model(sample)
    print("===== KIEM TRA CNN + DROPOUT =====")
    print(model)
    print("Kich thuoc dau vao:", sample.shape)
    print("Kich thuoc dau ra:", output.shape)