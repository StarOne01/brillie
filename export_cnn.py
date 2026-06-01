import torch
import torch.nn as nn

# 1. Re-define the exact architecture so PyTorch knows how to build the model
class BrailleCNN(nn.Module):
    def __init__(self):
        super(BrailleCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 63)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

print("Loading your 99.76% accuracy weights...")
model = BrailleCNN().to(DEVICE)
model.load_state_dict(torch.load('best_braille_cnn.pth', weights_only=True))
model.eval()

print("Exporting CNN to ONNX...")
dummy_input = torch.randn(1, 1, 32, 32).to(DEVICE)
torch.onnx.export(
    model, 
    dummy_input, 
    "braille_cnn.onnx",
    input_names=['input'],
    output_names=['output'],
    dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
)
print("✅ Success! braille_cnn.onnx is generated and ready for mobile.")
