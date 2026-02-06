import torch 
import torch.nn as nn 

class AlexNetScratch(nn.Module): 
    def __init__(self, num_classes=1000, dropout=0.5): 
        super().__init__() 

        # Feature extractor 
        self.features = nn.Sequential(
            # Conv1: 11x11, stride 4, padding 2 -> like AlexNet 
            nn.Conv2d(3, 64, kernel_size=11, stride=4, padding=2), 
            nn.ReLU(inplace=True), 
            nn.MaxPool2d(kernel_size=3, stride=2),

            # Conv2: 5x5, pad 2 
            nn.Conv2d(64, 192, kernel_size=5, padding=2), 
            nn.ReLU(inplace=True), 
            nn.MaxPool2d(kernel_size=3, stride=2),

            # Conv3: 3x3 
            nn.Conv2d(192, 384, kernel_size=3, padding=1), 
            nn.ReLU(inplace=True), 

            # Conv4: 3x3 
            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True), 

            # Conv5: 3x3 
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True), 
            nn.MaxPool2d(kernel_size=3, stride=2)
        )

        # Adptive pooling makes it work with common input sizes
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))

        # Classifer (FC layers) 
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout), 
            nn.Linear(256 * 6 * 6, 4096), 
            nn.ReLU(inplace=True), 

            nn.Dropout(p=dropout), 
            nn.Linear(4096, 4096), 
            nn.ReLU(inplace=True), 

            nn.Linear(4096, num_classes)
        )

    def forward(self, x): 
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1) # flatten from (N, C, H, W) -> (N, features)
        x = self.classifier(x) 
        return x 
    
# Quick test 
if __name__ == "__main__": 
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AlexNetScratch(num_classes=1000).to(device)

    x = torch.randn(1, 3, 224, 224).to(device) 
    y = model(x) 
    print("Output shape:", y.shape)