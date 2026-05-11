import torch.nn as nn

from conf import NUM_INDIVIDUAL_ACTIVITY_CLASSES


class PersonClassifier(nn.Module):
    def __init__(self, input_dim=1024, num_classes=NUM_INDIVIDUAL_ACTIVITY_CLASSES):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        return self.mlp(x)
