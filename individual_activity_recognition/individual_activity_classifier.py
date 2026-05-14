import torch.nn as nn

import conf
from conf import NUM_INDIVIDUAL_ACTIVITY_CLASSES


class PersonClassifier(nn.Module):
    def __init__(self, input_dim=1024, num_classes=NUM_INDIVIDUAL_ACTIVITY_CLASSES, dropout=conf.DROPOUT):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        return self.mlp(x)
