import torch.nn as nn
import conf
from conf import NUM_GROUP_ACTIVITY_CLASSES


class GroupClassifier(nn.Module):
    def __init__(self, num_classes, input_dim=2048, dropout=conf.DROPOUT):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        return self.mlp(x)
