import torch.nn as nn
from individual_activity_recognition.individual_activity_classifier import PersonClassifier
from individual_activity_recognition.person_level_feature_extractor import PersonFeatureExtractor

# a class which puts the person level feature extractor and the classifier together
class IndividualActivityRecognitionModel(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.person_extract = PersonFeatureExtractor()
        self.clf = PersonClassifier(1024, num_classes)

    def forward(self, f4, c5, boxes):
        person_feats = self.person_extract(f4, c5, boxes)
        logits = self.clf(person_feats)
        return logits
