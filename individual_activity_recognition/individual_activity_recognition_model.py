import torch.nn as nn
import torch
import conf
from individual_activity_recognition.I3D_feature_extractor import I3DFeatureExtractor
from individual_activity_recognition.individual_activity_classifier import PersonClassifier
from individual_activity_recognition.person_level_feature_extractor import PersonFeatureExtractor
from individual_activity_recognition.group_activity_classifier import GroupClassifier
from individual_activity_recognition.group_attention import GroupGATLayer


class IndividualActivityRecognitionModel(nn.Module):
    def __init__(
        self,
        use_context,
        predict_group,
        use_gat,
        num_person_classes = conf.NUM_INDIVIDUAL_ACTIVITY_CLASSES,
        num_group_classes = conf.NUM_GROUP_ACTIVITY_CLASSES,
        feat4_dim=1024,
        feat5_dim=2048,
        dropout=conf.DROPOUT,
    ):
        super().__init__()

        self.use_context = use_context
        self.predict_group = predict_group
        self.use_gat = use_gat
        self.i3d_feature_extractor = I3DFeatureExtractor()
        self.person_extract = PersonFeatureExtractor()

        self.context_proj = nn.Sequential(
            nn.Linear(feat5_dim, feat4_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feat4_dim, feat4_dim),
            nn.Dropout(dropout),
        )
        self.person_fuse_norm = nn.LayerNorm(feat4_dim)

        self.person_clf = PersonClassifier(num_classes=num_person_classes, input_dim=feat4_dim)

        if use_context:
            self.context_fuse_norm = nn.LayerNorm(feat4_dim)
            self.ctx_alpha = nn.Parameter(torch.tensor(0.5))

        if use_gat:
            self.group_gat = GroupGATLayer(feat_dim=feat4_dim, dropout=dropout)  # <-- ADD

        if self.predict_group:
            self.context_fuse_norm = nn.LayerNorm(feat4_dim)
            self.group_clf = GroupClassifier(num_classes=num_group_classes, input_dim=feat4_dim)


    def forward(self, x, boxes, group_ids=None):

        f4, c5, center = self.i3d_feature_extractor(x)

        batch_indices, person_feats = self.person_extract(f4, boxes)

        g = c5.mean(dim=[2, 3, 4])  # [B,2048]
        global_ctx = self.context_proj(g)  # [B,1024]

        person_feats = self.person_fuse_norm(person_feats)

        if self.use_context:
            g_expanded = self.context_fuse_norm(global_ctx[batch_indices])
            fused = person_feats + self.ctx_alpha * g_expanded
        else:
            fused = person_feats

        if self.use_gat:
            if group_ids is not None:
                fused = self.group_gat(fused, batch_indices, group_ids)  # <-- ADD

        person_logits = self.person_clf(fused)

        group_logits = None
        if self.predict_group:
            g_expanded = self.context_fuse_norm(global_ctx)
            group_logits = self.group_clf(g_expanded)

        return person_logits, group_logits
