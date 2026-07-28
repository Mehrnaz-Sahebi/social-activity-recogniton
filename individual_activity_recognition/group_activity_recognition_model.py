import torch.nn as nn
import torch
import conf
from individual_activity_recognition.I3D_feature_extractor import I3DFeatureExtractor
from individual_activity_recognition.individual_activity_classifier import PersonClassifier
from individual_activity_recognition.person_level_feature_extractor import PersonFeatureExtractor
from individual_activity_recognition.group_activity_classifier import GroupClassifier
from individual_activity_recognition.group_gat_layer import GroupGATLayer


class GroupActivityRecognitionModel(nn.Module):
    def __init__(
        self,
        use_self_attention,
        use_gat,
        num_individual_classes,
        num_group_classes,
        feat4_dim=1024,
        feat5_dim=2048,
        dropout=conf.DROPOUT,
    ):
        super().__init__()

        self.use_self_attention = use_self_attention
        self.use_gat = use_gat
        self.i3d_feature_extractor = I3DFeatureExtractor()
        self.person_extract = PersonFeatureExtractor(use_self_attention= use_self_attention, num_heads=conf.NUM_SELF_ATTENTION_HEADS)

        self.context_proj = nn.Sequential(
            nn.Linear(feat5_dim, feat4_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feat4_dim, feat4_dim),
            nn.Dropout(dropout),
        )
        # normalizes 4f
        self.person_fuse_norm = nn.LayerNorm(feat4_dim)
        # classifier for individual activities
        self.person_clf = PersonClassifier(num_classes=num_individual_classes, input_dim=feat4_dim)
        # normalize c5 that has already been reshaped to 4f dimensions
        self.context_fuse_norm = nn.LayerNorm(feat4_dim)
        # a weight for addition
        self.ctx_alpha = nn.Parameter(torch.tensor(0.5))

        if use_gat:
            self.group_gat = GroupGATLayer(feat_dim=feat4_dim, dropout=dropout)
        # classifier for group activities
        self.group_clf = GroupClassifier(num_classes=num_group_classes, input_dim=feat4_dim)


    def forward(self, x, boxes, group_ids=None, group_box_mask=None):
        # extract i3d features from the clip
        res4, res5, center = self.i3d_feature_extractor(x)

        # do self attention and rio align to get representations for each person
        batch_indices, person_feats = self.person_extract(res4, boxes)
        # normalize person representations
        person_feats = self.person_fuse_norm(person_feats)
        # updating each person representation with gat
        if self.use_gat:
            person_feats = self.group_gat(person_feats, batch_indices)
        # mean pooling all the representations in a clip
        pooled_person_feats = torch.zeros(x.size(0), person_feats.size(1), device=person_feats.device)
        for b in range(x.size(0)):
            mask = batch_indices == b
            if group_box_mask is not None:
                mask = mask & group_box_mask
            if mask.any():
                pooled_person_feats[b] = person_feats[mask].mean(dim=0)


        # change the dimensions of res5 to match person representations
        g = res5.mean(dim=[2, 3, 4])  # [B,2048]
        global_ctx = self.context_proj(g)  # [B,1024]

        # add pooled person features to global context of the clip
        fused = self.ctx_alpha * pooled_person_feats + (1 - self.ctx_alpha) * global_ctx

        person_logits = self.person_clf(person_feats)

        group_logits = self.group_clf(fused)

        return person_logits, group_logits
