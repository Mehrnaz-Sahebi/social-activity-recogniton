import torch
import torch.nn as nn

import conf
from individual_activity_recognition.I3D_feature_extractor import I3DFeatureExtractor
from individual_activity_recognition.individual_activity_classifier import PersonClassifier
from individual_activity_recognition.person_level_feature_extractor import PersonFeatureExtractor
from individual_activity_recognition.group_activity_classifier import GroupClassifier
from individual_activity_recognition.social_gat_layer import SocialGATLayer


class SocialActivityRecognitionModel(nn.Module):
    def __init__(
        self,
        num_individual_classes,
        num_social_classes,
        feat4_dim=1024,
        feat5_dim=2048,
        dropout=conf.DROPOUT,
    ):
        super().__init__()
        self.num_social_classes = num_social_classes
        self.i3d_feature_extractor = I3DFeatureExtractor()
        self.person_extract = PersonFeatureExtractor(
            use_self_attention=True,
            num_heads=conf.NUM_SELF_ATTENTION_HEADS,
        )

        self.context_proj = nn.Sequential(
            nn.Linear(feat5_dim, feat4_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feat4_dim, feat4_dim),
            nn.Dropout(dropout),
        )

        self.person_fuse_norm = nn.LayerNorm(feat4_dim)
        self.person_clf = PersonClassifier(
            num_classes=num_individual_classes,
            input_dim=feat4_dim,
        )

        self.context_fuse_norm = nn.LayerNorm(feat4_dim)
        self.ctx_alpha = nn.Parameter(torch.tensor(0.5))

        self.group_gat = SocialGATLayer(feat_dim=feat4_dim, dropout=dropout)
        self.group_clf = GroupClassifier(
            num_classes=num_social_classes,
            input_dim=feat4_dim,
        )

    def _pool_groups(self, person_feats, batch_indices, group_ids, batch_size):
        """
        Build one pooled feature per valid social group.
        Returns:
            pooled_group_feats: [num_groups_total, feat_dim]
            ordered_group_ids: list of (batch_idx, group_id) in pooled order
        """
        pooled_group_feats = []
        ordered_group_ids = []

        for b in range(batch_size):
            clip_mask = batch_indices == b
            if not clip_mask.any():
                continue

            clip_person_feats = person_feats[clip_mask]
            clip_group_ids = group_ids[clip_mask]

            valid_mask = clip_group_ids > 0
            if not valid_mask.any():
                continue

            clip_person_feats = clip_person_feats[valid_mask]
            clip_group_ids = clip_group_ids[valid_mask]

            unique_group_ids = []
            seen = set()
            for gid in clip_group_ids.tolist():
                if gid not in seen:
                    seen.add(gid)
                    unique_group_ids.append(gid)

            for gid in unique_group_ids:
                group_mask = clip_group_ids == gid
                group_feat = clip_person_feats[group_mask].mean(dim=0)
                pooled_group_feats.append(group_feat)
                ordered_group_ids.append((b, gid))

        if pooled_group_feats:
            pooled_group_feats = torch.stack(pooled_group_feats, dim=0)
        else:
            pooled_group_feats = torch.empty(
                0,
                person_feats.size(1),
                device=person_feats.device,
                dtype=person_feats.dtype,
            )

        return pooled_group_feats, ordered_group_ids

    def forward(self, x, boxes, social_ids=None):
        # x: [B, C, T, H, W]
        # boxes: list of person boxes per clip
        # social_ids: [num_persons_total] aligned with extracted persons

        f4, c5, center = self.i3d_feature_extractor(x)

        batch_indices, person_feats = self.person_extract(f4, boxes)
        person_feats = self.person_fuse_norm(person_feats)

        person_feats = self.group_gat(person_feats, batch_indices, social_ids)

        person_logits = self.person_clf(person_feats)

        # Global clip context, one vector per clip.
        g = c5.mean(dim=[2, 3, 4])
        global_ctx = self.context_proj(g)
        global_ctx = self.context_fuse_norm(global_ctx)

        if social_ids is None:
            raise ValueError("social_ids must be provided for social group prediction")

        if social_ids.dim() != 1:
            social_ids = social_ids.view(-1)

        social_ids = social_ids.to(person_feats.device).long()

        if social_ids.numel() != person_feats.size(0):
            raise ValueError(
                f"Mismatch between social_ids ({social_ids.numel()}) and "
                f"person_feats ({person_feats.size(0)})"
            )

        pooled_group_feats, ordered_group_ids = self._pool_groups(
            person_feats=person_feats,
            batch_indices=batch_indices,
            group_ids=social_ids,
            batch_size=x.size(0),
        )

        if pooled_group_feats.size(0) == 0:
            group_logits = torch.empty(
                0,
                self.num_social_classes,
                device=person_feats.device,
            )
            return person_logits, group_logits

        # Attach each social group to its clip-level context.
        group_context = torch.stack(
            [global_ctx[b] for b, _gid in ordered_group_ids],
            dim=0,
        )

        fused = self.ctx_alpha * pooled_group_feats + (1.0 - self.ctx_alpha) * group_context
        fused = self.context_fuse_norm(fused)

        group_logits = self.group_clf(fused)

        return person_logits, group_logits
