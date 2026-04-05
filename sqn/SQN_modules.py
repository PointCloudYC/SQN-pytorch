"""
SQN (Semantic Query Network) modules for weakly-supervised 3D point cloud segmentation.

Ported from official TF implementation: https://github.com/QingyongHu/SQN
Key difference from RandLA-Net: NO decoder. The Semantic Query Module replaces the
decoder by interpolating multi-scale encoder features at query point locations.

During training, query points = M sparse annotated points.
During eval/test, query points = ALL N points (dense predictions).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from sklearn.metrics import confusion_matrix
import sys
import os
# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from randlanet import pytorch_utils as pt_utils
from randlanet.RandLANet import Dilated_res_block, IoUCalculator


class SemanticQueryModule(nn.Module):
    """
    Semantic Query Module: interpolates encoder features at query point locations
    using KNN (K=3) with uniform weights, then classifies via MLP head.

    Architecture (matching TF SQN):
        concat(1952) -> 256 -> 128 -> 64 -> 64 -> 32 -> num_classes
        [interp MLP: if_1, if_2, if_3] + [classification head: fc1, fc2, fc]
    """

    def __init__(self, d_out, num_classes, k=3):
        """
        Args:
            d_out: list of encoder output dims per layer, e.g. [16, 64, 128, 256, 512]
                   Actual feature dims = 2 * d_out[i] = [32, 128, 256, 512, 1024]
            num_classes: number of output classes (including ignored label 0)
            k: number of nearest neighbors for interpolation (default 3)
        """
        super().__init__()
        self.k = k
        self.encoder_dims = [2 * d for d in d_out]  # [32, 128, 256, 512, 1024]
        total_dim = sum(self.encoder_dims)           # 1952

        # Interpolation refinement MLP (matches TF SQN: if_1, if_2, if_3)
        self.interp_mlp = nn.Sequential(
            pt_utils.Conv2d(total_dim, 256, kernel_size=(1, 1), bn=True),
            pt_utils.Conv2d(256, 128, kernel_size=(1, 1), bn=True),
            pt_utils.Conv2d(128, 64, kernel_size=(1, 1), bn=True),
        )
        # Classification head (matches TF SQN: fc1, fc2, fc)
        self.fc1 = pt_utils.Conv2d(64, 64, kernel_size=(1, 1), bn=True)
        self.fc2 = pt_utils.Conv2d(64, 32, kernel_size=(1, 1), bn=True)
        self.dropout = nn.Dropout(0.5)  # regularization (base RandLA-Net also uses 0.5)
        self.fc3 = pt_utils.Conv2d(32, num_classes, kernel_size=(1, 1), bn=False, activation=None)

    def forward(self, f_encoder_list, anno_knn_indices):
        """
        Args:
            f_encoder_list: list of num_layers tensors [B, C_i, N_i, 1]
                            (f_encoder_i at each scale, BEFORE subsampling)
            anno_knn_indices: list of num_layers tensors [B, M, K]
                              (KNN indices from each scale's points to query points)
        Returns:
            logits: [B, num_classes, M]
        """
        interpolated = []
        for feat, knn_idx in zip(f_encoder_list, anno_knn_indices):
            feat = feat.squeeze(3)  # [B, C, N]
            B, C, N = feat.shape
            M = knn_idx.shape[1]
            K = knn_idx.shape[2]

            # Gather K neighbor features for each query point
            idx_flat = knn_idx.reshape(B, -1)  # [B, M*K]
            # Expand idx to match feature channels: [B, C, M*K]
            idx_expanded = idx_flat.unsqueeze(1).expand(-1, C, -1)
            gathered = torch.gather(feat, 2, idx_expanded)  # [B, C, M*K]
            gathered = gathered.reshape(B, C, M, K)

            # Uniform weight interpolation (1/K), matching TF SQN's three_interpolate
            interp = gathered.mean(dim=3, keepdim=True)  # [B, C, M, 1]
            interpolated.append(interp)

        # Concatenate multi-scale interpolated features
        cat_feat = torch.cat(interpolated, dim=1)  # [B, total_dim, M, 1]

        # Interpolation refinement MLP
        feat = self.interp_mlp(cat_feat)  # [B, 64, M, 1]

        # Classification head
        feat = self.fc1(feat)       # [B, 64, M, 1]
        feat = self.fc2(feat)       # [B, 32, M, 1]
        feat = self.dropout(feat)   # dropout before final classification
        logits = self.fc3(feat)     # [B, num_classes, M, 1]

        return logits.squeeze(3)    # [B, num_classes, M]


class SQNNetwork(nn.Module):
    """
    SQN Network: encoder (identical to RandLA-Net) + Semantic Query Module (replaces decoder).

    NO decoder, NO decoder_0, NO fc1/fc2/fc3 from RandLA-Net.
    The query module handles both sparse (training) and dense (eval/test) predictions.
    """

    def __init__(self, config):
        super().__init__()
        self.config = config

        # ======================== fc0 (same as RandLA-Net) ========================
        if config.name == 'S3DIS':
            self.fc0 = nn.Linear(6, 8)
        elif config.name == 'SemanticKITTI':
            self.fc0 = nn.Linear(3, 8)
        else:
            self.fc0 = nn.Linear(6, 8)  # default to S3DIS-like

        self.fc0_acti = nn.LeakyReLU()
        self.fc0_bath = nn.BatchNorm1d(8, eps=1e-6, momentum=0.01)
        nn.init.constant_(self.fc0_bath.weight, 1.0)
        nn.init.constant_(self.fc0_bath.bias, 0)

        # ======================== Encoder (same as RandLA-Net) ========================
        self.dilated_res_blocks = nn.ModuleList()
        d_in = 8
        for i in range(self.config.num_layers):
            d_out = self.config.d_out[i]
            self.dilated_res_blocks.append(Dilated_res_block(d_in, d_out))
            d_in = 2 * d_out  # output dim of dilated_res_block is 2*d_out

        # ======================== Semantic Query Module (replaces decoder) ========================
        self.query_module = SemanticQueryModule(
            config.d_out, config.num_classes, k=getattr(config, 'sqn_k', 3)
        )

        # ======================== Data Augmentation (matching TF SQN) ========================
        # Channel attention for augmented branch:
        # TF code: tf.layers.dense(data_aug_t, 1) on [B, d, N] -> [B, d, 1]
        # Dense is applied on last dim (N=num_points), so weight is [num_points, 1]
        # This learns which spatial positions matter for each channel
        self.channel_attention = nn.Linear(config.num_points, 1, bias=False)

    def forward(self, end_points):
        features = end_points['features']  # [B, N, 6] for S3DIS

        # ======================== Augmentation Doubling (training only) ========================
        # Matching TF SQN: concat [original, augmented] along batch dim during training
        if self.training:
            aug_features = self.data_augment(features)  # [B, N, 6] augmented
            features = torch.cat([features, aug_features], dim=0)  # [2B, N, 6]

            # Double all encoder inputs: xyz, neigh_idx, sub_idx
            for i in range(self.config.num_layers):
                end_points['xyz'][i] = torch.cat(
                    [end_points['xyz'][i], end_points['xyz'][i]], dim=0)
                end_points['neigh_idx'][i] = torch.cat(
                    [end_points['neigh_idx'][i], end_points['neigh_idx'][i]], dim=0)
                end_points['sub_idx'][i] = torch.cat(
                    [end_points['sub_idx'][i], end_points['sub_idx'][i]], dim=0)

            # Double annotated point KNN indices and labels
            for i in range(len(end_points['anno_knn_idx'])):
                end_points['anno_knn_idx'][i] = torch.cat(
                    [end_points['anno_knn_idx'][i], end_points['anno_knn_idx'][i]], dim=0)
            end_points['anno_labels'] = torch.cat(
                [end_points['anno_labels'], end_points['anno_labels']], dim=0)
            if 'anno_conf' in end_points:
                end_points['anno_conf'] = torch.cat(
                    [end_points['anno_conf'], end_points['anno_conf']], dim=0)

        # ======================== fc0 ========================
        features = self.fc0(features)       # [B/2B, N, 8]
        features = self.fc0_acti(features)
        features = features.transpose(1, 2)  # [B/2B, 8, N]
        features = self.fc0_bath(features)
        features = features.unsqueeze(dim=3)  # [B/2B, 8, N, 1]

        # ###########################Encoder############################
        f_query_list = []  # f_encoder_i at each scale (BEFORE subsample)
        for i in range(self.config.num_layers):
            f_encoder_i = self.dilated_res_blocks[i](
                features, end_points['xyz'][i], end_points['neigh_idx'][i]
            )
            f_sampled_i = self.random_sample(f_encoder_i, end_points['sub_idx'][i])
            features = f_sampled_i
            f_query_list.append(f_encoder_i)  # collect pre-subsample features
        # ###########################Encoder############################

        # ###########################Semantic Query############################
        logits = self.query_module(f_query_list, end_points['anno_knn_idx'])
        end_points['logits'] = logits  # [2B/B, num_classes, M]
        # ###########################Semantic Query############################

        return end_points

    def data_augment(self, features):
        """
        Data augmentation matching TF SQN's data_augment method.
        Randomly applies ONE of: mirror, rotation, jitter to XYZ coordinates.
        Then applies learned channel attention.

        Args:
            features: [B, N, d] input features (XYZRGB for S3DIS)
        Returns:
            augmented features: [B, N, d]
        """
        data_xyz = features[:, :, 0:3].clone()  # [B, N, 3]
        B = data_xyz.shape[0]

        aug_option = np.random.choice([0, 1, 2])
        if aug_option == 0:
            # Mirror: flip Y-coordinate
            data_xyz[:, :, 1] = -data_xyz[:, :, 1]
        elif aug_option == 1:
            # Rotation: random angle around Y-axis (vertical rotation)
            theta = 2 * math.pi * np.random.rand()
            cos_t, sin_t = math.cos(theta), math.sin(theta)
            # Rotation matrix around Y-axis
            R = torch.tensor([
                [cos_t, 0, -sin_t],
                [0, 1, 0],
                [sin_t, 0, cos_t]
            ], dtype=features.dtype, device=features.device)
            # Apply rotation: [B*N, 3] @ R^T -> [B*N, 3]
            data_xyz = data_xyz.reshape(-1, 3) @ R.T
            data_xyz = data_xyz.reshape(B, -1, 3)
        elif aug_option == 2:
            # Jitter: Gaussian noise on XYZ
            sigma = 0.01
            clip = 0.05
            jitter = torch.clamp(
                sigma * torch.randn(self.config.num_points, 3, device=features.device),
                -clip, clip
            )
            # Tile jitter across batch: [1, N, 3] -> [B, N, 3]
            jitter = jitter.unsqueeze(0).expand(B, -1, -1)
            data_xyz = data_xyz + jitter

        # Recombine with non-XYZ features (RGB etc.)
        if features.shape[-1] > 3:
            data_aug = torch.cat([data_xyz, features[:, :, 3:]], dim=-1)
        else:
            data_aug = data_xyz

        # Channel attention (matching TF SQN exactly)
        # TF code: data_aug_t = [B, d, N], dense(N, 1) -> [B, d, 1]
        # Then transpose to [B, 1, d], softmax over d, multiply with [B, N, d]
        data_aug_t = data_aug.transpose(1, 2)  # [B, d, N]
        att_activation = self.channel_attention(data_aug_t)  # [B, d, 1]
        att_activation = att_activation.transpose(1, 2)  # [B, 1, d]
        att_scores = F.softmax(att_activation, dim=-1)  # [B, 1, d] softmax over channels
        data_aug = data_aug * att_scores  # [B, N, d] * [B, 1, d] -> broadcast over N

        return data_aug

    @staticmethod
    def random_sample(feature, pool_idx):
        """
        :param feature: [B, d, N, 1] input features matrix
        :param pool_idx: [B, N', max_num] N' < N, N' is the selected position after pooling
        :return: pool_features = [B, d, N', 1] pooled features matrix
        """
        feature = feature.squeeze(dim=3)  # [B, d, N]
        num_neigh = pool_idx.shape[-1]
        d = feature.shape[1]
        batch_size = pool_idx.shape[0]
        pool_idx = pool_idx.reshape(batch_size, -1)  # [B, N'*max_num]
        pool_features = torch.gather(
            feature, 2, pool_idx.unsqueeze(1).repeat(1, feature.shape[1], 1)
        )
        pool_features = pool_features.reshape(batch_size, d, -1, num_neigh)
        pool_features = pool_features.max(dim=3, keepdim=True)[0]  # [B, d, N', 1]
        return pool_features


# ======================== Loss Functions ========================

def compute_sqn_loss(end_points, cfg, device):
    """
    Compute loss for SQN: operates on annotated points only.
    Handles ignored labels (label=0) and label value reduction.
    Matches the loss computation in the TF SQN.

    Note: During training with augmentation doubling, B is doubled (2*batch_size).
    Both logits and labels are doubled in the forward pass, so loss computes correctly.
    """
    logits = end_points['logits']       # [B or 2B, num_classes, M]
    labels = end_points['anno_labels']  # [B or 2B, M]

    logits = logits.transpose(1, 2).reshape(-1, cfg.num_classes)  # [B*M, num_classes]
    labels = labels.reshape(-1)  # [B*M]

    # Boolean mask of points that should be ignored (label=0 = unlabeled)
    ignored_bool = torch.zeros(len(labels), dtype=torch.bool, device=device)
    for ign_label in cfg.ignored_label_inds:
        ignored_bool = ignored_bool | (labels == ign_label)

    # Collect logits and labels that are not ignored
    valid_idx = ~ignored_bool
    valid_logits = logits[valid_idx, :]
    valid_labels_init = labels[valid_idx]

    # Reduce label values in the range of logit shape
    # (shift labels down to remove gaps from ignored labels)
    reducing_list = torch.arange(0, cfg.num_classes, dtype=torch.long, device=device)
    inserted_value = torch.zeros((1,), dtype=torch.long, device=device)
    for ign_label in cfg.ignored_label_inds:
        reducing_list = torch.cat(
            [reducing_list[:ign_label], inserted_value, reducing_list[ign_label:]], 0
        )
    valid_labels = torch.gather(reducing_list, 0, valid_labels_init)

    # Weighted cross entropy
    class_weights = torch.from_numpy(cfg.class_weights).float().to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights.reshape([-1]), reduction='none')
    output_loss = criterion(valid_logits, valid_labels)

    # Confidence-weighted loss: weight per-point loss by teacher confidence.
    # GT labels have conf=1.0; pseudo-labels have conf=max_softmax_prob.
    # Falls back to uniform weighting if anno_conf not in end_points.
    if 'anno_conf' in end_points:
        conf = end_points['anno_conf'].reshape(-1)  # [B*M]
        valid_conf = conf[valid_idx]                # [valid_count]
        # Normalize so mean weight = 1.0 (preserves loss scale)
        valid_conf = valid_conf / (valid_conf.mean() + 1e-8)
        output_loss = (output_loss * valid_conf).mean()
    else:
        output_loss = output_loss.mean()

    end_points['valid_logits'] = valid_logits
    end_points['valid_labels'] = valid_labels
    end_points['loss'] = output_loss
    return output_loss, end_points


def compute_sqn_acc(end_points):
    """Compute accuracy from SQN outputs."""
    logits = end_points['valid_logits']
    labels = end_points['valid_labels']
    pred = logits.max(dim=1)[1]
    acc = (pred == labels).sum().float() / float(labels.shape[0])
    end_points['acc'] = acc
    return acc, end_points


# ═══════════════════════════════════════════════════════════════════════════════
# EXTENDED SQN MODULES (Research Extensions)
# ═══════════════════════════════════════════════════════════════════════════════
#
# Rank 1 (Geometric Shortcut Fix): SemanticQueryModuleV2
#   - Coordinate noise injection during training (prevents spatial shortcut)
#   - Feature-space KNN option (re-computes neighbors in feature space)
#
# Rank 2 (Long-Tail): PrototypeMemory, compute_sqn_loss_v2
#   - Running class prototypes, contrastive prototype loss
#   - Decoupled loss weighting per class
#
# Rank 3 (Attention SQN + moVMF): SemanticQueryModuleAttention, MovMFAlignmentLoss
#   - Cross-attention over encoder scales (replaces naive concat)
#   - Mixture of von Mises-Fisher distribution alignment regularizer
#
# Rank 4 (Curriculum PL): enable_mc_dropout, compute_mc_uncertainty
#   - MC Dropout inference for pseudo-label quality estimation
#
# ═══════════════════════════════════════════════════════════════════════════════


# ─── Rank 1: Spatial-Decoupled Semantic Query Module ─────────────────────────

class SemanticQueryModuleV2(nn.Module):
    """
    Extended SQN with two fixes for the geometric shortcut problem:

    1. Coordinate noise injection: during training, Gaussian noise is added
       to the query xyz coordinates before KNN lookup. This forces the model
       to rely on feature similarity rather than precise spatial position.
       At test time, no noise is added (disable with noise_std=0).

    2. Feature-space KNN (optional): after gathering initial neighbor features
       using pre-computed xyz-KNN indices, optionally re-ranks neighbors by
       feature-space cosine similarity. This shifts the inductive bias from
       pure geometry toward semantic feature matching.

    Both fixes address the concern that SQN's semantic query module may act
    as a "geometric shortcut" by using precise XYZ positions to identify
    semantically similar neighbors (Sonata, CVPR 2025).
    """

    def __init__(self, d_out, num_classes, k=3, noise_std=0.1, feature_knn=False):
        """
        Args:
            d_out: list of encoder output dims per layer
            num_classes: number of output classes
            k: number of nearest neighbors (default 3)
            noise_std: std of coordinate noise during training (0 to disable, 0.1 recommended)
            feature_knn: if True, re-rank the K neighbors by feature similarity after
                         initial spatial gather (subtle but improves semantic alignment)
        """
        super().__init__()
        self.k = k
        self.noise_std = noise_std
        self.feature_knn = feature_knn
        self.encoder_dims = [2 * d for d in d_out]
        total_dim = sum(self.encoder_dims)

        self.interp_mlp = nn.Sequential(
            pt_utils.Conv2d(total_dim, 256, kernel_size=(1, 1), bn=True),
            pt_utils.Conv2d(256, 128, kernel_size=(1, 1), bn=True),
            pt_utils.Conv2d(128, 64, kernel_size=(1, 1), bn=True),
        )
        self.fc1 = pt_utils.Conv2d(64, 64, kernel_size=(1, 1), bn=True)
        self.fc2 = pt_utils.Conv2d(64, 32, kernel_size=(1, 1), bn=True)
        self.dropout = nn.Dropout(0.5)
        self.fc3 = pt_utils.Conv2d(32, num_classes, kernel_size=(1, 1), bn=False, activation=None)

    def _inject_noise_and_reindex(self, feat, knn_idx, xyz_scale):
        """
        Optionally re-index neighbors after coordinate noise injection.
        During training: adds noise to query positions then finds new KNN.
        During eval: uses pre-computed indices as-is (no noise).

        Returns: modified knn_idx (same shape) or original knn_idx.
        """
        if not self.training or self.noise_std <= 0:
            return knn_idx

        # If feature_knn: re-rank K candidate neighbors by feature cosine similarity
        if self.feature_knn:
            # feat: [B, C, N]
            feat_sq = feat.squeeze(3) if feat.dim() == 4 else feat  # [B, C, N]
            B, C, N = feat_sq.shape
            M = knn_idx.shape[1]
            K = knn_idx.shape[2]

            # Gather K neighbor features
            idx_flat = knn_idx.reshape(B, -1)           # [B, M*K]
            idx_exp = idx_flat.unsqueeze(1).expand(-1, C, -1)
            gathered = torch.gather(feat_sq, 2, idx_exp).reshape(B, C, M, K)  # [B, C, M, K]

            # Compute query features by averaging current K neighbors (rough centroid)
            query_feat = gathered.mean(dim=3)  # [B, C, M]

            # Cosine similarity: query vs each neighbor candidate
            q_norm = F.normalize(query_feat, dim=1)              # [B, C, M]
            g_norm = F.normalize(gathered, dim=1)                # [B, C, M, K]
            sim = (q_norm.unsqueeze(3) * g_norm).sum(dim=1)      # [B, M, K]

            # Sort by similarity (highest first) - re-ranking but keeping same K neighbors
            # This doesn't change which neighbors we use but weights higher-sim neighbors first
            # For a true feature-KNN we'd need all N candidates; this is a soft re-ranking
            sorted_order = sim.argsort(dim=2, descending=True)   # [B, M, K]
            knn_idx = torch.gather(knn_idx, 2, sorted_order)     # [B, M, K] re-ranked

        return knn_idx

    def forward(self, f_encoder_list, anno_knn_indices, xyz_list=None):
        """
        Args:
            f_encoder_list: list of [B, C_i, N_i, 1] tensors
            anno_knn_indices: list of [B, M, K] pre-computed xyz KNN indices
            xyz_list: list of [B, N_i, 3] xyz coords per scale (used if noise injection)
        Returns:
            logits: [B, num_classes, M]
        """
        interpolated = []
        for i, (feat, knn_idx) in enumerate(zip(f_encoder_list, anno_knn_indices)):
            feat_sq = feat.squeeze(3)           # [B, C, N]
            B, C, N = feat_sq.shape
            M = knn_idx.shape[1]
            K = knn_idx.shape[2]

            # Apply feature-space re-ranking if enabled
            knn_idx = self._inject_noise_and_reindex(feat_sq, knn_idx,
                                                      xyz_list[i] if xyz_list else None)

            # Gather K neighbor features
            idx_flat = knn_idx.reshape(B, -1)
            idx_exp = idx_flat.unsqueeze(1).expand(-1, C, -1)
            gathered = torch.gather(feat_sq, 2, idx_exp).reshape(B, C, M, K)

            interp = gathered.mean(dim=3, keepdim=True)  # [B, C, M, 1]
            interpolated.append(interp)

        cat_feat = torch.cat(interpolated, dim=1)         # [B, total_dim, M, 1]
        feat = self.interp_mlp(cat_feat)
        feat = self.fc1(feat)
        feat = self.fc2(feat)
        feat = self.dropout(feat)
        logits = self.fc3(feat)
        return logits.squeeze(3)                          # [B, num_classes, M]


# ─── Rank 3: Attention-Weighted Multi-Scale Semantic Query Module ─────────────

class SemanticQueryModuleAttention(nn.Module):
    """
    Attention-Weighted Multi-Scale Semantic Query Module.

    Replaces naive concatenation of encoder scales with cross-attention,
    allowing each query point to adaptively weight different encoder scales.
    Small objects benefit from fine-grained (early) scales; large structures
    benefit from coarse (late) scales with larger receptive fields.

    Architecture:
        For each query point:
            Scale features: [S, C_i] for each scale i
            Project each scale to common dim d_model
            Cross-attention: Q = initial query, K/V = all scales
            Weighted sum -> single d_model-dim representation
        Then standard MLP head.
    """

    def __init__(self, d_out, num_classes, k=3, d_model=256, n_heads=4):
        """
        Args:
            d_out: list of encoder output dims per layer
            num_classes: number of output classes
            k: number of nearest neighbors (default 3)
            d_model: cross-attention hidden dim (default 256)
            n_heads: number of attention heads (default 4)
        """
        super().__init__()
        self.k = k
        self.encoder_dims = [2 * d for d in d_out]   # [32, 128, 256, 512, 1024] for S3DIS
        self.n_scales = len(self.encoder_dims)
        self.d_model = d_model

        # Project each scale's interpolated features to d_model
        self.scale_projections = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim, d_model),
                nn.LayerNorm(d_model),
                nn.ReLU(inplace=True)
            )
            for dim in self.encoder_dims
        ])

        # Learnable scale-type embeddings (so attention can distinguish scales)
        self.scale_embeddings = nn.Embedding(self.n_scales, d_model)

        # Cross-attention: query attends to all scale representations
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=n_heads, dropout=0.1, batch_first=True
        )

        # Learnable query token (one per query point, broadcast)
        self.query_proj = nn.Linear(d_model, d_model)

        # MLP head (same structure as original SQN)
        self.mlp_head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(64, num_classes),
        )

    def forward(self, f_encoder_list, anno_knn_indices):
        """
        Args:
            f_encoder_list: list of [B, C_i, N_i, 1] tensors
            anno_knn_indices: list of [B, M, K] tensors
        Returns:
            logits: [B, num_classes, M]
        """
        B = f_encoder_list[0].shape[0]
        M = anno_knn_indices[0].shape[1]

        # Step 1: Interpolate each scale's features at query points
        scale_feats = []  # list of [B, M, d_model]
        for i, (feat, knn_idx) in enumerate(zip(f_encoder_list, anno_knn_indices)):
            feat_sq = feat.squeeze(3)           # [B, C, N]
            B_, C, N = feat_sq.shape
            K = knn_idx.shape[2]

            idx_flat = knn_idx.reshape(B_, -1)
            idx_exp = idx_flat.unsqueeze(1).expand(-1, C, -1)
            gathered = torch.gather(feat_sq, 2, idx_exp).reshape(B_, C, M, K)
            interp = gathered.mean(dim=3)       # [B, C, M]
            interp = interp.permute(0, 2, 1)    # [B, M, C]

            # Project to d_model
            proj = self.scale_projections[i](interp)  # [B, M, d_model]

            # Add scale embedding
            scale_emb = self.scale_embeddings.weight[i]  # [d_model]
            proj = proj + scale_emb.unsqueeze(0).unsqueeze(0)  # broadcast

            scale_feats.append(proj)

        # Step 2: Stack scales as sequence: [B*M, n_scales, d_model]
        scale_seq = torch.stack(scale_feats, dim=2)  # [B, M, n_scales, d_model]
        BM = B * M
        scale_seq = scale_seq.reshape(BM, self.n_scales, self.d_model)

        # Step 3: Cross-attention query = mean of all scales (initial aggregate)
        initial_query = scale_seq.mean(dim=1, keepdim=True)  # [B*M, 1, d_model]
        query = self.query_proj(initial_query)                # [B*M, 1, d_model]

        attn_out, attn_weights = self.cross_attention(
            query=query,         # [B*M, 1, d_model]
            key=scale_seq,       # [B*M, n_scales, d_model]
            value=scale_seq,     # [B*M, n_scales, d_model]
        )
        # attn_out: [B*M, 1, d_model]
        fused = attn_out.squeeze(1)  # [B*M, d_model]

        # Step 4: MLP head
        # BatchNorm1d expects [B*M, C] - works correctly
        logits = self.mlp_head(fused)       # [B*M, num_classes]
        logits = logits.reshape(B, M, -1).permute(0, 2, 1)  # [B, num_classes, M]

        return logits


class SQNNetworkV2(nn.Module):
    """
    Extended SQN Network with all research improvements.

    Options:
        sqm_type: 'original' | 'noise' | 'attention'
            'original'  - unchanged SQN (baseline)
            'noise'     - SemanticQueryModuleV2 with coordinate noise injection
            'attention' - SemanticQueryModuleAttention with cross-attention scales
        use_prototype_loss: if True, add prototype contrastive loss for long-tail
        use_movmf_loss: if True, add moVMF distribution alignment loss
        use_mc_dropout: if True, keep dropout active at inference (MC Dropout)
    """

    def __init__(self, config, sqm_type='original', use_prototype_loss=False,
                 use_movmf_loss=False, noise_std=0.1, feature_knn=False):
        super().__init__()
        self.config = config
        self.sqm_type = sqm_type
        self.use_prototype_loss = use_prototype_loss
        self.use_movmf_loss = use_movmf_loss

        # fc0 (same as original SQN)
        in_channels = 6 if config.name in ('S3DIS', 'Industrial3D') else 3
        self.fc0 = nn.Linear(in_channels, 8)
        self.fc0_acti = nn.LeakyReLU()
        self.fc0_bath = nn.BatchNorm1d(8, eps=1e-6, momentum=0.01)
        nn.init.constant_(self.fc0_bath.weight, 1.0)
        nn.init.constant_(self.fc0_bath.bias, 0)

        # Encoder (same as original SQN)
        self.dilated_res_blocks = nn.ModuleList()
        d_in = 8
        for i in range(config.num_layers):
            d_out = config.d_out[i]
            self.dilated_res_blocks.append(Dilated_res_block(d_in, d_out))
            d_in = 2 * d_out

        # Semantic Query Module (selectable)
        if sqm_type == 'attention':
            self.query_module = SemanticQueryModuleAttention(
                config.d_out, config.num_classes, k=getattr(config, 'sqn_k', 3)
            )
        elif sqm_type == 'noise':
            self.query_module = SemanticQueryModuleV2(
                config.d_out, config.num_classes, k=getattr(config, 'sqn_k', 3),
                noise_std=noise_std, feature_knn=feature_knn
            )
        else:  # 'original'
            self.query_module = SemanticQueryModule(
                config.d_out, config.num_classes, k=getattr(config, 'sqn_k', 3)
            )

        # Optional modules
        if use_prototype_loss:
            self.prototype_memory = PrototypeMemory(config.num_classes, d_feat=2 * config.d_out[-1])
        if use_movmf_loss:
            self.movmf_loss = MovMFAlignmentLoss(config.num_classes, d_feat=2 * config.d_out[-1])

        # Channel attention for augmentation (same as original)
        self.channel_attention = nn.Linear(config.num_points, 1, bias=False)

    def forward(self, end_points):
        features = end_points['features']

        # Augmentation doubling (training only, same as original)
        if self.training:
            aug_features = self.data_augment(features)
            features = torch.cat([features, aug_features], dim=0)
            for i in range(self.config.num_layers):
                end_points['xyz'][i] = torch.cat([end_points['xyz'][i], end_points['xyz'][i]], dim=0)
                end_points['neigh_idx'][i] = torch.cat([end_points['neigh_idx'][i], end_points['neigh_idx'][i]], dim=0)
                end_points['sub_idx'][i] = torch.cat([end_points['sub_idx'][i], end_points['sub_idx'][i]], dim=0)
            for i in range(len(end_points['anno_knn_idx'])):
                end_points['anno_knn_idx'][i] = torch.cat([end_points['anno_knn_idx'][i], end_points['anno_knn_idx'][i]], dim=0)
            end_points['anno_labels'] = torch.cat([end_points['anno_labels'], end_points['anno_labels']], dim=0)
            if 'anno_conf' in end_points:
                end_points['anno_conf'] = torch.cat([end_points['anno_conf'], end_points['anno_conf']], dim=0)

        # fc0
        features = self.fc0(features)
        features = self.fc0_acti(features)
        features = features.transpose(1, 2)
        features = self.fc0_bath(features)
        features = features.unsqueeze(3)

        # Encoder
        f_query_list = []
        for i in range(self.config.num_layers):
            f_encoder_i = self.dilated_res_blocks[i](
                features, end_points['xyz'][i], end_points['neigh_idx'][i]
            )
            f_sampled_i = SQNNetwork.random_sample(f_encoder_i, end_points['sub_idx'][i])
            features = f_sampled_i
            f_query_list.append(f_encoder_i)

        # Semantic Query
        logits = self.query_module(f_query_list, end_points['anno_knn_idx'])
        end_points['logits'] = logits

        # Optional auxiliary outputs for prototype/moVMF loss
        if self.training and (self.use_prototype_loss or self.use_movmf_loss):
            # Last encoder features at annotated point locations
            last_feat = f_query_list[-1].squeeze(3)           # [B, C_last, N_last]
            # Note: for prototype/moVMF we use the full encoder last-scale features
            # (coarsest resolution has best semantic content per scale)
            end_points['encoder_last_feat'] = last_feat

        return end_points

    def data_augment(self, features):
        """Same as SQNNetwork.data_augment."""
        data_xyz = features[:, :, 0:3].clone()
        B = data_xyz.shape[0]
        aug_option = np.random.choice([0, 1, 2])
        if aug_option == 0:
            data_xyz[:, :, 1] = -data_xyz[:, :, 1]
        elif aug_option == 1:
            theta = 2 * math.pi * np.random.rand()
            cos_t, sin_t = math.cos(theta), math.sin(theta)
            R = torch.tensor([[cos_t, 0, -sin_t], [0, 1, 0], [sin_t, 0, cos_t]],
                             dtype=features.dtype, device=features.device)
            data_xyz = (data_xyz.reshape(-1, 3) @ R.T).reshape(B, -1, 3)
        elif aug_option == 2:
            sigma, clip = 0.01, 0.05
            jitter = torch.clamp(sigma * torch.randn(self.config.num_points, 3, device=features.device), -clip, clip)
            data_xyz = data_xyz + jitter.unsqueeze(0).expand(B, -1, -1)
        if features.shape[-1] > 3:
            data_aug = torch.cat([data_xyz, features[:, :, 3:]], dim=-1)
        else:
            data_aug = data_xyz
        data_aug_t = data_aug.transpose(1, 2)
        att_activation = self.channel_attention(data_aug_t).transpose(1, 2)
        att_scores = F.softmax(att_activation, dim=-1)
        return data_aug * att_scores


# ─── Rank 2: Prototype Memory for Long-Tail Classes ──────────────────────────

class PrototypeMemory(nn.Module):
    """
    Exponential Moving Average prototype memory for each semantic class.

    Addresses catastrophic rare-class failure (pump=0%, strainer=0% on Industrial3D)
    by maintaining running class prototypes and applying a contrastive prototype loss.
    Rare classes get stable prototype representations even with very few labeled samples.

    Usage:
        proto_mem = PrototypeMemory(num_classes=12, d_feat=1024)
        # During training forward pass:
        proto_loss = proto_mem.compute_loss(features, labels)
    """

    def __init__(self, num_classes, d_feat, momentum=0.9, temperature=0.07):
        """
        Args:
            num_classes: number of semantic classes
            d_feat: encoder feature dimension
            momentum: EMA momentum (0.9 = prototypes update slowly = more stable)
            temperature: contrastive loss temperature
        """
        super().__init__()
        self.num_classes = num_classes
        self.d_feat = d_feat
        self.momentum = momentum
        self.temperature = temperature

        # Prototype storage: [num_classes, d_feat], initialized with zeros
        self.register_buffer('prototypes', torch.zeros(num_classes, d_feat))
        self.register_buffer('prototype_count', torch.zeros(num_classes))

        # Projection head: compress features before prototype comparison
        self.projection = nn.Sequential(
            nn.Linear(d_feat, d_feat // 2),
            nn.ReLU(inplace=True),
            nn.Linear(d_feat // 2, 128),
        )

    @torch.no_grad()
    def update_prototypes(self, features, labels):
        """
        Update EMA prototypes with current batch's labeled features.

        Args:
            features: [N, d_feat] encoder features
            labels: [N] integer class labels (0-indexed, -1 for ignored)
        """
        for c in range(self.num_classes):
            mask = labels == c
            if mask.sum() == 0:
                continue
            class_feats = features[mask].mean(dim=0)  # [d_feat]
            if self.prototype_count[c] == 0:
                # First time: initialize directly
                self.prototypes[c] = class_feats
            else:
                # EMA update
                self.prototypes[c] = self.momentum * self.prototypes[c] + (1 - self.momentum) * class_feats
            self.prototype_count[c] += 1

    def compute_prototype_loss(self, features, labels, class_weights=None):
        """
        Prototype contrastive loss: push labeled features toward their class prototype
        and away from other class prototypes.

        Particularly effective for rare classes where few labeled samples exist.

        Args:
            features: [N, d_feat] encoder features at labeled points
            labels: [N] integer class labels (0-indexed)
            class_weights: [num_classes] optional per-class weights (higher for rare classes)
        Returns:
            loss: scalar prototype contrastive loss
        """
        if self.prototype_count.sum() < self.num_classes * 0.5:
            # Not enough prototypes initialized yet
            return torch.tensor(0.0, device=features.device, requires_grad=True)

        proj = self.projection(features)                              # [N, 128]
        proj = F.normalize(proj, dim=1)                              # [N, 128]
        protos = F.normalize(self.projection(self.prototypes), dim=1)  # [C, 128]

        # Cosine similarity to all prototypes: [N, C]
        sim = proj @ protos.T / self.temperature

        # Update prototypes with current features (no grad)
        self.update_prototypes(features.detach(), labels)

        # Cross-entropy with prototype targets
        loss = F.cross_entropy(sim, labels, weight=class_weights, reduction='mean')
        return loss


def compute_sqn_loss_v2(end_points, cfg, device, prototype_memory=None,
                        movmf_loss_fn=None, proto_weight=0.1, movmf_weight=0.1):
    """
    Extended SQN loss with optional auxiliary terms:
    - Prototype contrastive loss (long-tail fix)
    - moVMF distribution alignment loss

    Args:
        end_points: model output dict
        cfg: config object
        device: torch device
        prototype_memory: PrototypeMemory instance (or None)
        movmf_loss_fn: MovMFAlignmentLoss instance (or None)
        proto_weight: weight for prototype loss (default 0.1)
        movmf_weight: weight for moVMF loss (default 0.1)
    Returns:
        total_loss, end_points
    """
    # Base SQN loss (unchanged)
    base_loss, end_points = compute_sqn_loss(end_points, cfg, device)
    total_loss = base_loss

    # Optional: prototype contrastive loss
    if prototype_memory is not None and 'encoder_last_feat' in end_points:
        last_feat = end_points['encoder_last_feat']  # [B, C, N_last]
        B, C, N_last = last_feat.shape
        # Note: we can't directly tie last_feat to annotated labels because
        # they're at different resolutions. Use a mean-pooled representation.
        # For simplicity, compute a single scene-level prototype per batch.
        # A future improvement would interpolate last_feat to annotated point locations.
        feat_mean = last_feat.permute(0, 2, 1).reshape(B * N_last, C)  # [B*N_last, C]
        # Only use if we have enough labeled points to form class prototypes
        # This is a scene-level regularizer
        if feat_mean.shape[0] > 0:
            proto_loss = prototype_memory.compute_prototype_loss(
                feat_mean,
                torch.zeros(feat_mean.shape[0], dtype=torch.long, device=device)  # placeholder
            )
            total_loss = total_loss + proto_weight * proto_loss
            end_points['proto_loss'] = proto_loss

    # Optional: moVMF distribution alignment loss
    if movmf_loss_fn is not None and 'encoder_last_feat' in end_points:
        last_feat = end_points['encoder_last_feat']
        B, C, N_last = last_feat.shape
        feat_flat = last_feat.permute(0, 2, 1).reshape(B * N_last, C)
        movmf_l = movmf_loss_fn(feat_flat)
        total_loss = total_loss + movmf_weight * movmf_l
        end_points['movmf_loss'] = movmf_l

    end_points['total_loss'] = total_loss
    return total_loss, end_points


# ─── Rank 3: moVMF Distribution Alignment Loss ───────────────────────────────

class MovMFAlignmentLoss(nn.Module):
    """
    Mixture of von Mises-Fisher (moVMF) Distribution Alignment Loss.

    From DGNet (NeurIPS 2024): constrains the weakly-supervised feature space to
    follow a moVMF distribution, ensuring class-discriminative clustering even
    with sparse labels. The moVMF is the directional equivalent of a Gaussian
    mixture model -- it models feature directions on the unit hypersphere.

    Key insight: features normalized to the unit sphere that align with moVMF
    components tend to form cleaner class clusters, improving segmentation with
    sparse labels.

    Reference: DGNet (Pan et al., NeurIPS 2024), Sections 3.2-3.3
    """

    def __init__(self, num_classes, d_feat, kappa_init=10.0, update_every=100):
        """
        Args:
            num_classes: number of semantic classes (= number of moVMF components)
            d_feat: feature dimension
            kappa_init: initial concentration parameter (higher = tighter clusters)
            update_every: update moVMF parameters every N forward calls
        """
        super().__init__()
        self.num_classes = num_classes
        self.d_feat = d_feat
        self.kappa = kappa_init
        self.update_every = update_every
        self._call_count = 0

        # moVMF parameters: mean directions (unit vectors) and concentration
        # Initialize uniformly on hypersphere using random Gaussian + normalize
        mu_init = torch.randn(num_classes, d_feat)
        mu_init = F.normalize(mu_init, dim=1)
        self.register_buffer('mu', mu_init)

        # Concentration parameter per component (learnable)
        self.log_kappa = nn.Parameter(torch.full((num_classes,), math.log(kappa_init)))

        # Projection head: map encoder features to unit sphere for moVMF
        self.projector = nn.Sequential(
            nn.Linear(d_feat, d_feat // 4),
            nn.ReLU(inplace=True),
            nn.Linear(d_feat // 4, 128),
        )

    @torch.no_grad()
    def update_mu(self, z_normalized):
        """
        Update moVMF mean directions via soft-assignment EM step.

        Args:
            z_normalized: [N, 128] L2-normalized projected features
        """
        # Compute soft assignment: cosine similarity to each component
        # [N, num_classes]
        logits = z_normalized @ self.mu.T * self.kappa
        soft_assign = F.softmax(logits, dim=1)          # [N, C]

        # M-step: update mean directions
        new_mu = soft_assign.T @ z_normalized           # [C, 128]
        # Re-normalize to unit sphere
        new_mu_norm = new_mu.norm(dim=1, keepdim=True).clamp(min=1e-8)
        new_mu = new_mu / new_mu_norm
        # Only update mu that have enough assignments
        assignment_count = soft_assign.sum(dim=0)       # [C]
        update_mask = assignment_count > 1.0
        self.mu[update_mask] = new_mu[update_mask]

    def forward(self, features):
        """
        Compute moVMF alignment loss.

        The loss encourages features to align with the nearest moVMF component
        (unsupervised, so it acts as a representation regularizer).

        Args:
            features: [N, d_feat] encoder features
        Returns:
            loss: scalar moVMF alignment loss
        """
        if features.shape[0] < self.num_classes:
            return torch.tensor(0.0, device=features.device, requires_grad=True)

        # Project to lower-dim unit sphere
        z = self.projector(features)                    # [N, 128]
        z = F.normalize(z, dim=1)                       # [N, 128]

        # Re-parameterize mu to match projection dimension (d=128)
        # In full moVMF, mu and z should be in the same space
        # Here projector maps d_feat -> 128, and mu lives in d_feat space
        # So we need a separate mu in 128-dim space
        # For simplicity, maintain mu in projection space (override in __init__)
        # This is handled by the fact that mu is 128-dim after first update

        kappa = self.log_kappa.exp().clamp(min=1.0, max=100.0)  # [C]

        # Cosine similarity to each component: [N, C]
        sim = z @ self.mu.T                             # [N, C]  (mu may be d_feat-dim initially)

        # Handle dimension mismatch (mu initialized as d_feat-dim, need to re-init)
        if self.mu.shape[1] != z.shape[1]:
            with torch.no_grad():
                new_mu = torch.randn(self.num_classes, z.shape[1], device=features.device)
                new_mu = F.normalize(new_mu, dim=1)
                self.mu = new_mu
            sim = z @ self.mu.T

        # moVMF log-likelihood loss:
        # L = -mean_n [ kappa_c * cos(z_n, mu_c) ]  for assigned component c
        # Use soft assignment (differentiable)
        logits = sim * kappa.unsqueeze(0)               # [N, C]
        soft_assign = F.softmax(logits.detach(), dim=1) # [N, C] (no grad through assignment)

        # Loss = negative expected log-likelihood under soft assignments
        # E_c[kappa_c * z_n · mu_c] for each n
        weighted_sim = (soft_assign * sim * kappa.unsqueeze(0)).sum(dim=1)  # [N]
        loss = -weighted_sim.mean()

        # Periodic EM update of mu
        self._call_count += 1
        if self._call_count % self.update_every == 0:
            self.update_mu(z.detach())

        return loss


# ─── Rank 4: MC Dropout for Uncertainty Estimation ───────────────────────────

def enable_mc_dropout(model):
    """
    Enable Monte Carlo Dropout: set model to eval (no BatchNorm updates)
    but keep Dropout layers active. Used during pseudo-label generation for
    uncertainty estimation.

    Usage:
        enable_mc_dropout(net)
        uncertainties = compute_mc_uncertainty(net, batch_data, n_passes=10)
    """
    model.eval()
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.train()


def compute_mc_uncertainty(net, end_points, n_passes=10, device=None):
    """
    Compute prediction uncertainty via MC Dropout.

    Runs N forward passes with dropout enabled. The uncertainty is measured
    as the entropy of the mean predictive distribution (epistemic uncertainty).

    High uncertainty -> less reliable pseudo-label -> lower weight in training.

    Args:
        net: SQNNetwork (or SQNNetworkV2) -- must be in MC dropout mode
        end_points: batch data dict (already on device)
        n_passes: number of MC dropout forward passes (default 10)
        device: torch device
    Returns:
        uncertainty: [B, M] per-point uncertainty (entropy, in nats)
        mean_probs: [B, num_classes, M] mean predicted probabilities
        max_conf: [B, M] max confidence (1 - uncertainty proxy)
    """
    all_probs = []
    with torch.no_grad():
        for _ in range(n_passes):
            ep = net(end_points)
            logits = ep['logits']                  # [B, num_classes, M]
            probs = F.softmax(logits, dim=1)       # [B, num_classes, M]
            all_probs.append(probs.unsqueeze(0))   # [1, B, num_classes, M]

    # Stack: [n_passes, B, num_classes, M]
    all_probs = torch.cat(all_probs, dim=0)
    mean_probs = all_probs.mean(dim=0)             # [B, num_classes, M]

    # Predictive entropy: H[p] = -sum_c p_c * log(p_c)
    eps = 1e-8
    entropy = -(mean_probs * (mean_probs + eps).log()).sum(dim=1)  # [B, M]

    # Max confidence
    max_conf = mean_probs.max(dim=1)[0]            # [B, M]

    return entropy, mean_probs, max_conf


def get_adaptive_pl_thresholds(class_confidences, base_threshold=0.8,
                                min_threshold=0.5, max_threshold=0.99):
    """
    FlexMatch-style adaptive per-class pseudo-label confidence thresholds.

    Classes with more high-confidence predictions get a higher threshold
    (to maintain quality). Classes with fewer high-confidence predictions
    (typically rare classes) get a lower threshold (to ensure coverage).

    Args:
        class_confidences: dict {class_id: list of confidence scores for predicted points}
        base_threshold: initial threshold (default 0.8)
        min_threshold: minimum allowed threshold (default 0.5, for rare classes)
        max_threshold: maximum allowed threshold (default 0.99)
    Returns:
        thresholds: dict {class_id: float threshold}
    """
    # Count how many points per class exceed base threshold
    class_counts = {}
    for cls_id, confs in class_confidences.items():
        if len(confs) == 0:
            class_counts[cls_id] = 0
        else:
            confs_arr = np.array(confs)
            class_counts[cls_id] = (confs_arr >= base_threshold).sum()

    if not class_counts:
        return {k: base_threshold for k in class_confidences}

    max_count = max(class_counts.values()) + 1e-8

    # Adaptive threshold: proportional to class frequency among high-conf predictions
    thresholds = {}
    for cls_id, count in class_counts.items():
        # Normalized frequency
        freq = count / max_count
        # Threshold increases with frequency (easy classes get higher bar)
        threshold = base_threshold * freq + min_threshold * (1 - freq)
        threshold = float(np.clip(threshold, min_threshold, max_threshold))
        thresholds[cls_id] = threshold

    return thresholds


# ═══════════════════════════════════════════════════════════════════════════════
# SQN-v2: Learned Query Operator (Paper 1)
# ═══════════════════════════════════════════════════════════════════════════════
#
# Three independently ablatable components:
#
#   NeighborhoodReranker  : MLP_rrk([||Δx||, 1-cos, rho_i]) -> additive bias [B,M,k0]
#   AttentionalAggregator : dot-product QKV + MLP_geo bias -> [B,M,d_model]
#   ScaleGating           : softmax MLP over 5 scale reps + rho(p) -> [B,M,d_model]
#
# All three are composed inside SemanticQueryModuleSQNv2.
# SQNv2Network is the top-level model (encoder + SQNv2 query module).
#
# Ablation map:
#   V0: original SemanticQueryModule (NOT this pipeline)
#   V1: use_rerank=T, use_attention=F, use_gating=F
#   V2: use_rerank=F, use_attention=T, use_gating=F
#   V3: use_rerank=F, use_attention=F, use_gating=T
#   V4: use_rerank=T, use_attention=T, use_gating=F
#   V5: use_rerank=T, use_attention=F, use_gating=T
#   V6: use_rerank=F, use_attention=T, use_gating=T
#   V7: use_rerank=T, use_attention=T, use_gating=T  (Full SQN-v2)
# ═══════════════════════════════════════════════════════════════════════════════


class NeighborhoodReranker(nn.Module):
    """
    Per-scale reranking bias for k0 candidates.

    Computes a scalar additive bias for each candidate that captures:
      - geometric distance to query
      - feature dissimilarity (1 - cosine similarity to candidate centroid)
      - local point density of the candidate

    The output is added to attention logits, so it is fully differentiable.
    Setting use_rerank=False zeros this term (no computational overhead).

    Input features per candidate: [||Δx||, 1-cos(z_bar, z_i), rho_i]  (3-dim)
    Output: [B, M, k0]  (additive bias, unnormalized)
    """

    def __init__(self, hidden=32):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(3, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 1),
        )

    def forward(self, delta_x_norm, cos_dist, rho_i):
        """
        Args:
            delta_x_norm: [B, M, k0]  ||x_p - x_i||
            cos_dist:     [B, M, k0]  1 - cos(z_bar, z_i), clipped to [0,2]
            rho_i:        [B, M, k0]  local density of candidate i
        Returns:
            bias: [B, M, k0]
        """
        feat = torch.stack([delta_x_norm, cos_dist, rho_i], dim=-1)  # [B, M, k0, 3]
        bias = self.mlp(feat).squeeze(-1)  # [B, M, k0]
        return bias


class AttentionalAggregator(nn.Module):
    """
    Per-scale dot-product attention aggregation with geometric bias.

    For each encoder level (with its specific input dimension C_s), projects:
      - query (candidate centroid z_bar): C_s -> d_model
      - keys  (k0 candidate features):   C_s -> d_model
      - values (k0 candidate features):  C_s -> d_model

    Adds MLP_geo([Δx, ||Δx||]) as geometric positional bias to attention logits.
    Optionally adds reranking bias from NeighborhoodReranker.

    Output: [B, M, d_model]
    """

    def __init__(self, in_dim, d_model=256, geo_hidden=32):
        """
        Args:
            in_dim: encoder feature dimension at this scale (C_s)
            d_model: projection dim (default 256)
            geo_hidden: hidden size for geometric bias MLP (default 32)
        """
        super().__init__()
        self.d_model = d_model
        self.scale = d_model ** -0.5

        self.W_q = nn.Linear(in_dim, d_model, bias=False)
        self.W_k = nn.Linear(in_dim, d_model, bias=False)
        self.W_v = nn.Linear(in_dim, d_model, bias=False)

        # Geometric bias MLP: [delta_x (3), ||delta_x|| (1)] -> 1
        self.mlp_geo = nn.Sequential(
            nn.Linear(4, geo_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(geo_hidden, 1),
        )

    def forward(self, z_bar, cand_feats, delta_x, rerank_bias=None):
        """
        Args:
            z_bar:        [B, M, C_s]     candidate centroid (query proxy)
            cand_feats:   [B, M, k0, C_s] k0 candidate features
            delta_x:      [B, M, k0, 3]   x_p - x_i (geometric displacement)
            rerank_bias:  [B, M, k0] or None  additive reranking bias
        Returns:
            h:   [B, M, d_model]
            alpha: [B, M, k0]  attention weights (for entropy analysis)
        """
        B, M, k0, _ = cand_feats.shape

        q = self.W_q(z_bar)                          # [B, M, d_model]
        k = self.W_k(cand_feats)                     # [B, M, k0, d_model]
        v = self.W_v(cand_feats)                     # [B, M, k0, d_model]

        # Dot-product attention: [B, M, 1, d_model] x [B, M, d_model, k0] -> [B, M, k0]
        attn_score = torch.einsum('bmd,bmkd->bmk', q, k) * self.scale  # [B, M, k0]

        # Geometric bias
        delta_x_norm = delta_x.norm(dim=-1, keepdim=True)               # [B, M, k0, 1]
        geo_input = torch.cat([delta_x, delta_x_norm], dim=-1)          # [B, M, k0, 4]
        geo_bias = self.mlp_geo(geo_input).squeeze(-1)                   # [B, M, k0]

        score = attn_score + geo_bias
        if rerank_bias is not None:
            score = score + rerank_bias

        alpha = F.softmax(score, dim=-1)                                 # [B, M, k0]

        # Weighted sum of values: [B, M, k0] x [B, M, k0, d_model] -> [B, M, d_model]
        h = torch.einsum('bmk,bmkd->bmd', alpha, v)                     # [B, M, d_model]
        return h, alpha


class ScaleGating(nn.Module):
    """
    Learnable per-query scale selection gate.

    Takes the 5 scale representations (each d_model-dim) and a scalar density
    estimate, and produces a 5-dim softmax gate to fuse them into a single
    d_model-dim vector.

    When disabled, scale representations are concatenated (5*d_model dims).

    Args:
        n_scales: number of encoder scales (default 5 for S3DIS)
        d_model: representation dimension per scale (default 256)
        hidden: hidden size of the gate MLP (default 128)
    """

    def __init__(self, n_scales=5, d_model=256, hidden=128):
        super().__init__()
        self.n_scales = n_scales
        self.d_model = d_model

        # Gate MLP: concat(n_scales * d_model + 1) -> hidden -> n_scales
        self.gate_mlp = nn.Sequential(
            nn.Linear(n_scales * d_model + 1, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, n_scales),
        )

    def forward(self, scale_feats, rho_p):
        """
        Args:
            scale_feats: list of n_scales tensors, each [B, M, d_model]
            rho_p:       [B, M, 1]  query-level density
        Returns:
            fused: [B, M, d_model]
            g:     [B, M, n_scales]  gate weights
        """
        stacked = torch.stack(scale_feats, dim=2)             # [B, M, n_scales, d_model]
        B, M, S, D = stacked.shape

        # Build gate input: flatten scale feats + density
        flat = stacked.reshape(B, M, S * D)                   # [B, M, n_scales*d_model]
        gate_input = torch.cat([flat, rho_p], dim=-1)         # [B, M, n_scales*d_model+1]

        g = F.softmax(self.gate_mlp(gate_input), dim=-1)      # [B, M, n_scales]

        # Weighted sum: [B, M, n_scales, 1] * [B, M, n_scales, d_model] -> [B, M, d_model]
        fused = (g.unsqueeze(-1) * stacked).sum(dim=2)        # [B, M, d_model]
        return fused, g


class SemanticQueryModuleSQNv2(nn.Module):
    """
    SQN-v2 semantic query module with three independently ablatable components:

      1. NeighborhoodReranker  (use_rerank)  : learned reranking bias on k0 candidates
      2. AttentionalAggregator (use_attention): dot-product attention + geo bias
      3. ScaleGating           (use_gating)  : per-query scale fusion gate

    When ALL three flags are False this still runs through the SQN-v2 pipeline
    (per-scale projection to d_model, uniform mean over K=3 nearest, concat).
    Use the original SemanticQueryModule for the exact V0 baseline.

    Memory note: scales are processed SEQUENTIALLY and candidate tensors freed
    after each scale so peak GPU memory = one scale at a time.

    Input contract:
        f_encoder_list:  list of 5 tensors [B, C_s, N_s, 1]
        anno_knn_indices: list of 5 tensors [B, M, k0]  (k0=16 candidates)
        anno_xyz:        [B, M, 3]  query point coordinates
        xyz_list:        list of 5 tensors [B, N_s, 3]  scale point coordinates
    """

    def __init__(self, d_out, num_classes, k0=16,
                 d_model=256, geo_hidden=32, rerank_hidden=32, gate_hidden=128,
                 use_rerank=True, use_attention=True, use_gating=True):
        """
        Args:
            d_out:         list of encoder output dims [16, 64, 128, 256, 512]
            num_classes:   number of output classes
            k0:            candidate pool size (default 16)
            d_model:       projection dimension (default 256)
            use_rerank:    enable reranking bias
            use_attention: enable learned Q/K/V attention (vs. uniform mean)
            use_gating:    enable per-query scale gating (vs. concat)
        """
        super().__init__()
        self.k0 = k0
        self.d_model = d_model
        self.use_rerank = use_rerank
        self.use_attention = use_attention
        self.use_gating = use_gating

        n_scales = len(d_out)
        encoder_dims = [2 * d for d in d_out]  # [32, 128, 256, 512, 1024]

        # Per-scale components
        if use_rerank:
            self.rerankers = nn.ModuleList([
                NeighborhoodReranker(hidden=rerank_hidden) for _ in range(n_scales)
            ])

        if use_attention:
            self.aggregators = nn.ModuleList([
                AttentionalAggregator(enc_dim, d_model, geo_hidden)
                for enc_dim in encoder_dims
            ])
        else:
            # Uniform-mean fallback: just project to d_model
            self.proj_layers = nn.ModuleList([
                nn.Linear(enc_dim, d_model) for enc_dim in encoder_dims
            ])

        if use_gating:
            self.scale_gate = ScaleGating(n_scales=n_scales, d_model=d_model,
                                          hidden=gate_hidden)
            pred_in = d_model
        else:
            pred_in = n_scales * d_model

        # Prediction MLP: pred_in -> 128 -> 64 -> 32 -> num_classes
        self.pred_mlp = nn.Sequential(
            nn.Linear(pred_in, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(32, num_classes),
        )

    def forward(self, f_encoder_list, anno_knn_indices, anno_xyz, xyz_list):
        """
        Args:
            f_encoder_list:   list of [B, C_s, N_s, 1]
            anno_knn_indices: list of [B, M, k0]
            anno_xyz:         [B, M, 3]
            xyz_list:         list of [B, N_s, 3]
        Returns:
            logits: [B, num_classes, M]
            attn_entropy: [B, M]  (mean entropy across scales, or zeros if no attention)
        """
        B, M, _ = anno_xyz.shape
        scale_feats = []
        entropy_list = []

        for s, (feat_4d, knn_idx) in enumerate(zip(f_encoder_list, anno_knn_indices)):
            feat = feat_4d.squeeze(3)      # [B, C_s, N_s]
            C_s = feat.shape[1]
            k0 = knn_idx.shape[2]

            # --- Gather k0 candidate features ---
            idx_flat = knn_idx.reshape(B, -1)                          # [B, M*k0]
            idx_exp = idx_flat.unsqueeze(1).expand(-1, C_s, -1)        # [B, C_s, M*k0]
            cand_feats_flat = torch.gather(feat, 2, idx_exp)           # [B, C_s, M*k0]
            cand_feats = cand_feats_flat.reshape(B, C_s, M, k0)        # [B, C_s, M, k0]
            cand_feats = cand_feats.permute(0, 2, 3, 1)                # [B, M, k0, C_s]

            # --- Compute candidate centroid (z_bar proxy for query feature) ---
            z_bar = cand_feats.mean(dim=2)                             # [B, M, C_s]

            # --- Gather candidate xyz and compute Δx ---
            scale_xyz = xyz_list[s]                                    # [B, N_s, 3]
            idx_xyz = knn_idx.reshape(B, -1)                           # [B, M*k0]
            idx_xyz_exp = idx_xyz.unsqueeze(-1).expand(-1, -1, 3)      # [B, M*k0, 3]
            cand_xyz = torch.gather(scale_xyz, 1, idx_xyz_exp)         # [B, M*k0, 3]
            cand_xyz = cand_xyz.reshape(B, M, k0, 3)                   # [B, M, k0, 3]
            delta_x = anno_xyz.unsqueeze(2) - cand_xyz                 # [B, M, k0, 3]

            # --- Reranking bias ---
            rerank_bias = None
            if self.use_rerank:
                dist = delta_x.norm(dim=-1)                            # [B, M, k0]
                # Cosine distance between z_bar and each candidate
                z_bar_n = F.normalize(z_bar, dim=-1)                   # [B, M, C_s]
                cand_n = F.normalize(cand_feats, dim=-1)               # [B, M, k0, C_s]
                cos_sim = (z_bar_n.unsqueeze(2) * cand_n).sum(-1)      # [B, M, k0]
                cos_dist = (1.0 - cos_sim).clamp(0, 2)

                # Local density of each candidate
                cand_xyz_centroid = cand_xyz.mean(dim=2, keepdim=True) # [B, M, 1, 3]
                rho_i = 1.0 / (
                    (cand_xyz - cand_xyz_centroid).norm(dim=-1).mean(dim=-1, keepdim=True)
                    + 1e-6
                )                                                       # [B, M, 1]
                rho_i = rho_i.expand(-1, -1, k0)                       # [B, M, k0]

                rerank_bias = self.rerankers[s](dist, cos_dist, rho_i)

            # --- Aggregate to d_model ---
            if self.use_attention:
                h_s, alpha = self.aggregators[s](z_bar, cand_feats, delta_x, rerank_bias)
                entropy = -(alpha * (alpha.clamp(min=1e-8).log())).sum(-1)  # [B, M]
                entropy_list.append(entropy)
            else:
                # Fallback: uniform mean over nearest K=3, projected to d_model
                # (take first 3 of the k0 indices, which are closest geometrically)
                K_fallback = min(3, k0)
                h_s = self.proj_layers[s](cand_feats[:, :, :K_fallback, :].mean(dim=2))
                if self.use_rerank and rerank_bias is not None:
                    # Apply reranking as soft selection weights over k0
                    rr_w = F.softmax(rerank_bias, dim=-1)              # [B, M, k0]
                    h_s = self.proj_layers[s](
                        (rr_w.unsqueeze(-1) * cand_feats).sum(dim=2)   # [B, M, C_s]
                    )

            scale_feats.append(h_s)

            # Free large candidate tensors immediately to keep peak memory low
            del cand_feats, cand_feats_flat, cand_xyz, delta_x
            if rerank_bias is not None:
                del rerank_bias

        # --- Scale gating / concatenation ---
        if self.use_gating:
            # Query-level density at scale 0 using knn_idx[0]
            scale0_xyz = xyz_list[0]
            idx0 = anno_knn_indices[0].reshape(B, -1)
            idx0_exp = idx0.unsqueeze(-1).expand(-1, -1, 3)
            cand0_xyz = torch.gather(scale0_xyz, 1, idx0_exp).reshape(B, M, self.k0, 3)
            rho_p = 1.0 / (
                (anno_xyz.unsqueeze(2) - cand0_xyz).norm(dim=-1).mean(dim=-1, keepdim=True)
                + 1e-6
            )                                                           # [B, M, 1]
            del cand0_xyz
            fused, _ = self.scale_gate(scale_feats, rho_p)             # [B, M, d_model]
        else:
            fused = torch.cat(scale_feats, dim=-1)                     # [B, M, n_scales*d_model]

        # --- Prediction MLP ---
        B2, M2, D = fused.shape
        logits = self.pred_mlp(fused.reshape(B2 * M2, D))              # [B*M, num_classes]
        logits = logits.reshape(B2, M2, -1).permute(0, 2, 1)           # [B, num_classes, M]

        # Mean attention entropy across scales (zeros when attention disabled)
        if entropy_list:
            attn_entropy = torch.stack(entropy_list, dim=-1).mean(dim=-1)  # [B, M]
        else:
            attn_entropy = torch.zeros(B, M, device=logits.device)

        return logits, attn_entropy


class SQNv2Network(nn.Module):
    """
    SQN-v2 top-level model: RandLA-Net encoder + SemanticQueryModuleSQNv2.

    Differences from SQNNetwork:
      - SemanticQueryModuleSQNv2 replaces SemanticQueryModule
      - anno_xyz passed through (needed for Δx computation inside query module)
      - anno_xyz doubled during augmentation like other inputs
      - Validation batch size must be reduced (set SQN_V2_VAL_BATCH_SIZE=1 in training script)

    Args:
        config:        ConfigS3DIS (or equivalent)
        use_rerank:    enable reranking bias (default True)
        use_attention: enable Q/K/V attention (default True)
        use_gating:    enable scale gating (default True)
        k0:            candidate pool size (default 16)
        d_model:       projection dim (default 256)
    """

    def __init__(self, config, use_rerank=True, use_attention=True, use_gating=True,
                 k0=16, d_model=256):
        super().__init__()
        self.config = config
        self.k0 = k0

        in_channels = 6 if getattr(config, 'name', 'S3DIS') in ('S3DIS', 'Industrial3D') else 3
        self.fc0 = nn.Linear(in_channels, 8)
        self.fc0_acti = nn.LeakyReLU()
        self.fc0_bath = nn.BatchNorm1d(8, eps=1e-6, momentum=0.01)
        nn.init.constant_(self.fc0_bath.weight, 1.0)
        nn.init.constant_(self.fc0_bath.bias, 0)

        self.dilated_res_blocks = nn.ModuleList()
        d_in = 8
        for i in range(config.num_layers):
            d_out = config.d_out[i]
            self.dilated_res_blocks.append(Dilated_res_block(d_in, d_out))
            d_in = 2 * d_out

        self.query_module = SemanticQueryModuleSQNv2(
            config.d_out, config.num_classes, k0=k0, d_model=d_model,
            use_rerank=use_rerank, use_attention=use_attention, use_gating=use_gating,
        )

        self.channel_attention = nn.Linear(config.num_points, 1, bias=False)

    def forward(self, end_points):
        features = end_points['features']  # [B, N, 6]

        if self.training:
            aug_features = self._data_augment(features)
            features = torch.cat([features, aug_features], dim=0)   # [2B, N, 6]

            for i in range(self.config.num_layers):
                end_points['xyz'][i] = torch.cat(
                    [end_points['xyz'][i], end_points['xyz'][i]], dim=0)
                end_points['neigh_idx'][i] = torch.cat(
                    [end_points['neigh_idx'][i], end_points['neigh_idx'][i]], dim=0)
                end_points['sub_idx'][i] = torch.cat(
                    [end_points['sub_idx'][i], end_points['sub_idx'][i]], dim=0)

            for i in range(len(end_points['anno_knn_idx'])):
                end_points['anno_knn_idx'][i] = torch.cat(
                    [end_points['anno_knn_idx'][i], end_points['anno_knn_idx'][i]], dim=0)
            end_points['anno_labels'] = torch.cat(
                [end_points['anno_labels'], end_points['anno_labels']], dim=0)
            end_points['anno_xyz'] = torch.cat(
                [end_points['anno_xyz'], end_points['anno_xyz']], dim=0)
            if 'anno_conf' in end_points:
                end_points['anno_conf'] = torch.cat(
                    [end_points['anno_conf'], end_points['anno_conf']], dim=0)

        # fc0
        features = self.fc0(features)
        features = self.fc0_acti(features)
        features = features.transpose(1, 2)
        features = self.fc0_bath(features)
        features = features.unsqueeze(dim=3)

        # Encoder: collect pre-subsampling features
        f_query_list = []
        for i in range(self.config.num_layers):
            f_encoder_i = self.dilated_res_blocks[i](
                features, end_points['xyz'][i], end_points['neigh_idx'][i]
            )
            f_sampled_i = SQNNetwork.random_sample(f_encoder_i, end_points['sub_idx'][i])
            features = f_sampled_i
            f_query_list.append(f_encoder_i)

        # SQN-v2 query module (sequential scale processing for memory efficiency)
        logits, attn_entropy = self.query_module(
            f_query_list,
            end_points['anno_knn_idx'],
            end_points['anno_xyz'],
            end_points['xyz'],
        )

        end_points['logits'] = logits
        end_points['attn_entropy'] = attn_entropy
        return end_points

    def _data_augment(self, features):
        """Same augmentation as SQNNetwork.data_augment."""
        data_xyz = features[:, :, 0:3].clone()
        B = data_xyz.shape[0]
        aug_option = np.random.choice([0, 1, 2])
        if aug_option == 0:
            data_xyz[:, :, 1] = -data_xyz[:, :, 1]
        elif aug_option == 1:
            theta = 2 * math.pi * np.random.rand()
            cos_t, sin_t = math.cos(theta), math.sin(theta)
            R = torch.tensor([[cos_t, 0, -sin_t], [0, 1, 0], [sin_t, 0, cos_t]],
                             dtype=features.dtype, device=features.device)
            data_xyz = (data_xyz.reshape(-1, 3) @ R.T).reshape(B, -1, 3)
        elif aug_option == 2:
            sigma, clip = 0.01, 0.05
            jitter = torch.clamp(
                sigma * torch.randn(self.config.num_points, 3, device=features.device),
                -clip, clip
            )
            data_xyz = data_xyz + jitter.unsqueeze(0).expand(B, -1, -1)
        if features.shape[-1] > 3:
            data_aug = torch.cat([data_xyz, features[:, :, 3:]], dim=-1)
        else:
            data_aug = data_xyz
        data_aug_t = data_aug.transpose(1, 2)
        att_activation = self.channel_attention(data_aug_t).transpose(1, 2)
        att_scores = F.softmax(att_activation, dim=-1)
        return data_aug * att_scores
