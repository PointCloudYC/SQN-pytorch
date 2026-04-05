"""
SQN-specific S3DIS dataset loader.

Key differences from s3dis_dataset.py:
1. Labels shifted +1 (0=unlabeled, 1-13=semantic classes), num_classes=14
2. Sparse annotation: training labels randomly set to 0 (unlabeled)
3. Fixed M annotated points per batch (up/downsampled)
4. Pre-computes KNN indices for query module at each encoder scale
5. Skips training batches with no annotated points
"""

import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy
# Numpy 2.x compatibility for unpickling
try:
    import numpy._core
except ImportError:
    if hasattr(numpy, 'core'):
        sys.modules['numpy._core'] = numpy.core

# Sklearn 1.7 compatibility
try:
    import sklearn.neighbors._dist_metrics
except ImportError:
    try:
        import sklearn.metrics._dist_metrics
        sys.modules['sklearn.neighbors._dist_metrics'] = sklearn.metrics._dist_metrics
    except ImportError:
        pass

from randlanet.helper_tool import DataProcessing as DP
from randlanet.helper_tool import ConfigS3DIS as cfg
from os.path import join
import numpy as np
import time, pickle, glob, os
from randlanet.helper_ply import read_ply
from torch.utils.data import DataLoader, Dataset
import torch


class S3DIS_SQN(Dataset):
    """S3DIS dataset with SQN-specific label handling."""

    def __init__(self, test_area_idx=5, labeled_point='0.1%', retrain=False, pseudo_label_dir=None,
                 pseudo_label_ratio=0.01):
        """
        Args:
            test_area_idx: which area to use for validation (1-6)
            labeled_point: annotation density.
                '%' suffix = percentage (e.g., '0.1%', '1%', '10%', '100%')
                integer string = per-class count (e.g., '1', '10')
            retrain: if True, load pseudo-labels and merge with sparse labels
            pseudo_label_dir: directory containing pseudo-label PLY files (required if retrain=True)
        """
        self.name = 'S3DIS'
        self.path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
        self.labeled_point = labeled_point
        self.retrain = retrain
        self.pseudo_label_dir = pseudo_label_dir
        self.pseudo_label_ratio = pseudo_label_ratio

        # SQN label convention: 0=unlabeled, 1-13=semantic classes
        # NOTE: num_classes for the MODEL stays 13 (valid semantic classes only).
        # Label 0 is filtered in the loss function. The reducing_list in
        # compute_sqn_loss maps labels 1-13 -> 0-12 for the 13-class model.
        self.label_to_names = {0: 'unlabel',
                               1: 'ceiling',
                               2: 'floor',
                               3: 'wall',
                               4: 'beam',
                               5: 'column',
                               6: 'window',
                               7: 'door',
                               8: 'table',
                               9: 'chair',
                               10: 'sofa',
                               11: 'bookcase',
                               12: 'board',
                               13: 'clutter'}
        self.num_classes = len(self.label_to_names)  # 14 (dataset-level, includes unlabeled)
        self.label_values = np.sort([k for k, v in self.label_to_names.items()])
        self.label_to_idx = {l: i for i, l in enumerate(self.label_values)}
        self.ignored_labels = np.array([0])  # label 0 = unlabeled

        cfg.ignored_label_inds = [self.label_to_idx[ign_label] for ign_label in self.ignored_labels]
        cfg.num_classes = 13  # Model outputs 13 classes (matching TF SQN ConfigS3DIS)
        cfg.name = 'S3DIS'

        # Compute num_with_anno_per_batch (fixed M per batch)
        if '%' in labeled_point:
            r = float(labeled_point[:-1]) / 100
            self.num_with_anno_per_batch = max(int(cfg.num_points * r), 1)
        else:
            # Per-class mode: M = num_valid_classes (13, excluding unlabeled)
            self.num_with_anno_per_batch = cfg.num_classes  # 13

        self.num_per_class = np.zeros(self.num_classes, dtype=np.int64)

        self.val_split = 'Area_' + str(test_area_idx)
        self.all_files = np.sort(glob.glob(join(self.path, 'original_ply', '*.ply')))
        self.size = len(self.all_files)

        # Initiate containers
        self.val_proj = []
        self.val_labels = []
        self.possibility = {}
        self.min_possibility = {}
        self.input_trees = {'training': [], 'validation': []}
        self.input_colors = {'training': [], 'validation': []}
        self.input_labels = {'training': [], 'validation': []}
        self.input_confs = {'training': [], 'validation': []}  # per-point teacher confidence
        self.input_names = {'training': [], 'validation': []}
        self.load_sub_sampled_clouds(cfg.sub_grid_size)

        # Remove count of ignored label (0) from num_per_class for class weight computation
        # num_per_class[0] is the unlabeled count, which we discard
        num_per_class_valid = np.delete(self.num_per_class, 0)
        # Compute class weights from annotated labels (13 valid classes)
        cfg.class_weights = DP.get_class_weights(num_per_class_valid, mode='wce')

        print('Size of training : ', len(self.input_colors['training']))
        print('Size of validation : ', len(self.input_colors['validation']))
        print(f'Labeled point: {labeled_point}, M per batch: {self.num_with_anno_per_batch}')
        print(f'Class weights shape: {cfg.class_weights.shape}')

    def load_sub_sampled_clouds(self, sub_grid_size):
        tree_path = join(self.path, 'input_{:.3f}'.format(sub_grid_size))
        for i, file_path in enumerate(self.all_files):
            t0 = time.time()
            cloud_name = file_path.split('/')[-1][:-4]
            if self.val_split in cloud_name:
                cloud_split = 'validation'
            else:
                cloud_split = 'training'

            # Name of the input files
            kd_tree_file = join(tree_path, '{:s}_KDTree.pkl'.format(cloud_name))
            sub_ply_file = join(tree_path, '{:s}.ply'.format(cloud_name))

            data = read_ply(sub_ply_file)
            sub_colors = np.vstack((data['red'], data['green'], data['blue'])).T

            # SQN: shift labels +1 (0 reserved for unlabeled)
            sub_labels = data['class'] + 1  # now 1-13 for semantic classes
            # Default confidence: 1.0 for all labeled points (GT or full supervision)
            sub_conf = np.ones(len(sub_labels), dtype=np.float32)

            # ======================================== #
            #       Random Sparse Annotation           #
            # ======================================== #
            if cloud_split == 'training':
                # Accumulate per-class counts from FULL labels BEFORE sparsification
                # (matches TF SQN: class weights computed from full dataset distribution)
                self.num_per_class += np.bincount(
                    sub_labels.astype(np.int64), minlength=self.num_classes
                )

                if '%' in self.labeled_point:
                    num_pts = len(sub_labels)
                    r = float(self.labeled_point[:-1]) / 100
                    num_with_anno = max(int(num_pts * r), 1)
                    num_without_anno = num_pts - num_with_anno
                    idx_without_anno = np.random.choice(num_pts, num_without_anno, replace=False)
                    sub_labels[idx_without_anno] = 0  # set to unlabeled
                else:
                    # Per-class mode: keep exactly N labeled points per class
                    num_keep = int(self.labeled_point)
                    for c in range(self.num_classes):
                        ind_per_class = np.where(sub_labels == c)[0]
                        num_per_class = len(ind_per_class)
                        if num_per_class > 0 and c != 0:  # skip unlabeled class
                            num_with_anno = min(num_keep, num_per_class)
                            num_without_anno = num_per_class - num_with_anno
                            if num_without_anno > 0:
                                idx_without_anno = np.random.choice(
                                    ind_per_class, num_without_anno, replace=False
                                )
                                sub_labels[idx_without_anno] = 0

                # ======================================== #
                #  Retrain with pseudo-labels (Phase 4)    #
                # ======================================== #
                # Matching official TF SQN main_S3DIS.py retrain logic:
                # 1. Load pseudo-labels (filtered predictions saved by gen_pseudo)
                # 2. Original sparse labels override pseudo-labels
                # 3. M updated to num_points * pseudo_label_ratio
                # Initialize confidence: 1.0 for GT-labeled, 0.0 for unlabeled
                sub_conf = np.where(sub_labels != 0, 1.0, 0.0).astype(np.float32)

                if self.retrain and self.pseudo_label_dir is not None:
                    pseudo_file = os.path.join(self.pseudo_label_dir, cloud_name + '.ply')
                    if os.path.exists(pseudo_file):
                        pseudo_data = read_ply(pseudo_file)
                        pseudo_label = pseudo_data['pred'].astype(np.int64)
                        # Load per-point teacher confidence if available (new format)
                        if 'conf' in pseudo_data.dtype.names:
                            pseudo_conf = pseudo_data['conf'].astype(np.float32)
                        else:
                            # Legacy PLY without conf: assign 1.0 to trusted points
                            pseudo_conf = (pseudo_label > 0).astype(np.float32)
                        # Original sparse GT labels override pseudo-labels (and get conf=1.0)
                        orig_gt_mask = sub_labels != 0
                        pseudo_label[orig_gt_mask] = sub_labels[orig_gt_mask]
                        pseudo_conf[orig_gt_mask] = 1.0
                        sub_labels = pseudo_label
                        sub_conf = pseudo_conf
                        self.num_with_anno_per_batch = int(cfg.num_points * self.pseudo_label_ratio)
                    else:
                        print(f'WARNING: pseudo-label file not found: {pseudo_file}')

            # Read pkl with search tree
            with open(kd_tree_file, 'rb') as f:
                search_tree = pickle.load(f)

            self.input_trees[cloud_split] += [search_tree]
            self.input_colors[cloud_split] += [sub_colors]
            self.input_labels[cloud_split] += [sub_labels]
            self.input_confs[cloud_split] += [sub_conf]
            self.input_names[cloud_split] += [cloud_name]

            size = sub_colors.shape[0] * 4 * 7
            print('{:s} {:.1f} MB loaded in {:.1f}s'.format(
                kd_tree_file.split('/')[-1], size * 1e-6, time.time() - t0))

        print('\nPreparing reprojected indices for testing')

        # Get validation and test reprojected indices
        for i, file_path in enumerate(self.all_files):
            t0 = time.time()
            cloud_name = file_path.split('/')[-1][:-4]
            if self.val_split in cloud_name:
                proj_file = join(tree_path, '{:s}_proj.pkl'.format(cloud_name))
                with open(proj_file, 'rb') as f:
                    proj_idx, labels = pickle.load(f)
                self.val_proj += [proj_idx]
                self.val_labels += [labels]
                print('{:s} done in {:.1f}s'.format(cloud_name, time.time() - t0))

    def __getitem__(self, idx):
        pass

    def __len__(self):
        return self.size


class S3DISSampler_SQN(Dataset):
    """SQN sampler: yields annotated point xyz/labels alongside full point clouds."""

    def __init__(self, dataset, split='training'):
        self.dataset = dataset
        self.split = split
        self.possibility = {}
        self.min_possibility = {}
        self.num_with_anno_per_batch = dataset.num_with_anno_per_batch

        # 'pseudo_train' split: reads from training clouds but uses validation-mode
        # sampling (all points as queries) for pseudo-label generation
        if split == 'pseudo_train':
            self.data_split = 'training'  # source data
            self.query_mode = 'validation'  # all-point queries
            self.num_per_epoch = cfg.val_steps * cfg.val_batch_size
        elif split == 'training':
            self.data_split = 'training'
            self.query_mode = 'training'
            self.num_per_epoch = cfg.train_steps * cfg.batch_size
        elif split == 'validation':
            self.data_split = 'validation'
            self.query_mode = 'validation'
            self.num_per_epoch = cfg.val_steps * cfg.val_batch_size
        else:
            raise ValueError(f'Unknown split: {split}')

        data_key = self.data_split
        self.possibility[data_key] = []
        self.min_possibility[data_key] = []
        for i, tree in enumerate(self.dataset.input_colors[data_key]):
            self.possibility[data_key] += [np.random.rand(tree.data.shape[0]) * 1e-3]
            self.min_possibility[data_key] += [float(np.min(self.possibility[data_key][-1]))]

    def __getitem__(self, item):
        result = self.spatially_regular_gen(item, self.data_split)
        return result

    def __len__(self):
        return self.num_per_epoch

    def spatially_regular_gen(self, item, split):
        # Choose a random cloud
        cloud_idx = int(np.argmin(self.min_possibility[split]))

        # choose the point with the minimum of possibility as query point
        point_ind = np.argmin(self.possibility[split][cloud_idx])

        # Get all points within the cloud from tree structure
        points = np.array(self.dataset.input_trees[split][cloud_idx].data, copy=False)

        # Center point of input region
        center_point = points[point_ind, :].reshape(1, -1)

        # Add noise to the center point
        noise = np.random.normal(scale=cfg.noise_init / 10, size=center_point.shape)
        pick_point = center_point + noise.astype(center_point.dtype)

        if len(points) < cfg.num_points:
            queried_idx = self.dataset.input_trees[split][cloud_idx].query(
                pick_point, k=len(points))[1][0]
        else:
            queried_idx = self.dataset.input_trees[split][cloud_idx].query(
                pick_point, k=cfg.num_points)[1][0]

        # Shuffle index
        queried_idx = DP.shuffle_idx(queried_idx)
        queried_pc_xyz = points[queried_idx]
        queried_pc_xyz = queried_pc_xyz - pick_point
        queried_pc_colors = self.dataset.input_colors[split][cloud_idx][queried_idx]
        queried_pc_labels = self.dataset.input_labels[split][cloud_idx][queried_idx]
        queried_pc_conf = self.dataset.input_confs[split][cloud_idx][queried_idx]

        # Update the possibility of the selected points
        dists = np.sum(np.square(
            (points[queried_idx] - pick_point).astype(np.float32)), axis=1)
        delta = np.square(1 - dists / np.max(dists))
        self.possibility[split][cloud_idx][queried_idx] += delta
        self.min_possibility[split][cloud_idx] = float(
            np.min(self.possibility[split][cloud_idx]))

        # up_sampled with replacement if not enough points
        if len(points) < cfg.num_points:
            num_in = len(queried_pc_conf)
            queried_pc_xyz, queried_pc_colors, queried_idx, queried_pc_labels = \
                DP.data_aug(queried_pc_xyz, queried_pc_colors, queried_pc_labels,
                            queried_idx, cfg.num_points)
            # Upsample conf with same duplication strategy as DP.data_aug
            dup = np.random.choice(num_in, cfg.num_points - num_in)
            queried_pc_conf = queried_pc_conf[np.concatenate([np.arange(num_in), dup])]

        # ============ SQN: extract annotated points ============
        if self.query_mode == 'training':
            # Skip batches with only unlabeled points (<=1 unique label)
            unique_labels = np.unique(queried_pc_labels)
            if len(unique_labels) <= 1:
                # Retry with a different sample (recursive, will pick a new cloud/point)
                return self.spatially_regular_gen(item, split)

            # Extract annotated point indices
            idx_with_anno = np.where(queried_pc_labels != 0)[0]  # 0 = unlabeled
            num_with_anno = len(idx_with_anno)
            M = self.num_with_anno_per_batch

            # Fix M annotated points per batch by up/downsampling
            if num_with_anno > M:
                idx_with_anno = np.random.choice(idx_with_anno, M, replace=False)
            elif num_with_anno < M:
                if num_with_anno == 0:
                    # Edge case: no annotated points, retry
                    return self.spatially_regular_gen(item, split)
                dup_idx = np.random.choice(idx_with_anno,
                                           M - num_with_anno, replace=True)
                idx_with_anno = np.concatenate([idx_with_anno, dup_idx], axis=0)

            anno_xyz = queried_pc_xyz[idx_with_anno]        # [M, 3]
            anno_labels = queried_pc_labels[idx_with_anno]  # [M]
            anno_conf = queried_pc_conf[idx_with_anno]      # [M]
        else:
            # Validation: ALL points are "annotated" for dense prediction
            anno_xyz = queried_pc_xyz         # [N, 3]
            anno_labels = queried_pc_labels   # [N]
            anno_conf = queried_pc_conf       # [N] (all 1.0 for GT)

        # Convert to tensors
        queried_pc_xyz = torch.from_numpy(queried_pc_xyz).float()
        queried_pc_colors = torch.from_numpy(queried_pc_colors).float()
        queried_pc_labels = torch.from_numpy(queried_pc_labels).long()
        queried_idx = torch.from_numpy(queried_idx).float()
        cloud_idx = torch.from_numpy(np.array([cloud_idx], dtype=np.int32)).float()
        anno_xyz_t = torch.from_numpy(anno_xyz.copy()).float()
        anno_labels_t = torch.from_numpy(anno_labels.copy()).long()
        anno_conf_t = torch.from_numpy(anno_conf.copy()).float()

        pc = torch.cat((queried_pc_xyz, queried_pc_colors), 1)

        return pc, queried_pc_labels, queried_idx, cloud_idx, anno_xyz_t, anno_labels_t, anno_conf_t

    def tf_map_sqn(self, batch_xyz, batch_features, batch_label,
                   batch_pc_idx, batch_cloud_idx, batch_anno_xyz, batch_anno_labels):
        """
        Same as tf_map but also computes KNN indices for the query module.
        """
        batch_features = np.concatenate([batch_xyz, batch_features], axis=-1)
        input_points = []
        input_neighbors = []
        input_pools = []
        input_up_samples = []

        for i in range(cfg.num_layers):
            neighbour_idx = DP.knn_search(batch_xyz, batch_xyz, cfg.k_n)
            sub_points = batch_xyz[:, :batch_xyz.shape[1] // cfg.sub_sampling_ratio[i], :]
            pool_i = neighbour_idx[:, :batch_xyz.shape[1] // cfg.sub_sampling_ratio[i], :]
            up_i = DP.knn_search(sub_points, batch_xyz, 1)
            input_points.append(batch_xyz)
            input_neighbors.append(neighbour_idx)
            input_pools.append(pool_i)
            input_up_samples.append(up_i)
            batch_xyz = sub_points

        # ============ SQN: KNN from each scale to annotated points ============
        sqn_k = getattr(cfg, 'sqn_k', 3)
        anno_knn_indices = []
        for scale_xyz in input_points:
            knn_idx = DP.knn_search(scale_xyz, batch_anno_xyz, sqn_k)  # [B, M, K]
            anno_knn_indices.append(knn_idx)

        input_list = input_points + input_neighbors + input_pools + input_up_samples
        input_list += [batch_features, batch_label, batch_pc_idx, batch_cloud_idx]

        return input_list, anno_knn_indices

    def collate_fn(self, batch):
        selected_pc, selected_labels, selected_idx, cloud_ind = [], [], [], []
        anno_xyz_list, anno_labels_list, anno_conf_list = [], [], []

        for i in range(len(batch)):
            selected_pc.append(batch[i][0])
            selected_labels.append(batch[i][1])
            selected_idx.append(batch[i][2])
            cloud_ind.append(batch[i][3])
            anno_xyz_list.append(batch[i][4])
            anno_labels_list.append(batch[i][5])
            anno_conf_list.append(batch[i][6])

        selected_pc = np.stack(selected_pc)
        selected_labels = np.stack(selected_labels)
        selected_idx = np.stack(selected_idx)
        cloud_ind = np.stack(cloud_ind)
        batch_anno_xyz = np.stack(anno_xyz_list)
        batch_anno_labels = np.stack(anno_labels_list)
        batch_anno_conf = np.stack(anno_conf_list)

        selected_xyz = selected_pc[:, :, 0:3]
        selected_features = selected_pc[:, :, 3:6]

        flat_inputs, anno_knn_indices = self.tf_map_sqn(
            selected_xyz, selected_features, selected_labels,
            selected_idx, cloud_ind, batch_anno_xyz, batch_anno_labels
        )

        num_layers = cfg.num_layers
        inputs = {}
        inputs['xyz'] = []
        for tmp in flat_inputs[:num_layers]:
            inputs['xyz'].append(torch.from_numpy(tmp).float())
        inputs['neigh_idx'] = []
        for tmp in flat_inputs[num_layers: 2 * num_layers]:
            inputs['neigh_idx'].append(torch.from_numpy(tmp).long())
        inputs['sub_idx'] = []
        for tmp in flat_inputs[2 * num_layers:3 * num_layers]:
            inputs['sub_idx'].append(torch.from_numpy(tmp).long())
        inputs['interp_idx'] = []
        for tmp in flat_inputs[3 * num_layers:4 * num_layers]:
            inputs['interp_idx'].append(torch.from_numpy(tmp).long())

        inputs['features'] = torch.from_numpy(flat_inputs[4 * num_layers]).float()
        inputs['labels'] = torch.from_numpy(flat_inputs[4 * num_layers + 1]).long()
        inputs['input_inds'] = torch.from_numpy(flat_inputs[4 * num_layers + 2]).long()
        inputs['cloud_inds'] = torch.from_numpy(flat_inputs[4 * num_layers + 3]).long()

        # SQN-specific: annotated point KNN indices, labels, xyz
        inputs['anno_knn_idx'] = []
        for knn_idx in anno_knn_indices:
            inputs['anno_knn_idx'].append(torch.from_numpy(knn_idx).long())
        inputs['anno_labels'] = torch.from_numpy(batch_anno_labels).long()
        inputs['anno_conf'] = torch.from_numpy(batch_anno_conf).float()
        inputs['anno_xyz'] = torch.from_numpy(batch_anno_xyz).float()

        return inputs


if __name__ == '__main__':
    # Test the SQN dataset
    dataset = S3DIS_SQN(test_area_idx=5, labeled_point='0.1%')
    train_sampler = S3DISSampler_SQN(dataset, split='training')
    val_sampler = S3DISSampler_SQN(dataset, split='validation')

    train_loader = DataLoader(
        train_sampler, batch_size=cfg.batch_size, shuffle=True,
        drop_last=True, collate_fn=train_sampler.collate_fn
    )
    val_loader = DataLoader(
        val_sampler, batch_size=cfg.val_batch_size, shuffle=True,
        drop_last=True, collate_fn=val_sampler.collate_fn
    )

    print('\n--- Training batch ---')
    for data in train_loader:
        print('features:', data['features'].shape)
        print('labels:', data['labels'].shape)
        print('anno_labels:', data['anno_labels'].shape)
        print('anno_knn_idx[0]:', data['anno_knn_idx'][0].shape)
        print('num anno_knn scales:', len(data['anno_knn_idx']))
        break

    print('\n--- Validation batch ---')
    for data in val_loader:
        print('features:', data['features'].shape)
        print('labels:', data['labels'].shape)
        print('anno_labels:', data['anno_labels'].shape)
        print('anno_knn_idx[0]:', data['anno_knn_idx'][0].shape)
        break
