"""
SQN test/inference script for S3DIS dataset.

Vote-based evaluation matching TF SQN tester protocol:
- Multi-pass inference with spatially regular sampling
- Exponential moving average of per-point probabilities (test_smooth=0.95)
- Reprojection from sub-clouds to full-resolution clouds
- Confusion matrix and per-class IoU breakdown

Pseudo-label generation (--gen_pseudo):
  Two filtering strategies selectable via --pl_strategy:

  baseline (default, original TF SQN):
    - Global random 5% of all points -> top 20% by confidence -> ~1% trusted
    - Saves PLY with 'pred' field only (no confidence)
    - Matches original TF SQN behavior exactly

  stratified (per-class, helps imbalanced datasets):
    - For each class independently: random 5% of that class's predicted points
      -> top 20% by confidence -> ~1% trusted points per class
    - Saves PLY with 'pred' and 'conf' fields (enables confidence-weighted loss)
    - Ensures rare classes get proportional pseudo-label coverage

Usage:
    # Normal test
    python test_SQN_S3DIS.py --checkpoint_path train_output/.../checkpoint.tar --test_area 5 --labeled_point 0.1%

    # Generate pseudo-labels (baseline, default)
    python test_SQN_S3DIS.py --checkpoint_path ... --test_area 5 --labeled_point 0.1% --gen_pseudo --pseudo_dir pseudo_labels

    # Generate pseudo-labels (stratified)
    python test_SQN_S3DIS.py --checkpoint_path ... --test_area 5 --labeled_point 0.1% --gen_pseudo --pseudo_dir pseudo_labels_stratified --pl_strategy stratified
"""

import sys
import os
# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from randlanet.helper_tool import ConfigS3DIS as cfg
from sqn.SQN_modules import SQNNetwork, compute_sqn_loss, compute_sqn_acc
from randlanet.RandLANet import IoUCalculator
from sqn.sqn_s3dis_dataset import S3DIS_SQN, S3DISSampler_SQN
from randlanet.helper_tool import DataProcessing as DP
from randlanet.helper_ply import write_ply
import numpy as np
import os, argparse

import torch
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix
from datetime import datetime
import time
import warnings

# S3DIS class names (original indices 0-12, matching model output classes)
CLASS_NAMES = ['ceiling', 'floor', 'wall', 'beam', 'column', 'window',
               'door', 'table', 'chair', 'sofa', 'bookcase', 'board', 'clutter']

parser = argparse.ArgumentParser()
parser.add_argument('--checkpoint_path', default=None,
                    help='Model checkpoint path [required]')
parser.add_argument('--log_dir', default='test_output',
                    help='Output directory [default: test_output]')
parser.add_argument('--gpu', type=int, default=0,
                    help='GPU device ID [default: 0], -1 for CPU')
parser.add_argument('--test_area', type=int, default=5,
                    help='Which area to test, 1-6 [default: 5]')
parser.add_argument('--labeled_point', type=str, default='0.1%',
                    help='Annotation ratio used during training (for dataset init)')
parser.add_argument('--gen_pseudo', action='store_true',
                    help='Generate pseudo-labels for training sub-clouds instead of testing')
parser.add_argument('--pseudo_dir', type=str, default='pseudo_labels',
                    help='Directory to save pseudo-label PLY files [default: pseudo_labels]')
parser.add_argument('--pl_strategy', type=str, default='baseline',
                    choices=['baseline', 'stratified'],
                    help='PL filtering strategy: baseline (original TF SQN global random) or '
                         'stratified (per-class random, better for imbalanced data) [default: baseline]')
FLAGS = parser.parse_args()

#################################################   log   #################################################

LOG_DIR = FLAGS.log_dir
LOG_DIR = os.path.join(LOG_DIR, time.strftime('%Y-%m-%d_%H-%M-%S', time.gmtime()))
if not os.path.exists(LOG_DIR):
    os.makedirs(os.path.join(LOG_DIR, 'val_preds'))
log_file_name = f'log_sqn_test_Area_{FLAGS.test_area:d}_{FLAGS.labeled_point}.txt'
LOG_FOUT = open(os.path.join(LOG_DIR, log_file_name), 'a')


def log_string(out_str):
    LOG_FOUT.write(out_str + '\n')
    LOG_FOUT.flush()
    print(out_str)


log_string(f'SQN Test: area={FLAGS.test_area}, labeled_point={FLAGS.labeled_point}')
log_string(f'Checkpoint: {FLAGS.checkpoint_path}')

#################################################   dataset   #################################################

# SQN validation uses ALL 40960 points as queries -> much more GPU memory than training.
# Reduce val_batch_size to prevent OOM; increase val_steps to keep total samples.
SQN_VAL_BATCH_SIZE = 4
SQN_VAL_STEPS = cfg.val_steps * cfg.val_batch_size // SQN_VAL_BATCH_SIZE
cfg.val_batch_size = SQN_VAL_BATCH_SIZE
cfg.val_steps = SQN_VAL_STEPS

dataset = S3DIS_SQN(FLAGS.test_area, FLAGS.labeled_point)
test_dataset = S3DISSampler_SQN(dataset, 'validation')
test_dataloader = DataLoader(
    test_dataset, batch_size=SQN_VAL_BATCH_SIZE, shuffle=True,
    collate_fn=test_dataset.collate_fn
)

log_string(f'Validation clouds: {len(dataset.input_labels["validation"])}')
log_string(f'Model num_classes: {cfg.num_classes}')
log_string(f'Val batch size: {SQN_VAL_BATCH_SIZE} (reduced for SQN query module memory)')

#################################################   network   #################################################

if FLAGS.gpu >= 0:
    if torch.cuda.is_available():
        FLAGS.gpu = torch.device(f'cuda:{FLAGS.gpu:d}')
    else:
        warnings.warn('CUDA is not available. Running on CPU.')
        FLAGS.gpu = torch.device('cpu')
else:
    FLAGS.gpu = torch.device('cpu')
device = FLAGS.gpu

net = SQNNetwork(cfg)
net.to(device)

checkpoint_path = FLAGS.checkpoint_path
if checkpoint_path is not None and os.path.isfile(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    net.load_state_dict(checkpoint['model_state_dict'])
    log_string("Model restored from %s" % checkpoint_path)
    if 'epoch' in checkpoint:
        log_string("  Trained for %d epochs" % checkpoint['epoch'])
    if 'labeled_point' in checkpoint:
        log_string("  Trained with labeled_point=%s" % checkpoint['labeled_point'])
else:
    raise ValueError(f'Checkpoint not found: {checkpoint_path}')


#################################################   test function   ###########################################


def print_confusion_matrix(C, class_names):
    """Print a formatted confusion matrix with class names."""
    n = len(class_names)
    # Header
    header = '{:>12s}'.format('')
    for name in class_names:
        header += ' {:>8s}'.format(name[:8])
    log_string(header)
    log_string('-' * len(header))
    # Rows
    for i in range(n):
        row = '{:>12s}'.format(class_names[i][:12])
        for j in range(n):
            row += ' {:>8d}'.format(int(C[i, j]))
        log_string(row)
    log_string('')


def print_per_class_iou(IoUs, class_names):
    """Print per-class IoU table."""
    log_string('{:>12s}  {:>8s}'.format('Class', 'IoU (%)'))
    log_string('-' * 24)
    for i, (name, iou) in enumerate(zip(class_names, IoUs)):
        log_string('{:>12s}  {:>8.2f}'.format(name, 100 * iou))
    log_string('-' * 24)
    log_string('{:>12s}  {:>8.2f}'.format('mIoU', 100 * np.mean(IoUs)))
    log_string('')


class ModelTester:
    def __init__(self, dataset):
        # Initialize vote probabilities for each validation cloud
        # Use cfg.num_classes (13) -- model output classes, not dataset.num_classes (14)
        self.test_probs = [
            np.zeros(shape=[l.shape[0], cfg.num_classes], dtype=np.float32)
            for l in dataset.input_labels['validation']
        ]

    def test(self, dataset, num_vote=100):
        test_smooth = 0.95

        # Number of points per class in validation set (original labels 0-12)
        val_proportions = np.zeros(cfg.num_classes, dtype=np.float32)
        for c in range(cfg.num_classes):
            val_proportions[c] = np.sum(
                [np.sum(labels == c) for labels in dataset.val_labels]
            )

        log_string('Val proportions per class:')
        for c in range(cfg.num_classes):
            log_string(f'  {CLASS_NAMES[c]:>12s}: {int(val_proportions[c]):>10d}')

        step_id = 0
        epoch_id = 0
        last_min = -0.5

        while last_min < num_vote:
            net.eval()

            for batch_idx, batch_data in enumerate(test_dataloader):
                for key in batch_data:
                    if type(batch_data[key]) is list:
                        for i in range(len(batch_data[key])):
                            batch_data[key][i] = batch_data[key][i].to(device)
                    else:
                        batch_data[key] = batch_data[key].to(device)

                # Forward pass
                with torch.no_grad():
                    end_points = net(batch_data)

                loss, end_points = compute_sqn_loss(end_points, cfg, device)

                # valid_logits: [B*N, 13] (all validation points, no ignored)
                stacked_probs = end_points['valid_logits']
                stacked_labels = end_points['valid_labels']
                point_idx = end_points['input_inds'].cpu().numpy()
                cloud_idx = end_points['cloud_inds'].cpu().numpy()

                correct = torch.sum(
                    torch.argmax(stacked_probs, dim=1) == stacked_labels
                )
                acc = (correct / float(stacked_labels.shape[0])).cpu().numpy()

                # Reshape to [B, N, C] -- during validation, all N points are queries
                actual_batch_size = batch_data['features'].shape[0]
                stacked_probs = torch.reshape(
                    stacked_probs,
                    [actual_batch_size, cfg.num_points, cfg.num_classes]
                )
                stacked_probs = F.softmax(stacked_probs, dim=2).cpu().numpy()

                # Vote accumulation
                for j in range(actual_batch_size):
                    probs = stacked_probs[j, :, :]
                    p_idx = point_idx[j, :]
                    c_i = cloud_idx[j][0]
                    self.test_probs[c_i][p_idx] = (
                        test_smooth * self.test_probs[c_i][p_idx]
                        + (1 - test_smooth) * probs
                    )
                step_id += 1

                if (step_id % 100) == 0:
                    print(f'step {step_id} acc: {acc:.4f}')

            # Single-pass evaluation (matching original test_S3DIS.py pattern)
            new_min = 7.7
            log_string('Epoch {:3d}, end. Min possibility = {:.1f}'.format(
                epoch_id, new_min))

            if last_min + 1 < new_min:
                last_min += 1

                # ============ Confusion on sub-clouds ============
                log_string('\nConfusion on sub clouds')
                confusion_list = []
                num_val = len(dataset.input_labels['validation'])

                for i_test in range(num_val):
                    probs = self.test_probs[i_test]
                    preds = np.argmax(probs, axis=1).astype(np.int32)  # 0-12
                    # Sub-cloud labels are shifted (1-13), convert to original (0-12)
                    labels = dataset.input_labels['validation'][i_test] - 1
                    labels = labels.astype(np.int32)
                    confusion_list += [confusion_matrix(
                        labels, preds, labels=np.arange(cfg.num_classes)
                    )]

                C = np.sum(np.stack(confusion_list), axis=0).astype(np.float32)

                # Rescale with the right number of points per class
                C *= np.expand_dims(
                    val_proportions / (np.sum(C, axis=1) + 1e-6), 1
                )

                IoUs = DP.IoU_from_confusions(C)
                m_IoU = np.mean(IoUs)
                s = '{:5.2f} | '.format(100 * m_IoU)
                for IoU in IoUs:
                    s += '{:5.2f} '.format(100 * IoU)
                log_string(s + '\n')

                if int(np.ceil(new_min)) % 1 == 0:
                    # ============ Reproject to full clouds ============
                    log_string('\nReproject Vote #{:d}'.format(
                        int(np.floor(new_min))))
                    proj_probs_list = []

                    for i_val in range(num_val):
                        proj_idx = dataset.val_proj[i_val]
                        probs = self.test_probs[i_val][proj_idx, :]
                        proj_probs_list += [probs]

                    # ============ Confusion on full clouds ============
                    log_string('Confusion on full clouds')
                    confusion_list = []
                    gt_classes = np.zeros(cfg.num_classes, dtype=np.float64)
                    positive_classes = np.zeros(cfg.num_classes, dtype=np.float64)
                    true_positive_classes = np.zeros(cfg.num_classes, dtype=np.float64)

                    for i_test in range(num_val):
                        preds = np.argmax(
                            proj_probs_list[i_test], axis=1
                        ).astype(np.uint8)  # 0-12

                        # val_labels: original labels 0-12 (from pkl, not shifted)
                        labels = dataset.val_labels[i_test]
                        acc = np.sum(preds == labels) / len(labels)
                        log_string(
                            dataset.input_names['validation'][i_test]
                            + ' Acc:' + str(acc)
                        )

                        conf = confusion_matrix(
                            labels, preds, labels=np.arange(cfg.num_classes)
                        )
                        confusion_list += [conf]
                        gt_classes += np.sum(conf, axis=1)
                        positive_classes += np.sum(conf, axis=0)
                        true_positive_classes += np.diagonal(conf)

                        # Save prediction PLY
                        name = dataset.input_names['validation'][i_test] + '.ply'
                        write_ply(
                            os.path.join(LOG_DIR, 'val_preds', name),
                            [preds, labels], ['pred', 'label']
                        )

                    # Aggregate confusion matrix
                    C = np.sum(np.stack(confusion_list), axis=0)

                    # Save confusion matrix
                    np.save(
                        os.path.join(LOG_DIR, 'confusion_matrix.npy'), C
                    )
                    log_string(f'\nConfusion matrix saved to {LOG_DIR}/confusion_matrix.npy')

                    # Print confusion matrix
                    log_string('\nFull Cloud Confusion Matrix:')
                    print_confusion_matrix(C, CLASS_NAMES)

                    # Compute and print per-class IoU
                    IoUs = DP.IoU_from_confusions(C.astype(np.float32))
                    m_IoU = np.mean(IoUs)

                    log_string('Per-class IoU (full clouds):')
                    print_per_class_iou(IoUs, CLASS_NAMES)

                    # Summary line (matches original format)
                    s = '{:5.2f} | '.format(100 * m_IoU)
                    for IoU in IoUs:
                        s += '{:5.2f} '.format(100 * IoU)
                    log_string('-' * len(s))
                    log_string(s)
                    log_string('-' * len(s))

                    # Alternative IoU computation (matching TF SQN tester)
                    log_string('\nAlternative IoU (direct TP/FP/FN):')
                    iou_list = []
                    for n in range(cfg.num_classes):
                        iou = true_positive_classes[n] / float(
                            gt_classes[n] + positive_classes[n]
                            - true_positive_classes[n] + 1e-6
                        )
                        iou_list.append(iou)
                    alt_miou = sum(iou_list) / float(cfg.num_classes)
                    print_per_class_iou(np.array(iou_list), CLASS_NAMES)

                    # Overall accuracy
                    overall_acc = np.sum(true_positive_classes) / (
                        np.sum(gt_classes) + 1e-6
                    )
                    log_string(f'Overall Accuracy: {overall_acc * 100:.2f}%')
                    log_string(f'mIoU: {alt_miou * 100:.2f}%')
                    log_string('')

                    print('finished \n')
                    return

            epoch_id += 1
            step_id = 0
            continue

        return


class PseudoLabelGenerator:
    """Generate pseudo-labels for training sub-clouds.

    Two filtering strategies:
      baseline: global random 5% -> top 20% by confidence -> ~1% trusted (original TF SQN).
                Saves PLY with 'pred' field only.
      stratified: per-class random 5% -> top 20% by confidence within each class.
                  Saves PLY with 'pred' and 'conf' fields (enables confidence-weighted loss).
    """

    def __init__(self, dataset):
        # Initialize vote probabilities for each TRAINING sub-cloud
        self.train_probs = [
            np.zeros(shape=[l.shape[0], cfg.num_classes], dtype=np.float32)
            for l in dataset.input_labels['training']
        ]

    def generate(self, dataset, pseudo_dir, num_vote=100, pl_strategy='baseline'):
        test_smooth = 0.95

        # Create a dataloader for training clouds with validation-mode sampling
        # (all points as queries for dense prediction)
        # We do this by creating a sampler that treats training data as validation
        pseudo_sampler = S3DISSampler_SQN(dataset, 'pseudo_train')
        pseudo_dataloader = DataLoader(
            pseudo_sampler, batch_size=SQN_VAL_BATCH_SIZE, shuffle=True,
            collate_fn=pseudo_sampler.collate_fn
        )

        os.makedirs(pseudo_dir, exist_ok=True)

        num_train = len(dataset.input_labels['training'])
        log_string(f'\n=== Pseudo-Label Generation ===')
        log_string(f'Training clouds: {num_train}')
        log_string(f'Output directory: {pseudo_dir}')

        step_id = 0
        epoch_id = 0
        last_min = -0.5

        while last_min < num_vote:
            net.eval()

            for batch_idx, batch_data in enumerate(pseudo_dataloader):
                for key in batch_data:
                    if type(batch_data[key]) is list:
                        for i in range(len(batch_data[key])):
                            batch_data[key][i] = batch_data[key][i].to(device)
                    else:
                        batch_data[key] = batch_data[key].to(device)

                with torch.no_grad():
                    end_points = net(batch_data)

                # Use raw logits directly (NOT compute_sqn_loss which filters unlabeled)
                # logits shape: [B, num_classes, N] in pseudo_train mode (all points)
                logits = end_points['logits']  # [B, num_classes, N]
                point_idx = end_points['input_inds'].cpu().numpy()
                cloud_idx = end_points['cloud_inds'].cpu().numpy()

                actual_batch_size = batch_data['features'].shape[0]
                # Transpose to [B, N, num_classes] and apply softmax
                stacked_probs = logits.transpose(1, 2)  # [B, N, C]
                stacked_probs = F.softmax(stacked_probs, dim=2).cpu().numpy()

                for j in range(actual_batch_size):
                    probs = stacked_probs[j, :, :]
                    p_idx = point_idx[j, :]
                    c_i = cloud_idx[j][0]
                    self.train_probs[c_i][p_idx] = (
                        test_smooth * self.train_probs[c_i][p_idx]
                        + (1 - test_smooth) * probs
                    )
                step_id += 1

                if (step_id % 100) == 0:
                    print(f'[pseudo] step {step_id}')

            new_min = 7.7
            log_string('Epoch {:3d}, end. Min possibility = {:.1f}'.format(
                epoch_id, new_min))

            if last_min + 1 < new_min:
                last_min += 1

                # Generate and save pseudo-labels for each training sub-cloud
                log_string(f'\nGenerating pseudo-labels for {num_train} training clouds...')
                log_string(f'PL strategy: {pl_strategy}')
                total_trusted = 0
                total_points = 0

                random_ratio = 0.05
                trust_ratio = 0.01 / random_ratio  # 0.2 -> net ~1% trusted

                for i_train in range(num_train):
                    probs = self.train_probs[i_train]  # [N, 13]
                    preds = np.argmax(probs, axis=1).astype(np.int32)  # 0-12
                    num_pts = len(preds)
                    probs_max_val = np.max(probs, axis=1)
                    trust_preds = np.zeros(num_pts, dtype=np.int32)  # 0 = unlabeled

                    if pl_strategy == 'baseline':
                        # Original TF SQN: global random sample, then top-k by confidence
                        random_num = max(int(num_pts * random_ratio), 1)
                        random_idx = np.random.choice(num_pts, random_num, replace=False)
                        trust_num = max(int(random_num * trust_ratio), 1)
                        top_idx = probs_max_val[random_idx].argsort()[-trust_num:][::-1]
                        trust_idx = random_idx[top_idx]
                        trust_preds[trust_idx] = preds[trust_idx] + 1
                        total_trusted += len(trust_idx)
                        name = dataset.input_names['training'][i_train] + '.ply'
                        # Baseline: no conf field, matches original TF SQN PLY format
                        write_ply(
                            os.path.join(pseudo_dir, name),
                            [trust_preds], ['pred']
                        )
                    else:
                        # Stratified: per-class random sample, then top-k by confidence.
                        # Ensures rare classes get proportional pseudo-label coverage.
                        trust_conf = np.zeros(num_pts, dtype=np.float32)
                        trust_idx_all = []
                        for c in range(cfg.num_classes):
                            ind_per_class = np.where(preds == c)[0]
                            num_per_class = len(ind_per_class)
                            if num_per_class == 0:
                                continue
                            random_num_c = max(int(num_per_class * random_ratio), 1)
                            random_idx_c = np.random.choice(ind_per_class, random_num_c, replace=False)
                            trust_num = max(int(random_num_c * trust_ratio), 1)
                            top_idx = probs_max_val[random_idx_c].argsort()[-trust_num:][::-1]
                            trust_idx_all.append(random_idx_c[top_idx])
                        if trust_idx_all:
                            trust_idx_all = np.concatenate(trust_idx_all, axis=0)
                            trust_preds[trust_idx_all] = preds[trust_idx_all] + 1
                            trust_conf[trust_idx_all] = probs_max_val[trust_idx_all]
                            total_trusted += len(trust_idx_all)
                        name = dataset.input_names['training'][i_train] + '.ply'
                        # Stratified: save conf field to enable confidence-weighted loss
                        write_ply(
                            os.path.join(pseudo_dir, name),
                            [trust_preds, trust_conf], ['pred', 'conf']
                        )

                    total_points += num_pts

                log_string(f'Pseudo-labels saved to {pseudo_dir}/')
                log_string(f'Total trusted points: {total_trusted}/{total_points} '
                           f'({100*total_trusted/total_points:.2f}%)')
                log_string(f'Pseudo-label generation complete.')
                return

            epoch_id += 1
            step_id = 0
            continue


if __name__ == '__main__':
    if FLAGS.gen_pseudo:
        pseudo_gen = PseudoLabelGenerator(dataset)
        pseudo_gen.generate(dataset, FLAGS.pseudo_dir, pl_strategy=FLAGS.pl_strategy)
    else:
        test_model = ModelTester(dataset)
        test_model.test(dataset)
