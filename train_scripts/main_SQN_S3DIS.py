"""
SQN training script for S3DIS dataset.

Usage:
    python main_SQN_S3DIS.py --test_area 5 --gpu 0 --labeled_point 0.1%
    python main_SQN_S3DIS.py --test_area 5 --gpu 0 --labeled_point 1%
    python main_SQN_S3DIS.py --test_area 5 --gpu 0 --labeled_point 1  # 1 point per class
"""

import torch
import warnings
import sys
import os
# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from randlanet.helper_tool import ConfigS3DIS as cfg, EarlyStoppingTracker
from sqn.SQN_modules import SQNNetwork, SQNNetworkV2, compute_sqn_loss, compute_sqn_acc
from randlanet.RandLANet import IoUCalculator
from sqn.sqn_s3dis_dataset import S3DIS_SQN, S3DISSampler_SQN
import numpy as np
import os, argparse

import torch
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim
from datetime import datetime
import time
import wandb

torch.backends.cudnn.enabled = False

parser = argparse.ArgumentParser()
parser.add_argument('--checkpoint_path', default=None, help='Model checkpoint path [default: None]')
parser.add_argument('--log_dir', default='train_output', help='Dump dir to save model checkpoint [default: log]')
parser.add_argument('--max_epoch', type=int, default=100, help='Epoch to run [default: 100]')
parser.add_argument('--gpu', type=int, default=0, help='which gpu do you want to use [default: 0], -1 for cpu')
parser.add_argument('--test_area', type=int, default=5,
                    help='Which area to use for test (others for train), option: 1-6 [default: 5]')
parser.add_argument('--labeled_point', type=str, default='0.1%',
                    help='Annotation ratio: 0.1%%/1%%/10%%/100%% or per-class count like 1/10')
parser.add_argument('--resume_dir', default=None, help='Directory to resume training from')
parser.add_argument('--num_points', type=int, default=None, help='Number of points to sample')
parser.add_argument('--batch_size', type=int, default=None, help='Batch size')
parser.add_argument('--early_stopping_patience', type=int, default=40,
                    help='Epochs to wait for improvement before stopping (0 to disable) [default: 40]')
parser.add_argument('--early_stopping_delta', type=float, default=0.001,
                    help='Minimum mIoU improvement to reset patience counter [default: 0.001]')
parser.add_argument('--use_wandb', action='store_true', help='Enable wandb logging')
parser.add_argument('--visualize_pc', action='store_true',
                    help='Visualize point cloud predictions with best checkpoint after training')
parser.add_argument('--retrain', action='store_true',
                    help='Retrain from scratch with pseudo-labels (matching TF SQN --retrain)')
parser.add_argument('--pseudo_dir', type=str, default='pseudo_labels',
                    help='Directory containing pseudo-label PLY files [default: pseudo_labels]')
parser.add_argument('--pseudo_label_ratio', type=float, default=0.01,
                    help='Fraction of pseudo-labeled points to sample per batch during retrain [default: 0.01]')
parser.add_argument('--sqm_type', type=str, default='original',
                    choices=['original', 'noise', 'attention'],
                    help='SQN variant: original (baseline), noise (coord noise injection), '
                         'attention (cross-attention multi-scale) [default: original]')
parser.add_argument('--noise_std', type=float, default=0.1,
                    help='Coordinate noise std for sqm_type=noise [default: 0.1]')
parser.add_argument('--feature_knn', action='store_true',
                    help='Use feature-space KNN re-ranking in SemanticQueryModuleV2')
parser.add_argument('--use_prototype_loss', action='store_true',
                    help='Add prototype contrastive loss for long-tail classes')
parser.add_argument('--use_movmf_loss', action='store_true',
                    help='Add moVMF distribution alignment loss')
FLAGS = parser.parse_args()

# Override cfg
if FLAGS.num_points is not None:
    cfg.num_points = FLAGS.num_points
# SQN uses batch_size=6 (effective 12 with augmentation doubling during training)
# matching official TF SQN config
if FLAGS.batch_size is not None:
    cfg.batch_size = FLAGS.batch_size
else:
    cfg.batch_size = 6  # TF SQN default (effective 12 with aug doubling)

#################################################   log   #################################################
if FLAGS.resume_dir is not None:
    LOG_DIR = FLAGS.resume_dir
    if not os.path.exists(LOG_DIR):
        print(f"Error: Resume dir {LOG_DIR} does not exist")
        exit(1)
    # Auto-set checkpoint path if not provided
    if FLAGS.checkpoint_path is None:
        FLAGS.checkpoint_path = os.path.join(LOG_DIR, 'checkpoint.tar')
else:
    LOG_DIR = FLAGS.log_dir
    LOG_DIR = os.path.join(LOG_DIR, time.strftime('%Y-%m-%d_%H-%M-%S', time.localtime()))  # 使用本地时间（中国时间）
    if not os.path.exists(LOG_DIR):
        os.makedirs(LOG_DIR)
log_file_name = f'log_sqn_train_Area_{FLAGS.test_area:d}_{FLAGS.labeled_point}.txt'
LOG_FOUT = open(os.path.join(LOG_DIR, log_file_name), 'a')

# Initialize wandb
if FLAGS.use_wandb:
    wandb.init(
        project="SQN-S3DIS",
        name=f"Area{FLAGS.test_area}_{FLAGS.labeled_point}_{time.strftime('%Y%m%d_%H%M%S', time.localtime())}",
        config={
            'test_area': FLAGS.test_area,
            'labeled_point': FLAGS.labeled_point,
            'max_epoch': FLAGS.max_epoch,
            'batch_size': cfg.batch_size,
            'effective_batch_size': cfg.batch_size * 2,  # with augmentation doubling
            'learning_rate': cfg.learning_rate,
            'num_points': cfg.num_points,
            'early_stopping_patience': FLAGS.early_stopping_patience,
            'early_stopping_delta': FLAGS.early_stopping_delta,
            'retrain': FLAGS.retrain,
            'pseudo_dir': FLAGS.pseudo_dir if FLAGS.retrain else None,
        },
        dir=LOG_DIR,
    )


def log_string(out_str):
    LOG_FOUT.write(out_str + '\n')
    LOG_FOUT.flush()
    print(out_str)


log_string(f'Settings: test_area={FLAGS.test_area}, labeled_point={FLAGS.labeled_point}')
log_string(f'SQN mode: encoder + semantic query module (no decoder)')
log_string(f'SQN augmentation: mirror/rotation/jitter + channel attention + batch doubling (effective batch={cfg.batch_size * 2})')
if FLAGS.retrain:
    log_string(f'RETRAIN MODE: loading pseudo-labels from {FLAGS.pseudo_dir}/')
    log_string(f'Pseudo-label ratio: {FLAGS.pseudo_label_ratio} (M = {int(cfg.num_points * FLAGS.pseudo_label_ratio)} points per batch)')

#################################################   dataset   #################################################

# SQN validation uses ALL points (40960) as queries, consuming ~1952*40960*B*4 bytes
# in the query module. val_batch_size=40 causes OOM on 24GB GPU.
# Also, KNN collate for 40960 query pts is ~250x slower than training (M=40).
# Use small val_batch_size (4) and moderate val_steps (50) for feasible eval.
SQN_VAL_BATCH_SIZE = 4
SQN_VAL_STEPS = 100  # 100 batches * 4 = 400 samples -- more stable mIoU estimate (matches TF SQN val_steps)
# SQN_VAL_STEPS = cfg.val_steps * cfg.val_batch_size // SQN_VAL_BATCH_SIZE  # keep total samples

# Override cfg for the validation sampler
_orig_val_batch_size = cfg.val_batch_size
_orig_val_steps = cfg.val_steps
cfg.val_batch_size = SQN_VAL_BATCH_SIZE
cfg.val_steps = SQN_VAL_STEPS

dataset = S3DIS_SQN(FLAGS.test_area, FLAGS.labeled_point,
                    retrain=FLAGS.retrain, pseudo_label_dir=FLAGS.pseudo_dir,
                    pseudo_label_ratio=FLAGS.pseudo_label_ratio)

training_dataset = S3DISSampler_SQN(dataset, 'training')

# Restore original cfg values after training sampler init, set SQN val for val sampler
cfg.val_batch_size = SQN_VAL_BATCH_SIZE
cfg.val_steps = SQN_VAL_STEPS

validation_dataset = S3DISSampler_SQN(dataset, 'validation')

training_dataloader = DataLoader(
    training_dataset, batch_size=cfg.batch_size, shuffle=True,
    collate_fn=training_dataset.collate_fn
)
validation_dataloader = DataLoader(
    validation_dataset, batch_size=SQN_VAL_BATCH_SIZE, shuffle=True,
    collate_fn=validation_dataset.collate_fn
)

log_string(f'Training batches: {len(training_dataloader)}, Validation batches: {len(validation_dataloader)}')
log_string(f'num_classes (model): {cfg.num_classes}, ignored_label_inds: {cfg.ignored_label_inds}')
log_string(f'M per batch (annotated points): {dataset.num_with_anno_per_batch}')
log_string(f'Val batch size: {SQN_VAL_BATCH_SIZE} (reduced from {_orig_val_batch_size} for SQN query module memory)')

#################################################   network   #################################################

if FLAGS.gpu >= 0:
    if torch.cuda.is_available():
        FLAGS.gpu = torch.device(f'cuda:{FLAGS.gpu:d}')
    else:
        warnings.warn('CUDA is not available on your machine. Running the algorithm on CPU.')
        FLAGS.gpu = torch.device('cpu')
else:
    FLAGS.gpu = torch.device('cpu')

device = FLAGS.gpu

if FLAGS.sqm_type == 'original' and not FLAGS.use_prototype_loss and not FLAGS.use_movmf_loss:
    net = SQNNetwork(cfg)
else:
    net = SQNNetworkV2(
        cfg,
        sqm_type=FLAGS.sqm_type,
        use_prototype_loss=FLAGS.use_prototype_loss,
        use_movmf_loss=FLAGS.use_movmf_loss,
        noise_std=FLAGS.noise_std,
        feature_knn=FLAGS.feature_knn,
    )
net.to(device)
log_string(f'SQN Network ({FLAGS.sqm_type}) created. Parameters: {sum(p.numel() for p in net.parameters()):,}')

# Load the Adam optimizer
optimizer = optim.Adam(net.parameters(), lr=cfg.learning_rate)

# Load checkpoint if there is any
start_epoch = 0
CHECKPOINT_PATH = FLAGS.checkpoint_path
if CHECKPOINT_PATH is not None and os.path.isfile(CHECKPOINT_PATH):
    checkpoint = torch.load(CHECKPOINT_PATH)
    net.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    start_epoch = checkpoint['epoch']
    log_string("-> loaded checkpoint %s (epoch: %d)" % (CHECKPOINT_PATH, start_epoch))


#################################################   training functions   ###########################################


def adjust_learning_rate(optimizer, epoch):
    lr = optimizer.param_groups[0]['lr']
    lr = lr * cfg.lr_decays[epoch]
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


def train_one_epoch():
    stat_dict = {}
    adjust_learning_rate(optimizer, EPOCH_CNT)
    net.train()
    iou_calc = IoUCalculator(cfg)
    for batch_idx, batch_data in enumerate(training_dataloader):
        t_start = time.time()
        for key in batch_data:
            if type(batch_data[key]) is list:
                for i in range(len(batch_data[key])):
                    batch_data[key][i] = batch_data[key][i].to(device)
            else:
                batch_data[key] = batch_data[key].to(device)

        # Forward pass
        optimizer.zero_grad()
        end_points = net(batch_data)

        loss, end_points = compute_sqn_loss(end_points, cfg, device)
        loss.backward()
        optimizer.step()

        acc, end_points = compute_sqn_acc(end_points)
        iou_calc.add_data(end_points)

        # Accumulate statistics
        for key in end_points:
            if 'loss' in key or 'acc' in key or 'iou' in key:
                if key not in stat_dict:
                    stat_dict[key] = 0
                stat_dict[key] += end_points[key].item()

        batch_interval = 50
        if (batch_idx + 1) % batch_interval == 0:
            t_end = time.time()
            log_string('Step %03d Loss %.3f Acc %.2f lr %.5f --- %.2f ms/batch' % (
                batch_idx + 1,
                stat_dict['loss'] / batch_interval,
                stat_dict['acc'] / batch_interval,
                optimizer.param_groups[0]['lr'],
                1000 * (t_end - t_start)
            ))
            # Log to wandb
            if FLAGS.use_wandb:
                wandb.log({
                    'train/loss': stat_dict['loss'] / batch_interval,
                    'train/acc': stat_dict['acc'] / batch_interval,
                    'train/learning_rate': optimizer.param_groups[0]['lr'],
                    'train/step': EPOCH_CNT * len(training_dataloader) + batch_idx + 1,
                })
            stat_dict['loss'], stat_dict['acc'] = 0, 0

    mean_iou, iou_list = iou_calc.compute_iou()
    log_string('mean IoU:{:.1f}'.format(mean_iou * 100))
    s = 'IoU:'
    for iou_tmp in iou_list:
        s += '{:5.2f} '.format(100 * iou_tmp)
    log_string(s)

    # Log training mIoU to wandb
    if FLAGS.use_wandb:
        wandb.log({
            'train/mIoU': mean_iou * 100,
            'epoch': EPOCH_CNT,
        })


def evaluate_one_epoch():
    stat_dict = {}
    net.eval()
    iou_calc = IoUCalculator(cfg)
    for batch_idx, batch_data in enumerate(validation_dataloader):
        for key in batch_data:
            if type(batch_data[key]) is list:
                for i in range(len(batch_data[key])):
                    batch_data[key][i] = batch_data[key][i].to(device)
            else:
                batch_data[key] = batch_data[key].to(device)

        # Forward pass (query module on ALL points for dense prediction)
        with torch.no_grad():
            end_points = net(batch_data)

        loss, end_points = compute_sqn_loss(end_points, cfg, device)
        acc, end_points = compute_sqn_acc(end_points)
        iou_calc.add_data(end_points)

        # Accumulate statistics
        for key in end_points:
            if 'loss' in key or 'acc' in key or 'iou' in key:
                if key not in stat_dict:
                    stat_dict[key] = 0
                stat_dict[key] += end_points[key].item()

    for key in sorted(stat_dict.keys()):
        log_string('eval mean %s: %f' % (key, stat_dict[key] / (float(batch_idx + 1))))
    mean_iou, iou_list = iou_calc.compute_iou()
    log_string('mean IoU:{:.1f}%'.format(mean_iou * 100))
    log_string('-' * 80)
    s = f'{mean_iou * 100:.1f} | '
    for iou_tmp in iou_list:
        s += '{:5.2f} '.format(100 * iou_tmp)
    log_string(s)
    log_string('-' * 80)

    # Log to wandb
    if FLAGS.use_wandb:
        val_loss = stat_dict.get('loss', 0) / (float(batch_idx + 1))
        val_acc = stat_dict.get('acc', 0) / (float(batch_idx + 1))
        wandb.log({
            'val/loss': val_loss,
            'val/acc': val_acc,
            'val/mIoU': mean_iou * 100,
            'epoch': EPOCH_CNT,
        })

        # Log confusion matrix visualization
        import matplotlib
        matplotlib.use('Agg')  # Non-interactive backend
        import matplotlib.pyplot as plt
        import seaborn as sns

        class_names = ['ceiling', 'floor', 'wall', 'beam', 'column', 'window',
                       'door', 'table', 'chair', 'sofa', 'bookcase', 'board', 'clutter']

        cm = iou_calc.conf_matrix
        cm_normalized = cm.astype('float') / (cm.sum(axis=1, keepdims=True) + 1e-8)

        fig, ax = plt.subplots(figsize=(12, 10))
        sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues',
                    xticklabels=class_names, yticklabels=class_names, ax=ax)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('True')
        ax.set_title(f'Normalized Confusion Matrix - Epoch {EPOCH_CNT}')

        wandb.log({'val/confusion_matrix': wandb.Image(fig)})
        plt.close(fig)

    return mean_iou


def train(start_epoch):
    global EPOCH_CNT
    loss = 0
    now_miou = 0
    max_miou = 0
    early_stopping = EarlyStoppingTracker(
        patience=FLAGS.early_stopping_patience,
        min_delta=FLAGS.early_stopping_delta
    )
    for epoch in range(start_epoch, FLAGS.max_epoch):
        EPOCH_CNT = epoch
        log_string('**** EPOCH %03d ****' % (epoch))
        log_string(str(datetime.now()))

        np.random.seed()
        train_one_epoch()

        log_string('**** EVAL EPOCH %03d START****' % (epoch))
        now_miou = evaluate_one_epoch()

        # Save checkpoint
        if now_miou > max_miou:
            save_dict = {
                'epoch': epoch + 1,
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': loss,
                'labeled_point': FLAGS.labeled_point,
                'retrain': FLAGS.retrain,
            }
            try:
                save_dict['model_state_dict'] = net.module.state_dict()
            except AttributeError:
                save_dict['model_state_dict'] = net.state_dict()
            torch.save(save_dict, os.path.join(LOG_DIR, 'checkpoint.tar'))
            max_miou = now_miou

        log_string('Best mIoU = {:2.2f}%'.format(max_miou * 100))
        log_string('**** EVAL EPOCH %03d END****' % (epoch))
        log_string('')

        # Log best mIoU to wandb
        if FLAGS.use_wandb:
            wandb.log({'val/best_mIoU': max_miou * 100})

        # Early stopping check
        if early_stopping(now_miou):
            log_string('Early stopping triggered at epoch %d. No improvement for %d epochs.' %
                      (epoch, FLAGS.early_stopping_patience))
            log_string('Best mIoU = {:2.2f}%'.format(max_miou * 100))
            break

    # Finish wandb with final summary
    if FLAGS.use_wandb:
        wandb.run.summary['best_mIoU'] = max_miou * 100
        wandb.run.summary['final_epoch'] = epoch
        wandb.run.summary['total_epochs'] = FLAGS.max_epoch
        wandb.finish()


if __name__ == '__main__':
    train(start_epoch)
