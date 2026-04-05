import torch
import warnings
import sys
import os
# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from randlanet.helper_tool import ConfigS3DIS as cfg, EarlyStoppingTracker
from randlanet.RandLANet import Network, compute_loss, compute_acc, IoUCalculator
from datasets.s3dis_dataset import S3DIS, S3DISSampler
import numpy as np
import argparse

from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim
from datetime import datetime
import time
import wandb

torch.backends.cudnn.enabled = False        # 禁止cudnn加速，不加上反向传播会报错(数据矩阵太大了，如果用一个GPU的话)
parser = argparse.ArgumentParser()
parser.add_argument('--checkpoint_path', default=None, help='Model checkpoint path [default: None]')
parser.add_argument('--log_dir', default='train_output', help='Dump dir to save model checkpoint [default: log]')
parser.add_argument('--max_epoch', type=int, default=100, help='Epoch to run [default: 100]')    # 50够了
parser.add_argument('--gpu', type=int, default=0, help='which gpu do you want to use [default: 2], -1 for cpu')
parser.add_argument('--test_area', type=int, default=5, help='Which area to use for test (others use to train), option: 1-6 [default: 6]')
parser.add_argument('--resume_dir', default=None, help='Directory to resume training from')
parser.add_argument('--num_points', type=int, default=40960, help='Number of points to sample')
parser.add_argument('--batch_size', type=int, default=None, help='Batch size')
parser.add_argument('--early_stopping_patience', type=int, default=40,
                    help='Epochs to wait for improvement before stopping (0 to disable) [default: 40]')
parser.add_argument('--early_stopping_delta', type=float, default=0.001,
                    help='Minimum mIoU improvement to reset patience counter [default: 0.001]')
parser.add_argument('--use_wandb', action='store_true', help='Enable wandb logging')
parser.add_argument('--visualize_pc', action='store_true',
                    help='Visualize point cloud predictions with best checkpoint after training')
FLAGS = parser.parse_args()

# Override cfg
if FLAGS.num_points is not None:
    cfg.num_points = FLAGS.num_points
if FLAGS.batch_size is not None:
    cfg.batch_size = FLAGS.batch_size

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
        os.makedirs(LOG_DIR)                # 创建多级目录
log_file_name = f'log_train_Area_{FLAGS.test_area:d}.txt'
LOG_FOUT = open(os.path.join(LOG_DIR, log_file_name), 'a')      # 追加写入模式

# Initialize wandb
if FLAGS.use_wandb:
    wandb.init(
        project="RandLA-Net-S3DIS",
        name=f"Area{FLAGS.test_area}_{time.strftime('%Y%m%d_%H%M%S', time.localtime())}",
        config={
            'test_area': FLAGS.test_area,
            'max_epoch': FLAGS.max_epoch,
            'batch_size': cfg.batch_size,
            'learning_rate': cfg.learning_rate,
            'num_points': cfg.num_points,
            'early_stopping_patience': FLAGS.early_stopping_patience,
            'early_stopping_delta': FLAGS.early_stopping_delta,
        },
        dir=LOG_DIR,
    )


def log_string(out_str):
    LOG_FOUT.write(out_str + '\n')
    LOG_FOUT.flush()
    print(out_str)


#################################################   dataset   #################################################

# Create Dataset and Dataloader

dataset = S3DIS(FLAGS.test_area)

training_dataset = S3DISSampler(dataset, 'training')
validation_dataset = S3DISSampler(dataset, 'validation')
training_dataloader= DataLoader(training_dataset, batch_size=cfg.batch_size, shuffle=True, collate_fn=training_dataset.collate_fn)
validation_dataloader = DataLoader(validation_dataset, batch_size=cfg.val_batch_size, shuffle=True, collate_fn=validation_dataset.collate_fn)

print(len(training_dataloader), len(validation_dataloader))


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

net = Network(cfg)
net.to(device)

# Load the Adam optimizer
optimizer = optim.Adam(net.parameters(), lr=cfg.learning_rate)

# Load checkpoint if there is any
it = -1 # for the initialize value of `LambdaLR` and `BNMomentumScheduler`

start_epoch = 0
CHECKPOINT_PATH = FLAGS.checkpoint_path
if CHECKPOINT_PATH is not None and os.path.isfile(CHECKPOINT_PATH):
    checkpoint = torch.load(CHECKPOINT_PATH)
    net.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    start_epoch = checkpoint['epoch']
    log_string("-> loaded checkpoint %s (epoch: %d)"%(CHECKPOINT_PATH, start_epoch))






#################################################   training functions   ###########################################


def adjust_learning_rate(optimizer, epoch):
    lr = optimizer.param_groups[0]['lr']        # param_groups 是一个长度为1的列表（可能有时不为一），列表里面是字典，字典中有该优化器相关的参数
    lr = lr * cfg.lr_decays[epoch]              # cfg.lr_decays一个有500个键值对的字典，每个键对应的值都是0.95，也就是每个epoch学习率衰减0.95
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr                  # 赋值新的学习率


def train_one_epoch():
    stat_dict = {}  # collect statistics
    adjust_learning_rate(optimizer, EPOCH_CNT)
    net.train()  # set model to training mode
    iou_calc = IoUCalculator(cfg)               # 初始化IOU计算器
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

        loss, end_points = compute_loss(end_points, cfg, device)
        loss.backward()
        optimizer.step()

        acc, end_points = compute_acc(end_points)
        iou_calc.add_data(end_points)               # 保存训练结果，用于计算iou

        # Accumulate statistics and print out           # 累计损失和准确率
        for key in end_points:
            if 'loss' in key or 'acc' in key or 'iou' in key:
                if key not in stat_dict: stat_dict[key] = 0
                stat_dict[key] += end_points[key].item()

        batch_interval = 50                             # 本来是10
        if (batch_idx + 1) % batch_interval == 0:
            t_end = time.time()
            # log_string(' ---- batch: %03d ----' % (batch_idx + 1))
            # # TRAIN_VISUALIZER.log_scalars({key:stat_dict[key]/batch_interval for key in stat_dict},
            # #     (EPOCH_CNT*len(TRAIN_DATALOADER)+batch_idx)*BATCH_SIZE)
            # for key in sorted(stat_dict.keys()):
            #     log_string('mean %s: %f' % (key, stat_dict[key] / batch_interval))
            #     stat_dict[key] = 0
            log_string('Step %03d Loss %.3f Acc %.2f lr %.5f --- %.2f ms/batch' % (batch_idx + 1, stat_dict['loss'] / batch_interval, stat_dict['acc'] / batch_interval, optimizer.param_groups[0]['lr'], 1000 * (t_end - t_start)))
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
    stat_dict = {} # collect statistics
    net.eval() # set model to eval mode (for bn and dp)
    iou_calc = IoUCalculator(cfg)
    for batch_idx, batch_data in enumerate(validation_dataloader):
        for key in batch_data:
            if type(batch_data[key]) is list:
                for i in range(len(batch_data[key])):
                    batch_data[key][i] = batch_data[key][i].to(device)
            else:
                batch_data[key] = batch_data[key].to(device)

        # Forward pass
        with torch.no_grad():
            end_points = net(batch_data)

        loss, end_points = compute_loss(end_points, cfg, device)

        acc, end_points = compute_acc(end_points)
        iou_calc.add_data(end_points)

        # Accumulate statistics and print out
        for key in end_points:
            if 'loss' in key or 'acc' in key or 'iou' in key:       # 没有iou一项，iou在下面计算
                if key not in stat_dict: stat_dict[key] = 0
                stat_dict[key] += end_points[key].item()

    for key in sorted(stat_dict.keys()):
        log_string('eval mean %s: %f'%(key, stat_dict[key]/(float(batch_idx+1))))
    mean_iou, iou_list = iou_calc.compute_iou()
    log_string('mean IoU:{:.1f}%'.format(mean_iou * 100))
    log_string('--------------------------------------------------------------------------------------')
    s = f'{mean_iou*100:.1f} | '
    for iou_tmp in iou_list:
        s += '{:5.2f} '.format(100 * iou_tmp)
    log_string(s)
    log_string('--------------------------------------------------------------------------------------')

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

        #if EPOCH_CNT == 0 or EPOCH_CNT % 10 == 9: # Eval every 10 epochs
        log_string('**** EVAL EPOCH %03d START****' % (epoch))
        now_miou = evaluate_one_epoch()

        # Save checkpoint
        if(now_miou>max_miou):       # 保存最好的iou的模型
            save_dict = {'epoch': epoch+1, # after training one epoch, the start_epoch should be epoch+1
                        'optimizer_state_dict': optimizer.state_dict(),
                        'loss': loss,
                        }
            try: # with nn.DataParallel() the net is added as a submodule of DataParallel
                save_dict['model_state_dict'] = net.module.state_dict()
            except:
                save_dict['model_state_dict'] = net.state_dict()
            torch.save(save_dict, os.path.join(LOG_DIR, 'checkpoint.tar'))
            max_miou = now_miou

        log_string('Best mIoU = {:2.2f}%'.format(max_miou*100))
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

