import os
import pickle
import time
import logging
import numpy as np
import math
from tqdm import tqdm
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix as sklearn_cm

logger = logging.getLogger(__name__)

__all__ = [
    'get_mean_and_std', 'AverageMeter', 'train_one_epoch', 'eval_model',
    'save_pickle', 'calculate_plain_accuracy', 'calculate_balanced_accuracy',
    'EarlyStopping'
]

def save_pickle(save_dir, save_file_name, data):
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    data_save_fullpath = os.path.join(save_dir, save_file_name)
    with open(data_save_fullpath, 'wb') as handle:
        pickle.dump(data, handle, protocol=pickle.HIGHEST_PROTOCOL)

def get_mean_and_std(dataset):
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=4)
    mean = torch.zeros(3)
    std = torch.zeros(3)
    logger.info('==> Computing mean and std..')
    for inputs, _ in dataloader:
        for i in range(3):
            mean[i] += inputs[:, i, :, :].mean()
            std[i] += inputs[:, i, :, :].std()
    mean.div_(len(dataset))
    std.div_(len(dataset))
    return mean, std

class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

class EarlyStopping:
    def __init__(self, patience=20, initial_count=0, delta=0):
        self.patience = patience
        self.counter = initial_count
        self.best_score = None
        self.early_stop = False
        self.delta = delta

    def __call__(self, val_acc):
        score = val_acc
        if self.best_score is None:
            self.best_score = score
        elif score <= self.best_score + self.delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.counter = 0

def calculate_plain_accuracy(output, target):
    accuracy = (output.argmax(1) == target).float().mean() * 100
    return accuracy

def calculate_balanced_accuracy(output, target):
    confusion_matrix = sklearn_cm(target, output.argmax(1))
    recalls = []
    for i in range(confusion_matrix.shape[0]):
        recall = confusion_matrix[i, i] / np.sum(confusion_matrix[i])
        recalls.append(recall)
        print(f'class {i} recall: {recall}', flush=True)
    return np.mean(recalls) * 100

def eval_model(args, data_loader, raw_model, epoch, evaluation_criterion, weights=None):
    if evaluation_criterion == 'plain_accuracy':
        evaluation_method = calculate_plain_accuracy
    elif evaluation_criterion == 'balanced_accuracy':
        evaluation_method = calculate_balanced_accuracy
    else:
        raise NameError('not supported yet')

    raw_model.eval()
    total_targets = []
    total_outputs = []
    losses = AverageMeter()
    data_loader = tqdm(data_loader, disable=False)

    with torch.no_grad():
        for inputs, targets in data_loader:
            inputs = inputs.to(args.device)
            targets = targets.to(args.device)
            outputs = raw_model(inputs)

            total_targets.append(targets.cpu())
            total_outputs.append(outputs.cpu())

            loss = F.cross_entropy(outputs, targets, weight=weights)
            losses.update(loss.item(), inputs.size(0))

    total_targets = torch.cat(total_targets)
    total_outputs = torch.cat(total_outputs)

    acc = evaluation_method(total_outputs, total_targets)
    return losses.avg, acc, total_targets.numpy(), total_outputs.numpy()
def interleave(x, size):
    s = list(x.shape)
    return x.reshape([-1, size] + s[1:]).transpose(0, 1).reshape([-1] + s[1:])

def de_interleave(x, size):
    s = list(x.shape)
    return x.reshape([size, -1] + s[1:]).transpose(0, 1).reshape([-1] + s[1:])

def train_one_epoch(args, weights, labeledtrain_loader, unlabeledtrain_loader, model, optimizer, scheduler, epoch):
    model.train()
    args.writer.add_scalar('train/lr', scheduler.get_last_lr()[0], epoch)

    if args.unlabeledloss_warmup_schedule_type == 'NoWarmup':
        current_warmup = 1
    elif args.unlabeledloss_warmup_schedule_type == 'Linear':
        current_warmup = np.clip(epoch / (float(args.unlabeledloss_warmup_pos) * args.train_epoch), 0, 1)
    elif args.unlabeledloss_warmup_schedule_type == 'Sigmoid':
        current_warmup = math.exp(-5 * (1 - min(epoch / (float(args.unlabeledloss_warmup_pos) * args.train_epoch), 1)) ** 2)
    else:
        raise NameError('Not supported unlabeledloss warmup schedule')

    TotalLoss_this_epoch, LabeledLoss_this_epoch, UnlabeledLossUnscaled_this_epoch, UnlabeledLossScaled_this_epoch = [], [], [], []
    end_time = time.time()

    labeledtrain_iter = iter(labeledtrain_loader)
    unlabeledtrain_iter = iter(unlabeledtrain_loader)

    batch_time = AverageMeter()
    data_time = AverageMeter()
    total_loss = AverageMeter()
    labeled_loss = AverageMeter()
    unlabeled_loss_unscaled = AverageMeter()
    unlabeled_loss_scaled = AverageMeter()
    mask_probs = AverageMeter()

    n_steps_per_epoch = args.nimg_per_epoch // (args.labeledtrain_batchsize + args.unlabeledtrain_batchsize)
    p_bar = tqdm(range(n_steps_per_epoch), disable=False)

    for batch_idx in range(n_steps_per_epoch):
        try:
            l_input, l_labels = next(labeledtrain_iter)
        except:
            labeledtrain_iter = iter(labeledtrain_loader)
            l_input, l_labels = next(labeledtrain_iter)

        try:
            (u_input_weak, u_input_strong), u_labels = next(unlabeledtrain_iter)
        except:
            unlabeledtrain_iter = iter(unlabeledtrain_loader)
            (u_input_weak, u_input_strong), u_labels = next(unlabeledtrain_iter)

        data_time.update(time.time() - end_time)

        # 먼저 device로 옮기고
        l_input = l_input.to(args.device)
        u_input_weak = u_input_weak.to(args.device)
        u_input_strong = u_input_strong.to(args.device)
        l_labels = l_labels.to(args.device).long()
        # interleave 전에 total batch 수가 맞는지 확인
        group_count = 2 * args.mu + 1
        all_inputs = torch.cat([l_input, u_input_weak, u_input_strong], dim=0)
        if all_inputs.size(0) % group_count != 0:
          raise ValueError(f"Batch size {all_inputs.size(0)} is not divisible by group count {group_count} (mu={args.mu})")
        # interleave 적용
        inputs = interleave(all_inputs, group_count).to(args.device)

        l_labels = l_labels.to(args.device).long()

        logits = model(inputs)
        logits = de_interleave(logits, 2 * args.mu + 1)
        logits_x = logits[:args.labeledtrain_batchsize]
        logits_u_w, logits_u_s = logits[args.labeledtrain_batchsize:].chunk(2)

        del logits

        labeledtrain_loss = F.cross_entropy(logits_x, l_labels, weights, reduction='mean')
        pseudo_label = torch.softmax(logits_u_w.detach() / args.temperature, dim=-1)
        max_probs, targets_u = torch.max(pseudo_label, dim=-1)
        mask = max_probs.ge(args.threshold).float()

        unlabeledtrain_loss = (F.cross_entropy(logits_u_s, targets_u, reduction='none') * mask).mean()
        current_lambda_u = args.lambda_u_max * current_warmup

        args.writer.add_scalar('train/lambda_u', current_lambda_u, epoch)
        loss = labeledtrain_loss + current_lambda_u * unlabeledtrain_loss

        if args.em > 0:
            raise NameError('Need to think about how to use em regularization in FixMatch')

        loss.backward()
        optimizer.step()
        model.zero_grad()

        total_loss.update(loss.item())
        labeled_loss.update(labeledtrain_loss.item())
        unlabeled_loss_unscaled.update(unlabeledtrain_loss.item())
        unlabeled_loss_scaled.update(unlabeledtrain_loss.item() * current_lambda_u)
        mask_probs.update(mask.mean().item())

        TotalLoss_this_epoch.append(loss.item())
        LabeledLoss_this_epoch.append(labeledtrain_loss.item())
        UnlabeledLossUnscaled_this_epoch.append(unlabeledtrain_loss.item())
        UnlabeledLossScaled_this_epoch.append(unlabeledtrain_loss.item() * current_lambda_u)

        batch_time.update(time.time() - end_time)
        end_time = time.time()

        p_bar.set_description(
            f"Train Epoch: {epoch+1}/{args.train_epoch}. Iter: {batch_idx+1}/{n_steps_per_epoch}. "
            f"LR: {scheduler.get_last_lr()[0]:.4f}. Data: {data_time.avg:.3f}s. Batch: {batch_time.avg:.3f}s. "
            f"Loss: {total_loss.avg:.4f}. Loss_x: {labeled_loss.avg:.4f}. Loss_u: {unlabeled_loss_unscaled.avg:.4f}. "
            f"Mask: {mask_probs.avg:.2f}.")
        p_bar.update()

    args.writer.add_scalar('train/gt_mask', mask_probs.avg, epoch)
    scheduler.step()
    p_bar.close()

    return TotalLoss_this_epoch, LabeledLoss_this_epoch, UnlabeledLossUnscaled_this_epoch, UnlabeledLossScaled_this_epoch
    
