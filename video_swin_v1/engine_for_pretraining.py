# --------------------------------------------------------
# Based on BEiT, timm, DINO and DeiT code bases
# https://github.com/microsoft/unilm/tree/master/beit
# https://github.com/rwightman/pytorch-image-models/tree/master/timm
# https://github.com/facebookresearch/deit
# https://github.com/facebookresearch/dino
# --------------------------------------------------------'
# Nguồn: references/VideoMAEv2/engine_for_pretraining.py (MIT License)
# AI01: 11 slice Z, gradient accumulation (update_freq) như engine_for_finetuning.py,
# thêm validation_one_epoch, và chạy được cả trên CPU để test.
import math
import sys
from typing import Iterable

import torch
from einops import rearrange

import utils
from dataset.pretrain_datasets import AI01_MEAN, AI01_STD


@torch.no_grad()
def get_labels(images, decode_masked_pos, patch_size, tubelet_size,
               normlize_target):
    """ Pixel gốc của các ô mà decoder phải dự đoán.
    AI01: tách từ train_one_epoch để train và validation dùng chung;
    p0 = tubelet_size, và mean/std là của ảnh AI01 (1 giá trị cho mọi slice Z). """
    unnorm_images = images * AI01_STD + AI01_MEAN  # in [0, 1]

    if normlize_target:
        images_squeeze = rearrange(
            unnorm_images,
            'b c (t p0) (h p1) (w p2) -> b (t h w) (p0 p1 p2) c',
            p0=tubelet_size,
            p1=patch_size,
            p2=patch_size)
        images_norm = (images_squeeze - images_squeeze.mean(
            dim=-2, keepdim=True)) / (
                images_squeeze.var(
                    dim=-2, unbiased=True, keepdim=True).sqrt() + 1e-6)
        images_patch = rearrange(images_norm, 'b n p c -> b n (p c)')
    else:
        images_patch = rearrange(
            unnorm_images,
            'b c (t p0) (h p1) (w p2) -> b (t h w) (p0 p1 p2 c)',
            p0=tubelet_size,
            p1=patch_size,
            p2=patch_size)

    B, N, C = images_patch.shape
    labels = images_patch[~decode_masked_pos].reshape(B, -1, C)
    return labels


def compute_loss(outputs, labels, bool_masked_pos, decode_masked_pos):
    """ MSE chỉ trên các ô bị che (giữ nguyên công thức của repo gốc). """
    B = labels.shape[0]
    loss = (outputs - labels)**2
    loss = loss.mean(dim=-1)
    cal_loss_mask = bool_masked_pos[~decode_masked_pos].reshape(B, -1)
    return (loss * cal_loss_mask).sum() / cal_loss_mask.sum()


def train_one_epoch(model: torch.nn.Module,
                    data_loader: Iterable,
                    optimizer: torch.optim.Optimizer,
                    device: torch.device,
                    epoch: int,
                    loss_scaler,
                    max_norm: float = 0,
                    patch_size: int = 32,
                    tubelet_size: int = 2,
                    update_freq: int = 1,
                    normlize_target: bool = True,
                    log_writer=None,
                    start_steps=None,
                    lr_schedule_values=None,
                    wd_schedule_values=None):
    model.train()
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter(
        'lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    metric_logger.add_meter(
        'min_lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 20

    num_updates = len(data_loader) // update_freq
    optimizer.zero_grad()

    for data_iter_step, batch in enumerate(
            metric_logger.log_every(data_loader, print_freq, header)):
        step = data_iter_step // update_freq
        if step >= num_updates:
            continue
        # assign learning rate & weight decay for each step
        it = start_steps + step  # global training iteration
        if lr_schedule_values is not None or wd_schedule_values is not None:
            for i, param_group in enumerate(optimizer.param_groups):
                if lr_schedule_values is not None:
                    # float(): để checkpoint không chứa kiểu numpy
                    param_group["lr"] = float(
                        lr_schedule_values[it] * param_group["lr_scale"])
                if wd_schedule_values is not None and param_group[
                        "weight_decay"] > 0:
                    param_group["weight_decay"] = float(
                        wd_schedule_values[it])

        # NOTE: When the decoder mask ratio is 0,
        # in other words, when decoder masking is not used,
        # decode_masked_pos = ~bool_masked_pos
        images, bool_masked_pos, decode_masked_pos = batch

        images = images.to(device, non_blocking=True)
        bool_masked_pos = bool_masked_pos.to(
            device, non_blocking=True).flatten(1).to(torch.bool)
        decode_masked_pos = decode_masked_pos.to(
            device, non_blocking=True).flatten(1).to(torch.bool)

        labels = get_labels(images, decode_masked_pos, patch_size,
                            tubelet_size, normlize_target)

        with torch.autocast(device.type, enabled=device.type == 'cuda'):
            outputs = model(images, bool_masked_pos, decode_masked_pos)
            loss = compute_loss(outputs, labels, bool_masked_pos,
                                decode_masked_pos)

        loss_value = loss.item()

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            sys.exit(2)

        loss = loss / update_freq
        update_grad = (data_iter_step + 1) % update_freq == 0
        grad_norm = loss_scaler(
            loss,
            optimizer,
            clip_grad=max_norm,
            parameters=model.parameters(),
            update_grad=update_grad)
        if update_grad:
            optimizer.zero_grad()
        loss_scale_value = loss_scaler.state_dict().get("scale", 1.)

        if device.type == 'cuda':
            torch.cuda.synchronize()

        metric_logger.update(loss=loss_value)
        metric_logger.update(loss_scale=loss_scale_value)
        min_lr = 10.
        max_lr = 0.
        for group in optimizer.param_groups:
            min_lr = min(min_lr, group["lr"])
            max_lr = max(max_lr, group["lr"])

        metric_logger.update(lr=max_lr)
        metric_logger.update(min_lr=min_lr)
        weight_decay_value = None
        for group in optimizer.param_groups:
            if group["weight_decay"] > 0:
                weight_decay_value = group["weight_decay"]
        metric_logger.update(weight_decay=weight_decay_value)
        metric_logger.update(grad_norm=grad_norm)

        if log_writer is not None:
            log_writer.update(loss=loss_value, head="loss")
            log_writer.update(loss_scale=loss_scale_value, head="opt")
            log_writer.update(lr=max_lr, head="opt")
            log_writer.update(min_lr=min_lr, head="opt")
            log_writer.update(weight_decay=weight_decay_value, head="opt")
            log_writer.update(grad_norm=grad_norm, head="opt")

            log_writer.set_step()

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def validation_one_epoch(data_loader, model, device, patch_size=32,
                         tubelet_size=2, normlize_target=True):
    """ AI01: loss tái tạo trên tập val (repo gốc không có val khi pretrain). """
    metric_logger = utils.MetricLogger(delimiter="  ")
    header = 'Val:'

    # switch to evaluation mode
    model.eval()

    for images, bool_masked_pos, decode_masked_pos in metric_logger.log_every(
            data_loader, 10, header):
        images = images.to(device, non_blocking=True)
        bool_masked_pos = bool_masked_pos.to(
            device, non_blocking=True).flatten(1).to(torch.bool)
        decode_masked_pos = decode_masked_pos.to(
            device, non_blocking=True).flatten(1).to(torch.bool)
        labels = get_labels(images, decode_masked_pos, patch_size,
                            tubelet_size, normlize_target)

        # compute output
        with torch.autocast(device.type, enabled=device.type == 'cuda'):
            outputs = model(images, bool_masked_pos, decode_masked_pos)
            loss = compute_loss(outputs, labels, bool_masked_pos,
                                decode_masked_pos)
        metric_logger.meters['loss'].update(loss.item(), n=images.shape[0])

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Val stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}
