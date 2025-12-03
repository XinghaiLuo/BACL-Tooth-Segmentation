# curriculum learning + boundary + connect loss
import sys
import os
import json
from itertools import product
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import logging
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from scipy.ndimage import binary_erosion, binary_dilation
from torch.utils.data import DataLoader
from tensorboardX import SummaryWriter
from tqdm import tqdm
import numpy as np
import random
import matplotlib.pyplot as plt
import scipy.ndimage as ndimage

import utils.ramps as ramps
import utils.losses as losses
from dataloader.tooth_loader_2d import (ToothLoader2D, CurriculumBatchSampler,
                                       custom_collate_fn)
from model.unet import UNetWithBoundary
from utils.utils import (load_config, get_curriculum_level, 
                        log_tooth_curriculum_progress)

def connectivity_loss(pred, one_hot=False, class_dim=1, lambda_conn=1.0, use_soft_connectivity=True):
    """
    计算连通性损失，鼓励预测结果中的前景类是连通的。
    支持软连通性约束（基于softmax概率）或硬连通性约束（基于argmax结果）。

    Args:
        pred (torch.Tensor): 预测的输出。
            如果 use_soft_connectivity=True: 形状为 (B, C, H, W)，包含softmax概率。
            如果 use_soft_connectivity=False: 形状为 (B, H, W)，包含类别索引。
        one_hot (bool): 指示输入是否为one-hot编码。
        class_dim (int): 当输入是one-hot编码或softmax概率时，类别所在的维度。
        lambda_conn (float): 连通性损失的权重系数。
        use_soft_connectivity (bool): 是否使用软连通性约束。

    Returns:
        torch.Tensor: 标量，连通性损失值。
    """
    if pred.numel() == 0:
        return torch.tensor(0.0, device=pred.device)

    if use_soft_connectivity:
        # 软连通性模式：输入是softmax概率
        if one_hot:
            # 如果是one-hot编码，转换为概率分布
            pred_soft = pred / (pred.sum(dim=class_dim, keepdim=True) + 1e-10)
        else:
            pred_soft = pred
        
        batch_size, num_classes, height, width = pred_soft.shape
        conn_loss = 0.0
        
        # 对每个样本计算连通性损失
        for b in range(batch_size):
            # 只对前景类别计算连通性损失
            # 生成前景掩码（所有非背景类别的概率之和）
            foreground_mask = torch.sum(pred_soft[b, 1:, ...], dim=0).cpu().numpy()
            
            # 应用阈值，得到二值掩码
            binary_foreground = (foreground_mask > 0.5).astype(np.uint8)
            
            # 如果前景区域太小，跳过
            if binary_foreground.sum() < 10:
                continue
            
            # 计算不连通组件的损失
            labeled_components, num_components = ndimage.label(binary_foreground)
            
            if num_components > 1:
                # 找到除了最大组件之外的所有小组件
                component_sizes = ndimage.sum_labels(binary_foreground, labeled_components, range(num_components + 1))
                largest_component_label = np.argmax(component_sizes)
                
                # 创建一个小组件掩码（除了最大组件）
                small_components_mask = (labeled_components > 0) & (labeled_components != largest_component_label)
                
                # 将掩码转换为tensor并应用到预测概率上
                small_components_mask_tensor = torch.from_numpy(small_components_mask.astype(np.float32)).to(pred.device)
                
                # 对小组件区域施加损失，乘以概率值作为权重
                conn_loss += torch.sum(small_components_mask_tensor * foreground_mask)
            
            # 计算孔洞的损失
            inverted_mask = 1 - binary_foreground
            labeled_holes, num_holes = ndimage.label(inverted_mask)
            
            if num_holes > 1:
                # 创建边界标记
                border_mask = np.zeros_like(labeled_holes, dtype=bool)
                border_mask[0, :] = True
                border_mask[-1, :] = True
                border_mask[:, 0] = True
                border_mask[:, -1] = True
                
                # 找到与边界相连的孔洞组件
                border_labels = np.unique(labeled_holes[border_mask])
                
                # 计算所有孔洞的大小
                hole_sizes = ndimage.sum_labels(inverted_mask, labeled_holes, range(num_holes + 1))
                
                # 遍历所有孔洞组件
                for hole_label in range(1, num_holes + 1):
                    if hole_label in border_labels:
                        continue
                    
                    hole_size = hole_sizes[hole_label]
                    if hole_size > 0:
                        # 创建孔洞掩码
                        hole_mask = (labeled_holes == hole_label)
                        hole_mask_tensor = torch.from_numpy(hole_mask.astype(np.float32)).to(pred.device)
                        
                        # 对孔洞区域施加损失，乘以前景概率作为权重
                        conn_loss += torch.sum(hole_mask_tensor * foreground_mask)
    else:
        # 硬连通性模式：使用原始代码，基于argmax结果
        if one_hot:
            pred_labels = torch.argmax(pred, dim=class_dim)
        else:
            pred_labels = pred
        
        batch_size = pred_labels.shape[0]
        conn_loss = 0.0

        for b in range(batch_size):
            pred_np = pred_labels[b].cpu().numpy().astype(np.int32)
            
            # 跳过全背景的情况
            unique_labels = np.unique(pred_np)
            if len(unique_labels) <= 1: # 只有背景或全为同一类
                continue

            # 对每个前景类计算连通性损失
            for class_id in unique_labels:
                if class_id == 0: # 跳过背景类
                    continue
                
                # 提取当前类别的二值掩码
                class_mask = (pred_np == class_id).astype(np.uint8)
                
                if class_mask.sum() == 0:
                    continue

                # --- 计算不连通组件的损失 ---
                labeled_components, num_components = ndimage.label(class_mask)
                
                if num_components > 1:
                    # 找到除了最大组件之外的所有小组件
                    component_sizes = ndimage.sum_labels(class_mask, labeled_components, range(num_components + 1))
                    largest_component_label = np.argmax(component_sizes)
                    
                    # 创建一个小组件掩码（除了最大组件）
                    small_components_mask = (labeled_components > 0) & (labeled_components != largest_component_label)
                    
                    # 对小组件区域施加损失
                    conn_loss += torch.sum(
                        torch.from_numpy(small_components_mask.astype(np.float32)).to(pred.device)
                    )

                # --- 计算孔洞的损失 ---
                inverted_mask = 1 - class_mask
                labeled_holes, num_holes = ndimage.label(inverted_mask)
                
                if num_holes > 1:
                    # 创建边界标记
                    border_mask = np.zeros_like(labeled_holes, dtype=bool)
                    border_mask[0, :] = True
                    border_mask[-1, :] = True
                    border_mask[:, 0] = True
                    border_mask[:, -1] = True
                    
                    # 找到与边界相连的孔洞组件
                    border_labels = np.unique(labeled_holes[border_mask])
                    
                    # 计算所有孔洞的大小
                    hole_sizes = ndimage.sum_labels(inverted_mask, labeled_holes, range(num_holes + 1))
                    
                    # 遍历所有孔洞组件
                    for hole_label in range(1, num_holes + 1):
                        if hole_label in border_labels:
                            continue
                         
                        hole_size = hole_sizes[hole_label]
                        if hole_size > 0: # 是一个有效的内部孔洞
                            # 创建孔洞掩码
                            hole_mask = (labeled_holes == hole_label)
                            # 对孔洞区域施加损失
                            conn_loss += torch.sum(
                                torch.from_numpy(hole_mask.astype(np.float32)).to(pred.device)
                            )

    return lambda_conn * conn_loss

def colorize_label(label, num_classes):
    """
    将单通道类别图转换为彩色图像
    :param label: (H, W)类别图，类别范围[0, num_classes-1]
    :param num_classes: 总类别数
    :return: (3, H, W) RGB彩色图，值范围0-1，适用于tensorboard
    """
    cmap = plt.get_cmap('gist_ncar', num_classes)
    label_color = cmap(label.astype(np.int32))[:, :, :3]  # (H, W, 3)
    label_color = label_color.transpose(2, 0, 1)  # (3, H, W)
    return label_color.astype(np.float32)


def classaware_curriculum_update(curriculum_state, current_epoch, 
                                 class_dice_scores, 
                                 current_classes_seen, 
                                 num_classes=53, 
                                 k_rounds=5, 
                                 min_dice_threshold=0.5, 
                                 class_balance_factor=1.0):
    """
    类别感知的课程学习更新函数，确保每个类别都能被适当采样。
    
    Args:
        curriculum_state (dict): 当前课程学习状态
        current_epoch (int): 当前轮次
        class_dice_scores (dict): 每个类别的Dice分数
        current_classes_seen (dict): 每个类别在过去K轮中的出现次数
        num_classes (int): 总类别数（包括背景）
        k_rounds (int): 考虑的历史轮次
        min_dice_threshold (float): 最小Dice阈值
        class_balance_factor (float): 类别平衡因子
    
    Returns:
        dict: 更新后的课程学习状态
    """
    # 初始化课程学习状态
    if curriculum_state is None:
        curriculum_state = {
            'active_classes': set([0]),  # 初始只有背景类
            'class_weights': {c: 1.0 for c in range(num_classes)},  # 各类别权重
            'rare_classes': set(),  # 稀有类别集合
            'last_seen': {c: -1 for c in range(num_classes)}  # 每个类别最后出现的轮次
        }
    
    # 更新类别最后出现的轮次
    for class_id, seen_count in current_classes_seen.items():
        if seen_count > 0:
            curriculum_state['last_seen'][class_id] = current_epoch
    
    # 识别长期未出现的类别
    current_rare_classes = set()
    for class_id in range(num_classes):
        # 背景类不需要特别处理
        if class_id == 0:
            continue
            
        # 检查是否在过去K轮中未出现
        if current_epoch - curriculum_state['last_seen'][class_id] > k_rounds:
            current_rare_classes.add(class_id)
    
    curriculum_state['rare_classes'] = current_rare_classes
    
    # 更新类别权重
    for class_id in range(num_classes):
        # 重置为基础权重
        base_weight = 1.0
        
        # 对于稀有类别，增加权重
        if class_id in current_rare_classes:
            base_weight *= (1.0 + class_balance_factor * (current_epoch - curriculum_state['last_seen'][class_id]))
        
        # 对于表现好的类别，保持或稍微增加权重
        if class_id in class_dice_scores and class_dice_scores[class_id] > min_dice_threshold:
            base_weight *= 1.0 + min(class_dice_scores[class_id] - min_dice_threshold, 0.5)
        
        curriculum_state['class_weights'][class_id] = base_weight
    
    # 归一化权重
    total_weight = sum(curriculum_state['class_weights'].values())
    for class_id in range(num_classes):
        curriculum_state['class_weights'][class_id] /= total_weight
    
    # 动态更新活动类别集合
    # 添加表现良好的类别
    for class_id in range(num_classes):
        if class_id == 0:
            continue
            
        if class_id in class_dice_scores and class_dice_scores[class_id] > min_dice_threshold * 0.8:
            curriculum_state['active_classes'].add(class_id)
    
    return curriculum_state

def worker_init_fn(worker_id):
    # 使用固定种子避免随机性问题
    seed = 42  # 默认种子
    random.seed(seed + worker_id)

def filter_pseudo_labels(pseudo_prob, class_dice=None, min_pixels=10, dice_threshold=0.3):
    """
    对每个类别进行伪标签过滤
    
    Args:
        pseudo_prob: (B, C, H, W) 形状的伪标签概率
        class_dice: 字典，键为类别ID，值为该类别的Dice系数
        min_pixels: 每个类别需要的最小像素数
        dice_threshold: Dice系数阈值，只有大于此值的类别才被保留
        
    Returns:
        mask: (B, 1, H, W) 形状的掩码，保留满足条件的像素
    """
    batch_size, num_classes, height, width = pseudo_prob.shape
    mask = torch.zeros((batch_size, 1, height, width), device=pseudo_prob.device, dtype=torch.float32)
    
    # 获取每个像素的预测类别和对应概率
    pred_labels = torch.argmax(pseudo_prob, dim=1, keepdim=True)
    
    for b in range(batch_size):
        # 对每个类别进行处理
        for class_id in range(1, num_classes):  # 跳过背景类别0
            # 检查该类别的像素数量
            class_mask = (pred_labels[b] == class_id).squeeze(0)
            class_pixel_count = class_mask.sum().item()
            
            # 检查该类别的Dice性能
            dice_ok = True
            if class_dice is not None and class_id in class_dice:
                dice_ok = class_dice[class_id] >= dice_threshold
            
            # 如果满足条件，则保留该类别的像素
            if class_pixel_count >= min_pixels and dice_ok:
                mask[b, 0] += class_mask.float()
    
    # 确保掩码是二值的（0或1）
    mask = (mask > 0).float()
    return mask

def classwise_confidence_threshold(ema_prob, base_threshold=0.7, min_threshold=0.5, max_threshold=0.95):
    """
    为每个类别计算基于熵的自适应置信度阈值
    
    Args:
        ema_prob: (B, C, H, W) 形状的教师模型概率输出
        base_threshold: 基础阈值
        min_threshold: 最小允许阈值
        max_threshold: 最大允许阈值
        
    Returns:
        threshold_dict: 字典，键为类别ID，值为该类别的置信度阈值
        entropy_map: (B, 1, H, W) 形状的熵图
    """
    # 计算每个像素的熵
    entropy = -torch.sum(ema_prob * torch.log(ema_prob + 1e-10), dim=1, keepdim=True)
    
    # 计算每个类别的平均熵
    batch_size, num_classes, height, width = ema_prob.shape
    threshold_dict = {}
    
    # 获取每个像素的预测类别
    pred_labels = torch.argmax(ema_prob, dim=1, keepdim=True)
    
    for class_id in range(num_classes):
        # 为每个类别计算掩码
        class_mask = (pred_labels == class_id).float()
        class_pixel_count = class_mask.sum()
        
        if class_pixel_count > 0:
            # 计算该类别像素的平均熵
            class_entropy = (entropy * class_mask).sum() / class_pixel_count
            
            # 熵越小，置信度越高，阈值可以设置得更高
            # 将熵映射到阈值范围
            normalized_entropy = class_entropy / torch.log(torch.tensor(num_classes, device=class_entropy.device))
            
            # 熵低时阈值高，熵高时阈值低
            class_threshold = max_threshold - (max_threshold - min_threshold) * normalized_entropy
            
            # 确保阈值在有效范围内
            class_threshold = torch.clamp(class_threshold, min_threshold, max_threshold)
            
            # 如果是背景类别(0)，使用较高的阈值
            if class_id == 0:
                class_threshold = torch.max(class_threshold, torch.tensor(max_threshold - 0.1, device=class_threshold.device))
            
            threshold_dict[class_id] = class_threshold.item()
        else:
            # 如果该类别没有像素，使用基础阈值
            threshold_dict[class_id] = base_threshold
    
    return threshold_dict, entropy

def soft_consistency_loss(student_logits, teacher_logits, mask=None, mode='normalized_logits'):
    """
    软一致性损失，作用于logits而不是类别概率
    
    Args:
        student_logits: 学生模型的logits输出 (B, C, H, W)
        teacher_logits: 教师模型的logits输出 (B, C, H, W)
        mask: 可选的掩码 (B, 1, H, W)，用于过滤像素
        mode: 损失计算模式
            'normalized_logits': 对logits进行L2归一化后计算MSE
            'feature_matching': 使用logits的特征匹配
            'boundary_matching': 使用边界特征匹配
    
    Returns:
        标量损失值
    """
    if mode == 'normalized_logits':
        # 对logits进行L2归一化
        student_norm = F.normalize(student_logits, dim=1)
        teacher_norm = F.normalize(teacher_logits, dim=1)
        
        # 计算MSE损失
        loss = F.mse_loss(student_norm, teacher_norm, reduction='none')
        
    elif mode == 'feature_matching':
        # 直接在logits上计算MSE，但不使用argmax
        loss = F.mse_loss(student_logits, teacher_logits, reduction='none')
        
    elif mode == 'boundary_matching':
        # 计算边界特征的匹配
        # 1. 计算梯度作为边界特征
        student_grad = torch.abs(student_logits[:, 1:, ...] - student_logits[:, :-1, ...])
        student_grad = torch.mean(student_grad, dim=1, keepdim=True)
        
        teacher_grad = torch.abs(teacher_logits[:, 1:, ...] - teacher_logits[:, :-1, ...])
        teacher_grad = torch.mean(teacher_grad, dim=1, keepdim=True)
        
        # 2. 计算边界特征的MSE
        loss = F.mse_loss(student_grad, teacher_grad, reduction='none')
        # 扩展维度以匹配mask的形状
        loss = loss.expand_as(student_logits)
    
    # 应用掩码
    if mask is not None:
        # 确保掩码形状正确
        if len(mask.shape) == 4 and mask.shape[1] == 1:
            # 扩展掩码到类别维度
            mask = mask.expand_as(loss)
        
        # 应用掩码并计算加权平均
        if mask.sum() > 0:
            loss = (loss * mask).sum() / mask.sum()
        else:
            loss = torch.tensor(0.0, device=student_logits.device)
    else:
        # 计算所有像素的平均损失
        loss = loss.mean()
    
    return loss

def get_current_consistency_weight(epoch, config):
    # Consistency ramp-up from https://arxiv.org/abs/1610.02242
    return config["train"]["consistency_weight"] * ramps.sigmoid_rampup(epoch, config["train"]["consistency_rampup"])

def update_ema_variables(model, ema_model, alpha, global_step):
    # Use the true average until the exponential average is more correct
    alpha = min(1 - 1 / (global_step + 1), alpha)
    for ema_param, param in zip(ema_model.parameters(), model.parameters()):
        ema_param.data.mul_(alpha).add_(1 - alpha, param.data)

def generate_boundary_from_uncertainty(softmax_output, threshold=0.1):
    """
    Generates a pseudo boundary label from the uncertainty of the softmax output.
    Low confidence regions are considered boundaries.
    Args:
        softmax_output: (B, C, H, W) tensor of probabilities.
        threshold: The confidence threshold to distinguish boundary from non-boundary.
    Returns:
        A pseudo boundary label (B, 1, H, W).
    """
    max_probs, _ = torch.max(softmax_output, dim=1, keepdim=True)
    # Uncertainty is 1 - max_prob. High uncertainty means low max_prob.
    # We create a binary map: uncertain regions (boundary) are 1, certain regions are 0.
    boundary_pseudo = (max_probs < 1 - threshold).float()
    return boundary_pseudo

def generate_boundary_from_gt(gt_labels, kernel_size=3):
    """
    Generates boundary labels from ground truth segmentation labels.
    Args:
        gt_labels: (B, H, W) ground truth labels
        kernel_size: size of the erosion/dilation kernel
    Returns:
        A boundary label (B, 1, H, W) where 1 indicates boundary pixels.
    """
    batch_size, height, width = gt_labels.shape
    boundary_labels = torch.zeros_like(gt_labels, dtype=torch.float32)
    
    for b in range(batch_size):
        label = gt_labels[b].cpu().numpy()
        
        # Create boundary for each class (excluding background 0)
        for class_id in range(1, int(label.max()) + 1):
            class_mask = (label == class_id).astype(np.uint8)
            
            if class_mask.sum() > 0:
                # Erode and dilate to get boundary
                eroded = binary_erosion(class_mask, iterations=1)
                dilated = binary_dilation(class_mask, iterations=1)
                boundary = dilated.astype(np.float32) - eroded.astype(np.float32)
                
                # Add to boundary labels
                boundary_labels[b] += torch.from_numpy(boundary).cuda()
    
    # Ensure binary output (0 or 1)
    boundary_labels = (boundary_labels > 0).float()
    return boundary_labels.unsqueeze(1)  # Add channel dimension





def train(config):
    # 基本配置验证
    if not config.get("train", {}).get("curriculum_learning", {}).get("enabled", False):
        print("课程学习未启用，将使用标准训练模式")
    
    # 基本训练参数
    base_lr = config["train"]["base_lr"]
    num_classes = config["model"]["model_params"]["num_classes"]
    batch_size = config["train"]["batch_size"]
    labeled_bs = config["train"]["labeled_batch_size"]
    max_iterations = config["train"]["max_iterations"]
    snapshot_path = config["logdir"]
    ema_decay = config["train"]["ema_decay"]
    consistency_weight = config["train"]["consistency_weight"]
    boundary_weight = config["train"].get("boundary_weight", 0.2)  
    
    # 课程学习参数
    curriculum_config = config["train"]["curriculum_learning"]
    curriculum_enabled = curriculum_config.get("enabled", False)
    
    print(f"课程学习模式: {'启用' if curriculum_enabled else '禁用'}")
    
    # 创建模型
    def create_model(ema=False):
        use_curriculum = config["model"]["model_params"].get("use_curriculum", False)
        model = UNetWithBoundary(in_chns=1, class_num=num_classes, use_curriculum=use_curriculum)
        model = model.cuda()
        if ema:
            for param in model.parameters():
                param.detach_()
        return model

    model = create_model() # Student
    ema_model = create_model(ema=True) # Teacher
    
    # 可选：从检查点恢复训练
    resume_from_checkpoint = False  # 设置为True来恢复训练
    start_iter = 0
    if resume_from_checkpoint:
        checkpoint_path = os.path.join(snapshot_path, 'latest.pth')
        if os.path.exists(checkpoint_path):
            print(f"从检查点恢复训练: {checkpoint_path}")
            model.load_state_dict(torch.load(checkpoint_path))
            # 这里可以添加更多恢复逻辑，如优化器状态、迭代次数等

    # 创建数据集
    db_train = ToothLoader2D(
        labeled_paths=[config["data"]["preprocess_path"]+"/label_image", config["data"]["preprocess_path"]+"/label_mask"],
        unlabeled_paths=config["data"]["preprocess_path"]+"/unlabel_image",
        transform=None,
        val_ratio=config["data"]["val_ratio"],
        split='train',
        seed=config["seed"],
        split_json_path=None,  # 使用config中的data_split
        curriculum_mode=curriculum_enabled,
        config=config
    )
    
    db_val = ToothLoader2D(
        labeled_paths=[config["data"]["preprocess_path"]+"/label_image", config["data"]["preprocess_path"]+"/label_mask"],
        unlabeled_paths=None,
        transform=None,
        val_ratio=config["data"]["val_ratio"],
        split='val',
        seed=config["seed"],
        split_json_path=None,
        curriculum_mode=False,  # 验证集不使用课程学习
        config=config
    )

    # 课程学习状态
    current_stage = 1  # 1: 仅监督, 2: 半监督
    current_curriculum_level = 0.0
    recent_metrics_history = []
    curriculum_epochs = curriculum_config.get("curriculum_epochs", 1000)  # 课程学习总轮次
    schedule_type = curriculum_config.get("schedule_type", "linear")  # 课程进度类型
    initial_ratio = curriculum_config.get("initial_ratio", 0.2)  # 初始难度比例
    final_ratio = curriculum_config.get("final_ratio", 1.0)  # 最终难度比例
    warmup_epochs = curriculum_config.get("warmup_epochs", 0)  # 预热轮次
    
    # 早停机制参数
    # 注意：这里的patience是按验证次数计算的，不是按epoch
    early_stopping_patience = config["train"].get("early_stopping_patience", 30)
    best_val_dice = 0.0
    no_improvement_count = 0
    
    # 记录上一次验证的epoch，用于按epoch计数的早停
    last_val_epoch = -1
    
    # 创建批次采样器
    if curriculum_enabled:
        # 设置数据集的最小批次大小要求
        db_train._min_batch_size = batch_size
        batch_sampler = CurriculumBatchSampler(
            dataset=db_train,
            batch_size=batch_size,
            secondary_batch_size=labeled_bs if current_stage == 2 else 0,
            curriculum_level=current_curriculum_level,
            stage=current_stage
        )
    else:
        # 使用原始采样器
        from dataloader.tooth_loader_2d import TwoStreamBatchSampler
        labeled_idxs = db_train.labeled_idxs
        unlabeled_idxs = db_train.unlabeled_idxs
        batch_sampler = TwoStreamBatchSampler(labeled_idxs, unlabeled_idxs, batch_size, labeled_bs)
    
    train_loader = DataLoader(db_train, batch_sampler=batch_sampler, num_workers=0, pin_memory=True, worker_init_fn=worker_init_fn, collate_fn=custom_collate_fn)
    val_loader = DataLoader(db_val, batch_size=1, shuffle=False, num_workers=0, pin_memory=True)
    
    model.train()
    ema_model.train()

    # 使用AdamW优化器替代SGD
    optimizer = optim.AdamW(model.parameters(), lr=base_lr, weight_decay=0.0001)
    
    # 添加余弦退火学习率调度器
    from torch.optim.lr_scheduler import CosineAnnealingLR
    max_epoch = max_iterations // len(train_loader) + 1
    scheduler = CosineAnnealingLR(optimizer, T_max=8000, eta_min=1e-6)
    
    # 损失函数
    ce_loss = nn.CrossEntropyLoss()
    dice_loss = losses.DiceLoss(num_classes)
    bce_loss = nn.BCEWithLogitsLoss()
    consistency_criterion = losses.softmax_mse_loss

    writer = SummaryWriter(snapshot_path)
    logging.info("{} iterations per epoch".format(len(train_loader)))

    iter_num = 0
    best_performance = 0.0
    iterator = tqdm(range(max_epoch), ncols=70)

    for epoch in iterator:
        # 更新课程学习级别
        if curriculum_enabled:
            # 计算当前课程级别
            current_curriculum_level = get_curriculum_level(
                epoch, curriculum_epochs, schedule_type, initial_ratio, final_ratio, warmup_epochs
            )
            
            # 基于性能的自适应课程调整
            if len(recent_metrics_history) > 3:
                # 计算最近几轮的性能变化
                recent_dice = [m['mean_dice'] for m in recent_metrics_history[-3:]]
                performance_trend = recent_dice[-1] - recent_dice[0]
                
                adjustment_factor = 1.0
                current_curriculum_level *= adjustment_factor
                current_curriculum_level = max(0.0, min(1.0, current_curriculum_level))
            
            # 更新数据集和采样器
            db_train.update_curriculum_level(current_curriculum_level)
            # 获取最新的类别性能信息作为class_performance参数
            class_performance = recent_metrics_history[-1].get('class_dice') if recent_metrics_history else None
            # 从配置中获取像素阈值参数，默认为0.0（不进行过滤）
            pixel_threshold = config.get('train', {}).get('curriculum_learning', {}).get('pixel_threshold', 0.0)
            # 更新批次采样器
            batch_sampler.update_curriculum(current_curriculum_level, current_stage, 
                                           class_performance=class_performance, 
                                           pixel_threshold=pixel_threshold, 
                                           epoch=epoch, max_epochs=curriculum_epochs)
            
            # 更新模型课程学习（如果支持）
            if hasattr(model, 'update_curriculum'):
                model.update_curriculum(epoch, curriculum_epochs)
            if hasattr(ema_model, 'update_curriculum'):
                ema_model.update_curriculum(epoch, curriculum_epochs)
                
            # 日志记录课程学习进度和状态
            writer.add_scalar('curriculum/current_level', current_curriculum_level, iter_num)
            if 'performance_trend' in locals():
                writer.add_scalar('curriculum/performance_trend', performance_trend, iter_num)
        
        for i, batch in enumerate(train_loader):
            # 处理批次数据
            if current_stage == 1:
                # 阶段1：仅监督学习
                if isinstance(batch, dict) and 'labeled_images' in batch:
                    labeled_images = batch['labeled_images'].cuda()
                    labeled_labels = batch['labeled_labels'].cuda()
                    unlabeled_images = torch.tensor([]).cuda()
                else:
                    # 处理单个样本的情况
                    labeled_images, labeled_labels = batch[0].cuda(), batch[1].cuda()
                    unlabeled_images = torch.tensor([]).cuda()
            else:
                # 阶段2：半监督学习
                if isinstance(batch, dict) and 'labeled_images' in batch:
                    labeled_images = batch['labeled_images'].cuda()
                    labeled_labels = batch['labeled_labels'].cuda()
                    unlabeled_images = batch['unlabeled_images'].cuda()
                else:
                    print(f"警告: 阶段2收到意外的batch格式: {type(batch)}")
                    # 降级处理
                    if isinstance(batch, (list, tuple)) and len(batch) >= 2:
                        labeled_images, labeled_labels = batch[0].cuda(), batch[1].cuda()
                        unlabeled_images = torch.tensor([]).cuda()
                    else:
                        print(f"错误: 无法处理的batch格式，跳过此batch")
                        continue

            # 前向传播
            try:
                if unlabeled_images.numel() > 0:
                    all_images = torch.cat([labeled_images, unlabeled_images], dim=0)
                    # print(f"阶段2: 处理 {labeled_images.size(0)} 个有标签 + {unlabeled_images.size(0)} 个无标签样本")
                else:
                    all_images = labeled_images
                    # print(f"阶段1: 处理 {labeled_images.size(0)} 个有标签样本")
            except Exception as e:
                print(f"数据处理错误 (iter {iter_num}): {e}")
        

            # Student forward pass
            seg_outputs, boundary_outputs = model(all_images)
            seg_outputs_soft = torch.softmax(seg_outputs, dim=1)
            
            # Teacher forward pass
            with torch.no_grad():
                ema_seg_outputs, ema_boundary_outputs = ema_model(all_images)
                ema_seg_outputs_soft = torch.softmax(ema_seg_outputs, dim=1)

            # 分离结果
            labeled_seg_outputs = seg_outputs[:labeled_images.size(0)]
            labeled_boundary_outputs = boundary_outputs[:labeled_images.size(0)]
            
            if unlabeled_images.numel() > 0:
                unlabeled_seg_outputs_soft = seg_outputs_soft[labeled_images.size(0):]
                unlabeled_boundary_outputs = boundary_outputs[labeled_images.size(0):]
                ema_unlabeled_seg_soft = ema_seg_outputs_soft[labeled_images.size(0):]
                ema_unlabeled_boundary = ema_boundary_outputs[labeled_images.size(0):]

            # --- 监督损失 (有标签数据) ---
            loss_ce = ce_loss(labeled_seg_outputs, labeled_labels.long())
            
            # 生成边界标签
            with torch.no_grad():
                gt_boundary_labels = generate_boundary_from_gt(labeled_labels)
                gt_boundary_labels = gt_boundary_labels.cuda()
            
            loss_boundary_supervised = bce_loss(labeled_boundary_outputs, gt_boundary_labels)

            # 连通性损失
            with torch.no_grad():
                pred_labels_for_conn = torch.argmax(torch.softmax(labeled_seg_outputs, dim=1), dim=1)
            connectivity_weight_val = config["train"].get("connectivity_weight", 0.0)
            if connectivity_weight_val > 0:
                loss_connectivity = connectivity_loss(
                    pred_labels_for_conn, 
                    one_hot=False, 
                    class_dim=1, 
                    lambda_conn=connectivity_weight_val
                )
            else:
                loss_connectivity = torch.tensor(0.0, device=loss_ce.device)

            supervised_loss = loss_ce + boundary_weight * loss_boundary_supervised + loss_connectivity

            # --- 一致性损失 (无标签数据) ---
            if current_stage == 2 and unlabeled_images.numel() > 0:
                # 获取半监督相关参数
                min_pixels = config["train"].get("min_pixels_per_class", 5)
                dice_threshold = config["train"].get("class_dice_threshold", 0.3)
                
                # 计算类别自适应的置信度阈值
                threshold_dict, entropy_map = classwise_confidence_threshold(
                    ema_unlabeled_seg_soft,
                    min_threshold=config["train"].get("min_confidence_threshold", 0.6),
                    max_threshold=config["train"].get("max_confidence_threshold", 0.95)
                )
                
                # 生成类别感知的伪标签掩码
                class_dice_scores = recent_metrics_history[-1].get('class_dice', {}) if recent_metrics_history else {}
                class_masks = filter_pseudo_labels(
                    ema_unlabeled_seg_soft,
                    class_dice_scores,
                    min_pixels=min_pixels,
                    dice_threshold=dice_threshold
                )
                
                # 创建整体掩码（所有类别掩码的并集）
                if class_masks is not None and class_masks.sum() > 0:
                    # 确保掩码在空间维度上进行逻辑或操作
                    confidence_mask = class_masks.sum(dim=1, keepdim=True) > 0
                    confidence_mask = confidence_mask.float()
                    
                    # 使用软一致性损失，约束形状而非类别
                    consistency_loss_seg = soft_consistency_loss(
                        student_logits=seg_outputs[labeled_images.size(0):],
                        teacher_logits=ema_seg_outputs[labeled_images.size(0):],
                        mask=confidence_mask,
                        mode=config["train"].get("consistency_loss_mode", "normalized_logits")
                    )
                    
                    # 记录掩码覆盖率
                    mask_coverage = confidence_mask.mean().item()
                else:
                    consistency_loss_seg = torch.tensor(0.0, device=supervised_loss.device)
                    mask_coverage = 0.0
                
                # 边界一致性损失
                with torch.no_grad():
                    pseudo_boundary_labels = generate_boundary_from_uncertainty(ema_unlabeled_seg_soft)
                
                consistency_loss_boundary = bce_loss(unlabeled_boundary_outputs, pseudo_boundary_labels)
                
                # 使用softmax map进行连通性损失计算
                unsup_connectivity_weight_val = config["train"].get("unsup_connectivity_weight", 0.0)
                if unsup_connectivity_weight_val > 0:
                    loss_connectivity_unsup = connectivity_loss(
                        ema_unlabeled_seg_soft,
                        one_hot=False,
                        class_dim=1,
                        lambda_conn=unsup_connectivity_weight_val,
                        use_soft_connectivity=True
                    )
                else:
                    loss_connectivity_unsup = torch.tensor(0.0, device=supervised_loss.device)

                consistency_loss = consistency_loss_seg + boundary_weight * consistency_loss_boundary + loss_connectivity_unsup
                
                # 获取一致性权重（使用改进的函数）
                consistency_weight_val = get_current_consistency_weight(epoch, config)
                
                # 总损失
                loss = supervised_loss + consistency_weight_val * consistency_loss
            else:
                # 阶段1：仅监督损失
                consistency_loss = torch.tensor(0.0, device=supervised_loss.device)
                consistency_weight_val = 0.0
                loss = supervised_loss
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            update_ema_variables(model, ema_model, ema_decay, iter_num)

            # 使用余弦退火调度器更新学习率
            scheduler.step()
            lr_ = optimizer.param_groups[0]['lr']

            iter_num += 1

            # 日志记录
            writer.add_scalar('info/lr', lr_, iter_num)
            writer.add_scalar('info/total_loss', loss.item(), iter_num)
            writer.add_scalar('info/supervised_loss', supervised_loss.item(), iter_num)
            writer.add_scalar('info/loss_connectivity', loss_connectivity, iter_num)
            writer.add_scalar('info/consistency_loss', consistency_loss.item(), iter_num)
            writer.add_scalar('info/consistency_weight', consistency_weight_val, iter_num)
            writer.add_scalar('info/loss_boundary_sup', loss_boundary_supervised.item(), iter_num)
            
            # 添加掩码覆盖率记录
            if current_stage == 2 and unlabeled_images.numel() > 0:
                writer.add_scalar('info/mask_coverage', mask_coverage, iter_num)
                writer.add_scalar('info/confidence_threshold', confidence_threshold, iter_num)
            writer.add_scalar('curriculum/current_stage', current_stage, iter_num)
            writer.add_scalar('curriculum/curriculum_level', current_curriculum_level, iter_num)
            
            # 记录数据批次信息
            writer.add_scalar('data/labeled_batch_size', labeled_images.size(0), iter_num)
            if unlabeled_images.numel() > 0:
                writer.add_scalar('data/unlabeled_batch_size', unlabeled_images.size(0), iter_num)
            else:
                writer.add_scalar('data/unlabeled_batch_size', 0, iter_num)
            
            # 课程学习日志
            if curriculum_enabled:
                # 创建符合log_tooth_curriculum_progress要求的难度结果结构
                difficulty_results = {}
                if hasattr(db_train, 'unlabeled_difficulty_scores'):
                    for idx, score in db_train.unlabeled_difficulty_scores.items():
                        difficulty_results[idx] = {
                            'difficulty_score': score,
                            'case_type': 'unknown'
                        }
                
                current_samples = []
                log_tooth_curriculum_progress(writer, current_curriculum_level, current_stage, 
                                            difficulty_results, current_samples, epoch, iter_num)

            if iter_num % 50 == 0:
                # 可视化
                image = labeled_images[0, 0:1, :, :]
                writer.add_image('train/Labeled_Image', image, iter_num)
                
                outputs_pred = torch.argmax(torch.softmax(labeled_seg_outputs, dim=1), dim=1)
                pred_color = colorize_label(outputs_pred[0].cpu().numpy(), num_classes)
                writer.add_image('train/Labeled_Prediction', pred_color, iter_num)
                
                labs_color = colorize_label(labeled_labels[0].cpu().numpy(), num_classes)
                writer.add_image('train/Labeled_GroundTruth', labs_color, iter_num)

                writer.add_image('train/Labeled_Boundary_Prediction', torch.sigmoid(labeled_boundary_outputs[0]), iter_num)
                writer.add_image('train/Labeled_Boundary_GT', gt_boundary_labels[0], iter_num)
                
                if current_stage == 2 and unlabeled_images.numel() > 0:
                    writer.add_image('train/Unlabeled_Boundary_Prediction', torch.sigmoid(unlabeled_boundary_outputs[0]), iter_num)
                    writer.add_image('train/Unlabeled_Boundary_Pseudo', pseudo_boundary_labels[0], iter_num)
            
            # 验证逻辑
            if iter_num > 0 and iter_num % config["train"]["val_interval"] == 0:
                model.eval()
                val_loss = 0.0
                val_dice = 0.0
                val_iou = 0.0
                val_pixel_acc = 0.0
                val_count = 0
                val_visualization_done = False
                with torch.no_grad():
                    for val_batch in val_loader:
                        if isinstance(val_batch, dict):
                            val_images = val_batch['labeled_images'].cuda()
                            val_labels = val_batch['labeled_labels'].cuda()
                        else:
                            val_images, val_labels = val_batch
                            val_images, val_labels = val_images.cuda(), val_labels.cuda()

                        val_outputs, _ = model(val_images)
                        val_outputs_soft = torch.softmax(val_outputs, dim=1)
                        
                        val_loss_ce = ce_loss(val_outputs, val_labels.long())
                        val_loss_dice = dice_loss(val_outputs_soft, val_labels.long())
                        val_loss += (val_loss_ce + val_loss_dice).item()

                        pred = torch.argmax(val_outputs_soft, dim=1)
                        
                        metrics = calculate_validation_metrics(pred, val_labels, num_classes)
                        val_dice += metrics['mean_dice']
                        val_iou += metrics['mean_iou']
                        val_pixel_acc += metrics['pixel_accuracy']
                        val_count += 1
                        
                        if not val_visualization_done:
                            # 显示第一个验证样本的详细信息
                            val_image = val_images[0, 0:1, :, :]
                            writer.add_image('val/Image', val_image, iter_num)
                            
                            val_pred = torch.argmax(val_outputs_soft, dim=1)
                            pred_color = colorize_label(val_pred[0].cpu().numpy(), num_classes).astype(np.float32)
                            writer.add_image('val/Prediction', pred_color, iter_num)
                            
                            gt_color = colorize_label(val_labels[0].cpu().numpy(), num_classes).astype(np.float32)
                            writer.add_image('val/GroundTruth', gt_color, iter_num)
                            
                            val_prob = torch.max(val_outputs_soft, dim=1, keepdim=True)[0]
                            writer.add_image('val/Confidence', val_prob[0, ...], iter_num)
                            
                            # 显示多个验证样本的图像预览（最多4个）
                            for i in range(min(4, len(val_images))):
                                writer.add_image(f'val/Image_{i}', val_images[i, 0:1, :, :], iter_num)
                                
                            val_visualization_done = True
                
                if val_count > 0:
                    val_loss /= val_count
                    val_dice /= val_count
                    val_iou /= val_count
                    val_pixel_acc /= val_count
                    
                    # 记录验证指标
                    current_metrics = {
                        'mean_dice': val_dice,
                        'mean_iou': val_iou,
                        'pixel_accuracy': val_pixel_acc,
                        'val_loss': val_loss,
                        'class_dice': metrics['class_dice']  # 添加每个类别的Dice系数信息
                    }
                    recent_metrics_history.append(current_metrics)
                    if len(recent_metrics_history) > 10:
                        recent_metrics_history.pop(0)
                    
                    writer.add_scalar('val/val_loss', val_loss, iter_num)
                    writer.add_scalar('val/val_dice', val_dice, iter_num)
                    writer.add_scalar('val/val_iou', val_iou, iter_num)
                    writer.add_scalar('val/val_pixel_acc', val_pixel_acc, iter_num)
                    
                    logging.info('iteration %d : val_loss : %f, val_dice : %f, val_iou : %f, val_pixel_acc : %f' % 
                               (iter_num, val_loss, val_dice, val_iou, val_pixel_acc))
                    print("iteration %d : val_loss : %f, val_dice : %f, val_iou : %f, val_pixel_acc : %f" % 
                          (iter_num, val_loss, val_dice, val_iou, val_pixel_acc))
                    
                    # 早停机制检查 - 按epoch计数
                    if val_dice > best_val_dice:
                        best_val_dice = val_dice
                        no_improvement_count = 0
                        # 保存最佳模型
                        best_performance = val_dice
                        save_best = os.path.join(snapshot_path, 'best_model.pth')
                        torch.save(model.state_dict(), save_best)
                        logging.info("save best model to {}".format(save_best))
                        print("save best model to {}".format(save_best))
                    else:
                        # 确保每个epoch只增加一次计数
                        if epoch > last_val_epoch:
                            no_improvement_count += 1
                            last_val_epoch = epoch
                            print(f"早停计数: {no_improvement_count}/{early_stopping_patience}")
                            
                        if no_improvement_count >= early_stopping_patience:
                            print(f"早停: {early_stopping_patience}轮没有性能提升，停止训练")
                            writer.close()
                            return best_val_dice
                    
                    # 检查阶段转换
                    if curriculum_enabled and current_stage == 1:
                        # 使用简单的阶段转换条件
                        curriculum_learning = config["train"].get("curriculum_learning", {})
                        min_epochs_stage1 = curriculum_learning.get("stage_transition", {}).get("stage1_min_epochs", 30)
                        min_dice_threshold = curriculum_learning.get("stage_transition", {}).get("stage1_performance_threshold", 0.45)
                        
                        if epoch >= min_epochs_stage1 and current_metrics.get('mean_dice', 0) >= min_dice_threshold:
                            print(f"阶段转换: 从阶段1转换到阶段2 (Epoch {epoch})")
                            current_stage = 2
                            # 获取当前可用的无标签样本数量并记录
                            try:
                                if hasattr(batch_sampler, 'unlabeled_indices'):
                                    available_unlabeled = len(batch_sampler.unlabeled_indices)
                                    logging.info(f"课程学习转换到阶段2：半监督学习，当前可用无标签样本数: {available_unlabeled}")
                            except Exception as e:
                                logging.warning(f"获取无标签样本数量失败: {e}")
                            
                            # 设置教师模型用于无标签数据的牙齿难度分析
                            print("设置教师模型进行无标签数据的牙齿难度分析...")
                            # 传递class_dice作为class_performance参数，用于单类别课程学习
                            db_train.set_teacher_model(ema_model, class_performance=metrics['class_dice'])
                            
                            # 转换到阶段2
                            db_train.transition_to_stage2()
                            
                            # 更新批次采样器，现在包含无标签数据
                            batch_sampler = CurriculumBatchSampler(
                                dataset=db_train,
                                batch_size=batch_size,
                                secondary_batch_size=batch_size - labeled_bs,  # 无标签数据批次大小
                                curriculum_level=current_curriculum_level,
                                stage=current_stage
                            )
                            
                            # 重新创建数据加载器
                            train_loader = DataLoader(db_train, batch_sampler=batch_sampler, 
                                                    num_workers=0, pin_memory=True, 
                                                    worker_init_fn=worker_init_fn, 
                                                    collate_fn=custom_collate_fn)
                            
                            print(f"阶段2开始：使用所有{len(db_train.labeled_idxs)}个标签样本 + 课程筛选的无标签样本")
                
                model.train()

            if iter_num % config["train"]["save_interval"] == 0:
                save_mode_path = os.path.join(snapshot_path, 'latest.pth')
                torch.save(model.state_dict(), save_mode_path)
                logging.info("save model to {}".format(save_mode_path))
            if iter_num >= max_iterations:
                break
        if iter_num >= max_iterations:
            break
    

    
    writer.close()
    return best_val_dice

def calculate_validation_metrics(pred, target, num_classes):
    """计算详细的验证指标（排除背景类别0）"""
    metrics = {}
    
    # 计算Dice系数（排除背景类别0）
    dice_scores = []
    class_dice = {}
    for class_id in range(1, num_classes):  # 从1开始，跳过背景类别0
        pred_mask = (pred == class_id).float()
        target_mask = (target == class_id).float()
        
        # 只有当目标中存在该类别时才计算Dice
        if target_mask.sum() > 0:
            intersection = (pred_mask * target_mask).sum()
            union = pred_mask.sum() + target_mask.sum()
            
            if union > 0:
                dice = (2.0 * intersection) / union
            else:
                dice = 1.0 if intersection == 0 else 0.0
            
            dice_scores.append(dice)
            class_dice[class_id] = float(dice)
    
    metrics['mean_dice'] = float(sum(dice_scores) / len(dice_scores)) if dice_scores else 0.0
    metrics['dice_scores'] = dice_scores
    metrics['class_dice'] = class_dice  # 添加每个类别的Dice系数字典
    
    # 计算IoU (Intersection over Union)（排除背景类别0）
    iou_scores = []
    for class_id in range(1, num_classes):  # 从1开始，跳过背景类别0
        pred_mask = (pred == class_id).float()
        target_mask = (target == class_id).float()
        
        # 只有当目标中存在该类别时才计算IoU
        if target_mask.sum() > 0:
            intersection = (pred_mask * target_mask).sum()
            union = pred_mask.sum() + target_mask.sum() - intersection
            
            if union > 0:
                iou = intersection / union
            else:
                iou = 1.0 if intersection == 0 else 0.0
            
            iou_scores.append(iou)
    
    metrics['mean_iou'] = float(sum(iou_scores) / len(iou_scores)) if iou_scores else 0.0
    metrics['iou_scores'] = iou_scores
    
    # 计算像素准确率（排除背景类别0）
    non_background_mask = (target != 0)
    if non_background_mask.sum() > 0:
        pixel_acc = (pred[non_background_mask] == target[non_background_mask]).float().mean()
    else:
        pixel_acc = 0.0
    metrics['pixel_accuracy'] = float(pixel_acc)
    
    return metrics

# 替换整个主函数部分的超参数搜索逻辑
if __name__ == "__main__":
    # 加载基础配置
    config = load_config("config/curriculum_self_train.json")
    
    # 超参数搜索部分 - 网格搜索
    print("\n========== 开始边界权重和一致性权重的网格搜索 ==========\n")
    
    # 设置搜索参数
    base_lr = 0.001  # 固定学习率
    boundary_weights = [0.1]
    consistency_weights = [0.1]
    # 为网格搜索创建结果目录
    log_dir = config["logdir"]
    grid_search_dir = os.path.join(log_dir, "grid_search_boundary_consistency")
    os.makedirs(grid_search_dir, exist_ok=True)
    
    # 生成所有参数组合（网格搜索）
    param_combinations = list(product(boundary_weights, consistency_weights))
    total_combinations = len(param_combinations)
    
    # 存储所有实验结果
    grid_search_results = []
    
    # 运行网格搜索实验
    for i, (boundary_weight, consistency_weight) in enumerate(param_combinations):
        print(f"\n正在运行实验 {i+1}/{total_combinations}:")
        print(f"  boundary_weight = {boundary_weight}")
        print(f"  consistency_weight = {consistency_weight}")
        
        # 创建独立的日志目录，使用参数值命名
        param_dir = os.path.join(grid_search_dir, f"bw_{boundary_weight}_cw_{consistency_weight}")
        os.makedirs(param_dir, exist_ok=True)
        
        # 更新配置
        config["train"]["base_lr"] = base_lr
        config["train"]["boundary_weight"] = boundary_weight
        config["train"]["consistency_weight"] = consistency_weight
        config["logdir"] = param_dir
        
        # 运行训练
        best_dice = train(config)
        
        # 记录结果
        result = {
            "boundary_weight": boundary_weight,
            "consistency_weight": consistency_weight,
            "best_val_dice": best_dice,
            "experiment_path": param_dir
        }
        grid_search_results.append(result)
        
        # 保存结果（每次迭代都保存，以防程序中断）
        with open(os.path.join(grid_search_dir, "grid_search_results.json"), "w") as f:
            json.dump(grid_search_results, f, indent=2)
        
        # 打印当前最佳结果
        if grid_search_results:
            best_result = max(grid_search_results, key=lambda x: x['best_val_dice'])
            print(f"\n当前最佳结果:")
            print(f"  boundary_weight = {best_result['boundary_weight']}")
            print(f"  consistency_weight = {best_result['consistency_weight']}")
            print(f"  best_val_dice = {best_result['best_val_dice']:.4f}")
    
    # 找出最优参数组合
    if grid_search_results:
        best_result = max(grid_search_results, key=lambda x: x['best_val_dice'])
        print("\n========== 网格搜索完成！==========")
        print(f"\n最优参数组合:")
        print(f"  boundary_weight = {best_result['boundary_weight']}")
        print(f"  consistency_weight = {best_result['consistency_weight']}")
        print(f"  对应的最佳验证Dice系数 = {best_result['best_val_dice']:.4f}")
        print(f"  实验路径 = {best_result['experiment_path']}")
    
    # 保存汇总报告
    summary = {
        "grid_search_results": grid_search_results,
        "best_parameters": best_result if grid_search_results else None,
        "search_space": {
            "boundary_weights": boundary_weights,
            "consistency_weights": consistency_weights,
            "base_lr": base_lr
        }
    }
    
    with open(os.path.join(grid_search_dir, "grid_search_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    
    print("\n网格搜索结果保存在:", grid_search_dir)