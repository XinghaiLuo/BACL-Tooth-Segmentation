import json
import numpy as np
from scipy import ndimage
import torch
import json

def load_config(config_path):
    with open(config_path, 'r') as f:
        config = json.load(f)
    return config

def calculate_dice(pred, target, num_classes):
    """计算Dice系数（排除背景类别0）"""
    dice_scores = []
    for class_id in range(1, num_classes):  # 从1开始，跳过背景类别0
        pred_mask = (pred == class_id).float()
        target_mask = (target == class_id).float()
        
        intersection = (pred_mask * target_mask).sum()
        union = pred_mask.sum() + target_mask.sum()
        
        if union > 0:
            dice = (2.0 * intersection) / union
        else:
            dice = 1.0 if intersection == 0 else 0.0
        
        dice_scores.append(dice)
    
    return float(sum(dice_scores) / len(dice_scores)) if dice_scores else 0.0

def connectivity_loss(pred_labels, one_hot=False, class_dim=1, lambda_conn=1.0):
    """
    计算连通性损失，鼓励预测结果中的前景类是连通的。
    基于形态学操作，惩罚小的不连通组件和孔洞。

    Args:
        pred_labels (torch.Tensor): 预测的标签图。
            如果 one_hot=False: 形状为 (B, H, W)，类型为 long，包含类别索引。
            如果 one_hot=True: 形状为 (B, C, H, W)，类型为 float，包含 one-hot 编码。
        one_hot (bool): 指示 pred_labels 是否为 one-hot 编码。
        class_dim (int): 当 one_hot=True 时，类别所在的维度。
        lambda_conn (float): 连通性损失的权重系数。

    Returns:
        torch.Tensor: 标量，连通性损失值。
    """
    if pred_labels.numel() == 0:
        return torch.tensor(0.0, device=pred_labels.device)

    if one_hot:
        # 如果是 one-hot 编码，转换为类别索引 (B, H, W)
        pred_labels = torch.argmax(pred_labels, dim=class_dim)

    batch_size = pred_labels.shape[0]
    # 确保conn_loss始终是tensor类型
    conn_loss = torch.tensor(0.0, device=pred_labels.device)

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
            # 使用连通组件标记
            labeled_components, num_components = ndimage.label(class_mask)
            
            if num_components > 1:
                # 找到除了最大组件之外的所有小组件
                component_sizes = ndimage.sum_labels(class_mask, labeled_components, range(num_components + 1))
                largest_component_label = np.argmax(component_sizes)
                
                # 创建一个小组件掩码（除了最大组件）
                small_components_mask = (labeled_components > 0) & (labeled_components != largest_component_label)
                
                # 对小组件区域施加损失（鼓励模型减少这些区域）
                conn_loss += torch.sum(
                    torch.from_numpy(small_components_mask.astype(np.float32)).to(pred_labels.device)
                )

            # --- 计算孔洞的损失 ---
            # 对当前类别的掩码取反，得到背景区域
            inverted_mask = 1 - class_mask
            # 在原始掩码的边界上，孔洞标记可能不准确，所以先填充边界
            # 或者，更简单地，我们直接在类掩码内部找孔洞
            # 使用连通组件标记反转后的掩码
            labeled_holes, num_holes = ndimage.label(inverted_mask)
            
            if num_holes > 1:
                 # 孔洞是被类掩码包围的背景区域。我们需要找到那些真正被类掩码包围的孔洞。
                 # 一个简单的方法是假设图像边界外是背景。
                 # 因此，与图像边界相连的“孔洞”组件实际上是外部背景，不是真正的孔洞。
                 # 我们可以通过检查哪些孔洞组件与边界接触来过滤掉它们。
                 
                 # 创建一个边界标记
                 border_mask = np.zeros_like(labeled_holes, dtype=bool)
                 border_mask[0, :] = True
                 border_mask[-1, :] = True
                 border_mask[:, 0] = True
                 border_mask[:, -1] = True
                 
                 # 找到与边界相连的孔洞组件
                 border_labels = np.unique(labeled_holes[border_mask])
                 # 这些不是真正的内部孔洞
                 
                 # 计算所有孔洞的大小
                 hole_sizes = ndimage.sum_labels(inverted_mask, labeled_holes, range(num_holes + 1))
                 
                 # 遍历所有孔洞组件（除了背景 0）
                 for hole_label in range(1, num_holes + 1):
                     if hole_label in border_labels:
                         continue # 跳过与边界相连的，不是内部孔洞
                      
                     hole_size = hole_sizes[hole_label]
                     if hole_size > 0: # 是一个有效的内部孔洞
                         # 创建孔洞掩码
                         hole_mask = (labeled_holes == hole_label)
                         # 对孔洞区域施加损失（鼓励模型填充这些孔洞）
                         conn_loss += torch.sum(
                             torch.from_numpy(hole_mask.astype(np.float32)).to(pred_labels.device)
                         )

    # 平均批次损失或总损失，可以根据需要调整
    # conn_loss = conn_loss / batch_size # 平均
    return lambda_conn * conn_loss # 返回总损失 * 权重
    
def calculate_validation_metrics(pred, target, num_classes):
    metrics = {}
    dice_scores = []
    iou_scores = []
    class_dice = {}

    for class_id in range(1, num_classes):  # 排除背景
        pred_mask = (pred == class_id).float()
        target_mask = (target == class_id).float()
        
        # 只有当目标中存在该类别时才计算Dice和IoU
        if target_mask.sum() > 0:
            intersection = (pred_mask * target_mask).sum()
            pred_sum = pred_mask.sum()
            target_sum = target_mask.sum()
            union = pred_sum + target_sum

            # Dice - 修正计算逻辑，确保未出现类别不会被置为1
            if union == 0:
                dice = 0.0  # 当目标中存在该类别但预测和目标都为0时，设为0而不是1
            else:
                dice = (2.0 * intersection) / union
            dice_scores.append(dice)
            class_dice[class_id] = dice

            # IoU
            if union - intersection > 0:
                iou = intersection / (union - intersection)
            else:
                iou = 0.0 if union == 0 else 1.0  # 同样修正IoU的计算逻辑
            iou_scores.append(iou)
        else:
            # 目标中不存在该类别时，不加入计算
            class_dice[class_id] = None  # 标记为不存在

    metrics['mean_dice'] = sum(dice_scores) / len(dice_scores) if dice_scores else 0.0
    metrics['dice_scores'] = dice_scores
    metrics['class_dice'] = class_dice  # 保存每个类别的Dice分数，用于Stage2中的类别级训练
    metrics['mean_iou'] = sum(iou_scores) / len(iou_scores) if iou_scores else 0.0
    metrics['iou_scores'] = iou_scores

    # Pixel Accuracy (excluding background)
    non_bg_mask = (target != 0)
    if non_bg_mask.sum() > 0:
        pixel_acc = (pred[non_bg_mask] == target[non_bg_mask]).float().mean()
    else:
        pixel_acc = 0.0
    metrics['pixel_accuracy'] = float(pixel_acc)

    return metrics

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

# --- 课程学习辅助函数 ---
def get_confidence_threshold(epoch, total_epochs, start_thresh=0.5, end_thresh=0.9):
    """
    根据当前epoch，计算用于筛选无标签样本的置信度阈值。
    阈值从start_thresh线性增加到end_thresh。
    
    Args:
        epoch (int): 当前训练的epoch。
        total_epochs (int): 总的训练epoch数。
        start_thresh (float): 起始阈值。
        end_thresh (float): 结束阈值。
    
    Returns:
        float: 当前epoch的置信度阈值。
    """
    return start_thresh + (end_thresh - start_thresh) * (epoch / total_epochs)

def calculate_mean_confidence(softmax_output):
    """
    计算每个样本的平均预测置信度。
    
    Args:
        softmax_output (torch.Tensor): 形状为 (B, C, H, W) 的softmax概率图。
    
    Returns:
        torch.Tensor: 形状为 (B,) 的平均置信度向量。
    """
    # 找到每个像素的最大概率 (B, H, W)
    max_probs, _ = torch.max(softmax_output, dim=1)
    # 计算每个样本在所有像素上的平均置信度 (B,)
    mean_confidence = max_probs.view(max_probs.size(0), -1).mean(dim=1)
    return mean_confidence

def calculate_foreground_confidence(softmax_output):
    """
    计算每个样本中，前景区域的平均预测置信度。
    只考虑预测类别为前景的像素。
    
    Args:
        softmax_output (torch.Tensor): 形状为 (B, C, H, W) 的softmax概率图。
    
    Returns:
        torch.Tensor: 形状为 (B,) 的平均置信度向量。
    """
    # 获取每个像素的最大概率 (B, H, W)
    max_probs, pred_classes = torch.max(softmax_output, dim=1) # pred_classes: (B, H, W)
    
    # 创建一个前景掩码：预测类别不为0的像素
    foreground_mask = (pred_classes != 0).float() # (B, H, W)
    
    # 将背景像素的置信度置为0
    masked_confidence = max_probs * foreground_mask # (B, H, W)
    
    # 计算前景区域的平均置信度
    # sum over H and W, then divide by the number of foreground pixels
    sum_confidence = masked_confidence.view(masked_confidence.size(0), -1).sum(dim=1) # (B,)
    num_foreground_pixels = foreground_mask.view(foreground_mask.size(0), -1).sum(dim=1) # (B,)
    
    # 防止除以0
    mean_foreground_confidence = sum_confidence / (num_foreground_pixels + 1e-8)
    
    return mean_foreground_confidence


# --- 课程学习难度分析函数 ---

def compute_image_complexity(image, edge_threshold=100, texture_window_size=5):
    """
    计算图像复杂度，基于边缘密度、纹理变化和对比度。
    
    Args:
        image (np.ndarray): 输入图像，形状为 (H, W) 或 (1, H, W)
        edge_threshold (float): 边缘检测阈值
        texture_window_size (int): 纹理分析窗口大小
    
    Returns:
        float: 图像复杂度分数，范围 [0, 1]，值越大表示越复杂
    """
    try:
        # 确保图像是2D的
        if len(image.shape) == 3:
            image = image[0]  # 取第一个通道
        
        # 归一化到 [0, 255]
        if image.max() <= 1.0:
            image = (image * 255).astype(np.uint8)
        else:
            image = image.astype(np.uint8)
        
        # 1. 边缘密度分析
        from scipy import ndimage
        # 使用Sobel算子计算梯度
        grad_x = ndimage.sobel(image, axis=1)
        grad_y = ndimage.sobel(image, axis=0)
        gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        
        # 计算边缘像素比例
        edge_pixels = gradient_magnitude > edge_threshold
        edge_density = np.sum(edge_pixels) / image.size
        
        # 2. 纹理变化分析（局部标准差）
        from scipy.ndimage import uniform_filter
        # 计算局部均值和局部方差
        local_mean = uniform_filter(image.astype(np.float64), size=texture_window_size)
        local_sqr_mean = uniform_filter(image.astype(np.float64)**2, size=texture_window_size)
        local_variance = local_sqr_mean - local_mean**2
        
        # 纹理复杂度为局部方差的平均值
        texture_complexity = np.mean(np.sqrt(np.maximum(local_variance, 0)))
        
        # 3. 对比度分析
        # 使用图像的标准差作为对比度指标
        contrast = np.std(image.astype(np.float64))
        
        # 归一化各个指标到 [0, 1] 范围
        edge_density = min(edge_density * 10, 1.0)  # 边缘密度通常较小，放大10倍
        texture_complexity = min(texture_complexity / 50.0, 1.0)  # 根据经验值归一化
        contrast = min(contrast / 100.0, 1.0)  # 根据经验值归一化
        
        # 综合复杂度（等权重）
        complexity_score = (edge_density + texture_complexity + contrast) / 3.0
        
        return float(complexity_score)
        
    except Exception as e:
        print(f"Warning: Error computing image complexity: {e}")
        return 0.5  # 返回中等复杂度作为默认值

def compute_segmentation_complexity(mask, num_classes=53):
    """
    计算分割复杂度，基于对象数量、大小变化和边界不规则性。
    
    Args:
        mask (np.ndarray): 分割掩码，形状为 (H, W)，包含类别索引
        num_classes (int): 总类别数
    
    Returns:
        float: 分割复杂度分数，范围 [0, 1]，值越大表示越复杂
    """
    try:
        # 确保mask是2D的
        if len(mask.shape) == 3:
            mask = mask[0] if mask.shape[0] == 1 else np.argmax(mask, axis=0)
        
        mask = mask.astype(np.int32)
        
        # 1. 对象数量分析
        unique_labels = np.unique(mask)
        foreground_labels = unique_labels[unique_labels != 0]  # 排除背景
        num_objects = len(foreground_labels)
        
        if num_objects == 0:
            return 0.0  # 没有前景对象，复杂度为0
        
        # 2. 对象大小变化分析
        object_sizes = []
        boundary_irregularities = []
        
        for label_id in foreground_labels:
            object_mask = (mask == label_id).astype(np.uint8)
            object_size = np.sum(object_mask)
            
            if object_size > 0:
                object_sizes.append(object_size)
                
                # 3. 边界不规则性分析
                # 计算对象的周长和面积比
                contours = ndimage.find_objects(object_mask)
                if contours and contours[0] is not None:
                    # 计算边界像素数量
                    from scipy.ndimage import binary_erosion
                    eroded = binary_erosion(object_mask)
                    boundary_pixels = np.sum(object_mask) - np.sum(eroded)
                    
                    # 计算紧凑度（周长^2 / 面积），圆形为最紧凑
                    if object_size > 1:
                        compactness = (boundary_pixels ** 2) / object_size
                        boundary_irregularities.append(compactness)
        
        # 计算各项复杂度指标
        # 对象数量复杂度（归一化到预期的最大对象数）
        max_expected_objects = min(num_classes - 1, 20)  # 假设最多20个对象
        object_count_complexity = min(num_objects / max_expected_objects, 1.0)
        
        # 大小变化复杂度（使用变异系数）
        if len(object_sizes) > 1:
            size_mean = np.mean(object_sizes)
            size_std = np.std(object_sizes)
            size_variation_complexity = min(size_std / (size_mean + 1e-8), 2.0) / 2.0
        else:
            size_variation_complexity = 0.0
        
        # 边界不规则性复杂度
        if boundary_irregularities:
            # 归一化紧凑度分数
            mean_compactness = np.mean(boundary_irregularities)
            boundary_complexity = min(mean_compactness / 50.0, 1.0)  # 根据经验值归一化
        else:
            boundary_complexity = 0.0
        
        # 综合分割复杂度
        segmentation_complexity = (
            0.4 * object_count_complexity + 
            0.3 * size_variation_complexity + 
            0.3 * boundary_complexity
        )
        
        return float(segmentation_complexity)
        
    except Exception as e:
        print(f"Warning: Error computing segmentation complexity: {e}")
        return 0.5  # 返回中等复杂度作为默认值

def compute_annotation_quality(image, mask):
    """
    计算标注质量，基于边界清晰度和标签一致性。
    
    Args:
        image (np.ndarray): 原始图像，形状为 (H, W) 或 (1, H, W)
        mask (np.ndarray): 分割掩码，形状为 (H, W)
    
    Returns:
        float: 标注质量分数，范围 [0, 1]，值越大表示质量越好（难度越低）
    """
    try:
        # 确保图像和掩码都是2D的
        if len(image.shape) == 3:
            image = image[0]
        if len(mask.shape) == 3:
            mask = mask[0] if mask.shape[0] == 1 else np.argmax(mask, axis=0)
        
        # 归一化图像
        if image.max() <= 1.0:
            image = (image * 255).astype(np.uint8)
        else:
            image = image.astype(np.uint8)
        
        mask = mask.astype(np.int32)
        
        # 1. 边界清晰度分析
        unique_labels = np.unique(mask)
        foreground_labels = unique_labels[unique_labels != 0]
        
        if len(foreground_labels) == 0:
            return 1.0  # 没有前景，认为质量很好
        
        boundary_clarity_scores = []
        
        for label_id in foreground_labels:
            object_mask = (mask == label_id).astype(np.uint8)
            
            # 计算对象边界
            from scipy.ndimage import binary_erosion, binary_dilation
            dilated = binary_dilation(object_mask)
            eroded = binary_erosion(object_mask)
            boundary = dilated.astype(np.float32) - eroded.astype(np.float32)
            
            if np.sum(boundary) > 0:
                # 计算边界处的图像梯度强度
                grad_x = ndimage.sobel(image.astype(np.float64), axis=1)
                grad_y = ndimage.sobel(image.astype(np.float64), axis=0)
                gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
                
                # 边界处的平均梯度强度
                boundary_gradient = np.mean(gradient_magnitude[boundary > 0])
                boundary_clarity_scores.append(boundary_gradient)
        
        # 2. 标签一致性分析
        # 计算相邻像素的标签一致性
        consistency_score = 0.0
        total_pixels = 0
        
        # 检查水平和垂直相邻像素
        for dx, dy in [(0, 1), (1, 0)]:  # 右邻居和下邻居
            shifted_mask = np.roll(mask, shift=-dx, axis=0) if dx else np.roll(mask, shift=-dy, axis=1)
            
            # 排除边界像素
            if dx:
                valid_region = slice(None, -1), slice(None)
                current_region = slice(None, -1), slice(None)
            else:
                valid_region = slice(None), slice(None, -1)
                current_region = slice(None), slice(None, -1)
            
            current_labels = mask[current_region]
            neighbor_labels = shifted_mask[current_region]
            
            # 计算一致性（相同标签的比例）
            consistent_pixels = np.sum(current_labels == neighbor_labels)
            total_region_pixels = current_labels.size
            
            consistency_score += consistent_pixels
            total_pixels += total_region_pixels
        
        label_consistency = consistency_score / total_pixels if total_pixels > 0 else 1.0
        
        # 综合质量分数
        if boundary_clarity_scores:
            # 边界清晰度归一化（值越大越好）
            mean_boundary_clarity = np.mean(boundary_clarity_scores)
            normalized_clarity = min(mean_boundary_clarity / 100.0, 1.0)  # 根据经验值归一化
        else:
            normalized_clarity = 0.5
        
        # 综合质量分数（边界清晰度 + 标签一致性）
        quality_score = 0.6 * normalized_clarity + 0.4 * label_consistency
        
        return float(quality_score)
        
    except Exception as e:
        print(f"Warning: Error computing annotation quality: {e}")
        return 0.5  # 返回中等质量作为默认值




# --- 课程学习调度函数 ---
def get_curriculum_level(current_epoch, total_epochs, schedule_type="linear", initial_ratio=0.2, final_ratio=1.0, warmup_epochs=0):
    """
    根据当前epoch计算课程学习级别
    
    Args:
        current_epoch (int): 当前训练轮数
        total_epochs (int): 总训练轮数
        schedule_type (str): 调度类型 - "linear", "exponential", "sigmoid"
        initial_ratio (float): 初始样本比例
        final_ratio (float): 最终样本比例
        warmup_epochs (int): 预热轮数，在此期间保持初始比例
    
    Returns:
        float: 课程级别，范围 [0, 1]
    """
    try:
        # 预热阶段
        if current_epoch < warmup_epochs:
            return 0.0
        
        # 调整epoch计算，减去预热期
        adjusted_epoch = current_epoch - warmup_epochs
        adjusted_total = total_epochs - warmup_epochs
        
        if adjusted_total <= 0:
            return 1.0
        
        # 计算进度比例
        progress = min(adjusted_epoch / adjusted_total, 1.0)
        
        if schedule_type == "linear":
            curriculum_level = progress
            
        elif schedule_type == "exponential":
            # 指数增长，参数可调
            alpha = 2.0  # 控制增长速度
            curriculum_level = (np.exp(alpha * progress) - 1) / (np.exp(alpha) - 1)
            
        elif schedule_type == "sigmoid":
            # S型曲线，中期快速增长
            # 将progress映射到[-6, 6]区间，然后应用sigmoid
            x = 12 * progress - 6
            curriculum_level = 1 / (1 + np.exp(-x))
            
        else:
            print(f"Warning: 未知的调度类型 {schedule_type}，使用线性调度")
            curriculum_level = progress
        
        return float(curriculum_level)
        
    except Exception as e:
        print(f"Warning: 计算课程级别失败: {e}")
        return min(current_epoch / max(total_epochs, 1), 1.0)

def should_transition_stage(current_metrics, config, current_epoch):
    """
    判断是否应该从阶段1转换到阶段2
    
    Args:
        current_metrics (dict): 当前验证指标
        config (dict): 配置参数
        current_epoch (int): 当前训练轮数
    
    Returns:
        bool: 是否应该转换阶段
    """
    try:
        curriculum_config = config.get("train", {}).get("curriculum_learning", {})
        transition_config = curriculum_config.get("stage_transition", {})
        
        criteria = transition_config.get("criteria", "performance")
        
        if criteria == "performance":
            # 基于性能的转换
            # 更新性能阈值为用户要求的0.45
            threshold = transition_config.get("stage1_performance_threshold", 0.45)
            min_epochs = transition_config.get("stage1_min_epochs", 12)
            max_epochs = transition_config.get("stage1_max_epochs", 37)
            metric_key = "mean_dice"  # 使用Dice分数作为主要指标
            
            # 检查是否达到最大epoch限制（强制转换）
            if current_epoch >= max_epochs:
                return True
                
            # 检查是否满足最小epoch + 性能条件
            if current_epoch >= min_epochs and metric_key in current_metrics:
                current_performance = current_metrics[metric_key]
                return current_performance >= threshold
                
            return False
                
        elif criteria == "epochs":
            # 基于轮数的转换
            min_epochs = transition_config.get("stage1_min_epochs", 50)
            max_epochs = transition_config.get("stage1_max_epochs", 150)
            
            return min_epochs <= current_epoch <= max_epochs
            
        elif criteria == "loss_convergence":
            # 基于损失收敛的转换（需要损失历史）
            if "loss_history" in current_metrics:
                loss_history = current_metrics["loss_history"]
                if len(loss_history) >= 10:
                    # 检查最近10个epoch的损失变化
                    recent_losses = loss_history[-10:]
                    loss_std = np.std(recent_losses)
                    return loss_std < 0.01  # 损失变化很小，认为收敛
        
        # 默认情况：达到最小轮数就转换
        min_epochs = transition_config.get("stage1_min_epochs", 50)
        return current_epoch >= min_epochs
        
    except Exception as e:
        print(f"Warning: 阶段转换判断失败: {e}")
        return current_epoch >= 50  # 默认50轮后转换

def update_curriculum_progress(current_metrics, recent_metrics_history, config):
    """
    基于性能动态调整课程进度
    
    Args:
        current_metrics (dict): 当前验证指标
        recent_metrics_history (list): 最近几轮的指标历史
        config (dict): 配置参数
    
    Returns:
        str: 调整建议 - "accelerate", "decelerate", "maintain"
    """
    try:
        curriculum_config = config.get("train", {}).get("curriculum_learning", {})
        adaptive_config = curriculum_config.get("adaptive_control", {})
        
        if not adaptive_config.get("enabled", True):
            return "maintain"
        
        performance_window = adaptive_config.get("performance_window", 5)
        acceleration_threshold = adaptive_config.get("acceleration_threshold", 0.02)
        deceleration_threshold = adaptive_config.get("deceleration_threshold", -0.01)
        
        if len(recent_metrics_history) < performance_window:
            return "maintain"
        
        # 计算性能趋势
        recent_performances = [
            metrics.get("mean_dice", 0.0) 
            for metrics in recent_metrics_history[-performance_window:]
        ]
        
        if len(recent_performances) >= 2:
            # 计算性能变化趋势
            performance_trend = np.mean(np.diff(recent_performances))
            
            if performance_trend >= acceleration_threshold:
                return "accelerate"  # 性能持续提升，可以加速课程
            elif performance_trend <= deceleration_threshold:
                return "decelerate"  # 性能下降，需要减缓课程
        
        return "maintain"
        
    except Exception as e:
        print(f"Warning: 课程进度调整失败: {e}")
        return "maintain"

def get_adjustment_factor(adjustment_type, config):
    """
    获取课程调整因子
    
    Args:
        adjustment_type (str): 调整类型 - "accelerate", "decelerate", "maintain"
        config (dict): 配置参数
    
    Returns:
        float: 调整因子
    """
    try:
        curriculum_config = config.get("train", {}).get("curriculum_learning", {})
        adaptive_config = curriculum_config.get("adaptive_control", {})
        
        if adjustment_type == "accelerate":
            return adaptive_config.get("max_acceleration_factor", 1.5)
        elif adjustment_type == "decelerate":
            return adaptive_config.get("max_deceleration_factor", 0.5)
        else:
            return 1.0
            
    except Exception as e:
        print(f"Warning: 获取调整因子失败: {e}")
        return 1.0

def log_curriculum_progress(writer, curriculum_level, stage, difficulty_stats, epoch, iter_num):
    """
    记录课程学习进度到tensorboard
    
    Args:
        writer: tensorboard writer对象
        curriculum_level (float): 当前课程级别
        stage (int): 当前训练阶段
        difficulty_stats (dict): 难度统计信息
        epoch (int): 当前epoch
        iter_num (int): 当前迭代数
    """
    try:
        # 记录课程学习基本信息
        writer.add_scalar('curriculum/level', curriculum_level, iter_num)
        writer.add_scalar('curriculum/stage', stage, iter_num)
        
        # 记录难度统计
        if difficulty_stats:
            writer.add_scalar('curriculum/mean_difficulty', difficulty_stats.get('mean_difficulty', 0), iter_num)
            writer.add_scalar('curriculum/difficulty_range', 
                            difficulty_stats.get('max_difficulty', 0) - difficulty_stats.get('min_difficulty', 0), 
                            iter_num)
            writer.add_scalar('curriculum/num_samples', difficulty_stats.get('num_samples', 0), iter_num)
        
        # 每50次迭代记录一次详细信息
        if iter_num % 50 == 0:
            print(f"Epoch {epoch}, Iter {iter_num}: Curriculum Level={curriculum_level:.3f}, Stage={stage}")
            
    except Exception as e:
        print(f"Warning: 课程学习日志记录失败: {e}")

def create_curriculum_report(difficulty_scores, training_history, save_path):
    """
    生成课程学习效果分析报告
    
    Args:
        difficulty_scores (dict): 样本难度分数
        training_history (dict): 训练历史记录
        save_path (str): 报告保存路径
    """
    try:
        import json
        import matplotlib.pyplot as plt
        
        report = {
            "curriculum_learning_analysis": {
                "difficulty_distribution": {
                    "total_samples": len(difficulty_scores),
                    "mean_difficulty": float(np.mean(list(difficulty_scores.values()))),
                    "std_difficulty": float(np.std(list(difficulty_scores.values()))),
                    "min_difficulty": float(np.min(list(difficulty_scores.values()))),
                    "max_difficulty": float(np.max(list(difficulty_scores.values())))
                },
                "training_progression": training_history,
                "recommendations": []
            }
        }
        
        # 添加建议
        difficulty_values = list(difficulty_scores.values())
        if np.std(difficulty_values) < 0.1:
            report["curriculum_learning_analysis"]["recommendations"].append(
                "样本难度分布较为均匀，课程学习效果可能有限"
            )
        
        if np.mean(difficulty_values) > 0.7:
            report["curriculum_learning_analysis"]["recommendations"].append(
                "数据集整体难度较高，建议延长课程学习阶段"
            )
        
        # 保存报告
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        print(f"课程学习分析报告已保存到: {save_path}")
        
    except Exception as e:
        print(f"Warning: 生成课程学习报告失败: {e}")

def validate_curriculum_config(config):
    """
    验证课程学习配置参数的有效性
    
    Args:
        config (dict): 配置参数
    
    Returns:
        tuple: (is_valid, error_messages)
    """
    try:
        errors = []
        
        curriculum_config = config.get("train", {}).get("curriculum_learning", {})
        
        if not curriculum_config.get("enabled", False):
            return True, []  # 如果未启用，不需要验证
        
        # 验证难度分析配置
        difficulty_config = curriculum_config.get("difficulty_analysis", {})
        weights = [
            difficulty_config.get("image_complexity_weight", 0.4),
            difficulty_config.get("segmentation_complexity_weight", 0.4),
            difficulty_config.get("annotation_quality_weight", 0.2)
        ]
        
        if abs(sum(weights) - 1.0) > 0.01:
            errors.append("难度分析权重之和应该等于1.0")
        
        # 验证调度配置
        scheduling_config = curriculum_config.get("scheduling", {})
        initial_ratio = scheduling_config.get("initial_ratio", 0.2)
        final_ratio = scheduling_config.get("final_ratio", 1.0)
        
        if not (0.0 < initial_ratio <= final_ratio <= 1.0):
            errors.append("初始比例和最终比例应该满足: 0 < initial_ratio <= final_ratio <= 1")
        
        # 验证阶段转换配置
        transition_config = curriculum_config.get("stage_transition", {})
        min_epochs = transition_config.get("stage1_min_epochs", 50)
        max_epochs = transition_config.get("stage1_max_epochs", 150)
        
        if min_epochs >= max_epochs:
            errors.append("stage1_min_epochs应该小于stage1_max_epochs")
        
        return len(errors) == 0, errors
        
    except Exception as e:
        return False, [f"配置验证失败: {e}"]

# --- 基于牙齿数量的课程学习难度分析函数 ---


def generate_pseudo_labels_for_difficulty(teacher_model, image, device='cuda'):
    """
    使用教师模型为无标签数据生成伪标签，用于难度分析
    
    Args:
        teacher_model: 教师模型
        image (torch.Tensor): 输入图像，形状为 (1, C, H, W)
        device (str): 计算设备
    
    Returns:
        torch.Tensor: 伪标签，形状为 (H, W)
    """
    try:
        teacher_model.eval()
        with torch.no_grad():
            if len(image.shape) == 3:
                image = image.unsqueeze(0)  # 添加batch维度
            
            image = image.to(device)
            
            # 获取教师模型预测
            if hasattr(teacher_model, 'forward'):
                outputs = teacher_model(image)
                if isinstance(outputs, tuple):
                    seg_outputs, _ = outputs  # 分割输出和边界输出
                else:
                    seg_outputs = outputs
            else:
                raise ValueError("教师模型没有forward方法")
            
            # 转换为伪标签
            pseudo_labels = torch.argmax(torch.softmax(seg_outputs, dim=1), dim=1)
            
            return pseudo_labels[0]  # 移除batch维度，返回 (H, W)
            
    except Exception as e:
        print(f"Warning: 生成伪标签失败: {e}")
        # 返回全零标签作为默认值
        if len(image.shape) == 4:
            return torch.zeros((image.shape[2], image.shape[3]), dtype=torch.long, device=device)
        else:
            return torch.zeros((image.shape[1], image.shape[2]), dtype=torch.long, device=device)

def count_tooth_categories(pseudo_mask, deciduous_classes, permanent_classes, pixel_threshold=200):
    """
    从伪标签中识别和计数乳牙与恒牙，支持基于像素数量的过滤
    
    Args:
        pseudo_mask (torch.Tensor or np.ndarray): 伪标签掩码，形状为 (H, W)
        deciduous_classes (list): 乳牙类别ID列表
        permanent_classes (list): 恒牙类别ID列表
        pixel_threshold (int): 像素数量阈值，低于此值的类别不计入统计
    
    Returns:
        dict: 包含牙齿计数的字典
            {
                'deciduous_count': int,
                'permanent_count': int, 
                'total_count': int,
                'unique_classes': list,
                'class_pixel_counts': dict  # 各类别的像素数量
            }
    """
    try:
        # 转换为numpy数组便于处理
        if isinstance(pseudo_mask, torch.Tensor):
            mask_np = pseudo_mask.cpu().numpy()
        else:
            mask_np = pseudo_mask
        
        # 获取所有唯一的类别（排除背景类0）
        unique_classes = np.unique(mask_np)
        unique_classes = unique_classes[unique_classes != 0].tolist()
        
        # 统计每个类别的像素数量
        class_pixel_counts = {}
        valid_classes = []
        
        for class_id in unique_classes:
            pixel_count = np.sum(mask_np == class_id)
            class_pixel_counts[class_id] = pixel_count
            
            # 只有当像素数量大于阈值时，才将该类别视为有效
            if pixel_count >= pixel_threshold:
                valid_classes.append(class_id)
        
        # 计算乳牙数量
        deciduous_count = 0
        for class_id in valid_classes:
            if class_id in deciduous_classes:
                deciduous_count += 1
        
        # 计算恒牙数量
        permanent_count = 0
        for class_id in valid_classes:
            if class_id in permanent_classes:
                permanent_count += 1
        
        total_count = deciduous_count + permanent_count
        
        return {
            'deciduous_count': deciduous_count,
            'permanent_count': permanent_count,
            'total_count': total_count,
            'unique_classes': valid_classes,  # 只包含像素数量大于阈值的类别
            'class_pixel_counts': class_pixel_counts
        }
        
    except Exception as e:
        print(f"Warning: 牙齿类别计数失败: {e}")
        return {
            'deciduous_count': 0,
            'permanent_count': 0,
            'total_count': 0,
            'unique_classes': [],
            'class_pixel_counts': {}
        }

def compute_tooth_difficulty(tooth_counts, standard_adult_range=(28, 32), class_performance=None):
    """
    基于牙齿数量和类别级性能计算难度分数
    使用用户定义的公式: score = min(1.0 - (present_teeth / num_total_teeth) + 0.1 * extra_teeth, 1.0)
    
    Args:
        tooth_counts (dict): 牙齿计数字典
        standard_adult_range (tuple): 标准成人恒牙数量范围
        class_performance (dict, optional): 各类别的性能指标，格式为 {class_id: performance_score}
    
    Returns:
        float: 难度分数，范围 [0, 1]
    """
    try:
        total_count = tooth_counts['total_count']  # 当前牙齿数量
        min_adult_teeth, max_adult_teeth = standard_adult_range
        num_total_teeth = (min_adult_teeth + max_adult_teeth) / 2  # 标准总牙齿数取平均值
        
        # 计算额外牙齿数（如果超过标准范围）
        extra_teeth = max(0, total_count - max_adult_teeth)
        
        # 根据用户公式计算基础难度分数
        if num_total_teeth > 0:
            difficulty_score = 1.0 - (total_count / num_total_teeth) + 0.1 * extra_teeth
            # 确保分数在0到1之间
            difficulty_score = min(max(difficulty_score, 0.0), 1.0)
        else:
            difficulty_score = 0.5  # 默认中等难度
        
        # 如果提供了类别性能指标，根据表现不佳的类别调整难度分数
        if class_performance and 'unique_classes' in tooth_counts:
            # 获取样本中包含的所有类别
            sample_classes = tooth_counts['unique_classes']
            
            # 找出表现不佳的类别（性能分数低于阈值）
            poor_performance_classes = [
                cls for cls in sample_classes 
                if cls in class_performance and class_performance[cls] < 0.5
            ]
            
            # 如果样本包含表现不佳的类别，增加其难度分数（以便在课程学习中被优先选择）
            if poor_performance_classes:
                # 根据表现不佳的类别数量调整难度分数
                # 每个表现不佳的类别增加5%的难度
                adjustment = len(poor_performance_classes) * 0.05
                difficulty_score = min(difficulty_score + adjustment, 1.0)
        
        return difficulty_score
        
    except Exception as e:
        print(f"Warning: 计算牙齿难度失败: {e}")
        return 0.5

def classify_case_type(tooth_counts, standard_adult_range=(28, 32)):
    """
    根据牙齿数量分类病例类型
    
    Args:
        tooth_counts (dict): 牙齿计数字典
        standard_adult_range (tuple): 标准成人恒牙数量范围
    
    Returns:
        str: 病例类型
            - "adult_standard": 标准成人牙列
            - "adult_minor_missing": 成人轻微缺牙
            - "adult_major_missing": 成人严重缺牙
            - "pediatric_deciduous": 儿童乳牙列
            - "pediatric_mixed": 儿童混合牙列
            - "geriatric_missing": 老年人缺牙
            - "abnormal_excess": 异常多生牙
            - "edentulous": 无牙
    """
    try:
        deciduous_count = tooth_counts['deciduous_count']
        permanent_count = tooth_counts['permanent_count']
        total_count = tooth_counts['total_count']
        
        min_adult_teeth, max_adult_teeth = standard_adult_range
        
        # 无牙情况
        if total_count == 0:
            return "edentulous"
        
        # 标准成人牙列
        if (min_adult_teeth <= permanent_count <= max_adult_teeth and 
            deciduous_count == 0):
            return "adult_standard"
        
        # 儿童牙列
        if deciduous_count > 0:
            if permanent_count == 0:
                return "pediatric_deciduous"  # 纯乳牙列
            else:
                return "pediatric_mixed"  # 混合牙列
        
        # 成人缺牙
        if deciduous_count == 0 and permanent_count < min_adult_teeth:
            missing_teeth = min_adult_teeth - permanent_count
            if missing_teeth <= 4:
                return "adult_minor_missing"  # 轻微缺牙
            else:
                return "geriatric_missing"  # 严重缺牙（通常见于老年人）
        
        # 恒牙过多
        if permanent_count > max_adult_teeth:
            return "abnormal_excess"
        
        # 其他情况
        return "mixed"
        
    except Exception as e:
        print(f"Warning: 病例类型分类失败: {e}")
        return "unknown"

def composite_tooth_difficulty_score(teacher_model, image, config, device='cuda', class_performance=None):
    """
    使用教师模型计算基于牙齿数量的综合难度分数
    
    Args:
        teacher_model: 教师模型
        image (torch.Tensor): 输入图像
        config (dict): 配置参数
        device (str): 计算设备
        class_performance (dict, optional): 各类别的性能指标，格式为 {class_id: performance_score}
    
    Returns:
        dict: 包含难度分析结果的字典
            {
                'difficulty_score': float,
                'case_type': str,
                'tooth_counts': dict,
                'pseudo_labels': torch.Tensor
            }
    """
    try:
        # 获取配置参数
        curriculum_config = config.get("train", {}).get("curriculum_learning", {})
        tooth_config = curriculum_config.get("tooth_difficulty_analysis", {})
        
        standard_range = tuple(tooth_config.get("standard_adult_teeth_range", [28, 32]))
        deciduous_classes = tooth_config.get("deciduous_teeth_classes", [])
        permanent_classes = tooth_config.get("permanent_teeth_classes", [])
        
        # 获取像素阈值配置
        pixel_threshold = tooth_config.get("pixel_threshold", 100)
        
        # 生成伪标签
        pseudo_labels = generate_pseudo_labels_for_difficulty(teacher_model, image, device)
        
        # 计算牙齿数量，应用像素阈值过滤
        tooth_counts = count_tooth_categories(pseudo_labels, deciduous_classes, permanent_classes, pixel_threshold)
        
        # 计算难度分数，考虑类别性能
        difficulty_score = compute_tooth_difficulty(tooth_counts, standard_range, class_performance)
        
        # 分类病例类型
        case_type = classify_case_type(tooth_counts, standard_range)
        
        return {
            'difficulty_score': difficulty_score,
            'case_type': case_type,
            'tooth_counts': tooth_counts,
            'pseudo_labels': pseudo_labels
        }
        
    except Exception as e:
        print(f"Warning: 综合牙齿难度分析失败: {e}")
        return {
            'difficulty_score': 0.5,
            'case_type': 'unknown',
            'tooth_counts': {'deciduous_count': 0, 'permanent_count': 0, 'total_count': 0, 'unique_classes': [], 'class_pixel_counts': {}},
            'pseudo_labels': None
        }

def analyze_unlabeled_dataset_difficulty(teacher_model, unlabeled_dataset, config, device='cuda', save_path=None, class_performance=None):
    """
    分析无标签数据集的牙齿难度分布，用于课程学习
    
    Args:
        teacher_model: 教师模型
        unlabeled_dataset: 无标签数据集
        config (dict): 配置参数
        device (str): 计算设备
        save_path (str, optional): 保存难度分析结果的路径
        class_performance (dict, optional): 各类别的性能指标，格式为 {class_id: performance_score}
    
    Returns:
        dict: 包含每个样本难度分数的字典 {sample_idx: difficulty_info}
    """
    try:
        print("开始分析无标签数据集的牙齿难度...")
        difficulty_results = {}
        
        # 获取无标签数据
        if hasattr(unlabeled_dataset, 'unlabeled_paths'):
            unlabeled_paths = unlabeled_dataset.unlabeled_paths
            print(f"分析 {len(unlabeled_paths)} 个无标签样本的牙齿难度")
            
            teacher_model.eval()
            
            for idx, img_path in enumerate(unlabeled_paths):
                try:
                    # 加载图像
                    if isinstance(img_path, str):
                        image = np.load(img_path)
                    else:
                        image = img_path
                    
                    # 转换为tensor
                    if isinstance(image, np.ndarray):
                        image = torch.from_numpy(image).float()
                    
                    # 确保图像格式正确 (1, C, H, W)
                    if len(image.shape) == 2:
                        image = image.unsqueeze(0).unsqueeze(0)  # (H, W) -> (1, 1, H, W)
                    elif len(image.shape) == 3:
                        image = image.unsqueeze(0)  # (C, H, W) -> (1, C, H, W)
                    
                    # 计算牙齿难度，考虑类别性能
                    difficulty_info = composite_tooth_difficulty_score(teacher_model, image, config, device, class_performance)
                    difficulty_results[idx] = difficulty_info
                    
                    if (idx + 1) % 10 == 0:
                        print(f"已处理 {idx + 1}/{len(unlabeled_paths)} 个无标签样本")
                        
                except Exception as e:
                    print(f"Warning: 处理无标签样本 {idx} 时出错: {e}")
                    difficulty_results[idx] = {
                        'difficulty_score': 0.5,
                        'case_type': 'unknown',
                        'tooth_counts': {'deciduous_count': 0, 'permanent_count': 0, 'total_count': 0, 'unique_classes': [], 'class_pixel_counts': {}},
                        'pseudo_labels': None
                    }
        
        # 保存难度分析结果
        if save_path and difficulty_results:
            import json
            # 转换为可序列化的格式
            serializable_results = {}
            for idx, info in difficulty_results.items():
                serializable_results[str(idx)] = {
                    'difficulty_score': float(info['difficulty_score']),
                    'case_type': info['case_type'],
                    'tooth_counts': info['tooth_counts']
                    # 不保存pseudo_labels，因为太大
                }
            
            with open(save_path, 'w') as f:
                json.dump(serializable_results, f, indent=2)
            print(f"无标签数据难度分析结果已保存到: {save_path}")
        
        # 打印统计信息
        if difficulty_results:
            scores = [info['difficulty_score'] for info in difficulty_results.values()]
            case_types = [info['case_type'] for info in difficulty_results.values()]
            
            print(f"无标签数据牙齿难度分析完成:")
            print(f"  平均难度: {np.mean(scores):.3f}")
            print(f"  难度范围: [{np.min(scores):.3f}, {np.max(scores):.3f}]")
            print(f"  标准差: {np.std(scores):.3f}")
            
            # 统计病例类型分布
            from collections import Counter
            case_type_counts = Counter(case_types)
            print(f"  病例类型分布:")
            for case_type, count in case_type_counts.items():
                print(f"    {case_type}: {count} ({count/len(case_types)*100:.1f}%)")
        
        return difficulty_results
        
    except Exception as e:
        print(f"Error: 无标签数据集牙齿难度分析失败: {e}")
        return {}

def get_curriculum_unlabeled_samples(difficulty_results, epoch, max_epochs, curriculum_level=None, stage=1, class_performance=None, pixel_threshold=50):
    """
    根据课程级别和 epoch/max_epoch 动态获取当前应该使用的无标签样本索引
    使用用户定义的样本筛选策略: Sample = {i | score_i < epoch/max_epoch}
    
    Args:
        difficulty_results (dict): 难度分析结果
        epoch (int): 当前epoch
        max_epochs (int): 最大epoch数
        curriculum_level (float, optional): 传统课程级别（用于兼容旧代码）
        stage (int, optional): 当前训练阶段，默认值为1
        class_performance (dict, optional): 各类别的性能指标，格式为 {class_id: performance_score}
        pixel_threshold (int): 用于过滤伪标签像素数量的阈值，低于此值的类别不计入计算
    
    Returns:
        list: 当前应该使用的样本索引列表
    """
    try:
        if not difficulty_results:
            return []
        
        # 计算当前筛选阈值
        current_threshold = epoch / max_epochs
        
        # 根据难度分数筛选样本
        current_samples = []
        
        # Stage2: 对分割效果不好的类别进行额外训练
        if stage == 2 and class_performance is not None:
            # 确定分割效果不好的类别 (性能 < 0.5)
            poor_performance_classes = {cls for cls, perf in class_performance.items() 
                                       if perf is not None and perf < 0.5 and cls > 0}  # 排除背景类别和None值
            
            # 对不同样本应用不同的阈值
            for idx, info in difficulty_results.items():
                tooth_counts = info.get('tooth_counts', {})
                unique_classes = tooth_counts.get('unique_classes', [])
                class_pixel_counts = tooth_counts.get('class_pixel_counts', {})
                
                # 考虑像素数量阈值过滤后的有效类别
                valid_classes = set()
                for cls in unique_classes:
                    # 只考虑像素数量超过阈值的类别
                    if class_pixel_counts.get(cls, 0) >= pixel_threshold:
                        valid_classes.add(cls)
                
                # 检查样本中是否包含分割效果不好的有效类别
                has_poor_class = not poor_performance_classes.isdisjoint(valid_classes)
                
                # 对于包含分割效果不好类别的样本，降低阈值（更容易被选中）
                if has_poor_class:
                    # 降低30%的阈值，使这些样本更容易被选中进行训练
                    adjusted_threshold = current_threshold * 1.3
                    if info['difficulty_score'] < adjusted_threshold:
                        current_samples.append(idx)
                else:
                    # 普通样本使用正常阈值
                    if info['difficulty_score'] < current_threshold:
                        current_samples.append(idx)
        else:
            # Stage1或没有类别性能指标时，使用原始逻辑
            for idx, info in difficulty_results.items():
                # 应用像素阈值过滤（即使在Stage1也可以过滤低像素类别）
                tooth_counts = info.get('tooth_counts', {})
                class_pixel_counts = tooth_counts.get('class_pixel_counts', {})
                
                # 检查是否有至少一个类别的像素数量超过阈值
                has_valid_class = False
                for count in class_pixel_counts.values():
                    if count >= pixel_threshold:
                        has_valid_class = True
                        break
                
                # 只有包含有效类别的样本才被考虑，或者如果没有类别信息则使用原始逻辑
                if (has_valid_class or not class_pixel_counts) and info['difficulty_score'] < current_threshold:
                    current_samples.append(idx)
        
        # 确保至少包含一个样本
        if not current_samples and difficulty_results:
            # 找到难度最低的样本
            min_difficulty_idx = min(difficulty_results.items(), 
                                   key=lambda x: x[1]['difficulty_score'])[0]
            current_samples = [min_difficulty_idx]
        
        return current_samples
        
    except Exception as e:
        print(f"Warning: 获取课程无标签样本失败: {e}")
        return list(range(len(difficulty_results))) if difficulty_results else []

def log_tooth_curriculum_progress(writer, curriculum_level, stage, difficulty_results, current_samples, epoch, iter_num):
    """
    记录基于牙齿的课程学习进度到tensorboard
    
    Args:
        writer: tensorboard writer对象
        curriculum_level (float): 当前课程级别
        stage (int): 当前训练阶段
        difficulty_results (dict): 难度分析结果
        current_samples (list): 当前使用的样本索引
        epoch (int): 当前epoch
        iter_num (int): 当前迭代数
    """
    try:
        # 记录基本课程信息
        writer.add_scalar('tooth_curriculum/level', curriculum_level, iter_num)
        writer.add_scalar('tooth_curriculum/stage', stage, iter_num)
        writer.add_scalar('tooth_curriculum/num_samples', len(current_samples), iter_num)
        
        if difficulty_results and current_samples:
            # 计算当前样本的难度统计
            current_difficulties = [difficulty_results[idx]['difficulty_score'] 
                                  for idx in current_samples if idx in difficulty_results]
            
            if current_difficulties:
                writer.add_scalar('tooth_curriculum/mean_difficulty', np.mean(current_difficulties), iter_num)
                writer.add_scalar('tooth_curriculum/max_difficulty', np.max(current_difficulties), iter_num)
                writer.add_scalar('tooth_curriculum/min_difficulty', np.min(current_difficulties), iter_num)
            
            # 统计病例类型分布
            current_case_types = [difficulty_results[idx]['case_type'] 
                                for idx in current_samples if idx in difficulty_results]
            
            if current_case_types:
                from collections import Counter
                case_type_counts = Counter(current_case_types)
                
                # 记录各种病例类型的数量
                for case_type, count in case_type_counts.items():
                    writer.add_scalar(f'tooth_curriculum/case_type_{case_type}', count, iter_num)
        
        # 每50次迭代记录一次详细信息
        if iter_num % 50 == 0:
            print(f"Epoch {epoch}, Iter {iter_num}: Tooth Curriculum Level={curriculum_level:.3f}, "
                  f"Stage={stage}, Samples={len(current_samples)}")
            
    except Exception as e:
        print(f"Warning: 牙齿课程学习日志记录失败: {e}")