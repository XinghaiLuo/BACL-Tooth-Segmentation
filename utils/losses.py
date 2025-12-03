import torch
from torch.nn import functional as F
import numpy as np
import torch.nn as nn
from scipy import ndimage

class DiceLoss(nn.Module):
    def __init__(self, num_classes):
        super(DiceLoss, self).__init__()
        self.n_classes = num_classes

    def _one_hot_encoder(self, input_tensor):
        # 确保输入是长整型
        input_tensor = input_tensor.long()
        # 使用F.one_hot进行one-hot编码
        one_hot = F.one_hot(input_tensor, num_classes=self.n_classes)
        # 调整维度顺序：[B, H, W, C] -> [B, C, H, W]
        # print("onehot shape:", one_hot.shape)
        one_hot = one_hot.permute(0, 3, 1, 2).float()
        return one_hot

    def _dice_loss(self, score, target):
        target = target.float()
        smooth = 1e-5
        intersect = torch.sum(score * target)
        y_sum = torch.sum(target * target)
        z_sum = torch.sum(score * score)
        loss = (2 * intersect + smooth) / (z_sum + y_sum + smooth)
        loss = 1 - loss
        return loss

    def forward(self, inputs, target, weight=None, softmax=False):
        if softmax:
            inputs = torch.softmax(inputs, dim=1)
        target = self._one_hot_encoder(target)
        if weight is None:
            weight = [1.0] * self.n_classes
        # 保证weight为tensor且shape正确
        if not isinstance(weight, torch.Tensor):
            weight = torch.tensor(weight, device=inputs.device, dtype=inputs.dtype)
        assert weight.numel() == self.n_classes, f"weight length {weight.numel()} != num_classes {self.n_classes}"
        assert inputs.size(1) == self.n_classes, f"inputs channel {inputs.size(1)} != num_classes {self.n_classes}"
        assert target.size(1) == self.n_classes, f"target channel {target.size(1)} != num_classes {self.n_classes}"
        class_wise_dice = []
        loss = 0.0
        for i in range(0, self.n_classes):
            dice = self._dice_loss(inputs[:, i], target[:, i])
            class_wise_dice.append(1.0 - dice.item())
            loss += dice * weight[i]
        return loss / self.n_classes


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

def softmax_mse_loss(input_logits, target_logits, reduction='mean'):
    """
    Takes softmax on both sides and returns MSE loss.
    
    Args:
        input_logits (torch.Tensor): (B, C, H, W) 学生模型的输出。
        target_logits (torch.Tensor): (B, C, H, W) 教师模型的输出。
        reduction (str): 'none', 'mean', or 'sum'。
                       'none' 返回每个样本的损失；'mean' 返回平均损失；'sum' 返回总损失。
    
    Returns:
        torch.Tensor: 标量（reduction='mean'/'sum'）或形状为 (B,) 的向量（reduction='none'）。
    """
    assert input_logits.size() == target_logits.size()
    input_softmax = F.softmax(input_logits, dim=1)
    target_softmax = F.softmax(target_logits, dim=1)
    num_classes = input_logits.size()[1]
    
    # 计算MSE损失
    mse_loss = F.mse_loss(input_softmax, target_softmax, reduction=reduction)
    
    # 如果reduction='none'，mse_loss的形状是(B, C, H, W)，我们需要在C, H, W维度上求平均，得到每个样本的标量损失
    if reduction == 'none':
        mse_loss = mse_loss.view(mse_loss.size(0), -1).mean(dim=1)  # (B,)
    
    # 除以类别数进行归一化
    if reduction != 'none':
        return mse_loss / num_classes
    else:
        return mse_loss / num_classes  # (B,)


def softmax_kl_loss(input_logits, target_logits):
    """Takes softmax on both sides and returns KL divergence
    Note:
    - Returns the sum over all examples. Divide by the batch size afterwards
      if you want the mean.
    - Sends gradients to both sides.
    """
    assert input_logits.size() == target_logits.size()
    input_log_softmax = F.log_softmax(input_logits, dim=1)
    target_softmax = F.softmax(target_logits, dim=1)
    return F.kl_div(input_log_softmax, target_softmax, size_average=True)