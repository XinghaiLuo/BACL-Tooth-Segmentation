import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.uniform import Uniform

class ConvBlock(nn.Module):
    """两个卷积层，包含批归一化、LeakyReLU和可选的高斯平滑"""
    def __init__(self, in_channel, out_channel, dropout_p, apply_smoothing=False):
        # --- 移除 smoothing_channels 参数 ---
        super(ConvBlock, self).__init__()
        self.apply_smoothing = apply_smoothing
        
        # 标准的卷积序列
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channel, out_channel, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channel),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Dropout(dropout_p)
        )
        
        # 只有在 apply_smoothing 为 True 时才创建平滑层
        if self.apply_smoothing:
            # --- 关键修正：使用 out_channel 作为平滑层的通道数 ---
            self.smooth1 = GaussianSmoothing(channels=out_channel, kernel_size=15, sigma_init=8.0, sigma_min=0.5)
        
        # 第二个卷积层
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_channel, out_channel, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channel),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Dropout(dropout_p)
        )
        
        # 第二个平滑层（如果需要）
        if self.apply_smoothing:
            self.smooth2 = GaussianSmoothing(channels=out_channel, kernel_size=15, sigma_init=8.0, sigma_min=0.5)

    def forward(self, x):
        # 第一个卷积
        x = self.conv1(x)
        # 第一个平滑（如果启用）
        if self.apply_smoothing:
            x = self.smooth1(x)
        
        # 第二个卷积
        x = self.conv2(x)
        # 第二个平滑（如果启用）
        if self.apply_smoothing:
            x = self.smooth2(x)
            
        return x

class DownBlock(nn.Module):
    """下采样块"""
    def __init__(self, in_channel, out_channel, dropout_p, apply_smoothing=False):
        super(DownBlock, self).__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            # --- 移除 smoothing_channels 参数 ---
            ConvBlock(in_channel, out_channel, dropout_p, 
                     apply_smoothing=apply_smoothing)
        )

    def forward(self, x):
        return self.maxpool_conv(x)

class UpBlock(nn.Module):
    """upsampling block with 2 convolution layers and upsampling
    Args:
        in_channels1: number of input channels
        in_channels2: number of input channels
        out_channels: number of output channels
        dropout_p: dropout probability
        bilinear: whether to use bilinear interpolation
    """

    def __init__(self, in_channels1, in_channels2, out_channels, dropout_p,
                 bilinear=True):
        super(UpBlock, self).__init__()
        self.bilinear = bilinear
        if bilinear:
            self.conv1x1 = nn.Conv2d(in_channels1, in_channels2, kernel_size=1)
            self.up = nn.Upsample(
                # scale_factor=2, mode='bilinear', align_corners=True)
                scale_factor=2, mode='nearest')
        else:
            self.up = nn.ConvTranspose2d(
                in_channels1, in_channels2, kernel_size=2, stride=2)
        self.conv = ConvBlock(in_channels2 * 2, out_channels, dropout_p)

    def center_crop(self, tensor, target_tensor):
        _, _, h, w = target_tensor.size()
        th, tw = tensor.size(2), tensor.size(3)
        # 如果tensor比target小，pad
        pad_h = max(0, h - th)
        pad_w = max(0, w - tw)
        if pad_h > 0 or pad_w > 0:
            tensor = F.pad(tensor, [pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2])
            th, tw = tensor.size(2), tensor.size(3)
        # 如果tensor比target大，crop
        x1 = (th - h) // 2
        y1 = (tw - w) // 2
        return tensor[:, :, x1:x1 + h, y1:y1 + w]

    def forward(self, x1, x2):
        if self.bilinear:
            x1 = self.conv1x1(x1)
        x1 = self.up(x1)
        if x1.size()[2:] != x2.size()[2:]:
            x1 = self.center_crop(x1, x2)
        # print(f"[DEBUG] UpBlock cat前 x1 shape: {x1.shape}, x2 shape: {x2.shape}")
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)

class Encoder(nn.Module):
    """带课程学习的UNet编码器"""
    def __init__(self, params, use_curriculum=False):
        super(Encoder, self).__init__()
        self.params = params
        self.in_chns = self.params['in_chns']
        self.ft_chns = self.params['feature_chns']
        self.n_class = self.params['class_num']
        self.bilinear = self.params['bilinear']
        self.dropout = self.params['dropout']
        self.use_curriculum = use_curriculum  # 是否使用课程学习
        
        assert (len(self.ft_chns) == 4)
        
        # --- 修改开始 ---
        # 创建 ConvBlock，并根据 use_curriculum 决定是否应用平滑
        # 注意：这里不再有 smoothing_channels 参数
        self.in_conv = ConvBlock(
            self.in_chns, 
            self.ft_chns[0], 
            self.dropout[0],
            apply_smoothing=self.use_curriculum  # 只传递 use_curriculum 标志
        )
        # 同样，其他 DownBlock 的创建也简化了
        self.down1 = DownBlock(
            self.ft_chns[0], 
            self.ft_chns[1], 
            self.dropout[1],
            apply_smoothing=self.use_curriculum
        )
        self.down2 = DownBlock(
            self.ft_chns[1], 
            self.ft_chns[2], 
            self.dropout[2],
            apply_smoothing=self.use_curriculum
        )
        self.down3 = DownBlock(
            self.ft_chns[2], 
            self.ft_chns[3], 
            self.dropout[3],
            apply_smoothing=self.use_curriculum
        )
        # --- 修改结束 ---

    def forward(self, x):
        x0 = self.in_conv(x)
        x1 = self.down1(x0)  
        x2 = self.down2(x1)
        x3 = self.down3(x2)
        return [x0, x1, x2, x3]

    def update_curriculum(self, current_epoch, total_epochs):
        for module in self.modules():
            if isinstance(module, GaussianSmoothing):
                module.update_alpha(current_epoch, total_epochs)

class Decoder(nn.Module):
    """Decoder for UNet
    Args:
        params: dictionary containing the following keys:
            in_chns: number of input channels
            feature_chns: list of number of features in each layer
            class_num: number of output classes
            bilinear: whether to use bilinear interpolation
    """
    def __init__(self, params):
        super(Decoder, self).__init__()
        self.params = params
        self.in_chns = self.params['in_chns']
        self.ft_chns = self.params['feature_chns']
        self.n_class = self.params['class_num']
        self.bilinear = self.params['bilinear']
        assert (len(self.ft_chns) == 4)

        self.up1 = UpBlock(
            self.ft_chns[3], self.ft_chns[2], self.ft_chns[2], dropout_p=0.0)
        self.up2 = UpBlock(
            self.ft_chns[2], self.ft_chns[1], self.ft_chns[1], dropout_p=0.0)
        self.up3 = UpBlock(
            self.ft_chns[1], self.ft_chns[0], self.ft_chns[0], dropout_p=0.0)

        self.out_conv = nn.Conv2d(self.ft_chns[0], self.n_class,
                                  kernel_size=3, padding=1)

    def forward(self, feature):
        x0 = feature[0]
        x1 = feature[1]
        x2 = feature[2]
        x3 = feature[3]

        x = self.up1(x3, x2)
        x = self.up2(x, x1)
        x = self.up3(x, x0)
        output = self.out_conv(x)
        return output

class UNet(nn.Module):

    def __init__(self, in_chns, class_num, bilinear=True, use_curriculum=False):
        super(UNet, self).__init__()
        params = {'in_chns': in_chns,
                  'feature_chns': [16, 32, 64, 128],  # 3层下采样
                  'dropout': [0.05, 0.1, 0.2, 0.3],
                  'class_num': class_num,
                  'bilinear': False,
                  'acti_func': 'relu'}
        self.encoder = Encoder(params, use_curriculum=use_curriculum)
        self.decoder = Decoder(params)
        self.use_curriculum = use_curriculum

    def forward(self, x):
        feature = self.encoder(x)
        output = self.decoder(feature)
        return output

    def update_curriculum(self, current_epoch, total_epochs):
        if self.use_curriculum:
            self.encoder.update_curriculum(current_epoch, total_epochs)


class UNetWithBoundary(nn.Module):
    def __init__(self, in_chns, class_num, bilinear=True, use_curriculum=False):
        super(UNetWithBoundary, self).__init__()
        params = {'in_chns': in_chns,
                  'feature_chns': [16, 32, 64, 128],
                  'dropout': [0.05, 0.1, 0.2, 0.3],
                  'class_num': class_num,
                  'bilinear': False,
                  'acti_func': 'relu'}
        self.encoder = Encoder(params, use_curriculum=use_curriculum)
        self.use_curriculum = use_curriculum

        # Custom Decoder without the final conv layer
        decoder_params = params.copy()
        decoder_params['bilinear'] = False # Ensure decoder uses the right setting
        self.decoder = DecoderForBoundary(decoder_params)

        self.seg_out_conv = nn.Conv2d(params['feature_chns'][0], class_num,
                                      kernel_size=3, padding=1)
        self.boundary_out_conv = nn.Conv2d(params['feature_chns'][0], 1,
                                           kernel_size=3, padding=1)

    def forward(self, x):
        feature = self.encoder(x)
        decoder_output = self.decoder(feature)
        seg_output = self.seg_out_conv(decoder_output)
        boundary_output = self.boundary_out_conv(decoder_output)
        return seg_output, boundary_output

    def update_curriculum(self, current_epoch, total_epochs):
        """如果使用了课程学习，则更新编码器中的平滑层。
        
        Args:
            current_epoch (int): 当前训练轮数
            total_epochs (int): 总训练轮数
        """
        if self.use_curriculum:
            self.encoder.update_curriculum(current_epoch, total_epochs)
            # 可以添加额外的课程学习逻辑，比如记录当前的平滑强度
            if hasattr(self.encoder, 'in_conv') and hasattr(self.encoder.in_conv, 'smooth1'):
                current_alpha = self.encoder.in_conv.smooth1.alpha.item()
                # 这个alpha值可以用于监控课程学习的进度

class DecoderForBoundary(nn.Module):
    def __init__(self, params):
        super(DecoderForBoundary, self).__init__()
        self.params = params
        self.ft_chns = self.params['feature_chns']
        self.bilinear = self.params['bilinear']
        
        self.up1 = UpBlock(self.ft_chns[3], self.ft_chns[2], self.ft_chns[2], dropout_p=0.0)
        self.up2 = UpBlock(self.ft_chns[2], self.ft_chns[1], self.ft_chns[1], dropout_p=0.0)
        self.up3 = UpBlock(self.ft_chns[1], self.ft_chns[0], self.ft_chns[0], dropout_p=0.0)

    def forward(self, feature):
        x0, x1, x2, x3 = feature
        x = self.up1(x3, x2)
        x = self.up2(x, x1)
        x = self.up3(x, x0)
        return x


class UNetWithDinoV2(nn.Module):
    def __init__(self, in_chns, num_classes, bilinear=True):
        super().__init__()
        # 加载DINOv2主干
        self.encoder = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')
        self.encoder.eval()
        for p in self.encoder.parameters():
            p.requires_grad = True

        # last_block = self.encoder.blocks[-1]  # 获取最后一个 Block
        # for param in last_block.parameters():
        #     param.requires_grad = True

        # last_block_2 = self.encoder.blocks[-2]  # 获取最后一个 Block
        # for param in last_block_2.parameters():
        #     param.requires_grad = True

        # for i in range(-4,0):
        #     block = self.encoder.blocks[i]
        #     for param in block.parameters():
        #         param.requires_grad = True


        self.num_classes = num_classes
        self.dino_feat_hw = 14  # ViT-B/14 patch数
        self.dino_feat_dim = 768

        self.decoder = DecoderForDinoV2(
            in_channels=self.dino_feat_dim,
            out_channels=num_classes
        )

    def forward(self, x):
        B, _, H, W = x.shape
        orig_size = (H, W)
        import torch.nn.functional as F
        # 直接双线性插值到448x448
        x_resized = F.interpolate(x, size=(448, 448), mode='nearest')#, align_corners=False)

       
        if x_resized.shape[1] == 1:
            x_resized = x_resized.repeat(1, 3, 1, 1)
            
        # with torch.no_grad():
        feat = self.encoder.get_intermediate_layers(x_resized, n=1)[0]  # [B, patch_num, 768]
        B, patch_num, C = feat.shape
        hw = int(patch_num ** 0.5)
        assert hw * hw == patch_num, f"patch_num={patch_num} 不是平方数，不能reshape成正方形"
        feat = feat.transpose(1, 2).contiguous().view(B, C, hw, hw)
        # decoder输出到448x448
        output = self.decoder(feat, target_size=(448, 448))
        # 最终resize到[360, 700]，方便对比
        output = F.interpolate(output, size=(360, 700), mode='nearest')#, align_corners=False)
        return output

class DecoderForDinoV2(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DecoderForDinoV2, self).__init__()
        self.up1 = nn.Sequential(
            nn.ConvTranspose2d(in_channels, in_channels, kernel_size=2, stride=2),  # 16→32
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )
        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2),  # 32→64
            nn.BatchNorm2d(in_channels // 2),
            nn.ReLU(inplace=True)
        )
        self.up3 = nn.Sequential(
            nn.ConvTranspose2d(in_channels // 2, in_channels // 4, kernel_size=2, stride=2),  # 64→128
            nn.BatchNorm2d(in_channels // 4),
            nn.ReLU(inplace=True)
        )
        self.up4 = nn.Sequential(
            nn.ConvTranspose2d(in_channels // 4, in_channels // 8, kernel_size=2, stride=2),  # 128→256
            nn.BatchNorm2d(in_channels // 8),
            nn.ReLU(inplace=True)
        )
        self.final_conv = nn.Conv2d(in_channels // 8, out_channels, kernel_size=1)

    def forward(self, x, target_size=None):
        x = self.up1(x)
        x = self.up2(x)
        x = self.up3(x)
        x = self.up4(x)
        if target_size is not None:
            import torch.nn.functional as F
            x = F.interpolate(x, size=target_size, mode='nearest')#, align_corners=False)
        x = self.final_conv(x)
        return x

class GaussianSmoothing(nn.Module):
    """
    高斯平滑层，用于实现 Curriculum by Smoothing。
    该层可以动态调整其平滑强度（通过方差）。
    """
    def __init__(self, channels, kernel_size=15, sigma_init=8.0, sigma_min=0.5):
        """
        初始化高斯平滑层。

        Args:
            channels (int): 输入特征图的通道数。
            kernel_size (int): 高斯核的大小。必须是奇数。
            sigma_init (float): 训练开始时高斯核的标准差（sigma）。
            sigma_min (float): 训练结束时高斯核的最小标准差。
        """
        super(GaussianSmoothing, self).__init__()
        self.channels = channels
        self.kernel_size = kernel_size
        self.sigma_init = sigma_init
        self.sigma_min = sigma_min

        # 注册一个不可学习的参数来控制当前的平滑强度
        # alpha 从 1.0 (最大平滑) 线性衰减到 0.0 (无平滑)
        self.register_buffer('alpha', torch.tensor(1.0))

        # 创建一个基础高斯核模板 (在初始化时计算一次，存储在buffer中)
        base_kernel = self._create_gaussian_kernel(kernel_size, sigma_init)
        self.register_buffer('base_kernel', base_kernel)

    def _create_gaussian_kernel(self, kernel_size, sigma):
        """创建一个二维高斯核。"""
        coords = torch.arange(kernel_size, dtype=torch.float32) - (kernel_size - 1) / 2.
        gaussian_1d = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        gaussian_1d = gaussian_1d / gaussian_1d.sum()
        gaussian_2d = gaussian_1d[:, None] * gaussian_1d[None, :]
        # 扩展到 (1, 1, kernel_size, kernel_size)
        gaussian_2d = gaussian_2d.expand(1, 1, kernel_size, kernel_size)
        return gaussian_2d

    def update_alpha(self, current_epoch, total_epochs):
        """
        在每个epoch结束时调用此函数，更新平滑参数alpha。
        alpha从1.0线性衰减到0.0。

        Args:
            current_epoch (int): 当前训练轮数 (从0开始)。
            total_epochs (int): 总的训练轮数。
        """
        if total_epochs <= 1:
            new_alpha = 0.0
        else:
            # 确保current_epoch在合理范围内
            current_epoch = min(current_epoch, total_epochs - 1)
            # 线性衰减: alpha = 1.0 -> 0.0
            new_alpha = 1.0 - (current_epoch / (total_epochs - 1))
        # 更新参数
        self.alpha.fill_(new_alpha)

    def forward(self, x):
        """
        前向传播：对输入特征图x进行高斯平滑。

        Args:
            x (Tensor): 输入特征图，形状为 (B, C, H, W)

        Returns:
            Tensor: 平滑后的特征图，形状与输入相同。
        """
        # 根据当前的alpha，计算实际使用的sigma
        current_sigma = self.sigma_min + self.alpha * (self.sigma_init - self.sigma_min)

        current_kernel = self._create_gaussian_kernel(self.kernel_size, current_sigma.item())
        current_kernel = current_kernel.to(x.device)

        current_kernel = current_kernel.expand(self.channels, 1, self.kernel_size, self.kernel_size)
        # 现在 current_kernel 的形状是 (16, 1, 15, 15)

        # 使用分组卷积进行平滑
        # groups=self.channels 表示对每个通道独立进行卷积
        x_smoothed = F.conv2d(x, weight=current_kernel, padding=self.kernel_size//2, groups=self.channels)
        
        return x_smoothed

__all__ = [
    'UNetWithBoundary',
    'UNet',
    'UNetWithDinoV2',
    'GaussianSmoothing'
]