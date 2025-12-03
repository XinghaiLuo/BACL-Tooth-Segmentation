import os
import numpy as np
import torch
import itertools
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import functional as F
from torchvision.transforms import InterpolationMode
from torch.utils.data import DataLoader
from torch.utils.data.sampler import Sampler
import glob
import random
from scipy.ndimage import zoom





def custom_collate_fn(batch):
    # 判断FixMatch风格
    if isinstance(batch[0], dict) and "image_weak" in batch[0] and "image_strong" in batch[0]:
        image_weak = []
        image_strong = []
        label_aug = []
        has_label = []
        for item in batch:
            image_weak.append(item["image_weak"])
            image_strong.append(item["image_strong"])
            if "label_aug" in item:
                label_aug.append(item["label_aug"])
                has_label.append(True)
            else:
                label_aug.append(torch.zeros_like(image_weak[-1][0], dtype=torch.long))
                has_label.append(False)
        image_weak = torch.stack(image_weak)
        image_strong = torch.stack(image_strong)
        label_aug = torch.stack(label_aug)
        has_label = torch.tensor(has_label, dtype=torch.bool)
        return {
            "image_weak": image_weak,
            "image_strong": image_strong,
            "label_aug": label_aug,
            "has_label": has_label
        }
    # 否则走Mean Teacher/CPS风格
    labeled_images = []
    labeled_labels = []
    unlabeled_images = []
    for item in batch:
        if isinstance(item, tuple):
            labeled_images.append(item[0])
            labeled_labels.append(item[1])
        else:
            unlabeled_images.append(item)
    if labeled_images:
        labeled_images = torch.stack(labeled_images)
        labeled_labels = torch.stack(labeled_labels)
    else:
        labeled_images = torch.tensor([])
        labeled_labels = torch.tensor([])
    if unlabeled_images:
        unlabeled_images = torch.stack(unlabeled_images)
    else:
        unlabeled_images = torch.tensor([])
    return {
        'labeled_images': labeled_images,
        'labeled_labels': labeled_labels,
        'unlabeled_images': unlabeled_images
    }


class ToothLoader2D(Dataset):
    def __init__(
        self,
        labeled_paths=None,
        unlabeled_paths=None,
        transform=None,
        val_ratio=0.2,
        split='train',
        seed=42,
        split_json_path=None,
        curriculum_mode=False,
        config=None
    ):
        self.transform = transform
        self.split = split
        self.val_ratio = val_ratio
        self.seed = seed
        self.labeled_list = []
        self.unlabeled_list = []
        self.split_json_path = split_json_path
        
        # 课程学习相关属性
        self.curriculum_mode = curriculum_mode
        self.config = config
        self.unlabeled_difficulty_scores = {}  # 只存储无标签数据的难度分数
        self.current_curriculum_level = 0.0
        self.stage = 1  # 1: 仅监督学习, 2: 半监督学习
        self.teacher_model = None  # 用于生成伪标签的教师模型
        
        # 类别感知采样相关属性
        self.class_presence = {}  # 记录每个类别的出现情况 {class_id: {'last_seen_epoch': int, 'occurrence_count': int}}
        self.class_to_samples = {}  # 记录每个类别出现在哪些样本中 {class_id: [sample_indices]}
        self.num_classes = 53  # FDI 52类 + 背景

        # 兼容原有路径参数
        self.labeled_image_path = labeled_paths[0] if labeled_paths else None
        self.labeled_mask_path = labeled_paths[1] if labeled_paths else None
        self.unlabeled_image_path = unlabeled_paths

        labeled_image_files = get_file_list(self.labeled_image_path) if self.labeled_image_path else []
        labeled_mask_files = get_file_list(self.labeled_mask_path) if self.labeled_mask_path else []
        for i in range(min(len(labeled_image_files), len(labeled_mask_files))):
            self.labeled_list.append((labeled_image_files[i], labeled_mask_files[i]))
        # 无标签数据始终直接用unlabeled_paths递归读取
        if self.unlabeled_image_path:
            self.unlabeled_list = get_file_list(self.unlabeled_image_path)

        
        # 尝试从json读取划分（只影响labeled）
        split_loaded = False
        config_for_save = None
        
        # 首先尝试从传入的config参数读取data_split
        if self.config is not None and 'data_split' in self.config:
            split_info = self.config['data_split']
            if split in split_info:
                # 只对labeled做划分
                self.current_labeled = [tuple(x) if isinstance(x, list) else x for x in split_info[split]['labeled']]
                split_loaded = True
        # 如果传入的config中没有data_split，再尝试从split_json_path读取
        elif self.split_json_path is not None and os.path.exists(self.split_json_path):
            import json
            with open(self.split_json_path, 'r') as f:
                config = json.load(f)
            config_for_save = config
            if 'data_split' in config:
                split_info = config['data_split']
                if split in split_info:
                    # 只对labeled做划分
                    self.current_labeled = [tuple(x) if isinstance(x, list) else x for x in split_info[split]['labeled']]
                    split_loaded = True
        # 如果没有data_split字段或没有对应split，则自动生成并保存
        if not split_loaded:
            val_split_idx = int(len(self.labeled_list) * self.val_ratio)
            np.random.seed(self.seed)
            perm = np.random.permutation(self.labeled_list)
            val_indices = [tuple(x) if isinstance(x, (list, np.ndarray)) else x for x in perm[:val_split_idx]]
            train_indices = [tuple(x) if isinstance(x, (list, np.ndarray)) else x for x in perm[val_split_idx:]]
            if split == 'train':
                self.current_labeled = train_indices
            elif split == 'val':
                self.current_labeled = val_indices
            # 保存划分到json
            if self.split_json_path is not None:
                import json
                if config_for_save is None:
                    if os.path.exists(self.split_json_path):
                        with open(self.split_json_path, 'r') as f:
                            config_for_save = json.load(f)
                    else:
                        config_for_save = {}
                if 'data_split' not in config_for_save:
                    config_for_save['data_split'] = {}
                # 转为list存储
                config_for_save['data_split']['train'] = {'labeled': [list(x) for x in train_indices]}
                config_for_save['data_split']['val'] = {'labeled': [list(x) for x in val_indices]}
                with open(self.split_json_path, 'w') as f:
                    json.dump(config_for_save, f, indent=2)
        # 无标签数据始终直接用unlabeled_paths递归读取
        if split == 'train':
            self.current_unlabeled = list(self.unlabeled_list)
        else:
            self.current_unlabeled = []

        # Create indices for the sampler
        self.labeled_idxs = list(range(len(self.current_labeled)))
        self.unlabeled_idxs = list(range(len(self.current_labeled), len(self.current_labeled) + len(self.current_unlabeled)))
        
        # 初始化课程学习
        if self.curriculum_mode and self.config and self.split == 'train':
            self._initialize_curriculum_learning()
        
        # 初始化类别到样本的映射（在训练集上）
        if self.split == 'train':
            self._build_class_to_samples_mapping()

    def __len__(self):
        return len(self.current_labeled) + len(self.current_unlabeled)

    def _build_class_to_samples_mapping(self):
        """构建类别到样本索引的映射关系"""
        self.class_to_samples = {i: [] for i in range(1, self.num_classes)}  # 跳过背景类0
        
        # 处理标签数据
        for idx in range(len(self.current_labeled)):
            try:
                # 读取标签文件获取包含的类别
                _, label_path = self.current_labeled[idx]
                label = np.load(label_path)
                
                # 处理不同格式的标签
                if len(label.shape) == 3 and label.shape[0] == self.num_classes:
                    # one-hot格式
                    present_classes = np.where(np.sum(label, axis=(1, 2)) > 0)[0]
                else:
                    # 类别索引格式
                    if len(label.shape) == 3:
                        label = label[0]
                    present_classes = np.unique(label)
                    present_classes = present_classes[present_classes > 0]  # 跳过背景类
                
                # 更新类别到样本的映射
                for class_id in present_classes:
                    # 确保class_id是Python整数类型，避免numpy整数类型转换问题
                    class_id_py = int(class_id)
                    # 检查class_id是否在有效范围内
                    if 1 <= class_id_py < self.num_classes:
                        self.class_to_samples[class_id_py].append(idx)
                    
            except Exception as e:
                print(f"Warning: 处理样本 {idx} 时出错: {str(e)}，类型: {type(e).__name__}")
    
    def get_class_samples(self, class_id):
        """获取包含特定类别的所有样本索引"""
        if class_id in self.class_to_samples:
            return self.class_to_samples[class_id].copy()
        return []
    
    def update_class_presence(self, epoch, used_samples):
        """更新类别出现信息"""
        for sample_idx in used_samples:
            if sample_idx < len(self.current_labeled):
                # 对于标签样本，检查其包含的类别
                try:
                    _, label_path = self.current_labeled[sample_idx]
                    label = np.load(label_path)
                    
                    # 处理不同格式的标签
                    if len(label.shape) == 3 and label.shape[0] == self.num_classes:
                        # one-hot格式
                        present_classes = np.where(np.sum(label, axis=(1, 2)) > 0)[0]
                    else:
                        # 类别索引格式
                        if len(label.shape) == 3:
                            label = label[0]
                        present_classes = np.unique(label)
                        present_classes = present_classes[present_classes > 0]  # 跳过背景类
                    
                    # 更新每个出现类别的信息
                    for class_id in present_classes:
                        # 确保class_id是Python整数类型，避免numpy整数类型转换问题
                        class_id_py = int(class_id)
                        # 检查class_id是否在有效范围内
                        if 1 <= class_id_py < self.num_classes:
                            if class_id_py not in self.class_presence:
                                self.class_presence[class_id_py] = {'last_seen_epoch': epoch, 'occurrence_count': 1}
                            else:
                                self.class_presence[class_id_py]['last_seen_epoch'] = epoch
                                self.class_presence[class_id_py]['occurrence_count'] += 1
                            
                except Exception as e:
                    print(f"Warning: 更新样本 {sample_idx} 的类别出现信息时出错: {str(e)}，类型: {type(e).__name__}")
    
    def __getitem__(self, idx):
        if idx < len(self.current_labeled):
            img_path, label_path = self.current_labeled[idx]
            image = np.load(img_path)
            label = np.load(label_path)
            if len(image.shape) == 2:
                image = image[np.newaxis, :, :]
            
            # 处理one-hot标签
            if len(label.shape) == 3 and label.shape[0] == self.num_classes:
                # 确保one-hot标签被正确转换为类别索引
                label = np.argmax(label, axis=0)
            elif len(label.shape) == 3:
                label = label[0]
            
            # 确保标签是整数类型
            label = label.astype(np.uint8)
            
            if self.transform:
                sample = {"image": image[0], "label": label}
                out = self.transform(sample)
                if isinstance(out, dict) and "image_weak" in out and "image_strong" in out:
                    return out  # FixMatch风格
                else:
                    # 兼容原有transform
                    image, label = out
                    return image, label
            else:
                return torch.tensor(image, dtype=torch.float32), torch.tensor(label, dtype=torch.long)
        else:
            img_path = self.current_unlabeled[idx - len(self.current_labeled)]
            image = np.load(img_path)
            if len(image.shape) == 2:
                image = image[np.newaxis, :, :]
            if self.transform:
                sample = {"image": image[0], "label": np.zeros(image.shape[1:], dtype=np.uint8)}
                out = self.transform(sample)
                if isinstance(out, dict) and "image_weak" in out and "image_strong" in out:
                    out.pop("label_aug", None)
                    return out
                else:
                    return out  # 兼容原有transform
            else:
                return torch.tensor(image, dtype=torch.float32)
    
    def _initialize_curriculum_learning(self):
        """初始化课程学习，分析无标签数据集的牙齿难度"""
        try:
            print("初始化基于牙齿数量的课程学习...")
            
            # 检查是否已有保存的无标签数据难度分析结果
            curriculum_config = self.config.get("train", {}).get("curriculum_learning", {})
            
            difficulty_file = None
            logdir = self.config.get("logdir", "log")
            if not os.path.exists(logdir):
                os.makedirs(logdir, exist_ok=True)
            difficulty_file = os.path.join(logdir, "unlabeled_tooth_difficulty_analysis.json")
            
            # 尝试加载已有的难度分析
            if os.path.exists(difficulty_file):
                try:
                    import json
                    with open(difficulty_file, 'r') as f:
                        saved_scores = json.load(f)
                    # 转换键为整数
                    self.unlabeled_difficulty_scores = {int(k): v for k, v in saved_scores.items()}
                    print(f"已加载保存的无标签数据牙齿难度分析结果: {difficulty_file}")
                    return
                except Exception as e:
                    print(f"加载无标签数据难度分析文件失败: {e}")
            
            # 如果没有保存的结果，暂时使用默认分数
            # 实际的难度分析将在设置教师模型后进行
            print("无标签数据难度分析将在设置教师模型后进行")
            self.unlabeled_difficulty_scores = {i: 0.5 for i in range(len(self.current_unlabeled))}
            
        except Exception as e:
            print(f"Warning: 课程学习初始化失败: {e}")
            # 使用默认难度分数
            self.unlabeled_difficulty_scores = {i: 0.5 for i in range(len(self.current_unlabeled))}
    
    def get_curriculum_unlabeled_samples(self, curriculum_level, epoch, max_epochs, class_performance=None, pixel_threshold=None):
        """
        根据当前课程级别获取无标签样本索引（基于牙齿数量难度）
        
        Args:
            curriculum_level (float): 课程级别，范围 [0, 1]
            epoch (int): 当前epoch
            max_epochs (int): 最大epoch数
            class_performance (dict, optional): 类别级性能指标，格式为{类别ID: Dice分数}
            pixel_threshold (int, optional): 像素数量阈值，低于此值的类别不计入统计
        
        Returns:
            list: 当前课程级别应该使用的无标签样本索引列表
        """
        try:
            if not self.curriculum_mode or not self.unlabeled_difficulty_scores:
                # 如果未启用课程学习或没有难度分数，返回所有无标签样本
                return self.unlabeled_idxs.copy()
            
            # 使用utils中的函数获取课程样本
            from utils.utils import get_curriculum_unlabeled_samples
            
            # 将难度分数转换为相对于unlabeled_idxs的格式
            relative_difficulty_results = {}
            for i, unlabeled_idx in enumerate(self.unlabeled_idxs):
                if i in self.unlabeled_difficulty_scores:
                    relative_difficulty_results[unlabeled_idx] = {
                        'difficulty_score': self.unlabeled_difficulty_scores[i]
                    }
            
            current_unlabeled_samples = get_curriculum_unlabeled_samples(
                relative_difficulty_results, epoch, max_epochs, curriculum_level=curriculum_level, 
                class_performance=class_performance, pixel_threshold=pixel_threshold
            )
            
            return current_unlabeled_samples
            
        except Exception as e:
            print(f"Warning: 获取课程无标签样本失败: {e}")
            return self.unlabeled_idxs.copy()
    
    def get_curriculum_samples(self, curriculum_level, stage=1, class_performance=None, pixel_threshold=None, epoch=None, max_epochs=None):
        """
        根据当前课程级别获取样本索引
        
        Args:
            curriculum_level (float): 课程级别，范围 [0, 1]
            stage (int): 训练阶段，1=仅监督，2=半监督
            class_performance (dict, optional): 类别级性能指标，格式为{类别ID: Dice分数}
            pixel_threshold (int, optional): 像素数量阈值，低于此值的类别不计入统计
            epoch (int, optional): 当前epoch
            max_epochs (int, optional): 最大epoch数
        
        Returns:
            tuple: (labeled_indices, unlabeled_indices)
        """
        try:
            # 阶段1：标准监督学习，使用所有标记数据，不应用课程学习
            if stage == 1:
                return self.labeled_idxs.copy(), []
            
            # 阶段2：半监督学习，继续使用所有标记数据，对无标签数据应用课程学习
            if stage == 2:
                labeled_indices = self.labeled_idxs.copy()
                unlabeled_indices = self.get_curriculum_unlabeled_samples(curriculum_level, 
                                                                       epoch, max_epochs, 
                                                                       class_performance=class_performance, 
                                                                       pixel_threshold=pixel_threshold)
                return labeled_indices, unlabeled_indices
            
            # 默认情况
            return self.labeled_idxs.copy(), self.unlabeled_idxs.copy()
            
        except Exception as e:
            print(f"Warning: 获取课程样本失败: {e}")
            # 返回默认样本
            if stage == 1:
                return self.labeled_idxs.copy(), []
            else:
                return self.labeled_idxs.copy(), self.unlabeled_idxs.copy()
    
    def update_curriculum_level(self, curriculum_level):
        """更新课程级别"""
        self.current_curriculum_level = max(0.0, min(1.0, curriculum_level))
    
    def transition_to_stage2(self):
        """转换到阶段2（半监督学习）"""
        self.stage = 2
        print("课程学习转换到阶段2：半监督学习")
    
    def set_teacher_model(self, teacher_model, class_performance=None):
        """设置教师模型，用于生成伪标签进行难度分析"""
        self.teacher_model = teacher_model
        
        # 如果启用了课程学习且还没有难度分数，现在进行分析
        if (self.curriculum_mode and self.config and 
            len(self.unlabeled_difficulty_scores) == len(self.current_unlabeled) and
            all(score == 0.5 for score in self.unlabeled_difficulty_scores.values())):
            self._analyze_unlabeled_difficulty(class_performance=class_performance)
    
    def _analyze_unlabeled_difficulty(self, class_performance=None):
        """使用教师模型分析无标签数据的牙齿难度"""
        try:
            if not self.teacher_model:
                print("Warning: 教师模型未设置，无法进行牙齿难度分析")
                return
            
            print("开始使用教师模型分析无标签数据的牙齿难度...")
            
            from utils.utils import analyze_unlabeled_dataset_difficulty
            
            # 创建一个临时的无标签数据集对象用于分析
            class UnlabeledDatasetForAnalysis:
                def __init__(self, unlabeled_paths):
                    self.unlabeled_paths = unlabeled_paths
            
            temp_dataset = UnlabeledDatasetForAnalysis(self.current_unlabeled)
            
            # 分析难度
            logdir = self.config.get("logdir", "log")
            difficulty_file = os.path.join(logdir, "unlabeled_tooth_difficulty_analysis.json")
            
            difficulty_results = analyze_unlabeled_dataset_difficulty(
                self.teacher_model, temp_dataset, self.config, 
                device='cuda', save_path=difficulty_file, class_performance=class_performance
            )
            
            # 更新难度分数
            if difficulty_results:
                self.unlabeled_difficulty_scores = {
                    i: info['difficulty_score'] 
                    for i, info in difficulty_results.items()
                }
                print(f"无标签数据牙齿难度分析完成，共分析 {len(self.unlabeled_difficulty_scores)} 个样本")
            
        except Exception as e:
            print(f"Warning: 无标签数据牙齿难度分析失败: {e}")
    
    def get_difficulty_statistics(self):
        """获取无标签数据难度分布统计信息"""
        if not self.unlabeled_difficulty_scores:
            return {}
        
        scores = list(self.unlabeled_difficulty_scores.values())
        return {
            'mean_difficulty': np.mean(scores),
            'std_difficulty': np.std(scores),
            'min_difficulty': np.min(scores),
            'max_difficulty': np.max(scores),
            'num_samples': len(scores)
        }

def get_file_list(root_dir, extensions=['.nii.gz', '.npy', '.png']):
    """
    递归读取指定扩展名的文件路径列表
    """
    file_list = []
    for ext in extensions:
        file_list += glob.glob(os.path.join(root_dir, '**', '*' + ext), recursive=True)
    return sorted(file_list)

class CurriculumBatchSampler(Sampler):
    """
    基于牙齿数量的课程学习批次采样器，支持两阶段训练
    只对无标签数据应用课程学习，标签数据始终全部使用
    
    Args:
        dataset: ToothLoader2D数据集对象
        batch_size (int): 总批次大小
        secondary_batch_size (int): 无标签数据批次大小（仅在阶段2使用）
        curriculum_level (float): 当前课程级别 [0, 1]
        stage (int): 训练阶段，1=仅监督，2=半监督
    """
    def __init__(self, dataset, batch_size, secondary_batch_size=0, curriculum_level=0.0, stage=1):
        self.dataset = dataset
        self.batch_size = batch_size
        self.secondary_batch_size = secondary_batch_size
        self.curriculum_level = curriculum_level
        self.stage = stage
        
        # 获取当前课程级别的样本
        self.labeled_indices, self.unlabeled_indices = dataset.get_curriculum_samples(curriculum_level, stage)
        
        if stage == 1:
            # 阶段1：仅监督学习，使用所有标签数据
            self.primary_batch_size = batch_size
            self.secondary_batch_size = 0
            assert len(self.labeled_indices) >= self.primary_batch_size > 0, f"标签样本不足: {len(self.labeled_indices)} < {self.primary_batch_size}"
        else:
            # 阶段2：半监督学习，使用所有标签数据 + 课程筛选的无标签数据
            self.primary_batch_size = batch_size - secondary_batch_size
            assert len(self.labeled_indices) >= self.primary_batch_size > 0, f"标签样本不足: {len(self.labeled_indices)} < {self.primary_batch_size}"
            if self.secondary_batch_size > 0:
                assert len(self.unlabeled_indices) >= self.secondary_batch_size > 0, f"无标签样本不足: {len(self.unlabeled_indices)} < {self.secondary_batch_size}"
    
    def update_curriculum(self, curriculum_level, stage=None, class_performance=None, pixel_threshold=None, epoch=None, max_epochs=None):
        """更新课程级别和阶段，添加类别感知采样逻辑"""
        self.curriculum_level = curriculum_level
        if stage is not None:
            self.stage = stage
        
        # 重新获取样本索引（只影响无标签数据的选择）
        labeled_indices, unlabeled_indices = self.dataset.get_curriculum_samples(
            curriculum_level, self.stage, class_performance=class_performance, 
            pixel_threshold=pixel_threshold, epoch=epoch, max_epochs=max_epochs
        )
        
        # 类别感知采样：确保稀有类别被包含在训练中
        # 从数据集中获取类别信息和近期出现频率
        if hasattr(self.dataset, 'class_presence') and hasattr(self.dataset, 'get_class_samples'):
            # 识别稀有类别（长期未出现的类别）
            rare_classes = []
            min_occurrence_threshold = 2  # 最小出现次数阈值
            max_consecutive_missing = 3   # 最大连续缺失轮数
            
            # 检查哪些类别是稀有类别
            for class_id in range(1, self.dataset.num_classes):  # 跳过背景类0
                class_stats = self.dataset.class_presence.get(class_id, {})
                last_seen = class_stats.get('last_seen_epoch', -1)
                consecutive_missing = epoch - last_seen - 1 if epoch and last_seen >= 0 else max_consecutive_missing + 1
                
                if consecutive_missing > max_consecutive_missing or class_stats.get('occurrence_count', 0) < min_occurrence_threshold:
                    rare_classes.append(class_id)
            
            # 为稀有类别补充样本
            if rare_classes and epoch:
                for class_id in rare_classes:
                    # 获取包含该类别的样本索引
                    class_samples = self.dataset.get_class_samples(class_id)
                    if class_samples:
                        # 为稀有类别添加样本
                        for sample_idx in class_samples[:2]:  # 每个稀有类别最多添加2个样本
                            if sample_idx not in labeled_indices:
                                labeled_indices.append(sample_idx)
                        # 更新稀有类别的出现信息
                        if class_id in self.dataset.class_presence:
                            self.dataset.class_presence[class_id]['last_seen_epoch'] = epoch
                            self.dataset.class_presence[class_id]['occurrence_count'] = self.dataset.class_presence[class_id].get('occurrence_count', 0) + 1
                        else:
                            self.dataset.class_presence[class_id] = {'last_seen_epoch': epoch, 'occurrence_count': 1}
        
        self.labeled_indices = labeled_indices
        self.unlabeled_indices = unlabeled_indices
        
        # 更新批次大小设置
        if self.stage == 1:
            self.primary_batch_size = self.batch_size
            self.secondary_batch_size = 0
        else:
            # 阶段2：半监督学习
            # 自适应调整secondary_batch_size，确保不超过可用无标签样本数量
            available_unlabeled = len(self.unlabeled_indices)
            if available_unlabeled > 0:
                # 动态调整secondary_batch_size，不超过可用无标签样本数量
                self.secondary_batch_size = min(self.secondary_batch_size, available_unlabeled)
                # 确保primary_batch_size = batch_size - secondary_batch_size
                self.primary_batch_size = self.batch_size - self.secondary_batch_size
                # 验证批次大小设置
                assert len(self.labeled_indices) >= self.primary_batch_size > 0, f"标签样本不足: {len(self.labeled_indices)} < {self.primary_batch_size}"
                if self.secondary_batch_size > 0:
                    assert len(self.unlabeled_indices) >= self.secondary_batch_size > 0, f"无标签样本不足: {len(self.unlabeled_indices)} < {self.secondary_batch_size}"
            else:
                # 如果没有无标签样本，退回到只用标签数据的模式
                self.primary_batch_size = self.batch_size
                self.secondary_batch_size = 0
                print(f"Warning: 无标签样本不足，阶段2退回到仅使用标签数据")
    
    def __iter__(self):
        # 初始化epoch计数
        epoch = 0
        
        # 确保只遍历一次
        if self.stage == 1:
            # 阶段1：仅有标签数据（所有标签数据）
            labeled_iter = iterate_once(self.labeled_indices)
            batches = grouper(labeled_iter, self.primary_batch_size)
            
            # 记录使用的样本以更新类别出现信息
            used_samples = []
            for labeled_batch in batches:
                used_samples.extend(labeled_batch)
                yield labeled_batch
            
            # 如果数据集有update_class_presence方法，更新类别出现信息
            if hasattr(self.dataset, 'update_class_presence'):
                # 调用update_class_presence更新类别出现信息
                self.dataset.update_class_presence(epoch, used_samples)
                
        else:
            # 阶段2：所有标签数据 + 课程筛选的无标签数据
            labeled_iter = iterate_once(self.labeled_indices)
            if self.secondary_batch_size > 0 and len(self.unlabeled_indices) > 0:
                unlabeled_iter = iterate_eternally(self.unlabeled_indices)
                batches = (
                    labeled_batch + unlabeled_batch
                    for (labeled_batch, unlabeled_batch) in zip(
                        grouper(labeled_iter, self.primary_batch_size),
                        grouper(unlabeled_iter, self.secondary_batch_size),
                    )
                )
                
                # 记录使用的样本以更新类别出现信息
                used_samples = []
                for batch in batches:
                    # 只记录标记样本的使用情况（索引小于labeled_indices的长度）
                    labeled_samples = [idx for idx in batch if idx < len(self.labeled_indices)]
                    used_samples.extend(labeled_samples)
                    yield batch
                
            else:
                # 如果没有无标签数据或无标签批次大小为0，只使用标签数据
                batches = grouper(labeled_iter, self.primary_batch_size)
                
                # 记录使用的样本以更新类别出现信息
                used_samples = []
                for labeled_batch in batches:
                    used_samples.extend(labeled_batch)
                    yield labeled_batch
            
            # 如果数据集有update_class_presence方法，更新类别出现信息
            if hasattr(self.dataset, 'update_class_presence'):
                # 调用update_class_presence更新类别出现信息
                self.dataset.update_class_presence(epoch, used_samples)
    
    def __len__(self):
        return len(self.labeled_indices) // self.primary_batch_size
    
    def get_current_sample_info(self):
        """获取当前采样器的样本信息"""
        return {
            'stage': self.stage,
            'curriculum_level': self.curriculum_level,
            'labeled_samples_count': len(self.labeled_indices),
            'unlabeled_samples_count': len(self.unlabeled_indices),
            'batch_size': self.batch_size,
            'primary_batch_size': self.primary_batch_size,
            'secondary_batch_size': self.secondary_batch_size
        }

class TwoStreamBatchSampler(Sampler):
    """Iterate two sets of indices

    An 'epoch' is one iteration through the primary indices.
    During the epoch, the secondary indices are iterated through
    as many times as needed.
    Args:
        primary_indices (list): The list of indices for the Labeled dataset.
        secondary_indices (list): The list of indices for the Unlabeled dataset.
        batch_size (int): The total batch size.
        secondary_batch_size (int): The batch size for the Unlabeled dataset.
    """
    def __init__(self, primary_indices, secondary_indices, batch_size, secondary_batch_size):
        self.primary_indices = primary_indices
        self.secondary_indices = secondary_indices
        self.secondary_batch_size = secondary_batch_size
        self.primary_batch_size = batch_size - secondary_batch_size

        assert len(self.primary_indices) >= self.primary_batch_size > 0
        assert len(self.secondary_indices) >= self.secondary_batch_size > 0

    def __iter__(self):
        primary_iter = iterate_once(self.primary_indices)
        secondary_iter = iterate_eternally(self.secondary_indices)
        return (
            primary_batch + secondary_batch
            for (primary_batch, secondary_batch) in zip(
                grouper(primary_iter, self.primary_batch_size),
                grouper(secondary_iter, self.secondary_batch_size),
            )
        )

    def __len__(self):
        return len(self.primary_indices) // self.primary_batch_size


def iterate_once(iterable):
    return np.random.permutation(iterable)


def iterate_eternally(indices):
    def infinite_shuffles():
        while True:
            yield np.random.permutation(indices)

    return itertools.chain.from_iterable(infinite_shuffles())


def grouper(iterable, n):
    "Collect data into fixed-length chunks or blocks"
    # grouper('ABCDEFG', 3) --> ABC DEF"
    args = [iter(iterable)] * n
    return zip(*args)



class WeakStrongAugment(object):
    """returns weakly and strongly augmented images

    Args:
        object (tuple): output size of network
    """

    def __init__(self, output_size):
        self.output_size = output_size

    def __call__(self, sample):
        image, label = sample["image"], sample["label"]
        image = self.resize(image)
        label = self.resize(label)
        # weak augmentation is flip only
        image_weak, label = random_flip(image, label)
        # strong augmentation is color jitter
        image_strong = color_jitter(image_weak).type("torch.FloatTensor")
        # fix dimensions
        image = torch.from_numpy(image.astype(np.float32)).unsqueeze(0)
        image_weak = torch.from_numpy(image_weak.astype(np.float32)).unsqueeze(0)
        label = torch.from_numpy(label.astype(np.uint8))

        sample = {
            "image": image,
            "image_weak": image_weak,
            "image_strong": image_strong,
            "label_aug": label,
        }
        return sample

    def resize(self, image):
        x, y = image.shape
        # 对于标签，使用最近邻插值保持类别索引
        if image.dtype in [np.uint8, np.int32, np.int64]:
            # 标签使用最近邻插值
            return zoom(image, (self.output_size[0] / x, self.output_size[1] / y), order=0)
        else:
            # 图像使用双线性插值
            return zoom(image, (self.output_size[0] / x, self.output_size[1] / y), order=1)

def random_flip(image, label=None):
    # # 随机决定是否做水平翻转
    # if np.random.rand() > 0.5:
    #     image = np.flip(image, axis=1).copy()  # 水平翻转
    #     if label is not None:
    #         label = np.flip(label, axis=1).copy()
    # # 随机决定是否做垂直翻转
    # if np.random.rand() > 0.5:
    #     image = np.flip(image, axis=0).copy()  # 垂直翻转
    #     if label is not None:
    #         label = np.flip(label, axis=0).copy()
    # # 随机决定是否做中心翻转（等价于水平+垂直）
    # if np.random.rand() > 0.5:
    #     image = np.flip(image, axis=(0, 1)).copy()  # 中心翻转
    #     if label is not None:
    #         label = np.flip(label, axis=(0, 1)).copy()
    if label is not None:
        return image, label
    else:
        return image

def color_jitter(image):
    if not torch.is_tensor(image):
        np_to_tensor = transforms.ToTensor()
        image = np_to_tensor(image)

    # s is the strength of color distortion.
    s = 1.0
    jitter = transforms.ColorJitter(0.8 * s, 0.8 * s, 0.8 * s, 0.2 * s)
    return jitter(image)