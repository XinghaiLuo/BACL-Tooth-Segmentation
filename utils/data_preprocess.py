import json
import os
from PIL import Image, ImageDraw
import numpy as np
import matplotlib.pyplot as plt

def load_config(config_path):
    with open(config_path, 'r') as f:
        config = json.load(f)
    return config

def get_data_paths(config):
    label_image_path = config["data"]["label_image_path"]
    label_mask_path = config["data"]["label_mask_path"]
    unlabel_image_path = config["data"]["unlabel_image_path"]
    preprocess_path = config["data"]["preprocess_path"]
    return label_image_path, label_mask_path, unlabel_image_path, preprocess_path

def get_file_list(data_path):
    file_list = os.listdir(data_path)
    return file_list
    
fdi_list = [
        '11', '12', '13', '14', '15', '16', '17', '18',
        '21', '22', '23', '24', '25', '26', '27', '28',
        '31', '32', '33', '34', '35', '36', '37', '38',
        '41', '42', '43', '44', '45', '46', '47', '48',
        '51', '52', '53', '54', '55',
        '61', '62', '63', '64', '65',
        '71', '72', '73', '74', '75',
        '81', '82', '83', '84', '85'
    ]

def labelme_json_to_npy(json_path, out_shape=None):
    """
    将labelme格式的json文件转换为(类别数, H, W)格式的npy数组
    类别为FDI编号，映射到1-52（共52类），通道0为背景

    Args:
        json_path (str): labelme标注的json文件路径
        out_shape (tuple or None): 输出的(H, W)，如果为None则自动根据图片大小

    Returns:
        np.ndarray: (53, H, W)的one-hot mask，通道0为背景，通道1-52为牙齿类别
    """
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 获取图片大小
    if out_shape is not None:
        h, w = out_shape
        # 获取原始尺寸
        if "imageHeight" in data and "imageWidth" in data:
            orig_h, orig_w = data["imageHeight"], data["imageWidth"]
        else:
            # 尝试从图片数据恢复
            if "imageData" in data and data["imageData"] is not None:
                import base64
                from io import BytesIO
                img_bytes = base64.b64decode(data["imageData"])
                img = Image.open(BytesIO(img_bytes))
                orig_w, orig_h = img.size
            else:
                raise ValueError("无法确定图片尺寸，请提供out_shape参数或确保json中有imageHeight和imageWidth字段。")
        scale_x = w / orig_w
        scale_y = h / orig_h
    else:
        if "imageHeight" in data and "imageWidth" in data:
            h, w = data["imageHeight"], data["imageWidth"]
        else:
            # 尝试从图片数据恢复
            if "imageData" in data and data["imageData"] is not None:
                import base64
                from io import BytesIO
                img_bytes = base64.b64decode(data["imageData"])
                img = Image.open(BytesIO(img_bytes))
                w, h = img.size
            else:
                raise ValueError("无法确定图片尺寸，请提供out_shape参数或确保json中有imageHeight和imageWidth字段。")
        scale_x = scale_y = 1.0

    num_classes = 53  # 53个通道：0为背景，1-52为牙齿类别
    mask = np.zeros((num_classes, h, w), dtype=np.uint8)

    # FDI编号字符串到索引的映射（1-52）
    def fdi_to_index(label):
        try:
            # 返回1-52的索引（对应通道1-52）
            return fdi_list.index(str(label)) + 1
        except ValueError:
            return None

    # 遍历每个标注的shape
    for shape in data.get("shapes", []):
        label = shape["label"]
        class_idx = fdi_to_index(label)
        if class_idx is None:
            continue
        points = shape["points"]
        # 对点坐标做缩放
        points = [(float(x) * scale_x, float(y) * scale_y) for x, y in points]  # 强制转换为float类型并缩放
        # 创建单通道mask
        img_mask = Image.new('L', (w, h), 0)
        ImageDraw.Draw(img_mask).polygon(points, outline=1, fill=1)
        mask[class_idx] = np.maximum(mask[class_idx], np.array(img_mask, dtype=np.uint8))

    # 设置背景通道（通道0）
    # 背景是所有非牙齿区域的像素
    teeth_mask = np.sum(mask[1:], axis=0)  # 所有牙齿类别的并集
    mask[0] = (teeth_mask == 0).astype(np.uint8)  # 背景 = 非牙齿区域

    return mask

def img_preprocess():
    config = load_config("config.json")
    label_image_path, label_mask_path, unlabel_image_path, preprocess_path = get_data_paths(config)
    image_size = config["data"]["image_size"]  # 例如 [700, 360]
    print("image_size:",image_size)
    for file in get_file_list(label_image_path):
        # 读取图片文件，转为.npy格式并保存到preprocess_path
        img_path = os.path.join(label_image_path, file)
        img = Image.open(img_path).convert('L')  # 假设为灰度图像，如为彩色可改为'RGB'
        if image_size is not None:
            img = img.resize((image_size[0], image_size[1]), Image.Resampling.BILINEAR)
        img_array = np.array(img)
        # 保存为.npy文件
        npy_filename = os.path.splitext(file)[0] + ".npy"
        if not os.path.exists(os.path.join(preprocess_path,"label_image")):
            os.makedirs(os.path.join(preprocess_path,"label_image"))
        np.save(os.path.join(preprocess_path,"label_image" , npy_filename), img_array)

    for file in get_file_list(unlabel_image_path):
        img_path = os.path.join(unlabel_image_path, file)
        img = Image.open(img_path).convert('L')  # 假设为灰度图像，如为彩色可改为'RGB'
        if image_size is not None:
            img = img.resize((image_size[0], image_size[1]), Image.Resampling.BILINEAR)
        img_array = np.array(img)
        # 保存为.npy文件
        npy_filename = os.path.splitext(file)[0] + ".npy"
        if not os.path.exists(os.path.join(preprocess_path,"unlabel_image")):
            os.makedirs(os.path.join(preprocess_path,"unlabel_image"))
        np.save(os.path.join(preprocess_path,"unlabel_image" , npy_filename), img_array)

    for file in get_file_list(label_mask_path):
        json_path = os.path.join(label_mask_path, file)
        # 注意：mask的out_shape应为(H, W)，即(image_size[1], image_size[0])
        if image_size is not None:
            mask = labelme_json_to_npy(json_path, out_shape=(image_size[1], image_size[0]))
        else:
            mask = labelme_json_to_npy(json_path)
        npy_filename = os.path.splitext(file)[0] + ".npy"
        if not os.path.exists(os.path.join(preprocess_path,"label_mask")):
            os.makedirs(os.path.join(preprocess_path,"label_mask"))
        np.save(os.path.join(preprocess_path,"label_mask" , npy_filename), mask)
# Json to npy
# config = load_config("config.json")
# label_image_path, label_mask_path, unlabel_image_path, preprocess_path = get_data_paths(config)
# image_size = config["data"]["image_size"]  # 例如 [700, 360]

# for file in get_file_list(label_mask_path):
#     json_path = os.path.join(label_mask_path, file)
#     # 注意：mask的out_shape应为(H, W)，即(image_size[1], image_size[0])
#     if image_size is not None:
#         mask = labelme_json_to_npy(json_path, out_shape=(image_size[1], image_size[0]))
#     else:
#         mask = labelme_json_to_npy(json_path)
#     npy_filename = os.path.splitext(file)[0] + ".npy"
#     if not os.path.exists(os.path.join(preprocess_path,"label_mask")):
#         os.makedirs(os.path.join(preprocess_path,"label_mask"))
#     np.save(os.path.join(preprocess_path,"label_mask" , npy_filename), mask)

# jpg to npy



def visualize_mask_npy(mask_npy_path):
    """
    可视化多通道mask的npy文件
    - 如果是单通道，直接灰度显示
    - 如果是多通道（如53通道），将每个通道视为一个类别，输出一张类别分割图，类别对比度高
    """
    mask = np.load(mask_npy_path)
    if mask.ndim == 2:
        # 单通道
        plt.imshow(mask, cmap='gray')
        plt.title("Single channel mask")
        plt.axis('off')
        plt.show()
    elif mask.ndim == 3:
        # 多通道，输出一张类别分割图
        num_classes = mask.shape[0]
        H, W = mask.shape[1], mask.shape[2]
        # 生成类别标签图 (H, W)，每个像素为类别编号（0为背景，1-52为牙齿）
        label_map = np.zeros((H, W), dtype=np.uint8)
        for c in range(num_classes):
            label_map[mask[c] > 0] = c  # 直接使用通道索引作为类别编号

        # 使用高对比度colormap（如tab20, gist_ncar等）
        # tab20最多支持20色，gist_ncar支持更多类别
        if num_classes <= 20:
            cmap = plt.get_cmap('tab20', num_classes)
        else:
            cmap = plt.get_cmap('gist_ncar', num_classes)
        plt.figure(figsize=(10, 8))
        im = plt.imshow(label_map, cmap=cmap, vmin=0, vmax=num_classes-1)
        cbar = plt.colorbar(im, ticks=range(num_classes), fraction=0.03, pad=0.04)
        cbar.set_label('Class')
        cbar.set_ticks(range(num_classes))
        cbar.set_ticklabels(['bg'] + [fdi_list[i] for i in range(num_classes-1)])  # 背景 + FDI编号
        plt.title(f"Multi-class Mask Visualization ({num_classes} classes: 0=bg, 1-52=teeth)")
        plt.axis('off')
        plt.tight_layout()
        plt.show()
    else:
        print(f"Unsupported mask shape: {mask.shape}")

# 示例用法
# mask_npy_path = "data/preprocess/label_mask/xxx.npy"
# visualize_mask_npy(r"data\preprocess\label_mask\STS24_Train_Labeled_0024_Mask.npy")



# npy_path = r"data\preprocess\label_mask\STS24_Train_Labeled_0002_Mask.npy"
# mask = np.load(npy_path)
# print("mask.shape:",mask.shape)


