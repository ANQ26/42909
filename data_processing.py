import os
import cv2
import numpy as np
from typing import Tuple, List, Dict, Optional
from dataclasses import dataclass
import yaml


@dataclass
class PreprocessConfig:
    image_size: Tuple[int, int] = (512, 512)
    illumination_compensation: bool = True
    illumination_method: str = 'clahe'
    clahe_clip_limit: float = 2.0
    clahe_grid_size: Tuple[int, int] = (8, 8)
    gamma_value: float = 1.0
    normalize: bool = True
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)


class IlluminationCompensator:
    """光照补偿类，解决光照适应性差的问题"""
    
    def __init__(self, config: PreprocessConfig):
        self.config = config
        self._init_clahe()
    
    def _init_clahe(self):
        if self.config.illumination_method == 'clahe':
            self.clahe = cv2.createCLAHE(
                clipLimit=self.config.clahe_clip_limit,
                tileGridSize=self.config.clahe_grid_size
            )
    
    def compensate(self, image: np.ndarray) -> np.ndarray:
        """
        光照补偿主函数
        
        Args:
            image: 输入图像 (H, W, C) 或 (H, W)
            
        Returns:
            光照补偿后的图像
        """
        method = self.config.illumination_method.lower()
        
        if method == 'clahe':
            return self._clahe_compensate(image)
        elif method == 'hist_eq':
            return self._hist_eq_compensate(image)
        elif method == 'gamma':
            return self._gamma_compensate(image)
        else:
            return image
    
    def _clahe_compensate(self, image: np.ndarray) -> np.ndarray:
        """CLAHE光照补偿"""
        if len(image.shape) == 3:
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            l_clahe = self.clahe.apply(l)
            lab_clahe = cv2.merge((l_clahe, a, b))
            return cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2BGR)
        else:
            return self.clahe.apply(image)
    
    def _hist_eq_compensate(self, image: np.ndarray) -> np.ndarray:
        """直方图均衡化"""
        if len(image.shape) == 3:
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            l_eq = cv2.equalizeHist(l)
            lab_eq = cv2.merge((l_eq, a, b))
            return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)
        else:
            return cv2.equalizeHist(image)
    
    def _gamma_compensate(self, image: np.ndarray) -> np.ndarray:
        """Gamma校正"""
        gamma = self.config.gamma_value
        inv_gamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** inv_gamma) * 255
                          for i in np.arange(0, 256)]).astype("uint8")
        return cv2.LUT(image, table)
    
    def adaptive_gamma(self, image: np.ndarray) -> np.ndarray:
        """自适应Gamma校正，根据图像亮度自动调整"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        mean_brightness = np.mean(gray)
        
        if mean_brightness < 100:
            gamma = 0.7
        elif mean_brightness > 180:
            gamma = 1.5
        else:
            gamma = 1.0
        
        self.config.gamma_value = gamma
        return self._gamma_compensate(image)


class ImagePreprocessor:
    """图像预处理器"""
    
    def __init__(self, config: Optional[PreprocessConfig] = None):
        self.config = config or PreprocessConfig()
        self.illumination_compensator = IlluminationCompensator(self.config)
    
    def preprocess(self, image: np.ndarray, 
                   apply_illumination: bool = True) -> np.ndarray:
        """
        完整预处理流程
        
        Args:
            image: 输入图像
            apply_illumination: 是否应用光照补偿
            
        Returns:
            预处理后的图像
        """
        processed = image.copy()
        
        if self.config.illumination_compensation and apply_illumination:
            processed = self.illumination_compensator.compensate(processed)
        
        processed = self._resize(processed)
        
        if self.config.normalize:
            processed = self._normalize(processed)
        
        return processed
    
    def _resize(self, image: np.ndarray) -> np.ndarray:
        """调整图像大小"""
        return cv2.resize(image, self.config.image_size)
    
    def _normalize(self, image: np.ndarray) -> np.ndarray:
        """图像归一化"""
        if len(image.shape) == 3:
            image = image.astype(np.float32) / 255.0
            image = (image - self.config.mean) / self.config.std
        else:
            image = image.astype(np.float32) / 255.0
        return image
    
    def denormalize(self, image: np.ndarray) -> np.ndarray:
        """反归一化"""
        if len(image.shape) == 3:
            image = image * self.config.std + self.config.mean
            image = (image * 255).astype(np.uint8)
        else:
            image = (image * 255).astype(np.uint8)
        return image


class DataAugmentor:
    """数据增强器"""
    
    def __init__(self, augment_config: Dict = None):
        self.config = augment_config or {
            'rotate': True,
            'flip': True,
            'brightness': True,
            'contrast': True,
            'noise': False,
            'blur': False
        }
    
    def augment(self, image: np.ndarray, 
                label: Optional[int] = None) -> Tuple[np.ndarray, Optional[int]]:
        """
        应用数据增强
        
        Args:
            image: 输入图像
            label: 标签（可选）
            
        Returns:
            增强后的图像和标签
        """
        augmented = image.copy()
        operations = np.random.choice(
            ['rotate', 'flip_h', 'flip_v', 'brightness', 'contrast'],
            size=np.random.randint(1, 4),
            replace=False
        )
        
        for op in operations:
            if op == 'rotate' and self.config.get('rotate', True):
                augmented = self._random_rotate(augmented)
            elif op == 'flip_h' and self.config.get('flip', True):
                augmented = cv2.flip(augmented, 1)
            elif op == 'flip_v' and self.config.get('flip', True):
                augmented = cv2.flip(augmented, 0)
            elif op == 'brightness' and self.config.get('brightness', True):
                augmented = self._random_brightness(augmented)
            elif op == 'contrast' and self.config.get('contrast', True):
                augmented = self._random_contrast(augmented)
        
        return augmented, label
    
    def _random_rotate(self, image: np.ndarray) -> np.ndarray:
        """随机旋转"""
        angle = np.random.uniform(-15, 15)
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        return cv2.warpAffine(image, matrix, (w, h), 
                              flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REFLECT)
    
    def _random_brightness(self, image: np.ndarray) -> np.ndarray:
        """随机亮度调整"""
        factor = np.random.uniform(0.8, 1.2)
        return np.clip(image * factor, 0, 255).astype(np.uint8)
    
    def _random_contrast(self, image: np.ndarray) -> np.ndarray:
        """随机对比度调整"""
        factor = np.random.uniform(0.8, 1.2)
        mean = np.mean(image)
        return np.clip(mean + factor * (image - mean), 0, 255).astype(np.uint8)
    
    def _add_gaussian_noise(self, image: np.ndarray, 
                            mean: float = 0, std: float = 10) -> np.ndarray:
        """添加高斯噪声"""
        noise = np.random.normal(mean, std, image.shape).astype(np.float32)
        return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)


class DataLoader:
    """数据加载器"""
    
    def __init__(self, 
                 data_path: str,
                 preprocessor: Optional[ImagePreprocessor] = None,
                 augmentor: Optional[DataAugmentor] = None,
                 classes: List[str] = None):
        self.data_path = data_path
        self.preprocessor = preprocessor or ImagePreprocessor()
        self.augmentor = augmentor
        self.classes = classes or ['normal', 'scratch', 'crack']
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        self.file_list = self._scan_files()
    
    def _scan_files(self) -> List[Dict]:
        """扫描数据目录"""
        file_list = []
        for class_name in self.classes:
            class_path = os.path.join(self.data_path, class_name)
            if not os.path.exists(class_path):
                continue
            
            for file_name in os.listdir(class_path):
                if file_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                    file_list.append({
                        'path': os.path.join(class_path, file_name),
                        'label': self.class_to_idx[class_name],
                        'class_name': class_name
                    })
        return file_list
    
    def __len__(self) -> int:
        return len(self.file_list)
    
    def __getitem__(self, idx: int) -> Tuple[np.ndarray, int, str]:
        """获取单个样本"""
        item = self.file_list[idx]
        image = cv2.imread(item['path'])
        
        if image is None:
            raise ValueError(f"无法读取图像: {item['path']}")
        
        if self.augmentor is not None:
            image, _ = self.augmentor.augment(image)
        
        if self.preprocessor is not None:
            image = self.preprocessor.preprocess(image)
        
        return image, item['label'], item['class_name']
    
    def get_batch(self, indices: List[int]) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """获取批次数据"""
        images = []
        labels = []
        class_names = []
        
        for idx in indices:
            image, label, class_name = self[idx]
            images.append(image)
            labels.append(label)
            class_names.append(class_name)
        
        return np.array(images), np.array(labels), class_names


def load_config(config_path: str) -> Dict:
    """加载配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def create_preprocessor_from_config(config: Dict) -> ImagePreprocessor:
    """从配置创建预处理器"""
    data_config = config.get('data', {})
    susan_config = config.get('susan', {})
    illum_config = susan_config.get('illumination_compensation', {})
    
    preprocess_config = PreprocessConfig(
        image_size=tuple(data_config.get('image_size', [512, 512])),
        illumination_compensation=illum_config.get('enabled', True),
        illumination_method=illum_config.get('method', 'clahe'),
        clahe_clip_limit=illum_config.get('clip_limit', 2.0),
        clahe_grid_size=tuple(illum_config.get('grid_size', [8, 8]))
    )
    
    return ImagePreprocessor(preprocess_config)
