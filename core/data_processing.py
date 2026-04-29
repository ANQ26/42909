"""
数据处理模块
包含懒加载数据加载器、增强预处理器、可复现数据增强器
"""

import os
import cv2
import numpy as np
from typing import Dict, Tuple, List, Optional, Any, Iterator, Generator
from dataclasses import dataclass
import random
from pathlib import Path

from .config import PreprocessConfig, AugmentationConfig
from .exceptions import (
    ImageReadError, PreprocessError, ResizeError, DataLoadingError,
    BatchProcessingError, handle_exception
)
from .logger import get_logger, log_execution_time, ProgressLogger


INTERPOLATION_MAP = {
    'nearest': cv2.INTER_NEAREST,
    'bilinear': cv2.INTER_LINEAR,
    'bicubic': cv2.INTER_CUBIC,
    'area': cv2.INTER_AREA,
    'lanczos4': cv2.INTER_LANCZOS4
}


class EnhancedPreprocessor:
    """
    增强型图像预处理器
    包含光照补偿、降噪、尺寸变换等，带完整异常处理
    """
    
    def __init__(self, config: Optional[PreprocessConfig] = None):
        self.config = config or PreprocessConfig()
        self.logger = get_logger()
        
        self._init_clahe()
    
    def _init_clahe(self):
        """初始化CLAHE"""
        if self.config.illumination_method == 'clahe':
            self.clahe = cv2.createCLAHE(
                clipLimit=self.config.clahe_clip_limit,
                tileGridSize=tuple(self.config.clahe_grid_size)
            )
    
    @log_execution_time(level="DEBUG")
    def preprocess(self, image: np.ndarray,
                    apply_illumination: bool = True,
                    return_details: bool = False) -> Tuple[np.ndarray, Dict]:
        """
        完整预处理流程，带异常处理
        
        Args:
            image: 输入图像
            apply_illumination: 是否应用光照补偿
            return_details: 是否返回处理详情
            
        Returns:
            (预处理后图像, 处理详情字典)
        """
        details = {}
        processed = image.copy()
        original_shape = processed.shape
        
        try:
            if self.config.illumination_compensation and apply_illumination:
                processed = self._apply_illumination_compensation(processed)
                details['illumination_applied'] = True
        except Exception as e:
            handle_exception(e, self.logger, reraise=False)
            details['illumination_error'] = str(e)
        
        try:
            processed = self._resize(processed)
            details['resize_applied'] = True
            details['original_shape'] = original_shape
            details['new_shape'] = processed.shape
        except Exception as e:
            raise ResizeError(original_shape, tuple(self.config.image_size), str(e))
        
        if self.config.denoise:
            try:
                processed = self._denoise(processed)
                details['denoise_applied'] = True
            except Exception as e:
                handle_exception(e, self.logger, reraise=False)
                details['denoise_error'] = str(e)
        
        if self.config.normalize:
            try:
                processed = self._normalize(processed)
                details['normalize_applied'] = True
            except Exception as e:
                raise PreprocessError("normalize", f"归一化失败: {e}")
        
        if return_details:
            return processed, details
        return processed, {}
    
    def _apply_illumination_compensation(self, image: np.ndarray) -> np.ndarray:
        """应用光照补偿"""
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
    
    def _resize(self, image: np.ndarray) -> np.ndarray:
        """调整图像大小"""
        target_size = tuple(self.config.image_size)
        interpolation = INTERPOLATION_MAP.get(
            self.config.interpolation.lower(),
            cv2.INTER_LINEAR
        )
        
        try:
            return cv2.resize(image, target_size, interpolation=interpolation)
        except Exception as e:
            raise ResizeError(image.shape, target_size, str(e))
    
    def _denoise(self, image: np.ndarray) -> np.ndarray:
        """图像降噪"""
        kernel_size = self.config.denoise_kernel_size
        
        if len(image.shape) == 3:
            return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
        else:
            return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
    
    def _normalize(self, image: np.ndarray) -> np.ndarray:
        """图像归一化"""
        if len(image.shape) == 3:
            image = image.astype(np.float32) / 255.0
            mean = np.array(self.config.mean, dtype=np.float32)
            std = np.array(self.config.std, dtype=np.float32)
            image = (image - mean) / std
        else:
            image = image.astype(np.float32) / 255.0
        return image
    
    def safe_read_and_preprocess(self, image_path: str,
                                   **kwargs) -> Tuple[Optional[np.ndarray], Dict]:
        """
        安全读取并预处理图像
        
        Args:
            image_path: 图像路径
            **kwargs: 传递给preprocess的参数
            
        Returns:
            (图像或None, 结果详情)
        """
        details = {'image_path': image_path, 'success': False}
        
        if not os.path.exists(image_path):
            details['error'] = f"文件不存在: {image_path}"
            return None, details
        
        try:
            image = cv2.imread(image_path, cv2.IMREAD_COLOR)
            if image is None:
                raise ImageReadError(image_path, "cv2.imread返回None")
        except Exception as e:
            details['error'] = str(e)
            return None, details
        
        try:
            processed, proc_details = self.preprocess(image, **kwargs)
            details.update(proc_details)
            details['success'] = True
            return processed, details
        except Exception as e:
            details['error'] = str(e)
            return None, details


class ReproducibleAugmentor:
    """
    可复现的数据增强器
    使用固定随机种子，支持按需开关
    """
    
    def __init__(self, config: Optional[AugmentationConfig] = None):
        self.config = config or AugmentationConfig()
        self.logger = get_logger()
        
        self._rng = np.random.RandomState(self.config.random_seed)
        self._enabled = self.config.enabled
    
    def enable(self):
        """启用数据增强"""
        self._enabled = True
    
    def disable(self):
        """禁用数据增强"""
        self._enabled = False
    
    def set_seed(self, seed: int):
        """设置随机种子"""
        self.config.random_seed = seed
        self._rng = np.random.RandomState(seed)
        self.logger.debug(f"数据增强随机种子已设置为: {seed}")
    
    @log_execution_time(level="DEBUG")
    def augment(self, image: np.ndarray,
                label: Optional[int] = None,
                force_apply: bool = False) -> Tuple[np.ndarray, Optional[int]]:
        """
        应用数据增强
        
        Args:
            image: 输入图像
            label: 标签（可选）
            force_apply: 强制应用（忽略enabled状态）
            
        Returns:
            (增强后图像, 标签)
        """
        if not self._enabled and not force_apply:
            return image, label
        
        augmented = image.copy()
        
        augmentations = self._sample_augmentations()
        
        for aug_type, params in augmentations:
            try:
                if aug_type == 'rotate':
                    augmented = self._rotate(augmented, params)
                elif aug_type == 'flip_h':
                    augmented = cv2.flip(augmented, 1)
                elif aug_type == 'flip_v':
                    augmented = cv2.flip(augmented, 0)
                elif aug_type == 'brightness':
                    augmented = self._adjust_brightness(augmented, params)
                elif aug_type == 'contrast':
                    augmented = self._adjust_contrast(augmented, params)
                elif aug_type == 'noise':
                    augmented = self._add_noise(augmented, params)
                elif aug_type == 'blur':
                    augmented = self._apply_blur(augmented, params)
            except Exception as e:
                self.logger.warning(f"数据增强 {aug_type} 失败: {e}")
                continue
        
        return augmented, label
    
    def _sample_augmentations(self) -> List[Tuple[str, Dict]]:
        """采样要应用的增强操作"""
        operations = []
        
        if self.config.rotate_enabled and self._rng.random() > 0.5:
            angle = self._rng.uniform(*self.config.rotate_range)
            operations.append(('rotate', {'angle': angle}))
        
        if self.config.flip_enabled:
            if self.config.horizontal_flip and self._rng.random() > 0.5:
                operations.append(('flip_h', {}))
            if self.config.vertical_flip and self._rng.random() > 0.5:
                operations.append(('flip_v', {}))
        
        if self.config.brightness_enabled and self._rng.random() > 0.5:
            factor = self._rng.uniform(*self.config.brightness_range)
            operations.append(('brightness', {'factor': factor}))
        
        if self.config.contrast_enabled and self._rng.random() > 0.5:
            factor = self._rng.uniform(*self.config.contrast_range)
            operations.append(('contrast', {'factor': factor}))
        
        if self.config.noise_enabled and self._rng.random() > 0.5:
            operations.append(('noise', {'std': self.config.noise_std}))
        
        if self.config.blur_enabled and self._rng.random() > 0.5:
            kernel = self._rng.choice(
                np.arange(*self.config.blur_kernel_range, 2)
            )
            operations.append(('blur', {'kernel_size': int(kernel)}))
        
        return operations
    
    def _rotate(self, image: np.ndarray, params: Dict) -> np.ndarray:
        """旋转图像"""
        angle = params.get('angle', 0)
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        return cv2.warpAffine(
            image, matrix, (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT
        )
    
    def _adjust_brightness(self, image: np.ndarray, params: Dict) -> np.ndarray:
        """调整亮度"""
        factor = params.get('factor', 1.0)
        return np.clip(image.astype(np.float32) * factor, 0, 255).astype(np.uint8)
    
    def _adjust_contrast(self, image: np.ndarray, params: Dict) -> np.ndarray:
        """调整对比度"""
        factor = params.get('factor', 1.0)
        mean = np.mean(image.astype(np.float32))
        return np.clip(
            mean + factor * (image.astype(np.float32) - mean),
            0, 255
        ).astype(np.uint8)
    
    def _add_noise(self, image: np.ndarray, params: Dict) -> np.ndarray:
        """添加高斯噪声"""
        std = params.get('std', 10.0)
        noise = self._rng.normal(0, std, image.shape).astype(np.float32)
        return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    
    def _apply_blur(self, image: np.ndarray, params: Dict) -> np.ndarray:
        """应用模糊"""
        kernel_size = params.get('kernel_size', 3)
        return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)


class LazyDataLoader:
    """
    懒加载数据加载器
    分批加载数据，减少内存占用
    """
    
    def __init__(self,
                 data_path: str,
                 preprocessor: Optional[EnhancedPreprocessor] = None,
                 augmentor: Optional[ReproducibleAugmentor] = None,
                 classes: List[str] = None,
                 batch_size: int = 32,
                 shuffle: bool = True,
                 drop_last: bool = False,
                 skip_errors: bool = True):
        """
        初始化懒加载数据加载器
        
        Args:
            data_path: 数据根目录
            preprocessor: 图像预处理器
            augmentor: 数据增强器
            classes: 类别列表
            batch_size: 批次大小
            shuffle: 是否打乱
            drop_last: 是否丢弃最后不完整批次
            skip_errors: 是否跳过错误样本
        """
        self.data_path = data_path
        self.preprocessor = preprocessor or EnhancedPreprocessor()
        self.augmentor = augmentor
        self.classes = classes or ['normal', 'scratch', 'crack']
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.skip_errors = skip_errors
        
        self.logger = get_logger()
        
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        self.idx_to_class = {idx: cls for cls, idx in self.class_to_idx.items()}
        
        self.file_list = self._scan_files()
        self.indices = list(range(len(self.file_list)))
        
        self._current_epoch = 0
        self._batch_index = 0
    
    def _scan_files(self) -> List[Dict]:
        """扫描数据目录"""
        file_list = []
        
        for class_name in self.classes:
            class_path = os.path.join(self.data_path, class_name)
            if not os.path.exists(class_path):
                self.logger.warning(f"类别目录不存在: {class_path}")
                continue
            
            count = 0
            for file_name in os.listdir(class_path):
                if file_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
                    file_list.append({
                        'path': os.path.join(class_path, file_name),
                        'label': self.class_to_idx[class_name],
                        'class_name': class_name
                    })
                    count += 1
            
            self.logger.info(f"类别 {class_name}: {count} 个样本")
        
        if not file_list:
            raise DataLoadingError(
                self.data_path,
                f"未找到任何有效图像文件，支持格式: PNG, JPG, JPEG, BMP, TIFF"
            )
        
        self.logger.info(f"总计: {len(file_list)} 个样本")
        return file_list
    
    def __len__(self) -> int:
        """获取批次数量"""
        if self.drop_last:
            return len(self.file_list) // self.batch_size
        else:
            return (len(self.file_list) + self.batch_size - 1) // self.batch_size
    
    def __iter__(self) -> 'LazyDataLoader':
        """开始迭代"""
        self._current_epoch += 1
        self._batch_index = 0
        
        if self.shuffle:
            rng = np.random.RandomState(self._current_epoch)
            rng.shuffle(self.indices)
        
        return self
    
    def __next__(self) -> Tuple[np.ndarray, np.ndarray, List[Dict]]:
        """获取下一个批次"""
        if self._batch_index >= len(self):
            raise StopIteration
        
        start_idx = self._batch_index * self.batch_size
        end_idx = min((self._batch_index + 1) * self.batch_size, len(self.file_list))
        
        if end_idx - start_idx < self.batch_size and self.drop_last:
            raise StopIteration
        
        batch_indices = self.indices[start_idx:end_idx]
        
        batch_images = []
        batch_labels = []
        batch_details = []
        
        progress = ProgressLogger(
            total=len(batch_indices),
            logger=self.logger,
            task_name=f"批次 {self._batch_index + 1}/{len(self)} 加载",
            log_interval=50,
            level="DEBUG"
        )
        
        error_count = 0
        
        for idx in batch_indices:
            progress.update()
            
            item = self.file_list[idx]
            
            try:
                image, details = self.preprocessor.safe_read_and_preprocess(item['path'])
                
                if image is None:
                    if self.skip_errors:
                        error_count += 1
                        self.logger.debug(f"跳过错误样本: {item['path']}")
                        continue
                    else:
                        raise DataLoadingError(item['path'], details.get('error', '未知错误'))
                
                if self.augmentor is not None:
                    image, _ = self.augmentor.augment(image, item['label'])
                
                batch_images.append(image)
                batch_labels.append(item['label'])
                details.update({
                    'original_path': item['path'],
                    'class_name': item['class_name'],
                    'label': item['label']
                })
                batch_details.append(details)
                
            except Exception as e:
                if self.skip_errors:
                    error_count += 1
                    self.logger.warning(f"加载样本失败 {item['path']}: {e}")
                    continue
                else:
                    raise BatchProcessingError(self._batch_index, str(e))
        
        self._batch_index += 1
        
        if not batch_images:
            if self.skip_errors:
                self.logger.warning(f"批次 {self._batch_index} 所有样本加载失败，跳过")
                return self.__next__()
            else:
                raise BatchProcessingError(self._batch_index - 1, "所有样本加载失败")
        
        if error_count > 0:
            self.logger.debug(f"批次 {self._batch_index - 1} 跳过了 {error_count} 个错误样本")
        
        progress.complete()
        
        return (
            np.array(batch_images),
            np.array(batch_labels),
            batch_details
        )
    
    def get_all_labels(self) -> np.ndarray:
        """获取所有标签（用于分层采样）"""
        return np.array([item['label'] for item in self.file_list])
    
    def get_sample(self, index: int) -> Tuple[Optional[np.ndarray], int, Dict]:
        """获取单个样本"""
        if index < 0 or index >= len(self.file_list):
            raise IndexError(f"样本索引 {index} 超出范围 (0-{len(self.file_list)-1})")
        
        item = self.file_list[index]
        image, details = self.preprocessor.safe_read_and_preprocess(item['path'])
        
        return image, item['label'], details


class BatchIterator:
    """
    批处理迭代器
    用于特征提取等需要分批处理的场景
    """
    
    def __init__(self,
                 data: np.ndarray,
                 batch_size: int = 32,
                 shuffle: bool = False,
                 labels: Optional[np.ndarray] = None):
        self.data = data
        self.labels = labels
        self.batch_size = batch_size
        self.shuffle = shuffle
        
        self.indices = np.arange(len(data))
        self._batch_index = 0
    
    def __len__(self) -> int:
        return (len(self.data) + self.batch_size - 1) // self.batch_size
    
    def __iter__(self) -> 'BatchIterator':
        self._batch_index = 0
        if self.shuffle:
            np.random.shuffle(self.indices)
        return self
    
    def __next__(self) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        if self._batch_index >= len(self):
            raise StopIteration
        
        start = self._batch_index * self.batch_size
        end = min((self._batch_index + 1) * self.batch_size, len(self.data))
        
        batch_indices = self.indices[start:end]
        
        self._batch_index += 1
        
        if self.labels is not None:
            return self.data[batch_indices], self.labels[batch_indices]
        return self.data[batch_indices], None


def create_preprocessor_from_config(config: Dict) -> EnhancedPreprocessor:
    """从配置字典创建预处理器"""
    from .config import _dict_to_dataclass, PreprocessConfig
    
    preprocess_config = _dict_to_dataclass(config.get('preprocess', {}), PreprocessConfig)
    return EnhancedPreprocessor(preprocess_config)


def create_augmentor_from_config(config: Dict) -> ReproducibleAugmentor:
    """从配置字典创建数据增强器"""
    from .config import _dict_to_dataclass, AugmentationConfig
    
    aug_config = _dict_to_dataclass(config.get('augmentation', {}), AugmentationConfig)
    return ReproducibleAugmentor(aug_config)
