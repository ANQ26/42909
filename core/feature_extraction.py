"""
特征提取模块
优化的SUSAN算子、快速LBP提取器、特征选择器
"""

import cv2
import numpy as np
from typing import Dict, Tuple, List, Optional, Any
from dataclasses import dataclass
from scipy.ndimage import convolve, uniform_filter
from skimage.feature import graycomatrix, graycoprops

from .config import SusanConfig, LBPConfig, FeatureConfig
from .exceptions import (
    SusanDetectionError, LBPError, FeatureExtractionError,
    FeatureSelectionError, handle_exception
)
from .logger import get_logger, log_execution_time, ProgressLogger
from .data_processing import BatchIterator


class OptimizedSusanDetector:
    """
    优化的SUSAN边缘检测器
    速度优化，适配边缘AI硬件
    """
    
    def __init__(self, config: Optional[SusanConfig] = None):
        self.config = config or SusanConfig()
        self.logger = get_logger()
        
        self._init_masks()
        self._precompute_kernel()
    
    def _init_masks(self):
        """初始化圆形掩模"""
        radius = self.config.radius
        size = 2 * radius + 1
        center = radius
        
        self.mask = np.zeros((size, size), dtype=np.bool_)
        self.mask_offsets = []
        
        for y in range(size):
            for x in range(size):
                dist = np.sqrt((y - center) ** 2 + (x - center) ** 2)
                if dist <= radius:
                    self.mask[y, x] = True
                    self.mask_offsets.append((y - center, x - center))
        
        self.max_usan_area = self.mask.sum()
        self.geometry_threshold_value = int(self.config.geometry_threshold * self.max_usan_area)
        
        self.mask_y = np.array([off[0] for off in self.mask_offsets], dtype=np.int32)
        self.mask_x = np.array([off[1] for off in self.mask_offsets], dtype=np.int32)
        
        self.logger.debug(f"SUSAN掩模初始化完成: 半径={radius}, 最大USAN面积={self.max_usan_area}")
    
    def _precompute_kernel(self):
        """预计算用于快速卷积的核"""
        radius = self.config.radius
        size = 2 * radius + 1
        
        self.susan_kernel = np.zeros((size, size), dtype=np.float32)
        self.susan_kernel[self.mask] = 1.0
        self.susan_kernel = self.susan_kernel / self.susan_kernel.sum()
    
    @log_execution_time(level="DEBUG")
    def detect(self, image: np.ndarray,
               return_intermediate: bool = False) -> Tuple[np.ndarray, np.ndarray, Dict]:
        """
        优化的SUSAN边缘检测
        
        Args:
            image: 输入图像
            return_intermediate: 是否返回中间结果
            
        Returns:
            (二值边缘图, 边缘响应图, 中间结果字典)
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        gray = gray.astype(np.float32)
        
        try:
            if self.config.use_adaptive_threshold:
                threshold_map = self._compute_adaptive_threshold_fast(gray)
            else:
                threshold_map = np.full_like(gray, self.config.base_threshold, dtype=np.float32)
            
            usan_area = self._compute_usan_area_fast(gray, threshold_map)
            
            edge_response = self._compute_edge_response(usan_area)
            
            if self.config.nms_enabled:
                edge_response = self._non_maximum_suppression_fast(edge_response)
            
            edge_binary = (edge_response > 0.1).astype(np.uint8) * 255
            
            results = {
                'edge_binary': edge_binary,
                'edge_response': edge_response,
                'usan_area': usan_area,
                'threshold_map': threshold_map
            }
            
            return edge_binary, edge_response, results
            
        except Exception as e:
            raise SusanDetectionError(f"SUSAN检测失败: {e}")
    
    def _compute_adaptive_threshold_fast(self, gray: np.ndarray) -> np.ndarray:
        """快速计算自适应阈值"""
        h, w = gray.shape
        
        local_mean = uniform_filter(gray, size=31, mode='reflect')
        local_var = uniform_filter(gray ** 2, size=31, mode='reflect') - local_mean ** 2
        local_std = np.sqrt(np.maximum(local_var, 0))
        
        base_threshold = self.config.base_threshold
        mean_std = local_std.mean() if local_std.mean() > 0 else 1.0
        adaptive_threshold = base_threshold * (
            1 + self.config.adaptive_ratio * (local_std / mean_std)
        )
        
        return adaptive_threshold
    
    def _compute_usan_area_fast(self, gray: np.ndarray,
                                  threshold_map: np.ndarray) -> np.ndarray:
        """
        快速计算USAN区域面积
        使用向量化操作加速
        """
        h, w = gray.shape
        radius = self.config.radius
        
        padded_gray = np.pad(gray, radius, mode='reflect')
        padded_threshold = np.pad(threshold_map, radius, mode='reflect')
        
        usan_area = np.zeros((h, w), dtype=np.float32)
        
        for dy, dx in self.mask_offsets:
            shifted_gray = padded_gray[radius + dy:radius + dy + h,
                                       radius + dx:radius + dx + w]
            shifted_thresh = padded_threshold[radius + dy:radius + dy + h,
                                              radius + dx:radius + dx + w]
            
            diff = np.abs(shifted_gray - gray)
            in_usan = (diff <= shifted_thresh).astype(np.float32)
            usan_area += in_usan
        
        return usan_area
    
    def _compute_edge_response(self, usan_area: np.ndarray) -> np.ndarray:
        """计算边缘响应"""
        g = self.geometry_threshold_value
        
        edge_response = np.where(
            usan_area < g,
            g - usan_area,
            0.0
        ).astype(np.float32)
        
        max_val = edge_response.max()
        if max_val > 0:
            edge_response = edge_response / max_val
        
        return edge_response
    
    def _non_maximum_suppression_fast(self, edge_response: np.ndarray) -> np.ndarray:
        """快速非极大值抑制"""
        h, w = edge_response.shape
        
        padded = np.pad(edge_response, 1, mode='reflect')
        
        local_max = np.maximum.reduce([
            padded[0:h, 0:w], padded[0:h, 1:w+1], padded[0:h, 2:w+2],
            padded[1:h+1, 0:w], padded[1:h+1, 2:w+2],
            padded[2:h+2, 0:w], padded[2:h+2, 1:w+1], padded[2:h+2, 2:w+2]
        ])
        
        nms_result = np.where(edge_response >= local_max, edge_response, 0.0)
        
        return nms_result
    
    def multi_scale_detect(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """多尺度边缘检测"""
        if not self.config.multi_scale_detection:
            return self.detect(image)[:2]
        
        original_radius = self.config.radius
        original_mask = self.mask.copy()
        original_offsets = self.mask_offsets.copy()
        
        all_responses = []
        
        for scale in self.config.scales:
            self.config.radius = scale
            self._init_masks()
            
            _, response, _ = self.detect(image)
            all_responses.append(response)
        
        self.config.radius = original_radius
        self.mask = original_mask
        self.mask_offsets = original_offsets
        
        fused_response = np.max(all_responses, axis=0)
        fused_binary = (fused_response > 0.1).astype(np.uint8) * 255
        
        return fused_binary, fused_response


class FastLBPExtractor:
    """
    快速LBP纹理特征提取器
    优化计算速度，适配边缘设备
    """
    
    def __init__(self, config: Optional[LBPConfig] = None):
        self.config = config or LBPConfig()
        self.logger = get_logger()
        
        self._init_neighbors()
        self._init_uniform_table()
    
    def _init_neighbors(self):
        """预计算邻域坐标"""
        radius = self.config.radius
        points = self.config.points
        
        angles = 2 * np.pi * np.arange(points) / points
        self.neighbor_offsets = np.stack([
            radius * np.sin(angles),
            radius * np.cos(angles)
        ], axis=1)
        
        self.points = points
        self.radius = radius
    
    def _init_uniform_table(self):
        """初始化统一模式查找表"""
        if not self.config.use_uniform_pattern:
            self.uniform_table = None
            self.num_patterns = 2 ** self.points
            return
        
        self.uniform_table = {}
        label = 0
        max_val = 2 ** self.points
        
        for i in range(max_val):
            binary = format(i, f'0{self.points}b')
            transitions = sum(binary[j] != binary[j+1] for j in range(self.points - 1))
            transitions += binary[0] != binary[-1]
            
            if transitions <= 2:
                self.uniform_table[i] = label
                label += 1
        
        self.non_uniform_label = label
        self.num_patterns = label + 1
        
        self.logger.debug(f"LBP统一模式初始化完成: 模式数={self.num_patterns}")
    
    @log_execution_time(level="DEBUG")
    def extract(self, image: np.ndarray,
                return_map: bool = False) -> Tuple[np.ndarray, Optional[np.ndarray], Dict]:
        """
        快速LBP特征提取
        
        Args:
            image: 输入图像
            return_map: 是否返回LBP图
            
        Returns:
            (特征向量, LBP图, 结果字典)
        """
        try:
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image
            
            gray = gray.astype(np.float32)
            
            lbp_map = self._compute_lbp_fast(gray)
            
            if self.config.use_uniform_pattern and self.uniform_table is not None:
                lbp_map = np.vectorize(lambda x: self.uniform_table.get(x, self.non_uniform_label))(lbp_map)
            
            hist = self._compute_histogram(lbp_map)
            
            results = {
                'histogram': hist,
                'lbp_map': lbp_map if return_map else None,
                'num_patterns': self.num_patterns
            }
            
            if self.config.compute_texture_map:
                texture_map = self._compute_texture_map_fast(lbp_map)
                results['texture_map'] = texture_map
                
                results['texture_stats'] = {
                    'mean': float(texture_map.mean()),
                    'std': float(texture_map.std()),
                    'max': float(texture_map.max())
                }
            
            return hist, lbp_map if return_map else None, results
            
        except Exception as e:
            raise LBPError(f"LBP特征提取失败: {e}")
    
    def _compute_lbp_fast(self, gray: np.ndarray) -> np.ndarray:
        """快速计算LBP"""
        h, w = gray.shape
        radius = self.radius
        
        padded = np.pad(gray, radius, mode='reflect')
        lbp_map = np.zeros((h, w), dtype=np.int32)
        
        for i in range(self.points):
            dy, dx = self.neighbor_offsets[i]
            
            y0 = int(np.floor(dy))
            x0 = int(np.floor(dx))
            y1 = y0 + 1
            x1 = x0 + 1
            
            fy = dy - y0
            fx = dx - x0
            
            y0_clamped = np.clip(y0 + radius, 0, h + 2 * radius - 1)
            y1_clamped = np.clip(y1 + radius, 0, h + 2 * radius - 1)
            x0_clamped = np.clip(x0 + radius, 0, w + 2 * radius - 1)
            x1_clamped = np.clip(x1 + radius, 0, w + 2 * radius - 1)
            
            v00 = padded[y0_clamped:y0_clamped + h, x0_clamped:x0_clamped + w]
            v01 = padded[y0_clamped:y0_clamped + h, x1_clamped:x1_clamped + w]
            v10 = padded[y1_clamped:y1_clamped + h, x0_clamped:x0_clamped + w]
            v11 = padded[y1_clamped:y1_clamped + h, x1_clamped:x1_clamped + w]
            
            interpolated = (
                v00 * (1 - fx) * (1 - fy) +
                v01 * fx * (1 - fy) +
                v10 * (1 - fx) * fy +
                v11 * fx * fy
            )
            
            bit = (interpolated >= gray).astype(np.int32)
            lbp_map += bit * (1 << i)
        
        return lbp_map
    
    def _compute_histogram(self, lbp_map: np.ndarray) -> np.ndarray:
        """计算LBP直方图"""
        bins = self.num_patterns if self.config.use_uniform_pattern else self.config.hist_bins
        
        hist, _ = np.histogram(lbp_map, bins=bins, range=(0, bins))
        
        if self.config.normalize_hist and hist.sum() > 0:
            hist = hist.astype(np.float32) / hist.sum()
        
        return hist
    
    def _compute_texture_map_fast(self, lbp_map: np.ndarray,
                                    window_size: int = 7) -> np.ndarray:
        """快速计算纹理显著性图"""
        h, w = lbp_map.shape
        
        texture_map = np.zeros((h, w), dtype=np.float32)
        
        kernel = np.ones((window_size, window_size), dtype=np.float32)
        kernel /= kernel.sum()
        
        unique_vals = np.unique(lbp_map)
        
        for val in unique_vals:
            binary = (lbp_map == val).astype(np.float32)
            smoothed = convolve(binary, kernel, mode='reflect')
            
            valid = smoothed > 0
            texture_map[valid] -= smoothed[valid] * np.log2(smoothed[valid] + 1e-10)
        
        max_val = texture_map.max()
        if max_val > 0:
            texture_map = texture_map / max_val
        
        return texture_map


class FeatureSelector:
    """
    特征选择器
    支持方差阈值、相关性分析等
    """
    
    def __init__(self, config: Optional[FeatureConfig] = None):
        self.config = config or FeatureConfig()
        self.logger = get_logger()
        
        self.selected_indices: Optional[np.ndarray] = None
        self.feature_variances: Optional[np.ndarray] = None
        self.correlation_matrix: Optional[np.ndarray] = None
        self.pca_transformer = None
        self.is_fitted = False
    
    @log_execution_time(level="DEBUG")
    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> 'FeatureSelector':
        """
        拟合特征选择器
        
        Args:
            X: 特征矩阵 (N_samples, N_features)
            y: 标签（可选）
            
        Returns:
            self
        """
        if not self.config.feature_selection_enabled and not self.config.use_pca:
            self.selected_indices = np.arange(X.shape[1])
            self.is_fitted = True
            return self
        
        n_samples, n_features = X.shape
        self.logger.info(f"开始特征选择，原始特征数: {n_features}")
        
        selected_mask = np.ones(n_features, dtype=np.bool_)
        
        if self.config.feature_selection_enabled:
            if self.config.selection_method in ['variance', 'all']:
                self.feature_variances = np.var(X, axis=0)
                variance_mask = self.feature_variances > self.config.variance_threshold
                selected_mask = selected_mask & variance_mask
                self.logger.info(f"方差阈值过滤后: {np.sum(variance_mask)} 个特征")
            
            if self.config.selection_method in ['correlation', 'all'] and n_features > 1:
                self.correlation_matrix = np.corrcoef(X.T)
                selected_mask = selected_mask & self._remove_correlated_features(
                    X, self.correlation_matrix
                )
        
        self.selected_indices = np.where(selected_mask)[0]
        self.logger.info(f"特征选择后: {len(self.selected_indices)} 个特征")
        
        if self.config.use_pca and len(self.selected_indices) > 1:
            self._fit_pca(X[:, self.selected_indices])
        
        self.is_fitted = True
        return self
    
    def _remove_correlated_features(self, X: np.ndarray,
                                     corr_matrix: np.ndarray) -> np.ndarray:
        """移除高度相关的特征"""
        n_features = X.shape[1]
        keep_mask = np.ones(n_features, dtype=np.bool_)
        
        threshold = self.config.correlation_threshold
        
        for i in range(n_features):
            if not keep_mask[i]:
                continue
            
            high_corr = np.where(np.abs(corr_matrix[i, i+1:]) > threshold)[0] + (i + 1)
            
            for j in high_corr:
                if keep_mask[j]:
                    var_i = np.var(X[:, i])
                    var_j = np.var(X[:, j])
                    
                    if var_j < var_i:
                        keep_mask[j] = False
                    else:
                        keep_mask[i] = False
                        break
        
        removed_count = np.sum(~keep_mask)
        if removed_count > 0:
            self.logger.info(f"相关性分析移除了 {removed_count} 个特征")
        
        return keep_mask
    
    def _fit_pca(self, X: np.ndarray):
        """拟合PCA"""
        try:
            from sklearn.decomposition import PCA
            
            if self.config.pca_components is not None:
                n_components = self.config.pca_components
            else:
                n_components = self.config.pca_variance_ratio
            
            self.pca_transformer = PCA(n_components=n_components)
            self.pca_transformer.fit(X)
            
            self.logger.info(
                f"PCA拟合完成，保留 {self.pca_transformer.n_components_} 个成分，"
                f"解释方差比例: {np.sum(self.pca_transformer.explained_variance_ratio_):.4f}"
            )
            
        except ImportError:
            self.logger.warning("sklearn未安装，跳过PCA")
            self.config.use_pca = False
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        应用特征选择/变换
        
        Args:
            X: 原始特征矩阵
            
        Returns:
            变换后的特征矩阵
        """
        if not self.is_fitted:
            raise FeatureSelectionError("特征选择器未拟合，请先调用fit方法")
        
        if self.selected_indices is not None:
            X_selected = X[:, self.selected_indices]
        else:
            X_selected = X
        
        if self.pca_transformer is not None:
            X_selected = self.pca_transformer.transform(X_selected)
        
        return X_selected
    
    def fit_transform(self, X: np.ndarray,
                       y: Optional[np.ndarray] = None) -> np.ndarray:
        """拟合并变换"""
        self.fit(X, y)
        return self.transform(X)
    
    def get_selected_feature_count(self) -> int:
        """获取选中的特征数量"""
        if self.selected_indices is None:
            return 0
        return len(self.selected_indices)


class IntegratedFeatureExtractor:
    """
    集成特征提取器
    融合SUSAN边缘特征、LBP纹理特征、统计特征
    带完整异常处理和性能优化
    """
    
    def __init__(self,
                 susan_config: Optional[SusanConfig] = None,
                 lbp_config: Optional[LBPConfig] = None,
                 feature_config: Optional[FeatureConfig] = None):
        self.susan_config = susan_config or SusanConfig()
        self.lbp_config = lbp_config or LBPConfig()
        self.feature_config = feature_config or FeatureConfig()
        
        self.logger = get_logger()
        
        self.susan_detector = OptimizedSusanDetector(self.susan_config)
        self.lbp_extractor = FastLBPExtractor(self.lbp_config)
        self.feature_selector = FeatureSelector(self.feature_config)
        
        self.feature_names: List[str] = []
        self._is_fitted = False
    
    @log_execution_time(level="DEBUG")
    def extract_single(self, image: np.ndarray,
                       return_details: bool = False) -> Tuple[np.ndarray, Dict]:
        """
        提取单张图像的特征
        
        Args:
            image: 输入图像
            return_details: 是否返回详细信息
            
        Returns:
            (特征向量, 详细信息字典)
        """
        all_features = []
        details = {}
        
        try:
            if self.feature_config.edge_features_enabled:
                edge_features, edge_details = self._extract_edge_features(image)
                all_features.append(edge_features)
                details['edge'] = edge_details
        except Exception as e:
            handle_exception(e, self.logger, reraise=False)
            details['edge_error'] = str(e)
        
        try:
            if self.feature_config.lbp_features_enabled:
                lbp_features, lbp_details = self._extract_lbp_features(image)
                all_features.append(lbp_features)
                details['lbp'] = lbp_details
        except Exception as e:
            handle_exception(e, self.logger, reraise=False)
            details['lbp_error'] = str(e)
        
        try:
            if self.feature_config.statistical_features_enabled:
                stat_features, stat_details = self._extract_statistical_features(image)
                all_features.append(stat_features)
                details['statistical'] = stat_details
        except Exception as e:
            handle_exception(e, self.logger, reraise=False)
            details['statistical_error'] = str(e)
        
        if not all_features:
            raise FeatureExtractionError(
                "所有特征类型",
                "所有特征提取都失败了，请检查图像或配置"
            )
        
        feature_vector = np.concatenate(all_features).astype(np.float32)
        
        if not self.feature_names:
            self._build_feature_names(len(all_features))
        
        details['feature_dim'] = len(feature_vector)
        
        return feature_vector, details
    
    def _extract_edge_features(self, image: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """提取边缘特征"""
        edge_binary, edge_response, susan_results = self.susan_detector.detect(image)
        
        features = []
        details = {}
        
        features.append(np.sum(edge_binary > 0) / edge_binary.size)
        features.append(np.mean(edge_response))
        features.append(np.std(edge_response))
        features.append(np.max(edge_response))
        
        orientation_hist = self._compute_orientation_histogram(edge_binary, edge_response)
        features.extend(orientation_hist)
        
        length_stats = self._compute_edge_length_stats(edge_binary)
        features.extend([
            length_stats['num_segments'],
            length_stats['mean'],
            length_stats['std'],
            length_stats['max']
        ])
        
        details['edge_density'] = features[0]
        details['num_segments'] = length_stats['num_segments']
        
        return np.array(features, dtype=np.float32), details
    
    def _compute_orientation_histogram(self, edge_binary: np.ndarray,
                                         edge_response: np.ndarray) -> List[float]:
        """计算边缘方向直方图"""
        if np.sum(edge_binary) == 0:
            return [0.0] * self.feature_config.orientation_bins
        
        sobelx = cv2.Sobel(edge_response.astype(np.float32), cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(edge_response.astype(np.float32), cv2.CV_64F, 0, 1, ksize=3)
        
        orientation = np.arctan2(sobely, sobelx)
        
        edge_mask = edge_binary > 0
        edge_orientations = orientation[edge_mask]
        edge_weights = edge_response[edge_mask]
        
        bins = np.linspace(-np.pi, np.pi, self.feature_config.orientation_bins + 1)
        hist, _ = np.histogram(
            edge_orientations,
            bins=bins,
            weights=edge_weights
        )
        
        if hist.sum() > 0:
            hist = hist / hist.sum()
        
        return hist.tolist()
    
    def _compute_edge_length_stats(self, edge_binary: np.ndarray) -> Dict:
        """计算边缘长度统计"""
        if np.sum(edge_binary) == 0:
            return {'num_segments': 0, 'mean': 0, 'std': 0, 'max': 0}
        
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            edge_binary.astype(np.uint8), connectivity=8
        )
        
        if num_labels <= 1:
            return {'num_segments': 0, 'mean': 0, 'std': 0, 'max': 0}
        
        lengths = stats[1:, cv2.CC_STAT_AREA]
        
        return {
            'num_segments': len(lengths),
            'mean': float(np.mean(lengths)),
            'std': float(np.std(lengths)),
            'max': float(np.max(lengths))
        }
    
    def _extract_lbp_features(self, image: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """提取LBP特征"""
        hist, _, lbp_details = self.lbp_extractor.extract(image, return_map=False)
        
        features = hist.tolist()
        
        if 'texture_stats' in lbp_details:
            texture_stats = lbp_details['texture_stats']
            features.extend([
                texture_stats['mean'],
                texture_stats['std'],
                texture_stats['max']
            ])
        
        return np.array(features, dtype=np.float32), lbp_details
    
    def _extract_statistical_features(self, image: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """提取统计特征"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        gray = gray.astype(np.float32)
        
        features = []
        details = {}
        
        features.append(np.mean(gray))
        features.append(np.std(gray))
        features.append(np.var(gray))
        features.append(np.min(gray))
        features.append(np.max(gray))
        features.append(np.median(gray))
        
        flat_gray = gray.flatten()
        from scipy.stats import skew, kurtosis
        features.append(float(skew(flat_gray)))
        features.append(float(kurtosis(flat_gray)))
        
        if self.feature_config.glcm_enabled:
            glcm_features = self._extract_glcm_features(gray)
            features.extend(glcm_features)
            details['glcm_available'] = True
        
        hist_features = self._extract_histogram_features(gray)
        features.extend(hist_features)
        
        return np.array(features, dtype=np.float32), details
    
    def _extract_glcm_features(self, gray: np.ndarray) -> List[float]:
        """提取灰度共生矩阵特征"""
        gray_8bit = ((gray - gray.min()) / (gray.max() - gray.min() + 1e-10) * 255).astype(np.uint8)
        
        distances = self.feature_config.glcm_distances
        angles = self.feature_config.glcm_angles
        
        try:
            glcm = graycomatrix(
                gray_8bit,
                distances=distances,
                angles=angles,
                levels=256,
                symmetric=True,
                normed=True
            )
            
            features = []
            props = ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation', 'ASM']
            
            for prop in props:
                values = graycoprops(glcm, prop)
                features.extend([
                    float(np.mean(values)),
                    float(np.std(values)),
                    float(np.max(values))
                ])
            
            return features
            
        except Exception as e:
            self.logger.warning(f"GLCM特征提取失败: {e}")
            return [0.0] * 18
    
    def _extract_histogram_features(self, gray: np.ndarray) -> List[float]:
        """提取直方图特征"""
        hist, _ = np.histogram(gray.flatten(), bins=32, range=(0, 256))
        hist = hist.astype(np.float32)
        if hist.sum() > 0:
            hist = hist / hist.sum()
        return hist.tolist()
    
    def _build_feature_names(self, n_feature_groups: int):
        """构建特征名称列表"""
        names = []
        
        if self.feature_config.edge_features_enabled:
            names.extend([
                'edge_density', 'response_mean', 'response_std', 'response_max'
            ])
            names.extend([f'orientation_{i}' for i in range(self.feature_config.orientation_bins)])
            names.extend(['num_segments', 'length_mean', 'length_std', 'length_max'])
        
        if self.feature_config.lbp_features_enabled:
            n_lbp_bins = self.lbp_config.hist_bins if not self.lbp_config.use_uniform_pattern else self.lbp_extractor.num_patterns
            names.extend([f'lbp_hist_{i}' for i in range(n_lbp_bins)])
            names.extend(['texture_mean', 'texture_std', 'texture_max'])
        
        if self.feature_config.statistical_features_enabled:
            names.extend([
                'intensity_mean', 'intensity_std', 'intensity_var',
                'intensity_min', 'intensity_max', 'intensity_median',
                'intensity_skew', 'intensity_kurtosis'
            ])
            
            if self.feature_config.glcm_enabled:
                glcm_props = ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation', 'ASM']
                for prop in glcm_props:
                    names.extend([f'glcm_{prop}_mean', f'glcm_{prop}_std', f'glcm_{prop}_max'])
            
            names.extend([f'hist_bin_{i}' for i in range(32)])
        
        self.feature_names = names
    
    @log_execution_time(level="INFO")
    def extract_batch(self, images: np.ndarray,
                       batch_size: int = 32,
                       use_selector: bool = True) -> Tuple[np.ndarray, List[Dict]]:
        """
        批量提取特征
        
        Args:
            images: 图像数组 (N, H, W, C) 或 (N, H, W)
            batch_size: 批次大小
            use_selector: 是否使用特征选择器
            
        Returns:
            (特征矩阵, 详细信息列表)
        """
        n_samples = len(images)
        self.logger.info(f"开始批量提取特征，样本数: {n_samples}")
        
        all_features = []
        all_details = []
        
        progress = ProgressLogger(
            total=n_samples,
            logger=self.logger,
            task_name="特征提取",
            log_interval=20
        )
        
        error_count = 0
        
        for i in range(n_samples):
            progress.update()
            
            try:
                features, details = self.extract_single(images[i])
                all_features.append(features)
                all_details.append(details)
            except Exception as e:
                handle_exception(e, self.logger, reraise=False)
                error_count += 1
                
                if all_features:
                    all_features.append(np.zeros_like(all_features[0]))
                all_details.append({'error': str(e)})
        
        progress.complete()
        
        if error_count > 0:
            self.logger.warning(f"特征提取过程中遇到 {error_count} 个错误")
        
        feature_matrix = np.array(all_features, dtype=np.float32)
        
        if use_selector and self.feature_selector.is_fitted:
            self.logger.info(f"应用特征选择，原始维度: {feature_matrix.shape[1]}")
            feature_matrix = self.feature_selector.transform(feature_matrix)
            self.logger.info(f"特征选择后维度: {feature_matrix.shape[1]}")
        
        return feature_matrix, all_details
    
    def fit_selector(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        """拟合特征选择器"""
        self.feature_selector.fit(X, y)
        self._is_fitted = True
        return self


def create_feature_extractor_from_config(config: Dict) -> IntegratedFeatureExtractor:
    """从配置字典创建集成特征提取器"""
    from .config import _dict_to_dataclass, SusanConfig, LBPConfig, FeatureConfig
    
    susan_config = _dict_to_dataclass(config.get('susan', {}), SusanConfig)
    lbp_config = _dict_to_dataclass(config.get('lbp', {}), LBPConfig)
    feature_config = _dict_to_dataclass(config.get('feature', {}), FeatureConfig)
    
    return IntegratedFeatureExtractor(susan_config, lbp_config, feature_config)
