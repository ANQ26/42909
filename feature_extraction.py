import cv2
import numpy as np
from typing import Dict, Tuple, List, Optional
from dataclasses import dataclass
from skimage.feature import graycomatrix, graycoprops
from scipy.stats import skew, kurtosis

from improved_susan import ImprovedSUSAN, LBPTextureAnalyzer, SUSANConfig


@dataclass
class FeatureConfig:
    edge_features_enabled: bool = True
    lbp_features_enabled: bool = True
    statistical_features_enabled: bool = True
    orientation_bins: int = 16
    lbp_hist_bins: int = 256
    lbp_normalize: bool = True
    glcm_distances: List[int] = None
    glcm_angles: List[float] = None
    
    def __post_init__(self):
        if self.glcm_distances is None:
            self.glcm_distances = [1, 2]
        if self.glcm_angles is None:
            self.glcm_angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]


class EdgeFeatureExtractor:
    """边缘特征提取器"""
    
    def __init__(self, orientation_bins: int = 16):
        self.orientation_bins = orientation_bins
    
    def extract(self, edge_binary: np.ndarray, 
                edge_response: np.ndarray) -> Dict:
        """
        从边缘图中提取特征
        
        Args:
            edge_binary: 二值边缘图
            edge_response: 边缘响应图
            
        Returns:
            边缘特征字典
        """
        features = {}
        
        features['edge_density'] = np.sum(edge_binary > 0) / edge_binary.size
        
        features['response_mean'] = np.mean(edge_response)
        features['response_std'] = np.std(edge_response)
        features['response_max'] = np.max(edge_response)
        features['response_median'] = np.median(edge_response)
        
        orientation_hist = self._compute_orientation_histogram(edge_binary)
        for i, val in enumerate(orientation_hist):
            features[f'orientation_bin_{i}'] = val
        
        length_features = self._compute_edge_length_stats(edge_binary)
        features.update(length_features)
        
        gradient_features = self._compute_gradient_features(edge_binary, edge_response)
        features.update(gradient_features)
        
        return features
    
    def _compute_orientation_histogram(self, edge_binary: np.ndarray) -> np.ndarray:
        """计算边缘方向直方图"""
        if edge_binary.dtype != np.uint8:
            edge_binary = (edge_binary > 0).astype(np.uint8)
        
        sobelx = cv2.Sobel(edge_binary, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(edge_binary, cv2.CV_64F, 0, 1, ksize=3)
        
        magnitude = np.sqrt(sobelx ** 2 + sobely ** 2)
        orientation = np.arctan2(sobely, sobelx)
        
        edge_mask = edge_binary > 0
        edge_orientations = orientation[edge_mask]
        edge_magnitudes = magnitude[edge_mask]
        
        if len(edge_orientations) == 0:
            return np.zeros(self.orientation_bins)
        
        bins = np.linspace(-np.pi, np.pi, self.orientation_bins + 1)
        hist, _ = np.histogram(
            edge_orientations, 
            bins=bins, 
            weights=edge_magnitudes
        )
        
        if hist.sum() > 0:
            hist = hist / hist.sum()
        
        return hist
    
    def _compute_edge_length_stats(self, edge_binary: np.ndarray) -> Dict:
        """计算边缘长度统计特征"""
        if edge_binary.dtype != np.uint8:
            edge_binary = (edge_binary > 0).astype(np.uint8)
        
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            edge_binary, connectivity=8
        )
        
        features = {}
        
        if num_labels > 1:
            lengths = stats[1:, cv2.CC_STAT_AREA]
            
            features['num_segments'] = len(lengths)
            features['length_mean'] = np.mean(lengths)
            features['length_std'] = np.std(lengths)
            features['length_min'] = np.min(lengths)
            features['length_max'] = np.max(lengths)
            features['length_median'] = np.median(lengths)
            features['length_skew'] = skew(lengths) if len(lengths) > 2 else 0
            features['length_kurtosis'] = kurtosis(lengths) if len(lengths) > 3 else 0
            features['total_edge_length'] = np.sum(lengths)
        else:
            features['num_segments'] = 0
            features['length_mean'] = 0
            features['length_std'] = 0
            features['length_min'] = 0
            features['length_max'] = 0
            features['length_median'] = 0
            features['length_skew'] = 0
            features['length_kurtosis'] = 0
            features['total_edge_length'] = 0
        
        return features
    
    def _compute_gradient_features(self, edge_binary: np.ndarray,
                                    edge_response: np.ndarray) -> Dict:
        """计算梯度相关特征"""
        features = {}
        
        sobelx = cv2.Sobel(edge_response, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(edge_response, cv2.CV_64F, 0, 1, ksize=3)
        
        magnitude = np.sqrt(sobelx ** 2 + sobely ** 2)
        
        edge_mask = edge_binary > 0
        
        if np.any(edge_mask):
            features['gradient_mean'] = np.mean(magnitude[edge_mask])
            features['gradient_std'] = np.std(magnitude[edge_mask])
            features['gradient_max'] = np.max(magnitude[edge_mask])
        else:
            features['gradient_mean'] = 0
            features['gradient_std'] = 0
            features['gradient_max'] = 0
        
        return features


class LBPFeatureExtractor:
    """LBP纹理特征提取器"""
    
    def __init__(self, radius: int = 2, points: int = 16,
                 hist_bins: int = 256, normalize: bool = True):
        self.lbp_analyzer = LBPTextureAnalyzer(radius=radius, points=points)
        self.hist_bins = hist_bins
        self.normalize = normalize
    
    def extract(self, image: np.ndarray) -> Dict:
        """
        提取LBP纹理特征
        
        Args:
            image: 输入图像
            
        Returns:
            LBP特征字典
        """
        features = {}
        
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        lbp_map = self.lbp_analyzer.compute_lbp(gray)
        
        hist = self._compute_lbp_histogram(lbp_map)
        for i, val in enumerate(hist):
            features[f'lbp_hist_{i}'] = val
        
        statistical_features = self._compute_lbp_statistics(lbp_map)
        features.update(statistical_features)
        
        texture_map = self.lbp_analyzer.compute_texture_map(gray)
        features['texture_mean'] = np.mean(texture_map)
        features['texture_std'] = np.std(texture_map)
        features['texture_max'] = np.max(texture_map)
        features['texture_median'] = np.median(texture_map)
        
        return features
    
    def _compute_lbp_histogram(self, lbp_map: np.ndarray) -> np.ndarray:
        """计算LBP直方图"""
        hist, _ = np.histogram(lbp_map, bins=self.hist_bins, range=(0, self.hist_bins))
        
        if self.normalize and hist.sum() > 0:
            hist = hist.astype(np.float32) / hist.sum()
        
        return hist
    
    def _compute_lbp_statistics(self, lbp_map: np.ndarray) -> Dict:
        """计算LBP统计特征"""
        features = {}
        
        features['lbp_mean'] = np.mean(lbp_map)
        features['lbp_std'] = np.std(lbp_map)
        features['lbp_min'] = np.min(lbp_map)
        features['lbp_max'] = np.max(lbp_map)
        features['lbp_median'] = np.median(lbp_map)
        
        flat_lbp = lbp_map.flatten()
        features['lbp_skew'] = skew(flat_lbp)
        features['lbp_kurtosis'] = kurtosis(flat_lbp)
        
        return features


class StatisticalFeatureExtractor:
    """统计特征提取器（包括灰度共生矩阵GLCM）"""
    
    def __init__(self, distances: List[int] = None, angles: List[float] = None):
        self.distances = distances or [1, 2]
        self.angles = angles or [0, np.pi/4, np.pi/2, 3*np.pi/4]
    
    def extract(self, image: np.ndarray) -> Dict:
        """
        提取统计特征
        
        Args:
            image: 输入图像
            
        Returns:
            统计特征字典
        """
        features = {}
        
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        intensity_features = self._compute_intensity_statistics(gray)
        features.update(intensity_features)
        
        glcm_features = self._compute_glcm_features(gray)
        features.update(glcm_features)
        
        histogram_features = self._compute_histogram_features(gray)
        features.update(histogram_features)
        
        return features
    
    def _compute_intensity_statistics(self, gray: np.ndarray) -> Dict:
        """计算灰度强度统计特征"""
        features = {}
        
        features['intensity_mean'] = np.mean(gray)
        features['intensity_std'] = np.std(gray)
        features['intensity_var'] = np.var(gray)
        features['intensity_min'] = np.min(gray)
        features['intensity_max'] = np.max(gray)
        features['intensity_range'] = np.max(gray) - np.min(gray)
        features['intensity_median'] = np.median(gray)
        
        flat_gray = gray.flatten()
        features['intensity_skew'] = skew(flat_gray)
        features['intensity_kurtosis'] = kurtosis(flat_gray)
        
        features['energy'] = np.sum((gray.astype(np.float32) / 255.0) ** 2)
        features['entropy'] = self._compute_entropy(gray)
        
        return features
    
    def _compute_entropy(self, gray: np.ndarray) -> float:
        """计算图像熵"""
        hist, _ = np.histogram(gray.flatten(), bins=256, range=(0, 256), density=True)
        hist = hist[hist > 0]
        return -np.sum(hist * np.log2(hist))
    
    def _compute_glcm_features(self, gray: np.ndarray) -> Dict:
        """计算灰度共生矩阵特征"""
        features = {}
        
        gray_8bit = (gray / gray.max() * 255).astype(np.uint8) if gray.max() > 0 else gray.astype(np.uint8)
        
        glcm = graycomatrix(
            gray_8bit,
            distances=self.distances,
            angles=self.angles,
            levels=256,
            symmetric=True,
            normed=True
        )
        
        properties = ['contrast', 'dissimilarity', 'homogeneity', 
                     'energy', 'correlation', 'ASM']
        
        for prop in properties:
            values = graycoprops(glcm, prop)
            
            features[f'glcm_{prop}_mean'] = np.mean(values)
            features[f'glcm_{prop}_std'] = np.std(values)
            features[f'glcm_{prop}_max'] = np.max(values)
        
        return features
    
    def _compute_histogram_features(self, gray: np.ndarray) -> Dict:
        """计算直方图特征"""
        features = {}
        
        hist, _ = np.histogram(gray.flatten(), bins=32, range=(0, 256))
        hist = hist.astype(np.float32)
        if hist.sum() > 0:
            hist = hist / hist.sum()
        
        for i, val in enumerate(hist):
            features[f'hist_bin_{i}'] = val
        
        return features


class CombinedFeatureExtractor:
    """组合特征提取器，融合边缘、LBP和统计特征"""
    
    def __init__(self, config: Optional[FeatureConfig] = None,
                 susan_config: Optional[SUSANConfig] = None):
        self.config = config or FeatureConfig()
        self.susan_detector = ImprovedSUSAN(susan_config)
        
        susan_cfg = susan_config or SUSANConfig()
        
        if self.config.edge_features_enabled:
            self.edge_extractor = EdgeFeatureExtractor(
                orientation_bins=self.config.orientation_bins
            )
        
        if self.config.lbp_features_enabled:
            self.lbp_extractor = LBPFeatureExtractor(
                radius=susan_cfg.lbp_radius,
                points=susan_cfg.lbp_points,
                hist_bins=self.config.lbp_hist_bins,
                normalize=self.config.lbp_normalize
            )
        
        if self.config.statistical_features_enabled:
            self.stat_extractor = StatisticalFeatureExtractor(
                distances=self.config.glcm_distances,
                angles=self.config.glcm_angles
            )
        
        self.feature_names = []
    
    def extract(self, image: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """
        提取所有特征
        
        Args:
            image: 输入图像
            
        Returns:
            (特征向量, 特征字典)
        """
        all_features = {}
        
        if self.config.edge_features_enabled:
            edge_binary, edge_response, _ = self.susan_detector.detect_edges(image)
            edge_features = self.edge_extractor.extract(edge_binary, edge_response)
            all_features.update(edge_features)
        
        if self.config.lbp_features_enabled:
            lbp_features = self.lbp_extractor.extract(image)
            all_features.update(lbp_features)
        
        if self.config.statistical_features_enabled:
            stat_features = self.stat_extractor.extract(image)
            all_features.update(stat_features)
        
        feature_vector = np.array(list(all_features.values()), dtype=np.float32)
        
        if not self.feature_names:
            self.feature_names = list(all_features.keys())
        
        return feature_vector, all_features
    
    def extract_batch(self, images: np.ndarray) -> np.ndarray:
        """
        批量提取特征
        
        Args:
            images: 图像批次 (N, H, W, C) 或 (N, H, W)
            
        Returns:
            特征矩阵 (N, M)
        """
        features_list = []
        
        for i in range(images.shape[0]):
            image = images[i]
            feature_vector, _ = self.extract(image)
            features_list.append(feature_vector)
        
        return np.array(features_list)
    
    def get_feature_names(self) -> List[str]:
        """获取特征名称列表"""
        return self.feature_names


def create_feature_extractor_from_config(config: Dict) -> CombinedFeatureExtractor:
    """从配置创建特征提取器"""
    feature_config_dict = config.get('feature', {})
    susan_config_dict = config.get('susan', {})
    
    feature_config = FeatureConfig(
        edge_features_enabled=feature_config_dict.get('edge_features', {}).get('enabled', True),
        lbp_features_enabled=feature_config_dict.get('lbp_features', {}).get('enabled', True),
        statistical_features_enabled=feature_config_dict.get('statistical_features', {}).get('enabled', True),
        orientation_bins=feature_config_dict.get('edge_features', {}).get('orientation_bins', 16),
        lbp_hist_bins=feature_config_dict.get('lbp_features', {}).get('hist_bins', 256),
        lbp_normalize=feature_config_dict.get('lbp_features', {}).get('normalize', True),
        glcm_distances=feature_config_dict.get('statistical_features', {}).get('glcm_distances', [1, 2]),
        glcm_angles=feature_config_dict.get('statistical_features', {}).get('glcm_angles', 
                                                                              [0, np.pi/4, np.pi/2, 3*np.pi/4])
    )
    
    susan_config = SUSANConfig(
        radius=susan_config_dict.get('radius', 5),
        threshold=susan_config_dict.get('threshold', 27),
        adaptive_ratio=susan_config_dict.get('adaptive_ratio', 0.15),
        geometry_threshold=susan_config_dict.get('geometry_threshold', 0.75),
        lbp_weight=susan_config_dict.get('lbp_weight', 0.3),
        lbp_radius=susan_config_dict.get('lbp_radius', 2),
        lbp_points=susan_config_dict.get('lbp_points', 16)
    )
    
    return CombinedFeatureExtractor(feature_config, susan_config)
