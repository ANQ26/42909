import cv2
import numpy as np
from typing import Tuple, Optional, Dict
from dataclasses import dataclass
from scipy.ndimage import convolve, generic_filter


@dataclass
class SUSANConfig:
    radius: int = 5
    threshold: int = 27
    adaptive_ratio: float = 0.15
    geometry_threshold: float = 0.75
    lbp_weight: float = 0.3
    lbp_radius: int = 2
    lbp_points: int = 16
    illumination_compensation: bool = True


class LBPTextureAnalyzer:
    """LBP纹理特征分析器，用于辅助SUSAN边缘检测"""
    
    def __init__(self, radius: int = 2, points: int = 16):
        self.radius = radius
        self.points = points
        self._generate_lbp_lookup()
    
    def _generate_lbp_lookup(self):
        """生成LBP查找表，用于统一模式"""
        self.uniform_table = {}
        label = 0
        for i in range(256):
            binary = np.binary_repr(i, width=8)
            transitions = sum(binary[j] != binary[j+1] for j in range(7))
            transitions += binary[0] != binary[-1]
            if transitions <= 2:
                self.uniform_table[i] = label
                label += 1
            else:
                self.uniform_table[i] = label
        self.num_patterns = label + 1
    
    def _get_circular_neighbors(self, shape: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
        """获取圆形邻域坐标"""
        h, w = shape
        y, x = np.mgrid[0:h, 0:w]
        
        neighbors_x = []
        neighbors_y = []
        
        for i in range(self.points):
            angle = 2 * np.pi * i / self.points
            nx = x + self.radius * np.cos(angle)
            ny = y + self.radius * np.sin(angle)
            neighbors_x.append(nx)
            neighbors_y.append(ny)
        
        return np.array(neighbors_y), np.array(neighbors_x)
    
    def compute_lbp(self, image: np.ndarray) -> np.ndarray:
        """
        计算LBP纹理特征图
        
        Args:
            image: 灰度图像 (H, W)
            
        Returns:
            LBP特征图
        """
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        image = image.astype(np.float32)
        h, w = image.shape
        
        neighbors_y, neighbors_x = self._get_circular_neighbors(image.shape)
        
        lbp_map = np.zeros_like(image, dtype=np.int32)
        
        for i in range(self.points):
            ny = neighbors_y[i]
            nx = neighbors_x[i]
            
            y0 = np.floor(ny).astype(np.int32)
            x0 = np.floor(nx).astype(np.int32)
            y1 = y0 + 1
            x1 = x0 + 1
            
            y0 = np.clip(y0, 0, h - 1)
            y1 = np.clip(y1, 0, h - 1)
            x0 = np.clip(x0, 0, w - 1)
            x1 = np.clip(x1, 0, w - 1)
            
            fy = ny - y0
            fx = nx - x0
            
            v00 = image[y0, x0]
            v01 = image[y0, x1]
            v10 = image[y1, x0]
            v11 = image[y1, x1]
            
            interpolated = (v00 * (1 - fx) * (1 - fy) +
                           v01 * fx * (1 - fy) +
                           v10 * (1 - fx) * fy +
                           v11 * fx * fy)
            
            bit = (interpolated >= image).astype(np.int32)
            lbp_map += bit * (1 << i)
        
        return lbp_map
    
    def compute_uniform_lbp(self, image: np.ndarray) -> np.ndarray:
        """计算统一模式LBP，减少特征维度"""
        lbp_map = self.compute_lbp(image)
        uniform_lbp = np.vectorize(self.uniform_table.get)(lbp_map)
        return uniform_lbp.astype(np.int32)
    
    def compute_lbp_histogram(self, image: np.ndarray, 
                               bins: int = 256,
                               normalize: bool = True) -> np.ndarray:
        """计算LBP直方图特征"""
        lbp_map = self.compute_lbp(image)
        
        if self.num_patterns < 256:
            lbp_map = self.compute_uniform_lbp(image)
            bins = self.num_patterns
        
        hist, _ = np.histogram(lbp_map, bins=bins, range=(0, bins))
        
        if normalize:
            hist = hist.astype(np.float32)
            hist /= hist.sum() + 1e-10
        
        return hist
    
    def compute_texture_map(self, image: np.ndarray) -> np.ndarray:
        """
        计算纹理显著性图，用于增强SUSAN边缘检测
        
        Args:
            image: 输入图像
            
        Returns:
            纹理显著性图，值越高表示纹理越丰富
        """
        lbp_map = self.compute_lbp(image)
        
        h, w = lbp_map.shape
        texture_map = np.zeros((h, w), dtype=np.float32)
        
        kernel_size = self.radius * 2 + 1
        padded = np.pad(lbp_map, kernel_size // 2, mode='reflect')
        
        for y in range(h):
            for x in range(w):
                window = padded[y:y + kernel_size, x:x + kernel_size]
                unique, counts = np.unique(window, return_counts=True)
                entropy = -np.sum((counts / counts.sum()) * np.log2(counts / counts.sum() + 1e-10))
                texture_map[y, x] = entropy
        
        texture_map = (texture_map - texture_map.min()) / (texture_map.max() - texture_map.min() + 1e-10)
        
        return texture_map


class ImprovedSUSAN:
    """
    改进型SUSAN算子，融合LBP纹理特征
    解决传统SUSAN依赖经验阈值、光照适应性差的问题
    """
    
    def __init__(self, config: Optional[SUSANConfig] = None):
        self.config = config or SUSANConfig()
        self.lbp_analyzer = LBPTextureAnalyzer(
            radius=self.config.lbp_radius,
            points=self.config.lbp_points
        )
        self._generate_circular_mask()
    
    def _generate_circular_mask(self):
        """生成SUSAN圆形掩模"""
        radius = self.config.radius
        size = 2 * radius + 1
        center = radius
        
        self.mask = np.zeros((size, size), dtype=np.bool_)
        self.mask_indices = []
        
        for y in range(size):
            for x in range(size):
                dist = np.sqrt((y - center) ** 2 + (x - center) ** 2)
                if dist <= radius:
                    self.mask[y, x] = True
                    self.mask_indices.append((y - center, x - center))
        
        self.max_usan_area = self.mask.sum()
        self.geometry_threshold_value = int(self.config.geometry_threshold * self.max_usan_area)
    
    def _compute_adaptive_threshold(self, image: np.ndarray, 
                                     local_window: int = 31) -> np.ndarray:
        """
        计算自适应阈值，解决经验阈值问题
        
        Args:
            image: 灰度图像
            local_window: 局部窗口大小
            
        Returns:
            每个像素的自适应阈值
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        gray = gray.astype(np.float32)
        
        local_mean = cv2.boxFilter(gray, -1, (local_window, local_window),
                                   normalize=True)
        local_std = cv2.boxFilter((gray - local_mean) ** 2, -1,
                                   (local_window, local_window), normalize=True)
        local_std = np.sqrt(local_std)
        
        base_threshold = self.config.threshold
        adaptive_threshold = base_threshold * (1 + self.config.adaptive_ratio * 
                                               (local_std / (local_std.mean() + 1e-10)))
        
        return adaptive_threshold
    
    def _compute_usan_area(self, image: np.ndarray, 
                           threshold_map: np.ndarray,
                           texture_map: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        计算USAN区域面积
        
        Args:
            image: 灰度图像
            threshold_map: 自适应阈值图
            texture_map: LBP纹理显著性图（可选）
            
        Returns:
            USAN面积图和边缘响应图
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        gray = gray.astype(np.float32)
        h, w = gray.shape
        
        radius = self.config.radius
        padded_gray = np.pad(gray, radius, mode='reflect')
        padded_threshold = np.pad(threshold_map, radius, mode='reflect')
        
        if texture_map is not None:
            padded_texture = np.pad(texture_map, radius, mode='reflect')
        else:
            padded_texture = None
        
        usan_area = np.zeros((h, w), dtype=np.float32)
        
        for dy, dx in self.mask_indices:
            shifted_gray = padded_gray[radius + dy:radius + dy + h, 
                                       radius + dx:radius + dx + w]
            shifted_threshold = padded_threshold[radius + dy:radius + dy + h,
                                                 radius + dx:radius + dx + w]
            
            if texture_map is not None and padded_texture is not None:
                shifted_texture = padded_texture[radius + dy:radius + dy + h,
                                                 radius + dx:radius + dx + w]
                effective_threshold = shifted_threshold * (
                    1 + self.config.lbp_weight * shifted_texture
                )
            else:
                effective_threshold = shifted_threshold
            
            diff = np.abs(shifted_gray - gray)
            in_usan = (diff <= effective_threshold).astype(np.float32)
            usan_area += in_usan
        
        return usan_area
    
    def _compute_edge_response(self, usan_area: np.ndarray) -> np.ndarray:
        """
        计算边缘响应
        
        Args:
            usan_area: USAN面积图
            
        Returns:
            边缘响应图
        """
        g = self.geometry_threshold_value
        
        edge_response = np.where(
            usan_area < g,
            g - usan_area,
            0
        )
        
        edge_response = edge_response.astype(np.float32)
        if edge_response.max() > 0:
            edge_response = edge_response / edge_response.max()
        
        return edge_response
    
    def _non_maximum_suppression(self, edge_response: np.ndarray) -> np.ndarray:
        """
        非极大值抑制，细化边缘
        
        Args:
            edge_response: 边缘响应图
            
        Returns:
            细化后的边缘图
        """
        h, w = edge_response.shape
        padded = np.pad(edge_response, 1, mode='reflect')
        
        nms_result = np.zeros_like(edge_response, dtype=np.float32)
        
        for y in range(h):
            for x in range(w):
                center = padded[y + 1, x + 1]
                neighbors = padded[y:y + 3, x:x + 3]
                
                if center >= neighbors.max():
                    nms_result[y, x] = center
        
        return nms_result
    
    def detect_edges(self, image: np.ndarray, 
                     use_lbp: bool = True,
                     use_adaptive_threshold: bool = True) -> Tuple[np.ndarray, np.ndarray, Dict]:
        """
        边缘检测主函数
        
        Args:
            image: 输入图像
            use_lbp: 是否使用LBP纹理特征融合
            use_adaptive_threshold: 是否使用自适应阈值
            
        Returns:
            (边缘二值图, 边缘响应图, 中间结果字典)
        """
        results = {}
        
        if use_adaptive_threshold:
            threshold_map = self._compute_adaptive_threshold(image)
            results['threshold_map'] = threshold_map
        else:
            h, w = image.shape[:2]
            threshold_map = np.full((h, w), self.config.threshold, dtype=np.float32)
            results['threshold_map'] = threshold_map
        
        if use_lbp:
            texture_map = self.lbp_analyzer.compute_texture_map(image)
            results['texture_map'] = texture_map
        else:
            texture_map = None
        
        usan_area = self._compute_usan_area(image, threshold_map, texture_map)
        results['usan_area'] = usan_area
        
        edge_response = self._compute_edge_response(usan_area)
        results['edge_response'] = edge_response
        
        edge_response = self._non_maximum_suppression(edge_response)
        
        threshold_value = 0.1
        edge_binary = (edge_response > threshold_value).astype(np.uint8) * 255
        
        results['edge_binary'] = edge_binary
        
        return edge_binary, edge_response, results
    
    def detect_with_multi_scale(self, image: np.ndarray,
                                scales: list = [3, 5, 7]) -> Tuple[np.ndarray, np.ndarray]:
        """
        多尺度边缘检测，提高对不同大小缺陷的检测能力
        
        Args:
            image: 输入图像
            scales: 不同的尺度（半径）
            
        Returns:
            融合后的边缘图和响应图
        """
        original_radius = self.config.radius
        
        all_responses = []
        
        for scale in scales:
            self.config.radius = scale
            self._generate_circular_mask()
            
            _, response, _ = self.detect_edges(image)
            all_responses.append(response)
        
        self.config.radius = original_radius
        self._generate_circular_mask()
        
        fused_response = np.max(all_responses, axis=0)
        fused_binary = (fused_response > 0.1).astype(np.uint8) * 255
        
        return fused_binary, fused_response
    
    def get_edge_features(self, image: np.ndarray) -> Dict:
        """
        从SUSAN边缘检测结果中提取特征
        
        Args:
            image: 输入图像
            
        Returns:
            边缘特征字典
        """
        edge_binary, edge_response, results = self.detect_edges(image)
        
        features = {}
        
        features['edge_density'] = np.sum(edge_binary > 0) / edge_binary.size
        
        features['edge_response_mean'] = np.mean(edge_response)
        features['edge_response_std'] = np.std(edge_response)
        features['edge_response_max'] = np.max(edge_response)
        
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            edge_binary.astype(np.uint8), connectivity=8
        )
        
        if num_labels > 1:
            edge_areas = stats[1:, cv2.CC_STAT_AREA]
            features['num_edges'] = len(edge_areas)
            features['edge_area_mean'] = np.mean(edge_areas)
            features['edge_area_std'] = np.std(edge_areas)
            features['edge_area_max'] = np.max(edge_areas)
        else:
            features['num_edges'] = 0
            features['edge_area_mean'] = 0
            features['edge_area_std'] = 0
            features['edge_area_max'] = 0
        
        if 'texture_map' in results:
            texture_map = results['texture_map']
            features['texture_mean'] = np.mean(texture_map)
            features['texture_std'] = np.std(texture_map)
            features['texture_max'] = np.max(texture_map)
        
        return features
