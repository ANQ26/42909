"""
配置管理模块
支持动态配置、工件适配配置
"""

import os
import yaml
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass, field, asdict
from copy import deepcopy
import json


@dataclass
class PreprocessConfig:
    """预处理配置"""
    image_size: Tuple[int, int] = (512, 512)
    interpolation: str = 'bilinear'
    illumination_compensation: bool = True
    illumination_method: str = 'clahe'
    clahe_clip_limit: float = 2.0
    clahe_grid_size: Tuple[int, int] = (8, 8)
    gamma_value: float = 1.0
    normalize: bool = True
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
    denoise: bool = False
    denoise_kernel_size: int = 3


@dataclass
class SusanConfig:
    """改进型SUSAN算子配置"""
    radius: int = 5
    base_threshold: int = 27
    adaptive_ratio: float = 0.15
    geometry_threshold: float = 0.75
    lbp_weight: float = 0.3
    use_adaptive_threshold: bool = True
    multi_scale_detection: bool = True
    scales: List[int] = field(default_factory=lambda: [3, 5, 7])
    nms_enabled: bool = True


@dataclass
class LBPConfig:
    """LBP纹理提取配置"""
    radius: int = 2
    points: int = 16
    use_uniform_pattern: bool = True
    hist_bins: int = 256
    normalize_hist: bool = True
    compute_texture_map: bool = True


@dataclass
class FeatureConfig:
    """特征提取配置"""
    edge_features_enabled: bool = True
    lbp_features_enabled: bool = True
    statistical_features_enabled: bool = True
    glcm_enabled: bool = True
    
    orientation_bins: int = 16
    glcm_distances: List[int] = field(default_factory=lambda: [1, 2])
    glcm_angles: List[float] = field(default_factory=lambda: [0.0, 0.785, 1.571, 2.356])
    
    feature_selection_enabled: bool = True
    selection_method: str = 'variance'
    variance_threshold: float = 1e-5
    correlation_threshold: float = 0.95
    
    use_pca: bool = False
    pca_components: Optional[int] = None
    pca_variance_ratio: float = 0.95


@dataclass
class LightGBMConfig:
    """LightGBM配置"""
    objective: str = 'multiclass'
    num_class: int = 3
    learning_rate: float = 0.05
    n_estimators: int = 200
    max_depth: int = 7
    num_leaves: int = 31
    min_data_in_leaf: int = 20
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    reg_alpha: float = 0.1
    reg_lambda: float = 0.1
    random_state: int = 42
    early_stopping_rounds: int = 20
    validation_fraction: float = 0.2
    boosting_type: str = 'gbdt'
    verbosity: int = -1
    
    use_gpu: bool = False
    device: str = 'cpu'


@dataclass
class StackingConfig:
    """Stacking集成配置"""
    enabled: bool = True
    cv_folds: int = 5
    random_state: int = 42
    use_probabilities: bool = True
    shuffle: bool = True
    
    base_models: List[Dict[str, Any]] = field(default_factory=lambda: [
        {'name': 'lightgbm_1', 'type': 'lightgbm', 
         'params': {'learning_rate': 0.05, 'max_depth': 7, 'num_leaves': 31}},
        {'name': 'lightgbm_2', 'type': 'lightgbm',
         'params': {'learning_rate': 0.03, 'max_depth': 9, 'num_leaves': 63}},
        {'name': 'random_forest', 'type': 'random_forest',
         'params': {'n_estimators': 100, 'max_depth': 10}},
        {'name': 'svm', 'type': 'svm',
         'params': {'C': 1.0, 'kernel': 'rbf', 'probability': True}}
    ])
    
    meta_model: Dict[str, Any] = field(default_factory=lambda: {
        'type': 'logistic_regression',
        'params': {'max_iter': 500, 'multi_class': 'auto'}
    })


@dataclass
class AugmentationConfig:
    """数据增强配置"""
    enabled: bool = True
    random_seed: int = 42
    
    rotate_enabled: bool = True
    rotate_range: Tuple[float, float] = (-15.0, 15.0)
    
    flip_enabled: bool = True
    horizontal_flip: bool = True
    vertical_flip: bool = True
    
    brightness_enabled: bool = True
    brightness_range: Tuple[float, float] = (0.8, 1.2)
    
    contrast_enabled: bool = True
    contrast_range: Tuple[float, float] = (0.8, 1.2)
    
    noise_enabled: bool = False
    noise_std: float = 10.0
    
    blur_enabled: bool = False
    blur_kernel_range: Tuple[int, int] = (3, 5)


@dataclass
class EdgeAIConfig:
    """边缘AI配置"""
    engine: str = 'onnx'
    model_path: str = 'models/edge'
    batch_size: int = 1
    
    quantization: Dict[str, Any] = field(default_factory=lambda: {
        'enabled': True,
        'type': 'int8',
        'calibration_samples': 100
    })
    
    optimization: Dict[str, Any] = field(default_factory=lambda: {
        'enabled': True,
        'level': 'O3',
        'fuse_operations': True
    })
    
    input_shape: Tuple[int, ...] = (1, 512, 512, 3)
    providers: List[str] = field(default_factory=lambda: ['CPUExecutionProvider'])


@dataclass
class WorkpieceConfig:
    """工件特定配置（用于动态适配不同工件）"""
    name: str = 'default'
    description: str = '默认工件配置'
    
    preprocess: Optional[PreprocessConfig] = None
    susan: Optional[SusanConfig] = None
    lbp: Optional[LBPConfig] = None
    feature: Optional[FeatureConfig] = None
    augmentation: Optional[AugmentationConfig] = None
    
    defect_types: List[str] = field(default_factory=lambda: ['normal', 'scratch', 'crack'])
    expected_size_range: Tuple[float, float] = (0.5, 50.0)


@dataclass
class SystemConfig:
    """系统总配置"""
    version: str = '2.0.0'
    
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    susan: SusanConfig = field(default_factory=SusanConfig)
    lbp: LBPConfig = field(default_factory=LBPConfig)
    feature: FeatureConfig = field(default_factory=FeatureConfig)
    lightgbm: LightGBMConfig = field(default_factory=LightGBMConfig)
    stacking: StackingConfig = field(default_factory=StackingConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    edge_ai: EdgeAIConfig = field(default_factory=EdgeAIConfig)
    
    data: Dict[str, Any] = field(default_factory=lambda: {
        'train_path': 'data/train',
        'val_path': 'data/val',
        'test_path': 'data/test',
        'classes': ['normal', 'scratch', 'crack'],
        'batch_size': 32,
        'num_workers': 0
    })
    
    logging: Dict[str, Any] = field(default_factory=lambda: {
        'level': 'INFO',
        'file': 'logs/detection.log',
        'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        'max_size': 10485760,
        'backup_count': 5
    })
    
    workpiece_configs: Dict[str, WorkpieceConfig] = field(default_factory=dict)
    
    def get_workpiece_config(self, workpiece_name: str) -> WorkpieceConfig:
        """获取特定工件的配置"""
        if workpiece_name in self.workpiece_configs:
            return self.workpiece_configs[workpiece_name]
        return WorkpieceConfig(
            name=workpiece_name,
            preprocess=deepcopy(self.preprocess),
            susan=deepcopy(self.susan),
            lbp=deepcopy(self.lbp),
            feature=deepcopy(self.feature),
            augmentation=deepcopy(self.augmentation)
        )
    
    def register_workpiece_config(self, config: WorkpieceConfig):
        """注册工件配置"""
        self.workpiece_configs[config.name] = config


WORKPIECE_PRESETS = {
    'bearing': WorkpieceConfig(
        name='bearing',
        description='轴承缺陷检测配置',
        defect_types=['normal', 'scratch', 'crack', 'dent'],
        expected_size_range=(1.0, 30.0)
    ),
    'precision_component': WorkpieceConfig(
        name='precision_component',
        description='精密元器件检测配置',
        defect_types=['normal', 'scratch', 'crack', 'stain'],
        expected_size_range=(0.1, 10.0)
    ),
    'metal_surface': WorkpieceConfig(
        name='metal_surface',
        description='金属表面检测配置',
        defect_types=['normal', 'scratch', 'crack', 'corrosion'],
        expected_size_range=(0.5, 50.0)
    )
}


def load_config(config_path: str) -> SystemConfig:
    """
    从YAML文件加载配置
    
    Args:
        config_path: 配置文件路径
        
    Returns:
        SystemConfig对象
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config_dict = yaml.safe_load(f)
    
    return _dict_to_config(config_dict)


def save_config(config: SystemConfig, config_path: str):
    """
    保存配置到YAML文件
    
    Args:
        config: SystemConfig对象
        config_path: 保存路径
    """
    config_dict = _config_to_dict(config)
    
    os.makedirs(os.path.dirname(config_path), exist_ok=True)
    
    with open(config_path, 'w', encoding='utf-8') as f:
        yaml.dump(config_dict, f, default_flow_style=False, allow_unicode=True, sort_keys=False)


def get_default_config() -> SystemConfig:
    """获取默认配置"""
    config = SystemConfig()
    
    for name, preset in WORKPIECE_PRESETS.items():
        config.register_workpiece_config(preset)
    
    return config


def _dict_to_config(config_dict: Dict) -> SystemConfig:
    """将字典转换为配置对象"""
    config = SystemConfig()
    
    if 'preprocess' in config_dict:
        config.preprocess = _dict_to_dataclass(config_dict['preprocess'], PreprocessConfig)
    
    if 'susan' in config_dict:
        config.susan = _dict_to_dataclass(config_dict['susan'], SusanConfig)
    
    if 'lbp' in config_dict:
        config.lbp = _dict_to_dataclass(config_dict['lbp'], LBPConfig)
    
    if 'feature' in config_dict:
        config.feature = _dict_to_dataclass(config_dict['feature'], FeatureConfig)
    
    if 'lightgbm' in config_dict:
        config.lightgbm = _dict_to_dataclass(config_dict['lightgbm'], LightGBMConfig)
    
    if 'stacking' in config_dict:
        config.stacking = _dict_to_dataclass(config_dict['stacking'], StackingConfig)
    
    if 'augmentation' in config_dict:
        config.augmentation = _dict_to_dataclass(config_dict['augmentation'], AugmentationConfig)
    
    if 'edge_ai' in config_dict:
        config.edge_ai = _dict_to_dataclass(config_dict['edge_ai'], EdgeAIConfig)
    
    if 'data' in config_dict:
        config.data.update(config_dict['data'])
    
    if 'logging' in config_dict:
        config.logging.update(config_dict['logging'])
    
    if 'workpiece_configs' in config_dict:
        for name, wp_dict in config_dict['workpiece_configs'].items():
            wp_config = _dict_to_dataclass(wp_dict, WorkpieceConfig)
            config.register_workpiece_config(wp_config)
    
    return config


def _config_to_dict(config: SystemConfig) -> Dict:
    """将配置对象转换为字典"""
    config_dict = {
        'version': config.version,
        'preprocess': asdict(config.preprocess),
        'susan': asdict(config.susan),
        'lbp': asdict(config.lbp),
        'feature': asdict(config.feature),
        'lightgbm': asdict(config.lightgbm),
        'stacking': asdict(config.stacking),
        'augmentation': asdict(config.augmentation),
        'edge_ai': asdict(config.edge_ai),
        'data': config.data,
        'logging': config.logging,
        'workpiece_configs': {}
    }
    
    for name, wp_config in config.workpiece_configs.items():
        config_dict['workpiece_configs'][name] = asdict(wp_config)
    
    return config_dict


def _dict_to_dataclass(data: Dict, cls: type) -> Any:
    """将字典转换为dataclass实例"""
    if data is None:
        return cls()
    
    valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
    filtered_data = {k: v for k, v in data.items() if k in valid_fields}
    
    return cls(**filtered_data)
