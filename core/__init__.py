"""
工业微小缺陷智能检测系统核心模块
"""

from .config import (
    SystemConfig, PreprocessConfig, SusanConfig, FeatureConfig,
    LightGBMConfig, StackingConfig, EdgeAIConfig,
    load_config, save_config, get_default_config
)

from .exceptions import (
    DetectionException, ImageReadError, PreprocessError,
    FeatureExtractionError, ModelInferenceError, DataLoadingError,
    ConfigurationError, handle_exception
)

from .logger import setup_logger, get_logger, log_execution_time

from .data_processing import (
    LazyDataLoader, EnhancedPreprocessor, ReproducibleAugmentor,
    BatchIterator, create_preprocessor_from_config
)

from .feature_extraction import (
    OptimizedSusanDetector, FastLBPExtractor, FeatureSelector,
    IntegratedFeatureExtractor, create_feature_extractor_from_config
)

from .model_inference import (
    OptimizedLightGBM, StackingEnsembleV2, ModelManager,
    create_model_from_config
)

from .edge_deployment import (
    EdgeInferenceEngine, ONNXExporter, Quantizer,
    create_edge_engine_from_config
)

__all__ = [
    # Config
    'SystemConfig', 'PreprocessConfig', 'SusanConfig', 'FeatureConfig',
    'LightGBMConfig', 'StackingConfig', 'EdgeAIConfig',
    'load_config', 'save_config', 'get_default_config',
    
    # Exceptions
    'DetectionException', 'ImageReadError', 'PreprocessError',
    'FeatureExtractionError', 'ModelInferenceError', 'DataLoadingError',
    'ConfigurationError', 'handle_exception',
    
    # Logger
    'setup_logger', 'get_logger', 'log_execution_time',
    
    # Data Processing
    'LazyDataLoader', 'EnhancedPreprocessor', 'ReproducibleAugmentor',
    'BatchIterator', 'create_preprocessor_from_config',
    
    # Feature Extraction
    'OptimizedSusanDetector', 'FastLBPExtractor', 'FeatureSelector',
    'IntegratedFeatureExtractor', 'create_feature_extractor_from_config',
    
    # Model Inference
    'OptimizedLightGBM', 'StackingEnsembleV2', 'ModelManager',
    'create_model_from_config',
    
    # Edge Deployment
    'EdgeInferenceEngine', 'ONNXExporter', 'Quantizer',
    'create_edge_engine_from_config'
]
