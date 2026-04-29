import os
import numpy as np
from typing import Dict, Tuple, List, Optional, Any, Union
from dataclasses import dataclass
import joblib
import json
import time
from abc import ABC, abstractmethod


try:
    import onnx
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


@dataclass
class EdgeAIConfig:
    engine: str = 'onnx'
    model_path: str = 'models/edge'
    batch_size: int = 1
    quantization: Dict = None
    optimization: Dict = None
    input_shape: Tuple[int, ...] = None
    
    def __post_init__(self):
        if self.quantization is None:
            self.quantization = {'enabled': True, 'type': 'int8'}
        if self.optimization is None:
            self.optimization = {'enabled': True, 'level': 'O3'}
        if self.input_shape is None:
            self.input_shape = (1, 512, 512, 3)


class InferenceResult:
    """推理结果封装类"""
    
    def __init__(self):
        self.predicted_class: int = -1
        self.class_name: str = ''
        self.confidence: float = 0.0
        self.all_probabilities: List[float] = []
        self.inference_time_ms: float = 0.0
        self.preprocess_time_ms: float = 0.0
        self.postprocess_time_ms: float = 0.0
        self.additional_info: Dict = {}
    
    def to_dict(self) -> Dict:
        """转换为字典"""
        return {
            'predicted_class': self.predicted_class,
            'class_name': self.class_name,
            'confidence': float(self.confidence),
            'all_probabilities': [float(p) for p in self.all_probabilities],
            'inference_time_ms': float(self.inference_time_ms),
            'preprocess_time_ms': float(self.preprocess_time_ms),
            'postprocess_time_ms': float(self.postprocess_time_ms),
            'additional_info': self.additional_info
        }
    
    def to_json(self) -> str:
        """转换为JSON字符串"""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)


class BaseInferenceEngine(ABC):
    """推理引擎基类"""
    
    def __init__(self, config: EdgeAIConfig):
        self.config = config
        self.model = None
        self.is_loaded = False
        self.class_names: List[str] = ['normal', 'scratch', 'crack']
    
    @abstractmethod
    def load_model(self, model_path: str):
        """加载模型"""
        pass
    
    @abstractmethod
    def infer(self, input_data: np.ndarray) -> np.ndarray:
        """执行推理"""
        pass
    
    @abstractmethod
    def get_inference_time(self) -> float:
        """获取推理时间"""
        pass


class ONNXInferenceEngine(BaseInferenceEngine):
    """ONNX推理引擎"""
    
    def __init__(self, config: EdgeAIConfig):
        super().__init__(config)
        self.session: Optional[ort.InferenceSession] = None
        self.input_name: str = ''
        self.output_name: str = ''
        self.last_inference_time: float = 0.0
    
    def load_model(self, model_path: str):
        """加载ONNX模型"""
        if not ONNX_AVAILABLE:
            raise ImportError("onnxruntime 未安装，请安装: pip install onnxruntime")
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型文件不存在: {model_path}")
        
        sess_options = ort.SessionOptions()
        
        if self.config.optimization.get('enabled', False):
            opt_level = self.config.optimization.get('level', 'O3')
            if opt_level == 'O1':
                sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
            elif opt_level == 'O2':
                sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
            else:
                sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        
        providers = ['CPUExecutionProvider']
        
        if 'CUDAExecutionProvider' in ort.get_available_providers():
            providers.insert(0, 'CUDAExecutionProvider')
        
        self.session = ort.InferenceSession(
            model_path,
            sess_options=sess_options,
            providers=providers
        )
        
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        
        self.is_loaded = True
    
    def infer(self, input_data: np.ndarray) -> np.ndarray:
        """执行推理"""
        if not self.is_loaded or self.session is None:
            raise ValueError("模型未加载")
        
        input_data = input_data.astype(np.float32)
        
        start_time = time.time()
        
        outputs = self.session.run(
            [self.output_name],
            {self.input_name: input_data}
        )
        
        self.last_inference_time = (time.time() - start_time) * 1000
        
        return outputs[0]
    
    def get_inference_time(self) -> float:
        """获取推理时间（毫秒）"""
        return self.last_inference_time
    
    def benchmark(self, input_data: np.ndarray, iterations: int = 100) -> Dict:
        """性能基准测试"""
        warmup_iterations = 10
        
        for _ in range(warmup_iterations):
            self.infer(input_data)
        
        times = []
        for _ in range(iterations):
            start = time.time()
            self.infer(input_data)
            times.append((time.time() - start) * 1000)
        
        return {
            'mean_ms': np.mean(times),
            'std_ms': np.std(times),
            'min_ms': np.min(times),
            'max_ms': np.max(times),
            'median_ms': np.median(times),
            'fps': 1000.0 / np.mean(times)
        }


class EdgeAIPredictor:
    """
    边缘AI预测器
    整合特征提取、模型推理和后处理
    """
    
    def __init__(self, config: Optional[EdgeAIConfig] = None):
        self.config = config or EdgeAIConfig()
        self.inference_engine: Optional[BaseInferenceEngine] = None
        self.feature_extractor = None
        self.preprocessor = None
        self.scaler = None
        self.class_names: List[str] = ['normal', 'scratch', 'crack']
        self.confidence_threshold: float = 0.5
    
    def _init_engine(self):
        """初始化推理引擎"""
        engine_type = self.config.engine.lower()
        
        if engine_type == 'onnx':
            self.inference_engine = ONNXInferenceEngine(self.config)
        else:
            raise ValueError(f"不支持的推理引擎: {engine_type}")
    
    def load_model(self, model_path: str, scaler_path: Optional[str] = None):
        """
        加载模型和相关组件
        
        Args:
            model_path: 模型文件路径
            scaler_path: 特征缩放器路径（可选）
        """
        self._init_engine()
        self.inference_engine.load_model(model_path)
        
        if scaler_path and os.path.exists(scaler_path):
            self.scaler = joblib.load(scaler_path)
    
    def load_components(self, feature_extractor=None, preprocessor=None,
                        scaler=None, class_names: List[str] = None):
        """
        加载特征提取器和预处理器组件
        
        Args:
            feature_extractor: 特征提取器
            preprocessor: 图像预处理器
            scaler: 特征缩放器
            class_names: 类别名称列表
        """
        self.feature_extractor = feature_extractor
        self.preprocessor = preprocessor
        self.scaler = scaler
        
        if class_names:
            self.class_names = class_names
    
    def preprocess(self, image: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        图像预处理
        
        Args:
            image: 原始图像
            
        Returns:
            (预处理后的图像, 预处理时间)
        """
        start_time = time.time()
        
        if self.preprocessor is not None:
            processed = self.preprocessor.preprocess(image)
        else:
            processed = image.astype(np.float32) / 255.0
        
        preprocess_time = (time.time() - start_time) * 1000
        
        return processed, preprocess_time
    
    def extract_features(self, image: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        特征提取
        
        Args:
            image: 预处理后的图像
            
        Returns:
            (特征向量, 特征提取时间)
        """
        start_time = time.time()
        
        if self.feature_extractor is not None:
            features, _ = self.feature_extractor.extract(image)
        else:
            features = image.flatten().astype(np.float32)
        
        if self.scaler is not None:
            features = self.scaler.transform(features.reshape(1, -1)).flatten()
        
        extract_time = (time.time() - start_time) * 1000
        
        return features, extract_time
    
    def predict(self, image: np.ndarray, 
                extract_features: bool = True) -> InferenceResult:
        """
        执行预测
        
        Args:
            image: 输入图像
            extract_features: 是否需要提取特征（False表示image已经是特征向量）
            
        Returns:
            推理结果
        """
        result = InferenceResult()
        
        if extract_features:
            processed_image, preprocess_time = self.preprocess(image)
            result.preprocess_time_ms = preprocess_time
            
            features, extract_time = self.extract_features(processed_image)
            result.preprocess_time_ms += extract_time
            
            input_data = features.reshape(1, -1)
        else:
            input_data = image
            result.preprocess_time_ms = 0.0
        
        if self.inference_engine is not None:
            start_infer = time.time()
            probabilities = self.inference_engine.infer(input_data)
            result.inference_time_ms = (time.time() - start_infer) * 1000
        else:
            probabilities = input_data
        
        start_post = time.time()
        
        if len(probabilities.shape) == 2:
            probabilities = probabilities[0]
        
        result.all_probabilities = probabilities.tolist()
        
        predicted_idx = int(np.argmax(probabilities))
        result.predicted_class = predicted_idx
        
        if predicted_idx < len(self.class_names):
            result.class_name = self.class_names[predicted_idx]
        
        result.confidence = float(probabilities[predicted_idx])
        
        result.postprocess_time_ms = (time.time() - start_post) * 1000
        
        return result
    
    def predict_batch(self, images: List[np.ndarray],
                      extract_features: bool = True) -> List[InferenceResult]:
        """
        批量预测
        
        Args:
            images: 图像列表
            extract_features: 是否需要提取特征
            
        Returns:
            推理结果列表
        """
        results = []
        
        for image in images:
            result = self.predict(image, extract_features)
            results.append(result)
        
        return results
    
    def set_confidence_threshold(self, threshold: float):
        """设置置信度阈值"""
        self.confidence_threshold = max(0.0, min(1.0, threshold))
    
    def is_defect_detected(self, result: InferenceResult) -> bool:
        """
        判断是否检测到缺陷
        
        Args:
            result: 推理结果
            
        Returns:
            是否检测到缺陷
        """
        if result.class_name == 'normal':
            return False
        return result.confidence >= self.confidence_threshold


class ModelExporter:
    """模型导出器，支持导出为ONNX等边缘部署格式"""
    
    def __init__(self):
        pass
    
    def export_sklearn_to_onnx(self, model, 
                                  input_shape: Tuple[int, ...],
                                  output_path: str,
                                  model_type: str = 'classifier'):
        """
        将sklearn风格模型导出为ONNX格式
        
        Args:
            model: 训练好的模型（需要有predict_proba方法）
            input_shape: 输入形状 (batch_size, n_features)
            output_path: 输出路径
            model_type: 模型类型 'classifier' 或 'regressor'
        """
        if not TORCH_AVAILABLE:
            raise ImportError("需要PyTorch来进行模型转换，请安装: pip install torch")
        
        n_features = input_shape[1] if len(input_shape) > 1 else input_shape[0]
        
        class WrapperModel(nn.Module):
            def __init__(self, sklearn_model):
                super().__init__()
                self.model = sklearn_model
            
            def forward(self, x):
                if hasattr(self.model, 'predict_proba'):
                    proba = self.model.predict_proba(x.detach().cpu().numpy())
                    return torch.tensor(proba, dtype=x.dtype, device=x.device)
                else:
                    pred = self.model.predict(x.detach().cpu().numpy())
                    return torch.tensor(pred, dtype=x.dtype, device=x.device)
        
        wrapped_model = WrapperModel(model)
        wrapped_model.eval()
        
        dummy_input = torch.randn(input_shape, dtype=torch.float32)
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        torch.onnx.export(
            wrapped_model,
            dummy_input,
            output_path,
            export_params=True,
            opset_version=11,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={
                'input': {0: 'batch_size'},
                'output': {0: 'batch_size'}
            }
        )
        
        return output_path
    
    def verify_onnx_model(self, model_path: str) -> bool:
        """验证ONNX模型的正确性"""
        if not ONNX_AVAILABLE:
            raise ImportError("onnx 未安装，请安装: pip install onnx")
        
        model = onnx.load(model_path)
        onnx.checker.check_model(model)
        
        return True
    
    def export_scaler(self, scaler, output_path: str):
        """导出特征缩放器"""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        joblib.dump(scaler, output_path)


def create_edge_predictor_from_config(config: Dict) -> EdgeAIPredictor:
    """从配置创建边缘AI预测器"""
    edge_config_dict = config.get('edge_ai', {})
    
    edge_config = EdgeAIConfig(
        engine=edge_config_dict.get('engine', 'onnx'),
        model_path=edge_config_dict.get('model_path', 'models/edge'),
        batch_size=edge_config_dict.get('batch_size', 1),
        quantization=edge_config_dict.get('quantization', {'enabled': True, 'type': 'int8'}),
        optimization=edge_config_dict.get('optimization', {'enabled': True, 'level': 'O3'})
    )
    
    return EdgeAIPredictor(edge_config)
