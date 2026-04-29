"""
边缘部署模块
ONNX导出、量化、边缘推理引擎
"""

import os
import numpy as np
from typing import Dict, Tuple, List, Optional, Any, Union
from dataclasses import dataclass
import joblib
import json
import time
import logging

from .config import EdgeAIConfig
from .exceptions import (
    EdgeInferenceError, ModelLoadError, handle_exception
)
from .logger import get_logger, log_execution_time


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


class ONNXExporter:
    """
    ONNX模型导出器
    将sklearn/LightGBM模型导出为ONNX格式
    """
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        self.logger = logger or get_logger()
    
    def export_sklearn_to_onnx(self, model,
                                 input_shape: Tuple[int, ...],
                                 output_path: str,
                                 model_type: str = 'classifier') -> str:
        """
        将模型导出为ONNX格式
        
        Args:
            model: 训练好的模型（需要有predict_proba方法）
            input_shape: 输入形状 (batch_size, n_features)
            output_path: 输出路径
            model_type: 模型类型
            
        Returns:
            输出路径
        """
        if not TORCH_AVAILABLE:
            raise EdgeInferenceError("ONNX导出", "需要PyTorch，请安装: pip install torch")
        
        if not ONNX_AVAILABLE:
            raise EdgeInferenceError("ONNX导出", "需要ONNX，请安装: pip install onnx onnxruntime")
        
        n_features = input_shape[1] if len(input_shape) > 1 else input_shape[0]
        
        class WrapperModel(nn.Module):
            def __init__(self, sklearn_model):
                super().__init__()
                self.model = sklearn_model
            
            def forward(self, x):
                x_np = x.detach().cpu().numpy()
                
                if hasattr(self.model, 'predict_proba'):
                    proba = self.model.predict_proba(x_np)
                    return torch.tensor(proba, dtype=x.dtype, device=x.device)
                elif hasattr(self.model, 'predict'):
                    pred = self.model.predict(x_np)
                    if hasattr(pred, 'reshape'):
                        pred = pred.reshape(-1, 1)
                    return torch.tensor(pred, dtype=x.dtype, device=x.device)
                else:
                    raise ValueError("模型没有predict或predict_proba方法")
        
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
        
        self.verify_onnx_model(output_path)
        
        self.logger.info(f"模型已导出到: {output_path}")
        
        return output_path
    
    def verify_onnx_model(self, model_path: str) -> bool:
        """验证ONNX模型"""
        if not ONNX_AVAILABLE:
            self.logger.warning("ONNX未安装，跳过验证")
            return True
        
        try:
            model = onnx.load(model_path)
            onnx.checker.check_model(model)
            self.logger.info("ONNX模型验证通过")
            return True
        except Exception as e:
            raise EdgeInferenceError("ONNX验证", f"模型验证失败: {e}")


class Quantizer:
    """
    模型量化器
    支持INT8量化，适配边缘设备
    """
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        self.logger = logger or get_logger()
    
    def quantize_onnx(self, model_path: str,
                       output_path: str,
                       calibration_data: Optional[np.ndarray] = None,
                       quantization_type: str = 'int8') -> str:
        """
        量化ONNX模型
        
        Args:
            model_path: 原始模型路径
            output_path: 输出路径
            calibration_data: 校准数据（可选）
            quantization_type: 量化类型
            
        Returns:
            量化后模型路径
        """
        if not ONNX_AVAILABLE:
            raise EdgeInferenceError("量化", "需要ONNX，请安装: pip install onnx onnxruntime")
        
        try:
            from onnxruntime.quantization import (
                quantize_dynamic, QuantType, quantize_static, CalibrationDataReader
            )
            
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            
            if quantization_type == 'int8':
                if calibration_data is not None:
                    class SimpleCalibrationReader(CalibrationDataReader):
                        def __init__(self, data):
                            self.data = data
                            self.index = 0
                        
                        def get_next(self):
                            if self.index >= len(self.data):
                                return None
                            input_data = {'input': np.expand_dims(self.data[self.index], axis=0).astype(np.float32)}
                            self.index += 1
                            return input_data
                    
                    calibration_reader = SimpleCalibrationReader(calibration_data)
                    
                    quantize_static(
                        model_path,
                        output_path,
                        calibration_reader,
                        quant_format=QuantType.QInt8
                    )
                else:
                    quantize_dynamic(
                        model_path,
                        output_path,
                        weight_type=QuantType.QInt8
                    )
                
                self.logger.info(f"模型已量化为INT8: {output_path}")
                return output_path
            else:
                self.logger.warning(f"不支持的量化类型: {quantization_type}，使用原始模型")
                import shutil
                shutil.copy(model_path, output_path)
                return output_path
                
        except ImportError:
            self.logger.warning("onnxruntime quantization不可用，跳过量化")
            import shutil
            shutil.copy(model_path, output_path)
            return output_path
        except Exception as e:
            self.logger.warning(f"量化失败: {e}，使用原始模型")
            import shutil
            shutil.copy(model_path, output_path)
            return output_path


class EdgeInferenceEngine:
    """
    边缘推理引擎
    支持ONNX运行时，优化边缘设备性能
    """
    
    def __init__(self, config: Optional[EdgeAIConfig] = None):
        self.config = config or EdgeAIConfig()
        self.logger = get_logger()
        
        self.session: Optional[ort.InferenceSession] = None
        self.input_name: str = ''
        self.output_name: str = ''
        self.is_loaded = False
        
        self.inference_times: List[float] = []
        self.last_inference_time: float = 0.0
        
        self.preprocessor = None
        self.feature_extractor = None
        self.scaler = None
        self.classes: List[str] = ['normal', 'scratch', 'crack']
    
    def load_model(self, model_path: str):
        """
        加载ONNX模型
        
        Args:
            model_path: 模型路径
        """
        if not ONNX_AVAILABLE:
            raise EdgeInferenceError("ONNX推理", "onnxruntime未安装，请安装: pip install onnxruntime")
        
        if not os.path.exists(model_path):
            raise ModelLoadError(model_path, "模型文件不存在")
        
        try:
            sess_options = ort.SessionOptions()
            
            if self.config.optimization.get('enabled', False):
                opt_level = self.config.optimization.get('level', 'O3')
                if opt_level == 'O1':
                    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
                elif opt_level == 'O2':
                    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
                else:
                    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            
            providers = self.config.providers or ['CPUExecutionProvider']
            
            available_providers = ort.get_available_providers()
            selected_providers = [p for p in providers if p in available_providers]
            
            if not selected_providers:
                selected_providers = ['CPUExecutionProvider']
            
            self.logger.info(f"使用推理提供者: {selected_providers}")
            
            self.session = ort.InferenceSession(
                model_path,
                sess_options=sess_options,
                providers=selected_providers
            )
            
            self.input_name = self.session.get_inputs()[0].name
            self.output_name = self.session.get_outputs()[0].name
            
            self.is_loaded = True
            
            self.logger.info(f"边缘推理模型已加载: {model_path}")
            
        except Exception as e:
            raise EdgeInferenceError("ONNX推理", f"模型加载失败: {e}")
    
    def load_components(self, preprocessor=None, feature_extractor=None,
                        scaler=None, classes: List[str] = None):
        """
        加载预处理和特征提取组件
        
        Args:
            preprocessor: 图像预处理器
            feature_extractor: 特征提取器
            scaler: 特征缩放器
            classes: 类别列表
        """
        self.preprocessor = preprocessor
        self.feature_extractor = feature_extractor
        self.scaler = scaler
        
        if classes:
            self.classes = classes
        
        self.logger.info(f"组件已加载，类别: {self.classes}")
    
    @log_execution_time(level="DEBUG")
    def infer(self, input_data: np.ndarray) -> np.ndarray:
        """
        执行推理
        
        Args:
            input_data: 输入数据
            
        Returns:
            推理结果
        """
        if not self.is_loaded or self.session is None:
            raise EdgeInferenceError("ONNX推理", "模型未加载")
        
        input_data = input_data.astype(np.float32)
        
        if len(input_data.shape) == 1:
            input_data = input_data.reshape(1, -1)
        
        start_time = time.perf_counter()
        
        try:
            outputs = self.session.run(
                [self.output_name],
                {self.input_name: input_data}
            )
            
            self.last_inference_time = (time.perf_counter() - start_time) * 1000
            self.inference_times.append(self.last_inference_time)
            
            return outputs[0]
            
        except Exception as e:
            raise EdgeInferenceError("ONNX推理", f"推理失败: {e}")
    
    def predict_image(self, image: np.ndarray,
                       return_details: bool = False) -> Dict[str, Any]:
        """
        从图像到预测的完整流程
        
        Args:
            image: 输入图像
            return_details: 是否返回详细信息
            
        Returns:
            预测结果字典
        """
        result = {
            'success': False,
            'predicted_class': -1,
            'class_name': '',
            'confidence': 0.0,
            'probabilities': [],
            'inference_time_ms': 0.0,
            'preprocess_time_ms': 0.0
        }
        
        total_start = time.perf_counter()
        
        try:
            preprocess_start = time.perf_counter()
            
            if self.preprocessor is not None:
                processed, _ = self.preprocessor.preprocess(image)
            else:
                processed = image
            
            if self.feature_extractor is not None:
                features, _ = self.feature_extractor.extract_single(processed)
            else:
                features = processed.flatten()
            
            if self.scaler is not None:
                features = self.scaler.transform(features.reshape(1, -1)).flatten()
            
            result['preprocess_time_ms'] = (time.perf_counter() - preprocess_start) * 1000
            
            infer_start = time.perf_counter()
            probabilities = self.infer(features)
            result['inference_time_ms'] = (time.perf_counter() - infer_start) * 1000
            
            if len(probabilities.shape) == 2:
                probabilities = probabilities[0]
            
            predicted_idx = int(np.argmax(probabilities))
            result['predicted_class'] = predicted_idx
            result['class_name'] = self.classes[predicted_idx] if predicted_idx < len(self.classes) else ''
            result['confidence'] = float(probabilities[predicted_idx])
            result['probabilities'] = [float(p) for p in probabilities]
            result['total_time_ms'] = (time.perf_counter() - total_start) * 1000
            result['success'] = True
            
        except Exception as e:
            result['error'] = str(e)
            handle_exception(e, self.logger, reraise=False)
        
        return result
    
    def benchmark(self, input_shape: Tuple[int, ...] = (1, 100),
                  iterations: int = 100,
                  warmup: int = 10) -> Dict[str, float]:
        """
        性能基准测试
        
        Args:
            input_shape: 输入形状
            iterations: 测试迭代次数
            warmup: 预热次数
            
        Returns:
            性能指标字典
        """
        if not self.is_loaded:
            raise EdgeInferenceError("基准测试", "模型未加载")
        
        self.logger.info(f"开始性能基准测试: {iterations} 次迭代")
        
        dummy_input = np.random.randn(*input_shape).astype(np.float32)
        
        self.logger.info(f"预热 {warmup} 次...")
        for _ in range(warmup):
            self.infer(dummy_input)
        
        self.logger.info(f"运行基准测试...")
        self.inference_times.clear()
        
        for _ in range(iterations):
            self.infer(dummy_input)
        
        times = np.array(self.inference_times)
        
        results = {
            'mean_ms': float(np.mean(times)),
            'std_ms': float(np.std(times)),
            'min_ms': float(np.min(times)),
            'max_ms': float(np.max(times)),
            'median_ms': float(np.median(times)),
            'p50_ms': float(np.percentile(times, 50)),
            'p90_ms': float(np.percentile(times, 90)),
            'p99_ms': float(np.percentile(times, 99)),
            'fps': float(1000.0 / np.mean(times))
        }
        
        self.logger.info(f"基准测试完成:")
        self.logger.info(f"  平均推理时间: {results['mean_ms']:.2f}ms")
        self.logger.info(f"  FPS: {results['fps']:.2f}")
        self.logger.info(f"  P99延迟: {results['p99_ms']:.2f}ms")
        
        return results
    
    def get_performance_stats(self) -> Dict[str, float]:
        """获取推理性能统计"""
        if not self.inference_times:
            return {'count': 0}
        
        times = np.array(self.inference_times)
        
        return {
            'count': len(times),
            'mean_ms': float(np.mean(times)),
            'std_ms': float(np.std(times)),
            'last_ms': float(self.last_inference_time)
        }
    
    def reset_stats(self):
        """重置统计信息"""
        self.inference_times.clear()
        self.last_inference_time = 0.0


def create_edge_engine_from_config(config: Dict) -> EdgeInferenceEngine:
    """从配置创建边缘推理引擎"""
    from .config import _dict_to_dataclass, EdgeAIConfig
    
    edge_config = _dict_to_dataclass(config.get('edge_ai', {}), EdgeAIConfig)
    return EdgeInferenceEngine(edge_config)
