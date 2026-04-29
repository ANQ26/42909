"""
异常处理模块
定义系统专用异常类和异常处理工具
"""

import traceback
from typing import Callable, Any, Optional, Tuple, Type
import logging
from functools import wraps


class DetectionException(Exception):
    """检测系统基础异常"""
    
    def __init__(self, message: str, error_code: str = "UNKNOWN_ERROR",
                 details: Optional[dict] = None):
        super().__init__(message)
        self.message = message
        self.error_code = error_code
        self.details = details or {}
    
    def __str__(self):
        return f"[{self.error_code}] {self.message}"
    
    def to_dict(self) -> dict:
        return {
            'error_code': self.error_code,
            'message': self.message,
            'details': self.details
        }


class ImageReadError(DetectionException):
    """图像读取错误"""
    
    def __init__(self, file_path: str, reason: str = "无法读取图像文件"):
        super().__init__(
            message=f"{reason}: {file_path}",
            error_code="IMAGE_READ_ERROR",
            details={'file_path': file_path, 'reason': reason}
        )
        self.file_path = file_path


class ImageFormatError(DetectionException):
    """图像格式错误"""
    
    def __init__(self, expected: str, actual: str, file_path: Optional[str] = None):
        msg = f"图像格式不匹配，期望: {expected}, 实际: {actual}"
        if file_path:
            msg += f" (文件: {file_path})"
        
        super().__init__(
            message=msg,
            error_code="IMAGE_FORMAT_ERROR",
            details={
                'expected_format': expected,
                'actual_format': actual,
                'file_path': file_path
            }
        )


class PreprocessError(DetectionException):
    """预处理错误"""
    
    def __init__(self, step: str, reason: str, details: Optional[dict] = None):
        super().__init__(
            message=f"预处理步骤 '{step}' 失败: {reason}",
            error_code="PREPROCESS_ERROR",
            details={'step': step, 'reason': reason, **(details or {})}
        )
        self.step = step


class ResizeError(PreprocessError):
    """图像尺寸变换错误"""
    
    def __init__(self, original_size: Tuple[int, ...], target_size: Tuple[int, ...],
                 reason: str = "尺寸变换失败"):
        super().__init__(
            step="resize",
            reason=f"{reason} (原始尺寸: {original_size} -> 目标尺寸: {target_size})",
            details={
                'original_size': original_size,
                'target_size': target_size
            }
        )


class FeatureExtractionError(DetectionException):
    """特征提取错误"""
    
    def __init__(self, feature_type: str, reason: str, details: Optional[dict] = None):
        super().__init__(
            message=f"{feature_type} 特征提取失败: {reason}",
            error_code="FEATURE_EXTRACTION_ERROR",
            details={'feature_type': feature_type, 'reason': reason, **(details or {})}
        )
        self.feature_type = feature_type


class SusanDetectionError(FeatureExtractionError):
    """SUSAN边缘检测错误"""
    
    def __init__(self, reason: str, details: Optional[dict] = None):
        super().__init__(
            feature_type="SUSAN边缘检测",
            reason=reason,
            details=details
        )


class LBPError(FeatureExtractionError):
    """LBP纹理提取错误"""
    
    def __init__(self, reason: str, details: Optional[dict] = None):
        super().__init__(
            feature_type="LBP纹理特征",
            reason=reason,
            details=details
        )


class FeatureSelectionError(DetectionException):
    """特征选择错误"""
    
    def __init__(self, method: str, reason: str, details: Optional[dict] = None):
        super().__init__(
            message=f"特征选择方法 '{method}' 执行失败: {reason}",
            error_code="FEATURE_SELECTION_ERROR",
            details={'method': method, 'reason': reason, **(details or {})}
        )


class ModelInferenceError(DetectionException):
    """模型推理错误"""
    
    def __init__(self, model_name: str, reason: str, details: Optional[dict] = None):
        super().__init__(
            message=f"模型 '{model_name}' 推理失败: {reason}",
            error_code="MODEL_INFERENCE_ERROR",
            details={'model_name': model_name, 'reason': reason, **(details or {})}
        )
        self.model_name = model_name


class ModelLoadError(DetectionException):
    """模型加载错误"""
    
    def __init__(self, model_path: str, reason: str = "无法加载模型"):
        super().__init__(
            message=f"{reason}: {model_path}",
            error_code="MODEL_LOAD_ERROR",
            details={'model_path': model_path, 'reason': reason}
        )
        self.model_path = model_path


class DataLoadingError(DetectionException):
    """数据加载错误"""
    
    def __init__(self, data_path: str, reason: str, details: Optional[dict] = None):
        super().__init__(
            message=f"数据加载失败 '{data_path}': {reason}",
            error_code="DATA_LOADING_ERROR",
            details={'data_path': data_path, 'reason': reason, **(details or {})}
        )
        self.data_path = data_path


class BatchProcessingError(DetectionException):
    """批处理错误"""
    
    def __init__(self, batch_index: int, reason: str, details: Optional[dict] = None):
        super().__init__(
            message=f"批次 {batch_index} 处理失败: {reason}",
            error_code="BATCH_PROCESSING_ERROR",
            details={'batch_index': batch_index, 'reason': reason, **(details or {})}
        )
        self.batch_index = batch_index


class ConfigurationError(DetectionException):
    """配置错误"""
    
    def __init__(self, config_key: str, reason: str, details: Optional[dict] = None):
        super().__init__(
            message=f"配置项 '{config_key}' 错误: {reason}",
            error_code="CONFIGURATION_ERROR",
            details={'config_key': config_key, 'reason': reason, **(details or {})}
        )
        self.config_key = config_key


class EdgeInferenceError(DetectionException):
    """边缘推理错误"""
    
    def __init__(self, engine: str, reason: str, details: Optional[dict] = None):
        super().__init__(
            message=f"边缘推理引擎 '{engine}' 错误: {reason}",
            error_code="EDGE_INFERENCE_ERROR",
            details={'engine': engine, 'reason': reason, **(details or {})}
        )
        self.engine = engine


def handle_exception(exception: Exception, 
                     logger: Optional[logging.Logger] = None,
                     reraise: bool = True,
                     default_error_code: str = "UNKNOWN_ERROR") -> DetectionException:
    """
    处理异常，将通用异常转换为系统专用异常
    
    Args:
        exception: 原始异常
        logger: 日志记录器（可选）
        reraise: 是否重新抛出转换后的异常
        default_error_code: 默认错误码
        
    Returns:
        转换后的DetectionException
    """
    if isinstance(exception, DetectionException):
        det_exc = exception
    else:
        det_exc = DetectionException(
            message=str(exception),
            error_code=default_error_code,
            details={
                'original_type': type(exception).__name__,
                'traceback': traceback.format_exc()
            }
        )
    
    if logger:
        logger.error(f"{det_exc.error_code}: {det_exc.message}")
        logger.debug(f"异常详情: {det_exc.details}")
    
    if reraise:
        raise det_exc
    
    return det_exc


def safe_execute(func: Callable, *args,
                  logger: Optional[logging.Logger] = None,
                  default_return: Any = None,
                  exception_types: Tuple[Type[Exception], ...] = (Exception,),
                  **kwargs) -> Tuple[bool, Any, Optional[DetectionException]]:
    """
    安全执行函数，捕获并处理异常
    
    Args:
        func: 要执行的函数
        *args: 位置参数
        logger: 日志记录器
        default_return: 异常时的默认返回值
        exception_types: 要捕获的异常类型
        **kwargs: 关键字参数
        
    Returns:
        (是否成功, 返回值或默认值, 异常对象或None)
    """
    try:
        result = func(*args, **kwargs)
        return True, result, None
    except exception_types as e:
        det_exc = handle_exception(e, logger=logger, reraise=False)
        return False, default_return, det_exc


def error_boundary(error_return: Any = None,
                   logger: Optional[logging.Logger] = None,
                   exception_types: Tuple[Type[Exception], ...] = (Exception,)):
    """
    错误边界装饰器
    
    Args:
        error_return: 异常时的返回值
        logger: 日志记录器
        exception_types: 要捕获的异常类型
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except exception_types as e:
                handle_exception(e, logger=logger, reraise=False)
                return error_return
        return wrapper
    return decorator
