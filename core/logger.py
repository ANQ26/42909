"""
日志模块
提供简洁、高效的日志记录
"""

import logging
import os
import sys
import time
from typing import Optional, Callable, Any
from functools import wraps
from datetime import datetime
from logging.handlers import RotatingFileHandler


DEFAULT_LOGGER_NAME = "DefectDetection"


_loggers: dict = {}


def setup_logger(name: str = DEFAULT_LOGGER_NAME,
                 log_level: str = "INFO",
                 log_file: Optional[str] = None,
                 console_output: bool = True,
                 max_file_size: int = 10 * 1024 * 1024,
                 backup_count: int = 5,
                 format_string: Optional[str] = None) -> logging.Logger:
    """
    设置日志记录器
    
    Args:
        name: 日志记录器名称
        log_level: 日志级别 (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: 日志文件路径（可选）
        console_output: 是否输出到控制台
        max_file_size: 最大文件大小（字节）
        backup_count: 备份文件数量
        format_string: 日志格式字符串
        
    Returns:
        配置好的日志记录器
    """
    if name in _loggers:
        return _loggers[name]
    
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, log_level.upper()))
    logger.propagate = False
    
    if format_string = format_string or "%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    formatter = logging.Formatter(format_string, datefmt="%Y-%m-%d %H:%M:%S")
    
    if console_output:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(getattr(logging, log_level.upper()))
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
    
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        
        file_handler = RotatingFileHandler(
            log_file,
            maxBytes=max_file_size,
            backupCount=backup_count,
            encoding='utf-8'
        )
        file_handler.setLevel(getattr(logging, log_level.upper()))
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    _loggers[name] = logger
    
    return logger


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """
    获取日志记录器
    
    Args:
        name: 日志记录器名称
        
    Returns:
        日志记录器实例
    """
    name = name or DEFAULT_LOGGER_NAME
    
    if name not in _loggers:
        return setup_logger(name)
    
    return _loggers[name]


def log_execution_time(logger: Optional[logging.Logger] = None,
                       level: str = "INFO",
                       message_prefix: str = ""):
    """
    记录执行时间的装饰器
    
    Args:
        logger: 日志记录器
        level: 日志级别
        message_prefix: 消息前缀
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            start_time = time.perf_counter()
            
            try:
                result = func(*args, **kwargs)
                success = True
            except Exception as e:
                success = False
                raise e
            finally:
                elapsed_ms = (time.perf_counter() - start_time) * 1000
                
                log_msg = f"{message_prefix}{func.__name__} 执行时间: {elapsed_ms:.2f}ms"
                if not success:
                    log_msg += " (执行失败)"
                
                log_instance = logger or get_logger()
                log_level = getattr(logging, level.upper())
                log_instance.log(log_level, log_msg)
            
            return result
        return wrapper
    return decorator


class ProgressLogger:
    """
    进度日志记录器
    用于记录长时间运行任务的进度
    """
    
    def __init__(self,
                 total: int,
                 logger: Optional[logging.Logger] = None,
                 task_name: str = "任务",
                 log_interval: int = 10,
                 level: str = "INFO"):
        """
        初始化进度日志记录器
        
        Args:
            total: 总数量
            logger: 日志记录器
            task_name: 任务名称
            log_interval: 日志间隔（百分比）
            level: 日志级别
        """
        self.total = total
        self.logger = logger or get_logger()
        self.task_name = task_name
        self.log_interval = log_interval
        self.level = getattr(logging, level.upper())
        
        self.current = 0
        self.start_time = time.perf_counter()
        self.last_log_percent = -1
    
    def update(self, increment: int = 1) -> bool:
        """
        更新进度
        
        Args:
            increment: 增量
            
        Returns:
            是否记录了日志
        """
        self.current += increment
        
        current_percent = int((self.current / self.total) * 100)
        interval_step = current_percent // self.log_interval
        last_step = self.last_log_percent // self.log_interval if self.last_log_percent >= 0 else -1
        
        if interval_step > last_step and self.last_log_percent >= 0:
            elapsed = time.perf_counter() - self.start_time
            speed = self.current / elapsed if elapsed > 0 else 0
            remaining = (self.total - self.current) / speed if speed > 0 else 0
            
            message = (f"{self.task_name} 进度: {self.current}/{self.total} "
                     f"({current_percent}%), "
                     f"耗时: {elapsed:.1f}s, "
                     f"速度: {speed:.2f}/s, "
                     f"剩余: {remaining:.1f}s")
            
            self.logger.log(self.level, message)
            self.last_log_percent = current_percent
            return True
        
        if self.last_log_percent < 0:
            self.last_log_percent = 0
            self.logger.log(self.level, f"{self.task_name} 开始，总计 {self.total} 项")
        
        return False
    
    def complete(self):
        """标记任务完成"""
        elapsed = time.perf_counter() - self.start_time
        speed = self.total / elapsed if elapsed > 0 else 0
        
        message = (f"{self.task_name} 完成: {self.current}/{self.total} 项，"
                  f"总耗时: {elapsed:.1f}s, "
                  f"平均速度: {speed:.2f}/s")
        
        self.logger.log(self.level, message)


class SimpleMetricLogger:
    """
    简洁指标日志记录器
    用于记录关键指标
    """
    
    def __init__(self,
                 logger: Optional[logging.Logger] = None,
                 prefix: str = ""):
        self.logger = logger or get_logger()
        self.prefix = prefix
        self.metrics: dict = {}
    
    def record(self, key: str, value: Any, unit: str = ""):
        """记录指标"""
        self.metrics[key] = (value, unit)
    
    def log(self, level: str = "INFO"):
        """输出所有指标"""
        if not self.metrics:
            return
        
        parts = []
        for key, (value, unit) in self.metrics.items():
            if isinstance(value, float):
                parts.append(f"{key}: {value:.4f}{unit}")
            else:
                parts.append(f"{key}: {value}{unit}")
        
        message = f"{self.prefix} | ".join(parts) if self.prefix else " | ".join(parts)
        self.logger.log(getattr(logging, level.upper()), message)
        
        self.metrics.clear()


def log_metrics(metrics: dict,
                logger: Optional[logging.Logger] = None,
                level: str = "INFO"):
    """
    简洁记录指标
    
    Args:
        metrics: 指标字典
        logger: 日志记录器
        level: 日志级别
    """
    metric_logger = SimpleMetricLogger(logger)
    for key, value in metrics.items():
        if isinstance(value, tuple):
            metric_logger.record(key, value[0], value[1] if len(value) > 1 else "")
        else:
            metric_logger.record(key, value)
    metric_logger.log(level)


def log_stage(stage_name: str,
              logger: Optional[logging.Logger] = None,
              level: str = "INFO"):
    """
    记录阶段开始/结束的装饰器
    
    Args:
        stage_name: 阶段名称
        logger: 日志记录器
        level: 日志级别
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            log_instance = logger or get_logger()
            log_level = getattr(logging, level.upper())
            
            log_instance.log(log_level, f"{'='*20} {stage_name} 开始 {'='*20}")
            
            start_time = time.perf_counter()
            
            try:
                result = func(*args, **kwargs)
                elapsed = time.perf_counter() - start_time
                
                log_instance.log(log_level, f"{'='*20} {stage_name} 完成 "
                                 f"(耗时: {elapsed:.2f}s) {'='*20}")
                
                return result
            except Exception as e:
                elapsed = time.perf_counter() - start_time
                log_instance.error(f"{'='*20} {stage_name} 失败 "
                                   f"(耗时: {elapsed:.2f}s) {'='*20}")
                raise e
        
        return wrapper
    return decorator
