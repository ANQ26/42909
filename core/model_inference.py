"""
模型推理模块
优化的LightGBM、Stacking集成、模型管理器
"""

import os
import numpy as np
from typing import Dict, Tuple, List, Optional, Any, Union
from dataclasses import dataclass, asdict
from copy import deepcopy
import joblib
import time

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

import lightgbm as lgb

from .config import LightGBMConfig, StackingConfig
from .exceptions import (
    ModelInferenceError, ModelLoadError, ConfigurationError,
    handle_exception
)
from .logger import get_logger, log_execution_time, ProgressLogger, log_metrics
from .data_processing import BatchIterator


MODEL_REGISTRY: Dict[str, type] = {}


def register_model(model_type: str):
    """模型注册装饰器"""
    def decorator(cls):
        MODEL_REGISTRY[model_type] = cls
        return cls
    return decorator


@register_model('lightgbm')
class OptimizedLightGBM:
    """
    优化的LightGBM分类器
    带异常处理、性能优化
    """
    
    def __init__(self, config: Optional[LightGBMConfig] = None):
        self.config = config or LightGBMConfig()
        self.logger = get_logger()
        
        self.model: Optional[lgb.LGBMClassifier] = None
        self.scaler: Optional[StandardScaler] = None
        self.label_encoder: Optional[LabelEncoder] = None
        self.feature_names: List[str] = []
        self.classes_: List = []
        self.is_trained = False
        self.training_history: Dict = {}
    
    def _init_model(self) -> lgb.LGBMClassifier:
        """初始化LightGBM模型"""
        params = asdict(self.config)
        
        params_to_remove = ['early_stopping_rounds', 'validation_fraction', 'use_gpu']
        for param in params_to_remove:
            if param in params:
                del params[param]
        
        if self.config.use_gpu:
            params['device'] = 'gpu'
        
        return lgb.LGBMClassifier(
            **params,
            importance_type='gain',
            n_jobs=-1
        )
    
    @log_execution_time(level="INFO")
    def fit(self, X: np.ndarray, y: np.ndarray,
            feature_names: Optional[List[str]] = None,
            validation_data: Optional[Tuple[np.ndarray, np.ndarray]] = None,
            sample_weight: Optional[np.ndarray] = None) -> Dict:
        """
        训练模型
        
        Args:
            X: 特征矩阵
            y: 标签
            feature_names: 特征名称
            validation_data: 验证数据
            sample_weight: 样本权重
            
        Returns:
            训练结果
        """
        self.logger.info(f"开始训练LightGBM模型，样本数: {len(X)}, 特征数: {X.shape[1]}")
        
        if feature_names is not None:
            self.feature_names = feature_names
        
        try:
            if self.scaler is None:
                self.scaler = StandardScaler()
                X_scaled = self.scaler.fit_transform(X)
            else:
                X_scaled = self.scaler.transform(X)
            
            if self.label_encoder is None:
                self.label_encoder = LabelEncoder()
                y_encoded = self.label_encoder.fit_transform(y)
                self.classes_ = self.label_encoder.classes_.tolist()
            else:
                y_encoded = self.label_encoder.transform(y)
            
            if validation_data is not None:
                X_val, y_val = validation_data
                X_val_scaled = self.scaler.transform(X_val)
                y_val_encoded = self.label_encoder.transform(y_val)
                eval_set = [(X_val_scaled, y_val_encoded)]
            else:
                X_train, X_val, y_train, y_val = train_test_split(
                    X_scaled, y_encoded,
                    test_size=self.config.validation_fraction,
                    random_state=self.config.random_state,
                    stratify=y_encoded
                )
                X_scaled = X_train
                y_encoded = y_train
                eval_set = [(X_val, y_val)]
            
            self.model = self._init_model()
            
            callbacks = []
            if self.config.early_stopping_rounds > 0:
                callbacks.append(
                    lgb.early_stopping(
                        stopping_rounds=self.config.early_stopping_rounds,
                        verbose=False
                    )
                )
            
            self.model.fit(
                X_scaled, y_encoded,
                eval_set=eval_set,
                sample_weight=sample_weight,
                callbacks=callbacks
            )
            
            self.is_trained = True
            
            train_score = self.model.score(X_scaled, y_encoded)
            
            results = {
                'best_iteration': getattr(self.model, 'best_iteration_', self.config.n_estimators),
                'train_score': float(train_score),
                'num_classes': len(self.classes_),
                'feature_count': X.shape[1]
            }
            
            if validation_data is not None:
                val_score = self.model.score(X_val_scaled, y_val_encoded)
                results['val_score'] = float(val_score)
            
            self.logger.info(f"LightGBM训练完成，训练准确率: {train_score:.4f}")
            
            return results
            
        except Exception as e:
            raise ModelInferenceError("LightGBM", f"训练失败: {e}")
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        预测类别
        
        Args:
            X: 特征矩阵
            
        Returns:
            预测类别数组
        """
        if not self.is_trained:
            raise ModelInferenceError("LightGBM", "模型未训练")
        
        try:
            X_scaled = self.scaler.transform(X)
            y_pred = self.model.predict(X_scaled)
            
            if self.label_encoder is not None:
                y_pred = self.label_encoder.inverse_transform(y_pred.astype(int))
            
            return y_pred
            
        except Exception as e:
            raise ModelInferenceError("LightGBM", f"预测失败: {e}")
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        预测概率
        
        Args:
            X: 特征矩阵
            
        Returns:
            概率矩阵
        """
        if not self.is_trained:
            raise ModelInferenceError("LightGBM", "模型未训练")
        
        try:
            X_scaled = self.scaler.transform(X)
            return self.model.predict_proba(X_scaled)
        except Exception as e:
            raise ModelInferenceError("LightGBM", f"概率预测失败: {e}")
    
    def evaluate(self, X: np.ndarray, y: np.ndarray,
                 average: str = 'weighted') -> Dict:
        """
        模型评估
        
        Args:
            X: 特征矩阵
            y: 真实标签
            average: 平均方式
            
        Returns:
            评估指标字典
        """
        try:
            y_pred = self.predict(X)
            y_proba = self.predict_proba(X)
            
            metrics = {
                'accuracy': float(accuracy_score(y, y_pred)),
                'precision': float(precision_score(y, y_pred, average=average, zero_division=0)),
                'recall': float(recall_score(y, y_pred, average=average, zero_division=0)),
                'f1_score': float(f1_score(y, y_pred, average=average, zero_division=0)),
                'confusion_matrix': confusion_matrix(y, y_pred).tolist()
            }
            
            self.logger.info(
                f"LightGBM评估结果 - 准确率: {metrics['accuracy']:.4f}, "
                f"F1分数: {metrics['f1_score']:.4f}"
            )
            
            return metrics
            
        except Exception as e:
            raise ModelInferenceError("LightGBM", f"评估失败: {e}")
    
    def get_feature_importance(self, top_n: int = 20) -> Dict[str, float]:
        """获取特征重要性"""
        if not self.is_trained or self.model is None:
            return {}
        
        importance = self.model.feature_importances_
        
        if self.feature_names and len(self.feature_names) == len(importance):
            feature_importance = dict(zip(self.feature_names, importance))
        else:
            feature_importance = {f'feature_{i}': float(imp) for i, imp in enumerate(importance)}
        
        sorted_importance = dict(sorted(
            feature_importance.items(),
            key=lambda x: x[1],
            reverse=True
        )[:top_n])
        
        return sorted_importance
    
    def save(self, filepath: str):
        """保存模型"""
        if not self.is_trained:
            raise ModelLoadError(filepath, "模型未训练，无法保存")
        
        save_data = {
            'model': self.model,
            'scaler': self.scaler,
            'label_encoder': self.label_encoder,
            'feature_names': self.feature_names,
            'classes': self.classes_,
            'config': self.config,
            'is_trained': self.is_trained
        }
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(save_data, filepath)
        
        self.logger.info(f"LightGBM模型已保存到: {filepath}")
    
    @classmethod
    def load(cls, filepath: str) -> 'OptimizedLightGBM':
        """加载模型"""
        if not os.path.exists(filepath):
            raise ModelLoadError(filepath, "模型文件不存在")
        
        try:
            save_data = joblib.load(filepath)
            
            instance = cls(save_data['config'])
            instance.model = save_data['model']
            instance.scaler = save_data['scaler']
            instance.label_encoder = save_data['label_encoder']
            instance.feature_names = save_data.get('feature_names', [])
            instance.classes_ = save_data.get('classes', [])
            instance.is_trained = save_data['is_trained']
            
            return instance
            
        except Exception as e:
            raise ModelLoadError(filepath, f"模型加载失败: {e}")


@register_model('random_forest')
class RandomForestWrapper:
    """随机森林包装器"""
    
    def __init__(self, params: Dict, random_state: int = 42):
        self.params = params
        self.random_state = random_state
        self.model = None
        self.scaler = None
        self.label_encoder = None
        self.is_trained = False
    
    def fit(self, X: np.ndarray, y: np.ndarray):
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        
        self.label_encoder = LabelEncoder()
        y_encoded = self.label_encoder.fit_transform(y)
        
        params = deepcopy(self.params)
        params.setdefault('random_state', self.random_state)
        params.setdefault('n_jobs', -1)
        
        self.model = RandomForestClassifier(**params)
        self.model.fit(X_scaled, y_encoded)
        self.is_trained = True
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_trained:
            raise ValueError("模型未训练")
        
        X_scaled = self.scaler.transform(X)
        y_pred = self.model.predict(X_scaled)
        return self.label_encoder.inverse_transform(y_pred.astype(int))
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.is_trained:
            raise ValueError("模型未训练")
        
        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)


@register_model('svm')
class SVMWrapper:
    """SVM包装器"""
    
    def __init__(self, params: Dict, random_state: int = 42):
        self.params = params
        self.random_state = random_state
        self.model = None
        self.scaler = None
        self.label_encoder = None
        self.is_trained = False
    
    def fit(self, X: np.ndarray, y: np.ndarray):
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        
        self.label_encoder = LabelEncoder()
        y_encoded = self.label_encoder.fit_transform(y)
        
        params = deepcopy(self.params)
        params.setdefault('random_state', self.random_state)
        
        self.model = SVC(**params)
        self.model.fit(X_scaled, y_encoded)
        self.is_trained = True
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_trained:
            raise ValueError("模型未训练")
        
        X_scaled = self.scaler.transform(X)
        y_pred = self.model.predict(X_scaled)
        return self.label_encoder.inverse_transform(y_pred.astype(int))
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.is_trained:
            raise ValueError("模型未训练")
        
        if not hasattr(self.model, 'predict_proba'):
            predictions = self.predict(X)
            n_classes = len(self.label_encoder.classes_)
            proba = np.zeros((len(predictions), n_classes))
            for i, pred in enumerate(predictions):
                class_idx = np.where(self.label_encoder.classes_ == pred)[0][0]
                proba[i, class_idx] = 1.0
            return proba
        
        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)


@register_model('logistic_regression')
class LogisticRegressionWrapper:
    """逻辑回归包装器"""
    
    def __init__(self, params: Dict, random_state: int = 42):
        self.params = params
        self.random_state = random_state
        self.model = None
        self.scaler = None
        self.label_encoder = None
        self.is_trained = False
    
    def fit(self, X: np.ndarray, y: np.ndarray):
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        
        self.label_encoder = LabelEncoder()
        y_encoded = self.label_encoder.fit_transform(y)
        
        params = deepcopy(self.params)
        params.setdefault('random_state', self.random_state)
        params.setdefault('n_jobs', -1)
        
        self.model = LogisticRegression(**params)
        self.model.fit(X_scaled, y_encoded)
        self.is_trained = True
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_trained:
            raise ValueError("模型未训练")
        
        X_scaled = self.scaler.transform(X)
        y_pred = self.model.predict(X_scaled)
        return self.label_encoder.inverse_transform(y_pred.astype(int))
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.is_trained:
            raise ValueError("模型未训练")
        
        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)


class StackingEnsembleV2:
    """
    改进的Stacking集成
    更高效、更健壮
    """
    
    def __init__(self, config: Optional[StackingConfig] = None):
        self.config = config or StackingConfig()
        self.logger = get_logger()
        
        self.base_models: List[Any] = []
        self.meta_model: Optional[Any] = None
        self.label_encoder: Optional[LabelEncoder] = None
        self.feature_scaler: Optional[StandardScaler] = None
        self.classes_: List = []
        self.is_trained = False
        
        self._init_models()
    
    def _init_models(self):
        """初始化基模型和元模型"""
        for model_config in self.config.base_models:
            model_type = model_config['type']
            params = model_config.get('params', {})
            
            if model_type == 'lightgbm':
                lgbm_config = LightGBMConfig(**params)
                model = OptimizedLightGBM(lgbm_config)
            elif model_type in MODEL_REGISTRY:
                model_class = MODEL_REGISTRY[model_type]
                model = model_class(params, self.config.random_state)
            else:
                self.logger.warning(f"未知模型类型: {model_type}，跳过")
                continue
            
            self.base_models.append((model_config['name'], model))
        
        meta_config = self.config.meta_model
        meta_type = meta_config['type']
        meta_params = meta_config.get('params', {})
        
        if meta_type in MODEL_REGISTRY:
            meta_class = MODEL_REGISTRY[meta_type]
            self.meta_model = meta_class(meta_params, self.config.random_state)
        else:
            self.meta_model = LogisticRegressionWrapper(meta_params, self.config.random_state)
        
        self.label_encoder = LabelEncoder()
        self.feature_scaler = StandardScaler()
        
        self.logger.info(f"Stacking集成初始化完成: {len(self.base_models)} 个基模型")
    
    @log_execution_time(level="INFO")
    def fit(self, X: np.ndarray, y: np.ndarray) -> Dict:
        """
        训练Stacking模型
        
        Args:
            X: 特征矩阵
            y: 标签
            
        Returns:
            训练结果
        """
        self.logger.info(f"开始训练Stacking集成，样本数: {len(X)}")
        
        try:
            X_scaled = self.feature_scaler.fit_transform(X)
            y_encoded = self.label_encoder.fit_transform(y)
            self.classes_ = self.label_encoder.classes_.tolist()
            
            cv = StratifiedKFold(
                n_splits=self.config.cv_folds,
                shuffle=self.config.shuffle,
                random_state=self.config.random_state if self.config.shuffle else None
            )
            
            n_samples = X.shape[0]
            n_models = len(self.base_models)
            
            first_proba = None
            n_classes = len(np.unique(y_encoded))
            
            if self.config.use_probabilities:
                meta_features = np.zeros((n_samples, n_models * n_classes))
            else:
                meta_features = np.zeros((n_samples, n_models))
            
            fold_models_per_base = [[] for _ in range(n_models)]
            
            for fold_idx, (train_idx, val_idx) in enumerate(cv.split(X_scaled, y_encoded)):
                self.logger.debug(f"训练折 {fold_idx + 1}/{self.config.cv_folds}")
                
                X_train, X_val = X_scaled[train_idx], X_scaled[val_idx]
                y_train = y_encoded[train_idx]
                
                for model_idx, (name, model) in enumerate(self.base_models):
                    model_clone = deepcopy(model)
                    
                    if isinstance(model_clone, OptimizedLightGBM):
                        model_clone.fit(X_train, y_train)
                    else:
                        model_clone.fit(X_train, y_train)
                    
                    if self.config.use_probabilities:
                        val_proba = model_clone.predict_proba(X_val)
                        start_col = model_idx * n_classes
                        end_col = start_col + n_classes
                        meta_features[val_idx, start_col:end_col] = val_proba
                    else:
                        val_pred = model_clone.predict(X_val)
                        meta_features[val_idx, model_idx] = val_pred
                    
                    fold_models_per_base[model_idx].append(model_clone)
            
            self.logger.info("训练最终基模型...")
            for model_idx, (name, model) in enumerate(self.base_models):
                if isinstance(model, OptimizedLightGBM):
                    model.fit(X_scaled, y_encoded)
                else:
                    model.fit(X_scaled, y_encoded)
            
            self.logger.info("训练元模型...")
            self.meta_model.fit(meta_features, y)
            
            self.is_trained = True
            
            train_pred = self.predict(X)
            train_acc = accuracy_score(y, train_pred)
            
            results = {
                'train_accuracy': float(train_acc),
                'meta_features_shape': meta_features.shape,
                'base_models_count': len(self.base_models),
                'num_classes': len(self.classes_)
            }
            
            self.logger.info(f"Stacking训练完成，训练准确率: {train_acc:.4f}")
            
            return results
            
        except Exception as e:
            raise ModelInferenceError("Stacking", f"训练失败: {e}")
    
    def _extract_meta_features(self, X: np.ndarray) -> np.ndarray:
        """提取元特征"""
        n_samples = X.shape[0]
        n_models = len(self.base_models)
        
        n_classes = len(self.classes_)
        
        if self.config.use_probabilities:
            meta_features = np.zeros((n_samples, n_models * n_classes))
            
            for model_idx, (name, model) in enumerate(self.base_models):
                proba = model.predict_proba(X)
                start_col = model_idx * n_classes
                end_col = start_col + n_classes
                meta_features[:, start_col:end_col] = proba
        else:
            meta_features = np.zeros((n_samples, n_models))
            
            for model_idx, (name, model) in enumerate(self.base_models):
                pred = model.predict(X)
                meta_features[:, model_idx] = pred
        
        return meta_features
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """预测"""
        if not self.is_trained:
            raise ModelInferenceError("Stacking", "模型未训练")
        
        try:
            X_scaled = self.feature_scaler.transform(X)
            meta_features = self._extract_meta_features(X_scaled)
            return self.meta_model.predict(meta_features)
        except Exception as e:
            raise ModelInferenceError("Stacking", f"预测失败: {e}")
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """预测概率"""
        if not self.is_trained:
            raise ModelInferenceError("Stacking", "模型未训练")
        
        try:
            X_scaled = self.feature_scaler.transform(X)
            meta_features = self._extract_meta_features(X_scaled)
            return self.meta_model.predict_proba(meta_features)
        except Exception as e:
            raise ModelInferenceError("Stacking", f"概率预测失败: {e}")
    
    def evaluate(self, X: np.ndarray, y: np.ndarray,
                 average: str = 'weighted') -> Dict:
        """评估"""
        try:
            y_pred = self.predict(X)
            
            metrics = {
                'accuracy': float(accuracy_score(y, y_pred)),
                'precision': float(precision_score(y, y_pred, average=average, zero_division=0)),
                'recall': float(recall_score(y, y_pred, average=average, zero_division=0)),
                'f1_score': float(f1_score(y, y_pred, average=average, zero_division=0)),
            }
            
            self.logger.info(
                f"Stacking评估结果 - 准确率: {metrics['accuracy']:.4f}, "
                f"F1分数: {metrics['f1_score']:.4f}"
            )
            
            return metrics
            
        except Exception as e:
            raise ModelInferenceError("Stacking", f"评估失败: {e}")
    
    def save(self, filepath: str):
        """保存模型"""
        if not self.is_trained:
            raise ModelLoadError(filepath, "模型未训练，无法保存")
        
        save_data = {
            'config': self.config,
            'base_models': self.base_models,
            'meta_model': self.meta_model,
            'label_encoder': self.label_encoder,
            'feature_scaler': self.feature_scaler,
            'classes': self.classes_,
            'is_trained': self.is_trained
        }
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(save_data, filepath)
        
        self.logger.info(f"Stacking模型已保存到: {filepath}")
    
    @classmethod
    def load(cls, filepath: str) -> 'StackingEnsembleV2':
        """加载模型"""
        if not os.path.exists(filepath):
            raise ModelLoadError(filepath, "模型文件不存在")
        
        try:
            save_data = joblib.load(filepath)
            
            instance = cls(save_data['config'])
            instance.base_models = save_data['base_models']
            instance.meta_model = save_data['meta_model']
            instance.label_encoder = save_data['label_encoder']
            instance.feature_scaler = save_data['feature_scaler']
            instance.classes_ = save_data.get('classes', [])
            instance.is_trained = save_data['is_trained']
            
            return instance
            
        except Exception as e:
            raise ModelLoadError(filepath, f"模型加载失败: {e}")


class ModelManager:
    """
    模型管理器
    统一管理训练、推理、保存、加载
    """
    
    def __init__(self, config: Dict):
        self.config = config
        self.logger = get_logger()
        
        self.use_stacking = config.get('stacking', {}).get('enabled', True)
        self.model = None
        self.feature_extractor = None
        self.preprocessor = None
        self.classes = config.get('data', {}).get('classes', ['normal', 'scratch', 'crack'])
    
    def init_model(self):
        """初始化模型"""
        if self.use_stacking:
            self.logger.info("使用Stacking集成模型")
            from .config import _dict_to_dataclass, StackingConfig
            stacking_config = _dict_to_dataclass(
                self.config.get('stacking', {}),
                StackingConfig
            )
            self.model = StackingEnsembleV2(stacking_config)
        else:
            self.logger.info("使用LightGBM单一模型")
            from .config import _dict_to_dataclass, LightGBMConfig
            lgbm_config = _dict_to_dataclass(
                self.config.get('lightgbm', {}),
                LightGBMConfig
            )
            self.model = OptimizedLightGBM(lgbm_config)
    
    @log_execution_time(level="INFO")
    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              X_val: Optional[np.ndarray] = None,
              y_val: Optional[np.ndarray] = None,
              feature_names: Optional[List[str]] = None) -> Dict:
        """
        训练模型
        
        Args:
            X_train: 训练特征
            y_train: 训练标签
            X_val: 验证特征（可选）
            y_val: 验证标签（可选）
            feature_names: 特征名称
            
        Returns:
            训练结果
        """
        if self.model is None:
            self.init_model()
        
        self.logger.info(f"开始训练，训练样本数: {len(X_train)}")
        if X_val is not None:
            self.logger.info(f"验证样本数: {len(X_val)}")
        
        if isinstance(self.model, OptimizedLightGBM):
            validation_data = (X_val, y_val) if X_val is not None else None
            results = self.model.fit(
                X_train, y_train,
                feature_names=feature_names,
                validation_data=validation_data
            )
        else:
            results = self.model.fit(X_train, y_train)
        
        if X_val is not None and y_val is not None:
            val_metrics = self.model.evaluate(X_val, y_val)
            results['validation_metrics'] = val_metrics
        
        return results
    
    def predict(self, X: np.ndarray,
                return_proba: bool = False) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """
        预测
        
        Args:
            X: 特征矩阵
            return_proba: 是否返回概率
            
        Returns:
            预测结果或(预测结果, 概率)
        """
        if self.model is None or not self.model.is_trained:
            raise ModelInferenceError("ModelManager", "模型未加载或未训练")
        
        y_pred = self.model.predict(X)
        
        if return_proba:
            y_proba = self.model.predict_proba(X)
            return y_pred, y_proba
        
        return y_pred
    
    def predict_with_details(self, X: np.ndarray) -> Dict:
        """
        带详细信息的预测
        
        Args:
            X: 特征矩阵
            
        Returns:
            详细预测结果
        """
        y_pred, y_proba = self.predict(X, return_proba=True)
        
        results = {
            'predictions': y_pred.tolist() if hasattr(y_pred, 'tolist') else y_pred,
            'probabilities': y_proba.tolist(),
            'classes': self.classes,
            'confidence': [float(max(proba)) for proba in y_proba]
        }
        
        if hasattr(self.model, 'base_models') and self.use_stacking:
            try:
                if isinstance(self.model, StackingEnsembleV2):
                    X_scaled = self.model.feature_scaler.transform(X)
                    
                    base_predictions = {}
                    for name, model in self.model.base_models:
                        base_pred = model.predict(X_scaled)
                        base_predictions[name] = base_pred.tolist()
                    
                    results['base_model_predictions'] = base_predictions
            except Exception as e:
                self.logger.debug(f"获取基模型预测失败: {e}")
        
        return results
    
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict:
        """评估模型"""
        if self.model is None or not self.model.is_trained:
            raise ModelInferenceError("ModelManager", "模型未加载或未训练")
        
        return self.model.evaluate(X, y)
    
    def save(self, filepath: str):
        """保存模型"""
        if self.model is None:
            raise ModelLoadError(filepath, "没有可保存的模型")
        
        save_data = {
            'model': self.model,
            'use_stacking': self.use_stacking,
            'classes': self.classes,
            'config': self.config
        }
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(save_data, filepath)
        
        self.logger.info(f"模型管理器已保存到: {filepath}")
    
    @classmethod
    def load(cls, filepath: str) -> 'ModelManager':
        """加载模型"""
        if not os.path.exists(filepath):
            raise ModelLoadError(filepath, "模型文件不存在")
        
        try:
            save_data = joblib.load(filepath)
            
            instance = cls(save_data['config'])
            instance.model = save_data['model']
            instance.use_stacking = save_data['use_stacking']
            instance.classes = save_data.get('classes', ['normal', 'scratch', 'crack'])
            
            return instance
            
        except Exception as e:
            raise ModelLoadError(filepath, f"模型加载失败: {e}")


def create_model_from_config(config: Dict) -> ModelManager:
    """从配置创建模型管理器"""
    return ModelManager(config)
