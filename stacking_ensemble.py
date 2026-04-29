import os
import numpy as np
from typing import Dict, Tuple, List, Optional, Any, Union
from dataclasses import dataclass
import joblib
from copy import deepcopy

from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

import lightgbm as lgb


@dataclass
class StackingConfig:
    cv_folds: int = 5
    random_state: int = 42
    use_probabilities: bool = True
    shuffle: bool = True
    base_models: List[Dict] = None
    meta_model: Dict = None
    
    def __post_init__(self):
        if self.base_models is None:
            self.base_models = [
                {'name': 'lightgbm_1', 'type': 'lightgbm', 
                 'params': {'learning_rate': 0.05, 'max_depth': 7, 'num_leaves': 31}},
                {'name': 'lightgbm_2', 'type': 'lightgbm',
                 'params': {'learning_rate': 0.03, 'max_depth': 9, 'num_leaves': 63}},
                {'name': 'random_forest', 'type': 'random_forest',
                 'params': {'n_estimators': 100, 'max_depth': 10}},
                {'name': 'svm', 'type': 'svm',
                 'params': {'C': 1.0, 'kernel': 'rbf', 'probability': True}}
            ]
        
        if self.meta_model is None:
            self.meta_model = {
                'type': 'logistic_regression',
                'params': {'max_iter': 500, 'multi_class': 'auto'}
            }


class BaseModelWrapper:
    """基模型包装器"""
    
    def __init__(self, name: str, model_type: str, params: Dict,
                 random_state: int = 42):
        self.name = name
        self.model_type = model_type
        self.params = params
        self.random_state = random_state
        self.model = None
        self.scaler = None
        self._init_model()
    
    def _init_model(self):
        """初始化模型"""
        params = deepcopy(self.params)
        if 'random_state' not in params and self.model_type not in ['svm']:
            params['random_state'] = self.random_state
        
        if self.model_type == 'lightgbm':
            self.model = lgb.LGBMClassifier(
                n_estimators=100,
                verbosity=-1,
                **params
            )
        elif self.model_type == 'random_forest':
            self.model = RandomForestClassifier(**params)
        elif self.model_type == 'svm':
            self.model = SVC(**params)
        elif self.model_type == 'logistic_regression':
            self.model = LogisticRegression(**params)
        else:
            raise ValueError(f"不支持的模型类型: {self.model_type}")
        
        self.scaler = StandardScaler()
    
    def fit(self, X: np.ndarray, y: np.ndarray):
        """训练模型"""
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """预测类别"""
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """预测概率"""
        X_scaled = self.scaler.transform(X)
        if hasattr(self.model, 'predict_proba'):
            return self.model.predict_proba(X_scaled)
        else:
            predictions = self.model.predict(X_scaled)
            n_classes = len(np.unique(predictions))
            proba = np.zeros((len(predictions), n_classes))
            for i, pred in enumerate(predictions):
                proba[i, int(pred)] = 1.0
            return proba


class StackingEnsemble:
    """
    Stacking集成学习器
    提升检测鲁棒性，结合多个基模型的优势
    """
    
    def __init__(self, config: Optional[StackingConfig] = None):
        self.config = config or StackingConfig()
        self.base_models: List[BaseModelWrapper] = []
        self.meta_model: Optional[BaseModelWrapper] = None
        self.label_encoder: Optional[LabelEncoder] = None
        self.feature_scaler: Optional[StandardScaler] = None
        self.is_trained: bool = False
        self._init_models()
    
    def _init_models(self):
        """初始化基模型和元模型"""
        for model_config in self.config.base_models:
            wrapper = BaseModelWrapper(
                name=model_config['name'],
                model_type=model_config['type'],
                params=model_config['params'],
                random_state=self.config.random_state
            )
            self.base_models.append(wrapper)
        
        meta_config = self.config.meta_model
        self.meta_model = BaseModelWrapper(
            name='meta_' + meta_config['type'],
            model_type=meta_config['type'],
            params=meta_config['params'],
            random_state=self.config.random_state
        )
        
        self.label_encoder = LabelEncoder()
        self.feature_scaler = StandardScaler()
    
    def _get_cv_splitter(self) -> Union[StratifiedKFold, KFold]:
        """获取交叉验证分割器"""
        if self.config.shuffle:
            return StratifiedKFold(
                n_splits=self.config.cv_folds,
                shuffle=True,
                random_state=self.config.random_state
            )
        else:
            return StratifiedKFold(
                n_splits=self.config.cv_folds,
                shuffle=False
            )
    
    def _generate_meta_features(self, X: np.ndarray, y: np.ndarray,
                                 cv: StratifiedKFold) -> Tuple[np.ndarray, List[Dict]]:
        """
        生成元特征（使用交叉验证避免过拟合）
        
        Args:
            X: 原始特征
            y: 标签
            cv: 交叉验证分割器
            
        Returns:
            (元特征矩阵, 各折的训练模型列表)
        """
        n_samples = X.shape[0]
        n_models = len(self.base_models)
        
        y_encoded = self.label_encoder.fit_transform(y)
        n_classes = len(np.unique(y_encoded))
        
        if self.config.use_probabilities:
            meta_features = np.zeros((n_samples, n_models * n_classes))
        else:
            meta_features = np.zeros((n_samples, n_models))
        
        fold_models = [[] for _ in range(n_models)]
        
        for fold_idx, (train_idx, val_idx) in enumerate(cv.split(X, y)):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train = y_encoded[train_idx]
            
            for model_idx, model in enumerate(self.base_models):
                model_clone = deepcopy(model)
                model_clone.fit(X_train, y_train)
                
                if self.config.use_probabilities:
                    val_proba = model_clone.predict_proba(X_val)
                    start_col = model_idx * n_classes
                    end_col = start_col + n_classes
                    meta_features[val_idx, start_col:end_col] = val_proba
                else:
                    val_pred = model_clone.predict(X_val)
                    meta_features[val_idx, model_idx] = val_pred
                
                fold_models[model_idx].append(model_clone)
        
        return meta_features, fold_models
    
    def _train_final_models(self, X: np.ndarray, y: np.ndarray,
                             fold_models: List[List[BaseModelWrapper]]):
        """
        使用全部数据训练最终的基模型（取各折模型的平均或直接训练）
        
        Args:
            X: 全部特征
            y: 全部标签
            fold_models: 各折的模型
        """
        y_encoded = self.label_encoder.transform(y)
        
        for model_idx in range(len(self.base_models)):
            final_model = deepcopy(self.base_models[model_idx])
            final_model.fit(X, y_encoded)
            self.base_models[model_idx] = final_model
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> Dict:
        """
        训练Stacking集成模型
        
        Args:
            X: 特征矩阵
            y: 标签向量
            
        Returns:
            训练结果字典
        """
        X_scaled = self.feature_scaler.fit_transform(X)
        
        cv = self._get_cv_splitter()
        
        meta_features, fold_models = self._generate_meta_features(X_scaled, y, cv)
        
        y_encoded = self.label_encoder.transform(y)
        
        self.meta_model.fit(meta_features, y_encoded)
        
        self._train_final_models(X_scaled, y, fold_models)
        
        self.is_trained = True
        
        train_pred = self.predict(X)
        train_acc = accuracy_score(y, train_pred)
        
        results = {
            'train_accuracy': train_acc,
            'meta_features_shape': meta_features.shape,
            'base_models_count': len(self.base_models)
        }
        
        return results
    
    def _extract_meta_features(self, X: np.ndarray) -> np.ndarray:
        """
        从基模型提取元特征（用于预测阶段）
        
        Args:
            X: 特征矩阵
            
        Returns:
            元特征矩阵
        """
        n_samples = X.shape[0]
        n_models = len(self.base_models)
        
        first_proba = self.base_models[0].predict_proba(X[:1])
        n_classes = first_proba.shape[1]
        
        if self.config.use_probabilities:
            meta_features = np.zeros((n_samples, n_models * n_classes))
            
            for model_idx, model in enumerate(self.base_models):
                proba = model.predict_proba(X)
                start_col = model_idx * n_classes
                end_col = start_col + n_classes
                meta_features[:, start_col:end_col] = proba
        else:
            meta_features = np.zeros((n_samples, n_models))
            
            for model_idx, model in enumerate(self.base_models):
                pred = model.predict(X)
                meta_features[:, model_idx] = pred
        
        return meta_features
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        预测类别
        
        Args:
            X: 特征矩阵
            
        Returns:
            预测类别数组
        """
        if not self.is_trained:
            raise ValueError("模型未训练，请先调用fit方法")
        
        X_scaled = self.feature_scaler.transform(X)
        
        meta_features = self._extract_meta_features(X_scaled)
        
        y_pred_encoded = self.meta_model.predict(meta_features)
        
        y_pred = self.label_encoder.inverse_transform(y_pred_encoded.astype(int))
        
        return y_pred
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        预测概率
        
        Args:
            X: 特征矩阵
            
        Returns:
            概率矩阵
        """
        if not self.is_trained:
            raise ValueError("模型未训练，请先调用fit方法")
        
        X_scaled = self.feature_scaler.transform(X)
        
        meta_features = self._extract_meta_features(X_scaled)
        
        return self.meta_model.predict_proba(meta_features)
    
    def predict_with_base_models(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        """
        获取各个基模型的预测结果
        
        Args:
            X: 特征矩阵
            
        Returns:
            各模型预测结果字典
        """
        if not self.is_trained:
            raise ValueError("模型未训练，请先调用fit方法")
        
        X_scaled = self.feature_scaler.transform(X)
        
        results = {}
        
        for model in self.base_models:
            results[f'{model.name}_pred'] = model.predict(X_scaled)
            if hasattr(model.model, 'predict_proba'):
                results[f'{model.name}_proba'] = model.predict_proba(X_scaled)
        
        results['stacking_pred'] = self.predict(X)
        results['stacking_proba'] = self.predict_proba(X)
        
        return results
    
    def evaluate(self, X: np.ndarray, y: np.ndarray,
                 average: str = 'weighted') -> Dict:
        """
        模型评估
        
        Args:
            X: 特征矩阵
            y: 真实标签
            average: 多分类平均方式
            
        Returns:
            评估指标字典
        """
        y_pred = self.predict(X)
        
        metrics = {
            'accuracy': accuracy_score(y, y_pred),
            'precision': precision_score(y, y_pred, average=average, zero_division=0),
            'recall': recall_score(y, y_pred, average=average, zero_division=0),
            'f1_score': f1_score(y, y_pred, average=average, zero_division=0),
            'confusion_matrix': confusion_matrix(y, y_pred).tolist()
        }
        
        return metrics
    
    def evaluate_base_models(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Dict]:
        """
        评估各个基模型的性能
        
        Args:
            X: 特征矩阵
            y: 真实标签
            
        Returns:
            各模型评估结果字典
        """
        results = {}
        
        X_scaled = self.feature_scaler.transform(X)
        
        for model in self.base_models:
            y_pred = model.predict(X_scaled)
            
            if self.label_encoder is not None:
                y_pred = self.label_encoder.inverse_transform(y_pred.astype(int))
            
            results[model.name] = {
                'accuracy': accuracy_score(y, y_pred),
                'f1_score': f1_score(y, y_pred, average='weighted', zero_division=0)
            }
        
        return results
    
    def save(self, filepath: str):
        """
        保存模型
        
        Args:
            filepath: 保存路径
        """
        if not self.is_trained:
            raise ValueError("模型未训练，无法保存")
        
        save_data = {
            'config': self.config,
            'base_models': self.base_models,
            'meta_model': self.meta_model,
            'label_encoder': self.label_encoder,
            'feature_scaler': self.feature_scaler,
            'is_trained': self.is_trained
        }
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(save_data, filepath)
    
    @classmethod
    def load(cls, filepath: str) -> 'StackingEnsemble':
        """
        加载模型
        
        Args:
            filepath: 模型路径
            
        Returns:
            加载的模型实例
        """
        save_data = joblib.load(filepath)
        
        instance = cls(save_data['config'])
        instance.base_models = save_data['base_models']
        instance.meta_model = save_data['meta_model']
        instance.label_encoder = save_data['label_encoder']
        instance.feature_scaler = save_data['feature_scaler']
        instance.is_trained = save_data['is_trained']
        
        return instance


def create_stacking_from_config(config: Dict) -> StackingEnsemble:
    """从配置创建Stacking集成模型"""
    stacking_config_dict = config.get('stacking', {})
    
    base_models_config = stacking_config_dict.get('base_models', [])
    meta_model_config = stacking_config_dict.get('meta_model', {})
    
    stacking_config = StackingConfig(
        cv_folds=stacking_config_dict.get('cv_folds', 5),
        random_state=stacking_config_dict.get('random_state', 42),
        use_probabilities=True,
        shuffle=True,
        base_models=base_models_config if base_models_config else None,
        meta_model=meta_model_config if meta_model_config else None
    )
    
    return StackingEnsemble(stacking_config)
