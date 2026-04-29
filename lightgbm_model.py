import os
import numpy as np
from typing import Dict, Tuple, List, Optional, Any
from dataclasses import dataclass, asdict
import joblib
import lightgbm as lgb
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score,
    roc_curve, precision_recall_curve
)
from sklearn.preprocessing import StandardScaler, LabelEncoder
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


@dataclass
class LightGBMConfig:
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
    metric: str = 'multi_logloss'
    verbosity: int = -1


class LightGBMClassifier:
    """
    LightGBM分类器，用于工业缺陷检测
    支持特征重要性分析、模型解释和可视化
    """
    
    def __init__(self, config: Optional[LightGBMConfig] = None):
        self.config = config or LightGBMConfig()
        self.model: Optional[lgb.LGBMClassifier] = None
        self.scaler: Optional[StandardScaler] = None
        self.label_encoder: Optional[LabelEncoder] = None
        self.feature_names: List[str] = []
        self.is_trained: bool = False
        self.training_history: Dict = {}
    
    def _init_model(self) -> lgb.LGBMClassifier:
        """初始化LightGBM模型"""
        params = asdict(self.config)
        
        params_to_remove = ['early_stopping_rounds', 'validation_fraction', 'metric']
        for param in params_to_remove:
            if param in params:
                del params[param]
        
        return lgb.LGBMClassifier(
            **params,
            importance_type='gain'
        )
    
    def fit(self, X: np.ndarray, y: np.ndarray,
            feature_names: Optional[List[str]] = None,
            validation_data: Optional[Tuple[np.ndarray, np.ndarray]] = None,
            sample_weight: Optional[np.ndarray] = None) -> Dict:
        """
        训练模型
        
        Args:
            X: 特征矩阵 (N_samples, N_features)
            y: 标签向量 (N_samples,)
            feature_names: 特征名称列表
            validation_data: 验证数据 (X_val, y_val)
            sample_weight: 样本权重
            
        Returns:
            训练结果字典
        """
        if feature_names is not None:
            self.feature_names = feature_names
        
        if self.scaler is None:
            self.scaler = StandardScaler()
            X_scaled = self.scaler.fit_transform(X)
        else:
            X_scaled = self.scaler.transform(X)
        
        if self.label_encoder is None:
            self.label_encoder = LabelEncoder()
            y_encoded = self.label_encoder.fit_transform(y)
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
        
        results = {
            'best_iteration': self.model.best_iteration_ if hasattr(self.model, 'best_iteration_') else self.config.n_estimators,
            'train_score': self.model.score(X_scaled, y_encoded),
            'feature_importance': self.get_feature_importance()
        }
        
        if validation_data is not None:
            results['val_score'] = self.model.score(X_val_scaled, y_val_encoded)
        
        return results
    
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
        
        X_scaled = self.scaler.transform(X)
        y_pred = self.model.predict(X_scaled)
        
        if self.label_encoder is not None:
            y_pred = self.label_encoder.inverse_transform(y_pred.astype(int))
        
        return y_pred
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        预测概率
        
        Args:
            X: 特征矩阵
            
        Returns:
            概率矩阵 (N_samples, N_classes)
        """
        if not self.is_trained:
            raise ValueError("模型未训练，请先调用fit方法")
        
        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)
    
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
        y_proba = self.predict_proba(X)
        
        if self.label_encoder is not None:
            y_encoded = self.label_encoder.transform(y)
            y_pred_encoded = self.label_encoder.transform(y_pred)
        else:
            y_encoded = y
            y_pred_encoded = y_pred
        
        metrics = {
            'accuracy': accuracy_score(y_encoded, y_pred_encoded),
            'precision': precision_score(y_encoded, y_pred_encoded, average=average, zero_division=0),
            'recall': recall_score(y_encoded, y_pred_encoded, average=average, zero_division=0),
            'f1_score': f1_score(y_encoded, y_pred_encoded, average=average, zero_division=0),
            'confusion_matrix': confusion_matrix(y_encoded, y_pred_encoded).tolist(),
            'classification_report': classification_report(y_encoded, y_pred_encoded, output_dict=True, zero_division=0)
        }
        
        if self.config.num_class == 2:
            try:
                metrics['roc_auc'] = roc_auc_score(y_encoded, y_proba[:, 1])
            except:
                pass
        else:
            try:
                metrics['roc_auc_ovr'] = roc_auc_score(y_encoded, y_proba, multi_class='ovr')
                metrics['roc_auc_ovo'] = roc_auc_score(y_encoded, y_proba, multi_class='ovo')
            except:
                pass
        
        return metrics
    
    def get_feature_importance(self, top_n: int = 20) -> Dict[str, float]:
        """
        获取特征重要性
        
        Args:
            top_n: 返回前N个最重要的特征
            
        Returns:
            特征重要性字典
        """
        if not self.is_trained or self.model is None:
            return {}
        
        importance = self.model.feature_importances_
        
        if self.feature_names and len(self.feature_names) == len(importance):
            feature_importance = dict(zip(self.feature_names, importance))
        else:
            feature_importance = {f'feature_{i}': imp for i, imp in enumerate(importance)}
        
        sorted_importance = dict(sorted(
            feature_importance.items(),
            key=lambda x: x[1],
            reverse=True
        )[:top_n])
        
        return sorted_importance
    
    def cross_validate(self, X: np.ndarray, y: np.ndarray,
                       cv_folds: int = 5,
                       shuffle: bool = True) -> Dict:
        """
        交叉验证
        
        Args:
            X: 特征矩阵
            y: 标签
            cv_folds: 折数
            shuffle: 是否打乱
            
        Returns:
            交叉验证结果
        """
        skf = StratifiedKFold(n_splits=cv_folds, shuffle=shuffle,
                              random_state=self.config.random_state)
        
        fold_scores = []
        fold_metrics = []
        
        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            fold_model = self.__class__(self.config)
            fold_model.fit(X_train, y_train, feature_names=self.feature_names)
            
            score = fold_model.model.score(
                fold_model.scaler.transform(X_val),
                fold_model.label_encoder.transform(y_val)
            )
            fold_scores.append(score)
            
            metrics = fold_model.evaluate(X_val, y_val)
            fold_metrics.append(metrics)
        
        results = {
            'cv_scores': fold_scores,
            'cv_mean': np.mean(fold_scores),
            'cv_std': np.std(fold_scores),
            'fold_metrics': fold_metrics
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
            'model': self.model,
            'scaler': self.scaler,
            'label_encoder': self.label_encoder,
            'feature_names': self.feature_names,
            'config': self.config,
            'is_trained': self.is_trained
        }
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(save_data, filepath)
    
    @classmethod
    def load(cls, filepath: str) -> 'LightGBMClassifier':
        """
        加载模型
        
        Args:
            filepath: 模型路径
            
        Returns:
            加载的模型实例
        """
        save_data = joblib.load(filepath)
        
        instance = cls(save_data['config'])
        instance.model = save_data['model']
        instance.scaler = save_data['scaler']
        instance.label_encoder = save_data['label_encoder']
        instance.feature_names = save_data['feature_names']
        instance.is_trained = save_data['is_trained']
        
        return instance
    
    def plot_feature_importance(self, top_n: int = 20,
                                 save_path: Optional[str] = None) -> plt.Figure:
        """
        绘制特征重要性图
        
        Args:
            top_n: 显示前N个特征
            save_path: 保存路径
            
        Returns:
            matplotlib图形对象
        """
        importance = self.get_feature_importance(top_n=top_n)
        
        if not importance:
            raise ValueError("没有特征重要性数据")
        
        features = list(importance.keys())
        scores = list(importance.values())
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        y_pos = np.arange(len(features))
        ax.barh(y_pos, scores, align='center')
        ax.set_yticks(y_pos)
        ax.set_yticklabels(features)
        ax.invert_yaxis()
        ax.set_xlabel('特征重要性 (Gain)')
        ax.set_title('LightGBM 特征重要性')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig
    
    def plot_confusion_matrix(self, X: np.ndarray, y: np.ndarray,
                               class_names: Optional[List[str]] = None,
                               save_path: Optional[str] = None) -> plt.Figure:
        """
        绘制混淆矩阵
        
        Args:
            X: 特征矩阵
            y: 真实标签
            class_names: 类别名称
            save_path: 保存路径
            
        Returns:
            matplotlib图形对象
        """
        y_pred = self.predict(X)
        
        if self.label_encoder is not None:
            y_encoded = self.label_encoder.transform(y)
            y_pred_encoded = self.label_encoder.transform(y_pred)
        else:
            y_encoded = y
            y_pred_encoded = y_pred
        
        cm = confusion_matrix(y_encoded, y_pred_encoded)
        
        if class_names is None:
            if self.label_encoder is not None:
                class_names = list(self.label_encoder.classes_)
            else:
                class_names = [str(i) for i in range(self.config.num_class)]
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names, ax=ax)
        
        ax.set_xlabel('预测类别')
        ax.set_ylabel('真实类别')
        ax.set_title('混淆矩阵 (归一化)')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig


def create_lightgbm_from_config(config: Dict) -> LightGBMClassifier:
    """从配置创建LightGBM分类器"""
    lgbm_config_dict = config.get('lightgbm', {})
    
    lgbm_config = LightGBMConfig(
        objective=lgbm_config_dict.get('objective', 'multiclass'),
        num_class=lgbm_config_dict.get('num_class', 3),
        learning_rate=lgbm_config_dict.get('learning_rate', 0.05),
        n_estimators=lgbm_config_dict.get('n_estimators', 200),
        max_depth=lgbm_config_dict.get('max_depth', 7),
        num_leaves=lgbm_config_dict.get('num_leaves', 31),
        min_data_in_leaf=lgbm_config_dict.get('min_data_in_leaf', 20),
        subsample=lgbm_config_dict.get('subsample', 0.8),
        colsample_bytree=lgbm_config_dict.get('colsample_bytree', 0.8),
        reg_alpha=lgbm_config_dict.get('reg_alpha', 0.1),
        reg_lambda=lgbm_config_dict.get('reg_lambda', 0.1),
        random_state=lgbm_config_dict.get('random_state', 42),
        early_stopping_rounds=lgbm_config_dict.get('early_stopping_rounds', 20),
        validation_fraction=lgbm_config_dict.get('validation_fraction', 0.2)
    )
    
    return LightGBMClassifier(lgbm_config)
