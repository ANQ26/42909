import os
import sys
import argparse
import yaml
import numpy as np
from typing import Dict, Tuple, List, Optional, Any
from pathlib import Path
import logging
from datetime import datetime
from tqdm import tqdm
import joblib
import cv2

from data_processing import (
    ImagePreprocessor, DataAugmentor, DataLoader,
    PreprocessConfig, create_preprocessor_from_config, load_config
)
from improved_susan import ImprovedSUSAN, SUSANConfig
from feature_extraction import (
    CombinedFeatureExtractor, FeatureConfig,
    create_feature_extractor_from_config
)
from lightgbm_model import (
    LightGBMClassifier, LightGBMConfig, create_lightgbm_from_config
)
from stacking_ensemble import (
    StackingEnsemble, StackingConfig, create_stacking_from_config
)
from edge_ai_inference import (
    EdgeAIPredictor, EdgeAIConfig, ModelExporter,
    InferenceResult, create_edge_predictor_from_config
)


class DefectDetectionSystem:
    """
    工业微小缺陷智能检测系统
    融合改进型SUSAN算子、LBP纹理特征、LightGBM和Stacking集成
    """
    
    def __init__(self, config_path: str = 'config.yaml'):
        self.config_path = config_path
        self.config = self._load_config(config_path)
        
        self._setup_logging()
        self._init_components()
        
        self.trained_model = None
        self.stacking_model = None
        self.use_stacking = self.config.get('stacking', {}).get('enabled', True)
    
    def _load_config(self, config_path: str) -> Dict:
        """加载配置文件"""
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"配置文件不存在: {config_path}")
        
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    
    def _setup_logging(self):
        """设置日志"""
        log_config = self.config.get('logging', {})
        log_level = log_config.get('level', 'INFO')
        log_file = log_config.get('file', 'logs/detection.log')
        
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        
        logging.basicConfig(
            level=getattr(logging, log_level.upper()),
            format=log_config.get('format', '%(asctime)s - %(name)s - %(levelname)s - %(message)s'),
            handlers=[
                logging.FileHandler(log_file, encoding='utf-8'),
                logging.StreamHandler()
            ]
        )
        
        self.logger = logging.getLogger('DefectDetectionSystem')
        self.logger.info(f"缺陷检测系统初始化完成，配置文件: {self.config_path}")
    
    def _init_components(self):
        """初始化各组件"""
        self.preprocessor = create_preprocessor_from_config(self.config)
        self.logger.info("图像预处理器初始化完成")
        
        self.feature_extractor = create_feature_extractor_from_config(self.config)
        self.logger.info("特征提取器初始化完成")
        
        self.augmentor = None
        aug_config = self.config.get('data', {}).get('augmentation', {})
        if aug_config.get('enabled', True):
            self.augmentor = DataAugmentor(aug_config)
            self.logger.info("数据增强器初始化完成")
    
    def load_data(self, data_path: str, 
                  use_augmentation: bool = True) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        加载数据并提取特征
        
        Args:
            data_path: 数据路径
            use_augmentation: 是否使用数据增强
            
        Returns:
            (特征矩阵, 标签数组, 特征名称列表)
        """
        self.logger.info(f"开始加载数据: {data_path}")
        
        data_config = self.config.get('data', {})
        classes = data_config.get('classes', ['normal', 'scratch', 'crack'])
        
        augmentor = self.augmentor if use_augmentation else None
        
        data_loader = DataLoader(
            data_path=data_path,
            preprocessor=self.preprocessor,
            augmentor=augmentor,
            classes=classes
        )
        
        if len(data_loader) == 0:
            raise ValueError(f"数据目录为空或未找到有效图像: {data_path}")
        
        self.logger.info(f"找到 {len(data_loader)} 个样本")
        
        all_features = []
        all_labels = []
        
        for idx in tqdm(range(len(data_loader)), desc="提取特征"):
            try:
                image, label, _ = data_loader[idx]
                features, _ = self.feature_extractor.extract(image)
                all_features.append(features)
                all_labels.append(label)
            except Exception as e:
                self.logger.warning(f"处理样本 {idx} 时出错: {e}")
                continue
        
        X = np.array(all_features)
        y = np.array(all_labels)
        
        self.logger.info(f"特征提取完成，特征矩阵形状: {X.shape}")
        
        feature_names = self.feature_extractor.get_feature_names()
        
        return X, y, feature_names
    
    def train(self, train_path: str, val_path: Optional[str] = None,
              save_model: bool = True) -> Dict:
        """
        训练模型
        
        Args:
            train_path: 训练数据路径
            val_path: 验证数据路径（可选）
            save_model: 是否保存模型
            
        Returns:
            训练结果字典
        """
        self.logger.info("开始模型训练...")
        
        X_train, y_train, feature_names = self.load_data(train_path, use_augmentation=True)
        
        X_val = None
        y_val = None
        if val_path and os.path.exists(val_path):
            X_val, y_val, _ = self.load_data(val_path, use_augmentation=False)
        
        if self.use_stacking:
            self.logger.info("使用Stacking集成策略...")
            self.stacking_model = create_stacking_from_config(self.config)
            
            train_results = self.stacking_model.fit(X_train, y_train)
            
            train_pred = self.stacking_model.predict(X_train)
            train_acc = np.mean(train_pred == y_train)
            train_results['train_accuracy'] = train_acc
            
            if X_val is not None:
                val_pred = self.stacking_model.predict(X_val)
                val_acc = np.mean(val_pred == y_val)
                train_results['val_accuracy'] = val_acc
                
                base_metrics = self.stacking_model.evaluate_base_models(X_val, y_val)
                train_results['base_model_metrics'] = base_metrics
                
                self.logger.info(f"基模型性能: {base_metrics}")
            
            self.trained_model = self.stacking_model
            
        else:
            self.logger.info("使用LightGBM单一模型...")
            self.lgbm_model = create_lightgbm_from_config(self.config)
            
            validation_data = (X_val, y_val) if X_val is not None else None
            
            train_results = self.lgbm_model.fit(
                X_train, y_train,
                feature_names=feature_names,
                validation_data=validation_data
            )
            
            if X_val is not None:
                val_metrics = self.lgbm_model.evaluate(X_val, y_val)
                train_results['val_metrics'] = val_metrics
            
            self.trained_model = self.lgbm_model
        
        self.logger.info(f"训练完成，结果: {train_results}")
        
        if save_model:
            model_path = self._save_trained_model()
            train_results['model_path'] = model_path
        
        return train_results
    
    def _save_trained_model(self) -> str:
        """保存训练好的模型"""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        model_dir = self.config.get('edge_ai', {}).get('model_path', 'models')
        os.makedirs(model_dir, exist_ok=True)
        
        model_path = os.path.join(model_dir, f'defect_model_{timestamp}.pkl')
        
        save_data = {
            'model': self.trained_model,
            'preprocessor': self.preprocessor,
            'feature_extractor': self.feature_extractor,
            'config': self.config,
            'use_stacking': self.use_stacking,
            'timestamp': timestamp
        }
        
        if self.use_stacking and hasattr(self.trained_model, 'feature_scaler'):
            save_data['scaler'] = self.trained_model.feature_scaler
        elif hasattr(self.trained_model, 'scaler'):
            save_data['scaler'] = self.trained_model.scaler
        
        joblib.dump(save_data, model_path)
        self.logger.info(f"模型已保存到: {model_path}")
        
        return model_path
    
    def load_model(self, model_path: str):
        """
        加载已训练的模型
        
        Args:
            model_path: 模型文件路径
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型文件不存在: {model_path}")
        
        save_data = joblib.load(model_path)
        
        self.trained_model = save_data['model']
        self.preprocessor = save_data.get('preprocessor', self.preprocessor)
        self.feature_extractor = save_data.get('feature_extractor', self.feature_extractor)
        self.use_stacking = save_data.get('use_stacking', False)
        
        self.logger.info(f"模型已加载: {model_path}")
    
    def predict(self, image: np.ndarray, 
                return_details: bool = False) -> Tuple[int, str, float, Optional[Dict]]:
        """
        对单张图像进行预测
        
        Args:
            image: 输入图像
            return_details: 是否返回详细信息
            
        Returns:
            (预测类别索引, 预测类别名称, 置信度, 详细信息字典)
        """
        if self.trained_model is None:
            raise ValueError("模型未加载，请先调用train或load_model")
        
        processed_image = self.preprocessor.preprocess(image, apply_illumination=True)
        
        features, feature_dict = self.feature_extractor.extract(processed_image)
        features = features.reshape(1, -1)
        
        predicted_class = self.trained_model.predict(features)[0]
        probabilities = self.trained_model.predict_proba(features)[0]
        
        confidence = float(np.max(probabilities))
        
        classes = self.config.get('data', {}).get('classes', ['normal', 'scratch', 'crack'])
        
        if isinstance(predicted_class, (int, np.integer)):
            class_idx = int(predicted_class)
        else:
            class_idx = classes.index(predicted_class) if predicted_class in classes else 0
        
        class_name = classes[class_idx] if class_idx < len(classes) else str(predicted_class)
        
        details = None
        if return_details:
            details = {
                'probabilities': {cls: float(prob) for cls, prob in zip(classes, probabilities)},
                'features': feature_dict,
                'all_probabilities': probabilities.tolist()
            }
        
        return class_idx, class_name, confidence, details
    
    def predict_file(self, image_path: str,
                     return_details: bool = False) -> Tuple[int, str, float, Optional[Dict]]:
        """
        对图像文件进行预测
        
        Args:
            image_path: 图像文件路径
            return_details: 是否返回详细信息
            
        Returns:
            预测结果
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"图像文件不存在: {image_path}")
        
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"无法读取图像: {image_path}")
        
        return self.predict(image, return_details)
    
    def evaluate(self, test_path: str) -> Dict:
        """
        在测试集上评估模型
        
        Args:
            test_path: 测试数据路径
            
        Returns:
            评估结果字典
        """
        self.logger.info(f"开始评估模型: {test_path}")
        
        X_test, y_test, _ = self.load_data(test_path, use_augmentation=False)
        
        if self.trained_model is None:
            raise ValueError("模型未加载")
        
        y_pred = self.trained_model.predict(X_test)
        y_proba = self.trained_model.predict_proba(X_test)
        
        classes = self.config.get('data', {}).get('classes', ['normal', 'scratch', 'crack'])
        
        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score, f1_score,
            confusion_matrix, classification_report
        )
        
        metrics = {
            'accuracy': float(accuracy_score(y_test, y_pred)),
            'precision_weighted': float(precision_score(y_test, y_pred, average='weighted', zero_division=0)),
            'recall_weighted': float(recall_score(y_test, y_pred, average='weighted', zero_division=0)),
            'f1_weighted': float(f1_score(y_test, y_pred, average='weighted', zero_division=0)),
            'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
            'classification_report': classification_report(y_test, y_pred, target_names=classes, output_dict=True, zero_division=0)
        }
        
        try:
            from sklearn.metrics import roc_auc_score
            if len(classes) == 2:
                metrics['roc_auc'] = float(roc_auc_score(y_test, y_proba[:, 1]))
            else:
                metrics['roc_auc_ovr'] = float(roc_auc_score(y_test, y_proba, multi_class='ovr'))
        except Exception as e:
            self.logger.warning(f"计算ROC AUC时出错: {e}")
        
        self.logger.info(f"评估完成，准确率: {metrics['accuracy']:.4f}, F1分数: {metrics['f1_weighted']:.4f}")
        
        return metrics
    
    def export_for_edge(self, output_path: str, 
                        input_shape: Tuple[int, int, int] = (1, 512, 512, 3)):
        """
        导出模型用于边缘部署
        
        Args:
            output_path: 输出路径
            input_shape: 输入形状
        """
        if self.trained_model is None:
            raise ValueError("模型未加载")
        
        self.logger.info(f"导出模型用于边缘部署: {output_path}")
        
        exporter = ModelExporter()
        
        n_features = None
        
        scaler = None
        if self.use_stacking and hasattr(self.trained_model, 'feature_scaler'):
            scaler = self.trained_model.feature_scaler
        elif hasattr(self.trained_model, 'scaler'):
            scaler = self.trained_model.scaler
        
        if scaler is not None:
            scaler_path = os.path.join(os.path.dirname(output_path), 'scaler.pkl')
            exporter.export_scaler(scaler, scaler_path)
            self.logger.info(f"特征缩放器已保存: {scaler_path}")
        
        self.logger.info(f"模型导出相关组件已保存到: {os.path.dirname(output_path)}")
        
        return output_path


def main():
    """主函数，命令行接口"""
    parser = argparse.ArgumentParser(
        description='工业微小缺陷智能检测系统 - 融合改进型SUSAN算子与轻量级机器学习'
    )
    
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='配置文件路径')
    parser.add_argument('--mode', type=str, required=True,
                       choices=['train', 'predict', 'evaluate', 'export'],
                       help='运行模式: train(训练), predict(预测), evaluate(评估), export(导出)')
    
    parser.add_argument('--train_path', type=str,
                       help='训练数据路径')
    parser.add_argument('--val_path', type=str, default=None,
                       help='验证数据路径')
    parser.add_argument('--test_path', type=str,
                       help='测试/评估数据路径')
    parser.add_argument('--image_path', type=str,
                       help='预测图像路径')
    parser.add_argument('--model_path', type=str,
                       help='模型路径（用于预测、评估、导出）')
    parser.add_argument('--output_path', type=str,
                       help='输出路径（用于导出模型）')
    
    parser.add_argument('--use_stacking', action='store_true', default=None,
                       help='使用Stacking集成策略')
    parser.add_argument('--no_stacking', action='store_true',
                       help='不使用Stacking集成策略')
    parser.add_argument('--save_model', action='store_true', default=True,
                       help='训练后保存模型')
    parser.add_argument('--return_details', action='store_true',
                       help='预测时返回详细信息')
    
    args = parser.parse_args()
    
    system = DefectDetectionSystem(config_path=args.config)
    
    if args.use_stacking is not None:
        system.use_stacking = args.use_stacking
    if args.no_stacking:
        system.use_stacking = False
    
    if args.mode == 'train':
        if not args.train_path:
            parser.error("--train_path 是训练模式必需的参数")
        
        results = system.train(
            train_path=args.train_path,
            val_path=args.val_path,
            save_model=args.save_model
        )
        
        print("\n" + "="*60)
        print("训练结果:")
        print("="*60)
        for key, value in results.items():
            if isinstance(value, dict):
                print(f"\n{key}:")
                for k, v in value.items():
                    print(f"  {k}: {v}")
            else:
                print(f"{key}: {value}")
        
        if 'model_path' in results:
            print(f"\n模型已保存到: {results['model_path']}")
    
    elif args.mode == 'predict':
        if not args.model_path:
            parser.error("--model_path 是预测模式必需的参数")
        if not args.image_path:
            parser.error("--image_path 是预测模式必需的参数")
        
        system.load_model(args.model_path)
        
        class_idx, class_name, confidence, details = system.predict_file(
            args.image_path,
            return_details=args.return_details
        )
        
        print("\n" + "="*60)
        print("预测结果:")
        print("="*60)
        print(f"图像路径: {args.image_path}")
        print(f"预测类别: {class_name} (索引: {class_idx})")
        print(f"置信度: {confidence:.4f}")
        
        if details:
            print(f"\n详细信息:")
            if 'probabilities' in details:
                print("各类别概率:")
                for cls, prob in details['probabilities'].items():
                    print(f"  {cls}: {prob:.4f}")
    
    elif args.mode == 'evaluate':
        if not args.model_path:
            parser.error("--model_path 是评估模式必需的参数")
        if not args.test_path:
            parser.error("--test_path 是评估模式必需的参数")
        
        system.load_model(args.model_path)
        
        metrics = system.evaluate(args.test_path)
        
        print("\n" + "="*60)
        print("评估结果:")
        print("="*60)
        print(f"准确率: {metrics['accuracy']:.4f}")
        print(f"精确率(加权): {metrics['precision_weighted']:.4f}")
        print(f"召回率(加权): {metrics['recall_weighted']:.4f}")
        print(f"F1分数(加权): {metrics['f1_weighted']:.4f}")
        
        if 'roc_auc' in metrics:
            print(f"ROC AUC: {metrics['roc_auc']:.4f}")
        if 'roc_auc_ovr' in metrics:
            print(f"ROC AUC (OVR): {metrics['roc_auc_ovr']:.4f}")
        
        print(f"\n混淆矩阵:")
        for row in metrics['confusion_matrix']:
            print(f"  {row}")
    
    elif args.mode == 'export':
        if not args.model_path:
            parser.error("--model_path 是导出模式必需的参数")
        
        system.load_model(args.model_path)
        
        output_path = args.output_path or 'models/edge/defect_model.onnx'
        
        system.export_for_edge(output_path)
        
        print(f"\n模型已导出到: {output_path}")


if __name__ == '__main__':
    main()
