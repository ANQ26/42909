import os
import sys
import argparse
import numpy as np
from typing import Dict, Tuple, List, Optional, Any
from datetime import datetime
import joblib
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core import (
    SystemConfig, load_config, save_config, get_default_config,
    DetectionException, ImageReadError, PreprocessError,
    FeatureExtractionError, ModelInferenceError, DataLoadingError,
    handle_exception,
    setup_logger, get_logger, log_execution_time,
    LazyDataLoader, EnhancedPreprocessor, ReproducibleAugmentor,
    BatchIterator,
    OptimizedSusanDetector, FastLBPExtractor, FeatureSelector,
    IntegratedFeatureExtractor,
    OptimizedLightGBM, StackingEnsembleV2, ModelManager,
    EdgeInferenceEngine, ONNXExporter, Quantizer
)


class DefectDetectionSystemV2:
    """
    工业微小缺陷智能检测系统 V2
    集成所有优化功能：
    - 懒加载数据加载器
    - 完整异常处理
    - 可复现数据增强
    - 特征筛选
    - 性能优化算子
    - 工件适配配置
    """
    
    def __init__(self, config_path: str = 'config.yaml',
                 workpiece_type: Optional[str] = None):
        """
        初始化检测系统
        
        Args:
            config_path: 配置文件路径
            workpiece_type: 工件类型（用于动态加载配置）
        """
        self.config_path = config_path
        
        try:
            self.config_dict = load_config(config_path)
            self.logger = get_logger()
            self.logger.info(f"配置已加载: {config_path}")
        except Exception as e:
            self.config_dict = asdict(get_default_config())
            self.logger = setup_logger()
            self.logger.warning(f"使用默认配置，原因: {e}")
        
        self.workpiece_type = workpiece_type
        self.workpiece_config = None
        
        if workpiece_type:
            self._load_workpiece_config(workpiece_type)
        
        self._init_components()
        
        self.model_manager = None
        self.is_trained = False
        self.feature_selector = None
    
    def _load_workpiece_config(self, workpiece_type: str):
        """加载特定工件的配置"""
        workpiece_configs = self.config_dict.get('workpiece_configs', {})
        
        if workpiece_type in workpiece_configs:
            self.workpiece_config = workpiece_configs[workpiece_type]
            self.logger.info(f"已加载工件配置: {workpiece_type}")
        else:
            self.logger.warning(f"未找到工件配置: {workpiece_type}，使用默认配置")
    
    def _init_components(self):
        """初始化各组件"""
        try:
            from core.data_processing import create_preprocessor_from_config, create_augmentor_from_config
            
            self.preprocessor = create_preprocessor_from_config(self.config_dict)
            self.logger.info("图像预处理器初始化完成")
            
            aug_config = self.config_dict.get('augmentation', {})
            self.augmentor = create_augmentor_from_config(self.config_dict)
            self.logger.info(f"数据增强器初始化完成 (enabled={aug_config.get('enabled', True)})")
            
            from core.feature_extraction import create_feature_extractor_from_config
            self.feature_extractor = create_feature_extractor_from_config(self.config_dict)
            self.logger.info("特征提取器初始化完成")
            
        except Exception as e:
            raise DetectionException(f"组件初始化失败: {e}", "INIT_ERROR")
    
    def set_augmentation_enabled(self, enabled: bool):
        """
        启用/禁用数据增强
        
        Args:
            enabled: 是否启用
        """
        if self.augmentor:
            if enabled:
                self.augmentor.enable()
            else:
                self.augmentor.disable()
            self.logger.info(f"数据增强已{'启用' if enabled else '禁用'}")
    
    def set_augmentation_seed(self, seed: int):
        """
        设置数据增强随机种子
        
        Args:
            seed: 随机种子
        """
        if self.augmentor:
            self.augmentor.set_seed(seed)
            self.logger.info(f"数据增强随机种子已设置为: {seed}")
    
    @log_execution_time(level="INFO")
    def extract_features_from_loader(self, data_loader: LazyDataLoader,
                                      use_selector: bool = True,
                                      fit_selector: bool = False) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        从数据加载器提取特征（懒加载方式）
        
        Args:
            data_loader: 懒加载数据加载器
            use_selector: 是否使用特征选择器
            fit_selector: 是否拟合特征选择器
            
        Returns:
            (特征矩阵, 标签数组, 特征名称列表)
        """
        self.logger.info(f"开始提取特征，总批次数: {len(data_loader)}")
        
        all_features = []
        all_labels = []
        all_feature_names = None
        
        for batch_idx, (batch_images, batch_labels, batch_details) in enumerate(data_loader):
            self.logger.debug(f"处理批次 {batch_idx + 1}/{len(data_loader)}")
            
            batch_features_list = []
            
            for img in batch_images:
                try:
                    features, details = self.feature_extractor.extract_single(img)
                    batch_features_list.append(features)
                    
                    if all_feature_names is None and self.feature_extractor.feature_names:
                        all_feature_names = self.feature_extractor.feature_names
                        
                except Exception as e:
                    self.logger.warning(f"特征提取失败: {e}")
                    batch_features_list.append(np.zeros(len(all_feature_names) if all_feature_names else 100))
            
            batch_features = np.array(batch_features_list)
            all_features.append(batch_features)
            all_labels.append(batch_labels)
        
        if not all_features:
            raise FeatureExtractionError("所有批次", "没有成功提取任何特征")
        
        X = np.concatenate(all_features, axis=0)
        y = np.concatenate(all_labels, axis=0)
        
        self.logger.info(f"特征提取完成，形状: {X.shape}")
        
        if self.config_dict.get('feature', {}).get('feature_selection_enabled', True):
            if fit_selector:
                self.feature_selector = self.feature_extractor.feature_selector
                self.feature_selector.fit(X, y)
                self.logger.info(f"特征选择器已拟合，选中特征数: {self.feature_selector.get_selected_feature_count()}")
            
            if use_selector and self.feature_selector and self.feature_selector.is_fitted:
                X = self.feature_selector.transform(X)
                self.logger.info(f"特征选择后形状: {X.shape}")
        
        return X, y, all_feature_names or []
    
    @log_execution_time(level="INFO")
    def train(self, train_path: str,
              val_path: Optional[str] = None,
              save_model: bool = True,
              model_path: Optional[str] = None) -> Dict[str, Any]:
        """
        训练模型
        
        Args:
            train_path: 训练数据路径
            val_path: 验证数据路径（可选）
            save_model: 是否保存模型
            model_path: 模型保存路径（可选）
            
        Returns:
            训练结果字典
        """
        self.logger.info(f"开始训练，训练数据: {train_path}")
        
        data_config = self.config_dict.get('data', {})
        classes = data_config.get('classes', ['normal', 'scratch', 'crack'])
        batch_size = data_config.get('batch_size', 32)
        
        try:
            self.logger.info("创建训练数据加载器...")
            train_loader = LazyDataLoader(
                data_path=train_path,
                preprocessor=self.preprocessor,
                augmentor=self.augmentor,
                classes=classes,
                batch_size=batch_size,
                shuffle=True,
                skip_errors=True
            )
            self.logger.info(f"训练样本数: {len(train_loader.file_list)}")
            
        except Exception as e:
            raise DataLoadingError(train_path, f"创建训练数据加载器失败: {e}")
        
        val_loader = None
        if val_path and os.path.exists(val_path):
            try:
                self.logger.info("创建验证数据加载器...")
                val_loader = LazyDataLoader(
                    data_path=val_path,
                    preprocessor=self.preprocessor,
                    augmentor=None,
                    classes=classes,
                    batch_size=batch_size,
                    shuffle=False,
                    skip_errors=True
                )
                self.logger.info(f"验证样本数: {len(val_loader.file_list)}")
            except Exception as e:
                self.logger.warning(f"创建验证数据加载器失败: {e}")
        
        self.logger.info("提取训练特征...")
        X_train, y_train, feature_names = self.extract_features_from_loader(
            train_loader,
            use_selector=True,
            fit_selector=True
        )
        
        X_val = None
        y_val = None
        if val_loader:
            try:
                self.logger.info("提取验证特征...")
                X_val, y_val, _ = self.extract_features_from_loader(
                    val_loader,
                    use_selector=True,
                    fit_selector=False
                )
            except Exception as e:
                self.logger.warning(f"提取验证特征失败: {e}")
        
        self.logger.info("初始化模型管理器...")
        self.model_manager = ModelManager(self.config_dict)
        self.model_manager.init_model()
        
        self.logger.info("开始模型训练...")
        train_results = self.model_manager.train(
            X_train, y_train,
            X_val=X_val,
            y_val=y_val,
            feature_names=feature_names
        )
        
        self.is_trained = True
        
        if save_model:
            if model_path is None:
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                model_dir = self.config_dict.get('edge_ai', {}).get('model_path', 'models')
                os.makedirs(model_dir, exist_ok=True)
                model_path = os.path.join(model_dir, f'defect_model_{timestamp}.pkl')
            
            self._save_model(model_path)
            train_results['model_path'] = model_path
        
        self.logger.info("训练完成")
        return train_results
    
    def _save_model(self, filepath: str):
        """保存完整模型"""
        save_data = {
            'model_manager': self.model_manager,
            'preprocessor': self.preprocessor,
            'feature_extractor': self.feature_extractor,
            'feature_selector': self.feature_selector,
            'augmentor': self.augmentor,
            'config_dict': self.config_dict,
            'workpiece_type': self.workpiece_type,
            'is_trained': self.is_trained,
            'saved_at': datetime.now().isoformat()
        }
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(save_data, filepath)
        self.logger.info(f"模型已保存到: {filepath}")
    
    def load_model(self, filepath: str):
        """
        加载已训练的模型
        
        Args:
            filepath: 模型文件路径
        """
        if not os.path.exists(filepath):
            raise DataLoadingError(filepath, "模型文件不存在")
        
        try:
            save_data = joblib.load(filepath)
            
            self.model_manager = save_data.get('model_manager')
            self.preprocessor = save_data.get('preprocessor', self.preprocessor)
            self.feature_extractor = save_data.get('feature_extractor', self.feature_extractor)
            self.feature_selector = save_data.get('feature_selector')
            self.augmentor = save_data.get('augmentor', self.augmentor)
            self.config_dict = save_data.get('config_dict', self.config_dict)
            self.workpiece_type = save_data.get('workpiece_type')
            self.is_trained = save_data.get('is_trained', True)
            
            self.logger.info(f"模型已加载: {filepath}")
            
        except Exception as e:
            raise ModelInferenceError("模型加载", f"加载失败: {e}")
    
    def predict(self, image: np.ndarray,
                return_details: bool = False) -> Dict[str, Any]:
        """
        预测单张图像
        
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
            'inference_time_ms': 0.0
        }
        
        if not self.is_trained or self.model_manager is None:
            result['error'] = "模型未训练或未加载"
            return result
        
        try:
            import time
            start_time = time.perf_counter()
            
            processed, _ = self.preprocessor.preprocess(image)
            
            features, feature_details = self.feature_extractor.extract_single(processed)
            features = features.reshape(1, -1)
            
            if self.feature_selector and self.feature_selector.is_fitted:
                features = self.feature_selector.transform(features)
            
            predictions = self.model_manager.predict_with_details(features)
            
            result['inference_time_ms'] = (time.perf_counter() - start_time) * 1000
            
            if len(predictions['predictions']) > 0:
                result['predicted_class'] = int(predictions['predictions'][0])
                result['confidence'] = float(predictions['confidence'][0])
                result['probabilities'] = [float(p) for p in predictions['probabilities'][0]]
                
                classes = self.config_dict.get('data', {}).get('classes', ['normal', 'scratch', 'crack'])
                if result['predicted_class'] < len(classes):
                    result['class_name'] = classes[result['predicted_class']]
                else:
                    result['class_name'] = str(result['predicted_class'])
                
                result['success'] = True
            
            if return_details:
                result['feature_details'] = feature_details
                if 'base_model_predictions' in predictions:
                    result['base_model_predictions'] = predictions['base_model_predictions']
            
        except Exception as e:
            result['error'] = str(e)
            handle_exception(e, self.logger, reraise=False)
        
        return result
    
    def predict_file(self, image_path: str,
                     return_details: bool = False) -> Dict[str, Any]:
        """
        预测图像文件
        
        Args:
            image_path: 图像文件路径
            return_details: 是否返回详细信息
            
        Returns:
            预测结果字典
        """
        result = {
            'success': False,
            'image_path': image_path,
            'error': ''
        }
        
        try:
            if not os.path.exists(image_path):
                raise ImageReadError(image_path, "文件不存在")
            
            image = cv2.imread(image_path, cv2.IMREAD_COLOR)
            if image is None:
                raise ImageReadError(image_path, "无法读取图像")
            
            prediction_result = self.predict(image, return_details)
            result.update(prediction_result)
            
        except Exception as e:
            result['error'] = str(e)
            handle_exception(e, self.logger, reraise=False)
        
        return result
    
    def evaluate(self, test_path: str) -> Dict[str, Any]:
        """
        在测试集上评估模型
        
        Args:
            test_path: 测试数据路径
            
        Returns:
            评估结果字典
        """
        self.logger.info(f"开始评估模型，测试数据: {test_path}")
        
        if not self.is_trained or self.model_manager is None:
            raise ModelInferenceError("评估", "模型未训练或未加载")
        
        data_config = self.config_dict.get('data', {})
        classes = data_config.get('classes', ['normal', 'scratch', 'crack'])
        batch_size = data_config.get('batch_size', 32)
        
        try:
            test_loader = LazyDataLoader(
                data_path=test_path,
                preprocessor=self.preprocessor,
                augmentor=None,
                classes=classes,
                batch_size=batch_size,
                shuffle=False,
                skip_errors=True
            )
            self.logger.info(f"测试样本数: {len(test_loader.file_list)}")
            
        except Exception as e:
            raise DataLoadingError(test_path, f"创建测试数据加载器失败: {e}")
        
        self.logger.info("提取测试特征...")
        X_test, y_test, _ = self.extract_features_from_loader(
            test_loader,
            use_selector=True,
            fit_selector=False
        )
        
        self.logger.info("执行评估...")
        metrics = self.model_manager.evaluate(X_test, y_test)
        
        try:
            from sklearn.metrics import classification_report, confusion_matrix
            y_pred = self.model_manager.predict(X_test)
            
            metrics['classification_report'] = classification_report(
                y_test, y_pred, target_names=classes, output_dict=True, zero_division=0
            )
            metrics['confusion_matrix'] = confusion_matrix(y_test, y_pred).tolist()
            
        except Exception as e:
            self.logger.warning(f"计算详细指标失败: {e}")
        
        self.logger.info(f"评估完成，准确率: {metrics.get('accuracy', 0):.4f}")
        
        return metrics
    
    def export_for_edge(self, output_path: str,
                        calibration_data: Optional[np.ndarray] = None) -> str:
        """
        导出模型用于边缘部署
        
        Args:
            output_path: 输出路径
            calibration_data: 量化校准数据（可选）
            
        Returns:
            导出的模型路径
        """
        self.logger.info(f"导出模型用于边缘部署: {output_path}")
        
        if not self.is_trained or self.model_manager is None:
            raise ModelInferenceError("导出", "模型未训练或未加载")
        
        try:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            
            if ONNX_AVAILABLE and TORCH_AVAILABLE:
                exporter = ONNXExporter(self.logger)
                
                if hasattr(self.model_manager.model, 'predict_proba'):
                    model_to_export = self.model_manager.model
                    
                    if hasattr(self.feature_selector, 'transform') and self.feature_selector.is_fitted:
                        n_features = self.feature_selector.get_selected_feature_count()
                    else:
                        n_features = 100
                    
                    input_shape = (1, n_features)
                    
                    onnx_path = output_path.replace('.pkl', '.onnx') if output_path.endswith('.pkl') else output_path
                    if not onnx_path.endswith('.onnx'):
                        onnx_path = onnx_path + '.onnx'
                    
                    exporter.export_sklearn_to_onnx(
                        model_to_export,
                        input_shape,
                        onnx_path,
                        'classifier'
                    )
                    
                    edge_config = self.config_dict.get('edge_ai', {})
                    if edge_config.get('quantization', {}).get('enabled', True):
                        quantizer = Quantizer(self.logger)
                        quant_type = edge_config.get('quantization', {}).get('type', 'int8')
                        
                        quantized_path = onnx_path.replace('.onnx', '_quantized.onnx')
                        quantizer.quantize_onnx(
                            onnx_path,
                            quantized_path,
                            calibration_data,
                            quant_type
                        )
                        
                        self.logger.info(f"量化模型已保存到: {quantized_path}")
                        output_path = quantized_path
                    else:
                        output_path = onnx_path
                
                metadata_path = output_path.replace('.onnx', '_metadata.pkl')
                metadata = {
                    'preprocessor': self.preprocessor,
                    'feature_extractor': self.feature_extractor,
                    'feature_selector': self.feature_selector,
                    'classes': self.config_dict.get('data', {}).get('classes', ['normal', 'scratch', 'crack']),
                    'config_dict': self.config_dict
                }
                joblib.dump(metadata, metadata_path)
                self.logger.info(f"元数据已保存到: {metadata_path}")
                
            else:
                self.logger.warning("ONNX或PyTorch未安装，仅保存原始模型格式")
                self._save_model(output_path)
            
            self.logger.info(f"模型导出完成: {output_path}")
            return output_path
            
        except Exception as e:
            raise ModelInferenceError("导出", f"导出失败: {e}")


try:
    import onnx
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


def main():
    """主函数，命令行接口"""
    parser = argparse.ArgumentParser(
        description='工业微小缺陷智能检测系统 V2 - 优化版',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 训练模型
  python main_v2.py --mode train --train_path data/train --val_path data/val
  
  # 使用特定工件配置训练
  python main_v2.py --mode train --train_path data/train --workpiece bearing
  
  # 禁用数据增强训练
  python main_v2.py --mode train --train_path data/train --no_augmentation
  
  # 预测单张图像
  python main_v2.py --mode predict --model_path models/model.pkl --image_path test.png
  
  # 评估模型
  python main_v2.py --mode evaluate --model_path models/model.pkl --test_path data/test
  
  # 导出边缘部署模型
  python main_v2.py --mode export --model_path models/model.pkl --output_path models/edge/model.onnx
        """
    )
    
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='配置文件路径 (默认: config.yaml)')
    parser.add_argument('--mode', type=str, required=True,
                       choices=['train', 'predict', 'evaluate', 'export', 'info'],
                       help='运行模式')
    parser.add_argument('--workpiece', type=str, default=None,
                       help='工件类型（用于加载特定配置）')
    parser.add_argument('--workpiece_info', action='store_true',
                       help='显示可用的工件配置信息')
    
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
    parser.add_argument('--no_augmentation', action='store_true',
                       help='禁用数据增强')
    parser.add_argument('--augmentation_seed', type=int, default=None,
                       help='设置数据增强随机种子')
    parser.add_argument('--save_model', action='store_true', default=True,
                       help='训练后保存模型')
    parser.add_argument('--return_details', action='store_true',
                       help='预测时返回详细信息')
    parser.add_argument('--batch_size', type=int, default=None,
                       help='批次大小（覆盖配置文件）')
    
    args = parser.parse_args()
    
    if args.workpiece_info:
        print("\n可用的工件预设配置:")
        print("  - bearing: 轴承缺陷检测")
        print("  - precision_component: 精密元器件检测")
        print("  - metal_surface: 金属表面检测")
        print("\n使用方式: --workpiece bearing")
        return
    
    system = DefectDetectionSystemV2(
        config_path=args.config,
        workpiece_type=args.workpiece
    )
    
    if args.batch_size is not None:
        system.config_dict.setdefault('data', {})['batch_size'] = args.batch_size
        system.logger.info(f"批次大小已设置为: {args.batch_size}")
    
    if args.no_augmentation and system.augmentor:
        system.set_augmentation_enabled(False)
    
    if args.augmentation_seed is not None and system.augmentor:
        system.set_augmentation_seed(args.augmentation_seed)
    
    if args.use_stacking is not None:
        system.config_dict.setdefault('stacking', {})['enabled'] = args.use_stacking
    if args.no_stacking:
        system.config_dict.setdefault('stacking', {})['enabled'] = False
    
    if args.mode == 'info':
        print("\n系统信息:")
        print(f"  配置文件: {args.config}")
        print(f"  工件类型: {args.workpiece or '默认'}")
        print(f"  数据增强: {'启用' if system.augmentor and system.augmentor._enabled else '禁用'}")
        print(f"  Stacking集成: {'启用' if system.config_dict.get('stacking', {}).get('enabled', True) else '禁用'}")
        print(f"  ONNX支持: {'是' if ONNX_AVAILABLE else '否'}")
        print(f"  PyTorch支持: {'是' if TORCH_AVAILABLE else '否'}")
        return
    
    elif args.mode == 'train':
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
        
        result = system.predict_file(
            args.image_path,
            return_details=args.return_details
        )
        
        print("\n" + "="*60)
        print("预测结果:")
        print("="*60)
        print(f"图像路径: {result.get('image_path', args.image_path)}")
        print(f"成功: {'是' if result.get('success') else '否'}")
        
        if result.get('success'):
            print(f"预测类别: {result.get('class_name', '未知')} (索引: {result.get('predicted_class', -1)})")
            print(f"置信度: {result.get('confidence', 0):.4f}")
            print(f"推理时间: {result.get('inference_time_ms', 0):.2f}ms")
            
            if 'probabilities' in result:
                classes = system.config_dict.get('data', {}).get('classes', ['normal', 'scratch', 'crack'])
                probs = result['probabilities']
                print(f"\n各类别概率:")
                for i, (cls, prob) in enumerate(zip(classes, probs)):
                    marker = " <-- 预测" if i == result.get('predicted_class') else ""
                    print(f"  {cls}: {prob:.4f}{marker}")
        else:
            print(f"错误: {result.get('error', '未知错误')}")
        
        if args.return_details and result.get('feature_details'):
            print(f"\n特征详情:")
            for key, value in result['feature_details'].items():
                print(f"  {key}: {value}")
    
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
        print(f"准确率: {metrics.get('accuracy', 0):.4f}")
        print(f"精确率(加权): {metrics.get('precision', 0):.4f}")
        print(f"召回率(加权): {metrics.get('recall', 0):.4f}")
        print(f"F1分数(加权): {metrics.get('f1_score', 0):.4f}")
        
        if 'classification_report' in metrics:
            print(f"\n分类报告:")
            report = metrics['classification_report']
            for cls, stats in report.items():
                if isinstance(stats, dict):
                    print(f"  {cls}:")
                    print(f"    精确率: {stats.get('precision', 0):.4f}")
                    print(f"    召回率: {stats.get('recall', 0):.4f}")
                    print(f"    F1分数: {stats.get('f1-score', 0):.4f}")
                    print(f"    样本数: {stats.get('support', 0)}")
        
        if 'confusion_matrix' in metrics:
            print(f"\n混淆矩阵:")
            for row in metrics['confusion_matrix']:
                print(f"  {row}")
    
    elif args.mode == 'export':
        if not args.model_path:
            parser.error("--model_path 是导出模式必需的参数")
        
        system.load_model(args.model_path)
        
        output_path = args.output_path or 'models/edge/defect_model.onnx'
        
        exported_path = system.export_for_edge(output_path)
        
        print(f"\n模型已导出到: {exported_path}")


if __name__ == '__main__':
    main()
