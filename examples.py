"""
工业微小缺陷智能检测系统 - 使用示例
========================================

本示例展示如何使用改进型SUSAN算子与轻量级机器学习
进行工业缺陷检测，包括轴承、精密元器件的微小划痕、裂纹等。

系统特点：
- 融合LBP纹理特征优化SUSAN算子边缘检测
- 自适应阈值解决光照适应性差的问题
- LightGBM实现快速特征提取与分类
- Stacking集成提升检测鲁棒性
- 边缘AI架构支持部署
"""

import os
import sys
import numpy as np
import cv2
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_processing import (
    ImagePreprocessor, DataAugmentor,
    IlluminationCompensator, PreprocessConfig
)
from improved_susan import ImprovedSUSAN, SUSANConfig, LBPTextureAnalyzer
from feature_extraction import CombinedFeatureExtractor, FeatureConfig
from lightgbm_model import LightGBMClassifier, LightGBMConfig
from stacking_ensemble import StackingEnsemble, StackingConfig


def example_illumination_compensation():
    """
    示例1: 光照补偿演示
    解决工业场景中光照不均的问题
    """
    print("\n" + "="*60)
    print("示例1: 光照补偿演示")
    print("="*60)
    
    config = PreprocessConfig(
        illumination_compensation=True,
        illumination_method='clahe',
        clahe_clip_limit=2.0,
        clahe_grid_size=(8, 8)
    )
    
    compensator = IlluminationCompensator(config)
    
    print(f"光照补偿方法: {config.illumination_method}")
    print(f"CLAHE Clip Limit: {config.clahe_clip_limit}")
    print(f"CLAHE Grid Size: {config.clahe_grid_size}")
    
    print("\n光照补偿器已准备就绪，可以处理光照不均的工业图像。")
    print("支持的方法: CLAHE, 直方图均衡化, Gamma校正")


def example_improved_susan():
    """
    示例2: 改进型SUSAN算子演示
    融合LBP纹理特征的边缘检测
    """
    print("\n" + "="*60)
    print("示例2: 改进型SUSAN算子演示")
    print("="*60)
    
    susan_config = SUSANConfig(
        radius=5,
        threshold=27,
        adaptive_ratio=0.15,
        geometry_threshold=0.75,
        lbp_weight=0.3,
        lbp_radius=2,
        lbp_points=16
    )
    
    susan_detector = ImprovedSUSAN(susan_config)
    
    print(f"SUSAN掩模半径: {susan_config.radius}")
    print(f"初始阈值: {susan_config.threshold}")
    print(f"自适应阈值比例: {susan_config.adaptive_ratio}")
    print(f"LBP融合权重: {susan_config.lbp_weight}")
    print(f"USAN最大面积: {susan_detector.max_usan_area}")
    print(f"几何阈值: {susan_detector.geometry_threshold_value}")
    
    print("\n改进型SUSAN算子特点:")
    print("  1. 自适应阈值 - 解决依赖经验阈值的问题")
    print("  2. LBP纹理融合 - 增强边缘检测性能")
    print("  3. 多尺度检测 - 适应不同大小的缺陷")
    print("  4. 非极大值抑制 - 细化边缘")


def example_lbp_analysis():
    """
    示例3: LBP纹理分析演示
    """
    print("\n" + "="*60)
    print("示例3: LBP纹理分析演示")
    print("="*60)
    
    lbp_analyzer = LBPTextureAnalyzer(radius=2, points=16)
    
    print(f"LBP半径: {lbp_analyzer.radius}")
    print(f"LBP邻域点数: {lbp_analyzer.points}")
    print(f"统一模式数量: {lbp_analyzer.num_patterns}")
    
    print("\nLBP特征用途:")
    print("  1. 纹理显著性图 - 辅助SUSAN边缘检测")
    print("  2. LBP直方图 - 作为分类特征")
    print("  3. 纹理统计 - 描述表面纹理特性")


def example_feature_extraction():
    """
    示例4: 特征提取演示
    融合边缘特征、LBP特征和统计特征
    """
    print("\n" + "="*60)
    print("示例4: 特征提取演示")
    print("="*60)
    
    feature_config = FeatureConfig(
        edge_features_enabled=True,
        lbp_features_enabled=True,
        statistical_features_enabled=True,
        orientation_bins=16,
        lbp_hist_bins=256,
        lbp_normalize=True,
        glcm_distances=[1, 2],
        glcm_angles=[0, np.pi/4, np.pi/2, 3*np.pi/4]
    )
    
    susan_config = SUSANConfig()
    
    feature_extractor = CombinedFeatureExtractor(feature_config, susan_config)
    
    print("特征类型:")
    print("  1. 边缘特征:")
    print("     - 边缘密度、响应统计")
    print("     - 边缘方向直方图 (16 bins)")
    print("     - 边缘长度统计")
    print("     - 梯度特征")
    
    print("\n  2. LBP纹理特征:")
    print("     - LBP直方图 (256 bins)")
    print("     - LBP统计量 (均值、方差、偏度、峰度)")
    print("     - 纹理显著性统计")
    
    print("\n  3. 统计特征:")
    print("     - 灰度强度统计")
    print("     - 灰度共生矩阵(GLCM)特征:")
    print("       * 对比度(CON)、差异性(DIS)、同质性(HOM)")
    print("       * 能量(ASM)、相关性(COR)、熵")
    
    print("\n特征提取器已准备就绪，将为每张图像生成综合特征向量。")


def example_lightgbm_model():
    """
    示例5: LightGBM模型演示
    """
    print("\n" + "="*60)
    print("示例5: LightGBM分类模型演示")
    print("="*60)
    
    lgbm_config = LightGBMConfig(
        objective='multiclass',
        num_class=3,
        learning_rate=0.05,
        n_estimators=200,
        max_depth=7,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=0.1
    )
    
    classifier = LightGBMClassifier(lgbm_config)
    
    print("模型配置:")
    print(f"  目标函数: {lgbm_config.objective}")
    print(f"  类别数量: {lgbm_config.num_class} (normal, scratch, crack)")
    print(f"  学习率: {lgbm_config.learning_rate}")
    print(f"  树数量: {lgbm_config.n_estimators}")
    print(f"  最大深度: {lgbm_config.max_depth}")
    print(f"  叶子节点数: {lgbm_config.num_leaves}")
    
    print("\nLightGBM优势:")
    print("  1. 快速训练和预测")
    print("  2. 支持特征重要性分析")
    print("  3. 内置正则化防止过拟合")
    print("  4. 对工业数据有良好的适应性")


def example_stacking_ensemble():
    """
    示例6: Stacking集成策略演示
    """
    print("\n" + "="*60)
    print("示例6: Stacking集成策略演示")
    print("="*60)
    
    base_models = [
        {'name': 'lightgbm_1', 'type': 'lightgbm',
         'params': {'learning_rate': 0.05, 'max_depth': 7, 'num_leaves': 31}},
        {'name': 'lightgbm_2', 'type': 'lightgbm',
         'params': {'learning_rate': 0.03, 'max_depth': 9, 'num_leaves': 63}},
        {'name': 'random_forest', 'type': 'random_forest',
         'params': {'n_estimators': 100, 'max_depth': 10}},
        {'name': 'svm', 'type': 'svm',
         'params': {'C': 1.0, 'kernel': 'rbf', 'probability': True}}
    ]
    
    stacking_config = StackingConfig(
        cv_folds=5,
        random_state=42,
        use_probabilities=True,
        base_models=base_models,
        meta_model={'type': 'logistic_regression', 'params': {'max_iter': 500}}
    )
    
    stacking_model = StackingEnsemble(stacking_config)
    
    print("基模型配置:")
    for model in base_models:
        print(f"  - {model['name']}: {model['type']}")
    
    print("\n元模型: Logistic Regression")
    print(f"交叉验证折数: {stacking_config.cv_folds}")
    print(f"使用概率作为元特征: {stacking_config.use_probabilities}")
    
    print("\nStacking集成优势:")
    print("  1. 结合多个模型的优势")
    print("  2. 提升检测鲁棒性")
    print("  3. 减少单一模型的偏差")
    print("  4. 更稳定的预测结果")


def generate_sample_data(output_dir: str = 'sample_data'):
    """
    生成示例数据结构
    """
    print("\n" + "="*60)
    print("生成示例数据结构")
    print("="*60)
    
    classes = ['normal', 'scratch', 'crack']
    splits = ['train', 'val', 'test']
    
    for split in splits:
        for cls in classes:
            path = os.path.join(output_dir, split, cls)
            os.makedirs(path, exist_ok=True)
            print(f"  创建目录: {path}")
    
    print(f"\n示例数据结构已创建在: {output_dir}")
    print("\n数据目录结构说明:")
    print("sample_data/")
    print("  ├── train/")
    print("  │   ├── normal/      # 正常样本")
    print("  │   ├── scratch/     # 划痕缺陷")
    print("  │   └── crack/       # 裂纹缺陷")
    print("  ├── val/")
    print("  │   ├── normal/")
    print("  │   ├── scratch/")
    print("  │   └── crack/")
    print("  └── test/")
    print("      ├── normal/")
    print("      ├── scratch/")
    print("      └── crack/")


def show_usage_guide():
    """
    显示使用指南
    """
    print("\n" + "="*60)
    print("使用指南")
    print("="*60)
    
    print("\n1. 安装依赖:")
    print("   pip install -r requirements.txt")
    
    print("\n2. 准备数据:")
    print("   - 按照上述数据结构组织图像")
    print("   - 支持的图像格式: PNG, JPG, JPEG, BMP")
    
    print("\n3. 训练模型:")
    print("   python main.py --mode train --train_path sample_data/train --val_path sample_data/val")
    
    print("\n4. 预测单张图像:")
    print("   python main.py --mode predict --model_path models/defect_model_xxx.pkl --image_path test_image.png")
    
    print("\n5. 评估模型:")
    print("   python main.py --mode evaluate --model_path models/defect_model_xxx.pkl --test_path sample_data/test")
    
    print("\n6. 导出模型用于边缘部署:")
    print("   python main.py --mode export --model_path models/defect_model_xxx.pkl --output_path models/edge/model.onnx")
    
    print("\n主要配置选项 (config.yaml):")
    print("  - SUSAN算子参数: 半径、阈值、LBP权重等")
    print("  - 特征提取配置: 启用/禁用不同特征类型")
    print("  - LightGBM参数: 学习率、树深度、正则化等")
    print("  - Stacking配置: 基模型选择、元模型选择")
    print("  - 边缘AI配置: 推理引擎、量化设置")


def main():
    """运行所有示例"""
    print("="*60)
    print("工业微小缺陷智能检测系统")
    print("改进型SUSAN算子 + LightGBM + Stacking集成")
    print("="*60)
    
    example_illumination_compensation()
    example_improved_susan()
    example_lbp_analysis()
    example_feature_extraction()
    example_lightgbm_model()
    example_stacking_ensemble()
    generate_sample_data()
    show_usage_guide()
    
    print("\n" + "="*60)
    print("系统特点总结:")
    print("="*60)
    print("""
1. 改进型SUSAN算子:
   - 自适应阈值机制，解决经验阈值依赖
   - LBP纹理特征融合，增强边缘检测
   - 光照补偿，提升光照适应性

2. 多维度特征提取:
   - SUSAN边缘特征 (密度、方向、长度)
   - LBP纹理特征 (直方图、统计量)
   - 灰度统计特征 (GLCM、强度分布)

3. 轻量级机器学习:
   - LightGBM快速分类
   - 特征重要性可解释
   - 正则化防止过拟合

4. Stacking集成策略:
   - 多模型融合
   - 提升鲁棒性
   - 稳定预测结果

5. 边缘AI架构:
   - ONNX导出支持
   - 量化优化
   - 低延迟推理
""")
    
    print("系统已准备就绪！请按照使用指南准备数据并开始训练。")


if __name__ == '__main__':
    main()
