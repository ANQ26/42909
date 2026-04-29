"""
工业微小缺陷智能检测系统 V2 - 功能演示
============================================

演示所有新功能：
1. 懒加载数据加载器（减少内存占用）
2. 完整异常处理
3. 可复现数据增强
4. 特征筛选
5. 工件适配配置
6. 性能优化算子
"""

import os
import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def demo_data_loader():
    """演示懒加载数据加载器"""
    print("\n" + "="*60)
    print("演示1: 懒加载数据加载器")
    print("="*60)
    
    from core import LazyDataLoader, EnhancedPreprocessor, ReproducibleAugmentor
    
    print("\n懒加载数据加载器特点:")
    print("  - 分批加载，减少内存占用")
    print("  - 支持跳过错误样本")
    print("  - 自动shuffle")
    print("  - 完整异常处理")
    
    print("\n数据结构要求:")
    print("  data/")
    print("    ├── train/")
    print("    │   ├── normal/")
    print("    │   ├── scratch/")
    print("    │   └── crack/")
    print("    ├── val/")
    print("    └── test/")
    
    print("\n使用示例:")
    print("""
    loader = LazyDataLoader(
        data_path='data/train',
        preprocessor=EnhancedPreprocessor(),
        augmentor=ReproducibleAugmentor(),
        classes=['normal', 'scratch', 'crack'],
        batch_size=32,
        shuffle=True,
        skip_errors=True
    )
    
    for batch_images, batch_labels, batch_details in loader:
        # 处理批次数据
        print(f"批次形状: {batch_images.shape}, 标签数: {len(batch_labels)}")
    """)


def demo_exception_handling():
    """演示异常处理"""
    print("\n" + "="*60)
    print("演示2: 完整异常处理")
    print("="*60)
    
    from core import (
        DetectionException, ImageReadError, PreprocessError,
        FeatureExtractionError, ModelInferenceError, DataLoadingError,
        handle_exception, error_boundary
    )
    
    print("\n异常类型:")
    print("  - DetectionException: 基础异常")
    print("  - ImageReadError: 图像读取错误")
    print("  - PreprocessError: 预处理错误")
    print("  - FeatureExtractionError: 特征提取错误")
    print("  - ModelInferenceError: 模型推理错误")
    print("  - DataLoadingError: 数据加载错误")
    print("  - BatchProcessingError: 批处理错误")
    print("  - ConfigurationError: 配置错误")
    print("  - EdgeInferenceError: 边缘推理错误")
    
    print("\n异常处理工具:")
    print("  - handle_exception(): 统一异常处理")
    print("  - error_boundary: 错误边界装饰器")
    print("  - safe_execute: 安全执行函数")
    
    print("\n使用示例:")
    print("""
    @error_boundary(error_return=None)
    def process_image(image_path):
        # 图像处理逻辑
        pass
    
    try:
        # 可能抛出异常的操作
        raise ImageReadError("test.png", "文件不存在")
    except DetectionException as e:
        print(f"错误码: {e.error_code}")
        print(f"错误信息: {e.message}")
        print(f"详情: {e.details}")
    """)


def demo_reproducible_augmentation():
    """演示可复现数据增强"""
    print("\n" + "="*60)
    print("演示3: 可复现数据增强")
    print("="*60)
    
    from core import ReproducibleAugmentor
    
    print("\n数据增强特点:")
    print("  - 固定随机种子，可复现")
    print("  - 支持按需开关")
    print("  - 丰富的增强操作")
    print("  - 完整异常处理")
    
    print("\n支持的增强操作:")
    print("  - 旋转 (rotate)")
    print("  - 水平翻转 (flip_h)")
    print("  - 垂直翻转 (flip_v)")
    print("  - 亮度调整 (brightness)")
    print("  - 对比度调整 (contrast)")
    print("  - 高斯噪声 (noise) - 可选")
    print("  - 高斯模糊 (blur) - 可选")
    
    print("\n使用示例:")
    print("""
    augmentor = ReproducibleAugmentor()
    
    # 设置随机种子保证可复现
    augmentor.set_seed(42)
    
    # 启用/禁用增强
    augmentor.enable()
    augmentor.disable()
    
    # 应用增强
    augmented_image, _ = augmentor.augment(original_image, label)
    """)


def demo_feature_selector():
    """演示特征筛选"""
    print("\n" + "="*60)
    print("演示4: 特征筛选")
    print("="*60)
    
    from core import FeatureSelector
    
    print("\n特征筛选特点:")
    print("  - 方差阈值过滤")
    print("  - 相关性分析去冗余")
    print("  - PCA降维（可选）")
    print("  - 减少计算量，提升性能")
    
    print("\n筛选方法:")
    print("  1. 方差阈值: 移除低方差特征")
    print("  2. 相关性分析: 移除高度相关特征")
    print("  3. PCA: 主成分分析降维（可选）")
    
    print("\n使用示例:")
    print("""
    selector = FeatureSelector()
    
    # 拟合（训练阶段）
    selector.fit(X_train, y_train)
    
    # 变换（推理阶段）
    X_selected = selector.transform(X_test)
    
    # 获取选中的特征数量
    n_features = selector.get_selected_feature_count()
    print(f"选中特征数: {n_features}")
    """)


def demo_workpiece_config():
    """演示工件适配配置"""
    print("\n" + "="*60)
    print("演示5: 工件适配配置")
    print("="*60)
    
    from core import SystemConfig, WORKPIECE_PRESETS, load_config
    
    print("\n工件配置特点:")
    print("  - 预设多种工件配置")
    print("  - 动态切换配置")
    print("  - 自定义工件配置")
    print("  - 不同工件使用不同参数")
    
    print("\n预设工件配置:")
    print("  1. bearing (轴承):")
    print("     - 图像尺寸: 512x512")
    print("     - SUSAN半径: 5")
    print("     - 缺陷类型: normal, scratch, crack, dent")
    
    print("\n  2. precision_component (精密元器件):")
    print("     - 图像尺寸: 640x640")
    print("     - SUSAN半径: 3")
    print("     - 多尺度检测: [2, 3, 5]")
    print("     - 缺陷类型: normal, scratch, crack, stain")
    
    print("\n  3. metal_surface (金属表面):")
    print("     - 图像尺寸: 512x512")
    print("     - SUSAN半径: 7")
    print("     - 缺陷类型: normal, scratch, crack, corrosion")
    
    print("\n使用示例:")
    print("""
    # 加载配置并指定工件类型
    system = DefectDetectionSystemV2(
        config_path='config.yaml',
        workpiece_type='bearing'
    )
    
    # 查看可用工件配置
    python main_v2.py --workpiece_info
    
    # 使用特定工件配置训练
    python main_v2.py --mode train --train_path data/train --workpiece bearing
    """)


def demo_optimized_operators():
    """演示优化算子"""
    print("\n" + "="*60)
    print("演示6: 性能优化算子")
    print("="*60)
    
    from core import OptimizedSusanDetector, FastLBPExtractor
    
    print("\n优化特点:")
    print("  - 向量化操作加速")
    print("  - 预计算核减少重复计算")
    print("  - 快速非极大值抑制")
    print("  - 多尺度检测支持")
    print("  - 统一模式LBP减少维度")
    
    print("\nSUSAN算子优化:")
    print("  - 自适应阈值（快速计算）")
    print("  - 向量化USAN面积计算")
    print("  - 快速NMS（滑动窗口局部最大值）")
    print("  - 多尺度检测（可选）")
    
    print("\nLBP算子优化:")
    print("  - 双线性插值邻域采样")
    print("  - 统一模式（减少特征维度）")
    print("  - 快速纹理熵计算")
    
    print("\n使用示例:")
    print("""
    # 优化的SUSAN检测器
    susan = OptimizedSusanDetector()
    edge_binary, edge_response, results = susan.detect(image)
    
    # 多尺度检测
    edge_binary, edge_response = susan.multi_scale_detect(image)
    
    # 快速LBP提取器
    lbp = FastLBPExtractor()
    hist, lbp_map, results = lbp.extract(image)
    """)


def demo_edge_deployment():
    """演示边缘部署"""
    print("\n" + "="*60)
    print("演示7: 边缘AI部署")
    print("="*60)
    
    from core import EdgeInferenceEngine, ONNXExporter, Quantizer
    
    print("\n边缘部署特点:")
    print("  - ONNX模型导出")
    print("  - INT8量化支持")
    print("  - 性能基准测试")
    print("  - 多推理提供者支持")
    
    print("\n部署流程:")
    print("  1. 导出ONNX模型")
    print("  2. 可选：INT8量化")
    print("  3. 加载边缘推理引擎")
    print("  4. 性能基准测试")
    print("  5. 部署到边缘设备")
    
    print("\n使用示例:")
    print("""
    # 导出模型
    python main_v2.py --mode export --model_path models/model.pkl --output_path models/edge/model.onnx
    
    # 边缘推理
    engine = EdgeInferenceEngine()
    engine.load_model('models/edge/model.onnx')
    
    # 性能基准测试
    benchmark = engine.benchmark(input_shape=(1, 100), iterations=100)
    print(f"平均推理时间: {benchmark['mean_ms']:.2f}ms")
    print(f"FPS: {benchmark['fps']:.2f}")
    """)


def demo_complete_workflow():
    """演示完整工作流"""
    print("\n" + "="*60)
    print("演示8: 完整工作流")
    print("="*60)
    
    print("\n完整工作流步骤:")
    print("1. 准备数据结构")
    print("2. 选择/配置工件类型")
    print("3. 训练模型（懒加载 + 特征筛选 + Stacking集成）")
    print("4. 评估模型")
    print("5. 导出边缘部署模型")
    print("6. 边缘推理")
    
    print("\n命令行示例:")
    print("""
    # 1. 查看可用工件配置
    python main_v2.py --workpiece_info
    
    # 2. 使用特定工件配置训练
    python main_v2.py --mode train --train_path data/train --val_path data/val --workpiece bearing
    
    # 3. 禁用数据增强训练（用于对比）
    python main_v2.py --mode train --train_path data/train --no_augmentation
    
    # 4. 设置特定随机种子
    python main_v2.py --mode train --train_path data/train --augmentation_seed 12345
    
    # 5. 评估模型
    python main_v2.py --mode evaluate --model_path models/defect_model_xxx.pkl --test_path data/test
    
    # 6. 预测单张图像（带详细信息）
    python main_v2.py --mode predict --model_path models/defect_model_xxx.pkl --image_path test.png --return_details
    
    # 7. 导出边缘部署模型
    python main_v2.py --mode export --model_path models/defect_model_xxx.pkl --output_path models/edge/model.onnx
    
    # 8. 查看系统信息
    python main_v2.py --mode info
    """)
    
    print("\n关键改进对比:")
    print("┌──────────────────────────────────────────────────────────┐")
    print("│  改进项              │  旧版本          │  新版本          │")
    print("├──────────────────────────────────────────────────────────┤")
    print("│  数据加载            │  全部加载到内存  │  懒加载分批处理  │")
    print("│  异常处理            │  基础try-except  │  完整异常体系    │")
    print("│  数据增强            │  随机不可控      │  固定种子可复现  │")
    print("│  特征筛选            │  无              │  方差+相关性+PCA │")
    print("│  工件适配            │  单一配置        │  多工件预设      │")
    print("│  算子性能            │  基础实现        │  向量化优化      │")
    print("│  日志系统            │  基础打印        │  结构化日志      │")
    print("└──────────────────────────────────────────────────────────┘")


def main():
    """运行所有演示"""
    print("="*60)
    print("工业微小缺陷智能检测系统 V2")
    print("优化功能演示")
    print("="*60)
    
    demo_data_loader()
    demo_exception_handling()
    demo_reproducible_augmentation()
    demo_feature_selector()
    demo_workpiece_config()
    demo_optimized_operators()
    demo_edge_deployment()
    demo_complete_workflow()
    
    print("\n" + "="*60)
    print("演示完成！")
    print("="*60)
    print("""
快速开始:

1. 安装依赖:
   pip install -r requirements.txt

2. 准备数据:
   data/
   ├── train/
   │   ├── normal/
   │   ├── scratch/
   │   └── crack/
   ├── val/
   │   ├── normal/
   │   ├── scratch/
   │   └── crack/
   └── test/
       ├── normal/
       ├── scratch/
       └── crack/

3. 训练模型:
   python main_v2.py --mode train --train_path data/train --val_path data/val

4. 使用特定工件配置:
   python main_v2.py --mode train --train_path data/train --workpiece bearing

5. 查看更多帮助:
   python main_v2.py --help
""")


if __name__ == '__main__':
    main()
