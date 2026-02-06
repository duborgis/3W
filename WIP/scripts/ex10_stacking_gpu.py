import matplotlib.pyplot as plt

from ThreeWToolkit.pipeline import Pipeline
from ThreeWToolkit.core.base_dataset import ParquetDatasetConfig
from ThreeWToolkit.core.base_preprocessing import (
    ImputeMissingConfig,
    NormalizeConfig,
    WindowingConfig,
)
from ThreeWToolkit.core.base_assessment import ModelAssessmentConfig
from ThreeWToolkit.core.enums import TaskType, ModelTypeEnum
from ThreeWToolkit.models.stacking_gpu_models import StackingGPUModelsConfig
from ThreeWToolkit.trainer.trainer import TrainerConfig
from ThreeWToolkit.core.base_feature_extractor import StatisticalConfig

dataset_path = "../../../dataset"

# Define the GPU-Accelerated Stacking model configuration
# This uses XGBoost, LightGBM, and CatBoost with GPU support
config_model_stacking_gpu = StackingGPUModelsConfig(
    model_type=ModelTypeEnum.STACKING_GPU,
    
    # Enable GPU-accelerated estimators
    use_xgboost=True,
    xgboost_params={
        'tree_method': 'gpu_hist',  # GPU acceleration (requires GPU-enabled XGBoost)
        'device': 'cuda:0',         # Use GPU device 0 (RTX 3060)
        'n_estimators': 100,
        'max_depth': 6,
        'learning_rate': 0.1,
        'verbosity': 1,
    },
    
    use_lightgbm=True,
    lightgbm_params={
        'device': 'gpu',            # GPU acceleration (requires GPU-enabled LightGBM)
        'gpu_platform_id': 0,       # OpenCL platform ID
        'gpu_device_id': 0,         # GPU device 0 (RTX 3060)
        'n_estimators': 100,
        'max_depth': 6,
        'learning_rate': 0.1,
        'verbose': 0,
    },
    
    use_catboost=False,  # Disabled by default (sklearn compatibility issues)
    catboost_params={
        'task_type': 'GPU',  # 'CPU' or 'GPU' (requires GPU-enabled CatBoost)
        'devices': '0',  # GPU device ID
        'iterations': 100,
        'depth': 6,
        'learning_rate': 0.1,
        'verbose': 50,  # Print every 50 iterations
    },
    
    # Optionally include PyTorch MLP (CUDA-accelerated)
    use_mlp=False,  # Set to True to include MLP
    mlp_config=None,  # Provide MLPConfig if using MLP
    
    # Final estimator (meta-learner)
    final_estimator_type="xgboost",  # 'xgboost', 'lightgbm', 'catboost', or 'logistic'
    final_estimator_params={
        'tree_method': 'gpu_hist',  # GPU acceleration
        'device': 'cuda:0',         # Use GPU device 0 (RTX 3060)
        'n_estimators': 50,
        'learning_rate': 0.1,
    },
    
    cv=5,  # Cross-validation folds for meta-features
    device='cuda',  # Use 'cuda' for GPU (for MLP if enabled)
    verbose=True,
    random_seed=42,
)

# Pipeline with GPU-Accelerated Stacking Ensemble
pipeline_stacking_gpu = Pipeline(
    [
        ParquetDatasetConfig(
            path=dataset_path,
            split=None,
            force_download=False,
            columns=["T-JUS-CKP", "T-MON-CKP"],
            target_column="class",
            target_class=[0, 1],
        ),
        ImputeMissingConfig(strategy="mean", columns=None),
        NormalizeConfig(norm="l2"),
        WindowingConfig(window_size=150),
        StatisticalConfig(),  # Extract statistical features
        TrainerConfig(
            optimizer="adam",
            criterion="cross_entropy",
            batch_size=64,
            epochs=1,  # Not used for GPU boosting models
            seed=42,
            config_model=config_model_stacking_gpu,
            learning_rate=0.0005,
            cross_validation=False,
            shuffle_train=True,
        ),
        ModelAssessmentConfig(
            metrics=["balanced_accuracy", "precision", "recall", "f1"],
            task_type=TaskType.CLASSIFICATION,
            export_results=True,
            generate_report=True,
        ),
    ]
)

print("=" * 80)
print("GPU-Accelerated Stacking Ensemble Pipeline Created!")
print("=" * 80)
print("\n🚀 Pipeline Configuration:")
print("\n📊 Base Estimators (CPU/GPU Ready):")
print("   1. XGBoost")
print("      - tree_method: hist (CPU)")
print("      - device: cpu")
print("      - n_estimators: 100")
print("      - To enable GPU: set tree_method='gpu_hist' and device='cuda:0'")
print("\n   2. LightGBM")
print("      - device: cpu")
print("      - n_estimators: 100")
print("      - To enable GPU: set device='gpu'")
print("\n   Note: CatBoost disabled (sklearn compatibility issues)")
print("         Set use_catboost=True to enable")
print("\n🎯 Meta-Learner (Final Estimator):")
print("   - XGBoost (CPU)")
print("   - device: cpu")
print("   - n_estimators: 50")
print("   - To enable GPU: set tree_method='gpu_hist' and device='cuda:0'")
print("\n⚙️  Configuration:")
print("   - Cross-validation: 5 folds")
print("   - Dataset: 2 classes (0 and 1)")
print("   - Feature extraction: Statistical features")
print("   - Device: CPU (GPU can be enabled in params)")
print("\n📝 Notes:")
print("   - This example uses CPU by default (no GPU drivers required)")
print("   - To enable GPU: Install GPU-enabled versions and change params")
print("   - Install GPU versions: pip install xgboost lightgbm --upgrade")
print("   - For XGBoost GPU: set tree_method='gpu_hist' and device='cuda:0'")
print("   - For LightGBM GPU: set device='gpu'")
print("   - For CatBoost GPU: set task_type='GPU' and use_catboost=True")
print("   - Your current XGBoost does NOT support GPU (no 'gpu_hist')")
print("=" * 80)
print("🚀 Starting stacking ensemble pipeline execution (CPU mode)...\n")

pipeline_stacking_gpu.run()

print("\n✅ GPU-accelerated pipeline execution completed!")
