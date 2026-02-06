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
from ThreeWToolkit.models.stacking_models import StackingModelsConfig
from ThreeWToolkit.trainer.trainer import TrainerConfig
from ThreeWToolkit.core.base_feature_extractor import (
    StatisticalConfig,
)
import torch

dataset_path = "../../../dataset"

# Define the Stacking model configuration
# Using multiple base estimators with a meta-learner
config_model_stacking = StackingModelsConfig(
    model_type=ModelTypeEnum.STACKING,
    base_estimators=[
        {
            'name': 'random_forest',
            'model_type': ModelTypeEnum.RANDOM_FOREST,
            'params': {
                'n_estimators': 100,
                'max_depth': 10,
                'min_samples_split': 5,
                'verbose': 1,  # Show progress for RF
                'n_jobs': -1,
            }
        },
        {
            'name': 'gradient_boosting',
            'model_type': ModelTypeEnum.GRADIENT_BOOSTING,
            'params': {
                'n_estimators': 50,
                'learning_rate': 0.1,
                'max_depth': 5,
                'verbose': 1,  # Show progress for GB
            }
        },
        {
            'name': 'svm',
            'model_type': ModelTypeEnum.SVM,
            'params': {
                'kernel': 'rbf',
                'C': 1.0,
                'probability': True,  # Required for stacking
                'verbose': True,  # Show progress for SVM
            }
        },
        {
            'name': 'knn',
            'model_type': ModelTypeEnum.KNN,
            'params': {
                'n_neighbors': 5,
                'weights': 'distance',
                'n_jobs': -1,
            }
        }
    ],
    final_estimator_type=ModelTypeEnum.LOGISTIC_REGRESSION,
    final_estimator_params={
        'C': 1.0,
        'max_iter': 1000,
        'verbose': 1,  # Show progress for final estimator
        'n_jobs': -1,
    },
    cv=5,  # 5-fold cross-validation for meta-features
    stack_method='auto',  # Automatically choose best method
    passthrough=False,  # Don't pass original features to meta-learner
    verbose=2,  # Verbose level for StackingClassifier (0-3)
    n_jobs=-1,  # Use all CPU cores
    random_seed=42
)

# Pipeline with Stacking Ensemble and Statistical Features
pipeline_stacking = Pipeline(
    [
        ParquetDatasetConfig(
            path=dataset_path,
            split=None,
            force_download=False,
            columns=["T-JUS-CKP", "T-MON-CKP"],
            target_column="class",
            target_class=[0, 1],
        ),
        ImputeMissingConfig(strategy="mean", columns=None),  # Impute all columns
        NormalizeConfig(norm="l2"),
        WindowingConfig(window_size=150),
        StatisticalConfig(),  # Extract statistical features
        TrainerConfig(
            optimizer="adam",
            criterion="cross_entropy",
            batch_size=64,
            epochs=1,  # Only 1 epoch needed for sklearn models
            seed=42,
            config_model=config_model_stacking,
            device="cuda" if torch.cuda.is_available() else "cpu",
            learning_rate=0.0005,
            cross_validation=False,  # Stacking already does internal CV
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
print("Pipeline with Stacking Ensemble Model created successfully!")
print("=" * 80)
print("\nThis pipeline will:")
print("1. Load dataset with 2 classes (0 and 1)")
print("2. Apply mean imputation to all columns")
print("3. Normalize the data (L2 norm)")
print("4. Create windows of size 150")
print("5. Extract statistical features")
print("6. Train Stacking Ensemble with:")
print("   - Base Models:")
print("     * Random Forest (100 trees, parallel)")
print("     * Gradient Boosting (50 estimators)")
print("     * SVM (RBF kernel)")
print("     * KNN (5 neighbors, parallel)")
print("   - Meta-learner: Logistic Regression (parallel)")
print("   - Cross-validation: 5 folds (internal)")
print("   - Parallelization: Using all CPU cores")
print("   - ⚠️  Note: Scikit-learn models run on CPU (no GPU support)")
print("7. Generate comprehensive assessment report")
print("=" * 80)
print("\n🚀 Starting pipeline execution...\n")

pipeline_stacking.run()

print("\n✅ Pipeline execution completed!")
