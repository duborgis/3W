import sys
sys.path.insert(0, '../../toolkit')

from ThreeWToolkit.core.enums import EventPrefixEnum
from ThreeWToolkit.pipeline import Pipeline
from ThreeWToolkit.core.base_dataset import ParquetDatasetConfig
from ThreeWToolkit.core.base_preprocessing import (
    ImputeMissingConfig,
    NormalizeConfig,
    WindowingConfig,
)
from ThreeWToolkit.core.base_label_transform import BinarizeLabelConfig
from ThreeWToolkit.core.base_assessment import ModelAssessmentConfig
from ThreeWToolkit.core.enums import TaskType
from ThreeWToolkit.models.mlp import MLPConfig
from ThreeWToolkit.trainer.trainer import TrainerConfig
from ThreeWToolkit.core.base_feature_extractor import StatisticalConfig
import pandas as pd

config_model = MLPConfig(
    hidden_sizes=(128, 64, 32),
    output_size=2,
    random_seed=42,
    activation_function="relu",
    regularization=None,
)

pipeline = Pipeline([
    ParquetDatasetConfig(
        path="../../dataset",
        target_class=[0, 8, 9],
        clean_data=True,
        columns=['P-PDG', 'P-TPT', 'T-TPT'],
        event_type=[EventPrefixEnum.REAL],
        files_per_batch=10
    ),
    ImputeMissingConfig(strategy="mean", columns=None),
    NormalizeConfig(norm="l2"),
    BinarizeLabelConfig(normal_class=0, target_column="class"),
    WindowingConfig(window_size=150),
    StatisticalConfig(),
    TrainerConfig(
        optimizer="adam",
        criterion="cross_entropy",
        batch_size=64,
        epochs=1,
        seed=42,
        config_model=config_model,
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
])

print("Processing batches to check labels...")

dfs = []
for i, batch in enumerate(pipeline.step_data_loader.iterbatches()):
    print(f"\nBatch {i+1}:")
    df_processed = pipeline.run_prep_steps(batch)
    
    # Check labels
    unique_labels = set(df_processed["label"].unique())
    print(f"  Unique labels after processing: {unique_labels}")
    print(f"  Label counts: {df_processed['label'].value_counts().to_dict()}")
    
    dfs.append(df_processed)
    
    if i >= 2:  # Check first 3 batches
        break

print("\n=== Final Check ===")
df_all = pd.concat(dfs, ignore_index=True)
print(f"Total samples: {len(df_all)}")
print(f"Unique labels: {sorted(df_all['label'].unique())}")
print(f"Label distribution:\n{df_all['label'].value_counts()}")
print(f"\nLabel dtype: {df_all['label'].dtype}")
print(f"Min label: {df_all['label'].min()}")
print(f"Max label: {df_all['label'].max()}")
