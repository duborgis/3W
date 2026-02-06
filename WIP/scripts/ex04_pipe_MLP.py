import matplotlib.pyplot as plt

from ThreeWToolkit.pipeline import Pipeline
from ThreeWToolkit.core.base_dataset import ParquetDatasetConfig
from ThreeWToolkit.core.base_preprocessing import (
    ImputeMissingConfig,
    NormalizeConfig,
    WindowingConfig,
)
from ThreeWToolkit.core.base_assessment import ModelAssessmentConfig
from ThreeWToolkit.core.enums import TaskType
from ThreeWToolkit.models.mlp import MLPConfig
from ThreeWToolkit.trainer.trainer import TrainerConfig
from ThreeWToolkit.core.base_feature_extractor import (
    StatisticalConfig,
    EWStatisticalConfig,
    WaveletConfig,
)
from utilss.postgre_client import PostgreClient


client = PostgreClient()
TARGET_CLASS = '1'

def convert_column_list_to_tag(column_list):
    def inner(name: str):
        return name.upper().replace("_", "-").replace("AVG-", "")
    
    tags = [inner(col) for col in column_list]
    print(tags)
    return tags

df_melhores_por_evento = client.execute_query_return_df(
    "SELECT * FROM best_variables_per_event"
)
all_best_vars = {}
for row in df_melhores_por_evento.itertuples():
    best_list = row.best_variables.strip('{}').split(',')
    best_list = convert_column_list_to_tag(best_list)
    best_list.remove('STATE')
    all_best_vars[row.event_id] = best_list

    
dataset_path = "../../dataset"


# Define the model configuration
config_model = MLPConfig(
    hidden_sizes=(64, 32),
    output_size=2,
    random_seed=42,
    activation_function="relu",
    regularization=None,
)


# Example 1: Pipeline with Statistical Features
config_model_stats = MLPConfig(
    hidden_sizes=(128, 64, 32),
    output_size=3,
    random_seed=42,
    activation_function="relu",
    regularization=None,
)

pipeline_stats = Pipeline(
    [
        ParquetDatasetConfig(
            path=dataset_path,
            split=None,
            force_download=False,
            columns=all_best_vars.get(TARGET_CLASS, None),
            target_column="class",
            target_class=[0, int(TARGET_CLASS)],
        ),
        ImputeMissingConfig(strategy="mean", columns=None),  # Impute all columns
        NormalizeConfig(norm="l2"),
        WindowingConfig(window_size=150),
        StatisticalConfig(),  # Extract statistical features
        TrainerConfig(
            optimizer="adam",
            criterion="cross_entropy",
            batch_size=64,
            epochs=50,
            seed=42,
            config_model=config_model_stats,
            learning_rate=0.0005,
            cross_validation=True,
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

print("Pipeline with Statistical Features created successfully!")
print("This pipeline will:")
print("1. Load dataset with 3 classes")
print("2. Apply mean imputation to all columns")
print("3. Standardize the data")
print("4. Create windows of size 150")
print("5. Extract statistical features")
print("6. Train MLP with cross-validation")
print("7. Generate comprehensive assessment report")



pipeline_stats.run()


# Visualize training history
hist = pipeline_stats.step_model_training.history[0]

plt.figure(figsize=(10, 5))
plt.plot(hist["val_loss"], label="Val Loss")
plt.plot(hist["train_loss"], label="Train Loss")
plt.title("Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.show()


assessment_config = ModelAssessmentConfig(
    metrics=["balanced_accuracy", "precision", "recall", "f1"],
    task_type=TaskType.CLASSIFICATION,                                  # Or TaskType.REGRESSION
    export_results=True,                                                # Save results to file
    generate_report=True ,                                              # Generate detailed HTML report
)


print("Assessment Configuration:")
print(f"Metrics: {assessment_config.metrics}")
print(f"Task type: {assessment_config.task_type}")
print(f"Export results: {assessment_config.export_results}")
print(f"Generate report: {assessment_config.generate_report}")
