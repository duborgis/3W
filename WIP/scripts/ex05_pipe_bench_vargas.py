from ThreeWToolkit.pipeline import Pipeline
from ThreeWToolkit.core.base_dataset import ParquetDatasetConfig
from ThreeWToolkit.core.base_preprocessing import (
    ImputeMissingConfig,
    NormalizeConfig,
    WindowingConfig,
)
from ThreeWToolkit.models.stacking_gpu_models import StackingGPUModelsConfig
from ThreeWToolkit.core.base_assessment import ModelAssessmentConfig
from ThreeWToolkit.core.enums import TaskType
from ThreeWToolkit.models.mlp import MLPConfig
from ThreeWToolkit.models.sklearn_models import SklearnModelsConfig
from ThreeWToolkit.trainer.trainer import TrainerConfig
from ThreeWToolkit.core.enums import EventPrefixEnum
from ThreeWToolkit.reports.report_generation import ReportGeneration
from ThreeWToolkit.core.base_feature_extractor import (
    StatisticalConfig,
)
from utilss.postgre_client import PostgreClient
from ThreeWToolkit.core.enums import ModelTypeEnum

client = PostgreClient()
DATASET_PATH = "../../dataset"
DATASET_COLUMNS = ["T-PDG", "P-TPT", "T-TPT", "P-MON-CKP", "T-JUS-CKP"]
DATASET_COLUMNS = ["P-TPT", "T-TPT", "P-MON-CKP", "T-JUS-CKP"]
TARGET_CLASSES = [1, 2, 5, 6, 7, 8]
FEATURES_LIST = ["median", "mean", "std", "var", "max", "min"] #conjunto mínimo de características: mediana, média, desvio padrão, variância, máximo e mínimo.
WINDOW_SIZE = 150
# Define the model configuration
config_model = MLPConfig(
    input_size=36,  # Adjusted input size
    hidden_sizes=(128, 64, 32, 16),
    output_size=8,
    random_seed=42,
    activation_function="relu",
    regularization=None,
)
config_model_stats = MLPConfig(
    hidden_sizes=(128, 64, 32),
    output_size=7,
    random_seed=42,
    activation_function="relu",
    regularization=None,
)
config_model_random = SklearnModelsConfig(
    model_type="RandomForest",
    model_params={
        "n_estimators": 100,
        "max_depth": 10,
        "min_samples_split": 2,
    },
    random_seed=42,
)

config_model_svm = SklearnModelsConfig(
    model_type="SVM",
    random_seed=42,
)
config_model_stacking_gpu = StackingGPUModelsConfig(
    model_type=ModelTypeEnum.STACKING_GPU,
    
    # Enable GPU-accelerated estimators
    use_xgboost=True,
    xgboost_params={
        'tree_method': 'hist',  # GPU acceleration (requires GPU-enabled XGBoost)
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
        'tree_method': 'hist',  # GPU acceleration
        'device': 'cuda:0',         # Use GPU device 0 (RTX 3060)
        'n_estimators': 50,
        'learning_rate': 0.1,
    },
    
    cv=5,  # Cross-validation folds for meta-features
    device='cuda',  # Use 'cuda' for GPU (for MLP if enabled)
    verbose=True,
    random_seed=42,
)


# Define Configurations
parquet_config = ParquetDatasetConfig(
            path=DATASET_PATH,
            split=None,
            force_download=False,
            columns=DATASET_COLUMNS,
            event_type=[EventPrefixEnum.REAL],
            target_column="class",
            target_class=TARGET_CLASSES,
            clean_data=True,
)
missing_impute_config = ImputeMissingConfig(
    strategy="mean", 
    columns=None # Impute all columns
)  
normalize_config = NormalizeConfig(
    norm="l2"
)
windowing_config = WindowingConfig(
    window_size=WINDOW_SIZE,    
)
feature_extractor_config = StatisticalConfig(
    features=FEATURES_LIST,
    columns=None # Extract features from all columns
)

trainer_config = TrainerConfig(
    optimizer="adam",
    criterion="cross_entropy",
    batch_size=64,
    epochs=50,
    seed=42,
    config_model=config_model,
    learning_rate=0.0005,
    cross_validation=True,
    shuffle_train=True,
)

assessment_config = ModelAssessmentConfig(
    metrics=["balanced_accuracy", "precision", "recall", "f1"],
    task_type=TaskType.CLASSIFICATION,
    export_results=True,
    generate_report=True,
)



# Example 1: Pipeline with Statistical Features

pipeline_stats = Pipeline(
    [
        parquet_config,
        missing_impute_config,
        normalize_config,
        windowing_config,
        feature_extractor_config,
        trainer_config,
        assessment_config,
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

# plt.figure(figsize=(10, 5))
# plt.plot(hist["val_loss"], label="Val Loss")
# plt.plot(hist["train_loss"], label="Train Loss")
# plt.title("Training and Validation Loss")
# plt.xlabel("Epoch")
# plt.ylabel("Loss")
# plt.legend()
# plt.show()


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


plot_config = {
    "PlotSeries": {
        "series": your_series,
        "title": "Time Series"
    },
    "PlotMultipleSeries": {
        "series_list": [series1, series2],
        "title": "Series Comparison"
    },
    "PlotCorrelationHeatmap": {
        "df_of_series": dataframe,
        "title": "Feature Correlation"
    },
    "PlotFFT": {
        "series": your_series,
        "title": "Frequency Analysis"
    },
    "SeasonalDecompose": {
        "series": your_series,
        "title": "Seasonal Decomposition"
    },
    "PlotWaveletSpectrogram": {
        "series": your_series,
        "title": "Wavelet Spectrogram"
    }
}
metrics = assessment.calculate_metrics()
report = ReportGeneration(
    model=your_model,                    # Trained model
    X_train=X_train,                     # Training data (pd.Series)
    y_train=y_train,                     # Training labels (pd.Series)
    X_test=X_test,                       # Test data (pd.Series)
    y_test=y_test,                       # Test labels (pd.Series)
    predictions=predictions,             # Model predictions (pd.Series)
    calculated_metrics=metrics,     # Dictionary with calculated metrics
    plot_config=plot_config,             # Visualization configuration
    title="My Report",                   # Report title
    author="Author Name",                # Author (default: "3W Toolkit Report")
    export_report_after_generate=False   # If True, automatically saves
)



# Generate (without auto-saving)
doc = report.generate_summary_report(format="latex")

# Save manually later
report.save_report(doc, filename="my_report", format="latex")


# Using default template (report_template.html)
html_content = report.generate_summary_report(format="html")

# Using custom template
html_content = report.generate_summary_report(
    format="html",
    template_name="my_custom_template.html"
)