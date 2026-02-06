import pandas as pd
import matplotlib.pyplot as plt
import torch

from tqdm import tqdm

from ThreeWToolkit.preprocessing import Windowing
from ThreeWToolkit.core.base_preprocessing import WindowingConfig
from ThreeWToolkit.trainer.trainer import ModelTrainer, TrainerConfig
from ThreeWToolkit.models.mlp import MLPConfig
from ThreeWToolkit.dataset import ParquetDataset
from ThreeWToolkit.core.base_dataset import ParquetDatasetConfig
from ThreeWToolkit.core.base_assessment import ModelAssessmentConfig
from ThreeWToolkit.assessment.model_assess import ModelAssessment
from ThreeWToolkit.core.enums import TaskType, EventPrefixEnum
from utilss.postgre_client import PostgreClient
from ThreeWToolkit.reports.report_generation import ReportGeneration
from sklearn.model_selection import train_test_split

client = PostgreClient()
DATASET_PATH = "../../dataset"
DATASET_COLUMNS = ["T-PDG", "P-TPT", "T-TPT", "P-MON-CKP", "T-JUS-CKP"]
TARGET_CLASSES = [1, 2, 5, 6, 7, 8]
WINDOW_SIZE = 180
FEATURES_LIST = ["median", "mean", "std", "var", "max", "min"] #conjunto mínimo de características: mediana, média, desvio padrão, variância, máximo e mínimo.


parquet_config = ParquetDatasetConfig(
    path=DATASET_PATH,
    split=None,
    force_download=False,
    columns=DATASET_COLUMNS,
    event_type=[EventPrefixEnum.REAL],
    target_column="class",
    target_class=TARGET_CLASSES,
    clean_data=False,
)
ds = ParquetDataset(parquet_config)


# Alguns eventos possuem colunas com valor zerado ou NaN mais que 50%, remover esses eventos
valid_events = []
for event in tqdm(ds):
    if (event["signal"][DATASET_COLUMNS] == 0).all().any():
        continue
    elif event["signal"][DATASET_COLUMNS].isna().mean().any() > 0.5:
        continue
    else:
        valid_events.append(event)
        
ds = valid_events


# Precisamos agora normalizar os dados por coluna (feature scaling)
print("Normalizing data...")
for event in tqdm(ds):
    signal = event["signal"][DATASET_COLUMNS]
    event["signal"][DATASET_COLUMNS] = (signal - signal.mean()) / signal.std()


# Preencher labels NaN com o valor 0
print("Filling NaN labels with 0...")
for event in tqdm(ds):
    event["label"]["class"] = event["label"]["class"].fillna(0)
    event["label"]["class"] = event["label"]["class"].astype(int)
print("Data normalization and NaN filling completed!")



# Configure the MLP model
mlp_config = MLPConfig(
    input_size=WINDOW_SIZE * len(DATASET_COLUMNS),  # Adjusted input size
    hidden_sizes=(128, 64, 32, 16),
    output_size=2,  # 2 classes
    random_seed=11,
    activation_function="relu",
    regularization=None,
)

# Configure the trainer
trainer_config = TrainerConfig(
    optimizer="adam",
    criterion="cross_entropy",
    batch_size=32,
    epochs=20,
    seed=11,
    config_model=mlp_config,
    learning_rate=0.001,
    device="cuda" if torch.cuda.is_available() else "cpu",
    cross_validation=False,
    shuffle_train=True,
)

# Configure model assessment
assessment_config = ModelAssessmentConfig(
    metrics=["balanced_accuracy", "precision", "recall", "f1"],
    task_type=TaskType.CLASSIFICATION,
    class_names=["Class_0", "Class_1"],
    export_results=True,
    generate_report=True,
)

# Initialize trainer and assessor
trainer = ModelTrainer(trainer_config)
assessor = ModelAssessment(assessment_config)

# Display the model architecture
print("Model Architecture:")
print(trainer.model)


# Select target columns and prepare training data with windowing
dfs = []

# Configure windowing
wind = Windowing(WindowingConfig(
    window="hann",
    window_size=WINDOW_SIZE,
    overlap=0.5,
    pad_last_window=True
))

label_wind = Windowing(WindowingConfig(
    window="boxcar",
    window_size=WINDOW_SIZE,
    overlap=0.5,
    pad_last_window=True
))

print("Processing events with windowing...")
for event in tqdm(ds):
    # Apply windowing to the selected column
    windowed_signal = wind(event["signal"][DATASET_COLUMNS])
    windowed_label = label_wind(event["label"]["class"])
    # Remove the window column (not needed for training)
    windowed_signal.drop(columns=["win"], inplace=True)
    windowed_label.drop(columns=["win"], inplace=True)
    # Add the label for this event
    windowed_signal["label"] = windowed_label.mode(axis=1)[0].values#np.unique(event["label"]["class"])[0]
    windowed_signal["label"] = windowed_signal["label"].astype(int)
    dfs.append(windowed_signal)
    
# Convert all windowed_label to 0 and 1
for i in range(len(dfs)):
    dfs[i]["label"] = dfs[i]["label"].apply(lambda x: 1 if x in TARGET_CLASSES else 0)
    
# Concatenate all windowed data
dfs_final = pd.concat(dfs, ignore_index=True, axis=0)


print("Preprocessing completed!")
print(f"Total windows: {len(dfs_final)}")
print(f"Window size: {WINDOW_SIZE}")
print(f"Features per window: {dfs_final.shape[1] - 1}")  # -1 for label column
print("Label distribution:")
print(dfs_final["label"].value_counts().sort_index())


# Prepare training data
x_train = dfs_final.iloc[:, :-1]  # All columns except the last one (label)
y_train = dfs_final["label"].astype(int)  # Convert labels to integers

# Split into training and test sets
x_train, x_test, y_train, y_test = train_test_split(
    x_train, y_train, test_size=0.2, random_state=42, stratify=y_train
)


print("Starting model training...")
print(f"Training data shape: {x_train.shape}")
print(f"Training labels shape: {y_train.shape}")

# Train the MLP model using the ModelTrainer interface
trainer.train(x_train=x_train, y_train=y_train)

print("Training completed!")


# Method 1: Direct assessment using trainer
print("=== Method 1: Direct Assessment using Trainer ===")
trainer_results = trainer.assess(x_train, y_train, assessment_config)


# Method 2: Using ModelAssessment class (recommended)
print("\n=== Method 2: Using ModelAssessment Class (Recommended) ===")
results = assessor.evaluate(trainer.model, x_train, y_train)
print("\nDetailed Results:")
results


# Make predictions on test set

predictions = trainer.model.predict(x_test)


# Display summary metrics
print("=== Model Performance Summary ===")
print(assessor.summary())


# Visualize training history
plt.figure(figsize=(12, 5))

# Plot training and validation loss
plt.subplot(1, 2, 1)
plt.plot(trainer.history[0]["val_loss"], label="Validation Loss", marker='o')
plt.plot(trainer.history[0]["train_loss"], label="Training Loss", marker='s')
plt.title("Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Print final training statistics
print("=== Final Training Statistics ===")
print(f"Final Training Loss: {trainer.history[0]['train_loss'][-1]:.4f}")
print(f"Final Validation Loss: {trainer.history[0]['val_loss'][-1]:.4f}")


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
        "series": ds[0]["signal"][DATASET_COLUMNS[0]],
        "title": "Time Series"
    },
    "PlotMultipleSeries": {
        "series_list": [ds[0]["signal"]['T-TPT'[0]], ds[1]["signal"]['P-TPT'[0]]],
        "title": "Series Comparison"
    },
    "PlotCorrelationHeatmap": {
        "df_of_series": ds[0]['signal'][DATASET_COLUMNS],
        "title": "Feature Correlation"
    },
    # "PlotFFT": {
    #     "series": your_series,
    #     "title": "Frequency Analysis"
    # },
    # "SeasonalDecompose": {
    #     "series": your_series,
    #     "title": "Seasonal Decomposition"
    # },
    # "PlotWaveletSpectrogram": {
    #     "series": your_series,
    #     "title": "Wavelet Spectrogram"
    # }
}
metrics = assessment_config.calculate_metrics()
report = ReportGeneration(
    model=trainer.model,                    # Trained model
    X_train=x_train,                     # Training data (pd.Series)
    y_train=y_train,                     # Training labels (pd.Series)
    X_test=x_test,                       # Test data (pd.Series)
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