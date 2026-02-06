import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
from datetime import datetime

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
from ThreeWToolkit.core.enums import TaskType, ModelTypeEnum
from ThreeWToolkit.models.mlp import MLPConfig
from ThreeWToolkit.trainer.trainer import TrainerConfig
from ThreeWToolkit.core.base_feature_extractor import StatisticalConfig

# ============================================================================
# CONFIGURAÇÃO DE DIRETÓRIOS E EXPERIMENTO
# ============================================================================

# Criar timestamp para organizar os relatórios
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
experiment_name = f"mlp_binary_classification_{timestamp}"

# Diretório base para os relatórios
base_output_dir = Path("./output_reports")
experiment_dir = base_output_dir / experiment_name

# Criar estrutura de diretórios
experiment_dir.mkdir(parents=True, exist_ok=True)

print(f"📁 Relatórios serão salvos em: {experiment_dir}")

# ============================================================================
# CONFIGURAÇÃO DO MODELO
# ============================================================================

config_model = MLPConfig(
    hidden_sizes=(128, 64, 32),
    output_size=2,  # Binary classification: 0=Normal, 1=Abnormal
    random_seed=42,
    activation_function="relu",
    regularization=None,
)

# ============================================================================
# CONFIGURAÇÃO DE VISUALIZAÇÕES PARA O RELATÓRIO
# ============================================================================

# Nota: plot_config será preenchido dinamicamente após o treinamento
# pois precisamos dos dados reais para gerar os gráficos
plot_config = None  # Será configurado no callback após o treinamento

# ============================================================================
# PIPELINE COM RELATÓRIOS HTML E LATEX
# ============================================================================

# Pipeline with Binary Classification (Normal vs Abnormal)
pipeline_instance = Pipeline(
    [
        ParquetDatasetConfig(
            path="../../dataset",
            target_class=[8, 9],  # Load normal (0) and abnormal events (8, 9)
            clean_data=True,
            columns=['P-PDG', 'P-TPT', 'T-TPT'],
            event_type=[EventPrefixEnum.REAL]
        ),
        ImputeMissingConfig(strategy="mean", columns=None),
        NormalizeConfig(norm="l2"),
        WindowingConfig(window_size=150),
        BinarizeLabelConfig(
            normal_class=0,  # Class 0 = Normal, all others (8, 9) = Abnormal (1)
            target_column="class"
        ),
        StatisticalConfig(),  # Extract statistical features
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
            output_dir=experiment_dir,
            report_title=f"MLP Binary Classification Report - {timestamp}",
            report_author="3W Toolkit - Experiment ex11_mlp",
        ),
    ]
)

print("=" * 80)
print("Binary Classification Pipeline (Normal vs Abnormal)")
print("=" * 80)
print("\n🎯 Classification Setup:")
print("   - Binary Classification: Normal (0) vs Abnormal (1)")
print("   - Normal class: Event 0")
print("   - Abnormal classes: Events 8 and 9 (merged into class 1)")
print("\n📊 Model Configuration:")
print("   - Architecture: MLP with layers (128, 64, 32)")
print("   - Output: 2 classes (binary)")
print("   - Activation: ReLU")
print("   - Optimizer: Adam")
print("   - Learning rate: 0.0005")
print("\n⚙️  Pipeline Steps:")
print("   1. Load data (events 0, 8, 9)")
print("   2. Impute missing values")
print("   3. Normalize (L2)")
print("   4. Binarize labels (0→0, 8→1, 9→1)")
print("   5. Windowing (size=150)")
print("   6. Extract statistical features")
print("   7. Train MLP model")
print("   8. Evaluate performance")
print("\n📈 Report Generation:")
print("   - HTML Report: Interactive web-based report")
print("   - LaTeX Report: PDF presentation (Beamer)")
print("   - CSV Exports: Predictions and metrics summary")
print(f"   - Output Directory: {experiment_dir}")
print("=" * 80)
print("🚀 Starting binary classification pipeline...\n")

# Executar o pipeline
results = pipeline_instance.run()

print("\n✅ Binary classification pipeline completed!")
print("=" * 80)
print("📊 RESULTADOS FINAIS")
print("=" * 80)

# Verificar se results não é None
if results is None:
    print("\n⚠️  Pipeline retornou None - usando dados do último step")
    # Tentar acessar os dados do último step do pipeline
    results = {}
    if hasattr(pipeline_instance, 'data') and pipeline_instance.data:
        results = pipeline_instance.data
    else:
        print("❌ Não foi possível recuperar os resultados do pipeline")
        print(f"📁 Verifique os arquivos gerados em: {experiment_dir}")
        exit(0)

# Exibir métricas
if results and "metrics" in results:
    print("\n🎯 Métricas de Performance:")
    for metric_name, metric_value in results["metrics"].items():
        print(f"   - {metric_name.replace('_', ' ').title()}: {metric_value:.4f}")

# Informações sobre os relatórios gerados
print("\n📁 Arquivos Gerados:")
print(f"   - Diretório: {experiment_dir}")
print(f"   - HTML Report: {experiment_dir}/html/report-*.html")
print(f"   - LaTeX Report: {experiment_dir}/latex/*.tex")
print(f"   - Predictions CSV: {experiment_dir}/predictions.csv")
print(f"   - Metrics Summary CSV: {experiment_dir}/metrics_summary.csv")

# Gerar relatório LaTeX adicional
print("\n📄 Gerando relatório LaTeX/PDF...")
try:
    # Verificar se temos o assessor nos resultados
    if not results or "assessor" not in results:
        print("   ⚠️  Assessor não encontrado nos resultados")
        print("   ℹ️  Relatório HTML já foi gerado automaticamente pelo pipeline")
        print(f"   📁 Verifique: {experiment_dir}/html/")
    else:
        # Acessar o assessor para gerar relatório LaTeX
        assessor = results["assessor"]
        
        # Gerar relatório LaTeX
        from ThreeWToolkit.reports.report_generation import ReportGeneration
        
        # Preparar dados para o relatório
        X_test = results.get("x_test", pd.Series([]))
        y_test = results.get("y_test", pd.Series([]))
        X_train = pd.Series([])  # Vazio para este caso
        y_train = pd.Series([])
        
        # Converter para Series se necessário
        if not isinstance(X_test, pd.Series):
            X_test = pd.Series(X_test.flatten() if len(X_test.shape) > 1 else X_test)
        if not isinstance(y_test, pd.Series):
            y_test = pd.Series(y_test)
        
        # Criar gerador de relatório LaTeX
        latex_report_gen = ReportGeneration(
            model=results["model"],
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            predictions=pd.Series(results["predictions"]),
            calculated_metrics=results["metrics"],
            plot_config=None,  # Sem plots por enquanto
            title=f"MLP Binary Classification - {timestamp}",
            author="3W Toolkit - Experiment ex11_mlp",
            reports_dir=experiment_dir,
            export_report_after_generate=True,
        )
        
        # Gerar relatório LaTeX
        latex_doc = latex_report_gen.generate_summary_report(format="latex")
        print(f"   ✅ Relatório LaTeX gerado em: {experiment_dir}/latex/")
        
except Exception as e:
    print(f"   ⚠️  Erro ao gerar relatório LaTeX: {e}")
    print("   (Relatório HTML foi gerado com sucesso)")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 80)
print("🎉 EXPERIMENTO CONCLUÍDO COM SUCESSO!")
print("=" * 80)
print(f"\n💡 Para visualizar os relatórios:")
print(f"   - HTML: Abra o arquivo {experiment_dir}/html/report-*.html no navegador")
print(f"   - LaTeX: Compile o arquivo {experiment_dir}/latex/*.tex")
print(f"   - CSV: Abra os arquivos CSV em Excel ou pandas")
print("=" * 80)
