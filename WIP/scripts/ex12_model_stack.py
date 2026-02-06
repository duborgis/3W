"""
Exemplo avançado com visualizações no relatório - Versão 2
Esta versão gera os plots corretamente usando um callback após o treinamento
"""

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from ThreeWToolkit.models.sklearn_models import SklearnModelsConfig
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
from ThreeWToolkit.models.stacking_gpu_models import StackingGPUModelsConfig
# ============================================================================
# CONFIGURAÇÃO DE DIRETÓRIOS E EXPERIMENTO
# ============================================================================

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
experiment_name = f"stack_0_binary_with_plots_v2_{timestamp}"
base_output_dir = Path("./output_reports")
experiment_dir = base_output_dir / experiment_name
experiment_dir.mkdir(parents=True, exist_ok=True)

print(f"📁 Relatórios serão salvos em: {experiment_dir}")

# ============================================================================
# CONFIGURAÇÃO DO MODELO
# ============================================================================

config_model = StackingGPUModelsConfig(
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

# ============================================================================
# PIPELINE INICIAL (SEM ASSESSMENT)
# ============================================================================

print("=" * 80)
print("STACK Binary Classification with Visualizations - V2")
print("=" * 80)
print("🚀 Starting pipeline (training phase)...\n")

pipeline_instance = Pipeline(
    [
        ParquetDatasetConfig(
            path="../../dataset",
            target_class=[0, 8, 9],
            clean_data=True,
            columns=['P-PDG', 'P-TPT', 'T-TPT'],
            event_type=[EventPrefixEnum.REAL]
        ),
        ImputeMissingConfig(strategy="mean", columns=None),
        NormalizeConfig(norm="l2"),
        WindowingConfig(window_size=150),
        BinarizeLabelConfig(
            normal_class=0,
            target_column="class"
        ),
        StatisticalConfig(),
        TrainerConfig(
            optimizer="adam",
            criterion="cross_entropy",
            batch_size=64,
            epochs=3,
            seed=42,
            config_model=config_model,
            learning_rate=0.0005,
            cross_validation=False,
            shuffle_train=True,
        ),
        # Adicionar assessment básico (será sobrescrito depois com plots)
        ModelAssessmentConfig(
            metrics=["balanced_accuracy", "precision", "recall", "f1"],
            task_type=TaskType.CLASSIFICATION,
            export_results=True,
            generate_report=False,  # Não gerar agora, faremos manualmente
            output_dir=experiment_dir,
        ),
    ]
)

# Executar pipeline até o treinamento
results = pipeline_instance.run()

print("\n✅ Training completed!")

# O Pipeline não retorna nada, mas os dados ficam no step de assessment
if pipeline_instance.step_model_assessment is None:
    print("❌ Assessment step não encontrado")
    exit(1)

# Acessar os resultados do assessment
assessor = pipeline_instance.step_model_assessment
if not hasattr(assessor, 'results') or not assessor.results:
    print("❌ Resultados não encontrados no assessor")
    exit(1)

results = assessor.results

# Debug: mostrar chaves disponíveis
print(f"\n🔍 Debug - Chaves disponíveis: {list(results.keys())}")

# ============================================================================
# ASSESSMENT MANUAL COM PLOTS
# ============================================================================

print("\n📊 Executando assessment com visualizações...\n")

try:
    from ThreeWToolkit.assessment.model_assess import ModelAssessment
    from ThreeWToolkit.reports.report_generation import ReportGeneration
    
    # Extrair dados necessários - usar as chaves corretas
    # As chaves disponíveis são: model_name, task_type, predictions, true_values, X_test, metrics, config, timestamp
    
    # Debug: verificar atributos do pipeline
    print(f"   🔍 Atributos do pipeline: {[attr for attr in dir(pipeline_instance) if 'step' in attr.lower()]}")
    
    # Tentar obter o modelo de diferentes formas
    model = None
    
    # Tentar 1: step_trainer
    if hasattr(pipeline_instance, 'step_trainer') and pipeline_instance.step_trainer:
        print(f"   🔍 step_trainer encontrado: {pipeline_instance.step_trainer}")
        if hasattr(pipeline_instance.step_trainer, 'model'):
            model = pipeline_instance.step_trainer.model
            print(f"   ✅ Modelo obtido do step_trainer")
    
    # Tentar 2: step_model_assessment
    if model is None and hasattr(pipeline_instance, 'step_model_assessment'):
        print(f"   🔍 step_model_assessment encontrado")
        if hasattr(pipeline_instance.step_model_assessment, 'model'):
            model = pipeline_instance.step_model_assessment.model
            print(f"   ✅ Modelo obtido do step_model_assessment")
    
    # Tentar 3: procurar em todos os steps
    if model is None:
        print(f"   🔍 Procurando modelo em todos os steps...")
        for attr_name in dir(pipeline_instance):
            if attr_name.startswith('step_'):
                step = getattr(pipeline_instance, attr_name)
                if step and hasattr(step, 'model'):
                    model = step.model
                    print(f"   ✅ Modelo encontrado em {attr_name}")
                    break
    
    X_test = results.get("X_test")  # Maiúsculo
    y_test = results.get("true_values")  # Usar true_values ao invés de y_test
    
    if model is None:
        raise ValueError("Modelo não encontrado no pipeline")
    if X_test is None:
        raise ValueError("X_test não encontrado nos resultados")
    if y_test is None:
        raise ValueError("true_values não encontrado nos resultados")
    
    print(f"   ✅ Modelo: {type(model).__name__}")
    print(f"   ✅ X_test shape: {X_test.shape if hasattr(X_test, 'shape') else len(X_test)}")
    print(f"   ✅ y_test shape: {y_test.shape if hasattr(y_test, 'shape') else len(y_test)}")
    
    # Criar configuração de assessment
    assessment_config = ModelAssessmentConfig(
        metrics=["balanced_accuracy", "precision", "recall", "f1"],
        task_type=TaskType.CLASSIFICATION,
        export_results=True,
        generate_report=False,  # Vamos gerar manualmente com plots
        output_dir=experiment_dir,
    )
    
    # Executar assessment
    assessor = ModelAssessment(assessment_config)
    assessment_results = assessor.evaluate(model, X_test, y_test)
    
    print("\n✅ Assessment completed!")
    print("\n🎯 Métricas:")
    for metric_name, metric_value in assessment_results["metrics"].items():
        print(f"   - {metric_name.replace('_', ' ').title()}: {metric_value:.4f}")
    
    # ========================================================================
    # PREPARAR DADOS PARA PLOTS
    # ========================================================================
    
    print("\n📈 Preparando visualizações...")
    
    # Usar predictions e true_values dos resultados já calculados
    predictions = results.get("predictions")
    true_values = results.get("true_values")
    
    if predictions is None or true_values is None:
        raise ValueError("Predictions ou true_values não encontrados")
    
    # Converter para Series
    if not isinstance(X_test, pd.Series):
        X_test_flat = X_test.flatten() if len(X_test.shape) > 1 else X_test
        X_test_series = pd.Series(X_test_flat)
    else:
        X_test_series = X_test
    
    y_test_series = pd.Series(true_values)
    predictions_series = pd.Series(predictions)
    
    # Limitar tamanho para performance
    sample_size = min(1000, len(y_test_series))
    
    # Criar DataFrame para correlação
    df_for_correlation = pd.DataFrame({
        'True_Values': y_test_series.iloc[:sample_size],
        'Predictions': predictions_series.iloc[:sample_size],
        'Feature_Sample': X_test_series.iloc[:sample_size] if len(X_test_series) >= sample_size else X_test_series,
    })
    
    # ========================================================================
    # CONFIGURAÇÃO DE PLOTS
    # ========================================================================
    
    plot_config = {
        "PlotSeries": {
            "series": y_test_series.iloc[:sample_size],
            "title": "True Values Distribution (First 1000 samples)",
            "xlabel": "Sample Index",
            "ylabel": "Class (0=Normal, 1=Abnormal)",
        },
        "PlotMultipleSeries": {
            "series_list": [
                y_test_series.iloc[:sample_size],
                predictions_series.iloc[:sample_size]
            ],
            "title": "True Values vs Predictions (First 1000 samples)",
            "xlabel": "Sample Index",
            "ylabel": "Class",
            "labels": ["True Values", "Predictions"],
        },
        "PlotCorrelationHeatmap": {
            "df_of_series": df_for_correlation,
            "title": "Feature Correlation Heatmap",
        },
    }
    
    print(f"   ✅ {len(plot_config)} visualizações configuradas")
    
    # ========================================================================
    # GERAR RELATÓRIO HTML COM PLOTS
    # ========================================================================
    
    print("\n📄 Gerando relatório HTML com visualizações...")
    
    # Usar as métricas já calculadas do results original
    calculated_metrics = results.get("metrics", {})
    
    html_report_gen = ReportGeneration(
        model=model,
        X_train=pd.Series([]),
        y_train=pd.Series([]),
        X_test=X_test_series,
        y_test=y_test_series,
        predictions=predictions_series,
        calculated_metrics=calculated_metrics,
        plot_config=plot_config,
        title=f"STACK Binary Classification with Plots - {timestamp}",
        author="3W Toolkit - Advanced Visualizations",
        reports_dir=experiment_dir,
        export_report_after_generate=True,
    )
    
    html_doc = html_report_gen.generate_summary_report(format="html")
    print(f"   ✅ Relatório HTML gerado com visualizações!")
    
except Exception as e:
    print(f"\n❌ Erro durante assessment/relatórios: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

# ============================================================================
# RESUMO FINAL
# ============================================================================

print("\n" + "=" * 80)
print("📊 RESULTADOS FINAIS")
print("=" * 80)

print("\n🎯 Métricas de Performance:")
# Usar as métricas dos resultados originais
for metric_name, metric_value in results.get("metrics", {}).items():
    print(f"   - {metric_name.replace('_', ' ').title()}: {metric_value:.4f}")

print("\n📁 Arquivos Gerados:")
print(f"   - Diretório: {experiment_dir}")

# Verificar relatórios HTML
html_reports = list(experiment_dir.glob("report-*/html/report-*.html"))
if html_reports:
    print(f"\n   📊 Relatório HTML:")
    print(f"      - {html_reports[0]}")
    
    # Verificar plots HTML
    html_plots_dir = html_reports[0].parent / "plots"
    if html_plots_dir.exists():
        plots = list(html_plots_dir.glob("*.png"))
        print(f"      - ✅ {len(plots)} gráficos gerados em: {html_plots_dir}")
        for plot in plots:
            print(f"        • {plot.name}")
    else:
        print(f"      - ⚠️  Diretório de plots não encontrado: {html_plots_dir}")

# CSV files
csv_files = list(experiment_dir.glob("*.csv"))
if csv_files:
    print(f"\n   � Arquivos CSV:")
    for csv_file in csv_files:
        print(f"      - {csv_file.name}")

print("\n" + "=" * 80)
print("🎉 EXPERIMENTO CONCLUÍDO COM SUCESSO!")
print("=" * 80)

if html_reports:
    print(f"\n💡 Para visualizar o relatório HTML:")
    print(f"   xdg-open {html_reports[0]}")
    print(f"\n   Ou abra diretamente no navegador:")
    print(f"   file://{html_reports[0].absolute()}")

print("\n" + "=" * 80)
