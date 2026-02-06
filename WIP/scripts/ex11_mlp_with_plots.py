"""
Exemplo avançado com visualizações no relatório
Este arquivo mostra como adicionar gráficos aos relatórios HTML e LaTeX
"""

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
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

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
experiment_name = f"mlp_binary_with_plots_{timestamp}"
base_output_dir = Path("./output_reports")
experiment_dir = base_output_dir / experiment_name
experiment_dir.mkdir(parents=True, exist_ok=True)

print(f"📁 Relatórios serão salvos em: {experiment_dir}")

# ============================================================================
# CONFIGURAÇÃO DO MODELO
# ============================================================================

config_model = MLPConfig(
    hidden_sizes=(128, 64, 32),
    output_size=2,
    random_seed=42,
    activation_function="relu",
    regularization=None,
)

# ============================================================================
# PIPELINE INICIAL (SEM PLOTS)
# ============================================================================

pipeline_instance = Pipeline(
    [
        ParquetDatasetConfig(
            path="../../dataset",
            target_class=[8, 9],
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
            generate_report=True,  # ✅ Habilitado para gerar HTML automaticamente
            output_dir=experiment_dir,
            report_title=f"MLP Binary Classification with Plots - {timestamp}",
            report_author="3W Toolkit - Advanced Report",
        ),
    ]
)

print("=" * 80)
print("MLP Binary Classification with Visualizations")
print("=" * 80)
print("🚀 Starting pipeline...\n")

# Executar pipeline
results = pipeline_instance.run()

print("\n✅ Pipeline completed!")

# Verificar se results não é None
if results is None:
    print("\n⚠️  Pipeline retornou None - usando dados do último step")
    results = {}
    if hasattr(pipeline_instance, 'data') and pipeline_instance.data:
        results = pipeline_instance.data
    else:
        print("❌ Não foi possível recuperar os resultados do pipeline")
        print(f"📁 Verifique os arquivos gerados em: {experiment_dir}")
        exit(0)

# Debug: mostrar chaves disponíveis
print(f"\n🔍 Debug - Chaves disponíveis nos resultados: {list(results.keys()) if results else 'None'}")

print("📊 Gerando relatórios adicionais com visualizações customizadas...\n")

# ============================================================================
# GERAR RELATÓRIOS ADICIONAIS COM VISUALIZAÇÕES CUSTOMIZADAS
# ============================================================================

try:
    from ThreeWToolkit.reports.report_generation import ReportGeneration
    
    # Verificar se temos os dados necessários
    if not results:
        raise ValueError("Resultados do pipeline estão vazios")
    
    # Verificar se temos o modelo
    if "model" not in results:
        raise ValueError("Modelo não encontrado nos resultados")
    
    # Preparar dados
    X_test = results.get("x_test", pd.Series([]))
    y_test = results.get("y_test", pd.Series([]))
    predictions = results.get("predictions", np.array([]))
    
    # Validar dados
    if len(y_test) == 0:
        raise ValueError("y_test está vazio")
    if len(predictions) == 0:
        raise ValueError("predictions está vazio")
    
    # Converter para Series
    if not isinstance(X_test, pd.Series):
        X_test_flat = X_test.flatten() if len(X_test.shape) > 1 else X_test
        X_test = pd.Series(X_test_flat)
    if not isinstance(y_test, pd.Series):
        y_test = pd.Series(y_test)
    if not isinstance(predictions, pd.Series):
        predictions = pd.Series(predictions)
    
    # ========================================================================
    # CONFIGURAÇÃO DE PLOTS CUSTOMIZADOS
    # ========================================================================
    
    print("📈 Configurando visualizações customizadas...")
    
    # Criar DataFrame para correlação (exemplo com features estatísticas)
    sample_size = min(1000, len(y_test))  # Limitar para performance
    
    df_for_correlation = pd.DataFrame({
        'True_Values': y_test.iloc[:sample_size],
        'Predictions': predictions.iloc[:sample_size],
        'Feature_Sample': X_test.iloc[:sample_size] if len(X_test) >= sample_size else X_test,
    })
    
    plot_config = {
        # Plot 1: Série temporal dos valores verdadeiros
        "PlotSeries": {
            "series": y_test.iloc[:sample_size],
            "title": "True Values Distribution (Sample)",
            "xlabel": "Sample Index",
            "ylabel": "Class (0=Normal, 1=Abnormal)",
        },
        
        # Plot 2: Comparação valores verdadeiros vs predições
        "PlotMultipleSeries": {
            "series_list": [
                y_test.iloc[:sample_size],
                predictions.iloc[:sample_size]
            ],
            "title": "True Values vs Predictions (Sample)",
            "xlabel": "Sample Index",
            "ylabel": "Class",
            "labels": ["True Values", "Predictions"],
        },
        
        # Plot 3: Mapa de correlação
        "PlotCorrelationHeatmap": {
            "df_of_series": df_for_correlation,
            "title": "Feature Correlation Heatmap",
        },
    }
    
    # ========================================================================
    # GERAR RELATÓRIO HTML CUSTOMIZADO COM PLOTS
    # ========================================================================
    
    print("📄 Gerando relatório HTML customizado com visualizações...")
    
    # Criar subdiretório para relatórios customizados
    custom_reports_dir = experiment_dir / "custom_reports"
    
    html_report_gen = ReportGeneration(
        model=results["model"],
        X_train=pd.Series([]),
        y_train=pd.Series([]),
        X_test=X_test,
        y_test=y_test,
        predictions=predictions,
        calculated_metrics=results["metrics"],
        plot_config=plot_config,
        title=f"MLP Custom Report with Plots - {timestamp}",
        author="3W Toolkit - Custom Visualizations",
        reports_dir=custom_reports_dir,
        export_report_after_generate=True,
    )
    
    html_doc = html_report_gen.generate_summary_report(format="html")
    print(f"   ✅ Relatório HTML customizado: {custom_reports_dir}/html/")
    
    # ========================================================================
    # GERAR RELATÓRIO LATEX CUSTOMIZADO COM PLOTS
    # ========================================================================
    
    print("📄 Gerando relatório LaTeX customizado com visualizações...")
    latex_report_gen = ReportGeneration(
        model=results["model"],
        X_train=pd.Series([]),
        y_train=pd.Series([]),
        X_test=X_test,
        y_test=y_test,
        predictions=predictions,
        calculated_metrics=results["metrics"],
        plot_config=plot_config,
        title=f"MLP Custom Report - {timestamp}",
        author="3W Toolkit - Custom Visualizations",
        reports_dir=custom_reports_dir,
        export_report_after_generate=True,
    )
    
    latex_doc = latex_report_gen.generate_summary_report(format="latex")
    print(f"   ✅ Relatório LaTeX customizado: {custom_reports_dir}/latex/")
    
    print("\n✅ Relatórios customizados gerados com sucesso!")
    
except Exception as e:
    print(f"   ⚠️  Erro ao gerar relatórios customizados: {e}")
    import traceback
    traceback.print_exc()
    print("\n   ℹ️  O relatório HTML padrão foi gerado automaticamente pelo pipeline")
    print(f"   📁 Verifique: {experiment_dir}/report-*/html/")

# ============================================================================
# RESUMO FINAL
# ============================================================================

print("\n" + "=" * 80)
print("📊 RESULTADOS FINAIS")
print("=" * 80)

if results and "metrics" in results:
    print("\n🎯 Métricas de Performance:")
    for metric_name, metric_value in results["metrics"].items():
        print(f"   - {metric_name.replace('_', ' ').title()}: {metric_value:.4f}")
else:
    print("\n⚠️  Métricas não disponíveis nos resultados")

print("\n📁 Arquivos Gerados:")
print(f"   - Diretório Principal: {experiment_dir}")
print(f"\n   📊 Relatório Padrão (gerado automaticamente):")
print(f"      - HTML: {experiment_dir}/report-*/html/report-*.html")
print(f"      - CSV: {experiment_dir}/predictions.csv")
print(f"      - CSV: {experiment_dir}/metrics_summary.csv")

# Verificar se os relatórios customizados foram gerados
custom_reports_dir = experiment_dir / "custom_reports"
if custom_reports_dir.exists():
    print(f"\n   🎨 Relatórios Customizados (com visualizações):")
    
    html_custom = custom_reports_dir / "report-*" / "html"
    latex_custom = custom_reports_dir / "report-*" / "latex"
    
    print(f"      - HTML Customizado: {custom_reports_dir}/report-*/html/report-*.html")
    print(f"      - LaTeX Customizado: {custom_reports_dir}/report-*/latex/*.tex")
    
    # Verificar plots
    html_plots_dir = list(custom_reports_dir.glob("report-*/html/plots"))
    latex_plots_dir = list(custom_reports_dir.glob("report-*/latex/plots"))
    
    if html_plots_dir and html_plots_dir[0].exists():
        num_plots = len(list(html_plots_dir[0].glob("*.png")))
        print(f"      - HTML Plots: {num_plots} gráficos gerados")
    
    if latex_plots_dir and latex_plots_dir[0].exists():
        num_plots = len(list(latex_plots_dir[0].glob("*.png")))
        print(f"      - LaTeX Plots: {num_plots} gráficos gerados")

print("\n" + "=" * 80)
print("🎉 EXPERIMENTO CONCLUÍDO COM SUCESSO!")
print("=" * 80)
print(f"\n💡 Para visualizar os relatórios:")
print(f"\n   📊 Relatório Padrão:")
print(f"      HTML: Abra {experiment_dir}/report-*/html/report-*.html")
print(f"\n   🎨 Relatórios Customizados (com plots):")
print(f"      HTML: Abra {experiment_dir}/custom_reports/report-*/html/report-*.html")
print(f"      LaTeX: Compile {experiment_dir}/custom_reports/report-*/latex/*.tex")
print(f"\n   📈 Visualizações:")
print(f"      - PlotSeries: Distribuição de valores verdadeiros")
print(f"      - PlotMultipleSeries: Comparação true vs predicted")
print(f"      - PlotCorrelationHeatmap: Correlação entre features")
print("=" * 80)
