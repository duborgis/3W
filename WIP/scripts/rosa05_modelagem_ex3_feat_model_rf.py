"""
Experimento 3: Random Forest com Feature Engineering (Janelamento Temporal)

Este experimento adiciona features temporais (média móvel, desvio padrão, 
derivadas, etc.) ao pipeline de classificação Random Forest para capturar 
padrões temporais que podem melhorar a detecção de anomalias.

ARQUITETURA DO PIPELINE:
1. Carregar dataset
2. Categorizar classes
3. Normalizar
4. Verificar qualidade
5. Tratar NAs
5.5. Feature Engineering (JANELAMENTO) ← NOVO PASSO
6. Train/Test Split
7. Treinar modelo
8. Avaliar

IMPORTANTE: O janelamento é feito APÓS tratamento de NAs e ANTES do split
para evitar data leakage e garantir sequência temporal correta.
"""

# %%
""" 
IMPORTANDO BIBLIOTECAS
"""
from sklearn.ensemble import RandomForestClassifier
from ThreeWToolkit.dataset import ParquetDataset
from rosa05_modelagem_ex2_config import config
from rosa05_modelagem_ex2_function import full_pipeline_feat

# %%
""" 
CONFIGURANDO O TREINAMENTO 
"""
# Random Forest é robusto e funciona bem com muitas features
clf = RandomForestClassifier(
    n_estimators=500,         # Número de árvores
    n_jobs=2,                 # Paralelização
    random_state=0,
    max_depth=None,           # Sem limite de profundidade
    min_samples_split=2,      # Mínimo de amostras para split
    min_samples_leaf=1,       # Mínimo de amostras por folha
    class_weight='balanced'   # Balancear classes
)

# Configuração de janelamento
WINDOW_SIZE = 60  # Janela de 60 observações (segundos)

# %%
""" 
EXECUTANDO PIPELINE COMPLETO COM FEATURE ENGINEERING
"""
import time
dataset = ParquetDataset(config)

print("="*70)
print("EXPERIMENTO 3: Random Forest com Feature Engineering (Janelamento)")
print("="*70)
print(f"Tamanho da janela: {WINDOW_SIZE} observações")
print(f"Features geradas por variável: mean, std, diff, max, min")
print(f"Número de árvores: {clf.n_estimators}")
print()

start_time = time.time()

results = full_pipeline_feat(
    dataset=dataset,
    config=config,
    clf=clf,
    model_name='rf_feat',
    train_test_split_ratio=0.7,
    window_size=WINDOW_SIZE
)

elapsed_time = time.time() - start_time
print(f"\nTreinamento concluído em {elapsed_time:.2f} segundos ({elapsed_time/60:.1f} minutos)")

# %%
"""
VISUALIZAÇÃO TEMPORAL
"""
visualizer = results['visualizer']

# Ver variáveis disponíveis
print("\nVariáveis disponíveis:")
print(visualizer.get_available_variables())

# Escolher variável para plotar (ajuste conforme necessário)
variable_to_plot = 'T-TPT'  # ou qualquer outra variável disponível
if variable_to_plot not in visualizer.get_available_variables():
    variable_to_plot = visualizer.get_available_variables()[0]
    print(f"\nUsando variável: {variable_to_plot}")

# Plotar janela temporal
visualizer.plot_temporal_comparison(variable_to_plot, start_idx=0, window_size=1000)

# %%
"""
ANÁLISE COMPLETA
"""
# Plotar múltiplas janelas
visualizer.plot_multiple_windows(variable_to_plot, n_windows=4, window_size=1000)

# Análise de erros por região
visualizer.analyze_errors_by_region(n_regions=10)

# Correlação variável-erro
visualizer.analyze_variable_error_correlation(variable_to_plot)

# Resumo
visualizer.summary()

# %%
"""
ANÁLISE DE IMPORTÂNCIA DAS FEATURES (ESPECÍFICO PARA RANDOM FOREST)
"""
import pandas as pd
import matplotlib.pyplot as plt

# Obter importância das features
feature_importance = pd.DataFrame({
    'feature': results['X_test'].columns,
    'importance': results['clf'].feature_importances_
}).sort_values('importance', ascending=False)

print("\n" + "="*70)
print("TOP 20 FEATURES MAIS IMPORTANTES")
print("="*70)
print(feature_importance.head(20).to_string(index=False))

# Plotar top 20 features
plt.figure(figsize=(12, 8))
top_20 = feature_importance.head(20)
plt.barh(range(len(top_20)), top_20['importance'], color='steelblue', alpha=0.7)
plt.yticks(range(len(top_20)), top_20['feature'])
plt.xlabel('Importância', fontsize=12)
plt.ylabel('Feature', fontsize=12)
plt.title('Top 20 Features Mais Importantes - Random Forest com Feature Engineering', 
          fontsize=14, fontweight='bold')
plt.gca().invert_yaxis()
plt.grid(True, alpha=0.3, axis='x')
plt.tight_layout()

target_classes = '_'.join(map(str, config.target_class))
filename = f'feature_importance_rf_feat_class_{target_classes}.png'
plt.savefig(filename, dpi=300, bbox_inches='tight')
print(f"\nGráfico de importância salvo: {filename}")
plt.show()

# %%
