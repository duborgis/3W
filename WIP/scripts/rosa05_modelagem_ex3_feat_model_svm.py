"""
Experimento 3: Feature Engineering com Janelamento Temporal

Este experimento adiciona features temporais (média móvel, desvio padrão, 
derivadas, etc.) ao pipeline de classificação para capturar padrões temporais
que podem melhorar a detecção de anomalias.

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
from sklearn.svm import SVC
from ThreeWToolkit.dataset import ParquetDataset
from rosa05_modelagem_ex2_config import config
from rosa05_modelagem_ex2_function import full_pipeline_feat

# %%
""" 
CONFIGURANDO O TREINAMENTO 
"""
# SVM pode ser muito lento com kernel RBF em datasets grandes
# Use kernel='linear' para datasets grandes (mais rápido)
# Use kernel='rbf' para datasets menores (melhor performance)
clf = SVC(
    C=1.0,                    # Regularization parameter
    kernel='linear',          # 'linear' é MUITO mais rápido que 'rbf'
    class_weight='balanced',  # Handle imbalanced classes
    max_iter=1000,            # Limite de iterações para evitar travamento
    verbose=True,             # Mostra progresso do treinamento
    random_state=0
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
print("EXPERIMENTO 3: SVM com Feature Engineering (Janelamento Temporal)")
print("="*70)
print(f"Tamanho da janela: {WINDOW_SIZE} observações")
print(f"Features geradas por variável: mean, std, diff, max, min")
print("(Isso pode demorar alguns minutos dependendo do tamanho do dataset)")
print()

start_time = time.time()

results = full_pipeline_feat(
    dataset=dataset,
    config=config,
    clf=clf,
    model_name='svm_feat',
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

# Escolher variável para plotar
variable_to_plot = 'T-TPT'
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
