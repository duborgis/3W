"""
o segundo experimento vai consistir em um arquivo unificado por 
problema em que todos os poços que apresentam o mesmo problema 
serão unificados em um único arquivo que será submetido ao treinamento 
e teste do classificador.
"""

# %%
""" 
IMPORTANDO BIBLIOTECAS
"""
from sklearn.svm import SVC
from ThreeWToolkit.dataset import ParquetDataset
from rosa05_modelagem_ex2_config import config
from rosa05_modelagem_ex2_function import full_pipeline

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


# %%
""" 
EXECUTANDO PIPELINE COMPLETO
"""
import time
dataset = ParquetDataset(config)

print("Iniciando treinamento do SVM...")
print("(Isso pode demorar alguns minutos dependendo do tamanho do dataset)")
start_time = time.time()

results = full_pipeline(
    dataset=dataset,
    config=config,
    clf=clf,
    model_name='svm',
    train_test_split_ratio=0.7
)

elapsed_time = time.time() - start_time
print(f"\nTreinamento concluído em {elapsed_time:.2f} segundos")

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
