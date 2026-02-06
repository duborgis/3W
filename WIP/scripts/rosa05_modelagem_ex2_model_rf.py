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
from sklearn.ensemble import RandomForestClassifier
from ThreeWToolkit.dataset import ParquetDataset
from rosa05_modelagem_ex2_config import config
from rosa05_modelagem_ex2_function import full_pipeline

# %%
""" 
CONFIGURANDO O TREINAMENTO 
"""
train_test_split_ratio = 0.7
clf = RandomForestClassifier(
    n_estimators=500,
    n_jobs=2,
    random_state=0
)

# %%
""" 
EXECUTANDO PIPELINE COMPLETO
"""
dataset = ParquetDataset(config)
results = full_pipeline(
    dataset=dataset,
    config=config,
    clf=clf,
    model_name='rf',
    train_test_split_ratio=train_test_split_ratio
)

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
