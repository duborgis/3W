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
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, StackingClassifier
from sklearn.neighbors import KNeighborsClassifier
from ThreeWToolkit.dataset import ParquetDataset
from rosa05_modelagem_ex2_config import config
from rosa05_modelagem_ex2_function import full_pipeline

# %%
"""
CONFIGURANDO MODELO STACKING

Stacking é uma técnica de ensemble que combina múltiplos modelos de classificação
através de um meta-classificador. Os modelos base fazem predições que são usadas
como features para o meta-classificador fazer a predição final.
"""
# Definir modelos base (estimadores de nível 0)
base_estimators = [
    ('rf', RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=2)),
    ('dt', DecisionTreeClassifier(random_state=0)),
    ('knn', KNeighborsClassifier(n_neighbors=5)),
    ('gb', GradientBoostingClassifier(n_estimators=100, random_state=0))
]

# Definir meta-classificador (estimador de nível 1)
meta_classifier = LogisticRegression(random_state=0, max_iter=1000)

# Criar o modelo stacking
clf = StackingClassifier(
    estimators=base_estimators,
    final_estimator=meta_classifier,
    cv=5,  # Cross-validation para gerar predições dos modelos base
    n_jobs=2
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
    model_name='stack',
    train_test_split_ratio=0.7
)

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
