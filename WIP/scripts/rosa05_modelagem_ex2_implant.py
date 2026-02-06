"""
Script de exemplo para usar a classe ModelVisualizer.
Demonstra como visualizar o comportamento do modelo ao longo da série temporal.

A classe ModelVisualizer agora está integrada no rosa05_modelagem_ex2_function.py
e é automaticamente criada pelo full_pipeline().

Para usar em qualquer modelo:
1. Execute o pipeline: results = full_pipeline(...)
2. Acesse o visualizador: visualizer = results['visualizer']
3. Use os métodos de visualização
"""

# %%
"""
EXEMPLO DE USO COM RANDOM FOREST
"""
from sklearn.ensemble import RandomForestClassifier
from ThreeWToolkit.dataset import ParquetDataset
from rosa05_modelagem_ex2_config import config
from rosa05_modelagem_ex2_function import full_pipeline

# Configurar modelo
clf = RandomForestClassifier(n_estimators=500, n_jobs=2, random_state=0)

# Executar pipeline
dataset = ParquetDataset(config)
results = full_pipeline(
    dataset=dataset,
    config=config,
    clf=clf,
    model_name='rf',
    train_test_split_ratio=0.7
)

# %%
"""
ACESSAR O VISUALIZADOR
"""
visualizer = results['visualizer']

# Ver variáveis disponíveis
print("\nVariáveis disponíveis para plotagem:")
available_vars = visualizer.get_available_variables()
print(available_vars)

# %%
"""
ESCOLHER VARIÁVEL E PLOTAR
"""
# Escolher variável (ajuste conforme necessário)
variable_to_plot = 'T-TPT'

# Se a variável não existir, usar a primeira disponível
if variable_to_plot not in available_vars:
    variable_to_plot = available_vars[0]
    print(f"\nVariável 'T-TPT' não encontrada. Usando: {variable_to_plot}")

# Plotar uma janela temporal
fig = visualizer.plot_temporal_comparison(
    variable=variable_to_plot,
    start_idx=0,
    window_size=1000,
    save=True
)

# %%
"""
PLOTAR MÚLTIPLAS JANELAS
"""
# Gera 4 gráficos cobrindo diferentes períodos da série
visualizer.plot_multiple_windows(
    variable=variable_to_plot,
    n_windows=4,
    window_size=1000
)

# %%
"""
ANÁLISE DE ERROS POR REGIÃO TEMPORAL
"""
# Divide a série em 10 regiões e calcula acurácia em cada uma
regions, accuracies = visualizer.analyze_errors_by_region(n_regions=10, save=True)

# %%
"""
CORRELAÇÃO ENTRE VARIÁVEL E ERROS
"""
# Analisa se valores específicos da variável estão associados a erros
visualizer.analyze_variable_error_correlation(variable=variable_to_plot, save=True)

# %%
"""
RESUMO DA ANÁLISE
"""
visualizer.summary()

# %%
"""
EXEMPLO: COMPARAR MÚLTIPLAS VARIÁVEIS
"""
# Plotar as 3 primeiras variáveis disponíveis
for var in available_vars[:3]:
    print(f"\nAnalisando variável: {var}")
    visualizer.plot_temporal_comparison(var, start_idx=0, window_size=1000, save=True)
    visualizer.analyze_variable_error_correlation(var, save=True)

# %%
"""
EXEMPLO: ANÁLISE DETALHADA DE UMA REGIÃO ESPECÍFICA
"""
# Focar em uma região específica onde o modelo pode ter mais erros
# Por exemplo, índices 2000 a 3000
fig = visualizer.plot_temporal_comparison(
    variable=variable_to_plot,
    start_idx=2000,
    window_size=1000,
    save=True
)

# %%
"""
DICAS DE USO:

1. A classe ModelVisualizer é criada automaticamente pelo full_pipeline()
2. Todos os métodos salvam gráficos automaticamente (save=True por padrão)
3. Os arquivos são nomeados com o nome do modelo e classes alvo
4. Use get_available_variables() para ver quais variáveis você pode plotar
5. Ajuste window_size para ver mais ou menos detalhes temporais
6. Use n_regions para controlar a granularidade da análise regional

MÉTODOS DISPONÍVEIS:
- plot_temporal_comparison(): Plota série temporal com classes real e predita
- plot_multiple_windows(): Plota várias janelas ao longo da série
- analyze_errors_by_region(): Analisa distribuição de erros por região
- analyze_variable_error_correlation(): Correlação entre variável e erros
- get_available_variables(): Lista variáveis disponíveis
- summary(): Imprime resumo da análise
"""

# %%
