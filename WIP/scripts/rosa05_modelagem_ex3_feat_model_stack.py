"""
Experimento 3: Stacking Ensemble com Feature Engineering (Janelamento Temporal)

Este experimento combina múltiplos modelos através de Stacking e adiciona 
features temporais (média móvel, desvio padrão, derivadas, etc.) para capturar 
padrões temporais que podem melhorar a detecção de anomalias.

ARQUITETURA DO PIPELINE:
1. Carregar dataset
2. Categorizar classes
3. Normalizar
4. Verificar qualidade
5. Tratar NAs
5.5. Feature Engineering (JANELAMENTO) ← NOVO PASSO
6. Train/Test Split
7. Treinar modelo (Stacking com múltiplos base estimators)
8. Avaliar

STACKING:
- Modelos base (nível 0): Random Forest, Decision Tree, KNN, Gradient Boosting
- Meta-classificador (nível 1): Logistic Regression
- Cross-validation: 5 folds

IMPORTANTE: O janelamento é feito APÓS tratamento de NAs e ANTES do split
para evitar data leakage e garantir sequência temporal correta.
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
from rosa05_modelagem_ex2_function import full_pipeline_feat

# %%
"""
CONFIGURANDO MODELO STACKING

Stacking é uma técnica de ensemble que combina múltiplos modelos de classificação
através de um meta-classificador. Os modelos base fazem predições que são usadas
como features para o meta-classificador fazer a predição final.

Com feature engineering, cada modelo base terá acesso a features temporais
adicionais, potencialmente melhorando a performance do ensemble.
"""
# Definir modelos base (estimadores de nível 0)
base_estimators = [
    ('rf', RandomForestClassifier(
        n_estimators=100, 
        random_state=0, 
        n_jobs=2,
        class_weight='balanced'
    )),
    ('dt', DecisionTreeClassifier(
        random_state=0,
        class_weight='balanced'
    )),
    ('knn', KNeighborsClassifier(
        n_neighbors=5
    )),
    ('gb', GradientBoostingClassifier(
        n_estimators=100, 
        random_state=0
    ))
]

# Definir meta-classificador (estimador de nível 1)
meta_classifier = LogisticRegression(
    random_state=0, 
    max_iter=1000,
    class_weight='balanced'
)

# Criar o modelo stacking
clf = StackingClassifier(
    estimators=base_estimators,
    final_estimator=meta_classifier,
    cv=5,  # Cross-validation para gerar predições dos modelos base
    n_jobs=2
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
print("EXPERIMENTO 3: Stacking Ensemble com Feature Engineering")
print("="*70)
print(f"Tamanho da janela: {WINDOW_SIZE} observações")
print(f"Features geradas por variável: mean, std, diff, max, min")
print(f"\nModelos base:")
for name, estimator in base_estimators:
    print(f"  - {name}: {estimator.__class__.__name__}")
print(f"\nMeta-classificador: {meta_classifier.__class__.__name__}")
print(f"Cross-validation: 5 folds")
print("\n(Stacking pode demorar mais tempo devido ao treinamento de múltiplos modelos)")
print()

start_time = time.time()

results = full_pipeline_feat(
    dataset=dataset,
    config=config,
    clf=clf,
    model_name='stack_feat',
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
"""
ANÁLISE DOS MODELOS BASE (ESPECÍFICO PARA STACKING)
"""
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score

print("\n" + "="*70)
print("ANÁLISE DOS MODELOS BASE DO STACKING")
print("="*70)

# Obter predições de cada modelo base
X_test = results['X_test']
y_test = results['y_test']

base_predictions = {}
base_accuracies = {}

for name, estimator in clf.named_estimators_.items():
    y_pred_base = estimator.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred_base)
    base_predictions[name] = y_pred_base
    base_accuracies[name] = accuracy
    print(f"{name.upper()}: Acurácia = {accuracy:.4f}")

# Acurácia do ensemble completo
print(f"\nSTACKING ENSEMBLE: Acurácia = {results['score']:.4f}")
print(f"Melhoria sobre melhor modelo base: {results['score'] - max(base_accuracies.values()):.4f}")

# Plotar comparação de acurácias
plt.figure(figsize=(10, 6))
models = list(base_accuracies.keys()) + ['Stacking']
accuracies = list(base_accuracies.values()) + [results['score']]

colors = ['steelblue'] * len(base_accuracies) + ['darkgreen']
bars = plt.bar(range(len(models)), accuracies, color=colors, alpha=0.7)

# Destacar o melhor
best_idx = accuracies.index(max(accuracies))
bars[best_idx].set_color('gold')
bars[best_idx].set_edgecolor('black')
bars[best_idx].set_linewidth(2)

plt.xticks(range(len(models)), [m.upper() for m in models], rotation=45, ha='right')
plt.ylabel('Acurácia', fontsize=12)
plt.title('Comparação de Acurácia: Modelos Base vs Stacking Ensemble\n(com Feature Engineering)', 
          fontsize=14, fontweight='bold')
plt.ylim(0, 1.05)
plt.grid(True, alpha=0.3, axis='y')

# Adicionar valores nas barras
for i, (bar, acc) in enumerate(zip(bars, accuracies)):
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
            f'{acc:.4f}',
            ha='center', va='bottom', fontsize=10, fontweight='bold')

plt.tight_layout()

target_classes = '_'.join(map(str, config.target_class))
filename = f'stacking_comparison_feat_class_{target_classes}.png'
plt.savefig(filename, dpi=300, bbox_inches='tight')
print(f"\nGráfico de comparação salvo: {filename}")
plt.show()

# %%
"""
MATRIZ DE CONCORDÂNCIA ENTRE MODELOS BASE
"""
import numpy as np
import seaborn as sns

print("\n" + "="*70)
print("MATRIZ DE CONCORDÂNCIA ENTRE MODELOS BASE")
print("="*70)

# Calcular concordância entre modelos (quantas vezes concordam nas predições)
model_names = list(base_predictions.keys())
n_models = len(model_names)
agreement_matrix = np.zeros((n_models, n_models))

for i, model1 in enumerate(model_names):
    for j, model2 in enumerate(model_names):
        if i == j:
            agreement_matrix[i, j] = 1.0
        else:
            agreement = (base_predictions[model1] == base_predictions[model2]).mean()
            agreement_matrix[i, j] = agreement

# Plotar matriz de concordância
plt.figure(figsize=(8, 6))
sns.heatmap(agreement_matrix, 
            annot=True, 
            fmt='.3f', 
            cmap='YlOrRd', 
            xticklabels=[m.upper() for m in model_names],
            yticklabels=[m.upper() for m in model_names],
            cbar_kws={'label': 'Taxa de Concordância'},
            vmin=0, vmax=1)
plt.title('Matriz de Concordância entre Modelos Base\n(1.0 = concordam 100% das vezes)', 
          fontsize=14, fontweight='bold')
plt.tight_layout()

filename = f'agreement_matrix_stack_feat_class_{target_classes}.png'
plt.savefig(filename, dpi=300, bbox_inches='tight')
print(f"Matriz de concordância salva: {filename}")
plt.show()

print("\nInterpretação:")
print("- Valores altos (próximos de 1): Modelos fazem predições similares")
print("- Valores baixos: Modelos capturam padrões diferentes (bom para ensemble)")

# %%
