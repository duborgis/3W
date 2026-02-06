"""
Funções compartilhadas para os experimentos de modelagem.
Consolida todas as funções repetidas nos arquivos rosa05_modelagem_ex2_model_*.py
"""

import pandas as pd
import numpy as np
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Patch


def load_dataset(dataset):
    """
    Carrega o dataset e concatena signal e label em DataFrames.
    
    Args:
        dataset: ParquetDataset configurado
        
    Returns:
        list: Lista de DataFrames com signal e class concatenados
    """
    lista_datasets = []
    for i in tqdm(range(len(dataset)), desc="Carregando dataset"):
        df = pd.concat([dataset[i]['signal'], dataset[i]['label']['class']], axis=1)
        lista_datasets.append(df)
    return lista_datasets


def categorize_class(column_class):
    """
    Categoriza a classe em 'Normal' ou 'Abnormal'.
    
    Args:
        column_class: Valor da classe (0 ou outro número)
        
    Returns:
        str: 'Normal' se classe for 0 ou NaN, 'Abnormal' caso contrário
    """
    if column_class == 0 or pd.isna(column_class):
        return 'Normal'
    else:
        return 'Abnormal'


def categorize_datasets(lista_datasets):
    """
    Aplica categorização de classes a todos os DataFrames da lista.
    
    Args:
        lista_datasets: Lista de DataFrames
        
    Returns:
        None (modifica in-place)
    """
    for df in tqdm(lista_datasets, desc="Categorizando classes"):
        df['class'] = df['class'].apply(categorize_class)


def normalize_by_normal_mean(df):
    """
    Normaliza colunas numéricas pela média dos valores 'Normal'.
    
    Args:
        df: DataFrame com coluna 'class'
        
    Returns:
        DataFrame: DataFrame normalizado
    """
    numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
    
    for col in numeric_cols:
        normal_mean = df[df['class'] == 'Normal'][col].mean()
        if normal_mean != 0:
            df[col] = df[col] / normal_mean
    
    return df


def normalize_datasets(lista_datasets):
    """
    Aplica normalização a todos os DataFrames da lista.
    
    Args:
        lista_datasets: Lista de DataFrames
        
    Returns:
        None (modifica in-place)
    """
    for df in tqdm(lista_datasets, desc="Normalizando datasets"):
        normalize_by_normal_mean(df)


def check_quality_issues(df):
    """
    Verifica problemas de qualidade no dataset (NAs e variáveis congeladas).
    
    Args:
        df: DataFrame a ser verificado
        
    Returns:
        str: 'NA' se houver valores ausentes, 'congelada' se houver variáveis sem variação, 'bom' caso contrário
    """
    numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
    
    for col in numeric_cols:
        if df[col].isna().any():
            return 'NA'
    
    for col in numeric_cols:
        if df[col].nunique() == 1:
            return 'congelada'
    
    return 'bom'


def separate_datasets_by_quality(lista_datasets):
    """
    Separa datasets em 3 categorias: bons, com NA e com variáveis congeladas.
    
    Args:
        lista_datasets: Lista de DataFrames
        
    Returns:
        tuple: (datasets_bons, datasets_com_NA, datasets_com_congeladas)
    """
    datasets_bons = []
    datasets_com_NA = []
    datasets_com_congeladas = []
    
    for df in tqdm(lista_datasets, desc="Verificando qualidade"):
        status = check_quality_issues(df)
        if status == 'bom':
            datasets_bons.append(df)
        elif status == 'NA':
            datasets_com_NA.append(df)
        else:  # congelada
            datasets_com_congeladas.append(df)
    
    print(f"Datasets bons = {len(datasets_bons)}")
    print(f"Datasets com NA = {len(datasets_com_NA)}")
    print(f"Datasets com congeladas = {len(datasets_com_congeladas)}")
    
    return datasets_bons, datasets_com_NA, datasets_com_congeladas


def remove_rows_with_na(df):
    """
    Remove linhas com valores ausentes.
    
    Args:
        df: DataFrame
        
    Returns:
        DataFrame: DataFrame sem linhas com NA
    """
    return df.dropna()


def treat_datasets_with_na(datasets_com_NA):
    """
    Trata datasets com NA removendo linhas com valores ausentes.
    
    Args:
        datasets_com_NA: Lista de DataFrames com valores ausentes
        
    Returns:
        list: Lista de DataFrames tratados
    """
    datasets_NA_tratados = []
    for df in tqdm(datasets_com_NA, desc="Tratando NAs"):
        df_limpo = remove_rows_with_na(df)
        if len(df_limpo) > 0:
            datasets_NA_tratados.append(df_limpo)
    return datasets_NA_tratados


def prepare_train_test_split(datasets_bons, train_test_split_ratio=0.7, random_state=0):
    """
    Prepara dados para treinamento e teste.
    
    Args:
        datasets_bons: Lista de DataFrames bons
        train_test_split_ratio: Proporção de dados para treino (default: 0.7)
        random_state: Seed para reprodutibilidade (default: 0)
        
    Returns:
        tuple: (X_train, X_test, y_train, y_test)
    """
    X = pd.concat(datasets_bons, ignore_index=True).drop('class', axis=1)
    y = pd.concat(datasets_bons, ignore_index=True)['class']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, train_size=train_test_split_ratio, random_state=random_state
    )
    
    print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")
    print(f"y_train: {y_train.shape}, y_test: {y_test.shape}")
    
    return X_train, X_test, y_train, y_test


def evaluate_model(y_test, y_pred):
    """
    Avalia o modelo com métricas completas.
    
    Args:
        y_test: Labels verdadeiros
        y_pred: Labels preditos
        
    Returns:
        dict: Dicionário com todas as métricas
    """
    # Matriz de confusão
    confusion_matrix_df = pd.crosstab(
        y_test, 
        y_pred, 
        colnames=['Predição'], 
        rownames=['Atual']
    )
    print("Matriz de Confusão:")
    print(confusion_matrix_df)
    print()
    
    # F1-Score
    f1 = f1_score(y_test, y_pred, average='weighted')
    print(f"F1-Score (weighted): {f1:.4f}")
    print()
    
    # Relatório de classificação completo
    print("Relatório de Classificação:")
    print(classification_report(y_test, y_pred))
    
    # Calcular métricas manualmente
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    specificity = tn / (tn + fp)
    sensitivity = tp / (fn + tp)
    
    print(f"Specificity: {specificity:.4f}")
    print(f"Sensitivity: {sensitivity:.4f}")
    
    return {
        'confusion_matrix': confusion_matrix_df,
        'f1_score': f1,
        'specificity': specificity,
        'sensitivity': sensitivity
    }


def save_confusion_matrix(confusion_matrix_df, model_name, config, output_dir='.'):
    """
    Salva a matriz de confusão como imagem.
    
    Args:
        confusion_matrix_df: DataFrame com a matriz de confusão
        model_name: Nome do modelo (ex: 'rf', 'svm', 'stack')
        config: Configuração com target_class
        output_dir: Diretório de saída (default: '.')
        
    Returns:
        str: Caminho do arquivo salvo
    """
    target_classes = '_'.join(map(str, config.target_class))
    filename = f"{output_dir}/confusion_matrix_{model_name}_class_{target_classes}.png"
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(confusion_matrix_df, annot=True, fmt='d', cmap='Blues', cbar=True)
    plt.title(f'Matriz de Confusão - {model_name.upper()}')
    plt.ylabel('Atual')
    plt.xlabel('Predição')
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Matriz de confusão salva em: {filename}")
    return filename


def apply_feature_engineering(lista_datasets, window_size=60):
    """
    Aplica janelamento e geração de features temporais em cada evento.
    
    IMPORTANTE: Esta função deve ser chamada APÓS o tratamento de NAs (Step 5)
    e ANTES do train_test_split (Step 6), pois:
    - Funções de janela (rolling) quebram com NaNs
    - Precisa da sequência temporal intacta (antes de concatenar/misturar)
    
    Args:
        lista_datasets: Lista de DataFrames limpos (sem NAs)
        window_size: Tamanho da janela para features temporais (default: 60)
        
    Returns:
        list: Lista de DataFrames enriquecidos com features temporais
    """
    datasets_enrichidos = []
    
    for df in tqdm(lista_datasets, desc="Gerando features temporais"):
        df_feat = df.copy()
        
        # Identificar colunas numéricas (exceto 'class')
        numeric_cols = df_feat.select_dtypes(include=['float64', 'int64']).columns
        cols_to_engineer = [col for col in numeric_cols if col != 'class']
        
        for col in cols_to_engineer:
            # 1. Média Móvel (Tendência suave)
            df_feat[f'{col}_mean_{window_size}'] = df_feat[col].rolling(
                window=window_size, min_periods=1
            ).mean()
            
            # 2. Desvio Padrão Móvel (Detecta instabilidade/Slugging) - CRUCIAL
            df_feat[f'{col}_std_{window_size}'] = df_feat[col].rolling(
                window=window_size, min_periods=1
            ).std()
            
            # 3. Derivada/Delta (Velocidade da mudança)
            # Diferença entre agora e X segundos atrás
            df_feat[f'{col}_diff_{window_size}'] = df_feat[col].diff(periods=window_size)
            
            # 4. Máximo e Mínimo na janela (Detecta picos e vales)
            df_feat[f'{col}_max_{window_size}'] = df_feat[col].rolling(
                window=window_size, min_periods=1
            ).max()
            
            df_feat[f'{col}_min_{window_size}'] = df_feat[col].rolling(
                window=window_size, min_periods=1
            ).min()
        
        # IMPORTANTE: O janelamento cria NaNs nas primeiras linhas (onde não tem histórico suficiente)
        # Remover essas linhas para não quebrar o modelo
        df_feat.dropna(inplace=True)
        
        # Só adicionar se ainda tiver dados após dropna
        if len(df_feat) > 0:
            datasets_enrichidos.append(df_feat)
    
    print(f"Features temporais geradas com janela de {window_size} observações")
    print(f"Datasets válidos após feature engineering: {len(datasets_enrichidos)}")
    
    return datasets_enrichidos


def full_pipeline(dataset, config, clf, model_name, train_test_split_ratio=0.7):
    """
    Pipeline completo de treinamento e avaliação.
    
    Args:
        dataset: ParquetDataset configurado
        config: Configuração do experimento
        clf: Classificador sklearn
        model_name: Nome do modelo para salvar arquivos
        train_test_split_ratio: Proporção de dados para treino (default: 0.7)
        
    Returns:
        dict: Dicionário com clf treinado, métricas e visualizador
    """
    # 1. Carregar dataset
    lista_datasets = load_dataset(dataset)
    
    # 2. Categorizar classes
    categorize_datasets(lista_datasets)
    
    # 3. Normalizar
    normalize_datasets(lista_datasets)
    
    # 4. Verificar qualidade
    datasets_bons, datasets_com_NA, datasets_com_congeladas = separate_datasets_by_quality(lista_datasets)
    
    # 5. Tratar NAs
    datasets_NA_tratados = treat_datasets_with_na(datasets_com_NA)
    datasets_bons.extend(datasets_NA_tratados)
    
    print(f"\nApós tratamento:")
    print(f"Datasets bons (incluindo tratados) = {len(datasets_bons)}")
    print(f"Datasets com congeladas = {len(datasets_com_congeladas)}")
    
    # 6. Preparar train/test split
    X_train, X_test, y_train, y_test = prepare_train_test_split(
        datasets_bons, 
        train_test_split_ratio=train_test_split_ratio
    )
    
    # 7. Treinar modelo
    print(f"\nTreinando {model_name}...")
    clf.fit(X_train, y_train)
    score = clf.score(X_test, y_test)
    print(f"Acurácia: {score:.4f}")
    
    # 8. Predição
    y_pred = clf.predict(X_test)
    
    # 9. Avaliar
    metrics = evaluate_model(y_test, y_pred)
    
    # 10. Salvar matriz de confusão
    save_confusion_matrix(metrics['confusion_matrix'], model_name, config)
    
    # 11. Criar visualizador
    visualizer = ModelVisualizer(X_test, y_test, y_pred, model_name, config)
    
    return {
        'clf': clf,
        'score': score,
        'metrics': metrics,
        'y_pred': y_pred,
        'y_test': y_test,
        'X_test': X_test,
        'visualizer': visualizer
    }


def full_pipeline_feat(dataset, config, clf, model_name, train_test_split_ratio=0.7, window_size=60):
    """
    Pipeline completo com Feature Engineering (janelamento temporal).
    
    ARQUITETURA CORRETA:
    - Feature engineering APÓS tratamento de NAs (Step 5.5)
    - Feature engineering ANTES do train_test_split (Step 6)
    
    Isso garante que:
    1. Não há NaNs para quebrar o rolling()
    2. A sequência temporal está intacta para gerar features corretas
    3. Não há data leakage entre treino e teste
    
    Args:
        dataset: ParquetDataset configurado
        config: Configuração do experimento
        clf: Classificador sklearn
        model_name: Nome do modelo para salvar arquivos
        train_test_split_ratio: Proporção de dados para treino (default: 0.7)
        window_size: Tamanho da janela para features temporais (default: 60)
        
    Returns:
        dict: Dicionário com clf treinado, métricas e visualizador
    """
    # 1. Carregar dataset
    lista_datasets = load_dataset(dataset)
    
    # 2. Categorizar classes
    categorize_datasets(lista_datasets)
    
    # 3. Normalizar
    normalize_datasets(lista_datasets)
    
    # 4. Verificar qualidade
    datasets_bons, datasets_com_NA, datasets_com_congeladas = separate_datasets_by_quality(lista_datasets)
    
    # 5. Tratar NAs
    datasets_NA_tratados = treat_datasets_with_na(datasets_com_NA)
    datasets_bons.extend(datasets_NA_tratados)
    
    print(f"\nApós tratamento:")
    print(f"Datasets bons (incluindo tratados) = {len(datasets_bons)}")
    print(f"Datasets com congeladas = {len(datasets_com_congeladas)}")
    
    # --- STEP 5.5: FEATURE ENGINEERING (JANELAMENTO) ---
    # POSIÇÃO CRÍTICA: Após NAs tratados, antes do split
    print(f"\n--- Feature Engineering ---")
    datasets_com_features = apply_feature_engineering(datasets_bons, window_size=window_size)
    # -------------------------------------------------------
    
    # 6. Preparar train/test split (agora com features temporais)
    X_train, X_test, y_train, y_test = prepare_train_test_split(
        datasets_com_features,  # Mudou de datasets_bons para datasets_com_features
        train_test_split_ratio=train_test_split_ratio
    )
    
    print(f"\nNúmero de features após feature engineering: {X_train.shape[1]}")
    
    # 7. Treinar modelo
    print(f"\nTreinando {model_name}...")
    clf.fit(X_train, y_train)
    score = clf.score(X_test, y_test)
    print(f"Acurácia: {score:.4f}")
    
    # 8. Predição
    y_pred = clf.predict(X_test)
    
    # 9. Avaliar
    metrics = evaluate_model(y_test, y_pred)
    
    # 10. Salvar matriz de confusão
    save_confusion_matrix(metrics['confusion_matrix'], model_name, config)
    
    # 11. Criar visualizador
    visualizer = ModelVisualizer(X_test, y_test, y_pred, model_name, config)
    
    return {
        'clf': clf,
        'score': score,
        'metrics': metrics,
        'y_pred': y_pred,
        'y_test': y_test,
        'X_test': X_test,
        'visualizer': visualizer
    }


class ModelVisualizer:
    """
    Classe para visualização temporal de predições do modelo.
    Permite análise detalhada do comportamento do modelo ao longo da série temporal.
    """
    
    def __init__(self, X_test, y_test, y_pred, model_name, config):
        """
        Inicializa o visualizador.
        
        Args:
            X_test: Features de teste
            y_test: Labels verdadeiros
            y_pred: Labels preditos
            model_name: Nome do modelo
            config: Configuração do experimento
        """
        self.model_name = model_name
        self.config = config
        
        # Criar DataFrame com dados
        self.df = X_test.copy()
        self.df['class_real'] = y_test.values
        self.df['class_pred'] = y_pred
        self.df = self.df.reset_index(drop=True)
        
        # Calcular métricas gerais
        self.errors = self.df['class_real'] != self.df['class_pred']
        self.n_errors = self.errors.sum()
        self.accuracy = 1 - (self.n_errors / len(self.df))
        
        print(f"\n{self.model_name.upper()} - Visualizador inicializado")
        print(f"Total de amostras: {len(self.df)}")
        print(f"Total de erros: {self.n_errors} ({self.n_errors/len(self.df)*100:.2f}%)")
        print(f"Acurácia: {self.accuracy:.4f}")
    
    def plot_temporal_comparison(self, variable, start_idx=0, window_size=1000, 
                                figsize=(16, 10), save=True):
        """
        Plota comparação temporal entre variável, classe real e predição.
        Estilo com áreas sombreadas.
        
        Args:
            variable: Nome da variável a plotar (ex: 'T-TPT')
            start_idx: Índice inicial da janela
            window_size: Tamanho da janela temporal
            figsize: Tamanho da figura
            save: Se True, salva o gráfico
            
        Returns:
            fig: Figura matplotlib
        """
        end_idx = min(start_idx + window_size, len(self.df))
        df_window = self.df.iloc[start_idx:end_idx].copy()
        
        # Criar figura com 2 subplots
        fig, axes = plt.subplots(2, 1, figsize=figsize, sharex=True, 
                                gridspec_kw={'height_ratios': [3, 1], 'hspace': 0.05})
        
        # Subplot 1: Variável com áreas sombreadas para classes
        axes[0].plot(df_window.index, df_window[variable], 
                    linewidth=1.5, color='#4472C4', alpha=0.9, label=variable, zorder=3)
        
        # Adicionar áreas sombreadas para classe REAL
        y_min, y_max = df_window[variable].min(), df_window[variable].max()
        y_range = y_max - y_min
        y_min_plot = y_min - 0.1 * y_range
        y_max_plot = y_max + 0.1 * y_range
        
        # Identificar segmentos contínuos de cada classe
        class_real_numeric = (df_window['class_real'] == 'Abnormal').astype(int)
        
        # Sombrear áreas de classe Abnormal (classe real)
        in_abnormal = False
        start_abnormal = None
        
        for i, (idx, is_abnormal) in enumerate(zip(df_window.index, class_real_numeric)):
            if is_abnormal and not in_abnormal:
                start_abnormal = idx
                in_abnormal = True
            elif not is_abnormal and in_abnormal:
                axes[0].axvspan(start_abnormal, idx, alpha=0.15, color='#FFA500', zorder=1)
                in_abnormal = False
        
        if in_abnormal:
            axes[0].axvspan(start_abnormal, df_window.index[-1], alpha=0.15, color='#FFA500', zorder=1)
        
        axes[0].set_ylabel(variable, fontsize=13, fontweight='bold')
        axes[0].set_ylim(y_min_plot, y_max_plot)
        axes[0].grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        axes[0].set_facecolor('#F0F0F5')
        
        # Legenda customizada
        legend_elements = [
            plt.Line2D([0], [0], color='#4472C4', linewidth=2, label=variable),
            Patch(facecolor='#90EE90', alpha=0.4, label='0 - Normal Operation'),
            Patch(facecolor='#FFA500', alpha=0.4, label='1 - Abnormal Operation')
        ]
        axes[0].legend(handles=legend_elements, loc='upper right', framealpha=0.9, 
                      title='Legend', title_fontsize=11, fontsize=10)
        
        # Subplot 2: Barra de classes (Real vs Predito)
        class_pred_numeric = (df_window['class_pred'] == 'Abnormal').astype(int)
        
        for i in range(len(df_window) - 1):
            idx_current = df_window.index[i]
            idx_next = df_window.index[i + 1]
            
            # Classe Real (parte superior)
            color_real = '#FFA500' if class_real_numeric.iloc[i] else '#90EE90'
            axes[1].fill_between([idx_current, idx_next], 0.5, 1.0, 
                                color=color_real, alpha=0.7, linewidth=0)
            
            # Classe Predita (parte inferior)
            color_pred = '#FFA500' if class_pred_numeric.iloc[i] else '#90EE90'
            axes[1].fill_between([idx_current, idx_next], 0.0, 0.5, 
                                color=color_pred, alpha=0.7, linewidth=0)
            
            # Marcar erros com linha vermelha
            if class_real_numeric.iloc[i] != class_pred_numeric.iloc[i]:
                axes[1].axvline(x=idx_current, color='red', alpha=0.6, linewidth=1.5, zorder=3)
        
        axes[1].set_ylim(0, 1)
        axes[1].set_yticks([0.25, 0.75])
        axes[1].set_yticklabels(['Predito', 'Real'], fontsize=11)
        axes[1].set_xlabel('Timestamp', fontsize=13, fontweight='bold')
        axes[1].grid(True, alpha=0.3, axis='x', linestyle='--', linewidth=0.5)
        axes[1].set_facecolor('#F0F0F5')
        axes[1].axhline(y=0.5, color='black', linewidth=1, linestyle='-', alpha=0.3)
        
        # Informações sobre erros
        errors = df_window['class_real'] != df_window['class_pred']
        n_errors = errors.sum()
        accuracy = 1 - (n_errors / len(df_window))
        
        fig.suptitle(f'{self.model_name.upper()} - Análise Temporal [{start_idx}:{end_idx}] | Erros: {n_errors} ({(n_errors/len(df_window)*100):.1f}%) | Acurácia: {accuracy:.2%}', 
                     fontsize=14, fontweight='bold', y=0.995)
        
        plt.tight_layout()
        
        if save:
            target_classes = '_'.join(map(str, self.config.target_class))
            filename = f'temporal_{self.model_name}_class_{target_classes}_window_{start_idx}_{end_idx}.png'
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            print(f"Gráfico salvo: {filename}")
        
        return fig
    
    def plot_multiple_windows(self, variable, n_windows=4, window_size=1000):
        """
        Plota múltiplas janelas temporais.
        
        Args:
            variable: Nome da variável a plotar
            n_windows: Número de janelas a plotar
            window_size: Tamanho de cada janela
        """
        total_length = len(self.df)
        step = max(1, (total_length - window_size) // (n_windows - 1)) if n_windows > 1 else 0
        
        for i in range(n_windows):
            start_idx = min(i * step, total_length - window_size)
            fig = self.plot_temporal_comparison(variable, start_idx=start_idx, 
                                               window_size=window_size, save=True)
            plt.close()
    
    def analyze_errors_by_region(self, n_regions=10, save=True):
        """
        Analisa a distribuição de erros ao longo da série temporal.
        
        Args:
            n_regions: Número de regiões para dividir a série
            save: Se True, salva o gráfico
        """
        df_analysis = self.df.copy()
        df_analysis['error'] = (df_analysis['class_real'] != df_analysis['class_pred']).astype(int)
        
        region_size = len(df_analysis) // n_regions
        regions = []
        accuracies = []
        
        for i in range(n_regions):
            start = i * region_size
            end = start + region_size if i < n_regions - 1 else len(df_analysis)
            region_df = df_analysis.iloc[start:end]
            
            n_errors = region_df['error'].sum()
            accuracy = 1 - (n_errors / len(region_df))
            
            regions.append(f"R{i+1}\n[{start}:{end}]")
            accuracies.append(accuracy)
        
        # Plotar
        fig, ax = plt.subplots(figsize=(12, 6))
        bars = ax.bar(range(n_regions), accuracies, color='steelblue', alpha=0.7)
        
        # Colorir barras com acurácia baixa
        for i, (bar, acc) in enumerate(zip(bars, accuracies)):
            if acc < 0.9:
                bar.set_color('orange')
            if acc < 0.8:
                bar.set_color('red')
        
        ax.set_xlabel('Região Temporal', fontsize=12)
        ax.set_ylabel('Acurácia', fontsize=12)
        ax.set_title(f'{self.model_name.upper()} - Acurácia por Região Temporal', 
                    fontsize=14, fontweight='bold')
        ax.set_xticks(range(n_regions))
        ax.set_xticklabels(regions, fontsize=9)
        ax.set_ylim(0, 1.05)
        ax.axhline(y=0.9, color='green', linestyle='--', alpha=0.5, label='90% Acurácia')
        ax.axhline(y=0.8, color='orange', linestyle='--', alpha=0.5, label='80% Acurácia')
        ax.grid(True, alpha=0.3, axis='y')
        ax.legend()
        
        # Adicionar valores nas barras
        for i, (bar, acc) in enumerate(zip(bars, accuracies)):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{acc:.1%}',
                    ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        
        if save:
            target_classes = '_'.join(map(str, self.config.target_class))
            filename = f'accuracy_by_region_{self.model_name}_class_{target_classes}.png'
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            print(f"Gráfico salvo: {filename}")
        
        plt.show()
        return regions, accuracies
    
    def analyze_variable_error_correlation(self, variable, save=True):
        """
        Analisa se há correlação entre valores da variável e erros de predição.
        
        Args:
            variable: Nome da variável
            save: Se True, salva o gráfico
        """
        df_corr = self.df.copy()
        df_corr['error'] = (df_corr['class_real'] != df_corr['class_pred']).astype(int)
        
        correct = df_corr[df_corr['error'] == 0][variable]
        incorrect = df_corr[df_corr['error'] == 1][variable]
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Histograma
        axes[0].hist(correct, bins=50, alpha=0.6, label='Correto', color='green', density=True)
        axes[0].hist(incorrect, bins=50, alpha=0.6, label='Erro', color='red', density=True)
        axes[0].set_xlabel(variable, fontsize=12)
        axes[0].set_ylabel('Densidade', fontsize=12)
        axes[0].set_title(f'{self.model_name.upper()} - Distribuição de {variable} por Acerto/Erro', 
                         fontsize=12, fontweight='bold')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Boxplot
        data_to_plot = [correct, incorrect]
        bp = axes[1].boxplot(data_to_plot, labels=['Correto', 'Erro'], patch_artist=True)
        bp['boxes'][0].set_facecolor('green')
        bp['boxes'][0].set_alpha(0.6)
        bp['boxes'][1].set_facecolor('red')
        bp['boxes'][1].set_alpha(0.6)
        axes[1].set_ylabel(variable, fontsize=12)
        axes[1].set_title(f'{self.model_name.upper()} - Boxplot de {variable} por Acerto/Erro', 
                         fontsize=12, fontweight='bold')
        axes[1].grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        if save:
            target_classes = '_'.join(map(str, self.config.target_class))
            filename = f'variable_error_correlation_{self.model_name}_{variable}_class_{target_classes}.png'
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            print(f"Gráfico salvo: {filename}")
        
        plt.show()
        
        # Estatísticas
        print(f"\n{variable} - Estatísticas:")
        print(f"Correto - Média: {correct.mean():.4f}, Std: {correct.std():.4f}")
        print(f"Erro    - Média: {incorrect.mean():.4f}, Std: {incorrect.std():.4f}")
    
    def get_available_variables(self):
        """
        Retorna lista de variáveis disponíveis para plotagem.
        
        Returns:
            list: Lista de nomes de variáveis
        """
        return [col for col in self.df.columns if col not in ['class_real', 'class_pred']]
    
    def summary(self):
        """
        Imprime resumo da análise.
        """
        print("\n" + "="*60)
        print(f"RESUMO DA ANÁLISE TEMPORAL - {self.model_name.upper()}")
        print("="*60)
        print(f"Total de amostras: {len(self.df)}")
        print(f"Variáveis disponíveis: {len(self.get_available_variables())}")
        print(f"Acurácia geral: {self.accuracy:.4f}")
        print(f"Total de erros: {self.n_errors} ({self.n_errors/len(self.df)*100:.2f}%)")
        print(f"Classes: {self.df['class_real'].unique()}")

