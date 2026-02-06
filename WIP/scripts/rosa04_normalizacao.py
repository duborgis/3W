# %% 0. Importando bibliotecas


import pandas as pd
from tqdm import tqdm
from ThreeWToolkit.dataset import ParquetDataset, ParquetDatasetConfig
from ThreeWToolkit.core.enums import EventPrefixEnum
from utilss.postgre_client import PostgreClient
from utilss.queries import MEDIA_NAN_PCT_PER_EVENT, MEDIA_NAN_PCT_PER_WELL, MEDIA_NAN_PCT_PER_EVENT_RESTRITO
from utilss.plotter_service import PlotterService, PlotterServiceConfig

config = ParquetDatasetConfig(
    path="../../dataset",
    target_class=[8],
    clean_data=False,
    columns=[ 'P-PDG', 'P-TPT', 'T-TPT', 'class'],
    event_type=[EventPrefixEnum.REAL]
)
dataset = ParquetDataset(config)
# %%
lista_datasets = []

for i in tqdm(range(len(dataset))):
    df = pd.concat([dataset[i]['signal'], dataset[i]['label']['class']], axis=1)
    lista_datasets.append(df)
# %%

def categorize_class(column_class):
    """
    Recebe um pd Series, itera sobre ela e gera um novo series
    Se valor for NA ou 0, recebe classe Normal
    Se for diferente disso recebe classe Abnormal
    """
    if column_class == 0 or pd.isna(column_class):
        return 'Normal'
    else:
        return 'Abnormal'

# Aplicar a função a cada DataFrame na lista
for df in tqdm(lista_datasets):
    df['class'] = df['class'].apply(categorize_class)

# %%

def normalize_by_normal_mean(df):
    """
    Normaliza as colunas numéricas dividindo pela média da classe Normal.
    Isso faz com que os valores normais fiquem próximos de 1.
    """
    numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
    
    for col in numeric_cols:
        normal_mean = df[df['class'] == 'Normal'][col].mean()
        if normal_mean != 0:
            df[col] = df[col] / normal_mean
    
    return df

# Aplicar normalização a cada DataFrame
for df in tqdm(lista_datasets):
    normalize_by_normal_mean(df)

# %%
def check_quality_issues(df):
    numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
    for col in numeric_cols:
        # Verifica se há NAs
        if df[col].isna().any():
            return 'NA'
    for col in numeric_cols:
        # Verifica se a variável está congelada (sem variação)
        if df[col].nunique() == 1:
            return 'congelada'
    return 'bom'

# Separar datasets em 3 listas
datasets_bons = []
datasets_com_NA = []
datasets_com_congeladas = []

for df in tqdm(lista_datasets):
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

# %%

def remove_rows_with_na(df):
    """
    Remove linhas com valores NaN das colunas numéricas.
    Retorna o DataFrame limpo.
    """
    return df.dropna()

# Tratar datasets com NA removendo linhas com valores ausentes
datasets_NA_tratados = []
for df in tqdm(datasets_com_NA):
    df_limpo = remove_rows_with_na(df)
    if len(df_limpo) > 0:  # Só adiciona se ainda houver dados
        datasets_NA_tratados.append(df_limpo)

# Adicionar datasets tratados aos bons
datasets_bons.extend(datasets_NA_tratados)

print(f"\nApós tratamento:")
print(f"Datasets bons (incluindo tratados) = {len(datasets_bons)}")
print(f"Datasets com congeladas = {len(datasets_com_congeladas)}")

# %%


