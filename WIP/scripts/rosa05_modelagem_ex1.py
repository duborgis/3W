"""
o primeiro bloco avaliará a utilização do algoritmo para 
classificação de classes nos arquivos de cada poço de petróleo
"""



# %%
""" 

IMPORTANDO BIBLIOTECAS

"""
from sklearn.model_selection import train_test_split

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVMCla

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
""" 

IMPORTANDO BIBLIOTECAS

"""