# %% use
import pandas as pd
from tqdm import tqdm
from ThreeWToolkit.dataset import ParquetDataset, ParquetDatasetConfig
from ThreeWToolkit.core.enums import EventPrefixEnum
from utilss.postgre_client import PostgreClient
from utilss.queries import MEDIA_NAN_PCT_PER_EVENT, MEDIA_NAN_PCT_PER_WELL, MEDIA_NAN_PCT_PER_EVENT_RESTRITO
from utilss.plotter_service import PlotterService, PlotterServiceConfig
from pprint import pprint

# %% use

id_to_label = {
    0: "0 - Normal Operation",
    1: "1 - BSW",
    2: "2 - DHSV",
    3: "3 - Slugging",
    4: "4 - Flow",
    5: "5 - RPLoss",
    6: "6 - QR_PCK",
    7: "7 - Scaling PCK",
    8: "8 - Hydrate_PD",
    9: "9 - Hydrate_SV"
}
# P-PDG, P-TPT, T-TPT, P-MON-CKP, T-JUS-CKP, P-JUS-CKP, T-JUS-CKGL,QGL
use_columns = ['P-PDG', 'P-TPT', 'T-TPT', 'P-MON-CKP', 'T-JUS-CKP', 'P-JUS-CKP', 'QGL', 'class']

config = ParquetDatasetConfig(
    path="../../dataset",
    target_class=[1,2,3,4,5,6,7,8,9],
    clean_data=False,
    columns=use_columns,
    event_type=[EventPrefixEnum.REAL]
    
)
dataset = ParquetDataset(config)
# %%

count = 0
data = {} 
for i in tqdm(dataset):
    split_1 = str(i['file_name']).split("/")
    split_2 = split_1[1].split("_")
    poco = split_2[0]
    evento = int(split_1[0])
    evento_name = id_to_label[evento]
    classes = i['label']['class'].fillna(0).unique()
    if data.get(poco) is not None:
        if data[poco].get(evento_name) is not None:
            pass
        else:
            data[poco][evento_name] = [int(x) for x in classes]
    else:
        data[poco] = {evento_name: [int(x) for x in classes]}
    count += 1


pprint(data)
# %%

# 3. Processamento dos Dados
rows = []
for well_id, events in data.items():
    # Converte 'WELL-00001' -> 'Poço 1'
    well_num = int(well_id.split('-')[1])
    row_label = f"Poço {well_num}"
    
    current_row = {'Index': row_label}
    
    for event, values in events.items():
            # Converte lista [0, 101, 1] -> string "0,101,1"
        if len(values) == 1 and values[0] == 0:
            continue
        current_row[event] = ",".join(map(str, values))
            
    rows.append(current_row)

# 4. Criação e Formatação do DataFrame
df = pd.DataFrame(rows)
df.set_index('Index', inplace=True)
df.index.name = None # Remove o nome do índice para ficar mais limpo

# Delete lines with all empty values
df = df.dropna(how='all')

# Reordena colunas e preenche vazios com string vazia
df = df.fillna("")

# Ordena as linhas pelo número do poço
df.sort_index(key=lambda x: x.str.split().str[1].astype(int), inplace=True)

# Ordena as colunas pela ordem de id das ocorrencias
column_order = sorted(df.columns, key=lambda x: list(id_to_label.values()).index(x))
df = df[column_order]

# 5. Exibição
print(df)
# %%
from utilss.postgre_client import PostgreClient
client = PostgreClient()
# %%
df.to_sql(
    name="pocos_x_eventos_v2",
    con=client.get_engine(),
    schema="public",
    if_exists="replace",
    index=True
)
# %%
