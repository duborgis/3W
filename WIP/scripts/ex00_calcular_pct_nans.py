# %% 0. Importando bibliotecas

import pandas as pd
from tqdm import tqdm
from ThreeWToolkit.dataset import ParquetDataset, ParquetDatasetConfig
from utilss.postgre_client import PostgreClient
from utilss.queries import MEDIA_NAN_PCT_PER_EVENT, MEDIA_NAN_PCT_PER_WELL, MEDIA_NAN_PCT_PER_EVENT_RESTRITO
from utilss.plotter_service import PlotterService, PlotterServiceConfig

config = ParquetDatasetConfig(
    path="../../dataset",
    # target_class=[5, 6],
    clean_data=False
)
dataset = ParquetDataset(config)
client = PostgreClient()
config_plotter = PlotterServiceConfig(
    figsize=(20, 8),
    dpi=100,
)
plotter = PlotterService(config_plotter)



# %% check nan percentage
df_null_result = pd.DataFrame()
for data in tqdm(dataset):
    # calcular % de valores nulos por coluna
    try:
        data_name = data['file_name'].__str__().split('/')
        event_id = data_name[0]
        
        # Tratar casos especiais como SIMULATED e DRAW que não seguem o padrão WELL-XXX
        file_base = data_name[1].split('_')[0]
        if '-' in file_base:
            # Padrão normal: WELL-XXX_instance.parquet
            well_id = file_base.split('-')[1]
        else:
            # Casos especiais: SIMULATED_00026.parquet ou DRAW_00001.parquet
            well_id = file_base
        
        instance = data_name[1].split('_')[1].split('.')[0]
        
        df = pd.concat([data['signal'], data['label']], axis=1)
        null_percent = df.isnull().mean() * 100
        
        # normalize columns names to avoid issues in SQL to_downcase and replace spaces
        null_percent.index = [col.lower().replace('-', '_') for col in null_percent.index]
        
        
        dict_info = {
            'event_id': event_id,
            'well_id': well_id,
            'instance': instance,
            **null_percent.to_dict()
        }
        df_null_result = pd.concat(
            [df_null_result, pd.DataFrame([dict_info])], 
            ignore_index=True
        )
    except Exception as e:
        print(f"Error processing {data['file_name']}: {e}")    


# %% Write dataframe to postgresql

df_null_result.to_sql('null_percentage_analysis_full', client.get_engine(), if_exists='replace', index=False)

# %% View results from database
columns = client.get_columns_names('null_percentage_analysis')
print(f"Colunas na tabela 'null_percentage_analysis': {columns}")


# %% View results from database
client.view_results()


# %% 1. Verificar se variáveis null se repetem por poço
client.verify_if_variables_repeat_by_well()


# %% 2. Quais poços aparecem em cada tipo de evento
client.wich_wells_appear_in_each_event()


# %% 3. Variáveis confiáveis por evento (com % null < 5%)
client.reliable_variables_by_event(null_threshold=5.0)


# %% 4. Análise detalhada: variáveis com consistência por poço e evento
client.detailed_analitics_consistency_by_well()
