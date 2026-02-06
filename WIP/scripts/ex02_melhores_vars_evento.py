# %% 0. Importando bibliotecas

from ThreeWToolkit.dataset import ParquetDataset, ParquetDatasetConfig
from utilss.postgre_client import PostgreClient
from utilss.queries import MEDIA_NAN_PCT_PER_EVENT, MEDIA_NAN_PCT_PER_WELL, MEDIA_NAN_PCT_PER_EVENT_RESTRITO
from utilss.plotter_service import PlotterService, PlotterServiceConfig
from utilss.pca_service import PCAService, PCAServiceInput

import pandas as pd
from math import floor

config = ParquetDatasetConfig(
    path="../../dataset",
    # target_class=[5, 6],
    clean_data=False
)
dataset = ParquetDataset(config)
client = PostgreClient()
df_nan_pct_per_event_restrito = client.execute_query_return_df(MEDIA_NAN_PCT_PER_EVENT_RESTRITO)


# %% 

pca_service = PCAService()
# %% 

df_nan_pct_per_event_restrito.set_index('event_id', inplace=True)


# %% View best variables per event

df_best_vars = pd.DataFrame()
for event_id, row in df_nan_pct_per_event_restrito.iterrows():
    # lista_best_vars = row[row < 50.0].index.tolist()
    lista_best_vars = ["P-PDG", "P-TPT", "T-TPT"]
    dict_info = {
        'event_id': event_id,
        'best_variables': lista_best_vars
    }
    df_best_vars = pd.concat(
        [df_best_vars, pd.DataFrame([dict_info])], 
        ignore_index=True
    )

for events in df_best_vars.itertuples():
    print(f"Evento {events.event_id}:")
    print(f"  • Número de variáveis confiáveis (<10% NULL): {len(events.best_variables)}")
    print(f"  • Variáveis: {events.best_variables}\n")


df_best_vars.to_sql(
    'best_variables_per_event',
    client.get_engine(),
    if_exists='replace',
    index=False)
    
# %%
def load_dataset_for_event_tags_list(
    event_ids: list[str], 
    clean_data=True
    ) -> ParquetDataset:
    config_event = ParquetDatasetConfig(
        path="../../dataset",                                         
        target_class=event_ids,
        clean_data=clean_data
    )
    dataset_event = ParquetDataset(config_event)
    return dataset_event


def concat_all_signals_for_event(list_df: list[pd.DataFrame], tags_list: list[str]) -> pd.DataFrame:
    dataset_event = pd.concat([df[tags_list] for df in list_df], axis=0)
    return dataset_event


# %%
from utilss.pca_service import PCAServiceInput
def convert_column_list_to_tag(column_list):
    def inner(name: str):
        return name.upper().replace("_", "-").replace("AVG-", "")
    
    tags = [inner(col) for col in column_list]
    print(tags)
    return tags

for events in df_best_vars.itertuples():
    if events.event_id == '0':
        continue
    tags = convert_column_list_to_tag(events.best_variables)
    print(f"Evento {events.event_id} Tags:")
    print(tags)
    # tags.remove('STATE')
    dataset = load_dataset_for_event_tags_list([str(events.event_id)], clean_data=True)
    list_df = [df['signal'][tags] for df in dataset]
    
    input_pca = PCAServiceInput(
        n_components=floor(len(tags)/2),
        random_state=42,
        df=concat_all_signals_for_event(list_df, tags)
    )
    loadings, explained_variance = pca_service.fit_transform(input_pca)
    pca_service.plot_explained_variance(
        title=f'PCA Explained Variance Ratio - Event {events.event_id} - Tags: {str(tags)}',
        explained_variance=explained_variance, 
        loadings=loadings,
        filename=f"./plots/explained_variance_event_{events.event_id}.png"
    )
    print(f"Explained variance for event {events.event_id}: {explained_variance}\n")

# %%
