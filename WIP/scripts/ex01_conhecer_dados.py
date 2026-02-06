# %% 0. Importando bibliotecas

from ThreeWToolkit.dataset import ParquetDataset, ParquetDatasetConfig
from utilss.postgre_client import PostgreClient
from utilss.queries import (
    MEDIA_NAN_PCT_PER_EVENT, 
    MEDIA_NAN_PCT_PER_WELL, 
    MEDIA_NAN_PCT_PER_EVENT_RESTRITO,
    MEDIA_NAN_PCT_PER_INSTANCE,
    QUERY_POCOS_X_EVENTOS
)
from utilss.plotter_service import PlotterService, PlotterServiceConfig
def convert_column_name_to_tag(name: str):
    return name.upper().replace("_", "-").replace("AVG-", "") 
config = ParquetDatasetConfig(
    path="../../dataset",
    # target_class=[5, 6],
    clean_data=False
)
dataset = ParquetDataset(config)
client = PostgreClient()
config_plotter = PlotterServiceConfig(
    figsize=(20, 10),
    dpi=100,
)
plotter = PlotterService(config_plotter)

# %%
df_nan_pct_per_well = client.execute_query_return_df(MEDIA_NAN_PCT_PER_WELL)
data = df_nan_pct_per_well.copy()
data.columns = [convert_column_name_to_tag(col) for col in data.columns]
target_sensors = ['WELL-ID', 'P-PDG', 'P-TPT', 'T-TPT']
data = data.filter(items=target_sensors, axis=1)
data.set_index('WELL-ID', inplace=True)
data = data.sort_index(axis=0).sort_index(axis=1)


# filtrar linhas onde todos os sensores estejam acima de 90%
data = data.loc[(data[target_sensors[1:]] <= 1).all(axis=1)]

# %%

df_pocos_x_eventos = client.execute_query_return_df(QUERY_POCOS_X_EVENTOS)

def poco_to_int(name: str) -> int:
    return int(name.split(" ")[1])

def evento_to_int(name: str) -> int:
    return int(name.split(" ")[0])


df_pocos_x_eventos.set_index('index', inplace=True)
# transformar coluna poco to int
df_pocos_x_eventos.index = df_pocos_x_eventos.index.map(poco_to_int)
df_pocos_x_eventos.columns = [evento_to_int(col) for col in df_pocos_x_eventos.columns]

# %%

# remove lines with index equals to DRAWN and SIMULATED
data = data[~data.index.isin(['DRAWN', 'SIMULATED'])]
data.index = data.index.map(int)

# %%

lista_pocos_selecionados = sorted(data.index.tolist())
lista_eventos = set()
for poco in lista_pocos_selecionados:
    if poco in df_pocos_x_eventos.index:
        for column, evento in df_pocos_x_eventos.loc[poco].items():
            print(f"Column: {column}, Evento: {evento}")
            if evento:
                lista_eventos.add(column)

print(lista_eventos)






# %%
df_nan_pct_per_well = client.execute_query_return_df(MEDIA_NAN_PCT_PER_WELL)
target_sensors = ['P-PDG', 'P-TPT', 'T-TPT']
plotter.plot_heatmap(
    df_nan_pct_per_well.set_index('well_id'),
    title="Média % de Valores Nulos por Poço",
    filename="media_nan_pct_per_well_heatmap",
    sort_labels=True,
    filter_tags=target_sensors
)



# %%
df_nan_pct_per_event = client.execute_query_return_df(MEDIA_NAN_PCT_PER_EVENT)
plotter.plot_heatmap(
    df_nan_pct_per_event.set_index('event_id'),
    title="Média % de Valores Nulos por Evento",
    filename="media_nan_pct_per_event_heatmap",
    sort_labels=True
)

# %%
df_nan_pct_per_event_restrito = client.execute_query_return_df(MEDIA_NAN_PCT_PER_EVENT_RESTRITO)
target_sensors = ['P-PDG', 'P-TPT', 'T-TPT']
plotter.plot_heatmap(
    df_nan_pct_per_event_restrito.set_index('event_id'),
    title="Média % de Valores Nulos por Evento (Restrito)",
    filename="media_nan_pct_per_event_heatmap_restrito",
    sort_labels=True,
    filter_tags=target_sensors
)


# %%
df_nan_pct_per_instance = client.execute_query_return_df(MEDIA_NAN_PCT_PER_INSTANCE)

plotter.plot_heatmap(
    df_nan_pct_per_instance.set_index('instance'),
    title="Média % de Valores Nulos por Instância",
    filename="media_nan_pct_per_instance_heatmap",
    sort_labels=True
)

# %%
