from utilss.postgre_client import PostgreClient


client = PostgreClient()

df_melhores_por_evento = client.execute_query_return_df(
    "SELECT * FROM best_variables_per_event"
)

def convert_column_list_to_tag(column_list):
    def inner(name: str):
        return name.upper().replace("_", "-").replace("AVG-", "")
    
    tags = [inner(col) for col in column_list]
    print(tags)
    return tags

# encontrar as variaveis que aparecem em todos os eventos
from collections import Counter
all_best_vars = []
for row in df_melhores_por_evento.itertuples():
    best_list = row.best_variables.strip('{}').split(',')
    best_list = convert_column_list_to_tag(best_list)
    all_best_vars.extend(best_list)
var_counts = Counter(all_best_vars)
num_events = len(df_melhores_por_evento)
common_vars = [var for var, count in var_counts.items() if count == num_events]
print(f"Variáveis que aparecem em todos os eventos ({len(common_vars)}): {common_vars}")
# Variáveis que aparecem em todos os eventos (4): ['P-MON-CKP', 'P-PDG', 'P-TPT', 'STATE']