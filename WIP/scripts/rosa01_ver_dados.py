# %% use

import pandas as pd
from ThreeWToolkit.core.enums import EventPrefixEnum
from ThreeWToolkit.dataset import ParquetDataset, ParquetDatasetConfig

# %% use
# P-PDG, P-TPT, T-TPT, P-MON-CKP, T-JUS-CKP, P-JUS-CKP, T-JUS-CKGL,QGL
use_columns = ['P-PDG', 'P-TPT', 'T-TPT', 'P-MON-CKP', 'T-JUS-CKP', 'P-JUS-CKP', 'QGL', 'class']

config = ParquetDatasetConfig(
    path="../../dataset",
    target_class=[1],
    clean_data=False,
    columns=use_columns,
    event_type=[EventPrefixEnum.REAL]
    
)
dataset = ParquetDataset(config)

# %%
resultado = pd.concat([dataset[0]['signal'], dataset[0]['label']], axis=1)


# %%
