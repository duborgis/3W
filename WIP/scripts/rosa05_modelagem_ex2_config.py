from ThreeWToolkit.dataset import ParquetDataset, ParquetDatasetConfig
from ThreeWToolkit.core.enums import EventPrefixEnum
config = ParquetDatasetConfig(
    path="../../dataset",
    target_class=[8,9],
    clean_data=False,
    columns=[ 'P-PDG', 'P-TPT', 'T-TPT', 'class'],
    event_type=[EventPrefixEnum.REAL]
)