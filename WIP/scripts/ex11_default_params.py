from ThreeWToolkit.dataset import ParquetDataset, ParquetDatasetConfig
from ThreeWToolkit.core.enums import EventPrefixEnum


config = ParquetDatasetConfig(
    path="../../dataset",
    target_class=[8,9],
    clean_data=True,
    columns=[ 'P-PDG', 'P-TPT', 'T-TPT'],
    event_type=[EventPrefixEnum.REAL]
)