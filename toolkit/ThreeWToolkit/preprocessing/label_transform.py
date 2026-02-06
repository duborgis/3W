import pandas as pd
import numpy as np
from typing import Any

from ..core.base_step import BaseStep
from ..core.base_label_transform import BinarizeLabelConfig


class BinarizeLabel(BaseStep):
    """
    Transform multi-class labels into binary classification (normal vs abnormal).
    
    This step converts labels into:
    - 0: normal operation (specified by normal_class)
    - 1: abnormal operation (all other classes)
    
    This step is special: it only processes labels, not signals.
    When applied in the pipeline, it passes signals through unchanged
    and only binarizes the labels.
    
    Example:
        If normal_class=0 and labels are [0, 8, 9, 0, 8]:
        Result: [0, 1, 1, 0, 1]
    """
    
    def __init__(self, config: BinarizeLabelConfig):
        self.config = config
    
    def pre_process(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Validate input data.
        For signal DataFrames (without target column), just pass through.
        """
        if not isinstance(data, pd.DataFrame):
            raise TypeError(f"Expected pd.DataFrame, got {type(data)}")
        
        # If this is a signal DataFrame (no target column), just pass through
        # The actual binarization happens in the pipeline's label processing
        return data
    
    def run(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Pass through signal data unchanged.
        
        The actual label binarization is handled by the pipeline
        in run_step_preprocessing when processing labels separately.
        
        Args:
            data: DataFrame containing signal data
            
        Returns:
            Same DataFrame unchanged
        """
        return data
    
    def binarize_labels(self, labels: np.ndarray) -> np.ndarray:
        """
        Binarize label array.
        
        Args:
            labels: Array or list of labels to binarize
            
        Returns:
            Binarized labels (0 for normal_class, 1 for all others)
        """
        # Convert to numpy array if it's a list
        if not isinstance(labels, np.ndarray):
            labels = np.array(labels)
        
        return (labels != self.config.normal_class).astype(int)
    
    def post_process(self, data: Any) -> Any:
        """Return processed data as-is."""
        return data
