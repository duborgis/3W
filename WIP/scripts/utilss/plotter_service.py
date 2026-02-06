import seaborn as sns
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Union
from pydantic import BaseModel

import matplotlib.pyplot as plt

class PlotterServiceConfig(BaseModel):
    """Configuration class for PlotterService."""
    output_dir: Path = Path("./plots")
    figsize: tuple = (10, 8)
    dpi: int = 300
    tick_labelsize: int = 12


class PlotterService:
    """Service class for creating and saving various plots using matplotlib and seaborn."""
    
    def __init__(self, config: PlotterServiceConfig = PlotterServiceConfig()):
        """
        Initialize the PlotterService.
        
        Args:
            output_dir: Directory where plots will be saved
            figsize: Default figure size (width, height)
            dpi: Resolution for saved figures
        """
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.figsize = config.figsize
        self.dpi = config.dpi
        self.tick_labelsize = config.tick_labelsize
        sns.set_style("whitegrid")
        
    def _convert_column_name_to_tag(self, name: str):
        return name.upper().replace("_", "-").replace("AVG-", "")        

    def plot_heatmap(
        self,
        data: Union[pd.DataFrame, np.ndarray],
        filename: str,
        title: str = "Heatmap",
        cmap: str = "coolwarm",
        annot: bool = True,
        fmt: str = ".2f",
        cbar: bool = True,
        filter_tags: Optional[list] = None,
        xticklabels: Optional[list] = None,
        yticklabels: Optional[list] = None,
        sort_labels: bool = False
    ) -> str:
        """
        Create and save a heatmap.
        
        Args:
            data: 2D array or DataFrame to plot
            filename: Name of the output file (without extension)
            title: Plot title
            cmap: Color map
            annot: Whether to annotate cells with values
            fmt: String formatting for annotations
            cbar: Whether to show color bar
            xticklabels: Labels for x-axis
            yticklabels: Labels for y-axis
            sort_labels: Whether to sort axis labels
            
        Returns:
            Path to the saved file
        """
        
        # Check if need to convert DataFrame column names to tags
        if isinstance(data, pd.DataFrame):
            data.columns = [self._convert_column_name_to_tag(col) for col in data.columns]
        
        if filter_tags and isinstance(data, pd.DataFrame):
            data = data.filter(items=filter_tags, axis=1)
        
        # Sort data if requested
        if sort_labels and isinstance(data, pd.DataFrame):
            data = data.sort_index(axis=0).sort_index(axis=1)
        
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Prepare labels
        x_labels = xticklabels if xticklabels else True
        y_labels = yticklabels if yticklabels else True
        
        if sort_labels and xticklabels:
            x_labels = sorted(xticklabels)
        if sort_labels and yticklabels:
            y_labels = sorted(yticklabels)
        
        sns.heatmap(
            data,
            annot=annot,
            fmt=fmt,
            cmap=cmap,
            cbar=cbar,
            xticklabels=x_labels,
            yticklabels=y_labels,
            ax=ax
        )
        
        # Increase tick label font size
        ax.tick_params(axis='both', which='major', labelsize=self.tick_labelsize)
        
        ax.set_title(title, fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        output_path = self.output_dir / f"{filename}.png"
        plt.savefig(output_path, dpi=self.dpi, bbox_inches='tight')
        plt.close(fig)
        
        return str(output_path)