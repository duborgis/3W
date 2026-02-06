from sklearn.decomposition import PCA
import pandas as pd
from pydantic import BaseModel, ConfigDict
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler


class PCAServiceInput(BaseModel):
    """Configuration class for PCAService."""
    model_config = ConfigDict(arbitrary_types_allowed=True)
    
    n_components: int = 5
    random_state: int = 42
    df: pd.DataFrame
    
    # validar que nao existe state or labels in df
    def validate(self):
        if 'state' in self.df.columns or 'labels' in self.df.columns:
            raise ValueError("Input DataFrame should not contain 'state' or 'labels' columns.")
        return self
    
    
class PCAService:
    """Service class for performing PCA on datasets."""
    
    def _normalize_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Normalize using StandardScaler."""
        scaler = StandardScaler()
        normalized_data = scaler.fit_transform(df)
        return pd.DataFrame(normalized_data, columns=df.columns)
    
    def fit_transform(self, data: PCAServiceInput) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Fit the PCA model to the data and transform it.
        
        Args:
            data: DataFrame containing the data to transform
            
        Returns:
            Tuple containing:
            - DataFrame with component loadings (variables x components)
            - Series with explained variance ratios
        """
        pca = PCA(n_components=data.n_components, random_state=data.random_state)
        normalized_data = self._normalize_data(data.df)
        pca.fit(normalized_data)
        
        # Create DataFrame with loadings (which variables contribute to each component)
        loadings = pd.DataFrame(
            pca.components_.T,
            columns=[f'PC{i+1}' for i in range(data.n_components)],
            index=data.df.columns
        )
        
        explained_variance = pd.Series(
            pca.explained_variance_ratio_,
            index=[f'PC{i+1}' for i in range(data.n_components)]
        )
        
        print(f"Explained variance by first {data.n_components} components: {explained_variance.values}")
        print(f"\nTop 3 variables for each component:")
        for col in loadings.columns:
            top_vars = loadings[col].abs().nlargest(3)
            print(f"\n{col}:")
            for var, loading in top_vars.items():
                print(f"  {var}: {loadings.loc[var, col]:.4f}")
        
        return loadings, explained_variance
    
    def plot_explained_variance(
        self, 
        title: str,
        explained_variance: pd.DataFrame, 
        loadings: pd.DataFrame, 
        filename: str, 
        top_n: int = 3
    ):
        """
        Plot the explained variance ratio of the PCA components with top contributing variables.
        
        Args:
            explained_variance: Series containing explained variance ratios
            loadings: DataFrame with component loadings (variables x components)
            filename: Name of the file to save the plot
            top_n: Number of top variables to display for each component
        """
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6), gridspec_kw={'width_ratios': [2, 1]})
        
        # Plot 1: Explained variance bar chart
        ax1.bar(range(1, len(explained_variance) + 1), explained_variance.values)
        ax1.set_xlabel('Principal Component')
        ax1.set_ylabel('Explained Variance Ratio')
        ax1.set_title(title)
        ax1.set_xticks(range(1, len(explained_variance) + 1))
        
        # Plot 2: Top variables for each component
        ax2.axis('off')
        text_content = "Top Variables per Component:\n\n"
        
        for col in loadings.columns:
            top_vars = loadings[col].abs().nlargest(top_n)
            text_content += f"{col}:\n"
            for var, _ in top_vars.items():
                loading_val = loadings.loc[var, col]
                text_content += f"  • {var}: {loading_val:.4f}\n"
            text_content += "\n"
        
        ax2.text(0.1, 0.95, text_content, 
                transform=ax2.transAxes,
                fontsize=9,
                verticalalignment='top',
                fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
        
        plt.tight_layout()
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.close()