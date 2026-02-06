import numpy as np
import pandas as pd
import torch

from typing import Dict, Any, Callable, List, Optional
from pydantic import Field
from sklearn.model_selection import cross_val_predict
from sklearn.preprocessing import LabelEncoder

from ..core.base_models import BaseModels, ModelsConfig
from ..core.enums import ModelTypeEnum
from ..metrics import _classification


class StackingGPUModelsConfig(ModelsConfig):
    """Configuration for GPU-accelerated stacking ensemble models.
    
    This configuration allows building stacking ensembles using GPU-accelerated
    estimators like XGBoost, LightGBM, CatBoost, and PyTorch MLP.
    """

    use_xgboost: bool = Field(
        default=True,
        description="Include XGBoost as a base estimator (GPU-accelerated).",
    )
    
    xgboost_params: Dict[str, Any] = Field(
        default_factory=lambda: {
            'tree_method': 'hist',  # Use 'gpu_hist' for GPU
            'device': 'cpu',  # Change to 'cuda' for GPU
            'n_estimators': 100,
            'max_depth': 6,
            'learning_rate': 0.1,
        },
        description="XGBoost hyperparameters.",
    )
    
    use_lightgbm: bool = Field(
        default=True,
        description="Include LightGBM as a base estimator (GPU-accelerated).",
    )
    
    lightgbm_params: Dict[str, Any] = Field(
        default_factory=lambda: {
            'device': 'cpu',  # Change to 'gpu' for GPU
            'n_estimators': 100,
            'max_depth': 6,
            'learning_rate': 0.1,
            'verbose': -1,
        },
        description="LightGBM hyperparameters.",
    )
    
    use_catboost: bool = Field(
        default=False,
        description="Include CatBoost as a base estimator (GPU-accelerated). Note: May have sklearn compatibility issues.",
    )
    
    catboost_params: Dict[str, Any] = Field(
        default_factory=lambda: {
            'task_type': 'CPU',  # Change to 'GPU' for GPU
            'iterations': 100,
            'depth': 6,
            'learning_rate': 0.1,
            'verbose': False,
        },
        description="CatBoost hyperparameters. Warning: CatBoost may have sklearn compatibility issues.",
    )
    
    use_mlp: bool = Field(
        default=False,
        description="Include PyTorch MLP as a base estimator (CUDA-accelerated).",
    )
    
    mlp_config: Optional[Any] = Field(
        default=None,
        description="MLPConfig instance for PyTorch neural network.",
    )
    
    final_estimator_type: str = Field(
        default="xgboost",
        description="Type of final estimator: 'xgboost', 'lightgbm', 'catboost', or 'logistic'.",
    )
    
    final_estimator_params: Dict[str, Any] = Field(
        default_factory=dict,
        description="Hyperparameters for the final estimator.",
    )
    
    cv: int = Field(
        default=5,
        description="Number of cross-validation folds for generating meta-features.",
    )
    
    device: str = Field(
        default="cpu",
        description="Device to use: 'cpu' or 'cuda'.",
    )
    
    verbose: bool = Field(
        default=True,
        description="Whether to print training progress.",
    )


class StackingGPUModels(BaseModels):
    """GPU-accelerated stacking ensemble model.
    
    This class implements stacking with GPU-accelerated estimators:
    - XGBoost (with gpu_hist)
    - LightGBM (with GPU device)
    - CatBoost (with GPU task_type)
    - PyTorch MLP (with CUDA)
    
    The meta-learner can also use GPU acceleration.
    """

    SUPPORTED_METRICS = {
        _classification.accuracy_score,
        _classification.balanced_accuracy_score,
        _classification.precision_score,
        _classification.recall_score,
        _classification.f1_score,
        _classification.roc_auc_score,
        _classification.average_precision_score,
    }

    def __init__(self, config: StackingGPUModelsConfig):
        """Initialize the GPU-accelerated stacking model.
        
        Args:
            config: Configuration object with stacking parameters.
        """
        super().__init__(config)
        self.config = config
        self.device = config.device
        self.base_estimators = []
        self.base_estimator_names = []
        self.final_estimator = None
        self.label_encoder = LabelEncoder()
        
        # Build base estimators
        self._build_base_estimators()
        
        # Build final estimator
        self._build_final_estimator()
        
        if config.verbose:
            print(f"\n[StackingGPUModels] Initialized with {len(self.base_estimators)} base estimators")
            print(f"[StackingGPUModels] Device: {self.device.upper()}")
            print(f"[StackingGPUModels] Base estimators: {', '.join(self.base_estimator_names)}")
            print(f"[StackingGPUModels] Final estimator: {config.final_estimator_type}")

    def _build_base_estimators(self):
        """Build the list of base estimators based on configuration."""
        
        # XGBoost
        if self.config.use_xgboost:
            try:
                import xgboost as xgb
                params = self.config.xgboost_params.copy()
                params['random_state'] = self.config.random_seed
                estimator = xgb.XGBClassifier(**params)
                self.base_estimators.append(estimator)
                self.base_estimator_names.append("XGBoost")
            except ImportError:
                if self.config.verbose:
                    print("[Warning] XGBoost not installed, skipping...")
        
        # LightGBM
        if self.config.use_lightgbm:
            try:
                import lightgbm as lgb
                params = self.config.lightgbm_params.copy()
                params['random_state'] = self.config.random_seed
                estimator = lgb.LGBMClassifier(**params)
                self.base_estimators.append(estimator)
                self.base_estimator_names.append("LightGBM")
            except ImportError:
                if self.config.verbose:
                    print("[Warning] LightGBM not installed, skipping...")
        
        # CatBoost
        if self.config.use_catboost:
            try:
                import catboost as cb
                params = self.config.catboost_params.copy()
                params['random_state'] = self.config.random_seed
                estimator = cb.CatBoostClassifier(**params)
                self.base_estimators.append(estimator)
                self.base_estimator_names.append("CatBoost")
            except ImportError:
                if self.config.verbose:
                    print("[Warning] CatBoost not installed, skipping...")
        
        # PyTorch MLP
        if self.config.use_mlp and self.config.mlp_config is not None:
            from ..models.mlp import MLP
            estimator = MLP(self.config.mlp_config).to(self.device)
            self.base_estimators.append(estimator)
            self.base_estimator_names.append("MLP")

    def _build_final_estimator(self):
        """Build the final estimator (meta-learner)."""
        params = self.config.final_estimator_params.copy()
        params['random_state'] = self.config.random_seed
        
        if self.config.final_estimator_type == "xgboost":
            import xgboost as xgb
            self.final_estimator = xgb.XGBClassifier(**params)
        elif self.config.final_estimator_type == "lightgbm":
            import lightgbm as lgb
            self.final_estimator = lgb.LGBMClassifier(**params)
        elif self.config.final_estimator_type == "catboost":
            import catboost as cb
            self.final_estimator = cb.CatBoostClassifier(**params)
        else:  # logistic regression (CPU fallback)
            from sklearn.linear_model import LogisticRegression
            self.final_estimator = LogisticRegression(**params)

    def _get_meta_features(self, X, y):
        """Generate meta-features using cross-validation predictions.
        
        Args:
            X: Training features
            y: Training labels
            
        Returns:
            Meta-features array
        """
        meta_features = []
        
        for i, estimator in enumerate(self.base_estimators):
            if self.config.verbose:
                print(f"[StackingGPUModels] Generating meta-features for {self.base_estimator_names[i]}...")
            
            # Get cross-validated predictions using sklearn's cross_val_predict
            if hasattr(estimator, 'predict_proba'):
                cv_preds = cross_val_predict(
                    estimator, X, y, 
                    cv=self.config.cv, 
                    method='predict_proba',
                    n_jobs=-1  # Use all cores
                )
                meta_features.append(cv_preds)
            else:
                cv_preds = cross_val_predict(
                    estimator, X, y, 
                    cv=self.config.cv,
                    n_jobs=-1
                )
                meta_features.append(cv_preds.reshape(-1, 1))
        
        # Concatenate all meta-features
        if len(meta_features[0].shape) == 1:
            meta_features_array = np.column_stack(meta_features)
        else:
            meta_features_array = np.hstack(meta_features)
        
        return meta_features_array

    def fit(self, x: Any, y: Any = None, **kwargs):
        """Train the stacking model.
        
        Args:
            x: Training features
            y: Training labels
            **kwargs: Additional arguments
            
        Returns:
            self: The fitted model
        """
        if self.config.verbose:
            print(f"\n[StackingGPUModels] Training {len(self.base_estimators)} base estimators...")
        
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y)
        
        # Train base estimators
        for i, estimator in enumerate(self.base_estimators):
            if self.config.verbose:
                print(f"[StackingGPUModels] Training {self.base_estimator_names[i]}...")
            estimator.fit(x, y_encoded)
        
        # Generate meta-features
        if self.config.verbose:
            print(f"\n[StackingGPUModels] Generating meta-features with {self.config.cv}-fold CV...")
        meta_features = self._get_meta_features(x, y_encoded)
        
        # Train final estimator
        if self.config.verbose:
            print(f"[StackingGPUModels] Training final estimator ({self.config.final_estimator_type})...")
        self.final_estimator.fit(meta_features, y_encoded)
        
        if self.config.verbose:
            print("[StackingGPUModels] Training completed!\n")
        
        return self

    def predict(self, x: Any) -> Any:
        """Make predictions using the stacking model.
        
        Args:
            x: Input features
            
        Returns:
            Predicted class labels
        """
        meta_features = self._get_meta_features_test(x)
        predictions_encoded = self.final_estimator.predict(meta_features)
        return self.label_encoder.inverse_transform(predictions_encoded)

    def predict_proba(self, x: Any) -> np.ndarray:
        """Predict class probabilities.
        
        Args:
            x: Input features
            
        Returns:
            Predicted class probabilities
        """
        meta_features = self._get_meta_features_test(x)
        return self.final_estimator.predict_proba(meta_features)

    def _get_meta_features_test(self, X):
        """Generate meta-features for test data.
        
        Args:
            X: Test features
            
        Returns:
            Meta-features array
        """
        meta_features = []
        
        for estimator in self.base_estimators:
            if hasattr(estimator, 'predict_proba'):
                preds = estimator.predict_proba(X)
            else:
                preds = estimator.predict(X).reshape(-1, 1)
            meta_features.append(preds)
        
        if len(meta_features[0].shape) == 1:
            return np.column_stack(meta_features)
        else:
            return np.hstack(meta_features)

    def evaluate(self, x: Any, y: Any, metrics: List[Callable]):
        """Evaluate the stacking model.
        
        Args:
            x: Test features
            y: True labels
            metrics: List of metric functions
            
        Returns:
            Dictionary with metric results
        """
        results: Dict[str, float | None] = {}
        
        predictions = self.predict(x)
        y_scores = self.predict_proba(x)
        
        for metric_func in metrics:
            if metric_func not in self.SUPPORTED_METRICS:
                raise ValueError(
                    f"Metric '{metric_func.__name__}' is not a supported metric."
                )

            metric_name = metric_func.__name__

            if "roc_auc_score" in metric_name or "average_precision_score" in metric_name:
                if y_scores.shape[1] == 2:  # Binary
                    results[metric_name] = metric_func(y_true=y, y_pred=y_scores[:, 1])
                else:  # Multiclass
                    results[metric_name] = metric_func(
                        y_true=y, y_pred=y_scores, multi_class="ovr"
                    )
            else:
                results[metric_name] = metric_func(y_true=y, y_pred=predictions)

        return results

    def get_params(self, deep: bool = True) -> Dict[str, Any]:
        """Get model parameters."""
        return {
            'base_estimators': self.base_estimators,
            'final_estimator': self.final_estimator,
            'device': self.device,
        }

    def set_params(self, **params: Any) -> "StackingGPUModels":
        """Set model parameters."""
        for key, value in params.items():
            setattr(self, key, value)
        return self
