import numpy as np
import pandas as pd

from typing import Dict, Any, Callable, List, Iterable
from pydantic import Field

from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import ComplementNB
from sklearn.ensemble import GradientBoostingClassifier

from ..core.base_models import BaseModels, ModelsConfig
from ..core.enums import ModelTypeEnum
from ..utils.model_recorder import ModelRecorder
from ..metrics import _classification


# Dictionary to map the enum to the scikit-learn classes
SKLEARN_ESTIMATORS = {
    ModelTypeEnum.LOGISTIC_REGRESSION: LogisticRegression,
    ModelTypeEnum.DECISION_TREE: DecisionTreeClassifier,
    ModelTypeEnum.RANDOM_FOREST: RandomForestClassifier,
    ModelTypeEnum.SVM: SVC,
    ModelTypeEnum.KNN: KNeighborsClassifier,
    ModelTypeEnum.NAIVE_BAYES: ComplementNB,
    ModelTypeEnum.GRADIENT_BOOSTING: GradientBoostingClassifier,
}


class StackingModelsConfig(ModelsConfig):
    """Configuration for stacking ensemble models.
    
    The stacking model combines multiple base estimators with a final estimator
    to improve prediction performance.
    """

    base_estimators: List[Dict[str, Any]] = Field(
        ...,
        description=(
            "List of base estimators. Each dict should have 'name', 'model_type', "
            "and optionally 'params' keys. Example: "
            "[{'name': 'rf', 'model_type': ModelTypeEnum.RANDOM_FOREST, 'params': {...}}, "
            "{'name': 'svm', 'model_type': ModelTypeEnum.SVM, 'params': {...}}]"
        ),
    )
    
    final_estimator_type: ModelTypeEnum = Field(
        default=ModelTypeEnum.LOGISTIC_REGRESSION,
        description="Type of the final estimator (meta-learner).",
    )
    
    final_estimator_params: Dict[str, Any] = Field(
        default_factory=dict,
        description="Hyperparameters for the final estimator.",
    )
    
    cv: int = Field(
        default=5,
        description="Number of cross-validation folds for generating meta-features.",
    )
    
    stack_method: str = Field(
        default="auto",
        description=(
            "Method used by base estimators: 'predict_proba', 'decision_function', "
            "'predict', or 'auto'."
        ),
    )
    
    passthrough: bool = Field(
        default=False,
        description="Whether to pass the original features to the final estimator.",
    )
    
    verbose: int = Field(
        default=2,
        description="Verbosity level for training progress (0=silent, 1=minimal, 2=detailed).",
    )
    
    n_jobs: int = Field(
        default=-1,
        description="Number of jobs to run in parallel. -1 means using all processors.",
    )


class StackingModels(BaseModels):
    """A wrapper for scikit-learn StackingClassifier.
    
    This class implements stacking ensemble learning, which combines multiple
    classification models via a meta-classifier. The base-level models are trained
    on the full training set, then a meta-model is trained on their predictions.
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

    def __init__(self, config: StackingModelsConfig):
        """Initializes the stacking model with base and final estimators.
        
        Args:
            config: Configuration object with stacking model parameters.
        """
        super().__init__(config)
        
        # Build base estimators list
        estimators = []
        for base_est_config in config.base_estimators:
            name = base_est_config.get("name")
            model_type = base_est_config.get("model_type")
            params = base_est_config.get("params", {})
            
            if name is None or model_type is None:
                raise ValueError(
                    "Each base estimator must have 'name' and 'model_type' keys."
                )
            
            if model_type not in SKLEARN_ESTIMATORS:
                raise ValueError(
                    f"Model type '{model_type}' is not supported. "
                    f"Supported types: {list(SKLEARN_ESTIMATORS.keys())}"
                )
            
            estimator_class = SKLEARN_ESTIMATORS[model_type]
            
            # Add random_state if the estimator supports it
            estimator_params = params.copy()
            if "random_state" in estimator_class().get_params():
                estimator_params["random_state"] = config.random_seed
            
            estimator = estimator_class(**estimator_params)
            estimators.append((name, estimator))
        
        # Build final estimator
        final_estimator_class = SKLEARN_ESTIMATORS[config.final_estimator_type]
        final_params = config.final_estimator_params.copy()
        
        if "random_state" in final_estimator_class().get_params():
            final_params["random_state"] = config.random_seed
        
        final_estimator = final_estimator_class(**final_params)
        
        # Create the stacking classifier
        self.model = StackingClassifier(
            estimators=estimators,
            final_estimator=final_estimator,
            cv=config.cv,
            stack_method=config.stack_method,
            passthrough=config.passthrough,
            n_jobs=config.n_jobs,
            verbose=config.verbose,
        )

    def _ensure_dataframe(self, x: Any) -> Any:
        """
        Ensures input is in the correct format (DataFrame if possible).
        Preserves DataFrame structure to avoid feature name warnings.

        Args:
            x: Input data (can be DataFrame, Series, or array-like)

        Returns:
            The input data, converted to DataFrame if it was originally a DataFrame
        """
        if isinstance(x, pd.DataFrame):
            return x
        elif isinstance(x, pd.Series):
            return x.to_frame() if x.ndim == 1 else x
        elif isinstance(x, np.ndarray) and hasattr(self, "_feature_names"):
            # If we stored feature names during fit, recreate DataFrame
            return pd.DataFrame(x, columns=self._feature_names)
        return x

    def fit(self, x: Any, y: Any = None, **kwargs):
        """Trains the stacking model on the given data.
        
        Args:
            x: Training features
            y: Training labels
            **kwargs: Additional arguments passed to the fit method
            
        Returns:
            self: The fitted model
        """
        # Store feature names if x is a DataFrame
        if isinstance(x, pd.DataFrame):
            self._feature_names = x.columns.tolist()

        print(f"\n[StackingModels] Training {len(self.config.base_estimators)} base estimators...")
        print(f"[StackingModels] Using {self.config.cv}-fold cross-validation")
        print(f"[StackingModels] Parallel jobs: {self.config.n_jobs} ({'all cores' if self.config.n_jobs == -1 else 'cores'})")
        print(f"[StackingModels] Note: Scikit-learn models run on CPU only (no GPU support)\n")
        
        return self.model.fit(x, y, **kwargs)

    def predict(self, x: Any) -> Any:
        """Makes predictions using the stacking model.
        
        Args:
            x: Input features
            
        Returns:
            Predicted class labels
        """
        # Ensure consistent format with training data
        x = self._ensure_dataframe(x)
        return self.model.predict(x)

    def predict_proba(self, x: Any) -> np.ndarray:
        """Predicts class probabilities using the stacking model.
        
        Args:
            x: Input features
            
        Returns:
            Predicted class probabilities
        """
        x = self._ensure_dataframe(x)
        return self.model.predict_proba(x)

    def evaluate(self, x: Any, y: Any, metrics: List[Callable]):
        """
        Evaluates the stacking model using a provided list of metric functions.
        
        Args:
            x: Test features
            y: True labels
            metrics: List of metric functions to compute
            
        Returns:
            Dictionary with metric names as keys and computed values
        """
        results: Dict[str, float | None] = {}

        # Ensure consistent format
        x = self._ensure_dataframe(x)

        # Get standard class predictions first
        predictions = self.predict(x)

        # Get probability predictions
        y_scores = self.predict_proba(x)

        for metric_func in metrics:
            if metric_func not in self.SUPPORTED_METRICS:
                raise ValueError(
                    f"Metric '{metric_func.__name__}' is not a supported metric."
                )

            metric_name = metric_func.__name__

            if (
                "roc_auc_score" in metric_name
                or "average_precision_score" in metric_name
            ):
                # Use probability scores for these metrics
                if y_scores.shape[1] == 2:  # Binary case
                    results[metric_name] = metric_func(
                        y_true=y, y_pred=y_scores[:, 1]
                    )
                else:  # Multiclass case
                    results[metric_name] = metric_func(
                        y_true=y, y_pred=y_scores, multi_class="ovr"
                    )
            else:
                # For all other metrics, pass the standard class predictions
                results[metric_name] = metric_func(y_true=y, y_pred=predictions)

        return results

    def get_params(self, deep: bool = True) -> Dict[str, Any]:
        """Gets the model's parameters.
        
        Args:
            deep: If True, returns parameters of sub-estimators as well
            
        Returns:
            Dictionary of parameters
        """
        return self.model.get_params(deep=deep)

    def set_params(self, **params: Any) -> "StackingModels":
        """Sets the model's parameters.
        
        Args:
            **params: Parameters to set
            
        Returns:
            self: The model instance
        """
        self.model.set_params(**params)
        return self
    
    def get_base_estimators(self) -> List[tuple]:
        """Returns the list of base estimators.
        
        Returns:
            List of (name, estimator) tuples
        """
        return self.model.estimators
    
    def get_final_estimator(self):
        """Returns the final estimator (meta-learner).
        
        Returns:
            The fitted final estimator
        """
        return self.model.final_estimator_
