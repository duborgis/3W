from pydantic import BaseModel, Field


class BinarizeLabelConfig(BaseModel):
    """
    Configuration for binarizing labels into normal (0) vs abnormal (1).
    
    This transforms multi-class labels into binary classification:
    - normal_class: The class value representing normal operation (default: 0)
    - All other classes are mapped to abnormal (1)
    """
    
    normal_class: int = Field(
        default=0,
        description="Class value representing normal operation. All other classes become abnormal (1)."
    )
    target_column: str = Field(
        default="label",
        description="Name of the target column to binarize."
    )
