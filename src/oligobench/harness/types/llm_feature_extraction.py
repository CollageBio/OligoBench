"""LLM Feature Extraction experiment type.

Pipeline:
  1. design_features   — LLM writes compute_features(df)
  2. run_feature_script — execute the script on the dataset
  3. cross_validate    — k-fold CV evaluation

The steps below are a declaration, recorded into each experiment's config.json
so a run states the shape of the pipeline that produced it. Driving them is
`llm_design`'s job, not a registry's: it calls the manager directly, in this
order, for every (dataset, model) cell.
"""

from oligobench.harness.types import register_type
from oligobench.harness.types.base import ExperimentType, StepSpec


@register_type
class LLMFeatureExtraction(ExperimentType):
    name = "llm_feature_extraction"
    description = (
        "An LLM designs a compute_features(df) function based on a biology-informed "
        "prompt. The script is executed on the dataset and evaluated via cross-validation."
    )
    steps = [
        StepSpec(
            name="design_features",
            description="Ask an LLM to write a compute_features(df) Python function.",
            params={
                "prompt": {
                    "type": "str",
                    "description": "Biology-informed instructions for the LLM feature designer.",
                },
                "llm_provider": {
                    "type": "str",
                    "default": "anthropic",
                    "description": "LLM provider: 'anthropic' | 'openai' | 'gemini'.",
                },
                "llm_model": {
                    "type": "str",
                    "default": "",
                    "description": "Model override (defaults to best model per provider).",
                },
            },
        ),
        StepSpec(
            name="run_feature_script",
            description="Execute the LLM-generated script on the dataset; saves features.npy.",
            params={},
        ),
        StepSpec(
            name="cross_validate",
            description="Run k-fold cross-validation on the computed features.",
            params={
                "target_column": {
                    "type": "str",
                    "default": "y",
                    "description": "Column name of the prediction target.",
                },
                "model_type": {
                    "type": "str",
                    "default": "LinearModel",
                    "description": "Model from MODEL_REGISTRY (e.g. 'LinearModel', 'RandomForestModel').",
                },
                "task": {
                    "type": "str",
                    "default": "regression",
                    "description": "'regression' or 'classification'.",
                },
                "cv_folds": {
                    "type": "int",
                    "default": 5,
                    "description": "Number of cross-validation folds.",
                },
                "baseline_featurizer_id": {
                    "type": "str",
                    "default": "",
                    "description": (
                        "Optional featurizer_id from featurize_dataset(). "
                        "If given, baseline features are prepended to LLM features."
                    ),
                },
            },
        ),
    ]
