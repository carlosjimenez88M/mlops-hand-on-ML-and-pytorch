"""Shared preprocessing definitions imported by both training and serving."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import NotFittedError
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

NUMERIC_FEATURES: list[str] = [
    "longitude",
    "latitude",
    "housing_median_age",
    "total_rooms",
    "total_bedrooms",
    "population",
    "households",
    "median_income",
]

CATEGORICAL_FEATURES: list[str] = ["ocean_proximity"]

GEO_FEATURES: list[str] = ["latitude", "longitude"]

RAW_REQUIRED_FEATURES: list[str] = [*NUMERIC_FEATURES, *CATEGORICAL_FEATURES]


class ClusterSimilarity(BaseEstimator, TransformerMixin):
    """Custom transformer for geographical clustering."""

    def __init__(
        self,
        n_clusters: int = 10,
        gamma: float = 1.0,
        random_state: int | None = None,
        init: str = "random",
    ):
        self.n_clusters = n_clusters
        self.gamma = gamma
        self.random_state = random_state
        self.init = init

    def fit(self, X: Any, y: Any = None, sample_weight: Any = None) -> ClusterSimilarity:
        # NOTE: `init="random"` avoids numerical issues observed with k-means++ on this stack.
        self.kmeans_ = KMeans(
            n_clusters=self.n_clusters,
            init=self.init,
            n_init=10,
            random_state=self.random_state,
        )
        self.kmeans_.fit(X, sample_weight=sample_weight)
        return self

    def transform(self, X: Any) -> np.ndarray:
        cluster_labels = self.kmeans_.predict(X)
        return np.expand_dims(cluster_labels, axis=1)

    def get_feature_names_out(self, names: Any = None) -> list[str]:
        return ["cluster_label"]


def build_preprocessing(
    num_attribs: Sequence[str] | None = None,
    cat_attribs: Sequence[str] | None = None,
    n_clusters: int = 10,
    gamma: float = 1.0,
    random_state: int | None = 42,
    kmeans_init: str = "random",
) -> ColumnTransformer:
    """Create the sklearn ColumnTransformer shared by training and serving."""
    num_cols = list(NUMERIC_FEATURES if num_attribs is None else num_attribs)
    cat_cols = list(CATEGORICAL_FEATURES if cat_attribs is None else cat_attribs)

    num_pipeline = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("standardize", StandardScaler()),
        ]
    )

    cat_pipeline = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        [
            ("num", num_pipeline, num_cols),
            ("cat", cat_pipeline, cat_cols),
            (
                "geo",
                ClusterSimilarity(
                    n_clusters=n_clusters,
                    gamma=gamma,
                    random_state=random_state,
                    init=kmeans_init,
                ),
                GEO_FEATURES,
            ),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")


def build_serving_pipeline(preprocessing: ColumnTransformer, model: Any) -> Pipeline:
    """Bundle a fitted preprocessing transformer and estimator into one artifact."""
    pipeline = Pipeline([("preprocessing", preprocessing), ("model", model)])
    return validate_serving_pipeline(pipeline)


def validate_serving_pipeline(artifact: Any) -> Pipeline:
    """Validate that a loaded serving artifact bundles fitted preprocessing and model."""
    if not isinstance(artifact, Pipeline):
        raise ValueError(
            "Loaded artifact is a bare estimator without bundled preprocessing "
            f"(got {type(artifact).__name__}). Re-register the model with Step 07 as a "
            "Pipeline([('preprocessing', ...), ('model', ...)])."
        )

    missing_steps = {"preprocessing", "model"} - set(artifact.named_steps)
    if missing_steps:
        raise ValueError(
            "Serving pipeline is missing required steps: "
            f"{sorted(missing_steps)}. Expected Pipeline([('preprocessing', ...), ('model', ...)])."
        )

    try:
        check_is_fitted(artifact.named_steps["preprocessing"])
        check_is_fitted(artifact.named_steps["model"])
    except NotFittedError as error:
        raise ValueError(f"Serving pipeline is not fitted: {error}") from error

    return artifact
