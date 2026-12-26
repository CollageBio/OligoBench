def compute_features(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Compute novel features for each record in the dataset.

    Args:
        df: The dataset as a pandas DataFrame. All original columns are available.

    Returns:
        features:      np.ndarray of shape (n_samples, n_features), dtype float32.
                       Must have exactly one row per row of df.
        feature_names: list[str] of length n_features — descriptive names for
                       each feature column.
    """