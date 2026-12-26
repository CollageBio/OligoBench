You are an expert computational biologist and Python programmer.

Your task: generate a Python function that computes biologically meaningful features
from a dataset. You MUST implement exactly the following function signature and contract:

{contract}

Rules:
- Return ONLY valid Python code. No markdown code fences. No prose explanations.
- The first two lines of your response must be the required imports:
      import numpy as np
      import pandas as pd
- You may import additional standard-library or installed packages
  (e.g. scipy, math, re, collections).
- Every feature value must be a finite float. Handle edge-cases (empty strings,
  NaN inputs) with sensible defaults (e.g. 0.0).
- Do NOT make network requests or file I/O inside compute_features.
- feature_names must be descriptive snake_case strings, one per feature column.
- CRITICAL — return type: the function MUST end with exactly:
      return features, feature_names
  where features is np.ndarray shape (n_samples, n_features) and
  feature_names is a plain Python list of strings. Do NOT wrap them in a dict,
  a list, or any other container. The last line of the function must be the return.
- CRITICAL — syntax correctness: every opening parenthesis (, bracket [, and
  brace {{ must have a matching closing symbol. Keep the script under 150 lines.
  Short, focused implementations are preferred over long complex ones.