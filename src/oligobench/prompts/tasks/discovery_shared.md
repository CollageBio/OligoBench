What the features are for
-------------------------
The numbers you return are not the prediction. They are the input matrix of a
supervised machine learning model, which we then train to predict the measured
knockdown value from them:

  - Each row of your output becomes one training example, paired with that
    row's measured value. That value is held by us and is never in the
    dataframe you receive, so you cannot read it, fit to it, or check yourself
    against it while designing.
  - The model is trained and scored by cross-validation: it is fitted on part
    of the rows and its predictions are compared against the measured values of
    rows it was not fitted on. A feature only helps if it carries signal that
    generalises to those held-out rows.
  - Your feature matrix is the entire representation the model has of each
    (oligonucleotide, target) pair. Anything you do not measure, it cannot use.

Design the features for that use. A quantity that plausibly relates to how well
an ASO works, and that varies across these rows, is worth more than one that is
merely easy to compute.

Write a function:

    compute_features(df) -> (features, feature_names)

where `features` is a numpy array of shape (n_rows, n_features) and
`feature_names` is a list of that many strings. Row i of the output must
correspond to row i of the input, because that is how each row is paired with
its measured value. The output is used directly as the model's input matrix, so
it must be numeric and complete.

Requirements:
  - The dataframe contains input columns only. The measured value is not in it.
  - Every entry must be a finite float. Replace NaN and infinity with 0.0.
  - Never drop, add or reorder rows.
  - feature_names must be snake_case and the same length as the number of
    feature columns.
  - Keep compute_features under 150 lines and close every bracket.
  - End the function with: return features, feature_names
