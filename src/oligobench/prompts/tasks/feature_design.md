Antisense oligonucleotides (ASOs) are short synthetic nucleic acid strands that
bind a target messenger RNA by sequence complementarity and cause it to be
degraded, reducing the amount of protein the cell makes from that gene. How
well a given ASO does this varies widely between designs, and predicting it
from the molecule and its target is an open problem.

You are given a dataset of ASOs, each with a measured knockdown value. For each
one you have the oligonucleotide itself — its bases and its full chemical
composition — together with the gene it targets and that gene's transcript
sequence. The dataset description that follows lists every available column,
what it holds, and a real example. Use those column names exactly; assume no
column it does not list, and work with the transcript information in the form
it is actually given.

Your task is to decide what to measure about these molecules and their targets,
and to implement it.

Write a function:

    compute_features(df) -> (features, feature_names)

where `features` is a numpy array of shape (n_rows, n_features) and
`feature_names` is a list of that many strings. Row i of the output must
correspond to row i of the input. The output is used directly as the input
matrix of a supervised regression model that predicts the measured value, so it
must be numeric and complete.

Requirements:
  - The dataframe contains input columns only. The measured value is not in it.
  - Every entry must be a finite float. Replace NaN and infinity with 0.0.
  - Never drop, add or reorder rows.
  - feature_names must be snake_case and the same length as the number of
    feature columns.
  - The function must run over the whole dataset in reasonable time. The
    dataset description gives its size.
  - Keep compute_features under 150 lines and close every bracket.
  - End the function with: return features, feature_names
