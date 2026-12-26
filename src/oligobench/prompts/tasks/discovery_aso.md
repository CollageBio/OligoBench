Antisense oligonucleotides (ASOs) are short synthetic nucleic acid strands that
bind a target messenger RNA by sequence complementarity and cause it to be
degraded, reducing the amount of protein the cell makes from that gene. How
well a given ASO does this varies widely between designs, and predicting it
from the molecule and its target is an open problem.

You are given a dataset of ASOs, each with a measured knockdown value. For each
one you have the oligonucleotide itself and the complete reference transcript of
the gene it targets -- the whole sequence, exactly as it appears in the
reference, with nothing extracted, marked out or precomputed for you. The
dataset description that follows lists every available column, what it holds,
and a real example. Use those column names exactly, and assume no column it does
not list.

Your task is to decide what to measure about these molecules and their targets,
and to implement it. What is worth computing, from which parts of what you are
given, is yours to work out and is the substance of the task.

