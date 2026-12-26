Small interfering RNAs (siRNAs) are short double-stranded RNA duplexes that
reduce the amount of protein a cell makes from a particular gene. How well a
given siRNA does this varies widely between designs, and predicting it from the
molecule and its target is an open problem.

You are given a dataset of siRNAs, each with a measured knockdown value. For
each one you have the duplex itself and the complete reference transcript of the
gene it targets -- the whole sequence, exactly as it appears in the reference,
with nothing extracted, marked out or precomputed for you. The dataset
description that follows lists every available column, what it holds, and a real
example. Use those column names exactly, and assume no column it does not list.

Your task is to decide what to measure about these molecules and their targets,
and to implement it. What is worth computing, from which parts of what you are
given, is yours to work out and is the substance of the task.
