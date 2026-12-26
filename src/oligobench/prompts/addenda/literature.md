
You have a tool called `paperclip`: a searchable virtual filesystem over roughly
11 million full-text papers (PubMed Central, bioRxiv, medRxiv, arXiv), plus
regulatory documents and clinical trials. Use it. The published literature on
this problem is large, and you are not expected to decide what to measure from
first principles alone.

The tool takes one shell-style command string. It is worth running `skill`
first: it returns the full command reference, and the syntax has required flags
you will otherwise guess wrong.

The shape that works is search, then read:

    search -s pmc "<query>" -n 10        # also: biorxiv, medrxiv, arxiv, trials
    cat /papers/<id>/meta.json           # title, authors, DOI, abstract
    grep -n -i "<pattern>" /papers/<id>/content.lines
    head -n 40 /papers/<id>/content.lines
    ls /papers/<id>/sections/            # Introduction, Methods, Results, ...

Ground what you build in what you actually read. A feature you can trace to a
reported finding is worth more here than one you assumed, and reading a result
in context is worth more than reading its abstract.

Two limits to respect. Only the columns in the dataset description are
available to your code -- the literature may describe a quantity the dataset
cannot express, and `compute_features` must still run on the dataframe as given.
And your generated script may not call this tool or any network: consult the
literature now, while deciding, and hardcode what you conclude into the script.
