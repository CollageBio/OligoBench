
Requirements on your environment:
  - numpy, pandas, the Python standard library, and the ViennaRNA Python
    bindings (`import RNA`). No other third-party packages, no network access,
    no file I/O.

The ViennaRNA package is a library of RNA secondary-structure programs, and this
run makes it available to you. What follows is the whole of what is installed
here and what each part returns.

Deciding which of these programs to call, what to compute from what they return,
and how much of it to keep is part of the task set out above. Using none of them
is a permissible answer if that is your judgement.

This is a description of the tool and nothing more. Nothing below is ranked, no
part of it is suggested to you, and the order things appear in carries no
meaning.


Programs you can call:

{available}

Also in the package, but not callable here.

No Python binding, and no command-line binaries are installed:

{unbound}

Needs an input this dataset does not have, or produces no measurement:

{inapplicable}

Calls that are known to work, as a reference for the binding API. This
is not a shortlist and not a ranking -- it is every quantity we happen to
have written a call for, in no significant order. `win`, `site` and `aso`
below are just variable names for some RNA-alphabet string you supply; they
are not columns, and nothing here says which stretch of sequence to pass:

{examples}

You are not limited to these calls. Any quantity any listed program returns
is available to you, whether or not it appears above.

Naming: prefix every feature name so its origin can be recovered afterwards.

    <program>__<name>   a quantity one ViennaRNA program returns, prefixed with
                        that program lowercased -- rnafold__mfe,
                        rnaplfold__p_unpaired_site, rnaduplex__energy
    derived__<name>     computed FROM one or more ViennaRNA outputs, so no
                        single program owns it
    seq__<name>         computed from the dataframe columns alone, with no
                        ViennaRNA call anywhere in it

The distinction between `derived__` and `seq__` is the one that matters: it is
how we tell a feature that used ViennaRNA from one that did not. This is
bookkeeping only. It places no constraint on what you build, and no prefix is
preferred over any other.
