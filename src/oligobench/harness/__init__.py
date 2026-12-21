"""Shared experiment machinery, below the OligoBench experiments themselves.

    benchmarks          the featurisers and OligoGym's per-dataset winning
                        configurations (`BEST_CONFIGS`, `FEAT_CONFIGS`)
    oligogym_reference  the published OligoGym numbers, read from their released
                        results file rather than transcribed from their tables
    prompts             every prompt the feature-discovery arm sends, and the
                        composition rules that build one from task text plus
                        addenda
    llm_designer        the model call (via hopper), the import allowlist the
                        generated script is parsed against, and the retry loop
    manager             per-experiment directories: generated script, prompt
                        payload, features, notes, results
    types               the experiment-type registry `manager.create` validates
                        against
    paperclip_mcp       optional literature access over MCP; off by default and
                        not used by any reported result

Nothing is imported eagerly: `llm_designer` pulls hopper and `manager` pulls
numpy, and a caller that only wants `benchmarks.featurize` should pay for
neither.
"""
