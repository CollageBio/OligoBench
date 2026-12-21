
Alongside it, define a module-level dict `FEATURE_NOTES` with one entry per
feature name:

    FEATURE_NOTES = {
        "<feature_name>": {
            "what":       "<one sentence: what this feature measures>",
            "why":        "<one sentence: why you chose it, i.e. why you expect
                            it to carry signal>",
            "confidence": <integer 0-100: how confident you are in this feature>,
        },
        ...
    }

It must have exactly one entry per name in feature_names — no missing keys, no
keys that are not feature names. Build it in a loop if you generate a family of
features programmatically. Keep "what" and "why" to one sentence each, and vary
"confidence" to reflect real differences between your features rather than
assigning them all the same number.
