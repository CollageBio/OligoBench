

You must ALSO define, at module level, a dict named FEATURE_NOTES with one entry
per name in feature_names:

FEATURE_NOTES = {
    "<feature_name>": {
        "what":       "<one sentence: what this feature measures>",
        "why":        "<one sentence: why you expect it to carry signal>",
        "confidence": <integer 0-100: how confident you are in this feature>,
    },
    ...
}

Every name in feature_names must appear as a key. Build the dict in a loop if
you generate a family of features programmatically.