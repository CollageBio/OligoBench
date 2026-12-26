"""Load a consistent set of UTF-8 prompt sources for one experiment run."""

from pathlib import Path

PROMPT_DIR = Path(__file__).resolve().parents[1] / "prompts"


def load_prompt_files() -> dict[str, str]:
    """Preserve whitespace including line endings and absent final newlines."""
    files = {}
    for path in sorted(PROMPT_DIR.glob("*/*.md")):
        name = path.relative_to(PROMPT_DIR).with_suffix("").as_posix()
        files[name] = path.read_bytes().decode("utf-8")
    return files


# Constants exposed to existing callers and the prompt inspection script.
# The experiment runner loads a fresh copy at the start of each run.
DEFAULT_FILES = load_prompt_files()
