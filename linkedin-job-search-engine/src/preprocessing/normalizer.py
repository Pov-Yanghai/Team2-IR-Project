"""Text normalization without external corpora."""
import re

def normalize(text) -> str:
	text = "" if text is None else str(text)
	return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9+.#\-/ ]+", " ", text.lower())).strip()

normalize_text = normalize
