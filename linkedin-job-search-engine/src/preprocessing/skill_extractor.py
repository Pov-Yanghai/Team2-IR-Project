import re

def extract_skills(text, known_skills=None):
	value = "" if text is None else str(text).lower()
	if known_skills:
		return sorted({str(skill) for skill in known_skills if re.search(r"(?<!\w)" + re.escape(str(skill).lower()) + r"(?!\w)", value)})
	return sorted(set(re.findall(r"\b(?:python|java|sql|excel|aws|azure|docker|kubernetes|javascript|react|tensorflow|pandas|numpy)\b", value)))
