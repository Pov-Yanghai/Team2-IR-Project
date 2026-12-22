import pandas as pd

def clean_dataframe(frame):
	cleaned = frame.copy()
	cleaned.columns = [str(column).strip() for column in cleaned.columns]
	for column in cleaned.select_dtypes(include="object").columns:
		cleaned[column] = cleaned[column].fillna("").astype(str).str.strip()
	return cleaned.dropna(how="all").reset_index(drop=True)
