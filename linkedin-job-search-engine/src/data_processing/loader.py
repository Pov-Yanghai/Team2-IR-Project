from pathlib import Path
import pandas as pd

def load_csv(path, **kwargs):
	return pd.read_csv(path, **kwargs)

def load_raw_data(raw_dir):
	root = Path(raw_dir)
	result = {}
	for path in root.rglob("*.csv"):
		result[path.stem] = load_csv(path)
	return result
