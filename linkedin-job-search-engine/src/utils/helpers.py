def as_dicts(rows):
	return [dict(row) if not isinstance(row, dict) else row for row in rows]

def safe_float(value, default=0.0):
	try: return float(value)
	except (TypeError, ValueError): return default
