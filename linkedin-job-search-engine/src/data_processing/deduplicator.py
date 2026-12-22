def deduplicate(frame, subset=None):
	subset = subset or (["job_id"] if "job_id" in frame.columns else None)
	return frame.drop_duplicates(subset=subset, keep="first").reset_index(drop=True)
