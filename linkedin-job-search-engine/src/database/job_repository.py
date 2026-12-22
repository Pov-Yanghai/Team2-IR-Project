import json
import pandas as pd
from .connection import initialize_schema

class JobRepository:
	def __init__(self, connection):
		self.connection = connection; initialize_schema(connection)
	def upsert_dataframe(self, frame):
		for _, row in frame.iterrows():
			data = {str(key): (None if pd.isna(value) else value) for key, value in row.to_dict().items()}
			self.connection.execute("INSERT OR REPLACE INTO jobs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", (str(data.get("job_id", "")), data.get("title", ""), data.get("company_name", ""), data.get("location", ""), data.get("description", ""), data.get("skills", data.get("skills_desc", "")), data.get("industries", ""), data.get("benefits", ""), json.dumps(data, default=str)))
		self.connection.commit()
	def get(self, job_id):
		row = self.connection.execute("SELECT * FROM jobs WHERE job_id = ?", (str(job_id),)).fetchone()
		return dict(row) if row else None
	def search(self, text="", limit=20):
		pattern = f"%{text}%"
		rows = self.connection.execute("SELECT * FROM jobs WHERE title LIKE ? OR description LIKE ? OR skills LIKE ? LIMIT ?", (pattern, pattern, pattern, limit)).fetchall()
		return [dict(row) for row in rows]
