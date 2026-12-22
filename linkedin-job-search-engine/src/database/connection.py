import sqlite3
from pathlib import Path

def get_connection(path):
	Path(path).parent.mkdir(parents=True, exist_ok=True)
	connection = sqlite3.connect(path)
	connection.row_factory = sqlite3.Row
	return connection

def initialize_schema(connection):
	connection.execute("""CREATE TABLE IF NOT EXISTS jobs (job_id TEXT PRIMARY KEY, title TEXT, company_name TEXT, location TEXT, description TEXT, skills TEXT, industries TEXT, benefits TEXT, data_json TEXT NOT NULL)""")
	connection.commit()
