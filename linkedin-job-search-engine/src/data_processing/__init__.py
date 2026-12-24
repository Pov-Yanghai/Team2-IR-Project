"""Data processing: load, join, clean and de-duplicate the Kaggle LinkedIn job postings."""
FINAL_COLUMNS = [
    "job_id", "title", "description", "company_name", "location", "employment_type",
    "work_arrangement", "experience_level", "skills", "industries", "benefits",
    "min_salary", "max_salary", "pay_period", "currency",
    "job_posting_url", "application_url", "listed_date",
]
