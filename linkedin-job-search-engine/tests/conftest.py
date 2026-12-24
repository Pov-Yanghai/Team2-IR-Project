"""Shared fixtures: a tiny in-memory collection (test data only, not the Kaggle dataset)."""
import pandas as pd
import pytest

from src.indexing.index_builder import IndexBuilder
from src.retrieval.search_engine import SearchEngine

DOCS = [
    dict(job_id=1, title="Data Analyst", skills="SQL|Python|Data Analysis", company_name="Acme Corp",
         location="Chicago, IL", description="Analyze business data with SQL and Python. Remote friendly.",
         listed_date="2024-03-01"),
    dict(job_id=2, title="Software Engineer", skills="Java|Python", company_name="Globex",
         location="Austin, TX", description="Build backend services in Java. Python is a plus.",
         listed_date="2024-03-05"),
    dict(job_id=3, title="Software Engineer Intern", skills="Python", company_name="Initech",
         location="Austin, TX", description="Internship supporting the engineering team with Python scripts.",
         listed_date="2024-03-03"),
    dict(job_id=4, title="Registered Nurse", skills="Patient Care|Nursing", company_name="City Hospital",
         location="Chicago, IL", description="Provide patient care in the emergency department.",
         listed_date="2024-02-20"),
    dict(job_id=5, title="Marketing Manager", skills="SEO|Social Media", company_name="Brandly",
         location="Los Angeles, CA", description="Lead marketing campaigns and manage the data analyst team.",
         listed_date="2024-03-02"),
    dict(job_id=6, title="Accountant", skills="Accounting|Excel", company_name="Ledger LLC",
         location="New York, NY", description="Prepare financial reports and reconcile accounts.",
         listed_date="2024-01-15"),
]


@pytest.fixture(scope="session")
def docs_df():
    return pd.DataFrame(DOCS)


@pytest.fixture(scope="session")
def index(docs_df):
    return IndexBuilder().build_from_dataframe(docs_df)


@pytest.fixture(scope="session")
def engine(index):
    return SearchEngine(index)
