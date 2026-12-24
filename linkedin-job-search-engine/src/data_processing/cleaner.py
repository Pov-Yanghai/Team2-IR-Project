"""Text cleaning, metadata normalisation and record validation."""
import html
import re
import unicodedata

import numpy as np
import pandas as pd

from src.data_processing import FINAL_COLUMNS
from src.utils.logger import get_logger

log = get_logger(__name__)

_BLOCK_TAGS = re.compile(r"(?i)<\s*(br|/p|/div|/li|/h[1-6]|/tr)\s*/?>")
_TAGS = re.compile(r"<[^>]+>")
_WS = re.compile(r"\s+")

EMPLOYMENT_MAP = {
    "full time": "Full-time", "part time": "Part-time", "contract": "Contract",
    "temporary": "Temporary", "internship": "Internship", "volunteer": "Volunteer", "other": "Other",
}
_REMOTE_TEXT = re.compile(
    r"(?<!non-)(?<!not )(?<!not a )\b(fully remote|100% remote|remote[- ](?:position|role|work|job|opportunity|based|first)|"
    r"work(?:ing)? remotely|work from home|telecommut\w*|this is a remote)\b", re.I)
_HYBRID_TEXT = re.compile(r"\bhybrid\b(?! car| vehicle)", re.I)


def clean_text(value):
    """Strip HTML tags/entities, normalise Unicode (NFKC) and collapse whitespace."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    text = html.unescape(str(value))
    text = _BLOCK_TAGS.sub(" ", text)
    text = _TAGS.sub(" ", text)
    text = unicodedata.normalize("NFKC", text)
    return _WS.sub(" ", text).strip()


def normalize_employment_type(value):
    if value is None or (isinstance(value, float) and np.isnan(value)) or not str(value).strip():
        return "Unspecified"
    key = re.sub(r"[_\-]+", " ", str(value).strip().lower())
    return EMPLOYMENT_MAP.get(key, str(value).strip().title())


def derive_work_arrangement(remote_allowed, title, description):
    """Rule-based (derived) label: Remote, Hybrid or Unspecified."""
    title, description = title or "", description or ""
    remote_flag = False
    try:
        remote_flag = float(remote_allowed) == 1.0
    except (TypeError, ValueError):
        pass
    if _HYBRID_TEXT.search(title) or (_HYBRID_TEXT.search(description) and not remote_flag):
        return "Hybrid"
    if remote_flag or re.search(r"\bremote\b", title, re.I) or _REMOTE_TEXT.search(description):
        return "Remote"
    return "Unspecified"


def parse_listed_dates(series):
    """Convert epoch (ms or s) or date strings into ISO dates ('' when unknown)."""
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().sum() >= series.notna().sum() * 0.5 and numeric.notna().any():
        unit = "ms" if numeric.dropna().median() > 1e11 else "s"
        dates = pd.to_datetime(numeric, unit=unit, errors="coerce")
    else:
        dates = pd.to_datetime(series, errors="coerce")
    return dates.dt.strftime("%Y-%m-%d").fillna("")


def _col(df, name, default=None):
    return df[name] if name in df else pd.Series([default] * len(df), index=df.index)


def clean_postings(df):
    """Clean the joined postings; returns (clean_df with the final schema + skills_desc, report)."""
    report = {"rows_loaded": len(df)}
    df = df.copy()
    df["job_id"] = pd.to_numeric(df["job_id"], errors="coerce")
    df = df.dropna(subset=["job_id"])
    df["job_id"] = df["job_id"].astype("int64")

    for col in ("title", "description", "company_name", "location", "skills_desc"):
        df[col] = _col(df, col, "").map(clean_text)

    invalid = (df["title"] == "") | (df["description"] == "")
    report["rows_removed_missing_title_or_description"] = int(invalid.sum())
    df = df[~invalid].copy()

    work_type = _col(df, "formatted_work_type").where(_col(df, "formatted_work_type").notna(), _col(df, "work_type"))
    df["employment_type"] = work_type.map(normalize_employment_type)
    exp = _col(df, "formatted_experience_level")
    df["experience_level"] = exp.where(exp.notna(), "Unspecified").astype(str).str.strip()
    remote = _col(df, "remote_allowed")
    df["work_arrangement"] = [derive_work_arrangement(r, t, d) for r, t, d in zip(remote, df["title"], df["description"])]

    listed = _col(df, "listed_time")
    if listed.isna().all():
        listed = _col(df, "original_listed_time")
    df["listed_date"] = parse_listed_dates(listed)

    df["min_salary"] = pd.to_numeric(_col(df, "min_salary"), errors="coerce")
    df["max_salary"] = pd.to_numeric(_col(df, "max_salary"), errors="coerce")
    med = pd.to_numeric(_col(df, "med_salary"), errors="coerce")
    df["min_salary"] = df["min_salary"].fillna(med)
    df["max_salary"] = df["max_salary"].fillna(med)
    for col in ("pay_period", "currency", "job_posting_url", "application_url", "industries", "benefits"):
        df[col] = _col(df, col, "").fillna("").astype(str)

    log.info("Cleaning: %d -> %d rows (%d invalid removed)", report["rows_loaded"], len(df),
             report["rows_removed_missing_title_or_description"])
    report["rows_after_cleaning"] = len(df)
    return df, report


def select_final_columns(df):
    for col in FINAL_COLUMNS:
        if col not in df:
            df[col] = ""
    return df[FINAL_COLUMNS].copy()
