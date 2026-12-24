"""Join the auxiliary tables to the postings and attach extracted skills."""
import pandas as pd

from src.preprocessing.skill_extractor import extract_skills
from src.preprocessing import SKILL_SEPARATOR


def _aggregate(df, key, value, sep=SKILL_SEPARATOR):
    """Collapse a many-rows-per-key table to one '|'-joined string per key."""
    df = df[[key, value]].dropna()
    return df.groupby(key)[value].apply(lambda s: sep.join(dict.fromkeys(map(str, s))))


def join_tables(tables):
    """Join skills, industries, benefits and companies onto the postings table.

    Returns (joined_dataframe, report) where report counts keys that could not be matched.
    """
    postings = tables["postings"].copy()
    report = {"postings": len(postings)}
    ids = postings["job_id"]

    skills = tables.get("job_skills")
    if skills is not None:
        mapping = tables.get("skills_map")
        if mapping is not None and "skill_abr" in mapping:
            skills = skills.merge(mapping[["skill_abr", "skill_name"]], on="skill_abr", how="left")
            skills["skill_name"] = skills["skill_name"].fillna(skills["skill_abr"])
        else:
            skills = skills.assign(skill_name=skills["skill_abr"])
        agg = _aggregate(skills, "job_id", "skill_name")
        postings["skill_labels"] = postings["job_id"].map(agg)
        report["job_skills_unmatched"] = int((~skills["job_id"].isin(ids)).sum())

    industries = tables.get("job_industries")
    if industries is not None:
        mapping = tables.get("industries_map")
        if mapping is not None and "industry_id" in mapping:
            industries = industries.merge(mapping[["industry_id", "industry_name"]], on="industry_id", how="left")
            industries["industry_name"] = industries["industry_name"].fillna(industries["industry_id"].astype(str))
        else:
            industries = industries.assign(industry_name=industries["industry_id"].astype(str))
        postings["industries"] = postings["job_id"].map(_aggregate(industries, "job_id", "industry_name"))
        report["job_industries_unmatched"] = int((~industries["job_id"].isin(ids)).sum())

    benefits = tables.get("benefits")
    if benefits is not None and "type" in benefits:
        postings["benefits"] = postings["job_id"].map(_aggregate(benefits, "job_id", "type"))
        report["benefits_unmatched"] = int((~benefits["job_id"].isin(ids)).sum())

    companies = tables.get("companies")
    if companies is not None and "company_id" in companies and "company_id" in postings:
        keep = [c for c in ("company_id", "name", "company_size", "country") if c in companies.columns]
        comp = companies[keep].drop_duplicates("company_id").rename(
            columns={"name": "company_profile_name", "country": "company_country"})
        before = len(postings)
        postings = postings.merge(comp, on="company_id", how="left")
        assert len(postings) == before
        if "company_name" not in postings:
            postings["company_name"] = None
        if "company_profile_name" in postings:
            postings["company_name"] = postings["company_name"].fillna(postings["company_profile_name"])
        report["postings_without_company_match"] = int(postings.get("company_profile_name", pd.Series(dtype=object)).isna().sum())
    return postings, report


def attach_skills(df):
    """Create the final 'skills' column: mapped labels + skills extracted from skills_desc/description."""
    labels = df["skill_labels"] if "skill_labels" in df else pd.Series([None] * len(df), index=df.index)
    skills_desc = df["skills_desc"] if "skills_desc" in df else pd.Series([""] * len(df), index=df.index)
    out = []
    for lab, sd, desc in zip(labels, skills_desc, df["description"]):
        names = [] if pd.isna(lab) else str(lab).split(SKILL_SEPARATOR)
        names += extract_skills(f"{'' if pd.isna(sd) else sd} {desc}")
        seen, unique = set(), []
        for name in names:
            key = name.strip().lower()
            if key and key not in seen:
                seen.add(key)
                unique.append(name.strip())
        out.append(SKILL_SEPARATOR.join(unique))
    df = df.copy()
    df["skills"] = out
    return df
