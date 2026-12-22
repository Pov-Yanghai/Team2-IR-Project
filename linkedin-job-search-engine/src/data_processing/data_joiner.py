import pandas as pd

def _aggregate(table, key, value, name):
	if table is None or key not in table or value not in table: return pd.DataFrame(columns=[key, name])
	return table.groupby(key, dropna=False)[value].apply(lambda values: ", ".join(sorted({str(value) for value in values if str(value) != "nan"}))).reset_index(name=name)

def join_job_tables(postings, tables):
	result = postings.copy()
	skills = tables.get("job_skills")
	skill_map = tables.get("skills")
	if skills is not None and skill_map is not None and "skill_abr" in skills and "skill_abr" in skill_map:
		skills = skills.merge(skill_map[["skill_abr", "skill_name"]], on="skill_abr", how="left")
		result = result.merge(_aggregate(skills, "job_id", "skill_name", "skills"), on="job_id", how="left")
	industries = tables.get("job_industries")
	industry_map = tables.get("industries")
	if industries is not None and industry_map is not None:
		industries = industries.merge(industry_map, on="industry_id", how="left")
		result = result.merge(_aggregate(industries, "job_id", "industry_name", "industries"), on="job_id", how="left")
	benefits = tables.get("benefits")
	result = result.merge(_aggregate(benefits, "job_id", "type", "benefits"), on="job_id", how="left")
	companies = tables.get("companies")
	if companies is not None and "company_id" in result and "company_id" in companies:
		result = result.merge(companies.add_prefix("company_").rename(columns={"company_company_id": "company_id"}), on="company_id", how="left", suffixes=("", "_company"))
	return result
