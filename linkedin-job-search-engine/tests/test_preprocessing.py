from src.data_processing.cleaner import clean_text, derive_work_arrangement, normalize_employment_type
from src.preprocessing import analyze_field, analyze_skills, analyze_text, query_tokens
from src.preprocessing.normalizer import normalize_text
from src.preprocessing.skill_extractor import extract_skills
from src.preprocessing.stemmer import stem_token
from src.preprocessing.stopwords import STOPWORDS
from src.preprocessing.tokenizer import tokenize


def test_normalize_text():
    assert normalize_text("  Café\u00a0 MANAGER\u2013Lead ") == "cafe manager-lead"
    assert normalize_text(None) == ""
    assert normalize_text(float("nan")) == ""


def test_tokenizer_preserves_technical_tokens():
    tokens = tokenize("C++ and C# devs, .NET, Node.js; 5+ years")
    for expected in ("c++", "c#", ".net", "node.js", "5+"):
        assert expected in tokens


def test_tokenizer_splits_hyphens_and_lowercases():
    assert tokenize("Full-Time ENGINEER") == ["full", "time", "engineer"]


def test_stopwords_keep_it():
    assert "the" in STOPWORDS and "it" not in STOPWORDS
    assert "it" in query_tokens("IT support in Chicago")
    assert "in" not in query_tokens("IT support in Chicago")


def test_stemming():
    assert stem_token("developers") == "develop"
    assert stem_token("analysts") == "analyst"
    assert stem_token("c++") == "c++"  # technical tokens are untouched


def test_field_specific_analysis():
    assert analyze_text("Managing analysts") == ["manag", "analyst"]
    assert analyze_field("location", "New York, NY") == ["new", "york", "ny"]
    assert analyze_field("company", "The Angeles Group") == ["the", "angeles", "group", "angel"]


def test_skills_analysis_adds_phrase_tokens():
    tokens = analyze_skills("Project Management|Python")
    assert "project_management" in tokens and "python" in tokens and "manag" in tokens


def test_skill_extraction():
    found = extract_skills("Requires Python, SQL and project management experience; C++ a plus")
    assert {"Python", "SQL", "Project Management", "C++"} <= set(found)
    assert extract_skills("We value teamwork") == []


def test_clean_text_removes_html():
    assert clean_text("<p>Hello&nbsp;<b>World</b></p><br/>Next &amp; last") == "Hello World Next & last"
    assert clean_text(None) == ""


def test_employment_type_and_arrangement():
    assert normalize_employment_type("FULL_TIME") == "Full-time"
    assert normalize_employment_type(None) == "Unspecified"
    assert derive_work_arrangement(1.0, "Analyst", "") == "Remote"
    assert derive_work_arrangement(None, "Analyst", "This is a hybrid role in Boston") == "Hybrid"
    assert derive_work_arrangement(None, "Remote Analyst", "") == "Remote"
    assert derive_work_arrangement(None, "Analyst", "On site only; not a remote position") == "Unspecified"
