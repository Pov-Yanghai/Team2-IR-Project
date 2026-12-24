"""Read and safely update the CSV used by the human relevance annotation workflow."""
import csv
import os
import tempfile
import threading
from pathlib import Path

REQUIRED_COLUMNS = ("query_id", "query_text", "job_id", "title", "company_name",
                   "location", "employment_type", "description_excerpt", "relevance")
_write_lock = threading.Lock()


class AnnotationFileError(ValueError):
    """The annotation sheet is malformed or contains an invalid judgment."""


def parse_grade(value, row_number=None):
    value = str(value or "").strip()
    if not value:
        return None
    if value not in {"0", "1", "2"}:
        where = f" on row {row_number}" if row_number is not None else ""
        raise AnnotationFileError(f"Relevance{where} must be blank or exactly 0, 1, or 2; got {value!r}.")
    return int(value)


def _parse_job_id(value, row_number):
    try:
        parsed = int(str(value).strip())
    except (TypeError, ValueError):
        raise AnnotationFileError(f"job_id on row {row_number} must be an integer; got {value!r}.") from None
    if parsed < 0 or str(parsed) != str(value).strip():
        raise AnnotationFileError(f"job_id on row {row_number} must be a non-negative integer; got {value!r}.")
    return parsed


def read_pool(path, query_ids=None, valid_job_ids=None, allowed_pairs=None, query_texts=None):
    """Read an annotation pool and validate its schema, identifiers, pairs, and grades."""
    path = Path(path)
    if not path.is_file():
        raise AnnotationFileError(f"Annotation pool not found: {path}. Build it with scripts/run_evaluation.py --build-pool.")
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None:
            raise AnnotationFileError("The annotation CSV is empty and has no header row.")
        missing = [column for column in REQUIRED_COLUMNS if column not in reader.fieldnames]
        if missing:
            raise AnnotationFileError(f"Annotation CSV is missing required columns: {', '.join(missing)}.")
        rows = []
        seen_pairs = set()
        query_ids = set(map(str, query_ids)) if query_ids is not None else None
        query_texts = {str(key): str(value) for key, value in query_texts.items()} if query_texts is not None else None
        valid_job_ids = set(map(int, valid_job_ids)) if valid_job_ids is not None else None
        if allowed_pairs is not None:
            try:
                allowed_pairs = {(str(query_id).strip(), int(job_id)) for query_id, job_id in allowed_pairs}
            except (TypeError, ValueError):
                raise AnnotationFileError("The pool source map contains an invalid query/job pair.") from None
        for line_number, row in enumerate(reader, start=2):
            query_id = (row.get("query_id") or "").strip()
            if not query_id:
                raise AnnotationFileError(f"query_id on row {line_number} is blank.")
            if query_ids is not None and query_id not in query_ids:
                raise AnnotationFileError(f"Unknown query_id {query_id!r} on row {line_number}.")
            if query_texts is not None and (row.get("query_text") or "").strip() != query_texts.get(query_id):
                raise AnnotationFileError(f"query_text on row {line_number} does not match query_id {query_id}.")
            job_id = _parse_job_id(row.get("job_id"), line_number)
            if valid_job_ids is not None and job_id not in valid_job_ids:
                raise AnnotationFileError(f"job_id {job_id} on row {line_number} does not exist in the jobs database.")
            pair = (query_id, job_id)
            if pair in seen_pairs:
                raise AnnotationFileError(f"Duplicate query/job pair {query_id}/{job_id} in annotation CSV.")
            if allowed_pairs is not None and pair not in allowed_pairs:
                raise AnnotationFileError(f"Query/job pair {query_id}/{job_id} is not in the generated annotation pool.")
            seen_pairs.add(pair)
            row["query_id"] = query_id
            row["job_id"] = str(job_id)
            grade = parse_grade(row.get("relevance"), line_number)
            row["relevance"] = "" if grade is None else str(grade)
            rows.append(row)
    return list(reader.fieldnames), rows


def update_grade(path, query_id, job_id, grade):
    """Persist one human-selected grade by atomically replacing the annotation CSV."""
    grade = parse_grade(grade)
    if grade is None:
        raise AnnotationFileError("Choose a relevance grade before saving.")
    query_id, job_id = str(query_id).strip(), str(_parse_job_id(job_id, "submitted"))
    path = Path(path)
    with _write_lock:
        headers, rows = read_pool(path)
        matches = [row for row in rows if row["query_id"] == query_id and row["job_id"] == job_id]
        if not matches:
            raise AnnotationFileError(f"Query/job pair {query_id}/{job_id} is not in the annotation pool.")
        matches[0]["relevance"] = str(grade)
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", dir=path.parent,
                                             prefix=f"{path.name}.", suffix=".tmp", delete=False) as target:
                temporary_path = Path(target.name)
                writer = csv.DictWriter(target, fieldnames=headers, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(rows)
            os.replace(temporary_path, path)
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()
    return sum(bool(row["relevance"]) for row in rows), len(rows)