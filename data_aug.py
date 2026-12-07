from __future__ import annotations

import ast
import logging
import os
import random
import re
import time
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests


TMDB_BASE_URL = "https://api.themoviedb.org/3"

REQUEST_TIMEOUT_SECONDS = 20
MAX_RETRIES = 5
BASE_BACKOFF_SECONDS = 1.0
REQUEST_PACING_SECONDS = 0.10
MAX_DISCOVER_PAGES = 500
MAX_CAST_MEMBERS = 10

TARGET_COUNT_PER_GENRE = 600
TARGET_GENRES = ["Action", "Comedy", "Romance", "Horror", "Animation", "Drama"]
TMDB_GENRE_IDS = {
	"Action": 28,
	"Comedy": 35,
	"Romance": 10749,
	"Horror": 27,
	"Animation": 16,
	"Drama": 18,
}

DATASET_COLUMNS = [
	"Film_title",
	"Release_year",
	"Director",
	"Cast",
	"Average_rating",
	"Owner_rating",
	"Genres",
	"Runtime",
	"Countries",
	"Original_language",
	"Spoken_languages",
	"Studios",
	"Watches",
	"source_list_tags",
	"source_list",
	"wiki_plot",
	"wikipedia_plot",
]

DEFAULT_SOURCE_LIST = "tmdb"
DEFAULT_SOURCE_LIST_TAG = "tmdb_discover"


def setup_logger() -> logging.Logger:
	logger = logging.getLogger("data_augmentation")
	if logger.handlers:
		return logger

	logger.setLevel(logging.INFO)
	handler = logging.StreamHandler()
	formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
	handler.setFormatter(formatter)
	logger.addHandler(handler)
	return logger


def load_env_file(project_root: Path) -> dict[str, str]:
	env_path = project_root / ".env"
	values: dict[str, str] = {}
	if not env_path.exists():
		return values

	for raw_line in env_path.read_text(encoding="utf-8").splitlines():
		line = raw_line.strip()
		if not line or line.startswith("#") or "=" not in line:
			continue
		key, value = line.split("=", 1)
		values[key.strip()] = value.strip().strip('"').strip("'")
	return values


def get_tmdb_bearer_token(project_root: Path) -> str:
	token = os.getenv("TMDB_BEARER_TOKEN", "").strip()
	if not token:
		env_values = load_env_file(project_root)
		token = env_values.get("TMDB_BEARER_TOKEN", "").strip()

	if not token or token == "your_tmdb_bearer_token_here":
		raise RuntimeError(
			"TMDB_BEARER_TOKEN is missing. Set it as environment variable or in .env file."
		)
	return token


def extract_first_genre(genre_str: Any) -> str | None:
	"""Extract first genre while handling list-like strings and comma-separated values."""
	if pd.isna(genre_str):
		return None

	try:
		if isinstance(genre_str, str) and genre_str.startswith("["):
			parsed = ast.literal_eval(genre_str)
			if isinstance(parsed, list) and parsed:
				return str(parsed[0]).strip() or None
	except (SyntaxError, ValueError):
		pass

	first = str(genre_str).split(",")[0].strip()
	return first or None


def safe_eval(value: Any) -> list[Any]:
	if pd.isna(value):
		return []
	try:
		parsed = ast.literal_eval(value) if isinstance(value, str) else value
		return parsed if isinstance(parsed, list) else []
	except (SyntaxError, ValueError, TypeError):
		return []


def parse_release_year(value: Any) -> int | None:
	if pd.isna(value):
		return None

	text = str(value).strip()
	if not text:
		return None

	match = re.search(r"(\d{4})", text)
	if not match:
		return None

	year = int(match.group(1))
	if year < 1800 or year > 2100:
		return None
	return year


def normalize_title(title: Any) -> str:
	raw = "" if pd.isna(title) else str(title)
	normalized = unicodedata.normalize("NFKD", raw)
	ascii_only = normalized.encode("ascii", "ignore").decode("ascii")
	lowered = ascii_only.casefold()
	lowered = re.sub(r"[^a-z0-9\s]", " ", lowered)
	lowered = re.sub(r"\s+", " ", lowered).strip()
	return lowered


def make_movie_key(title: Any, year: Any) -> tuple[str, int] | None:
	normalized_title = normalize_title(title)
	parsed_year = parse_release_year(year)
	if not normalized_title or parsed_year is None:
		return None
	return normalized_title, parsed_year


def list_to_repr(items: list[str]) -> str:
	cleaned: list[str] = []
	seen = set()
	for item in items:
		value = str(item).strip()
		if not value or value in seen:
			continue
		seen.add(value)
		cleaned.append(value)
	return repr(cleaned)


def load_dataset(input_csv: Path) -> pd.DataFrame:
	df = pd.read_csv(input_csv, encoding="utf-8")
	missing_columns = [col for col in DATASET_COLUMNS if col not in df.columns]
	if missing_columns:
		raise ValueError(f"Missing expected columns in input CSV: {missing_columns}")
	return df


def compute_primary_genre_counts(df: pd.DataFrame) -> dict[str, int]:
	tmp = df.copy()
	tmp["primary_genre"] = tmp["Genres"].apply(extract_first_genre)
	counts = tmp["primary_genre"].value_counts(dropna=True).to_dict()
	return {genre: int(counts.get(genre, 0)) for genre in TARGET_GENRES}


def compute_deficits(current_counts: dict[str, int]) -> dict[str, int]:
	deficits: dict[str, int] = {}
	for genre in TARGET_GENRES:
		current_count = current_counts.get(genre, 0)
		if current_count > TARGET_COUNT_PER_GENRE:
			raise ValueError(
				f"Genre '{genre}' already has {current_count} rows (> {TARGET_COUNT_PER_GENRE}). "
				"Cannot achieve exact target without downsampling existing data."
			)
		deficits[genre] = TARGET_COUNT_PER_GENRE - current_count
	return deficits


def compute_watches_medians(df: pd.DataFrame) -> dict[str, float]:
	tmp = df.copy()
	tmp["primary_genre"] = tmp["Genres"].apply(extract_first_genre)
	tmp["Watches_numeric"] = pd.to_numeric(tmp["Watches"], errors="coerce")

	global_median = float(tmp["Watches_numeric"].median(skipna=True))
	if np.isnan(global_median):
		global_median = 0.0

	medians = (
		tmp.groupby("primary_genre", dropna=True)["Watches_numeric"].median().to_dict()
	)
	result: dict[str, float] = {}
	for genre in TARGET_GENRES:
		value = medians.get(genre, np.nan)
		result[genre] = float(value) if not np.isnan(value) else global_median
	return result


def build_existing_keys(df: pd.DataFrame) -> set[tuple[str, int]]:
	keys: set[tuple[str, int]] = set()
	for row in df.itertuples(index=False):
		key = make_movie_key(getattr(row, "Film_title", None), getattr(row, "Release_year", None))
		if key is not None:
			keys.add(key)
	return keys


def request_json(
	session: requests.Session,
	url: str,
	logger: logging.Logger,
	*,
	headers: dict[str, str] | None = None,
	params: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
	for attempt in range(1, MAX_RETRIES + 1):
		try:
			response = session.get(
				url,
				headers=headers,
				params=params,
				timeout=REQUEST_TIMEOUT_SECONDS,
			)
			if response.status_code == 200:
				return response.json()

			is_retryable = response.status_code in {429, 500, 502, 503, 504}
			if not is_retryable:
				logger.warning(
					"HTTP %s for %s with params=%s",
					response.status_code,
					url,
					params,
				)
				return None

			retry_after = response.headers.get("Retry-After")
			wait_seconds = (
				float(retry_after)
				if retry_after and retry_after.isdigit()
				else BASE_BACKOFF_SECONDS * (2 ** (attempt - 1))
			)
			wait_seconds += random.uniform(0.05, 0.30)
			logger.warning(
				"Retryable HTTP %s (%s/%s) for %s. Waiting %.2fs",
				response.status_code,
				attempt,
				MAX_RETRIES,
				url,
				wait_seconds,
			)
			time.sleep(wait_seconds)
		except requests.RequestException as exc:
			wait_seconds = BASE_BACKOFF_SECONDS * (2 ** (attempt - 1)) + random.uniform(0.05, 0.30)
			logger.warning(
				"Request failed (%s/%s) for %s: %s. Waiting %.2fs",
				attempt,
				MAX_RETRIES,
				url,
				exc,
				wait_seconds,
			)
			time.sleep(wait_seconds)
		finally:
			time.sleep(REQUEST_PACING_SECONDS)

	logger.error("Request failed after %s retries for %s", MAX_RETRIES, url)
	return None


def discover_movies(
	session: requests.Session,
	token: str,
	genre_id: int,
	page: int,
	logger: logging.Logger,
) -> tuple[list[dict[str, Any]], int]:
	url = f"{TMDB_BASE_URL}/discover/movie"
	headers = {"accept": "application/json", "Authorization": f"Bearer {token}"}
	params = {
		"include_adult": "false",
		"include_video": "false",
		"language": "en-US",
		"page": page,
		"sort_by": "popularity.desc",
		"with_genres": str(genre_id),
	}

	payload = request_json(session, url, logger, headers=headers, params=params)
	if not payload:
		return [], 0

	return payload.get("results", []) or [], int(payload.get("total_pages", 0) or 0)


def fetch_movie_details_with_credits(
	session: requests.Session,
	token: str,
	movie_id: int,
	logger: logging.Logger,
) -> dict[str, Any] | None:
	headers = {"accept": "application/json", "Authorization": f"Bearer {token}"}

	details_url = f"{TMDB_BASE_URL}/movie/{movie_id}"
	details = request_json(
		session,
		details_url,
		logger,
		headers=headers,
		params={"append_to_response": "credits", "language": "en-US"},
	)
	if not details:
		return None

	if "credits" not in details or not isinstance(details.get("credits"), dict):
		credits_url = f"{TMDB_BASE_URL}/movie/{movie_id}/credits"
		credits = request_json(session, credits_url, logger, headers=headers, params=None)
		details["credits"] = credits if credits else {"cast": [], "crew": []}
	return details


def prioritize_genres(genre_names: list[str], target_genre: str) -> list[str]:
	cleaned = [name.strip() for name in genre_names if isinstance(name, str) and name.strip()]
	unique: list[str] = []
	seen = set()
	for item in cleaned:
		if item not in seen:
			seen.add(item)
			unique.append(item)

	if target_genre in unique:
		unique.remove(target_genre)
	unique.insert(0, target_genre)
	return unique


def map_tmdb_to_dataset_row(
	details: dict[str, Any],
	target_genre: str,
	watches_median: float,
) -> dict[str, Any] | None:
	title = (details.get("title") or details.get("original_title") or "").strip()
	release_year = parse_release_year(details.get("release_date"))
	if not title or release_year is None:
		return None

	genres = details.get("genres") or []
	genre_names = [str(item.get("name", "")).strip() for item in genres if isinstance(item, dict)]
	ordered_genres = prioritize_genres(genre_names, target_genre)

	credits = details.get("credits") or {}
	crew = credits.get("crew") or []
	cast = credits.get("cast") or []

	directors = [
		str(person.get("name", "")).strip()
		for person in crew
		if isinstance(person, dict) and str(person.get("job", "")).strip().lower() == "director"
	]

	cast_names = [
		str(person.get("name", "")).strip()
		for person in cast
		if isinstance(person, dict) and str(person.get("name", "")).strip()
	][:MAX_CAST_MEMBERS]

	countries = [
		str(item.get("name", "")).strip()
		for item in (details.get("production_countries") or [])
		if isinstance(item, dict) and str(item.get("name", "")).strip()
	]

	spoken_languages = [
		str(item.get("english_name") or item.get("name") or "").strip()
		for item in (details.get("spoken_languages") or [])
		if isinstance(item, dict)
	]

	studios = [
		str(item.get("name", "")).strip()
		for item in (details.get("production_companies") or [])
		if isinstance(item, dict) and str(item.get("name", "")).strip()
	]

	average_rating = pd.to_numeric(details.get("vote_average"), errors="coerce")
	runtime = pd.to_numeric(details.get("runtime"), errors="coerce")

	tmdb_overview = str(details.get("overview", "") or "").strip()
	row = {
		"Film_title": title,
		"Release_year": release_year,
		"Director": list_to_repr(directors),
		"Cast": list_to_repr(cast_names),
		"Average_rating": float(average_rating) if not pd.isna(average_rating) else np.nan,
		"Owner_rating": np.nan,
		"Genres": ", ".join(ordered_genres),
		"Runtime": int(runtime) if not pd.isna(runtime) else np.nan,
		"Countries": list_to_repr(countries),
		"Original_language": str(details.get("original_language", "") or "").strip(),
		"Spoken_languages": list_to_repr(spoken_languages),
		"Studios": list_to_repr(studios),
		"Watches": float(watches_median),
		"source_list_tags": DEFAULT_SOURCE_LIST_TAG,
		"source_list": DEFAULT_SOURCE_LIST,
		"wiki_plot": tmdb_overview,
		"wikipedia_plot": tmdb_overview,
	}

	return row


def collect_rows_for_genre(
	session: requests.Session,
	token: str,
	genre_name: str,
	genre_id: int,
	deficit: int,
	watches_median: float,
	existing_keys: set[tuple[str, int]],
	new_keys: set[tuple[str, int]],
	logger: logging.Logger,
) -> list[dict[str, Any]]:
	rows: list[dict[str, Any]] = []
	page = 1
	total_pages = None

	logger.info("Collecting %s rows for genre '%s'", deficit, genre_name)

	while len(rows) < deficit and page <= MAX_DISCOVER_PAGES:
		discover_results, reported_total_pages = discover_movies(
			session,
			token,
			genre_id,
			page,
			logger,
		)
		if total_pages is None:
			total_pages = min(reported_total_pages, MAX_DISCOVER_PAGES)

		if not discover_results:
			logger.warning("No discover results for genre '%s' on page %s", genre_name, page)
			break

		for movie in discover_results:
			movie_id = movie.get("id")
			if not movie_id:
				continue

			details = fetch_movie_details_with_credits(session, token, int(movie_id), logger)
			if not details:
				continue

			title = details.get("title") or details.get("original_title")
			year = parse_release_year(details.get("release_date"))
			key = make_movie_key(title, year)
			if key is None:
				continue
			if key in existing_keys or key in new_keys:
				continue

			row = map_tmdb_to_dataset_row(details, genre_name, watches_median)
			if row is None:
				continue

			row_key = make_movie_key(row["Film_title"], row["Release_year"])
			if row_key is None:
				continue
			if row_key in existing_keys or row_key in new_keys:
				continue

			new_keys.add(row_key)
			rows.append(row)

			if len(rows) >= deficit:
				break

		logger.info(
			"Genre '%s' progress: %s/%s rows",
			genre_name,
			len(rows),
			deficit,
		)

		if total_pages is not None and page >= total_pages:
			break

		page += 1

	if len(rows) < deficit:
		raise RuntimeError(
			f"Could not gather enough unique rows for genre '{genre_name}'. "
			f"Needed={deficit}, got={len(rows)}."
		)

	return rows


def ensure_columns_and_order(df: pd.DataFrame) -> pd.DataFrame:
	for column in DATASET_COLUMNS:
		if column not in df.columns:
			df[column] = ""
	return df[DATASET_COLUMNS]


def validate_augmented_output(
	original_df: pd.DataFrame,
	new_df: pd.DataFrame,
	combined_df: pd.DataFrame,
	logger: logging.Logger,
) -> None:
	if list(combined_df.columns) != DATASET_COLUMNS:
		raise ValueError("Output columns do not match expected schema/order.")

	original_keys = build_existing_keys(original_df)
	new_keys = build_existing_keys(new_df)
	overlap = original_keys.intersection(new_keys)
	if overlap:
		raise ValueError(f"Found {len(overlap)} duplicates between original and new rows.")

	if len(new_keys) != len(new_df):
		raise ValueError("New rows contain duplicate title+year entries.")

	combined_counts = compute_primary_genre_counts(combined_df)
	for genre in TARGET_GENRES:
		count = combined_counts.get(genre, 0)
		if count != TARGET_COUNT_PER_GENRE:
			raise ValueError(
				f"Genre '{genre}' has {count} rows in output. Expected {TARGET_COUNT_PER_GENRE}."
			)

	if not new_df["Owner_rating"].isna().all():
		raise ValueError("Owner_rating must be NaN for all newly added rows.")

	logger.info("Validation passed: schema, dedup, exact counts, Owner_rating constraints.")


def augment_dataset(input_csv: Path, output_csv: Path) -> pd.DataFrame:
	logger = setup_logger()
	project_root = input_csv.parent.parent
	token = get_tmdb_bearer_token(project_root)

	original_df = load_dataset(input_csv)
	current_counts = compute_primary_genre_counts(original_df)
	deficits = compute_deficits(current_counts)
	watches_medians = compute_watches_medians(original_df)

	logger.info("Current first-genre counts: %s", current_counts)
	logger.info("Deficits to target %s per genre: %s", TARGET_COUNT_PER_GENRE, deficits)

	total_needed = sum(deficits.values())
	if total_needed == 0:
		logger.info("No augmentation needed. Exporting a copy to %s", output_csv)
		ready_df = ensure_columns_and_order(original_df.copy())
		ready_df.to_csv(output_csv, index=False, encoding="utf-8")
		return ready_df

	existing_keys = build_existing_keys(original_df)
	new_keys: set[tuple[str, int]] = set()
	new_rows: list[dict[str, Any]] = []

	with requests.Session() as session:
		for genre_name in TARGET_GENRES:
			deficit = deficits[genre_name]
			if deficit <= 0:
				continue

			genre_id = TMDB_GENRE_IDS[genre_name]
			rows = collect_rows_for_genre(
				session=session,
				token=token,
				genre_name=genre_name,
				genre_id=genre_id,
				deficit=deficit,
				watches_median=watches_medians[genre_name],
				existing_keys=existing_keys,
				new_keys=new_keys,
				logger=logger,
			)
			new_rows.extend(rows)

	new_df = pd.DataFrame(new_rows, columns=DATASET_COLUMNS)
	combined_df = pd.concat([original_df, new_df], ignore_index=True)
	combined_df = ensure_columns_and_order(combined_df)

	validate_augmented_output(original_df, new_df, combined_df, logger)

	output_csv.parent.mkdir(parents=True, exist_ok=True)
	combined_df.to_csv(output_csv, index=False, encoding="utf-8")
	logger.info("Saved augmented dataset to %s", output_csv)

	return combined_df


def main() -> None:
	project_root = Path(__file__).resolve().parent
	input_csv = project_root / "dataset" / "dataset.csv"
	output_csv = project_root / "dataset" / "dataset_augmented.csv"

	augment_dataset(input_csv=input_csv, output_csv=output_csv)


if __name__ == "__main__":
	main()
