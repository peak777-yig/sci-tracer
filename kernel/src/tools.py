import os
import time
import requests
import logging
from typing import List, Optional
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from dotenv import load_dotenv
from .schemas import Paper

load_dotenv()

# OpenAlex API - Free, no API key required
MAX_REFERENCES_TO_FETCH = int(os.getenv("MAX_REFERENCES_TO_FETCH", "20"))
BASE_URL = "https://api.openalex.org"

# Configure logging to not interfere with UI tags on stdout
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

class RateLimitError(Exception):
    """Custom exception for 429 Rate Limit errors."""
    pass

# Global variable to track the last request time for rate limiting
LAST_REQUEST_TIME = 0.0
RATE_LIMIT_DELAY = 0.1  # OpenAlex polite pool: ~100ms between calls

@retry(
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=2, min=4, max=60), # More aggressive backoff
    retry=retry_if_exception_type((RateLimitError, requests.exceptions.RequestException)),
    reraise=True
)
def _make_request(endpoint: str, params: Optional[dict] = None) -> dict:
    global LAST_REQUEST_TIME

    # Proactive rate limiting: Ensure at least 100ms between calls
    elapsed = time.time() - LAST_REQUEST_TIME
    if elapsed < RATE_LIMIT_DELAY:
        time.sleep(RATE_LIMIT_DELAY - elapsed)

    headers = {
        "User-Agent": "mailto:your@email.com"  # Add email for polite pool
    }

    url = f"{BASE_URL}{endpoint}"
    response = requests.get(url, params=params, headers=headers, timeout=30)

    # Update last request time
    LAST_REQUEST_TIME = time.time()

    if response.status_code == 429:
        logger.warning("Rate limit hit (429). Retrying...")
        raise RateLimitError("OpenAlex Rate Limit Exceeded")

    response.raise_for_status()
    return response.json()

def _openalex_to_paper(work: dict) -> Optional[Paper]:
    """Convert OpenAlex work format to Paper schema."""
    if not work.get("id") or not work.get("title"):
        return None

    # Extract authors
    authors = []
    for authorship in work.get("authorships", []):
        author_name = authorship.get("author", {}).get("display_name")
        if author_name:
            authors.append(author_name)

    # Extract venue
    venue = ""
    host_venue = work.get("host_venue") or work.get("primary_location", {}).get("source", {})
    if host_venue:
        venue = host_venue.get("display_name") or host_venue.get("name", "")

    return Paper(
        paper_id=work["id"].split("/")[-1],  # Extract ID from URL
        title=work.get("title", "Unknown Title"),
        year=work.get("publication_year"),
        citation_count=work.get("cited_by_count", 0),
        abstract=work.get("abstract", "") or "",
        url=work.get("id", ""),
        authors=authors,
        venue=venue,
    )

def search_paper(query: str) -> Optional[Paper]:
    """Search for a paper by topic and return the most relevant one."""
    params = {
        "search": query,
        "per_page": 1,
    }
    data = _make_request("/works", params=params)

    if data.get("results"):
        return _openalex_to_paper(data["results"][0])
    return None

def get_references(paper_id: str) -> List[Paper]:
    """Fetch references for a given paper ID."""
    # First, get the paper to find its references
    paper_data = _make_request(f"/works/{paper_id}", params={"select": "referenced_works"})

    referenced_work_ids = paper_data.get("referenced_works", [])
    if not referenced_work_ids:
        return []

    # Limit to MAX_REFERENCES_TO_FETCH
    referenced_work_ids = referenced_work_ids[:MAX_REFERENCES_TO_FETCH]

    # Fetch details of referenced works
    papers = []
    for ref_id in referenced_work_ids:
        try:
            ref_data = _make_request(f"/works/{ref_id.split('/')[-1]}")
            paper = _openalex_to_paper(ref_data)
            if paper:
                papers.append(paper)
        except Exception as e:
            logger.error(f"Error fetching reference {ref_id}: {e}")

    return papers
