import requests
from urllib.parse import quote_plus

about = {
    "website": "local",
    "wikidata_id": None,
    "official_api_documentation": None,
    "use_official_api": True,
    "require_api_key": False,
    "results": "JSON",
}

categories = ["general"]
paging = False
language_support = False

def request(query, params):
    # Give SearXNG a harmless HTTPS URL so its HTTP client does not block.
    params["url"] = "https://example.com/"
    params["mcq_query"] = query
    return params

def response(resp):
    query = resp.search_params.get("mcq_query", "")
    url = "http://127.0.0.1:5001/search?q=" + quote_plus(query)

    data = requests.get(url, timeout=10).json()

    results = []

    for item in data.get("results", []):
        results.append({
            "url": "http://127.0.0.1:5001/",
            "title": item.get("title", "MCQ Result"),
            "content": item.get("content", ""),
        })

    return results
