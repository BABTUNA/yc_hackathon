# Research Buddy

Paper scraping and novelty-risk monitoring for researchers. Phase 1 is a **Browser Use–first** scraper: the agent goes to paper databases in the browser, searches, and reads papers (what other LLMs can’t do without a browser).

## Phase 1: Paper Scraping PoC

The agent:

- **arXiv** — Opens arxiv.org, runs your search, opens the first N result links, and extracts title, authors, and abstract from each page.
- **Semantic Scholar** — Same flow on semanticscholar.org: search, open papers, read and extract.
- **Institutional** — Uses your EZProxy URL + credentials to open a paywalled ACM/IEEE link, log in, and extract title + abstract.

No paper APIs: everything goes through the browser so the demo clearly shows Browser Use reading the web.

### Setup

```bash
cd research-buddy
cp .env.example .env
# Required for Browser Use: ANTHROPIC_API_KEY (or BROWSER_USE_API_KEY)
pip install -r requirements.txt
```

### Run

```bash
# arXiv only (agent goes to arxiv.org, searches, opens papers, reads them)
python scripts/scrape_papers_poc.py --query "contrastive learning" --limit 3

# arXiv + Semantic Scholar
python scripts/scrape_papers_poc.py --query "self-supervised learning" --limit 3 --sources arxiv,s2

# Show browser window
python scripts/scrape_papers_poc.py --query "contrastive learning" --limit 2 --no-headless

# Institutional (set EZPROXY_URL, INSTITUTION_USERNAME, INSTITUTION_PASSWORD in .env)
python scripts/scrape_papers_poc.py --sources institutional --test-url "https://dl.acm.org/doi/10.1145/..."
```

### Output

Prints a table per source: title, authors, abstract snippet, URL. Use `--json` for machine-readable output.
