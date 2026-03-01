#!/usr/bin/env python3
"""
Paper scraping proof of concept — Browser Use first.
The agent goes to paper databases (arXiv, Semantic Scholar) in the browser,
searches, reads result pages, opens paper pages, and extracts title + abstract.
Also supports institutional (EZProxy) for paywalled papers.

Run: python scripts/scrape_papers_poc.py --query "contrastive learning" --limit 3
Requires: ANTHROPIC_API_KEY or BROWSER_USE_API_KEY in .env
"""

import argparse
import asyncio
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass


def _get_llm():
    """Return LLM for Browser Use (Anthropic or Browser Use cloud)."""
    try:
        from browser_use import ChatAnthropic, ChatBrowserUse
    except ImportError:
        return None
    if os.getenv("ANTHROPIC_API_KEY"):
        return ChatAnthropic(model="claude-sonnet-4-20250514", temperature=0.0)
    if os.getenv("BROWSER_USE_API_KEY"):
        return ChatBrowserUse()
    return None


def _parse_paper_blocks(text: str, source: str) -> list[dict]:
    """Parse agent output into list of paper dicts. Handles:
    Title: ... Authors: ... Abstract: ... URL: ...
    or **Title:** ... (markdown)
    """
    if not text or not isinstance(text, str):
        return []
    # Normalize: strip markdown bold from labels so "**Title:**" -> "Title:"
    text = re.sub(r"\*\*(Title|Authors?|Abstract|URL)\*\*:\s*", r"\1: ", text, flags=re.IGNORECASE)
    papers = []
    # Split on "Title:" at line start (each block is one paper)
    blocks = re.split(r"\n(?=Title:)", text, flags=re.IGNORECASE)
    for block in blocks:
        block = block.strip()
        if not block or len(block) < 20:
            continue
        title = ""
        authors = ""
        abstract = ""
        url = ""
        for line in block.split("\n"):
            if re.match(r"^Title:\s*", line, re.I):
                title = re.sub(r"^Title:\s*", "", line, flags=re.I).strip()
            elif re.match(r"^Authors?:\s*", line, re.I):
                authors = re.sub(r"^Authors?:\s*", "", line, flags=re.I).strip()
            elif re.match(r"^Abstract:\s*", line, re.I):
                abstract = re.sub(r"^Abstract:\s*", "", line, flags=re.I).strip()
            elif re.match(r"^URL:\s*", line, re.I):
                url = re.sub(r"^URL:\s*", "", line, flags=re.I).strip()
        if title or abstract:
            papers.append({
                "source": source,
                "title": title[:500] if title else "No title",
                "authors": [a.strip() for a in authors.split(",")] if authors else [],
                "abstract": abstract[:500] if abstract else "",
                "url": url,
            })
    return papers


def _get_agent_output(result) -> str:
    """Get final answer text from browser-use agent result (AgentHistoryList)."""
    # Prefer final_result() which returns the last 'done' action text
    final = getattr(result, "final_result", None)
    if callable(final):
        try:
            out = final()
            if out is not None and str(out).strip():
                return str(out).strip()
        except Exception:
            pass
    if hasattr(result, "all_results") and result.all_results:
        for r in reversed(result.all_results):
            content = getattr(r, "extracted_content", None) or getattr(r, "result", None)
            if content and str(content).strip():
                return str(content).strip()
    return getattr(result, "output", None) or getattr(result, "result", None) or str(result)


async def fetch_arxiv_browser(query: str, limit: int, headless: bool = True) -> list[dict]:
    """Browser Use: go to arXiv, search, open first N papers, extract title + abstract."""
    try:
        from browser_use import Agent
    except ImportError:
        return [{"source": "arxiv", "error": "browser_use not installed"}]

    llm = _get_llm()
    if not llm:
        return [{"source": "arxiv", "error": "Set ANTHROPIC_API_KEY or BROWSER_USE_API_KEY in .env"}]

    task = (
        f"Go to https://arxiv.org\n\n"
        f"Use the search box to search for: {query}\n\n"
        f"On the search results page, you will see a list of papers. "
        f"For the first {limit} papers in the list, open each paper's link and on each paper page extract:\n"
        "1) Title\n2) Authors (comma-separated)\n3) Abstract (full text)\n4) The page URL\n\n"
        "Return your findings in this exact format for each paper (one block per paper):\n"
        "Title: <title>\nAuthors: <authors>\nAbstract: <abstract>\nURL: <url>\n\n"
        "Do this for each of the first {} papers.".format(limit)
    )
    agent = Agent(task=task, llm=llm, headless=headless)
    try:
        result = await agent.run(max_steps=40)
        output = _get_agent_output(result)
        if isinstance(output, str) and output.strip():
            papers = _parse_paper_blocks(output, "arxiv")
            if papers:
                return papers
        return [{"source": "arxiv", "error": "No structured output", "raw": output[:500] if isinstance(output, str) else str(result)[:500]}]
    except Exception as e:
        return [{"source": "arxiv", "error": str(e)}]


async def fetch_semantic_scholar_browser(query: str, limit: int, headless: bool = True) -> list[dict]:
    """Browser Use: go to Semantic Scholar, search, open first N papers, extract title + abstract."""
    try:
        from browser_use import Agent
    except ImportError:
        return [{"source": "semantic_scholar", "error": "browser_use not installed"}]

    llm = _get_llm()
    if not llm:
        return [{"source": "semantic_scholar", "error": "Set ANTHROPIC_API_KEY or BROWSER_USE_API_KEY in .env"}]

    task = (
        f"Go to https://www.semanticscholar.org\n\n"
        f"Use the search box to search for: {query}\n\n"
        f"On the search results page, for the first {limit} papers, open each paper's link. "
        "On each paper page extract:\n"
        "1) Title\n2) Authors (comma-separated)\n3) Abstract (full text)\n4) The page URL\n\n"
        "Return your findings in this exact format for each paper (one block per paper):\n"
        "Title: <title>\nAuthors: <authors>\nAbstract: <abstract>\nURL: <url>\n\n"
        "Do this for each of the first {} papers.".format(limit)
    )
    agent = Agent(task=task, llm=llm, headless=headless)
    try:
        result = await agent.run(max_steps=40)
        output = _get_agent_output(result)
        if isinstance(output, str) and output.strip():
            papers = _parse_paper_blocks(output, "semantic_scholar")
            if papers:
                return papers
        return [{"source": "semantic_scholar", "error": "No structured output", "raw": output[:500] if isinstance(output, str) else str(result)[:500]}]
    except Exception as e:
        return [{"source": "semantic_scholar", "error": str(e)}]


def _proxy_url(ezproxy_base: str, target_url: str) -> str:
    base = (ezproxy_base or "").rstrip("/")
    if "?" in base:
        return f"{base}{target_url}"
    return f"{base}?url={target_url}"


async def fetch_institutional(
    test_url: str,
    ezproxy_url: str,
    username: str,
    password: str,
    headless: bool = True,
) -> dict | None:
    """Browser Use: EZProxy login then open paywalled URL and extract title + abstract."""
    try:
        from browser_use import Agent
    except ImportError:
        return {"source": "institutional", "error": "browser_use not installed", "url": test_url}

    if not ezproxy_url or not username or not password:
        return {"source": "institutional", "error": "Set EZPROXY_URL, INSTITUTION_USERNAME, INSTITUTION_PASSWORD in .env", "url": test_url}

    llm = _get_llm()
    if not llm:
        return {"source": "institutional", "error": "Set ANTHROPIC_API_KEY or BROWSER_USE_API_KEY", "url": test_url}

    login_url = _proxy_url(ezproxy_url, test_url)
    task = (
        f"Go to this URL: {login_url}\n\n"
        f"Log in using username: {username}\n"
        f"And password: {password}\n\n"
        "After the paper page has loaded, extract and return: "
        "1) The paper title, 2) The abstract (or first 500 chars of main content if no abstract). "
        "Use the format: Title: ... Abstract: ..."
    )
    agent = Agent(task=task, llm=llm, headless=headless)
    try:
        result = await agent.run(max_steps=25)
        output = _get_agent_output(result)
        return {
            "source": "institutional",
            "url": test_url,
            "title": "",
            "authors": [],
            "abstract": output[:1000] if isinstance(output, str) else str(output)[:1000],
        }
    except Exception as e:
        return {"source": "institutional", "error": str(e), "url": test_url}


def print_table(papers: list[dict], source_label: str) -> None:
    if not papers:
        print(f"\n[{source_label}] No papers found.\n")
        return
    print(f"\n{'='*80}")
    print(f" {source_label} ({len(papers)} papers)")
    print("="*80)
    for i, p in enumerate(papers, 1):
        err = p.get("error")
        if err:
            print(f"  {i}. Error: {err}")
            continue
        title = (p.get("title") or "No title")[:70]
        authors = p.get("authors")
        if isinstance(authors, list):
            authors = ", ".join(authors[:3])
            if len(p.get("authors") or []) > 3:
                authors += "..."
        else:
            authors = str(authors or "")[:60]
        abstract = (p.get("abstract") or "")[:200].replace("\n", " ")
        print(f"  {i}. {title}")
        print(f"     Authors: {authors}")
        print(f"     Abstract: {abstract}...")
        if p.get("url"):
            print(f"     URL: {p.get('url')}")
        print()
    print()


async def run_sources(args) -> list[dict]:
    sources = [s.strip().lower() for s in args.sources.split(",") if s.strip()]
    all_results = []

    if "arxiv" in sources:
        papers = await fetch_arxiv_browser(args.query, args.limit, headless=not args.no_headless)
        all_results.extend(papers)
        if not args.json:
            print_table(papers, "arXiv (Browser Use)")

    if "s2" in sources or "semantic_scholar" in sources:
        papers = await fetch_semantic_scholar_browser(args.query, args.limit, headless=not args.no_headless)
        all_results.extend(papers)
        if not args.json:
            print_table(papers, "Semantic Scholar (Browser Use)")

    if "institutional" in sources:
        test_url = args.test_url or "https://dl.acm.org/doi/10.1145/3581783.3613465"
        inst = await fetch_institutional(
            test_url,
            os.getenv("EZPROXY_URL", ""),
            os.getenv("INSTITUTION_USERNAME", ""),
            os.getenv("INSTITUTION_PASSWORD", ""),
            headless=not args.no_headless,
        )
        if inst:
            all_results.append(inst)
        if not args.json:
            print_table([inst] if inst else [], "Institutional (Browser Use + EZProxy)")

    return all_results


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Paper scraping PoC — Browser Use goes to arXiv / Semantic Scholar / institutional, reads papers."
    )
    parser.add_argument("--query", type=str, default="contrastive learning", help="Search query")
    parser.add_argument("--limit", type=int, default=3, help="Max papers to open and read per source")
    parser.add_argument(
        "--sources",
        type=str,
        default="arxiv",
        help="Comma-separated: arxiv, s2, institutional",
    )
    parser.add_argument("--test-url", type=str, default=None, help="Paywalled URL for institutional test")
    parser.add_argument("--no-headless", action="store_true", help="Show browser window")
    parser.add_argument("--json", action="store_true", help="Output JSON only")
    args = parser.parse_args()

    all_results = asyncio.run(run_sources(args))

    if args.json:
        print(json.dumps(all_results, indent=2))

    return 0


if __name__ == "__main__":
    exit(main())
