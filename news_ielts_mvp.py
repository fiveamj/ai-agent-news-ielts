# news_ielts_mvp.py

import os
import json
import textwrap
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional

import feedparser
from crewai import Agent, Task, Crew, Process


# -------------------- CONFIG --------------------

RSS_FEEDS = [
    # "https://www.irishmirror.ie/?service=rss",
    "https://www.rte.ie/feeds/rss/?index=/news/",
]

# Rough “profile” of your interests – used in the prompt only
USER_INTERESTS = """
The user is living in Ireland, interested in:
- AI, technology, data, science
- Society, education, health, environment
- Irish life, economy, policy
Avoid celebrity gossip, sport-only articles, and very short trivial pieces.
"""

# Limit how many items we pass into the LLM context
MAX_ARTICLES = 20


# -------------------- RSS HELPERS --------------------

def fetch_feed_entries() -> List[Any]:
    """Fetch and combine entries from all RSS feeds."""
    entries: List[Any] = []
    for url in RSS_FEEDS:
        feed = feedparser.parse(url)
        if getattr(feed, "bozo", 0) != 0:
            # If the feed is malformed, skip gracefully
            continue
        entries.extend(feed.entries)

    # Sort newest-first by published or updated date, if available
    def get_published(e: Any):
        return getattr(e, "published_parsed", None) or getattr(e, "updated_parsed", None)

    try:
        entries.sort(key=get_published, reverse=True)
    except TypeError:
        # If some entries have weird dates, just ignore sorting errors
        pass

    return entries[:MAX_ARTICLES]


def build_article_list(entries: List[Any]) -> List[Dict[str, Optional[str]]]:
    """Turn feedparser entries into a simpler list of dicts."""
    articles: List[Dict[str, Optional[str]]] = []
    for e in entries:
        articles.append(
            {
                "title": e.get("title", ""),
                "summary": e.get("summary", ""),
                "link": e.get("link", ""),
                "published": e.get("published", e.get("updated", "")),
            }
        )
    return articles


# -------------------- CREW AI SETUP --------------------

def create_agent() -> Agent:
    """Create the IELTS-style news tutor agent."""
    return Agent(
        role="IELTS news-based English tutor",
        goal=(
            "From a list of Irish news articles, choose ONE that best matches the "
            "user's interests and generate a short IELTS-style study pack."
        ),
        backstory=(
            "You help an advanced English learner preparing for the IELTS exam. "
            "You select meaningful, thoughtful news articles and turn them into "
            "study material focusing on vocabulary, phrases, and short practice tasks."
        ),
        verbose=True,
        allow_delegation=False,
        # If you want to force a specific model, you can uncomment this:
        # llm="gpt-4o-mini",
    )


def build_task(agent: Agent, articles: List[Dict[str, Optional[str]]]) -> Task:
    """Create the single task that selects one article and builds the study pack."""
    articles_json = json.dumps(articles, ensure_ascii=False, indent=2)

    description = f"""
        You are helping a learner who is preparing for the IELTS.

        User interests:
        {USER_INTERESTS}

        You are given a list of news articles (from Irish Mirror and RTÉ News) in JSON format:

        '''json
            {articles_json}
        '''

        1. Choose ONE article that:
            - Matches the user's interests as much as possible.
            - Has some meaningful content (not just a one-line notice).
            - Avoids pure celebrity gossip or sport-only content if there is any better choice.

        2. Then create an IELTS-style study pack in the following structure (use clear headings):
            - head #1: Chosen article
                - Title:
                - Source link:
                - Published (if available):
                - Why you chose this article (1-2 sentences).
            - head #2: Short summary
                - Explain the article in simple but natural English (about 3-5 sentences).
            - head #3: Useful vocabulary (B2-C1 level)
                - Make a small table (markdown is fine) with:
                    - 5-10 words or expressions
                    - Each row: word | part of speech | simple meaning | example sentence related to the article | etymology of the word | other words that share the same root
            - head #4: Reusable phrases / sentence patterns
                - List 3-6 phrases or sentence structures that would be useful for IELTS Writing or Speaking. For each one:
                    - Give the phrase
                    - Give a short example sentence on a similar topic.
            - head #5: Mini practice tasks
                - Create 3-5 short tasks, mixing:
                    - Make-your-own-sentence tasks using the vocab/phrases
                    - 1-2 paraphrasing tasks (give original + ask the user to rewrite it)
                    - (Optional) 1 short Speaking-style question (e.g., “Do you think...?” “What are the advantages…?”)
                - IMPORTANT:
                    - The output should be compact and readable, not an essay.
                    - Use natural, real IELTS-style language.
    """

    return Task(
        description=textwrap.dedent(description),
        expected_output=(
            "A markdown-formatted study pack with sections 1-5 as described above, "
            "ready for the user to read and practice with."
        ),
        agent=agent,
    )

def run_crew() -> None:
    """Main entry: fetch news, run crew, print the study pack."""
    # Make sure the API key is available
    if not os.getenv("OPENAI_API_KEY"):
        print("ERROR: OPENAI_API_KEY is not set in the environment.")
        return

    entries = fetch_feed_entries()
    if not entries:
        print("No entries fetched from RSS feeds.")
        return

    articles = build_article_list(entries)

    agent = create_agent()
    task = build_task(agent, articles)

    crew = Crew(
        agents=[agent],
        tasks=[task],
        process=Process.sequential,
        verbose=True,
    )

    result = crew.kickoff()

    # Extract the result text
    result_text: str
    try:
        result_text = result.raw  # type: ignore[attr-defined]
    except Exception:
        result_text = str(result)

    # Create output directory if it doesn't exist
    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)

    # Generate filename with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = output_dir / f"ielts_study_pack_{timestamp}.md"

    # Save to markdown file
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(result_text)

    print("\n" + "=" * 80)
    print(f"Study pack saved to: {output_file}")
    print("=" * 80 + "\n")
    print(result_text)

if __name__ == "__main__":
    run_crew()