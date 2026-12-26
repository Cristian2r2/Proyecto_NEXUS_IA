import logging
import re
import unicodedata
from ddgs import DDGS

logger = logging.getLogger(__name__)


class WebSearch:
    """Búsqueda web ligera para Nexus sin requerir API keys."""

    STOPWORDS = {
        "cual", "que", "quien", "como", "donde", "cuando",
        "es", "son", "el", "la", "los", "las", "un", "una", "unos", "unas",
        "de", "del", "en", "por", "para", "al", "me", "puedes", "dime",
        "sabes", "esta", "ser", "hay",
    }

    def __init__(self, max_results: int = 5, region: str = "co-es", timeout: int = 12):
        self.max_results = max_results
        self.region = region
        self.timeout = timeout

    def _normalize_text(self, text: str) -> str:
        normalized = unicodedata.normalize("NFD", (text or "").lower())
        without_accents = "".join(
            ch for ch in normalized if unicodedata.category(ch) != "Mn"
        )
        return " ".join(without_accents.split())

    def _clean_query(self, query: str) -> str:
        raw_text = re.sub(r"[¿?¡!.,;:]", " ", (query or "").strip())
        normalized = self._normalize_text(raw_text)
        words = [w for w in normalized.split() if w not in self.STOPWORDS]
        cleaned = " ".join(words).strip()
        return cleaned if len(cleaned) >= 3 else " ".join(raw_text.split()).strip()

    def search(self, query: str) -> list[dict]:
        query_clean = self._clean_query(query)
        if not query_clean:
            return []

        try:
            with DDGS(timeout=self.timeout) as ddgs:
                raw_results = list(
                    ddgs.text(
                        query_clean,
                        region=self.region,
                        safesearch="moderate",
                        max_results=self.max_results,
                    )
                )
            return [
                {
                    "title": (item.get("title") or "").strip(),
                    "snippet": (item.get("body") or "").strip(),
                    "url": (item.get("href") or "").strip(),
                }
                for item in raw_results
                if item.get("body") or item.get("title")
            ]
        except Exception as error:
            logger.warning("Error en búsqueda web: %s", error)
            return []

    def format_for_context(self, results: list[dict]) -> str:
        if not results:
            return ""
        lines = []
        for idx, item in enumerate(results, start=1):
            lines.append(
                f"{idx}. {item['title']} — {item['snippet']} (Fuente: {item['url']})"
            )
        return "\n".join(lines)