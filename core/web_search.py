import logging
import re
import sys

from ddgs import DDGS

logger = logging.getLogger(__name__)

# Reduce el ruido en consola de las librerías internas de red de ddgs
for _noisy_logger in ("ddgs", "primp", "httpx", "httpcore"):
    logging.getLogger(_noisy_logger).setLevel(logging.ERROR)

_STOP_WORDS_RE = re.compile(
    r"\b(?:cuanto|cuánto|esta|está|que|qué|es|son|de|del|la|el|los|las|un|una|hoy|actualmente|por|favor)\b",
    flags=re.IGNORECASE,
)


class WebSearcher:
    """Búsqueda web ligera guiada por el propio modelo de lenguaje."""

    def __init__(
        self,
        default_max_results: int = 3,
        region: str = "co-es",
        timeout: int = 8,
    ):
        self.default_max_results = default_max_results
        self.region = region
        self.timeout = timeout

    def _compact_query(self, query: str) -> str:
        """Genera una variante corta de respaldo sin palabras interrogativas."""
        cleaned = _STOP_WORDS_RE.sub(" ", query)
        cleaned = " ".join(cleaned.split()).strip(" ?¿!¡.,")
        if not cleaned or cleaned.lower() == query.lower():
            tokens = query.split()
            cleaned = " ".join(tokens[:5])
        return cleaned

    def _run_ddgs(self, query: str, backend: str, region: str, limit: int) -> list[dict]:
        results: list[dict] = []
        with DDGS(timeout=self.timeout) as ddgs:
            for item in ddgs.text(
                query,
                region=region,
                backend=backend,
                max_results=limit,
            ):
                title = (item.get("title") or "").strip()
                snippet = (item.get("body") or "").strip()
                url = (item.get("href") or "").strip()
                if not url.startswith(("http://", "https://")):
                    url = ""
                if title or snippet:
                    results.append({
                        "title": title,
                        "snippet": snippet,
                        "url": url,
                    })
        return results

    def search(self, query: str, max_results: int | None = None) -> list[dict]:
        """Consulta Bing/Yahoo/auto a través de ddgs con respaldo rápido."""
        final_query = (query or "").strip()
        if not final_query:
            return []

        limit = max_results or self.default_max_results

        # 1. Intento principal: combinación más estable con corte rápido
        attempts = [
            (final_query, "bing", self.region),
            (final_query, "yahoo", "wt-wt"),
            (final_query, "auto", "es-es"),
        ]

        # 2. Único respaldo con consulta compactada si nada devolvió resultados
        compact = self._compact_query(final_query)
        if compact and compact.lower() != final_query.lower():
            attempts.append((compact, "auto", "es-es"))

        seen_attempts: set[tuple[str, str, str]] = set()
        for q, backend, region in attempts:
            key = (q.lower(), backend, region)
            if key in seen_attempts:
                continue
            seen_attempts.add(key)

            try:
                results = self._run_ddgs(q, backend=backend, region=region, limit=limit)
                if results:
                    return results
            except Exception as error:
                logger.debug(
                    "Fallo de búsqueda (%r, backend=%s, region=%s): %s",
                    q,
                    backend,
                    region,
                    error,
                )

        logger.warning("Sin resultados en internet para: %r", final_query)
        return []

    def build_context_block(self, query: str, max_results: int | None = None) -> str:
        """Devuelve un bloque de texto listo para inyectar en el prompt del asistente."""
        results = self.search(query, max_results=max_results)
        if not results:
            return (
                "\n\n[RESULTADOS DE INTERNET]\n"
                "No se obtuvieron resultados de búsqueda en internet para esta consulta. "
                "Indica con honestidad que no pudiste verificar la información en la web.\n"
            )

        lines = [
            "\n\n[RESULTADOS DE INTERNET]",
            f"Consulta ejecutada: {query}",
            "Usa esta información reciente para responder con precisión y cita la fuente (URL) si aplica:",
        ]
        for i, item in enumerate(results, 1):
            source_line = item["url"] if item["url"] else "URL no disponible"
            lines.append(
                f"{i}. {item['title']}\n"
                f"   Resumen: {item['snippet']}\n"
                f"   Fuente: {source_line}"
            )
        return "\n".join(lines) + "\n"


if __name__ == "__main__":
    query = " ".join(sys.argv[1:]).strip()
    if not query:
        print("Uso: python -m core.web_search <consulta>")
        sys.exit(0)
    buscador = WebSearcher()
    print(buscador.build_context_block(query))