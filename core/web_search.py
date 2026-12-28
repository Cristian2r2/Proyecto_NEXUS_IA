import logging
import sys

from ddgs import DDGS

logger = logging.getLogger(__name__)


class WebSearcher:
    """Búsqueda web ligera guiada por el propio modelo de lenguaje."""

    def __init__(self, default_max_results: int = 4, region: str = "co-es"):
        self.default_max_results = default_max_results
        self.region = region

    def search(self, query: str, max_results: int | None = None) -> list[dict]:
        """Consulta DuckDuckGo con la query generada por el LLM y reintenta en región global."""
        final_query = (query or "").strip()
        if not final_query:
            return []

        limit = max_results or self.default_max_results
        results: list[dict] = []

        regions_to_try = [self.region]
        if self.region != "wt-wt":
            regions_to_try.append("wt-wt")

        for region in regions_to_try:
            try:
                with DDGS() as ddgs:
                    for item in ddgs.text(
                        final_query,
                        region=region,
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
                if results:
                    break
            except Exception as error:
                logger.warning(
                    "Error al buscar en internet (%r, region=%s): %s",
                    final_query,
                    region,
                    error,
                )

        return results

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