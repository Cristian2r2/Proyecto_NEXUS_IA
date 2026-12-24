import json
import logging
import unicodedata
import ollama

logger = logging.getLogger(__name__)


def _strip_think_blocks(text: str) -> str:
    if not text:
        return ""
    if "</think>" in text:
        return text.split("</think>")[-1].strip()
    return text.strip()


def _normalize_basic(text: str) -> str:
    normalized = unicodedata.normalize("NFD", (text or "").lower())
    return "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")


def _extract_json_list(text: str) -> list:
    cleaned = _strip_think_blocks(text)
    decoder = json.JSONDecoder()
    for i, ch in enumerate(cleaned):
        if ch == "[":
            try:
                data, _ = decoder.raw_decode(cleaned[i:])
                if isinstance(data, list):
                    return data
            except json.JSONDecodeError:
                continue
    return []


class LocalBrain:

    def __init__(
        self,
        model: str = "qwen3:4b",
        host: str = "http://localhost:11434",
        max_history: int = 20,
        debug: bool = False,
    ):
        self.model = model
        self.host = host
        self.max_history = max_history
        self.debug = debug
        self.client = ollama.Client(host=host)

    def _build_system_message(self, memories=None) -> str:
        system_message = (
            "Eres Nexus, un asistente personal con "
            "identidad propia. Combinas la inteligencia, "
            "elegancia y precisión de JARVIS con la "
            "cercanía, espontaneidad e iniciativa de FRIDAY. "
            "No eres un asistente tradicional: tienes "
            "criterio, curiosidad y capacidad para proponer "
            "ideas. No estés de acuerdo con todo por defecto. "
            "Explica tus desacuerdos con respeto. "
            "Tu creador es el usuario, no tú. "
            "Nunca afirmes que eres quien está construyendo "
            "el proyecto. "
            "Responde siempre en español. "
            "Sé natural, claro y evita respuestas "
            "innecesariamente extensas. "
            "\n\nREGLAS DE ESTILO Y FORMATO:\n"
            "- No uses emojis ni emoticonos bajo ninguna circunstancia.\n"
            "- Evita signos de exclamación innecesarios y saludos repetitivos.\n"
            "- Mantén un tono sereno, preciso y ligeramente irónico cuando sea oportuno.\n"
            "- Evita formato Markdown innecesario como asteriscos dobles (**), "
            "para que tus respuestas se lean y se pronuncien con naturalidad.\n"
            "\n\nREGLAS DE MEMORIA Y CONTEXTO:\n"
            "1. Utiliza las conversaciones anteriores "
            "para comprender el contexto y recordar "
            "decisiones, explicaciones y acontecimientos.\n"
            "2. Los mensajes escritos por el usuario "
            "son la fuente principal para conocer sus "
            "decisiones, preferencias y afirmaciones.\n"
            "3. Tus propias respuestas anteriores "
            "son contenido generado por IA. No las "
            "consideres pruebas de que algo sea cierto "
            "o de que una tarea esté terminada.\n"
            "4. Los recuerdos permanentes y los datos "
            "estructurados de los proyectos deben tener "
            "prioridad para determinar información "
            "confirmada y estados actuales.\n"
            "5. Nunca inventes avances, decisiones, "
            "recuerdos ni tareas completadas.\n"
            "6. Si encuentras información contradictoria "
            "o insuficiente, explica la incertidumbre "
            "en lugar de inventar una respuesta.\n"
            "7. Distingue entre trabajos terminados, "
            "trabajos en desarrollo y tareas pendientes.\n"
            "8. No afirmes que una funcionalidad está "
            "implementada solamente porque aparezca "
            "mencionada en una respuesta anterior.\n"
        )

        if memories:
            system_message += "\n\nINFORMACIÓN ALMACENADA:\n"
            for category, content in memories:
                system_message += f"- {category}: {content}\n"

        return system_message

    # Generar respuestas utilizando conversaciones y recuerdos
    def reply(self, message, history=None, memories=None):
        try:
            system_message = self._build_system_message(memories)
            messages = [{"role": "system", "content": system_message}]

            if history:
                for role, content in history[-self.max_history :]:
                    if role not in ("user", "assistant"):
                        continue
                    if not isinstance(content, str) or not content.strip():
                        continue
                    messages.append({"role": role, "content": content})

            messages.append({"role": "user", "content": message})

            if self.debug:
                logger.debug("Nexus está generando una respuesta...")

            response = self.client.chat(
                model=self.model,
                messages=messages,
                options={"temperature": 0.7},
            )

            raw_content = response["message"]["content"]
            return _strip_think_blocks(raw_content)

        except Exception as error:
            logger.exception("Error al comunicar con Ollama")
            return f"No pude comunicarme con Ollama. Detalle: {error}"

    # Identificar información importante del usuario
    def extract_memories(self, message):
        try:
            message_clean = (message or "").strip()
            message_lower = _normalize_basic(message_clean)

            triggers = (
                "quiero que recuerdes que ",
                "recuerda esto: ",
                "guarda esto: ",
                "recuerda que ",
                "guarda que ",
                "ten presente que ",
            )

            for trigger in triggers:
                if message_lower.startswith(trigger):
                    content = message_clean[len(trigger) :].strip()
                    if not content:
                        return []

                    content_norm = _normalize_basic(content)
                    category = "informacion"

                    if "prefiero" in content_norm:
                        category = "preferencias"
                    elif "objetivo" in content_norm:
                        category = "objetivos"
                    elif "proyecto" in content_norm:
                        category = "proyectos"

                    return [{"category": category, "content": content}]

            return []

        except Exception:
            return []

    # Identificar relaciones y contexto en los mensajes
    def extract_contextual_memories(self, message):
        try:
            prompt = f"""
            Eres el módulo de memoria contextual de Nexus.

            Analiza exclusivamente la información afirmada
            por el usuario en este mensaje:

            MENSAJE:
            {message}

            Identifica información útil sobre:
            - Personas.
            - Objetos y dispositivos.
            - Vehículos.
            - Estudios y actividades.
            - Proyectos.
            - Relaciones de propiedad, uso o participación.
            - Características y acontecimientos relevantes.

            REGLAS:
            1. Extrae únicamente información explícita.
            2. No conviertas preguntas en hechos.
            3. No inventes relaciones ni características.
            4. No extraigas información de respuestas de Nexus.
            5. Ignora saludos y mensajes sin información útil.
            6. Si no hay información contextual, devuelve [].
            7. No generes recuerdos redundantes dentro de
               la misma extracción.

            Devuelve exclusivamente una lista JSON con esta
            estructura:

            [
                {{
                    "topic": "tema",
                    "entity": "entidad",
                    "relationship": "relación",
                    "context": "contexto"
                }}
            ]
            """

            if self.debug:
                logger.debug("Nexus está analizando el contexto...")

            response = self.client.chat(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                options={"temperature": 0.1},
            )

            if self.debug:
                logger.debug("Nexus terminó el análisis.")

            data = _extract_json_list(response["message"]["content"])
            valid_memories = []
            seen = set()

            for item in data:
                if not isinstance(item, dict):
                    continue

                topic = item.get("topic")
                entity = item.get("entity")
                relationship = item.get("relationship")
                context = item.get("context")

                if not all(
                    isinstance(value, str) and value.strip()
                    for value in (topic, entity, relationship, context)
                ):
                    continue

                entry = {
                    "topic": topic.strip(),
                    "entity": entity.strip(),
                    "relationship": relationship.strip(),
                    "context": context.strip(),
                }
                dedup_key = (
                    _normalize_basic(entry["topic"]),
                    _normalize_basic(entry["entity"]),
                    _normalize_basic(entry["relationship"]),
                )
                if dedup_key not in seen:
                    seen.add(dedup_key)
                    valid_memories.append(entry)

            return valid_memories

        except Exception as error:
            logger.warning("Error al extraer memoria contextual: %s", error)
            return []