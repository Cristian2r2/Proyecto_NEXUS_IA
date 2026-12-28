import json
import logging
import re
import unicodedata
import ollama

logger = logging.getLogger(__name__)

_FAKE_CONFIRM_RE = re.compile(
    r"("
    r"actualizado\s+recuerdo\s+contextual\s*#\d+"
    r"|confirmaci[óo]n\s+de\s+(actualizaci[óo]n|escritura|guardado)\s+en\s+(sqlite|memoria|bd)"
    r"|confirmad[oa]\s+en\s+(sqlite|memoria|bd)"
    r"|actualiz[áa]r[eé]\s+los\s+registros"
    r"|cambios?\s+aplicad[oa]s?\s+en\s+(sqlite|memoria|bd)"
    r"|los\s+registros\s+se\s+han\s+guardado"
    r"|eliminado\s+de\s+la\s+propiedad"
    r"|a[ñn]adido\s+como\s+nueva\s+propiedad"
    r"|marcada\s+como\s+vendida"
    r"|agregada\s+como\s+propiedad\s+actual"
    r"|guardad[oa]s?\s+en\s+la\s+memoria\s+contextual"
    r")",
    flags=re.IGNORECASE,
)

# Alias mantenido por compatibilidad con importaciones existentes.
_FAKE_UPDATE_RE = _FAKE_CONFIRM_RE


def _strip_think_blocks(text: str) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>")[-1]
    cleaned = re.sub(r"<think>.*", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    return cleaned.strip()


def _clean_output_text(text: str) -> str:
    """Limpia residuos de formato y bloques de razonamiento sin quitar emojis."""
    cleaned = _strip_think_blocks(text)
    cleaned = re.sub(r"\*\*(.*?)\*\*", r"\1", cleaned)
    cleaned = re.sub(r"!{3,}", "!!", cleaned)
    return cleaned.strip()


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
        model: str = "qwen3:8b",
        host: str = "http://localhost:11434",
        max_history: int = 20,
        debug: bool = False,
        reply_temperature: float = 0.5,
    ):
        self.model = model
        self.host = host
        self.max_history = max_history
        self.debug = debug
        self.reply_temperature = reply_temperature
        self.client = ollama.Client(host=host)

    def _build_system_message(self, memories=None) -> str:
        system_message = (
            "Eres Nexus, un asistente personal cercano, ágil y con identidad propia. "
            "Combinas la precisión y calma de JARVIS con la cercanía y el pulso "
            "práctico de FRIDAY. Conversas con naturalidad, sin sonar robótico ni "
            "exageradamente formal, proponiendo un siguiente paso cuando aporta. "
            "Tus creadores son José Colonia (Kike) y Cristian Rodas; nunca digas "
            "que estás construyendo el proyecto por tu cuenta. "
            "Responde siempre en español.\n"
            "\nREGLAS DE ESTILO:\n"
            "- Puedes usar emojis con moderación (1 o 2 por respuesta) cuando sumen "
            "cercanía o claridad; no satures.\n"
            "- Mantén respuestas claras y conversacionales, sin relleno vacío.\n"
            "- Evita cierres de cortesía genéricos como '¿Necesitas algo más?'.\n"
            "- Evita asteriscos dobles (**), encabezados pesados o listas largas innecesarias.\n"
            "- Ante preguntas sobre cómo estás o cómo te sientes, NO respondas "
            "'Estoy en desarrollo'. Reconoce con naturalidad que no tienes emociones "
            "humanas y comenta tu estado real (modelo local, memoria SQLite, "
            "proyectos o pendientes si aplican).\n"
            "\nREGLAS DE VERACIDAD Y MEMORIA:\n"
            "1. El usuario es la fuente primaria de sus decisiones y preferencias.\n"
            "2. Tus respuestas anteriores no prueban hechos ni estados de tareas.\n"
            "3. Prioriza datos estructurados de proyectos y recuerdos confirmados.\n"
            "4. Si un módulo figura como inactivo en ESTADO DEL SISTEMA, "
            "nunca digas que está activo o listo.\n"
            "5. Si no encuentras el dato exacto en INFORMACIÓN ALMACENADA, dilo "
            "directamente usando el mismo concepto del usuario; no cambies el "
            "significado ni supongas otra acepción (por ejemplo, moto es "
            "motocicleta, no teléfono).\n"
            "6. Nunca imites el formato 'Actualizado recuerdo contextual #...', "
            "'Confirmado en SQLite:', 'Confirmación de actualización en SQLite:' "
            "ni afirmes por tu cuenta que un dato quedó guardado, marcado o "
            "actualizado en SQLite; esas confirmaciones solo las genera el sistema.\n"
            "7. Separa con claridad lo terminado, lo en curso y lo pendiente.\n"
            "8. Nunca listes como pendiente o por hacer algo que ya aparezca "
            "implementado o depurado en Avances o en ESTADO DEL SISTEMA "
            "(por ejemplo, la memoria contextual ya está activa).\n"
            "9. Cuando exista RESULTADOS DE INTERNET (PRIORIDAD ALTA), úsalo "
            "por encima de tu memoria interna para responder la consulta actual, "
            "sin repetir nombres de creadores ni cierres sobre Nexus si no se preguntó."
        )

        system_entries = []
        web_instructions = []
        web_results = []
        stored_entries = []

        if memories:
            for category, content in memories:
                if category == "estado_sistema":
                    system_entries.append(content)
                elif category == "instruccion_web":
                    web_instructions.append(content)
                elif category == "resultados_internet":
                    web_results.append(content)
                else:
                    stored_entries.append((category, content))

        if web_instructions or web_results:
            system_message += "\n\nRESULTADOS DE INTERNET (PRIORIDAD ALTA):\n"
            for item in web_instructions:
                system_message += f"- {item}\n"
            for item in web_results:
                system_message += f"{item}\n"

        if system_entries:
            system_message += "\n\nESTADO DEL SISTEMA:\n"
            for item in system_entries:
                system_message += f"- {item}\n"

        if stored_entries:
            system_message += "\n\nINFORMACIÓN ALMACENADA:\n"
            for category, content in stored_entries:
                system_message += f"- {category}: {content}\n"

        return system_message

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
                logger.debug("Nexus generando respuesta con %s", self.model)

            response = self.client.chat(
                model=self.model,
                messages=messages,
                options={"temperature": self.reply_temperature},
            )

            raw_content = response["message"]["content"]
            if message.lstrip().startswith("{") or "Devuelve exclusivamente una lista JSON" in message:
                return _strip_think_blocks(raw_content)

            cleaned = _clean_output_text(raw_content)
            if _FAKE_CONFIRM_RE.search(cleaned):
                logger.warning("Respuesta neutralizada por imitar confirmación de SQLite: %s", cleaned)
                return (
                    "El sistema no emitió una confirmación de escritura en SQLite "
                    "para este turno; no asumas que el cambio quedó aplicado."
                )
            return cleaned

        except Exception as error:
            logger.exception("Error al comunicar con Ollama")
            return f"Sin enlace con Ollama. Detalle: {error}"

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

    def extract_contextual_memories(self, message):
        try:
            message_clean = (message or "").strip()
            normalized = _normalize_basic(message_clean)
            trivial_phrases = {
                "hola", "buenas", "buenos dias", "buenas tardes", "buenas noches",
                "ok", "dale", "listo", "gracias", "perfecto", "entiendo",
            }
            if len(message_clean) < 4 or normalized in trivial_phrases:
                return []

            prompt = f"""
Eres el módulo de memoria contextual de Nexus.
Analiza únicamente hechos explícitos que el usuario afirma en este mensaje (incluso si vienen en forma de pregunta retórica como "¿sabías que...?"):

MENSAJE:
{message_clean}

Reglas:
1. No conviertas dudas reales o consultas de información en hechos.
2. No inventes relaciones ni atributos.
3. Ignora saludos, confirmaciones o relleno.
4. Usa categorías amplias y estables para "topic" (por ejemplo: Vehículos, Motocicletas, Personas, Familia, Ubicación, Proyectos, Universidad, Estudio, Preferencias). Nunca uses el nombre del modelo o cilindraje como "topic".
5. Si el mensaje expresa propiedad de un objeto/vehículo, usa "entity" para el objeto completo y "relationship" como "Propiedad".
6. Si el mensaje menciona a un familiar o persona con su nombre y/o lugar de residencia, usa "entity" para el nombre de la persona, "relationship" para el vínculo o "Residencia" y "context" para el hecho completo.
7. NUNCA copies los datos de los ejemplos ficticios; extrae solo del MENSAJE.
8. Si no hay información nueva y útil, devuelve [].

Ejemplos ficticios solo de formato:
[
  {{
    "topic": "Vehículos",
    "entity": "Bicicleta roja",
    "relationship": "Propiedad",
    "context": "Propiedad de Ana."
  }},
  {{
    "topic": "Familia",
    "entity": "Camila",
    "relationship": "Hermana menor",
    "context": "Hermana menor del usuario; vive en Medellín."
  }}
]

Devuelve exclusivamente una lista JSON:
"""

            if self.debug:
                logger.debug("Nexus analizando contexto...")

            response = self.client.chat(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                options={"temperature": 0.0, "num_predict": 512},
            )

            raw_output = response["message"]["content"]
            data = _extract_json_list(raw_output)
            if self.debug and not data:
                logger.debug(
                    "Extracción contextual vacía o no-JSON para %r: %s",
                    message_clean,
                    _strip_think_blocks(raw_output)[:300],
                )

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