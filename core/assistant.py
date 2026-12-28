import json
import logging
import re
import unicodedata

from config import Settings
from core.memory import Memory
from core.web_search import WebSearcher
from local.local_brain import (
    LocalBrain,
    _FAKE_CONFIRM_RE,
    _extract_json_list,
    _strip_think_blocks,
)

logger = logging.getLogger(__name__)

_TOPIC_CANONICAL_MAP = {
    "familia": "Familia",
    "ubicacion": "Ubicación",
    "ubicación": "Ubicación",
    "residencia": "Ubicación",
    "moto": "Motocicletas",
    "motos": "Motocicletas",
    "motocicleta": "Motocicletas",
    "motocicletas": "Motocicletas",
    "vehiculo": "Vehículos",
    "vehículos": "Vehículos",
    "vehiculos": "Vehículos",
    "persona": "Personas",
    "personas": "Personas",
    "proyecto": "Proyectos",
    "proyectos": "Proyectos",
    "universidad": "Universidad",
    "estudio": "Estudio",
    "estudios": "Estudio",
    "estudios y actividades": "Estudio",
    "preferencias": "Preferencias",
    "preferencia": "Preferencias",
}

_VEHICLE_TOPICS = {"motocicletas", "vehiculos"}

_LEADING_ARTICLE_RE = re.compile(
    r"^(?:el|la|los|las|un|una|unos|unas|su|sus)\s+",
    flags=re.IGNORECASE,
)

_VEHICLE_REPLACE_RE = re.compile(
    r"\b(?P<owner>[a-záéíóúñ]{2,})\s+"
    r"(?:vendio|vendió|cambio|cambió|reemplazo|reemplazó)\s+"
    r"(?:la|el|su|una|un)?\s*(?P<old_vehicle>.+?)\s+"
    r"(?:y\s+ahora\s+(?:tiene|maneja|usa)|por\s+(?:una|un|el|la)?)\s+"
    r"(?P<new_vehicle>.+)$",
    flags=re.IGNORECASE,
)

_VEHICLE_EXPLICIT_SWAP_RE = re.compile(
    r"\b(?:cambia|actualiza|corrige)\s+(?:la\s+moto|el\s+vehiculo|el\s+vehículo)?\s*"
    r"(?P<old_vehicle>.+?)\s*(?:,?\s*(?:ya\s+que\s+(?:el|ella|kike)?\s*(?:tiene\s+nuevamente|volvio\s+a\s+tener|recupero)|por)\s+)"
    r"(?P<new_vehicle>.+)$",
    flags=re.IGNORECASE,
)

_VEHICLE_RETURN_RE = re.compile(
    r"\b(?:(?P<owner>[a-záéíóúñ]{2,})\s+)?(?:volvio|volvió|regreso|regresó)\s+a\s+tener\s+"
    r"(?:la|el|su|una|un)?\s*(?P<vehicle>.+)$",
    flags=re.IGNORECASE,
)


def _extract_json_object(text: str) -> dict:
    cleaned = re.sub(r"```(?:json)?|```", "", _strip_think_blocks(text)).strip()
    decoder = json.JSONDecoder()
    for i, ch in enumerate(cleaned):
        if ch == "{":
            try:
                data, _ = decoder.raw_decode(cleaned[i:])
                if isinstance(data, dict):
                    return data
            except json.JSONDecodeError:
                continue
    return {}


class PersonalAssistant:

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings.from_env()
        self.brain = LocalBrain(
            model=self.settings.ollama_model,
            host=self.settings.ollama_host,
            max_history=self.settings.max_history,
            debug=self.settings.debug,
        )
        self.memory = Memory(database_path=self.settings.database_path)
        self.web_searcher = WebSearcher(default_max_results=4, region="co-es")
        self.pending_action = None

    def close(self):
        if hasattr(self, "memory") and self.memory:
            self.memory.close()

    def _system_state_entry(self, web_search_active: bool = False) -> tuple[str, str]:
        """Inventario real del sistema para anclar respuestas y evitar contradicciones."""
        memories = self.memory.get_memories_with_ids()
        projects = self.memory.get_projects()
        pending_type = self.pending_action["type"] if self.pending_action else "ninguna"
        pending_projects = [p[1] for p in projects if (p[6] or "").strip()]
        pending_label = ", ".join(pending_projects[:3]) if pending_projects else "ninguno"
        web_status = "activa (consulta puntual)" if web_search_active else "disponible bajo demanda"

        summary = (
            f"Motor: ollama:{self.settings.ollama_model}. "
            f"Persistencia: sqlite ({len(memories)} recuerdos, {len(projects)} proyectos). "
            f"Acción pendiente: {pending_type}. "
            f"Proyectos con pendientes: {pending_label}. "
            f"Módulos activos: local_brain, memory, confirmaciones, web_search ({web_status}). "
            "Módulos inactivos: voz, ui, mysql. "
            "Memoria contextual: ya implementada y activa; no la marques como pendiente. "
            "Regla: no declares capacidades fuera de este inventario."
        )
        return ("estado_sistema", summary)

    def _is_status_query(self, message_lower: str) -> bool:
        normalized = self._normalize_text(message_lower)
        triggers = (
            "estas operativa",
            "estado del sistema",
            "diagnostico",
            "que modulos tienes",
            "modulos activos",
            "modulos inactivos",
        )
        return any(t in normalized for t in triggers)

    def _format_status_response(self) -> str:
        memories = self.memory.get_memories_with_ids()
        projects = self.memory.get_projects()
        pending = self.pending_action["type"] if self.pending_action else "ninguna"
        return (
            f"Núcleo local activo con {self.settings.ollama_model} y SQLite "
            f"({len(memories)} recuerdos, {len(projects)} proyectos). "
            "Activos: memoria, cerebro local, confirmaciones, búsqueda web autónoma. "
            "Inactivos: voz, interfaz gráfica, MySQL. "
            f"Acción pendiente: {pending}."
        )

    def _decide_web_search(self, message: str, history: list) -> str | None:
        """Deja que el propio LLM decida si buscar en internet y redacte la consulta limpia."""
        recent_context = [
            {"role": role, "content": content[:160]}
            for role, content in history[-2:]
        ]
        prompt = f"""
Responde ÚNICAMENTE con un objeto JSON válido (sin markdown, sin explicaciones).
Decide si MENSAJE necesita internet (noticias, ganadores, campeones, resultados, precios, clima, eventos recientes).
NO busques si es saludo, charla, creadores de Nexus, proyectos locales o memoria personal.

Formato exacto:
{{"search": true, "query": "consulta corta"}}
o
{{"search": false, "query": ""}}

HISTORIAL: {json.dumps(recent_context, ensure_ascii=False)}
MENSAJE: {message}
"""
        try:
            chat_kwargs = {
                "model": self.settings.ollama_model,
                "messages": [{"role": "user", "content": prompt}],
                "format": "json",
                "options": {"temperature": 0.0, "num_predict": 256},
            }
            try:
                response = self.brain.client.chat(think=False, **chat_kwargs)
            except TypeError:
                chat_kwargs.pop("format", None)
                response = self.brain.client.chat(**chat_kwargs)

            msg_obj = response.get("message", {}) if isinstance(response, dict) else {}
            raw = msg_obj.get("content") or ""
            data = _extract_json_object(raw)

            should_search = data.get("search") if "search" in data else data.get("buscar")
            query = (data.get("query") or "").strip()

            logger.info(
                "Web decider -> search=%s query=%r raw=%r",
                should_search,
                query,
                _strip_think_blocks(raw)[:160],
            )

            if isinstance(should_search, str):
                should_search = should_search.strip().lower() in ("true", "1", "si", "sí")

            if should_search is True and query:
                return query
            if should_search is False:
                return None

            norm = self._normalize_text(message)
            external_markers = (
                "campeon", "mundial", "ganador", "gano", "resultado",
                "partido", "final", "precio", "dolar", "clima", "noticia",
            )
            if any(m in norm for m in external_markers):
                fallback_query = re.sub(
                    r"^(?:dime|por ahora no|no,?\s*)?(?:quien|cual|que)\s+(?:fue|es|gano|ganó)\s+(?:el|la|los|las)?\s*",
                    "",
                    norm,
                ).strip(" ?¿!.")
                return fallback_query or norm
            return None
        except Exception as error:
            logger.warning("Error al decidir búsqueda web: %s", error)
            return None

    def _canonical_topic(self, topic: str) -> str:
        cleaned = (topic or "").strip()
        key = self._normalize_text(cleaned)
        return _TOPIC_CANONICAL_MAP.get(key, cleaned)

    def _select_relevant_contextual_memories(
        self,
        message: str,
        memories: list,
        limit: int = 30,
    ) -> list:
        """Prioriza coincidencias con el mensaje y rellena con los registros más recientes."""
        if not memories:
            return []

        keywords = [
            w for w in self._normalize_text(message).split()
            if len(w) >= 3
        ]
        scored = []
        for idx, mem in enumerate(memories):
            haystack = self._normalize_text(
                f"{mem[1]} {mem[2]} {mem[3]} {mem[4]}"
            )
            hits = sum(1 for kw in keywords if kw in haystack)
            scored.append((hits, idx, mem))

        scored.sort(key=lambda item: (-item[0], -item[1]))
        selected = [item[2] for item in scored[:limit]]
        selected.sort(key=lambda m: m[0])
        return selected

    def _save_contextual_memory_dedup(
        self,
        topic: str,
        entity: str,
        relationship: str,
        context: str,
        source_id: int | None = None,
    ) -> bool:
        canon_topic = self._canonical_topic(topic)
        norm_topic = self._normalize_text(canon_topic)
        norm_entity = self._normalize_text(entity)
        norm_rel = self._normalize_text(relationship)
        norm_ctx = self._normalize_text(context)

        existing = self.memory.get_contextual_memories(limit=200)
        for row in existing:
            r_topic = self._normalize_text(row[1])
            r_entity = self._normalize_text(row[2])
            r_rel = self._normalize_text(row[3])
            r_ctx = self._normalize_text(row[4])
            if (
                r_topic == norm_topic
                and r_entity == norm_entity
                and r_rel == norm_rel
                and r_ctx == norm_ctx
            ):
                logger.warning(
                    "Memoria contextual omitida por duplicado exacto: %s / %s",
                    canon_topic,
                    entity,
                )
                return False

        saved = self.memory.save_contextual_memory(
            topic=canon_topic,
            entity=entity.strip(),
            relationship=relationship.strip(),
            context=context.strip(),
            source_id=source_id,
        )
        if not saved:
            logger.warning(
                "Fallo al guardar memoria contextual en SQLite: %s / %s",
                canon_topic,
                entity,
            )
        return saved

    def _should_skip_intent_router(self, message_clean: str, norm_msg: str) -> bool:
        greetings = {
            "hola", "buenas", "buenos dias", "buenas tardes", "buenas noches",
            "hey", "que tal", "como estas", "como estas?", "todo bien",
        }
        if norm_msg in greetings:
            return True
        is_question = message_clean.endswith("?") or norm_msg.startswith((
            "que ", "quien ", "donde ", "cuando ", "como ", "cual ", "por que ",
        ))
        has_explicit_mutation = any(
            marker in norm_msg
            for marker in (
                "ya no", "ahora vive", "ahora esta", "se mudo", "corrijo",
                "escribiste mal", "reemplaza", "vendio", "compro",
                "volvio a tener", "cambia la moto", "actualiza la moto",
            )
        )
        return is_question and not has_explicit_mutation

    def _classify_intent(self, message: str, existing_memories: list) -> str:
        """Clasifica la intención de forma flexible sin listas rígidas de palabras clave."""
        memories_preview = [
            {
                "id": m[0],
                "topic": m[1],
                "entity": m[2],
                "relationship": m[3],
                "context": m[4],
            }
            for m in existing_memories
        ]

        prompt = f"""
Eres el enrutador de intenciones de Nexus. Clasifica el MENSAJE en UNA sola categoría:
- "update": el usuario corrige, reemplaza, vende, cambia o actualiza un dato que YA existe en RECUERDOS EXISTENTES.
- "save": el usuario afirma un hecho, dato personal, familiar, laboral o de propiedad (incluso si no está en RECUERDOS EXISTENTES o viene como "¿sabías que...?").
- "chat": saludo, pregunta pura de consulta, duda o charla sin afirmar datos nuevos ni corregir.

MENSAJE:
{message}

RECUERDOS EXISTENTES:
{json.dumps(memories_preview, ensure_ascii=False)}

Responde EXCLUSIVAMENTE con JSON:
{{"intent": "chat"}}
"""

        try:
            chat_kwargs = {
                "model": self.settings.ollama_model,
                "messages": [{"role": "user", "content": prompt}],
                "options": {"temperature": 0.0, "num_predict": 256},
            }
            try:
                response = self.brain.client.chat(think=False, **chat_kwargs)
            except TypeError:
                response = self.brain.client.chat(**chat_kwargs)

            msg_obj = response.get("message", {}) if isinstance(response, dict) else {}
            result = _strip_think_blocks(msg_obj.get("content") or "")
            data = _extract_json_object(result)
            intent = data.get("intent")
            if intent in ("update", "save", "chat"):
                return intent
            return "chat"
        except Exception as error:
            logger.warning("Error al clasificar intención: %s", error)
            return "chat"

    def _sanitize_history_content(self, role: str, content: str) -> str:
        if role != "assistant":
            return content
        if not _FAKE_CONFIRM_RE.search(content):
            return content
        lines = [
            line for line in content.splitlines()
            if not _FAKE_CONFIRM_RE.search(line)
        ]
        cleaned = "\n".join(lines).strip()
        return cleaned or "Respuesta previa sin confirmación de memoria."

    def _build_merged_history(self, message_clean: str) -> list:
        recent_limit = min(self.settings.max_history, 6)
        recent = self.memory.get_recent(limit=recent_limit)
        relevant = self.memory.search_conversations(message_clean, limit=4)

        merged = []
        seen = set()

        for conversation in reversed(relevant):
            role = conversation["role"]
            content = self._sanitize_history_content(role, conversation["content"])
            key = (role, content)
            if role in ("user", "assistant") and content.strip() and key not in seen:
                seen.add(key)
                merged.append((role, content))

        for role, raw_content in recent:
            content = self._sanitize_history_content(role, raw_content)
            key = (role, content)
            if role in ("user", "assistant") and content.strip() and key not in seen:
                seen.add(key)
                merged.append((role, content))

        return merged[-recent_limit:]

    def chat(self, message):
        message_clean = (message or "").strip()
        if not message_clean:
            return "En línea."

        message_lower = message_clean.lower()
        user_message_id = self.memory.save("user", message_clean)

        if self.pending_action:
            response = self._confirm_action(message_clean)
            self.memory.save("assistant", response)
            return response

        if self._is_status_query(message_lower):
            response = self._format_status_response()
            self.memory.save("assistant", response)
            return response

        if self._is_completion_message(message_lower):
            response = self._process_completed_task(message_clean)
            self.memory.save("assistant", response)
            return response

        if any(
            phrase in message_lower
            for phrase in (
                "qué proyectos tenemos",
                "que proyectos tenemos",
                "qué proyectos tienes",
                "que proyectos tienes",
                "lista de proyectos",
                "mis proyectos",
                "nuestros proyectos",
            )
        ):
            response = self._list_projects()
            self.memory.save("assistant", response)
            return response

        if any(
            phrase in message_lower
            for phrase in (
                "háblame del proyecto",
                "hablame del proyecto",
                "información del proyecto",
                "informacion del proyecto",
                "detalles del proyecto",
                "estado del proyecto",
            )
        ):
            response = self._search_project(message_clean)
            self.memory.save("assistant", response)
            return response

        if any(
            phrase in message_lower
            for phrase in (
                "qué tenemos pendiente",
                "que tenemos pendiente",
                "tareas pendientes",
                "qué falta por hacer",
                "que falta por hacer",
            )
        ):
            response = self._show_pending_tasks()
            self.memory.save("assistant", response)
            return response

        if any(
            phrase in message_lower
            for phrase in (
                "qué avances",
                "que avances",
                "historial de avances",
                "avances realizados",
                "qué hemos logrado",
                "que hemos logrado",
            )
        ):
            response = self._show_project_history(message_clean)
            self.memory.save("assistant", response)
            return response

        if any(
            phrase in message_lower
            for phrase in (
                "qué recuerdas",
                "que recuerdas",
                "qué sabes sobre",
                "que sabes sobre",
                "busca en tus recuerdos",
                "busca lo que te conté",
                "busca lo que te conte",
            )
        ):
            response = self._search_memories(message_clean)
            self.memory.save("assistant", response)
            return response

        if any(
            phrase in message_lower
            for phrase in (
                "olvida ese recuerdo",
                "elimina ese recuerdo",
                "borra ese recuerdo",
            )
        ):
            response = self._prepare_delete()
            self.memory.save("assistant", response)
            return response

        if any(
            phrase in message_lower
            for phrase in (
                "actualiza ese recuerdo",
                "actualiza tu memoria",
                "corrige ese recuerdo",
            )
        ):
            response = self._prepare_update()
            self.memory.save("assistant", response)
            return response

        history = self._build_merged_history(message_clean)

        memories_detected = self.brain.extract_memories(message_clean)
        for memory in memories_detected:
            self.memory.save_memory(memory["category"], memory["content"])

        all_contextual = self.memory.get_contextual_memories(limit=200)
        relevant_contextual = self._select_relevant_contextual_memories(
            message_clean,
            all_contextual,
            limit=30,
        )

        norm_msg = self._normalize_text(message_clean)
        update_markers = (
            "ya no", "ahora vive", "ahora esta", "se mudo",
            "cambio de", "corrijo", "escribiste mal", "no es ",
            "en realidad", "reemplaza", "vendio", "compro",
            "volvio a tener", "cambia la moto", "actualiza la moto",
        )
        save_markers = (
            "se llama", "vive en", "esta viviendo en", "trabajo en",
            "estudio en", "mi mama", "mi papa", "mi novia", "mi hermano",
            "mi hermana",
        )
        is_question = message_clean.endswith("?") or norm_msg.startswith((
            "que ", "quien ", "donde ", "cuando ", "como ", "cual ",
        ))

        if self._should_skip_intent_router(message_clean, norm_msg):
            intent = "chat"
        else:
            intent = self._classify_intent(message_clean, relevant_contextual)
            if intent == "chat" and not is_question:
                if relevant_contextual and any(m in norm_msg for m in update_markers):
                    intent = "update"
                elif any(m in norm_msg for m in save_markers):
                    intent = "save"
            elif is_question and intent == "save":
                intent = "chat"

        if self.settings.debug or self.brain.debug:
            logger.debug("Intent resuelto: %s", intent)

        update_miss_note = None

        if intent == "update" and relevant_contextual:
            updates = self._detect_contextual_updates(message_clean, relevant_contextual)
            if updates:
                update = updates[0]
                update["topic"] = self._canonical_topic(update["topic"])
                update["source_id"] = user_message_id
                self.pending_action = {
                    "type": "confirm_update_contextual_memory",
                    **update,
                }
                original = next(
                    (m for m in relevant_contextual if m[0] == update["memory_id"]),
                    None,
                )
                old_label = f"{original[3]} ({original[4]})" if original else "valor anterior"
                response = (
                    f"Detecté una corrección en memoria contextual #{update['memory_id']} "
                    f"({update['entity']}):\n"
                    f"Antes: {old_label}\n"
                    f"Ahora: {update['relationship']} ({update['context']})\n"
                    "Responde 'sí' para actualizar en SQLite o 'no' para cancelar."
                )
                self.memory.save("assistant", response)
                return response

            try:
                contextual_memories_detected = self.brain.extract_contextual_memories(
                    message_clean
                )
                for memory in contextual_memories_detected:
                    saved = self._save_contextual_memory_dedup(
                        topic=memory["topic"],
                        entity=memory["entity"],
                        relationship=memory["relationship"],
                        context=memory["context"],
                        source_id=user_message_id,
                    )
                    if saved and (self.settings.debug or self.brain.debug):
                        logger.debug(
                            "Nexus guardó recuerdo contextual tras update vacío: %s",
                            memory["entity"],
                        )
            except Exception as error:
                logger.warning("Error al guardar recuerdo tras update vacío: %s", error)

            update_miss_note = (
                "No existía un registro previo coincidente en SQLite para actualizar; "
                "NO finjas que actualizaste ningún recuerdo ni uses el formato "
                "'Actualizado recuerdo contextual #...' ni 'Confirmado en SQLite:'."
            )
        elif intent == "save":
            try:
                contextual_memories_detected = self.brain.extract_contextual_memories(
                    message_clean
                )
                if not contextual_memories_detected:
                    logger.warning(
                        "Extracción contextual vacía en intent=save para: %r",
                        message_clean,
                    )
                for memory in contextual_memories_detected:
                    saved = self._save_contextual_memory_dedup(
                        topic=memory["topic"],
                        entity=memory["entity"],
                        relationship=memory["relationship"],
                        context=memory["context"],
                        source_id=user_message_id,
                    )
                    if saved and (self.settings.debug or self.brain.debug):
                        logger.debug("Nexus guardó recuerdo contextual: %s", memory["entity"])
            except Exception as error:
                logger.warning("Error al guardar recuerdos contextuales: %s", error)

        web_search_active = False
        web_context_block = ""
        if intent == "chat":
            web_query = self._decide_web_search(message_clean, history)
            if web_query:
                web_search_active = True
                web_context_block = self.web_searcher.build_context_block(web_query)

        memories = [self._system_state_entry(web_search_active=web_search_active)]
        if update_miss_note:
            memories.append(("estado_sistema", update_miss_note))
        if web_context_block:
            memories.insert(0, (
                "instruccion_web",
                "PRIORIDAD: Responde la pregunta externa usando EXCLUSIVAMENTE [RESULTADOS DE INTERNET]. "
                "No repitas nombres de creadores ni cierres sobre Nexus si no se preguntó por ellos. "
                "Cita solo URLs https:// presentes en los resultados.",
            ))
            memories.insert(1, ("resultados_internet", web_context_block.strip()))
            prompt_history = []
        else:
            memories.extend(self.memory.get_memories()[:14])
            prompt_history = history

        if not web_context_block:
            projects = self.memory.get_projects()
            for project in projects[:5]:
                memories.append((
                    "proyecto",
                    (
                        f"Nombre: {project[1]}. "
                        f"Objetivo: {project[2]}. "
                        f"Tecnologías: {project[3]}. "
                        f"Decisiones: {project[4]}. "
                        f"Avances: {project[5]}. "
                        f"Pendientes: {project[6]}. "
                        f"Estado: {project[7]}."
                    ),
                ))

            try:
                contextual_memories = self.memory.search_contextual_memories(
                    message_clean,
                    limit=8,
                )
                for contextual_memory in contextual_memories:
                    memories.append((
                        "memoria contextual",
                        (
                            f"Tema: {contextual_memory['topic']}. "
                            f"Entidad: {contextual_memory['entity']}. "
                            f"Relación: {contextual_memory['relationship']}. "
                            f"Contexto: {contextual_memory['context']}."
                        ),
                    ))
            except Exception as error:
                logger.warning("No se pudieron recuperar recuerdos contextuales: %s", error)

        response = self.brain.reply(
            message_clean,
            history=prompt_history,
            memories=memories,
        )
        response_norm = self._normalize_text(response or "")
        already_warned = (
            "no pude confirmar" in response_norm
            or "no se emitio una confirmacion" in response_norm
            or "no encontre un registro" in response_norm
        )
        if update_miss_note and _FAKE_CONFIRM_RE.search(response or "") and not already_warned:
            logger.warning("Bloqueado eco falso de actualización tras update_miss_note.")
            response = (
                "No encontré un registro de vehículo compatible para actualizar en SQLite; "
                "no se modificó ningún recuerdo."
            )
        self.memory.save("assistant", response)
        return response

    def _confirm_action(self, message):
        answer = self._normalize_text(message)
        first_word = answer.split()[0] if answer else ""
        action = self.pending_action

        if answer in ("si", "confirmo", "dale", "ok", "correcto") or first_word in (
            "si",
            "confirmo",
            "dale",
            "ok",
            "correcto",
        ):
            self.pending_action = None
            action_type = action.get("type")

            if action_type == "confirm_complete_task":
                ok = self.memory.complete_project_task(
                    action["project_id"],
                    action["task"],
                )
                if ok:
                    return (
                        f"Registrado. Tarea '{action['task']}' cerrada "
                        f"en {action['project_name']}."
                    )
                return "Sin cambios: no pude completar la tarea en SQLite."

            if action_type == "confirm_delete_memory":
                ok = self.memory.delete_memory(action["memory_id"])
                if ok:
                    return f"Eliminado el recuerdo #{action['memory_id']}."
                return "Sin cambios: no pude eliminar ese recuerdo."

            if action_type == "confirm_update_memory":
                ok = self.memory.update_memory(
                    action["memory_id"],
                    action["category"],
                    action["content"],
                )
                if ok:
                    return f"Actualizado el recuerdo #{action['memory_id']}."
                return "Sin cambios: no pude actualizar ese recuerdo."

            if action_type == "confirm_update_contextual_memory":
                ok = self.memory.update_contextual_memory(
                    memory_id=action["memory_id"],
                    topic=self._canonical_topic(action["topic"]),
                    entity=action["entity"],
                    relationship=action["relationship"],
                    context=action["context"],
                    change_reason=action["reason"],
                    source_id=action.get("source_id"),
                )
                if ok:
                    return (
                        f"Actualizado recuerdo contextual #{action['memory_id']}: "
                        f"{action['entity']} -> {action['relationship']} ({action['context']})."
                    )
                return "Sin cambios: no pude actualizar ese recuerdo contextual en SQLite."

        if answer in ("no", "cancelar", "cancela", "nop") or first_word in (
            "no",
            "cancelar",
            "cancela",
            "nop",
        ):
            self.pending_action = None
            return "Cancelado. Sin cambios en memoria."

        action_label = action.get("type", "operación")
        return (
            f"Hay una confirmación abierta ({action_label}). "
            "Responde 'sí' para aplicar o 'no' para cancelar."
        )

    def _prepare_delete(self):
        memories = self.memory.get_memories_with_ids()
        if not memories:
            return "Sin recuerdos permanentes para eliminar."
        memory_id, category, content = memories[0]
        self.pending_action = {
            "type": "confirm_delete_memory",
            "memory_id": memory_id,
        }
        return (
            f"Pendiente de confirmación: eliminar recuerdo #{memory_id} "
            f"[{category}]: \"{content}\". ¿'sí' o 'no'?"
        )

    def _prepare_update(self):
        memories = self.memory.get_memories_with_ids()
        if not memories:
            return "Sin recuerdos permanentes para actualizar."
        memory_id, category, content = memories[0]
        self.pending_action = {
            "type": "confirm_update_memory",
            "memory_id": memory_id,
            "category": category,
            "content": content,
        }
        return (
            f"Pendiente de confirmación: actualizar recuerdo #{memory_id} [{category}]: "
            f"\"{content}\". ¿'sí' o 'no'?"
        )

    def _strip_leading_article(self, value: str) -> str:
        return _LEADING_ARTICLE_RE.sub("", (value or "").strip()).strip()

    def _format_entity_name(self, value: str) -> str:
        cleaned = self._strip_leading_article(value) or (value or "").strip()
        return " ".join(
            w.upper() if len(w) <= 3 and w.isalpha() else w.capitalize()
            for w in cleaned.split()
        )

    def _fallback_vehicle_replacement(self, message: str, memories: list) -> list:
        """Respaldo determinista para reemplazo, corrección o retorno de vehículo."""
        norm_msg = self._normalize_text(message)
        vehicle_candidates = [
            m for m in memories
            if self._normalize_text(self._canonical_topic(m[1])) in _VEHICLE_TOPICS
        ]
        if not vehicle_candidates:
            return []

        match = _VEHICLE_REPLACE_RE.search(norm_msg)
        if match:
            owner = match.group("owner").strip()
            old_vehicle = self._strip_leading_article(match.group("old_vehicle"))
            new_vehicle_raw = self._strip_leading_article(match.group("new_vehicle"))

            owner_matches = [
                m for m in vehicle_candidates
                if owner in self._normalize_text(f"{m[2]} {m[3]} {m[4]}")
            ]
            if not owner_matches:
                return []

            old_matches = [
                m for m in owner_matches
                if old_vehicle and old_vehicle in self._normalize_text(f"{m[2]} {m[4]}")
            ]
            target = old_matches[0] if len(old_matches) == 1 else (
                owner_matches[0] if len(owner_matches) == 1 else None
            )
            if not target:
                return []

            new_entity = self._format_entity_name(new_vehicle_raw or match.group("new_vehicle"))
            old_entity = self._format_entity_name(target[2])
            return [{
                "memory_id": target[0],
                "topic": self._canonical_topic(target[1]),
                "entity": new_entity,
                "relationship": target[3].strip() or "Propiedad",
                "context": (
                    f"Propiedad actual de {owner.capitalize()} "
                    f"(reemplaza {old_entity}, reportado como vendido)."
                ),
                "reason": "Respaldo determinista por reemplazo explícito de vehículo.",
                "evidence": message,
            }]

        swap_match = _VEHICLE_EXPLICIT_SWAP_RE.search(norm_msg)
        if swap_match:
            old_vehicle = self._strip_leading_article(swap_match.group("old_vehicle"))
            new_vehicle_raw = self._strip_leading_article(swap_match.group("new_vehicle"))
            candidates = [
                m for m in vehicle_candidates
                if "kike" in self._normalize_text(f"{m[2]} {m[3]} {m[4]}")
            ] or vehicle_candidates
            target = next(
                (m for m in candidates if old_vehicle and old_vehicle in self._normalize_text(f"{m[2]} {m[4]}")),
                candidates[0] if len(candidates) == 1 else None,
            )
            if not target:
                return []
            new_entity = self._format_entity_name(new_vehicle_raw or swap_match.group("new_vehicle"))
            old_entity = self._format_entity_name(target[2])
            return [{
                "memory_id": target[0],
                "topic": self._canonical_topic(target[1]),
                "entity": new_entity,
                "relationship": target[3].strip() or "Propiedad",
                "context": f"Propiedad actual de Kike (reemplaza {old_entity}).",
                "reason": "Respaldo determinista por corrección explícita de vehículo.",
                "evidence": message,
            }]

        return_match = _VEHICLE_RETURN_RE.search(norm_msg)
        if return_match:
            owner = (return_match.group("owner") or "kike").strip()
            vehicle_raw = self._strip_leading_article(return_match.group("vehicle"))
            candidates = [
                m for m in vehicle_candidates
                if owner in self._normalize_text(f"{m[2]} {m[3]} {m[4]}")
            ] or vehicle_candidates
            target = candidates[0] if len(candidates) == 1 else next(
                (m for m in candidates if owner == "kike"),
                None,
            )
            if not target:
                return []
            new_entity = self._format_entity_name(vehicle_raw or return_match.group("vehicle"))
            prev_entity = self._format_entity_name(target[2])
            return [{
                "memory_id": target[0],
                "topic": self._canonical_topic(target[1]),
                "entity": new_entity,
                "relationship": target[3].strip() or "Propiedad",
                "context": f"Propiedad actual de {owner.capitalize()} (retorna tras {prev_entity}).",
                "reason": "Respaldo determinista por retorno explícito de vehículo.",
                "evidence": message,
            }]

        return []

    def _detect_contextual_updates(self, message, memories):
        if not memories:
            return []

        memories_information = [
            {
                "id": memory[0],
                "topic": memory[1],
                "entity": memory[2],
                "relationship": memory[3],
                "context": memory[4],
            }
            for memory in memories
        ]

        prompt = f"""
Eres el módulo de actualización de memoria contextual de Nexus.

MENSAJE EXACTO DEL USUARIO:
{message}

RECUERDOS EXISTENTES:
{json.dumps(memories_information, ensure_ascii=False)}

Si el usuario corrige, reemplaza, vende o actualiza un recuerdo existente, devuelve EXCLUSIVAMENTE una lista JSON con elementos que contengan:
memory_id (int), topic (str), entity (str), relationship (str), context (str), reason (str), evidence (str).

Reglas críticas:
1. NO asocies cambios de vehículos/motocicletas a registros de personas, familia o ubicación.
2. Si el mensaje indica que una persona vendió, cambió o reemplazó un vehículo por otro y existe un registro de vehículo/motocicleta de esa misma persona, propón actualizar ese memory_id (actualizando entity al vehículo vigente y reflejando el anterior como vendido/reemplazado en context).
3. Conserva el topic canónico del registro original salvo que sea claramente erróneo.

Ejemplo ficticio solo de formato:
[
  {{
    "memory_id": 99,
    "topic": "Vehículos",
    "entity": "Bicicleta azul",
    "relationship": "Propiedad",
    "context": "Propiedad de Ana (reemplaza bicicleta roja).",
    "reason": "El usuario indicó un cambio de vehículo.",
    "evidence": "cambió su bicicleta roja por una azul"
  }}
]

NUNCA copies el ejemplo ficticio. Si no hay corrección explícita sobre un registro compatible, devuelve [].
"""

        try:
            chat_kwargs = {
                "model": self.settings.ollama_model,
                "messages": [{"role": "user", "content": prompt}],
                "options": {"temperature": 0.0, "num_predict": 1024},
            }
            try:
                response = self.brain.client.chat(think=False, **chat_kwargs)
            except TypeError:
                response = self.brain.client.chat(**chat_kwargs)

            msg_obj = response.get("message", {}) if isinstance(response, dict) else {}
            raw_content = msg_obj.get("content") or ""
            result = _strip_think_blocks(raw_content)

            if not result.strip():
                thinking_preview = (msg_obj.get("thinking") or "")[:200]
                logger.warning(
                    "Corrección contextual sin content (posible saturación en thinking). preview=%r",
                    thinking_preview,
                )
                return self._fallback_vehicle_replacement(message, memories)

            data = _extract_json_list(result)
            if not isinstance(data, list) or not data:
                return self._fallback_vehicle_replacement(message, memories)

            existing_ids = {memory[0] for memory in memories}
            valid_updates = []
            processed_ids = set()
            vehicle_words = {
                "moto", "motocicleta", "vehiculo", "hero", "hunk", "pulsar",
                "bajaj", "honda", "nx", "cb190", "suzuki", "sx", "gixxer",
                "vendio", "compro", "cambio", "reemplazo",
            }

            for item in data:
                if not isinstance(item, dict):
                    continue

                raw_id = item.get("memory_id")
                try:
                    memory_id = int(raw_id)
                except (TypeError, ValueError):
                    continue

                topic = item.get("topic")
                entity = item.get("entity")
                relationship = item.get("relationship")
                context = item.get("context")
                reason = item.get("reason")
                evidence = item.get("evidence") or message

                if memory_id not in existing_ids or memory_id in processed_ids:
                    continue
                if not all(
                    isinstance(value, str) and value.strip()
                    for value in (topic, entity, relationship, context, reason)
                ):
                    continue

                original_memory = next(m for m in memories if m[0] == memory_id)

                msg_tokens = {
                    t for t in self._normalize_text(f"{message} {entity} {context}").split()
                    if len(t) >= 3
                }
                orig_tokens = {
                    t for t in self._normalize_text(
                        f"{original_memory[1]} {original_memory[2]} {original_memory[3]} {original_memory[4]}"
                    ).split()
                    if len(t) >= 3
                }

                msg_has_vehicle = bool(msg_tokens & vehicle_words)
                orig_has_vehicle = bool(orig_tokens & vehicle_words)

                if msg_has_vehicle and not orig_has_vehicle:
                    continue

                if not (msg_tokens & orig_tokens):
                    continue

                canon_topic = self._canonical_topic(original_memory[1] or topic)
                clean_entity = self._format_entity_name(entity)
                clean_rel = relationship.strip()
                clean_ctx = context.strip()

                if (
                    self._normalize_text(clean_entity) == self._normalize_text(original_memory[2])
                    and self._normalize_text(clean_rel) == self._normalize_text(original_memory[3])
                    and self._normalize_text(clean_ctx) == self._normalize_text(original_memory[4])
                ):
                    continue

                valid_updates.append({
                    "memory_id": memory_id,
                    "topic": canon_topic,
                    "entity": clean_entity,
                    "relationship": clean_rel,
                    "context": clean_ctx,
                    "reason": reason.strip(),
                    "evidence": evidence.strip() if isinstance(evidence, str) else message,
                })
                processed_ids.add(memory_id)

            return valid_updates or self._fallback_vehicle_replacement(message, memories)

        except Exception as error:
            logger.warning("Error al detectar correcciones contextuales: %s", error)
            return self._fallback_vehicle_replacement(message, memories)

    def _is_completion_message(self, message):
        phrases = (
            "terminamos", "ya terminamos", "hemos terminado", "he terminado",
            "termine de", "terminé de", "completamos", "he completado",
            "hemos completado", "ya completé", "ya complete", "finalizamos",
            "ya finalizamos", "quedó terminado", "quedo terminado",
            "ya está listo", "ya esta listo", "ya quedó listo", "ya quedo listo",
        )
        return any(phrase in message for phrase in phrases)

    def _process_completed_task(self, message):
        projects = self.memory.get_projects()
        if not projects:
            return "Sin proyectos registrados."

        project_information = []
        for project in projects:
            project_history = self.memory.get_project_history(project[0], limit=20)
            project_information.append({
                "id": project[0],
                "name": project[1],
                "objective": project[2],
                "progress": project[5],
                "pending_tasks": project[6],
                "history": [
                    {"description": item[2], "completed_task": item[3]}
                    for item in project_history
                ],
            })

        prompt = f"""
        Eres Nexus, un asistente personal que administra
        proyectos y conserva un historial de sus avances.

        MENSAJE DEL USUARIO:
        {message}

        INFORMACIÓN DE LOS PROYECTOS:
        {json.dumps(project_information, ensure_ascii=False)}

        Responde EXCLUSIVAMENTE con JSON usando una de estas acciones:
- complete_task: {{"action": "complete_task", "project": "...", "task": "...", "work": null}}
- progress: {{"action": "progress", "project": "...", "task": null, "work": "..."}}
- uncertain: {{"action": "uncertain", "project": null, "task": null, "work": null}}
        """

        try:
            result = _strip_think_blocks(
                self.brain.reply(prompt, history=[], memories=[])
            )
            data = _extract_json_object(result)
            if not data:
                return "Lectura ambigua; sin cambios en el historial."
        except (ValueError, TypeError, json.JSONDecodeError):
            return "Clasificación inválida; memoria sin cambios."

        action = data.get("action")
        project_name = data.get("project")

        if action == "uncertain":
            return "Falta contexto para asociar el cierre. Indica proyecto y tarea."

        project = next(
            (
                item for item in projects
                if project_name and item[1].casefold() == project_name.casefold()
            ),
            None,
        )
        if not project:
            return "Proyecto no identificado; memoria sin cambios."

        if action == "complete_task":
            completed_task = data.get("task")
            if not completed_task:
                return "No logré aislar la tarea cerrada; memoria sin cambios."

            pending_parts = [
                part.strip()
                for part in re.split(r"[,;\n]+", project[6] or "")
                if part.strip()
            ]
            normalized_task = self._normalize_text(completed_task).rstrip(".")
            matching_task = next(
                (
                    task for task in pending_parts
                    if self._normalize_text(task).rstrip(".") == normalized_task
                ),
                None,
            )
            if not matching_task:
                return (
                    f"Sin coincidencia exacta en pendientes de {project[1]}. "
                    "Memoria sin cambios."
                )

            self.pending_action = {
                "type": "confirm_complete_task",
                "project_id": project[0],
                "project_name": project[1],
                "task": matching_task,
            }
            return (
                f"Cierre preliminar en {project[1]}: {matching_task}. "
                "Confirma con 'sí' para marcarla o 'no' para mantenerla."
            )

        if action == "progress":
            work = data.get("work")
            if not work or not isinstance(work, str):
                return "No pude aislar el avance; memoria sin cambios."

            normalized_message = self._normalize_text(message)
            normalized_work = self._normalize_text(work)
            if not normalized_work or normalized_work not in normalized_message:
                return "El avance no coincide con el texto original; memoria sin cambios."

            description = f"Avance realizado: {work.strip()}"
            existing_history = self.memory.get_project_history(project[0], limit=100)
            normalized_description = self._normalize_text(description)

            if any(self._normalize_text(item[2]) == normalized_description for item in existing_history):
                return f"Duplicado omitido: '{work}' ya consta en {project[1]}."

            registered = self.memory.add_project_history(project[0], description)
            if not registered:
                return "Fallo al escribir el avance en SQLite."

            return (
                f"Anotado en {project[1]}: {work.strip()}. "
                "Pendientes generales conservados."
            )

        return "Acción no reconocida; memoria sin cambios."

    def _normalize_text(self, text):
        text = unicodedata.normalize("NFD", (text or "").lower())
        text = "".join(
            character for character in text
            if unicodedata.category(character) != "Mn"
        )
        return " ".join(text.split())

    def _list_projects(self):
        projects = self.memory.get_projects()
        if not projects:
            return "Sin proyectos registrados."

        response = "Proyectos activos:\n"
        for project in projects:
            response += (
                f"\nID: {project[0]}"
                f"\nNombre: {project[1]}"
                f"\nObjetivo: {project[2]}"
                f"\nTecnologías: {project[3]}"
                f"\nDecisiones: {project[4]}"
                f"\nAvances: {project[5]}"
                f"\nPendientes: {project[6]}"
                f"\nEstado: {project[7]}\n"
            )
        return response

    def _search_project(self, message):
        projects = self.memory.get_projects()
        if not projects:
            return "Sin proyectos registrados."

        message_lower = message.lower()
        selected_project = next(
            (project for project in projects if project[1].lower() in message_lower),
            None,
        )
        if not selected_project:
            return "Proyecto no identificado; especifica el nombre."

        project = selected_project
        return (
            f"Ficha de {project[1]}:\n"
            f"\nObjetivo: {project[2]}"
            f"\nTecnologías: {project[3]}"
            f"\nDecisiones: {project[4]}"
            f"\nAvances: {project[5]}"
            f"\nPendientes: {project[6]}"
            f"\nEstado: {project[7]}"
        )

    def _show_pending_tasks(self):
        projects = self.memory.get_projects()
        if not projects:
            return "Sin proyectos registrados."

        response = "Pendientes registrados:\n"
        found_tasks = False
        for project in projects:
            if (project[6] or "").strip():
                found_tasks = True
                response += f"\nProyecto: {project[1]}\nPendientes: {project[6]}\n"

        if not found_tasks:
            return "Sin tareas pendientes."
        return response

    def _show_project_history(self, message):
        projects = self.memory.get_projects()
        if not projects:
            return "Sin proyectos registrados."

        message_lower = self._normalize_text(message)
        selected_project = next(
            (
                project for project in projects
                if self._normalize_text(project[1]) in message_lower
            ),
            None,
        )
        if not selected_project:
            if len(projects) == 1:
                selected_project = projects[0]
            else:
                return "Hay más de un proyecto; indica cuál consultar."

        history = self.memory.get_project_history(selected_project[0], limit=50)
        if not history:
            return f"{selected_project[1]} sin entradas en su historial."

        response = f"Historial de {selected_project[1]}:\n"
        for item in reversed(history):
            description = item[2]
            completed_task = item[3]
            response += f"\n- {description}"
            if completed_task:
                response += f"\n  Tarea completada: {completed_task}"
            response += "\n"
        return response

    def _search_memories(self, message):
        words = self._normalize_text(message).split()
        ignored_words = {
            "que", "recuerdas", "recuerdo", "sabes", "sobre",
            "busca", "buscar", "en", "tus", "mis", "los", "las",
            "recuerdos", "lo", "te", "conte", "contaste", "mi",
            "de", "del", "la", "el", "un", "una", "por", "favor",
        }
        keywords = [w for w in words if len(w) >= 4 and w not in ignored_words]

        if not keywords:
            permanent_memories = self.memory.get_memories_with_ids()
        else:
            found_memories = {}
            for keyword in keywords:
                for memory_id, category, content in self.memory.search_memories(keyword):
                    found_memories[memory_id] = (memory_id, category, content)
            permanent_memories = list(found_memories.values())

        contextual_memories = self.memory.search_contextual_memories(message, limit=10)

        if not permanent_memories and not contextual_memories:
            return "Sin coincidencias en memoria."

        response = "Registros recuperados:\n"

        if permanent_memories:
            response += "\nRECUERDOS IMPORTANTES:\n"
            for memory_id, category, content in permanent_memories:
                response += f"\nID: {memory_id}\nCategoría: {category}\nContenido: {content}\n"

        if contextual_memories:
            response += "\nMEMORIA CONTEXTUAL:\n"
            for item in contextual_memories:
                response += (
                    f"\nID: {item['id']}"
                    f"\nTema: {item['topic']}"
                    f"\nEntidad: {item['entity']}"
                    f"\nRelación: {item['relationship']}"
                    f"\nContexto: {item['context']}\n"
                )

        return response