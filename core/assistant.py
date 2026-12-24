import json
import logging
import re
import unicodedata

from config import Settings
from core.memory import Memory
from local.local_brain import LocalBrain, _strip_think_blocks

logger = logging.getLogger(__name__)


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
        self.pending_action = None

    def close(self):
        if hasattr(self, "memory") and self.memory:
            self.memory.close()

    # Procesar los mensajes del usuario
    def chat(self, message):
        message_clean = (message or "").strip()
        if not message_clean:
            return "Estoy escuchando."

        message_lower = message_clean.lower()

        # Guardar siempre el turno del usuario para mantener historial coherente
        user_message_id = self.memory.save("user", message_clean)

        # Comprobar si existe una operación pendiente
        if self.pending_action:
            response = self._confirm_action(message_clean)
            self.memory.save("assistant", response)
            return response

        # Detectar posibles tareas terminadas
        if self._is_completion_message(message_lower):
            response = self._process_completed_task(message_clean)
            self.memory.save("assistant", response)
            return response

        # Consultar proyectos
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

        # Consultar detalles de un proyecto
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

        # Consultar tareas pendientes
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

        # Consultar historial de avances de proyectos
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

        # Consultar recuerdos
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

        # Eliminar recuerdos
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

        # Actualizar recuerdos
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

        # Recuperar conversaciones recientes
        history = self.memory.get_recent(limit=self.settings.max_history)

        # Recuperar conversaciones anteriores relevantes
        relevant_conversations = self.memory.search_conversations(
            message_clean,
            limit=6,
        )
        recent_set = {(role, content) for role, content in history}
        for conversation in reversed(relevant_conversations):
            role = conversation["role"]
            content = conversation["content"]
            if (role, content) not in recent_set:
                history.insert(0, (role, content))
                recent_set.add((role, content))

        # Identificar y guardar nuevos recuerdos permanentes
        memories_detected = self.brain.extract_memories(message_clean)
        for memory in memories_detected:
            self.memory.save_memory(memory["category"], memory["content"])

        # Marcadores fuertes de corrección (evita bloquear recuerdos nuevos en frases cotidianas)
        strong_correction_markers = (
            "ya no",
            "ahora tengo",
            "ahora mi",
            "me equivoqué",
            "me equivoque",
            "corrijo",
            "en realidad",
            "antes tenía",
            "antes tenia",
            "cambié",
            "cambie",
        )
        is_correction = any(marker in message_lower for marker in strong_correction_markers)

        if is_correction:
            existing_memories = self.memory.get_contextual_memories(limit=100)
            message_normalized = self._normalize_text(message_clean)
            relevant_memories = []

            for memory in existing_memories:
                entity_normalized = self._normalize_text(memory[2])
                relationship_normalized = self._normalize_text(memory[3])

                if relationship_normalized in (
                    "no propiedad",
                    "no es propiedad",
                    "no posee",
                    "no pertenece",
                ):
                    continue

                if entity_normalized and entity_normalized in message_normalized:
                    relevant_memories.append(memory)

            updates = self._detect_contextual_updates(message_clean, relevant_memories)
            processed_ids = set()

            for update in updates:
                memory_id = update["memory_id"]
                if memory_id in processed_ids:
                    continue
                processed_ids.add(memory_id)

                updated = self.memory.update_contextual_memory(
                    memory_id=memory_id,
                    topic=update["topic"],
                    entity=update["entity"],
                    relationship=update["relationship"],
                    context=update["context"],
                    change_reason=update["reason"],
                    source_id=user_message_id,
                )
                if updated and self.settings.debug:
                    logger.debug("Nexus actualizó recuerdo contextual: %s", update["entity"])
        else:
            try:
                contextual_memories_detected = self.brain.extract_contextual_memories(
                    message_clean
                )
                for memory in contextual_memories_detected:
                    saved = self.memory.save_contextual_memory(
                        topic=memory["topic"],
                        entity=memory["entity"],
                        relationship=memory["relationship"],
                        context=memory["context"],
                        source_id=user_message_id,
                    )
                    if saved and self.settings.debug:
                        logger.debug("Nexus guardó recuerdo contextual: %s", memory["entity"])
            except Exception as error:
                logger.warning("Error al guardar recuerdos contextuales: %s", error)

        # Construir contexto acotado para no saturar qwen3:4b
        memories = list(self.memory.get_memories()[:15])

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
            history=history,
            memories=memories,
        )
        self.memory.save("assistant", response)
        return response

    def _confirm_action(self, message):
        answer = self._normalize_text(message)
        action = self.pending_action

        if answer in ("si", "sí", "confirmo", "dale", "ok", "correcto"):
            self.pending_action = None
            action_type = action.get("type")

            if action_type == "confirm_complete_task":
                ok = self.memory.complete_project_task(
                    action["project_id"],
                    action["task"],
                )
                if ok:
                    return (
                        f"Listo. Marqué como completada la tarea "
                        f"'{action['task']}' en el proyecto {action['project_name']}."
                    )
                return "No pude completar la tarea en la base de datos."

            if action_type == "confirm_delete_memory":
                ok = self.memory.delete_memory(action["memory_id"])
                if ok:
                    return f"Recuerdo #{action['memory_id']} eliminado."
                return "No pude eliminar ese recuerdo."

            if action_type == "confirm_update_memory":
                ok = self.memory.update_memory(
                    action["memory_id"],
                    action["category"],
                    action["content"],
                )
                if ok:
                    return f"Recuerdo #{action['memory_id']} actualizado."
                return "No pude actualizar ese recuerdo."

        if answer in ("no", "cancelar", "cancela", "nop"):
            self.pending_action = None
            return "Entendido, operación cancelada. No modifiqué tu memoria."

        return "Responde 'sí' para confirmar o 'no' para cancelar la operación pendiente."

    def _prepare_delete(self):
        memories = self.memory.get_memories_with_ids()
        if not memories:
            return "No tengo recuerdos importantes guardados para eliminar."
        memory_id, category, content = memories[0]
        self.pending_action = {
            "type": "confirm_delete_memory",
            "memory_id": memory_id,
        }
        return (
            f"¿Confirmas que quieres eliminar el recuerdo #{memory_id} "
            f"[{category}]: \"{content}\"? Responde 'sí' o 'no'."
        )

    def _prepare_update(self):
        memories = self.memory.get_memories_with_ids()
        if not memories:
            return "No tengo recuerdos importantes guardados para actualizar."
        memory_id, category, content = memories[0]
        self.pending_action = {
            "type": "confirm_update_memory",
            "memory_id": memory_id,
            "category": category,
            "content": content,
        }
        return (
            f"Tengo listo para actualizar el recuerdo #{memory_id} [{category}]: "
            f"\"{content}\". Responde 'sí' para confirmar o 'no' para cancelar."
        )

    # Detectar correcciones explícitas de recuerdos contextuales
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

Devuelve exclusivamente una lista JSON con elementos que contengan:
memory_id, topic, entity, relationship, context, reason, evidence.
Si no hay corrección explícita, devuelve [].
"""

        try:
            result = _strip_think_blocks(
                self.brain.reply(prompt, history=[], memories=[])
            )
            if self.settings.debug:
                logger.debug("Respuesta corrección contextual: %s", result)

            start = result.find("[")
            end = result.rfind("]")
            if start == -1 or end == -1:
                return []

            data = json.loads(result[start : end + 1])
            if not isinstance(data, list):
                return []

            existing_ids = {memory[0] for memory in memories}
            normalized_message = self._normalize_text(message)
            valid_updates = []
            processed_ids = set()

            for item in data:
                if not isinstance(item, dict):
                    continue

                memory_id = item.get("memory_id")
                topic = item.get("topic")
                entity = item.get("entity")
                relationship = item.get("relationship")
                context = item.get("context")
                reason = item.get("reason")
                evidence = item.get("evidence")

                if not isinstance(memory_id, int) or memory_id not in existing_ids:
                    continue
                if memory_id in processed_ids:
                    continue
                if not all(
                    isinstance(value, str) and value.strip()
                    for value in (topic, entity, relationship, context, reason, evidence)
                ):
                    continue
                if self._normalize_text(evidence) not in normalized_message:
                    continue

                original_memory = next(m for m in memories if m[0] == memory_id)
                if self._normalize_text(entity) == self._normalize_text(original_memory[2]):
                    continue

                valid_updates.append({
                    "memory_id": memory_id,
                    "topic": topic.strip(),
                    "entity": entity.strip(),
                    "relationship": relationship.strip(),
                    "context": context.strip(),
                    "reason": reason.strip(),
                    "evidence": evidence.strip(),
                })
                processed_ids.add(memory_id)

            return valid_updates

        except Exception as error:
            logger.warning("Error al detectar correcciones contextuales: %s", error)
            return []

    # Detectar expresiones de finalización
    def _is_completion_message(self, message):
        phrases = (
            "terminamos", "ya terminamos", "hemos terminado", "he terminado",
            "termine de", "terminé de", "completamos", "he completado",
            "hemos completado", "ya completé", "ya complete", "finalizamos",
            "ya finalizamos", "quedó terminado", "quedo terminado",
            "ya está listo", "ya esta listo", "ya quedó listo", "ya quedo listo",
        )
        return any(phrase in message for phrase in phrases)

    # Interpretar avances y tareas terminadas
    def _process_completed_task(self, message):
        projects = self.memory.get_projects()
        if not projects:
            return "No tengo proyectos registrados."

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
            start = result.find("{")
            end = result.rfind("}")
            if start == -1 or end == -1:
                return "No pude interpretar el avance con seguridad."
            data = json.loads(result[start : end + 1])
        except (ValueError, TypeError, json.JSONDecodeError):
            return "No pude interpretar correctamente la respuesta."

        action = data.get("action")
        project_name = data.get("project")

        if action == "uncertain":
            return (
                "No pude identificar con suficiente seguridad "
                "el proyecto o el trabajo terminado.\n\n"
                "¿Puedes darme un poco más de contexto?"
            )

        project = next(
            (
                item for item in projects
                if project_name and item[1].casefold() == project_name.casefold()
            ),
            None,
        )
        if not project:
            return (
                "No pude identificar el proyecto correctamente. "
                "No he modificado tu memoria."
            )

        if action == "complete_task":
            completed_task = data.get("task")
            if not completed_task:
                return "No pude identificar la tarea que posiblemente terminaste."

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
                    "La tarea identificada no coincide exactamente "
                    "con una tarea pendiente.\n\n"
                    "No he modificado tu memoria."
                )

            self.pending_action = {
                "type": "confirm_complete_task",
                "project_id": project[0],
                "project_name": project[1],
                "task": matching_task,
            }
            return (
                f"He identificado que posiblemente terminaste "
                f"una tarea del proyecto {project[1]}:\n\n"
                f"**{matching_task}**\n\n"
                "¿Confirmas que está completamente terminada?\n\n"
                "Responde 'sí' para completar la tarea "
                "o 'no' para conservarla pendiente."
            )

        if action == "progress":
            work = data.get("work")
            if not work or not isinstance(work, str):
                return "No pude identificar el avance específico."

            normalized_message = self._normalize_text(message)
            normalized_work = self._normalize_text(work)
            if not normalized_work or normalized_work not in normalized_message:
                return (
                    "No pude verificar que el avance identificado "
                    "corresponda a lo que mencionaste. "
                    "No he modificado tu memoria."
                )

            description = f"Avance realizado: {work.strip()}"
            existing_history = self.memory.get_project_history(project[0], limit=100)
            normalized_description = self._normalize_text(description)

            if any(self._normalize_text(item[2]) == normalized_description for item in existing_history):
                return (
                    f"El avance '{work}' ya aparece en el historial "
                    f"del proyecto {project[1]}.\n\n"
                    "No he creado un registro duplicado."
                )

            registered = self.memory.add_project_history(project[0], description)
            if not registered:
                return "No pude registrar el avance en la memoria."

            return (
                f"He registrado un nuevo avance en el proyecto {project[1]}.\n\n"
                f"Avance registrado: {work.strip()}\n\n"
                "He conservado las tareas generales pendientes, "
                "porque este avance no significa necesariamente "
                "que estén terminadas."
            )

        return "No pude determinar qué operación debía realizar."

    # Normalizar texto para comparar
    def _normalize_text(self, text):
        text = unicodedata.normalize("NFD", (text or "").lower())
        text = "".join(
            character for character in text
            if unicodedata.category(character) != "Mn"
        )
        return " ".join(text.split())

    # Mostrar todos los proyectos
    def _list_projects(self):
        projects = self.memory.get_projects()
        if not projects:
            return "Todavía no tengo proyectos registrados."

        response = "Estos son los proyectos que tengo registrados:\n"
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

    # Buscar un proyecto por su nombre
    def _search_project(self, message):
        projects = self.memory.get_projects()
        if not projects:
            return "Todavía no tengo proyectos registrados."

        message_lower = message.lower()
        selected_project = next(
            (project for project in projects if project[1].lower() in message_lower),
            None,
        )
        if not selected_project:
            return "No pude identificar el proyecto. Indícame su nombre."

        project = selected_project
        return (
            f"Información del proyecto: {project[1]}\n"
            f"\nObjetivo: {project[2]}"
            f"\nTecnologías: {project[3]}"
            f"\nDecisiones: {project[4]}"
            f"\nAvances: {project[5]}"
            f"\nPendientes: {project[6]}"
            f"\nEstado: {project[7]}"
        )

    # Mostrar tareas pendientes de todos los proyectos
    def _show_pending_tasks(self):
        projects = self.memory.get_projects()
        if not projects:
            return "No tengo proyectos registrados."

        response = "Estas son las tareas pendientes:\n"
        found_tasks = False
        for project in projects:
            if (project[6] or "").strip():
                found_tasks = True
                response += f"\nProyecto: {project[1]}\nPendientes: {project[6]}\n"

        if not found_tasks:
            return "No hay tareas pendientes registradas."
        return response

    # Consultar el historial real de avances de un proyecto
    def _show_project_history(self, message):
        projects = self.memory.get_projects()
        if not projects:
            return "Todavía no tengo proyectos registrados."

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
                return "¿De qué proyecto quieres consultar el historial de avances?"

        history = self.memory.get_project_history(selected_project[0], limit=50)
        if not history:
            return (
                f"El proyecto {selected_project[1]} "
                "todavía no tiene avances registrados en su historial."
            )

        response = f"Este es el historial de avances del proyecto {selected_project[1]}:\n"
        for item in reversed(history):
            description = item[2]
            completed_task = item[3]
            response += f"\n- {description}"
            if completed_task:
                response += f"\n  Tarea completada: {completed_task}"
            response += "\n"
        return response

    # Buscar recuerdos permanentes y contextuales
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
            return "No encontré recuerdos relacionados con esa consulta."

        response = "Esto es lo que encontré en mi memoria:\n"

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