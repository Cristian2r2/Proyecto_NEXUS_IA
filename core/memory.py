import re
import sqlite3
import unicodedata
from pathlib import Path


class Memory:

    CONCEPT_GROUPS = {
        "vehiculo": {"vehiculo", "vehiculos", "moto", "motos", "motocicleta", "motocicletas", "hero", "hunk"},
        "estudio": {"estudio", "estudios", "carrera", "universidad", "camacho", "ingenieria", "electronica"},
        "persona": {"persona", "personas", "colaborador", "creador", "creadores", "amigo", "pareja"},
        "proyecto": {"proyecto", "proyectos", "nexus", "ia", "asistente"},
    }

    # Normalizar texto para facilitar las búsquedas
    def _normalize_text(self, text):
        text = unicodedata.normalize("NFD", (text or "").lower())
        text = "".join(
            character
            for character in text
            if unicodedata.category(character) != "Mn"
        )
        text = re.sub(r"[^\w\s]", " ", text)
        return " ".join(text.split())

    def _expand_concepts(self, words):
        expanded = set(words)
        for word in list(words):
            for group_words in self.CONCEPT_GROUPS.values():
                if word in group_words:
                    expanded.update(group_words)
        return expanded

    def _escape_like(self, text):
        return (
            text.replace("\\", "\\\\")
            .replace("%", "\\%")
            .replace("_", "\\_")
        )

    def __init__(self, database_path="data/memory.db"):
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)

        self.connection = sqlite3.connect(self.database_path)
        self.connection.execute("PRAGMA foreign_keys = ON")

        # Tabla de conversaciones
        self.connection.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Tabla de recuerdos personales
        self.connection.execute("""
            CREATE TABLE IF NOT EXISTS important_memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                category TEXT NOT NULL,
                content TEXT NOT NULL UNIQUE,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Tabla de proyectos
        self.connection.execute("""
            CREATE TABLE IF NOT EXISTS projects (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE COLLATE NOCASE,
                objective TEXT DEFAULT '',
                technologies TEXT DEFAULT '',
                decisions TEXT DEFAULT '',
                progress TEXT DEFAULT '',
                pending_tasks TEXT DEFAULT '',
                status TEXT DEFAULT 'En desarrollo',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Tabla de historial de avances
        self.connection.execute("""
            CREATE TABLE IF NOT EXISTS project_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                project_id INTEGER NOT NULL,
                event_type TEXT NOT NULL,
                description TEXT NOT NULL,
                completed_task TEXT DEFAULT '',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

                FOREIGN KEY (project_id)
                REFERENCES projects(id)
                ON DELETE CASCADE
            )
        """)

        # Tabla de memoria contextual
        self.connection.execute("""
            CREATE TABLE IF NOT EXISTS contextual_memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                topic TEXT NOT NULL,
                entity TEXT DEFAULT '',
                relationship TEXT DEFAULT '',
                context TEXT NOT NULL,
                source_id INTEGER,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

                FOREIGN KEY (source_id)
                REFERENCES conversations(id)
                ON DELETE SET NULL
            )
        """)

        # Historial de cambios en recuerdos contextuales
        self.connection.execute("""
            CREATE TABLE IF NOT EXISTS contextual_memory_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                memory_id INTEGER NOT NULL,
                old_topic TEXT NOT NULL,
                old_entity TEXT DEFAULT '',
                old_relationship TEXT DEFAULT '',
                old_context TEXT NOT NULL,
                new_topic TEXT DEFAULT '',
                new_entity TEXT DEFAULT '',
                new_relationship TEXT DEFAULT '',
                new_context TEXT DEFAULT '',
                change_reason TEXT DEFAULT '',
                changed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Índices para consultas frecuentes
        self.connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_project_history_project_id
            ON project_history (project_id, id DESC)
        """)
        self.connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_contextual_memories_topic_entity
            ON contextual_memories (topic, entity)
        """)

        self.connection.commit()

    # Guardar conversaciones
    def save(self, role, content):
        cursor = self.connection.execute(
            """
            INSERT INTO conversations (role, content)
            VALUES (?, ?)
            """,
            (role, content),
        )
        self.connection.commit()
        return cursor.lastrowid

    # Consultar conversaciones recientes
    def get_recent(self, limit=20):
        cursor = self.connection.execute(
            """
            SELECT role, content
            FROM conversations
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        )
        return list(reversed(cursor.fetchall()))

    # Buscar conversaciones relacionadas con un mensaje
    def search_conversations(self, query, limit=10):
        normalized_query = self._normalize_text(query)
        query_words = set(normalized_query.split())

        ignored_words = {
            "como", "cuando", "donde", "porque",
            "para", "sobre", "entre", "desde",
            "hasta", "tiene", "tengo", "tenemos",
            "quiero", "puedes", "podemos", "hacer",
            "esto", "esta", "este", "esos", "esas",
            "que", "cual", "cuales", "quien",
            "una", "uno", "unos", "unas",
            "los", "las", "del", "con", "por",
            "sin", "sus", "mis", "nos", "hay",
            "fue", "ser", "estar", "estoy",
            "estamos", "hemos", "habia", "habian",
        }

        query_words = {
            word for word in query_words
            if len(word) >= 3 and word not in ignored_words
        }

        if not query_words:
            return []

        cursor = self.connection.execute(
            """
            SELECT id, role, content
            FROM conversations
            ORDER BY id DESC
            LIMIT 500
            """
        )

        results = []
        for conversation_id, role, content in cursor.fetchall():
            content_words = set(self._normalize_text(content).split())
            matching_words = query_words.intersection(content_words)
            if not matching_words:
                continue

            score = len(matching_words) / len(query_words)
            if score >= 0.3:
                results.append({
                    "id": conversation_id,
                    "role": role,
                    "content": content,
                    "score": score,
                })

        results.sort(key=lambda item: (item["score"], item["id"]), reverse=True)
        return results[:limit]

    # Guardar recuerdos importantes evitando duplicados
    def save_memory(self, category, content):
        content = " ".join((content or "").strip().split())
        if not content:
            return False

        cursor = self.connection.execute("SELECT content FROM important_memories")
        normalized_content = content.casefold()

        for (saved_content,) in cursor.fetchall():
            saved_normalized = " ".join(saved_content.strip().split()).casefold()
            if normalized_content == saved_normalized:
                return False

        self.connection.execute(
            """
            INSERT INTO important_memories (category, content)
            VALUES (?, ?)
            """,
            (category, content),
        )
        self.connection.commit()
        return True

    # Consultar todos los recuerdos importantes
    def get_memories(self):
        cursor = self.connection.execute(
            """
            SELECT category, content
            FROM important_memories
            ORDER BY id DESC
            """
        )
        return cursor.fetchall()

    # Consultar recuerdos con identificadores
    def get_memories_with_ids(self):
        cursor = self.connection.execute(
            """
            SELECT id, category, content
            FROM important_memories
            ORDER BY id DESC
            """
        )
        return cursor.fetchall()

    # Buscar recuerdos por palabras
    def search_memories(self, query, limit=10):
        query = (query or "").strip()
        if not query:
            return []

        escaped = self._escape_like(query)
        cursor = self.connection.execute(
            """
            SELECT id, category, content
            FROM important_memories
            WHERE content LIKE ? ESCAPE '\\'
            ORDER BY id DESC
            LIMIT ?
            """,
            (f"%{escaped}%", limit),
        )
        return cursor.fetchall()

    # Actualizar un recuerdo existente
    def update_memory(self, memory_id, category, content):
        content = " ".join((content or "").strip().split())
        if not content:
            return False

        try:
            cursor = self.connection.execute(
                """
                UPDATE important_memories
                SET category = ?, content = ?
                WHERE id = ?
                """,
                (category, content, memory_id),
            )
            self.connection.commit()
            return cursor.rowcount > 0
        except sqlite3.IntegrityError:
            self.connection.rollback()
            return False

    # Eliminar un recuerdo por su identificador
    def delete_memory(self, memory_id):
        cursor = self.connection.execute(
            """
            DELETE FROM important_memories
            WHERE id = ?
            """,
            (memory_id,),
        )
        self.connection.commit()
        return cursor.rowcount > 0

    # Guardar recuerdos contextuales evitando duplicados
    # y enriqueciendo información existente
    def save_contextual_memory(
        self,
        topic,
        entity,
        relationship,
        context,
        source_id=None,
    ):
        try:
            topic = (topic or "").strip()
            entity = (entity or "").strip()
            relationship = (relationship or "").strip()
            context = (context or "").strip()

            if not topic or not context:
                return False

            normalized_topic = self._normalize_text(topic)
            normalized_entity = self._normalize_text(entity)
            normalized_relationship = self._normalize_text(relationship)
            normalized_new_context = self._normalize_text(context)

            cursor = self.connection.execute("""
                SELECT id, topic, entity, relationship, context
                FROM contextual_memories
            """)

            for memory_id, saved_topic, saved_entity, saved_relationship, saved_context in cursor.fetchall():
                same_entity_and_topic = (
                    normalized_entity
                    and self._normalize_text(saved_entity) == normalized_entity
                    and self._normalize_text(saved_topic) == normalized_topic
                )
                same_relation = (
                    same_entity_and_topic
                    and self._normalize_text(saved_relationship) == normalized_relationship
                )

                normalized_old_context = self._normalize_text(saved_context)

                # Evita duplicados exactos o subconjuntos en la misma entidad y tema
                if same_entity_and_topic and normalized_old_context == normalized_new_context:
                    return False

                if same_relation:
                    old_words = set(normalized_old_context.split())
                    new_words = set(normalized_new_context.split())
                    if not (new_words - old_words):
                        return False

                    combined_context = f"{saved_context.rstrip('.')}. {context}"
                    self.connection.execute(
                        """
                        UPDATE contextual_memories
                        SET context = ?, source_id = COALESCE(?, source_id)
                        WHERE id = ?
                        """,
                        (combined_context, source_id, memory_id),
                    )
                    self.connection.commit()
                    return True

            self.connection.execute(
                """
                INSERT INTO contextual_memories (
                    topic, entity, relationship, context, source_id
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (topic, entity, relationship, context, source_id),
            )
            self.connection.commit()
            return True

        except sqlite3.Error:
            self.connection.rollback()
            return False

    # Consultar recuerdos contextuales
    def get_contextual_memories(self, limit=50):
        try:
            cursor = self.connection.execute(
                """
                SELECT
                    id, topic, entity, relationship, context, source_id, created_at
                FROM contextual_memories
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            )
            return cursor.fetchall()
        except sqlite3.Error:
            return []

    # Buscar recuerdos contextuales con expansión conceptual ligera
    def search_contextual_memories(self, query, limit=10):
        try:
            normalized_query = self._normalize_text(query)
            ignored_words = {
                "que", "como", "cuando", "donde",
                "sabes", "sobre", "acerca", "mis",
                "tus", "sus", "con", "para", "por",
                "una", "uno", "las", "los", "del",
                "de", "mi", "me", "recuerdas",
                "conoces", "dime", "cual", "cuales",
                "tiene", "tengo", "tenemos",
            }
            raw_words = {
                word for word in normalized_query.split()
                if len(word) >= 3 and word not in ignored_words
            }
            if not raw_words:
                return []

            expanded_words = self._expand_concepts(raw_words)

            cursor = self.connection.execute("""
                SELECT
                    id, topic, entity, relationship, context, source_id, created_at
                FROM contextual_memories
                ORDER BY id DESC
            """)

            results = []
            for memory in cursor.fetchall():
                memory_text = " ".join([
                    memory[1] or "",
                    memory[2] or "",
                    memory[3] or "",
                    memory[4] or "",
                ])
                memory_words = set(self._normalize_text(memory_text).split())
                memory_expanded = self._expand_concepts(memory_words)

                direct_matches = raw_words.intersection(memory_words)
                concept_matches = expanded_words.intersection(memory_expanded)
                if not direct_matches and not concept_matches:
                    continue

                score = (
                    (len(direct_matches) * 1.0) + (len(concept_matches) * 0.35)
                ) / len(raw_words)

                if score >= 0.3:
                    results.append({
                        "id": memory[0],
                        "topic": memory[1],
                        "entity": memory[2],
                        "relationship": memory[3],
                        "context": memory[4],
                        "source_id": memory[5],
                        "created_at": memory[6],
                        "score": score,
                    })

            results.sort(key=lambda item: (item["score"], item["id"]), reverse=True)
            return results[:limit]
        except sqlite3.Error:
            return []

    # Actualizar un recuerdo contextual conservando su historial
    def update_contextual_memory(
        self,
        memory_id,
        topic,
        entity,
        relationship,
        context,
        change_reason="Corrección del usuario",
        source_id=None,
    ):
        try:
            topic = (topic or "").strip()
            entity = (entity or "").strip()
            relationship = (relationship or "").strip()
            context = (context or "").strip()
            if not topic or not context:
                return False

            with self.connection:
                old_memory = self.connection.execute(
                    """
                    SELECT topic, entity, relationship, context
                    FROM contextual_memories
                    WHERE id = ?
                    """,
                    (memory_id,),
                ).fetchone()
                if not old_memory:
                    return False

                old_topic, old_entity, old_relationship, old_context = old_memory
                if (
                    old_topic == topic
                    and old_entity == entity
                    and old_relationship == relationship
                    and old_context == context
                ):
                    return False

                self.connection.execute(
                    """
                    INSERT INTO contextual_memory_history (
                        memory_id,
                        old_topic, old_entity, old_relationship, old_context,
                        new_topic, new_entity, new_relationship, new_context,
                        change_reason
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        memory_id,
                        old_topic, old_entity, old_relationship, old_context,
                        topic, entity, relationship, context,
                        change_reason,
                    ),
                )

                self.connection.execute(
                    """
                    UPDATE contextual_memories
                    SET
                        topic = ?, entity = ?, relationship = ?, context = ?,
                        source_id = COALESCE(?, source_id)
                    WHERE id = ?
                    """,
                    (topic, entity, relationship, context, source_id, memory_id),
                )
            return True
        except sqlite3.Error:
            return False

    # Crear un proyecto
    def create_project(
        self,
        name,
        objective="",
        technologies="",
        decisions="",
        progress="",
        pending_tasks="",
        status="En desarrollo",
    ):
        name = (name or "").strip()
        if not name:
            return False

        try:
            self.connection.execute(
                """
                INSERT INTO projects (
                    name, objective, technologies, decisions,
                    progress, pending_tasks, status
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (name, objective, technologies, decisions, progress, pending_tasks, status),
            )
            self.connection.commit()
            return True
        except sqlite3.IntegrityError:
            self.connection.rollback()
            return False

    # Consultar todos los proyectos
    def get_projects(self):
        cursor = self.connection.execute(
            """
            SELECT
                id, name, objective, technologies, decisions,
                progress, pending_tasks, status
            FROM projects
            ORDER BY updated_at DESC
            """
        )
        return cursor.fetchall()

    # Consultar un proyecto por su nombre
    def get_project(self, name):
        cursor = self.connection.execute(
            """
            SELECT
                id, name, objective, technologies, decisions,
                progress, pending_tasks, status
            FROM projects
            WHERE name = ? COLLATE NOCASE
            """,
            ((name or "").strip(),),
        )
        return cursor.fetchone()

    # Actualizar la información de un proyecto
    def update_project(
        self,
        project_id,
        objective,
        technologies,
        decisions,
        progress,
        pending_tasks,
        status,
    ):
        cursor = self.connection.execute(
            """
            UPDATE projects
            SET
                objective = ?, technologies = ?, decisions = ?,
                progress = ?, pending_tasks = ?, status = ?,
                updated_at = CURRENT_TIMESTAMP
            WHERE id = ?
            """,
            (objective, technologies, decisions, progress, pending_tasks, status, project_id),
        )
        self.connection.commit()
        return cursor.rowcount > 0

    # Actualizar únicamente los avances de un proyecto
    def update_project_progress(self, project_id, progress):
        try:
            cursor = self.connection.execute(
                """
                UPDATE projects
                SET progress = ?, updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (progress, project_id),
            )
            self.connection.commit()
            return cursor.rowcount > 0
        except sqlite3.Error:
            self.connection.rollback()
            return False

    # Eliminar un proyecto por su identificador
    def delete_project(self, project_id):
        cursor = self.connection.execute(
            """
            DELETE FROM projects
            WHERE id = ?
            """,
            (project_id,),
        )
        self.connection.commit()
        return cursor.rowcount > 0

    # Registrar un nuevo avance en el historial
    def add_project_history(self, project_id, description, completed_task=""):
        description = " ".join((description or "").strip().split())
        completed_task = " ".join((completed_task or "").strip().split())
        if not description:
            return False

        try:
            cursor = self.connection.execute(
                """
                INSERT INTO project_history (
                    project_id, event_type, description, completed_task
                )
                SELECT id, ?, ?, ?
                FROM projects
                WHERE id = ?
                """,
                (
                    "task_completed" if completed_task else "progress",
                    description,
                    completed_task,
                    project_id,
                ),
            )
            if cursor.rowcount == 0:
                self.connection.rollback()
                return False

            project = self.connection.execute(
                "SELECT progress FROM projects WHERE id = ?",
                (project_id,),
            ).fetchone()

            current_progress = (project[0] if project else "") or ""
            if description.casefold() not in current_progress.casefold():
                new_progress = (
                    f"{current_progress}\n- {description}"
                    if current_progress
                    else description
                )
                self.connection.execute(
                    """
                    UPDATE projects
                    SET progress = ?, updated_at = CURRENT_TIMESTAMP
                    WHERE id = ?
                    """,
                    (new_progress, project_id),
                )

            self.connection.commit()
            return True
        except sqlite3.Error:
            self.connection.rollback()
            return False

    # Completar una tarea y actualizar el proyecto de forma segura
    def complete_project_task(self, project_id, completed_task):
        try:
            with self.connection:
                project = self.connection.execute(
                    "SELECT progress, pending_tasks FROM projects WHERE id = ?",
                    (project_id,),
                ).fetchone()
                if not project:
                    return False

                current_progress = project[0] or ""
                pending = project[1] or ""

                pending_parts = [
                    re.sub(r"^(\s*[-*•]|\s*\[\s*[xX ]?\s*\])\s*", "", part).strip()
                    for part in re.split(r"[,;\n]+", pending)
                ]
                pending_parts = [part for part in pending_parts if part]

                normalized_completed = self._normalize_text(completed_task).rstrip(".")

                match_index = next(
                    (
                        idx
                        for idx, task in enumerate(pending_parts)
                        if self._normalize_text(task).rstrip(".") == normalized_completed
                    ),
                    None,
                )
                if match_index is None:
                    return False

                matching_task = pending_parts[match_index]
                remaining_tasks = [
                    task for idx, task in enumerate(pending_parts) if idx != match_index
                ]
                new_pending = "; ".join(remaining_tasks)

                description = f"Se completó la tarea: {matching_task}"
                new_progress = (
                    f"{current_progress}\n- {description}"
                    if description.casefold() not in current_progress.casefold()
                    else current_progress
                )

                self.connection.execute(
                    """
                    UPDATE projects
                    SET pending_tasks = ?, progress = ?, updated_at = CURRENT_TIMESTAMP
                    WHERE id = ?
                    """,
                    (new_pending, new_progress, project_id),
                )

                self.connection.execute(
                    """
                    INSERT INTO project_history (
                        project_id, event_type, description, completed_task
                    )
                    VALUES (?, ?, ?, ?)
                    """,
                    (project_id, "task_completed", description, matching_task),
                )
            return True
        except sqlite3.Error:
            return False

    # Consultar el historial de un proyecto
    def get_project_history(self, project_id, limit=50):
        cursor = self.connection.execute(
            """
            SELECT
                id, event_type, description, completed_task, created_at
            FROM project_history
            WHERE project_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (project_id, limit),
        )
        return cursor.fetchall()

    # Cerrar la conexión con la base de datos
    def close(self):
        if self.connection:
            self.connection.close()