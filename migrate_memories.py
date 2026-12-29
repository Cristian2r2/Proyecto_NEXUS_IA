import os
import sqlite3
import psycopg

EMAIL_DESTINO = "cristianrodas677@gmail.com"
SQLITE_PATH = "data/memory.db"
DATABASE_URL = os.environ.get("DATABASE_URL", "").strip()

if not DATABASE_URL:
    raise SystemExit("Falta DATABASE_URL en el entorno. Carga tu .env primero.")

sq = sqlite3.connect(SQLITE_PATH)
sq.row_factory = sqlite3.Row

recuerdos = []

# 1. important_memories
for r in sq.execute("SELECT category, content FROM important_memories"):
    if r["content"]:
        recuerdos.append((r["category"] or "importante", r["content"].strip()))

# 2. contextual_memories
for r in sq.execute("SELECT topic, entity, relationship, context FROM contextual_memories"):
    partes = [p for p in (r["entity"], r["relationship"], r["context"]) if p]
    if partes:
        cat = r["topic"] or "contexto"
        recuerdos.append((cat, " - ".join(str(p).strip() for p in partes)))

# 3. projects
for r in sq.execute("SELECT name, objective, technologies, decisions, progress, pending_tasks, status FROM projects"):
    resumen = (
        f"Proyecto: {r['name']} | Objetivo: {r['objective']} | "
        f"Tecnologías: {r['technologies']} | Decisiones: {r['decisions']} | "
        f"Progreso: {r['progress']} | Pendientes: {r['pending_tasks']} | Estado: {r['status']}"
    )
    recuerdos.append(("proyecto", resumen))

sq.close()

with psycopg.connect(DATABASE_URL) as conn:
    with conn.cursor() as cur:
        cur.execute("SELECT id FROM users WHERE email = %s", (EMAIL_DESTINO.lower(),))
        row = cur.fetchone()
        if not row:
            raise SystemExit(f"No se encontró el usuario {EMAIL_DESTINO} en Neon.")
        user_id = row[0]

        for cat, content in recuerdos:
            # Evita duplicar si corres el script más de una vez
            cur.execute(
                "SELECT 1 FROM memories WHERE user_id = %s AND content = %s",
                (user_id, content),
            )
            if not cur.fetchone():
                cur.execute(
                    "INSERT INTO memories (user_id, category, content) VALUES (%s, %s, %s)",
                    (user_id, cat[:100], content),
                )
    conn.commit()

print(f"Migración completada: {len(recuerdos)} recuerdos procesados para user_id={user_id} ({EMAIL_DESTINO}).")
