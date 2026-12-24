
from core.memory import Memory

memory = Memory()

print("\n=== PRUEBA DE MEMORIA CONTEXTUAL ===")

# Primer recuerdo
result1 = memory.save_contextual_memory(
    topic="Prueba Nexus",
    entity="Proyecto de prueba",
    relationship="desarrollo",
    context="Está desarrollado en Python."
)

print("Primer registro:", result1)

# Repetir exactamente el mismo recuerdo
result2 = memory.save_contextual_memory(
    topic="Prueba Nexus",
    entity="Proyecto de prueba",
    relationship="desarrollo",
    context="Está desarrollado en Python."
)

print("Recuerdo repetido:", result2)

# Añadir información nueva
result3 = memory.save_contextual_memory(
    topic="Prueba Nexus",
    entity="Proyecto de prueba",
    relationship="desarrollo",
    context="Utiliza SQLite para almacenar información."
)

print("Información adicional:", result3)

# Consultar el resultado
results = memory.connection.execute("""
    SELECT id, topic, entity, relationship, context
    FROM contextual_memories
    WHERE entity = 'Proyecto de prueba'
""").fetchall()

print("\n=== RESULTADO FINAL ===")

for item in results:
    print(item)

memory.close()
