from config import Settings
from core.assistant import PersonalAssistant


def main():
    settings = Settings.from_env()

    print("=" * 45)
    print(f"             {settings.app_name.upper()}")
    print("       ASISTENTE PERSONAL DE IA")
    print("=" * 45)
    print(f"Cerebro: {settings.ai_provider} ({settings.ollama_model})")
    print("Escribe 'salir' para terminar.")
    print()

    assistant = PersonalAssistant(settings=settings)

    try:
        while True:
            try:
                message = input("Tú: ").strip()

                if message.lower() in ("salir", "exit", "quit"):
                    print(f"{settings.app_name}: Hasta luego. Seguiremos cuando me necesites.")
                    break

                if not message:
                    continue

                response = assistant.chat(message)
                print(f"\n{settings.app_name}: {response}\n")

            except KeyboardInterrupt:
                print(f"\n{settings.app_name}: Cerrando sesión.")
                break
            except Exception as error:
                print(f"\n{settings.app_name}: Ocurrió un error inesperado: {error}\n")
    finally:
        assistant.close()


if __name__ == "__main__":
    main()