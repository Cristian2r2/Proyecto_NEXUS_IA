import logging
from pathlib import Path

from config import Settings
from core.assistant import PersonalAssistant


def _configure_logging(debug: bool) -> None:
    log_dir = Path("data")
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.DEBUG if debug else logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_dir / "nexus.log", encoding="utf-8"),
        ],
    )


def main():
    settings = Settings.from_env()
    _configure_logging(bool(getattr(settings, "debug", False)))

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
                logging.getLogger(__name__).exception("Error inesperado en el bucle de chat")
                print(f"\n{settings.app_name}: Ocurrió un error inesperado: {error}\n")
    finally:
        assistant.close()


if __name__ == "__main__":
    main()