import argparse
import logging
from pathlib import Path

from config import Settings
from core.assistant import PersonalAssistant
from voice import listen, speak


def _build_assistant(settings: Settings, voice_active: bool = False) -> PersonalAssistant:
    """Instancia PersonalAssistant adaptándose a la firma que use tu proyecto."""
    try:
        return PersonalAssistant(settings=settings, voice_active=voice_active)
    except TypeError:
        try:
            return PersonalAssistant(settings=settings)
        except TypeError:
            try:
                return PersonalAssistant(settings)
            except TypeError:
                return PersonalAssistant()


def main() -> None:
    parser = argparse.ArgumentParser(description="Bucle principal de NEXUS")
    parser.add_argument(
        "--voice",
        action="store_true",
        default=True,
        help="Inicia con entrada por micrófono y respuesta en voz alta",
    )
    parser.add_argument(
        "--speak-replies",
        action="store_true",
        help="Lee las respuestas en voz alta aunque escribas por texto",
    )
    parser.add_argument(
        "--env-file",
        default=".env",
        help="Ruta al archivo .env a cargar (por defecto: .env)",
    )
    args = parser.parse_args()

    env_path = Path(__file__).resolve().parent / args.env_file
    settings = Settings.from_env(str(env_path) if env_path.exists() else args.env_file)

    voice_input = args.voice
    voice_output = args.voice or args.speak_replies

    assistant = _build_assistant(settings, voice_active=(voice_input or voice_output))
    print(f"{settings.app_name} listo. Escribe 'salir' para cerrar.")
    if voice_input:
        print("Modo voz activo: Enter vacío para hablar, 'modo texto' para teclado, 'silencio' para mutear.")

    try:
        while True:
            if voice_input:
                raw = input("Tú (Enter vacío = hablar): ").strip()
                if raw == "":
                    try:
                        message = listen(seconds=6.0, prompt_enter=False)
                    except TypeError:
                        message = listen(seconds=6.0)
                    print(f"Tú (voz): {message}")
                    if not message:
                        continue
                else:
                    message = raw
            else:
                message = input("Tú: ").strip()

            if not message:
                continue

            cmd = message.lower()
            if cmd in {"salir", "exit"}:
                print(f"{settings.app_name}: Cerrando sesión.")
                break
            if cmd == "modo voz":
                voice_input = True
                voice_output = True
                assistant.voice_active = True
                print("Voz activada (entrada y salida).")
                continue
            if cmd == "modo texto":
                voice_input = False
                voice_output = False
                assistant.voice_active = False
                print("Modo texto activado.")
                continue
            if cmd == "hablar":
                voice_output = True
                assistant.voice_active = True
                print("Salida de voz activada.")
                continue
            if cmd == "silencio":
                voice_output = False
                assistant.voice_active = voice_input
                print("Salida de voz desactivada.")
                continue

            response = assistant.chat(message)
            print(f"\n{settings.app_name}: {response}\n")

            if voice_output:
                speak(response, prefer_online=True)

    except KeyboardInterrupt:
        print(f"\n{settings.app_name}: Cerrando sesión.")
    except Exception as error:
        logging.getLogger(__name__).exception("Error inesperado en el bucle de chat")
        print(f"\n{settings.app_name}: Ocurrió un error inesperado: {error}\n")
    finally:
        assistant.close()


if __name__ == "__main__":
    main()