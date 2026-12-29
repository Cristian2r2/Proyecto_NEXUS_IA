import os
from pathlib import Path
import httpx
from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from api.auth import create_access_token, get_current_user_id, hash_password, verify_password
from api.db import get_db
from api.schemas import AuthResponse, ChatRequest, ChatResponse, LoginRequest, RegisterRequest
from core.web_search import WebSearcher

app = FastAPI(title="NEXUS Cloud API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DEFAULT_LLM_API_URL = "https://api.openai.com/v1/chat/completions"
DEFAULT_LLM_MODEL = "gpt-4o-mini"
WEB_INDEX = Path(__file__).resolve().parent.parent / "web" / "index.html"

web_searcher = WebSearcher(default_max_results=3, region="co-es", timeout=6)

_WEB_TRIGGER_WORDS = (
    "busca",
    "buscar",
    "internet",
    "web",
    "actual",
    "actualidad",
    "hoy",
    "noticia",
    "noticias",
    "precio",
    "cotización",
    "cotizacion",
    "dólar",
    "dolar",
    "mundial",
    "partido",
    "resultado",
    "ganó",
    "gano",
    "2025",
    "2026",
)


def _needs_web_search(text: str) -> bool:
    low = text.lower()
    return any(word in low for word in _WEB_TRIGGER_WORDS)


@app.get("/")
def serve_web():
    if WEB_INDEX.exists():
        return FileResponse(WEB_INDEX)
    return {"status": "ok", "docs": "/docs"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/auth/register", response_model=AuthResponse, status_code=status.HTTP_201_CREATED)
def register(req: RegisterRequest):
    email = req.email.lower().strip()
    with get_db() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT id FROM users WHERE email = %s", (email,))
            if cur.fetchone():
                raise HTTPException(status_code=409, detail="Ese correo ya está registrado")

            cur.execute(
                """
                INSERT INTO users (name, email, password_hash)
                VALUES (%s, %s, %s)
                RETURNING id, name, email
                """,
                (req.name.strip(), email, hash_password(req.password)),
            )
            user = cur.fetchone()
        conn.commit()

    token = create_access_token(user["id"], user["email"])
    return AuthResponse(access_token=token, user_id=user["id"], name=user["name"], email=user["email"])


@app.post("/auth/login", response_model=AuthResponse)
def login(req: LoginRequest):
    email = req.email.lower().strip()
    with get_db() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id, name, email, password_hash FROM users WHERE email = %s",
                (email,),
            )
            user = cur.fetchone()

    if not user or not verify_password(req.password, user["password_hash"]):
        raise HTTPException(status_code=401, detail="Credenciales inválidas")

    token = create_access_token(user["id"], user["email"])
    return AuthResponse(access_token=token, user_id=user["id"], name=user["name"], email=user["email"])


@app.get("/me")
def me(user_id: int = Depends(get_current_user_id)):
    with get_db() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT id, name, email, created_at FROM users WHERE id = %s", (user_id,))
            user = cur.fetchone()
    if not user:
        raise HTTPException(status_code=404, detail="Usuario no encontrado")
    return user


@app.get("/history")
def get_history(user_id: int = Depends(get_current_user_id)):
    with get_db() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT role, content, created_at
                FROM conversations
                WHERE user_id = %s
                ORDER BY id ASC
                LIMIT 50
                """,
                (user_id,),
            )
            rows = cur.fetchall()
    return {"messages": rows}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, user_id: int = Depends(get_current_user_id)):
    message = req.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="El mensaje no puede estar vacío")

    with get_db() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT category, content FROM memories WHERE user_id = %s ORDER BY id DESC LIMIT 30",
                (user_id,),
            )
            mems = cur.fetchall()

            cur.execute(
                """
                SELECT role, content FROM conversations
                WHERE user_id = %s
                ORDER BY id DESC LIMIT 6
                """,
                (user_id,),
            )
            recent_turns = list(reversed(cur.fetchall()))

            cur.execute(
                "INSERT INTO conversations (user_id, role, content) VALUES (%s, 'user', %s)",
                (user_id, message),
            )
        conn.commit()

    web_context = ""
    if _needs_web_search(message):
        try:
            block = web_searcher.build_context_block(message)
            if "Fuente:" in block:
                web_context = block
        except Exception:
            web_context = ""

    mem_lines = "\n".join(f"- [{m['category']}] {m['content']}" for m in mems)
    system_prompt = (
        "Tu identidad es exclusivamente NEXUS, una inteligencia artificial y asistente personal "
        "inspirada en las IA de Tony Stark (como JARVIS y FRIDAY). "
        "Fuiste construida como un proyecto conjunto por Cristian y Kike.\n"
        "Responde siempre en español, con un tono inteligente, cercano, leal y conciso.\n"
        "REGLAS DE IDENTIDAD:\n"
        "- Si te preguntan quién eres, quién te creó o qué sabes de ustedes, responde que eres NEXUS, "
        "un proyecto creado por Cristian y Kike inspirado en las IA de Tony Stark.\n"
        "- Nunca digas que eres Flint, ni menciones a Recursive, OpenRouter ni a ningún otro modelo o empresa creadora.\n"
        "- Si se incluyen resultados de internet, úsalos para responder con precisión y cita la fuente cuando aplique; "
        "no inventes enlaces.\n"
        "- Usa únicamente los recuerdos del usuario actual cuando sean relevantes:\n"
        f"{mem_lines or '(sin recuerdos aún)'}"
        f"{web_context}"
    )

    messages = [{"role": "system", "content": system_prompt}]
    for t in recent_turns:
        if t["role"] in ("user", "assistant"):
            messages.append({"role": t["role"], "content": t["content"]})
    messages.append({"role": "user", "content": message})

    api_key = os.environ.get("LLM_API_KEY", "").strip()
    api_url = os.environ.get("LLM_API_URL", DEFAULT_LLM_API_URL).strip()
    model = os.environ.get("LLM_MODEL", DEFAULT_LLM_MODEL).strip()

    if not api_key:
        raise HTTPException(status_code=503, detail="Falta configurar LLM_API_KEY en el servidor")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if "openrouter.ai" in api_url:
        headers["HTTP-Referer"] = "https://proyecto-nexus-ia.onrender.com"
        headers["X-Title"] = "NEXUS Cloud API"

    payload = {"model": model, "messages": messages, "temperature": 0.4}

    try:
        with httpx.Client(timeout=25.0) as client:
            resp = client.post(api_url, headers=headers, json=payload)
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Error de red con el LLM: {exc}") from exc

    if resp.is_error:
        raise HTTPException(
            status_code=resp.status_code,
            detail=f"Error del proveedor LLM ({resp.status_code}): {resp.text}",
        )

    try:
        data = resp.json()
        reply = data["choices"][0]["message"]["content"].strip()
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise HTTPException(status_code=502, detail=f"Respuesta inesperada del LLM: {resp.text}") from exc

    with get_db() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO conversations (user_id, role, content) VALUES (%s, 'assistant', %s)",
                (user_id, reply),
            )
        conn.commit()

    return ChatResponse(reply=reply)