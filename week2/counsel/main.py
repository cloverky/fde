"""FastAPI 백엔드. API 키, 모델 호출, 도구 실행, 고객 범위는 전부 서버가 처리한다.

실행: .\\venv\\Scripts\\python.exe -m uvicorn counsel.main:app --port 8001
"""
import asyncio
import json
import secrets
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import agent, tools

BASE_DIR = Path(__file__).parent
COUNSELORS = json.loads((BASE_DIR / "data" / "counselors.json").read_text(encoding="utf-8"))
LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(exist_ok=True)
LOG_FILE = LOG_DIR / "requests.jsonl"

SESSIONS: dict[str, dict] = {}   # token -> 세션
TRACES: dict[str, dict] = {}     # request_id -> 처리 기록


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        u = await agent.warmup()
        print(f"[warmup] 검색 모델 로드 + 정적 프리픽스 캐시: cache_creation={u['cache_creation']} cache_read={u['cache_read']}")
    except Exception as e:
        print(f"[warmup] 건너뜀: {e}")
    yield


app = FastAPI(title="보험 약관 상담 챗봇", lifespan=lifespan)


class LoginReq(BaseModel):
    counselor_id: str


class CustomerReq(BaseModel):
    customer_id: str


class ChatReq(BaseModel):
    message: str


def new_session(cid: str) -> dict:
    return {"counselor_id": cid, "customer_id": None, "contract": None, "state": {}, "turns": [], "history": [],
            "usage": {}, "lock": asyncio.Lock()}


def get_session(token: str | None) -> dict:
    s = SESSIONS.get(token or "")
    if not s:
        raise HTTPException(401, "로그인이 필요합니다.")
    return s


def public_state(s: dict) -> dict:
    c = COUNSELORS[s["counselor_id"]]
    return {
        "counselor": {"id": s["counselor_id"], "name": c["name"], "team": c["team"]},
        "customers": [{"id": k, "contractor": v["contractor"], "insured": v["insured"]["name"], "age": v["insured"]["age"]}
                      for k, v in tools.CUSTOMERS.items()],
        "customer": tools.CUSTOMERS.get(s["customer_id"]) if s["customer_id"] else None,
        "contract_loaded": bool(s["contract"]),
        "state": s["state"],
        "turns": len(s["history"]),
        "usage": s["usage"],
        "samples": c["samples"],
    }


def clear_conversation(s: dict) -> None:
    s.update(contract=None, state={}, turns=[], history=[])


@app.post("/api/login")
async def login(req: LoginReq):
    cid = req.counselor_id.strip()
    if cid not in COUNSELORS:
        raise HTTPException(404, "등록되지 않은 상담사 ID입니다.")
    token = secrets.token_urlsafe(24)
    SESSIONS[token] = new_session(cid)
    return {"token": token, **public_state(SESSIONS[token])}


@app.post("/api/logout")
async def logout(x_session_token: str | None = Header(None)):
    SESSIONS.pop(x_session_token or "", None)
    return {"ok": True}


@app.get("/api/me")
async def me(x_session_token: str | None = Header(None)):
    return public_state(get_session(x_session_token))


@app.post("/api/customer")
async def select_customer(req: CustomerReq, x_session_token: str | None = Header(None)):
    """상담 고객 선택. 고객이 바뀌면 대화와 상태를 비운다 (다른 고객 정보가 섞이지 않게)."""
    s = get_session(x_session_token)
    if req.customer_id not in tools.CUSTOMERS:
        raise HTTPException(404, "없는 고객입니다.")
    if s["customer_id"] != req.customer_id:
        s["customer_id"] = req.customer_id
        clear_conversation(s)
    return public_state(s)


@app.post("/api/reset")
async def reset(x_session_token: str | None = Header(None)):
    s = get_session(x_session_token)
    clear_conversation(s)
    return public_state(s)


@app.get("/api/requests/{request_id}")
async def get_request(request_id: str, x_session_token: str | None = Header(None)):
    s = get_session(x_session_token)
    t = TRACES.get(request_id)
    if not t or t["counselor"] != s["counselor_id"]:
        raise HTTPException(404, "요청 기록을 찾을 수 없습니다.")
    return t


def sse(event: dict) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


@app.post("/api/chat")
async def chat(req: ChatReq, x_session_token: str | None = Header(None)):
    s = get_session(x_session_token)
    message = req.message.strip()
    if not message:
        raise HTTPException(400, "메시지가 비어 있습니다.")
    if len(message) > 1000:
        raise HTTPException(400, "메시지가 너무 깁니다. (최대 1000자)")
    if s["lock"].locked():
        raise HTTPException(409, "이전 요청을 처리 중입니다.")
    request_id = "req_" + uuid.uuid4().hex[:12]

    async def stream():
        async with s["lock"]:
            try:
                async for ev in agent.run_turn(s, message, request_id):
                    if ev["type"] == "final":
                        trace = ev.pop("trace")
                        TRACES[request_id] = trace
                        with LOG_FILE.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(trace, ensure_ascii=False) + "\n")
                        ev["session"] = public_state(s)
                    yield sse(ev)
            except Exception as e:
                yield sse({"type": "error", "request_id": request_id, "message": f"처리 중 오류가 났습니다. ({type(e).__name__})"})

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/")
async def index():
    return FileResponse(BASE_DIR / "static" / "index.html")


app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
