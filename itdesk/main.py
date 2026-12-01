"""FastAPI 백엔드. API 키, 모델 호출, 도구 실행은 전부 서버에서 처리한다."""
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

from . import agent

BASE_DIR = Path(__file__).parent
USERS = json.loads((BASE_DIR / "data" / "users.json").read_text(encoding="utf-8"))
LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(exist_ok=True)
LOG_FILE = LOG_DIR / "requests.jsonl"

SESSIONS: dict[str, dict] = {}  # token -> 세션 (로그인한 user_id가 상태값)
TRACES: dict[str, dict] = {}  # request_id -> 처리 기록 (로그와 연결)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        u = await agent.warmup()
        print(f"[warmup] 정적 프리픽스 캐시 준비: cache_creation={u['cache_creation']} cache_read={u['cache_read']}")
    except Exception as e:  # 워밍업 실패는 서비스에 영향 없음
        print(f"[warmup] 건너뜀: {e}")
    yield


app = FastAPI(title="IT 헬프데스크 챗봇", lifespan=lifespan)


class LoginReq(BaseModel):
    user_id: str


class ChatReq(BaseModel):
    message: str


def new_session(user_id: str) -> dict:
    return {"user_id": user_id, "slots": {}, "turns": [], "facts": {}, "history": [],
            "usage": {}, "lock": asyncio.Lock()}


def get_session(token: str | None) -> dict:
    s = SESSIONS.get(token or "")
    if not s:
        raise HTTPException(401, "로그인이 필요합니다.")
    return s


def public_state(s: dict) -> dict:
    user = USERS[s["user_id"]]
    return {
        "user": {"id": s["user_id"], "name": user["name"], "team": user["team"]},
        "samples": user["samples"],
        "assets": [{"asset_id": a["asset_id"], "type": a["type"], "model": a["model"], "status": a["status"],
                    "issues": len(a["known_issues"])} for a in user["assets"].values()],
        "slots": s["slots"],
        "turns": len(s["history"]),
        "usage": s["usage"],
    }


@app.post("/api/login")
async def login(req: LoginReq):
    uid = req.user_id.strip()
    if uid not in USERS:
        raise HTTPException(404, "등록되지 않은 사용자 ID입니다.")
    token = secrets.token_urlsafe(24)
    SESSIONS[token] = new_session(uid)
    return {"token": token, **public_state(SESSIONS[token])}


@app.post("/api/logout")
async def logout(x_session_token: str | None = Header(None)):
    SESSIONS.pop(x_session_token or "", None)
    return {"ok": True}


@app.get("/api/me")
async def me(x_session_token: str | None = Header(None)):
    return public_state(get_session(x_session_token))


@app.post("/api/reset")
async def reset(x_session_token: str | None = Header(None)):
    s = get_session(x_session_token)
    s.update(slots={}, turns=[], facts={}, history=[])
    return public_state(s)


@app.get("/api/requests/{request_id}")
async def get_request(request_id: str, x_session_token: str | None = Header(None)):
    s = get_session(x_session_token)
    t = TRACES.get(request_id)
    if not t or t["user_id"] != s["user_id"]:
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
    if len(message) > 2000:
        raise HTTPException(400, "메시지가 너무 깁니다. (최대 2000자)")
    if s["lock"].locked():
        raise HTTPException(409, "이전 요청을 처리 중입니다.")
    user = USERS[s["user_id"]]
    request_id = "req_" + uuid.uuid4().hex[:12]

    async def stream():
        async with s["lock"]:
            try:
                async for ev in agent.run_turn(user, s, message, request_id):
                    if ev["type"] == "final":
                        trace = ev.pop("trace")
                        TRACES[request_id] = trace
                        with LOG_FILE.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(trace, ensure_ascii=False) + "\n")
                        ev["state"] = public_state(s)
                    yield sse(ev)
            except Exception as e:
                yield sse({"type": "error", "request_id": request_id, "message": f"처리 중 오류가 났습니다. ({type(e).__name__})"})

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/")
async def index():
    return FileResponse(BASE_DIR / "static" / "index.html")


app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
