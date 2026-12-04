"""Anthropic Messages API를 직접 호출하는 에이전트 (프레임워크 없음).

한 턴 = 분류 → 추출 → 점수 → 응답(function calling), 모두 같은 정적 프리픽스를 공유한다.

컨텍스트 엔지니어링
- 정적 프리픽스 (캐시): tools + system. 요청마다 바이트가 같다. system 마지막 블록에 cache_control을 둔다.
- 동적 서픽스 (캐시 안 함): user 메시지에 [사용자] [확정 상태] [최근 대화] [조회 사실] [현재 요청] [앞 단계 결과]만 담는다.
- 모든 단계가 같은 tools, system, effort, 모델을 쓴다. 단계마다 달라지는 것은 user 메시지와 tool_choice뿐이라 캐시가 깨지지 않는다.
"""
import json
import os
import time
from pathlib import Path

import anthropic
from dotenv import load_dotenv

from .prompts import SYSTEM_PROMPT

load_dotenv(Path(__file__).resolve().parents[2] / ".env")   # 저장소 최상위 .env

MODEL = "claude-haiku-5-5"
client = anthropic.AsyncAnthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

WINDOW_TURNS = 4  # 숏텀메모리: 프롬프트에 넣는 최근 대화 턴 수
TURN_CLIP = 400  # 최근 대화 한 항목당 최대 글자 수
MAX_TOOL_ROUNDS = 4
# 단계별 max_tokens. 숨겨진 사고(thinking) 토큰도 이 한도에 포함된다.
# 점수 단계는 출력이 1,250~1,430토큰까지 나와서 1,536으로는 약 1/8이 JSON 앞에서 잘렸다. (평가로 발견)
STAGE_MAX_TOKENS = {"분류": 2048, "추출": 2048, "점수": 4096}

# 정적 프리픽스 ------------------------------------------------------------
SYSTEM_BLOCKS = [{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}]
TOOLS = [
    {
        "name": "lookup_asset",
        "description": (
            "로그인한 사용자의 자산 DB에서 자산번호(asset_id)로 자산을 조회한다. "
            "종류, 모델, 담당자, OS, 현재 상태, 알려진 장애 목록을 반환한다. "
            "자산번호가 있을 때만 호출한다."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "asset_id": {"type": "string", "description": "자산번호. 예: NB-2023-0412, PC-7781, SRV-DEV-33"}
            },
            "required": ["asset_id"],
        },
    }
]
# 모델, tools, system, effort는 모든 호출에서 고정한다. (바뀌면 캐시가 깨진다)
BASE = dict(model=MODEL, system=SYSTEM_BLOCKS, tools=TOOLS, output_config={"effort": "low"})

LABELS = {"장애", "권한", "사용법", "기타"}


# 파싱 / 포맷 ---------------------------------------------------------------
def section(text: str, head: str) -> str:
    i = text.rfind(head)
    return text[i + len(head):].strip() if i >= 0 else ""


def parse_label(cls_text: str) -> str:
    """분류 단계 출력에서 '## 최종 분류' 첫 줄을 라벨로 뽑는다. 섹션이 없거나 목록 밖이면 '빈값'."""
    sec = section(cls_text, "## 최종 분류")
    label = sec.splitlines()[0].strip() if sec else "빈값"
    return label if label in LABELS else "빈값"


def parse_extract(ext_text: str):
    """추출 단계 출력 -> (slots_new, parsed). parsed는 JSON 객체를 읽었는지 여부(평가용)."""
    ext = parse_json(section(ext_text, "## 추출 결과")) or parse_json(ext_text)
    slots_new = {k: (ext.get(k) or None) for k in ("asset_id", "os", "symptom")}
    if slots_new["asset_id"]:
        slots_new["asset_id"] = str(slots_new["asset_id"]).strip().upper()
    return slots_new, bool(ext)


def parse_score(sc_text: str) -> dict:
    """점수 단계 출력 -> {M1..M7, total, final(0/1/2 또는 None), missing(list), parsed}."""
    sc = parse_json(section(sc_text, "## 점수")) or parse_json(sc_text)
    return {
        **{f"M{i}": sc.get(f"M{i}") for i in range(1, 8)},
        "total": sc.get("total"),
        "final": sc.get("final") if sc.get("final") in (0, 1, 2) else None,
        "missing": sc.get("missing") if isinstance(sc.get("missing"), list) else [],
        "parsed": bool(sc),
    }


def parse_json(text: str) -> dict:
    a, b = text.find("{"), text.rfind("}")
    if a < 0 or b < a:
        return {}
    try:
        return json.loads(text[a:b + 1])
    except json.JSONDecodeError:
        return {}


def usage_of(u) -> dict:
    return {
        "input": u.input_tokens,
        "output": u.output_tokens,
        "cache_read": getattr(u, "cache_read_input_tokens", 0) or 0,
        "cache_creation": getattr(u, "cache_creation_input_tokens", 0) or 0,
    }


def add_usage(total: dict, u: dict) -> None:
    for k, v in u.items():
        total[k] = total.get(k, 0) + v


def fmt_slots(slots: dict) -> str:
    if not slots:
        return "없음"
    names = [("asset_id", "자산번호"), ("os", "OS"), ("symptom", "증상"), ("category", "분류"), ("score", "점수")]
    return "\n".join(f"- {label}: {slots.get(key, '없음') if slots.get(key) is not None else '없음'}" for key, label in names)


def fmt_turns(turns: list) -> str:
    recent = turns[-WINDOW_TURNS:]
    if not recent:
        return "없음"
    clip = lambda s: s if len(s) <= TURN_CLIP else s[:TURN_CLIP] + "…"
    return "\n".join(f"사용자: {clip(t['user'])}\n챗봇: {clip(t['assistant'])}" for t in recent)


def fmt_facts(facts: dict) -> str:
    if not facts:
        return "없음"
    return "\n".join(f"- {aid}: {json.dumps(f, ensure_ascii=False, sort_keys=True)}" for aid, f in sorted(facts.items()))


def build_context(user: dict, session: dict, message: str) -> str:
    """동적 서픽스: 현재 요청 + 확정 상태 + 숏텀메모리 + 조회 사실만 보낸다. 원본 이력은 서버에만 둔다."""
    return (
        f"[사용자]\n{user['name']} ({user['team']})\n\n"
        f"[확정 상태]\n{fmt_slots(session['slots'])}\n\n"
        f"[최근 대화]\n{fmt_turns(session['turns'])}\n\n"
        f"[조회 사실]\n{fmt_facts(session['facts'])}\n\n"
        f"[현재 요청]\n{message}"
    )


# 도구 실행 (사용자 상태로 범위를 제한한다) ----------------------------------
def lookup_asset(user: dict, asset_id: str) -> dict:
    """로그인한 사용자의 자산만 조회한다. 모델이 넘기는 값은 asset_id뿐이고, 어느 사용자의 DB인지는 서버 상태로 정한다."""
    asset = user["assets"].get(str(asset_id).strip().upper())
    if asset is None:
        return {"found": False, "asset_id": asset_id}
    return {"found": True, **asset}


# 단계 호출 ------------------------------------------------------------------
async def run_stage(name: str, text: str, max_tokens: int):
    t = time.perf_counter()
    r = await client.messages.create(
        **BASE, max_tokens=max_tokens, tool_choice={"type": "none"},
        messages=[{"role": "user", "content": f"[이번 단계: {name}]\n\n{text}"}],
    )
    out = "".join(b.text for b in r.content if b.type == "text")
    return out, usage_of(r.usage), (time.perf_counter() - t) * 1000


async def warmup() -> dict:
    """서버 시작 시 정적 프리픽스를 미리 캐시에 쓴다. (max_tokens=0이면 출력 없이 prefill만 한다)"""
    r = await client.messages.create(
        **BASE, max_tokens=0, tool_choice={"type": "none"},
        messages=[{"role": "user", "content": "warmup"}],
    )
    return usage_of(r.usage)


async def run_turn(user: dict, session: dict, message: str, request_id: str):
    """한 턴을 처리하며 진행 이벤트를 yield한다. 마지막에 final 이벤트를 낸다."""
    trace = {"request_id": request_id, "user_id": session["user_id"], "message": message,
             "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "stages": [], "tool_calls": []}
    total = {}
    ctx = build_context(user, session, message)
    yield {"type": "request", "request_id": request_id}

    # 1. 분류
    yield {"type": "stage", "name": "classify", "status": "start"}
    cls_text, u, ms = await run_stage("분류", ctx, STAGE_MAX_TOKENS["분류"])
    label = parse_label(cls_text)
    trace["stages"].append({"name": "classify", "ms": round(ms), "usage": u, "result": label})
    add_usage(total, u)
    yield {"type": "stage", "name": "classify", "status": "done", "ms": round(ms), "result": label, "usage": u}

    # 2. 추출
    yield {"type": "stage", "name": "extract", "status": "start"}
    ext_text, u, ms = await run_stage("추출", f"{ctx}\n\n[앞 단계 결과]\n분류: {label}", STAGE_MAX_TOKENS["추출"])
    slots_new, _ = parse_extract(ext_text)
    trace["stages"].append({"name": "extract", "ms": round(ms), "usage": u, "result": slots_new})
    add_usage(total, u)
    yield {"type": "stage", "name": "extract", "status": "done", "ms": round(ms), "result": slots_new, "usage": u}

    # 3. 점수
    yield {"type": "stage", "name": "score", "status": "start"}
    prev = f"[앞 단계 결과]\n분류: {label}\n추출: {json.dumps(slots_new, ensure_ascii=False)}"
    sc_text, u, ms = await run_stage("점수", f"{ctx}\n\n{prev}", STAGE_MAX_TOKENS["점수"])
    sc = parse_score(sc_text)
    final_score = sc["final"]
    missing = sc["missing"]
    trace["stages"].append({"name": "score", "ms": round(ms), "usage": u,
                            "result": {"total": sc.get("total"), "final": final_score, "missing": missing}})
    add_usage(total, u)
    yield {"type": "stage", "name": "score", "status": "done", "ms": round(ms),
           "result": {"total": sc.get("total"), "final": final_score, "missing": missing}, "usage": u}

    # 4. 응답: function calling 루프 (tool_use -> tool_result -> 최종 응답)
    yield {"type": "stage", "name": "answer", "status": "start"}
    prev4 = (f"[앞 단계 결과]\n분류: {label}\n추출: {json.dumps(slots_new, ensure_ascii=False)}\n"
             f"점수: 합계 {sc.get('total')}, 최종 {final_score}, 부족한 정보: {json.dumps(missing, ensure_ascii=False)}")
    messages = [{"role": "user", "content": f"[이번 단계: 응답]\n\n{ctx}\n\n{prev4}"}]
    t = time.perf_counter()
    answer, stage_usage, rounds = "", {}, 0
    for _ in range(MAX_TOOL_ROUNDS):
        rounds += 1
        async with client.messages.stream(**BASE, max_tokens=2048, tool_choice={"type": "auto"}, messages=messages) as stream:
            async for piece in stream.text_stream:
                answer += piece
                yield {"type": "delta", "text": piece}
            msg = await stream.get_final_message()
        add_usage(stage_usage, usage_of(msg.usage))
        if msg.stop_reason != "tool_use":
            break
        # 도구 호출 전에 새어 나온 텍스트는 지운다
        answer = ""
        yield {"type": "reset"}
        messages.append({"role": "assistant", "content": msg.content})
        results = []
        for block in msg.content:
            if block.type != "tool_use":
                continue
            yield {"type": "tool_call", "name": block.name, "input": block.input}
            result = lookup_asset(user, block.input.get("asset_id", "")) if block.name == "lookup_asset" else {"error": "unknown tool"}
            session["facts"][str(block.input.get("asset_id", "")).strip().upper()] = {
                k: v for k, v in result.items() if k != "asset_id"}
            summary = ("found: false" if not result.get("found") else
                       f"found: true, 상태 {result['status']}, 알려진 장애 {len(result['known_issues'])}건")
            trace["tool_calls"].append({"name": block.name, "input": block.input, "result": summary})
            yield {"type": "tool_result", "summary": summary}
            results.append({"type": "tool_result", "tool_use_id": block.id, "content": json.dumps(result, ensure_ascii=False)})
        messages.append({"role": "user", "content": results})
    ms = (time.perf_counter() - t) * 1000
    trace["stages"].append({"name": "answer", "ms": round(ms), "usage": stage_usage, "result": f"{rounds}회 호출"})
    add_usage(total, stage_usage)
    yield {"type": "stage", "name": "answer", "status": "done", "ms": round(ms), "result": f"{rounds}회 호출", "usage": stage_usage}

    # 숏텀메모리 갱신: 확정 상태(슬롯) + 최근 대화 윈도우. 전체 이력은 서버 history에 따로 보관한다.
    for k, v in slots_new.items():
        if v:
            session["slots"][k] = v
    # 조회해도 없던 자산번호는 확정하지 않는다. (다음 턴에 다시 받는다)
    aid = session["slots"].get("asset_id")
    if aid and session["facts"].get(aid, {}).get("found") is False:
        session["slots"].pop("asset_id")
    session["slots"]["category"] = label
    session["slots"]["score"] = final_score
    session["turns"].append({"user": message, "assistant": answer, "request_id": request_id})
    session["history"].append({"request_id": request_id, "user": message, "assistant": answer, "ts": trace["ts"]})
    add_usage(session["usage"], total)

    trace["usage_total"] = total
    trace["answer"] = answer
    yield {"type": "final", "text": answer, "slots": session["slots"], "usage": total, "trace": trace}
