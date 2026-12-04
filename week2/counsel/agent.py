"""보험 상담 멀티턴 RAG 에이전트 (Anthropic Messages API 직접 호출, 프레임워크 없음).

한 턴 = ①입력 → ②재작성·③의도분류(분석) → ④약관 검색(Function calling) → ⑤근거 판정(Rubric)
        → ⑥답변 생성·⑦구조화 출력(JSON Schema) → ⑧화면(SSE 이벤트)
  - 근거 0점이면 판정이 준 검색어로 한 번 다시 찾는다. 그래도 0점이면 답 대신 보류.
  - 분석에서 핵심 정보가 없다고 보면 검색하지 않고 되묻는다.
  - 답변의 인용은 서버가 검증한다: 이번 턴 근거에 있는 chunk_id이고 인용문이 원문에 글자 그대로 있어야 남긴다.

컨텍스트 엔지니어링
  - 정적 프리픽스(캐시): tools + system. 모든 단계가 같은 모델·tools·system·effort를 쓴다.
  - 동적 서픽스: [상담 고객] [고객 계약] [대화 상태] [최근 대화 3턴] [현재 질문] + 단계별 [앞 단계 결과] [이번 검색 근거].
    전체 대화 이력은 서버(history)에만 두고 LLM에는 보내지 않는다.
"""
import asyncio
import json
import os
import re
import time
from pathlib import Path

import anthropic
from dotenv import load_dotenv

from . import tools
from .prompts import ANALYZE_SCHEMA, ANSWER_SCHEMA, JUDGE_SCHEMA, SYSTEM_PROMPT

load_dotenv(Path(__file__).resolve().parents[2] / ".env")   # 저장소 최상위 .env

MODEL = "claude-haiku-5-5"
EFFORT = os.environ.get("COUNSEL_EFFORT", "medium")
client = anthropic.AsyncAnthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

WINDOW_TURNS = 3       # 최근 대화 몇 턴을 넣을지
TURN_CLIP = 300        # 최근 대화 한 항목 최대 글자
MAX_TOOL_ROUNDS = 4    # 검색 단계 LLM 호출 최대 횟수
MAX_TOKENS = {"분석": 2048, "검색": 2048, "판정": 3072, "답변": 4096}
NEED_CONTRACT = {"보장여부", "지급조건", "면책", "계약관리"}
CITE_MIN = 0.9         # 인용 검증: 인용문 2-gram 중 원문에 있어야 하는 비율
GREETING_REPLY = "네, 더 확인할 내용이 있으면 말씀해 주세요."

# 정적 프리픽스 ------------------------------------------------------------
SYSTEM_BLOCKS = [{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}]
RIDERS = ["보철치료보장특약A10", "보험금 대리청구 지정서비스특약Ⅱ", "신한단체취급보험료할인특약Ⅱ", "장애인전용보험전환특약",
          "크라운치료보장특약A10", "특정신체부위·질병보장제한부 인수특약", "특정임플란트치조골이식술치료보장특약A10", "표준하체인수특약"]
TOOLS = [
    {
        "name": "get_clause",
        "description": ("약관 조항 하나의 전문을 가져온다. search_policy 결과가 조항 중간에서 잘려 지급 조건·예외를 끝까지 "
                        "대조해야 할 때만 쓴다. label과 clause는 검색 결과의 '소속'과 '조항' 값을 그대로 넣는다."),
        "input_schema": {
            "type": "object",
            "properties": {
                "label": {"type": "string", "description": "검색 결과의 '소속' 값. 예: 제5관 보험료의 납입"},
                "clause": {"type": "string", "description": "검색 결과의 '조항' 값 또는 '제27조'처럼 조 번호"},
            },
            "required": ["label", "clause"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_contract",
        "description": ("지금 상담 중인 고객의 계약 정보를 조회한다: 가입 특약과 가입일, 계약일, 피보험자 나이, 납입 상태, "
                        "인수 조건(부담보 등), 청구 이력. 고객은 서버가 정하므로 입력은 없다. "
                        "보장 여부·면책·계약 관리 질문에서 [고객 계약]이 '없음'일 때 한 번만 호출한다."),
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "search_policy",
        "description": ("치아보험 약관에서 질문과 관련된 조항을 검색한다 (하이브리드 검색 + 리랭커). "
                        "결과마다 chunk_id, 소속(관·특약·부표), 조항, 쪽, 원문(최대 500자), 점수를 준다. "
                        "query는 약관 용어로 쓴다. 특정 특약에 대한 질문이면 rider로 그 특약 안에서만 찾는다."),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "약관 용어로 쓴 검색어. 예: 크라운치료 보험금 지급사유"},
                "k": {"type": "integer", "description": "결과 수 (1~8, 기본 5)"},
                "rider": {"type": ["string", "null"], "enum": RIDERS + [None], "description": "특약으로 범위 제한. 없으면 null"},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
]   # 이름순 고정 (순서가 바뀌면 캐시가 깨진다)
BASE = dict(model=MODEL, system=SYSTEM_BLOCKS, tools=TOOLS)
# 생각(thinking) 끄기 실험용. 켜고 끄는 값도 캐시 키에 들어가므로 서버 실행 동안은 고정한다.
if os.environ.get("COUNSEL_THINKING", "off") == "off":
    BASE["thinking"] = {"type": "disabled"}


def fmt_cfg(schema=None):
    cfg = {"effort": EFFORT}
    if schema:
        cfg["format"] = {"type": "json_schema", "schema": schema}
    return cfg


# 포맷 -----------------------------------------------------------------------
STATE_NAMES = [("topic", "주제"), ("rider", "특약"), ("treatment", "치료"), ("event_date", "시점")]


def fmt_state(state):
    if not any(state.get(k) for k, _ in STATE_NAMES):
        return "없음"
    return ", ".join(f"{n}: {state.get(k) or '없음'}" for k, n in STATE_NAMES)


def fmt_turns(turns):
    recent = turns[-WINDOW_TURNS:]
    if not recent:
        return "없음"
    clip = lambda s: s if len(s) <= TURN_CLIP else s[:TURN_CLIP] + "…"
    return "\n".join(f"상담사: {clip(t['user'])}\n엔진: {clip(t['assistant'])}" for t in recent)


def fmt_contract(c):
    if not c:
        return "없음"
    keep = {k: c[k] for k in ("customer_id", "insured", "contract_date", "renewal", "payment_status", "riders", "underwriting", "claims") if k in c}
    return json.dumps(keep, ensure_ascii=False, sort_keys=True)


def fmt_evidence(ev):
    if not ev:
        return "없음"
    return "\n\n".join(f"[{cid}] {h['소속']} | {h['조항']} | p.{h['쪽']}\n{h['원문']}" for cid, h in ev.items())


def build_context(session, message):
    return (f"[상담 고객]\n{session['customer_id'] or '선택 안 됨'}\n\n"
            f"[고객 계약]\n{fmt_contract(session['contract'])}\n\n"
            f"[대화 상태]\n{fmt_state(session['state'])}\n\n"
            f"[최근 대화]\n{fmt_turns(session['turns'])}\n\n"
            f"[현재 질문]\n{message}")


def usage_of(u):
    return {"input": u.input_tokens, "output": u.output_tokens,
            "cache_read": getattr(u, "cache_read_input_tokens", 0) or 0,
            "cache_creation": getattr(u, "cache_creation_input_tokens", 0) or 0}


def add_usage(total, u):
    for k, v in u.items():
        total[k] = total.get(k, 0) + v


def _norm(s):
    return re.sub(r"[\s#|*\-·ㆍ“”\"'‘’]", "", s)


def verify_citations(cites, evidence):
    """인용 검증: 이번 턴 근거의 chunk_id이고, 인용문(공백·기호 무시)의 글자 2-gram 90% 이상이 그 원문에 있어야 한다.
    (괄호 생략·문장 이어붙이기 같은 작은 차이는 허용, 원문에 없는 문장은 탈락)
    소속·조항·쪽은 LLM이 쓴 값 대신 서버의 근거 값으로 덮어쓴다."""
    bg = lambda s: {s[i:i + 2] for i in range(len(s) - 1)}
    ok, dropped = [], []
    for c in cites:
        h = evidence.get(c.get("chunk_id", ""))
        q = _norm(c.get("quote", ""))
        if h and len(q) >= 8 and (q in _norm(h["원문"]) or len(bg(q) & bg(_norm(h["원문"]))) / len(bg(q)) >= CITE_MIN):
            ok.append({"chunk_id": c["chunk_id"], "label": h["소속"], "clause": h["조항"], "page": h["쪽"], "quote": c["quote"]})
        else:
            dropped.append(c)
    return ok, dropped


# 도구 실행 (서버가 실행하고, 고객 범위는 세션이 정한다) -----------------------
async def run_tool(session, name, args, evidence):
    if name == "search_policy":
        res = await asyncio.to_thread(tools.search_policy, args.get("query", ""), args.get("k") or 5, args.get("rider"))
        for h in res["results"]:
            evidence.setdefault(h["chunk_id"], h)
        brief = f"{len(res['results'])}건" + (f" (필터: {res['rider_filter']})" if res["rider_filter"] else "")
        return res, brief
    if name == "get_clause":
        res = await asyncio.to_thread(tools.get_clause, args.get("label", ""), args.get("clause", ""))
        if res["found"]:
            cid = f"{res['chunk_id']}*"   # 조항 전문은 별도 id
            res["chunk_id"] = cid
            evidence[cid] = {k: res[k] for k in ("chunk_id", "소속", "조항", "쪽", "원문")}
            return res, f"{res['소속'][:14]} {res['조항'][:16]} p.{res['쪽']}"
        return res, "못 찾음"
    if name == "get_contract":
        res = tools.get_contract(session["customer_id"])
        if res.get("found"):
            session["contract"] = res
        return res, ("특약 " + ", ".join(r["name"] for r in res["riders"])) if res.get("found") else "고객 미선택"
    return {"error": f"unknown tool {name}"}, "오류"


# 단계 호출 ------------------------------------------------------------------
async def run_json_stage(name, text, schema):
    t = time.perf_counter()
    r = await client.messages.create(**BASE, max_tokens=MAX_TOKENS[name], tool_choice={"type": "none"},
                                     output_config=fmt_cfg(schema),
                                     messages=[{"role": "user", "content": f"[이번 단계: {name}]\n\n{text}"}])
    out = "".join(b.text for b in r.content if b.type == "text")
    try:
        data = json.loads(out)
    except json.JSONDecodeError:
        data = None
    return data, usage_of(r.usage), round((time.perf_counter() - t) * 1000), r.stop_reason


async def warmup():
    """서버 시작 시 검색 모델을 올리고 정적 프리픽스를 캐시에 쓴다."""
    await asyncio.to_thread(tools.retriever)
    r = await client.messages.create(**BASE, max_tokens=1, output_config=fmt_cfg(), tool_choice={"type": "none"},
                                     messages=[{"role": "user", "content": "warmup"}])
    return usage_of(r.usage)


def partial_answer(buf):
    """스트리밍 중인 JSON 문자열에서 첫 키 "answer"의 지금까지 값을 꺼낸다."""
    m = re.search(r'"answer"\s*:\s*"', buf)
    if not m:
        return ""
    s, i, out = buf[m.end():], 0, []
    while i < len(s):
        ch = s[i]
        if ch == '"':
            break
        if ch == "\\":
            if i + 1 >= len(s):
                break
            nxt = s[i + 1]
            if nxt == "u":
                if i + 6 > len(s):
                    break
                out.append(chr(int(s[i + 2:i + 6], 16)))
                i += 6
                continue
            out.append({"n": "\n", "t": "\t", '"': '"', "\\": "\\", "/": "/"}.get(nxt, nxt))
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


async def run_turn(session, message, request_id):
    trace = {"request_id": request_id, "counselor": session["counselor_id"], "customer_id": session["customer_id"],
             "message": message, "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "stages": [], "tool_calls": []}
    total = {}
    yield {"type": "request", "request_id": request_id}
    ctx = build_context(session, message)

    # ②③ 분석: 재작성 + 의도 분류 + 되묻기 판단 + 검색어 --------------------------
    yield {"type": "stage", "name": "analyze", "status": "start"}
    an, u, ms, _ = await run_json_stage("분석", ctx, ANALYZE_SCHEMA)
    an = an or {"standalone_question": message, "intent": "불명확", "rider": None, "need_clarification": False,
                "clarify_question": None, "search_queries": [message], "state_update": {}}
    add_usage(total, u)
    trace["stages"].append({"name": "analyze", "ms": ms, "usage": u, "result": an})
    yield {"type": "stage", "name": "analyze", "status": "done", "ms": ms, "result": an, "usage": u}

    evidence, judge = {}, None
    if an["intent"] == "인사":
        # 감사·인사·마무리는 검색 없이 짧게 답한다
        result = {"answer": GREETING_REPLY, "answer_status": "답변", "citations": [], "state_update": {}}
        yield {"type": "delta", "text": result["answer"]}
    elif an["need_clarification"] and an.get("clarify_question"):
        # 핵심 정보가 없으면 검색·판정·답변 호출 없이 되묻는다
        result = {"answer": an["clarify_question"], "answer_status": "되묻기", "citations": [], "state_update": an["state_update"]}
        yield {"type": "delta", "text": result["answer"]}
    else:
        # ④ 검색: Function calling 루프 ---------------------------------------
        yield {"type": "stage", "name": "search", "status": "start"}
        prev = json.dumps({k: an[k] for k in ("standalone_question", "intent", "rider", "search_queries")}, ensure_ascii=False)
        messages = [{"role": "user", "content": f"[이번 단계: 검색]\n\n{ctx}\n\n[앞 단계 결과]\n{prev}"}]
        t, su, rounds = time.perf_counter(), {}, 0
        for _ in range(MAX_TOOL_ROUNDS):
            rounds += 1
            tc = {"type": "auto"} if rounds < MAX_TOOL_ROUNDS else {"type": "none"}
            msg = await client.messages.create(**BASE, max_tokens=MAX_TOKENS["검색"], tool_choice=tc,
                                               output_config=fmt_cfg(), messages=messages)
            add_usage(su, usage_of(msg.usage))
            if msg.stop_reason != "tool_use":
                break
            messages.append({"role": "assistant", "content": msg.content})
            results = []
            for b in msg.content:
                if b.type != "tool_use":
                    continue
                yield {"type": "tool_call", "name": b.name, "input": b.input}
                res, brief = await run_tool(session, b.name, b.input, evidence)
                trace["tool_calls"].append({"name": b.name, "input": b.input, "result": brief})
                yield {"type": "tool_result", "name": b.name, "summary": brief}
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": json.dumps(res, ensure_ascii=False)})
            messages.append({"role": "user", "content": results})
        if not evidence:   # LLM이 도구를 안 불렀으면 분석 검색어로 직접 찾는다
            for q in an["search_queries"][:2] or [an["standalone_question"]]:
                await run_tool(session, "search_policy", {"query": q, "k": 5, "rider": an.get("rider") if an.get("rider") in RIDERS else None}, evidence)
        if session["customer_id"] and not session["contract"] and an["intent"] != "약관외":
            # LLM이 계약을 안 봤으면 서버가 조회한다 (가입 특약을 모르고 '확인 불가'라고 답하지 않게)
            yield {"type": "tool_call", "name": "get_contract", "input": {}}
            _, brief = await run_tool(session, "get_contract", {}, evidence)
            trace["tool_calls"].append({"name": "get_contract(서버 보충)", "input": {}, "result": brief})
            yield {"type": "tool_result", "name": "get_contract", "summary": brief}
        ms = round((time.perf_counter() - t) * 1000)
        add_usage(total, su)
        trace["stages"].append({"name": "search", "ms": ms, "usage": su, "result": f"{rounds}회 호출, 근거 {len(evidence)}건"})
        yield {"type": "stage", "name": "search", "status": "done", "ms": ms, "usage": su, "result": f"근거 {len(evidence)}건"}

        # ⑤ 근거 판정 (0점이면 판정이 준 검색어로 한 번 더 찾고 다시 판정) -------------
        for attempt in (1, 2):
            yield {"type": "stage", "name": "judge", "status": "start"}
            jtext = (f"{build_context(session, message)}\n\n[앞 단계 결과]\n재작성 질문: {an['standalone_question']}\n의도: {an['intent']}"
                     f"\n\n[이번 검색 근거]\n{fmt_evidence(evidence)}")
            judge, u, ms, _ = await run_json_stage("판정", jtext, JUDGE_SCHEMA)
            judge = judge or {"checks": [], "score": 0, "reason": "판정 출력 파싱 실패", "evidence_ids": [], "retry_query": None, "missing_info": []}
            add_usage(total, u)
            trace["stages"].append({"name": f"judge{attempt}", "ms": ms, "usage": u, "result": judge})
            yield {"type": "stage", "name": "judge", "status": "done", "ms": ms, "usage": u,
                   "result": {"score": judge["score"], "reason": judge["reason"]}}
            if judge["score"] > 0 or attempt == 2 or not judge.get("retry_query"):
                break
            yield {"type": "tool_call", "name": "search_policy", "input": {"query": judge["retry_query"]}}
            _, brief = await run_tool(session, "search_policy", {"query": judge["retry_query"], "k": 5}, evidence)
            trace["tool_calls"].append({"name": "search_policy(재검색)", "input": {"query": judge["retry_query"]}, "result": brief})
            yield {"type": "tool_result", "name": "search_policy", "summary": f"재검색 {brief}"}

        use = {c: evidence[c] for c in judge["evidence_ids"] if c in evidence} or evidence
        if judge["score"] == 0 and an["intent"] != "약관외":
            # 근거 없음: 답변 생성 없이 보류 (지어내지 않는다)
            need = judge.get("missing_info") or []
            text = "약관에서 이 질문에 답할 근거 조항을 찾지 못해 답변을 보류합니다."
            if need:
                text += " 다음을 확인해 주시면 다시 찾아보겠습니다: " + ", ".join(need)
            result = {"answer": text, "answer_status": "보류", "citations": [], "state_update": an["state_update"]}
            yield {"type": "delta", "text": text}
        else:
            # ⑥⑦ 답변 생성 + 구조화 출력 (answer 필드를 스트리밍으로 보여준다) ---------
            yield {"type": "stage", "name": "answer", "status": "start"}
            atext = (f"{build_context(session, message)}\n\n[앞 단계 결과]\n재작성 질문: {an['standalone_question']}\n의도: {an['intent']}\n"
                     f"판정: {json.dumps({k: judge[k] for k in ('score', 'reason', 'checks', 'missing_info')}, ensure_ascii=False)}"
                     f"\n\n[이번 검색 근거]\n{fmt_evidence(use)}")
            t, buf, shown = time.perf_counter(), "", ""
            async with client.messages.stream(**BASE, max_tokens=MAX_TOKENS["답변"], tool_choice={"type": "none"},
                                              output_config=fmt_cfg(ANSWER_SCHEMA),
                                              messages=[{"role": "user", "content": f"[이번 단계: 답변]\n\n{atext}"}]) as st:
                async for piece in st.text_stream:
                    buf += piece
                    cur = partial_answer(buf)
                    if len(cur) > len(shown):
                        yield {"type": "delta", "text": cur[len(shown):]}
                        shown = cur
                final = await st.get_final_message()
            u = usage_of(final.usage)
            ms = round((time.perf_counter() - t) * 1000)
            add_usage(total, u)
            try:
                result = json.loads(buf)
            except json.JSONDecodeError:
                result = {"answer": shown or "답변 생성 중 오류가 났습니다.", "answer_status": "보류", "citations": [], "state_update": {}}
            trace["stages"].append({"name": "answer", "ms": ms, "usage": u, "result": result})
            yield {"type": "stage", "name": "answer", "status": "done", "ms": ms, "usage": u, "result": result["answer_status"]}

    # 인용 검증: 근거 없는 '답변'은 내보내지 않는다 ---------------------------------
    cites, dropped = verify_citations(result.get("citations", []), evidence)
    result["citations"] = cites
    if dropped:
        trace["dropped_citations"] = dropped
    if result["answer_status"] in ("답변", "부분답변") and not cites and evidence:
        trace["downgraded"] = result["answer"]
        result["answer"] = "인용할 약관 원문을 확인하지 못해 답변을 보류합니다. 질문을 조금 더 구체적으로 말씀해 주세요."
        result["answer_status"] = "보류"
        yield {"type": "replace", "text": result["answer"]}

    # 상태 갱신 (숏텀 메모리) ----------------------------------------------------
    for src in (an.get("state_update") or {}, result.get("state_update") or {}):
        for k, v in src.items():
            if v:
                session["state"][k] = v
    session["turns"].append({"user": message, "assistant": result["answer"]})
    session["history"].append({"request_id": request_id, "user": message, "rewritten": an["standalone_question"],
                               "intent": an["intent"], "status": result["answer_status"], "assistant": result["answer"],
                               "citations": cites, "ts": trace["ts"]})
    add_usage(session["usage"], total)

    shown_ev = [{**{k: h[k] for k in ("chunk_id", "소속", "조항", "쪽", "원문")}, "cited": any(c["chunk_id"] == cid for c in cites)}
                for cid, h in evidence.items()]
    trace.update(usage_total=total, result=result, judge_score=judge["score"] if judge else None, evidence_ids=list(evidence))
    yield {"type": "final", "answer": result["answer"], "status": result["answer_status"], "citations": cites,
           "evidence": shown_ev, "rewritten": an["standalone_question"], "intent": an["intent"],
           "judge": judge and {"score": judge["score"], "reason": judge["reason"], "checks": judge["checks"]},
           "state": session["state"], "usage": total, "trace": trace}
