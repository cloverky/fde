"""분류(classify) 태스크 평가 스크립트.

서비스(itdesk.agent)의 build_context / run_stage / parse_label을 그대로 재사용해서
실제 서비스와 같은 프롬프트로 1단계 분류를 평가한다.

사용 예:
    .\\venv\\Scripts\\python.exe eval\\run_cls_eval.py --note "분류 프롬프트에 복수 의도 우선순위 추가"
    .\\venv\\Scripts\\python.exe eval\\run_cls_eval.py --mock --difficulty hard --note "mock 검증"
"""
import argparse
import asyncio
import csv
import hashlib
import json
import re
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import evalkit  # noqa: E402  (비용, 지연 통계, CSV 누적 기록)

LABEL_ORDER = ["장애", "권한", "사용법", "기타", "빈값"]
EVAL_USER = {"name": "평가용", "team": "평가팀"}  # 서비스의 [사용자] 자리에 넣는 고정값
EXPERIMENT_COLUMNS = [
    "run_id", "date", "note", "model", "dataset", "n_total", "n_evaluated", "n_errors",
    "accuracy", "macro_f1", "weighted_f1", "hard_accuracy",
    "f1_장애", "f1_권한", "f1_사용법", "f1_기타", "f1_빈값",
    "prompt_hash", "avg_latency_ms", "cache_read_tokens", "input_tokens", "output_tokens", "mock",
    "p50_latency_ms", "p95_latency_ms", "wall_seconds", "cache_creation_tokens",
    "cost_usd", "cost_per_1k_usd", "cost_per_correct_usd",
]
MOCK_EVERY = 7  # mock: 7번째(1-based)마다 오답


# 메트릭 (의존성 없이 직접 구현) ------------------------------------------------
def _div(a, b):
    return a / b if b else 0.0


def confusion_matrix(golds, preds, labels=LABEL_ORDER):
    idx = {l: i for i, l in enumerate(labels)}
    m = [[0] * len(labels) for _ in labels]
    for g, p in zip(golds, preds):
        p = p if p in idx else "빈값"
        m[idx[g]][idx[p]] += 1
    return m


def compute_metrics(golds, preds, difficulties=None, labels=LABEL_ORDER):
    """golds/preds: 같은 길이의 라벨 리스트. 분모 0이면 0.0."""
    preds = [p if p in labels else "빈값" for p in preds]
    n = len(golds)
    cm = confusion_matrix(golds, preds, labels)
    per = {}
    for i, l in enumerate(labels):
        tp = cm[i][i]
        support = sum(cm[i])
        pred_n = sum(cm[r][i] for r in range(len(labels)))
        p, r = _div(tp, pred_n), _div(tp, support)
        per[l] = {"precision": p, "recall": r, "f1": _div(2 * p * r, p + r), "support": support}
    correct = sum(g == p for g, p in zip(golds, preds))
    total_support = sum(v["support"] for v in per.values())
    hard = [(g, p) for g, p, d in zip(golds, preds, difficulties or [None] * n) if d == "hard"]
    return {
        "accuracy": _div(correct, n),
        "macro_f1": _div(sum(v["f1"] for v in per.values()), len(labels)),
        "weighted_f1": _div(sum(v["f1"] * v["support"] for v in per.values()), total_support),
        "hard_accuracy": _div(sum(g == p for g, p in hard), len(hard)),
        "n_hard": len(hard),
        "per_label": per,
        "confusion_matrix": cm,
    }


def format_confusion(cm, labels=LABEL_ORDER):
    def width(s):  # 한글은 2칸으로 계산
        return sum(2 if ord(c) > 0x7F else 1 for c in s)

    def pad(s, w):
        return " " * (w - width(s)) + s

    head = ["정답\\예측"] + [f"{l}" for l in labels]
    rows = [[l] + [str(v) for v in cm[i]] for i, l in enumerate(labels)]
    w = max(width(c) for r in [head] + rows for c in r) + 1
    return "\n".join("".join(pad(c, w) for c in r) for r in [head] + rows)


# 데이터 ----------------------------------------------------------------------
def load_dataset(path: Path):
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))
    return items


def to_session(context):
    """데이터셋 context -> 서비스 session 형태."""
    ctx = context or {}
    turns = [{"user": t["user"], "assistant": t["assistant"]} for t in (ctx.get("recent") or [])]
    return {"slots": dict(ctx.get("slots") or {}), "turns": turns, "facts": {}}


def load_target_module(target):
    """--target v1 -> llm_cls.py, v2 -> llm_cls_v2.py (프로젝트 루트의 단일 파일 분류기). service는 None."""
    if target == "v1":
        import llm_cls
        return llm_cls
    if target == "v2":
        import llm_cls_v2
        return llm_cls_v2
    if target == "v3":
        import llm_cls_v3
        return llm_cls_v3
    return None


def prompt_hash(target="service", mod=None):
    if mod is not None:
        text = mod.SYSTEM_PROMPT
    else:
        from itdesk.prompts import SYSTEM_PROMPT as text
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


# v1(llm_cls.py)은 출력 형식이 없는 자연어 응답이라 라벨을 휴리스틱으로 뽑는다.
# 1순위: "'권한' 유형입니다", "사용법으로 분류됩니다"처럼 판정 어미가 붙은 라벨, 2순위: 가장 먼저 나온 라벨 단어, 없으면 빈값.
_FREE_LABEL = re.compile(r"(장애|권한|사용법|기타)['’”\"]?\s*(?:으로\s*분류|로\s*분류|유형|입니다)")
_ANY_LABEL = re.compile(r"장애|권한|사용법|기타")


def parse_freetext_label(text):
    m = _FREE_LABEL.search(text) or _ANY_LABEL.search(text)
    if not m:
        return "빈값"
    return m.group(1) if m.lastindex else m.group(0)


# 예측 ------------------------------------------------------------------------
def mock_predict(i, item):
    """정답을 맞히되 7번째마다 결정적으로 오답(라벨 순서상 다음 라벨)."""
    gold = item["label"]
    if (i + 1) % MOCK_EVERY == 0:
        return LABEL_ORDER[(LABEL_ORDER.index(gold) + 1) % len(LABEL_ORDER)]
    return gold


_tl = threading.local()


def install_usage_capture(mod):
    """mod.client.messages.create를 감싸 스레드별로 마지막 호출의 usage를 저장한다. (v1~v3 비용 측정용)"""
    if getattr(mod.client.messages, "_usage_wrapped", False):
        return
    orig = mod.client.messages.create

    def wrapped(*a, **kw):
        r = orig(*a, **kw)
        u = r.usage
        _tl.usage = {"input": u.input_tokens, "output": u.output_tokens,
                     "cache_read": getattr(u, "cache_read_input_tokens", 0) or 0,
                     "cache_creation": getattr(u, "cache_creation_input_tokens", 0) or 0}
        return r

    mod.client.messages.create = wrapped
    mod.client.messages._usage_wrapped = True


def _call_mod(mod, question):
    _tl.usage = {}
    text = mod.classify(question)
    return text, dict(_tl.usage)


async def classify_one(agent, item, target="service", mod=None):
    if mod is not None:
        # llm_cls.py / llm_cls_v2.py: classify(질문 문자열)만 받는다. context(후속 발화 맥락)는 전달할 수 없다.
        t0 = time.perf_counter()
        text, usage = await asyncio.to_thread(_call_mod, mod, item["question"])
        ms = (time.perf_counter() - t0) * 1000
        pred = parse_freetext_label(text) if target == "v1" else agent.parse_label(text)
        return pred, usage, ms, text
    ctx = agent.build_context(EVAL_USER, to_session(item.get("context")), item["question"])
    text, usage, ms = await agent.run_stage("분류", ctx, agent.STAGE_MAX_TOKENS["분류"])
    return agent.parse_label(text), usage, ms, text


async def run_all(agent, items, concurrency, mock, target="service", mod=None):
    sem = asyncio.Semaphore(max(1, concurrency))
    results = [None] * len(items)

    async def work(i, item):
        if mock:
            results[i] = {"pred": mock_predict(i, item), "usage": {}, "ms": None, "error": "", "raw": ""}
            return
        async with sem:
            try:
                pred, usage, ms, raw = await classify_one(agent, item, target, mod)
                results[i] = {"pred": pred, "usage": usage, "ms": ms, "error": "", "raw": raw}
            except Exception as e:  # 한 건 실패는 기록하고 계속
                results[i] = {"pred": "", "usage": {}, "ms": None, "error": f"{type(e).__name__}: {e}"[:300], "raw": ""}

    await asyncio.gather(*(work(i, it) for i, it in enumerate(items)))
    return results


# 저장 ------------------------------------------------------------------------
def write_csv(path: Path, header, rows, mode="w", write_header=True):
    enc = "utf-8-sig" if write_header else "utf-8"  # append 시에는 BOM을 다시 쓰지 않는다
    with open(path, mode, encoding=enc, newline="") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(header)
        w.writerows(rows)


def append_experiment(out_dir: Path, row: dict):
    return evalkit.append_experiment(out_dir, "experiments.csv", EXPERIMENT_COLUMNS, row)


def fmt(x):
    return f"{x:.4f}" if isinstance(x, float) else str(x)


def main():
    ap = argparse.ArgumentParser(description="분류 태스크 평가")
    ap.add_argument("--note", default=None, help="이번 변경사항 설명 (실험 기록용)")
    ap.add_argument("--dataset", default=str(ROOT / "eval" / "cls_eval.jsonl"))
    ap.add_argument("--limit", type=int, default=None, help="앞에서 N개만")
    ap.add_argument("--difficulty", choices=["easy", "medium", "hard"], default=None)
    ap.add_argument("--concurrency", type=int, default=5)
    ap.add_argument("--target", choices=["service", "v1", "v2", "v3"], default="service",
                    help="service=itdesk 서비스 분류 단계(기본), v1=llm_cls.py, v2=llm_cls_v2.py, v3=llm_cls_v3.py")
    ap.add_argument("--mock", action="store_true", help="API 호출 없이 가짜 예측 사용")
    ap.add_argument("--out-dir", default=str(ROOT / "eval" / "results"))
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    note = args.note
    if note is None:
        if sys.stdin.isatty():
            note = input("이번 실험의 변경사항(note)을 입력하세요: ").strip()
        else:
            note = ""
            print("[경고] --note 가 없고 비대화형 실행이라 note 를 빈 문자열로 기록합니다. "
                  "변경사항을 알 수 있도록 --note 를 지정하세요.")
    if not note:
        print("[경고] note 가 비어 있습니다. 나중에 이 실험이 무엇을 바꿨는지 알 수 없습니다.")

    from itdesk import agent  # noqa: E402  (sys.path 설정 이후 import)

    dataset_path = Path(args.dataset)
    items = load_dataset(dataset_path)
    ds_label = dataset_path.name
    filters = []
    if args.difficulty:
        items = [it for it in items if it.get("difficulty") == args.difficulty]
        filters.append(f"difficulty={args.difficulty}")
    if args.limit is not None:
        items = items[: args.limit]
        filters.append(f"limit={args.limit}")
    if args.target != "service":
        filters.append(f"target={args.target}")
    if filters:
        ds_label += "[" + ",".join(filters) + "]"
    mod = load_target_module(args.target)
    if not items:
        sys.exit("평가할 항목이 없습니다.")

    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_root = Path(args.out_dir)
    run_dir = out_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"run_id={run_id}  항목={len(items)}  mock={args.mock}  model={agent.MODEL}")
    if mod is not None and not args.mock:
        install_usage_capture(mod)
    t_start = time.perf_counter()
    results = asyncio.run(run_all(agent, items, args.concurrency, args.mock, args.target, mod))
    wall = time.perf_counter() - t_start

    ok = [(it, r) for it, r in zip(items, results) if not r["error"]]
    golds = [it["label"] for it, _ in ok]
    preds = [r["pred"] for _, r in ok]
    diffs = [it.get("difficulty") for it, _ in ok]
    m = compute_metrics(golds, preds, diffs)
    n_err = len(items) - len(ok)

    n_correct = sum(g == p for g, p in zip(golds, preds))
    perf = evalkit.perf_stats([r for _, r in ok], n_correct=n_correct, wall_seconds=wall, has_usage=not args.mock)
    avg_lat = perf["avg_latency_ms"] if perf["avg_latency_ms"] != "" else 0.0
    tok = lambda k: perf[f"{k}_tokens"]

    # 파일 저장
    cm_rows = [[LABEL_ORDER[i]] + m["confusion_matrix"][i] for i in range(len(LABEL_ORDER))]
    write_csv(run_dir / "confusion_matrix.csv", ["정답\\예측"] + LABEL_ORDER, cm_rows)
    pred_rows = []
    for it, r in zip(items, results):
        correct = "" if r["error"] else str(r["pred"] == it["label"]).lower()
        pred_rows.append([it["id"], it.get("difficulty", ""), it["question"], it["label"], r["pred"], correct,
                          "|".join(it.get("tags") or []), r["error"], (r.get("raw") or "").replace("\n", "\\n")[:600]])
    write_csv(run_dir / "predictions.csv",
              ["id", "difficulty", "question", "label", "pred", "correct", "tags", "error", "raw"], pred_rows)

    ph = prompt_hash(args.target, mod)
    summary = {
        "run_id": run_id, "note": note, "model": agent.MODEL, "dataset": ds_label, "mock": args.mock,
        "prompt_hash": ph, "n_total": len(items), "n_evaluated": len(ok), "n_errors": n_err,
        "accuracy": m["accuracy"], "macro_f1": m["macro_f1"], "weighted_f1": m["weighted_f1"],
        "hard_accuracy": m["hard_accuracy"], "n_hard": m["n_hard"],
        "avg_latency_ms": avg_lat, "cache_read_tokens": tok("cache_read"),
        "input_tokens": tok("input"), "output_tokens": tok("output"), "perf": perf,
        "per_label": m["per_label"], "labels": LABEL_ORDER, "confusion_matrix": m["confusion_matrix"],
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    row = {
        "run_id": run_id, "date": datetime.now().astimezone().isoformat(timespec="seconds"), "note": note,
        "model": agent.MODEL, "dataset": ds_label, "n_total": len(items), "n_evaluated": len(ok),
        "n_errors": n_err, "accuracy": round(m["accuracy"], 4), "macro_f1": round(m["macro_f1"], 4),
        "weighted_f1": round(m["weighted_f1"], 4), "hard_accuracy": round(m["hard_accuracy"], 4),
        **{f"f1_{l}": round(m["per_label"][l]["f1"], 4) for l in LABEL_ORDER},
        "prompt_hash": ph, "avg_latency_ms": avg_lat, "cache_read_tokens": tok("cache_read"),
        "input_tokens": tok("input"), "output_tokens": tok("output"), "mock": str(args.mock).lower(),
        "p50_latency_ms": perf["p50_latency_ms"], "p95_latency_ms": perf["p95_latency_ms"], "wall_seconds": perf["wall_seconds"],
        "cache_creation_tokens": tok("cache_creation"), "cost_usd": perf["cost_usd"],
        "cost_per_1k_usd": perf["cost_per_1k_usd"], "cost_per_correct_usd": perf["cost_per_correct_usd"],
    }
    exp_path = append_experiment(out_root, row)

    # 터미널 요약
    print(f"\n=== 분류 평가 결과 ({run_id}{' / MOCK' if args.mock else ''}) ===")
    print(f"note: {note or '(없음)'}")
    print(f"dataset: {ds_label}   prompt_hash: {ph}")
    print(f"평가 {len(ok)}/{len(items)}건 (오류로 제외 {n_err}건)")
    print(f"accuracy={m['accuracy']:.4f}  macro_F1={m['macro_f1']:.4f}  weighted_F1={m['weighted_f1']:.4f}  "
          f"hard_accuracy={m['hard_accuracy']:.4f} (hard {m['n_hard']}건)")
    print("\n라벨별:")
    print(f"{'label':<8}{'precision':>10}{'recall':>10}{'f1':>10}{'support':>9}")
    for l in LABEL_ORDER:
        v = m["per_label"][l]
        print(f"{l:<6}  {v['precision']:>10.4f}{v['recall']:>10.4f}{v['f1']:>10.4f}{v['support']:>9}")
    print("\n컨퓨전 매트릭스 (행=정답, 열=예측):")
    print(format_confusion(m["confusion_matrix"]))
    wrong = [it["id"] for it, r in ok if r["pred"] != it["label"]]
    print(f"\n틀린 항목({len(wrong)}): {', '.join(wrong) if wrong else '없음'}")
    if n_err:
        print(f"오류 항목({n_err}): {', '.join(it['id'] for it, r in zip(items, results) if r['error'])}")
    print(f"\n속도: 평균 {perf['avg_latency_ms']}ms / p50 {perf['p50_latency_ms']}ms / p95 {perf['p95_latency_ms']}ms (동시 {args.concurrency}), 전체 {perf['wall_seconds']}초")
    if perf["cost_usd"] != "":
        print(f"비용: ${perf['cost_usd']} (1,000건 환산 ${perf['cost_per_1k_usd']}, 정답 1건당 ${perf['cost_per_correct_usd']})")
    print(f"\n저장: {run_dir}\n누적: {exp_path}")


if __name__ == "__main__":
    main()
