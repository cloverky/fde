"""정보 추출(extract) 단계 평가 스크립트 (서비스 itdesk.agent의 추출 단계를 그대로 사용).

격리 평가: 앞 단계 결과(분류)를 정답으로 넣고 추출 단계만 측정한다.

    .\\venv\\Scripts\\python.exe eval\\run_extract_eval.py --note "변경사항 설명"
    .\\venv\\Scripts\\python.exe eval\\run_extract_eval.py --mock --note "mock 검증"

필드별 결과(outcome) 정의 (asset_id, os, symptom 각각):
  correct       정답이 값이고 예측이 일치
  correct_null  정답이 null이고 예측도 null
  wrong         정답이 값인데 예측이 다른 값
  hallucinated  정답이 null인데 예측이 값 (환각)
  omitted       정답이 값인데 예측이 null (누락)
"""
import argparse
import asyncio
import hashlib
import json
import re
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in (str(ROOT), str(ROOT / "eval")):
    if p not in sys.path:
        sys.path.insert(0, p)

import evalkit  # noqa: E402

FIELDS = ["asset_id", "os", "symptom"]
OUTCOMES = ["correct", "correct_null", "wrong", "hallucinated", "omitted"]
EVAL_USER = {"name": "평가용", "team": "평가팀"}
COLUMNS = [
    "run_id", "date", "note", "model", "dataset", "mode", "n_total", "n_evaluated", "n_errors", "parse_fail_rate",
    "acc_asset_id", "acc_os", "acc_symptom", "acc_all_fields", "micro_f1", "f1_asset_id", "f1_os", "f1_symptom",
    "hallucination_rate", "omission_rate", "prompt_hash",
    "avg_latency_ms", "p50_latency_ms", "p95_latency_ms", "wall_seconds",
    "input_tokens", "cache_creation_tokens", "cache_read_tokens", "output_tokens",
    "cost_usd", "cost_per_1k_usd", "cost_per_correct_usd", "mock",
]


# 값 비교 규칙 ---------------------------------------------------------------------
_FAMILY = [("windows", ["windows", "윈도우", "윈도"]), ("macos", ["macos", "mac os", "맥os", "맥 os", "맥오에스"]),
           ("ubuntu", ["ubuntu", "우분투"]), ("linux", ["linux", "리눅스"]), ("ios", ["ios", "아이오에스"]),
           ("android", ["android", "안드로이드"])]


def norm_os(s):
    """'Windows 11 23H2' -> ('windows', ['11','23','h','2']). 종류를 알 수 없으면 (None, 토큰)."""
    if not s:
        return None
    t = str(s).lower().strip()
    fam = None
    for name, aliases in _FAMILY:
        for a in sorted(aliases, key=len, reverse=True):
            if a in t:
                fam = name
                t = t.replace(a, " ")
                break
        if fam:
            break
    return fam, re.findall(r"[a-z가-힣]+|\d+", t)


def match_os(gold, pred):
    """종류가 같고, 버전 토큰이 서로 앞부분이 같으면 일치 (11 vs 11 23H2 OK, 종류만 vs 버전 있음 NG)."""
    g, p = norm_os(gold), norm_os(pred)
    if g is None or p is None:
        return g is None and p is None
    if g[0] != p[0]:
        return False
    gv, pv = g[1], p[1]
    if not gv and not pv:
        return True
    if not gv or not pv:
        return False
    n = min(len(gv), len(pv))
    return gv[:n] == pv[:n]


def match_asset(gold, pred):
    if gold is None:
        return pred is None
    if pred is None:
        return False
    golds = gold if isinstance(gold, list) else [gold]
    return str(pred).strip().upper() in {g.upper() for g in golds}


def match_symptom(keys, pred):
    """keys = [[동의어...], [동의어...]]: 각 그룹에서 하나 이상이 예측에 들어 있어야 한다."""
    p = (pred or "").lower()
    return all(any(k.lower() in p for k in group) for group in keys)


def outcome(gold_is_null, pred, matched):
    pred_null = pred in (None, "")
    if gold_is_null:
        return "correct_null" if pred_null else "hallucinated"
    if pred_null:
        return "omitted"
    return "correct" if matched else "wrong"


def judge(item, pred):
    g = item["gold"]
    return {
        "asset_id": outcome(g["asset_id"] is None, pred["asset_id"], match_asset(g["asset_id"], pred["asset_id"])),
        "os": outcome(g["os"] is None, pred["os"], match_os(g["os"], pred["os"])),
        "symptom": outcome(g["symptom_keys"] is None, pred["symptom"],
                           bool(pred["symptom"]) and g["symptom_keys"] is not None and match_symptom(g["symptom_keys"], pred["symptom"])),
    }


# 메트릭 -----------------------------------------------------------------------------
def _div(a, b):
    return a / b if b else 0.0


def compute_metrics(judged):
    """judged: [{field: outcome}, ...]"""
    n = len(judged)
    per, tp_all, fp_all, fn_all = {}, 0, 0, 0
    halluc = omit = gold_null = gold_val = 0
    counts = {}
    for f in FIELDS:
        c = Counter(j[f] for j in judged)
        counts[f] = {o: c.get(o, 0) for o in OUTCOMES}
        tp, fp, fn = c["correct"], c["wrong"] + c["hallucinated"], c["wrong"] + c["omitted"]
        pr, rc = _div(tp, tp + fp), _div(tp, tp + fn)
        per[f] = {"accuracy": _div(c["correct"] + c["correct_null"], n), "precision": pr, "recall": rc,
                  "f1": _div(2 * tp, 2 * tp + fp + fn)}
        tp_all, fp_all, fn_all = tp_all + tp, fp_all + fp, fn_all + fn
        halluc += c["hallucinated"]
        omit += c["omitted"]
        gold_null += c["hallucinated"] + c["correct_null"]
        gold_val += c["correct"] + c["wrong"] + c["omitted"]
    all_ok = sum(all(j[f] in ("correct", "correct_null") for f in FIELDS) for j in judged)
    return {"per_field": per, "outcome_counts": counts, "micro_f1": _div(2 * tp_all, 2 * tp_all + fp_all + fn_all),
            "acc_all_fields": _div(all_ok, n), "n_all_correct": all_ok,
            "hallucination_rate": _div(halluc, gold_null), "omission_rate": _div(omit, gold_val)}


# 데이터 / 예측 ------------------------------------------------------------------------
def to_session(context):
    ctx = context or {}
    return {"slots": dict(ctx.get("slots") or {}),
            "turns": [{"user": t["user"], "assistant": t["assistant"]} for t in (ctx.get("recent") or [])], "facts": {}}


def mock_predict(i, item):
    """정답을 맞히되 5번째마다 자산번호를 틀리게, 7번째마다 OS를 누락, 11번째마다 증상을 환각."""
    g = item["gold"]
    ga = g["asset_id"][0] if isinstance(g["asset_id"], list) else g["asset_id"]
    pred = {"asset_id": ga, "os": g["os"], "symptom": g["symptom_ref"]}
    if (i + 1) % 5 == 0 and ga:
        pred["asset_id"] = "ZZ-0000"
    if (i + 1) % 7 == 0:
        pred["os"] = None
    if (i + 1) % 11 == 0:
        pred["symptom"] = "알 수 없는 증상"
    return pred


async def run_all(agent, items, concurrency, mock):
    sem = asyncio.Semaphore(max(1, concurrency))
    results = [None] * len(items)

    async def work(i, item):
        if mock:
            results[i] = {"pred": mock_predict(i, item), "parsed": True, "usage": {}, "ms": None, "error": "", "raw": ""}
            return
        async with sem:
            try:
                ctx = agent.build_context(EVAL_USER, to_session(item.get("context")), item["question"])
                text, usage, ms = await agent.run_stage("추출", f"{ctx}\n\n[앞 단계 결과]\n분류: {item['category']}", agent.STAGE_MAX_TOKENS["추출"])
                slots, parsed = agent.parse_extract(text)
                results[i] = {"pred": slots, "parsed": parsed, "usage": usage, "ms": ms, "error": "", "raw": text}
            except Exception as e:
                results[i] = {"pred": None, "parsed": False, "usage": {}, "ms": None, "error": f"{type(e).__name__}: {e}"[:300], "raw": ""}

    await asyncio.gather(*(work(i, it) for i, it in enumerate(items)))
    return results


def main():
    ap = argparse.ArgumentParser(description="정보 추출 단계 평가 (격리: 앞 단계 정답 입력)")
    ap.add_argument("--note", default=None, help="이번 변경사항 설명 (실험 기록용)")
    ap.add_argument("--dataset", default=str(ROOT / "eval" / "extract_eval.jsonl"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--difficulty", choices=["easy", "medium", "hard"], default=None)
    ap.add_argument("--concurrency", type=int, default=5)
    ap.add_argument("--mock", action="store_true", help="API 호출 없이 가짜 예측 사용")
    ap.add_argument("--out-dir", default=str(ROOT / "eval" / "results"))
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    note = args.note
    if note is None:
        try:
            note = input("이번 실험의 변경사항(note)을 입력하세요: ").strip() if sys.stdin.isatty() else ""
        except EOFError:
            note = ""
    if not note:
        print("[경고] note 가 비어 있습니다. 나중에 이 실험이 무엇을 바꿨는지 알 수 없습니다. --note 를 지정하세요.")

    from itdesk import agent
    from itdesk.prompts import SYSTEM_PROMPT

    path = Path(args.dataset)
    items = evalkit.load_jsonl(path)
    label, filters = path.name, []
    if args.difficulty:
        items = [it for it in items if it.get("difficulty") == args.difficulty]
        filters.append(f"difficulty={args.difficulty}")
    if args.limit is not None:
        items = items[: args.limit]
        filters.append(f"limit={args.limit}")
    if filters:
        label += "[" + ",".join(filters) + "]"
    if not items:
        sys.exit("평가할 항목이 없습니다.")

    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_root = Path(args.out_dir)
    run_dir = out_root / f"extract-{run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"run_id=extract-{run_id}  항목={len(items)}  mock={args.mock}  model={agent.MODEL}")

    t0 = time.perf_counter()
    results = asyncio.run(run_all(agent, items, args.concurrency, args.mock))
    wall = time.perf_counter() - t0

    ok = [(it, r) for it, r in zip(items, results) if not r["error"]]
    judged = [judge(it, r["pred"]) for it, r in ok]
    m = compute_metrics(judged)
    n_err = len(items) - len(ok)
    parse_fail = _div(sum(1 for _, r in ok if not r["parsed"]), len(ok))
    perf = evalkit.perf_stats([r for _, r in ok], n_correct=m["n_all_correct"], wall_seconds=wall, has_usage=not args.mock)
    ph = hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()[:12]

    # 저장
    evalkit.write_csv(run_dir / "outcome_matrix.csv", ["필드"] + OUTCOMES,
                      [[f] + [m["outcome_counts"][f][o] for o in OUTCOMES] for f in FIELDS])
    rows = []
    for it, r in zip(items, results):
        g = it["gold"]
        j = judge(it, r["pred"]) if r["pred"] is not None else {}
        rows.append([it["id"], it.get("difficulty", ""), it["question"], "|".join(it.get("tags") or []),
                     json.dumps(g["asset_id"], ensure_ascii=False), (r["pred"] or {}).get("asset_id"), j.get("asset_id", ""),
                     g["os"], (r["pred"] or {}).get("os"), j.get("os", ""),
                     g["symptom_ref"], (r["pred"] or {}).get("symptom"), j.get("symptom", ""),
                     r["error"], (r["raw"] or "").replace("\n", "\\n")[:800]])
    evalkit.write_csv(run_dir / "predictions.csv",
                      ["id", "difficulty", "question", "tags", "gold_asset_id", "pred_asset_id", "asset_id_outcome",
                       "gold_os", "pred_os", "os_outcome", "gold_symptom", "pred_symptom", "symptom_outcome", "error", "raw"], rows)
    summary = {"run_id": f"extract-{run_id}", "note": note, "model": agent.MODEL, "dataset": label, "mode": "isolated",
               "mock": args.mock, "prompt_hash": ph, "n_total": len(items), "n_evaluated": len(ok), "n_errors": n_err,
               "parse_fail_rate": parse_fail, **{k: v for k, v in m.items()}, "perf": perf}
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    pf = m["per_field"]
    row = {"run_id": f"extract-{run_id}", "date": datetime.now().astimezone().isoformat(timespec="seconds"), "note": note,
           "model": agent.MODEL, "dataset": label, "mode": "isolated", "n_total": len(items), "n_evaluated": len(ok),
           "n_errors": n_err, "parse_fail_rate": round(parse_fail, 4),
           **{f"acc_{f}": round(pf[f]["accuracy"], 4) for f in FIELDS}, "acc_all_fields": round(m["acc_all_fields"], 4),
           "micro_f1": round(m["micro_f1"], 4), **{f"f1_{f}": round(pf[f]["f1"], 4) for f in FIELDS},
           "hallucination_rate": round(m["hallucination_rate"], 4), "omission_rate": round(m["omission_rate"], 4),
           "prompt_hash": ph, **perf, "mock": str(args.mock).lower()}
    exp = evalkit.append_experiment(out_root, "experiments_extract.csv", COLUMNS, row)

    # 요약 출력
    print(f"\n=== 정보 추출 평가 결과 (extract-{run_id}{' / MOCK' if args.mock else ''}) ===")
    print(f"note: {note or '(없음)'}\ndataset: {label}   prompt_hash: {ph}")
    print(f"평가 {len(ok)}/{len(items)}건 (API 오류 제외 {n_err}건, JSON 파싱 실패 {parse_fail:.1%})")
    print(f"전 필드 정답(item-level)={m['acc_all_fields']:.4f}  micro_F1={m['micro_f1']:.4f}  "
          f"환각률={m['hallucination_rate']:.4f}  누락률={m['omission_rate']:.4f}")
    print(f"\n{'필드':<10}{'accuracy':>10}{'precision':>11}{'recall':>9}{'f1':>8}   " + "  ".join(f"{o:<12}" for o in OUTCOMES))
    for f in FIELDS:
        v = pf[f]
        print(f"{f:<10}{v['accuracy']:>10.4f}{v['precision']:>11.4f}{v['recall']:>9.4f}{v['f1']:>8.4f}   "
              + "  ".join(f"{m['outcome_counts'][f][o]:<12}" for o in OUTCOMES))
    print(f"\n속도: 평균 {perf['avg_latency_ms']}ms / p50 {perf['p50_latency_ms']}ms / p95 {perf['p95_latency_ms']}ms (동시 {args.concurrency}), 전체 {perf['wall_seconds']}초")
    if perf["cost_usd"] != "":
        print(f"비용: ${perf['cost_usd']} (1,000건 환산 ${perf['cost_per_1k_usd']}, 전 필드 정답 1건당 ${perf['cost_per_correct_usd']})")
    bad = [(it["id"], {f: o for f, o in j.items() if o not in ("correct", "correct_null")}) for (it, _), j in zip(ok, judged)
           if any(o not in ("correct", "correct_null") for o in j.values())]
    print(f"\n틀린 항목({len(bad)}):")
    for i, d in bad:
        print(f"  {i}: {d}")
    print(f"\n저장: {run_dir}\n누적: {exp}")


if __name__ == "__main__":
    main()
