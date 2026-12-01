"""점수 평가(scoring) 단계 평가 스크립트 (서비스 itdesk.agent의 점수 단계를 그대로 사용).

격리 평가: 앞 단계 결과(분류, 추출)를 정답으로 넣고 점수 단계만 측정한다.

    .\\venv\\Scripts\\python.exe eval\\run_score_eval.py --note "변경사항 설명"
    .\\venv\\Scripts\\python.exe eval\\run_score_eval.py --mock --note "mock 검증"

지표
- accuracy / macro F1 : 최종 점수(0/1/2) 기준
- MAE / QWK / bias    : 점수가 순서형이라 "얼마나 틀렸는지"와 "관대/엄격 경향"(예측-정답 평균)을 함께 본다
- metric_agreement    : M1~M7 각 메트릭이 정답과 정확히 같은 비율의 평균
- sum_consistency     : 모델이 쓴 total이 M1~M7의 합과 같은가 (정답 없이 검증 가능)
- rule_consistency    : 모델이 쓴 final이 자신의 M 점수에 환산·상한 규칙을 적용한 값과 같은가 (정답 없이 검증 가능)
"""
import argparse
import asyncio
import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in (str(ROOT), str(ROOT / "eval")):
    if p not in sys.path:
        sys.path.insert(0, p)

import evalkit  # noqa: E402
from build_stage_datasets import final_from  # noqa: E402

LABELS = [0, 1, 2]
METRICS = [f"M{i}" for i in range(1, 8)]
EVAL_USER = {"name": "평가용", "team": "평가팀"}
COLUMNS = [
    "run_id", "date", "note", "model", "dataset", "mode", "n_total", "n_evaluated", "n_errors", "parse_fail_rate",
    "accuracy", "macro_f1", "f1_0", "f1_1", "f1_2", "mae", "qwk", "bias", "total_mae", "metric_agreement",
    "sum_consistency", "rule_consistency", "prompt_hash",
    "avg_latency_ms", "p50_latency_ms", "p95_latency_ms", "wall_seconds",
    "input_tokens", "cache_creation_tokens", "cache_read_tokens", "output_tokens",
    "cost_usd", "cost_per_1k_usd", "cost_per_correct_usd", "mock",
]


def _div(a, b):
    return a / b if b else 0.0


def to_session(context):
    ctx = context or {}
    return {"slots": dict(ctx.get("slots") or {}),
            "turns": [{"user": t["user"], "assistant": t["assistant"]} for t in (ctx.get("recent") or [])], "facts": {}}


def valid_m(v):
    return isinstance(v, int) and not isinstance(v, bool) and v in (0, 1, 2)


def compute_metrics(golds, preds):
    """golds: 정답 final 리스트, preds: 예측 final 리스트(파싱 실패는 None)."""
    n = len(golds)
    cm = [[0] * (len(LABELS) + 1) for _ in LABELS]  # 마지막 열 = 파싱 실패
    for g, p in zip(golds, preds):
        cm[LABELS.index(g)][len(LABELS) if p is None else LABELS.index(p)] += 1
    per = {}
    for i, l in enumerate(LABELS):
        tp, support = cm[i][i], sum(cm[i])
        pred_n = sum(cm[r][i] for r in range(len(LABELS)))
        pr, rc = _div(tp, pred_n), _div(tp, support)
        per[l] = {"precision": pr, "recall": rc, "f1": _div(2 * pr * rc, pr + rc), "support": support}
    parsed = [(g, p) for g, p in zip(golds, preds) if p is not None]
    return {
        "accuracy": _div(sum(g == p for g, p in zip(golds, preds)), n),  # 파싱 실패는 오답
        "macro_f1": _div(sum(v["f1"] for v in per.values()), len(LABELS)),
        "per_label": per, "confusion_matrix": cm,
        "mae": _div(sum(abs(g - p) for g, p in parsed), len(parsed)),
        "bias": _div(sum(p - g for g, p in parsed), len(parsed)),
        "qwk": evalkit.quadratic_weighted_kappa([g for g, _ in parsed], [p for _, p in parsed], LABELS) if parsed else 0.0,
    }


def mock_predict(i, item):
    """정답을 맞히되 4번째마다 M2를 1 낮추고(환산 반영), 9번째마다 final만 한 단계 올려 규칙 위반을 만든다."""
    g = dict(item["gold"])
    m = {k: g[k] for k in METRICS}
    if (i + 1) % 4 == 0 and m["M2"] > 0:
        m["M2"] -= 1
    total, final = final_from(m)
    if (i + 1) % 9 == 0:
        final = min(2, final + 1)
    return {**m, "total": total, "final": final, "missing": [], "parsed": True}


async def run_all(agent, items, concurrency, mock):
    sem = asyncio.Semaphore(max(1, concurrency))
    results = [None] * len(items)

    async def work(i, item):
        if mock:
            results[i] = {"pred": mock_predict(i, item), "usage": {}, "ms": None, "error": "", "raw": ""}
            return
        async with sem:
            try:
                ctx = agent.build_context(EVAL_USER, to_session(item.get("context")), item["question"])
                prev = f"[앞 단계 결과]\n분류: {item['category']}\n추출: {json.dumps(item['extracted'], ensure_ascii=False)}"
                text, usage, ms = await agent.run_stage("점수", f"{ctx}\n\n{prev}", agent.STAGE_MAX_TOKENS["점수"])
                results[i] = {"pred": agent.parse_score(text), "usage": usage, "ms": ms, "error": "", "raw": text}
            except Exception as e:
                results[i] = {"pred": None, "usage": {}, "ms": None, "error": f"{type(e).__name__}: {e}"[:300], "raw": ""}

    await asyncio.gather(*(work(i, it) for i, it in enumerate(items)))
    return results


def main():
    ap = argparse.ArgumentParser(description="점수 평가 단계 평가 (격리: 앞 단계 정답 입력)")
    ap.add_argument("--note", default=None, help="이번 변경사항 설명 (실험 기록용)")
    ap.add_argument("--dataset", default=str(ROOT / "eval" / "score_eval.jsonl"))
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
    run_dir = out_root / f"score-{run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"run_id=score-{run_id}  항목={len(items)}  mock={args.mock}  model={agent.MODEL}")

    t0 = time.perf_counter()
    results = asyncio.run(run_all(agent, items, args.concurrency, args.mock))
    wall = time.perf_counter() - t0

    ok = [(it, r) for it, r in zip(items, results) if not r["error"]]
    golds = [it["gold"]["final"] for it, _ in ok]
    pfinal = [r["pred"]["final"] for _, r in ok]
    m = compute_metrics(golds, pfinal)
    n_err = len(items) - len(ok)
    parse_fail = _div(sum(1 for p in pfinal if p is None), len(ok))

    # 메트릭별 일치, 합계 오차, 규칙 일관성 (정답 없이 검증 가능한 항목 포함)
    agree = {k: [] for k in METRICS}
    total_err, sum_ok, rule_ok, checkable = [], 0, 0, 0
    for it, r in ok:
        p, g = r["pred"], it["gold"]
        for k in METRICS:
            if valid_m(p[k]):
                agree[k].append(p[k] == g[k])
        if isinstance(p["total"], int):
            total_err.append(abs(p["total"] - g["total"]))
        if all(valid_m(p[k]) for k in METRICS) and p["final"] is not None and isinstance(p["total"], int):
            checkable += 1
            own_total, own_final = final_from(p)
            sum_ok += p["total"] == own_total
            rule_ok += p["final"] == own_final
    metric_agree = {k: _div(sum(v), len(v)) for k, v in agree.items()}
    metric_agreement = _div(sum(metric_agree.values()), len(METRICS))
    total_mae = _div(sum(total_err), len(total_err))
    sum_cons, rule_cons = _div(sum_ok, checkable), _div(rule_ok, checkable)
    n_correct = sum(g == p for g, p in zip(golds, pfinal))
    perf = evalkit.perf_stats([r for _, r in ok], n_correct=n_correct, wall_seconds=wall, has_usage=not args.mock)
    ph = hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()[:12]

    # 저장
    evalkit.write_csv(run_dir / "confusion_matrix.csv", ["정답\\예측", "0", "1", "2", "파싱실패"],
                      [[f"{l}점"] + m["confusion_matrix"][i] for i, l in enumerate(LABELS)])
    rows = []
    for it, r in zip(items, results):
        g, p = it["gold"], r["pred"] or {}
        rows.append([it["id"], it.get("difficulty", ""), it["question"][:120], g["final"], p.get("final"),
                     "" if r["error"] else str(g["final"] == p.get("final")).lower(), g["total"], p.get("total"),
                     *[g[k] for k in METRICS], *[p.get(k) for k in METRICS], r["error"], (r["raw"] or "").replace("\n", "\\n")[:900]])
    evalkit.write_csv(run_dir / "predictions.csv",
                      ["id", "difficulty", "question", "gold_final", "pred_final", "correct", "gold_total", "pred_total",
                       *[f"gold_{k}" for k in METRICS], *[f"pred_{k}" for k in METRICS], "error", "raw"], rows)
    summary = {"run_id": f"score-{run_id}", "note": note, "model": agent.MODEL, "dataset": label, "mode": "isolated", "mock": args.mock,
               "prompt_hash": ph, "n_total": len(items), "n_evaluated": len(ok), "n_errors": n_err, "parse_fail_rate": parse_fail,
               **m, "total_mae": total_mae, "metric_agreement": metric_agreement, "metric_agree": metric_agree,
               "sum_consistency": sum_cons, "rule_consistency": rule_cons, "perf": perf}
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    row = {"run_id": f"score-{run_id}", "date": datetime.now().astimezone().isoformat(timespec="seconds"), "note": note,
           "model": agent.MODEL, "dataset": label, "mode": "isolated", "n_total": len(items), "n_evaluated": len(ok), "n_errors": n_err,
           "parse_fail_rate": round(parse_fail, 4), "accuracy": round(m["accuracy"], 4), "macro_f1": round(m["macro_f1"], 4),
           **{f"f1_{l}": round(m["per_label"][l]["f1"], 4) for l in LABELS}, "mae": round(m["mae"], 4), "qwk": round(m["qwk"], 4),
           "bias": round(m["bias"], 4), "total_mae": round(total_mae, 3), "metric_agreement": round(metric_agreement, 4),
           "sum_consistency": round(sum_cons, 4), "rule_consistency": round(rule_cons, 4), "prompt_hash": ph, **perf,
           "mock": str(args.mock).lower()}
    exp = evalkit.append_experiment(out_root, "experiments_score.csv", COLUMNS, row)

    # 요약 출력
    print(f"\n=== 점수 평가 결과 (score-{run_id}{' / MOCK' if args.mock else ''}) ===")
    print(f"note: {note or '(없음)'}\ndataset: {label}   prompt_hash: {ph}")
    print(f"평가 {len(ok)}/{len(items)}건 (API 오류 제외 {n_err}건, JSON 파싱 실패 {parse_fail:.1%})")
    print(f"accuracy={m['accuracy']:.4f}  macro_F1={m['macro_f1']:.4f}  MAE={m['mae']:.4f}  QWK={m['qwk']:.4f}  "
          f"bias={m['bias']:+.4f} ({'관대' if m['bias'] > 0.05 else '엄격' if m['bias'] < -0.05 else '중립'})")
    print(f"메트릭 일치율 평균={metric_agreement:.4f}  합계 MAE={total_mae:.3f}  합계 일관성={sum_cons:.4f}  환산 규칙 일관성={rule_cons:.4f}")
    print("메트릭별 일치율: " + "  ".join(f"{k}={metric_agree[k]:.2f}" for k in METRICS))
    print(f"\n{'점수':<6}{'precision':>10}{'recall':>9}{'f1':>8}{'support':>9}")
    for l in LABELS:
        v = m["per_label"][l]
        print(f"{l}점{'':<4}{v['precision']:>10.4f}{v['recall']:>9.4f}{v['f1']:>8.4f}{v['support']:>9}")
    print("\n컨퓨전 매트릭스 (행=정답, 열=예측):")
    print(f"{'정답\\예측':>10}{'0':>6}{'1':>6}{'2':>6}{'파싱실패':>8}")
    for i, l in enumerate(LABELS):
        print(f"{l:>9}점" + "".join(f"{v:>6}" for v in m["confusion_matrix"][i][:3]) + f"{m['confusion_matrix'][i][3]:>8}")
    print(f"\n속도: 평균 {perf['avg_latency_ms']}ms / p50 {perf['p50_latency_ms']}ms / p95 {perf['p95_latency_ms']}ms (동시 {args.concurrency}), 전체 {perf['wall_seconds']}초")
    if perf["cost_usd"] != "":
        print(f"비용: ${perf['cost_usd']} (1,000건 환산 ${perf['cost_per_1k_usd']}, 정답 1건당 ${perf['cost_per_correct_usd']})")
    wrong = [(it["id"], it["gold"]["final"], r["pred"]["final"]) for it, r in ok if r["pred"]["final"] != it["gold"]["final"]]
    print(f"\n틀린 항목({len(wrong)}): " + (", ".join(f"{i}(정답{g}→예측{p})" for i, g, p in wrong) if wrong else "없음"))
    print(f"\n저장: {run_dir}\n누적: {exp}")


if __name__ == "__main__":
    main()
