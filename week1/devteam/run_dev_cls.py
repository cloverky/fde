"""개발팀 버그 제보 분류 평가.

사용: .\\venv\\Scripts\\python.exe devteam\\run_dev_cls.py --version v0
흐름: 정답표 읽기 -> 제보 한 건씩 호출(Claude Code 헤드리스 claude -p, system=프롬프트, 입력=제보) -> 파싱 -> 채점 -> CSV 기록
"""
import argparse
import asyncio
import hashlib
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(HERE))

import shutil  # noqa: E402
import tempfile  # noqa: E402

import evalkit  # noqa: E402  (비용/지연 계산, CSV 누적)
from cls_prompts import LABELS, VERSIONS  # noqa: E402

MODEL = "claude-haiku-5-5"  # CLAUDE.md 규칙: Haiku 5.5만 사용
# 호출 방식: API 키 대신 Claude Code 헤드리스 모드(claude -p)를 쓴다.
CLAUDE_BIN = shutil.which("claude") or "claude"
# 프로젝트 CLAUDE.md·메모리가 분류 입력에 섞이지 않도록 빈 폴더에서 실행한다.
HEADLESS_CWD = Path(tempfile.gettempdir()) / "cls_headless"
HEADLESS_CWD.mkdir(exist_ok=True)
PARSE_FAIL = "파싱실패"  # 라벨 4개 중 하나로 정확히 읽히지 않은 응답. 오답으로 센다.
COLUMNS = ["run_id", "date", "version", "note", "model", "dataset", "n", "accuracy", "macro_f1",
           "hard_accuracy", "parse_fail", "f1_버그", "f1_문의", "f1_개선 요청", "f1_판단 불가",
           "avg_latency_ms", "p50_latency_ms", "p95_latency_ms", "input_tokens", "output_tokens",
           "cost_usd", "cost_per_1k_usd", "prompt_hash"]


def parse_label(text):
    """응답이 라벨 4개 중 하나와 정확히 같을 때만 인정한다. (v1 때 파서가 점수를 왜곡했던 교훈)"""
    t = text.strip().strip("'\"`.。 ")
    return t if t in LABELS else PARSE_FAIL


async def classify(system, question):
    """claude -p (헤드리스)로 한 건 분류. system=프롬프트, stdin=제보 내용.
    지연(ms)은 프로세스 시작 시간을 뺀 API 호출 시간(duration_api_ms)이다."""
    env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}
    proc = await asyncio.create_subprocess_exec(
        CLAUDE_BIN, "-p", "--model", MODEL, "--output-format", "json",
        "--tools", "", "--no-session-persistence", "--setting-sources", "",
        "--strict-mcp-config", "--disable-slash-commands", "--no-chrome",
        "--system-prompt", system,
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        cwd=str(HEADLESS_CWD), env=env,
    )
    out, err = await proc.communicate(question.encode("utf-8"))
    if proc.returncode != 0:
        raise RuntimeError(f"claude -p 종료코드 {proc.returncode}: {(err or out).decode('utf-8', 'replace')[:200]}")
    d = json.loads(out.decode("utf-8"))
    if d.get("is_error"):
        raise RuntimeError(f"헤드리스 오류: {str(d.get('result'))[:200]}")
    u = d["usage"]
    usage = {"input": u.get("input_tokens", 0), "output": u.get("output_tokens", 0),
             "cache_read": u.get("cache_read_input_tokens", 0) or 0,
             "cache_creation": u.get("cache_creation_input_tokens", 0) or 0}
    return d["result"], usage, float(d["duration_api_ms"])


def metrics(golds, preds, diffs):
    cols = LABELS + [PARSE_FAIL]
    cm = [[0] * len(cols) for _ in LABELS]
    for g, p in zip(golds, preds):
        cm[LABELS.index(g)][cols.index(p)] += 1
    per = {}
    for i, l in enumerate(LABELS):
        tp = cm[i][i]
        sup = sum(cm[i])
        pn = sum(cm[r][i] for r in range(len(LABELS)))
        pr, rc = (tp / pn if pn else 0), (tp / sup if sup else 0)
        per[l] = {"precision": pr, "recall": rc, "f1": 2 * pr * rc / (pr + rc) if pr + rc else 0, "support": sup}
    hard = [(g, p) for g, p, d in zip(golds, preds, diffs) if d == "hard"]
    return {
        "accuracy": sum(g == p for g, p in zip(golds, preds)) / len(golds),
        "macro_f1": sum(v["f1"] for v in per.values()) / len(LABELS),
        "hard_accuracy": sum(g == p for g, p in hard) / len(hard) if hard else 0,
        "per_label": per, "cm": cm, "cols": cols,
    }


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True)
    ap.add_argument("--dataset", default=str(HERE / "cls_eval.jsonl"))
    ap.add_argument("--note", default=None, help="비우면 cls_prompts.py의 note 사용")
    ap.add_argument("--concurrency", type=int, default=5)
    ap.add_argument("--split", choices=["all", "dev", "holdout"], default="all",
                    help="데이터셋의 split 필드로 거름 (holdout은 최종 확인 때만)")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    ver = VERSIONS[args.version]
    note = args.note or ver["note"]
    items = [json.loads(l) for l in open(args.dataset, encoding="utf-8") if l.strip()]
    if args.split != "all":
        items = [it for it in items if it.get("split") == args.split]
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    sem = asyncio.Semaphore(args.concurrency)
    res = [None] * len(items)

    async def work(i, it):
        async with sem:
            try:
                text, usage, ms = await classify(ver["system"], it["question"])
                res[i] = {"raw": text, "pred": parse_label(text), "usage": usage, "ms": ms, "error": ""}
            except Exception as e:
                res[i] = {"raw": "", "pred": PARSE_FAIL, "usage": {}, "ms": None, "error": str(e)[:200]}

    print(f"run_id={run_id} version={args.version} 항목={len(items)} model={MODEL}")
    t0 = time.perf_counter()
    await asyncio.gather(*(work(i, it) for i, it in enumerate(items)))
    wall = time.perf_counter() - t0

    n_err = sum(1 for r in res if r["error"])
    if n_err:
        first = next(r["error"] for r in res if r["error"])
        print(f"API 호출 {n_err}/{len(items)}건 실패: {first}")
        if n_err == len(items):
            print("전부 실패해서 기록하지 않고 종료합니다 (API 키/네트워크 확인).")
            return

    golds = [it["label"] for it in items]
    preds = [r["pred"] for r in res]
    m = metrics(golds, preds, [it["difficulty"] for it in items])
    perf = evalkit.perf_stats(res, n_correct=sum(g == p for g, p in zip(golds, preds)), wall_seconds=wall)
    n_fail = sum(p == PARSE_FAIL for p in preds)

    out_dir = HERE / "results"
    run_dir = out_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    evalkit.write_csv(run_dir / "predictions.csv",
                      ["id", "difficulty", "rule", "question", "label", "pred", "correct", "raw"],
                      [[it["id"], it["difficulty"], it["rule"], it["question"], it["label"], r["pred"],
                        str(r["pred"] == it["label"]).lower(), r["raw"].replace("\n", "\\n")[:300]]
                       for it, r in zip(items, res)])
    evalkit.write_csv(run_dir / "confusion_matrix.csv", ["정답\\예측"] + m["cols"],
                      [[l] + m["cm"][i] for i, l in enumerate(LABELS)])
    prompt_hash = hashlib.sha256(ver["system"].encode("utf-8")).hexdigest()[:12]
    row = {"run_id": run_id, "date": datetime.now().astimezone().isoformat(timespec="seconds"),
           "version": args.version, "note": note, "model": MODEL, "dataset": Path(args.dataset).name + ("" if args.split == "all" else f":{args.split}"),
           "n": len(items), "accuracy": round(m["accuracy"], 4), "macro_f1": round(m["macro_f1"], 4),
           "hard_accuracy": round(m["hard_accuracy"], 4), "parse_fail": n_fail,
           **{f"f1_{l}": round(m["per_label"][l]["f1"], 4) for l in LABELS},
           "avg_latency_ms": perf["avg_latency_ms"], "p50_latency_ms": perf["p50_latency_ms"],
           "p95_latency_ms": perf["p95_latency_ms"], "input_tokens": perf["input_tokens"],
           "output_tokens": perf["output_tokens"], "cost_usd": perf["cost_usd"],
           "cost_per_1k_usd": perf["cost_per_1k_usd"], "prompt_hash": prompt_hash}
    evalkit.append_experiment(out_dir, "experiments.csv", COLUMNS, row)

    print(f"\n=== {args.version}: {note} ===")
    print(f"accuracy={m['accuracy']:.3f}  macro_F1={m['macro_f1']:.3f}  hard_accuracy={m['hard_accuracy']:.3f}  파싱실패={n_fail}")
    for l in LABELS:
        v = m["per_label"][l]
        print(f"  {l:<6} P={v['precision']:.2f} R={v['recall']:.2f} F1={v['f1']:.2f} (n={v['support']})")
    print("\n혼동행렬 (행=정답, 열=예측):")
    print("".join(f"{c:>10}" for c in ["정답\\예측"] + m["cols"]))
    for i, l in enumerate(LABELS):
        print("".join(f"{c:>10}" for c in [l] + m["cm"][i]))
    wrong = [f"{it['id'][-3:]}({it['label']}→{r['pred']})" for it, r in zip(items, res) if r["pred"] != it["label"]]
    print(f"\n틀린 항목 {len(wrong)}: {', '.join(wrong)}")
    print(f"\n속도 평균 {perf['avg_latency_ms']}ms / p95 {perf['p95_latency_ms']}ms, 비용 ${perf['cost_usd']}")
    print(f"저장: {run_dir}")


asyncio.run(main())
