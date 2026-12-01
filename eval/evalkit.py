"""평가 스크립트 공통 도구: 비용, 지연 통계, CSV 누적 기록, 순서형 지표.

run_cls_eval.py / run_extract_eval.py / run_score_eval.py가 함께 쓴다.
"""
import csv
import json
import shutil
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
PRICING = json.loads((EVAL_DIR / "pricing.json").read_text(encoding="utf-8"))


# 비용 / 지연 ------------------------------------------------------------------
def cost_usd(usage: dict) -> float:
    """usage = {input, output, cache_read, cache_creation} (토큰). pricing.json 단가로 계산."""
    p = PRICING
    return (usage.get("input", 0) * p["input"] + usage.get("output", 0) * p["output"]
            + usage.get("cache_creation", 0) * p["cache_write_5m"] + usage.get("cache_read", 0) * p["cache_read"]) / 1_000_000


def percentile(values, q):
    """q: 0~100. 선형 보간. 값이 없으면 None."""
    v = sorted(values)
    if not v:
        return None
    k = (len(v) - 1) * q / 100
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def perf_stats(results, n_correct=None, wall_seconds=None, has_usage=True):
    """results: [{ms, usage, error}...]. 지연(평균/p50/p95), 토큰 합계, 비용(총/1k건/정답당)을 돌려준다.
    has_usage=False면 토큰·비용은 빈 칸(측정 불가)으로 둔다."""
    ok = [r for r in results if not r.get("error")]
    lat = [r["ms"] for r in ok if r.get("ms") is not None]
    out = {
        "avg_latency_ms": round(sum(lat) / len(lat), 1) if lat else "",
        "p50_latency_ms": round(percentile(lat, 50), 1) if lat else "",
        "p95_latency_ms": round(percentile(lat, 95), 1) if lat else "",
        "wall_seconds": round(wall_seconds, 1) if wall_seconds is not None else "",
    }
    keys = ("input", "cache_creation", "cache_read", "output")
    if has_usage and any(r.get("usage") for r in ok):
        tot = {k: sum(r["usage"].get(k, 0) for r in ok) for k in keys}
        total_cost = cost_usd(tot)
        out.update({f"{k}_tokens": tot[k] for k in keys})
        out["cost_usd"] = round(total_cost, 6)
        out["cost_per_1k_usd"] = round(total_cost / len(ok) * 1000, 4) if ok else ""
        out["cost_per_correct_usd"] = round(total_cost / n_correct, 6) if n_correct else ""
    else:
        out.update({f"{k}_tokens": "" for k in keys})
        out.update({"cost_usd": "", "cost_per_1k_usd": "", "cost_per_correct_usd": ""})
    return out


# CSV ----------------------------------------------------------------------------
def write_csv(path: Path, header, rows, mode="w", write_header=True):
    enc = "utf-8-sig" if write_header else "utf-8"  # append 시에는 BOM을 다시 쓰지 않는다
    with open(path, mode, encoding=enc, newline="") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(header)
        w.writerows(rows)


def migrate_csv(path: Path, columns):
    """기존 누적 CSV의 컬럼이 columns와 다르면 백업한 뒤 새 컬럼 구조로 다시 쓴다.
    새로 생긴 컬럼은 과거 행에서 빈 칸이다. 과거 행의 값은 그대로 보존한다."""
    if not path.exists() or path.stat().st_size == 0:
        return False
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
        header = rows and list(rows[0].keys()) or []
    if not header:
        with open(path, encoding="utf-8-sig", newline="") as f:
            header = next(csv.reader(f), [])
    if header == list(columns):
        return False
    backup = path.with_name(path.stem + ".bak" + path.suffix)
    shutil.copyfile(path, backup)
    write_csv(path, columns, [[r.get(c, "") for c in columns] for r in rows])
    return True


def append_experiment(out_dir: Path, filename: str, columns, row: dict):
    """누적 CSV에 한 줄 추가. 엑셀 등이 파일을 잡고 있으면 .pending.csv에 임시 저장한다."""
    path = out_dir / filename
    migrate_csv(path, columns)
    values = [row.get(c, "") for c in columns]
    try:
        write_csv(path, columns, [values], mode="a", write_header=not path.exists() or path.stat().st_size == 0)
        return path
    except PermissionError:
        pending = out_dir / (Path(filename).stem + ".pending.csv")
        print(f"\n[경고] {path} 에 쓸 수 없습니다 (엑셀 등에서 열려 있는 것 같습니다). 파일을 닫고 나서 "
              f"{pending.name} 의 내용을 옮겨 붙이세요.\n       이번 결과는 {pending} 에 임시 저장합니다.")
        write_csv(pending, columns, [values], mode="a", write_header=not pending.exists() or pending.stat().st_size == 0)
        return pending


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# 순서형 지표 ---------------------------------------------------------------------
def quadratic_weighted_kappa(golds, preds, labels):
    """순서가 있는 라벨(예: 0/1/2 점수)의 일치도. 1.0이 완전 일치, 0이 우연 수준, 음수는 우연보다 나쁨."""
    n = len(labels)
    idx = {l: i for i, l in enumerate(labels)}
    obs = [[0] * n for _ in range(n)]
    for g, p in zip(golds, preds):
        obs[idx[g]][idx[p]] += 1
    total = sum(map(sum, obs))
    if total == 0:
        return 0.0
    row = [sum(obs[i]) for i in range(n)]
    col = [sum(obs[r][j] for r in range(n)) for j in range(n)]
    num = den = 0.0
    for i in range(n):
        for j in range(n):
            w = (i - j) ** 2 / (n - 1) ** 2
            num += w * obs[i][j]
            den += w * row[i] * col[j] / total
    return 1.0 - num / den if den else 0.0
