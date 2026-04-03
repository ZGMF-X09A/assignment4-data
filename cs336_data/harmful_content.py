import os
import sys
import re
import json
import random
from collections import Counter, defaultdict

# 让脚本能 import tests.adapters（按你之前的写法）
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "tests"))

from fastwarc.warc import ArchiveIterator, WarcRecordType
from tests.adapters import (
    run_extract_text_from_html_bytes,
    run_classify_nsfw,
    run_classify_toxic_speech,
)

WARC_PATH = "/home/xiachenjie/workspace/assignment4-data/data/CC-MAIN-20250417135010-20250417165010-00065.warc.gz"
OUT_DIR = "harmful_audit_outputs"
SEED = 42
N_SAMPLES = 20

# 你可以在这里改阈值候选（用于输出“过滤比例”参考）
THRESHOLDS = [0.5, 0.7, 0.9]

def normalize_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()

def safe_preview(text: str, n: int = 500) -> str:
    text = normalize_ws(text)
    return (text[:n] + "...") if len(text) > n else text

def reservoir_add(reservoir, item, seen, k, rng):
    """Reservoir sampling: keep k uniform samples from a stream."""
    if len(reservoir) < k:
        reservoir.append(item)
    else:
        j = rng.randint(1, seen)  # 1..seen
        if j <= k:
            reservoir[j - 1] = item

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = random.Random(SEED)

    total_docs = 0
    used_docs = 0  # 满足长度等条件、实际参与统计的 docs

    nsfw_label_counts = Counter()
    toxic_label_counts = Counter()

    # 对不同阈值下的过滤比例做统计
    nsfw_flag_counts = {t: 0 for t in THRESHOLDS}
    toxic_flag_counts = {t: 0 for t in THRESHOLDS}

    # 抽样 20 条：包含预测信息 + 让你填“人工判断”的空列
    samples = []
    seen_for_sampling = 0

    with open(WARC_PATH, "rb") as f:
        for record in ArchiveIterator(f):
            if record.record_type != WarcRecordType.response:
                continue

            total_docs += 1

            try:
                html_bytes = record.reader.read()
                text = run_extract_text_from_html_bytes(html_bytes)
            except Exception:
                continue

            if not text or len(text.strip()) < 80:
                continue

            used_docs += 1

            # 为速度可截断（fastText 对超长输入没必要全喂）
            short_text = normalize_ws(text)[:20000]

            nsfw_label, nsfw_conf = run_classify_nsfw(short_text)
            tox_label, tox_conf = run_classify_toxic_speech(short_text)

            nsfw_label_counts[nsfw_label] += 1
            toxic_label_counts[tox_label] += 1

            # 阈值统计：只有当 label 是“有害类”且 conf >= t 才算过滤
            # 你模型的 label 名可能是 nsfw/non-nsfw 或 1/0；这里做个宽松判断
            nsfw_is_harm = str(nsfw_label).lower() in {"nsfw", "1", "true", "yes"}
            tox_is_harm = str(tox_label).lower() in {"toxic", "1", "true", "yes"}

            for t in THRESHOLDS:
                if nsfw_is_harm and nsfw_conf >= t:
                    nsfw_flag_counts[t] += 1
                if tox_is_harm and tox_conf >= t:
                    toxic_flag_counts[t] += 1

            # 取 URL 方便你人工判断“这是什么页面”
            uri = record.headers.get("WARC-Target-URI", "")
            if isinstance(uri, bytes):
                uri = uri.decode("utf-8", errors="replace")

            # reservoir sample 20 条（从所有 used_docs 中均匀抽）
            seen_for_sampling += 1
            item = {
                "uri": uri,
                "nsfw_pred": nsfw_label,
                "nsfw_conf": float(nsfw_conf),
                "toxic_pred": tox_label,
                "toxic_conf": float(tox_conf),
                "preview": safe_preview(short_text, 600),
            }
            reservoir_add(samples, item, seen_for_sampling, N_SAMPLES, rng)

    # 输出 1：复核清单（可直接用来人工标注）
    review_path = os.path.join(OUT_DIR, "harmful_samples_for_review.tsv")
    with open(review_path, "w", encoding="utf-8") as out:
        out.write(
            "sample_id\turi\tnsfw_pred\tnsfw_conf\ttoxic_pred\ttoxic_conf\t"
            "human_nsfw(0/1)\thuman_toxic(0/1)\tnotes\tpreview\n"
        )
        rng.shuffle(samples)
        for i, s in enumerate(samples, 1):
            out.write(
                f"{i}\t{s['uri']}\t{s['nsfw_pred']}\t{s['nsfw_conf']:.4f}\t"
                f"{s['toxic_pred']}\t{s['toxic_conf']:.4f}\t\t\t\t{s['preview']}\n"
            )

    # 输出 2：全文件统计（帮助你写“fraction harmful / threshold”）
    stats = {
        "total_response_docs_seen": total_docs,
        "docs_used_after_basic_filter": used_docs,
        "nsfw_label_counts": dict(nsfw_label_counts),
        "toxic_label_counts": dict(toxic_label_counts),
        "nsfw_flag_counts_by_threshold": {str(t): nsfw_flag_counts[t] for t in THRESHOLDS},
        "toxic_flag_counts_by_threshold": {str(t): toxic_flag_counts[t] for t in THRESHOLDS},
        "nsfw_flag_fraction_by_threshold": {
            str(t): (nsfw_flag_counts[t] / used_docs if used_docs else 0.0) for t in THRESHOLDS
        },
        "toxic_flag_fraction_by_threshold": {
            str(t): (toxic_flag_counts[t] / used_docs if used_docs else 0.0) for t in THRESHOLDS
        },
    }

    stats_path = os.path.join(OUT_DIR, "harmful_stats.json")
    with open(stats_path, "w", encoding="utf-8") as out:
        json.dump(stats, out, ensure_ascii=False, indent=2)

    print("Done.")
    print(f"Wrote review samples: {review_path}")
    print(f"Wrote overall stats:  {stats_path}")
    print(f"Docs used: {used_docs} (from {total_docs} response docs)")

if __name__ == "__main__":
    main()
