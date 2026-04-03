import os
import sys
import re
import random
from collections import Counter

# 让脚本能 import tests.adapters（按你之前的写法）
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "tests"))

from fastwarc.warc import ArchiveIterator, WarcRecordType
from tests.adapters import (
    run_extract_text_from_html_bytes,
    run_mask_emails,
    run_mask_phone_numbers,
    run_mask_ips,
)

WARC_PATH = "/home/xiachenjie/workspace/assignment4-data/data/CC-MAIN-20250417135010-20250417165010-00065.warc.gz"
SEED = 42
N_SAMPLES = 20

def normalize_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()

def reservoir_add(reservoir, item, seen, k, rng):
    """Reservoir sampling: keep k uniform samples from a stream."""
    if len(reservoir) < k:
        reservoir.append(item)
    else:
        j = rng.randint(1, seen)  # 1..seen
        if j <= k:
            reservoir[j - 1] = item

def safe_preview(text: str, n: int = 400) -> str:
    """Only preview masked text; avoid leaking raw PII."""
    text = normalize_ws(text)
    return (text[:n] + "...") if len(text) > n else text

# 一些“潜在漏检”候选规则（只是为了提示你人工看，不代表一定是 PII）
RE_MAYBE_CN_MOBILE = re.compile(r"\b1[3-9]\d{9}\b")  # 11位中国手机号
RE_MAYBE_TW_PHONE  = re.compile(r"\b0\d[-\s]?\d{3,4}[-\s]?\d{4}\b")  # 02-27654066 这类
RE_MAYBE_OBF_EMAIL = re.compile(r"\b[\w.+-]+\s*(?:\(|\[)?at(?:\)|\])?\s*[\w.-]+\s*(?:\(|\[)?dot(?:\)|\])?\s*\w+\b", re.I)
RE_MAYBE_IPV6      = re.compile(r"\b(?:[0-9a-f]{0,4}:){2,7}[0-9a-f]{0,4}\b", re.I)

def main():
    rng = random.Random(SEED)

    total_docs = 0
    docs_with_any_repl = 0
    type_counts = Counter()  # total masked instances across docs

    # 20条“发生替换”的样本（reservoir）
    repl_samples = []
    seen_repl_docs = 0

    # 额外：收集一些“可能漏检”的候选
    fn_candidates = []
    seen_fn = 0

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

            if not text or len(text.strip()) < 50:
                continue

            # 先做 masking（按题意分别统计）
            masked1, c_email = run_mask_emails(text)
            masked2, c_phone = run_mask_phone_numbers(masked1)
            masked3, c_ip    = run_mask_ips(masked2)

            any_repl = (c_email + c_phone + c_ip) > 0
            if any_repl:
                docs_with_any_repl += 1
                type_counts["email"] += c_email
                type_counts["phone"] += c_phone
                type_counts["ip"] += c_ip

                seen_repl_docs += 1
                uri = record.headers.get("WARC-Target-URI", "")
                if isinstance(uri, bytes):
                    uri = uri.decode("utf-8", errors="replace")

                item = {
                    "uri": uri,
                    "counts": (c_email, c_phone, c_ip),
                    "masked_preview": safe_preview(masked3, 500),
                }
                reservoir_add(repl_samples, item, seen_repl_docs, N_SAMPLES, rng)

            # ---- 潜在 false negative 提示 ----
            # 如果没替换到 phone/email/ip，但文本里出现“可疑模式”，就记为候选
            suspicious = []
            if c_phone == 0:
                if RE_MAYBE_CN_MOBILE.search(text) or RE_MAYBE_TW_PHONE.search(text):
                    suspicious.append("maybe_phone_nonUS")
            if c_email == 0 and RE_MAYBE_OBF_EMAIL.search(text):
                suspicious.append("maybe_obfuscated_email")
            if c_ip == 0 and RE_MAYBE_IPV6.search(text):
                suspicious.append("maybe_ipv6")

            if suspicious:
                seen_fn += 1
                uri = record.headers.get("WARC-Target-URI", "")
                if isinstance(uri, bytes):
                    uri = uri.decode("utf-8", errors="replace")

                # 这里也只存“已掩码版本”的预览，避免泄露
                masked_all, _ = run_mask_ips(run_mask_phone_numbers(run_mask_emails(text)[0])[0])
                fn_candidates.append({
                    "uri": uri,
                    "tags": suspicious,
                    "masked_preview": safe_preview(masked_all, 300),
                })

            # 可选：跑太久可加 break
            # if total_docs > 20000: break

    # --- 写输出文件 ---
    with open("pii_replacement_samples.txt", "w", encoding="utf-8") as out:
        out.write(f"Total response docs processed: {total_docs}\n")
        out.write(f"Docs with any replacement: {docs_with_any_repl}\n")
        out.write(f"Total masked instances: {dict(type_counts)}\n")
        out.write("=" * 80 + "\n\n")

        # 打乱一下输出顺序，避免样本看起来“偏前段”
        rng.shuffle(repl_samples)
        for i, s in enumerate(repl_samples, 1):
            c_email, c_phone, c_ip = s["counts"]
            out.write(f"=== Sample {i} ===\n")
            out.write(f"URI: {s['uri']}\n")
            out.write(f"Masked counts: email={c_email}, phone={c_phone}, ip={c_ip}\n")
            out.write("Masked preview:\n")
            out.write(s["masked_preview"] + "\n")
            out.write("-" * 80 + "\n\n")

    with open("potential_false_negatives.txt", "w", encoding="utf-8") as out:
        out.write("NOTE: These are *candidates* for manual inspection; may include false alarms.\n\n")
        for i, s in enumerate(fn_candidates[:200], 1):  # 只写前200条候选，避免爆炸
            out.write(f"=== Candidate {i} ===\n")
            out.write(f"URI: {s['uri']}\n")
            out.write(f"Tags: {', '.join(s['tags'])}\n")
            out.write("Masked preview:\n")
            out.write(s["masked_preview"] + "\n")
            out.write("-" * 80 + "\n\n")

    print("Done.")
    print("Wrote: pii_replacement_samples.txt")
    print("Wrote: potential_false_negatives.txt")

if __name__ == "__main__":
    main()
