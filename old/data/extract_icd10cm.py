"""Download CMS ICD-10-CM FY2026 order file and build a code lookup."""

from __future__ import annotations

import argparse
import json
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
DEFAULT_OUT = HERE / "icd10cm_fy2026.jsonl"
CMS_ZIP_URL = (
    "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Publications/"
    "ICD10CM/2026/icd10cm-Code%20Descriptions-2026.zip"
)
ORDER_NAME = "icd10cm-order-2026.txt"
RELEASE = "icd10cm_fy2026"


def dotted(code_nodot: str) -> str:
    if len(code_nodot) <= 3:
        return code_nodot
    return f"{code_nodot[:3]}.{code_nodot[3:]}"


def undot(code: str) -> str:
    return code.strip().upper().replace(".", "")


def parse_order_line(line: str) -> dict | None:
    if len(line) < 17:
        return None
    code_nodot = line[6:13].strip().upper()
    flag = line[14]
    if not code_nodot or flag not in {"0", "1"}:
        return None
    return {
        "code": dotted(code_nodot),
        "code_nodot": code_nodot,
        "billable": flag == "1",
        "short": line[16:76].rstrip(),
        "description": line[77:].rstrip() if len(line) > 77 else line[16:76].rstrip(),
        "release": RELEASE,
    }


def download_zip(dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    urllib.request.urlretrieve(CMS_ZIP_URL, dest)
    return dest


def extract_rows(zip_path: Path) -> list[dict]:
    with zipfile.ZipFile(zip_path) as zf:
        text = zf.read(ORDER_NAME).decode("utf-8")
    rows = []
    for line in text.splitlines():
        row = parse_order_line(line)
        if row:
            rows.append(row)
    if not rows:
        raise SystemExit(f"No codes parsed from {ORDER_NAME}")
    return rows


def write_jsonl(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_table(path: Path) -> dict[str, dict]:
    table: dict[str, dict] = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            table[row["code_nodot"]] = row
    return table


def lookup(table: dict[str, dict], code: str) -> dict | None:
    return table.get(undot(code))


def codes_from_test_item(item: dict) -> list[str]:
    found: list[str] = []
    if isinstance(item.get("code"), str):
        found.append(item["code"])
    gold = item.get("gold")
    if isinstance(gold, dict):
        if isinstance(gold.get("principal"), str):
            found.append(gold["principal"])
        codes = gold.get("codes")
        if isinstance(codes, list):
            found.extend(c for c in codes if isinstance(c, str))
    return found


def check_tests(table: dict[str, dict], test_path: Path) -> int:
    missing = 0
    headers = 0
    ok = 0
    with test_path.open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            item_id = item.get("id", f"line{line_no}")
            codes = codes_from_test_item(item)
            if not codes:
                print(f"SKIP {item_id}: no code field")
                continue
            for code in codes:
                row = lookup(table, code)
                if row is None:
                    print(f"MISS {item_id:12} {code:10}  not in {RELEASE}")
                    missing += 1
                elif not row["billable"]:
                    print(
                        f"HEAD {item_id:12} {row['code']:10}  "
                        f"not billable  {row['description']}"
                    )
                    headers += 1
                else:
                    print(f"OK   {item_id:12} {row['code']:10}  {row['description']}")
                    ok += 1
    print(f"\n{ok} billable  {headers} header  {missing} missing  ({test_path.name})")
    return missing


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--zip", type=Path, default=RAW / "icd10cm-Code-Descriptions-2026.zip")
    parser.add_argument(
        "--check",
        type=Path,
        default=None,
        help="JSONL test file with a code field (or gold.codes)",
    )
    args = parser.parse_args()

    if args.check:
        if not args.out.exists():
            raise SystemExit(f"Lookup missing. Run without --check first: {args.out}")
        raise SystemExit(check_tests(load_table(args.out), args.check))

    zip_path = download_zip(args.zip)
    rows = extract_rows(zip_path)
    write_jsonl(rows, args.out)
    billable = sum(1 for r in rows if r["billable"])
    print(
        f"Wrote {len(rows)} codes ({billable} billable, "
        f"{len(rows) - billable} headers) to {args.out}"
    )


if __name__ == "__main__":
    main()
