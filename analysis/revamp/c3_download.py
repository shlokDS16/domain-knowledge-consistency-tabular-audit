"""C-3 raw-data download: the 51 tables of c3_eligibility_final.csv from OpenML (public, no account).
Resumable (HTTP Range into .part), SHA-256 recorded in data/c3/manifest_c3.jsonl (append-only; data/manifest.jsonl untouched).
Run:  python -I analysis/revamp/c3_download.py   (stdlib only; downloaded files are only hashed, never opened)
"""
import csv, datetime as dt, hashlib, json, sys, time, urllib.request, urllib.error
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CSV = ROOT / "research/revamp/design/c3_eligibility_final.csv"
RAW = ROOT / "data/c3/raw/openml"; META = ROOT / "data/c3/meta"
MAN = ROOT / "data/c3/manifest_c3.jsonl"
API = "https://www.openml.org/api/v1/json"
UA = {"User-Agent": "research-data-client/1.0"}


def get(url, tries=10):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return r.read()
        except Exception as e:
            print("retry", url, e, flush=True); time.sleep(3 * (i + 1))
    raise RuntimeError(url)


def features_from_xml(xml):
    """JSON endpoint of some tables returns HTTP 500; the XML endpoint carries the same records. Same structure as the JSON reply."""
    import xml.etree.ElementTree as ET
    feats = []
    for e in ET.fromstring(xml).iter():
        if e.tag.endswith("}feature"):
            d = {}
            for c in e:
                k = c.tag.split("}")[1]
                if k == "nominal_value": d.setdefault("nominal_value", []).append(c.text)
                else: d[k] = c.text
            feats.append(d)
    return json.dumps({"data_features": {"feature": feats}, "_source": "xml_fallback"}).encode()


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def fetch_file(url, dest, tries=12):
    part = dest.with_suffix(dest.suffix + ".part")
    for i in range(tries):
        try:
            have = part.stat().st_size if part.exists() else 0
            h = dict(UA); 
            if have: h["Range"] = f"bytes={have}-"
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=90) as r:
                if have and r.status != 206:
                    have = 0; part.unlink()
                cl = r.headers.get("Content-Length")
                want = have + int(cl) if cl else None
                with open(part, "ab" if have else "wb") as f:
                    while True:
                        b = r.read(1 << 20)
                        if not b: break
                        f.write(b)
            if want is not None and part.stat().st_size != want:
                print("short read", url, part.stat().st_size, want, flush=True); time.sleep(3); continue
            part.replace(dest); return
        except urllib.error.HTTPError as e:
            if e.code == 416: part.replace(dest); return
            print("http", e.code, url, flush=True); time.sleep(3 * (i + 1))
        except Exception as e:
            print("retry", url, e, flush=True); time.sleep(3 * (i + 1))
    raise RuntimeError(url)


def one(did, name, done):
    if did in done and (ROOT / done[did]["path"]).exists(): return
    for kind, url in (("desc", f"{API}/data/{did}"), ("features", f"{API}/data/features/{did}"), ("qualities", f"{API}/data/qualities/{did}")):
        p = META / f"{did}_{kind}.json"
        if not p.exists():
            try: p.write_bytes(get(url, 3 if kind == "features" else 10))
            except RuntimeError:
                if kind != "features": raise
                p.write_bytes(features_from_xml(get(f"https://www.openml.org/api/v1/data/features/{did}")))
    d = json.loads((META / f"{did}_desc.json").read_bytes())["data_set_description"]
    url = d.get("parquet_url") or f"https://data.openml.org/datasets/{int(did)//10000:04d}/{int(did):04d}/dataset_{did}.pq"
    dest = RAW / f"dataset_{did}.pq"
    fetch_file(url, dest)
    row = dict(path=dest.relative_to(ROOT).as_posix(), sha256=sha256(dest), bytes=dest.stat().st_size, kind="data",
               source=url, retrieved=dt.datetime.now().astimezone().isoformat(timespec="seconds"),
               openml_id=did, name=d.get("name"), openml_version=d.get("version"), openml_status=d.get("status"),
               licence=d.get("licence"), openml_file_id=d.get("file_id"), openml_md5_arff=d.get("md5_checksum"),
               note="PRP4 C-3 table, labels/aggregate use only, no row redistribution")
    with open(MAN, "a", encoding="utf8") as f: f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("ok", did, name, row["bytes"], flush=True)



def main():
    ids = [(r["id"], r["name"]) for r in csv.DictReader(open(CSV, encoding="utf8")) if not r["removal_reason"]]
    assert len(ids) == 51, len(ids)
    done = {}
    if MAN.exists():
        for l in MAN.read_text(encoding="utf8").splitlines():
            if l.strip(): d = json.loads(l); done[d["openml_id"]] = d
    for attempt in range(4):
        failed = []
        for did, name in ids:
            try: one(did, name, done)
            except Exception as e:
                failed.append(did); print("FAIL", did, e, flush=True)
        if not failed: break
        print("failed pass", attempt, failed, flush=True); time.sleep(60)
        done = {}
        if MAN.exists():
            for l in MAN.read_text(encoding="utf8").splitlines():
                if l.strip(): d = json.loads(l); done[d["openml_id"]] = d
    print("FAILED_FINAL", failed if failed else "none")


if __name__ == "__main__":
    main()
