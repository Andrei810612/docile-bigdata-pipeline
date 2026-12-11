"""Проверка структуры DocILE перед ETL: печатает ключи ocr/, annotations/, сплитов."""
import json, glob, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import DATA_DIR

ocr_files = sorted(glob.glob(os.path.join(DATA_DIR, "ocr", "*.json")))
ann_files = sorted(glob.glob(os.path.join(DATA_DIR, "annotations", "*.json")))
print(f"ocr/*.json: {len(ocr_files)}, annotations/*.json: {len(ann_files)}")

if ocr_files:
    docid = os.path.splitext(os.path.basename(ocr_files[0]))[0]
    with open(ocr_files[0]) as f:
        ocr = json.load(f)
    pages = ocr["pages"]
    print(f"пример docid={docid}, страниц: {len(pages)}")
    w = pages[0]["blocks"][0]["lines"][0]["words"][0]
    print("ключи слова:", list(w.keys()))
    print("слово:", {k: w[k] for k in ("value", "geometry")})

ann = json.load(open(os.path.join(DATA_DIR, "annotations", docid + ".json")))
print("ключи annotations:", list(ann.keys()))
print("metadata:", ann["metadata"])

for split in ["train.json", "val.json", "trainval.json", "unlabeled.json"]:
    p = os.path.join(DATA_DIR, split)
    if os.path.exists(p):
        ids = json.load(open(p))
        print(f"{split}: {len(ids)} docid")

# размеченный документ: поля KILE
train_ids = json.load(open(os.path.join(DATA_DIR, "train.json")))
a = json.load(open(os.path.join(DATA_DIR, "annotations", train_ids[0] + ".json")))
fe = a.get("field_extractions", [])
print(f"у {train_ids[0]} полей KILE: {len(fe)}")
if fe:
    print("пример поля:", fe[0])
