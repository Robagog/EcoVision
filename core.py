"""EcoVision. Загрузка, инференс и проверка результатов."""
import io
import json
import random
import subprocess
import sys
import zipfile
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

import pandas as pd
from PIL import Image, ImageDraw, ImageOps

ROOT = "https://storage.googleapis.com/public-datasets-lila/"
META = ROOT + "caltechcameratraps/labels/caltech_camera_traps.json.zip"
IMAGES = ROOT + "caltech-unzipped/cct_images/"


def fetch(url):
    with urlopen(url, timeout=60) as response:
        return response.read()


def prepare(data, path):
    """Сохраняем в одном формате без GPS. Возвращаем только час съёмки."""
    with Image.open(io.BytesIO(data)) as im:
        if im.width * im.height > 40000000:
            raise ValueError("Снимок больше 40 Мп")
        stamp = str(im.getexif().get(306, ""))
        photo = ImageOps.exif_transpose(im).convert("RGB")
        photo.thumbnail((2048, 2048))
        photo.save(path, quality=94)
    return stamp[11:13] if stamp[11:13].isdigit() else ""


def sample(folder, per_class=3):
    """Воспроизводимый отбор из четырёх категорий CCT, без подмены фото."""
    with zipfile.ZipFile(io.BytesIO(fetch(META))) as archive:
        key = next(k for k in archive.namelist() if k.endswith(".json") and "__MACOSX" not in k)
        meta = json.loads(archive.read(key))
    labels = {c["id"]: c["name"].lower().strip() for c in meta["categories"]}
    by_id = {}
    for ann in meta["annotations"]:
        by_id.setdefault(ann["image_id"], set()).add(labels[ann["category_id"]])
    rng = random.Random(42)
    manifest = {}
    for label in ("coyote", "raccoon", "opossum", "empty"):
        pool = [im for im in meta["images"] if by_id.get(im["id"]) == {label}]
        if len(pool) < per_class:
            raise ValueError(f"Проверьте категории CCT для {label}: {list(labels.values())}")
        for im in rng.sample(pool, per_class):
            rel = im["file_name"].replace("\\", "/").lstrip("/").split("cct_images/")[-1]
            url = IMAGES + quote(rel, safe="/")
            name = f"frame_{len(manifest):04}.jpg"
            hour = prepare(fetch(url), folder / name)
            stamp = str(im.get("datetime") or im.get("date_captured") or "")
            manifest[name] = dict(source=url, truth=label,
                                  hour=stamp[11:13] if stamp[11:13].isdigit() else hour)
    return manifest


def infer(folder, output, country=""):
    """Копируем модель в рабочий каталог, доступный для записи MegaDetector."""
    import os
    import shutil
    import tempfile
    import kagglehub

    handle = "google/speciesnet/pyTorch/v4.0.3a/1"
    source = Path(kagglehub.model_download(handle))
    if not source.is_dir():
        raise FileNotFoundError(f"Папка модели не найдена: {source}")

    with tempfile.TemporaryDirectory(prefix="ecovision_") as tmp:
        model = Path(tmp) / "weights"
        # copyfile не переносит права read-only с исходных файлов.
        model.mkdir()
        for item in source.rglob("*"):
            target = model / item.relative_to(source)
            if item.is_file():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(item, target)
        if not any(model.iterdir()):
            raise RuntimeError("В папке модели нет файлов")
        print("Веса скопированы. Запускаю SpeciesNet…", flush=True)
        cmd = [sys.executable, "-u", "-m", "speciesnet.scripts.run_model",
               "--model", str(model), "--folders", str(folder.resolve()),
               "--predictions_json", str(output.resolve())]
        if country:
            cmd.extend(["--country", country])

        # Меняем backend только у дочернего процесса. Графики Colab сохраняются.
        env = dict(os.environ, MPLBACKEND="Agg")
        proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, errors="replace")
        if proc.returncode:
            print(proc.stdout[-6000:])
            raise RuntimeError(f"SpeciesNet: код {proc.returncode}. См. журнал выше.")
        return json.loads(output.read_text(encoding="utf-8"))["predictions"]


def taxon(raw):
    # SpeciesNet кодирует таксономические уровни через точку с запятой.
    parts = [x.strip() for x in (raw or "").split(";") if x.strip()]
    return parts[-1] if parts else "unknown"


def analyze(predictions, manifest, threshold=0.5, watch=""):
    """Одна строка на кадр. Сохраняем ошибки отдельно от пустых кадров."""
    index = {Path(p["filepath"]).name: p for p in predictions}
    terms = [x.strip().casefold() for x in watch.split(",") if x.strip()]
    rows, boxes = [], {}
    for name, info in manifest.items():
        p = index.get(name, {})
        errors = p.get("failures") or []
        missing = not p or bool(errors) or p.get("detections") is None
        found, names = [], []
        for d in p.get("detections") or []:
            if str(d.get("category")) != "1" or float(d["conf"]) < threshold:
                continue
            found.append(d["bbox"])
            cls = d.get("processed_classification") or {}
            # Старый формат содержит единственную метку на весь кадр.
            names.append(taxon(cls.get("class")))
        if found and all(n == "unknown" for n in names) and p.get("prediction"):
            names = [taxon(p["prediction"])]
        if missing:
            status = "Ошибка"
        elif found:
            status = "Животное"
        else:
            status = "Нет детекции"
        match = any(t in n.casefold() for t in terms for n in names)
        boxes[name] = found
        rows.append(dict(file=name, **info, status=status, count=None if missing else len(found),
                         taxa=", ".join(sorted(set(names))), alert=match and not missing,
                         error=str(errors or ("Нет результата" if missing else ""))))
    return pd.DataFrame(rows), boxes


def evaluate(df):
    """Проверяем наличие животного, без смешения с точностью вида."""
    valid = df[(df.truth != "") & (df.status != "Ошибка")]
    truth = valid.truth != "empty"
    positive = valid.status == "Животное"
    return {"TP": int((truth & positive).sum()), "FP": int((~truth & positive).sum()),
            "FN": int((truth & ~positive).sum()), "TN": int((~truth & ~positive).sum())}


def annotated(path, boxes):
    with Image.open(path) as im:
        image = im.convert("RGB")
    w, h = image.size
    draw = ImageDraw.Draw(image)
    for x, y, dx, dy in boxes:
        draw.rectangle((x*w, y*h, (x+dx)*w, (y+dy)*h),
                       outline="#facc15", width=max(3, w//250))
    return image


def export(df):
    safe = df.copy()
    for col in safe.select_dtypes(include=["object", "string"]):
        safe[col] = safe[col].map(lambda x: "'" + x if isinstance(x, str)
                                  and x.lstrip().startswith(("=", "+", "-", "@")) else x)
    return safe.to_csv(index=False).encode("utf-8-sig")
