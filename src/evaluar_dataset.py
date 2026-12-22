"""
evaluar_dataset-v4.py
---------------------
Evaluador offline integral y auditor de calidad para "procesamiento_definitivo.py".

Diferencias clave frente a versiones anteriores:
1. Replica por defecto el pipeline real en vivo (--modo-pipeline realtime):
   buscar_hoja -> aplanar_hoja (INTER_LINEAR) -> predecir_orientacion con
   MARGEN_ANALISIS_VIVO (0.04), igual que en procesamiento_definitivo.py.
   (Tambien soporta --modo-pipeline raw para comparar contra la lectura cruda.)
2. Incluye el flag opcional --header-v2 para evaluar la correccion geometrica
   del detector de encabezados (minAreaRect + cierre morfologico 3x3 + franja
   22%/78%) sin modificar procesamiento_definitivo.py.
3. Cachea la salida de binarizacion/cuadricula/pistas por (binarizacion, grid)
   para acelerar la busqueda en grilla, sensibilidad de pesos y ablaciones
   (matematicamente identico a re-ejecutar predecir_orientacion).
4. Mide cuantitativamente la calidad completa del programa:
   - Deteccion de pagina (tasa y latencia)
   - Orientacion 4 vias (forced_acc, axis_acc, header_true_rate, coverage,
     accepted_acc, E, R, J = 2E + R, half_turn_errors, upright_wrongly_rotated,
     consistencia rotacional por hoja)
   - Correccion de inclinacion fina (MAE y error mediano con giros +-3, +-6 deg)
   - Mejora visual PDF SUAVE vs ORIGINAL (uniformidad de fondo LAB, nitidez
     Laplaciana, contraste tinta-fondo y dominante cromatica)
   - Latencia mediana y p95 por etapa (core y end-to-end) para L_max en
     {600, 900, 1200}
5. Mantiene las 4 capas de verificacion con --pause-each-stage,
   --abort-on-alert, --check-only, --force-regenerate y --skip-generate.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import hashlib
import importlib.util
import json
import os
import platform
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROTACIONES = (0, 90, 180, 270)
METODOS_BIN = ("otsu", "sauvola")
OPCIONES_GRID = (False, True)
OPCIONES_TAU = (0.0, 0.1, 0.2, 0.4, 0.8, 1.6)
OPCIONES_LMAX = (600, 900, 1200)
GRID_WU = (0.25, 0.50, 0.75)
GRID_WM = (0.00, 0.15, 0.25, 0.50)
TILTS_FINO = (-6.0, -3.0, 3.0, 6.0)


def sha256_archivo(ruta: Path) -> str:
    h = hashlib.sha256()
    with ruta.open("rb") as f:
        for bloque in iter(lambda: f.read(65536), b""):
            h.update(bloque)
    return h.hexdigest()[:12]


def ram_total_gb() -> float | None:
    try:
        if os.name == "nt":
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            return round(stat.ullTotalPhys / (1024 ** 3), 2)
        if hasattr(os, "sysconf"):
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            return round((pages * page_size) / (1024 ** 3), 2)
    except Exception:
        return None
    return None


def info_entorno() -> dict:
    return {
        "os": platform.platform(),
        "processor": platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER", "desconocido"),
        "ram_gb": ram_total_gb(),
        "python": sys.version.split()[0],
        "opencv": cv2.__version__,
        "numpy": np.__version__,
    }


def pausa_o_corte(etapa: str, modo_pausa: bool, abortar_en_alerta: bool, alertas: list[str]):
    if alertas and abortar_en_alerta:
        print(f"[BREAK/ABORT] Alertas en '{etapa}':")
        for a in alertas:
            print(f"  - {a}")
        raise SystemExit(2)
    if modo_pausa:
        resp = input(f"[PAUSA - {etapa}] Enter para continuar, 'b' para break/salir: ").strip().lower()
        if resp in ("b", "break", "q", "quit", "exit"):
            print(f"[BREAK] Ejecucion detenida en '{etapa}'.")
            raise SystemExit(0)


def cargar_modulo_pipeline(ruta_script: Path):
    ruta_res = ruta_script.resolve()
    if not ruta_res.exists():
        raise FileNotFoundError(
            f"No se encontro '{ruta_res}'. Indica --script ruta/procesamiento_definitivo.py"
        )
    spec = importlib.util.spec_from_file_location("procesamiento_definitivo", str(ruta_res))
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod, ruta_res


def detectar_encabezados_v2(mascara_orig: np.ndarray):
    """
    Version robusta ante inclinacion residual (1-3 deg), esquinas redondeadas
    y cortes de 1 px en el borde del encabezado impreso.
    """
    k3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    cerrada = cv2.morphologyEx(mascara_orig, cv2.MORPH_CLOSE, k3)
    h, w = cerrada.shape[:2]
    i_top = i_bottom = i_left = i_right = 0
    area_min = 0.0085 * float(w * h)
    for c in cv2.findContours(cerrada, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
        area = cv2.contourArea(c)
        if area < area_min:
            continue
        (cx, cy), (rw, rh), _ = cv2.minAreaRect(c)
        area_rect = float(rw * rh)
        if area_rect <= 0.0 or area / area_rect < 0.80:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        area_bbox = float(bw * bh)
        if area_bbox <= 0.0:
            continue
        toca_borde = x <= 2 or y <= 2 or x + bw >= w - 2 or y + bh >= h - 2
        if toca_borde and cv2.countNonZero(cerrada[y:y + bh, x:x + bw]) / area_bbox > 0.65:
            continue
        corto = min(rw, rh)
        if bw > bh and bw >= 0.50 * w and 0.02 * h <= corto <= 0.12 * h:
            i_top |= int(cy <= 0.22 * h)
            i_bottom |= int(cy >= 0.78 * h)
        elif bh > bw and bh >= 0.50 * h and 0.02 * w <= corto <= 0.12 * w:
            i_left |= int(cx <= 0.22 * w)
            i_right |= int(cx >= 0.78 * w)
    return i_top, i_bottom, i_left, i_right


def _parse_bool_opcional(val: str | None) -> bool | None:
    if val is None:
        return None
    s = val.strip().lower()
    if s in ("si", "sí", "s", "yes", "y", "true", "1"):
        return True
    if s in ("no", "n", "false", "0"):
        return False
    return None


def verificar_labels(ruta_csv: Path, dir_raw: Path, esperar_dev: int, esperar_test: int):
    alertas = []
    if not ruta_csv.exists():
        return [], [f"No existe labels.csv en {ruta_csv.resolve()}"]

    with ruta_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        filas = [r for r in reader if (r.get("id_pagina") or "").strip()]

    print(f"[CAPA 1 - LABELS] {ruta_csv.resolve()} | cols={cols} | filas={len(filas)}")
    for req in ("id_pagina", "archivo", "split"):
        if req not in cols:
            alertas.append(f"Falta columna obligatoria '{req}'")

    ids = [r["id_pagina"].strip() for r in filas]
    archivos = [r["archivo"].strip() for r in filas]
    splits = Counter(r["split"].strip().lower() for r in filas)

    if len(ids) != len(set(ids)):
        dups = [k for k, v in Counter(ids).items() if v > 1]
        alertas.append(f"id_pagina duplicados: {dups}")
    if len(archivos) != len(set(archivos)):
        dups = [k for k, v in Counter(archivos).items() if v > 1]
        alertas.append(f"archivo duplicados: {dups}")

    print(f"[CAPA 1 - LABELS] Splits: {dict(splits)}")
    if esperar_dev > 0 and splits.get("dev", 0) != esperar_dev:
        alertas.append(f"Split dev inesperado (esperado {esperar_dev}): {splits.get('dev', 0)}")
    if esperar_test > 0 and splits.get("test", 0) != esperar_test:
        alertas.append(f"Split test inesperado (esperado {esperar_test}): {splits.get('test', 0)}")

    faltantes = [r["archivo"].strip() for r in filas if not (dir_raw / r["archivo"].strip()).exists()]
    if faltantes:
        alertas.append(f"Archivos faltantes en {dir_raw}: {faltantes[:8]}")
    return filas, alertas


def verificar_raw(mod, filas: list[dict], dir_raw: Path):
    alertas, manifiesto, imgs_raw = [], [], {}
    for r in filas:
        pid = r["id_pagina"].strip()
        nombre = r["archivo"].strip()
        ruta = dir_raw / nombre
        if not ruta.exists():
            continue
        img = mod.cargar_imagen_con_exif(ruta)
        imgs_raw[pid] = img
        h, w = img.shape[:2]
        gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        brillo, std = float(gris.mean()), float(gris.std())
        manifiesto.append({
            "id_pagina": pid,
            "archivo": nombre,
            "split": r["split"].strip().lower(),
            "tiene_encabezado": r.get("tiene_encabezado", "").strip(),
            "w": w,
            "h": h,
            "aspecto": round(w / max(1, h), 3),
            "brillo_mean": round(brillo, 1),
            "std": round(std, 1),
            "sha256_12": sha256_archivo(ruta),
        })
        if min(h, w) < 500:
            alertas.append(f"{nombre} ({pid}) resolucion baja: {w}x{h}")
        if std < 15.0:
            alertas.append(f"{nombre} ({pid}) contraste bajo (std={std:.1f})")

    hashes = [m["sha256_12"] for m in manifiesto]
    if len(hashes) != len(set(hashes)):
        alertas.append("Archivos duplicados por contenido SHA-256 en data/raw")

    if manifiesto:
        print(
            f"[CAPA 2 - RAW] {len(manifiesto)} imgs | w=[{min(m['w'] for m in manifiesto)}, {max(m['w'] for m in manifiesto)}] | "
            f"brillo=[{min(m['brillo_mean'] for m in manifiesto)}, {max(m['brillo_mean'] for m in manifiesto)}]"
        )
    return manifiesto, imgs_raw, alertas


def generar_o_verificar_vistas(
    mod, filas: list[dict], dir_raw: Path, dir_dev: Path, dir_test: Path,
    force_regen: bool, skip_generate: bool, modo_pipeline: str, usar_suave_pre: bool
):
    alertas = []
    if skip_generate and force_regen:
        raise ValueError("No puedes combinar --skip-generate y --force-regenerate.")

    if not skip_generate:
        if force_regen:
            for d in (dir_dev, dir_test):
                if d.exists():
                    for f in d.glob("*.png"):
                        f.unlink()
        dir_dev.mkdir(parents=True, exist_ok=True)
        dir_test.mkdir(parents=True, exist_ok=True)

    dev_items, test_items = [], []
    det_total = det_ok = 0

    for r in filas:
        pid = r["id_pagina"].strip()
        split = r["split"].strip().lower()
        if split not in ("dev", "test"):
            continue
        src = dir_raw / r["archivo"].strip()
        img_upright = mod.cargar_imagen_con_exif(src)
        h0, w0 = img_upright.shape[:2]
        out_dir = dir_dev if split == "dev" else dir_test
        tiene_hdr = _parse_bool_opcional(r.get("tiene_encabezado"))

        for q in ROTACIONES:
            out_path = out_dir / f"{pid}_q{q:03d}.png"
            if not skip_generate:
                cv2.imwrite(str(out_path), mod.rotar_horario(img_upright, q))
            elif not out_path.exists():
                alertas.append(f"Falta vista rotada en --skip-generate: {out_path}")
                continue

            img_leida = cv2.imread(str(out_path), cv2.IMREAD_COLOR)
            if img_leida is None:
                alertas.append(f"No se pudo leer {out_path}")
                continue
            h1, w1 = img_leida.shape[:2]
            esperado = (w0, h0) if q in (90, 270) else (h0, w0)
            if (h1, w1) != esperado:
                alertas.append(f"Dimensiones inconsistentes en {out_path.name}: esperado {esperado}, leido {(h1, w1)}")

            detectado = True
            det_ms = 0.0
            img_proc = img_leida
            if modo_pipeline == "realtime":
                det_total += 1
                t0 = time.perf_counter()
                esq = mod.buscar_hoja(img_leida)
                if esq is not None:
                    img_proc = mod.aplanar_hoja(img_leida, esq, interpolacion=cv2.INTER_LINEAR)
                    detectado = True
                    det_ok += 1
                else:
                    detectado = False
                det_ms = (time.perf_counter() - t0) * 1000.0
            if usar_suave_pre:
                img_proc = mod.mejorar_calidad_documento(img_proc, "SUAVE")

            item = {
                "id_pagina": pid,
                "split": split,
                "q_input": q,
                "r_true": (360 - q) % 360,
                "tiene_encabezado": tiene_hdr,
                "ruta": str(out_path),
                "img_raw": img_leida,
                "img_proc": img_proc,
                "detectado": detectado,
                "det_ms": det_ms,
            }
            (dev_items if split == "dev" else test_items).append(item)

    modo_txt = "SKIP-GENERATE" if skip_generate else ("FORCE-REGEN" if force_regen else "OVERWRITE")
    det_info = f" | buscar_hoja={det_ok}/{det_total}" if modo_pipeline == "realtime" else ""
    print(f"[CAPA 3 - VISTAS] modo={modo_txt} | pipeline={modo_pipeline}{det_info} | dev={len(dev_items)} | test={len(test_items)}")
    return dev_items, test_items, alertas


def verificar_modulo_y_polaridad(mod, ruta_mod: Path, items: list[dict], margen_analisis: float, usar_header_v2: bool):
    alertas = []
    print(
        f"[CAPA 4 - MODULO] {ruta_mod} | PESOS={mod.PESOS_DEFAULT} | "
        f"DENSIDAD_MIN={mod.DENSIDAD_TINTA_MIN} | margen_analisis={margen_analisis} | header_v2={usar_header_v2}"
    )

    sint = np.full((800, 600, 3), 245, dtype=np.uint8)
    cv2.rectangle(sint, (80, 35), (520, 95), (20, 20, 20), -1)
    for y in range(140, 560, 28):
        cv2.rectangle(sint, (70, y), (432, y + 8), (30, 30, 30), -1)

    for bina in METODOS_BIN:
        ok_cnt = sum(
            1 for q in ROTACIONES
            if mod.predecir_orientacion(mod.rotar_horario(sint, q), binarizacion=bina, tau=0.4)["r_forzado"]
            == (360 - q) % 360
        )
        print(f"[CAPA 4 - SINTETICA] {bina}: {ok_cnt}/4")
        if ok_cnt < 4:
            alertas.append(f"Prueba sintetica fallo en {bina}: {ok_cnt}/4")

    por_pid = {}
    for it in items:
        por_pid.setdefault(it["id_pagina"], {})[it["q_input"]] = it
    if por_pid:
        pid0 = sorted(por_pid.keys())[0]
        vistas = por_pid[pid0]
        if all(q in vistas for q in ROTACIONES):
            for bina in METODOS_BIN:
                preds = [
                    mod.predecir_orientacion(
                        vistas[q]["img_proc"], binarizacion=bina, quitar_cuadricula=False,
                        tau=0.4, margen_analisis=margen_analisis
                    )["r_forzado"]
                    for q in ROTACIONES
                ]
                print(f"[CAPA 4 - REAL {pid0} {bina}] r_forzado={preds}")
                if len(set(preds)) == 1:
                    alertas.append(f"{pid0} ({bina}) repite el mismo r_forzado en las 4 rotaciones: {preds}")
    return alertas


def calcular_metricas(preds: list[dict]) -> dict:
    n = len(preds)
    if n == 0:
        return {}
    correct_forzado = sum(1 for p in preds if p["r_forzado"] == p["r_true"])
    axis_forzado = sum(1 for p in preds if (p["r_forzado"] - p["r_true"]) % 180 == 0)
    half_turn_forzado = sum(1 for p in preds if abs(p["r_forzado"] - p["r_true"]) == 180)
    detectadas = sum(1 for p in preds if p.get("detectado", True))
    hdr_true_hits = sum(1 for p in preds if p.get("h_true") == 1.0)
    hdr_any_hits = sum(1 for p in preds if p.get("h_any", False))
    con_hdr_etq = [p for p in preds if p.get("tiene_encabezado") is True]
    hdr_recall_etq = (
        sum(1 for p in con_hdr_etq if p.get("h_true") == 1.0) / len(con_hdr_etq)
        if con_hdr_etq else None
    )

    aceptadas = [p for p in preds if p["aceptado"]]
    a = len(aceptadas)
    c = sum(1 for p in aceptadas if p["r_aplicado"] == p["r_true"])
    e = a - c
    r = n - a

    por_pid = {}
    for p in preds:
        if "id_pagina" in p:
            por_pid.setdefault(p["id_pagina"], []).append((p["r_forzado"] - p["r_true"]) % 360)
    pags_completas = [ds for ds in por_pid.values() if len(ds) == 4]
    pags_consistentes = sum(1 for ds in pags_completas if len(set(ds)) == 1)

    idx_map = {ang: i for i, ang in enumerate(ROTACIONES)}
    matriz = [[0] * 4 for _ in range(4)]
    for p in preds:
        matriz[idx_map[p["r_true"]]][idx_map[p["r_forzado"]]] += 1

    margenes = [p["margen"] for p in preds if "margen" in p]
    return {
        "N": n,
        "detection_rate": detectadas / n,
        "forced_correct": correct_forzado,
        "forced_acc": correct_forzado / n,
        "axis_acc": axis_forzado / n,
        "half_turn_errors_forced": half_turn_forzado,
        "header_true_hits": hdr_true_hits,
        "header_true_rate": hdr_true_hits / n,
        "header_any_rate": hdr_any_hits / n,
        "header_recall_labeled": hdr_recall_etq,
        "rotation_consistency": (pags_consistentes / len(pags_completas)) if pags_completas else None,
        "median_margin": float(np.median(margenes)) if margenes else None,
        "A": a,
        "C": c,
        "E": e,
        "R": r,
        "J": 2 * e + r,
        "coverage": a / n,
        "accepted_acc": (c / a) if a > 0 else None,
        "misoriented_corrected_auto": sum(1 for p in aceptadas if p["r_true"] != 0 and p["r_aplicado"] == p["r_true"]),
        "upright_wrongly_rotated": sum(1 for p in aceptadas if p["r_true"] == 0 and p["r_aplicado"] != 0),
        "confusion_matrix_forced": matriz,
    }


def evaluar_config(
    mod, items, binarizacion: str, quitar_cuadricula: bool, l_max: int,
    tau: float, pesos, margen_analisis: float, usar_raw_directo: bool = False
):
    preds = []
    for it in items:
        img = it["img_raw"] if usar_raw_directo else it["img_proc"]
        res = mod.predecir_orientacion(
            img,
            binarizacion=binarizacion,
            quitar_cuadricula=quitar_cuadricula,
            l_max=l_max,
            tau=tau,
            pesos=pesos,
            usar_encabezado=(pesos[1] != 0.0),
            margen_analisis=0.0 if usar_raw_directo else margen_analisis,
        )
        a0, h0, u0, m0 = res["pistas"][0]
        _, h90, _, _ = res["pistas"][90]
        h_true = res["pistas"][it["r_true"]][1]
        preds.append({
            "id_pagina": it["id_pagina"],
            "q_input": it["q_input"],
            "r_true": it["r_true"],
            "tiene_encabezado": it.get("tiene_encabezado"),
            "detectado": it["detectado"],
            "det_ms": 0.0 if usar_raw_directo else it["det_ms"],
            "r_forzado": res["r_forzado"],
            "delta_rot": (res["r_forzado"] - it["r_true"]) % 360,
            "aceptado": res["aceptado"],
            "r_aplicado": res["r_aplicado"],
            "motivo": res["motivo"],
            "margen": res["margen"],
            "densidad": res["densidad"],
            "a0": a0,
            "h0": h0,
            "h90": h90,
            "u0": u0,
            "m0": m0,
            "h_true": h_true,
            "h_any": (h0 != 0.0 or h90 != 0.0),
            "pistas": res["pistas"],
            "tiempos_ms": res["tiempos_ms"],
        })
    return preds, calcular_metricas(preds)


def evaluar_desde_cache(preds_base: list[dict], tau: float, pesos, densidad_min: float) -> dict:
    """Re-evalua tau y pesos desde las pistas cacheadas (identico a predecir_orientacion)."""
    wa, wh, wu, wm = pesos
    preds = []
    for p in preds_base:
        pistas = p["pistas"]
        scores = {r: wa * a + wh * hc + wu * u + wm * m for r, (a, hc, u, m) in pistas.items()}
        ordenados = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        r_forzado, s_mejor = ordenados[0]
        margen = float(s_mejor - ordenados[1][1])
        if p["densidad"] < densidad_min:
            aceptado = False
        elif margen <= 1e-12:
            aceptado = False
        elif margen <= tau:
            aceptado = False
        else:
            aceptado = True
        preds.append({
            "id_pagina": p["id_pagina"],
            "r_true": p["r_true"],
            "tiene_encabezado": p.get("tiene_encabezado"),
            "detectado": p["detectado"],
            "r_forzado": r_forzado,
            "aceptado": aceptado,
            "r_aplicado": r_forzado if aceptado else 0,
            "margen": margen,
            "h_true": pistas[p["r_true"]][1],
            "h_any": (pistas[0][1] != 0.0 or pistas[90][1] != 0.0),
        })
    return calcular_metricas(preds)


def _metricas_imagen(mod, img_bgr: np.ndarray) -> dict:
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    p70 = np.percentile(l_ch, 70)
    mask_papel = l_ch >= p70
    bg_std = float(np.std(l_ch[mask_papel]))
    chroma = float(np.hypot(np.median(a_ch[mask_papel]) - 128.0, np.median(b_ch[mask_papel]) - 128.0))
    contraste = float(np.percentile(l_ch, 80) - np.percentile(l_ch, 10))
    nitidez = float(mod.calcular_nitidez(img_bgr))
    return {"bg_std": bg_std, "chroma_cast": chroma, "contraste_p80_p10": contraste, "nitidez_lap": nitidez}


def evaluar_calidad_visual_y_fino(mod, imgs_raw: dict[str, np.ndarray], filas: list[dict]):
    registros = []
    errores_fino = []
    t_fino_ms, t_pdf_ms = [], []
    for r in filas:
        pid = r["id_pagina"].strip()
        if pid not in imgs_raw:
            continue
        img = imgs_raw[pid]
        esq = mod.buscar_hoja(img)
        det = esq is not None
        hoja = (
            mod.aplanar_hoja(img, esq, interpolacion=cv2.INTER_CUBIC, lado_min=mod.LADO_MIN_PDF, max_escala=mod.MAX_ESCALA_PDF)
            if det else img
        )
        t0 = time.perf_counter()
        ang0 = mod.estimar_inclinacion_fina(hoja)
        t_fino_ms.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        suave = mod.mejorar_calidad_documento(hoja, "SUAVE")
        t_pdf_ms.append((time.perf_counter() - t1) * 1000.0)

        mo = _metricas_imagen(mod, hoja)
        ms = _metricas_imagen(mod, suave)

        errs_pag = []
        for tilt in TILTS_FINO:
            tilted = mod.aplicar_inclinacion_fina(hoja, tilt)
            est = mod.estimar_inclinacion_fina(tilted)
            err = abs(est - (ang0 - tilt))
            errs_pag.append(err)
            errores_fino.append(err)

        registros.append({
            "id_pagina": pid,
            "split": r["split"].strip().lower(),
            "detectado": det,
            "angulo_base_deg": round(ang0, 2),
            "skew_mae_deg": round(float(np.mean(errs_pag)), 3),
            "bg_std_orig": round(mo["bg_std"], 2),
            "bg_std_suave": round(ms["bg_std"], 2),
            "nitidez_orig": round(mo["nitidez_lap"], 1),
            "nitidez_suave": round(ms["nitidez_lap"], 1),
            "nitidez_ratio": round(ms["nitidez_lap"] / max(1e-6, mo["nitidez_lap"]), 2),
            "contraste_orig": round(mo["contraste_p80_p10"], 1),
            "contraste_suave": round(ms["contraste_p80_p10"], 1),
            "chroma_orig": round(mo["chroma_cast"], 2),
            "chroma_suave": round(ms["chroma_cast"], 2),
        })

    if not registros:
        return [], {}

    def med(key):
        return round(float(np.median([x[key] for x in registros])), 3)

    resumen = {
        "n_paginas": len(registros),
        "det_rate_upright": round(sum(1 for x in registros if x["detectado"]) / len(registros), 4),
        "fine_skew_mae_deg": round(float(np.mean(errores_fino)), 3),
        "fine_skew_median_err_deg": round(float(np.median(errores_fino)), 3),
        "fine_skew_latency_med_ms": round(float(np.median(t_fino_ms)), 2),
        "bg_std_orig_med": med("bg_std_orig"),
        "bg_std_suave_med": med("bg_std_suave"),
        "nitidez_orig_med": med("nitidez_orig"),
        "nitidez_suave_med": med("nitidez_suave"),
        "nitidez_ratio_med": med("nitidez_ratio"),
        "contraste_orig_med": med("contraste_orig"),
        "contraste_suave_med": med("contraste_suave"),
        "chroma_orig_med": med("chroma_orig"),
        "chroma_suave_med": med("chroma_suave"),
        "pdf_suave_latency_med_ms": round(float(np.median(t_pdf_ms)), 2),
    }
    return registros, resumen


def guardar_csv(ruta: Path, filas: list[dict], campos: list[str]):
    with ruta.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        for row in filas:
            w.writerow({k: row.get(k, "") for k in campos})


def main():
    parser = argparse.ArgumentParser(description="Evaluador offline integral y auditor de calidad.")
    parser.add_argument("--script", type=Path, default=Path("procesamiento_definitivo.py"))
    parser.add_argument("--labels", type=Path, default=Path("data/labels.csv"))
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--dev-dir", type=Path, default=Path("data/dev"))
    parser.add_argument("--test-dir", type=Path, default=Path("data/test"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--l-max", type=int, default=1200)
    parser.add_argument("--modo-pipeline", choices=("realtime", "raw"), default="realtime")
    parser.add_argument("--margen-analisis", type=float, default=None,
                        help="Default: 0.04 en modo realtime, 0.0 en modo raw.")
    parser.add_argument("--header-v2", action="store_true",
                        help="Activa detectar_encabezados_v2 (minAreaRect + MORPH_CLOSE 3x3) sin alterar el .py original.")
    parser.add_argument("--suave-pre", action="store_true",
                        help="Aplica mejora SUAVE antes de predecir_orientacion (experimental).")
    parser.add_argument("--skip-quality", action="store_true",
                        help="Omite las metricas visuales SUAVE y de inclinacion fina.")
    parser.add_argument("--esperar-dev", type=int, default=16)
    parser.add_argument("--esperar-test", type=int, default=8)
    parser.add_argument("--skip-generate", action="store_true")
    parser.add_argument("--force-regenerate", action="store_true")
    parser.add_argument("--pause-each-stage", action="store_true")
    parser.add_argument("--abort-on-alert", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    margen_analisis = (
        args.margen_analisis if args.margen_analisis is not None
        else (0.04 if args.modo_pipeline == "realtime" else 0.0)
    )

    args.out.mkdir(parents=True, exist_ok=True)
    mod, ruta_mod = cargar_modulo_pipeline(args.script)
    orig_det_hdr = mod.detectar_encabezados
    if args.header_v2:
        mod.detectar_encabezados = detectar_encabezados_v2

    filas, a1 = verificar_labels(args.labels, args.raw, args.esperar_dev, args.esperar_test)
    pausa_o_corte("CAPA 1 - LABELS", args.pause_each_stage, args.abort_on_alert, a1)

    manifiesto, imgs_raw, a2 = verificar_raw(mod, filas, args.raw)
    with (args.out / "raw_manifest.json").open("w", encoding="utf-8") as f:
        json.dump({"raw": manifiesto, "alertas": a2}, f, indent=2, ensure_ascii=False)
    pausa_o_corte("CAPA 2 - RAW", args.pause_each_stage, args.abort_on_alert, a2)

    dev_items, test_items, a3 = generar_o_verificar_vistas(
        mod, filas, args.raw, args.dev_dir, args.test_dir,
        args.force_regenerate, args.skip_generate, args.modo_pipeline, args.suave_pre
    )
    pausa_o_corte("CAPA 3 - VISTAS", args.pause_each_stage, args.abort_on_alert, a3)

    a4 = verificar_modulo_y_polaridad(mod, ruta_mod, test_items or dev_items, margen_analisis, args.header_v2)
    pausa_o_corte("CAPA 4 - MODULO", args.pause_each_stage, args.abort_on_alert, a4)

    todas = [("labels", a1), ("raw", a2), ("vistas", a3), ("modulo", a4)]
    alertas_flat = [{"capa": c, "alerta": x} for c, lst in todas for x in lst]
    with (args.out / "diag_alerts.json").open("w", encoding="utf-8") as f:
        json.dump(alertas_flat, f, indent=2, ensure_ascii=False)
    print(f"[RESUMEN DIAG] Alertas: {len(alertas_flat)}")

    if args.check_only:
        mod.detectar_encabezados = orig_det_hdr
        return

    pesos_base = tuple(mod.PESOS_DEFAULT)
    dens_min = float(mod.DENSIDAD_TINTA_MIN)
    cache_dev = {}
    for bina in METODOS_BIN:
        for grid in OPCIONES_GRID:
            cache_dev[(bina, grid)], _ = evaluar_config(
                mod, dev_items, bina, grid, args.l_max, 0.0, pesos_base, margen_analisis
            )

    filas_grid = []
    for bina in METODOS_BIN:
        for grid in OPCIONES_GRID:
            for tau in OPCIONES_TAU:
                m = evaluar_desde_cache(cache_dev[(bina, grid)], tau, pesos_base, dens_min)
                filas_grid.append({
                    "binarizacion": bina, "quitar_cuadricula": grid, "tau": tau,
                    "J": m["J"], "E": m["E"], "R": m["R"],
                    "coverage": round(m["coverage"], 4),
                    "accepted_acc": "" if m["accepted_acc"] is None else round(m["accepted_acc"], 4),
                    "forced_acc": round(m["forced_acc"], 4),
                    "axis_acc": round(m["axis_acc"], 4),
                    "header_true_rate": round(m["header_true_rate"], 4),
                    "half_turn_errors_forced": m["half_turn_errors_forced"],
                })

    mejor = min(
        filas_grid,
        key=lambda r: (r["J"], r["E"], 1 if r["quitar_cuadricula"] else 0, 0 if r["binarizacion"] == "otsu" else 1, r["tau"]),
    )
    guardar_csv(
        args.out / "dev_grid_search.csv",
        filas_grid,
        ["binarizacion", "quitar_cuadricula", "tau", "J", "E", "R", "coverage",
         "accepted_acc", "forced_acc", "axis_acc", "header_true_rate", "half_turn_errors_forced"],
    )

    bina_best, grid_best, tau_best = mejor["binarizacion"], mejor["quitar_cuadricula"], mejor["tau"]
    print(
        f"[DEV BEST] bin={bina_best} | grid={grid_best} | tau={tau_best} | "
        f"J={mejor['J']} (E={mejor['E']}, R={mejor['R']}) | forced={mejor['forced_acc']:.3f} | hdr={mejor['header_true_rate']:.3f}"
    )

    base_best = cache_dev[(bina_best, grid_best)]
    filas_sens = []
    for wu in GRID_WU:
        for wm in GRID_WM:
            m = evaluar_desde_cache(base_best, tau_best, (1.0, 1.0, wu, wm), dens_min)
            filas_sens.append({
                "w_a": 1.0, "w_h": 1.0, "w_u": wu, "w_m": wm,
                "J": m["J"], "E": m["E"], "R": m["R"],
                "forced_acc": round(m["forced_acc"], 4), "half_turn_errors_forced": m["half_turn_errors_forced"],
            })
    guardar_csv(args.out / "dev_weight_sensitivity.csv", filas_sens,
                ["w_a", "w_h", "w_u", "w_m", "J", "E", "R", "forced_acc", "half_turn_errors_forced"])

    filas_abl = []
    for nombre, w_vec in (
        ("full", (1.0, 1.0, 0.5, 0.25)),
        ("no_header_h0", (1.0, 0.0, 0.5, 0.25)),
        ("no_vertical_u0", (1.0, 1.0, 0.0, 0.25)),
        ("no_lateral_m0", (1.0, 1.0, 0.5, 0.0)),
    ):
        m = evaluar_desde_cache(base_best, tau_best, w_vec, dens_min)
        filas_abl.append({
            "variante": nombre, "J": m["J"], "E": m["E"], "R": m["R"],
            "coverage": round(m["coverage"], 4),
            "accepted_acc": "" if m["accepted_acc"] is None else round(m["accepted_acc"], 4),
            "forced_acc": round(m["forced_acc"], 4),
            "axis_acc": round(m["axis_acc"], 4),
            "half_turn_errors_forced": m["half_turn_errors_forced"],
        })
    guardar_csv(args.out / "dev_ablations.csv", filas_abl,
                ["variante", "J", "E", "R", "coverage", "accepted_acc", "forced_acc", "axis_acc", "half_turn_errors_forced"])

    preds_test, m_full = evaluar_config(mod, test_items, bina_best, grid_best, args.l_max, tau_best, pesos_base, margen_analisis)
    m_unchanged = calcular_metricas([{"id_pagina": it["id_pagina"], "r_true": it["r_true"], "r_forzado": 0, "aceptado": True, "r_aplicado": 0} for it in test_items])
    m_axis = evaluar_desde_cache(preds_test, 0.0, (1.0, 0.0, 0.0, 0.0), dens_min)
    m_no_header = evaluar_desde_cache(preds_test, tau_best, (1.0, 0.0, 0.5, 0.25), dens_min)
    _, m_raw_ref = evaluar_config(mod, test_items, bina_best, grid_best, args.l_max, tau_best, pesos_base, 0.0, usar_raw_directo=True)

    guardar_csv(
        args.out / "test_predictions_full.csv",
        [
            {
                "id_pagina": p["id_pagina"], "q_input": p["q_input"], "r_true": p["r_true"],
                "detectado": p["detectado"], "r_forzado": p["r_forzado"], "delta_rot": p["delta_rot"],
                "aceptado": p["aceptado"], "r_aplicado": p["r_aplicado"], "motivo": p["motivo"],
                "margen": round(p["margen"], 4), "densidad": round(p["densidad"], 5),
                "a0": round(p["a0"], 3), "h0": int(p["h0"]), "h90": int(p["h90"]),
                "u0": round(p["u0"], 3), "m0": round(p["m0"], 3),
                "det_ms": round(p["det_ms"], 2), "core_ms": round(p["tiempos_ms"]["total"], 2),
                "e2e_ms": round(p["det_ms"] + p["tiempos_ms"]["total"], 2),
            }
            for p in preds_test
        ],
        ["id_pagina", "q_input", "r_true", "detectado", "r_forzado", "delta_rot",
         "aceptado", "r_aplicado", "motivo", "margen", "densidad",
         "a0", "h0", "h90", "u0", "m0", "det_ms", "core_ms", "e2e_ms"],
    )

    filas_lat = []
    todos = dev_items + test_items
    for lmax in OPCIONES_LMAX:
        preds_l, _ = evaluar_config(mod, todos, bina_best, grid_best, lmax, tau_best, pesos_base, margen_analisis)
        for etapa in ("reescalado", "binarizacion", "cuadricula", "scoring", "total"):
            vals = np.array([p["tiempos_ms"][etapa] for p in preds_l], dtype=np.float64)
            filas_lat.append({
                "l_max": lmax, "etapa": etapa if etapa != "total" else "total_core",
                "mediana_ms": round(float(np.median(vals)), 2),
                "p95_ms": round(float(np.percentile(vals, 95)), 2),
            })
        if args.modo_pipeline == "realtime":
            det_vals = np.array([p["det_ms"] for p in preds_l], dtype=np.float64)
            e2e_vals = np.array([p["det_ms"] + p["tiempos_ms"]["total"] for p in preds_l], dtype=np.float64)
            for nombre_et, vals in (("deteccion_y_warp", det_vals), ("total_e2e", e2e_vals)):
                filas_lat.append({
                    "l_max": lmax, "etapa": nombre_et,
                    "mediana_ms": round(float(np.median(vals)), 2),
                    "p95_ms": round(float(np.percentile(vals, 95)), 2),
                })
    guardar_csv(args.out / "latency_breakdown.csv", filas_lat, ["l_max", "etapa", "mediana_ms", "p95_ms"])

    calidad_resumen = {}
    if not args.skip_quality:
        reg_cal, calidad_resumen = evaluar_calidad_visual_y_fino(mod, imgs_raw, filas)
        if reg_cal:
            guardar_csv(args.out / "quality_metrics.csv", reg_cal, list(reg_cal[0].keys()))
            print(
                f"[CALIDAD] skew_MAE={calidad_resumen['fine_skew_mae_deg']} deg | "
                f"bg_std {calidad_resumen['bg_std_orig_med']}->{calidad_resumen['bg_std_suave_med']} | "
                f"nitidez x{calidad_resumen['nitidez_ratio_med']} | "
                f"chroma {calidad_resumen['chroma_orig_med']}->{calidad_resumen['chroma_suave_med']}"
            )

    resumen = {
        "entorno": info_entorno(),
        "alertas_diagnostico": alertas_flat,
        "config_evaluacion": {
            "modo_pipeline": args.modo_pipeline,
            "margen_analisis": margen_analisis,
            "header_v2": args.header_v2,
            "suave_pre": args.suave_pre,
        },
        "config_congelada": {
            "binarizacion": bina_best, "quitar_cuadricula": grid_best,
            "tau": tau_best, "l_max": args.l_max, "pesos": list(pesos_base),
        },
        "test_metrics": {
            "unchanged_baseline": m_unchanged,
            "axis_only_baseline": m_axis,
            "no_header_ablation": m_no_header,
            "raw_direct_reference": m_raw_ref,
            "full_pipeline": m_full,
        },
        "quality_summary": calidad_resumen,
    }
    with (args.out / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False)

    mod.detectar_encabezados = orig_det_hdr
    print(
        f"[TEST FULL] forced={m_full['forced_acc']:.3f} | axis={m_full['axis_acc']:.3f} | "
        f"cov={m_full['coverage']:.3f} | acc_aceptada={m_full['accepted_acc']} | "
        f"E={m_full['E']} | R={m_full['R']} | J={m_full['J']} | hdr={m_full['header_true_rate']:.3f}"
    )


if __name__ == "__main__":
    main()
