from contextlib import contextmanager, suppress
from datetime import datetime
import os
from pathlib import Path
import time
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image, ImageOps

MAX_CAMARAS, DURACION_ESCANEO, INTERVALO_CAPTURA, INTERVALO_PRED_VIVO = 8, 4, 0.4, 0.12
AREA_MINIMA, CARPETA_SALIDA = 0.012, Path("output")
MAX_ANGULO_FINO, UMBRAL_ANGULO_FINO, CONFIRMACION_FRAMES, MARGEN_ANALISIS_VIVO = 15.0, 0.6, 3, 0.04
LADO_MIN_PDF, MAX_ESCALA_PDF = 1600, 1.8
RESOLUCIONES_MJPG = [(1920, 1080), (1280, 960), (1280, 720), (960, 720), (640, 480)]
RESOLUCIONES_RAW = [(1280, 720), (960, 720), (640, 480)]
PESOS_DEFAULT, DENSIDAD_TINTA_MIN, OBJETIVO_LATENCIA_MS = (1.00, 1.00, 0.50, 0.25), 0.002, 100.0
OPCIONES_TAU, OPCIONES_LMAX = (0.0, 0.1, 0.2, 0.4, 0.8, 1.6), (600, 900, 1200)
_K3, _K5, _K7, _K9 = (cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)) for k in (3, 5, 7, 9))
botones_activos, accion_clic = [], None

@contextmanager
def _silenciar_cv2():
    prev = None
    if hasattr(cv2, "getLogLevel") and hasattr(cv2, "setLogLevel"):
        try:
            prev = cv2.getLogLevel()
            cv2.setLogLevel(0)
        except Exception:
            prev = None
    try:
        yield
    finally:
        if prev is not None and hasattr(cv2, "setLogLevel"):
            with suppress(Exception):
                cv2.setLogLevel(prev)

def _recortar_margen(img, frac, min_lado=0):
    h, w = img.shape[:2]
    if frac <= 0.0 or min(h, w) <= min_lado: return img
    my, mx = int(h * frac), int(w * frac)
    return img[my:h - my, mx:w - mx]

def _escalar_max(img, max_lado, interp=cv2.INTER_LINEAR, redondear=False, minimo=1):
    h, w = img.shape[:2]
    escala = min(1.0, max_lado / float(max(h, w)))
    if escala >= 1.0: return img, 1.0
    fn = (lambda v: int(round(v))) if redondear else int
    tam = (max(minimo, fn(w * escala)), max(minimo, fn(h * escala)))
    return cv2.resize(img, tam, interpolation=interp), escala

def _a_gris(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img

def _leer_frame_seguro(cam, descartar=0):
    if cam is None or not cam.isOpened(): return False, None
    with suppress(cv2.error):
        for _ in range(descartar):
            cam.grab()
        ok, frame = cam.read()
        if ok and frame is not None and frame.size > 0: return True, frame
    return False, None

def _backends_preferidos():
    return (("DSHOW", cv2.CAP_DSHOW), ("MSMF", cv2.CAP_MSMF)) if os.name == "nt" else (("DEFAULT", cv2.CAP_ANY),)

def _configurar_baja_latencia(cam):
    for prop, val in ((cv2.CAP_PROP_BUFFERSIZE, 1), (cv2.CAP_PROP_FPS, 30)):
        with suppress(cv2.error):
            cam.set(prop, val)

def _reabrir(indice, backend, baja_lat=True):
    try:
        cam = cv2.VideoCapture(indice, backend)
    except cv2.error:
        return None, None
    if not cam.isOpened():
        cam.release()
        return None, None
    if baja_lat:
        _configurar_baja_latencia(cam)
    ok, frame = _leer_frame_seguro(cam)
    if not ok:
        cam.release()
        return None, None
    return cam, frame

def detectar_camaras_disponibles(max_camaras=MAX_CAMARAS):
    disponibles, fallos = [], 0
    with _silenciar_cv2():
        for indice in range(max_camaras):
            encontrada = False
            for _, backend in _backends_preferidos():
                cam, frame = _reabrir(indice, backend, baja_lat=False)
                if cam is not None:
                    disponibles.append((indice, frame.shape[1], frame.shape[0]))
                    cam.release()
                    fallos, encontrada = 0, True
                    break
            fallos += not encontrada
            if disponibles and fallos >= 3: break
    return disponibles

def seleccionar_camara(indice_actual=None, max_camaras=MAX_CAMARAS):
    print("[INFO] Buscando camaras disponibles...")
    try:
        import tkinter as tk
    except Exception as error:
        print(f"[AVISO] No se pudo abrir el selector grafico ({error}).")
        camaras = detectar_camaras_disponibles(max_camaras)
        return camaras[0][0] if camaras else 0

    sel = {"indice": None}
    camaras_actuales = []
    raiz = tk.Tk()
    raiz.title("Seleccionar camara")
    raiz.resizable(False, False)
    raiz.attributes("-topmost", True)

    marco = tk.Frame(raiz, padx=16, pady=14)
    marco.pack(fill="both", expand=True)
    tk.Label(marco, text="Elige una camara disponible (por numeracion):", font=("Segoe UI", 10, "bold")).pack(anchor="w")
    info = tk.Label(marco, text="", font=("Segoe UI", 9), fg="#555555")
    info.pack(anchor="w", pady=(2, 8))
    lista = tk.Listbox(marco, width=38, height=7, font=("Segoe UI", 10), exportselection=False)
    lista.pack(fill="both", expand=True)
    fila = tk.Frame(marco, pady=10)
    fila.pack(fill="x")

    def cargar():
        nonlocal camaras_actuales
        info.config(text="Escaneando camaras...", fg="#555555")
        raiz.update_idletasks()
        camaras_actuales = detectar_camaras_disponibles(max_camaras)
        lista.delete(0, tk.END)
        if not camaras_actuales:
            info.config(text="No se detecto ninguna camara. Conecta una y pulsa Actualizar.", fg="#b00020")
            btn_usar.config(state="disabled")
            return
        for idx, w, h in camaras_actuales:
            lista.insert(tk.END, f"  {idx}  -  Camara {idx}  ({w}x{h})")
        pre = next((p for p, (idx, _, _) in enumerate(camaras_actuales) if idx == indice_actual), 0)
        lista.selection_set(pre)
        lista.activate(pre)
        lista.focus_set()
        info.config(text=f"{len(camaras_actuales)} camara(s) encontrada(s). Doble clic o 'Usar camara'.", fg="#1b5e20")
        btn_usar.config(state="normal")

    def confirmar(evento=None):
        elegida = lista.curselection()
        if elegida and camaras_actuales:
            sel["indice"] = camaras_actuales[elegida[0]][0]
            raiz.destroy()

    def cancelar():
        sel["indice"] = None
        raiz.destroy()

    btn_usar = tk.Button(fila, text="Usar camara", command=confirmar, bg="#1e8e3e", fg="white", width=13)
    btn_usar.pack(side="left")
    tk.Button(fila, text="Actualizar", command=cargar, width=11).pack(side="left", padx=8)
    tk.Button(fila, text="Cancelar", command=cancelar, width=10).pack(side="right")

    lista.bind("<Double-Button-1>", confirmar)
    raiz.bind("<Return>", confirmar)
    raiz.bind("<Escape>", lambda e: cancelar())
    raiz.protocol("WM_DELETE_WINDOW", cancelar)

    cargar()
    raiz.update_idletasks()
    x_pos = max(0, (raiz.winfo_screenwidth() - raiz.winfo_width()) // 2)
    y_pos = max(0, (raiz.winfo_screenheight() - raiz.winfo_height()) // 2)
    raiz.geometry(f"+{x_pos}+{y_pos}")
    raiz.mainloop()
    return sel["indice"]

def _probar_resolucion(cam, ancho, alto):
    try:
        cam.set(cv2.CAP_PROP_FRAME_WIDTH, ancho)
        cam.set(cv2.CAP_PROP_FRAME_HEIGHT, alto)
    except cv2.error:
        return None
    ok, frame = _leer_frame_seguro(cam, descartar=1)
    return (frame.shape[1], frame.shape[0]) if ok else None

def _buscar_resolucion_optima(cam, w_ini, h_ini, resoluciones):
    es_vertical = h_ini > w_ini
    area_obj = resoluciones[0][0] * resoluciones[0][1]
    area_max = max(rw * rh for rw, rh in resoluciones)
    mejor = mejor_req = actual = (w_ini, h_ini)
    mejor_diff = abs(w_ini * h_ini - area_obj)

    candidatas = [p for rw, rh in resoluciones for p in (((rh, rw), (rw, rh)) if es_vertical else ((rw, rh),))]
    for rw, rh in candidatas:
        res = _probar_resolucion(cam, rw, rh)
        if res is None: continue
        actual = res
        aw, ah = res
        if (aw, ah) == (rw, rh): return aw, ah
        if aw * ah <= area_max:
            diff = abs(aw * ah - area_obj)
            if diff < mejor_diff:
                mejor, mejor_diff, mejor_req = res, diff, (rw, rh)

    if actual != mejor:
        res_final = _probar_resolucion(cam, *mejor_req)
        if res_final is not None: return res_final
    return actual

def _intentar_abrir_backend(indice, backend):
    perfiles = (("MJPG", RESOLUCIONES_MJPG, True), ("por defecto", RESOLUCIONES_RAW, True), ("nativa", None, False))
    for codec, resoluciones, baja_lat in perfiles:
        cam, frame = _reabrir(indice, backend, baja_lat)
        if cam is None: return None
        if codec == "MJPG":
            ok_m = False
            with suppress(cv2.error):
                cam.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                ok_m, frame = _leer_frame_seguro(cam, descartar=1)
            if not ok_m:
                cam.release()
                continue
        if resoluciones:
            _buscar_resolucion_optima(cam, frame.shape[1], frame.shape[0], resoluciones)
            if codec == "MJPG":
                _configurar_baja_latencia(cam)
            ok_chk, frame = _leer_frame_seguro(cam, descartar=1)
            if not ok_chk:
                cam.release()
                continue
        return cam, frame.shape[1], frame.shape[0], codec
    return None

def abrir_camara(indice):
    print(f"[INFO] Abriendo camara {indice}...")
    with _silenciar_cv2():
        for nombre, backend in _backends_preferidos():
            resultado = _intentar_abrir_backend(indice, backend)
            if resultado is not None:
                cam, w, h, codec = resultado
                print(f"[INFO] Camara {indice} abierta ({nombre}) | Resolucion: {w}x{h} px (codec {codec})")
                return cam
    return None

def ordenar_esquinas(puntos):
    pts = np.asarray(puntos, dtype="float32").reshape(4, 2)
    suma, resta = pts.sum(axis=1), np.diff(pts, axis=1)
    return np.array([pts[np.argmin(suma)], pts[np.argmin(resta)], pts[np.argmax(suma)], pts[np.argmax(resta)]], dtype="float32")

def angulos_validos(quad, min_ang=45.0, max_ang=135.0):
    v1, v2 = np.roll(quad, 1, axis=0) - quad, np.roll(quad, -1, axis=0) - quad
    n1, n2 = np.hypot(v1[:, 0], v1[:, 1]), np.hypot(v2[:, 0], v2[:, 1])
    if np.any((n1 < 1e-3) | (n2 < 1e-3)): return False
    angs = np.degrees(np.arccos(np.clip(np.sum(v1 * v2, axis=1) / (n1 * n2), -1.0, 1.0)))
    return bool(np.all((angs >= min_ang) & (angs <= max_ang)))

def contorno_a_cuadrilatero(contorno, permitir_minrect=False):
    area_c = cv2.contourArea(contorno)
    if area_c <= 0: return None
    hull = cv2.convexHull(contorno)
    if cv2.contourArea(hull) <= 0: return None

    peri = cv2.arcLength(hull, True)
    candidatos = [(cv2.approxPolyDP(hull, eps * peri, True), 0.78) for eps in (0.02, 0.03, 0.04, 0.05)]
    if permitir_minrect:
        candidatos.append((cv2.boxPoints(cv2.minAreaRect(hull)), 0.80))

    for pts, min_sol in candidatos:
        if len(pts) != 4: continue
        quad = ordenar_esquinas(pts)
        area_q = cv2.contourArea(quad)
        solidez = area_c / area_q if area_q > 0 else 0.0
        if solidez >= min_sol and angulos_validos(quad):
            return quad, float(min(1.0, solidez))
    return None

def puntuar_candidato(quad, solidez, s_ch, v_ch, bordes, h, w):
    ratio_area = cv2.contourArea(quad) / float(h * w)
    if not (AREA_MINIMA <= ratio_area <= 0.94): return -1.0

    qx, qy = quad[:, 0], quad[:, 1]
    tocados = sum(int(m.sum()) >= 2 for m in (qx <= 3, qx >= w - 4, qy <= 3, qy >= h - 4))
    if tocados >= 3 and ratio_area > 0.82: return -1.0

    tl, tr, br, bl = quad
    lado_a = 0.5 * (float(np.linalg.norm(br - bl)) + float(np.linalg.norm(tr - tl)))
    lado_b = 0.5 * (float(np.linalg.norm(tr - br)) + float(np.linalg.norm(tl - bl)))
    if min(lado_a, lado_b) < 22.0: return -1.0
    relacion = max(lado_a, lado_b) / min(lado_a, lado_b)
    if not (1.00 <= relacion <= 2.30): return -1.0

    x0, y0 = max(0, int(np.floor(qx.min())) - 8), max(0, int(np.floor(qy.min())) - 8)
    x1, y1 = min(w, int(np.ceil(qx.max())) + 9), min(h, int(np.ceil(qy.max())) + 9)
    rw, rh = x1 - x0, y1 - y0
    if rw < 10 or rh < 10: return -1.0

    q_loc = np.round(quad - np.array([x0, y0], dtype=np.float32)).astype(np.int32)
    mask = np.zeros((rh, rw), dtype=np.uint8)
    cv2.fillConvexPoly(mask, q_loc, 255)
    mask_in = cv2.erode(mask, _K3 if min(rw, rh) < 42 else _K5)
    if cv2.countNonZero(mask_in) < 40:
        mask_in = mask

    v_roi, s_roi = v_ch[y0:y1, x0:x1], s_ch[y0:y1, x0:x1]
    v_mean, v_std_arr = cv2.meanStdDev(v_roi, mask=mask_in)
    v_in, v_std = float(v_mean[0, 0]), float(v_std_arr[0, 0])
    s_in = float(cv2.mean(s_roi, mask=mask_in)[0])
    if v_in < 60.0 or s_in > 130.0: return -1.0

    anillo = cv2.subtract(cv2.dilate(mask, _K9), cv2.dilate(mask, _K3))
    contraste = 0.0
    if cv2.countNonZero(anillo) >= 25:
        dv = (v_in - float(cv2.mean(v_roi, mask=anillo)[0])) / 255.0
        ds = (float(cv2.mean(s_roi, mask=anillo)[0]) - s_in) / 255.0
        if dv < -0.10 and ds < 0.05: return -1.0
        contraste = max(0.0, dv) + 0.5 * max(0.0, ds)

    borde_mask = np.zeros((rh, rw), dtype=np.uint8)
    cv2.polylines(borde_mask, [q_loc], True, 255, 2)
    total_borde = cv2.countNonZero(borde_mask)
    soporte = cv2.countNonZero(cv2.bitwise_and(borde_mask, bordes[y0:y1, x0:x1])) / float(total_borde) if total_borde > 0 else 0.0

    return (
        2.2 * min(1.0, contraste * 2.2) + 1.4 * max(0.0, 1.0 - s_in / 130.0)
        + min(1.0, max(0.0, (v_in - 55.0) / 150.0)) + max(0.0, 1.0 - max(0.0, v_std - 20.0) / 60.0)
        + soporte + 0.8 * max(0.0, 1.0 - abs(relacion - 1.38) / 0.90)
        + 0.8 * min(1.0, max(0.0, (solidez - 0.72) / 0.28)) + 0.6 * min(1.0, ratio_area / 0.30)
    )

def buscar_hoja(frame_vista, lado_proc=480):
    peq, escala = _escalar_max(frame_vista, lado_proc)
    h, w = peq.shape[:2]
    area_min_px = h * w * AREA_MINIMA
    gris, hsv = cv2.cvtColor(peq, cv2.COLOR_BGR2GRAY), cv2.cvtColor(peq, cv2.COLOR_BGR2HSV)
    s_ch, v_ch = hsv[:, :, 1], hsv[:, :, 2]

    otsu = cv2.threshold(cv2.GaussianBlur(v_ch, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    m_otsu = cv2.morphologyEx(cv2.bitwise_and(otsu, cv2.inRange(s_ch, 0, 115)), cv2.MORPH_CLOSE, _K5)
    m_bordes = cv2.dilate(cv2.Canny(cv2.GaussianBlur(cv2.morphologyEx(gris, cv2.MORPH_CLOSE, _K5), (5, 5), 0), 25, 85), _K3)
    m_papel = cv2.morphologyEx(cv2.inRange(hsv, (0, 0, 75), (180, 95, 255)), cv2.MORPH_CLOSE, _K5)

    mejor_score, mejor_quad = 3.4, None
    for mascara, modo_retr, max_cont, permitir_minrect in (
        (m_otsu, cv2.RETR_EXTERNAL, 6, True),
        (m_papel, cv2.RETR_EXTERNAL, 6, True),
        (m_bordes, cv2.RETR_LIST, 8, False),
    ):
        contornos = sorted(cv2.findContours(mascara, modo_retr, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea, reverse=True)
        for c in contornos[:max_cont]:
            if cv2.contourArea(c) < area_min_px: break
            res_q = contorno_a_cuadrilatero(c, permitir_minrect)
            if res_q is None: continue
            quad, solidez = res_q
            score = puntuar_candidato(quad, solidez, s_ch, v_ch, m_bordes, h, w)
            if score > mejor_score:
                mejor_score, mejor_quad = score, quad
    return None if mejor_quad is None else (mejor_quad / escala).astype("float32")

def suavizar_esquinas(actuales, nuevas, alpha=0.45, max_salto=80.0):
    if actuales is None or float(np.mean(np.linalg.norm(nuevas - actuales, axis=1))) > max_salto:
        return nuevas.astype("float32")
    return (alpha * nuevas + (1.0 - alpha) * actuales).astype("float32")

def cargar_imagen_con_exif(ruta):
    with Image.open(ruta) as img:
        return cv2.cvtColor(np.array(ImageOps.exif_transpose(img).convert("RGB")), cv2.COLOR_RGB2BGR)

def aplanar_hoja(frame, esquinas, margen_interno=0.0, interpolacion=cv2.INTER_LINEAR, lado_min=0, max_escala=1.0):
    rect = ordenar_esquinas(esquinas)
    p0, p1, p2, p3 = rect
    ancho_base = max(float(np.linalg.norm(p1 - p0)), float(np.linalg.norm(p2 - p3)))
    alto_base = max(float(np.linalg.norm(p3 - p0)), float(np.linalg.norm(p2 - p1)))
    lado_mayor = max(ancho_base, alto_base)
    escala = min(float(max_escala), float(lado_min) / lado_mayor) if lado_min > 0 and 0.0 < lado_mayor < lado_min else 1.0
    ancho, alto = max(1, int(round(ancho_base * escala))), max(1, int(round(alto_base * escala)))
    destino = np.array([[0, 0], [ancho - 1, 0], [ancho - 1, alto - 1], [0, alto - 1]], dtype="float32")
    hoja = cv2.warpPerspective(frame, cv2.getPerspectiveTransform(rect, destino), (ancho, alto), flags=interpolacion)
    return _recortar_margen(hoja, margen_interno, 80)

def rotar_horario(imagen, grados):
    codigo = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(int(grados) % 360)
    return cv2.rotate(imagen, codigo) if codigo is not None else imagen

def estimar_inclinacion_fina(hoja_bgr, max_angulo=MAX_ANGULO_FINO, lado_proc=420):
    if min(hoja_bgr.shape[:2]) < 60: return 0.0
    roi = _recortar_margen(hoja_bgr, 0.05)
    if min(roi.shape[:2]) < 40: return 0.0
    peq, _ = _escalar_max(roi, lado_proc)
    bordes = cv2.Canny(cv2.GaussianBlur(_a_gris(peq), (3, 3), 0), 35, 110)
    min_len = max(24, int(min(peq.shape[:2]) * 0.16))
    lineas = cv2.HoughLinesP(bordes, 1, np.pi / 180.0, 40, minLineLength=min_len, maxLineGap=8)
    if lineas is None: return 0.0
    pts = lineas.reshape(-1, 4)
    angs = ((np.degrees(np.arctan2(pts[:, 3] - pts[:, 1], pts[:, 2] - pts[:, 0])) + 45.0) % 90.0) - 45.0
    validos = angs[np.abs(angs) <= max_angulo]
    if validos.size < 4: return 0.0
    mediana = float(np.median(validos))
    return mediana if abs(mediana) >= UMBRAL_ANGULO_FINO else 0.0

def aplicar_inclinacion_fina(hoja_bgr, angulo, interpolacion=cv2.INTER_LINEAR):
    if abs(angulo) < UMBRAL_ANGULO_FINO: return hoja_bgr
    h, w = hoja_bgr.shape[:2]
    rot_m = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angulo, 1.0)
    return cv2.warpAffine(hoja_bgr, rot_m, (w, h), flags=interpolacion, borderMode=cv2.BORDER_REPLICATE)

def mejorar_calidad_documento(imagen_bgr, modo="SUAVE"):
    if modo != "SUAVE" or imagen_bgr.ndim != 3 or min(imagen_bgr.shape[:2]) < 32:
        return imagen_bgr.copy()
    h, w = imagen_bgr.shape[:2]
    lab = cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_mini, a_mini, b_mini = cv2.split(_escalar_max(lab, 160.0, cv2.INTER_AREA, redondear=True, minimo=8)[0])
    mask_papel = l_mini >= float(np.percentile(l_mini, 70))

    def ajustar_croma(ch, mini):
        delta = float(np.median(mini[mask_papel])) - 128.0
        return np.clip(ch.astype(np.float32) - 0.65 * delta, 0.0, 255.0).astype(np.uint8) if abs(delta) < 35.0 else ch

    sigma_bg = max(5.0, float(min(l_mini.shape[:2])) * 0.08)
    bg_mini = cv2.GaussianBlur(cv2.morphologyEx(l_mini, cv2.MORPH_CLOSE, _K7), (0, 0), sigmaX=sigma_bg)
    bg = cv2.resize(bg_mini, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    l_f = l_ch.astype(np.float32)
    l_eq = np.clip(0.70 * np.clip((l_f / np.maximum(bg, 20.0)) * 246.0, 0.0, 255.0) + 0.30 * l_f, 0.0, 255.0).astype(np.uint8)
    l_den = cv2.bilateralFilter(l_eq, 5, 12, 12)
    l_out = cv2.addWeighted(l_den, 1.45, cv2.GaussianBlur(l_den, (0, 0), sigmaX=1.2), -0.45, 0)
    return cv2.cvtColor(cv2.merge((l_out, ajustar_croma(a_ch, a_mini), ajustar_croma(b_ch, b_mini))), cv2.COLOR_LAB2BGR)

def binarizar_otsu(gris):
    return cv2.threshold(gris, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]

def binarizar_sauvola(gris, ventana=41, k=0.2, r_dinamico=128.0):
    gris_f = gris.astype(np.float64)
    media = cv2.boxFilter(gris_f, -1, (ventana, ventana), normalize=True)
    media_cuad = cv2.boxFilter(gris_f * gris_f, -1, (ventana, ventana), normalize=True)
    desv = np.sqrt(np.maximum(media_cuad - media * media, 0.0))
    return (gris_f < media * (1.0 + k * ((desv / r_dinamico) - 1.0))).astype(np.uint8) * 255

def _indices_bandas_periodicas(indices_activos, min_lineas=4, tolerancia=0.20):
    if indices_activos.size == 0: return np.empty(0, dtype=np.int32)
    bandas = np.split(indices_activos, np.where(np.diff(indices_activos) > 1)[0] + 1)
    n = len(bandas)
    if n < min_lineas: return np.empty(0, dtype=np.int32)

    espaciados = np.diff(np.array([0.5 * (b[0] + b[-1]) for b in bandas], dtype=np.float64))
    marcadas = np.zeros(n, dtype=bool)
    ratio_max = (1.0 + tolerancia) / (1.0 - tolerancia)
    for i in range(n - min_lineas + 1):
        mejor_fin = -1
        for j in range(i + min_lineas - 1, n):
            seg = espaciados[i:j]
            s_min = float(seg.min())
            if s_min <= 0.0 or float(seg.max()) > ratio_max * s_min: break
            med = float(np.median(seg))
            if np.all(np.abs(seg - med) <= tolerancia * med):
                mejor_fin = j
        if mejor_fin != -1:
            marcadas[i:mejor_fin + 1] = True
    return np.concatenate([bandas[k] for k in range(n) if marcadas[k]]).astype(np.int32) if np.any(marcadas) else np.empty(0, dtype=np.int32)

def suprimir_cuadricula_periodica(mascara_orig, min_lineas=4, tolerancia=0.20):
    h, w = mascara_orig.shape[:2]
    mascara_tinta = mascara_orig.copy()
    for axis, ksize in ((1, (max(3, w // 4), 1)), (0, (1, max(3, h // 4)))):
        abierta = cv2.morphologyEx(mascara_orig, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, ksize))
        idx = _indices_bandas_periodicas(np.flatnonzero(abierta.any(axis=axis)), min_lineas, tolerancia)
        if idx.size > 0:
            sl = (idx, slice(None)) if axis == 1 else (slice(None), idx)
            mascara_tinta[sl] = cv2.bitwise_and(mascara_tinta[sl], cv2.bitwise_not(abierta[sl]))
    return mascara_tinta

def detectar_encabezados(mascara_orig):
    cerrada = cv2.morphologyEx(mascara_orig, cv2.MORPH_CLOSE, _K3)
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

def contraste_norm(x, y):
    denom = float(x) + float(y)
    return 0.0 if denom == 0.0 else (float(x) - float(y)) / denom

def predecir_orientacion(
    hoja_bgr, binarizacion="sauvola", quitar_cuadricula=False, l_max=1200,
    tau=0.8, pesos=PESOS_DEFAULT, usar_encabezado=True, margen_analisis=0.0, devolver_mascaras=False,
):
    t0 = time.perf_counter()
    gris = _a_gris(hoja_bgr)
    if l_max is not None:
        gris, _ = _escalar_max(gris, l_max, cv2.INTER_AREA, redondear=True)
    t1 = time.perf_counter()

    metodo = binarizacion.lower()
    if metodo == "otsu":
        mascara_orig = binarizar_otsu(gris)
    elif metodo == "sauvola":
        mascara_orig = binarizar_sauvola(gris, 41, 0.2, 128.0)
    else:
        raise ValueError(f"Metodo de binarizacion no soportado: {binarizacion}")
    t2 = time.perf_counter()

    mascara_tinta = suprimir_cuadricula_periodica(mascara_orig) if quitar_cuadricula else mascara_orig
    t3 = time.perf_counter()

    roi_tinta = _recortar_margen(mascara_tinta, margen_analisis, 100)
    h, w = roi_tinta.shape[:2]
    bin_01 = roi_tinta > 0
    conteo_filas, conteo_cols = bin_01.sum(axis=1, dtype=np.int64), bin_01.sum(axis=0, dtype=np.int64)
    densidad = int(conteo_filas.sum()) / float(h * w) if h * w > 0 else 0.0

    mh, mw = h // 2, w // 2
    a0 = contraste_norm(float(np.var(conteo_filas.astype(np.float64) / float(max(1, w)))),
                        float(np.var(conteo_cols.astype(np.float64) / float(max(1, h)))))
    u0 = contraste_norm(int(conteo_filas[:mh].sum()), int(conteo_filas[h - mh:].sum()))
    m0 = contraste_norm(int(conteo_cols[:mw].sum()), int(conteo_cols[w - mw:].sum()))
    i_top, i_bottom, i_left, i_right = detectar_encabezados(mascara_orig) if usar_encabezado else (0, 0, 0, 0)
    h0_cue, h90_cue = float(i_top - i_bottom), float(i_left - i_right)

    pistas = {0: (a0, h0_cue, u0, m0), 90: (-a0, h90_cue, m0, -u0), 180: (a0, -h0_cue, -u0, -m0), 270: (-a0, -h90_cue, -m0, u0)}
    wa, wh, wu, wm = pesos
    scores = {r: wa * a + wh * hc + wu * u + wm * m for r, (a, hc, u, m) in pistas.items()}
    ordenados = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    r_forzado, s_mejor = ordenados[0]
    margen = float(s_mejor - ordenados[1][1])

    if densidad < DENSIDAD_TINTA_MIN:
        aceptado, motivo = False, "tinta_insuficiente"
    elif margen <= 1e-12:
        aceptado, motivo = False, "empate"
    elif margen <= tau:
        aceptado, motivo = False, "margen_bajo"
    else:
        aceptado, motivo = True, "aceptado"
    t4 = time.perf_counter()

    resultado = {
        "r_forzado": r_forzado, "r_aplicado": r_forzado if aceptado else 0,
        "aceptado": aceptado, "motivo": motivo, "score_mejor": float(s_mejor),
        "margen": margen, "densidad": densidad, "scores": scores, "pistas": pistas,
        "tamano_analisis": (w, h),
        "tiempos_ms": {
            "reescalado": (t1 - t0) * 1000.0, "binarizacion": (t2 - t1) * 1000.0,
            "cuadricula": (t3 - t2) * 1000.0, "scoring": (t4 - t3) * 1000.0, "total": (t4 - t0) * 1000.0,
        },
    }
    if devolver_mascaras:
        resultado.update(mascara_orig=mascara_orig, mascara_tinta=mascara_tinta)
    return resultado

def calcular_nitidez(imagen):
    return float(cv2.Laplacian(_a_gris(_recortar_margen(imagen, 0.08, 80)), cv2.CV_64F).var())

def _calcular_dpi_pdf(imagenes_bgr):
    lista = imagenes_bgr if isinstance(imagenes_bgr, (list, tuple)) else [imagenes_bgr]
    lados = [min(img.shape[:2]) for img in lista if img is not None]
    return float(np.clip(float(np.median(lados)) / 8.27, 150.0, 300.0)) if lados else 200.0

def pedir_nombre_pdf(nombre_sugerido):
    CARPETA_SALIDA.mkdir(parents=True, exist_ok=True)
    try:
        import tkinter as tk
        from tkinter import filedialog
        raiz = tk.Tk()
        raiz.withdraw()
        raiz.attributes("-topmost", True)
        raiz.update()
        ruta_str = filedialog.asksaveasfilename(
            parent=raiz, title="Guardar documento PDF", initialdir=str(CARPETA_SALIDA.resolve()),
            initialfile=nombre_sugerido, defaultextension=".pdf", filetypes=[("Archivo PDF", "*.pdf")],
        )
        raiz.destroy()
        if not ruta_str: return None
        ruta = Path(ruta_str)
        return ruta if ruta.suffix.lower() == ".pdf" else ruta.with_suffix(".pdf")
    except Exception as error:
        print(f"[AVISO] No se pudo abrir la ventana de guardado ({error}).")
        print(f"[AVISO] Se usara el nombre por defecto: {nombre_sugerido}")
        return CARPETA_SALIDA / nombre_sugerido

def _guardar_pdf(imagenes_bgr, sugerido, ruta=None):
    if ruta is None:
        ruta = pedir_nombre_pdf(sugerido)
        if ruta is None: return None
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    paginas = [Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)) for img in imagenes_bgr]
    extra = {"save_all": True, "append_images": paginas[1:]} if len(paginas) > 1 else {}
    paginas[0].save(ruta, "PDF", resolution=_calcular_dpi_pdf(imagenes_bgr), quality=98, subsampling=0, **extra)
    return ruta

def guardar_pdf_unico(imagen_bgr, ruta=None):
    return _guardar_pdf([imagen_bgr], f"escaneo_unico_{datetime.now():%Y%m%d_%H%M%S}.pdf", ruta)

def guardar_pdf_multiple(imagenes_bgr, ruta=None):
    if not imagenes_bgr: return None
    return _guardar_pdf(imagenes_bgr, f"escaneo_multiple_{len(imagenes_bgr)}pags_{datetime.now():%Y%m%d_%H%M%S}.pdf", ruta)

def ajustar_para_ventana(imagen, max_alto=700, max_ancho=960, min_ancho=0):
    h, w = imagen.shape[:2]
    escala = min(1.0, max_alto / float(h), max_ancho / float(w))
    if min_ancho > 0 and w * escala < min_ancho:
        escala = min(min_ancho / float(w), max_alto / float(h), max_ancho / float(w))
    if abs(escala - 1.0) < 1e-3: return imagen
    interp = cv2.INTER_AREA if escala < 1.0 else cv2.INTER_LINEAR
    return cv2.resize(imagen, (max(1, int(round(w * escala))), max(1, int(round(h * escala)))), interpolation=interp)

def cerrar_ventana_segura(nombre):
    with suppress(cv2.error):
        cv2.destroyWindow(nombre)

def manejar_clic(evento, x, y, flags, param):
    global accion_clic
    if evento == cv2.EVENT_LBUTTONDOWN:
        for accion, x1, y1, x2, y2 in botones_activos:
            if x1 <= x <= x2 and y1 <= y <= y2:
                accion_clic = accion
                break

def dibujar_botones(imagen, definiciones):
    global botones_activos
    botones_activos = []
    ancho_btn = min(275, max(160, imagen.shape[1] - 30))
    y = 15
    for accion, texto, color in definiciones:
        cv2.rectangle(imagen, (15, y), (15 + ancho_btn, y + 38), color, -1)
        cv2.rectangle(imagen, (15, y), (15 + ancho_btn, y + 38), (255, 255, 255), 2)
        cv2.putText(imagen, texto, (27, y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        botones_activos.append((accion, 15, y, 15 + ancho_btn, y + 38))
        y += 46

def dibujar_barra_mensaje(imagen, texto, color_texto=(255, 255, 255), margen_abajo=18):
    h, w = imagen.shape[:2]
    y2 = h - margen_abajo
    cv2.rectangle(imagen, (0, max(0, y2 - 34)), (w, y2), (0, 0, 0), -1)
    cv2.putText(imagen, texto, (12, y2 - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color_texto, 1, cv2.LINE_AA)

def texto_config(cfg):
    grid = "ON" if cfg["quitar_cuadricula"] else "OFF"
    return f"{cfg['modo_orientacion']} | {cfg['binarizacion'].upper()} | G:{grid} | L:{cfg['l_max']} | t:{cfg['tau']:.1f} | PDF:{cfg['mejora_pdf']}"

def dibujar_hud_orientacion(imagen_vista, res, cfg, angulo_fino=0.0, r_mostrar=0):
    lienzo = imagen_vista.copy()
    h, w = lienzo.shape[:2]
    cv2.rectangle(lienzo, (0, h - 52), (w, h), (15, 15, 15), -1)
    if cfg["modo_orientacion"] == "FINO":
        color_dec, linea1 = (80, 230, 80), f"FINO {angulo_fino:+.1f} deg | sin giro 180 | ref 4v:+{res['r_forzado']} d={res['margen']:.2f}"
    elif res["aceptado"]:
        color_dec, linea1 = (80, 230, 80), f"AUTO +{r_mostrar} deg | fino={angulo_fino:+.1f} | d={res['margen']:.2f} | tinta={res['densidad'] * 100:.2f}%"
    else:
        color_dec, linea1 = (0, 200, 255), f"REVISAR ({res['motivo']}) | fino={angulo_fino:+.1f} | cand:+{res['r_forzado']} d={res['margen']:.2f}"
    tm = res["tiempos_ms"]
    color_lat = (80, 230, 80) if tm["total"] < OBJETIVO_LATENCIA_MS else (60, 80, 255)
    linea2 = f"{tm['total']:.1f} ms (e:{tm['reescalado']:.0f} b:{tm['binarizacion']:.0f} g:{tm['cuadricula']:.0f} s:{tm['scoring']:.0f}) | {texto_config(cfg)}"
    cv2.putText(lienzo, linea1, (10, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.44, color_dec, 1, cv2.LINE_AA)
    cv2.putText(lienzo, linea2, (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.39, color_lat, 1, cv2.LINE_AA)
    return lienzo

def procesar_captura_final(frame_hd, esquinas, cfg):
    hoja_analisis = aplanar_hoja(frame_hd, esquinas, interpolacion=cv2.INTER_LINEAR)
    res = predecir_orientacion(
        hoja_analisis, cfg["binarizacion"], cfg["quitar_cuadricula"],
        cfg["l_max"], cfg["tau"], margen_analisis=MARGEN_ANALISIS_VIVO,
    )
    r_usado = res["r_aplicado"] if cfg["modo_orientacion"] == "4_VIAS" else 0
    t_fino0 = time.perf_counter()
    angulo_fino = estimar_inclinacion_fina(rotar_horario(hoja_analisis, r_usado), MAX_ANGULO_FINO)
    t_pdf0 = time.perf_counter()
    hoja_base = aplanar_hoja(frame_hd, esquinas, interpolacion=cv2.INTER_CUBIC, lado_min=LADO_MIN_PDF, max_escala=MAX_ESCALA_PDF)
    hoja_base = aplicar_inclinacion_fina(rotar_horario(hoja_base, r_usado), angulo_fino, cv2.INTER_CUBIC)
    hoja_final = mejorar_calidad_documento(hoja_base, cfg["mejora_pdf"])
    res.update(r_usado=r_usado, angulo_fino=angulo_fino)
    res["tiempos_ms"].update(fino=(t_pdf0 - t_fino0) * 1000.0, pdf=(time.perf_counter() - t_pdf0) * 1000.0)
    return hoja_base, hoja_final, res

def main():
    global accion_clic
    indice_camara = seleccionar_camara()
    if indice_camara is None:
        print("[INFO] Seleccion de camara cancelada. Saliendo.")
        return
    camara = abrir_camara(indice_camara)
    if camara is None:
        print(f"[ERROR] No se pudo abrir la camara {indice_camara}.")
        return

    cv2.namedWindow("Camara")
    cv2.setMouseCallback("Camara", manejar_clic)
    cfg = {"modo_orientacion": "FINO", "binarizacion": "sauvola", "quitar_cuadricula": False, "l_max": 1200, "tau": 0.8, "mejora_pdf": "SUAVE"}
    st = SimpleNamespace(
        estado="MENU", modo="UNICO", inicio=0.0, ultima_cap=0.0, ultima_pred=0.0,
        ultimo_res=None, ultimo_ang=0.0, historial_r=[], r_estable=0, mejor=None, muestras=0,
        esquinas=None, perdidos=0, fallos=0, t_prev=time.perf_counter(), fps=0.0,
        pag_base=None, pag_actual=None, paginas=[], msg=f"Camara {indice_camara} lista. {texto_config(cfg)}",
    )
    print(
        "Atajos: 1=Unico | 2=Multiple | 3=Cambiar camara | c=Capturar ahora | "
        "r=Rotar 90 | f=Voltear 180 | e=PDF Suave/Original | g=Guardar/Agregar | "
        "k=Modo FINO/4_VIAS | b=Sauvola/Otsu | m=Grid | l=L_max | t=tau | q=Salir"
    )

    def mostrar_preview():
        cv2.imshow("Vista previa", ajustar_para_ventana(st.pag_actual, min_ancho=500))

    def limpiar_preview():
        st.pag_base = st.pag_actual = None
        cerrar_ventana_segura("Vista previa")

    def salir_escaneo(msg_mult, msg_unico):
        st.estado, st.msg = ("MULTIPLE_ESPERA", msg_mult) if st.modo == "MULTIPLE" and st.paginas else ("MENU", msg_unico)

    def registrar_muestra(frame):
        nitidez = calcular_nitidez(aplanar_hoja(frame, st.esquinas))
        st.muestras += 1
        if st.mejor is None or nitidez > st.mejor[0]:
            st.mejor = (nitidez, frame.copy(), st.esquinas.copy())

    def iniciar_escaneo(nuevo_modo, reiniciar_lote=False):
        st.modo = nuevo_modo
        if reiniciar_lote:
            st.paginas = []
        limpiar_preview()
        st.ultimo_res = st.mejor = None
        st.ultimo_ang = st.ultima_pred = st.ultima_cap = 0.0
        st.r_estable = st.muestras = 0
        st.historial_r.clear()
        st.estado, st.inicio = "ESCANEANDO", time.time()
        st.msg = f"Escaneando pag {len(st.paginas) + 1}... ('c' para capturar)" if st.modo == "MULTIPLE" else "Escaneando en vivo... ('c' para capturar ahora)"

    def alternar_mejora_pdf():
        cfg["mejora_pdf"] = "ORIGINAL" if cfg["mejora_pdf"] == "SUAVE" else "SUAVE"
        if st.pag_base is not None and st.estado in ("REVISAR_UNICO", "REVISAR_MULTIPLE"):
            st.pag_actual = mejorar_calidad_documento(st.pag_base, cfg["mejora_pdf"])
            mostrar_preview()
            st.msg = f"Calidad PDF: {cfg['mejora_pdf']}. Pulsa 'g' para continuar."
        else:
            st.msg = f"Config: {texto_config(cfg)}"

    while True:
        ok, frame_orig = _leer_frame_seguro(camara)
        if not ok:
            st.fallos += 1
            if st.fallos >= 15:
                print(f"[AVISO] Se perdio la senal de la camara {indice_camara}.")
                break
            time.sleep(0.01)
            continue
        st.fallos = 0

        t_act = time.perf_counter()
        dt, st.t_prev = t_act - st.t_prev, t_act
        if dt > 0.0:
            st.fps = (1.0 / dt) if st.fps == 0.0 else 0.15 / dt + 0.85 * st.fps

        h_orig, w_orig = frame_orig.shape[:2]
        escala_v = min(1.0, 900.0 / float(w_orig), 720.0 / float(h_orig))
        vista_limpia = (
            cv2.resize(frame_orig, (max(1, int(w_orig * escala_v)), max(1, int(h_orig * escala_v))), interpolation=cv2.INTER_LINEAR)
            if escala_v < 1.0 else frame_orig
        )

        en_captura = st.estado in ("MENU", "ESCANEANDO", "MULTIPLE_ESPERA")
        if en_captura:
            nuevas_v = buscar_hoja(vista_limpia)
            if nuevas_v is not None:
                st.esquinas = suavizar_esquinas(st.esquinas, nuevas_v / escala_v, max_salto=0.08 * float(max(w_orig, h_orig)))
                st.perdidos = 0
            else:
                st.perdidos += 1
                if st.perdidos > 8:
                    st.esquinas = None
                    st.historial_r.clear()
                    st.r_estable, st.ultimo_ang = 0, 0.0

        vista = vista_limpia.copy()
        if st.esquinas is not None and en_captura:
            cv2.polylines(vista, [(st.esquinas * escala_v).astype(np.int32)], True, (0, 255, 0), 3)

        ahora, tecla = time.time(), cv2.waitKey(1) & 0xFF
        accion, accion_clic = accion_clic, None

        if tecla in (ord("k"), ord("b"), ord("m"), ord("l"), ord("t")):
            if tecla == ord("k"):
                cfg["modo_orientacion"] = "4_VIAS" if cfg["modo_orientacion"] == "FINO" else "FINO"
            elif tecla == ord("b"):
                cfg["binarizacion"] = "sauvola" if cfg["binarizacion"] == "otsu" else "otsu"
            elif tecla == ord("m"):
                cfg["quitar_cuadricula"] = not cfg["quitar_cuadricula"]
            elif tecla == ord("l"):
                cfg["l_max"] = OPCIONES_LMAX[(OPCIONES_LMAX.index(cfg["l_max"]) + 1) % len(OPCIONES_LMAX)]
            else:
                cfg["tau"] = OPCIONES_TAU[(OPCIONES_TAU.index(cfg["tau"]) + 1) % len(OPCIONES_TAU)]
            if tecla != ord("l"):
                st.historial_r.clear()
                st.r_estable = 0
            st.ultima_pred, st.msg = 0.0, f"Config: {texto_config(cfg)}"
        elif tecla == ord("e"):
            alternar_mejora_pdf()

        if st.estado == "MENU":
            dibujar_botones(vista, [
                ("unico", "1. ESCANEO UNICO", (0, 160, 0)),
                ("multiple", "2. ESCANEO MULTIPLE", (180, 110, 0)),
                ("cambiar_camara", "3. CAMBIAR CAMARA", (130, 60, 150)),
            ])
            if accion == "unico" or tecla in (ord("1"), ord(" ")):
                iniciar_escaneo("UNICO", reiniciar_lote=True)
            elif accion == "multiple" or tecla == ord("2"):
                iniciar_escaneo("MULTIPLE", reiniciar_lote=True)
            elif accion == "cambiar_camara" or tecla == ord("3"):
                camara.release()
                nuevo = seleccionar_camara(indice_actual=indice_camara)
                objetivo = nuevo if nuevo is not None else indice_camara
                nueva_cam = abrir_camara(objetivo)
                if nueva_cam is None and objetivo != indice_camara:
                    print(f"[ERROR] No se pudo abrir la camara {objetivo}. Volviendo a la {indice_camara}.")
                    nueva_cam, objetivo = abrir_camara(indice_camara), indice_camara
                if nueva_cam is None:
                    print("[ERROR] No se pudo reabrir ninguna camara.")
                    break
                camara, indice_camara = nueva_cam, objetivo
                st.esquinas, st.perdidos, st.fallos, st.fps = None, 0, 0, 0.0
                st.msg = f"Camara {indice_camara} activa. {texto_config(cfg)}"

        elif st.estado == "ESCANEANDO":
            dibujar_botones(vista, [("capturar", "CAPTURAR AHORA (c)", (0, 160, 0)), ("cancelar", "CANCELAR (Esc)", (0, 0, 200))])
            transcurrido = ahora - st.inicio
            restante = max(0, int(np.ceil(DURACION_ESCANEO - transcurrido)))
            finalizar = False

            if st.esquinas is not None:
                hoja_vivo = aplanar_hoja(vista_limpia, st.esquinas * escala_v)
                if st.ultimo_res is None or ahora - st.ultima_pred >= INTERVALO_PRED_VIVO:
                    st.ultimo_res = predecir_orientacion(
                        hoja_vivo, cfg["binarizacion"], cfg["quitar_cuadricula"],
                        cfg["l_max"], cfg["tau"], margen_analisis=MARGEN_ANALISIS_VIVO,
                    )
                    if cfg["modo_orientacion"] == "4_VIAS":
                        st.historial_r.append(st.ultimo_res["r_aplicado"])
                        if len(st.historial_r) > 5:
                            st.historial_r.pop(0)
                        if len(st.historial_r) >= CONFIRMACION_FRAMES and len(set(st.historial_r[-CONFIRMACION_FRAMES:])) == 1:
                            st.r_estable = st.historial_r[-1]
                    else:
                        st.r_estable = 0
                    ang_nuevo = estimar_inclinacion_fina(rotar_horario(hoja_vivo, st.r_estable), MAX_ANGULO_FINO)
                    st.ultimo_ang = ang_nuevo if abs(ang_nuevo - st.ultimo_ang) > 6.0 else 0.35 * ang_nuevo + 0.65 * st.ultimo_ang
                    st.ultima_pred = ahora

                r_mostrar = st.r_estable if cfg["modo_orientacion"] == "4_VIAS" else 0
                hoja_mostrar = aplicar_inclinacion_fina(rotar_horario(hoja_vivo, r_mostrar), st.ultimo_ang)
                vista_hoja = ajustar_para_ventana(hoja_mostrar, max_alto=620, max_ancho=780, min_ancho=500)
                cv2.imshow("Hoja recortada en vivo", dibujar_hud_orientacion(vista_hoja, st.ultimo_res, cfg, st.ultimo_ang, r_mostrar))

                if ahora - st.ultima_cap >= INTERVALO_CAPTURA:
                    registrar_muestra(frame_orig)
                    st.ultima_cap = ahora

            prefijo = f"Pag {len(st.paginas) + 1} | " if st.modo == "MULTIPLE" else ""
            st.msg = f"{prefijo}Tiempo: {restante}s | Muestras: {st.muestras} | {texto_config(cfg)}"
            hv, wv = vista.shape[:2]
            progreso = min(1.0, transcurrido / max(0.1, float(DURACION_ESCANEO)))
            cv2.rectangle(vista, (0, hv - 14), (int(wv * progreso), hv), (0, 220, 0), -1)

            if accion == "capturar" or tecla == ord("c"):
                if st.mejor is None and st.esquinas is not None:
                    registrar_muestra(frame_orig)
                finalizar = st.mejor is not None
            elif accion == "cancelar" or tecla == 27:
                cerrar_ventana_segura("Hoja recortada en vivo")
                st.mejor, st.muestras = None, 0
                salir_escaneo(f"Cancelado. Llevas {len(st.paginas)} pag(s).", "Escaneo cancelado.")
            elif transcurrido >= DURACION_ESCANEO:
                finalizar = True

            if finalizar:
                cerrar_ventana_segura("Hoja recortada en vivo")
                if st.mejor is not None:
                    mejor_nit, frame_hd, esq_hd = st.mejor
                    st.mejor = None
                    st.pag_base, st.pag_actual, res = procesar_captura_final(frame_hd, esq_hd, cfg)
                    ah, aw = st.pag_actual.shape[:2]
                    tm, ang = res["tiempos_ms"], res["angulo_fino"]
                    if cfg["modo_orientacion"] == "FINO":
                        estado_dec = f"FINO {ang:+.1f} deg (ref 4v=+{res['r_forzado']} deg)"
                        aviso = f"FINO {ang:+.1f} deg | " if abs(ang) >= UMBRAL_ANGULO_FINO else ""
                    elif res["aceptado"]:
                        estado_dec, aviso = f"AUTO +{res['r_usado']} deg | fino={ang:+.1f} deg", ""
                    else:
                        estado_dec = f"REVISAR ({res['motivo']}, cand=+{res['r_forzado']} deg) | fino={ang:+.1f} deg"
                        aviso = f"REVISAR ({res['motivo']}) | "
                    print(
                        f"[OK] {st.muestras} muestras | nit={mejor_nit:.1f} | {estado_dec} | "
                        f"S={res['score_mejor']:+.3f} | margen={res['margen']:.3f} | tinta={res['densidad'] * 100:.2f}% | "
                        f"lat={tm['total']:.1f} ms + fino={tm.get('fino', 0.0):.1f} ms + pdf={tm.get('pdf', 0.0):.1f} ms "
                        f"(esc={tm['reescalado']:.1f}, bin={tm['binarizacion']:.1f}, grid={tm['cuadricula']:.1f}, sc={tm['scoring']:.1f}) | "
                        f"hoja={aw}x{ah} px | {texto_config(cfg)}"
                    )
                    mostrar_preview()
                    if st.modo == "UNICO":
                        st.estado, st.msg = "REVISAR_UNICO", f"{aviso}GUARDAR (g) | e=Suave/Orig | r=90 | f=180."
                    else:
                        st.estado, st.msg = "REVISAR_MULTIPLE", f"{aviso}Pag {len(st.paginas) + 1} lista. AGREGAR (g) | e=Suave/Orig | r=90 | f=180."
                else:
                    salir_escaneo(f"No se detecto hoja. Llevas {len(st.paginas)} pag(s).", "No se detecto la hoja. Intenta de nuevo.")

        elif st.estado in ("REVISAR_UNICO", "REVISAR_MULTIPLE"):
            es_unico, num_pag = st.estado == "REVISAR_UNICO", len(st.paginas) + 1
            acc_ok, lbl_ok = ("guardar_unico", "GUARDAR PDF (g)") if es_unico else ("agregar", f"AGREGAR PAG. {num_pag} (g)")
            acc_no, lbl_no = ("descartar", "DESCARTAR (Esc)") if es_unico else ("repetir", "REPETIR PAGINA (Esc)")
            dibujar_botones(vista, [
                (acc_ok, lbl_ok, (0, 160, 0)), ("mejora", f"PDF: {cfg['mejora_pdf']} (e)", (120, 70, 150)),
                ("rotar_90", "ROTAR 90 (r)", (180, 120, 0)), ("voltear", "VOLTEAR 180 (f)", (0, 130, 210)),
                (acc_no, lbl_no, (90, 90, 90)),
            ])
            if accion == "mejora":
                alternar_mejora_pdf()
            elif (accion in ("rotar_90", "voltear") or tecla in (ord("r"), ord("f"))) and st.pag_actual is not None:
                grados = 90 if accion == "rotar_90" or tecla == ord("r") else 180
                st.pag_base, st.pag_actual = rotar_horario(st.pag_base, grados), rotar_horario(st.pag_actual, grados)
                mostrar_preview()
                verbo = "rotada" if grados == 90 else "volteada"
                st.msg = f"Hoja {verbo} {grados} deg. Pulsa GUARDAR PDF." if es_unico else f"Pag {num_pag} {verbo} {grados} deg. Pulsa AGREGAR."
            elif (accion == acc_ok or tecla == ord("g")) and st.pag_actual is not None:
                if es_unico:
                    ruta = guardar_pdf_unico(st.pag_actual)
                    if ruta is not None:
                        print(f"[OK] PDF unico guardado en: {ruta}")
                        limpiar_preview()
                        st.estado, st.msg = "MENU", f"Guardado: {ruta.name}"
                    else:
                        st.msg = "Guardado cancelado. Puedes reintentar."
                else:
                    st.paginas.append(st.pag_actual.copy())
                    print(f"[OK] Pagina {len(st.paginas)} agregada al lote.")
                    limpiar_preview()
                    st.estado, st.msg = "MULTIPLE_ESPERA", f"Lote: {len(st.paginas)} pag(s). Cambia la hoja."
            elif accion == acc_no or tecla == 27:
                limpiar_preview()
                salir_escaneo(f"Descartada. Lote: {len(st.paginas)} pag(s).", "Captura descartada.")

        elif st.estado == "MULTIPLE_ESPERA":
            n = len(st.paginas)
            botones = [("siguiente", f"ESCANEAR PAG. {n + 1}", (180, 110, 0))]
            if n >= 1:
                botones += [("guardar_multiple", f"GUARDAR PDF ({n} pags)", (0, 160, 0)), ("quitar", "QUITAR ULTIMA", (0, 130, 210))]
            botones.append(("cancelar_lote", "CANCELAR LOTE", (0, 0, 190)))
            dibujar_botones(vista, botones)

            if accion == "siguiente" or tecla == ord(" "):
                iniciar_escaneo("MULTIPLE", reiniciar_lote=False)
            elif (accion == "guardar_multiple" or tecla == ord("g")) and st.paginas:
                ruta = guardar_pdf_multiple(st.paginas)
                if ruta is not None:
                    print(f"[OK] PDF multiple ({n} pags) guardado en: {ruta}")
                    st.paginas, st.estado, st.msg = [], "MENU", f"Guardado ({n} pags): {ruta.name}"
                else:
                    st.msg = f"Guardado cancelado. Lote: {n} pag(s)."
            elif accion == "quitar" and st.paginas:
                st.paginas.pop()
                print(f"[INFO] Ultima pagina eliminada. Quedan {len(st.paginas)}.")
                st.msg = f"Quitada. Lote: {len(st.paginas)} pag(s)."
            elif accion == "cancelar_lote":
                st.paginas, st.estado, st.msg = [], "MENU", "Lote multiple cancelado."

        wv = vista.shape[1]
        cv2.rectangle(vista, (wv - 110, 10), (wv - 10, 38), (0, 0, 0), -1)
        cv2.putText(vista, f"FPS: {st.fps:4.1f}", (wv - 102, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 230, 80), 1, cv2.LINE_AA)
        dibujar_barra_mensaje(vista, st.msg, (0, 255, 255) if st.estado == "ESCANEANDO" else (255, 255, 255))
        cv2.imshow("Camara", vista)
        if tecla == ord("q"): break

    camara.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()