from pathlib import Path
import cv2
import numpy as np

DATA_DIR = Path("data")
OUTPUT_DIR = Path("output")
EXTENSIONES_VALIDAS = {".jpg", ".jpeg", ".png"}


def preprocesar_imagen(ruta_imagen: Path, carpeta_salida: Path) -> None:
    # Leer imagen original sin modificarla
    imagen = cv2.imread(str(ruta_imagen))
    if imagen is None:
        print(f"[ERROR] No se pudo leer: {ruta_imagen}")
        return

    # 1. Conversión a escala de grises
    gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)

    # 2. Suavizado leve para reducir ruido antes de binarizar
    suavizada = cv2.GaussianBlur(gris, (5, 5), 0)

    # 3. Binarización adaptativa (maneja mejor iluminación desigual en papel)
    binaria = cv2.adaptiveThreshold(
        suavizada,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=21,
        C=10,
    )

    # Guardar resultados en output/
    nombre_base = ruta_imagen.stem
    ruta_gris = carpeta_salida / f"{nombre_base}_gris.png"
    ruta_binaria = carpeta_salida / f"{nombre_base}_binaria.png"

    cv2.imwrite(str(ruta_gris), gris)
    cv2.imwrite(str(ruta_binaria), binaria)

    print(f"[OK] Procesada: {ruta_imagen.name} -> {ruta_gris.name}, {ruta_binaria.name}")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    imagenes = sorted(
        p for p in DATA_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in EXTENSIONES_VALIDAS
    )

    if not imagenes:
        print(f"No se encontraron imágenes en '{DATA_DIR}/'.")
        return

    print(f"Procesando {len(imagenes)} imagen(es)...")
    for ruta in imagenes:
        preprocesar_imagen(ruta, OUTPUT_DIR)


if __name__ == "__main__":
    main()