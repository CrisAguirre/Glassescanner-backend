import io
import logging

import numpy as np
from fastapi import APIRouter, File, HTTPException, UploadFile
from PIL import Image, ImageOps

from ..config import settings
from ..face.geometry import (
    detect_face_box_bgr,
    metrics_from_box,
    try_mediapipe_landmarks,
)
from ..schemas import FaceMetrics, Ratios

router = APIRouter()
logger = logging.getLogger(__name__)

# Evita bombas de descompresión antes de convertir la imagen a numpy.
MAX_IMAGE_PIXELS = 25_000_000
# Lado máximo enviado a MediaPipe/OpenCV: mantiene precisión idéntica y evita
# picos de ~100 MB de RAM en fotos de móvil de 12+ MP en Render (512 MB).
MAX_ANALYZE_DIM = 1280
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS


@router.post("/analyze", response_model=FaceMetrics)
def analyze(photo: UploadFile = File(...)):
    """Analiza una foto. Es síncrono a propósito: FastAPI lo ejecuta en el
    threadpool y no bloquea el event loop durante PIL/MediaPipe/OpenCV.
    """
    ctype = (photo.content_type or "").lower()
    valid_types = {
        "image/jpeg",
        "image/jpg",
        "image/png",
        "image/webp",
        "image/pjpeg",
        "application/octet-stream",
    }
    fname = (photo.filename or "").lower()
    if ctype not in valid_types and not any(
        fname.endswith(ext) for ext in (".jpg", ".jpeg", ".png", ".webp")
    ):
        raise HTTPException(400, "Formato válido: JPG/PNG/WebP")

    max_bytes = int(settings.MAX_PHOTO_MB * 1024 * 1024)
    try:
        photo.file.seek(0)
        data = photo.file.read(max_bytes + 1)
    except Exception as exc:
        logger.warning("No se pudo leer el upload: %s", exc)
        raise HTTPException(400, "No se pudo leer la imagen") from exc
    if not data:
        raise HTTPException(400, "La imagen está vacía")
    if len(data) > max_bytes:
        raise HTTPException(
            413,
            f"La imagen supera el límite de {settings.MAX_PHOTO_MB:g} MB",
        )

    img = None
    # 1) PIL primero (puro Python+numpy, no depende de cv2 ni de libs del sistema)
    try:
        with Image.open(io.BytesIO(data)) as src:
            if src.width * src.height > MAX_IMAGE_PIXELS:
                raise HTTPException(
                    413,
                    "La imagen tiene demasiados píxeles. Reduce su resolución.",
                )
            # Respetar la orientación EXIF de fotos tomadas con el móvil.
            upright = ImageOps.exif_transpose(src)
            if upright is None:
                raise HTTPException(400, "No se pudo orientar la imagen")
            if max(upright.width, upright.height) > MAX_ANALYZE_DIM:
                resampling = getattr(Image, "Resampling", Image).LANCZOS
                upright.thumbnail((MAX_ANALYZE_DIM, MAX_ANALYZE_DIM), resampling)
            rgb = upright.convert("RGB")
            img = np.array(rgb)[:, :, ::-1].copy()  # RGB->BGR sin cv2
    except HTTPException:
        raise
    except Image.DecompressionBombError as exc:
        raise HTTPException(
            413,
            "La imagen tiene demasiados píxeles. Reduce su resolución.",
        ) from exc
    except Exception:
        # PIL no pudo abrirla (p. ej. HEIC); se intenta cv2 antes de rendirse.
        logger.debug("PIL no pudo decodificar la imagen; se intenta cv2", exc_info=True)
        img = None

    # 2) cv2.imdecode como respaldo
    if img is None:
        try:
            import cv2

            buf = np.frombuffer(data, dtype=np.uint8).copy()
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if img is not None and max(img.shape[:2]) > MAX_ANALYZE_DIM:
                scale = MAX_ANALYZE_DIM / float(max(img.shape[:2]))
                new_w = max(1, int(round(img.shape[1] * scale)))
                new_h = max(1, int(round(img.shape[0] * scale)))
                img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        except Exception:
            img = None
    del data
    if img is None:
        raise HTTPException(400, "No se pudo decodificar la imagen")
    h, w = img.shape[:2]

    # 1. MediaPipe real (Render Python 3.11 sí lo tiene)
    try:
        m = try_mediapipe_landmarks(img)
    except Exception:
        logger.exception("MediaPipe falló; se usará el respaldo Haar")
        m = None
    if m:
        return FaceMetrics(
            face_detected=True,
            face_shape=m["face_shape"],
            symmetry_index=m["symmetry_index"],
            ratios=Ratios(
                largo_ancho=m["largo_ancho"],
                frente_pomulo=m["frente_pomulo"],
                mandibula_frente=m["mandibula_frente"],
            ),
            ipd_mm_est=m["ipd_mm_est"],
            nose_bridge_mm_est=m["nose_bridge_mm_est"],
            temporal_est=m["temporal_est"],
            eyebrow_in_frame_zone=m["eyebrow_in_frame_zone"],
            warnings=m["warnings"],
        )

    # 2. Fallback OpenCV (dev local sin MediaPipe)
    box = detect_face_box_bgr(img)
    if box is None:
        return FaceMetrics(
            face_detected=False,
            warnings=[
                "No se detectó rostro frontal. Acércate a la luz y mira de frente."
            ],
        )
    g = metrics_from_box(box, w, h)
    return FaceMetrics(
        face_detected=True,
        face_shape=g["face_shape"],
        symmetry_index=g["symmetry_index"],
        ratios=Ratios(
            largo_ancho=g["largo_ancho"],
            frente_pomulo=g["frente_pomulo"],
            mandibula_frente=g["mandibula_frente"],
        ),
        ipd_mm_est=g["ipd_mm_est"],
        nose_bridge_mm_est=g["nose_bridge_mm_est"],
        temporal_est=g["temporal_est"],
        eyebrow_in_frame_zone=g["eyebrow_in_frame_zone"],
        warnings=g["warnings"],
    )


@router.delete("/analyze/photo")
def delete_photo():
    # STORE_PHOTOS=false: nada persiste; el borrado es local + confirmación legal.
    return {
        "ok": True,
        "msg": "Foto descartada. No conservamos imágenes sin tu permiso (Ley 1581/2012).",
    }
