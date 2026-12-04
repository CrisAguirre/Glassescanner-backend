"""Validación del clasificador de forma facial (7 arquetipos).

Motivo: el modelo `face_classifier.joblib` (proxy de 26 casos, sin ground truth
de óptico) se aplicaba como primario y clasificaba casi todo como
"cuadrado"/"diamante": fallaba los 7 arquetipos de referencia. Estos tests
fijan que:

1. Las reglas antropométricas reproducen las 7 formas canónicas.
2. El pipeline completo (`metrics_from_landmarks`) devuelve la misma forma a
   partir de landmarks sintéticos, sin depender de MediaPipe.
3. El ML está desactivado por defecto y no puede pisar las reglas.
4. Si se activa explícitamente, solo acepta predicciones con confianza mínima.
"""

import numpy as np
import pytest

from app.face import geometry


# (largo, ancho, frente, pómulo, mandíbula) de referencia.
# Los mismos valores que usa tests/test_api.py::test_geometry_pure.
CASOS = {
    "oblongo": (190, 125, 120, 125, 115),
    "redondo": (140, 135, 130, 135, 110),
    "cuadrado": (142, 138, 134, 138, 130),
    "triangular": (170, 130, 100, 128, 120),
    "corazon": (165, 130, 135, 128, 98),
    "diamante": (170, 140, 105, 140, 105),
    "oval": (175, 132, 112, 132, 118),
}


def _landmarks(largo, ancho, frente, pomulo, mandibula, w=400, h=500):
    """Construye 478 landmarks normalizados que realizan las medidas dadas.

    Solo se colocan los índices que consume `metrics_from_landmarks`; el resto
    queda en el centro. Las distancias se calculan en píxeles, igual que en
    producción.
    """
    pts = [(200.0, 250.0)] * 478
    cx, top = 200.0, 60.0

    def put(i, x, y):
        pts[i] = (x / w, y / h)

    put(168, cx, 200.0)  # línea media
    put(234, cx - ancho / 2, 250.0)  # sien izquierda
    put(454, cx + ancho / 2, 250.0)  # sien derecha
    put(10, cx, top)  # trichion
    put(152, cx, top + largo)  # mentón
    put(103, cx - frente / 2, 100.0)  # frente izquierda
    put(332, cx + frente / 2, 100.0)  # frente derecha
    put(123, cx - pomulo / 2, 230.0)  # pómulo izquierdo
    put(352, cx + pomulo / 2, 230.0)  # pómulo derecho
    put(172, cx - mandibula / 2, 300.0)  # mandíbula izquierda
    put(397, cx + mandibula / 2, 300.0)  # mandíbula derecha

    # Pares simétricos usados por symmetry_index.
    put(33, cx - 40, 180)
    put(263, cx + 40, 180)
    put(133, cx - 18, 190)
    put(362, cx + 18, 190)
    put(93, cx - 20, 220)
    put(323, cx + 20, 220)
    put(61, cx - 30, 290)
    put(291, cx + 30, 290)

    # Iris y cejas (IPD y franja de cejas).
    put(468, cx - 25, 180)
    put(473, cx + 25, 180)
    put(105, cx - 30, 120)
    put(334, cx + 30, 120)
    return pts


@pytest.mark.parametrize("esperado,medidas", CASOS.items())
def test_reglas_clasifican_los_7_arquetipos(esperado, medidas):
    assert geometry.classify_face(*medidas) == esperado


@pytest.mark.parametrize("esperado,medidas", CASOS.items())
def test_pipeline_landmarks_clasifica_los_7_arquetipos(esperado, medidas):
    lm = _landmarks(*medidas)
    metrics = geometry.metrics_from_landmarks(lm, 400, 500)
    assert metrics["face_shape"] == esperado
    assert 0 <= metrics["symmetry_index"] <= 100


def test_pipeline_es_invariante_al_aspecto_de_la_imagen():
    """El mismo rostro en dos aspectos de imagen debe dar la misma forma."""
    medidas = CASOS["oval"]
    lm_a = _landmarks(*medidas, w=400, h=500)
    lm_b = _landmarks(*medidas, w=800, h=500)  # otra proporción de imagen
    a = geometry.metrics_from_landmarks(lm_a, 400, 500)
    b = geometry.metrics_from_landmarks(lm_b, 800, 500)
    assert a["face_shape"] == b["face_shape"] == "oval"


def test_ml_desactivado_por_defecto():
    """Sin FACE_SHAPE_ML=1 el modelo ni siquiera se carga."""
    assert geometry._ML_ENABLED is False
    assert geometry._ML_MODEL is None


class _FakeModel:
    """Pipeline mínimo con probabilidades para probar el gating."""

    def __init__(self, label, confidence):
        self.classes_ = np.array(
            ["oval", "redondo", "cuadrado", "corazon", "diamante", "oblongo", "triangular"]
        )
        self.label = label
        self.confidence = confidence

    def predict_proba(self, _X):
        row = np.zeros(len(self.classes_), dtype=float)
        row[list(self.classes_).index(self.label)] = self.confidence
        rest = (1.0 - self.confidence) / (len(self.classes_) - 1)
        for i in range(len(row)):
            if row[i] == 0:
                row[i] = rest
        return np.array([row])


def test_ml_no_pisa_las_reglas_si_esta_desactivado(monkeypatch):
    monkeypatch.setattr(geometry, "_ML_MODEL", _FakeModel("diamante", 0.99))
    monkeypatch.setattr(geometry, "_ML_ENABLED", False)
    assert (
        geometry.classify_face_ml(
            1.33, 0.85, 1.05, 90.0, fallback="oval", enabled=False
        )
        == "oval"
    )


def test_ml_solo_acepta_prediccion_con_confianza_suficiente(monkeypatch):
    monkeypatch.setattr(geometry, "_ML_MODEL", _FakeModel("corazon", 0.80))
    assert (
        geometry.classify_face_ml(
            1.33, 0.85, 1.05, 90.0, fallback="oval", enabled=True
        )
        == "corazon"
    )


def test_ml_rechaza_prediccion_poco_confiable(monkeypatch):
    monkeypatch.setattr(geometry, "_ML_MODEL", _FakeModel("corazon", 0.40))
    assert (
        geometry.classify_face_ml(
            1.33, 0.85, 1.05, 90.0, fallback="oval", enabled=True
        )
        == "oval"
    )


def test_metricas_del_pipeline_exponen_los_ratios():
    metrics = geometry.metrics_from_landmarks(_landmarks(*CASOS["oval"]), 400, 500)
    for clave in ("largo_ancho", "frente_pomulo", "mandibula_frente"):
        assert isinstance(metrics[clave], float)
        assert metrics[clave] > 0


class _GoodReferenceModel:
    """Devuelve las 7 formas en el orden de los arquetipos."""

    def predict(self, X):
        return np.array(list(geometry._ML_REFERENCE_CASES.keys()))

    def predict_proba(self, X):
        return np.full((len(X), 7), 0.9)


class _BadReferenceModel:
    def predict(self, X):
        return np.array(["diamante"] * len(X))


def test_referencia_acepta_un_modelo_que_acierta_los_7_arquetipos():
    assert geometry._ml_reference_ok(_GoodReferenceModel()) is True


def test_referencia_rechaza_un_modelo_que_falla_los_arquetipos():
    assert geometry._ml_reference_ok(_BadReferenceModel()) is False


def test_el_modelo_proxy_actual_no_pasa_la_referencia():
    """El .joblib del repo no generaliza; no debe cargarse como primario."""
    from pathlib import Path

    import joblib

    ruta = Path(geometry.__file__).resolve().parent.parent / "models" / "face_classifier.joblib"
    if not ruta.exists():
        pytest.skip("no existe el modelo proxy en este checkout")
    modelo = joblib.load(ruta)
    assert geometry._ml_reference_ok(modelo) is False

