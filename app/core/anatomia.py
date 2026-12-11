"""Segmentación anatómica del tórax para acotar el mapa de calor.

Usa el modelo de segmentación pre-entrenado de ``torchxrayvision`` (PSPNet sobre
CheXpert-Det), que separa 14 estructuras. La máscara de tórax es la unión de todo el
interior torácico (campos pulmonares, corazón, mediastino, hilios, aorta, diafragma,
columna) y EXCLUYE la cintura escapular (clavículas y escápulas). Así se elimina el
foco espurio sobre hombros y marcadores sin recortar el corazón ni el mediastino, que son
la región relevante para patologías como la cardiomegalia.

Es una dependencia opcional: si ``torchxrayvision`` no está instalado o el modelo falla,
las funciones devuelven ``None`` y el resto del sistema cae a la máscara de cuerpo.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

_modelo = None
_disponible = None

# Estructuras a excluir de la máscara de tórax: la cintura escapular (hombros), que es
# donde el Grad-CAM suele encender focos falsos.
_EXCLUIR = ("Clavicle", "Scapula")


def disponible() -> bool:
    global _disponible
    if _disponible is None:
        try:
            import torchxrayvision  # noqa: F401
            _disponible = True
        except Exception:
            _disponible = False
    return _disponible


def _cargar():
    global _modelo
    if _modelo is None:
        import torchxrayvision as xrv
        _modelo = xrv.baseline_models.chestx_det.PSPNet()
        _modelo.eval()
    return _modelo


def estructuras(imagen: Image.Image, lado: int = 224):
    """Máscaras booleanas ``lado x lado`` de cada estructura del tórax, o ``None``.

    Devuelve ``{nombre_estructura: máscara}`` con las 14 estructuras que separa el
    modelo de segmentación (pulmones, corazón, hilios, mediastino, diafragma, etc.).
    """
    if not disponible():
        return None
    try:
        import torch
        import torchxrayvision as xrv

        modelo = _cargar()
        gris = np.array(imagen.convert("L").resize((512, 512))).astype(np.float32)
        x = xrv.datasets.normalize(gris, 255)
        x = torch.from_numpy(x)[None, None]
        with torch.no_grad():
            pred = modelo(x).sigmoid()[0].cpu().numpy()

        salida = {}
        for i, nombre in enumerate(getattr(modelo, "targets", [])):
            m = np.array(Image.fromarray(((pred[i] > 0.5) * 255).astype(np.uint8))
                         .resize((lado, lado))) > 127
            salida[nombre] = m
        return salida or None
    except Exception:
        return None


def mascara_torax(imagen: Image.Image, lado: int = 224, estr=None):
    """Máscara booleana ``lado x lado`` del tórax completo, o ``None`` si no se puede.

    Une todas las estructuras torácicas internas y descarta clavículas y escápulas.
    Acepta las ``estructuras`` ya calculadas para no segmentar dos veces.
    """
    estr = estr if estr is not None else estructuras(imagen, lado)
    if not estr:
        return None
    torax = np.zeros((lado, lado), dtype=bool)
    for nombre, m in estr.items():
        if not any(e in nombre for e in _EXCLUIR):
            torax |= m
    return torax if torax.any() else None


# Región anatómica donde se manifiesta cada patología, como estructuras de la
# segmentación. El mapa de calor de una patología se acota a su región: la atención
# del modelo fuera de ella (por ejemplo, sobre el corazón al analizar un derrame) no se
# pinta. Las patologías sin región propia usan el tórax completo.
_REGIONES = {
    "Cardiomegaly": ("Heart",),
    "Enlarged Cardiomediastinum": ("Heart", "Mediastinum", "Aorta"),
    "Edema": ("Lung", "Hilus"),
    "Pleural Effusion": ("Lung", "Diaphragm", "Facies"),
    "Pneumothorax": ("Lung",),
    "Consolidation": ("Lung",),
    "Pneumonia": ("Lung",),
    "Atelectasis": ("Lung",),
    "Lung Opacity": ("Lung",),
    "Lung Lesion": ("Lung",),
    "Pleural Other": ("Lung",),
}


def _dilatar(m: np.ndarray, px: int) -> np.ndarray:
    """Agranda la máscara unos píxeles: la segmentación puede dejar afuera la zona
    alterada (un pulmón con derrame o consolidación se segmenta más chico)."""
    from PIL import ImageFilter
    img = Image.fromarray(m.astype(np.uint8) * 255)
    return np.array(img.filter(ImageFilter.MaxFilter(2 * px + 1))) > 127


def region(estr, observacion: str, torax=None):
    """Máscara de la región anatómica de una patología, o ``torax`` si no aplica.

    El derrame pleural se acota además a la mitad inferior de los campos pulmonares,
    donde se acumula el líquido (senos costofrénicos y bases).
    """
    claves = _REGIONES.get(observacion)
    if not estr or not claves:
        return torax
    lado = next(iter(estr.values())).shape[0]
    m = np.zeros((lado, lado), dtype=bool)
    for nombre, mascara in estr.items():
        if any(c in nombre for c in claves):
            m |= mascara
    if not m.any():
        return torax
    m = _dilatar(m, max(2, lado // 40))
    if observacion == "Pleural Effusion":
        ys = np.where(m.any(axis=1))[0]
        corte = int(ys.min() + 0.5 * (ys.max() - ys.min()))
        m[:corte, :] = False
    if torax is not None:
        m &= _dilatar(torax, max(2, lado // 40))
    return m if m.any() else torax


def acotar(cam: np.ndarray, mascara) -> np.ndarray:
    """Mapa de calor restringido a una región (fuera de ella queda en cero)."""
    if mascara is None:
        return cam
    m = np.asarray(mascara, dtype=bool)
    if m.shape != cam.shape:
        m = np.array(Image.fromarray(m.astype(np.uint8) * 255)
                     .resize((cam.shape[1], cam.shape[0]), Image.NEAREST)) > 127
    return cam * m
