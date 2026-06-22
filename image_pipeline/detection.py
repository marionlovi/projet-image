"""
Detection d'objets avec YOLOS-tiny (HuggingFace).

Modele : hustvl/yolos-tiny (~110 Mo, entraine sur COCO - 80 classes).
Variante la plus legere de la famille YOLOS, parfaite pour le CPU.
"""
from PIL import Image
from transformers import pipeline

_pipe = None


def _get_pipeline():
    """Charge le modele YOLOS-tiny (une seule fois)."""
    global _pipe
    if _pipe is None:
        print("Chargement de YOLOS-tiny...")
        _pipe = pipeline(
            task="object-detection",
            model="hustvl/yolos-tiny",
        )
        print("YOLOS-tiny pret.")
    return _pipe


def detecter_objets(image: Image.Image, seuil_confiance: float = 0.5) -> list[dict]:
    """
    Detecte les objets presents dans une image.

    Args:
        image : image PIL (RGB).
        seuil_confiance : score minimum pour qu'une detection soit retenue.

    Returns:
        Liste de detections au format :
            [
              {
                "label": "cat",
                "score": 0.97,
                "box": {"xmin": 12, "ymin": 30, "xmax": 200, "ymax": 250}
              },
              ...
            ]
    """
    pipe = _get_pipeline()
    detections = pipe(image)
    # Filtrage par score + cast des coordonnees en int (necessaire pour .crop)
    resultats = []
    for d in detections:
        if d["score"] < seuil_confiance:
            continue
        resultats.append({
            "label": d["label"],
            "score": float(d["score"]),
            "box": {k: int(v) for k, v in d["box"].items()},
        })
    return resultats


if __name__ == "__main__":
    import sys
    chemin = sys.argv[1] if len(sys.argv) > 1 else None
    if not chemin:
        print("Usage : python -m image_pipeline.detection <image>")
        sys.exit(1)
    img = Image.open(chemin).convert("RGB")
    for d in detecter_objets(img):
        print(f"  - {d['label']:15s} (score={d['score']:.2f}) box={d['box']}")
