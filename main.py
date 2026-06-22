"""
Pipeline complet image : detection -> crop -> segmentation -> projection.

Usage :
    python main_image.py                  # utilise une image COCO de demo
    python main_image.py mon_image.jpg    # utilise une image locale
    python main_image.py https://...      # utilise une image distante
"""
import io
import sys
from pathlib import Path

import requests
from PIL import Image

from image_pipeline import (
    composer_image_finale,
    cropper_objet,
    detecter_objets,
    segmenter_objet,
)

# Image COCO de demo (un chat sur un canape) - utilisable hors-ligne une fois en cache
IMAGE_DEMO_URL = "http://images.cocodataset.org/val2017/000000039769.jpg"


def _charger_image(source: str | None) -> Image.Image:
    """Charge une image depuis un chemin local, une URL ou la demo COCO."""
    if source is None:
        print(f"Aucune image fournie : utilisation de l'image de demo COCO.\n{IMAGE_DEMO_URL}")
        reponse = requests.get(IMAGE_DEMO_URL, timeout=15)
        reponse.raise_for_status()
        return Image.open(io.BytesIO(reponse.content)).convert("RGB")

    if source.startswith(("http://", "https://")):
        reponse = requests.get(source, timeout=15)
        reponse.raise_for_status()
        return Image.open(io.BytesIO(reponse.content)).convert("RGB")

    chemin = Path(source)
    if not chemin.exists():
        print(f"Erreur : fichier introuvable : {source}")
        sys.exit(1)
    return Image.open(chemin).convert("RGB")


def main():
    source = sys.argv[1] if len(sys.argv) > 1 else None

    # --- 1. Image d'entree ---
    print("\n[1/4] Chargement de l'image...")
    image = _charger_image(source)
    print(f"Image chargee : {image.size[0]}x{image.size[1]} px")

    # --- 2. Detection ---
    print("\n[2/4] Detection des objets (YOLOS-tiny)...")
    detections = detecter_objets(image, seuil_confiance=0.5)
    if not detections:
        print("Aucun objet detecte avec une confiance >= 0.5. Fin.")
        return
    print(f"{len(detections)} objet(s) detecte(s) :")
    for d in detections:
        print(f"  - {d['label']:15s} (score={d['score']:.2f})")

    # --- 3. Pour chaque objet : crop + segmentation ---
    print("\n[3/4] Crop + segmentation pour chaque objet...")
    masques = []
    dossier_crops = Path("crops")
    dossier_crops.mkdir(exist_ok=True)

    for i, det in enumerate(detections):
        crop = cropper_objet(image, det["box"])
        chemin_crop = dossier_crops / f"crop_{i}_{det['label']}.png"
        crop.save(chemin_crop)

        masque = segmenter_objet(crop, label_cible=det["label"])
        masques.append(masque)
        print(
            f"  - {det['label']:15s} crop={crop.size}  "
            f"pixels segmentes={int(masque.sum())}  -> {chemin_crop}"
        )

    # --- 4. Composition finale ---
    print("\n[4/4] Composition de l'image finale...")
    image_finale = composer_image_finale(image, detections, masques)
    chemin_sortie = "resultat.png"
    image_finale.save(chemin_sortie)
    print(f"Image finale enregistree : {chemin_sortie}")

    # Affichage facultatif si matplotlib est dispo
    try:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(12, 8))
        plt.imshow(image_finale)
        plt.axis("off")
        plt.title(f"{len(detections)} objet(s) detecte(s) + segmentes")
        plt.tight_layout()
        plt.show()
    except Exception as e:
        print(f"(Affichage matplotlib non disponible : {e})")

    print("\nPipeline termine.")


if __name__ == "__main__":
    main()
