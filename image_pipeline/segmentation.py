"""
Segmentation semantique avec MaskFormer-tiny (HuggingFace).

Modele : facebook/maskformer-swin-tiny-coco (~160 Mo, COCO 133 classes).
Variante la plus legere de MaskFormer.

Utilisation : on l'applique sur un crop d'objet pour recuperer le masque
du pixel-a-pixel de cet objet (et non plus seulement sa bounding box).
"""
import numpy as np
import torch
from PIL import Image
from transformers import MaskFormerForInstanceSegmentation, MaskFormerImageProcessor

_processor = None
_model = None
_label2id = None


def _get_model():
    """Charge MaskFormer-tiny (une seule fois)."""
    global _processor, _model, _label2id
    if _model is None:
        print("Chargement de MaskFormer-tiny...")
        nom = "facebook/maskformer-swin-tiny-coco"
        _processor = MaskFormerImageProcessor.from_pretrained(nom)
        _model = MaskFormerForInstanceSegmentation.from_pretrained(nom)
        _model.eval()
        # Inverse de id2label : permet de retrouver l'id depuis un nom de classe
        _label2id = {v: k for k, v in _model.config.id2label.items()}
        print("MaskFormer-tiny pret.")
    return _processor, _model, _label2id


def segmenter_objet(image_crop: Image.Image, label_cible: str | None = None) -> np.ndarray:
    """
    Calcule un masque binaire HxW pour un crop d'objet.

    Strategie :
        1. Segmentation semantique du crop avec MaskFormer.
        2. Si `label_cible` correspond a une classe connue, on prend les pixels
           assignes a cette classe.
        3. Sinon, on prend tous les pixels non-fond (foreground generique).

    Args:
        image_crop : crop PIL de l'objet detecte.
        label_cible : nom de la classe attendue (ex : "cat"). Optionnel.

    Returns:
        Masque numpy booleen de meme taille que `image_crop` (H, W).
    """
    processor, model, label2id = _get_model()

    inputs = processor(images=image_crop, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)

    # carte semantique : tenseur HxW d'IDs de classes
    carte = processor.post_process_semantic_segmentation(
        outputs, target_sizes=[image_crop.size[::-1]]  # PIL = (W, H) -> on veut (H, W)
    )[0].cpu().numpy()

    # 1) tentative : classe ciblee
    if label_cible and label_cible in label2id:
        masque = (carte == label2id[label_cible])
        if masque.sum() > 0:
            return masque

    # 2) fallback : on prend la classe "thing" majoritaire dans le crop (hors background)
    valeurs, occurrences = np.unique(carte, return_counts=True)
    # Tri par occurrence decroissante
    classes_tri = [v for v, _ in sorted(zip(valeurs, occurrences), key=lambda p: -p[1])]
    for classe_id in classes_tri:
        # On ignore les classes "stuff" (mur, sol, etc.) si possible ; ici on garde
        # simplement la classe majoritaire qui couvre plus de 5% du crop.
        masque = (carte == classe_id)
        if masque.sum() > 0.05 * masque.size:
            return masque

    # 3) ultime fallback : masque vide
    return np.zeros_like(carte, dtype=bool)


if __name__ == "__main__":
    import sys
    chemin = sys.argv[1] if len(sys.argv) > 1 else None
    if not chemin:
        print("Usage : python -m image_pipeline.segmentation <image>")
        sys.exit(1)
    img = Image.open(chemin).convert("RGB")
    masque = segmenter_objet(img)
    print(f"Masque calcule : forme={masque.shape}, pixels actifs={masque.sum()}")
