"""
Utilitaires de visualisation : crop, projection de masque, composition finale.
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Palette de couleurs (RGB) utilisee pour distinguer les objets detectes
COULEURS = [
    (255,  64,  64),   # rouge
    ( 64, 200,  64),   # vert
    ( 64, 128, 255),   # bleu
    (255, 200,   0),   # jaune
    (200,   0, 255),   # violet
    (  0, 220, 220),   # cyan
    (255, 128,   0),   # orange
    (128, 255, 128),   # vert clair
    (255,  64, 200),   # rose
]


def cropper_objet(image: Image.Image, box: dict) -> Image.Image:
    """
    Extrait un rectangle de l'image en fonction d'une bounding box YOLOS.

    Args:
        image : image PIL.
        box : dict avec les cles xmin, ymin, xmax, ymax (en pixels).

    Returns:
        Sous-image PIL correspondant a la box.
    """
    return image.crop((box["xmin"], box["ymin"], box["xmax"], box["ymax"]))


def projeter_masque(
    image_arr: np.ndarray,
    masque_crop: np.ndarray,
    box: dict,
    couleur: tuple[int, int, int],
    alpha: float = 0.5,
) -> np.ndarray:
    """
    Projette un masque (calcule sur un crop) sur l'image originale,
    en colorant les pixels du masque avec `couleur` (transparence alpha).

    Args:
        image_arr : image originale sous forme de tableau numpy HxWx3 (uint8).
        masque_crop : masque booleen calcule sur le crop (h_crop, w_crop).
        box : la box du crop dans l'image originale.
        couleur : couleur RGB pour colorer le masque.
        alpha : intensite de la coloration (0 = invisible, 1 = opaque).

    Returns:
        Nouvelle image (numpy HxWx3) avec le masque incruste.
    """
    img = image_arr.copy()
    h_box = box["ymax"] - box["ymin"]
    w_box = box["xmax"] - box["xmin"]
    if h_box <= 0 or w_box <= 0:
        return img

    # On redimensionne le masque a la taille de la box (NEAREST = pas de flou)
    masque_pil = Image.fromarray((masque_crop.astype(np.uint8) * 255))
    masque_resized = np.array(
        masque_pil.resize((w_box, h_box), Image.NEAREST)
    ) > 127

    region = img[box["ymin"]:box["ymax"], box["xmin"]:box["xmax"]]
    couleur_arr = np.array(couleur, dtype=np.uint8)
    region[masque_resized] = (
        region[masque_resized] * (1 - alpha) + couleur_arr * alpha
    ).astype(np.uint8)

    return img


def _police():
    """Tente de charger une police TTF, sinon retombe sur la police par defaut."""
    try:
        return ImageFont.truetype("arial.ttf", 16)
    except OSError:
        return ImageFont.load_default()


def composer_image_finale(
    image_originale: Image.Image,
    detections: list[dict],
    masques: list[np.ndarray],
    afficher_box: bool = True,
) -> Image.Image:
    """
    Compose l'image finale en superposant :
      - les masques de segmentation (colores)
      - les bounding boxes
      - les labels (texte + score)

    Args:
        image_originale : image PIL d'entree.
        detections : liste des detections YOLOS.
        masques : liste des masques (un par detection, meme ordre).
        afficher_box : si True, dessine aussi la bounding box.

    Returns:
        Image PIL finale.
    """
    img_arr = np.array(image_originale.convert("RGB"))

    # 1) Superposition de tous les masques
    for i, (det, masque) in enumerate(zip(detections, masques)):
        couleur = COULEURS[i % len(COULEURS)]
        img_arr = projeter_masque(img_arr, masque, det["box"], couleur, alpha=0.5)

    # 2) Bounding boxes + labels (par-dessus les masques)
    img_finale = Image.fromarray(img_arr)
    draw = ImageDraw.Draw(img_finale)
    police = _police()

    for i, det in enumerate(detections):
        couleur = COULEURS[i % len(COULEURS)]
        b = det["box"]
        if afficher_box:
            draw.rectangle(
                [(b["xmin"], b["ymin"]), (b["xmax"], b["ymax"])],
                outline=couleur,
                width=2,
            )
        texte = f"{det['label']} {det['score']:.2f}"
        # Petit fond noir derriere le texte pour la lisibilite
        bbox_texte = draw.textbbox((b["xmin"], b["ymin"]), texte, font=police)
        draw.rectangle(bbox_texte, fill=(0, 0, 0))
        draw.text((b["xmin"], b["ymin"]), texte, fill=couleur, font=police)

    return img_finale
