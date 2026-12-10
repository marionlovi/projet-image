# Pipeline image multimodal (HuggingFace, modeles legers)

Pipeline **Image -> Detection -> Crop -> Segmentation -> Projection** utilisant
uniquement des modeles HuggingFace dans leur version la plus legere :

| Etape | Modele HuggingFace | Taille approx. |
|-------|--------------------|----------------|
| Detection d'objets | [`hustvl/yolos-tiny`](https://huggingface.co/hustvl/yolos-tiny) | ~110 Mo |
| Segmentation       | [`facebook/maskformer-swin-tiny-coco`](https://huggingface.co/facebook/maskformer-swin-tiny-coco) | ~160 Mo |

Les deux modeles sont entraines sur COCO, ce qui garantit la coherence des
classes entre detection et segmentation (chat, voiture, personne, etc.).

## Installation

Toutes les dependances sont dans `requirements.txt`. Si tu pars d'une
installation fraiche :

```bash
pip install -r requirements.txt
```

## Arborescence

```
projet-image/
|- image_pipeline/
|   |- __init__.py
|   |- detection.py       # YOLOS-tiny : image -> detections
|   |- segmentation.py    # MaskFormer-tiny : crop -> masque
|   |- visualisation.py   # crop, projection de masque, composition
|- main.py                # Pipeline complet (CLI)
|- api.py                 # API FastAPI (optionnelle)
|- requirements.txt
|- README.md
```

## Utilisation

### 1. Pipeline complet en ligne de commande

```bash
# Avec l'image de demo COCO (telechargee automatiquement)
python main.py

# Avec un fichier local
python main.py mon_image.jpg

# Avec une URL
python main.py https://exemple.com/image.jpg
```

Le script va :
1. charger l'image,
2. detecter les objets avec YOLOS-tiny (filtre score >= 0.5),
3. cropper chaque objet et le sauvegarder dans `crops/`,
4. calculer un masque pour chaque crop avec MaskFormer-tiny,
5. composer une image finale avec les masques colores + bounding boxes,
6. l'enregistrer dans `resultat.png` et l'afficher si matplotlib est dispo.

### 2. Modules individuels

```bash
python -m image_pipeline.detection mon_image.jpg
python -m image_pipeline.segmentation mon_crop.png
```

Ou en Python :

```python
from PIL import Image
from image_pipeline import (
    detecter_objets, cropper_objet, segmenter_objet, composer_image_finale,
)

img = Image.open("photo.jpg").convert("RGB")
detections = detecter_objets(img, seuil_confiance=0.5)

masques = []
for det in detections:
    crop = cropper_objet(img, det["box"])
    masques.append(segmenter_objet(crop, label_cible=det["label"]))

resultat = composer_image_finale(img, detections, masques)
resultat.save("resultat.png")
```

### 3. API FastAPI (optionnelle)

```bash
uvicorn api:app --reload --port 8001
```

Documentation : http://localhost:8001/docs

| Methode | Route        | Entree         | Sortie                                      |
|---------|--------------|----------------|---------------------------------------------|
| POST    | `/detecter`  | image          | `{"detections": [...]}`                     |
| POST    | `/pipeline`  | image          | PNG annote + header `X-Detections` (JSON)   |

Exemple `curl` :

```bash
curl -X POST -F "image=@photo.jpg" http://localhost:8001/pipeline -o resultat.png
```

## Notes pedagogiques

- **Coherence des classes** : YOLOS-tiny est entraine sur les 80 classes COCO ;
  MaskFormer-swin-tiny-coco connait les 133 classes COCO-panoptic. La majorite
  des classes "things" (objets) sont communes. Si le label YOLOS n'existe pas
  cote MaskFormer, le module `segmentation.py` retombe sur "la classe majoritaire
  du crop" (fallback foreground generique).
- **Crop puis segmentation** : on aurait pu segmenter directement l'image
  entiere, mais cropper d'abord est plus pedagogique (on isole chaque objet) et
  donne de meilleurs masques sur les petits objets car MaskFormer voit alors
  un crop "zoome".
- **CPU only** : les deux modeles tournent sans GPU. Comptez quelques secondes
  pour la detection puis ~1 s par crop pour la segmentation.
- **Telechargements** : ~270 Mo au total au premier lancement, ensuite en cache
  dans `~/.cache/huggingface/`.
