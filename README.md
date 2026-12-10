# Object detection & segmentation pipeline

An image pipeline built only from lightweight Hugging Face models: detect the objects in a photo, crop each one, segment it, and project the masks back onto the original image. Both models are trained on COCO, so detection and segmentation share the same classes (person, car, cat…).

| Stage | Model | Size |
|---|---|---|
| Object detection | [`hustvl/yolos-tiny`](https://huggingface.co/hustvl/yolos-tiny) | ~110 MB |
| Segmentation | [`facebook/maskformer-swin-tiny-coco`](https://huggingface.co/facebook/maskformer-swin-tiny-coco) | ~160 MB |

## Quick start

```bash
pip install -r requirements.txt
python main.py                          # COCO demo image, downloaded automatically
python main.py my_image.jpg             # local file
python main.py https://example.com/a.jpg
```

The pipeline keeps detections with a confidence of 0.5 or more, saves each crop to `crops/`, computes a mask per crop and writes the final composite with coloured masks and bounding boxes to `resultat.png`.

## Use it from Python

```python
from PIL import Image
from image_pipeline import detecter_objets, cropper_objet, segmenter_objet, composer_image_finale

img = Image.open("photo.jpg").convert("RGB")
detections = detecter_objets(img, seuil_confiance=0.5)
masks = [segmenter_objet(cropper_objet(img, d["box"]), label_cible=d["label"]) for d in detections]
composer_image_finale(img, detections, masks).save("resultat.png")
```

## API

```bash
uvicorn api:app --reload        # docs at http://localhost:8000/docs
```

Endpoints: `POST /detecter` (detections only), `POST /pipeline` (full pipeline).

## Structure

```
image_pipeline/
  detection.py      YOLOS-tiny: image → detections
  segmentation.py   MaskFormer-tiny: crop → mask
  visualisation.py  cropping, mask projection, composition
main.py             full pipeline (CLI)
api.py              FastAPI service
```

French documentation: [README.fr.md](README.fr.md).

Marion Lovisolo · [marionlovisolo.com](https://marionlovisolo.com)
