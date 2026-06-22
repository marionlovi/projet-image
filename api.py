"""
API FastAPI (optionnelle) pour le pipeline image.

Lancement :
    uvicorn api_image:app --reload --port 8001

Endpoints :
    POST /detecter   (multipart : image)  -> JSON liste des detections
    POST /pipeline   (multipart : image)  -> image PNG annotee + JSON header
"""
import io
import json
import tempfile

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image

from image_pipeline import (
    composer_image_finale,
    cropper_objet,
    detecter_objets,
    segmenter_objet,
)

app = FastAPI(title="Pipeline image IA", version="1.0.0")


@app.get("/")
def racine():
    return {"message": "API pipeline image - voir /docs pour la documentation."}


@app.post("/detecter")
async def endpoint_detecter(image: UploadFile = File(...)):
    """Recoit une image, renvoie la liste des objets detectes (sans masques)."""
    contenu = await image.read()
    img = Image.open(io.BytesIO(contenu)).convert("RGB")
    detections = detecter_objets(img)
    return {"detections": detections}


@app.post("/pipeline")
async def endpoint_pipeline(image: UploadFile = File(...)):
    """
    Pipeline complet : renvoie l'image PNG avec masques + boxes,
    et la liste des detections dans le header `X-Detections` (JSON).
    """
    contenu = await image.read()
    img = Image.open(io.BytesIO(contenu)).convert("RGB")

    detections = detecter_objets(img)
    masques = [
        segmenter_objet(cropper_objet(img, d["box"]), label_cible=d["label"])
        for d in detections
    ]

    if not detections:
        return JSONResponse(
            status_code=200,
            content={"message": "Aucun objet detecte.", "detections": []},
        )

    image_finale = composer_image_finale(img, detections, masques)

    chemin = tempfile.NamedTemporaryFile(delete=False, suffix=".png").name
    image_finale.save(chemin)

    return FileResponse(
        chemin,
        media_type="image/png",
        filename="resultat.png",
        headers={"X-Detections": json.dumps(detections)},
    )
