import base64
from flask import Blueprint, jsonify, request
from .vision import analyze as run_analysis, followup as answer, compare as run_compare
api=Blueprint("api",__name__)
ALLOWED={"image/jpeg","image/png","image/webp"}

def image_url(field):
    file=request.files.get(field)
    if file is None or not file.filename: raise ValueError("Choose an image before continuing.")
    mime=(file.mimetype or "").lower()
    if mime not in ALLOWED: raise ValueError("Use a JPEG, PNG, or WebP image.")
    data=file.read()
    if not data: raise ValueError("The selected image is empty.")
    if len(data)>8*1024*1024: raise ValueError("That image is too large. Choose one under 8 MB.")
    return "data:"+mime+";base64,"+base64.b64encode(data).decode("ascii")

def error(message,status): return jsonify({"error":message}),status

@api.post("/analyze")
def analyze():
    try: return jsonify({"analysis":run_analysis(image_url("image"),request.form.get("tone","emotional"))})
    except ValueError as exc: return error(str(exc),400)
    except RuntimeError as exc: return error(str(exc),503)
    except Exception: return error("Analysis failed. Check the model connection and try again.",502)

@api.post("/followup")
def followup():
    try:
        question=request.form.get("question","").strip()
        if not question: return error("Write a question about this image first.",400)
        return jsonify({"answer":answer(image_url("image"),question)})
    except ValueError as exc: return error(str(exc),400)
    except RuntimeError as exc: return error(str(exc),503)
    except Exception: return error("The follow-up could not be answered. Try again.",502)

@api.post("/compare")
def compare():
    try: return jsonify({"comparison":run_compare(image_url("image1"),image_url("image2"))})
    except ValueError as exc: return error(str(exc),400)
    except RuntimeError as exc: return error(str(exc),503)
    except Exception: return error("Comparison failed. Check the model connection and try again.",502)
