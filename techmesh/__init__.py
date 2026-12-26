import os
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template

load_dotenv()

from .routes import api

def create_app():
    app=Flask(__name__,template_folder="../templates",static_folder="../static")
    app.config["MAX_CONTENT_LENGTH"]=17*1024*1024
    app.register_blueprint(api,url_prefix="/api")
    @app.get("/")
    def index():
        return render_template("index.html")
    @app.get("/health")
    def health():
        return jsonify({"status":"ok","mode":"live" if os.getenv("GROQ_API_KEY") else "demo"})
    @app.errorhandler(413)
    def too_large(_error):
        return jsonify({"error":"The request is too large. Each image must be under 8 MB."}),413
    return app
