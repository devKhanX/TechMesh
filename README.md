# TechMesh Vision Studio

A rebuilt Flask app for the TechMesh '26 multimodal image understanding and storytelling challenge.

## Features
- Analyze a real uploaded or camera-captured image for caption, summary, visible objects, atmosphere, scene, story, confidence, image quality, keywords, and mood.
- Six story tones, image follow-up questions, and two-image comparison.
- Browser text-to-speech and downloadable Markdown reports.
- Live and Demo dashboard modes. Live history is stored in the current browser only; image bytes are not kept on the server.

## Run locally
1. Use Python 3.10 or newer.
2. Install with pip install -r requirements.txt.
3. Copy .env.example to .env and set GROQ_API_KEY.
4. Run python app.py and open http://localhost:5000.

The Demo dashboard works without a model key. Live analysis needs a valid Groq key and network access.

## Structure
app.py is the WSGI entry point. techmesh/ contains the Flask factory, routes, and model service. templates/ contains the interface. static/css and static/js contain presentation and browser behavior.

## API
POST /api/analyze accepts image and optional tone. POST /api/followup accepts image and question. POST /api/compare accepts image1 and image2. GET /health reports service mode. JPEG, PNG and WebP images up to 8 MB are accepted.
