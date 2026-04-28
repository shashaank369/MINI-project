"""
Sanskrit & Telugu Manuscript Digitization Application
=====================================================
A Flask web application for OCR, translation, and transliteration
of Sanskrit and Telugu manuscripts.
Uses EasyOCR (pure Python, no system install needed).
"""

import os
import uuid
import traceback
import cv2
import numpy as np
import easyocr
from PIL import Image
from flask import Flask, render_template, request, jsonify, url_for, send_from_directory
from gtts import gTTS
import io
from werkzeug.utils import secure_filename
from deep_translator import GoogleTranslator
from indic_transliteration import sanscript
from indic_transliteration.sanscript import transliterate

# ---------------------------------------------------------------------------
# App Configuration
# ---------------------------------------------------------------------------
BASE_DIR = os.path.abspath(os.path.dirname(__file__))

app = Flask(__name__, static_folder=os.path.join(BASE_DIR, 'static'))
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB upload limit
app.config['UPLOAD_FOLDER'] = os.path.join(BASE_DIR, 'static', 'uploads')
app.config['PROCESSED_FOLDER'] = os.path.join(BASE_DIR, 'static', 'processed')
app.config['BINARIZED_FOLDER'] = os.path.join(BASE_DIR, 'static', 'binarized')
app.config['AUDIO_FOLDER'] = os.path.join(BASE_DIR, 'static', 'audio')

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'tiff', 'webp'}

# Ensure required directories exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['PROCESSED_FOLDER'], exist_ok=True)
os.makedirs(app.config['BINARIZED_FOLDER'], exist_ok=True)
os.makedirs(app.config['AUDIO_FOLDER'], exist_ok=True)

# ---------------------------------------------------------------------------
# Initialise EasyOCR readers (loaded once at startup for performance)
# ---------------------------------------------------------------------------
print("[INFO] Loading EasyOCR models — first run will download them (~50-100 MB)...")
ocr_readers = {
    'telugu':   easyocr.Reader(['te', 'en'], gpu=False),
    'sanskrit': easyocr.Reader(['hi', 'en'], gpu=False),  # Devanagari via Hindi model
}
print("[INFO] EasyOCR models loaded successfully.")


# ---------------------------------------------------------------------------
# Utility Helpers
# ---------------------------------------------------------------------------
def allowed_file(filename: str) -> bool:
    """Check if the uploaded file has a permitted extension."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def _unique_filename(filename: str) -> str:
    """Generate a unique filename to prevent overwrites."""
    ext = filename.rsplit('.', 1)[1].lower()
    return f"{uuid.uuid4().hex}.{ext}"


# ---------------------------------------------------------------------------
# Image Preprocessing Pipeline
# ---------------------------------------------------------------------------
def _common_preprocess(image: np.ndarray) -> np.ndarray:
    """
    Common preprocessing steps shared by both printed and handwritten
    pipelines: grayscale conversion, noise removal, contrast enhancement.
    """
    # Convert to grayscale if needed
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # Noise removal via Non-Local Means Denoising
    denoised = cv2.fastNlMeansDenoising(gray, h=15, templateWindowSize=7, searchWindowSize=21)

    # Contrast enhancement using CLAHE
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)

    return enhanced


def preprocess_printed(image: np.ndarray) -> np.ndarray:
    """
    Preprocessing optimised for printed / typeset manuscript text.
    Steps: common → Gaussian blur → global Otsu threshold → resize.
    """
    base = _common_preprocess(image)

    # Gaussian blur to smooth out print artefacts
    blurred = cv2.GaussianBlur(base, (3, 3), 0)

    # Global Otsu thresholding for crisp binarisation
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Resize for clarity (scale up small images)
    h, w = thresh.shape[:2]
    if w < 1200:
        scale = 1200 / w
        thresh = cv2.resize(thresh, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    return thresh


def preprocess_handwritten(image: np.ndarray) -> np.ndarray:
    """
    Preprocessing optimised for handwritten manuscript text.
    Steps: common → adaptive threshold → morphological operations.
    """
    base = _common_preprocess(image)

    # Adaptive thresholding works better on uneven handwritten strokes
    adaptive = cv2.adaptiveThreshold(
        base, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 15, 10
    )

    # Morphological operations to connect broken strokes
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    dilated = cv2.dilate(adaptive, kernel, iterations=1)
    eroded = cv2.erode(dilated, kernel, iterations=1)

    # Resize for clarity
    h, w = eroded.shape[:2]
    if w < 1200:
        scale = 1200 / w
        eroded = cv2.resize(eroded, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    return eroded


# ---------------------------------------------------------------------------
# Palm Leaf Manuscript Binarization Pipeline
# ---------------------------------------------------------------------------
def binarize_palm_leaf(image: np.ndarray) -> tuple:
    """
    Specialised binarization pipeline for palm leaf manuscripts.

    Palm leaves present unique challenges:
      - Highly uneven illumination and surface colour
      - Degradation, holes, and physical damage
      - Ink bleed-through from the reverse side
      - Stains, discolouration, and smudging

    Pipeline stages:
      1. Grayscale conversion
      2. Heavy denoising (bilateral filter preserves edges)
      3. Background estimation via large morphological closing
      4. Background subtraction → normalised foreground
      5. CLAHE contrast enhancement
      6. Sauvola-inspired local adaptive thresholding
      7. Morphological cleanup (remove noise specks, reconnect strokes)
      8. Optional resize for OCR accuracy

    Returns
    -------
    tuple(np.ndarray, np.ndarray)
        (binarized_image, preprocessed_grayscale_before_threshold)
    """
    # 1 — Grayscale
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # 2 — Edge-preserving denoising (bilateral keeps text edges sharp)
    denoised = cv2.bilateralFilter(gray, d=9, sigmaColor=75, sigmaSpace=75)

    # 3 — Background estimation
    #     A large morphological closing approximates the background
    #     illumination pattern on the leaf surface.
    bg_kernel_size = max(image.shape[0], image.shape[1]) // 10
    bg_kernel_size = bg_kernel_size if bg_kernel_size % 2 == 1 else bg_kernel_size + 1
    bg_kernel_size = max(bg_kernel_size, 51)  # minimum kernel size
    bg_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bg_kernel_size, bg_kernel_size))
    background = cv2.morphologyEx(denoised, cv2.MORPH_CLOSE, bg_kernel)

    # 4 — Subtract background → normalise to [0, 255]
    #     This equalises the uneven leaf surface.
    foreground = cv2.subtract(background, denoised)
    foreground_norm = cv2.normalize(foreground, None, 0, 255, cv2.NORM_MINMAX)

    # 5 — CLAHE contrast enhancement on the normalised foreground
    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(foreground_norm)

    # 6 — Sauvola-style adaptive thresholding
    #     Block size adapts to image resolution.
    block_size = max(image.shape[0], image.shape[1]) // 30
    block_size = block_size if block_size % 2 == 1 else block_size + 1
    block_size = max(block_size, 15)
    binarized = cv2.adaptiveThreshold(
        enhanced, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size, 8
    )

    # 7 — Morphological cleanup
    #     a) Remove tiny noise specks with a small opening
    clean_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    cleaned = cv2.morphologyEx(binarized, cv2.MORPH_OPEN, clean_kernel, iterations=1)

    #     b) Reconnect slightly broken character strokes
    connect_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, connect_kernel, iterations=1)

    # 8 — Resize small images for better OCR accuracy
    h, w = cleaned.shape[:2]
    if w < 1200:
        scale = 1200 / w
        cleaned = cv2.resize(cleaned, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        enhanced = cv2.resize(enhanced, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    return cleaned, enhanced


# ---------------------------------------------------------------------------
# OCR Extraction (EasyOCR)
# ---------------------------------------------------------------------------
def extract_text(image: np.ndarray, language: str = 'telugu') -> str:
    """
    Run EasyOCR on the preprocessed image.

    Parameters
    ----------
    image    : np.ndarray – preprocessed (binarised) image
    language : str        – 'telugu' or 'sanskrit'

    Returns
    -------
    str – extracted text
    """
    try:
        reader = ocr_readers.get(language, ocr_readers['telugu'])
        results = reader.readtext(image, detail=0, paragraph=True)
        text = '\n'.join(results) if results else ''
    except Exception as exc:
        text = f"[OCR Error – {exc}]"

    return text.strip()


# ---------------------------------------------------------------------------
# Translation
# ---------------------------------------------------------------------------
def translate_text(text: str, source_lang: str = 'te') -> str:
    """
    Translate extracted Indic text into English using Google Translate.

    Parameters
    ----------
    text        : str – source text
    source_lang : str – ISO 639-1 code ('te' for Telugu, 'sa' for Sanskrit,
                        'hi' for Hindi/Devanagari)

    Returns
    -------
    str – English translation
    """
    if not text or text.isspace():
        return ""
    try:
        translated = GoogleTranslator(source=source_lang, target='en').translate(text)
        return translated if translated else ""
    except Exception as exc:
        return f"[Translation Error – {exc}]"


# ---------------------------------------------------------------------------
# Transliteration
# ---------------------------------------------------------------------------
def transliterate_text(text: str, script: str = 'telugu') -> str:
    """
    Convert Indic script text into Latin (IAST) phonetic transliteration.

    Parameters
    ----------
    text   : str – source text in Indic script
    script : str – 'telugu' or 'devanagari'

    Returns
    -------
    str – IAST transliterated text
    """
    if not text or text.isspace():
        return ""

    try:
        if script == 'telugu':
            result = transliterate(text, sanscript.TELUGU, sanscript.IAST)
        else:
            result = transliterate(text, sanscript.DEVANAGARI, sanscript.IAST)
        return result
    except Exception as exc:
        return f"[Transliteration Error – {exc}]"


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route('/')
def index():
    """Render the main upload page."""
    return render_template('index.html')


@app.route('/process', methods=['POST'])
def process():
    """
    Handle the full pipeline:
    1. Receive uploaded image + language selection + text type
    2. Preprocess image
    3. Run OCR
    4. Translate & transliterate
    5. Return JSON response
    """
    try:
        # --- Validate upload ---
        if 'image' not in request.files:
            return jsonify({'error': 'No image file uploaded.'}), 400

        file = request.files['image']
        if file.filename == '':
            return jsonify({'error': 'No file selected.'}), 400

        if not allowed_file(file.filename):
            return jsonify({'error': f'Invalid file type. Allowed: {", ".join(ALLOWED_EXTENSIONS)}'}), 400

        # --- Save uploaded image ---
        safe_name = secure_filename(file.filename)
        unique_name = _unique_filename(safe_name)
        upload_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_name)
        file.save(upload_path)

        # --- Read parameters ---
        language = request.form.get('language', 'telugu')
        text_type = request.form.get('text_type', 'printed')

        # Map language selection to translation codes
        lang_map = {
            'telugu':   {'trans': 'te', 'script': 'telugu'},
            'sanskrit': {'trans': 'sa', 'script': 'devanagari'},
        }
        lang_cfg = lang_map.get(language, lang_map['telugu'])

        # --- Load & preprocess ---
        img = cv2.imread(upload_path)
        if img is None:
            return jsonify({'error': 'Could not read the uploaded image.'}), 400

        binarized_url = None   # only set for palm-leaf pipeline

        if text_type == 'palm_leaf':
            # Dedicated binarization pipeline for palm leaf manuscripts
            binarized, processed = binarize_palm_leaf(img)

            # Save binarized image
            bin_name = f"bin_{unique_name}"
            bin_path = os.path.join(app.config['BINARIZED_FOLDER'], bin_name)
            cv2.imwrite(bin_path, binarized)
            binarized_url = url_for('static', filename=f'binarized/{bin_name}')

            # OCR runs on the binarized output
            ocr_input = binarized

        elif text_type == 'handwritten':
            processed = preprocess_handwritten(img)
            ocr_input = processed
        else:
            processed = preprocess_printed(img)
            ocr_input = processed

        # Save processed / enhanced image
        proc_name = f"proc_{unique_name}"
        proc_path = os.path.join(app.config['PROCESSED_FOLDER'], proc_name)
        cv2.imwrite(proc_path, processed)

        # --- OCR ---
        extracted = extract_text(ocr_input, language=language)

        # --- Translation ---
        translation = translate_text(extracted, source_lang=lang_cfg['trans'])

        # --- Transliteration ---
        translit = transliterate_text(extracted, script=lang_cfg['script'])

        # --- Build response ---
        response_data = {
            'original_image': url_for('static', filename=f'uploads/{unique_name}'),
            'processed_image': url_for('static', filename=f'processed/{proc_name}'),
            'extracted_text': extracted,
            'translation': translation,
            'transliteration': translit,
            'language': language,
            'text_type': text_type,
        }
        if binarized_url:
            response_data['binarized_image'] = binarized_url

        return jsonify(response_data)

    except Exception as exc:
        # Always return JSON so the frontend can display the error
        app.logger.error(f"Processing failed: {traceback.format_exc()}")
        return jsonify({'error': f'Server error: {str(exc)}'}), 500


# ---------------------------------------------------------------------------
# Text-to-Speech (gTTS)
# ---------------------------------------------------------------------------
@app.route('/tts', methods=['POST'])
def tts():
    """
    Generate an MP3 audio file from the provided text using Google TTS.

    Expects JSON body:
        { "text": "...", "lang": "te" | "hi" | "en" | "sa" }

    Returns JSON:
        { "audio_url": "/static/audio/<file>.mp3" }
    """
    try:
        data = request.get_json(force=True)
        text = (data.get('text') or '').strip()
        lang = (data.get('lang') or 'en').strip()

        if not text:
            return jsonify({'error': 'No text provided.'}), 400

        # gTTS language codes — Sanskrit ('sa') is supported directly;
        # fallback to Hindi if a code isn't recognised.
        GTTS_LANG_MAP = {
            'te': 'te',     # Telugu
            'hi': 'hi',     # Hindi / Devanagari
            'sa': 'hi',     # Sanskrit → use Hindi voice
            'en': 'en',     # English
        }
        tts_lang = GTTS_LANG_MAP.get(lang, 'en')

        # Generate audio
        audio = gTTS(text=text, lang=tts_lang, slow=False)
        filename = f"{uuid.uuid4().hex}.mp3"
        filepath = os.path.join(app.config['AUDIO_FOLDER'], filename)
        audio.save(filepath)

        audio_url = url_for('static', filename=f'audio/{filename}')
        return jsonify({'audio_url': audio_url})

    except Exception as exc:
        app.logger.error(f"TTS failed: {traceback.format_exc()}")
        return jsonify({'error': f'TTS error: {str(exc)}'}), 500


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5001)
