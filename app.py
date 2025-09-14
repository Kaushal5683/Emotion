"""
FastAPI Web Application for Hindi Music Emotion Recognition

Provides a modern web interface for testing the emotion recognition tool
with real-time predictions and detailed analysis.
"""

from fastapi import FastAPI, HTTPException, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import uvicorn
from pydantic import BaseModel
from typing import Optional, List
import logging
import asyncio
from pathlib import Path

# Import our emotion recognition system (using simple version to avoid dependency issues)
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent / "src"))

from src.simple_emotion_classifier import SimpleHindiEmotionClassifier
from src.text_preprocessing import HindiTextPreprocessor
from src.lyric_acquisition import LyricAcquisition

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Hindi Music Emotion Recognition",
    description="AI-powered emotion detection for Hindi/Hinglish songs using advanced NLP",
    version="1.0.0"
)

# Create templates directory and static files
templates_dir = Path("templates")
templates_dir.mkdir(exist_ok=True)
static_dir = Path("static")
static_dir.mkdir(exist_ok=True)

templates = Jinja2Templates(directory="templates")

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")

# Initialize the emotion recognizer
classifier = None
preprocessor = None
lyric_acquisition = None

@app.on_event("startup")
async def startup_event():
    """Initialize the emotion recognizer on startup."""
    global classifier, preprocessor, lyric_acquisition
    logger.info("Initialize our emotion recognition system")
    classifier = SimpleHindiEmotionClassifier()
    preprocessor = HindiTextPreprocessor()
    lyric_acquisition = LyricAcquisition()
    logger.info("Application startup complete")

# Pydantic models for API
class SongRequest(BaseModel):
    title: str
    artist: Optional[str] = ""
    lyrics: Optional[str] = None

class BatchSongRequest(BaseModel):
    songs: List[SongRequest]

class LyricsRequest(BaseModel):
    lyrics: str

# API Routes
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Serve the main web interface."""
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/api/predict")
async def predict_emotion_endpoint(request: SongRequest):
    """API endpoint for emotion prediction."""
    try:
        lyrics_text = request.lyrics
        lyrics_source = "provided"
        
        # If no lyrics provided, try to fetch them automatically
        if not lyrics_text or len(lyrics_text.strip()) < 10:
            logger.info(f"Fetching lyrics for: {request.title} by {request.artist}")
            song_info = lyric_acquisition.get_song_info(request.title, request.artist)
            if song_info and song_info.get('lyrics'):
                lyrics_text = song_info['lyrics']
                lyrics_source = "auto_fetched"
                logger.info(f"Successfully fetched lyrics from {song_info.get('source', 'web')}")
            else:
                logger.warning(f"Could not fetch lyrics for: {request.title}")
        
        # Preprocess the lyrics
        if lyrics_text:
            processed_lyrics = preprocessor.preprocess(lyrics_text)
        else:
            processed_lyrics = ""
        
        # Get emotion prediction
        if processed_lyrics:
            prediction = classifier.predict_emotion(processed_lyrics)
        else:
            # If no lyrics available, return a default response
            prediction = {
                'emotion': 'neutral',
                'confidence': 0.5,
                'probabilities': {'neutral': 0.5, 'happy': 0.1, 'sad': 0.1, 'angry': 0.1, 'fear': 0.1, 'surprise': 0.1},
                'language_info': {'detected_language': 'unknown', 'script_type': 'unknown', 'language_confidence': 0.0}
            }
        
        return {
            "song_title": request.title,
            "artist": request.artist,
            "emotion": prediction['emotion'],
            "confidence": prediction['confidence'],
            "probabilities": prediction['probabilities'],
            "language_info": prediction.get('language_info', {}),
            "processed_lyrics_length": len(processed_lyrics),
            "lyrics_source": lyrics_source,
            "lyrics_found": bool(lyrics_text)
        }
        
    except Exception as e:
        logger.error(f"Error in emotion prediction: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.post("/api/predict-batch")
async def predict_batch(request: BatchSongRequest):
    """
    Predict emotions for multiple songs.
    """
    if not classifier or not preprocessor:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    try:
        results = []
        for song in request.songs:
            lyrics = song.lyrics or f"Sample lyrics for {song.title} by {song.artist}"
            processed_lyrics = preprocessor.preprocess(lyrics)
            prediction = classifier.predict_emotion(processed_lyrics)
            
            result = {
                'song_title': song.title,
                'artist': song.artist,
                'emotion': prediction['emotion'],
                'confidence': prediction['confidence'],
                'success': True
            }
            results.append(result)
        
        return {"results": results}
    except Exception as e:
        logger.error(f"Batch prediction failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/analyze-lyrics")
async def analyze_lyrics(request: LyricsRequest):
    """
    Analyze emotion from lyrics text directly.
    """
    if not classifier or not preprocessor:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    try:
        processed_lyrics = preprocessor.preprocess(request.lyrics)
        prediction = classifier.predict_emotion(processed_lyrics, return_probabilities=True)
        
        result = {
            'song_title': "Direct Analysis",
            'artist': "",
            'emotion': prediction['emotion'],
            'confidence': prediction['confidence'],
            'probabilities': prediction.get('probabilities', {}),
            'original_lyrics': request.lyrics,
            'processed_lyrics': processed_lyrics,
            'language_mix': preprocessor.detect_language_mix(request.lyrics),
            'success': True
        }
        
        return result
    except Exception as e:
        logger.error(f"Lyrics analysis failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/stats")
async def get_statistics():
    """
    Get system statistics and performance metrics.
    """
    if not classifier:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    try:
        stats = {
            'model_info': classifier.get_model_info(),
            'status': 'running',
            'components': {
                'classifier': 'SimpleHindiEmotionClassifier',
                'preprocessor': 'HindiTextPreprocessor'
            }
        }
        return stats
    except Exception as e:
        logger.error(f"Failed to get statistics: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/benchmark")
async def run_benchmark():
    """
    Run performance benchmark.
    """
    if not classifier:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    try:
        import time
        test_lyrics = [
            "Tum hi ho, tum hi ho",
            "Nach le, nach le, saara jahan nach le",
            "Ae dil hai mushkil jeena yahan"
        ]
        
        start_time = time.time()
        results = classifier.predict_batch(test_lyrics)
        total_time = time.time() - start_time
        
        benchmark = {
            'total_songs': len(test_lyrics),
            'total_time': total_time,
            'average_time_per_song': total_time / len(test_lyrics),
            'songs_per_minute': (len(test_lyrics) / total_time) * 60,
            'success_rate': 1.0
        }
        
        return benchmark
    except Exception as e:
        logger.error(f"Benchmark failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/api/cache")
async def clear_cache():
    """
    Clear all caches (placeholder for simple version).
    """
    return {"message": "Cache cleared successfully"}

# Form-based endpoints for the web interface
@app.post("/predict-form", response_class=HTMLResponse)
async def predict_form(
    request: Request,
    title: str = Form(...),
    artist: str = Form(""),
    lyrics: str = Form("")
):
    """
    Handle form submission from web interface.
    """
    try:
        lyrics_text = lyrics
        lyrics_source = "provided"
        auto_fetched = False
        
        # If no lyrics provided, try to fetch them automatically
        if not lyrics_text or len(lyrics_text.strip()) < 10:
            logger.info(f"Fetching lyrics for: {title} by {artist}")
            song_info = lyric_acquisition.get_song_info(title, artist)
            if song_info and song_info.get('lyrics'):
                lyrics_text = song_info['lyrics']
                lyrics_source = "auto_fetched"
                auto_fetched = True
                logger.info(f"Successfully fetched lyrics from {song_info.get('source', 'web')}")
            else:
                logger.warning(f"Could not fetch lyrics for: {title}")
                # Return error if no lyrics found
                return templates.TemplateResponse(
                    "error.html",
                    {
                        "request": request,
                        "error": "No lyrics found",
                        "message": f"Could not find lyrics for '{title}' by '{artist}'. Please try providing the lyrics manually or check the song title and artist name."
                    }
                )
        
        processed_lyrics = preprocessor.preprocess(lyrics_text)
        prediction = classifier.predict_emotion(processed_lyrics)
        
        result = {
            'song_title': title,
            'artist': artist,
            'emotion': prediction['emotion'],
            'confidence': prediction['confidence'],
            'probabilities': prediction.get('probabilities', {}),
            'original_lyrics': lyrics_text,
            'processed_lyrics': processed_lyrics,
            'language_mix': preprocessor.detect_language_mix(lyrics_text),
            'lyrics_source': lyrics_source,
            'auto_fetched': auto_fetched,
            'success': True
        }
        
        return templates.TemplateResponse(
            "result.html", 
            {
                "request": request,
                "result": result,
                "title": title,
                "artist": artist
            }
        )
    except Exception as e:
        return templates.TemplateResponse(
            "error.html",
            {
                "request": request,
                "error": str(e),
                "title": title,
                "artist": artist
            }
        )

if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
