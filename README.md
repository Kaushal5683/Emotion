# Hindi Music Emotion Recognition 🎵

An advanced AI-powered system for detecting emotions in Hindi/Hinglish song lyrics with automatic lyric acquisition and comprehensive emotion analysis.

## ✨ Features

### 🎯 **Enhanced Emotion Detection**
- **17 Emotion Categories**: Romantic, Heartbreak, Longing, Resignation, Energetic, Melancholic, Happy, Peaceful, Angry, Devotional, Patriotic, Nostalgic, Celebratory, Motivational, Philosophical, Playful, Neutral
- **Cultural Context**: Specialized for Hindi/Bollywood music emotions
- **Balanced Classification**: Reduced bias toward romantic emotions

### 🔍 **Automatic Lyric Acquisition**
- **Multi-Source Search**: Gaana.com, Google Search, Genius, AZLyrics, LyricFind
- **Smart Fallback System**: Tries multiple sources for maximum success rate
- **No Manual Input Required**: Just enter song title and artist

### 🌐 **Multi-language Support**
- **Hindi/Hinglish**: Optimized for code-mixed text
- **Devanagari & Roman**: Supports both scripts
- **Cultural Keywords**: Extensive Hindi/Urdu vocabulary

### 💻 **Modern Web Interface**
- **Responsive Design**: Works on all devices
- **Real-time Analysis**: Instant emotion detection
- **Visual Results**: Emoji-based emotion display with confidence scores
- **Automatic Detection Indicators**: Shows when lyrics were auto-fetched

### 🚀 **API & Integration**
- **RESTful API**: Easy integration with other applications
- **Batch Processing**: Analyze multiple songs simultaneously
- **JSON Responses**: Structured data output

## 🛠️ Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd "New folder"
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**
   ```bash
   python -m uvicorn app:app --host 0.0.0.0 --port 8000 --reload
   ```

## 🎮 Usage

### Web Interface
Navigate to `http://localhost:8000` and:
1. Enter song title and artist name
2. Optionally provide lyrics (or let the system find them automatically)
3. Click "Analyze Emotion" to get results

### API Usage
```python
import requests

# Automatic lyric acquisition
response = requests.post('http://localhost:8000/api/predict', json={
    'title': 'Tum Hi Ho',
    'artist': 'Arijit Singh'
    # No lyrics needed - system will find them automatically!
})

# Manual lyrics
response = requests.post('http://localhost:8000/api/predict', json={
    'title': 'Kaho Na Kaho',
    'artist': 'Amir Khan',
    'lyrics': 'Your lyrics here...'
})

print(response.json())
```

### CLI Usage
```bash
python cli.py --title "Tum Hi Ho" --artist "Arijit Singh"
```

## 📁 Project Structure

```
├── app.py                      # Main FastAPI web application
├── cli.py                      # Command-line interface
├── test_enhanced_system.py     # Testing script
├── model_optimizer.py          # Model optimization utilities
├── setup.py                    # Package setup
├── requirements.txt            # Python dependencies
├── sample_songs.json           # Sample data for testing
├── src/                        # Core modules
│   ├── simple_emotion_classifier.py  # Enhanced emotion classification
│   ├── text_preprocessing.py         # Hindi/Hinglish text processing
│   ├── lyric_acquisition.py          # Multi-source lyric fetching
│   ├── emotion_classifier.py         # Advanced transformer-based classifier
│   ├── hindi_emotion_recognizer.py   # Main recognition system
│   └── model_optimizer.py            # Model optimization
├── templates/                  # HTML templates
│   ├── index.html             # Main interface
│   ├── result.html            # Results display
│   └── error.html             # Error handling
└── static/                    # Static assets (CSS, JS, images)
```

## 🎭 Supported Emotions

| Emotion | Emoji | Description | Examples |
|---------|-------|-------------|----------|
| Romantic | 💕 | Love, romance | Pyaar, ishq, mohabbat |
| Heartbreak | 💔 | Lost love, betrayal | Judai, bewafa, dard |
| Longing | 🥺 | Yearning, missing | Intezaar, yaad, tamanna |
| Resignation | 😔 | Acceptance, giving up | Kismat, haar gaya |
| Devotional | 🙏 | Religious, spiritual | Bhagwan, prayer, bhajan |
| Patriotic | 🇮🇳 | National pride | Desh, vande mataram |
| Nostalgic | 📸 | Memories, past | Bachpan, yaadein |
| Celebratory | 🎉 | Festivals, joy | Jashn, tyohar, shaadi |
| Motivational | 💪 | Inspiration | Himmat, hausla, sapna |
| Philosophical | 🤔 | Life thoughts | Zindagi, dharma, karma |
| Playful | 😄 | Fun, mischief | Masti, mazaak, pagal |

## 🔧 Configuration

The system automatically configures optimal settings, but you can customize:

- **Emotion weights** in `src/simple_emotion_classifier.py`
- **Keyword dictionaries** for different emotions
- **Lyric source priorities** in `src/lyric_acquisition.py`

## 🧪 Testing

Run the test suite:
```bash
python test_enhanced_system.py
```

## 📊 Performance

- **Response Time**: < 2 seconds for most songs
- **Accuracy**: Optimized for Hindi/Bollywood music context
- **Coverage**: 17 distinct emotion categories
- **Lyric Success Rate**: High success with multiple fallback sources

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License.

## 🙏 Acknowledgments

- Built for Hindi music emotion analysis
- Optimized for Bollywood and regional Indian music
- Cultural context and linguistic nuances considered
