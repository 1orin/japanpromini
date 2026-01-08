# Japanese Pronunciation Trainer - Mini Version

A simplified, single-column Streamlit app for practicing Japanese pronunciation with AI-powered feedback.

## Features

- **Record any Japanese sentence** using your microphone
- **Automatic transcription** via Deepgram Nova-3
- **Kana reading display** for learner accessibility
- **Spectrogram visualization** of your pronunciation
- **AI-powered feedback** from GPT-5-mini analyzing both segmental and suprasegmental pronunciation
- **API key persistence** - keys saved in browser localStorage

## Quick Start

### 1. Install Dependencies

```bash
cd mini
pip install -r requirements.txt
```

### 2. Run the App

```bash
streamlit run app.py
```

### 3. Configure API Keys

Enter your API keys in the sidebar:
- **OpenAI API Key** - For GPT-5-mini pronunciation feedback
- **Deepgram API Key** - For speech-to-text transcription

Keys are saved in your browser's localStorage for convenience.

## How to Use

1. **Record**: Click the microphone button and speak a Japanese sentence
2. **View Spectrogram**: Your spectrogram appears automatically after recording
3. **Transcribe**: Click "Transcribe" to convert speech to text with Deepgram
4. **Review**: Check both the kanji transcription and kana reading
5. **Edit**: Correct any transcription errors if needed
6. **Analyze**: Click "Get Pronunciation Feedback" for AI analysis

## Requirements

- Python 3.9+
- OpenAI API key (with access to GPT-5-mini)
- Deepgram API key

## Environment Variables (Alternative)

Instead of entering keys in the sidebar, you can set environment variables:

```bash
export OPENAI_API_KEY="your-openai-key"
export DEEPGRAM_API_KEY="your-deepgram-key"
```

## Technical Details

- **Audio Processing**: librosa at 22050 Hz sample rate
- **Spectrogram**: 128 mel bands, 2048 FFT, 512 hop length
- **Transcription**: Deepgram Nova-3 Japanese model
- **Kana Conversion**: fugashi + unidic-lite
- **AI Model**: GPT-5-mini with vision (Responses API)

## Differences from Full Version

| Feature | Mini | Full |
|---------|------|------|
| Layout | Single column | Two columns |
| Reference audio | No | Yes (TTS) |
| DTW comparison | No | Yes |
| Pitch contour | No | Yes |
| Mora analysis | No | Yes |

The mini version focuses on quick feedback without generating reference audio or performing detailed acoustic comparisons.

## License

MIT License
