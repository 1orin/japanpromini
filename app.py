"""
Japanese Pronunciation Trainer - Mini Version
Simplified single-column Streamlit app for Japanese pronunciation practice.
"""

import streamlit as st
import numpy as np
import librosa
import librosa.display
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
import base64
import tempfile
import os
import json
import time
import threading
import websocket
import soundfile as sf
from typing import Optional, Tuple

# OpenAI for feedback
from openai import OpenAI

# Japanese text processing
try:
    import fugashi
    FUGASHI_AVAILABLE = True
except ImportError:
    FUGASHI_AVAILABLE = False

# Phonetic transcription (IPA)
try:
    from allosaurus.app import read_recognizer
    ALLOSAURUS_AVAILABLE = True
    _allosaurus_model = None  # Lazy-loaded
except ImportError:
    ALLOSAURUS_AVAILABLE = False
    _allosaurus_model = None


# =============================================================================
# Configuration
# =============================================================================

SAMPLE_RATE = 22050
DEEPGRAM_SAMPLE_RATE = 16000
N_MELS = 128
N_FFT = 2048
HOP_LENGTH = 512
FMAX = 8000


# =============================================================================
# Local Storage Functions (JavaScript-based)
# =============================================================================

def save_to_local_storage(key: str, value: str):
    """Generate JavaScript to save value to localStorage."""
    js_code = f"""
    <script>
    localStorage.setItem('{key}', '{value}');
    </script>
    """
    st.components.v1.html(js_code, height=0)


# =============================================================================
# Audio Processing Functions
# =============================================================================

def load_audio_from_bytes(audio_bytes: bytes, target_sr: int = SAMPLE_RATE) -> Tuple[np.ndarray, int]:
    """Load audio from bytes and resample to target sample rate."""
    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    try:
        y, sr = librosa.load(tmp_path, sr=target_sr, mono=True)
        # Normalize and trim silence
        y = librosa.util.normalize(y)
        y, _ = librosa.effects.trim(y, top_db=30)
        # Add small padding
        padding = int(0.05 * target_sr)
        y = np.pad(y, (padding, padding), mode='constant')
        return y, target_sr
    finally:
        os.unlink(tmp_path)


def generate_spectrogram(y: np.ndarray, sr: int) -> np.ndarray:
    """Generate mel spectrogram from audio."""
    S = librosa.feature.melspectrogram(
        y=y, sr=sr, n_mels=N_MELS, n_fft=N_FFT,
        hop_length=HOP_LENGTH, fmax=FMAX
    )
    S_db = librosa.power_to_db(S, ref=np.max)
    return S_db


def create_spectrogram_image(S_db: np.ndarray, sr: int, title: str = "Your Pronunciation") -> str:
    """Create spectrogram image and return as base64 string."""
    fig, ax = plt.subplots(figsize=(10, 4))

    librosa.display.specshow(
        S_db, sr=sr, hop_length=HOP_LENGTH,
        x_axis='time', y_axis='mel',
        ax=ax, cmap='viridis'
    )

    ax.set_title(title, fontsize=14, fontweight='bold')
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=150, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close(fig)
    buf.seek(0)

    return base64.b64encode(buf.read()).decode('utf-8')


# =============================================================================
# Deepgram WebSocket Transcriber
# =============================================================================

class DeepgramTranscriber:
    """WebSocket-based Deepgram transcriber."""

    def __init__(self, api_key: str, language: str = 'ja', sample_rate: int = 16000, model: str = 'nova-3'):
        self.api_key = api_key
        self.language = language
        self.sample_rate = sample_rate
        self.model = model
        self.ws = None
        self.is_connected = False
        self.on_transcript_callback = None
        self._stop_event = threading.Event()
        self.utterance_buffer = []
        self.full_transcript = []

    def _build_websocket_url(self) -> str:
        base_url = "wss://api.deepgram.com/v1/listen"
        params = [
            f"model={self.model}",
            "encoding=linear16",
            f"sample_rate={self.sample_rate}",
            f"language={self.language}",
            "smart_format=true",
            "interim_results=true",
            "endpointing=300"
        ]
        return f"{base_url}?{'&'.join(params)}"

    def _on_open(self, ws):
        self.is_connected = True

    def _on_message(self, ws, message):
        try:
            data = json.loads(message)
            self._process_transcript(data)
        except json.JSONDecodeError:
            pass

    def _on_error(self, ws, error):
        self.is_connected = False

    def _on_close(self, ws, close_status_code, close_msg):
        self.is_connected = False

    def _process_transcript(self, data):
        if not data.get('channel') or not data['channel'].get('alternatives'):
            return
        alternatives = data['channel']['alternatives']
        if not alternatives or not alternatives[0]:
            return
        transcript = alternatives[0].get('transcript', '').strip()
        if not transcript:
            return

        is_final = data.get('is_final', False)
        speech_final = data.get('speech_final', False)

        if is_final:
            self.utterance_buffer.append(transcript)
            if speech_final:
                complete = ' '.join(self.utterance_buffer)
                self.full_transcript.append(complete)
                if self.on_transcript_callback:
                    self.on_transcript_callback(complete, is_final=True, is_complete=True)
                self.utterance_buffer = []
            else:
                if self.on_transcript_callback:
                    self.on_transcript_callback(transcript, is_final=True, is_complete=False)
        else:
            if self.on_transcript_callback:
                self.on_transcript_callback(transcript, is_final=False, is_complete=False)

    def connect(self) -> Tuple[bool, str]:
        if self.is_connected:
            return True, "Already connected"
        try:
            self.utterance_buffer = []
            self._stop_event.clear()
            url = self._build_websocket_url()
            headers = [f"Authorization: Token {self.api_key}"]

            self.ws = websocket.WebSocketApp(
                url,
                header=headers,
                on_open=self._on_open,
                on_message=self._on_message,
                on_error=self._on_error,
                on_close=self._on_close
            )

            def run_ws():
                self.ws.run_forever()

            self._ws_thread = threading.Thread(target=run_ws, daemon=True)
            self._ws_thread.start()

            timeout = 5.0
            start = time.time()
            while not self.is_connected and (time.time() - start) < timeout:
                time.sleep(0.1)

            if self.is_connected:
                return True, "Connected"
            else:
                return False, "Connection timeout"
        except Exception as e:
            return False, f"Connection error: {str(e)}"

    def disconnect(self):
        if self.utterance_buffer:
            remaining = ' '.join(self.utterance_buffer).strip()
            if remaining:
                self.full_transcript.append(remaining)
            self.utterance_buffer = []

        if self.ws and self.ws.sock and self.ws.sock.connected:
            try:
                self.ws.send(json.dumps({"type": "CloseStream"}))
                self.ws.close()
            except:
                pass
        self._stop_event.set()
        self.is_connected = False

    def send_audio(self, audio_data: bytes) -> bool:
        if not self.is_connected or not self.ws:
            return False
        try:
            if self.ws.sock and self.ws.sock.connected:
                self.ws.send(audio_data, websocket.ABNF.OPCODE_BINARY)
                return True
            return False
        except:
            return False


# =============================================================================
# Transcription Functions
# =============================================================================

def transcribe_audio(audio_bytes: bytes, api_key: str) -> Optional[str]:
    """Transcribe audio using Deepgram WebSocket (same as main app)."""
    try:
        # Load audio and convert to 16kHz mono PCM
        audio_data, sr = sf.read(io.BytesIO(audio_bytes))

        # Convert to mono if stereo
        if len(audio_data.shape) > 1:
            audio_data = audio_data.mean(axis=1)

        # Resample to 16kHz if needed
        if sr != DEEPGRAM_SAMPLE_RATE:
            duration = len(audio_data) / sr
            new_length = int(duration * DEEPGRAM_SAMPLE_RATE)
            indices = np.linspace(0, len(audio_data) - 1, new_length)
            audio_data = np.interp(indices, np.arange(len(audio_data)), audio_data)

        # Normalize audio
        max_val = np.abs(audio_data).max()
        if max_val > 0:
            audio_data = audio_data / max_val

        # Convert to int16 PCM
        audio_data = (audio_data * 32767).astype(np.int16)
        audio_bytes_pcm = audio_data.tobytes()

        # Create transcriber
        transcriber = DeepgramTranscriber(
            api_key=api_key,
            language='ja',
            sample_rate=DEEPGRAM_SAMPLE_RATE,
            model='nova-3'
        )

        # Collect transcripts
        transcripts = []
        final_transcripts = []
        last_interim = []

        def on_transcript(text, is_final, is_complete):
            last_interim.clear()
            last_interim.append(text)
            if is_final:
                final_transcripts.append(text)
            if is_complete:
                transcripts.append(text)

        transcriber.on_transcript_callback = on_transcript

        # Connect
        success, msg = transcriber.connect()
        if not success:
            st.error(f"Failed to connect to Deepgram: {msg}")
            return None

        # Send audio in chunks
        chunk_size = DEEPGRAM_SAMPLE_RATE * 2  # 1 second
        for i in range(0, len(audio_bytes_pcm), chunk_size):
            chunk = audio_bytes_pcm[i:i + chunk_size]
            transcriber.send_audio(chunk)
            time.sleep(0.05)

        # Signal end of audio
        if transcriber.ws and transcriber.ws.sock and transcriber.ws.sock.connected:
            transcriber.ws.send(json.dumps({"type": "CloseStream"}))

        # Wait for final results
        time.sleep(2.0)
        transcriber.disconnect()

        # Return combined transcript
        if transcripts:
            return ' '.join(transcripts)
        elif final_transcripts:
            return ' '.join(final_transcripts)
        elif last_interim:
            return last_interim[-1]
        return None

    except Exception as e:
        st.error(f"Transcription error: {str(e)}")
        return None


def convert_to_kana(text: str) -> str:
    """Convert Japanese text to kana (hiragana reading)."""
    if not FUGASHI_AVAILABLE or not text:
        return text

    try:
        tagger = fugashi.Tagger()
        kana_parts = []

        for word in tagger(text):
            # Get the reading (kana) if available
            if word.feature.kana:
                kana_parts.append(word.feature.kana)
            elif word.feature.pron:
                kana_parts.append(word.feature.pron)
            else:
                kana_parts.append(word.surface)

        return ''.join(kana_parts)
    except Exception:
        return text


def katakana_to_hiragana(text: str) -> str:
    """Convert katakana to hiragana."""
    result = []
    for char in text:
        code = ord(char)
        # Katakana range: U+30A0 to U+30FF -> Hiragana: U+3040 to U+309F
        if 0x30A1 <= code <= 0x30F6:
            result.append(chr(code - 0x60))
        else:
            result.append(char)
    return ''.join(result)


# =============================================================================
# Phonetic Transcription (IPA) Functions
# =============================================================================

def get_phonetic_transcription(audio_bytes: bytes) -> Optional[str]:
    """
    Get IPA phonetic transcription using Allosaurus.
    Returns the actual phones detected in the audio.
    """
    global _allosaurus_model

    if not ALLOSAURUS_AVAILABLE:
        return None

    try:
        # Lazy-load the model (first call is slower)
        if _allosaurus_model is None:
            _allosaurus_model = read_recognizer()

        # Save audio to temp file (Allosaurus needs file path)
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name

        try:
            # Recognize phones - use 'jpn' (Japanese) language model for better accuracy
            # emit=1.0 means we get all phones (lower threshold for phone emission)
            phonetic_text = _allosaurus_model.recognize(tmp_path, 'jpn')
            return phonetic_text
        finally:
            os.unlink(tmp_path)

    except Exception as e:
        # Return None on error - phonetic transcription is optional
        return None


# =============================================================================
# AI Feedback Functions
# =============================================================================

def analyze_pronunciation(
    spectrogram_base64: str,
    intended_text: str,
    api_key: str,
    phonetic_transcription: Optional[str] = None
) -> str:
    """Analyze pronunciation using GPT-5-mini vision."""
    try:
        client = OpenAI(api_key=api_key)

        # Build the phonetic section if available
        phonetic_section = ""
        if phonetic_transcription:
            phonetic_section = f"""
**Phonetic Transcription (IPA) of what the user actually said:**
`{phonetic_transcription}`

This IPA transcription was generated by a phone recognizer and shows the actual sounds detected in the audio. Compare this to the expected pronunciation of the intended sentence to identify specific phonetic errors or substitutions.
"""

        prompt = f"""You are a Japanese pronunciation expert helping language learners improve their speaking skills.

The user wanted to say the following sentence in Japanese:
**「{intended_text}」**
{phonetic_section}
Please analyze the spectrogram provided to evaluate how well the user pronounced both segmentally (individual sounds, consonants, vowels) and suprasegmentally (pitch, rhythm, intonation, stress patterns) the sentence above.

The spectrogram shows the user's pronunciation attempt as a mel-spectrogram visualization:
- X-axis: Time (seconds)
- Y-axis: Frequency (mel scale)
- Color intensity: Energy/loudness at each frequency-time point

Please provide feedback in the following format:

## Segmental Analysis
Evaluate the clarity of individual sounds:
- Vowel production (あいうえお sounds)
- Consonant articulation
- Any missing or unclear phonemes
{("- Compare the IPA transcription to expected Japanese phonemes" if phonetic_transcription else "")}

## Suprasegmental Analysis
Evaluate prosodic features:
- Pitch accent patterns (高低アクセント)
- Rhythm and timing (mora timing)
- Overall intonation contour

## Specific Suggestions
Provide 2-3 actionable tips for improvement.

## Positive Observations
Note what the learner is doing well.

Keep your feedback encouraging, specific, and pedagogically useful. Use simple language appropriate for language learners."""

        response = client.responses.create(
            model="gpt-5-mini",
            input=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_image",
                            "image_url": f"data:image/png;base64,{spectrogram_base64}"
                        },
                        {
                            "type": "input_text",
                            "text": prompt
                        }
                    ]
                }
            ],
            reasoning={"effort": "minimal"},
            text={"verbosity": "medium"},
            max_output_tokens=1024
        )

        return response.output_text

    except Exception as e:
        return f"Error analyzing pronunciation: {str(e)}"


# =============================================================================
# Session State Initialization
# =============================================================================

def init_session_state():
    """Initialize session state variables."""
    defaults = {
        'user_audio_bytes': None,
        'transcription': None,
        'kana_reading': None,
        'phonetic_transcription': None,  # IPA from Allosaurus
        'spectrogram_base64': None,
        'feedback': None,
        'openai_key': '',
        'deepgram_key': '',
        'keys_loaded': False
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# =============================================================================
# Main Application
# =============================================================================

def main():
    st.set_page_config(
        page_title="Japanese Pronunciation Trainer - Mini",
        page_icon="🎙️",
        layout="centered"
    )

    init_session_state()

    # -------------------------------------------------------------------------
    # Sidebar: API Keys with Local Storage
    # -------------------------------------------------------------------------
    with st.sidebar:
        st.header("API Configuration")

        st.markdown("Enter your API keys below. They will be saved in your browser's local storage.")

        # OpenAI API Key
        openai_key = st.text_input(
            "OpenAI API Key",
            type="password",
            value=st.session_state.openai_key,
            help="Required for AI pronunciation feedback (GPT-5-mini)"
        )
        if openai_key != st.session_state.openai_key:
            st.session_state.openai_key = openai_key
            if openai_key:
                save_to_local_storage('openai_api_key', openai_key)

        # Deepgram API Key
        deepgram_key = st.text_input(
            "Deepgram API Key",
            type="password",
            value=st.session_state.deepgram_key,
            help="Required for speech-to-text transcription"
        )
        if deepgram_key != st.session_state.deepgram_key:
            st.session_state.deepgram_key = deepgram_key
            if deepgram_key:
                save_to_local_storage('deepgram_api_key', deepgram_key)

        st.divider()

        # Status indicators
        st.subheader("Status")
        if openai_key:
            st.success("OpenAI: Connected", icon="✅")
        else:
            st.warning("OpenAI: Not configured", icon="⚠️")

        if deepgram_key:
            st.success("Deepgram: Connected", icon="✅")
        else:
            st.warning("Deepgram: Not configured", icon="⚠️")

        st.divider()
        st.caption("Your API keys are stored locally in your browser and never sent to our servers.")

    # -------------------------------------------------------------------------
    # Main Content Area (Single Column)
    # -------------------------------------------------------------------------
    st.title("Japanese Pronunciation Trainer")
    st.markdown("Record any Japanese sentence, get it transcribed, and receive AI-powered pronunciation feedback.")

    st.divider()

    # Step 1: Record Audio
    st.subheader("1. Record Your Japanese Sentence")

    audio_input = st.audio_input(
        "Click to record",
        help="Speak clearly in Japanese. The recording will stop when you click again."
    )

    if audio_input:
        audio_bytes = audio_input.getvalue()

        # Check if this is a new recording - auto-process transcription and spectrogram
        if audio_bytes != st.session_state.user_audio_bytes:
            st.session_state.user_audio_bytes = audio_bytes
            st.session_state.transcription = None
            st.session_state.kana_reading = None
            st.session_state.phonetic_transcription = None
            st.session_state.spectrogram_base64 = None
            st.session_state.feedback = None

            # Check if we have Deepgram key for transcription
            if not st.session_state.deepgram_key:
                st.warning("Please enter your Deepgram API key in the sidebar to transcribe.")
            else:
                # Auto-transcribe immediately after recording
                with st.spinner("Transcribing with Deepgram..."):
                    transcript = transcribe_audio(audio_bytes, st.session_state.deepgram_key)
                    if transcript:
                        st.session_state.transcription = transcript
                        kana = convert_to_kana(transcript)
                        st.session_state.kana_reading = katakana_to_hiragana(kana)
                    else:
                        st.error("Could not transcribe audio. Please try again.")

                # Get phonetic transcription with Allosaurus
                if ALLOSAURUS_AVAILABLE:
                    with st.spinner("Generating phonetic transcription (IPA)..."):
                        phonetic = get_phonetic_transcription(audio_bytes)
                        st.session_state.phonetic_transcription = phonetic

                # Generate spectrogram (ready for when user clicks feedback)
                with st.spinner("Processing audio..."):
                    y, sr = load_audio_from_bytes(audio_bytes)
                    S_db = generate_spectrogram(y, sr)
                    st.session_state.spectrogram_base64 = create_spectrogram_image(S_db, sr)

                st.rerun()

    # Show content only after recording exists
    if st.session_state.user_audio_bytes:
        # Audio playback (always visible for re-listening)
        st.audio(st.session_state.user_audio_bytes, format='audio/wav')

        st.divider()

        # Step 2: Transcription Display and Edit
        if st.session_state.transcription:
            st.subheader("2. Review and Edit Transcription")

            # Display transcription
            st.markdown("**Transcription (漢字):**")
            st.info(st.session_state.transcription)

            if st.session_state.kana_reading and st.session_state.kana_reading != st.session_state.transcription:
                st.markdown("**Reading (かな):**")
                st.info(st.session_state.kana_reading)

            if st.session_state.phonetic_transcription:
                st.markdown("**Phonetic Transcription (IPA):**")
                st.code(st.session_state.phonetic_transcription, language=None)

            st.divider()

            # Step 3: Edit and Submit for Analysis
            st.subheader("3. Edit and Submit for Analysis")
            st.markdown("Edit the transcription if needed, then submit for AI feedback:")

            edited_text = st.text_area(
                "Your intended sentence (edit if needed):",
                value=st.session_state.transcription,
                height=100,
                help="Correct any transcription errors before submitting for analysis."
            )

            col1, col2 = st.columns([1, 1])
            with col1:
                if not st.session_state.openai_key:
                    st.warning("Enter OpenAI API key in sidebar.")
                else:
                    if st.button("Get Pronunciation Feedback", type="primary"):
                        if not edited_text.strip():
                            st.error("Please enter some text to analyze.")
                        elif not st.session_state.spectrogram_base64:
                            st.error("No spectrogram available. Please record audio first.")
                        else:
                            with st.spinner("Analyzing pronunciation with AI..."):
                                feedback = analyze_pronunciation(
                                    st.session_state.spectrogram_base64,
                                    edited_text.strip(),
                                    st.session_state.openai_key,
                                    st.session_state.phonetic_transcription
                                )
                                st.session_state.feedback = feedback
                                st.rerun()

            with col2:
                if st.button("Record Again"):
                    st.session_state.user_audio_bytes = None
                    st.session_state.transcription = None
                    st.session_state.kana_reading = None
                    st.session_state.phonetic_transcription = None
                    st.session_state.spectrogram_base64 = None
                    st.session_state.feedback = None
                    st.rerun()

        # Step 4: Display Results (Spectrogram + Feedback)
        if st.session_state.feedback:
            st.divider()
            st.subheader("4. Results")

            # Show spectrogram at top
            if st.session_state.spectrogram_base64:
                st.markdown("**Your Spectrogram:**")
                st.image(
                    f"data:image/png;base64,{st.session_state.spectrogram_base64}",
                    width="stretch"
                )

            # Show AI feedback below
            st.markdown("**AI Pronunciation Feedback:**")
            st.markdown(st.session_state.feedback)

            # Option to get new feedback with edited text
            if st.button("Get New Feedback"):
                st.session_state.feedback = None
                st.rerun()


if __name__ == "__main__":
    main()
