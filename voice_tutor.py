import speech_recognition as sr
import win32com.client
import tempfile
import os


def speech_to_text(audio_file, model_size=None):
    recognizer = sr.Recognizer()

    try:
        audio_file.seek(0)

        with sr.AudioFile(audio_file) as source:
            audio = recognizer.record(source)

        text = recognizer.recognize_google(
            audio,
            language="en-IN"
        )

        return {
            "success": True,
            "text": text.strip(),
            "error": ""
        }

    except sr.UnknownValueError:
        return {
            "success": False,
            "text": "",
            "error": "I couldn't understand the audio clearly. Please try again."
        }

    except sr.RequestError as error:
        return {
            "success": False,
            "text": "",
            "error": f"Speech recognition service is unavailable: {error}"
        }

    except Exception as error:
        return {
            "success": False,
            "text": "",
            "error": f"Voice processing failed: {error}"
        }


def text_to_speech(text):
    if not text or not text.strip():
        return None

    try:
        speaker = win32com.client.Dispatch("SAPI.SpVoice")

        # Use the default Windows voice
        speaker.Volume = 100
        speaker.Rate = 0

        # Create temporary WAV file
        temp_file = tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".wav"
        )

        audio_path = temp_file.name
        temp_file.close()

        # SAPI file stream
        file_stream = win32com.client.Dispatch("SAPI.SpFileStream")

        file_stream.Open(
            audio_path,
            3,
            False
        )

        speaker.AudioOutputStream = file_stream

        speaker.Speak(text)

        file_stream.Close()

        # Reset audio output
        speaker.AudioOutputStream = None

        if os.path.exists(audio_path) and os.path.getsize(audio_path) > 0:
            return audio_path

        return None

    except Exception as error:
        print(f"TTS Error: {error}")
        return None


def get_audio_bytes(audio_path):
    if audio_path is None:
        return None

    if not os.path.exists(audio_path):
        return None

    with open(audio_path, "rb") as audio_file:
        return audio_file.read()


def create_voice_response(audio_file, answer_text):
    question_result = speech_to_text(audio_file)

    return {
        "question": question_result.get("text", ""),
        "answer": answer_text
    }