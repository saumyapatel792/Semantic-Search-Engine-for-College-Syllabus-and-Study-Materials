import sys
import requests
import time

def main():
    if len(sys.argv) < 2:
        print("Error: Missing audio file path")
        sys.exit(1)
        
    audio_path = sys.argv[1]
    openai_key = sys.argv[2] if len(sys.argv) > 2 else ""
    hf_token = sys.argv[3] if len(sys.argv) > 3 else ""
    
    # 1. Try Google Speech Recognition (Free, no keys required) first!
    try:
        import speech_recognition as sr
        r = sr.Recognizer()
        with sr.AudioFile(audio_path) as source:
            audio = r.record(source)
        # Call Google Speech API (free wrapper)
        text = r.recognize_google(audio)
        if text.strip():
            print(text.strip())
            sys.exit(0)
    except Exception as e:
        # If Google fails or file is not WAV/compatible, proceed to model APIs
        pass

    # 2. Proceed to API models if Google fallback failed or format is not WAV
    try:
        with open(audio_path, "rb") as f:
            audio_bytes = f.read()
            
        mime_type = "audio/wav"
        if audio_path.endswith(".webm"):
            mime_type = "audio/webm"
            
        # A. OpenAI API
        if openai_key.strip() and openai_key != "None" and len(openai_key.strip()) > 5:
            url = "https://api.openai.com/v1/audio/transcriptions"
            headers = {"Authorization": f"Bearer {openai_key}"}
            files = {
                "file": ("audio.wav", audio_bytes, mime_type)
            }
            data = {
                "model": "whisper-1"
            }
            response = requests.post(url, headers=headers, files=files, data=data, timeout=30)
            if response.status_code == 200:
                print(response.json().get("text", "").strip())
                sys.exit(0)
            else:
                print(f"Error: OpenAI transcription failed: {response.text}")
                sys.exit(1)
        else:
            # B. Hugging Face Router
            url = "https://router.huggingface.co/hf-inference/models/openai/whisper-large-v3-turbo"
            headers = {}
            if hf_token.strip() and hf_token != "None" and len(hf_token.strip()) > 5:
                headers["Authorization"] = f"Bearer {hf_token}"
            else:
                # No token provided
                print("Error: No API key or Hugging Face Token provided. Please enter your credentials in the sidebar for Whisper, or record a standard WAV voice input for free Google speech fallback.")
                sys.exit(1)
                
            max_retries = 5
            for i in range(max_retries):
                response = requests.post(url, headers=headers, data=audio_bytes, timeout=30)
                if response.status_code == 200:
                    print(response.json().get("text", "").strip())
                    sys.exit(0)
                
                res_json = {}
                try:
                    res_json = response.json()
                except:
                    pass
                    
                if response.status_code == 503 and "loading" in res_json.get("error", "").lower():
                    est_time = res_json.get("estimated_time", 5)
                    time.sleep(min(est_time, 5))
                    continue
                else:
                    print(f"Error: Hugging Face failed (status {response.status_code}): {response.text}")
                    sys.exit(1)
            print("Error: Hugging Face model loading timed out")
            sys.exit(1)
            
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
