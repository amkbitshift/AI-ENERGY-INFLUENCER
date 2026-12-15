
import asyncio
from pathlib import Path
import edge_tts

OUTPUT_DIR = Path("output/voice_tests")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VOICE_TESTS = {
    "english": {
        "voice": "en-US-JennyNeural",
        "text": "Hello! Welcome to your daily update on artificial intelligence and energy technology."
    },
    "hindi": {
        "voice": "hi-IN-SwaraNeural",
        "text": "नमस्ते! आज हम ऊर्जा और कृत्रिम बुद्धिमत्ता की दुनिया की नई खबरें जानेंगे।"
    },
    "malayalam": {
        "voice": "ml-IN-MidhunNeural",
        "text": "നമസ്കാരം! ഇന്ന് ഊർജ്ജ മേഖലയിലെ പുതിയ സാങ്കേതികവിദ്യകളെക്കുറിച്ച് നമുക്ക് അറിയാം."
    }
}

async def generate_voice(language, details):
    output_file = OUTPUT_DIR / f"{language}.mp3"

    try:
        communicate = edge_tts.Communicate(
            text=details["text"],
            voice=details["voice"]
        )

        await communicate.save(str(output_file))

        print(f"SUCCESS: {language} audio saved to {output_file}")

    except Exception as error:
        print(f"FAILED: {language}: {error}")

async def main():
    for language, details in VOICE_TESTS.items():
        await generate_voice(language, details)

if __name__ == "__main__":
    asyncio.run(main())
