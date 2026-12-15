
import asyncio
import edge_tts


async def main():

    print("Checking available Edge TTS voices...\n")

    voices = await edge_tts.list_voices()

    languages = ["en-US", "hi-IN", "ml-IN"]

    for language in languages:

        print(f"\n--- {language} VOICES ---")

        matching = [
            voice for voice in voices
            if voice.get("Locale") == language
        ]

        if not matching:
            print("No voices found.")
            continue

        for voice in matching:
            print(
                "Name:", voice.get("ShortName"),
                "| Gender:", voice.get("Gender")
            )


if __name__ == "__main__":
    asyncio.run(main())
