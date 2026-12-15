# AI Energy Influencer — System Architecture

\\\mermaid
flowchart TD
    A[Daily Scheduler] --> B[Energy News RSS Collector]
    B --> C[Article Filtering and Fact Checking]
    C --> D[Gemini AI Script Generation]
    D --> E[Multilingual Script Generation]
    E --> F[Text-to-Speech Voice Generation]
    F --> G[AI Presenter and Video Rendering]
    G --> H[9:16 Instagram Reel]
    H --> I[Instagram Publishing Module]
    I --> J[Execution Logs and Error Handling]

    K[Energy and Technology News Sources] --> B
    L[English / Hindi / Malayalam] --> E
    M[FFmpeg] --> G
\\\

## Pipeline overview

1. Collect energy-related news from RSS sources.
2. Filter and verify relevant information before script generation.
3. Use Gemini AI to create a short, informative video script.
4. Generate localized scripts in English, Hindi, and Malayalam.
5. Generate voiceovers using text-to-speech.
6. Render vertical videos with a presenter and captions.
7. Prepare the Reel for Instagram publishing.
8. Record execution status and handle errors.

## Current implementation note

The presenter currently uses a visual overlay; true audio-driven lip-sync is not yet implemented. Instagram publishing and daily scheduling must be configured and tested before they can be claimed as operational.
