"""Animated voice assistant: speech in, spoken reply out, with a face that moves.

The package is split so that every stage can be exercised without a microphone
or a speaker:

    audio -> vad -> stt -> llm -> tts -> lipsync -> face

`pipeline.AssistantPipeline` wires the stages together and records how long
each one took.
"""

__version__ = "0.1.0"
