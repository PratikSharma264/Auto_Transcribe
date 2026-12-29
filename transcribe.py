"""Run OpenAI Whisper large-v3-turbo locally with Transformers."""

from transcribe_local_common import main


if __name__ == "__main__":
    raise SystemExit(
        main(
            model_id="openai/whisper-large-v3-turbo",
            default_output="transcripts_whisper_large_v3_turbo.csv",
            generate_kwargs={"language": "nepali", "task": "transcribe"},
        )
    )
