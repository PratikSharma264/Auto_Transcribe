"""Run the Nepali-finetuned Whisper Small model locally."""

from transcribe_local_common import main


if __name__ == "__main__":
    raise SystemExit(
        main(
            model_id="Dragneel/whisper-small-nepali",
            default_output="transcripts_dragneel_nepali.csv",
            language="ne",
        )
    )
