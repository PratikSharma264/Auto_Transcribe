"""Run the Nepali-finetuned Whisper Large V3 Turbo model locally."""

from transcribe_local_common import main


if __name__ == "__main__":
    raise SystemExit(
        main(
            model_id="nepalgetonline/ngo-nepali-asr-v2",
            default_output="transcripts_ngo_nepali_v2.csv",
            default_device="cuda",
        )
    )
