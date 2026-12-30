"""Run Dragneel's Nepali Whisper Medium CTranslate2 model locally."""

from transcribe_local_common import main


if __name__ == "__main__":
    raise SystemExit(
        main(
            model_id="Dragneel/whisper-medium-nepali-openslr-ct2",
            default_output="transcripts_dragneel_whisper_medium.csv",
            language="ne",
            default_device="cuda",
            generate_kwargs={"beam_size": 5},
            backend="faster-whisper",
        )
    )
