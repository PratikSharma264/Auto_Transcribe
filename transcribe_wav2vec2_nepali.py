"""Run a Nepali Wav2Vec2/XLS-R CTC model locally."""

from transcribe_local_common import main


if __name__ == "__main__":
    raise SystemExit(
        main(
            model_id="sumanpaudel1997/nepali-asr-xlsr-53",
            default_output="transcripts_wav2vec2_nepali.csv",
            default_device="cuda",
            architecture="ctc",
        )
    )
