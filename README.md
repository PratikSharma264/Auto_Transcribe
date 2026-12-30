# Nepali clip transcription

This project transcribes Nepali audio clips locally. The default runner uses Hugging Face Transformers with `openai/whisper-large-v3-turbo`; four additional local runners are available for model comparison. Audio files are read recursively from `clips/` and results are checkpointed to CSV after each clip.

## Setup (Windows PowerShell)

```powershell
py -m venv .venv-local-asr
.\.venv-local-asr\Scripts\Activate.ps1
py -m pip install -r requirements.txt
```

For the Dragneel Whisper Medium CTranslate2 runner on Windows with CUDA, also install the CUDA 12 cuBLAS runtime:
The Requirement has already been added in the requirements file.

Each model is downloaded from Hugging Face on its first run and cached locally, so an internet connection is needed for the initial download. Later runs use the local cache. PyTorch CUDA is used when available for runners configured with automatic device selection. The Wav2Vec2 runner defaults to CUDA and can be switched to CPU with `--device cpu`.

## Transcribe clips

Run the default Whisper model:

```powershell
py .\transcribe.py
```

Available runners and their default output files:

| Runner | Model | Output CSV | Default device |
| --- | --- | --- | --- |
| `transcribe.py` | `openai/whisper-large-v3-turbo` | `transcripts_whisper_large_v3_turbo.csv` | Automatic |
| `transcribe_dragneel_nepali.py` | `Dragneel/whisper-small-nepali` | `transcripts_dragneel_nepali.csv` | Automatic |
| `transcribe_ngo_nepali_v2.py` | NGO Nepali Whisper v2 | `transcripts_ngo_nepali_v2.csv` | CUDA |
| `transcribe_wav2vec2_nepali.py` | `sumanpaudel1997/nepali-asr-xlsr-53` | `transcripts_wav2vec2_nepali.csv` | CUDA |
| `transcribe_dragneel_wispher_medium.py` | `Dragneel/whisper-medium-nepali-openslr-ct2` | `transcripts_dragneel_whisper_medium.csv` | CPU (CUDA optional) |

Wav2Vec2 uses a Nepali-finetuned XLS-R CTC checkpoint. Its model card describes the training data and published benchmark results: [Nepali ASR XLS-R 53](https://huggingface.co/sumanpaudel1997/nepali-asr-xlsr-53).

The Dragneel medium checkpoint is in CTranslate2 format and runs through `faster-whisper`, not the Transformers loader. It defaults to CPU with int8; run `py .\transcribe_dragneel_wispher_medium.py --device cuda` to request GPU inference. `requirements-local-asr.txt` installs NVIDIA CUDA 12 cuBLAS for this backend, and the shared loader adds its DLL folder to the Windows search path. Restart Python after installing the package. The Hugging Face symlink warning on Windows is informational and does not prevent inference. CTranslate2 also needs cuDNN 9; see the [faster-whisper GPU setup](https://github.com/SYSTRAN/faster-whisper#gpu) if CUDA reports a missing library. The CUDA-enabled PyTorch package alone does not supply CTranslate2's CUDA 12 cuBLAS runtime.

Examples for selecting a model, device, clip limit, or paths:

```powershell
py .\transcribe_wav2vec2_nepali.py --device cuda
py .\transcribe_wav2vec2_nepali.py --device cpu
py .\transcribe_dragneel_wispher_medium.py
py .\transcribe_dragneel_wispher_medium.py --device cuda
py .\transcribe.py --limit 10
py .\transcribe.py --input-dir .\clips --output .\transcripts_whisper_large_v3_turbo.csv
```

Successful rows are skipped on reruns and failed rows are retried. Each CSV row stores the clip filename, transcript, status, and error text. If Windows reports `PermissionError` while replacing a CSV, close that CSV in Excel or another app and rerun the command. The runner retries brief file locks; the last successfully saved checkpoint remains available if the file stays locked.

## CUDA on Windows

The generic `torch` requirement can install a CPU-only build. To reinstall the CUDA build in the activated environment on the RTX 4060 setup, run:

```powershell
python -m pip install --upgrade --force-reinstall torch==2.12.0 torchvision==0.27.0 --index-url https://download.pytorch.org/whl/cu132
```

Confirm CUDA is visible before selecting it:

```powershell
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
```

## Ground-truth evaluation (TSV_files, 2026-12-30)

All five model CSV files contain 1,873 rows. Every row is marked `done`, and no transcript is empty, including the new Dragneel Whisper Medium output.

| Model output | Rows | Done | Failed | Empty transcripts |
| --- | ---: | ---: | ---: | ---: |
| `transcripts_whisper_large_v3_turbo.csv` | 1,873 | 1,873 | 0 | 0 |
| `transcripts_dragneel_nepali.csv` | 1,873 | 1,873 | 0 | 0 |
| `transcripts_ngo_nepali_v2.csv` | 1,873 | 1,873 | 0 | 0 |
| `transcripts_wav2vec2_nepali.csv` | 1,873 | 1,873 | 0 | 0 |
| `transcripts_dragneel_whisper_medium.csv` | 1,873 | 1,873 | 0 | 0 |

The reference files in `TSV_files/` come from the [Common Voice 28 Nepali dataset on Mozilla Data Collective](https://mozilladatacollective.com/datasets/cmxntzxrv005s06mnkb8ycz8q). Each model CSV has 1,873 completed rows. `validated.tsv` contains 1,207 clips, including every clip in `dev.tsv`, `test.tsv`, and `train.tsv`. Those three splits are disjoint and cover 989 clips. The remaining 218 validated clips are not in those named splits.

### Held-out test split

`test.tsv` is the clearest split for comparing the models on held-out reference clips. All 290 test clips matched each model CSV.

| Model output | Exact normalized matches | WER | CER |
| --- | ---: | ---: | ---: |
| `transcripts_whisper_large_v3_turbo.csv` | 0 / 290 (0.00%) | 98.81% | 53.99% |
| `transcripts_dragneel_nepali.csv` | 1 / 290 (0.34%) | 78.04% | 28.43% |
| `transcripts_ngo_nepali_v2.csv` | 88 / 290 (30.34%) | 24.91% | 5.79% |
| `transcripts_wav2vec2_nepali.csv` | 8 / 290 (2.76%) | 58.46% | 11.17% |
| `transcripts_dragneel_whisper_medium.csv` | 39 / 290 (13.45%) | 38.42% | 9.46% |

### All validated references

This broader score uses all 1,207 rows in `validated.tsv`, not only the named test split.

| Model output | Exact normalized matches | WER | CER |
| --- | ---: | ---: | ---: |
| `transcripts_whisper_large_v3_turbo.csv` | 9 / 1,207 (0.75%) | 93.63% | 48.49% |
| `transcripts_dragneel_nepali.csv` | 16 / 1,207 (1.33%) | 73.72% | 24.49% |
| `transcripts_ngo_nepali_v2.csv` | 363 / 1,207 (30.07%) | 24.85% | 5.66% |
| `transcripts_wav2vec2_nepali.csv` | 93 / 1,207 (7.71%) | 56.93% | 10.92% |
| `transcripts_dragneel_whisper_medium.csv` | 223 / 1,207 (18.48%) | 37.05% | 8.98% |

Across both scopes, NGO Nepali v2 has the lowest WER and CER and the most exact normalized matches. Dragneel Whisper Medium is second by WER and CER on both `test.tsv` and the full validated set. Wav2Vec2 follows it on WER/CER. Whisper large-v3-turbo and Dragneel Small have higher error rates against these references. These are corpus-level edit-rate scores; WER can exceed 100% when insertions add more word errors than the number of reference words.

### Other Common Voice categories

`invalidated.tsv` and `other.tsv` cover the remaining 666 clips, but they are not the validated reference set. Their transcripts can be useful for exploratory checks; scores below should not be treated as reliable accuracy rankings.

| Model output | Invalidated WER / CER (90 clips) | Other WER / CER (576 clips) |
| --- | ---: | ---: |
| `transcripts_whisper_large_v3_turbo.csv` | 96.47% / 65.00% | 107.76% / 60.30% |
| `transcripts_dragneel_nepali.csv` | 77.39% / 30.34% | 69.48% / 31.79% |
| `transcripts_ngo_nepali_v2.csv` | 47.35% / 17.35% | 29.30% / 8.64% |
| `transcripts_wav2vec2_nepali.csv` | 68.90% / 20.99% | 57.67% / 12.37% |
| `transcripts_dragneel_whisper_medium.csv` | 48.94% / 16.82% | 37.87% / 10.44% |

### How the scores were calculated

The evaluator joins rows by clip basename. It normalizes text with Unicode NFC, removes zero-width joiners and punctuation, and normalizes whitespace. Exact match means the entire normalized hypothesis equals the normalized reference. WER uses whitespace-delimited words; CER compares characters after spaces are removed. WER and CER are micro-averaged by summing edit counts and reference units across matched clips. Failed transcripts are counted as empty hypotheses.

### Qualitative transcript review

In addition to WER/CER, the actual Nepali text was compared with the references on a 12-clip sample from `test.tsv`. This was a text-to-reference review; the audio itself was not listened to. In this sample, NGO Nepali v2 most often preserved the full sentence in readable Nepali. Dragneel Whisper Medium was generally understandable and was the next closest, but it sometimes changed word endings or meaning. Wav2Vec2 often retained the general sound of the sentence but merged words or lost sounds. Dragneel Small had more phonetic spelling errors, while Whisper large-v3-turbo had the most garbled lines and sometimes returned Latin-script Nepali.

Examples from the sample:

| Reference | NGO Nepali v2 | Dragneel Whisper Medium | Observation |
| --- | --- | --- | --- |
| `हामी सकेसम्म तिमीहरुलाई सहयोग गर्न प्रयास गर्नेछौँ ।` | `हामी सकेसम्म तिमीहरुलाई सहयोग गर्न प्रयास गर्नेछौँ।` | `हामी सकेसम्म तिमीहरूलाई सहयोग गर्न प्रयास गर्नेछन्।` | NGO keeps the sentence; Medium changes the verb ending from “we will” to “they will.” |
| `उनी त्यो बाटो नगई पश्चिमतर्फको ढोकाबाट बाहिर निस्कन खोजे ।` | `उनी त्यो बाटो नगई पश्चिमतर्फको ढोकाबाट बाहिर निस्किन खोजे।` | `उनी त्योबाट नभई पश्चिमतर्फको ढोकाबाट बाहिर निस्किन खोजे।` | NGO stays close to the reference; Medium changes `नगई` to `नभई`, which changes the meaning. |
| `हाहा ल भाइ, रमाइलो गर ।` | `हाहा ल भाइ, रमाइलो भर।` | `हाहाला भाइ रहाएलबार` | NGO has a one-word sound substitution; Medium is substantially less readable here. |
| `सम्पुर्ण मित्रहरुमा शुभ बिहानी है।` | `सम्पूर्ण मित्रहरुमा शुभ बिहानी है।` | `सम्पूर्ण मित्रहरूमा शुभ बिहानी है` | Both outputs are readable; they use the standard spelling `सम्पूर्ण` where the reference has `सम्पुर्ण`. |

This small sample agrees with the aggregate ranking, but it is not a full manual audit. Common Voice references can contain spelling and spacing variants, and differences from a reference do not always mean the model output is linguistically worse.

Reproduce the test-split evaluation:

```powershell
python .\evaluate_transcripts.py --references .\TSV_files\test.tsv
```

Score all five models against the full validated set:

```powershell
python .\evaluate_transcripts.py --references .\TSV_files\validated.tsv
```

The evaluator is configured to score all five CSVs by default after each output file exists. To score one model, add `--transcripts`:

```powershell
python .\evaluate_transcripts.py --references .\TSV_files\test.tsv --transcripts .\transcripts_wav2vec2_nepali.csv
```

The included TSVs are from Common Voice and may overlap with model training data. The results show correctness against these provided references; they do not establish performance on unseen speakers or unseen sentences.
