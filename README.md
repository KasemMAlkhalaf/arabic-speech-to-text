# Arabic Dialect Speech-to-Text

Upload a video or a voice note, or record yourself in the browser: spoken Arabic, Syrian and other dialects included, comes back as text with a timestamp for every segment, ready to copy or to download as SRT subtitles.

**Live demo: [speech.kasemalkhalaf.org](https://speech.kasemalkhalaf.org)**

![A one-minute Syrian recording transcribed with timed segments](docs/transcript.png)

## Picking the model by measurement

Most speech models are trained on Modern Standard Arabic and struggle with how people actually talk. I compared four Whisper checkpoints on 200 clips of spoken dialect that none of them was trained on (the test split of the Lahgtna dataset): 80 Syrian, and 40 each Lebanese, Palestinian and Egyptian. Text is normalised before scoring (diacritics, letter variants and punctuation removed), and speed is measured on 2 CPU threads, the size of the server.

| Model | WER, all | Syrian | Lebanese | Palestinian | Egyptian | CER | Seconds per audio minute |
|---|---|---|---|---|---|---|---|
| **Whisper small, fine-tuned on 13 dialects** | **30%** | **30%** | **34%** | **28%** | **26%** | **12%** | 15 |
| Whisper small (OpenAI) | 51% | 51% | 65% | 47% | 44% | 23% | 18 |
| Whisper small, fine-tuned on Levantine | 52% | 50% | 60% | 47% | 51% | 23% | 17 |
| Whisper base (OpenAI) | 69% | 67% | 78% | 64% | 68% | 31% | 5 |

The dialect model makes about half the errors of the original Whisper small at the same speed, so the site runs it. One caveat in the open: it was fine-tuned on the training split of the same dataset, so these are other clips of the same kind of speech, which favours it in this test.

Dialects have no fixed spelling (هلق and هلأ are both right), so word error rate is harsh on them; the character error rate, 14% on Syrian speech, is closer to how readable the text is.

![The comparison on the site](docs/full.png)

## How it works

- **Audio.** The sound is taken out of the video and resampled to 16 kHz; voice activity detection skips long silences.
- **Model.** The chosen checkpoint is converted to CTranslate2 with int8 weights and run with faster-whisper, greedy decoding, on the CPU: no GPU, about four times faster than real time.
- **A queue for a small server.** One worker transcribes one file at a time; others wait in a short queue and see their position, and each visitor has an hourly limit. Recordings are capped at three minutes.
- **Privacy.** The uploaded file is deleted as soon as its audio is read, and the transcript is removed from the server after an hour.

The site is a small Django app without a database, in a Docker container.

## Built with

Python · faster-whisper · CTranslate2 · Django · jiwer · Docker

Evaluation data: [Lahgtna](https://huggingface.co/datasets/oddadmix/lahgtna-v3-small). Model: [oddadmix/whisper-small-arabic-dialectal-v2](https://huggingface.co/oddadmix/whisper-small-arabic-dialectal-v2) (Apache 2.0).

[Portfolio](https://kasemalkhalaf.org)
