# Emotion-Aware Furhat Study Assistant

Group project for **1MD032 Intelligent Interactive Systems** (M.Sc. in Image Analysis and Machine Learning, Uppsala University). The Furhat robot acts as a study tutor: it talks to a student about whatever they're working on, reads their facial expression from a webcam, and shifts its tone and gestures depending on how the student seems to be feeling.

My part of the work was the vision side, the emotion classifier and the API that serves it. The conversation logic and Furhat integration were built together with the group.

## How it fits together

Three pieces run at the same time:

- **Vision service** (`visionSystem/emotion_api.py`) — a FastAPI server that grabs frames from the webcam in a background thread, detects the largest face with a Haar cascade, runs the emotion model on it, and keeps the latest prediction in memory. A single `GET /mood` returns the current emotion and confidence.
- **Emotion model** (`output/facial-emotion-recognition-raf-db.ipynb`) — a ViT-Base fine-tuned on RAF-DB. The trained weights (`vit_rafdb_4class.pth`) are loaded by the vision service.
- **Dialogue controller** (`mainInterview.py`) — drives the Furhat robot. Each turn it polls `/mood`, injects a mood-specific instruction into the prompt, asks Gemini for a reply, and asks a second Gemini session to pick a fitting gesture from Furhat's gesture list.

The two halves are deliberately decoupled over HTTP, so the vision service can run on whatever machine has the camera and the dialogue loop doesn't block on inference.

## Emotion model

I trained a Vision Transformer (`vit_base_patch16_224` from `timm`, ImageNet pre-trained) on RAF-DB, restricted to four classes that were reliable enough to act on: angry, happy, neutral, sad. RAF-DB's other labels (surprise, disgust, fear) were noisier and dropped.

Training runs in two phases. First a linear-probing warmup (5 epochs) where the whole backbone is frozen and only the classification head learns, then full fine-tuning of the backbone (10 epochs) at a much lower learning rate. Inputs are 224×224, normalised to [-1, 1]. The optimiser is AdamW with weight decay 0.05, a cosine learning-rate schedule, label smoothing 0.1, and stochastic depth (`drop_path_rate=0.1`). Augmentation during training is horizontal flips, colour jitter, small affine and perspective jitter, and random erasing; validation and test use only resize plus normalise. The split is stratified 80/20 with a fixed seed.

The two-phase schedule is what made the model usable. An earlier single-phase run that unfroze the whole backbone from epoch one for 5 epochs topped out at **0.76** test accuracy (that run's report and script are kept in `output/old/`). Warming up the head first, then fine-tuning, took the same architecture on the same data to **0.96**.

On the RAF-DB test set (2154 images, four classes):

| class    | precision | recall | f1   | support |
|----------|-----------|--------|------|---------|
| angry    | 0.92      | 0.94   | 0.93 | 329     |
| happy    | 0.98      | 0.97   | 0.97 | 1185    |
| neutral  | 0.94      | 0.97   | 0.95 | 478     |
| sad      | 0.91      | 0.83   | 0.87 | 162     |
| **accuracy** |       |        | **0.96** | 2154 |

Sad is the weakest class, which matches the usual RAF-DB difficulty and its small support — its 28 errors are split fairly evenly across happy, neutral, and angry.

![Confusion matrix on the RAF-DB test set](output/confusion_matrix.png)

The training curves show the two phases clearly. Validation accuracy plateaus around 0.80 while only the head is training, then climbs to ~0.94 once the backbone is unfrozen at the dotted line:

![Train/validation loss and accuracy across both phases](output/loss_over_epochs.png)

The full classification report is in `output/classification_report.txt`.

## How the mood reaches the conversation

`mainInterview.py` keeps a mapping from each emotion to a short guidance string (`MOOD_PROMPT_MAPS`). When the detected mood is, say, `angry`, the prompt that goes to Gemini tells it to validate and de-escalate before solving anything; `happy` gets a more energetic, challenge-y tone, and so on. If the vision service is unreachable or no face is found, it falls back to `neutral` rather than failing the turn. There's also a `MOOD_CLASSIFIER_ENABLED` switch to run the dialogue without the camera at all, which is handy when developing on a machine without the model.

Gesture selection runs in its own isolated Gemini chat so conversation context doesn't leak into it. It's handed the current gesture list from `furhat.get_gestures()` and asked to return one name; anything off-list falls back to a nod.

## Layout

```
.
├── mainInterview.py            # dialogue loop: Furhat + Gemini + mood polling
├── try_gestures.py             # tiny script to list/test Furhat gestures
├── requirements.txt
├── visionSystem/
│   └── emotion_api.py          # FastAPI /mood service (model loaded here)
└── output/
    ├── facial-emotion-recognition-raf-db.ipynb  # training notebook (two-phase)
    ├── classification_report.txt
    ├── confusion_matrix.png
    ├── loss_over_epochs.png
    └── old/                       # earlier single-phase run (0.76) for comparison
```

The trained weights and the `.env` file are git-ignored. The notebook saves `vit_rafdb_4class.pth`; drop it into `visionSystem/` before running the vision service. To retrain, run the notebook on Kaggle with the RAF-DB dataset attached at `/kaggle/input/raf-db-dataset` (or change `DATASET_DIR` in the first cell); it expects `train_labels.csv`, `test_labels.csv` and the images under `DATASET/train` and `DATASET/test`.

## Running it

You need the Furhat SDK (a virtual robot is fine), a webcam, and a Google Gemini API key.

1. Import the **Furhat Remote API** skill (bundled with the Furhat SDK) and start a robot with the Remote API skill enabled.
2. Set up Python:
   ```bash
   python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Put your key in a `.env` in the project root:
   ```
   API_KEY="your_gemini_key"
   ```
4. Start the vision service (it opens the webcam and serves on `127.0.0.1:8000`):
   ```bash
   cd visionSystem && python emotion_api.py
   ```
   Check it with `curl http://127.0.0.1:8000/mood`.
5. In a second terminal, run the dialogue loop:
   ```bash
   python mainInterview.py
   ```

The main settings live at the top of `mainInterview.py`: `FURHAT_IP`, `QUESTIONS_TO_ASK`, `USE_KEYBOARD` (type instead of speaking), and `MOOD_CLASSIFIER_ENABLED`. The vision service loads the model on CPU by default for loading stability; change `WEBCAM_ID` there if your camera isn't index 0.

## Notes

This is a fork of the group repository. This README covers the project as a whole, with the emotion model and vision service being the parts I worked on directly.
