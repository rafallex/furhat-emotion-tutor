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

Training was done in two phases: first a linear-probing warmup where everything but the classification head is frozen, then full fine-tuning of the backbone. Inputs are 224×224, normalised to [-1, 1]. Augmentation during training is horizontal flips, colour jitter, small affine and perspective jitter, and random erasing; validation and test use only resize plus normalise. The split is stratified 80/20 with a fixed seed.

On the RAF-DB test set (2154 images, four classes):

| class    | precision | recall | f1   | support |
|----------|-----------|--------|------|---------|
| angry    | 0.92      | 0.94   | 0.93 | 329     |
| happy    | 0.98      | 0.97   | 0.97 | 1185    |
| neutral  | 0.94      | 0.97   | 0.95 | 478     |
| sad      | 0.91      | 0.83   | 0.87 | 162     |
| **accuracy** |       |        | **0.96** | 2154 |

Full report and the confusion matrix are in `output/`. Sad is the weakest class, which matches the usual RAF-DB difficulty and its small support.

## How the mood reaches the conversation

`mainInterview.py` keeps a mapping from each emotion to a short guidance string (`MOOD_PROMPT_MAPS`). When the detected mood is, say, `angry`, the prompt that goes to Gemini tells it to validate and de-escalate before solving anything; `happy` gets a more energetic, challenge-y tone, and so on. If the vision service is unreachable or no face is found, it falls back to `neutral` rather than failing the turn. There's also a `MOOD_CLASSIFIER_ENABLED` switch to run the dialogue without the camera at all, which is handy when developing on a machine without the model.

Gesture selection runs in its own isolated Gemini chat so conversation context doesn't leak into it. It's handed the current gesture list from `furhat.get_gestures()` and asked to return one name; anything off-list falls back to a nod.

## Layout

```
.
├── mainInterview.py            # dialogue loop: Furhat + Gemini + mood polling
├── try_gestures.py             # tiny script to list/test Furhat gestures
├── requirements.txt
├── skill/
│   └── furhat-remote-api.skill # Furhat Remote API skill to import into the SDK
├── visionSystem/
│   └── emotion_api.py          # FastAPI /mood service (model loaded here)
└── output/
    ├── facial-emotion-recognition-raf-db.ipynb  # training notebook
    ├── classification_report.txt
    ├── confusion_matrix.png
    └── loss_over_epochs.png
```

The trained weights and the `.env` file are git-ignored. The notebook saves `vit_rafdb_4class.pth`; drop it into `visionSystem/` before running the vision service.

## Running it

You need the Furhat SDK (a virtual robot is fine), a webcam, and a Google Gemini API key.

1. Import `skill/furhat-remote-api.skill` into the Furhat SDK and start a robot with the Remote API skill enabled.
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

This is a fork of the group repository. The README and the description below cover the project as a whole, with the emotion model and vision service being the parts I worked on directly.
