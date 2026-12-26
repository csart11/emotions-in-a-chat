# Emotions in a Chat

Real-time emotion analysis of a live Twitch chat. Every message is classified
as it arrives by a fine-tuned BERT model into one of five emotions — joy
(*alegría*), anger (*enojo*), sadness (*tristeza*), fear (*miedo*) or neutral —
and a Streamlit dashboard shows the emotional pulse of the chat over the last
minute, updating every second.

This is the earlier project that the emotion block of
[personalidades-twitch](https://github.com/csart11/personalidades-twitch)
builds on: there, the per-message emotion distribution becomes one block of
each chatter's personality profile.

## How it works

```
Twitch IRC (websocket) ──► collector.py ──► chat.csv ──► app.py (Streamlit)
                              │                              ▲
                              ▼                              │
                        model.py (BERT)              config.json
                     classifies each message     (channel + start/stop,
                                                   written by the dashboard)
```

1. **`collector.py`** connects to Twitch IRC over websocket
   (`wss://irc-ws.chat.twitch.tv:443`), joins the channel named in
   `config.json`, and for every `PRIVMSG` classifies the text and appends
   `timestamp, usuario, mensaje, Emoción` to `chat.csv`. It watches
   `config.json` while running, so the channel can be changed or the
   collector stopped from the dashboard without restarting it.
2. **`model.py`** is the classifier: `bert-base-cased` with dropout (0.3) and a
   linear head over the pooled output, 5 classes, `MAX_LEN = 32` (chat
   messages are short). `classify_sentiment(text)` returns the predicted
   class index and its softmax confidence. The reusable wrapper with labels
   and full probability distributions lives in `emociones.py` in the
   personalidades-twitch repo.
3. **`app.py`** is the Streamlit dashboard. It reads `chat.csv`, takes the
   last 60 seconds in 10-second buckets, and draws four Plotly views: message
   count per emotion, emotion distribution, evolution over time, and emotion
   share over time. It also holds the controls — channel name, save, start,
   stop — which it writes to `config.json` for the collector to pick up.

## Model performance

Fine-tuned from `bert-base-cased` on `df_final_emotions.csv` (~34,000 short
texts, 5 classes), stratified 80/20 split, AdamW lr 2e-5, batch 16,
`MAX_LEN = 32`, early stopping on validation loss (best epoch: 1 of 3 run).
Held-out test set: 6,811 examples.

| Emotion | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| joy (*alegría*) | 0.766 | 0.846 | 0.804 | 1,597 |
| anger (*enojo*) | 0.735 | 0.717 | 0.726 | 1,612 |
| sadness (*tristeza*) | 0.756 | 0.657 | 0.703 | 1,310 |
| fear (*miedo*) | 0.561 | 0.725 | 0.632 | 592 |
| neutral | 0.640 | 0.592 | 0.615 | 1,700 |

**Accuracy 0.705 · F1 macro 0.696 · F1 weighted 0.704.** Joy is the easiest
class; neutral is the weakest, as expected for a catch-all class, and fear
has the least training support. Training accuracy kept rising (0.66 → 0.77)
while validation loss worsened after epoch 1, so the saved `best_model.pt`
is the epoch-1 checkpoint — the honest number, not the last one.

## Run it

```bash
pip install -r requirements.txt
```

You need two things that are not in this repo:

- **`best_model.pt`** — the fine-tuned weights, next to `model.py`.
- **A Twitch OAuth token and username** — fill in `ACCESS_TOKEN` and
  `USERNAME` at the top of `collector.py`. Never commit a real token.

Then, in two terminals:

```bash
python collector.py        # connects to IRC, loads BERT, writes chat.csv
streamlit run app.py       # dashboard: pick a channel, press Iniciar
```

A GPU is used automatically when available (`cuda` if present, else `cpu`);
at chat speed, CPU inference per message is workable, GPU is comfortable.

## Files

| File | What it is |
|---|---|
| `model.py` | BERT classifier: architecture, weight loading, `classify_sentiment` |
| `collector.py` | Twitch IRC websocket client; classifies and logs each message |
| `app.py` | Streamlit + Plotly dashboard and collector controls |
| `config.json` | Shared state between dashboard and collector (channel, running/stopped) |
| `requirements.txt` | Direct dependencies only |

## Limitations

- **Weights and training data are not published.** Without `best_model.pt`
  the code shows the full system but cannot classify. Test metrics are in
  Model performance above; the training CSV itself is not in the repo.
- **Short, noisy text.** `MAX_LEN = 32` fits chat messages, but emote spam,
  copypasta and one-word reactions carry little emotion signal; the dashboard
  is best read as an aggregate pulse, not per-message truth.
- **One channel at a time**, and the CSV grows unbounded during a session —
  fine for a stream, not a storage design.
- The dashboard reads the whole `chat.csv` on every refresh (1 s); long
  sessions will eventually make that the bottleneck.
