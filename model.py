from torch import nn
from transformers import BertModel, BertTokenizer
import torch

# --------------------------------------------------
# Configuración
# --------------------------------------------------

N_CLASSES = 5
MAX_LEN = 32

PRE_TRAINED_MODEL_NAME = "bert-base-cased"
MODEL_PATH = "best_model.pt"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Variables globales
tokenizer = None
model = None

# --------------------------------------------------
# Modelo
# --------------------------------------------------

class BERTSentimentClassifier(nn.Module):

    def __init__(self, n_classes):
        super().__init__()

        self.bert = BertModel.from_pretrained(
            PRE_TRAINED_MODEL_NAME
        )

        self.drop = nn.Dropout(0.3)

        self.linear = nn.Linear(
            self.bert.config.hidden_size,
            n_classes
        )

    def forward(self, input_ids, attention_mask):

        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        cls_output = outputs.pooler_output

        x = self.drop(cls_output)

        return self.linear(x)

# --------------------------------------------------
# Cargar modelo
# --------------------------------------------------

def load_model():

    global tokenizer
    global model

    if model is not None:
        return

    print("Cargando modelo...")

    tokenizer = BertTokenizer.from_pretrained(
        PRE_TRAINED_MODEL_NAME
    )

    model = BERTSentimentClassifier(
        N_CLASSES
    )

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=DEVICE
        )
    )

    model.to(DEVICE)

    model.eval()

    print("Modelo cargado correctamente.")

# --------------------------------------------------
# Predicción
# --------------------------------------------------

LABELS = {
    0: "alegría",
    1: "enojo",
    2: "tristeza",
    3: "miedo",
    4: "neutral"
}


def classify_sentiment(text):

    if model is None:
        raise RuntimeError(
            "Debes ejecutar load_model() antes de clasificar."
        )

    encoding = tokenizer(
        text,
        max_length=MAX_LEN,
        truncation=True,
        add_special_tokens=True,
        return_token_type_ids=False,
        padding="max_length",
        return_attention_mask=True,
        return_tensors="pt"
    )

    input_ids = encoding["input_ids"].to(DEVICE)

    attention_mask = encoding["attention_mask"].to(DEVICE)

    with torch.inference_mode():

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        probabilities = torch.softmax(
            outputs,
            dim=1
        )[0]

    prediction = torch.argmax(probabilities).item()

    #emotion = LABELS[prediction]
    emotion = prediction

    confidence = probabilities[prediction].item()

    return emotion, confidence

# --------------------------------------------------
# Prueba
# --------------------------------------------------

if __name__ == "__main__":

    load_model()

    while True:

        text = input("Mensaje: ")

        if text == "":
            break

        emotion, confidence = classify_sentiment(text)

        print(f"Emoción: {emotion}")
        print(f"Confianza: {confidence:.4f}")
        print()