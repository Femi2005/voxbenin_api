from fastapi import FastAPI, UploadFile, File, Form
import torch
import soundfile as sf
from transformers import (
    Wav2Vec2ForCTC, Wav2Vec2Processor,
    WhisperForConditionalGeneration, WhisperProcessor,
    AutoTokenizer, AutoModelForSeq2SeqLM
)
import tempfile

app = FastAPI(title="API VoxBénin")

# -------------------------------
# Détection du device
# -------------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"

# -------------------------------
# Modèles transcription
# -------------------------------

# Français (Wav2Vec2)
processor_fr = Wav2Vec2Processor.from_pretrained("jonatasgrosman/wav2vec2-large-xlsr-53-french")
model_fr = Wav2Vec2ForCTC.from_pretrained("jonatasgrosman/wav2vec2-large-xlsr-53-french").to(device)

# Anglais (Wav2Vec2)
processor_en = Wav2Vec2Processor.from_pretrained("jonatasgrosman/wav2vec2-large-english")
model_en = Wav2Vec2ForCTC.from_pretrained("jonatasgrosman/wav2vec2-large-english").to(device)

# Bariba (Whisper fine-tuné sur Hugging Face)
processor_bar = WhisperProcessor.from_pretrained("knbhk/whisper-small-finetuned-bariba")
model_bar = WhisperForConditionalGeneration.from_pretrained("knbhk/whisper-small-finetuned-bariba").to(device)

# -------------------------------
# Modèles traduction
# -------------------------------

# VoxBénin pour Bariba ↔ FR/EN (HF)
tokenizer_trans = AutoTokenizer.from_pretrained("knbhk/voxbenin_m2m100")
model_trans = AutoModelForSeq2SeqLM.from_pretrained("knbhk/voxbenin_m2m100").to(device)

# M2M100 pour FR ↔ EN
tokenizer_m2m100 = AutoTokenizer.from_pretrained("facebook/m2m100_418M")
model_m2m100 = AutoModelForSeq2SeqLM.from_pretrained("facebook/m2m100_418M").to(device)

# -------------------------------
# Fonctions utilitaires
# -------------------------------
def transcrire(audio_path: str, langue: str) -> str:
    speech, sr = sf.read(audio_path)

    if langue == "fr":
        inputs = processor_fr(speech, sampling_rate=sr, return_tensors="pt", padding=True).input_values.to(device)
        logits = model_fr(inputs).logits
        predicted_ids = torch.argmax(logits, dim=-1)
        return processor_fr.batch_decode(predicted_ids)[0]

    elif langue == "en":
        inputs = processor_en(speech, sampling_rate=sr, return_tensors="pt", padding=True).input_values.to(device)
        logits = model_en(inputs).logits
        predicted_ids = torch.argmax(logits, dim=-1)
        return processor_en.batch_decode(predicted_ids)[0]

    elif langue == "bar":
        inputs = processor_bar(speech, sampling_rate=sr, return_tensors="pt").input_features.to(device)
        generated_ids = model_bar.generate(inputs)
        return processor_bar.batch_decode(generated_ids, skip_special_tokens=True)[0]

    else:
        return "Langue non supportée"

def traduire(texte: str, langue_source: str, langue_cible: str) -> str:
    """
    Traduit le texte depuis langue_source vers langue_cible.
    Utilise voxbenin_m2m100 si source ou cible est Bariba,
    sinon facebook/m2m100_418M pour FR ↔ EN.
    """
    langue_source = langue_source.lower()
    langue_cible = langue_cible.lower()

    if "bar" in [langue_source, langue_cible]:
        # Cas Bariba ↔ FR/EN
        texte_tag = f"<{langue_cible}> {texte}"
        inputs = tokenizer_trans(texte_tag, return_tensors="pt", padding=True, truncation=True).to(device)
        outputs = model_trans.generate(**inputs, max_length=128)
        return tokenizer_trans.decode(outputs[0], skip_special_tokens=True)

    else:
        # Cas FR ↔ EN
        tokenizer_m2m100.src_lang = langue_source
        inputs = tokenizer_m2m100(texte, return_tensors="pt", padding=True, truncation=True).to(device)
        generated_tokens = model_m2m100.generate(
            **inputs, 
            forced_bos_token_id=tokenizer_m2m100.get_lang_id(langue_cible)
        )
        return tokenizer_m2m100.batch_decode(generated_tokens, skip_special_tokens=True)[0]

# -------------------------------
# Endpoint API
# -------------------------------
@app.post("/process_audio/")
async def process_audio(
    file: UploadFile = File(...),
    langue: str = Form(...),
    langue_cible: str = Form(...)
):
    # Sauvegarde temporaire du fichier audio
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(await file.read())
        audio_path = tmp.name

    # Transcription
    texte = transcrire(audio_path, langue.lower())

    # Traduction
    traduction = traduire(texte, langue.lower(), langue_cible.lower())

    return {
        "transcription": texte,
        "traduction": traduction
    }
