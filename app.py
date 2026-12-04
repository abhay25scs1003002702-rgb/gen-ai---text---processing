# ==========================================
# STEP 1: INSTALL & IMPORT
# ==========================================
!pip install -q gradio transformers torch sentencepiece autocorrect

import gradio as gr
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from autocorrect import Speller

# ==========================================
# STEP 2: LOAD MODELS
# ==========================================
print("⏳ Loading models... (This takes 2-3 minutes on first run)")
spell = Speller(lang='en')

# Generation Model (FLAN-T5)
gen_tok = AutoTokenizer.from_pretrained("google/flan-t5-base")
gen_mod = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")

# Summarisation Model (BART)
sum_tok = AutoTokenizer.from_pretrained("facebook/bart-large-cnn")
sum_mod = AutoModelForSeq2SeqLM.from_pretrained("facebook/bart-large-cnn")

# Multilingual Translation Model (NLLB-200)
nllb_tok = AutoTokenizer.from_pretrained("facebook/nllb-200-distilled-600M")
nllb_mod = AutoModelForSeq2SeqLM.from_pretrained("facebook/nllb-200-distilled-600M")

# Language codes for NLLB
LANG_CODES = {
    "Hindi": "hin_Deva",
    "Bengali": "ben_Beng",
    "Tamil": "tam_Taml",
    "Telugu": "tel_Telu",
    "Marathi": "mar_Deva",
    "Gujarati": "guj_Gujr",
    "Kannada": "kan_Knda",
    "Malayalam": "mal_Mlym",
    "Punjabi": "pan_Guru",
    "Odia": "ori_Orya",
    "Assamese": "asm_Beng",
}

print("✅ All models loaded. Ready!")

# ==========================================
# STEP 3: PROCESSING LOGIC
# ==========================================
def process(task, length, target_lang, fix_typos, text):
    if not text or not text.strip():
        return "⚠️ Please enter some text."
    
    text = text.strip()
    
    # Typo correction
    if fix_typos:
        fixed = spell(text)
        if fixed != text:
            text = fixed

    try:
        if task == "Text Generation":
            tokens = {"Short": 100, "Medium": 250, "Long": 400}[length]
            min_t = {"Short": 30, "Medium": 80, "Long": 150}[length]
            prompt = f"Explain the following topic in a {length.lower()} paragraph: {text}"
            inp = gen_tok(prompt, return_tensors="pt", truncation=True, max_length=512)
            out = gen_mod.generate(
                **inp, max_length=tokens, min_length=min_t,
                do_sample=True, temperature=0.7, top_p=0.9,
                repetition_penalty=1.3
            )
            return gen_tok.decode(out[0], skip_special_tokens=True)

        elif task == "Text Summarisation":
            max_l = {"Short": 60, "Medium": 120, "Long": 200}[length]
            inp = sum_tok(text, return_tensors="pt", max_length=1024, truncation=True)
            out = sum_mod.generate(inp["input_ids"], max_length=max_l, min_length=20, num_beams=4)
            return sum_tok.decode(out[0], skip_special_tokens=True)

        elif task == "Translation":
            lang_code = LANG_CODES[target_lang]
            inputs = nllb_tok(text, return_tensors="pt", truncation=True, max_length=512)
            translated = nllb_mod.generate(
                **inputs,
                forced_bos_token_id=nllb_tok.convert_tokens_to_ids(lang_code),
                max_length=200
            )
            return nllb_tok.decode(translated[0], skip_special_tokens=True)

    except Exception as e:
        return f"❌ Error: {e}"

# ==========================================
# STEP 4: GRADIO INTERFACE
# ==========================================
demo = gr.Interface(
    fn=process,
    inputs=[
        gr.Dropdown(
            ["Text Generation", "Text Summarisation", "Translation"],
            label="Select Task",
            value="Translation"
        ),
        gr.Radio(["Short", "Medium", "Long"], label="Output Length", value="Medium"),
        gr.Dropdown(
            list(LANG_CODES.keys()),
            label="Target Language (for Translation only)",
            value="Hindi"
        ),
        gr.Checkbox(label="Auto-correct typos", value=True),
        gr.Textbox(lines=6, label="Enter your text")
    ],
    outputs=gr.Textbox(lines=8, label="AI Output"),
    title="🌍 Multilingual GenAI Assistant",
    description="FLAN-T5 (Generation) | BART (Summarisation) | NLLB-200 (Multilingual Translation)",
    theme="soft"
)

# ==========================================
# STEP 5: LAUNCH WITH PUBLIC LINK
# ==========================================
demo.launch(share=True, debug=False)
