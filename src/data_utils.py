import re
import unicodedata
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DATASET_ID = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
SEED = 42

SYSTEM_PROMPT = (
    "You are a helpful and polite customer support assistant for an online store. "
    "You help customers with orders, payments, refunds, deliveries and account "
    "management. Answer clearly and concisely."
)

REQUIRED_COLS = ["instruction", "response", "category", "intent"]

# 1 - charger dataset 

def load_raw(split: str = "train") -> pd.DataFrame:
    from datasets import load_dataset

    ds = load_dataset(DATASET_ID, split=split)
    return ds.to_pandas()

# 2 - Nettoyage 

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_SPACES = re.compile(r"[ \t]+")
_SPACES_AROUND_NEWLINE = re.compile(r" ?\n ?")
_MANY_NEWLINES = re.compile(r"\n{3,}")
_SPACE_BEFORE_PUNCT = re.compile(r"[ \t]+([,.;:!?])")
_PLACEHOLDER_SPACES = re.compile(r"\{\{\s*(.*?)\s*\}\}")

_QUOTES = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'",
    "\u201c": '"', "\u201d": '"', "\u201e": '"',
    "\u2013": "-", "\u2014": "-", "\u00a0": " ",
})


def clean_text(text) -> str:
   
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_CHARS.sub("", text)
    text = text.translate(_QUOTES)
    text = _MULTI_SPACES.sub(" ", text)
    text = _SPACES_AROUND_NEWLINE.sub("\n", text)
    text = _MANY_NEWLINES.sub("\n\n", text)
    text = _SPACE_BEFORE_PUNCT.sub(r"\1", text)
    text = _PLACEHOLDER_SPACES.sub(r"{{\1}}", text) 
    return text.strip()



def clean_dataframe(df: pd.DataFrame):
 
    df = df.copy()
    report = {"lignes_initiales": len(df)}

    #  Nettoyage du texte
    before = df[["instruction", "response"]].copy()
    for col in ["instruction", "response"]:
        df[col] = df[col].map(clean_text)
    report["textes_modifies_par_le_nettoyage"] = int(
        (before["instruction"] != df["instruction"]).sum()
        + (before["response"] != df["response"]).sum()
    )

    # Valeurs manquantes ou vides
    for col in ["instruction", "response"]:
        df.loc[df[col] == "", col] = pd.NA
    mask_missing = df[REQUIRED_COLS].isna().any(axis=1)
    report["lignes_avec_valeur_manquante"] = int(mask_missing.sum())
    df = df[~mask_missing]

    # Doublons 
    report["doublons_exacts_instruction+response"] = int(
        df.duplicated(subset=["instruction", "response"]).sum()
    )
    df["_key"] = df["instruction"].str.lower()
    report["doublons_instruction"] = int(df.duplicated(subset="_key").sum())
    report["instructions_avec_plusieurs_intents"] = int(
        (df.groupby("_key")["intent"].nunique() > 1).sum()
    )
    report["instructions_avec_plusieurs_reponses"] = int(
        (df.groupby("_key")["response"].nunique() > 1).sum()
    )

    df = df.drop_duplicates(subset="_key", keep="first").drop(columns="_key")

    report["lignes_finales"] = len(df)
    return df.reset_index(drop=True), report

def to_messages(instruction: str, response: str, system_prompt: str = SYSTEM_PROMPT):
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": instruction},
        {"role": "assistant", "content": response},
    ]

def build_prompt(tokenizer, instruction: str, system_prompt: str = SYSTEM_PROMPT) -> str:
    
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": instruction},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def add_chat_format(df: pd.DataFrame, tokenizer, system_prompt: str = SYSTEM_PROMPT):
    
    df = df.copy()
    df["messages"] = [
        to_messages(i, r, system_prompt)
        for i, r in zip(df["instruction"], df["response"])
    ]
    df["text"] = [
        tokenizer.apply_chat_template(m, tokenize=False) for m in df["messages"]
    ]
    return df

def token_lengths(df: pd.DataFrame, tokenizer, col: str = "text") -> pd.Series:
    ids = tokenizer(df[col].tolist(), add_special_tokens=False)["input_ids"]
    return pd.Series([len(x) for x in ids], index=df.index, name="n_tokens")

def split_dataset(df: pd.DataFrame, seed: int = SEED, stratify_col: str = "intent"):

    train, temp = train_test_split(
        df, test_size=0.20, stratify=df[stratify_col], random_state=seed
    )
    val, test = train_test_split(
        temp, test_size=0.50, stratify=temp[stratify_col], random_state=seed
    )
    return {
        "train": train.reset_index(drop=True),
        "validation": val.reset_index(drop=True),
        "test": test.reset_index(drop=True),
    }
# un quest dans test et train 

def check_no_leakage(splits: dict) -> None:
    keys = {n: set(d["instruction"].str.lower()) for n, d in splits.items()}
    names = list(keys)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            common = keys[names[i]] & keys[names[j]]
            assert not common, (
                f"Fuite de données : {len(common)} instructions communes "
                f"entre {names[i]} et {names[j]}"
            )

def save_splits(splits: dict, out_dir) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, d in splits.items():
        d.to_json(out_dir / f"{name}.jsonl", orient="records", lines=True,
                  force_ascii=False)


def load_splits(data_dir) -> dict:
    data_dir = Path(data_dir)
    return {
        n: pd.read_json(data_dir / f"{n}.jsonl", lines=True)
        for n in ["train", "validation", "test"]
    }
