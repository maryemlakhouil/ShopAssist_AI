import json
import os
import time
from datetime import datetime
from pathlib import Path

import requests
import streamlit as st

# ----------------------------------------------------------------------
# 1) Réglages
# ----------------------------------------------------------------------
DEFAULT_URL = os.environ.get("VLLM_URL", "http://localhost:8000/v1")
DEFAULT_MODEL = os.environ.get("MODEL_NAME", "customer-support")
API_KEY = os.environ.get("VLLM_API_KEY", "")
HISTORY_FILE = Path(os.environ.get("HISTORY_FILE", "chat_history.jsonl"))

# Le même system prompt que pendant l'entraînement (très important)
SYSTEM_PROMPT = (
    "You are a helpful and polite customer support assistant for an online store. "
    "You help customers with orders, payments, refunds, deliveries and account "
    "management. Answer clearly and concisely."
)

st.set_page_config(page_title="Support client", page_icon="💬")


# ----------------------------------------------------------------------
# 2) Fonctions qui parlent au serveur vLLM
# ----------------------------------------------------------------------
def make_headers():
    headers = {"Content-Type": "application/json"}
    if API_KEY:
        headers["Authorization"] = f"Bearer {API_KEY}"
    return headers


def check_server(url):
    """Le serveur répond-il ? Retourne (True, [noms de modèles]) ou (False, message d'erreur)."""
    try:
        r = requests.get(f"{url}/models", headers=make_headers(), timeout=3)
        r.raise_for_status()
        noms = [m["id"] for m in r.json().get("data", [])]
        return True, noms
    except Exception as e:
        return False, str(e)[:120]


def stream_answer(url, model, messages, temperature, max_tokens, stats):
    """
    Envoie la conversation à vLLM et renvoie la réponse morceau par morceau (streaming).
    À la fin, 'stats' contient : ttft (temps avant le premier morceau), latence, nombre de tokens.
    """
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},   # demande le nombre de tokens à la fin
    }
    debut = time.time()
    ttft = None
    n_morceaux = 0
    n_tokens = None

    with requests.post(f"{url}/chat/completions", json=payload, headers=make_headers(),
                       stream=True, timeout=300) as r:
        r.raise_for_status()
        for ligne in r.iter_lines():
            if not ligne:
                continue
            ligne = ligne.decode("utf-8")
            if not ligne.startswith("data: "):
                continue
            data = ligne[len("data: "):]
            if data == "[DONE]":
                break
            morceau = json.loads(data)

            if morceau.get("usage"):
                n_tokens = morceau["usage"].get("completion_tokens")

            choix = morceau.get("choices") or []
            if choix:
                texte = choix[0].get("delta", {}).get("content")
                if texte:
                    if ttft is None:
                        ttft = time.time() - debut
                    n_morceaux += 1
                    yield texte

    stats["ttft"] = ttft
    stats["latency"] = time.time() - debut
    stats["tokens"] = n_tokens if n_tokens is not None else n_morceaux


def save_exchange(question, reponse, stats, model):
    """Ajoute l'échange à la fin du fichier d'historique (une ligne JSON par échange)."""
    ligne = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "model": model,
        "question": question,
        "reponse": reponse,
        "ttft_s": stats.get("ttft"),
        "latency_s": stats.get("latency"),
        "tokens": stats.get("tokens"),
    }
    HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(HISTORY_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(ligne, ensure_ascii=False) + "\n")


# ----------------------------------------------------------------------
# 3) Mémoire de la conversation (conservée pendant la session)
# ----------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []      # liste de {"role", "content", "info"}


# ----------------------------------------------------------------------
# 4) Barre latérale : réglages
# ----------------------------------------------------------------------
with st.sidebar:
    st.header("Réglages")
    url = st.text_input("Adresse de l'API vLLM", value=DEFAULT_URL)
    model = st.text_input("Nom du modèle", value=DEFAULT_MODEL)
    temperature = st.slider("Température", 0.0, 1.0, 0.3, 0.1,
                            help="0 = réponses toujours identiques. Plus haut = plus de variété.")
    max_tokens = st.slider("Longueur maximale de la réponse (tokens)", 32, 512, 256, 32)
    nb_messages = st.slider("Messages précédents envoyés au modèle", 0, 10, 4,
                            help="Le modèle a été entraîné sur des échanges simples : "
                                 "un historique court donne en général de meilleures réponses.")

    ok, info = check_server(url)
    if ok:
        st.success("Serveur vLLM connecté")
        if model not in info:
            st.warning(f"Modèles disponibles : {', '.join(info)}")
    else:
        st.error("Serveur vLLM injoignable")
        st.caption(info)

    st.divider()
    if st.button("Nouvelle conversation"):
        st.session_state.messages = []
        st.rerun()

    if st.session_state.messages:
        conversation = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
        st.download_button("Télécharger cette conversation", json.dumps(conversation, ensure_ascii=False, indent=2),
                           file_name="conversation.json", mime="application/json")

    if HISTORY_FILE.exists():
        st.download_button("Télécharger tout l'historique", HISTORY_FILE.read_text(encoding="utf-8"),
                           file_name="chat_history.jsonl", mime="application/json")
        nb_lignes = len(HISTORY_FILE.read_text(encoding="utf-8").splitlines())
        st.caption(f"{nb_lignes} échanges enregistrés")


st.title("💬 Assistant service client")
st.caption("Boutique en ligne : commandes, paiements, remboursements, livraisons, comptes")

# On réaffiche toute la conversation
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("info"):
            st.caption(message["info"])

# Zone de saisie
question = st.chat_input("Écrivez votre message...")

if question:
    # 1) Afficher et mémoriser la question
    with st.chat_message("user"):
        st.markdown(question)
    st.session_state.messages.append({"role": "user", "content": question})

    # 2) Construire la conversation envoyée au modèle : system + derniers messages
    historique = st.session_state.messages[-(nb_messages + 1):]
    messages_api = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages_api += [{"role": m["role"], "content": m["content"]} for m in historique]

    # 3) Appeler vLLM et afficher la réponse en direct
    with st.chat_message("assistant"):
        stats = {}
        try:
            reponse = st.write_stream(stream_answer(url, model, messages_api, temperature, max_tokens, stats))
            ttft = stats.get("ttft") or 0
            info = f"⏱ premier mot : {ttft:.2f} s · total : {stats['latency']:.1f} s · {stats['tokens']} tokens"
            st.caption(info)
            st.session_state.messages.append({"role": "assistant", "content": reponse, "info": info})
            save_exchange(question, reponse, stats, model)
        except Exception as e:
            st.error(f"Impossible d'obtenir une réponse du serveur : {e}")
            st.session_state.messages.pop()     # on retire la question restée sans réponse
