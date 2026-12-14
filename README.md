# Chatbot Service Client : Qwen2.5-1.5B-Instruct + LoRA / QLoRA + vLLM

Chatbot spécialisé dans le service client d'une boutique en ligne (commandes, paiements, remboursements, livraisons, gestion des comptes). Un modèle de langage pré-entraîné est adapté à ce domaine par fine-tuning, évalué, puis déployé avec une interface de chat.

| | |
|---|---|
| **Données** | [Bitext Customer Support LLM Chatbot Training Dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) (≈ 26 900 paires question / réponse en anglais, 11 catégories, 27 intentions) |
| **Modèle** | [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) |
| **Fine-tuning** | LoRA et QLoRA (4 bits NF4), 10 epochs chacun, avec Hugging Face PEFT et TRL (`SFTTrainer`) |
| **Évaluation** | BLEU, ROUGE, BERTScore, évaluation humaine, analyse des hallucinations |
| **Déploiement** | vLLM (API compatible OpenAI), interface Streamlit, Docker |

---

## 1. Vue d'ensemble

```
Dataset Bitext ─► 01 Preprocessing ─► splits 80/10/10
                                           │
        02 Modèle initial (référence)      ├────────────────────────┐
                                           ▼                        ▼
                                  03 LoRA (10 epochs)     04 QLoRA 4 bits (10 epochs)
                                           └───────────┬────────────┘
                                                       ▼
                       04b Réponses des 3 modèles + BLEU / ROUGE / BERTScore
                                                       ▼
                       04c Évaluation humaine, hallucinations, choix du modèle final
                                                       ▼
                       05a Fusion adaptateur + modèle de base ─► outputs/merged_model/
                                                       ▼
                       05b Benchmark Transformers vs vLLM
                                                       ▼
               vLLM (API :8000)  ◄──── HTTP ────  Streamlit (:8501, Docker possible)
```

## 2. Les notebooks

**Chaque notebook est autonome** : il contient tout son code (fonctions, constantes, system prompt) et n'importe aucun fichier du projet. On peut donc l'envoyer seul sur Kaggle ou Vast.ai.

| Notebook | Étape | Contenu | GPU |
|---|---|---|---|
| `01_data_preprocessing` | 1 | Exploration, nettoyage, tokenisation, Chat Template, split 80/10/10 stratifié | non |
| `02_transformers_base_model` | 2 | Architecture Transformer, self-attention à la main, test du modèle initial | oui |
| `03_lora_training` | 3 | LoRA, 10 epochs, courbes de loss, adaptateur | oui |
| `04_qlora_training` | 4 | QLoRA (NF4, double quantization), 10 epochs, mesure de la mémoire | oui |
| `04b_generate_and_metrics` | 4 | Réponses du modèle initial, de LoRA et de QLoRA ; BLEU, ROUGE, BERTScore | oui |
| `04c_human_eval_and_final_choice` | 4 | Évaluation humaine, hallucinations, choix du modèle final | non |
| `05a_merge_adapter` | 5 | Fusion de l'adaptateur dans le modèle de base | non |
| `05b_vllm_benchmark` | 5 | KV Cache, PagedAttention, Continuous Batching ; Transformers vs vLLM | oui |

Les notebooks 03, 04, 04b et 05b ont un **mode test rapide** (`SMOKE_TEST = True`, activé par défaut) : quelques minutes, qui vérifient le code et estiment la durée et le coût du run complet.

## 3. Structure du projet

```
customer-support-chatbot/
├── notebooks/            les 8 notebooks ci-dessus
├── app/
│   ├── streamlit_app.py      interface de chat (streaming, historique)
│   ├── requirements.txt
│   └── Dockerfile
├── serving/
│   ├── start_vllm.sh         lance le serveur vLLM
│   └── start_app.sh          lance Streamlit sans Docker
├── docker-compose.yml        interface (+ vLLM si GPU local)
├── docs/
│   ├── transformers_theory.md    théorie (Étape 2)
│   ├── guide_vast_ai.md          louer et utiliser Vast.ai (Étapes 3 et 4)
│   └── guide_deploiement.md      vLLM, Streamlit, Docker (Étape 5)
├── data/                 créé par le notebook 01 : raw/, processed/, splits/
├── outputs/              créé par les notebooks : adapters, prédictions, rapports, modèle fusionné
├── requirements.txt
└── README.md
```

Arborescence créée pendant l'exécution :

```
data/   raw/raw.csv   processed/processed.csv   splits/{train,validation,test}.jsonl
outputs/
├── lora/    adapter/  loss_curves.png  loss_history.csv  run_info.json
├── qlora/   adapter/  loss_curves.png  loss_history.csv  run_info.json
├── predictions/       base.csv  lora.csv  qlora.csv  (+ *_scored.csv)
├── reports/           metrics_summary.csv  metrics_comparison.png
├── human_eval/        human_eval_template.csv  human_eval_filled.csv  human_eval_key.csv
├── reports_final/     final_choice.md  final_comparison.csv  human_summary.csv  graphiques
├── merged_model/      modèle final fusionné (≈ 3 Go), lu par vLLM
└── benchmark/         benchmark_results.csv  benchmark_comparison.png
```

## 4. Où exécuter quoi

| Environnement | Détecté par | Dossier de travail | Usage conseillé |
|---|---|---|---|
| **Kaggle** | `/kaggle` existe | `/kaggle/working` | Notebooks 01 et 02 ; **tests rapides** gratuits (GPU T4) |
| **Vast.ai** | `/workspace` existe | `/workspace` | Entraînements (03, 04), génération (04b), vLLM (05b) |
| **Votre ordinateur** | sinon | dossier parent du notebook | Notebooks sans GPU (01, 04c, 05a) |

Chaque notebook détecte seul son environnement : aucun chemin à modifier.

## 5. Démarrage rapide

1. **Kaggle** : exécuter `01` (internet activé) → récupérer `data_all.zip`. Exécuter `02` avec un GPU.
2. **Kaggle (tests gratuits)** : lancer `03`, `04`, `04b` avec `SMOKE_TEST = True` pour valider le code et lire l'estimation du coût.
3. **Vast.ai** (voir `docs/guide_vast_ai.md`) : envoyer le notebook et `data_all.zip`, puis
   `03` (`SMOKE_TEST = False`) → `04` → `04b` sur la **même instance**. Télécharger les adaptateurs et `results_for_04c.zip`, puis **détruire l'instance**.
4. **Votre ordinateur** : décompresser `results_for_04c.zip` dans `outputs/`, exécuter `04c` (évaluation humaine sur 30 questions, choix du modèle final).
5. **Instance Vast.ai fraîche** (voir `docs/guide_deploiement.md`) : `05a` (fusion) → `05b` (benchmark) → `bash serving/start_vllm.sh` → `bash serving/start_app.sh` → ouvrir l'interface par tunnel SSH.

## 6. Transférer des fichiers entre environnements

| Fichier | Créé par | Sert à |
|---|---|---|
| `data_all.zip` (ou `data/splits/*.jsonl`) | notebook 01 | 02, 03, 04, 04b, 05b |
| `lora_a_telecharger.zip`, `qlora_a_telecharger.zip` | notebooks 03 et 04 | 04b, 05a |
| `results_for_04c.zip` | notebook 04b | 04c |
| `outputs/merged_model/` (≈ 3 Go) | notebook 05a | vLLM |

Alternative à l'envoi manuel : un dépôt **privé** Hugging Face (variables `HF_DATA_REPO`, `HF_ADAPTER_REPO`, `HF_LORA_REPO`, `HF_QLORA_REPO`, `HF_MERGED_REPO`, avec un token dans la variable d'environnement `HF_TOKEN`).
Sur Vast.ai, le plus économique est d'envoyer le petit adaptateur (quelques dizaines de Mo) et de refaire la fusion sur place.

## 7. Choix techniques

| Sujet | Choix | Pourquoi |
|---|---|---|
| Nettoyage | Normalisation Unicode, espaces, guillemets ; **pas** de minuscules, stopwords ni stemming | Un modèle génératif doit produire du texte naturel |
| Placeholders | `{{Order Number}}` etc. conservés | Le modèle apprend à les produire (une couche applicative les remplacerait) |
| Déduplication | Sur l'instruction (casse ignorée) | Éviter qu'une même question soit dans le train et le test |
| Split | 80 / 10 / 10 stratifié sur `intent`, seed 42 | Mêmes intentions dans les 3 ensembles |
| Format | Chat Template de Qwen (ChatML) + system prompt unique | Même format à l'entraînement, à l'évaluation et en production |
| Loss | Calculée **uniquement sur la réponse** de l'agent (format prompt / completion) | Le modèle n'apprend pas à recopier la question |
| Longueur | `max_length = 512` ; exemples plus longs retirés | Éviter les réponses tronquées |
| LoRA | r = 16, alpha = 32, dropout = 0.05, 7 couches (`q,k,v,o,gate,up,down_proj`) | ≈ 18,5 M de paramètres entraînés (≈ 1,2 %) |
| QLoRA | NF4, double quantization, calcul en BF16 (FP16 sur T4) | Modèle de base ≈ 1,2 Go au lieu de ≈ 3,1 Go |
| Entraînement | 10 epochs, batch effectif 32, learning rate 1e-4 cosine, warmup 100 steps | **Mêmes réglages** pour LoRA et QLoRA : comparaison équitable |
| Sélection | `load_best_model_at_end` sur la validation loss | Protège de l'overfitting sur 10 epochs |
| Précision | BF16 si GPU Ampere ou plus récent, sinon FP16 | Choix automatique |
| Évaluation | BLEU, ROUGE-1/2/L, BERTScore, heuristique de détails inventés, 30 questions notées à la main en aveugle | Les métriques de surface ne détectent pas les erreurs de fait |
| Choix final | Qualité équivalente (écart < 0,01) → le moins gourmand en mémoire ; sinon la meilleure qualité | Règle explicite et modifiable (notebook 04c) |
| Fusion | En FP32, puis conversion en BF16 | Ne pas perdre la petite correction LoRA par arrondi |
| Service | vLLM (PagedAttention, continuous batching), API OpenAI-compatible | Débit élevé sous charge |
| Interface | Streamlit, protocole HTTP brut, historique de session + fichier JSONL | Aucun modèle dans l'interface |

## 8. Maîtriser les coûts Vast.ai

1. Tout tester **gratuitement sur Kaggle** (`SMOKE_TEST = True`) avant de louer.
2. Lire l'**estimation** affichée par le test rapide avant de lancer un run complet.
3. Les entraînements **reprennent** au dernier epoch en cas de coupure ; les prédictions déjà générées ne sont pas refaites.
4. Enchaîner 03 → 04 → 04b sur **une seule instance**.
5. **Sauvegarder, puis `Destroy`** l'instance. *Stop* arrête le GPU mais le disque reste facturé.

## 9. Résultats (à compléter après vos exécutions)

| | Modèle initial | LoRA | QLoRA |
|---|---|---|---|
| Temps d'entraînement | n/a | | |
| Mémoire GPU maximale (entraînement) | n/a | | |
| Meilleure validation loss | n/a | | |
| BLEU | | | |
| ROUGE-L | | | |
| BERTScore F1 | | | |
| Note humaine moyenne (/5) | | | |
| Hallucinations (humain, %) | | | |
| **Modèle retenu** | | | |

Source des chiffres : `outputs/reports_final/final_comparison.csv` et `final_choice.md` (notebook 04c). Benchmark vLLM : `outputs/benchmark/benchmark_results.csv`.

## 10. Limites connues

- Dataset **synthétique et en anglais**, essentiellement des échanges à un seul tour : les longues conversations peuvent dégrader les réponses (réglage « messages précédents envoyés » dans l'interface).
- Le chatbot **n'a accès à aucune base de commandes** : il ne peut pas connaître l'état d'une commande réelle. Pour cela, il faudrait le relier à un système d'information (appel d'API, RAG) et remplacer les placeholders.
- Évaluation humaine : 30 questions, un seul évaluateur, une seule référence par question.
- Les réponses du modèle ne remplacent pas un agent humain pour les cas sensibles (litiges, données personnelles).

## 11. Versions de référence

`transformers` 5.x, `trl` 1.x, `peft` 0.2x, `accelerate` 1.x, `datasets` 4.x, `bitsandbytes` 0.4x–0.5x, `vllm` 0.3x, `streamlit` 1.68, Python ≥ 3.11, PyTorch ≥ 2.6. Les notebooks installent eux-mêmes leurs dépendances (première cellule `%pip install`).

## 12. Documentation

- `docs/transformers_theory.md` : Transformers, self-attention, familles d'architectures, pré-entraînement et fine-tuning.
- `docs/guide_vast_ai.md` : louer un GPU, envoyer ses fichiers, lancer un notebook sans gaspiller de crédit, reprendre après une coupure.
- `docs/guide_deploiement.md` : vLLM, Streamlit, tunnel SSH, Docker, vérifications, sécurité, dépannage.
