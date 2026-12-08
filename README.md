# 🧠 RAG Fake News Detector

Système de détection de fake news basé sur une approche **RAG (Retrieval-Augmented Generation)**.

Un texte soumis par l'utilisateur est comparé à une base d'articles labellisés `TRUE` / `FAKE` stockés dans **ChromaDB**. Les passages les plus proches sont envoyés, avec leur label, à un modèle **Azure OpenAI** (`o4-mini`), qui rend un verdict accompagné d'une courte explication.

---

## ⚙️ Fonctionnement

1. **Nettoyage** (`clean`)
   - Fusion de `Fake.csv` (label `0`) et `True.csv` (label `1`), puis suppression des doublons.
   - Sur les colonnes `title` et `text` : URLs remplacées par `<URL>`, balises HTML et ponctuation supprimées, passage en minuscules, puis retrait des stopwords avec spaCy (`en_core_web_sm`, téléchargé automatiquement s'il manque).

2. **Découpage et embeddings** (`embed`)
   - Découpage en *chunks* de 120 mots avec un chevauchement de 30 (modifiable).
   - Vectorisation avec Azure OpenAI `text-embedding-3-small`, normalisation L2.
   - Enregistrement par lots de 50 dans la collection ChromaDB `news_openai_collection`, avec les métadonnées `article_id`, `chunk_id`, `type`, `label` et `source`.

3. **Recherche** (`query`)
   - La requête est nettoyée de la même manière que le corpus, puis vectorisée.
   - Les **10 chunks** les plus proches sont récupérés avec leur label.

4. **Génération du verdict**
   - Le prompt contient les chunks préfixés de `[Label: TRUE]` ou `[Label: FAKE]` et demande au modèle de suivre le label majoritaire.
   - Le modèle répond au format `VERDICT: TRUE / FAKE / UNCERTAIN` puis `EXPLANATION: ...`.
   - Si la réponse est `UNCERTAIN`, le verdict est forcé quand un label domine nettement : `TRUE` si au moins 70 % des chunks sont TRUE, `FAKE` si au plus 30 % le sont.

5. **Évaluation** (`query --evaluate`)
   - Affiche le verdict du modèle, le verdict majoritaire des chunks (`TRUE` au-dessus de 55 %, `FAKE` sous 45 %, sinon `UNCERTAIN`), la part de chunks TRUE et la cohérence entre les deux verdicts.

---

## 🗂️ Arborescence

```
rag_fake_news/
├── main.py                        # Point d'entrée du CLI (Typer)
├── src/
│   ├── preprocessing/
│   │   ├── __init__.py            # Chargement du modèle spaCy (mis en cache)
│   │   ├── clean_text.py          # Classe PreProcessing (corpus et requête)
│   │   └── chunk_text.py          # Découpage en chunks
│   ├── embeddings/
│   │   ├── open_client.py         # Client Azure OpenAI (embeddings + chat)
│   │   ├── chromadb_manager.py    # Accès à ChromaDB
│   │   └── embed_upsert_normalize.py
│   ├── rag/
│   │   ├── retriever.py           # Recherche des chunks similaires
│   │   ├── prompt_builder.py      # Construction du prompt
│   │   └── generator.py           # Appel au LLM et calcul du verdict
│   ├── evaluation/
│   │   └── evaluate.py            # Affichage des indicateurs de cohérence
│   └── interface/
│       ├── cli.py                 # Commandes clean / embed / query
│       └── streamlit_app.py       # Interface web (en cours, voir limites)
├── tests/
├── data/                          # Non versionné (voir ci-dessous)
├── Dockerfile
├── pyproject.toml / uv.lock
└── requirements.txt
```

Le dossier `data/` est ignoré par git. Il faut le créer avec cette structure :

```
data/
├── raw/
│   ├── Fake.csv        # colonnes attendues : title, text
│   └── True.csv
├── processed/          # contiendra Cleaned.csv
└── embeddings/         # base ChromaDB persistante
```

---

## 🧩 Technologies

| Composant | Rôle |
|---|---|
| **Python 3.12** | Langage principal |
| **Azure OpenAI** | Embeddings (`text-embedding-3-small`) et génération (`o4-mini`) |
| **ChromaDB** | Base vectorielle persistante |
| **spaCy** | Suppression des stopwords |
| **Pandas / NumPy** | Traitement des données |
| **Typer** | Interface en ligne de commande |
| **Streamlit** | Interface web (en cours) |

---

## 📦 Installation

### 1. Cloner le projet

```bash
git clone https://github.com/samyachd/fact-checker-rag.git
cd fact-checker-rag
```

### 2. Installer les dépendances

Avec [uv](https://docs.astral.sh/uv/) (recommandé) :

```bash
uv sync
```

Ou avec pip :

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Configurer Azure OpenAI

Créer un fichier `.env` à la racine (il est ignoré par git) :

```env
AZURE_OPENAI_API_KEY=votre_cle
AZURE_OPENAI_ENDPOINT=https://<votre-ressource>.openai.azure.com/
AZURE_OPENAI_API_VERSION=<version-de-l-api>
```

La ressource Azure doit exposer deux déploiements nommés `text-embedding-3-small` et `o4-mini`.

---

## 🚀 Utilisation

Toutes les commandes se lancent **depuis la racine du projet**, car les chemins sont relatifs.

```bash
# 1. Nettoyer les CSV bruts -> data/processed/Cleaned.csv
python main.py clean --path-true data/raw/True.csv

# 2. Découper, vectoriser et indexer dans ChromaDB
python main.py embed
python main.py embed --chunk-size 160 --overlap 30   # paramètres personnalisés

# 3. Vérifier une affirmation (le texte est demandé au clavier)
python main.py query
python main.py query --evaluate                      # affiche aussi les indicateurs
```

Avec uv, remplacer `python` par `uv run python`. `python main.py --help` liste les commandes et leurs options.

Exemple de sortie :

```
VERDICT: TRUE
EXPLANATION: The majority of retrieved chunks labeled TRUE support the statement...
```

---

## ⚠️ Limites connues

- **Corpus tronqué** : `chunk_text.py` ne garde que les 5 premiers articles (`df.head(5)`, reste de débogage). Il faut retirer cette ligne pour indexer tout le corpus.
- **Une seule colonne découpée** : seule la dernière colonne de `COLS` (`text`) est effectivement découpée. Le `title` n'est pas indexé.
- **`clean` sans option** : la valeur par défaut de `--path-true` est mal définie. Il faut passer `--path-true` explicitement, comme dans l'exemple ci-dessus.
- **Streamlit** : `streamlit_app.py` n'est pas fonctionnel pour l'instant (import de `Path` erroné, appels sans client, nom de collection différent de celui du CLI).
- **Docker** : le `CMD` du `Dockerfile` pointe vers un script qui n'existe pas. L'image doit être lancée avec une commande explicite, par exemple `docker run --env-file .env -v ./data:/app/data <image> python main.py query`.
- **Nature du verdict** : le prompt demande au modèle de suivre le label majoritaire des chunks. Le verdict reflète donc la proximité avec des articles déjà labellisés, pas une vérification des faits.
- **Évaluation** : aucune métrique globale (précision, rappel) n'est calculée sur un jeu de test pour l'instant. Seule la cohérence par requête est affichée.
- **Tests** : la suite de tests est encore embryonnaire.
