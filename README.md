# Analyseur intelligent de CV et d'offres d'emploi

Application web qui compare un CV à une offre d'emploi (français / anglais), extrait les compétences, classe les écarts
(acquises, proches, manquantes, à valoriser), calcule un **score indicatif explicable** et produit des recommandations dont
la **fidélité au CV est vérifiée automatiquement** (aucune compétence, expérience ou diplôme inventé).

Réalisation du projet *« Analyseur intelligent de CV et d'offres d'emploi »* (EMSI 5IASD G-6, module IA générative textuelle).

## Démarrage rapide

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
CVA_ADMIN_TOKEN=un-long-secret ./run.sh        # http://localhost:8000   (administration : /admin)
```

Aucune clé d'API ni téléchargement de modèle n'est nécessaire : par défaut l'application fonctionne **entièrement hors ligne**
(embeddings de repli + recommandations par gabarit vérifié). Pour des résultats de meilleure qualité, voir « Brancher de
vrais modèles » plus bas.

Tests et évaluation :

```bash
pip install -r requirements-dev.txt
python -m pytest tests -q                 # 55 tests
python eval/evaluate.py                   # évaluation sur le corpus annoté
```

## Correspondance avec le cahier des charges

### Tâches NLP (section 7.1)

| Tâche | Fichier | Méthode implémentée |
|---|---|---|
| T1 Langue | `app/nlp/lang.py` | lingua-py s'il est installé, sinon comptage de mots vides FR/EN |
| T2 Sections du CV | `app/nlp/sections.py` | règles sur les titres FR/EN ; repli par indices (dates, diplômes, listes) si aucun titre |
| T3 Anonymisation | `app/nlp/anonymize.py` | regex (e-mail, téléphone, liens, âge, nationalité, genre, situation familiale, nom) + NER spaCy si installé |
| T4 Extraction CV | `app/nlp/extract_cv.py`, `taxonomy.py` | taxonomie (130 compétences, 522 alias, extensible) + éléments de liste hors taxonomie ; expériences datées ; durée sans double comptage |
| T5 Analyse de l'offre | `app/nlp/extract_offer.py` | extracteurs de T4 + marqueurs « requis / apprécié / un plus / nice to have », titres de blocs, années et diplôme exigés |
| T6 Normalisation | `taxonomy.py` | dictionnaire d'alias → RapidFuzz → plus proche voisin par embeddings (backend Sentence-Transformers) |
| T7 Similarité | `app/nlp/embeddings.py` | Sentence-Transformers (MiniLM / e5-base / BGE-M3) ou repli hors ligne |
| T8 Écarts | `app/nlp/compare.py` | seuils τ_h / τ_b + règle de visibilité pour « à valoriser » |
| T9 Score | `app/nlp/scoring.py` | formule pondérée, sans modèle appris, décomposée facteur par facteur |
| T10 Recommandations | `app/llm/generate.py`, `backends.py` | prompt contraint, JSON validé par Pydantic, backends Anthropic / compatible OpenAI (Ollama, Mistral…) / gabarit |
| T11 Fidélité | `app/llm/verify.py` | compétences, statuts, durées, diplômes, attributs sensibles ; rejet → régénération → repli |

Les six garde-fous de la section 7.3 sont tous présents : entrée restreinte (le LLM ne reçoit jamais le texte brut ni les
coordonnées), prompt contraint, sortie structurée, vérification automatique, séparation des statuts (`basis` = `cv` ou
`suggestion`, affichés dans deux blocs distincts) et mention d'estimation sur chaque rapport.

### Fonctionnalités (section 6) et besoins non fonctionnels

| Élément | Où |
|---|---|
| BF1 import PDF/DOCX/texte, contrôle format et taille | `app/parsing.py`, `POST /api/parse-cv` |
| BF2 saisie de l'offre | interface |
| BF3 à BF9 analyse, comparaison, score, écarts, recommandations, affichage | `app/pipeline.py`, `POST /api/analyze`, `app/static/` |
| BF10 export PDF | `app/report_pdf.py`, `POST /api/export-pdf` |
| BF11 administration (modèle, seuils, journaux, erreurs) | page `/admin`, `/api/admin/*` protégée par jeton |
| BF12 français / anglais | taxonomie bilingue, gabarits FR/EN, langue de sortie = langue du CV |
| BF13 historique avec accord | `app/storage.py`, cookie anonyme `HttpOnly`, suppression à l'unité ou totale |
| §6.2 gestion des erreurs | fichier vide / illisible / non supporté / trop gros / PDF scanné, offre ou CV trop courts, mise en page complexe (avertissement + saisie manuelle), modèle indisponible (repli) |
| BNF1 < 30 s | délai global de 25 s : au-delà, repli sur les recommandations par gabarit (mesuré : < 0,1 s hors LLM) |
| BNF3 confidentialité | CV traité en mémoire et non conservé (au-delà de 1 Mo, le serveur web le place brièvement dans le dossier temporaire du système, supprimé à la fin de la requête), en-têtes de sécurité + HSTS en HTTPS, balayage des fichiers temporaires > 24 h, historique supprimable |
| BNF4 ergonomie | 5 actions : importer, coller l'offre, cocher l'accord, analyser, exporter |
| BNF7 modèles interchangeables | `config.py` : backend d'embeddings et de LLM modifiables par configuration ou depuis `/admin` |
| BNF8 note utilisateur | boutons ★ → `POST /api/feedback` ; moyenne visible dans l'état d'administration |
| BNF9 transparence | décomposition du score, mention « estimation » à l'écran et dans le PDF |

## Le score (section 7.4 du cahier : absente du PDF fourni)

Le document renvoie à une section 7.4 (formule et seuils) qui ne figure pas dans le PDF reçu. **Les valeurs ci-dessous sont
donc des valeurs de départ de ma part**, à valider avec votre encadrant et à calibrer sur votre corpus (page d'administration
ou `app/config.py`).

```
score = 100 × Σ(poids × valeur) / Σ(poids des facteurs applicables)
```

| Facteur | Poids | Valeur (0 à 1) |
|---|---|---|
| Compétences requises | 0,45 | moyenne des crédits : acquise 1 · à valoriser 0,85 · proche 0,5 · manquante 0 |
| Compétences souhaitées | 0,15 | idem |
| Expérience | 0,15 | min(1, années du CV / années exigées) |
| Formation | 0,10 | 1 si le niveau du CV atteint le niveau exigé, sinon niveau CV / niveau exigé |
| Proximité sémantique globale | 0,15 | similarité CV / offre ramenée sur [0, 1] |

Un facteur sans objet (offre sans compétence souhaitée, sans durée exigée…) est retiré et les poids sont renormalisés.
Seuils : τ_h = 0,80, τ_b = 0,55. Règle « à valoriser » : la compétence est dans le CV mais seulement dans le corps du texte
(expériences, projets), pas dans les sections compétences / profil / langues.

## Brancher de vrais modèles

**Embeddings multilingues** (recommandé, section 7.2) :

```bash
pip install -r requirements-optional.txt
CVA_EMBEDDINGS_BACKEND=sentence-transformers CVA_EMBEDDINGS_MODEL=paraphrase-multilingual-MiniLM-L12-v2 ./run.sh
```

Autres modèles : `intfloat/multilingual-e5-base`, `BAAI/bge-m3`. En mode `auto` (défaut), l'application tente
Sentence-Transformers puis se replie hors ligne et l'indique dans le rapport. **Recalibrez τ_h, τ_b et l'étalonnage du
facteur sémantique** (`sem_lo`, `sem_hi` dans `embeddings.py`) : ils ont été fixés pour le repli hors ligne.

**LLM** (variables d'environnement ou page `/admin` ; la clé n'est jamais stockée, seul le *nom* de sa variable l'est) :

```bash
# API Anthropic
CVA_LLM_BACKEND=anthropic LLM_API_KEY=... ./run.sh
# Modèle local via Ollama (les données restent sur votre machine)
CVA_LLM_BACKEND=openai_compatible CVA_LLM_MODEL=mistral CVA_LLM_BASE_URL=http://localhost:11434/v1 ./run.sh
```

Quel que soit le LLM, sa sortie passe par la vérification de fidélité ; si elle est invalide, indisponible ou trop lente,
l'application bascule sur les recommandations par gabarit (toujours vérifiées) au lieu d'échouer. Les variables
d'environnement priment sur la configuration modifiée dans `/admin`.

## HTTPS et déploiement

Le serveur parle HTTP ; en production, placez-le derrière un reverse proxy qui assure le HTTPS (Caddy, nginx…) et
transmet `X-Forwarded-Proto: https` (le cookie devient alors `Secure` et l'en-tête HSTS est envoyé). Définissez
`CVA_ADMIN_TOKEN` (sans lui, l'administration est désactivée). Ce déploiement n'a pas été testé ici.

## Évaluation sur le corpus fourni

`python eval/evaluate.py` (8 CV et 5 offres fictifs, FR/EN, 22 paires notées ; backend d'embeddings hors ligne) :

| Mesure | Résultat | Cible du cahier |
|---|---|---|
| T3 fuites de données personnelles | 0 / 29 | 0 |
| T4 compétences du CV, F1 | 0,996 (P 0,993 / R 1,0) | ≥ 0,80 |
| T5 compétences de l'offre, F1 | 0,99 (P 1,0 / R 0,981) | ≥ 0,80 |
| T8 classification des écarts | 0,95 (n = 60) | — |
| T9 Spearman score / évaluation humaine | 0,88 (n = 22) | ≥ 0,60 |
| T11 inventions dans les recommandations | 0 / 123 | 0 |
| T11 inventions injectées par un LLM factice | 0 passées / 117 | 0 |
| Temps max par rapport | 0,01 s (hors LLM) | < 30 s |

### Ce que ces chiffres valent réellement : peu, tant que vous ne les refaites pas

- **Le corpus et les annotations sont de la même main que le code.** La taxonomie, les textes et les annotations ont été
  écrits par l'auteur du système ; les F1 proches de 1 mesurent que le système reconnaît *ce vocabulaire-là*, pas sa
  performance sur de vrais CV. Sur un texte extérieur au corpus, j'ai observé que les compétences absentes de la taxonomie
  (XGBoost, séries temporelles, Looker…) ne sont repérées que dans les listes de compétences ; la formulation libre
  (« bon relationnel » pour *communication*) est manquée. Attendez-vous à un rappel nettement plus bas en conditions réelles.
- **Les « évaluations humaines » du Spearman sont mes estimations**, pas celles d'évaluateurs. Le résultat 0,88 n'est pas une
  validation de l'objectif O4.
- **Le test de non-invention (T11)** est réel mais limité : il repose sur la taxonomie, les durées et les diplômes, pas sur
  les noms d'employeurs ni sur la compréhension d'une négation (voir `app/llm/verify.py`).
- Rien n'a été mesuré sur O3/O5 (revues manuelles), O6/BNF8 (note utilisateur ≥ 4/5) : ils demandent des humains.

À faire par l'équipe : annoter un corpus plus large (`corpus/annotations.json` indique le format), faire noter les paires
par plusieurs personnes, étendre la taxonomie (ou importer ESCO dans `data/skills_*.txt`, même format), puis relancer
`eval/evaluate.py --embeddings sentence-transformers --model <modèle>` pour comparer les trois modèles de la section 7.2.

## Limites connues et parties non faites ou non testées

- **Non testé ici** : le backend Sentence-Transformers (pas d'accès à Hugging Face depuis l'environnement de
  développement), les appels réels aux API de LLM (testés uniquement avec un transport HTTP simulé), spaCy et lingua-py
  (chemins optionnels), le HTTPS, et les navigateurs Firefox et Edge (l'interface n'a été pilotée que dans Chromium).
- **Non implémentés**, bien que cités section 7.1 : GLiNER (zero-shot), extraction JSON par LLM en secours pour T4,
  modèle NLI de T11, classification des segments par embeddings en secours de T2 (remplacée par des indices lexicaux).
- Les facteurs « sémantique » du repli hors ligne reposent sur un recouvrement de mots : le coefficient d'étalonnage
  (`sem_lo`, `sem_hi`) est arbitraire et tend à être généreux.
- Autre limite lexicale : « Cloud & DevOps » dans un CV est interprété comme la compétence *Cloud Computing* ; une
  compétence proche est jugée « proche » sur la seule base d'une famille de la taxonomie (PostgreSQL ~ MySQL).
- PDF scannés (OCR) et CV multicolonnes très complexes : exclus (§6.3), avec message d'erreur ou avertissement.
- Pas de comptes utilisateurs : l'historique est rattaché à un cookie de navigateur anonyme (30 jours).
- Pas de limitation de débit ni d'antivirus sur les fichiers importés.
- Le dépôt n'est pas initialisé sous Git (BNF5 demande un code versionné) : `git init` avant de commencer à travailler.

## Structure

```
app/
  main.py          API FastAPI, en-têtes de sécurité, administration
  pipeline.py      orchestration T1 → T11
  parsing.py       import PDF / DOCX / texte, erreurs utilisateur
  storage.py       historique (accord), journaux, avis, purge
  report_pdf.py    export PDF
  config.py        configuration (défauts < config.json < variables d'environnement)
  schemas.py       schémas Pydantic (profils, rapport, sortie du LLM)
  nlp/             lang, sections, anonymize, taxonomy, extract_cv, extract_offer, embeddings, compare, scoring, common
  llm/             backends (Anthropic, compatible OpenAI), generate (T10), verify (T11)
  static/          interface (index.html, app.js, style.css) et administration (admin.html, admin.js)
data/skills_*.txt  taxonomie de compétences (une ligne = une compétence : canonique | type | familles | alias)
corpus/            8 CV et 5 offres fictifs + annotations.json (provisoires)
eval/evaluate.py   script d'évaluation (F1, Spearman, fuites, inventions, temps)
tests/             55 tests pytest
```
