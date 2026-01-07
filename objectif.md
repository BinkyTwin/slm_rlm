# 🎯 Plan Complet pour Tester RLM avec des SLMs via OpenRouter

## Vue d'ensemble du projet

**Objectif principal** : Évaluer l'efficacité du paradigme Recursive Language Models (RLM) avec des Small Language Models gratuits disponibles sur OpenRouter, en reproduisant la méthodologie de l'article original, et documenter les résultats pour la communauté.

**Question de recherche** : Est-ce que les RLM peuvent amplifier les capacités des SLMs de la même façon qu'ils amplifient les modèles frontier (GPT-5, Qwen3-Coder) ?

---

## 📚 Références Officielles

| Ressource | Lien |
|-----------|------|
| **Paper arXiv** | https://arxiv.org/abs/2512.24601 |
| **Paper HTML** | https://arxiv.org/html/2512.24601v1 |
| **GitHub Repo** | https://github.com/alexzhang13/rlm |
| **Blog Post** | https://alexzhang13.github.io/blog/2025/rlm/ |
| **Documentation** | https://alexzhang13.github.io/rlm/ |
| **Minimal Version** | https://github.com/alexzhang13/rlm-minimal |

---

## 🤖 Modèles SLM à Tester (OpenRouter Free)

| Modèle | ID OpenRouter | Contexte | Force |
|--------|---------------|----------|-------|
| **Gemma 3n E4B** | `google/gemma-3n-e4b-it:free` | 32K | Edge-optimized, multimodal |
| **Gemma 3n E2B** | `google/gemma-3n-e2b-it:free` | 32K | Ultra-léger |
| **Qwen 3 4B** | `qwen/qwen3-4b:free` | 32K | Raisonnement |
| **GLM 4.5 Air** | `z-ai/glm-4.5-air:free` | 128K | Grand contexte |
| **Llama 3.3 70B** | `meta-llama/llama-3.3-70b-instruct:free` | 128K | Référence (plus grand) |

### Comparaison Baseline
Pour chaque modèle, nous comparerons :
- **Sans RLM** : Appel direct `llm.completion(prompt, model)`
- **Avec RLM** : Appel récursif `rlm.completion(prompt, model)` 

---

## 📊 Benchmarks Académiques (du Paper Original)

### Benchmarks Utilisés dans le Paper

Le paper évalue RLM sur **5 benchmarks** avec différentes densités d'information :

| Benchmark | Description | Complexité | Métrique |
|-----------|-------------|------------|----------|
| **S-NIAH** | Single Needle-in-a-Haystack (RULER) | O(1) | Accuracy |
| **BrowseComp+** | Multi-hop QA sur 1K documents | O(1) | % correct |
| **OOLONG** | Agregation sémantique (trec_coarse) | O(n) | Score 0.75^|y-ŷ| |
| **OOLONG-Pairs** | Agregation de paires (créé pour le paper) | O(n²) | F1 Score |
| **CodeQA** | Compréhension de code (LongBench-v2) | Variable | % correct |

### Adaptation pour SLMs

> [!IMPORTANT]
> Les benchmarks originaux nécessitent des contextes très longs (10M+ tokens). Pour les SLMs avec contexte limité (32K), nous devons adapter les tailles d'entrée.

**Stratégie d'adaptation :**
1. **S-NIAH** : Contextes de 8K, 16K, 32K tokens
2. **OOLONG-Mini** : Version réduite du dataset trec_coarse (256-4096 entrées)
3. **CodeQA-Lite** : Repositories de code < 32K tokens
4. **Custom Pairs** : Version mini de OOLONG-Pairs (100-1000 entrées)

---

## 📋 Phase 1 : Préparation de l'environnement

### 1.1 Installation (Docker)

```bash
# Créer le Dockerfile
FROM python:3.12-slim

WORKDIR /app

# Installer uv
RUN pip install uv

# Cloner le repo RLM
RUN git clone https://github.com/alexzhang13/rlm.git .

# Installer les dépendances
RUN uv venv && uv pip install -e .

# Copier les expériences
COPY experiments/ /app/experiments/

CMD ["bash"]
```

### 1.2 Configuration OpenRouter

```python
# experiments/config.py
import os

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

SLM_MODELS = {
    "gemma-3n-e4b": {
        "model_id": "google/gemma-3n-e4b-it:free",
        "context_window": 32768,
        "description": "Gemma 3n E4B - 8B params (4B effectifs)",
    },
    "gemma-3n-e2b": {
        "model_id": "google/gemma-3n-e2b-it:free",
        "context_window": 32768,
        "description": "Gemma 3n E2B - 5B params (2B effectifs)",
    },
    "qwen3-4b": {
        "model_id": "qwen/qwen3-4b:free",
        "context_window": 32768,
        "description": "Qwen3 4B - Bon raisonnement",
    },
    "glm-4.5-air": {
        "model_id": "z-ai/glm-4.5-air:free",
        "context_window": 131072,
        "description": "GLM 4.5 Air - 128K contexte",
    },
    "llama-3.3-70b": {
        "model_id": "meta-llama/llama-3.3-70b-instruct:free",
        "context_window": 131072,
        "description": "Llama 3.3 70B - Référence",
    },
}
```

### 1.3 Rate Limiting OpenRouter

> [!CAUTION]
> **Limites OpenRouter pour modèles gratuits (:free)**
> - **20 requêtes/minute** maximum
> - **50 requêtes/jour** si < 10$ de crédits achetés
> - **1000 requêtes/jour** si ≥ 10$ de crédits achetés

```python
# experiments/rate_limiter.py
import time
from functools import wraps

class RateLimiter:
    def __init__(self, requests_per_minute=20, requests_per_day=1000):
        self.rpm = requests_per_minute
        self.rpd = requests_per_day
        self.minute_window = []
        self.day_count = 0
        
    def wait_if_needed(self):
        """Attend si nécessaire pour respecter les limites."""
        now = time.time()
        
        # Nettoyer les requêtes > 1 minute
        self.minute_window = [t for t in self.minute_window if now - t < 60]
        
        # Attendre si on dépasse la limite par minute
        if len(self.minute_window) >= self.rpm:
            sleep_time = 60 - (now - self.minute_window[0])
            print(f"⏳ Rate limit: attente de {sleep_time:.1f}s...")
            time.sleep(sleep_time)
            
        self.minute_window.append(time.time())
        self.day_count += 1
        
        if self.day_count >= self.rpd:
            raise Exception("Limite journalière atteinte!")
```

---

## 📋 Phase 2 : Conception des Benchmarks

### 2.1 Benchmark S-NIAH (Needle in a Haystack)

Basé sur RULER (hsieh2024rulerwhatsrealcontext) - Trouver une phrase spécifique dans un contexte de texte non pertinent.

```python
# experiments/benchmarks/sniah.py
"""Single Needle-in-a-Haystack benchmark."""

import random

def generate_sniah_task(
    context_size: int = 16384,  # tokens approximatifs
    needle: str = "Le code secret est: ALPHA-7749",
) -> dict:
    """Génère une tâche NIAH avec un contexte de taille donnée."""
    
    # Générer du texte "foin" (haystack)
    haystack_texts = [
        "The quick brown fox jumps over the lazy dog. ",
        "Lorem ipsum dolor sit amet, consectetur adipiscing elit. ",
        "In a hole in the ground there lived a hobbit. ",
        # ... plus de textes variés
    ]
    
    # Construire le contexte
    words_needed = context_size * 0.75  # approximation tokens -> words
    haystack = ""
    while len(haystack.split()) < words_needed:
        haystack += random.choice(haystack_texts)
    
    # Insérer l'aiguille à une position aléatoire
    insertion_point = random.randint(0, len(haystack))
    context = haystack[:insertion_point] + f"\n{needle}\n" + haystack[insertion_point:]
    
    return {
        "name": f"sniah_{context_size}",
        "context": context,
        "question": "Quel est le code secret mentionné dans le texte?",
        "expected_answer": "ALPHA-7749",
        "context_tokens": context_size,
        "metric": "exact_match",
    }

SNIAH_TASKS = [
    generate_sniah_task(context_size=8192),
    generate_sniah_task(context_size=16384),
    generate_sniah_task(context_size=32768),
]
```

### 2.2 Benchmark OOLONG-Mini (Aggregation Sémantique)

Basé sur OOLONG (bertsch2025oolongevaluatinglongcontext) - Classification sémantique et agrégation.

```python
# experiments/benchmarks/oolong_mini.py
"""OOLONG-style semantic aggregation benchmark (adapted for SLMs)."""

import random
from typing import List, Dict

# Labels du dataset TREC (utilisé dans OOLONG original)
TREC_LABELS = [
    "description and abstract concept",
    "entity", 
    "human being",
    "numeric value",
    "location",
    "abbreviation"
]

SAMPLE_QUESTIONS = [
    ("What is the capital of France?", "location"),
    ("Who invented the telephone?", "human being"),
    ("How many planets are in the solar system?", "numeric value"),
    ("What does NASA stand for?", "abbreviation"),
    ("What is photosynthesis?", "description and abstract concept"),
    ("What is the Eiffel Tower?", "entity"),
    # ... plus d'exemples
]

def generate_oolong_task(num_entries: int = 256) -> dict:
    """Génère une tâche OOLONG avec N entrées à classifier."""
    
    entries = []
    for i in range(num_entries):
        q, label = random.choice(SAMPLE_QUESTIONS)
        entries.append({
            "id": i,
            "question": q,
            "true_label": label,  # Pour évaluation seulement
        })
    
    # Construire le contexte
    context = "Dataset of questions to classify:\n\n"
    for e in entries:
        context += f"[ID:{e['id']}] {e['question']}\n"
    
    return {
        "name": f"oolong_mini_{num_entries}",
        "context": context,
        "question": f"""For each question above, classify it into one of these categories:
{', '.join(TREC_LABELS)}

Then count how many questions belong to each category.
Return your answer as a JSON object with counts for each category.""",
        "entries": entries,
        "metric": "oolong_score",  # 0.75^|y-ŷ| pour chaque prédiction
    }

OOLONG_TASKS = [
    generate_oolong_task(num_entries=128),
    generate_oolong_task(num_entries=256),
    generate_oolong_task(num_entries=512),
]
```

### 2.3 Benchmark Multi-Step Reasoning

Inspiré des trajectoires RLM observées dans le paper.

```python
# experiments/benchmarks/reasoning.py
"""Multi-step reasoning benchmarks inspired by RLM trajectories."""

REASONING_TASKS = [
    {
        "name": "fibonacci_analysis",
        "prompt": """Generate the first 50 Fibonacci numbers.
Then:
1. Calculate the sum of all these numbers
2. Find the 5 largest prime Fibonacci numbers in this sequence
3. Calculate the golden ratio approximation using the last two numbers
Return all results.""",
        "difficulty": 2,
        "expected_type": "dict",
        "requires_recursion": True,
    },
    {
        "name": "text_analysis",
        "prompt": """Here is a text: [INSERT TEXT HERE]

Perform the following multi-step analysis:
1. Count word frequencies (top 20 words)
2. Calculate average sentence length
3. Identify the 3 most common letter pairs (bigrams)
4. Determine the reading level (simple/medium/complex)
Return all results as structured data.""",
        "difficulty": 3,
        "expected_type": "dict",
        "requires_recursion": True,
    },
    {
        "name": "data_transformation",
        "prompt": """Given a list of 100 user records with (name, email, age, city):
1. Filter users older than 30
2. Group remaining users by city
3. For each city, calculate average age
4. Sort cities by average age (descending)
5. Return top 5 cities with their stats""",
        "difficulty": 2,
        "expected_type": "list",
        "requires_recursion": True,
    },
]
```

---

## 📋 Phase 3 : Implémentation du Runner

### 3.1 Runner Principal

```python
# experiments/runner.py
"""Main benchmark runner for RLM + SLM experiments."""

import json
import time
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional, List

from rlm import RLM
from rlm.logger import RLMLogger

from config import SLM_MODELS, OPENROUTER_API_KEY
from rate_limiter import RateLimiter


@dataclass
class ExperimentResult:
    """Résultat d'une expérience individuelle."""
    
    model_name: str
    benchmark_name: str
    mode: str  # "baseline" ou "rlm"
    
    # Succès
    success: bool
    error_message: Optional[str] = None
    
    # Performance
    total_time_seconds: float = 0.0
    num_llm_calls: int = 0
    num_recursive_calls: int = 0
    total_tokens_used: int = 0
    
    # Qualité
    score: float = 0.0
    raw_output: str = ""
    
    # Metadata
    timestamp: str = ""
    context_size: int = 0


class SLMExperimentRunner:
    """Exécute les expériences RLM vs Baseline sur différents SLMs."""
    
    def __init__(
        self,
        output_dir: str = "./results",
        environment: str = "docker",
        use_rate_limiter: bool = True,
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.environment = environment
        self.rate_limiter = RateLimiter() if use_rate_limiter else None
        self.results: List[ExperimentResult] = []
        
        # Logger pour visualisation
        self.logger = RLMLogger(log_dir=str(self.output_dir / "logs"))
        
    def create_rlm_client(self, model_config: dict) -> RLM:
        """Crée un client RLM pour un modèle donné."""
        return RLM(
            backend="openrouter",
            backend_kwargs={
                "model_name": model_config["model_id"],
                "api_key": OPENROUTER_API_KEY,
            },
            environment=self.environment,
            verbose=True,
            logger=self.logger,
        )
    
    def run_baseline(
        self,
        model_key: str,
        prompt: str,
        benchmark_name: str,
    ) -> ExperimentResult:
        """Exécute un benchmark SANS RLM (appel direct)."""
        
        if self.rate_limiter:
            self.rate_limiter.wait_if_needed()
        
        model_config = SLM_MODELS[model_key]
        start_time = time.time()
        
        result = ExperimentResult(
            model_name=model_key,
            benchmark_name=benchmark_name,
            mode="baseline",
            timestamp=datetime.now().isoformat(),
            success=False,
        )
        
        try:
            # Appel direct sans RLM
            from openai import OpenAI
            
            client = OpenAI(
                base_url="https://openrouter.ai/api/v1",
                api_key=OPENROUTER_API_KEY,
            )
            
            response = client.chat.completions.create(
                model=model_config["model_id"],
                messages=[{"role": "user", "content": prompt}],
            )
            
            result.success = True
            result.raw_output = response.choices[0].message.content
            result.num_llm_calls = 1
            result.total_tokens_used = response.usage.total_tokens
            
        except Exception as e:
            result.error_message = str(e)
            
        result.total_time_seconds = time.time() - start_time
        return result
    
    def run_rlm(
        self,
        model_key: str,
        prompt: str,
        benchmark_name: str,
    ) -> ExperimentResult:
        """Exécute un benchmark AVEC RLM."""
        
        if self.rate_limiter:
            self.rate_limiter.wait_if_needed()
        
        model_config = SLM_MODELS[model_key]
        start_time = time.time()
        
        result = ExperimentResult(
            model_name=model_key,
            benchmark_name=benchmark_name,
            mode="rlm",
            timestamp=datetime.now().isoformat(),
            success=False,
        )
        
        try:
            rlm = self.create_rlm_client(model_config)
            completion = rlm.completion(prompt)
            
            result.success = True
            result.raw_output = completion.response
            # TODO: extraire métriques du logger
            
        except Exception as e:
            result.error_message = str(e)
            
        result.total_time_seconds = time.time() - start_time
        return result
    
    def run_experiment(
        self,
        models: Optional[List[str]] = None,
        benchmarks: Optional[List[dict]] = None,
    ):
        """Exécute une expérience complète (baseline + RLM) sur tous les modèles."""
        
        models = models or list(SLM_MODELS.keys())
        
        for model_key in models:
            print(f"\n{'='*60}")
            print(f"🤖 Model: {SLM_MODELS[model_key]['description']}")
            print(f"{'='*60}")
            
            for benchmark in benchmarks:
                print(f"\n📊 Benchmark: {benchmark['name']}")
                
                # 1. Baseline (sans RLM)
                print("  ▶ Running baseline...", end=" ")
                baseline_result = self.run_baseline(
                    model_key=model_key,
                    prompt=benchmark.get("prompt") or benchmark.get("question"),
                    benchmark_name=benchmark["name"],
                )
                self.results.append(baseline_result)
                status = "✅" if baseline_result.success else "❌"
                print(f"{status} ({baseline_result.total_time_seconds:.2f}s)")
                
                # Pause entre baseline et RLM
                time.sleep(3)
                
                # 2. RLM
                print("  ▶ Running RLM...", end=" ")
                rlm_result = self.run_rlm(
                    model_key=model_key,
                    prompt=benchmark.get("prompt") or benchmark.get("question"),
                    benchmark_name=benchmark["name"],
                )
                self.results.append(rlm_result)
                status = "✅" if rlm_result.success else "❌"
                print(f"{status} ({rlm_result.total_time_seconds:.2f}s)")
                
                # Pause entre benchmarks
                time.sleep(5)
        
        self._save_results()
    
    def _save_results(self):
        """Sauvegarde tous les résultats en JSON."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_file = self.output_dir / f"results_{timestamp}.json"
        
        with open(results_file, "w") as f:
            json.dump([asdict(r) for r in self.results], f, indent=2)
        
        print(f"\n💾 Results saved to: {results_file}")


if __name__ == "__main__":
    from benchmarks.reasoning import REASONING_TASKS
    
    runner = SLMExperimentRunner(
        output_dir="./results",
        environment="docker",
    )
    
    # Test avec un seul modèle et benchmark d'abord
    runner.run_experiment(
        models=["gemma-3n-e4b"],
        benchmarks=REASONING_TASKS[:1],
    )
```

---

## 📋 Phase 4 : Analyse et Visualisation

### 4.1 Métriques Clés à Mesurer

| Métrique | Description | Comment la calculer |
|----------|-------------|---------------------|
| **Success Rate** | % de tâches réussies | succès / total |
| **Time Ratio** | Temps RLM / Temps Baseline | t_rlm / t_baseline |
| **Quality Delta** | Amélioration de qualité | score_rlm - score_baseline |
| **Token Efficiency** | Qualité par token | score / tokens_used |
| **Recursive Depth** | Profondeur moyenne des appels | Extrait des logs |

### 4.2 Visualisations à Générer

```python
# experiments/analysis.py
"""Analyse et visualisation des résultats."""

import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


def load_results(results_dir: str = "./results") -> pd.DataFrame:
    """Charge tous les fichiers de résultats."""
    all_results = []
    for f in Path(results_dir).glob("results_*.json"):
        with open(f) as file:
            all_results.extend(json.load(file))
    return pd.DataFrame(all_results)


def plot_baseline_vs_rlm(df: pd.DataFrame, output_path: str = "./figures"):
    """Génère les graphiques de comparaison Baseline vs RLM."""
    
    Path(output_path).mkdir(exist_ok=True)
    
    # 1. Success Rate par modèle
    fig, ax = plt.subplots(figsize=(10, 6))
    success_by_model = df.groupby(["model_name", "mode"])["success"].mean().unstack()
    success_by_model.plot(kind="bar", ax=ax)
    ax.set_title("Success Rate: Baseline vs RLM")
    ax.set_ylabel("Success Rate")
    ax.legend(["Baseline", "RLM"])
    plt.tight_layout()
    plt.savefig(f"{output_path}/success_rate.png", dpi=300)
    
    # 2. Time Comparison
    fig, ax = plt.subplots(figsize=(10, 6))
    time_by_model = df.groupby(["model_name", "mode"])["total_time_seconds"].mean().unstack()
    time_by_model.plot(kind="bar", ax=ax)
    ax.set_title("Average Time: Baseline vs RLM")
    ax.set_ylabel("Time (seconds)")
    plt.tight_layout()
    plt.savefig(f"{output_path}/time_comparison.png", dpi=300)
    
    # 3. Quality Score (si disponible)
    if "score" in df.columns:
        fig, ax = plt.subplots(figsize=(10, 6))
        score_by_model = df.groupby(["model_name", "mode"])["score"].mean().unstack()
        score_by_model.plot(kind="bar", ax=ax)
        ax.set_title("Quality Score: Baseline vs RLM")
        ax.set_ylabel("Score")
        plt.tight_layout()
        plt.savefig(f"{output_path}/quality_score.png", dpi=300)


def generate_report(df: pd.DataFrame, output_file: str = "REPORT.md"):
    """Génère un rapport Markdown complet."""
    
    report = f"""# 📊 Rapport: RLM avec Small Language Models

**Date**: {pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")}
**Nombre de tests**: {len(df)}

## 🏆 Résumé par Modèle

| Modèle | Mode | Success Rate | Temps Moyen | 
|--------|------|--------------|-------------|
"""
    
    summary = df.groupby(["model_name", "mode"]).agg({
        "success": "mean",
        "total_time_seconds": "mean",
    }).reset_index()
    
    for _, row in summary.iterrows():
        report += f"| {row['model_name']} | {row['mode']} | {row['success']:.1%} | {row['total_time_seconds']:.2f}s |\n"
    
    report += """

## 📈 Observations

### RLM améliore-t-il les SLMs ?

[À compléter après analyse]

### Quels modèles bénéficient le plus de RLM ?

[À compléter après analyse]

## 🔬 Méthodologie

- **Framework**: RLM (github.com/alexzhang13/rlm)
- **Provider**: OpenRouter (modèles gratuits)
- **Environnement**: Docker
- **Benchmarks**: S-NIAH, OOLONG-Mini, Reasoning Tasks

---
*Rapport généré automatiquement*
"""
    
    with open(output_file, "w") as f:
        f.write(report)
    
    print(f"📄 Report saved to: {output_file}")
```

---

## 📋 Phase 5 : Documentation et Partage

### 5.1 Structure Finale du Projet

```
slm_rlm/
├── CLAUDE.md                 # Instructions pour Claude Code
├── .claude/
│   ├── settings.local.json   # Permissions étendues
│   └── skills/
│       ├── openrouter_api.md
│       ├── rlm_testing.md
│       └── docker_exec.md
├── docker/
│   ├── Dockerfile
│   └── docker-compose.yml
├── experiments/
│   ├── config.py
│   ├── rate_limiter.py
│   ├── runner.py
│   ├── analysis.py
│   ├── benchmarks/
│   │   ├── sniah.py
│   │   ├── oolong_mini.py
│   │   └── reasoning.py
│   ├── results/
│   │   └── logs/
│   └── figures/
├── REPORT.md                 # Rapport final
└── .env                      # OPENROUTER_API_KEY
```

### 5.2 Visualiseur RLM

Le repo RLM inclut un visualiseur pour explorer les trajectoires :

```bash
# Dans le container Docker
cd visualizer/
npm install
npm run dev  # localhost:3001
```

Charger les fichiers `.jsonl` générés pour voir :
- Les appels LLM root
- Les appels récursifs (sub-LM)
- L'exécution de code dans le REPL

---

## ✅ Checklist Récapitulative

### Phase 1 : Préparation
- [ ] Créer le Dockerfile avec Python 3.12 + RLM
- [ ] Configurer `.env` avec `OPENROUTER_API_KEY`
- [ ] Tester la connexion OpenRouter
- [ ] Vérifier que Docker fonctionne

### Phase 2 : Benchmarks
- [ ] Implémenter S-NIAH adapté
- [ ] Implémenter OOLONG-Mini
- [ ] Implémenter Reasoning Tasks
- [ ] Valider les benchmarks localement

### Phase 3 : Experiments
- [ ] Exécuter baseline pour chaque modèle
- [ ] Exécuter RLM pour chaque modèle
- [ ] Collecter les logs de trajectoires
- [ ] Vérifier le rate limiting

### Phase 4 : Analyse
- [ ] Charger et nettoyer les résultats
- [ ] Générer les visualisations
- [ ] Calculer les métriques clés
- [ ] Rédiger les observations

### Phase 5 : Documentation
- [ ] Finaliser REPORT.md
- [ ] Préparer les figures pour publication
- [ ] Documenter les learnings
- [ ] Partager sur GitHub/Blog

---

## 📝 Notes Importantes

> [!WARNING]
> **Rate Limiting OpenRouter**
> - Maximum 20 requêtes/minute pour les modèles `:free`
> - Ajouter des pauses de 3-5s entre chaque appel
> - Utiliser le RateLimiter fourni

> [!TIP]
> **Recommandations de l'Article**
> - Utiliser Docker pour isoler l'exécution de code
> - Activer le logging pour analyser les trajectoires
> - Commencer par des contextes courts avant d'augmenter
> - GPT-5 utilise GPT-5-mini pour les sous-appels (cost efficiency)

> [!NOTE]
> **Différence SLM vs Frontier**
> Les SLMs ont des contextes plus limités (32K vs 128K+) et des capacités de raisonnement réduites. L'hypothèse est que RLM pourrait compenser ces limitations en décomposant les problèmes.
