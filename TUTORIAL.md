# Tutoriel : Reproduction du graphique RLM

Ce tutoriel explique comment reproduire le graphique de l'article RLM avec des Small Language Models (32-64K contexte).

## Prérequis

1. **Docker** installé et lancé
2. **Clé API OpenRouter** configurée dans `.env`
3. **Crédits OpenRouter** (~$10 pour tous les tests)

## Modèles disponibles

| Modèle | ID | Contexte | Prix estimé |
|--------|-----|----------|-------------|
| Olmo 3 7B Think | `olmo-3-7b-think` | 65K | ~$0.15/run |
| Olmo 3 32B Think | `olmo-3-32b-think` | 65K | ~$0.30/run |
| EssentialAI RNJ-1 | `rnj-1-instruct` | 32K | ~$0.15/run |
| Ministral 14B | `ministral-14b` | 256K | ~$0.20/run |

## Benchmarks

| Benchmark | Description | Complexité |
|-----------|-------------|------------|
| S-NIAH | Trouver une "aiguille" dans du texte | O(1) |
| OOLONG | Classification sémantique | O(n) |
| OOLONG-Pairs | Agrégation par paires | O(n²) |

---

## 1. Démarrer l'environnement

```bash
# Depuis le dossier du projet
cd /Users/lotfi/Documents/Projet/slm_rlm

# Démarrer Docker
docker-compose -f docker/docker-compose.yml up -d --build

# Vérifier que le container est prêt
docker exec slm_rlm echo "Container OK"
```

---

## 2. Lancer les tests pour UN SEUL modèle

### Option A : Tests rapides (8K uniquement)

```bash
docker exec slm_rlm bash -c "cd /app/rlm && . .venv/bin/activate && \
  export PYTHONPATH=/app/experiments:/app/rlm:\$PYTHONPATH && \
  python /app/experiments/graph_runner.py --model ministral-14b --quick"
```

Remplacer `ministral-14b` par :
- `olmo-3-7b-think`
- `olmo-3-32b-think`
- `rnj-1-instruct`

### Option B : Tests complets (8K, 16K, 32K, 64K)

```bash
docker exec slm_rlm bash -c "cd /app/rlm && . .venv/bin/activate && \
  export PYTHONPATH=/app/experiments:/app/rlm:\$PYTHONPATH && \
  python /app/experiments/graph_runner.py --model ministral-14b"
```

### Option C : Un seul benchmark

```bash
# S-NIAH uniquement
docker exec slm_rlm bash -c "cd /app/rlm && . .venv/bin/activate && \
  export PYTHONPATH=/app/experiments:/app/rlm:\$PYTHONPATH && \
  python /app/experiments/graph_runner.py --model ministral-14b --benchmark sniah"

# OOLONG uniquement
docker exec slm_rlm bash -c "cd /app/rlm && . .venv/bin/activate && \
  export PYTHONPATH=/app/experiments:/app/rlm:\$PYTHONPATH && \
  python /app/experiments/graph_runner.py --model ministral-14b --benchmark oolong"

# OOLONG-Pairs uniquement
docker exec slm_rlm bash -c "cd /app/rlm && . .venv/bin/activate && \
  export PYTHONPATH=/app/experiments:/app/rlm:\$PYTHONPATH && \
  python /app/experiments/graph_runner.py --model ministral-14b --benchmark oolong_pairs"
```

---

## 3. Lancer TOUS les tests (96 tests, ~$10)

```bash
docker exec slm_rlm bash -c "cd /app/rlm && . .venv/bin/activate && \
  export PYTHONPATH=/app/experiments:/app/rlm:\$PYTHONPATH && \
  python /app/experiments/graph_runner.py"
```

**Temps estimé** : 2-3 heures

---

## 4. Générer le graphique

Après les tests, générez le graphique :

```bash
docker exec slm_rlm bash -c "cd /app/rlm && . .venv/bin/activate && \
  export PYTHONPATH=/app/experiments:/app/rlm:\$PYTHONPATH && \
  python /app/experiments/graph_generator.py --all"
```

Le graphique sera sauvegardé dans `figures/graph_all_models.png`.

---

## 5. Récupérer les résultats

```bash
# Copier les résultats du container vers le système local
docker cp slm_rlm:/app/results/ ./results/

# Copier les graphiques
docker cp slm_rlm:/app/figures/ ./figures/
```

---

## Commandes de scripts Python personnalisés

Si vous préférez lancer les tests en Python directement :

```python
import sys
sys.path.insert(0, '/app/experiments')

from graph_runner import GraphExperimentRunner

# Créer le runner
runner = GraphExperimentRunner(verbose=True)

# Lancer les tests
results = runner.run_all_experiments(
    models=['ministral-14b'],  # Liste des modèles
    benchmarks=['sniah', 'oolong', 'oolong_pairs'],  # Benchmarks
    context_sizes=[8192, 16384, 32768, 65536],  # Tailles de contexte
    modes=['baseline', 'rlm'],  # Modes à tester
)

# Sauvegarder
runner.save_results()

# Afficher les données pour le graphique
print(runner.get_graph_data())
```

---

## Estimation des coûts par modèle

| Modèle | Tests | Coût estimé |
|--------|-------|-------------|
| Ministral 14B | 24 | ~$2.40 |
| Olmo 3 7B | 24 | ~$1.80 |
| Olmo 3 32B | 24 | ~$3.60 |
| RNJ-1 8B | 24 | ~$1.80 |
| **TOTAL** | 96 | **~$9.60** |

---

## Troubleshooting

### Erreur de rate limit
```
Error code: 429 - Rate limit exceeded
```
**Solution** : Attendre 1 minute et relancer. Le script gère automatiquement les pauses.

### Erreur de modèle non trouvé
```
Error: model_id is not valid
```
**Solution** : Vérifier l'ID du modèle sur [OpenRouter Models](https://openrouter.ai/models)

### Container Docker non démarré
```bash
docker-compose -f docker/docker-compose.yml up -d
```

### Voir les logs en temps réel
```bash
docker logs -f slm_rlm
```

---

## Format des résultats

Les résultats sont sauvegardés en JSON :

```json
{
  "benchmark": "sniah",
  "model": "ministral-14b",
  "context_size": 8192,
  "mode": "baseline",
  "success": true,
  "score": 100.0,
  "time_seconds": 5.2,
  "timestamp": "2026-01-07T12:00:00"
}
```

---

## Reproduire le graphique exact

Le graphique généré aura :
- **Axe X** : Taille du contexte (8K, 16K, 32K, 64K) en échelle log
- **Axe Y** : Score (0-100%)
- **Lignes** : S-NIAH (orange △), OOLONG (bleu □), OOLONG-Pairs (bleu □)
- **Panels** : Gauche = Baseline, Droite = RLM

Cela correspond au format du graphique de l'article RLM original.
