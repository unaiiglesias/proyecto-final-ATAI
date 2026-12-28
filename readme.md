## Puesta en marcha

1. Instala [uv](https://docs.astral.sh/uv/getting-started/installation/) (en Windows, desde PowerShell) y abre una terminal nueva:
    ```powershell
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    ```
2. Desde la raíz del repo, crea el entorno y registra el kernel de Jupyter:
    ```powershell
    uv sync
    uv run ipython kernel install --user --env VIRTUAL_ENV "$PWD/.venv" --name=atai
    ```
3. En VS Code, abre un notebook y elige *Select Kernel* → *Jupyter Kernel* → **atai** (si no aparece, recarga la ventana).

| Quiero... | Comando |
|---|---|
| Añadir una librería | `uv add nombre` |
| Quitar una librería | `uv remove nombre` |
| Actualizar mi entorno tras un `git pull` | `uv sync` |
| Borrar el kernel | `uvx --from jupyter-client jupyter-kernelspec uninstall atai` |

Si mueves o renombras la carpeta del proyecto, repite el paso 2.

## Experimentos

`src/benchmark/benchmark.py` entrena cada variante con varias semillas y compara los resultados. Los agentes son copias de las clases de los notebooks y estan en src/benchmark/agents.py: al cambiar un notebook, hay qeu copiar tambien el cambio ahi. Para añadir una variante, copiar su clase en `agents.py` y aladir a `VARIANTS` en `benchmark.py`.

| Para hacer | Comando |
|---|---|
| Lanzar todas las variantes, 10 semillas | `uv run python src/benchmark/benchmark.py run` |
| Lanzar solo algunas | `uv run python src/benchmark/benchmark.py run baseline rainbow` |
| Regenerar la tabla y la gráfica | `uv run python src/benchmark/benchmark.py report` |
| Una gráfica por variante noisy (cada semilla, junto a su versión ε-greedy) | `uv run python src/benchmark/plot_noisy.py` |

Cada ejecución se guarda en `results/<entorno>_<frames>frames/<variante>/seed_N.json` en cuanto termina, y las ya guardadas no se repiten (salvo con `--force`), así que se puede interrumpir y relanzar. La tabla y la gráfica quedan en `comparison.txt` y `comparison.png` en la misma carpeta. Opciones: `--env` (por defecto `CartPole-v1`), `--seeds`, `--frames` (por defecto 25000), `--jobs`, `--force`.

## Requisitos
    Ultimo: No basta con coger un nuevo entorno y copiar-pegar, hay que hacer algo de curro. Lo mas chulo es implementar un metodo nuevo

## Documentacion
    Iñigo recomienda pdf
    No ser excesivamente chapas 1-2 hojas por metodo, pero no mas
    Comparacion: n-step con Deep Q y Doueble Q con Deep Q (separadamente, no los 2 iniciales entre ellos)
                 Ser riguroso en los experimentos, con entrenar 1 vez y experimentar 1 vez no basta. Hacer multiples entrenamientos y experimentos para comparar con las medias. No poner solo la media final, sacar mas metricas
    Comparacion rainbow (put every method together): Aqui si que todos con todos
    Stable-Baselines3 parece la parte mas facil, dice Iñigo que literalmente seguir un tutorial y listo
    Trabajo libre (se pueden mergear grupos si quedamos pocos): En la parte de explicar que hemos hecho, vender el pescado
    Individual contribution report: Cuidado con decir que todos hemos hecho lo mismo (si es mentira), que luego en las entrevistas penaliza a todos

## Deadlines
    - [ ] ⚡ Requerimiento minimo: n-step + double Q-learnign + Dueling network (11-12)
        - [ ] Implementacion
        - [ ] Informe
    - [ ] 🔹 Prioritized experience replay (18-12)
        - [ ] Implementacion
        - [ ] Informe
    - [ ] 🔹 Put every method together: Deep QN + dueling + Double QL + PER (18-12)
        - [ ] Implementacion
        - [ ] Informe
    - [ ] 🔹 Testing Stable-Baselines3 (18-12)
        - [ ] Implementacion
        - [ ] Informe
    - [ ] ☕ Free extra (28-12)
        - [ ] Implementacion
        - [ ] Informe

## Hyperparameters
    - Prioritized Experience Replay:
        kappa = 0.6, beta = 0.4