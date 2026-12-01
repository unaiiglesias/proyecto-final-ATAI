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