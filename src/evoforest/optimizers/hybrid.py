"""Otimizacao conjunta alternada (GA + PSO) sobre o espaco CASH.

DIVISAO DE TRABALHO ENTRE AS METAHEURISTICAS

    GA  -> genes DISCRETOS : mascara de variaveis + gene de modelo
    PSO -> genes CONTINUOS : hiperparametros do modelo escolhido

Por que o gene de modelo fica no GA e nao no PSO. No espaco hierarquico, o
significado das dimensoes de hiperparametro e condicional ao modelo: a
dimensao 2 e min_samples_split no Random Forest e learning_rate no XGBoost.
Se uma particula do PSO atravessasse a fronteira entre modelos no meio da
trajetoria, sua velocidade acumulada passaria a apontar para um espaco com
outra semantica, e o termo de inercia viraria ruido. No GA, trocar de modelo
e uma mutacao pontual: descontinua por natureza, que e exatamente o que o
operador faz. Registre esse argumento na Secao 8.2, e uma decisao de
modelagem defensavel.

O CICLO

    s <- todas as variaveis ativas
    h <- centro do espaco (primeiro modelo, parametros no meio)

    repita n_cycles vezes:
        fase GA : hiperparametros congelados; evolui s e h[0]
        fase PSO: s e h[0] congelados; evolui as dimensoes ativas de h

Dois detalhes fazem isso funcionar, e a ausencia deles e o motivo mais comum
de a abordagem alternada nao convergir:

1. WARM START. Cada fase comeca do melhor resultado da fase anterior, nunca
   do zero. Sem isso o PSO desfaz o trabalho do GA a cada ciclo.
2. ELITISMO GLOBAL. O melhor par (s, h) ja visto nunca e perdido, entao a
   curva de convergencia e monotonicamente nao decrescente, que e o que se
   espera ver nos graficos da Secao 9.

ELITISMO GLOBAL, EM TRES NIVEIS

    gbest do PSO       melhor da fase de PSO corrente
    elite do GA        melhor da populacao, passa intacto entre geracoes
    global_best        melhor par (s, h) desde o inicio da execucao

O global_best e mantido pela propria FitnessFunction (best_fitness /
best_solution): toda avaliacao passa por la, entao nenhuma fase pode
destrui-lo, nem mesmo se terminar num ponto pior. E ele que o ciclo recarrega
ao final de cada iteracao e que Optimizer._result() devolve. O resultado da
execucao e o global_best, nunca a ultima solucao produzida.
"""

from __future__ import annotations

import numpy as np

from .base import Optimizer


class AlternatingGAPSO(Optimizer):
    name = "ga_pso"

    def __init__(
        self,
        fitness,
        seed,
        n_cycles: int = 5,
        ga_population: int = 20,
        ga_generations: int = 3,
        pso_particles: int = 15,
        pso_iterations: int = 3,
        crossover_rate: float = 0.9,
        mutation_rate: float | None = None,
        model_mutation_rate: float = 0.15,
        tournament_size: int = 3,
        pso_w: float = 0.7,
        pso_c1: float = 1.5,
        pso_c2: float = 1.5,
    ):
        super().__init__(fitness, seed)
        self.n_cycles = n_cycles
        self.ga_population = ga_population
        self.ga_generations = ga_generations
        self.pso_particles = pso_particles
        self.pso_iterations = pso_iterations
        self.crossover_rate = crossover_rate
        # Heuristica classica: 1/d, em media um gene muta por individuo.
        self.mutation_rate = mutation_rate or (1.0 / fitness.n_features)
        self.model_mutation_rate = model_mutation_rate
        self.tournament_size = tournament_size
        self.pso_w = pso_w
        self.pso_c1 = pso_c1
        self.pso_c2 = pso_c2
        self.cycle_log: list[dict] = []

    @property
    def is_cash(self) -> bool:
        return getattr(self.fitness.space, "is_hierarchical", False)

    # -- ciclo principal (ja funciona) -------------------------------------
    def _search(self) -> None:
        mask = self.all_features()
        h = self.fitness.space.center()
        self.fitness(mask, h)  # ponto de partida

        for cycle in range(self.n_cycles):
            mask, h = self._run_ga(mask, h)
            fitness_after_ga = self.fitness.best_fitness

            h = self._run_pso(mask, h)
            fitness_after_pso = self.fitness.best_fitness

            self.cycle_log.append(
                {
                    "cycle": cycle,
                    "evaluations": self.fitness.budget.used,
                    "fitness_after_ga": fitness_after_ga,
                    "fitness_after_pso": fitness_after_pso,
                    "n_features": int(np.asarray(mask).sum()),
                    "model": self.fitness.space.decode(h)[0],
                }
            )
            # Recupera o melhor global: as fases podem terminar numa solucao
            # pior que a melhor ja vista.
            if self.fitness.best_solution is not None:
                mask, h = (arr.copy() for arr in self.fitness.best_solution)

    @property
    def nominal_cost(self) -> int:
        """Submissoes que a busca faria sem interrupcao por orcamento.

            1 + n_cycles * (ga_population*ga_generations
                            + pso_particles*pso_iterations)

        Cache hits nao consomem orcamento, entao este valor e um TETO do
        consumo real: nominal <= budget garante que a execucao termine
        naturalmente, com todos os ciclos completos.
        """
        por_ciclo = (self.ga_population * self.ga_generations
                     + self.pso_particles * self.pso_iterations)
        return 1 + self.n_cycles * por_ciclo

    def config(self) -> dict:
        """Configuracao EFETIVA da execucao.

        Registrada no resultado porque o campo optimizer_params do JSON guarda
        o que veio da linha de comando, e nao o que o otimizador de fato usou:
        omitir a flag grava {} e apagaria o rastro dos defaults. Para um
        experimento que roda por horas, a configuracao efetiva tem de estar no
        dado bruto, nao na memoria de quem disparou o lote.
        """
        return {
            "n_cycles": self.n_cycles,
            "ga_population": self.ga_population,
            "ga_generations": self.ga_generations,
            "pso_particles": self.pso_particles,
            "pso_iterations": self.pso_iterations,
            "crossover_rate": self.crossover_rate,
            "mutation_rate": self.mutation_rate,
            "model_mutation_rate": self.model_mutation_rate,
            "tournament_size": self.tournament_size,
            "pso_w": self.pso_w,
            "pso_c1": self.pso_c1,
            "pso_c2": self.pso_c2,
            "nominal_cost": self.nominal_cost,
            "budget": self.fitness.budget.max_evaluations,
        }

    def _result(self):
        result = super()._result()
        result.extra["cycles"] = self.cycle_log
        result.extra["cycles_completed"] = len(self.cycle_log)
        result.extra["config"] = self.config()
        result.extra["selected_model"] = self.fitness.space.decode(
            result.best_h
        )[0]
        return result

    # -- utilitarios para o GA ---------------------------------------------
    def random_model_gene(self) -> float:
        """Gene de modelo aleatorio. Em espaco de modelo unico, devolve o
        valor atual (nao ha o que sortear)."""
        if not self.is_cash:
            return 0.5
        models = self.fitness.space.models
        return self.fitness.space.gene_for_model(
            models[self.rng.integers(len(models))]
        )

    def repair(self, mask: np.ndarray) -> np.ndarray:
        """Garante ao menos uma variavel ativa. O GA gera mascaras vazias,
        e garantido; sem reparo elas viram fitness -1 e desperdicam populacao."""
        mask = np.asarray(mask, dtype=bool)
        if not mask.any():
            mask[self.rng.integers(len(mask))] = True
        return mask

    # ------------------------------------------------------------------
    # FASE GA: genes DISCRETOS (mascara de variaveis + gene de modelo)
    # ------------------------------------------------------------------

    def _tournament(
        self, population: list[tuple], values: np.ndarray
    ) -> tuple[np.ndarray, float]:
        """Selecao por torneio de tamanho self.tournament_size.

        Torneio, e nao roleta, porque a aptidao aqui pode ser negativa
        (WORST_FITNESS = -1 para solucoes invalidas) e a roleta exige aptidao
        positiva. O torneio depende so da ORDEM, entao e indiferente a escala.
        """
        k = min(self.tournament_size, len(population))
        idx = self.rng.choice(len(population), size=k, replace=False)
        winner = int(idx[int(np.argmax(values[idx]))])
        mask, gene = population[winner]
        return mask.copy(), gene

    def _crossover(self, parent_a: tuple, parent_b: tuple) -> tuple[np.ndarray, float]:
        """Crossover uniforme na mascara; gene de modelo herdado de um dos pais.

        O gene de modelo NAO e recombinado por media nem por bit: ele e
        categorico, e a media de 'Random Forest' com 'LightGBM' nao designa
        modelo nenhum. Herdar de um dos pais por sorteio e a operacao correta
        para um gene desse tipo.
        """
        mask_a, gene_a = parent_a
        mask_b, gene_b = parent_b

        if self.rng.random() >= self.crossover_rate:
            return mask_a.copy(), gene_a

        from_a = self.rng.random(len(mask_a)) < 0.5
        child_mask = np.where(from_a, mask_a, mask_b)
        child_gene = gene_a if self.rng.random() < 0.5 else gene_b
        return child_mask, child_gene

    def _mutate_model_gene(self, gene: float) -> float:
        """Mutacao DISCRETA do gene de modelo: salta para outro modelo.

        Duas propriedades importam aqui e nao sairiam de graca de uma
        perturbacao continua:

        1. O salto e sempre para um modelo DIFERENTE. Uma perturbacao gaussiana
           em [0,1] quase sempre cairia de volta na mesma faixa, e a taxa
           efetiva de troca de modelo seria muito menor que
           self.model_mutation_rate.
        2. O valor resultante e o CENTRO da faixa do novo modelo
           (gene_for_model), nunca a fronteira. Genes de fronteira sao fragilizados
           por qualquer operacao numerica posterior e poderiam decodificar para
           o modelo vizinho.
        """
        if not self.is_cash:
            return gene
        space = self.fitness.space
        n_models = len(space.models)
        if n_models < 2:
            return gene
        current = space.model_index(gene)
        # sorteia entre os n-1 modelos restantes e "pula" o atual
        choice = int(self.rng.integers(n_models - 1))
        if choice >= current:
            choice += 1
        return space.gene_for_model(space.models[choice])

    def _mutate(self, mask: np.ndarray, gene: float) -> tuple[np.ndarray, float]:
        """Bit-flip na mascara; mutacao discreta no gene de modelo."""
        flips = self.rng.random(len(mask)) < self.mutation_rate
        mask = np.logical_xor(mask, flips)
        if self.rng.random() < self.model_mutation_rate:
            gene = self._mutate_model_gene(gene)
        return mask, gene

    def _run_ga(
        self, seed_mask: np.ndarray, seed_h: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evolui a mascara de variaveis E o gene de modelo, com os
        hiperparametros congelados.

        Cromossomo: (mask[d], gene_modelo). Devolve (melhor_mask, h) onde h e
        seed_h com h[0] possivelmente alterado. As dimensoes h[1:] NAO sao
        tocadas nesta fase: quem as move e o PSO.

        Orcamento: self.fitness levanta BudgetExhausted quando o saldo acaba, e
        a excecao NAO e capturada aqui de proposito. Optimizer.run() a captura
        e devolve o melhor par ja visto (elitismo global), entao interromper no
        meio de uma geracao e seguro e nao ultrapassa o teto de avaliacoes.
        """
        h_base = np.asarray(seed_h, dtype=float).copy()

        # 1. Populacao inicial. O individuo 0 e o WARM START: a melhor solucao
        #    da fase anterior entra intacta, senao o GA recomecaria do zero a
        #    cada ciclo e desfaria o trabalho do PSO.
        population: list[tuple[np.ndarray, float]] = [
            (self.repair(np.asarray(seed_mask, dtype=bool).copy()), float(h_base[0]))
        ]
        while len(population) < self.ga_population:
            population.append((self.repair(self.random_mask()), self.random_model_gene()))

        best_mask = population[0][0].copy()
        best_gene = population[0][1]
        best_value = -np.inf

        for generation in range(self.ga_generations):
            # 2a. Avaliacao. O gene de modelo entra em h[0]; o resto de h fica
            #     congelado no valor recebido do PSO.
            values = np.empty(len(population), dtype=float)
            for i, (mask, gene) in enumerate(population):
                h_i = h_base.copy()
                h_i[0] = gene
                values[i] = self.fitness(mask, h_i)
                if values[i] > best_value:
                    best_value = float(values[i])
                    best_mask = mask.copy()
                    best_gene = gene

            if generation == self.ga_generations - 1:
                # A prole da ultima geracao nunca seria avaliada: gera-la so
                # gastaria tempo sem gastar orcamento.
                break

            # 2b-2e. Nova populacao. O elite passa INTACTO (sem crossover nem
            #        mutacao), garantindo que a melhor aptidao da populacao
            #        nunca caia entre geracoes.
            elite = int(np.argmax(values))
            new_population: list[tuple[np.ndarray, float]] = [
                (population[elite][0].copy(), population[elite][1])
            ]
            while len(new_population) < self.ga_population:
                parent_a = self._tournament(population, values)
                parent_b = self._tournament(population, values)
                child_mask, child_gene = self._crossover(parent_a, parent_b)
                child_mask, child_gene = self._mutate(child_mask, child_gene)
                # 2f. Reparo ANTES de a mascara entrar na populacao: nenhum
                #     individuo vazio chega a ser avaliado.
                new_population.append((self.repair(child_mask), child_gene))
            population = new_population

        h_out = h_base.copy()
        h_out[0] = best_gene
        return best_mask, h_out

    # ------------------------------------------------------------------
    # FASE PSO: genes CONTINUOS (hiperparametros do modelo selecionado)
    # ------------------------------------------------------------------

    def _run_pso(self, mask_fixed: np.ndarray, seed_h: np.ndarray) -> np.ndarray:
        """Otimiza os hiperparametros com mascara e modelo congelados.

        Movimenta APENAS as dimensoes ativas do modelo escolhido:

            dims = self.fitness.space.active_dims(seed_h)

        Em espaco CASH isso exclui h[0] (o gene de modelo, que pertence ao GA)
        e exclui as dimensoes de parametro que sobram por o modelo escolhido ter
        menos hiperparametros que o maximo. As posicoes fora de dims sao
        copiadas de seed_h e nunca escritas, o que garante por construcao que a
        fase de PSO nao pode trocar de modelo nem perturbar dimensoes inativas.
        """
        space = self.fitness.space
        seed_h = np.asarray(seed_h, dtype=float)
        mask_fixed = np.asarray(mask_fixed, dtype=bool)
        dims = np.asarray(space.active_dims(seed_h), dtype=int)

        if dims.size == 0:  # espaco degenerado: nada continuo para otimizar
            return seed_h.copy()

        n = self.pso_particles
        k = dims.size

        # 1. Posicoes. A particula 0 e o WARM START (seed_h intacto); as demais
        #    copiam seed_h e sorteiam SO as dimensoes ativas.
        positions = np.tile(seed_h, (n, 1))
        if n > 1:
            positions[1:, dims] = self.rng.random((n - 1, k))

        # 2. Velocidades iniciais pequenas, e apenas em dims. As demais colunas
        #    ficam em zero permanentemente.
        velocities = np.zeros_like(positions)
        velocities[:, dims] = self.rng.uniform(-0.1, 0.1, size=(n, k))

        pbest = positions.copy()
        pbest_values = np.full(n, -np.inf, dtype=float)
        gbest = seed_h.copy()
        gbest_value = -np.inf

        for iteration in range(self.pso_iterations):
            # 3a-3b. Avalia e atualiza memoria pessoal e global.
            for i in range(n):
                value = self.fitness(mask_fixed, positions[i])
                if value > pbest_values[i]:
                    pbest_values[i] = value
                    pbest[i] = positions[i].copy()
                if value > gbest_value:
                    gbest_value = float(value)
                    gbest = positions[i].copy()

            if iteration == self.pso_iterations - 1:
                # Mover as particulas depois da ultima avaliacao nao muda o
                # resultado: gbest ja esta decidido.
                break

            # 3c. v = w*v + c1*r1*(pbest - x) + c2*r2*(gbest - x)
            r1 = self.rng.random((n, k))
            r2 = self.rng.random((n, k))
            velocities[:, dims] = (
                self.pso_w * velocities[:, dims]
                + self.pso_c1 * r1 * (pbest[:, dims] - positions[:, dims])
                + self.pso_c2 * r2 * (gbest[dims] - positions[:, dims])
            )

            # 3d. CLIP OBRIGATORIO. O espaco de busca e o hipercubo unitario.
            #     Sem o clip as particulas escapam de [0,1] e Param.decode
            #     satura nos extremos: dezenas de posicoes distintas passam a
            #     decodificar para a MESMA configuracao de fronteira. O cache
            #     absorve o custo, mas o enxame perde diversidade util e a
            #     busca estagna na borda do espaco.
            positions[:, dims] = np.clip(
                positions[:, dims] + velocities[:, dims], 0.0, 1.0
            )

        # 4. gbest: melhor posicao da fase. As dimensoes fora de dims sao,
        #    por construcao, identicas as de seed_h.
        return gbest
