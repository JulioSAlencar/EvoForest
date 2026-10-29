"""Derivacao da parametrizacao do GA+PSO a partir do orcamento de avaliacoes.

NAO executa modelos. E aritmetica sobre a estrutura de laco real de
AlternatingGAPSO, para que a configuracao usada numa execucao seja auditavel
e reproduzivel em vez de arbitrada -- ou, pior, silenciosamente truncada.

CUSTO NOMINAL (numero de SUBMISSOES a funcao de aptidao)

    nominal = 1 + n_cycles * (ga_population * ga_generations
                              + pso_particles * pso_iterations)

O 1 inicial e o ponto de partida avaliado antes do primeiro ciclo.

Submissao nao e o mesmo que avaliacao: cache hits nao consomem orcamento.
Logo o nominal e um TETO do consumo real, e

    nominal <= budget  =>  a execucao termina naturalmente, nunca por
                           BudgetExhausted, e todos os ciclos completam.

E por isso que `evoforest run` deriva a configuracao do orcamento em vez de
usar os defaults da classe: os defaults custam 526 submissoes e, sob um
orcamento de 300, seriam interrompidos no meio do terceiro ciclo.

CACHE HITS GARANTIDOS (piso, nao estimativa)

  - fase GA, geracao 0: o individuo 0 e o warm start, ja avaliado     -> 1
  - fase GA, geracao g>0: o individuo 0 e o elite da geracao g-1      -> 1 cada
  - fase PSO, iteracao 0: a particula 0 e seed_h, ja avaliado pelo GA -> 1

    piso_cache = n_cycles * (ga_generations + 1)

RESTRICOES ESTRUTURAIS, lidas do codigo e nao de preferencia:

  ga_generations >= 2  _run_ga avalia a populacao e sai quando
                       generation == ga_generations - 1. Com 1 geracao nao ha
                       torneio, crossover nem mutacao: o GA vira amostragem
                       aleatoria de mascaras.
  pso_iterations >= 2  _run_pso avalia o enxame e sai quando
                       iteration == pso_iterations - 1. Com 1 iteracao nao ha
                       atualizacao de velocidade: o PSO vira amostragem
                       aleatoria de hiperparametros.
  n_cycles >= 2        com 1 ciclo a execucao e GA -> PSO e termina; nao ha
                       alternancia, o GA nunca reconsidera a mascara a luz dos
                       hiperparametros que o PSO encontrou.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

# Faixas varridas. Limites inferiores vem das restricoes estruturais acima;
# os superiores sao os defaults da classe AlternatingGAPSO.
GRID = {
    "n_cycles": range(2, 9),
    "ga_population": range(8, 25, 2),
    "ga_generations": range(2, 5),
    "pso_particles": range(5, 21),
    "pso_iterations": range(2, 5),
}

DEFAULTS = dict(n_cycles=5, ga_population=20, ga_generations=3,
                pso_particles=15, pso_iterations=3)

# Piso para considerar uma fase SUBSTANTIVA, e nao apenas formalmente valida.
# Uma fase com populacao 8 em 2 geracoes cabe no orcamento, mas nao 'otimiza'
# coisa alguma: cumpre tabela. A recomendacao automatica exige estes minimos.
SUBSTANTIVE = dict(ga_population=12, ga_generations=3,
                   pso_particles=8, pso_iterations=3)

# Faixa aceitavel da fatia do ciclo gasta no GA. Uma fase que recebe 10% do
# ciclo nao otimiza; os defaults da classe usam 57%, dentro da faixa.
GA_SHARE_RANGE = (0.40, 0.70)


@dataclass(frozen=True)
class Config:
    n_cycles: int
    ga_population: int
    ga_generations: int
    pso_particles: int
    pso_iterations: int

    @property
    def ga_per_cycle(self) -> int:
        return self.ga_population * self.ga_generations

    @property
    def pso_per_cycle(self) -> int:
        return self.pso_particles * self.pso_iterations

    @property
    def per_cycle(self) -> int:
        return self.ga_per_cycle + self.pso_per_cycle

    @property
    def nominal(self) -> int:
        return 1 + self.n_cycles * self.per_cycle

    @property
    def ga_share(self) -> float:
        return self.ga_per_cycle / self.per_cycle

    @property
    def cache_floor(self) -> int:
        return self.n_cycles * (self.ga_generations + 1)

    @property
    def min_usage(self) -> int:
        """Consumo de orcamento no pior caso (so os cache hits garantidos)."""
        return self.nominal - self.cache_floor

    def as_dict(self) -> dict:
        return asdict(self)

    def as_json(self) -> str:
        return json.dumps(self.as_dict())

    def label(self) -> str:
        return (f"{self.n_cycles}c x (GA {self.ga_population}x{self.ga_generations}"
                f" + PSO {self.pso_particles}x{self.pso_iterations})")


def nominal_cost(params: dict) -> int:
    """Custo nominal de um dicionario de parametros, completando com os
    defaults da classe o que nao tiver sido informado."""
    full = {**DEFAULTS, **{k: v for k, v in params.items() if k in DEFAULTS}}
    return Config(**full).nominal


def feasible(budget: int, *, substantive: bool = True,
             ga_share_range: tuple[float, float] = GA_SHARE_RANGE) -> list[Config]:
    """Configuracoes que cabem no orcamento e mantem as duas fases vivas."""
    lo, hi = ga_share_range
    floors = SUBSTANTIVE if substantive else {
        "ga_population": min(GRID["ga_population"]),
        "ga_generations": min(GRID["ga_generations"]),
        "pso_particles": min(GRID["pso_particles"]),
        "pso_iterations": min(GRID["pso_iterations"]),
    }
    out = []
    for nc in GRID["n_cycles"]:
        for gp in GRID["ga_population"]:
            if gp < floors["ga_population"]:
                continue
            for gg in GRID["ga_generations"]:
                if gg < floors["ga_generations"]:
                    continue
                for pp in GRID["pso_particles"]:
                    if pp < floors["pso_particles"]:
                        continue
                    for pi in GRID["pso_iterations"]:
                        if pi < floors["pso_iterations"]:
                            continue
                        c = Config(nc, gp, gg, pp, pi)
                        if c.nominal <= budget and lo <= c.ga_share <= hi:
                            out.append(c)
    return out


def recommend(budget: int) -> Config:
    """A configuracao usada por `evoforest run` quando nada e passado a mao.

    Criterio, nesta ordem:

      1. o maximo de ciclos que ainda comporta fases substantivas -- a
         alternancia e o mecanismo do metodo, entao ciclos vem primeiro;
      2. entre os de mesmo numero de ciclos, o maior custo nominal que ainda
         cabe: orcamento nao gasto e orcamento jogado fora;
      3. desempate pela fatia do GA mais proxima de 0,57, a dos defaults.

    Com budget=300 isto devolve 4 x (GA 14x3 + PSO 8x4), nominal 297 -- a
    mesma configuracao do benchmark arquivado em paper/.
    """
    candidates = feasible(budget)
    if not candidates:
        # Orcamento apertado: relaxa o piso de 'substantiva' e avisa via label.
        candidates = feasible(budget, substantive=False)
    if not candidates:
        raise ValueError(
            f"orcamento de {budget} avaliacoes nao comporta nem a menor "
            f"configuracao valida do GA+PSO (minimo ~53). Use --budget maior "
            f"ou passe --optimizer-params a mao."
        )
    return max(
        candidates,
        key=lambda c: (c.n_cycles, c.nominal, -abs(c.ga_share - 0.57)),
    )


def is_substantive(config: Config) -> bool:
    """A configuracao mantem as duas fases com tamanho de trabalho, ou so
    cumpre tabela? Serve para avisar quando o orcamento apertou tanto que a
    recomendacao teve de relaxar os pisos."""
    return (config.ga_population >= SUBSTANTIVE["ga_population"]
            and config.ga_generations >= SUBSTANTIVE["ga_generations"]
            and config.pso_particles >= SUBSTANTIVE["pso_particles"]
            and config.pso_iterations >= SUBSTANTIVE["pso_iterations"])


def families(candidates: list[Config]) -> dict[str, list[Config]]:
    """Tres familias, para inspecao manual em `evoforest calibrate`.

    A  poucos ciclos, populacao/enxame proximos dos defaults
    B  muitos ciclos, populacao/enxame reduzidos
    C  reducao conjunta e equilibrada
    """
    d = DEFAULTS
    A = [c for c in candidates
         if c.ga_population >= d["ga_population"] - 4
         and c.pso_particles >= d["pso_particles"] - 3
         and c.ga_generations == d["ga_generations"]
         and c.pso_iterations == d["pso_iterations"]]
    B = [c for c in candidates if c.n_cycles >= d["n_cycles"]]
    C = [c for c in candidates
         if 3 <= c.n_cycles <= 4
         and 10 <= c.ga_population <= 16
         and 8 <= c.pso_particles <= 12]
    return {"A (menos ciclos)": A, "B (populacoes menores)": B,
            "C (reducao conjunta)": C}
