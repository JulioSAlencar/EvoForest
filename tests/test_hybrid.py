"""Testes do motor GA+PSO alternado.

Estes testes verificam INVARIANTES do algoritmo, nao desempenho preditivo. Um
otimizador pode rodar sem erro e ainda assim violar o protocolo: gastar mais
orcamento do que recebeu, mover o gene de modelo dentro do PSO, ou devolver a
ultima solucao em vez da melhor. E isso que se checa aqui.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evoforest import Budget, FitnessFunction, get_space
from evoforest.data import load_sklearn, make_split
from evoforest.optimizers import AlternatingGAPSO


# -- utilitarios ------------------------------------------------------------

class RecordingFitness(FitnessFunction):
    """Registra todo par (mask, h) submetido, inclusive os que dao cache hit.

    Necessario porque FitnessFunction.history so guarda avaliacoes que
    consumiram orcamento; varios invariantes (clip do PSO, dimensoes inativas,
    mascara nao vazia) precisam ser verificados em TODA submissao.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.submitted: list[tuple[np.ndarray, np.ndarray]] = []
        self.holdout_calls = 0

    def __call__(self, mask, h):
        self.submitted.append(
            (np.asarray(mask, dtype=bool).copy(), np.asarray(h, dtype=float).copy())
        )
        return super().__call__(mask, h)

    def evaluate_holdout(self, *args, **kwargs):
        self.holdout_calls += 1
        return super().evaluate_holdout(*args, **kwargs)


def build(model="cash", budget=40, seed=0, dataset="wine", cls=RecordingFitness,
          **fit_kwargs):
    split = make_split(load_sklearn(dataset), seed=seed)
    space = get_space(model)
    fitness = cls(
        split.X_train, split.y_train, space, Budget(budget), seed=seed, **fit_kwargs
    )
    return split, space, fitness


def small_optimizer(fitness, seed=0, **kwargs):
    """Configuracao reduzida: os testes precisam ser rapidos (Secao 18)."""
    defaults = dict(
        n_cycles=2, ga_population=6, ga_generations=2,
        pso_particles=5, pso_iterations=2,
    )
    defaults.update(kwargs)
    return AlternatingGAPSO(fitness, seed=seed, **defaults)


# -- Teste 1: mascara nunca vazia -------------------------------------------

def test_1_mascara_submetida_nunca_e_vazia():
    """O GA gera mascaras vazias por crossover e mutacao; o reparo tem de
    interceptar TODAS antes da avaliacao."""
    _, _, fitness = build(budget=60)
    small_optimizer(fitness).run()

    assert fitness.submitted, "nenhuma solucao foi submetida"
    vazias = [i for i, (mask, _) in enumerate(fitness.submitted) if mask.sum() == 0]
    assert not vazias, f"{len(vazias)} mascaras vazias chegaram a funcao de aptidao"


def test_1b_repair_ativa_ao_menos_uma_variavel():
    _, _, fitness = build(budget=2)
    optimizer = small_optimizer(fitness)
    vazia = np.zeros(fitness.n_features, dtype=bool)
    reparada = optimizer.repair(vazia)
    assert reparada.sum() >= 1


# -- Teste 2: gene de modelo valido -----------------------------------------

def test_2_gene_de_modelo_sempre_decodifica_para_um_modelo_valido():
    from evoforest.search_spaces import MODEL_NAMES

    _, space, fitness = build(budget=60)
    small_optimizer(fitness).run()

    for _, h in fitness.submitted:
        assert space.decode(h)[0] in MODEL_NAMES


def test_2b_mutacao_do_gene_e_discreta_e_troca_de_modelo():
    """A mutacao do gene nao e uma perturbacao continua: ela SEMPRE cai em
    outro modelo, e no centro da faixa dele."""
    _, space, fitness = build(budget=2)
    optimizer = small_optimizer(fitness)

    for model in space.models:
        gene = space.gene_for_model(model)
        for _ in range(30):
            novo = optimizer._mutate_model_gene(gene)
            assert space.model_of(np.array([novo])) != model, "mutacao nao trocou de modelo"
            assert novo == space.gene_for_model(space.model_of(np.array([novo])))


# -- Teste 3: PSO dentro do hipercubo ---------------------------------------

def test_3_pso_mantem_posicoes_em_zero_um():
    _, space, fitness = build(budget=40)
    optimizer = small_optimizer(fitness, pso_particles=6, pso_iterations=4)

    mask = optimizer.all_features()
    h = space.center()
    optimizer._run_pso(mask, h)

    for _, submitted in fitness.submitted:
        assert np.all(submitted >= 0.0) and np.all(submitted <= 1.0), (
            f"posicao fora do hipercubo unitario: {submitted}"
        )


# -- Teste 4: dimensoes inativas --------------------------------------------

def test_4_pso_nao_toca_gene_de_modelo_nem_dimensoes_inativas():
    _, space, fitness = build(budget=40)
    optimizer = small_optimizer(fitness, pso_particles=6, pso_iterations=3)

    mask = optimizer.all_features()
    h = space.center()
    h[0] = space.gene_for_model("random_forest")  # k = 6 < K = 7 -> ha dim inativa
    ativas = set(space.active_dims(h).tolist())
    inativas = [d for d in range(len(space)) if d not in ativas]
    assert 0 in inativas, "o gene de modelo deveria estar fora de active_dims"

    resultado = optimizer._run_pso(mask, h)

    for _, submitted in fitness.submitted:
        for d in inativas:
            assert submitted[d] == h[d], f"PSO alterou a dimensao inativa {d}"
    for d in inativas:
        assert resultado[d] == h[d]
    assert space.decode(resultado)[0] == "random_forest", "o PSO trocou de modelo"


def test_4b_ga_nao_toca_os_hiperparametros_continuos():
    """Espelho do teste 4: na fase do GA, h[1:] fica congelado."""
    _, space, fitness = build(budget=40)
    optimizer = small_optimizer(fitness)

    h = space.center()
    h[1:] = np.linspace(0.11, 0.89, len(space) - 1)  # assinatura reconhecivel
    optimizer._run_ga(optimizer.all_features(), h)

    for _, submitted in fitness.submitted:
        assert np.array_equal(submitted[1:], h[1:]), "o GA alterou hiperparametros"


# -- Teste 5: orcamento ------------------------------------------------------

@pytest.mark.parametrize("budget", [5, 17, 50])
def test_5_nunca_ultrapassa_o_orcamento(budget):
    _, _, fitness = build(budget=budget)
    result = small_optimizer(fitness, n_cycles=5).run()
    assert fitness.budget.used <= budget
    assert result.evaluations_used <= budget


def test_5b_orcamento_apertado_ainda_devolve_resultado_valido():
    """Esgotar no meio da primeira geracao do GA e o caso normal, nao um erro."""
    _, _, fitness = build(budget=3)
    result = small_optimizer(fitness).run()
    assert result.best_mask.sum() >= 1
    assert np.isfinite(result.best_fitness)


# -- Teste 6: cache ----------------------------------------------------------

def test_6_reavaliacao_do_elite_vira_cache_hit():
    """O elite do GA e reavaliado a cada geracao. Isso NAO pode consumir
    orcamento: e a mesma configuracao, nao ha treinamento novo."""
    _, _, fitness = build(budget=80)
    small_optimizer(fitness, ga_generations=3, n_cycles=2).run()
    assert fitness.budget.cache_hits > 0, (
        "nenhum cache hit: o elitismo esta reavaliando do zero"
    )
    assert fitness.budget.used + fitness.budget.cache_hits == len(fitness.submitted) - _vazias(fitness)


def _vazias(fitness) -> int:
    return sum(1 for mask, _ in fitness.submitted if mask.sum() == 0)


# -- Teste 7: holdout --------------------------------------------------------

def test_7_holdout_nao_e_consultado_durante_a_busca():
    split, _, fitness = build(budget=40)
    small_optimizer(fitness).run()

    assert fitness.holdout_calls == 0, "o holdout foi tocado durante a busca"
    assert "X_test" not in vars(fitness) and "y_test" not in vars(fitness)

    fitness.evaluate_holdout(split.X_test, split.y_test)
    assert fitness.holdout_calls == 1, "o holdout deve ser avaliado uma unica vez"


# -- Teste 8: reprodutibilidade ---------------------------------------------

def test_8_mesma_seed_produz_o_mesmo_resultado():
    def executar():
        _, _, fitness = build(budget=45, seed=42)
        return small_optimizer(fitness, seed=42).run()

    a, b = executar(), executar()
    assert a.best_fitness == b.best_fitness
    assert np.array_equal(a.best_mask, b.best_mask)
    assert np.array_equal(a.best_h, b.best_h)
    assert a.evaluations_used == b.evaluations_used


def test_8b_seeds_diferentes_produzem_trajetorias_diferentes():
    """Contraprova: se mudar a semente nao muda nada, a semente nao esta
    sendo usada e o teste 8 seria vacuo."""
    def executar(seed):
        _, _, fitness = build(budget=45, seed=42)
        small_optimizer(fitness, seed=seed).run()
        return [tuple(h) for _, h in fitness.submitted]

    assert executar(1) != executar(2)


# -- Teste 9: global best nunca piora ---------------------------------------

def test_9_melhor_fitness_e_monotonicamente_nao_decrescente():
    _, _, fitness = build(budget=60)
    result = small_optimizer(fitness).run()

    curva = [registro["best_so_far"] for registro in fitness.history]
    assert curva, "historico vazio"
    assert all(b >= a for a, b in zip(curva, curva[1:])), "o global best piorou"
    assert result.best_fitness == pytest.approx(max(curva))


def test_9b_resultado_e_o_global_best_e_nao_a_ultima_solucao():
    _, _, fitness = build(budget=60)
    result = small_optimizer(fitness).run()

    melhor_do_historico = max(r["fitness"] for r in fitness.history)
    assert result.best_fitness == pytest.approx(melhor_do_historico)


# -- Teste 10: integracao ----------------------------------------------------

@pytest.mark.slow
def test_10_execucao_real_em_breast_cancer():
    """Execucao pequena de ponta a ponta, incluindo a avaliacao de holdout."""
    split, space, fitness = build(
        model="cash", budget=50, seed=42, dataset="breast_cancer"
    )
    result = small_optimizer(fitness, seed=42, n_cycles=3).run()

    assert fitness.budget.used <= 50
    assert result.best_fitness > 0.5, "resultado implausivel para breast_cancer"
    assert result.best_mask.sum() >= 1

    relatorio = fitness.evaluate_holdout(split.X_test, split.y_test,
                                         result.best_mask, result.best_h)
    assert relatorio["selected_model"] in space.models
    assert 0.0 <= relatorio["metrics"]["balanced_accuracy"] <= 1.0
    assert relatorio["n_features_selected"] == int(result.best_mask.sum())


# -- Ciclo alternado ---------------------------------------------------------

@pytest.mark.slow
def test_ciclo_alterna_ga_e_pso_e_registra_cycle_log():
    _, _, fitness = build(model="cash", budget=200, seed=0, dataset="wine")
    optimizer = small_optimizer(fitness, n_cycles=3)
    result = optimizer.run()

    ciclos = result.extra["cycles"]
    assert len(ciclos) >= 2, "o ciclo alternado nao completou duas iteracoes"
    for registro in ciclos:
        assert set(registro) >= {
            "cycle", "evaluations", "fitness_after_ga", "fitness_after_pso",
            "n_features", "model",
        }
        assert registro["fitness_after_pso"] >= registro["fitness_after_ga"], (
            "o global best caiu durante a fase de PSO"
        )
    assert result.extra["selected_model"] in fitness.space.models


@pytest.mark.slow
def test_warm_start_carrega_a_solucao_entre_as_fases():
    """A primeira solucao submetida por cada fase e a melhor da fase anterior."""
    _, space, fitness = build(model="cash", budget=60, seed=0)
    optimizer = small_optimizer(fitness)

    mask_semente = optimizer.all_features()
    h_semente = space.center()
    optimizer._run_ga(mask_semente, h_semente)

    primeira_mask, primeiro_h = fitness.submitted[0]
    assert np.array_equal(primeira_mask, mask_semente)
    assert primeiro_h[0] == h_semente[0]

    fitness.submitted.clear()
    optimizer._run_pso(mask_semente, h_semente)
    _, primeiro_h_pso = fitness.submitted[0]
    assert np.array_equal(primeiro_h_pso, h_semente), "a particula 0 nao e o warm start"
