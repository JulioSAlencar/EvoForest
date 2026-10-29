"""Carregamento de bases e protocolo de particionamento.

O protocolo e o mesmo para TODOS os metodos comparados, sob pena de a
comparacao ser injusta:

    base --[80/20 estratificado, semente fixa]--> treino | holdout

Toda a otimizacao ocorre sobre o treino. O holdout e tocado uma unica vez, ao
final, por FitnessFunction.evaluate_holdout. Esse cuidado responde ao vies de
selecao documentado por Cawley e Talbot (2010).

O rotulo e sempre codificado para inteiros 0..C-1 (LabelEncoder). Sem isso o
XGBoost recusa alvos categoricos como os de credit-g ('good'/'bad'), e o
comportamento passaria a depender da base.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

TEST_SIZE = 0.2

# Diretorio de bases baixadas manualmente. Existe por um motivo concreto:
# credit-card-fraud (OpenML 1597) tem 150,8 MB e o download pelo
# fetch_openml trunca de forma reprodutivel em algumas redes. Tendo o arquivo
# em disco, o pipeline nao depende mais de rede para essa base.
LOCAL_DATASETS_DIR = Path(
    os.environ.get(
        "EVOFOREST_DATASETS_DIR", Path(__file__).resolve().parents[2] / "datasets"
    )
)

SKLEARN_LOADERS = {
    "breast_cancer": "load_breast_cancer",
    "wine": "load_wine",
    "digits": "load_digits",
}


@dataclass
class Dataset:
    name: str
    X: pd.DataFrame
    y: np.ndarray
    source: str = "sklearn"
    openml_id: int | None = None
    class_names: list[str] = field(default_factory=list)

    @property
    def n_samples(self) -> int:
        return int(len(self.X))

    @property
    def n_features(self) -> int:
        return int(self.X.shape[1])

    @property
    def n_classes(self) -> int:
        return int(len(np.unique(self.y)))

    @property
    def imbalance_ratio(self) -> float:
        """Razao entre a classe mais frequente e a menos frequente."""
        counts = np.bincount(np.asarray(self.y, dtype=int))
        counts = counts[counts > 0]
        return float(counts.max() / counts.min())

    def summary(self) -> dict:
        """Vai inteiro para o JSON de resultado."""
        return {
            "name": self.name,
            "source": self.source,
            "openml_id": self.openml_id,
            "n_samples": self.n_samples,
            "n_features": self.n_features,
            "n_classes": self.n_classes,
            "imbalance_ratio": round(self.imbalance_ratio, 3),
        }


@dataclass
class Split:
    X_train: pd.DataFrame
    y_train: np.ndarray
    X_test: pd.DataFrame
    y_test: np.ndarray
    test_size: float = TEST_SIZE
    seed: int = 0


def _finalize(name: str, X, y, source: str, openml_id: int | None = None) -> Dataset:
    X = pd.DataFrame(X).reset_index(drop=True)
    X.columns = [str(c) for c in X.columns]
    encoder = LabelEncoder()
    y_enc = encoder.fit_transform(np.asarray(y).ravel())
    return Dataset(
        name=name,
        X=X,
        y=np.asarray(y_enc, dtype=int),
        source=source,
        openml_id=openml_id,
        class_names=[str(c) for c in encoder.classes_],
    )


def load_sklearn(name: str) -> Dataset:
    """Bases embutidas no scikit-learn: nao exigem rede, servem de smoke test."""
    import sklearn.datasets as skd

    if name not in SKLEARN_LOADERS:
        raise KeyError(
            f"base sklearn desconhecida: {name}. Use {list(SKLEARN_LOADERS)}"
        )
    bunch = getattr(skd, SKLEARN_LOADERS[name])(as_frame=True)
    return _finalize(name, bunch.data, bunch.target, source="sklearn")


def _parse_arff_header(caminho: Path) -> tuple[list[str], list[str], int]:
    """Le o cabecalho ARFF: devolve (nomes, tipos, linhas_ate_o_data).

    Aceita nomes de atributo entre aspas simples, duplas ou sem aspas, que sao
    as tres formas que o OpenML emite.
    """
    nomes: list[str] = []
    tipos: list[str] = []
    padrao = re.compile(
        r"@attribute\s+(?:'([^']*)'|\"([^\"]*)\"|(\S+))\s+(.*)", re.IGNORECASE
    )
    with open(caminho, "r", encoding="utf-8") as arquivo:
        for numero, linha in enumerate(arquivo):
            despido = linha.strip()
            if despido.lower().startswith("@attribute"):
                casou = padrao.match(despido)
                if casou is None:
                    raise ValueError(
                        f"{caminho.name}: linha @attribute mal formada: {despido[:80]}"
                    )
                nomes.append(casou.group(1) or casou.group(2) or casou.group(3))
                tipos.append(casou.group(4).strip())
            elif despido.lower() == "@data":
                return nomes, tipos, numero + 1
    raise ValueError(f"{caminho.name}: ARFF sem secao @data (arquivo truncado?)")


def _e_nominal(tipo: str) -> bool:
    """Atributo nominal ARFF: uma lista de niveis entre chaves."""
    return tipo.strip().startswith("{")


def load_arff(
    caminho: str | Path, name: str, target: str | None = None,
    openml_id: int | None = None,
) -> Dataset:
    """Carrega um ARFF local, com a mesma semantica de load_openml.

    O alvo e o ULTIMO atributo quando `target` nao e informado. E a convencao
    do ARFF e coincide com o `default_target_attribute` que o OpenML declara
    para as bases deste projeto; ainda assim, prefira informar `target`
    explicitamente quando o valor for conhecido, para que uma mudanca de ordem
    das colunas falhe alto em vez de trocar o alvo em silencio.

    Atributos nominais viram Categorical do pandas, como faz o fetch_openml.
    Isso importa: modeling.column_types distingue numerico de categorico pelo
    dtype, e um nominal lido como inteiro seria pre-processado como numero.
    """
    caminho = Path(caminho)
    if not caminho.exists():
        raise FileNotFoundError(f"ARFF local nao encontrado: {caminho}")

    nomes, tipos, salto = _parse_arff_header(caminho)
    if not nomes:
        raise ValueError(f"{caminho.name}: ARFF sem atributos declarados")

    if target is None:
        target = nomes[-1]
    if target not in nomes:
        raise KeyError(
            f"{caminho.name}: alvo '{target}' nao esta entre os atributos "
            f"declarados ({nomes[:3]}...{nomes[-3:]})"
        )

    quadro = pd.read_csv(
        caminho,
        skiprows=salto,
        header=None,
        names=nomes,
        na_values=["?"],
        quotechar="'",
        skipinitialspace=True,
    )
    if len(quadro) == 0:
        raise ValueError(f"{caminho.name}: nenhuma linha de dados apos @data")

    for nome, tipo in zip(nomes, tipos):
        if _e_nominal(tipo):
            quadro[nome] = pd.Categorical(quadro[nome].astype("string"))

    y = quadro[target]
    X = quadro.drop(columns=[target])
    return _finalize(name, X, y, source="arff_local", openml_id=openml_id)


def find_local_arff(name: str, data_id: int | None = None) -> Path | None:
    """Procura um ARFF baixado manualmente para esta base.

    Convencao de nomes, por ordem de preferencia:

        datasets/<name>/<qualquer>-<data_id>.arff
        datasets/<name>/<qualquer>.arff

    O ID no nome do arquivo e proposital: torna a proveniencia visivel no
    proprio sistema de arquivos, de modo que trocar a base por engano exige
    renomear o arquivo.
    """
    pasta = LOCAL_DATASETS_DIR / name
    if not pasta.is_dir():
        return None
    if data_id is not None:
        com_id = sorted(pasta.glob(f"*-{int(data_id)}.arff"))
        if com_id:
            return com_id[0]
    quaisquer = sorted(pasta.glob("*.arff"))
    return quaisquer[0] if quaisquer else None


def load_openml(name: str, data_id: int | None = None) -> Dataset:
    """Base do OpenML.

    Prefira SEMPRE data_id a nome: nomes do OpenML nao sao unicos nem estaveis,
    e o experimento so e reproduzivel por terceiros com o ID fixado. Rode
    experiments/resolve_datasets.py para descobrir e fixar os IDs em
    config/datasets.yaml.

    ARQUIVO LOCAL TEM PRECEDENCIA. Se existir datasets/<name>/*-<data_id>.arff,
    ele e usado e nenhuma requisicao de rede e feita. O ID continua sendo
    registrado no Dataset, entao a proveniencia nao muda: o arquivo local e o
    mesmo conteudo do OpenML, apenas obtido por outro meio.
    Confira o md5 contra o md5_checksum do OpenML ao trocar o arquivo.
    """
    from sklearn.datasets import fetch_openml

    local = find_local_arff(name, data_id)
    if local is not None:
        return load_arff(local, name=name, openml_id=data_id)

    if data_id is not None:
        bunch = fetch_openml(data_id=int(data_id), as_frame=True, parser="auto")
    else:
        bunch = fetch_openml(name=name, version=1, as_frame=True, parser="auto")

    resolved = bunch.details.get("id") if hasattr(bunch, "details") else None
    return _finalize(
        name,
        bunch.data,
        bunch.target,
        source="openml",
        openml_id=int(resolved) if resolved else data_id,
    )


def subsample(dataset: Dataset, max_samples: int, seed: int) -> Dataset:
    """Subamostragem ESTRATIFICADA, preservando a proporcao entre classes.

    Usada nas bases grandes (adult, credit-card-fraud). Precisa ser reportada
    junto com qualquer resultado: e uma alteracao do objeto de estudo, nao um
    detalhe de implementacao.
    """
    if max_samples is None or dataset.n_samples <= max_samples:
        return dataset

    X_sub, _, y_sub, _ = train_test_split(
        dataset.X,
        dataset.y,
        train_size=int(max_samples),
        stratify=dataset.y,
        random_state=seed,
    )
    return Dataset(
        name=dataset.name,
        X=X_sub.reset_index(drop=True),
        y=np.asarray(y_sub, dtype=int),
        source=dataset.source,
        openml_id=dataset.openml_id,
        class_names=dataset.class_names,
    )


def make_split(dataset: Dataset, seed: int, test_size: float = TEST_SIZE) -> Split:
    """Particao 80/20 estratificada com semente fixa."""
    X_train, X_test, y_train, y_test = train_test_split(
        dataset.X,
        dataset.y,
        test_size=test_size,
        stratify=dataset.y,
        random_state=seed,
    )
    return Split(
        X_train=X_train.reset_index(drop=True),
        y_train=np.asarray(y_train, dtype=int),
        X_test=X_test.reset_index(drop=True),
        y_test=np.asarray(y_test, dtype=int),
        test_size=test_size,
        seed=seed,
    )


def load_csv(path: Path | str, target: str | None = None,
             name: str | None = None, sep: str | None = None) -> Dataset:
    """Base do proprio usuario, em CSV (ou TSV, ou qualquer separador).

    `target` e o nome da coluna de rotulo; se omitido, usa a ULTIMA coluna,
    que e a convencao mais comum em arquivos de classificacao. O rotulo pode
    ser texto: e codificado para inteiros como em qualquer outra base, entao
    'sim'/'nao' ou 'good'/'bad' funcionam sem preparo previo.

    Colunas categoricas nao precisam ser codificadas a mao: o pipeline de
    pre-processamento (modeling.build_preprocessor) imputa e codifica dentro
    de cada fold da validacao cruzada, que e o unico lugar onde isso pode ser
    feito sem vazar informacao entre treino e validacao.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"arquivo nao encontrado: {path}")

    if sep is None:
        # sep=None com engine='python' deixa o pandas inferir o separador,
        # o que cobre CSV com virgula, ponto-e-virgula e TSV sem uma flag.
        frame = pd.read_csv(path, sep=None, engine="python")
    else:
        frame = pd.read_csv(path, sep=sep)

    if frame.shape[1] < 2:
        raise ValueError(
            f"{path} tem {frame.shape[1]} coluna(s): e preciso ao menos uma "
            f"variavel e uma coluna de rotulo. Confira o separador com --sep."
        )

    if target is None:
        target = str(frame.columns[-1])
    elif target not in frame.columns:
        raise KeyError(
            f"coluna de rotulo '{target}' nao existe em {path}. "
            f"Colunas disponiveis: {', '.join(map(str, frame.columns))}"
        )

    y = frame[target]
    X = frame.drop(columns=[target])

    faltando = int(y.isna().sum())
    if faltando:
        # Linha sem rotulo nao ensina nada e quebraria a estratificacao.
        mantem = ~y.isna()
        X, y = X[mantem], y[mantem]

    if y.nunique() < 2:
        raise ValueError(
            f"a coluna de rotulo '{target}' tem uma unica classe: nao ha "
            f"nada a classificar."
        )

    return _finalize(name or path.stem, X, y, source=f"csv:{path.name}")


def load_dataset(
    name: str,
    *,
    openml_id: int | None = None,
    csv: Path | str | None = None,
    target: str | None = None,
    sep: str | None = None,
    max_samples: int | None = None,
    seed: int = 0,
    config_path: Path | str | None = None,
) -> Dataset:
    """Ponto unico de entrada de dados, usado pela CLI e pelos testes.

    Precedencia: --csv explicito > catalogo/OpenML/sklearn. `max_samples`
    passado a mao vence o declarado no catalogo, para que uma execucao rapida
    de teste nao exija editar o YAML.
    """
    from .catalog import resolve

    if csv is not None:
        dataset = load_csv(csv, target=target, name=name if name else None, sep=sep)
    else:
        entry = resolve(name, openml_id=openml_id, config_path=config_path)
        if entry.source == "sklearn":
            dataset = load_sklearn(entry.name)
        else:
            dataset = load_openml(entry.name, data_id=entry.openml_id)
        if max_samples is None:
            max_samples = entry.max_samples

    if max_samples:
        dataset = subsample(dataset, max_samples, seed)
    return dataset
