"""Leitura da base, divisão holdout e padronização (z-score)."""

import numpy as np

SEMENTE = 42


def carregar_base(caminho):
    """Lê o CSV (cabeçalho na 1ª linha, classe na última coluna).

    Retorna X (n x d), y (n,) em {0, 1} e os nomes dos atributos.
    """
    with open(caminho, encoding="utf-8") as f:
        cabecalho = f.readline().strip().split(",")
    dados = np.loadtxt(caminho, delimiter=",", skiprows=1)
    X = dados[:, :-1]
    y = dados[:, -1].astype(int)
    return X, y, cabecalho[:-1]


def dividir_holdout(n, proporcao_treino=0.7, semente=SEMENTE):
    """Embaralha os índices 0..n-1 e devolve (idx_treino, idx_teste)."""
    rng = np.random.default_rng(semente)
    indices = rng.permutation(n)
    n_treino = int(n * proporcao_treino)
    return indices[:n_treino], indices[n_treino:]


def calcular_padronizacao(X):
    """Média e desvio por coluna (usar SOMENTE os dados de treino)."""
    media = X.mean(axis=0)
    desvio = X.std(axis=0)
    desvio[desvio == 0] = 1.0  # evita divisão por zero em coluna constante
    return media, desvio


def padronizar(X, media, desvio):
    return (X - media) / desvio
