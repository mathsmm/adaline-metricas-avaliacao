"""Testes: carrega os modelos salvos, roda sobre os dados e exibe as métricas."""

import numpy as np

from adaline import Adaline
from dados import carregar_base, padronizar
from metricas import exibir_avaliacao


def carregar_modelo(arquivo, etapa):
    """Reconstrói o ADALINE da etapa a partir do .npz. Retorna (modelo, media, desvio)."""
    modelo = Adaline(eta=float(arquivo["eta"]), epocas=int(arquivo["epocas"]))
    modelo.w = arquivo[f"etapa{etapa}_w"]
    modelo.b = float(arquivo[f"etapa{etapa}_b"])
    return modelo, arquivo[f"etapa{etapa}_media"], arquivo[f"etapa{etapa}_desvio"]


def _testar(arquivo, etapa, X, y, titulo):
    modelo, media, desvio = carregar_modelo(arquivo, etapa)
    y_previsto = modelo.prever(padronizar(X, media, desvio))
    return exibir_avaliacao(y, y_previsto, titulo)


def testar_etapa1(arquivo, X, y):
    return _testar(arquivo, 1, X, y,
                   "ETAPA 1 | treino: 100% | teste: 100% (os mesmos dados)")


def testar_etapa2(arquivo, X, y):
    idx = arquivo["idx_treino"]
    return _testar(arquivo, 2, X[idx], y[idx],
                   f"ETAPA 2 | treino: 70% | teste: os mesmos 70% ({len(idx)} amostras)")


def testar_etapa3(arquivo, X, y):
    idx = arquivo["idx_teste"]
    return _testar(arquivo, 3, X[idx], y[idx],
                   f"ETAPA 3 | modelo da etapa 2 | teste: 30% inéditos ({len(idx)} amostras)")


def testar_modulo_metricas():
    """Verificação com o Exemplo 1 da aula (10 pacientes).

    Esperado: VP = 3, VN = 5, FP = 1, FN = 1 e F1 = 0,750.
    """
    real = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
    previsto = [1, 1, 1, 0, 1, 0, 0, 0, 0, 0]
    r = exibir_avaliacao(real, previsto, "TESTE DO MÓDULO | Exemplo 1 da aula (10 pacientes)")
    assert (r["VP"], r["VN"], r["FP"], r["FN"]) == (3, 5, 1, 1)
    assert abs(r["f1"] - 0.75) < 1e-12


def testar_modelos(caminho_csv, caminho_modelos):
    """Roda os testes das 3 etapas usando os modelos salvos."""
    X, y, _ = carregar_base(caminho_csv)
    with np.load(caminho_modelos) as arquivo:
        return {
            "etapa1": testar_etapa1(arquivo, X, y),
            "etapa2": testar_etapa2(arquivo, X, y),
            "etapa3": testar_etapa3(arquivo, X, y),
        }
