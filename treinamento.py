"""Treinamento dos modelos ADALINE das etapas 1, 2 e 3.

Etapa | Treina em               | Mede em
  1   | 100% dos dados          | 100% (os mesmos)
  2   | 70% (pesos reiniciados) | 70% (treino)
  3   | não treina de novo      | 30% inéditos  -> reutiliza o modelo da etapa 2

Os parâmetros aprendidos (pesos, viés, média/desvio da padronização) e os
índices da divisão 70/30 são salvos em um único arquivo .npz compactado.
"""

import numpy as np

from adaline import Adaline
from dados import calcular_padronizacao, carregar_base, dividir_holdout, padronizar

ETA = 0.01
EPOCAS = 500


def _treinar(X, y):
    """Padroniza com a média/desvio de X e treina um ADALINE novo (pesos zerados)."""
    media, desvio = calcular_padronizacao(X)
    modelo = Adaline(eta=ETA, epocas=EPOCAS).treinar(padronizar(X, media, desvio), y)
    return modelo, media, desvio


def treinar_etapa1(X, y):
    """Etapa 1: treina com 100% dos dados."""
    modelo, media, desvio = _treinar(X, y)
    print(f"[Etapa 1] treinado com {len(y)} amostras (100%) | "
          f"erro final E = {modelo.historico_erro[-1]:.4f}")
    return {"w": modelo.w, "b": modelo.b, "media": media, "desvio": desvio}


def treinar_etapa2(X, y, idx_treino):
    """Etapa 2: novo modelo (sem os pesos da etapa 1), treinado com os 70%."""
    modelo, media, desvio = _treinar(X[idx_treino], y[idx_treino])
    print(f"[Etapa 2] treinado com {len(idx_treino)} amostras (70%) | "
          f"erro final E = {modelo.historico_erro[-1]:.4f}")
    return {"w": modelo.w, "b": modelo.b, "media": media, "desvio": desvio}


def treinar_etapa3(modelo_etapa2):
    """Etapa 3: não há novo treino; o modelo usado é o da etapa 2."""
    print("[Etapa 3] sem novo treino: reutiliza o modelo da etapa 2")
    return modelo_etapa2


def treinar_e_salvar(caminho_csv, caminho_modelos):
    """Treina os modelos das 3 etapas e salva tudo em um .npz compactado."""
    X, y, _ = carregar_base(caminho_csv)
    idx_treino, idx_teste = dividir_holdout(len(y))

    m1 = treinar_etapa1(X, y)
    m2 = treinar_etapa2(X, y, idx_treino)
    m3 = treinar_etapa3(m2)

    np.savez_compressed(
        caminho_modelos,
        eta=ETA, epocas=EPOCAS,
        idx_treino=idx_treino, idx_teste=idx_teste,
        **{f"etapa1_{k}": v for k, v in m1.items()},
        **{f"etapa2_{k}": v for k, v in m2.items()},
        **{f"etapa3_{k}": v for k, v in m3.items()},
    )
    print(f"Modelos salvos em: {caminho_modelos}")
