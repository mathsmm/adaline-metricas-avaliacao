"""Neurônio linear adaptativo (ADALINE) treinado pela regra LMS em lote.

Modelo conforme a aula AM-15 (Métricas de avaliação):
    escore     s = w·x + b
    previsão   ŷ = 1 se s >= 0, senão 0
    alvos      t = +1 (classe 1 / maligno) ou -1 (classe 0 / benigno)
    erro       e = t - s
    atualização (uma vez por época, em lote):
        w <- w + η · Σ(e·x) / n
        b <- b + η · Σ(e)   / n
Hiperparâmetros padrão: η = 0,01, 500 épocas, pesos iniciais zero.
"""

import numpy as np


class Adaline:
    def __init__(self, eta=0.01, epocas=500):
        self.eta = eta
        self.epocas = epocas
        self.w = None
        self.b = 0.0
        self.historico_erro = []

    def treinar(self, X, y):
        """Treina com X (n x d) e y em {0, 1}. Retorna o próprio modelo."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        n, d = X.shape

        # Inicia pesos e bias zerados
        self.w = np.zeros(d)
        self.b = 0.0

        self.historico_erro = []

        # Alvo: +1 se y = 1, senão -1
        t = np.where(y == 1, 1.0, -1.0)

        for _ in range(self.epocas):
            s = self.escore(X)                 # escore de todos os exemplos
            e = t - s                          # erro de cada exemplo
            gw = X.T @ e                       # Σ e·x
            gb = e.sum()                       # Σ e
            self.w = self.w + self.eta * gw / n
            self.b = self.b + self.eta * gb / n
            # E = Σ e² / (2n), medido antes da atualização
            self.historico_erro.append(float((e ** 2).sum() / (2 * n)))

        return self

    def escore(self, X):
        return np.asarray(X, dtype=float) @ self.w + self.b

    def prever(self, X):
        return np.where(self.escore(X) >= 0, 1, 0)
