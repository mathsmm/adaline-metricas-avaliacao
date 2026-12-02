"""Matriz de confusão e métricas de classificação.

Convenção: 1 = positivo (maligno), 0 = negativo (benigno).

Modelo da matriz de confusão:
               previsto
               pos  neg
    real  pos  VP   FN
          neg  FP   VN
"""

import numpy as np


def matriz_confusao(y_real, y_previsto):
    """Retorna (VP, VN, FP, FN) a partir dos vetores de classes 0/1."""
    y_real = np.asarray(y_real).astype(int).ravel()
    y_previsto = np.asarray(y_previsto).astype(int).ravel()
    if y_real.shape != y_previsto.shape:
        raise ValueError("y_real e y_previsto precisam ter o mesmo tamanho")

    vp = int(np.sum((y_real == 1) & (y_previsto == 1)))
    vn = int(np.sum((y_real == 0) & (y_previsto == 0)))
    fp = int(np.sum((y_real == 0) & (y_previsto == 1)))
    fn = int(np.sum((y_real == 1) & (y_previsto == 0)))
    return vp, vn, fp, fn


# Métricas
def _dividir(numerador, denominador):
    """Tratar denominador zero"""
    return numerador / denominador if denominador != 0 else 0.0


def acuracia(vp, vn, fp, fn):
    """Quanto acertou no total: (VP + VN) / (VP + VN + FP + FN)."""
    return _dividir(vp + vn, vp + vn + fp + fn)


def precisao(vp, vn, fp, fn):
    """Dos que eu disse positivo, quantos realmente eram: VP / (VP + FP)."""
    return _dividir(vp, vp + fp)


def revocacao(vp, vn, fp, fn):
    """Revocação/Sensibilidade. Dos positivos reais, quantos achei: VP / (VP + FN)."""
    return _dividir(vp, vp + fn)


def especificidade(vp, vn, fp, fn):
    """Dos negativos reais, quantos acertei: VN / (VN + FP)."""
    return _dividir(vn, vn + fp)


def f1_score(vp, vn, fp, fn):
    """Média harmônica de P e R: 2VP / (2VP + FP + FN)."""
    return _dividir(2 * vp, 2 * vp + fp + fn)


# Exibição no console
def formatar_matriz_confusao(vp, vn, fp, fn, recuo="  "):
    """Monta a matriz de confusão como uma tabela com bordas.

    Diagonal (VP, VN) = acertos; fora dela (FN, FP) = confusões.
    """
    A, B, C, D = 8, 14, 14, 14         # larguras: "REAL", rótulo da linha, 2 colunas
    L = A + 1 + B                      # largura do canto superior esquerdo
    h = "─"

    def celula(texto, largura):
        return str(texto).center(largura)

    linhas = [
        "┌" + h * L + "┬" + h * (C + 1 + D) + "┐",
        "│" + " " * L + "│" + celula("PREVISTO", C + 1 + D) + "│",
        "│" + " " * L + "├" + h * C + "┬" + h * D + "┤",
        "│" + " " * L + "│" + celula("positivo (1)", C) + "│" + celula("negativo (0)", D) + "│",
        "├" + h * A + "┬" + h * B + "┼" + h * C + "┼" + h * D + "┤",
        "│" + " " * A + "│" + celula("positivo (1)", B) + "│" + celula(f"VP = {vp}", C)
        + "│" + celula(f"FN = {fn}", D) + "│",
        "│" + celula("REAL", A) + "├" + h * B + "┼" + h * C + "┼" + h * D + "┤",
        "│" + " " * A + "│" + celula("negativo (0)", B) + "│" + celula(f"FP = {fp}", C)
        + "│" + celula(f"VN = {vn}", D) + "│",
        "└" + h * A + "┴" + h * B + "┴" + h * C + "┴" + h * D + "┘",
    ]
    return "\n".join(recuo + linha for linha in linhas)


def exibir_avaliacao(y_real, y_previsto, titulo="Avaliação"):
    """Calcula e exibe a matriz de confusão e as métricas. Retorna um dict."""
    vp, vn, fp, fn = matriz_confusao(y_real, y_previsto)
    total = vp + vn + fp + fn

    resultados = {
        "VP": vp, "VN": vn, "FP": fp, "FN": fn,
        "acuracia": acuracia(vp, vn, fp, fn),
        "precisao": precisao(vp, vn, fp, fn),
        "revocacao": revocacao(vp, vn, fp, fn),
        "especificidade": especificidade(vp, vn, fp, fn),
        "f1": f1_score(vp, vn, fp, fn),
    }

    linha = "=" * 68
    print(linha)
    print(titulo)
    print(linha)
    print(f"Amostras: {total}  |  positivos reais (1): {vp + fn}  |  negativos reais (0): {vn + fp}")
    print()
    print("Matriz de confusão")
    print(formatar_matriz_confusao(vp, vn, fp, fn))
    print()
    print(f"  {'Métrica':<30}{'Conta':<28}{'Valor':>8}")
    print(f"  {'-' * 66}")
    print(f"  {'Acurácia':<30}{f'({vp} + {vn}) / {total}':<28}{resultados['acuracia']:>8.3f}")
    print(f"  {'Precisão (P)':<30}{f'{vp} / ({vp} + {fp})':<28}{resultados['precisao']:>8.3f}")
    print(f"  {'Revocação / Sensibilidade (R)':<30}{f'{vp} / ({vp} + {fn})':<28}{resultados['revocacao']:>8.3f}")
    print(f"  {'Especificidade':<30}{f'{vn} / ({vn} + {fp})':<28}{resultados['especificidade']:>8.3f}")
    print(f"  {'F1-Score':<30}{f'2·{vp} / (2·{vp} + {fp} + {fn})':<28}{resultados['f1']:>8.3f}")
    print()
    return resultados
