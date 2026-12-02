"""ADALINE no câncer de mama (Wisconsin): positivo (1) = maligno, negativo (0) = benigno.

1. Treina os modelos das etapas 1, 2 e 3 e salva em um .npz compactado.
2. Carrega os modelos e roda os testes, exibindo matriz de confusão e métricas.
"""

from pathlib import Path

from testes import testar_modelos, testar_modulo_metricas
from treinamento import treinar_e_salvar

PASTA = Path(__file__).resolve().parent
CAMINHO_CSV = PASTA / "dados" / "cancer_mama.csv"
CAMINHO_MODELOS = PASTA / "modelos_adaline.npz"


def main():
    print("#" * 68)
    print("# TREINAMENTO")
    print("#" * 68)
    treinar_e_salvar(CAMINHO_CSV, CAMINHO_MODELOS)
    print()

    print("#" * 68)
    print("# TESTES")
    print("#" * 68)
    # testar_modulo_metricas()
    testar_modelos(CAMINHO_CSV, CAMINHO_MODELOS)


if __name__ == "__main__":
    main()
