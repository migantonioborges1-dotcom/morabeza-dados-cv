"""Lab 10 · Relatório mensal da Morabeza num só comando.

    python -m morabeza.relatorio data/julho_2025/vendas_julho_2025.csv

Junta tudo o que fizeste no módulo: ler e limpar (Lab 5), verificar os dados
(Lab 7), indicadores (Lab 4) e o modelo de abandono (Lab 9). As peças estão
prontas em kit.py; aqui escreves as funções que as ligam.

Testa com:   pytest tests/test_relatorio_lab10.py -v
"""
import sys

import pandas as pd

from morabeza import kit

COLUNAS = ["venda_id", "data", "cliente_id", "produto_id", "ilha", "quantidade", "preco_unitario"]
DATA_CORTE = "2025-08-01"  # o "presente": prevemos o abandono a 1 de agosto


class DadosInvalidos(Exception):
    """(VEM PRONTA) Erro nosso: os dados não servem para fazer o relatório."""


# ---------------------------------------------------------------- 1. verificar
def verificar(vendas):
    """Levanta DadosInvalidos, com uma mensagem clara, se:
      - não houver vendas (len(vendas) == 0);
      - faltar alguma das COLUNAS.
    Se estiver tudo bem, não faz nada (não precisa de return).
    """
    if len(vendas) == 0:
        raise DadosInvalidos("O ficheiro não contém vendas válidas.")

    em_falta = [col for col in COLUNAS if col not in vendas.columns]
    if em_falta:
        raise DadosInvalidos(f"Faltam colunas obrigatórias: {', '.join(em_falta)}")


# ---------------------------------------------------------------- 2. indicadores
def indicadores(vendas, clientes):
    """Devolve um dicionário com 4 chaves:
      "n_vendas":  número de vendas (linhas)
      "faturacao": soma de quantidade × preco_unitario, como int
      "por_ilha":  {ilha: faturação}, da maior para a menor
      "pct_tipo":  {tipo de cliente: % da faturação com 1 casa decimal}, da maior para a menor
    Dica: o tipo do cliente vem de clientes[["cliente_id", "tipo"]] com merge.
    """
    df = vendas.assign(total=vendas["quantidade"] * vendas["preco_unitario"])
    faturacao_total = int(df["total"].sum())

    # Agrupar por ilha, ordenar decrescente e converter valores para int
    serie_ilha = df.groupby("ilha")["total"].sum().sort_values(ascending=False)
    por_ilha = {ilha: int(valor) for ilha, valor in serie_ilha.items()}

    # Juntar o tipo de cliente, calcular percentagem e ordenar decrescente
    df_clientes = df.merge(clientes[["cliente_id", "tipo"]], on="cliente_id", how="left")
    serie_tipo = (
        df_clientes.groupby("tipo")["total"]
        .sum()
        .div(faturacao_total)
        .mul(100)
        .round(1)
        .sort_values(ascending=False)
    )
    pct_tipo = {tipo: float(pct) for tipo, pct in serie_tipo.items()}

    return {
        "n_vendas": len(df),
        "faturacao": faturacao_total,
        "por_ilha": por_ilha,
        "pct_tipo": pct_tipo,
    }


# ---------------------------------------------------------------- 3. top_risco
def top_risco(risco, n=10):
    """Os n clientes com MAIOR prob_abandono, do maior para o menor,
    com o índice renumerado de 0 a n-1. Não altera `risco`.
    """
    return (
        risco.sort_values("prob_abandono", ascending=False)
        .head(n)
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------- (VEM PRONTO)
def escrever_relatorio(ind, top, caminho):
    """(VEM PRONTA) Escreve o relatório em Markdown e devolve o caminho."""
    def cve(v):
        return f"{v:,}".replace(",", " ") + " CVE"

    linhas = ["# Morabeza · Relatório de julho de 2025", "",
              f"- Vendas: **{ind['n_vendas']}**", f"- Faturação: **{cve(ind['faturacao'])}**", "",
              "## Faturação por ilha", "", "| Ilha | Faturação |", "|---|---:|"]
    linhas += [f"| {i} | {cve(v)} |" for i, v in ind["por_ilha"].items()]
    linhas += ["", "## Peso de cada tipo de cliente", "", "| Tipo | % |", "|---|---:|"]
    linhas += [f"| {t} | {p} % |" for t, p in ind["pct_tipo"].items()]
    linhas += ["", "## 10 clientes com maior risco de abandono", "",
               "| Cliente | Nome | Tipo | Ilha | Dias sem comprar | Probabilidade |",
               "|---|---|---|---|---:|---:|"]
    linhas += [f"| {r.cliente_id} | {r.nome} | {r.tipo} | {r.ilha} | {r.dias_sem_comprar} | "
               f"{r.prob_abandono:.2f} |" for r in top.itertuples()]
    with open(caminho, "w", encoding="utf-8") as f:
        f.write("\n".join(linhas) + "\n")
    return caminho


def gerar(caminho_vendas, caminho_saida="relatorio_julho_2025.md"):
    """(VEM PRONTA) O pipeline completo, usando as tuas funções."""
    vendas = kit.limpar_vendas(kit.ler_vendas_brutas(caminho_vendas))
    verificar(vendas)
    clientes = kit.ler_clientes()
    ind = indicadores(vendas, clientes)
    historico = kit.limpar_vendas(kit.ler_vendas_brutas(f"{kit.PASTA_HISTORICO}/vendas_s1_2025.csv"))
    modelo = kit.treinar_modelo_abandono()  # treinado no PASSADO (1.º semestre)
    risco = kit.prever_risco(modelo, pd.concat([historico, vendas]), clientes, DATA_CORTE)
    top = top_risco(risco)
    escrever_relatorio(ind, top, caminho_saida)
    return ind, top


# ---------------------------------------------------------------- 4. main
def main(argv=None):
    """Corre o relatório e FALHA COM CLAREZA. Devolve o código de saída:
      0  correu bem (imprime "Relatório escrito em ...")
      1  DadosInvalidos       -> imprime "ERRO: " + a mensagem do erro
      2  FileNotFoundError    -> imprime "ERRO: ficheiro não encontrado: " + caminho
    Dica: try: ... except DadosInvalidos as erro: ... except FileNotFoundError: ...
    """
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print("Uso: python -m morabeza.relatorio <ficheiro_de_vendas.csv> [saida.md]")
        return 2
    caminho = argv[0]
    saida = argv[1] if len(argv) > 1 else "relatorio_julho_2025.md"
    try:
        gerar(caminho, saida)
    except DadosInvalidos as erro:
        print(f"ERRO: {erro}")
        return 1
    except FileNotFoundError:
        print(f"ERRO: ficheiro não encontrado: {caminho}")
        return 2

    print(f"Relatório escrito em {saida}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
