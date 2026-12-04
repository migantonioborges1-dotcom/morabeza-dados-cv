"""Lab 5 · Extrair de quatro fontes.

As fontes estão em data/fontes_s1_2025/. Testa com:
    pytest tests/test_etl_lab5.py -v
"""

import json  # noqa: F401  (vais precisar)
import sqlite3  # noqa: F401

import pandas as pd  # noqa: F401


def ler_vendas_csv(caminho):
    """Lê o CSV de vendas com TUDO como texto (dtype=str), para não perder
    informação antes de limpar."""
    return pd.read_csv(caminho, dtype=str)


def ler_produtos_excel(caminho):
    """Lê a folha 'produtos' do Excel."""
    return pd.read_excel(caminho, sheet_name="produtos")


def ler_clientes_sqlite(caminho):
    """SELECT * FROM clientes. Dica: pd.read_sql_query(sql, conn)"""
    with sqlite3.connect(caminho) as conn:
        return pd.read_sql_query("SELECT * FROM clientes", conn)


def ler_promocoes_json(caminho):
    """O ficheiro imita a resposta de uma API: os registos estão em 'dados'.
    Se 'estado' não for 'ok', levanta ValueError."""
    with open(caminho, encoding="utf-8") as f:
        conteudo = json.load(f)

    if conteudo.get("estado") != "ok":
        raise ValueError(f"Estado inválido no JSON: {conteudo.get('estado')}")

    return pd.DataFrame(conteudo["dados"])
