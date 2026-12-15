"""Laboratório 8 (Sessão 12): segmentação dos clientes da Morabeza.

Calcula indicadores RFM por cliente (recência, frequência, valor), agrupa os clientes
com K-means e resume cada grupo para que a direção o consiga interpretar.
"""
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERICAS = ["recencia", "frequencia", "valor", "ticket_medio"]
CATEGORICAS = ["tipo"]
SEMENTE = 42


def calcular_rfm(vendas: pd.DataFrame, clientes: pd.DataFrame, data_ref: str = "2026-01-01") -> pd.DataFrame:
    """Uma linha por cliente com compras: recencia (dias desde a última compra até data_ref),
    frequencia (número de compras), valor (faturação total), ticket_medio e tipo."""
    # TODO 1: cria a coluna total = quantidade * preco_unitario (usa vendas.assign).
    vendas_com_total = vendas.assign(total=vendas["quantidade"] * vendas["preco_unitario"])

    # TODO 2: agrupa por cliente_id e calcula com agg: ultima (data máxima),
    #         frequencia (contagem de venda_id) e valor (soma do total).
    rfm = vendas_com_total.groupby("cliente_id").agg(
        ultima=("data", "max"),
        frequencia=("venda_id", "count"),
        valor=("total", "sum"),
    )

    # TODO 3: recencia = (pd.Timestamp(data_ref) - ultima) em dias (.dt.days);
    #         ticket_medio = valor / frequencia, arredondado a 1 casa.
    rfm["recencia"] = (pd.Timestamp(data_ref) - rfm["ultima"]).dt.days
    rfm["ticket_medio"] = (rfm["valor"] / rfm["frequencia"]).round(1)

    # TODO 4: junta o tipo de cada cliente (join com clientes.set_index("cliente_id")[["tipo"]])
    #         e devolve só as colunas NUMERICAS + CATEGORICAS.
    rfm = rfm.join(clientes.set_index("cliente_id")[["tipo"]])
    return rfm[NUMERICAS + CATEGORICAS]


def criar_preprocessador() -> ColumnTransformer:
    """Normaliza as colunas numéricas e codifica o tipo de cliente em colunas 0/1."""
    # TODO 5: ColumnTransformer com dois passos:
    #         ("numericas", StandardScaler(), NUMERICAS) e
    #         ("categoricas", OneHotEncoder(handle_unknown="ignore"), CATEGORICAS)
    return ColumnTransformer(
        transformers=[
            ("numericas", StandardScaler(), NUMERICAS),
            ("categoricas", OneHotEncoder(handle_unknown="ignore"), CATEGORICAS),
        ]
    )


def avaliar_k(rfm: pd.DataFrame, ks=range(2, 9)) -> pd.DataFrame:
    """Para cada k, a inércia (método do cotovelo) e o coeficiente de silhueta."""
    # TODO 6: transforma o rfm com o pré-processador (fit_transform) e, para cada k,
    #         treina KMeans(n_clusters=k, n_init=10, random_state=SEMENTE).
    #         Guarda {"k": k, "inercia": km.inertia_, "silhueta": silhouette_score(X, km.labels_)}
    #         numa lista e devolve pd.DataFrame(lista).
    X = criar_preprocessador().fit_transform(rfm)
    lista = []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=SEMENTE).fit(X)
        lista.append(
            {
                "k": k,
                "inercia": km.inertia_,
                "silhueta": silhouette_score(X, km.labels_),
            }
        )
    return pd.DataFrame(lista)


def segmentar(rfm: pd.DataFrame, k: int) -> pd.Series:
    """Rótulo de segmento (0 a k-1) para cada cliente, com um Pipeline pré-processamento + K-means."""
    # TODO 7: Pipeline com ("prep", criar_preprocessador()) e
    #         ("kmeans", KMeans(n_clusters=k, n_init=10, random_state=SEMENTE)).
    #         Devolve pd.Series(modelo.fit_predict(rfm), index=rfm.index, name="segmento").
    modelo = Pipeline(
        steps=[
            ("prep", criar_preprocessador()),
            ("kmeans", KMeans(n_clusters=k, n_init=10, random_state=SEMENTE)),
        ]
    )
    return pd.Series(modelo.fit_predict(rfm), index=rfm.index, name="segmento")


def perfil_segmentos(rfm: pd.DataFrame, segmentos: pd.Series) -> pd.DataFrame:
    """Média das variáveis numéricas, número de clientes e % de HORECA em cada segmento."""
    # TODO 8: junta ao rfm as colunas segmento e horeca (tipo == "HORECA") com assign,
    #         agrupa por segmento e calcula: clientes (size), médias de recencia, frequencia,
    #         valor e ticket_medio, e pct_horeca (média de horeca × 100). Arredonda a 1 casa.
    df = rfm.assign(
        segmento=segmentos,
        horeca=(rfm["tipo"] == "HORECA") * 100,
    )
    return (
        df.groupby("segmento")
        .agg(
            clientes=("recencia", "size"),
            recencia=("recencia", "mean"),
            frequencia=("frequencia", "mean"),
            valor=("valor", "mean"),
            ticket_medio=("ticket_medio", "mean"),
            pct_horeca=("horeca", "mean"),
        )
        .round(1)
    )


# ---------------------------------------------------------------- Extensão (opcional)

def pca_2d(rfm: pd.DataFrame) -> tuple[pd.DataFrame, list[float]]:
    """Coordenadas dos clientes nas 2 primeiras componentes principais e a variância explicada de cada uma."""
    # EXTENSÃO: transforma com o pré-processador, aplica PCA(n_components=2, random_state=SEMENTE)
    #           e devolve (DataFrame com colunas pc1 e pc2, lista com a variância explicada arredondada a 3 casas).
    raise NotImplementedError("Extensão por fazer")


def grafico_segmentos(coords: pd.DataFrame, segmentos: pd.Series, caminho: str) -> None:
    """Gráfico de dispersão dos clientes nas duas componentes, com uma cor por segmento, gravado em PNG."""
    # EXTENSÃO: com matplotlib, um scatter por segmento (pc1 no eixo x, pc2 no eixo y),
    #           legenda, títulos dos eixos, e fig.savefig(caminho). Usa matplotlib.use("Agg") para gravar sem abrir janela.
    raise NotImplementedError("Extensão por fazer")


# ---------------------------------------------------------------- Análise (Parte 3)
# Segmento 0 (311 clientes - Regulares): Clientes ativos com compras moderadas e boa frequência.
#   Ação comercial: Campanhas de fidelização e cross-selling para aumentar o ticket médio.
# Segmento 1 (92 clientes - Em Risco / Perdidos): Recência elevada (> 200 dias sem comprar) e baixa frequência.
#   Ação comercial: Campanha de reativação com cupão de desconto por tempo limitado.
# Segmento 2 (74 clientes - Grandes Contas / VIP HORECA): Elevado valor total, alta frequência e >75% HORECA.
#   Ação comercial: Gestão de conta dedicada, condições especiais de volume e entregas prioritárias.
