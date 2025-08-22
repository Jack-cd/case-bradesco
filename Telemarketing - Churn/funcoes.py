# churn_utils.py
import pandas as pd
import numpy as np

__all__ = [
    "ensure_churn_flag",
    "add_meses_com_a_empresa",
    "add_servicos_adicionais",
    "churn_df_by",
]

# --- helpers ---

def ensure_churn_flag(df: pd.DataFrame) -> pd.DataFrame:
    """Garante churn_flag (0/1) a partir de 'Churn' (Yes/No), sem sobrescrever se já existir."""
    out = df.copy()
    if 'churn_flag' not in out.columns:
        if 'Churn' not in out.columns:
            raise ValueError("Faltou 'churn_flag' ou 'Churn' na base.")
        out['churn_flag'] = (
            out['Churn'].astype(str).str.strip().str.lower().map({'yes':1, 'no':0})
        )
    return out

def add_meses_com_a_empresa(
    df: pd.DataFrame,
    bins=(0,6,12,24,48,np.inf),
    labels=('0-6','7-12','13-24','25-48','49+')
) -> pd.DataFrame:
    """Cria a coluna categórica 'meses_com_a_empresa' a partir de tenure (em meses)."""
    out = df.copy()
    out['tenure'] = pd.to_numeric(out['tenure'], errors='coerce')
    out['meses_com_a_empresa'] = pd.cut(out['tenure'], bins=bins, labels=labels, include_lowest=True)
    return out

def add_servicos_adicionais(df: pd.DataFrame) -> pd.DataFrame:
    """Soma serviços de internet (Yes=1; No/No internet service=0) em 'servicos_adicionais'."""
    out = df.copy()
    addons = ['OnlineSecurity','OnlineBackup','DeviceProtection',
              'TechSupport','StreamingTV','StreamingMovies']
    cols = [c for c in addons if c in out.columns]
    if not cols:
        raise ValueError("Não encontrei colunas de add-ons na base.")
    map_ = {'Yes':1,'No':0,'No internet service':0,'No phone service':0, True:1, False:0}
    out['servicos_adicionais'] = out[cols].replace(map_).fillna(0).sum(axis=1).astype(int)
    return out

# --- tabela genérica (DataFrame liso) ---

def churn_df_by(
    df: pd.DataFrame,
    by: str,
    order_by: str = 'churn_%',   # 'churn_%' ou 'n_ativos'
    ascending: bool = False
) -> pd.DataFrame:
    """
    Retorna DataFrame com: [categoria], n_ativos, churn_%
    """
    d = ensure_churn_flag(df)
    tab = (
        d.groupby(by, dropna=False)['churn_flag']
         .agg(n_total='size', n_churners='sum')
         .reset_index()
    )
    tab['n_ativos'] = tab['n_total'] - tab['n_churners']
    tab['churn_%'] = (tab['n_churners'] / tab['n_total'] * 100).round(1)
    tab = tab[[by, 'n_ativos', 'churn_%']]

    if order_by not in tab.columns:
        order_by = by
    tab = tab.sort_values(order_by, ascending=ascending).reset_index(drop=True)
    return tab
