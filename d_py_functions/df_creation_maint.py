'''
module_word: df_creation_maint
module_definition: Repo for functions which Create, Materially Alter, Modify or Restructure DF.

'''

import numpy as np
import pandas as pd

def dataframe_to_dict(df):
    """
    Convert a DataFrame into a dictionary while preserving
    column names, index values, and row order.
    """
    return {
        "columns": df.columns.tolist(),
        "index": df.index.tolist(),
        "data": df.astype(object).where(pd.notna(df), None).values.tolist()
    }

def dict_to_dataframe(
    dict_,
    dict_is_structured=False,
    index_name='VARAIBLE'
        ):
    """
    Reconstruct a DataFrame from a dictionary.
    """
    if dict_is_structured:
        return pd.DataFrame(
            data=dict_["data"],
            columns=dict_["columns"],
            index=dict_["index"]
        )
    else:
        return pd.DataFrame(dict_.values(),index=dict_.keys()).reset_index().rename(columns={'index':index_name})
