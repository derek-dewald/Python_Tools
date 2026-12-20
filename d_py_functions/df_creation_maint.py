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
    index_name='VARIABLE'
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


def highlight_observations_in_df(
    df,
    red_values=['False', 'Review'],
    blue_values=['True']
):
    '''
    Definition:
        Function to Highlight Columns in a Dataframe which meet a certain Text Based Condition. Designed as part of ML Lifecycle, Data Remedation, Highlighting Anomolies
    Parameters:
        df(dataframe)
        red_values(list): LIst of text based values which will flag a Red Background (Red ideally being Fail). 
        blue_values(list): LIst of text based values which will flag a Blue Background (Blue Ideally being Pass)
    Returns:
        df
    Date Created:
        17-Dec-26
    Date Last Modified:
        17-Dec-26
    Process:
        TBD
    Categorization:
        TBD
    Usage:
        TBD
    Notes:
        None
    Required Functions:
        None
    
    '''

    red_values = [str(v).strip().lower() for v in red_values]
    blue_values = [str(v).strip().lower() for v in blue_values]

    def highlight(value):

        value = str(value).strip().lower()

        if any(v in value for v in red_values):
            return 'background-color: #FFC7CE; color: #9C0006'

        elif any(v in value for v in blue_values):
            return 'background-color: #BDD7EE; color: #003366'

        return ''

    return df.style.map(highlight)