'''
module_word: data_preperation
module_definition: Repo for functions required execute Data Preperation in ML Pipeline. Also useful for Data Validation.

'''

from scipy.stats import gmean, hmean, trim_mean
from objects_manual import object_dict
import pandas as pd
import numpy as np

from object_rendering import visualize_dataframe_in_notebook
from IPython.display import Markdown,display




def review_dataset_lvl0(
        df,
        print_=True
        ):
    '''
    Definition:
        Function used to provide a level 0 assessment of the data to understand a mimimum state of the dataset. 
        Used as Step 1 in Exploratory Data Analysis.
    Parameters:
        df(dataframe): Dataset.
    Returns:
        rendered_object
    Date Created:
        09-Oct-26
    Date Last Modified:
        03-Nov-26
    Process:
        TBD
    Categorization:
        TBD
    Usage:
        test = review_dataset_lvl0(df)
    Notes:
        None
    Required Functions:
        visualize_dataframe_in_notebook
        display
        Markdown
    
    '''

    if print_:
        display(Markdown('## Data Preparation'))

        step_ = object_dict['manual_definitions_for_functions']['data_preparation']
    
        display(Markdown(step_))

        text = '''
        This Process Includes Review of the following items:
        1) Imputation Requirements
        2) Columns with Multiple Data Types in a Column
        3) Columns with a Single Value in a Column
        4) Columns with Zero Valued Records in a Column

        '''

        display(Markdown(text))
    
    records = []
    
    for column in df.columns:
    
        s = df[column]
        numeric = pd.api.types.is_numeric_dtype(s)
    
        is_empty_record = s[(s.isna())|((s==""))]
    
        record = {
            'VARIABLE': column,
            'DTYPE': str(s.dtype),
            'COUNT': s.count(),
            'UNIQUE': s.nunique(dropna=True),
            'NULL_COUNT':s.isna().sum(),           
            'ZERO_COUNT':(s==0).sum(),
            'BLANK_COUNT':(s=='').sum(),
            'NULL_BLANK_COUNT': len(is_empty_record),
            'NULL_BLANK_PCT': (len(is_empty_record) / len(s))*100 if s.count() > 0 else np.nan,
        }
        text_columns = list(record.keys())

        if s.dtype == 'object':
            types = s.dropna().map(type).nunique()
            if types > 1:
                record['MULTIPLE_DATA_TYPES'] = 1
        else:
            record['MULTIPLE_DATA_TYPES'] = 0
    
        records.append(record)
        
    result = pd.DataFrame(records)

    is_null_blank = result[result['NULL_BLANK_COUNT']>0]    
    multiple_dt = result[result['MULTIPLE_DATA_TYPES']==1]
    one_val = result[result['UNIQUE']==1]    
    zero_df = result[result['ZERO_COUNT']>0]
    
    if len(is_null_blank)>0:
        display(Markdown('## Columns with Missing Data'))
        visualize_dataframe_in_notebook(is_null_blank)

    if len(multiple_dt)>0:
        display(Markdown('## Columns with Multiple Data Types'))
        visualize_dataframe_in_notebook(multiple_dt)

    if len(one_val)>0:
        display(Markdown('## Columns with a Single Value'))
        visualize_dataframe_in_notebook(one_val)
    
    if len(zero_df)>0:
        display(Markdown('## Columns with Zero Valued Records'))
        visualize_dataframe_in_notebook(zero_df)

    excluded_index = (
        is_null_blank.index
        .union(multiple_dt.index)
        .union(one_val.index)
        .union(zero_df.index)
    )

    final_df = result[~result.index.isin(excluded_index)].copy()

    
    display(Markdown('## All Remaining Records Not Flagged Order based on Number of Unqiue Observations'))
    visualize_dataframe_in_notebook(final_df.sort_values('UNIQUE'))
    

    return result

def dc_imputer(
    df,
    column,
    impute_type='mean',
    constant=0,
    include_explanation=False
):
    
    '''
    Definition:
        Function which enables the quick imputation of a Column
    Parameters:
        df(df): Dataframe
        column(str): Name of Column to Impute
        impute_type(str): Type of Imputation based on Dictionary.
        constant(int): Number to use as Constant Impute
        include_explanation (Binary): Whether a Explanation is included. 
    Returns:
        None
    Date Created:
        27-Nov-26
    Date Last Modified:
        27-Nov-26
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

    strategies = {
        'mean': 'mean',
        'median': 'median',
        'mode': 'most_frequent',
        'constant': 'constant',
        'geometric_mean': gmean,
        'harmonic_mean': hmean,
        'trimmed_mean': lambda x: trim_mean(x, 0.10),
        'minimum': np.min,
        'maximum': np.max,
        'quantile_25': lambda x: np.quantile(x, 0.25),
        'quantile_75': lambda x: np.quantile(x, 0.75)
    }

    if impute_type=='constant':
        impute = SimpleImputer(strategy='constant',fill_value=constant)
    else:
        impute = SimpleImputer(strategy=strategies[impute_type])

    if include_explanation:
        print('')

    df[column] = impute.fit_transform(df[[column]]).ravel()