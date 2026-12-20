'''
module_word: data_remediation
module_definition: Repo for functions required execute Data Preperation in ML Pipeline. Also useful for Data Validation.

'''
from df_creation_maint import highlight_observations_in_df,dict_to_dataframe

import pandas as pd
import numpy as np

def determine_default_acceptance(warning=False, problem=False):

    if problem:
        return False
    elif warning:
        return True
    else:
        return 'Not Required'
        
def ml_dp_data_remediation(
    df,
    default_imputation_strategy='constant',
    default_imputation_constant=(0,'U')
):
    '''



    '''


    
    ml_dp_remediation_dict = {}
    
    for column in df['VARIABLE'].unique():
        # Generate DF
        temp_df = df[df['VARIABLE']==column]
        
        # Calculate Data Type
        d_type = str(temp_df['DTYPE'].item())

        if temp_df['MULTIPLE_DATA_TYPES'].item() > 0:
            d_type_transformation = 'Review - Multiple Data Types'
        elif d_type == 'object':
            d_type_transformation = 'Review - Object Data Type'
        else:
            d_type_transformation = 'Not Required'
        
        # Imputation
        imputation = True if temp_df['NULL_COUNT'].item() > 0 else 'Not Required'
        imputation_strategy = default_imputation_strategy if imputation == True else 'Not Required'

        constant_val = default_imputation_constant[0] if pd.api.types.is_numeric_dtype(d_type) else default_imputation_constant[1]
        imputation_constant = constant_val if temp_df['NULL_COUNT'].item() > 0 else 'Not Required'
        
        # Log Recommendation
        log = 'Review - Log Transformation Recommended' if temp_df['LOG_RECOMMENDED'].fillna(False).item() else False

        outlier = bool(temp_df['OUTLIER_PCT'].item() > 0)

        accept_outlier = determine_default_acceptance(
            warning=outlier,
            problem=temp_df['OUTLIER_SEVERITY'].item() in ['High','Very High']
        )
        
        accept_skewness = determine_default_acceptance(
            warning=temp_df['SKEW_DIST'].item() in ['Moderately Left Skewed','Moderately Right Skewed'],
            problem=temp_df['SKEW_DIST'].item() in ['Highly Left Skewed','Highly Right Skewed'])

        accept_kurtosis = determine_default_acceptance(
            warning=temp_df['KURT_DIST'].item() in ['Light Tailed','Heavy Tailed'],
            problem=temp_df['KURT_DIST'].item() in ['Very Heavy Tailed'])

        accept_rare = determine_default_acceptance(problem=temp_df['RARE_CATEGORY_COUNT'].item()>0)

        accept_concentration = determine_default_acceptance(
            problem=(temp_df['CONCENTRATION'].item()== 'Very High')&(temp_df['UNIQUE'].item()>=10)
        )

        accept_cardinality = determine_default_acceptance(
            warning=temp_df['CARDINALITY'].item() in ['Low', 'High'],
            problem=temp_df['CARDINALITY'].item() in ['Very Low', 'Very High'])

        accept_singular = determine_default_acceptance(problem=temp_df['UNIQUE'].item() == 1)

        accept_zero = determine_default_acceptance(problem=temp_df['ZERO_COUNT'].item()>0)

        ml_dp_remediation_dict[column] = {
            'Imputation':imputation,
            'Imputation Strategy':imputation_strategy,
            'Imputation Constant':imputation_constant,
            'Expected Data Type':d_type,
            'Data Type Transformation':d_type_transformation,
            'Log Transformation':log,
            'Accept Outlier':accept_outlier,
            'Outlier Adjustment Strategy':'',
            'Accept Cardinality':accept_cardinality,
            'Accept Zeros':accept_zero,
            'Accept Singular':accept_singular,
            "Accept Rares":accept_rare,
            'Accept Skewness':accept_skewness,
            'Accept Kurtosis':accept_kurtosis,
            'Accept Concentration':accept_concentration,
            'Add Zero Value Binary Flag for Model':False,
            'Drop Column':False
    }   
    temp_df = dict_to_dataframe(ml_dp_remediation_dict)
    temp_df = highlight_observations_in_df(temp_df)
    display(temp_df)
    
    return ml_dp_remediation_dict