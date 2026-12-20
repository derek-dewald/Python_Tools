'''
module_word: archive
module_definition: Repo for functions which have been created, but are no longer in use. Specifically, those which might at some point become relevant or of interest.

'''
import pandas as pd
import numpy as np

def extract_object_dot_py(
    object_dict,
    export_location):
    
    '''
    Definition:
        Generate an Excel file of all parameters which are manually stored and maintained. File which is generated is used a input component for generate_knowledgebase.
    
    Parameters:
        object_dict (dict): Dictionary Object from either objects_manual or objects_automated
        export_location(str): Location where .xlsx file will be saved. 

    Returns:
        df

    date_created:29-Jun-26
    date_last_modified: 3-Jul-26
    classification:TBD
    sub_classification:TBD
    usage:
        manual_object_df(object_dict_manual,'/Users/derekdewald/Documents/Python/Github_Repo/Streamlit/Data/object_manual_published.xlsx')
    update:
        Added Definition as new record, added column definition.
        To support Automated Object included dict Argument in Required definitions, removed default string
    
    '''

    df = pd.DataFrame(object_dict.values())
    df['key'] = object_dict.keys()
    
    final_df = pd.DataFrame()
    
    for item in df[df['publish']==1]['key']:
        temp = object_dict[item]
        temp_df = pd.DataFrame(temp['python_object'],columns=['Word'])
        temp_df['Categorization'] = temp['Categorization']
        temp_df['Process'] = temp['Process']
        temp_df['Definition'] = ""
        temp_df.loc[len(temp_df)] = {
            "Process": temp['Process'],
            "Categorization": "Definition",
            "Word": 'General Definition',
            "Definition": temp['Definition']}
        final_df = pd.concat([final_df,temp_df])    


    #########
    # Do I need to remove Order from Definitions
    #########
    
    final_df['Order'] = final_df.groupby(['Process']).cumcount()+1
    final_df['Categorization'] = np.where(final_df['Categorization']=='Process','Process Step',final_df['Categorization'])

    # is Manual Published, Need Order
    if export_location.find('object_manual_published')!=-1:
        final_df[['Process','Categorization','Word','Definition','Order']].to_excel(export_location,index=False)
    else:
        final_df[['Process','Categorization','Word','Definition']].to_excel(export_location,index=False)


def ETL(print_=False):
    '''
    Definition:
        Function which refreshes Organizational Processes and Files. 

    Parameters:
        print_(bool): To Be Determined Utilization.

    Returns:
        objects_automated.py 
        object_manual_published.xlsx
        object_auto_published.xlsx
        knowledge_base.xlsx
        defined_processes.xlsx
        consolidated_dataset.xlsx
        python_function_list.csv
        python_function_parameters.csv
    

    date_created:16-Jul-26
    date_last_modified: 16-Jul-26
    classification:ETL
    sub_classification: ETL
    usage:
        Example Function Call
    '''

    #Specifically Do Not Bulk Call Functions to Ensure Visability as to location and purpose.
    
    # Generate Github_Repo/d_py_functions/objects_automated.py
    try:
        generate_objects_automated_py()
    except:
        pass
    # Export Excel Files for Github_Repo/Streamlit/Data/object_auto_published.xlsx / object_manaul_published.xlsx
    # Function
    from daily_etl_folder_mgmt import extract_object_dot_py
    
    # Data Dictionaries from respective .py Files.
    from objects_automated import object_dict as object_dict_auto
    from objects_manual import object_dict as object_dict_man
    
    extract_object_dot_py(object_dict_man,'/Users/derekdewald/Documents/Python/Github_Repo/Streamlit/Data/object_manual_published.xlsx')
    extract_object_dot_py(object_dict_auto,'/Users/derekdewald/Documents/Python/Github_Repo/Streamlit/Data/object_auto_published.xlsx')
    
    # Import Data from Google and Local Files.
    notes_df = pd.read_csv('https://docs.google.com/spreadsheets/d/e/2PACX-1vSQF2lNc4WPeTRQ_VzWPkqSZp4RODFkbap8AqmolWp5bKoMaslP2oRVVG21x2POu_JcbF1tGRcBgodu/pub?output=csv')
    definition_df = pd.read_csv('https://docs.google.com/spreadsheets/d/e/2PACX-1vQq1-3cTas8DCWBa2NKYhVFXpl8kLaFDohg0zMfNTAU_Fiw6aIFLWfA5zRem4eSaGPa7UiQvkz05loW/pub?output=csv')
    manual_object_df = pd.read_excel('/Users/derekdewald/Documents/Python/Github_Repo/Streamlit/Data/object_manual_published.xlsx')
    auto_object_df =   pd.read_excel('/Users/derekdewald/Documents/Python/Github_Repo/Streamlit/Data/object_auto_published.xlsx')
    
    # Generate Updated Knowledge Base
    knowledge_base_df = generate_knowledgebase(
        notes_df=notes_df,
        definition_df=definition_df,
        manual_object_df= manual_object_df,
        auto_object_df=auto_object_df,
        export_location='/Users/derekdewald/Documents/Python/Github_Repo/Streamlit/Data/knowledge_base.xlsx')
    
    # Generate Defined Process Listing from Stream Lit from Knowledge Base.
    knowledge_base_df[knowledge_base_df['Categorization']=='Process Step'].to_excel('/Users/derekdewald/Documents/Python/Github_Repo/Streamlit/Data/defined_processes.xlsx',index=False)
    
    #########
    # Does not Included Automated Objects Because Automated Objects already Included. 
    #Test this theory.
    ##########
    
    df_dict = {
        'Notes':notes_df,
        'Definitions':definition_df,
        'Knowledge Base':knowledge_base_df,
        'Manual Objects':manual_object_df
    }
    
    from daily_etl_folder_mgmt import extract_consolidated_raw_dataset
    
    # Generates file to /Users/derekdewald/Documents/Python/Github_Repo/Streamlit/Data/consolidated_dataset.xlsx
    extract_consolidated_raw_dataset(df_dict,True)
    
    from filesystem_tools import parse_dot_py_folder
    # Update Python Function and Parameter List  /Users/derekdewald/Documents/Python/Github_Repo/Streamlit/Data/python_function_list and python_function_parameters
    function_list,parameter_list = parse_dot_py_folder()

def generate_knowledgebase(
    notes_df=pd.DataFrame(),
    definition_df=pd.DataFrame(),
    manual_object_df=pd.DataFrame(),
    auto_object_df=pd.DataFrame(),
    export_location=None):

    '''
    Definition:
        Process Utilized to Combine Notes/ Definitions and Logic into Knowledge Base, which is utilized to Create, Processes, Parameters.
    Parameters:
        notes_df (dataframe): Dataframe containing Notes from Google. Default is none and it will pull directly from Google.
        definition_df (dataframe): Dataframe containing Definitions from Google. Default is none and it will pull directly from Google.
        manual_object_df (dataframe): Dataframe containining Dataframe of Parameters, generated from Python Process _____, which converts lists in objects_manual.py.
        export_location(str): Name of File to export excel file to. If Blank, returns nothing
    Returns:
        Excel File
    Date Created:
        02-Jul-26
    Date Last Modified:
        22-Jul-26
    Process:
        Definition
    Categorization:
        Definition
    Usage:
        d = generate_knowledgebase(notes_df,definition_df,manual_object_df)
        d = generate_knowledgebase()
    Notes:
        22-Jul - Overhauled merge. Attempted to streamline, simplify and reduce duplication. Increase Visability.
        
    '''
    
    if len(notes_df)==0:
        notes_df = pd.read_csv('https://docs.google.com/spreadsheets/d/e/2PACX-1vSQF2lNc4WPeTRQ_VzWPkqSZp4RODFkbap8AqmolWp5bKoMaslP2oRVVG21x2POu_JcbF1tGRcBgodu/pub?output=csv')
        notes_df = notes_df[notes_df['Word'].notnull()].copy()

    if len(definition_df)==0:
        definition_df = pd.read_csv('https://docs.google.com/spreadsheets/d/e/2PACX-1vQq1-3cTas8DCWBa2NKYhVFXpl8kLaFDohg0zMfNTAU_Fiw6aIFLWfA5zRem4eSaGPa7UiQvkz05loW/pub?output=csv')
        definition_df = definition_df[definition_df['Word'].notnull()].copy()
    if len(auto_object_df)==0:
        auto_object_df = pd.read_excel('/Users/derekdewald/Documents/Python/Github_Repo/Streamlit/Data/object_auto_published.xlsx')
        auto_object_df = auto_object_df[auto_object_df['Word'].notnull()].copy()

    if len(manual_object_df)==0:
        manual_object_df = pd.read_excel('/Users/derekdewald/Documents/Python/Github_Repo/Streamlit/Data/object_manual_published.xlsx')
        manual_object_df = manual_object_df[manual_object_df['Word'].notnull()].copy()

    # Combine Notes from Google and Notes Extract from Manual List
    consolidated_notes = pd.concat([notes_df,manual_object_df.drop('Order',axis=1)])

    # Take all Processes from Notes, so we can extract Definitions
    process_list = consolidated_notes['Process'].unique().tolist()

    # Also, include any Item in the Consolidated sheet that is a Process Step. 
    process_list.extend(consolidated_notes[consolidated_notes['Categorization']=='Process Step']['Word'].unique().tolist())
    process_list = list(set(process_list))

    # Extract Definitions to include into Consolidated Notes.
    notes_from_def = definition_df[definition_df['Process'].isin(process_list)][['Process','Categorization','Word','Definition']]
    
    # Create a Consolidated notes list (Before Incorporating Definitions).
    
    final_df = pd.concat([
        consolidated_notes,
        notes_from_def])

    # Merge in Definitions.
    final_df1 = final_df.merge(definition_df[['Word','Definition']].drop_duplicates('Word'),on='Word',how='left',suffixes=("","_"))
    final_df1['Definition'] = np.where(final_df1['Definition'].isnull(),final_df1['Definition_'],final_df1['Definition'])
    final_df1.drop('Definition_',axis=1,inplace=True)

    # Merge in Processes into themself. IE. In Machine Learning Lifecycle add Goal Setting Steps to makea  complete process
    temp = final_df1[final_df1['Process'].isin(final_df1['Word'].tolist())].copy()
    temp['Categorization'] = temp['Process'].copy()

    # Add this as we will use it at the very end after filtering has been completed.
    temp['Word__'] = temp['Word'].copy()
    temp['Word'] = temp['Process'].copy()
    temp.drop(['Process','Categorization'],axis=1,inplace=True)

    # Need to create a distinct dataset with which to merge into.    
    temp1 = final_df1.merge(temp,on='Word',how='inner',suffixes=("","_"))
    temp1['Categorization'] = temp1['Word'].copy()
    temp1['Definition'] = np.where(temp1['Definition_'].notnull(),temp1['Definition_'],temp1['Definition'])
    temp1.drop('Definition_',axis=1,inplace=True)
    
    final_df1 = pd.concat([final_df1,temp1])
        
    auto_object_df = auto_object_df.merge(definition_df[['Word','Definition']].drop_duplicates('Word'),on='Word',how='left',suffixes=("","_"))
    auto_object_df['Definition'] = np.where(auto_object_df['Definition'].isnull(),auto_object_df['Definition_'],auto_object_df['Definition'])
    auto_object_df.drop('Definition_',inplace=True,axis=1)
    
    # Add Automated Dictionary. Here, do not want it causing duplication/ Issue.
    final_df1 = pd.concat([
        final_df1,
        auto_object_df
    ])

    # Sorting
    # Process - Has to be Alphabetical. Do not actually Care Order.
    # Categorization - Based on Manually defined Order, imported from Objects_Manual.
    # Words Matter when they are part of a process, generally when not then alphabetically preferred. 
    
    # Merge in Process  Filter
    cat_filter = cat_filter = manual_object_df[manual_object_df['Process']=='Categorization Filter Order'][["Word",'Order']].reset_index(drop=True).rename(columns={'Word':"Categorization",'Order':"proc_order"})
    final_df1 = final_df1.merge(cat_filter,on='Categorization',how='left')
    
    # Merge in Word Order.
    final_df1 = final_df1.merge(manual_object_df.drop(['Categorization','Definition'],axis=1).rename(columns={'Order':'word_order'}),on=['Process','Word'],how='left')

    # Merge in ML Lifecycle Order to filter Category for instances where No other filter is being applied
    ml_order = manual_object_df[manual_object_df['Process']=='Machine Learning Lifecycle'][['Word','Order']].rename(columns={'Order':"ml_order"})
    
    final_df1 = final_df1.merge(ml_order,on='Word',how='left')
    final_df1 = final_df1.merge(ml_order.rename(columns={'ml_order':'ml1_order','Word':"Categorization"}),on='Categorization',how='left')
    
    final_df1.sort_values(['Process','word_order','proc_order','ml_order','ml1_order','Categorization','Word'],inplace=True)

    final_df1['Word'] = np.where(final_df1['Word__'].notnull(),final_df1['Word__'],final_df1['Word'])
    
    final_df1.drop(['word_order','proc_order','Word__','ml_order','ml1_order'],axis=1,inplace=True)    
    final_df1.reset_index(drop=True,inplace=True)

    if export_location:
        final_df1.to_excel(export_location,index=False)
       
    return final_df1



def generate_objects_automated_py(
    links_df=pd.DataFrame(),
    consolidated_df=pd.DataFrame(),
    dot_py_documentation=pd.DataFrame(),
    definition_df=pd.DataFrame(),
    method='local'
):
    '''
    Definition:
        Create Automated Python File
    Parameters:
        links_df(df): Data from Google Sheets with Location of CSV and Links. If Nothing, it will pull from Google.
        consolidated_df (df): Dataset created from extract_consolidated_raw_dataset.py. If nothing, it will pull from Local Source.
        dot_py_documentation (df): Dataset created from _______, representing Python String Documentation. If nothing, it will pull from local Source. 
        definition_df (df): Data from Google Sheets. If nothing will pull from Google.
    Returns:
        Dot Py File
    Date Created:
        29-Jun-26
    Date Last Modified:
        24-Jul-26
    Process:
        Documentation
    Categorization:
        Manual File Creator
    Usage:
        generate_objects_automated_py(links_df,consolidated_df)
    Notes:
        20Jul Update included definition_df, specifically because certain values aren't being passed forward to consolidated_df, values where I do not want to manually maintain the 
        list, I want it to be included based on Automated Definition. Based on process this data isn't exposed, so when running this function the only way to access the list is 
        from the direct source. Slightly confusing perhaps could remove consolidated_df, can iterate.
        24Jul. Updated Algo Classification to not print. Added 4 New Lists to Dict.
       
    '''

    if method=='local':
        consolidated_xlsx = '/Users/derekdewald/Documents/Python/Github_Repo/Streamlit/Data/consolidated_dataset.xlsx'
        dot_py_csv = '/Users/derekdewald/Documents/Python/Github_Repo/Streamlit/Data/python_function_list.csv'
    
    else:
        consolidated_xlsx = 'https://raw.githubusercontent.com/derek-dewald/Python_Tools/main/Streamlit/Data/consolidated_dataset.xlsx'
        dot_py_csv = 'https://raw.githubusercontent.com/derek-dewald/Python_Tools/main/Streamlit/Data/python_function_list.csv'
    
    # Import Data
    if len(links_df)==0:
        links_df = pd.read_csv('https://docs.google.com/spreadsheets/d/e/2PACX-1vTjXiFjpGgyqWDg9RImj1HR_BeriXs4c5-NSJVwQFn2eRKksitY46oJT0GvVX366LO-m1GM8znXDcBp/pub?gid=469651051&single=true&output=csv')
    if len(consolidated_df)==0:
        consolidated_df = pd.read_excel(consolidated_xlsx)
    if len(dot_py_documentation)==0:
        dot_py_df = pd.read_csv(dot_py_csv)
    if len(definition_df)==0:
        definition_df = pd.read_csv('https://docs.google.com/spreadsheets/d/e/2PACX-1vQq1-3cTas8DCWBa2NKYhVFXpl8kLaFDohg0zMfNTAU_Fiw6aIFLWfA5zRem4eSaGPa7UiQvkz05loW/pub?output=csv')

    # Generate Information Required to Populate Automated Dot Py. 

    # Generate Lists for Consolidated Dataframe - Process and Categorization
    process_list = consolidated_df[consolidated_df['Process'].notnull()]['Process'].unique().tolist()
    process_list.sort()
    cat_list = consolidated_df[consolidated_df['Categorization'].notnull()]['Categorization'].unique().tolist()
    cat_list.sort()
   
    # Generate Definitions from definition_df
    algo_class_list = definition_df[(definition_df['Process']=='Algorithm Categorization')&(definition_df['Categorization']!='Process Step')]['Word'].unique().tolist()
    algo_class_list.sort()

    # Generate Lists for Dot Py String Dataframe - Process and Categorization
    dot_py_proc = dot_py_df[dot_py_df['Process'].notnull()]['Process'].unique().tolist()
    dot_py_cat = dot_py_df[dot_py_df['Categorization'].notnull()]['Categorization'].unique().tolist()
    
    ml_model_tax_list = definition_df[definition_df['Process']=='ML Model Taxonomy']['Word'].tolist()
    method_list = definition_df[definition_df['Process']=='Method']['Word'].tolist()
    func_list = definition_df[definition_df['Process']=='Function']['Word'].tolist()
    lp_list = definition_df[definition_df['Process']=='Learning Paradigm']['Word'].tolist()
    
    # Generate df of CSV and URL
    csv_link_df = links_df[links_df['CSV'].notnull()]
    url_link_df = links_df[links_df['Link'].notnull()]

    text_ = f"""

'''
module_name: objects_automated
module_purpose: Created to serve as a repository for automatically created lists, dictionaries and strings from Google Notes, Dictionaries and other sources as appropriate.  File is created by _____. Whenever run it is automatically overwriden
    
'''
object_dict = {{}}

object_dict['process_reference_list'] = {{
    'Process':"Documentation Taxonomy Categorization",
    'Categorization':'Reference List',
    'Word':"Documentation Taxonomy Process",
    'Definition':"Comprehensive List of all Values utilized in Organizational Taxonomy in the Column Process",
    'publish':1,
    'python_object':{process_list}
    }}

object_dict['cat_reference_list'] = {{
    'Process':"Documentation Taxonomy Categorization",
    'Categorization':'Reference List',
    'Word':"Documentation Taxonomy Categorization",
    'Definition':"Comprehensive List of all Values utilized in Organizational Taxonomy in the Column Categorization",
    'publish':1,
    'python_object':{cat_list}
    }}

object_dict['algo_class_ref_list'] = {{
    'Process':"Algorithm Categorization",
    'Categorization':'Reference List',
    'Word':"Algorithm Categorization Reference List",
    'Definition':"Comprehensive List of all Values utilized in Algorithm Categorization, used to Categorize ML Methods in Algorithm Taxonomy",
    'publish':0,
    'python_object':{algo_class_list}
    }}

object_dict['dot_py_reference_proc'] = {{
    'Process':"Dot Py String Taxonomy Process",
    'Categorization':'Reference List',
    'Word':"Dot Py String Taxonomy Process",
    'Definition':"Comprehensive List of all Values utilized in Organizational Taxonomy in the Column Process",
    'publish':1,
    'python_object':{dot_py_proc}
    }}

object_dict['dot_py_reference_cat'] = {{
    'Process':"Dot Py String Taxonomy Categorization",
    'Categorization':'Reference List',
    'Word':"Dot Py String Taxonomy Categorization",
    'Definition':"Comprehensive List of all Values utilized in Organizational Taxonomy in the Column Categorization",
    'publish':1,
    'python_object':{dot_py_cat}
    }}
    
object_dict['csv_links'] = {{
    'Process':"CSV Links",
    'Categorization':'Reference Dictionary',
    'Word':"CSV Links",
    'Definition':"Dictionary of Links to Google Sheet, Git Hub and other pertinent datasource",
    'publish':0,
    'python_object':{csv_link_df.set_index('COLUMN')[['CSV']].to_dict()['CSV']}
        }}
        
object_dict['url_links'] = {{
    'Process':"URL Links",
    'Categorization':'Reference Dictionary',
    'Word':"URL Links",
    'Definition':"Dictionary of Links to Google Sheet, Git Hub and other pertinent datasource",
    'publish':0,
    'python_object':{url_link_df.set_index('COLUMN')[['Link']].to_dict()['Link']}
        }}
        
object_dict['ml_model_tax_list'] = {{
    'Process':"ML Model Taxonomy",
    'Categorization':'Reference List',
    'Word':"ML Model Taxonomy",
    'Definition':"List of Current Values for Items in ML Model Taxonomy",
    'publish':0,
    'python_object':{ml_model_tax_list}
        }}

object_dict['ml_method_list'] = {{
    'Process':"Method",
    'Categorization':'Reference List',
    'Word':"Method",
    'Definition':"List of Current Values for Distinct Types of Methods (While the distinction is subtle, and confusing), methods are of different types and to understand which to use, and when to apply, its important to understand the distinct classification",
    'publish':0,
    'python_object':{method_list}
        }}

object_dict['ml_function_list'] = {{
    'Process':"Function",
    'Categorization':'Reference List',
    'Word':"Function",
    'Definition':"List of Current Values for Functions. These methods refer to ML (not Python) as help to reinforce the nuance, subtly and what explicitly is happening when a ML model is running",
    'publish':0,
    'python_object':{func_list}
        }}

object_dict['ml_lp_list'] = {{
    'Process':"Learning Paradigm",
    'Categorization':'Reference List',
    'Word':"Learning Paradigm",
    'Definition':"List of Current Values for Items in ML Model Taxonomy",
    'publish':0,
    'python_object':{lp_list}
        }}

"""

    with open("/Users/derekdewald/Documents/Python/Github_Repo/d_py_functions/objects_automated.py", "w") as f:
        f.write(text_)


def extract_consolidated_raw_dataset(df_dict,export_location=False):
    
    '''
    Definition:
        Create a Consolidated Dataset of files in Dictionary, which are meant to be of the structure Process, Categorization, Word and Definition. Data set for the purposes, of aggregating totals and _____________. Used as a input for generate_objects_automated_py.
    Parameters:
        df_dict(dict): Dictionary of files to be included. 
        export_location(str): Location to where CSV file is to be exported. If left Blank, will not export a CSV.
    Returns:
        Excel File
    Date Created:
        06-Jul-26
    Date Last Modified:
        06-Jul-26
    Process:
        ETL
    Categorization:
        Excel File Creation
    Usage:
        df_dict = {
        'Notes':notes_df,
        'Definitions':definition_df,
        'Knowledge Base':knowledge_base_df,
        'Manual Objects':manual_object_df
        }
        extract_consolidated_raw_dataset(df_dict)
    Notes:
        Definition

    '''
    df = pd.DataFrame()
    
    for df_name in df_dict.keys():
        try:
            temp = df_dict[df_name][['Process','Categorization','Word','Definition']]
            temp['Location'] = df_name
            df = pd.concat([df,temp])
        except:
            print(f'Could not compute, {df_name}')

    if export_location:
        df.to_excel('/Users/derekdewald/Documents/Python/Github_Repo/Streamlit/Data/consolidated_dataset.xlsx',index=False)

    return df



def extract_table_structure_from_sql(database_name='Analytics'):
    
    '''
    
    
    '''

    sql = f'''
    
    SELECT
        s.name AS SCHEMA_NAME,
        t.name AS TABLE_NAME,
        c.column_id AS COLUMN_ORDER,
        c.name AS COLUMN_NAME,
        ty.name AS DATA_TYPE,
        c.max_length,
        c.precision,
        c.scale,
        c.is_nullable
    FROM {database_name}.sys.tables t
    JOIN {database_name}.sys.schemas s
        ON t.schema_id = s.schema_id
    JOIN {database_name}.sys.columns c
        ON t.object_id = c.object_id
    JOIN {database_name}.sys.types ty
        ON c.user_type_id = ty.user_type_id
    ORDER BY
        s.name,
        t.name,
        c.column_id;

    '''

    df = TIME_SQL(sql)
    
    return df




def ColumnDQComparison(df,
                       column_name,
                       primary_key,
                       column_name1=None,
                       secondary_filter=None,
                       column_distinction='_',
                       bracketing=[-10000,-1000,-100,-1,0,1,100,1000,10000]):
    
    '''
    
    Function which takes a dataframe with 2 Columns which are identical and attempts to Compare.
    Designed with the intention of comparing,  BALANCE, BALANCE_, however can explicitly utilize column_name1 to override.

    Function DfDqComparison takes this function and applies it to an Entire Dataframe
    
    Parameters:
        column_name (str):
        column_name1 (str):
        additional_filter (str): Default parameter to distinguish combined dataframes, also used in MergeAndRenameColumnsDf
        bracketing(list): Value to create Distintion when Calculated Difference between columns is numeric.
    
    Returns:
        Dictionary of 3 Dataframes, Account, Summary and Group By.
    
    Values:
    
    
    date_created: 21-Aug-25
    date_last_modified:22-Jun-26
    classification:TBD
    sub_classification:TBD
    usage:
        TBD
    update_notes:
        22-Jun-26: Inconsistent utilization of functions.

    '''
    if not column_name1:
        column_name1 = f"{column_name}{column_distinction}"    
    
    if secondary_filter:
        temp_df = df[[primary_key,secondary_filter,column_name,column_name1]]
    else:
        temp_df = df[[primary_key,column_name,column_name1]]
    
    # Change Names of Individual Columns to Something Generic so datasets can be Concatenated.
    temp_df = temp_df.rename(columns={column_name:'DF',column_name1:'DF1'}).copy()
    
    output_dict = {}
    
    temp_df['COLUMN_NAME'] = column_name
    
    BinaryComplexEquivlancey(temp_df,'DF','DF1','VALUES_EQUAL',eq=1,ne=0)
    
    temp_df['VALUES_NOT_EQUAL'] = np.where(temp_df['VALUES_EQUAL']==0,1,0)
    temp_df['NULL_RECORD_DF'] = np.where(temp_df['DF'].isnull(),1,0)
    temp_df['NULL_RECORD_DF1'] = np.where(temp_df['DF1'].isnull(),1,0)
    
    try:
        temp_df['DIFFERENCE'] = temp_df['DF'].fillna(0)-temp_df['DF1'].fillna(0)
    except:        
        temp_df['DIFFERENCE'] = 0
        
    try:
        BracketColumn(temp_df,'DIFFERENCE','DIFF_SEGMENT',bracketing)
    except:
        temp_df['DIFF_SEGMENT'] = 'Could Not Calculate'
    
    # Removed Column Partitioner as it wasn't being Used.
    
    temp_df1 = temp_df.copy()
    temp_df1['RECORD_COUNT']=1
    
    if secondary_filter:
        output_dict['groupby_df'] = temp_df1[[secondary_filter,'COLUMN_NAME','DF','DF1','RECORD_COUNT','VALUES_EQUAL','VALUES_NOT_EQUAL','NULL_RECORD_DF','NULL_RECORD_DF1']].groupby([secondary_filter,'COLUMN_NAME','DF','DF1'],dropna=False).sum().sort_values('VALUES_EQUAL',ascending=False).head(20).reset_index()
        
    else:
        output_dict['groupby_df'] = temp_df1[['COLUMN_NAME','DF','DF1','RECORD_COUNT','VALUES_EQUAL','VALUES_NOT_EQUAL','NULL_RECORD_DF','NULL_RECORD_DF1']].groupby(['COLUMN_NAME','DF','DF1'],dropna=False).sum().sort_values('VALUES_EQUAL',ascending=False).head(20).reset_index()
    
    if secondary_filter:
        summary_df = pd.DataFrame()
        for value in temp_df[secondary_filter].unique():
            temp = temp_df[temp_df[secondary_filter]==value]
            value_dict = {
                'Total Combined Records':len(temp),
                'Values Equal':temp['VALUES_EQUAL'].sum(),
                'Values Not Equal':len(temp[temp['VALUES_EQUAL']==0]),
                'Percent Values Equal': (temp['VALUES_EQUAL'].sum()/len(temp))*100,
                'Null Records DF':temp['NULL_RECORD_DF'].sum(),
                'Null Records DF1':temp['NULL_RECORD_DF1'].sum()}
            
            try:
                value_dict['Total Difference']=temp['DIFFERENCE'].sum()
            except:
                value_dict['Total Difference']=0
                
            sum_df = pd.DataFrame(value_dict.values(),index=value_dict.keys(),columns=[column_name]).T.reset_index().rename(columns={'index':"COLUMN_NAME"})
            sum_df[primary_key] = value
            summary_df = pd.concat([summary_df,sum_df])
    else:
        value_dict = {
            'Total Combined Records':len(temp_df),
            'Values Equal':temp_df['VALUES_EQUAL'].sum(),
            'Values Not Equal':len(temp_df[temp_df['VALUES_EQUAL']==0]),
            'Percent Values Equal': (temp_df['VALUES_EQUAL'].sum()/len(temp_df))*100,
            'Null Records DF':temp_df['NULL_RECORD_DF'].sum(),
            'Null Records DF1':temp_df['NULL_RECORD_DF1'].sum()}
        
        try:
            value_dict['Total Difference']=temp_df['DIFFERENCE'].sum()
        except:
            value_dict['Total Difference']=0
            
        summary_df = pd.DataFrame(value_dict.values(),index=value_dict.keys(),columns=[column_name]).T.reset_index().rename(columns={'index':"COLUMN_NAME"})
        
    output_dict['summary_df'] = summary_df
    output_dict['account_df'] = temp_df
    
    return output_dict

def DfDqComparison(df,
                   primary_key,
                   secondary_filter=None,
                   column_distinction='_',
                   bracketing=[-10000,-1000,-100,-1,0,1,100,1000,10000],
                   file_name=None):
    
    '''
    Function to Apply ColumnDQComparison against DataFrame.
    Assumes you start with a Dataframe with Multiple Columns Different only by Column Distinction.
    
    Parameters:
        df (DataFrame)
        primary_key_list (list): List of Primary Keys, which are REMOVE from comparison Loop.
        additional_filter (str): Filter Used to Create a distinct Dimension. Currently DOES NOT accept List
        column_distinction (str): String which is expected to compare Columns. Added as default with MergeIdenticalDF
        bracketing (list): Numbers which can be used to Calculate a Bracketed difference Column in COmparison
        file_name (str): If Included, it will generate Excel Copies (Excel Used as CSV had issues uploading to DF)
        
    Return:
        DataFrame of Groupby, Account and Summary calculations.
        
        Account: Listing of All Account Values, with Calculations
        Summary: A summary Calculation Speaking to Overall Comparison
        Groupby: List of Equivalent Values, to compare Material Record Change/Consistency
    
    date_created: 21-Aug-25
    date_last_modified:21-Aug-25
    classification:TBD
    sub_classification:TBD
    usage:
        TBD
    update_notes:
        22-Jun-26: Inconsistent utilization of functions.
    
    '''
    
    df = df.copy()
    
    # Only Need to Test Common Records Can do a Simple Dataframe Analysis on Non Common Records.
    
    #Iterate Through All Columns in Common to create Final Values.
    
    account_df = pd.DataFrame()
    groupby_df =  pd.DataFrame()
    summary_df = pd.DataFrame()

    for column_name in [x for x in df.columns if (x != primary_key)&(x[-1]!=column_distinction)]:
        try:
            temp_dict = ColumnDQComparison(df,column_name,primary_key=primary_key,secondary_filter=secondary_filter)
            account_df = pd.concat([account_df,temp_dict['account_df']])
            summary_df = pd.concat([summary_df,temp_dict['summary_df']])
            groupby_df = pd.concat([groupby_df,temp_dict['groupby_df']])
            
        except:
            print(f'Could Not Compute: {column_name}') 
            
    if file_name:
        account_df.to_csv(f"{file_name}_ACCOUNT.csv",index=False)
        summary_df.to_csv(f"{file_name}_SUMMARY.csv",index=False)
        groupby_df.to_csv(f"{file_name}_GROUPBY.csv",index=False)

    return account_df,summary_df,groupby_df



def create_knowledge_base_V0(
    definition_df=pd.DataFrame(),
    notes_df=pd.DataFrame(),
    generate_excel_files=True,
    ignore_words_from_lvl1_lvl2 = []
):

    '''
    Definition:
        Process Utilized to create Knowledge Base. Knowledge base combines Notes/Definition Datasets into a single expanded piece which expands individual Processes, Taxonomy and Definitions into complete data assets. Important. To Retain Order in Consolidated Data, or to be included in Process it must be defined as a process.
        Machine Learning - Process. Which is Comprised of Processes. Goal Setting, Data Preparation etc.

    Parameters:
        notes_df (dataframe): Dataframe containing Notes from Google Sheet Page. Default is none and program will call csv from google using pandas.
        definition_df (dataframe): Dataframe containing Definitions from Google. Default is none and it will pull directly from Google.
        
    Returns:
        df
        knowledge_base.xlsx
    Date Created:
        02-Jul-26
    Date Last Modified:
        29-Jul-26
    Process:
        Definition
    Categorization:
        Definition
    Usage:
        knowledge_base_df,process_df,consolidated_data = generate_files_for_streamlit(definition_df,notes_df)
        knowledge_base_df,process_df,consolidated_data = generate_files_for_streamlit()
    Notes:
        22-Jul - Overhauled merge. Attempted to streamline, simplify and reduce duplication. Increase Visability.
        28-Jul - Originally Named - generate_knowledge_base, stream lined to remove usage of Dictionary, which were complex and operationally inefficient.
        29-Jul - Changed Foundational Structure. Simplified with Clarity on Input.
        26-Sep - Tested full functionality.

        Version 3. With the Idea that We have 3 Layers. 
        Combined Definition/ Notes.
        Level 1 - Process is also a Word. Merge this in. Machine Learning Lifecycle.
        Level 2 - Categorization is also a Word.
    Required Functions:
        objects_automated
        
    '''
    
    if len(definition_df)==0:
        definition_df = pd.read_csv(object_dict['csv_links']['python_object']['google_definition_csv'])

    if len(notes_df)==0:
        notes_df = pd.read_csv(object_dict['csv_links']['python_object']['google_notes_csv']).fillna('')

    if len(ignore_words_from_lvl1_lvl2)==0:
        ignore_words_from_lvl1_lvl2 = ['Process','Requirement','Definition','Guidance']

    # Before Merging Files. Update Notes to include Definitions from any item which is a Process from Definition.

    definition_df = definition_df[(definition_df['Process'].notnull())&(definition_df['Process']!="")][['Process','Categorization','Word',"Definition"]].fillna('').copy()
    notes_df = notes_df[(notes_df['Process'].notnull())&(notes_df['Process']!="")][['Process','Categorization','Word',"Definition"]].fillna('').copy()

    notes_df1 = notes_df.merge(definition_df[definition_df['Word']=='Definition'][['Process','Definition']].rename(columns={'Process':"Word",'Definition':'Definition_'}),on='Word',how='left').fillna("")
    notes_df1['Definition'] = np.where((notes_df1['Categorization']=='Process Step')&(notes_df1['Definition']==""),notes_df1['Definition_'],notes_df1['Definition'])
    notes_df1.drop('Definition_',axis=1,inplace=True)

    # CREATE KNOWLEDGE File, which is simply everything combined Together
    notes_filter = notes_df1[['Word','Process']].drop_duplicates().reset_index().rename(columns={'index':'notes_order'})
    def_filter = definition_df[['Word','Process']].drop_duplicates().reset_index().rename(columns={'index':'def_order'})
    
    knowledge_base_df = pd.concat([definition_df,notes_df1]).reset_index(drop=True)

    # generate a list of Records where the Value for Word is also a Process, meaning these are Sub Processes 
    process_also_word_list = knowledge_base_df['Word'].unique().tolist()
    # Filter list to get Dataframe
    lvl1_df = knowledge_base_df[(knowledge_base_df['Process'].isin(process_also_word_list))&(knowledge_base_df['Categorization']!='Process')]

    # Merge Filtered list back into dataset to get a list of Items to add as LVL1 Processes
    lv1_insert_df = knowledge_base_df.drop('Definition',axis=1).merge(lvl1_df,left_on='Word',right_on='Process',how='inner',suffixes=('',"_"))
    lv1_insert_df['Source'] = 'LVL1'

    knowledge_base_df['Source'] = "Knowledge Base"
    knowledge_base_df = pd.concat([knowledge_base_df,lv1_insert_df])

    # Merge in Filter List
    knowledge_base_df = knowledge_base_df.merge(notes_filter,on=['Word','Process'],how='left').merge(def_filter,on=['Word','Process'],how='left')
    knowledge_base_df.sort_values(['Process','def_order','notes_order'],inplace=True)

    # Standardize After Filtering.
    knowledge_base_df['Categorization'] = np.where(knowledge_base_df['Process_'].notnull(),knowledge_base_df['Process_'],knowledge_base_df['Categorization'])
    knowledge_base_df['Word'] = np.where(knowledge_base_df['Word_'].notnull(),knowledge_base_df['Word_'],knowledge_base_df['Word'])
    knowledge_base_df.drop(['Process_','Categorization_','Word_','notes_order','def_order'],inplace=True,axis=1)


    order_df = knowledge_base_df[['Process','Categorization','Word']].drop_duplicates().reset_index(drop=True).reset_index(names='order')
    
    # Need to merge in Second Level. Identify items which are Words
    cat_is_word_list = knowledge_base_df['Word'].unique().tolist()

    # Do not want to take Standarized Word
    cat_is_word_list = [x for x in cat_is_word_list if x not in ignore_words_from_lvl1_lvl2]

    # Generate List of Items to Merge Back in
    lvl2_df = knowledge_base_df[(knowledge_base_df['Categorization'].isin(cat_is_word_list))]

    # Merge ONLY where Processs and Categorization from Master Are Equal to Process and Categorization from LVL2 to prevent unitended duplicationk
    lvl2 = knowledge_base_df.drop('Source',axis=1).merge(lvl2_df.drop('Source',axis=1),left_on=['Categorization','Word'],right_on=['Process','Categorization'],how='inner',suffixes=("","_"))
    lvl2['Source'] = "LVL2"

    knowledge_base_df = pd.concat([knowledge_base_df,lvl2])
    knowledge_base_df = knowledge_base_df.merge(order_df,on=['Process','Categorization','Word'],how='left')
    
    # Clean Up residual definitions
    knowledge_base_df['Categorization'] = np.where(knowledge_base_df['Categorization_'].notnull(),knowledge_base_df['Categorization_'],knowledge_base_df['Categorization'])
    knowledge_base_df['Word'] = np.where(knowledge_base_df['Word_'].notnull(),knowledge_base_df['Word_'],knowledge_base_df['Word'])
    knowledge_base_df['Definition'] = np.where(knowledge_base_df['Definition_'].notnull(),knowledge_base_df['Definition_'],knowledge_base_df['Definition'])
    knowledge_base_df.drop(['Process_','Categorization_','Word_','Definition_'],inplace=True,axis=1)

    source_map = {'Knowledge Base':0,'LVL1':1,'LVL2':2}
    knowledge_base_df['source_map'] = knowledge_base_df['Source'].map(source_map)

    knowledge_base_df = knowledge_base_df.sort_values(['order','source_map']).drop(['order','source_map'],axis=1)
    if generate_excel_files:
        knowledge_base_df.to_excel('/Users/derekdewald/Documents/Python/Github_Repo/Streamlit/Data/knowledge_base.xlsx',index=False)

    return knowledge_base_df



def create_short_form_ml_project_dict(df=None):
    '''
    Definition:
        Creates a formatted text representation of a wireframe dictionary for the Short Form ML Project Process.

    Parameters:
        df(dataframe): Optional. DataFrame containing the Short Form ML Project definitions. If not provided, the knowledge base is loaded directly.

    Returns:
        str: Formatted text containing a valid Python dictionary assignment that can be printed, displayed, or saved.

    Date Created:
        28-Aug-26

    Date Last Modified:
        09-Sep-26

    Process:
        TBD

    Categorization:
        Object Rendering

    Usage:
        short_form_text = create_short_form_ml_project_dict()
        
    Notes:
        This function is slightly unique as it takes the DataFrame directly and converts it into a formatted dictionary representation. Solely used for the Short Form ML Project Process.

    Required Functions:
        None
    '''

    if df is None:
        knowledge_base_df = pd.read_excel(
            '/Users/derekdewald/Documents/Python/Github_Repo/'
            'Streamlit/Data/knowledge_base.xlsx'
        )

        df = knowledge_base_df[
            knowledge_base_df['Process'] == 'Short Form ML Project'
        ].copy()

    lines = [
        "short_form_dict = {"
    ]

    for word in df['Word'].unique():

        temp_df = df[
            df['Word'] == word
        ]

        ps = temp_df[
            temp_df['Categorization'] == 'Process Step'
        ]['Definition'].item()

        ex = temp_df[
            temp_df['Categorization'] == 'Example'
        ]['Definition'].item()

        lines.append(
            f"    {repr(word)}: {{"
        )

        lines.append(
            f"        'Guidance': {repr(ps)},"
        )

        lines.append(
            f"        'Example': {repr(ex)},"
        )

        lines.append(
            "        'Project Requirement': ''"
        )

        lines.append(
            "    },"
        )

    lines.append(
        "}"
    )

    text = "\n".join(lines)
    print(text)

    return text


def create_machine_learning_project_baseline():
    
    '''
    Definition:
        Create Baseline Formatted Machine Learning Dictionary for purposes of copy and pasting into new Project.
        
    Parameters:
        None
    Returns:
        dict
    Date Created:
        09-Sep-26
    Date Last Modified:
        09-Sep-26
    Process:
        TBD
    Categorization:
        TBD
    Usage:
        TBD
    Notes:
        Created for simplificity.
    Required Functions:
        None
    
    '''

    base_dict,base_df = create_base_ml_dictionary_from_df()
    return create_baseline_dictionary_for_project(base_dict)

def create_base_ml_dictionary_from_df():
    '''
    '''
    def ml_dict_to_df(base_dict):
        records = []
        for process, details in base_dict.items():
            process_steps = details.get('Required Process Steps', {})
            # If process has required steps
            if process_steps:
                for step, step_details in process_steps.items():
                    records.append({
                        'PROCESS': process,
                        'STEP OBJECTIVE': details.get('Step Objective'),
                        'PROJECT REQUIREMENT': details.get('Project Requirement'),
                        'REQUIRED PROCESS STEP': step,
                        'PROCESS STEP OBJECTIVE': step_details.get('Step Objective'),
                        'PROCESS STEP PROJECT REQUIREMENT': step_details.get('Project Requirements'),
                        'PROCESS STEP STATUS': step_details.get('Status'),
                        'PROJECT SPECIFIC DELIVERABLE(S)': details.get('Project Specific Deliverable(s)'),
                        'OBJECT(S)': details.get('object(s)'),
                        'STATUS': details.get('Status')})
            else:
                records.append({
                    'PROCESS': process,
                    'STEP OBJECTIVE': details.get('Step Objective'),
                    'PROJECT REQUIREMENT': details.get('Project Requirement'),
                    'REQUIRED PROCESS STEP': None,
                    'PROCESS STEP OBJECTIVE': None,
                    'PROCESS STEP PROJECT REQUIREMENT': None,
                    'PROCESS STEP STATUS': None,
                    'PROJECT SPECIFIC DELIVERABLE(S)': details.get('Project Specific Deliverable(s)'),
                    'OBJECT(S)': details.get('object(s)'),
                    'STATUS': details.get('Status')})
        return pd.DataFrame(records)
        
    df = pd.read_excel('/Users/derekdewald/Documents/Python/Github_Repo/Streamlit/Data/knowledge_base.xlsx')

    temp_df = df[
        (df['Process'].str.contains('Machine Learning Lifecycle'))&
        (df['Source']!='LVL2')&
        (df['Word']!='Definition')
    ]
    base_dict = {}

    for index,row in temp_df.iterrows():
        if row['Source']=='Knowledge Base':
            word = row['Word']
            definition = row['Definition'] 
            try:
                process = {}
                for index,row in temp_df[temp_df['Categorization']==word][['Word','Definition']].iterrows():
                    process[row['Word']] = {'Step Objective':row['Definition'],'Project Requirements':'Not Defined','Status':'Not Started'}
            except:
                process = {}
        
            base_dict[word] = {
                'Step Objective':definition,
                'Project Requirement':"Not Defined",
                "Required Process Steps":process,
                "Project Specific Deliverable(s)":[],
                'object(s)':[],
                'Status':"Not Started"
            }
        else:
            pass

    base_df = ml_dict_to_df(base_dict)
    
    return base_dict,base_df

def create_baseline_dictionary_for_project(
    d,
    dict_name="project_dict",
    blank_keys=None
):
    '''
    Definition:
        Creates a formatted text representation of a dictionary that
        can be used in a Notebook to track project completion.
        Note that the ML Project requires an intermediary step because
        the DataFrame is first processed in a unique way.

    Parameters:
        d(dict):
            Source dictionary used to create the baseline dictionary.

        dict_name(str):
            Name assigned to the formatted dictionary.
            Defaults to 'project_dict'.

        blank_keys(list):
            Optional list of keys whose existing values should be
            replaced with blank strings for manual completion.

    Returns:
        str:
            Formatted text containing a valid Python dictionary
            assignment.

    Date Created:
        09-Sep-26

    Date Last Modified:
        09-Sep-26

    Process:
        TBD

    Categorization:
        Object Rendering

    Usage:
        baseline_text = create_baseline_dictionary_for_project(
            my_dict,
            dict_name='ml_project_dict',
            blank_keys=[
                'Project Requirement',
                'Project Requirements'
            ]
        )

        print(baseline_text)

    Notes:
        Recursively processes nested dictionaries and lists.
        Keys identified in blank_keys are returned with blank values.

    Required Functions:
        None
    '''

    if blank_keys is None:
        blank_keys = []

    def format_value(value, indent=0):

        # ---------------------------------------------
        # Dictionary
        # ---------------------------------------------
        if isinstance(value, dict):

            lines = ["{"]

            items = list(value.items())

            for key, item in items:

                prefix = "    " * (indent + 1)

                # Blank fields intended for completion
                if key in blank_keys:

                    formatted_value = "''"

                else:

                    formatted_value = format_value(
                        item,
                        indent + 1
                    )

                lines.append(
                    f"{prefix}{repr(key)}: "
                    f"{formatted_value},"
                )

            lines.append(
                "    " * indent + "}"
            )

            return "\n".join(lines)

        # ---------------------------------------------
        # List
        # ---------------------------------------------
        elif isinstance(value, list):

            if len(value) == 0:
                return "[]"

            lines = ["["]

            for item in value:

                prefix = "    " * (indent + 1)

                formatted_value = format_value(
                    item,
                    indent + 1
                )

                lines.append(
                    f"{prefix}{formatted_value},"
                )

            lines.append(
                "    " * indent + "]"
            )

            return "\n".join(lines)

        # ---------------------------------------------
        # NaN / None
        # ---------------------------------------------
        elif value is None:

            return "None"

        else:

            try:
                if pd.isna(value):
                    return "None"
            except:
                pass

            # -----------------------------------------
            # Scalar
            # -----------------------------------------
            return repr(value)

    # -------------------------------------------------
    # Create final formatted text object
    # -------------------------------------------------
    formatted_dict = format_value(
        d,
        indent=0
    )

    text = f"{dict_name} = {formatted_dict}"
    print(text)

    return text

def visualize_dict_as_docx(
    data,
    output_file,
    split_pages=False
):
    '''
    Definition:
        Convert a Python Dictionary Object into a visually appealing .docx document. 
        Primarily used to convert Short Form ML Projects or Machine Learning Projects to Stakeholders.
    
    Parameters:
        data(dict): Dictionary
        output_file(str): Name of docx file.
        split_pages(bool): True or False Flag to determine whether each 1st level key will be generated immediately after or split to a new page.
    
    Returns:
        docx
    
    Date Created:
        28-Aug-26
    
    Date Last Modified:
        28-Aug-26
    
    Process:
        TBD
    
    Categorization:
        TBD
    
    Usage:
        visualize_dict_as_docx(short_form_dict,'text.docx')
        visualize_dict_as_docx(base_dict,'text1.docx',True)
    
    Notes:
        100% Created by GPT.
    
    Required Functions:
        None
    
    '''
    
    document = Document()

    # =========================================================
    # PAGE SETUP
    # =========================================================
    section = document.sections[0]

    section.top_margin = Inches(0.6)
    section.bottom_margin = Inches(0.6)
    section.left_margin = Inches(0.7)
    section.right_margin = Inches(0.7)

    normal_style = document.styles["Normal"]
    normal_style.font.name = "Aptos"
    normal_style.font.size = Pt(10)

    # =========================================================
    # HELPER FUNCTIONS
    # =========================================================

    def clean_value(value, default="To Be Defined"):

        if value is None:
            return default

        try:
            if pd.isna(value):
                return default
        except:
            pass

        value = str(value).strip()

        if not value:
            return default

        return value


    def add_text(
        paragraph,
        text,
        size=10,
        bold=False,
        color="404040",
        italic=False
    ):

        run = paragraph.add_run(str(text))

        run.font.name = "Aptos"
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.italic = italic
        run.font.color.rgb = RGBColor.from_string(color)

        return run


    def set_cell_shading(cell, fill):

        tcPr = cell._tc.get_or_add_tcPr()

        shd = OxmlElement("w:shd")
        shd.set(qn("w:fill"), fill)

        tcPr.append(shd)


    def set_cell_margins(
        cell,
        top=120,
        start=150,
        bottom=120,
        end=150
    ):

        tc = cell._tc
        tcPr = tc.get_or_add_tcPr()

        tcMar = tcPr.first_child_found_in("w:tcMar")

        if tcMar is None:

            tcMar = OxmlElement("w:tcMar")
            tcPr.append(tcMar)

        for margin_name, value in {
            "top": top,
            "start": start,
            "bottom": bottom,
            "end": end
        }.items():

            node = tcMar.find(
                qn(f"w:{margin_name}")
            )

            if node is None:

                node = OxmlElement(
                    f"w:{margin_name}"
                )

                tcMar.append(node)

            node.set(
                qn("w:w"),
                str(value)
            )

            node.set(
                qn("w:type"),
                "dxa"
            )


    def set_cell_border(
        cell,
        color="BFBFBF",
        size="6"
    ):

        tcPr = cell._tc.get_or_add_tcPr()

        borders = tcPr.first_child_found_in(
            "w:tcBorders"
        )

        if borders is None:

            borders = OxmlElement("w:tcBorders")
            tcPr.append(borders)

        for edge in [
            "top",
            "left",
            "bottom",
            "right"
        ]:

            element = borders.find(
                qn(f"w:{edge}")
            )

            if element is None:

                element = OxmlElement(
                    f"w:{edge}"
                )

                borders.append(element)

            element.set(
                qn("w:val"),
                "single"
            )

            element.set(
                qn("w:sz"),
                size
            )

            element.set(
                qn("w:color"),
                color
            )


    def add_horizontal_line(paragraph, color="D9D9D9"):

        p = paragraph._p
        pPr = p.get_or_add_pPr()

        pBdr = OxmlElement("w:pBdr")

        bottom = OxmlElement("w:bottom")
        bottom.set(qn("w:val"), "single")
        bottom.set(qn("w:sz"), "4")
        bottom.set(qn("w:space"), "1")
        bottom.set(qn("w:color"), color)

        pBdr.append(bottom)
        pPr.append(pBdr)

    # =========================================================
    # RECURSIVE CONTENT RENDERER
    #
    # Everything is rendered into the SAME component cell.
    # No additional outer boxes are created.
    # =========================================================

    def render_content(
        content,
        cell,
        level=1
    ):

        items = list(content.items())

        for item_number, (key, value) in enumerate(
            items,
            start=1
        ):

            # =================================================
            # NESTED DICTIONARY
            # =================================================
            if isinstance(value, dict):

                # ---------------------------------------------
                # LEVEL 1 NESTED DICTIONARY
                #
                # e.g. "Required Process Steps"
                # ---------------------------------------------
                if level == 1:

                    p = cell.add_paragraph()

                    p.paragraph_format.space_before = Pt(8)
                    p.paragraph_format.space_after = Pt(5)

                    set_cell_shading_paragraph(
                        p,
                        "EAF2F8"
                    )

                    add_text(
                        p,
                        key.upper(),
                        size=10,
                        bold=True,
                        color="1F4E79"
                    )

                # ---------------------------------------------
                # DEEPER NESTED DICTIONARY
                #
                # e.g. "Business Requirements"
                # ---------------------------------------------
                else:

                    p = cell.add_paragraph()

                    p.paragraph_format.left_indent = Inches(
                        0.15 * (level - 1)
                    )

                    p.paragraph_format.space_before = Pt(6)
                    p.paragraph_format.space_after = Pt(2)

                    add_text(
                        p,
                        key,
                        size=10,
                        bold=True,
                        color="303030"
                    )

                # Recurse into same cell
                render_content(
                    value,
                    cell,
                    level + 1
                )

            # =================================================
            # LIST
            # =================================================
            elif isinstance(value, list):

                p = cell.add_paragraph()

                p.paragraph_format.space_before = Pt(5)
                p.paragraph_format.space_after = Pt(2)

                p.paragraph_format.left_indent = Inches(
                    0.15 * max(level - 1, 0)
                )

                add_text(
                    p,
                    key,
                    size=10,
                    bold=True,
                    color="1F4E79"
                )

                if value:

                    for list_item in value:

                        p = cell.add_paragraph(
                            style="List Bullet"
                        )

                        p.paragraph_format.left_indent = Inches(
                            0.2 * level
                        )

                        add_text(
                            p,
                            clean_value(list_item),
                            size=10
                        )

                else:

                    p = cell.add_paragraph()

                    p.paragraph_format.left_indent = Inches(
                        0.15 * level
                    )

                    add_text(
                        p,
                        "None Defined",
                        size=10,
                        color="808080"
                    )

            # =================================================
            # SCALAR
            # =================================================
            else:

                p = cell.add_paragraph()

                p.paragraph_format.left_indent = Inches(
                    0.15 * max(level - 1, 0)
                )

                p.paragraph_format.space_before = Pt(4)
                p.paragraph_format.space_after = Pt(1)

                add_text(
                    p,
                    key,
                    size=10,
                    bold=True,
                    color="1F4E79"
                )

                p = cell.add_paragraph()

                p.paragraph_format.left_indent = Inches(
                    0.15 * max(level - 1, 0)
                )

                p.paragraph_format.space_after = Pt(4)

                add_text(
                    p,
                    clean_value(value),
                    size=10,
                    color="404040"
                )

            # -------------------------------------------------
            # Light divider between entries
            # -------------------------------------------------
            if item_number < len(items):

                # Only use visible divider for deeper items
                if level >= 2:

                    p = cell.add_paragraph()

                    p.paragraph_format.space_before = Pt(1)
                    p.paragraph_format.space_after = Pt(1)

                    add_horizontal_line(
                        p,
                        color="E7E6E6"
                    )


    # =========================================================
    # PARAGRAPH SHADING
    # Used for second-level subsection headers
    # =========================================================

    def set_cell_shading_paragraph(
        paragraph,
        fill
    ):

        pPr = paragraph._p.get_or_add_pPr()

        shd = OxmlElement("w:shd")
        shd.set(qn("w:fill"), fill)

        pPr.append(shd)

    # =========================================================
    # FIRST LEVEL COMPONENTS
    # =========================================================

    items = list(data.items())

    for number, (
        component_name,
        component_value
    ) in enumerate(
        items,
        start=1
    ):

        # -----------------------------------------------------
        # ONE TABLE = ONE COMPONENT BOX
        # -----------------------------------------------------
        component_table = document.add_table(
            rows=2,
            cols=1
        )

        component_table.alignment = (
            WD_TABLE_ALIGNMENT.CENTER
        )

        component_table.autofit = True

        header_cell = component_table.cell(
            0,
            0
        )

        content_cell = component_table.cell(
            1,
            0
        )

        # -----------------------------------------------------
        # Outer borders
        # -----------------------------------------------------
        set_cell_border(
            header_cell,
            color="1F4E79",
            size="8"
        )

        set_cell_border(
            content_cell,
            color="BFBFBF",
            size="6"
        )

        # -----------------------------------------------------
        # Header
        # -----------------------------------------------------
        set_cell_shading(
            header_cell,
            "1F4E79"
        )

        set_cell_margins(
            header_cell,
            top=140,
            bottom=140,
            start=160,
            end=160
        )

        p = header_cell.paragraphs[0]

        add_text(
            p,
            f"{number}. {component_name}",
            size=14,
            bold=True,
            color="FFFFFF"
        )

        # -----------------------------------------------------
        # Component content cell
        # -----------------------------------------------------
        set_cell_margins(
            content_cell,
            top=100,
            bottom=120,
            start=160,
            end=160
        )

        # Remove the automatically created empty paragraph
        # visually by minimizing spacing
        first_p = content_cell.paragraphs[0]

        first_p.paragraph_format.space_before = Pt(0)
        first_p.paragraph_format.space_after = Pt(0)

        # -----------------------------------------------------
        # Render everything inside same component box
        # -----------------------------------------------------
        if isinstance(
            component_value,
            dict
        ):

            render_content(
                component_value,
                content_cell,
                level=1
            )

        elif isinstance(
            component_value,
            list
        ):

            for item in component_value:

                p = content_cell.add_paragraph(
                    style="List Bullet"
                )

                add_text(
                    p,
                    clean_value(item),
                    size=10
                )

        else:

            p = content_cell.add_paragraph()

            add_text(
                p,
                clean_value(component_value),
                size=10
            )

        # -----------------------------------------------------
        # Component separation
        # -----------------------------------------------------
        if number < len(items):

            if split_pages:

                document.add_page_break()

            else:

                p = document.add_paragraph()
                p.paragraph_format.space_after = Pt(8)

    # =========================================================
    # SAVE
    # =========================================================

    document.save(output_file)

def univariate_analysis(
    df,
    sparsity_threshold=0.90,
    skew_threshold=2,
    extreme_threshold=3,
    high_cardinality_threshold=0.50
):

    records = []

    for column in df.columns:

        s = df[column]
        numeric = pd.api.types.is_numeric_dtype(s)

        record = {
            'VARIABLE': column,
            'DTYPE': str(s.dtype),
            'COUNT': s.count(),
            'UNIQUE': s.nunique(dropna=True),
            'UNIQUE_PCT': s.nunique(dropna=True) / s.count()
                if s.count() > 0 else np.nan
        }

        if numeric:

            q01 = s.quantile(.01)
            q05 = s.quantile(.05)
            q25 = s.quantile(.25)
            q50 = s.quantile(.50)
            q75 = s.quantile(.75)
            q95 = s.quantile(.95)
            q99 = s.quantile(.99)

            iqr = q75 - q25

            non_zero = s[(s != 0) & s.notna()]

            record.update({

                # Central tendency
                'MEAN': s.mean(),
                'MEDIAN': q50,

                # Variation
                'STD': s.std(),
                'IQR': iqr,

                # Distribution
                'SKEW': s.skew(),

                # Range / Percentiles
                'MIN': s.min(),
                'P01': q01,
                'P05': q05,
                'Q1': q25,
                'Q3': q75,
                'P95': q95,
                'P99': q99,
                'MAX': s.max(),

                # Sparsity
                'ZERO_COUNT': s.eq(0).sum(),
                'ZERO_PCT': (s.eq(0).mean())*100,

                # Non-zero population
                'NON_ZERO_COUNT': len(non_zero),
                'NON_ZERO_PCT': (len(non_zero) / s.count())*100
                    if s.count() > 0 else np.nan,

                'NON_ZERO_MEDIAN': non_zero.median()
                    if len(non_zero) > 0 else np.nan,

                'NON_ZERO_STD': non_zero.std()
                    if len(non_zero) > 1 else np.nan,

                'NON_ZERO_SKEW': non_zero.skew()
                    if len(non_zero) > 2 else np.nan,

                # Potential extreme observations using IQR
                'EXTREME_LOW_COUNT': (
                    (s < (q25 - extreme_threshold * iqr)).sum()
                    if iqr > 0 else 0
                ),

                'EXTREME_HIGH_COUNT': (
                    (s > (q75 + extreme_threshold * iqr)).sum()
                    if iqr > 0 else 0
                )
            })

        records.append(record)

    result = pd.DataFrame(records)

    # --------------------------------------------------
    # Statistical Property Flags
    # --------------------------------------------------

    result['HIGH_SPARSITY'] = (
        result['ZERO_PCT'] >= sparsity_threshold
    ).astype(int)

    result['HIGH_SKEW'] = (
        result['SKEW'].abs() >= skew_threshold
    ).astype(int)

    result['NO_VARIATION'] = (
        result['STD'] == 0
    ).astype(int)

    result['EXTREME_VALUES'] = (
        (result['EXTREME_LOW_COUNT'] > 0) |
        (result['EXTREME_HIGH_COUNT'] > 0)
    ).astype(int)

    result['HIGH_CARDINALITY'] = (
        result['UNIQUE_PCT'] >= high_cardinality_threshold
    ).astype(int)

    # Number of statistical properties requiring attention
    assessment_columns = [
        'HIGH_SPARSITY',
        'HIGH_SKEW',
        'NO_VARIATION',
        'EXTREME_VALUES',
        'HIGH_CARDINALITY'
    ]

    result['ASSESSMENT_COUNT'] = (
        result[assessment_columns]
        .sum(axis=1)
    )
    
    d = pd.DataFrame(result[['HIGH_SPARSITY','HIGH_SKEW','NO_VARIATION','EXTREME_VALUES','HIGH_CARDINALITY']].sum(),columns=["Count"]).sort_values('Count',ascending=False)
    d['Percentage'] = round((d['Count']/d['Count'].sum())*100,2)
    gb = result[['HIGH_SPARSITY','HIGH_SKEW','NO_VARIATION','EXTREME_VALUES','HIGH_CARDINALITY']].groupby(['HIGH_SPARSITY','HIGH_SKEW','NO_VARIATION','EXTREME_VALUES','HIGH_CARDINALITY']).size().reset_index().rename(columns={0:'Count'}).sort_values('Count',ascending=False)
    gb['Percentage'] = round((gb['Count']/gb['Count'].sum())*100,2)
    
    univariate_assessment_dict = {}
    
    print("Summary DataFrame Results")
    visualize_dataframe_in_notebook(
        result,
        show_as_int=['EXTREME_LOW_COUNT','EXTREME_HIGH_COUNT','NON_ZERO_PCT'],
        show_as_percentage=['ZERO_PCT','UNIQUE_PCT'],
        show_as_number=['MEAN','MEDIAN','STD','IQR','SKEW','MIN','MAX','P01','P05','UNIQUE_PCT','NON_ZERO_PCT','NON_ZERO_MEDIAN','NON_ZERO_SKEW','NON_ZERO_STD','Q1','Q2','Q3','P95','P99']
    )
    
    print("Joint Column Distribution")
    visualize_dataframe_in_notebook(gb)
    
    print('Dictionary to Complete: {')
    for key in ['HIGH_SPARSITY','HIGH_SKEW','NO_VARIATION','EXTREME_VALUES','HIGH_CARDINALITY']:
        print(f"'{key}':There were {int(d.loc[key]['Count'])} Metrics which demonstrated High Skewness. INCLUDE ASSESSMENT")
    print('}')
    
    return {'univariate_analysis':result,'issue_freq_df':d,'issue_joint_freq_df':gb,'univariate_assessment_dict':univariate_assessment_dict}





def generate_summary_status(
    project_dict
):
    
    # Indicators to turn off Status Completed
    action_words = ['Create','Develop','Identify','Reconcile','Translate','Demonstrate','Analyze','Evaluate','List','Count']
    
    # Flags to denote the status of certain events
    
    assumption = [
        'Key Defined Assumptions',
        'Imptuation Notes',
        'Temporal Alignment'
    ]
    
    challenge = [
        'Concerns Meeting Expectations',    
        'Noted Constraints'
    ]
    
    deliverable = [
        'Finalized Problem Statement',
        'Agreed Deliverables',
        'Measures of Success',
        'Core Deliverable(s)'
    ]
    
    question = [
        'Key Outstanding Questions'
            ]

    requires_evidence_to_close_status = deliverable + question
    
    # Iterate through Dictioanry
    project_dict_item_list = []
    for key in project_dict.keys():
        for item in project_dict[key].keys():
            
            # Need to determine if Item in Dictionary is Str, List or Dict
            dict_record = project_dict[key][item]
            if isinstance(dict_record, str):
                project_dict_item_list.append([key,item,dict_record,""])
            elif isinstance(dict_record, list):
                for list_item in dict_record:
                    project_dict_item_list.append([key,item,list_item])
            elif isinstance(dict_record, dict):
                # Need to understand what type of object is in Dictionary.
                for list_item in dict_record.keys():
                    if isinstance(dict_record[list_item],list):
                        for q in dict_record[list_item]:
                            project_dict_item_list.append([key,item,q,list_item])
                    else:
                        project_dict_item_list.append([key,item,dict_record[list_item],list_item])                   
                                                       
    final_df = pd.DataFrame(project_dict_item_list,columns=['Process','Process Step','Comment','Sub Process'])
        
    final_df['first_word'] = final_df['Comment'].str.split().str[0]
    final_df['Status'] = np.where(
        (final_df['Comment'].str.len()>2)&
        (~final_df['first_word'].isin(action_words))&
        (~final_df['Process Step'].isin(requires_evidence_to_close_status))
        ,1,0)
    
    final_df.drop('first_word',axis=1,inplace=True)

    result = final_df.groupby('Process').agg(completed=('Status', 'sum'),steps=('Status', 'count'),).reset_index()
    result['completed_perc'] = result['completed']/result['steps']*100
    result['completed_perc'] = result['completed_perc'].round(2)
    
    display(result)
    
    condition = [
        final_df['Process Step'].isin(assumption),
        final_df['Process Step'].isin(challenge),
        final_df['Process Step'].isin(deliverable),
        final_df['Process Step'].isin(question)
    ]

    value = ['Assumption','Challenge','Deliverable','Question']
    
    final_df['Item_Classification'] = np.select(condition,value,"Not Defined")
    
    return final_df


def generate_summary_status_v0(project_dict):
    # Iterate through Dictioanry
    project_dict_item_list = []
    for key in project_dict.keys():
        for item in project_dict[key].keys():
            project_dict_item_list.append([key,item,project_dict[key][item]])
                
    final_df = pd.DataFrame(project_dict_item_list,columns=['Process','Process Step','Comment'])
    
    def comment_length(x):
        if isinstance(x, str):
            return len(x)

        elif isinstance(x, list):
            return sum(len(str(i)) for i in x)

        elif isinstance(x, dict):
            return sum(len(str(v)) for v in x.values())

        return 0

    final_df['Status'] = (final_df['Comment'].apply(comment_length) > 5).astype(int)
    
    result = final_df.groupby('Process').agg(completed=('Status', 'sum'),steps=('Status', 'count'),).reset_index()
    result['completed_perc'] = result['completed']/result['steps']*100
    result['completed_perc'] = result['completed_perc'].round(2)
    
    display(result)
    
    return final_df



def ml_validation_data_cleaning(df):


    records = []

    for column in df.columns:

        s = df[column]
        numeric = pd.api.types.is_numeric_dtype(s)

        records.append({
            'VARIABLE': column,
            'DTYPE': str(s.dtype),
            'RECORDS': len(s),
            'MISSING_COUNT': s.isna().sum(),
            'MISSING_PCT': s.isna().mean(),
            'UNIQUE_COUNT': s.nunique(dropna=True),
            'BLANK_COUNT': s.fillna('').astype(str).str.strip().eq('').sum() if not numeric else 0,
            'INFINITE_COUNT': np.isinf(s).sum() if numeric else 0,
            'CONSTANT_FLAG': int(s.nunique(dropna=True) <= 1),
            'ALL_MISSING_FLAG': int(s.isna().all())
        })

    temp_df = pd.DataFrame(records)
    temp_df['REVIEW_FLAG'] = ((temp_df['MISSING_COUNT'] > 0) |(temp_df['BLANK_COUNT'] > 0) |(temp_df['INFINITE_COUNT'] > 0) |(temp_df['CONSTANT_FLAG'] == 1) |(temp_df['ALL_MISSING_FLAG'] == 1)).astype(int)

    # Dataset assessment
    dataset_assessment = {
        'RECORD_COUNT': len(df),
        'COLUMN_COUNT': df.shape[1],
        'DUPLICATE_RECORDS': df.duplicated().sum(),
        'DUPLICATE_RECORD_PCT': df.duplicated().mean()
    }

    return temp_df, dataset_assessment


def pixelate_image(image_path, PixelSizeList=[10,50,75,100,125]):
    '''
    Function to take a .jpg file and Pixelate it, Developed for Playing a "Fun" Game.
    
    Parameters:
        image_path: Location of JPG File
        PixelSizeList: List of Pixelation Levels to Apply, 1 being a near replica of the image, 200 being a near unrecognizable generalist Blob.

    Returns:
        pix
    
    '''

    import cv2

    # Load the image
    image = cv2.imread(image_path)
    
    # Get the dimensions of the image
    height, width = image.shape[:2]
    
    for pixel_size in PixelSizeList:

        # Resize to a smaller version
        small_image = cv2.resize(image, (width // pixel_size, height // pixel_size), interpolation=cv2.INTER_LINEAR)

        # Resize back to original size (creates pixelation effect)
        pixelated_image = cv2.resize(small_image, (width, height), interpolation=cv2.INTER_NEAREST)

        # Save or display the pixelated image
        pixelated_path = f"pixelated_image_{pixel_size}.jpg"
        cv2.imwrite(pixelated_path, pixelated_image)
    
    print(f"Pixelated image saved at: {image_path}")
    
    return pixelated_path




def JupyterNotebookMarkdown(df,return_value=""):
    
    '''
    Function to Create a Markdown file from Process DF, which is a data frame of the structure, 
    Title,Header,Description
    
    Args:
        Dataframe( Must be of format, Title, Header, Description)
        return_value (str: "" or text):
            If Blank, will render text in HTML Format. 
            If text, then will return text for rendering in HTML Markdown
    
    Returns:
        Conditional on Return Value. Please read Args.
    
    
    '''
    
    try:
        df1 = df[['Title','Header','Description']]
    
    except:
        
        print('DataFrame does not meet structure requirement, which must include 3 Column: Title, Header, Description')
        return ''
    
    title= ""
    step_number = 1
    text = ""

    l2_bullet = '-'  # Level 2 Bullet
    l3_bullet = '*'  # Level 3 Bullet

    for index, row in df1.iterrows():
        # Ensure previous list is closed before starting a new title
        if title and title != row.iloc[0]:  
            text += "</ul>\n"  # Close the last unordered list before switching to a new title

        # If it's a new title, start a new section
        if title == "" or title != row.iloc[0]:
            text += f"<h4>{step_number}. {row.iloc[0]}</h4>\n<ul>\n"  # Reset indentation
            step_number += 1
            title = row.iloc[0]  # Store the new title

        # Add Level 2 content (Column 2)
        if isinstance(row.iloc[1], str) and row.iloc[1].strip():
            text += f"  <li>{row.iloc[1]}</li>\n"  # L2 starts here

            # Add Level 3 content (Column 3) only if it exists
            if isinstance(row.iloc[2], str) and row.iloc[2].strip():
                text += f"    <ul><li>{row.iloc[2]}</li></ul>\n"  # L3 indented under L2

    text += "</ul>\n"  # Close any remaining lists

    if return_value =="":# Display the formatted HTML output in Jupyter Notebook
        display(HTML(text))
        
    else:
        return text
    
def generate_summary_status(
    project_dict
):
    
    # Indicators to turn off Status Completed
    action_words = ['Create','Develop','Identify','Reconcile','Translate','Demonstrate','Analyze','Evaluate']
    
    # Flags to denote the status of certain events
    
    assumption = [
        'Key Defined Assumptions',
    ]
    
    challenge = [
        'Concerns Meeting Expectations',    
        'Noted Constraints'
    ]
    
    deliverable = [
        'Finalized Problem Statement',
        'Agreed Deliverables',
        'Measures of Success',
        'Core Deliverable(s)'
    ]
    
    question = [
        'Key Outstanding Questions',
        'Core Deliverables'
            ]

    requires_evidence_to_close_status = deliverable + question
    
    # Iterate through Dictioanry
    project_dict_item_list = []
    for key in project_dict.keys():
        for item in project_dict[key].keys():
            
            # Need to determine if Item in Dictionary is Str, List or Dict
            dict_record = project_dict[key][item]
            if isinstance(dict_record, str):
                project_dict_item_list.append([key,item,dict_record,""])
            elif isinstance(dict_record, list):
                for list_item in dict_record:
                    project_dict_item_list.append([key,item,list_item])
            elif isinstance(dict_record, dict):
                # Need to understand what type of object is in Dictionary.
                for list_item in dict_record.keys():
                    if isinstance(dict_record[list_item],list):
                        for q in dict_record[list_item]:
                            project_dict_item_list.append([key,item,q,list_item])
                    else:
                        project_dict_item_list.append([key,item,dict_record[list_item],list_item])                   
                                                       
    final_df = pd.DataFrame(project_dict_item_list,columns=['Process','Process Step','Comment','Sub Process'])
        
    final_df['first_word'] = final_df['Comment'].str.split().str[0]
    final_df['Status'] = np.where(
        (final_df['Comment'].str.len()>2)&
        (~final_df['first_word'].isin(action_words))&
        (~final_df['Process Step'].isin(requires_evidence_to_close_status))
        ,1,0)
    
    final_df.drop('first_word',axis=1,inplace=True)

    result = final_df.groupby('Process').agg(completed=('Status', 'sum'),steps=('Status', 'count'),).reset_index()
    result['completed_perc'] = result['completed']/result['steps']*100
    result['completed_perc'] = result['completed_perc'].round(2)
    
    display(result)
    
    condition = [
        final_df['Process Step'].isin(assumption),
        final_df['Process Step'].isin(challenge),
        final_df['Process Step'].isin(deliverable),
        final_df['Process Step'].isin(question)
    ]

    value = ['Assumption','Challenge','Deliverable','Question']
    
    final_df['Item_Classification'] = np.select(condition,value,"Not Defined")
    
    return final_df
def create_ml_dictionary_template(df):
    
    temp_df = df[
        (df['Process'].str.contains('Machine Learning Lifecycle'))&
        (df['Source']!='LVL2')&
        (df['Word']!='Definition')
    ]
    
    reference_dict = {}
    project_dict = {}
    
    for index,row in temp_df.iterrows():
        if row['Source']=='Knowledge Base':
            word = row['Word']
            definition = row['Definition'] 
            reference_dict[word] = {'Process Overview':definition}
            project_dict[word] = {}
        else:
            # Word Defined above. Use it for reference
            reference_dict[word][row['Word']] = row['Definition']
            project_dict[word][row['Word']] = ""

    return reference_dict,project_dict



def generate_summary_status(project_dict):
    # Iterate through Dictioanry
    project_dict_item_list = []
    for key in project_dict.keys():
        for item in project_dict[key].keys():
            project_dict_item_list.append([key,item,project_dict[key][item]])
                
    final_df = pd.DataFrame(project_dict_item_list,columns=['Process','Process Step','Comment'])
    
    def comment_length(x):
        if isinstance(x, str):
            return len(x)

        elif isinstance(x, list):
            return sum(len(str(i)) for i in x)

        elif isinstance(x, dict):
            return sum(len(str(v)) for v in x.values())

        return 0

    final_df['Status'] = (final_df['Comment'].apply(comment_length) > 5).astype(int)
    
    result = final_df.groupby('Process').agg(completed=('Status', 'sum'),steps=('Status', 'count'),).reset_index()
    result['completed_perc'] = result['completed']/result['steps']*100
    result['completed_perc'] = result['completed_perc'].round(2)
    
    display(result)
    
    return final_df





import pandas as pd
import numpy as np
import datetime
import random
import time
from IPython.display import Markdown,display

import sys
sys.path.append("/Users/derekdewald/Documents/Python/Github_Repo/d_py_functions")
from objects_automated import object_dict
from object_rendering import visualize_dataframe_in_notebook
from utility_functions import gpt_question

def sample_knowledge_test_single_df(
    base_df,
    pause=3,
    test_name='Concepts and Definitions'
):
    '''
    final_results_df = d_daily_test(definition_df,historical_df,wqs_df)

    '''
    base_df = base_df.copy()
    test_words = base_df['Word'].tolist() 
    new_words  = []
    score = []
  
    display(Markdown(f"## Time to Test your Knowledge on {test_name}!"))

    for word in test_words:
        temp_df = base_df[base_df['Word']==word]
        print(f'What is the definition and Classification of: {word}')
        time.sleep(pause)
        display(temp_df.reset_index(drop=True).T.to_dict()[0])
        if input('Did you correctly identify the word? If Yes. 1/0)')=='1':
            score.append(1)
        else:
            score.append(0)
    temp_df = pd.DataFrame(test_words,columns=['Word'])
    temp_df = temp_df.merge(base_df[['Word','Definition']].drop_duplicates('Word'),on='Word',how='left')    
    temp_df['Score'] = score
    temp_df['Date'] = datetime.datetime.now().strftime('%d-%b-%y')
    temp_df['Last Tested'] = datetime.datetime.now().strftime('%d-%b-%y')
    temp_df['Definition'] = np.where(temp_df['Definition'].isnull(),"",temp_df['Definition'])
    temp_df['Classification'] = test_name
    
    return temp_df



def test_previous_errors(
    max_correct=3,
    max_incorrect=5
    
):
    '''

    All Pull new dataset to avoid ____
    
    '''

    df = pd.read_excel('/Users/derekdewald/Documents/Python/Github_Repo/d_testing_folder/d_historical_test_results1.xlsx')
    def_df = pd.read_excel('/Users/derekdewald/Documents/Python/Github_Repo/Streamlit/Data/definition.xlsx')
    df = df.merge(def_df[['Word','Definition']].drop_duplicates('Word').rename(columns={'Definition':'Definition_'}),on='Word',how='left')
    df.drop_duplicates('Word',inplace=True)
    df['Definition'] = np.where(df['Definition_'].notnull(),df['Definition_'],df['Definition'])
    df = df[['Word','Definition','Score','Date','Last Tested','Classification']]
    df['Date'] = pd.to_datetime(df['Date'],errors='coerce').dt.date
    df['Last Tested'] = pd.to_datetime(df['Last Tested'],errors='coerce').dt.date
    print(df)
    
    display(Markdown(f"## Time to Test Your Recall. Show me what you've learnt"))

    tested_df = pd.DataFrame()
    for topic in df['Classification'].unique():
        correct  = 0
        attempts = 0
        temp_df = df[(df['Classification']== topic)&(df['Last Tested']<=(datetime.datetime.now()-datetime.timedelta(days=1)).date())].copy()

        while (correct <max_correct)&(attempts<max_incorrect)&(len(df)>0):
            display(Markdown(f"### Current Topic: {topic}, Attempts Remaining:{max_incorrect-attempts}, Correct: {correct}"))
            example = temp_df.sample(1)
            tested_df = pd.concat([tested_df,example])
            word = example['Word'].item()
            temp_df = temp_df[temp_df['Word']!=word].copy()
            definition_ = example['Definition'].item()
            print(f'What is the definition of {word}')
            print(f'{word}:\n{definition_}')
            if topic == 'Concepts and Definition':
                print(def_df[def_df['Word']==word].drop(['Word','Definition','Notes','Link','Image','Markdown Equation'],axis=1).iloc[0])
            try:
                val = int(input('Did you get it correct? If Yes, 1 else 0)'))
            except:
                val = 0
            if val==1:
                df['Score'] = np.where(df['Word']==word,val,df['Score'])
                df['Last Tested'] = np.where(df['Word']==word,datetime.datetime.now().date(),df['Last Tested'])
                correct += val
                display(Markdown(f"#### That is Correct!"))
            else:
                display(Markdown(f"#### That is incorrect!"))
            attempts +=1
        if correct>=2:
            display(Markdown(f"### Congratulations, you have finished your reivew of {topic}"))
        else:
            display(Markdown(f"### You have finished your reivew of {topic}"))

    visualize_dataframe_in_notebook(tested_df)
    df['Date'] = pd.to_datetime(df['Date'],errors='coerce').dt.date
    df['Last Tested'] = pd.to_datetime(df['Last Tested'],errors='coerce').dt.date
    df.to_excel('/Users/derekdewald/Documents/Python/Github_Repo/d_testing_folder/d_historical_test_results1.xlsx',index=False)


def add_word_quote(
    word,
    text,
    classification
):
    '''
    Definition:
        Function to add a new Word, Quote, Scripture, Proverb or Concept and Definition to Daily Test.
    Parameters:
        word(str): Word to be added.
        text(str): Definition of word
        classification(str): Classification of Type, choices include Word, Quote, Scripture, Proverb or Concept and Definition
    Returns:
        Nil (Adds new record to excel file)
    Date Created:
        05-Oct-26
    Date Last Modified:
        05-Oct-26
    Process:
        TBD
    Categorization:
        TBD
    Usage:
        add_word_quote(
            'Latent',
            'Present or existing but not currently visible, active, or apparent, although capable of becoming evident or developing in the future.',
            'Word'
        )
    Notes:
        None
    Required Functions:
        None
        

    
    '''
    if classification.lower()in ['word','quote','scripture','proverb','concepts and definition']:
        
        temp = pd.DataFrame([[
            word,
            text,
            0,
            datetime.datetime.now().strftime('%Y-%m-%d'),
            datetime.datetime.now().strftime('%Y-%m-%d'),
            classification.title()]],
            columns = ['Word','Definition','Score','Date','Last Tested','Classification'])
        
    else:
        print("Classification does not meet requirement")

    df = pd.read_excel('/Users/derekdewald/Documents/Python/Github_Repo/d_testing_folder/d_historical_test_results1.xlsx')
    df['Date'] = pd.to_datetime(df['Date'],errors='coerce').dt.date
    df['Last Tested'] = pd.to_datetime(df['Last Tested'],errors='coerce').dt.date

    final_df = pd.concat([df,temp])
    final_df.drop_duplicates('Word')


    file_name = f"d_historical_test_results_{datetime.datetime.now().strftime('%d-%b-%y')}"
    final_df.to_excel(f'/Users/derekdewald/Documents/Python/Github_Repo/d_testing_folder/archive/{file_name}.xlsx',index=False)
    final_df.to_excel('/Users/derekdewald/Documents/Python/Github_Repo/d_testing_folder/d_historical_test_results1.xlsx',index=False)
    return temp


import random 

def d_daily_test(
    words=5,
    sample=3,
    pause=1,
    exclude_processes=['AI Agents']
):
    '''
    Have a decision, do I merge in and count if its on historical then drop, or do I count if its coorect. If its not correct, then it should
    have the potential to be added on, and if I cant ger it correct. Have to be careful due to duplication, if there are multiple instances.
    
    
    '''
    # Download Data 
    historical_df = pd.read_excel('/Users/derekdewald/Documents/Python/Github_Repo/d_testing_folder/d_historical_test_results1.xlsx')
        
    definition_df = pd.read_csv(object_dict['csv_links']['python_object']['google_definition_csv'])
    definition_df.to_excel('/Users/derekdewald/Documents/Python/Github_Repo/Streamlit/Data/definition.xlsx',index=False)
    
    # Only Want to Include Words Not Related to a Process 
    definition_df = definition_df[definition_df['Word']!='Definition'].copy()
    def_df = definition_df.merge(historical_df[['Word','Score']].rename(columns={'Score':'HISTORICAL_SCORE'}),on='Word',how='left')
    def_df = def_df[
        (def_df['Word']!='Definition')&
        (~def_df['Categorization'].isin(['Process','Process Node']))&
        (def_df['HISTORICAL_SCORE'].isnull())
    ]

    wqs_df = pd.read_csv(object_dict['csv_links']['python_object']['google_word_quote'])
    wqs_df = wqs_df.merge(historical_df[['Word','Score']],on='Word',how='left')
    wqs_df = wqs_df[wqs_df['Score'].isnull()].copy()
    
    def_df = def_df[
        (def_df['Word']!='Definition')&
        (~def_df['Categorization'].isin(['Process','Process Node','Process Step']))&
        (def_df['Word']!='Taxonomy Definition')&
        (def_df['HISTORICAL_SCORE'].isnull())&
        (~def_df['Process'].isin(exclude_processes))
        ]

    # Start by testing More ML Words
    words_ = def_df['Word'].tolist()

    new_word_list = random.sample(words_, min(words,len(words_)))
    
    test_df = definition_df[definition_df['Word'].isin(new_word_list)].copy()

    results_df = sample_knowledge_test_single_df(test_df,pause=pause)

    # Select A Word, Quote, Scripture and Proverb.
    
    word_dict = {}
    word_dict['Word'] = wqs_df[wqs_df['Classification']=='Word'].sample(1)['Word'].item()
    word_dict['Quote'] = wqs_df[wqs_df['Classification']=='Quote'].sample(1)['Word'].item()
    word_dict['Scripture'] = wqs_df[wqs_df['Classification']=='Scripture'].sample(1)['Word'].item()
    word_dict['Proverb'] = wqs_df[wqs_df['Classification']=='Proverb'].sample(1)['Word'].item()
    
    word_list2 = list(word_dict.values())
    
    results_df1 = wqs_df[wqs_df['Word'].isin(word_list2)].drop_duplicates('Word')
    
    for word in word_list2:
        display(Markdown(f"#### {word}"))
        display(Markdown(f"#### {results_df1[results_df1['Word']==word]['Definition'].item()}"))
    
    results_df1['Score'] = 0
    results_df1['Date'] = datetime.datetime.now().strftime('%d-%b-%y')
    results_df1['Last Tested'] = datetime.datetime.now().strftime('%d-%b-%y')

    today_score = pd.concat([results_df,results_df1])
    display(Markdown(f"### Your Score today on New Items was: {100*(today_score['Score'].sum()/len(today_score)):,.2f}%"))
    
    final_results_df = pd.concat([historical_df,today_score])

    gpt_question(new_word_list)
    
    visualize_dataframe_in_notebook(today_score)
    
    final_results_df.to_excel('/Users/derekdewald/Documents/Python/Github_Repo/d_testing_folder/d_historical_test_results1.xlsx',index=False)
    final_results_df.to_excel(f"/Users/derekdewald/Documents/Python/Github_Repo/d_testing_folder/archive/d_historical_test_results_{datetime.datetime.now().strftime('%d-%b-%y')}.xlsx",index=False)   