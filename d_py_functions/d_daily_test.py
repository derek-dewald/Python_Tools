'''
module_word: d_daily_test
module_definition: Repo for functions related to Testing Aqcquired Knowledge.

'''

import pandas as pd
import numpy as np
import sys
import datetime 

sys.path.append("/Users/derekdewald/Documents/Python/Github_Repo/d_py_functions")


from IPython.display import Markdown,display,clear_output
from objects_automated import object_dict

from object_rendering import visualize_dataframe_in_notebook

# Import Once Because these Will Not Change 
df = pd.read_excel("/Users/derekdewald/Documents/Python/Github_Repo/d_testing_folder/daily_test_log.xlsx")
def_df = pd.read_excel("/Users/derekdewald/Documents/Python/Github_Repo/Streamlit/Data/definitions.xlsx")
word_df = pd.read_excel("/Users/derekdewald/Documents/Python/Github_Repo/Streamlit/Data/word_quote.xlsx")

def update_daily_test_defitions(
    df=pd.DataFrame(),
    def_df=pd.DataFrame(),
    word_df=pd.DataFrame(),
    return_value='df'
):
    '''
    Definition:
        Function to Update the Definitions included in Daily Test Log from Definitions, Word.
        Lopic includes ability to match both Word and Process.
        
    Parameters:
        df(dataframe): daily_test_log.xlsx
        def_df(dataframe): definitions.xlsx
        word(dataframe): word_quote.xlsx
    Returns:
        df
    Date Created:
        21-Dec-26
    Date Last Modified:
        21-Dec-26
    Process:
        TBD
    Categorization:
        TBD
    Usage:
        TBD
    Notes:
        None
    Required Functions:
        pandas
        /Users/derekdewald/Documents/Python/Github_Repo/d_testing_folder/daily_test_log.xlsx
        /Users/derekdewald/Documents/Python/Github_Repo/Streamlit/Data/definitions.xlsx
        /Users/derekdewald/Documents/Python/Github_Repo/Streamlit/Data/word_quote.xlsx
    
    '''

    if len(df)==0:
        df = pd.read_excel("/Users/derekdewald/Documents/Python/Github_Repo/d_testing_folder/daily_test_log.xlsx")

    try:
        df.drop('Definition',axis=1,inplace=True)
    except:
        pass

    df = df[df['Word'].notnull()].drop_duplicates('Word')
        
    if len(def_df)==0:    
        def_df = pd.read_excel("/Users/derekdewald/Documents/Python/Github_Repo/Streamlit/Data/definitions.xlsx")

    if len(word_df)==0:
        word_df = pd.read_excel("/Users/derekdewald/Documents/Python/Github_Repo/Streamlit/Data/word_quote.xlsx")

    def_ = def_df[['Word','Definition']].rename(columns={'Definition':"DEF1"})
    word_ = word_df[['Word','Definition']].rename(columns={'Definition':"DEF2"})
    def_2 = def_df[def_df['Categorization'].isin(['Taxonomy','Process','Topic'])][['Process','Definition']].rename(columns={'Process':"Word",'Definition':"DEF3"})

    temp = df.merge(def_,on='Word',how='left').merge(word_,on='Word',how='left').merge(def_2,on='Word',how='left')
    temp = temp.drop_duplicates('Word')
    temp['Definition'] = temp[['DEF1','DEF2','DEF3']].bfill(axis=1).iloc[:,0]
    
    df =  df.merge(temp[['Word','Definition']],on='Word',how='left').drop_duplicates("Word")

    if return_value=="df":
        return df
    else:
        df.to_excel("/Users/derekdewald/Documents/Python/Github_Repo/d_testing_folder/daily_test_log.xlsx",index=False)

def daily_test_add_manual_record(
    word_list,
    classification='Definition',
    file_location='/Users/derekdewald/Documents/Python/Github_Repo/d_testing_folder/daily_test_log.xlsx',
    date_dt=None,
    def_df=def_df,
    word_df=word_df,
):
    '''
    Definition:
        Function to Manually Add Records to Daily Test Log. Records can only be added 1 classification (Definition, Scripture, Quote, Psalm,Proverb) at a time.
    
    Parameters:
        word_list(list): List of Words to Add.
        classification(str): (Definition, Scripture, Quote, Psalm,Proverb)
        file_location(str): Location of Excel File
        def_df(df): Dataframe. "/Users/derekdewald/Documents/Python/Github_Repo/Streamlit/Data/definitions.xlsx"
        word_quote(df): DataFrame "/Users/derekdewald/Documents/Python/Github_Repo/Streamlit/Data/word_quote.xlsx"
        date_dt(datetime): Date Added
    Returns:
        TBD
    Date Created:
        21-Dec-26
    Date Last Modified:
        21-Dec-26
    Process:
        TBD
    Categorization:
        TBD
    Usage:
        daily_test_add_manual_record(['Tokenization','Attention','Information Gain','Motivated Reasoning'],date_dt=datetime.datetime(2026,12,13))
        daily_test_add_manual_record(['Latent'],'Word',date_dt=datetime.datetime(2026,12,13))
        daily_test_add_manual_record(['Forrester'],'Quote',date_dt=datetime.datetime(2026,12,13))
        daily_test_add_manual_record(['1 Corinthians 10:12:13'],'Scripture',date_dt=datetime.datetime(2026,12,13))
    
        daily_test_add_manual_record(['Geometric Mean','Harmonic Mean','Null Accuracy','Autoregressive'])
        daily_test_add_manual_record(['Canonical Question','Pontificate'],'Word')
        daily_test_add_manual_record(['Matthew 5:8'],'Scripture')
    Notes:
        None
    Required Functions:
        None


    '''
    
    def_df=def_df.copy()
    word_df=word_df.copy()
    
    if not date_dt:
        date_dt=datetime.datetime.now()
        
    date_dt = date_dt.strftime('%d-%b-%y')

    # Import Existing Tested Files
    df = pd.read_excel(file_location)
    
    df.drop('Definition',axis=1,inplace=True)
    
    # Iterate through Manual Words, first Testing if they are already included.
    for word in word_list:
        if word in df["Word"].tolist():
            print(f'{word} Already Included')
        else:
            temp_df = pd.DataFrame([[word,classification,date_dt,0]],columns=['Word','Classification','Date Added','Correct'])
            df = pd.concat([
                df,
                temp_df]).reset_index(drop=True)
            
    update_daily_test_defitions(df).to_excel(file_location,index=False)



def test_daily_knowledge(
    file_location='/Users/derekdewald/Documents/Python/Github_Repo/d_testing_folder/daily_test_log.xlsx',
    minimum_correct_records=100,
    correct_sample=5,
    order_=['Scripture','Psalm','Proverb','Definition','Word','Quote']
):
    
    '''

    Test Principles:
    1) Test Yesterday.
    2) Iterate through: Scripture, Pslam, Proverb, Definition, Word, Quote until I get bored or there is nothing left.
    
    '''

    df = pd.read_excel(file_location)

    today = datetime.datetime.now().strftime('%d-%b-%y')
    today_df = df[df['Date Added']==today]
    
    yesterday = (datetime.datetime.now() - datetime.timedelta(days=1)).strftime('%d-%b-%y')
    yesterday_df = df[(df['Date Added']==yesterday)&(df['Correct']==0)]

    ignore_words = today_df['Word'].tolist() + yesterday_df['Word'].tolist()

    if len(today_df)>0:
        display(Markdown('### Items from Today'))
        visualize_dataframe_in_notebook(today_df[['Word','Classification','Definition']])
        input('Start Test')
        clear_output()

    if len(yesterday_df)>0:
        display(Markdown('### Testing Items from Yesterday'))
        
        for _,row in yesterday_df.iterrows():
            word = row['Word']
            definition = row['Definition']
            display(Markdown(word))
            correct = input("Correct. 1/0")
            text = f"{word}: {definition}"
            display(Markdown(text))
            df['Correct'] = np.where(df['Word']==word,correct,df['Correct'])

    df.to_excel(file_location,index=False)

    #Create A Dictionary of Word Lists with which to iterate through to test words which aren't currently correct.
    #Not not include Today or Yesterday
    
    test_list_dict = {}

    test_df = df[(df['Correct']==0)&(~df['Word'].isin(ignore_words))].copy()

    for word in order_:
        test_list_dict[word] = test_df[test_df['Classification']==word]['Word'].to_list()
    
    continue_testing = True
    while continue_testing:
        for word in order_:
            print(test_list_dict)
            temp_list = test_list_dict[word]
            if len(temp_list)>0:
                selected = np.random.choice(temp_list)
                word,classification,date_added,correct,definition = df[df['Word']==selected].values.flatten().tolist()
                display(Markdown(word))
                correct = input("Correct. 1/0")
                text = f"{word}: {definition}"
                display(Markdown(text))
                df['Correct'] = np.where(df['Word']==word,correct,df['Correct'])
            continue_ = input('Would You Like to Continue 1/0')
            if continue_=='0':
                continue_testing = False
                break
            else:
                clear_output()
                if len(temp_list)>0:
                    test_list_dict[word] = temp_list.remove(word)

    df.to_excel(file_location,index=False)
    
    return df




# def test_daily_knowledge(
#     file_location='/Users/derekdewald/Documents/Python/Github_Repo/d_testing_folder/daily_test_log.xlsx',
#     minimum_correct_records=100,
#     correct_sample=5
# ):
    
#     '''

#     Test Principles:
#     1) I will test Everything that is not Correct (which wasn't added Today).
#     2) I will test Everything from Yesterday. Regardless
#     3) I will randomly test 5 Correct Records.
    
#     '''

#     df = pd.read_excel(file_location)
    
    
#     condition = [
#         df['Date Added']==datetime.datetime.now().strftime('%d-%b-%y'),
#         df['Date Added']== (datetime.datetime.now()-datetime.timedelta(days=1)).strftime('%d-%b-%y'),
#         df['Correct']==0,
        
#     ]

#     value = [
#         -1,
#         1,
#         2,
#     ]

#     df['Test'] = np.select(condition,value,0)

#     today_df = df[df['Test']==-1]
#     yesterday_df = df[df['Test']==1]
#     not_correct_df = df[df['Test']==2]
#     random = df[df['Test']==0]
    
#     df.drop('Test',axis=1,inplace=True)
    
#     text = f"""
# Total Items from Today: {len(today_df)}<br>
# Total Items from Yesterday: {len(yesterday_df)}<br>
# Total Items Not Correct: {len(not_correct_df)}
#     """

#     display(Markdown(text))
    
#     display(Markdown('### Items from Today'))
#     visualize_dataframe_in_notebook(today_df[['Word','Classification','Definition']])
#     input('Start Test')
#     clear_output()

#     if len(yesterday_df)>0:
#         display(Markdown('### Testing Items from Yesterday'))
        
#         for _,row in yesterday_df.iterrows():
#             word = row['Word']
#             definition = row['Definition']
#             display(Markdown(word))
#             correct = input("Correct. 1/0")
#             text = f"{word}: {definition}"
#             display(Markdown(text))
#             df['Correct'] = np.where(df['Word']==word,correct,df['Correct'])

#     if len(not_correct_df)>0:
#         display(Markdown('### Testing Items Which are Not Correct'))
#         for _,row in not_correct_df.iterrows():
#             word = row['Word']
#             definition = row['Definition']
#             display(Markdown(word))
#             correct = input("Correct. 1/0")
#             text = f"{word}: {definition}"
#             display(Markdown(text))    
#             df['Correct'] = np.where(df['Word']==word,correct,df['Correct'])
        
#     if len(random)>minimum_correct_records:
#         random = random.sample(correct_sample)
#         display(Markdown('### Testing Random Correct Examples'))
#         for _,row in random.iterrows():
#             word = row['Word']
#             definition = row['Definition']
#             display(Markdown(word))
#             correct = input("Correct. 1/0")
#             text = f"{word}: {definition}"
#             display(Markdown(text))
#             df['Correct'] = np.where(df['Word']==word,correct,df['Correct'])

#     df.to_excel(file_location,index=False)