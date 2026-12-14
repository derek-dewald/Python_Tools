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

# Import Once Because these Will Not Change 
def_df = pd.read_excel('/Users/derekdewald/Documents/Python/Github_Repo/Streamlit/Data/definitions.xlsx')
word_quote_df = pd.read_csv(object_dict['csv_links']['python_object']['google_word_quote'])

def daily_test_add_manual_record(
    word_list,
    classification='Definition',
    file_location='/Users/derekdewald/Documents/Python/Github_Repo/d_testing_folder/daily_test_log.xlsx',
    def_df=def_df,
    word_quote_df=word_quote_df,
    date_dt=None
):
    '''
    daily_test_add_manual_record(['Tokenization','Attention','Information Gain','Motivated Reasoning'],date_dt=datetime.datetime(2026,12,13))
    daily_test_add_manual_record(['Latent'],'Word',date_dt=datetime.datetime(2026,12,13))
    daily_test_add_manual_record(['Forrester'],'Quote',date_dt=datetime.datetime(2026,12,13))
    daily_test_add_manual_record(['1 Corinthians 10:12:13'],'Scripture',date_dt=datetime.datetime(2026,12,13))

    daily_test_add_manual_record(['Geometric Mean','Harmonic Mean','Null Accuracy','Autoregressive'])
    daily_test_add_manual_record(['Canonical Question','Pontificate'],'Word')
    daily_test_add_manual_record(['Matthew 5:8'],'Scripture')

    '''
    def_df=def_df.copy()
    word_quote_df=word_quote_df.copy()
    
    if not date_dt:
        date_dt=datetime.datetime.now()
        
    date_dt = date_dt.strftime('%d-%b-%y')

    # Import Existing Tested Files
    df = pd.read_excel(file_location)
    df.drop('Definition',axis=1,inplace=True)
    d

    # Iterate through Manual Words, first Testing if they are already included.
    for word in word_list:
        if word in df["Word"].tolist():
            print(f'{word} Already Included')
        else:
            temp_df = pd.DataFrame([[word,classification,date_dt,0]],columns=['Word','Classification','Date Added','Correct'])
            df = pd.concat([
                df,
                temp_df])

    # Import Definition DF and Words/Quote Dataframe
    def_df = def_df[['Word','Definition']]
    def_df['Classification'] = 'Definition'
    
    # Create a Single Dataframe which I can merge in
    temp_ = pd.concat([word_quote_df,def_df])
    temp_.drop_duplicates(['Classification','Word'],inplace=True)    

    df = df.merge(temp_[['Word','Classification','Definition']],on=['Word','Classification'],how='left')
    
    df.to_excel(file_location,index=False)

    return df    

def daily_test_automated_add_records(
    new_records_dict=None,
    def_df=def_df,
    word_quote_df=word_quote_df
):
    if not new_records_dict:
        new_records_dict = {'Definition':5,'Scripture':1,'Word':1,'Quote':1,'Proverb':1,'Psalm':1}


    df = pd.read_excel(file_location)


    word_quote_df = word_quote_df.copy()
    
    def_df = def_df[['Word','Definition']].copy()
    def_df['Classification'] = 'Definition'
    
    # Create a Single Dataframe which I can merge in
    temp_ = pd.concat([word_quote_df,def_df])
    temp_.drop_duplicates(['Classification','Word'],inplace=True)   

    temp_ = temp_.merge(df[['Classification','Word']],on=['Classification','Word'],how='left',indicator=True)
    not_included_df = temp_[temp_['_merge']!='both']

    new_df = pd.DataFrame()
    
    for key,value in new_records_dict.items():
        q = not_included_df[not_included_df['Classification']==key].sample(value)
        new_df = pd.concat([new_df,q.drop('_merge',axis=1)])

    new_df['Date Added'] = datetime.datetime.now().strftime('%d-%b-%y')
    new_df['Correct'] = 0
    
    pd.concat([df,new_df]).to_excel(file_location,index=False)

    return df




def test_daily_knowledge(
    file_location='/Users/derekdewald/Documents/Python/Github_Repo/d_testing_folder/daily_test_log.xlsx',
    minimum_correct_records=100,
    correct_sample=5
):
    
    '''

    Test Principles:
    1) I will test Everything that is not Correct (which wasn't added Today).
    2) I will test Everything from Yesterday. Regardless
    3) I will randomly test 5 Correct Records.
    
    '''

    df = pd.read_excel(file_location)
    
    
    condition = [
        df['Date Added']==datetime.datetime.now().strftime('%d-%b-%y'),
        df['Date Added']== (datetime.datetime.now()-datetime.timedelta(days=1)).strftime('%d-%b-%y'),
        df['Correct']==0,
        
    ]

    value = [
        -1,
        1,
        2,
    ]

    df['Test'] = np.select(condition,value,0)

    today_df = df[df['Test']==-1]
    yesterday_df = df[df['Test']==1]
    not_correct_df = df[df['Test']==2]
    random = df[df['Test']==0]
    
    df.drop('Test',axis=1,inplace=True)
    
    text = f"""
Total Items from Today: {len(today_df)}<br>
Total Items from Yesterday: {len(yesterday_df)}<br>
Total Items Not Correct: {len(not_correct_df)}
    """

    display(Markdown(text))
    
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

    if len(not_correct_df)>0:
        display(Markdown('### Testing Items Which are Not Correct'))
        for _,row in not_correct_df.iterrows():
            word = row['Word']
            definition = row['Definition']
            display(Markdown(word))
            correct = input("Correct. 1/0")
            text = f"{word}: {definition}"
            display(Markdown(text))    
            df['Correct'] = np.where(df['Word']==word,correct,df['Correct'])
        
    if len(random)>minimum_correct_records:
        random = random.sample(correct_sample)
        display(Markdown('### Testing Random Correct Examples'))
        for _,row in random.iterrows():
            word = row['Word']
            definition = row['Definition']
            display(Markdown(word))
            correct = input("Correct. 1/0")
            text = f"{word}: {definition}"
            display(Markdown(text))
            df['Correct'] = np.where(df['Word']==word,correct,df['Correct'])

    df.to_excel(file_location,index=False)