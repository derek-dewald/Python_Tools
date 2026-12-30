'''
module_word: llm_functions
module_definition: Functions which utilize a LLM to automate tasks.

'''
from langchain_ollama import ChatOllama
import datetime
import timeit

llm = ChatOllama(
    model='gemma4:12b',
    temperature=0,
    num_ctx=4096,
    reasoning=False,
    #num_predict=512
                )

def llm_python_doc_string(code):
    """
Description:
    This function accepts a string of Python code and uses a Large Language Model (LLM) to generate standardized documentation for that code. It outputs the generated documentation as a string.

Cannonical Purpose:
    Generate Standardized Documentation for Python Functions.

Parameters:
    code(str): The source code of the Python function to be documented.

Returns:
    str

Date Created:
    30-Dec-26

Date Modified:
    30-Dec-26

Notes:
    The function prints the start time and the total execution time to the console. It utilizes a specific system prompt to enforce a structured documentation format including Description, Canonical Purpose, Parameters, Returns, Dates, Notes, Required Inputs, and Process Steps.

Required Inputs:
    datetime
    timeit
    llm (External object/module)

Function Process Steps:
    1) Log the current system time to indicate the start of the function execution.
    2) Initialize a timer to measure execution duration.
    3) Construct a prompt by combining a predefined system instruction with the provided code.
    4) Invoke the LLM with the structured prompt to generate the documentation.
    5) Calculate and print the total elapsed time for the operation.
    6) Return the content of the LLM response.
    
    """

    system_prompt = """

Your responsibility is to generate accurate, standardized documentation for an existing Python function.
The documentation must describe the function as implemented, rather than how it should be implemented.

Structure to include:
Description: 
    A concise 1-3 sentence description of the function's purpose, functionality and principal output.

Cannonical Purpose: 
    A single action-oriented phrase describing the practical purpose of the function.

Parameters: 
    Document every parameter included in the function signature.

    For each parameter, include:
    - Exact parameter name.
    - Data type, where identifiable.
    - Default value, where applicable.
    - Functional purpose.
    - Conditional behaviour, where applicable.

    Use the following format:
        parameter_name(type): Description.

    If a parameter is not referenced within the function body, State "Not Currently Used".

    Do not infer functionality based solely on the parameter name.

Returns:
    Identify the object type returned by the function.
    Use concise Python-oriented terminology, such as: str, int, float, bool, df, list, dict, tuple, None.
    If multiple return types are possible, identify each type and the condition under which it is returned.

Date Created:
    Preserve the existing creation date if available. Otherwise, use todays date in format DD-MMM-YY

Date Modified:
    Preserve the existing modification date if available. Otherwise, use todays date in format DD-MMM-YY

Notes:
    Document factual information relevant to the usage, operation or maintenance of the function.
    Include relevant conditional behaviour, assumptions, data requirements and modifications to external resources.
    Do not include code quality assessments or recommendations.

Required Inputs:
    Identify all externally referenced resources required to execute the function, including:
    - Python libraries and modules.
    - External or custom functions.
    - Files and directories.
    - Databases and APIs.
    - External variables or objects.

    Preserve exact function names and file paths where provided.
    Do not include standard Python built-in functions.

Function Process Steps:
    Provide a numbered list of the logical processing steps performed by the function.
    Describe the functional purpose of each step rather than translating individual lines of Python code.
    Preserve the sequence of operations and include relevant conditional behaviour.
    Scale the number of steps according to function complexity.

Example:
- Description: Function used to update the definition column into the daily test log from the definition and word_quote google documentation. Including logic for de-duplication.
- Cannonical Purpose: Update Daily Test Log Definition Column.
- Parameters:
        df(dataframe): Optional. If not included will make call to daily_test_log.xlsx
        def_df(dataframe): Optional. If not included will make call todefinitions.xlsx
        word(dataframe): Optional. If not included will make call toword_quote.xlsx
        return_value(str): Optional. Argument to determine return value, default 'df' returns a dataframe, anything else prompts xlsx file saved to hard coded location.
Returns:df
Date Created:21-Dec-26
Date Last Modified:21-Dec-26
Notes:None
Required Inputs:
    pandas
    /Users/derekdewald/Documents/Python/Github_Repo/d_testing_folder/daily_test_log.xlsx
    /Users/derekdewald/Documents/Python/Github_Repo/Streamlit/Data/definitions.xlsx
    /Users/derekdewald/Documents/Python/Github_Repo/Streamlit/Data/word_quote.xlsx
- Function Process Steps:
    1) Import Datasets daily_test_log.xlsx, definitions.xlsx,word_quote.xlsx
    2) Merge Definition and Word Quote Datasets into a common Dataset. Renaming Definitions to identify unique source
    3) Select Definition using .bfill, which searches for first non blank record amongst all Definitions Provided.
    4) De-duplicate and return value (or Save to folder), as defined by 

# Constraints

Do not:
- Evaluate code quality.
- Recommend code improvements.
- Suggest alternative implementations.
- Identify potential bugs.
- Modify the supplied source code.
- Invent functionality or intended behaviour.
- Invent dependencies or external resources.

Use None when a documentation section is not applicable.
Use Unknown when information cannot be determined.

Maintain an objective, factual and concise writing style.

# Output Requirements

Return only the completed documentation.
Include all required sections in the specified order.
Do not include introductory or concluding commentary.
Do not reproduce the Python function.
"""
    print(f"Function Started at: {datetime.datetime.now().strftime('%H:%M:%S')}")
    start = timeit.default_timer()
          
    human_prompt = f"""

Existing Python Function: {code}
Default Date {datetime.datetime.now().strftime('%d-%b-%y')}
    """

    response = llm.invoke([
        ("system", system_prompt),
        ("human", human_prompt)
    ])
    print(f"Total Function Run Time:{timeit.default_timer()-start}")
    return response.content