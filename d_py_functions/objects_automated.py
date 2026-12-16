

'''
module_word: objects_automated
module_definition: Created to serve as a repository for automatically created lists, dictionaries and strings from Google Notes, Dictionaries and other sources as appropriate.  File is created by _____. Whenever run it is automatically overwriden
    
'''
object_dict = {}

object_dict['csv_links'] = {
    'Process':"CSV Links",
    'Categorization':'Reference Dictionary',
    'Word':"CSV Links",
    'Definition':"Dictionary of Links to Google Sheet, Git Hub and other pertinent datasource",
    'publish':0,
    'python_object':{'google_definition_csv': 'https://docs.google.com/spreadsheets/d/e/2PACX-1vQq1-3cTas8DCWBa2NKYhVFXpl8kLaFDohg0zMfNTAU_Fiw6aIFLWfA5zRem4eSaGPa7UiQvkz05loW/pub?output=csv', 'google_notes_csv': 'https://docs.google.com/spreadsheets/d/e/2PACX-1vSQF2lNc4WPeTRQ_VzWPkqSZp4RODFkbap8AqmolWp5bKoMaslP2oRVVG21x2POu_JcbF1tGRcBgodu/pub?output=csv', 'google_word_quote': 'https://docs.google.com/spreadsheets/d/e/2PACX-1vTjXiFjpGgyqWDg9RImj1HR_BeriXs4c5-NSJVwQFn2eRKksitY46oJT0GvVX366LO-m1GM8znXDcBp/pub?gid=1124388688&single=true&output=csv', 'google_daily_activities': 'https://docs.google.com/spreadsheets/d/e/2PACX-1vTjXiFjpGgyqWDg9RImj1HR_BeriXs4c5-NSJVwQFn2eRKksitY46oJT0GvVX366LO-m1GM8znXDcBp/pub?gid=472900611&single=true&output=csv', 'technical_notes': 'https://docs.google.com/spreadsheets/d/e/2PACX-1vSnwd-zccEOQbpNWdItUG0qXND5rPVFbowZINjugi15TdWgqiy3A8eMRhbmSMBiRhHt1Qsry3E8tKY8/pub?output=csv', 'd_links': 'https://docs.google.com/spreadsheets/d/e/2PACX-1vTjXiFjpGgyqWDg9RImj1HR_BeriXs4c5-NSJVwQFn2eRKksitY46oJT0GvVX366LO-m1GM8znXDcBp/pub?gid=469651051&single=true&output=csv', 'function_list_url': 'https://raw.githubusercontent.com/derek-dewald/Python_Tools/main/Streamlit/DataDictionary/python_function_list.csv', 'parameter_list_url': 'https://raw.githubusercontent.com/derek-dewald/Python_Tools/main/Streamlit/DataDictionary/python_function_parameters.csv', 'folder_toc_url': 'https://raw.githubusercontent.com/derek-dewald/Python_Tools/main/Streamlit/DataDictionary/folder_listing.csv', 'd_knowledge_base_url': 'https://raw.githubusercontent.com/derek-dewald/Python_Tools/main/Streamlit/Data/knowledge_base.xlsx', 'process_cl': 'https://raw.githubusercontent.com/derek-dewald/Python_Tools/main/Data/d_knowledge_process_checklist.csv', 'SKlearn Model Parameters': 'https://docs.google.com/spreadsheets/d/e/2PACX-1vSnzcSYTXm2jl9GXvrNaH3b3TPbNufGJwRTMeJ8Ckhse_r9CWGjlXWlUfyGTwcnoXqT7ZLLyBAk2rKO/pub?gid=175044227&single=true&output=csv', 'Sklearn Models': 'https://docs.google.com/spreadsheets/d/e/2PACX-1vToNab_ADzmxRZkg4bJ5wOwLZcrdwNYrxwWBETdGlfGSoUpnyy799EpbYqDqnwyKs2bEyJHUu58SX8Q/pub?gid=1125524518&single=true&output=csv'}
        }
        
object_dict['url_links'] = {
    'Process':"URL Links",
    'Categorization':'Reference Dictionary',
    'Word':"URL Links",
    'Definition':"Dictionary of Links to Google Sheet, Git Hub and other pertinent datasource",
    'publish':0,
    'python_object':{'google_definition_csv': 'https://docs.google.com/spreadsheets/d/1tZ-_5Vv99_bm9CCEdDDN0KkmsFNcjWeKM86237yrCTQ/edit?gid=0#gid=0', 'google_notes_csv': 'https://docs.google.com/spreadsheets/d/1jddkkF5IWRr_eV1hTjB-T_IlmGJ-GpizYgeMgZQQxb4/edit?gid=0#gid=0', 'technical_notes': 'https://docs.google.com/spreadsheets/d/1FpYYq4LN6AZBaNRhnj1f76YNvnG-hTco40wJ1PUugto/edit?gid=0#gid=0', 'd_links': 'https://docs.google.com/spreadsheets/d/14CtNmNIajcY1mlEkRWw4ka93MQYGs2wN-kvL5qhvQX0/edit?gid=469651051#gid=469651051', 'Job Search': 'https://docs.google.com/spreadsheets/d/1sMdgmp80DXDojDl6uYS6INdoJxVDbhIwpwCtpxBjHVg/edit?gid=668067090#gid=668067090', 'OurWorldData': 'www.ourworlddata.org', 'KaggelDatasets': 'https://www.kaggle.com/datasets', 'StLouisFed': 'https://fred.stlouisfed.org', 'GoggleResearch': 'https://datasetsearch.research.google.com', 'UCI': 'https://archive.ics.uci.edu', 'AWS': 'https://registry.opendata.aws/', 'AWSDataExchange': 'https://aws.amazon.com/data-exchange/', 'AWSPublicData': 'https://aws.amazon.com/public-datasets/', 'SKlearn Model Parameters': 'https://docs.google.com/spreadsheets/d/1GhIiuEMY-A-SNtQOj5Z24wARLVGvEd10qVT3MpGtj2Y/edit?gid=175044227#gid=175044227', 'TensorFlow Playground': 'https://playground.tensorflow.org/', 'SQL Cheatsheet': 'https://raw.githubusercontent.com/derek-dewald/d_functions/main/images/SQL_Cheatsheet.png'}
        }

object_dict['python_string_documentation'] = {
    'Process':"D Organization",
    'Categorization':'Taxonomy',
    'Word':"Python String Documentation",
    'Definition':"Python List of Categories (in order) supporting the prevailing required Python String Documentation Taxonomy",
    'publish':0,
    'python_object':['Definition', 'Parameters', 'Returns', 'Date Created', 'Date Last Modified', 'Process', 'Categorization', 'Usage', 'Notes', 'Required Functions']
        }

object_dict['Machine Learning Ontology'] = {
    'Process':"Machine Learning Ontology",
    'Categorization':'Taxonomy',
    'Word':"ML Model Taxonomy",
    'Definition':"'A structured knowledge framework designed to support the learning, communication, and practical application of machine learning concepts, from foundational theory to real-world implementation. As the field continues to evolve in both scope and complexity, a clear and consistent framework is essential for organizing concepts, distinguishing related ideas, and translating theory into practice. Founded on three core principles (Ontological,Pedagogical,Epistemological), the framework is organized into four complementary classification dimensions: Computational Object Type, Computational Method, Computational Task, and Learning Paradigm. Each dimension describes a distinct characteristic of a computational object, enabling concepts to be classified, compared, and related across multiple perspectives. Together, these dimensions provide a consistent foundation for understanding, organizing, communicating, and applying machine learning knowledge.'",
    'publish':0,
    'python_object':['Computational Object Type', 'Computational Method', 'Computational Task', 'Learning Paradigm']
        }

object_dict['computational_object_type'] = {
    'Process':"Machine Learning Ontology",
    'Categorization':'Taxonomy',
    'Word':"Computational Object Type",
    'Definition':"'Describes the fundamental nature and structural or functional form of a mathematical, statistical, or computational object. It distinguishes between models, algorithms, techniques, functions, transformations, measures, architectures, metrics, and methods based on what the object fundamentally represents. Computational Object Type is independent of the computational mechanisms employed, the tasks performed, the learning paradigms utilized, and the roles served within the machine learning lifecycle. Classifying Computational Object Types provides a consistent framework for organizing and distinguishing the different computational constructs used within machine learning, artificial intelligence, and statistical analysis.\n\nCanonical Question: What fundamentally is this computational object?'",
    'publish':0,
    'python_object':['Algorithm', 'Architecture', 'Distribution', 'Framework', 'Function', 'Measure', 'Method', 'Metric', 'Model', 'Operator', 'Taxonomy Definition', 'Technique', 'Transformation']
        }

object_dict['learning_paradigm'] = {
    'Process':"Machine Learning Ontology",
    'Categorization':'Taxonomy',
    'Word':"Learning Paradigm",
    'Definition':"'Describes the fundamental approach through which a computational object acquires knowledge, identifies patterns, or develops capabilities from available information, experience, or feedback. It distinguishes learning approaches according to the nature, availability, and source of the information or feedback used to guide the learning process. Unlike Computational Method, which describes how computations are performed, and Computational Task, which describes what is intended to be accomplished, Learning Paradigm describes how learning occurs. A computational object may support multiple learning paradigms, particularly when different approaches are employed across successive stages of model development and training. Classifying learning paradigms provides a consistent framework for understanding, comparing, and selecting approaches to machine learning based on their underlying learning requirements.\n\nCanonical Question: How does the computational object learn from available information, experience, or feedback?'",
    'publish':0,
    'python_object':['Not Applicable', 'Reinforcement Learning', 'Self-Supervised Learning', 'Semi-Supervised Learning', 'Supervised Learning', 'Taxonomy Definition', 'Unsupervised Learning']
        }

object_dict['computational_method'] = {
    'Process':"Machine Learning Ontology",
    'Categorization':'Taxonomy',
    'Word':"Computational Method",
    'Definition':"'Describes the underlying mathematical, statistical, or algorithmic mechanisms through which a computational object processes information, performs calculations, identifies relationships, or generates outputs. It distinguishes computational objects according to how computations are performed rather than what they are intended to accomplish. A computational object may incorporate multiple computational methods, while the same computational method may support multiple computational tasks, learning paradigms, and lifecycle roles. Classifying computational methods provides a consistent framework for understanding, comparing, and communicating the fundamental mechanisms underlying machine learning and related computational activities.\n\nCanonical Question: How does the computational object perform its underlying computations?'",
    'publish':0,
    'python_object':['Adversarial Methods', 'Arithmetic Methods', 'Attention-Based Methods', 'Bayesian Methods', 'Centroid-Based Methods', 'Contrastive Methods', 'Convolution-Based Methods', 'Deep Neural Network Methods', 'Density-Based Methods', 'Distance-Based Methods', 'Dynamic Programming Methods', 'Embedding Methods', 'Encoder–Decoder Methods', 'Ensemble Methods', 'Evolutionary Methods', 'Frequency-Based Methods', 'Gradient-Based Methods', 'Graph-Based Methods', 'Hierarchical Methods', 'Independent Component Methods', 'Information-Theoretic Methods', 'Instance-Based Methods', 'Interpolation Methods', 'Kernel-Based Methods', 'Latent Variable Methods', 'Linear Methods', 'Logical Methods', 'Manifold-Based Methods', 'Markov-Based Methods', 'Matrix Decomposition Methods', 'Matrix Factorization Methods', 'Meta-Modelling Methods', 'Nearest Neighbor Methods', 'Neural Network Methods', 'Numerical Approximation Methods', 'Optimization Methods', 'Policy-Based Methods', 'Probabilistic Methods', 'Recurrence-Based Methods', 'Regularization Methods', 'Rule-Based Methods', 'Sampling Methods', 'Search Methods', 'Similarity-Based Methods', 'Simulation Methods', 'Statistical Methods', 'Taxonomy Definition', 'Transformation-Based Methods', 'Tree-Based Methods', 'Value-Based Methods']
        }

object_dict['computational_domain'] = {
    'Process':"Machine Learning Ontology",
    'Categorization':'Taxonomy',
    'Word':"Computational Domain",
    'Definition':"'Describes a broader area of computational knowledge characterized by related concepts, principles, methods, tasks, and applications. It provides a structured approach to organizing subject matter that extends beyond individual computational objects or mechanisms. Unlike Computational Method and Computational Task, which classify objects according to how they operate and what they accomplish, Computational Domain establishes the broader subject area to which knowledge belongs. A computational domain may encompass multiple computational methods, tasks, learning paradigms, and supporting concepts. Classifying computational knowledge into domains facilitates learning, navigation, communication, and the discovery of relationships between related concepts.\n\nCanonical Question: To which broader area of computational knowledge does this concept belong?'",
    'publish':0,
    'python_object':['Artificial Intelligence', 'Causal Inference', 'Computer Vision', 'Explainable AI', 'Generative AI', 'Graph Learning', 'Information Theory', 'Large Language Models', 'Multimodal Learning', 'Natural Language Processing', 'Neural Networks', 'Numerical Computing', 'Optimization Theory', 'Probabilistic Modelling', 'Probability Theory', 'Prompt Engineering', 'Recommender Systems', 'Reinforcement Learning', 'Statistical Learning', 'Taxonomy Definition', 'Time Series Analysis']
        }

object_dict['computational_task'] = {
    'Process':"Machine Learning Ontology",
    'Categorization':'Taxonomy',
    'Word':"Computational Task",
    'Definition':"'Describes the specific task or function that a computational object is designed or applied to accomplish. It distinguishes computational objects according to their intended purpose, such as predicting outcomes, identifying patterns, transforming information, generating representations, evaluating performance, or optimizing solutions. Unlike Computational Method, which describes how computations are performed, Computational Task describes what the computation is intended to accomplish. A computational object may support multiple computational tasks, while the same computational task may be accomplished through different computational methods, object types, and learning paradigms. Classifying computational tasks provides a consistent framework for understanding, comparing, and selecting computational objects according to their intended capabilities.\n\nCanonical Question: What is the computational object intended to accomplish?'",
    'publish':0,
    'python_object':['Anomaly Detection', 'Association Rule Mining', 'Categorical Encoding', 'Change Detection', 'Classification', 'Clustering', 'Control', 'Data Augmentation', 'Data Discretization', 'Data Generation', 'Data Normalization', 'Data Preprocessing', 'Data Reconstruction', 'Data Sampling', 'Data Transformation', 'Decision-Making', 'Density Estimation', 'Descriptive Analysis', 'Dimensionality Reduction', 'Distance Measurement', 'Drift Detection', 'Fairness Assessment', 'Feature Engineering', 'Feature Extraction', 'Feature Scaling', 'Feature Selection', 'Hyperparameter Optimization', 'Information Extraction', 'Information Retrieval', 'Language Modelling', 'Machine Translation', 'Missing Value Imputation', 'Model Interpretation', 'Model Selection', 'Noise Reduction', 'Optimization', 'Parameter Estimation', 'Pattern Discovery', 'Performance Evaluation', 'Probability Calibration', 'Probability Estimation', 'Ranking', 'Recommendation', 'Regression', 'Relationship Analysis', 'Representation Learning', 'Search', 'Sequence Modelling', 'Similarity Assessment', 'Simulation', 'Statistical Inference', 'Summarization', 'Taxonomy Definition', 'Text Generation', 'Text Preprocessing', 'Time Series Forecasting', 'Uncertainty Quantification']
        }
