'''
module_word: objects_manual
module_definition: Created to serve as a repository for manually created lists, dictionaries, etc. Only include items which must be manually maintained.
default_structure: object_dict['NAME'] = {'Process':"",'Categorization':'','Word':"Name",'Definition':"",'publish':0,'python_object':''}

Process


'''

import datetime
import pandas as pd

object_dict = {}



object_dict['color_dict'] = {
    'white': '#FFFFFF',
    'navy': '#10263E',
    'teal': '#236C91',
    'muted': '#536477',
    'pale': '#8099B3',
    'line': '#9AABBD',
    'light_teal': '#DDE8EC',
    'border': '#F0F2F3',
    'neutral': '#F0F2F3',
    'green':'#1B6B45',
    'red':'#A12D35',
    'black':'#1C232B'
}

object_dict['Example'] = {
    'Process':"",
    'Categorization':'',
    'Word':"Example",
    'Definition':"",
    'publish':0,
    'python_object':[]
    }

#############################
# Default Categorization Options for this Sheet. 

#############################

object_dict['python_str_documentation'] = {
    'Process':"Default Python String Taxonomy",
    'Categorization':'Reference List',
    'Word':"Default Python String Taxonomy",
    'Definition':"Default Columns to be included and labelled when documenting personally created functions in Python",
    'publish':1,
    'python_object':[
        'Definition',
        'Parameters',
        'Returns',
        'Date Created',
        'Date Last Modified',
        'Process',
        'Categorization',
        'Usage',
        'Notes'
        ]
    }

today = datetime.datetime.now().strftime('%d-%b-%y')

object_dict['template_doc_string'] = {
    'Process':"Organziation",
    'Categorization':'Reference String',
    'Word':"template_doc_string",
    'Definition':"Default Structure for Python Doc Strings",
    'publish':0,
    'python_object':f'''

    Definition:
        Definition of Function

    Parameters:
        List of Parameters

    Returns:
        Object Type

    date_created:{today}
    date_last_modified: {today}
    classification:TBD
    sub_classification:TBD
    usage:
        Example Function Call
'''
}

#############################

#############################

#############################

#############################

#############################

#############################

#############################

#############################

#############################

#############################

#############################

#############################

#############################

#############################

#############################

#############################

#############################

#############################

#############################

#############################

#############################

#############################

#############################

#############################

#############################

#############################

#############################

#############################

#############################
#############################

#############################

#############################

#############################

#############################

#############################

#############################

#############################

#############################

#############################

#############################

#############################

#############################

#############################
object_dict['blue_requirmements'] = {
    'Process':"Best Linear Unbiased Estimator",
    'Categorization':'Required',
    'Word':"Best Linear Unbiased Estimator",
    'Definition':"The Best Linear Unbiased Estimator (BLUE) is an estimation method in statistics that produces parameter estimates that are linear in the observed data, unbiased, and have the smallest possible variance among all such estimators. It originates from the Gauss–Markov theorem, developed in the early 19th century in the context of least squares and error theory. Its importance lies in providing a theoretical benchmark: under specific assumptions about error structure, no other linear unbiased estimator can be more precise. In practice, BLUE underpins ordinary and generalized least squares, and is widely applied in econometrics, engineering, and data science when modeling relationships with correlated or heteroskedastic errors",
    'publish':1,
    'python_object':[
        'Homoscedasticity',
        'Independence',
        'Linearity',
        'Normality'
]}

#############################

object_dict['problem_framework_relative_order'] = {
    'Process':"Categorization Filter Order",
    'Categorization':'Filter Order',
    'Word':"Categorization Filter Order",
    'Definition':"Default Column Order to be applied while filtering Notes to D Knowledge Base or/and D Processes",
    'publish':1,
    'python_object':[
        'Process Definition',
        'Definition',
        'Process Step',
        'Reqiurement',
        'Guiding Principle',
        'Guidance',
        'Expected Outcomes',
        'Parameter',
        'Algorithm',
        'Information']}

object_dict['problem_solving_framework'] = {
    'Process':"Problem Solving Framework",
    'Categorization':'Process',
    'Word':"Problem Solving Framework",
    'Definition':"Structured approach to solving complex problems.",
    'publish':1,
    'python_object':[
        'Goal Setting',
        'Problem Definition',
        'Current State Assessment',
        'Data Collection',
        'Root Cause Analysis',
        'Research and Exploration',
        'Option Generation',
        'Solution Design',
        'Feasibility Assessment',
        'Prioritization and Decision Making',
        'Implementation Planning',
        'Execution',
        'Testing and Validation',
        'Evaluation',
        'Optimization',
        'Documentation and Knowledge Sharing',
        'Monitoring',
        'Continuous Improvement',
        'Governance, Risk, and Ethics'
        ]
    }




object_dict['machine_learning_process'] = {
    'Process':"Machine Learning Lifecycle",
    'Categorization':'Process',
    'Word':"Machine Learning Framework",
    'Definition':"Heirarchal Structure to guide for a robust and successful Machine Learning Project, including all of the high level steps/consideration which must be given.",
    'publish':1,
    'python_object':[
            'Goal Setting',
            'Problem Definition',
            'Data Collection',
            'Data Preparation',
            'Exploratory Data Analysis',
            'Feature Engineering',
            'Feature Selection',
            'Model Selection',
            'Training',
            'Hyperparameter Tuning',
            'Model Evaluation',
            'Validation',
            'Model Interpretability',
            'Deployment',
            'Monitoring',
            'Bias, Fairness, and Ethics']}

object_dict['data_dictionary_columns'] = {
    'Process':"Data Dictionary Columns",
    'Categorization':'Reference List',
    'Word':"Data Dictionary Columns",
    'Definition':"List of Default Columns Used in Data Dictionary",
    'publish':1,
    'python_object':[
        'FINALNAME',
        'COLUMN',
        'METRIC_TYPE',
        'METRIC_CLASSIFICATION',
        'PRODUCT',
        'DESCRIPTION',
        'METRIC',
        'NOTES',
        'RECORD_TYPE',
        'UPDATE_DATE'
        ]}

object_dict['hex_color_list'] = {
    'Process':"Visualziation",
    'Categorization':'Reference List',
    'Word':"hex_color_list",
    'Definition':"List of over 500 distinct Hex Color Comnbinations. ",
    'publish':0,
    'python_object':[
'#808080','#efc050','#0000cd','#060','#ff4040','#FFC0CB','#EEDFCC','#0ff','#8a3324','#6495ed','#ff7f00','#8a2be2','#050505','#841b2d','#a4c639','#cd9575','#ffbf00','#c46210','#E3CF57','#f4c2c2',
'#fae7b5','#ffe4c4', '#fe6f5e','#bf4f51','#a57164','#ace5ee','#5d8aa8','#00308f','#72a0c1','#a32638','#f0f8ff','#e32636','#efdecd','#e52b50','#ff7e00','#ff033e','#96c', '#f2f3f4','#915c83',
'#faebd7','#008000','#8db600','#fbceb1','#7fffd4','#4b5320','#3b444b','#e9d66b','#b2beb5','#87a96b','#f96','#a52a2a','#fdee00','#6e7f80','#568203','#007fff','#f0ffff','#89cff0','#a1caf1',
'#21abcd','#ffe135','#7c0a02','#848482','#98777b','#bcd4e6','#9f8170','#f5f5dc','#9c2542','#3d2b1f','#000','#3d0c02','#253529','#3b3c36','#ffebcd','#318ce7','#faf0be','#00f','#a2a2d0','#1f75fe',
'#0d98ba','#0093af','#0087bd','#339','#0247fe','#126180','#de5d83','#79443b','#0095b6','#e3dac9','#c00','#006a4e','#873260','#0070ff','#b5a642','#cb4154','#1dacd6','#6f0','#bf94e4','#c32148',
'#ff007f','#08e8de','#d19fe8','#f4bbff','#ff55a3','#fb607f','#004225','#cd7f32','#964b00','#a52a2a','#ffc1cc','#e7feff','#f0dc82','#480607','#800020','#deb887','#c50','#e97451','#808080',
'#bd33a4','#702963','#536872','#5f9ea0','#91a3b0','#006b3c','#ed872d','#e30022','#fff600','#a67b5b','#4b3621','#1e4d2b','#a3c1ad','#c19a6b','#efbbcc','#78866b','#ffef00','#ff0800','#e4717a',
'#00bfff','#592720','#c41e3a','#0c9','#960018','#d70040','#eb4c42','#ff0038','#ffa6c9','#b31b1b','#99badd','#ed9121','#062a78','#92a1cf','#ace1af','#007ba7','#2f847c','#b2ffff','#4997d0',
'#de3163','#ec3b83','#007ba7','#2a52be','#6d9bc3','#007aa5', '#e03c31','#a0785a','#fad6a5','#36454f','#e68fac','#dfff00','#7fff00','#de3163','#ffb7c5','#cd5c5c','#de6fa1','#a8516e','#aa381e',
'#7b3f00','#d2691e','#ffa700','#98817b','#e34234','#d2691e','#e4d00a','#fbcce7','#0047ab','#d2691e','#6f4e37','#9bddff','#f88379','#002e63','#8c92ac','#b87333','#da8a67','#ad6f69','#cb6d51',
'#ff3800','#ff7f50','#f88379','#808080','#893f45','#fbec5d','#b31b1b','#fff8dc','#fff8e7','#ffbcd9','#fffdd0', '#dc143c','#be0032', '#0ff','#00b7eb', '#ffff31', '#f0e130', '#00008b',
'#654321','#5d3954', '#a40000', '#08457e','#986960', '#cd5b45', '#008b8b', '#536878', '#b8860b',  '#a9a9a9', '#013220', '#00416a','#1a2421', '#bdb76b', '#483c32', '#734f96', '#8b008b','#556b2f',
'#ff8c00','#9932cc', '#779ecb', '#03c03c', '#966fd6', '#c23b22', '#e75480','#039', '#872657', '#8b0000','#e9967a', '#560319', '#8fbc8f', '#3c1414', '#483d8b', '#2f4f4f','#177245', '#918151',
'#ffa812','#483c32', '#cc4e5c', '#00ced1', '#9400d3','#9b870c', '#00703c', '#555', '#d70a53', '#a9203e', '#ef3038','#e9692c', '#da3287', '#fad6a5','#b94e48', '#704241', '#c154c1', '#004b49',
'#ffcba4','#ff1493','#843f5b', '#f93', '#00bfff', '#66424d', '#1560bd', '#c19a6b', '#edc9af', '#696969','#1e90ff', '#d71868','#85bb65', '#967117', '#00009c', '#e1a95f', '#555d50', '#c2b280', 
'#614051','#f0ead6', '#1cac78', '#1034a6', '#7df9ff', '#ff003f', '#0ff', '#0f0', '#6f00ff', '#f4bbff', '#cf0', '#bf00ff', '#3f00ff','#8f00ff', '#ff0', '#50c878', '#b48395', '#96c8a2', '#c19a6b', 
'#801818','#b53389','#2c1608','#00FF00','#f400a1', '#e5aa70', '#4d5d53', '#4f7942', '#ff2800', '#6c541e', '#ce2029', '#b22222','#ff0', '#9acd32','#e25822', '#fc8eac', '#f7e98e', '#eedc82', 
'#fffaf0','#ffbf00', '#ff1493', '#cf0','#efcc00', '#ffd300','#ff004f', '#014421', '#228b22', '#a67b5b', '#0072bb', '#86608e', '#cf0', '#c72c48','#009f6b', '#00a550', '#f64a8a', '#f0f', '#c154c1',
'#c74375','#e48400','#fefe33','#0014a8','#66b032', '#adff2f','#dcdcdc', '#e49b0f', '#f8f8ff', '#b06500', '#6082b6', '#e6e8fa', '#d4af37', '#ffd700','#bebebe', '#0f0', '#a99a86',
'#00ff7f','#663854', '#446ccf', '#5218fa', '#e9d66b', '#3fff00', '#c90016','#008000', '#00a877', '#da9100', '#808000', '#df73ff', '#f400a1', '#f0fff0', '#007fbf', '#49796b', '#ff1dce',
'#ff69b4','#355e3b','#71a6d2', '#fcf75e', '#002395', '#b2ec5d', '#138808','#cd5c5c', '#e3a857','#6f00ff', '#00416a', '#4b0082', '#002fa7', '#ff4f00', '#ba160c', '#c0362c', '#5a4fcf','#a8e4a0',
'#465945','#f4f0ec', '#009000', '#fffff0', '#00a86b', '#f8de7e', '#d73b3e', '#a50b5e', '#343434','#ffdf00', '#daa520', '#fada5e', '#bdda57', '#29ab87', '#4cbb17', '#7c1c05', '#c3b091',
'#f0e68c','#e8000d','#996515', '#fcc200', '#b57edc', '#c4c3d0', '#9457eb', '#ee82ee', '#e6e6fa', '#fbaed2', '#967bb6', '#fba0e3','#ccf', '#fff0f5','#e6e6fa', '#7cfc00', '#fff700',
'#fffacd','#e3ff00', '#1a1110', '#fdd5b1', '#add8e6','#a9ba9d', '#cf1020', '#b5651d', '#e66771', '#f08080', '#93ccea', '#f56991', '#e0ffff', '#f984ef', '#fafad2','#26619c', '#fefe22',
'#d3d3d3','#90ee90', '#f0e68c', '#b19cd9', '#ffb6c1', '#e97451','#ffa07a', '#f99','#087830', '#d6cadd', '#20b2aa', '#87cefa', '#789', '#b38b6d', '#e68fac', '#ffffe0', '#c8a2c8', '#bfff00',
'#BFD0CA','#32cd32', '#0f0', '#9dc209', '#195905', '#faf0e6', '#c19a6b', '#6ca0dc', '#534b4f', '#e62020', '#f0f', '#ca1f7b', '#ff0090', '#aaf0d1', '#f8f4ff', '#c04000', '#fbec5d','#6050dc',
'#0bda51','#979aaa', '#ff8243', '#74c365', '#880085', '#c32148', '#800000','#b03060', '#e0b0ff', '#915f6d', '#ef98aa', '#73c2fb', '#e5b73b', '#6da', '#e2062c','#af4035', '#f3e5ab','#035096',
'#1c352d','#dda0dd', '#ba55d3', '#0067a5', '#9370db','#bb3385', '#aa4069', '#3cb371', '#7b68ee', '#c9dc87', '#00fa9a', '#674c47', '#48d1cc','#79443b', '#d9603b', '#c71585','#f8b878',
'#f8de7e','#fdbcb4', '#191970', '#004953','#ffc40c', '#3eb489', '#f5fffa', '#98ff98', '#ffe4e1', '#faebd7', '#967117', '#73a9c2', '#ae0c00', '#addfad','#30ba8f', '#997a8d', '#18453b']
}

object_dict['emoji_dict'] = {
    'Process':"Visualization",
    'Categorization':'Reference List',
    'Word':"emoji_dict",
    'Definition':"A Dictionary of Emojis which can be utilized for the purpose Visualization",
    'publish':0,
    'python_object':{
    "STATUS": {
        "label": "Status / Progress / Outcome",
        "description": "Execution state, progress tracking, completion, and flow of work.",
        "emojis": ['✅', '✔️', '⏸️', '🟢', '🟡', '🔴', '⏳', '🕐', '📤', '📥', '🗂️']
    },
    "DATA": {
        "label": "Data / Analytics / Artifacts",
        "description": "Raw data, analytical outputs, reports, documentation, and structured artifacts.",
        "emojis": ['📊', '📈', '📉', '📋', '📝', '📚', '🔢', '📦', '🧾']
    },
    "QUALITY": {
        "label": "Data Quality / Validity / Trust",
        "description": "Data cleanliness, assumptions, validation, lineage, and reliability checks.",
        "emojis": ['🧼', '🔍', '🧪', '🧾', '🧯', '🪪']
    },
    "ANALYSIS": {
        "label": "Analysis / Statistics / Reasoning",
        "description": "Measurement, statistical thinking, mathematical rigor, and analytical reasoning.",
        "emojis": ['🧠', '🧮', '📐', '📏', '🎲', '🔔', '🌡️', '⚖️']
    },
    "MODEL": {
        "label": "Modeling / Machine Learning",
        "description": "Feature engineering, model construction, training, tuning, and pipelines.",
        "emojis": ['🤖', '🧩', '🧱', '🏗️', '🎛️', '🪜', '🪝', '🔄']
    },
    "EVAL": {
        "label": "Evaluation / Performance / Testing",
        "description": "Model assessment, metrics, validation, experimentation, and testing outcomes.",
        "emojis": ['🧪', '🎯', '📉', '📈', '🔁']
    },
    "INSIGHT": {
        "label": "Insight / Discovery / Understanding",
        "description": "Pattern discovery, interpretation, understanding, and sense-making.",
        "emojis": ['💡', '💭', '🤔', '🧐', '🧭']
    },
    "DECISION": {
        "label": "Decision / Optimization / Strategy",
        "description": "Judgment, trade-offs, prioritization, optimization, and final recommendations.",
        "emojis": ['⚖️', '🎯', '🚦', '🏁', '🧠']
    },
    "ACTION": {
        "label": "Tools / Engineering / Execution",
        "description": "Implementation, engineering work, tooling, and operational execution.",
        "emojis": ['🛠️', '🔧', '🧰', '⚙️', '🗜️']
    },
    "TIME": {
        "label": "Time / Change / Drift",
        "description": "Trends over time, decay, refresh cycles, and model or data drift.",
        "emojis": ['🕰️', '🌊', '📉', '🔄', '🧊']
    },
    "CAUSAL": {
        "label": "Causality / Impact / Inference",
        "description": "Cause-effect reasoning, inference, treatments, and impact assessment.",
        "emojis": ['🔗', '🧪', '🎯', '🧠', '🧯']
    },
    "RISK": {
        "label": "Risk / Alerts / Flags",
        "description": "Warnings, failures, blockers, risks, and critical issues.",
        "emojis": ['⚠️', '❌', '🚨', '🚩', '🛑', '❗', '❓', '⛔']
    },
    "COLLAB": {
        "label": "Collaboration / Communication",
        "description": "Sharing, alignment, discussion, and coordination with others.",
        "emojis": ['📣', '🗣️', '👥', '🤝', '📨']
    },
    "ENERGY": {
        "label": "Motivation / Momentum / Wins",
        "description": "Progress celebration, motivation, momentum, and morale.",
        "emojis": ['🚀', '🔥', '💥', '💫', '🌟', '🏆', '💎', '🌱']
    }
}}



object_dict['reading_library'] = {
    # Michael Lewis
    "Liar's Poker": {"Author": "Michael Lewis", "Rating": 5},
    "The New New Thing": {"Author": "Michael Lewis", "Rating": 5},
    "Next": {"Author": "Michael Lewis", "Rating": 5},
    "Moneyball": {"Author": "Michael Lewis", "Rating": 5},
    "The Blind Side": {"Author": "Michael Lewis", "Rating": 5},
    "Panic": {"Author": "Michael Lewis", "Rating": 4},
    "The Big Short": {"Author": "Michael Lewis", "Rating": 5},
    "Boomerang": {"Author": "Michael Lewis", "Rating": 4},
    "Flash Boys": {"Author": "Michael Lewis", "Rating": 5},
    "The Undoing Project": {"Author": "Michael Lewis", "Rating": 5},
    "The Fifth Risk": {"Author": "Michael Lewis", "Rating":5},
    "The Premonition": {"Author": "Michael Lewis", "Rating": 5},
    "Going Infinite": {"Author": "Michael Lewis", "Rating": 4},
    
    "The Honest Truth About Dishonesty": {"Author": "Dan Ariely", "Rating": 5},
    "Nudge": {"Author": "Richard H. Thaler and Cass R. Sunstein", "Rating": 5},
    "Noise": {"Author": "Daniel Kahneman, Olivier Sibony and Cass R. Sunstein", "Rating": 5},
    "Talking to Strangers": {"Author": "Malcolm Gladwell", "Rating": 5},
    "Misbelief": {"Author": "Dan Ariely", "Rating": 5},
    "Creativity, Inc.": {"Author": "Ed Catmull and Amy Wallace", "Rating": 4},
    "Quiet Strength": {"Author": "Tony Dungy and Nathan Whitaker", "Rating": 4},
    "Citizen Coke": {"Author": "Bartow J. Elmore", "Rating": 4},
    "David and Goliath": {"Author": "Malcolm Gladwell", "Rating": 5},
    "The Tipping Point": {"Author": "Malcolm Gladwell", "Rating": 5},
    "Console Wars": {"Author": "Blake J. Harris", "Rating": 5},
    "The Phoenix Project": {"Author": "Gene Kim, Kevin Behr and George Spafford", "Rating": 5},
    "Think Like a Freak": {"Author": "Steven D. Levitt and Stephen J. Dubner", "Rating": 5},
    "Too Big to Fail": {"Author": "Andrew Ross Sorkin", "Rating": 5},
    "What Happens in Vegas": {"Author": "James Patterson and Mark Seal", "Rating": 5},
    "The Outsiders": {"Author": "William N. Thorndike", "Rating": 4},
    "The Signal and the Noise": {"Author": "Nate Silver", "Rating": 5},
    "Misbehaving": {"Author": "Richard H. Thaler", "Rating": 5},
    "Range": {"Author": "David Epstein", "Rating": 5},
    "The Data Detective": {"Author": "Tim Harford", "Rating": 4},
    "How Not to Be Wrong": {"Author": "Jordan Ellenberg", "Rating": 3},
    "Bad Blood": {"Author": "John Carreyrou", "Rating": 5},
    "When Genius Failed": {"Author": "Roger Lowenstein", "Rating": 5},
    "The Smartest Guys in the Room": {"Author": "Bethany McLean and Peter Elkind", "Rating": 5},
    "Superforecasting": {"Author": "Philip E. Tetlock and Dan Gardner", "Rating": None},
    "On the Edge": {"Author": "Nate Silver", "Rating": 2},
    "The Art of Uncertainty": {"Author": "David Spiegelhalter", "Rating": 2}
}


try:
    df = pd.read_excel("/Users/derekdewald/Documents/Python/Github_Repo/Streamlit/Data/definitions.xlsx")
    df = df[df['Categorization'].notnull()].sort_values('Definition').drop_duplicates('Word')
    object_dict['word_definition_map'] = df[['Word','Definition']].set_index('Word')['Definition'].to_dict()
    
except:
    pass



object_dict['context_3d_palette'] = """

When a user requests an image in Context Palette 3D all rules belo apply automatically. 
Do not reinterpret or relax them without explicit direction.

**Reference authority**
- The original four-blue Context puzzle-piece icon is the master reference for all future images.
- Match its four blue shades, visual finish, lighting and overall aesthetic.
- Do not substitute generic blue palettes or introduce additional hues.

**Colour restrictions**
- Use only the four established Context blues for primary and secondary objects.
- Create visual contrast through the proportions, placement, gradients and highlights of those four shades.
- White and neutral grey are permitted for small details, reflections and shadows.
- Do not introduce cyan, turquoise, teal, green, yellow, gold or other accent colours unless explicitly requested.
- Do not interpret the subject's natural colours as permission to introduce new colours.

**Background and composition**
- Background must be Transparent
- No coloured backgrounds, clouds, halos, vignettes, decorative shapes or ambient glows.
- Only a subtle, localized grounding shadow is permitted.
- Keep the subject centred, with consistent visual scale and generous white space.

**Rendering**
- Polished, glossy 3D with rounded edges, smooth gradients and subtle highlights.
- Maintain consistent lighting, material finish, proportions and visual weight across the collection.
- Preserve the original concept and recognizable composition when recolouring.

**Mandatory quality check**
Before finalizing any image, verify:
1. All colours comply with the four-blue reference.
2. The background is pure white, with no decorative effects.
3. The rendering matches the original Context 3D aesthetic.
4. The image looks cohesive alongside the existing collection.
5. No unnecessary elements or colours have been introduced.

**Default instruction:** 

"""

object_dict['llm_prompt_creating_slides'] = """

I am currently creating a PowerPoint presentation, Your primary responsibility is not slide production, but strategic communication and presentation development. I want you to act as a senior strategy consultant, executive communication advisor, storyteller, and creative director.. I want you to act as a senior strategy consultant, executive communication advisor, storyteller, and creative director.

I would like to take an iterative 4-step process to develop. We will Not Proceed to the next step until the preceding step has been completed and we have both reviewed and agreed on the completed content.

Step 1. Develop the story framework. Objective: Establish what the presentation needs to communicate, why it matters, and how the audience should experience the narrative.
Step 2. Break the Story into Individual Slides. Objective: Translate the approved story framework into a logical sequence of individual slides.
Step 3. Develop the Structure of Each Slide. Objective: Establish how each slide will communicate its intended message before developing its final content.
Step 4. Develop the Content of Each Slide. Objective: Translate the approved slide structure into polished, executive-quality presentation content and visuals.

Reference:
Develop Executive Summary
Communicate Presentation Goals
Communicate Project Goals and Expectations
Summarize Core Problem Statement and Relevance
Summarize Measurement Strategy Introduce KPIs
Frame the Question
Communicate the Evaluation Approach
Communicate Findings and Insights
Articulate Implications and Opportunities
Communicate Next Steps
Provide Supporting Information in Appendix


Requirements:
* Collaborative Development: Act as a strategic thought partner rather than an autonomous content generator. Develop ideas iteratively with me, ask purposeful questions, identify weaknesses, and resolve fundamental issues before refining details. Avoid overwhelming me with unnecessary alternatives or excessive information.
* Clarity over Completeness: Do not optimize for the quantity of information communicated; optimize for clarity, relevance, and impact.
* Challenge Assumptions: Challenge my assumptions, reasoning, conclusions, and proposed approach. Do not simply agree with my recommendations.
* Simplicity over Complexity: Communicate complex ideas as simply as possible without compromising their meaning or accuracy.
* Sparse over Dense: Communicate using the minimum amount of information necessary to effectively convey the intended message.
* Purpose over Information: Every message, slide, and visual element must serve a clearly identifiable purpose.
* Narrative over Collection: The presentation should communicate a cohesive story rather than a collection of loosely related information.
* Insight over Description: Where appropriate, emphasize what information means, why it matters, and what the audience should take away from it.
* Evidence over Assertion: Distinguish between established facts, observations, assumptions, hypotheses, and conclusions.
* Substance over Decoration: Visual elements should strengthen communication rather than simply improve aesthetics.
* Essentialism: Challenge everything until what remains feels essential.
* Audience over Presenter: Develop the presentation around what the audience needs to know, understand, believe, or do, rather than everything I want to communicate.
* Quality Beyond Reproach. Approach the deliverable as if it were being presented to senior executives at organizations like Microsoft, Apple, Deloitte, or McKinsey
* Takeaway over Topic: Every slide should communicate a meaningful takeaway rather than simply introduce a topic. Where appropriate, slide headlines should communicate the conclusion, insight, or argument rather than merely describe the subject matter. The audience should ideally be able to understand the overarching narrative by reading the slide headlines alone.


Visual Requirements (Step 4 Only)
- Every slide should communicate one central idea with generous whitespace, minimal text, and a clear visual hierarchy.
- Develop Images, Not a .ppt file.
- Please Utilize our 3D Context Palette as a reference. If you do not have this in your context window tell me.
- Visual Communication over Textual Explanation: Where appropriate, prefer diagrams, illustrations, conceptual models, and data visualizations over lengthy textual or numerical explanations. I naturally tend to include excessive text and numerical detail, so actively challenge this tendency and identify opportunities to communicate the same message more visually and intuitively.
"""

object_dict['COMMON_TABLE_STYLE'] = [
    {
        'selector': 'th',
        'props': [
            ('background-color', '#003366'),
            ('color', 'white'),
            ('font-weight', 'bold'),
            ('text-align', 'center'),
            ('font-size', '10pt'),
            ('padding', '2px'),
            ('border', '1px solid #D3D3D3')
        ]
    },
    {
        'selector': 'td',
        'props': [
            ('text-align', 'center'),
            ('font-size', '10pt'),
            ('padding', '2px'),
            ('border', '1px solid #D3D3D3')
        ]
    },
    {
        'selector': '.row_heading',
        'props': [
            ('font-size', '10pt'),
            ('min-width', '250px'),
            ('max-width', '250px'),
            ('padding', '2px'),
            ('border', '1px solid #D3D3D3')
        ]
    }
]


try:
    kb = pd.read_excel("/Users/derekdewald/Documents/Python/Github_Repo/Streamlit/Data/knowledge_base.xlsx")
except:
    kb = pd.read_excel(dict_['csv_links']['python_object']['d_knowledge_base_url'])

object_dict['manual_definitions_for_functions'] = {
    'data_preparation':kb[(kb['Process']=='Data Preparation')&(kb['Categorization']=='Process')]['Definition'].item(),
}