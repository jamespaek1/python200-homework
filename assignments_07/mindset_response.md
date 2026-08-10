# Week 7 Mindset Assignment: What Skills Do I Actually Have?

## Projects I Have Completed

### 1. World Happiness data pipeline

I built a Python and Prefect pipeline that processed ten yearly World
Happiness datasets from 2015 through 2024. I handled nonstandard delimiters
and decimal formats, normalized column names, merged the files, and created a
reusable dataset. I then calculated descriptive statistics, ran hypothesis
tests and Pearson correlations, applied a Bonferroni correction for multiple
comparisons, generated Matplotlib and Seaborn visualizations, and summarized
the results in plain language.

This project used Python, pandas, Prefect, statistical analysis, data
visualization, and ETL workflow design. It also used transferable skills I
identified last week: data-informed decision-making, breaking a complex
process into steps, dependable process-building, and communicating findings
clearly.

### 2. Charlotte weather classifier

I built and evaluated a machine-learning pipeline that predicts whether
weather conditions are good for running. I obtained daily Charlotte weather
data from the Open-Meteo API and added checks for dates, coordinates, units,
timezone, missing fields, and inconsistent array lengths. I engineered the
target variable, used a scikit-learn pipeline with StandardScaler and logistic
regression, tuned the model with GridSearchCV, and evaluated it with ROC-AUC, a
classification report, and a confusion matrix. I saved the trained pipeline
and its metadata with joblib and created a separate inference script that
validates feature names and order before making predictions.

This work developed my API integration, machine learning, model evaluation,
validation, testing, and model-persistence skills. It also demonstrates calm
troubleshooting, accountability for output quality, attention to edge cases,
and building a process that another person can run reliably.

### 3. Groundwork Coffee retrieval-based assistant

I built a RAG question-answering assistant over five Groundwork Coffee
documents. I loaded the documents with LlamaIndex, created a vector index,
configured retrieval of the three most relevant chunks, and displayed the top
source, similarity score, and text preview with each answer. I tested both
answerable questions and a deliberately unsupported revenue question. That
test helped me distinguish related evidence from sufficient evidence and
identify improvements such as similarity thresholds, better metadata, current
source documents, and explicit instructions not to guess.

This project used document ingestion, embeddings, vector retrieval,
LlamaIndex, OpenAI tools, query design, and AI-output evaluation. It also drew
on adaptability, breaking unfamiliar systems into manageable steps, clear
communication, and accountability for checking evidence instead of accepting
a confident answer at face value.

## Skills I Can Clearly Name

My employer-relevant technical skills include Python development, pandas data
manipulation, data-pipeline design, statistical analysis, visualization, API
integration, scikit-learn model development and evaluation, RAG and vector
retrieval, Git/GitHub, testing, validation, and technical documentation.

The transferable skills carried forward from last week are data-informed
decision-making, breaking complex problems into steps, clear training and
communication, dependable process-building, adaptability, calm
troubleshooting, and accountability.

## Reflection

There is strong alignment between what I have done and what employers want.
AI and data employers need people who can turn raw information into a reliable
workflow, evaluate results instead of merely generating them, document their
reasoning, and explain technical findings to people with different
backgrounds. My projects provide concrete examples of each of those abilities.
My QuikTrip experience also taught me to prioritize, build dependable
processes, and remain accountable in a fast-moving environment, while my Saga
tutoring and CodePath mentoring experience strengthened my ability to explain
difficult ideas clearly and adjust my approach based on another person's
needs.

There is also alignment between what I enjoy and what I have done. I enjoy
taking a large or unclear problem, dividing it into logical steps, testing each
part, and turning the result into something useful. I like learning new tools,
investigating why something did not work, and improving the process so it
becomes more dependable. My tutoring and mentoring work shows that I also
enjoy helping other people understand complex material instead of keeping
technical knowledge to myself.

The clearest overlap among what I have done, what I enjoy, and what employers
want is:

- Using data to investigate problems and support decisions.
- Designing and troubleshooting reliable technical workflows.
- Learning and applying new AI and data tools.
- Translating complex technical work into clear explanations.
- Checking evidence, limitations, and edge cases before trusting an output.

These are strengths I already have and am continuing to develop. They position
me well for AI, data, technical enablement, and operations roles where
analytical problem-solving and communication are equally important.
