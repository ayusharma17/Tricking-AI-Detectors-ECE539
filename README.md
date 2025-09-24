# Tricking AI Detectors
ECE 539: Artificial Neural Networks project.


# To create virtual environment with dependencies (MacOS): # 

python -m venv venv

source venv/bin/activate

pip install -r requirements.txt

pip list


# Project Proposal #


## Part 1: Overview: ## 
The goal of this project is to develop an AI model capable of fooling AI text detection algorithms and programs. By training a binary classification model on a dataset that differentiates between human and AI text, we aim to predict text as human or AI while also generating AI-based human-like text, using verbosity tools like perplexity and entropy analysis to fine-tune the model.

## Part 2: Background: ##
During our research, we encountered a study1 that sought to evaluate the effectiveness of software designed to detect AI-generated writing. The study specifically examined the performance of 16 different AI text detection models by comparing their ability to distinguish between 42 student-written essays and 42 AI-generated essays. The results from this study sparked our curiosity, particularly regarding the feasibility of misleading these detectors by using AI-generated text that closely mimics human writing. This raised an intriguing question: Could AI-generated text, when carefully optimized to appear more human-like, successfully evade detection by these models?
Additionally, we came across another study2 that explored the inherent complexities of identifying machine-generated text. This study emphasized that the process of determining whether a piece of text was written by a human or an AI is far more intricate than a simple binary classification. Rather than a clear-cut distinction, the study underscored the nuanced nature of textual analysis, where certain linguistic patterns and contextual elements can blur the line between human and machine authorship. While we acknowledge and appreciate the depth of this argument, our primary objective is to develop a model that can be directly compared to the AI detectors currently in widespread use. Given that most commercially available AI detection systems operate on a binary classification system—labeling text as either human- or AI-generated—we find it necessary to align our approach with these existing standards.
What makes this project particularly compelling to us is its direct relevance to academic settings, where AI text detection tools are increasingly being deployed to evaluate student work. With the rise of large language models (LLMs), students may either intentionally or unintentionally rely on AI-generated content, prompting institutions to employ detection models as a means of maintaining academic integrity. However, we are interested in exploring whether these classification models can be challenged or manipulated, particularly when AI-generated text is strategically designed to imitate human writing convincingly. If such models can be cast into doubt due to the subtle yet significant distinctions between genuine human writing and AI-crafted text optimized for human-like qualities, it raises important questions about their reliability and fairness in high-stakes environments like education.

## Part 3: Statement of Work: ##
3-1)
The dataset we are using for this project is the “Human vs. LLM Text Corpus” dataset from Kaggle. It is composed of about 788,000 samples, each with 5 features (text, source, prompt_id, text_length, and word_count). The text is the actual sample text. The source feature identifies whether the text was human written, or AI-generated (if AI-generated, the specific model is listed). The prompt_id is a primary key which is associated with the prompt used to generate the text from the source. The last two features are text length and word count of the samples. This dataset comes from Kaggle, with a usability rating of 10.00/10.00. Therefore, with the dataset being so large, and with a maximum usability rating, we are confident that it will work well for our project.

Dataset: https://www.kaggle.com/datasets/starblasters8/human-vs-llm-text-corpus 

3-2)
We have three main components planned for this project:
We will create our own binary classifier. This model will take an input string, and classify whether it is human-written or AI-generated. We will use this model to compare against results that we find by testing commercial AI-detection tools.
We will generate new samples that are “human-like”, using a locally-hosted LLM. In order to do this, we will need to train and fine-tune the parameters of this model on human-written text samples, in order to generate new human-like text. Additionally, we must take into account concepts like perplexity and entropy to fully understand the nuances between AI-generated and human-written text.
We will then test our human-like (yet AI-generated) text samples on both the binary classifier we created, as well as commercial AI detection models. Statistical analysis of our results will follow.

There is a fair amount of research surrounding detection of AI-generated vs human-written text (see part 5. References below). The main article is by Willliam H. Walters, The Effectiveness of Software Designed to Detect AI-Generated Writing: A Comparison of 16 AI Text Detectors. “This study evaluates the accuracy of 16 publicly available AI text detectors in discriminating between AI-generated and human-generated writing. The evaluated documents include 42 undergraduate essays generated by ChatGPT-3.5, 42 generated by ChatGPT-4, and 42 written by students in a first-year composition course without the use of AI.” There is a clear set of results that were derived from this study, showing the effectiveness of the various detection tools.

We plan to take this research a bit further, by training a model to trick these detection tools. We will reference the results found in other research regarding the effectiveness of AI detection tools, and how these results differ when using AI-generated text from a model that is trained to produce human-like text.

3-3) 
We predict that the model we train to generate human-like text will be more effective at tricking both our binary classifier, as well as commercial AI-detection tools, when compared against standard AI-generated text. By “tricking” we mean the detection tools will identify samples of text as being AI-generated less often when this text is produced by our model, compared to text generated by standard LLMs. However, we do not expect perfect performance (i.e. 100% correct classification) from any detection tools. 

The main criteria we will use to quantitatively gauge whether the project is successful are confusion matrices, bar graphs, and ROC curves. For each human-like sample of text, we will test it against our binary classification model, as well as multiple commercial AI-detection tools. Using our model as the control, we quantify “success” as samples of human-like text that are classified as human-written by both our model, as well as commercial detection tools.

## Part 4: Project Plan: ## 
GitHub Access: https://github.com/joeskantz/ai-detection-539 
Gantt Chart: Gantt Chart - ECE539 - Google Sheets

## Part 5: References: ## 

[1]  The Effectiveness of Software Designed to Detect AI-Generated Writing: A Comparison of 16 AI Text Detectors

[2] [2406.18259] Detecting Machine-Generated Texts: Not Just "AI vs Humans" and Explainability is Complicated
