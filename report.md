---
abstract: |
  The SemEval 2027 Task 8 aims at detecting stereotypes and hate speech
  targeting the LGBTQIA+ community. We cover two subtasks: stereotype
  detection and multiclass hate speech classification.
author:
  - |
    Amara Tariq\
    University of Colorado Boulder `email@domain`\
    Rey Stone\
    Affiliation / Address line 1\
    Affiliation / Address line 2\
    Affiliation / Address line 3\
    `email@domain`\
    \
    Hyma Jujjuru\
    Affiliation / Address line 1\
    Affiliation / Address line 2\
    Affiliation / Address line 3\
    `email@domain`\
bibliography:
  - custom.bib
nocite: "[@Ando2005; @andrew2007scalable; @rasooli-tetrault-2015]"
title: "Team NAME at SemEval-2027 Task 8: DESCRIPTIVE TITLE"
---

# Introduction

The StereoQueerEval shared task [@semevaltask] focuses on identifying stereotypes and hate speech targeting LGBTQIA+ individuals in YouTube comments across 4 languages: English, Italian, Dutch, and Persian. This task features 3 subtasks: (A) binary stereotype detection, (B) multiclass hate speech classification distinguishing explicit hate, implicit hate, and non-hateful content, and (C) identification of targeted individuals, groups, and LGBTQIA+ identities. The organizers provide annotated YouTube comments with their corresponding video titles and descriptions. This allows participants to investigate how contextual information contributes to the classifications.

Online platforms provide important spaces for LGBTQIA+ individuals to express their identities and participate in communities. However, these spaces can also expose individuals to discriminatory language, harassment, and harmful stereotypes. Identifying such language is challenging when discrimination is expressed implicitly or through culturally specific expressions, highlighting the importance of developing multilingual detection systems that account for linguistic and contextual differences.

Our approach investigates the effectiveness of multilingual transformer-based models for identifying harmful language targeting LGBTQIA+ individuals. We examine whether incorporating additional contextual information from YouTube video titles and descriptions improve classification compared with using comments alone. We explore different combinations fo contextual inputs to evaluate their contributions to model performance. (ADD MORE DETAILS TO WHAT WE ACTUALLY DO HERE)

(Overview of results here)

Due to the sensitivity of the task, the datasets have not been made public by the task organizers. Code used for this task can be found https://github.com/rfhcs/semeval-2027.

What is the task about and why is it important? Be sure to mention the language(s) covered and cite the task overview paper.  1 paragraph What is the main strategy your system uses?  1 paragraph What did you discover by participating in this task? Key quantitative and qualitative results, such as how you ranked relative to other teams and what your system struggles with.  1 paragraph

# Related Work

Online communities serve as important spaces for LGBTQIA+ individuals to express their identities and engage with others, yet participation in these spaces can also expose them to harassment and discrimination. Dym and Fiesler [@fandomEthics] highlight the importance of these spaces while identifying risks associate with online harassment, identity exposure, and threats to personal safety. These vulnerabilities motivate development of hate speech detection systems capable of recognizing both overt and subtle forms of harmful discourse targeting LGBTQIA+ communities.

Research on social biases in NLP has predominately focused on English, despite the multilingual nature of online discourse. Mitchell et al. (2025) /cite{https://aclanthology.org/2025.naacl-long.600/} address this with their creation of SHADES, a multilingual dataset designed to assess culturally specific stereotypes across 16 languages. Their findings demonstrate variations in stereotypical biases across languages and language models, highlighting the importance of evaluating systems beyond just in English. Chan et al. (2024) /cite{https://aclanthology.org/2024.alta-1.11/} explore multilingual LGBTQIA+ hate speech detection, demonstrating disparities in classification performance across languages. These all highlight the importance of extending stereotype and hate speech detection beyond English to address harmful discourse across diverse linguistic and cultural contexts.

The interpretation of harmful discourse on social media can depend on the contextual information beyond the comment itself. Pavlopoulos et al. (2020) /cite{https://aclanthology.org/2020.acl-main.396.pdf} investigates whether the influence of contextual information on toxicity detection matters, testing the inclusion of additional comments and discussion titles. However, they did not fine any improvements in classification performance with the additional context inclusion. In contrast, Yu et al. (2022) /cite{https://aclanthology.org/2022.naacl-main.433/} found that incorporating additional context improved performance in their three-way classification. Given these differing results, we test different combinations of YouTube video titles, descriptions, and comments across multiple pretrained language models to assess the contribution of contextual information to the classification performance.

Previous research has explored the integration of sentiment with transformer-based representations for hate speech. Kang et al. (2026) /cite{https://www.sciopen.com/article/10.32604/cmc.2026.078997?issn=1546-2218} combined semantic representation from BERT with sentiment features derived from Valence Aware Dictionary for Sentiment Reasoning (VADER)/cite{https://ojs.aaai.org/index.php/ICWSM/article/view/14550} and Linguistic Inquiry and Word Count (LIWC). Drawing inspiration from this approach, we adopt a similar approach for Subtask A by using VADER alongside XLM-R to examine whether sentiment information can help improve stereotype detection.

Fine-tuning BERT models can be quite challenging given that they are particularly sensitive to the slightest changes to their hyperparameters. Inspired by research done by Mosbach et al. (2021) \cite{http://arxiv.org/abs/2006.04884}, we took their approach of applying their changes to their BERT model hyperparameters for both subtasks to refine our models to be as stable as possible.

Existing hate speech detection approaches have historically focused on the explicit expression of hate, often looking over more subtle forms, which can be seen in early versions of sentiment analysis libraries, such as previously mentioned VADER. ElSherief et al. (2021) /cite{https://arxiv.org/pdf/2109.05322} addresses this limitation with a new taxonomy and benchmark for implicit hate speech. Barbieri et al. (2022) /cite{https://arxiv.org/pdf/2104.12250} demonstate the benefits of domain-specific pretraining through XLM-T, a multilingual model trained on Twitter discourse, with evaluation showing improvements over general-purpose XLM-R. For Subtask B, we explore whether this Twitter-specific pretraining is beneficial to both our YouTube based discourse and for distinguishing between explicit, implicit and non-hateful YouTube comments.

# Task Setup

We participated in Subtasks A and B, addressing stereotype detection and hate speech classification. The datasets include annotated YouTube comments with their corresponding video title and description, and their respective classification labels. Subtask A uses binary labels indicating the presence or absence of stereotyping content. Subtask B distinguishes between explicit hate speech, implicit hate speech, and non-hateful content.

We use the training datasets provided by the task organizers for English, Italian, and Dutch. Persian was provided with only a development dataset consisting of 100 records, to incorporate it into our training process, we split the data into a 50/50 test and train split, which the organizers also encouraged.

Due to the restrictions set by the task organizers, the data is not to be made public and will not be included in this report.

# Systems Overview

Our baseline system uses XLM-R, a multilingual pretrained language model, which we fine-tune separately for each subtask. Initially for this baseline, we concatenated all the data components into a single input, which produced the scores seen in Figure 1.

<TODO: Figure 1: XLM-R baseline macro-f1 scores and accuracy. These were calculated by concatenating title, description and comment into one single input for model training.>

Choosing to concatenate also introduced the risk of truncating the comment when the input exceeded the maximum sequence length. To fix this, we explored sentence-pair encoding, where we reordered the input so that the comment was provided first.

We also explored emoji enrichment, where we expanded emoji's to include their textual description. Various applications, such as Microsoft Teams and Discord have this integrated into their systems for accessibility, for example, 😂 might be represented as "😂 (face with tears of joy)". We tested this methodology separately from our model training and tested different ways to represent an emoji to determine whether converting emojis into textual descriptions could provide additional information for stereotype detection.

![Figure 2: Emoji representation configurations evaluated. Italian is used to illustrate examples.](Figures/Figure2_emojiRepresentationExample.png)

We considered ten representation configurations, as seen in Figure 2. To compare these representations, we used logistic regression classifiers with word-level and character-level TF-IDF features. We also examined how multilingual pretrained tokenizers processed emojis, specifically focusing on whether they would be recognized or mapped as unknown tokens. Our XLM-R architecture was also tested with the emoji enrichment step, as although XLM-R can tokenize many emojis directly, we wanted to see if the classification process could still benefit from additional context. We found no significant improvements during our testing and ultimately decided against adding additional text for both subtasks.

## SubTask A: Stereotype Detection

Our initial approach started with fine-tuning of XLM-R for our binary classification. We explored three main architectural configurations to see how information from comment, title, and description could be used in the classification process. We first used a single XLM-R encoder to process the entire context, joining all three fields. This created our baseline to test against. We take the final hidden state of the first token from each input and concatenate them all before passing to the classified. Thus, e4ach input is encoded separately using the same model parameters and weights.

As previous works had found differing results on whether contextual information improves classification /cite{https://aclanthology.org/2022.naacl-main.433/} and /cite{https://aclanthology.org/2020.acl-main.396.pdf}, we wanted to experiment with processing the video context, the title and description, separately from the comment itself. To test this, we trained two independent XLM-R models, one receiving only the comment as input and the other receiving the title and description. The additional context could include information that is unrelated to the actual stereotype being expressed in the comment, which then required us to test how to weight each model's predictions when combining them back together. To do this, we tested both probability averaging and logistic regression stacking. Probability averaging sets our baseline, giving equal weight to both models. Stacking introduces a separate classifier trained on the predictions to be able to determine how much each prediction should influence the final overall classification. Figure 3 shows our baseline testing of these two methods.

![Figure 3: Macro-F1 comparison of individual XLM-R models and prediction-level combination methods](Figures/Figure3_combiningComparison.png)

//vader
//explaining how VADEr is implemented
// why VADER over XLM-T - pull figure to compare -- also details on 2-way vs 3-way

## SubTask B: Hate Speech Classification

With Subtask B, the initial approach was equivalent to that of Subtask A. We trained an XLM-R model on multiclass classification with the same architectural configurations.

As previous works such as Mosbach et al. \cite{https://arxiv.org/abs/2006.04884} have highlighted the fundamental instability in BERT models, which applies to this XLM-Roberta model that is being used in our data. Using the findings in this paper, we have applied the same hyperparameter fine-tuning to improve the performance of our models. We applied a learning rate of $2e-5$ increased from 0 for the first $10\%$ of iterations ("warmup ratio") for 10 epochs with an early stopping patience on the macro F1 score which stops training early if there is no validation score improvement. This was an inexpensive change that improved performance for all languages.

In addition to the fine-tuning of hyperparameters, we also experimented with another model used in Barbieri et al's paper \cite{https://arxiv.org/abs/2104.12250} called the XLM-T a derivative of the XLM-Roberta model we are using. This model is a great fit for our data because it was trained on various languages and was tasked with Sentiment Analysis, akin to our hate speech classification problem. For our use case we took the base model as-is with the same hyperparameter tuning as before.

As a final experiment to improve performance, we tested the same two model approach from subtask A into subtask B as well. The two XLM-R models trained were one on the video title and description and the second one on the comment only. After training, we combined the two models and assessed their combined performance. The graph below shows the overall F1 score of each language across the various experiments.

![Figure 4: F1 scores across all experiments per language.](Figures/Figure4_SubtaskB_macroF1Chart.png)

# Experimental Setup

How data splits (train/dev/test) are used.

Key details about preprocessing, hyperparameter tuning, etc. that a reader would need to know to replicate your experiments. If space is limited, some of the details can go in an Appendix.

External tools/libraries used, preferably with version number and URL in a footnote.

Summarize the evaluation measures used in the task.

You do not need to devote much---if any---space to discussing the organization of your code or file formats.

# Results

We would like to emphasize the importance of analysis of your system's behavior beyond the overall scores. There will be a best paper award to recognize system papers with strong analysis.

Main quantitative findings: How well did your system perform at the task according to official metrics? How does it rank in the competition?

Quantitative analysis: Ablations or other comparisons of different design decisions to better understand what works best. Indicate which data split is used for the analyses (e.g. in table captions). If you modify your system subsequent to the official submission, clearly indicate which results are from the modified system.

Error analysis: Look at some of your system predictions to get a feel for the kinds of mistakes it makes. If appropriate to the task, consider including a confusion matrix or other analysis of error subtypes---you may need to manually tag a small sample for this.