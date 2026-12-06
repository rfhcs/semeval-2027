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

The StereoQueerEval shared task [@semevaltask] focuses on identifying
stereotypes and hate speech targeting LGBTQIA+ individuals in YouTube
comments across 4 languages: English, Italian, Dutch, and Persian. This
task features 3 subtasks: (A) binary stereotype detection, (B)
multiclass hate speech classification distinguishing explicit hate,
implicit hate, and non-hateful content, and (C) identification of
targeted individuals, groups, and LGBTQIA+ identities. The organizers
provide annotated YouTube comments with their corresponding video titles
and descriptions. This allows participants to investigate how contextual
information contributes to the classifications.

Online platforms provide important spaces for LGBTQIA+ individuals to
express their identities and participate in communities. However, these
spaces can also expose individuals to discriminatory language,
harassment, and harmful stereotypes. Identifying such language is
challenging when discrimination is expressed implicitly or through
culturally specific expressions, highlighting the importance of
developing multilingual detection systems that account for linguistic
and contextual differences.

Our approach investigates the effectiveness of multilingual
transformer-based models for identifying harmful language targeting
LGBTQIA+ individuals. We examine whether incorporating additional
contextual information from YouTube video titles and descriptions
improve classification compared with using comments alone. We explore
different combinations fo contextual inputs to evaluate their
contributions to model performance. (ADD MORE DETAILS TO WHAT WE
ACTUALLY DO HERE)

(Overview of results here)

Due to the sensitivity of the task, the datasets have not been made
public by the task organizers. Code used for this task can be found
https://github.com/rfhcs/semeval-2027.

What is the task about and why is it important? Be sure to mention the
language(s) covered and cite the task overview paper.  1 paragraph What
is the main strategy your system uses?  1 paragraph What did you
discover by participating in this task? Key quantitative and qualitative
results, such as how you ranked relative to other teams and what your
system struggles with.  1 paragraph

# Related Work

Online communities serve as important spaces for LGBTQIA+ individuals to
express their identities and engage with others, yet participation in
these spaces can also expose them to harassment and discrimination. Dym
and Fiesler [@fandomEthics] highlight the importance of these spaces
while identifying risks associate with online harassment, identity
exposure, and threats to personal safety. These vulnerabilities motivate
development of hate speech detection systems capable of recognizing both
overt and subtle forms of harmful discourse targeting LGBTQIA+
communities.

Research on social biases in NLP has predominately focused on English, despite the multilinguagl nature of online discourse. Mitchell et al. (2025) /cite{https://aclanthology.org/2025.naacl-long.600/} address this with their creation of SHADES, a multilingual dataset designed to assess culturally specific stereotypes across 16 languages. Their findings demonstrate variations in stereotypical biases across languages and language models, highlighting the importance of evaluating systems beyond just in English. Chan et al. (2024) /cite{https://aclanthology.org/2024.alta-1.11/} explore multilingual LGBTQIA+ hate speech detection, demonstrating disparities in classification performance across languages. These all highlight the importance of extending stereotype and hate speech detection beyond English to address harmful discourse across diverse linguistic and cultural contexts.

The interpretation of harmful discourse on social media can depend on the contextual informaiton beyond the comment itself. Pavlopoulos et al. (2020) /cite{https://aclanthology.org/2020.acl-main.396.pdf} investigates whether the influence of contextual informaiton on toxicity detection matters, testing the inclusion of additonal comments and discussion titles. However, they did not fine any improvements in classification performance with the additional context inclusion. In contrast, Yu et al. (2020) /cite{https://aclanthology.org/2022.naacl-main.433/} found that incorporating additional context improved performance in their three-way classification. Given these differing results, we test different combinations of YouTube video titles, descriptions, and comments across multiple pretrained language models to assess the contribution of contextual information to the classification performance.

Previous research has explored the integration of sentiment with transformer-based representations for hate speech. Kang et al. (2026) /cite{https://www.sciopen.com/article/10.32604/cmc.2026.078997?issn=1546-2218} combined semantic representation from BERT with sentiment features derived from Valence Aware Dictionary for Sentiment Reasoning (VADER)/cite{https://ojs.aaai.org/index.php/ICWSM/article/view/14550} and Linguistic Inquiry and Word Count (LIWC). Drawing inspiration from this appraoch, we adopt a similar approach for Subtask A by using VADER alongside XLM-R to examine whether sentiment information can help improve stereotype detection.

Existing hate speech detection approaches have historically focused on the explicit expression of hate, often looking over more subtle forms, which can be seen in early versions of sentiment analysis libraries, such as previously mentioned VADER. ElSherief et al. (2021) /cite{https://arxiv.org/pdf/2109.05322} addresses this limitation with a new taxonomy and benchmark for implicit hate speech. Barbieri et al. (2022) /cite{https://arxiv.org/pdf/2104.12250} demonstate the benefits of domain-specific pretraining through XLM-T, a multilingual model trained on Twitter discourse, with evaluation showing improvements over general-purpose XLM-R. For Subtask B, we explore whether this Twitter-specific pretraining is beneficial to both our YouTube based discourse and for distinguishing between explicit, implicit and non-hateful YouTube comments.

# Task Setup

We participated in Subtasks A and B, addressing stereotype detection and hate speech classification. The datasets include annotated YouTube comments with their corresponding video title and description, and their respective classification labels. Subtask A uses binary labels indicating the presence or absence of stereotyping content, while Subtask B distinguishes between explicit hate speech, implicit hate speech, and non-hateful content.

We use the training datasets provided by the task organizers for English, Italian, and Dutch. Persian was provided with only a development dataset consisting of 100 records, to incorporate it into our training process, we split the data into a 50/50 test and train split, which the organizers also encouraged.

Due to the restrictions set by the task organizers, the data is not to be made public and will not be included in this report.

# Systems Overview

Our baseline system uses XLM-R, a multilingual pretrained language model, which we fine-tune separately for each subtask. Initially for this baseline, we concatenated all the data components into a single input, which produced the scores seen in Figure 1.

<TODO: Figure 1: XLM-R baseline macro-f1 scores and accuracy. These were calculated by concatonating title, description and comment into one single input for model training.>

Choosing to concatonate also introduced the risk of truncating the comment when the input exceeded the maximum sequence length. To fix this, we explored sentence-pair encoding, where we reordered the input so that the comment was provided first.

We also explored emoji enrichment, where we expanded emoji's to include their textual description. Various applications, such as Microsoft Teams and Discord have this integrated into their systems for accessibility, for example, 😂 might be represented as "😂 (face with tears of joy)". We tested this methodology separately from our model training and tested different ways to represent an emoji to determine whether converting emojis into textual descriptions could provide additional information for stereotype detection.

![Figure 2: Emoji representation configurations evaluated. Italian is used to illustrate examples.](Figures/Figure2_emojiRepresentationExample.png)

We considered ten representation configurations, as seen in Figure 2. To compare these representations, we used logistic regression classifiers with word-level and chracter-level TF-IDF features. We also examined how multilingual pretrained tokenizers processed emojis, specifically focusing on whether they would be recognized or mapped as unknown tokens. Our XLM-R archetecture was also tested with the emoji enrichment step, as although XLM-R can tokenize many emojis directly, we wanted to see if the classification process could still benefit from additional context. We found no significant improvements during our testing and ultimately decided against adding additional text for both subtasks.

## SubTask A: Stereotype Detection

Our initial approach started with fine-tuning of XLM-R for our binary classification. We explored three main architectural configurations to see how information from comment, title, and description could be used in the classification process. We first used a single XLM-R encoder to process the entire context, joining all three fields. This created our baseline to test against. We take the final hidden state of the first token from each input and concatenate them all before passing to the classified. Thus, e4ach input is encoded separately using the same model parameters and weights.

As previous works had found differing results on whether contextual information improves classification /cite{https://aclanthology.org/2022.naacl-main.433/} and /cite{https://aclanthology.org/2020.acl-main.396.pdf}, we wanted to experiment with processing the video context, the title and description, separaetly from the comment itself. To test this, we trained two independent XLM-R models, one recieving only the comment as input and the other receiving the title and description. The additonal context could include information that is unrelated to the actual stereotype being expressed in the comment, which then required us to test how to weight each model's predictions when combining them back together. To do this, we tested both probability averaging and logistic regression stacking. Probability averaging sets our baseline, giving equal weight to both models. Stacking introduces a separate classifier trained on the predictions to be able to determine how much each prediction should influence the final overall classification. Figure 3 shows our baseline testing of these two methods.

![Figure 3: Macro-F1 comparison of individual XLM-R models and prediction-level combination methods](Figures/Figure3_combiningComparison.png)

//vader
//explaining how VADEr is implemented
// why VADER over XLM-T - pull figure to compare -- also details on 2-way vs 3-way

## SubTask B: Hate Speech Classification

Key algorithms and modeling decisions in your system; resources used
beyond the provided training data; challenging aspects of the task and
how your system addresses them. This may require multiple pages and
several subsections, and should allow the reader to mostly reimplement
your system's algorithms.

Use equations and pseudocode if they help convey your original design
decisions, as well as explaining them in English. If you are using a
widely popular model/algorithm like logistic regression, an LSTM, or
stochastic gradient descent, a citation will suffice---you do not need
to spell out all the mathematical details.

Give an example if possible to describe concretely the stages of your
algorithm.

If you have multiple systems/configurations, delineate them clearly.

This is likely to be the longest section of your paper.

# Experimental Setup

How data splits (train/dev/test) are used.

Key details about preprocessing, hyperparameter tuning, etc. that a
reader would need to know to replicate your experiments. If space is
limited, some of the details can go in an Appendix.

External tools/libraries used, preferably with version number and URL in
a footnote.

Summarize the evaluation measures used in the task.

You do not need to devote much---if any---space to discussing the
organization of your code or file formats.

# Results

We would like to emphasize the importance of analysis of your system's
behavior beyond the overall scores. There will be a best paper award to
recognize system papers with strong analysis.

Main quantitative findings: How well did your system perform at the task
according to official metrics? How does it rank in the competition?

Quantitative analysis: Ablations or other comparisons of different
design decisions to better understand what works best. Indicate which
data split is used for the analyses (e.g. in table captions). If you
modify your system subsequent to the official submission, clearly
indicate which results are from the modified system.

Error analysis: Look at some of your system predictions to get a feel
for the kinds of mistakes it makes. If appropriate to the task, consider
including a confusion matrix or other analysis of error subtypes---you
may need to manually tag a small sample for this.

# Conclusion

A few summary sentences about your system, results, and ideas for future
work.

# Acknowledgments

Anyone you wish to thank who is not an author, which may include grants
and anonymous reviewers.

# Appendix

Any low-level implementation details---rules and pre-/post-processing
steps, features, hyperparameters, etc.---that would help the reader to
replicate your system and experiments, but are not necessary to
understand major design points of the system and experiments.

Any figures or results that aren't crucial to the main points in your
paper but might help an interested reader delve deeper.

## Footnotes

Footnotes are inserted with the `\footnote` command.[^1]

## Tables and figures

See Table [2](#tab:accents){reference-type="ref"
reference="tab:accents"} for an example of a table and its caption. **Do
not override the default caption sizes.**

::: {#tab:accents}
**Command** **Output**

---

`{\"a}` ä
`{\^e}` ê
``{\`i}`` ì
`{\.I}` İ
`{\o}` ø
`{\'u}` ú
`{\aa}` å

: Example commands for accented characters, to be used in, _e.g._,
BibTeX entries.
:::

::: {#tab:accents}
**Command** **Output**

---

`{\c c}` ç
`{\u g}` ğ
`{\l}` ł
`{\~n}` ñ
`{\H o}` ő
`{\v r}` ř
`{\ss}` ß

: Example commands for accented characters, to be used in, _e.g._,
BibTeX entries.
:::

As much as possible, fonts in figures should conform to the document
fonts. See Figure [1](#fig:experiments){reference-type="ref"
reference="fig:experiments"} for an example of a figure and its caption.

Using the `graphicx` package graphics files can be included within
figure environment at an appropriate point within the text. The
`graphicx` package supports various optional arguments to control the
appearance of the figure. You must include it explicitly in the LaTeX
preamble (after the `\documentclass` declaration and before
`\begin{document}`) using `\usepackage{graphicx}`.

![A figure with a caption that runs for more than one line. Example
image is usually available through the `mwe` package without even
mentioning it in the preamble.](example-image-golden){#fig:experiments
width="\\columnwidth"}

::: figure\*
![image](example-image-a){width="0.48\\linewidth"}
![image](example-image-b){width="0.48\\linewidth"}
:::

## Hyperlinks

Users of older versions of LaTeX may encounter the following error
during compilation:

> `\pdfendlink` ended up in different nesting level than
> `\pdfstartlink`.

This happens when pdfLaTeX is used and a citation splits across a page
boundary. The best way to fix this is to upgrade LaTeX to 2018-12-01 or
later.

## Citations

::: table\*
**Output** **natbib command** **ACL only command**

---

[@Gusfield:97] `\citep`  
 [@Gusfield:97] `\citealp`  
 @Gusfield:97 `\citet`  
 [-@Gusfield:97] `\citeyearpar`  
 `\citeposs`
:::

Table [\[citation-guide\]](#citation-guide){reference-type="ref"
reference="citation-guide"} shows the syntax supported by the style
files. We encourage you to use the natbib styles. You can use the
command `\citet` (cite in text) to get "author (year)" citations, like
this citation to a paper by @Gusfield:97. You can use the command
`\citep` (cite in parentheses) to get "(author, year)" citations
[@Gusfield:97]. You can use the command `\citealp` (alternative cite
without parentheses) to get "author, year" citations, which is useful
for using citations within parentheses (e.g. [@Gusfield:97]).

A possessive citation can be made with the command `\citeposs`. This is
not a standard natbib command, so it is generally not compatible with
other style files.

## References

The LaTeX and BibTeX style files provided roughly follow the American
Psychological Association format. If your own bib file is named
`custom.bib`, then placing the following before any appendices in your
LaTeX file will generate the references section for you:

>     \bibliography{custom}

You can obtain the complete ACL Anthology as a BibTeX file from
<https://aclweb.org/anthology/anthology.bib.gz>. To include both the
Anthology and your own .bib file, use the following instead of the
above.

>     \bibliography{anthology,custom}

Please see Section [10](#sec:bibtex){reference-type="ref"
reference="sec:bibtex"} for information on preparing BibTeX files.

## Equations

An example equation is shown below: $$\label{eq:example}
  A = \pi r^2$$

Labels for equation numbers, sections, subsections, figures and tables
are all defined with the `\label{label}` command and cross references to
them are made with the `\ref{label}` command.

This an example cross-reference to
Equation [\[eq:example\]](#eq:example){reference-type="ref"
reference="eq:example"}.

## Appendices

Use `\appendix` before any appendix section to switch the section
numbering over to letters. See
Appendix [11](#sec:appendix){reference-type="ref"
reference="sec:appendix"} for an example.

# BibTeX Files {#sec:bibtex}

Unicode cannot be used in BibTeX entries, and some ways of typing
special characters can disrupt BibTeX's alphabetization. The recommended
way of typing special characters is shown in
Table [2](#tab:accents){reference-type="ref" reference="tab:accents"}.

Please ensure that BibTeX records contain DOIs or URLs when possible,
and for all the ACL materials that you reference. Use the `doi` field
for DOIs and the `url` field for URLs. If a BibTeX entry has a URL or
DOI field, the paper title in the references section will appear as a
hyperlink to the paper, using the hyperref LaTeX package.

# Limitations {#limitations .unnumbered}

This document does not cover the content requirements for ACL or any
other specific venue. Check the author instructions for information on
maximum page lengths, the required "Limitations" section, and so on.

# Acknowledgments {#acknowledgments-1 .unnumbered}

This document has been adapted by Steven Bethard, Ryan Cotterell and Rui
Yan from the instructions for earlier ACL and NAACL proceedings,
including those for ACL 2019 by Douwe Kiela and Ivan Vulić, NAACL 2019
by Stephanie Lukin and Alla Roskovskaya, ACL 2018 by Shay Cohen, Kevin
Gimpel, and Wei Lu, NAACL 2018 by Margaret Mitchell and Stephanie Lukin,
BibTeX suggestions for (NA)ACL 2017/2018 from Jason Eisner, ACL 2017 by
Dan Gildea and Min-Yen Kan, NAACL 2017 by Margaret Mitchell, ACL 2012 by
Maggie Li and Michael White, ACL 2010 by Jing-Shin Chang and Philipp
Koehn, ACL 2008 by Johanna D. Moore, Simone Teufel, James Allan, and
Sadaoki Furui, ACL 2005 by Hwee Tou Ng and Kemal Oflazer, ACL 2002 by
Eugene Charniak and Dekang Lin, and earlier ACL and EACL formats written
by several people, including John Chen, Henry S. Thompson and Donald
Walker. Additional elements were taken from the formatting instructions
of the _International Joint Conference on Artificial Intelligence_ and
the _Conference on Computer Vision and Pattern Recognition_.

# Example Appendix {#sec:appendix}

This is an appendix.

[^1]: This is a footnote.
