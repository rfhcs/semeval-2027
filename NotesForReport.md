## DataPrep Stage

- researching to see how to handle emojis
  - ran small tests to see if the varying methods of parsing/handling an emoji matters (ie just the emoji vs emoji + text description ([emoji](face_with_tears))
    - test coded by claude to help make a brief experiment to see which methodology worked best for some models
    - already wanted to use XLM-roberta because of the multilingual aspect
      - did the best at recognizing all the emojis correctly.
      - if using this model -- need to add `text = text.replace("\ufe0f", "")` so that we parse out the unicode dictating colour decisions (idk we just should remove it to help the output)

  - prior works:
    - [XLM-T: Multilingual Language Models in Twitter for Sentiment Analysis and Beyond](https://aclanthology.org/2022.lrec-1.27/)
      - XLM-RoBERTa-base model trained on ~198M multilingual tweets. The model card’s preprocessing only replaces user mentions and links. Its examples feed raw emojis directly, in Italian and Dutch among others.
    - [Leveraging Pretrained Language Models for Detecting Homophobia and Transphobia in Social Media Comments](https://arxiv.org/pdf/2203.14267)The data was 15,141 multilingual YouTube comments, and the team replaced emojis with English expressions using the Python emoji package. This shows English descriptions applied to non-English comments in your domain. BUT doesn't test how that affects output with it vs without it :/
