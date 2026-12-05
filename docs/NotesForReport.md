## DataPrep Stage

- researching to see how to handle emojis
  - ran small tests to see if the varying methods of parsing/handling an emoji matters (ie just the emoji vs emoji + text description ([emoji](face_with_tears))
    - test coded by claude to help make a brief experiment to see which methodology worked best for some models
    - already wanted to use XLM-roberta because of the multilingual aspect
      - did the best at recognizing all the emojis correctly.
      - if using this model -- need to add `text = text.replace("\ufe0f", "")` so that we parse out the unicode dictating colour decisions (idk we just should remove it to help the output)

- decisions on the test/train split:
- Currently grouping comments that share video title and description within each language -> helps prevent comment appearing in the test split and model only getting it right because it has encountered the fields already
- BIG QUESTION -- doesn't prevent if the same grouping of comments/title/dscription appear in another language (ie the same comment/title/description is in both english and in dutch)
  - checked this and there doesn't seem to be any overlap at least in the training dataset. Unsure if a large enough concern to prep for


## Fine Tuning Subtask B

- Re-running baseline to get perclass F1
  - trying 8-10 epochs with early stopping on macro-F1

Paper: Mosbach et al "On the Stability of Fine-Tuning BERT: Misconceptions, Explanation, and Strong Baselines"

Fine-tuning is usually unstable on small datasets. 